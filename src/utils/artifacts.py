"""Export the approved model as a small, self-contained bundle for inference."""

import json
import shutil
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np
import pandas as pd

from src.data.features import PREPROCESSOR_PATH
from src.data.ingestion import compute_sha256
from src.data.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PROCESSED_DIR,
    PROJECT_ROOT,
)
from src.inference.posterior import (
    load_exported_posterior,
    load_posterior,
    predict_survival_samples,
)
from src.utils.mlflow_tracking import mcmc_diagnostics

MODEL_VERSION = "1.0.0"
POSTERIOR_PATH = PROJECT_ROOT / "artifacts" / "posterior_lognormal.nc"
TEST_METRICS_PATH = PROJECT_ROOT / "artifacts" / "test_metrics.csv"
BUNDLE_DIR = PROJECT_ROOT / "model_bundle"


def check_quality_gate(diagnostics: dict) -> None:
    """Refuse to export a model whose MCMC sampling did not converge."""
    failures = []
    if diagnostics["max_r_hat"] > 1.01:
        failures.append(f"r_hat too high: {diagnostics['max_r_hat']}")
    if diagnostics["min_ess_bulk"] < 400 or diagnostics["min_ess_tail"] < 400:
        failures.append("effective sample size below 400")
    if diagnostics["divergences"] > 0:
        failures.append(f"{diagnostics['divergences']} divergences")
    if failures:
        raise ValueError("Quality gate failed: " + "; ".join(failures))


def build_feature_schema(train: pd.DataFrame) -> dict:
    """Record valid categories and the value ranges seen during training."""
    return {
        "numeric": {
            name: {"min": float(train[name].min()), "max": float(train[name].max())}
            for name in NUMERIC_FEATURES
        },
        "categorical": {
            name: sorted(train[name].unique().tolist()) for name in CATEGORICAL_FEATURES
        },
    }


def write_json(name: str, content: dict) -> None:
    """Write one JSON file into the bundle."""
    (BUNDLE_DIR / name).write_text(json.dumps(content, indent=2), encoding="utf-8")


def verify_export(original: dict) -> None:
    """The exported file must give the same predictions as the original posterior."""
    exported = load_exported_posterior(BUNDLE_DIR / "posterior_samples.npz")
    rng = np.random.default_rng(0)
    features = pd.DataFrame(
        rng.normal(size=(5, len(original["feature_names"]))),
        columns=original["feature_names"],
    )
    groups = original["group_names"][:5]
    times = [30, 90, 180]

    expected = predict_survival_samples(original, features, groups, times)
    actual = predict_survival_samples(exported, features, groups, times)
    if not np.allclose(expected, actual):
        raise ValueError("Exported posterior does not reproduce the original predictions")


def main() -> None:
    """Create the model bundle."""
    diagnostics = mcmc_diagnostics(POSTERIOR_PATH)
    check_quality_gate(diagnostics)
    BUNDLE_DIR.mkdir(exist_ok=True)

    posterior = load_posterior(POSTERIOR_PATH, thin=1)  # keep all 4,000 samples
    np.savez_compressed(
        BUNDLE_DIR / "posterior_samples.npz",
        distribution=posterior["distribution"],
        intercept=posterior["intercept"],
        beta=posterior["beta"],
        spread=posterior["spread"],
        feature_names=np.array(posterior["feature_names"]),
        group_names=np.array(posterior["group_names"]),
    )
    verify_export(posterior)

    shutil.copy(PREPROCESSOR_PATH, BUNDLE_DIR / "preprocessor.joblib")

    train = pd.read_csv(PROCESSED_DIR / "train.csv")
    write_json("feature_schema.json", build_feature_schema(train))

    write_json("model_config.json", {
        "model_version": MODEL_VERSION,
        "model_type": "Bayesian Log-Normal AFT",
        "prediction_origin": "study_day_3",
        "horizons_days": [30, 90, 180],
        "max_curve_days": 180,
        "intended_use": "Research demonstration only. Not for clinical decisions.",
    })

    test_metrics = pd.read_csv(TEST_METRICS_PATH, index_col="model")
    write_json("metrics.json", {
        "test": test_metrics.loc["Bayesian LogNormal"].to_dict(),
        "diagnostics": diagnostics,
    })

    # Checksums let the API detect missing or modified files at start-up.
    files = sorted(p for p in BUNDLE_DIR.iterdir() if p.name != "manifest.json")
    write_json("manifest.json", {
        "model_version": MODEL_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "packages": {p: version(p) for p in ["numpy", "scipy", "scikit-learn", "pandas"]},
        "files": {p.name: compute_sha256(p) for p in files},
    })

    print("Quality gate passed:", diagnostics)
    for path in sorted(BUNDLE_DIR.iterdir()):
        print(f"{path.name:<25} {path.stat().st_size / 1024:8.1f} KB")


if __name__ == "__main__":
    main()