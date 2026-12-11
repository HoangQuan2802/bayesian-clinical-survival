"""Load the model bundle and predict survival for one patient."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.inference.posterior import load_exported_posterior, predict_survival_samples

BUNDLE_DIR = Path(__file__).resolve().parents[2] / "model_bundle"


def verify_bundle(bundle_dir: Path) -> None:
    """Stop if any bundle file is missing or differs from the manifest."""
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        actual = hashlib.sha256((bundle_dir / name).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Checksum mismatch for {name}")


def read_json(path: Path) -> dict:
    """Read a JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


class SurvivalPredictor:
    """Loads all artifacts once and serves predictions from memory."""

    def __init__(self, bundle_dir: Path = BUNDLE_DIR):
        verify_bundle(bundle_dir)
        self.config = read_json(bundle_dir / "model_config.json")
        self.schema = read_json(bundle_dir / "feature_schema.json")
        self.metrics = read_json(bundle_dir / "metrics.json")
        self.posterior = load_exported_posterior(bundle_dir / "posterior_samples.npz")
        # joblib files can run code when loaded: only load our own verified bundle.
        self.preprocessor = joblib.load(bundle_dir / "preprocessor.joblib")

    def predict(self, patient: dict) -> dict:
        """Return survival probabilities, a survival curve, and warnings."""
        # The API uses "num_co"; the training data calls this column "num.co".
        row = {**patient, "num.co": patient["num_co"]}
        row["diabetes"] = int(row["diabetes"])
        row["dementia"] = int(row["dementia"])
        frame = pd.DataFrame([row])

        # Missing lab values become NaN and are imputed with the training median.
        numeric = list(self.schema["numeric"])
        frame[numeric] = frame[numeric].astype(float)
        features = self.preprocessor.transform(frame[self.preprocessor.feature_names_in_])

        # Daily grid from day 1; no MCMC runs here, only array arithmetic.
        days = np.arange(1, self.config["max_curve_days"] + 1)
        samples = predict_survival_samples(
            self.posterior, features, [patient["dzgroup"]], days
        )[:, 0, :]

        # Average over posterior samples; percentiles give pointwise 95% intervals.
        mean = samples.mean(axis=0)
        lower, upper = np.percentile(samples, [2.5, 97.5], axis=0)

        predictions = [
            {
                "day": day,
                "survival_probability": round(float(mean[day - 1]), 4),
                "credible_interval_95": [
                    round(float(lower[day - 1]), 4),
                    round(float(upper[day - 1]), 4),
                ],
            }
            for day in self.config["horizons_days"]
        ]

        return {
            "model_version": self.config["model_version"],
            "model_type": self.config["model_type"],
            "prediction_origin": self.config["prediction_origin"],
            "predictions": predictions,
            "curve": {
                # Day 0 is added because survival is 1 by definition.
                "days": [0, *days.tolist()],
                "mean": [1.0, *mean.round(4).tolist()],
                "lower": [1.0, *lower.round(4).tolist()],
                "upper": [1.0, *upper.round(4).tolist()],
            },
            "warnings": self._warnings(row),
            "intended_use": self.config["intended_use"],
        }

    def _warnings(self, row: dict) -> list[str]:
        """Flag inputs for which the prediction deserves extra caution."""
        warnings = []
        for name, limits in self.schema["numeric"].items():
            value = row.get(name)
            if value is None:
                warnings.append(f"{name} is missing and was imputed.")
            elif not limits["min"] <= value <= limits["max"]:
                warnings.append(f"{name}={value} is outside the training range.")

        # Findings from the subgroup analysis.
        if row["dzgroup"] == "Coma":
            warnings.append("The model tends to overestimate survival for Coma patients.")
        if row["dementia"]:
            warnings.append("Few dementia patients in training data: higher uncertainty.")
        return warnings