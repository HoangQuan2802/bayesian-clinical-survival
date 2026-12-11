"""Record all trained models, their settings, and their results in MLflow."""

import json
import time

import arviz as az
import mlflow
import pandas as pd

from src.data.features import PREPROCESSOR_PATH
from src.data.preprocessing import (
    FEATURES,
    LANDMARK_DAY,
    PROCESSED_DIR,
    PROJECT_ROOT,
    RANDOM_SEED,
)
from src.inference.posterior import load_posterior, predict_survival_samples
from src.models.cox import load_split

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"
RAW_METADATA_PATH = PROJECT_ROOT / "data" / "raw" / "support2_metadata.json"
TRACKING_URI = "sqlite:///mlflow.db"  # local database in the project root
FINAL_MODEL = "Bayesian LogNormal"

MCMC_SETTINGS = {"chains": 4, "draws": 1000, "tune": 1000, "target_accept": 0.9}
PRIORS = {"prior_intercept": "Normal(log 180, 1)", "prior_beta": "Normal(0, 0.5)"}

# Settings and saved file of every model, keyed by the name used in the metric tables.
MODELS = {
    "Kaplan-Meier": {"params": {}, "file": None},
    "Cox": {"params": {"penalizer": 0.0}, "file": "cox_model.joblib"},
    "Cox stratified": {
        "params": {"strata": "dzgroup"},
        "file": "cox_stratified_model.joblib",
    },
    "Random Survival Forest": {
        "params": {"n_estimators": 100, "min_samples_leaf": 20, "max_features": "sqrt"},
        "file": "rsf_model.joblib",
    },
    "Bayesian (shared k)": {
        "params": {**MCMC_SETTINGS, **PRIORS, "likelihood": "Weibull",
                   "prior_shape": "LogNormal(0, 0.5)"},
        "file": "posterior.nc",
    },
    "Bayesian (group k)": {
        "params": {**MCMC_SETTINGS, **PRIORS, "likelihood": "Weibull",
                   "prior_shape": "LogNormal(0, 0.5) per disease group"},
        "file": "posterior_group_shape.nc",
    },
    "Bayesian LogNormal": {
        "params": {**MCMC_SETTINGS, **PRIORS, "likelihood": "LogNormal",
                   "prior_sigma": "LogNormal(log 2, 0.5) per disease group"},
        "file": "posterior_lognormal.nc",
    },
}


def data_params() -> dict:
    """Describe the dataset so every run can be traced back to its data."""
    metadata = json.loads(RAW_METADATA_PATH.read_text(encoding="utf-8"))
    return {
        "dataset": "SUPPORT2 (UCI id 880)",
        "data_sha256": metadata["sha256"],
        "features": ", ".join(FEATURES),
        "landmark_day": LANDMARK_DAY,
        "split": "70/15/15 stratified by event",
        "seed": RANDOM_SEED,
    }


def mcmc_diagnostics(path) -> dict:
    """Summarize sampling quality from a saved posterior."""
    idata = az.from_netcdf(path)
    summary = az.summary(idata)
    return {
        "max_r_hat": float(summary["r_hat"].max()),
        "min_ess_bulk": float(summary["ess_bulk"].min()),
        "min_ess_tail": float(summary["ess_tail"].min()),
        "divergences": int(idata.sample_stats["diverging"].sum()),
    }


def inference_latency_ms(repeats: int = 50) -> float:
    """Median time to predict one patient with all posterior samples."""
    posterior = load_posterior(ARTIFACTS_DIR / "posterior_lognormal.nc", thin=1)
    patient = load_split("validation", joblib_preprocessor()).iloc[[0]]
    group = pd.read_csv(PROCESSED_DIR / "validation.csv")["dzgroup"].iloc[:1].to_numpy()

    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        predict_survival_samples(posterior, patient, group, [30, 90, 180])
        timings.append((time.perf_counter() - start) * 1000)
    return float(pd.Series(timings).median())


def joblib_preprocessor():
    """Load the fitted preprocessor (a trusted file created by this project)."""
    import joblib

    return joblib.load(PREPROCESSOR_PATH)


def log_validation_runs() -> None:
    """Create one run per model with its validation metrics."""
    metrics = pd.read_csv(ARTIFACTS_DIR / "validation_metrics.csv", index_col="model")
    mlflow.set_experiment("survivalai-validation")

    for name, config in MODELS.items():
        with mlflow.start_run(run_name=name):
            mlflow.log_params({**data_params(), **config["params"]})
            mlflow.log_metrics(metrics.loc[name].to_dict())

            if config["file"]:
                path = ARTIFACTS_DIR / config["file"]
                if path.suffix == ".nc":
                    mlflow.log_metrics(mcmc_diagnostics(path))
                mlflow.log_artifact(path)
        print("Logged", name)


def log_final_run() -> None:
    """Record the single test-set evaluation of the chosen model."""
    metrics = pd.read_csv(ARTIFACTS_DIR / "test_metrics.csv", index_col="model")
    config = MODELS[FINAL_MODEL]
    mlflow.set_experiment("survivalai-final-test")

    with mlflow.start_run(run_name=FINAL_MODEL):
        mlflow.log_params({**data_params(), **config["params"]})
        mlflow.log_metrics(metrics.loc[FINAL_MODEL].to_dict())
        mlflow.log_metrics(mcmc_diagnostics(ARTIFACTS_DIR / config["file"]))
        mlflow.log_metric("inference_latency_ms", inference_latency_ms())
        mlflow.log_artifact(ARTIFACTS_DIR / "test_metrics.csv")
        mlflow.log_artifact(PREPROCESSOR_PATH)
        mlflow.log_artifacts(FIGURES_DIR, artifact_path="figures")
    print("Logged final test run")


def main() -> None:
    """Log all experiments."""
    mlflow.set_tracking_uri(TRACKING_URI)
    log_validation_runs()
    log_final_run()


if __name__ == "__main__":
    main()