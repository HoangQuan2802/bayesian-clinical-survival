"""Compare all survival models on the validation set."""

import argparse

import joblib
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from sksurv.metrics import (
    brier_score,
    concordance_index_censored,
    integrated_brier_score,
)

from src.data.features import PREPROCESSOR_PATH
from src.data.preprocessing import PROCESSED_DIR, PROJECT_ROOT
from src.inference.posterior import load_posterior, predict_survival_samples
from src.models.cox import MODEL_PATH as COX_PATH
from src.models.cox import load_split
from src.models.cox_stratified import MODEL_PATH as STRATIFIED_PATH
from src.models.cox_stratified import load_stratified_split
from src.models.random_survival_forest import MODEL_PATH as RSF_PATH
from src.models.random_survival_forest import to_xy

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
HORIZONS = [30, 90, 180]
TIMES = np.arange(5, 181)  # daily grid used for the integrated Brier score


def predict_bayesian(filename, features, groups, batch_size=200) -> np.ndarray:
    """Posterior mean survival for each patient, computed in batches to save memory."""
    posterior = load_posterior(ARTIFACTS_DIR / filename)
    batches = []
    for start in range(0, len(features), batch_size):
        rows = slice(start, start + batch_size)
        samples = predict_survival_samples(
            posterior, features.iloc[rows], groups[rows], TIMES
        )
        batches.append(samples.mean(axis=0))
    return np.vstack(batches)


def predict_all_models(train, validation, split: str = "validation") -> dict:
    """Return a (n_patients, n_times) survival matrix for every model."""
    groups = pd.read_csv(PROCESSED_DIR / f"{split}.csv")["dzgroup"].to_numpy()
    X_val, _ = to_xy(validation)

    # Baseline without any features: everyone gets the same Kaplan-Meier curve.
    km = KaplanMeierFitter().fit(train["duration"], train["event"])
    km_curve = km.survival_function_at_times(TIMES).to_numpy()

    cox = joblib.load(COX_PATH)
    cox_survival = cox.predict_survival_function(validation, times=TIMES).T.to_numpy()

    stratified = joblib.load(STRATIFIED_PATH)
    stratified_data = load_stratified_split(split, joblib.load(PREPROCESSOR_PATH))
    # lifelines groups the output by stratum, so restore the original patient order.
    stratified_survival = (
        stratified.predict_survival_function(stratified_data, times=TIMES)
        .T.loc[stratified_data.index]
        .to_numpy()
    )

    rsf = joblib.load(RSF_PATH)
    rsf_survival = np.array([curve(TIMES) for curve in rsf.predict_survival_function(X_val)])

    return {
        "Kaplan-Meier": np.tile(km_curve, (len(validation), 1)),
        "Cox": cox_survival,
        "Cox stratified": stratified_survival,
        "Random Survival Forest": rsf_survival,
        "Bayesian (shared k)": predict_bayesian("posterior.nc", X_val, groups),
        "Bayesian (group k)": predict_bayesian("posterior_group_shape.nc", X_val, groups),
        "Bayesian LogNormal": predict_bayesian("posterior_lognormal.nc", X_val, groups),
    }


def main() -> None:
    """Compute discrimination and prediction error metrics for every model."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    split = parser.parse_args().split

    preprocessor = joblib.load(PREPROCESSOR_PATH)
    train = load_split("train", preprocessor)
    evaluation = load_split(split, preprocessor)
    _, y_train = to_xy(train)
    _, y_eval = to_xy(evaluation)
    horizon_index = [int(np.where(TIMES == h)[0][0]) for h in HORIZONS]

    rows = []
    for name, survival in predict_all_models(train, evaluation, split).items():
        # Same risk definition for every model: higher means more likely to die
        # within 180 days.
        risk = 1 - survival[:, horizon_index[-1]]
        c_index = concordance_index_censored(y_eval["event"], y_eval["time"], risk)[0]

        # Censoring weights are estimated from the training data only.
        _, scores = brier_score(y_train, y_eval, survival[:, horizon_index], HORIZONS)

        rows.append({
            "model": name,
            "c_index": c_index,
            **{f"brier_{h}": score for h, score in zip(HORIZONS, scores)},
            "ibs": integrated_brier_score(y_train, y_eval, survival, TIMES),
        })

    results = pd.DataFrame(rows).set_index("model")
    print(f"Split: {split}")
    print(results.round(4).to_string())
    results.to_csv(ARTIFACTS_DIR / f"{split}_metrics.csv")


if __name__ == "__main__":
    main()