"""Bayesian Weibull accelerated failure time (AFT) model fitted with NUTS."""

import argparse
import time

import arviz as az
import joblib
import numpy as np
import pandas as pd
import pymc as pm

from src.data.features import PREPROCESSOR_PATH
from src.data.preprocessing import PROCESSED_DIR, PROJECT_ROOT, RANDOM_SEED
from src.models.cox import load_split

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def build_model(features, duration, event, groups, group_shape: bool) -> pm.Model:
    """Define priors and the right-censored Weibull likelihood.

    If `group_shape` is True, each disease group gets its own Weibull shape,
    so the hazard can change over time differently in each group.
    """
    # Map each patient to the integer index of their disease group.
    group_names, group_index = np.unique(groups, return_inverse=True)
    coords = {"feature": list(features.columns), "group": list(group_names)}

    with pm.Model(coords=coords) as model:
        # Weakly informative priors, chosen with a prior predictive check.
        intercept = pm.Normal("intercept", mu=np.log(180), sigma=1.0)
        beta = pm.Normal("beta", mu=0.0, sigma=0.5, dims="feature")

        if group_shape:
            # One shape per disease group, all with the same prior.
            shape = pm.LogNormal("shape", mu=0.0, sigma=0.5, dims="group")
            patient_shape = shape[group_index]
        else:
            shape = pm.LogNormal("shape", mu=0.0, sigma=0.5)
            patient_shape = shape

        # Each patient's features determine their own Weibull scale (in days).
        scale = pm.math.exp(intercept + pm.math.dot(features.to_numpy(), beta))

        # Censored patients get an upper limit equal to their follow-up time, so
        # they contribute S(t). Observed deaths have no limit and contribute f(t).
        upper = np.where(event == 1, np.inf, duration)
        pm.Censored(
            "duration",
            pm.Weibull.dist(alpha=patient_shape, beta=scale),
            lower=None,
            upper=upper,
            observed=duration,
        )
    return model


def main() -> None:
    """Sample the posterior, print diagnostics, and save the result."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="short run for debugging")
    parser.add_argument(
        "--group-shape", action="store_true", help="separate shape per disease group"
    )
    args = parser.parse_args()

    # A short run checks that the code works before spending time on the full one.
    draws, tune, chains = (300, 300, 2) if args.quick else (1000, 1000, 4)

    # Each model variant is saved to its own file so they can be compared.
    filename = "posterior_group_shape" if args.group_shape else "posterior"
    if args.quick:
        filename += "_quick"

    train = load_split("train", joblib.load(PREPROCESSOR_PATH))
    duration = train.pop("duration").to_numpy(dtype=float)
    event = train.pop("event").to_numpy()
    groups = pd.read_csv(PROCESSED_DIR / "train.csv")["dzgroup"].to_numpy(dtype=str)

    start = time.time()
    with build_model(train, duration, event, groups, args.group_shape):
        idata = pm.sample(
            draws=draws,
            tune=tune,          # warm-up steps, discarded afterwards
            chains=chains,      # independent walkers, used to check agreement
            target_accept=0.9,  # smaller steps, fewer divergences
            random_seed=RANDOM_SEED,
            nuts_sampler="nutpie",
        )
    print(f"\nSampling time: {time.time() - start:.0f} seconds")

    print(az.summary(idata, var_names=["intercept", "shape", "beta"]).to_string())
    print("Divergences:", int(idata.sample_stats["diverging"].sum()))

    idata.to_netcdf(ARTIFACTS_DIR / f"{filename}.nc")


if __name__ == "__main__":
    main()