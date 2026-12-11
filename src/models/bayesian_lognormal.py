"""Bayesian Log-Normal AFT model with a separate spread per disease group."""

import time

import arviz as az
import joblib
import numpy as np
import pandas as pd
import pymc as pm

from src.data.features import PREPROCESSOR_PATH
from src.data.preprocessing import PROCESSED_DIR, RANDOM_SEED
from src.models.bayesian_weibull import ARTIFACTS_DIR
from src.models.cox import load_split


def build_model(features, duration, event, groups) -> pm.Model:
    """Define priors and the right-censored Log-Normal likelihood."""
    group_names, group_index = np.unique(groups, return_inverse=True)
    coords = {"feature": list(features.columns), "group": list(group_names)}

    with pm.Model(coords=coords) as model:
        # Same priors as the Weibull model, so only the distribution differs.
        intercept = pm.Normal("intercept", mu=np.log(180), sigma=1.0)
        beta = pm.Normal("beta", mu=0.0, sigma=0.5, dims="feature")
        # Spread of log survival time; positive, typically between about 1 and 5.
        sigma = pm.LogNormal("sigma", mu=np.log(2), sigma=0.5, dims="group")

        # Each patient's features shift their typical (median) survival time.
        mu = intercept + pm.math.dot(features.to_numpy(), beta)

        # Right censoring is handled exactly as in the Weibull model.
        upper = np.where(event == 1, np.inf, duration)
        pm.Censored(
            "duration",
            pm.LogNormal.dist(mu=mu, sigma=sigma[group_index]),
            lower=None,
            upper=upper,
            observed=duration,
        )
    return model


def main() -> None:
    """Sample the posterior, print diagnostics, and save the result."""
    train = load_split("train", joblib.load(PREPROCESSOR_PATH))
    duration = train.pop("duration").to_numpy(dtype=float)
    event = train.pop("event").to_numpy()
    groups = pd.read_csv(PROCESSED_DIR / "train.csv")["dzgroup"].to_numpy(dtype=str)

    start = time.time()
    with build_model(train, duration, event, groups):
        idata = pm.sample(
            draws=1000,
            tune=1000,
            chains=4,
            target_accept=0.9,
            random_seed=RANDOM_SEED,
            nuts_sampler="nutpie",
        )
    print(f"\nSampling time: {time.time() - start:.0f} seconds")

    print(az.summary(idata, var_names=["intercept", "sigma", "beta"]).to_string())
    print("Divergences:", int(idata.sample_stats["diverging"].sum()))

    idata.to_netcdf(ARTIFACTS_DIR / "posterior_lognormal.nc")


if __name__ == "__main__":
    main()