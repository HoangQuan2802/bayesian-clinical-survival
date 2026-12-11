"""Survival predictions from saved posterior samples of the Bayesian AFT models."""

import numpy as np
from scipy.stats import norm


def load_posterior(path, thin: int = 10) -> dict:
    """Load posterior samples, keeping every `thin`-th one to save time and memory."""
    import arviz as az  # only needed for training outputs, not by the API

    posterior = az.from_netcdf(path).posterior.stack(sample=("chain", "draw"))

    # The Log-Normal model has a "sigma" parameter; the Weibull model has "shape".
    distribution = "lognormal" if "sigma" in posterior else "weibull"
    spread = posterior["sigma" if distribution == "lognormal" else "shape"]
    group_names = None

    # Group-specific models have one value per disease group.
    if "group" in spread.dims:
        spread = spread.transpose("sample", "group")
        group_names = [str(name) for name in spread["group"].values]

    return {
        "distribution": distribution,
        "intercept": posterior["intercept"].values[::thin],
        "beta": posterior["beta"].transpose("sample", "feature").values[::thin],
        "spread": spread.values[::thin],
        "feature_names": [str(name) for name in posterior["feature"].values],
        "group_names": group_names,
    }


def predict_survival_samples(posterior: dict, features, groups, times) -> np.ndarray:
    """Return S(t) for every posterior sample, patient, and time point.

    Output shape: (n_samples, n_patients, n_times).
    """
    # Select columns by name so they line up with the coefficients.
    X = features[posterior["feature_names"]].to_numpy()
    location = posterior["intercept"][:, None] + posterior["beta"] @ X.T

    if posterior["group_names"] is None:
        spread = posterior["spread"][:, None]
    else:
        group_index = [posterior["group_names"].index(group) for group in groups]
        spread = posterior["spread"][:, group_index]

    location = location[:, :, None]
    spread = spread[:, :, None]
    times = np.asarray(times, dtype=float)[None, None, :]

    if posterior["distribution"] == "lognormal":
        return norm.sf((np.log(times) - location) / spread)

    # Weibull: the location is log(scale) and the spread is the shape k.
    return np.exp(-((times / np.exp(location)) ** spread))

def load_exported_posterior(path) -> dict:
    """Load the lightweight NumPy export used for inference."""
    # allow_pickle=False means the file cannot execute code when loaded.
    with np.load(path, allow_pickle=False) as data:
        return {
            "distribution": str(data["distribution"]),
            "intercept": data["intercept"],
            "beta": data["beta"],
            "spread": data["spread"],
            "feature_names": data["feature_names"].tolist(),
            "group_names": data["group_names"].tolist(),
        }