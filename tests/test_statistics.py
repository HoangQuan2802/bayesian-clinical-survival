"""Statistical properties that every survival prediction must satisfy."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from src.inference.posterior import load_exported_posterior, predict_survival_samples
from src.inference.predict import BUNDLE_DIR

TIMES = np.arange(1, 181)


@pytest.fixture(scope="module")
def posterior():
    return load_exported_posterior(BUNDLE_DIR / "posterior_samples.npz")


def survival_samples(posterior, times):
    """Predict for two patients with average and extreme (standardized) features."""
    features = pd.DataFrame(
        [[0.0] * len(posterior["feature_names"]), [1.0] * len(posterior["feature_names"])],
        columns=posterior["feature_names"],
    )
    return predict_survival_samples(posterior, features, ["COPD", "Coma"], times)


def test_spread_parameters_are_positive(posterior):
    assert (posterior["spread"] > 0).all()


def test_survival_is_a_probability(posterior):
    samples = survival_samples(posterior, TIMES)

    assert ((samples >= 0) & (samples <= 1)).all()


def test_survival_starts_at_one(posterior):
    # A time just above zero, because log(0) is undefined.
    samples = survival_samples(posterior, [1e-9])

    np.testing.assert_allclose(samples, 1.0)


def test_survival_never_increases(posterior):
    samples = survival_samples(posterior, TIMES)

    assert (np.diff(samples, axis=-1) <= 0).all()


def test_credible_interval_is_ordered(posterior):
    samples = survival_samples(posterior, TIMES)
    lower, upper = np.percentile(samples, [2.5, 97.5], axis=0)
    mean = samples.mean(axis=0)

    assert (lower <= mean).all()
    assert (mean <= upper).all()


def test_censored_likelihood_matches_scipy():
    """Deaths must use the density and censored patients the survival function."""
    # Training libraries are not installed everywhere, so skip if PyMC is absent.
    pytest.importorskip("pymc")
    from src.models.bayesian_lognormal import build_model

    features = pd.DataFrame({"x": [0.5, -1.0, 0.0, 2.0]})
    duration = np.array([10.0, 50.0, 200.0, 400.0])
    event = np.array([1, 0, 1, 0])
    groups = np.array(["a", "b", "a", "b"])
    intercept, beta, sigma = 5.0, np.array([0.3]), np.array([1.5, 2.0])

    model = build_model(features, duration, event, groups)
    log_likelihood = model.compile_logp(vars=model.observed_RVs)
    # PyMC samples positive parameters on the log scale.
    actual = log_likelihood({"intercept": intercept, "beta": beta, "sigma_log__": np.log(sigma)})

    mu = intercept + features["x"].to_numpy() * beta[0]
    spread = sigma[[0, 1, 0, 1]]
    z = (np.log(duration) - mu) / spread
    log_density = norm.logpdf(z) - np.log(spread * duration)
    expected = np.where(event == 1, log_density, norm.logsf(z)).sum()

    assert actual == pytest.approx(expected)