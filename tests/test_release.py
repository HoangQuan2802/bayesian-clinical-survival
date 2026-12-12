"""The release gate must actually block bad models."""

import pytest

from src.utils.release_check import check_performance, check_quality_gate

GOOD = {"max_r_hat": 1.0, "min_ess_bulk": 1500, "min_ess_tail": 2000, "divergences": 0}


def test_converged_model_passes():
    check_quality_gate(GOOD)


@pytest.mark.parametrize(
    "problem",
    [{"max_r_hat": 1.05}, {"min_ess_bulk": 100}, {"min_ess_tail": 100}, {"divergences": 3}],
)
def test_unconverged_model_is_rejected(problem):
    with pytest.raises(ValueError):
        check_quality_gate({**GOOD, **problem})


def test_model_without_skill_is_rejected():
    with pytest.raises(ValueError):
        check_performance({"ibs": 0.25})