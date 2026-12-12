"""Checks that a model bundle must pass before it is released."""

from src.inference.predict import BUNDLE_DIR, read_json, verify_bundle

# Test-set integrated Brier score of Kaplan-Meier, which ignores all patient features.
BASELINE_IBS = 0.2246


def check_quality_gate(diagnostics: dict) -> None:
    """Refuse a model whose MCMC sampling did not converge."""
    failures = []
    if diagnostics["max_r_hat"] > 1.01:
        failures.append(f"r_hat too high: {diagnostics['max_r_hat']}")
    if diagnostics["min_ess_bulk"] < 400 or diagnostics["min_ess_tail"] < 400:
        failures.append("effective sample size below 400")
    if diagnostics["divergences"] > 0:
        failures.append(f"{diagnostics['divergences']} divergences")
    if failures:
        raise ValueError("Quality gate failed: " + "; ".join(failures))


def check_performance(test_metrics: dict) -> None:
    """Refuse a model that is no better than ignoring the patient (lower IBS is better)."""
    if test_metrics["ibs"] >= BASELINE_IBS:
        raise ValueError(f"IBS {test_metrics['ibs']:.4f} does not beat the baseline")


def main() -> None:
    """Run every release check on the committed bundle."""
    verify_bundle(BUNDLE_DIR)
    metrics = read_json(BUNDLE_DIR / "metrics.json")
    check_quality_gate(metrics["diagnostics"])
    check_performance(metrics["test"])
    print("Release checks passed.")


if __name__ == "__main__":
    main()