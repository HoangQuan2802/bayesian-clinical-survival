"""Test the proportional hazards assumption of the fitted Cox model."""

import joblib
from lifelines.statistics import proportional_hazard_test

from src.data.features import PREPROCESSOR_PATH
from src.models.cox import MODEL_PATH, load_split


def main() -> None:
    """Run the Schoenfeld residual test on the training data."""
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    model = joblib.load(MODEL_PATH)
    train = load_split("train", preprocessor)

    # Null hypothesis: each feature's effect is constant over time.
    # A small p-value is evidence that the assumption is violated.
    result = proportional_hazard_test(model, train, time_transform="rank")

    # With thousands of patients even tiny deviations become significant,
    # so compare the size of the test statistic, not only the p-value.
    print(result.summary.sort_values("test_statistic", ascending=False).round(4))


if __name__ == "__main__":
    main()