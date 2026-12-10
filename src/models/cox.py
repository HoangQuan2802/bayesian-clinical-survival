"""Train the Cox Proportional Hazards baseline model."""

import joblib
import pandas as pd
from lifelines import CoxPHFitter

from src.data.features import PREPROCESSOR_PATH
from src.data.preprocessing import FEATURES, PROCESSED_DIR, PROJECT_ROOT

MODEL_PATH = PROJECT_ROOT / "artifacts" / "cox_model.joblib"


def load_split(name: str, preprocessor) -> pd.DataFrame:
    """Load one data split and apply the fitted preprocessor."""
    data = pd.read_csv(PROCESSED_DIR / f"{name}.csv")

    # transform (not fit_transform): reuse the statistics learned from training data.
    features = preprocessor.transform(data[FEATURES])

    # lifelines expects features and survival targets in a single table.
    features["duration"] = data["duration"]
    features["event"] = data["event"]
    return features


def main() -> None:
    """Fit the Cox model, report hazard ratios, and evaluate on validation data."""
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    train = load_split("train", preprocessor)
    validation = load_split("validation", preprocessor)

    # No penalty: with ~6000 patients and 16 features the fit should be stable.
    model = CoxPHFitter()
    model.fit(train, duration_col="duration", event_col="event")

    # Hazard ratios for numeric features are per one standard deviation.
    columns = ["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]
    print(model.summary[columns].round(3))

    # C-index: probability that the model ranks two patients' survival correctly.
    # 0.5 is random guessing, 1.0 is perfect. The test set is not used here.
    train_c = model.score(train, scoring_method="concordance_index")
    validation_c = model.score(validation, scoring_method="concordance_index")
    print(f"\nC-index train:      {train_c:.3f}")
    print(f"C-index validation: {validation_c:.3f}")

    joblib.dump(model, MODEL_PATH)


if __name__ == "__main__":
    main()