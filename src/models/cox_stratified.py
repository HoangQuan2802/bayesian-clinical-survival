"""Cox model stratified by disease group, which violates proportional hazards."""

import joblib
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test

from src.data.features import PREPROCESSOR_PATH
from src.data.preprocessing import PROCESSED_DIR, PROJECT_ROOT
from src.models.cox import load_split

MODEL_PATH = PROJECT_ROOT / "artifacts" / "cox_stratified_model.joblib"


def load_stratified_split(name: str, preprocessor) -> pd.DataFrame:
    """Replace the one-hot disease columns with a single stratification column."""
    features = load_split(name, preprocessor)
    one_hot_columns = [c for c in features.columns if c.startswith("dzgroup_")]
    features = features.drop(columns=one_hot_columns)
    features["dzgroup"] = pd.read_csv(PROCESSED_DIR / f"{name}.csv")["dzgroup"]
    return features


def main() -> None:
    """Fit the stratified model and re-test the proportional hazards assumption."""
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    train = load_stratified_split("train", preprocessor)

    # strata: each disease group gets its own baseline hazard, while the other
    # coefficients are shared across all groups.
    model = CoxPHFitter()
    model.fit(train, duration_col="duration", event_col="event", strata=["dzgroup"])

    columns = ["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]
    print(model.summary[columns].round(3))

    result = proportional_hazard_test(model, train, time_transform="rank")
    print("\nProportional hazards test:")
    print(result.summary.sort_values("test_statistic", ascending=False).round(4))

    joblib.dump(model, MODEL_PATH)


if __name__ == "__main__":
    main()