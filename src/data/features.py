"""Fit the shared feature preprocessor used by both the Cox and Bayesian models."""

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.preprocessing import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    PROCESSED_DIR,
    PROJECT_ROOT,
)

PREPROCESSOR_PATH = PROJECT_ROOT / "artifacts" / "preprocessor.joblib"


def build_preprocessor() -> ColumnTransformer:
    """Create the (unfitted) preprocessing pipeline."""
    # Median is robust to the extreme lab values seen in critically ill patients.
    # Scaling puts all numeric features on a comparable scale, which helps MCMC.
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )

    # drop="first" removes one reference category per variable to avoid redundant
    # columns: female, ARF/MOSF w/Sepsis, no diabetes, and no dementia.
    categorical = OneHotEncoder(drop="first", sparse_output=False)

    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
    return preprocessor.set_output(transform="pandas")


def main() -> None:
    """Fit the preprocessor on training data only and save it."""
    train = pd.read_csv(PROCESSED_DIR / "train.csv")

    # Fitting on train only prevents validation and test information from leaking
    # into the medians, means, and standard deviations.
    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(train[FEATURES])

    # The same fitted object is reused at inference time by the API.
    PREPROCESSOR_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)

    print("Shape:", X_train.shape)
    print("Missing values:", int(X_train.isna().sum().sum()))
    print("Columns:", list(X_train.columns))


if __name__ == "__main__":
    main()