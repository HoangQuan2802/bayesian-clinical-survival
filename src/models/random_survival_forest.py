"""Train a Random Survival Forest, a non-parametric machine learning model."""

import time

import joblib
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv

from src.data.features import PREPROCESSOR_PATH
from src.data.preprocessing import PROJECT_ROOT, RANDOM_SEED
from src.models.cox import load_split

MODEL_PATH = PROJECT_ROOT / "artifacts" / "rsf_model.joblib"


def to_xy(split):
    """Convert a split into the feature matrix and target format of scikit-survival."""
    y = Surv.from_arrays(event=split["event"].astype(bool), time=split["duration"])
    X = split.drop(columns=["duration", "event"])
    return X, y


def main() -> None:
    """Try a few leaf sizes, keep the best on validation data, and save it."""
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    X_train, y_train = to_xy(load_split("train", preprocessor))
    X_val, y_val = to_xy(load_split("validation", preprocessor))

    best_score, best_model = 0.0, None

    # Leaf size controls overfitting: small leaves memorize the training data.
    # Only this one setting is tuned, to keep the comparison simple.
    for leaf_size in [20, 50, 100]:
        start = time.time()
        model = RandomSurvivalForest(
            n_estimators=100,
            min_samples_leaf=leaf_size,
            max_features="sqrt",  # each split considers a random subset of features
            n_jobs=-1,            # use all CPU cores
            random_state=RANDOM_SEED,
        )
        model.fit(X_train, y_train)

        # score() returns the C-index.
        train_c = model.score(X_train, y_train)
        val_c = model.score(X_val, y_val)
        print(
            f"min_samples_leaf={leaf_size:<4} C-index train={train_c:.3f} "
            f"validation={val_c:.3f} ({time.time() - start:.0f}s)"
        )

        if val_c > best_score:
            best_score, best_model = val_c, model

    print(f"\nBest: min_samples_leaf={best_model.min_samples_leaf}")
    joblib.dump(best_model, MODEL_PATH, compress=3)


if __name__ == "__main__":
    main()