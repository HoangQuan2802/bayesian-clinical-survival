"""Build the day-3 landmark cohort and split it into train, validation, and test sets."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "support2.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MANIFEST_PATH = PROJECT_ROOT / "configs" / "split_manifest.csv"

# Predictions are made on study day 3, when the lab measurements become available.
LANDMARK_DAY = 3

# A fixed seed makes the split identical on every run.
RANDOM_SEED = 42

NUMERIC_FEATURES = ["age", "num.co", "meanbp", "crea", "alb", "wblc"]
CATEGORICAL_FEATURES = ["sex", "dzgroup", "diabetes", "dementia"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """Select eligible patients, define survival targets, and remove invalid values."""
    # Only patients still under follow-up on day 3 can receive a day-3 prediction.
    cohort = df[df["d.time"] > LANDMARK_DAY].copy()

    # The survival clock starts at the prediction origin.
    cohort["duration"] = cohort["d.time"] - LANDMARK_DAY
    cohort["event"] = cohort["death"]

    # Impossible measurements become missing; the patient is kept.
    cohort.loc[cohort["meanbp"] <= 0, "meanbp"] = np.nan
    cohort.loc[cohort["alb"] > 7, "alb"] = np.nan

    # Keeping an explicit column list guarantees no leakage variable slips through.
    return cohort[["id", *FEATURES, "duration", "event"]]


def split_cohort(cohort: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split into 70% train, 15% validation, and 15% test, stratified by event."""
    train, holdout = train_test_split(
        cohort, test_size=0.30, stratify=cohort["event"], random_state=RANDOM_SEED
    )
    validation, test = train_test_split(
        holdout, test_size=0.50, stratify=holdout["event"], random_state=RANDOM_SEED
    )
    return {"train": train, "validation": validation, "test": test}


def main() -> None:
    """Create the processed datasets and the split manifest."""
    cohort = build_cohort(pd.read_csv(RAW_PATH))
    splits = split_cohort(cohort)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    manifest = []
    for name, data in splits.items():
        data.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)
        manifest.append(pd.DataFrame({"id": data["id"], "split": name}))
        print(f"{name:<10} n={len(data):<5} event rate={data['event'].mean():.3f}")

    # The manifest records which patient is in which split. It holds only row ids,
    # so it can be committed to Git while the data itself stays local.
    pd.concat(manifest).sort_values("id").to_csv(MANIFEST_PATH, index=False)


if __name__ == "__main__":
    main()