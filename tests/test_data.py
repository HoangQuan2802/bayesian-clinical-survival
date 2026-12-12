"""Tests for cohort building and splitting, using synthetic data only."""

import numpy as np
import pandas as pd

from src.data.preprocessing import FEATURES, build_cohort, split_cohort


def make_raw_data(n: int = 200) -> pd.DataFrame:
    """Create a small fake table with the same columns as SUPPORT2."""
    # Synthetic data means CI never needs the real patient records.
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "id": np.arange(n),
            "age": rng.uniform(20, 90, n),
            "num.co": rng.integers(0, 5, n),
            "meanbp": rng.uniform(50, 120, n),
            "crea": rng.uniform(0.5, 3.0, n),
            "alb": rng.uniform(2.0, 4.5, n),
            "wblc": rng.uniform(3, 20, n),
            "sex": rng.choice(["male", "female"], n),
            "dzgroup": rng.choice(["COPD", "CHF", "Coma"], n),
            "diabetes": rng.integers(0, 2, n),
            "dementia": rng.integers(0, 2, n),
            "d.time": rng.integers(4, 2000, n),
            "death": rng.integers(0, 2, n),
            # A variable known only after day 3: it must never reach the model.
            "hospdead": rng.integers(0, 2, n),
        }
    )


def test_cohort_keeps_only_patients_followed_past_day_3():
    raw = make_raw_data()
    raw.loc[[0, 1], "d.time"] = [2, 3]

    cohort = build_cohort(raw)

    assert not cohort["id"].isin([0, 1]).any()
    assert (cohort["duration"] > 0).all()


def test_duration_starts_at_day_3():
    raw = make_raw_data()
    raw.loc[5, "d.time"] = 103

    cohort = build_cohort(raw)

    assert cohort.loc[cohort["id"] == 5, "duration"].item() == 100


def test_impossible_values_become_missing():
    raw = make_raw_data()
    raw.loc[0, "meanbp"] = 0
    raw.loc[1, "alb"] = 29

    cohort = build_cohort(raw).set_index("id")

    assert np.isnan(cohort.loc[0, "meanbp"])
    assert np.isnan(cohort.loc[1, "alb"])


def test_no_leakage_columns_in_cohort():
    cohort = build_cohort(make_raw_data())

    assert set(cohort.columns) == {"id", *FEATURES, "duration", "event"}


def test_splits_do_not_share_patients():
    cohort = build_cohort(make_raw_data())
    splits = split_cohort(cohort)

    ids = pd.concat([data["id"] for data in splits.values()])

    assert ids.is_unique
    assert len(ids) == len(cohort)