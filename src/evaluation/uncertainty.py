"""Posterior uncertainty and performance across patient subgroups (test set)."""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from sksurv.metrics import brier_score

from src.data.features import PREPROCESSOR_PATH
from src.data.preprocessing import PROCESSED_DIR, PROJECT_ROOT
from src.inference.posterior import load_posterior, predict_survival_samples
from src.models.cox import load_split
from src.models.random_survival_forest import to_xy

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURE_PATH = PROJECT_ROOT / "docs" / "figures" / "uncertainty_by_subgroup.png"
HORIZON = 90


def add_subgroups(data: pd.DataFrame) -> pd.DataFrame:
    """Add readable subgroup labels."""
    data = data.copy()
    data["age_group"] = np.where(data["age"] < 65, "under 65", "65 and over")
    data["dementia_group"] = np.where(data["dementia"] == 1, "dementia", "no dementia")
    return data


def summarize(column, patients, train, y_train, y_test) -> pd.DataFrame:
    """Report size, outcomes, accuracy, and uncertainty for each subgroup."""
    train_counts = train[column].value_counts()
    rows = []
    for value, group in patients.groupby(column):
        index = group.index.to_numpy()

        # Observed survival from Kaplan-Meier, which handles censoring.
        km = KaplanMeierFitter().fit(group["duration"], group["event"])
        _, brier = brier_score(
            y_train, y_test[index], group[["survival"]].to_numpy(), [HORIZON]
        )

        rows.append({
            "subgroup": value,
            "train_n": int(train_counts[value]),
            "test_n": len(group),
            "events": int(group["event"].sum()),
            "censored_pct": 100 * (1 - group["event"].mean()),
            "predicted_90d": group["survival"].mean(),
            "observed_90d": km.survival_function_at_times(HORIZON).iloc[0],
            "ci_width": group["ci_width"].mean(),
            "brier_90": brier[0],
        })
    return pd.DataFrame(rows).sort_values("train_n")


def main() -> None:
    """Compute per-patient credible intervals and summarize them by subgroup."""
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    _, y_train = to_xy(load_split("train", preprocessor))
    test_features, y_test = to_xy(load_split("test", preprocessor))

    train = add_subgroups(pd.read_csv(PROCESSED_DIR / "train.csv"))
    patients = add_subgroups(pd.read_csv(PROCESSED_DIR / "test.csv"))

    # 1,000 posterior samples of S(90) for every test patient.
    posterior = load_posterior(ARTIFACTS_DIR / "posterior_lognormal.nc", thin=4)
    samples = predict_survival_samples(
        posterior, test_features, patients["dzgroup"].to_numpy(), [HORIZON]
    )[:, :, 0]

    # The posterior mean is the prediction; the interval width measures uncertainty.
    lower, upper = np.percentile(samples, [2.5, 97.5], axis=0)
    patients["survival"] = samples.mean(axis=0)
    patients["ci_width"] = upper - lower

    tables = {}
    for column in ["dzgroup", "age_group", "dementia_group"]:
        tables[column] = summarize(column, patients, train, y_train, y_test)
        print(f"\n=== {column} ===")
        print(tables[column].round(3).to_string(index=False))

    # Does uncertainty shrink as a subgroup has more training data?
    combined = pd.concat(tables.values())
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(combined["train_n"], combined["ci_width"])
    for _, row in combined.iterrows():
        ax.annotate(row["subgroup"], (row["train_n"], row["ci_width"]), fontsize=8)
    ax.set(
        xlabel="Number of training patients in subgroup",
        ylabel="Mean width of 95% credible interval (90-day survival)",
        xscale="log",
    )
    fig.savefig(FIGURE_PATH, dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()