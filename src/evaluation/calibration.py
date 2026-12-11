"""Check 90-day calibration: do predicted probabilities match observed survival?"""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

from src.data.features import PREPROCESSOR_PATH
from src.data.preprocessing import PROJECT_ROOT
from src.evaluation.evaluate import TIMES, predict_all_models
from src.models.cox import load_split

HORIZON = 90
N_BINS = 5
MODELS = ["Cox stratified", "Random Survival Forest", "Bayesian (group k)","Bayesian LogNormal"]
FIGURE_PATH = PROJECT_ROOT / "docs" / "figures" / "calibration_90.png"


def calibration_table(predicted, validation) -> pd.DataFrame:
    """Group patients by predicted survival and compare with Kaplan-Meier."""
    # Quantile bins give every group about the same number of patients.
    bins = pd.qcut(predicted, N_BINS, labels=False, duplicates="drop")

    rows = []
    for b in np.unique(bins):
        mask = bins == b
        # Kaplan-Meier handles censoring correctly within each group.
        km = KaplanMeierFitter().fit(
            validation.loc[mask, "duration"], validation.loc[mask, "event"]
        )
        rows.append({
            "patients": int(mask.sum()),
            "predicted": predicted[mask].mean(),
            "observed": km.survival_function_at_times(HORIZON).iloc[0],
        })
    return pd.DataFrame(rows)


def main() -> None:
    """Print calibration tables and save the calibration plot."""
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    train = load_split("train", preprocessor)
    validation = load_split("validation", preprocessor)
    predictions = predict_all_models(train, validation)
    horizon_index = int(np.where(TIMES == HORIZON)[0][0])

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")

    for name in MODELS:
        table = calibration_table(predictions[name][:, horizon_index], validation)
        print(f"\n{name}")
        print(table.round(3).to_string(index=False))
        ax.plot(table["predicted"], table["observed"], marker="o", label=name)

    ax.set(
        xlabel=f"Predicted {HORIZON}-day survival",
        ylabel=f"Observed {HORIZON}-day survival",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend()
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()