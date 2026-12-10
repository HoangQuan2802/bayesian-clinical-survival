"""Download the SUPPORT2 dataset from the UCI Machine Learning Repository."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from ucimlrepo import fetch_ucirepo

DATASET_ID = 880
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PATH = RAW_DIR / "support2.csv"
METADATA_PATH = RAW_DIR / "support2_metadata.json"
VARIABLES_PATH = RAW_DIR / "support2_variables.csv"


def compute_sha256(path: Path) -> str:
    """Return the SHA-256 checksum of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_support2() -> None:
    """Fetch SUPPORT2 and save the data, variable table, and provenance metadata."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    dataset = fetch_ucirepo(id=DATASET_ID)
    df = dataset.data.original

    df.to_csv(DATA_PATH, index=False)
    dataset.variables.to_csv(VARIABLES_PATH, index=False)

    metadata = {
        "source": "UCI Machine Learning Repository",
        "dataset_id": DATASET_ID,
        "name": dataset.metadata.name,
        "url": "https://archive.ics.uci.edu/dataset/880/support2",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_rows": df.shape[0],
        "n_columns": df.shape[1],
        "sha256": compute_sha256(DATA_PATH),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved {df.shape[0]} rows x {df.shape[1]} columns to {DATA_PATH}")
    print(f"SHA-256: {metadata['sha256']}")


if __name__ == "__main__":
    download_support2()