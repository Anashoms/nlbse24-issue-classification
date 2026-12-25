"""Data loading utilities for the NLBSE'24 issue report classification dataset."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
LABELS = ["bug", "feature", "question"]
REPOS = ["bitcoin/bitcoin", "facebook/react", "microsoft/vscode",
         "opencv/opencv", "tensorflow/tensorflow"]
SEED = 42


def load_split(name: str) -> pd.DataFrame:
    """Load 'train' or 'test' and build the model input `text` (title + body)."""
    df = pd.read_csv(RAW / f"issues_{name}.csv", keep_default_na=False)
    df["text"] = df["title"].str.strip() + "\n" + df["body"].str.strip()
    return df
