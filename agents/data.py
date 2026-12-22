"""Data agent: loads the CSV dataset and computes profile statistics via pandas."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from state import ResearchState
from stats_engine import profile_dataset


def data_node(state: ResearchState) -> dict[str, Any]:
    """Load the CSV file and compute its structural and statistical profile."""
    data_path = Path(state["data_path"])
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)
    profile = profile_dataset(df)
    log = list(state.get("execution_log", []))
    log.append("data")
    return {
        "data_profile": profile,
        "execution_log": log,
    }
