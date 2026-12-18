"""Data loading and validation helpers for Team C."""
from pathlib import Path
import numpy as np
import pandas as pd

from .constants import ASSETS, DATE_COLUMN, PERCENT_TO_DECIMAL


def load_weekly_returns(csv_path, assets=ASSETS):
    """
    Load Team B's weekly_returns_pct.csv.

    Source values are percentage points (e.g. 2.0 = 2%).
    Returned DataFrame contains decimal returns (e.g. 0.02 = 2%).
    NIFTY50 is deliberately not included in the portfolio asset columns.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Returns CSV not found: {path}")

    raw = pd.read_csv(path)
    required = [DATE_COLUMN, *assets]
    missing = [col for col in required if col not in raw.columns]
    if missing:
        raise ValueError(f"Missing required columns in returns CSV: {missing}")

    raw[DATE_COLUMN] = pd.to_datetime(raw[DATE_COLUMN], errors="coerce")
    if raw[DATE_COLUMN].isna().any():
        raise ValueError("Some week_ending values could not be parsed as dates.")
    if raw[DATE_COLUMN].duplicated().any():
        raise ValueError("Duplicate week_ending rows found in returns CSV.")

    data = raw.set_index(DATE_COLUMN)[list(assets)].sort_index()
    data = data.apply(pd.to_numeric, errors="coerce") / PERCENT_TO_DECIMAL

    if data.dropna(how="all").empty:
        raise ValueError("No usable stock return observations found.")

    return data


def select_training_period(returns, start="2017-01-01", end="2022-12-31"):
    """Select the agreed chronological training period and remove incomplete rows."""
    selected = returns.loc[start:end].dropna(how="any")
    if selected.empty:
        raise ValueError(
            f"No complete return rows found between {start} and {end}."
        )
    return selected
