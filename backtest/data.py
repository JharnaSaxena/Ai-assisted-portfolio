"""Load Team B's dataset and Team D's predictions as wide (week x ticker) tables.

All returned tables are in DECIMAL units (0.01 = +1%). Rows are indexed by
`week_ending` (the decision date t). `targets` holds the return of week t+1.
"""
import pandas as pd

from . import config


def load_dataset(path=config.MODEL_DATASET):
    """Return dict with returns, targets, nifty_next and splits (all decimal)."""
    df = pd.read_csv(path, parse_dates=["week_ending"])

    def wide(col):
        return df.pivot(index="week_ending", columns="ticker", values=col).sort_index() / 100.0

    weeks = df.drop_duplicates("week_ending").set_index("week_ending").sort_index()
    nifty = weeks["nifty_ret_1w"] / 100.0
    return {
        "returns": wide("ret_1w"),           # known at end of week t
        "targets": wide("target_ret_next"),  # realised in week t+1
        "nifty_next": nifty.shift(-1),        # Nifty 50 return in week t+1
        "splits": weeks["split"],
    }


def load_predictions(path=config.PREDICTIONS, column="nn_pred_pct"):
    """Team D prediction for week t+1, made at the end of week t (decimal)."""
    df = pd.read_csv(path, parse_dates=["week_ending"])
    if column not in df.columns:
        raise ValueError(f"{column!r} not in {path}. Columns: {list(df.columns)}")
    return df.pivot(index="week_ending", columns="ticker", values=column).sort_index() / 100.0
