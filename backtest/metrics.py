"""Performance metrics on weekly decimal returns, and constraint checks."""
import numpy as np
import pandas as pd

from .config import MAX_WEIGHT, WEEKS_PER_YEAR


def max_drawdown(r):
    wealth = (1 + r).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def compute_metrics(r, rf_weekly=0.0):
    excess = r - rf_weekly
    sd = excess.std()
    return {
        "cumulative_return": float((1 + r).prod() - 1),
        "annualized_return": float((1 + r).prod() ** (WEEKS_PER_YEAR / len(r)) - 1),
        "annualized_volatility": float(r.std() * np.sqrt(WEEKS_PER_YEAR)),
        "sharpe_ratio": float(excess.mean() / sd * np.sqrt(WEEKS_PER_YEAR)) if sd > 0 else np.nan,
        "worst_week": float(r.min()),
        "max_drawdown": max_drawdown(r),
        "n_weeks": int(len(r)),
    }


def avg_turnover(weights):
    """Average one-way weekly turnover (ignores drift between rebalances)."""
    return float(weights.diff().abs().sum(axis=1).iloc[1:].mean() / 2) if len(weights) > 1 else 0.0


def verify_constraints(weights, max_weight=MAX_WEIGHT, tol=1e-6):
    """True for each week where sum=1, no shorts and every weight <= cap."""
    return pd.DataFrame({
        "sum_ok": (weights.sum(axis=1) - 1).abs() < tol,
        "long_only_ok": weights.min(axis=1) >= -tol,
        "cap_ok": weights.max(axis=1) <= max_weight + tol,
    }).all(axis=1)


def format_table(table):
    out = table.copy()
    for c in ["cumulative_return", "annualized_return", "annualized_volatility",
              "worst_week", "max_drawdown", "avg_turnover"]:
        if c in out:
            out[c] = (out[c] * 100).map("{:.2f}%".format)
    if "sharpe_ratio" in out:
        out["sharpe_ratio"] = out["sharpe_ratio"].map("{:.3f}".format)
    if "n_weeks" in out:
        out["n_weeks"] = out["n_weeks"].astype(int)
    return out
