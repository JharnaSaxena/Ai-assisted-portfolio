"""Model A: Equal Weight Portfolio."""
import numpy as np
import pandas as pd


def equal_weights(asset_names):
    """
    Give every asset the same target weight.

    Example: 8 assets -> 1/8 = 0.125 = 12.5% per asset.
    Returns a Pandas Series indexed by asset name.
    """
    names = list(asset_names)
    if len(names) == 0:
        raise ValueError("At least one asset is required.")
    if len(set(names)) != len(names):
        raise ValueError("Asset names must be unique.")

    return pd.Series(
        np.repeat(1.0 / len(names), len(names)),
        index=names,
        name="weight",
        dtype=float,
    )


def portfolio_returns(returns, weights):
    """
    Calculate period returns for a target-weight portfolio.

    Each row is calculated as the weighted sum of that period's asset returns.
    When the same target weights are applied to every row, this represents
    periodic rebalancing back to those target weights (frictionless; no costs).

    `returns` must contain decimal returns, not percentage points.
    """
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("returns must be a pandas DataFrame.")

    if isinstance(weights, pd.Series):
        missing = [c for c in returns.columns if c not in weights.index]
        if missing:
            raise ValueError(f"Weights missing assets: {missing}")
        w = weights.reindex(returns.columns).to_numpy(dtype=float)
    else:
        w = np.asarray(weights, dtype=float).reshape(-1)

    if len(w) != returns.shape[1]:
        raise ValueError("Number of weights must match return columns.")
    if not np.isfinite(w).all():
        raise ValueError("Weights must be finite.")
    if not np.isclose(w.sum(), 1.0, atol=1e-8):
        raise ValueError("Portfolio weights must sum to 1.")

    values = returns.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Returns contain NaN or infinite values; clean them first.")

    return pd.Series(
        values @ w,
        index=returns.index,
        name="portfolio_return",
    )


def performance_summary(portfolio_return_series):
    """
    Summarize a sequence of decimal portfolio returns.
    Returns weekly mean/volatility and compounded cumulative return.
    """
    r = pd.Series(portfolio_return_series).dropna().astype(float)
    if r.empty:
        raise ValueError("No valid portfolio returns supplied.")

    cumulative_return = float((1.0 + r).prod() - 1.0)
    weekly_volatility = float(r.std(ddof=1)) if len(r) > 1 else float("nan")

    return {
        "observations": int(r.count()),
        "mean_weekly_return": float(r.mean()),
        "weekly_volatility": weekly_volatility,
        "cumulative_return": cumulative_return,
    }
