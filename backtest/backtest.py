"""Weekly walk-forward back-test.

At each decision date t in the chosen split:
  1. history  = returns for weeks t-51 .. t   (only information known at t)
  2. weights  = strategy(prediction made at t, history)
  3. realised = weights . returns of week t+1 (the `targets` row for t)
No transaction costs; weights are fully rebalanced every week.
"""
import pandas as pd

from . import config
from .metrics import compute_metrics
from .strategies import STRATEGIES


def run_backtest(data, strategy, predictions=None, split="test",
                 lookback=config.LOOKBACK_WEEKS, **strategy_kwargs):
    returns, targets = data["returns"], data["targets"]
    dates = data["splits"].index[data["splits"] == split]

    weights, realised = {}, {}
    for t in dates:
        hist = returns.loc[:t].tail(lookback)
        r_next = targets.loc[t, hist.columns]
        if len(hist) < lookback or hist.isna().any().any() or r_next.isna().any():
            raise ValueError(f"Incomplete data at {t.date()}; the dataset should have none.")
        pred = None if predictions is None else predictions.loc[t]
        w = strategy(pred, hist, **strategy_kwargs)
        weights[t] = w
        realised[t] = float(w @ r_next)

    weights = pd.DataFrame(weights).T.rename_axis("decision_week")
    realised = pd.Series(realised, name="portfolio_return").rename_axis("decision_week")
    return weights, realised


def run_comparison(data, predictions, split="test", rf_weekly=config.RISK_FREE_WEEKLY,
                   strategies=STRATEGIES, **strategy_kwargs):
    """Run every strategy on identical dates. Returns (results dict, metrics table)."""
    results = {}
    for name, fn in strategies.items():
        kwargs = {} if name == "EqualWeight" else strategy_kwargs
        w, r = run_backtest(data, fn, predictions, split=split, **kwargs)
        results[name] = {"weights": w, "returns": r, "metrics": compute_metrics(r, rf_weekly)}
    table = pd.DataFrame({n: res["metrics"] for n, res in results.items()}).T
    return results, table
