"""The three strategies. Each maps (predictions at t, last 52 weeks) -> weights.

Traditional MV and AI-assisted MV call the SAME optimizer (Team C's
`optimize_portfolio`) with the same covariance, lambda and cap. They differ only
in the expected-return vector, so any performance gap is due to the forecasts.
"""
import numpy as np
import pandas as pd

from traditional_models.optimizer import optimize_portfolio

from . import config


def equal_weight(pred, hist, **_):
    n = hist.shape[1]
    return pd.Series(np.full(n, 1.0 / n), index=hist.columns)


def _mean_variance(mu, hist, risk_aversion, max_weight):
    cov = hist.cov().to_numpy()
    result = optimize_portfolio(mu.to_numpy(), cov, risk_aversion=risk_aversion, max_weight=max_weight)
    return pd.Series(result["weights"], index=hist.columns)


def traditional_mv(pred, hist, risk_aversion=config.RISK_AVERSION, max_weight=config.MAX_WEIGHT):
    """Expected return = average of the last 52 weekly returns."""
    return _mean_variance(hist.mean(), hist, risk_aversion, max_weight)


def ai_assisted_mv(pred, hist, risk_aversion=config.RISK_AVERSION, max_weight=config.MAX_WEIGHT):
    """Expected return = Team D's neural-network prediction for next week."""
    if pred is None or pred.reindex(hist.columns).isna().any():
        raise ValueError("Missing neural-network prediction for a decision week.")
    return _mean_variance(pred.reindex(hist.columns), hist, risk_aversion, max_weight)


STRATEGIES = {
    "EqualWeight": equal_weight,
    "TraditionalMV": traditional_mv,
    "AIAssistedMV": ai_assisted_mv,
}
