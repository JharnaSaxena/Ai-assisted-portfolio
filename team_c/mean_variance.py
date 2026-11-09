"""Model B: Historical Mean-Variance Portfolio."""
import pandas as pd

from .optimizer import optimize_portfolio


def fit_mean_variance(
    historical_returns,
    risk_aversion=5.0,
    max_weight=0.30,
):
    """
    Estimate expected returns and covariance from historical DECIMAL returns,
    then optimize portfolio weights.

    IMPORTANT: supply only data available at the portfolio formation date.
    """
    if not isinstance(historical_returns, pd.DataFrame):
        raise TypeError("historical_returns must be a pandas DataFrame.")
    if historical_returns.empty:
        raise ValueError("historical_returns is empty.")

    clean = historical_returns.dropna(how="any")
    if len(clean) < 2:
        raise ValueError("At least two complete observations are required.")

    expected_returns = clean.mean()
    covariance = clean.cov()

    result = optimize_portfolio(
        expected_returns=expected_returns.to_numpy(),
        covariance=covariance.to_numpy(),
        risk_aversion=risk_aversion,
        max_weight=max_weight,
    )

    result["weights"] = pd.Series(
        result["weights"],
        index=clean.columns,
        name="weight",
    )
    result["expected_returns"] = expected_returns
    result["covariance"] = covariance
    result["observations_used"] = int(len(clean))
    return result
