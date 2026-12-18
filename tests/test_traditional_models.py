import numpy as np
import pandas as pd

from traditional_models.equal_weight import equal_weights, portfolio_returns
from traditional_models.optimizer import optimize_portfolio
from traditional_models.mean_variance import fit_mean_variance


def test_equal_weights_sum_to_one():
    weights = equal_weights(["A", "B", "C", "D"])
    assert np.isclose(weights.sum(), 1.0)
    assert np.allclose(weights.to_numpy(), 0.25)


def test_portfolio_returns():
    returns = pd.DataFrame({"A": [0.10], "B": [0.00]})
    weights = pd.Series({"A": 0.5, "B": 0.5})
    result = portfolio_returns(returns, weights)
    assert np.isclose(result.iloc[0], 0.05)


def test_optimizer_constraints():
    mu = np.array([0.01, 0.008, 0.006, 0.004])
    cov = np.array([
        [0.0004, 0.0001, 0.00005, 0.00002],
        [0.0001, 0.0003, 0.00004, 0.00002],
        [0.00005, 0.00004, 0.0002, 0.00003],
        [0.00002, 0.00002, 0.00003, 0.0001],
    ])
    result = optimize_portfolio(mu, cov, risk_aversion=5.0, max_weight=0.30)
    w = result["weights"]
    assert np.isclose(w.sum(), 1.0, atol=1e-8)
    assert np.all(w >= -1e-8)
    assert np.all(w <= 0.30 + 1e-8)


def test_mean_variance_returns_named_weights():
    rng = np.random.default_rng(7)
    data = pd.DataFrame(
        rng.normal(0.001, 0.01, size=(80, 4)),
        columns=["A", "B", "C", "D"],
    )
    result = fit_mean_variance(data, risk_aversion=5.0, max_weight=0.30)
    assert list(result["weights"].index) == ["A", "B", "C", "D"]
    assert np.isclose(result["weights"].sum(), 1.0, atol=1e-8)
