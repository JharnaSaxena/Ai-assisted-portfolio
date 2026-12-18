"""Back-test correctness and leakage checks for Team E.  Run:  python -m pytest -q tests"""
import numpy as np
import pandas as pd
import pytest

from backtest.backtest import run_backtest, run_comparison
from backtest.metrics import compute_metrics, max_drawdown, verify_constraints
from backtest.strategies import ai_assisted_mv, equal_weight, traditional_mv


def _data(n_weeks=120, n_stocks=5, seed=0):
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2020-01-03", periods=n_weeks, freq="W-FRI")
    cols = [f"S{i}" for i in range(n_stocks)]
    returns = pd.DataFrame(rng.normal(0.002, 0.03, (n_weeks, n_stocks)), index=weeks, columns=cols)
    targets = returns.shift(-1)
    splits = pd.Series(np.where(np.arange(n_weeks) < 80, "train", "test"), index=weeks)
    splits.iloc[-1] = "none"  # last week has no target
    return {"returns": returns, "targets": targets, "splits": splits,
            "nifty_next": returns.mean(axis=1).shift(-1)}


def test_realised_return_is_next_week():
    data = _data()
    w, r = run_backtest(data, equal_weight, split="test")
    t = r.index[0]
    nxt = data["returns"].index[data["returns"].index.get_loc(t) + 1]
    assert np.isclose(r.iloc[0], data["returns"].loc[nxt].mean())


def test_history_never_includes_the_future():
    data = _data()
    seen = []

    def spy(pred, hist, **_):
        seen.append(hist.index.max())
        return equal_weight(pred, hist)

    _, r = run_backtest(data, spy, split="test")
    assert all(h == t for h, t in zip(seen, r.index))


def test_future_change_does_not_alter_past_weights():
    data = _data()
    w1, _ = run_backtest(data, traditional_mv, split="test")
    data2 = {**data, "returns": data["returns"].copy()}
    data2["returns"].iloc[-5:] += 0.5
    data2["targets"] = data2["returns"].shift(-1)
    w2, _ = run_backtest(data2, traditional_mv, split="test")
    cutoff = data["returns"].index[-6]
    assert np.allclose(w1.loc[:cutoff], w2.loc[:cutoff])


def test_ai_with_trailing_mean_equals_traditional():
    data = _data()
    trailing = data["returns"].rolling(52).mean()
    w_t, _ = run_backtest(data, traditional_mv, split="test")
    w_a, _ = run_backtest(data, ai_assisted_mv, trailing, split="test")
    assert np.allclose(w_t, w_a, atol=1e-6)


def test_missing_prediction_raises():
    data = _data()
    pred = data["returns"] * 0
    pred.iloc[100, 0] = np.nan
    with pytest.raises(ValueError):
        run_backtest(data, ai_assisted_mv, pred, split="test")


def test_constraints_hold_for_all_strategies():
    data = _data()
    results, _ = run_comparison(data, data["targets"], split="test")
    for res in results.values():
        assert verify_constraints(res["weights"]).all()


def test_metrics_on_known_series():
    r = pd.Series([0.10, -0.50, 0.20])
    assert np.isclose(max_drawdown(r), -0.5)
    m = compute_metrics(r)
    assert np.isclose(m["cumulative_return"], 1.1 * 0.5 * 1.2 - 1)
    assert m["worst_week"] == -0.5 and m["n_weeks"] == 3
