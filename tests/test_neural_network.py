"""Leakage and correctness checks for the Stage 4 pipeline.  Run:  python -m pytest -q tests"""
import numpy as np
import pandas as pd
import pytest

from neural_network.nn_pipeline import (
    TARGET, Config, Preprocessor, add_benchmarks, bucket_returns, cs_rank, metrics, weekly_ic,
)


def _panel(n_weeks=120, n_stocks=6, seed=0):
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2022-01-07", periods=n_weeks, freq="W-FRI")
    rows = []
    for t in range(n_stocks):
        r = rng.normal(0.2, 3, n_weeks)
        for i, w in enumerate(weeks):
            rows.append({"week_ending": w, "ticker": f"S{t}", "ret_1w": r[i],
                         "ret_4w": r[max(0, i - 3):i + 1].sum(), "vol_8w": abs(r[i]) + 1,
                         "nifty_ret_1w": 0.1 * i % 3, "volume_ratio_8w": 1 + 0.01 * t,
                         TARGET: r[i + 1] if i + 1 < n_weeks else np.nan})
    df = pd.DataFrame(rows).dropna()
    df["split"] = np.where(df.week_ending < "2023-06-01", "train", "val")
    return df


def test_scaler_uses_training_rows_only():
    df = _panel()
    train = df[df.split == "train"]
    cfg = Config("portfolio8", "raw", "zscore", False, (8,), 1e-3)
    p = Preprocessor(cfg).fit(train)
    df.loc[df.split == "val", "ret_1w"] += 1000          # wildly change validation data
    p2 = Preprocessor(cfg).fit(df[df.split == "train"])
    assert np.allclose(p.mean_, p2.mean_) and np.allclose(p.std_, p2.std_)
    assert np.allclose([p.lo_, p.hi_], [p2.lo_, p2.hi_])


def test_cross_sectional_rank_uses_same_week_only():
    df = _panel()
    a = cs_rank(df, ["ret_1w"])
    later = df.week_ending > df.week_ending.min()
    df2 = df.copy()
    df2.loc[later, "ret_1w"] *= -5                      # change every other week
    b = cs_rank(df2, ["ret_1w"])
    first = ~later
    assert np.allclose(a[first], b[first])
    assert a["ret_1w"].between(-1, 1).all()


def test_relative_target_is_demeaned_within_week():
    df = _panel()
    p = Preprocessor(Config("portfolio8", "relative", "zscore", False, (8,), 1e-3)).fit(df)
    y = pd.Series(p._target(df), index=df.index)
    assert np.allclose(y.groupby(df.week_ending).mean(), 0, atol=1e-9)


def test_benchmark_and_momentum_use_only_past_rows():
    df = _panel()
    wide = df.pivot(index="week_ending", columns="ticker", values="ret_1w")
    full = add_benchmarks(df, wide, window=20)
    cut_week = wide.index[60]
    trunc = add_benchmarks(df[df.week_ending <= cut_week], wide.loc[:cut_week], window=20)
    a = full[full.week_ending == cut_week].set_index("ticker")[["bench_hist52", "mom_52w"]]
    b = trunc[trunc.week_ending == cut_week].set_index("ticker")[["bench_hist52", "mom_52w"]]
    assert np.allclose(a, b)
    s0 = wide["S0"]
    assert np.isclose(a.loc["S0", "bench_hist52"], s0.loc[:cut_week].tail(20).mean())


def test_metrics_on_known_values():
    df = pd.DataFrame({"week_ending": pd.to_datetime(["2025-01-03"] * 5),
                       "ticker": list("ABCDE"), TARGET: [1.0, 2.0, 3.0, 4.0, 5.0],
                       "p": [1.5, 1.5, 3.5, 3.5, 5.5]})
    m = metrics(df, "p")
    assert np.isclose(m["MAE"], 0.5) and np.isclose(m["RMSE"], 0.5)
    assert np.isclose(m["direction_acc_%"], 100)
    assert weekly_ic(df, "p").iloc[0] > 0.9
    b = bucket_returns(df, "p", 5)
    assert list(b["mean_next_week_ret_%"]) == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_real_dataset_embargo_and_splits():
    from pathlib import Path
    path = Path("Data/data_out_universe/universe_dataset.csv")
    if not path.exists():
        pytest.skip("universe dataset not built")
    from neural_network.nn_pipeline import load_universe
    df = load_universe(str(path))
    for split, end in [("train", "2022-12-31"), ("val", "2024-12-31")]:
        ok = df[(df.split == split) & df.embargo_ok]
        assert (ok.week_ending + pd.Timedelta(days=7)).max() <= pd.Timestamp(end)
    assert df.groupby("split").week_ending.max()["train"] < df.groupby("split").week_ending.min()["val"]
    assert df.groupby("split").week_ending.max()["val"] < df.groupby("split").week_ending.min()["test"]
    assert df.in_portfolio.groupby(df.ticker).first().sum() == 8
