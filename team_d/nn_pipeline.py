"""
Team D - Stage 4 library: data preparation, feedforward network, evaluation.

Units: every return here is in PERCENT (1.0 = +1%), as in Team B's files.

Leakage rules enforced in this file
-----------------------------------
* Splits are chronological (train 2017-22, val 2023-24, test 2025-Sep 2026), by week_ending t.
* Embargo: a row whose TARGET week (t+1) falls after its split's end date is not used for
  fitting or model selection (the last train row's target lies in January 2023, etc.).
* Feature scaling and target winsorisation limits are fitted on TRAINING rows only.
* Cross-sectional transforms (ranks, demeaned target) use only stocks in the SAME week.
* The test split is never touched by fit(), early stopping or model selection.
"""
from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor

FEATURES = ["ret_1w", "ret_4w", "vol_8w", "nifty_ret_1w", "volume_ratio_8w"]
STOCK_FEATURES = ["ret_1w", "ret_4w", "vol_8w", "volume_ratio_8w"]   # vary across stocks in a week
MOM = "mom_52w"   # optional 6th feature: compounded return over the last 52 weeks (known at t)
TARGET = "target_ret_next"
SPLIT_END = {"train": "2022-12-31", "val": "2024-12-31", "test": "2026-09-30"}


# =============================================================================
# DATA
# =============================================================================
def load_universe(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["week_ending"])
    df["in_portfolio"] = df["in_portfolio"].astype(str).str.lower().eq("true")
    # embargo flag: target week (t + 7 days) must lie inside the row's own split
    end = df["split"].map({k: pd.Timestamp(v) for k, v in SPLIT_END.items()})
    df["embargo_ok"] = (df["week_ending"] + pd.Timedelta(days=7)) <= end
    return df.sort_values(["week_ending", "ticker"]).reset_index(drop=True)


def add_benchmarks(df: pd.DataFrame, wide_returns_pct: pd.DataFrame, window: int = 52) -> pd.DataFrame:
    """Brief's simple benchmark: mean of the previous 52 completed weekly returns (rows <= t)."""
    hist = wide_returns_pct.rolling(window, min_periods=window - 12).mean()
    long = hist.stack().rename("bench_hist52").reset_index()
    long.columns = ["week_ending", "ticker", "bench_hist52"]
    out = df.merge(long, on=["week_ending", "ticker"], how="left")
    # 52-week momentum (Gu, Kelly & Xiu's mom12m analogue): uses weeks t-51..t only
    logr = np.log1p(wide_returns_pct / 100)
    mom = (np.expm1(logr.rolling(window, min_periods=window - 12).sum()) * 100).stack().reset_index()
    mom.columns = ["week_ending", "ticker", MOM]
    return out.merge(mom, on=["week_ending", "ticker"], how="left")


def cs_rank(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Rank each column within its week, mapped to [-1, 1] (Gu, Kelly & Xiu 2020 style)."""
    r = df.groupby("week_ending")[cols].rank(method="average")
    n = df.groupby("week_ending")[cols[0]].transform("count")
    return 2 * (r.sub(1).div((n - 1).clip(lower=1), axis=0)) - 1


@dataclass(frozen=True)
class Config:
    universe: str        # "portfolio8" | "nifty2017"
    target: str          # "raw" | "relative" (return minus same-week cross-sectional mean)
    features: str        # "zscore" | "csrank"
    momentum: bool       # add mom_52w as a 6th input
    hidden: tuple        # hidden layer sizes
    alpha: float         # L2 penalty
    lr: float = 1e-3
    batch: int = 256
    max_epochs: int = 150
    patience: int = 12

    def name(self) -> str:
        h = "-".join(map(str, self.hidden))
        m = "+mom" if self.momentum else ""
        return f"{self.universe}|{self.target}|{self.features}{m}|h{h}|a{self.alpha:g}"

    def inputs(self) -> list[str]:
        return FEATURES + ([MOM] if self.momentum else [])


class Preprocessor:
    """Fitted on TRAINING rows of the chosen universe only."""

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def fit(self, train: pd.DataFrame) -> "Preprocessor":
        cols = self.cfg.inputs()
        self.mean_ = train[cols].mean()
        self.std_ = train[cols].std(ddof=0)
        y = self._target(train)
        self.lo_, self.hi_ = np.nanpercentile(y, [1, 99])          # winsorisation limits (train only)
        self.y_mean_ = float(np.nanmean(train[TARGET]))             # used to put relative preds on return scale
        return self

    def X(self, df: pd.DataFrame) -> np.ndarray:
        cols = self.cfg.inputs()
        if self.cfg.features == "zscore":
            Z = (df[cols] - self.mean_) / self.std_
        else:  # stock features ranked within the week; market feature (same for all stocks) z-scored
            Z = cs_rank(df, [c for c in cols if c != "nifty_ret_1w"])
            Z["nifty_ret_1w"] = (df["nifty_ret_1w"] - self.mean_["nifty_ret_1w"]) / self.std_["nifty_ret_1w"]
            Z = Z[cols]
        # rare missing momentum values (e.g. after a removed corporate-action week) -> 0 = train mean / median rank
        return Z.fillna(0.0).to_numpy(dtype=np.float64)

    def _target(self, df: pd.DataFrame) -> np.ndarray:
        y = df[TARGET]
        if self.cfg.target == "relative":
            y = y - df.groupby("week_ending")[TARGET].transform("mean")
        return y.to_numpy(dtype=np.float64)

    def y(self, df: pd.DataFrame) -> np.ndarray:
        """Training label: winsorised at train 1%/99% so a few crash weeks do not dominate MSE."""
        return np.clip(self._target(df), self.lo_, self.hi_)

    def to_return_scale(self, pred: np.ndarray) -> np.ndarray:
        """Relative predictions + a constant (train mean). A constant shift does NOT change
        mean-variance weights (weights sum to 1), it only makes RMSE comparable."""
        return pred + self.y_mean_ if self.cfg.target == "relative" else pred


# =============================================================================
# MODEL: feedforward network with chronological early stopping
# =============================================================================
def train_mlp(Xtr, ytr, Xva, yva, cfg: Config, seed: int):
    """Adam on squared error, one epoch per partial_fit call. Keeps the weights of the epoch with
    the lowest validation MSE (early stopping, patience cfg.patience)."""
    net = MLPRegressor(hidden_layer_sizes=cfg.hidden, activation="relu", solver="adam",
                       alpha=cfg.alpha, batch_size=cfg.batch, learning_rate_init=cfg.lr,
                       shuffle=True, random_state=seed)
    best, best_loss, best_epoch, wait = None, np.inf, 0, 0
    hist = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for epoch in range(1, cfg.max_epochs + 1):
            net.partial_fit(Xtr, ytr)
            tr_loss = float(np.mean((net.predict(Xtr) - ytr) ** 2))
            va_loss = float(np.mean((net.predict(Xva) - yva) ** 2))
            hist.append((epoch, tr_loss, va_loss))
            if va_loss < best_loss - 1e-6:
                best, best_loss, best_epoch, wait = copy.deepcopy(net), va_loss, epoch, 0
            else:
                wait += 1
                if wait >= cfg.patience:
                    break
    return best, best_epoch, pd.DataFrame(hist, columns=["epoch", "train_mse", "val_mse"])


def train_fixed_epochs(X, y, cfg: Config, seed: int, epochs: int):
    net = MLPRegressor(hidden_layer_sizes=cfg.hidden, activation="relu", solver="adam",
                       alpha=cfg.alpha, batch_size=cfg.batch, learning_rate_init=cfg.lr,
                       shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for _ in range(max(1, epochs)):
            net.partial_fit(X, y)
    return net


class Ensemble:
    """Average of several networks that differ only in random seed (reduces seed noise)."""

    def __init__(self, cfg: Config, seeds):
        self.cfg, self.seeds = cfg, list(seeds)

    def fit(self, df: pd.DataFrame) -> "Ensemble":
        uni = universe_rows(df, self.cfg.universe)
        tr = uni[(uni.split == "train") & uni.embargo_ok]
        va = uni[(uni.split == "val") & uni.embargo_ok]
        self.prep = Preprocessor(self.cfg).fit(tr)
        Xtr, ytr = self.prep.X(tr), self.prep.y(tr)
        Xva, yva = self.prep.X(va), self.prep.y(va)
        self.nets, self.best_epochs, self.histories = [], [], []
        for s in self.seeds:
            net, ep, h = train_mlp(Xtr, ytr, Xva, yva, self.cfg, s)
            self.nets.append(net)
            self.best_epochs.append(ep)
            self.histories.append(h.assign(seed=s))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Return-scale predictions (%) for any rows. csrank features are computed within the
        rows supplied, so pass whole weeks of the same universe used for training."""
        X = self.prep.X(df)
        raw = np.mean([n.predict(X) for n in self.nets], axis=0)
        return self.prep.to_return_scale(raw)


def universe_rows(df: pd.DataFrame, universe: str) -> pd.DataFrame:
    return df[df.in_portfolio] if universe == "portfolio8" else df


def predict_for(ens: Ensemble, df: pd.DataFrame) -> pd.Series:
    """Predict on the model's own universe (needed for consistent cross-sectional ranks),
    returned as a Series aligned to df's index."""
    uni = universe_rows(df, ens.cfg.universe)
    return pd.Series(ens.predict(uni), index=uni.index)


# =============================================================================
# EVALUATION
# =============================================================================
def weekly_ic(df: pd.DataFrame, pred_col: str, min_stocks: int = 5) -> pd.Series:
    """Spearman rank correlation between predictions and realised next-week returns, per week."""
    def ic(g):
        g = g[[pred_col, TARGET]].dropna()
        if len(g) < min_stocks or g[pred_col].nunique() < 2:
            return np.nan
        return spearmanr(g[pred_col], g[TARGET]).statistic
    return df.groupby("week_ending")[[pred_col, TARGET]].apply(ic).rename("ic")


def newey_west_se(x: np.ndarray, lags: int = 4) -> float:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    T = len(x)
    u = x - x.mean()
    s = u @ u / T
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        s += 2 * w * (u[L:] @ u[:-L]) / T
    return float(np.sqrt(max(s, 0) / T))


def metrics(df: pd.DataFrame, pred_col: str, bench_col: str | None = None) -> dict:
    d = df.dropna(subset=[pred_col, TARGET])
    e = d[TARGET] - d[pred_col]
    ic = weekly_ic(d, pred_col).dropna()
    out = {
        "n_obs": len(d),
        "n_weeks": d.week_ending.nunique(),
        "MAE": float(e.abs().mean()),
        "RMSE": float(np.sqrt((e ** 2).mean())),
        "R2_oos_vs_zero_%": float(100 * (1 - (e ** 2).sum() / (d[TARGET] ** 2).sum())),
        "direction_acc_%": (float(100 * (np.sign(d[pred_col]) == np.sign(d[TARGET])).mean())
                            if (d[pred_col] != 0).any() else np.nan),
        "pred_std": float(d[pred_col].std()),
        "IC_mean": float(ic.mean()) if len(ic) else np.nan,
        "IC_tstat": float(ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))) if len(ic) > 2 else np.nan,
        "IC_hit_%": float(100 * (ic > 0).mean()) if len(ic) else np.nan,
    }
    if bench_col is not None:
        db = d.dropna(subset=[bench_col])
        loss = ((db[TARGET] - db[pred_col]) ** 2 - (db[TARGET] - db[bench_col]) ** 2)
        dweek = loss.groupby(db.week_ending).mean()
        out["DM_stat_vs_bench"] = float(dweek.mean() / newey_west_se(dweek.to_numpy()))  # <0: model better
    return out


def bucket_returns(df: pd.DataFrame, pred_col: str, n_buckets: int) -> pd.DataFrame:
    """Each week, sort stocks into n buckets by prediction; average realised return per bucket."""
    d = df.dropna(subset=[pred_col, TARGET]).copy()
    d["bucket"] = d.groupby("week_ending")[pred_col].transform(
        lambda s: pd.qcut(s.rank(method="first"), n_buckets, labels=False) + 1)
    per_week = d.groupby(["week_ending", "bucket"])[TARGET].mean().unstack()
    mean = per_week.mean()
    se = per_week.std(ddof=1) / np.sqrt(per_week.notna().sum())
    return pd.DataFrame({"mean_next_week_ret_%": mean, "se": se})


def config_dict(cfg: Config) -> dict:
    d = asdict(cfg)
    d["hidden"] = list(cfg.hidden)
    return d
