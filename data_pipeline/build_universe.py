#!/usr/bin/env python3
"""
Broad training universe for the neural network (Stage 2 extension, used by Stage 4).

Why this file exists
--------------------
A model trained only on our 8 portfolio stocks sees ~313 training weeks per stock. Weekly
returns are mostly noise, so such a model learns little beyond "predict the average".
Following Gu, Kelly & Xiu (2020), we instead train ONE pooled model on many stocks: the network
learns a general mapping  features of a stock at week t  ->  that stock's return in week t+1,
and is then asked for predictions on the 8 stocks we actually hold.

Universe definition (look-ahead safe)
-------------------------------------
The universe is the Nifty 50 membership around JANUARY 2017 (start of the training period),
not today's membership. Using today's list would train only on companies we already know
survived and grew (survivorship bias). Stocks that later left the index are KEPT.

Two Jan-2017 members cannot be downloaded because Yahoo removed their history:
  HDFC.NS        (merged into HDFC Bank, July 2023)
  TATAMTRDVR.NS  (DVR shares converted to ordinary shares, 2024)
They are listed in the data-quality report as a documented limitation.
Tata Motors' history is under its post-demerger ticker TMPV.NS; Bharti Infratel is INDUSTOWER.NS.

Everything else (weekly convention, features, target, splits, missing-week rule, outlier flag)
is imported unchanged from build_dataset.py, so the 8 portfolio stocks get identical numbers
in both files (checked at the end of the run).

Run
---
    python data_pipeline/build_universe.py                 # downloads once, then uses the cache in Data/data_raw_universe
    python data_pipeline/build_universe.py --source csv    # offline rebuild from the cache
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import (  # noqa: E402  (same conventions as the 8-stock dataset)
    DEFAULT_ASOF, FEATURES, INDEX_TICKER, OUTLIER_PCT, SPLITS, STOCKS, TARGET,
    assign_split, build_panel, fit_scaler, get_daily, make_features, to_weekly,
)

# Nifty 50 constituents around January 2017 (reconstructed from NSE index-change notices;
# verify against NSE archives if exact membership matters). ticker -> sector
UNIVERSE_2017 = {
    "ACC.NS": "Cement", "ADANIPORTS.NS": "Infrastructure / Capital Goods",
    "AMBUJACEM.NS": "Cement", "ASIANPAINT.NS": "Consumer", "AUROPHARMA.NS": "Pharma",
    "AXISBANK.NS": "Banking", "BAJAJ-AUTO.NS": "Automobiles", "BANKBARODA.NS": "Banking",
    "BHARTIARTL.NS": "Telecom", "INDUSTOWER.NS": "Telecom", "BHEL.NS": "Infrastructure / Capital Goods",
    "BOSCHLTD.NS": "Automobiles", "BPCL.NS": "Energy", "CIPLA.NS": "Pharma",
    "COALINDIA.NS": "Metals & Mining", "DRREDDY.NS": "Pharma", "EICHERMOT.NS": "Automobiles",
    "GAIL.NS": "Energy", "GRASIM.NS": "Cement", "HCLTECH.NS": "IT Services",
    "HDFC.NS": "Financial Services", "HDFCBANK.NS": "Banking", "HEROMOTOCO.NS": "Automobiles",
    "HINDALCO.NS": "Metals & Mining", "HINDUNILVR.NS": "FMCG", "ICICIBANK.NS": "Banking",
    "IDEA.NS": "Telecom", "INDUSINDBK.NS": "Banking", "INFY.NS": "IT Services", "ITC.NS": "FMCG",
    "KOTAKBANK.NS": "Banking", "LT.NS": "Infrastructure / Capital Goods", "LUPIN.NS": "Pharma",
    "M&M.NS": "Automobiles", "MARUTI.NS": "Automobiles", "NTPC.NS": "Power", "ONGC.NS": "Energy",
    "POWERGRID.NS": "Power", "RELIANCE.NS": "Energy / Conglomerate", "SBIN.NS": "Banking",
    "SUNPHARMA.NS": "Pharma", "TMPV.NS": "Automobiles", "TATAMTRDVR.NS": "Automobiles",
    "TATAPOWER.NS": "Power", "TATASTEEL.NS": "Metals & Mining", "TCS.NS": "IT Services",
    "TECHM.NS": "IT Services", "ULTRACEMCO.NS": "Cement", "WIPRO.NS": "IT Services",
    "YESBANK.NS": "Banking", "ZEEL.NS": "Media",
}
# keep the 8 portfolio stocks' sector labels identical to the main dataset
UNIVERSE_2017.update(STOCKS)

# Corporate actions that Yahoo did NOT adjust (verified against the daily file).
# ticker -> week_ending of the affected week. Prices are not altered; instead every row whose
# features (up to 8 weeks back) or target (1 week ahead) touch that week is removed.
UNADJUSTED_EVENTS = {
    "TMPV.NS": ("2025-10-17", "Tata Motors demerger: close 655.31 on 13-Oct-2025 -> 392.20 on 14-Oct-2025"),
}


def drop_unadjusted_events(long: pd.DataFrame, report: list[str]) -> pd.DataFrame:
    keep = pd.Series(True, index=long.index)
    for t, (week, why) in UNADJUSTED_EVENTS.items():
        w = pd.Timestamp(week)
        hit = (long.ticker == t) & (long.week_ending >= w - pd.Timedelta(weeks=1)) \
              & (long.week_ending <= w + pd.Timedelta(weeks=7))
        keep &= ~hit
        report.append(f"  {t} {week}: {why}. Rows removed: {int(hit.sum())}")
    return long[keep].copy()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["yfinance", "csv"], default="yfinance")
    ap.add_argument("--raw-dir", default="Data/data_raw_universe")
    ap.add_argument("--out-dir", default="Data/data_out_universe")
    ap.add_argument("--main-dataset", default="Data/data_out/model_dataset.csv",
                    help="8-stock dataset used for the consistency check")
    ap.add_argument("--asof", default=DEFAULT_ASOF)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    asof = pd.Timestamp(args.asof)
    raw_dir, out = Path(args.raw_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = [f"UNIVERSE DATA QUALITY REPORT   (source={args.source}, as-of={asof.date()})",
              "Universe: Nifty 50 membership around Jan 2017 (start of training) - avoids survivorship bias.",
              "Prices: Yahoo Finance auto-adjusted (splits + dividends). Weekly: last close of week (Fri label).", ""]

    weekly, unavailable = {}, []
    for t in [*UNIVERSE_2017, INDEX_TICKER]:
        try:
            daily = get_daily(t, args.source, raw_dir, asof, args.refresh)
        except Exception as e:  # delisted / removed from Yahoo
            unavailable.append(t)
            report.append(f"{t:<15} UNAVAILABLE ({type(e).__name__}) - excluded")
            continue
        daily = daily[daily.index <= asof]
        weekly[t] = to_weekly(daily)
        report.append(f"{t:<15} daily rows={len(daily):>5}  first={daily.index.min().date()}  last={daily.index.max().date()}")
    if INDEX_TICKER not in weekly:
        raise RuntimeError("Nifty 50 index could not be loaded.")
    report.append("")

    prices, volumes = build_panel(weekly, asof, report)
    stocks = [t for t in UNIVERSE_2017 if t in weekly]

    frames = []
    for t in stocks:
        f = make_features(prices[t], volumes[t], prices[INDEX_TICKER])
        f.insert(0, "ticker", t)
        f.insert(1, "sector", UNIVERSE_2017[t])
        frames.append(f.rename_axis("week_ending").reset_index())
    full = pd.concat(frames, ignore_index=True)

    win = full[(full.week_ending >= SPLITS["train"][0]) & (full.week_ending <= SPLITS["test"][1])].copy()
    win["split"] = assign_split(win["week_ending"])
    n_all = len(win)
    long = win.dropna(subset=FEATURES + [TARGET]).copy()
    long["in_portfolio"] = long["ticker"].isin(STOCKS)
    report += ["", f"Rows in project window: {n_all};  dropped (missing feature/target): {n_all - len(long)};  kept: {len(long)}"]
    for t, c in win[~win.index.isin(long.index)].groupby("ticker").size().items():
        report.append(f"  dropped for {t}: {c}")

    wide_ret = (prices / prices.shift(1) - 1) * 100
    flags = wide_ret[stocks].stack()
    flags = flags[flags.abs() > OUTLIER_PCT]
    report += ["", f"Weeks with |return| > {OUTLIER_PCT:.0f}% (flagged, NOT changed - check manually):"]
    report += [f"  {d.date()} {t}: {v:+.1f}%" for (d, t), v in flags.items()] or ["  none"]

    report += ["", "Unadjusted corporate actions (rows touching the event week removed):"]
    long = drop_unadjusted_events(long, report)

    report += ["", "Rows per split:"]
    report += ["  " + line for line in long.groupby("split").size().reindex(list(SPLITS)).to_string().splitlines()]
    report += [f"Stocks used: {len(stocks)}  (portfolio stocks: {int(long.drop_duplicates('ticker').in_portfolio.sum())})",
               f"Unavailable: {', '.join(unavailable) or 'none'}"]

    # Consistency check: portfolio stocks must match the main 8-stock dataset exactly.
    main_path = Path(args.main_dataset)
    if main_path.exists():
        main_ds = pd.read_csv(main_path, parse_dates=["week_ending"])
        mine = long[long.in_portfolio].set_index(["ticker", "week_ending"])[FEATURES + [TARGET]]
        theirs = main_ds.set_index(["ticker", "week_ending"])[FEATURES + [TARGET]]
        common = mine.index.intersection(theirs.index)
        max_diff = float((mine.loc[common] - theirs.loc[common]).abs().max().max())
        ok = len(common) == len(theirs) and max_diff < 1e-4
        report += ["", f"Consistency with {main_path}: rows matched {len(common)}/{len(theirs)}, "
                       f"max abs diff {max_diff:.2e} -> {'PASS' if ok else 'FAIL'}"]

    scaler = fit_scaler(long[long.split == "train"])
    scaler["universe"] = "Nifty 50 (Jan 2017 membership), train rows only"
    (out / "scaler_params_train_only.json").write_text(json.dumps(scaler, indent=2))

    cols = ["week_ending", "ticker", "sector", "in_portfolio", "split", "close", "weekly_volume", *FEATURES, TARGET]
    long[cols].sort_values(["ticker", "week_ending"]).to_csv(out / "universe_dataset.csv", index=False,
                                                             float_format="%.6f")
    # the unadjusted event return itself is blanked (NaN) so rolling benchmarks are not distorted
    for t, (week, _) in UNADJUSTED_EVENTS.items():
        if t in wide_ret.columns and pd.Timestamp(week) in wide_ret.index:
            wide_ret.loc[pd.Timestamp(week), t] = np.nan
    wide_ret.round(6).rename_axis("week_ending").to_csv(out / "universe_weekly_returns_pct.csv")
    (out / "universe_quality_report.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"\nDone. Files written to {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
