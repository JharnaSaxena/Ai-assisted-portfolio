"""
Team D - Stage 4 runner: hyper-parameter search, validation-only model selection, final
ensemble, evaluation against the 52-week historical-mean benchmark, outputs for Team E.

Run from the project root (after data_pipeline/build_dataset.py and data_pipeline/build_universe.py):
    python -m neural_network.run            # full run (~10-15 min on a laptop CPU)
    python -m neural_network.run --quick    # small grid, for a smoke test

PRE-REGISTERED SELECTION RULE (fixed before looking at the test period)
-----------------------------------------------------------------------
Step 1  Within each family (training universe x target type), choose features / hidden layers /
        L2 penalty by validation MSE of the family's own training label (3-seed ensembles).
Step 2  Across the 4 family winners, choose the one with the highest validation mean weekly
        rank IC on the 8 PORTFOLIO stocks. Rationale: mean-variance weights depend only on
        differences between stocks' expected returns (a common shift cancels because weights
        sum to 1), so ranking skill on the stocks we hold is what matters for Stage 5.
Step 3  Retrain the selected configuration with 10 seeds -> final frozen model for the test period.
The test split is only predicted after Step 3, once.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .nn_pipeline import (
    TARGET, Config, Ensemble, add_benchmarks, bucket_returns, config_dict, load_universe,
    metrics, predict_for, train_fixed_epochs, universe_rows, weekly_ic,
)

COLORS = {"nn": "#1baf7a", "bench": "#eb6834", "alt": "#2a78d6", "ink": "#52514e", "grid": "#e4e3df"}
FAMILIES = [("portfolio8", "raw"), ("portfolio8", "relative"), ("nifty2017", "raw"), ("nifty2017", "relative")]
FAMILY_LABEL = {("portfolio8", "raw"): "8 stocks / raw target",
                ("portfolio8", "relative"): "8 stocks / relative target",
                ("nifty2017", "raw"): "49 stocks / raw target",
                ("nifty2017", "relative"): "49 stocks / relative target"}


def grid(quick: bool):
    feats = ["zscore", "csrank"]
    hidden = [(16,), (32, 16)] if not quick else [(16,)]
    alphas = [1e-3, 1e-1, 3.0] if not quick else [1e-1]
    for (u, t), f, m, h, a in itertools.product(FAMILIES, feats, [False, True], hidden, alphas):
        yield Config(universe=u, target=t, features=f, momentum=m, hidden=h, alpha=a)


def family_val_mse(ens: Ensemble, df: pd.DataFrame) -> float:
    uni = universe_rows(df, ens.cfg.universe)
    va = uni[(uni.split == "val") & uni.embargo_ok]
    raw = np.mean([n.predict(ens.prep.X(va)) for n in ens.nets], axis=0)
    return float(np.mean((raw - ens.prep.y(va)) ** 2))


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": COLORS["grid"],
        "axes.labelcolor": COLORS["ink"], "xtick.color": COLORS["ink"], "ytick.color": COLORS["ink"],
        "axes.grid": True, "grid.color": COLORS["grid"], "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
    })
    return plt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--universe", default="Data/data_out_universe/universe_dataset.csv")
    ap.add_argument("--universe-returns", default="Data/data_out_universe/universe_weekly_returns_pct.csv")
    ap.add_argument("--out-dir", default="neural_network/outputs")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--search-seeds", type=int, default=3)
    ap.add_argument("--final-seeds", type=int, default=10)
    args = ap.parse_args()
    out = Path(args.out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df = load_universe(args.universe)
    wide = pd.read_csv(args.universe_returns, parse_dates=["week_ending"], index_col="week_ending")
    df = add_benchmarks(df, wide)
    port = df[df.in_portfolio]

    # ------------------------------------------------------------------ Step 1: search (val only)
    rows, winners = [], {}
    search_seeds = range(args.search_seeds)
    for cfg in grid(args.quick):
        ens = Ensemble(cfg, search_seeds).fit(df)
        pred = predict_for(ens, df)
        d = df.assign(nn=pred)
        val_port = d[(d.split == "val") & d.in_portfolio & d.embargo_ok]
        m = metrics(val_port, "nn")
        row = {"config": cfg.name(), "universe": cfg.universe, "target": cfg.target,
               "features": cfg.features, "momentum": cfg.momentum, "hidden": str(cfg.hidden), "alpha": cfg.alpha,
               "val_mse_own_label": family_val_mse(ens, df),
               "median_best_epoch": float(np.median(ens.best_epochs)),
               "val8_RMSE": m["RMSE"], "val8_IC": m["IC_mean"], "val8_IC_t": m["IC_tstat"]}
        rows.append(row)
        key = (cfg.universe, cfg.target)
        if key not in winners or row["val_mse_own_label"] < winners[key][1]["val_mse_own_label"]:
            winners[key] = (cfg, row)
        print(f"[{time.time() - t0:6.0f}s] {cfg.name():<45} valMSE={row['val_mse_own_label']:.4f} "
              f"val8 IC={row['val8_IC']:+.4f} best_ep={row['median_best_epoch']:.0f}")
    search = pd.DataFrame(rows)
    search.to_csv(out / "search_results.csv", index=False)

    # ------------------------------------------------------------------ Step 2: choose family (val only)
    fam = pd.DataFrame([{"family": FAMILY_LABEL[k], "config": v[0].name(), **{c: v[1][c] for c in
                        ["val_mse_own_label", "val8_RMSE", "val8_IC", "val8_IC_t"]}} for k, v in winners.items()])
    best_key = max(winners, key=lambda k: winners[k][1]["val8_IC"])
    chosen = winners[best_key][0]
    fam["selected"] = fam["config"] == chosen.name()
    print("\nFamily winners (validation only):\n" + fam.to_string(index=False))

    # ------------------------------------------------------------------ Step 3: final model
    final = Ensemble(chosen, range(100, 100 + args.final_seeds)).fit(df)
    df["nn_pred"] = predict_for(final, df)

    # Pre-defined alternative for the test period: refit on train+val with the median early-stopped
    # epoch count (no test information). Used only as a Stage-6 sensitivity check.
    uni = universe_rows(df, chosen.universe)
    tv = uni[uni.split.isin(["train", "val"]) & uni.embargo_ok]
    from .nn_pipeline import Preprocessor
    prep_tv = Preprocessor(chosen).fit(tv)
    epochs = int(np.median(final.best_epochs))
    nets_tv = [train_fixed_epochs(prep_tv.X(tv), prep_tv.y(tv), chosen, s, epochs)
               for s in range(100, 100 + args.final_seeds)]
    Xu = prep_tv.X(uni)
    df.loc[uni.index, "nn_pred_refit"] = prep_tv.to_return_scale(np.mean([n.predict(Xu) for n in nets_tv], axis=0))
    df.loc[df.split != "test", "nn_pred_refit"] = np.nan   # only meaningful out-of-sample

    # ------------------------------------------------------------------ evaluation tables
    port = df[df.in_portfolio]
    eval_rows = []
    for split in ["val", "test"]:
        s = port[port.split == split]
        for label, col in [("Neural network (selected)", "nn_pred"), ("52-week historical mean", "bench_hist52")]:
            eval_rows.append({"split": split, "model": label,
                              **metrics(s, col, None if col == "bench_hist52" else "bench_hist52")})
        s0 = s.assign(zero=0.0)
        eval_rows.append({"split": split, "model": "Zero forecast", **metrics(s0, "zero")})
    if port["nn_pred_refit"].notna().any():
        s = port[port.split == "test"]
        eval_rows.append({"split": "test", "model": "Neural network refit on train+val",
                          **metrics(s, "nn_pred_refit", "bench_hist52")})
    ev = pd.DataFrame(eval_rows)
    ev.to_csv(out / "metrics_portfolio_stocks.csv", index=False)

    # broad-universe evaluation (49 stocks) - more stocks per week, less noisy IC
    uni_eval = []
    if chosen.universe == "nifty2017":
        for split in ["val", "test"]:
            s = df[df.split == split]
            for label, col in [("Neural network (selected)", "nn_pred"), ("52-week historical mean", "bench_hist52")]:
                uni_eval.append({"split": split, "model": label, **metrics(s, col)})
        pd.DataFrame(uni_eval).to_csv(out / "metrics_universe.csv", index=False)

    # Post-hoc transparency: test metrics of the other family winners. NOT used for selection.
    posthoc = []
    for key, (cfg, _) in winners.items():
        ens = final if cfg == chosen else Ensemble(cfg, search_seeds).fit(df)
        d = df.assign(p=predict_for(ens, df))
        s = d[(d.split == "test") & d.in_portfolio]
        posthoc.append({"family": FAMILY_LABEL[key], "selected": cfg == chosen, **metrics(s, "p", "bench_hist52")})
    pd.DataFrame(posthoc).to_csv(out / "posthoc_test_all_families.csv", index=False)

    # ------------------------------------------------------------------ predictions for Team E
    keep = ["week_ending", "ticker", "sector", "split", "nn_pred", "nn_pred_refit", "bench_hist52", TARGET]
    pred_port = port[keep].rename(columns={"nn_pred": "nn_pred_pct", "nn_pred_refit": "nn_pred_refit_pct",
                                           "bench_hist52": "hist52_pred_pct", TARGET: "actual_next_ret_pct"})
    pred_port.sort_values(["week_ending", "ticker"]).to_csv(out / "predictions_portfolio.csv", index=False,
                                                            float_format="%.6f")
    df[keep].to_csv(out / "predictions_universe.csv", index=False, float_format="%.6f")
    pd.concat(final.histories).to_csv(out / "learning_curves.csv", index=False)

    ic_test = pd.DataFrame({"nn": weekly_ic(port[port.split == "test"], "nn_pred"),
                            "hist52": weekly_ic(port[port.split == "test"], "bench_hist52")})
    ic_test.to_csv(out / "weekly_ic_test_portfolio.csv")

    meta = {
        "selected_config": config_dict(chosen),
        "selected_family": FAMILY_LABEL[best_key],
        "selection_rule": "Step1 val MSE within family; Step2 val mean weekly rank IC on 8 portfolio stocks",
        "final_seeds": list(range(100, 100 + args.final_seeds)),
        "best_epochs_per_seed": [int(e) for e in final.best_epochs],
        "train_rows": int(((universe_rows(df, chosen.universe).split == "train")
                           & universe_rows(df, chosen.universe).embargo_ok).sum()),
        "feature_scaler_mean": final.prep.mean_.to_dict(), "feature_scaler_std": final.prep.std_.to_dict(),
        "label_winsor_limits_pct": [float(final.prep.lo_), float(final.prep.hi_)],
        "refit_epochs": epochs, "runtime_sec": round(time.time() - t0, 1),
    }
    (out / "selected_model.json").write_text(json.dumps(meta, indent=2))

    # ------------------------------------------------------------------ figures
    plt = setup_mpl()
    figs = out / "figures"

    # F1 learning curve (final ensemble, mean over seeds)
    lc = pd.concat(final.histories).groupby("epoch")[["train_mse", "val_mse"]].mean()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(lc.index, lc.train_mse, color=COLORS["alt"], lw=2)
    ax[0].set_title("Training MSE (mean of seeds)")
    ax[1].plot(lc.index, lc.val_mse, color=COLORS["nn"], lw=2)
    ax[1].axvline(np.median(final.best_epochs), color=COLORS["ink"], ls="--", lw=1)
    ax[1].text(np.median(final.best_epochs), lc.val_mse.max(), " median early-stop epoch", fontsize=8,
               color=COLORS["ink"], va="top")
    ax[1].set_title("Validation MSE (mean of seeds)")
    for a in ax:
        a.set_xlabel("Epoch")
    fig.tight_layout()
    fig.savefig(figs / "d1_learning_curves.png", dpi=150)
    plt.close(fig)

    # F2 family comparison on validation (IC on 8 portfolio stocks, +-1 s.e.)
    f2 = fam.copy()
    f2["se"] = f2["val8_IC"] / f2["val8_IC_t"].replace(0, np.nan)
    bench_val = metrics(port[(port.split == "val")], "bench_hist52")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(f2) + 1)
    vals = list(f2["val8_IC"]) + [bench_val["IC_mean"]]
    ses = list(f2["se"]) + [bench_val["IC_mean"] / bench_val["IC_tstat"]]
    labels = list(f2["family"]) + ["52-week historical mean"]
    cols = [COLORS["nn"] if s else COLORS["alt"] for s in f2["selected"]] + [COLORS["bench"]]
    ax.barh(y, vals, xerr=ses, color=cols, height=0.55, error_kw=dict(ecolor=COLORS["ink"], lw=1, capsize=3))
    ax.set_yticks(y, labels)
    ax.axvline(0, color=COLORS["ink"], lw=0.8)
    ax.invert_yaxis()
    ax.set_xlabel("Validation mean weekly rank IC, 8 portfolio stocks (±1 s.e.)")
    ax.set_title("Model selection on validation (2023–2024): green = selected")
    fig.tight_layout()
    fig.savefig(figs / "d2_family_selection_validation.png", dpi=150)
    plt.close(fig)

    # F3 bucket chart on TEST: does a higher prediction mean a higher realised return?
    panels = [("8 portfolio stocks: bottom vs top half", port[port.split == "test"], 2)]
    if chosen.universe == "nifty2017":
        panels.insert(0, ("49-stock universe: prediction quintiles", df[df.split == "test"], 5))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.8))
    axes = np.atleast_1d(axes)
    for a, (title, data, nb) in zip(axes, panels):
        b_nn = bucket_returns(data, "nn_pred", nb)
        b_bm = bucket_returns(data, "bench_hist52", nb)
        x = np.arange(1, nb + 1)
        w = 0.36
        a.bar(x - w / 2 - 0.01, b_nn["mean_next_week_ret_%"], w, yerr=b_nn["se"], color=COLORS["nn"],
              label="Neural network", error_kw=dict(ecolor=COLORS["ink"], lw=1, capsize=2))
        a.bar(x + w / 2 + 0.01, b_bm["mean_next_week_ret_%"], w, yerr=b_bm["se"], color=COLORS["bench"],
              label="52-week mean", error_kw=dict(ecolor=COLORS["ink"], lw=1, capsize=2))
        a.axhline(0, color=COLORS["ink"], lw=0.8)
        a.set_xticks(x, ["Low"] + [str(i) for i in range(2, nb)] + ["High"] if nb > 2 else ["Bottom half", "Top half"])
        a.set_ylabel("Avg realised next-week return (%)")
        a.set_title(title)
        a.legend(fontsize=8)
    fig.suptitle("Test period (Jan 2025 – Sep 2026): realised return by predicted rank", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(figs / "d3_test_buckets.png", dpi=150)
    plt.close(fig)

    # F4 cumulative IC on TEST
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(ic_test.index, ic_test["nn"].fillna(0).cumsum(), color=COLORS["nn"], lw=2, label="Neural network")
    ax.plot(ic_test.index, ic_test["hist52"].fillna(0).cumsum(), color=COLORS["bench"], lw=2, label="52-week mean")
    ax.axhline(0, color=COLORS["ink"], lw=0.8)
    ax.set_ylabel("Cumulative weekly rank IC")
    ax.set_title("Test period ranking skill on the 8 portfolio stocks (rising line = useful ranking)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figs / "d4_test_cumulative_ic.png", dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 200)
    print("\nSelected:", chosen.name(), "| family:", FAMILY_LABEL[best_key])
    print("\nPortfolio-stock metrics:\n" + ev.round(4).to_string(index=False))
    if uni_eval:
        print("\n49-stock universe metrics:\n" + pd.DataFrame(uni_eval).round(4).to_string(index=False))
    print("\nPost-hoc test metrics of all family winners (NOT used for selection):\n"
          + pd.DataFrame(posthoc).round(4).to_string(index=False))
    print(f"\nDone in {time.time() - t0:.0f}s. Outputs in {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
