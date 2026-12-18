"""Stage 5 - weekly walk-forward back-test of the three strategies.

Run from the project root:
    python -m backtest.run

Writes tables, weights, returns, sanity checks and figures to backtest/outputs/.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, plots
from .backtest import run_backtest, run_comparison
from .data import load_dataset, load_predictions
from .metrics import avg_turnover, compute_metrics, format_table, verify_constraints
from .strategies import ai_assisted_mv, traditional_mv


def build_table(data, results, split, rf):
    table = pd.DataFrame({n: res["metrics"] for n, res in results.items()}).T
    table["avg_turnover"] = [avg_turnover(results[n]["weights"]) for n in table.index]
    dates = results["EqualWeight"]["returns"].index
    nifty = data["nifty_next"].loc[dates].rename("Nifty50")
    table.loc["Nifty50 (reference)"] = {**compute_metrics(nifty, rf), "avg_turnover": 0.0}
    return table, nifty


def sanity_checks(data, nn_pred, split):
    """Checks that the wiring is right. Each returns (name, passed, detail)."""
    out = []
    trailing = data["returns"].rolling(config.LOOKBACK_WEEKS).mean()
    w_trad = run_backtest(data, traditional_mv, split=split)[0]
    w_ai_trail = run_backtest(data, ai_assisted_mv, trailing, split=split)[0]
    diff = float((w_trad - w_ai_trail).abs().max().max())
    out.append(("AI-MV fed the 52-week mean equals Traditional MV", diff < 1e-6,
                f"max weight difference {diff:.2e}"))

    zeros = nn_pred * 0.0
    w_c0 = run_backtest(data, ai_assisted_mv, zeros, split=split)[0]
    w_c1 = run_backtest(data, ai_assisted_mv, zeros + 0.01, split=split)[0]
    diff = float((w_c0 - w_c1).abs().max().max())
    out.append(("A constant shift in every prediction leaves weights unchanged "
                "(so NN bias does not matter, only ranking)", diff < 1e-5,
                f"max weight difference {diff:.2e}"))

    oracle = data["targets"]  # perfect foresight: leaks by design, wiring test only
    r_oracle = run_backtest(data, ai_assisted_mv, oracle, split=split)[1]
    r_trad = run_backtest(data, traditional_mv, split=split)[1]
    s_or = compute_metrics(r_oracle, config.RISK_FREE_WEEKLY)["sharpe_ratio"]
    s_tr = compute_metrics(r_trad, config.RISK_FREE_WEEKLY)["sharpe_ratio"]
    out.append(("Perfect-foresight predictions beat Traditional MV by a wide margin "
                "(proves predictions reach the weights)", s_or > s_tr + 1.0,
                f"oracle Sharpe {s_or:.2f} vs Traditional MV {s_tr:.2f}"))
    return out


def risk_aversion_grid(data, nn_pred, split):
    rows = []
    for lam in config.RISK_AVERSION_GRID:
        _, m = run_comparison(data, nn_pred, split=split, risk_aversion=lam)
        rows.append({"risk_aversion": lam,
                     **{f"{n}_sharpe": m.loc[n, "sharpe_ratio"] for n in m.index},
                     "AI_minus_Trad": m.loc["AIAssistedMV", "sharpe_ratio"]
                     - m.loc["TraditionalMV", "sharpe_ratio"]})
    return pd.DataFrame(rows)


def placebo(data, nn_pred, split, n_draws=200):
    """Shuffle NN predictions across stocks each week: how often does random
    ranking do at least as well as the real NN ranking?"""
    rng = np.random.default_rng(config.SEED)
    real = compute_metrics(run_backtest(data, ai_assisted_mv, nn_pred, split=split)[1],
                           config.RISK_FREE_WEEKLY)["sharpe_ratio"]
    dates = data["splits"].index[data["splits"] == split]
    sharpes = []
    for _ in range(n_draws):
        shuf = nn_pred.copy()
        for t in dates:
            shuf.loc[t] = rng.permutation(shuf.loc[t].to_numpy())
        r = run_backtest(data, ai_assisted_mv, shuf, split=split)[1]
        sharpes.append(compute_metrics(r, config.RISK_FREE_WEEKLY)["sharpe_ratio"])
    sharpes = np.array(sharpes)
    return {"real_sharpe": real, "placebo_mean": float(sharpes.mean()),
            "placebo_p05": float(np.percentile(sharpes, 5)),
            "placebo_p95": float(np.percentile(sharpes, 95)),
            "share_placebo_ge_real": float((sharpes >= real).mean()), "n_draws": n_draws}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--out-dir", default=str(config.OUTPUT_DIR))
    ap.add_argument("--placebo-draws", type=int, default=200)
    args = ap.parse_args()

    out = Path(args.out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    rf = config.RISK_FREE_WEEKLY
    data = load_dataset()
    nn_pred = load_predictions().reindex(columns=data["returns"].columns)

    # 1. Main comparison on the chosen split (default: test, run once).
    results, _ = run_comparison(data, nn_pred, split=args.split)
    table, nifty = build_table(data, results, args.split, rf)
    table.to_csv(out / f"metrics_{args.split}.csv", index_label="strategy")
    for name, res in results.items():
        res["weights"].to_csv(out / f"weights_{name}_{args.split}.csv")
    pd.DataFrame({n: r["returns"] for n, r in results.items()} | {"Nifty50": nifty}).to_csv(
        out / f"weekly_returns_{args.split}.csv")

    # 2. Constraint check on every rebalance.
    constraints = {n: bool(verify_constraints(r["weights"]).all()) for n, r in results.items()}

    # 3. Sensitivity: Team D's pre-registered refit variant, and lambda grid.
    # The refit model was trained on train+val, so it only has test predictions.
    refit_sharpe = None
    if args.split == "test":
        refit = load_predictions(column="nn_pred_refit_pct").reindex(columns=nn_pred.columns)
        r_refit = run_backtest(data, ai_assisted_mv, refit, split=args.split)[1]
        refit_sharpe = compute_metrics(r_refit, rf)["sharpe_ratio"]
    grid = risk_aversion_grid(data, nn_pred, args.split)
    grid.to_csv(out / f"robustness_risk_aversion_{args.split}.csv", index=False)

    # 4. Sanity checks and placebo.
    checks = sanity_checks(data, nn_pred, args.split)
    plac = placebo(data, nn_pred, args.split, args.placebo_draws)

    # 5. Figures.
    curves = {n: r["returns"] for n, r in results.items()} | {"Nifty50": nifty}
    label = {"test": "Test", "val": "Validation"}[args.split]
    plots.cumulative_growth(curves, out / "figures" / f"e1_cumulative_growth_{args.split}.png",
                            f"Cumulative growth - {label} period")
    plots.drawdowns({k: v for k, v in curves.items() if k != "Nifty50"},
                    out / "figures" / f"e2_drawdowns_{args.split}.png", f"Drawdowns - {label} period")
    plots.weights_area(results["AIAssistedMV"]["weights"],
                       out / "figures" / f"e3_weights_ai_{args.split}.png", "AI-assisted MV weights")
    plots.weights_area(results["TraditionalMV"]["weights"],
                       out / "figures" / f"e4_weights_traditional_{args.split}.png", "Traditional MV weights")

    summary = {
        "split": args.split,
        "weeks": int(table.loc["EqualWeight", "n_weeks"]),
        "first_decision_week": str(results["EqualWeight"]["returns"].index.min().date()),
        "last_decision_week": str(results["EqualWeight"]["returns"].index.max().date()),
        "settings": {"lookback_weeks": config.LOOKBACK_WEEKS, "risk_aversion": config.RISK_AVERSION,
                     "max_weight": config.MAX_WEIGHT, "risk_free_annual": config.RISK_FREE_ANNUAL,
                     "transaction_costs": "none"},
        "constraints_hold_every_week": constraints,
        "refit_sensitivity_sharpe": refit_sharpe,
        "sanity_checks": [{"check": c, "passed": bool(p), "detail": d} for c, p, d in checks],
        "placebo_shuffled_predictions": plac,
    }
    (out / f"summary_{args.split}.json").write_text(json.dumps(summary, indent=2))

    pd.set_option("display.width", 200)
    print(f"\n=== {label} period: {summary['first_decision_week']} -> "
          f"{summary['last_decision_week']} ({summary['weeks']} weeks) ===")
    print(format_table(table).to_string())
    if refit_sharpe is not None:
        print(f"\nAI-assisted MV with Team D refit predictions: Sharpe {refit_sharpe:.3f}")
    print("\nRisk-aversion robustness (Sharpe):")
    print(grid.round(3).to_string(index=False))
    print("\nConstraints hold every week:", constraints)
    print("\nSanity checks:")
    for c, p, d in checks:
        print(f"  {'PASS' if p else 'FAIL'}  {c}  [{d}]")
    print(f"\nPlacebo (NN predictions shuffled across stocks, {plac['n_draws']} draws): "
          f"real Sharpe {plac['real_sharpe']:.3f}, placebo mean {plac['placebo_mean']:.3f}, "
          f"90% band [{plac['placebo_p05']:.3f}, {plac['placebo_p95']:.3f}], "
          f"share >= real {plac['share_placebo_ge_real']:.0%}")
    print(f"\nOutputs written to {out}")


if __name__ == "__main__":
    main()
