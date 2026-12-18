"""
Run Team C's two traditional portfolio models on Team B's dataset.

Run from the project root:
    python -m traditional_models.run

Or specify a returns CSV:
    python -m traditional_models.run --returns Data/data_out/weekly_returns_pct.csv

This creates output files in traditional_models/outputs/.
The printed performance figures are in-sample training diagnostics only,
not final out-of-sample backtest results.
"""
import argparse
from pathlib import Path
import pandas as pd

from .constants import (
    ASSETS, DEFAULT_MAX_WEIGHT, DEFAULT_RISK_AVERSION,
    TRAIN_START, TRAIN_END,
)
from .data_utils import load_weekly_returns, select_training_period
from .equal_weight import equal_weights, portfolio_returns, performance_summary
from .mean_variance import fit_mean_variance


def main():
    parser = argparse.ArgumentParser(description="Run Team C traditional portfolio models.")
    parser.add_argument(
        "--returns",
        default="Data/data_out/weekly_returns_pct.csv",
        help="Path to Team B weekly_returns_pct.csv",
    )
    parser.add_argument(
        "--risk-aversion",
        type=float,
        default=DEFAULT_RISK_AVERSION,
        help="Lambda in mean - lambda * variance (default: 5.0; tune and document).",
    )
    parser.add_argument(
        "--max-weight",
        type=float,
        default=DEFAULT_MAX_WEIGHT,
        help="Maximum allocation per stock (default: 0.30; confirm requirement).",
    )
    parser.add_argument(
        "--output-dir",
        default="traditional_models/outputs",
        help="Directory for generated result files.",
    )
    args = parser.parse_args()

    returns = load_weekly_returns(args.returns)
    train = select_training_period(returns, TRAIN_START, TRAIN_END)

    ew = equal_weights(ASSETS)
    mv = fit_mean_variance(
        train,
        risk_aversion=args.risk_aversion,
        max_weight=args.max_weight,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    allocation_table = pd.DataFrame({
        "equal_weight": ew,
        "mean_variance_weight": mv["weights"],
    })
    allocation_table.to_csv(output_dir / "portfolio_weights.csv", index_label="ticker")
    mv["expected_returns"].rename("historical_mean_return").to_csv(
        output_dir / "historical_expected_returns.csv", index_label="ticker"
    )
    mv["covariance"].to_csv(output_dir / "training_covariance_matrix.csv", index_label="ticker")

    # This is an in-sample diagnostic only. It is not a substitute for Team E's
    # chronological out-of-sample weekly backtest.
    ew_r = portfolio_returns(train, ew)
    mv_r = portfolio_returns(train, mv["weights"])
    metrics = pd.DataFrame(
        [
            {"strategy": "Equal Weight", **performance_summary(ew_r)},
            {"strategy": "Mean-Variance", **performance_summary(mv_r)},
        ]
    )
    metrics.to_csv(output_dir / "training_diagnostics.csv", index=False)

    print("\nTEAM C — PORTFOLIO ALLOCATIONS (%)")
    print((allocation_table * 100).round(2).to_string())
    print("\nTRAINING-PERIOD DIAGNOSTICS (IN-SAMPLE; NOT FINAL BACKTEST)")
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("\nSETTINGS")
    print(f"Training period: {TRAIN_START} to {TRAIN_END}")
    print(f"Complete weekly observations: {len(train)}")
    print(f"Risk aversion lambda: {args.risk_aversion}")
    print(f"Maximum weight: {args.max_weight:.1%}")
    print("Short selling: disabled")
    print(f"Outputs saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
