# AI-Assisted Portfolio Selection Using Neural Networks

CF End-Term group project. We test whether a neural network that forecasts next-week stock returns helps build better portfolios than traditional methods. The test uses 8 large Indian (NSE) stocks and a weekly walk-forward back-test.

> **Research question:** Does feeding neural-network return predictions into a Mean-Variance optimizer produce better risk-adjusted portfolios than (a) equal weighting and (b) Mean-Variance with historical-average returns?
>
> **Answer: no.** Out of sample, the AI-assisted portfolio did not beat the traditional one. A well-supported "no" is a valid result.

---

## Contents

1. [Key findings](#1-key-findings)
2. [How the project works](#2-how-the-project-works)
3. [The three strategies](#3-the-three-strategies)
4. [No data leakage](#4-no-data-leakage)
5. [Repository layout](#5-repository-layout)
6. [How to run](#6-how-to-run)
7. [Data](#7-data)
8. [Limitations](#8-limitations)
9. [Team and status](#9-team-and-status)

---

## 1. Key findings

**Back-test, test period:** 91 weekly rebalances, decisions from Jan 2025 to Sep 2026, never used for any modelling choice. Risk-free rate 6.5% a year.

| Strategy | Sharpe | Ann. return | Ann. volatility | Max drawdown | Weekly turnover |
| --- | --- | --- | --- | --- | --- |
| Equal weight | −0.90 | −5.4% | 12.5% | −20.0% | 0% |
| Traditional Mean-Variance | **−0.76** | −5.4% | 14.5% | −26.7% | 9% |
| AI-assisted Mean-Variance | −0.84 | −6.1% | 14.2% | −22.6% | 44% |
| *Nifty 50 index (reference)* | −0.62 | −2.1% | 12.6% | −13.7% | – |

- **AI-assisted MV has a lower Sharpe ratio than Traditional MV at every risk-aversion level tested** (λ = 0.5 to 25). It also trades about five times as much, so transaction costs would widen the gap.
- **The network's forecasts carry almost no signal.** Its test rank IC is 0.03 (t = 0.8), and its error is slightly worse than a simple 52-week average and even than forecasting zero. When the forecasts are shuffled randomly across stocks, the result is as good or better in 28% of 200 tries.
- **The validation edge did not hold up.** In 2023–24 AI-assisted MV led with a Sharpe ratio of 1.47 against 1.38. The model was chosen on that period, though, and the edge disappeared on unseen data.
- **All strategies lost money in a falling market.** The 8-stock basket did worse than the Nifty 50 index.

Full results, robustness tables and sanity checks are in [docs/backtest.md](docs/backtest.md) and [docs/neural_network.md](docs/neural_network.md).

## 2. How the project works

The project is a four-stage pipeline (stages 2–5 of the project plan; stage 1 is research and methodology). Each stage has its own folder, its own doc of the same name and its own test file, and reads only the previous stages' output files.

```
 Data/data_raw*  ──►  data_pipeline/  ──►  Data/data_out*
                                              │
                         ┌────────────────────┴────────────────────┐
                         ▼                                         ▼
               traditional_models/                         neural_network/
             equal weight, mean-variance,             MLP forecasts of next-week
             shared optimize_portfolio()                   return per stock
                         │                                         │
                         └────────────────────┬────────────────────┘
                                              ▼
                                         backtest/
                              weekly walk-forward comparison
                                 of the three strategies
```

| Stage | Folder | What it does | Main output | Doc |
| --- | --- | --- | --- | --- |
| 2. Data | `data_pipeline/` | Downloads/caches daily prices and builds the weekly features, target and train/val/test splits | `Data/data_out/model_dataset.csv` | [data_pipeline.md](docs/data_pipeline.md) |
| 3. Traditional models | `traditional_models/` | Equal weight, Mean-Variance and the constrained optimizer that both MV strategies share | `optimize_portfolio()`, `traditional_models/outputs/` | [traditional_models.md](docs/traditional_models.md) |
| 4. Neural network | `neural_network/` | Searches 96 configurations, selects on validation only, trains a 10-seed ensemble and predicts every week | `neural_network/outputs/predictions_portfolio.csv` | [neural_network.md](docs/neural_network.md) |
| 5. Back-test | `backtest/` | Rebalances each strategy weekly on identical dates and computes metrics, robustness, placebo and sanity checks | `backtest/outputs/metrics_test.csv`, figures | [backtest.md](docs/backtest.md) |

**Selected network:** a feedforward MLP with hidden layers (32, 16) and L2 penalty α = 3. Its inputs are 5 cross-sectionally ranked features, it was trained on the 8 portfolio stocks, and the final model averages 10 seeds.

## 3. The three strategies

| # | Strategy | Expected returns (μ) | Risk (Σ) |
| --- | --- | --- | --- |
| 1 | Equal weight | not used: 1/8 in each stock | not used |
| 2 | Traditional Mean-Variance | average of the last 52 weekly returns | sample covariance, last 52 weeks |
| 3 | **AI-assisted Mean-Variance** | **neural-network forecast for next week** | same as #2 |

- **Optimizer for #2 and #3:** maximise μ'w − λ·w'Σw with λ = 5, weights summing to 100%, no short selling and at most 30% in any stock.
- **Rebalancing:** weekly, with no transaction costs.
- **Fair comparison:** strategies 2 and 3 call the *same* function with the *same* Σ, λ and constraints. Any difference therefore comes only from the forecasts. A sanity check confirms this: feeding the 52-week mean into strategy 3 reproduces strategy 2 exactly.

## 4. No data leakage

A decision made at the end of week *t* uses only information available at week *t*.

- **Chronological splits only:** train 2017-01 → 2022-12 · validation 2023-01 → 2024-12 · test 2025-01 → 2026-09.
- **Training-only fitting:** scalers and winsorisation limits are fitted on training rows only.
- **Past-only estimates:** the covariance, historical means and the 52-week benchmark at week *t* use weeks *t*−51 … *t*.
- **Test kept unseen:** the test period is never used to choose models, features or hyper-parameters. It is predicted once, after the model is frozen.
- **Target never an input:** `target_ret_next`, the return of week *t*+1, is never used as a feature.
- **Next-week evaluation:** the portfolio chosen at *t* is scored on the actual return of week *t*+1.

Each rule has a test in `tests/`, for example "changing future data does not change past features or weights".

## 5. Repository layout

```
Ai-assisted-portfolio/
├── README.md
├── requirements.txt
├── LICENSE
│
├── Data/
│   ├── data_raw/               # cached daily prices: 8 stocks + Nifty 50
│   ├── data_out/               # weekly model dataset, returns, scaler, quality report, EDA charts
│   ├── data_raw_universe/      # cached daily prices: 49-stock universe (Nifty 50 members, Jan 2017)
│   └── data_out_universe/      # weekly universe dataset used to train pooled networks
│
├── data_pipeline/
│   ├── build_dataset.py        # 8-stock weekly dataset (run first)
│   └── build_universe.py       # 49-stock universe, same conventions
│
├── traditional_models/
│   ├── optimizer.py            # optimize_portfolio(): shared by both MV strategies
│   ├── equal_weight.py
│   ├── mean_variance.py
│   ├── data_utils.py, constants.py
│   ├── run.py                  # training-period check
│   └── outputs/
│
├── neural_network/
│   ├── nn_pipeline.py          # features, scaling, model, search, metrics
│   ├── run.py                  # search → select on validation → train → predict
│   └── outputs/                # predictions, search results, metrics, figures
│
├── backtest/
│   ├── config.py               # every setting: lookback, λ, cap, risk-free rate
│   ├── data.py                 # loads dataset + predictions (decimal units)
│   ├── strategies.py           # the three strategies
│   ├── backtest.py             # weekly walk-forward loop
│   ├── metrics.py, plots.py
│   ├── run.py                  # main comparison, robustness, placebo, sanity checks
│   └── outputs/                # metrics, weights, weekly returns, summary JSON, figures
│
├── tests/
│   ├── test_traditional_models.py
│   ├── test_neural_network.py
│   └── test_backtest.py
│
├── docs/
│   ├── data_pipeline.md
│   ├── traditional_models.md
│   ├── neural_network.md
│   └── backtest.md
│
└── Presentation/
    └── presentation.pdf        # final group presentation (22 slides)
```

## 6. How to run

Run every command from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Stage 2 – Data (offline from the cached CSVs, about 10 s each)
python data_pipeline/build_dataset.py --selftest            # must print three PASS lines
python data_pipeline/build_dataset.py --source csv
python data_pipeline/build_universe.py --source csv

# Stage 3 – Traditional models (training-period check)
python -m traditional_models.run

# Stage 4 – Neural network (about 9 min on a laptop CPU, fixed seeds; --quick for a smoke test)
python -m neural_network.run

# Stage 5 – Back-test (about 3 min)
python -m backtest.run                 # test period: the headline result
python -m backtest.run --split val     # validation period, for context

# Checks
python -m pytest -q tests
```

All outputs are already committed, so you can skip straight to reading `backtest/outputs/` or the docs.

### Reproducibility

- The data is frozen at **2026-10-09** (`--asof`).
- The daily CSVs in `Data/data_raw*/` are the download cache, so rebuilds work offline. Rebuilding reproduces every data file in `Data/data_out/` exactly. Only the `source=` line of the quality report changes, and the scaler can differ in the last floating-point digit between library versions.
- Add `--refresh` (dataset) or drop `--source csv` (universe) to re-download from Yahoo Finance.
- Versions: the dataset was built with Python 3.14.4, pandas 3.1.1, numpy 2.5.4 and yfinance 1.8.0. The models and back-test were run with the versions pinned in `requirements.txt` (Python 3.11.9).

## 7. Data

| Item | Detail |
| --- | --- |
| Stocks | RELIANCE, TCS, HDFCBANK, HINDUNILVR, SUNPHARMA, LT, MARUTI, BHARTIARTL: 8 sectors, plus Nifty 50 as a market feature |
| Source | Yahoo Finance via `yfinance`, adjusted for splits, bonus issues and dividends |
| Weekly convention | Close of the last trading day of the week, labelled by that Friday. Volume is the weekly sum |
| Size | 4,064 rows = 8 stocks × 508 weeks (313 train · 104 validation · 91 test). No missing values |
| Units | Returns in the dataset are in **percent** (1.00 = +1%). The models and back-test convert to decimals internally |
| Flagged week | MARUTI, week ending 2020-04-10, +32.8%. Verified against the daily prices as a real post-COVID rebound |

| Column | Meaning (known at end of week *t*) |
| --- | --- |
| `ret_1w` | Return in the latest completed week |
| `ret_4w` | Compounded return over the previous 4 weeks |
| `vol_8w` | Standard deviation of the last 8 weekly returns |
| `nifty_ret_1w` | Nifty 50 return in the latest week |
| `volume_ratio_8w` | Weekly volume ÷ average of the last 8 weeks |
| `target_ret_next` | Return in week *t*+1: **prediction target only, never an input** |

Full conventions, assumptions and checks are in [docs/data_pipeline.md](docs/data_pipeline.md).

## 8. Limitations

- **Small sample:** only 8 stocks and 91 test weeks, so Sharpe differences of about 0.1 are within noise.
- **Simple features:** 5 price/volume features, far simpler than the 94 firm characteristics in Gu, Kelly & Xiu (2020).
- **No trading costs:** the back-test ignores transaction costs, taxes and slippage, which would hurt the high-turnover AI strategy most.
- **Basic risk estimate:** the covariance is a plain 52-week sample estimate, with no shrinkage.
- **Survivorship gap:** two 2017 Nifty 50 members (HDFC Ltd, Tata Motors DVR) are no longer on Yahoo and are missing from the training universe.

## 9. Team and status

| Team | Responsibility | Folder | Status |
| --- | --- | --- | --- |
| A – Research & methodology | Literature review (Gu, Kelly & Xiu 2020), research question, stock list | – | [ ] |
| B – Data | Weekly dataset, features, target, splits, scaler | `data_pipeline/`, `Data/` | [x] built and audited · pending: Team A sign-off on stock list |
| C – Traditional models | Equal weight, Mean-Variance, shared optimizer | `traditional_models/` | [x] done |
| D – Neural network | Return forecaster, comparison with 52-week benchmark | `neural_network/` | [x] done |
| E – Back-test & presentation | Combines C and D, weekly back-test, final report, demo | `backtest/`, `Presentation/` | [x] back-test done · [x] presentation (`Presentation/presentation.pdf`) · pending: final report |

Team members: `[A: names]` · `[B: names]` · `[C: names]` · `[D: names]` · `[E: names]`
