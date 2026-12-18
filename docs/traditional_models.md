# Stage 3 – Traditional portfolio models and the shared optimizer (Team C)

## Purpose
Team C delivers the two traditional portfolio models in the project plan:
1. Equal Weight Portfolio.
2. Mean–Variance Portfolio.

It also provides `optimize_portfolio()`, a reusable constrained optimizer for Team E.
Team E can supply neural-network predicted returns to the same optimizer.

## Project structure
```text
project-root/
├── Data/data_out/weekly_returns_pct.csv   # Team B input
├── traditional_models/
│   ├── __init__.py
│   ├── constants.py
│   ├── data_utils.py
│   ├── equal_weight.py
│   ├── mean_variance.py
│   ├── optimizer.py
│   ├── run.py
│   └── outputs/                 # generated when the runner executes
└── tests/
    └── test_traditional_models.py
```

## Setup
Use a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate       # Linux/macOS
# .venv\Scripts\activate        # Windows

python -m pip install -r requirements.txt
```

## Run from the project root
The runner reads Team B's `Data/data_out/weekly_returns_pct.csv` by default:
```bash
python -m traditional_models.run
```

To use a different CSV:
```bash
python -m traditional_models.run --returns "Data/data_out/weekly_returns_pct.csv"
```

Optional settings:
```bash
python -m traditional_models.run --risk-aversion 5 --max-weight 0.30
```

Generated files:
- `traditional_models/outputs/portfolio_weights.csv`
- `traditional_models/outputs/historical_expected_returns.csv`
- `traditional_models/outputs/training_covariance_matrix.csv`
- `traditional_models/outputs/training_diagnostics.csv`

## Data conventions
Team B's `weekly_returns_pct.csv` columns are:
`week_ending`, eight stock tickers, and `^NSEI`.

The eight portfolio stocks are defined in `traditional_models/constants.py`. NIFTY50 (`^NSEI`)
is deliberately excluded from portfolio holdings and can be used separately as
a market benchmark.

The CSV stores percentage points: `2.0` means +2%.
The loader divides stock returns by 100, so internal functions receive decimal
returns: `0.02` means +2%.

Do not divide by 100 a second time when calling model functions directly with
already-decimal data.

## Models

### Model A — Equal Weight
For N assets:
`w_i = 1 / N`

With eight stocks, every stock receives 12.5%.

`portfolio_returns()` calculates the weighted return for each row. Applying the
same target weights to every row represents periodic rebalancing to those
weights, with no transaction costs or slippage.

### Model B — Mean–Variance
The model estimates:
- Expected returns: historical arithmetic mean of weekly decimal returns.
- Covariance: sample covariance matrix of weekly decimal returns.

It then maximizes:
`mu.T @ w - lambda * (w.T @ covariance @ w)`

subject to:
- weights sum to 1,
- each weight is at least 0,
- each weight is no greater than `max_weight`.

The numerical solver is SciPy SLSQP.

## Reusable interface for Team E
```python
from traditional_models.optimizer import optimize_portfolio

result = optimize_portfolio(
    expected_returns=predicted_returns,  # length-N DECIMAL weekly predictions
    covariance=historical_covariance,    # N x N covariance in decimal units
    risk_aversion=5.0,
    max_weight=0.30,
)

weights = result["weights"]
```

Important integration requirements:
1. The predicted-return vector and covariance matrix must use exactly the same
   ticker order.
2. Predicted returns must be decimal weekly returns, not percentages such as 2.0.
3. Covariance must be calculated in matching decimal-return units and at a
   compatible weekly horizon.
4. Use only information available at the portfolio formation time.
5. Team E should call the optimizer at each scheduled rebalance using its
   chosen historical risk-estimation window.
6. Team E must apply the resulting weights to the subsequent, unseen week's
   realized returns, not to returns used to estimate the inputs.

## Modelling settings and assumptions
- `risk_aversion=5.0` is an initial configurable starting value. It is not
  specified as mandatory in the Project Plan. The group should test sensitivity
  to alternative values and document the chosen value.
- `max_weight=0.30` is configurable. Confirm that the 30% cap is required by
  the official assessment instructions/group methodology; it is not stated in
  the supplied Project Plan document.
- No short selling is allowed in this implementation.
- The optimizer maximizes return minus lambda times variance. Lambda depends on
  the units and scale of the inputs; do not interpret 5 as a universal constant.
- The code uses historical arithmetic means and sample covariance as baseline
  estimators. These estimates can be noisy.

## Important evaluation caveats
- `run.py` uses 2017–2022 training data to estimate model inputs.
- Its training-period performance output is an in-sample sanity check only.
  It is NOT an out-of-sample backtest and must not be presented as proof that
  one strategy is superior.
- Team E is responsible for the full chronological weekly backtest and final
  strategy comparison.
- The current return calculation assumes target weights are restored for each
  row. It excludes transaction costs, taxes, slippage and market impact.
- For fair comparison, Team E should use the same risk aversion, constraints,
  covariance methodology, rebalance dates and cost assumptions for the
  traditional and AI-assisted mean-variance portfolios.

## Data-quality follow-up
Team B's quality report flags a +32.8% MARUTI.NS weekly return on 2020-04-10.
Check the adjusted prices and source data with Team B, document the outcome,
and do not silently delete or winsorize the observation.

## Handoff to Team E

### What Team C is handing over
- Equal Weight allocation function.
- Mean–Variance allocation function.
- Shared constrained optimizer that Team E can reuse.
- CSV outputs from the training-period model run.

### Exact Team E call
```python
from traditional_models.optimizer import optimize_portfolio

result = optimize_portfolio(
    expected_returns=nn_predicted_returns,
    covariance=historical_covariance,
    risk_aversion=chosen_lambda,
    max_weight=chosen_max_weight,
)
weights = result["weights"]
```

`nn_predicted_returns` must be a length-8 vector of predicted next-week returns
in decimal units. `historical_covariance` must be an 8x8 covariance matrix in
the same stock order and return units.

### Required agreement with Team E
Before final backtesting, agree on:
- exact stock order,
- risk-aversion lambda,
- maximum weight,
- covariance estimation window/method,
- weekly rebalance timing,
- transaction cost assumptions,
- whether all strategies are evaluated on identical dates.

### Important caveat
The initial Team C runner is a training-period model/implementation check.
It does not perform the final walk-forward test. Team E must generate portfolio
weights from past data/predictions and apply them only to the next unseen week.
