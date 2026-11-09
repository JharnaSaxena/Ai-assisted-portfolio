# Team C Handoff Notes

## What Team C is handing over
- Equal Weight allocation function.
- Mean–Variance allocation function.
- Shared constrained optimizer that Team E can reuse.
- CSV outputs from the training-period model run.

## Exact Team E call
```python
from team_c.optimizer import optimize_portfolio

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

## Required agreement with Team E
Before final backtesting, agree on:
- exact stock order,
- risk-aversion lambda,
- maximum weight,
- covariance estimation window/method,
- weekly rebalance timing,
- transaction cost assumptions,
- whether all strategies are evaluated on identical dates.

## Important caveat
The initial Team C runner is a training-period model/implementation check.
It does not perform the final walk-forward test. Team E must generate portfolio
weights from past data/predictions and apply them only to the next unseen week.
