# Stage 5 – Walk-forward back-test of the three strategies (Team E)

Code: `backtest/` · Outputs: `backtest/outputs/` · Tests: `tests/test_backtest.py`

```
python -m backtest.run                 # test period (the headline result), ~3 min
python -m backtest.run --split val     # validation period, for context
python -m pytest -q tests                   # includes the back-test leakage checks
```

## 1. Design

| Item | Choice |
| --- | --- |
| Universe | The 8 portfolio stocks (Nifty 50 shown only as a reference line) |
| Decision dates | Every week in the split. Test: 2025-01-03 → 2026-09-25, 91 weeks |
| Information used at week *t* | Returns of weeks *t*−51 … *t* and Team D's prediction made at *t* |
| Return earned | Weights chosen at *t* × actual returns of week *t*+1 (`target_ret_next`) |
| Covariance | Sample covariance of the last 52 weekly returns (same for both MV strategies) |
| Optimizer | Team C's `optimize_portfolio`: max μ'w − λ·w'Σw, Σw = 1, 0 ≤ w ≤ 30% |
| λ (risk aversion) | 5 (decimal weekly returns). Robustness: 0.5, 2.5, 5, 10, 25 |
| Rebalancing | Weekly, back to target weights. **No transaction costs** |
| Sharpe ratio | Annualised from weekly excess returns, risk-free 6.5% a year |

The two Mean-Variance strategies differ **only** in μ: the 52-week average (Traditional) or the neural-network forecast (AI-assisted). Everything else goes through the same function with the same inputs.

### Files in `backtest/`

| File | Contents |
| --- | --- |
| `config.py` | Every setting above, in one place |
| `data.py` | Loads `model_dataset.csv` and Team D predictions as week × ticker tables in decimal units |
| `strategies.py` | Equal weight, Traditional MV and AI-assisted MV |
| `backtest.py` | The weekly walk-forward loop and the three-strategy comparison on identical dates |
| `metrics.py` | Return, volatility, Sharpe, worst week, max drawdown, turnover and constraint checks |
| `plots.py` | Growth, drawdown and weight charts |
| `run.py` | Runs everything and writes `backtest/outputs/` |

### Outputs (`<split>` = `test` or `val`)

| File | Contents |
| --- | --- |
| `metrics_<split>.csv` | Headline table (below) |
| `weekly_returns_<split>.csv` | Realised weekly return of each strategy and of Nifty 50 |
| `weights_<strategy>_<split>.csv` | Weights chosen at every decision week |
| `robustness_risk_aversion_<split>.csv` | Sharpe ratio at each λ |
| `summary_<split>.json` | Settings, constraint checks, sanity checks, placebo test |
| `figures/e1…e4_*.png` | Cumulative growth, drawdowns, AI and traditional weights |

## 2. Results: test period (91 weeks, run once)

| Strategy | Cum. return | Ann. return | Ann. vol | Sharpe | Worst week | Max drawdown | Avg turnover |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Equal weight | −9.21% | −5.37% | 12.52% | −0.898 | −5.32% | −20.03% | 0% |
| Traditional MV | −9.19% | −5.36% | 14.50% | **−0.756** | −7.73% | −26.65% | 8.7% |
| AI-assisted MV | −10.47% | −6.12% | 14.16% | −0.835 | −6.03% | −22.59% | 43.9% |
| *Nifty 50 (reference)* | −3.60% | −2.07% | 12.59% | −0.623 | −5.31% | −13.73% | – |

* **AI-assisted MV does not beat Traditional MV.** Its Sharpe ratio is lower at every λ tested: the gap is −0.16, −0.10, −0.08, −0.24 and −0.28 for λ = 0.5 to 25. It beats equal weighting only at λ ≤ 5.
* **Team D's alternative model (refit on train+val) does worse,** with a Sharpe ratio of −0.910.
* **The NN's ranking is no better than chance.** Shuffling the NN forecasts across stocks each week (200 draws) gives a mean Sharpe ratio of −1.01, with a 90% range of −1.54 to −0.42. In 28% of draws the shuffled forecasts do at least as well as the real ones.
* **AI-assisted MV trades five times as much** as Traditional MV, with about 44% weekly turnover against 9%. Any transaction cost would widen the gap.
* All three strategies lost money in a falling market. The 8-stock basket did worse than the Nifty 50 index.

### Validation period, for context (104 weeks, 2023–2024)

Sharpe ratios: AI-assisted MV 1.473 · Traditional MV 1.382 · Equal weight 1.184 · Nifty 50 0.800. Shuffled forecasts match or beat the real ones in 11% of draws.

Team D chose its model on this period, so the validation edge is optimistic by construction. The advantage disappears on the unseen test period. This matches Team D's prediction-level result (`docs/neural_network.md`): the network gives no meaningful improvement over the 52-week average.

**Answer to the research question:** with these 8 stocks and these features, feeding neural-network forecasts into Mean-Variance did **not** produce better risk-adjusted portfolios out of sample than using historical averages.

## 3. Checks

All three checks are recorded in `summary_<split>.json` and pass on both splits.

1. **AI-MV given the 52-week mean as its "prediction" reproduces Traditional MV exactly** (max weight difference about 1e-15). This proves the two strategies share every other input.
2. **Adding the same constant to every prediction leaves the weights unchanged.** Only the ranking and spread of forecasts matter, so the NN's level bias is irrelevant.
3. **Perfect-foresight predictions earn a Sharpe ratio of 6.8 on test, against −0.76 for Traditional MV.** This proves the predictions actually reach the weights. The check leaks by design and is only a wiring test.

The weight constraints (sum = 1, no shorts, ≤ 30%) hold at every rebalance for every strategy.

`tests/test_backtest.py` also checks four things:
* The return earned is next week's return.
* The history passed to a strategy ends at *t*.
* Changing future data does not change past weights.
* A missing prediction raises an error instead of being filled silently.

## 4. Changes from the original Colab prototype (`CF_Project.ipynb`, removed; see git history)

The package reproduces the notebook's main table exactly. It differs in five ways:

* **It uses Team C's shared optimizer** instead of a second copy. The notebook minimised ½·λ'·w'Σw − μ'w with λ' = 10, which is the same problem as Team C's λ = 5. The notebook's λ grid 1–50 is therefore 0.5–25 here.
* **It has no silent fallbacks.** The notebook switched to equal weights if the optimizer failed and set a missing prediction to 0. It also replaced the whole NN with the trailing mean if the predictions file was missing. Any of these could quietly change what is being compared, so each one now raises an error.
* **It corrects the noise sanity check.** The notebook expected random predictions to give roughly equal-weight results. They do not: MV with random μ gives a different, random portfolio. That check is replaced by the placebo test and checks 2 and 3 above.
* **It uses repo-relative paths** instead of `/content/...`, so it runs locally and in Colab. Outputs are written into the repo.
* **It adds** the Nifty 50 reference, turnover, the refit sensitivity check and the validation-period run.

## 5. Limitations

* No transaction costs, taxes or slippage. These would hurt the high-turnover AI strategy most.
* There are only 8 stocks and 91 test weeks, so Sharpe differences of about 0.1 are well within noise.
* The covariance is a plain 52-week sample estimate, with no shrinkage.
* Returns are computed from weekly closes as if trades happen at the close of week *t*.
