# Stage 4 – Neural network for next-week return prediction (Team D)

Code: [neural_network/nn_pipeline.py](../neural_network/nn_pipeline.py) (library), [neural_network/run.py](../neural_network/run.py) (runner).
Data: [data_pipeline/build_universe.py](../data_pipeline/build_universe.py) (49-stock training universe).
Outputs: `neural_network/outputs/` (tables, predictions, figures). All returns are in **percent**.

## 1. How to reproduce

```
python data_pipeline/build_dataset.py --source csv      # 8-stock dataset (Team B)
python data_pipeline/build_universe.py --source csv     # 49-stock universe (offline from Data/data_raw_universe)
python -m neural_network.run                   # ~9 min on a laptop CPU; fixed seeds
python -m pytest -q tests                     # leakage / correctness checks
```
Drop `--source csv` from `build_universe.py` to re-download from Yahoo Finance.

## 2. Two training universes

| Universe | Stocks | Training rows (after embargo) | Why |
| --- | --- | --- | --- |
| `portfolio8` | the 8 portfolio stocks | 2,496 | the stocks we actually hold |
| `nifty2017` | Nifty 50 members as of **Jan 2017** (49 available) | ≈15,300 | pooled model as in Gu, Kelly & Xiu (2020): more examples of the same feature→return relation |

* The universe is fixed at the **start of training** (Jan 2017), not today's Nifty 50, to avoid survivorship bias.
  HDFC Ltd (merged 2023) and Tata Motors DVR (converted 2024) are no longer on Yahoo and are missing – a documented limitation.
* Same weekly convention, features, target and splits as Team B (functions are imported, not copied).
  Check: the 8 portfolio stocks match `Data/data_out/model_dataset.csv` on all 4,064 rows (max diff 1e-4, rounding).
* Tata Motors' Oct-2025 demerger is not adjusted by Yahoo (₹655 → ₹392 overnight). The 9 rows whose features or
  target touch that week are removed; prices are not altered. All other >25% weeks were checked and are real events.

## 3. Model

| Item | Choice |
| --- | --- |
| Inputs | `ret_1w`, `ret_4w`, `vol_8w`, `nifty_ret_1w`, `volume_ratio_8w`; optional 6th: `mom_52w` (compounded 52-week return). Either **z-scored** with train-only mean/std, or **cross-sectionally ranked** to [−1, 1] within each week (Nifty return stays z-scored, it is the same for every stock) |
| Output | one number: predicted return of the stock in week t+1 (%). *Relative* variant: return minus that week's average across the universe |
| Architecture | feedforward MLP, ReLU, hidden layers (16) or (32, 16), linear output |
| Loss / training | squared error, Adam (lr 0.001), batch 256, L2 penalty α ∈ {0.001, 0.1, 3}. Training labels winsorised at the train 1st/99th percentile (robustness to crash weeks, similar purpose to Gu et al.'s Huber loss) |
| Early stopping | after every epoch, validation MSE; keep the best epoch, stop after 12 epochs without improvement (max 150) |
| Ensembling | average of 3 seeds during search, 10 seeds for the final model (Gu et al. also average several networks) |
| Single vs per-stock model | one pooled model per universe. A per-stock model would have only ~313 training weeks and fits noise |

### Leakage controls (tested in `tests/test_neural_network.py`)
* Chronological splits; the **embargo** drops the last row of train and val because its target week lies in the next split.
* Scaler and winsorisation limits are fitted on training rows only; cross-sectional ranks use only same-week stocks.
* The 52-week benchmark and momentum at week t use weeks t−51…t only (test truncates the future and checks equality).
* The test split is predicted once, after the model is frozen.

## 4. Model selection (pre-registered, validation only)

1. Within each of 4 families (universe × target type): choose features / momentum / layers / α by **validation MSE** (24 configs per family, 96 total).
2. Across the 4 family winners: choose the highest **validation mean weekly rank IC on the 8 portfolio stocks**.
   Reason: mean–variance weights depend only on *differences* between stocks' expected returns – adding the same constant to every stock leaves the weights unchanged (weights sum to 1). Ranking skill on the stocks we hold is what Stage 5 uses.
3. Retrain the winner with 10 seeds → frozen model for the test period. A **pre-defined** alternative (refit on train+val with the median early-stopping epoch count) is saved as `nn_pred_refit_pct` for a Stage 6 sensitivity check.

**Selected:** `8 stocks · raw target · cross-sectional-rank features · no momentum · (32, 16) · α = 3`.
All 96 configurations: `neural_network/outputs/search_results.csv`.

## 5. Results (8 portfolio stocks)

| Split | Model | MAE % | RMSE % | Dir. acc. % | Pred. std % | Rank IC | IC t-stat | DM vs bench |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Validation | Neural network | 2.040 | **2.689** | 56.0 | 0.15 | 0.003 | 0.07 | −1.72 |
| Validation | 52-week mean | 2.064 | 2.714 | 51.8 | 0.34 | **0.046** | 1.16 | – |
| Validation | Zero | 2.061 | 2.716 | – | 0 | – | – | – |
| **Test** | Neural network | 2.262 | 2.961 | 48.5 | 0.15 | 0.030 | 0.82 | +0.73 |
| **Test** | 52-week mean | 2.236 | 2.943 | 51.5 | 0.34 | **0.060** | 1.46 | – |
| **Test** | Zero | **2.229** | **2.923** | – | 0 | – | – | – |
| Test (sensitivity) | NN refit on train+val | 2.260 | 2.959 | 48.5 | 0.14 | 0.033 | 0.92 | +0.68 |

DM = Diebold–Mariano statistic on squared errors (weekly averages, Newey–West s.e.); negative = network better, |DM| > 1.96 significant at 5%.

Validation comparison of the four families (`d2_family_selection_validation.png`): **all four have a negative validation IC on the 8 stocks**; the pooled 49-stock models did **not** rank our 8 stocks better than the 8-stock model.

## 6. Interpretation (what to say in the report / viva)

* **No meaningful predictive improvement.** On validation the network has a slightly lower RMSE than the benchmark (DM −1.72, not significant at 5%) because it shrinks its predictions towards the average. On test it is slightly worse than both the benchmark and a zero forecast. Differences are hundredths of a percentage point against a 2.9% error.
* **Flat predictions are the correct behaviour, not a bug.** With a correlation ρ between forecasts and outcomes, the MSE-optimal forecast spread is about ρ × σ(actual) ≈ 0.03 × 2.9% ≈ 0.1%. Our network's spread is 0.15%. A "predicted vs actual" scatter will never lie on the 45° line; the bucket chart (`d3`) and the IC are the right diagnostics.
* **Ranking skill is not statistically different from zero** (test IC 0.030, t = 0.8, over 91 weeks). The simple 52-week mean ranked stocks somewhat better in both periods (IC 0.046 / 0.060), but also not significantly.
* **More stocks did not help here.** The pooled 49-stock model had more data, but its relation between these 5 short-horizon features and next-week returns did not transfer to our 8 large caps in 2023–24. Plausible reasons: short-term reversal/momentum effects are weak in the largest, most liquid stocks; the 2017 universe includes distressed names (Yes Bank, Vodafone Idea) whose dynamics differ.
* **Bias does not matter for the portfolio; ranking does.** A constant error shifts all predicted returns equally and cancels in the optimiser.
* **Model selection was itself noisy.** IC standard errors (~0.035) are as large as the differences between configurations; the selected family was the "least negative" one. This is reported, not hidden.
* **Implication for Stage 5/6:** expected-return differences from the network are small relative to the risk term, so the AI-assisted mean–variance portfolio should be close to the minimum-variance end of the frontier. Whether the weak signal helps is judged by the back-test, not by RMSE.

## 7. Simplifications vs Gu, Kelly & Xiu (2020)
5–6 price/volume features instead of 94 firm characteristics + macro interactions; weekly instead of monthly horizon;
49 stocks instead of ~30,000; scikit-learn MLP with squared loss + winsorised labels instead of Huber loss and batch-norm;
a single fixed validation window instead of annually rolling re-estimation.
