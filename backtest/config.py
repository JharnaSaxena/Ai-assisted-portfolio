"""Settings shared by every Team E back-test run.

Change a value here, not inside a function, so all strategies stay comparable.
"""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "Data" / "data_out"
MODEL_DATASET = DATA_DIR / "model_dataset.csv"
PREDICTIONS = REPO_ROOT / "neural_network" / "outputs" / "predictions_portfolio.csv"
OUTPUT_DIR = REPO_ROOT / "backtest" / "outputs"

# Look-back window for the covariance matrix and the historical-mean forecast.
LOOKBACK_WEEKS = 52

# Lambda in Team C's objective:  mu'w - lambda * w'Sigma w  (decimal returns).
# The original Colab notebook used 0.5 * lambda' * w'Sigma w with lambda' = 10,
# which is the same problem as lambda = 5 here.
RISK_AVERSION = 5.0
MAX_WEIGHT = 0.30

# Annual risk-free rate used in the Sharpe ratio (approx. Indian 91-day T-bill).
RISK_FREE_ANNUAL = 0.065
WEEKS_PER_YEAR = 52
RISK_FREE_WEEKLY = RISK_FREE_ANNUAL / WEEKS_PER_YEAR

# Risk-aversion values for the robustness table (Team C convention).
RISK_AVERSION_GRID = (0.5, 2.5, 5.0, 10.0, 25.0)

SEED = 999
