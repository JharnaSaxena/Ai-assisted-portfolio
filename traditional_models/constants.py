"""Shared project configuration for Team C."""
ASSETS = [
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "HINDUNILVR.NS",
    "SUNPHARMA.NS",
    "LT.NS",
    "MARUTI.NS",
    "BHARTIARTL.NS",
]

DATE_COLUMN = "week_ending"

# Initial project settings. Confirm the 30% cap against the official
# assessment instructions/group methodology before final submission.
DEFAULT_MAX_WEIGHT = 0.30

# Starting value only; it is a tunable modelling parameter, not a
# value specified in the Project Plan.
DEFAULT_RISK_AVERSION = 5.0

# Team B's returns CSV stores percentage points: 2.0 means +2%.
PERCENT_TO_DECIMAL = 100.0

TRAIN_START = "2017-01-01"
TRAIN_END = "2022-12-31"
