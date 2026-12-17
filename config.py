"""
All thresholds and constants for the warehouse inventory anomaly project.
Every value has a reason next to it. Values marked "default agreed with user"
were proposed and accepted on 2026-12-17.

NOTE: the inventory layer built on top of M5 is SIMULATED. Results show the
method works under these assumptions, not real warehouse performance.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
# The two environment variables exist only so the pipeline can be smoke-tested on a
# small fixture without overwriting real outputs. Leave them unset for real runs.
RAW_DIR = Path(os.environ.get("WAREHOUSE_RAW_DIR", ROOT / "data" / "raw"))
WORK_DIR = Path(os.environ.get("WAREHOUSE_WORK_DIR", ROOT))
PROCESSED_DIR = WORK_DIR / "data" / "processed"
REPORTS_DIR = WORK_DIR / "reports"
MODELS_DIR = WORK_DIR / "models"      # saved models + event calendar, shipped with the dashboard
EVENTS_FILE = MODELS_DIR / "events.csv"

# Prefer the evaluation file (1,941 days, the full public history). The validation file is the
# same data ending 28 days earlier (1,913 days); it is used if it is the only one present.
SALES_FILE = RAW_DIR / "sales_train_evaluation.csv"
if not SALES_FILE.exists() and (RAW_DIR / "sales_train_validation.csv").exists():
    SALES_FILE = RAW_DIR / "sales_train_validation.csv"
CALENDAR_FILE = RAW_DIR / "calendar.csv"
PRICES_FILE = RAW_DIR / "sell_prices.csv"

# ---------------------------------------------------------------- reproducibility
SEED = 42  # fixed so the SKU sample, simulation and models are repeatable

# ---------------------------------------------------------------- data scope
STORE_ID = "CA_1"   # default agreed with user; one store keeps the simulation tractable
N_SKUS = 100        # from the brief
# Sales tiers built from training-period total units, split into thirds.
TIER_SIZES = {"high": 34, "medium": 33, "low": 33}  # sums to 100; one extra in "high"
# A SKU must be on sale (has a sell price) on at least this share of training days.
# Reason: a SKU launched near the end of training has too little history to learn from.
MIN_TRAIN_ON_SALE_SHARE = 0.5

# ---------------------------------------------------------------- chronological split
# Applied to the 1,941 M5 days. Two 28-day gaps are removed first, then the rest is
# split 70/15/15. The gap equals the longest target horizon (28 days), so no training
# target overlaps validation and no validation target overlaps test.
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
GAP_DAYS = 28
N_WALK_FORWARD_FOLDS = 3  # tuning and early stopping inside the training period only

# ---------------------------------------------------------------- simulated inventory
# Lead time in days by M5 category (default agreed with user). Fresh/fast food is
# replenished quickly; hobby goods often come from slower suppliers.
LEAD_TIME_DAYS = {"FOODS": 3, "HOUSEHOLD": 7, "HOBBIES": 10}
# Random supplier delays, so stockouts are not fully predictable from the policy.
SUPPLIER_DELAY_PROB = 0.20   # 20% of orders arrive late
SUPPLIER_DELAY_MIN = 1       # days, uniform integer
SUPPLIER_DELAY_MAX = 5

# Reorder-point inputs use only the past: mean/std of daily SALES over the last 365 days,
# refreshed every 28 days. Days 1-28 start from that period's demand (never scored: features
# need 29 days of history). Reason: a policy fitted on the whole training period would leak
# later demand into earlier stock levels.
POLICY_HISTORY_DAYS = 365
POLICY_REFRESH_DAYS = 28
POLICY_WARMUP_DAYS = 28

# Order-up-to target = reorder point + mean daily demand * TARGET_COVER_DAYS.
# Reason: covers roughly two weeks of demand above the reorder point, a common order cycle.
TARGET_COVER_DAYS = 14

# Safety stock z for a 95% cycle service level (normal, independent daily demand assumed).
SERVICE_Z = 1.645

# Returns: share of yesterday's units sold that come back (binomial draw).
RETURN_RATE = 0.01
# Damage: share of on-hand stock damaged per day (binomial draw).
DAMAGE_RATE = 0.005

# Physical cycle counts by ABC class (every N days).
# Reason: A items carry most revenue, so they are counted most often.
COUNT_EVERY_DAYS = {"A": 7, "B": 14, "C": 28}
# ABC thresholds on cumulative training revenue share (classic 80/15/5 split).
ABC_CUTOFFS = {"A": 0.80, "B": 0.95}
# XYZ thresholds on coefficient of variation of daily training demand.
XYZ_CUTOFFS = {"X": 0.5, "Y": 1.0}  # CV <= 0.5 -> X, <= 1.0 -> Y, else Z

# Legitimate miscounts: on this share of counts the counted value is off by a small amount.
MISCOUNT_PROB = 0.10
MISCOUNT_MAX_SHARE = 0.02   # up to 2% of stock
MISCOUNT_MIN_UNITS = 1      # but at least 1 unit

# ---------------------------------------------------------------- injected anomalies (simulated, labelled)
# About 1.5% of SKU-days get an anomaly event. Each event lasts one day; its effect
# carries into later days through the stock balance.
ANOMALY_RATE = 0.015
ANOMALY_TYPE_SHARES = {           # equal split across the four types
    "shrinkage": 0.25,            # physical stock only (theft/loss), records unaware
    "entry_error": 0.25,          # records only (wrong number typed)
    "duplicate_receipt": 0.25,    # records only (receipt booked twice)
    "demand_spike": 0.25,         # real demand burst
}
# Sizes are relative to the SKU's mean daily training demand so that they matter for
# both fast and slow sellers: size = max(min units, round(uniform(lo, hi) * mean)).
SHRINK_MULT, SHRINK_MIN = (1.0, 3.0), 1            # 1-3 days of demand lost, capped at stock
ENTRY_ERROR_MULT, ENTRY_ERROR_MIN = (2.0, 5.0), 2  # sign is random (+ or -)
# Share of entry errors typed into a flow column (received / damaged), so the stock equation
# still holds and only a count reveals them. The rest overwrite recorded_stock and break it.
# Reason: without this, every entry error would be caught by the equation rule by construction.
ENTRY_ERROR_FLOW_SHARE = 0.5
SPIKE_MULT, SPIKE_MIN = (3.0, 6.0), 3              # extra demand on top of M5 demand
# Duplicate receipt: the next delivery is booked twice (size = that delivery).
# Strict scoring: an anomaly counts as detected only if an alert fires on one of its
# "signal days": the day it happens, or the first physical count after it (the first day a
# records-only problem can be seen), if that count is within this many days. An alert is
# a true positive only if it falls on some anomaly's signal day.
DETECT_WINDOW_MAX_DAYS = 28

# ---------------------------------------------------------------- anomaly detection
# Rule: physical count differs from recorded stock by more than max(units, share * recorded).
COUNT_TOL_UNITS = 2
COUNT_TOL_SHARE = 0.05
# Modified z-score (Iglewicz and Hoaglin, 1993).
MODZ_CONST = 0.6745
MODZ_MEANAD_CONST = 1.253314
MODZ_THRESHOLD = 3.5
# Median and MAD use only the past, as a real warehouse would: sales over the previous
# 56 days (8 weeks, so every weekday appears 8 times), needing at least 28 of them;
# count-based values over all previous counts, needing at least 3.
MODZ_WINDOW_DAYS = 56
MODZ_MIN_PERIODS = 28
MODZ_MIN_COUNTS = 3
IFOREST_N_ESTIMATORS = 200

# ---------------------------------------------------------------- overstock
OVERSTOCK_DAYS_OF_COVER = 60  # default agreed with user
# Days of cover = on hand / (28-day forecast / 28). Reason: the 28-day total is steadier than
# the 7-day one for slow sellers, so fewer flags come from a single quiet week.
# Zero forecast: stock > 0 counts as overstock; stock == 0 does not.

# ---------------------------------------------------------------- risk score
RISK_W_VALUE = 0.6
RISK_W_SEVERITY = 0.4
RISK_BAND_HIGH = 70
RISK_BAND_MEDIUM = 40
# Severity per alert type (0-1), default agreed with user. Overstock uses its excess share.
SEVERITY = {
    "stockout": 0.9,
    "shrinkage": 0.8,
    "duplicate_receipt": 0.6,
    "entry_error": 0.5,
    "demand_spike": 0.4,
}

# ---------------------------------------------------------------- models
# Starting LightGBM settings to limit overfitting (from the brief).
LGB_BASE_PARAMS = {
    "num_leaves": 31,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "learning_rate": 0.05,
    "seed": SEED,
    "verbose": -1,
}
LGB_OBJECTIVE_REG = "tweedie"   # non-negative unit counts with many zeros
LGB_TWEEDIE_POWER = 1.1
# Small grid searched with walk-forward folds (both values stay within the brief's limits).
LGB_GRID = [
    {"num_leaves": 15, "min_data_in_leaf": 100},
    {"num_leaves": 31, "min_data_in_leaf": 100},
    {"num_leaves": 31, "min_data_in_leaf": 200},
]
LGB_MAX_ROUNDS = 2000
LGB_EARLY_STOP = 100
# Early stopping inside each fold uses the last ES_HOLDOUT_DAYS of that fold's fitting rows
# (with a GAP_DAYS gap), never the fold's own evaluation block, so fold scores stay fair.
ES_HOLDOUT_DAYS = 56
# Walk-forward folds: the last 3 blocks of this many training days, each with a
# GAP_DAYS gap after the rows used to fit it.
WF_FOLD_DAYS = 120
FORECAST_HORIZONS = [7, 28]
# Risk weight variants for the sensitivity check: (value weight, severity weight).
RISK_WEIGHT_VARIANTS = [(0.4, 0.6), (0.5, 0.5), (0.8, 0.2), (1.0, 0.0)]
# If validation error is this much worse than training error, investigate.
OVERFIT_GAP = 0.15
# If a model does not beat its baseline on every walk-forward fold, the baseline is used
# for that task and this is reported (default agreed with user).

# ---------------------------------------------------------------- dashboard
MIN_HISTORY_DAYS = 29  # 28-day lags/rolls plus the current day
