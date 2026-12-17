"""
Component 1: load M5 for one store, define the chronological split, and sample 100 SKUs.

Assumption (stated in README): M5 unit sales are treated as TRUE DEMAND. Real sales are
capped by available stock, so this overstates demand on days the real store was out of stock.

Outputs (data/processed):
  m5_store_long.parquet  one row per SKU-day for the 100 sampled SKUs, days with a price only
  sample_skus.csv        the sampled SKUs with tier, category and training stats
  split.json             day numbers for train / gap / validation / gap / test
"""

import json

import numpy as np
import pandas as pd

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root: config, core, sim, evaluation
import config as C

rng = np.random.default_rng(C.SEED)
C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- read raw files
for f in [C.SALES_FILE, C.CALENDAR_FILE, C.PRICES_FILE]:
    if not f.exists():
        raise SystemExit(f"Missing {f}. Download it from the Kaggle M5 competition into {C.RAW_DIR}.")

calendar = pd.read_csv(C.CALENDAR_FILE, parse_dates=["date"])
sales = pd.read_csv(C.SALES_FILE)
prices = pd.read_csv(C.PRICES_FILE)

sales = sales[sales["store_id"] == C.STORE_ID].copy()
prices = prices[prices["store_id"] == C.STORE_ID].copy()
print(f"Store {C.STORE_ID}: {len(sales)} SKUs in sales file, {len(prices)} weekly price rows")

day_cols = [c for c in sales.columns if c.startswith("d_")]
n_days = len(day_cols)

# ---------------------------------------------------------------- chronological split (by day number)
usable = n_days - 2 * C.GAP_DAYS
n_train = round(usable * C.TRAIN_FRAC)
n_val = round(usable * C.VAL_FRAC)
n_test = usable - n_train - n_val
split = {
    "train": [1, n_train],
    "gap1": [n_train + 1, n_train + C.GAP_DAYS],
    "val": [n_train + C.GAP_DAYS + 1, n_train + C.GAP_DAYS + n_val],
    "gap2": [n_train + C.GAP_DAYS + n_val + 1, n_train + 2 * C.GAP_DAYS + n_val],
    "test": [n_days - n_test + 1, n_days],
}
day_to_date = dict(zip(calendar["d"].str[2:].astype(int), calendar["date"]))
for k, (a, b) in split.items():
    print(f"  {k:6s} d_{a:<5d}-d_{b:<5d} {day_to_date[a].date()} to {day_to_date[b].date()}  ({b - a + 1} days)")
split_out = {k: {"first_day": a, "last_day": b,
                 "first_date": str(day_to_date[a].date()), "last_date": str(day_to_date[b].date())}
             for k, (a, b) in split.items()}
(C.PROCESSED_DIR / "split.json").write_text(json.dumps(split_out, indent=2))

# ---------------------------------------------------------------- long format with daily price
long = sales.melt(id_vars=["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"],
                  value_vars=day_cols, var_name="d", value_name="demand")
long["day"] = long["d"].str[2:].astype(int)
long = long.merge(calendar[["d", "date", "wm_yr_wk"]], on="d", how="left")
long = long.merge(prices[["item_id", "wm_yr_wk", "sell_price"]], on=["item_id", "wm_yr_wk"], how="left")

# Days before a product was first on sale have no price: excluded (brief).
first_price_day = long.loc[long["sell_price"].notna()].groupby("item_id")["day"].min()
long["first_price_day"] = long["item_id"].map(first_price_day)
before_launch = long["day"] < long["first_price_day"]
print(f"Rows before first sale price (excluded): {before_launch.sum():,}")
long = long[~before_launch].copy()

# Price gaps after launch are NOT filled here; they are logged and handled in validation.
n_gap = long["sell_price"].isna().sum()
print(f"Rows after launch with no price (left as missing, handled in validation): {n_gap:,}")

# ---------------------------------------------------------------- eligibility and tiers (training period only)
train_mask = long["day"] <= split["train"][1]
tr = long[train_mask]
stats = tr.groupby("item_id").agg(
    cat_id=("cat_id", "first"),
    dept_id=("dept_id", "first"),
    train_days_on_sale=("sell_price", "count"),
    train_units=("demand", "sum"),
    train_mean_daily=("demand", "mean"),
    train_zero_share=("demand", lambda s: (s == 0).mean()),
)
stats["train_on_sale_share"] = stats["train_days_on_sale"] / n_train
eligible = stats[stats["train_on_sale_share"] >= C.MIN_TRAIN_ON_SALE_SHARE].copy()
print(f"SKUs eligible (on sale >= {C.MIN_TRAIN_ON_SALE_SHARE:.0%} of training days): "
      f"{len(eligible)} of {len(stats)}")

# Thirds by total training units. rank(method='first') breaks ties deterministically.
r = eligible["train_units"].rank(method="first")
eligible["tier"] = pd.qcut(r, 3, labels=["low", "medium", "high"]).astype(str)

picked = []
for tier, n in C.TIER_SIZES.items():
    pool = eligible.index[eligible["tier"] == tier].sort_values()
    picked.extend(rng.choice(pool, size=n, replace=False))
sample = eligible.loc[sorted(picked)].reset_index()
sample.to_csv(C.PROCESSED_DIR / "sample_skus.csv", index=False)

out = long[long["item_id"].isin(sample["item_id"])].copy()
out = out[["id", "item_id", "dept_id", "cat_id", "store_id", "d", "day", "date", "wm_yr_wk",
           "sell_price", "demand"]].sort_values(["item_id", "day"]).reset_index(drop=True)
out.to_parquet(C.PROCESSED_DIR / "m5_store_long.parquet", index=False)

# ---------------------------------------------------------------- summary
print(f"\nSampled {len(sample)} SKUs, {len(out):,} SKU-days")
print("\nSKUs by tier and category:")
print(pd.crosstab(sample["tier"], sample["cat_id"], margins=True))
print("\nTraining-period stats by tier (sample):")
print(sample.groupby("tier")[["train_mean_daily", "train_zero_share", "train_on_sale_share"]]
      .agg(["median", "min", "max"]).round(3).T)
print("\nTier thresholds on training units (eligible SKUs):")
print(eligible.groupby("tier")["train_units"].agg(["min", "max", "count"]))
