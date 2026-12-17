"""
Component 4: features, targets and the chronological split.

Features are built by core.build_features from the warehouse view only (the upload schema),
the same function the dashboard uses. At the end of day t, features use data up to t;
targets use days after t:
  y_7, y_28       total TRUE demand over days t+1..t+7 and t+1..t+28   (labels file)
  y_stockout      any lost demand over days t+1..t+lead time          (labels file)
Labels, demand and lost demand are joined only as targets / evaluation columns.

Outputs:
  models/events.csv               event calendar shipped with the dashboard
  data/processed/features.parquet features + targets + split + evaluation-only columns
"""

import json

import numpy as np
import pandas as pd

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root: config, core, sim, evaluation
import config as C
import core

C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
cal = pd.read_csv(C.CALENDAR_FILE, parse_dates=["date"])
cal["event"] = (cal["event_name_1"].notna() | cal["event_name_2"].notna()).astype(int)
cal[["date", "event"]].assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d")).to_csv(C.EVENTS_FILE, index=False)
events = core.load_events()

inv = pd.read_parquet(C.PROCESSED_DIR / "inventory_SIMULATED.parquet")
lab = pd.read_parquet(C.PROCESSED_DIR / "labels_SIMULATED.parquet")
split = json.loads((C.PROCESSED_DIR / "split.json").read_text())

raw = inv.copy()
raw["date"] = raw["date"].dt.strftime("%Y-%m-%d")
clean, rejected = core.validate_upload(raw)
print(f"Upload-schema validation of the simulated data: {len(clean):,} clean, {len(rejected)} rejected")
if len(rejected):
    rejected.to_csv(C.REPORTS_DIR / "features_rejected_rows.csv", index=False)
    raise SystemExit("Simulated data failed validation; see reports/features_rejected_rows.csv")

feat = core.build_features(clean, events)
feat = feat.merge(lab, on=["sku", "date"], how="left", validate="one_to_one")
assert feat["day"].notna().all()

# Targets from consecutive days of each SKU (validated: one run per SKU).
assert (feat.groupby("sku")["run"].nunique() == 1).all(), "gap inside a SKU history"
g = feat.groupby("sku", sort=False)
cs = g["demand"].cumsum()
for h in C.FORECAST_HORIZONS:
    feat[f"y_{h}"] = cs.groupby(feat["sku"]).shift(-h) - cs  # NaN when the window runs past the data
lost_pos = (feat["lost_demand"] > 0).astype(int)
cl = lost_pos.groupby(feat["sku"]).cumsum()
feat["y_stockout"] = np.nan
for L, idx in feat.groupby("lead_time_days").groups.items():
    fut = cl.groupby(feat["sku"]).shift(-int(L))
    feat.loc[idx, "y_stockout"] = ((fut - cl)[idx] > 0).astype(float).where(fut[idx].notna())

def part(day):
    for k, v in split.items():
        if v["first_day"] <= day <= v["last_day"]:
            return k
    return "outside"
feat["split"] = feat["day"].map({d: part(d) for d in feat["day"].unique()})

leak = {"demand", "lost_demand", "true_physical", "anomaly_type", "anomaly_size"} & set(core.MODEL_FEATURES + core.IFOREST_FEATURES)
assert not leak, f"label columns used as features: {leak}"
feat.to_parquet(C.PROCESSED_DIR / "features.parquet", index=False)

usable = feat["enough_history"]
print(f"Rows: {len(feat):,}; rows with >= {C.MIN_HISTORY_DAYS} days of history: {usable.sum():,}")
summ = feat[usable].groupby("split").agg(rows=("sku", "size"), y7_mean=("y_7", "mean"), y28_mean=("y_28", "mean"),
                                         stockout_rate=("y_stockout", "mean"),
                                         anomaly_days=("anomaly_type", lambda s: (s != "").sum()))
print(summ.reindex(["train", "gap1", "val", "gap2", "test"]).round(3))
print("\nFeature missing shares (usable rows):")
print(feat.loc[usable, core.MODEL_FEATURES].isna().mean().round(3).sort_values(ascending=False).head(8).to_string())
