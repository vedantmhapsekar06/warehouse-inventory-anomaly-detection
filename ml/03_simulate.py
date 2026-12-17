"""
Component 3: SIMULATED inventory on top of M5 demand.

Everything this script produces is SIMULATED. M5 unit sales are used as true demand.

The daily rules are in sim.py (simulate_sku), shared with the external test (component 9).
Entry errors come in two kinds (record / flow), and the reorder policy uses only past sales.

Outputs (data/processed):
  inventory_SIMULATED.parquet / .csv  the warehouse view, in the dashboard upload schema
  labels_SIMULATED.parquet            true demand, lost demand, true physical stock, anomaly labels
  sku_policy.csv                      per-SKU lead time, demand stats, safety stock, ROP, target
  orders_SIMULATED.parquet            every replenishment order (for service-level checks)
NEVER use the labels file as features.
"""

import json

import numpy as np
import pandas as pd

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root: config, core, sim, evaluation
import config as C
from sim import LABEL_COLS, simulate_sku

rng = np.random.default_rng(C.SEED)
df = pd.read_parquet(C.PROCESSED_DIR / "m5_clean.parquet")
split = json.loads((C.PROCESSED_DIR / "split.json").read_text())
classes = pd.read_csv(C.PROCESSED_DIR / "sku_classes.csv").set_index("item_id")


inv_rows, lab_rows, pol_rows, order_rows = [], [], [], []
for sku, g in df.groupby("item_id", sort=True):
    g = g.sort_values("day")
    days = g["day"].to_numpy()
    i_rows, l_rows, pol, o_rows = simulate_sku(
        rng, sku, g["cat_id"].iloc[0], classes.loc[sku, "abc"], days, g["date"].to_numpy(),
        g["demand"].to_numpy(), g["sell_price"].to_numpy(), g["price_carried_forward"].to_numpy())
    inv_rows += i_rows
    lab_rows += l_rows
    pol_rows.append(pol)
    order_rows += o_rows

inv = pd.DataFrame(inv_rows, columns=["date", "sku", "opening_stock", "received", "sold", "returns", "damaged",
                                      "recorded_stock", "physical_count", "on_order", "lead_time_days", "unit_price"])
lab = pd.DataFrame(lab_rows, columns=LABEL_COLS)
pol = pd.DataFrame(pol_rows)
orders = pd.DataFrame(order_rows)

# ---------------------------------------------------------------- self-checks on the simulation
eq = inv["opening_stock"] + inv["received"] - inv["sold"] + inv["returns"] - inv["damaged"]
broken = inv["recorded_stock"] != eq
assert (broken == (lab["entry_error_kind"] == "record")).all(), "stock equation breaks outside record-kind entry errors"
assert (lab["true_physical"] >= 0).all(), "negative physical stock"
assert (inv["sold"] + lab["lost_demand"] == lab["demand"]).all()
check = pd.DataFrame({"sku": inv["sku"], "date": inv["date"], "check": "stock equation broken",
                      "expected_reason": "injected entry error"})[broken]
check.to_csv(C.REPORTS_DIR / "simulation_checks.csv", index=False)

inv.to_parquet(C.PROCESSED_DIR / "inventory_SIMULATED.parquet", index=False)
out = inv.copy()
out["date"] = out["date"].dt.strftime("%Y-%m-%d")
out.to_csv(C.PROCESSED_DIR / "inventory_SIMULATED.csv", index=False)
lab.to_parquet(C.PROCESSED_DIR / "labels_SIMULATED.parquet", index=False)
pol.to_csv(C.PROCESSED_DIR / "sku_policy.csv", index=False)
orders.to_parquet(C.PROCESSED_DIR / "orders_SIMULATED.parquet", index=False)

# ---------------------------------------------------------------- summary
print(f"SIMULATED: {inv['sku'].nunique()} SKUs, {len(inv):,} SKU-days, {len(orders):,} deliveries")
print(f"Fill rate (sold / demand), all days: {inv['sold'].sum() / lab['demand'].sum():.3f}")
print(f"SKU-days with lost demand: {(lab['lost_demand'] > 0).mean():.3%}")
print(f"Physical counts: {inv['physical_count'].notna().sum():,} "
      f"({inv['physical_count'].notna().mean():.2%} of SKU-days)")
print(f"Negative recorded stock SKU-days: {(inv['recorded_stock'] < 0).sum():,}")
print("Injected anomalies (labelled):")
print(lab.loc[lab["anomaly_type"] != "", "anomaly_type"].value_counts().to_string())
print(f"Anomaly rate: {(lab['anomaly_type'] != '').mean():.3%} of SKU-days")
print("Entry errors by kind:", lab.loc[lab["anomaly_type"] == "entry_error", "entry_error_kind"].value_counts().to_dict())
print("\nReorder point by category (median over SKUs of each SKU's median, past-only policy):")
print(pol.groupby("cat_id")[["lead_time_days", "rop_first", "rop_median", "rop_last"]].median().round(2))
