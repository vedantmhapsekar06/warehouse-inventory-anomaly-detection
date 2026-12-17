"""
Component 8: risk score and recommended action for every alert, using exactly the code
path the dashboard uses (core.predict + core.build_alerts on saved models).

risk = 100 * probability * (w_value * value_rank + w_severity * severity), alert rows only
  probability  calibrated stockout probability / calibrated anomaly probability (1 if a
               rule fired: a broken record is a fact) / 1 for overstock (observed)
  value_rank   percentile of units at risk * unit price among the alerts scored together
  severity     config.SEVERITY per alert type; overstock uses its excess share of stock
Bands: High >= 70, Medium 40-70, Low < 40. Sensitivity: band counts and ranking changes
under the weight variants in config.RISK_WEIGHT_VARIANTS.

Outputs: reports/alerts_val.csv, reports/alerts_test.csv, reports/risk_sensitivity.csv,
         reports/demo_upload_SIMULATED.csv (last 150 days, for trying the dashboard)
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root: config, core, sim, evaluation
import config as C
import core

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
feat = pd.read_parquet(C.PROCESSED_DIR / "features.parquet")
models = core.load_models()
scored = core.predict(feat, models)

for part in ["val", "test"]:
    al = core.build_alerts(scored[scored["split"] == part])
    al.to_csv(C.REPORTS_DIR / f"alerts_{part}.csv", index=False)
    n_days = scored.loc[scored["split"] == part, "date"].nunique()
    print(f"\n=== {part}: {len(al):,} alerts over {n_days} days (SIMULATED) ===")
    print(pd.crosstab(al["alert_type"], al["band"], margins=True).reindex(columns=["High", "Medium", "Low", "All"], fill_value=0))
    print("\nActions:", al["action"].value_counts().to_dict())
    print(f"Reorder quantity: median {al.loc[al['action'] == 'Reorder', 'reorder_qty'].median()}, "
          f"total {al.loc[al['action'] == 'Reorder', 'reorder_qty'].sum():,}")

    # Are high-risk alerts more often real? Stockout alerts: did a stockout follow?
    so = al[al["alert_type"] == "stockout"].merge(scored[["sku", "date", "y_stockout"]], on=["sku", "date"])
    if len(so):
        print("Share of stockout alerts followed by a real stockout, by band:",
              so.groupby("band")["y_stockout"].mean().round(3).to_dict())

    if part == "test":
        rows, base = [], al["risk"].to_numpy()
        top_base = set(al.nlargest(min(50, len(al)), "risk").index)
        for wv, ws in C.RISK_WEIGHT_VARIANTS:
            v = core.score_risk(al, wv, ws)
            rows.append({"w_value": wv, "w_severity": ws, **v["band"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0).to_dict(),
                         "spearman_vs_default": spearmanr(base, v["risk"]).statistic,
                         "top50_overlap": len(top_base & set(v.nlargest(min(50, len(v)), "risk").index)) / max(len(top_base), 1)})
        rows.insert(0, {"w_value": C.RISK_W_VALUE, "w_severity": C.RISK_W_SEVERITY,
                        **al["band"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0).to_dict(),
                        "spearman_vs_default": 1.0, "top50_overlap": 1.0})
        sens = pd.DataFrame(rows)
        sens.to_csv(C.REPORTS_DIR / "risk_sensitivity.csv", index=False)
        print("\nRisk weight sensitivity (test alerts):")
        print(sens.round(3).to_string(index=False))

# Demo upload for the dashboard: the last 150 days of every SKU, in the upload schema.
inv = pd.read_csv(C.PROCESSED_DIR / "inventory_SIMULATED.csv")
last = sorted(inv["date"].unique())[-150:]
inv[inv["date"].isin(last)].to_csv(C.REPORTS_DIR / "demo_upload_SIMULATED.csv", index=False)
print(f"\nDemo upload written: {len(last)} days x {inv['sku'].nunique()} SKUs")
