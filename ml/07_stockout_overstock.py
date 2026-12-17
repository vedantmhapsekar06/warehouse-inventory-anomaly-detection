"""
Component 7: stockout prediction, service level achieved, and overstock.

Stockout: LightGBM classifier for "any unmet demand within the SKU's lead time" (y_stockout).
  Same walk-forward folds as the forecast (early stopping on the end of each fold's fitting rows). Kept only if it beats the rule
  (recorded + on order <= estimated reorder point) on PR-AUC in every fold.
  Probabilities are calibrated with isotonic regression on validation; the alert threshold
  (max F1) is chosen on validation. Test is scored once.
Service level: the policy targets a 95% cycle service level assuming normal, independent
  daily demand. Achieved cycle service level = share of replenishment cycles (delivery to
  next delivery) with no lost demand. Fill rate = sold / demand.
Overstock: days of cover = recorded on hand / (28-day forecast / 28) > OVERSTOCK_DAYS_OF_COVER.
  Zero forecast: stock > 0 is overstock, stock == 0 is not.
"""

import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root: config, core, sim, evaluation
import config as C
import core

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
feat = pd.read_parquet(C.PROCESSED_DIR / "features.parquet")
split = json.loads((C.PROCESSED_DIR / "split.json").read_text())
meta_path = C.MODELS_DIR / "meta.json"
meta = json.loads(meta_path.read_text())
df = feat[feat["enough_history"]].reset_index(drop=True)
d = df[df["y_stockout"].notna()].copy()
TRAIN_END = split["train"]["last_day"]
params = dict(C.LGB_BASE_PARAMS, objective="binary", metric="average_precision")

# ---------------------------------------------------------------- walk-forward
fold_rows = []
for gi, extra in enumerate(C.LGB_GRID):
    for k in range(C.N_WALK_FORWARD_FOLDS, 0, -1):
        ev_s = TRAIN_END - k * C.WF_FOLD_DAYS + 1
        fit = d[d["day"] <= ev_s - C.GAP_DAYS - 1]
        evl = d[(d["day"] >= ev_s) & (d["day"] < ev_s + C.WF_FOLD_DAYS)]
        # Early stopping on the end of the fitting rows, never on the evaluation block.
        fit_last = fit["day"].max()
        inner = fit[fit["day"] <= fit_last - C.ES_HOLDOUT_DAYS - C.GAP_DAYS]
        hold = fit[fit["day"] > fit_last - C.ES_HOLDOUT_DAYS]
        dtr = lgb.Dataset(inner[core.MODEL_FEATURES], inner["y_stockout"])
        dvl = lgb.Dataset(hold[core.MODEL_FEATURES], hold["y_stockout"], reference=dtr)
        b = lgb.train(dict(params, **extra), dtr, C.LGB_MAX_ROUNDS, valid_sets=[dvl],
                      callbacks=[lgb.early_stopping(C.LGB_EARLY_STOP, verbose=False)])
        p = b.predict(evl[core.MODEL_FEATURES], num_iteration=b.best_iteration)
        fold_rows.append({"grid": gi, **extra, "fold": k, "iters": b.best_iteration,
                          "model_pr_auc": average_precision_score(evl["y_stockout"], p),
                          "rule_pr_auc": average_precision_score(evl["y_stockout"], evl["rule_stockout"])})
fr = pd.DataFrame(fold_rows)
mean_ap = fr.groupby("grid")["model_pr_auc"].mean()
bg = int(mean_ap.idxmax())
best = fr[fr["grid"] == bg]
beats_all = bool((best["model_pr_auc"] > best["rule_pr_auc"]).all())
extra = C.LGB_GRID[bg]
n_iter = int(best["iters"].mean())
print("Walk-forward folds (best grid):")
print(best[["fold", "num_leaves", "min_data_in_leaf", "iters", "model_pr_auc", "rule_pr_auc"]].round(4).to_string(index=False))
print("Classifier beats the rule on every fold:", beats_all, "->", "LightGBM" if beats_all else "RULE USED")

# ---------------------------------------------------------------- final model + calibration
fit = d[d["split"] == "train"]
model = lgb.train(dict(params, **extra), lgb.Dataset(fit[core.MODEL_FEATURES], fit["y_stockout"]), n_iter)
model.save_model(str(C.MODELS_DIR / "stockout.txt"))
d["raw"] = model.predict(d[core.MODEL_FEATURES])
va = d["split"] == "val"
iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(d.loc[va, "raw"], d.loc[va, "y_stockout"])
joblib.dump(iso, C.MODELS_DIR / "stockout_calibrator.joblib")
d["prob"] = iso.predict(d["raw"])
cands = np.unique(d.loc[va, "prob"])
f1s = [f1_score(d.loc[va, "y_stockout"], d.loc[va, "prob"] >= t) for t in cands]
thr = float(cands[int(np.argmax(f1s))])
print(f"Alert threshold on calibrated probability (validation max F1): {thr:.3f}")

rows = []
for part in ["train", "val", "test"]:
    s = d[d["split"] == part]
    y = s["y_stockout"].astype(int)
    rows.append({"method": "lightgbm (calibrated)", "split": part, "positive_share": y.mean(),
                 "pr_auc": average_precision_score(y, s["prob"]), "precision": precision_score(y, s["prob"] >= thr, zero_division=0),
                 "recall": recall_score(y, s["prob"] >= thr), "f1": f1_score(y, s["prob"] >= thr),
                 "brier": brier_score_loss(y, s["prob"]), "brier_uncalibrated": brier_score_loss(y, s["raw"])})
    rows.append({"method": "rule: on hand + on order <= ROP", "split": part, "positive_share": y.mean(),
                 "pr_auc": average_precision_score(y, s["rule_stockout"]),
                 "precision": precision_score(y, s["rule_stockout"], zero_division=0),
                 "recall": recall_score(y, s["rule_stockout"]), "f1": f1_score(y, s["rule_stockout"]),
                 "brier": np.nan, "brier_uncalibrated": np.nan})
res = pd.DataFrame(rows)
res.to_csv(C.REPORTS_DIR / "stockout_metrics.csv", index=False)
print("\nStockout within lead time (SIMULATED data):")
print(res.round(4).to_string(index=False))
rule_prec_val = float(res[(res["split"] == "val") & (res["method"].str.startswith("rule"))]["precision"].iloc[0])
meta["stockout"] = {"use_model": beats_all, "threshold": thr, "params": extra, "rounds": n_iter,
                    "rule_precision": rule_prec_val}

# ---------------------------------------------------------------- service level achieved
lab = pd.read_parquet(C.PROCESSED_DIR / "labels_SIMULATED.parquet")
orders = pd.read_parquet(C.PROCESSED_DIR / "orders_SIMULATED.parquet")
pol = pd.read_csv(C.PROCESSED_DIR / "sku_policy.csv")
tiers = pd.read_csv(C.PROCESSED_DIR / "sample_skus.csv").rename(columns={"item_id": "sku"})[["sku", "tier"]]
cyc = []
for sku, o in orders.sort_values("arrival_day").groupby("sku"):
    l = lab[lab["sku"] == sku].set_index("day")["lost_demand"]
    arr = o["arrival_day"].drop_duplicates().to_numpy()
    for a, b in zip(arr[:-1], arr[1:]):
        cyc.append({"sku": sku, "start": a, "stockout": bool((l.loc[a:b - 1] > 0).any())})
cyc = pd.DataFrame(cyc).merge(pol[["sku", "cat_id"]], on="sku").merge(tiers, on="sku")
cyc["split"] = cyc["start"].map(lambda x: next((k for k, v in split.items() if v["first_day"] <= x <= v["last_day"]), "outside"))
lab = lab.merge(pol[["sku", "cat_id"]], on="sku").merge(tiers, on="sku")
print(f"\nCycle service level achieved (target 95%), all cycles: {1 - cyc['stockout'].mean():.3f} "
      f"({len(cyc):,} cycles); test cycles: {1 - cyc.loc[cyc['split'] == 'test', 'stockout'].mean():.3f}")
sl = pd.concat({"cycle_service_level": 1 - cyc.groupby("tier")["stockout"].mean(),
                "fill_rate": lab.groupby("tier").apply(lambda g: (g["demand"] - g["lost_demand"]).sum() / g["demand"].sum())}, axis=1)
sl2 = pd.concat({"cycle_service_level": 1 - cyc.groupby("cat_id")["stockout"].mean(),
                 "fill_rate": lab.groupby("cat_id").apply(lambda g: (g["demand"] - g["lost_demand"]).sum() / g["demand"].sum())}, axis=1)
print(pd.concat([sl, sl2]).round(3))
pd.concat([sl, sl2]).to_csv(C.REPORTS_DIR / "service_level.csv")

# ---------------------------------------------------------------- overstock
fc = pd.read_parquet(C.PROCESSED_DIR / "forecast_preds.parquet")
col = "fc_model_28" if meta["forecast"]["h28"]["use_model"] else "fc_base_28"
o = df.merge(fc[["sku", "day", col]], on=["sku", "day"])
daily = o[col] / 28
o["cover"] = np.where(daily > 0, o["recorded_stock"] / daily.where(daily > 0), np.where(o["recorded_stock"] > 0, np.inf, 0))
o["overstock"] = o["cover"] > C.OVERSTOCK_DAYS_OF_COVER
# Confirmed if stock really exceeded 60 days of the demand that actually followed (next 28 days' rate).
actual_daily = o["y_28"] / 28
o["confirmed"] = o["recorded_stock"] > C.OVERSTOCK_DAYS_OF_COVER * actual_daily
ov = o[o["y_28"].notna()].groupby("split").apply(lambda g: pd.Series({
    "overstock_share": g["overstock"].mean(), "zero_forecast_flags": (g["overstock"] & np.isinf(g["cover"])).sum(),
    "confirmed_by_actual_demand": g.loc[g["overstock"], "confirmed"].mean(),
    "true_overstock_found": g.loc[g["confirmed"], "overstock"].mean()}))
print("\nOverstock (days of cover > %d):" % C.OVERSTOCK_DAYS_OF_COVER)
print(ov.reindex(["train", "val", "test"]).round(3))
ov.to_csv(C.REPORTS_DIR / "overstock_metrics.csv")
meta_path.write_text(json.dumps(meta, indent=2))
