"""
Component 6: demand forecast. Two LightGBM models: total demand over the next 7 and
next 28 days. Baseline: total sales over the last 7 or 28 days.

Tuning uses 3 walk-forward folds inside the training period, each with a GAP_DAYS gap.
Early stopping uses the last ES_HOLDOUT_DAYS of each fold's fitting rows, so fold scores stay fair.
A model is kept only if it beats the baseline (WAPE) on every fold;
otherwise the baseline is used and this is reported. Validation is used to check
overfitting; test is scored once.

Metrics
  WAPE = sum|pred - actual| / sum(actual)
  MASE = mean over SKUs of MAE / (mean |y_t - y_(t-h)| on that SKU's training rows),
         i.e. scaled by the error of an h-step naive forecast in training
  bias = sum(pred - actual) / sum(actual)
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root: config, core, sim, evaluation
import config as C
import core

feat = pd.read_parquet(C.PROCESSED_DIR / "features.parquet")
split = json.loads((C.PROCESSED_DIR / "split.json").read_text())
df = feat[feat["enough_history"]].reset_index(drop=True)
TRAIN_END = split["train"]["last_day"]
folds = []
for k in range(C.N_WALK_FORWARD_FOLDS, 0, -1):
    ev_start = TRAIN_END - k * C.WF_FOLD_DAYS + 1
    folds.append((ev_start - C.GAP_DAYS - 1, ev_start, ev_start + C.WF_FOLD_DAYS - 1))  # fit_end, eval_start, eval_end


def wape(p, y):
    return np.abs(p - y).sum() / y.sum()


def bias(p, y):
    return (p - y).sum() / y.sum()


def mase(p, y, sku, scale):
    e = pd.DataFrame({"sku": sku, "ae": np.abs(p - y)}).groupby("sku")["ae"].mean()
    s = scale.reindex(e.index)
    ok = s > 0
    return (e[ok] / s[ok]).mean()


def params(extra, h):
    p = dict(C.LGB_BASE_PARAMS, **extra)
    p.update(objective=C.LGB_OBJECTIVE_REG, tweedie_variance_power=C.LGB_TWEEDIE_POWER, metric="l1")
    return p


pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
meta_path = C.MODELS_DIR / "meta.json"
meta = json.loads(meta_path.read_text())
meta["forecast"] = {}
all_rows, preds = [], df[["sku", "date", "day", "split"]].copy()
for h in C.FORECAST_HORIZONS:
    y = f"y_{h}"
    d = df[df[y].notna()]
    base_col = f"roll_mean_{h}"
    # Naive scale for MASE: training rows only.
    trn = d[d["split"] == "train"].sort_values(["sku", "day"])
    scale = (trn[y] - trn.groupby("sku")[y].shift(h)).abs().groupby(trn["sku"]).mean()

    # ---- walk-forward grid search
    grid_res = []
    for gi, extra in enumerate(C.LGB_GRID):
        fold_wape, fold_base, iters = [], [], []
        for fit_end, ev_s, ev_e in folds:
            fit = d[d["day"] <= fit_end]  # targets end by fit_end + h <= eval_start - 1 (h <= gap)
            evl = d[(d["day"] >= ev_s) & (d["day"] <= ev_e)]
            # Early stopping on the end of the fitting rows, never on the evaluation block.
            fit_last = fit["day"].max()
            inner = fit[fit["day"] <= fit_last - C.ES_HOLDOUT_DAYS - C.GAP_DAYS]
            hold = fit[fit["day"] > fit_last - C.ES_HOLDOUT_DAYS]
            dtr = lgb.Dataset(inner[core.MODEL_FEATURES], inner[y])
            dvl = lgb.Dataset(hold[core.MODEL_FEATURES], hold[y], reference=dtr)
            b = lgb.train(params(extra, h), dtr, C.LGB_MAX_ROUNDS, valid_sets=[dvl],
                          callbacks=[lgb.early_stopping(C.LGB_EARLY_STOP, verbose=False)])
            p = b.predict(evl[core.MODEL_FEATURES], num_iteration=b.best_iteration)
            fold_wape.append(wape(p, evl[y].to_numpy()))
            fold_base.append(wape(evl[base_col].to_numpy() * h, evl[y].to_numpy()))
            iters.append(b.best_iteration)
        grid_res.append({"grid": gi, **extra, "mean_wape": np.mean(fold_wape), "fold_wape": fold_wape,
                         "fold_baseline_wape": fold_base, "iters": iters})
    gr = pd.DataFrame(grid_res)
    best = gr.loc[gr["mean_wape"].idxmin()]
    beats_all = all(m < b for m, b in zip(best["fold_wape"], best["fold_baseline_wape"]))
    n_iter = int(np.mean(best["iters"]))
    print(f"\n=== {h}-day forecast ===")
    print(gr[["num_leaves", "min_data_in_leaf", "mean_wape", "iters"]].round(4).to_string(index=False))
    print("Best:", {k: int(best[k]) for k in ["num_leaves", "min_data_in_leaf"]}, f"rounds {n_iter}")
    print("Fold WAPE model   :", np.round(best["fold_wape"], 4))
    print("Fold WAPE baseline:", np.round(best["fold_baseline_wape"], 4))
    print("Model beats baseline on every fold:", beats_all, "->", "LightGBM" if beats_all else "BASELINE USED")

    # ---- final model on all training rows
    fit = d[d["split"] == "train"]
    extra = {"num_leaves": int(best["num_leaves"]), "min_data_in_leaf": int(best["min_data_in_leaf"])}
    model = lgb.train(params(extra, h), lgb.Dataset(fit[core.MODEL_FEATURES], fit[y]), n_iter)
    model.save_model(str(C.MODELS_DIR / f"forecast_h{h}.txt"))
    df[f"fc_model_{h}"] = model.predict(df[core.MODEL_FEATURES])
    df[f"fc_base_{h}"] = df[base_col] * h
    preds[f"fc_model_{h}"], preds[f"fc_base_{h}"] = df[f"fc_model_{h}"], df[f"fc_base_{h}"]

    for part in ["train", "val", "test"]:
        s = d[d["split"] == part].index
        yy = df.loc[s, y].to_numpy()
        for name, col in [("lightgbm", f"fc_model_{h}"), ("baseline", f"fc_base_{h}")]:
            p = df.loc[s, col].to_numpy()
            all_rows.append({"horizon": h, "model": name, "split": part, "rows": len(s), "wape": wape(p, yy),
                             "mase": mase(p, yy, df.loc[s, "sku"].to_numpy(), scale), "bias": bias(p, yy)})
    res = pd.DataFrame([r for r in all_rows if r["horizon"] == h])
    w = res.pivot(index="model", columns="split", values="wape")[["train", "val", "test"]]
    print(res.round(4).to_string(index=False))

    # ---- overfitting check: validation WAPE more than OVERFIT_GAP worse than training?
    # Training error is in-sample, so some gap is expected. The walk-forward folds are
    # out-of-sample, so they separate overfitting from a change in demand: if the model's
    # error rises from the folds to validation about as much as the baseline's (which
    # cannot overfit), demand changed.
    gap_m = w.loc["lightgbm", "val"] / w.loc["lightgbm", "train"] - 1
    oos_m = w.loc["lightgbm", "val"] / np.mean(best["fold_wape"]) - 1
    oos_b = w.loc["baseline", "val"] / np.mean(best["fold_baseline_wape"]) - 1
    print(f"Validation WAPE vs training: model {gap_m:+.1%}. Validation vs walk-forward folds: "
          f"model {oos_m:+.1%}, baseline {oos_b:+.1%}")
    if gap_m > C.OVERFIT_GAP:
        if oos_m <= oos_b + 0.05:
            verdict = (f"demand change, not overfitting: out-of-sample error rises {oos_m:+.1%} for the model and "
                       f"{oos_b:+.1%} for the baseline; the rest of the {gap_m:+.1%} gap is in-sample fit")
        else:
            verdict = (f"overfitting: out-of-sample error rises {oos_m:+.1%} for the model but only "
                       f"{oos_b:+.1%} for the baseline")
        print(f"-> above the {C.OVERFIT_GAP:.0%} limit, investigated: {verdict}")
    else:
        verdict = "within limit"
        print(f"-> within the {C.OVERFIT_GAP:.0%} limit")

    meta["forecast"][f"h{h}"] = {"use_model": bool(beats_all), "params": extra, "rounds": n_iter,
                                 "fold_wape": list(map(float, best["fold_wape"])),
                                 "fold_baseline_wape": list(map(float, best["fold_baseline_wape"])),
                                 "overfit_check": verdict}
    imp = pd.Series(model.feature_importance("gain"), index=core.MODEL_FEATURES).sort_values(ascending=False)
    print("Top features by gain:", ", ".join(imp.head(8).index))

out = pd.DataFrame(all_rows)
out.to_csv(C.REPORTS_DIR / "forecast_metrics.csv", index=False)
# By XYZ class on test (EDA said high-CV SKUs should have the largest errors).
cls = pd.read_csv(C.PROCESSED_DIR / "sku_classes.csv").rename(columns={"item_id": "sku"})[["sku", "xyz"]]
t = df[df["split"] == "test"].merge(cls, on="sku")
for h in C.FORECAST_HORIZONS:
    col = f"fc_model_{h}" if meta["forecast"][f"h{h}"]["use_model"] else f"fc_base_{h}"
    tt = t[t[f"y_{h}"].notna()]
    print(f"Test WAPE by XYZ, {h}-day ({col}):",
          {k: round(wape(g[col].to_numpy(), g[f'y_{h}'].to_numpy()), 3) for k, g in tt.groupby("xyz")})
preds.to_parquet(C.PROCESSED_DIR / "forecast_preds.parquet", index=False)
meta_path.write_text(json.dumps(meta, indent=2))
