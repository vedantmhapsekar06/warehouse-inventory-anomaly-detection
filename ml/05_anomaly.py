"""
Component 5: anomaly detection on the SIMULATED inventory.

Methods
  rules        stock equation broken, opening != previous close, negative recorded stock,
               physical count vs recorded beyond max(COUNT_TOL_UNITS, COUNT_TOL_SHARE * recorded)
  statistical  modified z-score (past-only median/MAD) on sales, count mismatch and
               unexplained change between counts; flag if |z| > 3.5
  ML           Isolation Forest fitted on training rows (unsupervised); threshold chosen on validation
  combined     LightGBM on every rule, z-score, the Isolation Forest score and the scaled record
               checks (core.ANOMALY_FEATURES), trained on TRAINING labels (signal days of injected
               anomalies), early-stopped on the end of the training period, calibrated with
               isotonic regression on validation, threshold chosen on validation. A rule hit
               always alerts.
  combined_v1  the earlier version (logistic regression on 3 summary scores, fitted on
               validation), kept as a reference row

Because the combined detector learns from labelled simulated anomalies, its scores show how
well the signals separate these anomaly types; a real deployment would need labelled
incidents to train it. Scoring is strict (see evaluation.py).
"""

import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root: config, core, sim, evaluation
import config as C
import core
import evaluation as E

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
feat = pd.read_parquet(C.PROCESSED_DIR / "features.parquet")
split = json.loads((C.PROCESSED_DIR / "split.json").read_text())
df = feat[feat["enough_history"]].reset_index(drop=True)
df = pd.concat([df, core.rule_flags(df)], axis=1)
df["stat_score"] = core.stat_score(df)
df["stat_flag"] = (df["stat_score"] > C.MODZ_THRESHOLD).astype(int)

events, signal = E.anomaly_events(df)
df["signal_day"] = signal
print(f"Labelled anomalies with enough history: {len(events)} ({events['type'].value_counts().to_dict()}); "
      f"signal days: {signal.mean():.2%} of SKU-days")
tr, va = (df["split"] == "train").to_numpy(), (df["split"] == "val").to_numpy()

# ---------------------------------------------------------------- Isolation Forest (unsupervised, train)
iforest = IsolationForest(n_estimators=C.IFOREST_N_ESTIMATORS, contamination="auto", random_state=C.SEED, n_jobs=-1)
iforest.fit(df.loc[tr, core.IFOREST_FEATURES].to_numpy(float))
df["iforest_score"] = -iforest.score_samples(df[core.IFOREST_FEATURES].to_numpy(float))
if_thr, if_f1 = E.best_threshold(df, events, signal, df["iforest_score"], "val")
df["iforest_flag"] = (df["iforest_score"] >= if_thr).astype(int)
print(f"Isolation Forest threshold (validation): {if_thr:.4f} (val F1 {if_f1:.3f})")

# ---------------------------------------------------------------- combined: supervised LightGBM
TRAIN_END = split["train"]["last_day"]
es_start = TRAIN_END - C.ES_HOLDOUT_DAYS + 1
fit = df[tr & (df["day"] < es_start - C.GAP_DAYS).to_numpy()]
es = df[tr & (df["day"] >= es_start).to_numpy()]
params = dict(C.LGB_BASE_PARAMS, objective="binary", metric="average_precision")
dfit = lgb.Dataset(fit[core.ANOMALY_FEATURES].astype(float), fit["signal_day"])
des = lgb.Dataset(es[core.ANOMALY_FEATURES].astype(float), es["signal_day"], reference=dfit)
b = lgb.train(params, dfit, C.LGB_MAX_ROUNDS, valid_sets=[des],
              callbacks=[lgb.early_stopping(C.LGB_EARLY_STOP, verbose=False)])
n_iter = max(b.best_iteration, 1)
full = df[tr]
comb = lgb.train(params, lgb.Dataset(full[core.ANOMALY_FEATURES].astype(float), full["signal_day"]), n_iter)
raw = comb.predict(df[core.ANOMALY_FEATURES].astype(float))
iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw[va], signal[va])
df["anomaly_prob"] = iso.predict(raw)
df["combined_score"] = np.maximum(df["anomaly_prob"], (df["n_rules"] > 0) * 1.0)
c_thr, c_f1 = E.best_threshold(df, events, signal, df["combined_score"], "val")
df["combined_flag"] = (df["combined_score"] >= c_thr).astype(int)
print(f"Combined detector: {n_iter} rounds; threshold (validation) {c_thr:.4f} (val F1 {c_f1:.3f})")
imp = pd.Series(comb.feature_importance("gain"), index=core.ANOMALY_FEATURES).sort_values(ascending=False)
print("Top inputs by gain:", ", ".join(imp.head(6).index))

# ---------------------------------------------------------------- v1 reference (logistic on 3 summaries, fit on val)
Xv1 = core.anomaly_matrix(df, df, df["iforest_score"].to_numpy())
v1 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xv1[va], signal[va])
v1_score = np.maximum(v1.predict_proba(Xv1)[:, 1], (df["n_rules"] > 0) * 1.0)
v1_thr, _ = E.best_threshold(df, events, signal, v1_score, "val")

rows = []
for part in ["val", "test"]:
    for name, flag, sc in [("rules", df["n_rules"] > 0, df["n_rules"]),
                           ("statistical", df["stat_flag"], df["stat_score"]),
                           ("isolation_forest", df["iforest_flag"], df["iforest_score"]),
                           ("combined_v1_logistic", v1_score >= v1_thr, v1_score),
                           ("combined", df["combined_flag"], df["combined_score"])]:
        rows.append({"method": name, "split": part, **E.score(df, events, signal, flag, sc, part)})
res = pd.DataFrame(rows)
res.to_csv(C.REPORTS_DIR / "anomaly_metrics.csv", index=False)
for part in ["val", "test"]:
    m = (df["split"] == part).to_numpy()
    print(f"Brier score of the calibrated probability on {part}: {brier_score_loss(signal[m], df['anomaly_prob'][m]):.4f} "
          f"(positive share {signal[m].mean():.3%})")
print("\nAnomaly detection, strict scoring (SIMULATED data):")
print(res.round(3).to_string(index=False))

joblib.dump(iforest, C.MODELS_DIR / "iforest.joblib")
comb.save_model(str(C.MODELS_DIR / "anomaly_combiner.txt"))
joblib.dump(iso, C.MODELS_DIR / "anomaly_calibrator.joblib")
old = C.MODELS_DIR / "anomaly_combiner.joblib"
if old.exists():
    old.unlink()  # v1 model file, replaced by anomaly_combiner.txt
meta_path = C.MODELS_DIR / "meta.json"
meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
meta["anomaly"] = {"iforest_threshold": if_thr, "combined_threshold": c_thr, "combiner_rounds": n_iter}
meta_path.write_text(json.dumps(meta, indent=2))
