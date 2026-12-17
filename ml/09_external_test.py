"""
Component 9: external test on an independent SYNTHETIC dataset.

The saved models are scored, with no retraining or re-tuning, on demand they have never seen:
60 new SKUs over 400 days, generated here (not M5) with their own levels, weekly and yearly
patterns, trends, promotions, event effects and intermittency. The inventory on top uses the
same rules as component 3 (sim.simulate_sku), with a different random seed. Thresholds and
calibration stay exactly as chosen on M5 validation.

The first POLICY_DAYS days set each SKU's ABC class (count frequency); the reorder policy
uses only past sales, as in component 3. Every day with 29+ days of history is scored, through the same code path as the
dashboard (validate -> build_features -> predict -> build_alerts).

Outputs: data/external/*  (the synthetic upload file and its labels)
         reports/external_test.csv, reports/external_test.md
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root: config, core, sim, evaluation
import config as C
import core
import evaluation as E
from sim import LABEL_COLS, simulate_sku

SEED = C.SEED + 2026          # different from every seed used in training
N_SKUS, N_DAYS, POLICY_DAYS = 60, 400, 120
START = "2015-04-01"          # inside the shipped event calendar
OUT = C.WORK_DIR / "data" / "external"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(SEED)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)

# ---------------------------------------------------------------- 1. synthetic demand (not M5)
dates = pd.date_range(START, periods=N_DAYS)
events = core.load_events().reindex(dates).fillna(0).to_numpy()
t = np.arange(N_DAYS)
rows = []
for k in range(N_SKUS):
    cat = rng.choice(["FOODS", "HOUSEHOLD", "HOBBIES"], p=[0.45, 0.30, 0.25])
    sku = f"SYN_{cat[:3]}_{k:03d}"
    base = float(np.clip(rng.lognormal(-0.3, 1.1), 0.05, 25))
    weekly = 1 + rng.uniform(0, 0.4) * np.isin(dates.weekday, [4, 5, 6])
    yearly = 1 + rng.uniform(0, 0.2) * np.sin(2 * np.pi * (t + rng.integers(365)) / 365)
    trend = 1 + rng.uniform(-0.3, 0.3) * t / N_DAYS
    ev = 1 + rng.uniform(-0.15, 0.10) * events
    p0 = round(rng.uniform(1, 25), 2)
    price = np.full(N_DAYS, p0)
    for _ in range(rng.integers(0, 4)):  # promotions: 15-30% off for 1-2 weeks
        s = rng.integers(0, N_DAYS - 14)
        price[s:s + 7 * rng.integers(1, 3)] = round(p0 * (1 - rng.uniform(0.15, 0.30)), 2)
    lift = (price / p0) ** -2.0
    lam = base * weekly * yearly * trend * ev * lift
    disp = rng.uniform(0.5, 5)  # lower = more intermittent
    demand = rng.negative_binomial(disp, disp / (disp + lam))
    rows.append(pd.DataFrame({"sku": sku, "cat_id": cat, "day": t + 1, "date": dates,
                              "demand": demand, "price": price}))
syn = pd.concat(rows, ignore_index=True)

# ABC by revenue over the policy window, same cut-offs as component 2.
rev = syn[syn["day"] <= POLICY_DAYS].assign(r=lambda d: d["demand"] * d["price"]).groupby("sku")["r"].sum()
rev = rev.sort_values(ascending=False)
prev = (rev.cumsum() / rev.sum()).shift(1, fill_value=0)
abc = pd.Series(np.where(prev < C.ABC_CUTOFFS["A"], "A", np.where(prev < C.ABC_CUTOFFS["B"], "B", "C")), index=rev.index)

# ---------------------------------------------------------------- 2. simulated inventory (same rules as component 3)
inv_rows, lab_rows = [], []
for sku, g in syn.groupby("sku", sort=True):
    days = g["day"].to_numpy()
    i_rows, l_rows, _, _ = simulate_sku(rng, sku, g["cat_id"].iloc[0], abc[sku], days, g["date"].to_numpy(),
                                        g["demand"].to_numpy(), g["price"].to_numpy(), np.zeros(len(g), int))
    inv_rows += i_rows
    lab_rows += l_rows
inv = pd.DataFrame(inv_rows, columns=core.UPLOAD_COLS)
lab = pd.DataFrame(lab_rows, columns=LABEL_COLS)
upload = inv.assign(date=inv["date"].dt.strftime("%Y-%m-%d"))
upload.to_csv(OUT / "external_upload_SYNTHETIC.csv", index=False)
lab.to_parquet(OUT / "external_labels_SYNTHETIC.parquet", index=False)

# ---------------------------------------------------------------- 3. score with the saved models (dashboard path)
clean, rejected = core.validate_upload(upload)
assert len(rejected) == 0
models = core.load_models()
df = core.predict(core.build_features(clean, core.load_events()), models)
df = df.merge(lab, on=["sku", "date"], how="left", validate="one_to_one")
g = df.groupby("sku", sort=False)
cs = g["demand"].cumsum()
for h in C.FORECAST_HORIZONS:
    df[f"y_{h}"] = cs.groupby(df["sku"]).shift(-h) - cs
cl = (df["lost_demand"] > 0).astype(int).groupby(df["sku"]).cumsum()
fut = pd.Series(np.nan, index=df.index)
for L, idx in df.groupby("lead_time_days").groups.items():
    fut[idx] = cl.groupby(df["sku"]).shift(-int(L))[idx]
df["y_stockout"] = ((fut - cl) > 0).astype(float).where(fut.notna())
alerts = core.build_alerts(df)
ev_df = df[df["enough_history"]].reset_index(drop=True)
res = []

# ---------------------------------------------------------------- 4a. anomalies (strict scoring, as in component 5)
events, signal = E.anomaly_events(ev_df)
combined_score = np.maximum(ev_df["anomaly_prob"], (ev_df["n_rules"] > 0) * 1.0).to_numpy()
for name, flag, sc in [("rules", ev_df["n_rules"] > 0, ev_df["n_rules"]),
                       ("statistical", ev_df["stat_flag"], ev_df["stat_score"]),
                       ("isolation_forest", ev_df["iforest_flag"], ev_df["iforest_score"]),
                       ("combined", ev_df["anomaly_flag"], combined_score)]:
    res.append({"task": "anomaly", "method": name, **E.score(ev_df, events, signal, flag, sc)})
evs = events

# ---------------------------------------------------------------- 4b. stockout
s = ev_df[ev_df["y_stockout"].notna()]
y = s["y_stockout"].astype(int)
for name, flag, score in [("lightgbm (calibrated)", s["stockout_flag"], s["stockout_prob"]),
                          ("rule: on hand + on order <= ROP", s["rule_stockout"], s["rule_stockout"])]:
    res.append({"task": "stockout", "method": name, "precision": precision_score(y, flag), "recall": recall_score(y, flag),
                "f1": f1_score(y, flag), "pr_auc": average_precision_score(y, score),
                "brier": brier_score_loss(y, score) if name.startswith("light") else np.nan, "positive_share": y.mean()})

# ---------------------------------------------------------------- 4c. forecast and overstock
for h in C.FORECAST_HORIZONS:
    f = ev_df[ev_df[f"y_{h}"].notna()]
    yy = f[f"y_{h}"].to_numpy()
    used = "LightGBM" if models["meta"]["forecast"][f"h{h}"]["use_model"] else "baseline"
    pairs = [(f"{used} (in use)", f"fc_{h}")] + ([("baseline", f"fc_{h}_baseline")] if used != "baseline" else [])
    for name, col in pairs:
        p = f[col].to_numpy()
        w = np.abs(p - yy).sum() / yy.sum()
        res.append({"task": f"forecast_{h}d", "method": name, "wape": w, "accuracy_1_minus_wape": 1 - w,
                    "bias": (p - yy).sum() / yy.sum()})
o = ev_df[ev_df["y_28"].notna()]
conf = o["recorded_stock"] > C.OVERSTOCK_DAYS_OF_COVER * o["y_28"] / 28
res.append({"task": "overstock", "method": f"days of cover > {C.OVERSTOCK_DAYS_OF_COVER}",
            "precision": conf[o["overstock_flag"] == 1].mean(), "recall": (o["overstock_flag"] == 1)[conf].mean(),
            "positive_share": conf.mean()})

out = pd.DataFrame(res)
out.to_csv(C.REPORTS_DIR / "external_test.csv", index=False)
fill = 1 - lab["lost_demand"].sum() / lab["demand"].sum()
print(f"EXTERNAL SYNTHETIC TEST: {N_SKUS} new SKUs x {N_DAYS} days = {len(inv):,} SKU-days "
      f"({len(ev_df):,} scored), {len(evs)} injected anomalies, fill rate {fill:.3f}")
print(f"Mean daily demand per SKU: median {syn.groupby('sku')['demand'].mean().median():.2f}; "
      f"zero-demand days {(syn['demand'] == 0).mean():.1%}")
for task, gt in out.groupby("task", sort=False):
    print(f"\n--- {task}")
    print(gt.dropna(axis=1, how="all").drop(columns="task").round(3).to_string(index=False))
print("\nAlerts by type and band:")
print(pd.crosstab(alerts["alert_type"], alerts["band"], margins=True))
(C.REPORTS_DIR / "external_test.md").write_text(
    "# External synthetic test (SIMULATED)\n\n"
    f"Saved models, no retraining. {N_SKUS} synthetic SKUs x {N_DAYS} days, seed {SEED}, "
    f"{len(evs)} injected anomalies.\n\n```\n" + out.round(3).to_string(index=False) + "\n```\n", encoding="utf-8")
