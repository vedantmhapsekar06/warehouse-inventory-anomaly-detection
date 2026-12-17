"""
Component 2: validate the M5 sample and explore the TRAINING period only.

Checks: types, duplicate SKU-days, missing dates, negative values, missing prices.
Every rejected or modified row is logged with its reason (reports/validation_log.csv).
Nothing is filled silently: price gaps after launch are carried forward from the last
known price and each such row is logged as "price carried forward".

Outputs:
  data/processed/m5_clean.parquet   validated rows (price gaps carried forward, logged)
  data/processed/sku_classes.csv    ABC (revenue) and XYZ (variability) classes, training data
  reports/figures/*.png             EDA charts
  reports/eda.md                    one line per chart on what it changes in features or model
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root: config, core, sim, evaluation
import config as C

FIG = C.REPORTS_DIR / "figures"
FIG.mkdir(parents=True, exist_ok=True)
df = pd.read_parquet(C.PROCESSED_DIR / "m5_store_long.parquet")
split = json.loads((C.PROCESSED_DIR / "split.json").read_text())
calendar = pd.read_csv(C.CALENDAR_FILE, parse_dates=["date"])
TRAIN_END = split["train"]["last_day"]
log = []


def reject(mask, why):
    bad = df[mask]
    for _, r in bad.iterrows():
        log.append({"item_id": r["item_id"], "day": r["day"], "action": "rejected", "reason": why})
    return df[~mask].copy()


# ---------------------------------------------------------------- checks
print("Column types:")
print(df.dtypes.to_string())
expected_int = ["day", "demand"]
for c in expected_int:
    if not pd.api.types.is_integer_dtype(df[c]):
        raise SystemExit(f"{c} should be integer, found {df[c].dtype}")
df = reject(df.duplicated(["item_id", "day"], keep="first"), "duplicate sku-day")
df = reject(df["demand"] < 0, "negative demand")
df = reject(df["sell_price"] <= 0, "non-positive price")

missing_dates = 0
for sku, g in df.groupby("item_id"):
    d = g["day"].sort_values().to_numpy()
    holes = np.setdiff1d(np.arange(d[0], d[-1] + 1), d)
    missing_dates += len(holes)
    for h in holes:
        log.append({"item_id": sku, "day": int(h), "action": "missing", "reason": "missing date inside SKU history"})
print(f"Missing dates inside SKU histories: {missing_dates}")

df = df.sort_values(["item_id", "day"]).reset_index(drop=True)
gap = df["sell_price"].isna()
for _, r in df[gap].iterrows():
    log.append({"item_id": r["item_id"], "day": r["day"], "action": "price carried forward",
                "reason": "no sell price this week after launch"})
df["price_carried_forward"] = gap.astype(int)
df["sell_price"] = df.groupby("item_id")["sell_price"].ffill()
print(f"Rows with price carried forward: {gap.sum():,}")
logdf = pd.DataFrame(log, columns=["item_id", "day", "action", "reason"])
logdf.to_csv(C.REPORTS_DIR / "validation_log.csv", index=False)
print("Validation log:", logdf.groupby(["action", "reason"]).size().to_dict() or "no issues")
df.to_parquet(C.PROCESSED_DIR / "m5_clean.parquet", index=False)

# ---------------------------------------------------------------- EDA (training only)
tr = df[df["day"] <= TRAIN_END].merge(
    calendar[["date", "event_name_1", "event_name_2"]], on="date", how="left")
tr["event"] = (tr["event_name_1"].notna() | tr["event_name_2"].notna()).astype(int)
skus = pd.read_csv(C.PROCESSED_DIR / "sample_skus.csv")[["item_id", "tier"]]
tr = tr.merge(skus, on="item_id")
notes = ["# EDA (training period only, M5 demand)", "",
         f"Training days 1-{TRAIN_END}. Each chart is followed by what it changes in the features or model.", ""]


def save(fig, name, line):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=110)
    plt.close(fig)
    notes.extend([f"![{name}](figures/{name}.png)", "", f"- **{name}**: {line}", ""])
    print(f"[{name}] {line}")


# 1. Demand distribution per SKU, by tier
per = tr.groupby(["item_id", "tier"])["demand"].agg(["mean", "std", lambda s: (s == 0).mean()]).reset_index()
per.columns = ["item_id", "tier", "mean", "std", "zero_share"]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for t in ["high", "medium", "low"]:
    ax[0].hist(tr.loc[tr["tier"] == t, "demand"].clip(upper=30), bins=31, alpha=0.5, label=t, density=True)
ax[0].set(title="Daily demand (clipped at 30)", xlabel="units", ylabel="share of days")
ax[0].legend()
ax[1].scatter(per["mean"], per["std"], c=per["tier"].map({"high": "C0", "medium": "C1", "low": "C2"}), s=15)
ax[1].set(title="Per-SKU mean vs std of daily demand", xlabel="mean", ylabel="std", xscale="log", yscale="log")
disp = (per["std"] ** 2 / per["mean"]).median()
save(fig, "01_demand_distribution",
     f"median variance/mean ratio across SKUs is {disp:.2f} (1 = Poisson); skewed, zero-heavy counts -> "
     f"Tweedie objective for the forecast and per-SKU scaling of Isolation Forest inputs.")

# 2. Trend
daily = tr.groupby("date")["demand"].sum()
fig, ax = plt.subplots(figsize=(11, 3.5))
ax.plot(daily.index, daily.values, lw=0.5, alpha=0.5)
ax.plot(daily.index, daily.rolling(28).mean(), lw=2)
ax.set(title="Total daily demand, 100 SKUs (28-day mean in bold)", ylabel="units")
first, last = daily.iloc[:365].mean(), daily.iloc[-365:].mean()
save(fig, "02_trend", f"mean daily total went from {first:.0f} (first year) to {last:.0f} (last training year), "
     f"{(last / first - 1):+.0%}; level shifts -> 7/28-day rolling means and lags carry the current level.")

# 3. Weekly seasonality
tr["weekday"] = tr["date"].dt.day_name().str[:3]
wk = tr.groupby(["cat_id", "weekday"])["demand"].mean().unstack()[["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]]
fig, ax = plt.subplots(figsize=(8, 3.5))
(wk.div(wk.mean(axis=1), axis=0)).T.plot(ax=ax, marker="o")
ax.set(title="Mean demand by weekday, relative to category mean", ylabel="index")
peak = (wk.div(wk.mean(axis=1), axis=0)).max().max()
save(fig, "03_weekly", f"weekday index peaks at {peak:.2f}x the category mean -> weekday feature, 7-day lag, "
     f"and a 56-day (8-week) window for the sales z-score so every weekday is equally represented.")

# 4. Yearly seasonality
tr["month"] = tr["date"].dt.month
mo = tr.groupby(["cat_id", "month"])["demand"].mean().unstack()
fig, ax = plt.subplots(figsize=(8, 3.5))
(mo.div(mo.mean(axis=1), axis=0)).T.plot(ax=ax, marker="o")
ax.set(title="Mean demand by month, relative to category mean", ylabel="index")
rng_m = (mo.div(mo.mean(axis=1), axis=0))
save(fig, "04_yearly", f"monthly index ranges {rng_m.min().min():.2f}-{rng_m.max().max():.2f} -> month feature; "
     f"no yearly lag (365 days) because it would cost a year of training rows.")

# 5. Event effects
ev = tr.groupby(["cat_id", "event"])["demand"].mean().unstack()
ev["effect"] = ev[1] / ev[0] - 1
fig, ax = plt.subplots(figsize=(6, 3.5))
ev["effect"].plot.bar(ax=ax)
ax.axhline(0, color="k", lw=0.8)
ax.set(title="Demand on event days vs other days", ylabel="relative change")
save(fig, "05_events", "event-day effect by category: " + ", ".join(f"{k} {v:+.0%}" for k, v in ev["effect"].items())
     + " -> event flag for today plus event counts over the next 7 and 28 days (calendar is known in advance).")

# 6. Zero-sale share
fig, ax = plt.subplots(figsize=(7, 3.5))
for t in ["high", "medium", "low"]:
    ax.hist(per.loc[per["tier"] == t, "zero_share"], bins=20, range=(0, 1), alpha=0.5, label=t)
ax.set(title="Share of zero-demand days per SKU", xlabel="share of days with 0 units")
ax.legend()
zs = per.groupby("tier")["zero_share"].median()
save(fig, "06_zero_share", "median zero-day share: " + ", ".join(f"{k} {v:.0%}" for k, v in zs.items())
     + " -> intermittent demand: MASE (not MAPE) for evaluation, mean-AD fallback in the z-score when MAD is 0, "
     + "and the normal-demand safety stock is checked against the service level actually achieved.")

# 7. Price changes
tr = tr.sort_values(["item_id", "day"])
tr["pchg"] = tr.groupby("item_id")["sell_price"].pct_change()
n_chg = (tr["pchg"].abs() > 1e-9).groupby(tr["item_id"]).sum()
drops = tr[tr["pchg"] < -1e-9]
def window_ratio(r):
    g = tr[(tr["item_id"] == r["item_id"])]
    before = g[(g["day"] < r["day"]) & (g["day"] >= r["day"] - 14)]["demand"].mean()
    after = g[(g["day"] >= r["day"]) & (g["day"] < r["day"] + 14)]["demand"].mean()
    return after / before if before > 0 else np.nan
ratios = drops.head(300).apply(window_ratio, axis=1) if len(drops) else pd.Series(dtype=float)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].hist(n_chg, bins=20)
ax[0].set(title="Price changes per SKU (training)", xlabel="number of changes")
ax[1].hist(ratios.dropna().clip(upper=4), bins=30)
ax[1].set(title="Demand 14 d after / before a price drop", xlabel="ratio")
save(fig, "07_price", f"median {n_chg.median():.0f} price changes per SKU; median demand ratio after a price drop "
     f"{ratios.median():.2f} ({ratios.notna().sum()} drops) -> price and day-on-day price change features.")

# 8. ABC / XYZ
stats = tr.groupby("item_id").agg(revenue=("demand", lambda s: (s * tr.loc[s.index, "sell_price"]).sum()),
                                  mean=("demand", "mean"), std=("demand", "std"))
stats = stats.sort_values("revenue", ascending=False)
cum = stats["revenue"].cumsum() / stats["revenue"].sum()
# A SKU is in A if the cumulative share BEFORE it is below 80%, so the SKU crossing 80% is A.
prev = cum.shift(1, fill_value=0)
stats["abc"] = np.where(prev < C.ABC_CUTOFFS["A"], "A", np.where(prev < C.ABC_CUTOFFS["B"], "B", "C"))
stats["cv"] = stats["std"] / stats["mean"]
stats["xyz"] = np.where(stats["cv"] <= C.XYZ_CUTOFFS["X"], "X", np.where(stats["cv"] <= C.XYZ_CUTOFFS["Y"], "Y", "Z"))
stats.reset_index().to_csv(C.PROCESSED_DIR / "sku_classes.csv", index=False)
ct = pd.crosstab(stats["abc"], stats["xyz"]).reindex(index=["A", "B", "C"], columns=["X", "Y", "Z"], fill_value=0)
fig, ax = plt.subplots(figsize=(4.5, 3.5))
ax.imshow(ct.values, cmap="Blues")
for i in range(3):
    for j in range(3):
        ax.text(j, i, ct.values[i, j], ha="center", va="center")
ax.set_xticks(range(3), ct.columns)
ax.set_yticks(range(3), ct.index)
ax.set(title="SKUs by ABC (revenue) and XYZ (CV)")
save(fig, "08_abc_xyz", f"A/B/C = {', '.join(str(int((stats['abc'] == k).sum())) for k in 'ABC')} SKUs; "
     f"Z (CV > 1) = {(stats['xyz'] == 'Z').sum()} SKUs -> ABC sets count frequency in the simulation; "
     f"XYZ is reported with forecast errors, since high-CV SKUs will have the largest.")

(C.REPORTS_DIR / "eda.md").write_text("\n".join(notes), encoding="utf-8")
print(f"\nClean rows: {len(df):,}; ABC x XYZ:\n{ct}")
