"""
Functions shared by the pipeline scripts (04-08) and the dashboard API, so that a CSV
uploaded to the dashboard goes through exactly the same validation, features, detection
and scoring as the data the models were evaluated on.

Every input here is in the upload schema (UPLOAD_COLS). Nothing here reads labels,
true demand or lost demand: those exist only in the pipeline scripts.
"""

import json
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

import config as C

UPLOAD_COLS = ["date", "sku", "opening_stock", "received", "sold", "returns", "damaged",
               "recorded_stock", "physical_count", "on_order", "lead_time_days", "unit_price"]
WHOLE_COLS = ["opening_stock", "received", "sold", "returns", "damaged", "recorded_stock",
              "on_order", "lead_time_days"]
NON_NEGATIVE = ["received", "sold", "returns", "damaged", "on_order", "physical_count"]

# Features for the forecast and stockout models (all known at the end of day t).
# lag_k is sales k days before today; "sold" is today's sales.
MODEL_FEATURES = [
    "sold", "lag_1", "lag_7", "lag_14", "lag_28",
    "roll_mean_7", "roll_std_7", "roll_mean_28", "roll_std_28",
    "weekday", "month", "event", "events_next_7", "events_next_28",
    "price", "price_change",
    "recorded_stock", "on_order", "lead_time_days", "position", "days_of_cover",
    "stock_change", "sales_ratio",
    "count_mismatch", "unexplained_change", "days_since_count",
    # Stock against expected demand over the lead time. Trees cannot easily form ratios or
    # differences of two columns, so they are given directly.
    "lead_demand_gap", "position_cover", "rop_gap",
]
# Inputs to the Isolation Forest: scaled by typical daily sales so SKUs are comparable.
IFOREST_FEATURES = ["if_sales_ratio", "if_stock_change", "if_eq_residual", "if_open_residual",
                    "if_mismatch", "if_unexplained", "has_count"]
# Inputs to the combined anomaly detector (supervised LightGBM): every rule, every z-score,
# the Isolation Forest score and the scaled record checks. No labels, no true values.
ANOMALY_FEATURES = (["rule_equation", "rule_opening", "rule_negative", "rule_count", "n_rules",
                     "z_sold", "z_mismatch", "z_unexplained", "iforest_score", "days_since_count", "lead_time_days"]
                    + IFOREST_FEATURES)


# ======================================================================== validation
def validate_upload(df):
    """Return (clean rows, rejected rows with a 'reason' column). Nothing is filled.
    A blank physical_count is valid. Negative recorded or opening stock is NOT rejected:
    it is real information and raises an anomaly alert later."""
    missing = [c for c in UPLOAD_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    raw = df[UPLOAD_COLS].copy().reset_index(drop=True)
    reasons = pd.Series([""] * len(raw), index=raw.index, dtype=object)

    def add(mask, why):
        reasons.loc[mask] = reasons.loc[mask] + why + "; "

    out = pd.DataFrame(index=raw.index)
    out["date"] = pd.to_datetime(raw["date"].astype(str).str.strip(), format="%Y-%m-%d", errors="coerce")
    add(out["date"].isna(), "date missing or not YYYY-MM-DD")
    out["sku"] = raw["sku"].astype(str).str.strip()
    add(raw["sku"].isna() | (out["sku"] == "") | (out["sku"] == "nan"), "sku missing")

    for c in WHOLE_COLS + ["physical_count", "unit_price"]:
        txt = raw[c].astype(str).str.strip()
        blank = raw[c].isna() | (txt == "") | (txt.str.lower() == "nan")
        v = pd.to_numeric(raw[c], errors="coerce")
        if c == "physical_count":
            add(~blank & v.isna(), "physical_count is not a number")
        else:
            add(blank, f"{c} missing")
            add(~blank & v.isna(), f"{c} is not a number")
        if c != "unit_price":
            add(v.notna() & (v != v.round()), f"{c} is not a whole number")
        out[c] = v
    for c in NON_NEGATIVE:
        add(out[c] < 0, f"{c} is negative")
    add(out["lead_time_days"] < 1, "lead_time_days below 1")
    add(out["unit_price"] <= 0, "unit_price not above 0")
    dup = out.duplicated(["sku", "date"], keep=False) & out["date"].notna()
    add(dup, "duplicate sku and date")

    bad = reasons != ""
    rejected = raw[bad].copy()
    rejected.insert(0, "row", rejected.index + 2)  # +2: header line and 1-based rows
    rejected["reason"] = reasons[bad].str.rstrip("; ")
    clean = out[~bad].sort_values(["sku", "date"]).reset_index(drop=True)
    return clean, rejected.reset_index(drop=True)


def sku_history_status(clean):
    """Per SKU: length of the consecutive run that ends on its last date, gaps found, and
    whether there is enough history (MIN_HISTORY_DAYS consecutive days)."""
    rows = []
    for sku, g in clean.groupby("sku", sort=True):
        d = g["date"].sort_values().reset_index(drop=True)
        gaps = d.diff().dt.days.fillna(1)
        breaks = gaps[gaps != 1]
        last_run_start = breaks.index.max() if len(breaks) else 0
        run_len = len(d) - last_run_start
        rows.append({"sku": sku, "first_date": d.iloc[0].date().isoformat(),
                     "last_date": d.iloc[-1].date().isoformat(), "days": len(d),
                     "missing_date_gaps": int(len(breaks)), "last_run_days": int(run_len),
                     "status": "ok" if run_len >= C.MIN_HISTORY_DAYS else "insufficient data"})
    return pd.DataFrame(rows)


# ======================================================================== features
def _trailing_stats(x, window, min_periods):
    """Median, MAD and mean absolute deviation of x over the previous `window` values
    (today excluded). Returns NaN where fewer than min_periods values exist."""
    n = len(x)
    pad = np.concatenate([np.full(window, np.nan), x.astype(float)])
    win = sliding_window_view(pad, window)[:n]
    cnt = (~np.isnan(win)).sum(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(win, axis=1)
        dev = np.abs(win - med[:, None])
        mad = np.nanmedian(dev, axis=1)
        meanad = np.nanmean(dev, axis=1)
    few = cnt < min_periods
    med[few] = mad[few] = meanad[few] = np.nan
    return med, mad, meanad


def modified_z(x, med, mad, meanad):
    """Iglewicz and Hoaglin modified z-score with the mean-AD fallback; 0 when both are 0."""
    x = np.asarray(x, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(mad > 0, C.MODZ_CONST * (x - med) / mad,
                     np.where(meanad > 0, (x - med) / (C.MODZ_MEANAD_CONST * meanad), 0.0))
    z[np.isnan(x) | np.isnan(med)] = np.nan
    return z


def load_events():
    ev = pd.read_csv(C.EVENTS_FILE, parse_dates=["date"])
    return ev.set_index("date")["event"].astype(float)


def build_features(clean, events):
    """Features at the end of each day, using only data up to and including that day
    (plus the event calendar, which is known in advance). Runs are consecutive days of
    one SKU: a missing date starts a new run, so lags never jump over a gap."""
    df = clean.sort_values(["sku", "date"]).reset_index(drop=True)
    gap = df.groupby("sku", sort=False)["date"].diff().dt.days
    df["run"] = gap.ne(1).astype(int).groupby(df["sku"]).cumsum()
    g = df.groupby(["sku", "run"], sort=False)
    df["history_days"] = g.cumcount() + 1
    df["enough_history"] = df["history_days"] >= C.MIN_HISTORY_DAYS

    s = g["sold"]
    for k in (1, 7, 14, 28):
        df[f"lag_{k}"] = s.shift(k)
    for w in (7, 28):
        df[f"roll_mean_{w}"] = s.transform(lambda x: x.rolling(w, min_periods=w).mean())
        df[f"roll_std_{w}"] = s.transform(lambda x: x.rolling(w, min_periods=w).std())

    df["weekday"] = df["date"].dt.weekday
    df["month"] = df["date"].dt.month
    # Event flag from the shipped calendar; NaN for dates the calendar does not cover.
    full = events.reindex(pd.date_range(events.index.min(), events.index.max()))
    nxt7 = full[::-1].rolling(7, min_periods=7).sum()[::-1].shift(-1)
    nxt28 = full[::-1].rolling(28, min_periods=28).sum()[::-1].shift(-1)
    df["event"] = df["date"].map(full)
    df["events_next_7"] = df["date"].map(nxt7)
    df["events_next_28"] = df["date"].map(nxt28)

    df["price"] = df["unit_price"]
    df["price_change"] = df["unit_price"] / g["unit_price"].shift(1) - 1
    df["position"] = df["recorded_stock"] + df["on_order"]
    rm = df["roll_mean_28"].where(df["roll_mean_28"] > 0)
    df["days_of_cover"] = df["recorded_stock"] / rm
    df["stock_change"] = df["recorded_stock"] - g["recorded_stock"].shift(1)
    df["sales_ratio"] = df["sold"] / rm

    # Record checks.
    df["eq_expected"] = df["opening_stock"] + df["received"] - df["sold"] + df["returns"] - df["damaged"]
    df["eq_residual"] = df["recorded_stock"] - df["eq_expected"]
    prev_close = g["physical_count"].shift(1).fillna(g["recorded_stock"].shift(1))
    df["open_residual"] = df["opening_stock"] - prev_close  # NaN on the first day of a run
    df["count_mismatch"] = df["physical_count"] - df["recorded_stock"]

    # Unexplained change between two counts: change in counted stock minus the change the
    # recorded flows (received - sold + returns - damaged) say should have happened.
    df["flow"] = df["received"] - df["sold"] + df["returns"] - df["damaged"]
    df["cum_flow"] = g["flow"].cumsum()
    counted = df["physical_count"].notna()
    cd = df[counted]
    gc = cd.groupby(["sku", "run"], sort=False)
    df.loc[counted, "unexplained_change"] = ((cd["physical_count"] - gc["physical_count"].shift(1))
                                             - (cd["cum_flow"] - gc["cum_flow"].shift(1)))
    df["has_count"] = counted.astype(int)
    last_count_day = df["date"].where(counted).groupby([df["sku"], df["run"]]).ffill()
    df["days_since_count"] = (df["date"] - last_count_day).dt.days

    # Reorder point estimated from the last 28 days of sales (what the warehouse can see).
    df["rop_est"] = (df["roll_mean_28"] * df["lead_time_days"]
                     + C.SERVICE_Z * df["roll_std_28"] * np.sqrt(df["lead_time_days"]))
    df["rule_stockout"] = (df["position"] <= df["rop_est"]).astype(int)
    df["lead_demand_gap"] = df["roll_mean_28"] * df["lead_time_days"] - df["position"]
    df["position_cover"] = df["position"] / rm
    df["rop_gap"] = df["position"] - df["rop_est"]

    # Isolation Forest inputs.
    scale = df["roll_mean_28"].clip(lower=1).fillna(1)
    df["if_sales_ratio"] = (df["sold"] / scale).fillna(0)
    df["if_stock_change"] = (df["stock_change"] / scale).fillna(0)
    df["if_eq_residual"] = (df["eq_residual"] / scale).fillna(0)
    df["if_open_residual"] = (df["open_residual"] / scale).fillna(0)
    df["if_mismatch"] = (df["count_mismatch"] / scale).fillna(0)
    df["if_unexplained"] = (df["unexplained_change"] / scale).fillna(0)

    # Trailing median/MAD statistics for the modified z-scores.
    for col in ["z_sold", "z_mismatch", "z_unexplained"]:
        df[col] = np.nan
    for _, idx in g.groups.items():
        idx = np.asarray(idx)
        x = df.loc[idx, "sold"].to_numpy(float)
        med, mad, mead = _trailing_stats(x, C.MODZ_WINDOW_DAYS, C.MODZ_MIN_PERIODS)
        df.loc[idx, "z_sold"] = modified_z(x, med, mad, mead)
        cidx = idx[df.loc[idx, "has_count"].to_numpy() == 1]
        for src, dst in [("count_mismatch", "z_mismatch"), ("unexplained_change", "z_unexplained")]:
            v = df.loc[cidx, src].to_numpy(float)
            if len(v) == 0:
                continue
            med, mad, mead = _trailing_stats(v, len(v), C.MODZ_MIN_COUNTS)
            df.loc[cidx, dst] = modified_z(v, med, mad, mead)
    return df


# ======================================================================== anomaly detection
def rule_flags(df):
    tol = np.maximum(C.COUNT_TOL_UNITS, C.COUNT_TOL_SHARE * df["recorded_stock"].abs())
    out = pd.DataFrame(index=df.index)
    out["rule_equation"] = (df["eq_residual"] != 0).astype(int)
    out["rule_opening"] = (df["open_residual"].fillna(0) != 0).astype(int)
    out["rule_negative"] = (df["recorded_stock"] < 0).astype(int)
    out["rule_count"] = (df["count_mismatch"].abs() > tol).fillna(False).astype(int)
    out["n_rules"] = out.sum(axis=1)
    return out


def stat_score(df):
    return df[["z_sold", "z_mismatch", "z_unexplained"]].abs().max(axis=1).fillna(0)


def anomaly_reason(r):
    parts = []
    if r["rule_equation"]:
        parts.append(f"stock equation broken: recorded {r['recorded_stock']:.0f}, "
                     f"opening+received-sold+returns-damaged = {r['eq_expected']:.0f}")
    if r["rule_opening"]:
        parts.append(f"opening stock {r['opening_stock']:.0f} does not match previous close "
                     f"({r['opening_stock'] - r['open_residual']:.0f})")
    if r["rule_negative"]:
        parts.append(f"negative recorded stock ({r['recorded_stock']:.0f})")
    if r["rule_count"]:
        parts.append(f"physical count {r['physical_count']:.0f} vs recorded {r['recorded_stock']:.0f} "
                     f"(difference {r['count_mismatch']:+.0f}, beyond tolerance)")
    for col, what in [("z_sold", "sales"), ("z_mismatch", "count mismatch"),
                      ("z_unexplained", "unexplained change between counts")]:
        if abs(r[col]) > C.MODZ_THRESHOLD if pd.notna(r[col]) else False:
            parts.append(f"unusual {what} (modified z = {r[col]:.1f})")
    if r["iforest_flag"]:
        parts.append(f"Isolation Forest outlier (score {r['iforest_score']:.3f})")
    return "; ".join(parts) if parts else "combined score above threshold"


def suspected_type(r):
    """Best guess at the anomaly type from what the warehouse can see; drives severity."""
    if r["rule_equation"] or r["rule_opening"] or r["rule_negative"]:
        return "entry_error"
    if pd.notna(r["count_mismatch"]) and r["count_mismatch"] < 0:
        # Records above the count: a delivery booked twice shows as received = 2 x the real
        # quantity, so the unexplained loss is about half of one booked delivery since the
        # last count. Otherwise stock went missing.
        half = r.get("max_receipt_since_count", 0) / 2
        if half > 0 and pd.notna(r["unexplained_change"]) and \
                abs(-r["unexplained_change"] - half) <= max(1, 0.1 * half):
            return "duplicate_receipt"
        return "shrinkage"
    if pd.notna(r["z_sold"]) and r["z_sold"] > C.MODZ_THRESHOLD:
        return "demand_spike"
    if pd.notna(r["count_mismatch"]) and r["count_mismatch"] > 0:
        return "entry_error"
    # Only the statistical or ML layer fired: call it a spike if sales were well above normal.
    if pd.notna(r["sales_ratio"]) and r["sales_ratio"] > 2:
        return "demand_spike"
    return "entry_error"


def anomaly_matrix(df, rules, iforest_score):
    return np.column_stack([rules["n_rules"].to_numpy(float),
                            np.minimum(stat_score(df).to_numpy(float), 50.0),
                            iforest_score])


# ======================================================================== models
def load_models(models_dir=None):
    d = models_dir or C.MODELS_DIR
    m = {"meta": json.loads((d / "meta.json").read_text())}
    m["iforest"] = joblib.load(d / "iforest.joblib")
    m["anomaly_combiner"] = lgb.Booster(model_file=str(d / "anomaly_combiner.txt"))
    m["anomaly_calibrator"] = joblib.load(d / "anomaly_calibrator.joblib")
    for h in C.FORECAST_HORIZONS:
        if m["meta"]["forecast"][f"h{h}"]["use_model"]:
            m[f"forecast_h{h}"] = lgb.Booster(model_file=str(d / f"forecast_h{h}.txt"))
    if m["meta"]["stockout"]["use_model"]:
        m["stockout"] = lgb.Booster(model_file=str(d / "stockout.txt"))
        m["stockout_calibrator"] = joblib.load(d / "stockout_calibrator.joblib")
    return m


def predict(df, models):
    """Adds anomaly, forecast, stockout and overstock columns. Rows without enough
    history get no predictions (NaN / 0)."""
    meta = models["meta"]
    ok = df["enough_history"].to_numpy()
    rules = rule_flags(df)
    df = pd.concat([df, rules], axis=1)
    df["stat_score"] = stat_score(df)
    df["stat_flag"] = (df["stat_score"] > C.MODZ_THRESHOLD).astype(int)
    df["iforest_score"] = -models["iforest"].score_samples(df[IFOREST_FEATURES].to_numpy(float))
    df["iforest_flag"] = (df["iforest_score"] >= meta["anomaly"]["iforest_threshold"]).astype(int)
    raw = models["anomaly_combiner"].predict(df[ANOMALY_FEATURES].astype(float))
    df["anomaly_prob"] = models["anomaly_calibrator"].predict(raw)
    df["anomaly_flag"] = (df["anomaly_prob"] >= meta["anomaly"]["combined_threshold"]).astype(int)
    # Rules always alert: a broken record is a fact, not a guess.
    df["anomaly_flag"] = np.maximum(df["anomaly_flag"], (df["n_rules"] > 0).astype(int))
    for c in ["anomaly_flag", "stat_flag", "iforest_flag"]:
        df.loc[~ok & (df["n_rules"] == 0), c] = 0

    Xm = df[MODEL_FEATURES].astype(float)
    for h in C.FORECAST_HORIZONS:
        base = df[f"roll_mean_{h}"] * h  # total sales over the last h days
        if meta["forecast"][f"h{h}"]["use_model"]:
            df[f"fc_{h}"] = np.where(ok, models[f"forecast_h{h}"].predict(Xm), np.nan)
        else:
            df[f"fc_{h}"] = np.where(ok, base, np.nan)
        df[f"fc_{h}_baseline"] = base

    if meta["stockout"]["use_model"]:
        raw = models["stockout"].predict(Xm)
        df["stockout_prob"] = np.where(ok, models["stockout_calibrator"].predict(raw), np.nan)
        df["stockout_flag"] = (df["stockout_prob"] >= meta["stockout"]["threshold"]).astype(int)
    else:
        df["stockout_prob"] = np.where(ok, meta["stockout"]["rule_precision"] * df["rule_stockout"], np.nan)
        df["stockout_flag"] = df["rule_stockout"].where(ok, 0).astype(int)

    # Overstock: days of cover = on hand / forecast daily demand (28-day forecast / 28).
    daily = df["fc_28"] / 28
    with np.errstate(divide="ignore", invalid="ignore"):
        cover = np.where(daily > 0, df["recorded_stock"] / daily, np.where(df["recorded_stock"] > 0, np.inf, 0.0))
    df["fc_days_of_cover"] = np.where(ok, cover, np.nan)
    df["overstock_flag"] = (ok & (df["fc_days_of_cover"] > C.OVERSTOCK_DAYS_OF_COVER)).astype(int)
    df["overstock_excess_units"] = np.where(df["overstock_flag"] == 1,
                                            df["recorded_stock"] - C.OVERSTOCK_DAYS_OF_COVER * daily.fillna(0), 0)
    return df


# ======================================================================== alerts, risk, actions
def build_alerts(df, w_value=C.RISK_W_VALUE, w_sev=C.RISK_W_SEVERITY):
    """One row per alert (a SKU-day can have several). Risk is scored on alert rows only.
    The daily flags stay on df for the Predictions view and the per-SKU chart."""
    df = df.copy()
    # Largest delivery booked since the last count (today included), used to guess duplicate receipts.
    cnt_grp = df.groupby(["sku", "run"])["has_count"].transform(lambda s: s.shift(1, fill_value=0).cumsum())
    df["max_receipt_since_count"] = df.groupby(["sku", "run", cnt_grp])["received"].cummax()
    # Stockout and overstock are ongoing conditions: alert on the day one starts (flag today,
    # not yesterday), not again on every following day. Anomalies are events: every day.
    g = df.groupby(["sku", "run"])
    for c in ["stockout_flag", "overstock_flag"]:
        df[c + "_start"] = ((df[c] == 1) & (g[c].shift(1, fill_value=0) == 0)).astype(int)
    rows = []
    a = df[df["anomaly_flag"] == 1]
    for _, r in a.iterrows():
        t = suspected_type(r)
        if t == "demand_spike":
            units = max(r["sold"] - (r["roll_mean_28"] if pd.notna(r["roll_mean_28"]) else 0), 1)
        else:
            units = max(abs(r["count_mismatch"]) if pd.notna(r["count_mismatch"]) else 0,
                        abs(r["eq_residual"]), abs(r["open_residual"]) if pd.notna(r["open_residual"]) else 0, 1)
        rows.append({"idx": r.name, "alert_type": t, "probability": r["anomaly_prob"] if r["n_rules"] == 0 else 1.0,
                     "units_at_risk": units, "severity": C.SEVERITY[t], "reason": anomaly_reason(r)})
    s = df[df["stockout_flag_start"] == 1]
    for _, r in s.iterrows():
        need = r["fc_7"] / 7 * r["lead_time_days"]
        units = max(need - r["recorded_stock"] - r["on_order"], 0)
        rows.append({"idx": r.name, "alert_type": "stockout", "probability": r["stockout_prob"],
                     "units_at_risk": max(units, 1), "severity": C.SEVERITY["stockout"],
                     "reason": (f"stockout risk within lead time ({r['lead_time_days']:.0f} d): "
                                f"P = {r['stockout_prob']:.2f}; on hand {r['recorded_stock']:.0f} + on order "
                                f"{r['on_order']:.0f} vs forecast {need:.1f} over lead time")})
    o = df[df["overstock_flag_start"] == 1]
    for _, r in o.iterrows():
        cover = "infinite (forecast 0)" if np.isinf(r["fc_days_of_cover"]) else f"{r['fc_days_of_cover']:.0f} days"
        excess = max(r["overstock_excess_units"], 0)
        rows.append({"idx": r.name, "alert_type": "overstock", "probability": 1.0,
                     "units_at_risk": excess, "severity": float(np.clip(excess / max(r["recorded_stock"], 1), 0, 1)),
                     "reason": f"days of cover {cover} > {C.OVERSTOCK_DAYS_OF_COVER}; excess {excess:.0f} units"})
    if not rows:
        return pd.DataFrame()
    al = pd.DataFrame(rows)
    base = df.loc[al["idx"], ["sku", "date", "recorded_stock", "physical_count", "on_order", "lead_time_days",
                              "unit_price", "fc_7", "fc_28", "rop_est", "roll_mean_28"]].reset_index(drop=True)
    al = pd.concat([base, al.drop(columns="idx")], axis=1)
    al["value_at_risk"] = al["units_at_risk"] * al["unit_price"]
    al = score_risk(al, w_value, w_sev)
    act = al.apply(recommend_action, axis=1, result_type="expand")
    al["action"], al["reorder_qty"] = act[0], act[1]
    return al.sort_values("risk", ascending=False).reset_index(drop=True)


def score_risk(al, w_value=C.RISK_W_VALUE, w_sev=C.RISK_W_SEVERITY):
    al = al.copy()
    al["value_rank"] = al["value_at_risk"].rank(pct=True, method="average")
    al["risk"] = 100 * al["probability"] * (w_value * al["value_rank"] + w_sev * al["severity"])
    al["band"] = np.where(al["risk"] >= C.RISK_BAND_HIGH, "High",
                          np.where(al["risk"] >= C.RISK_BAND_MEDIUM, "Medium", "Low"))
    return al


def recommend_action(r):
    """Returns (action, reorder quantity)."""
    t = r["alert_type"]
    if t == "stockout":
        daily = r["fc_7"] / 7 if pd.notna(r["fc_7"]) else 0
        # Target stock = reorder point + daily demand * TARGET_COVER_DAYS (config).
        target = (r["rop_est"] if pd.notna(r["rop_est"]) else 0) + daily * C.TARGET_COVER_DAYS
        qty = max(0, int(np.ceil(target - r["recorded_stock"] - r["on_order"])))
        # Open orders do not reach target stock -> reorder the gap. Enough is already on
        # order but a stockout is still likely before it lands -> expedite it.
        if qty > 0:
            return "Reorder", qty
        return ("Expedite open order", 0) if r["on_order"] > 0 else ("Investigate", 0)
    if t == "overstock":
        return "Pause purchasing", 0
    if t in ("shrinkage", "duplicate_receipt"):
        return "Recount", 0
    return "Investigate", 0
