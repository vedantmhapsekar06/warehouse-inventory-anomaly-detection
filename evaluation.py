"""
Strict anomaly scoring, shared by ml/05_anomaly.py and ml/09_external_test.py. Uses labels, so it
is for evaluation only and is never imported by the dashboard.

Each labelled anomaly has "signal days": the day it happens and the first physical count
on or after it (when a records-only problem first becomes visible), if within
DETECT_WINDOW_MAX_DAYS. An anomaly is detected only if an alert fires on one of its signal
days. An alert is a true positive only if it falls on some anomaly's signal day.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import config as C


def anomaly_events(df):
    """df: one row per SKU-day (positional index), with sku, day, has_count, anomaly_type,
    split. Returns (events DataFrame with the row positions of each event's signal days,
    signal_day array over df's rows)."""
    signal = np.zeros(len(df), int)
    events = []
    for sku, g in df.groupby("sku", sort=False):
        days = g["day"].to_numpy()
        cnt = days[g["has_count"].to_numpy() == 1]
        for i in np.flatnonzero(g["anomaly_type"].to_numpy() != ""):
            d0 = days[i]
            nxt = cnt[(cnt >= d0) & (cnt <= d0 + C.DETECT_WINDOW_MAX_DAYS)]
            sig_days = {d0} | ({nxt[0]} if len(nxt) else set())
            rows = g.index[np.isin(days, list(sig_days))].to_numpy()
            signal[rows] = 1
            events.append({"sku": sku, "day": d0, "type": g["anomaly_type"].iloc[i],
                           "kind": g["entry_error_kind"].iloc[i] if "entry_error_kind" in g else "",
                           "split": g["split"].iloc[i] if "split" in g else "all", "rows": rows})
    return pd.DataFrame(events), signal


def score(df, events, signal, flag, score_values, part=None):
    """Precision, recall, F1, PR-AUC, days to detect, recall per type, on rows of one split."""
    flag, sc = np.asarray(flag, int), np.asarray(score_values, float)
    mr = np.ones(len(df), bool) if part is None else (df["split"] == part).to_numpy()
    ev = events if part is None else events[events["split"] == part]
    prec = signal[mr][flag[mr] == 1].mean() if flag[mr].any() else 0.0
    det, delay = [], []
    for _, e in ev.iterrows():
        hit = e["rows"][flag[e["rows"]] == 1]
        det.append(len(hit) > 0)
        if len(hit):
            delay.append(df["day"].to_numpy()[hit].min() - e["day"])
    det = np.array(det)
    rec = det.mean() if len(det) else np.nan
    out = {"alert_days": int(flag[mr].sum()), "precision": prec, "recall": rec,
           "f1": 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0,
           "pr_auc": average_precision_score(signal[mr], sc[mr]) if signal[mr].any() else np.nan,
           "median_days_to_detect": float(np.median(delay)) if delay else np.nan}
    for t in C.ANOMALY_TYPE_SHARES:
        sel = (ev["type"] == t).to_numpy()
        out[f"recall_{t}"] = det[sel].mean() if sel.any() else np.nan
    for k in ["record", "flow"]:
        sel = (ev["kind"] == k).to_numpy()
        out[f"recall_entry_{k}"] = det[sel].mean() if sel.any() else np.nan
    return out


def best_threshold(df, events, signal, score_values, part):
    """Threshold on score_values maximising strict F1 on one split."""
    sc = np.asarray(score_values, float)
    mr = (df["split"] == part).to_numpy()
    ev = events[events["split"] == part]
    emax = np.array([sc[r].max() for r in ev["rows"]])
    cands = np.unique(np.quantile(sc[mr], np.linspace(0.80, 0.9995, 150)))
    best = (0.0, cands[-1])
    for t in cands:
        f = sc[mr] >= t
        prec = signal[mr][f].mean() if f.any() else 0.0
        rec = (emax >= t).mean()
        f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
        if f1 > best[0]:
            best = (f1, t)
    return float(best[1]), float(best[0])
