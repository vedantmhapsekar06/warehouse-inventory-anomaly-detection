"""
Dashboard API. Run from the project folder:  python app/app.py   then open http://127.0.0.1:5000

On upload: validate the CSV (every bad row is listed), check each SKU has at least
MIN_HISTORY_DAYS consecutive days, then run the SAVED models (no retraining) through the
same core functions the pipeline was evaluated with.
The models were trained and evaluated on SIMULATED inventory; results show the method
works under the simulation's assumptions, not real warehouse performance.
"""

import io
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C  # noqa: E402
import core  # noqa: E402

app = Flask(__name__, static_folder="static")
MODELS = core.load_models()
EVENTS = core.load_events()
NOTICE = ("Models were trained and evaluated on SIMULATED inventory built on M5 sales. Results show the method "
          "works under the simulation's assumptions; they are not evidence of real warehouse performance.")


def records(df):
    out = df.replace([np.inf, -np.inf], None).astype(object).where(df.notna(), None)
    rows = out.to_dict(orient="records")
    for r in rows:
        for k, v in r.items():
            if isinstance(v, float) and math.isnan(v):
                r[k] = None
            elif isinstance(v, pd.Timestamp):
                r[k] = v.date().isoformat()
            elif isinstance(v, (np.integer,)):
                r[k] = int(v)
            elif isinstance(v, (np.floating,)):
                r[k] = None if math.isnan(v) else float(v)
    return rows


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.post("/api/upload")
def upload():
    f = request.files.get("file")
    if f is None:
        return jsonify(error="No file uploaded"), 400
    try:
        raw = pd.read_csv(io.BytesIO(f.read()), dtype=str, keep_default_na=False)
        clean, rejected = core.validate_upload(raw)
    except Exception as e:  # unreadable file or missing columns
        return jsonify(error=f"Could not read the file: {e}"), 400

    status = core.sku_history_status(clean) if len(clean) else pd.DataFrame(columns=["sku", "status"])
    ok = status.loc[status["status"] == "ok", "sku"]
    result = {"notice": NOTICE, "rows_read": len(raw), "rows_clean": len(clean), "rejected": records(rejected),
              "sku_status": records(status), "alerts": [], "latest": [], "series": {},
              "settings": {"overstock_days": C.OVERSTOCK_DAYS_OF_COVER, "min_history": C.MIN_HISTORY_DAYS,
                           "forecast_7": "LightGBM" if MODELS["meta"]["forecast"]["h7"]["use_model"] else "baseline",
                           "forecast_28": "LightGBM" if MODELS["meta"]["forecast"]["h28"]["use_model"] else "baseline",
                           "stockout": "LightGBM" if MODELS["meta"]["stockout"]["use_model"] else "rule"}}
    if len(ok) == 0:
        return jsonify(result)

    feat = core.build_features(clean[clean["sku"].isin(ok)], EVENTS)
    feat = feat[feat["run"] == feat.groupby("sku")["run"].transform("max")]  # last consecutive run
    scored = core.predict(feat.reset_index(drop=True), MODELS)
    alerts = core.build_alerts(scored)
    keep = ["sku", "date", "alert_type", "reason", "probability", "units_at_risk", "unit_price", "value_at_risk",
            "severity", "value_rank", "risk", "band", "action", "reorder_qty", "recorded_stock", "physical_count",
            "on_order", "lead_time_days", "fc_7"]
    result["alerts"] = records(alerts[keep]) if len(alerts) else []
    latest = scored.sort_values("date").groupby("sku").tail(1)
    result["latest"] = records(latest[["sku", "date", "recorded_stock", "on_order", "lead_time_days", "fc_7", "fc_28",
                                       "stockout_prob", "stockout_flag", "fc_days_of_cover", "overstock_flag"]])
    for sku, g in scored.groupby("sku"):
        result["series"][sku] = records(g[["date", "recorded_stock", "physical_count", "sold", "on_order",
                                           "anomaly_flag", "stockout_flag", "overstock_flag"]])
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=False, port=5000)
