# Warehouse Inventory Anomaly Detection

Find stock discrepancies, predict stockouts and overstock, and rank what to act on, with a
dashboard that scores an uploaded CSV of daily stock records.

> **The inventory layer is SIMULATED.** Demand is real M5 (Walmart) unit sales; stock,
> deliveries, counts, returns, damage and anomalies are simulated. The results show the method
> works under the stated assumptions. They are **not** a measurement of a real warehouse.

## Problem statement

A warehouse's recorded stock drifts away from what is really on the shelf: items are stolen or
damaged (shrinkage), quantities are typed wrong, deliveries are booked twice, and demand
suddenly jumps. These errors stay hidden until a physical count, and meanwhile they cause
stockouts (lost sales) or overstock (cash tied up in slow stock).

Checking every SKU every day by hand is not possible. This project answers, for every SKU and
day: **is something wrong with this stock record, will it run out or pile up, how much is at
risk, and what should be done?**

## Features

- **Anomaly detection:** rules (stock equation, negative stock, count mismatch), a modified
  z-score, Isolation Forest and a combined LightGBM detector. Each alert gives a reason in plain words.
- **Demand forecasting:** LightGBM 7- and 28-day forecasts, kept only if they beat a simple baseline.
- **Stockout prediction:** a calibrated classifier for running out within the lead time.
- **Overstock flags:** stock that covers more than 60 days of forecast demand.
- **Risk scoring and actions:** every alert gets a 0–100 risk score, a High/Medium/Low band and an
  action (reorder, expedite, pause purchasing, recount, investigate).
- **Dashboard:** upload a CSV and see the alerts, the reasons and the stock history per SKU.
  Bad rows and short histories are reported, not silently dropped.
- **Honest evaluation:** chronological split, strict scoring, and an extra test on independent
  synthetic data the models never saw.

## Architecture

```mermaid
flowchart LR
    subgraph Data
        A["M5 Walmart sales<br/>store CA_1, 100 SKUs"] --> B["Validation + EDA"]
        B --> C["Inventory simulation<br/>stock, orders, counts,<br/>labelled anomalies"]
    end
    subgraph Models["Training (ml/)"]
        C --> D["Features<br/>past data only"]
        D --> E["Anomaly detectors<br/>rules, z-score,<br/>Isolation Forest, LightGBM"]
        D --> F["Demand forecast<br/>LightGBM 7 / 28 days"]
        D --> G["Stockout classifier<br/>+ overstock rule"]
        E & F & G --> H["Risk score + action"]
        H --> M[("Saved models<br/>models/")]
    end
    subgraph App["Dashboard (app/)"]
        U["User uploads CSV"] --> V["Validate rows<br/>check history"]
        V --> W["Same features +<br/>saved models (core.py)"]
        M --> W
        W --> X["Alerts, risk, actions,<br/>charts in the browser"]
    end
```

The pipeline and the dashboard share one code path (`core.py`), so what is evaluated is
exactly what the dashboard runs.

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.11 |
| Data | pandas, NumPy, PyArrow (Parquet) |
| Machine learning | LightGBM, scikit-learn (Isolation Forest, isotonic calibration), SciPy |
| Charts (EDA) | Matplotlib |
| Backend | Flask |
| Frontend | HTML, CSS, plain JavaScript (canvas charts, no libraries) |
| Data source | [M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) (Kaggle) |

## Dashboard

The dashboard opens empty. Upload a CSV of daily stock records and it scores every SKU with the
saved models. The screenshots use `reports/demo_upload_SIMULATED.csv` (simulated data).

| Upload | Overview |
|---|---|
| ![Upload screen](docs/images/01_upload.jpg) | ![Overview](docs/images/02_overview.jpg) |
| **Alert detail** | **SKU explorer** |
| ![Alert detail](docs/images/03_alert_detail.jpg) | ![SKU explorer](docs/images/04_sku_explorer.jpg) |

## Project structure

```
warehouse_inventory/
├── config.py            # every threshold and constant, each with its reason
├── core.py              # validation, features, detection, risk, actions (pipeline + dashboard)
├── sim.py               # inventory simulation rules for one SKU
├── evaluation.py        # strict anomaly scoring (uses labels; never used by the dashboard)
├── run_all.py           # runs ml/01 … ml/09 in order, logs to reports/logs/
├── requirements.txt
├── ml/
│   ├── 01_load_data.py          # load CA_1, chronological split, sample 100 SKUs
│   ├── 02_validate_eda.py       # validation log + training-only EDA charts
│   ├── 03_simulate.py           # simulated inventory and anomaly labels
│   ├── 04_features.py           # features (up to day t) and targets (after day t)
│   ├── 05_anomaly.py            # rules, z-score, Isolation Forest, combined detector
│   ├── 06_forecast.py           # 7/28-day forecasts vs baseline, walk-forward tuning
│   ├── 07_stockout_overstock.py # stockout classifier, service level, overstock
│   ├── 08_risk_actions.py       # alerts, risk score, actions, demo upload file
│   └── 09_external_test.py      # saved models on independent synthetic data
├── app/
│   ├── app.py                   # Flask API (POST /api/upload)
│   └── static/                  # index.html, style.css, app.js
├── models/              # trained models, calibrators, metadata
├── reports/             # metrics, EDA (figures/, eda.md), alerts, demo upload CSV
├── data/raw/            # M5 files go here (not in the repo)
└── docs/images/         # dashboard screenshots
```

## How to run

**Just the dashboard** (the trained models are in the repo, no data download needed):

```bash
pip install -r requirements.txt
python app/app.py
```

Open http://127.0.0.1:5000 and upload `reports/demo_upload_SIMULATED.csv`.

**Retrain everything:**

1. From the Kaggle *M5 Forecasting – Accuracy* competition, download `calendar.csv`,
   `sell_prices.csv` and `sales_train_evaluation.csv` (or `sales_train_validation.csv`) into `data/raw/`.
2. Run `python run_all.py`. To restart from one step: `python run_all.py 05_anomaly.py`.
3. Start the dashboard as above.

**Upload format:** one row per SKU per day with `date, sku, opening_stock, received, sold,
returns, damaged, recorded_stock, physical_count, on_order, lead_time_days, unit_price`.
Leave `physical_count` blank on days without a count. Each SKU needs 29 consecutive days.

## Results

"Test" is the last 278 days of M5 (2015-07-22 to 2016-04-24), never used for training, tuning,
thresholds or calibration, and scored once. "External" is an independent synthetic dataset
(60 new SKUs × 400 days, different seed) scored by the saved models with no retraining.

| Task | Metric | Test (M5) | External | Reference |
|---|---|---|---|---|
| Anomaly detection (combined) | F1 / precision / recall | **0.70** / 0.74 / 0.66 | **0.74** / 0.84 / 0.66 | rules only: 0.62 test |
| ↳ entry errors (wrong stock typed / wrong quantity typed) | recall | 100% / 94% | 100% / 97% | |
| ↳ duplicate receipts / shrinkage / demand spikes | recall | 99% / 47% / 14% | 97% / 70% / 20% | statistical method: 72% of spikes |
| ↳ time to detect | median days | 2 | 2 | |
| Stockout within lead time | F1 / PR-AUC | **0.50** / 0.52 | **0.35** / 0.28 | reorder-point rule: 0.43 / 0.17 |
| 7-day demand forecast (LightGBM) | 1 − WAPE | **61%** | **65%** | baseline: 57% / 57% |
| 28-day demand forecast (baseline kept) | 1 − WAPE | **69%** | **77%** | LightGBM lost on 2 of 3 folds |
| Overstock (cover > 60 days) | precision / recall | 59% / 62% | 18% / 20% | |

### Notes on the numbers

- **Strict scoring:** an anomaly counts as caught only if an alert fires on its day or on the
  first physical count after it.
- **Supervised detector:** the combined detector learns from the labelled simulated anomalies;
  a real warehouse would need labelled incidents. The unsupervised version scores F1 0.60.
- **Weak spots:** demand spikes, small shrinkage on slow sellers, and stockouts and overstock on
  very intermittent items. Half of the entry errors can only be seen at a physical count.
- **Service level:** the reorder policy targets 95% but reaches 75%, because demand is
  intermittent and orders arrive late.
- **No leakage:** the split is chronological with 28-day gaps, features use data up to day t
  only, labels are never features (asserted in `ml/04_features.py`), and every design choice
  was made on validation, never on test.
- **Assumptions:** M5 sales are treated as true demand; safety stock assumes normal daily
  demand; recorded stock is reset after each physical count; stockout and overstock alerts
  fire on the day the condition starts. Full details are in `config.py`.
