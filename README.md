# Warehouse inventory anomaly detection

> **The inventory layer is SIMULATED.** Demand comes from M5 (Walmart) unit sales; stock,
> deliveries, counts, returns, damage and anomalies are simulated. Results show that the
> method works under the stated assumptions. They are **not** evidence of real warehouse performance.

For one store (CA_1) and 100 SKUs, the system:
1. detects anomalies and stock discrepancies (rules, modified z-score, Isolation Forest, combined)
2. forecasts 7- and 28-day demand and predicts stockouts within the lead time
3. flags overstock
4. scores the risk of each alert
5. recommends an action (reorder, expedite, pause purchasing, recount, investigate)
6. shows the results on a dashboard (Flask + HTML/CSS/JS)

## Dashboard

The dashboard opens empty. Upload a CSV of daily stock records and it scores every SKU with the
saved models. The screenshots use `reports/demo_upload_SIMULATED.csv` (simulated data).

| Upload | Overview |
|---|---|
| ![Upload screen](docs/images/01_upload.jpg) | ![Overview](docs/images/02_overview.jpg) |
| **Alert detail** | **SKU explorer** |
| ![Alert detail](docs/images/03_alert_detail.jpg) | ![SKU explorer](docs/images/04_sku_explorer.jpg) |

- **Upload:** drag in or browse for a CSV. Bad rows and SKUs with too little history are reported, not silently dropped.
- **Overview:** headline counts, the risk mix, alerts by type, the highest-risk alerts and what needs attention on the last day.
- **Alert detail:** risk score, the reason in plain words, the recommended action, key numbers and the stock around that day.
- **SKU explorer:** stock history, 7/28-day forecasts, stockout risk, days of cover and every alert for one SKU.

## Run

1. Download `sales_train_evaluation.csv` (or `sales_train_validation.csv`: the same data ending
   28 days earlier, used automatically if it is the only one), `calendar.csv` and `sell_prices.csv`
   from the Kaggle *M5 Forecasting – Accuracy* competition into `data/raw/`.
2. `python run_all.py` runs components 1–9 (in `ml/`) and saves each one's output to `reports/logs/`.
   To restart from one step, use `python run_all.py 05_anomaly.py`.
3. `python app/app.py` serves the dashboard at http://127.0.0.1:5000. Upload
   `reports/demo_upload_SIMULATED.csv` to try it.

Python 3.11: `pip install -r requirements.txt`.

## Files

| File | What it does |
|---|---|
| `config.py` | Every threshold and constant, each with its reason |
| `core.py` | Upload validation, features, detection, scoring, risk and actions, shared by the pipeline and the dashboard |
| `run_all.py` | Runs the nine components in `ml/` in order |
| `ml/01_load_data.py` | Loads CA_1, sets the chronological split, samples 34/33/33 high/medium/low sellers |
| `ml/02_validate_eda.py` | Validation log and training-only EDA (`reports/eda.md`, one line per chart) |
| `ml/03_simulate.py` | Simulated inventory and labels (labels go in a separate file) |
| `ml/04_features.py` | Features (up to day t) and targets (after day t), split assignment |
| `ml/05_anomaly.py` | Rules, statistics, Isolation Forest, combined, compared side by side |
| `ml/06_forecast.py` | LightGBM 7/28-day demand vs baseline, walk-forward tuning, overfitting check |
| `ml/07_stockout_overstock.py` | Calibrated stockout classifier vs ROP rule, service level achieved, overstock |
| `ml/08_risk_actions.py` | Alerts, risk, bands, weight sensitivity and actions, using the dashboard's own code path |
| `ml/09_external_test.py` | Scores the saved models, with no retraining, on an independent synthetic dataset (60 new SKUs x 400 days) |
| `evaluation.py` | Strict anomaly scoring shared by components 5 and 9 (uses labels; never loaded by the dashboard) |
| `sim.py` | Inventory simulation rules for one SKU, shared by components 3 and 9 |
| `app/` | Flask API and static front end |
| `docs/images/` | Dashboard screenshots |

## Results

All numbers come from `python run_all.py` (seed 42). "Test" is the last 278 days of M5
(2015-07-22 to 2016-04-24): it was never used for training, tuning, thresholds or
calibration, and it was scored once. "External" is an independent synthetic dataset
(`ml/09_external_test.py`: 60 new SKUs x 400 days, not M5, different seed) scored by the saved
models with no retraining.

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

### How to read these numbers

- **The inventory is simulated.** The demand is real M5 Walmart sales, but stock, counts,
  deliveries and anomalies are simulated. The numbers show the method works under these
  assumptions. They are not a measurement of a real warehouse.
- **Anomaly scoring is strict.** An anomaly counts as detected only if an alert fires on the
  day it happens or on the first physical count after it. An alert counts as correct only on
  one of those days. Lenient scoring (any alert up to the next count) would report higher numbers.
- **Not everything is caught by construction.** Half of the entry errors are typed into a flow
  column, so the stock equation still holds and only a physical count can reveal them.
- **The combined detector is supervised.** It is trained on the labelled simulated anomalies of
  the training period. A real deployment would need labelled incidents to train it.
  For comparison, the earlier unsupervised version (logistic regression fitted on validation)
  scores F1 0.60 on test under the same strict scoring.
- **Weak spots:**
  - demand spikes (the combined detector favours precision; the statistical method alone catches 72%)
  - small shrinkage on slow sellers
  - stockouts on very intermittent items (external test)
  - overstock on slow movers: few true cases on the external data
- **The policy misses its service-level target.** It aims for a 95% cycle service level, but
  achieves 75% because demand is intermittent and orders arrive late. See
  `reports/service_level.csv`.

### Leakage and fairness checks

- The split is chronological with 28-day gaps. Features use data up to day t only.
- The reorder policy uses only past sales (refreshed every 28 days).
- Early stopping never sees the block it is scored on.
- A model is kept only if it beats its baseline on every walk-forward fold.
- Overfitting is checked against out-of-sample fold error, not only training error.
- Design choices were made on validation, never on test. Examples: the overstock rule
  (28-day vs 7-day cover) and the extra stockout features.

## Assumptions

- **M5 unit sales are treated as true demand.** Real sales are capped by stock on hand, so
  this overstates demand on days the real store was out of stock.
- Days before a product's first sell price are excluded. Weekly price gaps after launch are
  carried forward from the last price, and every such row is logged in `reports/validation_log.csv`.
- Reorder-point inputs (mean and std of daily sales) use only the past 365 days, refreshed every
  28 days. Safety stock `1.645 * std * sqrt(lead time)` assumes normal, independent daily demand. Many M5 items
  sell intermittently, so the service level actually achieved is measured and reported.
- After every physical count, recorded stock is reset to the counted value (the next day's
  opening stock). That's how records-only errors are corrected in the simulation.
- The dashboard estimates the reorder point from the last 28 days of sales, because an
  uploaded file has no policy columns.
- The event calendar shipped with the app (`models/events.csv`) covers M5 dates only
  (2011-01-29 to 2016-06-19). Later dates get no event flag.

## Leakage controls

- The split is chronological: train, 28-day gap, validation, 28-day gap, test (about 70/15/15).
- Features use data up to the end of day t (plus the event calendar, which is known in
  advance). Lags and rolling values use `sold`, never demand.
- Labels, true demand, lost demand and true physical stock are joined only as targets or
  for evaluation. `ml/04_features.py` asserts that none of them is a model feature.
- Tuning and early stopping use 3 walk-forward folds inside training. Validation is used
  for calibration and thresholds. Test is scored once.
- A model is kept only if it beats its baseline on every fold. Otherwise the baseline is
  used and the logs say so.

## Alerts for ongoing conditions

Stockout risk and overstock are raised on the day the condition starts, not again on every
day it continues. The Predictions view shows each SKU's current state. Anomalies are events
and are raised on every day they're detected.

## Known limits

- The anomaly type shown on an alert is a guess from what the warehouse can see. Its
  accuracy against the labels is not measured yet.
