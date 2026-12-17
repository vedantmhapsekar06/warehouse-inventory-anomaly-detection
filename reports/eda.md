# EDA (training period only, M5 demand)

Training days 1-1300. Each chart is followed by what it changes in the features or model.

![01_demand_distribution](figures/01_demand_distribution.png)

- **01_demand_distribution**: median variance/mean ratio across SKUs is 1.75 (1 = Poisson); skewed, zero-heavy counts -> Tweedie objective for the forecast and per-SKU scaling of Isolation Forest inputs.

![02_trend](figures/02_trend.png)

- **02_trend**: mean daily total went from 130 (first year) to 155 (last training year), +19%; level shifts -> 7/28-day rolling means and lags carry the current level.

![03_weekly](figures/03_weekly.png)

- **03_weekly**: weekday index peaks at 1.33x the category mean -> weekday feature, 7-day lag, and a 56-day (8-week) window for the sales z-score so every weekday is equally represented.

![04_yearly](figures/04_yearly.png)

- **04_yearly**: monthly index ranges 0.83-1.17 -> month feature; no yearly lag (365 days) because it would cost a year of training rows.

![05_events](figures/05_events.png)

- **05_events**: event-day effect by category: FOODS -5%, HOBBIES -14%, HOUSEHOLD -11% -> event flag for today plus event counts over the next 7 and 28 days (calendar is known in advance).

![06_zero_share](figures/06_zero_share.png)

- **06_zero_share**: median zero-day share: high 27%, low 82%, medium 57% -> intermittent demand: MASE (not MAPE) for evaluation, mean-AD fallback in the z-score when MAD is 0, and the normal-demand safety stock is checked against the service level actually achieved.

![07_price](figures/07_price.png)

- **07_price**: median 2 price changes per SKU; median demand ratio after a price drop 1.20 (57 drops) -> price and day-on-day price change features.

![08_abc_xyz](figures/08_abc_xyz.png)

- **08_abc_xyz**: A/B/C = 45, 27, 28 SKUs; Z (CV > 1) = 83 SKUs -> ABC sets count frequency in the simulation; XYZ is reported with forecast errors, since high-CV SKUs will have the largest.
