"""
The simulation rules for one SKU, shared by ml/03_simulate.py (M5 demand) and
ml/09_external_test.py (independent synthetic demand). Everything it produces is SIMULATED.

Per day, in this order:
  1. opening = yesterday's recorded close (or yesterday's count: records are reset to the count)
  2. deliveries arrive (lead time by category + random supplier delay)
  3. demand happens; sold = min(demand, physical stock); lost = demand - sold
  4. returns (share of yesterday's sales) come back; damage (share of stock) is written off
  5. injected anomalies (labelled): shrinkage changes physical stock only; duplicate receipts
     and entry errors change records only; demand spikes change real demand.
     Entry errors come in two kinds:
       "record": a wrong recorded_stock is typed -> the stock equation breaks that day
       "flow":   a wrong quantity is typed into received (+) or damaged (-) -> the equation
                 still holds and only a physical count can reveal it
  6. recorded close = opening + received - sold + returns - damaged (as recorded)
  7. physical count on scheduled days (ABC class), with small legitimate miscounts
  8. reorder-point policy on recorded position: if recorded + on order <= ROP, order up to target

The policy uses only the past: mean and std of daily SALES (what the warehouse sees) over the
last POLICY_HISTORY_DAYS, refreshed every POLICY_REFRESH_DAYS. The first POLICY_WARMUP_DAYS
start from that period's demand; those days have too little history to ever be scored.
"""

import numpy as np

import config as C

TYPES = list(C.ANOMALY_TYPE_SHARES)
PROBS = np.array([C.ANOMALY_TYPE_SHARES[t] for t in TYPES])


def simulate_sku(rng, sku, cat, abc, days, dates, demand, price, carried):
    """Returns (inventory rows, label rows, policy summary, delivered orders) for one SKU."""
    def size(mult, minimum, mean):
        return max(minimum, int(round(rng.uniform(*mult) * mean)))

    def policy(hist):
        mu = float(np.mean(hist))
        sd = float(np.std(hist, ddof=1)) if len(hist) > 1 else 0.0
        rop = mu * L + C.SERVICE_Z * sd * np.sqrt(L)
        return mu, sd, rop, rop + mu * C.TARGET_COVER_DAYS

    inv_rows, lab_rows, order_rows, rops = [], [], [], []
    L = C.LEAD_TIME_DAYS[cat]
    mu, sd, rop, target = policy(demand[:C.POLICY_WARMUP_DAYS])
    every = C.COUNT_EVERY_DAYS[abc]
    phase = int(rng.integers(every))

    # Anomaly schedule: one event per selected SKU-day, never on the first day.
    has_event = rng.random(len(days)) < C.ANOMALY_RATE
    has_event[0] = False
    ev_type = np.where(has_event, rng.choice(TYPES, size=len(days), p=PROBS), "")

    phys = rec_open = int(np.ceil(target))
    orders = []          # [arrival_day, qty, order_day]
    sold_hist = []
    prev_sold = 0
    dup_pending = False  # a duplicate receipt waits for the next delivery
    for i, day in enumerate(days):
        if i >= C.POLICY_WARMUP_DAYS and i % C.POLICY_REFRESH_DAYS == 0:
            mu, sd, rop, target = policy(sold_hist[-C.POLICY_HISTORY_DAYS:])
        rops.append(rop)
        opening_rec = rec_open
        arriving = sum(q for a, q, _ in orders if a == day)
        for o in [o for o in orders if o[0] == day]:
            order_rows.append({"sku": sku, "order_day": o[2], "arrival_day": day, "qty": o[1]})
        orders = [o for o in orders if o[0] != day]
        received_rec = arriving
        label, lsize, kind = "", 0, ""
        if ev_type[i] == "duplicate_receipt":
            dup_pending = True
        if dup_pending and arriving > 0 and ev_type[i] in ("", "duplicate_receipt"):
            received_rec = 2 * arriving
            label, lsize, dup_pending = "duplicate_receipt", arriving, False
        phys += arriving

        dem = int(demand[i])
        if ev_type[i] == "demand_spike":
            extra = size(C.SPIKE_MULT, C.SPIKE_MIN, max(mu, 0.1))
            dem += extra
            label, lsize = "demand_spike", extra
        sold = min(dem, max(phys, 0))
        lost = dem - sold
        phys -= sold
        ret = int(rng.binomial(prev_sold, C.RETURN_RATE))
        phys += ret
        dmg = int(rng.binomial(max(phys, 0), C.DAMAGE_RATE))
        phys -= dmg
        damaged_rec = dmg
        if ev_type[i] == "shrinkage" and phys > 0:
            s = min(phys, size(C.SHRINK_MULT, C.SHRINK_MIN, max(mu, 0.1)))
            phys -= s
            label, lsize = "shrinkage", s

        record_error = 0
        if ev_type[i] == "entry_error":
            e = size(C.ENTRY_ERROR_MULT, C.ENTRY_ERROR_MIN, max(mu, 0.1)) * (1 if rng.random() < 0.5 else -1)
            label, lsize = "entry_error", e
            if rng.random() < C.ENTRY_ERROR_FLOW_SHARE:
                kind = "flow"
                if e > 0:
                    received_rec += e
                else:
                    damaged_rec += -e
            else:
                kind = "record"
                record_error = e
        rec = opening_rec + received_rec - sold + ret - damaged_rec + record_error

        count = np.nan
        if (day - days[0]) % every == phase:
            count = phys
            if rng.random() < C.MISCOUNT_PROB:
                off = max(C.MISCOUNT_MIN_UNITS, int(round(rng.uniform(0, C.MISCOUNT_MAX_SHARE) * phys)))
                count = max(0, phys + off * (1 if rng.random() < 0.5 else -1))
        basis = rec if np.isnan(count) else int(count)

        on_order = sum(q for _, q, _ in orders)
        if basis + on_order <= rop:
            q = int(np.ceil(target - basis - on_order))
            if q > 0:
                delay = int(rng.integers(C.SUPPLIER_DELAY_MIN, C.SUPPLIER_DELAY_MAX + 1)) \
                    if rng.random() < C.SUPPLIER_DELAY_PROB else 0
                orders.append([day + L + delay, q, day])
                on_order += q

        inv_rows.append((dates[i], sku, opening_rec, received_rec, sold, ret, damaged_rec, rec, count, on_order, L,
                         round(float(price[i]), 2)))
        lab_rows.append((sku, dates[i], day, dem, lost, phys, label, kind, lsize, int(not np.isnan(count)),
                         int(carried[i])))
        rec_open = basis
        prev_sold = sold
        sold_hist.append(sold)

    pol = {"sku": sku, "cat_id": cat, "abc": abc, "lead_time_days": L, "count_every": every,
           "rop_median": float(np.median(rops)), "rop_first": rops[0], "rop_last": rops[-1]}
    return inv_rows, lab_rows, pol, order_rows


LABEL_COLS = ["sku", "date", "day", "demand", "lost_demand", "true_physical", "anomaly_type", "entry_error_kind",
              "anomaly_size", "count_day", "price_carried_forward"]
