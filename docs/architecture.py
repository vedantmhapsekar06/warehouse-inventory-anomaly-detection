"""Draw docs/images/architecture.png for the README.  Run: python docs/architecture.py"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "images" / "architecture.png"
fig, ax = plt.subplots(figsize=(16, 7.2), dpi=150)
ax.set_xlim(0, 16)
ax.set_ylim(0, 7.2)
ax.axis("off")

LANES = [  # (title, x, width, colour)
    ("1  Data", 0.2, 3.2, "#eef2ff"),
    ("2  Training  (ml/)", 3.7, 7.6, "#ecfdf5"),
    ("3  Dashboard  (app/)", 11.6, 4.2, "#fff7ed"),
]
for title, x, w, c in LANES:
    ax.add_patch(FancyBboxPatch((x, 0.2), w, 6.8, boxstyle="round,pad=0,rounding_size=0.2", fc=c, ec="none"))
    ax.text(x + 0.25, 6.65, title, fontsize=13, fontweight="bold", color="#1b1f2e", va="center")


def box(x, y, w, h, title, sub, edge="#4f46e5"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc="white", ec=edge, lw=1.6))
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1b1f2e")
    ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=8.6, color="#5b6275")
    return (x, y, w, h)


def arrow(a, b, side_a="r", side_b="l"):
    def pt(bx, s):
        x, y, w, h = bx
        return {"r": (x + w, y + h / 2), "l": (x, y + h / 2), "t": (x + w / 2, y + h), "b": (x + w / 2, y)}[s]
    ax.add_patch(FancyArrowPatch(pt(a, side_a), pt(b, side_b), arrowstyle="-|>", mutation_scale=14, lw=1.4, color="#6b7286"))


m5 = box(0.45, 5.0, 2.7, 1.1, "M5 Walmart sales", "store CA_1, 100 SKUs")
val = box(0.45, 3.3, 2.7, 1.1, "Validation + EDA", "data checks, charts")
sim = box(0.45, 1.2, 2.7, 1.5, "Inventory simulation", "stock, orders, counts,\nlabelled anomalies")
arrow(m5, val, "b", "t")
arrow(val, sim, "b", "t")

feat = box(4.0, 3.0, 1.9, 1.2, "Features", "past data only")
arrow(sim, feat, "r", "l")
an = box(6.4, 4.9, 2.5, 1.2, "Anomaly detectors", "rules, z-score, Isolation\nForest, LightGBM", "#16a34a")
fc = box(6.4, 3.0, 2.5, 1.2, "Demand forecast", "LightGBM 7 / 28 days", "#16a34a")
so = box(6.4, 1.1, 2.5, 1.2, "Stockout + overstock", "calibrated classifier,\ncover > 60 days", "#16a34a")
risk = box(9.3, 2.9, 1.8, 1.4, "Risk + action", "score 0-100, band,\naction", "#16a34a")
for m in (an, fc, so):
    arrow(feat, m, "r", "l")
    arrow(m, risk, "r", "l")

up = box(11.9, 5.0, 3.6, 1.1, "User uploads CSV", "daily stock records", "#e8890c")
chk = box(11.9, 3.55, 3.6, 1.1, "Validate rows", "bad rows + short histories reported", "#e8890c")
score = box(11.9, 2.1, 3.6, 1.1, "Score with saved models", "same code as training (core.py)", "#e8890c")
ui = box(11.9, 0.55, 3.6, 1.1, "Alerts, risk, actions", "overview, drawer, SKU charts", "#e8890c")
arrow(up, chk, "b", "t")
arrow(chk, score, "b", "t")
arrow(score, ui, "b", "t")
ax.add_patch(FancyArrowPatch((11.1, 3.3), (11.9, 2.65), arrowstyle="-|>", mutation_scale=14, lw=1.4, color="#6b7286", ls="--"))
ax.text(10.2, 2.45, "saved models\n(models/)", ha="center", va="center", fontsize=8.6, color="#5b6275")

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print("saved", OUT)
