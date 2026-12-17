"""Run components 1-9 (ml/) in order and save each one's console output to reports/logs/."""

import subprocess
import sys
from pathlib import Path

import config as C

STEPS = ["01_load_data.py", "02_validate_eda.py", "03_simulate.py", "04_features.py",
         "05_anomaly.py", "06_forecast.py", "07_stockout_overstock.py", "08_risk_actions.py",
         "09_external_test.py"]
logs = C.REPORTS_DIR / "logs"
logs.mkdir(parents=True, exist_ok=True)
here = Path(__file__).resolve().parent
ml = here / "ml"
start = sys.argv[1] if len(sys.argv) > 1 else STEPS[0]  # e.g. python run_all.py 05_anomaly.py
for step in STEPS[STEPS.index(start):]:
    print(f"\n######## {step}", flush=True)
    r = subprocess.run([sys.executable, str(ml / step)], cwd=here, capture_output=True, text=True)
    (logs / step.replace(".py", ".log")).write_text(r.stdout + r.stderr, encoding="utf-8")
    print(r.stdout)
    if r.returncode != 0:
        print(r.stderr)
        sys.exit(f"{step} failed (exit {r.returncode}); log in {logs}")
print("All components finished. Dashboard: python app/app.py")
