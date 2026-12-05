"""Capturas de la UI de MLflow (tunel 127.0.0.1:15000 -> Pandora). Requiere playwright + chromium."""
import json, sys
from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:15000"
EXP = sys.argv[1]
ids = json.loads(open("reports/selection.json").read())
cmp_ids = [l.split(",")[0] for l in open("reports/runs_comparison.csv").read().splitlines()[1:]][:7]
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/sbin/chromium", args=["--no-sandbox"])
    pg = b.new_page(viewport={"width": 1700, "height": 950})
    pg.goto(f"{BASE}/#/experiments/{EXP}/runs"); pg.wait_for_timeout(6000)
    pg.screenshot(path="reports/figures/mlflow_ui_runs_list.png")
    q = json.dumps(cmp_ids).replace(" ", "")
    pg.goto(f"{BASE}/#/compare-runs?runs={q}&experiments=[\"{EXP}\"]"); pg.wait_for_timeout(6000)
    pg.screenshot(path="reports/figures/mlflow_ui_compare_runs.png", full_page=True)
    pg.goto(f"{BASE}/#/models/mit-circulacion-restringida"); pg.wait_for_timeout(5000)
    pg.screenshot(path="reports/figures/mlflow_ui_registered_model.png")
    b.close()
