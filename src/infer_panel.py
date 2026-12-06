"""Carga el modelo del panel por alias (sin reentrenar) y predice la semana SIGUIENTE de unos cantones.

La semana siguiente es la primera sin objetivo (2026-08-31); sus features usan solo hasta la semana
anterior (lag/lluvia observados). Uso: python -m src.infer_panel [--alias candidate] [--cantones Quito,Guayaquil]
"""
import argparse
import json

import mlflow
import numpy as np
import pandas as pd

from src.config import REGISTERED_PANEL, REPORTS, ROOT
from src.panel import CAT, FEATURES_MAIN, load_panel
from src.panel_serving import positive_probability

DEFAULT_CANTONES = ["Quito", "Guayaquil", "Cuenca", "Loja", "Esmeraldas"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", default="candidate")
    ap.add_argument("--cantones", default=",".join(DEFAULT_CANTONES))
    args = ap.parse_args()
    uri = f"models:/{REGISTERED_PANEL}@{args.alias}"
    panel, _ = load_panel(ROOT)
    nxt = panel[panel["particion"] == "futuro"]
    want = {c.strip() for c in args.cantones.split(",") if c.strip()}
    sel = nxt[nxt["canton"].isin(want)]
    missing = want - set(sel["canton"])
    if not want or missing:
        ap.error(f"Indica cantones válidos; no encontrados: {', '.join(sorted(missing)) or '(ninguno indicado)'}")
    X = sel[FEATURES_MAIN].copy()
    for c in X.columns:
        if c not in CAT:
            X[c] = X[c].astype("float64")
    model = mlflow.sklearn.load_model(uri)
    p = model.predict_proba(X)[:, 1]
    p_py = positive_probability(mlflow.pyfunc.load_model(uri).predict(X))
    np.testing.assert_allclose(p_py, p)
    out = [{"canton": r.canton, "provincia": r.provincia, "semana_inicio": str(r.semana.date()),
            "prob_afectacion_vial": float(pp), "pyfunc": float(pf),
            "afectacion_semana_previa": None if pd.isna(r.y_lag1) else int(r.y_lag1),
            "tasa_hist": round(float(r.tasa_hist), 3)}
           for r, pp, pf in zip(sel.itertuples(), p, p_py)]
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "panel_inference_example.json").write_text(
        json.dumps({"model_uri": uri, "resultados": out}, indent=2, ensure_ascii=False), encoding="utf-8")
    for o in out:
        print(o)


if __name__ == "__main__":
    main()
