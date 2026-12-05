"""Carga el modelo desde el Model Registry (sin reentrenar) y predice registros nuevos."""
import argparse
import json

import mlflow
import pandas as pd

from src.config import INPUT_COLUMNS, REGISTERED_MODEL, REPORTS

DEFAULT_ALIAS = "candidate"  # iteracion 1; usar --alias para otro
URI = f"models:/{REGISTERED_MODEL}@{DEFAULT_ALIAS}"

NEW = [  # registros ficticios pero plausibles
    {"fecha_evento": "2026-12-10", "zonal": "7", "provincia": "LOJA", "tipo_de_evento": "DERRUMBE",
     "distancia_afectacion_m": 120.0, "lon": -79.20, "lat": -4.00},
    {"fecha_evento": "2027-02-18", "zonal": "4", "provincia": "MANABÍ", "tipo_de_evento": "COLAPSO DE PUENTE",
     "distancia_afectacion_m": 35.0, "lon": -80.45, "lat": -0.95},
    {"fecha_evento": "2027-03-05", "zonal": "6", "provincia": "MORONA SANTIAGO", "tipo_de_evento": "SOCAVACIÓN",
     "distancia_afectacion_m": None, "lon": -78.12, "lat": -2.31},
    {"fecha_evento": "2027-07-21", "zonal": "3", "provincia": "PASTAZA", "tipo_de_evento": "TIPO NUEVO NO VISTO",
     "distancia_afectacion_m": 15.0, "lon": None, "lat": None},
    {"fecha_evento": "2027-01-12", "zonal": "2", "provincia": "NAPO", "tipo_de_evento": "ALUVIÓN",
     "distancia_afectacion_m": 600.0, "lon": -77.94, "lat": -0.45},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", default=DEFAULT_ALIAS, help="alias del registro: candidate | optuna-candidate | iter1")
    alias = ap.parse_args().alias
    URI = f"models:/{REGISTERED_MODEL}@{alias}"
    df = pd.DataFrame(NEW)[INPUT_COLUMNS]
    df["distancia_afectacion_m"] = df["distancia_afectacion_m"].astype(float)
    model = mlflow.sklearn.load_model(URI)
    proba = model.predict_proba(df)[:, 1]
    # misma salida por la interfaz generica pyfunc (la que usaria un servidor de modelos)
    pyfunc_pred = mlflow.pyfunc.load_model(URI).predict(df)
    out = []
    for rec, p, y in zip(NEW, proba, pyfunc_pred):
        out.append({"entrada": rec, "prob_restringida": round(float(p), 4), "prediccion_umbral_0.5": int(y)})
    REPORTS.mkdir(exist_ok=True)
    fname = "inference_example.json" if alias == DEFAULT_ALIAS else f"inference_example_{alias}.json"
    (REPORTS / fname).write_text(
        json.dumps({"model_uri": URI, "resultados": out}, indent=2, ensure_ascii=False), encoding="utf-8")
    for o in out:
        print(o["entrada"]["provincia"], o["entrada"]["tipo_de_evento"], o["prob_restringida"], o["prediccion_umbral_0.5"])


if __name__ == "__main__":
    main()
