"""Recuperacion: carga el modelo desde el Model Registry (sin reentrenar) y predice registros nuevos.

Uso: python -m src.infer [--alias candidate|optuna-candidate|iter1]
"""
import argparse

import mlflow
import pandas as pd

from src.config import ALIAS_CANDIDATE, INPUT_COLUMNS, REGISTERED_MODEL, REPORTS
from src.utils import write_json

NEW = [  # registros ficticios pero plausibles (incluye un tipo no visto y coordenadas faltantes)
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


def new_records() -> pd.DataFrame:
    df = pd.DataFrame(NEW)[INPUT_COLUMNS]
    for c in ("distancia_afectacion_m", "lon", "lat"):
        df[c] = df[c].astype(float)
    return df


def predict(alias=ALIAS_CANDIDATE, df=None):
    """Devuelve (uri, probabilidades sklearn, predicciones pyfunc) sin reentrenar."""
    uri = f"models:/{REGISTERED_MODEL}@{alias}"
    df = new_records() if df is None else df
    proba = mlflow.sklearn.load_model(uri).predict_proba(df)[:, 1]
    # misma entrada por la interfaz generica pyfunc (la que usaria un servidor de modelos)
    pyfunc_pred = mlflow.pyfunc.load_model(uri).predict(df)
    return uri, proba, pyfunc_pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", default=ALIAS_CANDIDATE, help="candidate | optuna-candidate | iter1")
    alias = ap.parse_args().alias
    uri, proba, pyfunc_pred = predict(alias)
    out = [{"entrada": rec, "prob_restringida": round(float(p), 4), "prediccion_umbral_0.5": int(y)}
           for rec, p, y in zip(NEW, proba, pyfunc_pred)]
    fname = "inference_example.json" if alias == ALIAS_CANDIDATE else f"inference_example_{alias}.json"
    write_json(REPORTS / fname, {"model_uri": uri, "resultados": out})
    for o in out:
        print(o["entrada"]["provincia"], o["entrada"]["tipo_de_evento"], o["prob_restringida"], o["prediccion_umbral_0.5"])


if __name__ == "__main__":
    main()
