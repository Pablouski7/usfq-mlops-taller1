"""Pruebas de integridad de la entrega: hash publicado, criterio de seleccion y contrato exportado."""
import json

import pandas as pd

from src.compare_select import select
import joblib
import numpy as np

from src.config import DATA_CSV, DATA_SHA256, INPUT_COLUMNS, ROOT
from src.data import load_data, temporal_split, xy
from src.pipeline import CONFIGS, build_pipeline
from src.infer import new_records
from src.utils import sha256_file


def test_hash_del_csv_coincide_con_el_publicado():
    assert sha256_file(DATA_CSV) == DATA_SHA256


def test_seleccion_prefiere_el_mas_simple_dentro_de_la_banda():
    df = pd.DataFrame({"runName": ["rf", "logreg", "hgb"], "run_id": ["a", "b", "c"],
                       "val_average_precision": [0.400, 0.395, 0.300],
                       "complexity_rank": [3, 1, 2], "fit_time_s": [1.0, 0.1, 0.2]})
    row, band = select(df, tolerance=0.01)
    assert row["runName"] == "logreg" and len(band) == 2
    row, band = select(df, tolerance=0.001)
    assert row["runName"] == "rf" and len(band) == 1


def test_registros_nuevos_respetan_el_esquema_de_entrada():
    df = new_records()
    assert list(df.columns) == INPUT_COLUMNS
    assert all(df[c].dtype == "float64" for c in ("distancia_afectacion_m", "lon", "lat"))


def test_exportacion_versionada_es_coherente():
    # evidencia versionada (no TALLER1_OUT): siempre bajo la raiz del repo
    for d in (ROOT / "exports", ROOT / "exports" / "alternativo"):
        schema = json.loads((d / "schema.json").read_text(encoding="utf-8"))
        meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
        assert schema["input_columns"] == INPUT_COLUMNS
        assert meta["dataset_hash"] == DATA_SHA256
        assert (d / "mlflow_model" / "MLmodel").exists() and (d / "model.joblib").exists()


def test_reentrenar_el_candidato_v1_reproduce_el_modelo_exportado():
    """Mismo codigo + mismos datos + misma semilla => mismas probabilidades que el modelo v1 de Pandora."""
    parts = temporal_split(load_data())
    X_tr, y_tr = xy(parts["train"])
    X_va, _ = xy(parts["val"])
    name, fam, params = next(c for c in CONFIGS if c[0] == "rf-n200-d5-balanced")
    refit = build_pipeline(fam, layout="base", **params).fit(X_tr, y_tr)
    exported = joblib.load(ROOT / "exports" / "model.joblib")
    np.testing.assert_allclose(refit.predict_proba(X_va), exported.predict_proba(X_va), rtol=0, atol=1e-12)
