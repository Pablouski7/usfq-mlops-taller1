"""Exporta el modelo registrado + esquema + metadatos para el servicio FastAPI (semana 2).

Uso: python -m src.export [--alias candidate|optuna-candidate]
`candidate` escribe en exports/ (el modelo seleccionado); `optuna-candidate`, en exports/alternativo/.
"""
import argparse
import platform
import shutil
from datetime import datetime, timezone

import joblib
import matplotlib
import mlflow
import numpy
import pandas
import scipy
import sklearn
import skops
from mlflow import MlflowClient

from src.config import (ALIAS_CANDIDATE, CAT_FEATURES, DATA_CSV, EXPORTS, EXPORTS_ALT, INPUT_COLUMNS,
                        NUM_FEATURES, REGISTERED_MODEL, ROOT, SEED)
from src.data import load_data, temporal_split
from src.utils import sha256_file, write_json


def build_schema(train):
    cols = {"fecha_evento": {"dtype": "str", "formato": "YYYY-MM-DD", "nullable": False}}
    for c in CAT_FEATURES:
        cols[c] = {"dtype": "str", "nullable": False, "dominio_visto_en_train": sorted(train[c].unique().tolist()),
                   "nota": "categorias nuevas se agrupan como infrecuentes (handle_unknown)"}
    for c in NUM_FEATURES:
        s = train[c]
        cols[c] = {"dtype": "float64", "nullable": True, "min_train": float(s.min()),
                   "max_train": float(s.max()), "nota": "nulos se imputan con la mediana de train"}
    return cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", default=ALIAS_CANDIDATE, help="candidate (-> exports/) | optuna-candidate (-> exports/alternativo/)")
    alias = ap.parse_args().alias
    uri = f"models:/{REGISTERED_MODEL}@{alias}"
    out = EXPORTS if alias == ALIAS_CANDIDATE else EXPORTS_ALT   # no se pisa el modelo seleccionado
    out.mkdir(parents=True, exist_ok=True)

    client = MlflowClient()
    mv = client.get_model_version_by_alias(REGISTERED_MODEL, alias)
    run = client.get_run(mv.run_id)
    mdir = out / "mlflow_model"
    if mdir.exists():
        shutil.rmtree(mdir)
    mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=str(mdir))
    joblib.dump(mlflow.sklearn.load_model(uri), out / "model.joblib")
    shutil.copy(ROOT / "src" / "features.py", out / "features.py")  # dependencia del pipeline

    train = temporal_split(load_data())["train"]
    cols = build_schema(train)
    write_json(out / "schema.json", {"input_columns": INPUT_COLUMNS, "columns": cols,
                                     "output": {"prob_restringida": "float64 en [0,1]"}})
    head = train[INPUT_COLUMNS].head(2)
    write_json(out / "input_example.json", head.astype(object).where(head.notna(), None).to_dict(orient="records"))

    metrics = run.data.metrics
    meta = {
        "model_uri": uri, "registered_model": REGISTERED_MODEL, "model_version": str(mv.version), "alias": alias,
        "run_id": mv.run_id, "run_name": run.info.run_name, "dataset_hash": sha256_file(DATA_CSV),
        "seed": SEED, "exported_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "params": {k: v for k, v in run.data.params.items() if k.startswith("clf__")},
        "val_metrics": {k: v for k, v in metrics.items() if k.startswith("val_")},
        "cv_metrics": {k: v for k, v in metrics.items() if k.startswith("cv_")},
        "test_metrics": {k: v for k, v in metrics.items() if k.startswith("test_")},
        "schema": {c: ("object" if v["dtype"] == "str" else v["dtype"]) for c, v in cols.items()},
        "libraries": {"python": platform.python_version(), "mlflow": mlflow.__version__,
                      "scikit-learn": sklearn.__version__, "pandas": pandas.__version__,
                      "numpy": numpy.__version__, "scipy": scipy.__version__, "skops": skops.__version__,
                      "matplotlib": matplotlib.__version__, "joblib": joblib.__version__},
        "serialization": "skops (MLflow) + joblib",
        "note": "Cargar solo artefactos propios; requiere el modulo features.py (DateFeatures, log1p_nonneg).",
    }
    write_json(out / "model_metadata.json", meta)
    write_json(out / "metadata.json", meta)
    print("exportado:", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
