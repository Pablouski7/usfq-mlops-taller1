"""Exporta el modelo candidato + esquema + metadatos para FastAPI (semana 2)."""
import argparse
import json
import shutil
from datetime import datetime, timezone

import joblib
import matplotlib, mlflow, numpy, pandas, scipy, sklearn
from mlflow import MlflowClient

from src.config import (CAT_FEATURES, DATA_CSV, EXPORTS, INPUT_COLUMNS, NUM_FEATURES, REGISTERED_MODEL,
                        ROOT, SEED)
from src.data import load_data, temporal_split
from src.prepare_data import sha256_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", default="candidate", help="candidate (-> exports/) | optuna-candidate (-> exports/iter2/)")
    alias = ap.parse_args().alias
    URI = f"models:/{REGISTERED_MODEL}@{alias}"
    out = EXPORTS if alias == "candidate" else EXPORTS / "iter2"   # no se pisa lo de la iteracion 1
    out.mkdir(parents=True, exist_ok=True)
    client = MlflowClient()
    mv = client.get_model_version_by_alias(REGISTERED_MODEL, alias)
    run = client.get_run(mv.run_id)
    mdir = out / "mlflow_model"
    if mdir.exists():
        shutil.rmtree(mdir)
    mlflow.artifacts.download_artifacts(artifact_uri=URI, dst_path=str(mdir))
    pipe = mlflow.sklearn.load_model(URI)
    joblib.dump(pipe, out / "model.joblib")
    shutil.copy(ROOT / "src" / "features.py", out / "features.py")  # dependencia del pipeline

    train = temporal_split(load_data())["train"]
    cols = {"fecha_evento": {"dtype": "str", "formato": "YYYY-MM-DD", "nullable": False}}
    for c in CAT_FEATURES:
        cols[c] = {"dtype": "str", "nullable": False, "dominio_visto_en_train": sorted(train[c].unique().tolist()),
                   "nota": "categorias nuevas se agrupan como infrecuentes (handle_unknown)"}
    for c in NUM_FEATURES:
        s = train[c]
        cols[c] = {"dtype": "float64", "nullable": True, "min_train": float(s.min()),
                   "max_train": float(s.max()), "nota": "nulos se imputan con la mediana de train"}
    (out / "schema.json").write_text(json.dumps(
        {"input_columns": INPUT_COLUMNS, "columns": cols, "output": {"prob_restringida": "float64 en [0,1]"}},
        indent=2, ensure_ascii=False), encoding="utf-8")

    ex = train[INPUT_COLUMNS].head(2).astype(object).where(train[INPUT_COLUMNS].head(2).notna(), None)
    (out / "input_example.json").write_text(json.dumps(ex.to_dict(orient="records"), indent=2,
                                                          ensure_ascii=False), encoding="utf-8")
    test_m = {k: v for k, v in run.data.metrics.items() if k.startswith("test_")}
    val_m = {k: v for k, v in run.data.metrics.items() if k.startswith("val_")}
    meta = {
        "model_uri": URI, "registered_model": REGISTERED_MODEL, "model_version": mv.version,
        "run_id": mv.run_id, "run_name": run.info.run_name, "dataset_hash": sha256_file(DATA_CSV),
        "seed": SEED, "exported_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "params": {k: v for k, v in run.data.params.items() if k.startswith("clf__")},
        "val_metrics": val_m, "alias": alias, "cv_metrics": {k: v for k, v in run.data.metrics.items() if k.startswith("cv_")}, "test_metrics": test_m,
        "schema": {c: ("object" if v["dtype"] == "str" else v["dtype"]) for c, v in cols.items()},
        "libraries": {"python": __import__("platform").python_version(), "mlflow": mlflow.__version__,
                      "scikit-learn": sklearn.__version__, "pandas": pandas.__version__,
                      "numpy": numpy.__version__, "scipy": scipy.__version__,
                      "matplotlib": matplotlib.__version__, "joblib": joblib.__version__},
        "serialization": "skops (MLflow) + joblib",
        "note": "Cargar solo artefactos propios; requiere el modulo features.py (DateFeatures, log1p_nonneg).",
    }
    (out / "model_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("exportado:", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
