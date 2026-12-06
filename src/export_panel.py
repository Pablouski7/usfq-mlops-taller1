"""Exporta el modelo del panel (alias `candidate`) para FastAPI (semana 2): exports/panel/."""
import json
import platform
import shutil
from datetime import datetime, timezone

import joblib
import matplotlib, mlflow, numpy, pandas, scipy, sklearn
from mlflow import MlflowClient

from src.config import EXPORTS, REGISTERED_PANEL, ROOT, SEED
from src.panel import CAT, FEATURES_MAIN, load_panel
from src.panel_train import data_hashes


def main():
    out = EXPORTS / "panel"
    out.mkdir(parents=True, exist_ok=True)
    URI = f"models:/{REGISTERED_PANEL}@candidate"
    client = MlflowClient()
    mv = client.get_model_version_by_alias(REGISTERED_PANEL, "candidate")
    run = client.get_run(mv.run_id)
    evaluation_run_id = mv.tags.get("evaluation_run_id", mv.run_id)
    evaluation = client.get_run(evaluation_run_id)
    mdir = out / "mlflow_model"
    if mdir.exists():
        shutil.rmtree(mdir)
    mlflow.artifacts.download_artifacts(artifact_uri=URI, dst_path=str(mdir))
    pipe = mlflow.sklearn.load_model(URI)
    joblib.dump(pipe, out / "model.joblib")
    shutil.copy(ROOT / "src" / "panel.py", out / "panel.py")   # construccion de features (documentacion/uso)

    panel, _ = load_panel(ROOT)
    trva = panel[panel["particion"].isin(["train", "val"])]
    cols = {}
    for c in FEATURES_MAIN:
        if c in CAT:
            cols[c] = {"dtype": "str", "nullable": False, "dominio_visto_en_fit": sorted(trva[c].unique().tolist()),
                       "nota": "categorias nuevas se ignoran (handle_unknown=ignore)"}
        else:
            s = trva[c]
            cols[c] = {"dtype": "float64", "nullable": True, "min_fit": float(s.min()), "max_fit": float(s.max()),
                       "nota": "nulos se imputan con la mediana de fit"}
    (out / "schema.json").write_text(json.dumps(
        {"input_columns": FEATURES_MAIN, "columns": cols,
         "granularidad": "una fila por canton y semana ISO; todos los features usan solo informacion hasta t-1",
         "output": {"prob_afectacion_vial": "float64 en [0,1]: P(>=1 evento SGR con via afectada o evento MIT en la semana t)",
                    "mlflow_pyfunc": {"dtype": "float64", "shape": [-1, 2], "columns": ["P(0)", "P(1)"]}}},
        indent=2, ensure_ascii=False), encoding="utf-8")
    nxt = panel[panel["particion"] == "futuro"][FEATURES_MAIN].head(2)
    ex = nxt.astype(object).where(nxt.notna(), None)
    (out / "input_example.json").write_text(json.dumps(ex.to_dict(orient="records"), indent=2, ensure_ascii=False),
                                            encoding="utf-8")
    meta = {
        "model_uri": URI, "registered_model": REGISTERED_PANEL, "model_version": mv.version, "alias": "candidate",
        "run_id": mv.run_id, "run_name": run.info.run_name, "seed": SEED,
        "evaluation_run_id": evaluation_run_id,
        "evaluated_model_version": mv.tags.get("evaluated_model_version", mv.tags.get("source_model_version", mv.version)),
        "datasets_sha256": data_hashes(), "exported_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "params": {k: v for k, v in evaluation.data.params.items() if k.startswith("clf__")},
        "fitted_on": evaluation.data.params.get("fitted_on"),
        "test_metrics": {k: v for k, v in evaluation.data.metrics.items() if k.startswith("test_") and "region" not in k},
        "libraries": {"python": platform.python_version(), "mlflow": mlflow.__version__, "scikit-learn": sklearn.__version__,
                      "pandas": pandas.__version__, "numpy": numpy.__version__, "scipy": scipy.__version__,
                      "matplotlib": matplotlib.__version__, "joblib": joblib.__version__},
        "serialization": "skops (MLflow) + joblib",
        "uso": "Estimar P(afectacion vial) por canton para la semana siguiente; ejercicio de MLOps, no herramienta operativa.",
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("exportado:", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
