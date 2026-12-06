#!/usr/bin/env python3
"""Comprueba un servidor MLflow restaurado desde el paquete de tracking (no necesita Pandora ni reentrena).

Verifica: los dos experimentos y su numero de runs, los runs de la comparacion base con hash, semilla, firma,
ejemplo de entrada y artefactos de evaluacion, los aliases del modelo registrado y la paridad de probabilidades
entre el modelo del registro y el exportado en exports/ (y exports/alternativo/).

Uso (desde la raiz del repo): python -m scripts.verify_tracking --tracking-uri http://127.0.0.1:5000
"""
import argparse
import json

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from src.config import (ALIAS_ALT, ALIAS_CANDIDATE, DATA_SHA256, EXPERIMENT, EXPERIMENT_SEARCH,
                        INPUT_COLUMNS, REGISTERED_MODEL, ROOT)

EXPECTED_ALIASES = {ALIAS_CANDIDATE: "1", ALIAS_ALT: "2"}
EXPORT_DIRS = {ALIAS_CANDIDATE: ROOT / "exports", ALIAS_ALT: ROOT / "exports" / "alternativo"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tracking-uri", required=True)
    args = ap.parse_args()
    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient()

    for name in (EXPERIMENT, EXPERIMENT_SEARCH):
        exp = client.get_experiment_by_name(name)
        assert exp is not None, f"falta el experimento {name}"
        runs = mlflow.search_runs([exp.experiment_id])
        print(f"{name}: {len(runs)} runs")

    exp1 = client.get_experiment_by_name(EXPERIMENT)
    train_runs = client.search_runs([exp1.experiment_id], "tags.stage = 'candidate-training'")
    assert len(train_runs) >= 6, "la rubrica exige al menos 6 runs"
    for r in train_runs:
        assert r.data.params["data_sha256"] == DATA_SHA256 and r.data.params["seed"] == "42"
        arts = {a.path for a in client.list_artifacts(r.info.run_id, "evaluacion")}
        assert {"evaluacion/confusion_matrix_val.png", "evaluacion/pr_curve_val.png"} <= arts, arts
        info = mlflow.models.get_model_info(f"runs:/{r.info.run_id}/model")
        assert info.signature is not None and info.saved_input_example_info is not None
    print(f"{len(train_runs)} runs de la comparacion base con hash, semilla, firma, input_example y artefactos")

    for alias, version in EXPECTED_ALIASES.items():
        mv = client.get_model_version_by_alias(REGISTERED_MODEL, alias)
        assert str(mv.version) == version, (alias, mv.version)
        print(f"{REGISTERED_MODEL}@{alias} -> v{mv.version}")

    for alias, folder in EXPORT_DIRS.items():
        X = pd.DataFrame(json.loads((folder / "input_example.json").read_text(encoding="utf-8")))[INPUT_COLUMNS]
        for c in ("distancia_afectacion_m", "lon", "lat"):
            X[c] = X[c].astype(float)
        remote = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL}@{alias}").predict_proba(X)[:, 1]
        local = mlflow.sklearn.load_model(str(folder / "mlflow_model")).predict_proba(X)[:, 1]
        np.testing.assert_allclose(remote, local, rtol=0, atol=1e-12)
        print(f"paridad registro vs {folder.relative_to(ROOT)}/mlflow_model ({alias}): {len(X)} filas, tol 1e-12")
    print("OK")


if __name__ == "__main__":
    main()
