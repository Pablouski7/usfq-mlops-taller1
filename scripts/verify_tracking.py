#!/usr/bin/env python3
"""Comprueba un servidor MLflow restaurado, no necesita acceso a Pandora ni reentrena."""
import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from src.config import EXPERIMENT_PANEL, REGISTERED_PANEL
from src.panel import FEATURES_MAIN
from src.panel_models import to_float
from src.panel_serving import positive_probability

EXPERIMENTS = ("taller1-mit-eventos-adversos", "taller1-optuna", EXPERIMENT_PANEL)
ALIASES = {
    "mit-circulacion-restringida": ("candidate", "iter1", "optuna-candidate"),
    REGISTERED_PANEL: ("candidate",),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-uri", required=True)
    parser.add_argument("--panel-export", type=Path, required=True)
    args = parser.parse_args()
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_registry_uri(args.tracking_uri)
    client = MlflowClient()
    seen = set()
    for name in EXPERIMENTS:
        exp = client.get_experiment_by_name(name)
        if exp is None:
            raise ValueError(f"Falta el experimento {name}")
        runs = mlflow.search_runs([exp.experiment_id], output_format="list")
        if not runs:
            raise ValueError(f"No hay runs en {name}")
        print(f"{name}: {len(runs)} runs")
    for name, aliases in ALIASES.items():
        for alias in aliases:
            mv = client.get_model_version_by_alias(name, alias)
            key = (name, mv.version)
            if key not in seen:
                mlflow.sklearn.load_model(f"models:/{name}/{mv.version}")
                seen.add(key)
            print(f"{name}@{alias} -> v{mv.version}")
    folder = args.panel_export
    meta = json.loads((folder / "metadata.json").read_text())
    if client.get_model_version_by_alias(REGISTERED_PANEL, "candidate").version != str(meta["model_version"]):
        raise ValueError("El alias restaurado no corresponde al artefacto exportado")
    evaluation = client.get_run(meta["evaluation_run_id"])
    if evaluation.data.tags.get("stage") != "final-test-once":
        raise ValueError("Falta la evaluación original del modelo")
    X = to_float(pd.DataFrame(json.loads((folder / "input_example.json").read_text())), FEATURES_MAIN)
    native = mlflow.sklearn.load_model(str(folder / "mlflow_model"))
    remote = mlflow.pyfunc.load_model(f"models:/{REGISTERED_PANEL}@candidate")
    actual = positive_probability(remote.predict(X))
    expected = native.predict_proba(X)[:, 1]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    local = mlflow.pyfunc.load_model(str(folder / "mlflow_model"))
    np.testing.assert_allclose(positive_probability(local.predict(X)), expected, rtol=0, atol=1e-12)
    print(f"Paridad pyfunc local y restaurado: {len(X)} filas, tolerancia 1e-12")


if __name__ == "__main__":
    main()
