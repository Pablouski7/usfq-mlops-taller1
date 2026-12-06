#!/usr/bin/env python3
"""Deja en una copia restaurada del tracking SOLO los experimentos y el modelo del Taller 1.

El servidor MLflow de Pandora es compartido (tiene un experimento de prueba de infraestructura y otros
trabajos). Este script trabaja sobre una COPIA ya extraida (`<dir>/mlflow.db` + `<dir>/artifacts/`):
borra los experimentos y modelos registrados ajenos (y un alias redundante), los purga con `mlflow gc` y compacta la BD.

Uso: python -m scripts.filter_tracking <dir_tracking>
"""
import argparse
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from mlflow import MlflowClient

KEEP_EXPERIMENTS = {"Default", "taller1-mit-eventos-adversos", "taller1-optuna"}
KEEP_MODELS = {"mit-circulacion-restringida"}
DROP_ALIASES = {("mit-circulacion-restringida", "iter1")}   # redundante: apuntaba a la misma version que candidate


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tracking_dir", type=Path)
    d = ap.parse_args().tracking_dir.resolve()
    db, art = d / "mlflow.db", d / "artifacts"
    assert db.exists() and art.is_dir(), f"no es un tracking extraido: {d}"
    backend = f"sqlite:///{db}"
    port = free_port()
    uri = f"http://127.0.0.1:{port}"
    env = {**os.environ, "MLFLOW_DISABLE_AGENT_HINT": "1"}
    mlflow_bin = str(Path(sys.executable).with_name("mlflow"))
    srv = subprocess.Popen([mlflow_bin, "server", "--host", "127.0.0.1", "--port", str(port), "--workers", "1",
                            "--backend-store-uri", backend, "--serve-artifacts", "--artifacts-destination", str(art)],
                           env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        client = MlflowClient(tracking_uri=uri, registry_uri=uri)
        for _ in range(60):
            try:
                client.search_experiments(); break
            except Exception:
                time.sleep(1)
        for rm in client.search_registered_models():
            if rm.name not in KEEP_MODELS:
                client.delete_registered_model(rm.name); print("modelo eliminado:", rm.name)
        for name, alias in DROP_ALIASES:
            try:
                client.delete_registered_model_alias(name, alias); print("alias eliminado:", f"{name}@{alias}")
            except Exception:
                pass
        drop = [e for e in client.search_experiments(view_type=3) if e.name not in KEEP_EXPERIMENTS]
        for e in drop:
            if e.lifecycle_stage == "active":
                client.delete_experiment(e.experiment_id)
            print("experimento eliminado:", e.experiment_id, e.name)
        if drop:
            ids = ",".join(e.experiment_id for e in drop)
            subprocess.run([mlflow_bin, "gc", "--backend-store-uri", backend, "--experiment-ids", ids],
                           env={**env, "MLFLOW_TRACKING_URI": uri}, check=True)
            for e in drop:
                shutil.rmtree(art / e.experiment_id, ignore_errors=True)
    finally:
        srv.terminate(); srv.wait(timeout=30)
    con = sqlite3.connect(db)
    assert con.execute("pragma integrity_check").fetchone()[0] == "ok"
    con.execute("vacuum")
    for row in con.execute("select e.name, count(r.run_uuid) from experiments e left join runs r "
                           "on r.experiment_id = e.experiment_id group by e.experiment_id"):
        print("queda:", *row)
    con.close()


if __name__ == "__main__":
    main()
