"""Iteracion 1: entrena y registra en MLflow las 7 configuraciones candidatas (usa SOLO train y val).

Uso: python -m src.train
"""
import platform
import random
import time

import mlflow
import numpy as np
import skops.io as sio
import sklearn
from mlflow.models import infer_signature

from src.config import AUTHOR, COURSE, DATA_CSV, DATASET_TAG, EXPERIMENT, PRIMARY_METRIC, SEED
from src.data import load_data, temporal_split, xy
from src.evaluation import compute_metrics, log_eval_artifacts, predict_timed
from src.pipeline import COMPLEXITY, CONFIGS, build_pipeline
from src.utils import sha256_file


def main():
    random.seed(SEED); np.random.seed(SEED)
    data_sha = sha256_file(DATA_CSV)
    parts = temporal_split(load_data())
    X_tr, y_tr = xy(parts["train"])   # el test NO se usa en este script
    X_va, y_va = xy(parts["val"])
    mlflow.set_experiment(EXPERIMENT)
    ids = {}
    for name, family, params in CONFIGS:
        pipe = build_pipeline(family, layout="iter1", **params)
        with mlflow.start_run(run_name=name) as run:
            mlflow.set_tags({
                "dataset": DATASET_TAG,
                "author": AUTHOR, "course": COURSE, "split": "temporal train<=2025-12-31 | val 2026-H1",
                "stage": "candidate-training", "model_family": family,
                "primary_metric": PRIMARY_METRIC,
            })
            mlflow.log_params({
                "model_family": family, "seed": SEED, "data_sha256": data_sha,
                "n_train": len(y_tr), "n_val": len(y_va),
                "pos_train": int(y_tr.sum()), "pos_val": int(y_va.sum()),
                "python": platform.python_version(), "sklearn": sklearn.__version__,
                "complexity_rank": COMPLEXITY[family],
                **{f"clf__{k}": str(v) for k, v in params.items()},
            })
            t = time.perf_counter(); pipe.fit(X_tr, y_tr); fit_time = time.perf_counter() - t
            proba, pred_time = predict_timed(pipe, X_va)
            metrics = compute_metrics(y_va, proba, prefix="val_")
            metrics.update({"fit_time_s": fit_time, "predict_time_s": pred_time})
            mlflow.log_metrics(metrics)
            log_eval_artifacts(mlflow, y_va, proba, "val")
            sig = infer_signature(X_va, pipe.predict_proba(X_va)[:, 1])
            # skops (formato seguro, como en el laboratorio del docente): hay que declarar
            # como confiables los tipos propios (src.features.*) y los de numpy que skops no conoce.
            trusted = sio.get_untrusted_types(data=sio.dumps(pipe))
            mlflow.log_param("skops_trusted_types", ",".join(trusted))
            mlflow.sklearn.log_model(pipe, name="model", signature=sig,
                                     input_example=X_va.head(3),
                                     serialization_format="skops", skops_trusted_types=trusted)
            ids[name] = run.info.run_id
            print(f"{name:26s} run_id={run.info.run_id} val_AP={metrics['val_average_precision']:.3f} "
                  f"AUC={metrics['val_roc_auc']:.3f} fit={fit_time:.2f}s")
    print(f"{len(ids)} runs en '{EXPERIMENT}'; data_sha256={data_sha}")


if __name__ == "__main__":
    main()
