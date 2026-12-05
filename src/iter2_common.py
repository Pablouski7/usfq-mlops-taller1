"""Utilidades de la iteracion 2: especificaciones de modelo, CV y registro de runs en MLflow."""
import platform

import mlflow
import numpy as np
import sklearn

from src.config import AUTHOR, COURSE, DATA_CSV, EXPERIMENT_ITER2, ITERATION, SEED
from src.cv import cv_evaluate, describe_folds, temporal_cv_splits
from src.data import load_trainval, xy
from src.pipeline import COMPLEXITY, DEFAULT_FEATS, build_pipeline
from src.prepare_data import sha256_file


def setup():
    """Devuelve (df_trainval, X, y, splits). Solo fechas <= VAL_END."""
    df = load_trainval()
    X, y = xy(df)
    splits = temporal_cv_splits(df["fecha_evento"].to_numpy())
    return df, X, y, splits


def make_factory(spec):
    return lambda: build_pipeline(spec["family"], spec.get("feats"), **spec["params"])


def flat_params(spec):
    feats = {**DEFAULT_FEATS, **(spec.get("feats") or {})}
    out = {"model_family": spec["family"], "complexity_rank": COMPLEXITY[spec["family"]]}
    out.update({f"clf__{k}": str(v) for k, v in spec["params"].items()})
    out.update({f"feat__{k}": str(v) for k, v in feats.items()})
    return out


def cv_metrics(res):
    m = {"cv_ap_mean": res["ap_mean"], "cv_ap_std": res["ap_std"], "cv_roc_auc_mean": res["auc_mean"],
         "cv_brier_mean": res["brier_mean"], "cv_time_s": res["time_s"]}
    m.update({f"cv_ap_fold{i + 1}": v for i, v in enumerate(res["ap_folds"])})
    return m


def base_tags(stage, extra=None):
    t = {"iteration": ITERATION, "stage": stage, "author": AUTHOR, "course": COURSE,
         "split": "CV temporal ventana creciente sobre train+val (<=2026-06-30); test NO usado"}
    t.update(extra or {})
    return t


def log_cv_run(run_name, spec, res, stage, tags=None, parent_run_id=None):
    nested = parent_run_id is not None
    with mlflow.start_run(run_name=run_name, nested=nested) as run:
        mlflow.set_tags(base_tags(stage, {"model_family": spec["family"], **(tags or {})}))
        mlflow.log_params({"seed": SEED, "python": platform.python_version(), "sklearn": sklearn.__version__,
                           **flat_params(spec)})
        mlflow.log_metrics(cv_metrics(res))
        return run.info.run_id


def evaluate_spec(spec, X, y, splits):
    return cv_evaluate(make_factory(spec), X, y, splits)
