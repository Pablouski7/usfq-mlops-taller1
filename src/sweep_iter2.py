"""Iteracion 2: barrido corto de familias + ablacion de features con CV temporal (solo train+val).
Un run hijo por configuracion.

Uso: python -m src.sweep_iter2
"""
import json

import mlflow

from src.config import BASELINE_NAME, DATA_CSV, EXPERIMENT_ITER2
from src.cv import describe_folds
from src.iter2_common import evaluate_spec, log_cv_run, setup
from src.utils import sha256_file

BALANCED = "balanced"
BASELINE = {"family": "rf", "params": {"n_estimators": 200, "max_depth": 5, "min_samples_leaf": 3,
                                       "class_weight": "balanced_subsample"}}
FAMILIES = [  # hiperparametros por defecto razonables, una por familia/variante
    (BASELINE_NAME, BASELINE),
    ("logreg-l2-C1-balanced", {"family": "logreg", "params": {"penalty": "l2", "C": 1.0, "class_weight": BALANCED}}),
    ("logreg-l1-C0.3-balanced", {"family": "logreg", "params": {"penalty": "l1", "C": 0.3, "class_weight": BALANCED}}),
    ("logreg-enet-C0.3-l0.5-balanced", {"family": "logreg", "params": {"penalty": "elasticnet", "C": 0.3, "l1_ratio": 0.5, "class_weight": BALANCED}}),
    ("logreg-l2-C1-sinpeso", {"family": "logreg", "params": {"penalty": "l2", "C": 1.0, "class_weight": None}}),
    ("rf-n300-d8-msl3-balanced", {"family": "rf", "params": {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 3, "class_weight": "balanced_subsample"}}),
    ("et-n300-d8-msl3-balanced", {"family": "et", "params": {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 3, "class_weight": "balanced_subsample"}}),
    ("hgb-lr0.05-d3-l2_1-msl10-balanced", {"family": "hgb", "params": {"learning_rate": 0.05, "max_depth": 3, "max_iter": 150, "l2_regularization": 1.0, "min_samples_leaf": 10, "class_weight": BALANCED}}),
    ("svc-rbf-C1-balanced", {"family": "svc", "params": {"kernel": "rbf", "C": 1.0, "class_weight": BALANCED}}),
    ("knn-k15-distance", {"family": "knn", "params": {"n_neighbors": 15, "weights": "distance"}}),
    ("cal-rf-sigmoid-n200-d5", {"family": "cal_rf", "params": {"method": "sigmoid", "n_estimators": 200, "max_depth": 5, "min_samples_leaf": 3, "class_weight": "balanced_subsample"}}),
]
FEATURE_FLAGS = [("macro", {"macro": True}), ("region", {"region": True}), ("macro-x-lluvia", {"macro": True, "inter": True}),
                 ("dist-bins", {"dist_bins": True}), ("geo-cluster", {"geo": "cluster"}), ("geo-raw+cluster", {"geo": "both"}),
                 ("target-encoding", {"cat_enc": "te"})]


def main():
    df, X, y, splits = setup()
    folds = describe_folds(df, splits, y)
    print(json.dumps(folds, indent=1))
    assert all(f["pos_val"] > 0 for f in folds)
    mlflow.set_experiment(EXPERIMENT_ITER2)
    sha = sha256_file(DATA_CSV)
    rows = []
    with mlflow.start_run(run_name="barrido-familias-iter2") as parent:
        mlflow.set_tags({"iteration": "2", "stage": "sweep-parent"})
        mlflow.log_param("data_sha256", sha)
        mlflow.log_text(json.dumps(folds, indent=2), "cv_folds.json")
        pid = parent.info.run_id
        for name, spec in FAMILIES:
            res = evaluate_spec(spec, X, y, splits)
            rid = log_cv_run(name, spec, res, "baseline" if name == BASELINE_NAME else "sweep", parent_run_id=pid)
            rows.append((name, spec, res, rid))
            print(f"{name:36s} CV-AP={res['ap_mean']:.3f}±{res['ap_std']:.3f} AUC={res['auc_mean']:.3f} "
                  f"brier={res['brier_mean']:.3f} t={res['time_s']:.1f}s {rid}", flush=True)
        # ablacion de features sobre el baseline y las 2 mejores familias distintas (por CV-AP)
        fam_best = {}
        for name, spec, res, _ in sorted(rows, key=lambda r: -r[2]["ap_mean"]):
            fam_best.setdefault(spec["family"], (name, spec))
        targets = [(BASELINE_NAME, BASELINE)] + [v for v in list(fam_best.values())[:2] if v[0] != BASELINE_NAME]
        for tname, tspec in targets:
            for fname, feats in FEATURE_FLAGS:
                spec = {**tspec, "feats": feats}
                name = f"abl-{tname}+{fname}"
                res = evaluate_spec(spec, X, y, splits)
                rid = log_cv_run(name, spec, res, "ablation", {"ablation_base": tname, "ablation_flag": fname}, parent_run_id=pid)
                print(f"{name:60s} CV-AP={res['ap_mean']:.3f}±{res['ap_std']:.3f} AUC={res['auc_mean']:.3f} "
                      f"brier={res['brier_mean']:.3f} t={res['time_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
