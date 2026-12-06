"""Estudio Optuna (TPE, seed 42) sobre CV temporal de train+val. El test NO se usa aqui.

Uso: python -m src.optimize [--families svc,logreg,hgb] [--n-trials 120] [--timeout 1500]
Los trials se guardan en SQLite (reanudable) y despues se registran en MLflow como runs hijos.
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import optuna
import pandas as pd

from src.config import (DATA_CSV, EXPERIMENT_ITER2, FIGURES as FIG, N_TRIALS, OPTUNA_DIR, REPORTS, SEED,
                        STUDY_NAME, TIMEOUT_S)
from src.cv import describe_folds
from src.iter2_common import base_tags, cv_metrics, evaluate_spec, flat_params, setup
from src.utils import sha256_file


def suggest_spec(trial, families):
    fam = trial.suggest_categorical("family", families)
    cw = lambda opts: trial.suggest_categorical(f"{fam}_class_weight", opts)
    if fam == "rf":
        p = {"n_estimators": trial.suggest_int("rf_n_estimators", 100, 400, step=50),
             "max_depth": trial.suggest_int("rf_max_depth", 2, 12),
             "min_samples_leaf": trial.suggest_int("rf_min_samples_leaf", 1, 10),
             "max_features": trial.suggest_categorical("rf_max_features", ["sqrt", "log2", 0.5]),
             "class_weight": cw(["balanced_subsample", "balanced", None])}
    elif fam == "et":
        p = {"n_estimators": trial.suggest_int("et_n_estimators", 100, 400, step=50),
             "max_depth": trial.suggest_int("et_max_depth", 2, 12),
             "min_samples_leaf": trial.suggest_int("et_min_samples_leaf", 1, 10),
             "max_features": trial.suggest_categorical("et_max_features", ["sqrt", "log2", 0.5]),
             "class_weight": cw(["balanced_subsample", "balanced", None])}
    elif fam == "hgb":
        p = {"learning_rate": trial.suggest_float("hgb_learning_rate", 0.01, 0.3, log=True),
             "max_depth": trial.suggest_int("hgb_max_depth", 2, 5),
             "max_iter": trial.suggest_int("hgb_max_iter", 50, 300, step=25),
             "min_samples_leaf": trial.suggest_int("hgb_min_samples_leaf", 5, 40),
             "l2_regularization": trial.suggest_float("hgb_l2", 1e-3, 10.0, log=True),
             "class_weight": cw(["balanced", None])}
    elif fam == "logreg":
        pen = trial.suggest_categorical("logreg_penalty", ["l1", "l2", "elasticnet"])
        p = {"penalty": pen, "C": trial.suggest_float("logreg_C", 1e-3, 10.0, log=True),
             "class_weight": cw(["balanced", None])}
        if pen == "elasticnet":
            p["l1_ratio"] = trial.suggest_float("logreg_l1_ratio", 0.1, 0.9)
    elif fam == "svc":
        kernel = trial.suggest_categorical("svc_kernel", ["rbf", "linear"])
        p = {"kernel": kernel, "C": trial.suggest_float("svc_C", 1e-2, 100.0, log=True),
             "class_weight": cw(["balanced", None])}
        if kernel == "rbf":
            p["gamma"] = trial.suggest_float("svc_gamma", 1e-3, 1.0, log=True)
    elif fam == "knn":
        p = {"n_neighbors": trial.suggest_int("knn_k", 3, 40),
             "weights": trial.suggest_categorical("knn_weights", ["uniform", "distance"])}
    else:
        raise ValueError(fam)
    feats = {"macro": trial.suggest_categorical("f_macro", [False, True]),
             "region": trial.suggest_categorical("f_region", [False, True]),
             "inter": trial.suggest_categorical("f_inter", [False, True]),
             "dist_bins": trial.suggest_categorical("f_dist_bins", [False, True]),
             "geo": trial.suggest_categorical("f_geo", ["raw", "cluster", "both"]),
             "cat_enc": trial.suggest_categorical("f_cat_enc", ["ohe", "te"])}
    if feats["geo"] != "raw":
        feats["n_clusters"] = trial.suggest_int("f_n_clusters", 3, 10)
    if feats["inter"]:
        feats["macro"] = True  # la interaccion usa macro_tipo
    return {"family": fam, "params": p, "feats": feats}


def make_objective(X, y, splits, families):
    def objective(trial):
        spec = suggest_spec(trial, families)
        res = evaluate_spec(spec, X, y, splits)
        trial.set_user_attr("spec", json.dumps(spec, default=str))
        trial.set_user_attr("ap_std", res["ap_std"])
        trial.set_user_attr("ap_folds", res["ap_folds"])
        trial.set_user_attr("roc_auc_mean", res["auc_mean"])
        trial.set_user_attr("brier_mean", res["brier_mean"])
        trial.set_user_attr("time_s", res["time_s"])
        return res["ap_mean"]
    return objective


def log_study(study, folds):
    mlflow.set_experiment(EXPERIMENT_ITER2)
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    best = study.best_trial
    with mlflow.start_run(run_name=f"estudio-{STUDY_NAME}") as parent:
        mlflow.set_tags(base_tags("optuna-study", {"sampler": "TPESampler(seed=42)", "pruner": "ninguno",
                                                     "study_name": STUDY_NAME}))
        mlflow.log_params({"n_trials": len(study.trials), "n_complete": len(done), "seed": SEED,
                           "data_sha256": sha256_file(DATA_CSV), "storage": "sqlite:///optuna/study.db",
                           "best_trial": best.number})
        mlflow.log_metrics({"best_cv_ap_mean": best.value, "best_cv_ap_std": best.user_attrs["ap_std"]})
        mlflow.log_text(json.dumps(folds, indent=2), "cv_folds.json")
        mlflow.log_text(best.user_attrs["spec"], "best_spec.json")
        pid = parent.info.run_id
        for t in done:
            spec = json.loads(t.user_attrs["spec"])
            with mlflow.start_run(run_name=f"trial-{t.number:03d}-{spec['family']}", nested=True):
                mlflow.set_tags(base_tags("optuna-trial", {"model_family": spec["family"], "trial_number": str(t.number)}))
                mlflow.log_params(flat_params(spec))
                mlflow.log_metrics(cv_metrics({"ap_mean": t.value, "ap_std": t.user_attrs["ap_std"],
                                               "auc_mean": t.user_attrs["roc_auc_mean"], "brier_mean": t.user_attrs["brier_mean"],
                                               "time_s": t.user_attrs["time_s"], "ap_folds": t.user_attrs["ap_folds"]}))
        # Figuras: historial, importancia de hiperparametros, mejor CV por familia
        FIG.mkdir(parents=True, exist_ok=True)
        from optuna.visualization.matplotlib import plot_optimization_history, plot_param_importances
        plot_optimization_history(study); plt.gcf().tight_layout()
        plt.savefig(FIG / "optuna_history.png", dpi=130); plt.close("all")
        imp = None
        try:
            plot_param_importances(study); plt.gcf().tight_layout()
            plt.savefig(FIG / "optuna_param_importances.png", dpi=130); plt.close("all")
            imp = optuna.importance.get_param_importances(study)
        except Exception as e:  # pragma: no cover
            print("importancias no disponibles:", e)
        df = pd.DataFrame([{"trial": t.number, "family": json.loads(t.user_attrs["spec"])["family"], "ap": t.value,
                            "std": t.user_attrs["ap_std"]} for t in done])
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for fam, g in df.groupby("family"):
            ax.scatter(g["trial"], g["ap"], s=14, label=fam)
        ax.plot(df["trial"], df["ap"].cummax(), c="k", lw=1, label="mejor hasta ahora")
        ax.set_xlabel("trial"); ax.set_ylabel("CV-AP medio"); ax.legend(fontsize=7); ax.set_title("Trials por familia")
        fig.tight_layout(); fig.savefig(FIG / "optuna_trials_por_familia.png", dpi=130); plt.close(fig)
        for f in ("optuna_history.png", "optuna_param_importances.png", "optuna_trials_por_familia.png"):
            if (FIG / f).exists():
                mlflow.log_artifact(str(FIG / f), "figuras")
        if imp:
            mlflow.log_text(json.dumps(imp, indent=2), "param_importances.json")
        (REPORTS / "optuna_summary.json").write_text(json.dumps({
            "run_id": pid, "best_trial": best.number, "best_cv_ap_mean": best.value,
            "best_cv_ap_std": best.user_attrs["ap_std"], "best_spec": json.loads(best.user_attrs["spec"]),
            "best_per_family": df.sort_values("ap", ascending=False).groupby("family").head(1).to_dict("records"),
            "importances": imp}, indent=2, default=str), encoding="utf-8")
        return pid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="svc,logreg,hgb")
    ap.add_argument("--n-trials", type=int, default=N_TRIALS)
    ap.add_argument("--timeout", type=int, default=TIMEOUT_S)
    a = ap.parse_args()
    fams = a.families.split(",")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OPTUNA_DIR.mkdir(parents=True, exist_ok=True)
    df, X, y, splits = setup()
    folds = describe_folds(df, splits, y)
    study = optuna.create_study(study_name=STUDY_NAME, storage=f"sqlite:///{OPTUNA_DIR}/study.db",
                                direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED),
                                load_if_exists=True)
    remaining = max(0, a.n_trials - len(study.trials))
    t0 = time.perf_counter()
    study.optimize(make_objective(X, y, splits, fams), n_trials=remaining, timeout=a.timeout)
    print(f"trials={len(study.trials)} (nuevos {remaining}) en {time.perf_counter() - t0:.0f}s; "
          f"mejor CV-AP={study.best_value:.4f}±{study.best_trial.user_attrs['ap_std']:.4f} trial {study.best_trial.number}")
    pid = log_study(study, folds)
    print("run padre:", pid)
    print(json.dumps(json.loads(study.best_trial.user_attrs["spec"]), indent=1))


if __name__ == "__main__":
    main()
