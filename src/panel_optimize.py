"""Optuna (TPE, semilla 42) sobre la familia del incumbente del panel, con CV temporal de train+val.

El criterio esta fijado en src/config.py ANTES de buscar. El test NO se usa aqui.
Uso: python -m src.panel_optimize
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import optuna
import pandas as pd

from src.config import (EXPERIMENT_PANEL, OPTUNA_DIR, PANEL_CV_SPLITS, PANEL_OPTUNA_TIMEOUT_S,
                        PANEL_OPTUNA_TRIALS, PANEL_STUDY, REPORTS, ROOT, SEED)
from src.panel import FEATURES_MAIN, load_panel
from src.panel_models import build_panel_pipeline, panel_cv, panel_cv_splits
from src.panel_train import tags


def incumbent(sweep):
    """Regla 0-1 del criterio: validos = AP val > ambas lineas base; incumbente = mayor CV-AP."""
    b = sweep[sweep["etapa"] == "baseline"]["val_ap"].max()
    cand = sweep[(sweep["etapa"] == "candidate") & (sweep["val_ap"] > b)]
    return cand.sort_values("cv_ap_mean", ascending=False).iloc[0], float(b)


def suggest(trial, fam):
    if fam == "rf":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
                "max_depth": trial.suggest_int("max_depth", 3, 14),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
                "class_weight": trial.suggest_categorical("class_weight", ["balanced_subsample", None])}
    if fam == "hgb":
        return {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "max_depth": trial.suggest_int("max_depth", 2, 6),
                "max_iter": trial.suggest_int("max_iter", 50, 300, step=25),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 100),
                "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10.0, log=True)}
    return {"C": trial.suggest_float("C", 1e-3, 10.0, log=True),
            "class_weight": trial.suggest_categorical("class_weight", ["balanced", None])}


def main():
    sweep = pd.read_csv(REPORTS / "panel_sweep.csv")
    inc, base_ap = incumbent(sweep)
    fam = inc["familia"]
    print(f"incumbente={inc['run']} (CV-AP {inc['cv_ap_mean']:.4f}+-{inc['cv_ap_std']:.4f}, val-AP {inc['val_ap']:.4f}); "
          f"mejor linea base val-AP={base_ap:.4f}; familia Optuna={fam}")
    panel, _ = load_panel(ROOT)
    trva = panel[panel["particion"].isin(["train", "val"])].sort_values(["semana", "canton_id"]).reset_index(drop=True)
    splits = panel_cv_splits(trva, PANEL_CV_SPLITS)

    def objective(trial):
        params = suggest(trial, fam)
        res = panel_cv(lambda: build_panel_pipeline(fam, FEATURES_MAIN, **params), trva, FEATURES_MAIN, splits)
        for k in ("ap_std", "auc_mean", "brier_mean", "time_s"):
            trial.set_user_attr(k, res[k])
        trial.set_user_attr("ap_folds", res["ap_folds"]); trial.set_user_attr("params", json.dumps(params))
        return res["ap_mean"]

    OPTUNA_DIR.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{OPTUNA_DIR}/{PANEL_STUDY}.db"
    study = optuna.create_study(study_name=PANEL_STUDY, storage=storage, direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED), load_if_exists=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.perf_counter()
    study.optimize(objective, n_trials=PANEL_OPTUNA_TRIALS, timeout=PANEL_OPTUNA_TIMEOUT_S)
    elapsed = time.perf_counter() - t0
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    best = study.best_trial
    diff = best.value - float(inc["cv_ap_mean"])
    thr = max(best.user_attrs["ap_std"], float(inc["cv_ap_std"]))
    improved = bool(diff >= thr)
    decision = {"familia": fam, "incumbente": inc["run"], "incumbente_run_id": inc["run_id"],
                "incumbente_cv_ap": float(inc["cv_ap_mean"]), "incumbente_cv_std": float(inc["cv_ap_std"]),
                "optuna_best_trial": best.number, "optuna_best_cv_ap": best.value,
                "optuna_best_cv_std": best.user_attrs["ap_std"], "diferencia": diff, "umbral_1_std": thr,
                "mejora_real": improved, "n_trials": len(study.trials), "n_complete": len(done),
                "elapsed_s": elapsed, "best_params": json.loads(best.user_attrs["params"]),
                "mejor_linea_base_val_ap": base_ap,
                "decision": ("usar mejor trial de Optuna" if improved else
                             "sin mejora significativa: se conserva el incumbente como candidate")}
    mlflow.set_experiment(EXPERIMENT_PANEL)
    with mlflow.start_run(run_name=f"estudio-{PANEL_STUDY}") as parent:
        mlflow.set_tags(tags("optuna-study", {"sampler": "TPESampler(seed=42)", "study_name": PANEL_STUDY,
                                              "model_family": fam}))
        mlflow.log_params({"n_trials": len(study.trials), "n_complete": len(done), "seed": SEED,
                           "best_trial": best.number, "incumbente": inc["run"], "familia": fam})
        mlflow.log_metrics({"best_cv_ap_mean": best.value, "best_cv_ap_std": best.user_attrs["ap_std"],
                            "incumbente_cv_ap_mean": float(inc["cv_ap_mean"]), "diferencia": diff,
                            "umbral_1_std": thr, "mejora_real": float(improved), "elapsed_s": elapsed})
        decision["study_run_id"] = parent.info.run_id
        mlflow.log_text(json.dumps(decision, indent=2, ensure_ascii=False), "decision.json")
        for t in done:
            with mlflow.start_run(run_name=f"trial-{t.number:03d}-{fam}", nested=True):
                mlflow.set_tags(tags("optuna-trial", {"model_family": fam, "trial_number": str(t.number)}))
                mlflow.log_params({f"clf__{k}": str(v) for k, v in json.loads(t.user_attrs["params"]).items()})
                mlflow.log_metrics({"cv_ap_mean": t.value, "cv_ap_std": t.user_attrs["ap_std"],
                                    "cv_roc_auc_mean": t.user_attrs["auc_mean"], "cv_brier_mean": t.user_attrs["brier_mean"],
                                    "cv_time_s": t.user_attrs["time_s"],
                                    **{f"cv_ap_fold{i + 1}": v for i, v in enumerate(t.user_attrs["ap_folds"])}})
        fig = REPORTS / "figures"
        fig.mkdir(parents=True, exist_ok=True)
        vals = [t.value for t in done]
        plt.figure(figsize=(7, 4))
        plt.plot(range(len(vals)), vals, "o-", ms=3, label="CV-AP por trial")
        plt.plot(range(len(vals)), np.maximum.accumulate(vals), "r-", label="mejor hasta ahora")
        plt.axhline(float(inc["cv_ap_mean"]), color="k", ls="--", label=f"incumbente {inc['run']}")
        plt.axhline(float(inc["cv_ap_mean"]) + thr, color="gray", ls=":", label="incumbente + 1 std")
        plt.xlabel("trial"); plt.ylabel("AP medio (CV temporal)"); plt.legend(fontsize=8); plt.tight_layout()
        plt.savefig(fig / "panel_optuna_history.png", dpi=130); plt.close("all")
        mlflow.log_artifact(str(fig / "panel_optuna_history.png"))
    (REPORTS / "panel_optuna_summary.json").write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(decision, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
