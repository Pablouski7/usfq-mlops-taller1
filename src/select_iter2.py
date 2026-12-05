"""Seleccion de la iteracion 2 (criterio CV fijado en config.py), reentrenamiento en train+val,
evaluacion UNICA en test (ya observado en la iteracion 1: estimacion optimista/no ciega) y registro v2.

Uso: python -m src.select_iter2 [--force]
"""
import argparse
import json
import platform
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import optuna
import pandas as pd
import skops.io as sio
import sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature

from src.config import (ALIAS_CANDIDATE, ALIAS_ITER1, ALIAS_ITER2, AUTHOR, BASELINE_NAME, COURSE, DATA_CSV,
                        EXPERIMENT_ITER2, OPTUNA_DIR, REGISTERED_MODEL, REPORTS, SEED, SELECTION_STD_K, STUDY_NAME)
from src.data import load_data, load_trainval, temporal_split, xy
from src.evaluation import compute_metrics, log_eval_artifacts, predict_timed
from src.iter2_common import base_tags, flat_params, make_factory, setup
from src.pipeline import COMPLEXITY
from src.prepare_data import sha256_file
from src.sweep_iter2 import BASELINE, FAMILIES, FEATURE_FLAGS

FIG = REPORTS / "figures"
M = ["cv_ap_mean", "cv_ap_std", "cv_roc_auc_mean", "cv_brier_mean", "cv_time_s",
     "cv_ap_fold1", "cv_ap_fold2", "cv_ap_fold3", "cv_ap_fold4"]


def spec_catalog(study):
    cat = {n: s for n, s in FAMILIES}
    for tname, tspec in [(n, s) for n, s in FAMILIES]:
        for fname, feats in FEATURE_FLAGS:
            cat[f"abl-{tname}+{fname}"] = {**tspec, "feats": feats}
    for t in study.trials:
        if "spec" in t.user_attrs:
            s = json.loads(t.user_attrs["spec"])
            cat[f"trial-{t.number:03d}-{s['family']}"] = s
    return cat


def collect():
    df = mlflow.search_runs(experiment_names=[EXPERIMENT_ITER2])  # la API REST no admite OR en filtros
    df = df[df["tags.stage"].isin(["baseline", "sweep", "ablation", "optuna-trial"])]
    keep = ["run_id", "tags.mlflow.runName", "tags.stage", "params.model_family"] + [f"metrics.{m}" for m in M]
    df = df[keep].rename(columns=lambda c: c.split(".", 1)[-1])
    return df.rename(columns={"mlflow.runName": "run_name"}).reset_index(drop=True)


def decide(base, cand):
    gain = cand["cv_ap_mean"] - base["cv_ap_mean"]
    thr = SELECTION_STD_K * max(base["cv_ap_std"], cand["cv_ap_std"])
    paired = [c - b for c, b in zip([cand[f"cv_ap_fold{i}"] for i in range(1, 5)], [base[f"cv_ap_fold{i}"] for i in range(1, 5)])]
    return {"gain": float(gain), "threshold": float(thr), "significant": bool(gain >= thr),
            "paired_fold_diffs": [float(x) for x in paired], "folds_better": int(sum(d > 0 for d in paired))}


def md_table(d):
    return "| " + " | ".join(d.columns) + " |\n|" + "|".join("---" for _ in d.columns) + "|\n" + \
        "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in d.itertuples(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    REPORTS.mkdir(exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    study = optuna.load_study(study_name=STUDY_NAME, storage=f"sqlite:///{OPTUNA_DIR}/study.db")
    cat = spec_catalog(study)
    runs = collect()
    base = runs[runs["run_name"] == BASELINE_NAME].iloc[0]
    # candidato = mejor CV-AP medio de todo lo evaluado con CV (barrido + ablacion + trials Optuna)
    cand = runs.sort_values(["cv_ap_mean", "cv_ap_std"], ascending=[False, True]).iloc[0]
    d = decide(base, cand)
    spec = cat[cand["run_name"]]
    opt_best = runs[runs["stage"] == "optuna-trial"].sort_values("cv_ap_mean", ascending=False).iloc[0]

    # ---- tabla comparativa: baseline, mejor por familia, Optuna ----
    rows = [("baseline v1 (" + BASELINE_NAME + ")", base)]
    for fam, g in runs[runs["stage"] != "baseline"].groupby("model_family"):
        rows.append((f"mejor {fam} [{g.sort_values('cv_ap_mean').iloc[-1]['stage']}]",
                     g.sort_values("cv_ap_mean").iloc[-1]))
    rows.sort(key=lambda r: -r[1]["cv_ap_mean"])
    rows.append(("Optuna: mejor trial global", opt_best))
    tab = pd.DataFrame([{"modelo": n, "run_name": r["run_name"], "run_id": r["run_id"],
                         "cv_ap_media": r["cv_ap_mean"], "cv_ap_std": r["cv_ap_std"],
                         "cv_roc_auc": r["cv_roc_auc_mean"], "cv_brier": r["cv_brier_mean"],
                         "cv_tiempo_s": r["cv_time_s"]} for n, r in rows]).round(4)
    tab.to_csv(REPORTS / "iter2_comparison.csv", index=False)

    # ---- figura ----
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.barh(tab["modelo"], tab["cv_ap_media"], xerr=tab["cv_ap_std"], color="#4c78a8", capsize=3)
    ax.axvline(base["cv_ap_mean"], c="r", ls="--", lw=1, label="baseline v1")
    ax.set_xlabel("CV-AP medio (± std entre folds)"); ax.invert_yaxis(); ax.legend(fontsize=8)
    ax.set_title("CV temporal (train+val): baseline vs familias vs Optuna"); fig.tight_layout()
    fig.savefig(FIG / "iter2_cv_comparison.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for lab, r in (("baseline v1", base), (f"candidato {cand['run_name']}", cand)):
        ax.plot(range(1, 5), [r[f"cv_ap_fold{i}"] for i in range(1, 5)], marker="o", label=lab)
    ax.set_xticks(range(1, 5)); ax.set_xlabel("fold (ventana creciente)"); ax.set_ylabel("AP")
    ax.legend(fontsize=7); ax.set_title("AP por fold"); fig.tight_layout()
    fig.savefig(FIG / "iter2_ap_por_fold.png", dpi=130); plt.close(fig)

    # ---- reentrenar en train+val y evaluar en test UNA vez ----
    client = MlflowClient()
    mlflow.set_experiment(EXPERIMENT_ITER2)
    exp = client.get_experiment_by_name(EXPERIMENT_ITER2)
    prev = client.search_runs([exp.experiment_id], "tags.stage = 'final-candidate'")
    if prev and not args.force:
        raise SystemExit(f"Ya existe el run final ({prev[0].info.run_id}); el test no se vuelve a usar sin --force.")
    df, X, y, _ = setup()
    X_te, y_te = xy(temporal_split(load_data())["test"])
    pipe = make_factory(spec)()
    t = time.perf_counter(); pipe.fit(X, y); fit_time = time.perf_counter() - t
    proba, pt = predict_timed(pipe, X_te)               # UNICO uso del test en la iteracion 2
    test_m = {k + "_observed": v for k, v in compute_metrics(y_te, proba, prefix="test_").items()}
    with mlflow.start_run(run_name=f"final-{cand['run_name']}") as run:
        mlflow.set_tags(base_tags("final-candidate", {
            "model_family": spec["family"], "test_status": "test ya observado en iteracion 1: estimacion optimista/no ciega",
            "criterion_significant": str(d["significant"]), "selected_from_run": cand["run_id"]}))
        mlflow.log_params({"seed": SEED, "python": platform.python_version(), "sklearn": sklearn.__version__,
                           "data_sha256": sha256_file(DATA_CSV), "n_trainval": len(y), "pos_trainval": int(y.sum()),
                           "n_test": len(y_te), "pos_test": int(y_te.sum()), "selection_std_k": SELECTION_STD_K,
                           **flat_params(spec)})
        mlflow.log_metrics({**{m: float(cand[m]) for m in M}, "baseline_cv_ap_mean": float(base["cv_ap_mean"]),
                            "cv_gain_vs_baseline": d["gain"], "cv_gain_threshold": d["threshold"],
                            "fit_time_s": fit_time, "predict_time_s": pt, **test_m})
        log_eval_artifacts(mlflow, y_te, proba, "test_observed")
        mlflow.log_text(json.dumps({"spec": spec, "decision": d}, indent=2, default=str), "seleccion_iter2.json")
        for f in ("iter2_cv_comparison.png", "iter2_ap_por_fold.png"):
            mlflow.log_artifact(str(FIG / f), "figuras")
        sig = infer_signature(X, pipe.predict_proba(X)[:, 1])
        trusted = sio.get_untrusted_types(data=sio.dumps(pipe))
        mlflow.log_param("skops_trusted_types", ",".join(trusted))
        mlflow.sklearn.log_model(pipe, name="model", signature=sig, input_example=X.head(3),
                                 serialization_format="skops", skops_trusted_types=trusted)
        rid = run.info.run_id

    # ---- registro: v2 con alias optuna-candidate; candidate solo si el criterio CV lo justifica ----
    old = client.get_model_version_by_alias(REGISTERED_MODEL, ALIAS_CANDIDATE)
    client.set_registered_model_alias(REGISTERED_MODEL, ALIAS_ITER1, old.version)
    mv = mlflow.register_model(f"runs:/{rid}/model", REGISTERED_MODEL)
    client.set_registered_model_alias(REGISTERED_MODEL, ALIAS_ITER2, mv.version)
    client.set_model_version_tag(REGISTERED_MODEL, mv.version, "iteration", "2")
    client.set_model_version_tag(REGISTERED_MODEL, mv.version, "cv_selected", str(d["significant"]))
    client.set_model_version_tag(REGISTERED_MODEL, mv.version, "test_status", "observado en iter 1: optimista/no ciego")
    if d["significant"]:
        client.set_registered_model_alias(REGISTERED_MODEL, ALIAS_CANDIDATE, mv.version)
    verdict = ("MEJORA significativa segun criterio CV: alias `candidate` movido a v" + mv.version) if d["significant"] \
        else "SIN MEJORA SIGNIFICATIVA segun criterio CV: `candidate` se conserva en v" + old.version
    out = {"baseline": BASELINE_NAME, "candidate_run_name": cand["run_name"], "candidate_cv_run_id": cand["run_id"],
           "final_run_id": rid, "model_version": mv.version, "iter1_version": old.version, "spec": spec,
           "baseline_cv": {m: float(base[m]) for m in M}, "candidate_cv": {m: float(cand[m]) for m in M},
           "decision": d, "verdict": verdict, "candidate_alias_moved": d["significant"],
           "test_observed": test_m, "test_note": "test ya observado en iteracion 1; no se ajusto nada despues"}
    (REPORTS / "selection_iter2.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    md = ["# Iteracion 2: comparacion (CV temporal sobre train+val; test no usado para seleccionar)", "",
          "Folds: ventana creciente (TimeSeriesSplit, 4 folds, fronteras alineadas a cambio de fecha). "
          "CV-AP = media de average_precision por fold; ± = std muestral (ddof=1) entre folds.", "",
          md_table(tab), "",
          "## Criterio (fijado antes de buscar, en `src/config.py`)", "",
          f"Mejora significativa si CV-AP(cand) - CV-AP(base) >= {SELECTION_STD_K} x max(std base, std cand).", "",
          f"- Baseline: {base['cv_ap_mean']:.4f} ± {base['cv_ap_std']:.4f}",
          f"- Candidato `{cand['run_name']}`: {cand['cv_ap_mean']:.4f} ± {cand['cv_ap_std']:.4f}",
          f"- Ganancia {d['gain']:.4f}; umbral {d['threshold']:.4f}; folds donde mejora: {d['folds_better']}/4",
          f"- **{verdict}**", "",
          "## Test (observado, no ciego)", "",
          "El test ya se vio en la iteracion 1; esta cifra se calculo una sola vez tras elegir y no se uso para decidir.", "",
          "| metrica | valor |\n|---|---|\n" + "\n".join(f"| {k} | {v:.4f} |" for k, v in test_m.items())]
    (REPORTS / "iter2_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
