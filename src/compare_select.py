"""Iteracion 1: compara runs con la API (search_runs), selecciona candidato, evalua UNA vez en test
y registra el modelo en el Model Registry con alias `candidate`.

Uso: python -m src.compare_select [--force]
"""
import argparse

import mlflow
from mlflow import MlflowClient

from src.config import (ALIAS_CANDIDATE, AUTHOR, COURSE, DATA_CSV, DATASET_TAG, EXPERIMENT, EXPORTS,
                        PRIMARY_METRIC, REGISTERED_MODEL, REPORTS, SELECTION_TOLERANCE)
from src.data import load_data, temporal_split, xy
from src.evaluation import compute_metrics, log_eval_artifacts, predict_timed
from src.utils import md_table, sha256_file, write_json

COLS = ["run_id", "tags.mlflow.runName", "params.model_family", "params.complexity_rank",
        "metrics.val_average_precision", "metrics.val_roc_auc", "metrics.val_f1",
        "metrics.val_recall", "metrics.val_precision", "metrics.val_brier",
        "metrics.fit_time_s", "metrics.predict_time_s"]


def comparison_table():
    """Runs de entrenamiento de la iteracion 1, ordenados por la metrica principal en val."""
    df = mlflow.search_runs(experiment_names=[EXPERIMENT],
                            filter_string="tags.stage = 'candidate-training'",
                            order_by=[f"metrics.val_{PRIMARY_METRIC} DESC"])
    df = df[COLS].rename(columns=lambda c: "runName" if c == "tags.mlflow.runName" else c.split(".", 1)[-1])
    df["complexity_rank"] = df["complexity_rank"].astype(int)
    return df.reset_index(drop=True)


def select(df, tolerance=SELECTION_TOLERANCE):
    """Maximo AP en val; dentro de la banda de empate, menor complejidad y luego menor fit_time_s."""
    best = df["val_average_precision"].max()
    band = df[df["val_average_precision"] >= best - tolerance]
    row = band.sort_values(["complexity_rank", "fit_time_s", "val_average_precision"],
                           ascending=[True, True, False]).iloc[0]
    return row, band


def criterion_lines(df, row, band):
    return [f"1. Maximo `val_average_precision` = {df['val_average_precision'].max():.4f}.",
            f"2. Se consideran empatados los runs a menos de {SELECTION_TOLERANCE} de ese maximo "
            f"({len(band)}: {', '.join(band['runName'])}).",
            "3. Dentro de la banda se elige el de menor complejidad (logreg < hgb < rf) y, a igualdad, "
            "el de menor `fit_time_s`.",
            f"**Candidato: `{row['runName']}`** (run_id `{row['run_id']}`)."]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="repetir la evaluacion en test")
    args = ap.parse_args()
    REPORTS.mkdir(parents=True, exist_ok=True); EXPORTS.mkdir(parents=True, exist_ok=True)

    df = comparison_table()
    row, band = select(df)
    crit = criterion_lines(df, row, band)
    md = ["# Comparacion de runs (validacion)", "",
          f"Metrica principal: `{PRIMARY_METRIC}` (val). Experimento `{EXPERIMENT}`.", "",
          md_table(df.round(4)), "", "## Criterio de seleccion", "", *crit[:3], "", crit[3]]
    (REPORTS / "runs_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    df.round(4).to_csv(REPORTS / "runs_comparison.csv", index=False)
    df.round(4).to_csv(EXPORTS / "experiment_comparison.csv", index=False)

    client = MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT)
    prev = client.search_runs([exp.experiment_id], "tags.stage = 'test-evaluation'")
    if prev and not args.force:
        raise SystemExit(f"Ya existe evaluacion en test ({prev[0].info.run_id}); usa --force para repetir.")

    X_te, y_te = xy(temporal_split(load_data())["test"])       # primer y unico uso del test
    run_id = row["run_id"]
    pipe = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    proba, pt = predict_timed(pipe, X_te)
    test_m = compute_metrics(y_te, proba, prefix="test_")
    with mlflow.start_run(run_name=f"evaluacion-test-{row['runName']}", experiment_id=exp.experiment_id) as ev:
        mlflow.set_tags({"stage": "test-evaluation", "source_run_id": run_id, "author": AUTHOR,
                         "course": COURSE, "split": "test >= 2026-07-01", "dataset": DATASET_TAG})
        mlflow.log_params({"source_run_id": run_id, "candidate": row["runName"],
                           "data_sha256": sha256_file(DATA_CSV), "n_test": len(y_te),
                           "pos_test": int(y_te.sum()), "selection_tolerance": SELECTION_TOLERANCE})
        mlflow.log_metrics({**test_m, "predict_time_s": pt})
        log_eval_artifacts(mlflow, y_te, proba, "test")
        mlflow.log_dict({"criterio": crit}, "seleccion.json")
        eval_run = ev.info.run_id
    # Tambien se anotan en el run elegido con prefijo test_
    for k, v in test_m.items():
        client.log_metric(run_id, k, v)

    mv = mlflow.register_model(f"runs:/{run_id}/model", REGISTERED_MODEL)
    client.set_registered_model_alias(REGISTERED_MODEL, ALIAS_CANDIDATE, mv.version)
    client.set_model_version_tag(REGISTERED_MODEL, mv.version, "test_evaluation_run", eval_run)
    out = {"candidate": row["runName"], "run_id": run_id, "eval_run_id": eval_run,
           "model_version": str(mv.version), "test_metrics": test_m,
           "val_average_precision": float(row["val_average_precision"])}
    write_json(REPORTS / "selection.json", out)
    print(out)


if __name__ == "__main__":
    main()
