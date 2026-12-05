"""Metricas y figuras compartidas por train.py y compare_select.py."""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, average_precision_score,
                             brier_score_loss, classification_report, f1_score, precision_score,
                             recall_score, roc_auc_score)


def predict_timed(pipe, X):
    t = time.perf_counter()
    proba = pipe.predict_proba(X)[:, 1]
    return proba, time.perf_counter() - t


def compute_metrics(y, proba, prefix="", threshold=0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    m = {
        "average_precision": average_precision_score(y, proba),
        "roc_auc": roc_auc_score(y, proba),
        "f1": f1_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "brier": brier_score_loss(y, proba),
        "prevalence": float(np.mean(y)),  # AP de un clasificador al azar
    }
    return {f"{prefix}{k}": float(v) for k, v in m.items()}


def log_eval_artifacts(mlflow, y, proba, tag, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(y, pred, ax=ax, cmap="Blues")
    ax.set_title(f"Matriz de confusion ({tag}, umbral {threshold})")
    mlflow.log_figure(fig, f"evaluacion/confusion_matrix_{tag}.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    PrecisionRecallDisplay.from_predictions(y, proba, ax=ax)
    ax.axhline(np.mean(y), ls="--", c="gray", label="azar (prevalencia)"); ax.legend()
    ax.set_title(f"Curva precision-recall ({tag})")
    mlflow.log_figure(fig, f"evaluacion/pr_curve_{tag}.png"); plt.close(fig)
    rep = classification_report(y, pred, output_dict=True, zero_division=0,
                                target_names=["circulacion_normal", "restringida"])
    mlflow.log_text(json.dumps(rep, indent=2, ensure_ascii=False),
                    f"evaluacion/classification_report_{tag}.json")
