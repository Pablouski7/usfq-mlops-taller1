"""Validacion cruzada temporal de ventana creciente sobre train+val (nunca test)."""
import time

import numpy as np
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from src.config import CV_N_SPLITS, DATE_COL, VAL_END


def temporal_cv_splits(dates, n_splits=CV_N_SPLITS):
    """Devuelve [(idx_train, idx_val)] sobre filas YA ordenadas por fecha.

    Fronteras de TimeSeriesSplit desplazadas hacia delante hasta un cambio de fecha: asi todas las
    fechas de train son estrictamente anteriores a las de su fold de validacion (sin solape).
    """
    d = np.asarray(dates)
    assert np.all(d[:-1] <= d[1:]), "las filas deben estar ordenadas por fecha"
    assert d.max() <= VAL_END, "el test no puede entrar en la CV"
    starts = [va[0] for _, va in TimeSeriesSplit(n_splits=n_splits).split(d)]
    ends = starts[1:] + [len(d)]

    def snap(b):
        while 0 < b < len(d) and d[b] == d[b - 1]:
            b += 1
        return b
    starts, ends = [snap(b) for b in starts], [snap(b) for b in ends]
    return [(np.arange(0, s), np.arange(s, e)) for s, e in zip(starts, ends)]


def cv_evaluate(make_pipe, X, y, splits, trial=None):
    """CV: devuelve AP/ROC-AUC/brier por fold, medias, std (ddof=1) y tiempo. `trial` opcional (poda)."""
    ap, auc, brier, t0 = [], [], [], time.perf_counter()
    for i, (tr, va) in enumerate(splits):
        assert y[va].sum() > 0 and (1 - y[va]).sum() > 0, f"fold {i} sin ambas clases"
        pipe = make_pipe()
        pipe.fit(X.iloc[tr], y[tr])
        p = pipe.predict_proba(X.iloc[va])[:, 1]
        ap.append(average_precision_score(y[va], p))
        auc.append(roc_auc_score(y[va], p))
        brier.append(brier_score_loss(y[va], p))
        if trial is not None:
            trial.report(float(np.mean(ap)), i)
            if trial.should_prune():
                import optuna
                raise optuna.TrialPruned()
    return {"ap_folds": ap, "ap_mean": float(np.mean(ap)), "ap_std": float(np.std(ap, ddof=1)),
            "auc_mean": float(np.mean(auc)), "brier_mean": float(np.mean(brier)),
            "time_s": time.perf_counter() - t0}


def describe_folds(df, splits, y):
    return [{"fold": i + 1, "n_train": int(len(tr)), "n_val": int(len(va)), "pos_val": int(y[va].sum()),
             "train_end": str(df[DATE_COL].iloc[tr[-1]]), "val_start": str(df[DATE_COL].iloc[va[0]]),
             "val_end": str(df[DATE_COL].iloc[va[-1]])} for i, (tr, va) in enumerate(splits)]
