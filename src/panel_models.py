"""Pipelines, linea base y metricas del panel canton-semana (iteracion 3)."""
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import SEED
from src.panel import CAT, FEATURES_MAIN, FEATURES_NORAIN, FEATURES_NOWCAST, TARGET


def build_panel_pipeline(family, features=FEATURES_MAIN, **params):
    num = [c for c in features if c not in CAT]
    cat = [c for c in features if c in CAT]
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if family == "logreg":
        num_steps.append(("sc", StandardScaler()))
    ct = ColumnTransformer([
        ("num", Pipeline(num_steps), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ], remainder="drop")
    return Pipeline([("prep", ct), ("clf", make_clf(family, **params))])


def make_clf(family, **p):
    if family == "logreg":
        return LogisticRegression(max_iter=3000, random_state=SEED, **p)
    if family == "hgb":
        return HistGradientBoostingClassifier(random_state=SEED, **p)
    if family == "rf":
        return RandomForestClassifier(random_state=SEED, n_jobs=2, **p)
    raise ValueError(family)


COMPLEXITY = {"persistencia": 0, "climatologia": 0, "logreg": 1, "hgb": 2, "rf": 3}

# (nombre, familia, features, params, etapa)
SPECS = [
    ("logreg-C0.1-balanced", "logreg", FEATURES_MAIN, {"C": 0.1, "class_weight": "balanced"}),
    ("logreg-C1-sinpeso", "logreg", FEATURES_MAIN, {"C": 1.0}),
    ("logreg-C1-balanced", "logreg", FEATURES_MAIN, {"C": 1.0, "class_weight": "balanced"}),
    ("hgb-lr0.05-d3-i200", "hgb", FEATURES_MAIN, {"learning_rate": 0.05, "max_depth": 3, "max_iter": 200}),
    ("hgb-lr0.05-d3-i200-balanced", "hgb", FEATURES_MAIN, {"learning_rate": 0.05, "max_depth": 3, "max_iter": 200,
                                                           "class_weight": "balanced"}),
    ("hgb-lr0.1-d5-i150-l2", "hgb", FEATURES_MAIN, {"learning_rate": 0.1, "max_depth": 5, "max_iter": 150,
                                                    "l2_regularization": 1.0}),
    ("rf-n300-d8-leaf5", "rf", FEATURES_MAIN, {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 5}),
    ("rf-n300-d10-balanced", "rf", FEATURES_MAIN, {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 3,
                                                   "class_weight": "balanced_subsample"}),
]
# Variantes de contraste (misma familia/params que HGB base): sin lluvia y nowcast con lluvia de la semana t
HGB_BASE = {"learning_rate": 0.05, "max_depth": 3, "max_iter": 200}
VARIANTS = [
    ("hgb-sin-lluvia", "hgb", FEATURES_NORAIN, HGB_BASE),
    ("hgb-nowcast-lluvia-t", "hgb", FEATURES_NOWCAST, HGB_BASE),
]


# ---------------------------------------------------------------- lineas base
def persistence_score(df):
    return df["y_lag1"].fillna(0).to_numpy(float)


class Climatology:
    """Tasa del canton x mes (solo datos de fit), suavizada hacia la tasa del canton; fallback global."""

    def __init__(self, a=2.0):
        self.a = a

    def fit(self, df):
        d = df[df[TARGET].notna()]
        self.glob_ = float(d[TARGET].mean())
        c = d.groupby("canton_id")[TARGET].agg(["sum", "count"])
        self.canton_ = ((c["sum"] + self.a * self.glob_) / (c["count"] + self.a)).to_dict()
        cm = d.groupby(["canton_id", "mes"])[TARGET].agg(["sum", "count"])
        self.cm_ = {k: (r["sum"], r["count"]) for k, r in cm.iterrows()}
        return self

    def score(self, df):
        out = []
        for cid, mes in zip(df["canton_id"], df["mes"]):
            base = self.canton_.get(cid, self.glob_)
            s, n = self.cm_.get((cid, mes), (0.0, 0))
            out.append((s + self.a * base) / (n + self.a))
        return np.asarray(out, float)


# ---------------------------------------------------------------- metricas
def metrics(y, p, prefix=""):
    return {f"{prefix}average_precision": float(average_precision_score(y, p)),
            f"{prefix}roc_auc": float(roc_auc_score(y, p)),
            f"{prefix}brier": float(brier_score_loss(y, np.clip(p, 0, 1))),
            f"{prefix}prevalencia": float(np.mean(y))}


def ap_by_region(df, p):
    out = {}
    for r, idx in df.groupby("region").indices.items():
        y = df[TARGET].to_numpy()[idx]
        out[r] = float(average_precision_score(y, p[idx])) if 0 < y.sum() < len(y) else float("nan")
    return out


def fit_predict(spec_pipe, tr, te, features):
    t = time.perf_counter()
    spec_pipe.fit(tr[features], tr[TARGET].astype(int))
    fit_s = time.perf_counter() - t
    t = time.perf_counter()
    p = spec_pipe.predict_proba(te[features])[:, 1]
    return p, fit_s, time.perf_counter() - t


def to_float(df, features):
    X = df[features].copy()
    for c in X.columns:
        if c not in CAT:
            X[c] = X[c].astype("float64")
    return X


# ---------------------------------------------------------------- CV temporal por semanas
def panel_cv_splits(df, n_splits=4):
    """Ventana creciente: cada fold incluye solo cantones con algún evento a su corte de train."""
    from sklearn.model_selection import TimeSeriesSplit
    weeks = np.sort(df["semana"].unique())
    out = []
    for tr_w, va_w in TimeSeriesSplit(n_splits=n_splits).split(weeks):
        in_train = df["semana"].isin(weeks[tr_w])
        observed = df["n_sgr"].gt(0) | df["n_mit"].gt(0)
        eligible = df["canton_id"].isin(df.loc[in_train & observed, "canton_id"])
        tr = np.flatnonzero(in_train & eligible)
        va = np.flatnonzero(df["semana"].isin(weeks[va_w]) & eligible)
        if not len(tr) or not len(va):
            raise ValueError("Fold del panel sin cantones elegibles al corte de entrenamiento")
        out.append((tr, va))
    return out


def panel_cv(make_pipe, df, features, splits):
    t0 = time.perf_counter()
    y = df[TARGET].to_numpy().astype(int)
    ap, auc, br = [], [], []
    for tr, va in splits:
        pipe = make_pipe()
        pipe.fit(df.iloc[tr][features], y[tr])
        p = pipe.predict_proba(df.iloc[va][features])[:, 1]
        ap.append(average_precision_score(y[va], p)); auc.append(roc_auc_score(y[va], p))
        br.append(brier_score_loss(y[va], p))
    return {"ap_folds": ap, "ap_mean": float(np.mean(ap)), "ap_std": float(np.std(ap, ddof=1)),
            "auc_mean": float(np.mean(auc)), "brier_mean": float(np.mean(br)), "time_s": time.perf_counter() - t0}


def baseline_cv(df, splits):
    y = df[TARGET].to_numpy().astype(int)
    out = {}
    for name in ("persistencia", "climatologia"):
        ap = []
        for tr, va in splits:
            if name == "persistencia":
                p = persistence_score(df.iloc[va])
            else:
                p = Climatology().fit(df.iloc[tr]).score(df.iloc[va])
            ap.append(average_precision_score(y[va], p))
        out[name] = {"ap_folds": ap, "ap_mean": float(np.mean(ap)), "ap_std": float(np.std(ap, ddof=1))}
    return out
