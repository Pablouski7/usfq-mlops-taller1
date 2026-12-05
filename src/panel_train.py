"""Barrido de modelos del panel canton-semana: lineas base + >=8 modelos + 2 variantes, en MLflow.

Usa SOLO train y val (el test no se evalua aqui). Cada run: metricas de val (AP, ROC-AUC, Brier, AP por
region), CV temporal en train+val, tiempos, y el modelo (skops, signature, input_example).
"""
import platform
import random
import time

import mlflow
import numpy as np
import pandas as pd
import skops.io as sio
import sklearn
from mlflow.models import infer_signature

from src.config import (AUTHOR, COURSE, EXPERIMENT_PANEL, PANEL_CV_SPLITS, PANEL_ITERATION, REPORTS, ROOT, SEED)
from src.panel import CAT, FEATURES_MAIN, TARGET, load_panel
from src.panel_models import (COMPLEXITY, SPECS, VARIANTS, Climatology, ap_by_region, baseline_cv,
                              build_panel_pipeline, fit_predict, metrics, panel_cv, panel_cv_splits,
                              persistence_score, to_float)
from src.prepare_data import sha256_file

DATA = ROOT / "data" / "raw"
FILES = ["sgr_eventos_viales_20261205.csv", "mit_canton_20261205.csv", "lluvia_semanal_canton_20261205.csv",
         "cantones_ecu_20261205.csv"]


def data_hashes():
    return {f: sha256_file(DATA / f) for f in FILES}


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def tags(stage, extra=None):
    t = {"iteration": PANEL_ITERATION, "stage": stage, "author": AUTHOR, "course": COURSE,
         "dataset": "panel canton-semana SGR EVENT_ADV_HOST + MIT Eventos Adversos (snapshot 2026-12-05)",
         "split": "train 2025-01..2025-12 | val 2026-01..2026-04 | test 2026-05..2026-08 NO usado aqui"}
    t.update(extra or {})
    return t


def common_params(tr, va, hashes):
    return {"seed": SEED, "python": platform.python_version(), "sklearn": sklearn.__version__,
            "n_train": len(tr), "n_val": len(va), "pos_train": int(tr[TARGET].sum()), "pos_val": int(va[TARGET].sum()),
            "n_cantones": int(tr["canton_id"].nunique()),
            **{f"sha256_{k.split('_')[0]}_{i}": v[:16] for i, (k, v) in enumerate(hashes.items())}}


def main():
    random.seed(SEED); np.random.seed(SEED)
    panel, _ = load_panel(ROOT)
    tr, va = (panel[panel["particion"] == p].copy() for p in ("train", "val"))
    trva = panel[panel["particion"].isin(["train", "val"])].sort_values(["semana", "canton_id"]).reset_index(drop=True)
    splits = panel_cv_splits(trva, PANEL_CV_SPLITS)
    hashes = data_hashes()
    mlflow.set_experiment(EXPERIMENT_PANEL)
    rows, ids = [], {}
    y_va = va[TARGET].to_numpy().astype(int)
    bcv = baseline_cv(trva, splits)

    # ---- lineas base
    clim = Climatology().fit(tr)
    for name, p in (("persistencia", persistence_score(va)), ("climatologia", clim.score(va))):
        with mlflow.start_run(run_name=f"baseline-{name}") as run:
            mlflow.set_tags(tags("baseline", {"model_family": name}))
            mlflow.log_params({**common_params(tr, va, hashes), "model_family": name, "complexity_rank": 0})
            m = metrics(y_va, p, "val_")
            reg = ap_by_region(va, p)
            m.update({f"val_ap_region_{r}": v for r, v in reg.items()})
            m.update({"cv_ap_mean": bcv[name]["ap_mean"], "cv_ap_std": bcv[name]["ap_std"]})
            mlflow.log_metrics({k: v for k, v in m.items() if np.isfinite(v)})
            ids[f"baseline-{name}"] = run.info.run_id
            rows.append({"run": f"baseline-{name}", "familia": name, "etapa": "baseline", "run_id": run.info.run_id,
                         "val_ap": m["val_average_precision"], "val_auc": m["val_roc_auc"], "val_brier": m["val_brier"],
                         "cv_ap_mean": m["cv_ap_mean"], "cv_ap_std": m["cv_ap_std"], "fit_s": 0.0, **{k: v for k, v in m.items() if "region" in k}})
            print(f"baseline-{name:13s} val_AP={m['val_average_precision']:.3f} cv_AP={m['cv_ap_mean']:.3f}")

    # ---- modelos y variantes
    for name, fam, feats, params in SPECS + VARIANTS:
        stage = "variant" if name.startswith("hgb-s") or name.startswith("hgb-n") else "candidate"
        mk = lambda fam=fam, feats=feats, params=params: build_panel_pipeline(fam, feats, **params)
        with mlflow.start_run(run_name=name) as run:
            mlflow.set_tags(tags(stage, {"model_family": fam}))
            mlflow.log_params({**common_params(tr, va, hashes), "model_family": fam, "complexity_rank": COMPLEXITY[fam],
                               "features": ",".join(feats), "n_features": len(feats),
                               **{f"clf__{k}": str(v) for k, v in params.items()}})
            pipe = mk()
            Xtr, Xva = to_float(tr, feats), to_float(va, feats)
            p, fit_s, pred_s = fit_predict(pipe, pd.concat([Xtr, tr[[TARGET]]], axis=1), pd.concat([Xva, va[[TARGET]]], axis=1), feats)
            m = metrics(y_va, p, "val_")
            m.update({f"val_ap_region_{r}": v for r, v in ap_by_region(va, p).items()})
            cv = panel_cv(mk, trva, feats, splits)
            m.update({"cv_ap_mean": cv["ap_mean"], "cv_ap_std": cv["ap_std"], "cv_roc_auc_mean": cv["auc_mean"],
                      "cv_brier_mean": cv["brier_mean"], "cv_time_s": cv["time_s"], "fit_time_s": fit_s,
                      "predict_time_s": pred_s, **{f"cv_ap_fold{i + 1}": v for i, v in enumerate(cv["ap_folds"])}})
            mlflow.log_metrics({k: v for k, v in m.items() if np.isfinite(v)})
            sig = infer_signature(Xva, pipe.predict_proba(Xva)[:, 1])
            trusted = sio.get_untrusted_types(data=sio.dumps(pipe))
            mlflow.log_param("skops_trusted_types", ",".join(trusted))
            mlflow.sklearn.log_model(pipe, name="model", signature=sig, input_example=Xva.head(3),
                                     serialization_format="skops", skops_trusted_types=trusted)
            ids[name] = run.info.run_id
            rows.append({"run": name, "familia": fam, "etapa": stage, "run_id": run.info.run_id,
                         "val_ap": m["val_average_precision"], "val_auc": m["val_roc_auc"], "val_brier": m["val_brier"],
                         "cv_ap_mean": cv["ap_mean"], "cv_ap_std": cv["ap_std"], "fit_s": fit_s,
                         **{k: v for k, v in m.items() if "region" in k}})
            print(f"{name:30s} val_AP={m['val_average_precision']:.3f} AUC={m['val_roc_auc']:.3f} "
                  f"brier={m['val_brier']:.3f} cv_AP={cv['ap_mean']:.3f}+-{cv['ap_std']:.3f} fit={fit_s:.2f}s")
    out = pd.DataFrame(rows)
    REPORTS.mkdir(exist_ok=True)
    out.to_csv(REPORTS / "panel_sweep.csv", index=False)
    (REPORTS / "panel_sweep.md").write_text(md_table(out.round(4)), encoding="utf-8")
    print(f"{len(ids)} runs en '{EXPERIMENT_PANEL}'")


if __name__ == "__main__":
    main()
