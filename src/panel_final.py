"""Candidato final del panel: reajuste en train+val, registro (v1, alias `candidate`) y evaluacion UNICA en test.

El test se evalua una sola vez (se niega a repetir sin --force). Aplica la decision de
`reports/panel_optuna_summary.json` (criterio fijado en src/config.py).
"""
import argparse
import json
import platform

import mlflow
import numpy as np
import pandas as pd
import skops.io as sio
import sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature

from src.config import EXPERIMENT_PANEL, REGISTERED_PANEL, REPORTS, ROOT, SEED
from src.panel import FEATURES_MAIN, FEATURES_NOWCAST, TARGET, load_panel
from src.panel_models import (HGB_BASE, SPECS, Climatology, ap_by_region, build_panel_pipeline, metrics,
                              persistence_score, to_float)
from src.panel_train import data_hashes, tags
from sklearn.metrics import average_precision_score


def boot_ci(df, p, reps=500):
    """IC 95% del AP por bootstrap de SEMANAS (bloques; preserva la dependencia entre cantones)."""
    rng = np.random.default_rng(SEED)
    weeks = df["semana"].to_numpy()
    uw = np.unique(weeks)
    idx = {w: np.where(weeks == w)[0] for w in uw}
    y = df[TARGET].to_numpy()
    out = []
    for _ in range(reps):
        sel = np.concatenate([idx[w] for w in rng.choice(uw, len(uw))])
        if 0 < y[sel].sum() < len(sel):
            out.append(average_precision_score(y[sel], p[sel]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="repetir la evaluacion en test")
    force = ap.parse_args().force
    summ = json.loads((REPORTS / "panel_optuna_summary.json").read_text(encoding="utf-8"))
    sweep = pd.read_csv(REPORTS / "panel_sweep.csv")
    client = MlflowClient()
    mlflow.set_experiment(EXPERIMENT_PANEL)
    exp = client.get_experiment_by_name(EXPERIMENT_PANEL)
    prev = client.search_runs([exp.experiment_id], "tags.stage = 'final-test-once'")
    if prev and not force:
        raise SystemExit(f"Ya existe evaluacion en test ({prev[0].info.run_id}); usa --force para repetir.")

    fam = summ["familia"]
    if summ["mejora_real"]:
        name, params, source = f"{fam}-optuna-trial{summ['optuna_best_trial']}", summ["best_params"], "optuna"
    else:
        spec = next(s for s in SPECS if s[0] == summ["incumbente"])
        name, params, source = spec[0], spec[3], "incumbente-barrido"
    print(f"candidato final: {name} ({source}) params={params}")

    panel, _ = load_panel(ROOT)
    trva = panel[panel["particion"].isin(["train", "val"])].copy()
    te = panel[panel["particion"] == "test"].copy()           # primera (y unica) vez que se usa
    y_te = te[TARGET].to_numpy().astype(int)

    def fitted(feats, fam=fam, params=params):
        pipe = build_panel_pipeline(fam, feats, **params)
        pipe.fit(to_float(trva, feats), trva[TARGET].astype(int))
        return pipe

    pipe = fitted(FEATURES_MAIN)
    Xte = to_float(te, FEATURES_MAIN)
    p = pipe.predict_proba(Xte)[:, 1]
    res = {"candidato": name, "origen": source, "params": params}
    res["modelo"] = {**metrics(y_te, p, "test_"), "ap_ic95": boot_ci(te, p), "ap_por_region": ap_by_region(te, p)}
    p_per = persistence_score(te)
    clim = Climatology().fit(trva)
    p_clim = clim.score(te)
    res["persistencia"] = {**metrics(y_te, p_per, "test_"), "ap_ic95": boot_ci(te, p_per)}
    res["climatologia"] = {**metrics(y_te, p_clim, "test_"), "ap_ic95": boot_ci(te, p_clim)}
    # variante nowcast (cota superior de un pronostico de lluvia perfecto): HGB base con lluvia de la semana t
    pipe_nc = fitted(FEATURES_NOWCAST, "hgb", HGB_BASE)
    p_nc = pipe_nc.predict_proba(to_float(te, FEATURES_NOWCAST))[:, 1]
    res["nowcast_hgb"] = {**metrics(y_te, p_nc, "test_"), "ap_ic95": boot_ci(te, p_nc)}
    pipe_nr = fitted([f for f in FEATURES_MAIN if not f.startswith("rain")], "hgb", HGB_BASE)
    p_nr = pipe_nr.predict_proba(to_float(te, [f for f in FEATURES_MAIN if not f.startswith("rain")]))[:, 1]
    res["hgb_sin_lluvia"] = {**metrics(y_te, p_nr, "test_"), "ap_ic95": boot_ci(te, p_nr)}
    res["n_test"], res["pos_test"] = int(len(te)), int(y_te.sum())
    res["semanas_test"] = int(te["semana"].nunique())
    res["prevalencia_por_particion"] = {k: float(v) for k, v in panel[panel["particion"].isin(["train", "val", "test"])]
                                        .groupby("particion")[TARGET].mean().items()}

    with mlflow.start_run(run_name=f"final-{name}") as run:
        mlflow.set_tags(tags("final-test-once", {"model_family": fam, "origen": source,
                                                  "split": "ajustado en train+val; test evaluado UNA vez"}))
        mlflow.log_params({"seed": SEED, "python": platform.python_version(), "sklearn": sklearn.__version__,
                           "model_family": fam, "fitted_on": "train+val", "n_fit": len(trva),
                           "n_test": len(te), "pos_test": int(y_te.sum()), "features": ",".join(FEATURES_MAIN),
                           **{f"clf__{k}": str(v) for k, v in params.items()},
                           **{f"sha256_{k[:6]}": v[:16] for k, v in data_hashes().items()}})
        flat = {}
        for k, section in (("", res["modelo"]), ("persistencia_", res["persistencia"]),
                           ("climatologia_", res["climatologia"]), ("nowcast_", res["nowcast_hgb"]),
                           ("sinlluvia_", res["hgb_sin_lluvia"])):
            for m, v in section.items():
                if isinstance(v, float):
                    flat[f"{k}{m}"] = v
        flat.update({f"test_ap_region_{r}": v for r, v in res["modelo"]["ap_por_region"].items() if np.isfinite(v)})
        flat["test_ap_ic95_lo"], flat["test_ap_ic95_hi"] = res["modelo"]["ap_ic95"]
        mlflow.log_metrics(flat)
        Xtv = to_float(trva, FEATURES_MAIN)
        sig = infer_signature(Xtv, pipe.predict_proba(Xtv)[:, 1])
        trusted = sio.get_untrusted_types(data=sio.dumps(pipe))
        mlflow.log_param("skops_trusted_types", ",".join(trusted))
        mlflow.sklearn.log_model(pipe, name="model", signature=sig, input_example=Xtv.head(3),
                                 serialization_format="skops", skops_trusted_types=trusted)
        mv = mlflow.register_model(f"runs:/{run.info.run_id}/model", REGISTERED_PANEL)
        client.set_registered_model_alias(REGISTERED_PANEL, "candidate", mv.version)
        client.set_model_version_tag(REGISTERED_PANEL, mv.version, "candidato", name)
        res["run_id"], res["model_version"] = run.info.run_id, mv.version
        mlflow.log_text(json.dumps(res, indent=2, ensure_ascii=False), "test_once.json")
    (REPORTS / "panel_test_once.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"registrado {REGISTERED_PANEL} v{mv.version} alias candidate (run {run.info.run_id})")


if __name__ == "__main__":
    main()
