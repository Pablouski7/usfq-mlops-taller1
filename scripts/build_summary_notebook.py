#!/usr/bin/env python3
"""Genera notebooks/00_Resumen_Taller1.ipynb (sin salidas). Se ejecuta aparte con nbconvert:

    jupyter nbconvert --to notebook --execute --inplace notebooks/00_Resumen_Taller1.ipynb

El notebook NO reentrena ni escribe archivos: lee el CSV versionado, consulta MLflow por API
(MLFLOW_TRACKING_URI, por defecto http://127.0.0.1:5000 con el paquete de tracking restaurado), carga los
modelos registrados y los artefactos exportados. Sigue el orden de la rubrica del taller.
"""
from pathlib import Path

import nbformat as nbf

NB = Path(__file__).resolve().parents[1] / "notebooks" / "00_Resumen_Taller1.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# Taller 1 MLOps: resumen ejecutable

**MMIA 6024 · USFQ · Pablo Herrera.** Clasificación binaria sobre los *Eventos Adversos de la Red Vial Estatal*
del Ecuador (MIT): estimar si un evento queda registrado con **circulación restringida** (un carril o cerrada)
frente a circulación normal.

Este notebook es la vista de entrega: **no reentrena ni escribe archivos**. Lee el CSV versionado, consulta el
tracking de MLflow por API, carga los modelos del Model Registry y comprueba los artefactos exportados. El código
que generó los runs está en `src/` (ver README, sección *Reproducir*).

| Rubrica | Sección |
|---|---|
| Problema y calidad de datos (10) | 1, 2 |
| Preparación y prevención de fuga (15) | 3 |
| Pipeline reproducible (20) | 4 |
| Tracking MLflow completo (25) | 5 |
| Comparación y selección (15) | 6, 7, 8 |
| Recuperación e inferencia (10) | 9 |
| Documentación y repositorio (5) | README, 10 |

**Requisito:** un servidor MLflow con el paquete de tracking restaurado (README, *Acceso a MLflow*):

```bash
sha256sum -c taller1_tracking_*.tar.gz.sha256 && tar -xzf taller1_tracking_*.tar.gz
mlflow server --host 127.0.0.1 --port 5000 --workers 1 \\
  --backend-store-uri "sqlite:///$PWD/tracking/mlflow.db" \\
  --serve-artifacts --artifacts-destination "$PWD/tracking/artifacts"
```
""")

code("""
import json, os, sys, warnings
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
warnings.filterwarnings("ignore")

import mlflow
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display
from mlflow import MlflowClient

from src import config as C
from src.data import load_data, temporal_split, xy
from src.utils import sha256_file

pd.set_option("display.max_columns", 50, "display.width", 200)
client = MlflowClient()
print("MLflow", mlflow.__version__, "| tracking:", mlflow.get_tracking_uri())
print("experimentos:", [e.name for e in client.search_experiments()])
""")

md("""
## 1. Problema y métrica principal

- **Objetivo** `restringida` = 1 si `circulación != CIRCULACIÓN NORMAL` en el registro del evento.
- **Uso previsto:** ejercicio de MLOps. Estima el estado de circulación *registrado*; no es una herramienta operativa.
- **Métrica principal: average precision (AP, área bajo la curva precisión-recall) en validación.** El objetivo está
  desbalanceado (15-28 % de positivos según la partición): accuracy y ROC-AUC pueden verse bien aunque el modelo falle
  en la clase minoritaria, mientras que AP se centra en la clase positiva y su línea base es la prevalencia. Se
  registran también ROC-AUC, F1, recall, precision (umbral 0,5) y Brier (calibración).
""")

md("""
## 2. Datos y calidad

- **Fuente:** capa ArcGIS «Eventos Adversos» del Ministerio de Infraestructura y Transporte (acceso público),
  `services6.arcgis.com/7VeuPjsMUY1CwfEq/arcgis/rest/services/Eventos_Adversos/FeatureServer/0`.
- **Licencia:** la capa no declara licencia (`licenseInfo` vacío). El uso se ampara en la LOTAIP 2023 (art. 7:
  derecho a copiar, analizar, reprocesar y reutilizar información pública; art. 4 num. 5 excluye información
  confidencial). Es una interpretación, no una licencia: por eso solo se versiona un CSV **sin datos personales**.
- **Snapshot** congelado el 2026-12-05 (488 registros crudos; 1 duplicado exacto eliminado). El JSON crudo, con
  nombres y usuarios, queda fuera del repo.
""")

code("""
df = load_data()
sha = sha256_file(C.DATA_CSV)
print("CSV:", C.DATA_CSV.relative_to(ROOT))
print("SHA-256:", sha, "| coincide con el publicado:", sha == C.DATA_SHA256)
print("filas:", len(df), "| columnas:", len(df.columns))
display(pd.DataFrame({"dtype": df.dtypes.astype(str), "faltantes": df.isna().sum(),
                      "% faltantes": (100 * df.isna().mean()).round(1), "valores_distintos": df.nunique()}))
""")

code("""
cols_dup = [c for c in df.columns if c != "objectid"]
clave = ["fecha_evento", "provincia", "tipo_de_evento", "tramo"]
print("duplicados exactos en el CSV (todas las columnas salvo objectid):", int(df.duplicated(cols_dup).sum()))
print("filas con posible duplicado (misma fecha, provincia, tipo y tramo; solo se reporta):",
      int(df.duplicated(clave, keep=False).sum()))
print("fechas atípicas anteriores a 2020:", int((df.fecha_evento < "2020-01-01").sum()))
print(f"objetivo: {int(df[C.TARGET].sum())} positivos de {len(df)} ({df[C.TARGET].mean():.1%})")
""")

md("""
## 3. Partición temporal y prevención de fuga

La partición es **temporal** por fecha del evento: el uso real es predecir eventos futuros, y una partición aleatoria
mezclaría pasado y futuro. Train hasta 2025-12-31, validación en el primer semestre de 2026, test desde 2026-07-01.
""")

code("""
parts = temporal_split(df)
display(pd.DataFrame([{"partición": k, "desde": v.fecha_evento.min(), "hasta": v.fecha_evento.max(), "filas": len(v),
                       "positivos": int(v[C.TARGET].sum()), "prevalencia": round(v[C.TARGET].mean(), 3)}
                      for k, v in parts.items()]))
tr_tramos = set(parts["train"].tramo.dropna())
print("filas de val/test cuyo tramo aparece en train:",
      {k: int(parts[k].tramo.isin(tr_tramos).sum()) for k in ("val", "test")})
""")

code("""
print("Entrada del modelo:", C.INPUT_COLUMNS)
print("Columnas prohibidas (fuga o datos personales) presentes en el CSV:",
      sorted(set(df.columns) & set(C.FORBIDDEN_COLUMNS)) or "ninguna")
print("¿El objetivo o el tramo entran al modelo?", C.TARGET in C.INPUT_COLUMNS or "tramo" in C.INPUT_COLUMNS)
""")

md("""
Medidas contra fuga:

1. **Columnas excluidas** porque se conocen *después* o *como consecuencia* del estado de circulación: situación del
   evento y acciones, recursos humanos y maquinaria desplegados, observaciones, y fechas de creación/edición del
   registro (no son la fecha del evento).
2. **Todo el preprocesamiento vive dentro del `Pipeline`** y se ajusta solo con train (la celda siguiente lo comprueba
   sobre el pipeline del candidato).
3. **Test se evalúa una sola vez** (`src/compare_select.py` se niega a repetirlo sin `--force`; `src/train.py` nunca
   carga test). La búsqueda ampliada con CV usa solo train+val.
""")

md("""
## 4. Pipeline reproducible

`src/pipeline.py`: `ColumnTransformer` con imputación (constante `OTRO` para categóricas, mediana con indicador para
numéricas), one-hot con agrupación de categorías infrecuentes (`min_frequency=5`, `handle_unknown`), `log1p` y
escalado de la distancia, escalado de coordenadas y features de fecha (mes y día de la semana en seno/coseno,
temporada lluviosa) mediante el transformador propio `DateFeatures`. Algoritmos: LogisticRegression, RandomForest y
HistGradientBoosting en la comparación base, y además ExtraTrees, SVC, kNN y RF calibrado en la búsqueda ampliada,
donde se prueban también features derivadas dentro del pipeline. Semilla global 42.
""")

code("""
URI_CAND = f"models:/{C.REGISTERED_MODEL}@{C.ALIAS_CANDIDATE}"
cand = mlflow.sklearn.load_model(URI_CAND)
display(cand)
X_tr, y_tr = xy(parts["train"])
prep = cand.named_steps["prep"]
imp = prep.named_transformers_["dist"].named_steps["imp"]
ohe = prep.named_transformers_["cat"].named_steps["ohe"]
print("mediana imputada == mediana de train:", np.isclose(imp.statistics_[0], X_tr["distancia_afectacion_m"].median()))
print("provincias aprendidas == provincias de train:", set(ohe.categories_[1]) == set(X_tr["provincia"].unique()))
""")

md("""
**Reproducibilidad.** Reentrenar la configuración candidata con el código actual, los mismos datos y la misma semilla
debe dar exactamente el modelo registrado en MLflow (el orden de columnas de la comparación base se fija con
`layout="base"`):
""")

code("""
from src.pipeline import CONFIGS, build_pipeline
name, fam, params = next(c for c in CONFIGS if c[0] == C.BASELINE_NAME)
refit = build_pipeline(fam, layout="base", **params).fit(X_tr, y_tr)
X_va, _ = xy(parts["val"])
print("máx. |Δ prob| reentrenado vs registrado (val):", float(np.abs(refit.predict_proba(X_va) - cand.predict_proba(X_va)).max()))
""")

md("""
## 5. Tracking en MLflow

Dos experimentos, uno por etapa de la selección: `taller1-mit-eventos-adversos` (comparación base: 7 runs de
entrenamiento con 3 LogisticRegression, 3 RandomForest y 1 HistGradientBoosting, y el run de evaluación en test) y
`taller1-optuna` (búsqueda ampliada con CV, sección 7). En la comparación base, cada run registra nombre, hiperparámetros (`clf__*`),
semilla, hash del dataset, tamaños por partición, versiones, métricas de validación, tiempos de ajuste y predicción,
tags, artefactos de evaluación (matriz de confusión, curva PR, `classification_report`) y el pipeline completo con
firma y ejemplo de entrada (serialización skops).
""")

code("""
exp1 = client.get_experiment_by_name(C.EXPERIMENT)
runs1 = mlflow.search_runs([exp1.experiment_id], filter_string="tags.stage = 'candidate-training'",
                           order_by=["metrics.val_average_precision DESC"])
cols = ["tags.mlflow.runName", "params.model_family", "params.seed", "params.data_sha256",
        "params.n_train", "params.pos_train", "params.n_val", "params.pos_val"]
display(runs1[cols].rename(columns=lambda c: c.split(".", 1)[-1]))
print("todos con el hash publicado:", (runs1["params.data_sha256"] == C.DATA_SHA256).all(),
      "| semilla única:", runs1["params.seed"].unique().tolist())
""")

code("""
r0 = client.get_run(runs1.iloc[0]["run_id"])
print("run:", r0.info.run_name, r0.info.run_id)
print("hiperparámetros:", {k: v for k, v in r0.data.params.items() if k.startswith("clf__")})
print("tags:", {k: v for k, v in r0.data.tags.items() if not k.startswith("mlflow.")})
print("artefactos:", [a.path for a in client.list_artifacts(r0.info.run_id, "evaluacion")])
info = mlflow.models.get_model_info(f"runs:/{r0.info.run_id}/model")
print("firma (entradas):", info.signature.inputs)
print("firma (salida):", info.signature.outputs)
print("ejemplo de entrada guardado:", info.saved_input_example_info)
""")

code("""
local = mlflow.artifacts.download_artifacts(run_id=r0.info.run_id, artifact_path="evaluacion/pr_curve_val.png")
display(Image(local, width=420))
""")

md("""
## 6. Comparación base y selección (por API)

**Criterio** (fijado en `src/config.py` y `src/compare_select.py`): (1) máximo `val_average_precision`; (2) se
consideran empatados los runs a menos de 0,01 de ese máximo (con 20 positivos en val, menos es ruido); (3) dentro de
la banda, el de menor complejidad (logreg < hgb < rf) y luego el de menor `fit_time_s` (costo).
""")

code("""
from src.compare_select import comparison_table, select
tab = comparison_table()
display(tab.drop(columns=["run_id"]).round(3))
row, band = select(tab)
print("banda de empate:", band["runName"].tolist())
print(f"candidato: {row['runName']} | val AP {row['val_average_precision']:.3f} | ROC-AUC {row['val_roc_auc']:.3f} "
      f"| recall {row['val_recall']:.2f} | fit {row['fit_time_s']:.2f} s | prevalencia val {runs1['metrics.val_prevalence'].iloc[0]:.3f}")
""")

md("""
**Justificación.** El RandomForest `rf-n200-d5-balanced` tiene el mayor AP en validación (0,397 frente a una
prevalencia de 0,171) sin empates dentro de la banda, así que el desempate por complejidad no actúa. Es más costoso
que la regresión logística (≈0,7 s frente a ≈0,03 s de ajuste), pero sigue siendo trivial a esta escala, y su
profundidad limitada (5) y `min_samples_leaf=3` controlan el sobreajuste mejor que el RF sin límite, que tiene mucho
menos recall (0,15). La misma comparación en la UI de MLflow:
""")

code("""
for f in ("mlflow_ui_runs_list.png", "mlflow_ui_compare_runs.png", "mlflow_ui_registered_model.png"):
    print(f); display(Image(ROOT / "reports" / "figures" / f, width=900))
""")

md("""
## 7. Búsqueda ampliada con CV temporal y decisión final (sin usar test)

Con 20 positivos en val, elegir con un único corte es frágil. Para comprobar si existía un modelo
significativamente mejor se amplía la búsqueda con **CV temporal de ventana creciente** (4 folds, `src/cv.py`) sobre
**train+val**, sin tocar test. Criterio fijado antes de buscar: una alternativa solo reemplaza al candidato base si
`CV-AP(alt) - CV-AP(base) >= max(std_base, std_alt)`. Experimento `taller1-optuna`: candidato base + 10
configuraciones de barrido + 21 ablaciones de features + 150 trials Optuna (TPE, semilla 42) + run final.
""")

code("""
exp2 = client.get_experiment_by_name(C.EXPERIMENT_SEARCH)
r2 = mlflow.search_runs([exp2.experiment_id])
print("runs en", C.EXPERIMENT_SEARCH, ":", len(r2))
display(r2["tags.stage"].value_counts().rename("runs").to_frame())
cv = r2[r2["tags.stage"].isin(["baseline", "sweep", "ablation", "optuna-trial"])]
best = (cv.sort_values("metrics.cv_ap_mean", ascending=False).groupby("params.model_family").head(1)
          [["tags.mlflow.runName", "tags.stage", "params.model_family", "metrics.cv_ap_mean", "metrics.cv_ap_std",
            "metrics.cv_roc_auc_mean", "metrics.cv_brier_mean", "metrics.cv_time_s"]])
base = cv[cv["tags.mlflow.runName"] == C.BASELINE_NAME].iloc[0]
display(Markdown(f"**Candidato base con la misma CV:** CV-AP {base['metrics.cv_ap_mean']:.3f} ± {base['metrics.cv_ap_std']:.3f}"))
display(best.rename(columns=lambda c: c.split(".", 1)[-1]).round(3).reset_index(drop=True))
""")

code("""
from src.select_search import decide
fold = lambda r: {f"cv_ap_fold{i}": r[f"metrics.cv_ap_fold{i}"] for i in range(1, 5)}
top = cv.sort_values(["metrics.cv_ap_mean", "metrics.cv_ap_std"], ascending=[False, True]).iloc[0]
d = decide({"cv_ap_mean": base["metrics.cv_ap_mean"], "cv_ap_std": base["metrics.cv_ap_std"], **fold(base)},
           {"cv_ap_mean": top["metrics.cv_ap_mean"], "cv_ap_std": top["metrics.cv_ap_std"], **fold(top)})
print("mejor CV-AP:", top["tags.mlflow.runName"], round(top["metrics.cv_ap_mean"], 3), "±", round(top["metrics.cv_ap_std"], 3))
print(f"ganancia {d['gain']:.3f} | umbral {d['threshold']:.3f} | mejora en {d['folds_better']}/4 folds | significativa: {d['significant']}")
for alias in (C.ALIAS_CANDIDATE, C.ALIAS_ALT):
    mv = client.get_model_version_by_alias(C.REGISTERED_MODEL, alias)
    print(f"{C.REGISTERED_MODEL}@{alias} -> v{mv.version} (run {mv.run_id[:8]})")
""")

code("""
for f in ("search_cv_comparison.png", "search_ap_por_fold.png", "optuna_history.png"):
    display(Image(ROOT / "reports" / "figures" / f, width=650))
""")

md("""
**Decisión final.** El mejor CV-AP (trial 145, HGB con features derivadas) gana 0,23 al candidato base, pero su
desviación entre folds (0,27) es mayor que la ganancia: **sin mejora significativa**. El modelo seleccionado sigue
siendo el RandomForest (v1, alias `candidate`): más simple y con la misma evidencia. El HGB queda registrado como
mejor alternativa (v2, alias `optuna-candidate`). El CV-AP de 0,53 es optimista: es el máximo de 150 trials sobre
folds con 5 a 17 positivos.
""")

md("""
## 8. Evaluación en test reservado
""")

code("""
ev = client.search_runs([exp1.experiment_id], "tags.stage = 'test-evaluation'")
assert len(ev) == 1, "debe existir exactamente una evaluación en test del modelo seleccionado"
ev = ev[0]
print("run:", ev.info.run_name, "| modelo evaluado:", ev.data.params["candidate"], "| n_test:", ev.data.params["n_test"])
display(pd.Series({k: round(v, 3) for k, v in ev.data.metrics.items() if k.startswith("test_")}).to_frame("test"))
display(Image(mlflow.artifacts.download_artifacts(run_id=ev.info.run_id,
                                                  artifact_path="evaluacion/confusion_matrix_test.png"), width=360))
fin = client.search_runs([exp2.experiment_id], "tags.stage = 'final-candidate'")[0]
print("control no ciego de la alternativa (v2):",
      {k.replace("_observed", ""): round(v, 3) for k, v in fin.data.metrics.items() if k.endswith("_observed")})
""")

md("""
**Lectura.** En test el AP del modelo seleccionado (0,249) no supera la prevalencia (0,278) y el ROC-AUC es 0,43: el
modelo no generaliza. Causas probables: pocos datos (273 filas y 41 positivos en train), cambio de prevalencia (15 % en
train, 28 % en test; chi-cuadrado p=0,008 en el EDA), cambio de composición (más derrumbes, provincias nuevas) y una
capa que admite edición pública. No se ajustó nada después de ver test.

**Orden y transparencia.** El test del modelo seleccionado se calculó al cerrar la comparación base, antes de la
búsqueda ampliada; por eso esa búsqueda usa solo train+val con un criterio fijado de antemano, y el test de la
alternativa (AP 0,241) se reporta como control no ciego, sin participar en la decisión. Tampoco supera al azar.
""")

md("""
## 9. Recuperación desde MLflow e inferencia sin reentrenar
""")

code("""
from src.infer import new_records
X_new = new_records()
display(X_new)
p_sk = mlflow.sklearn.load_model(URI_CAND).predict_proba(X_new)[:, 1]
p_pyfunc = mlflow.pyfunc.load_model(URI_CAND).predict(X_new)
out = X_new[["provincia", "tipo_de_evento"]].assign(prob_restringida=p_sk.round(4), pred_umbral_05=p_pyfunc)
display(out)
""")

code("""
import joblib
exp_dir = ROOT / "exports"
print("archivos exportados:", sorted(p.name for p in exp_dir.iterdir() if p.is_file()))
meta = json.loads((exp_dir / "metadata.json").read_text())
schema = json.loads((exp_dir / "schema.json").read_text())
print("modelo:", meta["model_uri"], "v" + meta["model_version"], "| run:", meta["run_name"], "| hash:", meta["dataset_hash"][:12], "...")
print("esquema de entrada:", schema["input_columns"], "| salida:", schema["output"])
p_joblib = joblib.load(exp_dir / "model.joblib").predict_proba(X_new)[:, 1]
p_export = mlflow.sklearn.load_model(str(exp_dir / "mlflow_model")).predict_proba(X_new)[:, 1]
print("paridad registro / model.joblib / mlflow_model exportado:",
      np.allclose(p_sk, p_joblib, atol=1e-12) and np.allclose(p_sk, p_export, atol=1e-12))
""")

md("""
## 10. Conclusiones y limitaciones

- El pipeline es reproducible (semilla, hash, versiones fijadas, preprocesamiento dentro del `Pipeline`, pruebas) y
  trazable de punta a punta en MLflow: 7 + 185 runs, modelo registrado con aliases y exportación para FastAPI.
- El modelo **no es útil en producción**: no supera al azar en test. La búsqueda ampliada mejora la CV pero no de
  forma significativa, y su mejor alternativa tampoco supera al azar en test.
- Limitaciones de datos: capa viva y editable públicamente, cargas retroactivas, 33 fechas anteriores a 2020,
  24 filas con posible duplicado no eliminadas, umbral 0,5 sin optimizar.
- Siguiente paso (semana 2): servir `exports/` (pipeline + `schema.json` + `features.py`) con FastAPI.
- Todas las decisiones, con la alternativa descartada y su justificación, están en la sección 12 del README.
- Uso de IA generativa: se utilizó **Hermes Agent** (con modelos Claude de Anthropic) como agente principal de
  asistencia en la implementación; las decisiones y resultados fueron revisados por el estudiante (README, sección 13).
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
NB.parent.mkdir(exist_ok=True)
nbf.write(nb, NB)
print("escrito", NB)
