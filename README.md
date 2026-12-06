# Taller 1 MLOps (USFQ MMIA 6024): pipeline reproducible con MLflow

Clasificación binaria sobre los **Eventos Adversos de la Red Vial Estatal del Ecuador** (Ministerio de
Infraestructura y Transporte, MIT): dado un evento (zonal, provincia, tipo, distancia afectada, coordenadas, fecha),
estimar si el registro indica **circulación restringida** (`HABILITADA UN CARRIL` o `CERRADA`) frente a
`CIRCULACIÓN NORMAL`.

**Uso previsto y límites.** Es un ejercicio de MLOps (tracking, comparación, registro, recuperación y exportación).
Estima el estado de circulación *registrado*; no pronostica cierres de vías ni es una herramienta operativa. El
desempeño en test es pobre (sección 8) y no debe usarse para decisiones reales.

**Empieza por aquí:** [`notebooks/00_Resumen_Taller1.ipynb`](notebooks/00_Resumen_Taller1.ipynb) recorre toda la
entrega en el orden de la rúbrica. Está ejecutado contra el tracking restaurado y no reentrena ni escribe archivos.

## Mapa de la entrega

| Rúbrica | Evidencia |
|---|---|
| Problema y calidad de datos (10) | secciones 1-2, `reports/data_quality.json`, `notebooks/01_EDA.ipynb` |
| Preparación y prevención de fuga (15) | sección 3, `src/data.py`, `src/config.py` (`FORBIDDEN_COLUMNS`), `tests/` |
| Pipeline reproducible (20) | sección 4, `src/pipeline.py`, `src/features.py`, `requirements*.txt`, sección 10 |
| Tracking MLflow completo (25) | sección 5, paquete de tracking (sección 9), `scripts/verify_tracking.py` |
| Comparación y selección (15) | secciones 6-8, `reports/runs_comparison.md`, `reports/search_comparison.md`, capturas de la UI |
| Recuperación e inferencia (10) | sección 9, `src/infer.py`, `reports/inference_example.json`, `exports/` |
| Documentación y repositorio (5) | este README, `notebooks/00_Resumen_Taller1.ipynb` |
| Justificación de todas las decisiones | sección 12 (decisión, alternativa descartada y motivo) |

**Flujo en una línea:** datos saneados con hash → partición temporal → pipeline sklearn → comparación base de
7 runs en validación → búsqueda ampliada con CV temporal (barrido, ablación de features y Optuna) para comprobar si
había algo significativamente mejor → decisión final (`candidate`) → evaluación en test → recuperación desde el
Model Registry y exportación para FastAPI.

## 1. Problema, fuente y licencia

- **Métrica principal: `average_precision` (AP, área bajo la curva precisión-recall).** El objetivo está
  desbalanceado (15-28 % de positivos según la partición): accuracy y ROC-AUC pueden verse bien aunque el modelo
  falle en la clase minoritaria; AP se centra en la clase positiva y su línea base es la prevalencia. Se registran
  además ROC-AUC, F1, recall y precision (umbral 0,5), Brier y la prevalencia.
- **Fuente:** capa ArcGIS «Eventos Adversos»,
  https://services6.arcgis.com/7VeuPjsMUY1CwfEq/arcgis/rest/services/Eventos_Adversos/FeatureServer/0
  (ítem `ee838fd5d8fc4e17a8152b3f1c8bd079`, organización «Ministerio de Infraestructura y Transporte», acceso público).
- **Licencia: la capa no declara licencia explícita** (`licenseInfo` vacío). El uso se ampara en la **LOTAIP 2023**
  (Registro Oficial 2S 245, 7-feb-2023), art. 7: el derecho de acceso «comprende el derecho a buscar, acceder,
  solicitar, investigar, difundir, recibir, copiar, analizar, reprocesar, reutilizar y redistribuir información»;
  el art. 4 num. 1 define datos abiertos y el art. 4 num. 5 excluye la información confidencial (datos personales).
  Es una interpretación del estudiante, no una licencia: por eso solo se redistribuye una versión **sin datos
  personales**.
- **Snapshot** congelado el 2026-12-05 (488 registros; 483 el 9-nov). La capa está viva y admite edición pública
  (capabilities Create/Update), lo que limita su integridad. La etiqueta `circulaci_n` es el estado informado al
  registrar el evento: al comparar snapshots del 7-oct, 9-nov y 3-dic de 2026, ninguno de los 378 registros comunes
  cambió de estado ni de otro campo. La capa crece por cargas retroactivas: 66 de los 110 eventos añadidos desde el
  7-oct tienen fecha anterior a esa descarga.
- El JSON crudo contiene datos personales (nombre de quien registra, usuarios) y **no está en el repo**.

## 2. Datos preparados y calidad

`data/raw/mit_eventos_adversos_20261205.csv` (generado por `src/prepare_data.py` desde el JSON privado): 487 filas
(488 crudas menos 1 duplicado exacto), **SHA-256 `a5739cdb39f44dad2de9035e45b9af8a4120bfcef489331e3514c990680b7984`**.
El mismo hash está en `src/config.py` (`DATA_SHA256`), en el parámetro `data_sha256` de los runs y en
`exports/metadata.json`; `tests/test_entrega.py` lo comprueba.

| columna | tipo | rol |
|---|---|---|
| `objectid` | int | identificador interno; no es feature |
| `fecha_evento` | texto ISO (fecha local Ecuador) | feature (mes, día de semana, temporada lluviosa) y base de la partición |
| `zonal`, `provincia`, `tipo_de_evento` | texto | features categóricas (`other` se unifica con `OTRO`) |
| `distancia_afectacion_m`, `lon`, `lat` | float | features numéricas |
| `tramo` | texto | **no es feature** (alta cardinalidad); solo para analizar solapes entre particiones |
| `restringida` | 0/1 | objetivo: `circulación != CIRCULACIÓN NORMAL` |

Calidad (`reports/data_quality.json`, `python -m src.data_quality`):

- **Faltantes:** `distancia_afectacion_m` 52 (10,7 %), `lon`/`lat` 16 (3,3 %), `tramo` 8. Se imputan dentro del pipeline.
- **Duplicados:** sin ID real de siniestro, *exacto* = todas las columnas salvo `objectid` (1 eliminado);
  *probable* = misma fecha, provincia, tipo y tramo (24 filas; solo se reporta y, al compartir fecha, quedan en la
  misma partición).
- **Objetivo:** 88 positivos de 487 (18,1 %). Atípicos: 33 fechas anteriores a 2020 y un centinela `lat` = -89,99998
  (1 fila, no corregido).
- **Eliminado por datos personales:** `nombre_de_la_persona_que_realiz`, `Creator`, `Editor`, `Creator_1`,
  `Editor_1`, `globalid` y los textos libres (`observaciones`, `situaci_n_del_evento_other`, `recurso_humano_*`,
  `los_recursos_humanos_asignados`, `equipos_de_maquinaria_pesada_ut`, `la_maquinaria_pesada_empleada_d`,
  `en_caso_de_requerirse_indique_l`).
- **EDA:** [`notebooks/01_EDA.ipynb`](notebooks/01_EDA.ipynb), con figuras en `reports/figures/eda_*.png`. Las
  asociaciones con el objetivo se calculan solo con train. Hallazgos: la prevalencia sube (train 15,0 %, val 17,1 %,
  test 27,8 %; test frente a train+val, chi-cuadrado p=0,008); julio de 2025 parece una carga masiva (104 filas en
  20 días, prevalencia 7,7 % frente a 20,9 % en el resto); cambia la composición (socavación pasa de 19,4 % de las
  filas en train a 2,1 % en test y derrumbe de 15,4 % a 39,2 %; en test aparecen 3 provincias no vistas en train);
  la señal es débil: la tasa por provincia y zonal es estable entre train y val (r de 0,87 a 0,88), la del tipo de
  evento no (0,21).

## 3. Partición y prevención de fuga

Partición **temporal** por fecha del evento (el uso real es predecir eventos futuros; una partición aleatoria
mezclaría pasado y futuro y sobrestimaría el desempeño):

| partición | rango | filas | positivos | prevalencia |
|---|---|---|---|---|
| train | <= 2025-12-31 | 273 | 41 | 15,0 % |
| val | 2026-01-01..2026-06-30 | 117 | 20 | 17,1 % |
| test | >= 2026-07-01 | 97 | 27 | 27,8 % |

- **Excluidas por fuga** (se conocen *después* o *como consecuencia* del estado de circulación):
  `situaci_n_del_evento` (acciones ejecutadas o por ejecutar), recursos humanos y maquinaria desplegados,
  `observaciones` y `CreationDate*`/`EditDate*` (fechas de captura o edición, no del evento). La lista está en
  `FORBIDDEN_COLUMNS` y las pruebas verifican que no esté en el CSV ni en la entrada del modelo.
- Imputación, codificación, escalado y features de fecha viven dentro de un `sklearn.Pipeline` que se **ajusta solo
  con los datos de entrenamiento** de cada ajuste (`tests/test_pipeline.py` comprueba que la mediana y las
  categorías aprendidas son las de train; en la CV, cada fold reajusta el pipeline completo).
- Validación y CV sirven para elegir; **test no interviene en ninguna selección**. `src/train.py` y la búsqueda con
  CV nunca cargan test, y los scripts que lo usan se niegan a repetir la evaluación sin `--force`.
- Solape de tramos: 0 filas de val y 1 de test comparten tramo con train.

## 4. Pipeline (`src/pipeline.py`, `src/features.py`)

`ColumnTransformer` con: categóricas → imputación constante `OTRO` + one-hot (`min_frequency=5`,
`handle_unknown="infrequent_if_exist"`); distancia → mediana con indicador de faltante + `log1p` + escalado;
coordenadas → mediana con indicador + escalado; fecha → `DateFeatures` (mes y día de la semana en seno/coseno,
temporada lluviosa; no usa el año para no extrapolar). En la búsqueda ampliada se añaden, también dentro del
pipeline, features derivadas opcionales: macro-categoría del tipo de evento, región, interacción
macro x temporada, bins de distancia, clúster espacial KMeans y `TargetEncoder` con cross-fitting.

Algoritmos evaluados: LogisticRegression (L1, L2, elasticnet), RandomForest, ExtraTrees, HistGradientBoosting, SVC,
kNN y RandomForest calibrado. Semilla global 42.

El orden de los bloques de columnas se fija con `layout`: `base` (cat, dist, coords, fecha) en la comparación base y
`cv` en la búsqueda ampliada. El orden importa en RandomForest (submuestreo de features), y `tests/test_entrega.py`
comprueba que reentrenar el modelo seleccionado con el código actual reproduce exactamente (tolerancia 1e-12) las
probabilidades del modelo exportado.

## 5. Tracking en MLflow

Dos experimentos, uno por etapa de la selección:

- `taller1-mit-eventos-adversos` (comparación base, `src/train.py`): **7 runs de entrenamiento** (3
  LogisticRegression, 3 RandomForest, 1 HistGradientBoosting) y el run de evaluación en test. Cada run registra:
  nombre; parámetros (hiperparámetros `clf__*`, `seed`, `data_sha256`, tamaños y positivos por partición, versiones
  de Python y scikit-learn, `complexity_rank`); métricas de validación (`val_*`) y tiempos (`fit_time_s`,
  `predict_time_s`); tags (dataset, autor, curso, partición, `stage`, familia, métrica principal); artefactos de
  evaluación (matriz de confusión, curva PR y `classification_report` JSON); y el pipeline completo
  (`mlflow.sklearn.log_model`, serialización **skops** como en el laboratorio del curso, con `signature` e
  `input_example`). skops exige declarar como confiables los tipos propios (`src.features.*`, `numpy.dtype`); se
  calculan con `skops.io.get_untrusted_types` y se guardan en el parámetro `skops_trusted_types`.
- `taller1-optuna` (búsqueda ampliada, `src/sweep.py`, `src/optimize.py`, `src/select_search.py`): 185 runs con
  métricas por fold (`cv_ap_fold1..4`), media y desviación, hiperparámetros y flags de features (`feat__*`); los
  runs llevan el tag `iteration=2` (etapa 2). El run final guarda el modelo con firma y ejemplo, artefactos de
  evaluación y figuras.

Los runs registrados conservan como `mlflow.source.name` los nombres de script con que se ejecutaron en Pandora
(`sweep_iter2.py` y `select_iter2.py`, hoy `src/sweep.py` y `src/select_search.py`).

## 6. Comparación base (validación simple, `src/compare_select.py`)

Comparación por API con `mlflow.search_runs` ([`reports/runs_comparison.md`](reports/runs_comparison.md)) y en la UI
(`reports/figures/mlflow_ui_runs_list.png`, `mlflow_ui_compare_runs.png`, `mlflow_ui_registered_model.png`):

| run | AP val | ROC-AUC | recall | precision | Brier | fit (s) |
|---|---|---|---|---|---|---|
| **rf-n200-d5-balanced** | **0,397** | 0,690 | 0,65 | 0,236 | 0,221 | 0,72 |
| rf-n100-dNone-sinpeso | 0,372 | 0,669 | 0,15 | 0,750 | 0,147 | 0,22 |
| logreg-C1-balanced | 0,351 | 0,688 | 0,65 | 0,224 | 0,288 | 0,03 |
| rf-n300-d10-balanced | 0,343 | 0,660 | 0,35 | 0,280 | 0,181 | 0,79 |
| logreg-C1-sinpeso | 0,339 | 0,669 | 0,30 | 0,316 | 0,198 | 0,04 |
| logreg-C0.1-balanced | 0,319 | 0,680 | 0,85 | 0,239 | 0,291 | 0,03 |
| hgb-lr0.05-d3-balanced | 0,262 | 0,636 | 0,65 | 0,241 | 0,269 | 0,12 |

Prevalencia en val: 0,171 (AP de un clasificador al azar).

**Criterio explícito:** (1) máximo `val_average_precision`; (2) se consideran empatados los runs a menos de 0,01 de
ese máximo (con 20 positivos en val, menos que eso es ruido); (3) dentro de esa banda, el de menor complejidad
(logreg < hgb < rf) y luego el de menor `fit_time_s` (costo). **Resultado: `rf-n200-d5-balanced`**, sin empates en la
banda. Desempeño: mejor AP y recall alto. Complejidad: 200 árboles de profundidad 5, más regularizado que el RF sin
límite (que tiene recall 0,15). Costo: 0,7 s de ajuste y 0,05 s de predicción, irrelevante a esta escala. Se
registra como `mit-circulacion-restringida` **versión 1**.

## 7. Búsqueda ampliada con CV temporal y decisión final (`src/cv.py`, `src/sweep.py`, `src/optimize.py`, `src/select_search.py`)

Con 20 positivos en val, elegir con un único corte es frágil. Para comprobar si existía un modelo
significativamente mejor, la búsqueda se amplía con **validación cruzada temporal de ventana creciente** sobre
**train+val (fechas <= 2026-06-30)**, sin tocar test (`TimeSeriesSplit(4)` con fronteras corridas hasta un cambio de
fecha, para que train sea estrictamente anterior a cada fold; `tests/test_cv.py` lo verifica):

| fold | train (filas) | validación | filas | positivos |
|---|---|---|---|---|
| 1 | 78 | 2025-01-16..2025-07-03 | 91 | 15 |
| 2 | 169 | 2025-07-04..2025-08-20 | 65 | 10 |
| 3 | 234 | 2025-08-21..2026-03-03 | 79 | 5 |
| 4 | 313 | 2026-03-04..2026-06-09 | 77 | 17 |

**Criterio fijado antes de buscar** (`src/config.py`): gana el mayor CV-AP medio; solo es mejora real si
`CV-AP(alternativa) - CV-AP(candidato base) >= 1 x max(std_base, std_alternativa)`. Si no, «sin mejora
significativa» y se conserva el modelo más simple ya seleccionado.

Qué se evaluó (185 runs): barrido de 11 configuraciones (candidato base incluido) de LogisticRegression
L1/L2/elasticnet, RandomForest, ExtraTrees, HistGradientBoosting, SVC, kNN y RF calibrado; 21 ablaciones de features;
y un estudio Optuna de 150 trials (`TPESampler(seed=42)`, sin pruner) sobre SVC, HGB y LogReg con flags de features.
Cada trial es un run hijo; el run padre guarda historial, importancias y mejor especificación.

| modelo | CV-AP | CV ROC-AUC | CV Brier |
|---|---|---|---|
| candidato base `rf-n200-d5-balanced` | 0,303 ± 0,107 | 0,669 | 0,165 |
| barrido: SVC rbf C=1 balanced | 0,422 ± 0,157 | 0,702 | 0,124 |
| barrido: HGB (lr 0,05, depth 3) | 0,351 ± 0,059 | 0,687 | 0,171 |
| barrido: LogReg L2 C=1 balanced | 0,347 ± 0,143 | 0,637 | 0,201 |
| RF + clúster espacial (ablación) | 0,396 ± 0,111 | 0,724 | 0,162 |
| Optuna mejor SVC (trial 36) | 0,521 ± 0,115 | 0,794 | 0,113 |
| Optuna mejor HGB (trial 145) | **0,535 ± 0,267** | 0,769 | 0,135 |

Detalle en [`reports/search_comparison.md`](reports/search_comparison.md), `reports/optuna_summary.json` y
`reports/figures/search_*.png`, `optuna_*.png`.

**Decisión final:** el trial 145 (HGB con macro, interacción, bins, clúster y target encoding) gana 0,232 al
candidato base y mejora en 3 de 4 folds, pero el umbral es 0,267 (su propia desviación entre folds): **sin mejora
significativa**. El modelo seleccionado es `rf-n200-d5-balanced` (**v1, alias `candidate`**); el HGB queda
registrado como mejor alternativa (**v2, alias `optuna-candidate`**) y exportado aparte.

**Lectura.** (a) El CV-AP de Optuna es optimista: es el máximo de 150 trials sobre 4 folds con 5 a 17 positivos.
(b) El desfase entre CV y test de la alternativa (0,53 frente a 0,24) es el esperable al sobreajustar la búsqueda
con un cambio de prevalencia. (c) Observación posterior, no usada para decidir: el mejor SVC está dentro del ruido
del HGB y sí superaría el umbral con su propia desviación; el criterio fijado elige por media máxima y no se
cambió. (d) El candidato base se reajustó en la CV con el orden de columnas `cv`: es la misma configuración, pero no
árbol por árbol el mismo modelo.

## 8. Evaluación en test reservado

**Modelo seleccionado** (run `evaluacion-test-rf-n200-d5-balanced`, una sola evaluación): AP 0,249 (prevalencia
0,278, es decir **no mejora al azar**), ROC-AUC 0,432, F1 0,146, recall 0,111, precision 0,214, Brier 0,238. Con 273
filas de entrenamiento, 41 positivos y un cambio de prevalencia y de composición, el modelo no generaliza; el
ejercicio demuestra el proceso reproducible, no un modelo útil. No se ajustó nada tras ver test.

**Orden y transparencia.** El test del modelo seleccionado se calculó al cerrar la comparación base, antes de la
búsqueda ampliada. Por eso la búsqueda usa solo train+val con un criterio fijado de antemano, y la evaluación en test
de la mejor alternativa (v2, reentrenada en train+val: AP 0,241, ROC-AUC 0,404, Brier 0,274) se reporta como
**control no ciego**, sin participar en la decisión. Tampoco supera al azar.

## 9. Recuperación, inferencia y exportación

- **Recuperación** (`src/infer.py`): carga `models:/mit-circulacion-restringida@candidate` sin reentrenar, predice
  5 registros nuevos ficticios pero plausibles (incluye un tipo de evento no visto y coordenadas faltantes) por
  `mlflow.sklearn` y por la interfaz genérica `pyfunc`, y guarda `reports/inference_example.json`
  (`--alias optuna-candidate` para la alternativa).
- **Exportación para FastAPI** (`src/export.py`, carpeta `exports/`; la alternativa en `exports/alternativo/`):
  `model.joblib` (pipeline completo), `mlflow_model/` (modelo MLflow descargado del registro, con firma y ejemplos),
  `schema.json` (columnas, tipos, nulabilidad y dominios vistos en train), `metadata.json` y `model_metadata.json`
  (URI, versión, run, hash, semilla, hiperparámetros, métricas, versiones de librerías), `input_example.json`,
  `experiment_comparison.csv` y `features.py` (necesario para deserializar `DateFeatures` y `log1p_nonneg`).
  Cargar solo artefactos propios: joblib y skops con tipos confiables instancian código al deserializar.

### Acceso al tracking (base y artefactos MLflow)

Los runs se ejecutaron en el servicio MLflow del stack `~/Projects/usfq-mlops` en Pandora, un servidor privado (UI
en `127.0.0.1:15000` mediante túnel SSH; dentro del contenedor `lab`, `MLFLOW_TRACKING_URI=http://mlflow:5000`).
Como no es público, la entrega incluye una **copia portátil**: `taller1_tracking_<fecha>.tar.gz`, adjunta a la
entrega y no versionada en git. Contiene la BD SQLite, los artefactos de los dos experimentos y la BD del estudio
Optuna (`tracking/optuna_study.db`). Se genera con `scripts/export_tracking.sh`, que hace una copia consistente con
`sqlite3 .backup` y, con `scripts/filter_tracking.py`, elimina los experimentos ajenos al taller del servidor
compartido y un alias redundante. No contiene datos personales: solo se entrenó con el CSV saneado.

```bash
sha256sum -c taller1_tracking_*.tar.gz.sha256
tar -xzf taller1_tracking_*.tar.gz
mlflow server --host 127.0.0.1 --port 5000 --workers 1 \
  --backend-store-uri "sqlite:///$PWD/tracking/mlflow.db" \
  --serve-artifacts --artifacts-destination "$PWD/tracking/artifacts"
# UI: http://127.0.0.1:5000. Desde la raíz del repo:
PYTHONPATH=. python -m scripts.verify_tracking --tracking-uri http://127.0.0.1:5000
```

`verify_tracking` comprueba los dos experimentos, que los 7 runs base tengan hash, semilla, firma, ejemplo de entrada
y artefactos, los aliases (`candidate` → v1, `optuna-candidate` → v2) y la paridad de probabilidades entre el modelo
del registro y el exportado en `exports/` y `exports/alternativo/`.

## 10. Reproducir

Entorno: Python 3.12. `requirements.txt` fija las versiones del contenedor `lab` de Pandora (Python 3.12.16) y
`requirements-dev.txt` añade pruebas y notebooks.

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements-dev.txt
PYTHONPATH=. .venv/bin/python -m pytest -q          # 14 pruebas, sin MLflow ni red
```

**De punta a punta en local**, con un MLflow SQLite nuevo y las salidas en otro directorio para no pisar la
evidencia versionada en `reports/` y `exports/`:

```bash
scripts/reproduce_local.sh /ruta/salida             # N_TRIALS=150 por defecto; N_TRIALS=20 para una prueba rápida
```

Ejecuta, en orden, `src.data_quality`, `src.train`, `src.compare_select`, `src.infer`, `src.export`, `src.sweep`,
`src.optimize`, `src.select_search`, `src.infer --alias optuna-candidate`, `src.export --alias optuna-candidate` y
`pytest`, con `MLFLOW_TRACKING_URI=sqlite:///...`, `TALLER1_OUT` y `OPTUNA_DIR` apuntando a la salida. Verificado en
local con `N_TRIALS=20`: la comparación base reproduce exactamente las métricas de validación y test de Pandora, el
barrido da los mismos CV-AP y los 20 trials de Optuna obtienen los mismos valores que los primeros 20 del estudio
original (TPE con semilla 42). Con menos de 150 trials, Optuna puede elegir otra alternativa (con 20 eligió el trial
11, también «sin mejora significativa»).

**Ejecución original en Pandora** (contenedor `lab`; `pytest` y `optuna==5.1.0` instalados con `pip install --user`,
única modificación del contenedor): `scripts/sync_pandora.sh`, después `scripts/run_pandora.sh <módulo>` para cada
paso anterior (por ejemplo `scripts/run_pandora.sh src.optimize --families svc,hgb,logreg --n-trials 150`),
`scripts/pull_results.sh` para traer `reports/` y `exports/` y `scripts/export_tracking.sh` para el paquete de
tracking.

**Notebooks:** `python scripts/build_summary_notebook.py` y `python -m src.eda` los generan; se ejecutan con
`jupyter nbconvert --to notebook --execute --inplace notebooks/<nombre>.ipynb` (el de resumen necesita el servidor
MLflow restaurado en `MLFLOW_TRACKING_URI`).

Regenerar el CSV requiere el JSON privado (no incluido): `python -m src.prepare_data --raw <ruta_privada>.json`; el
hash resultante debe coincidir con el de la sección 2.

## 11. Estructura

```
data/raw/            CSV saneado (hash en la sección 2)
notebooks/           00_Resumen_Taller1 (entrega) y 01_EDA, ejecutados
src/                 config, utils, prepare_data, data, data_quality, features, pipeline, evaluation
                     comparación base: train, compare_select | búsqueda con CV: cv, cv_runs, sweep, optimize, select_search
                     recuperación y exportación: infer, export | EDA: eda, eda_text
tests/               pytest: fuga, partición, pipeline, CV temporal, hash, criterio, reproducibilidad, exportación
scripts/             reproducción local, Pandora, paquete/filtro/verificación del tracking, notebook de resumen, capturas UI
reports/             comparaciones, selección, inferencia, calidad, Optuna y figuras (resultados de Pandora)
exports/             artefactos para FastAPI: modelo seleccionado (candidate) en la raíz, alternativa en alternativo/
```

## 12. Decisiones y justificación

Cada decisión del pipeline, con la alternativa que se descartó y por qué.

**Problema y datos**

| decisión | alternativa descartada | justificación |
|---|---|---|
| Dataset de eventos adversos del MIT | churn sintético de clase u otro dataset de Kaggle | Es un registro público real, distinto del de clase, con objetivo binario desbalanceado y problemas reales (faltantes, fechas atípicas, datos personales, capa viva) que obligan a documentar calidad y prevenir fuga. |
| Objetivo = un carril o cerrada frente a normal | clasificar los tres estados | Con 88 positivos, separar «un carril» de «cerrada» dejaría clases de pocas decenas; la pregunta operativa es si hubo restricción. |
| Snapshot congelado + SHA-256 en cada run | leer la capa en vivo | La capa se edita públicamente y crece con cargas retroactivas (483 → 488 registros en un mes); sin snapshot y hash no se puede demostrar con qué datos se entrenó. |
| Redistribuir solo el CSV saneado | publicar el JSON crudo | El crudo trae nombres y usuarios; la LOTAIP excluye la información confidencial, así que solo se versionan columnas no personales. |
| Eliminar solo duplicados exactos (1) | eliminar también los 24 probables | Sin ID de siniestro, dos eventos en la misma fecha, provincia, tipo y tramo pueden ser distintos; como comparten fecha caen en la misma partición y no generan fuga. |
| Mantener las 33 fechas anteriores a 2020 y el centinela de `lat` | corregirlos o descartarlos | No hay fuente para corregirlos; quedan en train, se documentan y la imputación/escalado los absorbe. Corregirlos a mano sería una decisión sin evidencia. |

**Partición y fuga**

| decisión | alternativa descartada | justificación |
|---|---|---|
| Partición temporal | aleatoria o estratificada | El uso real es predecir eventos futuros; mezclar fechas filtraría información del futuro y sobrestimaría el desempeño. |
| Cortes en 2025-12-31 y 2026-06-30 | cortes por proporción fija | Fronteras de calendario fáciles de auditar que dejan positivos suficientes para medir: 41 en train, 20 en val y 27 en test. |
| Excluir situación, recursos, maquinaria, observaciones y fechas de captura/edición | usarlas como features | Se conocen después del evento o como consecuencia del cierre: usarlas sería fuga directa del objetivo. |
| Excluir `tramo` y `objectid` | usarlos como features | `tramo` tiene 385 valores distintos en 487 filas (memorización, sin generalización); `objectid` es un identificador interno. |
| Todo el preprocesamiento dentro de un `Pipeline` | transformar el dataset completo antes de partir | Así medianas, categorías y escalas se aprenden solo con los datos de entrenamiento de cada ajuste o fold. |

**Pipeline**

| decisión | alternativa descartada | justificación |
|---|---|---|
| Imputar distancia y coordenadas con la mediana + indicador de faltante | media o eliminar filas | La distancia es muy asimétrica (mediana 30 m, máximo 29 000 m, asimetría 14); la mediana es robusta, eliminar filas perdería al menos el 11 % de los datos y el indicador conserva la posible información del faltante. |
| `log1p` + escalado de la distancia | distancia cruda | Reduce el efecto de los extremos; el escalado es necesario para LogisticRegression, SVC y kNN y no afecta a los árboles. |
| Categóricas: `OTRO` + one-hot con `min_frequency=5` e `infrequent_if_exist` | one-hot sin agrupar | Las categorías raras no se pueden estimar con tan pocas filas, y en test aparecen provincias nuevas: así se agrupan sin error. |
| Mes y día de la semana en seno/coseno + temporada lluviosa; sin año | fecha ordinal o año | La codificación cíclica respeta que diciembre y enero son vecinos; el año extrapolaría fuera del rango de entrenamiento. |
| LogisticRegression, RandomForest y HistGradientBoosting en la comparación base | una sola familia | Un modelo lineal interpretable y barato, un bosque no lineal y un boosting como contraste cubren los compromisos de complejidad y costo que pide la rúbrica. |
| Rejilla sobre regularización, profundidad y `class_weight` | rejillas grandes | Son los hiperparámetros con más efecto con pocos datos y desbalance; una rejilla pequeña evita sobreajustar la validación. |
| Semilla global 42 en todo | sin semilla | Hace que los runs se reproduzcan exactamente (verificado, sección 10). |
| Serialización skops con tipos confiables declarados | pickle | Es el formato seguro usado en el laboratorio del curso; los tipos propios quedan explícitos en el run. |

**Métrica, comparación y selección**

| decisión | alternativa descartada | justificación |
|---|---|---|
| AP como métrica principal | accuracy o ROC-AUC | Con 15-28 % de positivos, accuracy y ROC-AUC pueden verse bien aunque se falle en la clase positiva; AP se centra en ella y su línea base es la prevalencia. |
| F1, recall y precision con umbral 0,5, sin optimizar el umbral | ajustar el umbral en val | La selección se hace con AP, que no depende del umbral; el umbral corresponde al caso de uso y ajustarlo con 20 positivos sobreajustaría. |
| Banda de empate de 0,01 de AP en val | elegir siempre el máximo exacto | Con 20 positivos, diferencias menores son ruido; dentro de la banda conviene preferir lo más simple y barato. |
| Orden de complejidad logreg < hgb < rf | ordenar solo por métrica | Refleja interpretabilidad, número de parámetros y costo de servir el modelo. |
| CV temporal de 4 folds en la búsqueda ampliada | un solo corte de val o más folds | Un único corte con 20 positivos es frágil. Con 3 folds hay pocas réplicas para estimar la variabilidad; con 5 o 6 algún fold queda con 3 o 4 positivos. Con 4, el fold más pequeño conserva 5. |
| Mejora solo si supera 1 desviación entre folds, fijado antes de buscar | elegir el mayor CV-AP sin más | Una diferencia menor que la variabilidad entre folds no se distingue del azar, y fijarlo antes evita ajustar el criterio al resultado. |
| Familias de Optuna: SVC, HGB y LogReg | todas las familias | Fueron las tres mejores del barrido; concentrar los 150 trials ahí aprovecha mejor el presupuesto. |
| TPE con semilla 42, 150 trials, sin pruner | búsqueda aleatoria o con poda | TPE es eficiente en espacios condicionales; cada trial dura segundos, así que podar no ahorra nada, y los folds de distinto tamaño no son comparables entre sí para podar. |
| Features derivadas probadas solo como ablaciones dentro del pipeline | añadirlas sin comparar | El EDA mostró que la geografía es la señal estable (de ahí la región, el clúster espacial y el target encoding); probarlas una a una mide su aporte sin fuga. |
| Conservar el RandomForest como modelo seleccionado | adoptar el HGB de Optuna (CV-AP 0,535) | No supera el umbral fijado (ganancia 0,232 < 0,267), es más complejo y su CV es optimista por elegir el máximo de 150 trials. |
| Test una sola vez para el modelo seleccionado, sin ajustes posteriores | evaluar varias veces o reentrenar tras ver test | Así el test sigue siendo una estimación no sesgada; el control de la alternativa se declara no ciego. |
| La alternativa se reentrena en train+val y el modelo seleccionado no | reentrenar ambos | El protocolo de la búsqueda es CV sobre train+val, así que su ajuste final usa ese mismo conjunto; reentrenar el seleccionado después de conocer su test sería un ajuste posterior al test. |

**Recuperación, exportación y tracking**

| decisión | alternativa descartada | justificación |
|---|---|---|
| Recuperar por alias del Model Registry (`@candidate`) | por `run_id` | El servicio de la semana 2 no cambia de código si se promueve otra versión. |
| Exportar `model.joblib` y además `mlflow_model/` con `schema.json` | un solo formato | joblib es lo más simple de cargar en FastAPI; el modelo MLflow conserva firma y ejemplos para pyfunc; el esquema documenta tipos y dominios para validar las peticiones. |
| Ejecutar en el servidor MLflow de Pandora y entregar una copia portátil filtrada | tracking local en `mlruns/` o servidor público | Pandora da un servidor con UI y registro como en el laboratorio; como no es público, el tar con hash permite restaurarlo, y el filtrado deja solo lo del taller. |

## 13. Uso de IA generativa

En la implementación de este taller se utilizó **Hermes Agent** como agente principal de asistencia, con modelos de
lenguaje de Anthropic (Claude). El agente apoyó la escritura y refactorización del código, la ejecución y
verificación de los pipelines y del tracking, y la redacción de la documentación y los notebooks. Las decisiones de
diseño, resumidas con su justificación en la sección 12, y los resultados fueron revisados por el estudiante, que
los comprende y puede justificarlos. Las cifras de este README salen de los runs registrados en MLflow y de los
archivos de `reports/`.
