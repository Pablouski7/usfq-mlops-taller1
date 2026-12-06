# Taller 1 MLOps (USFQ MMIA 6024): pipeline reproducible con MLflow

## Iteración 3: afectación vial registrada por cantón y semana

Es un problema distinto de las iteraciones 1 y 2: ordenar cantones por probabilidad de que se registre al menos un evento vial la semana siguiente. La etiqueta vale 1 si la [SGR (`EVENT_ADV_HOST`)](https://sgrportal.gestionderiesgos.gob.ec/server/rest/services/Hosted/EVENT_ADV_HOST/FeatureServer/0) consigna una categoría de vía o si el MIT registra un evento, aun con circulación normal. No estima cierres por tramo. Cero significa «sin registro en estas fuentes», no «sin afectación». La capa SGR no declara licencia explícita; este repositorio privado contiene una selección sin datos personales, no el snapshot completo. La lluvia histórica agregada por semana proviene de Open-Meteo.

- **Diseño:** entrenamiento en 2025, validación entre enero y abril de 2026 y prueba entre mayo y agosto de 2026. En CV temporal, cada fold usa en entrenamiento y validación solo cantones con al menos un evento SGR/MIT observado por fecha de ocurrencia hasta su corte de entrenamiento (205, 216, 220 y 220 cantones). El pronóstico usa rezagos, lluvia de semanas anteriores y estacionalidad. Sigue siendo retrospectivo: los snapshots no reconstruyen qué registros ya se habían publicado en cada fecha. Las cargas tardías impiden interpretar estas métricas como rendimiento en vivo.
- **Resultado histórico, sin repetir test:** el Random Forest evaluado obtuvo AP 0,460 en validación y 0,207 en prueba (persistencia 0,064; climatología 0,139; prevalencia global 0,027). Los IC del modelo y de climatología se solapan; no se ha demostrado una ventaja robusta mediante una comparación pareada. El AP en Costa fue 0,039; no se compara con la prevalencia global como si fuera una línea base regional. La variante con lluvia de la propia semana es solo descriptiva. El HGB sin lluvia obtuvo AP 0,214, pero compararlo con el Random Forest no aísla el efecto de la lluvia.
- **Evidencia:** [barrido con CV corregida](reports/panel_sweep.md), [Optuna con CV corregida](reports/panel_optuna_summary.json), [prueba histórica](reports/panel_test_once.json), [geocodificación y hashes](reports/sgr_matching.json) y [exportación](exports/panel/metadata.json). MLflow: `taller1-panel-canton-semana`, modelo `afectacion-vial-canton-semana`. El estudio corregido completó 40 ensayos: el mejor Optuna obtuvo AP medio de CV 0,355 frente a 0,348 del candidato; la diferencia de 0,007 no superó el umbral predefinido de 0,112. `candidate` conserva el modelo ajustado de la prueba histórica y corrige su contrato de inferencia sin reentrenarlo.
- **Reproducción en Pandora:** `scripts/run_pandora.sh src.panel_train` y `scripts/run_pandora.sh src.panel_optimize` reproducen la selección sin tocar test; el estudio corregido usa el identificador `taller1-panel-optuna-asof`. `scripts/run_pandora.sh src.infer_panel --cantones Quito` y `scripts/run_pandora.sh src.export_panel` no reentrenan. `pyfunc.predict` y `predict_proba` devuelven `[P(0), P(1)]` por fila; para ordenar cantones, usa la columna `[:, 1]`. No vuelvas a abrir la prueba histórica con `panel_final --force` para elegir modelos.

## Iteraciones 1 y 2: circulación registrada por evento MIT

Clasificación binaria sobre los **Eventos Adversos de la Red Vial Estatal del Ecuador** (Ministerio de Infraestructura y Transporte, MIT): dado un evento (zonal, provincia, tipo, distancia afectada, coordenadas, fecha), estimar si el registro indica **circulación restringida** (`HABILITADA UN CARRIL` o `CERRADA`) frente a `CIRCULACIÓN NORMAL`.

**Uso previsto y límites.** Es un ejercicio de MLOps (tracking, comparación, registro, exportación). Estima el estado de circulación *registrado*; no pronostica cierres de vías ni es una herramienta operativa. Los resultados en test son pobres (ver abajo) y no deben usarse para decisiones reales.

## 1. Fuente, autorización y limitaciones
- Capa ArcGIS «Eventos Adversos»: https://services6.arcgis.com/7VeuPjsMUY1CwfEq/arcgis/rest/services/Eventos_Adversos/FeatureServer/0 (ítem `ee838fd5d8fc4e17a8152b3f1c8bd079`, organización «Ministerio de Infraestructura y Transporte», acceso público).
- **Licencia: la capa no declara licencia explícita** (`licenseInfo` vacío). El uso se ampara en la **LOTAIP 2023** (Registro Oficial 2S 245, 7-feb-2023), art. 7: el derecho de acceso «comprende el derecho a buscar, acceder, solicitar, investigar, difundir, recibir, copiar, analizar, reprocesar, reutilizar y redistribuir información»; art. 4 num. 1 define datos abiertos y art. 4 num. 5 excluye la información confidencial (datos personales). Esto es una interpretación del estudiante, no una licencia: por eso solo se redistribuye una versión **sin datos personales**.
- Snapshot congelado el 2026-12-05 (488 features; 483 el 9-nov). La capa está viva y admite edición pública (capabilities Create/Update), lo que limita su integridad. Hay fechas antiguas atípicas (33 filas anteriores a 2020). La etiqueta `circulaci_n` es el estado informado al registrar el evento: al comparar snapshots del 7-oct, 9-nov y 3-dic de 2026, ninguno de los 378 registros comunes cambió de estado ni de otro campo (los cierres no se reabren en la capa). La capa crece por cargas retroactivas: 66 de los 110 eventos añadidos desde el 7-oct tienen fecha anterior a esa descarga.
- El JSON crudo contiene datos personales (nombre de quien registra, usuarios) y **no está en el repo**. Solo se versiona el CSV saneado.

## 2. Datos preparados (`src/prepare_data.py`)
`data/raw/mit_eventos_adversos_20261205.csv`: 487 filas (488 crudas menos 1 duplicado exacto), **SHA-256 `a5739cdb39f44dad2de9035e45b9af8a4120bfcef489331e3514c990680b7984`** (también registrado como parámetro `data_sha256` en cada run).

| columna | tipo | rol |
|---|---|---|
| `objectid` | int | identificador interno; no es feature |
| `fecha_evento` | texto ISO (fecha local Ecuador) | feature (se derivan mes, día de semana, temporada lluviosa) y base de la partición |
| `zonal`, `provincia`, `tipo_de_evento` | texto | features categóricas (`other` se unifica con `OTRO`; sin texto libre) |
| `distancia_afectacion_m`, `lon`, `lat` | float | features numéricas |
| `tramo` | texto | **no es feature** (alta cardinalidad); solo para analizar solapes entre particiones |
| `restringida` | 0/1 | objetivo: `circulación != CIRCULACIÓN NORMAL` |

Calidad (`reports/data_quality.json`, generado por `python -m src.data_quality`): faltantes `distancia_afectacion_m` 52, `lon`/`lat` 16, `tramo` 8. Sin ID real de siniestro, el criterio de duplicado es: *exacto* = todas las columnas salvo `objectid` (1 eliminado); *probable* = misma fecha, provincia, tipo y tramo (24 filas involucradas; solo se reporta, no se elimina, y al compartir fecha quedan en la misma partición). Objetivo: 88 positivos de 487 (18,1 %).

**Eliminado por datos personales:** `nombre_de_la_persona_que_realiz`, `Creator`, `Editor`, `Creator_1`, `Editor_1`, `globalid` y los textos libres `observaciones`, `situaci_n_del_evento_other`, `recurso_humano_*`, `los_recursos_humanos_asignados`, `equipos_de_maquinaria_pesada_ut`, `la_maquinaria_pesada_empleada_d`, `en_caso_de_requerirse_indique_l`.

## 3. Partición y prevención de fuga
Partición **temporal** por fecha del evento (el uso real es predecir eventos futuros; una partición aleatoria mezclaría pasado y futuro y sobrestimaría el desempeño):

| partición | rango | filas | positivos | prevalencia |
|---|---|---|---|---|
| train | <= 2025-12-31 | 273 | 41 | 15,0 % |
| val | 2026-01-01..2026-06-30 | 117 | 20 | 17,1 % |
| test | >= 2026-07-01 | 97 | 27 | 27,8 % |

Medidas contra fuga:
- **Excluidas por fuga** (se conocen *después* o *como consecuencia* del estado de circulación): `situaci_n_del_evento` (acciones ejecutadas/por ejecutar), recursos humanos y maquinaria desplegados, `observaciones` (texto posterior al evento), `CreationDate*`/`EditDate*` (fechas de captura/edición del registro, no del evento).
- Imputación (mediana), codificación one-hot (con `handle_unknown`, categorías con menos de 5 casos agrupadas), escalado y features de fecha están dentro de un `sklearn.Pipeline` + `ColumnTransformer` que se **ajusta solo con train**. `tests/test_pipeline.py` lo verifica.
- Val sirve para elegir; **test se evalúa una sola vez** (`src/compare_select.py` se niega a repetirlo sin `--force`). `src/train.py` nunca carga test.
- Solape de tramos: 0 filas de val y 1 de test comparten tramo con train.

## 4. Modelado y MLflow
- Experimento `taller1-mit-eventos-adversos`; 7 runs de validación (3 LogisticRegression, 3 RandomForest, 1 HistGradientBoosting), semilla global 42.
- **Métrica principal: `average_precision` (área bajo la curva precisión-recall) en validación**, porque el objetivo está desbalanceado (15-28 % de positivos) y ROC-AUC y accuracy lo ocultan. Se registran además roc_auc, f1, recall, precision, brier (f1/recall/precision con umbral 0,5) y la prevalencia (AP de un clasificador al azar).
- Cada run registra: parámetros (hiperparámetros `clf__*`, `seed`, `data_sha256`, tamaños y positivos por partición, versiones), métricas de val, `fit_time_s` y `predict_time_s`, tags (dataset, autor, curso, split, `stage`, familia), artefactos (matriz de confusión, curva PR, `classification_report` JSON) y el modelo (`mlflow.sklearn.log_model`, **serialización skops** como en el laboratorio del docente, con `signature` e `input_example`). skops exige declarar como confiables los tipos propios (`src.features.*`, `numpy.dtype`); se calculan con `skops.io.get_untrusted_types` y se guardan en el parámetro `skops_trusted_types`.
- Los runs actuales en el MLflow de Pandora están en `reports/runs_comparison.csv|md` (mismo contenido en `exports/experiment_comparison.csv`).

### Acceso a MLflow
- UI y API: servicio `mlflow` del stack `~/Projects/usfq-mlops` en Pandora (puerto 15000 solo en `127.0.0.1`). Desde el laptop: `ssh -NT -L 127.0.0.1:15000:127.0.0.1:15000 pandora-vpn` y abrir http://127.0.0.1:15000. Dentro del contenedor `lab`: `MLFLOW_TRACKING_URI=http://mlflow:5000`.
- Capturas de la UI: `reports/figures/mlflow_ui_runs_list.png`, `mlflow_ui_compare_runs.png`, `mlflow_ui_registered_model.png` (`scripts/capture_ui.py`).
- **Copia portátil del tracking:** con los experimentos en reposo, `scripts/export_tracking.sh` genera fuera del repo `taller1_tracking_YYYYMMDD_HHMMSS.tar.gz` y su SHA-256. Por defecto respalda la BD con `sqlite3 .backup` y todo el árbol de artefactos, incluidas las tres iteraciones. Un segundo argumento con IDs genera un paquete parcial que no sirve para la entrega completa. Restaura solo un archivo de origen confiable, en un directorio vacío:
  ```bash
  sha256sum -c taller1_tracking_YYYYMMDD_HHMMSS.tar.gz.sha256
  tar -xzf taller1_tracking_YYYYMMDD_HHMMSS.tar.gz
  mlflow server --host 127.0.0.1 --port 5000 --workers 1 \
    --backend-store-uri "sqlite:///$PWD/tracking/mlflow.db" \
    --serve-artifacts --artifacts-destination "$PWD/tracking/artifacts"
  ```
  Desde la raíz de este repositorio, ejecuta `python -m scripts.verify_tracking --tracking-uri http://127.0.0.1:5000 --panel-export exports/panel`. Comprueba los tres experimentos, la resolución de aliases y la paridad de las probabilidades del panel exportado y restaurado.

## 5. Comparación, selección y evaluación en test (`src/compare_select.py`)
Se compara por API con `mlflow.search_runs` (no a mano). **Criterio explícito:** (1) máximo `val_average_precision`; (2) se consideran empatados los runs a menos de 0,01 de ese máximo (con 20 positivos en val, menos que eso es ruido); (3) dentro de esa banda, el de menor complejidad (logreg < hgb < rf) y luego el de menor `fit_time_s` (costo). Resultado: **`rf-n200-d5-balanced`** (AP val 0,397; ROC-AUC 0,690; recall 0,65; fit 0,56 s), sin empates en la banda.

Evaluación única en test (run `evaluacion-test-rf-n200-d5-balanced`): AP 0,249 (prevalencia de test 0,278, es decir **no mejora al azar**), ROC-AUC 0,432, f1 0,146, recall 0,111, precision 0,214, brier 0,238. Lectura honesta: con 273 filas de entrenamiento, 41 positivos y un cambio de prevalencia (15 % en train, 28 % en test), el modelo no generaliza; el ejercicio demuestra el proceso reproducible, no un modelo útil. No se reentrena con train+val ni se ajusta nada tras ver test.

El candidato se registra como `mit-circulacion-restringida` versión 1 con alias `candidate`.

## 6. Recuperación e inferencia (`src/infer.py`)
Carga `models:/mit-circulacion-restringida@candidate` (sin reentrenar), predice 5 registros ficticios plausibles (incluye un tipo de evento no visto y coordenadas faltantes) y guarda `reports/inference_example.json`. Se comprueba también por la interfaz genérica `pyfunc`.

## 7. Exportación para FastAPI (`src/export.py`, carpeta `exports/`)
`model.joblib` (pipeline completo), `mlflow_model/` (modelo MLflow descargado del registro), `schema.json` (columnas, tipos, dominios vistos en train), `model_metadata.json` y `metadata.json` (run_id, versión, hash, métricas, fecha, versiones), `input_example.json`, `experiment_comparison.csv` y `features.py` (el pipeline lo necesita para deserializar: `DateFeatures`, `log1p_nonneg`). Cargar solo artefactos propios (joblib y skops con tipos confiables ejecutan/instancian código al deserializar).

## 8. Reproducir
**Pandora (lo ejecutado):**
```bash
scripts/sync_pandora.sh                 # rsync a ~/Projects/usfq-mlops/workspace/taller1 (sin .git ni nada privado)
scripts/run_pandora.sh src.train        # 7 runs
scripts/run_pandora.sh src.compare_select
scripts/run_pandora.sh src.infer
scripts/run_pandora.sh src.export
scripts/run_pandora.sh pytest           # requiere pytest (pip install --user pytest en el contenedor)
scripts/pull_results.sh                 # trae reports/ y exports/
scripts/export_tracking.sh              # tar.gz de tracking fuera del repo
```
**Local (venv):**
```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements-dev.txt
export PYTHONPATH=. MLFLOW_TRACKING_URI=sqlite:///mlflow.db
python -m src.train && python -m src.compare_select && python -m src.infer && python -m src.export && pytest -q
```
Regenerar el CSV requiere el JSON privado (no incluido): `python -m src.prepare_data --raw <ruta_privada>.json`; el hash resultante debe coincidir con el de la sección 2. Entorno: Python 3.12.16, `requirements.txt` fija las versiones del contenedor `lab`.

## 9. Estructura
```
data/raw/        CSV saneado (+ hash arriba)       src/        código (prepare_data, data, features, pipeline, train, compare_select, infer, export, data_quality; iteración 2: cv, sweep_iter2, optimize, select_iter2; EDA: eda, eda_text)
tests/           pytest (18 pruebas)               scripts/    sync, ejecución en Pandora, export y verificación de tracking, capturas UI
reports/         comparación, selección, inferencia, calidad, figuras
exports/         artefactos para FastAPI (semana 2)
```

## 10. Iteración 2: alternativas y Optuna
**Regla metodológica (no negociable).** El test ya se observó en la iteración 1. Por eso, en esta iteración toda búsqueda y selección usa **solo train+val (fechas <= 2026-06-30)**, nunca test. Con 20 positivos en val, optimizar contra un único val sobreajusta, así que se usa **validación cruzada temporal de ventana creciente** (`src/cv.py`: `TimeSeriesSplit(4)` sobre filas ordenadas por fecha, con fronteras corridas hasta un cambio de fecha para que train sea estrictamente anterior a cada fold; `tests/test_cv_iter2.py` lo verifica, incluido que el test nunca entra):

| fold | train (filas) | validación | filas | positivos |
|---|---|---|---|---|
| 1 | 78 | 2025-01-16..2025-07-03 | 91 | 15 |
| 2 | 169 | 2025-07-04..2025-08-20 | 65 | 10 |
| 3 | 234 | 2025-08-21..2026-03-03 | 79 | 5 |
| 4 | 313 | 2026-03-04..2026-06-09 | 77 | 17 |

Objetivo: media de `average_precision` por fold (desviación estándar muestral entre folds). El baseline v1 (`rf-n200-d5-balanced`) se evalúa con exactamente la misma CV.

**Criterio fijado antes de buscar** (`src/config.py`): gana el mayor CV-AP medio entre todo lo evaluado; solo es mejora real si `CV-AP(cand) - CV-AP(base) >= 1 x max(std_base, std_cand)`. Si no, se declara «sin mejora significativa», se conserva el más simple (v1) y el alias `candidate` no se mueve. Al final el candidato se reentrena en train+val y se evalúa **una vez** en test, etiquetado como «test ya observado en iteración 1: estimación optimista/no ciega»; no se ajusta nada después.

**Qué se hizo** (experimento MLflow `taller1-optuna`, tag `iteration=2`):
1. Barrido de 11 configuraciones (baseline incluido, `src/sweep_iter2.py`): LogisticRegression (L1/L2/elasticnet, con y sin `class_weight`), RandomForest, ExtraTrees, HistGradientBoosting, SVC (con probabilidad), kNN y RandomForest calibrado (`CalibratedClassifierCV`).
2. Ablación de features (todas dentro del pipeline, sin fuga; `src/features.py`, `src/pipeline.py`): macro-categoría del tipo de evento, región (Costa/Sierra/Amazonía desde provincia), interacción macro x temporada lluviosa, bins de distancia, clúster espacial KMeans ajustado en cada fold, `TargetEncoder` (cross-fitting de sklearn). Se probó cada una por separado sobre RF, SVC y HGB.
3. Estudio Optuna (`src/optimize.py`): `TPESampler(seed=42)`, 150 trials, espacio condicional sobre las 3 mejores familias del barrido (SVC, HGB, LogReg) + flags de features, sin pruner (cada trial dura segundos y los folds no son comparables entre sí). Storage SQLite en `/work/taller1/optuna/` del contenedor (fuera del repo; reanudable). Cada trial es un run hijo; el run padre incluye historial de optimización, importancia de hiperparámetros y mejor spec.
4. `src/select_iter2.py`: aplica el criterio, reentrena en train+val, evalúa en test una vez y registra v2 (`optuna-candidate`).

**Resultados** (CV-AP media ± std entre 4 folds; detalle en `reports/iter2_comparison.md|csv`, `reports/figures/`):

| modelo | CV-AP | CV ROC-AUC | CV brier |
|---|---|---|---|
| baseline v1 `rf-n200-d5-balanced` | 0,303 ± 0,107 | 0,669 | 0,165 |
| barrido: SVC rbf C=1 balanced | 0,422 ± 0,157 | 0,702 | 0,124 |
| barrido: HGB (lr 0,05, depth 3) | 0,351 ± 0,059 | 0,687 | 0,171 |
| barrido: LogReg L2 C=1 balanced | 0,347 ± 0,143 | 0,637 | 0,201 |
| RF + clúster espacial | 0,396 ± 0,111 | 0,724 | 0,162 |
| Optuna mejor SVC (trial 36) | 0,521 ± 0,115 | 0,794 | 0,113 |
| Optuna mejor HGB (trial 145) | **0,535 ± 0,267** | 0,769 | 0,135 |

**Decisión del criterio:** el mejor CV-AP es el trial 145 (HGB con macro, interacción, bins, clúster y target encoding): ganancia 0,232 frente al baseline, umbral 1 x max(0,107; 0,267) = 0,267, mejora en 3 de 4 folds. **No cumple el umbral: «sin mejora significativa»**; `candidate` se queda en v1 y el modelo queda como v2 con alias `optuna-candidate` (v1 con alias `iter1`).

**Test (ya observado en la iteración 1; estimación optimista/no ciega, una sola evaluación del v2):** AP 0,241 (prevalencia 0,278), ROC-AUC 0,404, brier 0,274. Igual que v1 (AP 0,249; ROC-AUC 0,432), no supera al azar.

**Lectura honesta.** (a) El CV-AP de Optuna (0,53) es optimista: es el máximo de 150 trials sobre 4 folds con 5 a 17 positivos cada uno (el fold 3 tiene solo 5), es decir, hay sesgo de selección sobre la propia CV. (b) El test no confirma ninguna mejora; el desfase CV-test (0,53 frente a 0,24) es lo esperable cuando se sobreajusta la búsqueda y además cambia la prevalencia (15 % en train, 28 % en test). (c) Observación posterior, no usada para decidir: el mejor SVC (trial 36, 0,521 ± 0,115) está dentro del ruido del HGB (0,535) y sí superaría el umbral con su propia std; el criterio fijado de antemano elige por media máxima, y no se cambió. (d) Las features (clúster espacial, target encoding) mejoraron la CV en ablaciones sueltas, pero con estos tamaños no se pueden separar de variación aleatoria.

**Reproducir la iteración 2** (Pandora): `pip install --user optuna==5.1.0` en el contenedor `lab` (única modificación, igual que pytest; no persiste en la imagen), luego `scripts/run_pandora.sh src.sweep_iter2`, `scripts/run_pandora.sh src.optimize --families svc,hgb,logreg --n-trials 150`, `scripts/run_pandora.sh src.select_iter2`, `scripts/run_pandora.sh src.infer --alias optuna-candidate`, `scripts/run_pandora.sh src.export --alias optuna-candidate` (escribe en `exports/iter2/`; `exports/` de v1 no cambia porque `candidate` no cambió) y `scripts/run_pandora.sh pytest` (9 pruebas). `src/infer.py` y `src/export.py` aceptan `--alias` (`candidate` por defecto, `optuna-candidate`, `iter1`).

## 11. Análisis exploratorio

Notebook ejecutado en Pandora (Python 3.12, `jupyter nbconvert --execute --to notebook --inplace`): [`notebooks/01_EDA.ipynb`](notebooks/01_EDA.ipynb), con figuras en `reports/figures/eda_*.png`. Usa solo el CSV saneado y `src.data`; el notebook lo genera `python -m src.eda` (texto interpretativo en `src/eda_text.py`). Las asociaciones con el objetivo se calculan solo con train y val sirve solo para ver estabilidad; no se tomó ninguna decisión con test.

Hallazgos (cifras del notebook):
1. **Pocos positivos y prevalencia que sube:** 88 de 487 (18,1 %); train 15,0 %, val 17,1 %, test 27,8 % (test frente a train+val: chi-cuadrado p=0,008). Con esto el mal desempeño en test no es un bug: el test es otro régimen.
2. **2025-07 parece una carga masiva:** 104 filas (21 %) en 20 días, 60 en 4 días, sobre todo Zamora Chinchipe, Morona Santiago y Pastaza (75 tramos distintos, no son duplicados), con prevalencia 7,7 % frente a 20,9 % en el resto. Además hay 33 filas anteriores a 2020.
3. **Cambia la composición:** socavación pasa de 19,4 % de las filas en train a 2,1 % en test; derrumbe de 15,4 % a 39,2 %; en test aparecen 3 provincias no vistas en train (11 filas).
4. **Señal débil, pero la geografía y la distancia son estables:** Cramér's V en train: provincia 0,36, tipo 0,28, zonal 0,27 (en val bajan a 0,16, 0,22 y 0,14); la tasa por provincia y zonal correlaciona 0,87 a 0,88 entre train y val, la del tipo de evento solo 0,21. Mes y temporada lluviosa (V=0,34 y 0,21 en train) no se sostienen en val (0,15 y 0,00).
5. **Calidad:** faltan `distancia_afectacion_m` (10,7 %) y coordenadas (3,3 %); hay un centinela `lat` = -89,99998 (1 fila, no corregido).
