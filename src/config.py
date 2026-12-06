"""Constantes compartidas del Taller 1 (una sola fuente de verdad)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "raw" / "mit_eventos_adversos_20261205.csv"
REPORTS = ROOT / "reports"
EXPORTS = ROOT / "exports"

SEED = 42
EXPERIMENT = "taller1-mit-eventos-adversos"
REGISTERED_MODEL = "mit-circulacion-restringida"
AUTHOR = "Pablo Herrera"
COURSE = "USFQ MMIA 6024 MLOps"
PRIMARY_METRIC = "average_precision"

TARGET = "restringida"
DATE_COL = "fecha_evento"

# Cortes temporales (fecha local del evento, inclusive)
TRAIN_END = "2025-12-31"
VAL_START, VAL_END = "2026-01-01", "2026-06-30"
TEST_START = "2026-07-01"

CAT_FEATURES = ["zonal", "provincia", "tipo_de_evento"]
NUM_FEATURES = ["distancia_afectacion_m", "lon", "lat"]
# Entrada cruda del pipeline: las derivadas de fecha se calculan dentro del pipeline
INPUT_COLUMNS = [DATE_COL] + CAT_FEATURES + NUM_FEATURES

# Columnas que jamas pueden ser entrada (fuga o datos personales / identificadores)
FORBIDDEN_COLUMNS = [
    "situaci_n_del_evento", "situaci_n_del_evento_other", "circulaci_n",
    "observaciones", "recurso_humano_desplegado_para", "los_recursos_humanos_asignados",
    "equipos_de_maquinaria_pesada_ut", "la_maquinaria_pesada_empleada_d",
    "en_caso_de_requerirse_indique_l", "nombre_de_la_persona_que_realiz",
    "Creator", "Editor", "Creator_1", "Editor_1", "globalid",
    "CreationDate", "CreationDate_1", "EditDate", "EditDate_1",
]


# ---------------------------------------------------------------------------------------------
# Iteracion 2: alternativas de modelo + Optuna.
# REGLA METODOLOGICA: el test ya se observo en la iteracion 1. Toda busqueda y seleccion usa SOLO
# train+val (fecha <= VAL_END) mediante CV temporal de ventana creciente. El test se usa una vez,
# al final, solo como estimacion optimista/no ciega del candidato ya elegido.
# ---------------------------------------------------------------------------------------------
import os

EXPERIMENT_ITER2 = "taller1-optuna"
ITERATION = "2"
ALIAS_ITER1, ALIAS_ITER2, ALIAS_CANDIDATE = "iter1", "optuna-candidate", "candidate"
CV_N_SPLITS = 4            # TimeSeriesSplit sobre filas ordenadas por fecha (ventana creciente)
STUDY_NAME = "taller1-optuna-svc-hgb-logreg"
OPTUNA_DIR = Path(os.environ.get("OPTUNA_DIR", "/work/taller1/optuna"))
N_TRIALS, TIMEOUT_S = 150, 1500
BASELINE_NAME = "rf-n200-d5-balanced"      # candidato v1, evaluado con la misma CV

# CRITERIO DE SELECCION (fijado ANTES de buscar):
#  1. Metrica: media de average_precision en los folds de CV temporal (solo train+val).
#  2. Un candidato mejora al baseline solo si CV-AP(candidato) - CV-AP(baseline) >= SELECTION_STD_K
#     * max(std_folds(baseline), std_folds(candidato))  (std muestral, ddof=1).
#  3. Si no se cumple: «sin mejora significativa» y se conserva el mas simple (el baseline v1);
#     el alias `candidate` NO se mueve.
SELECTION_STD_K = 1.0


# ---------------------------------------------------------------------------------------------
# Iteracion 3: panel canton-semana (SGR + MIT)
# ---------------------------------------------------------------------------------------------
COSTA_PROV = {"MANABÍ", "ESMERALDAS", "EL ORO", "SANTA ELENA", "GUAYAS", "LOS RÍOS", "SANTO DOMINGO DE LOS TSÁCHILAS"}
AMAZONIA_PROV = {"MORONA SANTIAGO", "PASTAZA", "ZAMORA CHINCHIPE", "NAPO", "SUCUMBÍOS", "ORELLANA"}
EXPERIMENT_PANEL = "taller1-panel-canton-semana"
REGISTERED_PANEL = "afectacion-vial-canton-semana"
PANEL_ITERATION = "3"
PANEL_CV_SPLITS = 4        # TimeSeriesSplit sobre semanas unicas de train+val (ventana creciente)
PANEL_OPTUNA_TRIALS, PANEL_OPTUNA_TIMEOUT_S = 40, 600
PANEL_STUDY = "taller1-panel-optuna-asof"
# CRITERIO DE SELECCION (fijado ANTES de ver resultados del panel):
#  0. Un modelo solo vale si su AP en val supera el AP en val de las DOS lineas base
#     (persistencia y climatologia del canton x mes).
#  1. Incumbente = el modelo valido con mayor media de AP en la CV temporal (train+val).
#  2. Optuna (TPE, semilla 42, <=40 trials, <=10 min) busca solo en la familia del incumbente y optimiza
#     la media de AP en la misma CV. Mejora real solo si
#     CV-AP(optuna) - CV-AP(incumbente) >= 1 * max(std_folds(optuna), std_folds(incumbente)); si no, se
#     conserva el incumbente (mas simple) como `candidate`.
#  3. Variantes sin lluvia y nowcast (lluvia de la semana t) son descriptivas: no entran a la seleccion.
#  4. El test (2026-05..2026-08) se evalua UNA vez, solo para el candidato final y las lineas base.
