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
