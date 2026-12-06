"""Constantes compartidas del Taller 1 (una sola fuente de verdad)."""
import os
from pathlib import Path

# ---------------------------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "raw" / "mit_eventos_adversos_20261205.csv"
DATA_SHA256 = "a5739cdb39f44dad2de9035e45b9af8a4120bfcef489331e3514c990680b7984"  # hash publicado

# Salidas regenerables. TALLER1_OUT permite reproducir en otro directorio sin pisar la evidencia
# versionada (reports/ y exports/ son los resultados ejecutados en Pandora).
OUT_ROOT = Path(os.environ.get("TALLER1_OUT", ROOT))
REPORTS = OUT_ROOT / "reports"
FIGURES = REPORTS / "figures"
EXPORTS = OUT_ROOT / "exports"            # candidato oficial (alias `candidate`) para FastAPI
EXPORTS_ALT = EXPORTS / "alternativo"    # mejor alternativa de la busqueda (alias `optuna-candidate`)

# ---------------------------------------------------------------------------------------------
# Proyecto y MLflow
# ---------------------------------------------------------------------------------------------
SEED = 42
AUTHOR = "Pablo Herrera"
COURSE = "USFQ MMIA 6024 MLOps"
DATASET_TAG = "MIT Ecuador - Eventos Adversos (snapshot 2026-12-05)"
EXPERIMENT = "taller1-mit-eventos-adversos"     # etapa 1: comparacion base con validacion simple
EXPERIMENT_SEARCH = "taller1-optuna"            # etapa 2: busqueda ampliada con CV temporal
REGISTERED_MODEL = "mit-circulacion-restringida"
ALIAS_CANDIDATE, ALIAS_ALT = "candidate", "optuna-candidate"   # modelo seleccionado / mejor alternativa
PRIMARY_METRIC = "average_precision"

# ---------------------------------------------------------------------------------------------
# Datos, particion temporal y columnas
# ---------------------------------------------------------------------------------------------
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
# Etapa 1: comparacion base con validacion simple
# ---------------------------------------------------------------------------------------------
# Diferencia de val_average_precision considerada "empate practico": con solo 20 positivos en val,
# una diferencia menor es ruido. Dentro de la banda gana el mas simple y, a igualdad, el mas barato.
SELECTION_TOLERANCE = 0.01

# ---------------------------------------------------------------------------------------------
# Etapa 2: busqueda ampliada (mas familias, features derivadas, Optuna) con CV temporal.
# REGLA METODOLOGICA: toda busqueda y seleccion usa SOLO train+val (fecha <= VAL_END) mediante CV
# temporal de ventana creciente. El test del candidato base ya se conocia, asi que la evaluacion en test
# de la mejor alternativa se reporta como estimacion optimista/no ciega y no participa en la decision.
# ---------------------------------------------------------------------------------------------
STAGE_TAG = "2"            # valor del tag `iteration` en los runs de la etapa 2
CV_N_SPLITS = 4            # TimeSeriesSplit sobre filas ordenadas por fecha (ventana creciente)
STUDY_NAME = "taller1-optuna-svc-hgb-logreg"
# En el contenedor de Pandora ROOT=/work/taller1, asi que el valor por defecto es el mismo que se uso.
OPTUNA_DIR = Path(os.environ.get("OPTUNA_DIR", ROOT / "optuna"))
N_TRIALS, TIMEOUT_S = 150, 1500
BASELINE_NAME = "rf-n200-d5-balanced"      # candidato de la etapa 1, evaluado con la misma CV

# CRITERIO DE SELECCION (fijado ANTES de buscar):
#  1. Metrica: media de average_precision en los folds de CV temporal (solo train+val).
#  2. Un candidato mejora al baseline solo si CV-AP(candidato) - CV-AP(baseline) >= SELECTION_STD_K
#     * max(std_folds(baseline), std_folds(candidato))  (std muestral, ddof=1).
#  3. Si no se cumple: «sin mejora significativa» y se conserva el mas simple (el candidato base, v1);
#     el alias `candidate` NO se mueve.
SELECTION_STD_K = 1.0
