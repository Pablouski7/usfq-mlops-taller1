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
