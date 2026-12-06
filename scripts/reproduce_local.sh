#!/usr/bin/env bash
# Reproduce de punta a punta todo el pipeline en local, con un MLflow SQLite NUEVO y salidas en
# un directorio aparte (no pisa reports/ ni exports/ versionados, que son la evidencia de Pandora).
# Uso: [N_TRIALS=150] scripts/reproduce_local.sh [DIR_SALIDA]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$(realpath -m "${1:-$ROOT/../taller1_repro_$(date +%Y%m%d_%H%M%S)}")"
PY="${PY:-$ROOT/.venv/bin/python}"
mkdir -p "$OUT"
export PYTHONPATH="$ROOT" TALLER1_OUT="$OUT" OPTUNA_DIR="$OUT/optuna" \
       MLFLOW_TRACKING_URI="sqlite:///$OUT/mlflow.db" MLFLOW_DISABLE_AGENT_HINT=1 GIT_PYTHON_REFRESH=quiet
cd "$OUT"   # los artefactos de MLflow quedan en $OUT/mlruns
run() { echo "== $*"; "$PY" -m "$@"; }
# Etapa 1: datos, comparacion base, test, registro, inferencia y exportacion
run src.data_quality > /dev/null
run src.train
run src.compare_select
run src.infer
run src.export
# Etapa 2: busqueda ampliada con CV temporal y alternativa registrada
run src.sweep > "$OUT/sweep.log"
run src.optimize --families svc,hgb,logreg --n-trials "${N_TRIALS:-150}"
run src.select_search > "$OUT/select_search.log"
run src.infer --alias optuna-candidate
run src.export --alias optuna-candidate
(cd "$ROOT" && "$PY" -m pytest -q)
echo "Listo. Salidas en $OUT (UI: mlflow ui --backend-store-uri sqlite:///$OUT/mlflow.db)"
