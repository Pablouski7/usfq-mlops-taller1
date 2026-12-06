#!/usr/bin/env bash
# Empaqueta una copia portable del tracking del Taller 1 (iteraciones 1 y 2) FUERA del repo.
#   1. En Pandora: copia consistente de la BD (sqlite3 .backup) + artefactos de los dos experimentos
#      del taller + la BD del estudio Optuna de la iteracion 2.
#   2. En local: scripts/filter_tracking.py elimina de la copia los experimentos/modelos ajenos al taller.
#   3. Genera taller1_tracking_iter1-2_<fecha>.tar.gz y su .sha256.
# Uso: scripts/export_tracking.sh [DIR_DESTINO]   (requiere ssh pandora-vpn y el venv del repo)
set -euo pipefail
cd "$(dirname "$0")/.."
DEST="$(realpath -m "${1:-../entrega}")"
PY="${PY:-.venv/bin/python}"
mkdir -p "$DEST"
NAME="taller1_tracking_iter1-2_$(date +%Y%m%d_%H%M%S).tar.gz"
W=$(mktemp -d); trap 'rm -rf -- "$W"' EXIT
ssh -o BatchMode=yes pandora-vpn 'bash -s' > "$W/raw.tar.gz" <<'REMOTE'
set -euo pipefail
T=~/Projects/usfq-mlops/state/tracking
O=~/Projects/usfq-mlops/workspace/taller1/optuna/study.db
W=$(mktemp -d); trap 'rm -rf -- "$W"' EXIT
mkdir -p "$W/tracking/artifacts"
sqlite3 -cmd '.timeout 10000' "$T/mlflow.db" ".backup '$W/tracking/mlflow.db'"
[[ $(sqlite3 "$W/tracking/mlflow.db" 'pragma integrity_check;') = ok ]]
for E in $(sqlite3 "$W/tracking/mlflow.db" "select experiment_id from experiments where name in ('taller1-mit-eventos-adversos','taller1-optuna');"); do
  cp -a "$T/artifacts/$E" "$W/tracking/artifacts/$E"
done
sqlite3 -cmd '.timeout 10000' "$O" ".backup '$W/tracking/optuna_study_iter2.db'"
tar -C "$W" -czf - tracking
REMOTE
tar -C "$W" -xzf "$W/raw.tar.gz"
PYTHONPATH=. "$PY" -m scripts.filter_tracking "$W/tracking"
tar -C "$W" -czf "$DEST/$NAME" tracking
(cd "$DEST" && sha256sum "$NAME" | tee "$NAME.sha256")
