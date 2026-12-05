#!/usr/bin/env bash
# Empaqueta en Pandora una copia consistente del tracking (BD SQLite + artefactos del experimento)
# y la deja FUERA del repo (se adjunta como asset de release, no se versiona).
# Uso: scripts/export_tracking.sh [DIR_DESTINO_LOCAL] [ID_EXPERIMENTO]
set -euo pipefail
DEST="${1:-$HOME/Documents/02_Estudio/USFQ Maestría/MLOps/Talleres/Taller 1/entrega}"
EXP="${2:-}"
mkdir -p "$DEST"
STAMP=$(date +%Y%m%d)
ssh pandora-vpn "bash -s" "$STAMP" "$EXP" <<'REMOTE'
set -euo pipefail
STAMP="$1"; EXP="${2:-}"
T=~/Projects/usfq-mlops/state/tracking
W=$(mktemp -d)
mkdir -p "$W/tracking"
sqlite3 "$T/mlflow.db" ".backup '$W/tracking/mlflow.db'"
if [ -z "$EXP" ]; then
  EXP=$(sqlite3 "$W/tracking/mlflow.db" "select experiment_id from experiments where name='taller1-mit-eventos-adversos';")
fi
mkdir -p "$W/tracking/artifacts"
cp -a "$T/artifacts/$EXP" "$W/tracking/artifacts/$EXP"
sqlite3 "$W/tracking/mlflow.db" "pragma integrity_check;"
tar -C "$W" -czf ~/taller1_tracking_$STAMP.tar.gz tracking
rm -rf "$W"
ls -l ~/taller1_tracking_$STAMP.tar.gz
REMOTE
scp -q "pandora-vpn:taller1_tracking_$STAMP.tar.gz" "$DEST/"
(cd "$DEST" && sha256sum "taller1_tracking_$STAMP.tar.gz" | tee "taller1_tracking_$STAMP.tar.gz.sha256")
