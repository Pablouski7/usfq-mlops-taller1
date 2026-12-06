#!/usr/bin/env bash
# Empaqueta en Pandora una copia del tracking (BD SQLite + árbol completo de artefactos por defecto)
# y la deja FUERA del repo (se adjunta como asset de release, no se versiona).
# Uso: [SUFFIX=_iter2] scripts/export_tracking.sh [DIR_DESTINO_LOCAL] ["ID_EXP1 ID_EXP2 ..."]
# SUFFIX anade un sufijo al nombre del archivo (para no sobrescribir exportaciones anteriores).
set -euo pipefail
DEST="${1:-$HOME/Documents/02_Estudio/USFQ Maestría/MLOps/Talleres/Taller 1/entrega}"
EXP="${2:-}"
[[ $# -le 2 && "$EXP" =~ ^([0-9]+(\ [0-9]+)*)?$ ]] || { printf 'IDs inválidos: usa una lista de enteros separados por espacios\n' >&2; exit 2; }
[[ "${SUFFIX:-}" =~ ^[a-zA-Z0-9_-]*$ ]] || { printf 'SUFFIX inválido\n' >&2; exit 2; }
mkdir -p "$DEST"
STAMP=$(date +%Y%m%d_%H%M%S)${SUFFIX:-}
NAME="taller1_tracking_$STAMP.tar.gz"
if [[ -e "$DEST/$NAME" || -e "$DEST/$NAME.partial" ]]; then
  printf 'El destino ya existe: %s\n' "$DEST/$NAME" >&2
  exit 1
fi
trap 'if [[ -e "$DEST/$NAME.partial" ]]; then printf "Exportación incompleta, no usar: %s\n" "$DEST/$NAME.partial" >&2; fi' EXIT
ssh -o BatchMode=yes pandora-vpn "bash -s" "$EXP" > "$DEST/$NAME.partial" <<'REMOTE'
set -euo pipefail
EXP="$*"  # ssh une los argumentos: cada ID llega por separado
T=~/Projects/usfq-mlops/state/tracking
W=$(mktemp -d)
trap 'rm -rf -- "$W"' EXIT
mkdir -p "$W/tracking/artifacts"
sqlite3 -cmd '.timeout 10000' "$T/mlflow.db" ".backup '$W/tracking/mlflow.db'"
[[ $(sqlite3 "$W/tracking/mlflow.db" 'pragma integrity_check;') = ok ]]
if [ -z "$EXP" ]; then
  cp -a "$T/artifacts/." "$W/tracking/artifacts/"
  URIS=$(sqlite3 "$W/tracking/mlflow.db" 'select storage_location from model_versions;')
  while IFS= read -r uri; do
    case "$uri" in
      '') continue ;;
      mlflow-artifacts:/*) test -f "$W/tracking/artifacts/${uri#mlflow-artifacts:/}/MLmodel" ;;
      *) printf 'URI de modelo no portable: %s\n' "$uri" >&2; exit 1 ;;
    esac
  done <<< "$URIS"
else
  printf 'Exportación parcial: la base incluye metadatos de experimentos no copiados.\n' >&2
  for E in $EXP; do cp -a "$T/artifacts/$E" "$W/tracking/artifacts/$E"; done
fi
tar -C "$W" -czf - tracking
REMOTE
tar -tzf "$DEST/$NAME.partial" >/dev/null
mv --no-clobber -- "$DEST/$NAME.partial" "$DEST/$NAME"
[[ ! -e "$DEST/$NAME.partial" ]]
(cd "$DEST" && sha256sum "$NAME" | tee "$NAME.sha256")
