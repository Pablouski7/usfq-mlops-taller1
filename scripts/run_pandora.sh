#!/usr/bin/env bash
# Ejecuta un modulo del repo dentro del contenedor lab (MLFLOW_TRACKING_URI=http://mlflow:5000 ya definido).
# Uso: scripts/run_pandora.sh src.train | src.compare_select | src.infer | src.export | pytest
set -euo pipefail
CMD="python -m $1"; [ "$1" = "pytest" ] && CMD="python -m pytest -q"
ssh pandora-vpn "cd ~/Projects/usfq-mlops && docker compose exec -T -e PYTHONPATH=/work/taller1 -e MLFLOW_DISABLE_AGENT_HINT=1 -e GIT_PYTHON_REFRESH=quiet lab bash -lc 'cd /work/taller1 && $CMD'"
