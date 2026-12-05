#!/usr/bin/env bash
# Copia el repo (sin .git, .venv ni nada privado) al workspace del contenedor lab en Pandora.
set -euo pipefail
cd "$(dirname "$0")/.."
rsync -a --delete --exclude '.git' --exclude '.venv' --exclude '__pycache__' --exclude '.pytest_cache' \
  --exclude 'snapshot_privado' --exclude 'mlruns' --exclude '*.db' --exclude 'exports/' --exclude 'reports/' --exclude 'optuna/' \
  ./ pandora-vpn:Projects/usfq-mlops/workspace/taller1/
