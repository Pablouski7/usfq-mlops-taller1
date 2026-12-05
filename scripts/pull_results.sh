#!/usr/bin/env bash
# Trae reports/ y exports/ generados en Pandora (nunca contienen datos personales).
set -euo pipefail
cd "$(dirname "$0")/.."
W=pandora-vpn:Projects/usfq-mlops/workspace/taller1
mkdir -p reports exports
rsync -a --exclude figures $W/reports/ reports/
rsync -a $W/exports/ exports/
