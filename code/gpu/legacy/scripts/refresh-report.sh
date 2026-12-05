#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
while [ ! -e results/report-verified ]; do
    flock -n results/report.lock gpu-env/bin/python scripts/report.py || true
    sleep 150
done
