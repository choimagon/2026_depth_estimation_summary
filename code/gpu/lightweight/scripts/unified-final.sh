#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_path="$PWD/gpu-env/bin/python"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
"$python_path" scripts/unified_report.py --final
"$python_path" scripts/verify_unified.py results/unified-delivery
"$python_path" scripts/verify_unified_render.py results/unified-delivery
sha256sum scripts/{bench.py,adapters.py,metrics.py,models.json,unified_report.py,unified_data.py,verify_unified.py,verify_unified_render.py,capture_hardware.py} > provenance/unified-execution-scripts.sha256
bash scripts/finalize.sh progress
