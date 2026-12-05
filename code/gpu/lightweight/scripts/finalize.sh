#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_path="$PWD/gpu-env/bin/python"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
case "${1:-}" in
    progress)
        "$python_path" scripts/report.py
        "$python_path" scripts/verify_report.py results/progress
        ;;
    final)
        "$python_path" - <<'PY'
import json
specs=json.load(open('scripts/models.json'))
status=json.load(open('results/status.json'))
terminal={'completed','completed-with-errors','oom','failed','missing-weights','incompatible'}
assert all(status.get(model,{}).get('state') in terminal for model in specs),status
PY
        "$python_path" scripts/complete_scenes.py 2>&1 | tee logs/final-scenes.log
        "$python_path" scripts/report.py --final
        "$python_path" scripts/verify_report.py results/delivery
        "$python_path" scripts/report.py
        "$python_path" scripts/verify_report.py results/progress
        sha256sum scripts/{adapters.py,bench.py,metrics.py,models.json,report.py,verify_report.py,training.json,complete_scenes.py} > provenance/execution-scripts.sha256
        ;;
    *) echo "Use progress or final" >&2; exit 2 ;;
esac
