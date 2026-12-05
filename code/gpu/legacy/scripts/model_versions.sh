#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
{
    for path in models/*; do
        revision=$(git -C "$path" rev-parse HEAD 2>/dev/null) || continue
        printf '%s %s %s\n' "$path" "$revision" "$(git -C "$path" remote get-url origin)"
    done
    gpu-env/bin/python -m pip freeze
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
} > results/model-versions.txt
