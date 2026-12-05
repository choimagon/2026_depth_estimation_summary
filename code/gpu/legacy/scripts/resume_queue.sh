#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "$#" -eq 1 ]; then
    worker=$1
    while test -r "/proc/$worker/cmdline" && grep -aq 'scripts/bench.py' "/proc/$worker/cmdline"; do
        sleep 10
    done
fi
exec flock results/gpu.lock gpu-env/bin/python -u scripts/run_queue.py
