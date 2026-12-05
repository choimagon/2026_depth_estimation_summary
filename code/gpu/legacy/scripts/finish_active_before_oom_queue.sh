#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
worker=$1
previous_run=$2
while test -r "/proc/$worker/cmdline" && grep -aq 'scripts/bench.py' "/proc/$worker/cmdline"; do
    sleep 5
done
gpu-env/bin/python - "$previous_run" <<'PY'
import sqlite3
import sys
from pathlib import Path
sys.path.insert(0, 'scripts')
from oom_policy import is_cuda_oom, record_oom
run = sys.argv[1]
model = run.rsplit('@', 1)[0]
database = Path('results/scores.sqlite3')
with sqlite3.connect(database) as connection:
    failures = connection.execute("""
        SELECT dataset, json_extract(scores, '$.error') FROM frames
        WHERE model=? AND json_type(scores,'$.error') IS NOT NULL
    """, (run,)).fetchall()
for dataset, error in failures:
    if is_cuda_oom(error):
        record_oom(database, model, dataset, run, 'benchmark', error)
        print('Recovered confirmed GPU OOM from active worker', model, dataset, flush=True)
PY
exec gpu-env/bin/python -u scripts/run_queue.py
