#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec 9>results/service-recovery.lock
flock -n 9 || exit 0
test ! -f results/report-verified || exit 0
if flock -n results/gpu.lock true; then
    nohup bash scripts/resume_queue.sh >> logs/run-queue-restarts.log 2>&1 </dev/null 9>&- &
    echo "Restarted GPU queue as PID $!"
fi
if ! pgrep -u "$(id -u)" -f '^bash scripts/refresh-report\.sh$' >/dev/null; then
    nohup bash scripts/refresh-report.sh >> logs/report-refresh.log 2>&1 </dev/null 9>&- &
    echo "Restarted report refresh as PID $!"
fi
if ! pgrep -u "$(id -u)" -f '^bash -c until test -f results/report-verified; do gpu-env/bin/python scripts/verify_report\.py;' >/dev/null; then
    nohup bash -c 'until test -f results/report-verified; do gpu-env/bin/python scripts/verify_report.py; sleep 150; done' >> logs/final-verification.log 2>&1 </dev/null 9>&- &
    echo "Restarted final verification as PID $!"
fi
