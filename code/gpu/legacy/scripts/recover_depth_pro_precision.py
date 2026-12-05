"""Choose an FP32 recovery after a non-finite Depth Pro FP16 probe."""
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time

from handoff_gpu import process, wait_for
from oom_policy import read_ooms

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
MODEL = 'Depth-Pro-RGB'
ERROR = 'ValueError: empty GT or non-finite prediction on GT support'


def recover_profile(model_run):
    if any(model == MODEL for model, _ in read_ooms(RESULTS/'scores.sqlite3')):
        print('Confirmed CUDA OOM recorded. Retaining the scheduled profile.', flush=True)
        return
    with sqlite3.connect(f'file:{RESULTS}/probes.sqlite3?mode=ro', uri=True, timeout=20) as db:
        measured, errors, non_finite = db.execute(
            """SELECT COUNT(*), SUM(json_type(scores,'$.error') IS NOT NULL),
                      SUM(json_extract(scores,'$.error') = ?)
               FROM frames WHERE model = ?""", (ERROR, model_run)).fetchone()
    if measured != 16 or not errors or errors != non_finite:
        print('Probe does not show a complete numerical-failure evaluation.', measured, errors, non_finite,
              flush=True)
        return
    queue_file = ROOT/'scripts/queue.json'
    queue = json.loads(queue_file.read_text())
    entry = queue[MODEL]
    entry['settings'] = [{'DEPTH_PATCH_BATCH': '4'}]
    entry['revision'] = entry.get('revision', 0) + 1
    temporary = queue_file.with_suffix('.tmp')
    temporary.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + '\n')
    probe = ROOT/'logs/runs/Depth-Pro-RGB.0.probe.log'
    probe.rename(probe.with_name('Depth-Pro-RGB.fp16-native.probe.log'))
    temporary.replace(queue_file)
    print('FP16 probe errors:', errors, 'FP32 profile:', entry['settings'][0], flush=True)


def main():
    supervisor, worker = map(int, sys.argv[1:3])
    model_run = sys.argv[3]
    initial = process(worker)
    assert initial and initial[1] == supervisor and MODEL.encode() in initial[3] and b'--probe' in initial[3]
    running = process(supervisor)
    assert running and b'scripts/run_queue.py' in running[3]
    status = json.loads((RESULTS/'queue-status.json').read_text())[MODEL]
    assert status['state'] == 'probing' and status['config'] == {'DEPTH_FP16':'1'}
    os.kill(supervisor, signal.SIGSTOP)
    completed = False
    try:
        wait_for(supervisor, lambda state: state is not None and state[0] == 'T', 5)
        while True:
            state = process(worker)
            if state is None or state[0] == 'Z':
                break
            assert state[2] == initial[2] and state[1] == supervisor
            time.sleep(2)
        completed = True
        recover_profile(model_run)
    finally:
        if completed:
            os.kill(supervisor, signal.SIGKILL)
            with (ROOT/'logs/run-queue-depth-pro-resume.log').open('ab', buffering=0) as log:
                resumed = subprocess.Popen(['flock', '-w', '20', 'results/gpu.lock',
                                            str(ROOT/'gpu-env/bin/python'), '-u', 'scripts/run_queue.py'], cwd=ROOT,
                                           stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
                print('Restarted supervisor under GPU queue lock:', resumed.pid, flush=True)
        else:
            os.kill(supervisor, signal.SIGCONT)


if __name__ == '__main__':
    main()
