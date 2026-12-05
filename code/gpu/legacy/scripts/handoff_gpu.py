"""Yield the exclusive benchmark GPU to an already queued visualization."""
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'


def process(pid):
    directory = Path('/proc') / str(pid)
    try:
        fields = (directory / 'stat').read_text().rsplit(') ', 1)[1].split()
        args = (directory / 'cmdline').read_bytes().split(b'\0')
    except FileNotFoundError:
        return None
    return fields[0], int(fields[1]), fields[19], args


def wait_for(pid, predicate, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = process(pid)
        if predicate(state):
            return state
        time.sleep(.1)
    raise RuntimeError(f'Unexpected state for PID {pid}: {process(pid)}')


def recorded_rows(model_run, max_row=None):
    with sqlite3.connect(f'file:{RESULTS}/scores.sqlite3?mode=ro', uri=True, timeout=20) as db:
        if max_row is None:
            max_row = db.execute('SELECT MAX(rowid) FROM frames').fetchone()[0]
        rows = db.execute('''SELECT rowid, dataset, frame, ms, vram_mib, scores FROM frames
                             WHERE model=? AND rowid<=? ORDER BY rowid''', (model_run, max_row)).fetchall()
    digest = sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()
    return dict(checkpoint_rowid=max_row, frames=len(rows), sha256=digest)


def main():
    supervisor, worker, waiter = map(int, sys.argv[1:4])
    preview, model_run = sys.argv[4:6]
    supervisor_state = process(supervisor)
    assert supervisor_state and any(arg.endswith(b'scripts/run_queue.py') for arg in supervisor_state[3])
    worker_state = process(worker)
    model = model_run.split('@', 1)[0]
    assert worker_state and worker_state[1] == supervisor
    assert worker_state[3][-3:-1] == [str(ROOT / 'scripts/bench.py').encode(), model.encode()]
    queued = process(waiter)
    assert queued and b'results/gpu-worker.lock' in queued[3] and preview.encode() in queued[3]
    job = json.loads((RESULTS/'queue-status.json').read_text())[model]
    assert job['state'] == 'running'
    filename = job['log']
    assert model_run in (ROOT/filename).read_text()
    marker = RESULTS/'gpu-visualization-handoff.json'
    audit = RESULTS/'gpu-visualization-handoff-audit.json'
    temporary = marker.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(waiter=waiter, start_ticks=queued[2], script=preview)))
    temporary.replace(marker)
    terminated = False
    os.kill(supervisor, signal.SIGSTOP)
    try:
        wait_for(supervisor, lambda state: state is not None and state[0] == 'T', 5)
        active = process(worker)
        assert active and active[2] == worker_state[2] and active[0] not in {'T', 'Z'}
        active_photo = process(waiter)
        assert active_photo and active_photo[2] == queued[2]
        os.kill(worker, signal.SIGTERM)
        terminated = True
        wait_for(worker, lambda state: state is None or state[0] == 'Z', 20)
        snapshot = recorded_rows(model_run)
        audit.write_text(json.dumps(dict(model_run=model_run, profile=job['config'], previous_worker=worker,
                                         visualization_waiter=waiter, **snapshot), indent=2))
        print(time.strftime('%FT%T%z'), 'Released GPU', model_run, snapshot, flush=True)
    finally:
        if not terminated:
            os.kill(supervisor, signal.SIGCONT)
            marker.unlink(missing_ok=True)
    os.kill(supervisor, signal.SIGKILL)
    print(time.strftime('%FT%T%z'), 'Starting same-config resume supervisor', flush=True)
    with (ROOT/'logs/run-queue-visualization-resume.log').open('ab', buffering=0) as log:
        task = subprocess.Popen(['flock', '-w', '20', 'results/gpu.lock', str(ROOT/'gpu-env/bin/python'), '-u',
                                 'scripts/run_queue.py'], cwd=ROOT, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=log, start_new_session=True)
    print('Resume flock PID', task.pid, flush=True)


if __name__ == '__main__':
    main()
