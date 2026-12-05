"""Supervise one CUDA worker, with restartable model and frame records."""
from collections import Counter
import json
from os import environ
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time

from metrics import METRICS_PROTOCOL
from oom_policy import oom_for, read_ooms

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
OUT = ROOT / 'results'
LOGS = ROOT / 'logs' / 'runs'
LOGS.mkdir(parents=True, exist_ok=True)
QUEUE = SCRIPTS / 'queue.json'
DATABASE = OUT / 'scores.sqlite3'
PYTHON = str(ROOT / 'gpu-env/bin/python')
PROBES = ['NYUv2', 'iBims-1', 'HAMMER', 'KITTI', 'DDAD', 'DIODE', 'ETH3D', 'TUM-fr3-walking_xyz']


def wait_for_visualization():
    marker = OUT / 'gpu-visualization-handoff.json'
    if not marker.exists():
        return
    job = json.loads(marker.read_text())
    path = Path('/proc') / str(job['waiter']) / 'stat'
    while path.exists():
        try:
            fields = path.read_text().rsplit(') ', 1)[1].split()
        except FileNotFoundError:
            break
        if fields[0] == 'Z' or fields[19] != job['start_ticks']:
            break
        time.sleep(2)
    marker.unlink(missing_ok=True)


def record(statuses):
    target = OUT / 'queue-status.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(statuses, indent=2, ensure_ascii=False))
    temporary.replace(target)

def coverage(model, expected):
    if not DATABASE.exists():
        return {}
    with sqlite3.connect(DATABASE, timeout=10) as db:
        try:
            rows = db.execute("""SELECT frames.model, dataset, frame FROM frames JOIN runs ON runs.model=frames.model
                                 WHERE frames.model GLOB ? AND json_type(scores,'$.error') IS NULL
                                 AND json_extract(settings,'$.metrics_protocol')=?""",
                              (model + '@*', METRICS_PROTOCOL))
            counts = {}
            for run, name, frame in rows:
                if frame in expected.get(name, ()):
                    counts.setdefault(run, Counter())[name] += 1
            return dict(counts)
        except sqlite3.OperationalError as exc:
            if 'no such table' not in str(exc):
                raise
            return {}

def outcomes(model, expected, good):
    oom = read_ooms(DATABASE)
    failures = {dataset: details for dataset in expected
                if (details := oom_for(oom, model, dataset))}
    required = {dataset: ids for dataset, ids in expected.items() if dataset not in failures}
    if any(all(counts.get(dataset, 0) == len(ids) for dataset, ids in expected.items())
           for counts in good.values()):
        return ('complete' if len(expected) == 8 else 'available-complete'), failures
    if not required or any(all(counts.get(dataset, 0) == len(ids) for dataset, ids in required.items())
                           for counts in good.values()):
        if failures:
            return ('gpu-oom-load' if (model, '') in oom else 'gpu-oom-dataset'), failures
    return None, failures


def execute(model, settings, path, probe=0, environment=None, refresh=()):
    python = str(ROOT / environment / 'bin/python') if environment else PYTHON
    arguments = [python, '-u', str(SCRIPTS / 'bench.py'), model]
    if refresh:
        arguments += ['--refresh']
        for dataset in refresh:
            arguments += ['--dataset', dataset]
    if probe:
        arguments += ['--probe', str(probe)]
        for name in PROBES:
            arguments += ['--dataset', name]
    env = {**environ, **settings, 'OMP_NUM_THREADS': '2',
           'OPENBLAS_NUM_THREADS': '1', 'HF_HUB_OFFLINE': '1', 'PYTHONUNBUFFERED': '1'}
    if environment:
        libs = sorted((ROOT / environment / 'lib/python3.11/site-packages/nvidia').glob('*/lib'))
        env['LD_LIBRARY_PATH'] = ':'.join([*(str(lib) for lib in libs), '/usr/local/cuda-11.8/lib64', environ.get('LD_LIBRARY_PATH', '')]).rstrip(':')
    with path.open('a') as log:
        print(time.strftime('%FT%T%z'), settings, flush=True, file=log)
        result = subprocess.run(arguments, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    return result.returncode

def failure_log(path):
    lines = path.read_text(errors='replace').splitlines()
    for index in range(len(lines)-1, -1, -1):
        if re.match(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{4} \{', lines[index]):
            lines = lines[index:]
            break
    return '\n'.join(lines[-14:])

def validate_overlapping_timings():
    notes = OUT / 'timing-replays.json'
    if not notes.exists():
        return
    runs = json.loads(notes.read_text())
    manifest = json.loads((OUT / 'data-manifest.json').read_text())
    for model, item in runs.items():
        if item['state'] == 'complete':
            continue
        existing = coverage(model, {name: {row['id'] for row in frames}
                                    for name, frames in manifest.items()})
        if not any(all(counts.get(name, 0) == len(manifest[name]) for name in item['datasets'])
                   for counts in existing.values()):
            continue
        log = LOGS / f'{model}.timing-repeat.log'
        result = execute(model, item['settings'], log, refresh=item['datasets'])
        if result != 0:
            raise RuntimeError(f'Timing repeat failed: {log}')
        signatures = coverage(model, {name: {row['id'] for row in frames}
                                      for name, frames in manifest.items()})
        assert any(all(counts.get(name, 0) == len(manifest[name]) for name in item['datasets'])
                   for counts in signatures.values())
        item['state'] = 'complete'
        temporary = notes.with_suffix('.tmp')
        temporary.write_text(json.dumps(runs, indent=2))
        temporary.replace(notes)


def main():
    wait_for_visualization()
    statuses = {}
    target = OUT / 'queue-status.json'
    if target.exists():
        statuses.update(json.loads(target.read_text()))
    previous = None
    while True:
        subprocess.run([sys.executable, str(SCRIPTS / 'manifest.py')], cwd=ROOT, check=True)
        manifest = json.loads((OUT / 'data-manifest.json').read_text())
        if not manifest:
            time.sleep(20)
            continue
        expected = {name: {frame['id'] for frame in frames} for name, frames in manifest.items()}
        validate_overlapping_timings()
        todo = json.loads(QUEUE.read_text())
        active = False
        for model, item in todo.items():
            if item.get('defer'):
                continue
            good = coverage(model, expected)
            resolved, failures = outcomes(model, expected, good)
            if resolved:
                previous_run = statuses.get(model, {})
                statuses[model] = dict(state=resolved, coverage=good, oom=failures)
                if previous_run.get('log'):
                    statuses[model]['log'] = previous_run['log']
                continue
            absent = [path for path in item['requires'] if not (ROOT / path).exists()]
            if absent:
                statuses[model] = dict(state='waiting-for-files', paths=absent)
                continue
            marker = item.get('revision', 0)
            prior = statuses.get(model, {})
            if prior.get('state') in {'execution-failed', 'incomplete'} and prior.get('revision') == marker:
                continue
            options = item['settings']
            resume = options.index(prior['config']) if prior.get('state') == 'running' and prior.get('config') in options else None
            start = resume if resume is not None else 0
            for i in range(start, len(options)):
                option = options[i]
                probe_log = LOGS / f'{model}.{i}.probe.log'
                if i != resume:
                    statuses[model] = dict(state='probing', config=option, log=str(probe_log.relative_to(ROOT)))
                    record(statuses)
                    rc = execute(model, option, probe_log, probe=2, environment=item.get('environment'))
                    probe_tail = failure_log(probe_log)
                    resolved, failures = outcomes(model, expected, good)
                    if resolved:
                        statuses[model] = dict(state=resolved, revision=marker, config=option,
                                               coverage=good, oom=failures, log=str(probe_log.relative_to(ROOT)))
                        record(statuses)
                        active = True
                        break
                    if not failures and (rc or 'saved 0/' in probe_tail or 'saved 1/' in probe_tail):
                        statuses[model] = dict(state='execution-failed', revision=marker, config=option,
                                               tail=probe_tail, log=str(probe_log.relative_to(ROOT)))
                        record(statuses)
                        continue
                else:
                    print(time.strftime('%FT%T%z'), 'Resuming benchmark', model, option, flush=True)
                run_log = LOGS / f'{model}.{i}.log'
                statuses[model] = dict(state='running', config=option, log=str(run_log.relative_to(ROOT)))
                record(statuses)
                rc = execute(model, option, run_log, environment=item.get('environment'))
                final = coverage(model, expected)
                resolved, failures = outcomes(model, expected, final)
                state = resolved or ('execution-failed' if rc else 'incomplete')
                statuses[model] = dict(state=state, config=option, revision=marker, coverage=final,
                                       oom=failures, tail=failure_log(run_log), log=str(run_log.relative_to(ROOT)))
                record(statuses)
                active = True
                if resolved or failures:
                    break
            if active:
                break
        record(statuses)
        if statuses != previous:
            print(time.strftime('%FT%T%z'), {k: v['state'] for k, v in statuses.items()}, flush=True)
            previous = statuses.copy()
        if not active:
            time.sleep(20)

if __name__ == '__main__':
    main()
