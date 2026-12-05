"""Run the separate lightweight CUDA queue in priority order."""
import fcntl
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

from oom_policy import read_ooms

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results'
STATUS = OUT/'status.json'
TERMINAL = {'completed','completed-with-errors','oom','failed','missing-weights','incompatible'}


def load(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def store(mapping):
    temporary=STATUS.with_suffix('.tmp')
    temporary.write_text(json.dumps(mapping, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(STATUS)


def launch(model, revision, probe):
    stage = f'{time.time_ns()}.probe' if probe else 'full'
    path=ROOT/'logs'/f'{model}.{revision}.{stage}.log'
    command=[sys.executable, '-u', str(ROOT/'scripts/bench.py'), model]
    if probe:
        command.extend(['--probe','2'])
    env={**os.environ, 'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1','HF_HUB_OFFLINE':'1'}
    print(time.strftime('%F %T'), model, stage, path, flush=True)
    with path.open('a') as stream:
        result=subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
    return path, result.returncode


def full_coverage(model):
    dbfile = OUT/'scores.sqlite3'
    if not dbfile.is_file():
        return {}
    with sqlite3.connect(f'file:{dbfile}?mode=ro', uri=True, timeout=30) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='frames'").fetchone():
            return {}
        rows = db.execute("""SELECT model,dataset,frame FROM frames WHERE model GLOB ?
                             """,(model+'@*',))
        runs = {}
        for run, dataset, frame in rows:
            runs.setdefault(run,{}).setdefault(dataset,set()).add(frame)
    return runs


def main():
    statuses=load(STATUS,{})
    expected={k:{f['id'] for f in v} for k,v in load(OUT/'data-manifest.json').items()}
    while True:
        specs=load(ROOT/'scripts/models.json')
        ran=False
        for model, spec in specs.items():
            revision=spec.get('revision',0)
            if spec.get('excluded'):
                statuses[model]={'state':spec['excluded'],'reason':spec['reason'],'log':spec.get('proof',''),
                                 'revision':revision}
                continue
            if spec.get('gate') and not (ROOT/spec['gate']).is_file():
                statuses.setdefault(model,{'state':'preparing'})
                break
            previous=statuses.get(model,{})
            if previous.get('revision')==revision and previous.get('state') in TERMINAL:
                continue
            required = [*(ROOT/p for p in spec['checkpoint']), ROOT/'provenance'/f'{spec["repo"]}.revision']
            if any(not p.is_file() for p in required):
                statuses[model]={'state':'preparing','reason':'저자 가중치 또는 코드 준비 중','revision':revision}
                break
            ran=True
            if previous.get('state')!='running' or previous.get('revision')!=revision:
                statuses[model]={'state':'probing','revision':revision}
                store(statuses)
                probe, code=launch(model,revision,probe=True)
                text=probe.read_text(errors='replace')
                failed = code
                found_oom=any(name==model for name,_ in read_ooms(OUT/'scores.sqlite3'))
                if failed and not found_oom:
                    statuses[model]={'state':'failed','revision':revision,'log':str(probe.relative_to(ROOT)),
                                     'reason':'CUDA 예비 실행 실패 또는 비유한 출력 확인'}
                    store(statuses)
                    continue
            statuses[model]={'state':'running','revision':revision}
            store(statuses)
            path, code=launch(model,revision,probe=False)
            ooms=read_ooms(OUT/'scores.sqlite3')
            scoped={dataset for dataset in expected if (model,dataset) in ooms or (model,'') in ooms}
            coverage=full_coverage(model)
            total=max((sum(expected[dataset]==frames.get(dataset,set()) for dataset in expected if dataset not in scoped)
                       for frames in coverage.values()),default=0)
            errors = 0
            if total:
                with sqlite3.connect(OUT/'scores.sqlite3', timeout=30) as db:
                    error_counts = dict(db.execute(
                        "SELECT model,COUNT(*) FROM frames WHERE model GLOB ? AND json_type(scores,'$.error') IS NOT NULL GROUP BY model",
                        (model+'@*',)))
                    run = max(coverage, key=lambda key: sum(len(x) for x in coverage[key].values()))
                    errors = error_counts.get(run, 0)
            state = ('completed-with-errors' if errors else 'completed') if total==8 else (
                'oom' if scoped and total+len(scoped)==8 else 'failed')
            statuses[model]={'state':state,'revision':revision,'log':str(path.relative_to(ROOT)),
                             'returncode':code,'complete_datasets':total, 'oom_datasets':sorted(scoped), 'errors':errors}
            store(statuses)
            break
        store(statuses)
        if all(statuses.get(model,{}).get('state') in TERMINAL for model in specs):
            return
        if not ran:
            time.sleep(20)


if __name__=='__main__':
    with (OUT/'light-queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
