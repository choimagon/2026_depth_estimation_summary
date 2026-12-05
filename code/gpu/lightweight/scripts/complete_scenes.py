"""Recover a representative frame scored by all applicable models where possible."""
from collections import Counter
import fcntl
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory, mkdtemp

import cv2
import numpy as np
import torch

from bench import load_frame
from metrics import evaluate
from oom_policy import oom_for, read_ooms
from report import DATASETS, RESULTS, SCRIPTS, read, records
from scenes import save_scene


def choose(manifests, preferred, selected, frames, ooms):
    plans={}
    for dataset in DATASETS:
        ranks=Counter()
        by_frame={row['id']:row for row in manifests[dataset]}
        applicable={}
        for model,run in selected.items():
            if oom_for(ooms,model,dataset):
                continue
            good={key for key,value in frames[(run,dataset)].items() if 'error' not in value[0]}
            if good:
                applicable[model]=(run,good)
                ranks.update(good)
        if ranks:
            ranked=max(ranks.values())
            candidates=sorted(key for key,count in ranks.items() if count==ranked)
            chosen=preferred[dataset] if ranks[preferred[dataset]]==ranked else candidates[len(candidates)//2]
            changed=chosen!=preferred[dataset]
            model_runs={model:run for model,(run,good) in applicable.items() if chosen in good}
            missing={model:run for model,run in model_runs.items()
                     if changed or not (RESULTS/'scenes'/dataset/(run+'.png')).is_file()}
            if changed or missing:
                plans[dataset]=(by_frame[chosen],missing,changed)
    return plans


def predict_one(model, spec, dataset, frame, destination):
    from adapters import create
    infer=create(spec)
    rgb,gt,camera=load_frame(frame)
    with torch.inference_mode():
        pred=infer(rgb,camera)
    if isinstance(pred,torch.Tensor):
        pred=pred.float().detach().cpu().numpy()
    torch.cuda.synchronize()
    raw=np.squeeze(pred).astype(np.float32,copy=False)
    result=evaluate(gt,raw,spec['kind'])
    save_scene(destination,rgb,gt,raw,result,spec['kind'])
    print(dataset,frame['id'],model,infer.input_shape,flush=True)


def main():
    import argparse, subprocess, sys
    ap=argparse.ArgumentParser()
    ap.add_argument('--one',nargs=6)
    args=ap.parse_args()
    specs=read(SCRIPTS/'models.json')
    manifests=read(RESULTS/'data-manifest.json')
    if args.one:
        model,dataset,frame,output,run,frame_source=args.one
        assert torch.cuda.is_available()
        cv2.setNumThreads(1)
        torch.set_num_threads(2)
        config=json.loads(Path(frame_source).read_text())
        assert config['id']==frame
        predict_one(model,specs[model],dataset,config,Path(output)/dataset/run)
        return
    with (RESULTS/'gpu-worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        preferred=read(RESULTS/'scene-ids.json')
        expected={name:{row['id'] for row in records} for name,records in manifests.items()}
        db=RESULTS/'scores.sqlite3'
        _,selected,frames=records(db,specs,expected)
        plans=choose(manifests,preferred,selected,frames,read_ooms(db))
        if not plans:
            print('All available representative predictions are present.')
            return
        with TemporaryDirectory(prefix='scenes-recovery.',dir=RESULTS) as work:
            scratch=Path(work)
            for dataset,(record,missing,replaced) in plans.items():
                frame_config=scratch/f'{dataset}-frame.json'
                frame_config.write_text(json.dumps(record))
                initial=RESULTS/'scenes'/dataset
                if not replaced and initial.is_dir():
                    (scratch/dataset).mkdir()
                    for file in initial.iterdir():
                        copyfile(file,scratch/dataset/file.name)
                for model,run in missing.items():
                    subprocess.run([sys.executable,__file__,'--one',model,dataset,record['id'],
                                   str(scratch),run,str(frame_config)],check=True)
            archived=RESULTS/'scenes-initial'
            archived.mkdir(exist_ok=True)
            for dataset,(record,_,replacement) in plans.items():
                initial=RESULTS/'scenes'/dataset
                if initial.is_dir():
                    backup=archived/dataset
                    if backup.exists():
                        backup=Path(mkdtemp(prefix=dataset+'.',dir=archived))/dataset
                    initial.replace(backup)
                (scratch/dataset).replace(initial)
                preferred[dataset]=record['id']
            next_manifest=RESULTS/'scene-ids.next.json'
            next_manifest.write_text(json.dumps(preferred,indent=2)+'\n')
            next_manifest.replace(RESULTS/'scene-ids.json')


if __name__=='__main__':
    main()
