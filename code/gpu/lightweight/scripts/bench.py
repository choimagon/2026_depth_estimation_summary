"""Run resumable, per-frame depth evaluation on the configured CUDA GPU."""
import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time
import traceback

import cv2
import numpy as np
from PIL import Image
import torch

from adapters import create
from metrics import METRICS_PROTOCOL, evaluate
from scenes import save_scene
from oom_policy import is_cuda_oom, oom_for, read_ooms, record_oom

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results'

def relative_path(path):
    return ROOT / path

def load_frame(row):
    bgr = cv2.imread(str(relative_path(row['rgb'])), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError('unreadable RGB')
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    with Image.open(relative_path(row['gt'])) as item:
        raw = np.array(item)
        if row['encoding'] == 'moge_log_png':
            near, far = (float(item.info[key]) for key in ['near', 'far'])
            normalized = (raw.astype(np.float32) - 1) / 65533
            depth = near * np.exp(normalized * np.log(far / near))
            depth *= float(item.info.get('unit', 1))
            depth[(raw == 0) | (raw == 65535)] = np.nan
            camera = np.array(json.loads(relative_path(row['meta']).read_text())['intrinsics'])
            camera = (camera * np.array([[w], [h], [1]])).astype(np.float32)
        else:
            depth = raw.astype(np.float32) / 5000
            camera = np.array(row['calibration'], dtype=np.float32)
    if rgb.shape[:2] != depth.shape or camera.shape != (3, 3):
        raise ValueError(f'invalid shapes: RGB {rgb.shape}, GT {depth.shape}, K {camera.shape}')
    return rgb, depth, camera

def calculate(gt, prediction, entry, shape, rgb=None, scene_path=None):
    try:
        result = evaluate(gt, prediction, entry['kind'])
        result['input_shape'] = shape
        if scene_path is not None:
            save_scene(scene_path, rgb, gt, prediction, result, entry['kind'])
        return result
    except Exception as err:
        return {'error': f'{type(err).__name__}: {err}'}

def save_error(db, model, dataset, frame, err):
    save(db, model, dataset, frame, None, None, {'error': f'{type(err).__name__}: {err}'})

def save(db, model, dataset, frame, elapsed, memory, record):
    with db:
        db.execute('INSERT OR REPLACE INTO frames VALUES (?, ?, ?, ?, ?, ?)',
                   (model, dataset, frame, elapsed, memory, json.dumps(record, allow_nan=False)))

def run_dataset(db, entry, model, infer, name, frames, executor, refresh=False, scene_id=None):
    seen = set(row[0] for row in db.execute(
        "SELECT frame FROM frames WHERE model=? AND dataset=? AND json_type(scores,'$.error') IS NULL",
        (model, name)
    ))
    if refresh:
        seen.clear()
    pending = []
    inputs = (frame for frame in frames if frame['id'] not in seen)
    def submit(frame):
        return (frame, executor.submit(load_frame, frame)) if frame else None
    upcoming = submit(next(inputs, None))
    done = len(seen)
    def flush():
        frame, elapsed, peak, future = pending.pop(0)
        save(db, model, name, frame, elapsed, peak, future.result())
    while upcoming is not None:
        frame, future = upcoming
        upcoming = submit(next(inputs, None))
        try:
            rgb, gt, camera = future.result()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            with torch.inference_mode():
                prediction = infer(rgb, camera)
            if isinstance(prediction, torch.Tensor):
                prediction = prediction.float().detach().cpu().numpy()
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            memory = torch.cuda.max_memory_allocated() / 1048576
            prediction = np.squeeze(prediction).astype(np.float32, copy=False)
            if prediction.ndim != 2:
                raise ValueError(f'invalid prediction shape {prediction.shape}')
            scene_path = (OUTPUT/'scenes'/name/model) if frame['id'] == scene_id else None
            pending.append((frame['id'], elapsed, memory, executor.submit(
                calculate, gt, prediction, entry, infer.input_shape, rgb if scene_path else None, scene_path)))
        except Exception as err:
            save_error(db, model, name, frame['id'], err)
            if is_cuda_oom(err):
                while pending:
                    flush()
                raise
            if done == len(seen):
                traceback.print_exc()
                raise
        if len(pending) >= 5:
            flush()
        done += 1
        if done % 50 == 0:
            print(f'{name} {done}/{len(frames)}')
    while pending:
        flush()
    saved = db.execute("SELECT COUNT(*) FROM frames WHERE model=? AND dataset=? AND json_type(scores,'$.error') IS NULL",
                       (model, name)).fetchone()[0]
    print(f'{name} saved {saved}/{len(frames)}')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('--dataset', action='append')
    parser.add_argument('--probe', type=int, default=0)
    parser.add_argument('--refresh', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    config = json.loads((ROOT / 'scripts/models.json').read_text())
    entry = config[args.model]
    assert torch.cuda.is_available(), 'Expected a real CUDA GPU'
    print('GPU', torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
    manifests = json.loads((OUTPUT / 'data-manifest.json').read_text())
    scenes = json.loads((OUTPUT / 'scene-ids.json').read_text())
    database = OUTPUT / ('probes.sqlite3' if args.probe else 'scores.sqlite3')
    settings = {key: value for key, value in os.environ.items()
                if key.startswith(('DEPTH_', 'MOGE_', 'UNIDEPTH_'))}
    def digest(filename):
        with (ROOT/filename).open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()
    settings.update(model=entry, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                    metrics_protocol=METRICS_PROTOCOL,
                    manifest_sha256=digest('results/data-manifest.json'),
                    code_revision=(ROOT/'provenance'/f'{entry["repo"]}.revision').read_text().strip(),
                    checkpoints={file:digest(file) for file in entry['checkpoint']})
    signature = json.dumps(settings, sort_keys=True)
    name = f'{args.model}@{hashlib.sha256(signature.encode()).hexdigest()[:12]}'
    print(name, signature)
    oom_database = OUTPUT / 'scores.sqlite3'
    known_oom = read_ooms(oom_database)
    if (args.model, '') in known_oom:
        print('CUDA OOM already recorded for model loading', flush=True)
        return
    stage = 'probe' if args.probe else 'benchmark'
    with sqlite3.connect(database, timeout=60) as db, ThreadPoolExecutor(max_workers=4) as executor:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('CREATE TABLE IF NOT EXISTS runs (model TEXT PRIMARY KEY, settings TEXT NOT NULL)')
        db.execute('''CREATE TABLE IF NOT EXISTS frames (
            model TEXT, dataset TEXT, frame TEXT, ms REAL, vram_mib REAL, scores TEXT,
            PRIMARY KEY (model, dataset, frame))''')
        with db:
            db.execute('INSERT OR IGNORE INTO runs VALUES (?, ?)', (name, signature))
        try:
            infer = create(entry)
        except Exception as err:
            if not is_cuda_oom(err):
                raise
            record_oom(oom_database, args.model, '', name, stage, err)
            print(f'CUDA OOM during model load [{stage}]: {err}', flush=True)
            return
        unexpected_error = False
        for dataset, frames in manifests.items():
            if args.dataset and dataset not in args.dataset:
                continue
            if oom_for(known_oom, args.model, dataset):
                print(f'{dataset}: prior CUDA OOM', flush=True)
                continue
            if args.probe:
                frames = frames[:args.probe]
            try:
                run_dataset(db, entry, name, infer, dataset, frames, executor, args.refresh,
                            None if args.probe else scenes[dataset])
            except Exception as err:
                if is_cuda_oom(err):
                    record_oom(oom_database, args.model, dataset, name, stage, err)
                    print(f'{dataset}: CUDA OOM [{stage}]: {err}', flush=True)
                else:
                    traceback.print_exc()
                    unexpected_error = True
                torch.cuda.empty_cache()
        return int(unexpected_error)

if __name__ == '__main__':
    with (OUTPUT / 'gpu-worker.lock').open('a') as lockfile:
        fcntl.flock(lockfile, fcntl.LOCK_EX)
        raise SystemExit(main())
