from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]
repositories = {
    'StarNew/flexdepth': ('flexdepth', [f'{dataset}/flex_{size}/{part}.pth'
        for dataset in ('kitti', 'cs') for size in ('n', 's') for part in ('encoder', 'depth')]),
    'Fengxue93/DepthART': ('depthart', [
        'relative/depthart_relative_s_448.pth', 'relative/depthart_relative_mnv4s_448.pth',
        'metric/depthart_metric_indoor_s_448.pth', 'metric/depthart_metric_outdoor_s_448.pth']),
    'xingyang1/Distill-Any-Depth': ('distill', ['small/model.safetensors']),
    'lpiccinelli/unik3d-vits': ('unik3d', ['config.json', 'model.safetensors']),
}

def tasks():
    for repo, (directory, filenames) in repositories.items():
        meta = json.loads((ROOT/'provenance'/(repo.replace('/', '--')+'.json')).read_text())
        for item in meta['siblings']:
            if item['rfilename'] in filenames:
                yield repo, meta['sha'], directory, item

def fetch(task):
    repo, revision, directory, item = task
    filename = item['rfilename']
    output = ROOT/'checkpoints'/directory/filename
    output.parent.mkdir(parents=True, exist_ok=True)
    part = output.with_suffix(output.suffix+'.part')
    url = f'https://huggingface.co/{repo}/resolve/{revision}/{filename}?download=true'
    subprocess.run(['curl','-fLSs','--retry','3','--connect-timeout','15','--max-time','900','-o',str(part),url], check=True)
    with part.open('rb') as stream:
        sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    assert part.stat().st_size == item['size'], (url, part.stat().st_size, item['size'])
    if item.get('lfs'):
        assert sha == item['lfs']['sha256'], (url, sha, item['lfs']['sha256'])
    part.replace(output)
    print(sha, item['size'], output.relative_to(ROOT), url, flush=True)

if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=6) as pool:
        for result in pool.map(fetch, tasks()):
            pass
