#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for name in depthpro2-s-bgcc6f8bg3.pt depthpro2-fov-ew55zg4kq7.pt; do
    (test -s "checkpoints/$name" || {
        url="https://ml-site.cdn-apple.com/models/depth-pro-2/$name"
        curl -fLsS --retry 3 --connect-timeout 12 --max-time 240 "$url" -o "checkpoints/$name.part"
        mv "checkpoints/$name.part" "checkpoints/$name"
        printf '%s\n' "$url" > "provenance/$name.url"
    }) &
done
gpu-env/bin/python - <<'PY'
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
models=['StarNew/flexdepth','Fengxue93/DepthART','xingyang1/Distill-Any-Depth','lpiccinelli/unik3d-vits']
def probe(m):
 try:
  with urlopen('https://huggingface.co/api/models/'+m+'?blobs=true',timeout=25) as r:j=json.load(r)
  p=Path('provenance')/(m.replace('/','--')+'.json');p.write_text(json.dumps(j))
  return m,j.get('sha'),[(z['rfilename'],z.get('size'),z.get('lfs',{}).get('sha256')) for z in j['siblings'] if z['rfilename'].endswith(('.pth','.pt','.json','.safetensors','.ckpt','.bin'))]
 except Exception as e: return m, str(e)
with ThreadPoolExecutor() as p:
 for a in p.map(probe,models):print(a,flush=True)
PY
wait
sha256sum checkpoints/*.pt
