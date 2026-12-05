#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
render="$PWD/results/render-check"
mkdir -p "$render"
libreoffice "-env:UserInstallation=file://$render/office" --headless --convert-to pdf --outdir "$render" results/delivery/*.docx
pdfinfo "$render"/*.pdf | grep -E 'Pages|Page size'
pdftotext -layout "$render"/*.pdf "$render/text.txt"
python3 - "$render/text.txt" <<'PY'
from pathlib import Path
import sys
pages=[x for x in Path(sys.argv[1]).read_text().split('\f') if x.strip()]
assert len(pages)==20, [p.strip().splitlines()[0] for p in pages]
datasets=('NYUv2','iBims-1','HAMMER','TUM RGB-D','KITTI','DDAD','DIODE Outdoor','ETH3D Outdoor')
for i, name in enumerate(datasets):
    table, scene = pages[1+i*2:3+i*2]
    assert name in table and name in scene
    assert '대표 장면' in scene
    assert 'ms/장' in table and 'FPS' in table
    assert 'LPCVC-Sailor-Moon' in table
for page in pages[17:]:
    assert '모델별 출처와 재현 근거' in page
print('20 pages, eight score tables, eight representative galleries, three evidence pages.')
PY
