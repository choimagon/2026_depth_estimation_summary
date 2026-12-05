"""Record counts, image dimensions and calibration directly from the final manifest."""
from collections import Counter
import json
from math import atan, degrees, isfinite
from pathlib import Path
from statistics import median

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results'
manifest = json.loads((OUT/'data-manifest.json').read_text())
results = {}
for dataset, rows in manifest.items():
    dimensions = Counter()
    fx, fy, fov = [], [], []
    bad = []
    for row in rows:
        try:
            with Image.open(ROOT / row['rgb']) as image, Image.open(ROOT / row['gt']) as gt:
                if image.size != gt.size:
                    raise ValueError('RGB and GT size mismatch')
                width, height = image.size
            if row['encoding']=='moge_log_png':
                data = json.loads((ROOT / row['meta']).read_text())['intrinsics']
                x, y = data[0][0] * width, data[1][1] * height
            else:
                data = row['calibration']
                x, y = data[0][0], data[1][1]
            if not x > 0 or not y > 0 or not all(map(isfinite, (x,y))):
                raise ValueError('invalid camera')
            fx.append(x)
            fy.append(y)
            fov.append(degrees(2*atan(width/(2*x))))
            dimensions[f'{width}×{height}'] += 1
        except Exception as err:
            bad.append({'id':row['id'], 'error':str(err)})
    def limits(values):
        return [min(values), median(values), max(values)] if values else []
    results[dataset] = dict(frames=len(rows), sizes=dict(dimensions), fx_px=limits(fx),
                            fy_px=limits(fy), estimated_horizontal_fov_deg=limits(fov), errors=bad)
    print(dataset,results[dataset],flush=True)
temporary = OUT / 'dataset-cameras.tmp'
temporary.write_text(json.dumps(results,indent=2,ensure_ascii=False))
temporary.replace(OUT/'dataset-cameras.json')
assert not any(data['errors'] for data in results.values())
