"""Build the frame manifest from publisher lists and scene metadata."""
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/eval'
OUT = ROOT / 'results'
SOURCES = {
    'NYUv2': ('indoor', 654), 'iBims-1': ('indoor', 100),
    'HAMMER': ('indoor', 775), 'KITTI': ('outdoor', 652),
    'DDAD': ('outdoor', 1000), 'DIODE': ('outdoor', 771),
    'ETH3D': ('outdoor', 454),
}

def listed_rows(dataset, domain, expected):
    base = DATA / dataset
    index = base / '.index.txt'
    lines = [s.strip() for s in index.read_text().splitlines() if s.strip()]
    if len(set(lines)) != len(lines):
        raise ValueError(f'Duplicate IDs in {index}')
    classifications = Counter()
    provenance = ROOT / 'data/provenance'
    subset = provenance / f'{dataset}-outdoor.txt'
    if dataset in {'DIODE', 'ETH3D'} and not subset.exists():
        return [], dict(domain=domain, listed=len(lines), card_count=expected,
                        ready=False, waiting='outdoor labels')
    selected = set(subset.read_text().splitlines()) if dataset in {'DIODE', 'ETH3D'} else set(lines)
    if not selected <= set(lines):
        raise ValueError(f'Outdoor metadata includes identifiers absent from {index}')
    rows = []
    excluded = []
    missing = []
    for frame in lines:
        if dataset in {'DIODE', 'ETH3D'}:
            label = 'outdoor' if frame in selected else 'indoor'
            classifications[label] += 1
            if label == 'indoor':
                excluded.append({'id': frame, 'class': label})
                continue
        path = base / frame
        paths = {kind: str((path / name).relative_to(ROOT))
                 for kind, name in [('rgb', 'image.jpg'), ('gt', 'depth.png'), ('meta', 'meta.json')]}
        absent = [p for p in paths.values() if not (ROOT / p).is_file()]
        if absent:
            missing.append({'id': frame, 'files': absent})
        else:
            rows.append({'id': frame, 'encoding': 'moge_log_png', **paths})
    info = dict(domain=domain, listed=len(lines), card_count=expected,
                classified=dict(classifications), excluded=excluded, missing=missing,
                index_sha256=sha256(index.read_bytes()).hexdigest(),
                outdoor_index_sha256=sha256(subset.read_bytes()).hexdigest() if subset.exists() else None,
                ready=len(lines) == expected and not missing)
    return rows, info

def tum_rows():
    base = DATA / 'rgbd_dataset_freiburg3_walking_xyz'
    def index(filename):
        return [(Decimal(a), b) for line in (base / filename).read_text().splitlines()
                if line.strip() and not line.startswith('#') for a, b in [line.split()[:2]]]
    rgb, depth = index('rgb.txt'), index('depth.txt')
    tolerance = Decimal('0.020')
    choices = sorted((abs(r - d), i, j) for i, (r, _) in enumerate(rgb)
                     for j, (d, _) in enumerate(depth) if abs(r - d) < tolerance)
    used_rgb, used_depth = set(), set()
    rows, missing = [], []
    for offset, i, j in choices:
        if i in used_rgb or j in used_depth:
            continue
        used_rgb.add(i)
        used_depth.add(j)
        stamp, rgb_path = rgb[i]
        _, depth_path = depth[j]
        paths = {'rgb': str((base / rgb_path).relative_to(ROOT)),
                 'gt': str((base / depth_path).relative_to(ROOT))}
        absent = [p for p in paths.values() if not (ROOT / p).is_file()]
        if absent:
            missing.append({'id': str(stamp), 'files': absent})
        else:
            rows.append(dict(id=str(stamp), encoding='tum_png_5000', offset_s=float(offset),
                             calibration=[[535.4, 0, 320.1], [0, 539.2, 247.6], [0, 0, 1]], **paths))
    rows.sort(key=lambda row: row['id'])
    return rows, dict(domain='indoor', listed=len(rgb), depth_listed=len(depth), ready=True,
                      classified={}, excluded=[], missing=missing,
                      rgb_unpaired=[rgb[i][1] for i in range(len(rgb)) if i not in used_rgb],
                      gt_unpaired=[depth[j][1] for j in range(len(depth)) if j not in used_depth],
                      largest_offset_s=max(row['offset_s'] for row in rows))

def main():
    manifests, audit = {}, {}
    for name, (domain, expected) in SOURCES.items():
        index = DATA / name / '.index.txt'
        if index.exists():
            rows, description = listed_rows(name, domain, expected)
            audit[name] = {**description, 'eligible': len(rows)}
            if description['ready']:
                manifests[name] = rows
    if (DATA / 'rgbd_dataset_freiburg3_walking_xyz/depth.txt').exists():
        rows, description = tum_rows()
        manifests['TUM-fr3-walking_xyz'] = rows
        audit['TUM-fr3-walking_xyz'] = {**description, 'eligible': len(rows)}
    for name, obj in [('data-manifest', manifests), ('data-audit', audit)]:
        target = OUT / f'{name}.json'
        temporary = target.with_suffix('.tmp')
        temporary.write_text(json.dumps(obj, indent=2))
        temporary.replace(target)
    print({name: len(rows) for name, rows in manifests.items()})

if __name__ == '__main__':
    main()
