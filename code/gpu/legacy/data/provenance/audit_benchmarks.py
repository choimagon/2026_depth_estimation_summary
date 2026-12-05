"""Cross-check processed benchmark IDs, files, and official outdoor scene labels."""
from collections import Counter
import json
from pathlib import Path
import re

here = Path(__file__).resolve().parent
root = here.parent / "eval"
diode = json.loads((here / "diode_meta.json").read_text())["val"]
diode_ids = {
    "/".join(("val", env, scene, scan, frame))
    for env, scenes in diode.items()
    for scene, scans in scenes.items()
    for scan, frames in scans.items()
    for frame in frames
}
eth3d = {
    scene.replace(" ", "_"): label
    for scene, label in re.findall(
        r'<b>([^<]+)</b>\s*-\s*\d+ images <span[^>]*>(indoors|outdoors)</span>',
        (here / "eth3d_datasets.html").read_text(),
    )
}

summary = {}
for name in ("NYUv2", "iBims-1", "HAMMER", "KITTI", "DDAD", "DIODE", "ETH3D"):
    base = root / name
    frames = (base / ".index.txt").read_text().splitlines()
    if not frames or len(set(frames)) != len(frames):
        raise ValueError(f"Empty index or duplicate identifiers in {name}")
    for frame in frames:
        for asset in ("image.jpg", "depth.png", "meta.json"):
            if (base / frame / asset).stat().st_size == 0:
                raise ValueError((name, frame, asset))
    selected = frames
    if name == "DIODE":
        official_scans = {str(Path(f).parent) for f in diode_ids}
        unknown = {str(Path(f).parent) for f in frames} - official_scans
        if unknown:
            raise ValueError(f"Unverified DIODE scans: {sorted(unknown)[:3]}")
        selected = [f for f in frames if f.split("/")[1] == "outdoor"]
    elif name == "ETH3D":
        selected = [f for f in frames if eth3d[f.split("/")[0]] == "outdoors"]
    if name in ("ETH3D", "DIODE"):
        if not 0 < len(selected) < len(frames):
            raise ValueError(f"Unexpected environment counts: {name}")
        (here / f"{name}-outdoor.txt").write_text("\n".join(selected) + "\n")
    summary[name] = {"packaged": len(frames), "selected": len(selected)}
    if name == "DIODE":
        summary[name]["exact_frame_matches_in_devkit"] = len(set(frames) & diode_ids)
        summary[name]["scan_domain_matches"] = len(frames)
    if name == "ETH3D":
        summary[name]["selected_scenes"] = dict(Counter(f.split("/")[0] for f in selected))
    print(name, summary[name], flush=True)
(here / "verified_counts.json").write_text(json.dumps(summary, indent=2) + "\n")
