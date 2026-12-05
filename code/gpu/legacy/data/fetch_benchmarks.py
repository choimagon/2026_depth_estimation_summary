from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile
from urllib.request import urlopen
from urllib.parse import quote
import hashlib
import json
import subprocess

root = Path(__file__).resolve().parent
repo = "Ruicheng/monocular-geometry-evaluation"
revision = "574610d77c0cc14d911a1ff46ec529ba934c8960"
entries = json.load(urlopen(f"https://huggingface.co/api/datasets/{repo}/tree/{revision}"))
files = {e["path"]:e for e in entries}

def fetch(dataset):
    entry = files[dataset + ".zip"]
    archive = root / "archives" / entry["path"]
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{quote(archive.name)}"
    if not archive.exists() or archive.stat().st_size != entry["size"]:
        subprocess.run(["curl", "-fsSL", "--retry", "4", "-C", "-", "-o", str(archive), url], check=True)
    with archive.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda:f.read(4*1024*1024), b""):
            h.update(chunk)
    if h.hexdigest() != entry["lfs"]["oid"]:
        raise ValueError(archive)
    with ZipFile(archive) as z:
        z.extractall(root / "eval")
    print(dataset, "verified and extracted", flush=True)

with ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(fetch, ["iBims-1","NYUv2","KITTI","HAMMER","DDAD","DIODE","ETH3D"]))
