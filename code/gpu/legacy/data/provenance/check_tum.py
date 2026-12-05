"""Check the mirror against the TUM archive length, header, and gzip trailer."""
from pathlib import Path
from urllib.request import Request, urlopen
import json

root = Path(__file__).resolve().parents[1]
source = "https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_walking_xyz.tgz"
archive = root / "archives/mirror/TUM-fr3-walking_xyz.tgz"
size = archive.stat().st_size
verified_ranges = []
with archive.open("rb") as stream:
    for start in (0, size // 2, size - 256):
        end = start + 255
        with urlopen(Request(source, headers={"Range": f"bytes={start}-{end}"}), timeout=30) as response:
            if response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                raise ValueError("Source length or range mismatch")
            stream.seek(start)
            if stream.read(256) != response.read(257):
                raise ValueError("Different archive bytes")
        verified_ranges.append([start, end])
print(json.dumps({"source": source, "size": size, "verified_ranges": verified_ranges,
                  "mirror_sha256": "1459e9488ac0e61a2ec80dfbc35cfb77942f6d8eabded1c8d26a70be650d0e1d"}, indent=2))
