"""Check the archived author ZIP against Wayback's original payload digest."""
import base64
import fcntl
from hashlib import file_digest
import json
from pathlib import Path
import shutil
from zipfile import ZipFile


def verify():
    root = Path(__file__).resolve().parents[1]
    head, record = json.loads((root / 'scripts/laina-make3d-wayback-cdx.json').read_text())
    capture = dict(zip(head, record))
    archive_path = root / 'checkpoints/Laina-Make3D.zip'
    with archive_path.open('rb') as stream:
        checksum = file_digest(stream, 'sha1').digest()
    if checksum != base64.b32decode(capture['digest']):
        raise ValueError('Archived payload differs from the Wayback CDX checksum')
    with archive_path.open('rb') as stream:
        sha256 = file_digest(stream, 'sha256').hexdigest()
    with ZipFile(archive_path) as archive:
        member = 'Make3D_ResNet-UpProj.mat'
        if archive.namelist() != [member]:
            raise ValueError('Unexpected Make3D archive members')
        target = root / 'checkpoints/Laina-Make3D' / member
        target.parent.mkdir(exist_ok=True)
        ready = root / 'checkpoints/Laina-Make3D.ready'
        with target.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not ready.exists():
                temporary = target.with_suffix('.partial')
                with archive.open(member) as source, temporary.open('wb') as destination:
                    shutil.copyfileobj(source, destination)
                temporary.replace(target)
                ready.touch()
            elif target.stat().st_size != archive.getinfo(member).file_size:
                raise ValueError('Extracted Make3D model size differs')
    stats = {'source': capture['original'], 'archive': capture['timestamp'],
             'bytes': archive_path.stat().st_size, 'sha1': checksum.hex(), 'sha256': sha256}
    (root / 'results/laina-make3d-provenance.json').write_text(json.dumps(stats, indent=2)+'\n')
    print('Verified', stats, flush=True)


if __name__ == '__main__':
    verify()
