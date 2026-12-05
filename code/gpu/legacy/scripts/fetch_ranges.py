"""Download a known artifact in checked byte ranges with persistent resume."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from zipfile import ZipFile, is_zipfile

ROOT = Path(__file__).resolve().parents[1]

def download(item, max_workers):
    target = ROOT / item['path']
    if target.exists():
        with target.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if target.stat().st_size == item['size'] and digest == item.get('sha256', digest):
            print(f'Already verified {target} {digest}', flush=True)
            return
        raise ValueError(f'Different file already exists at {target}')
    size = item['size']
    workdir = target.parent / (target.name + '.ranges')
    workdir.mkdir(parents=True, exist_ok=True)
    span = min(8 << 20, max(1 << 20, (size + max_workers - 1) // max_workers))
    parts = []
    prefix = target.with_suffix(target.suffix + '.part')
    prefix_size = prefix.stat().st_size if prefix.exists() and item.get('reuse_prefix') else 0
    def fetch(path, start, stop):
        if path.exists() and path.stat().st_size == stop - start:
            return
        temporary = path.with_suffix('.part')
        if prefix_size >= stop and not temporary.exists():
            with prefix.open('rb') as stream:
                stream.seek(start)
                content = stream.read(stop-start)
            if len(content) == stop-start:
                temporary.write_bytes(content)
                temporary.replace(path)
                return
        headers = path.with_suffix('.headers')
        for attempt in range(6):
            received = temporary.stat().st_size if temporary.exists() else 0
            if received > stop - start:
                temporary.unlink()
                received = 0
            if received == stop - start:
                temporary.replace(path)
                return
            requested = f'{start+received}-{stop-1}'
            with temporary.open('ab') as stream:
                result = subprocess.run(['curl','-4','--http1.1','-fLsS','--max-time','75',
                                         '-D', str(headers), '-r', requested, item['url']],
                                        stdout=stream)
            expected = f'content-range: bytes {requested}/{size}'.lower()
            response = headers.read_text(errors='replace').lower().splitlines() if headers.exists() else []
            if expected not in response:
                if temporary.exists() and temporary.stat().st_size > received:
                    with temporary.open('r+b') as stream:
                        stream.truncate(received)
            elif temporary.stat().st_size == stop-start:
                temporary.replace(path)
                headers.unlink(missing_ok=True)
                return
            time.sleep(attempt + 1)
        raise RuntimeError(f'Incomplete range {start}:{stop} for {target.name}')
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for index, start in enumerate(range(0,size,span)):
            path = workdir / f'{index:06d}.chunk'
            parts.append(path)
            futures.append(executor.submit(fetch,path,start,min(start+span,size)))
        for future in futures:
            future.result()
    artifact = target.with_suffix(target.suffix + '.assembled')
    digest = hashlib.sha256()
    with artifact.open('wb') as stream:
        for path in parts:
            data = path.read_bytes()
            digest.update(data)
            stream.write(data)
    if artifact.stat().st_size != size or digest.hexdigest() != item.get('sha256', digest.hexdigest()):
        raise ValueError(f'Artifact integrity failure {target}')
    if item.get('check_zip') and is_zipfile(artifact):
        with ZipFile(artifact) as archive:
            defect = archive.testzip()
        if defect is not None:
            raise ValueError(f'Archive CRC check failed for {target}: {defect}')
    artifact.replace(target)
    for path in parts:
        path.unlink()
    for path in workdir.glob('*.headers'):
        path.unlink()
    workdir.rmdir()
    print(f'{target} {size} {digest.hexdigest()}', flush=True)

def main():
    metadata = json.loads(Path(sys.argv[1]).read_text())
    for item in metadata:
        download(item, int(sys.argv[2]))

if __name__ == '__main__':
    main()
