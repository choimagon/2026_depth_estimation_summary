"""Resume verified public Google Drive model artifacts with range requests."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib import import_module
import os
from pathlib import Path
import re
import time

import requests
import google_crc32c

ROOT = Path(__file__).resolve().parents[1]
BLOCK = 4 * 1024 * 1024

def artifact(fileid):
    confirm = import_module('gdown.download').get_url_from_gdrive_confirmation
    session = requests.Session()
    url = f'https://drive.google.com/uc?id={fileid}'
    for _ in range(5):
        with session.get(url, stream=True, timeout=(15, 35)) as response:
            response.raise_for_status()
            if 'Content-Disposition' in response.headers:
                size = int(response.headers['Content-Length'])
                checksums = dict(re.findall(r'(md5|crc32c)=([^,\s]+)', response.headers['X-Goog-Hash']))
                algorithm = 'md5' if 'md5' in checksums else 'crc32c'
                if algorithm not in checksums:
                    raise ValueError('The Drive file did not provide a supported digest')
                return (response.url, session.cookies.copy(), size, algorithm,
                        base64.b64decode(checksums[algorithm]).hex())
            url = confirm(response.text)
    raise RuntimeError('Google Drive confirmation did not return the public file')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('fileid')
    parser.add_argument('filename')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    url, cookies, length, algorithm, checksum = artifact(args.fileid)
    destination = ROOT / 'checkpoints' / args.filename
    parts = destination.with_name(destination.name + '.verified-ranges')
    parts.mkdir(parents=True, exist_ok=True)
    print('Official Drive file', args.filename, length, algorithm, checksum, flush=True)
    prefixes = [p for p in destination.parent.glob(destination.name + '.part*.part') if p.is_file()]
    prefix = max(prefixes, key=lambda item: item.stat().st_size, default=None)
    usable = prefix.stat().st_size if prefix else 0
    def block(start):
        stop = min(length, start + BLOCK)
        path = parts / f'{start:012d}'
        piece = path.with_suffix('.partial')
        if path.exists() and path.stat().st_size == stop - start:
            return path
        if prefix and stop <= usable:
            try:
                with prefix.open('rb') as stream:
                    stream.seek(start)
                    current = stream.read(stop-start)
                if len(current) == stop-start:
                    piece.write_bytes(current)
                    piece.replace(path)
                    return path
            except FileNotFoundError:
                pass
        for attempt in range(8):
            received = piece.stat().st_size if piece.exists() else 0
            if received == stop-start:
                piece.replace(path)
                return path
            expected_range = f'bytes {start+received}-{stop-1}/{length}'
            downloaded = 0
            try:
                with requests.get(url, cookies=cookies, stream=True, timeout=(15, 40),
                                  headers={'Range':f'bytes={start+received}-{stop-1}'}) as response:
                    if response.status_code != 206 or response.headers.get('Content-Range') != expected_range:
                        raise ValueError(f'Unexpected Drive range response ({response.status_code})')
                    with piece.open('ab') as stream:
                        for data in response.iter_content(chunk_size=131072):
                            stream.write(data)
                            downloaded += len(data)
                if received + downloaded == stop-start:
                    piece.replace(path)
                    return path
            except requests.RequestException:
                pass
            time.sleep(min(attempt + 1, 10))
        raise RuntimeError(f'Incomplete range {start}:{stop}')
    with ThreadPoolExecutor(args.workers) as pool:
        completed = list(pool.map(block, range(0, length, BLOCK)))
    intermediate = destination.with_name(destination.name + '.checking')
    digest = hashlib.md5(usedforsecurity=False) if algorithm == 'md5' else google_crc32c.Checksum()
    sha256 = hashlib.sha256()
    with intermediate.open('wb') as stream:
        for path in completed:
            current = path.read_bytes()
            digest.update(current)
            sha256.update(current)
            stream.write(current)
    if intermediate.stat().st_size != length or digest.digest().hex() != checksum:
        raise ValueError('The downloaded file does not match the official Drive checksum')
    if destination.exists():
        with destination.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != sha256.hexdigest():
                raise ValueError('A different file already exists at the checkpoint path')
        intermediate.unlink()
    else:
        os.replace(intermediate, destination)
    for path in completed:
        path.unlink()
    parts.rmdir()
    print('Verified checkpoint', args.filename, length, algorithm, checksum, sha256.hexdigest(), flush=True)

if __name__ == '__main__':
    main()
