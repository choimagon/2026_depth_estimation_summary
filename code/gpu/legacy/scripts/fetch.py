"""Resume official model downloads and record their size and digest."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / 'checkpoints'

def fetch(source):
    target = path / source['file']
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + '.part')
    expected = source.get('sha256')
    artifact = target
    if not target.exists():
        subprocess.run(['curl', '-fLsS', '--http1.1', '--retry', '4', '--retry-all-errors',
                        '--connect-timeout', '20', '--speed-limit', '1024', '--speed-time', '100',
                        '-C', '-', '-o', str(partial), source['url']], check=True)
        artifact = partial
    with artifact.open('rb') as stream:
        digest = file_digest(stream, 'sha256').hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f'Digest mismatch for {artifact}: {digest}')
    if artifact == partial:
        partial.replace(target)
    print(json.dumps({**source, 'observed_sha256': digest, 'bytes': target.stat().st_size}), flush=True)

def main():
    data = json.loads(Path(sys.argv[1]).read_text())
    with ThreadPoolExecutor(max_workers=int(sys.argv[2])) as executor:
        failures = 0
        for source, future in [(source, executor.submit(fetch, source)) for source in data]:
            try:
                future.result()
            except Exception as error:
                failures += 1
                print(f"{source['file']}: {error}", file=sys.stderr, flush=True)
        return bool(failures)

if __name__ == '__main__':
    sys.exit(main())
