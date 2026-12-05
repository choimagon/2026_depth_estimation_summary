import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'wheels'
OUT.mkdir(exist_ok=True)

def request(url):
    return json.loads(subprocess.check_output(['curl','-fLsS','--max-time','30',url]))

def download(spec):
    name, version, filename = spec.split('=',2)
    url = f'https://pypi.org/pypi/{name}/{version}/json'
    targets = request(url)['urls']
    selected = next(item for item in targets if item['filename'] == filename)
    target = OUT / filename
    if target.exists():
        with target.open('rb') as f:
            if file_digest(f,'sha256').hexdigest() == selected['digests']['sha256']:
                return str(target)
    size = selected['size']
    n_parts = 1 if size < 3000000 else min(8, (size + 2000000 - 1) // 2000000)
    width = (size + n_parts - 1) // n_parts
    with TemporaryDirectory(dir=OUT) as name:
        parts = [Path(name) / str(i) for i in range(n_parts)]
        def fetch(index):
            start, stop = index * width, min(size, (index+1) * width)
            path = parts[index]
            subprocess.run(['curl', '-4', '-fLsS', '--retry','4','--max-time','180',
                            '-r',f'{start}-{stop-1}',selected['url'],'-o',str(path)],check=True)
            if path.stat().st_size != stop - start:
                raise ValueError(f'Invalid range for {target}')
        with ThreadPoolExecutor(n_parts) as executor:
            list(executor.map(fetch,range(n_parts)))
        temporary = Path(name)/'whole'
        with temporary.open('wb') as out:
            for part in parts:
                out.write(part.read_bytes())
        with temporary.open('rb') as f:
            assert file_digest(f,'sha256').hexdigest() == selected['digests']['sha256']
        temporary.replace(target)
    print(filename,flush=True)
    return str(target)

def main():
    packages=Path(sys.argv[1]).read_text().splitlines()
    files=[]
    with ThreadPoolExecutor(4) as executor:
        for task in [executor.submit(download, pkg) for pkg in packages]:
            try:
                files.append(task.result())
            except Exception as exc:
                print(exc, file=sys.stderr, flush=True)
    subprocess.run([str(ROOT/'gpu-env/bin/python'),'-m','pip','install','--no-deps',*files],check=True)

if __name__ == '__main__':
    main()
