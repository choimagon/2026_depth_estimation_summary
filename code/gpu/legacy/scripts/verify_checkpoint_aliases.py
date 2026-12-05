"""Tie reused depth checkpoints to the author's size and SHA-256 filename tags."""
from hashlib import file_digest
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
aliases = {
    'dpt_large_384.pt': ('dpt-1_0-release.json', 'dpt_large-midas-2f21e586.pt', '2f21e586'),
    'dpt_hybrid_384.pt': ('dpt-1_0-release.json', 'dpt_hybrid-midas-501f0c75.pt', '501f0c75'),
    'midas_v21_384.pt': ('midas-v2_1-release.json', 'midas_v21-f6b98070.pt', 'f6b98070'),
    'midas_v21_small_256.pt': ('midas-v2_1-release.json', 'midas_v21_small-70d6b9c8.pt', '70d6b9c8'),
}
audit = {}
for filename, (release, release_name, prefix) in aliases.items():
    metadata = json.loads((root/'scripts'/release).read_text())
    asset = next(item for item in metadata['assets'] if item['name'] == release_name)
    checkpoint = root/'checkpoints'/filename
    with checkpoint.open('rb') as stream:
        digest = file_digest(stream, 'sha256').hexdigest()
    if checkpoint.stat().st_size != asset['size'] or not digest.startswith(prefix):
        raise ValueError(f'Published size or SHA-256 prefix differs for {filename}')
    audit[filename] = dict(sha256=digest, bytes=asset['size'], alias_url=asset['browser_download_url'],
                           verified_publisher_prefix=prefix)
file = root/'results/checkpoint-aliases.json'
temporary = file.with_suffix('.tmp')
temporary.write_text(json.dumps(audit,indent=2)+'\n')
temporary.replace(file)
print(f'Validated {len(audit)} canonical checkpoint archives', flush=True)
