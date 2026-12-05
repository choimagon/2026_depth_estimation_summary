import json
from pathlib import Path
import time
root = Path(__file__).resolve().parents[1] / 'checkpoints'
pending = [root/item['file'] for item in json.loads((Path(__file__).parent/'priority-sources.json').read_text())]
while pending:
    for source in pending[:]:
        target = root / source.relative_to(root / 'priority')
        if target.exists():
            pending.remove(source)
            continue
        if source.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                target.hardlink_to(source)
            except FileExistsError:
                pass
            pending.remove(source)
    if pending:
        time.sleep(20)
