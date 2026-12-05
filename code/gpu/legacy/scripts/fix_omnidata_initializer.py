"""Disable unnecessary ImageNet initialization before loading full Omnidata weights."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
source = root / 'models/omnidata-inference/omnidata_tools/torch/modules/midas/dpt_depth.py'
before = 'True, # Set to true of you want to train from scratch, uses ImageNet weights'
after = 'False,  # The evaluator loads the complete official checkpoint.'
content = source.read_text()
if after not in content:
    if content.count(before) != 1:
        raise ValueError(f'Unexpected initializer in {source}')
    patched = source.with_suffix('.tmp')
    patched.write_text(content.replace(before, after))
    patched.replace(source)
print(source)
