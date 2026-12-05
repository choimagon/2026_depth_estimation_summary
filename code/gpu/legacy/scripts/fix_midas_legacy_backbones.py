"""Construct legacy architectures locally before loading MiDaS release weights."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
source = root / 'models/MiDaS/midas/blocks.py'
content = source.read_text()
changes = (
    ('        "rwightman/gen-efficientnet-pytorch",\n        "tf_efficientnet_lite3",\n        pretrained=use_pretrained,',
     '        str(Path(__file__).resolve().parents[2] / "gen-efficientnet"),\n'
     '        "tf_efficientnet_lite3",\n        source="local",\n        pretrained=False,'),
    ('    resnet = torch.hub.load("facebookresearch/WSL-Images", "resnext101_32x8d_wsl")',
     '    resnet = resnext101_32x8d(weights=None)'),
)
if changes[0][1] not in content:
    for original, replacement in changes:
        if content.count(original) != 1:
            raise ValueError(f'Unexpected backbone initializer in {source}')
        content = content.replace(original, replacement)
    content = 'from pathlib import Path\nfrom torchvision.models import resnext101_32x8d\n\n' + content
    temporary = source.with_suffix('.tmp')
    temporary.write_text(content)
    temporary.replace(source)
print(source)
