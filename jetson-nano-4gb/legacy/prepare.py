from pathlib import Path
import ast
base=Path('models')
for file in (base/'DAV2-inference').rglob('dpt.py'):
    s=file.read_text()
    compose="""class Compose:
    def __init__(self, transforms):
        self.transforms = transforms
    def __call__(self, data):
        for transform in self.transforms:
            data = transform(data)
        return data"""
    file.write_text(s.replace('from torchvision.transforms import Compose',compose))
for file in [*(base/'DAV2-inference').rglob('dinov2.py'),base/'Metric3D/mono/model/backbones/ViT_DINO_reg.py']:
    if not file.is_file(): continue
    s=file.read_text()
    assert 'interpolate_antialias=True' not in s
    s=s.replace('        patch_pos_embed = nn.functional.interpolate(', '        assert not self.interpolate_antialias\n        patch_pos_embed = nn.functional.interpolate(')
    file.write_text('\n'.join(l for l in s.split('\n') if 'antialias=self.interpolate_antialias' not in l))
if (base/'Metric3D').exists():
    root=base/'Metric3D/mono'
    path=root/'utils/comm.py'
    s=path.read_text()
    start=s.index('def get_func(')
    end=s.index('class Timer',start)
    path.write_text('import importlib\n'+s[start:end])
    (root/'model/backbones/__init__.py').write_text('from .ViT_DINO_reg import vit_small_reg\n')
    (root/'model/decode_heads/__init__.py').write_text('from .RAFTDepthNormalDPTDecoder5 import RAFTDepthNormalDPT5\n')
