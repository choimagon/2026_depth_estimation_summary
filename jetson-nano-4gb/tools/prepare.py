from pathlib import Path
import re
root=Path('models')
for p in (root/'FD-Depth/networks').glob('*.py'):
 s=p.read_text()
 s=re.sub(r':\s*(list\[int\])',': "list[int]"',s)
 s=re.sub(r'->\s*(tuple\[[^\n]+\])\s*:',lambda m:'-> '+repr(m.group(1))+':',s)
 s=s.replace('from timm.layers import DropPath','from depth_anything_v2.dinov2_layers.drop_path import DropPath')
 p.write_text(s)
p=root/'ZipDepth/zipdepth/inference/predictor.py'
s=p.read_text().replace('from tqdm import tqdm','').replace('from zipdepth.utils.colormap import depth_to_colormap','').replace('weights_only=True','').replace("            torch.set_float32_matmul_precision('high')","            pass")
p.write_text(s)
p=root/'DistillAnyDepth/distillanydepth/depth_anything_v2/dpt.py'
s=p.read_text().replace('nn.Module, PyTorchModelHubMixin','nn.Module')
s='\n'.join(x for x in s.splitlines() if not x.startswith(('from diffusers','from huggingface_hub')))
p.write_text(s)
p=p.parent/'dinov2.py';s=p.read_text()
assert 'interpolate_antialias=True' not in s
s=s.replace('        patch_pos_embed = nn.functional.interpolate(', '        assert not self.interpolate_antialias\n        patch_pos_embed = nn.functional.interpolate(')
p.write_text('\n'.join(l for l in s.split('\n') if 'antialias=self.interpolate_antialias' not in l))
