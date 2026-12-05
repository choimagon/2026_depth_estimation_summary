"""Make timm 0.6.12 model imports compatible with Python 3.11 dataclass defaults."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
path = root / 'vendor/timm0612/timm/models/maxxvit.py'
source = path.read_text()
updated = source.replace('from dataclasses import dataclass, replace',
                         'from dataclasses import dataclass, field, replace')
updated = updated.replace('    conv_cfg: MaxxVitConvCfg = MaxxVitConvCfg()',
                          '    conv_cfg: MaxxVitConvCfg = field(default_factory=MaxxVitConvCfg)', 1)
updated = updated.replace('    transformer_cfg: MaxxVitTransformerCfg = MaxxVitTransformerCfg()',
                          '    transformer_cfg: MaxxVitTransformerCfg = field(default_factory=MaxxVitTransformerCfg)', 1)
assert 'field(default_factory=MaxxVitConvCfg)' in updated
assert 'field(default_factory=MaxxVitTransformerCfg)' in updated
if updated != source:
    path.write_text(updated)
