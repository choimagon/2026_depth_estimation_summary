"""Validate checkpoint load and preprocessing separately from CUDA scoring."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
import adapters
from bench import load_frame

root = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)
adapters.DEVICE = torch.device('cpu')
registry = json.loads((root/'scripts/models.json').read_text())
sample = json.loads((root/'results/data-manifest.json').read_text())['NYUv2'][0]
rgb, gt, camera = load_frame(sample)
name = sys.argv[1]
infer = adapters.create(registry[name])
with torch.inference_mode():
    depth = infer(rgb,camera)
    if isinstance(depth,torch.Tensor):
        depth=depth.float().cpu().numpy()
    a=np.asarray(depth)
    finite=a[np.isfinite(a)]
    print(name, 'CPU diagnostics', a.shape, len(finite), np.quantile(finite,[0,.5,1]))
