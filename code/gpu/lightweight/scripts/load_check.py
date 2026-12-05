"""Check strict checkpoint loading off-GPU without competing for the CUDA lock."""
import json, sys
import torch
import adapters

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
adapters.DEVICE=torch.device('cpu')
name=sys.argv[1]
spec=json.loads((adapters.ROOT/'scripts/models.json').read_text())[name]
adapters.create(spec)
print('CPU checkpoint load verified',name)
