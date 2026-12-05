from typing import List
import torch

@torch.jit.script
def bounded_attention(q:torch.Tensor,k:torch.Tensor,v:torch.Tensor):
    slices=torch.jit.annotate(List[torch.Tensor],[])
    keys=k.transpose(-2,-1)
    s=float(q.size(-1))**-0.5
    for start in range(0,q.size(-2),96):
        scores=torch.matmul(q[...,start:start+96,:],keys)*s
        slices.append(torch.matmul(torch.softmax(scores,-1),v))
    return torch.cat(slices,-2)
