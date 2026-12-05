import torch
import torch.nn as nn
from enum import Enum

from .FDLayers import *

class DFDB(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()

        self.DWsobel = DWsobel(in_ch)
                               
        self.proj_edge = nn.Sequential(
            nn.MaxPool2d(2),
            Conv1x1(in_ch * 2, out_ch, bias=False)
        )

        self.proj_context = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(in_ch),
            Conv1x1(in_ch, out_ch, bias=False)
        )

    def forward(self, x: torch.Tensor) -> 'tuple[torch.Tensor, torch.Tensor]':

        dx, dy = self.DWsobel(x)

        edge = self.proj_edge(torch.cat([dx, dy], dim=1))
        
        context = self.proj_context(x)

        return edge, context

class PFR(nn.Module):
    def __init__(self, channel : int, ERM_kernels: "list[int]", CEM_kernels: "list[int]", expansion_ratios, reduction_ratios, DropPath_p=0.):
        super().__init__()

        self.ERMs = nn.ModuleList()
        self.CEMs = nn.ModuleList()

        for k in ERM_kernels:
            self.ERMs.append(ERM(channel, k, reduction_ratios, DropPath_p))
            #self.ERMs.append(ERM_inv(channel, k, reduction_ratios, DropPath_p))
        
        for k in CEM_kernels:
            self.CEMs.append(CEM(channel, k, expansion_ratios, DropPath_p))

        self.ERM_smooth = nn.Sequential(
            ConvDepthWise(channel, kernel_size=3, bias=False),
            nn.GELU(),
            Conv1x1(channel, channel, bias=True)
        )

    def forward(self, Edge, Context):
        X_E = Edge
        X_C = Context

        for flow in self.CEMs:
            X_C = flow(X_C)

        for flow in self.ERMs:
            X_E = flow(X_E)

        X_E = self.ERM_smooth(X_E)

        return X_E, X_C

class DPIM(nn.Module):
    def __init__(self, dim: int, context_dim: int, embed_dim: int, kernel_size = 5, droppath_p=0.):
        super().__init__()

        self.cfam = CFAM(dim=dim, context_dim=context_dim, embed_dim=embed_dim, kernel_size=kernel_size)
        self.ssmm = SSMM(dim=dim, kernel_size=kernel_size)

        self.gamma       = nn.Parameter(torch.full((dim, 1, 1), 1e-2), requires_grad=True)
        self.atten_drop  = DropPath(droppath_p) if droppath_p > 0. else nn.Identity()
        self.ssmm_drop   = DropPath(droppath_p) if droppath_p > 0. else nn.Identity()

    def _attention_ratio(self, query, attention):
        input_norm = torch.norm(query.reshape(query.shape[0], -1), p=2, dim=1).mean()
        update_term = attention
        update_norm = torch.norm(update_term.reshape(update_term.shape[0], -1), p=2, dim=1).mean()

        return {
            "ratio": update_norm / (input_norm + 1e-8),
            "gamma": self.gamma.mean().item()
        } 
        
    def forward(self, Edge: torch.Tensor, Context: torch.Tensor) -> torch.Tensor:
        shortcut = Edge

        #CFAM
        X_mod = self.cfam(q=Edge, kv = Context)
        
        gamma_X_mod = self.gamma * X_mod
        X_cfam = shortcut + self.atten_drop(gamma_X_mod)
        
        #SSMM
        X_ssmm = self.ssmm(X_cfam)
        X_out = X_cfam + self.ssmm_drop(X_ssmm)
        
        return X_out