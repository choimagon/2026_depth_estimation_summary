import torch
import torch.nn as nn
from enum import Enum

from .FDModules import *
from .FDLayers import *

class ModelSize(str, Enum):
    BASE = 'base'
    SMALL = 'small'

class FDEncoder(nn.Module):
    def __init__(self, in_channel:int, model_size:ModelSize , height:int=192, width:int=640):
        super(FDEncoder, self).__init__()

        self.in_channel     = in_channel
        self.DFDBs          = nn.ModuleList()
        self.PFRs           = nn.ModuleList()
        self.DPIMs          = nn.ModuleList()

        self.channels       = None
        self.ERM_kernels    = None
        self.CEM_kernels    = None

        self.expansion_ratios = None
        self.DPIM_kernels     = None
        self.drop_path        = 0.1

        if model_size == ModelSize.BASE:
            self.channels: "list[int]" = [48, 80, 160]
            self.DPIM_kernels = [7, 5, 3]
            self.expansion_ratios = [4, 4, 4]
            self.reduction_ratios = [2, 2, 2]

            self.DPIM_token_strides = [4, 4, 2]
            self.DPIM_num_heads = [3, 5, 8]

            if height == 192 and width == 640:
                self.CEM_kernels = [[5, 7, 5], [5, 7, 7, 3],[3, 5, 5, 5, 5, 3]]

                self.ERM_kernels = [[7, 5, 3],[7, 5, 5, 3],[5, 5, 3, 5, 5, 3]]

            elif height == 320 and width == 1024:
                self.CEM_kernels = [[5, 7, 5], [5, 7, 7, 3],[3, 5, 5, 5, 5, 3]]

                self.ERM_kernels = [[7, 5, 3],[7, 5, 5, 3],[5, 5, 3, 5, 5, 3]]


        self.ch_len = len(self.channels)

        stem_ch = self.channels[0]
        self.stem = nn.Sequential(
            ConvBnGELU(self.in_channel , stem_ch, kernel_size=3, stride=2, bias=False),
            ConvBnGELU(stem_ch , stem_ch, kernel_size=3, stride=1, bias=False),
            ConvBnGELU(stem_ch , stem_ch, kernel_size=3, stride=1, bias=False)
            )
        
        input_ch = stem_ch
        for i, ch in enumerate(self.channels):

            self.DFDBs.append(DFDB(in_ch = input_ch, out_ch = ch))
        
            self.PFRs.append(PFR(ch, self.ERM_kernels[i], self.CEM_kernels[i], expansion_ratios=self.expansion_ratios[i],
                                 reduction_ratios=self.reduction_ratios[i], DropPath_p=self.drop_path))

            self.DPIMs.append(DPIM(ch, ch, ch, kernel_size=self.DPIM_kernels[i], droppath_p=self.drop_path))

            input_ch = ch

        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Conv1d)):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)):
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0)

        elif isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x:torch.Tensor)-> 'tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]':
        out_features = []
        
        # 1/2
        feature = self.stem(x)
        
        for i in range(self.ch_len):
            
            # waveletes down sample
            Edge, Context  = self.DFDBs[i](feature)
        
            X_E, X_C = self.PFRs[i](Edge=Edge, Context=Context)
            
            X_out = self.DPIMs[i](Edge=X_E, Context=X_C)
        
            out_features.append(X_out)

            feature = X_out
       
        return out_features