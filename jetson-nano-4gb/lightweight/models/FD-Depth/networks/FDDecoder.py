import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import *

class FDDecoder(nn.Module):
    def __init__(self, channels: "list[int]", height:int = 192, width:int  = 640, init_depth:float = 0.5):
        super().__init__()

        self.height = height
        self.width = width

        # channels = [48, 80, 128] (1/4, 1/8, 1/16 해상도 채널)
        self.channels = channels
        
        self.reduction_blocks = nn.ModuleList()
        self.fusion_blocks = nn.ModuleList()

        final_ch = self.channels[0] // 2
        self.final_blocks = nn.Sequential(
            Conv1x1(final_ch, 1, bias=True),
            nn.Upsample(size=(height, width), mode='bilinear', align_corners=False)
        )

        # 루프를 돌며 각 단계의 모듈 정의
        # i=2 (1/16), i=1 (1/8), i=0 (1/4)
        for i in range(len(self.channels) - 1, -1, -1):
            curr_ch = self.channels[i]
            mid_ch = (curr_ch // 2)
            
            # 현재 입력에서 채널을 줄이는 블록
            # 첫 단계(1/16)는 이전 출력값이 없으므로 self.channels[i]가 직접 입력
            # 그 외 단계는 이전 단계의 결과물(mid_ch_prev)이 입력
            in_ch = curr_ch if i == len(self.channels) - 1 else self.channels[i+1] // 2
            self.reduction_blocks.append(Conv3x3Block(in_ch, mid_ch))
            
            # Concat 후 정제하는 블록
            if i > 0:
                # Upsample된 mid_ch와 skip feature(self.channels[i-1])를 합침
                skip_ch = self.channels[i-1]
                self.fusion_blocks.append(Conv3x3Block(mid_ch + skip_ch, mid_ch))
            else:
                # 마지막 단계(1/4->1/2)는 Skip Connection 없음
                self.fusion_blocks.append(Conv3x3Block(mid_ch, mid_ch))

        self.initial_depth = init_depth
        self.bias_value = math.log(self.initial_depth) #-5
        nn.init.constant_(self.final_blocks[-2].conv.bias, self.bias_value)

    def forward(self, features):
        # features: [f_1/4, f_1/8, f_1/16]
        # index:       0,     1,     2
        
        x = features[-1] # 시작: 1/16 (128ch)
        
        for i in range(len(self.channels)):
            # 현재 해상도 인덱스 (2, 1, 0 순서)
            curr_idx = len(self.channels) - 1 - i
            
            # 1. 채널 축소 (Reduction)
            x = self.reduction_blocks[i](x)
            
            # 2. 업샘플링 (x2)
            x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
            
            # 3. Skip Connection (1/16, 1/8 단계에서만 수행)
            if curr_idx > 0:
                skip = features[curr_idx - 1]
                x = torch.cat([x, skip], dim=1)
            
            # 4. 특징 융합 및 정제 (Fusion)
            x = self.fusion_blocks[i](x)

        x = self.final_blocks(x)

        return x
