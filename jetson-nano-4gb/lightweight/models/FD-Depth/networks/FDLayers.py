import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import *
from depth_anything_v2.dinov2_layers.drop_path import DropPath

class ECA(nn.Module):
    """
    ECA: Efficient Channel Attention (1D conv 기반)
    x: (B, C, H, W) -> out: (B, C, H, W)
    """
    def __init__(self, channels: int, k_size = None, gamma: float = 2.0, b: float = 1.0):
        super().__init__()
        self.channels = channels

        # 논문에서 제안한 adaptive kernel size (홀수)
        if k_size is None:
            t = int(abs((math.log2(channels) / gamma) + b))
            k_size = t if (t % 2 == 1) else (t + 1)
            k_size = max(k_size, 3)
        
        self.k_size = k_size
        pad_size = (k_size - 1) // 2
        
        self.conv = nn.Conv1d(in_channels=1, out_channels=1, kernel_size=self.k_size, padding=pad_size,padding_mode='reflect', bias=False)
        

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # GAP: (B, C, 1, 1)
        y = F.adaptive_avg_pool2d(x, 1)

        # (B, C, 1, 1) -> (B, 1, C)
        y = y.squeeze(-1).transpose(-1, -2)  # (B, 1, C)

        # 채널 축 1D conv
        y = self.conv(y)  # (B, 1, C)

        # (B, 1, C) -> (B, C, 1, 1)
        w = torch.sigmoid(y.transpose(-1, -2).unsqueeze(-1))

        return x * w
    
class ChannelMixer(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()

        self.sequen = nn.Sequential(
            ECA(in_ch),

            Conv1x1(in_ch, in_ch, bias=False),
            nn.GELU(),
            
            Conv1x1(in_ch, out_ch, bias=True)
        )

    def forward(self, x):
        return self.sequen(x)
    

class ConvNeXt(nn.Module):
    def __init__(self, channel, kernel_size=3, stride=1, expansion_ratio = 4, drop_path=0.):
        super(ConvNeXt, self).__init__()

        self.hidden_dim = channel * expansion_ratio

        pad_size = (kernel_size - 1) // 2

        self.sequen = nn.Sequential(
            nn.Conv2d(channel, channel, kernel_size=kernel_size, stride=stride,
                      padding=pad_size, groups=channel, bias=False),

            nn.BatchNorm2d(channel),
            
            Conv1x1(channel, self.hidden_dim, bias=True),
            nn.GELU(),

            Conv1x1(self.hidden_dim, channel, bias=True),

            DropPath(drop_path) if drop_path > 0. else nn.Identity()
        )

    def forward(self, x): 
        feat = self.sequen(x)
        return x + feat
    
#CFAM
class CFAM(nn.Module):
    def __init__(self, dim: int, context_dim: int, embed_dim: int, kernel_size: int = 7):
        super().__init__()

        # Q, K, V projections
        self.q_proj = Conv1x1(dim, embed_dim, bias=False)
        self.k_proj = Conv1x1(context_dim, embed_dim, bias=False)
        self.v_proj = Conv1x1(context_dim, embed_dim, bias=False)

        self.embed_dim  = embed_dim
        spatial_dim     = embed_dim
        self.method     = None
        
        spatial_dim = embed_dim
        self.method = self._cosine_similarity
        
        pad_size = (kernel_size - 1) // 2

        self.spatial_mixer = nn.Sequential(
            Conv1x1(spatial_dim, embed_dim, bias=False),
            nn.GELU(),
            
            nn.Conv2d(embed_dim, embed_dim, kernel_size=kernel_size, padding=pad_size,
                      padding_mode='reflect', groups=embed_dim, bias=False),
            nn.GELU(),

            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1,
                      padding_mode='reflect', groups=embed_dim, bias=False),
            nn.GELU(),
            
            Conv1x1(embed_dim, embed_dim, bias=True),
            nn.Sigmoid()
        )

        # Channel Mixer
        self.channel_mixer = ChannelMixer(embed_dim, dim)
    
    def _cosine_similarity(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        q_norm = F.normalize(q, p=2, dim=1)
        k_norm = F.normalize(k, p=2, dim=1)

        similarity = (q_norm * k_norm)

        return similarity

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> 'tuple[torch.Tensor, torch.Tensor]':

        q_feat = self.q_proj(q)
        k_feat = self.k_proj(kv)
        v_feat = self.v_proj(kv)

        similarity = self.method(q_feat, k_feat)

        gate = self.spatial_mixer(similarity)

        attended_v = v_feat * gate

        out = self.channel_mixer(attended_v)
        
        return out

#SSMM
class SSMM(nn.Module):
    def __init__(self, dim, kernel_size=3):
        super().__init__()
    
        self.hidden_dim = int(dim * 2)
        pad = (kernel_size - 1) // 2

        self.spatial_gate = nn.Sequential(
            LayerNorm(dim),
            
            Conv1x1(dim, self.hidden_dim, bias=False),
            nn.GELU(),

            nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size=kernel_size, 
                      padding=pad, groups=self.hidden_dim, bias=False),
            nn.GELU(),

            Conv1x1(self.hidden_dim, self.hidden_dim, bias=True)
        )

        self.channel_mixer = ChannelMixer(dim, dim)

    def forward(self, x):
        sft_params = self.spatial_gate(x)
        scale, shift = torch.chunk(sft_params, 2, dim=1)
        out = (x * scale) + shift

        out = self.channel_mixer(out)

        return out

class ERM(nn.Module):
    def __init__(self, channel, kernel_size, reduction_ratio, drop_path=0.):
        super().__init__()

        reduced_channels = int(channel // reduction_ratio)
        pad_size = (kernel_size - 1) // 2

        self.process = nn.Sequential(
            nn.Conv2d(channel, reduced_channels, kernel_size=1, bias=False),
            nn.GELU(),

            nn.Conv2d(reduced_channels, reduced_channels, kernel_size=kernel_size,
                      padding=pad_size, padding_mode='reflect', groups=reduced_channels, bias=True),
            nn.GELU(),

            Conv1x1(reduced_channels, channel, bias=True),
            nn.Sigmoid()
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.mix = nn.Conv2d(channel, channel, kernel_size=1, bias=True)

    def forward(self, Edge):
        shortcut = Edge

        gate = self.process(Edge)

        x = Edge * gate

        x = self.mix(x)

        return shortcut + self.drop_path(x)

class CEM(nn.Module):
    def __init__(self, channel, kernel_size, expansion_ratios, drop_path):
        super().__init__()

        self.ConvNeXt = ConvNeXt(channel, kernel_size=kernel_size, expansion_ratio=expansion_ratios, drop_path=drop_path)
        
    def forward(self, x):

        return self.ConvNeXt(x)