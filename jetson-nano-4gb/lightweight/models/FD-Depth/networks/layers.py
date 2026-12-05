import torch
import torch.nn as nn
import torch.nn.functional as F

def upsample(x, size=None, scale_factor=None, mode="bilinear"):
    if size is not None:
        return F.interpolate(x, size=size, mode=mode)
    elif scale_factor is not None:
        return F.interpolate(x, scale_factor=scale_factor, mode=mode)
    else:
        return x
    
def gray(image: torch.Tensor) -> torch.Tensor:
    if image.shape[1] == 1:
            return image
        
        # RGB -> luminance (표준 가중치)
    r, g, b = image[:, 0:1], image[:, 1:2], image[:, 2:3]
    gray = 0.2989 * r + 0.5870 * g + 0.1140 * b

    return gray

class SobelGrad(nn.Module):
    def __init__(self,eps=1e-6, border=1):
        super().__init__()

        self.eps = eps
        self.border = border

        # Sobel kernels (고정)
        kx = torch.tensor([[-1, 0, 1],
                           [-2, 0, 2],
                           [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[-1, -2, -1],
                           [ 0,  0,  0],
                           [ 1,  2,  1]], dtype=torch.float32).view(1, 1, 3, 3)

        self.register_buffer("sobel_kx", kx)
        self.register_buffer("sobel_ky", ky)

    def forward(self, x: torch.Tensor)-> 'tuple[torch.Tensor, torch.Tensor, torch.Tensor]':

        x = gray(x)

        x = F.pad(x, (self.border,self.border,self.border,self.border), mode="reflect")

        gx = F.conv2d(x, self.sobel_kx, padding=0)
        gy = F.conv2d(x, self.sobel_ky, padding=0)

        mag = torch.sqrt(gx**2 + gy**2 + self.eps)

        return gx, gy, mag

class DWsobel(nn.Module):
    def __init__(self, in_channels: int, eps: float = 1e-6, border: int = 1, mode: str = "reflect"):
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be > 0, got {in_channels}")

        self.C = in_channels
        self.eps = eps
        self.border = border
        self.mode = mode

        # 1채널용 Sobel
        kx1 = torch.tensor([[-1, 0, 1],
                            [-2, 0, 2],
                            [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        ky1 = torch.tensor([[-1, -2, -1],
                            [ 0,  0,  0],
                            [ 1,  2,  1]], dtype=torch.float32).view(1, 1, 3, 3)

        kx = kx1.repeat(self.C, 1, 1, 1)  # [C,1,3,3]
        ky = ky1.repeat(self.C, 1, 1, 1)

        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)

    def forward(self, x: torch.Tensor):
        if x.dim() != 4:
            raise ValueError(f"Expected 4D input [N,C,H,W], got {x.shape}")
        if x.shape[1] != self.C:
            raise ValueError(f"Expected input with C={self.C}, got {x.shape[1]}")

        # padding
        if self.border > 0:
            x = F.pad(x, (self.border, self.border, self.border, self.border), mode=self.mode)

        # depthwise conv: groups=C
        gx = F.conv2d(x, self.kx, bias=None, stride=1, padding=0, dilation=1, groups=self.C)
        gy = F.conv2d(x, self.ky, bias=None, stride=1, padding=0, dilation=1, groups=self.C)

        #mag = torch.sqrt(gx * gx + gy * gy + self.eps)
        
        return gx, gy #, mag

class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_first"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)


    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x

class Conv3x3(nn.Module):
    def __init__(self, in_channels, out_channels, stride = 1, groups = 1, bias = False):
        super(Conv3x3, self).__init__()

        padding = (3 - stride) // 2
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=bias)

    def forward(self, x):
        return self.conv(x)

class Conv1x1(nn.Module):
    def __init__(self, in_channels:int, out_channels:int, bias:bool = False):
        super(Conv1x1, self).__init__()

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=bias)

    def forward(self, x):
        return self.conv(x)

class ConvDepthWise(nn.Module):
    def __init__(self, channels, kernel_size = 3, stride = 1, bias = False):
        super(ConvDepthWise, self).__init__()

        padding = (kernel_size - stride) // 2
        self.conv = nn.Conv2d(in_channels = channels,
                              out_channels = channels,
                              kernel_size = kernel_size,
                              groups = channels,
                              stride = stride,
                              padding = padding,
                              bias=bias)

    def forward(self, x):
        return self.conv(x)

class Conv1x1Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Conv1x1Block, self).__init__()

        self.Sequen = nn.Sequential(
            Conv1x1(in_channels, out_channels),
            nn.GELU()
        )

    def forward(self, x):
        return self.Sequen(x)

class Conv3x3Block(nn.Module):
    """Layer to perform a convolution followed by ELU
    """
    def __init__(self, in_channels, out_channels, stride = 1):
        super(Conv3x3Block, self).__init__()

        self.Sequen = nn.Sequential(
            Conv3x3(in_channels, out_channels, stride),
            nn.GELU()
        )

    def forward(self, x):
        return self.Sequen(x)

class ConvBnGELU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, bias=False):
        super(ConvBnGELU, self).__init__()

        padding = (kernel_size - 1) // 2
        
        self.Sequen = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias = bias),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )

    def forward(self, x : torch.Tensor)->torch.Tensor:
        return self.Sequen(x)