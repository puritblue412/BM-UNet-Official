import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

__all__ = ["EDAM", "edam", "EAAM", "DirectionalConvUnit", "channel_shuffle"]


class _DirectionalConv2d(nn.Module):
    """A learnable three-tap direction embedded in a 3x3 convolution kernel.

    Only the three active positions are parameters. This avoids unused masked
    weights and guarantees distinct horizontal, vertical and diagonal supports.
    """

    _POSITIONS = {
        "horizontal": ((1, 0), (1, 1), (1, 2)),
        "vertical": ((0, 1), (1, 1), (2, 1)),
        "diagonal": ((0, 0), (1, 1), (2, 2)),
        "anti_diagonal": ((0, 2), (1, 1), (2, 0)),
    }

    def __init__(self, in_channels: int, out_channels: int, direction: str):
        super().__init__()
        if direction not in self._POSITIONS:
            raise ValueError(f"Unknown direction: {direction}")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.direction = direction
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, 3))
        self.bias = nn.Parameter(torch.empty(out_channels))

        basis = torch.zeros(3, 3, 3)
        for tap, (row, column) in enumerate(self._POSITIONS[direction]):
            basis[tap, row, column] = 1.0
        self.register_buffer("_basis", basis, persistent=False)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        bound = 1.0 / math.sqrt(3 * self.in_channels)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        kernel = torch.einsum("oik,khw->oihw", self.weight, self._basis)
        return F.conv2d(x, kernel, self.bias, stride=1, padding=1)


class DirectionalConvUnit(nn.Module):
    """EHM-style four-direction extraction, each branch producing C/4 channels."""

    def __init__(self, channel: int):
        super().__init__()
        if not isinstance(channel, int) or isinstance(channel, bool) or channel < 4 or channel % 4:
            raise ValueError("DirectionalConvUnit channel must be a positive multiple of 4.")
        branch_channels = channel // 4
        self.h_conv = _DirectionalConv2d(channel, branch_channels, "horizontal")
        self.w_conv = _DirectionalConv2d(channel, branch_channels, "vertical")
        self.dia19_conv = _DirectionalConv2d(channel, branch_channels, "diagonal")
        self.dia37_conv = _DirectionalConv2d(channel, branch_channels, "anti_diagonal")

    def forward(self, x: Tensor) -> Tensor:
        return torch.cat(
            (self.h_conv(x), self.w_conv(x), self.dia19_conv(x), self.dia37_conv(x)),
            dim=1,
        )


def channel_shuffle(x: Tensor, groups: int) -> Tensor:
    """Same channel permutation as EHM, supporting noncontiguous input tensors."""
    if x.ndim != 4:
        raise ValueError("channel_shuffle expects a BCHW tensor.")
    if not isinstance(groups, int) or isinstance(groups, bool) or groups < 1:
        raise ValueError("channel_shuffle groups must be a positive integer.")
    batch, channels, height, width = x.shape
    if channels % groups:
        raise ValueError("channel_shuffle channels must be divisible by groups.")
    x = x.reshape(batch, groups, channels // groups, height, width)
    x = x.transpose(1, 2).contiguous()
    return x.reshape(batch, channels, height, width)


class _SpatialAttention(nn.Module):
    """Reuse EHM's average/max channel pooling and spatial sigmoid attention."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        if kernel_size not in (3, 7):
            raise ValueError("Spatial attention kernel_size must be 3 or 7.")
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        average = x.mean(dim=1, keepdim=True)
        maximum = x.amax(dim=1, keepdim=True)
        return self.sigmoid(self.conv1(torch.cat((average, maximum), dim=1)))


class EAAM(nn.Module):
    """Edge-Aware Attention Module on flattened [B,H*W,C] features.

    GAP/GMP reduce the spatial sequence. Each independent Conv1d operates
    along the resulting channel descriptor [B,1,C], rather than along tokens.
    The two sigmoid weights multiply as in manuscript Eq.(22).
    """

    def __init__(self, dim: int, channel_kernel_size: int = 3, spatial_kernel_size: int = 7):
        super().__init__()
        if not isinstance(dim, int) or isinstance(dim, bool) or dim < 1:
            raise ValueError("EAAM dim must be a positive integer.")
        if (not isinstance(channel_kernel_size, int) or isinstance(channel_kernel_size, bool)
                or channel_kernel_size < 1 or channel_kernel_size % 2 == 0):
            raise ValueError("EAAM channel_kernel_size must be a positive odd integer.")
        self.dim = dim
        padding = channel_kernel_size // 2
        self.avg_conv = nn.Conv1d(1, 1, channel_kernel_size, padding=padding, bias=False)
        self.max_conv = nn.Conv1d(1, 1, channel_kernel_size, padding=padding, bias=False)
        self.spatial_attention = _SpatialAttention(spatial_kernel_size)

    def forward(self, x: Tensor, height: int, width: int) -> Tensor:
        if x.ndim != 3 or x.shape[-1] != self.dim or height < 1 or width < 1:
            raise ValueError(f"EAAM expects [B,H*W,{self.dim}] with positive H and W.")
        if x.shape[1] != height * width:
            raise ValueError("EAAM token count must equal height * width.")
        batch = x.shape[0]
        average = x.mean(dim=1, keepdim=True)
        maximum = x.amax(dim=1, keepdim=True)
        channel_weight = torch.sigmoid(self.avg_conv(average)) * torch.sigmoid(self.max_conv(maximum))
        channel_refined = x * channel_weight

        spatial = channel_refined.transpose(1, 2).reshape(batch, self.dim, height, width)
        output = spatial * self.spatial_attention(spatial)
        return output.flatten(2).transpose(1, 2).contiguous()


class EDAM(nn.Module):
    """EHM-based edge enhancement adapted to the modified EccoMamba backbone.

    Args:
        dim: Full input/output width; a positive multiple of 4.
        channel_kernel_size: Odd Conv1d width used by EAAM (default 3).
        spatial_kernel_size: Spatial attention width, retaining EHM's default 7.

    Input/output: floating-point [B,H,W,dim], including rectangular feature maps.
    Only the direction-extraction residual is present; there is no additional
    residual around EAAM, in accordance with the EDAM diagram and Eq.(26).
    """

    def __init__(self, dim: int, channel_kernel_size: int = 3, spatial_kernel_size: int = 7):
        super().__init__()
        if not isinstance(dim, int) or isinstance(dim, bool) or dim < 4 or dim % 4:
            raise ValueError("EDAM dim must be a positive multiple of 4.")
        self.dim = dim
        self.dir = DirectionalConvUnit(dim)
        self.eaam = EAAM(dim, channel_kernel_size, spatial_kernel_size)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[-1] != self.dim:
            raise ValueError(f"EDAM expects [B,H,W,{self.dim}] (BHWC), got {tuple(x.shape)}.")
        if not x.is_floating_point():
            raise TypeError("EDAM requires a floating-point input tensor.")
        batch, height, width, channels = x.shape
        if height < 1 or width < 1:
            raise ValueError("EDAM requires positive spatial dimensions.")

        feature = x.permute(0, 3, 1, 2).contiguous()
        enhanced = feature + self.dir(feature)
        shuffled = channel_shuffle(enhanced, groups=4)
        tokens = shuffled.flatten(2).transpose(1, 2).contiguous()
        tokens = self.eaam(tokens, height, width)
        return tokens.reshape(batch, height, width, channels).contiguous()


edam = EDAM
