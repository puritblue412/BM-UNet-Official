import math
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

__all__ = ["MCAM", "mcam"]


class _LocalBranch(nn.Module):
    """Channel enhancement followed by parallel dilated spatial convolutions."""

    def __init__(self, channels: int, reduction: int):
        super().__init__()
        hidden = max(1, channels // reduction)

        # GAP -> 1x1 convolution -> 3x3 convolution -> sigmoid.
        # GAP yields per-channel weights, broadcast over both spatial axes.
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.Conv2d(hidden, channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )
        self.reduce = nn.Conv2d(channels, hidden, kernel_size=1)
        self.dilated_convs = nn.ModuleList(
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=rate, dilation=rate)
            for rate in (1, 2, 3)
        )
        self.fuse = nn.Conv2d(3 * hidden, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input and output of this private branch use BCHW.
        channel_weight = self.channel_attention(x)
        channel_enhanced = x * channel_weight + x

        reduced = self.reduce(x)
        multi_scale = torch.cat([conv(reduced) for conv in self.dilated_convs], dim=1)
        spatial_feature = self.fuse(multi_scale)
        return spatial_feature * channel_enhanced + channel_enhanced


class _LinearAttention(nn.Module):
    """Single-head normalized kernel attention without an N-by-N attention map."""

    def __init__(self, channels: int, eps: float, use_positional_encoding: bool):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.use_positional_encoding = use_positional_encoding
        self.qkv = nn.Linear(channels, 3 * channels)

    @staticmethod
    def _sinusoidal_encoding(length: int, channels: int, device, dtype):
        # Supports odd branch widths as well as rectangular feature maps.
        position = torch.arange(length, device=device, dtype=dtype).unsqueeze(1)
        frequency = torch.exp(
            torch.arange(0, channels, 2, device=device, dtype=dtype)
            * (-math.log(10000.0) / channels)
        )
        angle = position * frequency.unsqueeze(0)
        encoding = torch.zeros(length, channels, device=device, dtype=dtype)
        encoding[:, 0::2] = angle.sin()
        encoding[:, 1::2] = angle[:, : channels // 2].cos()
        return encoding.unsqueeze(0)

    @staticmethod
    def _elu_plus_one(x: torch.Tensor) -> torch.Tensor:
        # Exactly ELU(x)+1, without cancellation for substantially negative x.
        return torch.exp(x.clamp_max(0)) + F.relu(x)

    def _feature_maps(self, q: torch.Tensor, k: torch.Tensor):
        if self.use_positional_encoding:
            position = self._sinusoidal_encoding(
                q.shape[1], self.channels, q.device, q.dtype
            )
            q = q + position
            k = k + position
        return self._elu_plus_one(q), self._elu_plus_one(k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        output_dtype = v.dtype
        compute_dtype = torch.float64 if v.dtype == torch.float64 else torch.float32

        # Explicitly disable autocast for the reductions and matrix products:
        # casting operands alone would not prevent AMP from downcasting matmul.
        precision_context = (
            torch.autocast(device_type=x.device.type, enabled=False)
            if x.device.type in ("cpu", "cuda")
            else nullcontext()
        )
        with precision_context:
            q = q.to(dtype=compute_dtype)
            k = k.to(dtype=compute_dtype)
            v = v.to(dtype=compute_dtype)
            q, k = self._feature_maps(q, k)

            length = x.shape[1]
            inverse_sqrt_length = 1.0 / math.sqrt(length)
            # Both numerator and denominator are normalized by N. This keeps
            # the normalized attention ratio while bounding reduction growth.
            kv = (k.transpose(1, 2) * inverse_sqrt_length) @ (v * inverse_sqrt_length)
            normalizer = q @ k.mean(dim=1).unsqueeze(-1)
            output = (q @ kv) / (normalizer + self.eps)
        return output.to(dtype=output_dtype)


class _GlobalBranch(nn.Module):
    """Linear attention modulated by the parallel spatial gate in the diagram."""

    def __init__(self, channels: int, eps: float, use_positional_encoding: bool):
        super().__init__()
        self.attention_proj = nn.Linear(channels, channels)
        self.sequence_conv = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.attention = _LinearAttention(channels, eps, use_positional_encoding)

        self.gate_proj = nn.Linear(channels, channels)
        # Unspecified channel-transform convolutions use the minimal 1x1 kernel.
        self.gate_conv = nn.Conv2d(channels, channels, kernel_size=1)
        self.output_proj = nn.Linear(channels, channels)
        self.output_conv = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input and output of this private branch use BHWC.
        batch, height, width, channels = x.shape
        tokens = x.reshape(batch, height * width, channels)

        sequence = self.attention_proj(tokens).transpose(1, 2)
        sequence = F.silu(self.sequence_conv(sequence)).transpose(1, 2)
        attention = self.attention(sequence)

        gate = F.silu(self.gate_proj(tokens))
        gate = gate.reshape(batch, height, width, channels).permute(0, 3, 1, 2)
        gate = self.gate_conv(gate).permute(0, 2, 3, 1)
        attention = attention.reshape(batch, height, width, channels)

        # Multiplication follows the newest diagram, rather than manuscript Eq.15.
        fused = self.output_proj(attention * gate).permute(0, 3, 1, 2)
        return self.output_conv(fused).permute(0, 2, 3, 1).contiguous()


class MCAM(nn.Module):
    """Multi-scale Content-Aware Aggregation Module.

    Args:
        dim: Full input/output channel count. Must be an even positive integer.
        reduction: Compression ratio of the local spatial branch (default 2).
        eps: Positive stability term in the mean-normalized linear attention.
        use_positional_encoding: Apply the explicit SinPos convention above.

    Input/output:
        A floating-point tensor [batch, height, width, dim].
        Default EccoMamba widths are 96, 192, 384, and 768.

    ``mcam`` is an alias of this class for the existing vmamba_our.py call site.
    """

    def __init__(
        self,
        dim: int,
        reduction: int = 2,
        eps: float = 1e-6,
        use_positional_encoding: bool = True,
    ):
        super().__init__()
        if not isinstance(dim, int) or isinstance(dim, bool) or dim < 2 or dim % 2:
            raise ValueError("MCAM dim must be an even integer >= 2.")
        if not isinstance(reduction, int) or isinstance(reduction, bool) or reduction < 1:
            raise ValueError("MCAM reduction must be a positive integer.")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("MCAM eps must be finite and positive.")
        self.dim = dim
        branch_channels = dim // 2
        self.local_branch = _LocalBranch(branch_channels, reduction)
        self.global_branch = _GlobalBranch(branch_channels, eps, use_positional_encoding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[-1] != self.dim:
            raise ValueError(
                f"MCAM expects [B,H,W,{self.dim}] (BHWC), got {tuple(x.shape)}."
            )
        if not x.is_floating_point():
            raise TypeError("MCAM requires a floating-point input tensor.")
        if x.shape[1] < 1 or x.shape[2] < 1:
            raise ValueError("MCAM requires positive spatial dimensions.")

        local_input, global_input = x.chunk(2, dim=-1)
        local_output = self.local_branch(local_input.permute(0, 3, 1, 2).contiguous())
        local_output = local_output.permute(0, 2, 3, 1)
        global_output = self.global_branch(global_input)

        # C/2 + C/2 channels -> C, as the final C (concatenation) in the diagram.
        # Ordering follows the input split: local first, then global.
        return torch.cat((local_output, global_output), dim=-1).contiguous()


mcam = MCAM
