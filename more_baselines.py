"""Adapters for the external baselines, all exposing the same 1-channel interface."""

import os
import sys

import torch
import torch.nn as nn

# Third-party checkouts are located through environment variables so the paths
# are not hard-coded. Leave a variable unset and that adapter reports a clear
# ImportError instead of a wrong-path failure.
BM = os.path.dirname(os.path.abspath(__file__))
SWIN = os.environ.get("SWINUNET_ROOT", "")
TRANS = os.environ.get("TRANSUNET_ROOT", "")
VM = os.environ.get("VMUNET_ROOT", "")
for p in (BM, SWIN, TRANS, VM):
    if p and p not in sys.path:
        sys.path.insert(0, p)


class SwinUNetAdapter(nn.Module):
    def __init__(self, size=256):
        super().__init__()
        from networks.swin_transformer_unet_skip_expand_decoder_sys import SwinTransformerSys
        self.net = SwinTransformerSys(
            img_size=size, patch_size=4, in_chans=3, num_classes=1,
            embed_dim=96, depths=[2, 2, 2, 2], num_heads=[3, 6, 12, 24],
            window_size=8, mlp_ratio=4.0, qkv_bias=True, qk_scale=None,
            drop_rate=0.0, drop_path_rate=0.2, ape=False, patch_norm=True,
            use_checkpoint=False,
        )

    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return torch.sigmoid(self.net(x))


class TransUNetAdapter(nn.Module):
    def __init__(self, size=256):
        super().__init__()
        from ml_collections import ConfigDict
        from networks.vit_seg_configs import get_r50_b16_config
        from networks.vit_seg_modeling import VisionTransformer
        cfg = ConfigDict(get_r50_b16_config())
        cfg.n_classes = 1
        cfg.img_size = (size, size)
        cfg.patches.grid = (size // 16, size // 16)
        self.net = VisionTransformer(cfg, img_size=size, num_classes=1)

    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return torch.sigmoid(self.net(x))


class VMUNetAdapter(nn.Module):
    def __init__(self, size=256):
        super().__init__()
        from vm_pkg.vmunet import VMUNet
        self.net = VMUNet(input_channels=3, num_classes=1,
                          depths=[2, 2, 2, 2], depths_decoder=[2, 2, 2, 1])
        # the upstream code never enables checkpointing; without it batch 1 alone
        # reserves ~15.7 GB and the allocator starts spilling on a 16 GB card
        for m in self.net.modules():
            if hasattr(m, "use_checkpoint"):
                m.use_checkpoint = True

    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return self.net(x)


if __name__ == "__main__":
    x = torch.randn(1, 1, 256, 256)
    for name, cls in [("swinunet", SwinUNetAdapter), ("transunet", TransUNetAdapter),
                      ("vmunet", VMUNetAdapter)]:
        try:
            m = cls().eval()
            with torch.no_grad():
                y = m(x)
            n = sum(p.numel() for p in m.parameters()) / 1e6
            print(f"{name:10s} ok  out {tuple(y.shape)} range [{y.min():.3f},{y.max():.3f}] "
                  f"params {n:.1f} M")
        except Exception as e:
            print(f"{name:10s} FAIL {type(e).__name__}: {str(e)[:160]}")
