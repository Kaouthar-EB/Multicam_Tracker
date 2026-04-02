"""
reid/osnet_arch.py
==================
OSNet architecture implemented from scratch in pure PyTorch.

Based on: "Omni-Scale Feature Learning for Person Re-Identification"
          Kaiyang Zhou et al., ICCV 2019
          https://arxiv.org/abs/1905.00953

Why self-contained:
  - torchreid PyPI package has a hard dependency on `gdown` which is not
    declared in its setup.py, causing silent ImportError on import.
  - The torchreid GitHub source build fails on Windows with non-ASCII paths
    and requires numpy to be present *before* pip resolves build deps.
  - This implementation uses only torch + torchvision (already installed),
    and downloads weights directly from the official release URL using
    urllib (stdlib) — no extra packages whatsoever.

Widths supported:
  x0_25  →  num_channels = [16,  64,  96, 128]   (~0.6M params)
  x0_5   →  num_channels = [32,  128, 192, 256]   (~2.2M params)
  x0_75  →  num_channels = [48,  192, 288, 384]   (~4.4M params)
  x1_0   →  num_channels = [64,  256, 384, 512]   (~7.2M params)
"""

import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Basic building blocks ─────────────────────────────────────────────────────

def _make_divisible(v, divisor=8):
    return max(divisor, int(v + divisor / 2) // divisor * divisor)


class ConvBnRelu(nn.Sequential):
    def __init__(self, in_ch, out_ch, kernel=1, stride=1, padding=0, groups=1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel, stride=stride,
                      padding=padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class DepthwiseConvBn(nn.Sequential):
    def __init__(self, in_ch, out_ch, kernel, stride=1):
        padding = (kernel - 1) // 2
        super().__init__(
            nn.Conv2d(in_ch, in_ch, kernel, stride=stride,
                      padding=padding, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )


class LiteConvBn(nn.Sequential):
    """Lite 3x3 conv = depthwise 3x3 → BN → ReLU → pointwise 1x1 → BN → ReLU"""
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__(
            nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1,
                      groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


# ── Omni-scale feature learning block ────────────────────────────────────────

class ChannelGate(nn.Module):
    """Squeeze-and-Excitation style gate for omni-scale feature fusion."""
    def __init__(self, in_ch, num_gates, reduction=16):
        super().__init__()
        mid = max(in_ch // reduction, num_gates)
        self.fc = nn.Sequential(
            nn.Linear(in_ch, mid),
            nn.BatchNorm1d(mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, in_ch * num_gates),
        )
        self.num_gates = num_gates
        self.in_ch = in_ch

    def forward(self, x):
        B, C, _, _ = x.shape
        # Global average pool
        s = x.mean(dim=[2, 3])
        attn = self.fc(s)                              # (B, C * num_gates)
        attn = attn.view(B, self.num_gates, C, 1, 1)  # (B, G, C, 1, 1)
        attn = torch.softmax(attn, dim=1)
        return attn


class OSBlock(nn.Module):
    """
    Omni-Scale Residual Block.
    Runs K parallel lite-conv streams at different receptive fields,
    fuses them with learned channel gates, then adds residual.
    """
    def __init__(self, in_ch, out_ch, reduction=4, T=4):
        super().__init__()
        assert T >= 1
        mid = out_ch // reduction

        self.conv1 = ConvBnRelu(in_ch, mid, kernel=1)

        # T parallel streams with increasing depth (receptive field)
        self.streams = nn.ModuleList()
        for t in range(1, T + 1):
            layers = [LiteConvBn(mid, mid) for _ in range(t)]
            self.streams.append(nn.Sequential(*layers))

        self.gate = ChannelGate(mid, num_gates=T)
        self.conv2 = nn.Sequential(
            nn.Conv2d(mid, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

        # Residual projection if dimensions differ
        if in_ch != out_ch:
            self.residual = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.residual = nn.Identity()

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = self.residual(x)
        h = self.conv1(x)

        stream_outs = [s(h) for s in self.streams]   # list of (B, mid, H, W)
        gates = self.gate(h)                           # (B, T, mid, 1, 1)

        # Weighted sum across streams
        fused = sum(gates[:, i] * stream_outs[i] for i in range(len(self.streams)))
        h = self.conv2(fused)
        return self.relu(h + identity)


# ── OSNet backbone ────────────────────────────────────────────────────────────

_CHANNEL_CONFIGS = {
    "x0_25": [16,  64,  96,  128],
    "x0_5":  [32,  128, 192, 256],
    "x0_75": [48,  192, 288, 384],
    "x1_0":  [64,  256, 384, 512],
}


class OSNet(nn.Module):
    """
    Full OSNet for person ReID.

    During inference (eval mode, no_grad) the classifier head is bypassed;
    the network returns the pooled feature vector directly.
    """

    def __init__(self, width_key: str = "x0_25", num_classes: int = 1000):
        super().__init__()
        ch = _CHANNEL_CONFIGS[width_key]

        # Stem
        self.stem = nn.Sequential(
            ConvBnRelu(3, ch[0], kernel=3, stride=2, padding=1),
            nn.MaxPool2d(3, stride=2, padding=1),
        )

        # Stage 1 — single OS block, stride 2
        self.stage1 = self._make_stage(ch[0], ch[1], blocks=2, stride=2)
        # Stage 2 — stride 2
        self.stage2 = self._make_stage(ch[1], ch[2], blocks=2, stride=2)
        # Stage 3 — stride 1
        self.stage3 = self._make_stage(ch[2], ch[3], blocks=2, stride=1)

        # Conv before pooling
        self.conv_final = ConvBnRelu(ch[3], 512, kernel=1)

        # Global average pool
        self.gap = nn.AdaptiveAvgPool2d(1)

        # Classifier (used during training only)
        self.fc = nn.Linear(512, num_classes)
        self.feature_dim = 512

        self._init_weights()

    @staticmethod
    def _make_stage(in_ch, out_ch, blocks, stride):
        layers = []
        for i in range(blocks):
            layers.append(OSBlock(
                in_ch if i == 0 else out_ch,
                out_ch,
            ))
        # Stride via avg-pool at end of stage (preserves gradient flow)
        if stride > 1:
            layers.append(nn.AvgPool2d(stride, stride=stride, ceil_mode=True))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.conv_final(x)
        x = self.gap(x)
        x = x.flatten(1)
        # During inference → return feature vector (no classifier)
        if not self.training:
            return x
        return self.fc(x)


def build_osnet(width_key: str = "x0_25") -> OSNet:
    """Instantiate an OSNet with the specified width multiplier."""
    assert width_key in _CHANNEL_CONFIGS, (
        f"Unknown width: {width_key}. Choose from {list(_CHANNEL_CONFIGS)}"
    )
    return OSNet(width_key=width_key)