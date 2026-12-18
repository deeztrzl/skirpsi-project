"""CBAM: Convolutional Block Attention Module (PyTorch).

Diadaptasi dari implementasi resmi PyTorch penulis CBAM:
https://github.com/Jongchan/attention-module
Referensi: Woo et al., "CBAM: Convolutional Block Attention Module", ECCV 2018.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicConv(nn.Module):
    """Helper convolution block used inside SpatialGate."""

    def __init__(
        self,
        in_planes: int,
        out_planes: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        relu: bool = True,
        bn: bool = True,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        self.bn = (
            nn.BatchNorm2d(out_planes, eps=1e-5, momentum=0.01, affine=True)
            if bn
            else None
        )
        self.relu = nn.ReLU(inplace=False) if relu else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x


class Flatten(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), -1)


class ChannelGate(nn.Module):
    """Channel Attention Module using average and max pooling descriptors."""

    def __init__(
        self,
        gate_channels: int,
        reduction_ratio: int = 16,
        pool_types: tuple[str, ...] = ("avg", "max"),
    ) -> None:
        super().__init__()
        self.gate_channels = gate_channels
        hidden_channels = max(gate_channels // reduction_ratio, 1)
        self.mlp = nn.Sequential(
            Flatten(),
            nn.Linear(gate_channels, hidden_channels),
            nn.ReLU(inplace=False),
            nn.Linear(hidden_channels, gate_channels),
        )
        self.pool_types = pool_types

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channel_att_sum = None
        kernel_size = (x.size(2), x.size(3))
        for pool_type in self.pool_types:
            if pool_type == "avg":
                avg_pool = F.avg_pool2d(x, kernel_size, stride=kernel_size)
                channel_att_raw = self.mlp(avg_pool)
            elif pool_type == "max":
                max_pool = F.max_pool2d(x, kernel_size, stride=kernel_size)
                channel_att_raw = self.mlp(max_pool)
            elif pool_type == "lp":
                lp_pool = F.lp_pool2d(x, 2, kernel_size, stride=kernel_size)
                channel_att_raw = self.mlp(lp_pool)
            else:
                raise ValueError(f"Unsupported pool_type: {pool_type}")

            if channel_att_sum is None:
                channel_att_sum = channel_att_raw
            else:
                channel_att_sum = channel_att_sum + channel_att_raw

        scale = torch.sigmoid(channel_att_sum).unsqueeze(2).unsqueeze(3).expand_as(x)
        return x * scale


class ChannelPool(nn.Module):
    """Concatenate channel-wise max and mean feature maps."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            (torch.max(x, dim=1, keepdim=True)[0], torch.mean(x, dim=1, keepdim=True)),
            dim=1,
        )


class SpatialGate(nn.Module):
    """Spatial Attention Module focusing on manipulation-relevant regions."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.compress = ChannelPool()
        self.spatial = BasicConv(
            in_planes=2,
            out_planes=1,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            relu=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_compress = self.compress(x)
        x_out = self.spatial(x_compress)
        scale = torch.sigmoid(x_out)
        return x * scale


class CBAM(nn.Module):
    """Sequential Channel Attention followed by Spatial Attention."""

    def __init__(
        self,
        gate_channels: int,
        reduction_ratio: int = 16,
        pool_types: tuple[str, ...] = ("avg", "max"),
        kernel_size: int = 7,
        no_spatial: bool = False,
    ) -> None:
        super().__init__()
        self.channel_gate = ChannelGate(gate_channels, reduction_ratio, pool_types)
        self.no_spatial = no_spatial
        if not no_spatial:
            self.spatial_gate = SpatialGate(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_out = self.channel_gate(x)
        if not self.no_spatial:
            x_out = self.spatial_gate(x_out)
        return x_out
