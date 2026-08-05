from math import gcd
from typing import Sequence

import torch
from torch import nn


def autopad(kernel_size, padding=None, dilation=1):
    if padding is not None:
        return padding
    if isinstance(kernel_size, int):
        effective_kernel = dilation * (kernel_size - 1) + 1
        return effective_kernel // 2
    return tuple((dilation * (k - 1) + 1) // 2 for k in kernel_size)


class ConvBNAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=None, groups=1, dilation=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            autopad(kernel_size, padding, dilation),
            groups=groups,
            dilation=dilation,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU() if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


def choose_groups(in_channels: int, out_channels: int, preferred: int = 16):
    return max(1, gcd(gcd(in_channels, out_channels), preferred))


class CKConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernels: Sequence[int] = (3, 5, 7), stride: int = 1):
        super().__init__()
        if not all(k in (3, 5, 7, 9) for k in kernels):
            raise ValueError("kernels must only contain 3, 5, 7, or 9")
        if out_channels % 2 != 0:
            raise ValueError("out_channels must be divisible by 2")
        self.kernels = tuple(kernels)
        self.pre = ConvBNAct(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()
        half_channels = out_channels // 2
        branch_groups = half_channels
        self.branches = nn.ModuleDict()
        for kernel in self.kernels:
            self.branches[f"k{kernel}_body"] = ConvBNAct(out_channels, half_channels, kernel_size=3, stride=1, groups=branch_groups)
            self.branches[f"k{kernel}_head_h"] = ConvBNAct(
                out_channels,
                half_channels,
                kernel_size=(1, kernel),
                stride=stride,
                padding=(0, (kernel - 1) // 2),
                groups=branch_groups,
            )
            self.branches[f"k{kernel}_head_v"] = ConvBNAct(
                half_channels,
                half_channels,
                kernel_size=(kernel, 1),
                stride=1,
                padding=((kernel - 1) // 2, 0),
                groups=branch_groups,
            )
            self.branches[f"k{kernel}_expand"] = nn.Conv2d(half_channels, out_channels, kernel_size=1, groups=branch_groups, bias=False)
        fuse_in_channels = len(self.kernels) * out_channels
        fuse_groups = choose_groups(fuse_in_channels, out_channels, preferred=16)
        self.fuse = nn.Conv2d(fuse_in_channels, out_channels, kernel_size=1, groups=fuse_groups, bias=False)

    def forward(self, x):
        x = self.pre(x)
        outputs = []
        for kernel in self.kernels:
            local = self.branches[f"k{kernel}_body"](x)
            directional = self.branches[f"k{kernel}_head_h"](x)
            directional = self.branches[f"k{kernel}_head_v"](directional)
            outputs.append(self.branches[f"k{kernel}_expand"](local + directional))
        return self.fuse(torch.cat(outputs, dim=1))


class CKUpBlock(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, exp_ratio: float = 1.0, kernels: Sequence[int] = (3, 5, 7), drop: float = 0.0):
        super().__init__()
        dim_mid = int(dim_in * exp_ratio)
        self.conv = ConvBNAct(dim_in, dim_mid, kernel_size=1, act=nn.SiLU(inplace=True))
        self.ckconv = CKConv(dim_mid, dim_mid, kernels=kernels)
        self.proj = ConvBNAct(dim_mid, dim_out, kernel_size=1, act=nn.ReLU(inplace=True))
        self.drop = nn.Dropout(drop) if drop > 0 else nn.Identity()
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear")

    def forward(self, x):
        x = self.conv(x)
        x = self.ckconv(x)
        x = self.proj(x)
        x = self.drop(x)
        return self.upsample(x)
