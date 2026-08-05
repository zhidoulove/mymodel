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
        self.act = nn.SiLU(inplace=True) if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class PConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1):
        super().__init__()
        if out_channels % 4 != 0:
            raise ValueError("out_channels must be divisible by 4")
        pads = [
            (kernel_size, 0, 1, 0),
            (0, kernel_size, 0, 1),
            (0, 1, kernel_size, 0),
            (1, 0, 0, kernel_size),
        ]
        self.pad = nn.ModuleList([nn.ZeroPad2d(padding) for padding in pads])
        branch_channels = out_channels // 4
        self.cw = ConvBNAct(in_channels, branch_channels, kernel_size=(1, kernel_size), stride=stride, padding=0)
        self.ch = ConvBNAct(in_channels, branch_channels, kernel_size=(kernel_size, 1), stride=stride, padding=0)
        self.fuse = ConvBNAct(out_channels, out_channels, kernel_size=2, stride=1, padding=0)

    def forward(self, x):
        yw0 = self.cw(self.pad[0](x))
        yw1 = self.cw(self.pad[1](x))
        yh0 = self.ch(self.pad[2](x))
        yh1 = self.ch(self.pad[3](x))
        return self.fuse(torch.cat([yw0, yw1, yh0, yh1], dim=1))


class ParallelPConvLocal(nn.Module):
    def __init__(self, base_conv: nn.Module, channels: int, kernel_size: int = 3, max_scale: float = 0.1):
        super().__init__()
        self.base_conv = base_conv
        self.pconv = PConv(channels, channels, kernel_size=kernel_size, stride=1)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.max_scale = max_scale

    def forward(self, x):
        scale = self.max_scale * torch.tanh(self.alpha)
        return self.base_conv(x) + scale * self.pconv(x)
