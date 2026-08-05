import torch
from torch import nn


class SimAM(nn.Module):
    def __init__(self, eps: float = 1e-4):
        super().__init__()
        self.eps = eps
        self.activation = nn.Sigmoid()

    def forward(self, x: torch.Tensor):
        b, c, h, w = x.shape
        n = h * w - 1
        mean = x.mean(dim=(2, 3), keepdim=True)
        var = (x - mean).pow(2).sum(dim=(2, 3), keepdim=True) / n
        energy = (x - mean).pow(2) / (4 * (var + self.eps)) + 0.5
        return x * self.activation(energy)


class DGPSAALite(nn.Module):
    def __init__(self, channels: int, reduction: int = 4, min_hidden: int = 16):
        super().__init__()
        hidden = max(channels // reduction, min_hidden)
        self.local_prior = nn.Sequential(
            SimAM(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.diff_gate = nn.Sequential(
            nn.Conv2d(channels * 3, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.context_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.alpha = nn.Parameter(torch.tensor(1e-3))

    def forward(self, skip: torch.Tensor, decoder: torch.Tensor):
        if skip.shape != decoder.shape:
            raise ValueError(f"DGPSAALite expects skip and decoder with the same shape, got {skip.shape} and {decoder.shape}")
        prior = self.local_prior(skip)
        diff = torch.abs(skip - decoder)
        gate = self.diff_gate(torch.cat([skip, decoder, diff], dim=1))
        context = self.context_gate(decoder)
        refine = self.out_proj(prior * gate * context)
        return skip + self.alpha * refine
