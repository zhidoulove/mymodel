import torch
import torch.nn as nn
import torch.nn.functional as F

from ccm.ccm import VRWKV_ChannelMix
from psaa import WDE, simam_imt


class CCMSEBlock(nn.Module):
    def __init__(self, dim, hidden_rate=2, shift_pixel=1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.channel = VRWKV_ChannelMix(n_embd=dim, channel_gamma=1 / 4, shift_pixel=shift_pixel, hidden_rate=hidden_rate)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1)
        self.act = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        tokens = tokens + self.norm(self.channel(tokens, (h, w)))
        out = tokens.transpose(1, 2).contiguous().view(b, c, h, w)
        out = self.proj(out)
        return self.act(out)


class CAA_CCMSE(nn.Module):
    def __init__(self, dim=36, scale=8):
        super().__init__()
        self.down_scale = scale
        self.conv1_0 = nn.Conv2d(dim, dim * 2, 1, 1, 0)
        self.conv1_1 = nn.Conv2d(dim, dim, 1, 1, 0)
        self.conv1_2 = nn.Conv2d(dim, dim, 1, 1, 0)
        self.alpha = nn.Parameter(torch.ones((1, dim, 1, 1)))
        self.belt = nn.Parameter(torch.zeros((1, dim, 1, 1)))
        self.gelu = nn.GELU()
        self.WDE = WDE(dim)
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)
        self.simam_imt = simam_imt()
        self.ca = CCMSEBlock(dim)

    def forward(self, f):
        _, _, h, w = f.shape
        y, x = self.conv1_0(f).chunk(2, dim=1)
        e_t = self.simam_imt(x)
        e_l = F.adaptive_avg_pool2d(x, (max(1, h // self.down_scale), max(1, w // self.down_scale)))
        e_l = self.dwconv(e_l)
        e_l = F.interpolate(self.gelu(self.conv1_1(e_l * self.alpha)), size=(h, w), mode="nearest")
        x_caa = e_l + e_t * self.belt
        x_l = x * x_caa
        y_d = self.WDE(y)
        out = x_l + y_d
        out = self.ca(out) * out
        out = self.conv1_2(out)
        return out


class PSAACCMSE(nn.Module):
    def __init__(self, in_dim, out_dim, scale):
        super().__init__()
        self.LG_att = CAA_CCMSE(in_dim, scale)
        self.Conv3 = nn.Sequential(
            nn.Conv2d(in_channels=in_dim, out_channels=out_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True),
        )
        self.Conv1 = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, kernel_size=1),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x_f = x + self.LG_att(x)
        out = self.Conv3(x_f) + self.Conv1(x_f)
        return out
