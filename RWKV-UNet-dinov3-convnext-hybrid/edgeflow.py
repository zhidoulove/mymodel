import torch
import torch.nn as nn


class EdgeFlowConv(nn.Module):
    def __init__(self, in_channels, out_channels, reduction=4):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        hidden_channels = max(1, in_channels // reduction)
        self.compress = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False)
        self.act = nn.ReLU(inplace=True)
        self.conv_h = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=(1, 3), padding=(0, 1), bias=False)
        self.conv_v = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.conv_d1 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False)
        self.conv_d2 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False)
        self.gate = nn.Conv2d(hidden_channels, 4, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
        self.expand = nn.Conv2d(hidden_channels * 4, out_channels, kernel_size=1, bias=False)

    def forward(self, x):
        x_shrink = self.act(self.compress(x))
        feat_h = self.act(self.conv_h(x_shrink))
        feat_v = self.act(self.conv_v(x_shrink))
        feat_d1 = self.act(self.conv_d1(x_shrink))
        feat_d2 = self.act(self.conv_d2(x_shrink))
        gate_weights = self.sigmoid(self.gate(x_shrink))
        feat_h = feat_h * gate_weights[:, 0:1, :, :]
        feat_v = feat_v * gate_weights[:, 1:2, :, :]
        feat_d1 = feat_d1 * gate_weights[:, 2:3, :, :]
        feat_d2 = feat_d2 * gate_weights[:, 3:4, :, :]
        combined = torch.cat([feat_h, feat_v, feat_d1, feat_d2], dim=1)
        out = self.expand(combined)
        if self.in_channels == self.out_channels:
            out = out + x
        return out
