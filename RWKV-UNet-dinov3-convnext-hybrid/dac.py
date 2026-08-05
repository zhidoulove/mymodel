import torch
import torch.nn as nn


class DynamicAttentionConv(nn.Module):
    def __init__(self, dim, k1, k2, attention_dim=32):
        super().__init__()
        self.conv0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.conv_spatial1 = nn.Conv2d(dim, dim, kernel_size=(k1, k2), stride=1, padding=(k1 // 2, k2 // 2), groups=dim)
        self.conv_spatial2 = nn.Conv2d(dim, dim, kernel_size=(k2, k1), stride=1, padding=(k2 // 2, k1 // 2), groups=dim)
        self.attn_conv = nn.Conv2d(dim, attention_dim, kernel_size=1)
        self.attn_activation = nn.Softmax(dim=1)
        self.conv1 = nn.Conv2d(dim, dim, 1)
        self.attn_expand = nn.Conv2d(attention_dim, dim, kernel_size=1)

    def forward(self, x):
        attn = self.conv0(x)
        attn = self.conv_spatial1(attn)
        attn = self.conv_spatial2(attn)
        attn_weights = self.attn_conv(attn)
        attn_weights = self.attn_activation(attn_weights)
        attn_weights = self.attn_expand(attn_weights)
        attn = attn * attn_weights
        attn = self.conv1(attn)
        return attn


class DACModule(nn.Module):
    def __init__(self, d_model, k1=1, k2=19, attention_dim=32):
        super().__init__()
        self.proj_1 = nn.Conv2d(d_model, d_model, 1)
        self.activation = nn.GELU()
        self.dynamic_attention_unit = DynamicAttentionConv(d_model, k1, k2, attention_dim=attention_dim)
        self.proj_2 = nn.Conv2d(d_model, d_model, 1)

    def forward(self, x):
        shortcut = x
        x = self.proj_1(x)
        x = self.activation(x)
        x = self.dynamic_attention_unit(x)
        x = self.proj_2(x)
        x = x + shortcut
        return x
