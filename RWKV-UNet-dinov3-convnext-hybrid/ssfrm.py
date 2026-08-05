import torch
import torch.nn.functional as F
from torch import nn


class SpatialAttention(nn.Module):
    def __init__(self, in_dim1: int, in_dim2: int):
        super().__init__()
        self.linear = nn.Linear(in_dim1, in_dim2)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor):
        x1_transformed = self.linear(x1)
        attention_scores = torch.bmm(x2.transpose(1, 2), x1_transformed)
        attention_weights = F.softmax(attention_scores, dim=-1)
        return torch.bmm(x2, attention_weights)


class Relation_Refine(nn.Module):
    def __init__(self, in_channels1: int, in_channels2: int, stage: int, groups1: int = 8, groups2: int = 16):
        super().__init__()
        if in_channels1 % groups1 != 0 or in_channels2 % groups1 != 0:
            raise ValueError("in_channels1 and in_channels2 must be divisible by groups1")
        self.groups1 = groups1
        self.groups2 = groups2
        self.gap1 = nn.AdaptiveAvgPool2d(1)
        self.gap2 = nn.AdaptiveAvgPool2d(1)
        self.Conv1 = nn.Sequential(
            nn.Conv1d(in_channels1 // groups1, in_channels2 // groups1, kernel_size=1),
            nn.ReLU(inplace=True),
        )
        self.Conv2 = nn.Sequential(
            nn.Conv1d(in_channels2 // groups1, in_channels2 // groups1, kernel_size=1),
            nn.ReLU(inplace=True),
        )
        self.conv1 = nn.Conv2d(in_channels1, 1, kernel_size=1)
        self.conv2 = nn.Conv2d(in_channels2, 1, kernel_size=1)
        self.convbnrelu = nn.Sequential(
            nn.Conv2d(in_channels2, in_channels2, kernel_size=1),
            nn.BatchNorm2d(in_channels2),
            nn.ReLU(inplace=True),
        )
        stage_dims = {
            4: (4, 16),
            3: (16, 64),
            2: (64, 256),
            1: (256, 1024),
        }
        if stage not in stage_dims:
            raise ValueError(f"Unsupported SSFRM stage: {stage}")
        self.stage = stage
        self.sa = SpatialAttention(*stage_dims[stage])

    def forward(self, x1: torch.Tensor, x2: torch.Tensor):
        b, c1, h1, w1 = x1.size()
        _, c2, h2, w2 = x2.size()
        sem_refine_x2_list = []
        c1_group = c1 // self.groups1
        c2_group = c2 // self.groups1
        for i in range(self.groups1):
            x1_group = x1[:, i * c1_group:(i + 1) * c1_group, :, :]
            x2_group = x2[:, i * c2_group:(i + 1) * c2_group, :, :]
            gap1 = self.gap1(x1_group).view(b, c1_group, -1)
            gap2 = self.gap2(x2_group).view(b, c2_group, -1)
            mlp1 = self.Conv1(gap1)
            mlp2 = self.Conv2(gap2)
            sem_matrix = torch.bmm(mlp1, mlp2.transpose(1, 2))
            channel_weight = torch.softmax(torch.bmm(sem_matrix, mlp2), dim=1)
            channel_weight = channel_weight.view(b, c2_group, 1, 1)
            sem_refine_x2_list.append(x2_group * channel_weight)
        sem_refine_x2 = torch.cat(sem_refine_x2_list, dim=1)
        spa_refine_x2_list = []
        split_size_h1 = h1 // self.groups2
        split_size_w1 = w1 // self.groups2
        split_size_h2 = h2 // self.groups2
        split_size_w2 = w2 // self.groups2
        for i in range(self.groups2):
            for j in range(self.groups2):
                x1_group = x1[:, :, i * split_size_h1:(i + 1) * split_size_h1, j * split_size_w1:(j + 1) * split_size_w1]
                x2_group = x2[:, :, i * split_size_h2:(i + 1) * split_size_h2, j * split_size_w2:(j + 1) * split_size_w2]
                pos1 = self.conv1(x1_group).view(b, 1, -1)
                pos2 = self.conv2(x2_group).view(b, 1, -1)
                spa_refine_x2_list.append(self.sa(pos1, pos2))
        spa_refine_x2 = torch.cat(spa_refine_x2_list, dim=2).view(b, 1, h2, w2)
        return self.convbnrelu(sem_refine_x2 + spa_refine_x2)
