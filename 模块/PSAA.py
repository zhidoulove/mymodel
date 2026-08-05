import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_wavelets import DWTForward  # 依赖pytorch_wavelets库，用于离散小波变换


class simam_imt(torch.nn.Module):
    """改进版SimAM无参数注意力：神经元能量计算模块
    对应结构图中"S"符号，计算每个神经元的重要性，无需额外参数
    核心思想：能量越低的神经元越不重要，能量越高的神经元越需要增强
    """

    def __init__(self, e_lambda=1e-4):
        super(simam_imt, self).__init__()
        self.activaton = nn.Sigmoid()
        self.e_lambda = e_lambda  # 防止除零的平滑项

    def __repr__(self):
        return f"{self.__class__.__name__}(lambda={self.e_lambda})"

    @staticmethod
    def get_module_name():
        return "simam"

    def forward(self, x):
        b, c, h, w = x.size()
        n = w * h - 1  # 空间维度的神经元数量
        # 计算每个神经元与空间均值的平方差（能量）
        x_minus_mu_square = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        # 归一化能量得到注意力权重，范围[0,1]
        y = x_minus_mu_square / (4 * (x_minus_mu_square.sum(dim=[2, 3], keepdim=True) / n + self.e_lambda)) + 0.5
        return y


class Down_wt(nn.Module):
    """Haar小波下采样与高频分量融合模块
    对应结构图中WDE分支的"Wavelet Transform"部分
    提取图像的水平、垂直、对角线三个高频分量，用于细节增强
    """

    def __init__(self, in_ch):
        super(Down_wt, self).__init__()
        # 1级Haar小波变换，mode='zero'表示边界补零
        self.wt = DWTForward(J=1, mode='zero', wave='haar')
        # 1x1卷积将3个高频分量融合后的通道数映射回原通道的2倍
        self.conv_bn_relu = nn.Conv2d(in_ch, in_ch * 2, kernel_size=1, stride=1)

    def forward(self, x):
        size = x.shape[2:]  # 保存原特征图尺寸，用于后续上采样
        yL, yH = self.wt(x)  # yL:低频分量，yH:高频分量列表
        # 提取三个高频分量：HL(水平)、LH(垂直)、HH(对角线)
        y_HL = yH[0][:, :, 0, ::]
        y_LH = yH[0][:, :, 1, ::]
        y_HH = yH[0][:, :, 2, ::]
        # 逐元素相加融合三个高频分量，保留所有方向的细节信息
        x = y_HL + y_LH + y_HH
        # 上采样回原尺寸，保证与特征图空间维度一致
        x = F.interpolate(x, size=size, mode='nearest')
        x = self.conv_bn_relu(x)
        return x


class WDE(nn.Module):
    """Wavelet Dynamic Enhancer (小波动态增强器)
    对应结构图上方的WDE分支，专门用于增强特征的高频细节信息
    核心：用小波提取的高频分量生成动态注意力权重，自适应增强空间细节
    """

    def __init__(self, dim):
        super().__init__()
        # 两个3x3深度卷积，分别提取基础特征和注意力特征
        self.dwconv3x3 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.dwconv3x3_2 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.conv_0 = Down_wt(in_ch=dim)  # 小波高频提取模块
        self.act = nn.GELU()
        self.conv_1 = nn.Conv2d(dim * 2, dim, 1, 1, 0)  # 降维回原通道数

    def forward(self, x):
        v = self.dwconv3x3(x)  # 基础空间特征
        attn = self.dwconv3x3_2(x)  # 注意力特征
        # 提取注意力特征的高频分量，生成动态注意力权重
        attn = self.conv_0(attn)
        attn = self.act(attn)
        attn = self.conv_1(attn)
        attn = torch.tanh(attn)  # 权重范围[-1,1]，支持增强和抑制
        # 用高频注意力权重加权基础特征，实现动态细节增强
        res = attn.mul(v)
        return res


class CAA(nn.Module):
    """Context-Aware Amplifier (上下文感知放大器)
    对应结构图下方的CAA分支，融合局部神经元能量和全局上下文信息
    核心：同时捕捉局部细节重要性和全局语义上下文，自适应增强特征
    """

    def __init__(self, dim=36, scale=8):
        super(CAA, self).__init__()
        self.down_scale = scale  # 全局上下文的下采样比例，默认8倍
        # 1x1卷积将输入特征拆分为两个分支：y(小波增强)和x(上下文增强)
        self.conv1_0 = nn.Conv2d(dim, dim * 2, 1, 1, 0)
        self.conv1_1 = nn.Conv2d(dim, dim, 1, 1, 0)
        self.conv1_2 = nn.Conv2d(dim, dim, 1, 1, 0)
        # 可学习参数：自适应调整全局上下文和局部能量的权重
        self.alpha = nn.Parameter(torch.ones((1, dim, 1, 1)))
        self.belt = nn.Parameter(torch.zeros((1, dim, 1, 1)))
        self.gelu = nn.GELU()

        self.WDE = WDE(dim)  # 小波动态增强器
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)  # 全局上下文的深度卷积
        self.simam_imt = simam_imt()  # 局部神经元能量计算
        # 最终的SE通道注意力，进一步增强通道维度的特征
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // 4, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(dim // 4, dim, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, f):
        _, _, h, w = f.shape
        # 拆分输入为两个并行分支：y(小波增强)和x(上下文增强)
        y, x = self.conv1_0(f).chunk(2, dim=1)

        # -------------------------- 分支1：局部神经元能量增强 --------------------------
        e_t = self.simam_imt(x)  # 计算每个神经元的局部能量

        # -------------------------- 分支2：全局上下文增强 --------------------------
        # 下采样8倍，提取全局上下文特征
        e_l = F.adaptive_avg_pool2d(x, (h // self.down_scale, w // self.down_scale))
        e_l = self.dwconv(e_l)
        # 上采样回原尺寸，与局部能量特征融合
        e_l = F.interpolate(self.gelu(self.conv1_1(e_l * self.alpha)), size=(h, w), mode='nearest')

        # 自适应融合全局上下文和局部能量
        x_caa = e_l + e_t * self.belt
        x_l = x * x_caa  # 上下文加权后的特征

        # -------------------------- 小波动态增强分支 --------------------------
        y_d = self.WDE(y)

        # 融合上下文增强和小波增强的特征
        out = x_l + y_d
        # 最终的SE通道注意力增强
        out = self.ca(out) * out
        out = self.conv1_2(out)
        return out


class PSAA(nn.Module):
    """Parallel Self-Awareness Attention (并行自感知注意力) 核心模块
    整体架构：CAA上下文感知放大器 + 残差连接 + 双卷积融合输出
    输入输出维度可自由调整，即插即用，对应上方完整结构图
    """

    def __init__(self, in_dim, out_dim, scale):
        super(PSAA, self).__init__()
        self.LG_att = CAA(in_dim, scale)  # 局部-全局联合注意力
        # 3x3卷积提取局部空间特征
        self.Conv3 = nn.Sequential(
            nn.Conv2d(in_channels=in_dim, out_channels=out_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True),
        )
        # 1x1卷积提取通道特征，形成残差连接
        self.Conv1 = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, kernel_size=1),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        # 残差连接：原始特征 + 注意力增强特征
        x_f = x + self.LG_att(x)
        # 双卷积融合：3x3局部特征 + 1x1通道特征，提升特征多样性
        out = self.Conv3(x_f) + self.Conv1(x_f)
        return out


if __name__ == "__main__":
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    x = torch.randn(1, 64, 32, 32).to(device)
    model = PSAA(64, 64, 8).to(device)
    y = model(x)
    print("输入特征维度：", x.shape)
    print("输出特征维度：", y.shape)
