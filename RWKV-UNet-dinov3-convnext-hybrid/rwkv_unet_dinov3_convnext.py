from pathlib import Path
from typing import Optional

import os
import torch
import torch.nn as nn

from paths import ensure_project_paths

RWKV_ROOT, _ = ensure_project_paths()

from ccm.ccm import CCMix
from dinov3.hub.backbones import Weights, dinov3_convnext_base, dinov3_convnext_large, dinov3_convnext_small, dinov3_convnext_tiny

_original_cwd = os.getcwd()
os.chdir(str(RWKV_ROOT))
try:
    from rwkv_unet import GLSP, RWKV_UNet_encoder_B, UpBlock
finally:
    os.chdir(_original_cwd)


def _resolve_dino_weights(weights: Optional[str]):
    if weights is None or weights == "":
        return Weights.LVD1689M
    if weights in Weights.__members__:
        return Weights[weights]
    return weights


def _build_dino_convnext(arch: str, pretrained: bool, weights: Optional[str]):
    factories = {
        "tiny": dinov3_convnext_tiny,
        "small": dinov3_convnext_small,
        "base": dinov3_convnext_base,
        "large": dinov3_convnext_large,
    }
    if arch not in factories:
        raise ValueError(f"Unsupported dino_arch: {arch}")
    if pretrained:
        return factories[arch](pretrained=True, weights=_resolve_dino_weights(weights))
    return factories[arch](pretrained=False)


class DinoConvNeXtStage12(nn.Module):
    def __init__(self, arch: str = "tiny", pretrained: bool = True, weights: Optional[str] = None, freeze: bool = True):
        super().__init__()
        self.freeze = freeze
        self.backbone = _build_dino_convnext(arch=arch, pretrained=pretrained, weights=weights)
        stem_conv = self.backbone.downsample_layers[0][0]
        stem_conv.stride = (2, 2)
        stem_conv.padding = (1, 1)
        dims = self.backbone.embed_dims
        self.proj_stage1 = nn.Sequential(
            nn.Conv2d(dims[0], 48, kernel_size=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
        )
        self.proj_stage2 = nn.Sequential(
            nn.Conv2d(dims[1], 72, kernel_size=1, bias=False),
            nn.BatchNorm2d(72),
            nn.SiLU(inplace=True),
        )
        if self.freeze:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor):
        x = self.backbone.downsample_layers[0](x)
        x = self.backbone.stages[0](x)
        enc1 = self.proj_stage1(x)
        x = self.backbone.downsample_layers[1](x)
        x = self.backbone.stages[1](x)
        enc2 = self.proj_stage2(x)
        return enc1, enc2


class DinoConvNeXtEncoder(nn.Module):
    def __init__(self, arch: str = "tiny", pretrained: bool = True, weights: Optional[str] = None, freeze: bool = True):
        super().__init__()
        self.freeze = freeze
        self.backbone = _build_dino_convnext(arch=arch, pretrained=pretrained, weights=weights)
        stem_conv = self.backbone.downsample_layers[0][0]
        stem_conv.stride = (2, 2)
        stem_conv.padding = (1, 1)
        self.embed_dims = list(self.backbone.embed_dims)
        if self.freeze:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor):
        features = []
        for idx in range(4):
            x = self.backbone.downsample_layers[idx](x)
            x = self.backbone.stages[idx](x)
            features.append(x)
        return features


class GLSPUpBlock(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, exp_ratio: float = 1.0, dw_ks: int = 9, attn_s: bool = True):
        super().__init__()
        self.block = GLSP(
            dim_in,
            dim_out,
            norm_in=True,
            has_skip=False,
            exp_ratio=exp_ratio,
            norm_layer="bn_2d",
            act_layer="relu",
            dw_ks=dw_ks,
            stride=1,
            dilation=1,
            se_ratio=0.0,
            attn_s=attn_s,
            drop_path=0.0,
            drop=0.0,
        )
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear")

    def forward(self, x: torch.Tensor):
        x = self.block(x)
        x = self.upsample(x)
        return x


class RWKV_UNet_DINOConvNeXt(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        img_size: int = 512,
        dino_arch: str = "tiny",
        dino_pretrained: bool = True,
        dino_weights: Optional[str] = None,
        freeze_dino: bool = True,
        rwkv_pretrained_path: Optional[str] = None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.img_size = img_size
        self.dino_stage12 = DinoConvNeXtStage12(
            arch=dino_arch,
            pretrained=dino_pretrained,
            weights=dino_weights,
            freeze=freeze_dino,
        )
        base_encoder = RWKV_UNet_encoder_B(img_size=img_size)
        self.stage3 = base_encoder.stage3
        self.stage4 = base_encoder.stage4
        self.embed_dims = [48, 72, 144, 240]
        self.ccm = CCMix([self.embed_dims[2], self.embed_dims[1], self.embed_dims[0]], self.embed_dims[0], img_size // 2)
        self.decoder1 = UpBlock(self.embed_dims[3], self.embed_dims[2], norm_in=False, has_skip=False, exp_ratio=1.0, dw_ks=9, stride=1, dilation=1, se_ratio=0.0, drop_path=0.0, drop=0.0)
        self.decoder2 = UpBlock(self.embed_dims[2] * 2, self.embed_dims[1], norm_in=False, has_skip=False, exp_ratio=1.0, dw_ks=9, stride=1, dilation=1, se_ratio=0.0, drop_path=0.0, drop=0.0)
        self.decoder3 = UpBlock(self.embed_dims[1] * 2, self.embed_dims[0], norm_in=False, has_skip=False, exp_ratio=1.0, dw_ks=9, stride=1, dilation=1, se_ratio=0.0, drop_path=0.0, drop=0.0)
        self.decoder4 = UpBlock(self.embed_dims[0] * 2, 24, norm_in=False, has_skip=False, exp_ratio=1.0, dw_ks=9, stride=1, dilation=1, se_ratio=0.0, drop_path=0.0, drop=0.0)
        self.final_conv = nn.Conv2d(24, num_classes, kernel_size=1)
        if rwkv_pretrained_path:
            self.load_rwkv_checkpoint(rwkv_pretrained_path)

    def load_rwkv_checkpoint(self, checkpoint_path: str):
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(state_dict, dict) and "state_dict" in state_dict and isinstance(state_dict["state_dict"], dict):
            state_dict = state_dict["state_dict"]
        remapped_state = {}
        for key, value in state_dict.items():
            if key.startswith("module."):
                key = key[len("module."):]
            if key.startswith("encoder.stage3.") or key.startswith("encoder.stage4."):
                remapped_state[key[len("encoder."):]] = value
            elif key.startswith("ccm.") or key.startswith("decoder") or key.startswith("final_conv."):
                remapped_state[key] = value
        self.load_state_dict(remapped_state, strict=False)

    def forward(self, x: torch.Tensor):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        elif x.shape[1] != 3:
            raise ValueError(f"RWKV_UNet_DINOConvNeXt expects 1 or 3 input channels, got {x.shape[1]}")
        enc1, enc2 = self.dino_stage12(x)
        x = enc2
        for blk in self.stage3:
            x = blk(x)
        enc3 = x
        for blk in self.stage4:
            x = blk(x)
        enc3, enc2, enc1 = self.ccm([enc3, enc2, enc1])
        dec3 = self.decoder1(x)
        dec2 = self.decoder2(torch.cat([dec3, enc3], dim=1))
        dec1 = self.decoder3(torch.cat([dec2, enc2], dim=1))
        dec0 = self.decoder4(torch.cat([dec1, enc1], dim=1))
        return self.final_conv(dec0)


class DINOConvNeXt_GLSP(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        img_size: int = 512,
        dino_arch: str = "tiny",
        dino_pretrained: bool = True,
        dino_weights: Optional[str] = None,
        freeze_dino: bool = True,
        rwkv_pretrained_path: Optional[str] = None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.img_size = img_size
        self.dino_encoder = DinoConvNeXtEncoder(
            arch=dino_arch,
            pretrained=dino_pretrained,
            weights=dino_weights,
            freeze=freeze_dino,
        )
        self.embed_dims = self.dino_encoder.embed_dims
        self.decoder_out_dim = max(self.embed_dims[0] // 2, 24)
        self.decoder1 = GLSPUpBlock(self.embed_dims[3], self.embed_dims[2], exp_ratio=1.0, dw_ks=9, attn_s=True)
        self.decoder2 = GLSPUpBlock(self.embed_dims[2] * 2, self.embed_dims[1], exp_ratio=1.0, dw_ks=9, attn_s=True)
        self.decoder3 = GLSPUpBlock(self.embed_dims[1] * 2, self.embed_dims[0], exp_ratio=1.0, dw_ks=9, attn_s=False)
        self.decoder4 = GLSPUpBlock(self.embed_dims[0] * 2, self.decoder_out_dim, exp_ratio=1.0, dw_ks=9, attn_s=False)
        self.final_conv = nn.Conv2d(self.decoder_out_dim, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        elif x.shape[1] != 3:
            raise ValueError(f"DINOConvNeXt_GLSP expects 1 or 3 input channels, got {x.shape[1]}")
        enc1, enc2, enc3, x = self.dino_encoder(x)
        dec3 = self.decoder1(x)
        dec2 = self.decoder2(torch.cat([dec3, enc3], dim=1))
        dec1 = self.decoder3(torch.cat([dec2, enc2], dim=1))
        dec0 = self.decoder4(torch.cat([dec1, enc1], dim=1))
        return self.final_conv(dec0)


def build_segmentation_model(
    model_variant: str = "hybrid_rwkv",
    in_channels: int = 3,
    num_classes: int = 2,
    img_size: int = 512,
    dino_arch: str = "tiny",
    dino_pretrained: bool = True,
    dino_weights: Optional[str] = None,
    freeze_dino: bool = True,
    rwkv_pretrained_path: Optional[str] = None,
):
    if model_variant == "unet":
        from unet_baseline import UNetBaseline

        return UNetBaseline(in_channels=in_channels, num_classes=num_classes)
    if model_variant == "full_dino_glsp_ssfrm_skip":
        from rwkv_unet_dinov3_convnext_full_ssfrm import DINOConvNeXt_GLSP_SSFRMSkip

        return DINOConvNeXt_GLSP_SSFRMSkip(
            in_channels=in_channels,
            num_classes=num_classes,
            img_size=img_size,
            dino_arch=dino_arch,
            dino_pretrained=dino_pretrained,
            dino_weights=dino_weights,
            freeze_dino=freeze_dino,
            rwkv_pretrained_path=rwkv_pretrained_path,
        )
    if model_variant == "full_dino_glsp_psaa_skip":
        from rwkv_unet_dinov3_convnext_full_psaa import DINOConvNeXt_GLSP_PSAASkip

        return DINOConvNeXt_GLSP_PSAASkip(
            in_channels=in_channels,
            num_classes=num_classes,
            img_size=img_size,
            dino_arch=dino_arch,
            dino_pretrained=dino_pretrained,
            dino_weights=dino_weights,
            freeze_dino=freeze_dino,
            rwkv_pretrained_path=rwkv_pretrained_path,
        )
    if model_variant == "hybrid_dgpsaa_skip":
        from rwkv_unet_dinov3_convnext_dgpsaa import RWKV_UNet_DINOConvNeXt_DGPSAASkip

        return RWKV_UNet_DINOConvNeXt_DGPSAASkip(
            in_channels=in_channels,
            num_classes=num_classes,
            img_size=img_size,
            dino_arch=dino_arch,
            dino_pretrained=dino_pretrained,
            dino_weights=dino_weights,
            freeze_dino=freeze_dino,
            rwkv_pretrained_path=rwkv_pretrained_path,
        )
    if model_variant == "hybrid_psaa_ckconv_d123_skip":
        from rwkv_unet_dinov3_convnext_psaa_ckconv import RWKV_UNet_DINOConvNeXt_PSAACKConvD123Skip

        return RWKV_UNet_DINOConvNeXt_PSAACKConvD123Skip(
            in_channels=in_channels,
            num_classes=num_classes,
            img_size=img_size,
            dino_arch=dino_arch,
            dino_pretrained=dino_pretrained,
            dino_weights=dino_weights,
            freeze_dino=freeze_dino,
            rwkv_pretrained_path=rwkv_pretrained_path,
        )
    if model_variant == "hybrid_psaa_pconv_parallel_skip":
        from rwkv_unet_dinov3_convnext_psaa_pconv import RWKV_UNet_DINOConvNeXt_PSAAPConvParallelSkip

        return RWKV_UNet_DINOConvNeXt_PSAAPConvParallelSkip(
            in_channels=in_channels,
            num_classes=num_classes,
            img_size=img_size,
            dino_arch=dino_arch,
            dino_pretrained=dino_pretrained,
            dino_weights=dino_weights,
            freeze_dino=freeze_dino,
            rwkv_pretrained_path=rwkv_pretrained_path,
        )
    if model_variant == "hybrid_psaa_skip_edgeflow_decoder":
        from rwkv_unet_dinov3_convnext_psaa_edgeflow import RWKV_UNet_DINOConvNeXt_PSAAEdgeFlowDecoder

        return RWKV_UNet_DINOConvNeXt_PSAAEdgeFlowDecoder(
            in_channels=in_channels,
            num_classes=num_classes,
            img_size=img_size,
            dino_arch=dino_arch,
            dino_pretrained=dino_pretrained,
            dino_weights=dino_weights,
            freeze_dino=freeze_dino,
            rwkv_pretrained_path=rwkv_pretrained_path,
        )
    if model_variant == "hybrid_psaa_skip_dac_decoder":
        from rwkv_unet_dinov3_convnext_psaa_dac import RWKV_UNet_DINOConvNeXt_PSAADACDecoder

        return RWKV_UNet_DINOConvNeXt_PSAADACDecoder(
            in_channels=in_channels,
            num_classes=num_classes,
            img_size=img_size,
            dino_arch=dino_arch,
            dino_pretrained=dino_pretrained,
            dino_weights=dino_weights,
            freeze_dino=freeze_dino,
            rwkv_pretrained_path=rwkv_pretrained_path,
        )
    if model_variant == "hybrid_psaa_skip_decoder_dssa_full":
        from rwkv_unet_dinov3_convnext_psaa_dssa import RWKV_UNet_DINOConvNeXt_PSAADecoderDSSAFullSkip

        return RWKV_UNet_DINOConvNeXt_PSAADecoderDSSAFullSkip(
            in_channels=in_channels,
            num_classes=num_classes,
            img_size=img_size,
            dino_arch=dino_arch,
            dino_pretrained=dino_pretrained,
            dino_weights=dino_weights,
            freeze_dino=freeze_dino,
            rwkv_pretrained_path=rwkv_pretrained_path,
        )
    if model_variant == "hybrid_psaa_skip_decoder_dssa":
        from rwkv_unet_dinov3_convnext_psaa_dssa import RWKV_UNet_DINOConvNeXt_PSAADecoderDSSASkip

        return RWKV_UNet_DINOConvNeXt_PSAADecoderDSSASkip(
            in_channels=in_channels,
            num_classes=num_classes,
            img_size=img_size,
            dino_arch=dino_arch,
            dino_pretrained=dino_pretrained,
            dino_weights=dino_weights,
            freeze_dino=freeze_dino,
            rwkv_pretrained_path=rwkv_pretrained_path,
        )
    if model_variant == "hybrid_psaa_skip":
        from rwkv_unet_dinov3_convnext_psaa import RWKV_UNet_DINOConvNeXt_PSAASkip

        return RWKV_UNet_DINOConvNeXt_PSAASkip(
            in_channels=in_channels,
            num_classes=num_classes,
            img_size=img_size,
            dino_arch=dino_arch,
            dino_pretrained=dino_pretrained,
            dino_weights=dino_weights,
            freeze_dino=freeze_dino,
            rwkv_pretrained_path=rwkv_pretrained_path,
        )
    if model_variant == "hybrid_psaa_ccmse_skip":
        from rwkv_unet_dinov3_convnext_psaa_ccmse import RWKV_UNet_DINOConvNeXt_PSAACCMSESkip

        return RWKV_UNet_DINOConvNeXt_PSAACCMSESkip(
            in_channels=in_channels,
            num_classes=num_classes,
            img_size=img_size,
            dino_arch=dino_arch,
            dino_pretrained=dino_pretrained,
            dino_weights=dino_weights,
            freeze_dino=freeze_dino,
            rwkv_pretrained_path=rwkv_pretrained_path,
        )
    if model_variant == "hybrid_psaa_ccmse_only_skip":
        from rwkv_unet_dinov3_convnext_psaa_ccmse import RWKV_UNet_DINOConvNeXt_PSAACCMSEOnlySkip

        return RWKV_UNet_DINOConvNeXt_PSAACCMSEOnlySkip(
            in_channels=in_channels,
            num_classes=num_classes,
            img_size=img_size,
            dino_arch=dino_arch,
            dino_pretrained=dino_pretrained,
            dino_weights=dino_weights,
            freeze_dino=freeze_dino,
            rwkv_pretrained_path=rwkv_pretrained_path,
        )
    if model_variant == "hybrid_rwkv":
        return RWKV_UNet_DINOConvNeXt(
            in_channels=in_channels,
            num_classes=num_classes,
            img_size=img_size,
            dino_arch=dino_arch,
            dino_pretrained=dino_pretrained,
            dino_weights=dino_weights,
            freeze_dino=freeze_dino,
            rwkv_pretrained_path=rwkv_pretrained_path,
        )
    if model_variant == "full_dino_glsp":
        return DINOConvNeXt_GLSP(
            in_channels=in_channels,
            num_classes=num_classes,
            img_size=img_size,
            dino_arch=dino_arch,
            dino_pretrained=dino_pretrained,
            dino_weights=dino_weights,
            freeze_dino=freeze_dino,
            rwkv_pretrained_path=rwkv_pretrained_path,
        )
    raise ValueError(f"Unsupported model_variant: {model_variant}")
