from typing import Optional

import torch

from dssa import DSSA
from rwkv_unet_dinov3_convnext_psaa import RWKV_UNet_DINOConvNeXt_PSAASkip


class RWKV_UNet_DINOConvNeXt_PSAADecoderDSSASkip(RWKV_UNet_DINOConvNeXt_PSAASkip):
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
        psaa_scale: int = 8,
    ):
        super().__init__(
            in_channels=in_channels,
            num_classes=num_classes,
            img_size=img_size,
            dino_arch=dino_arch,
            dino_pretrained=dino_pretrained,
            dino_weights=dino_weights,
            freeze_dino=freeze_dino,
            rwkv_pretrained_path=rwkv_pretrained_path,
            psaa_scale=psaa_scale,
        )
        self.decoder_dssa3 = DSSA(self.embed_dims[2])
        self.decoder_dssa2 = DSSA(self.embed_dims[1])
        self.decoder_dssa1 = DSSA(self.embed_dims[0])

    def forward(self, x: torch.Tensor):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        elif x.shape[1] != 3:
            raise ValueError(f"RWKV_UNet_DINOConvNeXt_PSAADecoderDSSASkip expects 1 or 3 input channels, got {x.shape[1]}")
        enc1, enc2 = self.dino_stage12(x)
        x = enc2
        for blk in self.stage3:
            x = blk(x)
        enc3 = x
        for blk in self.stage4:
            x = blk(x)
        enc3, enc2, enc1 = self.ccm([enc3, enc2, enc1])
        enc3 = self.skip_psaa3(enc3)
        enc2 = self.skip_psaa2(enc2)
        enc1 = self.skip_psaa1(enc1)
        dec3 = self.decoder_dssa3(self.decoder1(x))
        dec2 = self.decoder_dssa2(self.decoder2(torch.cat([dec3, enc3], dim=1)))
        dec1 = self.decoder_dssa1(self.decoder3(torch.cat([dec2, enc2], dim=1)))
        dec0 = self.decoder4(torch.cat([dec1, enc1], dim=1))
        return self.final_conv(dec0)


class RWKV_UNet_DINOConvNeXt_PSAADecoderDSSAD12Skip(RWKV_UNet_DINOConvNeXt_PSAASkip):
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
        psaa_scale: int = 8,
    ):
        super().__init__(
            in_channels=in_channels,
            num_classes=num_classes,
            img_size=img_size,
            dino_arch=dino_arch,
            dino_pretrained=dino_pretrained,
            dino_weights=dino_weights,
            freeze_dino=freeze_dino,
            rwkv_pretrained_path=rwkv_pretrained_path,
            psaa_scale=psaa_scale,
        )
        self.decoder_dssa3 = DSSA(self.embed_dims[2])
        self.decoder_dssa2 = DSSA(self.embed_dims[1])

    def forward(self, x: torch.Tensor):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        elif x.shape[1] != 3:
            raise ValueError(f"RWKV_UNet_DINOConvNeXt_PSAADecoderDSSAD12Skip expects 1 or 3 input channels, got {x.shape[1]}")
        enc1, enc2 = self.dino_stage12(x)
        x = enc2
        for blk in self.stage3:
            x = blk(x)
        enc3 = x
        for blk in self.stage4:
            x = blk(x)
        enc3, enc2, enc1 = self.ccm([enc3, enc2, enc1])
        enc3 = self.skip_psaa3(enc3)
        enc2 = self.skip_psaa2(enc2)
        enc1 = self.skip_psaa1(enc1)
        dec3 = self.decoder_dssa3(self.decoder1(x))
        dec2 = self.decoder_dssa2(self.decoder2(torch.cat([dec3, enc3], dim=1)))
        dec1 = self.decoder3(torch.cat([dec2, enc2], dim=1))
        dec0 = self.decoder4(torch.cat([dec1, enc1], dim=1))
        return self.final_conv(dec0)

class RWKV_UNet_DINOConvNeXt_PSAADecoderDSSAFullSkip(RWKV_UNet_DINOConvNeXt_PSAASkip):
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
        psaa_scale: int = 8,
    ):
        super().__init__(
            in_channels=in_channels,
            num_classes=num_classes,
            img_size=img_size,
            dino_arch=dino_arch,
            dino_pretrained=dino_pretrained,
            dino_weights=dino_weights,
            freeze_dino=freeze_dino,
            rwkv_pretrained_path=rwkv_pretrained_path,
            psaa_scale=psaa_scale,
        )
        self.decoder_dssa3 = DSSA(self.embed_dims[2])
        self.decoder_dssa2 = DSSA(self.embed_dims[1])
        self.decoder_dssa1 = DSSA(self.embed_dims[0])
        self.decoder_dssa0 = DSSA(24)

    def forward(self, x: torch.Tensor):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        elif x.shape[1] != 3:
            raise ValueError(f"RWKV_UNet_DINOConvNeXt_PSAADecoderDSSAFullSkip expects 1 or 3 input channels, got {x.shape[1]}")
        enc1, enc2 = self.dino_stage12(x)
        x = enc2
        for blk in self.stage3:
            x = blk(x)
        enc3 = x
        for blk in self.stage4:
            x = blk(x)
        enc3, enc2, enc1 = self.ccm([enc3, enc2, enc1])
        enc3 = self.skip_psaa3(enc3)
        enc2 = self.skip_psaa2(enc2)
        enc1 = self.skip_psaa1(enc1)
        dec3 = self.decoder_dssa3(self.decoder1(x))
        dec2 = self.decoder_dssa2(self.decoder2(torch.cat([dec3, enc3], dim=1)))
        dec1 = self.decoder_dssa1(self.decoder3(torch.cat([dec2, enc2], dim=1)))
        dec0 = self.decoder_dssa0(self.decoder4(torch.cat([dec1, enc1], dim=1)))
        return self.final_conv(dec0)

