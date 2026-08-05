from typing import Optional

import torch

from dgpsaa import DGPSAALite
from rwkv_unet_dinov3_convnext import RWKV_UNet_DINOConvNeXt


class RWKV_UNet_DINOConvNeXt_DGPSAASkip(RWKV_UNet_DINOConvNeXt):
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
        super().__init__(
            in_channels=in_channels,
            num_classes=num_classes,
            img_size=img_size,
            dino_arch=dino_arch,
            dino_pretrained=dino_pretrained,
            dino_weights=dino_weights,
            freeze_dino=freeze_dino,
            rwkv_pretrained_path=rwkv_pretrained_path,
        )
        self.skip_dgpsaa3 = DGPSAALite(self.embed_dims[2])
        self.skip_dgpsaa2 = DGPSAALite(self.embed_dims[1])
        self.skip_dgpsaa1 = DGPSAALite(self.embed_dims[0])

    def forward(self, x: torch.Tensor):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        elif x.shape[1] != 3:
            raise ValueError(f"RWKV_UNet_DINOConvNeXt_DGPSAASkip expects 1 or 3 input channels, got {x.shape[1]}")
        enc1, enc2 = self.dino_stage12(x)
        x = enc2
        for blk in self.stage3:
            x = blk(x)
        enc3 = x
        for blk in self.stage4:
            x = blk(x)
        enc3, enc2, enc1 = self.ccm([enc3, enc2, enc1])
        dec3 = self.decoder1(x)
        enc3 = self.skip_dgpsaa3(enc3, dec3)
        dec2 = self.decoder2(torch.cat([dec3, enc3], dim=1))
        enc2 = self.skip_dgpsaa2(enc2, dec2)
        dec1 = self.decoder3(torch.cat([dec2, enc2], dim=1))
        enc1 = self.skip_dgpsaa1(enc1, dec1)
        dec0 = self.decoder4(torch.cat([dec1, enc1], dim=1))
        return self.final_conv(dec0)
