from typing import Optional

import torch

from rwkv_unet_dinov3_convnext import DINOConvNeXt_GLSP
from ssfrm import Relation_Refine


class DINOConvNeXt_GLSP_SSFRMSkip(DINOConvNeXt_GLSP):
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
        self.ssfrm3 = Relation_Refine(self.embed_dims[3], self.embed_dims[2], stage=4)
        self.ssfrm2 = Relation_Refine(self.embed_dims[2], self.embed_dims[1], stage=3)
        self.ssfrm1 = Relation_Refine(self.embed_dims[1], self.embed_dims[0], stage=2)

    def forward(self, x: torch.Tensor):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        elif x.shape[1] != 3:
            raise ValueError(f"DINOConvNeXt_GLSP_SSFRMSkip expects 1 or 3 input channels, got {x.shape[1]}")
        enc1, enc2, enc3, x = self.dino_encoder(x)
        enc3 = self.ssfrm3(x, enc3)
        dec3 = self.decoder1(x)
        enc2 = self.ssfrm2(dec3, enc2)
        dec2 = self.decoder2(torch.cat([dec3, enc3], dim=1))
        enc1 = self.ssfrm1(dec2, enc1)
        dec1 = self.decoder3(torch.cat([dec2, enc2], dim=1))
        dec0 = self.decoder4(torch.cat([dec1, enc1], dim=1))
        return self.final_conv(dec0)
