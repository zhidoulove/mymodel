from typing import Optional

from pconv import ParallelPConvLocal
from rwkv_unet_dinov3_convnext_psaa import RWKV_UNet_DINOConvNeXt_PSAASkip


class RWKV_UNet_DINOConvNeXt_PSAAPConvParallelSkip(RWKV_UNet_DINOConvNeXt_PSAASkip):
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
        self.decoder1.conv_local = ParallelPConvLocal(self.decoder1.conv_local, self.embed_dims[3], kernel_size=3, max_scale=0.1)
        self.decoder2.conv_local = ParallelPConvLocal(self.decoder2.conv_local, self.embed_dims[2] * 2, kernel_size=3, max_scale=0.1)
        self.decoder3.conv_local = ParallelPConvLocal(self.decoder3.conv_local, self.embed_dims[1] * 2, kernel_size=3, max_scale=0.1)
