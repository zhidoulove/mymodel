import os
import sys
from pathlib import Path


def ensure_compare_paths():
    current_dir = Path(__file__).resolve().parents[2]
    rwkv_main_dir = current_dir.parent / 'RWKV-UNet-main'
    dinov3_dir = current_dir.parent / 'dinov3'
    for path in [current_dir, rwkv_main_dir, dinov3_dir]:
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
    os.chdir(current_dir)


ensure_compare_paths()

from compare_experiments.models.traditional_unet import TraditionalUNet
from rwkv_unet_dinov3_convnext import build_segmentation_model


def build_compare_model(args):
    if args.model_variant == 'traditional_unet':
        return TraditionalUNet(
            in_channels=args.in_channels,
            num_classes=args.num_classes,
            base_channels=args.unet_base_channels,
        )

    return build_segmentation_model(
        model_variant=args.model_variant,
        in_channels=args.in_channels,
        img_size=args.img_size,
        num_classes=args.num_classes,
        dino_arch=args.dino_arch,
        dino_pretrained=args.dino_pretrained,
        dino_weights=args.dino_weights,
        freeze_dino=args.freeze_dino,
        rwkv_pretrained_path=args.rwkv_pretrained_path,
    )
