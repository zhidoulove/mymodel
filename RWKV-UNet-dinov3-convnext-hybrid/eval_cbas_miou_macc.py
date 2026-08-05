import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_DIR = Path(__file__).resolve().parent
ROOT_DIR = PROJECT_DIR.parent
for p in [PROJECT_DIR, ROOT_DIR / "RWKV-UNet-main", ROOT_DIR / "dinov3-main 2"]:
    if str(p) not in sys.path:
        sys.path.append(str(p))

from paths import build_snapshot_path, ensure_project_paths

ensure_project_paths()

from datasets.dataset_cbas import CBAS_dataset
from rwkv_unet_dinov3_convnext import build_segmentation_model


def set_seed(seed: int, deterministic: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    if deterministic:
        cudnn.benchmark = False
        cudnn.deterministic = True


def fast_hist(label_true, label_pred, n_class):
    mask = (label_true >= 0) & (label_true < n_class)
    hist = np.bincount(
        n_class * label_true[mask].astype(int) + label_pred[mask],
        minlength=n_class ** 2,
    ).reshape(n_class, n_class)
    return hist


def compute_metrics(hist):
    eps = 1e-8
    inter = np.diag(hist)
    gt = hist.sum(axis=1)
    pred = hist.sum(axis=0)
    iou = inter / (gt + pred - inter + eps)
    acc = inter / (gt + eps)
    miou = float(np.nanmean(iou))
    macc = float(np.nanmean(acc))
    dice = (2 * inter) / (gt + pred + eps)
    mdice = float(np.nanmean(dice))
    return miou, macc, mdice, iou, acc, dice


def evaluate(args):
    set_seed(args.seed, args.deterministic)

    dataset = CBAS_dataset(base_dir=args.volume_path, split="test_vol")
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers)

    net = build_segmentation_model(
        model_variant=args.model_variant,
        in_channels=args.in_channels,
        img_size=args.img_size,
        num_classes=args.num_classes,
        dino_arch=args.dino_arch,
        dino_pretrained=args.dino_pretrained,
        dino_weights=args.dino_weights,
        freeze_dino=args.freeze_dino,
        rwkv_pretrained_path=args.rwkv_pretrained_path,
    ).cuda()

    state = torch.load(args.ckpt, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    missing, unexpected = net.load_state_dict(state, strict=False)
    print(f"Loaded checkpoint: {args.ckpt}")
    print(f"Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")

    net.eval()
    hist = np.zeros((args.num_classes, args.num_classes), dtype=np.int64)

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            image = batch["image"].cuda(non_blocking=True)
            label = batch["label"].numpy().astype(np.int64)
            logits = net(image)
            pred = torch.argmax(logits, dim=1).cpu().numpy().astype(np.int64)
            hist += fast_hist(label.reshape(-1), pred.reshape(-1), args.num_classes)

    miou, macc, mdice, iou, acc, dice = compute_metrics(hist)
    print("\nPer-class metrics:")
    for c in range(args.num_classes):
        print(
            f"class {c}: IoU={iou[c]:.6f}, Acc={acc[c]:.6f}, Dice={dice[c]:.6f}"
        )
    print("\nSummary:")
    print(f"mIoU: {miou:.6f}")
    print(f"mAcc: {macc:.6f}")
    print(f"mDice: {mdice:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--volume_path", type=str, default="../CBAS")
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--in_channels", type=int, default=3)
    parser.add_argument("--img_size", type=int, default=512)
    parser.add_argument("--model_variant", type=str, default="hybrid_psaa_pconv_parallel_skip")
    parser.add_argument("--dino_arch", type=str, default="tiny")
    parser.add_argument("--dino_pretrained", action="store_true", default=True)
    parser.add_argument("--dino_weights", type=str, default="/root/autodl-tmp/RWKV-UNet-dinov3-convnext-hybrid/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth")
    parser.add_argument("--freeze_dino", action="store_true", default=True)
    parser.add_argument("--rwkv_pretrained_path", type=str, default=None)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--deterministic", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()
    evaluate(args)
