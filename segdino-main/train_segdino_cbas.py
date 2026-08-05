import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from scipy.ndimage import zoom
from skimage import transform
from torch.utils.data import DataLoader, Dataset
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from blocks import _make_scratch


CURRENT_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = CURRENT_DIR.parent
DEFAULT_DINOV3_DIR = WORKSPACE_DIR / "dinov3-main 2"


def poly_lr(base_lr: float, current_iter: int, max_iter: int, power: float = 0.9) -> float:
    return base_lr * (1.0 - float(current_iter) / float(max_iter)) ** power


def set_seed(seed: int, deterministic: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    if deterministic:
        cudnn.benchmark = False
        cudnn.deterministic = True
    else:
        cudnn.benchmark = True
        cudnn.deterministic = False


def random_rot_flip(image, label):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k, axes=(0, 1))
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label


def random_rotate(image, label):
    angle = np.random.randint(-30, 30)
    image = ndimage.rotate(image, angle, axes=(0, 1), order=1, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label


def random_brightness_contrast(image, label):
    brightness_factor = np.random.uniform(-0.2, 0.2)
    image = image * (1 + brightness_factor)
    contrast_factor = np.random.uniform(0.8, 1.2)
    image_mean = image.mean(axis=(0, 1), keepdims=True)
    image = (image - image_mean) * contrast_factor + image_mean
    image = np.clip(image, 0, 1)
    return image, label


def random_crop(image, label):
    x, y = image.shape[:2]
    crop_ratio = np.random.uniform(0.8, 1.0)
    crop_size = (max(1, int(x * crop_ratio)), max(1, int(y * crop_ratio)))
    x_start = np.random.randint(0, x - crop_size[0] + 1)
    y_start = np.random.randint(0, y - crop_size[1] + 1)
    image_crop = image[x_start:x_start + crop_size[0], y_start:y_start + crop_size[1], :]
    label_crop = label[x_start:x_start + crop_size[0], y_start:y_start + crop_size[1]]
    image = transform.resize(image_crop, (x, y, image.shape[2]), order=1, preserve_range=True)
    label = transform.resize(label_crop, (x, y), order=0, preserve_range=True)
    return image, label


class RandomGenerator:
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample["image"], sample["label"]
        if random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        if random.random() > 0.7:
            image, label = random_rotate(image, label)
        if random.random() > 0.7:
            image, label = random_brightness_contrast(image, label)
        if random.random() > 0.7:
            image, label = random_crop(image, label)
        x, y = image.shape[:2]
        if x != self.output_size[0] or y != self.output_size[1]:
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y, 1), order=1)
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        image = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)).astype(np.float32))
        label = torch.from_numpy(np.ascontiguousarray(label).astype(np.uint8))
        return {"image": image, "label": label}


class CBASDataset(Dataset):
    def __init__(self, base_dir: str, split: str, img_size: int, transform_fn: Optional[RandomGenerator] = None):
        self.base_dir = base_dir
        self.split = split
        self.transform_fn = transform_fn
        subset = "Train" if "train" in split.lower() else "Test"
        self.image_dir = os.path.join(base_dir, subset, "Images")
        self.mask_dir = os.path.join(base_dir, subset, "Masks")
        image_files = sorted(name for name in os.listdir(self.image_dir) if name.lower().endswith(".png"))
        mask_files = {os.path.splitext(name)[0] for name in os.listdir(self.mask_dir) if name.lower().endswith(".png")}
        self.sample_list = [os.path.splitext(name)[0] for name in image_files if os.path.splitext(name)[0] in mask_files]
        if not self.sample_list:
            raise RuntimeError(f"No image-mask pairs found in {base_dir}")
        self.img_size = img_size
        print(f"{split}: total {len(self.sample_list)} samples")

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        case_name = self.sample_list[idx]
        image_path = os.path.join(self.image_dir, case_name + ".png")
        mask_path = os.path.join(self.mask_dir, case_name + ".png")
        image = np.array(Image.open(image_path).convert("RGB"), dtype=np.float32) / 255.0
        label = np.array(Image.open(mask_path).convert("L"), dtype=np.uint8)
        label = (label > 0).astype(np.uint8)
        sample = {"image": image, "label": label}
        if self.transform_fn is not None:
            sample = self.transform_fn(sample)
        else:
            if image.shape[0] != self.img_size or image.shape[1] != self.img_size:
                image = zoom(image, (self.img_size / image.shape[0], self.img_size / image.shape[1], 1), order=1)
                label = zoom(label, (self.img_size / label.shape[0], self.img_size / label.shape[1]), order=0)
            sample["image"] = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)).astype(np.float32))
            sample["label"] = torch.from_numpy(np.ascontiguousarray(label).astype(np.uint8))
        sample["case_name"] = case_name
        return sample


class DiceLoss(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            tensor_list.append((input_tensor == i).unsqueeze(1))
        return torch.cat(tensor_list, dim=1).float()

    @staticmethod
    def _dice_loss(score, target):
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        return 1 - (2 * intersect + smooth) / (z_sum + y_sum + smooth)

    def forward(self, inputs, target, weight=None, softmax=False):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        assert inputs.size() == target.size(), f"predict {inputs.size()} & target {target.size()} shape do not match"
        loss = 0.0
        for i in range(self.n_classes):
            loss += self._dice_loss(inputs[:, i], target[:, i]) * weight[i]
        return loss / self.n_classes


class ConvNeXtDPTHead(nn.Module):
    def __init__(self, nclass: int, in_channels, features: int = 128):
        super().__init__()
        self.scratch = _make_scratch(in_channels, features, groups=1, expand=False)
        self.output_conv = nn.Conv2d(features * 4, nclass, kernel_size=1, stride=1, padding=0)

    def forward(self, features):
        layer_1, layer_2, layer_3, layer_4 = features
        layer_1_rn = self.scratch.layer1_rn(layer_1)
        layer_2_rn = self.scratch.layer2_rn(layer_2)
        layer_3_rn = self.scratch.layer3_rn(layer_3)
        layer_4_rn = self.scratch.layer4_rn(layer_4)
        target_hw = layer_1_rn.shape[-2:]
        layer_2_up = F.interpolate(layer_2_rn, size=target_hw, mode="bilinear", align_corners=True)
        layer_3_up = F.interpolate(layer_3_rn, size=target_hw, mode="bilinear", align_corners=True)
        layer_4_up = F.interpolate(layer_4_rn, size=target_hw, mode="bilinear", align_corners=True)
        fused = torch.cat([layer_1_rn, layer_2_up, layer_3_up, layer_4_up], dim=1)
        return self.output_conv(fused)


def resolve_dino_weights(weights):
    from dinov3.hub.backbones import Weights

    if weights is None or weights == "":
        return Weights.LVD1689M
    if weights in Weights.__members__:
        return Weights[weights]
    return weights


class SegDINOConvNeXt(nn.Module):
    def __init__(
        self,
        num_classes: int,
        repo_dir: str,
        dino_arch: str = "tiny",
        dino_pretrained: bool = True,
        dino_weights: Optional[str] = None,
        freeze_dino: bool = True,
        decoder_features: int = 128,
    ):
        super().__init__()
        repo_dir = str(Path(repo_dir).expanduser().resolve())
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        from dinov3.hub.backbones import (
            dinov3_convnext_base,
            dinov3_convnext_large,
            dinov3_convnext_small,
            dinov3_convnext_tiny,
        )

        factories = {
            "tiny": dinov3_convnext_tiny,
            "small": dinov3_convnext_small,
            "base": dinov3_convnext_base,
            "large": dinov3_convnext_large,
        }
        if dino_arch not in factories:
            raise ValueError(f"Unsupported dino_arch: {dino_arch}")
        self.freeze_dino = freeze_dino
        if dino_pretrained:
            self.backbone = factories[dino_arch](pretrained=True, weights=resolve_dino_weights(dino_weights))
        else:
            self.backbone = factories[dino_arch](pretrained=False)

        # Match the existing CBAS DINO-ConvNeXt setup: keep early features at stride 2.
        stem_conv = self.backbone.downsample_layers[0][0]
        stem_conv.stride = (2, 2)
        stem_conv.padding = (1, 1)
        self.head = ConvNeXtDPTHead(num_classes, self.backbone.embed_dims, features=decoder_features)
        if self.freeze_dino:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_dino:
            self.backbone.eval()
        return self

    def _extract_features(self, x):
        features = []
        for idx in range(4):
            x = self.backbone.downsample_layers[idx](x)
            x = self.backbone.stages[idx](x)
            features.append(x)
        return features

    def forward(self, x):
        input_hw = x.shape[-2:]
        if self.freeze_dino:
            with torch.no_grad():
                features = self._extract_features(x)
        else:
            features = self._extract_features(x)
        out = self.head(features)
        return F.interpolate(out, size=input_hw, mode="bilinear", align_corners=True)


def fast_binary_metrics(pred, label):
    pred = pred.astype(bool)
    label = label.astype(bool)
    tp = np.logical_and(pred, label).sum()
    fp = np.logical_and(pred, np.logical_not(label)).sum()
    fn = np.logical_and(np.logical_not(pred), label).sum()
    tn = np.logical_and(np.logical_not(pred), np.logical_not(label)).sum()
    fg_iou = tp / (tp + fp + fn + 1e-10)
    bg_iou = tn / (tn + fp + fn + 1e-10)
    fg_dice = 2 * tp / (2 * tp + fp + fn + 1e-10)
    bg_dice = 2 * tn / (2 * tn + fp + fn + 1e-10)
    overall_acc = (tp + tn) / (tp + tn + fp + fn + 1e-10)
    fg_acc = tp / (tp + fn + 1e-10)
    bg_acc = tn / (tn + fp + 1e-10)
    return {
        "fg_iou": fg_iou,
        "bg_iou": bg_iou,
        "miou": (fg_iou + bg_iou) / 2,
        "fg_dice": fg_dice,
        "bg_dice": bg_dice,
        "mdice": (fg_dice + bg_dice) / 2,
        "overall_acc": overall_acc,
        "mean_class_acc": (fg_acc + bg_acc) / 2,
    }


@torch.no_grad()
def evaluate(model, val_loader, device):
    model.eval()
    totals = {key: 0.0 for key in ["fg_iou", "bg_iou", "miou", "fg_dice", "bg_dice", "mdice", "overall_acc", "mean_class_acc"]}
    for sample in tqdm(val_loader, desc="Validation", leave=False):
        image = sample["image"].to(device, non_blocking=True).float()
        label = sample["label"].to(device, non_blocking=True).long()
        logits = model(image)
        pred = torch.argmax(torch.softmax(logits, dim=1), dim=1)
        pred_np = pred.cpu().numpy()
        label_np = label.cpu().numpy()
        for batch_idx in range(pred_np.shape[0]):
            metrics = fast_binary_metrics(pred_np[batch_idx], label_np[batch_idx])
            for key, value in metrics.items():
                totals[key] += value
    count = len(val_loader.dataset)
    return {key: value / count for key, value in totals.items()}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_path", type=str, default=str(WORKSPACE_DIR / "CBAS"))
    parser.add_argument("--dataset", type=str, default="CBAS")
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--max_iterations", type=int, default=10000)
    parser.add_argument("--max_epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--base_lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--eta_min", type=float, default=1e-6)
    parser.add_argument("--poly_power", type=float, default=0.9)
    parser.add_argument("--img_size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--deterministic", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--dino_arch", type=str, default="tiny", choices=["tiny", "small", "base", "large"])
    parser.add_argument("--dino_pretrained", type=int, default=1)
    parser.add_argument("--dino_weights", type=str, default=None)
    parser.add_argument("--freeze_dino", type=int, default=1)
    parser.add_argument("--repo_dir", type=str, default=str(DEFAULT_DINOV3_DIR))
    parser.add_argument("--decoder_features", type=int, default=128)
    parser.add_argument("--experiment_name", type=str, default="segdino_cbas_convnext_tiny_10k_epo100_bs8_lr0.001_512_fzdino_dinopt")
    parser.add_argument("--save_interval", type=int, default=10)
    return parser.parse_args()


def main():
    args = parse_args()
    args.dino_pretrained = bool(args.dino_pretrained)
    args.freeze_dino = bool(args.freeze_dino)
    set_seed(args.seed, args.deterministic)

    output_dir = CURRENT_DIR / "runs" / args.experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / "log.txt"
    logging.basicConfig(
        filename=str(log_file),
        level=logging.INFO,
        format="[%(asctime)s.%(msecs)03d] %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    with (output_dir / "args.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    train_dataset = CBASDataset(
        base_dir=args.root_path,
        split="train",
        img_size=args.img_size,
        transform_fn=RandomGenerator(output_size=[args.img_size, args.img_size]),
    )
    val_dataset = CBASDataset(base_dir=args.root_path, split="test", img_size=args.img_size, transform_fn=None)

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
    )
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SegDINOConvNeXt(
        num_classes=args.num_classes,
        repo_dir=args.repo_dir,
        dino_arch=args.dino_arch,
        dino_pretrained=args.dino_pretrained,
        dino_weights=args.dino_weights,
        freeze_dino=args.freeze_dino,
        decoder_features=args.decoder_features,
    ).to(device)

    ce_loss = nn.CrossEntropyLoss()
    dice_loss = DiceLoss(args.num_classes)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.base_lr,
        weight_decay=args.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.max_iterations, eta_min=args.eta_min)

    iter_num = 0
    best_miou = -1.0
    best_epoch = -1
    logging.info("%d iterations per epoch. %d max iterations.", len(train_loader), args.max_iterations)
    logging.info("output_dir: %s", output_dir)

    for epoch_num in tqdm(range(args.max_epochs), ncols=70):
        model.train()
        for sampled_batch in train_loader:
            image_batch = sampled_batch["image"].to(device, non_blocking=True).float()
            label_batch = sampled_batch["label"].to(device, non_blocking=True).long()
            outputs = model(image_batch)
            loss_ce = ce_loss(outputs, label_batch)
            loss_dice = dice_loss(outputs, label_batch, softmax=True)
            loss = 0.5 * loss_ce + 0.5 * loss_dice

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            iter_num += 1
            lr_ = scheduler.get_last_lr()[0]

            logging.info(
                "iteration %d: loss=%.6f, loss_ce=%.6f, loss_dice=%.6f, lr=%.8f",
                iter_num,
                loss.item(),
                loss_ce.item(),
                loss_dice.item(),
                lr_,
            )

        metrics = evaluate(model, val_loader, device)
        logging.info(
            "epoch %d validation: mIoU=%.6f, Overall Acc=%.6f, Mean Class Acc=%.6f, mDice=%.6f, BG IoU=%.6f, FG IoU=%.6f",
            epoch_num,
            metrics["miou"],
            metrics["overall_acc"],
            metrics["mean_class_acc"],
            metrics["mdice"],
            metrics["bg_iou"],
            metrics["fg_iou"],
        )

        last_path = output_dir / "last_model.pth"
        torch.save(model.state_dict(), last_path)
        if metrics["miou"] > best_miou:
            best_miou = metrics["miou"]
            best_epoch = epoch_num
            best_path = output_dir / "best_model.pth"
            torch.save(model.state_dict(), best_path)
            logging.info("save best model to %s with mIoU %.6f", best_path, best_miou)

        if (epoch_num + 1) % args.save_interval == 0 or epoch_num == args.max_epochs - 1:
            epoch_path = output_dir / f"epoch_{epoch_num}.pth"
            torch.save(model.state_dict(), epoch_path)
            logging.info("save model to %s", epoch_path)

    result_file = output_dir / "summary.txt"
    with result_file.open("w", encoding="utf-8") as f:
        f.write(f"experiment_name: {args.experiment_name}\n")
        f.write(f"best_epoch: {best_epoch}\n")
        f.write(f"best_miou: {best_miou:.6f}\n")
        f.write(f"output_dir: {output_dir}\n")
        f.write(f"log_file: {log_file}\n")
    logging.info("training finished. best_epoch=%d, best_miou=%.6f", best_epoch, best_miou)
    logging.info("summary saved to %s", result_file)


if __name__ == "__main__":
    main()
