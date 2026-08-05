"""Train SAM2-UNet on CBAS with the same schedule as the user's hybrid CBAS run.

Settings:
  max_epochs=100, batch_size=8, lr=0.001, AdamW weight_decay=0.001,
  CosineAnnealingLR(T_max=10000, eta_min=1e-6), img_size=512, seed=1234,
  stop by max_epochs (not max_iterations).
"""
import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm
from PIL import Image

CURRENT_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = CURRENT_DIR.parent
sys.path.insert(0, str(CURRENT_DIR))

from dataset import (
    Normalize,
    RandomHorizontalFlip,
    RandomVerticalFlip,
    Resize,
    ToTensor,
)
from SAM2UNet import SAM2UNet


def set_seed(seed: int, deterministic: int = 1):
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


def structure_loss(pred, mask):
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction="none")
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))
    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    return (wbce + wiou).mean()


class CBASPairedDataset(Dataset):
    """Paired image/mask loader for CBAS (Train/Images) and EU_BA (train/images)."""

    def __init__(self, base_dir: str, split: str, size: int):
        base = Path(base_dir)
        subset_candidates = ["Train", "train"] if "train" in split.lower() else ["Test", "test"]
        image_candidates = []
        mask_candidates = []
        for subset in subset_candidates:
            image_candidates.extend([base / subset / "Images", base / subset / "images"])
            mask_candidates.extend([base / subset / "Masks", base / subset / "masks"])
        image_root = next((p for p in image_candidates if p.is_dir()), image_candidates[0])
        mask_root = next((p for p in mask_candidates if p.is_dir()), mask_candidates[0])
        image_files = sorted([p for p in image_root.iterdir() if p.suffix.lower() == ".png"])
        mask_names = {p.stem for p in mask_root.iterdir() if p.suffix.lower() == ".png"}
        self.pairs = [(p, mask_root / f"{p.stem}.png") for p in image_files if p.stem in mask_names]
        if not self.pairs:
            raise RuntimeError(f"No image-mask pairs found under {base_dir}")
        if "train" in split.lower():
            self.transform = transforms.Compose(
                [
                    Resize((size, size)),
                    RandomHorizontalFlip(p=0.5),
                    RandomVerticalFlip(p=0.5),
                    ToTensor(),
                    Normalize(),
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    Resize((size, size)),
                    ToTensor(),
                    Normalize(),
                ]
            )
        print(f"{split}: total {len(self.pairs)} samples")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        image_path, mask_path = self.pairs[idx]
        with open(image_path, "rb") as f:
            image = Image.open(f).convert("RGB")
        with open(mask_path, "rb") as f:
            label = Image.open(f).convert("L")
        data = self.transform({"image": image, "label": label})
        # Binarize label to {0,1} float for structure loss.
        data["label"] = (data["label"] > 0.5).float()
        data["case_name"] = image_path.stem
        return data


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
    totals = {
        key: 0.0
        for key in [
            "fg_iou",
            "bg_iou",
            "miou",
            "fg_dice",
            "bg_dice",
            "mdice",
            "overall_acc",
            "mean_class_acc",
        ]
    }
    for sample in tqdm(val_loader, desc="Validation", leave=False):
        image = sample["image"].to(device, non_blocking=True).float()
        label = sample["label"].to(device, non_blocking=True).float()
        logits, _, _ = model(image)
        pred = (torch.sigmoid(logits) > 0.5).float()
        pred_np = pred.squeeze(1).cpu().numpy()
        label_np = label.squeeze(1).cpu().numpy()
        for batch_idx in range(pred_np.shape[0]):
            metrics = fast_binary_metrics(pred_np[batch_idx], label_np[batch_idx])
            for key, value in metrics.items():
                totals[key] += value
    count = len(val_loader.dataset)
    return {key: value / count for key, value in totals.items()}


def parse_args():
    parser = argparse.ArgumentParser("SAM2-UNet CBAS")
    parser.add_argument("--root_path", type=str, default=str(WORKSPACE_DIR / "CBAS"))
    parser.add_argument("--hiera_path", type=str, default=str(WORKSPACE_DIR / "sam2_hiera_tiny.pt"))
    parser.add_argument("--model_cfg", type=str, default="sam2_hiera_t.yaml")
    parser.add_argument("--max_iterations", type=int, default=10000)
    parser.add_argument("--max_epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--base_lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--eta_min", type=float, default=1e-6)
    parser.add_argument("--img_size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--deterministic", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument(
        "--experiment_name",
        type=str,
        default="sam2unet_cbas_hiera_tiny_10k_epo100_bs8_lr0.001_512",
    )
    parser.add_argument("--save_interval", type=int, default=100)
    parser.add_argument(
        "--stop_by_iterations",
        type=int,
        default=0,
        help="If 1, stop when iter_num reaches max_iterations (EU_BA hybrid style).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed, args.deterministic)
    os.chdir(CURRENT_DIR)

    if not os.path.isfile(args.hiera_path):
        raise FileNotFoundError(f"SAM2 checkpoint not found: {args.hiera_path}")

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

    train_dataset = CBASPairedDataset(args.root_path, "train", args.img_size)
    val_dataset = CBASPairedDataset(args.root_path, "test", args.img_size)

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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SAM2UNet(checkpoint_path=args.hiera_path, model_cfg=args.model_cfg).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    logging.info("trainable params: %d / %d", n_trainable, n_total)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.base_lr,
        weight_decay=args.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.max_iterations, eta_min=args.eta_min)

    iter_num = 0
    best_miou = -1.0
    best_epoch = -1
    stop_training = False
    logging.info("%d iterations per epoch. %d max iterations.", len(train_loader), args.max_iterations)
    logging.info("%d val iterations per epoch", len(val_loader))
    logging.info("output_dir: %s", output_dir)

    for epoch_num in tqdm(range(args.max_epochs), ncols=70):
        model.train()
        # Keep frozen encoder in eval mode; adapters/decoder stay trainable.
        model.encoder.eval()
        for sampled_batch in train_loader:
            image_batch = sampled_batch["image"].to(device, non_blocking=True).float()
            label_batch = sampled_batch["label"].to(device, non_blocking=True).float()
            pred0, pred1, pred2 = model(image_batch)
            loss0 = structure_loss(pred0, label_batch)
            loss1 = structure_loss(pred1, label_batch)
            loss2 = structure_loss(pred2, label_batch)
            loss = loss0 + loss1 + loss2

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            iter_num += 1
            lr_ = scheduler.get_last_lr()[0]
            logging.info(
                "iteration %d: loss=%.6f, loss0=%.6f, loss1=%.6f, loss2=%.6f, lr=%.8f",
                iter_num,
                loss.item(),
                loss0.item(),
                loss1.item(),
                loss2.item(),
                lr_,
            )
            if args.stop_by_iterations and iter_num >= args.max_iterations:
                stop_training = True
                break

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

        if (epoch_num + 1) % args.save_interval == 0 or epoch_num == args.max_epochs - 1 or stop_training:
            epoch_path = output_dir / f"epoch_{epoch_num}.pth"
            torch.save(model.state_dict(), epoch_path)
            logging.info("save model to %s", epoch_path)

        if stop_training:
            break

    result_file = output_dir / "summary.txt"
    with result_file.open("w", encoding="utf-8") as f:
        f.write(f"experiment_name: {args.experiment_name}\n")
        f.write(f"best_epoch: {best_epoch}\n")
        f.write(f"best_miou: {best_miou:.6f}\n")
        f.write(f"output_dir: {output_dir}\n")
        f.write(f"log_file: {log_file}\n")
        f.write(f"hiera_path: {args.hiera_path}\n")
        f.write(f"model_cfg: {args.model_cfg}\n")
    logging.info("training finished. best_epoch=%d, best_miou=%.6f", best_epoch, best_miou)
    logging.info("summary saved to %s", result_file)


if __name__ == "__main__":
    main()
