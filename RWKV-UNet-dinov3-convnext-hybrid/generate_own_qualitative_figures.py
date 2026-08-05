import argparse
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

PROJECT_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = PROJECT_DIR.parent
for path in [PROJECT_DIR, WORKSPACE_DIR / "RWKV-UNet-main", WORKSPACE_DIR / "dinov3-main 2"]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from datasets.dataset_cbas import CBAS_dataset
from rwkv_unet_dinov3_convnext import build_segmentation_model


DEFAULT_CKPTS = {
    "CBAS": PROJECT_DIR
    / "outputs/rwkvdinocnx_tiny_CBAS512/exp1_pretrain_10k_epo100_bs8_lr0.001_512_fzdino_dinopt_hybrid_psaa_ccmse_only_skip/best_model.pth",
    "EU_BA": PROJECT_DIR
    / "outputs/rwkvdinocnx_tiny_EU_BA512/exp1_pretrain_24k_epo100_bs8_lr0.001_512_fzdino_dinopt_hybrid_psaa_ccmse_only_skip_scratch_euba/best_model.pth",
}

DEFAULT_DATASETS = {
    "CBAS": WORKSPACE_DIR / "CBAS",
    "EU_BA": WORKSPACE_DIR / "EU_BA",
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model(ckpt_path: Path, device: torch.device):
    model = build_segmentation_model(
        model_variant="hybrid_psaa_ccmse_only_skip",
        in_channels=3,
        img_size=512,
        num_classes=2,
        dino_arch="tiny",
        dino_pretrained=True,
        dino_weights=None,
        freeze_dino=True,
        rwkv_pretrained_path=None,
    )
    state = torch.load(str(ckpt_path), map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"Loaded {ckpt_path}")
    print(f"Missing keys: {len(missing)}; unexpected keys: {len(unexpected)}")
    model.to(device)
    model.eval()
    return model


def mask_stats(dataset):
    stats = []
    for idx in range(len(dataset)):
        sample = dataset[idx]
        label = sample["label"].numpy().astype(np.uint8)
        fg_ratio = float(label.mean())
        if fg_ratio <= 0:
            continue
        stats.append((idx, sample["case_name"], fg_ratio))
    return stats


def select_cases(stats, max_cases: int):
    if len(stats) <= max_cases:
        return stats
    stats = sorted(stats, key=lambda item: item[2])
    quantiles = np.linspace(0.08, 0.92, max_cases)
    selected = []
    used = set()
    for q in quantiles:
        pos = int(round(q * (len(stats) - 1)))
        candidates = sorted(range(len(stats)), key=lambda i: abs(i - pos))
        for candidate in candidates:
            if candidate not in used:
                used.add(candidate)
                selected.append(stats[candidate])
                break
    return selected


def to_uint8_image(tensor: torch.Tensor):
    arr = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    arr = np.clip(arr, 0.0, 1.0)
    return (arr * 255).astype(np.uint8)


def make_overlay(image: np.ndarray, pred: np.ndarray, gt: np.ndarray):
    overlay = image.copy().astype(np.float32)
    pred_mask = pred.astype(bool)
    gt_mask = gt.astype(bool)
    tp = pred_mask & gt_mask
    fp = pred_mask & ~gt_mask
    fn = ~pred_mask & gt_mask

    overlay[tp] = 0.45 * overlay[tp] + 0.55 * np.array([255, 80, 40], dtype=np.float32)
    overlay[fp] = 0.35 * overlay[fp] + 0.65 * np.array([255, 210, 0], dtype=np.float32)
    overlay[fn] = 0.35 * overlay[fn] + 0.65 * np.array([0, 160, 255], dtype=np.float32)
    return np.clip(overlay, 0, 255).astype(np.uint8)


def save_case_figure(image, gt, pred, overlay, out_path, title):
    error = np.zeros((*gt.shape, 3), dtype=np.uint8)
    error[(pred == 1) & (gt == 1)] = [255, 80, 40]
    error[(pred == 1) & (gt == 0)] = [255, 210, 0]
    error[(pred == 0) & (gt == 1)] = [0, 160, 255]

    fig, axes = plt.subplots(1, 5, figsize=(16, 3.6), constrained_layout=True)
    panels = [
        ("Image", image),
        ("Ground Truth", gt, "gray"),
        ("Prediction", pred, "gray"),
        ("Overlay", overlay),
        ("Error Map", error),
    ]
    for ax, panel in zip(axes, panels):
        ax.set_title(panel[0], fontsize=10)
        if len(panel) == 3:
            ax.imshow(panel[1], cmap=panel[2], vmin=0, vmax=1)
        else:
            ax.imshow(panel[1])
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def save_summary_figure(rows, out_path, dataset_name):
    n_rows = len(rows)
    fig, axes = plt.subplots(n_rows, 4, figsize=(12, 3.1 * n_rows), constrained_layout=True)
    if n_rows == 1:
        axes = np.expand_dims(axes, 0)
    headers = ["Image", "Ground Truth", "Prediction", "Overlay"]
    for ax, header in zip(axes[0], headers):
        ax.set_title(header, fontsize=10)
    for row_idx, row in enumerate(rows):
        image, gt, pred, overlay, case_name = row
        values = [image, gt, pred, overlay]
        for col_idx, value in enumerate(values):
            ax = axes[row_idx, col_idx]
            if col_idx in (1, 2):
                ax.imshow(value, cmap="gray", vmin=0, vmax=1)
            else:
                ax.imshow(value)
            ax.axis("off")
            if col_idx == 0:
                ax.set_ylabel(case_name, fontsize=8)
    fig.suptitle(f"{dataset_name} qualitative prediction examples", fontsize=12)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def run_dataset(dataset_name: str, data_root: Path, ckpt_path: Path, out_root: Path, max_cases: int, device):
    dataset = CBAS_dataset(base_dir=str(data_root), split="test_vol", transform=None)
    stats = mask_stats(dataset)
    selected = select_cases(stats, max_cases)
    if not selected:
        raise RuntimeError(f"No foreground masks found for {dataset_name}")

    model = load_model(ckpt_path, device)
    out_dir = out_root / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    metadata = []
    with torch.no_grad():
        for idx, case_name, fg_ratio in selected:
            sample = dataset[idx]
            image_tensor = sample["image"].unsqueeze(0).to(device=device, dtype=torch.float32)
            gt = sample["label"].numpy().astype(np.uint8)
            logits = model(image_tensor)
            if logits.shape[-2:] != gt.shape:
                logits = F.interpolate(logits, size=gt.shape, mode="bilinear", align_corners=False)
            pred = torch.argmax(logits, dim=1).squeeze(0).detach().cpu().numpy().astype(np.uint8)
            image = to_uint8_image(sample["image"])
            overlay = make_overlay(image, pred, gt)

            case_safe = str(case_name).replace("/", "_")
            case_path = out_dir / f"{case_safe}.png"
            save_case_figure(
                image=image,
                gt=gt,
                pred=pred,
                overlay=overlay,
                out_path=case_path,
                title=f"{dataset_name} / {case_name} / burned ratio={fg_ratio:.3f}",
            )
            Image.fromarray((pred * 255).astype(np.uint8)).save(out_dir / f"{case_safe}_pred_mask.png")
            rows.append((image, gt, pred, overlay, str(case_name)))
            metadata.append(
                {
                    "dataset": dataset_name,
                    "case_name": str(case_name),
                    "index": int(idx),
                    "foreground_ratio": fg_ratio,
                    "figure": str(case_path),
                }
            )

    summary_path = out_dir / f"{dataset_name}_summary.png"
    save_summary_figure(rows, summary_path, dataset_name)
    with (out_dir / "selected_cases.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved {dataset_name} qualitative figures to {out_dir}")
    print(f"Summary figure: {summary_path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["CBAS", "EU_BA"], choices=["CBAS", "EU_BA"])
    parser.add_argument("--cbas-root", type=Path, default=DEFAULT_DATASETS["CBAS"])
    parser.add_argument("--eu-ba-root", type=Path, default=DEFAULT_DATASETS["EU_BA"])
    parser.add_argument("--cbas-ckpt", type=Path, default=DEFAULT_CKPTS["CBAS"])
    parser.add_argument("--eu-ba-ckpt", type=Path, default=DEFAULT_CKPTS["EU_BA"])
    parser.add_argument("--out-dir", type=Path, default=WORKSPACE_DIR / "qualitative_predictions" / "ours")
    parser.add_argument("--max-cases", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    configs = {
        "CBAS": (args.cbas_root, args.cbas_ckpt),
        "EU_BA": (args.eu_ba_root, args.eu_ba_ckpt),
    }
    for dataset_name in args.datasets:
        data_root, ckpt_path = configs[dataset_name]
        if not data_root.exists():
            raise FileNotFoundError(f"Dataset root not found: {data_root}")
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        run_dataset(dataset_name, data_root, ckpt_path, args.out_dir, args.max_cases, device)


if __name__ == "__main__":
    main()
