import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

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


def run_dataset(dataset_name: str, data_root: Path, ckpt_path: Path, out_root: Path, device: torch.device):
    dataset = CBAS_dataset(base_dir=str(data_root), split="test_vol", transform=None)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=1, pin_memory=True)
    model = load_model(ckpt_path, device)
    out_dir = out_root / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Predicting {dataset_name}"):
            image = batch["image"].to(device=device, dtype=torch.float32, non_blocking=True)
            case_name = batch["case_name"][0]
            label_shape = batch["label"].shape[-2:]
            logits = model(image)
            if logits.shape[-2:] != label_shape:
                logits = F.interpolate(logits, size=label_shape, mode="bilinear", align_corners=False)
            pred = torch.argmax(logits, dim=1).squeeze(0).detach().cpu().numpy().astype(np.uint8)
            Image.fromarray(pred * 255).save(out_dir / f"{case_name}_pred_mask.png")
    print(f"Saved masks to {out_dir}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["CBAS", "EU_BA"], choices=["CBAS", "EU_BA"])
    parser.add_argument("--out-dir", type=Path, default=WORKSPACE_DIR / "qualitative_predictions" / "ours_all")
    parser.add_argument("--cbas-root", type=Path, default=DEFAULT_DATASETS["CBAS"])
    parser.add_argument("--eu-ba-root", type=Path, default=DEFAULT_DATASETS["EU_BA"])
    parser.add_argument("--cbas-ckpt", type=Path, default=DEFAULT_CKPTS["CBAS"])
    parser.add_argument("--eu-ba-ckpt", type=Path, default=DEFAULT_CKPTS["EU_BA"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    configs = {
        "CBAS": (args.cbas_root, args.cbas_ckpt),
        "EU_BA": (args.eu_ba_root, args.eu_ba_ckpt),
    }
    for dataset_name in args.datasets:
        data_root, ckpt_path = configs[dataset_name]
        run_dataset(dataset_name, data_root, ckpt_path, args.out_dir, device)


if __name__ == "__main__":
    main()
