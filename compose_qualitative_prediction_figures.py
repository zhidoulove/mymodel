import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path("/root/autodl-tmp")
OUT_DIR = ROOT / "qualitative_predictions" / "comparison"


DATASETS = {
    "CBAS": {
        "image_dir": ROOT / "CBAS" / "Test" / "Images",
        "mask_dir": ROOT / "CBAS" / "Test" / "Masks",
        "prediction_root": ROOT / "predictions" / "cbas_no_pretrain",
        "ours_dir": ROOT / "qualitative_predictions" / "ours_all" / "CBAS",
        "cases": ["test_149", "test_130", "test_013", "test_048"],
        "dirs": {
            "UNet": "unet_unet",
            "DeepLabV3+": "deeplabv3plus_resnet50_seed42",
            "SegFormer": "segformer_b2_seed42",
            "UPerNet": "upernet_r50_cbas-512x512_seed42",
            "BASNet": "basnet_cbas_512_e60_seed42",
            "DCNet": "dcnet_vit_small_seed42",
            "PGNet": "pgnet_cbas_512_e60_seed42",
            "GeleNet": "gelenet_cbas_512_e60_seed42",
            "PSPNet": "pspnet_resnet50_seed42",
            "OCRNet": "ocrnet_r50_d8_seed42",
            "DANet": "danet_resnet50_seed42",
            "PFAN": "pfan_resnet50_cbas_512_e60_seed42",
        },
    },
    "EU_BA": {
        "image_dir": ROOT / "EU_BA" / "test" / "images",
        "mask_dir": ROOT / "EU_BA" / "test" / "masks",
        "prediction_root": ROOT / "predictions" / "eu_ba_no_pretrain",
        "ours_dir": ROOT / "qualitative_predictions" / "ours_all" / "EU_BA",
        "cases": [
            "EMSR760_AOI02_y5632_x3584",
            "EMSR533_AOI01_y0_x5120",
            "EMSR717_AOI02_y2048_x1536",
            "EMSR532_AOI01_y0_x906",
        ],
        "dirs": {
            "UNet": "unet_eu_ba_no_pretrain_seed42",
            "DeepLabV3+": "deeplabv3plus_resnet50_eu_ba_no_pretrain_seed42",
            "SegFormer": "segformer_b2_eu_ba_no_pretrain_seed42",
            "UPerNet": "upernet_r50_eu_ba_no_pretrain_seed42",
            "BASNet": "basnet_eu_ba_no_pretrain_seed42",
            "DCNet": "dcnet_vit_small_eu_ba_no_pretrain_seed42",
            "PGNet": "pgnet_eu_ba_no_pretrain_seed42",
            "GeleNet": "gelenet_eu_ba_no_pretrain_seed42",
            "PSPNet": "pspnet_resnet50_eu_ba_no_pretrain_seed42",
            "OCRNet": "ocrnet_r50_d8_eu_ba_no_pretrain_seed42",
            "DANet": "danet_eu_ba_no_pretrain_seed42",
            "PFAN": "pfan_resnet50_eu_ba_no_pretrain_seed42",
        },
    },
}


MAIN_COLUMNS = ["Image", "GT", "UNet", "DeepLabV3+", "SegFormer", "UPerNet", "BASNet", "DCNet", "Ours"]
FULL_COLUMNS = [
    "Image",
    "GT",
    "UNet",
    "DeepLabV3+",
    "SegFormer",
    "UPerNet",
    "PSPNet",
    "OCRNet",
    "DANet",
    "PFAN",
    "PGNet",
    "GeleNet",
    "BASNet",
    "DCNet",
    "Ours",
]


def read_rgb(path: Path):
    return np.array(Image.open(path).convert("RGB"))


def read_mask(path: Path):
    mask = np.array(Image.open(path).convert("L"))
    return (mask > 0).astype(np.uint8)


def find_png(directory: Path, case: str):
    path = directory / f"{case}.png"
    if path.exists():
        return path
    matches = sorted(directory.glob(f"{case}*"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No image/mask found for {case} in {directory}")


def make_overlay(image: np.ndarray, pred: np.ndarray, gt: np.ndarray):
    overlay = image.copy().astype(np.float32)
    tp = (pred == 1) & (gt == 1)
    fp = (pred == 1) & (gt == 0)
    fn = (pred == 0) & (gt == 1)
    overlay[tp] = 0.45 * overlay[tp] + 0.55 * np.array([255, 80, 40], dtype=np.float32)
    overlay[fp] = 0.35 * overlay[fp] + 0.65 * np.array([255, 210, 0], dtype=np.float32)
    overlay[fn] = 0.35 * overlay[fn] + 0.65 * np.array([0, 160, 255], dtype=np.float32)
    return np.clip(overlay, 0, 255).astype(np.uint8)


def load_panel(dataset_cfg, case: str, column: str):
    if column == "Image":
        return read_rgb(find_png(dataset_cfg["image_dir"], case)), "rgb"
    if column == "GT":
        return read_mask(find_png(dataset_cfg["mask_dir"], case)), "mask"
    if column == "Ours":
        return read_mask(dataset_cfg["ours_dir"] / f"{case}_pred_mask.png"), "mask"
    pred_dir = dataset_cfg["prediction_root"] / dataset_cfg["dirs"][column]
    return read_mask(pred_dir / f"{case}_pred_mask.png"), "mask"


def build_figure(dataset_name: str, columns, suffix: str):
    cfg = DATASETS[dataset_name]
    cases = cfg["cases"]
    out_dataset_dir = OUT_DIR / dataset_name
    out_dataset_dir.mkdir(parents=True, exist_ok=True)

    fig_w = max(12, 1.75 * len(columns))
    fig_h = 2.15 * len(cases)
    fig, axes = plt.subplots(len(cases), len(columns), figsize=(fig_w, fig_h), constrained_layout=True)
    if len(cases) == 1:
        axes = np.expand_dims(axes, 0)

    for col_idx, column in enumerate(columns):
        axes[0, col_idx].set_title(column, fontsize=9)

    metadata = []
    for row_idx, case in enumerate(cases):
        image = read_rgb(find_png(cfg["image_dir"], case))
        gt = read_mask(find_png(cfg["mask_dir"], case))
        for col_idx, column in enumerate(columns):
            ax = axes[row_idx, col_idx]
            value, kind = load_panel(cfg, case, column)
            if kind == "mask":
                ax.imshow(value, cmap="gray", vmin=0, vmax=1)
            else:
                ax.imshow(value)
            ax.axis("off")
            if col_idx == 0:
                ax.set_ylabel(case, fontsize=7)

        ours = read_mask(cfg["ours_dir"] / f"{case}_pred_mask.png")
        overlay = make_overlay(image, ours, gt)
        Image.fromarray(overlay).save(out_dataset_dir / f"{case}_ours_overlay.png")
        metadata.append(
            {
                "case": case,
                "foreground_ratio": float(gt.mean()),
                "ours_overlay": str(out_dataset_dir / f"{case}_ours_overlay.png"),
            }
        )

    out_path = out_dataset_dir / f"{dataset_name}_{suffix}_qualitative_comparison.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

    with (out_dataset_dir / f"{dataset_name}_{suffix}_cases.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return out_path


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = []
    for dataset_name in DATASETS:
        outputs.append(build_figure(dataset_name, MAIN_COLUMNS, "main"))
        outputs.append(build_figure(dataset_name, FULL_COLUMNS, "full"))
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
