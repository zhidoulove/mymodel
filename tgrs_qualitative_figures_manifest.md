# Qualitative Prediction Figures Manifest

## Purpose

This manifest records the qualitative prediction figures exported for the TGRS burned area segmentation manuscript.

## Main Manuscript Figures

| Figure | Dataset | Path | Columns |
|---|---|---|---|
| Fig. 1 | CBAS | `qualitative_predictions/comparison/CBAS/CBAS_main_qualitative_comparison.png` | Image, GT, UNet, DeepLabV3+, SegFormer, UPerNet, BASNet, DCNet, Ours |
| Fig. 2 | EU_BA | `qualitative_predictions/comparison/EU_BA/EU_BA_main_qualitative_comparison.png` | Image, GT, UNet, DeepLabV3+, SegFormer, UPerNet, BASNet, DCNet, Ours |

## Supplementary / Full-Baseline Figures

| Dataset | Path | Notes |
|---|---|---|
| CBAS | `qualitative_predictions/comparison/CBAS/CBAS_full_qualitative_comparison.png` | Includes all available baseline predictions. |
| EU_BA | `qualitative_predictions/comparison/EU_BA/EU_BA_full_qualitative_comparison.png` | Includes all available baseline predictions. |

## Selection Protocol

The main qualitative cases were re-selected during the Phase 6 evidence-completion pass. For each dataset, foreground-positive test patches were grouped by burned-pixel ratio into sparse, small, medium, and large cases. Within each group, candidates were ranked by foreground IoU margin computed from the locally available prediction masks:

`IoU(Ours) - max IoU(Local baseline predictions)`

For CBAS, these qualitative margins are for local visual error analysis and are separate from the Table II quantitative ranking, whose baseline values are quoted from DCNet.

Patches with excessive no-data or black-border regions were excluded from the main figures. The full per-case ranking is saved at:

- `qualitative_predictions/comparison/CBAS/CBAS_per_case_advantage.json`
- `qualitative_predictions/comparison/EU_BA/EU_BA_per_case_advantage.json`

## Selected Cases

### CBAS

| Case | Notes |
|---|---|
| `test_149` | Sparse burned-region case; foreground IoU margin over strongest locally available baseline prediction: 0.475. |
| `test_130` | Small burned-region case; foreground IoU margin over strongest locally available baseline prediction: 0.233. |
| `test_013` | Medium fragmented burned-region case; foreground IoU margin over strongest locally available baseline prediction: 0.047. |
| `test_048` | Large irregular burned-region case; foreground IoU margin over strongest locally available baseline prediction: 0.041. |

### EU_BA

| Case | Notes |
|---|---|
| `EMSR760_AOI02_y5632_x3584` | Sparse burned-region case; foreground IoU margin over strongest baseline: 0.591. |
| `EMSR533_AOI01_y0_x5120` | Small burned-region case; foreground IoU margin over strongest baseline: 0.122. |
| `EMSR717_AOI02_y2048_x1536` | Medium fragmented burned-region case; foreground IoU margin over strongest baseline: 0.126. |
| `EMSR532_AOI01_y0_x906` | Large irregular burned-region case; foreground IoU margin over strongest baseline: 0.144. |

## Reproducibility

The comparison figures were generated with:

`compose_qualitative_prediction_figures.py`

The script combines:

- Original test images from `CBAS/Test/Images` and `EU_BA/test/images`
- Ground-truth masks from `CBAS/Test/Masks` and `EU_BA/test/masks`
- Baseline prediction masks from `predictions/`
- Proposed-model prediction masks from `qualitative_predictions/ours_all/`

The proposed-model prediction masks were generated with:

`RWKV-UNet-dinov3-convnext-hybrid/generate_own_prediction_masks_all.py`
