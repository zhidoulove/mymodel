# Phase 5a Citation Audit Report

## Summary

| Metric | Count |
|---|---:|
| Numbered in-text citation IDs currently used | 27 |
| Reference list entries currently provided | 27 |
| Orphan in-text citations | 0 |
| Orphan references | 0 |
| Remaining TODO reference groups | 1 |
| Citation format | IEEE numbered style |

## Corrections Made

| # | Location | Change |
|---|---|---|
| 1 | Introduction | Added IEEE-style citations for U-Net, DeepLabV3+, SegFormer, ConvNeXt, RWKV-UNet, DINOv3, PSAA, SimAM, CEMS, and Google Earth Engine. |
| 2 | Related Work | Replaced `[PSAA]` placeholder with numbered reference `[7]`. |
| 3 | Methodology | Added citations for DINOv3-ConvNeXt, RWKV-UNet, PSAA, and SimAM. |
| 4 | References | Replaced PSAA placeholder with full IEEE-style entry for Kong et al., IEEE TGRS, doi: 10.1109/TGRS.2025.3646255. |
| 5 | References | Added DINOv3, ConvNeXt, RWKV-UNet, SimAM, CEMS, and Google Earth Engine entries. |
| 6 | Related Work | Added burned area mapping references for satellite burned area review, Sentinel-2 deep learning segmentation, Sentinel-1/2 mapping, BASNet, and DCNet. |
| 7 | Related Work / Experiments | Added baseline references for PSPNet, OCRNet, DANet, UperNet, PGNet, GeleNet, and PFAN. |
| 8 | Introduction / Motivation | Added motivation-supporting references for satellite burned-area limitations, Landsat/Sentinel multi-temporal burned-area mapping, attention-based burned-area mapping, remote sensing foundation models, and boundary-supervised remote sensing segmentation. |

## Items Flagged for Review

| # | Issue | Suggested Action |
|---|---|---|
| 1 | Sentinel imagery is mentioned but not yet cited directly beyond Sentinel-based burned area studies and GEE. | Add an official Sentinel-2 mission/data reference or ESA/Copernicus data user guide reference if required by the final venue. |
| 2 | SE/CBAM/ECA are mentioned in Related Work but only SimAM is cited. | Either add references for SE, CBAM, and ECA, or remove these method names if they are not central. |
| 3 | Wavelet detail enhancement is described through PSAA, but no separate wavelet reference is included. | If wavelet theory is discussed beyond PSAA, add a foundational or task-specific wavelet reference. |
| 4 | Abstract has no citations. | This is acceptable for TGRS-style abstracts; keep it citation-free unless the journal template requires otherwise. |

## Current Reference Integrity

The current numbered citations are internally consistent: every in-text citation from `[1]` to `[27]` has a corresponding reference entry, and every reference entry is cited at least once. Baseline, CBAS, burned-area-domain references, and motivation-specific references have been added. The draft should not be considered citation-final until official Sentinel imagery documentation, optional SE/CBAM/ECA citations, and optional wavelet references are resolved.
