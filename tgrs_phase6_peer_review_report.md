# Phase 6 Peer Review Report

## Reviewer Summary

| Metric | Value |
|---|---|
| Paper Title | A Hybrid DINOv3-ConvNeXt and RWKV-UNet Network With Attention-Enhanced Skip Fusion for Burned Area Semantic Segmentation |
| Review Round | 1 |
| Verdict | Major Revision |
| Overall Score | 6.3/10 |

## Dimension Scores

| Dimension | Weight | Score | Weighted |
|---|---:|---:|---:|
| Originality | 20% | 7.0/10 | 1.40 |
| Methodological Rigor | 25% | 6.0/10 | 1.50 |
| Evidence Sufficiency | 25% | 5.2/10 | 1.30 |
| Argument Coherence | 15% | 6.8/10 | 1.02 |
| Writing Quality | 15% | 7.0/10 | 1.05 |
| **Overall** | **100%** |  | **6.27/10** |

## Strengths

1. The manuscript has a credible core contribution: combining DINOv3-ConvNeXt semantic priors with RWKV-UNet long-range modeling is well aligned with burned area segmentation challenges.
2. The PSAA attribution issue is now handled more responsibly. The draft clearly states that PSAA is not originally proposed here and frames PSAA-CCMSE as a task-specific modification.
3. The ablation chain is meaningful: original RWKV-UNet -> hybrid encoder -> original PSAA -> PSAA-CCMSE supports the main architectural narrative.
4. EU_BA is a potentially valuable dataset contribution because it uses Copernicus EMS products and Sentinel imagery, with concrete scale and class imbalance statistics.

## Issues By Severity

### Critical

| # | Section | Issue | Suggested Fix |
|---|---|---|---|
| C1 | Experiments / Qualitative Analysis | The paper currently has no actual qualitative figures, despite making boundary/detail claims. For TGRS, visual evidence is essential for segmentation papers. | Export and include qualitative comparisons on CBAS and EU_BA: image, GT, 2-3 strong baselines, Hybrid + original PSAA, and PSAA-CCMSE. Include cases for blurred boundaries, fragmented scars, dark background confusion, and large irregular burned areas. |
| C2 | Experiments | The comparison tables report many baselines but do not describe whether all methods were trained under the same protocol, input size, split, loss, augmentation, and evaluation code. This can trigger reproducibility concerns. | Add an "Experimental Protocol for Baselines" paragraph stating implementation source, training settings, whether metrics were reproduced or taken from prior work, and whether all models used the same train/test split. |

### Major

| # | Section | Issue | Suggested Fix |
|---|---|---|---|
| M1 | Related Work | Burned area mapping background is under-cited and too generic. It does not yet establish a TGRS-level remote sensing gap. | Add 3-5 burned area mapping references, including traditional spectral/index methods and recent deep learning burned area segmentation/mapping work. Use them to sharpen why EU_BA and the model are needed. |
| M2 | Dataset | EU_BA construction is not sufficiently reproducible. The draft says Copernicus EMS + Sentinel/GEE, but not how polygons/products become binary masks or how Sentinel scenes are selected. | Add dataset construction pipeline: activation selection, AOI filtering, Sentinel product type, bands used, temporal matching, cloud filtering, rasterization, patching, mask thresholding, and quality control. |
| M3 | Methodology | PSAA-CCMSE is described conceptually, but the mathematical/architectural detail is still too light for a method paper. | Add a formal module subsection with equations for CAA, WDE, CCMSE gating, and final 3x3/1x1 fusion. Include a figure showing the module. |
| M4 | Evidence / Ablation | The ablation table is only on CBAS. The main paper claims effectiveness on both CBAS and EU_BA, but the PSAA -> PSAA-CCMSE improvement is only documented on CBAS. | If possible, add the same ablation chain on EU_BA. If not, explicitly state CBAS is used for component ablation and justify why EU_BA is reserved for final comparison. |
| M5 | Results | The manuscript emphasizes mIoU and mAcc only. Boundary improvement is a central claim but no boundary metric is reported. | Add Boundary F1, boundary IoU, trimap IoU, or at minimum foreground IoU/Dice and qualitative boundary zoom-ins. |
| M6 | References | Several baseline methods in the comparison table still lack references. | Add verified IEEE references for all baselines retained in final tables, or remove baselines that cannot be properly sourced. |

### Minor

| # | Section | Issue | Suggested Fix |
|---|---|---|---|
| m1 | Title | The title is accurate but long and slightly generic. | Consider: "PSAA-CCMSE: A DINOv3-ConvNeXt/RWKV-UNet Hybrid Network for Burned Area Segmentation." |
| m2 | Abstract | The abstract states "severe foreground-background imbalance" but does not include the burned-pixel ratio. | Add a compact phrase such as "with burned pixels accounting for about 14-15% of EU_BA." |
| m3 | Introduction | The research gap is implicit rather than stated as a single sharp sentence. | Add a sentence: "Existing methods rarely jointly exploit foundation-model semantic priors, long-range spatial modeling, and boundary-aware skip refinement for burned area segmentation." |
| m4 | Dataset | Train/test split is given, but no validation protocol is stated. | Clarify whether test was used as validation during training, or whether best checkpoints were selected by validation within the test split. If test was used for model selection, this must be fixed or disclosed. |
| m5 | Discussion | Limitations are honest but broad. | Make limitations more concrete: cross-event leakage risk, lack of independent geographic holdout, absence of boundary metrics, and pending public release. |
| m6 | References | DINOv3 entry uses "et al." in reference list. IEEE style usually allows all authors unless very long, but consistency should be checked. | Use the official BibTeX if space allows, or verify TGRS author truncation policy. |

## Cross-Section Checks

| Check | Status | Notes |
|---|---|---|
| Title matches content | Pass | The title reflects hybrid encoder and skip fusion. |
| Abstract reflects findings | Mostly pass | It matches the reported numbers, but could mention dataset scale and imbalance more precisely. |
| Introduction -> Conclusion alignment | Pass | Contributions and conclusion are aligned. |
| Research question answered | Partial | The method claims are answered by tables, but boundary/detail claims still need visual or boundary metric support. |
| All tables/figures referenced | Partial | Tables are embedded but figure placeholders are missing; qualitative analysis is not yet implemented. |
| Citation format consistent | Partial | Current core citations are consistent; baseline and domain references remain incomplete. |
| Word count within target | Pass for draft | Current draft is short for TGRS and needs expansion in Related Work, Dataset, Method, and Experiments. |

## Line-Level Comments

- `tgrs_burned_area_manuscript_draft.md:17`: The PSAA-CCMSE paragraph is now safer, but "wavelet detail enhancement" needs either a PSAA-specific citation explanation or a separate wavelet reference if discussed independently.
- `tgrs_burned_area_manuscript_draft.md:36`: The related work lists several segmentation models but only some are cited. Either cite each retained baseline or reduce the list.
- `tgrs_burned_area_manuscript_draft.md:54`: EU_BA statistics are useful, but the construction process needs a step-by-step protocol.
- `tgrs_burned_area_manuscript_draft.md:82`: PSAA-CCMSE needs equations or a diagram to be methodologically complete.
- `tgrs_burned_area_manuscript_draft.md:102`: Training settings are present, but hardware, optimizer betas if non-default, checkpoint selection criterion, and validation/test split policy should be stated.
- `tgrs_burned_area_manuscript_draft.md:110`: The comparison to UperNet is useful, but the table needs a reproducibility note.
- `tgrs_burned_area_manuscript_draft.md:150`: The ablation interpretation is strong; keep this table, but add EU_BA ablation if feasible.
- `tgrs_burned_area_manuscript_draft.md:163`: Qualitative analysis is still a placeholder. This is the highest-priority missing component.

## Revision Instructions

### Required Before Re-Review

1. Add qualitative comparison figures and replace the placeholder qualitative section with actual observations.
2. Add a reproducibility paragraph for all baseline methods and evaluation settings.
3. Expand EU_BA dataset construction into a reproducible pipeline.
4. Add more formal PSAA-CCMSE architectural detail, ideally with equations and a module figure.
5. Complete the missing references for retained baselines and burned-area-domain background.

### Strongly Recommended

1. Add boundary-aware metrics or zoomed boundary visualizations.
2. Add EU_BA ablation if compute/time permits.
3. Clarify validation/test split and checkpoint selection to avoid test-set leakage criticism.
4. Add failure-case analysis with examples such as shadow, dark bare soil, water, cloud shadow, and post-fire vegetation recovery.

## Verdict

**Major Revision.** The core idea is promising and the current ablation chain is strong enough to justify continued development, but the manuscript is not yet submission-ready for TGRS. The largest blockers are missing qualitative evidence, incomplete reproducibility details, underdeveloped dataset construction, and unfinished citation coverage.

## Reviewer Confidence

**High** — the review is based on the full current draft and the Phase 5 citation audit. The main uncertainty is whether additional visual outputs and EU_BA ablations already exist elsewhere in the workspace but have not yet been integrated into the manuscript.
