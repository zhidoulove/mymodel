# JSTARS Pre-Submission Review Roadmap

## Current Editorial Assessment

**Provisional decision: Major revision before submission.** The manuscript now has a coherent method-first story, two-dataset quantitative evidence, an ablation table, and cautious wording around the DCNet-reported CBAS benchmark. The main remaining risks are not the core idea, but presentation completeness and experimental defensibility.

## High-Priority Issues Before Submission

| Priority | Issue | Why it matters | Recommended action |
|---|---|---|---|
| M1 | Missing architecture figure | Reviewers need a visual map of the hybrid encoder, PSAA-CCMSE skip paths, and decoder flow. A method paper without an architecture figure looks incomplete. | Deferred by author for now; add one overall network figure before submission if time permits. It should show frozen DINOv3-ConvNeXt stages, RWKV-UNet deeper stages, three PSAA-CCMSE skip modules, and decoder outputs. |
| M2 | CBAS comparison mixes literature baselines with our evaluation | Table II now correctly says baselines are quoted from DCNet, but reviewers may still ask whether the comparison is fully controlled. | Keep the current cautious wording. If time allows, rerun at least DCNet or PGNet locally under our protocol; otherwise present Table II explicitly as a literature-aligned benchmark comparison. |
| M3 | No strict cross-dataset generalization experiment | Current evidence is two within-dataset train/test evaluations, not train-on-one-dataset test-on-another generalization. | Do not claim cross-dataset generalization. Optional stronger experiment: train on EU_BA, test on CBAS; train on CBAS, test on EU_BA; report as zero-shot cross-dataset transfer. |
| M4 | Test split used for model selection | The draft states no separate validation split for EU_BA. This is honest, but reviewers may consider it a protocol weakness. | Best fix: create a validation split or event-level validation split for EU_BA. Minimum fix: keep the limitation and avoid overclaiming absolute rankings. |
| M5 | Boundary improvement not directly quantified | Visuals suggest better boundaries, but no Boundary F1, trimap IoU, or contour metric is reported. | Keep the current cautious wording. Optional stronger fix: add Boundary F1 or trimap IoU if implementation time allows. |
| M6 | EU_BA public release is only planned | Dataset contribution is stronger if the release path is concrete. | Reproducibility wording has been added. Before submission, prepare draft repository, Zenodo record, or figshare record, license, metadata fields, and train/val/test split description. |

## Medium-Priority Improvements

| Priority | Issue | Recommended action |
|---|---|---|
| R1 | Abstract previously overlong | Already fixed to 223 words. Recheck after future edits. |
| R2 | Strong CBAS wording | Already softened from `outperforms` to `higher metric values than` for DCNet-reported baselines. Keep this cautious style. |
| R3 | Method novelty framing | Continue saying PSAA-CCMSE is an adaptation/modification, not a wholly new PSAA module. |
| R4 | Qualitative evidence selection | Current text now separates local visual margins from Table II ranking. Keep the selection protocol transparent. |
| R5 | Metric naming | Keep explaining that DCNet uses mPA and our code reports class-averaged mAcc; avoid silently mixing names. |

## Current Checks Passed

| Check | Status |
|---|---|
| Abstract length | 223 words |
| Figure numbering | Fig. 1 and Fig. 2 only; no architecture placeholder remains |
| Table numbering | TABLE I, TABLE II, TABLE III present |
| Old CBAS local baseline values | Cleared from manuscript |
| CBAS DCNet values | DCNet 92.90 mIoU / 95.80 mPA in Table II |
| Improvement arithmetic | CBAS +1.90 mIoU / +1.40 mPA-mAcc; EU_BA +1.68 mIoU / +0.52 mAcc |
| IEEE citation consistency | 30 references cited; no orphan citations; first appearance order is monotonic |
| Reproducibility subsection | Added after qualitative analysis; states split, seed, metric, CBAS quotation, and planned EU_BA/code release scope |
| Submission statements draft | Added separate Data/Code Availability, conflict, funding, acknowledgment, and AI-use draft file |

## Recommended Next Step

The architecture figure remains the highest-value missing presentation item, but it is intentionally deferred for now. The text-only reproducibility subsection and a separate submission-statements draft have been added. The next text-only task should be preparing the EU_BA release package so the Data Availability and Code Availability statements can receive real repository links or DOIs.
