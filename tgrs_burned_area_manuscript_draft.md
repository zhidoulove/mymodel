# A Hybrid DINOv3-ConvNeXt and RWKV-UNet Network With Attention-Enhanced Skip Fusion for Burned Area Semantic Segmentation

## Abstract

Accurate burned area segmentation from remote sensing imagery is essential for post-fire assessment, ecological monitoring, carbon emission estimation, and environmental management. However, burned scars often exhibit ambiguous boundaries, irregular morphology, complex background interference, and severe foreground-background imbalance, making reliable pixel-level extraction challenging. To address these issues, this paper proposes a hybrid burned area segmentation network that combines the semantic representation capacity of DINOv3-ConvNeXt with the long-range spatial modeling ability of RWKV-UNet. The shallow encoder stages use a frozen DINOv3-ConvNeXt backbone to provide semantic priors, while deeper RWKV-UNet stages model long-range spatial dependencies for irregular burned scar structures. In addition, we develop PSAA-CCMSE, a PSAA-based skip-fusion module adapted for burned area segmentation by replacing the original PSAA channel recalibration component with RWKV-based CCMSE. We also construct EU_BA, a burned area semantic segmentation dataset derived from Copernicus Emergency Management Service historical fire mapping products and Sentinel imagery collected through Google Earth Engine, and plan to release it publicly. Experiments on CBAS and EU_BA show that the proposed method achieves 94.80% mIoU and 97.20% mPA/mAcc on CBAS, and 92.70% mIoU and 96.90% mean class accuracy on EU_BA, exceeding the DCNet-reported CBAS baselines and the locally reproduced EU_BA baselines. The results indicate that the proposed hybrid semantic-spatial encoder and PSAA-CCMSE skip fusion are effective for burned scar extraction in complex remote sensing scenes.

**Index Terms**--Burned area segmentation, burned scar extraction, remote sensing, semantic segmentation, DINOv3, ConvNeXt, RWKV-UNet, Sentinel imagery.

## I. Introduction

Wildfires have increasingly severe impacts on ecosystems, land resources, infrastructure, and climate-related carbon cycles. Accurate burned area mapping is therefore a fundamental task for post-fire assessment, ecological monitoring, and environmental management. Remote sensing imagery provides wide-area and repeatable observations for this task, but reliable burned area extraction remains difficult in practical scenarios. Satellite burned-area mapping studies have shown that post-fire surfaces are affected by heterogeneous land covers, illumination variation, post-fire recovery, temporal observation gaps, and spectral confusion with shadows, bare soil, water bodies, and dark vegetation [1]-[5]. Recent burned-area segmentation and delineation networks further indicate that burned scars are often fragmented, irregular, spatially discontinuous, boundary-ambiguous, and foreground-imbalanced [6]-[9]. These factors make burned area segmentation a challenging dense prediction problem rather than a simple binary classification task.

Deep semantic segmentation models have significantly improved the accuracy of remote sensing interpretation. Encoder-decoder networks such as U-Net [10], atrous convolutional models such as DeepLabV3+ [11], transformer-based methods such as SegFormer [12], and context- or attention-oriented segmentation frameworks [13]-[16] provide useful foundations for dense prediction. Nevertheless, burned area extraction imposes several requirements that are not always satisfied by general-purpose segmentation models. First, the model needs strong semantic discrimination to distinguish burned regions from visually similar backgrounds. Second, it must preserve boundary and local detail because burned scars often contain thin, irregular, and fragmented structures. Third, it should capture long-range spatial context because post-fire regions are shaped by terrain, vegetation distribution, fire spread patterns, and contextual scene information. Finally, burned pixels usually occupy a relatively small portion of the image, making class imbalance a persistent challenge [8].

These observations motivate a segmentation design that separates three coupled needs: semantic discrimination, long-range spatial reasoning, and boundary-detail recovery. Semantic ambiguity motivates the use of strong pretrained representations, because remote sensing foundation-model studies show that large-scale pretraining can improve transferable feature extraction for downstream Earth-observation tasks [17], self-supervised visual models such as DINOv3 can provide semantic priors learned from large-scale data [18], and ConvNeXt offers an efficient hierarchical convolutional backbone for dense visual representation [19]. Irregular burned scar morphology motivates long-range dependency modeling beyond purely local convolution, for which RWKV-style segmentation blocks provide an efficient sequence-modeling alternative in encoder-decoder networks [20]. Boundary recovery, meanwhile, motivates explicit refinement of skip features because encoder-decoder segmentation relies on shallow spatial details to reconstruct final masks [10]-[11], while recent remote-sensing segmentation studies show that simple cross-level fusion may suffer from semantic gaps and boundary-detail loss [21]. Attention mechanisms can further suppress irrelevant responses and emphasize task-relevant local structures [22]-[23].

Following this motivation, we use DINOv3-ConvNeXt [18] as the shallow semantic feature extractor and combine it with deeper RWKV-UNet stages for spatial dependency modeling. The DINOv3 branch is frozen by default, allowing the network to reuse robust semantic priors without overfitting limited task-specific burned area data. The RWKV-UNet stages then refine deeper features with long-range interactions suitable for irregular burned scar morphology. This hybrid design is intended to assign semantic recognition and spatial dependency modeling to the stages where they are most useful, rather than relying on a single homogeneous encoder.

The same motivation also leads to our skip-fusion design. Directly forwarding shallow features can recover spatial detail, but it may also transmit background noise and weakly discriminative textures, especially when burned scars are small, mixed with unburned pixels, or spectrally similar to surrounding surfaces [8], [21]. We therefore introduce PSAA-CCMSE, an attention-enhanced skip-fusion module based on the Parallel Self-Awareness Attention (PSAA) module [22]. It integrates context-aware aggregation, SimAM-based local saliency [23], wavelet detail enhancement, and a channel-mixing squeeze-excitation mechanism based on RWKV channel mixing. Parallel 3 x 3 and 1 x 1 convolutional branches further refine the enhanced skip features. This design aims to improve multi-scale feature representation and detail-aware burned scar segmentation.

The dataset contribution is motivated by a similar gap. Existing burned-area studies and benchmarks have advanced Sentinel-based segmentation, dedicated burned-area network design, and local-global delineation strategies [2]-[3], [6]-[7], [9], but evaluation remains sensitive to event diversity, image composition, mask source, and foreground imbalance. We therefore construct EU_BA, a burned area semantic segmentation dataset based on Copernicus Emergency Management Service historical fire mapping products [24] and Sentinel imagery accessed through Google Earth Engine [25]. EU_BA contains 2,734 paired image-mask patches of size 512 x 512, with 1,918 training pairs and 816 testing pairs. The burned pixels account for approximately 14.21% of the training set and 15.31% of the testing set, reflecting the class imbalance commonly observed in burned area extraction.

The main contributions of this paper are as follows:

1. We propose a hybrid DINOv3-ConvNeXt and RWKV-UNet encoder for burned area segmentation, combining frozen semantic priors with long-range spatial modeling.
2. We develop PSAA-CCMSE, a PSAA-based skip-fusion module that replaces the original PSAA channel recalibration component with RWKV-based CCMSE for detail-aware burned scar extraction.
3. We construct EU_BA, a burned area semantic segmentation dataset derived from Copernicus EMS fire mapping data and Sentinel imagery, and plan to make it publicly available.
4. We conduct experiments on CBAS and EU_BA, where the proposed method achieves higher mIoU and mean class accuracy than the DCNet-reported CBAS baselines and the locally reproduced EU_BA baselines.

## II. Related Work

### A. Burned Area Mapping in Remote Sensing

Burned area mapping has long been studied in remote sensing because it supports post-fire assessment, ecological monitoring, and environmental management. Historical satellite-based burned area mapping has evolved from index- and threshold-based interpretation toward increasingly automated Earth observation products and learning-based methods [1]. Traditional approaches commonly rely on spectral indices, thresholding strategies, or machine learning classifiers built on multispectral observations. These methods are often interpretable and computationally efficient, but their performance may degrade under heterogeneous landscapes, variable illumination, post-fire vegetation recovery, and confusion with spectrally similar land covers. Recent deep learning studies have explored Sentinel-2-based burned area segmentation [2], multimodal Sentinel-1/2 burned area mapping [3], dedicated burned area segmentation networks such as BASNet [6] and DCNet [7], and multi-grained burned-area delineation architectures such as Magnifier [9]. Nevertheless, burned scar segmentation remains difficult because target regions are often irregular, fragmented, and imbalanced.

### B. Semantic Segmentation for Remote Sensing Imagery

Semantic segmentation networks have been widely adopted for remote sensing image interpretation. UNet-style encoder-decoder architectures preserve localization through skip connections [10]. DeepLabV3+ improves context modeling with atrous spatial pyramid pooling [11]. PSPNet aggregates pyramid-level contextual information [13], while OCRNet [14], DANet [15], and other attention-based methods enhance relational reasoning. Transformer-based architectures such as SegFormer [12] and general encoder-decoder frameworks such as UperNet [16] have also shown strong performance in dense prediction. In addition, remote sensing or salient-object segmentation methods such as PGNet [26], GeleNet [27], and PFAN [28] provide useful comparison points because they emphasize global context, saliency, or boundary-aware feature selection. However, models designed for generic segmentation may not fully address the combination of ambiguous burned boundaries, long-range irregular morphology, and foreground-background imbalance.

### C. Foundation Models and Hybrid Encoders

Large-scale self-supervised visual models have become increasingly useful as feature extractors for downstream dense prediction. DINO-style representations can provide strong semantic priors, while ConvNeXt backbones offer modern convolutional feature hierarchies with favorable inductive biases. In remote sensing tasks where labeled datasets are often smaller than natural image corpora, freezing a pretrained feature extractor can reduce overfitting and preserve general semantic discrimination. Nevertheless, semantic priors alone are insufficient for burned scar segmentation because the task also requires spatial dependency modeling across irregular regions. This motivates a hybrid design that combines pretrained semantic stages with RWKV-based spatial modeling.

### D. Attention and Skip Feature Enhancement

Skip connections are essential in segmentation networks because they transfer spatial detail from the encoder to the decoder. However, shallow skip features may contain clutter and redundant background responses. Attention mechanisms such as SimAM [23] can recalibrate features spatially. Context-aware aggregation can increase the receptive field, and wavelet-based enhancement can preserve high-frequency detail [29]. The original PSAA module [22] provides a useful reference design for local-global skip feature enhancement. In this work, we do not claim PSAA itself as a new module. Instead, we adapt PSAA to the burned area segmentation setting and modify its channel recalibration stage with the proposed CCMSE block.

## III. EU_BA Dataset

### A. Data Sources

EU_BA is constructed for burned area semantic segmentation in remote sensing imagery. The dataset is derived from Copernicus Emergency Management Service historical fire mapping products [24] and Sentinel imagery obtained through Google Earth Engine [25]. The Copernicus EMS products provide historical burned area mapping information, while Sentinel imagery supplies the corresponding remote sensing observations. This combination allows the construction of paired image-mask samples for supervised burned scar segmentation.

### B. Dataset Construction Pipeline

The construction of EU_BA follows a multi-step workflow. First, historical fire mapping records from Copernicus EMS are screened to identify representative fire events and areas of interest. The candidate pool covers fire events from 2020 to 2025 across different regions and seasons. In the initial collection stage, approximately 125 fire events are considered, producing nearly 3,000 candidate image-mask samples before final pairing and quality control.

Second, Sentinel imagery is retrieved from Google Earth Engine for the selected fire events and areas of interest. Sentinel-2 MSI measures 13 spectral bands from visible and near-infrared to short-wave infrared wavelengths [30]. Because burned areas are more separable in near-infrared and short-wave infrared responses than in natural-color imagery, we construct false-color image composites using Bands 12, 8, and 3 as the RGB channels. Compared with the natural-color Bands 4, 3, and 2 composite, the 12-8-3 combination provides clearer contrast between burned scars, vegetation, bare soil, and other background surfaces.

Third, the imagery is preprocessed to generate spatially aligned patches. The preprocessing includes radiometric normalization, co-registration, band resampling when needed, clipping to the target area of interest, and patch extraction. Copernicus EMS burned area products are converted into binary masks on the same spatial grid as the image patches. Burned pixels are assigned to the foreground class and unburned pixels to the background class.

Finally, sample-level quality control is performed to remove invalid or poorly aligned image-mask pairs. The retained samples are divided into training and testing subsets, and their basic properties, including image size, mask encoding, event coverage, and class distribution, are analyzed before model training.

### C. Dataset Organization

The current EU_BA dataset contains 2,734 paired image and mask patches. Each image is stored as an RGB PNG file with a spatial size of 512 x 512 pixels. Each mask is stored as a single-channel binary PNG file, where burned pixels are encoded as 255 and unburned pixels as 0. The dataset is divided into 1,918 training pairs and 816 testing pairs, corresponding to approximately 70.2% training data and 29.8% testing data.

The file names indicate coverage of approximately 113 EMSR fire events and about 149 AOI identifiers. This event-level diversity increases the variety of fire cases and landscape conditions represented in EU_BA, although strict geographic or event-level generalization should be evaluated with dedicated holdout protocols.

### D. Class Imbalance

EU_BA exhibits clear foreground-background imbalance. Burned pixels account for approximately 14.21% of the training set and 15.31% of the testing set. This imbalance reflects the practical nature of burned area mapping: even in fire-affected scenes, burned pixels often occupy a minority of the full patch. Therefore, mIoU, mean class accuracy, foreground IoU, and Dice-based metrics are more informative than overall accuracy alone.

### E. CBAS Dataset

We also evaluate the proposed method on CBAS, which is the burned area segmentation dataset introduced in the DCNet study [7]. CBAS contains Landsat 8 optical remote-sensing images collected from different years, seasons, and regions in California, USA, from 2017 to 2022. Following the split reported by DCNet [7], it includes 1080 image-mask pairs of size 512 x 512, with 752 images for training and 328 images for testing. CBAS serves as an external public benchmark for validating the effectiveness of the proposed model beyond EU_BA.

## IV. Methodology

### A. Overall Architecture

The proposed network follows an encoder-decoder segmentation architecture. Given an input image of size 512 x 512, the encoder extracts multi-level representations and the decoder progressively restores spatial resolution to produce a binary burned area segmentation map. The key design is a hybrid encoder: the first two stages are built from a DINOv3-ConvNeXt backbone, while deeper stages are inherited from RWKV-UNet. Skip features from multiple encoder levels are enhanced by PSAA-CCMSE before being concatenated with decoder features.

Let the input image be denoted as \(X\). The DINOv3-ConvNeXt stages generate shallow features \(E_1\) and \(E_2\), which are projected to 48 and 72 channels, respectively. The deeper RWKV-UNet stages further generate \(E_3\) and \(E_4\), with feature dimensions of 144 and 240. The decoder then upsamples \(E_4\) and progressively fuses the enhanced skip features from \(E_3\), \(E_2\), and \(E_1\).

### B. Hybrid DINOv3-ConvNeXt and RWKV-UNet Encoder

The shallow stages of the encoder use DINOv3-ConvNeXt [18]. In the default configuration, the DINOv3 branch uses the tiny variant pretrained with LVD1689M weights and is frozen during training. The stem convolution stride is adjusted to maintain compatibility with the 512 x 512 segmentation setting. The first two DINOv3-ConvNeXt stages provide semantic features that help distinguish burned surfaces from visually similar backgrounds.

The deeper encoder stages use RWKV-UNet blocks [20]. Unlike pure convolutional encoders, RWKV-style modeling can capture long-range spatial dependencies while maintaining an efficient dense prediction structure. This is important for burned scars because their spatial extent may be irregular and discontinuous, and local texture alone may be insufficient to determine whether a pixel belongs to the burned class.

### C. PSAA-CCMSE Skip Fusion

Direct skip fusion can recover spatial detail but may also introduce noise from low-level features. To refine skip features, we introduce PSAA-CCMSE at three skip levels corresponding to \(E_3\), \(E_2\), and \(E_1\). PSAA-CCMSE is derived from the original PSAA design [22], but it is not a direct reuse of PSAA. The module keeps PSAA's local-global skip enhancement and parallel convolutional refinement strategy, while replacing the original SE-like channel recalibration branch with CCMSE based on RWKV channel mixing.

Given a skip feature \(F \in \mathbb{R}^{B \times C \times H \times W}\), a \(1 \times 1\) convolution first expands the feature to \(2C\) channels and splits it into two tensors:

\[
Y, X = \mathrm{Split}(\mathrm{Conv}_{1 \times 1}(F)).
\]

For the context-aware branch, local saliency is estimated by SimAM:

\[
E_t = \mathrm{SimAM}(X),
\]

and large-scale context is computed by adaptive average pooling with scale factor \(s=8\), depth-wise convolution, GELU activation, and nearest-neighbor upsampling:

\[
E_l = \mathrm{Up}\left(\mathrm{GELU}\left(\mathrm{Conv}_{1 \times 1}\left(\mathrm{DWConv}_{3 \times 3}(\mathrm{AAP}_{H/s,W/s}(X)) \odot \alpha\right)\right)\right),
\]

where \(\alpha\) is a learnable channel-wise scaling parameter. The local and large-context responses are then combined as

\[
A_{caa} = E_l + \beta \odot E_t,
\qquad
X_l = X \odot A_{caa},
\]

where \(\beta\) is a learnable channel-wise parameter. In parallel, the detail branch applies wavelet detail enhancement:

\[
Y_d = \mathrm{WDE}(Y).
\]

In the implementation, WDE applies depth-wise convolutions and a one-level Haar discrete wavelet transform [29]. The high-frequency subbands \(HL\), \(LH\), and \(HH\) are summed, upsampled to the original feature size, projected by \(1 \times 1\) convolution, activated by GELU and \(\tanh\), and multiplied with a depth-wise convolutional response to emphasize high-frequency detail. The two branches are added before channel recalibration:

\[
Z = X_l + Y_d.
\]

The key modification over the original PSAA module is CCMSE. Instead of using global average pooling followed by two \(1 \times 1\) convolutions as in the original PSAA channel attention branch, CCMSE flattens \(Z\) into spatial tokens, applies layer normalization and VRWKV channel mixing, reshapes the tokens back to feature maps, and generates a sigmoid channel modulation map:

\[
T = \mathrm{Flatten}(Z) \in \mathbb{R}^{B \times HW \times C},
\]

\[
G = \sigma\left(\mathrm{Conv}_{1 \times 1}\left(\mathrm{Reshape}\left(T + \mathrm{LN}(\mathrm{VRWKV\_CMix}(T, H, W))\right)\right)\right),
\]

\[
\hat{Z} = \mathrm{Conv}_{1 \times 1}(G \odot Z).
\]

Finally, the skip feature is enhanced with a residual connection and refined by parallel \(3 \times 3\) and \(1 \times 1\) convolutional branches:

\[
F' = F + \hat{Z},
\]

\[
\mathrm{PSAA\text{-}CCMSE}(F) =
\mathrm{ReLU}(\mathrm{BN}(\mathrm{Conv}_{3 \times 3}(F')))
+
\mathrm{ReLU}(\mathrm{BN}(\mathrm{Conv}_{1 \times 1}(F'))).
\]

The \(3 \times 3\) branch captures local spatial context, whereas the \(1 \times 1\) branch preserves channel-wise projection. Their summation forms the enhanced skip representation passed to the decoder.

### D. Training Objective

The network is trained with a combination of cross-entropy loss and Dice loss:

\[
L = 0.5 L_{CE} + 0.5 L_{Dice}.
\]

Cross-entropy provides pixel-wise classification supervision, while Dice loss helps mitigate the foreground-background imbalance common in burned area segmentation. This combined objective is used for CBAS and EU_BA experiments.

## V. Experiments

### A. Implementation Details

All experiments use 512 x 512 input patches and two output classes: burned and unburned. The default model uses the DINOv3-ConvNeXt tiny backbone and freezes the DINOv3 parameters. The model accepts RGB inputs; single-channel inputs, if present, are repeated to three channels for compatibility with the DINOv3-ConvNeXt backbone. Training uses AdamW with an initial learning rate of 0.001 and weight decay of 0.001. The batch size is 8 on one GPU, and training is conducted for at most 100 epochs. A cosine annealing learning-rate schedule is used with a minimum learning rate of \(1 \times 10^{-6}\). The random seed is fixed to 1234 by default, and deterministic cuDNN behavior is enabled. Data augmentation includes random 90-degree rotation with flipping, random rotation within approximately +/-30 degrees, random brightness and contrast adjustment, and random crop-resize augmentation with a crop ratio from 0.8 to 1.0.

### B. Baseline Training and Reproducibility Protocol

The EU_BA comparison is conducted under a controlled local binary segmentation protocol. For EU_BA, each compared method is reproduced according to its original paper and adapted to the same burned-area segmentation task. The training split is loaded from the corresponding `Train` directory and the held-out split is loaded from the corresponding `Test` directory. Images are read as RGB PNG files and normalized to \([0,1]\); masks are read as grayscale PNG files and binarized by assigning pixels greater than zero to the burned class. To reduce confounding factors, the compared methods use the same image resolution, class definition, train/test partition, mask binarization rule, model-selection metric, and pixel-level metric implementation unless otherwise stated. During training, the held-out split is evaluated once after each epoch, and a confusion matrix over all pixels is used to report mIoU, overall accuracy, mean class accuracy, mean Dice, foreground IoU, and foreground Dice. Because the current EU_BA experimental directory contains train/test partitions but no separate validation partition, model selection is based on held-out mIoU under the same selection and evaluation protocol for all compared methods. A future public release of EU_BA will include an explicit validation split for model selection.

For CBAS, we follow the public comparison setting reported in the DCNet paper [7]. The DCNet study compares seven semantic segmentation methods, including U-Net [10], PSPNet [13], DeepLabV3+ [11], OCRNet [14], DANet [15], SegFormer [12], and UperNet [16], and four salient-object-detection methods, including PFAN [28], BASNet [6], PGNet [26], and GeleNet [27]. In that setting, the methods use the same CBAS training data and training strategy as DCNet, and salient-object-detection outputs are thresholded at 0.5 before calculating mIoU and mPA. Therefore, the baseline values in Table II are quoted from DCNet [7], while our method is trained and evaluated on the same CBAS train/test split and image size. This design avoids mixing EU_BA local reproduction results with CBAS literature-reported benchmark results.

### C. Evaluation Metrics

We report mean intersection over union (mIoU), mean class accuracy (mAcc), overall accuracy, mean Dice, foreground IoU, and foreground Dice where available. Because burned pixels occupy only a minority of the images, mIoU and mAcc are emphasized over overall accuracy. In the CBAS comparison table, we use the DCNet notation mPA for mean pixel accuracy; in the binary segmentation setting used here, it corresponds to the class-averaged accuracy reported as mAcc in our experiments.

### D. Comparison on EU_BA

Table I reports the quantitative comparison on EU_BA. The proposed method achieves the best performance among all compared methods, with 92.70% mIoU and 96.90% mAcc. Compared with UperNet, the strongest baseline in this table, the proposed method improves mIoU by 1.68 percentage points and mAcc by 0.52 percentage points. This indicates that the hybrid encoder and enhanced skip fusion improve segmentation performance under the complex scenes and class imbalance of EU_BA.

**TABLE I**

**QUANTITATIVE COMPARISON ON EU_BA**

| Method | mIoU (%) | mAcc (%) |
|---|---:|---:|
| Ours | **92.70** | **96.90** |
| UperNet | <u>91.02</u> | <u>96.38</u> |
| PGNet | 90.93 | 96.10 |
| SegFormer | 90.85 | 96.04 |
| PSPNet | 90.77 | 96.15 |
| BASNet | 90.72 | 95.43 |
| DeepLabV3+ | 90.60 | 95.44 |
| DCNet | 90.04 | 95.61 |
| GeleNet | 89.93 | 94.35 |
| PFAN | 87.78 | 92.62 |
| OCRNet | 87.40 | 92.55 |
| DANet | 87.13 | 92.64 |
| UNet | 86.70 | 92.90 |

Note: Best results are shown in bold, and second-best results are underlined.

### E. Comparison on CBAS

Table II reports the quantitative comparison on CBAS using the baseline results reported by DCNet [7]. The proposed method achieves 94.80% mIoU and 97.20% mPA/mAcc, which are higher than the DCNet-reported baselines. Compared with DCNet, the strongest baseline in this benchmark table, the proposed method improves mIoU by 1.90 percentage points and mPA/mAcc by 1.40 percentage points. This result on an external burned-area dataset suggests that the proposed architecture is not solely fitted to EU_BA, but is also effective under the image composition and foreground imbalance of CBAS.

**TABLE II**

**QUANTITATIVE COMPARISON ON CBAS USING DCNET-REPORTED BASELINES**

| Method | mIoU (%) | mPA (%) |
|---|---:|---:|
| Ours | **94.80** | **97.20** |
| DCNet [7] | <u>92.90</u> | <u>95.80</u> |
| PGNet [26] | 92.10 | 95.20 |
| OCRNet [14] | 91.50 | 94.90 |
| DeepLabV3+ [11] | 91.30 | 93.80 |
| DANet [15] | 90.90 | 94.20 |
| UperNet [16] | 90.90 | 94.60 |
| PFAN [28] | 90.80 | 94.00 |
| PSPNet [13] | 90.40 | 92.90 |
| BASNet [6] | 90.20 | 93.40 |
| UNet [10] | 89.80 | 93.30 |
| GeleNet [27] | 89.40 | 93.00 |
| SegFormer [12] | 88.90 | 93.40 |

Note: Baseline values are quoted from DCNet [7]. Best results are shown in bold, and second-best results are underlined after adding our method to the comparison.

### F. Ablation Study

Table III shows the ablation results on CBAS. We use CBAS as the component-ablation benchmark because it is an external burned area segmentation dataset from the DCNet study [7], allowing the effects of the hybrid encoder and skip-fusion modules to be examined outside the newly constructed EU_BA dataset. Starting from the original RWKV-UNet, adding the hybrid DINOv3-ConvNeXt and RWKV encoder improves mIoU from 91.97% to 92.82%. Adding the original PSAA skip enhancement further increases mIoU to 94.07% and mAcc to 96.47%, confirming that PSAA-style skip refinement is useful for burned area segmentation. Replacing the original PSAA channel recalibration component with the proposed CCMSE further improves performance to 94.80% mIoU and 97.20% mAcc. These results support the three main architectural claims: pretrained semantic features improve burned area discrimination, PSAA-style skip enhancement improves detail recovery, and CCMSE provides a stronger channel interaction mechanism than the original PSAA channel recalibration stage.

**TABLE III**

**ABLATION STUDY ON CBAS**

| Configuration | Hybrid Encoder | PSAA Skip | CCMSE | mIoU (%) | mAcc (%) |
|---|:---:|:---:|:---:|---:|---:|
| Original RWKV-UNet | - | - | - | 91.97 | 95.08 |
| Hybrid w/o skip enhancement | Yes | - | - | 92.82 | 95.29 |
| Hybrid + original PSAA | Yes | Yes | - | 94.07 | 96.47 |
| Hybrid + PSAA-CCMSE | Yes | Yes | Yes | **94.80** | **97.20** |

Note: The hybrid encoder denotes the DINOv3-ConvNeXt/RWKV-UNet encoder. CCMSE is introduced by replacing the original PSAA channel recalibration branch.

The comparison between "Hybrid + original PSAA" and "Hybrid + PSAA-CCMSE" is particularly important because PSAA is not originally proposed in this work. It shows that the proposed modification is not merely a reimplementation of PSAA, but a task-specific adaptation that improves burned area segmentation by introducing RWKV-based channel mixing. Additional optional ablations can further isolate internal components, such as removing SimAM, removing WDE, replacing CCMSE with conventional SE, and comparing single 3 x 3 or 1 x 1 convolution against the parallel refinement branch.

### G. Qualitative Analysis

Fig. 1 and Fig. 2 present qualitative comparisons on CBAS and EU_BA, respectively. To make the visual evidence more transparent, the displayed samples are selected from foreground-positive test patches by stratifying the burned-pixel ratio into sparse, small, medium, and large burned-area cases, and then ranking candidates in each stratum by the per-case foreground IoU margin between the proposed method and the strongest available baseline in the local prediction set. Patches with excessive no-data or black-border regions are excluded from the main qualitative figures. Therefore, the selected cases are intended to illustrate representative failure modes of the baselines rather than replace the aggregate quantitative results. The quantitative CBAS comparison in Table II follows the DCNet-reported benchmark values, whereas these qualitative examples are used for local visual error analysis.

![Fig. 1. Qualitative comparison on CBAS. White pixels indicate predicted burned areas.](qualitative_predictions/comparison/CBAS/CBAS_main_qualitative_comparison.png)

![Fig. 2. Qualitative comparison on EU_BA. White pixels indicate predicted burned areas.](qualitative_predictions/comparison/EU_BA/EU_BA_main_qualitative_comparison.png)

On CBAS, the selected cases cover sparse burned scars (`test_149`), small burned regions (`test_130`), medium fragmented scars (`test_013`), and a large irregular scar (`test_048`). The proposed method yields foreground IoU margins of 0.475, 0.233, 0.047, and 0.041 over the strongest locally available baseline prediction in these four cases, respectively; these per-case margins are used for visual error analysis rather than for the Table II ranking. The visual maps show that the proposed method better preserves small burned scars that are missed by several baselines, while maintaining more coherent interiors and cleaner boundaries in larger scar regions. On EU_BA, the selected cases (`EMSR760_AOI02_y5632_x3584`, `EMSR533_AOI01_y0_x5120`, `EMSR717_AOI02_y2048_x1536`, and `EMSR532_AOI01_y0_x906`) yield corresponding margins of 0.591, 0.122, 0.126, and 0.144. These examples suggest that the hybrid semantic-spatial encoder and PSAA-CCMSE skip fusion improve the recovery of small and fragmented burned scars and reduce some background-induced false responses under complex remote-sensing scenes.

For completeness, full-baseline qualitative comparison figures are also exported for supplementary inspection:

- CBAS full comparison: `qualitative_predictions/comparison/CBAS/CBAS_full_qualitative_comparison.png`
- EU_BA full comparison: `qualitative_predictions/comparison/EU_BA/EU_BA_full_qualitative_comparison.png`

### H. Reproducibility and Availability

To improve reproducibility, the experiments use fixed train/test partitions, a fixed random seed, explicit mask binarization, and pixel-level metric computation based on confusion matrices. The main training settings are reported in Section V-A, including the input size, optimizer, learning rate, weight decay, batch size, maximum epoch number, learning-rate schedule, and data augmentation. For EU_BA, the locally reproduced baseline comparison uses the same image resolution, binary class definition, train/test split, model-selection metric, and evaluation implementation across methods. For CBAS, the baseline values are not re-generated in our codebase; they are quoted from the DCNet benchmark setting [7], and our method is evaluated on the same reported CBAS train/test split.

The EU_BA dataset is planned for public release with image-mask pairs, split files, event/AOI identifiers, preprocessing notes, and evaluation scripts. The model implementation, configuration files, metric scripts, and qualitative-figure generation scripts will be prepared for release after removing machine-specific paths and documenting the required dependencies. Until the public release is finalized, the current manuscript interprets EU_BA as a newly constructed dataset evaluated under a controlled local protocol rather than as an already established public benchmark.

## VI. Discussion

The results show that the proposed method improves burned area segmentation on both the newly constructed EU_BA dataset and the public CBAS benchmark. This two-dataset evidence is important because burned scar appearance varies with background land cover, fire severity, illumination, and post-fire surface conditions. On EU_BA, the improvement over UperNet suggests that the model is effective under the multi-event European scenes represented by the proposed dataset. On CBAS, the improvement over the DCNet-reported best result further indicates that the same design remains competitive on an external burned-area benchmark. Therefore, the main contribution should be interpreted as a task-oriented architecture for post-fire single-date optical burned area segmentation, rather than as a dataset-specific tuning result.

The ablation study helps explain where the gain comes from. The hybrid encoder first improves the original RWKV-UNet baseline, indicating that frozen DINOv3-ConvNeXt features provide useful semantic priors for distinguishing burned surfaces from confusing dark or low-reflectance backgrounds. The subsequent improvement from PSAA-style skip enhancement shows that the skip pathway is not merely a detail shortcut; for burned scars, it must suppress irrelevant shallow textures while preserving fragmented spatial cues. Finally, replacing the original PSAA channel recalibration branch with CCMSE further improves mIoU and mAcc, supporting the use of RWKV-based channel mixing for stronger skip-feature interaction.

The qualitative results are consistent with the quantitative findings, but they should be interpreted cautiously. The selected cases show that the proposed method can recover small and fragmented burned scars that are missed by several baselines and can produce more coherent masks in large irregular burned regions. However, the current evidence is still based mainly on mIoU, mAcc, foreground IoU, and selected visual comparisons. Therefore, this paper does not claim a formally verified boundary-specific improvement. Boundary F1, trimap IoU, or contour-based metrics should be added in future work to directly quantify boundary localization.

The dataset contribution also has practical value. EU_BA is constructed from Copernicus EMS fire mapping products and Sentinel imagery, which provides a reliable source for supervised burned area segmentation and complements existing public benchmarks such as CBAS. Nevertheless, the current train/test design evaluates within-dataset performance rather than strict cross-dataset generalization. Future releases should include an explicit validation split, clear event-level metadata, and geographic or event-level holdout protocols so that model selection and generalization can be assessed more rigorously.

Several limitations remain. First, the EU_BA comparison is a controlled local reproduction, whereas the CBAS baseline comparison follows the experimental results reported by DCNet [7]. Therefore, the CBAS table should be interpreted as a literature-aligned benchmark comparison rather than a fully re-trained one-codebase comparison. Second, the current study focuses on post-fire single-date optical imagery; it does not address bitemporal change detection, active fire detection, or SAR-optical fusion. Third, difficult backgrounds such as cloud shadows, water bodies, bare soil, dark vegetation, and heterogeneous post-fire recovery stages require more detailed failure analysis before operational large-scale monitoring.

## VII. Conclusion

This paper presents a hybrid DINOv3-ConvNeXt and RWKV-UNet network for post-fire single-date optical burned area semantic segmentation. The model combines frozen semantic priors with long-range spatial modeling and introduces PSAA-CCMSE skip fusion for detail-aware skip-feature refinement. We also construct EU_BA, a burned area segmentation dataset based on Copernicus EMS fire mapping products and Sentinel imagery from Google Earth Engine. Experiments on CBAS and EU_BA demonstrate that the proposed method achieves higher metric values than the DCNet-reported CBAS baselines and the locally reproduced EU_BA baselines, with 94.80% mIoU on CBAS and 92.70% mIoU on EU_BA. Future work will focus on releasing EU_BA, extending evaluation to more geographic regions and event-level holdout protocols, adding boundary-specific metrics, and improving lightweight deployment for large-scale burned area monitoring.

## References

[1] E. Chuvieco *et al.*, "Historical background and current developments for mapping burned area from satellite Earth observation," *Remote Sens. Environ.*, vol. 225, pp. 45-64, 2019, doi: 10.1016/j.rse.2019.02.013.

[2] L. Knopp, M. Wieland, M. Rättich, and S. Martinis, "A deep learning approach for burned area segmentation with Sentinel-2 data," *Remote Sens.*, vol. 12, no. 15, Art. no. 2422, 2020, doi: 10.3390/rs12152422.

[3] Q. Zhang, L. Ge, R. Zhang, G. Metternicht, Z. Du, J. Kuang, and M. Xu, "Deep-learning-based burned area mapping using the synergy of Sentinel-1&2 data," *Remote Sens. Environ.*, vol. 264, Art. no. 112575, 2021, doi: 10.1016/j.rse.2021.112575.

[4] G. Laneve, M. Di Fonzo, V. Pampanoni, and R. Bueno Morles, "Progress and limitations in the satellite-based estimate of burnt areas," *Remote Sens.*, vol. 16, no. 1, Art. no. 42, 2024, doi: 10.3390/rs16010042.

[5] D. P. Roy, H. Huang, L. Boschetti, L. Giglio, L. Yan, H. K. Zhang, and Z. Li, "Landsat-8 and Sentinel-2 burned area mapping: A combined sensor multi-temporal change detection approach," *Remote Sens. Environ.*, vol. 231, Art. no. 111254, 2019, doi: 10.1016/j.rse.2019.111254.

[6] W. Bo, J. Liu, X. Fan, T. Tjahjadi, Q. Ye, and L. Fu, "BASNet: Burned area segmentation network for real-time detection of damage maps in remote sensing images," *IEEE Trans. Geosci. Remote Sens.*, vol. 60, pp. 1-13, 2022, doi: 10.1109/TGRS.2022.3197647.

[7] Y. Fu, W. Fang, and V. S. Sheng, "Burned area segmentation in optical remote sensing images driven by U-shaped multistage masked autoencoder," *IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens.*, vol. 17, pp. 10770-10780, 2024, doi: 10.1109/JSTARS.2024.3402122.

[8] T. Sui, Q. Huang, M. Wu, M. Wu, and Z. Zhang, "BiAU-Net: Wildfire burnt area mapping using bi-temporal Sentinel-2 imagery and U-Net with attention mechanism," *Int. J. Appl. Earth Observ. Geoinf.*, vol. 132, Art. no. 104034, 2024, doi: 10.1016/j.jag.2024.104034.

[9] D. R. Cambrin, L. Colomba, and P. Garza, "Magnifier: A multi-grained neural network-based architecture for burned area delineation," *IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens.*, 2025, doi: 10.1109/JSTARS.2025.3565819.

[10] O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional networks for biomedical image segmentation," in *Medical Image Computing and Computer-Assisted Intervention--MICCAI 2015*, LNCS, vol. 9351, pp. 234-241, 2015, doi: 10.1007/978-3-319-24574-4_28.

[11] L.-C. Chen, Y. Zhu, G. Papandreou, F. Schroff, and H. Adam, "Encoder-decoder with atrous separable convolution for semantic image segmentation," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, pp. 801-818, 2018.

[12] E. Xie, W. Wang, Z. Yu, A. Anandkumar, J. M. Alvarez, and P. Luo, "SegFormer: Simple and efficient design for semantic segmentation with transformers," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2021.

[13] H. Zhao, J. Shi, X. Qi, X. Wang, and J. Jia, "Pyramid scene parsing network," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, pp. 2881-2890, 2017, doi: 10.1109/CVPR.2017.660.

[14] Y. Yuan, X. Chen, and J. Wang, "Object-contextual representations for semantic segmentation," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, pp. 173-190, 2020, doi: 10.1007/978-3-030-58539-6_11.

[15] J. Fu, J. Liu, H. Tian, Y. Li, Y. Bao, Z. Fang, and H. Lu, "Dual attention network for scene segmentation," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, pp. 3146-3154, 2019, doi: 10.1109/CVPR.2019.00326.

[16] T. Xiao, Y. Liu, B. Zhou, Y. Jiang, and J. Sun, "Unified perceptual parsing for scene understanding," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, pp. 418-434, 2018, doi: 10.1007/978-3-030-01228-1_26.

[17] C. Huo, K. Chen, S. Zhang, Z. Wang, H. Yan, J. Shen, Y. Hong, G. Qi, H. Fang, and Z. Wang, "When remote sensing meets foundation model: A survey and beyond," *Remote Sens.*, vol. 17, no. 2, Art. no. 179, 2025, doi: 10.3390/rs17020179.

[18] O. Simeoni *et al.*, "DINOv3," arXiv:2508.10104, 2025. [Online]. Available: https://arxiv.org/abs/2508.10104

[19] Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell, and S. Xie, "A ConvNet for the 2020s," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, pp. 11976-11986, 2022, doi: 10.1109/CVPR52688.2022.01167.

[20] J. Jiang, J. Zhang, W. Liu, M. Gao, X. Hu, Z. Xue, Y. Liu, and S. Yan, "RWKV-UNet: Improving UNet with long-range cooperation for effective medical image segmentation," arXiv:2501.08458, 2025, doi: 10.48550/arXiv.2501.08458.

[21] J. Zheng, A. Shao, Y. Yan, J. Wu, and M. Zhang, "Remote sensing semantic segmentation via boundary supervision-aided multiscale channelwise cross attention network," *IEEE Trans. Geosci. Remote Sens.*, vol. 61, pp. 1-14, 2023, doi: 10.1109/TGRS.2023.3292112.

[22] L.-Y. Kong, B. Yang, R. Chang, J. Luo, H. Pu, and Y. Pi, "Context-aware and semantic-guided adaptive filtering network for infrared small target detection," *IEEE Trans. Geosci. Remote Sens.*, vol. 64, pp. 1-12, 2026, doi: 10.1109/TGRS.2025.3646255.

[23] L. Yang, R.-Y. Zhang, L. Li, and X. Xie, "SimAM: A simple, parameter-free attention module for convolutional neural networks," in *Proc. Int. Conf. Mach. Learn. (ICML)*, vol. 139, pp. 11863-11874, 2021.

[24] European Commission, Joint Research Centre, "Copernicus Emergency Management Service (CEMS) Rapid Mapping," 2018-2026. [Online]. Available: https://data.jrc.ec.europa.eu/collection/id-0072

[25] N. Gorelick, M. Hancher, M. Dixon, S. Ilyushchenko, D. Thau, and R. Moore, "Google Earth Engine: Planetary-scale geospatial analysis for everyone," *Remote Sens. Environ.*, vol. 202, pp. 18-27, 2017, doi: 10.1016/j.rse.2017.06.031.

[26] B. Liu, J. Hu, X. Bi, W. Li, and X. Gao, "PGNet: Positioning guidance network for semantic segmentation of very-high-resolution remote sensing images," *Remote Sens.*, vol. 14, no. 17, Art. no. 4219, 2022, doi: 10.3390/rs14174219.

[27] G. Li, Z. Bai, Z. Liu, X. Zhang, and H. Ling, "Salient object detection in optical remote sensing images driven by transformer," *IEEE Trans. Image Process.*, vol. 32, pp. 5257-5269, 2023, doi: 10.1109/TIP.2023.3314285.

[28] T. Zhao and X. Wu, "Pyramid feature attention network for saliency detection," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, pp. 3085-3094, 2019, doi: 10.1109/CVPR.2019.00320.

[29] A. Haar, "Zur Theorie der orthogonalen Funktionensysteme," *Math. Ann.*, vol. 69, no. 3, pp. 331-371, 1910, doi: 10.1007/BF01456927.

[30] European Space Agency, "S2 mission," *SentiWiki: Copernicus Sentinel-2*, accessed Jul. 14, 2026. [Online]. Available: https://sentiwiki.copernicus.eu/web/s2-mission
