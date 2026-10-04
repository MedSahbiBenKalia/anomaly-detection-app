<h1 align="center">Dental X-ray Anomaly Detection</h1>
<p align="center"><b>An end-to-end deep learning pipeline that turns a raw panoramic dental X-ray into a per-tooth diagnosis.</b></p>

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/U--Net-ResNet--34-blue" />
  <img src="https://img.shields.io/badge/EfficientNet--B3-classifier-green" />
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white" />
  <img src="https://img.shields.io/badge/Weights%20%26%20Biases-FFBE00?logo=weightsandbiases&logoColor=black" />
  <img src="https://img.shields.io/badge/dataset-DENTEX%20(MICCAI%202023)-orange" />
</p>

<p align="center">
  <img src="docs/images/hero-pipeline-results.png" alt="From panoramic X-ray to per-tooth diagnosis" width="900"/>
</p>

> End-of-year engineering project, INSAT (University of Carthage), 2025/2026.
> Full report: [`docs/report.pdf`](docs/report.pdf) <!-- TODO: add the PDF, or remove this line -->

> ⚠️ **Research prototype, not a medical device.** It is designed as a screening aid and must not replace clinical judgment.

---

## TL;DR

| | |
|---|---|
| **Input → Output** | Raw panoramic X-ray → one label per tooth: *Normal, Caries, Deep Caries, Impacted, Periapical Lesion* |
| **Stage 1: Segmentation** | U-Net + ResNet-34 (ImageNet), 33 classes (32 FDI teeth + background): **Dice 0.8395, IoU 0.7297** |
| **Stage 2: Classification** | EfficientNet-B3 on engineered 3-channel tooth crops, with weighted sampling + focal loss |
| **End-to-end test** | 50 unseen X-rays, 1,457 teeth: **macro F1 0.575**; Impacted F1 **0.887**, Normal F1 **0.872** |
| **Key finding** | A one-stage YOLO11l baseline reached only 0.37 precision / 0.37 recall, which motivated the two-stage design |
| **Hard part** | Severe class imbalance: 17,001 Normal crops vs. 133 Periapical Lesion (~128:1) |

---

## Why two stages?

Reading a panoramic X-ray is slow, subjective and error-prone. Automating it means solving two coupled problems:

1. **Segmentation:** isolate up to 32 crowded teeth that share borders and intensity.
2. **Diagnosis:** classify subtle pathologies (a lesion can be ~15×15 px on a 1024×2041 image) under extreme class imbalance.

I first tried the obvious approach, **YOLO11l on the full X-ray**. It reached **0.37 precision and 0.37 recall**. Small lesions get diluted as the whole jaw is compressed through the network, capacity is spread over bone and background, and rare classes are drowned out.

<p align="center">
  <img src="docs/images/yolo-failure.png" alt="YOLO predictions (left) vs. ground truth (right)" width="850"/>
</p>
<p align="center"><i>YOLO11l predictions (left) vs. ground truth (right): the one-stage baseline misses most lesions.</i></p>

Decoupling the problems fixes this. The classifier sees one clean, full-resolution tooth at a time, and imbalance can be handled directly at crop level. This follows the segmentation-first idea of the DENTEX 2023 winning team.

---

## Pipeline

<p align="center">
  <img src="docs/images/pipeline-architecture.png" alt="End-to-end pipeline architecture" width="500"/>
</p>

| # | Stage | What it does |
|---|---|---|
| 1 | **Tooth segmentation** | U-Net + ResNet-34 produces a 33-class pixel mask |
| 2 | **Crop extraction** | Connected-component analysis keeps the largest blob per tooth, drops noise |
| 3 | **RGB feature engineering** | Each crop becomes a 224×224 three-channel composite (CLAHE / mask / context) |
| 4 | **Anomaly classification** | EfficientNet-B3 assigns one of 5 labels per tooth |

---

## Dataset

[DENTEX](https://arxiv.org/abs/2305.19112) (MICCAI 2023): panoramic X-rays from three Turkish hospitals, one standardised acquisition protocol, 1024×2041 grayscale. <!-- TODO: add the dataset download link -->

- **Segmentation:** quadrant-enumeration subset, 634 images → 539 train / 63 val / 32 test
- **Anomaly detection:** fully annotated subset, 705 images. **50 X-rays were held out before any processing** to prevent leakage between the two stages. The remaining images were cropped, and the crops split 85/15 into train/val.

<p align="center">
  <img src="docs/images/dataset-annotated-xray.png" alt="A fully annotated panoramic X-ray" width="850"/>
</p>

<table align="center">
  <tr>
    <td align="center"><img src="docs/images/class-caries.png" height="200"/><br/><b>Caries</b></td>
    <td align="center"><img src="docs/images/class-deep-caries.png" height="200"/><br/><b>Deep caries</b></td>
    <td align="center"><img src="docs/images/class-periapical.png" height="200"/><br/><b>Periapical lesion</b></td>
    <td align="center"><img src="docs/images/class-impacted.png" height="200"/><br/><b>Impacted</b></td>
  </tr>
</table>

### Severe class imbalance

| Class | Crops | Share |
|---|---:|---:|
| Normal | 17,001 | 83.21 % |
| Caries | 2,135 | 10.45 % |
| Impacted | 678 | 3.32 % |
| Deep Caries | 484 | 2.37 % |
| Periapical Lesion | 133 | 0.65 % |

<p align="center">
  <img src="docs/images/class-distribution.png" alt="Class distribution" width="700"/>
</p>

A naive model would predict *Normal* for everything and still reach ~83 % accuracy, which is clinically useless.

---

## Stage 1: Tooth segmentation

Two U-Nets, both trained with `Dice + Cross-Entropy`, on 2× NVIDIA T4 (images resized to 512×1024, Albumentations pipeline):

| Model | F1 (Dice) | Precision | Recall | IoU |
|---|---:|---:|---:|---:|
| SimpleUNet (from scratch) | 0.72 | 0.75 | 0.71 | 0.58 |
| **U-Net + ResNet-34 (ImageNet)** | **0.8395** | **0.8384** | **0.8460** | **0.7297** |
| Improvement | +11.95 % | +8.84 % | +13.60 % | +14.97 % |

Transfer learning is the biggest single gain: nearly 12 F1 points from swapping the encoder. The from-scratch model also overfit earlier (early stopping at epoch 48).

<p align="center">
  <img src="docs/images/segmentation-comparison.png" alt="SimpleUNet (top) vs. U-Net + ResNet-34 (bottom)" width="850"/>
</p>
<p align="center"><i>Same test image. Top: SimpleUNet (fragmented boundaries, missed teeth). Bottom: U-Net + ResNet-34 (clean masks).</i></p>

**Augmentations designed for dental radiographs:** affine with a *constant black border* (avoids "ghost teeth" artefacts), grid distortion, CLAHE, brightness/contrast, Gaussian noise. Masks are resized with nearest-neighbour so class labels are never corrupted.

---

## Stage 2: From masks to diagnosis

### Robust crop extraction

The first approach (min/max pixel coordinates per tooth class) failed: one stray pixel on the wrong side of the jaw produced crops of **over 1,500 px** spanning half the mouth. The fix was **connected-component analysis**: keep the largest blob, discard the rest, and drop masks under 200 px as micro-noise. Crops are labelled by greedy IoU matching (≥ 0.50) against expert boxes.

<p align="center">
  <img src="docs/images/crop-extraction-fix.png" alt="Naive bounding boxes vs. connected-component crops" width="800"/>
</p>

### Three-channel feature engineering

Instead of repeating a grayscale channel three times, each crop becomes a composite of three *different* signals:

| Channel | Content | Purpose |
|---|---|---|
| 1 | CLAHE-enhanced crop | Makes subtle enamel/dentine/bone textures visible |
| 2 | Binary tooth mask | Explicit attention map of the tooth under analysis |
| 3 | CLAHE crop, 100 % inside the mask, **20 %** brightness outside | Focus on the tooth while keeping neighbouring context |

<p align="center">
  <img src="docs/images/rgb-three-channel.png" alt="Three-channel composite" width="800"/>
</p>

All composites are precomputed offline as lossless **PNG** (JPEG would destroy the sharp mask edges) to avoid data-loading bottlenecks.

### Classifier and imbalance strategy

EfficientNet-B3 (ImageNet) with a custom head (LayerNorm → GELU → Dropout 0.3 → 5 logits). Two complementary tools handle the imbalance:

**Weighted random sampling:** weights reflect frequency *and* clinical importance. The Periapical weight (3.5) is deliberately kept well below the inverse-frequency ceiling (~11.6×) to avoid memorising 100 samples.

| Class | Train samples | Sampling weight | Focal α |
|---|---:|---:|---:|
| Normal | 13,421 | 1.0 | 0.285 |
| Caries | 1,684 | 1.5 | 0.803 |
| Impacted | 446 | 2.5 | 1.559 |
| Deep Caries | 395 | 2.8 | 1.657 |
| Periapical Lesion | 100 | 3.5 | 3.293 |

**Focal loss** (γ = 2, α from normalised inverse-square-root frequencies) down-weights easy Normal examples.

**Progressive unfreezing** (4 stages, 40 epochs) avoids catastrophic forgetting of the ImageNet features:

| Stage | Unfrozen | Epochs | LR head | LR backbone |
|---:|---|---:|---:|---:|
| 1 | Head only | 4 | 3e-3 | 0 |
| 2 | Head + top blocks | 6 | 1e-3 | 1e-4 |
| 3 | Head + top + mid-high blocks | 8 | 5e-4 | 5e-5 |
| 4 | Full network | 22 | 2e-4 | 1e-5 |

Domain-aware augmentation also applies here. Notably there is **no vertical flip**, because teeth have a fixed crown-up/root-down orientation.

<p align="center">
  <img src="docs/images/classifier-f1-curves.png" alt="Validation macro F1 curves" width="700"/>
</p>

---

## End-to-end results

Evaluated on **50 strictly unseen panoramic X-rays (1,457 teeth)**.

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Impacted | 0.8947 | 0.8793 | **0.8870** | 58 |
| Normal | 0.9148 | 0.8332 | **0.8721** | 1,211 |
| Periapical Lesion | 0.4375 | 0.4667 | 0.4516 | 15 |
| Caries | 0.3008 | 0.4805 | 0.3700 | 154 |
| Deep Caries | 0.2286 | 0.4211 | 0.2963 | 19 |
| **Macro average** | **0.5553** | **0.6161** | **0.5754** | 1,457 |

<p align="center">
  <img src="docs/images/confusion-matrices.png" alt="Confusion matrices on the 50 test X-rays" width="850"/>
</p>

**What the confusion matrix shows**
- **Impacted** is easy: it has a distinctive structural footprint.
- **Caries:** about 48 % are predicted as Normal, since early lesions are subtle on panoramic views.
- **Deep Caries** is confused with Caries (0.16) and Normal (0.42). The boundary between the two is ambiguous even for clinicians, and DENTEX reports the same difficulty.
- **Periapical Lesion** scores above Deep Caries despite only 15 test samples, suggesting sampling + focal loss partly compensate for data scarcity.

### Context: DENTEX 2023

| Method | AR | AP |
|---|---:|---:|
| He L. (rank 1) | 0.592 | 54.31 |
| Mei S. (rank 2) | 0.597 | 56.72 |
| Hamamci I. (baseline) | 0.691 | 60.20 |
| Choi K. | 0.759 | 57.30 |
| *This pipeline* | *0.616* | *55.5* |

---

## Key lessons

1. **Transfer learning is essential on small medical datasets** (+12 F1 points from a pretrained encoder).
2. **One-stage detection fails on micro-lesions:** the YOLO experiment was a necessary, informative failure.
3. **Post-processing matters as much as the model:** connected-component filtering made the crops usable.
4. **Data quantity for minority classes is the real bottleneck,** not architecture.

## Limitations

- Rare classes: 133 Periapical and 484 Deep Caries crops in total; only **15** and **19** in the test set, so those metrics have high variance.
- Caries vs. Deep Caries is inherently ambiguous on panoramic views.
- **Error propagation:** the pipeline is strictly sequential, so a missed or noisy segmentation is never corrected downstream.
- Trained and evaluated on one dataset (single hospital group, single X-ray unit). Generalisation to other devices is untested.
- Panoramic X-rays alone are not conclusive for caries or periapical lesions; this is a screening tool.

## Future work

- [ ] Synthetic minority-class crops (GANs / diffusion models)
- [ ] Instance segmentation (Mask R-CNN / Mask DINO) to replace connected-component post-processing
- [ ] Joint end-to-end training of both stages
- [ ] Diffusion-based classifier for subtle, low-contrast findings
- [ ] Multi-modal inputs (bitewing, periapical, CBCT)

---

## Tech stack

PyTorch (`nn.DataParallel`, AMP), `segmentation_models_pytorch`, EfficientNet-B3, Ultralytics YOLO11 (baseline), OpenCV, Albumentations, Weights & Biases. Trained on 2× NVIDIA T4.


## References

DENTEX benchmark (Hamamci et al., [arXiv:2305.19112](https://arxiv.org/abs/2305.19112)) · U-Net (Ronneberger et al., 2015) · ResNet (He et al., CVPR 2016) · EfficientNet (Tan & Le, 2019) · Focal Loss (Lin et al., ICCV 2017) · YOLO (Redmon et al., CVPR 2016). Full bibliography in the report.

## Authors

**Mohamed Sahbi Ben Kalaia**.