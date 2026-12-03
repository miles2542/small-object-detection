<h1 align="center">DSEB 65A - Group 1 - Tiny Object Detection in Aerial Imagery</h1>

Aerial imagery makes it possible to survey roads, buildings, and coastlines in a single frame, but people and vehicles may occupy only a few pixels. Downsampling can compress these objects into roughly one feature-map cell, and a small box shift can determine whether a detection counts as correct. This project starts by measuring the scale and class distribution of AI-TOD-v2, then benchmarks two YOLO detectors, tests ways to preserve spatial detail during training and inference, and uses size-specific metrics and error analysis to explain the accuracy and latency trade-offs.

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-Training-EE4C2C?style=flat-square&amp;logo=pytorch&amp;logoColor=white">
  <img alt="Ultralytics YOLO" src="https://img.shields.io/badge/Ultralytics-YOLO-3B5CCC?style=flat-square&amp;logo=ultralytics&amp;logoColor=white">
  <img alt="Kaggle dual Tesla T4" src="https://img.shields.io/badge/Kaggle-Dual%20T4-086A91?style=flat-square&amp;logo=kaggle&amp;logoColor=white">
  <img alt="uv package manager" src="https://img.shields.io/badge/uv-Environment-6844A3?style=flat-square&amp;logo=uv&amp;logoColor=white">
</p>

## Table of Contents

1. [Project Workflow](#1-project-workflow)
2. [Dataset and Preparation](#2-dataset-and-preparation)
3. [Model Design and Interventions](#3-model-design-and-interventions)
4. [Evaluation Protocol](#4-evaluation-protocol)
5. [Results and Interpretation](#5-results-and-interpretation)
6. [Qualitative Visual Demo](#6-qualitative-visual-demo)
7. [End-to-End Pipeline Execution (Reproducibility Guide)](#7-end-to-end-pipeline-execution-reproducibility-guide)
8. [Repository Map and Supplementary Notes](#8-repository-map-and-supplementary-notes)
9. [Authors and License](#9-authors-and-license)

## 1. Project Workflow

We train both detector families on the same official training partition and score them on the same validation images. The pipeline first establishes what the models see, then varies the detection head, loss, or inference path. The final stages preserve the original image coordinates so the accuracy, inference costs, and error types are comparable.

[![Six-stage workflow with aerial annotations, split counts, prediction grids, inference paths, AP size tiers, and sample TIDE errors](assets/readme/project_flow.png)](assets/readme/project_flow.png)

## 2. Dataset and Preparation

### 2.1 What the detectors see

AI-TOD-v2 contains 800 × 800 aerial frames. Its eight categories are airplane, bridge, storage tank, ship, swimming pool, vehicle, person, and windmill. Each COCO-format annotation associates an image and category ID with a bounding box in source pixels. We describe scale using the square root of the box area, or the side length of an equal-area square.

In the train-plus-validation audit, the median target scale is **11.83 px** and **86.54%** of valid boxes are at most 16 px by that measure. Vehicles make up **87.47%** of raw annotations, while windmills account for **0.07%**. The detector must preserve enough detail for tiny targets while learning classes with far fewer examples. The dataset analysis gives the class-by-size counts and box geometry, and the upstream repository provides the dataset release. [Dataset analysis](docs/dataset_analysis.md) · [AI-TOD-v2 upstream](https://github.com/Chasel-Tsui/mmdet-aitod)

![Four aerial targets shown in native context and at pixel-level zoom](docs/figures/aitodv2_scale_montage.png)

*The montage uses exclusive size ranges for display and omits seven targets larger than 64 px. Benchmark AP uses the closed area ranges defined in the evaluation protocol.*

### 2.2 How the splits are built

| Data | Images | Raw annotations | Valid boxes | Role |
| --- | ---: | ---: | ---: | --- |
| Official training partition | 11,214 | 301,534 | 301,494 | Fit model weights |
| Official validation partition | 2,804 | 75,091 | 75,082 | Evaluate the reported comparisons |
| Train + validation audit | 14,018 | 376,625 | 376,576 | Describe class and size distributions |

The full pipeline takes all images from each official partition. The mini workflow selects **1,000 train** and **200 validation** images from their respective partitions with seed **42**. It samples whole frames, keeping the objects in one scene together. It seeds images containing rare classes first, then greedily adds images that make the subset's class frequencies and size-bin frequencies closer to those of the parent split. Sampling uses five exclusive bins with cutoffs at 8, 16, 32, and 64 px. The score weights class-frequency error twice as heavily as size-frequency error. The resulting distributions show how closely the development subset represents the parent split. [Subset sampler](src/data/subset.py) · [Stratification audit](src/eval/audit.py)

For training, the converter clips boxes to image bounds, rejects invalid boxes, maps class names to the eight YOLO IDs, and writes normalized center coordinates, width, and height for each image. Evaluation uses the original COCO image and category IDs with pixel-space boxes. This lets predictions from native, upscaled, and sliced inference be scored against the same validation ground truth. [COCO-to-YOLO converter](src/data/converter.py)

### 2.3 Why a few pixels matter

A stride of 8 places an 8 px object across roughly one feature-map position per axis. A stride of 4 gives it roughly two positions per axis. Localization is just as sensitive. For two squares of side length $s$ displaced by $d$ pixels on both axes, their intersection over union (IoU) is

```math
\mathrm{IoU}(s,d)=\frac{(s-d)^2}{2s^2-(s-d)^2}, \qquad 0\leq d\leq s.
```

A 2 px diagonal shift gives **0.47 IoU** for a 10 px square and **0.92 IoU** for a 100 px square. This motivates testing a finer feature grid and a loss that still compares box centers and sizes when overlap is small.

## 3. Model Design and Interventions

### 3.1 Full-frame baselines

At 800 × 800 input, both baselines predict from P3, P4, and P5, whose spatial grids are 100 × 100, 50 × 50, and 25 × 25. The backbone extracts features at increasingly coarse strides. The neck passes coarse context down to finer grids through upsampling and concatenation, then sends the fused detail back toward the coarser grids. A detection head predicts boxes and classes at all three scales.

**YOLOv8s** uses C2f blocks and spatial pyramid pooling fast (SPPF). It learns class scores and box-side distributions through separate branches. Task-Aligned Assignment selects positive examples during training. At inference, it decodes the distributions into boxes and uses class-aware non-maximum suppression (NMS) to remove redundant detections. The upstream overview describes the YOLOv8 family. [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/)

[![YOLOv8s input frame, C2f backbone, P3–P5 feature fusion, decoupled head, and NMS-filtered sample output](assets/readme/yolov8s_architecture.png)](assets/readme/yolov8s_architecture.png)

**YOLO26s** uses C3k2 blocks, SPPF, and C2PSA attention. It regresses box distances directly and trains one-to-many and one-to-one branches. The native end-to-end inference path uses the one-to-one branch and selects top-scoring detections without a separate NMS pass. Its comparison with YOLOv8s measures the effect of changing detector generations together, including the backbone, head, and assignment strategy. The upstream overview explains Small-Target-Aware Label Assignment (STAL) and the inference modes. [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/)

[![YOLO26s input frame, C3k2 backbone with C2PSA, P3–P5 feature fusion, dual training heads, and one-to-one sample output](assets/readme/yolo26s_architecture.png)](assets/readme/yolo26s_architecture.png)

*Both figures show the same AI-TOD-v2 validation frame and a selection of actual detections from the corresponding COCO-pretrained checkpoint. These panels illustrate the flow from pixels to boxes. The results below use the AI-TOD-v2-trained checkpoints.*

### 3.2 Where we intervene

The experiments test whether the detector benefits from a finer prediction grid during training, a larger full-frame input, or overlapping tiles at inference. Weighted Boxes Fusion is also available for combining prediction streams after inference.

[![Four illustrated paths for P2 plus NWD training, whole-frame upscaling, SAHI slicing, and optional Weighted Boxes Fusion](assets/readme/experiment_paths.png)](assets/readme/experiment_paths.png)

#### Training with P2 and NWD

P2 taps a stride-4 backbone stage, fuses it with the top-down neck, and produces a 200 × 200 prediction grid. It adds that grid to P3–P5. NWD changes box supervision. Represent each box with the vector of its center and half-sizes, $u=(x,y,w/2,h/2)$. For the corresponding axis-aligned Gaussians, the Wasserstein distance is the Euclidean distance between the vectors. The training code blends the resulting NWD loss with Complete IoU (CIoU).

```math
L_{\mathrm{NWD}}=1-\exp\!\left(-\frac{\lVert u_{\mathrm{pred}}-u_{\mathrm{gt}}\rVert_2}{C}\right),\qquad
L_{\mathrm{box}}=\alpha L_{\mathrm{CIoU}}+(1-\alpha)L_{\mathrm{NWD}},
\quad \alpha=0.5,\ C=12.8\,\mathrm{px}.
```

The reported P2 + NWD variants apply both changes together. The model configurations show the new P2 connections, and the loss bridge shows how the blend is evaluated in pixel space while retaining the auxiliary regression term. The CLI option `--nwd-ratio` sets the CIoU weight. [P2 model configurations](configs/models) · [Training loss bridge](src/models/loss_bridge.py)

#### Changing the inference input

- **Full-frame upscaling** feeds a 1280 × 1280 image to the same 800 px-trained checkpoints. A target covers a larger area on the input grid while keeping the surrounding scene visible. The inference code maps predictions back to the source frame.
- **Slicing Aided Hyper Inference (SAHI)** runs the detector on 512 × 512 tiles and a full-frame pass. Tile predictions are shifted to their source coordinates and merged per class with GreedyNMM at merge IoU 0.60. This cross-tile merge also applies to YOLO26s.

![SAHI geometry with four 512 px tiles, a 224 px edge-aligned overlap and an example object at a tile boundary](docs/figures/sahi_slicing_illustration.png)

*The configured overlap of 0.20 gives* **102 px nominal overlap** *after rounding down. Edge alignment places the second tile at* **800 − 512 = 288 px**, *making the realized overlap* **512 − 288 = 224 px** *on each axis.*

The inference notes describe the resize and slice settings, plus how the timers and prediction exports are implemented. [SAHI and high-resolution inference notes](docs/sahi_sliced_inference.md)

#### Optional prediction fusion

**Weighted Boxes Fusion (WBF)** groups overlapping boxes of the same class from aligned detector outputs or test-time augmentations (`src/postprocess/ensemble.py`, `src/postprocess/tta.py`) and computes confidence-weighted coordinates to produce a single representative box per cluster (`IoU_cluster = 0.50`, `conf_floor = 0.001`). We fully implemented, evaluated, and timed WBF on the 2,804-image validation split under the same protocol as all other configurations, then intentionally excluded it from the final report to keep the report focused on single-detector interventions (high-resolution resizing, SAHI, and P2 + NWD). The measured results and rationale are summarized in [Section 5.5](#55-multi-model-weighted-boxes-fusion-wbf-and-why-it-was-excluded-from-the-report). [Weighted Boxes Fusion implementation](src/postprocess/wbf.py) · [Ensemble runner](src/postprocess/ensemble.py) · [WBF unit tests](tests/test_postprocess_wbf.py)

## 4. Evaluation Protocol

**AP** is COCO average precision across ten IoU thresholds from 0.50 to 0.95 and 101 recall points. **AP50** and **AP75** use single IoU thresholds. The evaluation retains candidates down to a confidence of 0.001 and caps AP at 1,500 detections per image under the AI-TOD protocol. Predictions and ground truth use original image coordinates.

| Metric | Ground-truth area (px²) | Equivalent square side |
| --- | ---: | ---: |
| APvt · very tiny | [0, 64] | ≤8 px |
| APt · tiny | [64, 256] | 8–16 px |
| APs · small | [256, 1,024] | 16–32 px |
| APm · medium | [1,024, 10¹⁰] | ≥32 px |

Exact boundaries belong to both adjacent AP bins. All-scale AP averages across supported classes and IoU thresholds. The evaluator drops invalid annotations and keeps the original image and category IDs. The evaluation guide explains boundary membership, image coverage, and how the evaluator checks the annotation and prediction files. [Evaluation guide](docs/evaluation/README.md)

To understand where AP is lost, we also run TIDE. It estimates the AP50 gain from fixing each of six error types independently. We read these oracle gains alongside end-to-end inference latency, so an accuracy gain can be weighed against the time spent preparing, processing, and merging detections.

## 5. Results and Interpretation

### 5.1 Overall AP masks the smallest-object gap

We begin with the native 800 px input to see whether aggregate AP reflects performance at the smallest scale. Validation AP is shown on a 0–1 scale. From medium to very tiny, AP falls by 81.2% for YOLOv8s and 68.1% for YOLO26s. At the very-tiny scale, YOLO26s leads YOLOv8s by **5.63 percentage points**, compared with a **0.24 percentage-point** difference in all-scale AP.

| 800 px full-frame configuration | AP | AP50 | AP75 | APm | APs | APt | APvt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8s | 0.2689 | 0.5905 | 0.1993 | 0.4644 | 0.3514 | 0.2507 | 0.0874 |
| YOLO26s | **0.2713** | 0.5900 | 0.1989 | 0.4499 | 0.3428 | 0.2558 | **0.1437** |
| YOLOv8s-P2 + NWD | 0.2675 | 0.5892 | 0.1898 | 0.4445 | 0.3379 | 0.2537 | 0.1117 |
| YOLO26s-P2 + NWD | 0.2667 | 0.5769 | 0.2036 | 0.4533 | 0.3333 | 0.2554 | 0.1355 |

P2 + NWD increases YOLOv8s APvt by **2.43 pp** (27.8% relative) and decreases YOLO26s APvt by **0.82 pp**. Both configurations have slightly lower overall AP than their baselines. The combined intervention and training recipe leave the individual contributions of P2 and NWD unresolved. The full validation matrix records the size-bin scores and timing for each model variant. [Full validation matrix](docs/benchmarks/micro_scale_evaluation_matrix.md)

### 5.2 Can higher-resolution inference close the gap?

We next change how the same trained checkpoints see the image. Whole-frame resizing keeps the surrounding scene in view. Slicing changes the context seen by each prediction and adds a merge step.

| Full-image inference pipeline | AP | AP50 | AP75 | APt | APvt | ms/image | FPS | Wall time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8s · 800 | 0.2689 | 0.5905 | 0.1993 | 0.2507 | 0.0874 | 42.1 | 23.8 | 118.0 |
| YOLO26s · 800 | 0.2713 | 0.5900 | 0.1989 | 0.2558 | **0.1437** | **38.2** | **26.2** | **107.1** |
| YOLOv8s · 1280 | 0.2703 | 0.5901 | 0.2058 | 0.2641 | 0.1049 | 155.9 | 6.41 | 437.2 |
| YOLO26s · 1280 | **0.2721** | 0.5965 | 0.2055 | 0.2718 | 0.1215 | 71.1 | 14.07 | 199.3 |
| YOLOv8s · SAHI | 0.2283 | 0.5177 | 0.1564 | 0.2073 | 0.0646 | 173.2 | 5.77 | **485.69** |
| YOLO26s · SAHI | 0.2338 | 0.5201 | 0.1649 | 0.2110 | 0.0966 | 159.4 | 6.27 | **446.88** |

The wall-time column covers the reported 2,804-image inference workload. The SAHI timer spans slicing, tile and full-frame prediction, coordinate remapping and merging. JSON serialization and subsequent COCO/TIDE evaluation sit outside that timed call. The matrix also lists evaluator timings and separate SAHI runs for the P2 models. YOLO26s-P2 + NWD with SAHI takes **534.36 s**. The timing matrix records the full-validation runs, and the timer implementation defines the measured interval. [SAHI timer](src/infer/sahi.py) · [Timing matrix](docs/benchmarks/micro_scale_evaluation_matrix.md)

Upscaling to 1280 raises YOLOv8s APvt by **1.75 pp** and lowers YOLO26s APvt by **2.22 pp**. YOLO26s at 1280 gives the highest overall AP by a margin of 0.08 pp over its 800 px baseline, with throughput falling from 26.2 to 14.07 FPS. SAHI lowers overall and very-tiny AP for both baselines. Reduced crop context, truncated boundary objects and merge errors are possible explanations. The reported study tests one tile and overlap setting.

![Speed versus very-tiny AP, with full pipeline measurements and inference-only P2 measurements in separate panels](assets/readme/speed_accuracy.png)

*The report lists **55.4 ms/image (18.0 FPS)** for YOLOv8s-P2 + NWD and **51.0 ms/image (19.6 FPS)** for YOLO26s-P2 + NWD. Those are inference-only pass measurements. The full-frame and SAHI numbers above describe the full-image inference pipeline.*

### 5.3 Very-tiny errors increasingly involve localization and classification

TIDE groups detection failures into localization, classification, combined localization and classification, duplicates, background, and missed detections. The analysis uses foreground IoU 0.50 and background IoU 0.10. The upstream TIDE project defines the independent corrections used to estimate each oracle gain. [TIDE](https://github.com/dbolya/tide)

![TIDE oracle gains by size for YOLOv8s, showing rising localization and classification impact at the smallest scale](assets/readme/tide_scale.png)

| YOLOv8s baseline size | TIDE AP50 | Localization (pp) | Classification (pp) | Background (pp) | Missed (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Medium | 0.48389 | 1.854 | 0.010 | 18.713 | 9.290 |
| Small | 0.47797 | 2.086 | 1.050 | 19.809 | 7.020 |
| Tiny | 0.51668 | 8.125 | 0.957 | 14.748 | 4.009 |
| Very tiny | 0.13763 | **10.672** | **7.474** | **16.786** | 6.340 |

From tiny to very tiny, TIDE AP50 falls from **0.51668 to 0.13763**. Localization becomes a substantially larger bottleneck and exceeds missed detections on very-tiny objects. Classification rises sharply too, and background remains the largest very-tiny oracle gain. The missed-detection pattern is non-monotonic and peaks in the medium bin. This size-specific conclusion comes from the report's YOLOv8s analysis. The repository TIDE guide documents how to read the oracle and error-count outputs. [Repository TIDE guide](docs/evaluation/failure_analysis.md)

Across all sizes, P2 + NWD reduces localization oracle gain from **9.905 to 8.422 pp** in YOLOv8s and **8.169 to 6.454 pp** in YOLO26s. For YOLO26s, duplicate gain rises from **0.762 to 1.531 pp** and missed gain from **2.910 to 3.736 pp** as TIDE AP50 falls from **0.58996 to 0.57695**. The repository also reports error-event shares using exclusive area bins, with size taken from the linked ground truth or prediction depending on error type. These shares measure counts, while the oracle figures measure impact on AP50. [Error-event shares](docs/figures/failure_by_size.png)

### 5.4 Transfer check on VisDrone2019-DET

On the **548-image VisDrone2019-DET validation** split, the zero-shot evaluation maps people to `person` and cars, vans, trucks and buses to `vehicle` under `strict_4wheel`. Across the four checkpoints, full-frame 1280 inference outperforms 512 px SAHI with **35.60–59.35 ms/image** versus **189.26–238.78 ms/image**. YOLO26s at 1280 reaches **0.3411 AP** and **0.6217 AP50**. Results apply to that two-class mapping and its 31,009 eligible ground-truth instances. The transfer adapter implements that mapping and the ignored-region rules. [VisDrone adapter](src/data/visdrone.py)

### 5.5 Multi-model Weighted Boxes Fusion (WBF) and why it was excluded from the report

We implemented, evaluated, and timed pure-NumPy **Weighted Boxes Fusion (WBF)** (`src/postprocess/wbf.py`, `src/postprocess/ensemble.py`) on the full **2,804-image AI-TOD-v2 validation split** under the exact same protocol (`conf = 0.001`, `IoU_cluster = 0.50`; raw output archived locally in the Git-ignored `evaluation_results_consolidated/output/ensemble_fusion_full_eval/fleet_4model_metrics.json`). To reflect true end-to-end deployment cost rather than the fusion step alone, the latency column sums all constituent detector passes plus WBF clustering overhead:

| Configuration (800 px) | Fusion Weights | AP | AP50 | AP75 | APvt | APt | APs | APm | End-to-End Latency (Lower Bound) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8s Baseline | — | 0.2689 | 0.5905 | 0.1993 | 0.0874 | 0.2507 | 0.3514 | **0.4644** | 42.1 ms (23.8 FPS) |
| YOLO26s Baseline | — | 0.2713 | 0.5900 | 0.1989 | **0.1437** | 0.2558 | 0.3428 | 0.4499 | **38.2 ms (26.2 FPS)** |
| YOLOv8s-P2 + NWD | — | 0.2675 | 0.5892 | 0.1898 | 0.1117 | 0.2537 | 0.3379 | 0.4445 | 55.4 ms* (18.0 FPS) |
| YOLO26s-P2 + NWD | — | 0.2667 | 0.5769 | 0.2036 | 0.1355 | 0.2554 | 0.3333 | 0.4533 | 51.0 ms* (19.6 FPS) |
| WBF: Baselines Pair (`v8 + y26`) | `1.0, 1.0` | 0.2614 | 0.5699 | 0.1954 | 0.0962 | 0.2438 | 0.3486 | 0.4534 | ≥ 80.3 ms (≤ 12.5 FPS) + WBF |
| WBF: P2 + NWD Pair (`v8-P2 + y26-P2`) | `1.0, 1.0` | 0.2601 | 0.5705 | 0.1996 | 0.1117 | 0.2446 | 0.3430 | 0.4501 | ≥ 106.4 ms* (≤ 9.4 FPS) + WBF |
| **WBF: 4-Model Fleet Ensemble** (`v8, y26, v8-P2, y26-P2`) | `1.0, 1.0, 1.2, 1.2` | **0.2753** | **0.5932** | **0.2185** | 0.1255 | **0.2599** | **0.3585** | 0.4594 | ≥ 186.7 ms* (≤ 5.36 FPS) + WBF |

*\*Latency scope note: `42.1 ms` and `38.2 ms` are full-image pipeline timings (Section 5.2), whereas `55.4 ms` and `51.0 ms` are inference-only pass timings. Sequential ensemble cost sums every constituent detector pass plus pre/post-processing and the NumPy WBF clustering pass across up to `M × 1,500` boxes/image.*

Although WBF was fully implemented and benchmarked, **we intentionally excluded it from the final report** (keeping the code, raw metrics, and this README summary as repository evidence while focusing the report on SAHI, high-resolution inference, P2 + NWD, and TIDE) for three reasons:

1. **Outside the core project scope:** Multi-model ensembling is not part of the assigned research questions, which evaluate how single-detector resolution, tiling (SAHI), and feature-pyramid modifications affect micro-scale failure modes.
2. **Marginal gain at ~5× latency cost (and lower APvt):** Both two-model pairs underperform single baselines (`0.2614` / `0.2601` AP). Even the 4-model fleet gains only **`+0.40 pp` overall AP** (`0.2713 → 0.2753`) and **`+1.96 pp` AP75** (`0.1989 → 0.2185`) while **dropping APvt by `-1.82 pp`** (`0.1437 → 0.1255` due to cross-model dilution) and multiplying end-to-end latency by **~5×** (`≥ 186.7 ms/image`, `≤ 5.36 FPS`).
3. **Methodological rigor over metric chasing:** Stacking four trained models solely to nudge aggregate AP upward—without isolating or solving a specific tiny-object failure mechanism—resembles metric chasing rather than rigorous diagnostic analysis.

### 5.6 Conclusion

**YOLO26s at 800 px gives the strongest measured balance for the very-tiny regime**, with the highest APvt (`0.1437`) and fastest full-image pipeline (`26.2 FPS`) among all single-model and ensemble settings. The gain from extra pixels or a finer head depends on the detector, while 4-model WBF trades ~5× end-to-end compute and lower APvt for a marginal `+0.40 pp` AP gain. The evidence points to localization and classification as priorities alongside background errors. The study covers a single reported training run per configuration, a combined P2 + NWD intervention and one SAHI setup, so small AP differences and individual component effects require further experiments.

## 6. Qualitative Visual Demo

To complement the aggregate AP and TIDE tables with pixel-level inspection, we examine **two representative AI-TOD-v2 validation frames** at `IoU 0.50` and operating threshold `conf ≥ 0.25` across native `800 px`, full-frame `1280 px`, and `SAHI 512` (`0.20` overlap, `GreedyNMM 0.60`). Both previews use the local **COCO-pretrained** `yolov8s.pt` and `yolo26s.pt` checkpoints to illustrate failure mechanisms directly on raw aerial imagery, while all reported benchmark tables above use the 100-epoch AI-TOD-v2 checkpoints.

### 6.1 Raw source validation frames

| Case 1 · Val ID 84 (`9999951_00000_d_0000332__0_0.png`) | Case 2 · Val ID 1110 (`9999951_00000_d_0000327__0_0.png`) |
| :---: | :---: |
| [<img src="assets/demo/raw_val_id84.png" width="340" alt="Raw AI-TOD-v2 validation frame ID 84">](assets/demo/raw_val_id84.png) | [<img src="assets/demo/raw_val_id1110.png" width="340" alt="Raw AI-TOD-v2 validation frame ID 1110">](assets/demo/raw_val_id1110.png) |
| **4 tiny `person` GT boxes** (`11.3–20.4 px`) along an open boardwalk · Tests localization near-miss sensitivity (`RQ1`, `RQ4`) | **32 clustered `person` GT boxes** (`7.7–33.9 px`, `20` targets `≤ 16 px`) · Tests dense cluster recall and SAHI tile-cut degradation (`RQ1`, `RQ2`) |

### 6.2 Case 1: Localization bottleneck on tiny targets (Val ID 84)

[![Qualitative demo case 1 showing Val ID 84 localization near-miss between YOLOv8s and YOLO26s at 800 px, 1280 px vs SAHI 512 comparison, and link to TIDE RQ4 and P2+NWD RQ3](assets/demo/qualitative_demo_case1_localization.png)](assets/demo/qualitative_demo_case1_localization.png)

- **High confidence does not guarantee a matched box:** On target `Ann #68` (`12 × 14 px`, equivalent side `13.0 px`), **YOLOv8s at 800 px** outputs a strong score (**`0.45`**) with a slightly oversized `16 × 22 px` box. Because tiny boxes have very little area, those few extra pixels pull overlap down to **`IoU 0.478 < 0.50`**, counting as both a false positive and a missed ground-truth object. **YOLO26s at 800 px** assigns a lower score (**`0.27`**) but regresses a tighter `13 × 20 px` box (**`IoU 0.570`**), passing the `0.50` threshold.
- **Inference comparison (`RQ2`):** Upscaling the full frame to **`1280 px`** retains surrounding boardwalk context and raises matches (`YOLOv8s`: `1 → 2/4 TP`; `YOLO26s`: `1 → 3/4 TP`, `0 FP`). In contrast, **`SAHI 512`** stays at `1/4 TP` and introduces **`2 FPs`** on `YOLOv8s` from cross-tile merging.
- **Takeaway (`RQ3`, `RQ4`):** This single-target breakdown illustrates why TIDE localization error (`ΔAP_loc`) jumps **5.8×** from Medium (`0.019`) to Very Tiny (`0.107`) on full validation, motivating finer spatial grids (`P2`) and smooth box-distance losses (`NWD`) to tighten regression.

### 6.3 Case 2: Dense tiny cluster and why SAHI degrades (Val ID 1110)

[![Qualitative demo case 2 showing Val ID 1110 dense 32-person cluster, realized SAHI 288/512 tile edges, native 800 px baseline separation, 1280 px recovery vs SAHI drop, and quantitative mirror](assets/demo/qualitative_demo_case2_dense_crowd.png)](assets/demo/qualitative_demo_case2_dense_crowd.png)

- **Cluster separation at native `800 px` (`RQ1`):** Across **32 densely packed `person` targets** (including a `7.7 px` very-tiny target and `19` tiny targets), both baselines struggle with tightly grouped picnic clusters, yet **YOLO26s** recovers more adjacent targets (**`8/32 TP, 14 MISS`**) than **YOLOv8s** (**`6/32 TP, 19 MISS`**)—aligning with its `+5.63 pp` APvt lead on full validation.
- **Why full-frame `1280 px` beats `SAHI 512` (`RQ2`):** Full-frame **`1280 px`** preserves global scene context and lifts `YOLO26s` to **`19/32 TP`** (`3 MISS, 1 FP`). Meanwhile, **`SAHI 512`** places edge-aligned tile borders at `288 px` and `512 px` (`224 px` realized overlap) directly across the boardwalk crowd, fragmenting context and dropping `YOLO26s` by half to **`4/32 TP` (`23 MISS`)** while raising `YOLOv8s` false positives to **`4 FP`**.
- **Takeaway:** Mirrors Section 5.2 on the full 2,804-image set, where `SAHI 512` lowers APvt by `-26.1%` (`YOLOv8s`) and `-32.8%` (`YOLO26s`) at `~4×` higher latency—reinforcing **`YOLO26s 800 px`** as the best measured balance for real-time tiny object detection.

## 7. End-to-End Pipeline Execution (Reproducibility Guide)

The commands prepare AI-TOD-v2, train the baseline and P2 variants, then export and score predictions. They use PowerShell and the `sod` CLI. Install Python 3.10+ and `uv`. GPU examples use CUDA device `0`, and the mini-split sanity check runs on CPU.

<details>
<summary><strong>Click to expand full execution workflow</strong></summary>

Run the commands from the repository root after cloning. Datasets, checkpoints, and generated results are stored in Git-ignored folders.

### 7.1 Install and prepare data

```powershell
git clone https://github.com/miles2542/small-object-detection.git
cd small-object-detection
uv sync --locked
uv run sod --help
```

For a pip-based setup, activate a Python virtual environment and run `python -m pip install -r requirements.txt`, followed by `python -m pip install --no-deps -e .` to register the CLI. Then invoke `sod` directly in the remaining commands. The requirements file exports the locked runtime dependencies with platform and Python version markers. [Pip requirements](requirements.txt)

```powershell
uv run sod data download --dataset aitod-v2 --splits train --splits val
uv run sod data prepare --train-size 1000 --val-size 200 --seed 42 --no-placeholders --output-dir data/ai-tod-v2/splits/mini --config-yaml configs/aitod_mini.yaml
```

The mini split is for development. For the full benchmark, request the official counts so the sampler takes all images in each partition. Both examples use `--no-placeholders`. Verify that the full preparation copied or already contains every source frame before training, especially if an earlier run used placeholder images. The EDA step writes refreshed plots and statistics to a run directory.

```powershell
uv run sod data prepare --train-size 11214 --val-size 2804 --no-placeholders --output-dir data/ai-tod-v2/splits/full --config-yaml configs/aitod_full.yaml
New-Item -ItemType Directory -Force runs/eda | Out-Null
uv run sod data eda --figures-dir runs/eda/figures --report-path runs/eda/dataset_analysis.md --summary-path runs/eda/summary.json
```

### 7.2 Train or provide eight-class checkpoints

```powershell
# CPU sanity check on the mini split
uv run sod train run --model yolov8s --config configs/aitod_mini.yaml --epochs 1 --fraction 0.05 --device cpu --save-dir runs/train/v8-mini

# Full-data CLI examples, once per detector
uv run sod train run --model yolov8s --config configs/aitod_full.yaml --epochs 100 --device 0 --batch-size 16 --save-dir runs/train/v8-full
uv run sod train run --model yolo26s --config configs/aitod_full.yaml --epochs 100 --device 0 --batch-size 16 --save-dir runs/train/26-full

# Verify a P2 topology and train with the hybrid loss
uv run sod model verify --config configs/models/yolov8s-p2.yaml --imgsz 800
uv run sod train run --model configs/models/yolov8s-p2.yaml --pretrained yolov8s --config configs/aitod_full.yaml --epochs 100 --device 0 --batch-size 16 --nwd --nwd-ratio 0.5 --nwd-constant 12.8 --save-dir runs/train/v8-p2-nwd
uv run sod train run --model configs/models/yolo26s-p2.yaml --pretrained yolo26s --config configs/aitod_full.yaml --epochs 100 --device 0 --batch-size 16 --nwd --nwd-ratio 0.5 --nwd-constant 12.8 --save-dir runs/train/26-p2-nwd
```

Use `weights/best.pt` under each run directory, or supply the corresponding team checkpoint. The study used 100 epochs at 800 px on Kaggle dual Tesla T4s with AdamW, cosine decay and batch size 16. The final report lists an initial LR of 0.001 for baselines and 0.0005 for P2 + NWD. The local CLI examples use their installed Ultralytics training defaults. To match a historical checkpoint run, obtain the corresponding weights and resolved training settings from its run artifacts. The repository includes the Kaggle training and continuation runners and a separate write-up of the calibration trials. The Kaggle section explains credentials and artifact retrieval, and the baseline training notes record the original calibration runs. [Kaggle setup and artifact retrieval](docs/team_quickstart.md#2-kaggle-cloud-gpu-api-setup) · [Baseline training notes](docs/benchmarks/baseline_training_and_inference.md)

### 7.3 Export, evaluate and inspect failures

Use fresh output directories. Direct checkpoint evaluation records prepared ground truth and the prediction export. For separately exported full-frame or SAHI predictions, pass the exact source annotations used during export to `eval run`.

```powershell
$v8 = "runs/train/v8-full/weights/best.pt"
$v26 = "runs/train/26-full/weights/best.pt"
$v8p2 = "runs/train/v8-p2-nwd/weights/best.pt"
$data = "configs/aitod_full.yaml"
$gt = "data/ai-tod-v2/annotations/aitod_val.json"
$images = "data/ai-tod-v2/splits/full/images/val"

# Baseline AP and a same-protocol comparison
uv run sod eval run --weights $v8 --data $data --split val --device 0 --output-dir runs/eval/v8-native
uv run sod eval run --weights $v26 --data $data --split val --device 0 --output-dir runs/eval/26-native
uv run sod eval compare --run v8=runs/eval/v8-native --run y26=runs/eval/26-native --image-root $images --output-dir runs/eval/native-comparison

# Compare the baseline and P2 + NWD error profiles
uv run sod eval run --weights $v8p2 --data $data --split val --device 0 --output-dir runs/eval/v8-p2-nwd
uv run sod eval failures --ground-truth runs/eval/v8-native/ground_truth.json --model baseline=runs/eval/v8-native/prediction_export/predictions.json --model p2nwd=runs/eval/v8-p2-nwd/prediction_export/predictions.json --image-root $images --output-dir runs/eval/v8-p2-errors

# Full-frame upscaling and SAHI using identical validation images
uv run sod infer run --weights $v8 --data $gt --image-root $images --img-size 1280 --device 0 --output-dir runs/infer/v8-1280
uv run sod infer sahi --weights $v8 --data $gt --image-root $images --slice-size 512 --overlap 0.20 --postprocess GREEDYNMM --iou 0.60 --full-frame --device 0 --output-dir runs/infer/v8-sahi
uv run sod eval run --data $gt --predictions runs/infer/v8-1280/predictions.json --output-dir runs/eval/v8-1280
uv run sod eval run --data $gt --predictions runs/infer/v8-sahi/predictions.json --output-dir runs/eval/v8-sahi
```

Repeat the inference commands with `$v26` and distinct run names. Use the P2 checkpoint paths in `eval run` for their full-frame AP. Use `infer run --img-size 800` for a timed native inference pass or `infer bench --help` to inspect the multi-resolution sweep. For the CPU sanity check, use the mini checkpoint and `configs/aitod_mini.yaml` in the direct checkpoint evaluation. Generic pretrained checkpoints use `--smoke` for partial-vocabulary diagnostics. The evaluation baseline notes explain how those smoke runs differ from the eight-class benchmark. [Smoke benchmark provenance](docs/evaluation_baselines.md)

| Artifact | What to inspect |
| --- | --- |
| `predictions.json` and `manifest.json` | COCO detections, export settings, image coverage and latency for `infer` runs |
| `evaluation/metrics.json` and `evaluation/curves.npz` | AP/AR by size and class, support and precision–recall tensors |
| `analysis.json` and `comparison.md` | Matched-protocol comparisons and class-controlled size gaps |
| `failure_analysis.json` and `report.md` | TIDE oracle gains, event composition and comparability warnings |
| `failure_gallery.png` | Representative errors when `--image-root` is supplied |

`eval failures` generates global TIDE oracle gains and groups error events by size. The size-specific oracle gains in the results above come from the report's size-filtered TIDE analysis.

Optional WBF can reuse the two native prediction streams above. Use the same image IDs and class mapping and keep the confidence floor low for ranked-AP evaluation.

```powershell
uv run sod postprocess fuse --input runs/eval/v8-native/prediction_export/predictions.json --input runs/eval/26-native/prediction_export/predictions.json --iou-threshold 0.50 --conf-threshold 0.001 --output runs/ensemble/v8-26.json
uv run sod eval run --data $gt --predictions runs/ensemble/v8-26.json --output-dir runs/eval/v8-26-wbf
```

</details>

## 8. Repository Map and Supplementary Notes

[![Annotated repository tree with implementation, configurations, benchmark evidence, assets, tests, and local outputs](assets/readme/repository_map.png)](assets/readme/repository_map.png)

The main pipeline lives in `src/`. Dataset and model settings are in `configs/`, the Kaggle runners are in `kaggle/`, and the written experiment records are in `docs/`. The notes below provide extra detail for auditing or extending the study.

- For the complete experimental write-up and findings, see the [Group 1 final project report](DSEB%2065A_Group%201_Final%20Project%20Report.pdf).
- For per-class counts, size distributions, and examples of bounding-box geometry, see the [dataset analysis](docs/dataset_analysis.md).
- For checks on image IDs, evaluation bins, and which AP artifacts are comparable, see the [evaluation guide](docs/evaluation/README.md) and [baseline run notes](docs/evaluation_baselines.md).
- For the full validation score and timing matrix, plus the timing scopes used during development, see the [micro-scale evaluation matrix](docs/benchmarks/micro_scale_evaluation_matrix.md) and [runtime profiling notes](docs/benchmarks/runtime_profiling.md).
- For training-job setup, checkpoint retrieval, and throughput measurements, see the [Kaggle quickstart](docs/team_quickstart.md#2-kaggle-cloud-gpu-api-setup), [baseline training notes](docs/benchmarks/baseline_training_and_inference.md), and [training throughput notes](docs/benchmarks/training_throughput_profiling.md).
- For interpreting each failure category and distinguishing error frequencies from oracle AP gains, see the [TIDE guide](docs/evaluation/failure_analysis.md).

## 9. Authors and License

| No. | Name | Student’s no. | Task description | Contribution |
| ---: | --- | --- | --- | ---: |
| 1 | Han Chi Kien | 11230553 | Prepare the dataset, build the detector, train the baseline, manage configurations and checkpoints, set up remote training, and review and debug code across all project modules. | 100% |
| 2 | Nguyen Thanh Thao | 11230588 | Evaluate the baseline at micro-scale, create tables and charts, analyze performance degradation, author the project README, and design system/model architecture diagrams and qualitative demo visualizations. | 100% |
| 3 | Pham Hong Minh | 11230570 | Run high-resolution and tiled SAHI inference, measure accuracy–latency trade-offs, and prepare and present slide content. | 100% |
| 4 | Chu Bich Phuong | 11230584 | Compare standard FPN with finer-stride FPN (P2) plus NWD, and prepare and present slide content. | 100% |
| 5 | Nguyen Ngoc Suong Mai | 11230564 | Use TIDE to break down detection, localization, and classification errors by object size, and design the presentation slides. | 100% |
| 6 | Nguyen Thi Mai Anh | 11230512 | Design a common evaluation protocol, assess fairness, compile the results table, and prepare the report and presentation. | 100% |

Project code is licensed under [Apache 2.0](LICENSE).
