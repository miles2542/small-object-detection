# AI-TOD-v2 Exploratory Data Analysis and Scale Diagnostic Report

**Dataset:** AI-TOD-v2 ($800 \times 800$ aerial imagery, micro-scale targets)  
**Annotations analyzed:** 376,625 instances across 14,018 images (trainval)  
**Splits evaluated:** `aitodv2_train.json` (11,214 images, 301,534 annotations), `aitod_val.json` (2,804 images, 75,091 annotations), `aitodv2_trainval.json` (14,018 images, 376,625 annotations)  
**Tooling/Environment:** Python 3.11, Pandas, NumPy, Matplotlib, Seaborn (`src.data.eda` / `sod data eda`)  

---

## 1. Executive Summary & Scale Diagnostic Findings

- **Extreme micro-scale concentration:** Across the dataset (376,625 annotations in trainval), median object scale $\sqrt{w \times h}$ is **11.83 px** (mean: **12.67 px**). **86.54%** of all targets (325,898 instances) measure $\le 16$ px ($AP_{vt} + AP_t$). In contrast to MS COCO where objects $< 32$ px represent $\sim 32\%$ of instances, **98.20%** (369,816 instances) of AI-TOD-v2 targets fall below 32 px.
- **Downsampling stride feature collapse:**
  - $P_3$ (stride 8): The median 11.83 px object spans only $1.48 \times 1.48$ feature cells. For an 8.0 px object (the $AP_{vt}$ upper bound), spatial representation collapses to a single $1.0 \times 1.0$ cell.
  - $P_4$ (stride 16): The median object collapses to $0.74 \times 0.74$ cells ($< 1$ cell). 8.0 px objects span $0.50 \times 0.50$ cells, causing complete loss of distinctive feature representations.
  - $P_5$ (stride 32): The median object occupies $0.37 \times 0.37$ cells; 8.0 px objects occupy $0.25 \times 0.25$ cells. High-level feature pyramids produce zero distinct activation for microscopic targets.
  - $P_2$ requirement (stride 4): A dedicated $P_2$ high-resolution head yields $2.96 \times 2.96$ cells ($\sim 8.75$ spatial feature elements) for a median 11.83 px target and $2.00 \times 2.00$ cells for an 8.0 px target, preserving local structural gradients and boundaries.
- **Bounding box geometry and aspect ratio:** Object aspect ratios ($w/h$) exhibit a sharp distribution with a median of exactly 1.00 and 25th-75th percentiles between 0.67 and 1.67. Micro targets are overwhelmingly square or isotropic aerial footprints, concentrated in a dense cluster at $w \in [10, 14]$ px and $h \in [10, 14]$ px.
- **Severe category imbalance:** The dataset is heavily dominated by the `vehicle` class, accounting for 87.47% of trainval annotations (329,404 instances). `person` (4.86%) and `ship` (4.76%) form secondary clusters, while classes such as `airplane` (0.22%), `bridge` (0.20%), and `wind-mill` (0.07%) exhibit extreme sparsity.
- **Data sanitization requirement:** The audit identified **40 zero-dimension annotations** in `aitodv2_train.json` ($w \le 0$ or $h \le 0$), **9** in `aitod_val.json`, and **49** in `aitodv2_trainval.json`. Ingestion and training dataloaders must filter or clamp annotations where $\min(w, h) < 1.0$ px to prevent numerical instability, division by zero, and loss divergence during regression optimization.

---

## 2. Visual Diagnostics

### Scale Distribution
![Scale distribution](../assets/eda/scale_distribution.png)
*Figure 1: Empirical scale distribution ($\sqrt{w \times h}$) in pixels across the AI-TOD-v2 train split. Vertical dashed lines mark AI-TOD evaluation bins ($AP_{vt} \le 8$ px, $AP_t \in (8, 16]$ px, $AP_s \in (16, 32]$ px, $AP_m \in (32, 64]$ px). 86.46% of training instances fall within $AP_{vt}$ and $AP_t$ ($\le 16$ px), with median scale 11.83 px and mean scale 12.72 px.*

### Bounding Box Geometry & Aspect Ratio
![Aspect ratio distribution](../assets/eda/aspect_ratio_distribution.png)
*Figure 2: Empirical aspect ratio distribution and joint dimension density. Left: Histogram and KDE of aspect ratio ($w / h$), showing a sharp peak at median 1.00. Right: Log-scale 2D hexbin of width versus height, confirming a dense cluster at $w, h \in [10, 15]$ px.*

### Category Scale Breakdown
![Category scale breakdown](../assets/eda/category_scale_breakdown.png)
*Figure 3: Scale bin composition per object category. Vehicles (87.95% of train annotations) and persons have over 95% instances $\le 16$ px ($AP_{vt} + AP_t$). Spatially extended categories (bridges, swimming pools) exhibit broader representations across $AP_s$ and $AP_m$.*

### Benchmark Scale Comparison against MS COCO
![AI-TOD vs COCO comparison](../assets/eda/aitod_vs_coco_comparison.png)
*Figure 4: Empirical scale comparison between AI-TOD-v2 and MS COCO standard definitions. Left: Dataset breakdown under COCO thresholds ($<32$, $32-96$, $>96$ px), where 98.17% of AI-TOD-v2 is classified as small. Right: Decomposition of AI-TOD-v2 across fine-grained evaluation bins, revealing that 86.46% of instances reside below 16 px.*

---

## 3. Empirical Class and Scale Distribution

### Scale Metrics Across Dataset Splits

| Metric | Train Split | Validation Split | Trainval Split |
| :--- | :--- | :--- | :--- |
| **Total images** | 11,214 | 2,804 | 14,018 |
| **Total annotations** | 301,534 | 75,091 | 376,625 |
| **Valid annotations** | 301,494 | 75,082 | 376,576 |
| **Zero-dimension annotations ($w \le 0$ or $h \le 0$)** | 40 | 9 | 49 |
| **Average target density** | 26.89 objs/img | 26.78 objs/img | 26.87 objs/img |
| **Mean scale $\sqrt{w \times h}$** | 12.72 px | 12.63 px | 12.67 px |
| **Standard deviation** | 5.76 px | 5.94 px | 5.75 px |
| **Median scale** | 11.83 px | 11.83 px | 11.83 px |
| **25th - 75th percentile** | 9.80 - 14.14 px | 9.38 - 14.14 px | 9.80 - 14.07 px |
| **5th - 95th percentile** | 6.71 - 22.23 px | 6.00 - 22.45 px | 6.71 - 22.00 px |

> Note: Benchmark evaluation filters out the 9 zero-dimension validation annotations ($w \le 0$ or $h \le 0$), evaluating on **75,082** valid non-degenerate ground-truth instances out of **75,091** raw validation annotations.

### Scale Bin Distribution

| Scale Bin | Range (pixels) | Train Count (%) | Validation Count (%) | Trainval Count (%) |
| :--- | :--- | :--- | :--- | :--- |
| **$AP_{vt}$ (Very Tiny)** | $\le 8$ px | 38,942 (12.92%) | 11,060 (14.73%) | 50,002 (13.28%) |
| **$AP_t$ (Tiny)** | $8 - 16$ px | 221,721 (73.54%) | 54,175 (72.15%) | 275,896 (73.26%) |
| **$AP_s$ (Small)** | $16 - 32$ px | 35,329 (11.72%) | 8,589 (11.44%) | 43,918 (11.66%) |
| **$AP_m$ (Medium)** | $32 - 64$ px | 5,497 (1.82%) | 1,256 (1.67%) | 6,753 (1.79%) |
| **Normal / Large** | $> 64$ px | 5 (0.00%) | 2 (0.00%) | 7 (0.00%) |
| **Micro sub-total ($AP_{vt} + AP_t$)** | $\le 16$ px | **260,663 (86.46%)** | **65,235 (86.88%)** | **325,898 (86.54%)** |
| **COCO Small equivalent** | $< 32$ px | **295,992 (98.17%)** | **73,824 (98.32%)** | **369,816 (98.20%)** |

### Category Distribution Across Splits

| Category | Train Count | Train % | Val Count | Val % | Trainval Count | Trainval % |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **vehicle** | 265,164 | 87.95% | 64,240 | 85.56% | 329,404 | 87.47% |
| **person** | 14,446 | 4.79% | 3,860 | 5.14% | 18,306 | 4.86% |
| **ship** | 14,072 | 4.67% | 3,839 | 5.11% | 17,911 | 4.76% |
| **storage-tank** | 5,576 | 1.85% | 2,633 | 3.51% | 8,209 | 2.18% |
| **swimming-pool** | 787 | 0.26% | 112 | 0.15% | 899 | 0.24% |
| **airplane** | 666 | 0.22% | 177 | 0.24% | 843 | 0.22% |
| **bridge** | 603 | 0.20% | 152 | 0.20% | 755 | 0.20% |
| **wind-mill** | 180 | 0.06% | 69 | 0.09% | 249 | 0.07% |

---

## 4. Architectural Implications & Design Decisions

### Feature Map Stride Collapse at P2, P3, P4, and P5
Standard YOLO object detection backbones downsample input imagery across successive feature pyramid network (FPN) stages:
- **P2 (stride 4, $H/4 \times W/4$):** An 11.83 px median object maps to $2.96 \times 2.96$ feature cells ($\sim 8.75$ spatial cells). An 8.0 px object maps to $2.00 \times 2.00$ cells ($4.00$ spatial cells). Boundary gradients and shape context remain recoverable.
- **P3 (stride 8, $H/8 \times W/8$):** The 11.83 px median object maps to $1.48 \times 1.48$ feature cells ($\sim 2.19$ spatial cells). An 8.0 px object maps to exactly $1.00 \times 1.00$ cell. Spatial pooling mixes target pixels with surrounding background texture, causing severe feature blurring.
- **P4 (stride 16, $H/16 \times W/16$):** The 11.83 px median object maps to $0.74 \times 0.74$ cells ($0.55$ cells). An 8.0 px object maps to $0.50 \times 0.50$ cells ($0.25$ cells). The target is sub-pixel relative to the feature map stride, precluding spatial localization.
- **P5 (stride 32, $H/32 \times W/32$):** The 11.83 px median object maps to $0.37 \times 0.37$ cells ($0.14$ cells). P5 features cannot capture micro-scale targets.

Because standard YOLO models (such as YOLOv8s) omit P2 and detect from P3, P4, and P5, they allocate 86.54% of AI-TOD-v2 instances to feature levels where the target spans fewer than two feature cells. Integrating a P2 stride-4 detection head is necessary to preserve spatial resolution.

### IoU Sensitivity on Micro Bounding Boxes & Dynamic Label Assignment
For two axis-aligned square bounding boxes of side length $S$ with a 1D spatial displacement of $\Delta x$ pixels ($\Delta x \le S$):

$$\text{Intersection} = (S - \Delta x) \times S, \quad \text{Union} = 2S^2 - (S - \Delta x)S = S(S + \Delta x)$$

$$\text{IoU}(\Delta x) = \frac{S - \Delta x}{S + \Delta x}$$

Under a 2D diagonal displacement of $\Delta x = \Delta y = \delta$:

$$\text{Intersection} = (S - \delta)^2, \quad \text{Union} = 2S^2 - (S - \delta)^2$$

$$\text{IoU}(\delta) = \frac{(S - \delta)^2}{2S^2 - (S - \delta)^2}$$

Empirical consequences for micro targets versus standard targets:
- For a micro target of scale $S = 10$ px:
  - 1-pixel shift ($\delta = 1$): $\text{IoU} = \frac{9^2}{200 - 81} = \frac{81}{119} \approx 0.681$.
  - 2-pixel shift ($\delta = 2$): $\text{IoU} = \frac{8^2}{200 - 64} = \frac{64}{136} \approx 0.471$.
  - A 2-pixel localization deviation causes IoU to drop below the standard 0.50 positive anchor assignment threshold.
- For a standard COCO target of scale $S = 100$ px with the same 2-pixel displacement:
  - 2-pixel shift ($\delta = 2$): $\text{IoU} = \frac{98^2}{20000 - 9604} = \frac{9604}{10396} \approx 0.924$.

Because small spatial errors produce massive IoU drops on micro boxes, standard IoU-based label assigners (such as MaxIoUAssigner and TaskAlignedAssigner) assign zero positive anchors to valid micro targets. This motivates dynamic label assignment (STAL in YOLO26) and distribution-based distance metrics such as Normalized Gaussian Wasserstein Distance (NWD), which maintain smooth non-vanishing gradients across non-overlapping micro boxes.

### Architectural Decisions Adopted from Findings
1. **Model Pairing Baseline (YOLOv8s vs. YOLO26s):** AI-TOD-v2 is established as the primary benchmark dataset, pairing standard YOLOv8s against YOLO26s. This pairs conventional detection mechanics against modern advances (STAL dynamic label assignment, NMS-free dual heads) to evaluate true micro-object efficacy versus brute-force tiling. VisDrone2019 is maintained as an auxiliary transfer check.
2. **Dual-Surface Pipeline Architecture:** Ingestion converts COCO annotations into Ultralytics YOLO format for fast training execution, but during validation all prediction outputs are mapped back into the official AI-TOD COCO evaluator. Standard mAP masks micro-object failure; our dual-surface pipeline provides fine-grained academic metrics ($AP_{vt}, AP_t, AP_s, AP_m, AP_{50}$).
3. **Stratified Development Subsets:** To avoid the multi-hour latency of 14,000-image full epochs during model iteration, a stratified 10–20% development subset (e.g. 1000 train / 200 val) preserving exact category and micro-scale bin ratios is curated for rapid ablation sweeps.
4. **Data Sanitization Requirements:** Ingestion pipelines filter and clamp all boxes with $\min(w, h) < 1.0$ px. The audit identified 40 zero-dimension annotations in train and 49 in trainval; dropping them prevents coordinate normalization NaNs and loss divergence in DFL/regression heads.
