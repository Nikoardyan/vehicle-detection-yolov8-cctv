# Vehicle Detection on Highway CCTV using YOLOv8

> Fine-tuned YOLOv8 model for real-time detection of cars, trucks, and buses from highway surveillance footage.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-brightgreen?style=flat-square)
![Platform](https://img.shields.io/badge/Platform-Google%20Colab-orange?style=flat-square)
![Status](https://img.shields.io/badge/Status-Completed-success?style=flat-square)

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Getting Started](#getting-started)
- [Training](#training)
- [Results](#results)
- [Inference](#inference)
- [Improving Performance](#improving-performance)
- [Known Limitations](#known-limitations)
- [Project Structure](#project-structure)

---

## Overview

This project fine-tunes a **YOLOv8n** (nano) model to detect three classes of vehicles — `car`, `truck`, and `bus` — on highway CCTV images. The workflow covers end-to-end: dataset preparation, model training, evaluation, and inference comparison between the pre-trained baseline and the fine-tuned model.

This notebook was completed as part of a daily learning challenge (**Day 43**).

---

## Dataset

The dataset consists of annotated CCTV images from a highway environment, organized for YOLO-format training.

| Property         | Value                       |
|------------------|-----------------------------|
| Format           | YOLO (txt annotations)      |
| Classes          | 3 (`car`, `truck`, `bus`)   |
| Split            | Single directory (train = val) |
| Source           | Custom — `ini project.zip`  |

**Class distribution note:** The dataset is imbalanced, with `truck` having significantly more samples than `car`, which affects per-class recall.

---

## Getting Started

### Prerequisites

```bash
pip install ultralytics
```

### Dataset Setup

Place `ini project.zip` inside `/content/sample_data/`, then run:

```python
import zipfile

zip_path   = "/content/sample_data/ini project.zip"
extract_to = "/content/dataset"

with zipfile.ZipFile(zip_path, "r") as zf:
    zf.extractall(extract_to)

print("Dataset extracted successfully.")
```

### Configuration

The `data.yaml` file is generated programmatically:

```python
data_yaml = """
train: /content/dataset/images
val:   /content/dataset/images

nc: 3
names: ['car', 'truck', 'bus']
"""

with open("/content/dataset/data.yaml", "w") as f:
    f.write(data_yaml)
```

---

## Training

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data   = "/content/dataset/data.yaml",
    epochs = 20,
    imgsz  = 640,
)
```

| Hyperparameter | Value       |
|----------------|-------------|
| Base model     | YOLOv8n     |
| Epochs         | 20          |
| Image size     | 640 px      |
| Device         | GPU (Colab) |

---

## Results

### Training Metrics

| Metric     | Value |
|------------|-------|
| mAP@0.5    | 0.503 |
| Precision  | 0.777 |
| Recall     | 0.434 |

### Per-Class Analysis

| Class  | Performance                                    |
|--------|------------------------------------------------|
| truck  | Best — most training samples                   |
| bus    | Good                                           |
| car    | Weakest — fewest samples, most misclassifications |

### Interpretation

- High **precision** (0.777) indicates that when the model predicts an object, it is usually correct.
- Low **recall** (0.434) indicates that a significant portion of actual objects are missed — primarily due to class imbalance and limited training data.
- Post-training, the model focuses exclusively on the target classes (`car`, `truck`, `bus`), whereas the baseline COCO-pretrained model also detects irrelevant objects such as `airplane` and `umbrella`.

### Inference Speed

| Stage          | Time per image  |
|----------------|-----------------|
| Pre-training   | ~190–300 ms     |
| Post-training  | ~190–300 ms     |

---

## Inference

### Fine-tuned Model (post-training)

```python
from ultralytics import YOLO

model = YOLO("/content/runs/detect/train/weights/best.pt")

model.predict(
    source = "/content/dataset/images",
    save   = True,
)
```

### Baseline Comparison (pre-training)

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.predict(
    source = "/content/dataset/images",
    save   = True,
)
```

> **Key difference:** The baseline model detects general COCO categories and produces inconsistent results on CCTV images. After fine-tuning, the model correctly identifies highway vehicles only.

---

## Improving Performance

The following improvements are recommended to increase detection accuracy:

1. **Expand the dataset** — particularly for the underrepresented `car` class.
2. **Balance class distribution** — apply weighted sampling or oversampling techniques.
3. **Data augmentation** — apply flipping, rotation, brightness/contrast adjustment, and mosaic augmentation.
4. **Increase training epochs** — beyond 20 to allow further convergence.
5. **Upgrade the model variant** — switch from `yolov8n` to `yolov8m` or `yolov8l` for higher capacity.
6. **Improve annotation quality** — ensure consistent bounding box labeling across all images.
7. **Proper train/val split** — separate training and validation sets to get reliable evaluation metrics.

---

## Known Limitations

| Issue               | Description                                                                     |
|---------------------|---------------------------------------------------------------------------------|
| Class imbalance     | `truck` dominates; `car` is underdetected                                       |
| No detections       | Some frames produce zero detections under low-light or occlusion conditions     |
| Misclassification   | Cars occasionally labeled as trucks due to visual similarity                    |
| No proper val split | Train and val share the same image directory — metrics may be optimistic        |

---

## Project Structure

```
.
├── dataset/
│   ├── images/                  # CCTV images (train + val)
│   └── data.yaml                # Dataset configuration
├── runs/
│   └── detect/
│       ├── train/
│       │   └── weights/
│       │       └── best.pt      # Best fine-tuned weights
│       └── predict-2/           # Inference output images
└── Niko_Ardyan_day_43.ipynb     # Main training notebook
```

---

## References

- [Ultralytics YOLOv8 Documentation](https://docs.ultralytics.com)
- [COCO Dataset](https://cocodataset.org)

---

## Author

**Niko Ardyan** · Day 43 of the learning challenge
