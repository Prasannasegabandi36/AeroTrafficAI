
<div align="center">

# 🚘 AeroTraffic AI Counter

### Intelligence from Above

**See smarter. Count better. Understand traffic.**

An intelligent aerial traffic analysis platform combining
computer vision, small-object detection and human verification.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![YOLO11](https://img.shields.io/badge/YOLO11-6366F1?style=for-the-badge)
![SAHI](https://img.shields.io/badge/SAHI-Sliced_Inference-8B5CF6?style=for-the-badge)

![Hackathon](https://img.shields.io/badge/Udbhav'26-IIT_Guwahati-0284C7?style=flat-square)
![Domain](https://img.shields.io/badge/Domain-Computer_Vision-22C55E?style=flat-square)

**Problem Statement: PS2 — Aerial Traffic Counter**

---

[Overview](#-overview) •
[Features](#-features) •
[Architecture](#-architecture) •
[Results](#-experimental-results) •
[Installation](#-installation)

</div>

---

## 📊 Performance at a Glance

<div align="center">

| Counting MAE Reduction | Best F1-Score | Highest Recall |
|:---:|:---:|:---:|
| **71%** | **80%** | **86.40%** |
| SkyPeak vs YOLO11 | SkyPeak-11n | SkyPeak + SAHI |

**4 Detection Methods · 30 Evaluation Images · 3 Traffic Categories**

</div>

Results are based on our selected VisDrone validation benchmark.

---

## 🌍 Overview

What if an aerial photograph could become an interactive
traffic intelligence dashboard?

AeroTraffic AI transforms aerial images into structured
vehicle detections, car counts, confidence scores and
interactive traffic visualizations.

Unlike a conventional object detection application,
AeroTraffic AI evaluates multiple detection configurations
and allows users to correct AI predictions.

### The Challenge

Aerial vehicle detection is difficult because of:

- Extremely small vehicle sizes
- Crowded traffic scenes
- Partial occlusion
- Different viewing angles
- Missed detections
- False-positive predictions

### Our Approach

We combine pretrained aerial-specific object detection,
sliced inference and human-in-the-loop verification.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🚘 Smart Car Detection | Automatically detects cars in aerial images |
| 🔢 Automatic Counting | Displays the predicted number of cars |
| 🎯 Bounding Boxes | Visualizes individual vehicle locations |
| 🧠 Four Detection Methods | Compare multiple AI configurations |
| ⚠️ Confidence Review | Highlights low-confidence detections |
| ➕ Manual Correction | Add missed cars using bounding boxes |
| 🗑️ False Positive Removal | Remove incorrect detections |
| 🔥 Traffic Heatmap | Visualize vehicle concentration |
| 🔍 Image Zoom | Inspect small vehicles at up to 300% zoom |
| 📥 JSON Export | Export original and corrected detections |
| 🖼️ Sample Image | Test with a locally configured sample |
| 🎨 Automotive UI | Responsive, colour-coded dashboard |

---

## 🏗 Architecture

```mermaid
flowchart TD
    A[Aerial Image] --> B[React Dashboard]
    B --> C[FastAPI Backend]
    C --> D[Image Preprocessing]
    D --> E{Detection Method}

    E --> F[YOLO11]
    E --> G[YOLO11 + SAHI]
    E --> H[SkyPeak-11n]
    E --> I[SkyPeak + SAHI]

    F --> J[Detection Results]
    G --> J
    H --> J
    I --> J

    J --> K[Bounding Boxes and Confidence]
    K --> L[Human Verification]
    L --> M[Corrected Car Count]
    M --> N[Heatmap and JSON Export]

    style A fill:#1d4ed8,color:#fff
    style C fill:#0f766e,color:#fff
    style H fill:#15803d,color:#fff
    style L fill:#b45309,color:#fff
    style N fill:#7e22ce,color:#fff
```

---

## 🧠 Detection Intelligence

### YOLO11 — Baseline

General-purpose pretrained object detection model.

Provides a reference for evaluating aerial vehicle
detection improvements.

### YOLO11 + SAHI — Small Object Detection

Divides an aerial image into overlapping tiles to
improve the visibility of small cars.

### SkyPeak-11n — Recommended Model

Aerial-specific pretrained object detector.

Achieved the lowest counting MAE and highest F1-score
in our benchmark.

### SkyPeak + SAHI — High Recall

Combines aerial-specific detection with sliced inference.

Achieved the highest recall but introduced additional
false positives.

---

## 📈 Experimental Results

### Benchmark Design

| Parameter | Configuration |
|---|---|
| Dataset | VisDrone2019-DET validation |
| Total images | 30 |
| Sparse traffic | 10 images |
| Moderate traffic | 10 images |
| Crowded traffic | 10 images |
| Object category | Car |
| Matching threshold | IoU 0.5 |
| Selection seed | 2026 |

### Overall Performance

| Model | MAE ↓ | Precision ↑ | Recall ↑ | F1 ↑ |
|---|---:|---:|---:|---:|
| YOLO11 | 20.80 | 74.68% | 29.41% | 42.20% |
| YOLO11 + SAHI | 13.30 | 64.97% | 51.56% | 57.50% |
| **SkyPeak-11n** | **6.03** | **79.64%** | 80.36% | **80.00%** |
| SkyPeak + SAHI | 15.50 | 59.67% | **86.40%** | 70.59% |

### Mean Absolute Counting Error

Lower values indicate better counting performance.

    YOLO11          █████████████████████  20.80
    YOLO11 + SAHI   █████████████          13.30
    SkyPeak + SAHI  ████████████████       15.50
    SkyPeak-11n     ██████                  6.03

### Traffic Density Comparison

| Model | Sparse | Moderate | Crowded |
|---|---:|---:|---:|
| YOLO11 | 3.40 | 14.60 | 44.40 |
| YOLO11 + SAHI | 3.30 | 10.60 | 26.00 |
| **SkyPeak-11n** | **1.50** | **4.70** | **11.90** |
| SkyPeak + SAHI | 6.90 | 16.40 | 23.20 |

> **Key Finding**
>
> SkyPeak-11n reduced counting MAE by approximately
> 71% compared with the YOLO11 baseline.
>
> Sliced inference improved recall but did not always
> improve overall counting accuracy.

---

## 🔬 Learning from Failure

A good AI system should understand its limitations.

We examined a difficult aerial image containing
four annotated cars.

| Method | Predicted Cars | Correct Matches |
|---|---:|---:|
| YOLO11 | 3 | 0 |
| SkyPeak-11n | 2 | 1 |
| SkyPeak + SAHI | 3 | 2 |

The baseline predicted a count close to the actual
count but failed to correctly match individual cars.

This demonstrates why counting error alone is not
sufficient for evaluating object detection.

Our application therefore includes confidence-based
review and human-assisted correction.

---

## 🤝 Human-in-the-Loop AI

```mermaid
flowchart LR
    A[AI Prediction] --> B[Inspect Cars]
    B --> C[Add Missed Cars]
    B --> D[Remove False Positives]
    C --> E[Corrected Count]
    D --> E
    E --> F[Export Results]

    style A fill:#1d4ed8,color:#fff
    style E fill:#15803d,color:#fff
```

### Detection Colour Legend

| Colour | Meaning |
|---|---|
| 🟢 Green | Above review threshold |
| 🟡 Yellow | Low-confidence detection |
| 🔵 Blue | Manually added car |

Detections below 45% confidence are highlighted
for review.

Users can inspect, correct and export the final
detections without retraining the AI model.

---

## 🛠 Technology Stack

<div align="center">

| Layer | Technologies |
|---|---|
| Frontend | React · Vite · CSS |
| Backend | FastAPI · Uvicorn |
| AI Framework | PyTorch |
| Detection | YOLO11 · SkyPeak-11n |
| Sliced Inference | SAHI |
| Computer Vision | OpenCV · Pillow |
| Evaluation | NumPy · Pandas |
| Dataset | VisDrone2019-DET |

</div>

---

## 📁 Project Structure

    AeroTrafficAI/
    ├── backend/
    │   ├── main.py
    │   ├── detector.py
    │   ├── baseline.py
    │   └── improved.py
    │
    ├── experiments/
    │   ├── evaluate.py
    │   ├── error_analysis.py
    │   ├── detection_metrics.py
    │   ├── aerial_model.py
    │   ├── aerial_sahi.py
    │   └── final_evaluation.py
    │
    ├── frontend/
    │   ├── public/
    │   ├── src/
    │   │   ├── App.jsx
    │   │   ├── App.css
    │   │   ├── CarIllustration.jsx
    │   │   └── index.css
    │   └── package.json
    │
    ├── results/
    │   ├── final_summary.csv
    │   ├── final_category_summary.csv
    │   ├── final_evaluation.csv
    │   └── final_test_images.csv
    │
    ├── requirements.txt
    ├── README.md
    └── .gitignore

---

## 🚀 Installation

### Prerequisites

- Python 3.11
- Node.js compatible with Vite
- npm
- Git
- NVIDIA GPU optional

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd AeroTrafficAI
```

### 2. Create Virtual Environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

For GPU acceleration, install a compatible
CUDA-enabled PyTorch build from:

https://pytorch.org/get-started/locally/

### 4. Download Pretrained Models

Model checkpoints are not bundled with the repository.

Download YOLO11n from the official Ultralytics
distribution and place it at:

    AeroTrafficAI/yolo11n.pt

Download SkyPeak-11n from:

https://huggingface.co/Polymanius/skyPeak-11n

Place the checkpoint at:

    AeroTrafficAI/models/skyPeak-11n_best.pt

Follow the respective model licences.

### 5. Start the Backend

From the project root:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

API documentation:

http://127.0.0.1:8000/docs

### 6. Start the Frontend

Open a separate terminal:

```bash
cd frontend
npm ci
npm run dev
```

If no package lock file is available, use npm install.

Open the application:

**http://localhost:5173**

---

## 🖼 Sample Image Setup

Upload your own aerial image to use the application.

To enable the built-in sample button, place a
permitted PNG aerial traffic image at:

    frontend/public/assets/sample-traffic.png

Original dataset images are not bundled.

---

## 🔌 API Reference

### POST /detect

Accepts multipart form data.

| Parameter | Type | Description |
|---|---|---|
| file | Image | Aerial traffic photograph |
| mode | String | Detection method |

Supported modes:

- standard
- enhanced
- smart
- aerial_sahi

### Response

The API returns:

- Detection method
- Car count
- Bounding box coordinates
- Confidence scores
- Review flags
- Image dimensions
- Processing time

Bounding box format:

    [x_min, y_min, x_max, y_max]

---

## 🧪 Reproduce the Benchmark

Obtain the VisDrone2019-DET validation dataset
from its official distribution.

Expected structure:

    dataset/
    ├── images/
    └── annotations/

Install dependencies and obtain the model weights.

Run from the project root:

```bash
python experiments/final_evaluation.py
```

The evaluation results are stored in results/.

### Evaluation Metrics

- MAE: Mean absolute counting error
- Precision: Proportion of matched predictions
- Recall: Proportion of matched ground-truth cars
- F1: Harmonic mean of precision and recall
- IoU: Bounding box overlap

The evaluation uses simplified greedy matching
with an IoU threshold of 0.5.

---

## ⚠️ Limitations

- Small and heavily occluded vehicles remain challenging.
- Confidence scores are not guaranteed correctness.
- The heatmap represents image-space vehicle concentration,
  not physical road density.
- The benchmark contains only 30 validation images.
- Different models use different inference configurations.
- The aerial pretrained model may have encountered
  related validation imagery during development.
- Independent cross-dataset generalization is not established.
- Evaluation is not the official VisDrone evaluation protocol.
- Clean-environment installation requires verification.

---

## 🔮 Future Roadmap

- [ ] Larger independent evaluation datasets
- [ ] Domain-specific model fine-tuning
- [ ] Improved duplicate detection suppression
- [ ] Real-time video analysis
- [ ] Vehicle tracking
- [ ] Edge-device deployment
- [ ] Geospatial traffic intelligence

---

## 🙏 Acknowledgements

- Coding Club, IIT Guwahati — Udbhav'26
- Ultralytics — YOLO11
- Polymanius — SkyPeak-11n pretrained model
- SAHI — Sliced Aided Hyper Inference
- VisDrone — Aerial object detection dataset

Third-party models, datasets and software remain
subject to their respective licences.

This project is a noncommercial academic prototype.

---

<div align="center">

### 🚘 AeroTraffic AI

**From aerial pixels to actionable traffic insights.**

Built for Udbhav'26

Coding Club · IIT Guwahati

Computer Vision · Smart Mobility · Human-in-the-Loop AI

</div>
