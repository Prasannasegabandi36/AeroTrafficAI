
# AeroTraffic AI — Engineering Brief

> Intelligence from Above

**Hackathon:** Udbhav'26 — IIT Guwahati  
**Domain:** Computer Vision  
**Problem Statement:** PS2 — Aerial Traffic Counter

---

## 1. Problem

Detecting and counting cars in aerial images is
challenging because vehicles appear extremely small,
crowded and partially occluded.

General-purpose object detectors may miss small cars
or incorrectly classify other objects as cars.

Our objective is to improve aerial car counting while
allowing users to manually correct AI predictions.

## 2. Proposed Solution

AeroTraffic AI is a full-stack computer vision
application that combines:

- Pretrained aerial-specific object detection
- Sliced Aided Hyper Inference (SAHI)
- Confidence-based detection review
- Human-assisted correction
- Interactive traffic visualization

The application accepts a single aerial image and
returns car counts, bounding boxes, confidence scores
and processing time.

## 3. System Architecture

```mermaid
flowchart LR
    A[Aerial Image] --> B[FastAPI]
    B --> C[AI Detector]
    C --> D[Bounding Boxes]
    D --> E[React Dashboard]
    E --> F[Human Correction]
    F --> G[Final Count and Export]

    style A fill:#1d4ed8,color:#fff
    style C fill:#7e22ce,color:#fff
    style F fill:#b45309,color:#fff
    style G fill:#15803d,color:#fff
```

## 4. Baseline and Refinements

### Baseline: YOLO11n

A general-purpose pretrained object detector
used as the initial reference.

### Refinement 1: YOLO11 + SAHI

Overlapping image tiles improve the visibility
of small vehicles.

### Refinement 2: SkyPeak-11n

An aerial-specific pretrained model is used
to improve detection in drone imagery.

### Refinement 3: SkyPeak + SAHI

Combines aerial-specific detection with
overlapping sliced inference.

## 5. Experimental Methodology

Dataset: VisDrone2019-DET validation

Evaluation images: 30

- Sparse traffic: 10 images
- Moderate traffic: 10 images
- Crowded traffic: 10 images

All four configurations were evaluated on
the same selected images.

Detection matching uses a simplified greedy
matching procedure with IoU threshold 0.5.

Metrics:

- Mean Absolute Counting Error (MAE)
- Precision
- Recall
- F1-score

## 6. Experimental Results

| Model | MAE | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| YOLO11 | 20.80 | 74.68% | 29.41% | 42.20% |
| YOLO11 + SAHI | 13.30 | 64.97% | 51.56% | 57.50% |
| SkyPeak-11n | 6.03 | 79.64% | 80.36% | 80.00% |
| SkyPeak + SAHI | 15.50 | 59.67% | 86.40% | 70.59% |

### Sparse and Crowded Traffic Results

| Model | Sparse MAE | Crowded MAE |
|---|---:|---:|
| YOLO11 | 3.40 | 44.40 |
| YOLO11 + SAHI | 3.30 | 26.00 |
| SkyPeak-11n | 1.50 | 11.90 |
| SkyPeak + SAHI | 6.90 | 23.20 |

### Key Findings

- SkyPeak-11n reduced counting MAE by approximately 71%.
- SkyPeak-11n achieved the highest F1-score of 80%.
- SkyPeak + SAHI achieved the highest recall of 86.40%.
- Sliced inference can increase false-positive detections.

SkyPeak-11n was selected as the recommended
configuration based on its counting and detection
performance in this benchmark.

## 7. Failure Analysis

Image: 0000364_00589_d_0000798.jpg

Actual annotated car count: 4

| Method | Predicted | TP | FP | FN |
|---|---:|---:|---:|---:|
| YOLO11 | 3 | 0 | 3 | 4 |
| SkyPeak-11n | 2 | 1 | 1 | 3 |
| SkyPeak + SAHI | 3 | 2 | 1 | 2 |

The baseline failed to correctly match any of
the four annotated cars.

Sliced aerial-specific inference recovered two
correct detections but still missed two cars.

This demonstrates that counting accuracy alone
does not guarantee correct object localization.

Potential contributing factors include small
object size, image resolution and occlusion.
These require further visual investigation.

## 8. Human-in-the-Loop Correction

Users can:

- Inspect bounding boxes and confidence scores.
- Review detections below 45% confidence.
- Draw boxes around missed cars.
- Remove false-positive detections.
- Reset predictions.
- Export original and corrected results.

The corrected count updates immediately.

## 9. Engineering Decisions

| Decision | Reason |
|---|---|
| SkyPeak-11n as default | Lowest benchmark MAE |
| SAHI as optional mode | Higher recall in some scenes |
| Confidence-based review | Helps identify uncertain predictions |
| FastAPI backend | Structured inference API |
| React frontend | Interactive image correction |
| JSON export | Machine-readable results |

## 10. Limitations

- Limited 30-image validation benchmark.
- Potential overlap with pretrained model development data.
- Independent cross-dataset generalization is unverified.
- Different inference configurations across models.
- Simplified matching rather than official VisDrone evaluation.
- Heatmap represents image-space concentration.
- Small and occluded cars may still be missed.

## 11. Future Scope

- Independent cross-dataset evaluation
- Aerial-specific fine-tuning
- Improved duplicate suppression
- Video-based traffic analysis
- Vehicle tracking and edge deployment

## 12. Conclusion

AeroTraffic AI demonstrates an interactive aerial
car-counting system that combines pretrained AI
models, experimental comparison and human verification.

The recommended model achieved a counting MAE
of 6.03 compared with 20.80 for the baseline
on the selected benchmark.

The application provides a practical workflow
for detecting, inspecting, correcting and exporting
aerial vehicle detections.

## Acknowledgements

- Ultralytics — YOLO11
- Polymanius — SkyPeak-11n pretrained model
- SAHI — Sliced Aided Hyper Inference
- VisDrone2019-DET dataset
- Coding Club, IIT Guwahati

Third-party assets remain subject to their
respective licences.
