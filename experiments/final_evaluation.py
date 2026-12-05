
from pathlib import Path
import random
import time
import torch
import pandas as pd

from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "dataset" / "images"
ANNOTATION_DIR = ROOT / "dataset" / "annotations"
RESULT_DIR = ROOT / "results"

RESULT_DIR.mkdir(exist_ok=True)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

print("Using device:", DEVICE)

COCO_WEIGHTS = str(ROOT / "yolo11n.pt")

AERIAL_WEIGHTS = str(
    ROOT / "models" / "skyPeak-11n_best.pt"
)

# Load models
yolo = YOLO(COCO_WEIGHTS)
aerial = YOLO(AERIAL_WEIGHTS)

yolo_sahi = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path=COCO_WEIGHTS,
    confidence_threshold=0.25,
    device=DEVICE,
    image_size=640
)

aerial_sahi = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path=AERIAL_WEIGHTS,
    confidence_threshold=0.25,
    device=DEVICE,
    image_size=960
)


def read_ground_truth(image_path):

    annotation = (
        ANNOTATION_DIR / f"{image_path.stem}.txt"
    )

    boxes = []

    with open(annotation) as file:
        for line in file:
            values = line.strip().split(",")

            if len(values) >= 8:
                if int(values[4]) == 1 and int(values[5]) == 4:

                    x, y, w, h = map(int, values[:4])

                    boxes.append([
                        x, y, x + w, y + h
                    ])

    return boxes


def iou(a, b):

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = (
        max(0, x2-x1) * max(0, y2-y1)
    )

    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0


def calculate_metrics(predictions, ground_truth):

    matched = set()
    tp = 0
    fp = 0

    predictions = sorted(
        predictions,
        key=lambda p: p["confidence"],
        reverse=True
    )

    for prediction in predictions:

        best_iou = 0
        best_index = -1

        for index, actual in enumerate(ground_truth):

            if index in matched:
                continue

            score = iou(prediction["bbox"], actual)

            if score > best_iou:
                best_iou = score
                best_index = index

        if best_iou >= 0.5:
            tp += 1
            matched.add(best_index)
        else:
            fp += 1

    fn = len(ground_truth) - tp

    return tp, fp, fn


def standard_predict(model, image_path, car_id, size):

    result = model.predict(
        str(image_path),
        classes=[car_id],
        conf=0.25,
        imgsz=size,
        device=DEVICE,
        verbose=False
    )[0]

    return [
        {
            "bbox": box.xyxy[0].tolist(),
            "confidence": float(box.conf[0])
        }
        for box in result.boxes
    ]


def sliced_predict(model, image_path, car_id, tile):

    result = get_sliced_prediction(
        str(image_path),
        model,
        slice_height=tile,
        slice_width=tile,
        overlap_height_ratio=0.2,
        overlap_width_ratio=0.2,
        perform_standard_pred=True,
        postprocess_type="NMS",
        postprocess_match_metric="IOU",
        postprocess_match_threshold=0.5,
        verbose=0
    )

    return [
        {
            "bbox": obj.bbox.to_xyxy(),
            "confidence": float(obj.score.value)
        }
        for obj in result.object_prediction_list
        if obj.category.id == car_id
    ]


methods = {
    "YOLO11": lambda path: standard_predict(
        yolo, path, 2, 640
    ),

    "YOLO11_SAHI": lambda path: sliced_predict(
        yolo_sahi, path, 2, 640
    ),

    "SkyPeak": lambda path: standard_predict(
        aerial, path, 3, 960
    ),

    "SkyPeak_SAHI": lambda path: sliced_predict(
        aerial_sahi, path, 3, 320
    )
}

# Exclude previously inspected images
excluded = {
    "0000001_02999_d_0000005.jpg",
    "0000364_00589_d_0000798.jpg"
}

# Exclude previous 30-image evaluation set
previous_csv = RESULT_DIR / "evaluation_results.csv"

if previous_csv.exists():

    previous = pd.read_csv(previous_csv)

    excluded.update(
        previous["Image"].astype(str).tolist()
    )

groups = {
    "Sparse": [],
    "Moderate": [],
    "Crowded": []
}

for image_path in sorted(IMAGE_DIR.glob("*.jpg")):

    if image_path.name in excluded:
        continue

    annotation = (
        ANNOTATION_DIR / f"{image_path.stem}.txt"
    )

    if not annotation.exists():
        continue

    ground_truth = read_ground_truth(image_path)
    count = len(ground_truth)

    if 1 <= count <= 15:
        groups["Sparse"].append(image_path)

    elif 16 <= count <= 40:
        groups["Moderate"].append(image_path)

    elif count > 40:
        groups["Crowded"].append(image_path)


random.seed(2026)

selected = []

for category, images in groups.items():

    samples = random.sample(
        images, min(10, len(images))
    )

    for image_path in samples:
        selected.append((category, image_path))

if not selected:
    raise RuntimeError("No evaluation images found")

print("Total evaluation images:", len(selected))

# Save evaluation image list
pd.DataFrame([
    {
        "Category": category,
        "Image": path.name
    }
    for category, path in selected
]).to_csv(
    RESULT_DIR / "final_test_images.csv",
    index=False
)

# Warm up all models
warmup = (
    IMAGE_DIR / "0000001_02999_d_0000005.jpg"
)

print("Warming up models...")

for predict in methods.values():
    predict(warmup)

rows = []

for index, (category, image_path) in enumerate(selected):

    ground_truth = read_ground_truth(image_path)
    actual = len(ground_truth)

    print(
        f"\n[{index+1}/{len(selected)}] "
        f"{category} | Actual: {actual}"
    )

    for name, predict in methods.items():

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        start = time.perf_counter()

        predictions = predict(image_path)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        tp, fp, fn = calculate_metrics(
            predictions, ground_truth
        )

        predicted = len(predictions)

        rows.append({
            "Image": image_path.name,
            "Category": category,
            "Method": name,
            "Actual": actual,
            "Predicted": predicted,
            "Absolute_Error": abs(actual-predicted),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "Time": elapsed
        })

        print(
            f"  {name}: "
            f"Count={predicted}, "
            f"TP={tp}, FP={fp}, FN={fn}"
        )

    # Save progress after every image
    pd.DataFrame(rows).to_csv(
        RESULT_DIR / "final_evaluation.csv",
        index=False
    )


df = pd.DataFrame(rows)

summary_rows = []

for name, group in df.groupby("Method"):

    tp = group["TP"].sum()
    fp = group["FP"].sum()
    fn = group["FN"].sum()

    precision = tp / (tp+fp) if tp+fp else 0
    recall = tp / (tp+fn) if tp+fn else 0

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall else 0
    )

    summary_rows.append({
        "Method": name,
        "Images": len(group),
        "MAE": group["Absolute_Error"].mean(),
        "Precision": precision * 100,
        "Recall": recall * 100,
        "F1": f1 * 100,
        "Average_Time": group["Time"].mean()
    })

summary = pd.DataFrame(summary_rows)

summary = summary.sort_values(
    "F1", ascending=False
)

summary.to_csv(
    RESULT_DIR / "final_summary.csv",
    index=False
)

category_summary = df.groupby(
    ["Method", "Category"]
)["Absolute_Error"].mean().unstack()

category_summary.to_csv(
    RESULT_DIR / "final_category_summary.csv"
)

print("\n===== FINAL MODEL COMPARISON =====")
print(summary.round(3).to_string(index=False))

print("\n===== CATEGORY-WISE MAE =====")
print(category_summary.round(3))

print("\nEvaluation completed successfully.")
