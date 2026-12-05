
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

WEIGHTS = str(ROOT / "yolo11n.pt")

device = "cuda:0" if torch.cuda.is_available() else "cpu"

print("Using device:", device)

baseline = YOLO(WEIGHTS)

improved = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path=WEIGHTS,
    confidence_threshold=0.25,
    device=device,
    image_size=640
)


def count_actual_cars(path):
    count = 0

    with open(path, "r") as file:
        for line in file:
            values = line.strip().split(",")

            if len(values) >= 8:
                if int(values[4]) == 1 and int(values[5]) == 4:
                    count += 1

    return count


# Group images according to actual car count
groups = {
    "Sparse": [],
    "Moderate": [],
    "Crowded": []
}

for image_path in sorted(IMAGE_DIR.glob("*.jpg")):

    # Exclude the image already used for development
    if image_path.name == "0000001_02999_d_0000005.jpg":
        continue

    annotation = ANNOTATION_DIR / f"{image_path.stem}.txt"

    if not annotation.exists():
        continue

    count = count_actual_cars(annotation)

    if 1 <= count <= 15:
        groups["Sparse"].append((image_path, count))

    elif 16 <= count <= 40:
        groups["Moderate"].append((image_path, count))

    elif count > 40:
        groups["Crowded"].append((image_path, count))


# Reproducible random selection
random.seed(42)

selected = []

for category, items in groups.items():
    samples = random.sample(items, min(10, len(items)))

    for image_path, count in samples:
        selected.append((category, image_path, count))


print("Total evaluation images:", len(selected))

# Warm up both models using the development image
warmup = IMAGE_DIR / "0000001_02999_d_0000005.jpg"

baseline.predict(
    str(warmup),
    classes=[2],
    conf=0.25,
    imgsz=640,
    device=device,
    verbose=False
)

get_sliced_prediction(
    str(warmup),
    improved,
    slice_height=640,
    slice_width=640,
    overlap_height_ratio=0.2,
    overlap_width_ratio=0.2,
    perform_standard_pred=True,
    postprocess_type="NMS",
    postprocess_match_metric="IOU",
    postprocess_match_threshold=0.5,
    verbose=0
)

rows = []

for index, (category, image_path, actual) in enumerate(selected):

    # Baseline detection
    start = time.perf_counter()

    baseline_result = baseline.predict(
        str(image_path),
        classes=[2],
        conf=0.25,
        imgsz=640,
        device=device,
        verbose=False
    )[0]

    baseline_time = time.perf_counter() - start
    baseline_count = len(baseline_result.boxes)

    # Improved detection
    start = time.perf_counter()

    improved_result = get_sliced_prediction(
        str(image_path),
        improved,
        slice_height=640,
        slice_width=640,
        overlap_height_ratio=0.2,
        overlap_width_ratio=0.2,
        perform_standard_pred=True,
        postprocess_type="NMS",
        postprocess_match_metric="IOU",
        postprocess_match_threshold=0.5,
        verbose=0
    )

    improved_time = time.perf_counter() - start

    improved_count = sum(
        obj.category.id == 2
        for obj in improved_result.object_prediction_list
    )

    rows.append({
        "Image": image_path.name,
        "Category": category,
        "Actual": actual,
        "Baseline": baseline_count,
        "Improved": improved_count,
        "Baseline_Error": abs(actual - baseline_count),
        "Improved_Error": abs(actual - improved_count),
        "Baseline_Time": baseline_time,
        "Improved_Time": improved_time
    })

    print(
        f"[{index + 1}/{len(selected)}] "
        f"{category} | Actual: {actual} | "
        f"Baseline: {baseline_count} | "
        f"Improved: {improved_count}"
    )


df = pd.DataFrame(rows)

if df.empty:
    raise RuntimeError("No evaluation images found.")

df.to_csv(
    RESULT_DIR / "evaluation_results.csv",
    index=False
)

baseline_mae = df["Baseline_Error"].mean()
improved_mae = df["Improved_Error"].mean()

print("\n===== FINAL EVALUATION =====")

print(f"Baseline MAE: {baseline_mae:.2f}")
print(f"Improved MAE: {improved_mae:.2f}")

if baseline_mae > 0:
    reduction = (
        (baseline_mae - improved_mae)
        / baseline_mae
    ) * 100

    print(f"Error reduction: {reduction:.2f}%")

print("\n===== CATEGORY-WISE RESULTS =====")

summary = df.groupby("Category")[
    [
        "Baseline_Error",
        "Improved_Error",
        "Baseline_Time",
        "Improved_Time"
    ]
].mean()

print(summary.round(3))

summary.to_csv(
    RESULT_DIR / "category_summary.csv"
)

print("\nEvaluation completed successfully.")
