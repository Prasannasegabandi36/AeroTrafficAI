
from pathlib import Path
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
import torch
import cv2
import time

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "dataset" / "images"
ANNOTATION_DIR = ROOT / "dataset" / "annotations"
RESULT_DIR = ROOT / "results"

RESULT_DIR.mkdir(exist_ok=True)

# Select the difficult test image
image_path = IMAGE_DIR / "0000364_00589_d_0000798.jpg"

annotation_path = ANNOTATION_DIR / f"{image_path.stem}.txt"

# Count actual cars
actual_count = 0
ground_truth = []

with open(annotation_path, "r") as file:
    for line in file:
        values = line.strip().split(",")

        if len(values) >= 8:
            if int(values[4]) == 1 and int(values[5]) == 4:
                actual_count += 1

                x, y, w, h = map(int, values[:4])
                ground_truth.append([x, y, x + w, y + h])

# Select GPU or CPU
device = "cuda:0" if torch.cuda.is_available() else "cpu"

print("Using device:", device)

# Load pretrained YOLO model
detection_model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path=str(ROOT / "yolo11n.pt"),
    confidence_threshold=0.25,
    device=device,
    image_size=640
)

# Perform sliced detection using smaller tiles
start = time.perf_counter()

result = get_sliced_prediction(
    str(image_path),
    detection_model,
    slice_height=320,
    slice_width=320,
    overlap_height_ratio=0.2,
    overlap_width_ratio=0.2,
    perform_standard_pred=True,
    postprocess_type="NMS",
    postprocess_match_metric="IOU",
    postprocess_match_threshold=0.5,
    verbose=0
)

elapsed = time.perf_counter() - start

# Keep only cars
cars = [
    obj for obj in result.object_prediction_list
    if obj.category.id == 2
]

predicted_count = len(cars)
absolute_error = abs(actual_count - predicted_count)


# Calculate IoU
def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = (
        (box1[2] - box1[0]) *
        (box1[3] - box1[1])
    )

    area2 = (
        (box2[2] - box2[0]) *
        (box2[3] - box2[1])
    )

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


# Evaluate correct and incorrect detections
matched = set()
tp = 0
fp = 0

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError(image_path)

cars = sorted(
    cars,
    key=lambda car: car.score.value,
    reverse=True
)

for car in cars:

    bbox = car.bbox.to_xyxy()
    best_iou = 0
    best_index = -1

    for index, actual in enumerate(ground_truth):

        if index in matched:
            continue

        iou = calculate_iou(bbox, actual)

        if iou > best_iou:
            best_iou = iou
            best_index = index

    if best_iou >= 0.5:
        tp += 1
        matched.add(best_index)
        color = (0, 255, 0)
        label = "Correct"
    else:
        fp += 1
        color = (0, 0, 255)
        label = "False"

    x1, y1, x2, y2 = map(int, bbox)

    cv2.rectangle(
        image, (x1, y1), (x2, y2),
        color, 2
    )

    cv2.putText(
        image,
        f"{label} {car.score.value:.2f}",
        (x1, max(15, y1 - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        color,
        1
    )

# Draw missed actual cars
for index, bbox in enumerate(ground_truth):

    if index not in matched:

        x1, y1, x2, y2 = map(int, bbox)

        cv2.rectangle(
            image, (x1, y1), (x2, y2),
            (255, 0, 0), 2
        )

        cv2.putText(
            image,
            "Missed car",
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 0, 0),
            1
        )

# Calculate evaluation metrics
fn = actual_count - tp

precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0

f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)

# Save new output without overwriting previous results
output_path = RESULT_DIR / "improved_320_output.jpg"

cv2.imwrite(str(output_path), image)

# Print results
print("\n===== IMPROVED 320 RESULTS =====")
print("Method: YOLO11 + SAHI")
print("Tile size: 320 x 320")
print("Image:", image_path.name)
print("Actual cars:", actual_count)
print("Detected cars:", predicted_count)
print("Absolute counting error:", absolute_error)

print("\n===== DETECTION METRICS =====")
print("True positives:", tp)
print("False positives:", fp)
print("False negatives:", fn)
print(f"Precision: {precision:.2%}")
print(f"Recall: {recall:.2%}")
print(f"F1-score: {f1:.2%}")

print(f"\nProcessing time: {elapsed:.2f} seconds")
print("Output saved:", output_path)
