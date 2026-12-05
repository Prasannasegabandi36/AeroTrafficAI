
from pathlib import Path
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
import torch
import cv2
import time

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "skyPeak-11n_best.pt"

IMAGE_PATH = (
    ROOT / "dataset" / "images"
    / "0000364_00589_d_0000798.jpg"
)

ANNOTATION_PATH = (
    ROOT / "dataset" / "annotations"
    / f"{IMAGE_PATH.stem}.txt"
)

RESULT_DIR = ROOT / "results"
RESULT_DIR.mkdir(exist_ok=True)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

print("Using device:", DEVICE)

# Load aerial-specific model
model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path=str(MODEL_PATH),
    confidence_threshold=0.25,
    device=DEVICE,
    image_size=960
)

# SkyPeak car class ID
CAR_ID = 3

# Read ground truth
ground_truth = []

with open(ANNOTATION_PATH) as file:
    for line in file:
        values = line.strip().split(",")

        if len(values) >= 8:
            if int(values[4]) == 1 and int(values[5]) == 4:

                x, y, w, h = map(int, values[:4])

                ground_truth.append([
                    x, y, x + w, y + h
                ])


def iou(a, b):

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = (
        max(0, x2 - x1) *
        max(0, y2 - y1)
    )

    area_a = (
        (a[2] - a[0]) *
        (a[3] - a[1])
    )

    area_b = (
        (b[2] - b[0]) *
        (b[3] - b[1])
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0


# Run sliced inference
start = time.perf_counter()

result = get_sliced_prediction(
    str(IMAGE_PATH),
    model,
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

cars = [
    obj for obj in result.object_prediction_list
    if obj.category.id == CAR_ID
]

cars.sort(
    key=lambda obj: obj.score.value,
    reverse=True
)

image = cv2.imread(str(IMAGE_PATH))

matched = set()
tp = 0
fp = 0

for car in cars:

    bbox = car.bbox.to_xyxy()

    best_iou = 0
    best_index = -1

    for index, actual in enumerate(ground_truth):

        if index in matched:
            continue

        score = iou(bbox, actual)

        if score > best_iou:
            best_iou = score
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
        (x1, max(12, y1 - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4, color, 1
    )

# Mark missed cars
for index, bbox in enumerate(ground_truth):

    if index not in matched:

        x1, y1, x2, y2 = bbox

        cv2.rectangle(
            image, (x1, y1), (x2, y2),
            (255, 0, 0), 2
        )

        cv2.putText(
            image,
            "Missed",
            (x1, max(12, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4, (255, 0, 0), 1
        )

fn = len(ground_truth) - tp

precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0

f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)

output = RESULT_DIR / "aerial_sahi_output.jpg"

cv2.imwrite(str(output), image)

print("\n===== AERIAL + SAHI RESULTS =====")
print("Actual cars:", len(ground_truth))
print("Detected cars:", len(cars))
print("True positives:", tp)
print("False positives:", fp)
print("False negatives:", fn)

print("Counting error:", abs(
    len(ground_truth) - len(cars)
))

print(f"Precision: {precision:.2%}")
print(f"Recall: {recall:.2%}")
print(f"F1-score: {f1:.2%}")
print(f"Processing time: {elapsed:.3f}s")
print("Output saved:", output)
