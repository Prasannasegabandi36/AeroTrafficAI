
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.detector import detect_cars

IMAGE_NAME = "0000364_00589_d_0000798"

image_path = (
    ROOT / "dataset" / "images" / f"{IMAGE_NAME}.jpg"
)

annotation_path = (
    ROOT / "dataset" / "annotations" / f"{IMAGE_NAME}.txt"
)

# Read actual car bounding boxes
ground_truth = []

with open(annotation_path, "r") as file:
    for line in file:
        values = line.strip().split(",")

        if len(values) >= 8:
            if int(values[4]) == 1 and int(values[5]) == 4:

                x, y, w, h = map(int, values[:4])

                ground_truth.append([
                    x, y, x + w, y + h
                ])


# Calculate Intersection over Union
def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = (
        max(0, x2 - x1) * max(0, y2 - y1)
    )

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


# Evaluate predicted bounding boxes
def evaluate(detections):

    matched = set()
    tp = 0
    fp = 0

    detections = sorted(
        detections,
        key=lambda d: d["confidence"],
        reverse=True
    )

    for detection in detections:

        best_iou = 0
        best_index = -1

        for index, actual in enumerate(ground_truth):

            if index in matched:
                continue

            iou = calculate_iou(
                detection["bbox"], actual
            )

            if iou > best_iou:
                best_iou = iou
                best_index = index

        if best_iou >= 0.5:
            tp += 1
            matched.add(best_index)
        else:
            fp += 1

    fn = len(ground_truth) - tp

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print("True positives:", tp)
    print("False positives:", fp)
    print("False negatives:", fn)
    print(f"Precision: {precision:.2%}")
    print(f"Recall: {recall:.2%}")
    print(f"F1-score: {f1:.2%}")


# Compare all three detection modes
for mode in ["standard", "enhanced", "smart"]:

    result = detect_cars(image_path, mode=mode)

    print(f"\n===== {mode.upper()} =====")
    print("Selected method:", result["method"])
    print("Actual cars:", len(ground_truth))
    print("Predicted cars:", result["car_count"])

    evaluate(result["detections"])
