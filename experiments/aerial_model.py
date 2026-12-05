
from pathlib import Path
from ultralytics import YOLO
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

device = 0 if torch.cuda.is_available() else "cpu"

model = YOLO(str(MODEL_PATH))

# Automatically identify the car class
car_id = next(
    int(k) for k, v in model.names.items()
    if v.lower() == "car"
)

print("Device:", device)
print("Model classes:", model.names)
print("Car class ID:", car_id)

ground_truth = []

with open(ANNOTATION_PATH) as file:
    for line in file:
        values = line.strip().split(",")

        if len(values) >= 8:
            if int(values[4]) == 1 and int(values[5]) == 4:
                x, y, w, h = map(int, values[:4])
                ground_truth.append([x, y, x+w, y+h])


def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2-x1) * max(0, y2-y1)

    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0


start = time.perf_counter()

result = model.predict(
    source=str(IMAGE_PATH),
    classes=[car_id],
    conf=0.25,
    imgsz=960,
    device=device,
    verbose=False
)[0]

elapsed = time.perf_counter() - start

predictions = sorted(
    result.boxes,
    key=lambda box: float(box.conf[0]),
    reverse=True
)

matched = set()
tp = 0
fp = 0

image = cv2.imread(str(IMAGE_PATH))

for prediction in predictions:

    bbox = prediction.xyxy[0].tolist()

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
        image, (x1, y1), (x2, y2), color, 2
    )

    cv2.putText(
        image,
        label,
        (x1, max(12, y1-5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4, color, 1
    )

for index, bbox in enumerate(ground_truth):
    if index not in matched:
        x1, y1, x2, y2 = bbox

        cv2.rectangle(
            image, (x1, y1), (x2, y2),
            (255, 0, 0), 2
        )

        cv2.putText(
            image, "Missed",
            (x1, max(12, y1-5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4, (255, 0, 0), 1
        )

fn = len(ground_truth) - tp

precision = tp / (tp+fp) if tp+fp else 0
recall = tp / (tp+fn) if tp+fn else 0

f1 = (
    2 * precision * recall / (precision+recall)
    if precision+recall else 0
)

output = ROOT / "results" / "aerial_model_output.jpg"
output.parent.mkdir(exist_ok=True)

cv2.imwrite(str(output), image)

print("\n===== AERIAL MODEL RESULTS =====")
print("Actual cars:", len(ground_truth))
print("Detected cars:", len(predictions))
print("True positives:", tp)
print("False positives:", fp)
print("False negatives:", fn)
print("Counting error:", abs(
    len(ground_truth) - len(predictions)
))
print(f"Precision: {precision:.2%}")
print(f"Recall: {recall:.2%}")
print(f"F1-score: {f1:.2%}")
print(f"Processing time: {elapsed:.3f}s")
print("Output saved:", output)
