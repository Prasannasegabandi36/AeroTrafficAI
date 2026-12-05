
from pathlib import Path
from collections import Counter
import cv2

ROOT = Path(__file__).resolve().parents[1]

IMAGE_NAME = "0000364_00589_d_0000798"

image_path = ROOT / "dataset" / "images" / f"{IMAGE_NAME}.jpg"

annotation_path = (
    ROOT / "dataset" / "annotations" / f"{IMAGE_NAME}.txt"
)

CLASS_NAMES = {
    0: "Ignored region",
    1: "Pedestrian",
    2: "People",
    3: "Bicycle",
    4: "Car",
    5: "Van",
    6: "Truck",
    7: "Tricycle",
    8: "Awning-tricycle",
    9: "Bus",
    10: "Motor",
    11: "Others"
}

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError(image_path)

counts = Counter()

with open(annotation_path, "r") as file:

    for line in file:

        values = line.strip().split(",")

        if len(values) < 8:
            continue

        x, y, w, h = map(int, values[:4])
        valid = int(values[4])
        category = int(values[5])

        if valid != 1:
            continue

        label = CLASS_NAMES.get(category, "Unknown")

        counts[label] += 1

        color = (
            (0, 255, 0) if category == 4
            else (0, 165, 255)
        )

        cv2.rectangle(
            image,
            (x, y),
            (x + w, y + h),
            color,
            2
        )

        cv2.putText(
            image,
            label,
            (x, max(12, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1
        )

output_path = ROOT / "results" / "ground_truth.jpg"

cv2.imwrite(str(output_path), image)

print("\n===== GROUND TRUTH ANALYSIS =====")

for label, count in counts.items():
    print(f"{label}: {count}")

print("\nActual cars:", counts["Car"])
print("Output saved:", output_path)
