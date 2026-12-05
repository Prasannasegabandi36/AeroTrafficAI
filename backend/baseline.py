
from ultralytics import YOLO
from pathlib import Path
import cv2
import time

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "dataset" / "images"
ANNOTATION_DIR = ROOT / "dataset" / "annotations"
RESULT_DIR = ROOT / "results"

RESULT_DIR.mkdir(exist_ok=True)

# Load pretrained model
model = YOLO("yolo11n.pt")

# Select first image
images = sorted(IMAGE_DIR.glob("*.jpg"))

if not images:
    raise FileNotFoundError("No images found in dataset/images")

image_path = images[0]

# Read actual car count from VisDrone annotations
annotation_path = ANNOTATION_DIR / f"{image_path.stem}.txt"

actual_count = 0

with open(annotation_path, "r") as file:
    for line in file:
        values = line.strip().split(",")

        if len(values) >= 8:
            valid = int(values[4])
            category = int(values[5])

            # VisDrone category 4 represents cars
            if valid == 1 and category == 4:
                actual_count += 1

# Run YOLO detection
start = time.perf_counter()

result = model.predict(
    source=str(image_path),
    classes=[2],
    conf=0.25,
    imgsz=640,
    verbose=False
)[0]

elapsed = time.perf_counter() - start

predicted_count = len(result.boxes)
absolute_error = abs(actual_count - predicted_count)

# Save detection image
output_path = RESULT_DIR / "baseline_output.jpg"
cv2.imwrite(str(output_path), result.plot())

# Print results
print("\n===== BASELINE RESULTS =====")
print(f"Image: {image_path.name}")
print(f"Actual cars: {actual_count}")
print(f"Detected cars: {predicted_count}")
print(f"Absolute counting error: {absolute_error}")
print(f"Processing time: {elapsed:.2f} seconds")
print(f"Output saved: {output_path}")
