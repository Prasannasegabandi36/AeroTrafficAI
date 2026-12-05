
from pathlib import Path
from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from PIL import Image
import torch
import time
import json

ROOT = Path(__file__).resolve().parents[1]

COCO_WEIGHTS = ROOT / "yolo11n.pt"

AERIAL_WEIGHTS = (
    ROOT / "models" / "skyPeak-11n_best.pt"
)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

print("AeroTraffic AI device:", DEVICE)

# Load standard YOLO
yolo = YOLO(str(COCO_WEIGHTS))

# Load aerial-specific model
aerial = YOLO(str(AERIAL_WEIGHTS))

# COCO sliced detection
sahi_model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path=str(COCO_WEIGHTS),
    confidence_threshold=0.25,
    device=DEVICE,
    image_size=640
)

# Aerial sliced detection
aerial_sahi = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path=str(AERIAL_WEIGHTS),
    confidence_threshold=0.25,
    device=DEVICE,
    image_size=960
)


def standard_detection(
    image_path, model, car_id, size
):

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
            "confidence": float(box.conf[0]),
            "label": "car"
        }
        for box in result.boxes
    ]


def sliced_detection(
    image_path, model, car_id, tile
):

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
            "bbox": [
                float(v)
                for v in obj.bbox.to_xyxy()
            ],
            "confidence": float(obj.score.value),
            "label": "car"
        }
        for obj in result.object_prediction_list
        if obj.category.id == car_id
    ]


def detect_cars(image_path, mode="smart"):

    allowed_modes = [
        "standard",
        "enhanced",
        "smart",
        "aerial_sahi"
    ]

    if mode not in allowed_modes:
        raise ValueError("Invalid detection mode")

    start = time.perf_counter()

    with Image.open(image_path) as image:
        width, height = image.size

    if mode == "standard":

        detections = standard_detection(
            image_path, yolo, 2, 640
        )

        method = "YOLO11"

        reason = (
            "General-purpose baseline detector."
        )

    elif mode == "enhanced":

        detections = sliced_detection(
            image_path, sahi_model, 2, 640
        )

        method = "YOLO11 + SAHI"

        reason = (
            "Overlapping image tiles improve "
            "small-object visibility."
        )

    elif mode == "aerial_sahi":

        detections = sliced_detection(
            image_path, aerial_sahi, 3, 320
        )

        method = "SkyPeak + SAHI"

        reason = (
            "Experimental high-recall mode. "
            "May introduce additional false positives."
        )

    else:

        detections = standard_detection(
            image_path, aerial, 3, 960
        )

        method = "SkyPeak-11n"

        reason = (
            "Recommended aerial-specific detector. "
            "Achieved the lowest MAE and highest "
            "F1-score in our 30-image benchmark."
        )

    for index, detection in enumerate(detections):

        detection["id"] = index + 1

        detection["needs_review"] = (
            detection["confidence"] < 0.45
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    return {
        "method": method,
        "mode": mode,
        "reason": reason,
        "car_count": len(detections),
        "image_width": width,
        "image_height": height,
        "processing_time": round(
            time.perf_counter() - start, 3
        ),
        "detections": detections
    }


if __name__ == "__main__":

    image_path = (
        ROOT / "dataset" / "images"
        / "0000364_00589_d_0000798.jpg"
    )

    result = detect_cars(
        image_path,
        mode="smart"
    )

    output = (
        ROOT / "results"
        / "final_detection.json"
    )

    output.parent.mkdir(exist_ok=True)

    with open(output, "w") as file:
        json.dump(result, file, indent=4)

    print("\n===== FINAL DETECTION =====")
    print("Selected method:", result["method"])
    print("Detected cars:", result["car_count"])
    print("Reason:", result["reason"])
    print("Processing time:", result["processing_time"])
    print("Output saved:", output)
