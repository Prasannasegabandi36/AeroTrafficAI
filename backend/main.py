
from fastapi import FastAPI, UploadFile, File, Form
from fastapi import HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from PIL import Image, ImageOps
from io import BytesIO
from tempfile import TemporaryDirectory
from threading import Lock
from starlette.concurrency import run_in_threadpool

from backend.detector import detect_cars

app = FastAPI(
    title="AeroTraffic AI",
    description="Intelligent Aerial Traffic Analytics",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_methods=["*"],
    allow_headers=["*"]
)

MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000

model_lock = Lock()


@app.get("/")
def home():
    return {
        "project": "AeroTraffic AI",
        "status": "Backend running successfully",
        "version": "1.0.0"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


def process_image(data, mode):

    with TemporaryDirectory() as temp_dir:

        image_path = Path(temp_dir) / "input.png"

        try:
            with Image.open(BytesIO(data)) as image:

                if image.format not in ["JPEG", "PNG", "WEBP"]:
                    raise ValueError("Unsupported image format")

                if image.width * image.height > MAX_PIXELS:
                    raise ValueError("Image resolution too large")

                image = ImageOps.exif_transpose(image)
                image.convert("RGB").save(image_path)

        except Exception:
            raise HTTPException(
                status_code=400,
                detail="Invalid or unsupported image"
            )

        with model_lock:
            result = detect_cars(image_path, mode=mode)

        return result


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    mode: str = Form("smart")
):

    if mode not in [
    "standard",
    "enhanced",
    "smart",
    "aerial_sahi"
]:
        raise HTTPException(
            status_code=400,
            detail="Invalid detection mode"
        )

    try:
        data = await file.read(MAX_FILE_SIZE + 1)
    finally:
        await file.close()

    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds 10 MB limit"
        )

    if not data:
        raise HTTPException(
            status_code=400,
            detail="Empty image file"
        )

    result = await run_in_threadpool(
        process_image, data, mode
    )

    return result
