
import time
import threading
import math
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
from ultralytics import YOLO

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse


# =====================================================
# VISIONGUIDEAI PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = BASE_DIR / "web"

MODEL_PATH = BASE_DIR / "yolov8n.pt"
INDEX_FILE = WEB_DIR / "index.html"

CONF_THRESHOLD = 0.5
CONFIRM_FRAMES = 4
REPEAT_AFTER = 12
VOICE_COOLDOWN = 2.5
CAMERA_FOV = 60

# =====================================================
# FASTAPI APP
# =====================================================

app = FastAPI(
    title="VisionGuideAI",
    description="AI Object Detection Website Backend",
    version="1.1"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)

model = None
model_lock = threading.Lock()

session_counts = defaultdict(dict)
session_last_spoken = defaultdict(dict)
session_last_any_spoken = defaultdict(float)


# =====================================================
# OBJECT INFORMATION
# =====================================================

OBJECT_HEIGHTS = {
    "person": 1.70,
    "chair": 0.90,
    "bottle": 0.25,
    "cup": 0.12,
    "laptop": 0.23,
    "cell phone": 0.15,
    "bed": 0.60,
    "couch": 0.85,
    "dining table": 0.75,
    "tv": 0.60,
    "car": 1.50,
    "bicycle": 1.00,
    "motorcycle": 1.20,
    "bus": 3.00,
    "truck": 3.00,
    "dog": 0.60,
    "cat": 0.30,
    "book": 0.25,
    "clock": 0.30,
    "backpack": 0.45,
    "umbrella": 0.90,
    "knife": 0.25,
    "scissors": 0.15,
    "toilet": 0.70,
    "sink": 0.85,
    "bench": 0.50,
    "potted plant": 0.60
}

DEFAULT_OBJECT_HEIGHT = 1.0

HINDI_NAMES = {
    "person": "insaan",
    "chair": "kursi",
    "bottle": "bottle",
    "cup": "cup",
    "laptop": "laptop",
    "cell phone": "mobile phone",
    "bed": "bed",
    "couch": "sofa",
    "dining table": "mez",
    "tv": "TV",
    "car": "gaadi",
    "bicycle": "cycle",
    "motorcycle": "motorcycle",
    "bus": "bus",
    "truck": "truck",
    "dog": "kutta",
    "cat": "billi",
    "book": "kitaab",
    "clock": "ghadi",
    "backpack": "bag",
    "umbrella": "chhata",
    "knife": "chaku",
    "scissors": "kainchi",
    "toilet": "toilet",
    "sink": "sink",
    "bench": "bench",
    "potted plant": "paudha"
}

DANGER = {
    "knife",
    "scissors",
    "car",
    "truck",
    "bus",
    "motorcycle",
    "bicycle"
}


# =====================================================
# LOAD YOLO MODEL
# =====================================================

def load_model():
    global model

    if model is not None:
        return

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    print("Loading VisionGuideAI YOLO model...")

    model = YOLO(str(MODEL_PATH))

    print("VisionGuideAI model loaded successfully!")


@app.on_event("startup")
def startup_event():
    try:
        load_model()
    except Exception as error:
        print("MODEL LOADING ERROR:", error)


# =====================================================
# DISTANCE ESTIMATION
# =====================================================

def estimate_distance(name, box_height, frame_width):

    if box_height <= 0:
        return None

    real_height = OBJECT_HEIGHTS.get(
        name,
        DEFAULT_OBJECT_HEIGHT
    )

    focal_length = frame_width / (
        2 * math.tan(math.radians(CAMERA_FOV / 2))
    )

    distance = (
        real_height * focal_length
    ) / box_height

    distance = max(0.1, min(distance, 30.0))

    return round(distance, 1)


def distance_category(distance):

    if distance < 1.0:
        return "very close"
    elif distance < 2.5:
        return "close"
    elif distance < 5.0:
        return "medium"

    return "far"


# =====================================================
# DIRECTION
# =====================================================

def get_direction(cx, frame_width):

    if cx < frame_width / 3:
        return "left"

    if cx > 2 * frame_width / 3:
        return "right"

    return "front"


# =====================================================
# VOICE MESSAGE
# =====================================================

def build_message(detection, language):

    name = detection["name"]
    direction = detection["direction"]
    distance = detection["distance"]

    danger = name in DANGER

    if language == "english":

        side_text = {
            "left": "on your left",
            "right": "on your right",
            "front": "in front of you"
        }

        message = (
            f"A {name} is {side_text[direction]}."
        )

        if distance is not None:
            message += (
                f" Estimated distance is "
                f"{distance:.1f} meters."
            )

        if danger:
            message = "Warning! " + message

        return message

    hindi_name = HINDI_NAMES.get(name, name)

    side_text = {
        "left": "Aapke baayein taraf",
        "right": "Aapke daayein taraf",
        "front": "Aapke saamne"
    }

    message = (
        f"{side_text[direction]} ek "
        f"{hindi_name} maujood hai."
    )

    if distance is not None:
        message += (
            f" Iski anumaanit doori "
            f"{distance:.1f} meter hai."
        )

    if danger:
        message = "Savdhaan! " + message

    return message


# =====================================================
# ALERT CONFIRMATION
# =====================================================

def update_alert(session_id, detections, language, muted):

    now = time.time()

    counts = session_counts[session_id]
    last_spoken = session_last_spoken[session_id]

    detected_names = {
        item["name"] for item in detections
    }

    for name in list(counts.keys()):
        if name not in detected_names:
            counts[name] = 0

    for name in detected_names:
        counts[name] = counts.get(name, 0) + 1

    if muted:
        return None

    if now - session_last_any_spoken[session_id] < VOICE_COOLDOWN:
        return None

    candidates = sorted(
        detections,
        key=lambda item: (
            item["danger"],
            item["area"]
        ),
        reverse=True
    )

    for item in candidates:

        name = item["name"]

        if counts.get(name, 0) < CONFIRM_FRAMES:
            continue

        previous = last_spoken.get(name, 0)

        if now - previous < REPEAT_AFTER:
            continue

        last_spoken[name] = now
        session_last_any_spoken[session_id] = now

        return build_message(item, language)

    return None


# =====================================================
# WEBSITE HOME PAGE
# =====================================================

@app.get("/")
def home():

    if not INDEX_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="Website index.html file not found."
        )

    return FileResponse(
        path=str(INDEX_FILE),
        media_type="text/html"
    )


# =====================================================
# HEALTH CHECK
# =====================================================

@app.get("/api/health")
def health():

    return {
        "project": "VisionGuideAI",
        "status": "online",
        "model_loaded": model is not None,
        "model_file_exists": MODEL_PATH.exists(),
        "website_file_exists": INDEX_FILE.exists(),
        "device": "CPU"
    }


# =====================================================
# OBJECT DETECTION API
# =====================================================

@app.post("/api/detect")
async def detect(
    image: UploadFile = File(...),
    session_id: str = Form("default"),
    language: str = Form("hindi"),
    muted: bool = Form(False)
):

    if language not in ("hindi", "english"):
        raise HTTPException(
            status_code=400,
            detail="Language must be hindi or english."
        )

    if image.content_type and not image.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image."
        )

    try:
        image_bytes = await image.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty."
            )

        if len(image_bytes) > 8 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Image size must be below 8 MB."
            )

        image_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        frame = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if frame is None:
            raise HTTPException(
                status_code=400,
                detail="Unable to decode image."
            )

        height, width = frame.shape[:2]

        if model is None:
            load_model()

        with model_lock:
            results = model.predict(
                source=frame,
                conf=CONF_THRESHOLD,
                imgsz=640,
                device="cpu",
                verbose=False
            )

        detections = []

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())

                name = str(model.names[class_id]).lower()

                x1, y1, x2, y2 = (
                    box.xyxy[0].cpu().numpy().tolist()
                )

                box_width = x2 - x1
                box_height = y2 - y1

                cx = (x1 + x2) / 2

                area = box_width * box_height

                distance = estimate_distance(
                    name,
                    box_height,
                    width
                )

                detection = {
                    "name": name,
                    "hindi_name": HINDI_NAMES.get(name, name),
                    "confidence": round(confidence, 3),
                    "box": {
                        "x1": round(float(x1), 1),
                        "y1": round(float(y1), 1),
                        "x2": round(float(x2), 1),
                        "y2": round(float(y2), 1)
                    },
                    "direction": get_direction(cx, width),
                    "distance": distance,
                    "distance_category": (
                        distance_category(distance)
                        if distance is not None
                        else None
                    ),
                    "danger": name in DANGER,
                    "area": round(float(area), 1)
                }

                detections.append(detection)

        alert = update_alert(
            session_id,
            detections,
            language,
            muted
        )

        public_detections = []

        for item in detections:
            public_item = dict(item)
            public_item.pop("area", None)
            public_detections.append(public_item)

        return {
            "success": True,
            "image_width": width,
            "image_height": height,
            "detection_count": len(public_detections),
            "detections": public_detections,
            "alert": alert,
            "language": language,
            "voice_enabled": not muted
        }

    except HTTPException:
        raise

    except Exception as error:
        print("DETECTION ERROR:", error)

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# =====================================================
# RESET SESSION
# =====================================================

@app.post("/api/reset")
def reset_session(
    session_id: str = Form("default")
):

    session_counts.pop(session_id, None)
    session_last_spoken.pop(session_id, None)
    session_last_any_spoken.pop(session_id, None)

    return {
        "success": True,
        "message": "Session reset successfully"
    }


# =====================================================
# RUN SERVER DIRECTLY
# =====================================================

if __name__ == "__main__":

    import os
    import uvicorn

    uvicorn.run(
        "web.backend:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 8000)),
        reload=False
    )
