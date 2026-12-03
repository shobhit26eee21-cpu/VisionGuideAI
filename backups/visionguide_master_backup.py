
import cv2
import time
import queue
import threading
import platform
import subprocess
import math
from ultralytics import YOLO

# ================== SETTINGS ==================
CAMERA_INDEX = 0
MODEL_PATH = "yolov8n.pt"
CONF_THRESHOLD = 0.5
CONFIRM_FRAMES = 4
REPEAT_AFTER = 12
VOICE_COOLDOWN = 2.5
LANGUAGE = "hindi"

# Approximate horizontal camera field of view
CAMERA_FOV = 60

# Approximate real-world object heights in meters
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
    "potted plant": 0.60,
}

# Fallback height for objects not listed above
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
    "potted plant": "paudha",
}

DANGER = {
    "knife", "scissors", "car", "truck",
    "bus", "motorcycle", "bicycle"
}


# ================== DISTANCE ESTIMATION ==================

def estimate_distance(name, box_height, frame_width):
    """
    Estimates distance using object height and camera FOV.

    This is an approximate monocular-camera estimate.
    Actual distance depends on object size, camera calibration,
    object orientation and visibility.
    """

    if box_height <= 0:
        return None

    real_height = OBJECT_HEIGHTS.get(
        name, DEFAULT_OBJECT_HEIGHT
    )

    # Calculate approximate camera focal length in pixels
    focal_length = frame_width / (
        2 * math.tan(math.radians(CAMERA_FOV / 2))
    )

    # Distance = real object height * focal length / pixel height
    distance = (real_height * focal_length) / box_height

    # Avoid displaying unrealistic values
    distance = max(0.1, min(distance, 30.0))

    return distance


def distance_category(distance):
    if distance < 1.0:
        return "very close"
    elif distance < 2.5:
        return "close"
    elif distance < 5.0:
        return "medium"
    else:
        return "far"


# ================== VOICE ENGINE ==================

class Speaker:
    def __init__(self):
        self.q = queue.Queue(maxsize=1)
        self.busy = False
        self.muted = False
        threading.Thread(
            target=self._worker,
            daemon=True
        ).start()

    def say(self, msg, force=False):
        if self.muted and not force:
            return False

        if self.busy:
            return False

        try:
            self.q.put_nowait(msg)
            return True
        except queue.Full:
            return False

    def _worker(self):
        if platform.system() == "Windows":
            try:
                import pythoncom
                pythoncom.CoInitialize()
            except Exception:
                pass

        while True:
            msg = self.q.get()
            self.busy = True

            try:
                self._speak(msg)
            except Exception as e:
                print("TTS error:", e)

            self.busy = False
            self.q.task_done()

    def _speak(self, msg):
        print("SPEAKING:", msg)

        # Method 1: pyttsx3
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", 165)
            engine.setProperty("volume", 1.0)
            engine.say(msg)
            engine.runAndWait()
            engine.stop()
            return

        except Exception as e:
            print("pyttsx3 failed, using fallback:", e)

        # Method 2: OS fallback
        system = platform.system()

        if system == "Windows":
            safe_msg = msg.replace("'", "''")
            ps = (
                "Add-Type -AssemblyName System.Speech; "
                "(New-Object System.Speech.Synthesis."
                f"SpeechSynthesizer).Speak('{safe_msg}')"
            )
            subprocess.run(["powershell", "-Command", ps])

        elif system == "Darwin":
            subprocess.run(["say", msg])

        else:
            subprocess.run(["espeak", msg])


# ================== MESSAGE BUILDER ==================

def build_message(name, cx, area_ratio, frame_w, distance):

    if cx < frame_w / 3:
        side = "left"

    elif cx > 2 * frame_w / 3:
        side = "right"

    else:
        side = "front"

    danger = name in DANGER

    if distance is not None:
        dist = distance_category(distance)
    else:
        dist = ""

    if LANGUAGE == "hindi":

        n = HINDI_NAMES.get(name, name)

        side_txt = {
            "left": "Aapke baayein taraf",
            "right": "Aapke daayein taraf",
            "front": "Aapke saamne"
        }[side]

        msg = f"{side_txt} ek {n} maujood hai."

        if distance is not None:
            msg += f" Iski anumaanit doori {distance:.1f} meter hai."

        if danger:
            msg = "Savdhaan! " + msg

    else:

        side_txt = {
            "left": "on your left",
            "right": "on your right",
            "front": "in front of you"
        }[side]

        msg = f"A {name} is {side_txt}."

        if distance is not None:
            msg += f" Estimated distance is {distance:.1f} meters."

        if danger:
            msg = "Warning! " + msg

    return msg


# ================== MAIN ==================

def main():
    global LANGUAGE

    print("Loading model...")
    model = YOLO(MODEL_PATH)

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("Camera not found. Change CAMERA_INDEX.")
        return

    speaker = Speaker()
    speaker.say("Voice assistant ready", force=True)

    frame_counts = {}
    last_spoken = {}
    last_any_spoken = 0
    prev_time = time.time()

    print("VisionGuideAI Started!")
    print("Distance estimation enabled!")
    print("Keys: Q = quit | M = mute | L = language")

    try:
        while True:

            ok, frame = cap.read()

            if not ok:
                break

            h, w = frame.shape[:2]
            now = time.time()

            results = model(
                frame,
                conf=CONF_THRESHOLD,
                verbose=False
            )

            detected_now = set()
            candidates = []

            for result in results:

                if result.boxes is None:
                    continue

                for box in result.boxes:

                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])

                    name = model.names[cls_id].lower()

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0].tolist()
                    )

                    if name not in detected_now:
                        frame_counts[name] = (
                            frame_counts.get(name, 0) + 1
                        )

                    detected_now.add(name)

                    box_height = y2 - y1
                    box_width = x2 - x1
                    area = box_width * box_height
                    area_ratio = area / (w * h)

                    cx = (x1 + x2) / 2

                    # NEW: Estimate object distance
                    distance = estimate_distance(
                        name,
                        box_height,
                        w
                    )

                    # Existing detection colors
                    color = (
                        (0, 0, 255)
                        if name in DANGER
                        else (0, 200, 0)
                    )

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        color,
                        3
                    )

                    # NEW: Show distance on screen
                    if distance is not None:

                        label = (
                            f"{name} {conf:.0%} "
                            f"| EST. {distance:.1f} m"
                        )

                    else:
                        label = f"{name} {conf:.0%}"

                    cv2.putText(
                        frame,
                        label,
                        (x1, max(25, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2
                    )

                    # Existing confirmation logic
                    if frame_counts[name] >= CONFIRM_FRAMES:

                        last = last_spoken.get(name, 0)

                        if now - last >= REPEAT_AFTER:

                            candidates.append(
                                (
                                    area,
                                    name,
                                    cx,
                                    area_ratio,
                                    distance
                                )
                            )

            # Speak the biggest (closest-looking) object
            if (
                candidates
                and now - last_any_spoken >= VOICE_COOLDOWN
            ):

                candidates.sort(
                    key=lambda item: item[0],
                    reverse=True
                )

                _, name, cx, ratio, distance = candidates[0]

                msg = build_message(
                    name,
                    cx,
                    ratio,
                    w,
                    distance
                )

                if speaker.say(msg):

                    last_spoken[name] = now
                    last_any_spoken = now

            # Reset objects that left the screen
            for name in list(frame_counts.keys()):

                if name not in detected_now:

                    frame_counts[name] = 0
                    last_spoken.pop(name, None)

            # FPS + status
            fps = 1 / max(now - prev_time, 1e-6)
            prev_time = now

            status = (
                f"FPS {fps:.0f} | {LANGUAGE} | "
                f"{'MUTED' if speaker.muted else 'VOICE ON'}"
            )

            cv2.putText(
                frame,
                status,
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

            cv2.imshow("VisionGuideAI - Distance Detection", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord("m"):
                speaker.muted = not speaker.muted
                print(
                    "Voice:",
                    "MUTED" if speaker.muted else "ON"
                )

            elif key == ord("l"):
                LANGUAGE = (
                    "english"
                    if LANGUAGE == "hindi"
                    else "hindi"
                )

                print("Language changed to:", LANGUAGE)

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("VisionGuideAI stopped. Camera closed.")


if __name__ == "__main__":
    main()
