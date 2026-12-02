import cv2
import time
import queue
import threading
import platform
import subprocess
from ultralytics import YOLO

# ================== SETTINGS ==================
CAMERA_INDEX = 0
MODEL_PATH = "yolov8n.pt"
CONF_THRESHOLD = 0.5      # ignore weak detections
CONFIRM_FRAMES = 4        # object must appear this many frames
REPEAT_AFTER = 12         # seconds before repeating same object
VOICE_COOLDOWN = 2.5      # minimum gap between any two announcements
LANGUAGE = "hindi"        # "hindi" or "english" (press L to switch)

HINDI_NAMES = {
    "person": "insaan", "chair": "kursi", "bottle": "bottle",
    "cup": "cup", "laptop": "laptop", "cell phone": "phone",
    "bed": "bed", "couch": "sofa", "dining table": "mez",
    "tv": "TV", "car": "gaadi", "bicycle": "cycle",
    "motorcycle": "motorcycle", "bus": "bus", "truck": "truck",
    "dog": "kutta", "cat": "billi", "book": "kitaab",
    "clock": "ghadi", "backpack": "bag", "umbrella": "chhata",
    "knife": "chaku", "scissors": "kainchi", "toilet": "toilet",
    "sink": "sink", "bench": "bench", "potted plant": "paudha",
}

DANGER = {"knife", "scissors", "car", "truck", "bus",
          "motorcycle", "bicycle"}


# ================== VOICE ENGINE ==================
class Speaker:
    def __init__(self):
        self.q = queue.Queue(maxsize=1)
        self.busy = False
        self.muted = False
        threading.Thread(target=self._worker, daemon=True).start()

    def say(self, msg, force=False):
        """Returns True only if the message was really accepted."""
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

    def _speak(self, msg):
        print("SPEAKING:", msg)
        # Method 1: pyttsx3 (fresh engine each time = most reliable)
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
            ps = ("Add-Type -AssemblyName System.Speech; "
                  "(New-Object System.Speech.Synthesis."
                  f"SpeechSynthesizer).Speak('{msg}')")
            subprocess.run(["powershell", "-Command", ps])
        elif system == "Darwin":
            subprocess.run(["say", msg])
        else:
            subprocess.run(["espeak", msg])


# ================== HELPERS ==================
def build_message(name, cx, area_ratio, frame_w):
    if cx < frame_w / 3:
        side = "left"
    elif cx > 2 * frame_w / 3:
        side = "right"
    else:
        side = "front"

    if area_ratio > 0.35:
        dist = "very close"
    elif area_ratio > 0.12:
        dist = "close"
    else:
        dist = ""

    danger = name in DANGER

    if LANGUAGE == "hindi":
        n = HINDI_NAMES.get(name, name)
        side_txt = {"left": "Baayein taraf", "right": "Daayein taraf",
                    "front": "Saamne"}[side]
        dist_txt = {"very close": "bahut paas", "close": "paas",
                    "": ""}[dist]
        msg = f"{side_txt} {n} hai"
        if dist_txt:
            msg += f", {dist_txt}"
        if danger:
            msg = "Savdhan! " + msg
    else:
        side_txt = {"left": "on your left", "right": "on your right",
                    "front": "in front"}[side]
        msg = f"{name} {side_txt}"
        if dist:
            msg += f", {dist}"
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

    print("Keys: Q = quit | M = mute | L = language")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        h, w = frame.shape[:2]
        now = time.time()
        results = model(frame, conf=CONF_THRESHOLD, verbose=False)

        detected_now = set()
        candidates = []   # (area, name, cx, ratio)

        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                name = model.names[cls_id].lower()
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                if name not in detected_now:
                    frame_counts[name] = frame_counts.get(name, 0) + 1
                detected_now.add(name)

                color = (0, 0, 255) if name in DANGER else (0, 200, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                label = f"{name} {conf:.0%}"
                cv2.putText(frame, label, (x1, max(25, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                area = (x2 - x1) * (y2 - y1)
                if frame_counts[name] >= CONFIRM_FRAMES:
                    last = last_spoken.get(name, 0)
                    if now - last >= REPEAT_AFTER:
                        candidates.append(
                            (area, name, (x1 + x2) / 2, area / (w * h)))

        # Speak only the biggest (closest) object
        if candidates and now - last_any_spoken >= VOICE_COOLDOWN:
            candidates.sort(reverse=True)
            _, name, cx, ratio = candidates[0]
            msg = build_message(name, cx, ratio, w)
            if speaker.say(msg):          # mark only if really spoken
                last_spoken[name] = now
                last_any_spoken = now

        # Reset objects that left the screen
        for name in list(frame_counts.keys()):
            if name not in detected_now:
                frame_counts[name] = 0
                last_spoken.pop(name, None)

        # FPS + status on screen
        fps = 1 / max(now - prev_time, 1e-6)
        prev_time = now
        status = f"FPS {fps:.0f} | {LANGUAGE} | {'MUTED' if speaker.muted else 'VOICE ON'}"
        cv2.putText(frame, status, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        cv2.imshow("Blind Assistant", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("m"):
            speaker.muted = not speaker.muted
        elif key == ord("l"):
            LANGUAGE = "english" if LANGUAGE == "hindi" else "hindi"

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()