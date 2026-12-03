
import cv2
import time
import torch
import threading
import queue
from ultralytics import YOLOWorld

print("=" * 60)
print("VISIONGUIDEAI - AI ALERT SYSTEM V5")
print("NORMAL CAMERA + OBJECT DETECTION + VOICE ALERT")
print("=" * 60)

torch.set_num_threads(4)

# ==========================================
# 1. VOICE ALERT SYSTEM
# ==========================================

voice_queue = queue.Queue()
voice_ready = threading.Event()

voice_status = {
    "working": False,
    "error": None
}


def voice_worker():
    try:
        import pyttsx3

        try:
            engine = pyttsx3.init("sapi5")
        except Exception:
            engine = pyttsx3.init()

        engine.setProperty("rate", 165)
        engine.setProperty("volume", 1.0)

        voice_status["working"] = True
        voice_ready.set()

        print("VOICE SYSTEM: READY")

        while True:

            message = voice_queue.get()

            if message is None:
                break

            try:
                print("VOICE:", message)
                engine.say(message)
                engine.runAndWait()

            except Exception as error:
                print("Voice announcement error:", error)

        engine.stop()

    except Exception as error:
        voice_status["error"] = str(error)
        voice_ready.set()
        print("VOICE SYSTEM ERROR:", error)


voice_thread = threading.Thread(
    target=voice_worker,
    daemon=True
)

voice_thread.start()

print("Initializing voice system...")

if voice_ready.wait(timeout=10):

    if voice_status["working"]:
        voice_queue.put(
            "Vision Guide AI voice alert system ready"
        )
    else:
        print("Voice could not start:", voice_status["error"])

else:
    print("Voice initialization timed out.")


def announce(message):

    if voice_status["working"]:

        try:
            voice_queue.put_nowait(message)

        except queue.Full:
            print("Voice queue full. Alert skipped.")


# ==========================================
# 2. OBJECT DETECTION CLASSES
# ==========================================

object_classes = [

    # PEOPLE
    "person",
    "pedestrian",
    "child",
    "crowd",
    "worker",

    # VEHICLES
    "car",
    "motorcycle",
    "bicycle",
    "bus",
    "truck",
    "scooter",
    "auto rickshaw",
    "van",
    "tractor",
    "trailer",
    "ambulance",
    "fire truck",
    "police car",
    "train",
    "airplane",
    "shopping cart",
    "wheelchair",

    # TRAFFIC
    "traffic light",
    "stop sign",
    "traffic cone",
    "road barrier",
    "bus stop",
    "bench",
    "fire hydrant",
    "road sign",
    "warning sign",
    "barricade",

    # INDOOR OBJECTS
    "chair",
    "table",
    "mobile phone",
    "laptop",
    "computer monitor",
    "keyboard",
    "mouse",
    "bottle",
    "cup",
    "backpack",
    "handbag",
    "suitcase",
    "umbrella",
    "book",
    "sofa",
    "bed",
    "bucket",
    "dustbin",
    "helmet",
    "shoe",
    "ball",
    "ladder",

    # ANIMALS
    "dog",
    "cat",
    "cow",
    "buffalo",
    "goat",
    "horse",
    "bird",
    "sheep",
    "donkey",
    "elephant",
    "camel",
    "deer",
    "monkey",

    # WALKING HAZARDS
    "wall",
    "stairs",
    "pothole",
    "puddle",
    "curb",
    "ramp",
    "pole",
    "pillar",
    "fence",
    "gate",
    "door",
    "window",
    "fallen object",
    "obstacle",
    "debris",
    "trash",
    "garbage",
    "box on floor",
    "bag on floor",
    "stone on road",
    "branch on road",
    "wet floor",
    "construction area",
    "caution sign",

    # ROAD DEBRIS
    "fallen tire",
    "fallen tree branch",
    "fallen wooden plank",
    "broken glass",
    "broken bottle",
    "brick on road",
    "rock on road",
    "fallen cargo",
    "metal pipe",
    "metal sheet",
    "wooden log",
    "road debris",
    "spilled material",

    # OTHER OBJECTS
    "fire",
    "smoke",
    "flower pot",
    "plant pot",
    "tree",
    "pole",
    "rope",
    "cable",
    "electric wire",
    "toolbox",
    "hammer",
    "wrench",
    "shovel",
    "spade",
    "package",
    "parcel",
    "fire extinguisher"
]

object_classes = list(dict.fromkeys(object_classes))


# ==========================================
# 3. HINDI VOICE TRANSLATIONS
# ==========================================

hindi_names = {

    "person": "Insaan saamne hai",
    "pedestrian": "Raahgir saamne hai",
    "child": "Bachcha saamne hai",

    "car": "Gaadi saamne hai",
    "motorcycle": "Motorcycle saamne hai",
    "bicycle": "Cycle saamne hai",
    "bus": "Bus saamne hai",
    "truck": "Truck saamne hai",
    "scooter": "Scooter saamne hai",
    "auto rickshaw": "Auto saamne hai",
    "van": "Van saamne hai",
    "tractor": "Tractor saamne hai",
    "ambulance": "Ambulance saamne hai",
    "train": "Train saamne hai",

    "dog": "Kutta saamne hai",
    "cat": "Billi saamne hai",
    "cow": "Gaay saamne hai",
    "buffalo": "Bhaisa saamne hai",
    "goat": "Bakri saamne hai",
    "horse": "Ghoda saamne hai",
    "bird": "Chidiya saamne hai",
    "sheep": "Bhed saamne hai",

    "chair": "Kursi saamne hai",
    "table": "Mez saamne hai",
    "bottle": "Bottle saamne hai",
    "cup": "Cup saamne hai",
    "laptop": "Laptop saamne hai",
    "mobile phone": "Mobile phone saamne hai",
    "computer monitor": "Computer screen saamne hai",
    "keyboard": "Keyboard saamne hai",
    "mouse": "Computer mouse saamne hai",
    "backpack": "Bag saamne hai",
    "handbag": "Handbag saamne hai",
    "suitcase": "Suitcase saamne hai",
    "umbrella": "Chhata saamne hai",
    "book": "Kitaab saamne hai",
    "sofa": "Sofa saamne hai",
    "bed": "Bistar saamne hai",
    "bucket": "Balti saamne hai",
    "dustbin": "Kooda daan saamne hai",
    "helmet": "Helmet saamne hai",
    "shoe": "Joota saamne hai",
    "ball": "Gend saamne hai",
    "ladder": "Seedhi saamne hai",

    "traffic light": "Traffic signal saamne hai",
    "stop sign": "Stop ka sign saamne hai",
    "traffic cone": "Traffic cone saamne hai",
    "road barrier": "Road barrier saamne hai",
    "warning sign": "Warning sign saamne hai",

    "wall": "Deewar saamne hai",
    "stairs": "Seedhiyaan saamne hain",
    "pothole": "Sadak par gaddha hai",
    "puddle": "Sadak par paani jama hai",
    "curb": "Sadak ka kinaara saamne hai",
    "ramp": "Ramp saamne hai",
    "pole": "Khamba saamne hai",
    "pillar": "Khamba saamne hai",
    "fence": "Baad saamne hai",
    "gate": "Gate saamne hai",
    "door": "Darwaza saamne hai",
    "window": "Khidki saamne hai",

    "fallen object": "Koi cheez saamne giri hai",
    "obstacle": "Raste mein rukawat hai",
    "debris": "Raste par malba pada hai",
    "trash": "Raste par kachra pada hai",
    "garbage": "Raste par kachra pada hai",
    "box on floor": "Zameen par dibba pada hai",
    "bag on floor": "Zameen par bag pada hai",
    "stone on road": "Sadak par patthar pada hai",
    "branch on road": "Sadak par ped ki daali padi hai",
    "wet floor": "Zameen geeli hai",
    "construction area": "Aage construction ka kaam chal raha hai",
    "caution sign": "Saavdhaani ka sign saamne hai",

    "fallen tire": "Sadak par tyre gira hai",
    "fallen tree branch": "Sadak par ped ki daali giri hai",
    "fallen wooden plank": "Sadak par lakdi ka takhta gira hai",
    "broken glass": "Sadak par toota kaanch hai",
    "broken bottle": "Sadak par tooti bottle hai",
    "brick on road": "Sadak par eent padi hai",
    "rock on road": "Sadak par patthar pada hai",
    "fallen cargo": "Sadak par samaan gira hai",
    "metal pipe": "Lohe ka pipe saamne hai",
    "metal sheet": "Lohe ki chaadar saamne hai",
    "wooden log": "Lakdi ka mota tukda saamne hai",
    "road debris": "Sadak par malba pada hai",
    "spilled material": "Sadak par samaan bikhra hai",

    "fire": "Aag dikh rahi hai",
    "smoke": "Dhuaan dikh raha hai",
    "flower pot": "Phoolon ka gamla saamne hai",
    "plant pot": "Paudhe ka gamla saamne hai",
    "tree": "Ped saamne hai",
    "rope": "Rassi saamne hai",
    "cable": "Cable saamne hai",
    "electric wire": "Bijli ka taar saamne hai",
    "toolbox": "Tools ka dibba saamne hai",
    "hammer": "Hathoda saamne hai",
    "wrench": "Pana saamne hai",
    "shovel": "Belcha saamne hai",
    "spade": "Fawda saamne hai",
    "package": "Parcel saamne hai",
    "parcel": "Parcel saamne hai",
    "fire extinguisher": "Aag bujhane wala yantra saamne hai"
}


# ==========================================
# 4. ALERT SETTINGS
# ==========================================

ALERT_COOLDOWN = 5

CONFIDENCE_LIMIT = 0.35

last_alert_time = {}


# ==========================================
# 5. LOAD AI MODEL
# ==========================================

print("\nLoading YOLO World AI model...")

model = YOLOWorld("yolov8s-worldv2.pt")

model.set_classes(object_classes)

print("AI MODEL READY!")
print("Total searchable classes:", len(object_classes))


# ==========================================
# 6. START CAMERA - NORMAL VISION
# ==========================================

print("\nStarting camera...")

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera could not open!")
    raise SystemExit

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("NORMAL CAMERA MODE ACTIVE!")
print("Mirror mode: OFF")
print("Press Q to quit.")


# ==========================================
# 7. LIVE DETECTION
# ==========================================

try:

    while True:

        success, frame = cap.read()

        if not success:
            print("Camera frame unavailable.")
            break

        # IMPORTANT:
        # No cv2.flip() here.
        # This keeps the original normal camera view.

        results = model.predict(
            frame,
            conf=CONFIDENCE_LIMIT,
            verbose=False
        )

        detected_objects = set()

        for result in results:

            for box in result.boxes:

                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                object_name = model.names[class_id]

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                detected_objects.add(object_name)

                # ALERT COOLDOWN

                current_time = time.time()

                previous_time = last_alert_time.get(
                    object_name,
                    0
                )

                if current_time - previous_time >= ALERT_COOLDOWN:

                    hindi_message = hindi_names.get(
                        object_name,
                        object_name + " saamne hai"
                    )

                    english_message = object_name + " detected"

                    print("\nENGLISH:", english_message)
                    print("HINDI:", hindi_message)

                    announce(english_message)
                    announce(hindi_message)

                    last_alert_time[object_name] = current_time

                # DRAW BOX

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 0, 255),
                    2
                )

                label = f"{object_name}: {confidence:.2f}"

                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

        # ==================================
        # 8. SCREEN STATUS
        # ==================================

        cv2.rectangle(
            frame,
            (0, 0),
            (frame.shape[1], 75),
            (25, 25, 25),
            -1
        )

        cv2.putText(
            frame,
            "VISIONGUIDEAI - NORMAL CAMERA V5",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        status = (
            "VOICE: ACTIVE"
            if voice_status["working"]
            else "VOICE: UNAVAILABLE"
        )

        cv2.putText(
            frame,
            status,
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        if detected_objects:

            warning = "DETECTED: " + ", ".join(
                sorted(detected_objects)
            )

            cv2.putText(
                frame,
                warning[:100],
                (15, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2
            )

        cv2.imshow(
            "VisionGuideAI - Normal Vision V5",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()
    cv2.destroyAllWindows()

    voice_queue.put(None)

    print("\nVisionGuideAI stopped.")
