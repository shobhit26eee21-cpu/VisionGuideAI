import time
import cv2
import torch
from collections import Counter, deque
from ultralytics import YOLOWorld

print("=" * 50)
print("VISIONGUIDEAI - STABLE OBJECT DETECTION")
print("=" * 50)

torch.set_num_threads(4)

print("\nLoading YOLO-World model...")
model = YOLOWorld("yolov8s-worldv2.pt")

custom_objects = [
    "person", "mobile phone", "laptop", "computer", "keyboard", "mouse",
    "television", "monitor", "bottle", "water bottle", "cup", "mug", "glass",
    "book", "notebook", "pen", "pencil", "eraser", "sharpener", "ruler",
    "scissors", "stapler", "tape", "glue", "marker", "highlighter",
    "calculator", "file", "folder", "paper", "document", "newspaper",
    "magazine", "card", "credit card", "id card", "envelope", "stamp",
    "backpack", "handbag", "wallet", "purse",
    "money", "banknote", "currency", "coins",
    "indian rupee note", "paper money", "currency note",
    "coin", "rupee coin", "metal coin",
    "keys", "keychain", "lock", "clock", "watch",
    "wristwatch", "smartwatch", "eyeglasses", "sunglasses", "spectacles",
    "remote", "remote control", "charger", "power bank", "headphones",
    "earphones", "usb drive", "memory card", "camera", "microphone",
    "speaker", "printer", "router", "cable", "wire", "battery", "bulb",
    "lamp", "light", "fan", "chair", "table", "sofa", "bed", "door",
    "window", "curtain", "mirror", "towel", "pillow", "blanket", "bucket",
    "plant", "flower", "tree", "fruit", "apple", "banana", "food", "plate",
    "bowl", "spoon", "fork", "knife", "shoes", "sandals", "slippers",
    "clothes", "cap", "hat", "bag", "box", "toy", "ball", "bicycle",
    "car", "motorcycle", "bus", "truck", "dog", "cat", "bird"
]

model.set_classes(custom_objects)

print("Model loaded successfully!")

# ---------------- CAMERA AUTO DETECTION ----------------
print("\nStarting camera...")

cap = None
camera_found = False

for camera_index in [0, 1]:
    for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF]:
        print(f"Trying camera {camera_index} with backend {backend}...")
        cap = cv2.VideoCapture(camera_index, backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        if cap.isOpened():
            success, frame = cap.read()
            if success:
                camera_found = True
                print(f"Camera opened successfully at index {camera_index}!")
                break
        cap.release()
    if camera_found:
        break

if not camera_found:
    print("ERROR: Camera could not be opened!")
    raise SystemExit

print("Camera started successfully!")
print("Press Q or ESC to close.")

# ---------------- STABLE LABEL SETTINGS ----------------
HISTORY_SIZE = 5
MIN_VOTES = 3

label_history = deque(maxlen=HISTORY_SIZE)
stable_label = "SCANNING..."

previous_time = time.time()
frame_count = 0
last_results = None

while True:
    success, frame = cap.read()
    if not success:
        print("Camera frame not received!")
        break

    frame = cv2.flip(frame, 1)
    frame_count += 1

    if frame_count % 3 == 0 or last_results is None:
        last_results = model.predict(
            source=frame,
            imgsz=640,
            conf=0.30,
            iou=0.45,
            device="cpu",
            verbose=False
        )

        current_labels = []
        if last_results and len(last_results[0].boxes) > 0:
            classes = last_results[0].boxes.cls.tolist()
            names = last_results[0].names
            for class_id in classes:
                original_name = names[int(class_id)]
                current_labels.append(original_name.upper())

        if current_labels:
            label_history.extend(current_labels)
        else:
            label_history.append("NO OBJECT")

        if label_history:
            most_common_label, votes = Counter(label_history).most_common(1)[0]
            if votes >= MIN_VOTES:
                stable_label = most_common_label

    annotated_frame = frame.copy()

    if last_results and len(last_results[0].boxes) > 0:
        boxes = last_results[0].boxes.xyxy.tolist()
        classes = last_results[0].boxes.cls.tolist()
        confidences = last_results[0].boxes.conf.tolist()
        names = last_results[0].names

        for box, class_id, confidence in zip(boxes, classes, confidences):
            original_name = names[int(class_id)]
            stable_name = original_name.upper()
            x1, y1, x2, y2 = map(int, box)

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{stable_name} {confidence:.0%}"
            cv2.putText(annotated_frame, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.putText(annotated_frame, f"OBJECT: {stable_label}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)

    current_time = time.time()
    fps = 1 / max(current_time - previous_time, 0.001)
    previous_time = current_time

    cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("VisionGuideAI - Stable Object Detection", annotated_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q") or key == 27:
        break

cap.release()
cv2.destroyAllWindows()
print("\nStable object detection test completed!")