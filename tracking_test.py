
import cv2
import time
import torch
from ultralytics import YOLOWorld

print("=" * 55)
print("VISIONGUIDEAI - OBJECT TRACKING V1")
print("=" * 55)

torch.set_num_threads(4)

# Load YOLO World model
print("\nLoading YOLO World model...")
model = YOLOWorld("yolov8s-worldv2.pt")

custom_objects = [
    "person",
    "mobile phone",
    "laptop",
    "keyboard",
    "mouse",
    "television",
    "monitor",
    "bottle",
    "cup",
    "book",
    "notebook",
    "remote control",
    "backpack",
    "chair",
    "table",
    "sofa",
    "car",
    "bicycle",
    "dog",
    "cat",
    "bird"
]

model.set_classes(custom_objects)

print("Model loaded successfully!")

# Camera auto detection
print("\nStarting camera...")

cap = None
camera_found = False

for camera_index in [0, 1]:
    for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF]:

        print(f"Trying camera {camera_index}, backend {backend}")

        test_cap = cv2.VideoCapture(camera_index, backend)

        test_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        test_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        if test_cap.isOpened():
            success, frame = test_cap.read()

            if success:
                cap = test_cap
                camera_found = True
                print("Camera opened successfully!")
                break

        test_cap.release()

    if camera_found:
        break

if not camera_found:
    print("ERROR: Camera could not be opened!")
    raise SystemExit

print("Object Tracking Active!")
print("Press Q or ESC to quit.")

previous_time = time.time()

while True:

    success, frame = cap.read()

    if not success:
        print("Camera frame not received!")
        break

    frame = cv2.flip(frame, 1)

    # YOLO object tracking with ByteTrack
    results = model.track(
        source=frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.35,
        iou=0.45,
        imgsz=640,
        device="cpu",
        verbose=False
    )

    annotated_frame = frame.copy()

    tracked_count = 0

    if results and len(results[0].boxes) > 0:

        boxes = results[0].boxes

        if boxes.id is not None:

            tracking_ids = boxes.id.int().cpu().tolist()
            coordinates = boxes.xyxy.cpu().tolist()
            class_ids = boxes.cls.int().cpu().tolist()
            confidences = boxes.conf.cpu().tolist()

            tracked_count = len(tracking_ids)

            for track_id, box, class_id, confidence in zip(
                tracking_ids,
                coordinates,
                class_ids,
                confidences
            ):

                x1, y1, x2, y2 = map(int, box)

                object_name = results[0].names[class_id]

                label = (
                    f"ID:{track_id} "
                    f"{object_name} "
                    f"{confidence:.0%}"
                )

                cv2.rectangle(
                    annotated_frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    annotated_frame,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )

    current_time = time.time()

    fps = 1 / max(current_time - previous_time, 0.001)

    previous_time = current_time

    cv2.putText(
        annotated_frame,
        f"Tracked Objects: {tracked_count}",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.1f}",
        (15, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "VisionGuideAI - Object Tracking V1",
        annotated_frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q") or key == 27:
        break

cap.release()
cv2.destroyAllWindows()

print("\nObject Tracking V1 Test Completed!")
