
import cv2
from ultralytics import YOLO
import time

print("VisionGuideAI YOLO Detection Starting...")

# Load YOLO model
model = YOLO("yolov8n.pt")

# Start webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("ERROR: Camera could not open!")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("YOLO Object Detection Active!")
print("Press Q to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Camera frame not received!")
        break

    frame = cv2.flip(frame, 1)

    # Object detection
    results = model(frame, conf=0.40, verbose=False)

    # Draw detection boxes
    annotated_frame = results[0].plot()

    cv2.imshow("VisionGuideAI - YOLO Object Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("YOLO Detection Closed!")
