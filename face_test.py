
import cv2
import mediapipe as mp
import time

print("Starting VisionGuideAI Face Detection V1...")

# Initialize MediaPipe Face Detection
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

face_detector = mp_face_detection.FaceDetection(
    model_selection=1,
    min_detection_confidence=0.6
)

# Start camera
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("ERROR: Camera could not be opened!")
    face_detector.close()
    raise SystemExit

print("Camera started successfully!")
print("Face Detection Active!")
print("Press Q or ESC to quit.")

previous_time = time.time()

while True:
    success, frame = cap.read()

    if not success:
        print("Camera frame not received!")
        break

    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detector.process(rgb_frame)

    face_count = 0

    if results.detections:
        face_count = len(results.detections)

        for detection in results.detections:
            mp_drawing.draw_detection(frame, detection)

    current_time = time.time()
    fps = 1 / max(current_time - previous_time, 0.001)
    previous_time = current_time

    cv2.putText(
        frame,
        f"Faces Detected: {face_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.imshow("VisionGuideAI - Face Detection V1", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q') or key == 27:
        break

cap.release()
face_detector.close()
cv2.destroyAllWindows()

print("Face Detection V1 Test Completed!")
