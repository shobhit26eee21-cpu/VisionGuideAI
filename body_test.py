
import cv2
import mediapipe as mp
import time

print("Starting VisionGuideAI Body Detection V1...")

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

pose_detector = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# Start camera
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("ERROR: Camera could not be opened!")
    pose_detector.close()
    raise SystemExit

print("Camera started successfully!")
print("Body Detection Active!")
print("33 Body Landmarks Enabled!")
print("Press Q or ESC to quit.")

previous_time = time.time()

while True:
    success, frame = cap.read()

    if not success:
        print("Camera frame not received!")
        break

    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose_detector.process(rgb_frame)

    body_count = 0

    if results.pose_landmarks:
        body_count = 1

        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

    current_time = time.time()
    fps = 1 / max(current_time - previous_time, 0.001)
    previous_time = current_time

    cv2.putText(
        frame,
        f"Bodies Detected: {body_count}",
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

    cv2.imshow("VisionGuideAI - Body Detection V1", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q') or key == 27:
        break

cap.release()
pose_detector.close()
cv2.destroyAllWindows()

print("Body Detection V1 Test Completed!")
