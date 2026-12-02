
import cv2
import mediapipe as mp
import time
from collections import deque

print("=" * 55)
print("VISIONGUIDEAI - ADVANCED HAND DETECTION V2")
print("=" * 55)

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# FPS history
fps_history = deque(maxlen=20)

# Hand detector
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.65,
    min_tracking_confidence=0.65
)

# Camera setup
print("\nStarting camera...")

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("ERROR: Camera open nahi hua!")
    hands.close()
    raise SystemExit

print("Camera started successfully!")
print("Hand Detection Active!")
print("Press Q or ESC to quit.")

previous_time = time.time()

try:
    while True:

        ret, frame = cap.read()

        if not ret:
            print("Camera frame nahi mil raha!")
            break

        # Mirror camera
        frame = cv2.flip(frame, 1)

        height, width, _ = frame.shape

        # Convert to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process hands
        results = hands.process(rgb)

        hand_count = 0

        if results.multi_hand_landmarks:

            hand_count = len(results.multi_hand_landmarks)

            for index, hand_landmarks in enumerate(
                results.multi_hand_landmarks
            ):

                # Draw 21 landmarks and connections
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                # Get hand coordinates
                x_coordinates = [
                    int(point.x * width)
                    for point in hand_landmarks.landmark
                ]

                y_coordinates = [
                    int(point.y * height)
                    for point in hand_landmarks.landmark
                ]

                # Bounding box
                x1 = max(min(x_coordinates) - 15, 0)
                y1 = max(min(y_coordinates) - 15, 0)

                x2 = min(max(x_coordinates) + 15, width)
                y2 = min(max(y_coordinates) + 15, height)

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                # Hand identification
                hand_label = "Hand"

                if results.multi_handedness:
                    hand_info = results.multi_handedness[index]
                    hand_label = hand_info.classification[0].label
                    confidence = hand_info.classification[0].score

                    hand_label = f"{hand_label} Hand {confidence:.0%}"

                # Display hand label
                cv2.putText(
                    frame,
                    hand_label,
                    (x1, max(y1 - 10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2
                )

                # Landmark count
                cv2.putText(
                    frame,
                    "21 Landmarks",
                    (x1, min(y2 + 25, height - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 0),
                    2
                )

        # FPS calculation
        current_time = time.time()

        fps = 1 / max(current_time - previous_time, 0.001)

        previous_time = current_time

        fps_history.append(fps)

        average_fps = sum(fps_history) / len(fps_history)

        # Information panel
        cv2.putText(
            frame,
            f"HANDS DETECTED: {hand_count}/2",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"FPS: {average_fps:.1f}",
            (15, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "VISIONGUIDEAI | HAND TRACKING V2",
            (15, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        # Show camera
        cv2.imshow(
            "VisionGuideAI - Advanced Hand Detection V2",
            frame
        )

        # Keyboard controls
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:
            break

finally:
    cap.release()
    hands.close()
    cv2.destroyAllWindows()

print("\nHand Detection V2 Test Completed!")
