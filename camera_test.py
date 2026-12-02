
import cv2
import time

print("VisionGuideAI Camera Test Starting...")

# Camera open karo
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("ERROR: Camera open nahi hua!")
    print("Camera index 1 try karne ke liye code update karna hoga.")
    exit()

# Camera resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Camera successfully opened!")
print("Press Q to quit.")

previous_time = time.time()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Camera frame nahi mil raha!")
        break

    # Mirror effect
    frame = cv2.flip(frame, 1)

    # FPS calculate
    current_time = time.time()
    fps = 1 / max(current_time - previous_time, 0.001)
    previous_time = current_time

    # FPS display
    cv2.putText(
        frame,
        f"VisionGuideAI | FPS: {int(fps)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("VisionGuideAI - Camera Test", frame)

    # Q press = Exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("Camera closed successfully!")
