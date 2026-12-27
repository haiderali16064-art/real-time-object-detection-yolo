"""
Real-time object detection with Python, OpenCV and YOLO11.

What it does:
- Opens your webcam
- Recognises 80 kinds of objects live (person, phone, bottle,
  chair, laptop, cat, dog, car, and more)
- Draws a labelled box around every object with its confidence
- Counts what it can see, and shows the FPS
- Press S to save a snapshot photo, Q to quit

Setup (run once in the VS Code terminal):
    pip install ultralytics opencv-python

Run:
    python object_detection.py

The YOLO model (yolo11n.pt) downloads automatically on first run.
"""

import time
from collections import Counter
from datetime import datetime

import cv2
from ultralytics import YOLO

# Only show detections the model is at least this sure about (0 to 1).
# Lower = sees more but makes more mistakes. Higher = stricter.
CONFIDENCE = 0.45

# A colour for the boxes (BGR format, which OpenCV uses)
BOX_COLOR = (0, 255, 180)
TEXT_COLOR = (20, 20, 30)


def draw_detection(frame, x1, y1, x2, y2, label, confidence):
    cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)

    text = f"{label} {confidence:.0%}"
    (text_width, text_height), _ = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
    )
    label_top = max(y1 - text_height - 10, 0)
    cv2.rectangle(
        frame,
        (x1, label_top),
        (x1 + text_width + 8, label_top + text_height + 10),
        BOX_COLOR,
        -1,
    )
    cv2.putText(
        frame,
        text,
        (x1 + 4, label_top + text_height + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        TEXT_COLOR,
        2,
    )


def main():
    print("Loading YOLO11 model (downloads automatically on first run)...")
    model = YOLO("yolo11n.pt")  # nano = smallest and fastest

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Could not open the webcam.")
        print("Check that no other app is using it, and that camera")
        print("permission is allowed for VS Code / Python.")
        return

    print("Object detection started.")
    print("Point the camera at things: a phone, bottle, chair, person...")
    print("Press S to save a snapshot, Q to quit.")

    previous_time = time.monotonic()

    while True:
        success, frame = camera.read()
        if not success:
            print("Could not read a frame from the webcam.")
            break

        # Mirror the video so it feels like looking in a mirror.
        frame = cv2.flip(frame, 1)

        result = model(frame, conf=CONFIDENCE, verbose=False)[0]

        labels = []
        for box in result.boxes:
            x1, y1, x2, y2 = [int(value) for value in box.xyxy[0].tolist()]
            label = result.names[int(box.cls[0])]
            confidence = float(box.conf[0])
            labels.append(label)
            draw_detection(frame, x1, y1, x2, y2, label, confidence)

        now = time.monotonic()
        fps = 1 / max(now - previous_time, 0.001)
        previous_time = now

        counts = Counter(labels)
        summary = ", ".join(
            f"{name} x{count}" for name, count in counts.most_common()
        ) or "nothing yet - show me an object"

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 92), (20, 20, 30), -1)
        cv2.putText(
            frame,
            f"Objects: {len(labels)}   FPS: {fps:.0f}",
            (16, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            3,
        )
        cv2.putText(
            frame,
            summary[:70],
            (16, 74),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            BOX_COLOR,
            2,
        )

        cv2.imshow("Real-Time Object Detection - Hanzala", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            filename = datetime.now().strftime("snapshot_%Y%m%d_%H%M%S.jpg")
            cv2.imwrite(filename, frame)
            print(f"Saved {filename}")

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
