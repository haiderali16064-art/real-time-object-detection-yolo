# Real-Time Object Detection with YOLO11 📦

Real-time object detection with Python, OpenCV and YOLO11 — recognises 80 kinds of objects live from your webcam and draws a labelled box around each one.

<!-- Demo video coming soon -->

## Features

- Recognises **80 object classes** live (person, phone, bottle, chair, laptop, cat, dog, car, and more)
- Draws a **labelled bounding box** with confidence % around every object
- **Counts** what it can see and summarises the labels on screen
- Live **FPS counter**
- Press **S** to save a snapshot photo, **Q** to quit
- The YOLO11 nano model (`yolo11n.pt`) downloads automatically on first run

## Tech Used

- Python
- [Ultralytics YOLO11](https://docs.ultralytics.com/) — object detection model
- [OpenCV](https://opencv.org/) — webcam capture and drawing

## How to Run

```bash
pip install -r requirements.txt
python object_detection.py
```

## How It Works

1. OpenCV grabs frames from the webcam.
2. YOLO11 runs on each frame and returns bounding boxes, labels, and confidence scores.
3. Detections below the confidence threshold (0.45) are filtered out.
4. Boxes, labels, counts, and FPS are drawn on the frame and shown live.

## About

Built by **Hanzala** — Python & Computer Vision developer building real-time ML projects.
📸 Instagram: [@hanzala.daily](https://www.instagram.com/hanzala.daily/)
