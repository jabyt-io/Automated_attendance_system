# Face Detection Module

This module contains four computer vision implementations developed for the Automated Student Monitoring, Attendance System and Analytics System.

## 1. Haar Cascade Face Detection
- Uses OpenCV Haar Cascade.
- Detects faces from a live webcam.
- Displays bounding boxes and face count.

## 2. MediaPipe Face Detection
- Uses MediaPipe BlazeFace.
- Detects faces in real-time video.
- Displays bounding boxes, confidence scores and facial keypoints.

## 3. MediaPipe Holistic
- Uses MediaPipe Holistic Landmarker.
- Detects face, hand and body pose landmarks.
- Displays landmark connections, counts and FPS.

## 4. YOLOv8 Face Detection
- Uses the YOLOv8n face detection model.
- Detects faces from webcam frames.
- Displays bounding boxes, confidence scores, face count and FPS.

## Folder Structure

```text
face_detection/
├── haar_cascade/
│   └── haar_cascade.py
├── mediapipe/
│   ├── mediapipe_face_detection.py
│   ├── mediapipe_holistic.py
│   ├── blaze_face_short_range.tflite
│   └── holistic_landmarker.task
├── yolo/
│   ├── yolov8_detection.py
│   └── yolov8n-face.pt
└── README.md
```

## Requirements

Install the required packages:

```bash
pip install opencv-python mediapipe ultralytics
```

## Execution

Run each implementation separately from the project root:

```bash
python face_detection/haar_cascade/haar_cascade.py
```

```bash
python face_detection/mediapipe/mediapipe_face_detection.py
```

```bash
python face_detection/mediapipe/mediapipe_holistic.py
```

```bash
python face_detection/yolo/yolov8_detection.py
```

Press ESC to stop webcam detection.

## Note

These implementations perform face detection and landmark detection. They do not independently identify registered students or mark attendance. They are separate computer vision experiments intended for the classroom monitoring project.