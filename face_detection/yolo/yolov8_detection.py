
import cv2
import time
from pathlib import Path
from ultralytics import YOLO

model_path = Path(__file__).resolve().parent / "yolov8n-face.pt"

if not model_path.exists():
    print("Error: YOLO model file not found!")
    exit()

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    cap.release()
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

print("Webcam opened successfully!")

ret, frame = cap.read()

if not ret:
    print("Error: Could not read webcam frame.")
    cap.release()
    exit()

cv2.putText(
    frame,
    "Loading YOLO Model...",
    (30, 50),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (0, 255, 0),
    2
)

cv2.imshow("YOLOv8 Classroom Face Detection", frame)
cv2.waitKey(1)

print("Loading YOLOv8 face detection model...")

model = YOLO(str(model_path))

print("YOLOv8 Model Loaded Successfully!")
print("Face Detection Started. Press ESC to exit.")

face_count = 0
detections = []
frame_number = 0

INFERENCE_INTERVAL = 2

previous_time = time.time()
fps = 0

try:
    while True:

        ret, frame = cap.read()

        if not ret:
            print("Error: Could not read frame.")
            break

        frame_number += 1

        if frame_number % INFERENCE_INTERVAL == 0:

            results = model.predict(
                source=frame,
                conf=0.35,
                imgsz=416,
                verbose=False
            )

            detections = []

            for box in results[0].boxes:

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                confidence = float(box.conf[0])

                detections.append(
                    (x1, y1, x2, y2, confidence)
                )

            face_count = len(detections)

        for x1, y1, x2, y2, confidence in detections:

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Face: {confidence:.2f}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        current_time = time.time()
        elapsed = current_time - previous_time

        if elapsed > 0:
            fps = 1 / elapsed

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

        cv2.imshow(
            "YOLOv8 Classroom Face Detection",
            frame
        )

        if cv2.waitKey(1) & 0xFF == 27:
            break

finally:
    cap.release()
    cv2.destroyAllWindows()

    print("Face Detection Stopped.")