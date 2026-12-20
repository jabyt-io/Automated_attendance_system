
from pathlib import Path

from ultralytics import YOLO


class FaceDetector:
    """
    YOLOv8 face detector with ByteTrack tracking.

    Returns current-frame face detections with bounding boxes,
    confidence scores and tracking IDs.
    """

    def __init__(
        self,
        confidence=0.01,
        image_size=640,
        tracker="bytetrack.yaml"
    ):
        project_dir = Path(__file__).resolve().parent.parent

        self.model_path = (
            project_dir
            / "face_detection"
            / "yolo"
            / "yolov8n-face.pt"
        )

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"YOLO face model not found: {self.model_path}"
            )

        self.model = YOLO(str(self.model_path))

        self.confidence = confidence
        self.image_size = image_size
        self.tracker = tracker

        print("YOLO face detection model loaded successfully.")

    def detect(self, frame):
        """
        Detect and track faces in the current webcam frame.

        Returns:
            List of dictionaries containing:
            x1, y1, x2, y2, confidence, track_id
        """

        if frame is None:
            raise ValueError("Input frame is empty.")

        results = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker,
            conf=self.confidence,
            imgsz=self.image_size,
            verbose=False
        )

        detections = []

        if not results:
            return detections

        boxes = results[0].boxes

        if boxes is None:
            return detections

        for index, box in enumerate(boxes):

            class_id = int(box.cls[0].item())

            # The model's only class is face (class 0).
            if class_id != 0:
                continue

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )

            confidence = float(box.conf[0].item())

            track_id = None

            if boxes.id is not None:
                track_id = int(boxes.id[index].item())

            detections.append({
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "confidence": confidence,
                "track_id": track_id
            })

        return detections
