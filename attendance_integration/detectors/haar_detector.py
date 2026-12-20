from pathlib import Path

import cv2


class HaarCascadeDetector:
    """
    OpenCV Haar Cascade face detector.

    Returns standardized face detections with bounding boxes.
    """

    def __init__(
        self,
        scale_factor=1.1,
        min_neighbors=4,
        min_size=(30, 30)
    ):
        cascade_path = (
            Path(cv2.data.haarcascades)
            / "haarcascade_frontalface_default.xml"
        )

        self.face_cascade = cv2.CascadeClassifier(
            str(cascade_path)
        )

        if self.face_cascade.empty():
            raise RuntimeError(
                f"Could not load Haar Cascade: {cascade_path}"
            )

        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

        print("Haar Cascade face detector loaded successfully.")

    def detect(self, frame):
        """
        Detect faces in a supplied webcam frame.

        Returns:
            List of dictionaries containing:
            x1, y1, x2, y2, confidence, track_id
        """

        if frame is None:
            raise ValueError("Input frame is empty.")

        if len(frame.shape) != 3 or frame.shape[2] != 3:
            raise ValueError("Expected a 3-channel BGR image.")

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.equalizeHist(gray)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size
        )

        detections = []

        height, width = frame.shape[:2]

        for x, y, w, h in faces:

            x1 = max(0, int(x))
            y1 = max(0, int(y))
            x2 = min(width, int(x + w))
            y2 = min(height, int(y + h))

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append({
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "confidence": None,
                "track_id": None
            })

        return detections
