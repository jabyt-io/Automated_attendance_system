from pathlib import Path

import cv2
import mediapipe as mp


class MediaPipeFaceDetector:
    """
    MediaPipe BlazeFace detector.

    Accepts an existing BGR frame and returns standardized detections.
    """

    def __init__(self, confidence=0.5):
        project_dir = Path(__file__).resolve().parents[2]

        self.model_path = (
            project_dir
            / "face_detection"
            / "mediapipe"
            / "blaze_face_short_range.tflite"
        )

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"MediaPipe face model not found: {self.model_path}"
            )

        BaseOptions = mp.tasks.BaseOptions
        FaceDetector = mp.tasks.vision.FaceDetector
        FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = FaceDetectorOptions(
            base_options=BaseOptions(
                model_asset_path=str(self.model_path)
            ),
            running_mode=RunningMode.VIDEO,
            min_detection_confidence=confidence
        )

        self.detector = FaceDetector.create_from_options(options)
        self.previous_timestamp = 0

        print("MediaPipe Face Detection loaded successfully.")

    def detect(self, frame):
        """
        Detect faces in a BGR webcam frame.

        Returns:
            List of dictionaries containing:
            x1, y1, x2, y2, confidence, track_id, landmarks
        """

        if frame is None:
            raise ValueError("Input frame is empty.")

        if len(frame.shape) != 3 or frame.shape[2] != 3:
            raise ValueError("Expected a 3-channel BGR image.")

        height, width = frame.shape[:2]

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = int(
            cv2.getTickCount()
            / cv2.getTickFrequency()
            * 1000
        )

        timestamp_ms = max(
            timestamp_ms,
            self.previous_timestamp + 1
        )

        self.previous_timestamp = timestamp_ms

        results = self.detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        detections = []

        for detection in results.detections:

            bbox = detection.bounding_box

            x1 = max(0, int(bbox.origin_x))
            y1 = max(0, int(bbox.origin_y))

            x2 = min(width, int(bbox.origin_x + bbox.width))
            y2 = min(height, int(bbox.origin_y + bbox.height))

            if x2 <= x1 or y2 <= y1:
                continue

            confidence = (
                float(detection.categories[0].score)
                if detection.categories
                else None
            )

            landmarks = []

            for keypoint in detection.keypoints:
                landmarks.append({
                    "x": float(keypoint.x),
                    "y": float(keypoint.y)
                })

            detections.append({
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "confidence": confidence,
                "track_id": None,
                "landmarks": landmarks
            })

        return detections

    def close(self):
        """Release MediaPipe detector resources."""
        if self.detector is not None:
            self.detector.close()
            self.detector = None
            print("MediaPipe Face Detection closed.")
