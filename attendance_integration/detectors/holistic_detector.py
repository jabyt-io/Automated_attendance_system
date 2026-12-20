from pathlib import Path
import time

import cv2
import mediapipe as mp


POSE_CONNECTIONS = [
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28),
    (27, 29), (29, 31),
    (28, 30), (30, 32)
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17), (0, 17)
]


class MediaPipeHolisticDetector:
    """
    MediaPipe Holistic adapter.

    Returns face detections with derived bounding boxes,
    plus face, pose and hand landmark data.

    Note:
        The current Holistic model processes one person's
        holistic landmarks, not multiple people independently.
    """

    def __init__(self):
        project_dir = Path(__file__).resolve().parents[2]

        self.model_path = (
            project_dir
            / "face_detection"
            / "mediapipe"
            / "holistic_landmarker.task"
        )

        if not self.model_path.is_file() or self.model_path.stat().st_size == 0:
            raise FileNotFoundError(
                f"MediaPipe Holistic model missing or empty: {self.model_path}"
            )

        options = mp.tasks.vision.HolisticLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(self.model_path)
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO
        )

        self.detector = (
            mp.tasks.vision.HolisticLandmarker.create_from_options(options)
        )

        self.previous_timestamp = 0
        self.previous_time = time.perf_counter()
        self.fps = 0.0

        print("MediaPipe Holistic loaded successfully.")

    @staticmethod
    def _normalize_landmarks(landmarks):
        if not landmarks:
            return []

        landmarks = list(landmarks)

        # MediaPipe may return either a flat landmark list
        # or a list containing one person's landmark list.
        if not hasattr(landmarks[0], "x"):
            if not landmarks[0]:
                return []
            landmarks = list(landmarks[0])

        return landmarks

    @staticmethod
    def _serialize_landmarks(landmarks):
        landmarks = MediaPipeHolisticDetector._normalize_landmarks(landmarks)

        return [
            {
                "x": float(point.x),
                "y": float(point.y),
                "z": float(point.z)
            }
            for point in landmarks
        ]

    @staticmethod
    def _get_face_box(face_landmarks, width, height):
        if not face_landmarks:
            return None

        xs = [point.x for point in face_landmarks]
        ys = [point.y for point in face_landmarks]

        x1 = max(0, int(min(xs) * width))
        y1 = max(0, int(min(ys) * height))
        x2 = min(width, int(max(xs) * width) + 1)
        y2 = min(height, int(max(ys) * height) + 1)

        if x2 <= x1 or y2 <= y1:
            return None

        return x1, y1, x2, y2

    @staticmethod
    def _draw_connections(frame, landmarks, connections, color):
        if not landmarks:
            return

        height, width = frame.shape[:2]

        points = []

        for point in landmarks:
            x = max(0, min(width - 1, int(point.x * width)))
            y = max(0, min(height - 1, int(point.y * height)))
            points.append((x, y))

        for start, end in connections:
            if start < len(points) and end < len(points):
                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    color,
                    2
                )

        for point in points:
            cv2.circle(frame, point, 3, (0, 0, 255), -1)

    def detect(self, frame):
        """
        Process one BGR frame.

        Returns:
            {
                "detections": [...],
                "face_landmarks": [...],
                "pose_landmarks": [...],
                "left_hand_landmarks": [...],
                "right_hand_landmarks": [...],
                "face_count": int,
                "pose_count": int,
                "left_hand_count": int,
                "right_hand_count": int,
                "fps": float
            }
        """

        if frame is None:
            raise ValueError("Input frame is empty.")

        if len(frame.shape) != 3 or frame.shape[2] != 3:
            raise ValueError("Expected a 3-channel BGR image.")

        height, width = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp_ms = int(time.perf_counter() * 1000)

        timestamp_ms = max(
            timestamp_ms,
            self.previous_timestamp + 1
        )

        self.previous_timestamp = timestamp_ms

        result = self.detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        face_landmarks = self._normalize_landmarks(
            result.face_landmarks
        )

        pose_landmarks = self._normalize_landmarks(
            result.pose_landmarks
        )

        left_hand_landmarks = self._normalize_landmarks(
            result.left_hand_landmarks
        )

        right_hand_landmarks = self._normalize_landmarks(
            result.right_hand_landmarks
        )

        detections = []

        face_box = self._get_face_box(
            face_landmarks,
            width,
            height
        )

        if face_box is not None:
            x1, y1, x2, y2 = face_box

            detections.append({
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "confidence": None,
                "track_id": None,
                "landmarks": self._serialize_landmarks(face_landmarks)
            })

        current_time = time.perf_counter()
        frame_time = current_time - self.previous_time
        self.previous_time = current_time

        if frame_time > 0:
            current_fps = 1.0 / frame_time

            if self.fps == 0:
                self.fps = current_fps
            else:
                self.fps = 0.9 * self.fps + 0.1 * current_fps

        return {
            "detections": detections,
            "face_landmarks": self._serialize_landmarks(face_landmarks),
            "pose_landmarks": self._serialize_landmarks(pose_landmarks),
            "left_hand_landmarks": self._serialize_landmarks(left_hand_landmarks),
            "right_hand_landmarks": self._serialize_landmarks(right_hand_landmarks),
            "face_count": len(detections),
            "pose_count": 1 if pose_landmarks else 0,
            "left_hand_count": 1 if left_hand_landmarks else 0,
            "right_hand_count": 1 if right_hand_landmarks else 0,
            "fps": self.fps
        }

    def draw(self, frame, holistic_data):
        """Draw face, pose and hand landmarks on a frame."""

        if frame is None:
            raise ValueError("Input frame is empty.")

        face_landmarks = holistic_data["face_landmarks"]

        height, width = frame.shape[:2]

        for point in face_landmarks:
            x = max(0, min(width - 1, int(point["x"] * width)))
            y = max(0, min(height - 1, int(point["y"] * height)))

            cv2.circle(
                frame,
                (x, y),
                1,
                (255, 0, 255),
                -1
            )

        def convert_points(points):
            return [
                type("Landmark", (), point)()
                for point in points
            ]

        self._draw_connections(
            frame,
            convert_points(holistic_data["pose_landmarks"]),
            POSE_CONNECTIONS,
            (0, 255, 255)
        )

        self._draw_connections(
            frame,
            convert_points(holistic_data["left_hand_landmarks"]),
            HAND_CONNECTIONS,
            (0, 255, 0)
        )

        self._draw_connections(
            frame,
            convert_points(holistic_data["right_hand_landmarks"]),
            HAND_CONNECTIONS,
            (255, 0, 0)
        )

        for face in holistic_data["detections"]:
            cv2.rectangle(
                frame,
                (face["x1"], face["y1"]),
                (face["x2"], face["y2"]),
                (0, 255, 0),
                2
            )

        return frame

    def close(self):
        """Release MediaPipe Holistic resources."""

        if self.detector is not None:
            self.detector.close()
            self.detector = None
            print("MediaPipe Holistic closed.")
