
from pathlib import Path
import importlib.util
import pickle

import cv2
import numpy as np
import face_recognition


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

RECOGNITION_DIR = PROJECT_DIR / "face_recognition"

ENCODINGS_FILE = RECOGNITION_DIR / "encodings.pkl"

STUDENT_CONFIG_FILE = RECOGNITION_DIR / "student_config.py"


# ==========================================
# 2. FACE RECOGNITION ADAPTER
# ==========================================

class FaceRecognitionAdapter:

    def __init__(self, tolerance=0.48):

        self.tolerance = tolerance

        # ----------------------------------
        # Validate required files
        # ----------------------------------

        if not ENCODINGS_FILE.is_file():
            raise FileNotFoundError(
                f"Encodings file not found: {ENCODINGS_FILE}"
            )

        if not STUDENT_CONFIG_FILE.is_file():
            raise FileNotFoundError(
                f"Student configuration not found: "
                f"{STUDENT_CONFIG_FILE}"
            )

        # ----------------------------------
        # Load student configuration
        # ----------------------------------

        spec = importlib.util.spec_from_file_location(
            "_attendance_student_config",
            STUDENT_CONFIG_FILE
        )

        if spec is None or spec.loader is None:
            raise ImportError(
                "Could not load student configuration."
            )

        config_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(config_module)

        self.students = config_module.STUDENTS

        # ----------------------------------
        # Load trusted face encodings
        # ----------------------------------

        # Only load pickle files from a trusted source.
        with open(ENCODINGS_FILE, "rb") as file:
            data = pickle.load(file)

        if not isinstance(data, dict):
            raise ValueError("Invalid encodings file format.")

        if "encodings" not in data or "student_ids" not in data:
            raise ValueError("Required encoding data is missing.")

        self.known_encodings = np.asarray(
            data["encodings"],
            dtype=np.float64
        )

        self.known_student_ids = data["student_ids"]

        # ----------------------------------
        # Validate loaded data
        # ----------------------------------

        if self.known_encodings.ndim != 2:
            raise ValueError("Encodings must be a 2D array.")

        if self.known_encodings.shape[1] != 128:
            raise ValueError("Each face encoding must have 128 values.")

        if len(self.known_encodings) == 0:
            raise ValueError("No face encodings available.")

        if len(self.known_encodings) != len(self.known_student_ids):
            raise ValueError(
                "Encoding count and student ID count do not match."
            )

        if not np.isfinite(self.known_encodings).all():
            raise ValueError("Face encodings contain invalid values.")

        if not isinstance(self.known_student_ids, list):
            raise ValueError("Student IDs must be stored as a list.")

        for student_id in self.known_student_ids:
            if student_id not in self.students:
                raise ValueError(
                    f"Unknown student ID in encodings: {student_id}"
                )

        print("Face Recognition Adapter initialized.")
        print(f"Loaded encodings: {len(self.known_encodings)}")
        print(f"Registered students: {len(self.students)}")
        print(f"Recognition tolerance: {self.tolerance}")


    # ==========================================
    # 3. RECOGNIZE DETECTED FACES
    # ==========================================

    def recognize(self, frame, detections):

        if frame is None:
            raise ValueError("Input frame is empty.")

        if not isinstance(detections, list):
            raise TypeError("Detections must be a list.")

        height, width = frame.shape[:2]

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = []

        # ----------------------------------
        # Process every detected face
        # ----------------------------------

        for detection in detections:

            x1 = int(detection["x1"])
            y1 = int(detection["y1"])
            x2 = int(detection["x2"])
            y2 = int(detection["y2"])

            track_id = detection.get("track_id")

            # ----------------------------------
            # Keep bounding box inside frame
            # ----------------------------------

            left = max(0, min(x1, width))
            top = max(0, min(y1, height))
            right = max(0, min(x2, width))
            bottom = max(0, min(y2, height))

            # ----------------------------------
            # Default result
            # ----------------------------------

            result = {
                "track_id": track_id,
                "student_id": None,
                "student_name": "Unknown",
                "distance": None,
                "status": "UNKNOWN",
                "bbox": {
                    "x1": left,
                    "y1": top,
                    "x2": right,
                    "y2": bottom
                }
            }

            if right <= left or bottom <= top:
                results.append(result)
                continue

            # ----------------------------------
            # Convert coordinates
            # face_recognition format:
            # (top, right, bottom, left)
            # ----------------------------------

            face_location = (
                top,
                right,
                bottom,
                left
            )

            face_encodings = face_recognition.face_encodings(
                rgb_frame,
                [face_location]
            )

            if not face_encodings:
                results.append(result)
                continue

            face_encoding = face_encodings[0]

            # ----------------------------------
            # Compare with known encodings
            # ----------------------------------

            distances = face_recognition.face_distance(
                self.known_encodings,
                face_encoding
            )

            if len(distances) == 0:
                results.append(result)
                continue

            best_match_index = int(np.argmin(distances))

            best_distance = float(distances[best_match_index])

            result["distance"] = best_distance

            # ----------------------------------
            # Accept only within tolerance
            # ----------------------------------

            if best_distance <= self.tolerance:

                student_id = self.known_student_ids[
                    best_match_index
                ]

                result["student_id"] = student_id

                result["student_name"] = self.students.get(
                    student_id,
                    student_id
                )

                result["status"] = "RECOGNIZED"

            results.append(result)

        return results
