
import importlib.util
import time
from pathlib import Path


# ==========================================
# 1. LOAD SPOORTHI'S LIVENESS MODULE
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

LIVENESS_FILE = (
    PROJECT_DIR
    / "face_recognition"
    / "liveness_detection.py"
)

if not LIVENESS_FILE.is_file():
    raise FileNotFoundError(
        f"Liveness implementation not found: {LIVENESS_FILE}"
    )

spec = importlib.util.spec_from_file_location(
    "attendance_liveness_module",
    LIVENESS_FILE
)

if spec is None or spec.loader is None:
    raise ImportError(
        "Could not load liveness detection module."
    )

liveness_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(liveness_module)

LivenessDetector = liveness_module.LivenessDetector
LivenessVote = liveness_module.LivenessVote


# ==========================================
# 2. TRACK-BASED LIVENESS ADAPTER
# ==========================================

class TrackLivenessAdapter:

    def __init__(self, stale_timeout=2.0):

        if stale_timeout <= 0:
            raise ValueError(
                "stale_timeout must be greater than zero."
            )

        self.detector = LivenessDetector()

        self.stale_timeout = stale_timeout

        # Independent voting history for each track
        self.votes = {}

        # Student associated with each track
        self.track_students = {}

        # Last observation time for each track
        self.last_seen = {}

    # ======================================
    # 3. VALIDATE AND CONVERT BOUNDING BOX
    # ======================================

    @staticmethod
    def normalize_bbox(bbox):

        if isinstance(bbox, dict):

            required_keys = ("x1", "y1", "x2", "y2")

            if not all(key in bbox for key in required_keys):
                return None

            coordinates = tuple(
                bbox[key] for key in required_keys
            )

        elif isinstance(bbox, (tuple, list)):

            if len(bbox) != 4:
                return None

            coordinates = tuple(bbox)

        else:
            return None

        try:
            coordinates = tuple(
                float(value) for value in coordinates
            )
        except (TypeError, ValueError):
            return None

        if not all(
            value == value and abs(value) != float("inf")
            for value in coordinates
        ):
            return None

        x1, y1, x2, y2 = coordinates

        if x2 <= x1 or y2 <= y1:
            return None

        return x1, y1, x2, y2

    # ======================================
    # 4. PROCESS RECOGNITION RESULTS
    # ======================================

    def process(self, frame, recognition_results):

        if self.detector is None:
            raise RuntimeError(
                "Liveness adapter is closed."
            )

        if frame is None:
            raise ValueError("Input frame is empty.")

        if not isinstance(recognition_results, list):
            raise TypeError(
                "Recognition results must be a list."
            )

        results = []

        current_time = time.monotonic()

        for item in recognition_results:

            if not isinstance(item, dict):
                continue

            track_id = item.get("track_id")
            student_id = item.get("student_id")

            # ----------------------------------
            # Track ID is mandatory
            # ----------------------------------

            if track_id is None:

                results.append({
                    **item,
                    "liveness_status": "UNCERTAIN",
                    "liveness_prediction": None,
                    "attendance_eligible": False
                })

                continue

            self.last_seen[track_id] = current_time

            # ----------------------------------
            # Unknown student rejection
            # ----------------------------------

            if not student_id or student_id == "Unknown":

                self.last_seen[track_id] = current_time

                results.append({
                    **item,
                    "liveness_status": "UNKNOWN",
                    "liveness_prediction": None,
                    "attendance_eligible": False
                })

                continue

            # ----------------------------------
            # Detect identity changes
            # ----------------------------------

            previous_student = self.track_students.get(
                track_id
            )

            if (
                previous_student is not None
                and previous_student != student_id
            ):

                self.reset_track(track_id)

                self.last_seen[track_id] = current_time

            self.track_students[track_id] = student_id

            # ----------------------------------
            # Create independent voting history
            # ----------------------------------

            if track_id not in self.votes:
                self.votes[track_id] = LivenessVote()

            # ----------------------------------
            # Convert bounding box
            # ----------------------------------

            bbox = self.normalize_bbox(
                item.get("bbox")
            )

            if bbox is None:

                results.append({
                    **item,
                    "liveness_status": "UNCERTAIN",
                    "liveness_prediction": None,
                    "attendance_eligible": False
                })

                continue

            # ----------------------------------
            # Run liveness prediction
            # ----------------------------------

            try:

                prediction = self.detector.predict(
                    frame,
                    bbox
                )

            except Exception:

                # Fail closed: do not approve attendance
                results.append({
                    **item,
                    "liveness_status": "UNCERTAIN",
                    "liveness_prediction": None,
                    "attendance_eligible": False
                })

                continue

            # ----------------------------------
            # Update this track's voting history
            # ----------------------------------

            final_status = self.votes[track_id].update(
                prediction
            )

            results.append({
                **item,
                "liveness_prediction": prediction,
                "liveness_status": final_status,
                "attendance_eligible": (
                    final_status == "REAL"
                )
            })

        # Remove old track histories
        self.cleanup_stale_tracks()

        return results

    # ======================================
    # 5. RESET ONE TRACK
    # ======================================

    def reset_track(self, track_id):

        self.votes.pop(track_id, None)

        self.track_students.pop(track_id, None)

        self.last_seen.pop(track_id, None)

    # ======================================
    # 6. CLEANUP STALE TRACKS
    # ======================================

    def cleanup_stale_tracks(self):

        current_time = time.monotonic()

        stale_tracks = [
            track_id
            for track_id, last_time in self.last_seen.items()
            if current_time - last_time > self.stale_timeout
        ]

        for track_id in stale_tracks:
            self.reset_track(track_id)

        return stale_tracks

    # ======================================
    # 7. RESET ALL TRACKS
    # ======================================

    def reset_all(self):

        self.votes.clear()
        self.track_students.clear()
        self.last_seen.clear()

    # ======================================
    # 8. CLOSE LIVENESS ADAPTER
    # ======================================

    def close(self):

        self.reset_all()

        # Release the ONNX session reference
        self.detector = None