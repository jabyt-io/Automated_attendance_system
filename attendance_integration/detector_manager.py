class DetectorManager:
    """
    Selects and manages one face detector at a time.

    Supported methods:
        haar
        mediapipe
        holistic
        yolo

    detect(frame) always returns a list of standardized face detections.

    Additional detector information, such as Holistic pose and hand
    landmarks, is available through last_metadata.
    """

    AVAILABLE_DETECTORS = (
        "haar",
        "mediapipe",
        "holistic",
        "yolo"
    )

    def __init__(self, method="yolo", **detector_options):
        self.detector = None
        self.method = None
        self.last_metadata = {}
        self._next_track_id = 1
        self._prev_tracks = {}  # track_id -> (x1, y1, x2, y2)

        self.select_detector(method, **detector_options)

    def select_detector(self, method, **detector_options):
        """Load or switch to the requested detector."""

        method = method.lower().strip()

        if method not in self.AVAILABLE_DETECTORS:
            raise ValueError(
                f"Unsupported detector: {method}. "
                f"Choose from {self.AVAILABLE_DETECTORS}."
            )

        if self.method == method and self.detector is not None:
            return

        # Release the previously selected detector.
        self.close()

        if method == "haar":
            from .detectors.haar_detector import HaarCascadeDetector

            new_detector = HaarCascadeDetector(**detector_options)

        elif method == "mediapipe":
            from .detectors.mediapipe_face_detector import MediaPipeFaceDetector

            new_detector = MediaPipeFaceDetector(**detector_options)

        elif method == "holistic":
            from .detectors.holistic_detector import MediaPipeHolisticDetector

            new_detector = MediaPipeHolisticDetector(**detector_options)

        else:
            from .face_detector import FaceDetector

            new_detector = FaceDetector(**detector_options)

        self.detector = new_detector
        self.method = method
        self.last_metadata = {}
        self._prev_tracks = {}

        print(f"Active face detector: {method}")

    def detect(self, frame):
        """
        Detect faces in the supplied BGR frame.

        Returns:
            List of dictionaries containing:
            x1, y1, x2, y2, confidence, track_id

        Additional fields such as landmarks are retained.
        """

        if self.detector is None:
            raise RuntimeError("No face detector is initialized.")

        if frame is None:
            raise ValueError("Input frame is empty.")

        result = self.detector.detect(frame)

        # Holistic returns a dictionary containing detections
        # and additional face, pose and hand landmark information.
        if self.method == "holistic":
            self.last_metadata = {
                key: value
                for key, value in result.items()
                if key != "detections"
            }
            detections = result["detections"]

        else:
            self.last_metadata = {}
            detections = result

        if not isinstance(detections, list):
            raise TypeError(
                "Detector must return a list of face detections."
            )

        # Ensure all detectors provide the common fields.
        for detection in detections:
            detection.setdefault("confidence", None)
            detection.setdefault("track_id", None)

        self._assign_missing_track_ids(detections)

        return detections

    @staticmethod
    def _compute_iou(box_a, box_b):
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)

        inter_w = max(0.0, ix2 - ix1)
        inter_h = max(0.0, iy2 - iy1)
        inter_area = inter_w * inter_h
        if inter_area <= 0:
            return 0.0

        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union_area = area_a + area_b - inter_area
        return inter_area / union_area if union_area > 0 else 0.0

    def _assign_missing_track_ids(self, detections):
        """Assign persistent IoU-based track IDs for detectors that return track_id=None."""
        updated_tracks = {}
        used_prev_ids = set()

        for det in detections:
            box = (det["x1"], det["y1"], det["x2"], det["y2"])
            if det.get("track_id") is not None:
                tid = det["track_id"]
                updated_tracks[tid] = box
                used_prev_ids.add(tid)
                continue

            best_tid = None
            best_iou = 0.25
            for prev_tid, prev_box in self._prev_tracks.items():
                if prev_tid in used_prev_ids:
                    continue
                iou = self._compute_iou(box, prev_box)
                if iou > best_iou:
                    best_iou = iou
                    best_tid = prev_tid

            if best_tid is None:
                best_tid = self._next_track_id
                self._next_track_id += 1

            det["track_id"] = best_tid
            updated_tracks[best_tid] = box
            used_prev_ids.add(best_tid)

        self._prev_tracks = updated_tracks

    def close(self):
        """Release the currently selected detector."""

        if self.detector is not None:
            close_method = getattr(self.detector, "close", None)

            if callable(close_method):
                close_method()

            self.detector = None

        self.method = None
        self.last_metadata = {}
