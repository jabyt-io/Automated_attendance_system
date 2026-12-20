"""Background CV attendance pipeline service for the FastAPI backend."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any

import cv2

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from attendance_integration.attendance_manager import (  # noqa: E402
    AttendanceManager,
    CLASS_PERIODS,
)
from attendance_integration.detector_manager import DetectorManager  # noqa: E402
from attendance_integration.face_recognition_adapter import (  # noqa: E402
    FaceRecognitionAdapter,
)
from attendance_integration.liveness_adapter import TrackLivenessAdapter  # noqa: E402
from attendance_integration.track_verifier import TrackVerifier  # noqa: E402


class PipelineService:
    """Manages the live webcam attendance pipeline in a background thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_jpeg: bytes | None = None

        self._state: dict[str, Any] = {
            "running": False,
            "starting": False,
            "detector": "mediapipe",
            "test_mode": False,
            "camera_index": 0,
            "total_frames": 0,
            "total_detections": 0,
            "present_records": 0,
            "active_period": None,
            "present_students": [],
            "finalized_periods": [],
            "active_faces": [],
            "last_error": None,
            "started_at": None,
            "attendance_file": str(AttendanceManager().attendance_file),
        }

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self._state,
                "present_students": list(self._state["present_students"]),
                "finalized_periods": list(self._state["finalized_periods"]),
                "active_faces": list(self._state["active_faces"]),
            }

    def get_latest_jpeg(self) -> bytes | None:
        with self._lock:
            return self._latest_jpeg

    def start(
        self,
        detector: str = "mediapipe",
        test_mode: bool = False,
        camera_index: int = 0,
    ) -> dict[str, Any]:
        detector = detector.lower().strip()
        if detector not in DetectorManager.AVAILABLE_DETECTORS:
            raise ValueError(
                f"Unsupported detector '{detector}'. "
                f"Choose from {DetectorManager.AVAILABLE_DETECTORS}."
            )

        with self._lock:
            if self._state["running"] or self._state["starting"]:
                return {
                    "started": False,
                    "message": "Pipeline is already running.",
                    "status": dict(self._state),
                }

            self._stop_event.clear()
            self._latest_jpeg = None
            self._state.update(
                {
                    "running": False,
                    "starting": True,
                    "detector": detector,
                    "test_mode": test_mode,
                    "camera_index": camera_index,
                    "total_frames": 0,
                    "total_detections": 0,
                    "present_records": 0,
                    "active_period": None,
                    "present_students": [],
                    "finalized_periods": [],
                    "active_faces": [],
                    "last_error": None,
                    "started_at": datetime.now().isoformat(timespec="seconds"),
                }
            )

        self._thread = threading.Thread(
            target=self._run_loop,
            args=(detector, test_mode, camera_index),
            daemon=True,
        )
        self._thread.start()

        return {
            "started": True,
            "message": f"Pipeline starting with '{detector}' detector.",
            "status": self.get_status(),
        }

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        self._thread = None

        with self._lock:
            self._state["running"] = False
            self._state["starting"] = False
            self._state["active_faces"] = []
            self._latest_jpeg = None

        return {
            "stopped": True,
            "message": "Pipeline stopped.",
            "status": self.get_status(),
        }

    def _run_loop(
        self,
        detector_name: str,
        test_mode: bool,
        camera_index: int,
    ) -> None:
        detector_manager = None
        recognizer = None
        identity_verifier = None
        liveness_adapter = None
        camera = None
        temporary_directory = None

        active_period = None
        present_students: set[str] = set()
        finalized_periods: list[str] = []
        total_frames = 0
        total_detections = 0
        present_records = 0

        try:
            if test_mode:
                temporary_directory = tempfile.TemporaryDirectory()
                attendance_file = Path(temporary_directory.name) / "attendance_test.csv"
                attendance_manager = AttendanceManager(attendance_file=attendance_file)
            else:
                attendance_manager = AttendanceManager()

            detector_manager = DetectorManager(method=detector_name)
            recognizer = FaceRecognitionAdapter()
            identity_verifier = TrackVerifier(
                required_matches=5,
                window_size=7,
                stale_timeout=2.0,
            )
            liveness_adapter = TrackLivenessAdapter(stale_timeout=2.0)

            camera = cv2.VideoCapture(camera_index)
            if not camera.isOpened():
                raise RuntimeError(f"Could not open webcam (index {camera_index}).")

            # Discard initial auto-exposure / dark frames on camera startup.
            for _ in range(5):
                if self._stop_event.is_set():
                    break
                camera.read()

            with self._lock:
                self._state["starting"] = False
                self._state["running"] = True
                self._state["attendance_file"] = str(attendance_manager.attendance_file)

            while not self._stop_event.is_set():
                success, frame = camera.read()
                if not success:
                    raise RuntimeError("Failed to read frame from webcam.")

                total_frames += 1
                now = datetime.now()

                current_period_info = attendance_manager.get_current_period(now)
                current_period = None
                if current_period_info:
                    current_period = next(
                        (
                            period
                            for period in CLASS_PERIODS
                            if period[0] == current_period_info["name"]
                        ),
                        None,
                    )

                if active_period is not None:
                    period_name, _, end_time = active_period
                    if now.strftime("%H:%M") >= end_time:
                        attendance_manager.finalize_period(
                            active_period,
                            present_students=present_students,
                            now=now,
                        )
                        finalized_periods.append(period_name)
                        active_period = None
                        present_students = set()

                if (
                    current_period is not None
                    and active_period is None
                    and current_period[0] not in finalized_periods
                ):
                    active_period = current_period
                    present_students = set()

                detections = detector_manager.detect(frame)
                total_detections += len(detections)

                recognition_results = recognizer.recognize(frame, detections)

                for item in recognition_results:
                    confirmed_id = identity_verifier.update(
                        item.get("track_id"),
                        item.get("student_id"),
                    )
                    item["identity_verified"] = (
                        confirmed_id is not None
                        and confirmed_id == item.get("student_id")
                    )

                identity_verifier.cleanup_stale_tracks()
                results = liveness_adapter.process(frame, recognition_results)

                active_faces_summary = []

                for item in results:
                    student_id = item.get("student_id")
                    student_name = item.get("student_name", "Unknown")
                    identity_ok = item.get("identity_verified", False)
                    liveness_status = item.get("liveness_status", "UNCERTAIN")
                    attendance_ready = (
                        identity_ok
                        and item.get("attendance_eligible", False)
                        and student_id is not None
                    )

                    if (
                        attendance_ready
                        and active_period is not None
                        and student_id not in present_students
                    ):
                        result = attendance_manager.mark_present(
                            student_id=student_id,
                            period=active_period,
                            identity_verified=True,
                            liveness_status=liveness_status,
                            now=now,
                        )
                        if result == "marked":
                            present_students.add(student_id)
                            present_records += 1
                        elif result == "already_marked":
                            present_students.add(student_id)

                    active_faces_summary.append(
                        {
                            "track_id": item.get("track_id"),
                            "student_id": student_id,
                            "student_name": student_name,
                            "identity_verified": identity_ok,
                            "liveness_status": liveness_status,
                            "attendance_ready": attendance_ready,
                        }
                    )

                    bbox = item.get("bbox")
                    if not isinstance(bbox, dict):
                        continue
                    try:
                        x1 = int(bbox["x1"])
                        y1 = int(bbox["y1"])
                        x2 = int(bbox["x2"])
                        y2 = int(bbox["y2"])
                    except (KeyError, TypeError, ValueError):
                        continue

                    if attendance_ready:
                        color = (0, 255, 0)
                    elif liveness_status == "SPOOF":
                        color = (0, 0, 255)
                    else:
                        color = (0, 255, 255)

                    label = "VERIFIED" if attendance_ready else "VERIFYING"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        frame,
                        f"{student_name} | {student_id}",
                        (x1, max(20, y1 - 35)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2,
                    )
                    cv2.putText(
                        frame,
                        f"Track: {item.get('track_id')} | {label}",
                        (x1, max(20, y1 - 18)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2,
                    )
                    cv2.putText(
                        frame,
                        f"Liveness: {liveness_status}",
                        (x1, min(y2 + 20, frame.shape[0] - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2,
                    )

                period_display = active_period[0] if active_period else "No Active Class"
                cv2.putText(
                    frame,
                    f"Period: {period_display}",
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )
                cv2.putText(
                    frame,
                    f"Faces: {len(detections)} | Frames: {total_frames}",
                    (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

                ok, buffer = cv2.imencode(".jpg", frame)
                if ok:
                    with self._lock:
                        self._latest_jpeg = buffer.tobytes()

                with self._lock:
                    self._state.update(
                        {
                            "total_frames": total_frames,
                            "total_detections": total_detections,
                            "present_records": present_records,
                            "active_period": active_period[0] if active_period else None,
                            "present_students": sorted(present_students),
                            "finalized_periods": list(finalized_periods),
                            "active_faces": active_faces_summary,
                        }
                    )

                time.sleep(0.01)

        except Exception as exc:
            with self._lock:
                self._state["last_error"] = f"{type(exc).__name__}: {exc}"
        finally:
            if camera is not None:
                camera.release()
            if detector_manager is not None:
                detector_manager.close()
            if liveness_adapter is not None:
                liveness_adapter.close()
            if identity_verifier is not None:
                identity_verifier.reset_all()
            if temporary_directory is not None:
                temporary_directory.cleanup()

            with self._lock:
                self._state["running"] = False
                self._state["starting"] = False
                self._state["active_faces"] = []
                self._latest_jpeg = None
