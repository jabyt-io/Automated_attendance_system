
import cv2
import tempfile

from datetime import datetime
from pathlib import Path

from attendance_integration.detector_manager import DetectorManager
from attendance_integration.face_recognition_adapter import FaceRecognitionAdapter
from attendance_integration.track_verifier import TrackVerifier
from attendance_integration.liveness_adapter import TrackLivenessAdapter
from attendance_integration.attendance_manager import (
    AttendanceManager,
    CLASS_PERIODS,
)


# ==========================================
# CONFIGURATION
# ==========================================

DETECTOR_NAME = "mediapipe"

# True = use a temporary CSV for safe testing.
# False = use face_recognition/attendance.csv.
TEST_MODE = False

CAMERA_INDEX = 0


# ==========================================
# ATTENDANCE PIPELINE
# ==========================================

def main():

    detector_manager = None
    recognizer = None
    identity_verifier = None
    liveness_adapter = None
    camera = None
    temporary_directory = None

    total_frames = 0
    total_detections = 0
    present_records = 0
    finalized_periods = []

    active_period = None
    present_students = set()

    try:

        print("\nInitializing attendance pipeline...")

        # ----------------------------------
        # ATTENDANCE MANAGER
        # ----------------------------------

        if TEST_MODE:
            temporary_directory = tempfile.TemporaryDirectory()

            test_file = (
                Path(temporary_directory.name)
                / "attendance_test.csv"
            )

            attendance_manager = AttendanceManager(
                attendance_file=test_file
            )

            print("TEST MODE: Using temporary attendance CSV.")

        else:
            attendance_manager = AttendanceManager()

            print("LIVE MODE: Using actual attendance CSV.")

        # ----------------------------------
        # INITIALIZE DETECTION
        # ----------------------------------

        detector_manager = DetectorManager()

        detector_manager.select_detector(DETECTOR_NAME)

        # ----------------------------------
        # INITIALIZE RECOGNITION
        # ----------------------------------

        recognizer = FaceRecognitionAdapter()

        # ----------------------------------
        # IDENTITY VERIFIER
        # ----------------------------------

        identity_verifier = TrackVerifier(
            required_matches=3,
            window_size=5,
            stale_timeout=2.0
        )

        # ----------------------------------
        # LIVENESS VERIFIER
        # ----------------------------------

        liveness_adapter = TrackLivenessAdapter(
            stale_timeout=2.0
        )

        # ----------------------------------
        # OPEN WEBCAM
        # ----------------------------------

        camera = cv2.VideoCapture(CAMERA_INDEX)

        if not camera.isOpened():
            raise RuntimeError("Could not open webcam.")

        # Discard initial auto-exposure / dark frames on camera startup.
        for _ in range(5):
            camera.read()

        print("\nAttendance pipeline started.")
        print("Selected detector:", DETECTOR_NAME)
        print("Press Q to exit.\n")

        # ==================================
        # MAIN PROCESSING LOOP
        # ==================================

        while True:

            success, frame = camera.read()

            if not success:
                print("WARNING: Could not read webcam frame.")
                break

            total_frames += 1

            now = datetime.now()

            # ----------------------------------
            # CHECK CURRENT CLASS PERIOD
            # ----------------------------------

            current_period_info = (
                attendance_manager.get_current_period(now)
            )

            current_period = None

            if current_period_info:

                current_period = next(
                    (
                        period
                        for period in CLASS_PERIODS
                        if period[0] == current_period_info["name"]
                    ),
                    None
                )

            # ----------------------------------
            # FINALIZE PREVIOUS PERIOD
            # ----------------------------------

            if active_period is not None:

                period_name, start_time, end_time = active_period

                if now.strftime("%H:%M") >= end_time:

                    absent_students = (
                        attendance_manager.finalize_period(
                            active_period,
                            present_students=present_students,
                            now=now
                        )
                    )

                    finalized_periods.append(period_name)

                    print("\nPERIOD COMPLETED:", period_name)

                    print(
                        "Absent students:",
                        absent_students
                    )

                    active_period = None
                    present_students = set()

            # ----------------------------------
            # START NEW PERIOD
            # ----------------------------------

            if (
                current_period is not None
                and active_period is None
                and current_period[0] not in finalized_periods
            ):

                active_period = current_period
                present_students = set()

                print(
                    "\nSTARTED:",
                    active_period[0]
                )

            # ----------------------------------
            # FACE DETECTION
            # ----------------------------------

            detections = detector_manager.detect(frame)

            total_detections += len(detections)

            # ----------------------------------
            # FACE RECOGNITION
            # ----------------------------------

            recognition_results = recognizer.recognize(
                frame,
                detections
            )

            # ----------------------------------
            # TRACK-BASED IDENTITY VERIFICATION
            # ----------------------------------

            for item in recognition_results:

                confirmed_id = identity_verifier.update(
                    item.get("track_id"),
                    item.get("student_id")
                )

                item["identity_verified"] = (
                    confirmed_id is not None
                    and confirmed_id == item.get("student_id")
                )

            identity_verifier.cleanup_stale_tracks()

            # ----------------------------------
            # TRACK-BASED LIVENESS VERIFICATION
            # ----------------------------------

            results = liveness_adapter.process(
                frame,
                recognition_results
            )

            # ----------------------------------
            # ATTENDANCE RECORDING
            # ----------------------------------

            for item in results:

                student_id = item.get("student_id")

                identity_ok = item.get(
                    "identity_verified",
                    False
                )

                liveness_status = item.get(
                    "liveness_status",
                    "UNCERTAIN"
                )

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

                    attendance_result = (
                        attendance_manager.mark_present(
                            student_id=student_id,
                            period=active_period,
                            identity_verified=True,
                            liveness_status=liveness_status,
                            now=now
                        )
                    )

                    if attendance_result == "marked":

                        present_students.add(student_id)
                        present_records += 1

                        print(
                            "PRESENT:",
                            student_id,
                            "|",
                            active_period[0]
                        )

                    elif attendance_result == "already_marked":

                        # An existing CSV record already exists.
                        # The manager will preserve it during finalization.
                        present_students.add(student_id)

                    elif attendance_result not in (
                        "not_verified",
                        "not_live_verified"
                    ):

                        print(
                            "Attendance result:",
                            student_id,
                            attendance_result
                        )

                # ----------------------------------
                # DRAW FACE INFORMATION
                # ----------------------------------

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

                track_id = item.get("track_id")

                student_name = item.get(
                    "student_name",
                    "Unknown"
                )

                attendance_label = (
                    "VERIFIED"
                    if attendance_ready
                    else "VERIFYING"
                )

                if attendance_ready:
                    color = (0, 255, 0)

                elif liveness_status == "SPOOF":
                    color = (0, 0, 255)

                else:
                    color = (0, 255, 255)

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    f"{student_name} | {student_id}",
                    (x1, max(20, y1 - 35)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    f"Track: {track_id} | {attendance_label}",
                    (x1, max(20, y1 - 18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    f"Liveness: {liveness_status}",
                    (x1, min(y2 + 20, frame.shape[0] - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

            # ----------------------------------
            # DISPLAY INFORMATION
            # ----------------------------------

            period_display = (
                active_period[0]
                if active_period
                else ("Holiday (Sunday)" if attendance_manager.is_holiday(now) else "No Active Class")
            )

            cv2.putText(
                frame,
                f"Period: {period_display}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Faces: {len(detections)}",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Frames: {total_frames}",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "Automated Student Attendance System",
                frame
            )

            # ----------------------------------
            # EXIT ON Q
            # ----------------------------------

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\nApplication stopped by user.")
                break

    except Exception as error:

        print("\nPIPELINE ERROR:")
        print(type(error).__name__, "-", error)

        raise

    finally:

        # ----------------------------------
        # RELEASE RESOURCES
        # ----------------------------------

        if camera is not None:
            camera.release()

        if detector_manager is not None:
            detector_manager.close()

        if liveness_adapter is not None:
            liveness_adapter.close()

        if identity_verifier is not None:
            identity_verifier.reset_all()

        cv2.destroyAllWindows()

        # ----------------------------------
        # FINAL SUMMARY
        # ----------------------------------

        print("\nATTENDANCE PIPELINE SUMMARY")

        print("Total frames:", total_frames)
        print("Total face detections:", total_detections)
        print("New Present records:", present_records)

        print(
            "Completed periods:",
            finalized_periods
        )

        print(
            "Attendance CSV:",
            attendance_manager.attendance_file
            if "attendance_manager" in locals()
            else "Not initialized"
        )

        print("Resources cleaned up.")

        if temporary_directory is not None:
            temporary_directory.cleanup()


if __name__ == "__main__":
    main()