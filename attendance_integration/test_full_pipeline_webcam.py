
import cv2

from attendance_integration.detector_manager import DetectorManager
from attendance_integration.face_recognition_adapter import FaceRecognitionAdapter
from attendance_integration.track_verifier import TrackVerifier
from attendance_integration.liveness_adapter import TrackLivenessAdapter


# ==========================================
# 1. FULL PIPELINE WEBCAM TEST
# ==========================================

def main():

    manager = None
    recognizer = None
    identity_verifier = None
    liveness_adapter = None
    camera = None

    total_frames = 0
    total_detections = 0
    identity_verified = 0
    live_verified = 0
    duplicate_identity_warnings = 0

    try:

        # ----------------------------------
        # Initialize components
        # ----------------------------------

        print("Initializing attendance verification pipeline...")

        manager = DetectorManager()

        recognizer = FaceRecognitionAdapter()

        identity_verifier = TrackVerifier(
            required_matches=5,
            window_size=7,
            stale_timeout=2.0
        )

        liveness_adapter = TrackLivenessAdapter(
            stale_timeout=2.0
        )

        # ----------------------------------
        # Select YOLO detector
        # ----------------------------------

        manager.select_detector("yolo")

        # ----------------------------------
        # Open webcam
        # ----------------------------------

        camera = cv2.VideoCapture(0)

        if not camera.isOpened():
            raise RuntimeError("Could not open webcam.")

        print("\nFull recognition and liveness test started.")
        print("Detector: YOLO")
        print("Press Q to exit.\n")

        # ==================================
        # 2. MAIN PROCESSING LOOP
        # ==================================

        while True:

            success, frame = camera.read()

            if not success:
                print("WARNING: Could not read webcam frame.")
                break

            total_frames += 1

            # ----------------------------------
            # FACE DETECTION
            # ----------------------------------

            detections = manager.detect(frame)

            total_detections += len(detections)

            # ----------------------------------
            # FACE RECOGNITION
            # ----------------------------------

            recognition_results = recognizer.recognize(
                frame,
                detections
            )

            # ----------------------------------
            # DUPLICATE IDENTITY DIAGNOSTIC
            # ----------------------------------

            recognized_ids = {}

            for item in recognition_results:

                student_id = item.get("student_id")
                track_id = item.get("track_id")

                if student_id and student_id != "Unknown":

                    recognized_ids.setdefault(
                        student_id, []
                    ).append(track_id)

            for student_id, track_ids in recognized_ids.items():

                # Remove duplicate track IDs from the list
                unique_track_ids = list(set(track_ids))

                if len(unique_track_ids) > 1:

                    duplicate_identity_warnings += 1

                    print(
                        f"WARNING: Student {student_id} "
                        f"recognized on multiple tracks: "
                        f"{unique_track_ids}"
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

            # Remove histories of disappeared tracks
            identity_verifier.cleanup_stale_tracks()

            # ----------------------------------
            # TRACK-BASED LIVENESS VERIFICATION
            # ----------------------------------

            results = liveness_adapter.process(
                frame,
                recognition_results
            )

            # ----------------------------------
            # DRAW RESULTS
            # ----------------------------------

            for item in results:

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

                student_id = item.get("student_id") or "Unknown"

                identity_ok = item.get(
                    "identity_verified",
                    False
                )

                liveness_status = item.get(
                    "liveness_status",
                    "UNCERTAIN"
                )

                attendance_eligible = item.get(
                    "attendance_eligible",
                    False
                )

                attendance_ready = (
                    identity_ok and attendance_eligible
                )

                # ----------------------------------
                # UPDATE OBSERVATION COUNTERS
                # ----------------------------------

                if identity_ok:
                    identity_verified += 1

                if attendance_ready:
                    live_verified += 1

                # ----------------------------------
                # SELECT DISPLAY COLOR
                # ----------------------------------

                if attendance_ready:
                    color = (0, 255, 0)

                elif liveness_status == "SPOOF":
                    color = (0, 0, 255)

                else:
                    color = (0, 255, 255)

                # ----------------------------------
                # DRAW FACE BOUNDING BOX
                # ----------------------------------

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                # ----------------------------------
                # DISPLAY STUDENT INFORMATION
                # ----------------------------------

                label = (
                    f"{student_name} | Track: {track_id}"
                )

                identity_label = (
                    f"Identity: "
                    f"{'VERIFIED' if identity_ok else 'VERIFYING'}"
                )

                liveness_label = (
                    f"Liveness: {liveness_status}"
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(20, y1 - 35)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    identity_label,
                    (x1, max(20, y1 - 18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    liveness_label,
                    (x1, min(y2 + 20, frame.shape[0] - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

                # ----------------------------------
                # PRINT SUCCESSFUL VERIFICATION
                # ----------------------------------

                if attendance_ready:
                    print(
                        f"Track {track_id}: "
                        f"{student_id} passed identity "
                        f"and liveness verification."
                    )

            # ----------------------------------
            # DISPLAY FRAME STATISTICS
            # ----------------------------------

            cv2.putText(
                frame,
                f"Faces: {len(detections)}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Frames: {total_frames}",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "Full Attendance Verification Pipeline",
                frame
            )

            # ----------------------------------
            # EXIT ON Q
            # ----------------------------------

            if cv2.waitKey(1) & 0xFF == ord("q"):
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

        if manager is not None:
            manager.close()

        if liveness_adapter is not None:
            liveness_adapter.close()

        if identity_verifier is not None:
            identity_verifier.reset_all()

        cv2.destroyAllWindows()

        # ----------------------------------
        # FINAL SUMMARY
        # ----------------------------------

        print("\nFULL PIPELINE TEST SUMMARY")

        print("Total frames:", total_frames)

        print("Total face detections:", total_detections)

        print(
            "Identity verified observations:",
            identity_verified
        )

        print(
            "Liveness eligible observations:",
            live_verified
        )

        print(
            "Duplicate identity warning observations:",
            duplicate_identity_warnings
        )

        print("Resources cleaned up.")


if __name__ == "__main__":
    main()
