
import cv2

from attendance_integration.detector_manager import DetectorManager
from attendance_integration.face_recognition_adapter import FaceRecognitionAdapter
from attendance_integration.track_verifier import TrackVerifier


def main():

    print("\n========== FACE RECOGNITION + TRACK VERIFICATION ==========\n")

    detector = None
    camera = None

    total_frames = 0
    frames_with_faces = 0
    total_detections = 0
    total_recognized = 0
    total_verified = 0

    try:

        # ==========================================
        # 1. INITIALIZE FACE DETECTOR
        # ==========================================

        detector = DetectorManager(method="yolo")

        print("Active detector: YOLO")

        # ==========================================
        # 2. INITIALIZE FACE RECOGNITION
        # ==========================================

        recognizer = FaceRecognitionAdapter()

        # ==========================================
        # 3. INITIALIZE TRACK VERIFIER
        # ==========================================

        verifier = TrackVerifier(
            required_matches=5,
            window_size=7,
            stale_timeout=2.0
        )

        print("Track verifier initialized.")

        # ==========================================
        # 4. OPEN WEBCAM
        # ==========================================

        camera = cv2.VideoCapture(0)

        if not camera.isOpened():
            raise RuntimeError("Unable to open webcam.")

        print("Camera started successfully.")
        print("Press Q to quit.")

        # ==========================================
        # 5. PROCESS VIDEO FRAMES
        # ==========================================

        while True:

            success, frame = camera.read()

            if not success:
                print("Unable to read webcam frame.")
                break

            total_frames += 1

            # --------------------------------------
            # FACE DETECTION
            # --------------------------------------

            detections = detector.detect(frame)

            total_detections += len(detections)

            if detections:
                frames_with_faces += 1

            # --------------------------------------
            # FACE RECOGNITION
            # --------------------------------------

            recognition_results = recognizer.recognize(
                frame,
                detections
            )

            verified_tracks = set()

            # --------------------------------------
            # TRACK VERIFICATION
            # --------------------------------------

            for result in recognition_results:

                track_id = result["track_id"]
                student_id = result["student_id"]
                student_name = result["student_name"]
                bbox = result["bbox"]
                distance = result["distance"]

                if student_id is not None:
                    total_recognized += 1

                verified_id = verifier.update(
                    track_id,
                    student_id
                )

                # ----------------------------------
                # BOUNDING BOX COORDINATES
                # ----------------------------------

                x1 = bbox["x1"]
                y1 = bbox["y1"]
                x2 = bbox["x2"]
                y2 = bbox["y2"]

                # ----------------------------------
                # DETERMINE RECOGNITION STATUS
                # ----------------------------------

                if verified_id is not None:

                    verified_tracks.add(track_id)

                    total_verified += 1

                    color = (0, 255, 0)

                    status = "VERIFIED"

                elif student_id is not None:

                    color = (0, 165, 255)

                    status = "VERIFYING"

                else:

                    color = (0, 0, 255)

                    status = "UNKNOWN"

                # ----------------------------------
                # DRAW FACE RECTANGLE
                # ----------------------------------

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                # ----------------------------------
                # DISPLAY STUDENT NAME
                # ----------------------------------

                if student_id is not None:

                    name_text = f"{status}: {student_name}"

                else:

                    name_text = "UNKNOWN STUDENT"

                name_y = max(y1 - 30, 25)

                cv2.putText(
                    frame,
                    name_text,
                    (x1, name_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2
                )

                # ----------------------------------
                # DISPLAY USN
                # ----------------------------------

                if student_id is not None:

                    usn_text = f"USN: {student_id}"

                    usn_y = min(
                        y2 + 25,
                        frame.shape[0] - 10
                    )

                    cv2.putText(
                        frame,
                        usn_text,
                        (x1, usn_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        color,
                        2
                    )

                # ----------------------------------
                # DISPLAY RECOGNITION DISTANCE
                # ----------------------------------

                if distance is not None:

                    distance_text = f"Distance: {distance:.3f}"

                    cv2.putText(
                        frame,
                        distance_text,
                        (x1, min(y2 + 45, frame.shape[0] - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        color,
                        1
                    )

            # --------------------------------------
            # CLEAN UP DISAPPEARED TRACKS
            # --------------------------------------

            verifier.cleanup_stale_tracks()

            # ======================================
            # 6. DISPLAY FRAME INFORMATION
            # ======================================

            cv2.putText(
                frame,
                f"Faces: {len(detections)}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Verified tracks: {len(verified_tracks)}",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # --------------------------------------
            # SHOW WEBCAM
            # --------------------------------------

            cv2.imshow(
                "Face Recognition + Track Verification",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):

                print("Test stopped by user.")

                break

    except Exception as error:

        print("\nERROR:", error)

        raise

    finally:

        # ==========================================
        # 7. RELEASE RESOURCES
        # ==========================================

        if camera is not None:
            camera.release()

        if detector is not None:
            detector.close()

        cv2.destroyAllWindows()

        # ==========================================
        # 8. TEST SUMMARY
        # ==========================================

        print("\n========== TEST SUMMARY ==========")

        print("Total frames processed:", total_frames)

        print("Frames containing faces:", frames_with_faces)

        print("Total face detections:", total_detections)

        print("Recognized results:", total_recognized)

        print("Verified track observations:", total_verified)

        print("\nResources cleaned up.")


if __name__ == "__main__":
    main()
