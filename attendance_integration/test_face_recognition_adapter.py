
import cv2

from attendance_integration.detector_manager import DetectorManager
from attendance_integration.face_recognition_adapter import FaceRecognitionAdapter


def main():

    print("\nStarting YOLO + Face Recognition Test...")

    detector = None
    recognizer = None
    camera = None

    total_frames = 0
    frames_with_faces = 0
    total_detections = 0
    total_recognized = 0

    try:

        # 1. Initialize YOLO detector
        detector = DetectorManager(method="yolo")

        # 2. Initialize face recognition
        recognizer = FaceRecognitionAdapter()

        # 3. Open webcam
        camera = cv2.VideoCapture(0)

        if not camera.isOpened():
            print("ERROR: Cannot open webcam.")
            return

        print("\nCamera started successfully.")
        print("Keep your face visible for 10 seconds.")
        print("Press Q to quit.")

        while True:

            success, frame = camera.read()

            if not success:
                print("Unable to read webcam frame.")
                break

            total_frames += 1

            # 4. Detect faces
            detections = detector.detect(frame)

            # 5. Recognize detected faces
            recognition_results = recognizer.recognize(
                frame,
                detections
            )

            # 6. Update statistics
            if detections:
                frames_with_faces += 1

            total_detections += len(detections)

            recognized_count = sum(
                result["status"] == "RECOGNIZED"
                for result in recognition_results
            )

            total_recognized += recognized_count

            # Print periodic statistics
            if total_frames % 30 == 0:

                print(
                    f"Frames: {total_frames} | "
                    f"Faces detected: {len(detections)} | "
                    f"Recognized: {recognized_count}"
                )

            # 7. Display recognition results
            for result in recognition_results:

                bbox = result["bbox"]

                x1 = bbox["x1"]
                y1 = bbox["y1"]
                x2 = bbox["x2"]
                y2 = bbox["y2"]

                if result["status"] == "RECOGNIZED":

                    color = (0, 255, 0)

                    label = (
                        f'{result["student_name"]} '
                        f'({result["student_id"]})'
                    )

                else:

                    color = (0, 0, 255)
                    label = "UNKNOWN"

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2
                )

                if result["distance"] is not None:

                    distance_text = (
                        f'Distance: {result["distance"]:.3f}'
                    )

                    cv2.putText(
                        frame,
                        distance_text,
                        (x1, min(frame.shape[0] - 10, y2 + 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1
                    )

            # 8. Display face count
            cv2.putText(
                frame,
                f"Faces detected: {len(detections)}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

            cv2.imshow(
                "YOLO + Face Recognition Test",
                frame
            )

            # 9. Quit using Q
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                print("\nTest stopped by user.")
                break

    except Exception as error:

        print(f"\nTEST ERROR: {error}")
        raise

    finally:

        if camera is not None:
            camera.release()

        if detector is not None:
            detector.close()

        cv2.destroyAllWindows()

        # 10. Final statistics
        print("\n========== TEST SUMMARY ==========")
        print(f"Total frames processed: {total_frames}")
        print(f"Frames containing faces: {frames_with_faces}")
        print(f"Total face detections: {total_detections}")
        print(f"Total recognized results: {total_recognized}")

        if total_detections > 0:
            print(
                "Recognition rate: "
                f"{(total_recognized / total_detections) * 100:.2f}%"
            )
        else:
            print("Recognition rate: Not available")

        print("==================================")
        print("Resources cleaned up.")


if __name__ == "__main__":
    main()
