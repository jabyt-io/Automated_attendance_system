
import cv2

from face_detector import FaceDetector


def main():
    detector = FaceDetector()

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Webcam not available.")
        return

    window_name = "YOLO Face Tracking"

    print("Webcam opened successfully.")
    print("Press Q or ESC to exit, or click the X button.")

    try:
        while True:

            success, frame = camera.read()

            if not success:
                print("Frame capture failed.")
                break

            detections = detector.detect(frame)

            for face in detections:

                x1 = face["x1"]
                y1 = face["y1"]
                x2 = face["x2"]
                y2 = face["y2"]

                track_id = face["track_id"]
                confidence = face["confidence"]

                label = f"ID: {track_id} | {confidence:.2f}"

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

            cv2.putText(
                frame,
                f"Faces detected: {len(detections)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            # Display webcam window
            cv2.imshow(window_name, frame)

            # Check keyboard input
            key = cv2.waitKey(10) & 0xFF

            if key == ord("q") or key == 27:
                print("Closing webcam...")
                break

            # Check whether the user clicked the X button
            if cv2.getWindowProperty(
                window_name,
                cv2.WND_PROP_VISIBLE
            ) < 1:
                print("Webcam window closed.")
                break

    except KeyboardInterrupt:
        print("\nWebcam interrupted by user.")

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Webcam released successfully.")


if __name__ == "__main__":
    main()
