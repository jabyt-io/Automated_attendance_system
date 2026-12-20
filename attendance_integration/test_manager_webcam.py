import cv2
from attendance_integration.detector_manager import DetectorManager

methods = ["haar", "mediapipe", "holistic", "yolo"]

for method in methods:
    print(f"\nTesting {method.upper()} detector")

    manager = None
    camera = None

    try:
        manager = DetectorManager(method=method)
        camera = cv2.VideoCapture(0)

        if not camera.isOpened():
            raise RuntimeError("Could not open webcam.")

        print("Press Q to test the next detector.")

        while True:
            ret, frame = camera.read()

            if not ret:
                print("Could not read webcam frame.")
                break

            detections = manager.detect(frame)

            if method == "holistic":
                metadata = manager.last_metadata
                frame = manager.detector.draw(
                    frame,
                    {
                        "detections": detections,
                        **metadata
                    }
                )
                cv2.putText(
                    frame,
                    f"Faces: {metadata.get('face_count', 0)}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )
            else:
                for detection in detections:
                    x1 = int(detection["x1"])
                    y1 = int(detection["y1"])
                    x2 = int(detection["x2"])
                    y2 = int(detection["y2"])

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

            cv2.putText(
                frame,
                f"Detector: {method.upper()} | Faces: {len(detections)}",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.imshow("Detector Manager Integration Test", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except Exception as error:
        print(f"ERROR in {method}: {error}")

    finally:
        if camera is not None:
            camera.release()

        if manager is not None:
            manager.close()

        cv2.destroyAllWindows()

print("\nDetector Manager webcam testing completed.")
