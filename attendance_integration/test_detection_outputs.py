import cv2
import math
from attendance_integration.detector_manager import DetectorManager

METHODS = ["haar", "mediapipe", "holistic", "yolo"]

REQUIRED_FIELDS = {
    "x1", "y1", "x2", "y2",
    "confidence", "track_id"
}

for method in METHODS:
    print(f"\n{'=' * 50}")
    print(f"VALIDATING: {method.upper()}")
    print("=" * 50)

    manager = None
    camera = None
    errors = []
    total_detections = 0
    frames_with_faces = 0
    track_ids = set()

    try:
        manager = DetectorManager(method=method)

        camera = cv2.VideoCapture(0)

        if not camera.isOpened():
            raise RuntimeError("Could not open webcam.")

        for frame_number in range(30):
            ret, frame = camera.read()

            if not ret:
                errors.append("Could not read webcam frame.")
                break

            height, width = frame.shape[:2]
            detections = manager.detect(frame)

            if not isinstance(detections, list):
                errors.append("Detection output is not a list.")
                break

            if detections:
                frames_with_faces += 1

            for index, detection in enumerate(detections):
                missing = REQUIRED_FIELDS - detection.keys()

                if missing:
                    errors.append(
                        f"Detection {index}: Missing fields {missing}"
                    )
                    continue

                coordinates = [
                    detection["x1"],
                    detection["y1"],
                    detection["x2"],
                    detection["y2"]
                ]

                if not all(
                    isinstance(value, (int, float))
                    and math.isfinite(value)
                    for value in coordinates
                ):
                    errors.append(
                        f"Detection {index}: Invalid coordinates."
                    )
                    continue

                x1, y1, x2, y2 = coordinates

                if not (0 <= x1 < x2 <= width):
                    errors.append(
                        f"Detection {index}: Invalid horizontal bounds."
                    )

                if not (0 <= y1 < y2 <= height):
                    errors.append(
                        f"Detection {index}: Invalid vertical bounds."
                    )

                confidence = detection["confidence"]

                if confidence is not None:
                    if (
                        not isinstance(confidence, (int, float))
                        or not math.isfinite(confidence)
                        or not 0 <= confidence <= 1
                    ):
                        errors.append(
                            f"Detection {index}: Invalid confidence."
                        )

                track_id = detection["track_id"]

                if track_id is not None:
                    track_ids.add(track_id)

                total_detections += 1

        print(f"Frames checked: 30")
        print(f"Frames with faces: {frames_with_faces}")
        print(f"Total detections: {total_detections}")
        print(f"Unique track IDs: {sorted(track_ids, key=str)}")

        if method == "holistic":
            metadata = manager.last_metadata

            print("\nHolistic metadata:")
            for key in [
                "face_count",
                "pose_count",
                "left_hand_count",
                "right_hand_count",
                "fps"
            ]:
                print(f"{key}: {metadata.get(key)}")

            expected = [
                "face_count",
                "pose_count",
                "left_hand_count",
                "right_hand_count"
            ]

            for key in expected:
                if key not in metadata:
                    errors.append(f"Missing Holistic metadata: {key}")

        if errors:
            print("\nVALIDATION ERRORS:")
            for error in errors:
                print("-", error)
            print("\nRESULT: FAILED")
        elif total_detections == 0:
            print("\nRESULT: INCONCLUSIVE - No faces detected.")
        else:
            print("\nRESULT: PASSED")

    except Exception as error:
        print(f"\nTEST ERROR: {error}")

    finally:
        if camera is not None:
            camera.release()

        if manager is not None:
            manager.close()

        cv2.destroyAllWindows()

print("\nALL DETECTOR VALIDATION TESTS COMPLETED.")
