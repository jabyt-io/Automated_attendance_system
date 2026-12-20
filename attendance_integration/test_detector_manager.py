from attendance_integration.detector_manager import DetectorManager

methods = ["haar", "mediapipe", "holistic", "yolo"]

manager = None

try:
    for method in methods:
        print(f"\nTesting detector: {method}")

        if manager is None:
            manager = DetectorManager(method=method)
        else:
            manager.select_detector(method)

        print(f"Active detector: {manager.method}")
        print("Initialization successful.")

finally:
    if manager is not None:
        manager.close()

print("\nALL FOUR DETECTORS INITIALIZED SUCCESSFULLY.")
