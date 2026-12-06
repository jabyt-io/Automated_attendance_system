import cv2
import mediapipe as mp
from pathlib import Path

# Model file path
MODEL_PATH = Path(__file__).parent / "blaze_face_short_range.tflite"

# Check whether model exists
if not MODEL_PATH.exists():
    print("Error: MediaPipe model file not found!")
    exit()

# MediaPipe Face Detector
BaseOptions = mp.tasks.BaseOptions
FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceDetectorOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=VisionRunningMode.VIDEO,
    min_detection_confidence=0.5
)

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot open webcam")
    exit()

previous_timestamp = 0

# Create face detector
with FaceDetector.create_from_options(options) as detector:

    print("MediaPipe Face Detection Started")
    print("Press ESC to exit")

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Failed to capture frame")
            break

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Convert frame into MediaPipe image
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Generate timestamp
        timestamp_ms = int(
            cv2.getTickCount() / cv2.getTickFrequency() * 1000
        )

        # Ensure timestamp always increases
        timestamp_ms = max(timestamp_ms, previous_timestamp + 1)
        previous_timestamp = timestamp_ms

        # Detect faces
        results = detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        face_count = len(results.detections)

        # Draw bounding boxes
        for detection in results.detections:

            bbox = detection.bounding_box

            x = bbox.origin_x
            y = bbox.origin_y
            w = bbox.width
            h = bbox.height

            # Keep coordinates inside frame
            x = max(0, x)
            y = max(0, y)

            x2 = min(frame.shape[1], x + w)
            y2 = min(frame.shape[0], y + h)

            # Confidence score
            confidence = detection.categories[0].score

            # Draw facial keypoints
            for keypoint in detection.keypoints:

                point_x = int(keypoint.x * frame.shape[1])
                point_y = int(keypoint.y * frame.shape[0])

                cv2.circle(
                 frame,
                (point_x, point_y),
                 4,
                (0, 0, 255),
                 -1
                )

            # Draw rectangle
            cv2.rectangle(
                frame,
                (x, y),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Display confidence
            label = f"Face: {confidence:.2f}"

            cv2.putText(
                frame,
                label,
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        # Display face count
        cv2.putText(
            frame,
            f"Faces Detected: {face_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        # Display output
        cv2.imshow("MediaPipe Face Detection", frame)

        # Press ESC to exit
        if cv2.waitKey(1) & 0xFF == 27:
            break

# Release webcam
cap.release()
cv2.destroyAllWindows()

print("Face detection stopped.")