import cv2
import mediapipe as mp
from pathlib import Path
import time

# ============================================
# 1. MODEL PATH
# ============================================

MODEL_PATH = Path(__file__).parent / "holistic_landmarker.task"

if not MODEL_PATH.exists() or MODEL_PATH.stat().st_size == 0:
    print("Holistic model missing or empty!")
    exit()


# ============================================
# 2. MEDIAPIPE INITIALIZATION
# ============================================

BaseOptions = mp.tasks.BaseOptions
HolisticLandmarker = mp.tasks.vision.HolisticLandmarker
HolisticOptions = mp.tasks.vision.HolisticLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HolisticOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=RunningMode.VIDEO
)


# ============================================
# 3. BODY CONNECTIONS
# ============================================

POSE_CONNECTIONS = [
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28),
    (27, 29), (29, 31),
    (28, 30), (30, 32)
]


# ============================================
# 4. HAND CONNECTIONS
# ============================================

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17), (0, 17)
]


# ============================================
# 5. LANDMARK NORMALIZATION
# ============================================

def normalize_landmarks(landmarks):

    if landmarks is None:
        return []

    # Landmark container
    if hasattr(landmarks, "landmark"):
        landmarks = landmarks.landmark

    try:
        landmarks = list(landmarks)
    except TypeError:
        return []

    if len(landmarks) == 0:
        return []

    # If nested list, use first detected person
    if not hasattr(landmarks[0], "x"):

        try:
            landmarks = list(landmarks[0])
        except (TypeError, IndexError):
            return []

    return landmarks


# ============================================
# 6. LANDMARK TO PIXEL
# ============================================

def landmark_to_pixel(landmark, width, height):

    x = int(landmark.x * width)
    y = int(landmark.y * height)

    x = max(0, min(width - 1, x))
    y = max(0, min(height - 1, y))

    return x, y


# ============================================
# 7. DRAW LANDMARKS
# ============================================

def draw_landmarks(frame, landmarks, connections, color):

    landmarks = normalize_landmarks(landmarks)

    if not landmarks:
        return

    height, width = frame.shape[:2]

    points = [
        landmark_to_pixel(lm, width, height)
        for lm in landmarks
    ]

    # Draw connections
    for start, end in connections:

        if start < len(points) and end < len(points):

            cv2.line(
                frame,
                points[start],
                points[end],
                color,
                2
            )

    # Draw landmark points
    for point in points:

        cv2.circle(
            frame,
            point,
            3,
            (0, 0, 255),
            -1
        )


# ============================================
# 8. DRAW FACE
# ============================================

def draw_face(frame, face_landmarks):

    faces = normalize_landmarks(face_landmarks)

    if not faces:
        return 0

    height, width = frame.shape[:2]

    for landmark in faces:

        x, y = landmark_to_pixel(
            landmark,
            width,
            height
        )

        cv2.circle(
            frame,
            (x, y),
            1,
            (255, 0, 255),
            -1
        )

    return 1


# ============================================
# 9. OPEN WEBCAM
# ============================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("Cannot open webcam!")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

previous_timestamp = 0
previous_time = time.perf_counter()
fps = 0


# ============================================
# 10. START HOLISTIC
# ============================================

with HolisticLandmarker.create_from_options(options) as holistic:

    print("==================================")
    print("MediaPipe Holistic Started")
    print("Face + Hands + Body Pose")
    print("Press ESC to exit")
    print("==================================")

    while True:

        ret, frame = cap.read()

        if not ret:

            print("Frame capture failed!")
            break

        # Mirror camera
        frame = cv2.flip(frame, 1)

        height, width = frame.shape[:2]

        # Convert BGR to RGB
        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # MediaPipe image
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        # Timestamp
        timestamp_ms = int(time.perf_counter() * 1000)

        timestamp_ms = max(
            timestamp_ms,
            previous_timestamp + 1
        )

        previous_timestamp = timestamp_ms

        # Detect
        result = holistic.detect_for_video(
            mp_image,
            timestamp_ms
        )


        # ======================================
        # 11. FACE
        # ======================================

        face_count = draw_face(
            frame,
            result.face_landmarks
        )


        # ======================================
        # 12. BODY POSE
        # ======================================

        pose_landmarks = normalize_landmarks(
            result.pose_landmarks
        )

        pose_count = 1 if pose_landmarks else 0

        if pose_landmarks:

            draw_landmarks(
                frame,
                pose_landmarks,
                POSE_CONNECTIONS,
                (0, 255, 255)
            )


        # ======================================
        # 13. LEFT HAND
        # ======================================

        left_hand_landmarks = normalize_landmarks(
            result.left_hand_landmarks
        )

        left_hand_count = (
            1 if left_hand_landmarks else 0
        )

        if left_hand_landmarks:

            draw_landmarks(
                frame,
                left_hand_landmarks,
                HAND_CONNECTIONS,
                (0, 255, 0)
            )


        # ======================================
        # 14. RIGHT HAND
        # ======================================

        right_hand_landmarks = normalize_landmarks(
            result.right_hand_landmarks
        )

        right_hand_count = (
            1 if right_hand_landmarks else 0
        )

        if right_hand_landmarks:

            draw_landmarks(
                frame,
                right_hand_landmarks,
                HAND_CONNECTIONS,
                (255, 0, 0)
            )


        # ======================================
        # 15. COUNTS
        # ======================================

        total_hands = (
            left_hand_count + right_hand_count
        )

        cv2.putText(
            frame,
            f"Faces: {face_count}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 255),
            2
        )

        cv2.putText(
            frame,
            f"Hands: {total_hands}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Body Pose: {pose_count}",
            (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )


        # ======================================
        # 16. FPS
        # ======================================

        current_time = time.perf_counter()

        frame_time = current_time - previous_time

        previous_time = current_time

        if frame_time > 0:

            current_fps = 1.0 / frame_time

            if fps == 0:

                fps = current_fps

            else:

                fps = (
                    0.9 * fps +
                    0.1 * current_fps
                )

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (20, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )


        # ======================================
        # 17. DISPLAY
        # ======================================

        cv2.imshow(
            "MediaPipe Holistic - Face Hands Pose",
            frame
        )

        # ESC to exit
        if cv2.waitKey(1) & 0xFF == 27:
            break


# ============================================
# 18. CLEANUP
# ============================================

cap.release()
cv2.destroyAllWindows()

print("MediaPipe Holistic stopped.")