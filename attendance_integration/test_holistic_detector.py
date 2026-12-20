import cv2
from detectors.holistic_detector import MediaPipeHolisticDetector

detector = MediaPipeHolisticDetector()
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open webcam!")
    detector.close()
    exit()

print("MediaPipe Holistic webcam test started.")
print("Press ESC to exit.")

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Frame capture failed!")
            break

        frame = cv2.flip(frame, 1)

        data = detector.detect(frame)
        detector.draw(frame, data)

        cv2.putText(frame, f"Faces: {data['face_count']}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
        cv2.putText(frame, f"Hands: {data['left_hand_count'] + data['right_hand_count']}", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Body Pose: {data['pose_count']}", (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, f"FPS: {data['fps']:.1f}", (20, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("MediaPipe Holistic Test", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

finally:
    cap.release()
    detector.close()
    cv2.destroyAllWindows()
    print("Webcam released successfully.")
