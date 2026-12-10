
import cv2
import face_recognition

from liveness_detection import LivenessDetector, LivenessVote


def main():

    # Initialize liveness detector
    detector = LivenessDetector()

    # Initialize voting system
    vote = LivenessVote()

    # Open webcam
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Could not open webcam.")
        return

    print("=" * 60)
    print("LIVENESS WEBCAM TEST STARTED")
    print("=" * 60)
    print("Show your face to the camera.")
    print("Press Q to exit.")
    print("=" * 60)

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("Could not read webcam frame.")
                break

            # Convert BGR to RGB for face recognition
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # Detect faces
            locations = face_recognition.face_locations(
                rgb_frame,
                number_of_times_to_upsample=1,
                model="hog"
            )

            if len(locations) == 1:

                top, right, bottom, left = locations[0]

                # Convert face coordinates to x1,y1,x2,y2
                bbox = (
                    left,
                    top,
                    right,
                    bottom
                )

                # Get liveness prediction
                prediction = detector.predict(
                    frame,
                    bbox
                )

                # Print detailed prediction in terminal
                print(
                    f"Status: {prediction['status']} | "
                    f"Class: {prediction['predicted_class']} | "
                    f"Probabilities: {prediction['class_probabilities']} | "
                    f"Live: {prediction['live_score']:.4f} | "
                    f"Spoof: {prediction['spoof_score']:.4f}"
                )

                # Update multi-frame voting
                final_status = vote.update(
                    prediction
                )

                # Select bounding box color
                if final_status == "REAL":
                    color = (0, 255, 0)

                elif final_status == "SPOOF":
                    color = (0, 0, 255)

                else:
                    color = (0, 255, 255)

                # Draw face rectangle
                cv2.rectangle(
                    frame,
                    (left, top),
                    (right, bottom),
                    color,
                    2
                )

                # Display prediction
                text = (
                    f"{final_status} | "
                    f"{prediction['confidence']:.2f}"
                )

                cv2.putText(
                    frame,
                    text,
                    (left, max(25, top - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2
                )

                # Display class probabilities
                probabilities = prediction[
                    "class_probabilities"
                ]

                if probabilities is not None:

                    labels = [
                        "Class 0",
                        "Class 1",
                        "Class 2"
                    ]

                    for index, label in enumerate(labels):

                        cv2.putText(
                            frame,
                            f"{label}: {probabilities[index]:.3f}",
                            (20, 35 + index * 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (255, 255, 255),
                            2
                        )

                cv2.putText(
                    frame,
                    f"Voting: {final_status}",
                    (20, 145),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

            else:

                # Reset voting when no single face is present
                vote.reset()

                if len(locations) == 0:
                    message = "NO FACE DETECTED"
                else:
                    message = "TEST ONE PERSON AT A TIME"

                cv2.putText(
                    frame,
                    message,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

            # Display webcam
            cv2.imshow(
                "Attendance System - Liveness Test",
                frame
            )

            # Exit on Q
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("\nLiveness test interrupted.")

    finally:

        camera.release()
        cv2.destroyAllWindows()

        print("\nWebcam closed.")
        print("Liveness test completed.")


if __name__ == "__main__":
    main()
