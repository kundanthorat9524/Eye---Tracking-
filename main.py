
import cv2
import time
from tracker import EyeTracker

def main():
    # Use DirectShow backend on Windows — opens faster and more reliably
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    # Check if the webcam is opened correctly
    if not cap.isOpened():
        print("Error: Could not open webcam. Check it is not in use by another app.")
        return

    # Warm-up: discard the first few frames so the camera sensor can stabilise
    print("Camera warming up...")
    for _ in range(10):
        cap.read()
    print("Camera ready.")

    # Initialize our EyeTracking module
    # smoothing_frames controls how 'heavy' the moving average filter is. 
    # Higher = smoother but more lag. Lower = more responsive but more jitter.
    tracker = EyeTracker(smoothing_frames=6)
    
    print("Starting Eye Tracker... Press 'q' to quit.")
    
    # Used for FPS tracking
    prev_time = 0
    failed_frames = 0          # consecutive failed reads counter
    MAX_FAILED = 30            # give up after 30 consecutive failures

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                failed_frames += 1
                print(f"Warning: Bad frame ({failed_frames}/{MAX_FAILED}), retrying...")
                if failed_frames >= MAX_FAILED:
                    print("Too many failed reads. Exiting.")
                    break
                continue   # skip this frame, try again
            failed_frames = 0  # reset counter on a good frame

            # Flip the frame horizontally for a more intuitive selfie-view
            frame = cv2.flip(frame, 1)

            # Process the frame to get tracking data and the annotated frame
            annotated_frame, tracking_data = tracker.process_frame(frame)

            # Calculate and Display FPS
            current_time = time.time()
            fps = 1 / (current_time - prev_time) if (current_time - prev_time) > 0 else 0
            prev_time = current_time

            cv2.putText(annotated_frame, f'FPS: {int(fps)}', (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

            # Display text info for tracking data
            if tracking_data['face_detected']:
                cv2.putText(annotated_frame, 'Face: Detected', (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                if tracking_data['left_iris'] is not None and tracking_data['right_iris'] is not None:
                    cv2.putText(annotated_frame, f'L Iris: {tracking_data["left_iris"]}', (10, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
                    cv2.putText(annotated_frame, f'R Iris: {tracking_data["right_iris"]}', (10, 130),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
            else:
                cv2.putText(annotated_frame, 'Face: Not Detected', (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Show the frame
            cv2.imshow('Advanced Eye Tracker', annotated_frame)

            # Break the loop if 'q' is pressed
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        # Guarantee cleanup even if an exception occurs
        cap.release()
        cv2.destroyAllWindows()
        tracker.release()

if __name__ == '__main__':
    main()
