import cv2
import mediapipe as mp
import numpy as np
import joblib
import time
from collections import deque

MODEL_FILE = "asl_model.pkl"

def normalize_landmarks(landmarks):
    """Normalize landmarks for robustness to position."""
    landmarks = landmarks.reshape(21, 3)
    
    # Center at wrist (landmark 0)
    wrist = landmarks[0]
    landmarks -= wrist
    
    return landmarks.flatten()

def extract_landmarks(hand_landmarks):
    coords = []
    for lm in hand_landmarks.landmark:
        coords.extend([lm.x, lm.y, lm.z])
    return np.array(coords, dtype=np.float32).reshape(1, -1)

def main():
    # Load model
    try:
        clf, class_names = joblib.load(MODEL_FILE)
    except FileNotFoundError:
        print("Model file not found. Please train the model first.")
        return

    # Initialize MediaPipe Hands
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False, 
        max_num_hands=1, 
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    mp_drawing = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam. Trying other camera indices...")
        
        # Try other camera indices
        for i in range(1, 5):
            print(f"Trying camera index {i}...")
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                print(f"Successfully opened camera at index {i}")
                break
        else:
            print("Error: No camera found. Please check camera connection.")
            return
    
    print("Camera opened successfully. Press 'q' to quit the application.")
    print("Controls:")
    print("- Make ASL signs and hold for 3 seconds to add text")
    print("- Press 'c' to clear text")
    print("- Press 'q' to quit")
    
    # Give camera time to initialize
    time.sleep(1)
    
    # Create window and position it
    cv2.namedWindow("ASL Prediction", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("ASL Prediction", 800, 600)
    cv2.moveWindow("ASL Prediction", 100, 100)
    
    print("Video window should now be visible...")

    # Prediction stability tracking
    prediction_history = deque(maxlen=90)  # 3 seconds at 30fps
    stable_prediction = None
    stable_start_time = None
    current_text = ""
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                # Predict
                landmarks = extract_landmarks(hand_landmarks)
                landmarks = normalize_landmarks(landmarks.flatten())
                pred_id = clf.predict(landmarks.reshape(1, -1))[0]
                pred_class = class_names[pred_id]
                confidence = np.max(clf.predict_proba(landmarks.reshape(1, -1)))
                
                # Track prediction stability
                current_time = time.time()
                prediction_history.append((pred_class, current_time))
                
                # Check if we have a stable prediction for 3+ seconds
                if len(prediction_history) >= 90:  # 3 seconds at 30fps
                    recent_predictions = [p[0] for p in list(prediction_history)[-90:]]
                    if all(p == recent_predictions[0] for p in recent_predictions):
                        if stable_prediction != recent_predictions[0]:
                            stable_prediction = recent_predictions[0]
                            stable_start_time = current_time
                        elif current_time - stable_start_time >= 3.0:
                            # Handle special predictions
                            if pred_class.lower() == 'delete':
                                if current_text:
                                    current_text = current_text[:-1]
                                    print(f"Deleted last character. Current text: '{current_text}'")
                            elif pred_class.lower() == 'space':
                                current_text += ' '
                                print(f"Added space. Current text: '{current_text}'")
                            else:
                                current_text += pred_class
                                print(f"Added '{pred_class}'. Current text: '{current_text}'")
                            
                            stable_prediction = None
                            prediction_history.clear()
                    else:
                        stable_prediction = None
                        stable_start_time = None
                
                # Display prediction
                cv2.putText(frame, f"Prediction: {pred_class} ({confidence:.2f})",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                # Display stability status
                if stable_prediction:
                    cv2.putText(frame, f"Stable: {stable_prediction} ({current_time - stable_start_time:.1f}s)",
                                (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        else:
            cv2.putText(frame, "No hand detected", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            stable_prediction = None
            stable_start_time = None

        # Display current text on video overlay
        # Background for text
        text_bg_height = 60
        cv2.rectangle(frame, (0, frame.shape[0] - text_bg_height), 
                     (frame.shape[1], frame.shape[0]), (0, 0, 0), -1)
        
        # Display current text
        if current_text:
            # Wrap text if too long
            max_chars_per_line = 50
            if len(current_text) > max_chars_per_line:
                lines = [current_text[i:i+max_chars_per_line] 
                        for i in range(0, len(current_text), max_chars_per_line)]
                for i, line in enumerate(lines):
                    y_pos = frame.shape[0] - 40 + (i * 25)
                    cv2.putText(frame, line, (10, y_pos), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            else:
                cv2.putText(frame, current_text, (10, frame.shape[0] - 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        else:
            cv2.putText(frame, "Type something...", (10, frame.shape[0] - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

        # Instructions
        cv2.putText(frame, "Hold sign for 3 seconds to add", (10, frame.shape[0] - 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        cv2.putText(frame, "Press 'c' to clear, 'q' to quit", (10, frame.shape[0] - 100), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

        cv2.imshow("ASL Prediction", frame)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            current_text = ""
            print("Text cleared")

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print(f"Final text: '{current_text}'")

if __name__ == "__main__":
    main()