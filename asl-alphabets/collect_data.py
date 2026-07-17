import cv2
import mediapipe as mp
import numpy as np
import os
import sys

# ===== CONFIGURATION =====
DATASET_ROOT = "alphabet_dataset"
CLASSES = [chr(i) for i in range(ord('A'), ord('Z')+1)] + ['space', 'delete']
SAMPLES_PER_CLASS = 100

# ===== INITIALIZE MEDIAPIPE =====
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# ===== HELPER FUNCTIONS =====
def get_current_count(class_name):
    """Return number of existing samples for the given class."""
    folder = os.path.join(DATASET_ROOT, class_name)
    if not os.path.exists(folder):
        return 0
    return len([f for f in os.listdir(folder) if f.endswith('.npy')])

def save_landmarks(class_name, landmarks):
    """Save 21 hand landmarks (x,y,z) as a 63-dim numpy array."""
    folder = os.path.join(DATASET_ROOT, class_name)
    os.makedirs(folder, exist_ok=True)
    count = get_current_count(class_name) + 1
    filename = os.path.join(folder, f"sample_{count:03d}.npy")
    np.save(filename, landmarks)
    print(f"[SAVED] {class_name}: sample {count:03d}")

def delete_last(class_name):
    """Delete the most recent sample for the given class."""
    folder = os.path.join(DATASET_ROOT, class_name)
    if not os.path.exists(folder):
        return False
    files = sorted([f for f in os.listdir(folder) if f.endswith('.npy')])
    if not files:
        return False
    last_file = files[-1]
    os.remove(os.path.join(folder, last_file))
    print(f"[DELETED] {class_name}: {last_file}")
    return True

def extract_landmarks(hand_landmarks):
    """Flatten hand landmarks into a 1D numpy array."""
    coords = []
    for lm in hand_landmarks.landmark:
        coords.extend([lm.x, lm.y, lm.z])
    return np.array(coords, dtype=np.float32)

# ===== MAIN LOOP =====
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        sys.exit(1)

    current_class = "A"   # default starting class
    print(f"Starting with class: {current_class}")
    print("Press 'c' to change class, SPACE to save, BACKSPACE to delete last, 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        # Flip horizontally for mirror view
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        # Draw landmarks if hand is detected
        hand_detected = False
        if result.multi_hand_landmarks:
            hand_detected = True
            for hand_landmarks in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Display current class and count
        count = get_current_count(current_class)
        status_color = (0, 255, 0) if count < SAMPLES_PER_CLASS else (0, 0, 255)
        cv2.putText(frame, f"Class: {current_class}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
        cv2.putText(frame, f"Captured: {count}/{SAMPLES_PER_CLASS}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if not hand_detected:
            cv2.putText(frame, "No hand detected", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        cv2.imshow("ASL Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF

        # Quit
        if key == ord('q'):
            break

        # Change class
        elif key == ord('c'):
            new_class = input("Enter class name (A-Z, space, delete): ").strip()
            if new_class in CLASSES:
                current_class = new_class
                print(f"Switched to class: {current_class}")
            else:
                print("Invalid class name. Try again.")

        # Save sample (SPACE key)
        elif key == 32:   # SPACE
            if not hand_detected:
                print("No hand detected. Cannot save.")
                continue
            # Use first detected hand
            hand_landmarks = result.multi_hand_landmarks[0]
            landmarks = extract_landmarks(hand_landmarks)
            if get_current_count(current_class) < SAMPLES_PER_CLASS:
                save_landmarks(current_class, landmarks)
            else:
                print(f"Maximum samples ({SAMPLES_PER_CLASS}) reached for class {current_class}.")

        # Delete last sample (BACKSPACE)
        elif key == 8:    # BACKSPACE
            if delete_last(current_class):
                pass
            else:
                print("No samples to delete for this class.")

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

if __name__ == "__main__":
    main()