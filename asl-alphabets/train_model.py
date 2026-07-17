import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

DATASET_ROOT = "alphabet_dataset"
MODEL_FILE = "asl_model.pkl"

def normalize_landmarks(landmarks):
    """Normalize landmarks for robustness to position."""
    landmarks = landmarks.reshape(21, 3)
    
    # Center at wrist (landmark 0)
    wrist = landmarks[0]
    landmarks -= wrist
    
    return landmarks.flatten()

def load_data():
    X = []
    y = []
    classes = sorted(os.listdir(DATASET_ROOT))
    for label, class_name in enumerate(classes):
        class_folder = os.path.join(DATASET_ROOT, class_name)
        if not os.path.isdir(class_folder):
            continue
        for file in os.listdir(class_folder):
            if file.endswith('.npy'):
                filepath = os.path.join(class_folder, file)
                landmarks = np.load(filepath)
                landmarks = normalize_landmarks(landmarks)
                X.append(landmarks)
                y.append(label)
    return np.array(X), np.array(y), classes

def main():
    print("Loading data...")
    X, y, class_names = load_data()
    print(f"Total samples: {len(X)}, Features: {X.shape[1] if X.ndim > 1 else 0}")
    print(f"Classes: {class_names}")

    if len(X) == 0:
        print("No data found. Please collect data first.")
        return

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train Random Forest (CPU friendly)
    print("\nTraining Random Forest classifier...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))

    # Save model
    joblib.dump((clf, class_names), MODEL_FILE)
    print(f"\nModel saved to {MODEL_FILE}")

if __name__ == "__main__":
    main()