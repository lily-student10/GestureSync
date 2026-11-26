import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Model and dataset paths
MODEL_PATH = "models/gesture_cnn_feature_final.keras"
DATA_DIR = "data/processed/ml_subject_features"

# Gesture labels
GESTURES = [
    "swipe_right",
    "swipe_left",
    "swipe_up",
    "swipe_down",
    "poke_right",
    "twist_clk"
]

# Load trained model
print("Loading GestureSync model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")
print("Input shape:", model.input_shape)

# Load test data
X_test = np.load(f"{DATA_DIR}/X_test.npy")
y_test = np.load(f"{DATA_DIR}/y_test.npy")

print("\nTest samples:", len(X_test))

# Predict gestures
print("\nPredicting gestures...")

probabilities = model.predict(X_test, verbose=0)
y_pred = np.argmax(probabilities, axis=1)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nTest Accuracy:", round(accuracy * 100, 2), "%")

# Classification report
print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        labels=list(range(len(GESTURES))),
        target_names=GESTURES,
        zero_division=0
    )
)

# Confusion matrix
print("\nConfusion Matrix:")
print("Rows = Actual gestures")
print("Columns = Predicted gestures\n")

matrix = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(len(GESTURES)))
)

print("Labels:", GESTURES)
print(matrix)

# Display incorrect predictions
print("\nMisclassified Samples:")

errors = 0

for i in range(len(y_test)):
    if y_test[i] != y_pred[i]:
        actual = GESTURES[int(y_test[i])]
        predicted = GESTURES[int(y_pred[i])]

        confidence = probabilities[i][y_pred[i]] * 100

        print(
            f"Sample {i + 1}: "
            f"Actual = {actual}, "
            f"Predicted = {predicted}, "
            f"Confidence = {confidence:.2f}%"
        )

        errors += 1

print(f"\nTotal incorrect predictions: {errors}")
print(f"Total correct predictions: {len(y_test) - errors}")

print("\nTesting completed!")