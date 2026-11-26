import os
import numpy as np
import tensorflow as tf

from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv1D,
    MaxPooling1D,
    GlobalAveragePooling1D,
    Dense,
    Dropout
)

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint
)

from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# CONFIG
# ============================================================

DATA_DIR = "data/processed/ml_subject_features"
MODEL_DIR = "models"

EPOCHS = 50
BATCH_SIZE = 32

GESTURES = [
    "swipe_right",
    "swipe_left",
    "swipe_up",
    "swipe_down",
    "poke_right",
    "twist_clk"
]


# ============================================================
# START
# ============================================================

print("=" * 70)
print("6DMG SUBJECT-INDEPENDENT FEATURE CNN TRAINING")
print("=" * 70)


# ============================================================
# LOAD DATA
# ============================================================

X_train = np.load(
    f"{DATA_DIR}/X_train.npy"
)

y_train = np.load(
    f"{DATA_DIR}/y_train.npy"
)

X_val = np.load(
    f"{DATA_DIR}/X_val.npy"
)

y_val = np.load(
    f"{DATA_DIR}/y_val.npy"
)

X_test = np.load(
    f"{DATA_DIR}/X_test.npy"
)

y_test = np.load(
    f"{DATA_DIR}/y_test.npy"
)


print("\nDataset shapes:")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_val  :", X_val.shape)
print("y_val  :", y_val.shape)

print("X_test :", X_test.shape)
print("y_test :", y_test.shape)


# ============================================================
# CLASS WEIGHTS
# ============================================================

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(c): float(w)
    for c, w in zip(classes, weights)
}


print("\n" + "-" * 70)
print("CLASS WEIGHTS")
print("-" * 70)

for index, gesture in enumerate(GESTURES):

    print(
        f"{gesture:15s}: "
        f"{class_weights[index]:.4f}"
    )


# ============================================================
# BUILD MODEL
# ============================================================

model = Sequential([
    
    Input(shape=(60, 8)),

    Conv1D(
        filters=32,
        kernel_size=5,
        activation="relu"
    ),

    MaxPooling1D(
        pool_size=2
    ),

    Conv1D(
        filters=64,
        kernel_size=5,
        activation="relu"
    ),

    MaxPooling1D(
        pool_size=2
    ),

    Conv1D(
        filters=64,
        kernel_size=3,
        activation="relu"
    ),

    GlobalAveragePooling1D(),

    Dense(
        64,
        activation="relu"
    ),

    Dropout(0.3),

    Dense(
        6,
        activation="softmax"
    )
])


# ============================================================
# COMPILE
# ============================================================

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# ============================================================
# MODEL SUMMARY
# ============================================================

print("\n" + "-" * 70)
print("MODEL ARCHITECTURE")
print("-" * 70)

model.summary()


# ============================================================
# CALLBACKS
# ============================================================

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    ),

    ModelCheckpoint(
        f"{MODEL_DIR}/gesture_cnn_feature.keras",
        monitor="val_accuracy",
        save_best_only=True
    )
]


# ============================================================
# TRAIN
# ============================================================

print("\n" + "-" * 70)
print("TRAINING")
print("-" * 70)

history = model.fit(
    X_train,
    y_train,

    validation_data=(
        X_val,
        y_val
    ),

    epochs=EPOCHS,
    batch_size=BATCH_SIZE,

    class_weight=class_weights,

    callbacks=callbacks,

    verbose=1
)


# ============================================================
# TEST
# ============================================================

print("\n" + "-" * 70)
print("FEATURE MODEL TEST RESULTS")
print("-" * 70)

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print(
    f"\nTest Loss     : "
    f"{test_loss:.4f}"
)

print(
    f"Test Accuracy : "
    f"{test_accuracy * 100:.2f}%"
)


# ============================================================
# BEST ACCURACIES
# ============================================================

best_train_accuracy = max(
    history.history["accuracy"]
)

best_val_accuracy = max(
    history.history["val_accuracy"]
)

print(
    "\nBest Training Accuracy   : "
    f"{best_train_accuracy * 100:.2f}%"
)

print(
    "Best Validation Accuracy : "
    f"{best_val_accuracy * 100:.2f}%"
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

model.save(
    f"{MODEL_DIR}/gesture_cnn_feature_final.keras"
)


# ============================================================
# SAVE LABELS
# ============================================================

with open(
    f"{MODEL_DIR}/gesture_labels_feature.txt",
    "w"
) as file:

    for index, gesture in enumerate(GESTURES):

        file.write(
            f"{index},{gesture}\n"
        )


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("FEATURE CNN TRAINING COMPLETE")
print("=" * 70)

print("\nSaved:")
print(
    "  models/gesture_cnn_feature.keras"
)

print(
    "  models/gesture_cnn_feature_final.keras"
)

print(
    "  models/gesture_labels_feature.txt"
)

print("\nInput:")
print("  60 samples × 8 channels")

print("\n8 channels:")
print("  ax, ay, az")
print("  gx, gy, gz")
print("  acc_mag")
print("  gyro_mag")

print("\n" + "=" * 70)