import os
import numpy as np
import pandas as pd

# ============================================================
# CONFIG
# ============================================================

INPUT_FILE = "data/processed/6dmg_imu.csv"
OUTPUT_DIR = "data/processed/ml_subject_features"
MODEL_DIR = "models"

WINDOW_SIZE = 60
STEP_SIZE = 30

GESTURES = [
    "swipe_right",
    "swipe_left",
    "swipe_up",
    "swipe_down",
    "poke_right",
    "twist_clk"
]

LABEL_MAP = {
    "swipe_right": 0,
    "swipe_left": 1,
    "swipe_up": 2,
    "swipe_down": 3,
    "poke_right": 4,
    "twist_clk": 5
}

TRAIN_TESTERS = [
    "B2", "C1", "C2", "D1", "D2",
    "F1", "J1", "J4", "J5",
    "M2", "M3", "R1", "R2",
    "S2", "S3", "T1", "W1", "W2",
    "Y2", "Y3"
]

VAL_TESTERS = ["B1", "M1", "S1", "U1"]
TEST_TESTERS = ["J2", "J3", "T2", "Y1"]

FEATURE_COLUMNS = [
    "ax", "ay", "az",
    "gx", "gy", "gz",
    "acc_mag", "gyro_mag"
]

# ============================================================
# LOAD DATA
# ============================================================

print("=" * 65)
print("GESTURESYNC FEATURE PREPARATION")
print("=" * 65)

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"Dataset not found: {INPUT_FILE}\n"
        "Run this script from your GestureSync project root."
    )

df = pd.read_csv(INPUT_FILE)

required_columns = {
    "gesture", "tester", "trial", "timestamp",
    "ax", "ay", "az", "gx", "gy", "gz"
}

missing = required_columns - set(df.columns)

if missing:
    raise ValueError(f"Missing CSV columns: {sorted(missing)}")

print("Loaded dataset:", df.shape)

# ============================================================
# SELECT THE SIX PROJECT GESTURES
# ============================================================

df = df[df["gesture"].isin(GESTURES)].copy()

if df.empty:
    raise ValueError("No matching gesture recordings found.")

print("\nSelected recordings:", len(df))

# ============================================================
# CREATE DERIVED FEATURES
# ============================================================

df["acc_mag"] = np.sqrt(
    df["ax"] ** 2 +
    df["ay"] ** 2 +
    df["az"] ** 2
)

df["gyro_mag"] = np.sqrt(
    df["gx"] ** 2 +
    df["gy"] ** 2 +
    df["gz"] ** 2
)

# ============================================================
# CALCULATE NORMALIZATION FROM TRAINING SUBJECTS ONLY
# ============================================================

train_df = df[df["tester"].isin(TRAIN_TESTERS)]

if train_df.empty:
    raise ValueError(
        "No training subjects found. Check the tester IDs."
    )

feature_mean = train_df[FEATURE_COLUMNS].mean()
feature_std = train_df[FEATURE_COLUMNS].std()

feature_std = feature_std.replace(0, 1)

# Save the scaler for future inference.
os.makedirs(MODEL_DIR, exist_ok=True)

scaler_path = os.path.join(
    MODEL_DIR,
    "gesture_feature_scaler.npz"
)

np.savez(
    scaler_path,
    mean=feature_mean.to_numpy(dtype=np.float64),
    std=feature_std.to_numpy(dtype=np.float64),
    feature_names=np.array(FEATURE_COLUMNS)
)

print("\nSaved normalization values:")
print(scaler_path)

print("\nFeature means:")
print(feature_mean)

print("\nFeature standard deviations:")
print(feature_std)

# Apply exactly the same normalization to all splits.
df.loc[:, FEATURE_COLUMNS] = (
    df[FEATURE_COLUMNS] - feature_mean
) / feature_std

# ============================================================
# CREATE WINDOWS
# ============================================================

def create_windows(data):
    X = []
    y = []

    for (gesture, tester, trial), group in data.groupby(
        ["gesture", "tester", "trial"]
    ):
        group = group.sort_values("timestamp")

        values = group[FEATURE_COLUMNS].to_numpy(
            dtype=np.float32
        )

        label = LABEL_MAP[gesture]

        if len(values) < WINDOW_SIZE:
            continue

        for start in range(
            0,
            len(values) - WINDOW_SIZE + 1,
            STEP_SIZE
        ):
            window = values[start:start + WINDOW_SIZE]

            X.append(window)
            y.append(label)

    if not X:
        return (
            np.empty((0, WINDOW_SIZE, len(FEATURE_COLUMNS)),
                     dtype=np.float32),
            np.empty((0,), dtype=np.int64)
        )

    return np.asarray(X, dtype=np.float32), np.asarray(
        y, dtype=np.int64
    )

# ============================================================
# SUBJECT-INDEPENDENT SPLITS
# ============================================================

train_df = df[df["tester"].isin(TRAIN_TESTERS)]
val_df = df[df["tester"].isin(VAL_TESTERS)]
test_df = df[df["tester"].isin(TEST_TESTERS)]

X_train, y_train = create_windows(train_df)
X_val, y_val = create_windows(val_df)
X_test, y_test = create_windows(test_df)

# ============================================================
# SAVE DATA
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

for name, array in [
    ("X_train.npy", X_train),
    ("y_train.npy", y_train),
    ("X_val.npy", X_val),
    ("y_val.npy", y_val),
    ("X_test.npy", X_test),
    ("y_test.npy", y_test)
]:
    np.save(os.path.join(OUTPUT_DIR, name), array)

# Save feature and label definitions.
with open(
    os.path.join(OUTPUT_DIR, "features.txt"),
    "w",
    encoding="utf-8"
) as f:
    f.write("GestureSync feature-based dataset\n")
    f.write("Window size: 60\n")
    f.write("Step size: 30\n")
    f.write("Overlap: 50%\n\n")

    for i, feature in enumerate(FEATURE_COLUMNS):
        f.write(f"{i}: {feature}\n")

    f.write("\nGesture mapping:\n")

    for gesture, label in LABEL_MAP.items():
        f.write(f"{label} -> {gesture}\n")

# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("PREPARATION COMPLETE")
print("=" * 65)

print("X_train:", X_train.shape)
print("X_val:  ", X_val.shape)
print("X_test: ", X_test.shape)

print("\nSaved scaler:", scaler_path)
print("Saved datasets:", OUTPUT_DIR)

print("\nIMPORTANT:")
print("This script prepares data; it does NOT train a model.")
print("Use the existing model only with matching preprocessing.")
print("=" * 65)