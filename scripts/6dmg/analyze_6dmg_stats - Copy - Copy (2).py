import pandas as pd
import numpy as np
import os

INPUT_PATH = "data/processed/6dmg_imu.csv"
OUTPUT_DIR = "data/processed/6dmg_analysis"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

df = pd.read_csv(INPUT_PATH)

print("=" * 70)
print("6DMG STATISTICAL ANALYSIS")
print("=" * 70)

print("\nDataset shape:", df.shape)
print("Gesture classes:", df["gesture"].nunique())

# ---------------------------------------------------------
# 1. BASIC GESTURE STATISTICS
# ---------------------------------------------------------

gesture_stats = (
    df.groupby("gesture")
    .agg(
        samples=("gesture", "size"),
        recordings=("trial", "nunique"),
        testers=("tester", "nunique")
    )
    .reset_index()
)

print("\n" + "-" * 70)
print("GESTURE STATISTICS")
print("-" * 70)

print(gesture_stats.to_string(index=False))

gesture_stats.to_csv(
    f"{OUTPUT_DIR}/gesture_statistics.csv",
    index=False
)

# ---------------------------------------------------------
# 2. SENSOR STATISTICS
# ---------------------------------------------------------

sensor_columns = [
    "ax", "ay", "az",
    "gx", "gy", "gz"
]

stats = (
    df.groupby("gesture")[sensor_columns]
    .agg(["mean", "std", "min", "max"])
)

print("\n" + "-" * 70)
print("SENSOR STATISTICS")
print("-" * 70)

print(stats.round(4).to_string())

stats.to_csv(
    f"{OUTPUT_DIR}/sensor_statistics.csv"
)

# ---------------------------------------------------------
# 3. MOTION MAGNITUDE
# ---------------------------------------------------------

df["acc_magnitude"] = np.sqrt(
    df["ax"]**2 +
    df["ay"]**2 +
    df["az"]**2
)

df["gyro_magnitude"] = np.sqrt(
    df["gx"]**2 +
    df["gy"]**2 +
    df["gz"]**2
)

magnitude_stats = (
    df.groupby("gesture")
    .agg(
        acc_mean=("acc_magnitude", "mean"),
        acc_std=("acc_magnitude", "std"),
        acc_min=("acc_magnitude", "min"),
        acc_max=("acc_magnitude", "max"),

        gyro_mean=("gyro_magnitude", "mean"),
        gyro_std=("gyro_magnitude", "std"),
        gyro_min=("gyro_magnitude", "min"),
        gyro_max=("gyro_magnitude", "max")
    )
    .reset_index()
)

print("\n" + "-" * 70)
print("MOTION MAGNITUDE STATISTICS")
print("-" * 70)

print(magnitude_stats.round(4).to_string(index=False))

magnitude_stats.to_csv(
    f"{OUTPUT_DIR}/motion_magnitude_statistics.csv",
    index=False
)

# ---------------------------------------------------------
# 4. CORRELATION BETWEEN SENSOR AXES
# ---------------------------------------------------------

correlation = df[sensor_columns].corr()

print("\n" + "-" * 70)
print("SENSOR CORRELATION")
print("-" * 70)

print(correlation.round(3).to_string())

correlation.to_csv(
    f"{OUTPUT_DIR}/sensor_correlation.csv"
)

# ---------------------------------------------------------
# 5. SELECTED GESTURES
# ---------------------------------------------------------

selected_gestures = [
    "swipe_right",
    "swipe_left",
    "swipe_up",
    "swipe_down",
    "poke_right",
    "v_shape"
]

selected = magnitude_stats[
    magnitude_stats["gesture"].isin(selected_gestures)
].copy()

print("\n" + "-" * 70)
print("SELECTED PROJECT GESTURES")
print("-" * 70)

print(selected.round(4).to_string(index=False))

selected.to_csv(
    f"{OUTPUT_DIR}/selected_gesture_statistics.csv",
    index=False
)

# ---------------------------------------------------------
# 6. RECORDING LENGTH
# ---------------------------------------------------------

recording_lengths = (
    df.groupby(["gesture", "tester", "trial"])
    .size()
    .reset_index(name="samples")
)

length_stats = (
    recording_lengths
    .groupby("gesture")["samples"]
    .agg(["mean", "std", "min", "max"])
    .reset_index()
)

print("\n" + "-" * 70)
print("RECORDING LENGTH STATISTICS")
print("-" * 70)

print(length_stats.round(2).to_string(index=False))

length_stats.to_csv(
    f"{OUTPUT_DIR}/recording_length_statistics.csv",
    index=False
)

# ---------------------------------------------------------
# FINISHED
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)

print("\nGenerated files:")

print("1. gesture_statistics.csv")
print("2. sensor_statistics.csv")
print("3. motion_magnitude_statistics.csv")
print("4. sensor_correlation.csv")
print("5. selected_gesture_statistics.csv")
print("6. recording_length_statistics.csv")

print(f"\nSaved in: {OUTPUT_DIR}")
