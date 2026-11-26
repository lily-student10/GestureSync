import sqlite3
import struct
import csv
import os

DB_PATH = "data/raw/6DMG/MotionGesture.db"
OUTPUT_PATH = "data/processed/6dmg_imu.csv"

# Create output directory if it doesn't exist
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

cursor.execute("""
    SELECT name, tester, trial, length, data
    FROM GestureTable
""")

rows = cursor.fetchall()

print("=" * 60)
print("6DMG → MPU6050 DATA CONVERTER")
print("=" * 60)

print(f"\nTotal recordings: {len(rows)}")

output_rows = []

for row_number, row in enumerate(rows, 1):

    gesture, tester, trial, length, data = row

    # Each sample contains 14 float32 values
    float_count = len(data) // 4

    values = struct.unpack(
        "<" + "f" * float_count,
        data
    )

    # Convert flat array into 14-value samples
    samples = [
        values[i:i + 14]
        for i in range(0, len(values), 14)
    ]

    for sample in samples:

        timestamp = sample[0]

        # 6 MPU6050-compatible channels
        ax = sample[8]
        ay = sample[9]
        az = sample[10]

        gx = sample[11]
        gy = sample[12]
        gz = sample[13]

        output_rows.append([
            gesture,
            tester,
            trial,
            timestamp,
            ax,
            ay,
            az,
            gx,
            gy,
            gz
        ])

    # Progress every 500 recordings
    if row_number % 500 == 0:
        print(f"Processed {row_number}/{len(rows)} recordings...")


# Write CSV
with open(OUTPUT_PATH, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "gesture",
        "tester",
        "trial",
        "timestamp",
        "ax",
        "ay",
        "az",
        "gx",
        "gy",
        "gz"
    ])

    writer.writerows(output_rows)


conn.close()

print("\n" + "=" * 60)
print("CONVERSION COMPLETE")
print("=" * 60)

print(f"Recordings processed : {len(rows)}")
print(f"Sensor samples       : {len(output_rows)}")
print(f"Output file          : {OUTPUT_PATH}")

print("\nColumns:")
print("gesture, tester, trial, timestamp, ax, ay, az, gx, gy, gz")

print("=" * 60)