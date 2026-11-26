import time
import serial
import numpy as np

PORT = "COM3"
BAUD_RATE = 115200

ACCEL_SENSITIVITY = 16384.0
GYRO_SENSITIVITY = 131.0

def convert_reading(values):
    ax, ay, az, gx, gy, gz = values

    acceleration = np.array(
        [ax, ay, az], dtype=np.float64
    ) / ACCEL_SENSITIVITY

    rotation = np.array(
        [gx, gy, gz], dtype=np.float64
    ) / GYRO_SENSITIVITY

    acc_mag = np.linalg.norm(acceleration)
    gyro_mag = np.linalg.norm(rotation)

    return acceleration, rotation, acc_mag, gyro_mag

def collect_samples(esp32, duration):
    samples = []
    start = time.time()

    while time.time() - start < duration:
        line = esp32.readline().decode(
            "utf-8", errors="ignore"
        ).strip()

        parts = line.split(",")

        if len(parts) != 6:
            continue

        try:
            values = [int(x) for x in parts]
        except ValueError:
            continue

        acceleration, rotation, acc_mag, gyro_mag = (
            convert_reading(values)
        )

        samples.append([
            *acceleration,
            *rotation,
            acc_mag,
            gyro_mag
        ])

    return np.asarray(samples)

def show_results(name, samples):
    if len(samples) == 0:
        print(f"\n{name}: No valid readings!")
        return

    print(f"\n--- {name} ---")
    print("Valid samples:", len(samples))

    names = [
        "ax (g)", "ay (g)", "az (g)",
        "gx (deg/s)", "gy (deg/s)", "gz (deg/s)",
        "acc_mag (g)", "gyro_mag (deg/s)"
    ]

    for i, feature in enumerate(names):
        print(
            f"{feature:16s} "
            f"mean={np.mean(samples[:, i]):8.3f} "
            f"std={np.std(samples[:, i]):8.3f}"
        )

    print(
        "Gyro magnitude percentiles:",
        np.percentile(samples[:, 7], [50, 90, 95, 99])
    )

try:
    with serial.Serial(
        PORT, BAUD_RATE, timeout=1
    ) as esp32:

        time.sleep(2)
        esp32.reset_input_buffer()

        print("GestureSync Sensor Diagnostic")
        print("Keep the sensor completely still.")
        input("Press ENTER to collect stationary data...")

        stationary = collect_samples(esp32, 10)
        show_results("STATIONARY", stationary)

        input(
            "\nNow move the sensor using a few "
            "intentional gestures, then press ENTER..."
        )

        moving = collect_samples(esp32, 10)
        show_results("MOVING", moving)

except serial.SerialException as error:
    print("Serial error:", error)

except KeyboardInterrupt:
    print("\nDiagnostic stopped.")