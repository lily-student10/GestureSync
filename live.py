import serial
import numpy as np
import tensorflow as tf
import pyautogui
import ctypes
import time

from collections import deque


# ============================================================
# CONFIGURATION
# ============================================================

PORT = "COM3"
BAUD_RATE = 115200

MODEL_PATH = "models/gesture_cnn_feature_final.keras"
SCALER_PATH = "models/gesture_feature_scaler.npz"

WINDOW_SIZE = 60
STEP_SIZE = 30

ACCEL_SENSITIVITY = 16384.0
GYRO_SENSITIVITY = 131.0

ACC_THRESHOLD = 0.015
GYRO_THRESHOLD = 1.5

CONFIDENCE_THRESHOLD = 0.75
ACTION_COOLDOWN = 1.2
NEUTRAL_WINDOWS_REQUIRED = 2  # Require two consecutive still windows before the next gesture
VOLUME_KEY_PRESSES = 2  # Each volume gesture sends two key presses
VOLUME_KEY_INTERVAL = 0.06  # Seconds between volume key presses

GESTURES = [
    "swipe_right",
    "swipe_left",
    "swipe_up",
    "swipe_down",
    "poke_right",
    "twist_clk"
]

FEATURE_NAMES = [
    "ax", "ay", "az",
    "gx", "gy", "gz",
    "acc_mag", "gyro_mag"
]


# ============================================================
# WINDOWS MEDIA KEYS
# ============================================================

MEDIA_KEYS = {
    "nexttrack": 0xB0,
    "prevtrack": 0xB1,
    "playpause": 0xB3,
    "volumeup": 0xAF,
    "volumedown": 0xAE
}


def press_media_key(key):
    """Send a Windows media or volume key."""

    if key not in MEDIA_KEYS:
        print(f"Unknown media key: {key}")
        return

    vk = MEDIA_KEYS[key]
    user32 = ctypes.windll.user32

    # Press key
    user32.keybd_event(vk, 0, 0, 0)

    # Release key
    user32.keybd_event(vk, 0, 2, 0)


# ============================================================
# SELECT MODE
# ============================================================

print("\n===================================")
print("       GESTURESYNC")
print("===================================")
print("1. Media Mode")
print("2. Presentation Mode")
print("===================================")

while True:
    mode_choice = input("Select mode (1/2): ").strip()

    if mode_choice == "1":
        MODE = "MEDIA"
        break

    elif mode_choice == "2":
        MODE = "PRESENTATION"
        break

    else:
        print("Invalid choice. Enter 1 or 2.")


# ============================================================
# GESTURE ACTIONS
# ============================================================

MEDIA_ACTIONS = {
    "swipe_right": ("nexttrack", "Next track"),
    "swipe_left": ("prevtrack", "Previous track"),
    "swipe_up": ("volumeup", "Volume up"),
    "swipe_down": ("volumedown", "Volume down"),
    "poke_right": ("playpause", "Play / Pause")
}

PRESENTATION_ACTIONS = {
    "swipe_right": ("right", "Next animation"),
    "swipe_left": ("left", "Previous animation"),
    "swipe_up": ("up", "Next slide"),
    "swipe_down": ("down", "Previous slide"),
    "poke_right": ("f5", "Start slideshow/End slideshow")
}

actions = (
    MEDIA_ACTIONS
    if MODE == "MEDIA"
    else PRESENTATION_ACTIONS
)


# ============================================================
# LOAD MODEL AND SCALER
# ============================================================

print("\nLoading gesture recognition model...")

model = tf.keras.models.load_model(MODEL_PATH)

scaler = np.load(SCALER_PATH)

mean = scaler["mean"].astype(np.float32)
std = scaler["std"].astype(np.float32)

saved_features = scaler["feature_names"].tolist()

if saved_features != FEATURE_NAMES:
    raise ValueError(
        "Feature names do not match the trained scaler."
    )

if model.input_shape[1:] != (WINDOW_SIZE, 8):
    raise ValueError(
        f"Unexpected model input shape: {model.input_shape}"
    )

if len(mean) != 8 or len(std) != 8:
    raise ValueError("Invalid scaler dimensions.")

if np.any(std == 0):
    raise ValueError("Scaler contains zero standard deviation.")

print("Model loaded successfully!")
print("Scaler loaded successfully!")
print(f"Selected mode: {MODE}")

if MODE == "MEDIA":
    print("Open YouTube Music in Opera and start a song.")
else:
    print("Open your presentation before using gestures.")

print("\nWaiting for ESP32 sensor data...")
print("Press Ctrl+C to stop.\n")


# ============================================================
# LIVE GESTURE RECOGNITION
# ============================================================

buffer = deque(maxlen=WINDOW_SIZE)

sample_count = 0
last_action_time = 0.0
waiting_for_neutral = False
neutral_windows_count = 0

try:
    with serial.Serial(
        PORT,
        BAUD_RATE,
        timeout=1
    ) as ser:

        # Allow the ESP32 to reset after serial connection.
        time.sleep(2)
        ser.reset_input_buffer()

        print(f"Connected to ESP32 on {PORT}.")

        while True:

            # ------------------------------------------------
            # READ MPU6050 DATA
            # Expected format:
            # ax,ay,az,gx,gy,gz
            # ------------------------------------------------

            line = ser.readline().decode(
                "utf-8",
                errors="ignore"
            ).strip()

            if not line:
                continue

            parts = line.split(",")

            if len(parts) != 6:
                continue

            try:
                (
                    ax_raw,
                    ay_raw,
                    az_raw,
                    gx_raw,
                    gy_raw,
                    gz_raw
                ) = [float(value) for value in parts]

            except ValueError:
                continue

            # ------------------------------------------------
            # CONVERT SENSOR VALUES
            # ------------------------------------------------

            ax = ax_raw / ACCEL_SENSITIVITY
            ay = ay_raw / ACCEL_SENSITIVITY
            az = az_raw / ACCEL_SENSITIVITY

            gx = gx_raw / GYRO_SENSITIVITY
            gy = gy_raw / GYRO_SENSITIVITY
            gz = gz_raw / GYRO_SENSITIVITY

            # ------------------------------------------------
            # CALCULATE MAGNITUDES
            # ------------------------------------------------

            acc_mag = np.sqrt(
                ax**2 + ay**2 + az**2
            )

            gyro_mag = np.sqrt(
                gx**2 + gy**2 + gz**2
            )

            # Eight features expected by the model.
            features = np.array(
                [
                    ax, ay, az,
                    gx, gy, gz,
                    acc_mag, gyro_mag
                ],
                dtype=np.float32
            )

            buffer.append(features)
            sample_count += 1

            # Wait until a complete window is available.
            if len(buffer) < WINDOW_SIZE:
                continue

            # Process every STEP_SIZE new samples.
            if (
                sample_count - WINDOW_SIZE
            ) % STEP_SIZE != 0:
                continue

            window = np.asarray(
                buffer,
                dtype=np.float32
            )

            # ------------------------------------------------
            # IGNORE STATIONARY MOVEMENT
            # ------------------------------------------------

            acceleration = window[:, :3]
            gyroscope = window[:, 3:6]

            acc_variation = float(
                np.mean(
                    np.std(acceleration, axis=0)
                )
            )

            gyro_variation = float(
                np.mean(
                    np.std(gyroscope, axis=0)
                )
            )

            if sample_count % 30 == 0:
                print(
                    f"STATIONARY CHECK | "
                    f"acc_variation={acc_variation:.6f} | "
                    f"gyro_variation={gyro_variation:.6f} | "
                    f"acc_threshold={ACC_THRESHOLD} | "
                    f"gyro_threshold={GYRO_THRESHOLD}"
                )

            is_stationary = (
                acc_variation < ACC_THRESHOLD
                and gyro_variation < GYRO_THRESHOLD
            )

            # After an action, ignore all movement until the device
            # has been still for two consecutive windows. This prevents
            # the hand's return movement from triggering the opposite action.
            if waiting_for_neutral:
                if is_stationary:
                    neutral_windows_count += 1
                    print(
                        f"WAITING FOR NEUTRAL | "
                        f"{neutral_windows_count}/{NEUTRAL_WINDOWS_REQUIRED}"
                    )

                    if neutral_windows_count >= NEUTRAL_WINDOWS_REQUIRED:
                        waiting_for_neutral = False
                        neutral_windows_count = 0
                        print("READY: Neutral position detected.")
                else:
                    neutral_windows_count = 0

                # Do not classify any window while waiting for neutral.
                continue

            if is_stationary:
                print("FILTERED: Stationary window")
                continue

            print(
                f"MOVEMENT PASSED FILTER | "
                f"acc={acc_variation:.6f} | "
                f"gyro={gyro_variation:.6f}"
            )

            # ------------------------------------------------
            # NORMALIZE FEATURES
            # ------------------------------------------------

            normalized_window = (
                window - mean
            ) / std

            model_input = np.expand_dims(
                normalized_window,
                axis=0
            )

            # ------------------------------------------------
            # PREDICT GESTURE
            # ------------------------------------------------

            probabilities = model.predict(
                model_input,
                verbose=0
            )[0]

            predicted_index = int(
                np.argmax(probabilities)
            )

            gesture = GESTURES[predicted_index]

            confidence = float(
                probabilities[predicted_index]
            )

            if confidence < CONFIDENCE_THRESHOLD:
                print(
                    f"Uncertain movement | "
                    f"Prediction: {gesture} | "
                    f"Confidence: {confidence:.2%}"
                )
                continue

            # Keep twist_clk in the model but do not
            # assign it a computer-control action.
            if gesture == "twist_clk":
                continue

            if gesture not in actions:
                continue

            # ------------------------------------------------
            # ACTION COOLDOWN
            # ------------------------------------------------

            current_time = time.monotonic()

            if (
                current_time - last_action_time
                < ACTION_COOLDOWN
            ):
                continue

            key, action_name = actions[gesture]

            # ------------------------------------------------
            # EXECUTE ACTION
            # ------------------------------------------------

            if MODE == "MEDIA":
                if key in ("volumeup", "volumedown"):
                    # Send multiple short key presses for a stronger volume change.
                    # The neutral-return lockout still prevents the return movement
                    # from triggering the opposite volume action.
                    for press_index in range(VOLUME_KEY_PRESSES):
                        press_media_key(key)
                        if press_index < VOLUME_KEY_PRESSES - 1:
                            time.sleep(VOLUME_KEY_INTERVAL)
                else:
                    press_media_key(key)

            else:
                pyautogui.press(key)

            last_action_time = current_time
            waiting_for_neutral = True
            neutral_windows_count = 0

            print(
                f"Gesture: {gesture} | "
                f"Confidence: {confidence:.2%} | "
                f"Action: {action_name}"
            )


# ============================================================
# ERROR HANDLING
# ============================================================

except KeyboardInterrupt:
    print("\nGestureSync stopped by user.")

except serial.SerialException as error:
    print(f"\nSerial connection error: {error}")
    print("Check the ESP32 connection and COM port.")

except FileNotFoundError as error:
    print(f"\nRequired file not found: {error}")
    print("Check the model and scaler file paths.")

