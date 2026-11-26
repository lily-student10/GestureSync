# GestureSync
### AI-Powered Wearable Gesture Recognition System

GestureSync is an AI/ML and IoT-based wearable system that recognizes hand gestures using motion sensor data and translates them into computer actions.

The project combines an ESP32 microcontroller, an MPU6050 accelerometer and gyroscope, and a 1D Convolutional Neural Network (CNN) to enable gesture-based computer interaction.

## Project Overview

GestureSync captures hand movements through a wearable motion-sensing device. The sensor readings are transmitted to a computer through USB serial communication, where a trained deep learning model identifies the performed gesture and triggers the corresponding action.

The system focuses on making everyday computer interactions more intuitive through gesture-based control.

## Features

- Real-time hand gesture recognition.
- Accelerometer and gyroscope-based motion tracking.
- Six supported gestures.
- CNN-based gesture classification.
- Subject-independent model training and evaluation.
- USB serial communication between ESP32 and computer.
- Gesture-to-action mapping for media and presentation control.

## Supported Gestures

| Gesture | Recognition Label |
|---|---|
| Swipe Right | `swipe_right` |
| Swipe Left | `swipe_left` |
| Swipe Up | `swipe_up` |
| Swipe Down | `swipe_down` |
| Poke Right | `poke_right` |
| Clockwise Twist | `twist_clk` |

## System Architecture

**1. Motion Sensing**

The MPU6050 captures acceleration and angular velocity across three axes.

**2. Microcontroller**

The ESP32 reads the sensor data and transmits the readings to the computer through USB serial communication.

**3. Data Processing**

The Python application processes incoming sensor readings, extracts the required features, and prepares input windows for classification.

**4. Gesture Recognition**

A trained 1D CNN classifies the sensor data into one of the six supported gestures.

**5. Action Execution**

The recognized gesture is mapped to its corresponding computer action.

## Machine Learning Approach

GestureSync uses a 1D Convolutional Neural Network trained on motion sensor data.

**Model specifications:**
- Architecture: 1D CNN
- Input shape: 60 time steps × 8 features
- Classification: 6 gesture classes
- Dataset: 6DMG
- Data splitting: Subject-independent training, validation and testing

**Input features:**
1. Accelerometer X (`ax`)
2. Accelerometer Y (`ay`)
3. Accelerometer Z (`az`)
4. Gyroscope X (`gx`)
5. Gyroscope Y (`gy`)
6. Gyroscope Z (`gz`)
7. Acceleration magnitude (`acc_mag`)
8. Gyroscope magnitude (`gyro_mag`)

Feature normalization is performed using a scaler fitted on the training subjects.

## Hardware Requirements

| Component | Purpose |
|---|---|
| ESP32-WROOM-32 | Microcontroller |
| MPU6050 | Motion sensing |
| USB cable | Power and serial communication |
| Computer | Model inference and action execution |

## Software and Technologies

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- PySerial
- Arduino IDE
- ESP32 Arduino Core

## Repository Structure

```text
GestureSync/
│
├── esp/
│   └── GestureSync_ESP32.ino
│
├── models/
│   ├── gesture_cnn_feature_final.keras
│   ├── gesture_feature_scaler.npz
│   └── gesture_labels_feature.txt
│
├── scripts/
│   └── 6dmg/
│       ├── convert_6dmg.py
│       ├── prepare_6dmg_subject_features.py
│       ├── train_6dmg_feature_cnn.py
│       ├── test_gesture_model.py
│       ├── check_scaler.py
│       ├── check_live_sensor.py
│       └── analyze_6dmg_stats.py
│
├── live.py
├── requirements.txt
└── README.md
```

## Setup and Installation

**1. Clone the repository**

```bash
git clone https://github.com/YOUR-USERNAME/GestureSync.git
cd GestureSync
```

**2. Create a virtual environment**

```bash
python -m venv .venv
```

**3. Activate the environment**

Windows:

```bash
.venv\Scripts\activate
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

## Running GestureSync

1. Connect the MPU6050 to the ESP32.
2. Upload the ESP32 firmware using Arduino IDE.
3. Connect the ESP32 to your computer through USB.
4. Ensure the serial port configured in `live.py` matches your ESP32 connection.
5. Run the live recognition application:

```bash
python live.py
```

The application reads incoming sensor data, performs gesture classification, and executes the mapped computer actions.

## Dataset and Model

GestureSync uses the 6DMG motion gesture dataset for model development.

The repository includes the trained model and feature scaler required for live recognition, along with scripts for dataset conversion, preprocessing, training and evaluation.

The original dataset and generated training data are not included in this repository. Obtain and use the dataset according to its original distribution terms.

## Project Objective

The objective of GestureSync is to explore how wearable IoT devices and machine learning can work together to create intuitive, hands-free computer interaction.

The project demonstrates the integration of embedded systems, sensor data processing and deep learning in a practical application.

---

**Developed as an academic minor project in Diploma Computer Engineering.**
