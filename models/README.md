# GestureSync Models

This directory contains the trained gesture recognition model, feature scaler, and gesture label mapping used by the live recognition system.

## Model
- Architecture: 1D Convolutional Neural Network (CNN)
- Input shape: 60 time steps × 8 features
- Classes: 6 gestures

## Features
- Accelerometer: ax, ay, az
- Gyroscope: gx, gy, gz
- Acceleration magnitude
- Gyroscope magnitude
