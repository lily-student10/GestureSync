# 6DMG Dataset Processing

This directory contains scripts used to inspect, preprocess, analyze, and train the GestureSync gesture recognition model using the 6DMG dataset.

## Main Pipeline

1. `convert_6dmg.py` – Converts the SQLite dataset into CSV.
2. `prepare_6dmg_subject_features.py` – Extracts eight sensor features and creates subject-independent training, validation, and testing windows.
3. `train_6dmg_feature_cnn.py` – Trains the 1D CNN model.
4. `test_gesture_model.py` – Evaluates the trained model.

## Supporting Utilities

Additional scripts provide sensor diagnostics, dataset inspection, statistical analysis, and scaler verification.
