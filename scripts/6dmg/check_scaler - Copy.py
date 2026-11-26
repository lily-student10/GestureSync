import numpy as np

path = "models/gesture_feature_scaler.npz"

scaler = np.load(path)

print("=" * 55)
print("GESTURESYNC FEATURE SCALER")
print("=" * 55)

print("\nFeature names:")
print(scaler["feature_names"])

print("\nFeature means:")
print(scaler["mean"])

print("\nFeature standard deviations:")
print(scaler["std"])

print("\nNumber of features:", len(scaler["mean"]))
print("\nScaler loaded successfully!")