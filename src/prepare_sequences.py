import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.preprocessing import MinMaxScaler

FEATURES = ["p", "T", "rh", "wv", "rain"]
TARGET = "T"

INPUT_STEPS = 144
OUTPUT_STEPS = 6

df = pd.read_csv(
    "data/processed/weather_cleaned.csv",
    parse_dates=["date"]
).set_index("date").sort_index()

valid_mask = df[FEATURES].notna().all(axis=1)
valid_df = df.loc[valid_mask]

# Global chronological boundaries
n = len(valid_df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_cutoff = valid_df.index[train_end]
val_cutoff = valid_df.index[val_end]

train_df = valid_df.iloc[:train_end]
val_df = valid_df.iloc[train_end:val_end]
test_df = valid_df.iloc[val_end:]

print("\n===== GLOBAL CHRONOLOGICAL SPLITS =====")

for name, part in [
    ("TRAIN", train_df),
    ("VALIDATION", val_df),
    ("TEST", test_df)
]:
    print(
        name,
        "Rows:", len(part),
        "| Start:", part.index.min(),
        "| End:", part.index.max()
    )

# Fit scalers on training data only
feature_scaler = MinMaxScaler()
target_scaler = MinMaxScaler()

feature_scaler.fit(train_df[FEATURES])
target_scaler.fit(train_df[[TARGET]])

# Identify continuous segments to prevent crossing missing-data gaps
segment_ids = (valid_mask != valid_mask.shift()).cumsum()

segments = [
    group.copy()
    for _, group in df.loc[valid_mask].groupby(
        segment_ids.loc[valid_mask]
    )
]

X_sets = {"train": [], "val": [], "test": []}
y_sets = {"train": [], "val": [], "test": []}

for segment in segments:

    X_scaled = feature_scaler.transform(segment[FEATURES])
    y_scaled = target_scaler.transform(segment[[TARGET]])
    dates = segment.index

    for i in range(INPUT_STEPS, len(segment) - OUTPUT_STEPS + 1):

        target_dates = dates[i:i + OUTPUT_STEPS]

        if target_dates[-1] < train_cutoff:
            split = "train"

        elif (
            target_dates[0] >= train_cutoff
            and target_dates[-1] < val_cutoff
        ):
            split = "val"

        elif target_dates[0] >= val_cutoff:
            split = "test"

        else:
            continue

        X_sets[split].append(
            X_scaled[i - INPUT_STEPS:i]
        )

        y_sets[split].append(
            y_scaled[i:i + OUTPUT_STEPS, 0]
        )

# Convert to arrays
for split in X_sets:
    X_sets[split] = np.asarray(
        X_sets[split], dtype=np.float32
    )
    y_sets[split] = np.asarray(
        y_sets[split], dtype=np.float32
    )

# Save sequences
Path("data/processed").mkdir(parents=True, exist_ok=True)
Path("models").mkdir(exist_ok=True)

np.savez_compressed(
    "data/processed/weather_sequences.npz",
    X_train=X_sets["train"],
    y_train=y_sets["train"],
    X_val=X_sets["val"],
    y_val=y_sets["val"],
    X_test=X_sets["test"],
    y_test=y_sets["test"]
)

joblib.dump(feature_scaler, "models/feature_scaler.pkl")
joblib.dump(target_scaler, "models/target_scaler.pkl")

print("\n===== FINAL SEQUENCE SHAPES =====")

for split in X_sets:
    print("X_" + split, X_sets[split].shape)
    print("y_" + split, y_sets[split].shape)

print("\nSequence preparation completed.")
