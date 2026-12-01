import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.preprocessing import MinMaxScaler

# ------------------------------------------------
# 1. Load cleaned weather data
# ------------------------------------------------

df = pd.read_csv(
    "data/processed/weather_cleaned.csv",
    index_col=0,
    parse_dates=True
)

df = df[["T"]]

print("Dataset shape:", df.shape)

# ------------------------------------------------
# 2. Use the existing chronological split dates
# ------------------------------------------------

train_end = pd.Timestamp("2020-09-13 05:10:00")
val_end = pd.Timestamp("2020-11-07 02:30:00")

# Fit scaler only on training observations
train_values = df.loc[:train_end, ["T"]].dropna()

scaler = MinMaxScaler()
scaler.fit(train_values)

scaled = pd.Series(
    np.nan,
    index=df.index,
    dtype=float
)

valid = df["T"].notna()

scaled.loc[valid] = scaler.transform(
    df.loc[valid, ["T"]]
).flatten()

# ------------------------------------------------
# 3. Build continuous valid segments
# ------------------------------------------------

valid_groups = (valid != valid.shift()).cumsum()

segments = []

for _, group in df.groupby(valid_groups):

    if group["T"].notna().all():

        segment = scaled.loc[group.index].to_numpy()

        if len(segment) > 150:
            segments.append(
                (group.index, segment)
            )

# ------------------------------------------------
# 4. Build sequences without crossing split boundaries
# ------------------------------------------------

X = {"train": [], "val": [], "test": []}
y = {"train": [], "val": [], "test": []}

input_steps = 144
output_steps = 6

for timestamps, values in segments:

    for start in range(
        len(values) - input_steps - output_steps + 1
    ):

        end_input = start + input_steps
        end_output = end_input + output_steps

        input_times = timestamps[
            start:end_input
        ]

        target_times = timestamps[
            end_input:end_output
        ]

        target_start = target_times[0]

        if target_start <= train_end and target_times[-1] <= train_end:
            split = "train"

        elif target_start > train_end and target_times[-1] <= val_end:
            split = "val"

        elif target_start > val_end:
            split = "test"

        else:
            continue

        X[split].append(
            values[start:end_input].reshape(144, 1)
        )

        y[split].append(
            values[end_input:end_output]
        )

# ------------------------------------------------
# 5. Convert to NumPy arrays
# ------------------------------------------------

output = {}

for split in ["train", "val", "test"]:

    output[f"X_{split}"] = np.array(X[split])
    output[f"y_{split}"] = np.array(y[split])

    print(
        split,
        output[f"X_{split}"].shape,
        output[f"y_{split}"].shape
    )

# ------------------------------------------------
# 6. Save scaler and sequences separately
# ------------------------------------------------

Path("data/processed").mkdir(
    parents=True,
    exist_ok=True
)

Path("models").mkdir(exist_ok=True)

np.savez(
    "data/processed/univariate_sequences.npz",
    **output
)

joblib.dump(
    scaler,
    "models/univariate_target_scaler.pkl"
)

print("\nUnivariate sequences prepared successfully.")
