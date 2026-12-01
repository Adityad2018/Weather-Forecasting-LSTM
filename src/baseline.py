import numpy as np
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error

data = np.load("data/processed/weather_sequences.npz")

y_test = data["y_test"]
X_test = data["X_test"]

target_scaler = joblib.load("models/target_scaler.pkl")

# Last historical temperature is the second feature (index 1)
# because FEATURES = ["p", "T", "rh", "wv", "rain"]
last_temperature = X_test[:, -1, 1]

# Convert scaled temperature back to original units
last_temperature = target_scaler.inverse_transform(
    last_temperature.reshape(-1, 1)
).flatten()

# Repeat the latest temperature for all 6 future steps
predictions = np.repeat(
    last_temperature.reshape(-1, 1),
    6,
    axis=1
)

# Convert actual temperature back to original units
actual = target_scaler.inverse_transform(
    y_test.reshape(-1, 1)
).reshape(y_test.shape)

mae = mean_absolute_error(
    actual.flatten(),
    predictions.flatten()
)

rmse = np.sqrt(
    mean_squared_error(
        actual.flatten(),
        predictions.flatten()
    )
)

print("\n===== PERSISTENCE BASELINE =====")
print(f"MAE:  {mae:.4f} °C")
print(f"RMSE: {rmse:.4f} °C")
