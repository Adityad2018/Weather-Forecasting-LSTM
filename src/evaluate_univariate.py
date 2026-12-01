import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load test data
data = np.load(
    "data/processed/univariate_sequences.npz"
)

X_test = data["X_test"]
y_test = data["y_test"]

# Load best model and scaler
model = tf.keras.models.load_model(
    "models/best_univariate_lstm.keras"
)

scaler = joblib.load(
    "models/univariate_target_scaler.pkl"
)

# Generate predictions
pred_scaled = model.predict(
    X_test,
    verbose=1
)

# Convert predictions and actual values to Celsius
actual = scaler.inverse_transform(
    y_test.reshape(-1, 1)
).reshape(y_test.shape)

predicted = scaler.inverse_transform(
    pred_scaled.reshape(-1, 1)
).reshape(pred_scaled.shape)

# Overall metrics
mae = mean_absolute_error(
    actual.flatten(),
    predicted.flatten()
)

rmse = np.sqrt(
    mean_squared_error(
        actual.flatten(),
        predicted.flatten()
    )
)

# Persistence baseline
last_temperature_scaled = X_test[:, -1, 0]

last_temperature = scaler.inverse_transform(
    last_temperature_scaled.reshape(-1, 1)
).flatten()

baseline = np.repeat(
    last_temperature[:, None],
    6,
    axis=1
)

baseline_mae = mean_absolute_error(
    actual.flatten(),
    baseline.flatten()
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        actual.flatten(),
        baseline.flatten()
    )
)

# Horizon-wise results
rows = []

for i in range(6):

    rows.append({
        "Horizon_Minutes": (i + 1) * 10,
        "MAE": mean_absolute_error(
            actual[:, i],
            predicted[:, i]
        ),
        "RMSE": np.sqrt(
            mean_squared_error(
                actual[:, i],
                predicted[:, i]
            )
        )
    })

horizon_df = pd.DataFrame(rows)

print("\n===== EXPERIMENT 2: UNIVARIATE LSTM =====")
print(f"MAE:  {mae:.4f} °C")
print(f"RMSE: {rmse:.4f} °C")

print("\n===== PERSISTENCE BASELINE =====")
print(f"MAE:  {baseline_mae:.4f} °C")
print(f"RMSE: {baseline_rmse:.4f} °C")

print("\n===== HORIZON-WISE RESULTS =====")
print(horizon_df.to_string(index=False))

# Save results
Path("reports/experiment_2").mkdir(
    parents=True,
    exist_ok=True
)

horizon_df.to_csv(
    "reports/experiment_2/horizon_metrics.csv",
    index=False
)

pd.DataFrame([
    {"Model": "Univariate LSTM", "MAE": mae, "RMSE": rmse},
    {"Model": "Persistence Baseline", "MAE": baseline_mae, "RMSE": baseline_rmse}
]).to_csv(
    "reports/experiment_2/overall_metrics.csv",
    index=False
)

print("\nEvaluation completed.")
