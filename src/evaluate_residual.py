import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load test sequences
data = np.load("data/processed/univariate_sequences.npz")

X_test = data["X_test"]
y_test = data["y_test"]

# Load trained model and scaler
model = tf.keras.models.load_model(
    "models/best_residual_lstm.keras"
)

scaler = joblib.load(
    "models/univariate_target_scaler.pkl"
)

# Last observed temperature
last_temperature = X_test[:, -1, 0].reshape(-1, 1)

# Predict residuals
predicted_residuals = model.predict(X_test, verbose=1)

# Reconstruct temperature forecasts in scaled units
pred_scaled = last_temperature + predicted_residuals

# Convert to Celsius
y_actual = scaler.inverse_transform(
    y_test.reshape(-1, 1)
).reshape(y_test.shape)

y_pred = scaler.inverse_transform(
    pred_scaled.reshape(-1, 1)
).reshape(pred_scaled.shape)

# Overall metrics
mae = mean_absolute_error(
    y_actual.flatten(),
    y_pred.flatten()
)

rmse = np.sqrt(
    mean_squared_error(
        y_actual.flatten(),
        y_pred.flatten()
    )
)

print("\nRESIDUAL LSTM TEST RESULTS")
print("--------------------------")
print(f"MAE:  {mae:.4f} °C")
print(f"RMSE: {rmse:.4f} °C")

# Horizon-wise evaluation
results = []

for i in range(6):
    horizon_mae = mean_absolute_error(
        y_actual[:, i],
        y_pred[:, i]
    )

    horizon_rmse = np.sqrt(
        mean_squared_error(
            y_actual[:, i],
            y_pred[:, i]
        )
    )

    results.append({
        "Horizon": f"{(i + 1) * 10} minutes",
        "MAE": horizon_mae,
        "RMSE": horizon_rmse
    })

results_df = pd.DataFrame(results)

print("\nHORIZON-WISE PERFORMANCE")
print(results_df.to_string(index=False))

# Save metrics
Path("reports/experiment_4").mkdir(
    parents=True,
    exist_ok=True
)

results_df.to_csv(
    "reports/experiment_4/horizon_metrics.csv",
    index=False
)

pd.DataFrame([{
    "Model": "Persistence-Residual LSTM",
    "MAE": mae,
    "RMSE": rmse
}]).to_csv(
    "reports/experiment_4/overall_metrics.csv",
    index=False
)

print("\nResults saved successfully.")
