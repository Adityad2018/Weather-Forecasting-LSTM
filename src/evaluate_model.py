import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

# --------------------------------------------------
# 1. Load test data and saved model
# --------------------------------------------------

data = np.load("data/processed/weather_sequences.npz")

X_test = data["X_test"]
y_test = data["y_test"]

model = tf.keras.models.load_model(
    "models/best_weather_lstm.keras"
)

target_scaler = joblib.load("models/target_scaler.pkl")

print("Test input shape:", X_test.shape)
print("Test target shape:", y_test.shape)

# --------------------------------------------------
# 2. Generate predictions
# --------------------------------------------------

pred_scaled = model.predict(X_test, verbose=1)

# Convert scaled temperatures back to Celsius
y_actual = target_scaler.inverse_transform(
    y_test.reshape(-1, 1)
).reshape(y_test.shape)

y_pred = target_scaler.inverse_transform(
    pred_scaled.reshape(-1, 1)
).reshape(pred_scaled.shape)

# --------------------------------------------------
# 3. Overall evaluation
# --------------------------------------------------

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

# --------------------------------------------------
# 4. Persistence baseline
# --------------------------------------------------

# Feature order: p, T, rh, wv, rain
# Index 1 represents historical temperature.
last_temperature_scaled = X_test[:, -1, 1]

last_temperature = target_scaler.inverse_transform(
    last_temperature_scaled.reshape(-1, 1)
).flatten()

baseline_pred = np.repeat(
    last_temperature[:, np.newaxis],
    y_test.shape[1],
    axis=1
)

baseline_mae = mean_absolute_error(
    y_actual.flatten(),
    baseline_pred.flatten()
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        y_actual.flatten(),
        baseline_pred.flatten()
    )
)

# --------------------------------------------------
# 5. Horizon-wise evaluation
# --------------------------------------------------

horizon_results = []

for i in range(y_test.shape[1]):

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

    horizon_results.append({
        "Forecast Horizon (minutes)": (i + 1) * 10,
        "LSTM MAE": horizon_mae,
        "LSTM RMSE": horizon_rmse
    })

# --------------------------------------------------
# 6. Print results
# --------------------------------------------------

print("\n========== OVERALL TEST RESULTS ==========")

print(f"LSTM MAE:      {mae:.4f} °C")
print(f"LSTM RMSE:     {rmse:.4f} °C")

print("\n========== PERSISTENCE BASELINE ==========")

print(f"Baseline MAE:  {baseline_mae:.4f} °C")
print(f"Baseline RMSE: {baseline_rmse:.4f} °C")

print("\n========== HORIZON-WISE RESULTS ==========")

results_df = pd.DataFrame(horizon_results)

print(results_df.to_string(index=False))

# --------------------------------------------------
# 7. Save evaluation results
# --------------------------------------------------

Path("reports/evaluation").mkdir(
    parents=True,
    exist_ok=True
)

results_df.to_csv(
    "reports/evaluation/horizon_metrics.csv",
    index=False
)

overall_df = pd.DataFrame([
    {
        "Model": "LSTM",
        "MAE": mae,
        "RMSE": rmse
    },
    {
        "Model": "Persistence Baseline",
        "MAE": baseline_mae,
        "RMSE": baseline_rmse
    }
])

overall_df.to_csv(
    "reports/evaluation/overall_metrics.csv",
    index=False
)

# --------------------------------------------------
# 8. Actual vs predicted temperature plot
# --------------------------------------------------

plt.figure(figsize=(14, 5))

sample_count = min(300, len(y_actual))

plt.plot(
    y_actual[:sample_count, 0],
    label="Actual Temperature"
)

plt.plot(
    y_pred[:sample_count, 0],
    label="LSTM Prediction"
)

plt.title("Actual vs Predicted Temperature - 10 Minute Horizon")
plt.xlabel("Test Sequence")
plt.ylabel("Temperature (°C)")
plt.legend()
plt.tight_layout()

plt.savefig(
    "reports/evaluation/actual_vs_predicted.png",
    dpi=150
)

plt.close()

print("\nEvaluation completed.")
print("Results saved in reports/evaluation/")
