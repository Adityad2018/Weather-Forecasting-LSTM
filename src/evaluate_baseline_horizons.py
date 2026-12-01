import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

data = np.load("data/processed/univariate_sequences.npz")

X_test = data["X_test"]
y_test = data["y_test"]

# Last observed temperature is the second feature
# in the multivariate dataset, but here X_test is univariate.
# Therefore, the last temperature is the final input value.
last_temperature_scaled = X_test[:, -1, 0]

# Repeat last observed temperature for all six horizons
pred_scaled = np.repeat(
    last_temperature_scaled.reshape(-1, 1),
    6,
    axis=1
)

# Inverse transform using the training-fitted scaler
import joblib

scaler = joblib.load("models/univariate_target_scaler.pkl")

y_actual = scaler.inverse_transform(
    y_test.reshape(-1, 1)
).reshape(y_test.shape)

y_pred = scaler.inverse_transform(
    pred_scaled.reshape(-1, 1)
).reshape(pred_scaled.shape)

results = []

for i in range(6):
    mae = mean_absolute_error(y_actual[:, i], y_pred[:, i])
    rmse = np.sqrt(mean_squared_error(y_actual[:, i], y_pred[:, i]))

    results.append({
        "Horizon": f"{(i + 1) * 10} minutes",
        "MAE": mae,
        "RMSE": rmse
    })

df = pd.DataFrame(results)

print("\nPERSISTENCE BASELINE — HORIZON-WISE RESULTS")
print(df.to_string(index=False))

df.to_csv(
    "reports/evaluation/baseline_horizon_metrics.csv",
    index=False
)

print("\nSaved baseline horizon metrics.")
