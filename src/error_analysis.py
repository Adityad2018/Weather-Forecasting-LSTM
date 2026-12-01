import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

from sklearn.metrics import mean_absolute_error

# Load test data
data = np.load("data/processed/weather_sequences.npz")

X_test = data["X_test"]
y_test = data["y_test"]

# Load best model and scaler
model = tf.keras.models.load_model(
    "models/best_weather_lstm.keras"
)

scaler = joblib.load("models/target_scaler.pkl")

# Predict
pred_scaled = model.predict(X_test, verbose=1)

# Convert to Celsius
actual = scaler.inverse_transform(
    y_test.reshape(-1, 1)
).reshape(y_test.shape)

predicted = scaler.inverse_transform(
    pred_scaled.reshape(-1, 1)
).reshape(pred_scaled.shape)

# Calculate prediction errors
errors = predicted - actual

# Summary
print("\nPREDICTION BIAS BY HORIZON")

for i in range(6):
    print(
        f"{(i + 1) * 10} minutes | "
        f"Mean Error: {errors[:, i].mean():.4f} °C | "
        f"MAE: {mean_absolute_error(actual[:, i], predicted[:, i]):.4f} °C"
    )

# Compare actual and predicted average temperatures
print("\nAVERAGE TEMPERATURE")
print("Actual:", round(actual.mean(), 4))
print("Predicted:", round(predicted.mean(), 4))

# Save detailed error analysis
results = pd.DataFrame({
    "actual_10min": actual[:, 0],
    "predicted_10min": predicted[:, 0],
    "error_10min": errors[:, 0],
    "actual_60min": actual[:, 5],
    "predicted_60min": predicted[:, 5],
    "error_60min": errors[:, 5]
})

results.to_csv(
    "reports/evaluation/prediction_errors.csv",
    index=False
)

print("\nSaved prediction_errors.csv")
