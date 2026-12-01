
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# 1. Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# 2. Load prepared sequences
data = np.load("data/processed/weather_sequences.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

print("Training input:", X_train.shape)
print("Training target:", y_train.shape)
print("Validation input:", X_val.shape)
print("Validation target:", y_val.shape)

# 3. Build LSTM architecture
model = Sequential([
    Input(shape=(144, 5)),
    LSTM(64, return_sequences=False),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(6)
])

# 4. Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="mse",
    metrics=["mae"]
)

model.summary()

# 5. Create output directories
Path("models").mkdir(exist_ok=True)
Path("reports/training").mkdir(parents=True, exist_ok=True)

# 6. Configure callbacks
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "models/best_weather_lstm.keras",
    monitor="val_loss",
    save_best_only=True
)

# 7. Train model
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=64,
    callbacks=[early_stopping, checkpoint],
    shuffle=True,
    verbose=1
)

# 8. Save final training history
model.save("models/weather_lstm_final.keras")

np.savez(
    "reports/training/training_history.npz",
    loss=history.history["loss"],
    val_loss=history.history["val_loss"],
    mae=history.history["mae"],
    val_mae=history.history["val_mae"]
)

# 9. Plot training and validation loss
plt.figure(figsize=(10, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("LSTM Training and Validation Loss")
plt.legend()
plt.grid(True)

plt.savefig(
    "reports/training/lstm_training_loss.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nLSTM training completed.")
print("Best model: models/best_weather_lstm.keras")

