import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dropout, Dense
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

np.random.seed(42)
tf.random.set_seed(42)

# Load univariate sequences
data = np.load("data/processed/univariate_sequences.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

# Last observed temperature in scaled units
last_train = X_train[:, -1, 0].reshape(-1, 1)
last_val = X_val[:, -1, 0].reshape(-1, 1)

# Calculate residual targets
y_train_residual = y_train - last_train
y_val_residual = y_val - last_val

# Build model
model = Sequential([
    Input(shape=(144, 1)),
    LSTM(64),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(6)
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="mse",
    metrics=["mae"]
)

model.summary()

Path("models").mkdir(exist_ok=True)
Path("reports/experiment_4").mkdir(
    parents=True,
    exist_ok=True
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "models/best_residual_lstm.keras",
    monitor="val_loss",
    save_best_only=True
)

history = model.fit(
    X_train,
    y_train_residual,
    validation_data=(X_val, y_val_residual),
    epochs=30,
    batch_size=64,
    callbacks=[early_stopping, checkpoint],
    shuffle=True,
    verbose=1
)

model.save("models/residual_lstm_final.keras")

np.savez(
    "reports/experiment_4/training_history.npz",
    loss=history.history["loss"],
    val_loss=history.history["val_loss"],
    mae=history.history["mae"],
    val_mae=history.history["val_mae"]
)

# Plot training history
plt.figure(figsize=(9, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Residual LSTM Training History")
plt.legend()
plt.grid(True)

plt.savefig(
    "reports/experiment_4/training_loss.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Experiment 4 training completed.")
