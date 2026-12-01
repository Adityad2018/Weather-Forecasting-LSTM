import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Load univariate sequences
data = np.load(
    "data/processed/univariate_sequences.npz"
)

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

print("Training:", X_train.shape)
print("Validation:", X_val.shape)

# Build model
model = Sequential([
    Input(shape=(144, 1)),
    LSTM(64),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(6)
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="mse",
    metrics=["mae"]
)

model.summary()

# Create separate experiment folders
Path("models").mkdir(exist_ok=True)

Path(
    "reports/experiment_2"
).mkdir(parents=True, exist_ok=True)

# Callbacks
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "models/best_univariate_lstm.keras",
    monitor="val_loss",
    save_best_only=True
)

# Train
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=64,
    callbacks=[
        early_stopping,
        checkpoint
    ],
    shuffle=True,
    verbose=1
)

# Save model
model.save(
    "models/univariate_lstm_final.keras"
)

# Save history separately
np.savez(
    "reports/experiment_2/training_history.npz",
    loss=history.history["loss"],
    val_loss=history.history["val_loss"],
    mae=history.history["mae"],
    val_mae=history.history["val_mae"]
)

# Plot training history
plt.figure(figsize=(10, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("Experiment 2 - Univariate LSTM")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.tight_layout()

plt.savefig(
    "reports/experiment_2/training_loss.png",
    dpi=150
)

plt.close()

print("\nExperiment 2 training completed.")
