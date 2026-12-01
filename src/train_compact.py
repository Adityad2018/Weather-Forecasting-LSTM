import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

np.random.seed(42)
tf.random.set_seed(42)

data = np.load(
    "data/processed/univariate_sequences.npz"
)

X_train = data["X_train"]
y_train = data["y_train"]
X_val = data["X_val"]
y_val = data["y_val"]

model = Sequential([
    Input(shape=(144, 1)),
    LSTM(32),
    Dropout(0.2),
    Dense(16, activation="relu"),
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

Path("models").mkdir(exist_ok=True)
Path("reports/experiment_3").mkdir(
    parents=True,
    exist_ok=True
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "models/best_compact_lstm.keras",
    monitor="val_loss",
    save_best_only=True
)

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

model.save(
    "models/compact_lstm_final.keras"
)

np.savez(
    "reports/experiment_3/training_history.npz",
    loss=history.history["loss"],
    val_loss=history.history["val_loss"],
    mae=history.history["mae"],
    val_mae=history.history["val_mae"]
)

plt.figure(figsize=(10, 5))
plt.plot(history.history["loss"], label="Training")
plt.plot(history.history["val_loss"], label="Validation")
plt.title("Experiment 3 - Compact Univariate LSTM")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.tight_layout()

plt.savefig(
    "reports/experiment_3/training_loss.png",
    dpi=150
)

plt.close()

print("Experiment 3 training completed.")
