import os
import json
import numpy as np
from data_preprocessing import load_series, train_val_test_split, scale_series, create_windows
from models import build_lstm_model, build_gru_model, build_lstm_attention_model

RESULTS_DIR = os.path.join("results")
DATA_PATH = os.path.join("data", "synthetic_series.csv")

def train_and_save():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    df = load_series(DATA_PATH)
    values = df["value"].values.astype("float32")

    train, val, test = train_val_test_split(values)
    train_s, val_s, test_s, scaler = scale_series(train, val, test)

    window_size = 30
    horizon = 1

    X_train, y_train = create_windows(train_s, window_size, horizon)
    X_val, y_val = create_windows(np.concatenate([train_s[-window_size:], val_s]), window_size, horizon)

    X_train = X_train[..., None]
    X_val = X_val[..., None]

    # LSTM
    lstm_model = build_lstm_model(window_size, horizon)
    lstm_model.fit(X_train, y_train, epochs=10, batch_size=32,
                   validation_data=(X_val, y_val), verbose=2)
    lstm_model.save(os.path.join(RESULTS_DIR, "lstm_model.h5"))

    # GRU
    gru_model = build_gru_model(window_size, horizon)
    gru_model.fit(X_train, y_train, epochs=10, batch_size=32,
                  validation_data=(X_val, y_val), verbose=2)
    gru_model.save(os.path.join(RESULTS_DIR, "gru_model.h5"))

    # LSTM + Attention
    att_model = build_lstm_attention_model(window_size, horizon)
    # For attention model, we only care about prediction output during training
    att_model.fit(X_train, y_train, epochs=10, batch_size=32,
                  validation_data=(X_val, y_val), verbose=2)
    att_model.save(os.path.join(RESULTS_DIR, "lstm_attention_model.h5"))

    # Save scaler and config
    config = {
        "window_size": window_size,
        "horizon": horizon
    }
    np.save(os.path.join(RESULTS_DIR, "scaler_min.npy"), scaler.min_)
    np.save(os.path.join(RESULTS_DIR, "scaler_scale.npy"), scaler.scale_)
    with open(os.path.join(RESULTS_DIR, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

if __name__ == "__main__":
    train_and_save()
