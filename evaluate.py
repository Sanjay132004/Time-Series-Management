import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error

from data_preprocessing import load_series, train_val_test_split, scale_series, create_windows
from models import build_lstm_model, build_gru_model, build_lstm_attention_model
from tensorflow.keras.models import load_model

RESULTS_DIR = os.path.join("results")
DATA_PATH = os.path.join("data", "synthetic_series.csv")


def mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100.0


def evaluate_models():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    df = load_series(DATA_PATH)
    values = df["value"].values.astype("float32")

    train, val, test = train_val_test_split(values)
    train_s, val_s, test_s, scaler = scale_series(train, val, test)

    window_size = 30
    horizon = 1

    # Create windows on combined train+val for training-like context, and on test for evaluation
    combined = np.concatenate([train_s, val_s])
    X_comb, y_comb = create_windows(combined, window_size, horizon)
    X_test, y_test = create_windows(np.concatenate([combined[-window_size:], test_s]), window_size, horizon)

    X_comb = X_comb[..., None]
    X_test = X_test[..., None]

    # Load models (or rebuild if not found)
    lstm_path = os.path.join(RESULTS_DIR, "lstm_model.h5")
    gru_path = os.path.join(RESULTS_DIR, "gru_model.h5")
    att_path = os.path.join(RESULTS_DIR, "lstm_attention_model.h5")

    if os.path.exists(lstm_path):
        lstm_model = load_model(lstm_path)
    else:
        lstm_model = build_lstm_model(window_size, horizon)
        lstm_model.fit(X_comb, y_comb, epochs=5, batch_size=32, verbose=0)

    if os.path.exists(gru_path):
        gru_model = load_model(gru_path)
    else:
        gru_model = build_gru_model(window_size, horizon)
        gru_model.fit(X_comb, y_comb, epochs=5, batch_size=32, verbose=0)

    if os.path.exists(att_path):
        att_model = load_model(att_path, compile=False)
    else:
        att_model = build_lstm_attention_model(window_size, horizon)
        att_model.fit(X_comb, y_comb, epochs=5, batch_size=32, verbose=0)

    # Predictions
    lstm_pred = lstm_model.predict(X_test).flatten()
    gru_pred = gru_model.predict(X_test).flatten()

    # Attention model outputs prediction and attention weights
    att_pred, att_weights = att_model.predict(X_test)
    att_pred = att_pred.flatten()

    # Inverse scale
    def inverse_scale(arr):
        arr = arr.reshape(-1, 1)
        arr = arr / scaler.scale_ + scaler.min_
        return arr.flatten()

    # build y_true for test (aligned with windows)
    _, _, test_only = train_val_test_split(values)
    # Note: y_test_s is scaled values; but metrics should be on original scale
    y_test_true_scaled = test_s[window_size:window_size+len(y_test)]
    y_true = inverse_scale(y_test_true_scaled)
    lstm_pred_true = inverse_scale(lstm_pred)
    gru_pred_true = inverse_scale(gru_pred)
    att_pred_true = inverse_scale(att_pred)

    metrics = {}
    for name, pred in [("LSTM", lstm_pred_true),
                       ("GRU", gru_pred_true),
                       ("LSTM_Attention", att_pred_true)]:

        rmse = np.sqrt(mean_squared_error(y_true, pred))
        mae = mean_absolute_error(y_true, pred)
        mape_val = mape(y_true, pred)

        metrics[name] = {
            "RMSE": float(rmse),
            "MAE": float(mae),
            "MAPE": float(mape_val)
        }

    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("Saved metrics to results/metrics.json")


    # Save sample predictions
    sample_df = pd.DataFrame({
        "y_true": y_true,
        "LSTM_pred": lstm_pred_true,
        "GRU_pred": gru_pred_true,
        "LSTM_Attention_pred": att_pred_true
    })
    sample_df.to_csv(os.path.join(RESULTS_DIR, "sample_predictions.csv"), index=False)
    print("Saved sample predictions to results/sample_predictions.csv")


    # Plot example with attention weights for first prediction
    idx = 0
    att_example = att_weights[idx].flatten()
    # get corresponding input window in original scale
    combined_values = np.concatenate([train_s, val_s, test_s])
    window_scaled = combined_values[len(train_s)+len(val_s) + window_size - len(y_test_true_scaled) + idx : 
                                    len(train_s)+len(val_s) + window_size - len(y_test_true_scaled) + idx + window_size]
    window_true = inverse_scale(window_scaled)

    fig, ax1 = plt.subplots()
    ax1.plot(range(window_size), window_true)
    ax1.set_xlabel("Time step (past window)")
    ax1.set_ylabel("Value (original scale)")
    ax2 = ax1.twinx()
    ax2.bar(range(window_size), att_example, alpha=0.3)
    ax2.set_ylabel("Attention weight")

    plt.title("Attention weights over past observations (example)")
    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "attention_example.png")
    plt.savefig(fig_path)
    plt.close()
    print(f"Saved attention example plot to {fig_path}")


if __name__ == "__main__":
    evaluate_models()
