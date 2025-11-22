# Advanced Time Series Forecasting with Neural Networks and Attention Mechanisms

## 1. Introduction

The goal of this project is to forecast a complex, non‑stationary time series using recurrent neural networks
(RNNs) with and without an attention mechanism, and to compare their performance using common error metrics.
We also qualitatively interpret the attention weights to understand which past observations the model focuses on
when making predictions.

## 2. Dataset

A synthetic time series is generated with the following components:

- Linear upward trend
- Short‑term seasonality (period 50)
- Long‑term seasonality (period 200)
- Gaussian noise

This mixture mimics properties of real‑world financial or environmental series while remaining fully reproducible.

## 3. Preprocessing

1. Split the series into train (70%), validation (15%) and test (15%).  
2. Apply Min‑Max scaling on the training set and transform validation and test sets with the same scaler.  
3. Convert the 1D series into supervised learning windows using a sliding window of 30 time steps to predict the
   next step (horizon = 1).

## 4. Model Architectures

### 4.1 LSTM Baseline

- Input: (window_size, 1)
- One LSTM layer with 64 units
- Dense output layer with linear activation

### 4.2 GRU Baseline

Same as the LSTM baseline but using a GRU layer instead of LSTM.

### 4.3 LSTM with Attention

- LSTM layer with `return_sequences=True` to produce a sequence of hidden states.
- Custom attention layer that learns a weight for each time step.
- Context vector computed as the weighted sum of hidden states.
- Dense layer mapping the context vector to the forecast.

The attention mechanism allows the model to place more emphasis on particular time steps within the input window,
improving interpretability.

## 5. Training

- Loss: Mean Squared Error (MSE)
- Optimizer: Adam
- Batch size: 32
- Epochs: 10 (can be increased for better accuracy)
- Early stopping can be added if desired.

## 6. Evaluation Metrics

For each model we compute the following on the test set (after inverting the scaling):

- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- Mean Absolute Percentage Error (MAPE)

The scores are saved to `results/metrics.json` for easy comparison and inclusion in reports.

## 7. Attention Interpretation

For a chosen test window we visualize:

- The original input values over the 30‑step window.
- The attention weights assigned to each step.

Typically, higher attention weights correlate with recent time steps and those near turning points in the
series. This provides a qualitative explanation of which past observations the model considered most important
when producing a given forecast.

The plot is saved as `results/attention_example.png`.

## 8. How to Extend

- Replace the synthetic dataset with any real time series (e.g., stock prices, electricity demand, weather).
- Increase the forecast horizon to predict multiple future steps.
- Add more advanced architectures (stacked RNNs, bidirectional RNNs, Transformer‑based models).
- Implement hyperparameter tuning (e.g., with KerasTuner or grid search).

## 9. Conclusion

This project demonstrates end‑to‑end time series forecasting with recurrent neural networks, an attention
mechanism, and rigorous quantitative and qualitative evaluation. The modular code structure and clear
documentation make it suitable for academic submission and further experimentation.
