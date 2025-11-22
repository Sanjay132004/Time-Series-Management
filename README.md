# Advanced Time Series Forecasting with Neural Networks and Attention Mechanisms

This project implements advanced time series forecasting using recurrent neural networks (LSTMs and GRUs)
augmented with a simple self-attention mechanism. It is designed as a complete, ready‑to‑run project for
learning and academic submission.

## Main Features

- Synthetic non‑stationary time series dataset generation (trend + seasonality + noise)
- Data preprocessing (scaling, windowing into supervised format)
- Multiple models:
  - Baseline LSTM
  - Baseline GRU
  - LSTM + Attention mechanism
- Quantitative comparison of models using:
  - RMSE
  - MAE
  - MAPE
- Qualitative interpretation of attention weights for selected predictions
- Clean, modular code structure

## Project Structure

```text
time_series_attention_project/
├── requirements.txt
├── README.md
├── src/
│   ├── data_preprocessing.py
│   ├── models.py
│   ├── train.py
│   └── evaluate.py
├── data/
│   └── generate_dataset.py
├── results/
│   ├── metrics.json
│   ├── sample_predictions.csv
│   └── attention_example.png
└── notebooks/
    └── time_series_with_attention.ipynb
```

## How to Run (Command Line)

1. Create and activate a virtual environment (recommended).

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Generate the dataset:

```bash
python data/generate_dataset.py
```

4. Train models and save results:

```bash
python src/train.py
```

5. Evaluate models and visualize results:

```bash
python src/evaluate.py
```

All metrics and plots will be stored in the `results/` folder.

## How to Use the Notebook

Open the notebook:

```bash
jupyter notebook notebooks/time_series_with_attention.ipynb
```

Then run all cells in order. The notebook walks through:

- Dataset generation and visualization
- Preprocessing and windowing
- Model definition (LSTM, GRU, Attention)
- Training and evaluation
- Attention weight visualization and interpretation
```

