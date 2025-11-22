import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple

def load_series(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "value" not in df.columns:
        raise ValueError("CSV must contain a 'value' column.")
    return df

def create_windows(values: np.ndarray, window_size: int, horizon: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Create sliding windows for supervised learning.

    values: 1D array of shape (n,)
    window_size: number of past steps used as input
    horizon: number of steps ahead to forecast (default 1)
    Returns: X, y
    """
    X, y = [], []
    for i in range(len(values) - window_size - horizon + 1):
        X.append(values[i:i+window_size])
        y.append(values[i+window_size:i+window_size+horizon])
    return np.array(X), np.array(y)

def train_val_test_split(values: np.ndarray, train_ratio=0.7, val_ratio=0.15):
    n = len(values)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    train = values[:train_end]
    val = values[train_end:val_end]
    test = values[val_end:]
    return train, val, test

def scale_series(train: np.ndarray, val: np.ndarray, test: np.ndarray):
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train.reshape(-1, 1)).flatten()
    val_scaled = scaler.transform(val.reshape(-1, 1)).flatten()
    test_scaled = scaler.transform(test.reshape(-1, 1)).flatten()
    return train_scaled, val_scaled, test_scaled, scaler
