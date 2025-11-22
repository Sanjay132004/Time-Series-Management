import numpy as np
import pandas as pd
import os

def generate_time_series(n_points: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic non‑stationary time series with trend, seasonality and noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_points)

    trend = 0.002 * t
    seasonality = 0.7 * np.sin(2 * np.pi * t / 50) + 0.3 * np.sin(2 * np.pi * t / 200)
    noise = 0.3 * rng.normal(size=n_points)

    value = 10 + trend + seasonality + noise
    df = pd.DataFrame({"time": t, "value": value})
    return df

def main():
    os.makedirs("data", exist_ok=True)
    df = generate_time_series()
    csv_path = os.path.join("data", "synthetic_series.csv")
    df.to_csv(csv_path, index=False)
    print(f"Dataset saved to {csv_path} with {len(df)} rows.")

if __name__ == "__main__":
    main()
