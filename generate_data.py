import numpy as np
import pandas as pd

def synthesize_series(length: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    trend = np.linspace(0, 5, length)
    season = 2 * np.sin(2 * np.pi * np.arange(length) / 50)
    noise = rng.normal(0, 0.5, size=length)
    series = trend + season + noise
    return pd.DataFrame({"value": series})

if __name__ == "__main__":
    df = synthesize_series()
    df.to_csv("data.csv", index=False)