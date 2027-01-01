import numpy as np
import pandas as pd

def generate_sample_data(n=1000, seed=42):
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-01-01", periods=n, freq="min")
    sent = rng.lognormal(mean=8.0, sigma=0.45, size=n).astype(int)
    received = rng.lognormal(mean=8.2, sigma=0.48, size=n).astype(int)
    label = np.zeros(n, dtype=int)
    anomaly_idx = rng.choice(n, size=max(1, int(n * 0.08)), replace=False)
    sent[anomaly_idx] *= rng.integers(5, 12, size=len(anomaly_idx))
    received[anomaly_idx] *= rng.integers(4, 10, size=len(anomaly_idx))
    label[anomaly_idx] = 1
    return pd.DataFrame({
        "timestamp": timestamps,
        "bytes_sent": sent,
        "bytes_received": received,
        "label": label
    })
