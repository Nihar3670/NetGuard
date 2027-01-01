import numpy as np
import pandas as pd


def generate_sample_data(n_normal=950, n_anomalies=50, seed=42):
    """Create fictional, time-ordered traffic telemetry with sudden traffic spikes."""
    rng = np.random.default_rng(seed)
    n = n_normal + n_anomalies

    data = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=n, freq="min", tz="UTC"),
        "duration": rng.gamma(2.0, 2.0, n),
        "bytes_sent": rng.lognormal(7.2, 0.35, n),
        "bytes_received": rng.lognormal(7.5, 0.35, n),
        "packets": rng.poisson(35, n) + 1,
        "connection_rate": rng.gamma(2.0, 1.2, n),
        "failed_connections": rng.poisson(0.4, n),
        "label": 0
    })

    anomaly_positions = rng.choice(np.arange(2, n), size=n_anomalies, replace=False)
    data.loc[anomaly_positions, "label"] = 1
    data.loc[anomaly_positions, "bytes_sent"] *= rng.uniform(8, 18, n_anomalies)
    data.loc[anomaly_positions, "bytes_received"] *= rng.uniform(7, 16, n_anomalies)
    data.loc[anomaly_positions, "packets"] = rng.poisson(110, n_anomalies) + 1
    data.loc[anomaly_positions, "connection_rate"] *= rng.uniform(4, 9, n_anomalies)
    data.loc[anomaly_positions, "failed_connections"] += rng.poisson(4, n_anomalies)

    data["duration"] = data["duration"].round(3)
    for col in ["bytes_sent", "bytes_received", "connection_rate"]:
        data[col] = data[col].round(2)
    return data
