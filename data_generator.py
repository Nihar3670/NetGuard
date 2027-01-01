import numpy as np
import pandas as pd

def generate_sample_data(n_normal=950, n_anomalies=50, seed=42):
    """Create fictional traffic telemetry; it is not captured from a real network."""
    rng = np.random.default_rng(seed)
    n = n_normal + n_anomalies
    normal = pd.DataFrame({
        "duration": rng.gamma(2.0, 2.0, n_normal),
        "bytes_sent": rng.lognormal(7.2, 0.65, n_normal),
        "bytes_received": rng.lognormal(7.5, 0.7, n_normal),
        "packets": rng.poisson(35, n_normal) + 1,
        "connection_rate": rng.gamma(2.0, 1.2, n_normal),
        "failed_connections": rng.poisson(0.4, n_normal),
        "label": 0
    })
    unusual = pd.DataFrame({
        "duration": rng.uniform(0.05, 35, n_anomalies),
        "bytes_sent": rng.lognormal(9.0, 1.0, n_anomalies),
        "bytes_received": rng.lognormal(9.1, 1.0, n_anomalies),
        "packets": rng.poisson(95, n_anomalies) + 1,
        "connection_rate": rng.gamma(4.0, 2.2, n_anomalies),
        "failed_connections": rng.poisson(4.0, n_anomalies),
        "label": 1
    })
    data = pd.concat([normal, unusual], ignore_index=True)
    data = data.sample(frac=1, random_state=seed).reset_index(drop=True)
    data["duration"] = data["duration"].round(3)
    for col in ["bytes_sent", "bytes_received", "connection_rate"]:
        data[col] = data[col].round(2)
    return data
