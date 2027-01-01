import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.metrics import precision_score, recall_score, f1_score

def add_rate_features(df):
    out = df.copy()
    for col, rate_col in [("bytes_sent", "bytes_sent_rate"), ("bytes_received", "bytes_received_rate")]:
        values = pd.to_numeric(out[col], errors="coerce").fillna(0).to_numpy(dtype=float)
        if "timestamp" in out:
            times = pd.to_datetime(out["timestamp"], errors="coerce")
            elapsed = times.diff().dt.total_seconds().to_numpy() / 60.0
            elapsed[0] = np.nan
            elapsed = np.where((elapsed <= 0) | ~np.isfinite(elapsed), 1.0, elapsed)
            delta = np.diff(values, prepend=values[0])
            rate = delta / elapsed
        else:
            rate = np.diff(values, prepend=values[0])
        out[rate_col] = np.nan_to_num(rate, nan=0.0, posinf=0.0, neginf=0.0)
    return out

def analyze_traffic(data, model_name="Isolation Forest", contamination=0.08):
    required = {"bytes_sent", "bytes_received"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))
    out = add_rate_features(data)
    features = ["bytes_sent", "bytes_received", "bytes_sent_rate", "bytes_received_rate"]
    x = out[features].replace([np.inf, -np.inf], np.nan).fillna(0)
    if model_name == "Isolation Forest":
        model = IsolationForest(contamination=contamination, random_state=42, n_estimators=150)
        pred = model.fit_predict(x)
    elif model_name == "Local Outlier Factor":
        neighbors = min(20, max(2, len(x)-1))
        model = LocalOutlierFactor(n_neighbors=neighbors, contamination=contamination)
        pred = model.fit_predict(x)
    else:
        model = OneClassSVM(kernel="rbf", nu=contamination, gamma="scale")
        pred = model.fit_predict(x)
    out["anomaly"] = (pred == -1).astype(int)
    metrics = {"precision": float("nan"), "recall": float("nan"), "f1": float("nan")}
    if "label" in out:
        labels = pd.to_numeric(out["label"], errors="coerce").fillna(0).astype(int)
        metrics = {
            "precision": precision_score(labels, out["anomaly"], zero_division=0),
            "recall": recall_score(labels, out["anomaly"], zero_division=0),
            "f1": f1_score(labels, out["anomaly"], zero_division=0),
        }
    return {"data": out, **metrics}
