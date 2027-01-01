import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import precision_score, recall_score, f1_score


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare numeric features and add finite-difference traffic rates.

    If a timestamp column exists, rates are measured per minute. Otherwise,
    rates are measured per record, assuming rows are in time order.
    """
    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    numeric = df.select_dtypes(include=[np.number]).drop(columns=["label"], errors="ignore").copy()
    if numeric.shape[1] == 0:
        raise ValueError("The CSV needs at least one numeric feature column.")

    timestamp_col = next((c for c in df.columns if c.lower() in {"timestamp", "time", "datetime"}), None)
    time_values = None
    if timestamp_col is not None:
        parsed = pd.to_datetime(df[timestamp_col], errors="coerce", utc=True)
        if parsed.notna().all():
            seconds = parsed.astype("int64").to_numpy(dtype=float) / 1e9
            elapsed = np.diff(seconds, prepend=np.nan) / 60.0
            elapsed[0] = np.nan
            elapsed[~np.isfinite(elapsed) | (elapsed <= 0)] = np.nan
            time_values = elapsed

    # A numerical derivative approximates the instantaneous rate of change.
    # For timestamped data, the denominator is elapsed minutes; otherwise,
    # one row is treated as one sampling interval.
    for source, target in [("bytes_sent", "bytes_sent_rate"),
                           ("bytes_received", "bytes_received_rate")]:
        if source in numeric.columns:
            changes = numeric[source].diff().to_numpy(dtype=float)
            if time_values is not None:
                changes = changes / time_values
            numeric[target] = changes

    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    numeric = numeric.dropna(axis=1, how="all")
    if numeric.shape[1] == 0:
        raise ValueError("No numeric columns contain usable values.")
    return numeric


def run_detector(features: pd.DataFrame, algorithm: str, contamination: float):
    """Return normalized anomaly scores (higher means more unusual) and flags."""
    if len(features) < 5:
        raise ValueError("Please provide at least 5 records.")

    if algorithm == "Isolation Forest":
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            IsolationForest(contamination=contamination, random_state=42, n_estimators=200)
        )
        model.fit(features)
        estimator = model[-1]
        imputed = model[0].transform(features)
        raw = -estimator.score_samples(imputed)
        predictions = estimator.predict(imputed)
    elif algorithm == "Local Outlier Factor":
        n_neighbors = min(20, max(2, len(features) - 1))
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        x = scaler.fit_transform(imputer.fit_transform(features))
        estimator = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination)
        predictions = estimator.fit_predict(x)
        raw = -estimator.negative_outlier_factor_
        model = estimator
    elif algorithm == "One-Class SVM":
        pipeline = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            OneClassSVM(nu=contamination, kernel="rbf", gamma="scale")
        )
        pipeline.fit(features)
        imputed_scaled = pipeline[:-1].transform(features)
        estimator = pipeline[-1]
        raw = -estimator.score_samples(imputed_scaled)
        predictions = estimator.predict(imputed_scaled)
        model = pipeline
    else:
        raise ValueError("Unknown algorithm selected.")

    scores = pd.Series(raw, index=features.index, dtype=float)
    lo, hi = float(scores.min()), float(scores.max())
    normalized = (scores - lo) / (hi - lo) if hi > lo else scores * 0
    result = pd.DataFrame({
        "anomaly_score": normalized,
        "is_anomaly": pd.Series(predictions, index=features.index).eq(-1)
    })
    return result, model


def evaluate_if_labeled(result: pd.DataFrame):
    """Calculate metrics only when genuine ground-truth labels are present."""
    if "label" not in result.columns:
        return None
    y_true = pd.to_numeric(result["label"], errors="coerce")
    valid = y_true.isin([0, 1])
    if not valid.any():
        return None
    y_pred = result.loc[valid, "is_anomaly"].astype(int)
    y_true = y_true.loc[valid].astype(int)
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
