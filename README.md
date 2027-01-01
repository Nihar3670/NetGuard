# NetGuard

A student-built educational dashboard for exploring network-traffic anomaly detection using Python and machine learning.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Input format

CSV files should include numeric `bytes_sent` and `bytes_received` columns. An optional `timestamp` column enables per-minute rate calculations. An optional `label` column (0 = normal, 1 = known synthetic anomaly) enables evaluation metrics.

## Methods

NetGuard compares Isolation Forest, Local Outlier Factor, and One-Class SVM. It also calculates finite-difference rates of change for sent and received bytes and includes those features in model input.

## Scope

This is an educational prototype. It analyzes uploaded or generated CSV telemetry; it does not capture live packets, scan networks, or establish that an anomaly is malicious. Use only synthetic or authorized data.

## Interface

The interface uses a restrained monochrome diagnostic-console theme. Green is reserved for numerical readouts.
