# NetGuard

**Created by Nihar Thakkar & Code4Impact**  
Clarksburg High School

NetGuard is an educational, defensive network-traffic anomaly detection dashboard. It analyzes CSV telemetry that you own or are authorized to use. It does **not** capture live traffic, scan networks, or prove that an event is malicious.

## Features

- Synthetic, time-ordered sample traffic generator (fictional data)
- CSV upload
- Three unsupervised models: Isolation Forest, Local Outlier Factor, and One-Class SVM
- **Calculus-based rate-of-change analysis:** numerical derivatives estimate how quickly bytes sent and received change over time
- Anomaly score distribution and traffic-volume visualizations
- Downloadable results
- Precision, recall, and F1 when a ground-truth `label` column is present (`1` = anomaly, `0` = normal)

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Create a **public** GitHub repository named `NetGuard`.
2. Upload every file and the `data/` folder from this project.
3. In Streamlit Community Cloud, choose **Create app** and connect the repository.
4. Set the main file path to `app.py`, then deploy.

## CSV format

Include numeric feature columns such as `duration`, `bytes_sent`, `bytes_received`, `packets`, `connection_rate`, and `failed_connections`. A `timestamp` column is recommended and should identify the time of each record. Rows should be in chronological order.

A `label` column is optional and used only for evaluation. Use `0` for normal and `1` for anomaly. Do not include personal information, credentials, or sensitive network data.

## How the calculus feature works

For timestamped data, NetGuard estimates the rate of change of bytes sent and received using a finite-difference approximation:

`rate ≈ (current traffic volume - previous traffic volume) / elapsed minutes`

This is a numerical approximation to a derivative. If no timestamp is supplied, it calculates change per row, assuming each row is one equally spaced sample. It is not a continuous-time measurement.

## Limitations

Anomaly detection finds records that differ from the data pattern. Unusual does not automatically mean harmful, and normal-looking records are not guaranteed safe. Results depend on data quality, selected features, sampling intervals, and model settings. This is a learning prototype, not a production security product.


## Interface theme

The app uses Streamlit’s standard light layout with neutral colors and default controls.
