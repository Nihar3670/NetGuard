import streamlit as st
import pandas as pd
import plotly.express as px
from detector import prepare_features, run_detector, evaluate_if_labeled
from data_generator import generate_sample_data

st.set_page_config(page_title="NetGuard", page_icon="🛡️", layout="wide")
st.title("🛡️ NetGuard")
st.markdown("**Nihar Thakkar & Code4Impact**  \nClarksburg High School")
st.caption("A defensive network-traffic anomaly detection demo using synthetic or authorized CSV data.")
st.markdown("NetGuard also estimates **traffic rates of change** using numerical derivatives (finite differences). With timestamps, rates are measured per minute.")

with st.sidebar:
    st.header("Detection settings")
    algorithm = st.selectbox("Model", ["Isolation Forest", "Local Outlier Factor", "One-Class SVM"])
    contamination = st.slider("Expected anomaly share", 0.01, 0.25, 0.08, 0.01)
    st.markdown("---")
    st.caption("Use only data you own or are authorized to analyze. This demo does not monitor live networks.")

st.subheader("1. Load traffic data")
col1, col2 = st.columns(2)
with col1:
    if st.button("Generate sample dataset", use_container_width=True):
        st.session_state["traffic_df"] = generate_sample_data()
with col2:
    uploaded = st.file_uploader("Or upload a CSV", type=["csv"])

if uploaded is not None:
    try:
        st.session_state["traffic_df"] = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read the CSV: {exc}")

df = st.session_state.get("traffic_df")
if df is None:
    st.info("Click **Generate sample dataset** to explore NetGuard, or upload a CSV with numeric traffic features.")
    st.markdown("Expected columns include numeric fields such as `duration`, `bytes_sent`, `bytes_received`, `packets`, and `connection_rate`. A `timestamp` column lets NetGuard calculate rates per minute.")
    st.stop()

st.write("Preview")
st.dataframe(df.head(10), use_container_width=True)
st.caption(f"{len(df):,} records · {len(df.columns)} columns")

if st.button("Analyze traffic", type="primary"):
    try:
        features = prepare_features(df)
        results, model = run_detector(features, algorithm, contamination)
        output = df.copy()
        for feature_name in features.columns:
            if feature_name not in output.columns:
                output[feature_name] = features[feature_name].values
        output["anomaly_score"] = results["anomaly_score"].values
        output["is_anomaly"] = results["is_anomaly"].values
        st.session_state["results_df"] = output
        st.session_state["feature_columns"] = list(features.columns)
        st.session_state["feature_data"] = features
        st.success("Analysis complete.")
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")

result = st.session_state.get("results_df")
if result is not None:
    st.subheader("2. Findings")
    total = len(result)
    flagged = int(result["is_anomaly"].sum())
    a, b, c = st.columns(3)
    a.metric("Records analyzed", f"{total:,}")
    b.metric("Flagged records", f"{flagged:,}")
    c.metric("Flagged share", f"{flagged / total:.1%}" if total else "—")

    fig = px.histogram(result, x="anomaly_score", color="is_anomaly",
                       title="Anomaly score distribution",
                       labels={"anomaly_score": "Anomaly score", "is_anomaly": "Flagged"})
    st.plotly_chart(fig, use_container_width=True)

    numeric = result.select_dtypes(include="number")
    if {"bytes_sent", "bytes_received"}.issubset(numeric.columns):
        scatter = px.scatter(result, x="bytes_sent", y="bytes_received",
                             color="is_anomaly", hover_data=["anomaly_score"],
                             title="Traffic volume: sent vs. received")
        st.plotly_chart(scatter, use_container_width=True)

    rate_columns = [c for c in ["bytes_sent_rate", "bytes_received_rate"] if c in result.columns]
    if rate_columns:
        st.markdown("### 3. Calculus: traffic rate of change")
        st.caption("These numerical derivatives estimate how quickly traffic volume changes. Units are bytes per minute when timestamps are available; otherwise, bytes per row.")
        rate_long = result[["timestamp", *rate_columns]].melt(id_vars="timestamp", var_name="measurement", value_name="rate") if "timestamp" in result.columns else result[rate_columns].reset_index(names="record").melt(id_vars="record", var_name="measurement", value_name="rate")
        x_axis = "timestamp" if "timestamp" in result.columns else "record"
        rate_fig = px.line(rate_long, x=x_axis, y="rate", color="measurement", title="Estimated traffic rate of change")
        st.plotly_chart(rate_fig, use_container_width=True)

    st.markdown("### Highest-scoring records")
    st.dataframe(result.sort_values("anomaly_score", ascending=False).head(20),
                 use_container_width=True)

    st.download_button("Download analyzed CSV",
                       data=result.to_csv(index=False).encode("utf-8"),
                       file_name="netguard_results.csv", mime="text/csv")

    metrics = evaluate_if_labeled(result)
    if metrics:
        st.subheader("4. Evaluation")
        st.caption("Metrics are shown only when the uploaded data contains a ground-truth `label` column (1 = anomaly, 0 = normal).")
        m1, m2, m3 = st.columns(3)
        m1.metric("Precision", f"{metrics['precision']:.3f}")
        m2.metric("Recall", f"{metrics['recall']:.3f}")
        m3.metric("F1 score", f"{metrics['f1']:.3f}")
    else:
        st.info("No ground-truth `label` column found. Detection results are exploratory flags, not verified attack classifications.")

st.markdown("---")
st.caption("NetGuard is an educational prototype. An anomaly is not proof of malicious activity; investigate alerts in context.")
