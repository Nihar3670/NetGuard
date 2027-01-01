import streamlit as st
import pandas as pd
import plotly.express as px
from detector import prepare_features, run_detector, evaluate_if_labeled
from data_generator import generate_sample_data

st.set_page_config(page_title="NetGuard", page_icon=None, layout="wide")

st.title("NetGuard")
st.write("Network traffic anomaly detection")
st.caption("Nihar Thakkar & Code4Impact | Clarksburg High School")
st.divider()
st.write(
    "NetGuard looks for unusual patterns in network traffic data. "
    "It uses machine-learning models and numerical rates of change to help identify records worth reviewing."
)

with st.sidebar:
    st.subheader("Settings")
    algorithm = st.selectbox(
        "Detection model",
        ["Isolation Forest", "Local Outlier Factor", "One-Class SVM"],
    )
    contamination = st.slider("Expected share of unusual records", 0.01, 0.25, 0.08, 0.01)
    st.caption("Only analyze data you own or are authorized to use.")

st.subheader("Traffic data")
left, right = st.columns([1, 2])
with left:
    if st.button("Use sample data"):
        st.session_state["traffic_df"] = generate_sample_data()
with right:
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded is not None:
    try:
        st.session_state["traffic_df"] = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read the file: {exc}")

df = st.session_state.get("traffic_df")
if df is None:
    st.info("Use the sample data or upload a CSV to begin.")
    st.write("For the calculus analysis, include a timestamp column and numeric bytes_sent and/or bytes_received columns.")
    st.stop()

st.write("Data preview")
st.dataframe(df.head(8), use_container_width=True, hide_index=True)
st.caption(f"{len(df):,} records")

if st.button("Run analysis"):
    try:
        features = prepare_features(df)
        detection, _ = run_detector(features, algorithm, contamination)
        output = df.copy()
        for col in features.columns:
            if col not in output.columns:
                output[col] = features[col].values
        output["anomaly_score"] = detection["anomaly_score"].values
        output["is_anomaly"] = detection["is_anomaly"].values
        st.session_state["results_df"] = output
        st.session_state["selected_model"] = algorithm
        st.success("Analysis finished.")
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")

result = st.session_state.get("results_df")
if result is not None:
    st.divider()
    st.subheader("Results")
    st.caption(f"Model: {st.session_state.get('selected_model', algorithm)}")
    total = len(result)
    flagged = int(result["is_anomaly"].sum())
    col1, col2, col3 = st.columns(3)
    col1.metric("Records checked", f"{total:,}")
    col2.metric("Records flagged", f"{flagged:,}")
    col3.metric("Flagged", f"{flagged / total:.1%}" if total else "—")

    st.write("Anomaly scores")
    score_fig = px.histogram(
        result,
        x="anomaly_score",
        nbins=30,
        labels={"anomaly_score": "Anomaly score"},
    )
    score_fig.update_layout(showlegend=False, title=None, margin=dict(t=10, b=10))
    st.plotly_chart(score_fig, use_container_width=True)

    if {"bytes_sent", "bytes_received"}.issubset(result.columns):
        st.write("Bytes sent and received")
        traffic_fig = px.scatter(
            result,
            x="bytes_sent",
            y="bytes_received",
            color=result["is_anomaly"].map({True: "Flagged", False: "Not flagged"}),
            labels={"color": "Detection", "bytes_sent": "Bytes sent", "bytes_received": "Bytes received"},
            opacity=0.65,
        )
        traffic_fig.update_layout(title=None, margin=dict(t=10, b=10))
        st.plotly_chart(traffic_fig, use_container_width=True)

    rate_cols = [c for c in ["bytes_sent_rate", "bytes_received_rate"] if c in result.columns]
    if rate_cols:
        st.subheader("Traffic rate of change")
        st.write(
            "The rate of change estimates how quickly the traffic volume changes between records. "
            "When timestamps are available, the rate is measured in bytes per minute."
        )
        if "timestamp" in result.columns:
            rate_data = result[["timestamp"] + rate_cols].copy()
            rate_data["timestamp"] = pd.to_datetime(rate_data["timestamp"], errors="coerce")
            rate_data = rate_data.dropna(subset=["timestamp"]).sort_values("timestamp").set_index("timestamp")
            st.line_chart(rate_data)
        else:
            st.line_chart(result[rate_cols].reset_index(drop=True))

    st.write("Records with the highest anomaly scores")
    st.dataframe(
        result.sort_values("anomaly_score", ascending=False).head(20),
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Download results as CSV",
        data=result.to_csv(index=False).encode("utf-8"),
        file_name="netguard_results.csv",
        mime="text/csv",
    )

    metrics = evaluate_if_labeled(result)
    if metrics is not None:
        st.subheader("Model evaluation")
        st.caption("These scores compare the model's flags with the label column in the uploaded data.")
        m1, m2, m3 = st.columns(3)
        m1.metric("Precision", f"{metrics['precision']:.3f}")
        m2.metric("Recall", f"{metrics['recall']:.3f}")
        m3.metric("F1 score", f"{metrics['f1']:.3f}")
    else:
        st.caption("No usable label column was found, so precision, recall, and F1 cannot be calculated.")

st.divider()
st.caption("NetGuard is a student-built educational project. A flagged record is unusual, not necessarily malicious.")
