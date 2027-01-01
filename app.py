import streamlit as st
import pandas as pd
import plotly.express as px
from datetime import datetime, timezone
from detector import prepare_features, run_detector, evaluate_if_labeled
from data_generator import generate_sample_data

st.set_page_config(page_title="NETGUARD // Network Diagnostics", page_icon=None, layout="wide")

# A deliberately restrained, old-school diagnostics-console interface.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600;700&display=swap');
:root { --ng-bg:#090d0b; --ng-panel:#0e1511; --ng-line:#26352b; --ng-text:#c5cec7; --ng-muted:#77847a; --ng-num:#a9e6a9; }
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background:var(--ng-bg); color:var(--ng-text); }
[data-testid="stHeader"] { background:var(--ng-bg); }
[data-testid="stSidebar"] { background:#0b110d; border-right:1px solid var(--ng-line); }
[data-testid="stAppViewContainer"] * { font-family:'IBM Plex Mono', 'Courier New', monospace !important; }
.block-container { max-width: 1600px; padding-top:1.35rem; padding-bottom:2rem; }
[data-testid="stMarkdownContainer"] p, label, small { color:var(--ng-text); }
.ng-banner { border:1px solid var(--ng-line); background:#0b120e; padding:17px 20px; margin-bottom:12px; }
.ng-brand { font-size:25px; font-weight:700; letter-spacing:3px; color:#e0e8e1; }
.ng-sub { color:var(--ng-muted); font-size:11px; letter-spacing:1.5px; margin-top:5px; }
.ng-status { border-top:1px solid var(--ng-line); margin-top:13px; padding-top:10px; color:var(--ng-muted); font-size:11px; }
.ng-panel { border:1px solid var(--ng-line); background:var(--ng-panel); padding:12px 14px; min-height:92px; }
.ng-panel-title { color:#8d9a90; font-size:11px; letter-spacing:1.5px; border-bottom:1px solid var(--ng-line); padding-bottom:7px; margin-bottom:10px; }
.ng-value { color:var(--ng-num); font-size:25px; font-weight:600; line-height:1.3; }
.ng-small { color:var(--ng-muted); font-size:10px; margin-top:4px; }
.ng-section { color:#d2dbd4; font-size:14px; letter-spacing:1.5px; border-bottom:1px solid var(--ng-line); padding:7px 0; margin:15px 0 10px; }
.ng-line { color:var(--ng-muted); font-size:11px; border-bottom:1px dotted #1d2a21; padding:5px 0; }
.ng-line b { color:var(--ng-num); font-weight:500; }
.stButton > button, .stDownloadButton > button { background:#111a14 !important; color:#d2ddd4 !important; border:1px solid #46564a !important; border-radius:2px !important; padding:7px 13px !important; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color:#9bc69f !important; color:#baf0bd !important; }
[data-baseweb="select"] > div, [data-testid="stFileUploaderDropzone"] { background:#0c130e !important; border:1px solid #344238 !important; border-radius:2px !important; }
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] { background:#a9e6a9 !important; }
[data-testid="stDataFrame"] { border:1px solid var(--ng-line); }
[data-testid="stMetric"] { background:#0e1511; border:1px solid var(--ng-line); padding:10px 12px; }
[data-testid="stMetricLabel"] { color:#849187 !important; }
[data-testid="stMetricValue"] { color:var(--ng-num) !important; }
[data-testid="stAlert"] { background:#101a13 !important; border:1px solid #344638 !important; color:#cbd7cd !important; }
hr { border-color:var(--ng-line) !important; }
[data-testid="stPlotlyChart"] { border:1px solid var(--ng-line); padding:6px; background:#0b120e; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
st.markdown(f"""
<div class="ng-banner">
  <div class="ng-brand">NETGUARD <span style="color:#819087;font-size:13px;letter-spacing:1px">/ NETWORK DIAGNOSTICS</span></div>
  <div class="ng-sub">TRAFFIC ANALYSIS CONSOLE &nbsp; | &nbsp; STUDENT RESEARCH BUILD &nbsp; | &nbsp; N. THAKKAR</div>
  <div class="ng-status">SYSTEM TIME: {now} &nbsp;&nbsp; MODE: OFFLINE CSV ANALYSIS &nbsp;&nbsp; STATUS: <span style="color:#a9e6a9">READY</span></div>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### CONTROL PANEL")
    st.markdown('<div class="ng-line">CONFIGURATION / DETECTOR</div>', unsafe_allow_html=True)
    algorithm = st.selectbox("Detection model", ["Isolation Forest", "Local Outlier Factor", "One-Class SVM"])
    contamination = st.slider("Expected share of unusual records", 0.01, 0.25, 0.08, 0.01)
    st.markdown('<div class="ng-line">INPUT POLICY</div>', unsafe_allow_html=True)
    st.caption("Analyze only traffic data you own or are authorized to use.")
    st.markdown('<div class="ng-line">BUILD INFO</div><div class="ng-small">NETGUARD / 0.3<br>Python · pandas · scikit-learn<br>Code4Impact / Clarksburg HS</div>', unsafe_allow_html=True)

# Compact system readout across the top.
df = st.session_state.get("traffic_df")
record_count = len(df) if df is not None else 0
last_result = st.session_state.get("results_df")
flag_count = int(last_result["is_anomaly"].sum()) if last_result is not None else 0
cols = st.columns(4)
readouts = [("INPUT RECORDS", f"{record_count:,}" if df is not None else "--", "CSV ROW COUNT"),
            ("DETECTION ENGINE", "READY", algorithm.upper()),
            ("FLAGGED RECORDS", f"{flag_count:,}" if last_result is not None else "--", "LATEST ANALYSIS"),
            ("DATA SOURCE", "LOADED" if df is not None else "WAITING", "LOCAL FILE / SAMPLE")]
for col, (heading, value, note) in zip(cols, readouts):
    with col:
        st.markdown(f'<div class="ng-panel"><div class="ng-panel-title">{heading}</div><div class="ng-value">{value}</div><div class="ng-small">{note}</div></div>', unsafe_allow_html=True)

st.markdown('<div class="ng-section">01 / TRAFFIC INPUT</div>', unsafe_allow_html=True)
left, right = st.columns([1, 2.3])
with left:
    if st.button("LOAD SAMPLE TELEMETRY", use_container_width=True):
        st.session_state["traffic_df"] = generate_sample_data()
        st.session_state.pop("results_df", None)
        st.rerun()
with right:
    uploaded = st.file_uploader("IMPORT CSV TELEMETRY", type=["csv"], label_visibility="collapsed")
    if uploaded is not None:
        try:
            st.session_state["traffic_df"] = pd.read_csv(uploaded)
            st.session_state.pop("results_df", None)
        except Exception as exc:
            st.error(f"CSV READ ERROR: {exc}")

df = st.session_state.get("traffic_df")
if df is None:
    st.markdown('<div class="ng-panel"><div class="ng-panel-title">INPUT STATUS</div><div class="ng-value" style="font-size:16px">NO DATASET IN MEMORY</div><div class="ng-small">Load the sample telemetry or import an authorized CSV file to begin analysis.</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="ng-section">02 / DATA REQUIREMENTS</div><div class="ng-line">SUPPORTED INPUT: CSV WITH NUMERIC TRAFFIC FEATURES</div><div class="ng-line">RATE ANALYSIS: timestamp + bytes_sent and/or bytes_received</div><div class="ng-line">OUTPUT: anomaly score, flag, traffic rate-of-change, optional label metrics</div>', unsafe_allow_html=True)
    st.stop()

st.markdown('<div class="ng-section">02 / DATASET INSPECTION</div>', unsafe_allow_html=True)
info1, info2, info3, info4 = st.columns(4)
info1.metric("ROWS", f"{len(df):,}")
info2.metric("COLUMNS", f"{len(df.columns):,}")
info3.metric("NUMERIC FIELDS", f"{len(df.select_dtypes(include='number').columns):,}")
info4.metric("MISSING CELLS", f"{int(df.isna().sum().sum()):,}")
with st.expander("VIEW RAW DATA / FIRST 12 RECORDS", expanded=True):
    st.dataframe(df.head(12), use_container_width=True, hide_index=True)

st.markdown('<div class="ng-section">03 / ANALYSIS EXECUTION</div>', unsafe_allow_html=True)
run_col, hint_col = st.columns([1, 3])
with run_col:
    run_clicked = st.button("EXECUTE DETECTION", type="primary", use_container_width=True)
with hint_col:
    st.markdown('<div class="ng-line">ENGINE: <b>SUPERVISED LABELS NOT REQUIRED</b> &nbsp; / &nbsp; MODEL: <b>UNSUPERVISED ANOMALY DETECTION</b></div>', unsafe_allow_html=True)
if run_clicked:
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
        st.success("ANALYSIS COMPLETE / RESULTS UPDATED")
    except Exception as exc:
        st.error(f"ANALYSIS ERROR: {exc}")

result = st.session_state.get("results_df")
if result is not None:
    total = len(result)
    flagged = int(result["is_anomaly"].sum())
    st.markdown('<div class="ng-section">04 / DETECTION SUMMARY</div>', unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    a.metric("RECORDS ANALYZED", f"{total:,}")
    b.metric("RECORDS FLAGGED", f"{flagged:,}")
    c.metric("FLAG RATE", f"{flagged / total:.1%}" if total else "--")
    d.metric("MODEL", st.session_state.get("selected_model", algorithm).upper())

    st.markdown('<div class="ng-section">05 / SIGNAL ANALYSIS</div>', unsafe_allow_html=True)
    chart1, chart2 = st.columns(2)
    with chart1:
        st.markdown('<div class="ng-line">ANOMALY SCORE DISTRIBUTION</div>', unsafe_allow_html=True)
        score_fig = px.histogram(result, x="anomaly_score", nbins=32)
        score_fig.update_traces(marker_color="#a9e6a9", marker_line_color="#0b120e", marker_line_width=1)
        score_fig.update_layout(template="plotly_dark", paper_bgcolor="#0b120e", plot_bgcolor="#0b120e", font=dict(family="IBM Plex Mono", color="#c5cec7", size=10), showlegend=False, margin=dict(l=35,r=15,t=15,b=35), xaxis_title="NORMALIZED SCORE", yaxis_title="RECORD COUNT")
        st.plotly_chart(score_fig, use_container_width=True)
    with chart2:
        st.markdown('<div class="ng-line">TRAFFIC VOLUME RELATIONSHIP</div>', unsafe_allow_html=True)
        if {"bytes_sent", "bytes_received"}.issubset(result.columns):
            plot_data = result.copy()
            plot_data["Detection"] = plot_data["is_anomaly"].map({True:"FLAGGED", False:"NORMAL"})
            traffic_fig = px.scatter(plot_data, x="bytes_sent", y="bytes_received", color="Detection", color_discrete_map={"FLAGGED":"#a9e6a9", "NORMAL":"#66736a"}, opacity=.7)
            traffic_fig.update_layout(template="plotly_dark", paper_bgcolor="#0b120e", plot_bgcolor="#0b120e", font=dict(family="IBM Plex Mono", color="#c5cec7", size=10), margin=dict(l=35,r=15,t=15,b=35), xaxis_title="BYTES SENT", yaxis_title="BYTES RECEIVED", legend_title="")
            st.plotly_chart(traffic_fig, use_container_width=True)
        else:
            st.info("Both bytes_sent and bytes_received are required for this plot.")

    rate_cols = [c for c in ["bytes_sent_rate", "bytes_received_rate"] if c in result.columns]
    if rate_cols:
        st.markdown('<div class="ng-section">06 / NUMERICAL RATE-OF-CHANGE</div>', unsafe_allow_html=True)
        st.caption("Finite differences estimate traffic change between consecutive records. With timestamps, rates are expressed in bytes per minute; otherwise, per record.")
        rate_data = result.copy()
        if "timestamp" in rate_data.columns:
            rate_data["timestamp"] = pd.to_datetime(rate_data["timestamp"], errors="coerce")
            rate_data = rate_data.dropna(subset=["timestamp"]).sort_values("timestamp").set_index("timestamp")
        else:
            rate_data = rate_data.reset_index(drop=True)
        st.line_chart(rate_data[rate_cols], height=230)

    st.markdown('<div class="ng-section">07 / HIGHEST-SCORING RECORDS</div>', unsafe_allow_html=True)
    st.dataframe(result.sort_values("anomaly_score", ascending=False).head(25), use_container_width=True, hide_index=True)
    st.download_button("EXPORT ANALYSIS CSV", data=result.to_csv(index=False).encode("utf-8"), file_name="netguard_results.csv", mime="text/csv")

    metrics = evaluate_if_labeled(result)
    if metrics is not None:
        st.markdown('<div class="ng-section">08 / LABEL-BASED EVALUATION</div>', unsafe_allow_html=True)
        st.caption("Metrics compare model flags with the dataset's supplied label column. They are only meaningful when labels represent reliable ground truth.")
        m1, m2, m3 = st.columns(3)
        m1.metric("PRECISION", f"{metrics['precision']:.3f}")
        m2.metric("RECALL", f"{metrics['recall']:.3f}")
        m3.metric("F1 SCORE", f"{metrics['f1']:.3f}")

st.markdown('<div class="ng-status">NETGUARD / EDUCATIONAL NETWORK-TRAFFIC ANALYSIS &nbsp; | &nbsp; A FLAG INDICATES AN UNUSUAL PATTERN, NOT PROOF OF MALICIOUS ACTIVITY. &nbsp; | &nbsp; Nihar Thakkar · Code4Impact · Clarksburg High School</div>', unsafe_allow_html=True)
