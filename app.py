import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from detector import analyze_traffic
from data_generator import generate_sample_data

st.set_page_config(page_title="NETGUARD // TRAFFIC ANALYSIS", page_icon=None, layout="wide")

# Monochrome diagnostic-console styling. Numerical values are the only green accents.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&display=swap');
:root { --bg:#090b0d; --panel:#101316; --panel2:#0c0f11; --line:#30363b; --muted:#858d94; --text:#d8dde1; --green:#9bbf9b; }
html, body, [class*="css"] { font-family:'IBM Plex Mono', monospace !important; }
.stApp { background:var(--bg); color:var(--text); }
.block-container { max-width:1600px; padding-top:1.4rem; padding-bottom:2rem; }
h1,h2,h3,p,label,span,div { font-family:'IBM Plex Mono', monospace; }
h1 { font-size:1.45rem !important; letter-spacing:.08em; font-weight:600 !important; color:#e6e9eb; }
h2 { font-size:1rem !important; letter-spacing:.06em; color:#d8dde1; border-bottom:1px solid var(--line); padding-bottom:.55rem; }
h3 { font-size:.82rem !important; color:#aeb5ba; }
small, .stCaption { color:var(--muted) !important; }
[data-testid="stMetric"] { background:var(--panel); border:1px solid var(--line); padding:13px 15px; border-radius:2px; }
[data-testid="stMetricLabel"] { color:#929aa0 !important; font-size:.68rem !important; text-transform:uppercase; letter-spacing:.08em; }
[data-testid="stMetricValue"] { color:var(--green) !important; font-size:1.45rem !important; }
.stButton > button, .stDownloadButton > button { background:#171b1e !important; color:#dce1e4 !important; border:1px solid #555d63 !important; border-radius:2px !important; font-family:inherit !important; text-transform:uppercase; letter-spacing:.04em; font-size:.72rem !important; min-height:2.45rem; }
.stButton > button:hover, .stDownloadButton > button:hover { background:#22282c !important; border-color:#929ba2 !important; color:#fff !important; }
.stButton > button:focus, .stDownloadButton > button:focus { box-shadow:0 0 0 1px #a8b0b5 !important; }
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div, .stTextInput input, .stNumberInput input { background:#0d1012 !important; color:#dce1e4 !important; border:1px solid #42494e !important; border-radius:2px !important; }
div[data-baseweb="popover"] { background:#111518 !important; }
.stSlider [data-baseweb="slider"] div[role="slider"] { background:#aab2b7 !important; border-color:#aab2b7 !important; }
.stSlider [data-baseweb="slider"] div[data-testid="stTickBar"] { background:#51595e !important; }
.stFileUploader section { background:#0d1012 !important; border:1px dashed #555d63 !important; border-radius:2px !important; }
.stFileUploader button { background:#1a1f22 !important; color:#dce1e4 !important; border:1px solid #555d63 !important; border-radius:2px !important; }
div[data-testid="stAlert"] { background:#111518 !important; color:#cbd1d5 !important; border:1px solid #41494e !important; border-radius:2px !important; }
hr { border-color:#30363b !important; }
div[data-testid="stDataFrame"] { border:1px solid #30363b; }
[data-testid="stSidebar"] { background:#0d1012 !important; border-right:1px solid #30363b; }
[data-testid="stSidebar"] * { font-family:'IBM Plex Mono', monospace !important; }
.terminal-head { border:1px solid #343b40; background:#0d1012; padding:12px 15px; margin:0 0 14px 0; }
.terminal-kicker { color:#858d94; font-size:10px; letter-spacing:.13em; }
.terminal-title { color:#e1e5e8; font-size:18px; letter-spacing:.08em; margin-top:5px; }
.terminal-sub { color:#8c969d; font-size:11px; margin-top:5px; }
.readout { color:#9bbf9b; }
.panel { border:1px solid #30363b; background:#101316; padding:12px; min-height:82px; }
.panel-label { color:#838c92; font-size:10px; letter-spacing:.09em; }
.panel-value { color:#a8c8a5; font-size:22px; margin-top:8px; }
.panel-note { color:#737d84; font-size:10px; margin-top:3px; }
.logline { border-bottom:1px solid #20262a; padding:6px 0; color:#aeb6bb; font-size:11px; }
.logtime { color:#77828a; padding-right:12px; }
.footerline { border-top:1px solid #30363b; margin-top:24px; padding-top:9px; color:#68737a; font-size:10px; letter-spacing:.04em; }
</style>
""", unsafe_allow_html=True)

def metric_panel(label, value, note=""):
    st.markdown(f'<div class="panel"><div class="panel-label">{label}</div><div class="panel-value">{value}</div><div class="panel-note">{note}</div></div>', unsafe_allow_html=True)

st.markdown("""
<div class="terminal-head">
  <div class="terminal-kicker">SYSTEM / NETWORK OBSERVABILITY / LOCAL ANALYSIS</div>
  <div class="terminal-title">NETGUARD <span style="color:#727c82">//</span> TRAFFIC DIAGNOSTICS</div>
  <div class="terminal-sub">NIHAR THAKKAR &amp; CODE4IMPACT &nbsp;|&nbsp; CLARKSBURG HIGH SCHOOL</div>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### CONFIGURATION")
    st.markdown("---")
    model = st.selectbox("DETECTION ENGINE", ["Isolation Forest", "Local Outlier Factor", "One-Class SVM"])
    contamination = st.slider("EXPECTED ANOMALY RATE", 0.01, 0.20, 0.08, 0.01, format="%.2f")
    st.markdown("---")
    st.markdown("### INPUT SOURCE")
    uploaded = st.file_uploader("LOAD CSV TELEMETRY", type=["csv"])
    st.caption("Required numeric fields: bytes_sent, bytes_received. Optional: timestamp, label.")
    st.markdown("---")
    run = st.button("RUN ANALYSIS", use_container_width=True)
    sample = st.button("LOAD SAMPLE TELEMETRY", use_container_width=True)

if "traffic_df" not in st.session_state:
    st.session_state.traffic_df = None
if sample:
    st.session_state.traffic_df = generate_sample_data()
    st.session_state.analysis = None
if uploaded is not None:
    try:
        st.session_state.traffic_df = pd.read_csv(uploaded)
        st.session_state.analysis = None
    except Exception as e:
        st.error(f"CSV READ ERROR: {e}")

df = st.session_state.traffic_df
top = st.columns(4)
count = len(df) if df is not None else 0
sent = int(df["bytes_sent"].sum()) if df is not None and "bytes_sent" in df else 0
received = int(df["bytes_received"].sum()) if df is not None and "bytes_received" in df else 0
with top[0]: metric_panel("RECORDS LOADED", f"{count:,}", "telemetry rows")
with top[1]: metric_panel("TOTAL BYTES SENT", f"{sent:,}", "bytes")
with top[2]: metric_panel("TOTAL BYTES RECEIVED", f"{received:,}", "bytes")
with top[3]: metric_panel("ENGINE STATUS", "READY" if df is not None else "IDLE", "awaiting input" if df is None else "data loaded")
st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

left, right = st.columns([1.55, 1])
with left:
    st.markdown("## 01 / TELEMETRY BUFFER")
    if df is None:
        st.markdown('<div class="logline"><span class="logtime">03:00:00</span> no telemetry loaded</div><div class="logline"><span class="logtime">03:00:01</span> load a csv file or generate sample telemetry to begin</div><div class="logline"><span class="logtime">03:00:02</span> supported input: timestamp, bytes_sent, bytes_received, label</div>', unsafe_allow_html=True)
    else:
        st.caption(f"BUFFER SIZE: {len(df):,} ROWS  |  COLUMNS: {len(df.columns)}")
        st.dataframe(df.head(100), use_container_width=True, height=300)
with right:
    st.markdown("## 02 / SYSTEM LOG")
    status_lines = [
        ("INIT", "diagnostic interface initialized"),
        ("DATA", "waiting for telemetry buffer" if df is None else "telemetry buffer available"),
        ("MODEL", model.lower() + " selected"),
        ("RATE", "finite-difference features enabled"),
        ("SCOPE", "local csv analysis only"),
    ]
    for tag, msg in status_lines:
        st.markdown(f'<div class="logline"><span class="logtime">[{tag}]</span>{msg}</div>', unsafe_allow_html=True)
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    st.markdown("**PROCESSING SETTINGS**")
    st.caption(f"ENGINE: {model.upper()}")
    st.caption(f"CONTAMINATION: {contamination:.2%}")
    st.caption("MODE: OFFLINE / DEFENSIVE")

if run:
    if df is None:
        st.warning("NO INPUT DATA. LOAD A CSV OR SAMPLE TELEMETRY FIRST.")
    else:
        try:
            with st.spinner("PROCESSING TELEMETRY..."):
                st.session_state.analysis = analyze_traffic(df, model, contamination)
        except Exception as e:
            st.error(f"ANALYSIS ERROR: {e}")

result = st.session_state.get("analysis")
if result is not None:
    st.markdown("---")
    st.markdown("## 03 / DETECTION OUTPUT")
    scored = result["data"]
    flagged = int(scored["anomaly"].sum())
    pct = flagged / max(len(scored), 1) * 100
    c = st.columns(4)
    with c[0]: metric_panel("FLAGGED RECORDS", f"{flagged:,}", "model output")
    with c[1]: metric_panel("FLAG RATE", f"{pct:.1f}%", "of loaded records")
    with c[2]: metric_panel("PRECISION", f'{result.get("precision", float("nan")):.3f}', "synthetic labels only" if "label" in df else "not available")
    with c[3]: metric_panel("F1 SCORE", f'{result.get("f1", float("nan")):.3f}', "synthetic labels only" if "label" in df else "not available")

    chart_col, rate_col = st.columns(2)
    with chart_col:
        st.markdown("### TRAFFIC VOLUME")
        fig = go.Figure()
        x = scored["timestamp"] if "timestamp" in scored else np.arange(len(scored))
        fig.add_trace(go.Scatter(x=x, y=scored["bytes_sent"], name="bytes sent", line=dict(color="#aab2b7", width=1)))
        fig.add_trace(go.Scatter(x=x, y=scored["bytes_received"], name="bytes received", line=dict(color="#6f7a82", width=1)))
        flagged_rows = scored[scored["anomaly"] == 1]
        if len(flagged_rows):
            fx = flagged_rows["timestamp"] if "timestamp" in flagged_rows else flagged_rows.index
            fig.add_trace(go.Scatter(x=fx, y=flagged_rows["bytes_sent"], mode="markers", name="flagged", marker=dict(color="#a8c8a5", size=5)))
        fig.update_layout(template="plotly_dark", paper_bgcolor="#090b0d", plot_bgcolor="#101316", font=dict(family="IBM Plex Mono", color="#aeb6bb", size=10), margin=dict(l=10,r=10,t=10,b=10), height=300, legend=dict(orientation="h", y=1.12))
        fig.update_xaxes(gridcolor="#252c30", zerolinecolor="#252c30")
        fig.update_yaxes(gridcolor="#252c30", zerolinecolor="#252c30")
        st.plotly_chart(fig, use_container_width=True)
    with rate_col:
        st.markdown("### RATE OF CHANGE / BYTES PER MINUTE")
        fig2 = go.Figure()
        if "bytes_sent_rate" in scored:
            fig2.add_trace(go.Scatter(y=scored["bytes_sent_rate"], name="sent rate", line=dict(color="#a8c8a5", width=1)))
        if "bytes_received_rate" in scored:
            fig2.add_trace(go.Scatter(y=scored["bytes_received_rate"], name="received rate", line=dict(color="#aab2b7", width=1)))
        fig2.update_layout(template="plotly_dark", paper_bgcolor="#090b0d", plot_bgcolor="#101316", font=dict(family="IBM Plex Mono", color="#aeb6bb", size=10), margin=dict(l=10,r=10,t=10,b=10), height=300, legend=dict(orientation="h", y=1.12))
        fig2.update_xaxes(gridcolor="#252c30")
        fig2.update_yaxes(gridcolor="#252c30")
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### FLAGGED RECORDS")
    st.dataframe(scored[scored["anomaly"] == 1].head(250), use_container_width=True, height=260)
    st.download_button("EXPORT SCORED CSV", scored.to_csv(index=False).encode("utf-8"), "netguard_results.csv", "text/csv")
    st.caption("Anomaly flags indicate statistical outliers, not confirmed malicious activity. Metrics are meaningful only when the input includes reliable labels.")

st.markdown('<div class="footerline">NETGUARD / EDUCATIONAL PROTOTYPE / SYNTHETIC OR AUTHORIZED DATA ONLY / NO LIVE PACKET CAPTURE</div>', unsafe_allow_html=True)
