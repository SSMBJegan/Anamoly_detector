import sys
import os

# ---------------- FIX IMPORT PATH ----------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from src.visualization.plotter import plot_anomalies

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Industrial Predictive Maintenance Dashboard",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------- GLOBAL UI SCALING ----------------
st.markdown(
    """
    <style>
    html, body, [class*="css"] {
        font-size: 17px;
    }
    h1 { font-size: 2.4rem; }
    h2 { font-size: 1.9rem; }
    h3 { font-size: 1.6rem; }
    .stMetric {
        padding: 18px;
        border-radius: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------- SIDEBAR ----------------
st.sidebar.title("⚙️ Dashboard Controls")
st.sidebar.markdown("Select dataset and industrial sensor")

dataset = st.sidebar.selectbox(
    "📂 Dataset",
    ["normal_results.csv", "spike_results.csv", "freeze_results.csv"]
)

sensor = st.sidebar.selectbox(
    "📡 Sensor",
    ["vibration_rms", "motor_current", "bearing_temperature"]
)

file_path = f"data/processed/{dataset}"

# ---------------- FILE CHECK ----------------
if not os.path.exists(file_path):
    st.error("❌ Processed dataset not found. Run `run_pipeline.py` first.")
    st.stop()

# ---------------- LOAD DATA ----------------
df = pd.read_csv(file_path)

total_samples = len(df)
total_anomalies = int(df["anomaly"].sum())
anomaly_percentage = round((total_anomalies / total_samples) * 100, 2)

# ---------------- SYSTEM STATUS ----------------
if anomaly_percentage == 0:
    status = "🟢 SYSTEM NORMAL"
    status_color = "green"
elif anomaly_percentage < 2:
    status = "🟡 WARNING"
    status_color = "orange"
else:
    status = "🔴 CRITICAL: FAULT DETECTED"
    status_color = "red"

# ---------------- HEADER ----------------
st.title("🏭 Industrial Sensor Anomaly Detection Dashboard")
st.markdown(
    "Real-time monitoring and anomaly detection for **predictive maintenance** using industrial sensor data."
)
st.markdown("---")

# ---------------- NAVBAR ----------------
nav1, nav2, nav3, nav4 = st.tabs(
    ["🏠 Overview", "📊 Analysis", "📁 Data", "ℹ️ About"]
)

# ================= OVERVIEW TAB =================
with nav1:
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("📈 Total Samples", total_samples)
    col2.metric("🚨 Anomalies Detected", total_anomalies)
    col3.metric("📊 Anomaly %", f"{anomaly_percentage}%")

    col4.markdown(
        f"""
        <div style="
            font-size:22px;
            font-weight:600;
            color:{status_color};
            text-align:center;
            margin-top:10px;
        ">
            {status}
        </div>
        """,
        unsafe_allow_html=True
    )

# ================= ANALYSIS TAB =================
with nav2:
    st.subheader(f"📉 {sensor.replace('_',' ').title()} Analysis")

    col_plot, col_stats = st.columns([3, 1])

    # -------- COMPLEX INDUSTRIAL GRAPH --------
    with col_plot:
        fig = plot_anomalies(df, sensor)
        st.pyplot(fig, width="stretch")

    with col_stats:
        st.markdown("### 📊 Statistical Summary")
        st.metric("Mean", round(df[sensor].mean(), 2))
        st.metric("Std Deviation", round(df[sensor].std(), 2))
        st.metric("Variance", round(df[sensor].var(), 2))

    st.markdown("---")

    # -------- NORMAL vs FAULTY COMPARISON --------
    st.subheader("📊 Normal vs Faulty Sample Comparison")

    normal_count = int((df["anomaly"] == 0).sum())
    faulty_count = int((df["anomaly"] == 1).sum())

    fig_comp, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(
        ["Normal Samples", "Faulty Samples"],
        [normal_count, faulty_count],
        color=["#2ecc71", "#e74c3c"],
        width=0.55
    )

    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 1,
            int(bar.get_height()),
            ha="center",
            fontweight="bold"
        )

    ax.set_ylabel("Number of Samples")
    ax.set_title("Machine Health Comparison")
    ax.grid(axis="y", alpha=0.3)
    st.pyplot(fig_comp, width="content")

    st.markdown("---")

    # ================= FAULT SEVERITY =================
    st.subheader("⚠️ Fault Severity Analysis")

    mean_val = df[sensor].mean()
    std_val = df[sensor].std()
    df["severity_score"] = abs(df[sensor] - mean_val) / std_val

    fig_sev, ax = plt.subplots(figsize=(8, 4))
    ax.plot(df["time"], df["severity_score"], color="#e67e22", linewidth=2)
    ax.axhline(3, linestyle="--", color="red", alpha=0.7, label="Critical Threshold")

    ax.set_xlabel("Time Index")
    ax.set_ylabel("Severity Level")
    ax.set_title("Fault Severity Trend Over Time")
    ax.legend()
    ax.grid(alpha=0.3)

    st.pyplot(fig_sev, width="content")

    st.markdown("---")

    
    # ================= SCENARIO COMPARISON =================
    st.subheader("🧪 Fault Scenario Comparison")

    datasets = {
        "Normal": "data/processed/normal_results.csv",
        "Spike Fault": "data/processed/spike_results.csv",
        "Freeze Fault": "data/processed/freeze_results.csv"
    }

    names, values = [], []

    for name, path in datasets.items():
        if os.path.exists(path):
            temp_df = pd.read_csv(path)
            names.append(name)
            values.append(int(temp_df["anomaly"].sum()))

    fig_scenario, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(
        names,
        values,
        color=["#2ecc71", "#e67e22", "#e74c3c"],
        width=0.55
    )

    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 1,
            int(bar.get_height()),
            ha="center",
            fontweight="bold"
        )

    ax.set_ylabel("Detected Anomalies")
    ax.set_title("Fault Detection Across Different Scenarios")
    ax.grid(axis="y", alpha=0.3)

    st.pyplot(fig_scenario, width="content")

# ================= DATA TAB =================
with nav3:
    st.subheader("🔍 Data Explorer")
    st.dataframe(df.tail(20), use_container_width=True)

# ================= ABOUT TAB =================
with nav4:
    st.subheader("ℹ️ Platform Information")
    st.markdown(
        """
        **Simulation-Based Industrial Predictive Maintenance System**

        - Industrial sensor monitoring  
        - Early fault detection  
        - Severity-aware diagnostics  
        - Scenario-wise fault comparison  
        """
    )

# ---------------- FOOTER ----------------
st.markdown("""
<div style="
background: linear-gradient(135deg, #0f172a, #020617);
padding:45px;
border-radius:16px;
color:#e5e7eb;
margin-top:50px;
text-align:center;
box-shadow: 0 20px 40px rgba(0,0,0,0.4);
">

<h3 style="margin-bottom:10px; color:#38bdf8;">
Industrial Predictive Maintenance Platform
</h3>

<p style="
color:#cbd5f5;
font-size:15px;
line-height:1.6;
margin-bottom:18px;
">
Early fault detection • Reduced downtime • Intelligent machine monitoring
</p>

<p style="font-size:14px; color:#94a3b8;">
Simulation-based anomaly detection for Industry 4.0 applications
</p>

<hr style="margin:22px auto; width:60%; border-color:#334155;">

<p style="font-size:13px; color:#94a3b8;">
© 2026 • Designed for academic research & industrial evaluation
</p>

</div>
""", unsafe_allow_html=True)