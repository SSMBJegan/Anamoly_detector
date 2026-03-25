import sys
import os
import tempfile
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest
from datetime import datetime


# PDF
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet

# ---------------- FIX IMPORT PATH ----------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.visualization.plotter import plot_anomalies

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Industrial Predictive Maintenance Dashboard",
    page_icon="🏭",
    layout="wide",
)
st.markdown("""
<style>
.hero-container {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 40px 20px;
    background: linear-gradient(135deg, #020617, #0f172a);
    border-radius: 20px;
    margin-bottom: 30px;
}

.hero-text {
    max-width: 60%;
}

.hero-title {
    font-size: 48px;
    font-weight: 800;
    line-height: 1.2;
    background: linear-gradient(90deg, #38bdf8, #22c55e);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-subtitle {
    font-size: 18px;
    color: #cbd5f5;
    margin-top: 15px;
    line-height: 1.6;
}

.hero-buttons {
    margin-top: 20px;
}
* -------- DATA TABLE IMPROVEMENT -------- */
[data-testid="stDataFrame"] {
    font-size: 16px !important;
    border-radius: 14px;
    overflow: hidden;
}

/* Header styling */
[data-testid="stDataFrame"] thead tr th {
    font-size: 16px !important;
    background-color: #1e293b !important;
    color: #38bdf8 !important;
    text-align: center !important;
}

/* Body cells */
[data-testid="stDataFrame"] tbody tr td {
    font-size: 15px !important;
    text-align: center !important;
}

/* Row hover effect */
[data-testid="stDataFrame"] tbody tr:hover {
    background-color: rgba(56,189,248,0.1);
}

/* Increase row height */
[data-testid="stDataFrame"] tbody tr {
    height: 45px;
}

.hero-btn {
    padding: 10px 20px;
    margin-right: 10px;
    border-radius: 10px;
    font-weight: bold;
    border: none;
    cursor: pointer;
}

.primary-btn {
    background: linear-gradient(135deg, #38bdf8, #0284c7);
    color: white;
}

.secondary-btn {
    background: transparent;
    border: 1px solid #38bdf8;
    color: #38bdf8;
}
</style>

<div class="hero-container">
    <div class="hero-text">
        <div class="hero-title">
            AI-Powered Industrial Monitoring
        </div>
        <div class="hero-subtitle">
            Real-time anomaly detection, predictive maintenance, and intelligent insights 
            to reduce downtime and improve operational efficiency.
        </div>
        <div class="hero-buttons">
            <button class="hero-btn primary-btn">🚀 Start Analysis</button>
            <button class="hero-btn secondary-btn">📊 View Insights</button>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)
st.markdown("""
<style>

/* -------- GLOBAL -------- */
html, body {
    background: linear-gradient(135deg, #020617, #0f172a);
    color: #e5e7eb;
    font-family: 'Inter', sans-serif;
}

/* -------- MAIN CONTAINER -------- */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* -------- METRIC CARDS -------- */
.metric-card {
    background: rgba(30, 41, 59, 0.6);
    backdrop-filter: blur(14px);
    padding: 20px;
    border-radius: 18px;
    text-align: center;
    border: 1px solid rgba(255,255,255,0.08);
    box-shadow: 0 8px 30px rgba(0,0,0,0.5);
    transition: all 0.3s ease;
}

.metric-card:hover {
    transform: translateY(-5px) scale(1.02);
    box-shadow: 0 15px 40px rgba(56,189,248,0.25);
}

/* -------- BUTTONS -------- */
.stButton button {
    background: linear-gradient(135deg, #38bdf8, #22c55e);
    color: white;
    border-radius: 12px;
    padding: 10px 20px;
    font-weight: 600;
    border: none;
    transition: all 0.3s ease;
}

.stButton button:hover {
    transform: scale(1.05);
    box-shadow: 0 0 15px rgba(56,189,248,0.5);
}

/* -------- TABS -------- */
.stTabs [role="tab"] {
    font-size: 16px;
    padding: 12px;
    border-radius: 10px;
    transition: 0.3s;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #38bdf8, #0284c7);
    color: white;
}

/* -------- DATAFRAME -------- */
[data-testid="stDataFrame"] {
    background-color: rgba(15, 23, 42, 0.8);
    border-radius: 12px;
    border: 1px solid rgba(255,255,255,0.05);
}

/* -------- HEADINGS -------- */
h1, h2, h3 {
    font-weight: 700;
}

/* -------- SCROLLBAR -------- */
::-webkit-scrollbar {
    width: 8px;
}
::-webkit-scrollbar-thumb {
    background: #38bdf8;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)
# ---------------- HEADER ----------------
st.title("🏭 Industrial Predictive Maintenance Dashboard")
st.markdown("Upload or analyze industrial sensor data for anomaly detection")
st.markdown("---")

# ================= MODERN DATA INPUT (CLEAN UI) =================

st.markdown("""
<div style="
background: rgba(30, 41, 59, 0.6);
backdrop-filter: blur(14px);
padding: 25px;
border-radius: 18px;
border: 1px solid rgba(255,255,255,0.08);
box-shadow: 0 8px 30px rgba(0,0,0,0.5);
margin-bottom: 20px;
">
<h3 style="color:#38bdf8;">📂 Data Source Selection</h3>
<p style="color:#cbd5f5;">
Choose how you want to analyze data — upload your dataset or use simulation samples.
</p>
</div>
""", unsafe_allow_html=True)

# -------- TWO COLUMN LAYOUT --------
col_left, col_right = st.columns(2)

df = None

# ================= LEFT: UPLOAD =================
with col_left:
    st.markdown("### 📤 Upload Dataset")

    upload_btn = st.button("Upload File")

    if upload_btn:
        uploaded_file = st.file_uploader(
            "Upload CSV / TXT / LOG file",
            type=["csv", "txt", "log"],
            key="file_upload"
        )

        if uploaded_file:
            with st.spinner("🔍 Processing uploaded data..."):
                try:
                    df = pd.read_csv(uploaded_file)
                    st.success("✅ File uploaded successfully!")
                except:
                    df = pd.read_csv(uploaded_file, delimiter=";")
                    st.success("✅ File uploaded (custom format detected)!")

# ================= RIGHT: SAMPLE DATA =================
with col_right:
    st.markdown("### 📊 Sample Datasets")

    st.markdown("Choose a dataset:")

    if st.button("🟢 Normal Operation"):
        dataset = "normal_results.csv"

    if st.button("🟡 Spike Fault"):
        dataset = "spike_results.csv"

    if st.button("🔴 Freeze Fault"):
        dataset = "freeze_results.csv"

    if 'dataset' in locals():
        file_path = f"data/processed/{dataset}"

        if os.path.exists(file_path):
            with st.spinner("📊 Loading dataset..."):
                df = pd.read_csv(file_path)
                st.success(f"✅ Loaded {dataset}")
        else:
            st.error("Dataset not found. Run pipeline first.")

# ================= SAFETY =================
if df is None:
    st.info("⬆️ Select a dataset or upload a file to continue")
    st.stop()
# ================= SENSOR SELECTION =================
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()

if "anomaly" in numeric_cols:
    numeric_cols.remove("anomaly")

sensor = st.selectbox("Select Sensor", numeric_cols)

# ================= ANOMALY DETECTION =================
if "anomaly" not in df.columns:
    mean_val = df[sensor].mean()
    std_val = df[sensor].std()

    df["anomaly"] = ((df[sensor] > mean_val + 3*std_val) |
                     (df[sensor] < mean_val - 3*std_val)).astype(int)

# ================= METRICS =================
total_samples = len(df)
total_anomalies = int(df["anomaly"].sum())
anomaly_percentage = round((total_anomalies / total_samples) * 100, 2)

# ================= STATUS =================
if anomaly_percentage == 0:
    status = "🟢 NORMAL"
    color = "green"
elif anomaly_percentage < 2:
    status = "🟡 WARNING"
    color = "orange"
else:
    status = "🔴 CRITICAL"
    color = "red"

# ================= NAVIGATION =================
nav1, nav2, nav3, nav4 = st.tabs(
    [" Overview", " Analysis", " Data", " About"]
)
# -------- GAUGE FUNCTION --------
def create_gauge(title, value, min_val, max_val):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={'text': title},
        gauge={
            'axis': {'range': [min_val, max_val]},
            'bar': {'color': "#38bdf8"},
            'steps': [
                {'range': [min_val, max_val*0.6], 'color': "#22c55e"},
                {'range': [max_val*0.6, max_val*0.85], 'color': "#f59e0b"},
                {'range': [max_val*0.85, max_val], 'color': "#ef4444"},
            ]
        }
    ))
    return fig
# ================= OVERVIEW =================
with nav1:
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Samples", total_samples)
    col2.metric("Anomalies", total_anomalies)
    col3.metric("Anomaly %", f"{anomaly_percentage}%")

    col4.markdown(
        f"<h3 style='color:{color}; text-align:center'>{status}</h3>",
        unsafe_allow_html=True
    )
# -------- GAUGE UI --------
st.markdown("### ⚙️ Live Sensor Status")

g1, g2, g3 = st.columns(3)

if "vibration_rms" in df.columns:
    g1.plotly_chart(create_gauge(
        "Vibration RMS",
        df["vibration_rms"].iloc[-1],
        0, 6
    ), use_container_width=True)

if "motor_current" in df.columns:
    g2.plotly_chart(create_gauge(
        "Motor Current",
        df["motor_current"].iloc[-1],
        0, 20
    ), use_container_width=True)

if "bearing_temperature" in df.columns:
    g3.plotly_chart(create_gauge(
        "Bearing Temperature",
        df["bearing_temperature"].iloc[-1],
        0, 100
    ), use_container_width=True)
# ================= ANALYSIS =================
with nav2:
    st.markdown("## 📊 Sensor Analysis Dashboard")

    # -------- CARD STYLE WRAPPER --------
    st.markdown("""
    <div style="
    background: rgba(30, 41, 59, 0.6);
    backdrop-filter: blur(14px);
    padding: 20px;
    border-radius: 18px;
    border: 1px solid rgba(255,255,255,0.08);
    margin-bottom: 20px;
    ">
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])  # 👈 reduced width

    # -------- MAIN GRAPH --------
    with col1:
        st.markdown("### 📈 Sensor Trend")

        fig = plot_anomalies(df, sensor)

        fig.set_size_inches(8, 3.5)  # 🔥 compact size
        st.pyplot(fig, use_container_width=False)

    # -------- STATS PANEL --------
    with col2:
        st.markdown("### 📊 Stats")

        st.markdown(f"""
        <div class="metric-card">
        <h4>Mean</h4>
        <h2>{round(df[sensor].mean(),2)}</h2>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="metric-card">
        <h4>Std Dev</h4>
        <h2>{round(df[sensor].std(),2)}</h2>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="metric-card">
        <h4>Variance</h4>
        <h2>{round(df[sensor].var(),2)}</h2>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # -------- SEVERITY SECTION --------
    st.markdown("### ⚠️ Fault Severity")

    col3, col4 = st.columns([2, 1])

    # Severity Graph
    with col3:
        fig2, ax = plt.subplots(figsize=(8, 3))  # 🔥 smaller height

        df["severity_score"] = abs(df[sensor] - df[sensor].mean()) / df[sensor].std()

        ax.plot(df.index, df["severity_score"], color="#f97316", linewidth=2)
        ax.axhline(3, linestyle="--", color="red")

        ax.set_title("Severity Trend", fontsize=12)
        ax.grid(alpha=0.2)

        st.pyplot(fig2, use_container_width=False)

    # Severity Info Card
    with col4:
        max_sev = round(df["severity_score"].max(), 2)

        st.markdown(f"""
        <div class="metric-card">
        <h4>Max Severity</h4>
        <h2>{max_sev}</h2>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="metric-card">
        <h4>Critical Threshold</h4>
        <h2>3.0</h2>
        </div>
        """, unsafe_allow_html=True)

# ================= DATA =================
with nav3:
    st.markdown("## 📋 Sensor Data Explorer")

    # -------- SUMMARY CARDS --------
    col1, col2, col3 = st.columns(3)

    col1.markdown(f"""
    <div class="metric-card">
    <h4>Total Records</h4>
    <h2>{len(df)}</h2>
    </div>
    """, unsafe_allow_html=True)

    col2.markdown(f"""
    <div class="metric-card">
    <h4>Anomalies</h4>
    <h2>{df['anomaly'].sum()}</h2>
    </div>
    """, unsafe_allow_html=True)

    col3.markdown(f"""
    <div class="metric-card">
    <h4>Last Timestamp</h4>
    <h2>{str(df['time'].iloc[-1])[:16]}</h2>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # -------- TABLE CONTROLS --------
    col4, col5 = st.columns([2, 1])

    with col4:
        rows = st.slider("📊 Rows to display", 10, 100, 20)

    with col5:
        show_anomaly = st.checkbox("Show only anomalies")

    # -------- FILTER DATA --------
    display_df = df.copy()

    if show_anomaly:
        display_df = display_df[display_df["anomaly"] == 1]

    display_df = display_df.tail(rows)

    # -------- DISPLAY TABLE --------
    st.dataframe(display_df, use_container_width=True)

# ================= ABOUT =================
with nav4:

    st.markdown("## 🧠 About This Platform")

    st.markdown("""
    <div style="
    background: rgba(30, 41, 59, 0.6);
    backdrop-filter: blur(14px);
    padding: 25px;
    border-radius: 18px;
    border: 1px solid rgba(255,255,255,0.08);
    margin-bottom: 20px;
    ">
    <h3 style="color:#38bdf8;">🏭 Industrial Predictive Maintenance System</h3>
    <p style="color:#cbd5f5; font-size:16px; line-height:1.7;">
    This platform is an <b>AI-powered monitoring and predictive maintenance system</b> designed to analyze 
    industrial sensor data in real-time and detect potential faults before they lead to failures.
    </p>
    </div>
    """, unsafe_allow_html=True)

    # -------- FEATURES SECTION --------
    st.markdown("### 🚀 Key Features")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="metric-card">
        <h4>📂 Flexible Data Input</h4>
        <p>Upload real sensor data or use simulated industrial datasets for testing.</p>
        </div>

        <div class="metric-card">
        <h4>🤖 AI-Based Detection</h4>
        <p>Uses advanced machine learning models to identify abnormal patterns.</p>
        </div>

        <div class="metric-card">
        <h4>📊 Interactive Dashboard</h4>
        <p>Visualize trends, anomalies, and system health in real-time.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
        <h4>⚠️ Severity Analysis</h4>
        <p>Detect how critical a fault is using severity scoring.</p>
        </div>

        <div class="metric-card">
        <h4>📄 Automated Reports</h4>
        <p>Generate professional PDF reports with insights and graphs.</p>
        </div>

        <div class="metric-card">
        <h4>⚙️ Industrial Use Case</h4>
        <p>Designed for Industry 4.0 applications and smart factories.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # -------- HOW IT WORKS --------
    st.markdown("### ⚙️ How It Works")

    st.markdown("""
    <div style="
    background: rgba(15, 23, 42, 0.8);
    padding: 20px;
    border-radius: 15px;
    border: 1px solid rgba(255,255,255,0.05);
    ">
    <ol style="line-height:1.8; color:#cbd5f5;">
        <li><b>Data Input:</b> Upload industrial sensor data or select sample datasets.</li>
        <li><b>Preprocessing:</b> Data is cleaned and prepared for analysis.</li>
        <li><b>Anomaly Detection:</b> AI model identifies unusual patterns in sensor readings.</li>
        <li><b>Visualization:</b> Trends and anomalies are displayed in interactive graphs.</li>
        <li><b>Severity Analysis:</b> Fault intensity is calculated and monitored.</li>
        <li><b>Reporting:</b> Generate downloadable PDF reports for further analysis.</li>
    </ol>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # -------- USE CASES --------
    st.markdown("### 🌍 Real-World Applications")

    st.markdown("""
    <div style="
    background: rgba(30, 41, 59, 0.6);
    padding: 20px;
    border-radius: 15px;
    ">
    <ul style="line-height:1.8; color:#cbd5f5;">
        <li>🏭 Manufacturing plant monitoring</li>
        <li>⚡ Power generation systems</li>
        <li>🚛 Industrial machinery maintenance</li>
        <li>🛠️ Predictive fault detection in motors and bearings</li>
        <li>🌐 Smart factory (Industry 4.0) solutions</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # -------- FINAL NOTE --------
    st.markdown("""
    <div style="
    text-align:center;
    margin-top:20px;
    color:#94a3b8;
    font-size:14px;
    ">
    🚀 This system helps industries reduce downtime, improve efficiency, and enable intelligent decision-making.
    </div>
    """, unsafe_allow_html=True)

# ================= PDF =================
def generate_pdf(fig, fig2):

    pdf_path = "AutoML_Report.pdf"

    doc = SimpleDocTemplate(pdf_path, pagesize=A4)
    styles = getSampleStyleSheet()

    elements = []

    elements.append(Paragraph("AUTO ML ANALYSIS REPORT FOR MAINTAINANCE", styles["Title"]))
    elements.append(Spacer(1, 20))

    elements.append(Paragraph(f"Total Samples: {total_samples}", styles["Normal"]))
    elements.append(Paragraph(f"Anomalies: {total_anomalies}", styles["Normal"]))
    elements.append(Paragraph(f"Anomaly %: {anomaly_percentage}", styles["Normal"]))
    elements.append(Spacer(1, 20))

    # Save images temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp1:
        fig.savefig(tmp1.name)
        img1 = tmp1.name

    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp2:
        fig2.savefig(tmp2.name)
        img2 = tmp2.name

    elements.append(Image(img1, width=450, height=220))
    elements.append(Spacer(1, 20))
    elements.append(Image(img2, width=450, height=220))

    doc.build(elements)

    return pdf_path

# ================= REPORT BUTTON =================
if st.button("Generate PDF Report"):
    pdf_file = generate_pdf(fig, fig2)

    with open(pdf_file, "rb") as f:
        st.download_button(
            "⬇️ Download Report",
            f,
            file_name="AutoML_Report.pdf",
            mime="application/pdf"   # 🔥 IMPORTANT FIX
        )
# ================= FOOTER =================
st.markdown("""
<div style="
background: linear-gradient(135deg, #0f172a, #020617);
padding:40px;
border-radius:16px;
color:#e5e7eb;
text-align:center;
margin-top:40px;
">
<h3 style="color:#38bdf8;">Industrial Predictive Maintenance</h3>
<p>AI-powered anomaly detection • Smart monitoring • Industry 4.0</p>
</div>
""", unsafe_allow_html=True)