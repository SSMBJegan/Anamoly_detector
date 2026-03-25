import os
import pandas as pd

from src.preprocessing.data_cleaner import clean_data
from src.detection.anomaly_detector import detect_anomalies
from src.visualization.plotter import plot_anomalies
from src.evaluation.metrics import calculate_metrics


def run_pipeline(dataset_path, output_name, sensor_to_plot):
    """
    End-to-end pipeline:
    Raw → Clean → Detect → Save → Plot → Metrics
    """

    # ---------------- CREATE FOLDERS ----------------
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("results/plots", exist_ok=True)

    # ---------------- LOAD DATA ----------------
    data = pd.read_csv(dataset_path)

    # ---------------- HANDLE TIMESTAMP ----------------
    if "time" in data.columns:
        data["time"] = pd.to_datetime(data["time"])

    # ---------------- CLEAN DATA ----------------
    data = clean_data(data)

    # ---------------- ANOMALY DETECTION ----------------
    data = detect_anomalies(data)

    # ---------------- SAVE PROCESSED DATA ----------------
    processed_path = f"data/processed/{output_name}.csv"
    data.to_csv(processed_path, index=False)

    # ---------------- PLOT ----------------
    plot_path = f"results/plots/{output_name}_{sensor_to_plot}.png"

    fig = plot_anomalies(
        data,
        sensor_col=sensor_to_plot,
        save_path=plot_path
    )

    # ---------------- METRICS ----------------
    metrics = calculate_metrics(data)

    print("\n" + "="*50)
    print(f"📊 RESULTS FOR: {output_name.upper()}")
    print("="*50)
    print(f"Total Samples       : {metrics['total_samples']}")
    print(f"Detected Anomalies  : {metrics['detected_anomalies']}")
    print(f"Anomaly Percentage  : {metrics['anomaly_percentage']}%")
    print("="*50)
    print(f"📁 Processed Data Saved : {processed_path}")
    print(f"📈 Plot Saved          : {plot_path}")
    print("="*50 + "\n")


# ================= MAIN =================
if __name__ == "__main__":

    run_pipeline(
        "data/raw/normal_operation.csv",
        "normal_results",
        sensor_to_plot="vibration_rms"
    )

    run_pipeline(
        "data/raw/sudden_spike_anomaly.csv",
        "spike_results",
        sensor_to_plot="vibration_rms"
    )

    run_pipeline(
        "data/raw/sensor_freeze_anomaly.csv",
        "freeze_results",
        sensor_to_plot="vibration_rms"
    )