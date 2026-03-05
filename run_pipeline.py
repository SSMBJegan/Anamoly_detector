import os
import pandas as pd

from src.preprocessing.data_cleaner import clean_data
from src.detection.anomaly_detector import detect_anomalies
from src.visualization.plotter import plot_anomalies
from src.evaluation.metrics import calculate_metrics


def run_pipeline(dataset_path, output_name, sensor_to_plot):
    """
    End-to-end pipeline:
    Raw data -> Preprocessing -> Anomaly detection
    -> Save processed data -> Plot -> Metrics
    """

    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("results/plots", exist_ok=True)

    # Load raw data
    data = pd.read_csv(dataset_path)

    # Preprocess
    data = clean_data(data)

    # Detect anomalies
    data = detect_anomalies(data)

    # Save processed data
    processed_path = f"data/processed/{output_name}.csv"
    data.to_csv(processed_path, index=False)

    # ✅ FIXED FUNCTION CALL
    plot_anomalies(
        data,
        sensor_col=sensor_to_plot,
        save_path=f"results/plots/{output_name}_{sensor_to_plot}.png"
    )

    # Metrics
    metrics = calculate_metrics(data)
    print(f"\nResults for {output_name}")
    print(metrics)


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