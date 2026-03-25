import matplotlib.pyplot as plt
import pandas as pd   # 🔥 ADD THIS LINE

def plot_anomalies(df, sensor_col, save_path=None):

    fig, ax1 = plt.subplots(figsize=(12, 5))

    # Ensure time is datetime
    df["time"] = pd.to_datetime(df["time"])

    # Plot sensor data
    ax1.plot(df["time"], df[sensor_col], linewidth=2)
    ax1.set_xlabel("Timestamp")
    ax1.set_ylabel(sensor_col)

    # Highlight anomalies
    anomalies = df[df["anomaly"] == 1]
    ax1.scatter(anomalies["time"], anomalies[sensor_col], color="red")

    plt.xticks(rotation=45)
    plt.title("Sensor Trend with Anomalies")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path)

    return fig