import matplotlib.pyplot as plt

def plot_anomalies(df, sensor_col, save_path=None):
    fig, ax1 = plt.subplots(figsize=(12, 5))

    # Sensor trend
    ax1.plot(
        df["time"],
        df[sensor_col],
        label=sensor_col.replace("_", " ").title(),
        color="#1f77b4",
        linewidth=2
    )
    ax1.set_xlabel("Time Index")
    ax1.set_ylabel(sensor_col.replace("_", " ").title(), color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")

    # Anomaly intensity (secondary axis)
    ax2 = ax1.twinx()
    ax2.plot(
        df["time"],
        df["anomaly"],
        linestyle="--",
        color="orange",
        label="Anomaly Intensity",
        alpha=0.8
    )
    ax2.set_ylabel("Anomaly Level", color="orange")
    ax2.tick_params(axis="y", labelcolor="orange")

    # Highlight anomaly regions
    for idx in df[df["anomaly"] == 1]["time"]:
        ax1.axvline(idx, color="red", alpha=0.12)

    fig.suptitle("Industrial Sensor Trend with Anomaly Detection", fontsize=14)

    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path)

    return fig