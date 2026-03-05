import numpy as np

def detect_anomalies(df, k=3):
    """
    Statistical threshold-based anomaly detection
    using Z-score method for industrial sensors.
    """

    df = df.copy()
    df["anomaly"] = 0

    sensor_columns = [
        "vibration_rms",
        "motor_current",
        "bearing_temperature"
    ]

    for column in sensor_columns:
        mean = df[column].mean()
        std = df[column].std()

        upper = mean + k * std
        lower = mean - k * std

        df.loc[
            (df[column] > upper) | (df[column] < lower),
            "anomaly"
        ] = 1

    return df