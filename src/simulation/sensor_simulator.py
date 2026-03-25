import numpy as np
import pandas as pd


def generate_sensor_data(samples=1000, anomaly_type=None, start_time=None):

    # ---------------- DYNAMIC TIMESTAMP ----------------
    if start_time is None:
        start_time = pd.Timestamp.now()  # current time

    time = pd.date_range(
        start=start_time,
        periods=samples,
        freq="10min"   # 10-minute interval (updated syntax)
    )

    # ---------------- NORMAL DATA ----------------
    vibration_rms = np.random.normal(2.5, 0.3, samples)
    motor_current = np.random.normal(12, 1.0, samples)
    bearing_temperature = np.random.normal(55, 3, samples)

    # ---------------- ANOMALY INJECTION ----------------
    if anomaly_type == "spike":
        for i in range(400, 430):
            vibration_rms[i] += 2
            motor_current[i] += 4
            bearing_temperature[i] += 15

    elif anomaly_type == "freeze":
        vibration_rms[500:550] = vibration_rms[499]
        motor_current[500:550] = motor_current[499]
        bearing_temperature[500:550] = bearing_temperature[499]

    # ---------------- DATAFRAME ----------------
    df = pd.DataFrame({
        "time": time,
        "vibration_rms": vibration_rms,
        "motor_current": motor_current,
        "bearing_temperature": bearing_temperature
    })

    return df