import numpy as np
import pandas as pd


def generate_sensor_data(samples=500, anomaly_type=None):
    """
    Generate simulated industrial sensor data for predictive maintenance.

    Sensors:
        - vibration_rms (mm/s)
        - motor_current (A)
        - bearing_temperature (°C)

    anomaly_type:
        None      -> normal operation
        "spike"   -> sudden abnormal spikes
        "freeze"  -> sensor freeze / stuck fault
    """

    time = np.arange(samples)

    # ---------------- NORMAL OPERATION ----------------
    vibration_rms = np.random.normal(2.5, 0.3, samples)          # mm/s
    motor_current = np.random.normal(12, 1.0, samples)           # Amps
    bearing_temperature = np.random.normal(55, 3, samples)       # °C

    # ---------------- ANOMALY INJECTION ----------------
    if anomaly_type == "spike":
        for i in range(200, 220):
            vibration_rms[i] += 2.0          # abnormal vibration rise
            motor_current[i] += 4.0           # sudden current surge
            bearing_temperature[i] += 15.0    # overheating

    elif anomaly_type == "freeze":
        # Sensor stuck at constant value
        vibration_rms[250:300] = vibration_rms[249]
        motor_current[250:300] = motor_current[249]
        bearing_temperature[250:300] = bearing_temperature[249]

    # ---------------- DATAFRAME ----------------
    data = pd.DataFrame({
        "time": time,
        "vibration_rms": vibration_rms,
        "motor_current": motor_current,
        "bearing_temperature": bearing_temperature
    })

    return data