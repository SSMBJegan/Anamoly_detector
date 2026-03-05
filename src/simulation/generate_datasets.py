from sensor_simulator import generate_sensor_data
import os

os.makedirs("data/raw", exist_ok=True)

# Normal dataset
normal_data = generate_sensor_data(samples=500)
normal_data.to_csv("data/raw/normal_operation.csv", index=False)

# Spike anomaly dataset
spike_data = generate_sensor_data(samples=500, anomaly_type="spike")
spike_data.to_csv("data/raw/sudden_spike_anomaly.csv", index=False)

# Freeze anomaly dataset
freeze_data = generate_sensor_data(samples=500, anomaly_type="freeze")
freeze_data.to_csv("data/raw/sensor_freeze_anomaly.csv", index=False)

print("All datasets generated successfully!")
