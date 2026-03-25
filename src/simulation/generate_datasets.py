import os
from src.simulation.sensor_simulator import generate_sensor_data

# ---------------- ROOT PATH FIX ----------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
DATA_DIR = os.path.join(BASE_DIR, "data", "raw")

os.makedirs(DATA_DIR, exist_ok=True)

# ---------------- GENERATE DATA ----------------
normal_path = os.path.join(DATA_DIR, "normal_operation.csv")
spike_path = os.path.join(DATA_DIR, "sudden_spike_anomaly.csv")
freeze_path = os.path.join(DATA_DIR, "sensor_freeze_anomaly.csv")

generate_sensor_data(1000).to_csv(normal_path, index=False)
generate_sensor_data(1000, "spike").to_csv(spike_path, index=False)
generate_sensor_data(1000, "freeze").to_csv(freeze_path, index=False)

# ---------------- LOG ----------------
print("✅ 1000-sample datasets generated successfully!")
print(f"📁 Saved to: {DATA_DIR}")