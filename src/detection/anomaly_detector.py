from sklearn.ensemble import IsolationForest


def detect_anomalies(df, use_ai=True, k=3):
    """
    Hybrid anomaly detection:

    use_ai = True  → Isolation Forest (recommended)
    use_ai = False → Z-score fallback (your original logic)
    """

    df = df.copy()

    sensor_columns = [
        "vibration_rms",
        "motor_current",
        "bearing_temperature"
    ]

    # Keep only available columns
    sensor_columns = [col for col in sensor_columns if col in df.columns]

    # ---------------- AI MODEL ----------------
    if use_ai:
        try:
            model = IsolationForest(
                n_estimators=100,
                contamination=0.02,
                random_state=42
            )

            preds = model.fit_predict(df[sensor_columns])

            # Convert: -1 → anomaly, 1 → normal
            df["anomaly"] = [1 if p == -1 else 0 for p in preds]

            # Optional: anomaly score (useful for graphs later)
            df["anomaly_score"] = model.decision_function(df[sensor_columns])

        except Exception as e:
            print("⚠️ AI model failed, switching to statistical method:", e)
            use_ai = False

    # ---------------- FALLBACK (Z-SCORE) ----------------
    if not use_ai:
        df["anomaly"] = 0

        for col in sensor_columns:
            mean = df[col].mean()
            std = df[col].std()

            df.loc[
                (df[col] > mean + k * std) |
                (df[col] < mean - k * std),
                "anomaly"
            ] = 1

    return df