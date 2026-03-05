def calculate_metrics(df):
    total = len(df)
    anomalies = df["anomaly"].sum()

    return {
        "total_samples": total,
        "detected_anomalies": int(anomalies),
        "anomaly_percentage": round((anomalies / total) * 100, 2)
    }
