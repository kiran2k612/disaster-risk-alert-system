import json
import os
import time
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.model_selection import train_test_split

FEATURES = [
    "rainfall_mm",
    "wind_speed_kmh",
    "temperature_c",
    "humidity_pct",
    "water_level_cm",
    "drainage_blockage",
    "road_damage",
    "power_outage",
    "elevation_m",
    "community_reports",
    "avg_report_severity",
]

df = pd.read_csv("data/locality_disaster_data.csv")
X = df[FEATURES]
y = df["risk_level"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=150, max_depth=14, random_state=42)
model.fit(X_train, y_train)

start = time.perf_counter()
y_pred = model.predict(X_test)
avg_latency_ms = ((time.perf_counter() - start) / len(X_test)) * 1000

metrics = {
    "accuracy": round(accuracy_score(y_test, y_pred), 4),
    "precision": round(precision_score(y_test, y_pred, average="weighted"), 4),
    "recall": round(recall_score(y_test, y_pred, average="weighted"), 4),
    "f1_score": round(f1_score(y_test, y_pred, average="weighted"), 4),
    "avg_prediction_ms": round(avg_latency_ms, 3),
    "features": FEATURES,
    "feature_importance": {
        f: round(float(imp), 4) for f, imp in zip(FEATURES, model.feature_importances_)
    },
}

os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/risk_model.joblib")
with open("model/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\n=== Model Evaluation Metrics ===")
print(f"Accuracy : {metrics['accuracy'] * 100:.2f}%")
print(f"Precision: {metrics['precision'] * 100:.2f}%")
print(f"Recall   : {metrics['recall'] * 100:.2f}%")
print(f"F1-Score : {metrics['f1_score'] * 100:.2f}%")
print(f"Alert Prediction Speed: {metrics['avg_prediction_ms']} ms per locality\n")
print(classification_report(y_test, y_pred))
