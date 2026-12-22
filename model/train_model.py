import json
import os
import time
import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

FEATURES = [
    "rainfall_mm", "wind_speed_kmh", "temperature_c", "humidity_pct",
    "water_level_cm", "drainage_blockage", "road_damage", "power_outage",
    "elevation_m", "community_reports", "avg_report_severity",
]
LABELS = ["Low", "Moderate", "High", "Critical"]

df = pd.read_csv("data/locality_disaster_data.csv")
X = df[FEATURES]
y = df["risk_level"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

candidates = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ]),
    "Decision Tree": DecisionTreeClassifier(max_depth=12, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=14, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}

comparison = []
best_name, best_model, best_f1, best_pred, best_latency = "", None, -1.0, None, 0.0

print("\n=== 4-Model Comparison ===")
for name, clf in candidates.items():
    clf.fit(X_train, y_train)
    t0 = time.perf_counter()
    preds = clf.predict(X_test)
    latency_ms = ((time.perf_counter() - t0) / len(X_test)) * 1000

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, average="weighted", zero_division=0)
    rec = recall_score(y_test, preds, average="weighted", zero_division=0)
    f1 = f1_score(y_test, preds, average="weighted", zero_division=0)

    comparison.append({
        "Model": name,
        "Accuracy (%)": round(acc * 100, 2),
        "Precision (%)": round(prec * 100, 2),
        "Recall (%)": round(rec * 100, 2),
        "F1-Score (%)": round(f1 * 100, 2),
        "Speed (ms)": round(latency_ms, 3),
    })
    print(f"{name:20s} | Acc: {acc*100:5.2f}% | F1: {f1*100:5.2f}% | Speed: {latency_ms:.3f} ms")

    if f1 > best_f1:
        best_name, best_model, best_f1, best_pred, best_latency = name, clf, f1, preds, latency_ms

# Extract feature importances if available
if hasattr(best_model, "feature_importances_"):
    importances = {f: round(float(imp), 4) for f, imp in zip(FEATURES, best_model.feature_importances_)}
else:
    rf_ref = candidates["Random Forest"]
    importances = {f: round(float(imp), 4) for f, imp in zip(FEATURES, rf_ref.feature_importances_)}

cm = confusion_matrix(y_test, best_pred, labels=LABELS).tolist()
data_source = open("data/dataset_source.txt").read().strip() if os.path.exists("data/dataset_source.txt") else "Hybrid"

metrics = {
    "best_model": best_name,
    "data_source": data_source,
    "accuracy": round(accuracy_score(y_test, best_pred), 4),
    "precision": round(precision_score(y_test, best_pred, average="weighted", zero_division=0), 4),
    "recall": round(recall_score(y_test, best_pred, average="weighted", zero_division=0), 4),
    "f1_score": round(best_f1, 4),
    "avg_prediction_ms": round(best_latency, 3),
    "labels": LABELS,
    "confusion_matrix": cm,
    "model_comparison": comparison,
    "feature_importance": importances,
}

os.makedirs("model", exist_ok=True)
joblib.dump(best_model, "model/risk_model.joblib")
with open("model/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print(f"\nWinner saved to model/risk_model.joblib -> {best_name} (F1: {best_f1*100:.2f}%)")
