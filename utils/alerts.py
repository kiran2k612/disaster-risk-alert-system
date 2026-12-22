import os
import joblib
import pandas as pd
import requests
from utils.database import get_locality_report_stats, log_alert
from utils.localities import LOCALITIES

MODEL_PATH = "model/risk_model.joblib"
FEATURES = [
    "rainfall_mm", "wind_speed_kmh", "temperature_c", "humidity_pct",
    "water_level_cm", "drainage_blockage", "road_damage", "power_outage",
    "elevation_m", "community_reports", "avg_report_severity",
]

SAFETY_STEPS = {
    "Low": "Normal conditions. Keep local drains clear and monitor updates.",
    "Moderate": "Stay alert. Avoid low-lying roads and keep emergency contacts ready.",
    "High": "High local risk! Move vehicles/valuables to higher ground and avoid flooded streets.",
    "Critical": "CRITICAL ALERT! Evacuate low-lying areas immediately and follow local rescue instructions.",
}


def _load_env_file():
    if not os.path.exists(".env"):
        return
    with open(".env", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def send_telegram_alert(message: str, bot_token: str = "", chat_id: str = "") -> tuple[bool, str]:
    """Send an adaptive alert using the free Telegram Bot API."""
    _load_env_file()
    token = bot_token or os.getenv("TELEGRAM_BOT_TOKEN", "")
    cid = chat_id or os.getenv("TELEGRAM_CHAT_ID", "")

    if not token or not cid:
        return False, "Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID in .env"

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        resp = requests.post(
            url,
            json={"chat_id": cid, "text": message, "parse_mode": "Markdown"},
            timeout=8,
        )
        data = resp.json()
        if resp.ok and data.get("ok"):
            return True, "Alert sent to Telegram!"
        return False, data.get("description", "Telegram API error")
    except Exception as e:
        return False, str(e)


def predict_locality_risk(locality: str, weather: dict, sim_override: dict | None = None) -> dict:
    """Combine weather + local infrastructure + community reports and predict risk."""
    model = joblib.load(MODEL_PATH)
    base = LOCALITIES[locality]
    stats = get_locality_report_stats(locality)

    row = {
        "rainfall_mm": weather["rainfall_mm"],
        "wind_speed_kmh": weather["wind_speed_kmh"],
        "temperature_c": weather["temperature_c"],
        "humidity_pct": weather["humidity_pct"],
        "water_level_cm": weather["water_level_cm"],
        "drainage_blockage": min(10.0, base["drainage_blockage"] + stats["drain_boost"]),
        "road_damage": min(10.0, base["road_damage"] + stats["road_boost"]),
        "power_outage": stats["power_outage"],
        "elevation_m": base["elevation_m"],
        "community_reports": stats["count"],
        "avg_report_severity": stats["avg_severity"],
    }

    if sim_override:
        row.update(sim_override)

    X_df = pd.DataFrame([row])[FEATURES]
    pred = model.predict(X_df)[0]
    probs = model.predict_proba(X_df)[0]
    confidence = float(max(probs))

    alert_msg = (
        f"🚨 *Adaptive Disaster Alert — {locality}*\n"
        f"*Risk Level:* {pred.upper()} ({confidence * 100:.1f}% confidence)\n"
        f"*Rainfall:* {row['rainfall_mm']} mm | *Wind:* {row['wind_speed_kmh']} km/h\n"
        f"*Community Reports:* {row['community_reports']} | *Drainage Score:* {row['drainage_blockage']}/10\n"
        f"*Action:* {SAFETY_STEPS[pred]}"
    )

    return {
        "locality": locality,
        "risk_level": pred,
        "confidence": confidence,
        "features": row,
        "safety_step": SAFETY_STEPS[pred],
        "alert_message": alert_msg,
    }


def trigger_adaptive_alert(result: dict, send_telegram: bool = True):
    sent = False
    status = "Logged locally (Telegram off)"
    if send_telegram:
        sent, status = send_telegram_alert(result["alert_message"])
    log_alert(result["locality"], result["risk_level"], result["confidence"], result["alert_message"], sent)
    return sent, status
