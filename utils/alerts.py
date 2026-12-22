import functools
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


@functools.lru_cache(maxsize=1)
def load_risk_model():
    """Load the trained ML model once and keep it cached in memory."""
    return joblib.load(MODEL_PATH)


def explain_risk_drivers(row: dict) -> str:
    """Return top human-readable factors driving the locality's current risk."""
    drivers = []
    if row["rainfall_mm"] >= 40:
        drivers.append(f"Heavy Rainfall ({row['rainfall_mm']} mm)")
    if row["water_level_cm"] >= 45:
        drivers.append(f"High Water Level ({row['water_level_cm']} cm)")
    if row["wind_speed_kmh"] >= 45:
        drivers.append(f"Strong Wind ({row['wind_speed_kmh']} km/h)")
    if row["drainage_blockage"] >= 6.5:
        drivers.append(f"Blocked Drains ({row['drainage_blockage']}/10)")
    if row["road_damage"] >= 6.0:
        drivers.append(f"Damaged Roads ({row['road_damage']}/10)")
    if row["elevation_m"] <= 4.5:
        drivers.append(f"Low Elevation ({row['elevation_m']} m)")
    if row["community_reports"] >= 3:
        drivers.append(f"{row['community_reports']} Recent Community Reports")
    if row["power_outage"] == 1:
        drivers.append("Active Power Outage")

    return ", ".join(drivers[:3]) if drivers else "Normal weather & baseline local conditions"


def _load_env_file():
    if not os.path.exists(".env"):
        return
    with open(".env", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def get_bot_token() -> str:
    _load_env_file()
    return os.getenv("TELEGRAM_BOT_TOKEN", "")


def get_bot_username() -> str:
    token = get_bot_token()
    if not token:
        return ""
    try:
        r = requests.get(f"https://api.telegram.org/bot{token}/getMe", timeout=6).json()
        return r.get("result", {}).get("username", "") if r.get("ok") else ""
    except Exception:
        return ""


def verify_telegram_link(link_code: str) -> tuple[bool, str, str]:
    token = get_bot_token()
    if not token:
        return False, "", "Bot token not configured."
    try:
        r = requests.get(f"https://api.telegram.org/bot{token}/getUpdates", timeout=8).json()
        if not r.get("ok"):
            return False, "", r.get("description", "Failed to check Telegram updates.")
        for upd in reversed(r.get("result", [])):
            msg = upd.get("message", {})
            text = msg.get("text", "").strip()
            if text == f"/start {link_code}" or text == link_code:
                chat_id = str(msg["chat"]["id"])
                name = msg.get("from", {}).get("first_name", "User")
                return True, chat_id, name
        return False, "", "No confirmation found yet. Open the bot link, tap Start, then click Verify again."
    except Exception as e:
        return False, "", str(e)


def reverse_geocode(lat: float, lon: float) -> str:
    try:
        r = requests.get(
            f"https://nominatim.openstreetmap.org/reverse?format=json&lat={lat}&lon={lon}",
            headers={"User-Agent": "CommunityDisasterAlertSystem/1.0"},
            timeout=6,
        ).json()
        addr = r.get("address", {})
        area = (
            addr.get("suburb")
            or addr.get("neighbourhood")
            or addr.get("village")
            or addr.get("town")
            or addr.get("city")
            or "Your Location"
        )
        state = addr.get("state", "")
        return f"{area}, {state}".strip(", ")
    except Exception:
        return f"My Location ({lat:.3f}, {lon:.3f})"


def send_telegram_alert(message: str, bot_token: str = "", chat_id: str = "") -> tuple[bool, str]:
    _load_env_file()
    token = bot_token or os.getenv("TELEGRAM_BOT_TOKEN", "")
    cid = chat_id or os.getenv("TELEGRAM_CHAT_ID", "")

    if not token or not cid:
        return False, "Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID"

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


def predict_locality_risk(
    locality: str,
    weather: dict,
    sim_override: dict | None = None,
    custom_base: dict | None = None,
) -> dict:
    """Combine weather + local infrastructure + 24h community reports and predict risk."""
    model = load_risk_model()
    base = custom_base or LOCALITIES.get(
        locality, {"elevation_m": 6.0, "drainage_blockage": 5.0, "road_damage": 4.0}
    )
    stats = get_locality_report_stats(locality, hours=24)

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
    drivers = explain_risk_drivers(row)

    alert_msg = (
        f"🚨 *Adaptive Disaster Alert — {locality}*\n"
        f"*Risk Level:* {pred.upper()} ({confidence * 100:.1f}% confidence)\n"
        f"*Key Drivers:* {drivers}\n"
        f"*Rainfall:* {row['rainfall_mm']} mm | *Wind:* {row['wind_speed_kmh']} km/h\n"
        f"*Action:* {SAFETY_STEPS[pred]}"
    )

    return {
        "locality": locality,
        "risk_level": pred,
        "confidence": confidence,
        "drivers": drivers,
        "features": row,
        "safety_step": SAFETY_STEPS[pred],
        "alert_message": alert_msg,
    }


def trigger_adaptive_alert(result: dict, send_telegram: bool = True, chat_id: str = ""):
    sent = False
    status = "Logged locally (Telegram off)"
    if send_telegram:
        sent, status = send_telegram_alert(result["alert_message"], chat_id=chat_id)
    log_alert(result["locality"], result["risk_level"], result["confidence"], result["alert_message"], sent)
    return sent, status
