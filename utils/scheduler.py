import threading
import time
from datetime import datetime
from utils.alerts import predict_locality_risk, trigger_adaptive_alert
from utils.database import get_subscribers, update_subscriber_alert_state
from utils.weather import fetch_live_weather

RISK_RANK = {"Low": 0, "Moderate": 1, "High": 2, "Critical": 3}

_STATE = {
    "running": False,
    "last_poll": "Not run yet",
    "alerts_sent_last_run": 0,
}


def poll_all_subscribers_once(force_notify: bool = False) -> dict:
    """Fetch live weather for every saved subscriber and auto-send Telegram alerts when risk is elevated."""
    subs = get_subscribers()
    sent_count = 0

    for chat_id, name, location_name, lat, lon, _, last_risk, _ in subs:
        if lat is None or lon is None:
            continue
        weather = fetch_live_weather(lat, lon)
        res = predict_locality_risk(location_name, weather)
        new_risk = res["risk_level"]

        escalated = RISK_RANK.get(new_risk, 0) > RISK_RANK.get(last_risk or "Low", 0)
        is_severe = new_risk in ("High", "Critical")

        if force_notify or is_severe or escalated:
            ok, _ = trigger_adaptive_alert(res, send_telegram=True, chat_id=chat_id)
            if ok:
                sent_count += 1
        update_subscriber_alert_state(chat_id, new_risk)

    _STATE["last_poll"] = datetime.now().strftime("%H:%M:%S")
    _STATE["alerts_sent_last_run"] = sent_count
    return dict(_STATE)


def start_background_monitor(interval_minutes: int = 15):
    """Start a single daemon thread that polls weather every `interval_minutes`."""
    if _STATE["running"]:
        return _STATE

    _STATE["running"] = True

    def _loop():
        while True:
            try:
                poll_all_subscribers_once(force_notify=False)
            except Exception:
                pass
            time.sleep(interval_minutes * 60)

    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    return _STATE


def get_monitor_status() -> dict:
    return dict(_STATE)


if __name__ == "__main__":
    print("Starting standalone 15-minute weather & disaster alert monitor...")
    start_background_monitor(interval_minutes=15)
    while True:
        time.sleep(60)
