import requests


def fetch_live_weather(lat: float, lon: float) -> dict:
    """Fetch current weather from free Open-Meteo API (no API key required)."""
    url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        f"&current=temperature_2m,relative_humidity_2m,rain,wind_speed_10m"
    )
    try:
        resp = requests.get(url, timeout=6)
        resp.raise_for_status()
        cur = resp.json().get("current", {})
        rainfall = float(cur.get("rain", 0.0))
        return {
            "rainfall_mm": round(rainfall, 1),
            "wind_speed_kmh": round(float(cur.get("wind_speed_10m", 10.0)), 1),
            "temperature_c": round(float(cur.get("temperature_2m", 30.0)), 1),
            "humidity_pct": round(float(cur.get("relative_humidity_2m", 70.0)), 1),
            "water_level_cm": round(min(150.0, rainfall * 1.8 + 8.0), 1),
            "source": "Live (Open-Meteo)",
        }
    except Exception:
        return {
            "rainfall_mm": 12.0,
            "wind_speed_kmh": 18.0,
            "temperature_c": 31.0,
            "humidity_pct": 74.0,
            "water_level_cm": 20.0,
            "source": "Fallback (Offline)",
        }


def fetch_elevation(lat: float, lon: float) -> float:
    """Fetch real terrain elevation (meters) from Open-Meteo's free Elevation API."""
    try:
        resp = requests.get(
            f"https://api.open-meteo.com/v1/elevation?latitude={lat}&longitude={lon}",
            timeout=6,
        )
        resp.raise_for_status()
        elev = resp.json().get("elevation", [6.0])
        return round(float(elev[0]), 1) if elev else 6.0
    except Exception:
        return 6.0
