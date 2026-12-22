import os
import numpy as np
import pandas as pd
import requests

np.random.seed(42)


def fetch_bhimavaram_historical_weather():
    """Fetch real hourly monsoon weather for Bhimavaram from free Open-Meteo Archive API."""
    url = (
        "https://archive-api.open-meteo.com/v1/archive"
        "?latitude=16.5449&longitude=81.5212"
        "&start_date=2025-06-01&end_date=2025-11-30"
        "&hourly=rain,wind_speed_10m,temperature_2m,relative_humidity_2m"
        "&timezone=Asia%2FKolkata"
    )
    try:
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        h = r.json()["hourly"]
        df = pd.DataFrame({
            "rainfall_mm": pd.Series(h["rain"]).fillna(0.0),
            "wind_speed_kmh": pd.Series(h["wind_speed_10m"]).fillna(10.0),
            "temperature_c": pd.Series(h["temperature_2m"]).fillna(30.0),
            "humidity_pct": pd.Series(h["relative_humidity_2m"]).fillna(75.0),
        })
        return df, "Hybrid (Real Open-Meteo Bhimavaram Weather + Locality Profiles)"
    except Exception:
        return None, "Synthetic Fallback"


real_df, source_label = fetch_bhimavaram_historical_weather()

if real_df is not None and len(real_df) >= 2000:
    # Combine real weather rows with extreme storm augmentation so High/Critical classes are well-trained
    real_sample = real_df.sample(n=2200, random_state=42).reset_index(drop=True)
    n_aug = 800
    aug_df = pd.DataFrame({
        "rainfall_mm": np.round(np.random.uniform(35, 175, size=n_aug), 1),
        "wind_speed_kmh": np.round(np.random.uniform(35, 125, size=n_aug), 1),
        "temperature_c": np.round(np.random.uniform(22, 34, size=n_aug), 1),
        "humidity_pct": np.round(np.random.uniform(75, 100, size=n_aug), 1),
    })
    weather_df = pd.concat([real_sample, aug_df], ignore_index=True)
else:
    N = 3000
    weather_df = pd.DataFrame({
        "rainfall_mm": np.round(np.random.gamma(shape=2.2, scale=22.0, size=N).clip(0, 180), 1),
        "wind_speed_kmh": np.round(np.random.gamma(shape=2.5, scale=14.0, size=N).clip(0, 130), 1),
        "temperature_c": np.round(np.random.uniform(20, 44, size=N), 1),
        "humidity_pct": np.round(np.random.uniform(35, 100, size=N), 1),
    })

N = len(weather_df)
rainfall_mm = weather_df["rainfall_mm"].to_numpy()
wind_speed_kmh = weather_df["wind_speed_kmh"].to_numpy()
temperature_c = weather_df["temperature_c"].to_numpy()
humidity_pct = weather_df["humidity_pct"].to_numpy()

water_level_cm = np.round((rainfall_mm * 0.6 + np.random.normal(10, 15, size=N)).clip(0, 150), 1)
drainage_blockage = np.round(np.random.uniform(0, 10, size=N), 1)
road_damage = np.round(np.random.uniform(0, 10, size=N), 1)
power_outage = np.random.binomial(1, np.clip(0.1 + wind_speed_kmh / 200.0, 0.1, 0.7), size=N)
elevation_m = np.round(np.random.uniform(1, 22, size=N), 1)
community_reports = np.random.poisson(lam=np.clip(rainfall_mm / 14 + drainage_blockage / 2.2, 0.5, 25)).clip(0, 35)
avg_report_severity = np.round(np.where(community_reports == 0, 0, np.random.uniform(1, 5, size=N)), 1)

raw_score = (
    0.26 * (rainfall_mm / 150.0)
    + 0.12 * (wind_speed_kmh / 120.0)
    + 0.18 * (water_level_cm / 120.0)
    + 0.13 * (drainage_blockage / 10.0)
    + 0.07 * (road_damage / 10.0)
    + 0.05 * power_outage
    + 0.05 * np.clip((18.0 - elevation_m) / 18.0, 0, 1)
    + 0.06 * np.clip(community_reports / 20.0, 0, 1)
    + 0.08 * (avg_report_severity / 5.0)
    + np.random.normal(0, 0.025, size=N)
)

risk_level = np.where(
    raw_score < 0.26, "Low",
    np.where(raw_score < 0.42, "Moderate",
    np.where(raw_score < 0.58, "High", "Critical"))
)

df = pd.DataFrame({
    "rainfall_mm": np.round(rainfall_mm, 1),
    "wind_speed_kmh": np.round(wind_speed_kmh, 1),
    "temperature_c": np.round(temperature_c, 1),
    "humidity_pct": np.round(humidity_pct, 1),
    "water_level_cm": water_level_cm,
    "drainage_blockage": drainage_blockage,
    "road_damage": road_damage,
    "power_outage": power_outage,
    "elevation_m": elevation_m,
    "community_reports": community_reports,
    "avg_report_severity": avg_report_severity,
    "risk_level": risk_level,
})

os.makedirs("data", exist_ok=True)
df.to_csv("data/locality_disaster_data.csv", index=False)
with open("data/dataset_source.txt", "w") as f:
    f.write(source_label)

print(f"Dataset saved ({len(df)} rows) | Source: {source_label}")
print(df["risk_level"].value_counts())
