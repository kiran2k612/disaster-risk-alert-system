import os
import numpy as np
import pandas as pd

np.random.seed(42)
N = 3000

# Environmental & weather features
rainfall_mm = np.round(np.random.gamma(shape=2.2, scale=22.0, size=N).clip(0, 180), 1)
wind_speed_kmh = np.round(np.random.gamma(shape=2.5, scale=14.0, size=N).clip(0, 130), 1)
temperature_c = np.round(np.random.uniform(20, 44, size=N), 1)
humidity_pct = np.round(np.random.uniform(35, 100, size=N), 1)
water_level_cm = np.round((rainfall_mm * 0.55 + np.random.normal(12, 18, size=N)).clip(0, 150), 1)

# Local infrastructure features
drainage_blockage = np.round(np.random.uniform(0, 10, size=N), 1)
road_damage = np.round(np.random.uniform(0, 10, size=N), 1)
power_outage = np.random.binomial(1, 0.25, size=N)
elevation_m = np.round(np.random.uniform(1, 25, size=N), 1)

# Live community report features
community_reports = np.random.poisson(lam=np.clip(rainfall_mm / 15 + drainage_blockage / 2, 0.5, 25)).clip(0, 35)
avg_report_severity = np.round(
    np.where(community_reports == 0, 0, np.random.uniform(1, 5, size=N)), 1
)

# Combined locality risk score with realistic noise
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
    + np.random.normal(0, 0.03, size=N)
)

risk_level = np.where(
    raw_score < 0.28, "Low",
    np.where(raw_score < 0.44, "Moderate",
    np.where(raw_score < 0.60, "High", "Critical"))
)

df = pd.DataFrame({
    "rainfall_mm": rainfall_mm,
    "wind_speed_kmh": wind_speed_kmh,
    "temperature_c": temperature_c,
    "humidity_pct": humidity_pct,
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
print("Dataset saved to data/locality_disaster_data.csv")
print(df["risk_level"].value_counts())
