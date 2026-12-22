import json
import os
import random
import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium
from streamlit_js_eval import get_geolocation

from utils.alerts import (
    get_bot_username,
    predict_locality_risk,
    reverse_geocode,
    send_telegram_alert,
    trigger_adaptive_alert,
    verify_telegram_link,
)
from utils.database import (
    add_report,
    get_recent_alerts,
    get_recent_reports,
    get_subscribers,
    init_db,
    save_subscriber,
)
from utils.localities import LOCALITIES
from utils.scheduler import get_monitor_status, poll_all_subscribers_once, start_background_monitor
from utils.weather import fetch_elevation, fetch_live_weather

st.set_page_config(
    page_title="Community Disaster Risk & Adaptive Alert System",
    page_icon="🚨",
    layout="wide",
)

try:
    for key in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = st.secrets[key]
except Exception:
    pass

init_db()


@st.cache_resource
def init_auto_monitor():
    return start_background_monitor(interval_minutes=15)


init_auto_monitor()

RISK_COLORS = {"Low": "green", "Moderate": "orange", "High": "red", "Critical": "darkred"}
RISK_ORDER = {"Critical": 3, "High": 2, "Moderate": 1, "Low": 0}

if "link_code" not in st.session_state:
    st.session_state["link_code"] = str(random.randint(1000, 9999))
if "user_chat_id" not in st.session_state:
    st.session_state["user_chat_id"] = ""
if "user_name" not in st.session_state:
    st.session_state["user_name"] = ""


@st.cache_data(ttl=300)
def get_cached_weather(lat: float, lon: float):
    return fetch_live_weather(lat, lon)


@st.cache_data(ttl=3600)
def get_cached_place_name(lat: float, lon: float):
    return reverse_geocode(lat, lon)


@st.cache_data(ttl=3600)
def get_cached_elevation(lat: float, lon: float):
    return fetch_elevation(lat, lon)


@st.cache_data(ttl=3600)
def get_cached_bot_username():
    return get_bot_username()


# --- Sidebar: Live Location + Telegram Linking + Auto-Monitor ---
st.sidebar.title("📍 Your Location & Alerts")

use_gps = st.sidebar.toggle("Use My Browser GPS Location", value=True)
user_location = None

if use_gps:
    loc = get_geolocation()
    if loc and "coords" in loc:
        u_lat = loc["coords"]["latitude"]
        u_lon = loc["coords"]["longitude"]
        u_name = get_cached_place_name(u_lat, u_lon)
        u_elev = get_cached_elevation(u_lat, u_lon)
        user_location = {"name": u_name, "lat": u_lat, "lon": u_lon, "elevation_m": u_elev}
        st.sidebar.success(f"Detected: **{u_name}** ({u_elev} m elev.)")
    else:
        st.sidebar.info("Allow location access in your browser popup to check weather for your exact spot.")

st.sidebar.markdown("---")
st.sidebar.subheader("📲 Link Your Telegram")

bot_user = get_cached_bot_username()
if st.session_state["user_chat_id"]:
    st.sidebar.success(f"Linked as **{st.session_state['user_name']}**")
    if user_location:
        save_subscriber(
            st.session_state["user_chat_id"],
            st.session_state["user_name"],
            user_location["name"],
            user_location["lat"],
            user_location["lon"],
        )
elif bot_user:
    code = st.session_state["link_code"]
    deep_link = f"https://t.me/{bot_user}?start={code}"
    st.sidebar.markdown(f"1. [Open @{bot_user} in Telegram]({deep_link}) and tap **Start**.")
    st.sidebar.markdown("2. Come back here and click **Verify**:")
    if st.sidebar.button("✅ Verify & Link Telegram", use_container_width=True):
        ok, cid, name = verify_telegram_link(code)
        if ok:
            st.session_state["user_chat_id"] = cid
            st.session_state["user_name"] = name
            loc_label = user_location["name"] if user_location else "Bhimavaram Region"
            u_lat = user_location["lat"] if user_location else 16.5449
            u_lon = user_location["lon"] if user_location else 81.5212
            save_subscriber(cid, name, loc_label, u_lat, u_lon)
            send_telegram_alert(
                f"✅ *Linked Successfully!*\nHi {name}, your location (*{loc_label}*) is saved. "
                f"We will poll weather every 15 minutes and send automatic alerts if disaster risk rises.",
                chat_id=cid,
            )
            st.sidebar.success("Telegram linked! Check your phone.")
            st.rerun()
        else:
            st.sidebar.warning(name)
else:
    st.sidebar.warning("Add TELEGRAM_BOT_TOKEN in .env or Streamlit Secrets to enable linking.")

status = get_monitor_status()
st.sidebar.caption(f"🟢 Auto-monitor active (every 15 min) | Last check: {status['last_poll']}")
if st.sidebar.button("🔄 Poll Weather Now", use_container_width=True):
    res_state = poll_all_subscribers_once(force_notify=True)
    st.sidebar.success(f"Checked at {res_state['last_poll']} ({res_state['alerts_sent_last_run']} alert(s) sent)")

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Weather Input Mode")
mode = st.sidebar.radio(
    "Mode",
    ["Live Weather (Open-Meteo)", "Demo Storm Simulation"],
    label_visibility="collapsed",
)

sim_override = None
if mode == "Demo Storm Simulation":
    sim_rain = st.sidebar.slider("Rainfall (mm/hr)", 0.0, 160.0, 95.0, 5.0)
    sim_wind = st.sidebar.slider("Wind Speed (km/h)", 5.0, 120.0, 65.0, 5.0)
    sim_water = st.sidebar.slider("Water Level (cm)", 0.0, 140.0, 70.0, 5.0)
    sim_override = {
        "rainfall_mm": sim_rain,
        "wind_speed_kmh": sim_wind,
        "water_level_cm": sim_water,
    }

# --- Compute Predictions for User GPS + Monitored Localities ---
user_result = None
if user_location:
    u_weather = get_cached_weather(user_location["lat"], user_location["lon"])
    user_result = predict_locality_risk(
        user_location["name"],
        u_weather,
        sim_override=sim_override,
        custom_base={
            "elevation_m": user_location["elevation_m"],
            "drainage_blockage": 5.0,
            "road_damage": 4.0,
        },
    )
    user_result["lat"] = user_location["lat"]
    user_result["lon"] = user_location["lon"]

results = []
for name, info in LOCALITIES.items():
    weather = get_cached_weather(info["lat"], info["lon"])
    res = predict_locality_risk(name, weather, sim_override=sim_override)
    res["lat"] = info["lat"]
    res["lon"] = info["lon"]
    results.append(res)

results.sort(key=lambda r: (RISK_ORDER[r["risk_level"]], r["confidence"]), reverse=True)

# --- Header & Personal Location Banner ---
st.title("🚨 AI-Based Community-Level Disaster Risk & Adaptive Alert System")

if user_result:
    uf = user_result["features"]
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([2.4, 1, 1, 1])
        c1.markdown(f"### 📍 Your Live Area: {user_result['locality']}")
        c1.caption(f"**Key Drivers:** {user_result['drivers']} — {user_result['safety_step']}")
        c2.metric("Your Risk", user_result["risk_level"], f"{user_result['confidence']*100:.0f}% conf.")
        c3.metric("Live Rain", f"{uf['rainfall_mm']} mm", f"Elev. {uf['elevation_m']} m")
        c4.metric("Wind / Temp", f"{uf['wind_speed_kmh']} km/h", f"{uf['temperature_c']}°C")

high_crit = sum(1 for r in results if r["risk_level"] in ("High", "Critical"))
total_reports = len(get_recent_reports(limit=500))
total_subs = len(get_subscribers())

k1, k2, k3, k4 = st.columns(4)
k1.metric("Localities Monitored", len(results) + (1 if user_result else 0))
k2.metric("High / Critical Areas", high_crit)
k3.metric("Community Reports", total_reports)
k4.metric("Linked Telegram Users", total_subs)

tab1, tab2, tab3, tab4 = st.tabs([
    "🗺️ Live Locality Risk Map",
    "📝 Report Local Issue",
    "📢 Adaptive Alerts & Subscribers",
    "📊 AI Model & Metrics",
])

# --- TAB 1: Live Locality Risk Map ---
with tab1:
    center = [user_result["lat"], user_result["lon"]] if user_result else [16.550, 81.515]
    m = folium.Map(location=center, zoom_start=12, tiles="OpenStreetMap")

    if user_result:
        uf = user_result["features"]
        folium.Marker(
            location=[user_result["lat"], user_result["lon"]],
            icon=folium.Icon(color="blue", icon="user"),
            tooltip=f"YOU ({user_result['locality']}): {user_result['risk_level']} Risk",
            popup=folium.Popup(
                f"<b>📍 Your Location: {user_result['locality']}</b><br>"
                f"<b>Risk:</b> {user_result['risk_level']} ({user_result['confidence']*100:.1f}%)<br>"
                f"<b>Drivers:</b> {user_result['drivers']}<br>"
                f"<b>Rain:</b> {uf['rainfall_mm']} mm | <b>Elev:</b> {uf['elevation_m']} m<br>"
                f"<i>{user_result['safety_step']}</i>",
                max_width=300,
            ),
        ).add_to(m)

    for r in results:
        color = RISK_COLORS[r["risk_level"]]
        f = r["features"]
        folium.CircleMarker(
            location=[r["lat"], r["lon"]],
            radius=14 if r["risk_level"] in ("High", "Critical") else 10,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.65,
            tooltip=f"{r['locality']}: {r['risk_level']} Risk",
            popup=folium.Popup(
                f"<b>{r['locality']}</b><br>"
                f"<b>Risk:</b> {r['risk_level']} ({r['confidence']*100:.1f}%)<br>"
                f"<b>Drivers:</b> {r['drivers']}<br>"
                f"<b>Rain:</b> {f['rainfall_mm']} mm | <b>Reports (24h):</b> {f['community_reports']}<br>"
                f"<i>{r['safety_step']}</i>",
                max_width=300,
            ),
        ).add_to(m)

    st_folium(m, width=None, height=430, returned_objects=[])

    st.subheader("Locality Comparison Table")
    all_rows = ([user_result] if user_result else []) + results
    table_rows = [
        {
            "Locality": r["locality"],
            "Risk Level": r["risk_level"],
            "Confidence": f"{r['confidence']*100:.1f}%",
            "Key Risk Drivers": r["drivers"],
            "Reports (24h)": r["features"]["community_reports"],
            "Recommended Action": r["safety_step"],
        }
        for r in all_rows
    ]
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

# --- TAB 2: Community Incident Reporting ---
with tab2:
    st.subheader("Submit a Live Community Incident Report")
    st.caption("Reports automatically factor into locality risk for 24 hours and include duplicate spam protection.")
    locality_choices = ([user_result["locality"]] if user_result else []) + list(LOCALITIES.keys())

    with st.form("report_form", clear_on_submit=True):
        c1, c2 = st.columns(2)
        rep_locality = c1.selectbox("Locality", locality_choices)
        rep_issue = c2.selectbox(
            "Issue Type",
            ["Blocked Drain", "Damaged / Flooded Road", "Power Outage", "Waterlogging", "Fallen Tree"],
        )
        rep_severity = st.slider("Severity (1 = Minor, 5 = Emergency)", 1, 5, 3)
        rep_desc = st.text_input("Short Description (optional)", placeholder="e.g., Main road flooded near bridge")
        if st.form_submit_button("Submit Report & Recalculate Risk", type="primary"):
            ok, msg = add_report(rep_locality, rep_issue, rep_severity, rep_desc)
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.warning(msg)

    recent = get_recent_reports(limit=15)
    if recent:
        st.dataframe(
            pd.DataFrame(recent, columns=["Locality", "Issue Type", "Severity", "Description", "Timestamp"]),
            use_container_width=True,
            hide_index=True,
        )

# --- TAB 3: Adaptive Alerts & Subscribers ---
with tab3:
    st.subheader("Dispatch Adaptive Locality Alerts")
    all_targets = ([user_result] if user_result else []) + results
    selected_loc = st.selectbox("Choose Locality to Alert", [r["locality"] for r in all_targets])
    selected_res = next(r for r in all_targets if r["locality"] == selected_loc)

    st.code(selected_res["alert_message"], language=None)

    b1, b2 = st.columns(2)
    if b1.button(f"📲 Send Telegram Alert for {selected_loc}", type="primary"):
        target_cid = st.session_state["user_chat_id"]
        sent, msg = trigger_adaptive_alert(selected_res, send_telegram=True, chat_id=target_cid)
        st.success("Telegram alert delivered!") if sent else st.warning(msg)

    if b2.button("📢 Broadcast to All Linked Subscribers"):
        subs = get_subscribers()
        if not subs:
            st.info("No subscribers linked yet. Link your Telegram in the sidebar first.")
        else:
            ok_count = 0
            for row in subs:
                sent, _ = send_telegram_alert(selected_res["alert_message"], chat_id=row[0])
                if sent:
                    ok_count += 1
            st.success(f"Sent alert to {ok_count}/{len(subs)} linked Telegram users.")

    st.subheader("Linked Telegram Subscribers (Auto-Polled Every 15 Min)")
    subs = get_subscribers()
    if subs:
        st.dataframe(
            pd.DataFrame(
                subs,
                columns=["Chat ID", "Name", "Location", "Lat", "Lon", "Linked At", "Last Risk", "Last Alert"],
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No users linked yet. Use **Link Your Telegram** in the sidebar to connect in 2 clicks.")

    st.subheader("Alert History Log")
    alerts = get_recent_alerts(limit=15)
    if alerts:
        al_df = pd.DataFrame(alerts, columns=["Locality", "Risk Level", "Confidence", "Message", "Telegram Sent", "Timestamp"])
        al_df["Telegram Sent"] = al_df["Telegram Sent"].map({1: "Yes", 0: "No"})
        st.dataframe(al_df, use_container_width=True, hide_index=True)

# --- TAB 4: AI Model & Metrics ---
with tab4:
    st.subheader("AI Model Comparison & Evaluation")
    if os.path.exists("model/metrics.json"):
        with open("model/metrics.json") as f:
            metrics = json.load(f)

        st.info(
            f"**Active Best Model:** {metrics.get('best_model', 'Random Forest')}  |  "
            f"**Dataset:** {metrics.get('data_source', 'Hybrid')}"
        )

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
        m2.metric("Precision", f"{metrics['precision']*100:.2f}%")
        m3.metric("Recall", f"{metrics['recall']*100:.2f}%")
        m4.metric("F1-Score", f"{metrics['f1_score']*100:.2f}%")
        m5.metric("Alert Speed", f"{metrics['avg_prediction_ms']} ms")

        if "model_comparison" in metrics:
            st.subheader("4-Model Benchmark Comparison")
            st.dataframe(pd.DataFrame(metrics["model_comparison"]), use_container_width=True, hide_index=True)

        col_cm, col_imp = st.columns(2)
        with col_cm:
            if "confusion_matrix" in metrics:
                st.subheader("Confusion Matrix (Actual vs. Predicted)")
                labels = metrics.get("labels", ["Low", "Moderate", "High", "Critical"])
                cm_df = pd.DataFrame(
                    metrics["confusion_matrix"],
                    index=[f"Actual: {l}" for l in labels],
                    columns=[f"Pred: {l}" for l in labels],
                )
                st.dataframe(cm_df, use_container_width=True)

        with col_imp:
            st.subheader("Feature Importance")
            imp_df = pd.DataFrame(
                list(metrics["feature_importance"].items()),
                columns=["Feature", "Importance"],
            ).sort_values("Importance", ascending=False)
            st.bar_chart(imp_df.set_index("Feature"))
    else:
        st.warning("Run `python model/train_model.py` to generate model metrics.")