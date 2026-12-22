import os
import sqlite3
from datetime import datetime, timedelta

DB_PATH = "data/disaster_alerts.db"


def get_conn():
    os.makedirs("data", exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_db():
    with get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS community_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                locality TEXT NOT NULL,
                issue_type TEXT NOT NULL,
                severity INTEGER NOT NULL,
                description TEXT,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS alert_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                locality TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                confidence REAL NOT NULL,
                message TEXT NOT NULL,
                telegram_sent INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS subscribers (
                chat_id TEXT PRIMARY KEY,
                name TEXT,
                location_name TEXT,
                lat REAL,
                lon REAL,
                linked_at TEXT NOT NULL,
                last_risk_level TEXT DEFAULT 'Low',
                last_alert_at TEXT DEFAULT ''
            )
        """)
        cols = [r[1] for r in conn.execute("PRAGMA table_info(subscribers)").fetchall()]
        if "last_risk_level" not in cols:
            conn.execute("ALTER TABLE subscribers ADD COLUMN last_risk_level TEXT DEFAULT 'Low'")
        if "last_alert_at" not in cols:
            conn.execute("ALTER TABLE subscribers ADD COLUMN last_alert_at TEXT DEFAULT ''")


def add_report(locality: str, issue_type: str, severity: int, description: str = "") -> tuple[bool, str]:
    """Save a community report with 2-minute duplicate spam protection."""
    init_db()
    cutoff = (datetime.now() - timedelta(minutes=2)).strftime("%Y-%m-%d %H:%M:%S")
    with get_conn() as conn:
        dup = conn.execute(
            """SELECT id FROM community_reports
               WHERE locality = ? AND issue_type = ? AND created_at >= ? LIMIT 1""",
            (locality, issue_type, cutoff),
        ).fetchone()
        if dup:
            return False, f"A similar {issue_type} report for {locality} was just logged (duplicate protection)."

        conn.execute(
            """INSERT INTO community_reports (locality, issue_type, severity, description, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (locality, issue_type, int(severity), description.strip(), datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
    return True, f"Report logged for **{locality}**! Risk map updated."


def get_locality_report_stats(locality: str, hours: int = 24):
    """Aggregate only active community reports from the last `hours` (24h decay)."""
    init_db()
    cutoff = (datetime.now() - timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT issue_type, severity FROM community_reports
               WHERE locality = ? AND created_at >= ?
               ORDER BY id DESC LIMIT 30""",
            (locality, cutoff),
        ).fetchall()

    if not rows:
        return {"count": 0, "avg_severity": 0.0, "power_outage": 0, "drain_boost": 0.0, "road_boost": 0.0}

    count = len(rows)
    avg_sev = sum(r[1] for r in rows) / count
    power_outage = 1 if any(r[0] == "Power Outage" for r in rows) else 0
    drain_boost = min(3.0, sum(1.0 for r in rows if r[0] == "Blocked Drain"))
    road_boost = min(3.0, sum(1.0 for r in rows if r[0] == "Damaged / Flooded Road"))

    return {
        "count": count,
        "avg_severity": round(avg_sev, 1),
        "power_outage": power_outage,
        "drain_boost": drain_boost,
        "road_boost": road_boost,
    }


def get_recent_reports(limit: int = 20):
    init_db()
    with get_conn() as conn:
        return conn.execute(
            "SELECT locality, issue_type, severity, description, created_at FROM community_reports ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()


def log_alert(locality: str, risk_level: str, confidence: float, message: str, telegram_sent: bool):
    init_db()
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO alert_logs (locality, risk_level, confidence, message, telegram_sent, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (locality, risk_level, round(confidence, 3), message, int(telegram_sent), datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )


def get_recent_alerts(limit: int = 20):
    init_db()
    with get_conn() as conn:
        return conn.execute(
            "SELECT locality, risk_level, confidence, message, telegram_sent, created_at FROM alert_logs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()


def save_subscriber(chat_id: str, name: str, location_name: str, lat: float, lon: float):
    init_db()
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO subscribers (chat_id, name, location_name, lat, lon, linked_at)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(chat_id) DO UPDATE SET
                 name=excluded.name,
                 location_name=excluded.location_name,
                 lat=excluded.lat,
                 lon=excluded.lon""",
            (str(chat_id), name, location_name, lat, lon, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )


def get_subscribers():
    init_db()
    with get_conn() as conn:
        return conn.execute(
            "SELECT chat_id, name, location_name, lat, lon, linked_at, last_risk_level, last_alert_at FROM subscribers ORDER BY linked_at DESC"
        ).fetchall()


def update_subscriber_alert_state(chat_id: str, risk_level: str):
    init_db()
    with get_conn() as conn:
        conn.execute(
            "UPDATE subscribers SET last_risk_level = ?, last_alert_at = ? WHERE chat_id = ?",
            (risk_level, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), str(chat_id)),
        )
