import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "tracker_data.db"

DEFAULT_SETTINGS = {
    "wake_by": "06:30",
    "phone_limit_hours": 2.0,
    "sleep_goal_hours": 8.0,
}


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS settings (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            wake_by TEXT NOT NULL,
            phone_limit_hours REAL NOT NULL,
            sleep_goal_hours REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS days (
            date TEXT PRIMARY KEY,
            woke_at TEXT,
            bedtime TEXT,
            phone_hours REAL
        );

        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            block TEXT NOT NULL DEFAULT '',
            text TEXT NOT NULL,
            done INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS week_notes (
            week_start TEXT PRIMARY KEY,
            notes TEXT
        );
        """
    )
    conn.commit()
    conn.close()


# ── Settings ─────────────────────────────────────────────────────────────────

def get_settings():
    conn = get_connection()
    row = conn.execute("SELECT * FROM settings WHERE id = 1").fetchone()
    conn.close()
    if row is None:
        return dict(DEFAULT_SETTINGS)
    return {
        "wake_by": row["wake_by"],
        "phone_limit_hours": row["phone_limit_hours"],
        "sleep_goal_hours": row["sleep_goal_hours"],
    }


def save_settings(wake_by, phone_limit_hours, sleep_goal_hours):
    conn = get_connection()
    conn.execute(
        """
        INSERT INTO settings (id, wake_by, phone_limit_hours, sleep_goal_hours)
        VALUES (1, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            wake_by = excluded.wake_by,
            phone_limit_hours = excluded.phone_limit_hours,
            sleep_goal_hours = excluded.sleep_goal_hours
        """,
        (wake_by, phone_limit_hours, sleep_goal_hours),
    )
    conn.commit()
    conn.close()


# ── Daily log ────────────────────────────────────────────────────────────────

def get_day(date_str):
    conn = get_connection()
    row = conn.execute("SELECT * FROM days WHERE date = ?", (date_str,)).fetchone()
    conn.close()
    if row is None:
        return {"date": date_str, "woke_at": None, "bedtime": None, "phone_hours": None}
    return dict(row)


def get_days_for_range(start_str, end_str):
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM days WHERE date >= ? AND date <= ?", (start_str, end_str)
    ).fetchall()
    conn.close()
    return {row["date"]: dict(row) for row in rows}


def upsert_day(date_str, woke_at, bedtime, phone_hours):
    conn = get_connection()
    conn.execute(
        """
        INSERT INTO days (date, woke_at, bedtime, phone_hours)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(date) DO UPDATE SET
            woke_at = excluded.woke_at,
            bedtime = excluded.bedtime,
            phone_hours = excluded.phone_hours
        """,
        (date_str, woke_at, bedtime, phone_hours),
    )
    conn.commit()
    conn.close()


# ── Study tasks ──────────────────────────────────────────────────────────────

def get_tasks(date_str):
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM tasks WHERE date = ? ORDER BY id", (date_str,)
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_tasks_for_range(start_str, end_str):
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM tasks WHERE date >= ? AND date <= ? ORDER BY date, id",
        (start_str, end_str),
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def add_task(date_str, block, text):
    conn = get_connection()
    conn.execute(
        "INSERT INTO tasks (date, block, text, done) VALUES (?, ?, ?, 0)",
        (date_str, block, text),
    )
    conn.commit()
    conn.close()


def set_task_done(task_id, done):
    conn = get_connection()
    conn.execute("UPDATE tasks SET done = ? WHERE id = ?", (1 if done else 0, task_id))
    conn.commit()
    conn.close()


def delete_task(task_id):
    conn = get_connection()
    conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
    conn.commit()
    conn.close()


# ── Weekly notes ─────────────────────────────────────────────────────────────

def get_week_note(week_start_str):
    conn = get_connection()
    row = conn.execute(
        "SELECT notes FROM week_notes WHERE week_start = ?", (week_start_str,)
    ).fetchone()
    conn.close()
    return row["notes"] if row else ""


def save_week_note(week_start_str, notes):
    conn = get_connection()
    conn.execute(
        """
        INSERT INTO week_notes (week_start, notes) VALUES (?, ?)
        ON CONFLICT(week_start) DO UPDATE SET notes = excluded.notes
        """,
        (week_start_str, notes),
    )
    conn.commit()
    conn.close()
