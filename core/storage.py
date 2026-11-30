import os
import sqlite3
from datetime import datetime, timezone

DB_PATH = os.path.join("data", "bic_store.db")

def init_storage() -> None:
    os.makedirs("data", exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS query_history ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, question TEXT, sql TEXT, latency_s REAL, repaired INTEGER)"
        )

def save_query_record(question: str, sql: str, latency_s: float, repaired: bool) -> None:
    init_storage()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO query_history (ts, question, sql, latency_s, repaired) VALUES (?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), question[:200], sql[:1000], latency_s, int(repaired)),
        )

def get_recent_queries(limit: int = 20) -> list[dict]:
    init_storage()
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT ts, question, sql, latency_s, repaired FROM query_history ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [{"ts": r[0], "question": r[1], "sql": r[2], "latency_s": r[3], "repaired": bool(r[4])} for r in rows]