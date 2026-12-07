# -*- coding: utf-8 -*-
"""事件存储：SQLite 单表，不依赖任何服务。

表结构（与 docs/P2_系统实现流程.md 一致）：

    events(id, camera, track_id, start_frame, end_frame, start_sec, end_sec,
           ratio, capture, status, created_at)

status 取值：open / handled / false_positive
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    camera      TEXT    NOT NULL,
    track_id    INTEGER,
    start_frame INTEGER,
    end_frame   INTEGER,
    start_sec   REAL,
    end_sec     REAL,
    ratio       REAL,
    capture     TEXT,
    status      TEXT    NOT NULL DEFAULT 'open',
    created_at  TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
);
CREATE INDEX IF NOT EXISTS idx_events_status ON events(status);
CREATE INDEX IF NOT EXISTS idx_events_camera ON events(camera);
CREATE INDEX IF NOT EXISTS idx_events_time ON events(created_at);

CREATE TABLE IF NOT EXISTS cameras (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT    NOT NULL UNIQUE,
    source     TEXT,
    enabled    INTEGER NOT NULL DEFAULT 1,
    created_at TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
);
"""

VALID_STATUS = {"open", "handled", "false_positive"}


def connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def insert_events(conn: sqlite3.Connection, items: list[dict]) -> int:
    """把 events.json 里的条目写库。event_id 由数据库重新分配，避免和旧数据冲突。"""
    rows = [
        (e.get("camera", "cam1"), e.get("track_id"), e.get("start_frame"), e.get("end_frame"),
         e.get("start_sec"), e.get("end_sec"), e.get("ratio"), e.get("capture"), e.get("status", "open"))
        for e in items
    ]
    with conn:
        conn.executemany(
            "INSERT INTO events (camera, track_id, start_frame, end_frame, start_sec, end_sec,"
            " ratio, capture, status) VALUES (?,?,?,?,?,?,?,?,?)", rows)
    return len(rows)


def list_events(conn: sqlite3.Connection, status: str | None = None,
                camera: str | None = None, limit: int = 100, offset: int = 0,
                date_from: str | None = None, date_to: str | None = None) -> list[dict]:
    """date_from / date_to 形如 2026-12-07（含当天）。"""
    sql = "SELECT * FROM events WHERE 1=1"
    args: list = []
    if status:
        sql += " AND status = ?"
        args.append(status)
    if camera:
        sql += " AND camera = ?"
        args.append(camera)
    if date_from:
        sql += " AND substr(created_at, 1, 10) >= ?"
        args.append(date_from)
    if date_to:
        sql += " AND substr(created_at, 1, 10) <= ?"
        args.append(date_to)
    sql += " ORDER BY id DESC LIMIT ? OFFSET ?"
    args += [int(limit), int(offset)]
    return [dict(r) for r in conn.execute(sql, args)]


# ---------------- 摄像头 ----------------

def list_cameras(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute("SELECT * FROM cameras ORDER BY id").fetchall()
    return [dict(r) for r in rows]


def add_camera(conn: sqlite3.Connection, name: str, source: str = "", enabled: bool = True) -> dict:
    with conn:
        cur = conn.execute(
            "INSERT INTO cameras (name, source, enabled) VALUES (?,?,?)",
            (name, source, 1 if enabled else 0))
    return get_camera(conn, int(cur.lastrowid))


def get_camera(conn: sqlite3.Connection, camera_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM cameras WHERE id = ?", (camera_id,)).fetchone()
    return dict(row) if row else None


def set_camera_enabled(conn: sqlite3.Connection, camera_id: int, enabled: bool) -> bool:
    with conn:
        cur = conn.execute("UPDATE cameras SET enabled = ? WHERE id = ?", (1 if enabled else 0, camera_id))
    return cur.rowcount > 0


def delete_camera(conn: sqlite3.Connection, camera_id: int) -> bool:
    with conn:
        cur = conn.execute("DELETE FROM cameras WHERE id = ?", (camera_id,))
    return cur.rowcount > 0



def get_event(conn: sqlite3.Connection, event_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
    return dict(row) if row else None


def set_status(conn: sqlite3.Connection, event_id: int, status: str) -> bool:
    if status not in VALID_STATUS:
        raise ValueError(f"status 只能是 {sorted(VALID_STATUS)}")
    with conn:
        cur = conn.execute("UPDATE events SET status = ? WHERE id = ?", (status, event_id))
    return cur.rowcount > 0


def stats(conn: sqlite3.Connection, day: str | None = None) -> list[dict]:
    """按天 + 摄像头统计。day 形如 2026-12-05，不传=全部。"""
    sql = ("SELECT substr(created_at, 1, 10) AS day, camera, COUNT(*) AS total,"
           " SUM(status = 'false_positive') AS false_positive,"
           " SUM(status = 'handled') AS handled"
           " FROM events")
    args: list = []
    if day:
        sql += " WHERE substr(created_at, 1, 10) = ?"
        args.append(day)
    sql += " GROUP BY day, camera ORDER BY day DESC, camera"
    return [dict(r) for r in conn.execute(sql, args)]
