import json
import os
import sqlite3
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCHEMA_SQL = """-- ============================================================================
-- FleetFace AI — Local SQLite Schema (Demo Web Application)
-- Tables aligned with Report Table 3.2: drivers, shifts, notifications,
-- settings, and sync_queue (Offline-first).
-- ============================================================================

CREATE TABLE IF NOT EXISTS drivers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    driver_code TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL,
    embedding BLOB NOT NULL,
    sample_count INTEGER DEFAULT 5,
    avatar_file TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS shifts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    driver_id INTEGER,
    driver_name TEXT NOT NULL,
    start_time TEXT NOT NULL,
    end_time TEXT,
    duration_sec INTEGER DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    checkin_snapshot TEXT,
    gps_coords TEXT DEFAULT '10.7769,106.7009',
    gps_address TEXT DEFAULT '',
    close_reason TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    title TEXT NOT NULL,
    message TEXT NOT NULL,
    driver_name TEXT,
    similarity REAL DEFAULT 0.0,
    liveness_score REAL DEFAULT 0.0,
    snapshot_file TEXT,
    created_at TEXT NOT NULL,
    synced INTEGER DEFAULT 1
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sync_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cloud_path TEXT NOT NULL,
    json_body TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


class LocalDatabase:
    """
    Offline-first SQLite database for the Local Web Demo.
    Automatically maintains a readable SQL dump file (fleetface_demo.sql) and
    schema reference file (schema.sql) inside demo/data/ so the user can inspect
    or open them directly at any time.
    """

    def __init__(self, db_path: str):
        self.db_path = db_path
        self.data_dir = os.path.dirname(db_path)
        self.sql_export_path = os.path.join(self.data_dir, "fleetface_demo.sql")
        self.schema_sql_path = os.path.join(self.data_dir, "schema.sql")
        os.makedirs(self.data_dir, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()
        self._write_schema_file()
        self.export_sql_dump()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            # Safe migration for existing databases created with earlier versions
            shift_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(shifts)").fetchall()
            }
            if "gps_coords" not in shift_cols:
                conn.execute(
                    "ALTER TABLE shifts ADD COLUMN gps_coords TEXT DEFAULT '10.7769,106.7009'"
                )
            if "gps_address" not in shift_cols:
                conn.execute("ALTER TABLE shifts ADD COLUMN gps_address TEXT DEFAULT ''")
            if "close_reason" not in shift_cols:
                conn.execute("ALTER TABLE shifts ADD COLUMN close_reason TEXT DEFAULT ''")
            conn.commit()

    def _write_schema_file(self) -> None:
        try:
            with open(self.schema_sql_path, "w", encoding="utf-8") as f:
                f.write(SCHEMA_SQL.strip() + "\n")
        except Exception:
            pass

    def export_sql_dump(self) -> str:
        """Export the full local SQLite database to demo/data/fleetface_demo.sql."""
        with self._lock, self._connect() as conn:
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            header = [
                "-- ============================================================================",
                "-- FleetFace AI (Demo Web Local) — Auto-exported SQLite SQL File",
                f"-- Database : {os.path.basename(self.db_path)}",
                f"-- Updated  : {now}",
                "-- Co the mo truc tiep file .sql nay trong VS Code, Notepad, DB Browser hoac DBeaver.",
                "-- ============================================================================",
                "",
            ]
            lines = list(header)
            for stmt in conn.iterdump():
                lines.append(stmt)
            sql_text = "\n".join(lines) + "\n"

            tmp_path = self.sql_export_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write(sql_text)
            os.replace(tmp_path, self.sql_export_path)
            return sql_text

    def read_sql_dump(self) -> str:
        if not os.path.exists(self.sql_export_path):
            return self.export_sql_dump()
        with self._lock:
            with open(self.sql_export_path, "r", encoding="utf-8") as f:
                return f.read()

    # -------------------- SETTINGS --------------------
    def save_settings(self, cfg_dict: Dict[str, Any]) -> None:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._connect() as conn:
            for k, v in cfg_dict.items():
                conn.execute(
                    """
                    INSERT INTO settings (key, value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                    """,
                    (str(k), json.dumps(v, ensure_ascii=False), now),
                )
            conn.commit()
        self.export_sql_dump()

    def load_settings(self) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM settings").fetchall()
            out: Dict[str, Any] = {}
            for r in rows:
                try:
                    out[r["key"]] = json.loads(r["value"])
                except Exception:
                    out[r["key"]] = r["value"]
            return out

    # -------------------- SYNC QUEUE (OFFLINE-FIRST) --------------------
    def enqueue_sync(self, cloud_path: str, payload: Dict[str, Any]) -> None:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO sync_queue (cloud_path, json_body, created_at) VALUES (?, ?, ?)",
                (cloud_path, json.dumps(payload, ensure_ascii=False), now),
            )
            # Keep queue tidy (cap at 200 items in demo)
            conn.execute(
                "DELETE FROM sync_queue WHERE id NOT IN (SELECT id FROM sync_queue ORDER BY id DESC LIMIT 200)"
            )
            conn.commit()
        self.export_sql_dump()

    def pending_sync_count(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM sync_queue").fetchone()
            return int(row["cnt"]) if row else 0

    def pop_sync_items(self, limit: int = 10) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, cloud_path, json_body, created_at FROM sync_queue ORDER BY id ASC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_sync_item(self, item_id: int) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM sync_queue WHERE id = ?", (item_id,))
            conn.commit()
        self.export_sql_dump()

    # -------------------- DRIVERS --------------------
    def add_driver(
        self,
        full_name: str,
        embedding: np.ndarray,
        sample_count: int = 5,
        avatar_file: Optional[str] = None,
    ) -> Dict[str, Any]:
        emb = np.asarray(embedding, dtype=np.float32).flatten()
        norm = float(np.linalg.norm(emb))
        if norm > 1e-8:
            emb = emb / norm

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        code = f"TX-{datetime.now().strftime('%H%M%S')}"
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO drivers (driver_code, full_name, embedding, sample_count, avatar_file, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (code, full_name.strip(), emb.tobytes(), sample_count, avatar_file, now),
            )
            conn.commit()
            res = {
                "id": cur.lastrowid,
                "driver_code": code,
                "full_name": full_name.strip(),
                "sample_count": sample_count,
                "avatar_file": avatar_file,
                "created_at": now,
            }
        self.export_sql_dump()
        return res

    def list_drivers(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, driver_code, full_name, sample_count, avatar_file, created_at FROM drivers ORDER BY id DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_driver(self, driver_id: int) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM drivers WHERE id = ?", (driver_id,))
            conn.commit()
            deleted = cur.rowcount > 0
        if deleted:
            self.export_sql_dump()
        return deleted

    def get_all_embeddings(self) -> List[Tuple[int, str, str, np.ndarray]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, driver_code, full_name, embedding FROM drivers"
            ).fetchall()
            result: List[Tuple[int, str, str, np.ndarray]] = []
            for r in rows:
                emb = np.frombuffer(r["embedding"], dtype=np.float32).copy()
                norm = float(np.linalg.norm(emb))
                if norm > 1e-8:
                    emb = emb / norm
                result.append((r["id"], r["driver_code"], r["full_name"], emb))
            return result

    # -------------------- SHIFTS --------------------
    def get_active_shift(self) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM shifts WHERE status = 'ACTIVE' ORDER BY id DESC LIMIT 1"
            ).fetchone()
            return dict(row) if row else None

    def open_shift(
        self,
        driver_id: int,
        driver_name: str,
        checkin_snapshot: Optional[str] = None,
        gps_coords: str = "10.7769,106.7009",
        gps_address: str = "",
    ) -> Dict[str, Any]:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO shifts (driver_id, driver_name, start_time, status, checkin_snapshot, gps_coords, gps_address)
                VALUES (?, ?, ?, 'ACTIVE', ?, ?, ?)
                """,
                (driver_id, driver_name, now, checkin_snapshot, gps_coords, gps_address),
            )
            conn.commit()
            res = {
                "id": cur.lastrowid,
                "driver_id": driver_id,
                "driver_name": driver_name,
                "start_time": now,
                "end_time": None,
                "duration_sec": 0,
                "status": "ACTIVE",
                "checkin_snapshot": checkin_snapshot,
                "gps_coords": gps_coords,
                "gps_address": gps_address,
                "close_reason": "",
            }
        self.export_sql_dump()
        return res

    def close_active_shift(
        self, duration_sec: int, close_reason: str = "MANUAL_CHECKOUT"
    ) -> Optional[Dict[str, Any]]:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM shifts WHERE status = 'ACTIVE' ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if not row:
                return None
            conn.execute(
                """
                UPDATE shifts
                SET end_time = ?, duration_sec = ?, status = 'CLOSED', close_reason = ?
                WHERE id = ?
                """,
                (now, int(duration_sec), close_reason, row["id"]),
            )
            conn.commit()
            updated = dict(row)
            updated["end_time"] = now
            updated["duration_sec"] = int(duration_sec)
            updated["status"] = "CLOSED"
            updated["close_reason"] = close_reason
        self.export_sql_dump()
        return updated

    def list_shifts(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM shifts ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def list_all_shifts(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM shifts ORDER BY id DESC").fetchall()
            return [dict(r) for r in rows]

    def get_driver_driving_totals(self, driver_id: int) -> Tuple[int, int]:
        """Return (today_closed_sec, week_closed_sec) for a driver from SQLite shifts."""
        now = datetime.now()
        today_prefix = now.strftime("%Y-%m-%d")
        # Monday 00:00:00 of the current week
        week_start = (now - __import__("datetime").timedelta(days=now.weekday())).strftime("%Y-%m-%d 00:00:00")
        with self._lock, self._connect() as conn:
            row_day = conn.execute(
                """
                SELECT COALESCE(SUM(duration_sec), 0) AS total
                FROM shifts
                WHERE driver_id = ? AND status = 'CLOSED' AND start_time LIKE ?
                """,
                (driver_id, f"{today_prefix}%"),
            ).fetchone()
            row_week = conn.execute(
                """
                SELECT COALESCE(SUM(duration_sec), 0) AS total
                FROM shifts
                WHERE driver_id = ? AND status = 'CLOSED' AND start_time >= ?
                """,
                (driver_id, week_start),
            ).fetchone()
            return int(row_day["total"] or 0), int(row_week["total"] or 0)

    # -------------------- NOTIFICATIONS (OWNER APP FEED) --------------------
    def add_notification(
        self,
        event_type: str,
        severity: str,
        title: str,
        message: str,
        driver_name: str = "",
        similarity: float = 0.0,
        liveness_score: float = 0.0,
        snapshot_file: Optional[str] = None,
        synced: int = 1,
    ) -> Dict[str, Any]:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO notifications (
                    event_type, severity, title, message, driver_name,
                    similarity, liveness_score, snapshot_file, created_at, synced
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_type,
                    severity,
                    title,
                    message,
                    driver_name,
                    float(similarity),
                    float(liveness_score),
                    snapshot_file,
                    now,
                    int(synced),
                ),
            )
            conn.commit()
            res = {
                "id": cur.lastrowid,
                "event_type": event_type,
                "severity": severity,
                "title": title,
                "message": message,
                "driver_name": driver_name,
                "similarity": float(similarity),
                "liveness_score": float(liveness_score),
                "snapshot_file": snapshot_file,
                "created_at": now,
                "synced": int(synced),
            }
        self.export_sql_dump()
        return res

    def list_notifications(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM notifications ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def clear_notifications(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM notifications")
            conn.commit()
        self.export_sql_dump()
