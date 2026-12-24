import hashlib
import os
import secrets
import sqlite3
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import requests

from .liveness import LightweightLivenessDetector


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _hash_pin(pin: str) -> str:
    return hashlib.sha256(f"fleetface_pin_v2:{pin.strip()}".encode("utf-8")).hexdigest()


class FleetFaceV2Extensions:
    """
    Upgrades FleetFace AI with v2.0 production-hardened capabilities:
      - 1-Photo Owner / Co-Owner Enrollment with Upload Quality Gate (YuNet + SFace INT8/FP32)
      - Hybrid PIN / QR Fallback Code verification
      - 15-second Ring-Buffer MP4 Evidence Clip + 256x256 Suspect Face Crop + SHA-256 Digest
      - Camera Tamper Detection (Blackout > 5s or Simulated Detach)
      - 4 Owner Emergency Actions (Watch Live, Confirm Theft + Legal Hold, It's Me Adaptive Template Update, Temp Pass)
      - Strict 3-State Minimalist Status Mapping (NO_ONE | APPROVED | INTRUDER)
      - Optional real Telegram Bot Emergency Push (via TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID)
    """

    def __init__(self, demo_dir: str) -> None:
        self.demo_dir = Path(demo_dir)
        self.data_dir = self.demo_dir / "data"
        self.evidence_dir = self.data_dir / "evidence_v2"
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "fleetface_v2.db"
        self._lock = threading.RLock()

        # Load YuNet + SFace (prefer INT8 9.9MB if available, else FP32)
        models_dir = self.demo_dir / "models"
        yunet_path = models_dir / "face_detection_yunet_2023mar.onnx"
        sface_int8 = models_dir / "face_recognition_sface_2021dec_int8.onnx"
        sface_fp32 = models_dir / "face_recognition_sface_2021dec.onnx"
        sface_path = sface_int8 if sface_int8.exists() else sface_fp32

        cv2.setNumThreads(2)
        self.detector = cv2.FaceDetectorYN.create(str(yunet_path), "", (320, 320), 0.72, 0.30, 500)
        self.recognizer = cv2.FaceRecognizerSF.create(str(sface_path), "")
        self.model_name = sface_path.name
        self.liveness = LightweightLivenessDetector(threshold=0.45)

        self.ring_buffer: deque[np.ndarray] = deque(maxlen=90)
        self.last_alert_embeddings: dict[str, tuple[np.ndarray, str]] = {}
        self.vehicle_plate = os.getenv("VEHICLE_PLATE", "51K-123.45")
        self.telegram_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
        self.telegram_chat = os.getenv("TELEGRAM_CHAT_ID", "")

        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(str(self.db_path), check_same_thread=False)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys = ON;")
        return c

    def _init_db(self) -> None:
        with self._lock, self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS v2_drivers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'OWNER',
                    pin_hash TEXT NOT NULL,
                    qr_code TEXT NOT NULL UNIQUE,
                    expires_at TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS v2_embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    driver_id INTEGER NOT NULL,
                    vector_blob BLOB NOT NULL,
                    lighting_mode TEXT NOT NULL DEFAULT 'RGB_DAY',
                    source TEXT NOT NULL DEFAULT 'UPLOAD',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(driver_id) REFERENCES v2_drivers(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS v2_alerts (
                    id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    similarity_score REAL DEFAULT 0.0,
                    lighting_mode TEXT DEFAULT 'RGB_DAY',
                    face_crop_path TEXT,
                    cabin_snapshot_path TEXT,
                    clip_path TEXT,
                    sha256_digest TEXT,
                    gps_lat REAL DEFAULT 10.776889,
                    gps_lng REAL DEFAULT 106.700806,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    legal_hold INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                """
            )

    def push_frame(self, bgr: np.ndarray) -> None:
        if bgr is not None and bgr.size > 0:
            with self._lock:
                self.ring_buffer.append(bgr.copy())

    def check_and_extract_single_photo(self, bgr: np.ndarray) -> tuple[bool, str, Optional[np.ndarray], str]:
        if bgr is None or bgr.size == 0:
            return False, "Invalid image.", None, "RGB_DAY"
        h, w = bgr.shape[:2]
        with self._lock:
            self.detector.setInputSize((w, h))
            _, faces = self.detector.detect(bgr)
        if faces is None or len(faces) == 0:
            return False, "No face detected. Upload a clear front-facing photo.", None, "RGB_DAY"
        if len(faces) > 1:
            return False, f"Detected {len(faces)} faces. Upload exactly 1 person.", None, "RGB_DAY"
        row = faces[0]
        x, y, fw, fh = [int(v) for v in row[:4]]
        if fw < 72:
            return False, f"Face too small ({fw}px < 72px).", None, "RGB_DAY"
        crop = bgr[max(0, y):min(h, y + fh), max(0, x):min(w, x + fw)]
        blur = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()) if crop.size else 0.0
        if blur < 35.0:
            return False, f"Image too blurry (Laplacian={blur:.1f}).", None, "RGB_DAY"
        lighting = self.liveness.detect_lighting_mode(bgr)
        with self._lock:
            aligned = self.recognizer.alignCrop(bgr, row)
            feat = self.recognizer.feature(aligned).reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(feat))
        if norm > 1e-8:
            feat = feat / norm
        return True, f"Accepted (blur={blur:.1f}, width={fw}px, mode={lighting})", feat, lighting

    def enroll_one_photo(
        self, name: str, role: str, pin: str, bgr: np.ndarray, expires_hours: Optional[int] = None
    ) -> tuple[bool, str, Optional[dict[str, Any]]]:
        ok, msg, vec, lighting = self.check_and_extract_single_photo(bgr)
        if not ok or vec is None:
            return False, msg, None
        drv = self.create_driver_record(name, role, pin, vec, lighting, expires_hours)
        return True, msg, drv

    def create_driver_record(
        self,
        name: str,
        role: str,
        pin: str,
        vec: Optional[np.ndarray],
        lighting: str = "RGB_DAY",
        expires_hours: Optional[int] = None,
    ) -> dict[str, Any]:
        qr_code = f"FF-{secrets.token_hex(4).upper()}"
        now = _utc_iso()
        exp = None
        if expires_hours:
            exp = (datetime.now(timezone.utc) + timedelta(hours=expires_hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._lock, self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO v2_drivers (name, role, pin_hash, qr_code, expires_at, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (name.strip(), role, _hash_pin(pin), qr_code, exp, now),
            )
            did = cur.lastrowid
            if vec is not None:
                v = np.asarray(vec, dtype=np.float32).reshape(-1)
                conn.execute(
                    "INSERT INTO v2_embeddings (driver_id, vector_blob, lighting_mode, source, created_at) VALUES (?, ?, ?, 'UPLOAD', ?)",
                    (did, v.tobytes(), lighting, now),
                )
        return self.get_driver(did)

    def get_driver(self, driver_id: int) -> Optional[dict[str, Any]]:
        with self._lock, self._conn() as conn:
            row = conn.execute(
                """
                SELECT d.*, (SELECT COUNT(*) FROM v2_embeddings e WHERE e.driver_id = d.id) AS template_count
                FROM v2_drivers d WHERE d.id = ?
                """,
                (driver_id,),
            ).fetchone()
            return dict(row) if row else None

    def list_drivers(self) -> list[dict[str, Any]]:
        with self._lock, self._conn() as conn:
            rows = conn.execute(
                """
                SELECT d.id, d.name, d.role, d.qr_code, d.expires_at, d.created_at,
                       (SELECT COUNT(*) FROM v2_embeddings e WHERE e.driver_id = d.id) AS template_count
                FROM v2_drivers d ORDER BY d.id ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def add_adaptive_template(self, driver_id: int, vec: np.ndarray, lighting_mode: str = "RGB_DAY") -> int:
        v = np.asarray(vec, dtype=np.float32).reshape(-1)
        now = _utc_iso()
        with self._lock, self._conn() as conn:
            rows = conn.execute(
                "SELECT id, source FROM v2_embeddings WHERE driver_id = ? ORDER BY id ASC", (driver_id,)
            ).fetchall()
            if len(rows) >= 5:
                adapt = [r["id"] for r in rows if r["source"] == "ADAPTIVE_CABIN"]
                if adapt:
                    conn.execute("DELETE FROM v2_embeddings WHERE id = ?", (adapt[0],))
                else:
                    return len(rows)
            conn.execute(
                "INSERT INTO v2_embeddings (driver_id, vector_blob, lighting_mode, source, created_at) VALUES (?, ?, ?, 'ADAPTIVE_CABIN', ?)",
                (driver_id, v.tobytes(), lighting_mode, now),
            )
            return int(conn.execute("SELECT COUNT(*) FROM v2_embeddings WHERE driver_id = ?", (driver_id,)).fetchone()[0])

    def verify_pin_or_qr(self, code: str) -> Optional[dict[str, Any]]:
        cleaned = code.strip()
        if not cleaned:
            return None
        now = _utc_iso()
        ph = _hash_pin(cleaned)
        with self._lock, self._conn() as conn:
            row = conn.execute(
                """
                SELECT * FROM v2_drivers
                WHERE (expires_at IS NULL OR expires_at > ?)
                  AND (pin_hash = ? OR UPPER(qr_code) = UPPER(?))
                LIMIT 1
                """,
                (now, ph, cleaned),
            ).fetchone()
            return dict(row) if row else None

    def create_emergency_evidence(
        self,
        event_type: str,
        bgr: Optional[np.ndarray] = None,
        bbox: Optional[list[int]] = None,
        similarity: float = 0.0,
        embedding: Optional[np.ndarray] = None,
        gps_lat: float = 10.776889,
        gps_lng: float = 106.700806,
    ) -> dict[str, Any]:
        alert_id = f"ff_evt_{int(time.time())}_{secrets.token_hex(3)}"
        with self._lock:
            frame = bgr.copy() if (bgr is not None and bgr.size > 0) else (
                self.ring_buffer[-1].copy() if self.ring_buffer else np.zeros((360, 640, 3), dtype=np.uint8)
            )
            ring_copy = list(self.ring_buffer) or [frame]

        lighting = self.liveness.detect_lighting_mode(frame)
        # 256x256 Suspect Face Crop
        h_img, w_img = frame.shape[:2]
        if bbox and len(bbox) == 4:
            x, y, fw, fh = bbox
            px, py = int(fw * 0.25), int(fh * 0.25)
            crop = frame[max(0, y - py):min(h_img, y + fh + py), max(0, x - px):min(w_img, x + fw + px)]
            face_256 = cv2.resize(crop if crop.size else frame, (256, 256))
        else:
            face_256 = cv2.resize(frame, (256, 256))

        face_path = self.evidence_dir / f"{alert_id}_face.jpg"
        cabin_path = self.evidence_dir / f"{alert_id}_cabin.jpg"
        clip_path = self.evidence_dir / f"{alert_id}_clip.mp4"

        cv2.imwrite(str(face_path), face_256, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        cv2.imwrite(str(cabin_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])

        clip_url = None
        ch, cw = ring_copy[0].shape[:2]
        writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), 6.0, (cw, ch))
        if writer.isOpened():
            for fr in ring_copy:
                writer.write(cv2.resize(fr, (cw, ch)) if fr.shape[:2] != (ch, cw) else fr)
            writer.release()
            if clip_path.exists() and clip_path.stat().st_size > 0:
                clip_url = f"/evidence_v2/{clip_path.name}"

        hsh = hashlib.sha256()
        for p in (face_path, cabin_path, clip_path):
            if p.exists():
                hsh.update(p.read_bytes())
        digest = hsh.hexdigest()
        now = _utc_iso()

        with self._lock, self._conn() as conn:
            conn.execute(
                """
                INSERT INTO v2_alerts (
                    id, event_type, similarity_score, lighting_mode,
                    face_crop_path, cabin_snapshot_path, clip_path,
                    sha256_digest, gps_lat, gps_lng, status, legal_hold, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', 0, ?)
                """,
                (
                    alert_id,
                    event_type,
                    round(float(similarity), 4),
                    lighting,
                    f"/evidence_v2/{face_path.name}",
                    f"/evidence_v2/{cabin_path.name}",
                    clip_url,
                    digest,
                    gps_lat,
                    gps_lng,
                    now,
                ),
            )
        if embedding is not None:
            self.last_alert_embeddings[alert_id] = (embedding, lighting)
        alert = self.get_alert(alert_id)
        threading.Thread(target=self._send_telegram, args=(alert, face_path), daemon=True).start()
        return alert

    def _send_telegram(self, alert: dict[str, Any], face_path: Path) -> None:
        if not self.telegram_token or not self.telegram_chat:
            return
        url = f"https://api.telegram.org/bot{self.telegram_token}/sendPhoto"
        caption = (
            f"EMERGENCY: {alert['event_type']} | {self.vehicle_plate}\n"
            f"Cosine: {alert['similarity_score']} | Mode: {alert['lighting_mode']}\n"
            f"GPS: https://maps.google.com/?q={alert['gps_lat']},{alert['gps_lng']}\n"
            f"SHA-256: {alert['sha256_digest'][:16]}..."
        )
        try:
            with open(face_path, "rb") as f:
                requests.post(url, data={"chat_id": self.telegram_chat, "caption": caption}, files={"photo": f}, timeout=8)
        except Exception:
            pass

    def get_alert(self, alert_id: str) -> Optional[dict[str, Any]]:
        with self._lock, self._conn() as conn:
            r = conn.execute("SELECT * FROM v2_alerts WHERE id = ?", (alert_id,)).fetchone()
            return dict(r) if r else None

    def list_alerts(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock, self._conn() as conn:
            rows = conn.execute("SELECT * FROM v2_alerts ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def handle_owner_action(
        self, alert_id: str, action: str, driver_id: Optional[int] = None, hours: int = 2
    ) -> dict[str, Any]:
        alert = self.get_alert(alert_id)
        if not alert:
            return {"ok": False, "error": "Alert not found."}

        if action == "confirm_theft":
            with self._lock, self._conn() as conn:
                conn.execute("UPDATE v2_alerts SET status = 'CONFIRMED_THEFT', legal_hold = 1 WHERE id = ?", (alert_id,))
            return {"ok": True, "action": action, "alert": self.get_alert(alert_id)}

        if action == "its_me":
            drivers = self.list_drivers()
            tid = driver_id or (drivers[0]["id"] if drivers else None)
            new_cnt = None
            if tid is not None and alert_id in self.last_alert_embeddings:
                vec, lmode = self.last_alert_embeddings[alert_id]
                new_cnt = self.add_adaptive_template(tid, vec, lmode)
            with self._lock, self._conn() as conn:
                conn.execute("UPDATE v2_alerts SET status = 'DISMISSED_OWNER', legal_hold = 0 WHERE id = ?", (alert_id,))
            return {"ok": True, "action": action, "adaptive_template_count": new_cnt, "alert": self.get_alert(alert_id)}

        if action == "grant_temp_pass":
            vec_info = self.last_alert_embeddings.get(alert_id)
            tdrv = self.create_driver_record(
                name=f"Temp Driver ({hours}h)",
                role="TEMP_DRIVER",
                pin="0000",
                vec=vec_info[0] if vec_info else None,
                lighting=vec_info[1] if vec_info else "RGB_DAY",
                expires_hours=hours,
            )
            with self._lock, self._conn() as conn:
                conn.execute("UPDATE v2_alerts SET status = 'TEMP_AUTHORIZED', legal_hold = 0 WHERE id = ?", (alert_id,))
            return {"ok": True, "action": action, "temp_driver": tdrv, "alert": self.get_alert(alert_id)}

        return {"ok": False, "error": f"Unsupported action: {action}"}

    def compute_three_state(self, engine_status: dict[str, Any]) -> dict[str, Any]:
        """Strict 3-label state mapping for Minimalist Owner UI."""
        alerts = self.list_alerts(limit=5)
        open_alert = next((a for a in alerts if a["status"] in ("OPEN", "CONFIRMED_THEFT")), None)
        mode = str(engine_status.get("mode", "IDLE")).upper()
        if open_alert or mode in ("UNKNOWN", "SPOOFING", "TAMPER"):
            return {
                "label_code": "INTRUDER",
                "label_vi": "BÁO ĐỘNG: NGƯỜI LẠ",
                "alert": open_alert,
            }
        if engine_status.get("shift_active") or mode in ("TRACKING", "IDENTIFIED"):
            return {
                "label_code": "APPROVED",
                "label_vi": "CÓ NGƯỜI ĐƯỢC DUYỆT",
                "driver_name": engine_status.get("current_driver", "Chủ xe"),
                "similarity": engine_status.get("similarity", 0.0),
            }
        return {
            "label_code": "NO_ONE",
            "label_vi": "KHÔNG CÓ AI",
            "acc_on": bool(engine_status.get("acc_on", False)),
        }
