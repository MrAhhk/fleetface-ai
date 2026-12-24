import json
import os
import threading
import time
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.cloud_sync import FreeCloudSync
from core.database import LocalDatabase
from core.liveness import LightweightLivenessDetector


def save_jpg_unicode(path: str, img_bgr: np.ndarray, quality: int = 88) -> bool:
    """Save JPEG safely on Windows even when directory path contains Vietnamese characters."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return False
    with open(path, "wb") as f:
        f.write(buf.tobytes())
    return True


def create_csrt_tracker() -> Tuple[Any, str]:
    """Create genuine OpenCV CSRT Tracker (requires opencv-contrib-python)."""
    if hasattr(cv2, "TrackerCSRT_create"):
        return cv2.TrackerCSRT_create(), "CSRT"
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
        return cv2.legacy.TrackerCSRT_create(), "CSRT (legacy)"
    if hasattr(cv2, "TrackerMIL_create"):
        return cv2.TrackerMIL_create(), "MIL (fallback)"
    raise RuntimeError("No compatible OpenCV tracker found. Install opencv-contrib-python.")


def _load_vi_font(size: int) -> ImageFont.FreeTypeFont:
    candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ]
    for fp in candidates:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


class VietnameseOverlay:
    """
    High-speed UTF-8 Vietnamese overlay renderer for 30 FPS real-time video.
    Caches Pillow-rendered RGBA patches by text/color key and alpha-blends only
    the tiny HUD rectangles onto OpenCV BGR frames (< 0.8 ms/frame vs ~20 ms full-frame PIL).
    """

    def __init__(self) -> None:
        self.font_lg = _load_vi_font(16)
        self.font_md = _load_vi_font(13)
        self.font_sm = _load_vi_font(12)
        self._cache: Dict[Any, Tuple[np.ndarray, np.ndarray]] = {}

    def _put_cache(self, key: Any, pil_rgba: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(pil_rgba, dtype=np.uint8)
        bgr = arr[:, :, [2, 1, 0]].astype(np.float32)
        alpha = (arr[:, :, 3:4].astype(np.float32)) / 255.0
        if len(self._cache) >= 96:
            self._cache.clear()
        self._cache[key] = (bgr, alpha)
        return bgr, alpha

    @staticmethod
    def _blend_patch(out: np.ndarray, x: int, y: int, bgr: np.ndarray, alpha: np.ndarray) -> None:
        h_img, w_img = out.shape[:2]
        ph, pw = bgr.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w_img, x + pw), min(h_img, y + ph)
        if x2 <= x1 or y2 <= y1:
            return
        px1, py1 = x1 - x, y1 - y
        px2, py2 = px1 + (x2 - x1), py1 + (y2 - y1)
        roi = out[y1:y2, x1:x2].astype(np.float32)
        a = alpha[py1:py2, px1:px2]
        b = bgr[py1:py2, px1:px2]
        out[y1:y2, x1:x2] = (roi * (1.0 - a) + b * a).astype(np.uint8)

    def _get_panel_patch(self, top_left_lines: List[Tuple[str, Tuple[int, int, int]]]) -> Tuple[np.ndarray, np.ndarray]:
        key = ("panel", tuple(top_left_lines))
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        pw = 342
        ph = 14 + len(top_left_lines) * 20
        img = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img, "RGBA")
        draw.rounded_rectangle([(0, 0), (pw - 1, ph - 1)], radius=8, fill=(12, 16, 26, 200))
        ty = 6
        for text, rgb in top_left_lines:
            draw.text((10, ty), text, font=self.font_sm, fill=(*rgb, 255))
            ty += 20
        return self._put_cache(key, img)

    def _get_pill_patch(
        self, box_label: str, box_sublabel: str, box_color_bgr: Tuple[int, int, int]
    ) -> Tuple[np.ndarray, np.ndarray]:
        key = ("pill", box_label, box_sublabel, box_color_bgr)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        pw, ph = 246, 38
        rgb_box = (box_color_bgr[2], box_color_bgr[1], box_color_bgr[0])
        img = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img, "RGBA")
        draw.rounded_rectangle([(0, 0), (pw - 1, ph - 1)], radius=6, fill=(*rgb_box, 225))
        draw.text((8, 3), box_label, font=self.font_md, fill=(255, 255, 255, 255))
        if box_sublabel:
            draw.text((8, 20), box_sublabel, font=self.font_sm, fill=(241, 245, 249, 255))
        return self._put_cache(key, img)

    def _get_banner_patch(
        self, w_img: int, banner_text: str, banner_bg_bgr: Tuple[int, int, int]
    ) -> Tuple[np.ndarray, np.ndarray]:
        key = ("banner", w_img, banner_text, banner_bg_bgr)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        ph = 36
        rgb_bg = (banner_bg_bgr[2], banner_bg_bgr[1], banner_bg_bgr[0])
        img = Image.new("RGBA", (w_img, ph), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img, "RGBA")
        draw.rectangle([(0, 0), (w_img - 1, ph - 1)], fill=(*rgb_bg, 232))
        draw.text((14, 8), banner_text, font=self.font_md, fill=(255, 255, 255, 255))
        return self._put_cache(key, img)

    def draw_badges(
        self,
        frame_bgr: np.ndarray,
        top_left_lines: List[Tuple[str, Tuple[int, int, int]]],
        bbox: Optional[Tuple[int, int, int, int]],
        box_label: str,
        box_sublabel: str,
        box_color_bgr: Tuple[int, int, int],
        banner_text: Optional[str] = None,
        banner_bg_bgr: Tuple[int, int, int] = (220, 38, 38),
    ) -> np.ndarray:
        out = frame_bgr.copy()
        h_img, w_img = out.shape[:2]

        # Draw bounding box & corner ticks directly in OpenCV for speed
        if bbox is not None:
            x, y, w, h = [int(v) for v in bbox]
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(w_img - 1, x + w), min(h_img - 1, y + h)
            cv2.rectangle(out, (x1, y1), (x2, y2), box_color_bgr, 2)
            c_len = max(12, min(22, (x2 - x1) // 5))
            for cx, cy, dx, dy in [
                (x1, y1, 1, 1),
                (x2, y1, -1, 1),
                (x1, y2, 1, -1),
                (x2, y2, -1, -1),
            ]:
                cv2.line(out, (cx, cy), (cx + dx * c_len, cy), box_color_bgr, 4)
                cv2.line(out, (cx, cy), (cx, cy + dy * c_len), box_color_bgr, 4)

        # Top-left HUD cached patch
        if top_left_lines:
            p_bgr, p_alpha = self._get_panel_patch(top_left_lines)
            self._blend_patch(out, 8, 8, p_bgr, p_alpha)

        # Box label pill cached patch
        if bbox is not None and box_label:
            x, y, w, h = [int(v) for v in bbox]
            lx = max(6, min(w_img - 250, x))
            ly = max(8, y - 42)
            p_bgr, p_alpha = self._get_pill_patch(box_label, box_sublabel, box_color_bgr)
            self._blend_patch(out, lx, ly, p_bgr, p_alpha)

        # Bottom alert / enrollment banner cached patch
        if banner_text:
            p_bgr, p_alpha = self._get_banner_patch(w_img, banner_text, banner_bg_bgr)
            self._blend_patch(out, 0, h_img - 36, p_bgr, p_alpha)

        return out


ENROLL_STEPS: List[Dict[str, str]] = [
    {
        "key": "FRONT",
        "title": "Chính diện",
        "arrow": "●",
        "instruction": "Bước 1/5: Nhìn thẳng CHÍNH DIỆN vào camera và giữ yên",
        "tts": "Bước 1. Vui lòng nhìn thẳng chính diện vào camera và giữ yên.",
    },
    {
        "key": "LEFT",
        "title": "Bên trái",
        "arrow": "←",
        "instruction": "Bước 2/5: Từ từ quay mặt nhẹ sang BÊN TRÁI và giữ yên",
        "tts": "Bước 2. Từ từ quay mặt nhẹ sang bên trái và giữ yên.",
    },
    {
        "key": "RIGHT",
        "title": "Bên phải",
        "arrow": "→",
        "instruction": "Bước 3/5: Từ từ quay mặt nhẹ sang BÊN PHẢI và giữ yên",
        "tts": "Bước 3. Từ từ quay mặt nhẹ sang bên phải và giữ yên.",
    },
    {
        "key": "UP",
        "title": "Ngước lên",
        "arrow": "↑",
        "instruction": "Bước 4/5: Từ từ ngước nhẹ khuôn mặt LÊN TRÊN và giữ yên",
        "tts": "Bước 4. Từ từ ngước nhẹ khuôn mặt lên trên và giữ yên.",
    },
    {
        "key": "DOWN",
        "title": "Cúi xuống",
        "arrow": "↓",
        "instruction": "Bước 5/5: Từ từ cúi nhẹ khuôn mặt XUỐNG DƯỚI và giữ yên",
        "tts": "Bước 5. Từ từ cúi nhẹ khuôn mặt xuống dưới và giữ yên.",
    },
]


@dataclass
class EngineConfig:
    frame_w: int = 640
    frame_h: int = 360
    cosine_threshold: float = 0.40      # SFace/MobileFaceNet standard >= 0.363
    reverify_n: int = 45                # Re-verify every N frames (~1.5-2.5s)
    voting_k: int = 3                   # PA 4: k consecutive votes to confirm
    cooldown_sec: float = 30.0          # PA 4: Cooldown (30-60s) between repeated alerts
    overtime_cooldown_sec: float = 300.0  # PA 4: Dedicated cooldown (5-10 min) for OVERTIME
    max_shift_sec: int = 14400          # Luật TTATGTĐB VN (Điều 64): tối đa 4 giờ (14.400s) lái liên tục
    pre_warn_before_sec: int = 900      # Nhắc sớm trước 15 phút (mốc 3h45p) để tìm điểm dừng nghỉ
    max_daily_sec: int = 36000          # Mốc theo dõi tổng giờ lái trong ngày: 10 giờ (36.000s)
    max_weekly_sec: int = 172800        # Mốc theo dõi tổng giờ lái trong tuần: 48 giờ (172.800s)
    missing_frames_max: int = 90        # Legacy frame counter (kept for compatibility)
    missing_timeout_sec: float = 120.0  # Alert DRIVER_MISSING only after 120s (2 min) absent from frame
    liveness_enabled: bool = True       # PA 3: Anti-spoofing enabled
    liveness_threshold: float = 0.45
    acc_on: bool = True                 # Vehicle ACC ignition state (OFF triggers auto Check-out)
    gps_coords: str = "10.7769, 106.7009"
    gps_ward: str = "Phường Bến Nghé"
    gps_district: str = "Quận 1"
    gps_province: str = "TP. Hồ Chí Minh"
    gps_address: str = "Phường Bến Nghé, Quận 1, TP. Hồ Chí Minh"
    gps_label: str = "Phường Bến Nghé, Quận 1, TP. Hồ Chí Minh"
    video_source_mode: str = "auto"     # auto | webcam | upload | stream | simulated
    stream_url: str = ""
    media_file_path: str = ""
    camera_index: int = 0
    cloud_url: str = "http://127.0.0.1:8080/cloud"
    cloud_auth: str = ""


class DriverMonitorEngine:
    """
    Real-time Detect-Recognize-Track engine implementing:
      - PA 1: Resize 640x360 + Quantized/ONNX MobileFaceNet (SFace) + OpenCV CSRT Tracker
      - PA 3: Lightweight Liveness Detection (Anti-Spoofing)
      - PA 4: Multi-frame Voting (k=3) + Cooldown before Owner App Push Notification
      - Offline-first SQLite DB + Shift State Machine + Live Enrollment
    """

    def __init__(self, demo_dir: str, config: Optional[EngineConfig] = None):
        self.demo_dir = demo_dir
        self.config = config or EngineConfig()
        self.db = LocalDatabase(os.path.join(demo_dir, "data", "drivers.db"))
        self.cloud = FreeCloudSync(base_url=self.config.cloud_url, auth_token=self.config.cloud_auth)
        self.snapshots_dir = os.path.join(demo_dir, "data", "snapshots")
        self.uploads_dir = os.path.join(demo_dir, "data", "uploads")
        os.makedirs(self.snapshots_dir, exist_ok=True)
        os.makedirs(self.uploads_dir, exist_ok=True)
        self._static_image_bgr: Optional[np.ndarray] = None
        self._sim_phase: float = 0.0
        self._webcam_fail_count: int = 0
        self.active_source_label: str = "Đang khởi tạo..."

        self.overlay = VietnameseOverlay()
        self.liveness = LightweightLivenessDetector(threshold=self.config.liveness_threshold)

        # Load YuNet (0.22 MB) + Quantized MobileFaceNet/SFace INT8 (9.44 MB) via relative ASCII paths
        orig_cwd = os.getcwd()
        self.model_file = "face_recognition_sface_2021dec_int8.onnx"
        self.model_label = "MobileFaceNet / SFace INT8"
        self.model_size_mb = 9.44
        self.yunet_size_mb = 0.22
        try:
            os.chdir(self.demo_dir)
            yunet_rel = os.path.join("models", "face_detection_yunet_2023mar.onnx")
            sface_int8_rel = os.path.join("models", "face_recognition_sface_2021dec_int8.onnx")
            sface_fp32_rel = os.path.join("models", "face_recognition_sface_2021dec.onnx")
            if not os.path.exists(yunet_rel):
                raise FileNotFoundError(
                    f"Missing YuNet ONNX model in {os.path.join(self.demo_dir, 'models')}"
                )
            self.yunet_size_mb = round(os.path.getsize(yunet_rel) / (1024 * 1024), 2)
            self.detector = cv2.FaceDetectorYN.create(
                yunet_rel,
                "",
                (self.config.frame_w, self.config.frame_h),
                score_threshold=0.72,
                nms_threshold=0.3,
                top_k=5,
            )

            # PA 1: Prefer INT8 quantized model (9.44 MB), fallback to FP32 only if unavailable/unsupported
            loaded_rec = None
            if os.path.exists(sface_int8_rel):
                try:
                    loaded_rec = cv2.FaceRecognizerSF.create(sface_int8_rel, "")
                    self.model_file = os.path.basename(sface_int8_rel)
                    self.model_label = "MobileFaceNet / SFace INT8"
                    self.model_size_mb = round(os.path.getsize(sface_int8_rel) / (1024 * 1024), 2)
                except Exception:
                    loaded_rec = None
            if loaded_rec is None:
                if not os.path.exists(sface_fp32_rel):
                    raise FileNotFoundError(
                        f"Missing SFace ONNX model in {os.path.join(self.demo_dir, 'models')}"
                    )
                loaded_rec = cv2.FaceRecognizerSF.create(sface_fp32_rel, "")
                self.model_file = os.path.basename(sface_fp32_rel)
                self.model_label = "MobileFaceNet / SFace FP32 (Fallback)"
                self.model_size_mb = round(os.path.getsize(sface_fp32_rel) / (1024 * 1024), 2)
            self.recognizer = loaded_rec
        finally:
            os.chdir(orig_cwd)

        # Runtime state (decoupled 30 FPS capture/stream thread + async AI/CSRT worker)
        self._lock = threading.RLock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._ai_thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._latest_jpeg: Optional[bytes] = None
        self._jpeg_seq: int = 0
        self._frame_cond = threading.Condition()
        self._ai_cond = threading.Condition()
        self._pending_ai_frame: Optional[np.ndarray] = None
        self._latest_frame_bgr: Optional[np.ndarray] = None
        self._sim_caption_patch: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._csrt_scale: float = 0.5  # Track on 320x180 for 4x faster CSRT (~8-10ms)

        # Render state updated asynchronously by AI worker & drawn at full 30 FPS by capture thread
        self._hud_box_color: Tuple[int, int, int] = (148, 163, 184)
        self._hud_override_label: Optional[str] = None
        self._hud_override_sub: Optional[str] = None
        self._hud_banner_override: Optional[str] = None
        self._hud_banner_bg_override: Optional[Tuple[int, int, int]] = None
        self._hud_enroll_ring: Optional[Tuple[str, bool, float, bool]] = None

        # Tracking & Recognition State
        self.tracker: Optional[Any] = None
        self.tracker_name: str = "CSRT"
        self.is_tracking: bool = False
        self.frame_cnt: int = 0
        self.miss_cnt: int = 0
        self.missing_start_ts: float = 0.0
        self.missing_elapsed_sec: float = 0.0
        self.partial_face_reason: str = ""
        self.current_bbox: Optional[Tuple[int, int, int, int]] = None
        self.current_mode: str = "IDLE"  # CSRT_TRACKING / MOBILEFACENET_REID / PARTIAL_FACE / ENROLLING / NO_FACE

        # Identity & Shift State
        self.known_embeddings = self.db.get_all_embeddings()
        self.current_driver_id: Optional[int] = None
        self.current_driver_name: str = "Chưa xác định"
        self.last_similarity: float = 0.0
        self.last_liveness: float = 0.0
        self.last_liveness_ok: bool = True
        self.last_liveness_details: Dict[str, float] = {}

        self.shift_active: bool = False
        self.shift_start_ts: float = 0.0
        self.shift_duration_sec: int = 0
        self.driver_today_closed_sec: int = 0
        self.driver_week_closed_sec: int = 0
        self.overtime_state: str = "OK"  # OK | WARNING | VIOLATION
        self.tracked_location: Dict[str, str] = {
            "driver_name": "",
            "address": "",
            "ward": "",
            "district": "",
            "province": "",
            "coords": "",
            "tracked_at": "",
        }

        # PA 4: Multi-frame Voting & Cooldown
        self.vote_buffer: deque = deque(maxlen=self.config.voting_k)
        self.last_notify_ts: Dict[str, float] = {}
        self.alert_banner: Optional[str] = None
        self.alert_banner_until: float = 0.0
        self.alert_banner_color: Tuple[int, int, int] = (220, 38, 38)

        # Guided 5-Angle Enrollment State (FRONT -> LEFT -> RIGHT -> UP -> DOWN)
        self.enroll_active: bool = False
        self.enroll_name: str = ""
        self.enroll_target_k: int = len(ENROLL_STEPS)
        self.enroll_embeddings: List[np.ndarray] = []
        self.enroll_avatar_frame: Optional[np.ndarray] = None
        self.enroll_last_capture_ts: float = 0.0
        self.enroll_status_msg: str = ""
        self.enroll_step_idx: int = 0
        self.enroll_completed_steps: List[str] = []
        self.enroll_hold_start_ts: float = 0.0
        self.enroll_hold_sec: float = 0.75
        self.enroll_transition_pause_sec: float = 1.35
        self.enroll_cooldown_until: float = 0.0
        self.enroll_hold_progress: float = 0.0
        self.enroll_pose_matched: bool = False
        self.enroll_detected_pose: str = "NONE"
        self.enroll_yaw: float = 0.0
        self.enroll_pitch: float = 0.5
        self.enroll_force_capture: bool = False
        self.enroll_last_completed_name: str = ""
        self.enroll_completed_seq: int = 0

        # Performance telemetry
        self.fps: float = 0.0
        self.ai_calls_count: int = 0
        self.csrt_frames_count: int = 0
        self.camera_error: Optional[str] = None

        # Restore active shift if any
        active = self.db.get_active_shift()
        if active:
            self.db.close_active_shift(0, close_reason="SYSTEM_RESTART")

        # Persist initial settings into SQLite & local .sql dump
        self._persist_settings()

    def _persist_settings(self) -> None:
        self.db.save_settings(
            {
                "model_file": self.model_file,
                "model_label": self.model_label,
                "model_size_mb": self.model_size_mb,
                "cosine_threshold": self.config.cosine_threshold,
                "reverify_n": self.config.reverify_n,
                "voting_k": self.config.voting_k,
                "cooldown_sec": self.config.cooldown_sec,
                "overtime_cooldown_sec": self.config.overtime_cooldown_sec,
                "max_shift_sec": self.config.max_shift_sec,
                "pre_warn_before_sec": self.config.pre_warn_before_sec,
                "max_daily_sec": self.config.max_daily_sec,
                "max_weekly_sec": self.config.max_weekly_sec,
                "missing_frames_max": self.config.missing_frames_max,
                "missing_timeout_sec": self.config.missing_timeout_sec,
                "liveness_enabled": self.config.liveness_enabled,
                "liveness_threshold": self.config.liveness_threshold,
                "acc_on": self.config.acc_on,
                "gps_coords": self.config.gps_coords,
                "gps_address": self.config.gps_address,
            }
        )

    @staticmethod
    def reverse_geocode_vi(lat: float, lng: float) -> Dict[str, str]:
        """Resolve (lat, lng) into Vietnamese administrative address (Phường/Xã, Quận/Huyện, Tỉnh/TP)."""
        url = (
            "https://nominatim.openstreetmap.org/reverse?"
            + urllib.parse.urlencode(
                {
                    "format": "jsonv2",
                    "lat": f"{lat:.6f}",
                    "lon": f"{lng:.6f}",
                    "zoom": "16",
                    "addressdetails": "1",
                    "accept-language": "vi",
                }
            )
        )
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "FleetFaceAI-Demo/1.0 (local-academic-project)"},
        )
        with urllib.request.urlopen(req, timeout=4.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        addr = data.get("address") or {}
        ward = (
            addr.get("suburb")
            or addr.get("quarter")
            or addr.get("village")
            or addr.get("neighbourhood")
            or ""
        )
        district = (
            addr.get("city_district")
            or addr.get("county")
            or addr.get("district")
            or addr.get("town")
            or ""
        )
        province = addr.get("city") or addr.get("state") or addr.get("province") or ""
        parts = [p.strip() for p in (ward, district, province) if p and p.strip()]
        full_address = ", ".join(parts) if parts else str(data.get("display_name") or f"{lat:.5f}, {lng:.5f}")
        return {
            "ward": ward,
            "district": district,
            "province": province,
            "address": full_address,
        }

    @staticmethod
    def resolve_ip_location_vi() -> Optional[Dict[str, Any]]:
        """Fallback geolocation via network IP (works even when Windows Location Service is disabled/missing)."""
        endpoints = [
            "http://ip-api.com/json/?fields=status,lat,lon,city,regionName,district",
            "https://ipwho.is/",
        ]
        for url in endpoints:
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "FleetFaceAI-Demo/1.0 (local-academic-project)"},
                )
                with urllib.request.urlopen(req, timeout=4.5) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                lat = data.get("lat") if "lat" in data else data.get("latitude")
                lon = data.get("lon") if "lon" in data else data.get("longitude")
                if lat is not None and lon is not None:
                    lat_f, lon_f = float(lat), float(lon)
                    try:
                        geo = DriverMonitorEngine.reverse_geocode_vi(lat_f, lon_f)
                        return {
                            "lat": lat_f,
                            "lng": lon_f,
                            "ward": geo.get("ward", ""),
                            "district": geo.get("district", ""),
                            "province": geo.get("province", ""),
                            "address": geo.get("address", ""),
                        }
                    except Exception:
                        city = str(data.get("city") or data.get("regionName") or data.get("region") or "").strip()
                        dist = str(data.get("district") or "").strip()
                        parts = [p for p in (dist, city) if p]
                        return {
                            "lat": lat_f,
                            "lng": lon_f,
                            "ward": "",
                            "district": dist,
                            "province": city,
                            "address": ", ".join(parts) if parts else f"{lat_f:.5f}, {lon_f:.5f}",
                        }
            except Exception:
                continue
        return None

    def set_gps_location(
        self,
        lat: Optional[float] = None,
        lng: Optional[float] = None,
        ward: str = "",
        district: str = "",
        province: str = "",
        address: str = "",
        resolve_online: bool = True,
        auto_ip: bool = False,
    ) -> Dict[str, Any]:
        resolved = {"ward": ward.strip(), "district": district.strip(), "province": province.strip(), "address": address.strip()}
        if auto_ip and lat is None and lng is None and not resolved["address"]:
            ip_loc = self.resolve_ip_location_vi()
            if ip_loc is not None:
                lat = ip_loc["lat"]
                lng = ip_loc["lng"]
                resolved = {
                    "ward": ip_loc.get("ward", ""),
                    "district": ip_loc.get("district", ""),
                    "province": ip_loc.get("province", ""),
                    "address": ip_loc.get("address", ""),
                }
        coords_str = self.config.gps_coords
        if lat is not None and lng is not None:
            coords_str = f"{float(lat):.5f}, {float(lng):.5f}"
            if resolve_online and not resolved["address"]:
                try:
                    resolved = self.reverse_geocode_vi(float(lat), float(lng))
                except Exception:
                    pass

        parts = [p for p in (resolved["ward"], resolved["district"], resolved["province"]) if p]
        final_addr = resolved["address"] or (", ".join(parts) if parts else self.config.gps_address)
        with self._lock:
            self.config.gps_coords = coords_str
            self.config.gps_ward = resolved["ward"]
            self.config.gps_district = resolved["district"]
            self.config.gps_province = resolved["province"]
            self.config.gps_address = final_addr
            self.config.gps_label = final_addr
            if self.shift_active and self.tracked_location.get("driver_name"):
                self.tracked_location.update(
                    {
                        "address": final_addr,
                        "ward": self.config.gps_ward,
                        "district": self.config.gps_district,
                        "province": self.config.gps_province,
                        "coords": coords_str,
                    }
                )
            self._persist_settings()
        return self.get_status()

    # -------------------- LIFECYCLE & CAMERA --------------------
    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            self._ai_thread = threading.Thread(target=self._ai_worker_loop, daemon=True)
            self._ai_thread.start()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._running = False
        with self._ai_cond:
            self._ai_cond.notify_all()
        with self._frame_cond:
            self._frame_cond.notify_all()
        if self._thread:
            self._thread.join(timeout=2.5)
        if self._ai_thread:
            self._ai_thread.join(timeout=2.5)
        self._release_camera()

    def _open_camera(self, index: int) -> Optional[cv2.VideoCapture]:
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
        if cap.isOpened():
            # Request MJPG + 640x480 + single-frame buffer for native 30 FPS without 720p decode lag
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap.release()
        return None

    def _release_camera(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def switch_camera(self, new_index: int) -> bool:
        with self._lock:
            self.config.video_source_mode = "webcam"
            self.config.camera_index = int(new_index)
            self._release_camera()
            self._static_image_bgr = None
            self._webcam_fail_count = 0
            self.is_tracking = False
            self.tracker = None
            self.camera_error = None
            self.active_source_label = f"Webcam #{self.config.camera_index}"
            return True

    def set_video_source(
        self,
        mode: str,
        camera_index: Optional[int] = None,
        stream_url: Optional[str] = None,
        media_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        clean_mode = (mode or "simulated").strip().lower()
        if clean_mode not in ("webcam", "upload", "stream", "simulated", "auto"):
            clean_mode = "simulated"
        with self._lock:
            self._release_camera()
            self._static_image_bgr = None
            self._webcam_fail_count = 0
            self.is_tracking = False
            self.tracker = None
            self.current_bbox = None
            self.vote_buffer.clear()
            self.camera_error = None

            self.config.video_source_mode = clean_mode
            if camera_index is not None:
                self.config.camera_index = int(camera_index)
            if stream_url is not None:
                self.config.stream_url = str(stream_url).strip()
            if media_path is not None:
                self.config.media_file_path = str(media_path).strip()

            if clean_mode == "upload" and self.config.media_file_path:
                ext = os.path.splitext(self.config.media_file_path)[1].lower()
                if ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
                    # Unicode-safe image load on Windows
                    raw_bytes = np.fromfile(self.config.media_file_path, dtype=np.uint8)
                    img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
                    if img is None:
                        self.camera_error = "Không đọc được file ảnh đã tải lên."
                    else:
                        self._static_image_bgr = img
                        self.active_source_label = f"Ảnh mẫu: {os.path.basename(self.config.media_file_path)}"
                else:
                    self.active_source_label = f"Video mẫu: {os.path.basename(self.config.media_file_path)}"
            elif clean_mode == "stream":
                self.active_source_label = f"IP / Phone Cam: {self.config.stream_url or 'Chưa nhập URL'}"
            elif clean_mode == "simulated":
                self.active_source_label = "Luồng Mô phỏng Cabin (Không cần Webcam)"
            else:
                self.active_source_label = f"Webcam #{self.config.camera_index}"
            self._persist_settings()
        return self.get_status()

    def _build_simulated_frame(self) -> np.ndarray:
        """Render a smooth 640x360 synthetic cabin feed when physical webcam is unavailable."""
        w, h = self.config.frame_w, self.config.frame_h
        self._sim_phase += 0.06
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        # Subtle dark cabin gradient background
        y_grad = np.linspace(14, 34, h, dtype=np.uint8)[:, None]
        frame[:, :, 0] = y_grad + 10
        frame[:, :, 1] = y_grad
        frame[:, :, 2] = (y_grad * 0.7).astype(np.uint8)

        # Animated subtle radar / scan grid
        grid_x = int((self._sim_phase * 18) % 40)
        for gx in range(grid_x, w, 40):
            cv2.line(frame, (gx, 0), (gx, h), (35, 45, 62), 1)
        for gy in range(0, h, 40):
            cv2.line(frame, (0, gy), (w, gy), (35, 45, 62), 1)

        # Animated simulated cabin driver silhouette moving smoothly
        cx = int(w * 0.5 + np.sin(self._sim_phase) * 28)
        cy = int(h * 0.48 + np.cos(self._sim_phase * 0.7) * 10)
        cv2.ellipse(frame, (cx, cy + 95), (95, 68), 0, 180, 360, (48, 62, 85), -1)
        cv2.ellipse(frame, (cx, cy), (48, 62), 0, 0, 360, (70, 88, 118), -1)
        cv2.ellipse(frame, (cx, cy), (48, 62), 0, 0, 360, (56, 189, 248), 2)
        # Scan bar
        scan_y = int((cy - 65) + ((self._sim_phase * 22) % 130))
        cv2.line(frame, (cx - 56, scan_y), (cx + 56, scan_y), (34, 197, 94), 2)

        if self._sim_caption_patch is None:
            pw, ph = w - 250, 56
            img = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
            draw = ImageDraw.Draw(img, "RGBA")
            draw.rounded_rectangle([(0, 0), (pw - 1, ph - 1)], radius=8, fill=(15, 23, 42, 215))
            draw.text(
                (14, 8),
                "CHẾ ĐỘ MÔ PHỎNG CABIN — Chưa phát hiện Webcam vật lý",
                font=self.overlay.font_sm,
                fill=(250, 204, 21, 255),
            )
            draw.text(
                (14, 28),
                "Tải Video/Ảnh khuôn mặt hoặc nhập URL Camera Điện thoại để test AI!",
                font=self.overlay.font_sm,
                fill=(203, 213, 225, 255),
            )
            arr = np.asarray(img, dtype=np.uint8)
            self._sim_caption_patch = (
                arr[:, :, [2, 1, 0]].astype(np.float32),
                arr[:, :, 3:4].astype(np.float32) / 255.0,
            )
        p_bgr, p_alpha = self._sim_caption_patch
        self.overlay._blend_patch(frame, 125, h - 98, p_bgr, p_alpha)
        return frame

    @staticmethod
    def probe_cameras(max_index: int = 4) -> List[Dict[str, Any]]:
        cams = []
        for idx in range(max_index):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                t0 = time.time()
                ok_cnt = 0
                shape = None
                for _ in range(3):
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        ok_cnt += 1
                        shape = frame.shape
                elapsed = time.time() - t0
                cap.release()
                if ok_cnt > 0 and shape is not None:
                    # Virtual/idle cameras often block ~1s per frame; physical webcams grab 3 frames quickly
                    is_fast = elapsed < 0.8
                    tag = "Webcam thật" if is_fast else "Camera ảo / chậm"
                    cams.append(
                        {
                            "index": idx,
                            "fast": is_fast,
                            "elapsed": round(elapsed, 3),
                            "label": f"Camera #{idx} — {tag} ({shape[1]}×{shape[0]})",
                        }
                    )
        # Put fast physical webcams first so default selection always picks the real laptop cam
        cams.sort(key=lambda c: (not c["fast"], c["elapsed"]))
        return cams

    # -------------------- PUBLIC CONTROLS --------------------
    def update_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if "cosine_threshold" in updates:
                self.config.cosine_threshold = float(updates["cosine_threshold"])
            if "reverify_n" in updates:
                self.config.reverify_n = max(10, min(180, int(updates["reverify_n"])))
            if "voting_k" in updates:
                self.config.voting_k = max(1, min(7, int(updates["voting_k"])))
                self.vote_buffer = deque(maxlen=self.config.voting_k)
            if "cooldown_sec" in updates:
                self.config.cooldown_sec = max(5.0, min(300.0, float(updates["cooldown_sec"])))
            if "overtime_cooldown_sec" in updates:
                self.config.overtime_cooldown_sec = max(
                    15.0, min(900.0, float(updates["overtime_cooldown_sec"]))
                )
            if "max_shift_sec" in updates:
                self.config.max_shift_sec = max(15, min(28800, int(updates["max_shift_sec"])))
            if "pre_warn_before_sec" in updates:
                self.config.pre_warn_before_sec = max(5, min(3600, int(updates["pre_warn_before_sec"])))
            if "max_daily_sec" in updates:
                self.config.max_daily_sec = max(60, min(86400, int(updates["max_daily_sec"])))
            if "max_weekly_sec" in updates:
                self.config.max_weekly_sec = max(300, min(360000, int(updates["max_weekly_sec"])))
            if "missing_frames_max" in updates:
                self.config.missing_frames_max = max(30, min(450, int(updates["missing_frames_max"])))
            if "missing_timeout_sec" in updates:
                self.config.missing_timeout_sec = max(5.0, min(300.0, float(updates["missing_timeout_sec"])))
            if "liveness_enabled" in updates:
                self.config.liveness_enabled = bool(updates["liveness_enabled"])
            if "liveness_threshold" in updates:
                self.config.liveness_threshold = float(updates["liveness_threshold"])
                self.liveness.threshold = self.config.liveness_threshold
            if "gps_coords" in updates:
                self.config.gps_coords = str(updates["gps_coords"]).strip() or self.config.gps_coords
            if "gps_label" in updates:
                self.config.gps_label = str(updates["gps_label"]).strip() or self.config.gps_label
            if "cloud_url" in updates:
                self.config.cloud_url = str(updates["cloud_url"]).strip()
                self.cloud.configure(self.config.cloud_url, str(updates.get("cloud_auth", self.config.cloud_auth)))
            self._persist_settings()
        return self.get_status()

    def set_acc(self, acc_on: bool) -> Dict[str, Any]:
        """Simulate vehicle ACC ignition signal. Turning ACC OFF automatically checks out active shift."""
        with self._lock:
            new_state = bool(acc_on)
            self.config.acc_on = new_state
            if not new_state:
                if self.shift_active:
                    self.checkout_shift(reason="ACC_OFF")
                self.is_tracking = False
                self.tracker = None
                self.current_bbox = None
                self.missing_start_ts = 0.0
                self.missing_elapsed_sec = 0.0
                self.partial_face_reason = ""
                self.vote_buffer.clear()
                self.enroll_active = False
                self.current_mode = "ACC_OFF"
                self._set_banner("TÍN HIỆU ACC OFF — XE ĐÃ TẮT MÁY, TỰ ĐỘNG ĐÓNG CA", (37, 99, 235), 4.0)
            else:
                self.current_mode = "IDLE"
                self._set_banner("TÍN HIỆU ACC ON — ĐÃ KÍCH HOẠT GIÁM SÁT AI THỜI GIAN THỰC", (22, 163, 74), 3.0)
            self._persist_settings()
        return self.get_status()

    def start_enrollment(self, full_name: str, samples: int = 5) -> Dict[str, Any]:
        clean = full_name.strip()
        if not clean:
            return {"ok": False, "error": "Vui lòng nhập họ tên tài xế."}
        now = time.time()
        with self._lock:
            self.enroll_active = True
            self.enroll_name = clean
            self.enroll_target_k = len(ENROLL_STEPS)
            self.enroll_embeddings = []
            self.enroll_avatar_frame = None
            self.enroll_last_capture_ts = 0.0
            self.enroll_step_idx = 0
            self.enroll_completed_steps = []
            self.enroll_hold_start_ts = 0.0
            self.enroll_hold_progress = 0.0
            self.enroll_pose_matched = False
            self.enroll_detected_pose = "NONE"
            self.enroll_force_capture = False
            self.enroll_cooldown_until = now + 1.1
            self.enroll_status_msg = ENROLL_STEPS[0]["instruction"]
            self.is_tracking = False
            self.tracker = None
            self.missing_start_ts = 0.0
            self.missing_elapsed_sec = 0.0
            self.partial_face_reason = ""
            self.vote_buffer.clear()
        return {"ok": True, "message": self.enroll_status_msg, "steps": ENROLL_STEPS}

    def trigger_enroll_capture(self) -> Dict[str, Any]:
        """Allow manual capture of the current guided step (useful when testing with static images/videos)."""
        with self._lock:
            if not self.enroll_active:
                return {"ok": False, "error": "Chưa ở chế độ đăng ký tài xế."}
            self.enroll_force_capture = True
            self.enroll_cooldown_until = 0.0
            return {"ok": True, "step": ENROLL_STEPS[min(self.enroll_step_idx, len(ENROLL_STEPS) - 1)]["key"]}

    def cancel_enrollment(self) -> None:
        with self._lock:
            self.enroll_active = False
            self.enroll_embeddings = []
            self.enroll_completed_steps = []
            self.enroll_step_idx = 0
            self.enroll_hold_start_ts = 0.0
            self.enroll_hold_progress = 0.0
            self.enroll_pose_matched = False
            self.enroll_force_capture = False
            self.enroll_status_msg = ""

    def reload_drivers(self) -> None:
        with self._lock:
            self.known_embeddings = self.db.get_all_embeddings()
            self.is_tracking = False
            self.tracker = None
            self.vote_buffer.clear()

    def checkout_shift(self, reason: str = "MANUAL_CHECKOUT") -> Optional[Dict[str, Any]]:
        with self._lock:
            if not self.shift_active:
                return None
            dur = int(time.time() - self.shift_start_ts)
            closed = self.db.close_active_shift(dur, close_reason=reason)
            driver_name = self.current_driver_name
            self.shift_active = False
            self.shift_start_ts = 0.0
            self.shift_duration_sec = 0
            self.driver_today_closed_sec = 0
            self.driver_week_closed_sec = 0
            self.overtime_state = "OK"
            self.current_driver_id = None
            self.current_driver_name = "Chưa xác định"
            self.tracked_location = {
                "driver_name": "",
                "address": "",
                "ward": "",
                "district": "",
                "province": "",
                "coords": "",
                "tracked_at": "",
            }
            self.is_tracking = False
            self.tracker = None
            self.missing_start_ts = 0.0
            self.missing_elapsed_sec = 0.0
            self.partial_face_reason = ""
            self.vote_buffer.clear()

            snap = self._save_snapshot("checkout", self._latest_frame_bgr)
            reason_vi = "tín hiệu khóa điện ACC OFF" if reason == "ACC_OFF" else "thao tác đóng ca"
            self._emit_notification(
                event_type="CHECK_OUT",
                severity="info",
                title=f"Kết thúc ca lái: {driver_name}",
                message=f"Tài xế {driver_name} đóng ca ({reason_vi}) tại {self.config.gps_address} (GPS {self.config.gps_coords}). Tổng thời gian: {self._fmt_duration(dur)}.",
                driver_name=driver_name,
                similarity=self.last_similarity,
                liveness_score=self.last_liveness,
                snapshot_file=snap,
            )
            self._set_banner(f"ĐÃ ĐÓNG CA LÁI: {driver_name} ({self._fmt_duration(dur)})", (37, 99, 235), 4.0)
            return closed

    # -------------------- HELPERS --------------------
    @staticmethod
    def _fmt_duration(sec: int) -> str:
        h = sec // 3600
        m = (sec % 3600) // 60
        s = sec % 60
        return f"{h:02d}:{m:02d}:{s:02d}"

    def _set_banner(self, text: str, color_bgr: Tuple[int, int, int], sec: float = 3.5) -> None:
        self.alert_banner = text
        self.alert_banner_color = color_bgr
        self.alert_banner_until = time.time() + sec

    def _can_notify(self, event_key: str, cooldown_override: Optional[float] = None) -> bool:
        now = time.time()
        last = self.last_notify_ts.get(event_key, 0.0)
        cd = float(cooldown_override) if cooldown_override is not None else self.config.cooldown_sec
        if now - last >= cd:
            self.last_notify_ts[event_key] = now
            return True
        return False

    def _sync_or_queue(self, cloud_path: str, payload: Dict[str, Any]) -> None:
        """Offline-first sync: push to Cloud asynchronously, or queue into SQLite sync_queue if offline."""
        if not self.cloud.is_enabled():
            self.db.enqueue_sync(cloud_path, payload)
            return

        def _worker() -> None:
            ok = self.cloud._put_sync(cloud_path, payload)
            if not ok:
                self.db.enqueue_sync(cloud_path, payload)

        threading.Thread(target=_worker, daemon=True).start()

    def _emit_notification(
        self,
        event_type: str,
        severity: str,
        title: str,
        message: str,
        driver_name: str = "",
        similarity: float = 0.0,
        liveness_score: float = 0.0,
        snapshot_file: Optional[str] = None,
    ) -> None:
        self.db.add_notification(
            event_type=event_type,
            severity=severity,
            title=title,
            message=message,
            driver_name=driver_name,
            similarity=similarity,
            liveness_score=liveness_score,
            snapshot_file=snapshot_file,
            synced=1 if self.cloud.online else 0,
        )
        ts = int(time.time() * 1000)
        nid = f"NT-{ts}"
        snap_path = os.path.join(self.snapshots_dir, snapshot_file) if snapshot_file else None
        self._sync_or_queue(
            f"notifications/{nid}",
            {
                "id": nid,
                "device_id": self.cloud.device_id,
                "vehicle_plate": self.cloud.vehicle_plate,
                "event_type": event_type,
                "severity": severity,
                "title": title,
                "message": message,
                "driver_name": driver_name,
                "similarity": float(similarity),
                "liveness_score": float(liveness_score),
                "gps_coords": self.config.gps_coords,
                "snapshot_b64": FreeCloudSync.file_to_b64_data_url(snap_path),
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "timestamp_ms": ts,
            },
        )

    def _save_snapshot(self, prefix: str, frame: Optional[np.ndarray]) -> Optional[str]:
        if frame is None:
            return None
        fname = f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}.jpg"
        fpath = os.path.join(self.snapshots_dir, fname)
        if save_jpg_unicode(fpath, frame):
            return fname
        return None

    def _match_embedding(self, emb: np.ndarray) -> Tuple[Optional[int], str, float]:
        if not self.known_embeddings:
            return None, "UNKNOWN", 0.0
        best_id = None
        best_name = "UNKNOWN"
        best_sim = -1.0
        for did, _code, name, ref_emb in self.known_embeddings:
            sim = float(np.dot(emb, ref_emb))
            if sim > best_sim:
                best_sim = sim
                best_id = did
                best_name = name
        if best_sim >= self.config.cosine_threshold:
            return best_id, best_name, best_sim
        return None, "UNKNOWN", best_sim

    def _push_vote(self, label: str) -> Tuple[bool, int]:
        self.vote_buffer.append(label)
        count = sum(1 for v in self.vote_buffer if v == label)
        confirmed = len(self.vote_buffer) == self.config.voting_k and count == self.config.voting_k
        return confirmed, count

    def _init_tracker(self, frame_small: np.ndarray, bbox: Tuple[int, int, int, int]) -> None:
        x, y, w, h = [int(v) for v in bbox]
        h_img, w_img = frame_small.shape[:2]
        x = max(0, min(w_img - 10, x))
        y = max(0, min(h_img - 10, y))
        w = max(20, min(w_img - x, w))
        h = max(20, min(h_img - y, h))
        # Run OpenCV CSRT at half-scale (320x180) for ~4x faster CPU updates (~8-10 ms)
        sc = self._csrt_scale
        tw, th = max(160, int(w_img * sc)), max(90, int(h_img * sc))
        track_frame = cv2.resize(frame_small, (tw, th), interpolation=cv2.INTER_AREA)
        sx, sy = int(x * sc), int(y * sc)
        sw, sh = max(12, int(w * sc)), max(12, int(h * sc))
        tracker, tname = create_csrt_tracker()
        tracker.init(track_frame, (sx, sy, sw, sh))
        self.tracker = tracker
        self.tracker_name = tname
        self.is_tracking = True
        self.frame_cnt = 0
        self.miss_cnt = 0
        self.current_bbox = (x, y, w, h)

    # -------------------- DECOUPLED 30 FPS CAPTURE + ASYNC AI WORKER --------------------
    def _ai_worker_loop(self) -> None:
        """Runs CSRT / YuNet / Liveness / MobileFaceNet INT8 asynchronously so capture stays at 30 FPS."""
        while self._running:
            frame: Optional[np.ndarray] = None
            with self._ai_cond:
                while self._running and self._pending_ai_frame is None:
                    self._ai_cond.wait(timeout=0.15)
                if not self._running:
                    break
                frame = self._pending_ai_frame
                self._pending_ai_frame = None

            if frame is None:
                continue
            try:
                self._process_frame(frame)
            except Exception as exc:
                self.camera_error = f"Lỗi xử lý AI: {exc}"

    def _render_live_stream_frame(self, frame: np.ndarray) -> np.ndarray:
        """Ultra-fast (<1 ms) HUD renderer executed on every 30 FPS capture frame."""
        if not self.config.acc_on:
            dimmed = (frame.astype(np.float32) * 0.42).astype(np.uint8)
            banner = (
                self.alert_banner
                if time.time() < self.alert_banner_until
                else "ACC OFF — Xe đang tắt máy (Bật khóa điện ACC để chạy AI)"
            )
            return self.overlay.draw_badges(
                dimmed,
                top_left_lines=[
                    (f"FPS: {self.fps:.1f}  |  640×360  |  ACC: OFF", (248, 113, 113)),
                    ("TRẠNG THÁI: Tắt máy — Đã tự động đóng ca (Check-out)", (250, 204, 21)),
                    (f"GPS: {self.config.gps_label}", (148, 163, 184)),
                ],
                bbox=None,
                box_label="",
                box_sublabel="",
                box_color_bgr=(148, 163, 184),
                banner_text=banner,
                banner_bg_bgr=(37, 99, 235),
            )

        if self.enroll_active and self._hud_enroll_ring is not None:
            step_key, pose_ok, hold_prog, waiting_next = self._hud_enroll_ring
            guided = self._draw_pose_guide_overlay(frame, step_key, pose_ok, hold_prog, waiting_next)
            step_idx = min(self.enroll_step_idx, len(ENROLL_STEPS) - 1)
            step = ENROLL_STEPS[step_idx]
            return self.overlay.draw_badges(
                guided,
                top_left_lines=[
                    (f"ĐĂNG KÝ 5 GÓC: {self.enroll_name}", (245, 158, 66)),
                    (f"Bước {step_idx + 1}/{len(ENROLL_STEPS)}: {step['arrow']} {step['title']}", (56, 210, 226)),
                    (f"Đã chụp: {len(self.enroll_completed_steps)}/{len(ENROLL_STEPS)} góc (Trái · Phải · Trên · Dưới · Chính diện)", (226, 232, 240)),
                ],
                bbox=self.current_bbox,
                box_label=self._hud_override_label or f"GÓC {step_idx + 1}/5: {step['title'].upper()}",
                box_sublabel=self._hud_override_sub or step["title"],
                box_color_bgr=self._hud_box_color,
                banner_text=self.enroll_status_msg,
                banner_bg_bgr=(22, 163, 74) if (pose_ok or waiting_next) else (180, 83, 9),
            )

        return self._render_hud(
            frame,
            box_color_bgr=self._hud_box_color,
            override_label=self._hud_override_label,
            override_sub=self._hud_override_sub,
        )

    def _loop(self) -> None:
        fps_t0 = time.perf_counter()
        fps_frames = 0
        target_frame_dt = 1.0 / 30.0

        while self._running:
            t_frame_start = time.perf_counter()
            mode = self.config.video_source_mode
            raw_frame: Optional[np.ndarray] = None
            mirror = False
            needs_pace = False

            if mode == "simulated":
                raw_frame = self._build_simulated_frame()
                self.active_source_label = "Luồng Mô phỏng Cabin (Fallback)"
                needs_pace = True

            elif mode == "upload":
                if self._static_image_bgr is not None:
                    img = self._static_image_bgr
                    self._sim_phase += 0.08
                    h_i, w_i = img.shape[:2]
                    dx = int(np.sin(self._sim_phase) * min(8, w_i * 0.015))
                    dy = int(np.cos(self._sim_phase * 0.7) * min(5, h_i * 0.01))
                    M = np.float32([[1, 0, dx], [0, 1, dy]])
                    raw_frame = cv2.warpAffine(img, M, (w_i, h_i), borderMode=cv2.BORDER_REFLECT)
                    needs_pace = True
                elif self.config.media_file_path and os.path.exists(self.config.media_file_path):
                    if self._cap is None or not self._cap.isOpened():
                        self._cap = cv2.VideoCapture(self.config.media_file_path)
                    ret, f = self._cap.read() if self._cap is not None else (False, None)
                    if not ret or f is None:
                        if self._cap is not None:
                            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ret, f = self._cap.read()
                    if ret and f is not None:
                        raw_frame = f
                        self.camera_error = None
                        needs_pace = True
                    else:
                        self.camera_error = "Không đọc được khung hình từ file video tải lên."
                        raw_frame = self._build_simulated_frame()
                        needs_pace = True
                else:
                    self.camera_error = "Chưa chọn file Video/Ảnh — đang hiển thị luồng mô phỏng."
                    raw_frame = self._build_simulated_frame()
                    needs_pace = True

            elif mode == "stream":
                url = self.config.stream_url.strip()
                if not url:
                    self.camera_error = "Vui lòng nhập URL Camera Điện thoại (DroidCam / IP Webcam / RTSP)."
                    raw_frame = self._build_simulated_frame()
                    needs_pace = True
                else:
                    if self._cap is None or not self._cap.isOpened():
                        self._cap = cv2.VideoCapture(url)
                        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    ret, f = self._cap.read() if self._cap is not None else (False, None)
                    if ret and f is not None:
                        raw_frame = f
                        self.camera_error = None
                        self.active_source_label = f"IP / Phone Cam ({url})"
                    else:
                        self._release_camera()
                        self.camera_error = f"Không kết nối được luồng {url}. Kiểm tra Wi-Fi / app IP Webcam."
                        raw_frame = self._build_simulated_frame()
                        needs_pace = True

            else:
                # "webcam" or "auto"
                if self._cap is None or not self._cap.isOpened():
                    self._cap = self._open_camera(self.config.camera_index)
                    if self._cap is None:
                        self._webcam_fail_count += 1
                        self.camera_error = (
                            f"Không mở được Webcam #{self.config.camera_index} "
                            "(MSI GF65: thử Fn+F6, hoặc chuyển sang Upload Video / Camera Điện thoại)."
                        )
                        if mode == "auto" and self._webcam_fail_count >= 2:
                            self.config.video_source_mode = "simulated"
                            self.active_source_label = "Luồng Mô phỏng Cabin (Tự động chuyển vì không có Webcam)"
                        raw_frame = self._build_simulated_frame()
                        needs_pace = True
                    else:
                        self.camera_error = None
                        self._webcam_fail_count = 0
                        self.active_source_label = f"Webcam #{self.config.camera_index}"

                if raw_frame is None and self._cap is not None:
                    ret, f = self._cap.read()
                    if not ret or f is None:
                        self._webcam_fail_count += 1
                        if self._webcam_fail_count >= 15:
                            self._release_camera()
                            if mode == "auto":
                                self.config.video_source_mode = "simulated"
                        raw_frame = self._build_simulated_frame()
                        needs_pace = True
                    else:
                        self._webcam_fail_count = 0
                        raw_frame = f
                        mirror = True

            if raw_frame is None:
                time.sleep(0.01)
                continue

            if mirror:
                raw_frame = cv2.flip(raw_frame, 1)
            if raw_frame.shape[1] != self.config.frame_w or raw_frame.shape[0] != self.config.frame_h:
                frame = cv2.resize(
                    raw_frame, (self.config.frame_w, self.config.frame_h), interpolation=cv2.INTER_LINEAR
                )
            else:
                frame = raw_frame

            # Hand latest frame to async AI/CSRT worker (never blocks capture!)
            self._latest_frame_bgr = frame
            with self._ai_cond:
                self._pending_ai_frame = frame
                self._ai_cond.notify()

            # Render fast cached overlay + encode MJPEG at native ~30 FPS
            annotated = self._render_live_stream_frame(frame)
            ok, jpg = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 76])
            if ok:
                jpg_bytes = jpg.tobytes()
                with self._frame_cond:
                    self._latest_jpeg = jpg_bytes
                    self._jpeg_seq += 1
                    self._frame_cond.notify_all()

            fps_frames += 1
            now_perf = time.perf_counter()
            if now_perf - fps_t0 >= 0.5:
                self.fps = round(fps_frames / (now_perf - fps_t0), 1)
                fps_frames = 0
                fps_t0 = now_perf
                now_wall = time.time()
                if self.cloud.is_enabled() and int(now_wall) % 4 == 0:
                    self.cloud.put_async(
                        f"devices/{self.cloud.device_id}",
                        {
                            "device_id": self.cloud.device_id,
                            "vehicle_plate": self.cloud.vehicle_plate,
                            "status": "ONLINE",
                            "current_driver": self.current_driver_name,
                            "mode": self.current_mode,
                            "fps": self.fps,
                            "similarity": self.last_similarity,
                            "liveness_score": self.last_liveness,
                            "shift_active": self.shift_active,
                            "shift_duration_sec": self.shift_duration_sec,
                            "last_seen": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        },
                    )

            if needs_pace:
                rem = target_frame_dt - (time.perf_counter() - t_frame_start)
                if rem > 0.001:
                    time.sleep(rem)

        self._release_camera()

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        now = time.time()

        # ---------- MODE 0: ACC OFF STANDBY ----------
        if not self.config.acc_on:
            self.current_mode = "ACC_OFF"
            self.current_bbox = None
            dimmed = (frame.astype(np.float32) * 0.42).astype(np.uint8)
            banner = self.alert_banner if time.time() < self.alert_banner_until else "ACC OFF — Xe đang tắt máy (Bật khóa điện ACC để chạy AI)"
            return self.overlay.draw_badges(
                dimmed,
                top_left_lines=[
                    (f"FPS: {self.fps:.1f}  |  640×360  |  ACC: OFF", (248, 113, 113)),
                    ("TRẠNG THÁI: Tắt máy — Đã tự động đóng ca (Check-out)", (250, 204, 21)),
                    (f"GPS: {self.config.gps_label}", (148, 163, 184)),
                ],
                bbox=None,
                box_label="",
                box_sublabel="",
                box_color_bgr=(148, 163, 184),
                banner_text=banner,
                banner_bg_bgr=(37, 99, 235),
            )

        # Update active shift timer & check Vietnam Law overtime compliance on EVERY active tick
        if self.shift_active:
            self.shift_duration_sec = int(now - self.shift_start_ts)
            self._check_overtime_compliance(frame)

        # ---------- MODE A: LIVE ENROLLMENT (K=5 MULTI-ANGLE) ----------
        if self.enroll_active:
            return self._handle_enrollment_frame(frame, now)

        # ---------- MODE B: FAST PATH (HALF-SCALE 320x180 CSRT TRACKING) ----------
        if self.is_tracking and self.tracker is not None and self.frame_cnt < self.config.reverify_n:
            self.current_mode = "CSRT_TRACKING"
            sc = self._csrt_scale
            tw, th = max(160, int(self.config.frame_w * sc)), max(90, int(self.config.frame_h * sc))
            track_frame = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
            ok, box = self.tracker.update(track_frame)
            self.frame_cnt += 1
            self.csrt_frames_count += 1

            if ok:
                inv = 1.0 / sc
                bx, by, bw, bh = [int(round(v * inv)) for v in box]
                if (
                    bw >= 40
                    and bh >= 48
                    and bx >= 4
                    and by >= 4
                    and bx + bw <= self.config.frame_w - 4
                    and by + bh <= self.config.frame_h - 4
                ):
                    self.current_bbox = (bx, by, bw, bh)
                    self.miss_cnt = 0
                    self.missing_start_ts = 0.0
                    self.missing_elapsed_sec = 0.0
                    self.partial_face_reason = ""
                    self._hud_box_color = (34, 197, 94)
                    self._hud_override_label = None
                    self._hud_override_sub = None
                    self._hud_enroll_ring = None
                    return self._render_hud(frame, box_color_bgr=(34, 197, 94))

            # CSRT Lost -> fallback to Detection
            self.is_tracking = False
            self.tracker = None
            self.miss_cnt += 1

        # ---------- MODE C: AI PATH (YUNET -> FULL-FACE GATE -> LIVENESS -> MOBILEFACENET -> VOTING) ----------
        self.current_mode = "MOBILEFACENET_REID"
        self.ai_calls_count += 1
        self.detector.setInputSize((self.config.frame_w, self.config.frame_h))
        _, faces = self.detector.detect(frame)

        if faces is None or len(faces) == 0:
            self.current_mode = "NO_FACE"
            self.current_bbox = None
            self.partial_face_reason = ""
            self._hud_box_color = (148, 163, 184)
            self._hud_override_label = None
            self._hud_override_sub = None
            self._hud_enroll_ring = None
            self.miss_cnt += 1
            self.liveness.reset()
            self.vote_buffer.clear()
            if self.shift_active:
                if self.missing_start_ts <= 0.0:
                    self.missing_start_ts = now
                self.missing_elapsed_sec = round(now - self.missing_start_ts, 1)
                if self.missing_elapsed_sec >= self.config.missing_timeout_sec:
                    if self._can_notify("DRIVER_MISSING"):
                        snap = self._save_snapshot("missing", frame)
                        self._emit_notification(
                            event_type="DRIVER_MISSING",
                            severity="warning",
                            title="Cảnh báo RỜI VỊ TRÍ LÁI",
                            message=f"Không phát hiện khuôn mặt tài xế {self.current_driver_name} trong khung hình suốt {int(self.missing_elapsed_sec)} giây (ngưỡng {int(self.config.missing_timeout_sec)}s).",
                            driver_name=self.current_driver_name,
                            snapshot_file=snap,
                        )
                        self._set_banner(
                            f"CẢNH BÁO: TÀI XẾ RỜI VỊ TRÍ LÁI ({int(self.missing_elapsed_sec)}s) — ĐÃ GỬI APP CHỦ XE",
                            (217, 119, 6),
                            4.5,
                        )
            else:
                self.missing_start_ts = 0.0
                self.missing_elapsed_sec = 0.0
            return self._render_hud(frame, box_color_bgr=(148, 163, 184))

        # Select primary (largest) face in cabin
        face = max(faces, key=lambda r: float(r[2] * r[3]))
        bbox = (int(face[0]), int(face[1]), int(face[2]), int(face[3]))
        landmarks = face[4:14]
        self.current_bbox = bbox
        self.miss_cnt = 0
        self.missing_start_ts = 0.0
        self.missing_elapsed_sec = 0.0

        # FULL-FACE VISIBILITY GATE:
        # Do NOT emit UNKNOWN / SPOOFING / identification errors unless the entire face is clearly visible.
        full_ok, partial_reason = self._check_full_face_visible(face)
        if not full_ok:
            self.current_mode = "PARTIAL_FACE"
            self.partial_face_reason = partial_reason
            self.vote_buffer.clear()
            self._hud_box_color = (226, 210, 56)
            self._hud_override_label = "CHƯA THẤY ĐỦ KHUÔN MẶT"
            self._hud_override_sub = f"{partial_reason} (Tạm chờ)"
            self._hud_enroll_ring = None
            return self._render_hud(
                frame,
                box_color_bgr=(226, 210, 56),  # Calm cyan-blue (no red alarm!)
                override_label="CHƯA THẤY ĐỦ KHUÔN MẶT",
                override_sub=f"{partial_reason} (Tạm chờ)",
            )
        self.partial_face_reason = ""

        # PA 3: Liveness Detection (Anti-Spoofing)
        is_live, live_score, live_details = self.liveness.evaluate(frame, bbox, landmarks)
        self.last_liveness = live_score
        self.last_liveness_ok = is_live or (not self.config.liveness_enabled)
        self.last_liveness_details = live_details

        if self.config.liveness_enabled and not is_live:
            confirmed, vcnt = self._push_vote("SPOOFING")
            if confirmed and self._can_notify("SPOOFING"):
                snap = self._save_snapshot("spoof", frame)
                self._emit_notification(
                    event_type="SPOOFING",
                    severity="danger",
                    title="Cảnh báo GIẢ MẠO KHUÔN MẶT!",
                    message=f"Phát hiện dấu hiệu giả mạo (ảnh in / màn hình điện thoại). Liveness={live_score:.2f} < {self.config.liveness_threshold:.2f}.",
                    driver_name="SPOOFING",
                    liveness_score=live_score,
                    snapshot_file=snap,
                )
                self._set_banner(
                    f"CẢNH BÁO GIẢ MẠO (Liveness {live_score:.2f}) — ĐÃ CHỤP ẢNH GỬI APP CHỦ XE!",
                    (185, 28, 28),
                    4.5,
                )
            self._hud_box_color = (28, 28, 185)
            self._hud_override_label = f"GIẢ MẠO (Liveness {live_score:.2f})"
            self._hud_override_sub = f"Voting {vcnt}/{self.config.voting_k}"
            self._hud_enroll_ring = None
            return self._render_hud(
                frame,
                box_color_bgr=(28, 28, 185),
                override_label=f"GIẢ MẠO (Liveness {live_score:.2f})",
                override_sub=f"Voting {vcnt}/{self.config.voting_k}",
            )

        # MobileFaceNet / SFace Feature Extraction (Align 112x112 + L2 Norm)
        aligned = self.recognizer.alignCrop(frame, face)
        feat = self.recognizer.feature(aligned).flatten().astype(np.float32)
        norm = float(np.linalg.norm(feat))
        if norm > 1e-8:
            feat = feat / norm

        did, name, sim = self._match_embedding(feat)
        self.last_similarity = round(sim, 3)

        if did is None:
            # UNKNOWN driver -> PA 4: Voting (k=3) + Cooldown
            confirmed, vcnt = self._push_vote("UNKNOWN")
            if confirmed and self._can_notify("UNKNOWN"):
                snap = self._save_snapshot("unknown", frame)
                self._emit_notification(
                    event_type="UNKNOWN",
                    severity="danger",
                    title="Cảnh báo TÀI XẾ TRÁI PHÉP (UNKNOWN)",
                    message=f"Phát hiện người chưa đăng ký cầm lái (Cosine Sim={sim:.2f} < ngưỡng {self.config.cosine_threshold:.2f}).",
                    driver_name="UNKNOWN",
                    similarity=sim,
                    liveness_score=live_score,
                    snapshot_file=snap,
                )
                self._set_banner(
                    f"TÀI XẾ KHÔNG HỢP LỆ (Sim={sim:.2f}) — ĐÃ GỬI CẢNH BÁO APP CHỦ XE!",
                    (220, 38, 38),
                    4.5,
                )
            self._hud_box_color = (38, 38, 220)
            self._hud_override_label = f"UNKNOWN (Sim: {sim:.2f})"
            self._hud_override_sub = f"Voting {vcnt}/{self.config.voting_k} | Live: {live_score:.2f}"
            self._hud_enroll_ring = None
            return self._render_hud(
                frame,
                box_color_bgr=(38, 38, 220),
                override_label=f"UNKNOWN (Sim: {sim:.2f})",
                override_sub=f"Voting {vcnt}/{self.config.voting_k} | Live: {live_score:.2f}",
            )

        # Matched known driver -> PA 4: Multi-frame Voting (k=3)
        vote_key = f"DRIVER:{did}"
        confirmed, vcnt = self._push_vote(vote_key)

        # If re-verifying the ALREADY active driver, re-init CSRT immediately so tracking stays smooth
        if self.shift_active and self.current_driver_id == did:
            self._init_tracker(frame, bbox)
            self._hud_box_color = (34, 197, 94)
            self._hud_override_label = None
            self._hud_override_sub = None
            self._hud_enroll_ring = None
            return self._render_hud(frame, box_color_bgr=(34, 197, 94))

        if confirmed:
            # Record tracked driver's GPS administrative location (Phường/Xã, Quận/Huyện, Tỉnh/TP)
            now_str = datetime.now().strftime("%H:%M:%S %d/%m/%Y")
            self.tracked_location = {
                "driver_name": name,
                "address": self.config.gps_address,
                "ward": self.config.gps_ward,
                "district": self.config.gps_district,
                "province": self.config.gps_province,
                "coords": self.config.gps_coords,
                "tracked_at": now_str,
            }
            # Shift State Machine: Check-in or Driver Switch
            if not self.shift_active:
                self.current_driver_id = did
                self.current_driver_name = name
                self.shift_active = True
                self.shift_start_ts = now
                self.shift_duration_sec = 0
                self.overtime_state = "OK"
                self.driver_today_closed_sec, self.driver_week_closed_sec = self.db.get_driver_driving_totals(did)
                self.last_notify_ts.pop("OVERTIME_WARNING", None)
                snap = self._save_snapshot("checkin", frame)
                self.db.open_shift(
                    did,
                    name,
                    snap,
                    gps_coords=self.config.gps_coords,
                    gps_address=self.config.gps_address,
                )
                if self._can_notify(f"CHECKIN_{did}"):
                    self._emit_notification(
                        event_type="CHECK_IN",
                        severity="success",
                        title=f"Mở ca lái mới: {name}",
                        message=f"Tài xế {name} điểm danh thành công tại {self.config.gps_address} (GPS: {self.config.gps_coords} • Sim={sim:.2f}, Live={live_score:.2f}).",
                        driver_name=name,
                        similarity=sim,
                        liveness_score=live_score,
                        snapshot_file=snap,
                    )
                self._set_banner(f"MỞ CA: {name} • Tại {self.config.gps_address}", (22, 163, 74), 4.5)
            elif self.current_driver_id != did:
                old_name = self.current_driver_name
                old_dur = int(now - self.shift_start_ts)
                self.db.close_active_shift(old_dur, close_reason="DRIVER_SWITCH")
                self.current_driver_id = did
                self.current_driver_name = name
                self.shift_start_ts = now
                self.shift_duration_sec = 0
                self.overtime_state = "OK"
                self.driver_today_closed_sec, self.driver_week_closed_sec = self.db.get_driver_driving_totals(did)
                self.last_notify_ts.pop("OVERTIME_WARNING", None)
                snap = self._save_snapshot("switch", frame)
                self.db.open_shift(
                    did,
                    name,
                    snap,
                    gps_coords=self.config.gps_coords,
                    gps_address=self.config.gps_address,
                )
                if self._can_notify(f"SWITCH_{did}"):
                    self._emit_notification(
                        event_type="DRIVER_SWITCH",
                        severity="warning",
                        title=f"Phát hiện ĐỔI TÀI XẾ: {old_name} → {name}",
                        message=f"Đổi sang {name} tại {self.config.gps_address} (GPS: {self.config.gps_coords} • Sim={sim:.2f}). Ca cũ {old_name}: {self._fmt_duration(old_dur)}.",
                        driver_name=name,
                        similarity=sim,
                        liveness_score=live_score,
                        snapshot_file=snap,
                    )
                self._set_banner(f"ĐỔI TÀI XẾ: {name} • Tại {self.config.gps_address}", (217, 119, 6), 4.5)

            self._init_tracker(frame, bbox)
            self._hud_box_color = (34, 197, 94)
            self._hud_override_label = None
            self._hud_override_sub = None
            self._hud_enroll_ring = None
            return self._render_hud(frame, box_color_bgr=(34, 197, 94))

        # Still accumulating votes (1..k-1)
        self._hud_box_color = (14, 165, 233)
        self._hud_override_label = f"Đang xác thực: {name}"
        self._hud_override_sub = f"Voting {vcnt}/{self.config.voting_k} | Sim: {sim:.2f}"
        self._hud_enroll_ring = None
        return self._render_hud(
            frame,
            box_color_bgr=(14, 165, 233),
            override_label=f"Đang xác thực: {name}",
            override_sub=f"Voting {vcnt}/{self.config.voting_k} | Sim: {sim:.2f}",
        )

    def _check_overtime_compliance(self, frame: np.ndarray) -> None:
        """
        Vietnam Road Traffic Safety Law (Điều 64 Luật TTATGTĐB 2024, sửa đổi 2025):
          1. Continuous driving limit: max 4 hours (14,400s), pre-warning 15 min prior (3h45m)
             (auto-scales pre-warning to 75% of T_max when T_max is shortened for quick demo).
          2. Daily & Weekly cumulative driving telemetry (10h/day, 48h/week reference thresholds).
        """
        if not self.shift_active:
            self.overtime_state = "OK"
            return

        dur = self.shift_duration_sec
        t_max = max(15, int(self.config.max_shift_sec))
        # Effective pre-warning threshold: 15 min before 4h, or 75% of T_max in fast demo mode
        pre_before = min(int(self.config.pre_warn_before_sec), max(5, int(t_max * 0.25)))
        pre_warn_at = max(1, t_max - pre_before)

        daily_total = self.driver_today_closed_sec + dur
        weekly_total = self.driver_week_closed_sec + dur

        # 1. Continuous 4h violation (Điều 64)
        if dur >= t_max:
            self.overtime_state = "VIOLATION"
            if self._can_notify("OVERTIME", cooldown_override=self.config.overtime_cooldown_sec):
                snap = self._save_snapshot("overtime", frame)
                self._emit_notification(
                    event_type="OVERTIME",
                    severity="danger",
                    title=f"VI PHẠM QUÁ GIỜ LÁI LIÊN TỤC: {self.current_driver_name}",
                    message=(
                        f"Đã lái liên tục {self._fmt_duration(dur)} vượt giới hạn {self._fmt_duration(t_max)} "
                        f"(Điều 64 Luật TTATGTĐB VN — tối đa 4 giờ liên tục). "
                        f"Yêu cầu dừng nghỉ tối thiểu 15 phút tại khu vực {self.config.gps_address}."
                    ),
                    driver_name=self.current_driver_name,
                    similarity=self.last_similarity,
                    liveness_score=self.last_liveness,
                    snapshot_file=snap,
                )
                self._set_banner(
                    f"VI PHẠM QUÁ {self._fmt_duration(t_max)} LÁI LIÊN TỤC (LUẬT VN) — YÊU CẦU DỪNG NGHỈ!",
                    (220, 38, 38),
                    5.0,
                )
        # 2. Pre-warning before reaching 4h limit
        elif dur >= pre_warn_at:
            self.overtime_state = "WARNING"
            if self._can_notify("OVERTIME_WARNING", cooldown_override=max(60.0, self.config.overtime_cooldown_sec)):
                rem_sec = max(0, t_max - dur)
                snap = self._save_snapshot("overtime_warn", frame)
                self._emit_notification(
                    event_type="OVERTIME_WARNING",
                    severity="warning",
                    title=f"Sắp đến giới hạn 4h lái liên tục: {self.current_driver_name}",
                    message=(
                        f"Đã lái {self._fmt_duration(dur)}/{self._fmt_duration(t_max)} "
                        f"(còn {self._fmt_duration(rem_sec)}). Vui lòng chuẩn bị tìm điểm dừng nghỉ an toàn gần {self.config.gps_address}."
                    ),
                    driver_name=self.current_driver_name,
                    similarity=self.last_similarity,
                    liveness_score=self.last_liveness,
                    snapshot_file=snap,
                )
                self._set_banner(
                    f"NHẮC NGHỈ SỚM: Sắp chạm ngưỡng {self._fmt_duration(t_max)} (còn {self._fmt_duration(rem_sec)})",
                    (217, 119, 6),
                    4.5,
                )
        else:
            self.overtime_state = "OK"

        # 3. Daily / Weekly cumulative limits (reference 10h/day, 48h/week)
        if daily_total >= self.config.max_daily_sec:
            self.overtime_state = "VIOLATION"
            if self._can_notify("OVERTIME_DAILY", cooldown_override=self.config.overtime_cooldown_sec):
                snap = self._save_snapshot("overtime_daily", frame)
                self._emit_notification(
                    event_type="OVERTIME_DAILY",
                    severity="danger",
                    title=f"Vượt tổng giờ lái trong ngày: {self.current_driver_name}",
                    message=(
                        f"Tổng thời gian lái hôm nay đạt {self._fmt_duration(daily_total)} "
                        f"(vượt mốc {self._fmt_duration(self.config.max_daily_sec)}/ngày) tại {self.config.gps_address}."
                    ),
                    driver_name=self.current_driver_name,
                    similarity=self.last_similarity,
                    liveness_score=self.last_liveness,
                    snapshot_file=snap,
                )
        if weekly_total >= self.config.max_weekly_sec:
            self.overtime_state = "VIOLATION"
            if self._can_notify("OVERTIME_WEEKLY", cooldown_override=self.config.overtime_cooldown_sec):
                snap = self._save_snapshot("overtime_weekly", frame)
                self._emit_notification(
                    event_type="OVERTIME_WEEKLY",
                    severity="danger",
                    title=f"Vượt tổng giờ lái trong tuần: {self.current_driver_name}",
                    message=(
                        f"Tổng thời gian lái trong tuần đạt {self._fmt_duration(weekly_total)} "
                        f"(vượt mốc {self._fmt_duration(self.config.max_weekly_sec)}/tuần)."
                    ),
                    driver_name=self.current_driver_name,
                    similarity=self.last_similarity,
                    liveness_score=self.last_liveness,
                    snapshot_file=snap,
                )

    def _check_full_face_visible(self, face: np.ndarray) -> Tuple[bool, str]:
        """
        Verify that the subject's full face (not clipped by frame borders, not too small/far,
        not overly turned/occluded, and all 5 facial landmarks clearly visible) is present
        before allowing identification or mismatch/spoofing alerts.
        """
        x, y, w, h = float(face[0]), float(face[1]), float(face[2]), float(face[3])
        score = float(face[14]) if len(face) > 14 else 1.0
        fw, fh = float(self.config.frame_w), float(self.config.frame_h)
        margin = 8.0

        # 1. Face must not be cut off by any edge of the camera frame
        if x < margin or y < margin or (x + w) > (fw - margin) or (y + h) > (fh - margin):
            return False, "Khuôn mặt bị khuất sát viền khung hình"

        # 2. Face must be large enough & reasonable aspect ratio
        if w < 64.0 or h < 74.0:
            return False, "Khuôn mặt hơi xa — chưa đủ chi tiết"
        aspect = w / max(1.0, h)
        if aspect < 0.55 or aspect > 1.25:
            return False, "Khung khuôn mặt chưa đầy đủ"

        # 3. High detector confidence (partial/covered faces score lower)
        if score < 0.80:
            return False, "Chưa rõ toàn bộ khuôn mặt"

        # 4. All 5 landmarks (2 eyes, nose, 2 mouth corners) strictly inside frame & bbox with valid geometry
        pts = np.asarray(face[4:14], dtype=np.float32).reshape(5, 2)
        pad_x, pad_y = 0.03 * w, 0.03 * h
        for lx, ly in pts:
            if lx < margin or lx > (fw - margin) or ly < margin or ly > (fh - margin):
                return False, "Thiếu mốc khuôn mặt ở sát viền"
            if lx < (x + pad_x) or lx > (x + w - pad_x) or ly < (y + pad_y) or ly > (y + h - pad_y):
                return False, "Chưa thấy đủ mắt, mũi và miệng"

        re_x, re_y = float(pts[0, 0]), float(pts[0, 1])
        le_x, le_y = float(pts[1, 0]), float(pts[1, 1])
        nose_x, nose_y = float(pts[2, 0]), float(pts[2, 1])
        rm_y, lm_y = float(pts[3, 1]), float(pts[4, 1])

        eye_dist = abs(le_x - re_x)
        eye_cy = 0.5 * (re_y + le_y)
        mouth_cy = 0.5 * (rm_y + lm_y)
        eye_mouth_h = mouth_cy - eye_cy

        if eye_dist < 0.24 * w:
            return False, "Mặt quay nghiêng quá nhiều"
        if eye_mouth_h < 0.22 * h or not (eye_cy < nose_y < mouth_cy):
            return False, "Chưa rõ đầy đủ vùng mắt, mũi, miệng"

        yaw, _pitch, _pose = self._estimate_head_pose(face[4:14])
        if abs(yaw) > 0.42:
            return False, "Mặt nghiêng quá mức — quay thẳng để định danh"

        return True, ""

    @staticmethod
    def _estimate_head_pose(landmarks: np.ndarray) -> Tuple[float, float, str]:
        """
        Estimate normalized yaw (left/right) and pitch (up/down) ratios from YuNet 5 landmarks:
        [re_x, re_y, le_x, le_y, nose_x, nose_y, rm_x, rm_y, lm_x, lm_y].
        """
        pts = np.asarray(landmarks[:10], dtype=np.float32).reshape(5, 2)
        re_x, re_y = float(pts[0, 0]), float(pts[0, 1])
        le_x, le_y = float(pts[1, 0]), float(pts[1, 1])
        nose_x, nose_y = float(pts[2, 0]), float(pts[2, 1])
        rm_y, lm_y = float(pts[3, 1]), float(pts[4, 1])

        eye_cx = 0.5 * (re_x + le_x)
        eye_cy = 0.5 * (re_y + le_y)
        mouth_cy = 0.5 * (rm_y + lm_y)

        eye_dist = max(12.0, abs(le_x - re_x))
        eye_mouth_h = max(14.0, mouth_cy - eye_cy)

        yaw = (nose_x - eye_cx) / eye_dist
        pitch = (nose_y - eye_cy) / eye_mouth_h

        if yaw <= -0.14:
            pose = "LEFT"
        elif yaw >= 0.14:
            pose = "RIGHT"
        elif pitch <= 0.44:
            pose = "UP"
        elif pitch >= 0.62:
            pose = "DOWN"
        else:
            pose = "FRONT"
        return round(yaw, 3), round(pitch, 3), pose

    @staticmethod
    def _matches_enroll_step(step_key: str, yaw: float, pitch: float) -> bool:
        if step_key == "FRONT":
            return abs(yaw) <= 0.16 and 0.40 <= pitch <= 0.68
        if step_key == "LEFT":
            return yaw <= -0.14
        if step_key == "RIGHT":
            return yaw >= 0.14
        if step_key == "UP":
            return pitch <= 0.44
        if step_key == "DOWN":
            return pitch >= 0.62
        return True

    def _finish_enrollment(self) -> None:
        got = len(self.enroll_embeddings)
        mean_emb = np.mean(np.stack(self.enroll_embeddings, axis=0), axis=0)
        mean_emb = mean_emb / (float(np.linalg.norm(mean_emb)) + 1e-8)
        avatar = self._save_snapshot("driver", self.enroll_avatar_frame)
        added = self.db.add_driver(self.enroll_name, mean_emb, got, avatar)
        avt_path = os.path.join(self.snapshots_dir, avatar) if avatar else None
        self._sync_or_queue(
            f"drivers/{added['driver_code']}",
            {
                "driver_code": added["driver_code"],
                "full_name": added["full_name"],
                "embedding": [round(float(x), 6) for x in mean_emb.tolist()],
                "sample_count": got,
                "avatar_b64": FreeCloudSync.file_to_b64_data_url(avt_path),
                "vehicle_assigned": self.cloud.vehicle_plate,
                "created_at": added["created_at"],
            },
        )
        self.known_embeddings = self.db.get_all_embeddings()
        saved_name = self.enroll_name
        self.enroll_active = False
        self.enroll_embeddings = []
        self.enroll_completed_steps = []
        self.enroll_step_idx = 0
        self.enroll_hold_start_ts = 0.0
        self.enroll_hold_progress = 0.0
        self.enroll_pose_matched = False
        self.enroll_force_capture = False
        self.enroll_last_completed_name = saved_name
        self.enroll_completed_seq += 1
        self.enroll_status_msg = f"Đã đăng ký thành công đủ 5 góc cho tài xế {saved_name}!"
        self._set_banner(
            f"ĐĂNG KÝ THÀNH CÔNG 5 GÓC: {saved_name} (Mean Embedding L2 → SQLite & .sql)",
            (22, 163, 74),
            4.5,
        )

    def _draw_pose_guide_overlay(
        self,
        frame: np.ndarray,
        step_key: str,
        pose_ok: bool,
        hold_progress: float,
        waiting_next: bool,
    ) -> np.ndarray:
        """Draw a calm, clear directional oval + arrow guide on the 640x360 enrollment frame."""
        out = frame.copy()
        h, w = out.shape[:2]
        cx, cy = w // 2, h // 2
        rx, ry = 88, 112
        ring_color = (52, 211, 153) if (pose_ok or waiting_next) else (66, 158, 245)  # BGR: green / amber
        cv2.ellipse(out, (cx, cy), (rx, ry), 0, 0, 360, ring_color, 2, cv2.LINE_AA)

        if hold_progress > 0.02 and not waiting_next:
            end_ang = int(-90 + 360 * min(1.0, hold_progress))
            cv2.ellipse(out, (cx, cy), (rx + 6, ry + 6), 0, -90, end_ang, (52, 211, 153), 4, cv2.LINE_AA)

        # Draw bold directional arrow guiding where to turn
        arr_color = (52, 211, 153) if pose_ok else (66, 158, 245)
        if not waiting_next:
            if step_key == "LEFT":
                cv2.arrowedLine(out, (cx - rx - 10, cy), (cx - rx - 58, cy), arr_color, 4, cv2.LINE_AA, tipLength=0.45)
            elif step_key == "RIGHT":
                cv2.arrowedLine(out, (cx + rx + 10, cy), (cx + rx + 58, cy), arr_color, 4, cv2.LINE_AA, tipLength=0.45)
            elif step_key == "UP":
                cv2.arrowedLine(out, (cx, cy - ry - 6), (cx, max(12, cy - ry - 48)), arr_color, 4, cv2.LINE_AA, tipLength=0.45)
            elif step_key == "DOWN":
                cv2.arrowedLine(out, (cx, cy + ry + 6), (cx, min(h - 42, cy + ry + 48)), arr_color, 4, cv2.LINE_AA, tipLength=0.45)
            elif step_key == "FRONT":
                cv2.circle(out, (cx, cy), 6, arr_color, 2, cv2.LINE_AA)
        return out

    def _handle_enrollment_frame(self, frame: np.ndarray, now: float) -> np.ndarray:
        self.current_mode = "ENROLLING"
        self.detector.setInputSize((self.config.frame_w, self.config.frame_h))
        _, faces = self.detector.detect(frame)

        step_idx = min(self.enroll_step_idx, len(ENROLL_STEPS) - 1)
        step = ENROLL_STEPS[step_idx]
        step_key = step["key"]
        waiting_next = now < self.enroll_cooldown_until

        bbox = None
        pose_ok = False
        box_color = (66, 158, 245)  # Amber BGR
        box_sub = step["title"]

        if faces is not None and len(faces) == 1:
            face = faces[0]
            bbox = (int(face[0]), int(face[1]), int(face[2]), int(face[3]))
            landmarks = face[4:14]
            yaw, pitch, detected = self._estimate_head_pose(landmarks)
            self.enroll_yaw = yaw
            self.enroll_pitch = pitch
            self.enroll_detected_pose = detected

            if waiting_next and not self.enroll_force_capture:
                self.enroll_hold_start_ts = 0.0
                self.enroll_hold_progress = 0.0
                self.enroll_pose_matched = False
                rem = max(0.1, self.enroll_cooldown_until - now)
                box_color = (52, 211, 153)
                box_sub = f"Chuẩn bị góc tiếp theo ({rem:.1f}s)..."
                self.enroll_status_msg = f"Rất tốt! Chuẩn bị {step['instruction']}..."
            else:
                pose_ok = self._matches_enroll_step(step_key, yaw, pitch)
                self.enroll_pose_matched = pose_ok
                should_capture = False

                if self.enroll_force_capture:
                    should_capture = True
                    self.enroll_force_capture = False
                elif pose_ok:
                    if self.enroll_hold_start_ts <= 0.0:
                        self.enroll_hold_start_ts = now
                    elapsed = now - self.enroll_hold_start_ts
                    self.enroll_hold_progress = min(1.0, elapsed / self.enroll_hold_sec)
                    box_color = (52, 211, 153)
                    box_sub = f"Đúng góc {step['title']} — Giữ yên {int(self.enroll_hold_progress * 100)}%"
                    self.enroll_status_msg = f"Đúng góc {step['title']}! Giữ yên để chụp ({int(self.enroll_hold_progress * 100)}%)..."
                    if elapsed >= self.enroll_hold_sec:
                        should_capture = True
                else:
                    self.enroll_hold_start_ts = 0.0
                    self.enroll_hold_progress = 0.0
                    box_sub = f"Cần: {step['title']} | Hiện tại: {detected}"
                    self.enroll_status_msg = step["instruction"]

                if should_capture:
                    aligned = self.recognizer.alignCrop(frame, face)
                    feat = self.recognizer.feature(aligned).flatten().astype(np.float32)
                    norm = float(np.linalg.norm(feat))
                    if norm > 1e-8:
                        feat = feat / norm
                    self.enroll_embeddings.append(feat)
                    self.enroll_last_capture_ts = now
                    if step_key == "FRONT" or self.enroll_avatar_frame is None:
                        self.enroll_avatar_frame = frame.copy()
                    self.enroll_completed_steps.append(step_key)
                    self.enroll_step_idx += 1
                    self.enroll_hold_start_ts = 0.0
                    self.enroll_hold_progress = 0.0
                    self.enroll_pose_matched = False

                    if self.enroll_step_idx >= len(ENROLL_STEPS):
                        self._finish_enrollment()
                        return self._render_hud(frame, box_color_bgr=(34, 197, 94))
                    else:
                        next_step = ENROLL_STEPS[self.enroll_step_idx]
                        self.enroll_cooldown_until = now + self.enroll_transition_pause_sec
                        self.enroll_status_msg = f"Đã chụp xong góc {step['title']}! Chuẩn bị {next_step['title']}..."
                        box_color = (52, 211, 153)
                        box_sub = f"Đã lưu {step['title']} ✓"
        elif faces is not None and len(faces) > 1:
            self.enroll_hold_start_ts = 0.0
            self.enroll_hold_progress = 0.0
            self.enroll_pose_matched = False
            self.enroll_detected_pose = "MULTI"
            self.enroll_force_capture = False
            self.enroll_status_msg = "Phát hiện >1 khuôn mặt! Vui lòng chỉ để 1 tài xế trước camera."
        else:
            self.enroll_hold_start_ts = 0.0
            self.enroll_hold_progress = 0.0
            self.enroll_pose_matched = False
            self.enroll_detected_pose = "NONE"
            self.enroll_force_capture = False
            self.enroll_status_msg = f"Chưa thấy khuôn mặt — {step['instruction']}"

        self.current_bbox = bbox
        self._hud_box_color = box_color
        self._hud_override_label = f"GÓC {min(self.enroll_step_idx + 1, len(ENROLL_STEPS))}/5: {step['title'].upper()}"
        self._hud_override_sub = box_sub
        self._hud_enroll_ring = (step_key, pose_ok, self.enroll_hold_progress, waiting_next)

        guided_frame = self._draw_pose_guide_overlay(
            frame,
            step_key=step_key,
            pose_ok=pose_ok,
            hold_progress=self.enroll_hold_progress,
            waiting_next=waiting_next,
        )

        return self.overlay.draw_badges(
            guided_frame,
            top_left_lines=[
                (f"ĐĂNG KÝ 5 GÓC: {self.enroll_name}", (245, 158, 66)),
                (f"Bước {min(self.enroll_step_idx + 1, len(ENROLL_STEPS))}/{len(ENROLL_STEPS)}: {step['arrow']} {step['title']}", (56, 210, 226)),
                (f"Đã chụp: {len(self.enroll_completed_steps)}/{len(ENROLL_STEPS)} góc (Trái · Phải · Trên · Dưới · Chính diện)", (226, 232, 240)),
            ],
            bbox=bbox,
            box_label=f"GÓC {min(self.enroll_step_idx + 1, len(ENROLL_STEPS))}/5: {step['title'].upper()}",
            box_sublabel=box_sub,
            box_color_bgr=box_color,
            banner_text=self.enroll_status_msg,
            banner_bg_bgr=(22, 163, 74) if (pose_ok or waiting_next) else (180, 83, 9),
        )

    def _render_hud(
        self,
        frame: np.ndarray,
        box_color_bgr: Tuple[int, int, int],
        override_label: Optional[str] = None,
        override_sub: Optional[str] = None,
    ) -> np.ndarray:
        mode_text = (
            f"THEO DÕI: {self.tracker_name} ({self.frame_cnt}/{self.config.reverify_n})"
            if self.current_mode == "CSRT_TRACKING"
            else f"NHẬN DIỆN: {self.model_label} ({self.model_size_mb} MB)"
            if self.current_mode == "MOBILEFACENET_REID"
            else f"TẠM CHỜ: Chưa thấy đủ toàn bộ khuôn mặt"
            if self.current_mode == "PARTIAL_FACE"
            else (
                f"VẮNG MẶT: {int(self.missing_elapsed_sec)}s / {int(self.config.missing_timeout_sec)}s"
                if (self.current_mode == "NO_FACE" and self.shift_active and self.missing_elapsed_sec > 0.5)
                else "CHỜ KHUÔN MẶT"
            )
        )
        mode_rgb = (
            (56, 189, 248)
            if self.current_mode in ("CSRT_TRACKING", "PARTIAL_FACE")
            else (250, 204, 21)
        )

        shift_str = (
            f"Ca lái: {self._fmt_duration(self.shift_duration_sec)} / {self._fmt_duration(self.config.max_shift_sec)}"
            if self.shift_active
            else "Ca lái: Chưa mở ca (Idle)"
        )
        lines = [
            (f"FPS: {self.fps:.1f}  |  640×360  |  ACC: ON  |  DB: {len(self.known_embeddings)}", (248, 250, 252)),
            (mode_text, mode_rgb),
            (f"Tài xế: {self.current_driver_name}  |  Sim: {self.last_similarity:.2f}", (134, 239, 172) if self.shift_active else (226, 232, 240)),
            (f"{shift_str}  |  Live: {self.last_liveness:.2f}", (226, 232, 240)),
        ]
        if self.shift_active and self.tracked_location.get("address"):
            loc_short = self.tracked_location["address"][:46]
            lines.append((f"Vị trí: {loc_short}", (245, 158, 66)))

        label = override_label or (
            f"{self.current_driver_name} ({self.tracker_name})" if self.shift_active else ""
        )
        sub = override_sub or (
            f"Sim: {self.last_similarity:.2f} | Ca: {self._fmt_duration(self.shift_duration_sec)}" if self.shift_active else ""
        )

        banner = self.alert_banner if time.time() < self.alert_banner_until else None
        return self.overlay.draw_badges(
            frame,
            top_left_lines=lines,
            bbox=self.current_bbox,
            box_label=label,
            box_sublabel=sub,
            box_color_bgr=box_color_bgr,
            banner_text=banner,
            banner_bg_bgr=self.alert_banner_color,
        )

    # -------------------- STREAM & TELEMETRY GETTERS --------------------
    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._frame_cond:
            return self._latest_jpeg

    def wait_for_next_jpeg(self, last_seq: int, timeout: float = 0.25) -> Tuple[Optional[bytes], int]:
        """Event-driven frame wait for jitter-free 30 FPS MJPEG streaming."""
        with self._frame_cond:
            if self._jpeg_seq == last_seq:
                self._frame_cond.wait(timeout=timeout)
            return self._latest_jpeg, self._jpeg_seq

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            total_frames = max(1, self.ai_calls_count + self.csrt_frames_count)
            csrt_ratio = round(self.csrt_frames_count / total_frames * 100.0, 1)
            return {
                "fps": self.fps,
                "mode": self.current_mode,
                "tracker_name": self.tracker_name,
                "is_tracking": self.is_tracking,
                "frame_cnt": self.frame_cnt,
                "miss_cnt": self.miss_cnt,
                "missing_elapsed_sec": self.missing_elapsed_sec,
                "partial_face_reason": self.partial_face_reason,
                "csrt_offload_pct": csrt_ratio,
                "ai_calls": self.ai_calls_count,
                "csrt_frames": self.csrt_frames_count,
                "driver_id": self.current_driver_id,
                "driver_name": self.current_driver_name,
                "tracked_location": dict(self.tracked_location),
                "similarity": self.last_similarity,
                "liveness_score": self.last_liveness,
                "liveness_ok": self.last_liveness_ok,
                "liveness_details": self.last_liveness_details,
                "shift_active": self.shift_active,
                "shift_duration_sec": self.shift_duration_sec,
                "shift_duration_str": self._fmt_duration(self.shift_duration_sec),
                "compliance": {
                    "law_ref": "Điều 64 Luật TTATGTĐB VN (4h liên tục · tham chiếu 10h/ngày · 48h/tuần)",
                    "state": self.overtime_state,
                    "continuous_sec": self.shift_duration_sec,
                    "max_continuous_sec": self.config.max_shift_sec,
                    "daily_sec": self.driver_today_closed_sec + (self.shift_duration_sec if self.shift_active else 0),
                    "max_daily_sec": self.config.max_daily_sec,
                    "weekly_sec": self.driver_week_closed_sec + (self.shift_duration_sec if self.shift_active else 0),
                    "max_weekly_sec": self.config.max_weekly_sec,
                    "pre_warn_before_sec": self.config.pre_warn_before_sec,
                },
                "vote_progress": f"{len(self.vote_buffer)}/{self.config.voting_k}",
                "enroll_active": self.enroll_active,
                "enroll_status": self.enroll_status_msg,
                "enroll_guide": {
                    "active": self.enroll_active,
                    "driver_name": self.enroll_name,
                    "step_index": min(self.enroll_step_idx, len(ENROLL_STEPS) - 1),
                    "total_steps": len(ENROLL_STEPS),
                    "current_step": ENROLL_STEPS[min(self.enroll_step_idx, len(ENROLL_STEPS) - 1)],
                    "completed_steps": list(self.enroll_completed_steps),
                    "steps": [{"key": s["key"], "title": s["title"], "arrow": s["arrow"]} for s in ENROLL_STEPS],
                    "pose_matched": self.enroll_pose_matched,
                    "hold_progress": round(self.enroll_hold_progress, 2),
                    "waiting_next": time.time() < self.enroll_cooldown_until,
                    "detected_pose": self.enroll_detected_pose,
                    "yaw": self.enroll_yaw,
                    "pitch": self.enroll_pitch,
                    "completed_seq": self.enroll_completed_seq,
                    "last_completed_name": self.enroll_last_completed_name,
                },
                "camera_error": self.camera_error,
                "active_source_label": self.active_source_label,
                "model_info": {
                    "label": self.model_label,
                    "file": self.model_file,
                    "size_mb": self.model_size_mb,
                    "yunet_size_mb": self.yunet_size_mb,
                },
                "cloud_online": self.cloud.online,
                "sync_queue_count": self.db.pending_sync_count(),
                "storage": {
                    "db_path": self.db.db_path,
                    "sql_path": self.db.sql_export_path,
                    "schema_path": self.db.schema_sql_path,
                },
                "config": {
                    "cosine_threshold": self.config.cosine_threshold,
                    "reverify_n": self.config.reverify_n,
                    "voting_k": self.config.voting_k,
                    "cooldown_sec": self.config.cooldown_sec,
                    "overtime_cooldown_sec": self.config.overtime_cooldown_sec,
                    "max_shift_sec": self.config.max_shift_sec,
                    "pre_warn_before_sec": self.config.pre_warn_before_sec,
                    "max_daily_sec": self.config.max_daily_sec,
                    "max_weekly_sec": self.config.max_weekly_sec,
                    "missing_frames_max": self.config.missing_frames_max,
                    "missing_timeout_sec": self.config.missing_timeout_sec,
                    "liveness_enabled": self.config.liveness_enabled,
                    "liveness_threshold": self.config.liveness_threshold,
                    "acc_on": self.config.acc_on,
                    "gps_coords": self.config.gps_coords,
                    "gps_ward": self.config.gps_ward,
                    "gps_district": self.config.gps_district,
                    "gps_province": self.config.gps_province,
                    "gps_address": self.config.gps_address,
                    "gps_label": self.config.gps_label,
                    "video_source_mode": self.config.video_source_mode,
                    "stream_url": self.config.stream_url,
                    "media_file_name": os.path.basename(self.config.media_file_path) if self.config.media_file_path else "",
                    "camera_index": self.config.camera_index,
                },
            }
