import sys
from pathlib import Path

import cv2
import numpy as np

DEMO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DEMO_DIR))

from core.liveness import LightweightLivenessDetector
from core.v2_extensions import FleetFaceV2Extensions


def test_ir_night_liveness_fix_and_blackout_tamper():
    """Verify IR grayscale camera does not falsely fail RGB color_score and blackout detects tamper."""
    det = LightweightLivenessDetector(threshold=0.45)

    # Create sharp textured IR grayscale image (R == G == B)
    rng = np.random.default_rng(42)
    gray = rng.integers(60, 200, size=(240, 320), dtype=np.uint8)
    ir_frame = cv2.merge([gray, gray, gray])
    assert det.detect_lighting_mode(ir_frame) == "IR_NIGHT"
    assert det.is_blackout(ir_frame) is False

    lm = np.array([120, 100, 180, 100, 150, 130, 130, 165, 170, 165], dtype=np.float32)
    is_live, score, details = det.evaluate(ir_frame, (90, 60, 120, 140), lm)
    assert details["lighting_mode"] == "IR_NIGHT"
    assert score >= 0.45 and is_live is True

    # Verify RGB day detection
    rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    rgb[:, :, 2] = 190
    rgb[:, :, 1] = 110
    rgb[:, :, 0] = 70
    assert det.detect_lighting_mode(rgb) == "RGB_DAY"

    # Verify blackout lens-cover tamper detection
    black = np.full((240, 320, 3), 3, dtype=np.uint8)
    assert det.is_blackout(black) is True


def test_v2_extensions_int8_evidence_adaptive_and_three_state():
    """Verify SFace INT8 loading, 1-photo quality gate, PIN/QR fallback, MP4+SHA256, Adaptive Update & 3-State."""
    v2 = FleetFaceV2Extensions(demo_dir=str(DEMO_DIR))
    assert "int8" in v2.model_name.lower()

    # 1. Upload Quality Gate rejects blank image
    blank = np.full((300, 300, 3), 180, dtype=np.uint8)
    ok, msg, drv = v2.enroll_one_photo("Test Owner", "OWNER", "5566", blank)
    assert ok is False
    assert "No face detected" in msg

    # 2. Create driver with unit vector + verify PIN & QR fallback
    vec1 = np.zeros(128, dtype=np.float32)
    vec1[0] = 1.0
    drv = v2.create_driver_record("Ahhk Owner", "OWNER", "5566", vec1, "RGB_DAY")
    assert drv["template_count"] == 1
    assert v2.verify_pin_or_qr("5566")["id"] == drv["id"]
    assert v2.verify_pin_or_qr(drv["qr_code"])["id"] == drv["id"]
    assert v2.verify_pin_or_qr("0000") is None

    # 3. Push ring frames & create Emergency Evidence (256x256 face + cabin + MP4 + SHA-256)
    sample = np.full((360, 640, 3), 110, dtype=np.uint8)
    for _ in range(6):
        v2.push_frame(sample)
    vec_cabin = np.zeros(128, dtype=np.float32)
    vec_cabin[1] = 1.0
    alert = v2.create_emergency_evidence(
        event_type="UNAUTHORIZED_DRIVER",
        bgr=sample,
        bbox=[200, 80, 160, 180],
        similarity=0.14,
        embedding=vec_cabin,
    )
    assert len(alert["sha256_digest"]) == 64
    assert alert["face_crop_path"].endswith("_face.jpg")
    assert alert["clip_path"] is not None and alert["clip_path"].endswith("_clip.mp4")

    # 4. Strict 3-State mapping -> INTRUDER
    ts = v2.compute_three_state({"mode": "UNKNOWN", "shift_active": False})
    assert ts["label_code"] == "INTRUDER"
    assert ts["label_vi"] == "BÁO ĐỘNG: NGƯỜI LẠ"

    # 5. Owner Action: Confirm Theft -> legal_hold = 1
    r1 = v2.handle_owner_action(alert["id"], "confirm_theft")
    assert r1["ok"] is True and r1["alert"]["legal_hold"] == 1

    # 6. Owner Action: It's Me -> Adaptive Template Update increments 1 -> 2
    r2 = v2.handle_owner_action(alert["id"], "its_me", driver_id=drv["id"])
    assert r2["ok"] is True and r2["adaptive_template_count"] == 2

    # 7. Strict 3-State mapping -> APPROVED & NO_ONE
    ts_ok = v2.compute_three_state({"mode": "TRACKING", "shift_active": True, "current_driver": "Ahhk Owner"})
    assert ts_ok["label_code"] == "APPROVED"
    ts_empty = v2.compute_three_state({"mode": "IDLE", "shift_active": False, "acc_on": False})
    assert ts_empty["label_code"] == "NO_ONE"
