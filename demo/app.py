import csv
import io
import os
import time
import webbrowser
from threading import Timer

from flask import Flask, Response, jsonify, render_template, request, send_file, send_from_directory

from werkzeug.utils import secure_filename

from core.engine import DriverMonitorEngine, EngineConfig
from core.v2_extensions import FleetFaceV2Extensions

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, template_folder=os.path.join(DEMO_DIR, "templates"))

# Start in fast Simulated fallback mode by default (MSI GF65 webcam currently unavailable);
# users can switch anytime to Upload Video/Image, Phone IP/RTSP Cam, or Rescan Laptop Webcam.
AVAILABLE_CAMERAS = []
DEFAULT_CAM = 0
DEFAULT_SOURCE_MODE = "simulated"

engine = DriverMonitorEngine(
    demo_dir=DEMO_DIR,
    config=EngineConfig(camera_index=DEFAULT_CAM, video_source_mode=DEFAULT_SOURCE_MODE),
)
v2 = FleetFaceV2Extensions(demo_dir=DEMO_DIR)


def mjpeg_generator():
    last_seq = -1
    while True:
        frame_bytes, seq = engine.wait_for_next_jpeg(last_seq, timeout=0.25)
        if frame_bytes is not None and seq != last_seq:
            last_seq = seq
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )


@app.route("/")
def index():
    return render_template("index.html", cameras=AVAILABLE_CAMERAS)


@app.route("/video_feed")
def video_feed():
    return Response(
        mjpeg_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/snapshots/<path:filename>")
def serve_snapshot(filename: str):
    return send_from_directory(engine.snapshots_dir, filename)


@app.route("/api/state")
def api_state():
    return jsonify(
        {
            "status": engine.get_status(),
            "drivers": engine.db.list_drivers(),
            "shifts": engine.db.list_shifts(limit=15),
            "notifications": engine.db.list_notifications(limit=25),
            "cameras": AVAILABLE_CAMERAS,
        }
    )


@app.route("/api/enroll", methods=["POST"])
def api_enroll():
    data = request.get_json(force=True, silent=True) or {}
    name = str(data.get("full_name", "")).strip()
    samples = int(data.get("samples", 5))
    return jsonify(engine.start_enrollment(name, samples=samples))


@app.route("/api/enroll/capture", methods=["POST"])
def api_enroll_capture():
    return jsonify(engine.trigger_enroll_capture())


@app.route("/api/enroll/cancel", methods=["POST"])
def api_enroll_cancel():
    engine.cancel_enrollment()
    return jsonify({"ok": True})


@app.route("/api/drivers/<int:driver_id>", methods=["DELETE"])
def api_delete_driver(driver_id: int):
    ok = engine.db.delete_driver(driver_id)
    engine.reload_drivers()
    return jsonify({"ok": ok})


@app.route("/api/shift/checkout", methods=["POST"])
def api_checkout():
    closed = engine.checkout_shift(reason="MANUAL_CHECKOUT")
    return jsonify({"ok": closed is not None, "shift": closed})


@app.route("/api/acc", methods=["POST"])
def api_acc():
    data = request.get_json(force=True, silent=True) or {}
    acc_on = bool(data.get("acc_on", True))
    status = engine.set_acc(acc_on)
    return jsonify({"ok": True, "status": status})


@app.route("/api/location", methods=["POST"])
def api_location():
    data = request.get_json(force=True, silent=True) or {}
    lat = data.get("lat")
    lng = data.get("lng")
    status = engine.set_gps_location(
        lat=float(lat) if lat is not None else None,
        lng=float(lng) if lng is not None else None,
        ward=str(data.get("ward", "")),
        district=str(data.get("district", "")),
        province=str(data.get("province", "")),
        address=str(data.get("address", "")),
        resolve_online=bool(data.get("resolve_online", True)),
        auto_ip=bool(data.get("auto_ip", False)),
    )
    return jsonify({"ok": True, "status": status})


@app.route("/api/source", methods=["POST"])
def api_source():
    data = request.get_json(force=True, silent=True) or {}
    mode = str(data.get("mode", "simulated")).strip().lower()
    cam_idx = data.get("camera_index")
    stream_url = data.get("stream_url")
    status = engine.set_video_source(
        mode=mode,
        camera_index=int(cam_idx) if cam_idx is not None else None,
        stream_url=str(stream_url).strip() if stream_url is not None else None,
    )
    return jsonify({"ok": True, "status": status})


@app.route("/api/source/upload", methods=["POST"])
def api_source_upload():
    f = request.files.get("file")
    if f is None or not f.filename:
        return jsonify({"ok": False, "error": "Chưa chọn file video hoặc ảnh."}), 400
    orig_ext = os.path.splitext(f.filename)[1].lower()
    if orig_ext not in (".mp4", ".avi", ".mov", ".mkv", ".webm", ".jpg", ".jpeg", ".png", ".webp", ".bmp"):
        return jsonify({"ok": False, "error": "Định dạng không hỗ trợ. Hãy chọn .mp4/.avi/.mov/.jpg/.png."}), 400
    safe_base = secure_filename(os.path.splitext(f.filename)[0]) or "media"
    fname = f"{safe_base}_{int(time.time())}{orig_ext}"
    save_path = os.path.join(engine.uploads_dir, fname)
    f.save(save_path)
    status = engine.set_video_source(mode="upload", media_path=save_path)
    return jsonify({"ok": True, "filename": fname, "status": status})


@app.route("/api/cameras/rescan", methods=["POST"])
def api_rescan_cameras():
    global AVAILABLE_CAMERAS
    AVAILABLE_CAMERAS = DriverMonitorEngine.probe_cameras(max_index=4)
    return jsonify({"ok": True, "cameras": AVAILABLE_CAMERAS})


@app.route("/api/config", methods=["POST"])
def api_config():
    data = request.get_json(force=True, silent=True) or {}
    if "camera_index" in data:
        engine.switch_camera(int(data["camera_index"]))
    status = engine.update_config(data)
    return jsonify({"ok": True, "status": status})


@app.route("/api/notifications/clear", methods=["POST"])
def api_clear_notifications():
    engine.db.clear_notifications()
    return jsonify({"ok": True})


@app.route("/api/sql/preview")
def api_sql_preview():
    sql_text = engine.db.export_sql_dump()
    return jsonify(
        {
            "ok": True,
            "sql_path": engine.db.sql_export_path,
            "schema_path": engine.db.schema_sql_path,
            "db_path": engine.db.db_path,
            "content": sql_text,
        }
    )


@app.route("/api/export/sql")
def api_export_sql():
    engine.db.export_sql_dump()
    return send_file(
        engine.db.sql_export_path,
        mimetype="text/plain; charset=utf-8",
        as_attachment=True,
        download_name="fleetface_demo.sql",
    )


@app.route("/api/export/csv")
def api_export_csv():
    shifts = engine.db.list_all_shifts()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["MaCa", "TaiXe", "BatDau", "KetThuc", "ThoiLuongGiay", "TrangThai", "DiaChiGPS", "ToaDoGPS", "LyDoDongCa"]
    )
    for s in shifts:
        writer.writerow(
            [
                s.get("id", ""),
                s.get("driver_name", ""),
                s.get("start_time", ""),
                s.get("end_time") or "",
                s.get("duration_sec", 0),
                s.get("status", ""),
                s.get("gps_address", ""),
                s.get("gps_coords", ""),
                s.get("close_reason", ""),
            ]
        )
    csv_bytes = ("\ufeff" + buf.getvalue()).encode("utf-8")
    return Response(
        csv_bytes,
        mimetype="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f"attachment; filename=bao_cao_ca_lai_demo_{int(time.time())}.csv"
        },
    )


# ==============================================================================
# V2.0 ROUTES: MINIMALIST 3-STATE UI + 1-PHOTO ENROLL + PIN/QR + EVIDENCE PACK
# ==============================================================================

@app.route("/minimal")
def minimal_ui():
    return render_template("minimal.html")


@app.route("/evidence_v2/<path:filename>")
def serve_evidence_v2(filename: str):
    return send_from_directory(str(v2.evidence_dir), filename)


@app.route("/api/v2/state")
def api_v2_state():
    st = engine.get_status()
    return jsonify(
        {
            "ok": True,
            "model": v2.model_name,
            "vehicle_plate": v2.vehicle_plate,
            "three_state": v2.compute_three_state(st),
            "drivers": v2.list_drivers(),
            "alerts": v2.list_alerts(limit=15),
            "engine_status": st,
        }
    )


@app.route("/api/v2/enroll-photo", methods=["POST"])
def api_v2_enroll_photo():
    import cv2
    import numpy as np

    f = request.files.get("photo")
    name = str(request.form.get("name", "")).strip() or "Chủ xe"
    role = str(request.form.get("role", "OWNER")).strip().upper()
    pin = str(request.form.get("pin", "1234")).strip() or "1234"
    if f is None:
        return jsonify({"ok": False, "error": "Missing photo file."}), 400
    arr = np.frombuffer(f.read(), dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    ok, msg, drv = v2.enroll_one_photo(name, role, pin, bgr)
    if not ok:
        return jsonify({"ok": False, "error": msg}), 422
    return jsonify({"ok": True, "message": msg, "driver": drv})


@app.route("/api/v2/verify-code", methods=["POST"])
def api_v2_verify_code():
    data = request.get_json(force=True, silent=True) or {}
    drv = v2.verify_pin_or_qr(str(data.get("code", "")))
    if not drv:
        return jsonify({"ok": False, "error": "Invalid PIN or QR code."}), 401
    return jsonify({"ok": True, "driver": drv, "auth_method": "CODE_FALLBACK"})


@app.route("/api/v2/simulate-tamper", methods=["POST"])
def api_v2_simulate_tamper():
    alert = v2.create_emergency_evidence(event_type="CAMERA_TAMPERED", similarity=0.0)
    return jsonify({"ok": True, "alert": alert})


@app.route("/api/v2/alerts/<alert_id>/action", methods=["POST"])
def api_v2_alert_action(alert_id: str):
    data = request.get_json(force=True, silent=True) or {}
    res = v2.handle_owner_action(
        alert_id=alert_id,
        action=str(data.get("action", "")),
        driver_id=data.get("driver_id"),
        hours=int(data.get("hours", 2)),
    )
    if not res.get("ok"):
        return jsonify(res), 400
    return jsonify(res)


@app.route("/api/v2/alerts/<alert_id>/evidence-pack")
def api_v2_evidence_pack(alert_id: str):
    alert = v2.get_alert(alert_id)
    if not alert:
        return jsonify({"ok": False, "error": "Alert not found."}), 404
    return jsonify(
        {
            "evidence_pack_version": "2.0",
            "vehicle_plate": v2.vehicle_plate,
            "legal_hold": bool(alert["legal_hold"]),
            "integrity_sha256": alert["sha256_digest"],
            "alert": alert,
            "google_maps_url": f"https://maps.google.com/?q={alert['gps_lat']},{alert['gps_lng']}",
        }
    )


if __name__ == "__main__":
    engine.start()
    url = "http://127.0.0.1:5000/minimal"
    print("=" * 72)
    print("  FLEETFACE AI v2.0 — MOBILEFACENET INT8 + CSRT + 3-TIER EMERGENCY")
    print(f"  • Model AI     : {engine.model_label} ({engine.model_size_mb} MB)")
    print(f"  • Minimalist UI: {url}")
    print("  • Classic UI   : http://127.0.0.1:5000/")
    print("  • Nhan Ctrl+C de dung demo.")
    print("=" * 72)
    if os.environ.get("NO_BROWSER") != "1":
        Timer(1.2, lambda: webbrowser.open(url)).start()
    try:
        app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
    finally:
        engine.stop()
