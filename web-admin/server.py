import json
import os
import socket
import threading
import webbrowser
from threading import Timer
from typing import Any, Dict

from flask import Flask, jsonify, request, send_from_directory

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STORE_PATH = os.path.join(BASE_DIR, "cloud_store.json")
LOCK = threading.RLock()

app = Flask(__name__, static_folder=BASE_DIR)


def _default_store() -> Dict[str, Any]:
    return {
        "devices": {},
        "drivers": {},
        "shifts": {},
        "notifications": {},
        "commands": {},
        "settings": {
            "cosine_threshold": 0.40,
            "reverify_n": 45,
            "voting_k": 3,
            "cooldown_sec": 20,
            "max_shift_sec": 14400,
            "liveness_enabled": True,
            "liveness_threshold": 0.45,
        },
    }


def load_store() -> Dict[str, Any]:
    with LOCK:
        if not os.path.exists(STORE_PATH):
            data = _default_store()
            save_store(data)
            return data
        try:
            with open(STORE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return _default_store()


def save_store(data: Dict[str, Any]) -> None:
    with LOCK:
        tmp = STORE_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, STORE_PATH)


@app.after_request
def add_cors(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, PUT, POST, PATCH, DELETE, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    return resp


@app.route("/")
def serve_index():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/api/info")
def api_info():
    ip = get_lan_ip()
    return jsonify({
        "lan_ip": ip,
        "web_url": f"http://{ip}:8080",
        "cloud_url": f"http://{ip}:8080/cloud",
    })


@app.route("/<path:filename>")
def serve_static(filename: str):
    if filename.startswith("cloud/"):
        return handle_cloud_rest(filename[len("cloud/"):])
    return send_from_directory(BASE_DIR, filename)


@app.route("/cloud/<path:subpath>", methods=["GET", "PUT", "POST", "PATCH", "DELETE", "OPTIONS"])
def handle_cloud_rest(subpath: str):
    """Firebase Realtime Database REST-compatible local/LAN/tunnel relay endpoint."""
    if request.method == "OPTIONS":
        return ("", 204)

    clean = subpath.strip("/")
    if clean.endswith(".json"):
        clean = clean[:-5]
    parts = [p for p in clean.split("/") if p]

    with LOCK:
        store = load_store()

        if request.method == "GET":
            node: Any = store
            for p in parts:
                if isinstance(node, dict) and p in node:
                    node = node[p]
                else:
                    return jsonify(None)
            return jsonify(node)

        if request.method == "DELETE":
            if not parts:
                save_store(_default_store())
                return jsonify(None)
            parent = store
            for p in parts[:-1]:
                if not isinstance(parent, dict) or p not in parent:
                    return jsonify(None)
                parent = parent[p]
            if isinstance(parent, dict):
                parent.pop(parts[-1], None)
                save_store(store)
            return jsonify(None)

        payload = request.get_json(force=True, silent=True)
        if request.method in ("PUT", "PATCH"):
            if not parts:
                if isinstance(payload, dict):
                    save_store(payload)
                return jsonify(payload)
            parent = store
            for p in parts[:-1]:
                if p not in parent or not isinstance(parent[p], dict):
                    parent[p] = {}
                parent = parent[p]
            last = parts[-1]
            if request.method == "PATCH" and isinstance(parent.get(last), dict) and isinstance(payload, dict):
                parent[last].update(payload)
            else:
                parent[last] = payload
            save_store(store)
            return jsonify(payload)

        if request.method == "POST":
            import time
            key = f"ID-{int(time.time() * 1000)}"
            parent = store
            for p in parts:
                if p not in parent or not isinstance(parent[p], dict):
                    parent[p] = {}
                parent = parent[p]
            parent[key] = payload
            save_store(store)
            return jsonify({"name": key})

    return jsonify({"error": "Unsupported"}), 400


def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


if __name__ == "__main__":
    lan_ip = get_lan_ip()
    print("=" * 72)
    print("  TRANG WEB ĐIỀU HÀNH HỆ THỐNG GIÁM SÁT TÀI XẾ (FLEETFACE AI)")
    print(f"  • Web Điều hành (Máy tính): http://127.0.0.1:8080")
    print(f"  • URL Cloud Relay (LAN cho 2 APK test ngay): http://{lan_ip}:8080/cloud")
    print("  • Hoặc nhập URL Firebase Realtime Database Free trong tab Cấu hình Cloud!")
    print("=" * 72)
    if os.environ.get("NO_BROWSER") != "1":
        Timer(1.0, lambda: webbrowser.open("http://127.0.0.1:8080")).start()
    app.run(host="0.0.0.0", port=8080, debug=False, threaded=True)
