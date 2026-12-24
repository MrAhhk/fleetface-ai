import base64
import json
import os
import threading
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional


class FreeCloudSync:
    """
    Lightweight async client pushing Laptop Demo data to the same Free Cloud
    (Firebase Realtime Database Free Spark or Web Admin Relay /cloud).
    """

    def __init__(self, base_url: str = "", auth_token: str = "", device_id: str = "LAPTOP-DEMO", vehicle_plate: str = "DEMO-CAM"):
        self.base_url = base_url.strip().rstrip("/")
        self.auth_token = auth_token.strip()
        self.device_id = device_id
        self.vehicle_plate = vehicle_plate
        self.online = False

    def configure(self, base_url: str, auth_token: str = "") -> None:
        self.base_url = base_url.strip().rstrip("/")
        self.auth_token = auth_token.strip()

    def is_enabled(self) -> bool:
        return bool(self.base_url)

    def _build_url(self, path: str) -> str:
        clean = path.lstrip("/")
        q = f"?auth={urllib.parse.quote(self.auth_token)}" if self.auth_token else ""
        return f"{self.base_url}/{clean}.json{q}"

    def put_async(self, path: str, payload: Dict[str, Any]) -> None:
        if not self.is_enabled():
            return
        threading.Thread(target=self._put_sync, args=(path, payload), daemon=True).start()

    def _put_sync(self, path: str, payload: Dict[str, Any]) -> bool:
        try:
            url = self._build_url(path)
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json; charset=utf-8"},
                method="PUT",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                self.online = 200 <= resp.status < 300
                return self.online
        except Exception:
            self.online = False
            return False

    @staticmethod
    def file_to_b64_data_url(path: Optional[str]) -> str:
        if not path or not os.path.exists(path):
            return ""
        try:
            with open(path, "rb") as f:
                raw = f.read()
            return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")
        except Exception:
            return ""
