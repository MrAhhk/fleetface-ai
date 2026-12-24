import os
import time

import cv2
import numpy as np

from core.engine import DriverMonitorEngine, EngineConfig

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    cams = DriverMonitorEngine.probe_cameras(max_index=4)
    cam_idx = cams[0]["index"] if cams else 0
    print(f"Using Camera #{cam_idx}. Hotkeys: [E] Dang ky tai xe | [C] Dong ca | [L] Bat/Tat Liveness | [Q] Thoat")

    engine = DriverMonitorEngine(demo_dir=DEMO_DIR, config=EngineConfig(camera_index=cam_idx))
    engine.start()

    win_name = "Demo MobileFaceNet (CNN) + CSRT Tracker (Laptop Cam)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 960, 540)

    try:
        while True:
            jpg = engine.get_latest_jpeg()
            if jpg is not None:
                arr = np.frombuffer(jpg, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is not None:
                    cv2.imshow(win_name, frame)
            else:
                time.sleep(0.02)

            key = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("e"), ord("E")):
                name = input("\nNhap ho ten tai xe can dang ky: ").strip()
                if name:
                    print(engine.start_enrollment(name, samples=5))
            elif key in (ord("c"), ord("C")):
                engine.checkout_shift()
                print("Da dong ca lai hien tai.")
            elif key in (ord("l"), ord("L")):
                cur = engine.config.liveness_enabled
                engine.update_config({"liveness_enabled": not cur})
                print(f"Liveness Detection: {'BAT' if not cur else 'TAT'}")
    finally:
        engine.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
