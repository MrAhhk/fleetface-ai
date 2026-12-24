from collections import deque
from typing import Dict, Tuple

import cv2
import numpy as np


class LightweightLivenessDetector:
    """
    PA 3: Lightweight Passive Anti-Spoofing / Liveness check for Edge CPU (Android Box / Laptop).
    Combines:
      1. High-frequency skin texture & sharpness (Laplacian variance)
      2. Screen glare / color-space naturalness (HSV + YCrCb specular/chroma cues)
      3. High-frequency FFT Moire pattern detector (detects phone/monitor pixel grid)
      4. Temporal micro-motion of 5 facial landmarks (real faces have subtle motion vs frozen photo)
    """

    def __init__(self, threshold: float = 0.45):
        self.threshold = threshold
        self._landmark_history: deque = deque(maxlen=8)

    def reset(self) -> None:
        self._landmark_history.clear()

    @staticmethod
    def detect_lighting_mode(frame_bgr: np.ndarray) -> str:
        """Auto-detect IR grayscale camera (night) vs RGB camera (day)."""
        b, g, r = cv2.split(frame_bgr)
        delta = float(
            np.mean(
                np.abs(r.astype(np.float32) - g.astype(np.float32))
                + np.abs(g.astype(np.float32) - b.astype(np.float32))
            )
        )
        return "IR_NIGHT" if delta < 8.0 else "RGB_DAY"

    @staticmethod
    def is_blackout(frame_bgr: np.ndarray) -> bool:
        """Detect lens cover / tamper blackout (mean < 12 & std < 8)."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        return float(gray.mean()) < 12.0 and float(gray.std()) < 8.0

    def evaluate(
        self, frame_bgr: np.ndarray, bbox: Tuple[int, int, int, int], landmarks: np.ndarray
    ) -> Tuple[bool, float, Dict[str, float]]:
        h_img, w_img = frame_bgr.shape[:2]
        x, y, w, h = [int(v) for v in bbox]
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w_img, x + w)
        y2 = min(h_img, y + h)

        if x2 - x1 < 30 or y2 - y1 < 30:
            return False, 0.0, {"texture": 0.0, "color": 0.0, "moire": 0.0, "motion": 0.0}

        roi = frame_bgr[y1:y2, x1:x2]
        roi_std = cv2.resize(roi, (112, 112), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(roi_std, cv2.COLOR_BGR2GRAY)

        # 1. Texture / Sharpness score (Laplacian variance)
        # Printed blurry photos or out-of-focus replays have very low variance;
        # extreme screen pixelation can spike unnaturally high.
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if lap_var < 18.0:
            texture_score = lap_var / 18.0 * 0.45
        elif lap_var <= 650.0:
            texture_score = min(1.0, 0.55 + (lap_var - 18.0) / 140.0 * 0.45)
        else:
            # Excessively harsh sharpening / pixel grid noise
            texture_score = max(0.35, 1.0 - (lap_var - 650.0) / 1500.0)

        # 2. Color-space skin & screen-glare analysis (HSV + YCrCb)
        hsv = cv2.cvtColor(roi_std, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(roi_std, cv2.COLOR_BGR2YCrCb)

        # Phone/laptop screens often create bright blown-out glare patches (V > 245, S < 25)
        glare_ratio = float(np.mean((hsv[:, :, 2] > 245) & (hsv[:, :, 1] < 28)))
        # Natural skin chroma spread in Cr/Cb
        cr_std = float(np.std(ycrcb[:, :, 1]))
        cb_std = float(np.std(ycrcb[:, :, 2]))
        chroma_richness = min(1.0, (cr_std + cb_std) / 16.0)
        color_score = max(0.0, min(1.0, chroma_richness * (1.0 - min(0.85, glare_ratio * 4.5))))

        # 3. FFT high-frequency ratio (detects strong Moire / screen subpixel patterns)
        f_shift = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
        mag = np.log1p(np.abs(f_shift))
        cy, cx = 56, 56
        yy, xx = np.ogrid[:112, :112]
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        high_band = float(np.mean(mag[(dist >= 32) & (dist <= 52)]))
        mid_band = float(np.mean(mag[(dist >= 8) & (dist < 32)])) + 1e-6
        hf_ratio = high_band / mid_band
        # Natural faces have moderate hf_ratio (~0.55-0.82); screen moire pushes it higher
        if hf_ratio > 0.88:
            moire_score = max(0.15, 1.0 - (hf_ratio - 0.88) * 3.5)
        else:
            moire_score = 0.90

        # 4. Temporal landmark relative geometry (subtle real-face expression/head micro-motion)
        motion_score = 0.72  # neutral default on first frames
        if landmarks is not None and len(landmarks) >= 10:
            pts = np.asarray(landmarks[:10], dtype=np.float32).reshape(5, 2)
            # Normalize relative to bbox so shifting a held photo doesn't fool pure translation
            norm_pts = np.column_stack(
                ((pts[:, 0] - x1) / max(1.0, float(x2 - x1)), (pts[:, 1] - y1) / max(1.0, float(y2 - y1)))
            )
            self._landmark_history.append(norm_pts)
            if len(self._landmark_history) >= 3:
                arr = np.stack(list(self._landmark_history), axis=0)
                rel_std = float(np.mean(np.std(arr, axis=0)))
                # Real living face has tiny non-zero relative landmark motion (0.004..0.04)
                if rel_std < 0.0025:
                    motion_score = 0.35
                elif rel_std <= 0.06:
                    motion_score = min(1.0, 0.65 + rel_std * 10.0)
                else:
                    motion_score = 0.75

        lighting_mode = self.detect_lighting_mode(frame_bgr)
        if lighting_mode == "IR_NIGHT":
            # IR grayscale fix: bypass RGB color_score (0 on grayscale) and rely on texture + moire + motion
            final_score = (
                0.45 * texture_score
                + 0.25 * moire_score
                + 0.30 * motion_score
            )
        else:
            final_score = (
                0.35 * texture_score
                + 0.30 * color_score
                + 0.20 * moire_score
                + 0.15 * motion_score
            )
        final_score = float(max(0.0, min(1.0, final_score)))
        is_live = final_score >= self.threshold

        details = {
            "texture": round(texture_score, 3),
            "color": round(color_score, 3),
            "moire": round(moire_score, 3),
            "motion": round(motion_score, 3),
            "lap_var": round(lap_var, 1),
            "lighting_mode": lighting_mode,
        }
        return is_live, round(final_score, 3), details
