"""
Inauguration Dual-Biometric Gimmick: Palm Scan -> Facial Recognition -> Access Granted
======================================================================================
Flow:
1. Officiant shows an open palm to the camera.
2. Camera smoothly zooms in to the palm for a few seconds and runs the Step 1 Palm Biometric Scan.
3. Once the palm is verified, the camera smoothly pans & refocuses onto the officiant's face
   and runs Step 2 3D Facial & Retinal Recognition HUD.
4. Once both Palm + Face are verified -> "ACCESS GRANTED!!" banner flashes emerald green
   and triggers OBS Studio to switch to the "GimmickVideo" scene.

Direct OBS Streaming (built-in HTTP server on port 5050):
- Camera + HUD Live Stream : http://localhost:5050/camera  (or /video_feed)
- GimmickVideo HUD Overlay : http://localhost:5050/gimmick_hud

Live-Event Safety Hotkeys:
- [SPACE] : Manual Override (simulates palm/face lock if stage lighting is tricky)
- [ENTER] : Force jump to next stage (IDLE -> PALM_SCAN -> FACE_SCAN -> ACCESS GRANTED -> OBS)
- [R]     : Reset back to IDLE
- [F]     : Toggle Fullscreen
- [D]     : Toggle Debug status bar
- [Q/ESC] : Quit
"""

import math
import os
import random
import threading
import time
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from typing import List, Optional, Tuple
from urllib.parse import urlparse

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

try:
    import obsws_python as obs
    HAS_OBSWS = True
except ImportError:
    HAS_OBSWS = False


# ==============================================================================
# CONFIGURATION
# ==============================================================================
@dataclass
class Config:
    # Camera settings
    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    mirror_camera: bool = False
    start_fullscreen: bool = False

    # Stage Durations (Seconds)
    palm_stage_seconds: float = 4.2         # Step 1: Zoom to palm + Palm biometric scan
    face_stage_seconds: float = 4.5         # Step 2: Pan to face + 3D Facial recognition scan
    post_auth_obs_delay: float = 1.8        # Hold "ACCESS GRANTED!!" before switching OBS scene
    tracking_grace_seconds: float = 1.0     # Grace window for brief tracking dropouts

    # Zoom & Smoothing factors
    palm_zoom: float = 2.30                 # Zoom level when locked onto the palm
    face_zoom: float = 1.85                 # Zoom level when locked onto the face
    zoom_smoothing: float = 0.09            # Camera zoom interpolation speed
    pan_smoothing: float = 0.12             # Camera pan interpolation speed

    # Event & Officiant Customization
    event_title: str = "DUAL-BIOMETRIC INAUGURATION SYSTEM v5.0"
    officiant_title: str = "KEYNOTE OFFICIANT"
    require_raised_hand: bool = True
    min_extended_fingers: int = 4

    # OBS WebSocket v5 Settings
    obs_enabled: bool = True
    obs_host: str = "localhost"
    obs_port: int = 4455
    obs_password: str = ""
    obs_target_scene: str = "GimmickVideo"

    # Direct OBS Video Stream Server
    stream_server_enabled: bool = True
    stream_host: str = "127.0.0.1"
    stream_port: int = 5050
    jpeg_quality: int = 85

    # Model & Overlay Paths
    base_dir: str = os.path.dirname(os.path.abspath(__file__))
    hand_model_path: str = os.path.join(base_dir, "hand_landmarker.task")
    face_model_path: str = os.path.join(base_dir, "face_landmarker.task")
    gimmick_hud_html_path: str = os.path.join(base_dir, "gimmick_hud_overlay.html")


CONFIG = Config()

# Hand skeleton connections (21 landmarks)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]
PALM_INDICES = [0, 1, 5, 9, 13, 17]

# Key 3D Face Mesh contour polylines (from MediaPipe 478-landmark topology)
FACE_OVAL_INDICES = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10
]
LEFT_EYE_INDICES = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7, 33]
RIGHT_EYE_INDICES = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382, 362]
LEFT_EYEBROW_INDICES = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
RIGHT_EYEBROW_INDICES = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
NOSE_BRIDGE_INDICES = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2]
LIPS_OUTER_INDICES = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61]

# Tech wireframe links across forehead, cheekbones, and chin for sci-fi mesh look
FACE_TECH_LINKS = [
    (10, 151), (151, 9), (9, 168),
    (103, 151), (332, 151),
    (33, 50), (50, 205), (205, 61),
    (263, 280), (280, 425), (425, 291),
    (133, 168), (362, 168),
    (4, 50), (4, 280),
    (61, 152), (291, 152),
    (234, 50), (454, 280),
    (172, 152), (397, 152),
]


# ==============================================================================
# OBS CONTROLLER
# ==============================================================================
class OBSController:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.client = None
        self.connected = False
        if cfg.obs_enabled:
            self.connect()

    def connect(self) -> bool:
        if not HAS_OBSWS:
            print("[OBS] Warning: obsws-python not installed. Running in visual simulation mode.")
            return False
        try:
            self.client = obs.ReqClient(
                host=self.cfg.obs_host,
                port=self.cfg.obs_port,
                password=self.cfg.obs_password,
                timeout=3,
            )
            self.connected = True
            print(f"[OBS] Connected to OBS WebSocket at {self.cfg.obs_host}:{self.cfg.obs_port}")
            return True
        except Exception as exc:
            self.connected = False
            print(f"[OBS] Not connected ({exc}). Will retry on scene switch or run in simulation mode.")
            return False

    def switch_to_gimmick_scene(self) -> bool:
        if not self.cfg.obs_enabled:
            return False
        if not self.connected:
            self.connect()
        if self.connected and self.client is not None:
            try:
                self.client.set_current_program_scene(self.cfg.obs_target_scene)
                print(f"[OBS] >>> Switched OBS Program Scene to '{self.cfg.obs_target_scene}' <<<")
                return True
            except Exception as exc:
                print(f"[OBS] Failed to switch scene to '{self.cfg.obs_target_scene}': {exc}")
                return False
        else:
            print(f"[OBS-SIM] >>> Would switch OBS scene to '{self.cfg.obs_target_scene}' now! <<<")
            return False


# ==============================================================================
# DIRECT OBS VIDEO & HUD STREAM SERVER (MJPEG + HTML OVERLAY)
# ==============================================================================
class _ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class OBSStreamServer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._latest_jpeg: Optional[bytes] = None
        self._frame_seq: int = 0
        self._server: Optional[_ThreadedHTTPServer] = None
        self._running = False

    def update_frame(self, bgr_frame: np.ndarray) -> None:
        if not self._running:
            return
        ok, buf = cv2.imencode(
            ".jpg", bgr_frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.cfg.jpeg_quality]
        )
        if not ok:
            return
        jpeg_bytes = buf.tobytes()
        with self._cond:
            self._latest_jpeg = jpeg_bytes
            self._frame_seq += 1
            self._cond.notify_all()

    def get_next_frame(self, last_seq: int) -> Tuple[Optional[bytes], int]:
        with self._cond:
            if self._frame_seq == last_seq:
                self._cond.wait(timeout=0.5)
            return self._latest_jpeg, self._frame_seq

    def start(self) -> None:
        if not self.cfg.stream_server_enabled:
            return
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                parsed = urlparse(self.path)
                route = parsed.path.rstrip("/") or "/"

                if route in ("/", "/camera"):
                    html = (
                        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
                        "<style>*{margin:0;padding:0;overflow:hidden;background:#000;}"
                        "img{width:100vw;height:100vh;object-fit:contain;display:block;}</style>"
                        "</head><body><img src='/video_feed' /></body></html>"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)

                elif route == "/video_feed":
                    self.send_response(200)
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    seq = -1
                    try:
                        while outer._running:
                            jpg, seq = outer.get_next_frame(seq)
                            if jpg is None:
                                continue
                            self.wfile.write(b"--frame\r\n")
                            self.wfile.write(b"Content-Type: image/jpeg\r\n")
                            self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n")
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass

                elif route == "/gimmick_hud":
                    if os.path.exists(outer.cfg.gimmick_hud_html_path):
                        with open(outer.cfg.gimmick_hud_html_path, "rb") as f:
                            data = f.read()
                        self.send_response(200)
                        self.send_header("Content-Type", "text/html; charset=utf-8")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                    else:
                        self.send_error(404, "gimmick_hud_overlay.html not found")
                else:
                    self.send_error(404, "Not Found")

        try:
            self._server = _ThreadedHTTPServer((self.cfg.stream_host, self.cfg.stream_port), Handler)
            self._running = True
            threading.Thread(target=self._server.serve_forever, daemon=True).start()
            print(f"[STREAM] Direct OBS Camera Stream : http://localhost:{self.cfg.stream_port}/camera")
            print(f"[STREAM] Direct MJPEG Video Feed  : http://localhost:{self.cfg.stream_port}/video_feed")
            print(f"[STREAM] GimmickVideo HUD Overlay : http://localhost:{self.cfg.stream_port}/gimmick_hud")
        except Exception as exc:
            print(f"[STREAM] Could not start HTTP stream server on port {self.cfg.stream_port}: {exc}")

    def stop(self) -> None:
        self._running = False
        if self._server is not None:
            try:
                self._server.shutdown()
            except Exception:
                pass


# ==============================================================================
# GEOMETRY & DETECTION HELPERS
# ==============================================================================
def ensure_models_exist(cfg: Config) -> None:
    models = [
        (
            cfg.hand_model_path,
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        ),
        (
            cfg.face_model_path,
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        ),
    ]
    for path, url in models:
        if not os.path.exists(path):
            print(f"[INIT] Downloading {os.path.basename(path)}...")
            urllib.request.urlretrieve(url, path)
            print(f"[INIT] Downloaded {os.path.basename(path)}.")


def is_open_raised_palm(landmarks, min_fingers: int = 4) -> bool:
    wrist = landmarks[0]
    middle_mcp = landmarks[9]
    if middle_mcp.y >= wrist.y:
        return False

    palm_size = math.hypot(middle_mcp.x - wrist.x, middle_mcp.y - wrist.y)
    if palm_size < 0.04:
        return False

    extended = 0
    thumb_tip_dist = math.hypot(landmarks[4].x - landmarks[17].x, landmarks[4].y - landmarks[17].y)
    thumb_mcp_dist = math.hypot(landmarks[2].x - landmarks[17].x, landmarks[2].y - landmarks[17].y)
    if thumb_tip_dist > thumb_mcp_dist * 1.15:
        extended += 1

    for tip_idx, pip_idx in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        if landmarks[tip_idx].y < landmarks[pip_idx].y:
            extended += 1

    return extended >= min_fingers


def compute_palm_center_and_radius(landmarks, frame_w: int, frame_h: int) -> Tuple[float, float, float]:
    xs = [landmarks[i].x * frame_w for i in PALM_INDICES]
    ys = [landmarks[i].y * frame_h for i in PALM_INDICES]
    cx = sum(xs) / len(xs)
    cy = sum(ys) / len(ys)
    dists = [math.hypot(x - cx, y - cy) for x, y in zip(xs, ys)]
    radius = max(48.0, sum(dists) / len(dists) * 1.45)
    return cx, cy, radius


def compute_face_center_and_radius(face_landmarks, frame_w: int, frame_h: int) -> Tuple[float, float, float]:
    xs = [face_landmarks[i].x * frame_w for i in FACE_OVAL_INDICES]
    ys = [face_landmarks[i].y * frame_h for i in FACE_OVAL_INDICES]
    cx = (min(xs) + max(xs)) / 2.0
    cy = (min(ys) + max(ys)) / 2.0
    radius = max(65.0, max(max(xs) - min(xs), max(ys) - min(ys)) * 0.56)
    return cx, cy, radius


def apply_digital_zoom(
    frame: np.ndarray, center_x: float, center_y: float, zoom: float
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    h, w = frame.shape[:2]
    if zoom <= 1.001:
        return frame.copy(), (0, 0, w, h)

    crop_w = int(round(w / zoom))
    crop_h = int(round(h / zoom))
    x1 = max(0, min(w - crop_w, int(round(center_x - crop_w / 2))))
    y1 = max(0, min(h - crop_h, int(round(center_y - crop_h / 2))))

    cropped = frame[y1 : y1 + crop_h, x1 : x1 + crop_w]
    zoomed = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    return zoomed, (x1, y1, crop_w, crop_h)


def raw_to_zoomed_pt(
    raw_x: float, raw_y: float, crop_rect: Tuple[int, int, int, int], out_w: int, out_h: int
) -> Tuple[int, int]:
    x1, y1, cw, ch = crop_rect
    zx = int(round((raw_x - x1) * (out_w / cw)))
    zy = int(round((raw_y - y1) * (out_h / ch)))
    return zx, zy


# ==============================================================================
# HUD DRAWING ROUTINES (PALM HUD + FACIAL RECOGNITION HUD)
# ==============================================================================
def draw_corner_brackets(
    img: np.ndarray, cx: int, cy: int, half_size: int, length: int, color: Tuple[int, int, int], thickness: int = 2
) -> None:
    x1, y1 = cx - half_size, cy - half_size
    x2, y2 = cx + half_size, cy + half_size
    cv2.line(img, (x1, y1), (x1 + length, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + length), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2 - length, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + length), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1 + length, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - length), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2 - length, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - length), color, thickness, cv2.LINE_AA)


def draw_dual_status_header(
    overlay: np.ndarray,
    w: int,
    h: int,
    palm_done: bool,
    face_done: bool,
    primary_color: Tuple[int, int, int],
) -> None:
    dark_bg = (22, 18, 10)
    cv2.rectangle(overlay, (0, 0), (w, 86), dark_bg, -1)
    cv2.rectangle(overlay, (0, h - 110), (w, h), dark_bg, -1)

    cv2.putText(
        overlay,
        CONFIG.event_title,
        (32, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        primary_color,
        2,
        cv2.LINE_AA,
    )

    # Top-right Dual Step Checklist Pill Badges
    green = (110, 255, 80)
    cyan = (255, 240, 0)
    gray = (130, 130, 130)

    p_col = green if palm_done else cyan
    f_col = green if face_done else (cyan if palm_done else gray)

    p_txt = "[OK] STEP 1: PALM BIOMETRIC" if palm_done else "[..] STEP 1: PALM BIOMETRIC"
    f_txt = "[OK] STEP 2: FACE RECOGNITION" if face_done else "[..] STEP 2: FACE RECOGNITION"

    cv2.putText(overlay, p_txt, (w - 640, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.54, p_col, 2, cv2.LINE_AA)
    cv2.putText(overlay, f_txt, (w - 320, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.54, f_col, 2, cv2.LINE_AA)

    cv2.putText(
        overlay,
        "2-FACTOR CEREMONIAL VERIFICATION: PALM GEOMETRY + 3D FACIAL TOPOLOGY",
        (32, 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )


def draw_bottom_progress_bar(
    overlay: np.ndarray,
    w: int,
    h: int,
    stage_label: str,
    progress: float,
    color: Tuple[int, int, int],
) -> None:
    bar_w = int(w * 0.58)
    bar_h = 24
    bar_x = (w - bar_w) // 2
    bar_y = h - 62

    text_size, _ = cv2.getTextSize(stage_label, cv2.FONT_HERSHEY_SIMPLEX, 0.64, 2)
    cv2.putText(
        overlay,
        stage_label,
        ((w - text_size[0]) // 2, bar_y - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.64,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), color, 2)
    fill_w = int((bar_w - 6) * max(0.0, min(1.0, progress)))
    if fill_w > 0:
        cv2.rectangle(
            overlay,
            (bar_x + 3, bar_y + 3),
            (bar_x + 3 + fill_w, bar_y + bar_h - 3),
            color,
            -1,
        )


def draw_palm_scan_hud(
    canvas: np.ndarray,
    palm_pt: Tuple[int, int],
    palm_radius: int,
    zoomed_hand_landmarks: Optional[List[Tuple[int, int]]],
    progress: float,
    current_zoom: float,
    now: float,
) -> None:
    """Step 1 HUD: Zooming in & scanning the officiant's palm."""
    overlay = canvas.copy()
    h, w = canvas.shape[:2]
    px, py = palm_pt

    cyan = (255, 240, 0)
    amber = (0, 195, 255)
    white = (255, 255, 255)

    draw_dual_status_header(overlay, w, h, palm_done=False, face_done=False, primary_color=cyan)

    # Hand skeleton wireframe
    if zoomed_hand_landmarks and len(zoomed_hand_landmarks) == 21:
        for i, j in HAND_CONNECTIONS:
            cv2.line(overlay, zoomed_hand_landmarks[i], zoomed_hand_landmarks[j], cyan, 2, cv2.LINE_AA)
        for idx, pt in enumerate(zoomed_hand_landmarks):
            r = 7 if idx in (0, 4, 8, 12, 16, 20) else 5
            cv2.circle(overlay, pt, r, amber, -1, cv2.LINE_AA)
            cv2.circle(overlay, pt, r + 4, cyan, 1, cv2.LINE_AA)

    # Concentric rotating rings around palm
    r1 = int(palm_radius * 1.15)
    r2 = int(palm_radius * 1.48)
    rot1 = (now * 80.0) % 360.0
    rot2 = (-now * 55.0) % 360.0

    for a in range(0, 360, 90):
        cv2.ellipse(overlay, (px, py), (r1, r1), rot1, a, a + 62, cyan, 2, cv2.LINE_AA)
    for a in range(0, 360, 120):
        cv2.ellipse(overlay, (px, py), (r2, r2), rot2, a, a + 82, amber, 3, cv2.LINE_AA)

    cv2.ellipse(overlay, (px, py), (r2 + 12, r2 + 12), -90, 0, int(360 * progress), cyan, 4, cv2.LINE_AA)

    # Laser scanline sweeping across palm
    sweep = math.sin(now * 4.8)
    scan_y = int(py + sweep * r2)
    cv2.line(overlay, (max(20, px - r2), scan_y), (min(w - 20, px + r2), scan_y), (180, 255, 255), 3, cv2.LINE_AA)

    draw_corner_brackets(overlay, px, py, int(r2 * 1.18), 34, amber, 2)

    # Side telemetry box
    panel_x = min(w - 360, px + r2 + 35) if px < w * 0.58 else max(30, px - r2 - 355)
    panel_y = max(110, min(h - 260, py - 80))
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + 325, panel_y + 135), (28, 22, 10), -1)
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + 325, panel_y + 135), cyan, 2)

    lines = [
        "STEP 1/2 : PALM BIOMETRIC LOCK",
        f"OPTICAL ZOOM : {current_zoom:.2f}x",
        f"DERMAL MATCH : {min(99.9, 65.0 + progress * 34.9):05.2f}%",
        f"PALM STATUS  : SCANNING ({int(progress * 100):02d}%)",
    ]
    for i, text in enumerate(lines):
        cv2.putText(
            overlay,
            text,
            (panel_x + 14, panel_y + 28 + i * 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            white if i == 0 else (cyan if i == 3 else amber),
            2 if i in (0, 3) else 1,
            cv2.LINE_AA,
        )

    stage_label = f"STEP 1/2 : ZOOMING & SCANNING PALM BIOMETRICS ({int(progress * 100)}%)"
    draw_bottom_progress_bar(overlay, w, h, stage_label, progress, cyan)

    cv2.addWeighted(overlay, 0.86, canvas, 0.14, 0, canvas)


def draw_polyline_from_indices(
    img: np.ndarray,
    pts: List[Tuple[int, int]],
    indices: List[int],
    color: Tuple[int, int, int],
    thickness: int = 1,
) -> None:
    for i in range(len(indices) - 1):
        idx1, idx2 = indices[i], indices[i + 1]
        if idx1 < len(pts) and idx2 < len(pts):
            cv2.line(img, pts[idx1], pts[idx2], color, thickness, cv2.LINE_AA)


def draw_face_recognition_hud(
    canvas: np.ndarray,
    face_pt: Tuple[int, int],
    face_radius: int,
    zoomed_face_landmarks: Optional[List[Tuple[int, int]]],
    progress: float,
    now: float,
    is_authorized: bool = False,
) -> None:
    """Step 2 HUD: 3D Facial & Retinal Recognition HUD + Final ACCESS GRANTED state."""
    overlay = canvas.copy()
    h, w = canvas.shape[:2]
    fx, fy = face_pt

    primary = (110, 255, 80) if is_authorized else (255, 240, 0)     # Emerald Green or Neon Cyan
    secondary = (80, 225, 50) if is_authorized else (0, 195, 255)    # Green or Amber/Gold
    white = (255, 255, 255)

    draw_dual_status_header(
        overlay, w, h, palm_done=True, face_done=is_authorized, primary_color=primary
    )

    # 1. Draw 3D Facial Mesh Contours & Retinal Locks if face landmarks available
    if zoomed_face_landmarks and len(zoomed_face_landmarks) >= 468:
        # Geometric tech links across face
        for i1, i2 in FACE_TECH_LINKS:
            cv2.line(
                overlay,
                zoomed_face_landmarks[i1],
                zoomed_face_landmarks[i2],
                primary,
                1,
                cv2.LINE_AA,
            )

        # Facial feature contours
        draw_polyline_from_indices(overlay, zoomed_face_landmarks, FACE_OVAL_INDICES, primary, 2)
        draw_polyline_from_indices(overlay, zoomed_face_landmarks, LEFT_EYEBROW_INDICES, secondary, 2)
        draw_polyline_from_indices(overlay, zoomed_face_landmarks, RIGHT_EYEBROW_INDICES, secondary, 2)
        draw_polyline_from_indices(overlay, zoomed_face_landmarks, LEFT_EYE_INDICES, primary, 1)
        draw_polyline_from_indices(overlay, zoomed_face_landmarks, RIGHT_EYE_INDICES, primary, 1)
        draw_polyline_from_indices(overlay, zoomed_face_landmarks, NOSE_BRIDGE_INDICES, secondary, 2)
        draw_polyline_from_indices(overlay, zoomed_face_landmarks, LIPS_OUTER_INDICES, primary, 1)

        # Glowing nodal points on key facial landmarks
        key_nodes = [10, 152, 234, 454, 4, 168, 61, 291, 50, 280, 172, 397]
        for idx in key_nodes:
            cv2.circle(overlay, zoomed_face_landmarks[idx], 4, secondary, -1, cv2.LINE_AA)
            cv2.circle(overlay, zoomed_face_landmarks[idx], 7, primary, 1, cv2.LINE_AA)

        # Retinal / Iris Lock Crosshairs (landmarks 468 & 473 are iris centers in 478-pt model)
        left_iris = (
            zoomed_face_landmarks[468]
            if len(zoomed_face_landmarks) > 468
            else zoomed_face_landmarks[33]
        )
        right_iris = (
            zoomed_face_landmarks[473]
            if len(zoomed_face_landmarks) > 473
            else zoomed_face_landmarks[263]
        )
        for ex, ey in (left_iris, right_iris):
            cv2.circle(overlay, (ex, ey), 16, secondary, 1, cv2.LINE_AA)
            cv2.circle(overlay, (ex, ey), 4, primary, -1, cv2.LINE_AA)
            cv2.line(overlay, (ex - 22, ey), (ex - 10, ey), primary, 1, cv2.LINE_AA)
            cv2.line(overlay, (ex + 10, ey), (ex + 22, ey), primary, 1, cv2.LINE_AA)
            cv2.line(overlay, (ex, ey - 22), (ex, ey - 10), primary, 1, cv2.LINE_AA)
            cv2.line(overlay, (ex, ey + 10), (ex, ey + 22), primary, 1, cv2.LINE_AA)

    # 2. Rotating Biometric Reticle & Framing Box around Face
    r1 = int(face_radius * 1.18)
    r2 = int(face_radius * 1.42)
    rot1 = (now * 60.0) % 360.0
    rot2 = (-now * 40.0) % 360.0

    for a in range(0, 360, 90):
        cv2.ellipse(overlay, (fx, fy), (r1, r1), rot1, a, a + 58, primary, 2, cv2.LINE_AA)
    for a in range(0, 360, 120):
        cv2.ellipse(overlay, (fx, fy), (r2, r2), rot2, a, a + 75, secondary, 2, cv2.LINE_AA)

    # Progress ring around face
    cv2.ellipse(
        overlay,
        (fx, fy),
        (r2 + 10, r2 + 10),
        -90,
        0,
        int(360 * progress),
        primary,
        4,
        cv2.LINE_AA,
    )

    draw_corner_brackets(overlay, fx, fy, int(r2 * 1.12), 40, secondary, 2)

    # 3. Laser Facial Scanline Sweeping Vertically Across Face
    if not is_authorized:
        sweep = math.sin(now * 4.0)
        scan_y = int(fy + sweep * r1)
        cv2.line(
            overlay,
            (max(20, fx - r2), scan_y),
            (min(w - 20, fx + r2), scan_y),
            (180, 255, 255),
            3,
            cv2.LINE_AA,
        )
        cv2.line(
            overlay,
            (max(20, fx - r2), scan_y - 5),
            (min(w - 20, fx + r2), scan_y - 5),
            primary,
            1,
            cv2.LINE_AA,
        )

    # 4. Side Telemetry Panel Next to Face
    panel_x = min(w - 375, fx + r2 + 30) if fx < w * 0.56 else max(25, fx - r2 - 365)
    panel_y = max(105, min(h - 285, fy - 95))

    anchor_x = fx + int(r2 * (1 if panel_x > fx else -1))
    cv2.line(overlay, (anchor_x, fy), (panel_x, panel_y + 24), primary, 2, cv2.LINE_AA)
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + 345, panel_y + 175), (26, 20, 10), -1)
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + 345, panel_y + 175), primary, 2)

    rng = random.Random(int(now * 10))
    face_hash = f"0x{rng.getrandbits(32):08X}"
    face_match = min(99.95, 74.0 + progress * 25.95)

    lines = [
        f"IDENTITY : {CONFIG.officiant_title}",
        "FACTOR 1 : PALM BIOMETRIC [VERIFIED]",
        "FACTOR 2 : 3D FACIAL + RETINAL MESH",
        f"FACE KEY : {face_hash}",
        f"MATCH    : {face_match:05.2f}%",
        "CLEARANCE: ACCESS GRANTED" if is_authorized else f"SCANNING : {int(progress * 100):02d}%",
    ]
    for i, text in enumerate(lines):
        col = (
            white
            if i == 0
            else ((110, 255, 80) if i in (1, 5) and (i == 1 or is_authorized) else secondary)
        )
        cv2.putText(
            overlay,
            text,
            (panel_x + 14, panel_y + 26 + i * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            col,
            2 if i in (0, 5) else 1,
            cv2.LINE_AA,
        )

    # 5. Bottom Progress Bar
    if is_authorized:
        stage_label = "DUAL BIOMETRIC VERIFIED  //  ACCESS GRANTED!!"
    elif progress < 0.45:
        stage_label = f"STEP 2/2 : MAPPING 3D FACIAL TOPOLOGY & IRIS LOCK ({int(progress * 100)}%)"
    else:
        stage_label = f"STEP 2/2 : VERIFYING OFFICIANT FACIAL SIGNATURE ({int(progress * 100)}%)"

    draw_bottom_progress_bar(overlay, w, h, stage_label, progress, primary)

    # 6. Giant "ACCESS GRANTED!!" Ceremonial Banner
    if is_authorized:
        banner_w, banner_h = 720, 104
        bx = (w - banner_w) // 2
        by = int(h * 0.13)
        cv2.rectangle(overlay, (bx, by), (bx + banner_w, by + banner_h), (12, 48, 14), -1)
        cv2.rectangle(overlay, (bx, by), (bx + banner_w, by + banner_h), primary, 3)

        msg1 = "ACCESS GRANTED !!"
        msg2 = "PALM & FACIAL BIOMETRICS VERIFIED - LAUNCHING INAUGURATION"
        s1, _ = cv2.getTextSize(msg1, cv2.FONT_HERSHEY_SIMPLEX, 1.25, 3)
        s2, _ = cv2.getTextSize(msg2, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
        cv2.putText(
            overlay,
            msg1,
            ((w - s1[0]) // 2, by + 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.25,
            primary,
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            msg2,
            ((w - s2[0]) // 2, by + 84),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            white,
            2,
            cv2.LINE_AA,
        )

    cv2.addWeighted(overlay, 0.86, canvas, 0.14, 0, canvas)


# ==============================================================================
# MAIN DUAL-BIOMETRIC APPLICATION STATE MACHINE
# ==============================================================================
class DualBiometricInaugurationApp:
    STATE_IDLE = "IDLE"
    STATE_PALM_SCAN = "STEP1_PALM_SCAN"
    STATE_FACE_SCAN = "STEP2_FACE_SCAN"
    STATE_AUTHORIZED = "ACCESS_GRANTED"

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.obs = OBSController(cfg)
        self.stream_server = OBSStreamServer(cfg)

        self.state = self.STATE_IDLE
        self.state_start_time = time.monotonic()
        self.last_hand_seen_time = 0.0
        self.last_face_seen_time = 0.0
        self.obs_triggered = False

        # Smoothed camera zoom & focus center
        self.current_zoom = 1.0
        self.cam_cx = cfg.frame_width / 2.0
        self.cam_cy = cfg.frame_height / 2.0
        self.target_radius_raw = 95.0

        # Live event manual controls
        self.manual_override = False
        self.show_debug = True
        self.is_fullscreen = cfg.start_fullscreen

    def reset(self) -> None:
        print("[STATE] Resetting to IDLE (waiting for raised palm).")
        self.state = self.STATE_IDLE
        self.state_start_time = time.monotonic()
        self.obs_triggered = False
        self.manual_override = False

    def transition_to(self, new_state: str) -> None:
        print(f"[STATE] {self.state} -> {new_state}")
        self.state = new_state
        self.state_start_time = time.monotonic()

    def run(self) -> None:
        ensure_models_exist(self.cfg)
        self.stream_server.start()

        hand_options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=self.cfg.hand_model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.52,
            min_hand_presence_confidence=0.52,
            min_tracking_confidence=0.52,
        )

        face_options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=self.cfg.face_model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.50,
            min_face_presence_confidence=0.50,
            min_tracking_confidence=0.50,
        )

        cap = cv2.VideoCapture(self.cfg.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.cfg.camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.frame_height)

        window_name = "Dual-Biometric Inauguration Scanner (Palm -> Face -> Access Granted)"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, self.cfg.frame_width, self.cfg.frame_height)
        if self.is_fullscreen:
            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        print("\n=====================================================================")
        print(" DUAL-BIOMETRIC INAUGURATION GIMMICK (PALM -> FACE -> ACCESS GRANTED)")
        print("---------------------------------------------------------------------")
        print(" 1. Show open palm -> Camera zooms to palm & scans hand biometrics.")
        print(" 2. Camera pans to face -> Runs 3D Facial & Retinal recognition.")
        print(" 3. ACCESS GRANTED!! -> Triggers OBS scene: " + self.cfg.obs_target_scene)
        print("---------------------------------------------------------------------")
        print(" Controls: [SPACE] Manual Override | [ENTER] Force Next Step")
        print("           [F] Fullscreen | [R] Reset | [D] Debug | [Q] Quit")
        print("=====================================================================\n")

        start_monotonic = time.monotonic()

        with (
            mp_vision.HandLandmarker.create_from_options(hand_options) as hand_landmarker,
            mp_vision.FaceLandmarker.create_from_options(face_options) as face_landmarker,
        ):
            while True:
                ok, frame = cap.read()
                if not ok:
                    frame = np.zeros((self.cfg.frame_height, self.cfg.frame_width, 3), dtype=np.uint8)
                    cv2.putText(
                        frame,
                        "CAMERA SIGNAL LOST - CHECK USB/CAPTURE DEVICE",
                        (60, self.cfg.frame_height // 2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 0, 255),
                        2,
                    )
                elif self.cfg.mirror_camera:
                    frame = cv2.flip(frame, 1)

                now = time.monotonic()
                h, w = frame.shape[:2]
                timestamp_ms = max(1, int((now - start_monotonic) * 1000))

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                # Detect hand & face on full raw frame
                hand_res = hand_landmarker.detect_for_video(mp_image, timestamp_ms)
                face_res = face_landmarker.detect_for_video(mp_image, timestamp_ms)

                raw_hand = None
                hand_detected = False
                if hand_res.hand_landmarks:
                    cand = hand_res.hand_landmarks[0]
                    if not self.cfg.require_raised_hand or is_open_raised_palm(
                        cand, self.cfg.min_extended_fingers
                    ):
                        raw_hand = cand
                        hand_detected = True
                        self.last_hand_seen_time = now

                raw_face = None
                face_detected = False
                if face_res.face_landmarks:
                    raw_face = face_res.face_landmarks[0]
                    face_detected = True
                    self.last_face_seen_time = now

                if self.manual_override:
                    hand_detected = True
                    face_detected = True
                    self.last_hand_seen_time = now
                    self.last_face_seen_time = now

                hand_active = (now - self.last_hand_seen_time) <= self.cfg.tracking_grace_seconds
                face_active = (now - self.last_face_seen_time) <= (self.cfg.tracking_grace_seconds + 0.6)

                elapsed = now - self.state_start_time

                # --------------------------------------------------------------
                # STATE MACHINE & CAMERA ZOOM/PAN TARGETING
                # --------------------------------------------------------------
                if self.state == self.STATE_IDLE:
                    self.current_zoom += (1.0 - self.current_zoom) * self.cfg.zoom_smoothing
                    self.cam_cx += (w / 2.0 - self.cam_cx) * 0.08
                    self.cam_cy += (h / 2.0 - self.cam_cy) * 0.08

                    if hand_detected:
                        self.transition_to(self.STATE_PALM_SCAN)

                elif self.state == self.STATE_PALM_SCAN:
                    # Update camera focus to the palm center
                    if raw_hand is not None:
                        tx, ty, tr = compute_palm_center_and_radius(raw_hand, w, h)
                        self.cam_cx += (tx - self.cam_cx) * self.cfg.pan_smoothing
                        self.cam_cy += (ty - self.cam_cy) * self.cfg.pan_smoothing
                        self.target_radius_raw += (tr - self.target_radius_raw) * 0.15

                    progress = min(1.0, elapsed / self.cfg.palm_stage_seconds)

                    # If hand dropped early (before 55% progress), return to IDLE
                    if not hand_active and not self.manual_override and progress < 0.55:
                        self.transition_to(self.STATE_IDLE)
                    else:
                        desired_zoom = 1.0 + (self.cfg.palm_zoom - 1.0) * min(1.0, progress * 1.4)
                        self.current_zoom += (desired_zoom - self.current_zoom) * max(
                            self.cfg.zoom_smoothing, 0.12
                        )
                        if elapsed >= self.cfg.palm_stage_seconds:
                            self.transition_to(self.STATE_FACE_SCAN)

                elif self.state == self.STATE_FACE_SCAN:
                    # Smoothly pan camera from the palm over to the officiant's face!
                    if raw_face is not None:
                        fx, fy, fr = compute_face_center_and_radius(raw_face, w, h)
                        self.cam_cx += (fx - self.cam_cx) * self.cfg.pan_smoothing
                        self.cam_cy += (fy - self.cam_cy) * self.cfg.pan_smoothing
                        self.target_radius_raw += (fr - self.target_radius_raw) * 0.15
                    else:
                        # Gently drift toward upper-middle where the face usually is
                        self.cam_cx += (w * 0.5 - self.cam_cx) * 0.06
                        self.cam_cy += (h * 0.42 - self.cam_cy) * 0.06

                    self.current_zoom += (self.cfg.face_zoom - self.current_zoom) * self.cfg.zoom_smoothing

                    # Wait briefly if face not yet in view unless manual override or timeout
                    if not face_active and elapsed < 1.2:
                        self.state_start_time = now - 0.25  # Hold scan at ~5% until face is seen

                    if elapsed >= self.cfg.face_stage_seconds:
                        self.transition_to(self.STATE_AUTHORIZED)

                elif self.state == self.STATE_AUTHORIZED:
                    if raw_face is not None:
                        fx, fy, fr = compute_face_center_and_radius(raw_face, w, h)
                        self.cam_cx += (fx - self.cam_cx) * self.cfg.pan_smoothing
                        self.cam_cy += (fy - self.cam_cy) * self.cfg.pan_smoothing
                        self.target_radius_raw += (fr - self.target_radius_raw) * 0.15

                    self.current_zoom += (self.cfg.face_zoom - self.current_zoom) * self.cfg.zoom_smoothing

                    if not self.obs_triggered and elapsed >= self.cfg.post_auth_obs_delay:
                        self.obs_triggered = True
                        self.obs.switch_to_gimmick_scene()

                # --------------------------------------------------------------
                # RENDER DIGITAL ZOOM & STAGE HUD OVERLAYS
                # --------------------------------------------------------------
                display_frame, crop_rect = apply_digital_zoom(
                    frame, self.cam_cx, self.cam_cy, self.current_zoom
                )

                focus_zoomed_pt = raw_to_zoomed_pt(self.cam_cx, self.cam_cy, crop_rect, w, h)
                focus_zoomed_radius = int(self.target_radius_raw * self.current_zoom)

                if self.state == self.STATE_IDLE:
                    # Subtle standby indicator in top-left
                    cv2.putText(
                        display_frame,
                        "STANDBY // SHOW PALM TO START DUAL-BIOMETRIC AUTHORIZATION",
                        (32, 42),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.62,
                        (255, 240, 0),
                        2,
                        cv2.LINE_AA,
                    )

                elif self.state == self.STATE_PALM_SCAN:
                    progress = min(1.0, (now - self.state_start_time) / self.cfg.palm_stage_seconds)
                    zoomed_hand = None
                    if raw_hand is not None:
                        zoomed_hand = [
                            raw_to_zoomed_pt(lm.x * w, lm.y * h, crop_rect, w, h) for lm in raw_hand
                        ]
                    draw_palm_scan_hud(
                        display_frame,
                        focus_zoomed_pt,
                        focus_zoomed_radius,
                        zoomed_hand,
                        progress,
                        self.current_zoom,
                        now,
                    )

                elif self.state == self.STATE_FACE_SCAN:
                    progress = min(1.0, (now - self.state_start_time) / self.cfg.face_stage_seconds)
                    zoomed_face = None
                    if raw_face is not None:
                        zoomed_face = [
                            raw_to_zoomed_pt(lm.x * w, lm.y * h, crop_rect, w, h) for lm in raw_face
                        ]
                    draw_face_recognition_hud(
                        display_frame,
                        focus_zoomed_pt,
                        focus_zoomed_radius,
                        zoomed_face,
                        progress,
                        now,
                        is_authorized=False,
                    )

                elif self.state == self.STATE_AUTHORIZED:
                    zoomed_face = None
                    if raw_face is not None:
                        zoomed_face = [
                            raw_to_zoomed_pt(lm.x * w, lm.y * h, crop_rect, w, h) for lm in raw_face
                        ]
                    draw_face_recognition_hud(
                        display_frame,
                        focus_zoomed_pt,
                        focus_zoomed_radius,
                        zoomed_face,
                        1.0,
                        now,
                        is_authorized=True,
                    )

                # Stream clean broadcast frame directly to OBS
                self.stream_server.update_frame(display_frame)

                # Local operator debug bar (press 'D' to hide)
                if self.show_debug:
                    obs_status = "OBS:CONNECTED" if self.obs.connected else "OBS:SIM/OFFLINE"
                    override_str = " | OVERRIDE:ON" if self.manual_override else ""
                    status_line = (
                        f"[{self.state}] Zoom:{self.current_zoom:.2f}x | {obs_status}{override_str} "
                        f"| [SPACE] Override [ENTER] Next [F] Fullscreen [R] Reset [D] Hide Debug"
                    )
                    cv2.putText(
                        display_frame,
                        status_line,
                        (16, h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (180, 180, 180),
                        1,
                        cv2.LINE_AA,
                    )

                cv2.imshow(window_name, display_frame)

                # --------------------------------------------------------------
                # KEYBOARD CONTROLS
                # --------------------------------------------------------------
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                elif key in (ord("r"), ord("R")):
                    self.reset()
                elif key in (ord("d"), ord("D")):
                    self.show_debug = not self.show_debug
                elif key in (ord("f"), ord("F")):
                    self.is_fullscreen = not self.is_fullscreen
                    prop = cv2.WINDOW_FULLSCREEN if self.is_fullscreen else cv2.WINDOW_NORMAL
                    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, prop)
                elif key == ord(" "):
                    self.manual_override = not self.manual_override
                    print(f"[CONTROL] Manual override: {self.manual_override}")
                    if self.manual_override and self.state == self.STATE_IDLE:
                        self.transition_to(self.STATE_PALM_SCAN)
                elif key == 13:  # ENTER key: force jump to next stage
                    self.manual_override = True
                    if self.state == self.STATE_IDLE:
                        self.transition_to(self.STATE_PALM_SCAN)
                    elif self.state == self.STATE_PALM_SCAN:
                        self.transition_to(self.STATE_FACE_SCAN)
                    elif self.state == self.STATE_FACE_SCAN:
                        self.transition_to(self.STATE_AUTHORIZED)
                    elif self.state == self.STATE_AUTHORIZED:
                        self.obs.switch_to_gimmick_scene()

        self.stream_server.stop()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    app = DualBiometricInaugurationApp(CONFIG)
    app.run()
