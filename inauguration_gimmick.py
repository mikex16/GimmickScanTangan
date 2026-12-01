"""
Inauguration Biometric Palm-Scan Gimmick with OBS Scene Trigger
===============================================================
Flow:
1. Officiant raises an open hand toward the camera.
2. Camera smoothly zooms in and pans to lock onto the palm center (shown on projector).
3. After 5 seconds of zoom/lock, the futuristic Biometric HUD activates and runs the
   authorization simulation over the palm.
4. Once authorized, sends a WebSocket signal to OBS Studio to switch to the gimmick video scene.

Hotkeys (Live-Event Safety Controls):
- [SPACE] : Manual Override (hold/toggle simulated palm lock if stage lighting is tricky)
- [ENTER] : Immediate jump to next stage (IDLE -> HUD_AUTHORIZING -> AUTHORIZED/OBS Trigger)
- [R]     : Reset back to IDLE stage
- [F]     : Toggle Fullscreen (for projector output)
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

    # Zoom & Timing settings
    zoom_hold_seconds: float = 5.0          # Step 2 -> Step 3: 5 sec zoom before HUD activates
    auth_duration_seconds: float = 4.5      # Step 3 duration: HUD biometric authorization scan
    post_auth_obs_delay: float = 1.5        # Delay on "ACCESS GRANTED" screen before OBS switches scene
    hand_loss_grace_seconds: float = 0.85   # Grace window so brief tracking dropouts don't reset timer

    max_zoom: float = 2.35                  # Target digital zoom factor onto the palm
    zoom_smoothing: float = 0.08            # Exponential smoothing for zoom speed (lower = smoother)
    pan_smoothing: float = 0.12             # Exponential smoothing for palm center tracking

    # Officiant / Event Customization
    event_title: str = "INAUGURATION CEREMONY SYSTEM v4.2"
    officiant_title: str = "KEYNOTE OFFICIANT"
    require_raised_hand: bool = True        # Require palm to be held upright with fingers extended
    min_extended_fingers: int = 4           # Minimum extended fingers to count as open palm

    # OBS WebSocket v5 Settings (OBS Studio 28+ -> Tools -> WebSocket Server Settings)
    obs_enabled: bool = True
    obs_host: str = "localhost"
    obs_port: int = 4455
    obs_password: str = "QWERTY"                  # Leave empty if OBS WebSocket authentication is disabled
    obs_target_scene: str = "GimmickVideo"  # Exact scene name in OBS Studio containing your gimmick video

    # Direct OBS Video Stream Server (Use Browser Source or Media Source in OBS)
    stream_server_enabled: bool = True
    stream_host: str = "127.0.0.1"
    stream_port: int = 5050
    jpeg_quality: int = 85
    show_local_preview_window: bool = True  # Set False if you only want to view inside OBS

    # Paths
    model_path: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
    gimmick_hud_html_path: str = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "gimmick_hud_overlay.html"
    )


CONFIG = Config()

# Hand skeleton connection pairs (21 MediaPipe hand landmarks)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),         # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),         # Index
    (5, 9), (9, 10), (10, 11), (11, 12),    # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),  # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)  # Pinky & Palm base
]

PALM_INDICES = [0, 1, 5, 9, 13, 17]


# ==============================================================================
# OBS CONTROLLER
# ==============================================================================
class OBSController:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.client = None
        self.connected = False
        self.last_error = ""
        if cfg.obs_enabled:
            self.connect()

    def connect(self) -> bool:
        if not HAS_OBSWS:
            self.last_error = "obsws-python not installed"
            print("[OBS] Warning: obsws-python package not found. Running in visual simulation mode.")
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
            self.last_error = str(exc)
            print(f"[OBS] Not connected ({exc}). Will retry on scene switch or run in simulation mode.")
            return False

    def switch_to_gimmick_scene(self) -> bool:
        if not self.cfg.obs_enabled:
            print("[OBS] OBS integration disabled in config.")
            return False

        if not self.connected:
            self.connect()

        if self.connected and self.client is not None:
            try:
                self.client.set_current_program_scene(self.cfg.obs_target_scene)
                print(f"[OBS] >>> Switched OBS Program Scene to '{self.cfg.obs_target_scene}' <<<")
                return True
            except Exception as exc:
                self.last_error = str(exc)
                print(f"[OBS] Failed to switch scene to '{self.cfg.obs_target_scene}': {exc}")
                return False
        else:
            print(f"[OBS-SIM] Would switch OBS scene to '{self.cfg.obs_target_scene}' now!")
            return False


# ==============================================================================
# DIRECT OBS VIDEO & HUD STREAM SERVER (MJPEG + HTML OVERLAY)
# ==============================================================================
class _ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class OBSStreamServer:
    """
    Streams the processed camera + palm zoom + HUD directly into OBS Studio
    via Browser Source or Media Source without needing Window Capture.
    Endpoints:
      - http://localhost:5050/camera       (HTML page for OBS Browser Source 1280x720)
      - http://localhost:5050/video_feed   (Raw MJPEG stream for OBS Media Source / Browser)
      - http://localhost:5050/gimmick_hud  (Sci-Fi HUD Overlay for the 'GimmickVideo' scene)
    """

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
                pass  # Suppress per-frame console spam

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
                    self.send_header(
                        "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                    )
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
            t = threading.Thread(target=self._server.serve_forever, daemon=True)
            t.start()
            print(
                f"[STREAM] Direct OBS Camera Stream : http://localhost:{self.cfg.stream_port}/camera"
            )
            print(
                f"[STREAM] Direct MJPEG Video Feed  : http://localhost:{self.cfg.stream_port}/video_feed"
            )
            print(
                f"[STREAM] GimmickVideo HUD Overlay : http://localhost:{self.cfg.stream_port}/gimmick_hud"
            )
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
# HELPER FUNCTIONS
# ==============================================================================
def ensure_model_exists(model_path: str) -> None:
    if os.path.exists(model_path):
        return
    url = (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    )
    print(f"[INIT] Downloading MediaPipe hand_landmarker.task to {model_path}...")
    urllib.request.urlretrieve(url, model_path)
    print("[INIT] Model download complete.")


def is_open_raised_palm(landmarks, min_fingers: int = 4) -> bool:
    """
    Checks if the detected hand has its palm open and raised upright.
    Landmarks use normalized coordinates (x, y in [0, 1], y increases downward).
    """
    wrist = landmarks[0]
    middle_mcp = landmarks[9]

    # Hand should be upright (middle knuckle above wrist)
    if middle_mcp.y >= wrist.y:
        return False

    # Palm scale reference
    palm_size = math.hypot(middle_mcp.x - wrist.x, middle_mcp.y - wrist.y)
    if palm_size < 0.04:
        return False

    extended_count = 0

    # Thumb extension: tip (4) farther from pinky MCP (17) than IP/MCP (2)
    thumb_tip_dist = math.hypot(landmarks[4].x - landmarks[17].x, landmarks[4].y - landmarks[17].y)
    thumb_mcp_dist = math.hypot(landmarks[2].x - landmarks[17].x, landmarks[2].y - landmarks[17].y)
    if thumb_tip_dist > thumb_mcp_dist * 1.15:
        extended_count += 1

    # 4 fingers: tip above PIP joint (smaller y) and farther from wrist
    finger_pairs = [(8, 6), (12, 10), (16, 14), (20, 18)]
    for tip_idx, pip_idx in finger_pairs:
        tip = landmarks[tip_idx]
        pip = landmarks[pip_idx]
        if tip.y < pip.y:
            extended_count += 1

    return extended_count >= min_fingers


def compute_palm_center_and_radius(landmarks, frame_w: int, frame_h: int) -> Tuple[float, float, float]:
    """Returns palm center (px, py) and characteristic palm radius in pixels."""
    xs = [landmarks[i].x * frame_w for i in PALM_INDICES]
    ys = [landmarks[i].y * frame_h for i in PALM_INDICES]
    cx = sum(xs) / len(xs)
    cy = sum(ys) / len(ys)

    # Distance from palm center to knuckles gives palm radius
    dists = [math.hypot(x - cx, y - cy) for x, y in zip(xs, ys)]
    radius = max(45.0, sum(dists) / len(dists) * 1.45)
    return cx, cy, radius


def apply_digital_zoom(
    frame: np.ndarray, center_x: float, center_y: float, zoom: float
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Crops and scales `frame` around `(center_x, center_y)` by `zoom`.
    Returns `(zoomed_frame, (x1, y1, crop_w, crop_h))`.
    """
    h, w = frame.shape[:2]
    if zoom <= 1.001:
        return frame.copy(), (0, 0, w, h)

    crop_w = int(round(w / zoom))
    crop_h = int(round(h / zoom))

    x1 = int(round(center_x - crop_w / 2))
    y1 = int(round(center_y - crop_h / 2))

    # Clamp crop box inside frame boundaries
    x1 = max(0, min(w - crop_w, x1))
    y1 = max(0, min(h - crop_h, y1))

    cropped = frame[y1 : y1 + crop_h, x1 : x1 + crop_w]
    zoomed = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    return zoomed, (x1, y1, crop_w, crop_h)


def raw_to_zoomed_pt(
    raw_x: float,
    raw_y: float,
    crop_rect: Tuple[int, int, int, int],
    out_w: int,
    out_h: int,
) -> Tuple[int, int]:
    """Maps a pixel coordinate from the raw frame into the zoomed display frame."""
    x1, y1, cw, ch = crop_rect
    zx = int(round((raw_x - x1) * (out_w / cw)))
    zy = int(round((raw_y - y1) * (out_h / ch)))
    return zx, zy


# ==============================================================================
# SCI-FI HUD RENDERER
# ==============================================================================
def draw_corner_brackets(
    img: np.ndarray,
    cx: int,
    cy: int,
    half_size: int,
    length: int,
    color: Tuple[int, int, int],
    thickness: int = 2,
) -> None:
    x1, y1 = cx - half_size, cy - half_size
    x2, y2 = cx + half_size, cy + half_size
    # Top-left
    cv2.line(img, (x1, y1), (x1 + length, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + length), color, thickness, cv2.LINE_AA)
    # Top-right
    cv2.line(img, (x2, y1), (x2 - length, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + length), color, thickness, cv2.LINE_AA)
    # Bottom-left
    cv2.line(img, (x1, y2), (x1 + length, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - length), color, thickness, cv2.LINE_AA)
    # Bottom-right
    cv2.line(img, (x2, y2), (x2 - length, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - length), color, thickness, cv2.LINE_AA)


def draw_zoom_tracking_overlay(
    canvas: np.ndarray,
    palm_pt: Tuple[int, int],
    palm_radius: int,
    hold_progress: float,
    current_zoom: float,
) -> None:
    """Subtle targeting feedback during the 5-second camera zoom into the palm."""
    overlay = canvas.copy()
    h, w = canvas.shape[:2]
    px, py = palm_pt
    cyan = (255, 230, 0)  # BGR Cyan
    amber = (0, 200, 255)

    # Shrinking lock-on bracket as zoom progresses
    bracket_half = int(palm_radius * (1.45 - 0.35 * hold_progress))
    draw_corner_brackets(overlay, px, py, bracket_half, 28, cyan, 2)

    # Progress arc around palm center during 5-sec lock
    angle_end = int(360 * hold_progress)
    cv2.ellipse(
        overlay,
        (px, py),
        (palm_radius, palm_radius),
        -90,
        0,
        angle_end,
        amber,
        2,
        cv2.LINE_AA,
    )
    cv2.circle(overlay, (px, py), 4, cyan, -1, cv2.LINE_AA)

    # Top-left zoom telemetry
    remaining = max(0.0, CONFIG.zoom_hold_seconds * (1.0 - hold_progress))
    cv2.putText(
        overlay,
        f"OPTICAL LOCK: {current_zoom:.2f}x  |  ACQUIRING PALM ({remaining:.1f}s)",
        (36, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        cyan,
        2,
        cv2.LINE_AA,
    )

    cv2.addWeighted(overlay, 0.85, canvas, 0.15, 0, canvas)


def draw_biometric_hud(
    canvas: np.ndarray,
    palm_pt: Tuple[int, int],
    palm_radius: int,
    zoomed_landmarks: Optional[List[Tuple[int, int]]],
    auth_progress: float,
    now: float,
    is_authorized: bool = False,
) -> None:
    """
    Renders the full futuristic biometric palm-authorization HUD.
    """
    overlay = canvas.copy()
    h, w = canvas.shape[:2]
    px, py = palm_pt

    # Color palette (BGR)
    primary = (120, 255, 80) if is_authorized else (255, 240, 0)     # Emerald Green or Neon Cyan
    secondary = (80, 220, 40) if is_authorized else (0, 195, 255)    # Green or Amber/Gold
    accent = (255, 255, 255)
    dark_bg = (22, 18, 10)

    # 1. Darken vignette border slightly so HUD pops on projector
    cv2.rectangle(overlay, (0, 0), (w, 82), dark_bg, -1)
    cv2.rectangle(overlay, (0, h - 110), (w, h), dark_bg, -1)

    # 2. Hand Biometric Skeleton & Nodes
    if zoomed_landmarks and len(zoomed_landmarks) == 21:
        for i, j in HAND_CONNECTIONS:
            pt1 = zoomed_landmarks[i]
            pt2 = zoomed_landmarks[j]
            cv2.line(overlay, pt1, pt2, primary, 2, cv2.LINE_AA)

        for idx, pt in enumerate(zoomed_landmarks):
            node_r = 7 if idx in (0, 4, 8, 12, 16, 20) else 5
            cv2.circle(overlay, pt, node_r, secondary, -1, cv2.LINE_AA)
            cv2.circle(overlay, pt, node_r + 4, primary, 1, cv2.LINE_AA)

    # 3. Rotating Concentric Sci-Fi Reticle Rings around Palm
    r1 = int(palm_radius * 1.15)
    r2 = int(palm_radius * 1.48)
    r3 = int(palm_radius * 1.78)

    rot1 = (now * 75.0) % 360.0
    rot2 = (-now * 50.0) % 360.0
    rot3 = (now * 30.0) % 360.0

    # Inner segmented ring
    for a in range(0, 360, 90):
        cv2.ellipse(overlay, (px, py), (r1, r1), rot1, a, a + 62, primary, 2, cv2.LINE_AA)

    # Middle counter-rotating ring
    for a in range(0, 360, 120):
        cv2.ellipse(overlay, (px, py), (r2, r2), rot2, a, a + 80, secondary, 3, cv2.LINE_AA)

    # Outer degree ticks & arc
    for a in range(0, 360, 15):
        rad = math.radians(a + rot3)
        inner_tick = r3 - (10 if a % 45 == 0 else 5)
        x_in = int(px + inner_tick * math.cos(rad))
        y_in = int(py + inner_tick * math.sin(rad))
        x_out = int(px + r3 * math.cos(rad))
        y_out = int(py + r3 * math.sin(rad))
        cv2.line(overlay, (x_in, y_in), (x_out, y_out), primary, 1, cv2.LINE_AA)

    # Progress ring filling 0 -> 360 deg
    cv2.ellipse(
        overlay,
        (px, py),
        (r2 + 12, r2 + 12),
        -90,
        0,
        int(360 * auth_progress),
        primary,
        4,
        cv2.LINE_AA,
    )

    # Center crosshair
    cv2.line(overlay, (px - 18, py), (px + 18, py), accent, 1, cv2.LINE_AA)
    cv2.line(overlay, (px, py - 18), (px, py + 18), accent, 1, cv2.LINE_AA)
    cv2.circle(overlay, (px, py), 6, primary, 2, cv2.LINE_AA)

    # 4. Laser Biometric Scanline Sweeping Across the Palm
    if not is_authorized:
        sweep = math.sin(now * 4.2)  # -1 to +1
        scan_y = int(py + sweep * r2)
        scan_x1 = max(20, px - r2)
        scan_x2 = min(w - 20, px + r2)
        cv2.line(overlay, (scan_x1, scan_y), (scan_x2, scan_y), (180, 255, 255), 3, cv2.LINE_AA)
        cv2.line(overlay, (scan_x1, scan_y - 4), (scan_x2, scan_y - 4), primary, 1, cv2.LINE_AA)
        cv2.line(overlay, (scan_x1, scan_y + 4), (scan_x2, scan_y + 4), primary, 1, cv2.LINE_AA)

    # 5. Corner Framing Brackets around Palm
    draw_corner_brackets(overlay, px, py, r3 + 14, 38, secondary, 2)

    # 6. Side Telemetry Callout Box next to Palm
    panel_x = min(w - 370, px + r3 + 30) if px < w * 0.58 else max(30, px - r3 - 360)
    panel_y = max(110, min(h - 270, py - 90))

    # Connector line from ring to telemetry panel
    anchor_x = px + int(r2 * (1 if panel_x > px else -1))
    cv2.line(overlay, (anchor_x, py), (panel_x, panel_y + 20), primary, 2, cv2.LINE_AA)
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + 335, panel_y + 155), (30, 25, 12), -1)
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + 335, panel_y + 155), primary, 2)

    rng = random.Random(int(now * 12))
    hex_token = f"0x{rng.getrandbits(32):08X}"
    match_pct = min(99.9, 68.0 + auth_progress * 31.9)

    telemetry_lines = [
        f"SUBJECT : {CONFIG.officiant_title}",
        f"BIOMETRIC: PALM VASCULAR + GEOMETRY",
        f"SIGNATURE: {hex_token}",
        f"CONFIDENCE: {match_pct:05.2f}%",
        "STATUS   : VERIFIED" if is_authorized else f"SCANNING : {int(auth_progress * 100):02d}%",
    ]
    for i, text in enumerate(telemetry_lines):
        color = accent if i == 0 else (primary if i == 4 else secondary)
        cv2.putText(
            overlay,
            text,
            (panel_x + 14, panel_y + 28 + i * 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            1 if i < 4 else 2,
            cv2.LINE_AA,
        )

    # 7. Top Header Bar
    cv2.putText(
        overlay,
        CONFIG.event_title,
        (36, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        primary,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        overlay,
        "BIOMETRIC AUTHORIZATION PROTOCOL ACTIVE",
        (36, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        accent,
        1,
        cv2.LINE_AA,
    )

    # 8. Bottom Authorization Progress Bar & Stage Readout
    bar_w = int(w * 0.56)
    bar_h = 24
    bar_x = (w - bar_w) // 2
    bar_y = h - 62

    if is_authorized:
        stage_label = "ACCESS GRANTED  //  INAUGURATION PROTOCOL AUTHORIZED"
    elif auth_progress < 0.35:
        stage_label = "PHASE 1/3 : MAPPING PALM TOPOLOGY & DERMAL RIDGES..."
    elif auth_progress < 0.72:
        stage_label = "PHASE 2/3 : MATCHING OFFICIANT BIOMETRIC KEY..."
    else:
        stage_label = "PHASE 3/3 : AUTHORIZING CEREMONIAL LAUNCH SEQUENCE..."

    text_size, _ = cv2.getTextSize(stage_label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.putText(
        overlay,
        stage_label,
        ((w - text_size[0]) // 2, bar_y - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        primary if is_authorized else accent,
        2,
        cv2.LINE_AA,
    )

    cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), primary, 2)
    fill_w = int((bar_w - 6) * min(1.0, auth_progress))
    if fill_w > 0:
        cv2.rectangle(
            overlay,
            (bar_x + 3, bar_y + 3),
            (bar_x + 3 + fill_w, bar_y + bar_h - 3),
            primary,
            -1,
        )

    # 9. Center Banner when Authorized
    if is_authorized:
        banner_w, banner_h = 680, 96
        bx = (w - banner_w) // 2
        by = int(h * 0.14)
        cv2.rectangle(overlay, (bx, by), (bx + banner_w, by + banner_h), (15, 45, 15), -1)
        cv2.rectangle(overlay, (bx, by), (bx + banner_w, by + banner_h), primary, 3)

        msg1 = "AUTHORIZATION CONFIRMED"
        msg2 = "INITIALIZING INAUGURATION VIDEO..."
        s1, _ = cv2.getTextSize(msg1, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)
        s2, _ = cv2.getTextSize(msg2, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.putText(
            overlay,
            msg1,
            ((w - s1[0]) // 2, by + 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            primary,
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            msg2,
            ((w - s2[0]) // 2, by + 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            accent,
            2,
            cv2.LINE_AA,
        )

    cv2.addWeighted(overlay, 0.86, canvas, 0.14, 0, canvas)


# ==============================================================================
# MAIN APPLICATION STATE MACHINE
# ==============================================================================
class InaugurationApp:
    STATE_IDLE = "IDLE"
    STATE_ZOOMING = "ZOOMING_TO_PALM"       # 0 - 5s: Zooming into palm
    STATE_HUD_AUTH = "HUD_AUTHORIZING"      # After 5s: HUD & authorization simulation
    STATE_AUTHORIZED = "AUTHORIZED"         # Authorization complete -> triggers OBS scene switch

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.obs = OBSController(cfg)
        self.stream_server = OBSStreamServer(cfg)

        self.state = self.STATE_IDLE
        self.state_start_time = time.monotonic()
        self.last_hand_seen_time = 0.0
        self.obs_triggered = False

        # Smoothed camera zoom and center tracking
        self.current_zoom = 1.0
        self.cam_cx = cfg.frame_width / 2.0
        self.cam_cy = cfg.frame_height / 2.0
        self.palm_radius_raw = 90.0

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
        ensure_model_exists(self.cfg.model_path)
        self.stream_server.start()

        base_options = mp_python.BaseOptions(model_asset_path=self.cfg.model_path)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.55,
            min_hand_presence_confidence=0.55,
            min_tracking_confidence=0.55,
        )

        cap = cv2.VideoCapture(self.cfg.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.cfg.camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.frame_height)

        window_name = "Inauguration Palm Scanner (Projector Output)"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, self.cfg.frame_width, self.cfg.frame_height)
        if self.is_fullscreen:
            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        print("\n============================================================")
        print(" INAUGURATION PALM-SCAN GIMMICK READY")
        print("------------------------------------------------------------")
        print(" 1. Raise an open hand to start the 5-second palm zoom.")
        print(" 2. After 5 seconds, the Biometric HUD activates.")
        print(f" 3. On completion, OBS switches to scene: '{self.cfg.obs_target_scene}'")
        print("------------------------------------------------------------")
        print(" Controls: [SPACE] Manual Palm Lock | [ENTER] Force Next Step")
        print("           [F] Fullscreen | [R] Reset | [D] Debug | [Q] Quit")
        print("============================================================\n")

        start_monotonic = time.monotonic()

        with mp_vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    # Fallback blank frame if camera disconnects momentarily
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

                # Run MediaPipe hand landmark detection on the full unzoomed frame
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                timestamp_ms = int((now - start_monotonic) * 1000)
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                hand_detected = False
                raw_landmarks = None

                if result.hand_landmarks:
                    candidate = result.hand_landmarks[0]
                    if not self.cfg.require_raised_hand or is_open_raised_palm(
                        candidate, self.cfg.min_extended_fingers
                    ):
                        hand_detected = True
                        raw_landmarks = candidate
                        self.last_hand_seen_time = now
                        target_cx, target_cy, target_r = compute_palm_center_and_radius(candidate, w, h)
                        self.cam_cx += (target_cx - self.cam_cx) * self.cfg.pan_smoothing
                        self.cam_cy += (target_cy - self.cam_cy) * self.cfg.pan_smoothing
                        self.palm_radius_raw += (target_r - self.palm_radius_raw) * 0.15

                if self.manual_override:
                    hand_detected = True
                    self.last_hand_seen_time = now

                hand_active = (now - self.last_hand_seen_time) <= self.cfg.hand_loss_grace_seconds

                # --------------------------------------------------------------
                # STATE MACHINE UPDATES
                # --------------------------------------------------------------
                elapsed = now - self.state_start_time

                if self.state == self.STATE_IDLE:
                    # Smoothly zoom back out to 1.0x and center
                    self.current_zoom += (1.0 - self.current_zoom) * self.cfg.zoom_smoothing
                    self.cam_cx += (w / 2.0 - self.cam_cx) * 0.08
                    self.cam_cy += (h / 2.0 - self.cam_cy) * 0.08

                    if hand_detected:
                        self.transition_to(self.STATE_ZOOMING)

                elif self.state == self.STATE_ZOOMING:
                    if not hand_active and not self.manual_override:
                        # Hand lowered before 5 seconds completed
                        self.transition_to(self.STATE_IDLE)
                    else:
                        hold_progress = min(1.0, elapsed / self.cfg.zoom_hold_seconds)
                        # Smoothly interpolate zoom from 1.0 to max_zoom over the 5 seconds
                        desired_zoom = 1.0 + (self.cfg.max_zoom - 1.0) * hold_progress
                        self.current_zoom += (desired_zoom - self.current_zoom) * max(
                            self.cfg.zoom_smoothing, 0.12
                        )

                        if elapsed >= self.cfg.zoom_hold_seconds:
                            self.transition_to(self.STATE_HUD_AUTH)

                elif self.state == self.STATE_HUD_AUTH:
                    # Keep zoomed in on the palm while HUD authorizes
                    self.current_zoom += (self.cfg.max_zoom - self.current_zoom) * self.cfg.zoom_smoothing
                    if not hand_active and not self.manual_override:
                        self.transition_to(self.STATE_IDLE)
                    elif elapsed >= self.cfg.auth_duration_seconds:
                        self.transition_to(self.STATE_AUTHORIZED)

                elif self.state == self.STATE_AUTHORIZED:
                    self.current_zoom += (self.cfg.max_zoom - self.current_zoom) * self.cfg.zoom_smoothing
                    if not self.obs_triggered and elapsed >= self.cfg.post_auth_obs_delay:
                        self.obs_triggered = True
                        self.obs.switch_to_gimmick_scene()

                # --------------------------------------------------------------
                # RENDER ZOOMED CAMERA VIEWPORT & OVERLAYS
                # --------------------------------------------------------------
                display_frame, crop_rect = apply_digital_zoom(
                    frame, self.cam_cx, self.cam_cy, self.current_zoom
                )

                palm_zoomed_pt = raw_to_zoomed_pt(self.cam_cx, self.cam_cy, crop_rect, w, h)
                palm_zoomed_radius = int(self.palm_radius_raw * self.current_zoom)

                zoomed_landmarks = None
                if raw_landmarks is not None:
                    zoomed_landmarks = [
                        raw_to_zoomed_pt(lm.x * w, lm.y * h, crop_rect, w, h)
                        for lm in raw_landmarks
                    ]

                if self.state == self.STATE_ZOOMING:
                    hold_progress = min(1.0, (now - self.state_start_time) / self.cfg.zoom_hold_seconds)
                    draw_zoom_tracking_overlay(
                        display_frame,
                        palm_zoomed_pt,
                        palm_zoomed_radius,
                        hold_progress,
                        self.current_zoom,
                    )

                elif self.state == self.STATE_HUD_AUTH:
                    auth_progress = min(1.0, (now - self.state_start_time) / self.cfg.auth_duration_seconds)
                    draw_biometric_hud(
                        display_frame,
                        palm_zoomed_pt,
                        palm_zoomed_radius,
                        zoomed_landmarks,
                        auth_progress,
                        now,
                        is_authorized=False,
                    )

                elif self.state == self.STATE_AUTHORIZED:
                    draw_biometric_hud(
                        display_frame,
                        palm_zoomed_pt,
                        palm_zoomed_radius,
                        zoomed_landmarks,
                        1.0,
                        now,
                        is_authorized=True,
                    )

                # Send clean broadcast frame (without operator debug footer) directly to OBS stream
                self.stream_server.update_frame(display_frame)

                # Optional minimalist operator debug footer (toggle with 'D')
                if self.show_debug:
                    obs_status = "OBS:CONNECTED" if self.obs.connected else "OBS:SIM/OFFLINE"
                    override_str = " | MANUAL-LOCK:ON" if self.manual_override else ""
                    status_line = (
                        f"[{self.state}] Zoom:{self.current_zoom:.2f}x | {obs_status}{override_str} "
                        f"| [SPACE] Lock [ENTER] Next [F] Fullscreen [R] Reset [D] Hide Debug"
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
                    print(f"[CONTROL] Manual palm lock override: {self.manual_override}")
                    if self.manual_override and self.state == self.STATE_IDLE:
                        self.transition_to(self.STATE_ZOOMING)
                elif key == 13:  # ENTER key: force advance to next stage
                    if self.state == self.STATE_IDLE:
                        self.manual_override = True
                        self.transition_to(self.STATE_ZOOMING)
                    elif self.state == self.STATE_ZOOMING:
                        self.manual_override = True
                        self.transition_to(self.STATE_HUD_AUTH)
                    elif self.state == self.STATE_HUD_AUTH:
                        self.manual_override = True
                        self.transition_to(self.STATE_AUTHORIZED)
                    elif self.state == self.STATE_AUTHORIZED:
                        self.obs.switch_to_gimmick_scene()

        self.stream_server.stop()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    app = InaugurationApp(CONFIG)
    app.run()
