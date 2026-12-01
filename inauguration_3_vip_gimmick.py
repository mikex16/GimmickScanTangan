"""
Inauguration 3-VIP Gimmick: Trinity Biometric Link & Sequential Spotlight
=========================================================================
Designed for 3 Officiants (3 Orang Perasmi) on stage!

Includes 2 Switchable Modes (Press [M] to toggle mode anytime):
---------------------------------------------------------------
MODE A: "TRINITY_LINK" (Serentak - 3 Tapak Tangan Segitiga Tenaga) [DEFAULT]
  1. 3 Perasmi berdiri di pentas dan mengangkat tapak tangan (serentak atau seorang demi seorang).
  2. Setiap tangan yang dikesan dikunci dengan gegelung HUD unik:
     - VIP 1 (Kiri)   : Neon Cyan
     - VIP 2 (Tengah) : Cyber Gold
     - VIP 3 (Kanan)  : Emerald / Electric Magenta
  3. Bila cukup 3/3 tangan dikesan:
     - Kamera melakukan Smart Group Zoom membingkaikan ketiga-tiga tangan.
     - Pancaran Laser / Aliran Tenaga menyambungkan ketiga-tiga tapak tangan membentuk
       SEGITIGA TENAGA (Trinity Energy Triangle).
     - Di tengah-tengah segitiga, muncul Reaktor Holografik Pusat (Central Core Reactor)
       yang mengecas 0% -> 100% selama 5 saat (sambil mengimbas wajah 3 VIP).
  4. Bila 100% -> Gelombang kejutan (Shockwave) + "3/3 VIP ACCESS GRANTED!!" -> Tukar Scene OBS!

MODE B: "SEQUENTIAL_SPOTLIGHT" (Bergilir Zoom VIP 1 -> VIP 2 -> VIP 3 -> Finale)
  1. Bila 3 VIP bersedia, kamera zoom fokus ke VIP 1 (Kiri) -> Imbas & Sahkan [VIP 1 VERIFIED].
  2. Kamera pan secara sinematik ke VIP 2 (Tengah) -> Imbas & Sahkan [VIP 2 VERIFIED].
  3. Kamera pan ke VIP 3 (Kanan) -> Imbas & Sahkan [VIP 3 VERIFIED].
  4. Kamera zoom out tunjuk ketiga-tiga VIP bertaut tenaga -> "TRIPLE ACCESS GRANTED!!" -> OBS!

Direct OBS Streaming (port 5050):
- Camera + HUD Live Stream : http://localhost:5050/camera  (atau /video_feed)
- GimmickVideo HUD Overlay : http://localhost:5050/gimmick_hud

Live-Event Operator Safety Hotkeys:
- [1], [2], [3] : Manual Lock/Unlock untuk VIP 1 (Kiri), VIP 2 (Tengah), VIP 3 (Kanan)
- [SPACE]       : Manual Lock kesemua 3 VIP serentak
- [M]           : Tukar antara Mode TRINITY_LINK dan SEQUENTIAL_SPOTLIGHT
- [ENTER]       : Lompat terus ke fasa seterusnya
- [R]           : Reset semula ke IDLE
- [F]           : Fullscreen
- [D]           : Sembunyi/Papar bar debug
- [Q / ESC]     : Keluar
"""

import math
import os
import random
import threading
import time
import urllib.request
from dataclasses import dataclass, field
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
    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    mirror_camera: bool = False
    start_fullscreen: bool = False

    # Mode: "TRINITY_LINK" or "SEQUENTIAL_SPOTLIGHT"
    mode: str = "TRINITY_LINK"

    # Timings (Seconds)
    trinity_charge_seconds: float = 5.0     # Duration of 3-hand Trinity Reactor charge (Mode A)
    spotlight_each_seconds: float = 3.2     # Duration per VIP zoom in Sequential mode (Mode B)
    finale_converge_seconds: float = 2.5    # Finale convergence duration in Sequential mode
    post_auth_obs_delay: float = 2.0        # Delay on "ACCESS GRANTED" before OBS switches scene
    tracking_grace_seconds: float = 1.2     # Grace period if a VIP hand flickers briefly

    # Zoom Settings
    group_max_zoom: float = 1.55            # Smart zoom limit when framing all 3 VIP hands
    single_vip_zoom: float = 2.10           # Zoom factor when spotlighting 1 VIP (Mode B)
    zoom_smoothing: float = 0.08
    pan_smoothing: float = 0.10

    # Titles & Names for the 3 Officiants
    event_title: str = "TRINITY BIOMETRIC INAUGURATION SYSTEM"
    vip_titles: List[str] = field(
        default_factory=lambda: [
            "PERASMI 1 (VIP KIRI)",
            "PERASMI UTAMA (VIP TENGAH)",
            "PERASMI 3 (VIP KANAN)",
        ]
    )
    require_raised_hand: bool = True
    min_extended_fingers: int = 3           # Slightly more forgiving for 3 people standing at distance

    # OBS WebSocket v5 Settings
    obs_enabled: bool = True
    obs_host: str = "localhost"
    obs_port: int = 4455
    obs_password: str = ""
    obs_target_scene: str = "GimmickVideo"

    # Direct OBS Stream Server
    stream_server_enabled: bool = True
    stream_host: str = "127.0.0.1"
    stream_port: int = 5050
    jpeg_quality: int = 85

    # Paths
    base_dir: str = os.path.dirname(os.path.abspath(__file__))
    hand_model_path: str = os.path.join(base_dir, "hand_landmarker.task")
    face_model_path: str = os.path.join(base_dir, "face_landmarker.task")
    gimmick_hud_html_path: str = os.path.join(base_dir, "gimmick_hud_overlay.html")


CONFIG = Config()

# Distinct Sci-Fi Colors (BGR) for VIP 1, VIP 2, VIP 3
VIP_COLORS = [
    (255, 240, 0),    # VIP 1: Neon Cyan
    (0, 200, 255),    # VIP 2: Cyber Gold
    (220, 80, 255),   # VIP 3: Electric Magenta
]
EMERALD_GREEN = (100, 255, 75)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]
PALM_INDICES = [0, 1, 5, 9, 13, 17]
FACE_OVAL_INDICES = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10
]


# ==============================================================================
# OBS CONTROLLER & STREAM SERVER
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
            print(f"[OBS] Not connected ({exc}). Running in simulation mode until OBS is open.")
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
                print(f"[OBS] Failed to switch scene: {exc}")
                return False
        else:
            print(f"[OBS-SIM] >>> Would switch OBS scene to '{self.cfg.obs_target_scene}' now! <<<")
            return False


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
        with self._cond:
            self._latest_jpeg = buf.tobytes()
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
                route = urlparse(self.path).path.rstrip("/") or "/"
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
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    seq = -1
                    try:
                        while outer._running:
                            jpg, seq = outer.get_next_frame(seq)
                            if jpg is None:
                                continue
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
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
            print(f"[STREAM] GimmickVideo HUD Overlay : http://localhost:{self.cfg.stream_port}/gimmick_hud")
        except Exception as exc:
            print(f"[STREAM] Could not start HTTP stream server: {exc}")

    def stop(self) -> None:
        self._running = False
        if self._server is not None:
            try:
                self._server.shutdown()
            except Exception:
                pass


# ==============================================================================
# VIP SLOT TRACKING STRUCTURE
# ==============================================================================
@dataclass
class VIPSlot:
    index: int                      # 0 = Left, 1 = Center, 2 = Right
    default_x_ratio: float          # 0.22, 0.50, 0.78
    default_y_ratio: float = 0.52
    cx: float = 0.0
    cy: float = 0.0
    radius: float = 70.0
    last_seen: float = 0.0
    manual_locked: bool = False
    verified: bool = False
    raw_landmarks: Optional[list] = None

    def is_active(self, now: float, grace: float) -> bool:
        return self.manual_locked or ((now - self.last_seen) <= grace)


# ==============================================================================
# DETECTION & GEOMETRY HELPERS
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


def is_open_raised_palm(landmarks, min_fingers: int = 3) -> bool:
    wrist = landmarks[0]
    middle_mcp = landmarks[9]
    if middle_mcp.y >= wrist.y:
        return False
    palm_size = math.hypot(middle_mcp.x - wrist.x, middle_mcp.y - wrist.y)
    if palm_size < 0.03:
        return False

    extended = 0
    thumb_tip_d = math.hypot(landmarks[4].x - landmarks[17].x, landmarks[4].y - landmarks[17].y)
    thumb_mcp_d = math.hypot(landmarks[2].x - landmarks[17].x, landmarks[2].y - landmarks[17].y)
    if thumb_tip_d > thumb_mcp_d * 1.12:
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
    radius = max(42.0, sum(dists) / len(dists) * 1.45)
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
# SCI-FI 3-VIP HUD RENDERER
# ==============================================================================
def draw_energy_beam(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    now: float,
    intensity: float = 1.0,
) -> None:
    """Draws a pulsing multi-layered plasma/laser energy link between two points."""
    cv2.line(img, pt1, pt2, color, 4, cv2.LINE_AA)
    cv2.line(img, pt1, pt2, (255, 255, 255), 2, cv2.LINE_AA)

    # Animated energy pulses traveling along the line toward the midpoint/triangle
    steps = 5
    for k in range(steps):
        t = ((now * 1.6) + k / steps) % 1.0
        px = int(pt1[0] + (pt2[0] - pt1[0]) * t)
        py = int(pt1[1] + (pt2[1] - pt1[1]) * t)
        r = int(4 + 3 * intensity)
        cv2.circle(img, (px, py), r, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (px, py), r + 4, color, 1, cv2.LINE_AA)


def draw_central_trinity_reactor(
    img: np.ndarray,
    center: Tuple[int, int],
    charge_progress: float,
    now: float,
    is_authorized: bool,
) -> None:
    """Draws the Central Holographic Fusion Core where the 3 VIP hands converge."""
    cx, cy = center
    core_color = EMERALD_GREEN if is_authorized else (255, 245, 0)
    gold = EMERALD_GREEN if is_authorized else (0, 205, 255)
    white = (255, 255, 255)

    base_r = int(52 + 38 * charge_progress)
    speed_mult = 1.0 + 2.5 * charge_progress

    rot1 = (now * 90.0 * speed_mult) % 360.0
    rot2 = (-now * 65.0 * speed_mult) % 360.0

    # Glowing inner core disc
    cv2.circle(img, (cx, cy), int(base_r * 0.42), core_color, -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), int(base_r * 0.25), white, -1, cv2.LINE_AA)

    # Rotating segmented reactor rings
    for a in range(0, 360, 120):
        cv2.ellipse(img, (cx, cy), (base_r, base_r), rot1, a, a + 82, core_color, 3, cv2.LINE_AA)
    for a in range(0, 360, 90):
        r_outer = int(base_r * 1.28)
        cv2.ellipse(img, (cx, cy), (r_outer, r_outer), rot2, a, a + 58, gold, 2, cv2.LINE_AA)

    # Outer charge arc
    r_prog = int(base_r * 1.46)
    cv2.ellipse(
        img,
        (cx, cy),
        (r_prog, r_prog),
        -90,
        0,
        int(360 * charge_progress),
        core_color,
        4,
        cv2.LINE_AA,
    )

    # Core percentage label
    pct_str = "CORE: ONLINE" if is_authorized else f"TRINITY CORE: {int(charge_progress * 100)}%"
    ts, _ = cv2.getTextSize(pct_str, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
    cv2.putText(
        img,
        pct_str,
        (cx - ts[0] // 2, cy + r_prog + 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        white,
        2,
        cv2.LINE_AA,
    )


def draw_vip_palm_node(
    img: np.ndarray,
    slot: VIPSlot,
    pt: Tuple[int, int],
    radius: int,
    zoomed_hand: Optional[List[Tuple[int, int]]],
    now: float,
    is_active: bool,
    is_authorized: bool,
    spotlight_progress: Optional[float] = None,
) -> None:
    """Draws the individual biometric palm reticle for VIP 1, VIP 2, or VIP 3."""
    px, py = pt
    color = EMERALD_GREEN if (is_authorized or slot.verified) else VIP_COLORS[slot.index]

    if not is_active:
        # Draw standby target Zone for this VIP
        cv2.circle(img, (px, py), int(radius * 0.8), (110, 110, 110), 1, cv2.LINE_AA)
        label = f"VIP {slot.index + 1}: RAISE PALM"
        ts, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.putText(
            img,
            label,
            (px - ts[0] // 2, py + int(radius * 0.8) + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (160, 160, 160),
            1,
            cv2.LINE_AA,
        )
        return

    # Draw hand skeleton if available
    if zoomed_hand and len(zoomed_hand) == 21:
        for i, j in HAND_CONNECTIONS:
            cv2.line(img, zoomed_hand[i], zoomed_hand[j], color, 2, cv2.LINE_AA)
        for idx, lpt in enumerate(zoomed_hand):
            nr = 6 if idx in (0, 4, 8, 12, 16, 20) else 4
            cv2.circle(img, lpt, nr, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, lpt, nr + 3, color, 1, cv2.LINE_AA)

    r1 = int(radius * 1.1)
    r2 = int(radius * 1.38)
    rot = ((now * 75.0) * (1 if slot.index % 2 == 0 else -1)) % 360.0

    for a in range(0, 360, 90):
        cv2.ellipse(img, (px, py), (r1, r1), rot, a, a + 62, color, 2, cv2.LINE_AA)
    for a in range(0, 360, 120):
        cv2.ellipse(img, (px, py), (r2, r2), -rot, a, a + 75, color, 2, cv2.LINE_AA)

    if spotlight_progress is not None:
        cv2.ellipse(
            img,
            (px, py),
            (r2 + 10, r2 + 10),
            -90,
            0,
            int(360 * spotlight_progress),
            (255, 255, 255),
            4,
            cv2.LINE_AA,
        )

    cv2.circle(img, (px, py), 6, (255, 255, 255), -1, cv2.LINE_AA)

    tag = f"VIP-{slot.index + 1} [VERIFIED]" if (is_authorized or slot.verified) else f"VIP-{slot.index + 1} [LOCKED]"
    ts, _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 2)
    cv2.rectangle(
        img,
        (px - ts[0] // 2 - 8, py - r2 - 34),
        (px + ts[0] // 2 + 8, py - r2 - 8),
        (20, 18, 10),
        -1,
    )
    cv2.rectangle(
        img,
        (px - ts[0] // 2 - 8, py - r2 - 34),
        (px + ts[0] // 2 + 8, py - r2 - 8),
        color,
        1,
    )
    cv2.putText(
        img,
        tag,
        (px - ts[0] // 2, py - r2 - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        color,
        2,
        cv2.LINE_AA,
    )


def draw_subtle_face_brackets(
    img: np.ndarray,
    zoomed_faces: List[List[Tuple[int, int]]],
    is_authorized: bool,
) -> None:
    """Draws subtle sci-fi biometric recognition brackets on up to 3 VIP faces."""
    col = EMERALD_GREEN if is_authorized else (255, 235, 0)
    for f_idx, f_pts in enumerate(zoomed_faces):
        if len(f_pts) < 468:
            continue
        xs = [f_pts[i][0] for i in FACE_OVAL_INDICES]
        ys = [f_pts[i][1] for i in FACE_OVAL_INDICES]
        fx = (min(xs) + max(xs)) // 2
        fy = (min(ys) + max(ys)) // 2
        half = int(max(max(xs) - min(xs), max(ys) - min(ys)) * 0.58)
        x1, y1 = fx - half, fy - half
        x2, y2 = fx + half, fy + half
        ln = max(14, half // 3)
        for bx, by, dx, dy in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
            cv2.line(img, (bx, by), (bx + dx * ln, by), col, 2, cv2.LINE_AA)
            cv2.line(img, (bx, by), (bx, by + dy * ln), col, 2, cv2.LINE_AA)
        cv2.putText(
            img,
            "BIO-ID: OK" if is_authorized else "FACE-ID: SYNC",
            (x1, y1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            col,
            1,
            cv2.LINE_AA,
        )


def draw_3vip_header_and_footer(
    overlay: np.ndarray,
    cfg: Config,
    slots: List[VIPSlot],
    now: float,
    stage_label: str,
    progress: float,
    is_authorized: bool,
) -> None:
    h, w = overlay.shape[:2]
    dark_bg = (20, 16, 8)
    cv2.rectangle(overlay, (0, 0), (w, 92), dark_bg, -1)
    cv2.rectangle(overlay, (0, h - 108), (w, h), dark_bg, -1)

    primary = EMERALD_GREEN if is_authorized else (255, 240, 0)
    cv2.putText(
        overlay,
        f"{cfg.event_title} ({cfg.mode})",
        (28, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        primary,
        2,
        cv2.LINE_AA,
    )

    # 3 VIP Status Cards across Top Bar
    card_w = 245
    start_x = w - (card_w * 3 + 36)
    for i, slot in enumerate(slots):
        active = slot.is_active(now, cfg.tracking_grace_seconds)
        done = is_authorized or slot.verified
        col = EMERALD_GREEN if done else (VIP_COLORS[i] if active else (110, 110, 110))
        cx1 = start_x + i * (card_w + 10)
        cv2.rectangle(overlay, (cx1, 12), (cx1 + card_w, 78), (32, 28, 16), -1)
        cv2.rectangle(overlay, (cx1, 12), (cx1 + card_w, 78), col, 2 if active or done else 1)

        title = cfg.vip_titles[i] if i < len(cfg.vip_titles) else f"VIP {i + 1}"
        state_txt = "AUTHORIZED [OK]" if done else ("PALM LOCKED [READY]" if active else "WAITING FOR PALM...")
        cv2.putText(overlay, title, (cx1 + 10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(overlay, state_txt, (cx1 + 10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 2, cv2.LINE_AA)

    active_count = sum(1 for s in slots if s.is_active(now, cfg.tracking_grace_seconds) or s.verified)
    cv2.putText(
        overlay,
        f"ACTIVE OFFICIANT LINKS: {active_count}/3 VIPs",
        (28, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        EMERALD_GREEN if active_count == 3 else (0, 205, 255),
        2,
        cv2.LINE_AA,
    )

    # Bottom Progress Bar
    bar_w = int(w * 0.60)
    bar_h = 24
    bar_x = (w - bar_w) // 2
    bar_y = h - 60

    ts, _ = cv2.getTextSize(stage_label, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    cv2.putText(
        overlay,
        stage_label,
        ((w - ts[0]) // 2, bar_y - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        primary,
        2,
        cv2.LINE_AA,
    )
    cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), primary, 2)
    fill_w = int((bar_w - 6) * max(0.0, min(1.0, progress)))
    if fill_w > 0:
        cv2.rectangle(overlay, (bar_x + 3, bar_y + 3), (bar_x + 3 + fill_w, bar_y + bar_h - 3), primary, -1)

    if is_authorized:
        bw, bh = 760, 106
        bx, by = (w - bw) // 2, int(h * 0.14)
        cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (12, 48, 14), -1)
        cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), EMERALD_GREEN, 3)

        m1 = "3/3 VIP ACCESS GRANTED !!"
        m2 = "TRINITY BIOMETRIC PROTOCOL VERIFIED - LAUNCHING INAUGURATION"
        s1, _ = cv2.getTextSize(m1, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
        s2, _ = cv2.getTextSize(m2, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
        cv2.putText(overlay, m1, ((w - s1[0]) // 2, by + 48), cv2.FONT_HERSHEY_SIMPLEX, 1.2, EMERALD_GREEN, 3, cv2.LINE_AA)
        cv2.putText(overlay, m2, ((w - s2[0]) // 2, by + 84), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)


# ==============================================================================
# MAIN 3-VIP APPLICATION
# ==============================================================================
class ThreeVIPInaugurationApp:
    STATE_WAITING = "WAITING_3_VIPS"
    # Mode A states:
    STATE_TRINITY_CHARGE = "TRINITY_ENERGY_CHARGE"
    # Mode B states:
    STATE_SPOTLIGHT_1 = "SPOTLIGHT_VIP_1"
    STATE_SPOTLIGHT_2 = "SPOTLIGHT_VIP_2"
    STATE_SPOTLIGHT_3 = "SPOTLIGHT_VIP_3"
    STATE_FINALE_CONVERGE = "FINALE_CONVERGE"
    # Final state:
    STATE_AUTHORIZED = "ACCESS_GRANTED"

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.obs = OBSController(cfg)
        self.stream_server = OBSStreamServer(cfg)

        self.slots = [
            VIPSlot(index=0, default_x_ratio=0.22),
            VIPSlot(index=1, default_x_ratio=0.50),
            VIPSlot(index=2, default_x_ratio=0.78),
        ]
        for s in self.slots:
            s.cx = cfg.frame_width * s.default_x_ratio
            s.cy = cfg.frame_height * s.default_y_ratio

        self.state = self.STATE_WAITING
        self.state_start_time = time.monotonic()
        self.obs_triggered = False

        self.current_zoom = 1.0
        self.cam_cx = cfg.frame_width / 2.0
        self.cam_cy = cfg.frame_height / 2.0

        self.show_debug = True
        self.is_fullscreen = cfg.start_fullscreen

    def reset(self) -> None:
        print("[STATE] Resetting 3-VIP system to WAITING_3_VIPS.")
        self.state = self.STATE_WAITING
        self.state_start_time = time.monotonic()
        self.obs_triggered = False
        for s in self.slots:
            s.manual_locked = False
            s.verified = False
            s.last_seen = 0.0

    def transition_to(self, new_state: str) -> None:
        print(f"[STATE] {self.state} -> {new_state}")
        self.state = new_state
        self.state_start_time = time.monotonic()

    def assign_hands_to_vip_slots(self, valid_hands: list, w: int, h: int, now: float) -> None:
        """
        Assigns detected raised hands to VIP 1 (Left), VIP 2 (Center), VIP 3 (Right)
        based on horizontal X position.
        """
        for s in self.slots:
            if not s.manual_locked:
                s.raw_landmarks = None

        if not valid_hands:
            return

        # Compute palm centers and sort left-to-right
        hand_items = []
        for lm in valid_hands:
            cx, cy, r = compute_palm_center_and_radius(lm, w, h)
            hand_items.append((cx, cy, r, lm))
        hand_items.sort(key=lambda item: item[0])

        # Filter out duplicate hands that are too close together (< 9% screen width)
        distinct_hands = []
        for item in hand_items:
            if not distinct_hands or abs(item[0] - distinct_hands[-1][0]) > w * 0.09:
                distinct_hands.append(item)
        distinct_hands = distinct_hands[:3]

        if len(distinct_hands) == 3:
            for idx, (cx, cy, r, lm) in enumerate(distinct_hands):
                slot = self.slots[idx]
                slot.cx += (cx - slot.cx) * 0.22
                slot.cy += (cy - slot.cy) * 0.22
                slot.radius += (r - slot.radius) * 0.2
                slot.last_seen = now
                slot.raw_landmarks = lm
        else:
            # Match each detected hand to nearest horizontal VIP zone (Left/Center/Right)
            used_slots = set()
            for cx, cy, r, lm in distinct_hands:
                best_slot = min(
                    (s for s in self.slots if s.index not in used_slots),
                    key=lambda s: abs(cx - w * s.default_x_ratio),
                )
                used_slots.add(best_slot.index)
                best_slot.cx += (cx - best_slot.cx) * 0.22
                best_slot.cy += (cy - best_slot.cy) * 0.22
                best_slot.radius += (r - best_slot.radius) * 0.2
                best_slot.last_seen = now
                best_slot.raw_landmarks = lm

    def compute_group_framing(self, w: int, h: int) -> Tuple[float, float, float]:
        """Calculates center (cx, cy) and smart zoom level that frames all 3 VIP palms."""
        xs = [s.cx for s in self.slots]
        ys = [s.cy for s in self.slots]
        mid_x = (min(xs) + max(xs)) / 2.0
        mid_y = (min(ys) + max(ys)) / 2.0

        span_x = (max(xs) - min(xs)) + 420.0
        span_y = (max(ys) - min(ys)) + 340.0
        zoom_x = w / max(span_x, 300.0)
        zoom_y = h / max(span_y, 250.0)
        smart_zoom = max(1.05, min(self.cfg.group_max_zoom, min(zoom_x, zoom_y)))
        return mid_x, mid_y, smart_zoom

    def run(self) -> None:
        ensure_models_exist(self.cfg)
        self.stream_server.start()

        hand_options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=self.cfg.hand_model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=6,
            min_hand_detection_confidence=0.48,
            min_hand_presence_confidence=0.48,
            min_tracking_confidence=0.48,
        )
        face_options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=self.cfg.face_model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=3,
            min_face_detection_confidence=0.48,
            min_face_presence_confidence=0.48,
            min_tracking_confidence=0.48,
        )

        cap = cv2.VideoCapture(self.cfg.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.cfg.camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.frame_height)

        window_name = "3-VIP Trinity Inauguration Scanner"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, self.cfg.frame_width, self.cfg.frame_height)
        if self.is_fullscreen:
            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        print("\n=====================================================================")
        print(" 3-VIP INAUGURATION GIMMICK READY (3 ORANG PERASMI)")
        print("---------------------------------------------------------------------")
        print(f" Active Mode: {self.cfg.mode} (Press [M] to toggle mode)")
        print(" - [1], [2], [3] : Manual Lock VIP 1 (Left), VIP 2 (Center), VIP 3 (Right)")
        print(" - [SPACE]       : Lock All 3 VIPs | [ENTER] Force Next Phase")
        print(" - [F] Fullscreen | [R] Reset | [D] Debug | [Q] Quit")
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
                elif self.cfg.mirror_camera:
                    frame = cv2.flip(frame, 1)

                now = time.monotonic()
                h, w = frame.shape[:2]
                timestamp_ms = max(1, int((now - start_monotonic) * 1000))

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                hand_res = hand_landmarker.detect_for_video(mp_image, timestamp_ms)
                face_res = face_landmarker.detect_for_video(mp_image, timestamp_ms)

                valid_hands = []
                if hand_res.hand_landmarks:
                    for hlm in hand_res.hand_landmarks:
                        if not self.cfg.require_raised_hand or is_open_raised_palm(
                            hlm, self.cfg.min_extended_fingers
                        ):
                            valid_hands.append(hlm)

                self.assign_hands_to_vip_slots(valid_hands, w, h, now)

                active_slots = [
                    s.is_active(now, self.cfg.tracking_grace_seconds) for s in self.slots
                ]
                all_three_active = all(active_slots)
                active_count = sum(1 for a in active_slots if a)
                elapsed = now - self.state_start_time

                # --------------------------------------------------------------
                # STATE MACHINE UPDATES
                # --------------------------------------------------------------
                stage_label = f"WAITING FOR ALL 3 OFFICIANT PALMS ({active_count}/3 DETECTED)"
                stage_progress = active_count / 3.0
                spotlight_idx: Optional[int] = None
                spotlight_prog: Optional[float] = None

                if self.state == self.STATE_WAITING:
                    self.current_zoom += (1.0 - self.current_zoom) * self.cfg.zoom_smoothing
                    self.cam_cx += (w / 2.0 - self.cam_cx) * 0.08
                    self.cam_cy += (h / 2.0 - self.cam_cy) * 0.08

                    if all_three_active:
                        if self.cfg.mode == "TRINITY_LINK":
                            self.transition_to(self.STATE_TRINITY_CHARGE)
                        else:
                            self.transition_to(self.STATE_SPOTLIGHT_1)

                elif self.state == self.STATE_TRINITY_CHARGE:
                    if not all_three_active and elapsed < self.cfg.trinity_charge_seconds * 0.65:
                        self.transition_to(self.STATE_WAITING)
                    else:
                        gx, gy, gzoom = self.compute_group_framing(w, h)
                        self.cam_cx += (gx - self.cam_cx) * self.cfg.pan_smoothing
                        self.cam_cy += (gy - self.cam_cy) * self.cfg.pan_smoothing
                        self.current_zoom += (gzoom - self.current_zoom) * self.cfg.zoom_smoothing

                        stage_progress = min(1.0, elapsed / self.cfg.trinity_charge_seconds)
                        stage_label = f"TRINITY BIOMETRIC FUSION CHARGING ({int(stage_progress * 100)}%)"

                        if elapsed >= self.cfg.trinity_charge_seconds:
                            for s in self.slots:
                                s.verified = True
                            self.transition_to(self.STATE_AUTHORIZED)

                elif self.state in (self.STATE_SPOTLIGHT_1, self.STATE_SPOTLIGHT_2, self.STATE_SPOTLIGHT_3):
                    idx = (
                        0
                        if self.state == self.STATE_SPOTLIGHT_1
                        else (1 if self.state == self.STATE_SPOTLIGHT_2 else 2)
                    )
                    spotlight_idx = idx
                    target_slot = self.slots[idx]
                    self.cam_cx += (target_slot.cx - self.cam_cx) * self.cfg.pan_smoothing
                    self.cam_cy += (target_slot.cy - self.cam_cy) * self.cfg.pan_smoothing
                    self.current_zoom += (
                        self.cfg.single_vip_zoom - self.current_zoom
                    ) * self.cfg.zoom_smoothing

                    spotlight_prog = min(1.0, elapsed / self.cfg.spotlight_each_seconds)
                    stage_progress = (idx + spotlight_prog) / 3.0
                    stage_label = (
                        f"VERIFYING {self.cfg.vip_titles[idx]} ({int(spotlight_prog * 100)}%)"
                    )

                    if elapsed >= self.cfg.spotlight_each_seconds:
                        target_slot.verified = True
                        if idx == 0:
                            self.transition_to(self.STATE_SPOTLIGHT_2)
                        elif idx == 1:
                            self.transition_to(self.STATE_SPOTLIGHT_3)
                        else:
                            self.transition_to(self.STATE_FINALE_CONVERGE)

                elif self.state == self.STATE_FINALE_CONVERGE:
                    gx, gy, gzoom = self.compute_group_framing(w, h)
                    self.cam_cx += (gx - self.cam_cx) * self.cfg.pan_smoothing
                    self.cam_cy += (gy - self.cam_cy) * self.cfg.pan_smoothing
                    self.current_zoom += (gzoom - self.current_zoom) * self.cfg.zoom_smoothing

                    stage_progress = min(1.0, elapsed / self.cfg.finale_converge_seconds)
                    stage_label = f"SYNCHRONIZING 3/3 VIP BIOMETRIC KEYS ({int(stage_progress * 100)}%)"
                    if elapsed >= self.cfg.finale_converge_seconds:
                        self.transition_to(self.STATE_AUTHORIZED)

                elif self.state == self.STATE_AUTHORIZED:
                    gx, gy, gzoom = self.compute_group_framing(w, h)
                    self.cam_cx += (gx - self.cam_cx) * self.cfg.pan_smoothing
                    self.cam_cy += (gy - self.cam_cy) * self.cfg.pan_smoothing
                    self.current_zoom += (gzoom - self.current_zoom) * self.cfg.zoom_smoothing

                    stage_progress = 1.0
                    stage_label = "3/3 VIP BIOMETRIC PROTOCOL AUTHORIZED // ACCESS GRANTED!!"
                    if not self.obs_triggered and elapsed >= self.cfg.post_auth_obs_delay:
                        self.obs_triggered = True
                        self.obs.switch_to_gimmick_scene()

                # --------------------------------------------------------------
                # RENDER ZOOMED FRAME & 3-VIP HUD
                # --------------------------------------------------------------
                display_frame, crop_rect = apply_digital_zoom(
                    frame, self.cam_cx, self.cam_cy, self.current_zoom
                )
                overlay = display_frame.copy()
                is_auth = self.state == self.STATE_AUTHORIZED

                # 1. Subtle facial recognition brackets on all detected VIP faces
                if face_res.face_landmarks:
                    zoomed_faces = [
                        [raw_to_zoomed_pt(lm.x * w, lm.y * h, crop_rect, w, h) for lm in flm]
                        for flm in face_res.face_landmarks
                    ]
                    draw_subtle_face_brackets(overlay, zoomed_faces, is_auth)

                # Compute zoomed positions of the 3 VIP palm slots
                slot_pts = [
                    raw_to_zoomed_pt(s.cx, s.cy, crop_rect, w, h) for s in self.slots
                ]

                # 2. Draw Energy Beams between active VIP palms
                active_indices = [
                    i
                    for i, s in enumerate(self.slots)
                    if s.is_active(now, self.cfg.tracking_grace_seconds) or s.verified or is_auth
                ]
                if len(active_indices) >= 2:
                    beam_col = EMERALD_GREEN if is_auth else (255, 240, 0)
                    for idx_a in range(len(active_indices)):
                        for idx_b in range(idx_a + 1, len(active_indices)):
                            pt_a = slot_pts[active_indices[idx_a]]
                            pt_b = slot_pts[active_indices[idx_b]]
                            draw_energy_beam(overlay, pt_a, pt_b, beam_col, now, stage_progress)

                # 3. Draw Central Trinity Core Reactor when all 3 hands are linked
                if self.state in (
                    self.STATE_TRINITY_CHARGE,
                    self.STATE_FINALE_CONVERGE,
                    self.STATE_AUTHORIZED,
                ):
                    tri_cx = sum(p[0] for p in slot_pts) // 3
                    tri_cy = sum(p[1] for p in slot_pts) // 3
                    for p in slot_pts:
                        draw_energy_beam(
                            overlay,
                            p,
                            (tri_cx, tri_cy),
                            EMERALD_GREEN if is_auth else (0, 210, 255),
                            now,
                            stage_progress,
                        )
                    draw_central_trinity_reactor(
                        overlay, (tri_cx, tri_cy), stage_progress, now, is_auth
                    )

                # 4. Draw each VIP's Palm Reticle & Skeleton
                for i, slot in enumerate(self.slots):
                    z_hand = None
                    if slot.raw_landmarks is not None:
                        z_hand = [
                            raw_to_zoomed_pt(lm.x * w, lm.y * h, crop_rect, w, h)
                            for lm in slot.raw_landmarks
                        ]
                    sp = spotlight_prog if spotlight_idx == i else None
                    draw_vip_palm_node(
                        overlay,
                        slot,
                        slot_pts[i],
                        int(slot.radius * self.current_zoom),
                        z_hand,
                        now,
                        slot.is_active(now, self.cfg.tracking_grace_seconds) or slot.verified,
                        is_auth,
                        spotlight_progress=sp,
                    )

                # 5. Header & Footer
                draw_3vip_header_and_footer(
                    overlay,
                    self.cfg,
                    self.slots,
                    now,
                    stage_label,
                    stage_progress,
                    is_auth,
                )

                cv2.addWeighted(overlay, 0.86, display_frame, 0.14, 0, display_frame)

                # Push clean broadcast frame to OBS stream server
                self.stream_server.update_frame(display_frame)

                # Local operator debug footer
                if self.show_debug:
                    locks = "".join(
                        [f"[{i+1}:{'ON' if s.manual_locked else 'AUTO'}]" for i, s in enumerate(self.slots)]
                    )
                    status_line = (
                        f"[{self.state}] Mode:{self.cfg.mode} | Locks:{locks} | "
                        f"[1/2/3] Lock VIP [SPACE] All [M] Mode [ENTER] Next [R] Reset [D] Hide"
                    )
                    cv2.putText(
                        display_frame,
                        status_line,
                        (16, h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.44,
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
                elif key in (ord("m"), ord("M")):
                    self.cfg.mode = (
                        "SEQUENTIAL_SPOTLIGHT"
                        if self.cfg.mode == "TRINITY_LINK"
                        else "TRINITY_LINK"
                    )
                    print(f"[MODE] Switched to {self.cfg.mode}")
                    self.reset()
                elif key in (ord("1"), ord("2"), ord("3")):
                    idx = key - ord("1")
                    self.slots[idx].manual_locked = not self.slots[idx].manual_locked
                    print(f"[CONTROL] VIP {idx + 1} Manual Lock: {self.slots[idx].manual_locked}")
                elif key == ord(" "):
                    new_val = not all(s.manual_locked for s in self.slots)
                    for s in self.slots:
                        s.manual_locked = new_val
                    print(f"[CONTROL] All 3 VIPs Manual Lock: {new_val}")
                elif key == 13:  # ENTER: force advance to next stage
                    for s in self.slots:
                        s.manual_locked = True
                    if self.state == self.STATE_WAITING:
                        if self.cfg.mode == "TRINITY_LINK":
                            self.transition_to(self.STATE_TRINITY_CHARGE)
                        else:
                            self.transition_to(self.STATE_SPOTLIGHT_1)
                    elif self.state == self.STATE_TRINITY_CHARGE:
                        for s in self.slots:
                            s.verified = True
                        self.transition_to(self.STATE_AUTHORIZED)
                    elif self.state == self.STATE_SPOTLIGHT_1:
                        self.slots[0].verified = True
                        self.transition_to(self.STATE_SPOTLIGHT_2)
                    elif self.state == self.STATE_SPOTLIGHT_2:
                        self.slots[1].verified = True
                        self.transition_to(self.STATE_SPOTLIGHT_3)
                    elif self.state == self.STATE_SPOTLIGHT_3:
                        self.slots[2].verified = True
                        self.transition_to(self.STATE_FINALE_CONVERGE)
                    elif self.state == self.STATE_FINALE_CONVERGE:
                        self.transition_to(self.STATE_AUTHORIZED)
                    elif self.state == self.STATE_AUTHORIZED:
                        self.obs.switch_to_gimmick_scene()

        self.stream_server.stop()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    app = ThreeVIPInaugurationApp(CONFIG)
    app.run()
