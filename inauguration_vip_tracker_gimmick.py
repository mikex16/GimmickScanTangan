"""
Inauguration 5-Stage VIP Auto-Tracker, Palm Scan & Face Confirmation Gimmick
============================================================================
Exact 5-Step Flow:
1. NORMAL VIDEO:
   - Clean 1.0x camera feed with NO HUD overlays while the VIP walks on stage.
2. PRESS "Y" FOR READY (30% Zoom + Hidden Face Recognition Auto-Follow + Special HUD):
   - Operator presses [Y].
   - System smoothly zooms in 30% (1.30x) and uses background Face Recognition to
     automatically pan and follow the VIP wherever they move on stage!
   - Displays a sleek Special Target-Tracking HUD (dynamic compass/yaw rulers,
     corner tactical frame, and subtle tracking telemetry).
3. SHOW PALM OF HAND (Zoom to Hand + Hand Scanning HUD):
   - When the VIP raises an open palm, the camera smoothly zooms in (2.30x) to the
     palm and runs the Hand Biometric Scanning HUD (0% -> 100%).
4. CONFIRMING WITH FACE RECOGNITION HUD:
   - Once the palm is scanned, the camera smoothly pans & zooms (1.85x) to the VIP's
     face and activates the 3D Face Recognition Confirmation HUD (3D facial mesh,
     dual iris/retinal lock, laser scanline, 0% -> 100%).
5. ACCESS GRANTED & TRANSITION TO OBS VIDEO:
   - Displays "ACCESS GRANTED" with an emerald shockwave & cyber-shutter transition
     and triggers OBS Studio to switch to the "GimmickVideo" scene (using the
     transparent Stinger video: obs_stinger_transition.webm).

Direct OBS Stream Endpoints (Port 5050):
- Live Camera + HUD Feed : http://localhost:5050/camera  (or /video_feed)
- GimmickVideo Overlay   : http://localhost:5050/gimmick_hud

Hotkeys:
- [Y]     : Activate Step 2 (Ready Mode: 30% Zoom + Auto-Follow VIP + Special HUD)
- [H]     : Toggle Special HUD visibility during Step 2 (Stealth HUD vs 100% Hidden)
- [SPACE] : Manual Override (simulates palm/face detection if stage lighting is tricky)
- [ENTER] : Force advance to next step (1 -> 2 -> 3 -> 4 -> 5 -> OBS Scene Switch)
- [R]     : Reset back to Step 1 (Normal Video)
- [F]     : Toggle Fullscreen
- [D]     : Toggle operator debug bar (local preview only; OBS stream is always clean)
- [Q/ESC] : Quit
"""

import math
import os
import random
import socket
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

    # Zoom levels per stage
    normal_zoom: float = 1.00               # Step 1: Normal Video (1.0x)
    ready_track_zoom: float = 1.30          # Step 2: Press 'Y' -> 30% Zoom (1.30x) following VIP
    palm_scan_zoom: float = 2.30            # Step 3: Zoom to palm of hand (2.30x)
    face_confirm_zoom: float = 1.85         # Step 4: Zoom to face for confirmation (1.85x)

    # Smoothing speeds (lower = more cinematic glide)
    zoom_smoothing: float = 0.08
    track_pan_smoothing: float = 0.09       # Smooth camera follow speed as person walks around
    lock_pan_smoothing: float = 0.13        # Pan speed when locking onto palm/face

    # Stage Durations (Seconds)
    hand_scan_seconds: float = 4.2          # Step 3 duration: Hand scanning HUD
    face_confirm_seconds: float = 4.2       # Step 4 duration: Confirming with Face Recognition HUD
    access_granted_hold_seconds: float = 1.6  # Step 5: Show ACCESS GRANTED before OBS switches scene
    tracking_grace_seconds: float = 1.0

    # Titles
    event_title: str = "INAUGURATION BIOMETRIC COMMAND SYSTEM"
    officiant_title: str = "KEYNOTE OFFICIANT"
    require_raised_hand: bool = True
    min_extended_fingers: int = 4

    # OBS WebSocket v5 Settings
    obs_enabled: bool = True
    obs_host: str = "localhost"
    obs_port: int = 4455
    obs_password: str = ""                  # Put OBS WebSocket password here (or disable auth in OBS)
    obs_scan_scene: str = "Scanning"        # Scene 1: Live Camera & Biometric Scan
    obs_target_scene: str = "GimmickVideo"  # Scene 2: 10-to-0 Countdown HUD
    obs_actual_video_scene: str = "Video"   # Scene 3: Actual Inauguration Video (Video Sebenar)
    obs_countdown_seconds: float = 10.0     # Countdown duration in Scene 2 before switching to Scene 3

    # Direct OBS Stream Server
    stream_server_enabled: bool = True
    stream_host: str = "127.0.0.1"
    stream_port: int = 5050
    jpeg_quality: int = 85

    # Model, Overlay & Stinger Paths
    base_dir: str = os.path.dirname(os.path.abspath(__file__))
    hand_model_path: str = os.path.join(base_dir, "hand_landmarker.task")
    face_model_path: str = os.path.join(base_dir, "face_landmarker.task")
    gimmick_hud_html_path: str = os.path.join(base_dir, "gimmick_hud_overlay.html")
    stinger1_path: str = os.path.join(base_dir, "obs_stinger_transition.webm").replace("\\", "/")
    stinger2_path: str = os.path.join(base_dir, "obs_stinger_scene3.webm").replace("\\", "/")


CONFIG = Config()

# Hand & Face Landmark Indices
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
LEFT_EYE_INDICES = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7, 33]
RIGHT_EYE_INDICES = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382, 362]
LEFT_EYEBROW_INDICES = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
RIGHT_EYEBROW_INDICES = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
NOSE_BRIDGE_INDICES = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2]
LIPS_OUTER_INDICES = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61]
FACE_TECH_LINKS = [
    (10, 151), (151, 9), (9, 168), (103, 151), (332, 151),
    (33, 50), (50, 205), (205, 61), (263, 280), (280, 425), (425, 291),
    (133, 168), (362, 168), (4, 50), (4, 280), (61, 152), (291, 152),
    (234, 50), (454, 280), (172, 152), (397, 152),
]


# ==============================================================================
# OBS CONTROLLER & DIRECT STREAM SERVER
# ==============================================================================
class OBSController:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.client = None
        self.connected = False
        self._scene3_lock = threading.Lock()
        self._scene3_seq = 0
        self._scene3_fired_for_seq = -1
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
            print(f"[OBS] Not connected ({exc}). Running in simulation mode until connected.")
            return False

    def _set_stinger_file(self, stinger_path: str, transition_point_ms: int = 850, prefer_name: str = "Gimmick") -> None:
        if not self.connected or self.client is None:
            return
        if not os.path.exists(stinger_path):
            return
        try:
            transitions = self.client.get_scene_transition_list().transitions
            stinger_names = [
                t["transitionName"]
                for t in transitions
                if t.get("transitionKind") == "obs_stinger_transition"
            ]
            chosen = None
            if prefer_name in stinger_names:
                chosen = prefer_name
            elif stinger_names:
                chosen = stinger_names[0]
            if chosen:
                self.client.set_current_scene_transition(chosen)
        except Exception:
            pass
        try:
            self.client.set_current_scene_transition_settings(
                {"path": stinger_path.replace("\\", "/"), "transition_point": transition_point_ms},
                True,
            )
        except Exception as exc:
            print(f"[OBS] Note setting stinger file: {exc}")

    def _refresh_countdown_browser_sources(self) -> None:
        if not self.connected or self.client is None:
            return
        try:
            for inp in self.client.get_input_list().inputs:
                if inp.get("unversionedInputKind") == "browser_source":
                    name = inp.get("inputName", "")
                    s = self.client.get_input_settings(name).input_settings
                    url = s.get("url", "")
                    if "gimmick_hud" in url:
                        self.client.press_input_properties_button(name, "refreshnocache")
        except Exception:
            pass

    def switch_to_scan_scene(self) -> bool:
        """Switches OBS back to Scene 1 (Scanning)."""
        with self._scene3_lock:
            self._scene3_seq += 1  # Cancel any pending Scene 3 countdown timer
        if not self.cfg.obs_enabled:
            return False
        if not self.connected:
            self.connect()
        if self.connected and self.client is not None:
            try:
                self._set_stinger_file(self.cfg.stinger1_path, 850)
                self.client.set_current_program_scene(self.cfg.obs_scan_scene)
                print(f"[OBS] >>> Switched OBS to Scene 1: '{self.cfg.obs_scan_scene}' <<<")
                return True
            except Exception as exc:
                print(f"[OBS] Could not switch to '{self.cfg.obs_scan_scene}': {exc}")
        return False

    def switch_to_gimmick_scene(self) -> bool:
        """
        Transitions OBS from Scene 1 (Scanning) -> Scene 2 (GimmickVideo Countdown 10..0)
        using Stinger 1, and arms automatic transition to Scene 3 (Actual Video) when countdown hits 0.
        """
        if not self.cfg.obs_enabled:
            return False
        if not self.connected:
            self.connect()

        with self._scene3_lock:
            self._scene3_seq += 1
            current_seq = self._scene3_seq

        ok = False
        if self.connected and self.client is not None:
            try:
                self._set_stinger_file(self.cfg.stinger1_path, 850, prefer_name="Gimmick")
                self._refresh_countdown_browser_sources()
                self.client.set_current_program_scene(self.cfg.obs_target_scene)
                print(
                    f"[OBS] >>> Transitioned to Scene 2 (Countdown): '{self.cfg.obs_target_scene}' (Stinger 1) <<<"
                )
                ok = True
            except Exception as exc:
                print(f"[OBS] Failed to switch to Scene 2 '{self.cfg.obs_target_scene}': {exc}")
        else:
            print(f"[OBS-SIM] >>> Would transition to Scene 2 '{self.cfg.obs_target_scene}' now! <<<")

        # Start backup timer so even if Browser Source doesn't fire /trigger_scene3, Python switches at 0
        def _countdown_watchdog(seq_id: int, wait_sec: float):
            time.sleep(wait_sec)
            with self._scene3_lock:
                if seq_id != self._scene3_seq or self._scene3_fired_for_seq == seq_id:
                    return
            print("[OBS] Countdown watchdog timer completed -> switching to Scene 3 (Actual Video)!")
            self.switch_to_actual_video_scene(from_seq=seq_id)

        wait_total = max(1.0, float(self.cfg.obs_countdown_seconds)) + 1.15
        threading.Thread(target=_countdown_watchdog, args=(current_seq, wait_total), daemon=True).start()
        return ok

    def switch_to_actual_video_scene(self, from_seq: Optional[int] = None) -> bool:
        """
        Transitions OBS from Scene 2 (Countdown 0) -> Scene 3 (Actual Video / 'Video')
        using Stinger 2 (obs_stinger_scene3.webm).
        """
        with self._scene3_lock:
            target_seq = from_seq if from_seq is not None else self._scene3_seq
            if from_seq is not None and self._scene3_fired_for_seq == target_seq:
                return True
            self._scene3_fired_for_seq = target_seq

        if not self.cfg.obs_enabled:
            return False
        if not self.connected:
            self.connect()

        if self.connected and self.client is not None:
            try:
                self._set_stinger_file(self.cfg.stinger2_path, 850, prefer_name="Nexxt")
                self.client.set_current_program_scene(self.cfg.obs_actual_video_scene)
                print(
                    f"[OBS] >>> Countdown 0! Transitioned to Scene 3 (Actual Video): '{self.cfg.obs_actual_video_scene}' (Stinger 2) <<<"
                )
                return True
            except Exception as exc:
                print(f"[OBS] Failed to switch to Scene 3 '{self.cfg.obs_actual_video_scene}': {exc}")
                return False
        else:
            print(
                f"[OBS-SIM] >>> Would transition to Scene 3 '{self.cfg.obs_actual_video_scene}' (Stinger 2) now! <<<"
            )
            return False


class _ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class _ThreadedHTTPServerV6(_ThreadedHTTPServer):
    address_family = socket.AF_INET6


class OBSStreamServer:
    def __init__(self, cfg: Config, obs_controller: Optional[OBSController] = None):
        self.cfg = cfg
        self.obs_controller = obs_controller
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._latest_jpeg: Optional[bytes] = self._make_standby_jpeg()
        self._frame_seq: int = 1
        self._server: Optional[_ThreadedHTTPServer] = None
        self._server_v6: Optional[_ThreadedHTTPServerV6] = None
        self._running = False

    def _make_standby_jpeg(self) -> bytes:
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        cv2.putText(
            img,
            "INAUGURATION STREAM SERVER ONLINE - INITIALIZING CAMERA...",
            (180, 360),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 240, 0),
            2,
            cv2.LINE_AA,
        )
        _, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return buf.tobytes()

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
                self._cond.wait(timeout=0.25)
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
                        "<title>Inauguration Live Camera Stream</title>"
                        "<style>*{margin:0;padding:0;overflow:hidden;background:#000;}"
                        "canvas{width:100vw;height:100vh;object-fit:contain;display:block;}</style>"
                        "</head><body>"
                        "<canvas id='c' width='1280' height='720'></canvas>"
                        "<script>"
                        "const canvas = document.getElementById('c');"
                        "const ctx = canvas.getContext('2d');"
                        "const img = new Image();"
                        "let busy = false;"
                        "function pull() {"
                        "  if (busy) return;"
                        "  busy = true;"
                        "  img.src = '/frame.jpg?t=' + performance.now();"
                        "}"
                        "img.onload = () => {"
                        "  if (canvas.width !== img.naturalWidth || canvas.height !== img.naturalHeight) {"
                        "    canvas.width = img.naturalWidth || 1280;"
                        "    canvas.height = img.naturalHeight || 720;"
                        "  }"
                        "  ctx.drawImage(img, 0, 0);"
                        "  busy = false;"
                        "  requestAnimationFrame(pull);"
                        "};"
                        "img.onerror = () => { busy = false; setTimeout(pull, 120); };"
                        "pull();"
                        "</script></body></html>"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                elif route == "/frame.jpg":
                    with outer._cond:
                        jpg = outer._latest_jpeg
                    if jpg is None:
                        self.send_error(503, "No frame")
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.end_headers()
                    try:
                        self.wfile.write(jpg)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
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
                                time.sleep(0.03)
                                continue
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                            self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                elif route == "/gimmick_hud":
                    if os.path.exists(outer.cfg.gimmick_hud_html_path):
                        with open(outer.cfg.gimmick_hud_html_path, "rb") as f:
                            data = f.read()
                        self.send_response(200)
                        self.send_header("Content-Type", "text/html; charset=utf-8")
                        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                    else:
                        self.send_error(404, "gimmick_hud_overlay.html not found")
                elif route == "/trigger_scene3":
                    if outer.obs_controller is not None:
                        threading.Thread(
                            target=outer.obs_controller.switch_to_actual_video_scene, daemon=True
                        ).start()
                    body = b'{"status":"ok","scene3_triggered":true}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_error(404, "Not Found")

            def do_POST(self):
                self.do_GET()

        # Bind explicitly to 127.0.0.1 (IPv4 localhost) and ::1 (IPv6 localhost)
        self._running = True
        try:
            self._server = _ThreadedHTTPServer(("127.0.0.1", self.cfg.stream_port), Handler)
            threading.Thread(target=self._server.serve_forever, daemon=True).start()
            print(f"[STREAM] Direct OBS Camera Stream : http://localhost:{self.cfg.stream_port}/camera")
            print(f"[STREAM] GimmickVideo HUD Overlay : http://localhost:{self.cfg.stream_port}/gimmick_hud")
        except Exception as exc:
            print(f"[STREAM] Could not start IPv4 HTTP stream server: {exc}")

        try:
            self._server_v6 = _ThreadedHTTPServerV6(("::1", self.cfg.stream_port), Handler)
            threading.Thread(target=self._server_v6.serve_forever, daemon=True).start()
        except Exception:
            pass

    def stop(self) -> None:
        self._running = False
        with self._cond:
            self._cond.notify_all()
        for srv in (self._server, self._server_v6):
            if srv is not None:
                try:
                    srv.server_close()
                except Exception:
                    pass


# ==============================================================================
# DETECTION & DIGITAL ZOOM HELPERS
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


def is_open_raised_palm(landmarks, min_fingers: int = 4) -> bool:
    wrist = landmarks[0]
    middle_mcp = landmarks[9]
    if middle_mcp.y >= wrist.y:
        return False
    if math.hypot(middle_mcp.x - wrist.x, middle_mcp.y - wrist.y) < 0.035:
        return False

    extended = 0
    t_tip = math.hypot(landmarks[4].x - landmarks[17].x, landmarks[4].y - landmarks[17].y)
    t_mcp = math.hypot(landmarks[2].x - landmarks[17].x, landmarks[2].y - landmarks[17].y)
    if t_tip > t_mcp * 1.14:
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
# STAGE HUD RENDERERS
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


def draw_step2_special_tracking_hud(
    canvas: np.ndarray,
    tracked_pt: Tuple[int, int],
    tracked_radius: int,
    raw_cam_cx: float,
    raw_cam_cy: float,
    current_zoom: float,
    face_locked: bool,
    now: float,
) -> None:
    """
    Step 2 Special HUD (when operator presses 'Y'):
    - 30% Zoom (1.30x)
    - Hidden Face Recognition (no intrusive face mesh lines over the VIP's face yet!)
    - Sleek tactical perimeter HUD, moving azimuth/elevation rulers that respond to VIP
      movement, and a stealth target-lock bracket that follows the person!
    """
    overlay = canvas.copy()
    h, w = canvas.shape[:2]
    tx, ty = tracked_pt

    cyan = (255, 240, 0)
    gold = (0, 200, 255)
    emerald = (110, 255, 80)
    white = (245, 245, 245)

    # 1. Outer Tactical Viewport Frame Corners
    pad = 24
    clen = 48
    for bx, by, dx, dy in [
        (pad, pad, 1, 1),
        (w - pad, pad, -1, 1),
        (pad, h - pad, 1, -1),
        (w - pad, h - pad, -1, -1),
    ]:
        cv2.line(overlay, (bx, by), (bx + dx * clen, by), cyan, 2, cv2.LINE_AA)
        cv2.line(overlay, (bx, by), (bx, by + dy * clen), cyan, 2, cv2.LINE_AA)

    # 2. Dynamic Top Azimuth Compass Ruler (shifts as person walks left/right)
    ruler_y = 38
    offset_x = int((raw_cam_cx - w / 2.0) * 1.5)
    for tick_x in range(w // 2 - 360, w // 2 + 380, 30):
        rx = tick_x - (offset_x % 30)
        is_major = ((tick_x + offset_x) // 30) % 3 == 0
        th = 12 if is_major else 6
        cv2.line(overlay, (rx, ruler_y), (rx, ruler_y + th), cyan, 1, cv2.LINE_AA)
    # Center caret
    cv2.line(overlay, (w // 2, ruler_y + 16), (w // 2 - 6, ruler_y + 24), gold, 2, cv2.LINE_AA)
    cv2.line(overlay, (w // 2, ruler_y + 16), (w // 2 + 6, ruler_y + 24), gold, 2, cv2.LINE_AA)

    # 3. Dynamic Right Elevation Ruler (shifts as person moves up/down)
    ruler_x = w - 34
    offset_y = int((raw_cam_cy - h / 2.0) * 1.5)
    for tick_y in range(h // 2 - 210, h // 2 + 230, 30):
        ry = tick_y - (offset_y % 30)
        th = 12 if ((tick_y + offset_y) // 30) % 3 == 0 else 6
        cv2.line(overlay, (ruler_x - th, ry), (ruler_x, ry), cyan, 1, cv2.LINE_AA)

    # 4. Stealth Perimeter Target Bracket Following the VIP (clean face area inside!)
    box_half = int(tracked_radius * 1.48)
    draw_corner_brackets(overlay, tx, ty, box_half, 30, emerald if face_locked else gold, 2)

    # Subtle outer rotating compass ticks around VIP without covering face
    r_outer = int(tracked_radius * 1.65)
    rot = (now * 25.0) % 360.0
    for a in range(0, 360, 45):
        cv2.ellipse(overlay, (tx, ty), (r_outer, r_outer), rot, a, a + 12, cyan, 1, cv2.LINE_AA)

    # Floating Subject Tracking Tag above bracket
    tag_x = max(40, min(w - 310, tx - box_half))
    tag_y = max(55, ty - box_half - 14)
    lock_txt = "TARGET LOCKED // AUTO-FOLLOW" if face_locked else "SEARCHING SUBJECT..."
    cv2.putText(
        overlay,
        f"VIP-TRACK [{int(raw_cam_cx):04d}, {int(raw_cam_cy):04d}]  {lock_txt}",
        (tag_x, tag_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        emerald if face_locked else gold,
        1,
        cv2.LINE_AA,
    )

    # 5. Top-Left & Bottom-Left Tactical Readouts
    cv2.putText(
        overlay,
        f"OPTICAL ZOOM: {current_zoom:.2f}x (+30% READY MODE)",
        (44, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        cyan,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        overlay,
        "STEALTH FACE-TRACKING: ACTIVE  |  AWAITING PALM GESTURE...",
        (44, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        white,
        1,
        cv2.LINE_AA,
    )

    cv2.addWeighted(overlay, 0.82, canvas, 0.18, 0, canvas)


def draw_step3_palm_scan_hud(
    canvas: np.ndarray,
    palm_pt: Tuple[int, int],
    palm_radius: int,
    zoomed_hand_landmarks: Optional[List[Tuple[int, int]]],
    progress: float,
    current_zoom: float,
    now: float,
) -> None:
    """Step 3 HUD: Zoom in to the hand and run the Hand Biometric Scanning HUD."""
    overlay = canvas.copy()
    h, w = canvas.shape[:2]
    px, py = palm_pt

    cyan = (255, 240, 0)
    gold = (0, 195, 255)
    white = (255, 255, 255)
    dark_bg = (22, 18, 10)

    cv2.rectangle(overlay, (0, 0), (w, 82), dark_bg, -1)
    cv2.rectangle(overlay, (0, h - 108), (w, h), dark_bg, -1)

    cv2.putText(overlay, CONFIG.event_title, (32, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.75, cyan, 2, cv2.LINE_AA)
    cv2.putText(
        overlay,
        "PHASE 1/2 : PALM BIOMETRIC ACQUISITION IN PROGRESS",
        (32, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        white,
        1,
        cv2.LINE_AA,
    )

    # Hand skeleton wireframe & nodes
    if zoomed_hand_landmarks and len(zoomed_hand_landmarks) == 21:
        for i, j in HAND_CONNECTIONS:
            cv2.line(overlay, zoomed_hand_landmarks[i], zoomed_hand_landmarks[j], cyan, 2, cv2.LINE_AA)
        for idx, pt in enumerate(zoomed_hand_landmarks):
            r = 7 if idx in (0, 4, 8, 12, 16, 20) else 5
            cv2.circle(overlay, pt, r, gold, -1, cv2.LINE_AA)
            cv2.circle(overlay, pt, r + 4, cyan, 1, cv2.LINE_AA)

    r1 = int(palm_radius * 1.15)
    r2 = int(palm_radius * 1.48)
    rot1 = (now * 82.0) % 360.0
    rot2 = (-now * 58.0) % 360.0

    for a in range(0, 360, 90):
        cv2.ellipse(overlay, (px, py), (r1, r1), rot1, a, a + 62, cyan, 2, cv2.LINE_AA)
    for a in range(0, 360, 120):
        cv2.ellipse(overlay, (px, py), (r2, r2), rot2, a, a + 82, gold, 3, cv2.LINE_AA)

    cv2.ellipse(overlay, (px, py), (r2 + 12, r2 + 12), -90, 0, int(360 * progress), cyan, 4, cv2.LINE_AA)

    # Laser scanline sweeping across palm
    sweep = math.sin(now * 4.8)
    scan_y = int(py + sweep * r2)
    cv2.line(overlay, (max(20, px - r2), scan_y), (min(w - 20, px + r2), scan_y), (180, 255, 255), 3, cv2.LINE_AA)

    draw_corner_brackets(overlay, px, py, int(r2 * 1.18), 34, gold, 2)

    # Side telemetry panel
    panel_x = min(w - 360, px + r2 + 35) if px < w * 0.58 else max(30, px - r2 - 355)
    panel_y = max(105, min(h - 260, py - 80))
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + 325, panel_y + 135), (28, 22, 10), -1)
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + 325, panel_y + 135), cyan, 2)

    lines = [
        "PHASE 1 : PALM BIOMETRIC SCAN",
        f"OPTICAL ZOOM : {current_zoom:.2f}x",
        f"VASCULAR KEY : {min(99.9, 65.0 + progress * 34.9):05.2f}%",
        f"HAND STATUS  : SCANNING ({int(progress * 100):02d}%)",
    ]
    for i, text in enumerate(lines):
        cv2.putText(
            overlay,
            text,
            (panel_x + 14, panel_y + 28 + i * 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            white if i == 0 else (cyan if i == 3 else gold),
            2 if i in (0, 3) else 1,
            cv2.LINE_AA,
        )

    # Bottom progress bar
    bar_w, bar_h = int(w * 0.58), 24
    bar_x, bar_y = (w - bar_w) // 2, h - 60
    lbl = f"SCANNING PALM GEOMETRY & VASCULAR SIGNATURE ({int(progress * 100)}%)"
    ts, _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    cv2.putText(overlay, lbl, ((w - ts[0]) // 2, bar_y - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.62, cyan, 2, cv2.LINE_AA)
    cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), cyan, 2)
    fill_w = int((bar_w - 6) * progress)
    if fill_w > 0:
        cv2.rectangle(overlay, (bar_x + 3, bar_y + 3), (bar_x + 3 + fill_w, bar_y + bar_h - 3), cyan, -1)

    cv2.addWeighted(overlay, 0.86, canvas, 0.14, 0, canvas)


def _draw_polyline(
    img: np.ndarray, pts: List[Tuple[int, int]], indices: List[int], color: Tuple[int, int, int], thickness: int = 1
) -> None:
    for i in range(len(indices) - 1):
        i1, i2 = indices[i], indices[i + 1]
        if i1 < len(pts) and i2 < len(pts):
            cv2.line(img, pts[i1], pts[i2], color, thickness, cv2.LINE_AA)


def draw_step4_and_5_face_confirm_hud(
    canvas: np.ndarray,
    face_pt: Tuple[int, int],
    face_radius: int,
    zoomed_face_landmarks: Optional[List[Tuple[int, int]]],
    progress: float,
    now: float,
    is_authorized: bool = False,
    auth_elapsed: float = 0.0,
) -> None:
    """
    Step 4 & Step 5 HUD:
    - Step 4: Confirming with 3D Face Recognition HUD
    - Step 5: ACCESS GRANTED + animated Stinger Transition effect on screen!
    """
    overlay = canvas.copy()
    h, w = canvas.shape[:2]
    fx, fy = face_pt

    primary = (110, 255, 80) if is_authorized else (255, 240, 0)
    secondary = (80, 225, 50) if is_authorized else (0, 195, 255)
    white = (255, 255, 255)
    dark_bg = (22, 18, 10)

    cv2.rectangle(overlay, (0, 0), (w, 84), dark_bg, -1)
    cv2.rectangle(overlay, (0, h - 108), (w, h), dark_bg, -1)

    cv2.putText(overlay, CONFIG.event_title, (32, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.75, primary, 2, cv2.LINE_AA)
    cv2.putText(
        overlay,
        "[OK] PALM BIOMETRIC VERIFIED  ->  CONFIRMING IDENTITY WITH 3D FACE RECOGNITION",
        (32, 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (110, 255, 80) if is_authorized else white,
        1,
        cv2.LINE_AA,
    )

    # 1. 3D Face Recognition Mesh & Retinal Locks
    if zoomed_face_landmarks and len(zoomed_face_landmarks) >= 468:
        for i1, i2 in FACE_TECH_LINKS:
            cv2.line(overlay, zoomed_face_landmarks[i1], zoomed_face_landmarks[i2], primary, 1, cv2.LINE_AA)

        _draw_polyline(overlay, zoomed_face_landmarks, FACE_OVAL_INDICES, primary, 2)
        _draw_polyline(overlay, zoomed_face_landmarks, LEFT_EYEBROW_INDICES, secondary, 2)
        _draw_polyline(overlay, zoomed_face_landmarks, RIGHT_EYEBROW_INDICES, secondary, 2)
        _draw_polyline(overlay, zoomed_face_landmarks, LEFT_EYE_INDICES, primary, 1)
        _draw_polyline(overlay, zoomed_face_landmarks, RIGHT_EYE_INDICES, primary, 1)
        _draw_polyline(overlay, zoomed_face_landmarks, NOSE_BRIDGE_INDICES, secondary, 2)
        _draw_polyline(overlay, zoomed_face_landmarks, LIPS_OUTER_INDICES, primary, 1)

        for idx in [10, 152, 234, 454, 4, 168, 61, 291, 50, 280, 172, 397]:
            cv2.circle(overlay, zoomed_face_landmarks[idx], 4, secondary, -1, cv2.LINE_AA)
            cv2.circle(overlay, zoomed_face_landmarks[idx], 7, primary, 1, cv2.LINE_AA)

        l_iris = zoomed_face_landmarks[468] if len(zoomed_face_landmarks) > 468 else zoomed_face_landmarks[33]
        r_iris = zoomed_face_landmarks[473] if len(zoomed_face_landmarks) > 473 else zoomed_face_landmarks[263]
        for ex, ey in (l_iris, r_iris):
            cv2.circle(overlay, (ex, ey), 16, secondary, 1, cv2.LINE_AA)
            cv2.circle(overlay, (ex, ey), 4, primary, -1, cv2.LINE_AA)
            cv2.line(overlay, (ex - 22, ey), (ex - 10, ey), primary, 1, cv2.LINE_AA)
            cv2.line(overlay, (ex + 10, ey), (ex + 22, ey), primary, 1, cv2.LINE_AA)

    # 2. Rotating Face Reticle & Laser Scanline
    r1 = int(face_radius * 1.18)
    r2 = int(face_radius * 1.42)
    rot1 = (now * 62.0) % 360.0
    rot2 = (-now * 42.0) % 360.0

    for a in range(0, 360, 90):
        cv2.ellipse(overlay, (fx, fy), (r1, r1), rot1, a, a + 58, primary, 2, cv2.LINE_AA)
    for a in range(0, 360, 120):
        cv2.ellipse(overlay, (fx, fy), (r2, r2), rot2, a, a + 75, secondary, 2, cv2.LINE_AA)

    cv2.ellipse(overlay, (fx, fy), (r2 + 10, r2 + 10), -90, 0, int(360 * progress), primary, 4, cv2.LINE_AA)
    draw_corner_brackets(overlay, fx, fy, int(r2 * 1.12), 40, secondary, 2)

    if not is_authorized:
        sweep = math.sin(now * 4.2)
        scan_y = int(fy + sweep * r1)
        cv2.line(overlay, (max(20, fx - r2), scan_y), (min(w - 20, fx + r2), scan_y), (180, 255, 255), 3, cv2.LINE_AA)

    # 3. Side Telemetry Panel
    panel_x = min(w - 375, fx + r2 + 30) if fx < w * 0.56 else max(25, fx - r2 - 365)
    panel_y = max(105, min(h - 285, fy - 95))
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + 345, panel_y + 175), (26, 20, 10), -1)
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + 345, panel_y + 175), primary, 2)

    rng = random.Random(int(now * 10))
    lines = [
        f"SUBJECT  : {CONFIG.officiant_title}",
        "PALM SCAN: VERIFIED [OK]",
        "FACE ID  : 3D TOPOLOGY + RETINAL",
        f"AUTH KEY : 0x{rng.getrandbits(32):08X}",
        f"CONFIRMED: {min(99.96, 75.0 + progress * 24.96):05.2f}%",
        "DECISION : ACCESS GRANTED" if is_authorized else f"CONFIRMING: {int(progress * 100):02d}%",
    ]
    for i, text in enumerate(lines):
        col = white if i == 0 else ((110, 255, 80) if i == 1 or (i == 5 and is_authorized) else secondary)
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

    # 4. Bottom Progress Bar
    bar_w, bar_h = int(w * 0.58), 24
    bar_x, bar_y = (w - bar_w) // 2, h - 60
    lbl = (
        "IDENTITY CONFIRMED  //  ACCESS GRANTED!!"
        if is_authorized
        else f"CONFIRMING WITH 3D FACE RECOGNITION HUD ({int(progress * 100)}%)"
    )
    ts, _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    cv2.putText(overlay, lbl, ((w - ts[0]) // 2, bar_y - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.62, primary, 2, cv2.LINE_AA)
    cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), primary, 2)
    fill_w = int((bar_w - 6) * progress)
    if fill_w > 0:
        cv2.rectangle(overlay, (bar_x + 3, bar_y + 3), (bar_x + 3 + fill_w, bar_y + bar_h - 3), primary, -1)

    # 5. Step 5: ACCESS GRANTED Banner + Expanding Shockwave Transition
    if is_authorized:
        # Expanding emerald shockwave ring from face center
        sw_prog = min(1.0, auth_elapsed / 1.2)
        sw_r = int(r1 + sw_prog * (w * 0.7))
        cv2.circle(overlay, (fx, fy), sw_r, primary, max(2, int(10 * (1.0 - sw_prog))), cv2.LINE_AA)

        bw, bh = 740, 108
        bx, by = (w - bw) // 2, int(h * 0.13)
        cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (12, 48, 14), -1)
        cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), primary, 3)

        m1 = "ACCESS GRANTED !!"
        m2 = "PALM & FACE CONFIRMED - TRANSITIONING TO INAUGURATION VIDEO"
        s1, _ = cv2.getTextSize(m1, cv2.FONT_HERSHEY_SIMPLEX, 1.25, 3)
        s2, _ = cv2.getTextSize(m2, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
        cv2.putText(overlay, m1, ((w - s1[0]) // 2, by + 48), cv2.FONT_HERSHEY_SIMPLEX, 1.25, primary, 3, cv2.LINE_AA)
        cv2.putText(overlay, m2, ((w - s2[0]) // 2, by + 84), cv2.FONT_HERSHEY_SIMPLEX, 0.56, white, 2, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.86, canvas, 0.14, 0, canvas)


# ==============================================================================
# MAIN 5-STAGE APPLICATION
# ==============================================================================
class FiveStageVIPTrackerApp:
    STATE_1_NORMAL = "1_NORMAL_VIDEO"
    STATE_2_READY_TRACK = "2_READY_30PCT_TRACKING"
    STATE_3_HAND_SCAN = "3_HAND_SCANNING_HUD"
    STATE_4_FACE_CONFIRM = "4_FACE_RECOGNITION_CONFIRM"
    STATE_5_ACCESS_GRANTED = "5_ACCESS_GRANTED"

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.obs = OBSController(cfg)
        self.stream_server = OBSStreamServer(cfg)

        self.state = self.STATE_1_NORMAL
        self.state_start_time = time.monotonic()
        self.last_hand_seen_time = 0.0
        self.last_face_seen_time = 0.0
        self.obs_triggered = False

        # Smoothed camera zoom & tracking coordinates
        self.current_zoom = cfg.normal_zoom
        self.cam_cx = cfg.frame_width / 2.0
        self.cam_cy = cfg.frame_height / 2.0
        self.target_radius_raw = 90.0

        # Last known person face position (used for auto-following in Step 2)
        self.person_cx = cfg.frame_width / 2.0
        self.person_cy = cfg.frame_height * 0.44
        self.person_radius = 85.0

        # Controls
        self.show_special_track_hud = True
        self.manual_override = False
        self.show_debug = True
        self.is_fullscreen = cfg.start_fullscreen

    def reset(self) -> None:
        print("[STATE] Resetting to Step 1: NORMAL VIDEO (Press 'Y' when ready).")
        self.state = self.STATE_1_NORMAL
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
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.45,
            min_tracking_confidence=0.45,
        )

        cap = cv2.VideoCapture(self.cfg.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.cfg.camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.frame_height)

        window_name = "5-Stage VIP Tracker Gimmick (Press 'Y' for Ready)"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, self.cfg.frame_width, self.cfg.frame_height)
        if self.is_fullscreen:
            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        print("\n=====================================================================")
        print(" 5-STAGE VIP AUTO-TRACKER & DUAL-BIOMETRIC INAUGURATION GIMMICK")
        print("---------------------------------------------------------------------")
        print(" 1. Starts in NORMAL VIDEO (Clean 1.0x camera feed).")
        print(" 2. Press [Y] -> Zooms 30% (1.30x) + Hidden Face Auto-Follow + Special HUD.")
        print(" 3. VIP shows Palm -> Zooms to Hand (2.30x) + Hand Scanning HUD.")
        print(" 4. Confirming with 3D Face Recognition HUD (1.85x).")
        print(" 5. ACCESS GRANTED -> Transitions OBS to: " + self.cfg.obs_target_scene)
        print("---------------------------------------------------------------------")
        print(" Controls: [Y] Ready Mode | [H] Toggle Special HUD | [SPACE] Override")
        print("           [ENTER] Next Step | [R] Reset | [F] Fullscreen | [D] Debug")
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

                # Always run background face detection when not in Step 1 so camera can follow VIP
                raw_face = None
                face_detected = False
                if self.state != self.STATE_1_NORMAL:
                    face_res = face_landmarker.detect_for_video(mp_image, timestamp_ms)
                    if face_res.face_landmarks:
                        raw_face = face_res.face_landmarks[0]
                        face_detected = True
                        self.last_face_seen_time = now
                        fx, fy, fr = compute_face_center_and_radius(raw_face, w, h)
                        self.person_cx += (fx - self.person_cx) * 0.25
                        self.person_cy += (fy - self.person_cy) * 0.25
                        self.person_radius += (fr - self.person_radius) * 0.20

                # Run hand detection in Step 2 (Ready) and Step 3 (Hand Scan)
                raw_hand = None
                hand_detected = False
                if self.state in (self.STATE_2_READY_TRACK, self.STATE_3_HAND_SCAN):
                    hand_res = hand_landmarker.detect_for_video(mp_image, timestamp_ms)
                    if hand_res.hand_landmarks:
                        cand = hand_res.hand_landmarks[0]
                        if not self.cfg.require_raised_hand or is_open_raised_palm(
                            cand, self.cfg.min_extended_fingers
                        ):
                            raw_hand = cand
                            hand_detected = True
                            self.last_hand_seen_time = now

                if self.manual_override:
                    hand_detected = True
                    face_detected = True
                    self.last_hand_seen_time = now
                    self.last_face_seen_time = now

                hand_active = (now - self.last_hand_seen_time) <= self.cfg.tracking_grace_seconds
                face_active = (now - self.last_face_seen_time) <= (self.cfg.tracking_grace_seconds + 0.5)
                elapsed = now - self.state_start_time

                # --------------------------------------------------------------
                # 5-STAGE STATE MACHINE & CAMERA FOLLOW LOGIC
                # --------------------------------------------------------------
                if self.state == self.STATE_1_NORMAL:
                    # Step 1: Normal clean video at 1.0x zoom
                    self.current_zoom += (self.cfg.normal_zoom - self.current_zoom) * self.cfg.zoom_smoothing
                    self.cam_cx += (w / 2.0 - self.cam_cx) * 0.08
                    self.cam_cy += (h / 2.0 - self.cam_cy) * 0.08

                elif self.state == self.STATE_2_READY_TRACK:
                    # Step 2: Zoom 30% (1.30x) and follow the VIP using hidden face recognition!
                    self.current_zoom += (
                        self.cfg.ready_track_zoom - self.current_zoom
                    ) * self.cfg.zoom_smoothing
                    self.cam_cx += (self.person_cx - self.cam_cx) * self.cfg.track_pan_smoothing
                    self.cam_cy += (self.person_cy - self.cam_cy) * self.cfg.track_pan_smoothing
                    self.target_radius_raw += (self.person_radius - self.target_radius_raw) * 0.15

                    # When the VIP shows their palm -> transition to Step 3 (Hand Scan)
                    if hand_detected:
                        self.transition_to(self.STATE_3_HAND_SCAN)

                elif self.state == self.STATE_3_HAND_SCAN:
                    # Step 3: Zoom to the palm of the hand & run Hand Scanning HUD
                    if raw_hand is not None:
                        px, py, pr = compute_palm_center_and_radius(raw_hand, w, h)
                        self.cam_cx += (px - self.cam_cx) * self.cfg.lock_pan_smoothing
                        self.cam_cy += (py - self.cam_cy) * self.cfg.lock_pan_smoothing
                        self.target_radius_raw += (pr - self.target_radius_raw) * 0.18

                    progress = min(1.0, elapsed / self.cfg.hand_scan_seconds)
                    if not hand_active and not self.manual_override and progress < 0.55:
                        # Hand lowered early -> return to Step 2 Ready Tracking mode!
                        self.transition_to(self.STATE_2_READY_TRACK)
                    else:
                        desired_zoom = self.cfg.ready_track_zoom + (
                            self.cfg.palm_scan_zoom - self.cfg.ready_track_zoom
                        ) * min(1.0, progress * 1.35)
                        self.current_zoom += (desired_zoom - self.current_zoom) * max(
                            self.cfg.zoom_smoothing, 0.12
                        )
                        if elapsed >= self.cfg.hand_scan_seconds:
                            self.transition_to(self.STATE_4_FACE_CONFIRM)

                elif self.state == self.STATE_4_FACE_CONFIRM:
                    # Step 4: Smoothly pan & zoom to face for Face Recognition Confirmation HUD
                    self.cam_cx += (self.person_cx - self.cam_cx) * self.cfg.lock_pan_smoothing
                    self.cam_cy += (self.person_cy - self.cam_cy) * self.cfg.lock_pan_smoothing
                    self.target_radius_raw += (self.person_radius - self.target_radius_raw) * 0.18
                    self.current_zoom += (
                        self.cfg.face_confirm_zoom - self.current_zoom
                    ) * self.cfg.zoom_smoothing

                    if not face_active and elapsed < 1.0:
                        self.state_start_time = now - 0.2

                    if elapsed >= self.cfg.face_confirm_seconds:
                        self.transition_to(self.STATE_5_ACCESS_GRANTED)

                elif self.state == self.STATE_5_ACCESS_GRANTED:
                    # Step 5: Display ACCESS GRANTED & trigger OBS Stinger transition to GimmickVideo
                    self.cam_cx += (self.person_cx - self.cam_cx) * self.cfg.lock_pan_smoothing
                    self.cam_cy += (self.person_cy - self.cam_cy) * self.cfg.lock_pan_smoothing
                    self.current_zoom += (
                        self.cfg.face_confirm_zoom - self.current_zoom
                    ) * self.cfg.zoom_smoothing

                    if not self.obs_triggered and elapsed >= self.cfg.access_granted_hold_seconds:
                        self.obs_triggered = True
                        self.obs.switch_to_gimmick_scene()

                # --------------------------------------------------------------
                # RENDER ZOOMED VIEWPORT & STAGE HUD
                # --------------------------------------------------------------
                display_frame, crop_rect = apply_digital_zoom(
                    frame, self.cam_cx, self.cam_cy, self.current_zoom
                )

                focus_pt = raw_to_zoomed_pt(self.cam_cx, self.cam_cy, crop_rect, w, h)
                focus_radius = int(self.target_radius_raw * self.current_zoom)

                if self.state == self.STATE_1_NORMAL:
                    # Step 1: 100% clean normal video on OBS broadcast feed
                    pass

                elif self.state == self.STATE_2_READY_TRACK:
                    if self.show_special_track_hud:
                        tracked_pt = raw_to_zoomed_pt(
                            self.person_cx, self.person_cy, crop_rect, w, h
                        )
                        draw_step2_special_tracking_hud(
                            display_frame,
                            tracked_pt,
                            int(self.person_radius * self.current_zoom),
                            self.cam_cx,
                            self.cam_cy,
                            self.current_zoom,
                            face_active,
                            now,
                        )

                elif self.state == self.STATE_3_HAND_SCAN:
                    progress = min(1.0, (now - self.state_start_time) / self.cfg.hand_scan_seconds)
                    z_hand = None
                    if raw_hand is not None:
                        z_hand = [
                            raw_to_zoomed_pt(lm.x * w, lm.y * h, crop_rect, w, h) for lm in raw_hand
                        ]
                    draw_step3_palm_scan_hud(
                        display_frame,
                        focus_pt,
                        focus_radius,
                        z_hand,
                        progress,
                        self.current_zoom,
                        now,
                    )

                elif self.state == self.STATE_4_FACE_CONFIRM:
                    progress = min(
                        1.0, (now - self.state_start_time) / self.cfg.face_confirm_seconds
                    )
                    z_face = None
                    if raw_face is not None:
                        z_face = [
                            raw_to_zoomed_pt(lm.x * w, lm.y * h, crop_rect, w, h) for lm in raw_face
                        ]
                    draw_step4_and_5_face_confirm_hud(
                        display_frame,
                        focus_pt,
                        focus_radius,
                        z_face,
                        progress,
                        now,
                        is_authorized=False,
                    )

                elif self.state == self.STATE_5_ACCESS_GRANTED:
                    z_face = None
                    if raw_face is not None:
                        z_face = [
                            raw_to_zoomed_pt(lm.x * w, lm.y * h, crop_rect, w, h) for lm in raw_face
                        ]
                    draw_step4_and_5_face_confirm_hud(
                        display_frame,
                        focus_pt,
                        focus_radius,
                        z_face,
                        1.0,
                        now,
                        is_authorized=True,
                        auth_elapsed=now - self.state_start_time,
                    )

                # Send clean broadcast frame (without operator debug bar) directly to OBS
                self.stream_server.update_frame(display_frame)

                # Local operator debug footer (only shown in local OpenCV preview window)
                if self.show_debug:
                    obs_status = "OBS:CONNECTED" if self.obs.connected else "OBS:SIM/OFFLINE"
                    status_line = (
                        f"[{self.state}] Zoom:{self.current_zoom:.2f}x | {obs_status} | "
                        f"[Y] Ready(1.3x) [H] HideTrackHUD [SPACE] Override [ENTER] Next [R] Reset [D] HideDebug"
                    )
                    cv2.putText(
                        display_frame,
                        status_line,
                        (16, h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.43,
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
                elif key in (ord("y"), ord("Y")):
                    self.manual_override = False
                    self.transition_to(self.STATE_2_READY_TRACK)
                elif key in (ord("h"), ord("H")):
                    self.show_special_track_hud = not self.show_special_track_hud
                    print(f"[HUD] Step 2 Special Tracking HUD visible: {self.show_special_track_hud}")
                elif key in (ord("d"), ord("D")):
                    self.show_debug = not self.show_debug
                elif key in (ord("f"), ord("F")):
                    self.is_fullscreen = not self.is_fullscreen
                    prop = cv2.WINDOW_FULLSCREEN if self.is_fullscreen else cv2.WINDOW_NORMAL
                    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, prop)
                elif key == ord(" "):
                    self.manual_override = not self.manual_override
                    print(f"[CONTROL] Manual override: {self.manual_override}")
                    if self.manual_override and self.state == self.STATE_2_READY_TRACK:
                        self.transition_to(self.STATE_3_HAND_SCAN)
                elif key == 13:  # ENTER key: force advance to next step
                    if self.state == self.STATE_1_NORMAL:
                        self.transition_to(self.STATE_2_READY_TRACK)
                    elif self.state == self.STATE_2_READY_TRACK:
                        self.manual_override = True
                        self.transition_to(self.STATE_3_HAND_SCAN)
                    elif self.state == self.STATE_3_HAND_SCAN:
                        self.manual_override = True
                        self.transition_to(self.STATE_4_FACE_CONFIRM)
                    elif self.state == self.STATE_4_FACE_CONFIRM:
                        self.manual_override = True
                        self.transition_to(self.STATE_5_ACCESS_GRANTED)
                    elif self.state == self.STATE_5_ACCESS_GRANTED:
                        self.obs.switch_to_gimmick_scene()

        self.stream_server.stop()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    app = FiveStageVIPTrackerApp(CONFIG)
    app.run()
