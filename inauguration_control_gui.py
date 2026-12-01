"""
Inauguration Biometric Gimmick - All-in-One Control Center GUI
==============================================================
Features:
- Automatic Camera Detection & Live Switching (detects Windows DirectShow device names
  such as "USB Video", "OBS Virtual Camera", webcams, capture cards, etc.)
- Supports all Gimmick Modes in one unified system:
  1. 5-Stage VIP Tracker (1. Normal -> 2. Press 'Y' 30% Zoom + Auto-Follow -> 3. Palm Scan -> 4. Face Confirm -> 5. Access Granted)
  2. Dual-Biometric (Palm Scan -> 3D Face Recognition -> Access Granted)
  3. Single Palm Biometric (5s Zoom to Palm -> HUD Auth -> Access Granted)
  4. 3-VIP Trinity Link (3 Officiants Simultaneous Triangle Reactor)
  5. 3-VIP Sequential Spotlight (VIP 1 -> VIP 2 -> VIP 3 -> Finale)
- Live Video Preview inside the GUI + Optional Separate Projector Output Window
- Direct OBS Stream Server on http://localhost:5050/camera (clean broadcast feed)
- Live Sliders & Settings for Zoom levels, Stage durations, Titles, and OBS WebSocket
- Persistent settings saved automatically to gimmick_settings.json
"""

import json
import math
import os
import random
import re
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from tkinter import filedialog
from typing import List, Optional, Tuple

import customtkinter as ctk
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image, ImageTk

# Reuse our HUD drawing helpers, Speaker Tracker Engine, and OBS classes
import inauguration_3_vip_gimmick as vip3_mod
import inauguration_vip_tracker_gimmick as tracker_mod
import speaker_tracker_engine as ste

try:
    import obsws_python as obs
    HAS_OBSWS = True
except ImportError:
    HAS_OBSWS = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SETTINGS_FILE = os.path.join(BASE_DIR, "gimmick_settings.json")


def find_ffmpeg_executable() -> str:
    """Locate ffmpeg on PATH or common Windows install locations."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    for candidate in (
        os.path.join(BASE_DIR, "ffmpeg.exe"),
        r"C:\nginx\ffmpeg.exe",
        r"C:\ffmpeg\bin\ffmpeg.exe",
    ):
        if os.path.isfile(candidate):
            return candidate
    return "ffmpeg"


def cleanup_previous_instances() -> None:
    """
    Ensures no older background instance of inauguration_*.py is holding port 5050
    or locking the USB Video capture card when a new GUI instance starts.
    """
    my_pid = os.getpid()
    try:
        import psutil
        my_ppid = psutil.Process(my_pid).ppid()
        safe_pids = {my_pid, my_ppid, 17900}
        for proc in psutil.process_iter(["pid", "ppid", "name", "cmdline"]):
            try:
                pid = proc.info["pid"]
                if pid in safe_pids or proc.info.get("ppid") in safe_pids:
                    continue
                cmdline = " ".join(proc.info.get("cmdline") or []).lower()
                if "inauguration_" in cmdline or (
                    "ffmpeg" in cmdline and ("video=" in cmdline or "rtsp://" in cmdline)
                ):
                    proc.kill()
            except Exception:
                pass
    except Exception:
        pass


# ==============================================================================
# PERSISTENT SETTINGS DATA MODEL
# ==============================================================================
@dataclass
class GimmickSettings:
    # Camera / Video Source
    video_source_type: str = "CAMERA"       # "CAMERA" (USB/DirectShow) or "RTSP"
    rtsp_url: str = "rtsp://192.168.8.10:8554/video"
    rtsp_transport: str = "TCP"             # "TCP" or "UDP"
    camera_index: int = 0
    camera_backend: str = "DSHOW"           # "DSHOW" or "AUTO"
    frame_width: int = 1280
    frame_height: int = 720
    mirror_camera: bool = False
    flip_vertical: bool = False

    # Gimmick Mode
    # Options:
    # - "5_STAGE_VIP_TRACKER"
    # - "DUAL_PALM_FACE"
    # - "SINGLE_PALM_ONLY"
    # - "3_VIP_TRINITY_LINK"
    # - "3_VIP_SEQUENTIAL"
    gimmick_mode: str = "5_STAGE_VIP_TRACKER"

    # Zoom Settings
    normal_zoom: float = 1.00
    normal_auto_follow: bool = False        # Auto-follow face in Step 1 (Normal Video) without HUD
    ready_track_zoom: float = 1.30          # +30% zoom when 'Y' pressed
    palm_scan_zoom: float = 2.30
    face_confirm_zoom: float = 1.85
    track_pan_smoothing: float = 0.09
    zoom_smoothing: float = 0.08

    # Step 1 (Normal Video) Custom Speaker Tracking Settings
    speaker_tracking_mode: str = "STANDARD"         # "STANDARD" or "PHOTO_MATCH"
    speaker_match_threshold: float = 0.36           # Cosine similarity threshold for Reference Photo
    speaker_debug_hud: bool = False                 # Enable/disable Debug HUD in Normal Video
    speaker_debug_on_obs: bool = False              # False = Debug HUD on GUI only (OBS clean)
    speaker_enable_anticipation: bool = True        # Analyze face direction (yaw + velocity)
    speaker_predictive_lead: float = 0.75           # How far ahead to anticipate speaker movement
    speaker_pan_speed: float = 0.08                 # Custom camera follow speed for speaker
    speaker_deadzone_pct: float = 6.0               # Steady zone % at podium (prevents micro-jitter)
    speaker_headroom_pct: float = -4.0              # Vertical framing offset % (negative = headroom)

    # Timers (Seconds)
    hand_scan_seconds: float = 4.2
    face_confirm_seconds: float = 4.2
    access_granted_hold_seconds: float = 1.6
    tracking_grace_seconds: float = 1.0
    min_extended_fingers: int = 4
    require_raised_hand: bool = True

    # Titles
    event_title: str = "INAUGURATION BIOMETRIC COMMAND SYSTEM"
    officiant_title: str = "KEYNOTE OFFICIANT"
    vip1_title: str = "PERASMI 1 (VIP KIRI)"
    vip2_title: str = "PERASMI UTAMA (VIP TENGAH)"
    vip3_title: str = "PERASMI 3 (VIP KANAN)"

    # OBS WebSocket
    obs_enabled: bool = True
    obs_host: str = "localhost"
    obs_port: int = 4455
    obs_password: str = ""
    obs_scan_scene: str = "Scanning"        # Scene 1: Live Camera & Biometric Scan
    obs_target_scene: str = "GimmickVideo"  # Scene 2: 10-to-0 Countdown HUD
    obs_actual_video_scene: str = "Video"   # Scene 3: Actual Video (Video Sebenar)
    obs_countdown_seconds: float = 10.0

    # Stream & Projector
    stream_port: int = 5050
    show_projector_window: bool = False
    projector_fullscreen: bool = False

    def save(self, path: str = SETTINGS_FILE) -> None:
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(asdict(self), f, indent=2)
        except Exception as exc:
            print(f"[SETTINGS] Could not save settings: {exc}")

    @classmethod
    def load(cls, path: str = SETTINGS_FILE) -> "GimmickSettings":
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                valid_keys = {k for k in cls.__dataclass_fields__.keys()}
                filtered = {k: v for k, v in data.items() if k in valid_keys}
                return cls(**filtered)
            except Exception as exc:
                print(f"[SETTINGS] Failed to load {path}, using defaults: {exc}")
        return cls()


# ==============================================================================
# CAMERA DEVICE ENUMERATION (WINDOWS DIRECTSHOW + FALLBACK)
# ==============================================================================
def enumerate_system_cameras(max_fallback_indices: int = 5) -> List[Tuple[int, str]]:
    """
    Lists video capture devices in exact DirectShow index order using ffmpeg
    (and falls back to index labels if ffmpeg is unavailable).
    Returns a list of (index, display_label).
    """
    devices: List[Tuple[int, str]] = []
    try:
        proc = subprocess.run(
            [find_ffmpeg_executable(), "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
            capture_output=True,
            text=True,
            timeout=4,
        )
        lines = (proc.stderr or "").splitlines()
        idx = 0
        for line in lines:
            # Match lines like: [in#0 @ ...] "USB Video" (video) or (none)
            m = re.search(r'"([^"]+)"\s+\((video|none)\)', line)
            if m:
                dev_name = m.group(1)
                devices.append((idx, f"[{idx}] {dev_name}"))
                idx += 1
    except Exception:
        pass

    # Append additional indices up to max_fallback_indices so external capture cards are always selectable
    existing_indices = {d[0] for d in devices}
    for i in range(max_fallback_indices):
        if i not in existing_indices:
            devices.append((i, f"[{i}] Camera Device {i}"))

    return devices


# ==============================================================================
# FFMPEG DIRECTSHOW USB CAPTURE ENGINE (ZERO-LAG, BYPASSES OPENCV 5.1 DSHOW BUG)
# ==============================================================================
def release_obs_camera_lock(obs_controller, device_name: str) -> None:
    """
    If OBS Studio has a 'dshow_input' (e.g. 'Video Capture Device') currently locking
    the same physical USB capture card, release it in OBS so Python can capture the
    USB card and stream it to OBS via http://localhost:5050/camera.
    """
    if obs_controller is None or not obs_controller.connected or obs_controller.client is None:
        return
    try:
        inputs = obs_controller.client.get_input_list().inputs
        for inp in inputs:
            if inp.get("unversionedInputKind") == "dshow_input" or inp.get("inputKind") == "dshow_input":
                iname = inp.get("inputName", "")
                settings = obs_controller.client.get_input_settings(iname).input_settings
                v_id = settings.get("video_device_id", "")
                if v_id and (device_name.lower() in v_id.lower()):
                    obs_controller.client.set_input_settings(iname, {"video_device_id": ""}, True)
                    print(f"[CAMERA] Released exclusive lock on '{device_name}' from OBS source '{iname}'.")
    except Exception as exc:
        print(f"[CAMERA] Note checking OBS dshow lock: {exc}")


class FFmpegDirectShowCapture:
    """
    High-speed DirectShow camera/capture-card reader using FFmpeg MJPG/Raw pipe.
    Works reliably with MacroSilicon MS2109 ('USB Video') HDMI capture cards and webcams
    where OpenCV 5.1 CAP_DSHOW/CAP_MSMF fails or hangs.
    """

    def __init__(self, device_name: str, width: int = 1280, height: int = 720, prefer_mjpeg: bool = True):
        self.device_name = device_name
        self.width = width
        self.height = height
        self.prefer_mjpeg = prefer_mjpeg
        self._proc: Optional[subprocess.Popen] = None
        self._running = False
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_id: int = 0
        self._last_read_id: int = -1
        self._thread: Optional[threading.Thread] = None
        self._start()

    def _build_cmd(self, use_mjpeg: bool) -> List[str]:
        cmd = [
            find_ffmpeg_executable(),
            "-nostdin",
            "-hide_banner",
            "-loglevel", "quiet",
            "-fflags", "nobuffer",
            "-flags", "low_delay",
            "-f", "dshow",
            "-rtbufsize", "64M",
        ]
        if use_mjpeg:
            cmd += ["-vcodec", "mjpeg"]
        cmd += [
            "-video_size", f"{self.width}x{self.height}",
            "-framerate", "30",
            "-i", f"video={self.device_name}",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-",
        ]
        return cmd

    def _start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        frame_bytes = self.width * self.height * 3
        modes_to_try = [True, False] if self.prefer_mjpeg else [False, True]

        for use_mjpeg in modes_to_try:
            if not self._running:
                return
            cmd = self._build_cmd(use_mjpeg)
            try:
                creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                self._proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    bufsize=frame_bytes * 2,
                    creationflags=creationflags,
                )
            except Exception as exc:
                print(f"[CAMERA] Failed to launch ffmpeg capture: {exc}")
                continue

            got_first_frame = False
            while self._running and self._proc and self._proc.poll() is None:
                try:
                    raw = self._proc.stdout.read(frame_bytes) if self._proc.stdout else b""
                    if not raw or len(raw) != frame_bytes:
                        break
                    arr = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3)).copy()
                    with self._cond:
                        self._latest_frame = arr
                        self._frame_id += 1
                        self._cond.notify_all()
                    if not got_first_frame:
                        got_first_frame = True
                        mode_str = "MJPEG" if use_mjpeg else "RAW/YUY2"
                        print(
                            f"[CAMERA] Connected to '{self.device_name}' ({self.width}x{self.height} via DirectShow {mode_str})"
                        )
                except Exception:
                    break

            if got_first_frame or not self._running:
                break
            self._terminate_proc()

    def _terminate_proc(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=0.5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def isOpened(self) -> bool:
        return self._running

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        with self._cond:
            if self._latest_frame is None or self._frame_id == self._last_read_id:
                self._cond.wait(timeout=0.04)
            if self._latest_frame is None:
                return False, None
            self._last_read_id = self._frame_id
            return True, self._latest_frame.copy()

    def release(self) -> None:
        self._running = False
        with self._cond:
            self._cond.notify_all()
        self._terminate_proc()


class FFmpegRTSPCapture:
    """
    Low-latency RTSP network camera reader using an FFmpeg rawvideo pipe
    (with automatic TCP/UDP fallback, auto-reconnect, and OpenCV fallback).
    """

    def __init__(
        self,
        rtsp_url: str,
        width: int = 1280,
        height: int = 720,
        transport: str = "TCP",
    ):
        self.rtsp_url = rtsp_url.strip()
        self.width = width
        self.height = height
        self.transport = "udp" if str(transport).upper() == "UDP" else "tcp"
        self._proc: Optional[subprocess.Popen] = None
        self._cv_cap: Optional[cv2.VideoCapture] = None
        self._running = False
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_id: int = 0
        self._last_read_id: int = -1
        self._thread: Optional[threading.Thread] = None
        self._start()

    def _build_cmd(self, proto: str) -> List[str]:
        return [
            find_ffmpeg_executable(),
            "-nostdin",
            "-hide_banner",
            "-loglevel", "error",
            "-rtsp_transport", proto,
            "-allowed_media_types", "video",
            "-timeout", "5000000",
            "-fflags", "nobuffer+discardcorrupt",
            "-flags", "low_delay",
            "-probesize", "500000",
            "-analyzeduration", "500000",
            "-i", self.rtsp_url,
            "-an",
            "-vf", f"scale={self.width}:{self.height}",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-",
        ]

    def _start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _read_exact(self, stream, nbytes: int) -> bytes:
        chunks = []
        remaining = nbytes
        while remaining > 0 and self._running:
            chunk = stream.read(remaining)
            if not chunk:
                return b""
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks) if remaining == 0 else b""

    def _run_opencv_fallback(self) -> None:
        print(f"[RTSP] FFmpeg unavailable; falling back to OpenCV capture for {self.rtsp_url}")
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"rtsp_transport;{self.transport}"
        while self._running:
            cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._cv_cap = cap
            got_first = False
            while self._running and cap.isOpened():
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if frame.shape[1] != self.width or frame.shape[0] != self.height:
                    frame = cv2.resize(frame, (self.width, self.height))
                with self._cond:
                    self._latest_frame = frame
                    self._frame_id += 1
                    self._cond.notify_all()
                if not got_first:
                    got_first = True
                    print(f"[RTSP] Connected via OpenCV to {self.rtsp_url} ({self.width}x{self.height})")
            try:
                cap.release()
            except Exception:
                pass
            self._cv_cap = None
            if self._running:
                time.sleep(1.2)

    def _reader_loop(self) -> None:
        frame_bytes = self.width * self.height * 3
        protos = [self.transport, "udp" if self.transport == "tcp" else "tcp"]
        attempt = 0

        while self._running:
            proto = protos[attempt % len(protos)]
            attempt += 1
            cmd = self._build_cmd(proto)
            try:
                creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                self._proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    bufsize=frame_bytes * 2,
                    creationflags=creationflags,
                )
            except FileNotFoundError:
                self._run_opencv_fallback()
                return
            except Exception as exc:
                print(f"[RTSP] Failed to launch ffmpeg for {self.rtsp_url}: {exc}")
                time.sleep(1.2)
                continue

            got_first_frame = False
            while self._running and self._proc and self._proc.poll() is None:
                try:
                    raw = self._read_exact(self._proc.stdout, frame_bytes) if self._proc.stdout else b""
                    if not raw or len(raw) != frame_bytes:
                        break
                    arr = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3)).copy()
                    with self._cond:
                        self._latest_frame = arr
                        self._frame_id += 1
                        self._cond.notify_all()
                    if not got_first_frame:
                        got_first_frame = True
                        attempt = 0  # stick with working transport on reconnect
                        print(
                            f"[RTSP] Connected to '{self.rtsp_url}' "
                            f"({self.width}x{self.height} via {proto.upper()})"
                        )
                except Exception:
                    break

            self._terminate_proc()
            if self._running:
                if got_first_frame:
                    print(f"[RTSP] Stream interrupted ({self.rtsp_url}), reconnecting...")
                time.sleep(0.8 if not got_first_frame else 1.2)

    def _terminate_proc(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=0.5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def isOpened(self) -> bool:
        return self._running

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        with self._cond:
            if self._latest_frame is None or self._frame_id == self._last_read_id:
                self._cond.wait(timeout=0.05)
            if self._latest_frame is None:
                return False, None
            self._last_read_id = self._frame_id
            return True, self._latest_frame.copy()

    def release(self) -> None:
        self._running = False
        with self._cond:
            self._cond.notify_all()
        self._terminate_proc()
        if self._cv_cap is not None:
            try:
                self._cv_cap.release()
            except Exception:
                pass
            self._cv_cap = None


# ==============================================================================
# MAIN CONTROL CENTER GUI
# ==============================================================================
class InaugurationControlGUI(ctk.CTk):
    MODE_LABELS = {
        "5_STAGE_VIP_TRACKER": "1. 5-Stage VIP Tracker (Normal -> Y:30% Follow -> Palm -> Face -> Access)",
        "DUAL_PALM_FACE": "2. Dual-Biometric (Auto Palm Scan -> 3D Face Confirm -> Access)",
        "SINGLE_PALM_ONLY": "3. Single Palm Biometric (5s Palm Zoom -> HUD Auth -> Access)",
        "3_VIP_TRINITY_LINK": "4. 3-VIP Trinity Energy Triangle (3 Officiants Simultaneous)",
        "3_VIP_SEQUENTIAL": "5. 3-VIP Sequential Spotlight (VIP 1 -> VIP 2 -> VIP 3 -> Finale)",
    }
    LABEL_TO_MODE = {v: k for k, v in MODE_LABELS.items()}

    STATE_1_NORMAL = "1_NORMAL_VIDEO"
    STATE_2_READY_TRACK = "2_READY_30PCT_TRACKING"
    STATE_3_HAND_SCAN = "3_HAND_SCANNING_HUD"
    STATE_4_FACE_CONFIRM = "4_FACE_RECOGNITION_CONFIRM"
    STATE_5_ACCESS_GRANTED = "5_ACCESS_GRANTED"

    # 3-VIP sub-states
    STATE_3VIP_SPOT_1 = "3VIP_SPOTLIGHT_1"
    STATE_3VIP_SPOT_2 = "3VIP_SPOTLIGHT_2"
    STATE_3VIP_SPOT_3 = "3VIP_SPOTLIGHT_3"
    STATE_3VIP_FINALE = "3VIP_FINALE_CONVERGE"

    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.settings = GimmickSettings.load()
        self.title("Inauguration Biometric Gimmick — Live Event Control Center")
        self.geometry("1440x860")
        self.minsize(1220, 740)

        # Ensure MediaPipe models exist
        tracker_mod.ensure_models_exist(tracker_mod.CONFIG)

        # Sync module configs
        self._sync_module_configs()

        # OBS Controller, Direct Stream Server & AI Speaker Tracker Engine
        self.obs = tracker_mod.OBSController(tracker_mod.CONFIG)
        self.stream_server = tracker_mod.OBSStreamServer(tracker_mod.CONFIG, obs_controller=self.obs)
        self.stream_server.start()
        self.speaker_engine = ste.SpeakerTrackerEngine()
        self._latest_raw_bgr: Optional[np.ndarray] = None
        self._latest_face_lms_list: Optional[list] = None
        self._detected_face_count: int = 0

        # Runtime Stage
        self.stage = self.STATE_1_NORMAL
        self.stage_start_time = time.monotonic()
        self.last_hand_seen_time = 0.0
        self.last_face_seen_time = 0.0
        self.obs_triggered = False

        # Camera & Tracking Coordinates
        self.current_zoom = 1.0
        self.cam_cx = self.settings.frame_width / 2.0
        self.cam_cy = self.settings.frame_height / 2.0
        self.target_radius_raw = 90.0
        self.person_cx = self.settings.frame_width / 2.0
        self.person_cy = self.settings.frame_height * 0.44
        self.person_radius = 85.0

        # 3-VIP Slots
        self.vip_slots = [
            vip3_mod.VIPSlot(index=0, default_x_ratio=0.22),
            vip3_mod.VIPSlot(index=1, default_x_ratio=0.50),
            vip3_mod.VIPSlot(index=2, default_x_ratio=0.78),
        ]
        self._reset_vip_slots()

        # Operator Flags
        self.show_special_track_hud = True
        self.manual_override = False
        self.running = True
        self.fps = 0.0

        # Camera thread lock & capture state
        self._cam_lock = threading.Lock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._reopen_camera_requested = True
        self._latest_gui_pil: Optional[Image.Image] = None
        self._projector_window_open = False

        # Discover cameras
        self.camera_list = enumerate_system_cameras()

        # Build UI Layout
        self._build_ui()
        self._bind_keyboard_shortcuts()

        # Start Video Processing Worker Thread
        self._worker_thread = threading.Thread(target=self._video_worker_loop, daemon=True)
        self._worker_thread.start()

        # Start Tkinter UI refresh loop
        self.after(30, self._update_gui_preview_loop)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _reset_vip_slots(self) -> None:
        for s in self.vip_slots:
            s.cx = self.settings.frame_width * s.default_x_ratio
            s.cy = self.settings.frame_height * s.default_y_ratio
            s.manual_locked = False
            s.verified = False
            s.last_seen = 0.0
            s.raw_landmarks = None

    def _sync_module_configs(self) -> None:
        for cfg in (tracker_mod.CONFIG, vip3_mod.CONFIG):
            cfg.camera_index = self.settings.camera_index
            cfg.frame_width = self.settings.frame_width
            cfg.frame_height = self.settings.frame_height
            cfg.mirror_camera = self.settings.mirror_camera
            cfg.event_title = self.settings.event_title
            cfg.require_raised_hand = self.settings.require_raised_hand
            cfg.min_extended_fingers = self.settings.min_extended_fingers
            cfg.obs_host = self.settings.obs_host
            cfg.obs_port = self.settings.obs_port
            cfg.obs_password = self.settings.obs_password
            cfg.obs_target_scene = self.settings.obs_target_scene
            cfg.stream_port = self.settings.stream_port

        tracker_mod.CONFIG.obs_scan_scene = self.settings.obs_scan_scene
        tracker_mod.CONFIG.obs_actual_video_scene = self.settings.obs_actual_video_scene
        tracker_mod.CONFIG.obs_countdown_seconds = self.settings.obs_countdown_seconds

        tracker_mod.CONFIG.officiant_title = self.settings.officiant_title
        tracker_mod.CONFIG.ready_track_zoom = self.settings.ready_track_zoom
        tracker_mod.CONFIG.palm_scan_zoom = self.settings.palm_scan_zoom
        tracker_mod.CONFIG.face_confirm_zoom = self.settings.face_confirm_zoom
        tracker_mod.CONFIG.track_pan_smoothing = self.settings.track_pan_smoothing
        tracker_mod.CONFIG.zoom_smoothing = self.settings.zoom_smoothing
        tracker_mod.CONFIG.hand_scan_seconds = self.settings.hand_scan_seconds
        tracker_mod.CONFIG.face_confirm_seconds = self.settings.face_confirm_seconds
        tracker_mod.CONFIG.access_granted_hold_seconds = self.settings.access_granted_hold_seconds

        vip3_mod.CONFIG.vip_titles = [
            self.settings.vip1_title,
            self.settings.vip2_title,
            self.settings.vip3_title,
        ]
        vip3_mod.CONFIG.trinity_charge_seconds = self.settings.hand_scan_seconds
        vip3_mod.CONFIG.post_auth_obs_delay = self.settings.access_granted_hold_seconds

    # ==========================================================================
    # UI CONSTRUCTION
    # ==========================================================================
    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)
        self.grid_rowconfigure(1, weight=1)

        # ----------------------------------------------------------------------
        # 1. TOP STATUS BAR
        # ----------------------------------------------------------------------
        top_frame = ctk.CTkFrame(self, height=56, corner_radius=8)
        top_frame.grid(row=0, column=0, columnspan=2, sticky="ew", padx=12, pady=(10, 6))
        top_frame.grid_columnconfigure(1, weight=1)

        self.lbl_stage_badge = ctk.CTkLabel(
            top_frame,
            text="STAGE: 1_NORMAL_VIDEO",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color="#00f3ff",
        )
        self.lbl_stage_badge.grid(row=0, column=0, padx=16, pady=12, sticky="w")

        self.lbl_telemetry = ctk.CTkLabel(
            top_frame,
            text="Zoom: 1.00x  |  FPS: --  |  Camera: #0",
            font=ctk.CTkFont(family="Consolas", size=13),
        )
        self.lbl_telemetry.grid(row=0, column=1, padx=12, pady=12)

        self.lbl_obs_badge = ctk.CTkLabel(
            top_frame,
            text="OBS: CHECKING...",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#ffb800",
        )
        self.lbl_obs_badge.grid(row=0, column=2, padx=12, pady=12)

        btn_copy_url = ctk.CTkButton(
            top_frame,
            text=f"Copy OBS Stream URL (:{self.settings.stream_port}/camera)",
            width=240,
            height=32,
            fg_color="#1f538d",
            command=self._copy_stream_url,
        )
        btn_copy_url.grid(row=0, column=3, padx=14, pady=10)

        # ----------------------------------------------------------------------
        # 2. LEFT COLUMN: LIVE MONITOR & STAGE TRIGGER DECK
        # ----------------------------------------------------------------------
        left_panel = ctk.CTkFrame(self, corner_radius=8)
        left_panel.grid(row=1, column=0, sticky="nsew", padx=(12, 6), pady=(0, 12))
        left_panel.grid_columnconfigure(0, weight=1)
        left_panel.grid_rowconfigure(0, weight=1)

        # Live video canvas container
        self.video_label = ctk.CTkLabel(
            left_panel,
            text="Initializing Camera...",
            font=ctk.CTkFont(size=18, weight="bold"),
            fg_color="#080c12",
            corner_radius=6,
        )
        self.video_label.grid(row=0, column=0, sticky="nsew", padx=12, pady=(12, 8))

        # Big 5-Stage Operator Deck
        deck_frame = ctk.CTkFrame(left_panel, corner_radius=8)
        deck_frame.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 8))
        for c in range(5):
            deck_frame.grid_columnconfigure(c, weight=1)

        ctk.CTkLabel(
            deck_frame,
            text="LIVE STAGE CONTROLS (Click button or use Keyboard Shortcut):",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#a0b0c0",
        ).grid(row=0, column=0, columnspan=5, sticky="w", padx=12, pady=(8, 4))

        self.btn_stage1 = ctk.CTkButton(
            deck_frame,
            text="1. NORMAL VIDEO\n(Reset / Key: R)",
            height=48,
            fg_color="#34495e",
            hover_color="#2c3e50",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self.action_reset_normal,
        )
        self.btn_stage1.grid(row=1, column=0, padx=6, pady=8, sticky="ew")

        self.btn_stage2 = ctk.CTkButton(
            deck_frame,
            text="2. READY (+30% ZOOM)\nAuto-Follow VIP (Key: Y)",
            height=48,
            fg_color="#008094",
            hover_color="#006677",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self.action_ready_tracking,
        )
        self.btn_stage2.grid(row=1, column=1, padx=6, pady=8, sticky="ew")

        self.btn_stage3 = ctk.CTkButton(
            deck_frame,
            text="3. PALM SCAN HUD\n(Zoom to Hand)",
            height=48,
            fg_color="#1f538d",
            hover_color="#163d69",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self.action_start_palm_scan,
        )
        self.btn_stage3.grid(row=1, column=2, padx=6, pady=8, sticky="ew")

        self.btn_stage4 = ctk.CTkButton(
            deck_frame,
            text="4. FACE CONFIRM HUD\n(3D Face Mesh)",
            height=48,
            fg_color="#6c3483",
            hover_color="#512e5f",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self.action_start_face_confirm,
        )
        self.btn_stage4.grid(row=1, column=3, padx=6, pady=8, sticky="ew")

        self.btn_stage5 = ctk.CTkButton(
            deck_frame,
            text="5. ACCESS GRANTED!\n+ OBS Switch (Key: Enter)",
            height=48,
            fg_color="#1e8449",
            hover_color="#145a32",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self.action_trigger_access_granted,
        )
        self.btn_stage5.grid(row=1, column=4, padx=6, pady=8, sticky="ew")

        # Quick Toggles Row (Stealth HUD, Manual Override, 3-VIP Locks, Projector)
        toggles_frame = ctk.CTkFrame(left_panel, corner_radius=8)
        toggles_frame.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 8))

        self.sw_special_hud = ctk.CTkSwitch(
            toggles_frame,
            text="Step 2 Special HUD (Key: H)",
            command=self._on_toggle_special_hud,
        )
        self.sw_special_hud.select()
        self.sw_special_hud.pack(side="left", padx=12, pady=10)

        self.sw_manual_override = ctk.CTkSwitch(
            toggles_frame,
            text="Manual Override (SPACE)",
            command=self._on_toggle_manual_override,
        )
        self.sw_manual_override.pack(side="left", padx=12, pady=10)

        # 3-VIP Individual Lock Checkboxes
        self.chk_vip1 = ctk.CTkCheckBox(
            toggles_frame, text="Lock VIP 1 (1)", width=90, command=lambda: self._toggle_vip_lock(0)
        )
        self.chk_vip1.pack(side="left", padx=6, pady=10)

        self.chk_vip2 = ctk.CTkCheckBox(
            toggles_frame, text="Lock VIP 2 (2)", width=90, command=lambda: self._toggle_vip_lock(1)
        )
        self.chk_vip2.pack(side="left", padx=6, pady=10)

        self.chk_vip3 = ctk.CTkCheckBox(
            toggles_frame, text="Lock VIP 3 (3)", width=90, command=lambda: self._toggle_vip_lock(2)
        )
        self.chk_vip3.pack(side="left", padx=6, pady=10)

        self.sw_projector = ctk.CTkSwitch(
            toggles_frame,
            text="External Projector Window",
            command=self._on_toggle_projector_window,
        )
        if self.settings.show_projector_window:
            self.sw_projector.select()
        self.sw_projector.pack(side="right", padx=12, pady=10)

        # Normal Condition Zoom & Auto-Follow Bar (No HUD)
        normal_bar = ctk.CTkFrame(left_panel, corner_radius=8)
        normal_bar.grid(row=3, column=0, sticky="ew", padx=12, pady=(0, 12))

        self.sw_normal_follow = ctk.CTkSwitch(
            normal_bar,
            text="Normal Mode: Auto-Follow Face (No HUD) [Key: A]",
            font=ctk.CTkFont(size=12, weight="bold"),
            progress_color="#00b894",
            command=self._on_toggle_normal_follow,
        )
        if self.settings.normal_auto_follow:
            self.sw_normal_follow.select()
        self.sw_normal_follow.pack(side="left", padx=12, pady=10)

        self.lbl_normal_zoom = ctk.CTkLabel(
            normal_bar,
            text=f"Normal Zoom: {self.settings.normal_zoom:.2f}x",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#00f3ff",
            width=135,
        )
        self.lbl_normal_zoom.pack(side="left", padx=(14, 6), pady=10)

        ctk.CTkButton(
            normal_bar,
            text="-  [",
            width=44,
            height=28,
            fg_color="#34495e",
            command=lambda: self._nudge_normal_zoom(-0.10),
        ).pack(side="left", padx=3, pady=10)

        self.sld_normal_zoom = ctk.CTkSlider(
            normal_bar,
            from_=1.00,
            to=2.50,
            width=210,
            command=self._on_normal_zoom_slider,
        )
        self.sld_normal_zoom.set(self.settings.normal_zoom)
        self.sld_normal_zoom.pack(side="left", padx=6, pady=10)

        ctk.CTkButton(
            normal_bar,
            text="+  ]",
            width=44,
            height=28,
            fg_color="#34495e",
            command=lambda: self._nudge_normal_zoom(0.10),
        ).pack(side="left", padx=3, pady=10)

        ctk.CTkButton(
            normal_bar,
            text="1.0x",
            width=52,
            height=28,
            fg_color="#1f538d",
            command=lambda: self._set_normal_zoom(1.00),
        ).pack(side="left", padx=(6, 12), pady=10)

        # ----------------------------------------------------------------------
        # 3. RIGHT COLUMN: TABBED SETTINGS & CAMERA SELECTOR
        # ----------------------------------------------------------------------
        self.right_tabs = ctk.CTkTabview(self, corner_radius=8)
        self.right_tabs.grid(row=1, column=1, sticky="nsew", padx=(6, 12), pady=(0, 12))

        tab_normal = self.right_tabs.add("1. Normal Video")
        tab_cam = self.right_tabs.add("Camera & Mode")
        tab_zoom = self.right_tabs.add("Zoom & Timers")
        tab_obs = self.right_tabs.add("OBS & Titles")

        self._build_tab_normal_speaker(tab_normal)
        self._build_tab_camera_and_mode(tab_cam)
        self._build_tab_zoom_and_timers(tab_zoom)
        self._build_tab_obs_and_titles(tab_obs)

    def _build_tab_normal_speaker(self, parent) -> None:
        """
        Dedicated Page for '1. Normal Video' Speaker Auto-Tracking:
        - Custom settings to follow speaker movement (Speed, Deadzone, Headroom, Zoom)
        - Standard Face Tracking vs Reference Photo Face Matching (multi-person stage)
        - Enable/Disable Debug HUD (on GUI Preview only or OBS too)
        - Face Direction & Head-Pose Analysis (Predictive Look-Ahead)
        """
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(0, weight=1)

        scroll = ctk.CTkScrollableFrame(parent, corner_radius=6, fg_color="transparent")
        scroll.grid(row=0, column=0, sticky="nsew", padx=2, pady=2)
        scroll.grid_columnconfigure(0, weight=1)

        # --- BOX 1: SPEAKER TRACKING MODE & PHOTO REFERENCE ---
        trk_box = ctk.CTkFrame(scroll, corner_radius=8)
        trk_box.grid(row=0, column=0, sticky="ew", padx=6, pady=6)
        trk_box.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            trk_box,
            text="1. SPEAKER TRACKING & IDENTITY (MULTI-PERSON)",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#00f3ff",
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(10, 4))

        self.sw_tab_normal_follow = ctk.CTkSwitch(
            trk_box,
            text="Enable Speaker Auto-Follow (Ikut Penceramah) [Key: A]",
            font=ctk.CTkFont(size=12, weight="bold"),
            progress_color="#00b894",
            command=self._on_tab_normal_follow_toggled,
        )
        if self.settings.normal_auto_follow:
            self.sw_tab_normal_follow.select()
        self.sw_tab_normal_follow.grid(row=1, column=0, columnspan=2, sticky="w", padx=12, pady=4)

        ctk.CTkLabel(
            trk_box,
            text="Tracking Method:",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).grid(row=2, column=0, columnspan=2, sticky="w", padx=12, pady=(6, 2))

        self.SPK_MODE_LABELS = {
            "STANDARD": "Face Tracking Biasa (Auto / Main Speaker)",
            "PHOTO_MATCH": "Berdasarkan Gambar Rujukan (Target Speaker Only)",
        }
        self.LABEL_TO_SPK_MODE = {v: k for k, v in self.SPK_MODE_LABELS.items()}

        self.cmb_speaker_mode = ctk.CTkOptionMenu(
            trk_box,
            values=list(self.SPK_MODE_LABELS.values()),
            command=self._on_speaker_mode_changed,
            height=32,
        )
        self.cmb_speaker_mode.set(
            self.SPK_MODE_LABELS.get(
                self.settings.speaker_tracking_mode, self.SPK_MODE_LABELS["STANDARD"]
            )
        )
        self.cmb_speaker_mode.grid(row=3, column=0, columnspan=2, sticky="ew", padx=12, pady=4)

        # Reference Photo Preview & Enrollment Card
        ref_card = ctk.CTkFrame(trk_box, corner_radius=6, fg_color="#101824")
        ref_card.grid(row=4, column=0, columnspan=2, sticky="ew", padx=12, pady=6)
        ref_card.grid_columnconfigure(1, weight=1)

        self.lbl_ref_thumb = ctk.CTkLabel(
            ref_card,
            text="No Photo",
            width=84,
            height=84,
            fg_color="#1c2833",
            corner_radius=6,
            font=ctk.CTkFont(size=11),
        )
        self.lbl_ref_thumb.grid(row=0, column=0, rowspan=3, padx=10, pady=8)

        self.lbl_ref_status = ctk.CTkLabel(
            ref_card,
            text="Reference Speaker: None",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#ffb800",
        )
        self.lbl_ref_status.grid(row=0, column=1, sticky="w", padx=6, pady=(8, 2))

        btn_ref_row = ctk.CTkFrame(ref_card, fg_color="transparent")
        btn_ref_row.grid(row=1, column=1, sticky="ew", padx=4, pady=2)

        ctk.CTkButton(
            btn_ref_row,
            text="Upload Photo...",
            width=110,
            height=28,
            fg_color="#1f538d",
            command=self._action_upload_speaker_photo,
        ).pack(side="left", padx=3)

        ctk.CTkButton(
            btn_ref_row,
            text="Snap Live Face",
            width=110,
            height=28,
            fg_color="#008094",
            command=self._action_snap_live_speaker,
        ).pack(side="left", padx=3)

        ctk.CTkButton(
            btn_ref_row,
            text="Clear",
            width=56,
            height=28,
            fg_color="#7f8c8d",
            command=self._action_clear_speaker_photo,
        ).pack(side="left", padx=3)

        self.lbl_match_thresh = ctk.CTkLabel(
            ref_card,
            text=f"Photo Match Threshold: {int(self.settings.speaker_match_threshold * 100)}%",
            font=ctk.CTkFont(size=11),
        )
        self.lbl_match_thresh.grid(row=2, column=1, sticky="w", padx=6, pady=(2, 6))

        self.sld_match_thresh = ctk.CTkSlider(
            trk_box,
            from_=0.22,
            to=0.70,
            command=self._on_match_thresh_slider,
        )
        self.sld_match_thresh.set(self.settings.speaker_match_threshold)
        self.sld_match_thresh.grid(row=5, column=0, columnspan=2, sticky="ew", padx=12, pady=(0, 10))
        self._refresh_reference_thumbnail_ui()

        # --- BOX 2: DEBUG HUD CONTROLS ---
        hud_box = ctk.CTkFrame(scroll, corner_radius=8)
        hud_box.grid(row=1, column=0, sticky="ew", padx=6, pady=6)
        hud_box.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            hud_box,
            text="2. TRACKING DEBUG HUD (ENABLE / DISABLE)",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#00f3ff",
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(10, 4))

        self.sw_spk_debug_hud = ctk.CTkSwitch(
            hud_box,
            text="Show Tracking Debug HUD (Boxes, Match %, Head Vector)",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._on_spk_debug_hud_toggled,
        )
        if self.settings.speaker_debug_hud:
            self.sw_spk_debug_hud.select()
        self.sw_spk_debug_hud.grid(row=1, column=0, sticky="w", padx=12, pady=4)

        self.sw_spk_debug_obs = ctk.CTkSwitch(
            hud_box,
            text="Also Show Debug HUD on OBS Stream (Off = GUI Preview Only)",
            font=ctk.CTkFont(size=11),
            command=self._on_spk_debug_obs_toggled,
        )
        if self.settings.speaker_debug_on_obs:
            self.sw_spk_debug_obs.select()
        self.sw_spk_debug_obs.grid(row=2, column=0, sticky="w", padx=12, pady=(2, 10))

        # --- BOX 3: FACE DIRECTION ANALYSIS & MOVEMENT TUNING ---
        dir_box = ctk.CTkFrame(scroll, corner_radius=8)
        dir_box.grid(row=2, column=0, sticky="ew", padx=6, pady=6)
        dir_box.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            dir_box,
            text="3. FACE DIRECTION ANALYSIS & MOVEMENT SETTINGS",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#00f3ff",
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(10, 4))

        self.sw_spk_anticipation = ctk.CTkSwitch(
            dir_box,
            text="Analyze Face Direction (Predictive Look-Ahead Lead)",
            font=ctk.CTkFont(size=12, weight="bold"),
            progress_color="#e67e22",
            command=self._on_spk_anticipation_toggled,
        )
        if self.settings.speaker_enable_anticipation:
            self.sw_spk_anticipation.select()
        self.sw_spk_anticipation.grid(row=1, column=0, sticky="w", padx=12, pady=4)

        self.lbl_live_direction = ctk.CTkLabel(
            dir_box,
            text="DIRECTION: CENTER / STEADY  |  FACES: 0",
            font=ctk.CTkFont(family="Consolas", size=12, weight="bold"),
            text_color="#00ff88",
            fg_color="#101824",
            corner_radius=6,
            height=32,
        )
        self.lbl_live_direction.grid(row=2, column=0, sticky="ew", padx=12, pady=6)

        self._speaker_sliders = {}

        def add_spk_slider(r_idx, title_p, attr_n, min_v, max_v, unit=""):
            f = ctk.CTkFrame(dir_box, fg_color="transparent")
            f.grid(row=r_idx, column=0, sticky="ew", padx=12, pady=2)
            f.grid_columnconfigure(0, weight=1)
            val = getattr(self.settings, attr_n)
            lbl = ctk.CTkLabel(
                f, text=f"{title_p}: {val:.2f}{unit}", font=ctk.CTkFont(size=11, weight="bold")
            )
            lbl.grid(row=0, column=0, sticky="w")

            def on_s(v):
                vf = round(float(v), 2)
                setattr(self.settings, attr_n, vf)
                lbl.configure(text=f"{title_p}: {vf:.2f}{unit}")
                if attr_n == "normal_zoom":
                    self.sld_normal_zoom.set(vf)
                    self.lbl_normal_zoom.configure(text=f"Normal Zoom: {vf:.2f}x")
                self._sync_module_configs()

            s = ctk.CTkSlider(f, from_=min_v, to=max_v, command=on_s)
            s.set(val)
            s.grid(row=1, column=0, sticky="ew", pady=(1, 3))
            self._speaker_sliders[attr_n] = (s, lbl, title_p, unit)

        add_spk_slider(3, "Normal Video Zoom", "normal_zoom", 1.00, 2.50, "x")
        add_spk_slider(4, "Predictive Face-Direction Lead (Anticipation)", "speaker_predictive_lead", 0.00, 1.50, "x")
        add_spk_slider(5, "Speaker Follow Speed (Smoothness)", "speaker_pan_speed", 0.02, 0.25, "")
        add_spk_slider(6, "Podium Deadzone (Steady Zone)", "speaker_deadzone_pct", 0.0, 20.0, "%")
        add_spk_slider(7, "Vertical Headroom Offset", "speaker_headroom_pct", -15.0, 15.0, "%")

        ctk.CTkButton(
            scroll,
            text="Save Speaker Tracking Settings",
            height=36,
            fg_color="#1e8449",
            hover_color="#145a32",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._save_all_settings,
        ).grid(row=3, column=0, sticky="ew", padx=6, pady=(6, 10))

    def _build_tab_camera_and_mode(self, parent) -> None:
        parent.grid_columnconfigure(0, weight=1)

        # --- CAMERA / VIDEO SOURCE SELECTION SECTION ---
        cam_box = ctk.CTkFrame(parent, corner_radius=8)
        cam_box.grid(row=0, column=0, sticky="ew", padx=8, pady=8)
        cam_box.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            cam_box,
            text="1. SELECT VIDEO SOURCE (USB CAMERA / RTSP)",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#00f3ff",
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(10, 4))

        # Source Type Switcher (USB / Webcam vs RTSP Network Camera)
        self.seg_source_type = ctk.CTkSegmentedButton(
            cam_box,
            values=["USB / Webcam", "RTSP Network Camera"],
            command=self._on_source_type_changed,
            height=32,
            selected_color="#008094",
            selected_hover_color="#006677",
        )
        self.seg_source_type.set(
            "RTSP Network Camera" if self.settings.video_source_type == "RTSP" else "USB / Webcam"
        )
        self.seg_source_type.grid(row=1, column=0, columnspan=2, sticky="ew", padx=12, pady=(4, 6))

        cam_labels = [label for _, label in self.camera_list]
        current_label = cam_labels[0] if cam_labels else "[0] Camera 0"
        for idx, lbl in self.camera_list:
            if idx == self.settings.camera_index:
                current_label = lbl
                break

        self.cmb_camera = ctk.CTkOptionMenu(
            cam_box,
            values=cam_labels,
            command=self._on_camera_dropdown_changed,
            height=34,
        )
        self.cmb_camera.set(current_label)
        self.cmb_camera.grid(row=2, column=0, sticky="ew", padx=(12, 6), pady=4)

        btn_refresh_cam = ctk.CTkButton(
            cam_box,
            text="Refresh List",
            width=105,
            height=34,
            command=self._refresh_camera_list,
        )
        btn_refresh_cam.grid(row=2, column=1, padx=(0, 12), pady=4)

        # RTSP Network Camera Controls
        rtsp_frame = ctk.CTkFrame(cam_box, corner_radius=6, fg_color="#182230")
        rtsp_frame.grid(row=3, column=0, columnspan=2, sticky="ew", padx=12, pady=(4, 6))
        rtsp_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            rtsp_frame,
            text="RTSP Stream URL:",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#9fd3e8",
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=10, pady=(6, 2))

        self.ent_rtsp_url = ctk.CTkEntry(
            rtsp_frame,
            placeholder_text="rtsp://192.168.8.10:8554/video",
            height=32,
        )
        self.ent_rtsp_url.insert(0, self.settings.rtsp_url)
        self.ent_rtsp_url.bind("<Return>", lambda _e: self._on_connect_rtsp())
        self.ent_rtsp_url.grid(row=1, column=0, columnspan=2, sticky="ew", padx=10, pady=(0, 6))

        self.cmb_rtsp_transport = ctk.CTkOptionMenu(
            rtsp_frame,
            values=["TCP (Reliable)", "UDP (Lowest Lag)"],
            command=self._on_rtsp_transport_changed,
            width=145,
            height=30,
        )
        self.cmb_rtsp_transport.set(
            "UDP (Lowest Lag)" if self.settings.rtsp_transport.upper() == "UDP" else "TCP (Reliable)"
        )
        self.cmb_rtsp_transport.grid(row=2, column=0, sticky="w", padx=(10, 6), pady=(0, 8))

        self.btn_connect_rtsp = ctk.CTkButton(
            rtsp_frame,
            text="Switch / Connect RTSP",
            height=30,
            fg_color="#008094",
            hover_color="#006677",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._on_connect_rtsp,
        )
        self.btn_connect_rtsp.grid(row=2, column=1, sticky="ew", padx=(0, 10), pady=(0, 8))

        # Backend & Resolution row
        opts_row = ctk.CTkFrame(cam_box, fg_color="transparent")
        opts_row.grid(row=4, column=0, columnspan=2, sticky="ew", padx=12, pady=6)
        opts_row.grid_columnconfigure(1, weight=1)
        opts_row.grid_columnconfigure(3, weight=1)

        ctk.CTkLabel(opts_row, text="Driver:").grid(row=0, column=0, padx=(0, 6), sticky="w")
        self.cmb_backend = ctk.CTkOptionMenu(
            opts_row,
            values=["DSHOW (Fastest)", "AUTO / MSMF"],
            command=self._on_backend_changed,
            width=145,
        )
        self.cmb_backend.set(
            "DSHOW (Fastest)" if self.settings.camera_backend == "DSHOW" else "AUTO / MSMF"
        )
        self.cmb_backend.grid(row=0, column=1, padx=4, sticky="ew")

        ctk.CTkLabel(opts_row, text="Resolution:").grid(row=0, column=2, padx=(10, 6), sticky="w")
        self.cmb_resolution = ctk.CTkOptionMenu(
            opts_row,
            values=["1280x720", "1920x1080", "640x480"],
            command=self._on_resolution_changed,
            width=125,
        )
        self.cmb_resolution.set(f"{self.settings.frame_width}x{self.settings.frame_height}")
        self.cmb_resolution.grid(row=0, column=3, padx=4, sticky="ew")

        self.sw_mirror = ctk.CTkSwitch(
            cam_box,
            text="Flip Horizontal (Mirror)",
            command=self._on_mirror_toggled,
        )
        if self.settings.mirror_camera:
            self.sw_mirror.select()
        self.sw_mirror.grid(row=5, column=0, sticky="w", padx=12, pady=(4, 12))

        self.sw_flip_v = ctk.CTkSwitch(
            cam_box,
            text="Flip Vertical (Upside-Down)",
            command=self._on_flip_v_toggled,
        )
        if self.settings.flip_vertical:
            self.sw_flip_v.select()
        self.sw_flip_v.grid(row=5, column=1, sticky="w", padx=6, pady=(4, 12))

        # --- GIMMICK MODE SELECTION SECTION ---
        mode_box = ctk.CTkFrame(parent, corner_radius=8)
        mode_box.grid(row=1, column=0, sticky="ew", padx=8, pady=8)
        mode_box.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            mode_box,
            text="2. GIMMICK WORKFLOW MODE",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#00f3ff",
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(10, 4))

        mode_values = list(self.MODE_LABELS.values())
        self.cmb_mode = ctk.CTkOptionMenu(
            mode_box,
            values=mode_values,
            command=self._on_mode_changed,
            height=36,
        )
        self.cmb_mode.set(
            self.MODE_LABELS.get(
                self.settings.gimmick_mode, self.MODE_LABELS["5_STAGE_VIP_TRACKER"]
            )
        )
        self.cmb_mode.grid(row=1, column=0, sticky="ew", padx=12, pady=(4, 10))

        # Palm Gesture Sensitivity
        self.sw_require_palm = ctk.CTkSwitch(
            mode_box,
            text="Require Open Upright Palm Gesture",
            command=self._on_palm_req_changed,
        )
        if self.settings.require_raised_hand:
            self.sw_require_palm.select()
        self.sw_require_palm.grid(row=2, column=0, sticky="w", padx=12, pady=(2, 8))

        self.lbl_fingers = ctk.CTkLabel(
            mode_box, text=f"Minimum Extended Fingers: {self.settings.min_extended_fingers}"
        )
        self.lbl_fingers.grid(row=3, column=0, sticky="w", padx=12)
        self.sld_fingers = ctk.CTkSlider(
            mode_box,
            from_=2,
            to=5,
            number_of_steps=3,
            command=self._on_fingers_slider,
        )
        self.sld_fingers.set(self.settings.min_extended_fingers)
        self.sld_fingers.grid(row=4, column=0, sticky="ew", padx=12, pady=(2, 12))

        # Save & Reset Settings Buttons
        btn_action_row = ctk.CTkFrame(parent, fg_color="transparent")
        btn_action_row.grid(row=2, column=0, sticky="ew", padx=8, pady=10)
        btn_action_row.grid_columnconfigure(0, weight=1)
        btn_action_row.grid_columnconfigure(1, weight=1)

        ctk.CTkButton(
            btn_action_row,
            text="Save Settings as Default",
            height=38,
            fg_color="#1e8449",
            hover_color="#145a32",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._save_all_settings,
        ).grid(row=0, column=0, sticky="ew", padx=(0, 5))

        ctk.CTkButton(
            btn_action_row,
            text="Reset All Settings to Default",
            height=38,
            fg_color="#b03a2e",
            hover_color="#922b21",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self.action_reset_settings_to_default,
        ).grid(row=0, column=1, sticky="ew", padx=(5, 0))

    def _build_tab_zoom_and_timers(self, parent) -> None:
        parent.grid_columnconfigure(0, weight=1)
        self._slider_controls = {}

        def add_slider(row_idx, title_prefix, attr_name, min_v, max_v, unit="x"):
            frame = ctk.CTkFrame(parent, fg_color="transparent")
            frame.grid(row=row_idx, column=0, sticky="ew", padx=10, pady=4)
            frame.grid_columnconfigure(0, weight=1)

            val = getattr(self.settings, attr_name)
            lbl = ctk.CTkLabel(
                frame,
                text=f"{title_prefix}: {val:.2f}{unit}",
                font=ctk.CTkFont(size=12, weight="bold"),
            )
            lbl.grid(row=0, column=0, sticky="w")

            def on_change(v):
                v_float = round(float(v), 2)
                setattr(self.settings, attr_name, v_float)
                lbl.configure(text=f"{title_prefix}: {v_float:.2f}{unit}")
                self._sync_module_configs()

            sld = ctk.CTkSlider(frame, from_=min_v, to=max_v, command=on_change)
            sld.set(val)
            sld.grid(row=1, column=0, sticky="ew", pady=(2, 4))
            self._slider_controls[attr_name] = (sld, lbl, title_prefix, unit)
            return sld

        add_slider(0, "Step 2 Ready Auto-Follow Zoom (+30% = 1.30x)", "ready_track_zoom", 1.00, 2.20, "x")
        add_slider(1, "Step 3 Palm Scan Zoom", "palm_scan_zoom", 1.20, 3.20, "x")
        add_slider(2, "Step 4 Face Recognition Confirm Zoom", "face_confirm_zoom", 1.10, 2.80, "x")
        add_slider(3, "Camera Auto-Follow Pan Speed", "track_pan_smoothing", 0.03, 0.25, "")
        add_slider(4, "Step 3 Hand Scan Duration", "hand_scan_seconds", 1.5, 10.0, "s")
        add_slider(5, "Step 4 Face Confirm Duration", "face_confirm_seconds", 1.5, 10.0, "s")
        add_slider(6, "Step 5 Access Granted Hold before OBS Switch", "access_granted_hold_seconds", 0.5, 5.0, "s")

        ctk.CTkButton(
            parent,
            text="Reset All Settings to Default",
            height=36,
            fg_color="#b03a2e",
            hover_color="#922b21",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self.action_reset_settings_to_default,
        ).grid(row=7, column=0, sticky="ew", padx=10, pady=(10, 4))

    def _build_tab_obs_and_titles(self, parent) -> None:
        parent.grid_columnconfigure(0, weight=1)

        # --- OBS WEBSOCKET SECTION ---
        obs_box = ctk.CTkFrame(parent, corner_radius=8)
        obs_box.grid(row=0, column=0, sticky="ew", padx=8, pady=6)
        obs_box.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            obs_box,
            text="OBS STUDIO WEBSOCKET SETTINGS",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#00f3ff",
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(10, 6))

        ctk.CTkLabel(obs_box, text="OBS Host:").grid(row=1, column=0, sticky="w", padx=12, pady=4)
        self.ent_obs_host = ctk.CTkEntry(obs_box)
        self.ent_obs_host.insert(0, self.settings.obs_host)
        self.ent_obs_host.grid(row=1, column=1, sticky="ew", padx=12, pady=4)

        ctk.CTkLabel(obs_box, text="OBS Port:").grid(row=2, column=0, sticky="w", padx=12, pady=4)
        self.ent_obs_port = ctk.CTkEntry(obs_box)
        self.ent_obs_port.insert(0, str(self.settings.obs_port))
        self.ent_obs_port.grid(row=2, column=1, sticky="ew", padx=12, pady=4)

        ctk.CTkLabel(obs_box, text="OBS Password:").grid(row=3, column=0, sticky="w", padx=12, pady=3)
        self.ent_obs_pass = ctk.CTkEntry(obs_box, show="*")
        self.ent_obs_pass.insert(0, self.settings.obs_password)
        self.ent_obs_pass.grid(row=3, column=1, sticky="ew", padx=12, pady=3)

        ctk.CTkLabel(obs_box, text="Scene 1 (Scan):").grid(row=4, column=0, sticky="w", padx=12, pady=3)
        self.ent_obs_scan_scene = ctk.CTkEntry(obs_box)
        self.ent_obs_scan_scene.insert(0, self.settings.obs_scan_scene)
        self.ent_obs_scan_scene.grid(row=4, column=1, sticky="ew", padx=12, pady=3)

        ctk.CTkLabel(obs_box, text="Scene 2 (Countdown):").grid(row=5, column=0, sticky="w", padx=12, pady=3)
        self.ent_obs_scene = ctk.CTkEntry(obs_box)
        self.ent_obs_scene.insert(0, self.settings.obs_target_scene)
        self.ent_obs_scene.grid(row=5, column=1, sticky="ew", padx=12, pady=3)

        ctk.CTkLabel(obs_box, text="Scene 3 (Real Video):").grid(row=6, column=0, sticky="w", padx=12, pady=3)
        self.ent_obs_video_scene = ctk.CTkEntry(obs_box)
        self.ent_obs_video_scene.insert(0, self.settings.obs_actual_video_scene)
        self.ent_obs_video_scene.grid(row=6, column=1, sticky="ew", padx=12, pady=3)

        btn_row = ctk.CTkFrame(obs_box, fg_color="transparent")
        btn_row.grid(row=7, column=0, columnspan=2, sticky="ew", padx=12, pady=8)
        btn_row.grid_columnconfigure(0, weight=1)
        btn_row.grid_columnconfigure(1, weight=1)
        btn_row.grid_columnconfigure(2, weight=1)

        ctk.CTkButton(
            btn_row,
            text="Reconnect OBS",
            command=self._reconnect_obs,
        ).grid(row=0, column=0, padx=(0, 3), sticky="ew")

        ctk.CTkButton(
            btn_row,
            text="Test Scene 2 (10..0)",
            fg_color="#8e44ad",
            hover_color="#6c3483",
            command=self._test_obs_switch,
        ).grid(row=0, column=1, padx=3, sticky="ew")

        ctk.CTkButton(
            btn_row,
            text="Test Scene 3 (Video)",
            fg_color="#d35400",
            hover_color="#a04000",
            command=self._test_obs_scene3,
        ).grid(row=0, column=2, padx=(3, 0), sticky="ew")

        # --- TITLES SECTION ---
        title_box = ctk.CTkFrame(parent, corner_radius=8)
        title_box.grid(row=1, column=0, sticky="ew", padx=8, pady=6)
        title_box.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            title_box,
            text="HUD EVENT & OFFICIANT TITLES",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#00f3ff",
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(10, 6))

        ctk.CTkLabel(title_box, text="Header Title:").grid(row=1, column=0, sticky="w", padx=12, pady=3)
        self.ent_event_title = ctk.CTkEntry(title_box)
        self.ent_event_title.insert(0, self.settings.event_title)
        self.ent_event_title.grid(row=1, column=1, sticky="ew", padx=12, pady=3)

        ctk.CTkLabel(title_box, text="Officiant:").grid(row=2, column=0, sticky="w", padx=12, pady=3)
        self.ent_officiant = ctk.CTkEntry(title_box)
        self.ent_officiant.insert(0, self.settings.officiant_title)
        self.ent_officiant.grid(row=2, column=1, sticky="ew", padx=12, pady=3)

        ctk.CTkLabel(title_box, text="3-VIP Left:").grid(row=3, column=0, sticky="w", padx=12, pady=3)
        self.ent_vip1 = ctk.CTkEntry(title_box)
        self.ent_vip1.insert(0, self.settings.vip1_title)
        self.ent_vip1.grid(row=3, column=1, sticky="ew", padx=12, pady=3)

        ctk.CTkLabel(title_box, text="3-VIP Center:").grid(row=4, column=0, sticky="w", padx=12, pady=3)
        self.ent_vip2 = ctk.CTkEntry(title_box)
        self.ent_vip2.insert(0, self.settings.vip2_title)
        self.ent_vip2.grid(row=4, column=1, sticky="ew", padx=12, pady=3)

        ctk.CTkLabel(title_box, text="3-VIP Right:").grid(row=5, column=0, sticky="w", padx=12, pady=3)
        self.ent_vip3 = ctk.CTkEntry(title_box)
        self.ent_vip3.insert(0, self.settings.vip3_title)
        self.ent_vip3.grid(row=5, column=1, sticky="ew", padx=12, pady=3)

        ctk.CTkButton(
            title_box,
            text="Apply Titles & Save",
            fg_color="#1e8449",
            command=self._save_all_settings,
        ).grid(row=6, column=0, columnspan=2, sticky="ew", padx=12, pady=10)

    # ==========================================================================
    # UI EVENT HANDLERS & STAGE ACTIONS
    # ==========================================================================
    def _bind_keyboard_shortcuts(self) -> None:
        self.bind("<KeyPress-y>", lambda e: self._hotkey_guard(self.action_ready_tracking))
        self.bind("<KeyPress-Y>", lambda e: self._hotkey_guard(self.action_ready_tracking))
        self.bind("<KeyPress-r>", lambda e: self._hotkey_guard(self.action_reset_normal))
        self.bind("<KeyPress-R>", lambda e: self._hotkey_guard(self.action_reset_normal))
        self.bind("<KeyPress-h>", lambda e: self._hotkey_guard(self._hotkey_toggle_special_hud))
        self.bind("<KeyPress-H>", lambda e: self._hotkey_guard(self._hotkey_toggle_special_hud))
        self.bind("<space>", lambda e: self._hotkey_guard(self._hotkey_toggle_override))
        self.bind("<Return>", lambda e: self._hotkey_guard(self.action_advance_next_stage))
        self.bind("<KeyPress-1>", lambda e: self._hotkey_guard(lambda: self._hotkey_vip_lock(0)))
        self.bind("<KeyPress-2>", lambda e: self._hotkey_guard(lambda: self._hotkey_vip_lock(1)))
        self.bind("<KeyPress-3>", lambda e: self._hotkey_guard(lambda: self._hotkey_vip_lock(2)))
        self.bind("<KeyPress-a>", lambda e: self._hotkey_guard(self._hotkey_toggle_normal_follow))
        self.bind("<KeyPress-A>", lambda e: self._hotkey_guard(self._hotkey_toggle_normal_follow))
        self.bind("<bracketleft>", lambda e: self._hotkey_guard(lambda: self._nudge_normal_zoom(-0.10)))
        self.bind("<bracketright>", lambda e: self._hotkey_guard(lambda: self._nudge_normal_zoom(0.10)))

    def _hotkey_guard(self, fn) -> None:
        # Don't fire single-key hotkeys while typing inside a text entry box
        focused = self.focus_get()
        if isinstance(focused, ctk.CTkEntry) or (
            focused is not None and focused.winfo_class() == "Entry"
        ):
            return
        fn()

    def _hotkey_toggle_special_hud(self) -> None:
        self.sw_special_hud.toggle()
        self._on_toggle_special_hud()

    def _hotkey_toggle_override(self) -> None:
        self.sw_manual_override.toggle()
        self._on_toggle_manual_override()

    def _hotkey_vip_lock(self, idx: int) -> None:
        chk = [self.chk_vip1, self.chk_vip2, self.chk_vip3][idx]
        chk.toggle()
        self._toggle_vip_lock(idx)

    def transition_to(self, new_state: str) -> None:
        print(f"[GUI-STATE] {self.stage} -> {new_state}")
        self.stage = new_state
        self.stage_start_time = time.monotonic()

    def action_reset_normal(self) -> None:
        self.obs_triggered = False
        self.manual_override = False
        self.sw_manual_override.deselect()
        self._reset_vip_slots()
        self.chk_vip1.deselect()
        self.chk_vip2.deselect()
        self.chk_vip3.deselect()
        self.transition_to(self.STATE_1_NORMAL)
        threading.Thread(target=self.obs.switch_to_scan_scene, daemon=True).start()

    def action_ready_tracking(self) -> None:
        self.manual_override = False
        self.sw_manual_override.deselect()
        self.transition_to(self.STATE_2_READY_TRACK)

    def action_start_palm_scan(self) -> None:
        self.manual_override = True
        self.sw_manual_override.select()
        if self.settings.gimmick_mode == "3_VIP_SEQUENTIAL":
            for s in self.vip_slots:
                s.manual_locked = True
            self.transition_to(self.STATE_3VIP_SPOT_1)
        elif self.settings.gimmick_mode == "3_VIP_TRINITY_LINK":
            for s in self.vip_slots:
                s.manual_locked = True
            self.transition_to(self.STATE_3_HAND_SCAN)
        else:
            self.transition_to(self.STATE_3_HAND_SCAN)

    def action_start_face_confirm(self) -> None:
        self.manual_override = True
        self.sw_manual_override.select()
        self.transition_to(self.STATE_4_FACE_CONFIRM)

    def action_trigger_access_granted(self) -> None:
        self.manual_override = True
        self.sw_manual_override.select()
        for s in self.vip_slots:
            s.verified = True
        self.obs_triggered = False
        self.transition_to(self.STATE_5_ACCESS_GRANTED)

    def action_advance_next_stage(self) -> None:
        if self.stage == self.STATE_1_NORMAL:
            self.action_ready_tracking()
        elif self.stage == self.STATE_2_READY_TRACK:
            self.action_start_palm_scan()
        elif self.stage == self.STATE_3_HAND_SCAN:
            if self.settings.gimmick_mode in ("SINGLE_PALM_ONLY", "3_VIP_TRINITY_LINK"):
                self.action_trigger_access_granted()
            else:
                self.action_start_face_confirm()
        elif self.stage == self.STATE_4_FACE_CONFIRM:
            self.action_trigger_access_granted()
        elif self.stage == self.STATE_5_ACCESS_GRANTED:
            self.obs.switch_to_gimmick_scene()

    def _on_toggle_special_hud(self) -> None:
        self.show_special_track_hud = bool(self.sw_special_hud.get())

    def _hotkey_toggle_normal_follow(self) -> None:
        self.sw_normal_follow.toggle()
        self._on_toggle_normal_follow()

    def _on_toggle_normal_follow(self) -> None:
        self.settings.normal_auto_follow = bool(self.sw_normal_follow.get())
        if hasattr(self, "sw_tab_normal_follow"):
            if self.settings.normal_auto_follow:
                self.sw_tab_normal_follow.select()
            else:
                self.sw_tab_normal_follow.deselect()
        self.settings.save()
        print(f"[NORMAL-MODE] Auto-Follow Speaker: {self.settings.normal_auto_follow}")

    def _on_tab_normal_follow_toggled(self) -> None:
        self.settings.normal_auto_follow = bool(self.sw_tab_normal_follow.get())
        if self.settings.normal_auto_follow:
            self.sw_normal_follow.select()
        else:
            self.sw_normal_follow.deselect()
        self.settings.save()
        print(f"[NORMAL-MODE] Auto-Follow Speaker: {self.settings.normal_auto_follow}")

    def _on_speaker_mode_changed(self, selected_label: str) -> None:
        mode = self.LABEL_TO_SPK_MODE.get(selected_label, "STANDARD")
        self.settings.speaker_tracking_mode = mode
        self.settings.save()
        print(f"[SPEAKER-TRACKER] Tracking mode set to: {mode}")

    def _refresh_reference_thumbnail_ui(self) -> None:
        if self.speaker_engine.has_reference() and self.speaker_engine.ref_thumbnail_bgr is not None:
            rgb = cv2.cvtColor(self.speaker_engine.ref_thumbnail_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            ctk_thumb = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(76, 76))
            self.lbl_ref_thumb.configure(image=ctk_thumb, text="")
            self.lbl_ref_thumb._image_ref = ctk_thumb
            self.lbl_ref_status.configure(
                text="Reference Speaker: Enrolled [OK]", text_color="#00ff88"
            )
        else:
            self.lbl_ref_thumb.configure(image=None, text="No Photo")
            self.lbl_ref_status.configure(
                text="Reference Speaker: None", text_color="#ffb800"
            )

    def _action_upload_speaker_photo(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select Reference Speaker Photo",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.webp *.bmp"), ("All Files", "*.*")],
        )
        if not file_path:
            return
        ok, msg = self.speaker_engine.enroll_from_image_file(file_path)
        self._refresh_reference_thumbnail_ui()
        if ok:
            self.settings.speaker_tracking_mode = "PHOTO_MATCH"
            self.cmb_speaker_mode.set(self.SPK_MODE_LABELS["PHOTO_MATCH"])
            self.settings.save()
        else:
            self.lbl_ref_status.configure(text=msg, text_color="#ff5555")

    def _action_snap_live_speaker(self) -> None:
        if self._latest_raw_bgr is None:
            self.lbl_ref_status.configure(text="Camera not ready yet.", text_color="#ff5555")
            return
        ok, msg = self.speaker_engine.enroll_from_live_frame(
            self._latest_raw_bgr, self._latest_face_lms_list, face_index=0
        )
        self._refresh_reference_thumbnail_ui()
        if ok:
            self.settings.speaker_tracking_mode = "PHOTO_MATCH"
            self.cmb_speaker_mode.set(self.SPK_MODE_LABELS["PHOTO_MATCH"])
            self.settings.save()
        else:
            self.lbl_ref_status.configure(text=msg, text_color="#ff5555")

    def _action_clear_speaker_photo(self) -> None:
        self.speaker_engine.clear_reference()
        self._refresh_reference_thumbnail_ui()
        self.settings.speaker_tracking_mode = "STANDARD"
        self.cmb_speaker_mode.set(self.SPK_MODE_LABELS["STANDARD"])
        self.settings.save()

    def _on_match_thresh_slider(self, val: float) -> None:
        v = round(float(val), 2)
        self.settings.speaker_match_threshold = v
        self.lbl_match_thresh.configure(text=f"Photo Match Threshold: {int(v * 100)}%")
        self.settings.save()

    def _on_spk_debug_hud_toggled(self) -> None:
        self.settings.speaker_debug_hud = bool(self.sw_spk_debug_hud.get())
        self.settings.save()

    def _on_spk_debug_obs_toggled(self) -> None:
        self.settings.speaker_debug_on_obs = bool(self.sw_spk_debug_obs.get())
        self.settings.save()

    def _on_spk_anticipation_toggled(self) -> None:
        self.settings.speaker_enable_anticipation = bool(self.sw_spk_anticipation.get())
        self.settings.save()

    def _on_normal_zoom_slider(self, val: float) -> None:
        z = round(max(1.00, min(2.50, float(val))), 2)
        self.settings.normal_zoom = z
        self.lbl_normal_zoom.configure(text=f"Normal Zoom: {z:.2f}x")
        if hasattr(self, "_speaker_sliders") and "normal_zoom" in self._speaker_sliders:
            s, lbl, tp, u = self._speaker_sliders["normal_zoom"]
            s.set(z)
            lbl.configure(text=f"{tp}: {z:.2f}{u}")
        self._sync_module_configs()

    def _set_normal_zoom(self, z: float) -> None:
        z = round(max(1.00, min(2.50, float(z))), 2)
        self.settings.normal_zoom = z
        self.sld_normal_zoom.set(z)
        self.lbl_normal_zoom.configure(text=f"Normal Zoom: {z:.2f}x")
        if hasattr(self, "_speaker_sliders") and "normal_zoom" in self._speaker_sliders:
            s, lbl, tp, u = self._speaker_sliders["normal_zoom"]
            s.set(z)
            lbl.configure(text=f"{tp}: {z:.2f}{u}")
        self._sync_module_configs()

    def _nudge_normal_zoom(self, delta: float) -> None:
        self._set_normal_zoom(self.settings.normal_zoom + delta)

    def _on_toggle_manual_override(self) -> None:
        self.manual_override = bool(self.sw_manual_override.get())
        if self.settings.gimmick_mode in ("3_VIP_TRINITY_LINK", "3_VIP_SEQUENTIAL"):
            for s in self.vip_slots:
                s.manual_locked = self.manual_override

    def _toggle_vip_lock(self, idx: int) -> None:
        chk = [self.chk_vip1, self.chk_vip2, self.chk_vip3][idx]
        self.vip_slots[idx].manual_locked = bool(chk.get())

    def _on_toggle_projector_window(self) -> None:
        self.settings.show_projector_window = bool(self.sw_projector.get())

    def _on_source_type_changed(self, selected_val: str) -> None:
        if "RTSP" in selected_val:
            url = self.ent_rtsp_url.get().strip() if hasattr(self, "ent_rtsp_url") else self.settings.rtsp_url
            if url:
                self.settings.rtsp_url = url
            self.settings.video_source_type = "RTSP"
            print(f"[CAMERA] Switching video source to RTSP: {self.settings.rtsp_url}")
        else:
            self.settings.video_source_type = "CAMERA"
            print(f"[CAMERA] Switching video source to local Camera #{self.settings.camera_index}")
        self.settings.save()
        self._reopen_camera_requested = True

    def _on_connect_rtsp(self) -> None:
        url = self.ent_rtsp_url.get().strip()
        if not url:
            return
        self.settings.rtsp_url = url
        self.settings.video_source_type = "RTSP"
        if hasattr(self, "seg_source_type"):
            self.seg_source_type.set("RTSP Network Camera")
        self.settings.save()
        self._reopen_camera_requested = True
        print(f"[CAMERA] Requesting live switch to RTSP stream: {url} ({self.settings.rtsp_transport})")

    def _on_rtsp_transport_changed(self, val: str) -> None:
        self.settings.rtsp_transport = "UDP" if "UDP" in val.upper() else "TCP"
        self.settings.save()
        if self.settings.video_source_type == "RTSP":
            self._reopen_camera_requested = True

    def _on_camera_dropdown_changed(self, selected_label: str) -> None:
        m = re.match(r"\[(\d+)\]", selected_label)
        if m:
            new_idx = int(m.group(1))
            self.settings.camera_index = new_idx
            self.settings.video_source_type = "CAMERA"
            if hasattr(self, "seg_source_type"):
                self.seg_source_type.set("USB / Webcam")
            self._sync_module_configs()
            self.settings.save()
            self._reopen_camera_requested = True
            print(f"[CAMERA] Requesting live switch to camera index {new_idx} ({selected_label})")

    def _refresh_camera_list(self) -> None:
        self.camera_list = enumerate_system_cameras()
        labels = [lbl for _, lbl in self.camera_list]
        self.cmb_camera.configure(values=labels)
        for idx, lbl in self.camera_list:
            if idx == self.settings.camera_index:
                self.cmb_camera.set(lbl)
                break

    def _on_backend_changed(self, val: str) -> None:
        self.settings.camera_backend = "DSHOW" if "DSHOW" in val else "AUTO"
        self._reopen_camera_requested = True

    def _on_resolution_changed(self, val: str) -> None:
        w, h = map(int, val.split("x"))
        self.settings.frame_width = w
        self.settings.frame_height = h
        self._sync_module_configs()
        self._reopen_camera_requested = True

    def _on_mirror_toggled(self) -> None:
        self.settings.mirror_camera = bool(self.sw_mirror.get())
        self._sync_module_configs()
        self.settings.save()

    def _on_flip_v_toggled(self) -> None:
        self.settings.flip_vertical = bool(self.sw_flip_v.get())
        self.settings.save()

    def _on_mode_changed(self, selected_label: str) -> None:
        mode_key = self.LABEL_TO_MODE.get(selected_label, "5_STAGE_VIP_TRACKER")
        self.settings.gimmick_mode = mode_key
        self.action_reset_normal()

    def _on_palm_req_changed(self) -> None:
        self.settings.require_raised_hand = bool(self.sw_require_palm.get())
        self._sync_module_configs()

    def _on_fingers_slider(self, val: float) -> None:
        v = int(round(val))
        self.settings.min_extended_fingers = v
        self.lbl_fingers.configure(text=f"Minimum Extended Fingers: {v}")
        self._sync_module_configs()

    def _pull_text_entries(self) -> None:
        if hasattr(self, "ent_rtsp_url"):
            rtsp_val = self.ent_rtsp_url.get().strip()
            if rtsp_val:
                self.settings.rtsp_url = rtsp_val
        self.settings.obs_host = self.ent_obs_host.get().strip() or "localhost"
        try:
            self.settings.obs_port = int(self.ent_obs_port.get().strip())
        except ValueError:
            self.settings.obs_port = 4455
        self.settings.obs_password = self.ent_obs_pass.get()
        self.settings.obs_scan_scene = self.ent_obs_scan_scene.get().strip() or "Scanning"
        self.settings.obs_target_scene = self.ent_obs_scene.get().strip() or "GimmickVideo"
        self.settings.obs_actual_video_scene = self.ent_obs_video_scene.get().strip() or "Video"

        self.settings.event_title = self.ent_event_title.get().strip() or self.settings.event_title
        self.settings.officiant_title = self.ent_officiant.get().strip() or self.settings.officiant_title
        self.settings.vip1_title = self.ent_vip1.get().strip() or self.settings.vip1_title
        self.settings.vip2_title = self.ent_vip2.get().strip() or self.settings.vip2_title
        self.settings.vip3_title = self.ent_vip3.get().strip() or self.settings.vip3_title
        self._sync_module_configs()

    def _reconnect_obs(self) -> None:
        self._pull_text_entries()
        self.obs.connect()

    def _test_obs_switch(self) -> None:
        self._pull_text_entries()
        self.obs.switch_to_gimmick_scene()

    def _test_obs_scene3(self) -> None:
        self._pull_text_entries()
        self.obs.switch_to_actual_video_scene()

    def _save_all_settings(self) -> None:
        self._pull_text_entries()
        self.settings.save()
        print(f"[SETTINGS] Saved settings to {SETTINGS_FILE}")

    def action_reset_settings_to_default(self) -> None:
        """Resets all camera, zoom, timer, mode, and title settings to factory defaults."""
        saved_obs_pwd = self.settings.obs_password
        self.settings = GimmickSettings(obs_password=saved_obs_pwd)
        self.settings.save()
        self._sync_module_configs()

        # Refresh GUI widgets to match factory defaults
        if hasattr(self, "seg_source_type"):
            self.seg_source_type.set("USB / Webcam")
        if hasattr(self, "ent_rtsp_url"):
            self.ent_rtsp_url.delete(0, "end")
            self.ent_rtsp_url.insert(0, self.settings.rtsp_url)
        if hasattr(self, "cmb_rtsp_transport"):
            self.cmb_rtsp_transport.set("TCP (Reliable)")
        for idx, lbl in self.camera_list:
            if idx == self.settings.camera_index:
                self.cmb_camera.set(lbl)
                break
        self.cmb_backend.set("DSHOW (Fastest)")
        self.cmb_resolution.set(f"{self.settings.frame_width}x{self.settings.frame_height}")
        self.sw_mirror.deselect()
        self.sw_flip_v.deselect()
        self.cmb_mode.set(self.MODE_LABELS[self.settings.gimmick_mode])
        self.sw_require_palm.select()
        self.sld_fingers.set(self.settings.min_extended_fingers)
        self.lbl_fingers.configure(
            text=f"Minimum Extended Fingers: {self.settings.min_extended_fingers}"
        )

        for attr_name, (sld, lbl, title_prefix, unit) in self._slider_controls.items():
            val = getattr(self.settings, attr_name)
            sld.set(val)
            lbl.configure(text=f"{title_prefix}: {val:.2f}{unit}")

        if hasattr(self, "_speaker_sliders"):
            for attr_name, (sld, lbl, title_prefix, unit) in self._speaker_sliders.items():
                val = getattr(self.settings, attr_name)
                sld.set(val)
                lbl.configure(text=f"{title_prefix}: {val:.2f}{unit}")

        self.sw_tab_normal_follow.deselect()
        self.cmb_speaker_mode.set(self.SPK_MODE_LABELS["STANDARD"])
        self.sw_spk_debug_hud.deselect()
        self.sw_spk_debug_obs.deselect()
        self.sw_spk_anticipation.select()
        self.sld_match_thresh.set(self.settings.speaker_match_threshold)
        self.lbl_match_thresh.configure(
            text=f"Photo Match Threshold: {int(self.settings.speaker_match_threshold * 100)}%"
        )

        for ent, val in [
            (self.ent_obs_host, self.settings.obs_host),
            (self.ent_obs_port, str(self.settings.obs_port)),
            (self.ent_obs_scan_scene, self.settings.obs_scan_scene),
            (self.ent_obs_scene, self.settings.obs_target_scene),
            (self.ent_obs_video_scene, self.settings.obs_actual_video_scene),
            (self.ent_event_title, self.settings.event_title),
            (self.ent_officiant, self.settings.officiant_title),
            (self.ent_vip1, self.settings.vip1_title),
            (self.ent_vip2, self.settings.vip2_title),
            (self.ent_vip3, self.settings.vip3_title),
        ]:
            ent.delete(0, "end")
            ent.insert(0, val)

        self.sw_projector.deselect()
        self.sw_normal_follow.deselect()
        self._set_normal_zoom(self.settings.normal_zoom)
        self.action_reset_normal()
        self._reopen_camera_requested = True
        print("[SETTINGS] All settings reset to factory defaults and saved.")

    def _copy_stream_url(self) -> None:
        url = f"http://localhost:{self.settings.stream_port}/camera"
        self.clipboard_clear()
        self.clipboard_append(url)
        print(f"[CLIPBOARD] Copied OBS Stream URL: {url}")

    # ==========================================================================
    # BACKGROUND VIDEO PROCESSING & MEDIAPIPE WORKER LOOP
    # ==========================================================================
    def _get_device_name_for_index(self, idx: int) -> Optional[str]:
        for c_idx, label in self.camera_list:
            if c_idx == idx:
                # Extract "USB Video" from "[0] USB Video"
                m = re.match(r"\[\d+\]\s+(.+)$", label)
                if m:
                    name = m.group(1).strip()
                    if not name.startswith("Camera Device "):
                        return name
        return None

    def _open_camera_capture(self):
        if self.settings.video_source_type == "RTSP" and self.settings.rtsp_url.strip():
            return FFmpegRTSPCapture(
                rtsp_url=self.settings.rtsp_url.strip(),
                width=self.settings.frame_width,
                height=self.settings.frame_height,
                transport=self.settings.rtsp_transport,
            )

        idx = self.settings.camera_index
        dev_name = self._get_device_name_for_index(idx)
        if dev_name:
            # Ensure OBS Studio isn't holding an exclusive dshow_input lock on this USB device
            release_obs_camera_lock(self.obs, dev_name)
            prefer_mjpeg = "virtual" not in dev_name.lower()
            return FFmpegDirectShowCapture(
                device_name=dev_name,
                width=self.settings.frame_width,
                height=self.settings.frame_height,
                prefer_mjpeg=prefer_mjpeg,
            )

        cap = cv2.VideoCapture(idx)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.frame_height)
        return cap

    def _video_worker_loop(self) -> None:
        hand_options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=tracker_mod.CONFIG.hand_model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=6,
            min_hand_detection_confidence=0.48,
            min_hand_presence_confidence=0.48,
            min_tracking_confidence=0.48,
        )
        face_options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=tracker_mod.CONFIG.face_model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=5,
            min_face_detection_confidence=0.42,
            min_face_presence_confidence=0.42,
            min_tracking_confidence=0.42,
        )

        start_monotonic = time.monotonic()
        last_fps_time = start_monotonic
        frame_counter = 0
        last_timestamp_ms = 0
        proj_win_name = "Projector Output (Inauguration Gimmick)"

        with (
            mp_vision.HandLandmarker.create_from_options(hand_options) as hand_landmarker,
            mp_vision.FaceLandmarker.create_from_options(face_options) as face_landmarker,
        ):
            while self.running:
                if self._reopen_camera_requested or self._cap is None:
                    self._reopen_camera_requested = False
                    if self._cap is not None:
                        try:
                            self._cap.release()
                        except Exception:
                            pass
                    self._cap = self._open_camera_capture()

                ok, frame = self._cap.read() if self._cap is not None else (False, None)
                if not ok or frame is None:
                    frame = np.zeros(
                        (self.settings.frame_height, self.settings.frame_width, 3), dtype=np.uint8
                    )
                    no_sig_msg = (
                        f"CONNECTING / NO SIGNAL ON RTSP: {self.settings.rtsp_url}"
                        if self.settings.video_source_type == "RTSP"
                        else f"NO SIGNAL ON CAMERA [{self.settings.camera_index}] - SELECT ANOTHER CAMERA IN GUI"
                    )
                    cv2.putText(
                        frame,
                        no_sig_msg,
                        (45, self.settings.frame_height // 2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.72,
                        (0, 140, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    time.sleep(0.03)
                else:
                    if (
                        frame.shape[1] != self.settings.frame_width
                        or frame.shape[0] != self.settings.frame_height
                    ):
                        frame = cv2.resize(
                            frame, (self.settings.frame_width, self.settings.frame_height)
                        )
                    if self.settings.mirror_camera:
                        frame = cv2.flip(frame, 1)
                    if self.settings.flip_vertical:
                        frame = cv2.flip(frame, 0)

                now = time.monotonic()
                frame_counter += 1
                if now - last_fps_time >= 0.5:
                    self.fps = frame_counter / (now - last_fps_time)
                    frame_counter = 0
                    last_fps_time = now

                h, w = frame.shape[:2]
                raw_ts = max(1, int((now - start_monotonic) * 1000))
                timestamp_ms = max(last_timestamp_ms + 1, raw_ts)
                last_timestamp_ms = timestamp_ms

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                mode = self.settings.gimmick_mode

                # Run MediaPipe inference safely
                try:
                    hand_res = hand_landmarker.detect_for_video(mp_image, timestamp_ms)
                    face_res = face_landmarker.detect_for_video(mp_image, timestamp_ms)
                    hand_lms_list = hand_res.hand_landmarks if hand_res else None
                    face_lms_list = face_res.face_landmarks if face_res else None
                except Exception as exc:
                    print(f"[MEDIAPIPE] Frame inference warning: {exc}")
                    hand_lms_list = None
                    face_lms_list = None

                valid_hands = []
                if hand_lms_list:
                    for hlm in hand_lms_list:
                        if not self.settings.require_raised_hand or tracker_mod.is_open_raised_palm(
                            hlm, self.settings.min_extended_fingers
                        ):
                            valid_hands.append(hlm)

                raw_hand = valid_hands[0] if valid_hands else None
                hand_detected = len(valid_hands) > 0
                if hand_detected:
                    self.last_hand_seen_time = now

                # Store latest raw frame & face landmarks for 1-click Live Speaker Snap
                self._latest_raw_bgr = frame
                self._latest_face_lms_list = face_lms_list
                self._detected_face_count = len(face_lms_list) if face_lms_list else 0

                # Run AI Speaker Tracker Engine (Multi-face identity match + 3D Head-Pose Direction Prediction)
                analyzed_faces, target_speaker, pred_cx, pred_cy = (
                    self.speaker_engine.analyze_faces_and_predict_target(
                        bgr_frame=frame,
                        face_landmarks_list=face_lms_list,
                        tracking_mode=self.settings.speaker_tracking_mode,
                        similarity_threshold=self.settings.speaker_match_threshold,
                        predictive_lead_strength=self.settings.speaker_predictive_lead,
                        enable_direction_anticipation=self.settings.speaker_enable_anticipation,
                        deadzone_pct=self.settings.speaker_deadzone_pct,
                        headroom_offset_pct=self.settings.speaker_headroom_pct,
                        now=now,
                    )
                )

                raw_face = (
                    target_speaker.landmarks
                    if (target_speaker is not None and target_speaker.landmarks is not None)
                    else (face_lms_list[0] if face_lms_list else None)
                )
                face_detected = target_speaker is not None or (raw_face is not None)
                if target_speaker is not None:
                    self.last_face_seen_time = now
                    self.person_cx += (pred_cx - self.person_cx) * 0.30
                    self.person_cy += (pred_cy - self.person_cy) * 0.30
                    self.person_radius += (target_speaker.radius - self.person_radius) * 0.20
                elif raw_face is not None and self.settings.speaker_tracking_mode != "PHOTO_MATCH":
                    self.last_face_seen_time = now
                    fx, fy, fr = tracker_mod.compute_face_center_and_radius(raw_face, w, h)
                    self.person_cx += (fx - self.person_cx) * 0.25
                    self.person_cy += (fy - self.person_cy) * 0.25
                    self.person_radius += (fr - self.person_radius) * 0.20

                if self.manual_override:
                    hand_detected = True
                    face_detected = True
                    self.last_hand_seen_time = now
                    self.last_face_seen_time = now

                hand_active = (now - self.last_hand_seen_time) <= self.settings.tracking_grace_seconds
                face_active = (now - self.last_face_seen_time) <= (
                    self.settings.tracking_grace_seconds + 0.5
                )
                elapsed = now - self.stage_start_time

                # --------------------------------------------------------------
                # MODE A: 3-VIP MODES (TRINITY LINK / SEQUENTIAL SPOTLIGHT)
                # --------------------------------------------------------------
                if mode in ("3_VIP_TRINITY_LINK", "3_VIP_SEQUENTIAL"):
                    display_frame = self._process_3vip_frame(
                        frame, valid_hands, face_lms_list, w, h, now, elapsed
                    )
                    gui_frame = display_frame
                else:
                    # ----------------------------------------------------------
                    # MODE B: 5-STAGE VIP TRACKER / DUAL PALM+FACE / SINGLE PALM
                    # ----------------------------------------------------------
                    display_frame, gui_frame = self._process_single_vip_frame(
                        frame,
                        mode,
                        raw_hand,
                        raw_face,
                        analyzed_faces,
                        target_speaker,
                        hand_detected,
                        hand_active,
                        face_active,
                        w,
                        h,
                        now,
                        elapsed,
                    )

                # Push clean broadcast frame to OBS Stream Server
                self.stream_server.update_frame(display_frame)

                # Update GUI preview PIL image (may include operator-only Speaker Debug HUD)
                preview_rgb = cv2.cvtColor(gui_frame, cv2.COLOR_BGR2RGB)
                self._latest_gui_pil = Image.fromarray(preview_rgb)

                # Optional External Projector Window
                if self.settings.show_projector_window:
                    if not self._projector_window_open:
                        cv2.namedWindow(proj_win_name, cv2.WINDOW_NORMAL)
                        self._projector_window_open = True
                    cv2.imshow(proj_win_name, display_frame)
                    cv2.waitKey(1)
                elif self._projector_window_open:
                    cv2.destroyWindow(proj_win_name)
                    self._projector_window_open = False

        if self._cap is not None:
            self._cap.release()
        cv2.destroyAllWindows()

    def _process_single_vip_frame(
        self,
        frame: np.ndarray,
        mode: str,
        raw_hand,
        raw_face,
        analyzed_faces: list,
        target_speaker,
        hand_detected: bool,
        hand_active: bool,
        face_active: bool,
        w: int,
        h: int,
        now: float,
        elapsed: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.stage == self.STATE_1_NORMAL:
            self.current_zoom += (
                self.settings.normal_zoom - self.current_zoom
            ) * self.settings.zoom_smoothing
            if self.settings.normal_auto_follow:
                self.cam_cx += (self.person_cx - self.cam_cx) * self.settings.speaker_pan_speed
                self.cam_cy += (self.person_cy - self.cam_cy) * self.settings.speaker_pan_smoothing if hasattr(self.settings, "speaker_pan_smoothing") else (self.person_cy - self.cam_cy) * self.settings.speaker_pan_speed
                self.target_radius_raw += (self.person_radius - self.target_radius_raw) * 0.15
            else:
                self.cam_cx += (w / 2.0 - self.cam_cx) * 0.08
                self.cam_cy += (h / 2.0 - self.cam_cy) * 0.08

            # In Dual or Single Palm modes, raising a hand from IDLE starts palm scan automatically
            if mode in ("DUAL_PALM_FACE", "SINGLE_PALM_ONLY") and hand_detected:
                self.transition_to(self.STATE_3_HAND_SCAN)

        elif self.stage == self.STATE_2_READY_TRACK:
            self.current_zoom += (
                self.settings.ready_track_zoom - self.current_zoom
            ) * self.settings.zoom_smoothing
            self.cam_cx += (self.person_cx - self.cam_cx) * self.settings.track_pan_smoothing
            self.cam_cy += (self.person_cy - self.cam_cy) * self.settings.track_pan_smoothing
            self.target_radius_raw += (self.person_radius - self.target_radius_raw) * 0.15

            if hand_detected:
                self.transition_to(self.STATE_3_HAND_SCAN)

        elif self.stage == self.STATE_3_HAND_SCAN:
            if raw_hand is not None:
                px, py, pr = tracker_mod.compute_palm_center_and_radius(raw_hand, w, h)
                self.cam_cx += (px - self.cam_cx) * 0.13
                self.cam_cy += (py - self.cam_cy) * 0.13
                self.target_radius_raw += (pr - self.target_radius_raw) * 0.18

            progress = min(1.0, elapsed / self.settings.hand_scan_seconds)
            if not hand_active and not self.manual_override and progress < 0.55:
                prev = (
                    self.STATE_2_READY_TRACK
                    if mode == "5_STAGE_VIP_TRACKER"
                    else self.STATE_1_NORMAL
                )
                self.transition_to(prev)
            else:
                start_z = (
                    self.settings.ready_track_zoom
                    if mode == "5_STAGE_VIP_TRACKER"
                    else self.settings.normal_zoom
                )
                desired_z = start_z + (self.settings.palm_scan_zoom - start_z) * min(
                    1.0, progress * 1.35
                )
                self.current_zoom += (desired_z - self.current_zoom) * max(
                    self.settings.zoom_smoothing, 0.12
                )
                if elapsed >= self.settings.hand_scan_seconds:
                    if mode == "SINGLE_PALM_ONLY":
                        self.transition_to(self.STATE_5_ACCESS_GRANTED)
                    else:
                        self.transition_to(self.STATE_4_FACE_CONFIRM)

        elif self.stage == self.STATE_4_FACE_CONFIRM:
            self.cam_cx += (self.person_cx - self.cam_cx) * 0.13
            self.cam_cy += (self.person_cy - self.cam_cy) * 0.13
            self.target_radius_raw += (self.person_radius - self.target_radius_raw) * 0.18
            self.current_zoom += (
                self.settings.face_confirm_zoom - self.current_zoom
            ) * self.settings.zoom_smoothing

            if not face_active and elapsed < 1.0:
                self.stage_start_time = now - 0.2

            if elapsed >= self.settings.face_confirm_seconds:
                self.transition_to(self.STATE_5_ACCESS_GRANTED)

        elif self.stage == self.STATE_5_ACCESS_GRANTED:
            if mode != "SINGLE_PALM_ONLY":
                self.cam_cx += (self.person_cx - self.cam_cx) * 0.13
                self.cam_cy += (self.person_cy - self.cam_cy) * 0.13
                self.current_zoom += (
                    self.settings.face_confirm_zoom - self.current_zoom
                ) * self.settings.zoom_smoothing

            if not self.obs_triggered and elapsed >= self.settings.access_granted_hold_seconds:
                self.obs_triggered = True
                self.obs.switch_to_gimmick_scene()

        # Render Zoom & HUD
        display_frame, crop_rect = tracker_mod.apply_digital_zoom(
            frame, self.cam_cx, self.cam_cy, self.current_zoom
        )
        focus_pt = tracker_mod.raw_to_zoomed_pt(self.cam_cx, self.cam_cy, crop_rect, w, h)
        focus_radius = int(self.target_radius_raw * self.current_zoom)

        if self.stage == self.STATE_1_NORMAL and self.settings.speaker_debug_hud:
            debug_frame = ste.draw_speaker_tracking_debug_hud(
                canvas=display_frame,
                engine=self.speaker_engine,
                analyzed_faces=analyzed_faces,
                target_face=target_speaker,
                crop_rect=crop_rect,
                raw_w=w,
                raw_h=h,
                current_zoom=self.current_zoom,
                tracking_mode=self.settings.speaker_tracking_mode,
                similarity_threshold=self.settings.speaker_match_threshold,
                deadzone_pct=self.settings.speaker_deadzone_pct,
                enable_anticipation=self.settings.speaker_enable_anticipation,
            )
            if self.settings.speaker_debug_on_obs:
                return debug_frame, debug_frame
            return display_frame, debug_frame

        elif self.stage == self.STATE_2_READY_TRACK and self.show_special_track_hud:
            tracked_pt = tracker_mod.raw_to_zoomed_pt(
                self.person_cx, self.person_cy, crop_rect, w, h
            )
            tracker_mod.draw_step2_special_tracking_hud(
                display_frame,
                tracked_pt,
                int(self.person_radius * self.current_zoom),
                self.cam_cx,
                self.cam_cy,
                self.current_zoom,
                face_active,
                now,
            )
        elif self.stage == self.STATE_3_HAND_SCAN:
            prog = min(1.0, (now - self.stage_start_time) / self.settings.hand_scan_seconds)
            z_hand = (
                [tracker_mod.raw_to_zoomed_pt(lm.x * w, lm.y * h, crop_rect, w, h) for lm in raw_hand]
                if raw_hand is not None
                else None
            )
            tracker_mod.draw_step3_palm_scan_hud(
                display_frame, focus_pt, focus_radius, z_hand, prog, self.current_zoom, now
            )
        elif self.stage == self.STATE_4_FACE_CONFIRM:
            prog = min(1.0, (now - self.stage_start_time) / self.settings.face_confirm_seconds)
            z_face = (
                [tracker_mod.raw_to_zoomed_pt(lm.x * w, lm.y * h, crop_rect, w, h) for lm in raw_face]
                if raw_face is not None
                else None
            )
            tracker_mod.draw_step4_and_5_face_confirm_hud(
                display_frame, focus_pt, focus_radius, z_face, prog, now, is_authorized=False
            )
        elif self.stage == self.STATE_5_ACCESS_GRANTED:
            z_face = (
                [tracker_mod.raw_to_zoomed_pt(lm.x * w, lm.y * h, crop_rect, w, h) for lm in raw_face]
                if raw_face is not None
                else None
            )
            tracker_mod.draw_step4_and_5_face_confirm_hud(
                display_frame,
                focus_pt,
                focus_radius,
                z_face,
                1.0,
                now,
                is_authorized=True,
                auth_elapsed=now - self.stage_start_time,
            )

        return display_frame, display_frame

    def _process_3vip_frame(
        self, frame: np.ndarray, valid_hands: list, face_landmarks_list, w: int, h: int, now: float, elapsed: float
    ) -> np.ndarray:
        # Assign detected hands to Left / Center / Right VIP slots
        for s in self.vip_slots:
            if not s.manual_locked:
                s.raw_landmarks = None

        if valid_hands:
            items = []
            for lm in valid_hands:
                cx, cy, r = vip3_mod.compute_palm_center_and_radius(lm, w, h)
                items.append((cx, cy, r, lm))
            items.sort(key=lambda x: x[0])
            distinct = []
            for it in items:
                if not distinct or abs(it[0] - distinct[-1][0]) > w * 0.09:
                    distinct.append(it)
            distinct = distinct[:3]

            used = set()
            for cx, cy, r, lm in distinct:
                best = min(
                    (s for s in self.vip_slots if s.index not in used),
                    key=lambda s: abs(cx - w * s.default_x_ratio),
                )
                used.add(best.index)
                best.cx += (cx - best.cx) * 0.22
                best.cy += (cy - best.cy) * 0.22
                best.radius += (r - best.radius) * 0.2
                best.last_seen = now
                best.raw_landmarks = lm

        active_flags = [
            s.is_active(now, self.settings.tracking_grace_seconds) for s in self.vip_slots
        ]
        all_three = all(active_flags)
        active_count = sum(1 for a in active_flags if a)

        xs = [s.cx for s in self.vip_slots]
        ys = [s.cy for s in self.vip_slots]
        gx = (min(xs) + max(xs)) / 2.0
        gy = (min(ys) + max(ys)) / 2.0
        gzoom = 1.35

        stage_label = f"WAITING FOR ALL 3 OFFICIANT PALMS ({active_count}/3 DETECTED)"
        stage_progress = active_count / 3.0
        is_auth = self.stage == self.STATE_5_ACCESS_GRANTED
        spotlight_idx: Optional[int] = None
        spotlight_prog: Optional[float] = None

        if self.stage in (self.STATE_1_NORMAL, self.STATE_2_READY_TRACK):
            target_z = (
                self.settings.normal_zoom
                if self.stage == self.STATE_1_NORMAL
                else self.settings.ready_track_zoom
            )
            self.current_zoom += (target_z - self.current_zoom) * self.settings.zoom_smoothing
            if self.stage == self.STATE_2_READY_TRACK or self.settings.normal_auto_follow:
                self.cam_cx += (self.person_cx - self.cam_cx) * self.settings.track_pan_smoothing
                self.cam_cy += (self.person_cy - self.cam_cy) * self.settings.track_pan_smoothing
            else:
                self.cam_cx += (w / 2.0 - self.cam_cx) * 0.08
                self.cam_cy += (h / 2.0 - self.cam_cy) * 0.08
            if all_three:
                if self.settings.gimmick_mode == "3_VIP_SEQUENTIAL":
                    self.transition_to(self.STATE_3VIP_SPOT_1)
                else:
                    self.transition_to(self.STATE_3_HAND_SCAN)

        elif self.stage == self.STATE_3_HAND_SCAN:
            self.cam_cx += (gx - self.cam_cx) * 0.10
            self.cam_cy += (gy - self.cam_cy) * 0.10
            self.current_zoom += (gzoom - self.current_zoom) * self.settings.zoom_smoothing
            stage_progress = min(1.0, elapsed / self.settings.hand_scan_seconds)
            stage_label = f"TRINITY 3-VIP BIOMETRIC FUSION ({int(stage_progress * 100)}%)"
            if elapsed >= self.settings.hand_scan_seconds:
                for s in self.vip_slots:
                    s.verified = True
                self.transition_to(self.STATE_5_ACCESS_GRANTED)

        elif self.stage in (self.STATE_3VIP_SPOT_1, self.STATE_3VIP_SPOT_2, self.STATE_3VIP_SPOT_3):
            idx = (
                0
                if self.stage == self.STATE_3VIP_SPOT_1
                else (1 if self.stage == self.STATE_3VIP_SPOT_2 else 2)
            )
            spotlight_idx = idx
            tslot = self.vip_slots[idx]
            self.cam_cx += (tslot.cx - self.cam_cx) * 0.11
            self.cam_cy += (tslot.cy - self.cam_cy) * 0.11
            self.current_zoom += (self.settings.palm_scan_zoom - self.current_zoom) * self.settings.zoom_smoothing
            each_dur = max(1.5, self.settings.hand_scan_seconds * 0.75)
            spotlight_prog = min(1.0, elapsed / each_dur)
            stage_progress = (idx + spotlight_prog) / 3.0
            stage_label = f"VERIFYING {vip3_mod.CONFIG.vip_titles[idx]} ({int(spotlight_prog * 100)}%)"
            if elapsed >= each_dur:
                tslot.verified = True
                if idx == 0:
                    self.transition_to(self.STATE_3VIP_SPOT_2)
                elif idx == 1:
                    self.transition_to(self.STATE_3VIP_SPOT_3)
                else:
                    self.transition_to(self.STATE_3VIP_FINALE)

        elif self.stage == self.STATE_3VIP_FINALE:
            self.cam_cx += (gx - self.cam_cx) * 0.10
            self.cam_cy += (gy - self.cam_cy) * 0.10
            self.current_zoom += (gzoom - self.current_zoom) * self.settings.zoom_smoothing
            stage_progress = min(1.0, elapsed / 2.2)
            stage_label = f"SYNCHRONIZING 3/3 VIP BIOMETRIC KEYS ({int(stage_progress * 100)}%)"
            if elapsed >= 2.2:
                self.transition_to(self.STATE_5_ACCESS_GRANTED)

        elif self.stage == self.STATE_5_ACCESS_GRANTED:
            self.cam_cx += (gx - self.cam_cx) * 0.10
            self.cam_cy += (gy - self.cam_cy) * 0.10
            self.current_zoom += (gzoom - self.current_zoom) * self.settings.zoom_smoothing
            stage_progress = 1.0
            stage_label = "3/3 VIP BIOMETRIC PROTOCOL AUTHORIZED // ACCESS GRANTED!!"
            if not self.obs_triggered and elapsed >= self.settings.access_granted_hold_seconds:
                self.obs_triggered = True
                self.obs.switch_to_gimmick_scene()

        display_frame, crop_rect = vip3_mod.apply_digital_zoom(
            frame, self.cam_cx, self.cam_cy, self.current_zoom
        )
        overlay = display_frame.copy()

        if face_landmarks_list:
            z_faces = [
                [vip3_mod.raw_to_zoomed_pt(lm.x * w, lm.y * h, crop_rect, w, h) for lm in flm]
                for flm in face_landmarks_list
            ]
            vip3_mod.draw_subtle_face_brackets(overlay, z_faces, is_auth)

        slot_pts = [
            vip3_mod.raw_to_zoomed_pt(s.cx, s.cy, crop_rect, w, h) for s in self.vip_slots
        ]
        active_indices = [
            i for i, s in enumerate(self.vip_slots) if active_flags[i] or s.verified or is_auth
        ]
        if len(active_indices) >= 2:
            bcol = vip3_mod.EMERALD_GREEN if is_auth else (255, 240, 0)
            for ia in range(len(active_indices)):
                for ib in range(ia + 1, len(active_indices)):
                    vip3_mod.draw_energy_beam(
                        overlay,
                        slot_pts[active_indices[ia]],
                        slot_pts[active_indices[ib]],
                        bcol,
                        now,
                        stage_progress,
                    )

        if self.stage in (self.STATE_3_HAND_SCAN, self.STATE_3VIP_FINALE, self.STATE_5_ACCESS_GRANTED):
            tcx = sum(p[0] for p in slot_pts) // 3
            tcy = sum(p[1] for p in slot_pts) // 3
            for p in slot_pts:
                vip3_mod.draw_energy_beam(
                    overlay,
                    p,
                    (tcx, tcy),
                    vip3_mod.EMERALD_GREEN if is_auth else (0, 210, 255),
                    now,
                    stage_progress,
                )
            vip3_mod.draw_central_trinity_reactor(overlay, (tcx, tcy), stage_progress, now, is_auth)

        for i, slot in enumerate(self.vip_slots):
            z_hand = (
                [vip3_mod.raw_to_zoomed_pt(lm.x * w, lm.y * h, crop_rect, w, h) for lm in slot.raw_landmarks]
                if slot.raw_landmarks is not None
                else None
            )
            sp = spotlight_prog if spotlight_idx == i else None
            vip3_mod.draw_vip_palm_node(
                overlay,
                slot,
                slot_pts[i],
                int(slot.radius * self.current_zoom),
                z_hand,
                now,
                active_flags[i] or slot.verified,
                is_auth,
                spotlight_progress=sp,
            )

        vip3_mod.draw_3vip_header_and_footer(
            overlay, vip3_mod.CONFIG, self.vip_slots, now, stage_label, stage_progress, is_auth
        )
        cv2.addWeighted(overlay, 0.86, display_frame, 0.14, 0, display_frame)
        return display_frame

    # ==========================================================================
    # TKINTER GUI REFRESH LOOP
    # ==========================================================================
    def _update_gui_preview_loop(self) -> None:
        if not self.running:
            return

        # Update top badges
        stage_color = "#00ff88" if self.stage == self.STATE_5_ACCESS_GRANTED else "#00f3ff"
        self.lbl_stage_badge.configure(text=f"STAGE: {self.stage}", text_color=stage_color)
        source_desc = (
            f"RTSP ({self.settings.rtsp_transport}) [{self.settings.frame_width}x{self.settings.frame_height}]"
            if self.settings.video_source_type == "RTSP"
            else f"Camera: #{self.settings.camera_index} ({self.settings.frame_width}x{self.settings.frame_height})"
        )
        self.lbl_telemetry.configure(
            text=f"Zoom: {self.current_zoom:.2f}x  |  FPS: {self.fps:.1f}  |  {source_desc}"
        )
        if self.obs.connected:
            self.lbl_obs_badge.configure(
                text=f"OBS: CONNECTED -> {self.settings.obs_target_scene}", text_color="#00ff88"
            )
        else:
            self.lbl_obs_badge.configure(text="OBS: OFFLINE / SIM MODE", text_color="#ffb800")

        if hasattr(self, "lbl_live_direction"):
            match_txt = (
                f" | MATCH: {int(self.speaker_engine.last_matched_score * 100)}%"
                if self.settings.speaker_tracking_mode == "PHOTO_MATCH"
                and self.speaker_engine.has_reference()
                else ""
            )
            self.lbl_live_direction.configure(
                text=f"{self.speaker_engine.direction_status} | FACES: {self._detected_face_count}{match_txt}"
            )

        # Update Live Video Frame inside GUI
        if self._latest_gui_pil is not None:
            lw = max(320, self.video_label.winfo_width() - 8)
            lh = max(180, self.video_label.winfo_height() - 8)
            # Keep 16:9 aspect ratio inside label
            target_w = lw
            target_h = int(lw * 9 / 16)
            if target_h > lh:
                target_h = lh
                target_w = int(lh * 16 / 9)

            ctk_img = ctk.CTkImage(
                light_image=self._latest_gui_pil,
                dark_image=self._latest_gui_pil,
                size=(max(160, target_w), max(90, target_h)),
            )
            self.video_label.configure(image=ctk_img, text="")
            self.video_label._image_ref = ctk_img

        self.after(33, self._update_gui_preview_loop)

    def _on_close(self) -> None:
        self.running = False
        self._save_all_settings()
        self.stream_server.stop()
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
        try:
            self.destroy()
        except Exception:
            pass
        os._exit(0)


if __name__ == "__main__":
    cleanup_previous_instances()
    app = InaugurationControlGUI()
    app.mainloop()
