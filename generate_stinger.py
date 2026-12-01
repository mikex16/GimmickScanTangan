"""
Generator for Transparent OBS Stinger Transition Video (VP9 WebM with Alpha Channel)
====================================================================================
Output: c:/xampp/htdocs/cam/obs_stinger_transition.webm
- Resolution       : 1920x1080 (Full HD)
- Frame Rate       : 60 FPS
- Duration         : 2.2 seconds (132 frames)
- Transition Point : 1000 ms (Frame 60 - screen is 100% opaque while blast doors lock)
"""

import math
import os
import subprocess
import cv2
import numpy as np

WIDTH = 1920
HEIGHT = 1080
FPS = 60
DURATION_SEC = 2.2
TOTAL_FRAMES = int(FPS * DURATION_SEC)
OUTPUT_WEBM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "obs_stinger_transition.webm")


def ease_out_cubic(x: float) -> float:
    return 1.0 - pow(1.0 - max(0.0, min(1.0, x)), 3)


def ease_in_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * x


def render_stinger_frame(frame_idx: int) -> np.ndarray:
    """
    Renders a single BGRA (4-channel with alpha) frame at 1920x1080.
    """
    t = frame_idx / FPS
    img = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)

    # Calculate door closure progress (0.0 = fully open/transparent, 1.0 = fully closed/opaque)
    # 0.00s -> 0.78s : Doors slam shut
    # 0.78s -> 1.25s : Doors locked 100% closed (Transition point at 1.00s / 1000ms)
    # 1.25s -> 2.15s : Doors unlock and slide open
    if t < 0.78:
        close_prog = ease_out_cubic(t / 0.78)
    elif t <= 1.25:
        close_prog = 1.0
    else:
        close_prog = 1.0 - ease_in_cubic((t - 1.25) / (DURATION_SEC - 1.25))

    close_prog = max(0.0, min(1.0, close_prog))

    cx, cy = WIDTH // 2, HEIGHT // 2
    chevron_offset = 110  # Angled sci-fi interlocking seam in the center

    # Distance doors have traveled from left/right edges toward the center
    max_travel = cx + chevron_offset + 40
    travel = int(max_travel * close_prog)
    shift = max_travel - travel

    if close_prog > 0.005:
        # ----------------------------------------------------------------------
        # 1. LEFT SCI-FI BLAST DOOR
        # ----------------------------------------------------------------------
        left_poly = np.array([
            [0, 0],
            [cx - chevron_offset - shift, 0],
            [cx + chevron_offset - shift, cy],
            [cx - chevron_offset - shift, HEIGHT],
            [0, HEIGHT],
        ], dtype=np.int32)

        # ----------------------------------------------------------------------
        # 2. RIGHT SCI-FI BLAST DOOR
        # ----------------------------------------------------------------------
        right_poly = np.array([
            [WIDTH, 0],
            [cx - chevron_offset + shift, 0],
            [cx + chevron_offset + shift, cy],
            [cx - chevron_offset + shift, HEIGHT],
            [WIDTH, HEIGHT],
        ], dtype=np.int32)

        # Fill dark cyber-navy metallic panels (BGRA)
        cv2.fillPoly(img, [left_poly], (24, 16, 8, 255))
        cv2.fillPoly(img, [right_poly], (28, 18, 10, 255))

        # guarantee 100% opacity across full frame during lock window (0.78s - 1.25s)
        if close_prog >= 0.995:
            img[:, :] = (24, 16, 8, 255)

        # Draw futuristic tech grid lines on doors
        grid_col = (75, 55, 15, 255)
        for gx in range(120, cx, 140):
            lx = gx - shift
            rx = WIDTH - gx + shift
            if 0 < lx < WIDTH:
                cv2.line(img, (lx, 0), (lx, HEIGHT), grid_col, 1, cv2.LINE_AA)
            if 0 < rx < WIDTH:
                cv2.line(img, (rx, 0), (rx, HEIGHT), grid_col, 1, cv2.LINE_AA)

        for gy in range(90, HEIGHT, 120):
            if cx - shift > 0:
                cv2.line(img, (0, gy), (max(0, cx - chevron_offset - shift), gy), grid_col, 1, cv2.LINE_AA)
            if cx + shift < WIDTH:
                cv2.line(img, (min(WIDTH, cx + chevron_offset + shift), gy), (WIDTH, gy), grid_col, 1, cv2.LINE_AA)

        # Glowing Neon Cyan & Emerald Seam Edges along the interlocking chevron
        cyan = (255, 243, 0, 255)
        emerald = (120, 255, 60, 255)
        edge_col = emerald if 0.82 <= t <= 1.45 else cyan

        left_seam = np.array([
            [cx - chevron_offset - shift, 0],
            [cx + chevron_offset - shift, cy],
            [cx - chevron_offset - shift, HEIGHT],
        ], dtype=np.int32)
        right_seam = np.array([
            [cx - chevron_offset + shift, 0],
            [cx + chevron_offset + shift, cy],
            [cx - chevron_offset + shift, HEIGHT],
        ], dtype=np.int32)

        cv2.polylines(img, [left_seam], False, edge_col, 8, cv2.LINE_AA)
        cv2.polylines(img, [left_seam], False, (255, 255, 255, 255), 3, cv2.LINE_AA)
        cv2.polylines(img, [right_seam], False, edge_col, 8, cv2.LINE_AA)
        cv2.polylines(img, [right_seam], False, (255, 255, 255, 255), 3, cv2.LINE_AA)

        # Top & Bottom Cyber Framing Bars on the doors
        bar_h = 56
        cv2.rectangle(img, (0, 0), (max(0, cx - shift), bar_h), (45, 32, 12, 255), -1)
        cv2.rectangle(img, (min(WIDTH, cx + shift), 0), (WIDTH, bar_h), (45, 32, 12, 255), -1)
        cv2.rectangle(img, (0, HEIGHT - bar_h), (max(0, cx - shift), HEIGHT), (45, 32, 12, 255), -1)
        cv2.rectangle(img, (min(WIDTH, cx + shift), HEIGHT - bar_h), (WIDTH, HEIGHT), (45, 32, 12, 255), -1)

    # --------------------------------------------------------------------------
    # 3. CENTRAL HOLOGRAPHIC BIOMETRIC REACTOR & "ACCESS GRANTED" EMBLEM
    # --------------------------------------------------------------------------
    if 0.35 <= t <= 1.85:
        if t < 0.78:
            core_scale = ease_out_cubic((t - 0.35) / 0.43)
        elif t <= 1.28:
            core_scale = 1.0
        else:
            core_scale = max(0.0, 1.0 - ease_in_cubic((t - 1.28) / 0.57))

        if core_scale > 0.05:
            is_locked = 0.80 <= t <= 1.38
            primary = (110, 255, 80, 255) if is_locked else (255, 240, 0, 255)
            gold = (0, 200, 255, 255)
            white = (255, 255, 255, 255)

            r_inner = int(175 * core_scale)
            r_mid = int(225 * core_scale)
            r_outer = int(265 * core_scale)

            # Dark backing disc inside core
            cv2.circle(img, (cx, cy), r_mid, (18, 22, 12, 250), -1, cv2.LINE_AA)
            cv2.circle(img, (cx, cy), r_inner, primary, 3, cv2.LINE_AA)

            rot1 = (t * 220.0) % 360.0
            rot2 = (-t * 160.0) % 360.0

            for a in range(0, 360, 90):
                cv2.ellipse(img, (cx, cy), (r_mid, r_mid), rot1, a, a + 64, primary, 6, cv2.LINE_AA)
            for a in range(0, 360, 120):
                cv2.ellipse(img, (cx, cy), (r_outer, r_outer), rot2, a, a + 78, gold, 4, cv2.LINE_AA)

            # Center Banner Plaque
            pw = int(760 * core_scale)
            ph = int(130 * core_scale)
            cv2.rectangle(img, (cx - pw // 2, cy - ph // 2), (cx + pw // 2, cy + ph // 2), (14, 38, 16, 255), -1)
            cv2.rectangle(img, (cx - pw // 2, cy - ph // 2), (cx + pw // 2, cy + ph // 2), primary, 4)

            if core_scale > 0.65:
                msg1 = "ACCESS GRANTED"
                msg2 = "INAUGURATION SYSTEM LAUNCHED"
                s1, _ = cv2.getTextSize(msg1, cv2.FONT_HERSHEY_SIMPLEX, 1.8 * core_scale, 4)
                s2, _ = cv2.getTextSize(msg2, cv2.FONT_HERSHEY_SIMPLEX, 0.72 * core_scale, 2)
                cv2.putText(
                    img,
                    msg1,
                    (cx - s1[0] // 2, cy + int(8 * core_scale)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.8 * core_scale,
                    primary,
                    4,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    img,
                    msg2,
                    (cx - s2[0] // 2, cy + int(48 * core_scale)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.72 * core_scale,
                    white,
                    2,
                    cv2.LINE_AA,
                )

    # --------------------------------------------------------------------------
    # 4. EXPANDING SHOCKWAVE RING ON UNLOCK (t = 1.00s -> 1.65s)
    # --------------------------------------------------------------------------
    if 0.98 <= t <= 1.65:
        sw_prog = (t - 0.98) / 0.67
        sw_radius = int(160 + sw_prog * 980)
        sw_alpha = int(255 * (1.0 - sw_prog))
        thickness = max(2, int(14 * (1.0 - sw_prog)))
        cv2.circle(img, (cx, cy), sw_radius, (140, 255, 100, sw_alpha), thickness, cv2.LINE_AA)

    return img


def build_stinger_webm() -> None:
    print(f"[STINGER] Rendering {TOTAL_FRAMES} frames at {WIDTH}x{HEIGHT} (60fps, BGRA)...")
    cmd = [
        "ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{WIDTH}x{HEIGHT}",
        "-pix_fmt", "bgra",
        "-r", str(FPS),
        "-i", "-",
        "-c:v", "libvpx-vp9",
        "-pix_fmt", "yuva420p",
        "-b:v", "6M",
        "-crf", "18",
        "-row-mt", "1",
        "-speed", "2",
        "-auto-alt-ref", "0",
        OUTPUT_WEBM,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for idx in range(TOTAL_FRAMES):
        frame = render_stinger_frame(idx)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg failed with code {ret}:\n{stderr_out}")
    size_kb = os.path.getsize(OUTPUT_WEBM) / 1024.0
    print(f"[STINGER] Created transparent OBS Stinger: {OUTPUT_WEBM} ({size_kb:.1f} KB)")
    print("[STINGER] Recommended OBS Transition Point: 1000 ms")


if __name__ == "__main__":
    build_stinger_webm()
