"""
Generator for 2nd Transparent OBS Stinger Video (Scene 2 Countdown -> Scene 3 Actual Video)
===========================================================================================
Output: c:/xampp/htdocs/cam/obs_stinger_scene3.webm
- Resolution       : 1920x1080 (Full HD, 60 FPS, VP9 + Alpha Channel)
- Visual Theme     : 4-Way Cyber-Gold & Cyan Hyper-Vault Iris + Supernova Launch Core
- Opaque Window    : 650 ms to 1250 ms (works cleanly with 700ms - 1000ms Transition Point)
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
OUTPUT_WEBM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "obs_stinger_scene3.webm")


def ease_out_quart(x: float) -> float:
    return 1.0 - pow(1.0 - max(0.0, min(1.0, x)), 4)


def ease_in_quart(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * x * x


def render_scene3_stinger_frame(frame_idx: int) -> np.ndarray:
    t = frame_idx / FPS
    img = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)

    # 0.00s -> 0.62s : 4-way vault shutters slam shut
    # 0.62s -> 1.25s : 100% opaque lock (covers 700ms - 1000ms transition points)
    # 1.25s -> 2.15s : Vault shutters retract outward with golden supernova shockwave
    if t < 0.62:
        close_prog = ease_out_quart(t / 0.62)
    elif t <= 1.25:
        close_prog = 1.0
    else:
        close_prog = 1.0 - ease_in_quart((t - 1.25) / (DURATION_SEC - 1.25))

    close_prog = max(0.0, min(1.0, close_prog))
    cx, cy = WIDTH // 2, HEIGHT // 2

    if close_prog > 0.005:
        # 4-Way Diagonal Vault Doors + Top/Bottom Interlocking Gates
        shift_x = int((cx + 160) * (1.0 - close_prog))
        shift_y = int((cy + 140) * (1.0 - close_prog))

        # Left & Right diagonal wedge doors
        left_door = np.array([
            [0, 0],
            [cx + 120 - shift_x, 0],
            [cx - 120 - shift_x, HEIGHT],
            [0, HEIGHT],
        ], dtype=np.int32)

        right_door = np.array([
            [WIDTH, 0],
            [cx + 120 + shift_x, 0],
            [cx - 120 + shift_x, HEIGHT],
            [WIDTH, HEIGHT],
        ], dtype=np.int32)

        # Top & Bottom V-chevron blast gates
        top_gate = np.array([
            [0, 0],
            [WIDTH, 0],
            [WIDTH, cy - 80 - shift_y],
            [cx, cy + 90 - shift_y],
            [0, cy - 80 - shift_y],
        ], dtype=np.int32)

        bot_gate = np.array([
            [0, HEIGHT],
            [WIDTH, HEIGHT],
            [WIDTH, cy + 80 + shift_y],
            [cx, cy - 90 + shift_y],
            [0, cy + 80 + shift_y],
        ], dtype=np.int32)

        # Fill metallic dark obsidian-gold panels (BGRA)
        cv2.fillPoly(img, [left_door], (26, 20, 12, 255))
        cv2.fillPoly(img, [right_door], (26, 20, 12, 255))
        cv2.fillPoly(img, [top_gate], (18, 14, 10, 255))
        cv2.fillPoly(img, [bot_gate], (18, 14, 10, 255))

        if close_prog >= 0.995:
            img[:, :] = (20, 16, 10, 255)

        # Cyber-Gold & Cyan Glowing Seam Lines
        gold = (0, 195, 255, 255)
        cyan = (255, 240, 0, 255)
        white = (255, 255, 255, 255)

        # Diagonal & V-chevron glowing borders
        top_seam = np.array([
            [0, cy - 80 - shift_y],
            [cx, cy + 90 - shift_y],
            [WIDTH, cy - 80 - shift_y],
        ], dtype=np.int32)
        bot_seam = np.array([
            [0, cy + 80 + shift_y],
            [cx, cy - 90 + shift_y],
            [WIDTH, cy + 80 + shift_y],
        ], dtype=np.int32)

        cv2.polylines(img, [top_seam], False, gold, 9, cv2.LINE_AA)
        cv2.polylines(img, [top_seam], False, white, 3, cv2.LINE_AA)
        cv2.polylines(img, [bot_seam], False, cyan, 9, cv2.LINE_AA)
        cv2.polylines(img, [bot_seam], False, white, 3, cv2.LINE_AA)

        # Radial tech rays on the closed vault
        for angle_deg in range(0, 360, 30):
            rad = math.radians(angle_deg)
            r_start = int(280 + shift_x * 0.6)
            r_end = int(980 + shift_x * 0.6)
            p1 = (int(cx + math.cos(rad) * r_start), int(cy + math.sin(rad) * r_start))
            p2 = (int(cx + math.cos(rad) * r_end), int(cy + math.sin(rad) * r_end))
            cv2.line(img, p1, p2, (55, 45, 20, 255), 2, cv2.LINE_AA)

    # --------------------------------------------------------------------------
    # CENTRAL GOLDEN SUPERNOVA REACTOR & "LAUNCH" EMBLEM
    # --------------------------------------------------------------------------
    if 0.25 <= t <= 1.85:
        if t < 0.62:
            scale = ease_out_quart((t - 0.25) / 0.37)
        elif t <= 1.28:
            scale = 1.0
        else:
            scale = max(0.0, 1.0 - ease_in_quart((t - 1.28) / 0.57))

        if scale > 0.05:
            gold = (0, 205, 255, 255)
            cyan = (255, 245, 0, 255)
            emerald = (110, 255, 80, 255)
            white = (255, 255, 255, 255)

            r1 = int(190 * scale)
            r2 = int(245 * scale)
            r3 = int(295 * scale)

            cv2.circle(img, (cx, cy), r2, (16, 18, 26, 252), -1, cv2.LINE_AA)
            cv2.circle(img, (cx, cy), r1, gold, 4, cv2.LINE_AA)

            rot1 = (t * 260.0) % 360.0
            rot2 = (-t * 190.0) % 360.0

            for a in range(0, 360, 60):
                cv2.ellipse(img, (cx, cy), (r2, r2), rot1, a, a + 42, gold, 7, cv2.LINE_AA)
            for a in range(0, 360, 90):
                cv2.ellipse(img, (cx, cy), (r3, r3), rot2, a, a + 62, cyan, 5, cv2.LINE_AA)

            # Center Launch Plaque
            pw = int(840 * scale)
            ph = int(142 * scale)
            cv2.rectangle(
                img, (cx - pw // 2, cy - ph // 2), (cx + pw // 2, cy + ph // 2), (12, 24, 38, 255), -1
            )
            cv2.rectangle(
                img, (cx - pw // 2, cy - ph // 2), (cx + pw // 2, cy + ph // 2), gold, 4
            )

            if scale > 0.65:
                m1 = "INAUGURATION LAUNCHED"
                m2 = "Countdown Complete // Playing Official Video"
                s1, _ = cv2.getTextSize(m1, cv2.FONT_HERSHEY_SIMPLEX, 1.65 * scale, 4)
                s2, _ = cv2.getTextSize(m2, cv2.FONT_HERSHEY_SIMPLEX, 0.72 * scale, 2)
                cv2.putText(
                    img,
                    m1,
                    (cx - s1[0] // 2, cy + int(6 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.65 * scale,
                    gold,
                    4,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    img,
                    m2,
                    (cx - s2[0] // 2, cy + int(50 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.72 * scale,
                    emerald,
                    2,
                    cv2.LINE_AA,
                )

    # --------------------------------------------------------------------------
    # DUAL SUPERNOVA SHOCKWAVE RINGS ON REVEAL (t = 0.90s -> 1.75s)
    # --------------------------------------------------------------------------
    for offset, col in [(0.88, (0, 215, 255)), (1.02, (255, 245, 0))]:
        if offset <= t <= offset + 0.72:
            sw_p = (t - offset) / 0.72
            sw_r = int(150 + sw_p * 1020)
            sw_a = int(255 * (1.0 - sw_p))
            thick = max(2, int(16 * (1.0 - sw_p)))
            cv2.circle(img, (cx, cy), sw_r, (col[0], col[1], col[2], sw_a), thick, cv2.LINE_AA)

    return img


def build_scene3_stinger() -> None:
    print(f"[STINGER-3] Rendering {TOTAL_FRAMES} frames at {WIDTH}x{HEIGHT} (60fps, BGRA)...")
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
        frame = render_scene3_stinger_frame(idx)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg failed with code {ret}:\n{stderr_out}")
    size_kb = os.path.getsize(OUTPUT_WEBM) / 1024.0
    print(f"[STINGER-3] Created Scene 3 transparent OBS Stinger: {OUTPUT_WEBM} ({size_kb:.1f} KB)")
    print("[STINGER-3] Compatible with OBS Transition Point: 700 ms - 1000 ms")


if __name__ == "__main__":
    build_scene3_stinger()
