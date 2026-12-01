"""
AI Speaker Tracker Engine for Stage 1 (Normal Video)
====================================================
Capabilities:
1. Dual Face-Tracking Modes:
   - "STANDARD"    : Tracks the primary/largest speaker face smoothly.
   - "PHOTO_MATCH" : Uses OpenCV SFace 128-D Deep Neural Network face embeddings
                     (face_recognition_sface.onnx) to identify and follow ONLY the
                     target speaker matching a reference photo (ignoring other people on stage).
2. Head-Pose & Face Movement Direction Analysis (Predictive Camera Lead):
   - Analyzes 3D Head Yaw (Left/Right face turn angle), Pitch (Up/Down), and
     horizontal/vertical face velocity (vx, vy) to anticipate where the speaker
     is about to walk before they leave the center of the frame.
3. Optional Debug HUD Overlay:
   - Visualizes all detected faces (Green = Target Speaker with match %, Gray = Ignored people),
     3D gaze/head-turn direction vector arrow, movement velocity vector, deadzone circle,
     and predictive camera target crosshair.
   - Can be displayed on the GUI Operator Preview ONLY (keeping OBS broadcast 100% clean)
     or on both GUI + OBS.
"""

import math
import os
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SFACE_MODEL_PATH = os.path.join(BASE_DIR, "face_recognition_sface.onnx")
FACE_TASK_PATH = os.path.join(BASE_DIR, "face_landmarker.task")
REF_IMG_PATH = os.path.join(BASE_DIR, "speaker_reference.jpg")
REF_FEAT_PATH = os.path.join(BASE_DIR, "speaker_reference.npy")

FACE_OVAL_INDICES = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10
]


@dataclass
class AnalyzedFace:
    index: int
    cx: float
    cy: float
    radius: float
    bbox: Tuple[int, int, int, int]     # (x1, y1, x2, y2)
    yaw_deg: float                      # Negative = looking left, Positive = looking right
    pitch_deg: float                    # Negative = looking up, Positive = looking down
    nose_pt: Tuple[int, int]
    gaze_end_pt: Tuple[int, int]        # 3D head direction arrow endpoint
    match_score: float                  # Cosine similarity [0..1] against reference photo
    is_target: bool = False
    landmarks: Optional[list] = None


class SpeakerTrackerEngine:
    def __init__(self):
        self.sface = None
        if os.path.exists(SFACE_MODEL_PATH):
            try:
                self.sface = cv2.FaceRecognizerSF.create(SFACE_MODEL_PATH, "")
                print("[SPEAKER-TRACKER] Loaded SFace 128-D DNN Face Recognizer.")
            except Exception as exc:
                print(f"[SPEAKER-TRACKER] Could not load SFace model: {exc}")

        self.ref_feature: Optional[np.ndarray] = None
        self.ref_thumbnail_bgr: Optional[np.ndarray] = None
        self._load_saved_reference()

        # Motion & direction tracking state
        self.last_target_cx: Optional[float] = None
        self.last_target_cy: Optional[float] = None
        self.last_target_time: float = 0.0
        self.vx: float = 0.0                # Smoothed horizontal velocity (px/sec)
        self.vy: float = 0.0                # Smoothed vertical velocity (px/sec)
        self.smoothed_yaw: float = 0.0      # Smoothed head turn angle (degrees)
        self.smoothed_pitch: float = 0.0
        self.predicted_cx: float = 640.0
        self.predicted_cy: float = 360.0
        self.steady_anchor_cx: float = 640.0
        self.steady_anchor_cy: float = 360.0
        self.direction_status: str = "CENTER / STEADY"
        self.last_matched_score: float = 0.0
        self._frame_count: int = 0
        self._cached_scores: dict = {}

    # --------------------------------------------------------------------------
    # REFERENCE PHOTO ENROLLMENT & PERSISTENCE
    # --------------------------------------------------------------------------
    def _load_saved_reference(self) -> None:
        if os.path.exists(REF_FEAT_PATH) and os.path.exists(REF_IMG_PATH):
            try:
                self.ref_feature = np.load(REF_FEAT_PATH)
                self.ref_thumbnail_bgr = cv2.imread(REF_IMG_PATH)
                print("[SPEAKER-TRACKER] Restored saved reference speaker photo & embedding.")
            except Exception:
                self.ref_feature = None
                self.ref_thumbnail_bgr = None

    def has_reference(self) -> bool:
        return self.ref_feature is not None and self.ref_thumbnail_bgr is not None

    def clear_reference(self) -> None:
        self.ref_feature = None
        self.ref_thumbnail_bgr = None
        self._cached_scores.clear()
        for p in (REF_FEAT_PATH, REF_IMG_PATH):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass
        print("[SPEAKER-TRACKER] Cleared reference speaker photo.")

    def _extract_aligned_112(
        self, bgr_frame: np.ndarray, landmarks=None, bbox: Optional[Tuple[int, int, int, int]] = None
    ) -> Optional[np.ndarray]:
        """
        Extracts and eye-aligns a 112x112 BGR face crop suitable for SFace 128-D feature extraction.
        """
        h, w = bgr_frame.shape[:2]
        if landmarks is not None and len(landmarks) >= 468:
            xs = [landmarks[i].x * w for i in FACE_OVAL_INDICES]
            ys = [landmarks[i].y * h for i in FACE_OVAL_INDICES]
            cx = (min(xs) + max(xs)) / 2.0
            cy = (min(ys) + max(ys)) / 2.0
            size = max(max(xs) - min(xs), max(ys) - min(ys)) * 1.25

            # Eye centers for rotation alignment
            lx = (landmarks[33].x + landmarks[133].x) * 0.5 * w
            ly = (landmarks[33].y + landmarks[133].y) * 0.5 * h
            rx = (landmarks[362].x + landmarks[263].x) * 0.5 * w
            ry = (landmarks[362].y + landmarks[263].y) * 0.5 * h
            angle = math.degrees(math.atan2(ry - ly, rx - lx))

            M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
            rotated = cv2.warpAffine(bgr_frame, M, (w, h), flags=cv2.INTER_LINEAR)

            half = int(max(24, size * 0.5))
            x1 = max(0, int(cx - half))
            y1 = max(0, int(cy - half))
            x2 = min(w, int(cx + half))
            y2 = min(h, int(cy + half))
            crop = rotated[y1:y2, x1:x2]
            if crop.size > 0:
                return cv2.resize(crop, (112, 112), interpolation=cv2.INTER_LINEAR)

        if bbox is not None:
            x1, y1, x2, y2 = bbox
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            crop = bgr_frame[y1:y2, x1:x2]
            if crop.size > 0:
                return cv2.resize(crop, (112, 112), interpolation=cv2.INTER_LINEAR)

        return None

    def _compute_embedding(self, crop_112: np.ndarray) -> Optional[np.ndarray]:
        if self.sface is not None:
            try:
                feat = self.sface.feature(crop_112)
                return feat.copy()
            except Exception:
                pass
        # Fallback normalized color+gradient descriptor if SFace unavailable
        hsv = cv2.cvtColor(crop_112, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256]).flatten()
        norm = np.linalg.norm(hist) + 1e-6
        return (hist / norm).reshape(1, -1).astype(np.float32)

    def _compare_embeddings(self, feat1: np.ndarray, feat2: np.ndarray) -> float:
        if self.sface is not None and feat1.shape == (1, 128) and feat2.shape == (1, 128):
            try:
                score = float(self.sface.match(feat1, feat2, cv2.FaceRecognizerSF_FR_COSINE))
                return max(0.0, min(1.0, score))
            except Exception:
                pass
        v1 = feat1.flatten()
        v2 = feat2.flatten()
        if len(v1) != len(v2):
            return 0.0
        denom = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
        return float(max(0.0, min(1.0, np.dot(v1, v2) / denom)))

    def enroll_from_live_frame(
        self, bgr_frame: np.ndarray, face_landmarks_list: Optional[list], face_index: int = 0
    ) -> Tuple[bool, str]:
        """Captures a reference face directly from the current live camera frame."""
        if not face_landmarks_list or len(face_landmarks_list) == 0:
            return False, "No face detected in current camera view."
        idx = min(face_index, len(face_landmarks_list) - 1)
        lms = face_landmarks_list[idx]
        crop_112 = self._extract_aligned_112(bgr_frame, landmarks=lms)
        if crop_112 is None:
            return False, "Could not crop face from camera frame."

        feat = self._compute_embedding(crop_112)
        if feat is None:
            return False, "Failed to compute facial embedding."

        self.ref_feature = feat
        self.ref_thumbnail_bgr = crop_112
        self._cached_scores.clear()
        try:
            cv2.imwrite(REF_IMG_PATH, crop_112)
            np.save(REF_FEAT_PATH, feat)
        except Exception:
            pass
        print("[SPEAKER-TRACKER] Enrolled target speaker from live camera!")
        return True, f"Enrolled Speaker (Face #{idx + 1}) from live camera."

    def enroll_from_image_file(self, image_path: str) -> Tuple[bool, str]:
        """Loads an external photo file (.jpg/.png), detects the face, and enrolls the speaker."""
        if not os.path.exists(image_path):
            return False, "File not found."
        bgr = cv2.imread(image_path)
        if bgr is None:
            return False, "Could not read image file."

        crop_112 = None
        # Try MediaPipe FaceLandmarker in IMAGE mode first for accurate alignment
        if os.path.exists(FACE_TASK_PATH):
            try:
                opts = mp_vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=FACE_TASK_PATH),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_faces=1,
                    min_face_detection_confidence=0.35,
                )
                with mp_vision.FaceLandmarker.create_from_options(opts) as flm:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    res = flm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                    if res.face_landmarks:
                        crop_112 = self._extract_aligned_112(bgr, landmarks=res.face_landmarks[0])
            except Exception as exc:
                print(f"[SPEAKER-TRACKER] Image landmarker note: {exc}")

        # Fallback to OpenCV Haar Cascade or center crop if portrait image
        if crop_112 is None:
            try:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
                cascade = cv2.CascadeClassifier(cascade_path)
                faces = cascade.detectMultiScale(gray, 1.1, 4)
                if len(faces) > 0:
                    x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                    crop_112 = self._extract_aligned_112(bgr, bbox=(x, y, x + fw, y + fh))
            except Exception:
                pass

        if crop_112 is None:
            # Use center square crop of the uploaded portrait
            h, w = bgr.shape[:2]
            s = min(w, h)
            x1 = (w - s) // 2
            y1 = (h - s) // 2
            crop_112 = cv2.resize(bgr[y1 : y1 + s, x1 : x1 + s], (112, 112))

        feat = self._compute_embedding(crop_112)
        if feat is None:
            return False, "Failed to extract face features from photo."

        self.ref_feature = feat
        self.ref_thumbnail_bgr = crop_112
        self._cached_scores.clear()
        try:
            cv2.imwrite(REF_IMG_PATH, crop_112)
            np.save(REF_FEAT_PATH, feat)
        except Exception:
            pass
        print(f"[SPEAKER-TRACKER] Enrolled target speaker from photo: {os.path.basename(image_path)}")
        return True, f"Loaded speaker photo: {os.path.basename(image_path)}"

    # --------------------------------------------------------------------------
    # HEAD-POSE, DIRECTION & MULTI-FACE ANALYSIS
    # --------------------------------------------------------------------------
    def _estimate_head_pose(
        self, lms, w: int, h: int
    ) -> Tuple[float, float, Tuple[int, int], Tuple[int, int]]:
        """
        Estimates 3D Head Yaw (Left/Right turn in degrees) and Pitch (Up/Down in degrees)
        from MediaPipe 3D Face Mesh landmarks, plus the 2D nose tip and direction vector endpoint.
        """
        nose = lms[1]
        left_cheek = lms[234]
        right_cheek = lms[454]
        forehead = lms[10]
        chin = lms[152]

        nx, ny = nose.x * w, nose.y * h
        lx = left_cheek.x * w
        rx = right_cheek.x * w
        fy = forehead.y * h
        cy = chin.y * h

        face_w = max(12.0, abs(rx - lx))
        face_h = max(12.0, abs(cy - fy))

        # Horizontal asymmetry ratio: 0.5 when looking straight ahead
        horiz_ratio = (nx - min(lx, rx)) / face_w
        yaw_deg = float(max(-55.0, min(55.0, (horiz_ratio - 0.50) * 145.0)))

        # Vertical ratio: ~0.54 when looking level
        vert_ratio = (ny - min(fy, cy)) / face_h
        pitch_deg = float(max(-45.0, min(45.0, (vert_ratio - 0.54) * 130.0)))

        # 2D projection of 3D head orientation arrow
        arrow_len = face_w * 0.75
        end_x = int(round(nx + math.sin(math.radians(yaw_deg)) * arrow_len))
        end_y = int(round(ny + math.sin(math.radians(pitch_deg)) * arrow_len * 0.7))
        return yaw_deg, pitch_deg, (int(round(nx)), int(round(ny))), (end_x, end_y)

    def analyze_faces_and_predict_target(
        self,
        bgr_frame: np.ndarray,
        face_landmarks_list: Optional[list],
        tracking_mode: str,
        similarity_threshold: float,
        predictive_lead_strength: float,
        enable_direction_anticipation: bool,
        deadzone_pct: float,
        headroom_offset_pct: float,
        now: float,
    ) -> Tuple[List[AnalyzedFace], Optional[AnalyzedFace], float, float]:
        """
        Analyzes all detected faces, identifies the target speaker, and computes
        the predictive camera target (pred_cx, pred_cy) taking into account:
        - Head yaw angle (which way the speaker is looking/turning)
        - Movement velocity vector (which way the speaker is walking)
        - Deadzone stabilization (no micro-jitter when standing at podium)
        - Broadcast headroom offset
        """
        h, w = bgr_frame.shape[:2]
        self._frame_count += 1
        analyzed: List[AnalyzedFace] = []

        if face_landmarks_list:
            # Sort left-to-right for consistent indexing
            sorted_lms = sorted(
                face_landmarks_list,
                key=lambda flm: sum(flm[i].x for i in FACE_OVAL_INDICES) / len(FACE_OVAL_INDICES),
            )
            for idx, lms in enumerate(sorted_lms):
                xs = [lms[i].x * w for i in FACE_OVAL_INDICES]
                ys = [lms[i].y * h for i in FACE_OVAL_INDICES]
                x1, x2 = int(min(xs)), int(max(xs))
                y1, y2 = int(min(ys)), int(max(ys))
                cx = (x1 + x2) * 0.5
                cy = (y1 + y2) * 0.5
                radius = max(40.0, max(x2 - x1, y2 - y1) * 0.55)

                yaw_deg, pitch_deg, nose_pt, gaze_end_pt = self._estimate_head_pose(lms, w, h)

                match_score = 0.0
                if self.ref_feature is not None:
                    # Compute SFace embedding every 2nd frame or when uncached for high FPS
                    cache_key = idx
                    if self._frame_count % 2 == 0 or cache_key not in self._cached_scores:
                        crop_112 = self._extract_aligned_112(bgr_frame, landmarks=lms)
                        if crop_112 is not None:
                            feat = self._compute_embedding(crop_112)
                            if feat is not None:
                                match_score = self._compare_embeddings(self.ref_feature, feat)
                                self._cached_scores[cache_key] = match_score
                    else:
                        match_score = self._cached_scores.get(cache_key, 0.0)

                analyzed.append(
                    AnalyzedFace(
                        index=idx,
                        cx=cx,
                        cy=cy,
                        radius=radius,
                        bbox=(x1, y1, x2, y2),
                        yaw_deg=yaw_deg,
                        pitch_deg=pitch_deg,
                        nose_pt=nose_pt,
                        gaze_end_pt=gaze_end_pt,
                        match_score=match_score,
                        is_target=False,
                        landmarks=lms,
                    )
                )

        # ----------------------------------------------------------------------
        # SELECT TARGET SPEAKER (STANDARD vs PHOTO_MATCH)
        # ----------------------------------------------------------------------
        target_face: Optional[AnalyzedFace] = None
        if analyzed:
            if tracking_mode == "PHOTO_MATCH" and self.ref_feature is not None:
                best = max(analyzed, key=lambda f: f.match_score)
                self.last_matched_score = best.match_score
                if best.match_score >= similarity_threshold:
                    target_face = best
            else:
                # STANDARD mode: prefer face closest to previous lock (or largest face)
                if self.last_target_cx is not None and self.last_target_cy is not None:
                    target_face = min(
                        analyzed,
                        key=lambda f: math.hypot(f.cx - self.last_target_cx, f.cy - self.last_target_cy)
                        - f.radius * 0.8,
                    )
                else:
                    target_face = max(analyzed, key=lambda f: f.radius)
                self.last_matched_score = target_face.match_score if target_face else 0.0

        if target_face is not None:
            target_face.is_target = True
            dt = max(0.016, min(0.5, now - self.last_target_time)) if self.last_target_time > 0 else 0.033
            if self.last_target_cx is not None and self.last_target_cy is not None:
                inst_vx = (target_face.cx - self.last_target_cx) / dt
                inst_vy = (target_face.cy - self.last_target_cy) / dt
                self.vx += (inst_vx - self.vx) * 0.25
                self.vy += (inst_vy - self.vy) * 0.25
            self.last_target_cx = target_face.cx
            self.last_target_cy = target_face.cy
            self.last_target_time = now

            self.smoothed_yaw += (target_face.yaw_deg - self.smoothed_yaw) * 0.28
            self.smoothed_pitch += (target_face.pitch_deg - self.smoothed_pitch) * 0.28

            # 1. Deadzone stabilization around steady anchor
            deadzone_px = w * (deadzone_pct / 100.0)
            dist_from_anchor = math.hypot(
                target_face.cx - self.steady_anchor_cx, target_face.cy - self.steady_anchor_cy
            )
            if dist_from_anchor > deadzone_px:
                # Move anchor smoothly toward face once outside deadzone
                excess = (dist_from_anchor - deadzone_px) / max(1.0, dist_from_anchor)
                self.steady_anchor_cx += (target_face.cx - self.steady_anchor_cx) * min(1.0, excess * 0.65)
                self.steady_anchor_cy += (target_face.cy - self.steady_anchor_cy) * min(1.0, excess * 0.65)

            base_x = self.steady_anchor_cx
            base_y = self.steady_anchor_cy + (h * (headroom_offset_pct / 100.0))

            # 2. Predictive Lead from Head Yaw Direction + Movement Velocity
            lead_x = 0.0
            lead_y = 0.0
            if enable_direction_anticipation and predictive_lead_strength > 0.01:
                # Head-turn anticipation: if speaker turns head > 8 deg left/right, lead ahead
                yaw_norm = 0.0
                if abs(self.smoothed_yaw) > 7.5:
                    yaw_norm = (self.smoothed_yaw / 40.0)
                yaw_lead_px = yaw_norm * (w * 0.11) * predictive_lead_strength

                # Velocity anticipation: lead ahead of walking direction
                vel_lead_px = max(-w * 0.14, min(w * 0.14, self.vx * 0.32 * predictive_lead_strength))
                vel_lead_py = max(-h * 0.08, min(h * 0.08, self.vy * 0.20 * predictive_lead_strength))

                lead_x = yaw_lead_px + vel_lead_px
                lead_y = vel_lead_py

            self.predicted_cx = max(w * 0.15, min(w * 0.85, base_x + lead_x))
            self.predicted_cy = max(h * 0.15, min(h * 0.85, base_y + lead_y))

            # Human-readable direction analysis status
            look_dir = (
                f"LOOKING RIGHT (+{int(self.smoothed_yaw)} deg)"
                if self.smoothed_yaw > 10
                else (
                    f"LOOKING LEFT ({int(self.smoothed_yaw)} deg)"
                    if self.smoothed_yaw < -10
                    else "FACING CENTER"
                )
            )
            move_dir = (
                "WALKING RIGHT ->"
                if self.vx > 45
                else ("<- WALKING LEFT" if self.vx < -45 else "STEADY")
            )
            self.direction_status = f"{look_dir}  |  {move_dir}"
        else:
            # Decay velocity smoothly if target face temporarily unseen
            self.vx *= 0.85
            self.vy *= 0.85
            if (now - self.last_target_time) > 1.5:
                self.direction_status = "SEARCHING FOR TARGET SPEAKER..."

        return analyzed, target_face, self.predicted_cx, self.predicted_cy


# ==============================================================================
# SPEAKER TRACKING DEBUG HUD RENDERER
# ==============================================================================
def draw_speaker_tracking_debug_hud(
    canvas: np.ndarray,
    engine: SpeakerTrackerEngine,
    analyzed_faces: List[AnalyzedFace],
    target_face: Optional[AnalyzedFace],
    crop_rect: Tuple[int, int, int, int],
    raw_w: int,
    raw_h: int,
    current_zoom: float,
    tracking_mode: str,
    similarity_threshold: float,
    deadzone_pct: float,
    enable_anticipation: bool,
) -> np.ndarray:
    """
    Renders the Speaker Tracking & Face Direction Analysis Debug HUD onto a copy of `canvas`.
    """
    out = canvas.copy()
    overlay = out.copy()
    h, w = out.shape[:2]
    x1_c, y1_c, cw, ch = crop_rect

    def to_z(rx: float, ry: float) -> Tuple[int, int]:
        return (
            int(round((rx - x1_c) * (w / cw))),
            int(round((ry - y1_c) * (h / ch))),
        )

    emerald = (100, 255, 80)
    cyan = (255, 240, 0)
    gold = (0, 200, 255)
    gray = (150, 150, 150)
    red_amber = (60, 140, 255)

    # 1. Draw Deadzone Safe-Circle around steady anchor
    anchor_pt = to_z(engine.steady_anchor_cx, engine.steady_anchor_cy)
    dz_radius = int(round((raw_w * (deadzone_pct / 100.0)) * (w / cw)))
    if dz_radius > 5:
        cv2.circle(overlay, anchor_pt, dz_radius, (180, 180, 80), 1, cv2.LINE_AA)

    # 2. Draw Predictive Target Crosshair (where camera is anticipating movement)
    pred_pt = to_z(engine.predicted_cx, engine.predicted_cy)
    if enable_anticipation:
        cv2.line(overlay, anchor_pt, pred_pt, gold, 2, cv2.LINE_AA)
    cv2.circle(overlay, pred_pt, 12, cyan, 1, cv2.LINE_AA)
    cv2.line(overlay, (pred_pt[0] - 18, pred_pt[1]), (pred_pt[0] + 18, pred_pt[1]), cyan, 1, cv2.LINE_AA)
    cv2.line(overlay, (pred_pt[0], pred_pt[1] - 18), (pred_pt[0], pred_pt[1] + 18), cyan, 1, cv2.LINE_AA)

    # 3. Draw Bounding Brackets, Match Score & 3D Head-Direction Arrow for every detected face
    for face in analyzed_faces:
        fx1, fy1 = to_z(face.bbox[0], face.bbox[1])
        fx2, fy2 = to_z(face.bbox[2], face.bbox[3])
        fcx, fcy = to_z(face.cx, face.cy)

        if face.is_target:
            col = emerald
            thick = 2
            if tracking_mode == "PHOTO_MATCH" and engine.has_reference():
                tag = f"TARGET SPEAKER [MATCH: {int(face.match_score * 100)}%]"
            else:
                tag = f"LOCKED SPEAKER #{face.index + 1}"
        else:
            col = gray
            thick = 1
            if tracking_mode == "PHOTO_MATCH" and engine.has_reference():
                tag = f"PERSON #{face.index + 1} [{int(face.match_score * 100)}%] - IGNORED"
            else:
                tag = f"PERSON #{face.index + 1} - STANDBY"

        # Corner brackets on face bbox
        bw = max(20, fx2 - fx1)
        ln = max(12, bw // 4)
        for bx, by, dx, dy in [(fx1, fy1, 1, 1), (fx2, fy1, -1, 1), (fx1, fy2, 1, -1), (fx2, fy2, -1, -1)]:
            cv2.line(overlay, (bx, by), (bx + dx * ln, by), col, thick + 1, cv2.LINE_AA)
            cv2.line(overlay, (bx, by), (bx, by + dy * ln), col, thick + 1, cv2.LINE_AA)

        # Label pill above face
        ts, _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1 if not face.is_target else 2)
        cv2.rectangle(overlay, (fx1, max(4, fy1 - 26)), (fx1 + ts[0] + 12, max(28, fy1 - 2)), (18, 16, 10), -1)
        cv2.rectangle(overlay, (fx1, max(4, fy1 - 26)), (fx1 + ts[0] + 12, max(28, fy1 - 2)), col, 1)
        cv2.putText(
            overlay,
            tag,
            (fx1 + 6, max(20, fy1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            col,
            1 if not face.is_target else 2,
            cv2.LINE_AA,
        )

        # 3D Head-Turn Direction Vector Arrow from Nose Tip
        n_pt = to_z(face.nose_pt[0], face.nose_pt[1])
        g_pt = to_z(face.gaze_end_pt[0], face.gaze_end_pt[1])
        cv2.circle(overlay, n_pt, 4, gold if face.is_target else gray, -1, cv2.LINE_AA)
        cv2.arrowedLine(
            overlay,
            n_pt,
            g_pt,
            gold if face.is_target else gray,
            3 if face.is_target else 1,
            cv2.LINE_AA,
            tipLength=0.28,
        )

        if face.is_target:
            dir_lbl = f"YAW: {face.yaw_deg:+.0f} deg | VX: {engine.vx:+.0f} px/s"
            cv2.putText(
                overlay,
                dir_lbl,
                (fx1, min(h - 12, fy2 + 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                gold,
                2,
                cv2.LINE_AA,
            )

    # 4. Top-Left Speaker Tracker Debug Telemetry Panel
    cv2.rectangle(overlay, (18, 16), (520, 146), (20, 16, 10), -1)
    cv2.rectangle(overlay, (18, 16), (520, 146), cyan, 2)

    mode_str = (
        f"PHOTO-ID MATCH (Thresh: {int(similarity_threshold * 100)}%)"
        if tracking_mode == "PHOTO_MATCH"
        else "STANDARD AUTO-SPEAKER"
    )
    lines = [
        f"SPEAKER TRACKER DEBUG HUD  |  ZOOM: {current_zoom:.2f}x",
        f"MODE      : {mode_str}",
        f"FACES SEEN: {len(analyzed_faces)}  |  TARGET LOCKED: {'YES' if target_face else 'NO'}",
        f"DIRECTION : {engine.direction_status}",
    ]
    for i, text in enumerate(lines):
        col = cyan if i == 0 else (emerald if (i == 2 and target_face) else (gold if i == 3 else (235, 235, 235)))
        cv2.putText(
            overlay,
            text,
            (30, 42 + i * 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            col,
            2 if i in (0, 3) else 1,
            cv2.LINE_AA,
        )

    cv2.addWeighted(overlay, 0.85, out, 0.15, 0, out)
    return out
