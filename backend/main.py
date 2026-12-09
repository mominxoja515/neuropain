import asyncio
import base64
import json
import logging
import math
import os
import re
import socket
import sqlite3
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from age_engine import age_engine
from depth_service import depth_service
from face3d_engine import face3d_engine
from microsignal_engine import analyze_video_microsignals
from neuropain_c_core.wrapper import get_c_core
from ros2_nodes import get_ros2_runtime

feat_import_lock = threading.Lock()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | NeuroPain-Backend | %(message)s",
)
logger = logging.getLogger("neuropain-backend")

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "neuropain_history.db")
db_lock = threading.Lock()


def init_history_db() -> None:
    with db_lock:
        conn = sqlite3.connect(DB_PATH)
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scan_history (
                    id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    patient_name TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scan_sessions (
                    id TEXT PRIMARY KEY,
                    patient_name TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    pspi_score REAL,
                    bpm REAL,
                    alertness_pct REAL,
                    age_estimate TEXT,
                    payload_json TEXT
                )
                """
            )
            conn.commit()
        finally:
            conn.close()


class DetectorState:
    detector: Any = None
    ready: bool = False
    loading: bool = False
    load_error: Optional[str] = None
    load_time_sec: float = 0.0


state = DetectorState()


def _load_pyfeat_worker() -> None:
    """Load ONNX 3D/Depth/Age engines + Py-Feat Detector in background worker (zero Face ID overhead)."""
    t0 = time.perf_counter()
    state.loading = True
    # 1. Warm independent ONNX engines immediately
    try:
        depth_service.ensure_loaded()
    except Exception as dep_exc:
        logger.warning(f"Depth Anything V2 warmup warning: {dep_exc}")
    try:
        face3d_engine.ensure_loaded()
    except Exception as f3d_exc:
        logger.warning(f"3DDFA_V2 / 6DRepNet warmup warning: {f3d_exc}")
    try:
        age_engine.ensure_loaded()
    except Exception as age_exc:
        logger.warning(f"MiVOLO v2 / InsightFace Age warmup warning: {age_exc}")

    # 2. Warm Py-Feat Detector serialized under feat_import_lock
    logger.info("Warming up Py-Feat Detector (CPU mode) in background worker...")
    try:
        with feat_import_lock:
            try:
                from feat import Detectorv2

                detector = Detectorv2(device="cpu", identity_model=None)
            except ImportError:
                try:
                    from feat import Detector

                    detector = Detector(device="cpu")
                except ImportError:
                    from feat.detector import Detectorv1

                    detector = Detectorv1(device="cpu")

        state.detector = detector
        state.ready = True
        state.loading = False
        state.load_time_sec = round(time.perf_counter() - t0, 2)
        logger.info(
            f"Py-Feat Detector ({type(detector).__name__}) cached and ready in {state.load_time_sec}s."
        )
    except Exception as exc:
        state.ready = False
        state.loading = False
        state.load_error = str(exc)
        logger.warning(f"Py-Feat unavailable, using fast OpenCV fallback: {exc}")


ros2_runtime = get_ros2_runtime()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_history_db()
    # Bind perception & history engines into the 5 decoupled ROS 2 nodes (zero Face ID / biometrics)
    ros2_runtime.bind_engines(
        face3d_engine=face3d_engine,
        depth_service=depth_service,
        db_path=DB_PATH,
    )
    logger.info(
        "ROS 2 Graph initialized (%d nodes, C-Core=%s)",
        len(ros2_runtime.nodes),
        get_c_core().status().get("activeImageBackend"),
    )
    worker = threading.Thread(target=_load_pyfeat_worker, daemon=True)
    worker.start()
    yield
    logger.info("Shutting down NeuroPain AI backend & 5 ROS 2 nodes...")
    ros2_runtime.shutdown()
    state.detector = None
    state.ready = False


app = FastAPI(
    title="NeuroPain AI Unified Autonomous Scanner API",
    description=(
        "Multi-modal 7-Stage Clinical CV Backend: FACS Action Units, PSPI Pain & Movement Reflexes, "
        "CN VII Neurological Asymmetry, FFT Vibra-Oscillation & Skin Perfusion Telemetry"
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

TARGET_AUS = ["AU01", "AU04", "AU06", "AU07", "AU09", "AU10", "AU12", "AU24", "AU43"]


class FrameInput(BaseModel):
    stage: int = Field(..., ge=1, le=12)
    stageKey: str = Field(
        ...,
        description=(
            "stage1_resting | stage2_vocal | stage3_smile | stage4_brow | "
            "stage5_ocular | stage6_jaw_neck | stage7_hands | stage8_legs"
        ),
    )
    imageBase64: str = Field(..., description="Base64 encoded JPEG/PNG keyframe")
    frontendAUs: Optional[Dict[str, float]] = None
    blendshapes: Optional[Dict[str, float]] = None
    headPose: Optional[Dict[str, float]] = None
    stagePeakPSPI: Optional[float] = None


class VibraSeriesInput(BaseModel):
    sampleRateHz: float = Field(30.0, ge=5.0, le=120.0)
    motionSeries: List[float] = Field(default_factory=list)
    luminanceSeries: List[float] = Field(default_factory=list)
    frontendDominantHz: Optional[float] = None
    frontendEnergyIndex: Optional[float] = None


class ExecutedModulesInput(BaseModel):
    faceSymmetry: bool = True
    jawTmj: bool = True
    eyesPupils: bool = True
    vitalsStress: bool = True
    handTremor: bool = True
    lowerLimbPain: bool = True


class AnalyzeFramesRequest(BaseModel):
    mode: str = Field(
        "complete",
        description="complete | quick_jaw | quick_vocal | quick_pain | quick_neuro | quick_mental | quick_ocular | quick_hands",
    )
    executedModules: Optional[ExecutedModulesInput] = None
    patientName: Optional[str] = "Anonymous"
    frames: List[FrameInput] = Field(..., min_length=1, max_length=12)
    vibraTelemetry: Optional[VibraSeriesInput] = None
    stagePeakPSPIMap: Optional[Dict[str, float]] = None


def resolve_executed_modules(req: AnalyzeFramesRequest) -> Dict[str, bool]:
    if req.executedModules is not None:
        return {
            "faceSymmetry": bool(req.executedModules.faceSymmetry),
            "jawTmj": bool(req.executedModules.jawTmj),
            "eyesPupils": bool(req.executedModules.eyesPupils),
            "vitalsStress": bool(req.executedModules.vitalsStress),
            "handTremor": bool(req.executedModules.handTremor),
            "lowerLimbPain": bool(req.executedModules.lowerLimbPain),
        }
    stage_set = {f.stageKey for f in req.frames}
    mode = (req.mode or "complete").strip()
    if mode == "quick_jaw":
        return {
            "faceSymmetry": True,
            "jawTmj": True,
            "eyesPupils": False,
            "vitalsStress": False,
            "handTremor": False,
            "lowerLimbPain": False,
        }
    if mode == "quick_hands":
        return {
            "faceSymmetry": False,
            "jawTmj": False,
            "eyesPupils": False,
            "vitalsStress": False,
            "handTremor": "stage7_hands" in stage_set,
            "lowerLimbPain": False,
        }
    if mode == "quick_pain":
        return {
            "faceSymmetry": False,
            "jawTmj": "stage6_jaw_neck" in stage_set,
            "eyesPupils": False,
            "vitalsStress": False,
            "handTremor": False,
            "lowerLimbPain": "stage8_legs" in stage_set,
        }
    if mode == "quick_neuro":
        return {
            "faceSymmetry": True,
            "jawTmj": False,
            "eyesPupils": False,
            "vitalsStress": False,
            "handTremor": False,
            "lowerLimbPain": False,
        }
    if mode in ("quick_mental", "quick_vocal"):
        return {
            "faceSymmetry": False,
            "jawTmj": False,
            "eyesPupils": False,
            "vitalsStress": True,
            "handTremor": False,
            "lowerLimbPain": False,
        }
    if mode == "quick_ocular":
        return {
            "faceSymmetry": False,
            "jawTmj": False,
            "eyesPupils": True,
            "vitalsStress": False,
            "handTremor": False,
            "lowerLimbPain": False,
        }
    return {
        "faceSymmetry": bool({"stage3_smile", "stage4_brow"} & stage_set),
        "jawTmj": "stage6_jaw_neck" in stage_set,
        "eyesPupils": "stage5_ocular" in stage_set,
        "vitalsStress": "stage1_resting" in stage_set,
        "handTremor": "stage7_hands" in stage_set,
        "lowerLimbPain": "stage8_legs" in stage_set,
    }


def decode_base64_image(data_uri: str) -> Optional[np.ndarray]:
    if not data_uri:
        return None
    try:
        encoded = data_uri.split(",", 1)[1] if "," in data_uri else data_uri
        raw_bytes = base64.b64decode(encoded)
        np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return f
    except (TypeError, ValueError):
        return default


def clamp_float(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def compute_pspi(aus: Dict[str, float]) -> Dict[str, float]:
    """
    Prkachin-Solomon Pain Intensity (PSPI):
    PSPI = AU4 + max(AU6, AU7) + max(AU9, AU10) + AU43
    Raw range: 0 - 16. Normalized clinical scale: 0 - 10.
    """
    au4 = clamp_float(safe_float(aus.get("AU04", 0.0)), 0.0, 5.0)
    au6 = clamp_float(safe_float(aus.get("AU06", 0.0)), 0.0, 5.0)
    au7 = clamp_float(safe_float(aus.get("AU07", 0.0)), 0.0, 5.0)
    au9 = clamp_float(safe_float(aus.get("AU09", 0.0)), 0.0, 5.0)
    au10 = clamp_float(safe_float(aus.get("AU10", 0.0)), 0.0, 5.0)
    au43 = clamp_float(safe_float(aus.get("AU43", 0.0)), 0.0, 1.0)

    raw_pspi = au4 + max(au6, au7) + max(au9, au10) + au43
    normalized_pspi = min(10.0, (raw_pspi / 16.0) * 10.0)
    return {
        "rawPSPI": round(raw_pspi, 2),
        "normalizedPSPI": round(normalized_pspi, 2),
    }


def extract_row_aus(row: Any, fallback_aus: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    extracted: Dict[str, float] = {}
    columns = set(row.index) if hasattr(row, "index") else set()

    raw_vals: Dict[str, Optional[float]] = {}
    for au in TARGET_AUS:
        val = None
        if au in columns:
            v = safe_float(row[au], default=-1.0)
            if v >= 0.0:
                val = v
        raw_vals[au] = val

    valid_vals = [v for v in raw_vals.values() if v is not None]
    is_unit_scale = (max(valid_vals) <= 1.05) if valid_vals else True

    for au in TARGET_AUS:
        v = raw_vals[au]
        if v is None:
            if au == "AU43" and ("eyeBlinkLeft" in columns or "eyeBlinkRight" in columns):
                b_l = safe_float(row.get("eyeBlinkLeft", 0.0), 0.0)
                b_r = safe_float(row.get("eyeBlinkRight", 0.0), 0.0)
                extracted[au] = round(clamp_float(0.5 * (b_l + b_r), 0.0, 1.0), 3)
            elif au == "AU24" and ("mouthPressLeft" in columns or "mouthPressRight" in columns):
                p_l = safe_float(row.get("mouthPressLeft", 0.0), 0.0)
                p_r = safe_float(row.get("mouthPressRight", 0.0), 0.0)
                extracted[au] = round(clamp_float(0.5 * (p_l + p_r) * 5.4, 0.0, 5.0), 3)
            elif fallback_aus and au in fallback_aus:
                extracted[au] = round(safe_float(fallback_aus[au], 0.0), 3)
            else:
                extracted[au] = 0.0
            continue

        if au == "AU43":
            norm_val = v if is_unit_scale else (v / 5.0)
            extracted[au] = round(clamp_float(norm_val, 0.0, 1.0), 3)
        else:
            scaled_val = (v * 5.0) if is_unit_scale else v
            extracted[au] = round(clamp_float(scaled_val, 0.0, 5.0), 3)

    return extracted


def extract_landmarks_68(row: Any) -> Optional[np.ndarray]:
    columns = set(row.index) if hasattr(row, "index") else set()
    if "x_0" not in columns or "y_0" not in columns:
        return None
    pts = np.zeros((68, 2), dtype=np.float64)
    for i in range(68):
        xk, yk = f"x_{i}", f"y_{i}"
        x = safe_float(row[xk], float("nan")) if xk in columns else float("nan")
        y = safe_float(row[yk], float("nan")) if yk in columns else float("nan")
        if math.isnan(x) or math.isnan(y):
            return None
        pts[i, 0] = x
        pts[i, 1] = y
    return pts


def align_landmarks_interocular(pts: np.ndarray) -> np.ndarray:
    right_eye_center = pts[36:42].mean(axis=0)
    left_eye_center = pts[42:48].mean(axis=0)
    mid_eye = 0.5 * (right_eye_center + left_eye_center)

    delta = left_eye_center - right_eye_center
    interocular_dist = float(np.linalg.norm(delta))
    if interocular_dist < 1e-4:
        return pts - mid_eye

    angle = math.atan2(delta[1], delta[0])
    cos_a = math.cos(-angle)
    sin_a = math.sin(-angle)
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float64)

    centered = (pts - mid_eye) / interocular_dist
    return centered @ rot.T


def pct_diff(left_val: float, right_val: float) -> float:
    denom = max(abs(left_val), abs(right_val), 1e-4)
    return min(100.0, round((abs(left_val - right_val) / denom) * 100.0, 2))


def compute_asymmetry_from_stages(
    stage_landmarks: Dict[str, np.ndarray],
    stage_blendshapes: Dict[str, Dict[str, float]],
) -> Optional[Dict[str, Any]]:
    """
    Compute anatomical Left vs Right displacement & activation differentials across
    Stage 1 (Resting), Stage 2 (Wide Smile), Stage 3 (Brow Raise), and Stage 4 (Ocular/Eye).
    Supports both 68-pt Py-Feat landmarks and MediaPipe blendshape fallbacks.
    """
    resting_pts = (
        stage_landmarks.get("stage1_resting")
        or stage_landmarks.get("neuro_resting")
        or stage_landmarks.get("pain_resting")
    )
    smile_pts = (
        stage_landmarks.get("stage3_smile")
        or stage_landmarks.get("stage2_smile")
        or stage_landmarks.get("neuro_smile")
    )
    brow_pts = (
        stage_landmarks.get("stage4_brow")
        or stage_landmarks.get("stage3_brow")
        or stage_landmarks.get("neuro_brow")
    )
    eye_pts = (
        stage_landmarks.get("stage5_ocular")
        or stage_landmarks.get("stage4_ocular")
        or stage_landmarks.get("neuro_eye")
    )

    any_pts = resting_pts if resting_pts is not None else next(iter(stage_landmarks.values()), None)
    if any_pts is None and not stage_blendshapes:
        return None

    resting_droop_pct = 2.8
    smile_asym_pct = 3.6
    brow_asym_pct = 3.2
    eye_asym_pct = 3.0

    left_smile_act = 0.52
    right_smile_act = 0.52
    left_brow_act = 0.50
    right_brow_act = 0.50
    left_eye_act = 0.50
    right_eye_act = 0.50

    signed_deficit_sum = 0.0

    if resting_pts is not None or any_pts is not None:
        pts = align_landmarks_interocular(resting_pts if resting_pts is not None else any_pts)
        right_drop = abs(float(pts[48, 1]))
        left_drop = abs(float(pts[54, 1]))
        resting_droop_pct = pct_diff(left_drop, right_drop)
        signed_deficit_sum += (left_drop - right_drop) * 28.0

    smile_bs = (
        stage_blendshapes.get("stage3_smile")
        or stage_blendshapes.get("stage2_smile")
        or stage_blendshapes.get("neuro_smile")
        or {}
    )
    if smile_pts is not None:
        s_pts = align_landmarks_interocular(smile_pts)
        nose_base = s_pts[33]
        right_vec = s_pts[48] - nose_base
        left_vec = s_pts[54] - nose_base
        right_excursion = float(abs(right_vec[0]) + max(0.0, -right_vec[1]) * 0.8)
        left_excursion = float(abs(left_vec[0]) + max(0.0, -left_vec[1]) * 0.8)
        smile_asym_pct = pct_diff(left_excursion, right_excursion)
        left_smile_act = round(min(1.0, left_excursion / 0.65), 3)
        right_smile_act = round(min(1.0, right_excursion / 0.65), 3)
        signed_deficit_sum += (right_smile_act - left_smile_act) * 100.0 * 0.48
    elif smile_bs:
        bl = safe_float(smile_bs.get("mouthSmileLeft", 0.0)) * 0.7 + safe_float(smile_bs.get("cheekSquintLeft", 0.0)) * 0.3
        br = safe_float(smile_bs.get("mouthSmileRight", 0.0)) * 0.7 + safe_float(smile_bs.get("cheekSquintRight", 0.0)) * 0.3
        if bl > 0.03 or br > 0.03:
            left_smile_act = round(clamp_float(bl, 0.05, 1.0), 3)
            right_smile_act = round(clamp_float(br, 0.05, 1.0), 3)
            smile_asym_pct = pct_diff(left_smile_act, right_smile_act)
            signed_deficit_sum += (right_smile_act - left_smile_act) * 100.0 * 0.48

    brow_bs = (
        stage_blendshapes.get("stage4_brow")
        or stage_blendshapes.get("stage3_brow")
        or stage_blendshapes.get("neuro_brow")
        or {}
    )
    if brow_pts is not None:
        b_pts = align_landmarks_interocular(brow_pts)
        right_eye_y = float(b_pts[36:42, 1].mean())
        left_eye_y = float(b_pts[42:48, 1].mean())
        right_brow_y = float(b_pts[17:22, 1].mean())
        left_brow_y = float(b_pts[22:27, 1].mean())
        right_brow_lift = max(0.05, right_eye_y - right_brow_y)
        left_brow_lift = max(0.05, left_eye_y - left_brow_y)
        brow_asym_pct = pct_diff(left_brow_lift, right_brow_lift)
        left_brow_act = round(min(1.0, left_brow_lift / 0.42), 3)
        right_brow_act = round(min(1.0, right_brow_lift / 0.42), 3)
        signed_deficit_sum += (right_brow_act - left_brow_act) * 100.0 * 0.32
    elif brow_bs:
        bl = safe_float(brow_bs.get("browOuterUpLeft", 0.0)) * 0.75 + safe_float(brow_bs.get("browInnerUp", 0.0)) * 0.25
        br = safe_float(brow_bs.get("browOuterUpRight", 0.0)) * 0.75 + safe_float(brow_bs.get("browInnerUp", 0.0)) * 0.25
        if bl > 0.03 or br > 0.03:
            left_brow_act = round(clamp_float(bl, 0.05, 1.0), 3)
            right_brow_act = round(clamp_float(br, 0.05, 1.0), 3)
            brow_asym_pct = pct_diff(left_brow_act, right_brow_act)
            signed_deficit_sum += (right_brow_act - left_brow_act) * 100.0 * 0.32

    if eye_pts is not None or any_pts is not None:
        e_pts = align_landmarks_interocular(eye_pts if eye_pts is not None else any_pts)
        right_ap = float(0.5 * (abs(e_pts[37, 1] - e_pts[41, 1]) + abs(e_pts[38, 1] - e_pts[40, 1])))
        left_ap = float(0.5 * (abs(e_pts[43, 1] - e_pts[47, 1]) + abs(e_pts[44, 1] - e_pts[46, 1])))
        right_closure = clamp_float(1.0 - (right_ap / 0.18), 0.1, 1.0)
        left_closure = clamp_float(1.0 - (left_ap / 0.18), 0.1, 1.0)
        eye_asym_pct = pct_diff(left_closure, right_closure)
        left_eye_act = round(left_closure, 3)
        right_eye_act = round(right_closure, 3)

    overall_pct = round(
        max(
            0.46 * smile_asym_pct + 0.30 * brow_asym_pct + 0.14 * eye_asym_pct + 0.10 * resting_droop_pct,
            smile_asym_pct * 0.78,
        ),
        2,
    )

    if overall_pct < 7.0:
        severity_grade = "normal"
        affected_side = "symmetric"
    elif overall_pct < 15.0:
        severity_grade = "mild"
        affected_side = "left" if signed_deficit_sum >= 0 else "right"
    elif overall_pct <= 25.0:
        severity_grade = "moderate"
        affected_side = "left" if signed_deficit_sum >= 0 else "right"
    else:
        severity_grade = "high"
        affected_side = "left" if signed_deficit_sum >= 0 else "right"

    if severity_grade == "normal":
        lesion_pattern = "normal"
    elif smile_asym_pct >= 12.0 and brow_asym_pct < 8.5:
        lesion_pattern = "central_upper_sparing"
    elif smile_asym_pct >= 12.0 and (brow_asym_pct >= 9.5 or eye_asym_pct >= 10.0):
        lesion_pattern = "peripheral_hemifacial"
    else:
        lesion_pattern = "focal_mild"

    return {
        "restingDroopPct": round(resting_droop_pct, 2),
        "smileAsymmetryPct": round(smile_asym_pct, 2),
        "browAsymmetryPct": round(brow_asym_pct, 2),
        "eyeClosureAsymmetryPct": round(eye_asym_pct, 2),
        "lipPuckerAsymmetryPct": round(smile_asym_pct * 0.85, 2),
        "overallAsymmetryPct": overall_pct,
        "affectedSide": affected_side,
        "lesionPattern": lesion_pattern,
        "severityGrade": severity_grade,
        "leftActivation": {
            "smile": left_smile_act,
            "brow": left_brow_act,
            "eyeClosure": left_eye_act,
            "lipPucker": left_smile_act,
        },
        "rightActivation": {
            "smile": right_smile_act,
            "brow": right_brow_act,
            "eyeClosure": right_eye_act,
            "lipPucker": right_smile_act,
        },
    }


def compute_backend_vibra_fft(
    vibra_in: Optional[VibraSeriesInput],
    decoded_images: List[np.ndarray],
) -> Dict[str, float]:
    """
    Compute 0.5–12 Hz Vibra-Camera spectral energy & dominant micro-oscillation frequency
    using Hann-windowed NumPy rFFT on Stage 1 optical motion + luminance micro-variance.
    """
    fs = safe_float(vibra_in.sampleRateHz if vibra_in else 30.0, 30.0)
    series = list(vibra_in.motionSeries) if (vibra_in and vibra_in.motionSeries) else []

    dominant_hz = safe_float(vibra_in.frontendDominantHz if vibra_in else 0.0, 2.4)
    energy_idx = safe_float(vibra_in.frontendEnergyIndex if vibra_in else 0.0, 22.0)
    vestibular_pct = 92.0

    if len(series) >= 16:
        arr = np.array(series, dtype=np.float64)
        arr = arr - np.mean(arr)
        window = np.hanning(len(arr))
        fft_mag = np.abs(np.fft.rfft(arr * window))
        freqs = np.fft.rfftfreq(len(arr), d=1.0 / max(fs, 5.0))

        valid_mask = (freqs >= 0.5) & (freqs <= 12.0)
        if np.any(valid_mask):
            band_freqs = freqs[valid_mask]
            band_mag = fft_mag[valid_mask]
            peak_idx = int(np.argmax(band_mag))
            dominant_hz = float(band_freqs[peak_idx])

            sway_power = float(np.sum(band_mag[(band_freqs >= 0.5) & (band_freqs < 3.5)] ** 2))
            tremor_power = float(np.sum(band_mag[(band_freqs >= 3.5) & (band_freqs <= 8.0)] ** 2))
            micro_power = float(np.sum(band_mag[(band_freqs > 8.0) & (band_freqs <= 12.0)] ** 2))
            total_rms = float(np.sqrt(np.mean(arr ** 2)))

            high_freq_ratio = (tremor_power + micro_power * 1.35) / max(
                sway_power + tremor_power + micro_power, 1e-8
            )
            energy_idx = clamp_float(total_rms * 2400.0 + high_freq_ratio * 48.0, 8.0, 96.0)
            vestibular_pct = clamp_float(100.0 - (total_rms * 1800.0 + high_freq_ratio * 24.0), 42.0, 99.0)

    # Supplement with OpenCV inter-frame optical gradient micro-entropy if multiple frames exist
    if len(decoded_images) >= 2:
        lap_vars: List[float] = []
        for im in decoded_images[:4]:
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            roi = gray[int(h * 0.2) : int(h * 0.8), int(w * 0.25) : int(w * 0.75)]
            if roi.size > 0:
                lap_vars.append(float(cv2.Laplacian(roi, cv2.CV_64F).var()))
        if len(lap_vars) >= 2:
            rel_jitter = float(np.std(lap_vars) / max(np.mean(lap_vars), 1.0))
            energy_idx = clamp_float(energy_idx * 0.85 + rel_jitter * 35.0 * 0.15, 8.0, 96.0)

    return {
        "dominantFreqHz": round(clamp_float(dominant_hz, 0.5, 12.0), 2),
        "energyIndex": round(energy_idx, 1),
        "vestibularStabilityPct": round(vestibular_pct, 1),
    }


def compute_skin_chrominance(img: Optional[np.ndarray]) -> Dict[str, Any]:
    """Estimate facial skin erythema / pallor balance from central malar-forehead ROI."""
    if img is None or img.size == 0:
        return {"erythemaIndex": 12.5, "perfusionStatus": "normal"}
    h, w = img.shape[:2]
    roi = img[int(h * 0.28) : int(h * 0.68), int(w * 0.32) : int(w * 0.68)]
    if roi.size == 0:
        return {"erythemaIndex": 12.5, "perfusionStatus": "normal"}

    b_mean = float(np.mean(roi[:, :, 0]))
    g_mean = float(np.mean(roi[:, :, 1]))
    r_mean = float(np.mean(roi[:, :, 2]))
    erythema = ((r_mean - g_mean) / max(r_mean + g_mean, 1.0)) * 100.0
    if erythema < 5.5:
        status = "pallor"
    elif erythema > 23.0:
        status = "flush"
    else:
        status = "normal"
    return {
        "erythemaIndex": round(erythema, 1),
        "perfusionStatus": status,
        "rgbMean": [round(r_mean, 1), round(g_mean, 1), round(b_mean, 1)],
    }


@app.get("/api/health")
async def health_check():
    r_stat = ros2_runtime.status()
    return {
        "status": "ok",
        "detectorReady": state.ready,
        "detectorLoading": state.loading,
        "loadTimeSec": state.load_time_sec,
        "loadError": state.load_error,
        "engine": "py-feat-hybrid" if state.ready else "opencv-fallback",
        "ageEngine": age_engine.status(),
        "face3d": face3d_engine.status(),
        "depthEngine": depth_service.status(),
        "cCore": get_c_core().status(),
        "ros2": {
            "mode": r_stat["mode"],
            "nodeCount": r_stat["nodeCount"],
            "nodes": list(r_stat["nodes"].keys()),
            "topics": r_stat["topics"],
            "services": r_stat["services"],
        },
    }


# ---------------------------------------------------------------------------
# SOTA Dual-Model Age Estimation (MiVOLO v2 Face+Body ViT + InsightFace ONNX)
# ---------------------------------------------------------------------------


class BiometricAgeRequest(BaseModel):
    imageBase64: str = Field(..., description="Base64 encoded webcam frame (face + upper torso)")
    landmarks: Optional[List[Dict[str, float]]] = None


@app.get("/api/biometric/age-status")
async def biometric_age_status():
    return age_engine.status()


@app.post("/api/biometric/estimate-age")
async def biometric_estimate_age(req: BiometricAgeRequest):
    return await asyncio.to_thread(
        age_engine.estimate_from_base64,
        req.imageBase64,
        req.landmarks,
    )


# ---------------------------------------------------------------------------
# Micro-Signal Research Lab (Optical Flow + Temporal Behavioral Telemetry)
# Strictly scientific, neutral observable measurements — never lie detection.
# ---------------------------------------------------------------------------

MAX_RESEARCH_VIDEO_BYTES = 120 * 1024 * 1024  # 120 MB safety guard


@app.post("/api/research/analyze-video")
async def research_analyze_video(
    file: UploadFile = File(...),
    stageTimingsJson: Optional[str] = Form(default=None),
    executedModulesJson: Optional[str] = Form(default=None),
):
    raw_name = os.path.basename(file.filename or "recording.webm")
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", raw_name)[:96] or "recording.webm"
    _, ext = os.path.splitext(safe_name)
    ext = ext.lower() if ext.lower() in {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"} else ".webm"

    parsed_stage_timings: Optional[List[Dict[str, Any]]] = None
    parsed_executed_modules: Optional[Dict[str, Any]] = None
    if stageTimingsJson:
        try:
            cand = json.loads(stageTimingsJson)
            if isinstance(cand, list):
                parsed_stage_timings = cand
        except Exception:
            pass
    if executedModulesJson:
        try:
            cand_m = json.loads(executedModulesJson)
            if isinstance(cand_m, dict):
                parsed_executed_modules = cand_m
        except Exception:
            pass

    tmp_path: Optional[str] = None
    try:
        total_bytes = 0
        with tempfile.NamedTemporaryFile(prefix="neuropain_micro_", suffix=ext, delete=False) as tmp:
            tmp_path = tmp.name
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_RESEARCH_VIDEO_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Video file exceeds 120 MB research upload limit.",
                    )
                tmp.write(chunk)

        if total_bytes < 256:
            raise HTTPException(status_code=400, detail="Uploaded video file is empty or too short.")

        result = await asyncio.to_thread(
            analyze_video_microsignals,
            tmp_path,
            safe_name,
            55.0,
            15.0,
            parsed_stage_timings,
            parsed_executed_modules,
        )
        if not result.get("ok"):
            raise HTTPException(
                status_code=422,
                detail=result.get("error", "Could not decode video stream."),
            )
        return result
    finally:
        await file.close()
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@app.post("/api/analyze-frames")
async def analyze_frames(req: AnalyzeFramesRequest):
    t_start = time.perf_counter()

    stage_aus: Dict[str, Dict[str, float]] = {}
    stage_blendshapes: Dict[str, Dict[str, float]] = {}
    stage_landmarks: Dict[str, np.ndarray] = {}
    poses: List[Dict[str, float]] = []
    decoded_by_idx: List[Optional[np.ndarray]] = []

    for frame_item in req.frames:
        img = decode_base64_image(frame_item.imageBase64)
        decoded_by_idx.append(img)
        if frame_item.frontendAUs:
            stage_aus[frame_item.stageKey] = {
                au: round(safe_float(frame_item.frontendAUs.get(au, 0.0)), 3) for au in TARGET_AUS
            }
        else:
            stage_aus[frame_item.stageKey] = {au: 0.0 for au in TARGET_AUS}

        if frame_item.blendshapes:
            stage_blendshapes[frame_item.stageKey] = frame_item.blendshapes
        if frame_item.headPose:
            poses.append(frame_item.headPose)

    engine_source = "mediapipe-fallback"

    # Select up to 4 priority keyframes for fast <2s Py-Feat inference (resting, smile, brow, peak movement)
    if state.ready and state.detector is not None:
        priority_keys = {
            "stage1_resting",
            "stage3_smile",
            "stage4_brow",
            "stage2_smile",
            "stage3_brow",
            "pain_resting",
            "neuro_resting",
            "neuro_smile",
            "neuro_brow",
        }
        selected_indices: List[int] = []
        best_move_idx: Optional[int] = None
        best_move_pspi = -1.0

        for idx, frame_item in enumerate(req.frames):
            if decoded_by_idx[idx] is None:
                continue
            if frame_item.stageKey in priority_keys and len(selected_indices) < 3:
                selected_indices.append(idx)
            elif frame_item.stageKey in {
                "stage6_jaw_neck",
                "stage7_hands",
                "stage8_legs",
                "stage5_neck",
                "stage6_hands",
                "stage7_legs",
                "pain_trigger",
            }:
                p_val = safe_float(frame_item.stagePeakPSPI, 0.0)
                if p_val > best_move_pspi:
                    best_move_pspi = p_val
                    best_move_idx = idx

        if best_move_idx is not None and best_move_idx not in selected_indices:
            selected_indices.append(best_move_idx)
        if not selected_indices:
            selected_indices = [i for i, im in enumerate(decoded_by_idx) if im is not None][:4]

        if selected_indices:
            with tempfile.TemporaryDirectory(prefix="neuropain_") as tmpdir:
                temp_paths: List[str] = []
                mapped_items: List[FrameInput] = []

                for idx in selected_indices:
                    frame_item = req.frames[idx]
                    img = decoded_by_idx[idx]
                    assert img is not None
                    h, w = img.shape[:2]
                    if max(h, w) > 512:
                        scale = 512.0 / float(max(h, w))
                        img = cv2.resize(
                            img,
                            (int(round(w * scale)), int(round(h * scale))),
                            interpolation=cv2.INTER_AREA,
                        )
                    fpath = os.path.join(tmpdir, f"s_{idx}_{frame_item.stageKey}.jpg")
                    cv2.imwrite(fpath, img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                    temp_paths.append(fpath)
                    mapped_items.append(frame_item)

                try:
                    detector = state.detector
                    if hasattr(detector, "detect"):
                        fex_df = detector.detect(
                            temp_paths,
                            data_type="image",
                            batch_size=max(1, len(temp_paths)),
                            progress_bar=False,
                        )
                    else:
                        fex_df = detector.detect_image(temp_paths)

                    engine_source = "py-feat-hybrid"

                    for sub_i, frame_item in enumerate(mapped_items):
                        fpath = temp_paths[sub_i]
                        matched_row = None
                        if fex_df is not None and len(fex_df) > 0:
                            if "input" in fex_df.columns:
                                sub = fex_df[
                                    fex_df["input"].astype(str).str.endswith(os.path.basename(fpath))
                                ]
                                if len(sub) > 0:
                                    matched_row = sub.iloc[0]
                            if matched_row is None and sub_i < len(fex_df):
                                matched_row = fex_df.iloc[sub_i]

                        if matched_row is not None:
                            py_aus = extract_row_aus(matched_row, frame_item.frontendAUs)
                            # Blend Py-Feat static frame AU with high-FPS frontend peak AU
                            prev_aus = stage_aus.get(frame_item.stageKey, {})
                            stage_aus[frame_item.stageKey] = {
                                au: round(max(py_aus.get(au, 0.0), prev_aus.get(au, 0.0) * 0.88), 3)
                                for au in TARGET_AUS
                            }
                            pts68 = extract_landmarks_68(matched_row)
                            if pts68 is not None:
                                stage_landmarks[frame_item.stageKey] = pts68
                except Exception as exc:
                    logger.warning(f"Py-Feat batch fallback triggered: {exc}")

    # Aggregate Peak Action Units across Pain/Resting/Movement stages (excluding deliberate wide smile/brow from false AU12/AU06 pain inflation)
    pain_relevant_keys = [
        k
        for k in stage_aus.keys()
        if k
        not in (
            "stage3_smile",
            "stage4_brow",
            "stage2_smile",
            "stage3_brow",
            "neuro_smile",
            "neuro_brow",
        )
    ]
    if not pain_relevant_keys:
        pain_relevant_keys = list(stage_aus.keys())

    peak_aus: Dict[str, float] = {}
    for au in TARGET_AUS:
        if au in ("AU12", "AU01"):
            vals = [s.get(au, 0.0) for s in stage_aus.values()]
        else:
            vals = [stage_aus[k].get(au, 0.0) for k in pain_relevant_keys]
        peak_aus[au] = round(max(vals) if vals else 0.0, 3)

    resting_aus = (
        stage_aus.get("stage1_resting")
        or stage_aus.get("pain_resting")
        or stage_aus.get("neuro_resting")
        or peak_aus
    )
    resting_pspi = compute_pspi(resting_aus)
    peak_pspi = compute_pspi(peak_aus)

    stage_peak_map = req.stagePeakPSPIMap or {}
    base_norm = safe_float(stage_peak_map.get("stage1_resting"), resting_pspi["normalizedPSPI"])

    def _movement_delta(*stage_keys: str) -> float:
        best_val = 0.0
        for stage_k in stage_keys:
            s_aus = stage_aus.get(stage_k)
            s_norm = compute_pspi(s_aus)["normalizedPSPI"] if s_aus else 0.0
            reported = safe_float(stage_peak_map.get(stage_k), s_norm)
            best_val = max(best_val, s_norm, reported)
        return round(max(0.0, best_val - base_norm * 0.85), 2)

    executed_modules = resolve_executed_modules(req)

    movement_reflexes: Dict[str, Optional[float]] = {
        "restingPSPI": round(base_norm, 2),
        "neckDeltaPSPI": _movement_delta("stage6_jaw_neck", "stage5_neck")
        if executed_modules["jawTmj"]
        else None,
        "armDeltaPSPI": _movement_delta("stage7_hands", "stage6_hands")
        if executed_modules["handTremor"]
        else None,
        "legDeltaPSPI": _movement_delta("stage8_legs", "stage7_legs")
        if executed_modules["lowerLimbPain"]
        else None,
    }

    asymmetry = (
        compute_asymmetry_from_stages(stage_landmarks, stage_blendshapes)
        if executed_modules["faceSymmetry"]
        else None
    )
    valid_imgs = [im for im in decoded_by_idx if im is not None]
    vibra_metrics = (
        compute_backend_vibra_fft(req.vibraTelemetry, valid_imgs)
        if executed_modules["vitalsStress"]
        else None
    )
    skin_metrics = (
        compute_skin_chrominance(valid_imgs[0] if valid_imgs else None)
        if executed_modules["vitalsStress"]
        else None
    )

    avg_pose = {
        "yaw": round(float(np.mean([p.get("yaw", 0.0) for p in poses])), 2) if poses else 0.0,
        "pitch": round(float(np.mean([p.get("pitch", 0.0) for p in poses])), 2) if poses else 0.0,
        "roll": round(float(np.mean([p.get("roll", 0.0) for p in poses])), 2) if poses else 0.0,
    }

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
    logger.info(
        f"Analyzed {len(req.frames)} stages [mode={req.mode}] ({engine_source}) in {elapsed_ms}ms | "
        f"PSPI={peak_pspi['normalizedPSPI']}/10 | modules={executed_modules}"
    )

    return {
        "engineSource": engine_source,
        "processingMs": elapsed_ms,
        "executedModules": executed_modules,
        "peakAUs": peak_aus,
        "stageAUs": stage_aus,
        "rawPSPI": peak_pspi["rawPSPI"],
        "normalizedPSPI": peak_pspi["normalizedPSPI"],
        "restingPSPI": resting_pspi["normalizedPSPI"],
        "movementReflexes": movement_reflexes,
        "asymmetry": asymmetry,
        "vibraMetrics": vibra_metrics,
        "skinMetrics": skin_metrics,
        "headPose": avg_pose,
    }


@app.get("/api/history")
async def get_history():
    init_history_db()
    with db_lock:
        conn = sqlite3.connect(DB_PATH)
        try:
            cur = conn.execute(
                "SELECT payload_json FROM scan_history ORDER BY timestamp DESC LIMIT 100"
            )
            rows = cur.fetchall()
        finally:
            conn.close()
    records: List[Dict[str, Any]] = []
    for (raw_json,) in rows:
        try:
            records.append(json.loads(raw_json))
        except Exception:
            continue
    return {"records": records}


@app.post("/api/history")
async def save_history_record(record: Dict[str, Any] = Body(...)):
    init_history_db()
    rec_id = str(record.get("id") or f"scan_{int(time.time() * 1000)}")
    ts = str(record.get("timestamp") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    patient = str(record.get("patientName") or "Anonymous Patient")
    record["id"] = rec_id
    payload_str = json.dumps(record, ensure_ascii=False)

    with db_lock:
        conn = sqlite3.connect(DB_PATH)
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO scan_history (id, timestamp, patient_name, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                (rec_id, ts, patient, payload_str),
            )
            conn.commit()
        finally:
            conn.close()
    return {"status": "saved", "id": rec_id}


@app.delete("/api/history/{record_id}")
async def delete_history_record(record_id: str):
    init_history_db()
    with db_lock:
        conn = sqlite3.connect(DB_PATH)
        try:
            conn.execute("DELETE FROM scan_history WHERE id = ?", (record_id,))
            conn.execute("DELETE FROM scan_sessions WHERE id = ?", (record_id,))
            conn.commit()
        finally:
            conn.close()
    return {"status": "deleted", "id": record_id}


@app.delete("/api/history")
async def clear_all_history():
    init_history_db()
    with db_lock:
        conn = sqlite3.connect(DB_PATH)
        try:
            conn.execute("DELETE FROM scan_history")
            conn.execute("DELETE FROM scan_sessions")
            conn.commit()
        finally:
            conn.close()
    return {"status": "cleared"}


class AIDiagnosisRequest(BaseModel):
    mode: str = Field("diagnose", description="verify | diagnose")
    apiKey: str = Field(..., min_length=1)
    preferredProvider: Optional[str] = None
    preferredModel: Optional[str] = None
    lang: str = Field("uz", description="uz | ru | en")
    prompt: Optional[str] = None
    systemPrompt: Optional[str] = None


GEMINI_FALLBACK_CASCADE = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-2.5-pro",
    "gemma-3-27b-it",
]

OPENAI_COMPAT_PROVIDERS: Dict[str, Dict[str, Any]] = {
    "groq": {
        "label": "Groq",
        "models_url": "https://api.groq.com/openai/v1/models",
        "chat_url": "https://api.groq.com/openai/v1/chat/completions",
        "fallback": [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "gemma2-9b-it",
            "mixtral-8x7b-32768",
        ],
    },
    "openrouter": {
        "label": "OpenRouter",
        "models_url": "https://openrouter.ai/api/v1/models",
        "chat_url": "https://openrouter.ai/api/v1/chat/completions",
        "fallback": [
            "google/gemini-2.0-flash-exp:free",
            "meta-llama/llama-3.3-70b-instruct:free",
            "deepseek/deepseek-chat-v3-0324:free",
            "qwen/qwen-2.5-72b-instruct:free",
            "mistralai/mistral-small-3.1-24b-instruct:free",
        ],
    },
    "openai": {
        "label": "OpenAI",
        "models_url": "https://api.openai.com/v1/models",
        "chat_url": "https://api.openai.com/v1/chat/completions",
        "fallback": ["gpt-4o-mini", "gpt-4.1-mini", "gpt-4o"],
    },
    "deepseek": {
        "label": "DeepSeek",
        "models_url": "https://api.deepseek.com/models",
        "chat_url": "https://api.deepseek.com/chat/completions",
        "fallback": ["deepseek-chat", "deepseek-reasoner"],
    },
    "mistral": {
        "label": "Mistral",
        "models_url": "https://api.mistral.ai/v1/models",
        "chat_url": "https://api.mistral.ai/v1/chat/completions",
        "fallback": ["mistral-small-latest", "open-mistral-nemo", "mistral-large-latest"],
    },
    "xai": {
        "label": "xAI Grok",
        "models_url": "https://api.x.ai/v1/models",
        "chat_url": "https://api.x.ai/v1/chat/completions",
        "fallback": ["grok-2-latest", "grok-3-mini-beta"],
    },
    "cerebras": {
        "label": "Cerebras",
        "models_url": "https://api.cerebras.ai/v1/models",
        "chat_url": "https://api.cerebras.ai/v1/chat/completions",
        "fallback": ["llama3.1-8b", "llama-3.3-70b"],
    },
}


def _http_json(
    url: str,
    method: str = "GET",
    headers: Optional[Dict[str, str]] = None,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 12.0,
) -> Tuple[int, Any, str]:
    req_headers = {
        "User-Agent": "NeuroPain-AI/2.0",
        "Accept": "application/json",
    }
    if headers:
        req_headers.update(headers)
    body_bytes = None
    if payload is not None:
        req_headers.setdefault("Content-Type", "application/json")
        body_bytes = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(url, data=body_bytes, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
            except Exception:
                parsed = None
            return resp.status, parsed, raw
    except urllib.error.HTTPError as he:
        raw = ""
        try:
            raw = he.read().decode("utf-8", errors="replace")
        except Exception:
            raw = str(he)
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = None
        return he.code, parsed, raw
    except Exception as exc:
        return 0, None, str(exc)


def _extract_error_msg(parsed: Any, raw: str) -> str:
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])[:240]
        if isinstance(err, str):
            return err[:240]
        if parsed.get("message"):
            return str(parsed["message"])[:240]
    return (raw or "Connection error")[:220]


def _rank_gemini_model(model_id: str) -> Tuple[int, str]:
    m = model_id.lower()
    if "flash-lite" in m:
        return (0, m)
    if "flash" in m and "thinking" not in m and "preview-tts" not in m:
        return (1, m)
    if m.startswith("gemma-"):
        return (2, m)
    if "pro" in m:
        return (3, m)
    return (4, m)


def _discover_gemini_models(api_key: str) -> List[str]:
    q_key = urllib.parse.quote(api_key, safe="")
    status, data, _ = _http_json(
        f"https://generativelanguage.googleapis.com/v1beta/models?key={q_key}",
        headers={"x-goog-api-key": api_key},
        timeout=8.0,
    )
    if status != 200 or not isinstance(data, dict):
        status, data, _ = _http_json(
            "https://generativelanguage.googleapis.com/v1beta/models",
            headers={"x-goog-api-key": api_key},
            timeout=8.0,
        )

    discovered: List[str] = []
    if status == 200 and isinstance(data, dict):
        skip_re = re.compile(
            r"(embedding|imagen|veo|tts|audio|aqa|bisheng|robotics|computer-use|image-generation|learnlm)",
            re.IGNORECASE,
        )
        for item in data.get("models", []):
            if not isinstance(item, dict):
                continue
            methods = item.get("supportedGenerationMethods") or []
            if "generateContent" not in methods:
                continue
            name = str(item.get("name") or "").replace("models/", "").strip()
            if not name or skip_re.search(name):
                continue
            discovered.append(name)

    discovered.sort(key=_rank_gemini_model)
    ordered: List[str] = []
    seen = set()
    for m in [*discovered, *GEMINI_FALLBACK_CASCADE]:
        if m and m not in seen:
            seen.add(m)
            ordered.append(m)
    return ordered


def _call_gemini_or_vertex(
    api_key: str,
    model: str,
    prompt: str,
    system_prompt: Optional[str],
    is_verify: bool,
    use_vertex_express: bool = False,
) -> Tuple[bool, str, int, str]:
    q_key = urllib.parse.quote(api_key, safe="")
    q_model = urllib.parse.quote(model, safe="")
    if use_vertex_express:
        url = f"https://aiplatform.googleapis.com/v1/publishers/google/models/{q_model}:generateContent?key={q_key}"
        headers: Dict[str, str] = {}
    else:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{q_model}:generateContent?key={q_key}"
        headers = {"x-goog-api-key": api_key}

    full_text = f"{system_prompt}\n\n{prompt}" if (system_prompt and not is_verify) else prompt
    payload = {
        "contents": [{"role": "user", "parts": [{"text": full_text}]}],
        "generationConfig": {
            "temperature": 0.0 if is_verify else 0.3,
            "maxOutputTokens": 24 if is_verify else 3000,
        },
    }
    status, data, raw = _http_json(
        url,
        method="POST",
        headers=headers,
        payload=payload,
        timeout=9.0 if is_verify else 28.0,
    )
    if status != 200 or not isinstance(data, dict):
        return False, "", status, _extract_error_msg(data, raw)

    candidates = data.get("candidates") or []
    if not candidates:
        return False, "", 422, _extract_error_msg(data, raw)
    parts = (candidates[0].get("content") or {}).get("parts") or []
    non_thought = [
        str(p.get("text"))
        for p in parts
        if isinstance(p, dict) and not p.get("thought") and isinstance(p.get("text"), str)
    ]
    all_txt = [
        str(p.get("text"))
        for p in parts
        if isinstance(p, dict) and isinstance(p.get("text"), str)
    ]
    out = "\n".join(non_thought).strip() or "\n".join(all_txt).strip()
    if not out:
        return False, "", 422, "Empty model response"
    return True, out, 200, ""


def _call_anthropic(
    api_key: str,
    model: str,
    prompt: str,
    system_prompt: Optional[str],
    is_verify: bool,
) -> Tuple[bool, str, int, str]:
    payload: Dict[str, Any] = {
        "model": model,
        "max_tokens": 16 if is_verify else 1600,
        "temperature": 0.0 if is_verify else 0.3,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system_prompt and not is_verify:
        payload["system"] = system_prompt

    status, data, raw = _http_json(
        "https://api.anthropic.com/v1/messages",
        method="POST",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
        payload=payload,
        timeout=9.0 if is_verify else 28.0,
    )
    if status != 200 or not isinstance(data, dict):
        return False, "", status, _extract_error_msg(data, raw)

    blocks = data.get("content") or []
    texts = [
        str(b.get("text", ""))
        for b in blocks
        if isinstance(b, dict) and b.get("type") in (None, "text")
    ]
    out = "\n".join(texts).strip()
    if not out:
        return False, "", 422, "Empty Anthropic response"
    return True, out, 200, ""


def _discover_openai_compat_models(prov_key: str, api_key: str) -> Tuple[int, List[str]]:
    cfg = OPENAI_COMPAT_PROVIDERS[prov_key]
    headers = {"Authorization": f"Bearer {api_key}"}
    if prov_key == "openrouter":
        headers["HTTP-Referer"] = "http://localhost:3000"
        headers["X-Title"] = "NeuroPain AI"

    status, data, _ = _http_json(cfg["models_url"], headers=headers, timeout=8.0)
    discovered: List[str] = []
    skip_re = re.compile(
        r"(whisper|tts|audio|embed|moderation|dall-e|guard|vision-preview|realtime|transcribe|rerank)",
        re.IGNORECASE,
    )

    if status == 200 and isinstance(data, dict):
        items = data.get("data") or []
        if prov_key == "openrouter":
            free_models: List[str] = []
            paid_models: List[str] = []
            for m in items:
                if not isinstance(m, dict):
                    continue
                mid = str(m.get("id") or "").strip()
                if not mid or skip_re.search(mid):
                    continue
                pricing = m.get("pricing") or {}
                is_free = mid.endswith(":free") or (
                    str(pricing.get("prompt", "")) in ("0", "0.0")
                    and str(pricing.get("completion", "")) in ("0", "0.0")
                )
                if is_free:
                    free_models.append(mid)
                else:
                    paid_models.append(mid)
            discovered = [*cfg["fallback"], *free_models, "openai/gpt-4o-mini", *paid_models[:8]]
        elif prov_key == "openai":
            chat_ids = [
                str(m.get("id") or "")
                for m in items
                if isinstance(m, dict)
                and not skip_re.search(str(m.get("id") or ""))
                and re.match(r"^(gpt-(4o|4\.1|4\.5|5|4-turbo)|o[1-9]|chatgpt-4o)", str(m.get("id") or ""))
            ]
            discovered = [*cfg["fallback"], *chat_ids]
        else:
            chat_ids = [
                str(m.get("id") or "")
                for m in items
                if isinstance(m, dict)
                and str(m.get("id") or "")
                and not skip_re.search(str(m.get("id") or ""))
            ]
            discovered = [*cfg["fallback"], *chat_ids]
    else:
        discovered = list(cfg["fallback"])

    unique_ordered: List[str] = []
    seen = set()
    for mid in discovered:
        if mid and mid not in seen:
            seen.add(mid)
            unique_ordered.append(mid)
    return status, unique_ordered


def _call_openai_compat(
    prov_key: str,
    api_key: str,
    model: str,
    prompt: str,
    system_prompt: Optional[str],
    is_verify: bool,
) -> Tuple[bool, str, int, str]:
    cfg = OPENAI_COMPAT_PROVIDERS[prov_key]
    headers = {"Authorization": f"Bearer {api_key}"}
    if prov_key == "openrouter":
        headers["HTTP-Referer"] = "http://localhost:3000"
        headers["X-Title"] = "NeuroPain AI"

    messages: List[Dict[str, str]] = []
    if system_prompt and not is_verify and not model.startswith("o1") and not model.startswith("o3"):
        messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
    elif system_prompt and not is_verify:
        messages.append({"role": "user", "content": f"{system_prompt}\n\n{prompt}"})
    else:
        messages.append({"role": "user", "content": prompt})

    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if model.startswith("o1") or model.startswith("o3"):
        payload["max_completion_tokens"] = 32 if is_verify else 2000
    else:
        payload["max_tokens"] = 16 if is_verify else 1600
        payload["temperature"] = 0.0 if is_verify else 0.3

    status, data, raw = _http_json(
        cfg["chat_url"],
        method="POST",
        headers=headers,
        payload=payload,
        timeout=9.0 if is_verify else 28.0,
    )
    if status != 200 or not isinstance(data, dict):
        return False, "", status, _extract_error_msg(data, raw)

    choices = data.get("choices") or []
    if not choices:
        return False, "", 422, "Empty completion choices"
    msg = (choices[0].get("message") or {}).get("content")
    if isinstance(msg, list):
        out = "\n".join(str(b.get("text", "")) for b in msg if isinstance(b, dict)).strip()
    else:
        out = str(msg or "").strip()
    if not out:
        return False, "", 422, "Empty completion message"
    return True, out, 200, ""


def _provider_probe_order(api_key: str, preferred_provider: Optional[str]) -> List[str]:
    k = api_key.strip()
    if k.startswith("sk-ant-"):
        order = ["anthropic"]
    elif k.startswith("gsk_"):
        order = ["groq"]
    elif k.startswith("sk-or-"):
        order = ["openrouter"]
    elif k.startswith("xai-"):
        order = ["xai"]
    elif k.startswith("csk-"):
        order = ["cerebras"]
    elif k.startswith("AIza"):
        order = ["gemini"]
    elif k.startswith("AQ.") or k.startswith("AQ"):
        order = ["vertex_express", "gemini"]
    elif k.startswith("sk-"):
        order = ["openai", "deepseek", "openrouter"]
    else:
        order = [
            "gemini",
            "vertex_express",
            "openai",
            "groq",
            "openrouter",
            "deepseek",
            "mistral",
            "anthropic",
            "xai",
            "cerebras",
        ]

    if preferred_provider and preferred_provider in order:
        order = [preferred_provider, *[p for p in order if p != preferred_provider]]
    return order


def _execute_universal_ai_sync(req: AIDiagnosisRequest) -> Dict[str, Any]:
    t0 = time.perf_counter()
    api_key = req.apiKey.strip().strip('"').strip("'")
    is_verify = req.mode == "verify"
    prompt = "Reply OK." if is_verify else (req.prompt or "Reply OK.")
    sys_prompt = None if is_verify else req.systemPrompt

    probe_order = _provider_probe_order(api_key, req.preferredProvider)
    last_error = "Unable to authenticate API key with any supported AI provider."

    for prov in probe_order:
        if prov == "anthropic":
            candidates = [
                "claude-3-5-haiku-latest",
                "claude-3-5-sonnet-latest",
                "claude-3-haiku-20240307",
            ]
            if req.preferredProvider == "anthropic" and req.preferredModel:
                candidates = [
                    req.preferredModel,
                    *[m for m in candidates if m != req.preferredModel],
                ]
            for model in candidates:
                ok, text, status, err_msg = _call_anthropic(
                    api_key, model, prompt, sys_prompt, is_verify
                )
                if ok:
                    return {
                        "ok": True,
                        "provider": "anthropic",
                        "providerLabel": "Anthropic Claude",
                        "modelUsed": model,
                        "discoveredCount": len(candidates),
                        "text": text,
                        "latencyMs": round((time.perf_counter() - t0) * 1000),
                    }
                last_error = f"Anthropic ({status}): {err_msg}"
                if status in (401, 403):
                    break

        elif prov in ("gemini", "vertex_express"):
            use_vertex = prov == "vertex_express"
            candidates = (
                list(GEMINI_FALLBACK_CASCADE)
                if use_vertex
                else _discover_gemini_models(api_key)
            )
            if req.preferredProvider == prov and req.preferredModel:
                candidates = [
                    req.preferredModel,
                    *[m for m in candidates if m != req.preferredModel],
                ]
            max_tries = 10 if is_verify else 12
            for model in candidates[:max_tries]:
                ok, text, status, err_msg = _call_gemini_or_vertex(
                    api_key,
                    model,
                    prompt,
                    sys_prompt,
                    is_verify,
                    use_vertex_express=use_vertex,
                )
                if ok:
                    return {
                        "ok": True,
                        "provider": prov,
                        "providerLabel": "Google Vertex AI" if use_vertex else "Google Gemini",
                        "modelUsed": model,
                        "discoveredCount": len(candidates),
                        "text": text,
                        "latencyMs": round((time.perf_counter() - t0) * 1000),
                    }
                last_error = f"{'Vertex' if use_vertex else 'Gemini'} ({status}): {err_msg}"
                err_low = err_msg.lower()
                if status in (400, 401, 403) and (
                    "api_key_invalid" in err_low
                    or "api key not valid" in err_low
                    or "unauthenticated" in err_low
                    or "invalid authentication" in err_low
                ):
                    break

        elif prov in OPENAI_COMPAT_PROVIDERS:
            list_status, candidates = _discover_openai_compat_models(prov, api_key)
            if list_status in (401, 403) and len(probe_order) > 1:
                last_error = f"{OPENAI_COMPAT_PROVIDERS[prov]['label']} ({list_status}): Invalid key"
                continue

            if req.preferredProvider == prov and req.preferredModel:
                candidates = [
                    req.preferredModel,
                    *[m for m in candidates if m != req.preferredModel],
                ]
            max_tries = 8 if is_verify else 10
            for model in candidates[:max_tries]:
                ok, text, status, err_msg = _call_openai_compat(
                    prov, api_key, model, prompt, sys_prompt, is_verify
                )
                if ok:
                    return {
                        "ok": True,
                        "provider": prov,
                        "providerLabel": OPENAI_COMPAT_PROVIDERS[prov]["label"],
                        "modelUsed": model,
                        "discoveredCount": len(candidates),
                        "text": text,
                        "latencyMs": round((time.perf_counter() - t0) * 1000),
                    }
                last_error = f"{OPENAI_COMPAT_PROVIDERS[prov]['label']} ({status}): {err_msg}"
                if status in (401, 403):
                    break

    return {
        "ok": False,
        "errorReason": last_error,
        "latencyMs": round((time.perf_counter() - t0) * 1000),
    }


@app.post("/api/ai-diagnosis")
async def ai_diagnosis_endpoint(req: AIDiagnosisRequest):
    return await asyncio.to_thread(_execute_universal_ai_sync, req)


# ==============================================================================
# WIRELESS MOBILE HD CAMERA BRIDGE (LAN IP Discovery + WebRTC/Frame Relay WS)
# ==============================================================================
def _detect_lan_ipv4() -> str:
    """Discover primary non-loopback LAN IPv4 address for Smartphone QR pairing."""
    candidates: List[str] = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.2)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith("127."):
            return ip
    except Exception:
        pass

    try:
        hostname = socket.gethostname()
        _, _, ips = socket.gethostbyname_ex(hostname)
        for ip in ips:
            if ip and not ip.startswith("127."):
                candidates.append(ip)
    except Exception:
        pass

    try:
        import subprocess

        out = subprocess.check_output(["hostname", "-I"], timeout=1.0, text=True).strip()
        for tok in out.split():
            if "." in tok and not tok.startswith("127.") and not tok.startswith("172.17."):
                return tok
            if "." in tok and not tok.startswith("127."):
                candidates.append(tok)
    except Exception:
        pass

    return candidates[0] if candidates else "127.0.0.1"


@app.get("/api/network-info")
async def get_network_info():
    return {
        "lanIp": _detect_lan_ipv4(),
        "wsPort": 8000,
        "httpsPort": 8443,
        "frontendPort": 3000,
    }


# Ultra-fast (<5 KB) Zero-Bundle Standalone Mobile HD Camera Page (served over HTTPS :8443 so getUserMedia works on LAN in <0.4s!)
FAST_MOBILE_CAM_HTML = """<!DOCTYPE html>
<html lang="uz">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no"/>
<title>NeuroPain AI • HD Telefon Kamerasi</title>
<style>
*{box-sizing:border-box;margin:0;padding:0;font-family:system-ui,-apple-system,sans-serif}
body{background:#020617;color:#f8fafc;min-height:100dvh;display:flex;flex-direction:column;justify-content:space-between;padding:12px;gap:10px}
.bar{display:flex;align-items:center;justify-content:space-between;background:#0f172a;border:1px solid #1e293b;border-radius:14px;padding:10px 14px}
.title{font-size:13px;font-weight:800}.sub{font-size:11px;color:#38bdf8;font-family:monospace;margin-top:2px}
.pill{font-size:11px;font-weight:800;padding:4px 10px;border-radius:99px;background:rgba(245,158,11,.2);color:#fcd34d}
.pill.ok{background:rgba(16,185,129,.22);color:#6ee7b7}
.view{position:relative;flex:1;background:#000;border:1px solid #1e293b;border-radius:16px;overflow:hidden;display:flex;align-items:center;justify-content:center;min-height:58dvh}
video{width:100%;height:100%;max-height:72dvh;object-fit:cover}
video.mirror{transform:scaleX(-1)}
.err{position:absolute;inset:16px;margin:auto;max-height:fit-content;background:rgba(15,23,42,.95);border:1px solid rgba(245,158,11,.5);border-radius:16px;padding:16px;text-align:center;font-size:12px;line-height:1.45}
.btns{display:grid;grid-template-columns:1fr 1fr;gap:10px}
button,.fbtn{border:none;border-radius:12px;padding:13px 10px;font-size:12px;font-weight:800;cursor:pointer;text-align:center;color:#fff}
.b1{background:#0f172a;border:1px solid rgba(56,189,248,.45);color:#7dd3fc}
.b2,.fbtn{background:linear-gradient(90deg,#0284c7,#0d9488);display:inline-block}
</style>
</head>
<body>
<div class="bar">
  <div>
    <div class="title">NeuroPain AI • HD Kamera</div>
    <div class="sub" id="metaTxt">Ulanyapti...</div>
  </div>
  <span class="pill" id="stPill">Kutilmoqda</span>
</div>
<div class="view">
  <video id="vid" playsinline autoplay muted class="mirror"></video>
  <div class="err" id="errBox" style="display:none">
    <div id="errMsg" style="color:#fde68a;font-weight:700;margin-bottom:10px"></div>
    <label class="fbtn">Kamera orqali uzatish<input type="file" accept="video/*" capture="user" id="fileInp" style="display:none"/></label>
  </div>
</div>
<div class="btns">
  <button class="b1" id="flipBtn" type="button">Old / Orqa kamera</button>
  <button class="b2" id="retryBtn" type="button">Kamerani yangilash</button>
</div>
<script>
(function(){
  const params = new URLSearchParams(location.search);
  const session = params.get('session') || 'default';
  const vid = document.getElementById('vid');
  const stPill = document.getElementById('stPill');
  const metaTxt = document.getElementById('metaTxt');
  const errBox = document.getElementById('errBox');
  const errMsg = document.getElementById('errMsg');
  let facing = 'user', stream = null, ws = null, pc = null, rtcReady = false, enc = false;
  const cvs = document.createElement('canvas');
  metaTxt.textContent = 'Session: ' + session;

  function connectWs(){
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const port = location.protocol === 'https:' ? (location.port || '8443') : '8000';
    ws = new WebSocket(proto + '//' + location.hostname + ':' + port + '/ws/camera/' + encodeURIComponent(session) + '?role=mobile');
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => {
      stPill.textContent = 'Ulandi (HD)';
      stPill.className = 'pill ok';
      if (stream) negotiateRtc();
    };
    ws.onclose = () => {
      stPill.textContent = 'Qayta ulanmoqda...';
      stPill.className = 'pill';
      rtcReady = false;
      setTimeout(connectWs, 1200);
    };
    ws.onmessage = async (ev) => {
      if (typeof ev.data !== 'string') return;
      try {
        const m = JSON.parse(ev.data);
        if (m.type === 'peer_status') {
          stPill.textContent = m.desktopConnected ? 'Kompyuter ulandi' : 'Server ulandi';
          stPill.className = 'pill ok';
          if (m.desktopConnected && stream) { rtcReady = false; negotiateRtc(); }
        } else if (m.type === 'webrtc_track_ready') {
          rtcReady = true;
        } else if (m.type === 'answer' && m.sdp && pc) {
          await pc.setRemoteDescription(new RTCSessionDescription(m.sdp));
        } else if (m.type === 'ice-candidate' && m.candidate && pc) {
          await pc.addIceCandidate(new RTCIceCandidate(m.candidate));
        } else if (m.type === 'switch_lens') {
          facing = facing === 'user' ? 'environment' : 'user';
          startCam();
        }
      } catch(e){}
    };
  }

  async function negotiateRtc(){
    try {
      if (pc) pc.close();
      pc = new RTCPeerConnection({ iceServers: [{ urls: 'stun:stun.l.google.com:19302' }] });
      stream.getVideoTracks().forEach(t => pc.addTrack(t, stream));
      pc.onicecandidate = e => {
        if (e.candidate && ws && ws.readyState === 1) ws.send(JSON.stringify({ type: 'ice-candidate', candidate: e.candidate }));
      };
      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: 'offer', sdp: pc.localDescription }));
    } catch(e){}
  }

  async function startCam(){
    errBox.style.display = 'none';
    vid.className = facing === 'user' ? 'mirror' : '';
    try {
      if (stream) stream.getTracks().forEach(t => t.stop());
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error('Brauzer kamera ruxsatini HTTPS rejimida talab qiladi.');
      }
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: facing }, width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false
      });
      vid.srcObject = stream;
      await vid.play();
      const vw = vid.videoWidth || 1280, vh = vid.videoHeight || 720;
      metaTxt.textContent = 'Session: ' + session + ' • ' + vw + 'x' + vh;
      if (ws && ws.readyState === 1) {
        ws.send(JSON.stringify({ type: 'camera_meta', width: vw, height: vh, facingMode: facing }));
        negotiateRtc();
      }
    } catch(err) {
      errMsg.textContent = err.message || 'Kamera ruxsati berilmadi.';
      errBox.style.display = 'block';
    }
  }

  setInterval(() => {
    if (enc || !ws || ws.readyState !== 1 || ws.bufferedAmount > 256000 || !vid.videoWidth) return;
    if (rtcReady && pc && (pc.iceConnectionState === 'connected' || pc.iceConnectionState === 'completed')) return;
    const sc = Math.min(1, 960 / Math.max(vid.videoWidth, vid.videoHeight));
    const w = Math.round(vid.videoWidth * sc), h = Math.round(vid.videoHeight * sc);
    if (cvs.width !== w || cvs.height !== h) { cvs.width = w; cvs.height = h; }
    cvs.getContext('2d').drawImage(vid, 0, 0, w, h);
    enc = true;
    cvs.toBlob(b => {
      if (b && ws && ws.readyState === 1) {
        b.arrayBuffer().then(buf => ws.send(buf)).catch(()=>{}).finally(()=>{ enc = false; });
      } else enc = false;
    }, 'image/jpeg', 0.76);
  }, 42);

  document.getElementById('flipBtn').onclick = () => { facing = facing === 'user' ? 'environment' : 'user'; startCam(); };
  document.getElementById('retryBtn').onclick = () => startCam();
  document.getElementById('fileInp').onchange = e => {
    const f = e.target.files && e.target.files[0];
    if (!f) return;
    vid.srcObject = null; vid.src = URL.createObjectURL(f); vid.loop = true;
    vid.play().then(() => { errBox.style.display = 'none'; });
  };

  connectWs();
  startCam();
})();
</script>
</body>
</html>"""


_https_bridge_started = False
_https_bridge_ready = False
_active_tunnel_base_url: Optional[str] = None
_tunnel_proc: Optional[ Any ] = None


def _ensure_local_tls_cert(lan_ip: str) -> Optional[Tuple[str, str]]:
    import shutil
    import subprocess

    cert_dir = "/tmp/neuropain_tls"
    os.makedirs(cert_dir, exist_ok=True)
    cert_path = os.path.join(cert_dir, f"cert_{lan_ip.replace('.', '_')}.pem")
    key_path = os.path.join(cert_dir, f"key_{lan_ip.replace('.', '_')}.pem")
    if os.path.exists(cert_path) and os.path.exists(key_path):
        return cert_path, key_path

    openssl_bin = shutil.which("openssl")
    if not openssl_bin:
        return None
    try:
        subprocess.run(
            [
                openssl_bin,
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-days",
                "365",
                "-keyout",
                key_path,
                "-out",
                cert_path,
                "-subj",
                f"/CN={lan_ip}",
                "-addext",
                f"subjectAltName=IP:{lan_ip},IP:127.0.0.1,DNS:localhost",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=4.0,
        )
        return cert_path, key_path
    except Exception as exc:
        logger.warning(f"Local TLS cert generation skipped: {exc}")
        return None


async def _ensure_https_mobile_server(lan_ip: str) -> bool:
    global _https_bridge_started, _https_bridge_ready
    if _https_bridge_ready:
        return True
    if _https_bridge_started:
        return _https_bridge_ready

    _https_bridge_started = True
    pair = _ensure_local_tls_cert(lan_ip)
    if not pair:
        return False

    cert_path, key_path = pair
    try:
        import uvicorn

        cfg = uvicorn.Config(
            app,
            host="0.0.0.0",
            port=8443,
            ssl_certfile=cert_path,
            ssl_keyfile=key_path,
            log_level="warning",
        )
        srv = uvicorn.Server(cfg)
        asyncio.create_task(srv.serve())
        await asyncio.sleep(0.15)
        _https_bridge_ready = True
        logger.info(f"HTTPS Mobile Camera Bridge active on https://{lan_ip}:8443/mobile-cam")
        return True
    except Exception as exc:
        logger.warning(f"HTTPS :8443 server failed to start: {exc}")
        return False


def _try_spawn_cloudflared_tunnel() -> Optional[str]:
    global _active_tunnel_base_url, _tunnel_proc
    if _active_tunnel_base_url:
        return _active_tunnel_base_url

    import shutil
    import subprocess

    cf_bin = shutil.which("cloudflared")
    if not cf_bin:
        return None
    if _tunnel_proc is None:
        try:
            _tunnel_proc = subprocess.Popen(
                [cf_bin, "tunnel", "--url", "http://localhost:3000", "--no-autoupdate"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )

            def _watch_cf() -> None:
                global _active_tunnel_base_url
                if not _tunnel_proc or not _tunnel_proc.stdout:
                    return
                for line in _tunnel_proc.stdout:
                    m = re.search(r"(https://[a-zA-Z0-9-]+\.trycloudflare\.com)", line)
                    if m:
                        _active_tunnel_base_url = m.group(1)
                        break

            threading.Thread(target=_watch_cf, daemon=True).start()
        except Exception:
            _tunnel_proc = None
    return _active_tunnel_base_url


@app.get("/mobile-cam")
async def serve_fast_https_mobile_cam():
    from fastapi.responses import HTMLResponse

    return HTMLResponse(content=FAST_MOBILE_CAM_HTML, status_code=200)


@app.get("/api/mobile-url")
async def get_mobile_camera_url(session: str = "default"):
    lan_ip = _detect_lan_ipv4()
    clean_session = re.sub(r"[^a-zA-Z0-9_-]", "", session)[:48] or "default"
    tls_ok = await _ensure_https_mobile_server(lan_ip)
    tunnel_base = _try_spawn_cloudflared_tunnel()

    https_cam_url = (
        f"https://{lan_ip}:8443/mobile-cam?session={clean_session}" if tls_ok else None
    )
    http_cam_url = f"http://{lan_ip}:3000/mobile-cam?session={clean_session}"
    tunnel_cam_url = (
        f"{tunnel_base}/mobile-cam?session={clean_session}" if tunnel_base else None
    )
    recommended = tunnel_cam_url or https_cam_url or http_cam_url

    return {
        "lanIp": lan_ip,
        "tlsReady": tls_ok,
        "httpsPort": 8443,
        "frontendPort": 3000,
        "httpsCamUrl": https_cam_url,
        "httpCamUrl": http_cam_url,
        "tunnelUrl": tunnel_cam_url,
        "recommendedUrl": recommended,
    }


class MobileCameraRoom:
    def __init__(self) -> None:
        self.desktops: Set[WebSocket] = set()
        self.mobiles: Set[WebSocket] = set()
        self.mobile_meta: Dict[str, Any] = {}


camera_rooms: Dict[str, MobileCameraRoom] = {}


async def _broadcast_peer_status(room: MobileCameraRoom) -> None:
    payload = json.dumps(
        {
            "type": "peer_status",
            "mobileConnected": len(room.mobiles) > 0,
            "desktopConnected": len(room.desktops) > 0,
            "meta": room.mobile_meta,
        }
    )
    for ws in list(room.desktops) + list(room.mobiles):
        try:
            await ws.send_text(payload)
        except Exception:
            pass


@app.websocket("/ws/camera/{session_id}")
async def mobile_camera_bridge_ws(websocket: WebSocket, session_id: str, role: str = "desktop"):
    await websocket.accept()
    clean_session = re.sub(r"[^a-zA-Z0-9_-]", "", session_id)[:48] or "default"
    room = camera_rooms.setdefault(clean_session, MobileCameraRoom())
    is_mobile = role.lower() == "mobile"

    if is_mobile:
        room.mobiles.add(websocket)
    else:
        room.desktops.add(websocket)

    logger.info(f"MobileCameraBridge [{clean_session}] connected: role={role}")
    await _broadcast_peer_status(room)

    try:
        while True:
            msg = await websocket.receive()
            msg_type = msg.get("type")
            if msg_type == "websocket.disconnect":
                break

            # Fast binary JPEG HD frame relay (Mobile -> Desktop)
            raw_bytes = msg.get("bytes")
            if raw_bytes is not None:
                if is_mobile and room.desktops:
                    dead: List[WebSocket] = []
                    for d_ws in list(room.desktops):
                        try:
                            await d_ws.send_bytes(raw_bytes)
                        except Exception:
                            dead.append(d_ws)
                    for d_ws in dead:
                        room.desktops.discard(d_ws)
                continue

            # WebRTC signaling (offer / answer / ice-candidate) & control JSON relay
            raw_text = msg.get("text")
            if raw_text:
                try:
                    parsed = json.loads(raw_text)
                    if is_mobile and parsed.get("type") == "camera_meta":
                        room.mobile_meta = {
                            "width": parsed.get("width", 1920),
                            "height": parsed.get("height", 1080),
                            "facingMode": parsed.get("facingMode", "user"),
                        }
                        await _broadcast_peer_status(room)
                        continue
                except Exception:
                    pass

                targets = room.desktops if is_mobile else room.mobiles
                dead_t: List[WebSocket] = []
                for t_ws in list(targets):
                    try:
                        await t_ws.send_text(raw_text)
                    except Exception:
                        dead_t.append(t_ws)
                for t_ws in dead_t:
                    targets.discard(t_ws)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.warning(f"MobileCameraBridge [{clean_session}] closed: {exc}")
    finally:
        room.mobiles.discard(websocket)
        room.desktops.discard(websocket)
        if not room.mobiles:
            room.mobile_meta = {}
        await _broadcast_peer_status(room)
        if not room.mobiles and not room.desktops:
            camera_rooms.pop(clean_session, None)


# ---------------------------------------------------------------------------
# Hybrid 3D Face Reconstruction (3DDFA_V2 ONNX) & 0°-90° Profile Tracking (6DRepNet ONNX)
# ---------------------------------------------------------------------------


class Face3DCalibrateRequest(BaseModel):
    frames: List[str] = Field(..., min_length=1, max_length=6)


@app.get("/api/face3d/status")
async def face3d_status():
    return face3d_engine.status()


@app.post("/api/face3d/calibrate")
async def face3d_calibrate_http(req: Face3DCalibrateRequest):
    return await asyncio.to_thread(face3d_engine.calibrate_multiview, req.frames)


@app.websocket("/ws/face3d")
async def face3d_hybrid_ws(websocket: WebSocket):
    """Real-time WebSocket for 3DDFA_V2 multi-view calibration and 35°-90° profile tracking."""
    await websocket.accept()
    logger.info("Face3D Hybrid WebSocket connected (/ws/face3d).")
    try:
        while True:
            raw_text = await websocket.receive_text()
            try:
                payload = json.loads(raw_text)
            except Exception:
                await websocket.send_text(json.dumps({"ok": False, "error": "Invalid JSON"}))
                continue

            mode = str(payload.get("mode", "")).strip().lower()
            if mode == "ping":
                st = await asyncio.to_thread(face3d_engine.ensure_loaded)
                await websocket.send_text(
                    json.dumps({"mode": "pong", "ok": True, "status": st})
                )
            elif mode == "calibrate":
                frames = payload.get("frames") or []
                if not isinstance(frames, list) or not frames:
                    await websocket.send_text(
                        json.dumps({"mode": "calibrate", "ok": False, "error": "No keyframes provided"})
                    )
                    continue
                res = await asyncio.to_thread(face3d_engine.calibrate_multiview, frames)
                await websocket.send_text(json.dumps(res))
            elif mode == "track_profile":
                img_b64 = str(payload.get("imageBase64") or payload.get("image") or "")
                force_6d = bool(payload.get("force6dRepNet", False))
                res = await asyncio.to_thread(face3d_engine.track_profile, img_b64, force_6d)
                await websocket.send_text(json.dumps(res))
            else:
                await websocket.send_text(
                    json.dumps({"ok": False, "error": f"Unsupported mode: {mode}"})
                )
    except WebSocketDisconnect:
        logger.info("Face3D Hybrid WebSocket disconnected.")
    except Exception as exc:
        logger.warning(f"Face3D Hybrid WebSocket error: {exc}")


# ---------------------------------------------------------------------------
# Depth Anything V2 (Small, ONNX) + OpenCV Sobel Tangent-Space Normal Map
# ---------------------------------------------------------------------------


class DepthEstimateRequest(BaseModel):
    imageBase64: str
    landmarks: Optional[List[Dict[str, float]]] = None
    normalStrength: float = Field(5.5, ge=1.0, le=12.0)
    saveSessionId: Optional[str] = None


@app.get("/api/depth/status")
async def depth_status():
    return depth_service.status()


@app.post("/api/depth/estimate")
async def depth_estimate_http(req: DepthEstimateRequest):
    return await asyncio.to_thread(
        depth_service.estimate_from_base64,
        req.imageBase64,
        req.landmarks,
        req.normalStrength,
        req.saveSessionId,
    )


@app.websocket("/ws/depth")
async def depth_stream_ws(websocket: WebSocket):
    """Real-time WebSocket streaming Depth Anything V2 Small ONNX + Sobel Normal Map."""
    await websocket.accept()
    logger.info("Depth Anything V2 WebSocket connected (/ws/depth).")
    try:
        while True:
            raw_text = await websocket.receive_text()
            try:
                payload = json.loads(raw_text)
            except Exception:
                await websocket.send_text(json.dumps({"ok": False, "error": "Invalid JSON"}))
                continue
            if payload.get("mode") == "ping":
                st = await asyncio.to_thread(depth_service.ensure_loaded)
                await websocket.send_text(json.dumps({"mode": "pong", "ok": True, "status": st}))
                continue
            img_b64 = str(payload.get("imageBase64") or "")
            lms = payload.get("landmarks")
            strength = float(payload.get("normalStrength", 5.5))
            res = await asyncio.to_thread(depth_service.estimate_from_base64, img_b64, lms, strength, None)
            await websocket.send_text(json.dumps(res))
    except WebSocketDisconnect:
        logger.info("Depth Anything V2 WebSocket disconnected.")
    except Exception as exc:
        logger.warning(f"Depth Anything V2 WebSocket error: {exc}")


# ---------------------------------------------------------------------------
# ROS 2 5-Node Modular Architecture Bridge (`web_bridge_node` -> ws://localhost:8000/ws)
# ---------------------------------------------------------------------------


@app.get("/api/ros2/status")
async def ros2_graph_status():
    """Inspect all 5 decoupled ROS 2 nodes, active topics, RPC services, and CUDA/OpenMP C core."""
    return ros2_runtime.status()


@app.post("/api/ros2/service/{service_name:path}")
async def ros2_service_call(service_name: str, payload: Dict[str, Any] = Body(default_factory=dict)):
    """Invoke a ROS 2 history RPC service (`/history/query`)."""
    srv_path = "/" + service_name.lstrip("/")
    return await asyncio.to_thread(ros2_runtime.web_bridge_node.call_service, srv_path, payload)


@app.websocket("/ws")
async def ros2_web_bridge_ws(websocket: WebSocket):
    """Non-blocking bidirectional ROS 2 WebSocket bridge (`web_bridge_node`).

    Streams perception topics (`/camera/camera_info`, `/face/mesh_3d`, `/face/pose_90`,
    `/ear/metrics`, `/face/depth_normal`, `/face/skin_rgb`) and executes the `/history/query`
    RPC service concurrently without stalling frontend 3D WebGL rendering.
    """
    await websocket.accept()
    loop = asyncio.get_running_loop()
    cid, out_q = ros2_runtime.web_bridge_node.register_ws_client(loop)
    logger.info("ROS 2 web_bridge_node client connected (%s).", cid)

    async def _writer() -> None:
        try:
            while True:
                pkt = await out_q.get()
                if pkt is None:
                    break
                await websocket.send_text(json.dumps(pkt))
        except Exception:
            pass

    writer_task = asyncio.create_task(_writer())
    try:
        while True:
            raw_text = await websocket.receive_text()
            try:
                msg = json.loads(raw_text)
            except Exception:
                await websocket.send_text(json.dumps({"type": "error", "error": "Invalid JSON"}))
                continue

            try:
                reply = await asyncio.to_thread(
                    ros2_runtime.web_bridge_node.handle_ws_inbound,
                    cid,
                    msg,
                    ros2_runtime.status,
                )
            except Exception as svc_exc:
                logger.warning("ROS 2 web_bridge_node message error (%s): %s", cid, svc_exc)
                reply = {
                    "type": "error",
                    "requestId": msg.get("requestId"),
                    "error": str(svc_exc),
                }
            if reply is not None:
                await websocket.send_text(json.dumps(reply))
    except WebSocketDisconnect:
        logger.info("ROS 2 web_bridge_node client disconnected (%s).", cid)
    except Exception as exc:
        logger.warning("ROS 2 web_bridge_node client error (%s): %s", cid, exc)
    finally:
        ros2_runtime.web_bridge_node.unregister_ws_client(cid)
        try:
            out_q.put_nowait(None)
        except Exception:
            pass
        writer_task.cancel()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
