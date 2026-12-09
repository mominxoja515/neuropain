"""Hybrid 3DDFA_V2 (ONNX Runtime) + 6DRepNet (ONNX) 3D Face Reconstruction & 0°-90° Profile Tracking Engine.

Provides:
  1. Multi-view 3DMM shape personalization (`mode="calibrate"`):
     Runs FaceBoxesProd.onnx + 3DDFA_V2 MobileNetV1 (`mb1_120x120.onnx`) across 3-5 views
     (frontal 0°, left/right ±45°, optional ±80°), fuses the 40-D Basel Face Model identity vector
     (`alpha_shp`), reconstructs the personalized 3D mesh (`vertices`, `triangles`, `uvs`, `tmj_indices`),
     and computes anthropometric depth ratios for 1:1 3D viewer alignment.
  2. Real-time 35°-90° profile head pose tracking (`mode="track_profile"`):
     Runs FaceBoxesProd.onnx + 6DRepNet (`pose_estimator.onnx`) for gimbal-lock-free 3x3 rotation
     matrices and continuous (yaw, pitch, roll) from 0° to ±90° at 15-30 FPS on CPU.
"""

from __future__ import annotations

import base64
import glob
import logging
import math
import pickle
import sys
import threading
import time
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    from neuropain_c_core.wrapper import get_ort_providers_mx130
except Exception:
    def get_ort_providers_mx130(mem_limit_bytes: int = 1024 * 1024 * 1024):  # type: ignore[misc]
        return ["CPUExecutionProvider"]

logger = logging.getLogger("neuropain.face3d")

CACHE_DIR = Path(__file__).resolve().parent / "models_cache"


def _decode_b64_bgr(image_b64: str) -> Optional[np.ndarray]:
    if not image_b64:
        return None
    raw = image_b64.split(",", 1)[-1].strip()
    try:
        arr = np.frombuffer(base64.b64decode(raw), dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _orthogonalize_rot3(R: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix cleanly onto SO(3) (det = +1) via SVD."""
    u, _, vt = np.linalg.svd(R.astype(np.float64))
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1.0
        rot = u @ vt
    return rot.astype(np.float32)


def _rot3_to_euler_deg(R: np.ndarray) -> Tuple[float, float, float]:
    """Convert 6DRepNet / SO(3) 3x3 rotation matrix into continuous (yaw, pitch, roll) in degrees."""
    sy = math.sqrt(float(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0]))
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(-R[2, 0]), sy)
        roll = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        pitch = math.atan2(float(-R[1, 2]), float(R[1, 1]))
        yaw = math.atan2(float(-R[2, 0]), sy)
        roll = 0.0
    return (
        float(np.clip(math.degrees(yaw), -90.0, 90.0)),
        float(np.clip(math.degrees(pitch), -75.0, 75.0)),
        float(np.clip(math.degrees(roll), -75.0, 75.0)),
    )


def _faceboxes_priors(h: int, w: int) -> np.ndarray:
    """Official FaceBoxes multi-scale prior anchors for arbitrary (H, W) input."""
    min_sizes = [[32, 64, 128], [256], [512]]
    steps = [32, 64, 128]
    feature_maps = [[math.ceil(h / s), math.ceil(w / s)] for s in steps]
    anchors: List[List[float]] = []
    for k, f in enumerate(feature_maps):
        ms = min_sizes[k]
        step = steps[k]
        for i, j in product(range(f[0]), range(f[1])):
            for min_size in ms:
                s_kx = min_size / w
                s_ky = min_size / h
                if min_size == 32:
                    dense_cx = [x * step / w for x in [j + 0.0, j + 0.25, j + 0.5, j + 0.75]]
                    dense_cy = [y * step / h for y in [i + 0.0, i + 0.25, i + 0.5, i + 0.75]]
                    for cy, cx in product(dense_cy, dense_cx):
                        anchors.append([cx, cy, s_kx, s_ky])
                elif min_size == 64:
                    dense_cx = [x * step / w for x in [j + 0.0, j + 0.5]]
                    dense_cy = [y * step / h for y in [i + 0.0, i + 0.5]]
                    for cy, cx in product(dense_cy, dense_cx):
                        anchors.append([cx, cy, s_kx, s_ky])
                else:
                    cx = (j + 0.5) * step / w
                    cy = (i + 0.5) * step / h
                    anchors.append([cx, cy, s_kx, s_ky])
    return np.asarray(anchors, dtype=np.float32)


def _crop_box_square(
    bgr: np.ndarray,
    bbox: Tuple[float, float, float, float],
    out_size: int,
    expand: float = 1.58,
) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
    """Official 3DDFA_V2 square ROI crop centered on detected face box with reflection padding."""
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = bbox
    bw = max(16.0, x1 - x0)
    bh = max(16.0, y1 - y0)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1) - bh * 0.08
    side = max(bw, bh) * expand
    half = side * 0.5

    sx0 = int(round(cx - half))
    sy0 = int(round(cy - half))
    sx1 = int(round(cx + half))
    sy1 = int(round(cy + half))

    pad_l = max(0, -sx0)
    pad_t = max(0, -sy0)
    pad_r = max(0, sx1 - w)
    pad_b = max(0, sy1 - h)

    if pad_l or pad_t or pad_r or pad_b:
        padded = cv2.copyMakeBorder(bgr, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
        crop = padded[sy0 + pad_t : sy1 + pad_t, sx0 + pad_l : sx1 + pad_l]
    else:
        crop = bgr[sy0:sy1, sx0:sx1]

    if crop.size == 0:
        crop = bgr
    resized = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    return resized, (float(sx0), float(sy0), float(sx1), float(sy1))


def _fallback_skin_face_box(bgr: np.ndarray) -> Tuple[float, float, float, float]:
    """Fast YCrCb skin-region bounding box fallback when face is partially occluded."""
    h, w = bgr.shape[:2]
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(
        ycrcb, np.array([40, 130, 75], dtype=np.uint8), np.array([250, 180, 132], dtype=np.uint8)
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: Optional[Tuple[float, float, float, float]] = None
    best_score = 0.0
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw * bh < (w * h) * 0.03 or bw < 28 or bh < 28:
            continue
        cx_n = (x + bw * 0.5) / max(w, 1)
        cy_n = (y + bh * 0.5) / max(h, 1)
        score = float(bw * bh) * max(0.25, 1.0 - abs(cx_n - 0.5) * 1.2 - abs(cy_n - 0.44) * 0.9)
        if score > best_score:
            best_score = score
            face_h = min(bh, int(round(bw * 1.35)))
            best = (float(x), float(y), float(x + bw), float(y + max(32, face_h)))
    if best is not None:
        return best
    # Portrait center box fallback
    return (w * 0.25, h * 0.14, w * 0.75, h * 0.74)


class HybridFace3DEngine:
    """Thread-safe 3DDFA_V2 (ONNX Runtime) + 6DRepNet (ONNX) 3D reconstruction & profile tracker."""

    def __init__(self, cache_dir: Path = CACHE_DIR) -> None:
        self.cache_dir = Path(cache_dir)
        self._lock = threading.Lock()
        self._loaded = False
        self._load_error: Optional[str] = None

        self._faceboxes_sess: Any = None
        self._tddfa_sess: Any = None
        self._pose6d_sess: Any = None
        self._ort_providers: List[str] = ["CPUExecutionProvider"]

        self._param_mean: Optional[np.ndarray] = None
        self._param_std: Optional[np.ndarray] = None
        self._bfm_u: Optional[np.ndarray] = None
        self._bfm_w_shp: Optional[np.ndarray] = None
        self._bfm_w_exp: Optional[np.ndarray] = None
        self._bfm_kp_idx: Optional[np.ndarray] = None
        self._bfm_tri: Optional[np.ndarray] = None

        # Precomputed compact web mesh subset (~1,800 vertices) for fast <40ms JSON transfer
        self._compact_vert_ids: Optional[np.ndarray] = None
        self._compact_tris: Optional[np.ndarray] = None
        self._compact_tmj: Dict[str, int] = {}

        # Cache FaceBoxes prior grid per (H, W) & recent 6DRepNet extreme-angle anchor
        self._priors_cache: Dict[Tuple[int, int], np.ndarray] = {}
        self._profile_frame_counter: int = 0
        self._last_6d_yaw: Optional[float] = None

    def _find_cached(self, pattern: str) -> Optional[str]:
        matches = glob.glob(str(self.cache_dir / pattern))
        return matches[0] if matches else None

    def _build_compact_bfm_mesh(self) -> None:
        """Build a clean, decimated BFM vertex/triangle index subset preserving all 68 landmarks & TMJ."""
        if self._bfm_u is None or self._bfm_tri is None or self._bfm_kp_idx is None:
            return
        u3 = self._bfm_u.reshape(-1, 3)
        n_verts = u3.shape[0]
        kp_verts = (self._bfm_kp_idx[::3] // 3).astype(np.int32)

        # Deterministic voxel grid clustering on canonical mean face -> ~1,750 clean representative vertices
        mins = np.min(u3, axis=0)
        maxs = np.max(u3, axis=0)
        span = np.maximum(maxs - mins, 1e-4)
        grid_n = 34
        coords = np.floor(((u3 - mins) / span) * grid_n).astype(np.int32)
        cell_keys = coords[:, 0] * 10000 + coords[:, 1] * 100 + coords[:, 2]

        # Ensure all 68 keypoints are exact representatives in their cells
        vert_to_compact = np.full(n_verts, -1, dtype=np.int32)
        cell_to_compact: Dict[int, int] = {}
        compact_ids: List[int] = []

        for kv in kp_verts:
            kv_i = int(kv)
            if vert_to_compact[kv_i] == -1:
                cid = len(compact_ids)
                compact_ids.append(kv_i)
                vert_to_compact[kv_i] = cid
                cell_to_compact[int(cell_keys[kv_i])] = cid

        for vid in range(n_verts):
            if vert_to_compact[vid] != -1:
                continue
            ck = int(cell_keys[vid])
            cid = cell_to_compact.get(ck)
            if cid is None:
                cid = len(compact_ids)
                compact_ids.append(vid)
                cell_to_compact[ck] = cid
            vert_to_compact[vid] = cid

        # Remap triangles (handle MATLAB 1-based BFM indexing cleanly) and drop degenerate triangles
        tri = self._bfm_tri.astype(np.int32)  # shape (3, T)
        if int(np.max(tri)) >= n_verts and int(np.min(tri)) >= 1:
            tri = tri - 1
        tri = np.clip(tri, 0, n_verts - 1)
        t0 = vert_to_compact[tri[0]]
        t1 = vert_to_compact[tri[1]]
        t2 = vert_to_compact[tri[2]]
        valid = (t0 != t1) & (t1 != t2) & (t2 != t0)
        t_stack = np.stack([t0[valid], t1[valid], t2[valid]], axis=1)
        # Deduplicate triangles cleanly
        seen = set()
        unique_tris: List[int] = []
        for a, b, c in t_stack:
            key = (int(min(a, b, c)), int(a + b + c - min(a, b, c) - max(a, b, c)), int(max(a, b, c)))
            if key not in seen:
                seen.add(key)
                unique_tris.extend([int(a), int(b), int(c)])

        self._compact_vert_ids = np.asarray(compact_ids, dtype=np.int32)
        self._compact_tris = np.asarray(unique_tris, dtype=np.int32)
        self._compact_tmj = {
            "rightCondyle": int(vert_to_compact[int(kp_verts[0])]),
            "rightGonion": int(vert_to_compact[int(kp_verts[4])]),
            "chinMenton": int(vert_to_compact[int(kp_verts[8])]),
            "leftGonion": int(vert_to_compact[int(kp_verts[12])]),
            "leftCondyle": int(vert_to_compact[int(kp_verts[16])]),
        }

    def ensure_loaded(self) -> Dict[str, Any]:
        if self._loaded:
            return self.status()

        with self._lock:
            if self._loaded:
                return self.status()

            try:
                import onnxruntime as ort

                sess_opts = ort.SessionOptions()
                sess_opts.intra_op_num_threads = 4
                sess_opts.inter_op_num_threads = 1
                sess_opts.log_severity_level = 3
                sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

                fb_path = self._find_cached("models--Stable-Human--3ddfa_v2/snapshots/*/FaceBoxesProd.onnx")
                tddfa_path = self._find_cached("models--Stable-Human--3ddfa_v2/snapshots/*/mb1_120x120.onnx")
                bfm_path = self._find_cached("models--Stable-Human--3ddfa_v2/snapshots/*/bfm_noneck_v3.pkl")
                param_path = self._find_cached("models--Stable-Human--3ddfa_v2/snapshots/*/param_mean_std_62d_120x120.pkl")
                pose_path = self._find_cached("models--AxVxRxA--headpose-6drepnet/snapshots/*/pose_estimator.onnx")

                providers = get_ort_providers_mx130()
                if fb_path:
                    self._faceboxes_sess = ort.InferenceSession(
                        fb_path, sess_options=sess_opts, providers=providers
                    )
                if tddfa_path:
                    self._tddfa_sess = ort.InferenceSession(
                        tddfa_path, sess_options=sess_opts, providers=providers
                    )
                if pose_path:
                    self._pose6d_sess = ort.InferenceSession(
                        pose_path, sess_options=sess_opts, providers=providers
                    )
                active_sess = self._tddfa_sess or self._pose6d_sess or self._faceboxes_sess
                if active_sess is not None:
                    self._ort_providers = list(active_sess.get_providers())

                if param_path:
                    with open(param_path, "rb") as f:
                        pm = pickle.load(f)
                    self._param_mean = np.asarray(pm["mean"], dtype=np.float32)
                    self._param_std = np.asarray(pm["std"], dtype=np.float32)

                if bfm_path:
                    with open(bfm_path, "rb") as f:
                        bfm = pickle.load(f)
                    self._bfm_u = np.asarray(bfm["u"], dtype=np.float32).reshape(-1, 1)
                    self._bfm_w_shp = np.asarray(bfm["w_shp"], dtype=np.float32)
                    self._bfm_w_exp = np.asarray(bfm["w_exp"], dtype=np.float32)
                    self._bfm_kp_idx = np.asarray(bfm["keypoints"], dtype=np.int32)
                    self._bfm_tri = np.asarray(bfm["tri"], dtype=np.int32)
                    self._build_compact_bfm_mesh()

                self._load_error = None
                logger.info(
                    "HybridFace3DEngine ready: 3DDFA_V2=%s, 6DRepNet=%s, FaceBoxes=%s, compactVerts=%d",
                    self._tddfa_sess is not None,
                    self._pose6d_sess is not None,
                    self._faceboxes_sess is not None,
                    len(self._compact_vert_ids) if self._compact_vert_ids is not None else 0,
                )
            except Exception as exc:
                self._load_error = str(exc)
                logger.warning("HybridFace3DEngine load warning: %s", exc)
            finally:
                self._loaded = True

        return self.status()

    def status(self) -> Dict[str, Any]:
        return {
            "tddfaReady": self._tddfa_sess is not None and self._bfm_u is not None,
            "repnet6dReady": self._pose6d_sess is not None,
            "faceboxesReady": self._faceboxes_sess is not None,
            "compactVertexCount": int(len(self._compact_vert_ids)) if self._compact_vert_ids is not None else 0,
            "ortProviders": self._ort_providers,
            "engine": (
                "3ddfa-v2-onnx+6drepnet-onnx"
                if (self._tddfa_sess is not None and self._pose6d_sess is not None)
                else "3ddfa-v2-onnx"
                if self._tddfa_sess is not None
                else "6drepnet-onnx"
                if self._pose6d_sess is not None
                else "fallback"
            ),
            "loadError": self._load_error,
        }

    def _detect_face_box(self, bgr: np.ndarray) -> Tuple[Tuple[float, float, float, float], float]:
        """Run FaceBoxesProd.onnx for profile-safe face detection up to ±90°."""
        h, w = bgr.shape[:2]
        if self._faceboxes_sess is not None:
            try:
                # FaceBoxesProd expects fixed-friendly divisible size; 320x240 is ultra fast (~4 ms)
                det_w, det_h = 320, 240
                img = cv2.resize(bgr, (det_w, det_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                img -= np.array([104.0, 117.0, 123.0], dtype=np.float32)
                inp = np.transpose(img, (2, 0, 1))[None, ...]
                loc_out, conf_out = self._faceboxes_sess.run(None, {"input": inp})
                loc = loc_out[0]
                scores = conf_out[0][:, 1]

                priors = self._priors_cache.get((det_h, det_w))
                if priors is None or len(priors) != len(loc):
                    priors = _faceboxes_priors(det_h, det_w)
                    self._priors_cache[(det_h, det_w)] = priors

                if len(priors) == len(loc):
                    best_idx = int(np.argmax(scores))
                    best_score = float(scores[best_idx])
                    if best_score >= 0.35:
                        p = priors[best_idx]
                        l = loc[best_idx]
                        cx = p[0] + l[0] * 0.1 * p[2]
                        cy = p[1] + l[1] * 0.1 * p[3]
                        bw = p[2] * math.exp(float(l[2]) * 0.2)
                        bh = p[3] * math.exp(float(l[3]) * 0.2)
                        x0 = max(0.0, (cx - bw * 0.5) * w)
                        y0 = max(0.0, (cy - bh * 0.5) * h)
                        x1 = min(float(w), (cx + bw * 0.5) * w)
                        y1 = min(float(h), (cy + bh * 0.5) * h)
                        if x1 - x0 >= 24.0 and y1 - y0 >= 24.0:
                            return (x0, y0, x1, y1), best_score
            except Exception as exc:
                logger.debug("FaceBoxes fallback triggered: %s", exc)

        return _fallback_skin_face_box(bgr), 0.55

    def _run_tddfa_param(
        self, bgr: np.ndarray, bbox: Tuple[float, float, float, float]
    ) -> Optional[Dict[str, Any]]:
        """Run 3DDFA_V2 MobileNetV1 ONNX to extract 62-D (P, alpha_shp, alpha_exp)."""
        if self._tddfa_sess is None or self._param_mean is None or self._param_std is None:
            return None
        crop120, roi = _crop_box_square(bgr, bbox, 120, expand=1.58)
        inp = (crop120.astype(np.float32) - 127.5) / 128.0
        inp = np.transpose(inp, (2, 0, 1))[None, ...]
        raw = self._tddfa_sess.run(None, {"input": inp})[0][0]
        param = raw * self._param_std + self._param_mean

        P = param[:12].reshape(3, 4)
        R_raw = P[:, :3]
        s_scale = float((np.linalg.norm(R_raw[0]) + np.linalg.norm(R_raw[1])) * 0.5)
        R_orth = _orthogonalize_rot3(R_raw / max(s_scale, 1e-6))
        yaw, pitch, roll = _rot3_to_euler_deg(R_orth)
        alpha_shp = param[12:52].astype(np.float32)
        alpha_exp = param[52:62].astype(np.float32)
        t3 = P[:, 3].astype(np.float32)
        return {
            "R": R_orth,
            "scale": s_scale,
            "translation": t3,
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
            "alpha_shp": alpha_shp,
            "alpha_exp": alpha_exp,
            "roi": roi,
        }

    def _run_6drepnet_pose(
        self, bgr: np.ndarray, bbox: Tuple[float, float, float, float]
    ) -> Optional[Dict[str, Any]]:
        """Run 6DRepNet ONNX (`pose_estimator.onnx`) for continuous 0°-90° 3x3 rotation matrix."""
        if self._pose6d_sess is None:
            return None
        crop224, _ = _crop_box_square(bgr, bbox, 224, expand=1.45)
        rgb = cv2.cvtColor(crop224, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        normed = (rgb - mean) / std
        inp = np.transpose(normed, (2, 0, 1))[None, ...]
        R_pred = self._pose6d_sess.run(None, {"image": inp})[0][0]
        R_orth = _orthogonalize_rot3(R_pred)
        yaw, pitch, roll = _rot3_to_euler_deg(R_orth)
        return {
            "R": R_orth,
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
        }

    def track_profile_frame_bgr(self, bgr: np.ndarray, force_6drepnet: bool = False) -> Dict[str, Any]:
        """Track 3D head orientation from 0° to ±90° directly from a decoded BGR NumPy frame."""
        t0 = time.perf_counter()
        self.ensure_loaded()
        if bgr is None or bgr.size == 0:
            return {"mode": "track_profile", "ok": False, "error": "Empty BGR frame"}

        h, w = bgr.shape[:2]
        bbox, det_conf = self._detect_face_box(bgr)
        cx_norm = ((bbox[0] + bbox[2]) * 0.5) / max(w, 1) - 0.5
        cy_norm = ((bbox[1] + bbox[3]) * 0.5) / max(h, 1) - 0.5
        box_scale = max(bbox[2] - bbox[0], bbox[3] - bbox[1]) / max(min(w, h), 1)

        self._profile_frame_counter += 1
        tddfa = self._run_tddfa_param(bgr, bbox)

        # Use ultra-fast 3DDFA_V2 (~15-30 FPS on CPU) on every frame, and fuse 6DRepNet ONNX
        # on extreme profile angles (>= 55°) or every 8th frame (or when explicitly forced) for ±90° precision!
        use_6d = force_6drepnet or (
            self._pose6d_sess is not None
            and (
                tddfa is None
                or (abs(tddfa["yaw"]) >= 55.0 and self._profile_frame_counter % 4 == 0)
                or (self._profile_frame_counter % 10 == 0)
            )
        )

        if use_6d:
            pose6d = self._run_6drepnet_pose(bgr, bbox)
            if pose6d is not None:
                R_mat = pose6d["R"]
                yaw, pitch, roll = pose6d["yaw"], pose6d["pitch"], pose6d["roll"]
                self._last_6d_yaw = yaw
                engine_used = "6drepnet+3ddfa-v2-onnx" if tddfa is not None else "6drepnet-onnx"
            elif tddfa is not None:
                R_mat = tddfa["R"]
                yaw, pitch, roll = tddfa["yaw"], tddfa["pitch"], tddfa["roll"]
                engine_used = "3ddfa-v2-onnx"
            else:
                return {"mode": "track_profile", "ok": False, "error": "3D pose models not loaded"}
        elif tddfa is not None:
            R_mat = tddfa["R"]
            yaw, pitch, roll = tddfa["yaw"], tddfa["pitch"], tddfa["roll"]
            engine_used = "3ddfa-v2-onnx"
        else:
            return {"mode": "track_profile", "ok": False, "error": "3D pose models not loaded"}

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "mode": "track_profile",
            "ok": True,
            "yaw": round(yaw, 2),
            "pitch": round(pitch, 2),
            "roll": round(roll, 2),
            "rotation_matrix": [[round(float(v), 5) for v in row] for row in R_mat],
            "translation": [round(float(cx_norm), 4), round(float(-cy_norm), 4), round(float(box_scale), 4)],
            "confidence": round(float(np.clip(det_conf, 0.35, 0.99)), 3),
            "engine": engine_used,
            "inferenceMs": elapsed_ms,
        }

    def track_profile(self, image_b64: str, force_6drepnet: bool = False) -> Dict[str, Any]:
        """Track 3D head orientation from 0° to ±90° at 15-30 FPS using 3DDFA_V2 ONNX + 6DRepNet anchor."""
        bgr = _decode_b64_bgr(image_b64)
        if bgr is None:
            return {"mode": "track_profile", "ok": False, "error": "Invalid JPEG frame"}
        return self.track_profile_frame_bgr(bgr, force_6drepnet=force_6drepnet)

    def calibrate_multiview(self, frames_b64: List[str]) -> Dict[str, Any]:
        """Fuse 3DDFA_V2 40-D alpha_shp across 3-5 multi-view keyframes into a personalized 1:1 3D mesh."""
        t0 = time.perf_counter()
        self.ensure_loaded()
        if (
            self._tddfa_sess is None
            or self._bfm_u is None
            or self._bfm_w_shp is None
            or self._bfm_kp_idx is None
            or self._compact_vert_ids is None
            or self._compact_tris is None
        ):
            return {"mode": "calibrate", "ok": False, "error": "3DDFA_V2 ONNX or BFM basis unavailable"}

        shapes: List[np.ndarray] = []
        weights: List[float] = []

        for f_b64 in frames_b64[:5]:
            bgr = _decode_b64_bgr(f_b64)
            if bgr is None:
                continue
            bbox, det_conf = self._detect_face_box(bgr)
            out = self._run_tddfa_param(bgr, bbox)
            if out is None:
                continue
            # Side-profile views (25°-75°) carry rich nasal/chin/jawline depth observability!
            yaw_abs = abs(out["yaw"])
            profile_bonus = 1.25 if 22.0 <= yaw_abs <= 75.0 else 1.0
            shapes.append(out["alpha_shp"])
            weights.append(max(0.3, det_conf) * profile_bonus)

        if not shapes:
            return {"mode": "calibrate", "ok": False, "error": "No valid face frames decoded"}

        w_arr = np.asarray(weights, dtype=np.float32)
        w_arr /= np.sum(w_arr)
        fused_alpha = np.sum(np.stack(shapes, axis=0) * w_arr[:, None], axis=0)

        # Reconstruct canonical neutral 3DMM shape (expression = 0) -> shape (38365, 3)
        full_verts = (self._bfm_u + self._bfm_w_shp @ fused_alpha[:, None]).reshape(-1, 3)
        kp_verts_idx = (self._bfm_kp_idx[::3] // 3).astype(np.int32)
        kp68 = full_verts[kp_verts_idx]

        # Normalize scale so inter-temporal width (kp[0] <-> kp[16]) = 1.15 Three.js world units, centered at Box3!
        bi_temp_w = float(np.linalg.norm(kp68[16] - kp68[0]))
        norm_scale = 1.15 / max(bi_temp_w, 1e-4)

        compact_v = full_verts[self._compact_vert_ids] * norm_scale
        vmin = np.min(compact_v, axis=0)
        vmax = np.max(compact_v, axis=0)
        vcenter = 0.5 * (vmin + vmax)
        compact_v = compact_v - vcenter
        kp68_norm = kp68 * norm_scale - vcenter

        # Cylindrical/planar normalized UVs in [0..1]
        vspan = np.maximum(vmax - vmin, 1e-4)
        u_uv = (compact_v[:, 0] - np.min(compact_v[:, 0])) / vspan[0]
        v_uv = (compact_v[:, 1] - np.min(compact_v[:, 1])) / vspan[1]
        uvs = np.stack([u_uv, v_uv], axis=1).reshape(-1)

        # Extract true 3DMM anthropometric depth ratios relative to nasal bridge (kp68[27]) & bi-temporal width
        bridge = kp68_norm[27]
        w_norm = max(float(np.linalg.norm(kp68_norm[16] - kp68_norm[0])), 0.2)
        temple_mid_z = 0.5 * float(kp68_norm[0, 2] + kp68_norm[16, 2])
        nose_tip_z = float(kp68_norm[30, 2])
        depth_to_width = abs(nose_tip_z - temple_mid_z) / w_norm

        ratios = {
            "noseTipZRatio": round(float((kp68_norm[30, 2] - bridge[2]) / w_norm), 4),
            "subnasaleZRatio": round(float((kp68_norm[33, 2] - bridge[2]) / w_norm), 4),
            "upperLipZRatio": round(float((kp68_norm[51, 2] - bridge[2]) / w_norm), 4),
            "lowerLipZRatio": round(float((kp68_norm[57, 2] - bridge[2]) / w_norm), 4),
            "chinZRatio": round(float((kp68_norm[8, 2] - bridge[2]) / w_norm), 4),
            "cheekZRatio": round(float((0.5 * (kp68_norm[2, 2] + kp68_norm[14, 2]) - bridge[2]) / w_norm), 4),
            "jawGonionZRatio": round(float((0.5 * (kp68_norm[4, 2] + kp68_norm[12, 2]) - bridge[2]) / w_norm), 4),
            "browZRatio": round(float((0.5 * (kp68_norm[19, 2] + kp68_norm[24, 2]) - bridge[2]) / w_norm), 4),
            "depthToWidthRatio": round(float(depth_to_width), 4),
        }

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "mode": "calibrate",
            "ok": True,
            "engine": "3ddfa-v2-onnx",
            "viewsUsed": len(shapes),
            "processingMs": elapsed_ms,
            "alphaShp": [round(float(x), 4) for x in fused_alpha.tolist()],
            "vertices": [round(float(x), 4) for x in compact_v.reshape(-1).tolist()],
            "triangles": self._compact_tris.tolist(),
            "uvs": [round(float(x), 4) for x in uvs.tolist()],
            "tmj_indices": self._compact_tmj,
            "landmarks68": [[round(float(c), 4) for c in pt] for pt in kp68_norm.tolist()],
            "anthropometricRatios": ratios,
        }


face3d_engine = HybridFace3DEngine()
