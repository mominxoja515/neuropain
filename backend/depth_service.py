"""Depth Anything V2 (Small, ONNX Runtime) + OpenCV Sobel Tangent-Space Normal Map Service.

Computes accurate concave/convex facial relief maps directly from a single RGB webcam frame:
  - Depth Map: normalized grayscale PNG (255 = convex/closer like nose tip, cheekbones, chin;
    0 = concave/deeper like eye sockets, philtrum, alar grooves).
  - Normal Map: fast OpenCV Sobel gradient tangent-space RGB normal map (1-2 ms overhead,
    OpenGL/Three.js convention: R=nx, G=ny, B=nz) derived directly from the depth field.
  - Also returns exact normalized crop UV bounds `[u0, v0, u1, v1]` so Three.js maps
    `displacementMap` and `normalMap` onto the 468 face vertices with 1:1 anatomical precision.
"""

from __future__ import annotations

import base64
import glob
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    from neuropain_c_core.wrapper import get_c_core, get_ort_providers_mx130
except Exception:
    get_c_core = None  # type: ignore[assignment]

    def get_ort_providers_mx130(mem_limit_bytes: int = 1024 * 1024 * 1024):  # type: ignore[misc]
        return ["CPUExecutionProvider"]

logger = logging.getLogger("neuropain.depth")

CACHE_DIR = Path(__file__).resolve().parent / "models_cache"
DEPTH_SNAPSHOT_DIR = Path(__file__).resolve().parent / "depth_snapshots"

# Input size MUST be a multiple of 14 for ViT-Small patch14 (252 = 14 * 18 -> ~90-140ms on CPU!)
DEPTH_INPUT_SIZE = 252
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _decode_b64_bgr(image_b64: str) -> Optional[np.ndarray]:
    if not image_b64:
        return None
    raw = image_b64.split(",", 1)[-1].strip()
    try:
        arr = np.frombuffer(base64.b64decode(raw), dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _encode_png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _compute_face_crop_box(
    w: int,
    h: int,
    landmarks_norm: Optional[List[Dict[str, float]]] = None,
) -> Tuple[int, int, int, int, List[float]]:
    """Compute a padded face bounding box so 100% of depth range focuses on facial concave/convex relief."""
    if landmarks_norm and len(landmarks_norm) >= 300:
        xs = [float(p["x"]) for p in landmarks_norm[:468]]
        ys = [float(p["y"]) for p in landmarks_norm[:468]]
        min_x, max_x = max(0.0, min(xs)), min(1.0, max(xs))
        min_y, max_y = max(0.0, min(ys)), min(1.0, max(ys))
        bw = max(0.12, max_x - min_x)
        bh = max(0.16, max_y - min_y)
        u0 = max(0.0, min_x - bw * 0.14)
        u1 = min(1.0, max_x + bw * 0.14)
        v0 = max(0.0, min_y - bh * 0.12)
        v1 = min(1.0, max_y + bh * 0.10)
    else:
        u0, v0, u1, v1 = 0.22, 0.10, 0.78, 0.86

    x0 = max(0, int(round(u0 * w)))
    y0 = max(0, int(round(v0 * h)))
    x1 = min(w, max(x0 + 32, int(round(u1 * w))))
    y1 = min(h, max(y0 + 32, int(round(v1 * h))))
    return x0, y0, x1, y1, [x0 / max(w, 1), y0 / max(h, 1), x1 / max(w, 1), y1 / max(h, 1)]


def compute_normal_map_from_depth(
    depth_unit: np.ndarray,
    strength: float = 5.5,
) -> np.ndarray:
    """Derive an OpenGL/Three.js tangent-space RGB normal map from normalized [0..1] depth in ~1-2 ms."""
    # Smooth micro-quantization noise before Sobel differentiation
    smooth = cv2.GaussianBlur(depth_unit.astype(np.float32), (5, 5), 0.9)
    dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3) * strength
    dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3) * strength

    nx = -dx
    ny = dy  # Flip Y for Three.js UV tangent space (v=0 bottom -> v=1 top)
    nz = np.ones_like(smooth, dtype=np.float32)

    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len

    # OpenCV encodes BGR -> convert RGB normal (R=nx, G=ny, B=nz) to BGR for cv2.imencode('.png')
    r = np.clip((nx * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    g = np.clip((ny * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    b = np.clip((nz * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    return cv2.merge([b, g, r])


class DepthAnythingV2Service:
    """Thread-safe Depth Anything V2 (Small, ONNX Runtime) + OpenCV Normal Map generator."""

    def __init__(self, cache_dir: Path = CACHE_DIR) -> None:
        self.cache_dir = Path(cache_dir)
        self._lock = threading.Lock()
        self._loaded = False
        self._load_error: Optional[str] = None
        self._sess: Any = None
        self._input_name: str = "pixel_values"
        self._ort_providers: List[str] = ["CPUExecutionProvider"]
        DEPTH_SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

    def _find_cached(self, pattern: str) -> Optional[str]:
        matches = glob.glob(str(self.cache_dir / pattern))
        return matches[0] if matches else None

    def ensure_loaded(self) -> Dict[str, Any]:
        if self._loaded:
            return self.status()

        with self._lock:
            if self._loaded:
                return self.status()
            try:
                import onnxruntime as ort

                model_path = self._find_cached(
                    "models--onnx-community--depth-anything-v2-small/snapshots/*/onnx/model_quantized.onnx"
                ) or self._find_cached(
                    "models--onnx-community--depth-anything-v2-small/snapshots/*/onnx/model.onnx"
                )
                if not model_path:
                    raise FileNotFoundError("Depth Anything V2 Small ONNX weights not found in models_cache")

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 4
                opts.inter_op_num_threads = 1
                opts.log_severity_level = 3
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

                providers = get_ort_providers_mx130()
                self._sess = ort.InferenceSession(
                    model_path, sess_options=opts, providers=providers
                )
                self._ort_providers = list(self._sess.get_providers())
                self._input_name = self._sess.get_inputs()[0].name
                self._load_error = None
                logger.info(
                    "DepthAnythingV2Service ready (%s, providers=%s).",
                    Path(model_path).name,
                    self._ort_providers,
                )
            except Exception as exc:
                self._load_error = str(exc)
                logger.warning("DepthAnythingV2Service load warning: %s", exc)
            finally:
                self._loaded = True
        return self.status()

    def status(self) -> Dict[str, Any]:
        c_backend = get_c_core().status()["activeImageBackend"] if get_c_core is not None else "opencv-python"
        return {
            "depthReady": self._sess is not None,
            "engine": "depth-anything-v2-small-onnx+sobel-normal" if self._sess is not None else "fallback",
            "inputSize": DEPTH_INPUT_SIZE,
            "ortProviders": self._ort_providers,
            "cCoreBackend": c_backend,
            "loadError": self._load_error,
        }

    def estimate_from_bgr(
        self,
        bgr: np.ndarray,
        landmarks_norm: Optional[List[Dict[str, float]]] = None,
        normal_strength: float = 5.5,
        save_session_id: Optional[str] = None,
        return_raw_arrays: bool = False,
    ) -> Dict[str, Any]:
        """Run Depth Anything V2 Small ONNX + CUDA/OpenMP C bilateral & Sobel Normal Map on a webcam BGR frame."""
        t0 = time.perf_counter()
        self.ensure_loaded()
        if self._sess is None:
            return {"ok": False, "error": "Depth Anything V2 ONNX session unavailable"}

        h, w = bgr.shape[:2]
        x0, y0, x1, y1, crop_uv_bounds = _compute_face_crop_box(w, h, landmarks_norm)
        face_bgr = bgr[y0:y1, x0:x1]
        if face_bgr.size == 0:
            face_bgr = bgr

        # Resize to 252x252 (exact multiple of 14 for ViT-Small patch14) & ImageNet normalize
        resized = cv2.resize(face_bgr, (DEPTH_INPUT_SIZE, DEPTH_INPUT_SIZE), interpolation=cv2.INTER_CUBIC)
        crop_rgb_u8 = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        rgb = crop_rgb_u8.astype(np.float32) / 255.0
        normed = (rgb - _IMAGENET_MEAN) / _IMAGENET_STD
        inp = np.transpose(normed, (2, 0, 1))[None, ...]

        pred = self._sess.run(None, {self._input_name: inp})[0][0]  # shape (H, W) float32

        # Robust percentile normalization inside inner facial ellipse so background walls never compress facial relief!
        ph, pw = pred.shape[:2]
        inner = pred[int(ph * 0.12) : int(ph * 0.88), int(pw * 0.15) : int(pw * 0.85)]
        lo = float(np.percentile(inner, 4))
        hi = float(np.percentile(inner, 98.5))
        span = max(hi - lo, 1e-5)
        depth_unit = np.clip((pred - lo) / span, 0.0, 1.0).astype(np.float32)

        # Edge-preserving ROI bilateral filter + real RGB skin tone sampling + Sobel normal map via Hybrid CUDA/OpenMP C Core
        c_core = get_c_core() if get_c_core is not None else None
        if c_core is not None and (c_core.cuda_ready or c_core.cpu_ready):
            roi_box = (int(pw * 0.08), int(ph * 0.08), int(pw * 0.92), int(ph * 0.92))
            _, depth_smooth, skin_rgb_arr, bilateral_ms, bilateral_be = c_core.skin_rgb_roi_bilateral(
                crop_rgb_u8, depth_unit, roi_box, sigma_space=2.0, sigma_color=26.0
            )
            skin_rgb_255 = [round(float(x), 1) for x in skin_rgb_arr.tolist()]
            normal_rgb, normal_ms_raw, normal_be = c_core.depth_to_normal(depth_smooth, strength=normal_strength)
            normal_bgr = cv2.cvtColor(normal_rgb, cv2.COLOR_RGB2BGR)
            normal_ms = round(float(normal_ms_raw), 2)
            bilateral_ms = round(float(bilateral_ms), 2)
        else:
            t_b0 = time.perf_counter()
            depth_smooth = cv2.bilateralFilter(depth_unit, d=7, sigmaColor=0.12, sigmaSpace=7.0)
            bilateral_ms = round((time.perf_counter() - t_b0) * 1000.0, 2)
            bilateral_be = "opencv-python"
            inner_rgb = crop_rgb_u8[int(ph * 0.25) : int(ph * 0.72), int(pw * 0.28) : int(pw * 0.72)]
            skin_rgb_255 = (
                [round(float(x), 1) for x in np.mean(inner_rgb.reshape(-1, 3), axis=0).tolist()]
                if inner_rgb.size > 0
                else [208.0, 166.0, 142.0]
            )
            t_norm0 = time.perf_counter()
            normal_bgr = compute_normal_map_from_depth(depth_smooth, strength=normal_strength)
            normal_ms = round((time.perf_counter() - t_norm0) * 1000.0, 2)
            normal_be = "opencv-python"

        depth_u8 = np.clip(depth_smooth * 255.0, 0, 255).astype(np.uint8)

        # Optional persistent depth snapshot PNG for scan_sessions DB history
        snapshot_path: Optional[str] = None
        if save_session_id:
            safe_sid = "".join(c for c in save_session_id if c.isalnum() or c in ("-", "_"))[:64]
            if safe_sid:
                out_file = DEPTH_SNAPSHOT_DIR / f"{safe_sid}_depth.png"
                cv2.imwrite(str(out_file), depth_u8)
                snapshot_path = str(out_file)

        # Concave/convex facial relief statistics (nose center vs orbital/cheek depression)
        center_relief = float(np.mean(depth_smooth[int(ph * 0.42) : int(ph * 0.62), int(pw * 0.42) : int(pw * 0.58)]))
        orbit_relief = float(np.mean(depth_smooth[int(ph * 0.28) : int(ph * 0.42), int(pw * 0.24) : int(pw * 0.76)]))
        relief_contrast = round(max(0.0, center_relief - orbit_relief), 4)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        out: Dict[str, Any] = {
            "ok": True,
            "engine": f"depth-anything-v2-small-onnx+{normal_be}",
            "width": int(pw),
            "height": int(ph),
            "faceCropBounds": [round(float(v), 5) for v in crop_uv_bounds],
            "depthMapBase64": _encode_png_b64(depth_u8),
            "normalMapBase64": _encode_png_b64(normal_bgr),
            "depthSnapshotPath": snapshot_path,
            "reliefContrast": relief_contrast,
            "skinRgb255": skin_rgb_255,
            "normalMs": normal_ms,
            "normalBackend": normal_be,
            "bilateralMs": bilateral_ms,
            "bilateralBackend": bilateral_be,
            "inferenceMs": total_ms,
        }
        if return_raw_arrays:
            out["_depthUnit"] = depth_unit
            out["_depthSmooth"] = depth_smooth
            out["_cropRgb"] = crop_rgb_u8
        return out

    estimate_depth_and_normal_from_bgr = estimate_from_bgr

    def estimate_from_base64(
        self,
        image_b64: str,
        landmarks_norm: Optional[List[Dict[str, float]]] = None,
        normal_strength: float = 5.5,
        save_session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        bgr = _decode_b64_bgr(image_b64)
        if bgr is None:
            return {"ok": False, "error": "Invalid base64 image"}
        return self.estimate_from_bgr(
            bgr,
            landmarks_norm=landmarks_norm,
            normal_strength=normal_strength,
            save_session_id=save_session_id,
        )


depth_service = DepthAnythingV2Service()
