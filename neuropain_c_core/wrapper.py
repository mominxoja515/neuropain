"""
Zero-copy Python ctypes wrapper for the NeuroPain AI Hybrid CUDA C (libneuropain_cuda.so)
+ OpenMP CPU C (libneuropain_core.so) acceleration core.
"""

from __future__ import annotations

import atexit
import ctypes
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

CORE_ROOT = Path(__file__).resolve().parent
BUILD_DIR = CORE_ROOT / "build"
CPU_LIB_PATH = BUILD_DIR / "libneuropain_core.so"
CUDA_LIB_PATH = BUILD_DIR / "libneuropain_cuda.so"

# Safe 1 GB VRAM cap for NVIDIA MX130 (2 GB VRAM total) so WebGL/OS + ONNX Runtime coexist stably
MX130_CUDA_MEM_LIMIT_BYTES = 1024 * 1024 * 1024


def get_ort_providers_mx130(mem_limit_bytes: int = MX130_CUDA_MEM_LIMIT_BYTES) -> List[Any]:
    """
    Build ONNX Runtime provider list prioritizing CUDAExecutionProvider (1 GB VRAM cap for MX130)
    when compiled into onnxruntime, falling back seamlessly to CPUExecutionProvider.
    """
    try:
        import onnxruntime as ort

        avail = set(ort.get_available_providers())
        providers: List[Any] = []
        if "CUDAExecutionProvider" in avail:
            providers.append(
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": 0,
                        "arena_extend_strategy": "kSameAsRequested",
                        "gpu_mem_limit": int(mem_limit_bytes),
                        "cudnn_conv_algo_search": "HEURISTIC",
                        "do_copy_in_default_stream": True,
                    },
                )
            )
        providers.append("CPUExecutionProvider")
        return providers
    except Exception:
        return ["CPUExecutionProvider"]


class NeuroPainCCore:
    """Zero-copy ctypes interface to OpenMP CPU C + optional CUDA C (sm_61/sm_50) kernels."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cpu_lib: Optional[ctypes.CDLL] = None
        self._cuda_lib: Optional[ctypes.CDLL] = None
        self._cuda_ready = False
        self._cpu_info = "unloaded"
        self._cuda_info = "not built (CPU OpenMP fallback active)"
        self._load_libraries()

    def _load_libraries(self) -> None:
        if CPU_LIB_PATH.exists():
            try:
                lib = ctypes.CDLL(str(CPU_LIB_PATH))
                self._bind_cpu_signatures(lib)
                self._cpu_lib = lib
                buf = ctypes.create_string_buffer(256)
                lib.neuropain_core_get_info(buf, 256)
                self._cpu_info = buf.value.decode("utf-8", errors="ignore")
            except Exception as exc:
                self._cpu_info = f"load_error: {exc}"

        if CUDA_LIB_PATH.exists():
            try:
                clib = ctypes.CDLL(str(CUDA_LIB_PATH))
                self._bind_cuda_signatures(clib)
                if clib.neuropain_cuda_is_available() == 1:
                    self._cuda_lib = clib
                    self._cuda_ready = True
                    buf = ctypes.create_string_buffer(256)
                    clib.neuropain_cuda_device_info(buf, 256)
                    self._cuda_info = buf.value.decode("utf-8", errors="ignore")
                    atexit.register(self.release_cuda)
                else:
                    self._cuda_info = "libneuropain_cuda.so built, no runtime GPU device"
            except Exception as exc:
                self._cuda_info = f"cuda_load_fallback: {exc}"

    @staticmethod
    def _bind_cpu_signatures(lib: ctypes.CDLL) -> None:
        f32_p = ctypes.POINTER(ctypes.c_float)
        u32_p = ctypes.POINTER(ctypes.c_uint32)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        i32_p = ctypes.POINTER(ctypes.c_int)

        lib.neuropain_core_get_info.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.neuropain_core_get_info.restype = ctypes.c_int

        lib.compute_3d_face_geometry.argtypes = [
            f32_p, ctypes.c_int, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, f32_p, f32_p,
        ]
        lib.compute_3d_face_geometry.restype = ctypes.c_int

        lib.laplacian_smooth_and_normals.argtypes = [
            f32_p, ctypes.c_int, u32_p, u32_p, f32_p, u32_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_float, f32_p,
        ]
        lib.laplacian_smooth_and_normals.restype = ctypes.c_int

        lib.compute_ear_and_tmj_metrics.argtypes = [
            f32_p, ctypes.c_int, ctypes.c_float, f32_p, f32_p,
        ]
        lib.compute_ear_and_tmj_metrics.restype = ctypes.c_int

        lib.fast_cosine_similarity_batch.argtypes = [
            f32_p, f32_p, ctypes.c_int, ctypes.c_int, f32_p,
        ]
        lib.fast_cosine_similarity_batch.restype = ctypes.c_int

        lib.depth_to_normal_cpu.argtypes = [
            f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, u8_p,
        ]
        lib.depth_to_normal_cpu.restype = ctypes.c_int

        lib.skin_rgb_roi_bilateral_cpu.argtypes = [
            u8_p, f32_p, ctypes.c_int, ctypes.c_int, i32_p,
            ctypes.c_float, ctypes.c_float, u8_p, f32_p, f32_p,
        ]
        lib.skin_rgb_roi_bilateral_cpu.restype = ctypes.c_int

    @staticmethod
    def _bind_cuda_signatures(lib: ctypes.CDLL) -> None:
        f32_p = ctypes.POINTER(ctypes.c_float)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        i32_p = ctypes.POINTER(ctypes.c_int)

        lib.neuropain_cuda_is_available.argtypes = []
        lib.neuropain_cuda_is_available.restype = ctypes.c_int

        lib.neuropain_cuda_device_info.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.neuropain_cuda_device_info.restype = ctypes.c_int

        lib.neuropain_cuda_depth_to_normal.argtypes = [
            f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, u8_p,
        ]
        lib.neuropain_cuda_depth_to_normal.restype = ctypes.c_int

        lib.neuropain_cuda_skin_rgb_roi_bilateral.argtypes = [
            u8_p, f32_p, ctypes.c_int, ctypes.c_int, i32_p,
            ctypes.c_float, ctypes.c_float, u8_p, f32_p, f32_p,
        ]
        lib.neuropain_cuda_skin_rgb_roi_bilateral.restype = ctypes.c_int

        lib.neuropain_cuda_release.argtypes = []
        lib.neuropain_cuda_release.restype = None

    @property
    def cpu_ready(self) -> bool:
        return self._cpu_lib is not None

    @property
    def cuda_ready(self) -> bool:
        return self._cuda_ready and self._cuda_lib is not None

    def status(self) -> Dict[str, Any]:
        return {
            "cpuCoreReady": self.cpu_ready,
            "cudaCoreReady": self.cuda_ready,
            "cpuInfo": self._cpu_info,
            "cudaInfo": self._cuda_info,
            "activeImageBackend": "cuda-sm61-persistent" if self.cuda_ready else "openmp-cpu-c",
            "ortProviders": [
                p[0] if isinstance(p, tuple) else p for p in get_ort_providers_mx130()
            ],
            "mx130VramCapMb": MX130_CUDA_MEM_LIMIT_BYTES // (1024 * 1024),
        }

    def release_cuda(self) -> None:
        if self._cuda_lib is not None:
            try:
                self._cuda_lib.neuropain_cuda_release()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Zero-copy kernel wrappers
    # ------------------------------------------------------------------
    def depth_to_normal(
        self,
        depth_unit: np.ndarray,
        strength: float = 5.5,
    ) -> Tuple[np.ndarray, float, str]:
        """
        Compute tangent-space RGB normal map [H x W x 3 uint8] from normalized depth [H x W float32].
        Automatically uses CUDA persistent-buffer kernel if available, else OpenMP CPU C kernel.
        """
        t0 = time.perf_counter()
        d = np.ascontiguousarray(depth_unit, dtype=np.float32)
        h, w = int(d.shape[0]), int(d.shape[1])
        out = np.empty((h, w, 3), dtype=np.uint8)

        d_ptr = d.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        o_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        if self.cuda_ready and self._cuda_lib is not None:
            with self._lock:
                rc = self._cuda_lib.neuropain_cuda_depth_to_normal(d_ptr, h, w, float(strength), o_ptr)
            if rc == 0:
                return out, (time.perf_counter() - t0) * 1000.0, "cuda-c"

        if self._cpu_lib is not None:
            rc = self._cpu_lib.depth_to_normal_cpu(d_ptr, h, w, float(strength), o_ptr)
            if rc == 0:
                return out, (time.perf_counter() - t0) * 1000.0, "openmp-c"

        # Pure NumPy emergency fallback
        gy, gx = np.gradient(d)
        nx = -gx * strength
        ny = gy * strength
        nz = np.ones_like(d, dtype=np.float32)
        inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
        out[..., 0] = np.clip((nx * inv * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        out[..., 1] = np.clip((ny * inv * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        out[..., 2] = np.clip((nz * inv * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        return out, (time.perf_counter() - t0) * 1000.0, "numpy-fallback"

    def skin_rgb_roi_bilateral(
        self,
        rgb_img: np.ndarray,
        depth_unit: np.ndarray,
        roi_box: Optional[Tuple[int, int, int, int]] = None,
        sigma_space: float = 2.0,
        sigma_color: float = 26.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, str]:
        """
        Edge-preserving 5x5 face-ROI bilateral filter on RGB + depth + inner-face skin RGB sampling.
        Returns (rgb_out, depth_out, skin_rgb3_255, elapsed_ms, backend_tag).
        """
        t0 = time.perf_counter()
        rgb = np.ascontiguousarray(rgb_img, dtype=np.uint8)
        dep = np.ascontiguousarray(depth_unit, dtype=np.float32)
        h, w = int(dep.shape[0]), int(dep.shape[1])

        rgb_out = np.empty_like(rgb)
        dep_out = np.empty_like(dep)
        skin_rgb = np.zeros(3, dtype=np.float32)

        roi_arr = (
            np.ascontiguousarray(roi_box, dtype=np.int32)
            if roi_box is not None
            else np.array([0, 0, w, h], dtype=np.int32)
        )

        r_in_p = rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        d_in_p = dep.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        roi_p = roi_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        r_out_p = rgb_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        d_out_p = dep_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        s_out_p = skin_rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        if self.cuda_ready and self._cuda_lib is not None:
            with self._lock:
                rc = self._cuda_lib.neuropain_cuda_skin_rgb_roi_bilateral(
                    r_in_p, d_in_p, h, w, roi_p, float(sigma_space), float(sigma_color),
                    r_out_p, d_out_p, s_out_p,
                )
            if rc == 0:
                return rgb_out, dep_out, skin_rgb, (time.perf_counter() - t0) * 1000.0, "cuda-c"

        if self._cpu_lib is not None:
            rc = self._cpu_lib.skin_rgb_roi_bilateral_cpu(
                r_in_p, d_in_p, h, w, roi_p, float(sigma_space), float(sigma_color),
                r_out_p, d_out_p, s_out_p,
            )
            if rc == 0:
                return rgb_out, dep_out, skin_rgb, (time.perf_counter() - t0) * 1000.0, "openmp-c"

        skin_rgb[:] = np.array([208.0, 166.0, 142.0], dtype=np.float32)
        return rgb.copy(), dep.copy(), skin_rgb, (time.perf_counter() - t0) * 1000.0, "numpy-fallback"

    def compute_3d_face_geometry(
        self,
        landmarks: np.ndarray,
        video_aspect: float = 16.0 / 9.0,
        z_depth_gain: float = 1.0,
        cheek_puff: float = 0.0,
        cheek_squint_l: float = 0.0,
        cheek_squint_r: float = 0.0,
        mouth_pucker: float = 0.0,
        depth_map: Optional[np.ndarray] = None,
        depth_strength: float = 0.18,
        crop_bounds: Optional[Tuple[float, float, float, float]] = None,
    ) -> np.ndarray:
        lms = np.ascontiguousarray(landmarks, dtype=np.float32)
        n_verts = int(lms.shape[0])
        out = np.empty((n_verts, 3), dtype=np.float32)
        if self._cpu_lib is None:
            return out

        f32_p = ctypes.POINTER(ctypes.c_float)
        d_ptr = ctypes.cast(0, f32_p)
        dh, dw = 0, 0
        if depth_map is not None:
            dm = np.ascontiguousarray(depth_map, dtype=np.float32)
            dh, dw = int(dm.shape[0]), int(dm.shape[1])
            d_ptr = dm.ctypes.data_as(f32_p)

        c_ptr = ctypes.cast(0, f32_p)
        if crop_bounds is not None:
            cb = np.ascontiguousarray(crop_bounds, dtype=np.float32)
            c_ptr = cb.ctypes.data_as(f32_p)

        self._cpu_lib.compute_3d_face_geometry(
            lms.ctypes.data_as(f32_p),
            n_verts,
            float(video_aspect),
            float(z_depth_gain),
            float(cheek_puff),
            float(cheek_squint_l),
            float(cheek_squint_r),
            float(mouth_pucker),
            d_ptr,
            dh,
            dw,
            float(depth_strength),
            c_ptr,
            out.ctypes.data_as(f32_p),
        )
        return out

    def laplacian_smooth_and_normals(
        self,
        positions: np.ndarray,
        adj_offsets: Optional[np.ndarray],
        adj_neighbors: Optional[np.ndarray],
        vertex_weights: Optional[np.ndarray],
        triangles: np.ndarray,
        passes: int = 1,
        lambda_val: float = 0.25,
    ) -> Tuple[np.ndarray, np.ndarray]:
        pos = np.ascontiguousarray(positions, dtype=np.float32)
        n_verts = int(pos.shape[0])
        tris = np.ascontiguousarray(triangles, dtype=np.uint32)
        n_tris = int(tris.shape[0]) if tris.ndim == 2 else int(tris.size // 3)
        normals = np.empty((n_verts, 3), dtype=np.float32)
        if self._cpu_lib is None:
            normals[:, 2] = 1.0
            return pos, normals

        f32_p = ctypes.POINTER(ctypes.c_float)
        u32_p = ctypes.POINTER(ctypes.c_uint32)
        off_p = (
            np.ascontiguousarray(adj_offsets, dtype=np.uint32).ctypes.data_as(u32_p)
            if adj_offsets is not None
            else ctypes.cast(0, u32_p)
        )
        nb_p = (
            np.ascontiguousarray(adj_neighbors, dtype=np.uint32).ctypes.data_as(u32_p)
            if adj_neighbors is not None
            else ctypes.cast(0, u32_p)
        )
        w_p = (
            np.ascontiguousarray(vertex_weights, dtype=np.float32).ctypes.data_as(f32_p)
            if vertex_weights is not None
            else ctypes.cast(0, f32_p)
        )

        self._cpu_lib.laplacian_smooth_and_normals(
            pos.ctypes.data_as(f32_p),
            n_verts,
            off_p,
            nb_p,
            w_p,
            tris.ctypes.data_as(u32_p),
            n_tris,
            int(passes),
            float(lambda_val),
            normals.ctypes.data_as(f32_p),
        )
        return pos, normals

    def compute_ear_and_tmj_metrics(
        self,
        landmarks: np.ndarray,
        video_aspect: float = 16.0 / 9.0,
    ) -> Dict[str, Any]:
        lms = np.ascontiguousarray(landmarks, dtype=np.float32)
        n_verts = int(lms.shape[0])
        metrics = np.zeros(16, dtype=np.float32)
        sig8 = np.zeros(8, dtype=np.float32)
        if self._cpu_lib is not None and n_verts >= 468:
            f32_p = ctypes.POINTER(ctypes.c_float)
            self._cpu_lib.compute_ear_and_tmj_metrics(
                lms.ctypes.data_as(f32_p),
                n_verts,
                float(video_aspect),
                metrics.ctypes.data_as(f32_p),
                sig8.ctypes.data_as(f32_p),
            )
        status_map = {0: "balanced", 1: "mild_tilt", 2: "asymmetric"}
        return {
            "leftEarToTmjMm": round(float(metrics[0]), 1),
            "rightEarToTmjMm": round(float(metrics[1]), 1),
            "earToTmjAsymmetryPct": round(float(metrics[2]), 1),
            "interAuricularTiltDeg": round(float(metrics[3]), 1),
            "headPostureShiftPct": round(float(metrics[4]), 1),
            "earHeightRatio": round(float(metrics[5]), 3),
            "chinDeviationMm": round(float(metrics[6]), 1),
            "chinDeviationPct": round(float(metrics[7]), 1),
            "rightEarAnchor": [round(float(metrics[8]), 4), round(float(metrics[9]), 4), round(float(metrics[10]), 4)],
            "leftEarAnchor": [round(float(metrics[11]), 4), round(float(metrics[12]), 4), round(float(metrics[13]), 4)],
            "earScale": round(float(metrics[14]), 3),
            "earAlignmentStatus": status_map.get(int(round(float(metrics[15]))), "balanced"),
            "earProfileSignature": [round(float(x), 5) for x in sig8.tolist()],
            "engine": "libneuropain_core.so (OpenMP C)",
        }

    def fast_cosine_similarity_batch(
        self,
        query: np.ndarray,
        gallery: np.ndarray,
    ) -> np.ndarray:
        """Fast OpenMP + SIMD batch cosine similarity against [N x D] Face ID gallery."""
        q = np.ascontiguousarray(query, dtype=np.float32).reshape(-1)
        g = np.ascontiguousarray(gallery, dtype=np.float32)
        if g.ndim == 1:
            g = g.reshape(1, -1)
        count, dim = int(g.shape[0]), int(g.shape[1])
        if count == 0 or q.size != dim:
            return np.zeros(count, dtype=np.float32)

        out = np.empty(count, dtype=np.float32)
        if self._cpu_lib is not None:
            f32_p = ctypes.POINTER(ctypes.c_float)
            rc = self._cpu_lib.fast_cosine_similarity_batch(
                q.ctypes.data_as(f32_p),
                g.ctypes.data_as(f32_p),
                count,
                dim,
                out.ctypes.data_as(f32_p),
            )
            if rc == 0:
                return out

        q_n = np.linalg.norm(q) + 1e-12
        g_n = np.linalg.norm(g, axis=1) + 1e-12
        return np.clip((g @ q) / (g_n * q_n), -1.0, 1.0).astype(np.float32)


_SINGLETON: Optional[NeuroPainCCore] = None
_SINGLETON_LOCK = threading.Lock()


def get_c_core() -> NeuroPainCCore:
    global _SINGLETON
    if _SINGLETON is None:
        with _SINGLETON_LOCK:
            if _SINGLETON is None:
                _SINGLETON = NeuroPainCCore()
    return _SINGLETON
