"""
ROS 2 Node 3: depth_ai_node
Subscribes (async latest-only, non-blocking): /camera/image_raw
Publishes:
  - /face/depth_normal (Depth Anything V2 Small ONNX + CUDA/OpenMP C Sobel Normal Map)
  - /face/skin_rgb     (Bilateral-filtered real RGB skin tone zones sampled from face ROI)
"""

from __future__ import annotations

import base64
import time
from typing import Any, Dict, Optional

import cv2
import numpy as np

from neuropain_c_core.wrapper import get_c_core

from .middleware import ROS2Message, ROS2Node, TopicBus


def _encode_png_b64(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


class DepthAINode(ROS2Node):
    """Asynchronous Depth Anything V2 + CUDA/OpenMP C bilateral & Sobel normal map node."""

    def __init__(self, bus: TopicBus, depth_service: Any = None) -> None:
        super().__init__("depth_ai_node", bus)
        self._c_core = get_c_core()
        self._depth_service = depth_service
        self._last_run_ts = 0.0
        self._inferences = 0
        self._last_latency_ms = 0.0
        self._last_skin_rgb = [208.0, 166.0, 142.0]

        self.pub_depth_normal = self.create_publisher("/face/depth_normal")
        self.pub_skin_rgb = self.create_publisher("/face/skin_rgb")

        # Crucial: async_latest_only=True guarantees Depth AI NEVER blocks camera/3D rendering!
        self.create_subscription("/camera/image_raw", self._on_camera_frame, async_latest_only=True)

    def bind_depth_service(self, depth_service: Any) -> None:
        self._depth_service = depth_service

    def _on_camera_frame(self, msg: ROS2Message) -> None:
        p = msg.payload
        if not p.get("requestDepth"):
            return
        bgr = p.get("bgr")
        if bgr is None or self._depth_service is None:
            return

        # Enforce minimum 240 ms cadence on MX130/CPU so inference never saturates resources
        now = time.perf_counter()
        if now - self._last_run_ts < 0.24:
            return
        self._last_run_ts = now

        client_id = p.get("clientId")
        landmarks = p.get("landmarks")
        t0 = time.perf_counter()

        try:
            res = self._depth_service.estimate_depth_and_normal_from_bgr(
                bgr,
                landmarks_norm=landmarks,
                normal_strength=5.6,
                return_raw_arrays=True,
            )
        except Exception as exc:
            print(f"[ROS2:depth_ai_node] depth error: {exc}")
            return

        if not res or not res.get("ok"):
            return

        self._inferences += 1
        depth_arr: Optional[np.ndarray] = res.pop("_depthUnit", None)
        depth_smooth: Optional[np.ndarray] = res.pop("_depthSmooth", None)
        crop_rgb: Optional[np.ndarray] = res.pop("_cropRgb", None)

        skin_rgb_255 = res.get("skinRgb255") or [208.0, 166.0, 142.0]
        bilateral_ms = float(res.get("bilateralMs") or 0.0)
        bilateral_be = str(res.get("bilateralBackend") or "skipped")

        # If depth_service did not already run the C/CUDA bilateral + Sobel kernels, execute them here
        if (depth_smooth is None or not res.get("normalBackend")) and depth_arr is not None and crop_rgb is not None:
            h, w = depth_arr.shape[:2]
            roi = (int(w * 0.08), int(h * 0.08), int(w * 0.92), int(h * 0.92))
            _, depth_smooth, skin_rgb_arr, bilateral_ms, bilateral_be = (
                self._c_core.skin_rgb_roi_bilateral(crop_rgb, depth_arr, roi, sigma_space=2.0, sigma_color=26.0)
            )
            skin_rgb_255 = [round(float(x), 1) for x in skin_rgb_arr.tolist()]
            normal_rgb, normal_ms, normal_be = self._c_core.depth_to_normal(depth_smooth, strength=5.8)
            normal_bgr = cv2.cvtColor(normal_rgb, cv2.COLOR_RGB2BGR)
            res["normalMapBase64"] = _encode_png_b64(normal_bgr)
            res["normalMs"] = round(normal_ms, 2)
            res["normalBackend"] = normal_be
            res["bilateralMs"] = round(bilateral_ms, 2)
            res["bilateralBackend"] = bilateral_be
            res["skinRgb255"] = skin_rgb_255

        self._last_skin_rgb = list(skin_rgb_255)
        if depth_smooth is not None:
            res["depthArray"] = depth_smooth

        self._last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        res["clientId"] = client_id
        res["nodeLatencyMs"] = self._last_latency_ms
        self.pub_depth_normal.publish(res)

        self.pub_skin_rgb.publish(
            {
                "clientId": client_id,
                "skinRgb255": skin_rgb_255,
                "skinRgbNorm": [round(float(c) / 255.0, 4) for c in skin_rgb_255],
                "bilateralMs": round(bilateral_ms, 2),
                "backend": bilateral_be,
            }
        )

    def health(self) -> Dict[str, Any]:
        h = super().health()
        h["inferences"] = self._inferences
        h["lastLatencyMs"] = self._last_latency_ms
        h["cCoreBackend"] = self._c_core.status()["activeImageBackend"]
        h["lastSkinRgb255"] = self._last_skin_rgb
        return h
