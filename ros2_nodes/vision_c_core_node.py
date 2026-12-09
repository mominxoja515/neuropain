"""
ROS 2 Node 2: vision_c_core_node
Subscribes: /camera/image_raw
Publishes:
  - /face/mesh_3d  (OpenMP C compute_3d_face_geometry + cheekPuff + DepthV2 normal displacement)
  - /face/pose_90  (Unified 0°–±90° hybrid pose: MediaPipe <35° SLERP <-> 6DRepNet/3DDFA >=35°)
  - /ear/metrics   (OpenMP C compute_ear_and_tmj_metrics: L/R ear-TMJ mm, tilt, anchors, 8-D sig)
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional

import numpy as np

from neuropain_c_core.wrapper import get_c_core

from .middleware import ROS2Message, ROS2Node, TopicBus


class VisionCCoreNode(ROS2Node):
    """High-rate OpenMP C 3D face geometry, ear/TMJ metrics, and 0°–±90° profile pose node."""

    def __init__(self, bus: TopicBus, face3d_engine: Any = None) -> None:
        super().__init__("vision_c_core_node", bus)
        self._c_core = get_c_core()
        self._face3d_engine = face3d_engine
        self._pose_lock = threading.Lock()
        self._last_profile_req_ts = 0.0
        self._last_depth_unit: Optional[np.ndarray] = None
        self._last_crop_bounds = (0.22, 0.10, 0.78, 0.86)
        self._last_ear_metrics: Optional[Dict[str, Any]] = None
        self._last_pose: Optional[Dict[str, Any]] = None
        self._processed = 0

        self.pub_mesh_3d = self.create_publisher("/face/mesh_3d")
        self.pub_pose_90 = self.create_publisher("/face/pose_90")
        self.pub_ear_metrics = self.create_publisher("/ear/metrics")

        self.create_subscription("/camera/image_raw", self._on_camera_frame, async_latest_only=False)
        self.create_subscription("/face/depth_normal", self._on_depth_update, async_latest_only=False)

    def bind_face3d_engine(self, engine: Any) -> None:
        self._face3d_engine = engine

    def _on_depth_update(self, msg: ROS2Message) -> None:
        p = msg.payload
        if isinstance(p.get("depthArray"), np.ndarray):
            self._last_depth_unit = p["depthArray"]
        bounds = p.get("faceCropBounds")
        if isinstance(bounds, (list, tuple)) and len(bounds) == 4:
            self._last_crop_bounds = tuple(float(x) for x in bounds)  # type: ignore[assignment]

    def _on_camera_frame(self, msg: ROS2Message) -> None:
        p = msg.payload
        self._processed += 1
        client_id = p.get("clientId")
        landmarks = p.get("landmarks")
        aspect = float(p.get("aspect", 16.0 / 9.0))
        bs = p.get("blendshapes") or {}
        z_gain = float(p.get("zDepthGain", 1.0))
        yaw_hint = float(p.get("yawHint", 0.0))

        # 1. C-Accelerated 3D Face Geometry + Ear & TMJ Metrics (< 1 ms in libneuropain_core.so!)
        if landmarks and len(landmarks) >= 468:
            t0 = time.perf_counter()
            n_lm = min(478, len(landmarks))
            lms_arr = np.empty((n_lm, 3), dtype=np.float32)
            for i in range(n_lm):
                pt = landmarks[i]
                lms_arr[i, 0] = float(pt.get("x", 0.5))
                lms_arr[i, 1] = float(pt.get("y", 0.5))
                lms_arr[i, 2] = float(pt.get("z", 0.0))

            ear_metrics = self._c_core.compute_ear_and_tmj_metrics(lms_arr, video_aspect=aspect)
            ear_metrics["clientId"] = client_id
            ear_metrics["computeMs"] = round((time.perf_counter() - t0) * 1000.0, 3)
            self._last_ear_metrics = ear_metrics
            self.pub_ear_metrics.publish(ear_metrics)

            if p.get("requestMesh"):
                t_m = time.perf_counter()
                pos3d = self._c_core.compute_3d_face_geometry(
                    lms_arr,
                    video_aspect=aspect,
                    z_depth_gain=z_gain,
                    cheek_puff=float(bs.get("cheekPuff", 0.0)),
                    cheek_squint_l=float(bs.get("cheekSquintLeft", 0.0)),
                    cheek_squint_r=float(bs.get("cheekSquintRight", 0.0)),
                    mouth_pucker=float(bs.get("mouthPucker", 0.0)),
                    depth_map=self._last_depth_unit,
                    depth_strength=max(0.04, min(0.18, (z_gain - 0.55) * 0.28)),
                    crop_bounds=self._last_crop_bounds,
                )
                self.pub_mesh_3d.publish(
                    {
                        "clientId": client_id,
                        "vertexCount": int(pos3d.shape[0]),
                        "positions": np.round(pos3d, 4).ravel().tolist(),
                        "cheekPuff": round(float(bs.get("cheekPuff", 0.0)), 3),
                        "computeMs": round((time.perf_counter() - t_m) * 1000.0, 3),
                        "engine": "libneuropain_core.so (OpenMP C)",
                    }
                )

        # 2. Throttled 0°–±90° Profile Tracking via 6DRepNet + 3DDFA_V2 ONNX (async >= 160 ms gap)
        bgr = p.get("bgr")
        want_pose = bool(p.get("requestPose90")) or abs(yaw_hint) >= 31.0 or (bgr is not None and not landmarks)
        now = time.perf_counter()
        if want_pose and bgr is not None and self._face3d_engine is not None:
            if now - self._last_profile_req_ts >= 0.16:
                with self._pose_lock:
                    self._last_profile_req_ts = now
                    try:
                        pose = self._face3d_engine.track_profile_frame_bgr(bgr)
                    except Exception as exc:
                        pose = {"ok": False, "error": str(exc)}
                if pose.get("ok"):
                    pose["clientId"] = client_id
                    pose["mode"] = "backend_profile" if abs(float(pose.get("yaw", 0.0))) >= 32.0 else "mediapipe_frontal"
                    self._last_pose = pose
                    self.pub_pose_90.publish(pose)

    def health(self) -> Dict[str, Any]:
        h = super().health()
        h["framesProcessed"] = self._processed
        h["cCoreReady"] = self._c_core.cpu_ready
        h["lastEarStatus"] = self._last_ear_metrics.get("earAlignmentStatus") if self._last_ear_metrics else None
        return h
