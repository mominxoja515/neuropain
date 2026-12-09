"""
ROS 2 Node 1: camera_node
Publishes:
  - /camera/image_raw   (timestamped frame, optional landmarks/blendshapes, source metadata)
  - /camera/camera_info (resolution, aspect ratio, lighting luminance, distance status)
"""

from __future__ import annotations

import base64
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from .middleware import ROS2Node, TopicBus


def _decode_frame_bgr(image_b64: str) -> Optional[np.ndarray]:
    if not image_b64:
        return None
    raw = image_b64.split(",", 1)[-1].strip()
    try:
        arr = np.frombuffer(base64.b64decode(raw), dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


class CameraNode(ROS2Node):
    """Ingests webcam / phone-bridge frames, evaluates lighting & distance, and publishes ROS 2 camera topics."""

    def __init__(self, bus: TopicBus) -> None:
        super().__init__("camera_node", bus)
        self.pub_image_raw = self.create_publisher("/camera/image_raw")
        self.pub_camera_info = self.create_publisher("/camera/camera_info")
        self._frame_count = 0
        self._last_info: Dict[str, Any] = {
            "width": 1280,
            "height": 720,
            "aspect": round(16.0 / 9.0, 4),
            "meanLuminance": 120.0,
            "lightingOk": True,
            "distanceOk": True,
            "source": "browser_webrtc",
        }

    def ingest_frame(
        self,
        image_b64: Optional[str] = None,
        bgr: Optional[np.ndarray] = None,
        landmarks: Optional[List[Dict[str, float]]] = None,
        blendshapes: Optional[Dict[str, float]] = None,
        video_aspect: float = 16.0 / 9.0,
        z_depth_gain: float = 1.0,
        yaw_hint: float = 0.0,
        request_depth: bool = False,
        request_pose_90: bool = False,
        request_mesh: bool = False,
        source: str = "browser_webrtc",
        client_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Decode (if needed), check lighting/distance, and publish /camera/image_raw + /camera/camera_info."""
        self._frame_count += 1
        frame_bgr = bgr if bgr is not None else (_decode_frame_bgr(image_b64) if image_b64 else None)

        h, w = (int(frame_bgr.shape[0]), int(frame_bgr.shape[1])) if frame_bgr is not None else (720, 1280)
        aspect = float(w) / max(float(h), 1.0) if frame_bgr is not None else float(video_aspect)

        mean_lum = 120.0
        lighting_ok = True
        if frame_bgr is not None:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            mean_lum = float(np.mean(gray))
            lighting_ok = 46.0 <= mean_lum <= 242.0

        distance_ok = True
        face_height_ratio = 0.44
        if landmarks and len(landmarks) >= 468:
            ys = [float(p.get("y", 0.5)) for p in landmarks[:468]]
            face_height_ratio = max(0.05, max(ys) - min(ys))
            distance_ok = 0.24 <= face_height_ratio <= 0.72

        cam_info = {
            "seq": self._frame_count,
            "timestamp": time.time(),
            "width": w,
            "height": h,
            "aspect": round(aspect, 4),
            "meanLuminance": round(mean_lum, 1),
            "lightingOk": lighting_ok,
            "distanceOk": distance_ok,
            "faceHeightRatio": round(face_height_ratio, 3),
            "source": source,
        }
        self._last_info = cam_info
        self.pub_camera_info.publish(cam_info)

        self.pub_image_raw.publish(
            {
                "seq": self._frame_count,
                "bgr": frame_bgr,
                "imageBase64": image_b64,
                "width": w,
                "height": h,
                "aspect": aspect,
                "landmarks": landmarks,
                "blendshapes": blendshapes or {},
                "zDepthGain": float(z_depth_gain),
                "yawHint": float(yaw_hint),
                "requestDepth": bool(request_depth),
                "requestPose90": bool(request_pose_90),
                "requestMesh": bool(request_mesh),
                "clientId": client_id,
                "lightingOk": lighting_ok,
                "distanceOk": distance_ok,
            }
        )
        return cam_info

    def health(self) -> Dict[str, Any]:
        h = super().health()
        h["framesPublished"] = self._frame_count
        h["lastCameraInfo"] = self._last_info
        return h
