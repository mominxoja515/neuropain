"""
ROS 2 Node 5: web_bridge_node + Unified ROS2GraphRuntime
Bridges all 5 decoupled ROS 2 nodes to the Next.js / Three.js WebGL frontend via
`ws://localhost:8000/ws` without blocking real-time rendering.
"""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from typing import Any, Dict, Optional

from neuropain_c_core.wrapper import get_c_core

from .camera_node import CameraNode
from .depth_ai_node import DepthAINode
from .history_db_node import HistoryDBNode
from .middleware import RCLPY_AVAILABLE, ROS2Message, ROS2Node, TopicBus
from .vision_c_core_node import VisionCCoreNode


class WebBridgeNode(ROS2Node):
    """Non-blocking WebSocket topic & RPC bridge between ROS 2 nodes and Three.js frontend (`ws://localhost:8000/ws`)."""

    def __init__(self, bus: TopicBus, camera_node: CameraNode) -> None:
        super().__init__("web_bridge_node", bus)
        self._camera_node = camera_node
        self._clients_lock = threading.Lock()
        self._clients: Dict[str, Dict[str, Any]] = {}
        self._messages_streamed = 0

        for topic in (
            "/camera/camera_info",
            "/face/mesh_3d",
            "/face/pose_90",
            "/ear/metrics",
            "/face/depth_normal",
            "/face/skin_rgb",
        ):
            self.create_subscription(topic, self._on_topic_message, async_latest_only=False)

    def register_ws_client(self, loop: asyncio.AbstractEventLoop) -> TupleQueueEntry:
        cid = f"ws-{uuid.uuid4().hex[:8]}"
        q: asyncio.Queue = asyncio.Queue(maxsize=24)
        with self._clients_lock:
            self._clients[cid] = {"loop": loop, "queue": q}
        return cid, q

    def unregister_ws_client(self, cid: str) -> None:
        with self._clients_lock:
            self._clients.pop(cid, None)

    def _enqueue_for_client(self, entry: Dict[str, Any], payload: Dict[str, Any]) -> None:
        loop: asyncio.AbstractEventLoop = entry["loop"]
        q: asyncio.Queue = entry["queue"]

        def _put() -> None:
            if q.full():
                try:
                    q.get_nowait()  # Best-effort Sensor QoS: drop oldest queued packet, never stall UI!
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                pass

        try:
            loop.call_soon_threadsafe(_put)
        except RuntimeError:
            pass

    def _on_topic_message(self, msg: ROS2Message) -> None:
        # Strip non-JSON NumPy arrays before serializing across WebSocket
        clean_payload = {
            k: v
            for k, v in msg.payload.items()
            if k not in ("bgr", "depthArray", "_depthUnit", "_cropRgb")
        }
        target_cid = clean_payload.pop("clientId", None)
        envelope = {
            "type": "topic",
            "topic": msg.topic,
            "seq": msg.header.seq,
            "stamp": msg.header.stamp,
            "data": clean_payload,
        }

        with self._clients_lock:
            if target_cid and target_cid in self._clients:
                targets = [self._clients[target_cid]]
            else:
                targets = list(self._clients.values())

        for entry in targets:
            self._enqueue_for_client(entry, envelope)
            self._messages_streamed += 1

    def handle_ws_inbound(self, cid: str, raw_msg: Dict[str, Any], runtime_status_fn) -> Optional[Dict[str, Any]]:
        mtype = str(raw_msg.get("type") or "frame")

        if mtype == "ping":
            return {"type": "pong", "stamp": raw_msg.get("stamp")}

        if mtype == "status":
            return {"type": "status", "data": runtime_status_fn()}

        if mtype == "service":
            srv = str(raw_msg.get("service") or "")
            req_id = raw_msg.get("requestId")
            res = self.call_service(srv, raw_msg.get("payload") or {})
            return {
                "type": "service_response",
                "service": srv,
                "requestId": req_id,
                "data": res,
            }

        if mtype == "frame":
            self._camera_node.ingest_frame(
                image_b64=raw_msg.get("imageBase64"),
                landmarks=raw_msg.get("landmarks"),
                blendshapes=raw_msg.get("blendshapes"),
                video_aspect=float(raw_msg.get("videoAspect", 16.0 / 9.0)),
                z_depth_gain=float(raw_msg.get("zDepthGain", 1.0)),
                yaw_hint=float(raw_msg.get("yawHint", 0.0)),
                request_depth=bool(raw_msg.get("requestDepth", False)),
                request_pose_90=bool(raw_msg.get("requestPose90", False)),
                request_mesh=bool(raw_msg.get("requestMesh", False)),
                source=str(raw_msg.get("source") or "browser_webrtc"),
                client_id=cid,
            )
            return None

        return {"type": "error", "error": f"Unknown web_bridge_node message type: {mtype}"}

    def health(self) -> Dict[str, Any]:
        h = super().health()
        with self._clients_lock:
            h["connectedClients"] = len(self._clients)
        h["messagesStreamed"] = self._messages_streamed
        return h


TupleQueueEntry = tuple[str, asyncio.Queue]


class ROS2GraphRuntime:
    """Singleton orchestrator owning all 5 decoupled NeuroPain AI ROS 2 nodes."""

    def __init__(self) -> None:
        self.bus = TopicBus()
        self.camera_node = CameraNode(self.bus)
        self.vision_node = VisionCCoreNode(self.bus)
        self.depth_node = DepthAINode(self.bus)
        self.history_node = HistoryDBNode(self.bus)
        self.web_bridge_node = WebBridgeNode(self.bus, self.camera_node)
        self.nodes = [
            self.camera_node,
            self.vision_node,
            self.depth_node,
            self.history_node,
            self.web_bridge_node,
        ]

    def bind_engines(
        self,
        face3d_engine: Any = None,
        depth_service: Any = None,
        db_path: Any = None,
    ) -> None:
        if face3d_engine is not None:
            self.vision_node.bind_face3d_engine(face3d_engine)
        if depth_service is not None:
            self.depth_node.bind_depth_service(depth_service)
        if db_path is not None:
            self.history_node.bind_db_path(db_path)

    def status(self) -> Dict[str, Any]:
        return {
            "mode": "native-rclpy" if RCLPY_AVAILABLE else "ros2-lightweight-graph",
            "nodeCount": len(self.nodes),
            "nodes": {n.name: n.health() for n in self.nodes},
            "topics": self.bus.list_topics(),
            "services": self.bus.list_services(),
            "cCore": get_c_core().status(),
        }

    def shutdown(self) -> None:
        for n in self.nodes:
            n.shutdown()
        get_c_core().release_cuda()


_RUNTIME: Optional[ROS2GraphRuntime] = None
_RUNTIME_LOCK = threading.Lock()


def get_ros2_runtime() -> ROS2GraphRuntime:
    global _RUNTIME
    if _RUNTIME is None:
        with _RUNTIME_LOCK:
            if _RUNTIME is None:
                _RUNTIME = ROS2GraphRuntime()
    return _RUNTIME
