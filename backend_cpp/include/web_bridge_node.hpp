#pragma once

#include "biometrics_telemetry_node.hpp"
#include "camera_node.hpp"
#include "depth_ai_node.hpp"
#include "history_db_node.hpp"
#include "ros2_bus.hpp"
#include "vision_c_core_node.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace neuropain {

/**
 * ROS 2 Node 6: web_bridge_node
 * Native multi-threaded C++20 POSIX HTTP/1.1 + RFC 6455 WebSocket Server on port 8000.
 * Zero Python GIL / zero FastAPI / zero Uvicorn overhead!
 *
 * Exposes 100% of REST & WebSocket contracts expected by Next.js / Three.js (`localhost:3000`):
 *   WebSockets:
 *     - WS /ws                       (ROS 2 Pub/Sub JSON + optional binary Float32Array NP3D + RPC)
 *     - WS /ws/depth                 (Depth Anything V2 Small ONNX + Sobel Normal streaming)
 *     - WS /ws/face3d                (3DDFA_V2 calibration + 6DRepNet 0°-±90° profile tracking)
 *     - WS /ws/camera/{session_id}   (Wireless Mobile HD Camera binary JPEG & WebRTC signaling relay)
 *   HTTP REST:
 *     - GET  /api/health
 *     - GET  /api/ros2/status
 *     - POST /api/ros2/service/{name}
 *     - GET/POST/DELETE /api/history (+ DELETE /api/history/{id})
 *     - POST /api/analyze-frames
 *     - GET  /api/biometric/age-status
 *     - POST /api/biometric/estimate-age
 *     - POST /api/research/analyze-video
 *     - GET  /api/depth/status
 *     - POST /api/depth/estimate
 *     - GET  /api/face3d/status
 *     - POST /api/face3d/calibrate
 *     - POST /api/ai-diagnosis
 *     - GET  /api/network-info
 *     - GET  /api/mobile-url
 *     - GET  /mobile-cam
 */
class WebBridgeNode {
public:
    WebBridgeNode(
        ROS2TopicBus& bus,
        CameraNode& camera_node,
        VisionCCoreNode& vision_node,
        DepthAINode& depth_node,
        BiometricsTelemetryNode& biometrics_node,
        HistoryDBNode& history_node
    );
    ~WebBridgeNode();

    bool start(const std::string& host, int port);
    void stop();

    Json ros2_status() const;
    Json health_endpoint() const;
    Json c_core_status() const;
    Json health() const;
    std::string name() const { return "web_bridge_node"; }

private:
    struct OutboundFrame {
        bool is_binary = false;
        std::string text;
        std::shared_ptr<const std::vector<uint8_t>> binary;
    };

    struct WsClient {
        std::string id;
        int fd = -1;
        std::mutex write_mu;
        std::mutex q_mu;
        std::condition_variable q_cv;
        std::deque<OutboundFrame> queue;
        bool closed = false;
        std::thread writer_thread;
    };

    struct MobileCamPeer {
        int fd = -1;
        bool is_mobile = false;
        std::mutex write_mu;
        std::atomic<bool> alive{true};
    };

    struct MobileCamRoom {
        std::vector<std::shared_ptr<MobileCamPeer>> desktops;
        std::vector<std::shared_ptr<MobileCamPeer>> mobiles;
        Json mobile_meta = Json::object();
    };

    struct HttpRequest {
        std::string method;
        std::string raw_target;
        std::string path;
        std::map<std::string, std::string> query;
        std::map<std::string, std::string> headers; // lowercased header names
        std::string body;
    };

    void accept_loop();
    void handle_connection(int client_fd);
    bool read_http_request(int fd, HttpRequest& req);
    void handle_http_request(int fd, const HttpRequest& req);

    // WebSocket endpoint handlers
    void handle_ws_ros2(int fd);
    void handle_ws_depth(int fd);
    void handle_ws_face3d(int fd);
    void handle_ws_mobile_cam(int fd, const std::string& session_id, const std::string& role);
    void handle_ws_v4l2_preview(int fd);

    // ROS 2 topic fanout to `/ws` clients
    void on_topic_message(const std::shared_ptr<const TopicMessage>& msg);
    void enqueue_client_frame(const std::shared_ptr<WsClient>& client, OutboundFrame frame);
    Json handle_ros2_ws_inbound(const std::string& client_id, const Json& msg);

    // Mobile camera room broadcast
    void broadcast_mobile_peer_status(const std::string& session_id);

    // AI diagnosis proxy via libcurl
    Json handle_ai_diagnosis(const Json& req) const;

    // Multipart upload helper for /api/research/analyze-video
    Json handle_research_video_upload(const HttpRequest& req);

    ROS2TopicBus& bus_;
    CameraNode& camera_node_;
    VisionCCoreNode& vision_node_;
    DepthAINode& depth_node_;
    BiometricsTelemetryNode& biometrics_node_;
    HistoryDBNode& history_node_;

    std::string bind_host_ = "0.0.0.0";
    int bind_port_ = 8000;
    int listen_fd_ = -1;
    std::atomic<bool> running_{false};
    std::thread accept_thread_;

    mutable std::mutex clients_mu_;
    std::map<std::string, std::shared_ptr<WsClient>> ws_clients_;
    std::atomic<uint64_t> client_seq_{0};
    std::atomic<uint64_t> messages_streamed_{0};
    std::atomic<uint64_t> http_requests_served_{0};

    std::mutex rooms_mu_;
    std::map<std::string, MobileCamRoom> camera_rooms_;
    double start_time_sec_ = 0.0;
};

} // namespace neuropain
