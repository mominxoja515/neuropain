#pragma once

#include "ort_runtime.hpp"
#include "ros2_bus.hpp"

#include <array>
#include <atomic>
#include <mutex>
#include <string>
#include <vector>

namespace neuropain {

/**
 * ROS 2 Node 3: depth_ai_node
 * Dedicated async latest-only worker thread (5-8 Hz throttled, never blocks 60 FPS WebGL!).
 * Runs Depth Anything V2 Small ONNX (CUDAExecutionProvider capped at 1024 MB for MX130,
 * automatic CPUExecutionProvider fallback) + CUDA C / OpenMP C Sobel Normal Map & ROI Bilateral.
 * Subscribes: `/camera/image_raw` (async_latest_only = true)
 * Publishes:  `/face/depth_normal`, `/face/skin_rgb`
 */
class DepthAINode {
public:
    DepthAINode(ROS2TopicBus& bus, const std::string& models_cache_dir);

    bool init();

    // Direct synchronous RPCs for POST /api/depth/estimate and /ws/depth
    Json estimate_from_rgb(
        const ImageRGB& rgb,
        const std::vector<float>& landmarks_xyz,
        int landmark_count,
        float normal_strength = 5.6f,
        std::shared_ptr<std::vector<float>>* out_depth_unit = nullptr,
        std::array<float, 4>* out_crop_bounds = nullptr
    );
    Json estimate_from_base64(
        const std::string& img_b64,
        const Json& landmarks_json,
        float normal_strength = 5.6f
    );

    Json status() const;
    Json health() const;
    std::string name() const { return "depth_ai_node"; }

private:
    void on_camera_frame(const std::shared_ptr<const TopicMessage>& msg);

    ROS2TopicBus& bus_;
    std::string models_cache_dir_;
    OrtSessionWrapper depth_sess_;

    double last_run_ms_ = 0.0;
    uint64_t depth_frame_counter_ = 0;
    std::atomic<uint64_t> inferences_{0};
    std::atomic<double> last_latency_ms_{0.0};
    std::atomic<double> ema_latency_ms_{0.0};
    mutable std::mutex cache_mu_;
    Json cached_depth_json_;
    std::shared_ptr<std::vector<float>> cached_depth_arr_;
    std::array<float, 4> cached_crop_bounds_ = {0.22f, 0.10f, 0.78f, 0.86f};
    mutable std::mutex skin_mu_;
    std::array<float, 3> last_skin_rgb_ = {208.0f, 166.0f, 142.0f};
    std::string load_error_;
};

} // namespace neuropain
