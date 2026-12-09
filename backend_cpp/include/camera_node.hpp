#pragma once

#include "ros2_bus.hpp"
#include "shared_frame_buffer.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace neuropain {

/**
 * Monitors outer background corner patches (outside the face oval) after camera settle
 * to detect automatic white-balance (WB) or auto-exposure (AE) drift when V4L2/browser
 * hardware locking is unsupported.
 */
class BackgroundDriftDetector {
public:
    struct DriftStatus {
        bool baseline_ready = false;
        bool wb_drift = false;
        bool ae_drift = false;
        std::array<float, 3> bg_mean_rgb = {0.0f, 0.0f, 0.0f};
        float luma_rel_delta = 0.0f;
        float chroma_rg_delta = 0.0f;
        float chroma_bg_delta = 0.0f;
    };

    void reset();
    DriftStatus update_from_rgb(const ImageRGB& rgb, bool settled);
    DriftStatus update_from_patch_rgb(float r, float g, float b, bool settled);

private:
    bool baseline_ready_ = false;
    int settle_accum_count_ = 0;
    double base_r_ = 0.0;
    double base_g_ = 0.0;
    double base_b_ = 0.0;
};

/**
 * ROS 2 Node 1: camera_node
 *
 * Owns `/dev/video0` directly via native Linux V4L2 (preferring high-FPS hardware MJPG @ 60fps
 * with zero-queue latest-frame draining and graceful YUYV fallback), adapts AWB/AE in low light
 * with lightweight CLAHE + gamma lift (`gamma = 1.35`), and publishes RGB24 frames into:
 *   1. POSIX Shared Memory (`/dev/shm/neuropain_cam_frame`) so external programs can share the camera.
 *   2. Internal lock-free latest-frame ring buffer (`latest_raw_v4l2_frame()`).
 *   3. ROS 2 topics `/camera/image_raw` and `/camera/camera_info`.
 *
 * Also supports graceful browser landmark pairing and browser/mobile fallback frames,
 * strictly tracking `ColorFidelity` so lossy phone/browser JPEG frames are NEVER mistaken for raw frames.
 */
class CameraNode {
public:
    explicit CameraNode(ROS2TopicBus& bus);
    ~CameraNode();

    /** Start native V4L2 capture loop + POSIX SHM frame buffer. Safe no-op if unavailable. */
    bool start_v4l2(
        const std::string& device_path = "/dev/video0",
        int req_width = 640,
        int req_height = 480,
        int req_fps = 60,
        const std::string& shm_name = kDefaultShmFrameName
    );
    void stop_v4l2();

    /**
     * Lightweight low-light enhancement: neutralizes dark-red cast, applies gamma lift
     * (`gamma = 1.35` -> `x^(1/1.35)`), and blends 4x4 tile luminance CLAHE when `raw_mean_luma`
     * falls below threshold. Returns true if enhancement was applied.
     */
    static bool apply_low_light_gamma_clahe_lift(
        ImageRGB& rgb,
        float raw_mean_luma,
        float gamma = 1.35f,
        float luma_threshold = 104.0f
    );

    /** Ingest browser/WS landmark+blendshape (or fallback image) packet and pair with raw V4L2 frame. */
    std::shared_ptr<const FramePacket> ingest_frame(const Json& ws_msg, const std::string& client_id);

    std::shared_ptr<const FramePacket> latest_frame() const;
    std::shared_ptr<const FramePacket> latest_raw_v4l2_frame() const;

    /** Block until a V4L2 frame newer than `last_seq` arrives (or timeout expires). */
    bool wait_for_new_v4l2_frame(uint64_t last_seq, int timeout_ms = 40) const;

    /** Encode or pass through latest V4L2 JPEG bytes strictly for browser preview (single-slot zero-queue). */
    bool encode_latest_preview_jpeg(std::vector<uint8_t>& out_jpeg, uint64_t* out_seq = nullptr, int quality = 74) const;

    bool is_v4l2_active() const { return v4l2_active_.load(std::memory_order_relaxed); }
    std::string shm_path() const { return shm_writer_.path(); }

    Json status_json() const;
    Json health() const;
    std::string name() const { return "camera_node"; }

private:
    static constexpr size_t kRingSize = 12;

    void v4l2_capture_loop();
    void reset_v4l2_ptz_defaults(int fd);
    void enable_v4l2_auto_controls(int fd);
    void attempt_v4l2_control_lock(int fd);

    ROS2TopicBus& bus_;
    mutable std::mutex ring_mu_;
    std::array<std::shared_ptr<const FramePacket>, kRingSize> ring_{};
    std::shared_ptr<const FramePacket> latest_v4l2_pkt_;

    mutable std::mutex preview_cv_mu_;
    mutable std::condition_variable preview_cv_;
    mutable std::mutex preview_jpg_mu_;
    mutable uint64_t cached_preview_seq_{0};
    mutable std::vector<uint8_t> cached_preview_jpg_;
    // Single-slot raw hardware MJPG passthrough buffer (zero redundant decode/re-encode!)
    mutable std::mutex raw_mjpg_mu_;
    uint64_t latest_raw_mjpg_seq_{0};
    std::vector<uint8_t> latest_raw_mjpg_;

    std::atomic<uint64_t> frames_ingested_{0};
    std::atomic<uint64_t> v4l2_frames_{0};
    std::atomic<int> last_width_{0};
    std::atomic<int> last_height_{0};
    std::atomic<float> actual_fps_{0.0f};
    std::atomic<float> mean_luma_{0.0f};
    std::atomic<bool> low_light_boost_{false};
    std::atomic<bool> v4l2_active_{false};
    std::atomic<bool> v4l2_stop_{false};
    std::atomic<bool> awb_locked_{false};
    std::atomic<bool> ae_locked_{false};
    std::atomic<bool> gain_locked_{false};
    std::atomic<bool> wb_drift_{false};
    std::atomic<bool> ae_drift_{false};
    std::atomic<bool> v4l2_is_mjpeg_{false};

    bool v4l2_present_ = false;
    std::string v4l2_device_ = "/dev/video0";
    std::string v4l2_pixel_format_ = "none";
    std::string v4l2_error_;
    int v4l2_fd_ = -1;
    int req_width_ = 640;
    int req_height_ = 480;
    int req_fps_ = 60;
    std::thread v4l2_thread_;

    SharedFrameBufferWriter shm_writer_;
    BackgroundDriftDetector drift_detector_;
    std::deque<double> recent_ts_ms_;
};

} // namespace neuropain
