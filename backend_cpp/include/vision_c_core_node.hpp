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
 * ROS 2 Node 2: vision_c_core_node
 * - Runs OpenMP C/C++ kernels (`compute_3d_face_geometry`, `laplacian_smooth_and_normals`
 *   with 1 pass lambda=0.25, `compute_ear_and_tmj_metrics`, depth clamped <= 0.18 + 50% nose/mouth atten).
 * - Runs native ONNX Runtime C++ sessions for FaceBoxesProd, 3DDFA_V2 (`mb1_120x120.onnx`),
 *   and 6DRepNet (`pose_estimator.onnx`) for smooth 0°-±90° profile tracking and 3DMM calibration.
 * Subscribes: `/camera/image_raw`, `/face/depth_normal`
 * Publishes:  `/face/mesh_3d`, `/face/pose_90`, `/ear/metrics`
 */
class VisionCCoreNode {
public:
    VisionCCoreNode(ROS2TopicBus& bus, const std::string& models_cache_dir, const std::string& bfm_bin_path);

    bool init();

    // Direct endpoints for /ws/face3d and POST /api/face3d/calibrate
    Json track_profile_rgb(const ImageRGB& rgb, bool force_6drepnet = false);
    Json track_profile_base64(const std::string& img_b64, bool force_6drepnet = false);
    Json calibrate_multiview(const std::vector<std::string>& frames_b64);

    Json status() const;
    Json health() const;
    std::string name() const { return "vision_c_core_node"; }

private:
    struct FaceBoxesPrior {
        float cx, cy, sx, sy;
    };

    struct TddfaResult {
        bool ok = false;
        std::array<float, 9> rot{};
        float yaw = 0.0f, pitch = 0.0f, roll = 0.0f;
        std::array<float, 40> alpha_shp{};
    };

    struct Pose6DResult {
        bool ok = false;
        std::array<float, 9> rot{};
        float yaw = 0.0f, pitch = 0.0f, roll = 0.0f;
    };

    void on_camera_frame(const std::shared_ptr<const TopicMessage>& msg);
    void on_profile_frame(const std::shared_ptr<const TopicMessage>& msg);
    void on_depth_update(const std::shared_ptr<const TopicMessage>& msg);
    bool load_bfm_binary(const std::string& path);
    void build_faceboxes_priors(int h, int w);

    std::pair<RectF, float> detect_face_box(const ImageRGB& rgb, bool force_detect = false);
    TddfaResult run_tddfa(const ImageRGB& rgb, const RectF& bbox);
    Pose6DResult run_6drepnet(const ImageRGB& rgb, const RectF& bbox);

    ROS2TopicBus& bus_;
    std::string models_cache_dir_;
    std::string bfm_bin_path_;

    OrtSessionWrapper faceboxes_sess_;
    OrtSessionWrapper tddfa_sess_;
    OrtSessionWrapper pose6d_sess_;

    // Compact Basel Face Model binary basis (zero Python!)
    bool bfm_loaded_ = false;
    uint32_t bfm_n_verts_ = 0;
    uint32_t bfm_n_tris_ = 0;
    std::array<float, 62> param_mean_{};
    std::array<float, 62> param_std_{};
    std::vector<float> bfm_u_;     // N * 3
    std::vector<float> bfm_w_shp_; // N * 3 * 40
    std::vector<int32_t> bfm_kp68_;
    std::vector<int32_t> bfm_tris_;

    std::vector<FaceBoxesPrior> priors_320x240_;

    mutable std::mutex depth_mu_;
    std::shared_ptr<const std::vector<float>> last_depth_unit_;
    int last_depth_h_ = 0;
    int last_depth_w_ = 0;
    std::array<float, 4> last_crop_bounds_ = {0.22f, 0.10f, 0.78f, 0.86f};

    std::mutex pose_mu_;
    double last_profile_ms_ = 0.0;
    uint64_t profile_counter_ = 0;
    bool has_tracked_bbox_ = false;
    RectF last_tracked_bbox_{};
    double last_bbox_ts_ms_ = 0.0;
    std::atomic<uint64_t> frames_processed_{0};
    std::atomic<double> ema_compute_ms_{0.0};
    std::atomic<double> ema_profile_ms_{0.0};
    std::string last_ear_status_ = "balanced";
    std::string load_error_;
};

} // namespace neuropain
