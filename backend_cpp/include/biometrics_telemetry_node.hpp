#pragma once

#include "face_regions_generated.hpp"
#include "history_db_node.hpp"
#include "ort_runtime.hpp"
#include "ros2_bus.hpp"

#include <array>
#include <atomic>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace neuropain {

struct LabColor {
    float l = 0.0f;
    float a = 0.0f;
    float b = 0.0f;
};

struct RegionMeasurement {
    std::string region_id;
    bool valid = false;
    int pixel_count = 0;
    float mean_r = 0.0f;
    float mean_g = 0.0f;
    float mean_b = 0.0f;
    LabColor lab{};
    float specular_ratio = 0.0f;
    float yaw_deg = 0.0f;
    float pitch_deg = 0.0f;
    float motion_norm = 0.0f;
    float confidence = 0.0f;
    std::vector<std::string> quality_flags;
};

struct ActiveBaselineProfile {
    bool active = false;
    std::string profile_id;
    std::map<std::string, LabColor> region_lab;
    std::map<std::string, std::pair<double, double>> au_median_mad; // AU -> {median, mad}
    double resting_bpm = 0.0;
    bool has_resting_bpm = false;
    double resting_pspi = 0.0;
    double resting_tremor_rms = 0.0;
};

/**
 * ROS 2 Node 4: biometrics_telemetry_node
 *
 * Single Source of Truth (P0-1) for all physiological measurements:
 *  - Strict Color Signal Integrity (P0-2): REFUSES compressed JPEG frames for rPPG/redness!
 *  - Per-region masks + confidence [0..1] + quality flags from shared `face_regions_generated.hpp` (P0-5)
 *  - 60-second anonymous per-person baseline calibration stored in SQLite `baseline_profiles` (P0-4)
 *  - True full-AU PSPI = AU04 + max(AU06, AU07) + max(AU09, AU10) + AU43
 *  - Schema-validated metric envelopes (`metric_schema.json`) on `/telemetry/vitals`
 *  - InsightFace `genderage.onnx` apparent age estimation
 */
class BiometricsTelemetryNode {
public:
    BiometricsTelemetryNode(ROS2TopicBus& bus, const std::string& models_cache_dir);

    bool init();
    void set_history_db(HistoryDBNode* db) { history_db_ = db; }

    // Pure math helpers (exposed for unit tests & downstream nodes)
    static LabColor srgb_to_cielab_d65(float r255, float g255, float b255);
    static bool extract_region_measurements(
        const FramePacket& pkt,
        float motion_norm,
        std::vector<RegionMeasurement>& out_regions,
        std::vector<std::string>& out_global_flags
    );
    static std::map<std::string, double> compute_aus_from_packet(const FramePacket& pkt);
    static std::pair<double, double> compute_pspi_pair(const std::map<std::string, double>& aus);

    // P0-4: 60-second anonymous baseline calibration API
    Json start_calibration(const Json& req);
    Json calibration_status() const;
    Json finish_calibration(const Json& req);
    Json activate_baseline_profile(const std::string& profile_id);
    ActiveBaselineProfile active_baseline() const;

    // Direct frame processing hook (also callable directly by unit tests)
    Json process_frame_packet(const FramePacket& pkt);

    // Legacy & REST handlers matching frontend contracts 1:1
    Json age_status() const;
    Json estimate_age_from_base64(const std::string& img_b64, const Json& landmarks_json);
    Json analyze_frames(const Json& req);
    Json analyze_video_microsignals(
        const std::string& filename,
        size_t byte_len,
        const Json& stage_timings,
        const Json& executed_modules
    );

    Json health() const;
    std::string name() const { return "biometrics_telemetry_node"; }

private:
    struct RppgSample {
        double t_sec;
        float r, g, b;
        float weight;
    };

    struct CalibrationAccumulator {
        bool active = false;
        bool consent_granted = false;
        std::string profile_id;
        double start_ts_ms = 0.0;
        double target_sec = 60.0;
        int sample_count = 0;
        std::map<std::string, std::vector<LabColor>> region_labs;
        std::map<std::string, std::vector<double>> au_samples;
        std::vector<double> bpm_samples;
        std::vector<double> pspi_samples;
        std::vector<double> tremor_disp_samples;
        float last_fps = 30.0f;
        bool awb_locked = false;
        bool ae_locked = false;
    };

    void on_camera_frame(const std::shared_ptr<const TopicMessage>& msg);
    std::pair<float, float> compute_rppg_bpm_and_snr() const;
    Json compute_vibra_fft(const Json& vibra_telemetry) const;
    Json compute_skin_chrominance(const ImageRGB& rgb, bool is_compressed_jpeg = false) const;

    ROS2TopicBus& bus_;
    std::string models_cache_dir_;
    HistoryDBNode* history_db_ = nullptr;
    OrtSessionWrapper genderage_sess_;

    mutable std::mutex rppg_mu_;
    std::deque<RppgSample> rppg_window_;

    mutable std::mutex calib_mu_;
    CalibrationAccumulator calib_;
    ActiveBaselineProfile baseline_;

    // Previous nose/glabella for raw inter-frame motion estimation
    std::mutex motion_mu_;
    bool has_prev_motion_pt_ = false;
    float prev_nose_x_ = 0.5f;
    float prev_nose_y_ = 0.5f;

    std::atomic<float> last_bpm_{0.0f};
    std::atomic<bool> has_valid_bpm_{false};
    std::atomic<float> last_bpm_conf_{0.0f};
    std::atomic<float> last_pspi_{0.0f};
    std::atomic<float> last_alertness_{92.0f};
    std::atomic<uint64_t> samples_processed_{0};
    std::atomic<double> ema_compute_ms_{0.0};
    std::string load_error_;
};

} // namespace neuropain
