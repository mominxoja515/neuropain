// AUTO-GENERATED from shared/face_regions.json and shared/metric_schema.json
// Do not edit manually; run `python3 shared/generate_region_headers.py`.
#pragma once

#include "json.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace neuropain {

inline constexpr const char* kFaceRegionsVersion = "1.0.0";
inline constexpr const char* kMetricSchemaVersion = "1.0.0";
inline constexpr size_t kFaceRegionCount = 12;

struct FaceRegionSpec {
    const char* id;
    const char* label;
    bool rppg_enabled;
    bool color_enabled;
    const uint16_t* landmarks;
    size_t landmark_count;
    float bfm_min_x;
    float bfm_min_y;
    float bfm_max_x;
    float bfm_max_y;
    float offset_below_chin_ratio;
};

inline constexpr uint16_t kRegionLandmarks_forehead[] = {10, 151, 9, 108, 107, 69, 104, 68, 67, 109, 338, 297, 337, 336, 299, 333, 298};
inline constexpr uint16_t kRegionLandmarks_left_cheek[] = {280, 330, 347, 346, 352, 411, 425, 426, 427, 376, 366, 348, 349};
inline constexpr uint16_t kRegionLandmarks_right_cheek[] = {50, 101, 118, 117, 123, 187, 205, 206, 207, 147, 137, 119, 120};
inline constexpr uint16_t kRegionLandmarks_nose[] = {168, 6, 197, 195, 5, 4, 1, 2, 98, 327, 48, 278};
inline constexpr uint16_t kRegionLandmarks_chin[] = {152, 148, 176, 149, 175, 199, 200, 377, 400, 378, 18};
inline constexpr uint16_t kRegionLandmarks_upper_lip[] = {0, 37, 39, 40, 185, 61, 78, 80, 81, 82, 13, 312, 311, 310, 308, 291, 409, 270, 269, 267};
inline constexpr uint16_t kRegionLandmarks_lower_lip[] = {14, 15, 16, 17, 84, 87, 88, 91, 95, 146, 178, 181, 314, 317, 318, 321, 324, 375, 402, 405};
inline constexpr uint16_t kRegionLandmarks_left_eyelid[] = {263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249};
inline constexpr uint16_t kRegionLandmarks_right_eyelid[] = {33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7};
inline constexpr uint16_t kRegionLandmarks_left_ear[] = {454, 356, 323, 361, 288, 397};
inline constexpr uint16_t kRegionLandmarks_right_ear[] = {234, 127, 93, 132, 58, 172};
inline constexpr uint16_t kRegionLandmarks_neck[] = {152, 148, 176, 149, 377, 400, 378};

inline constexpr FaceRegionSpec kFaceRegions[kFaceRegionCount] = {
    {"forehead", "Forehead", true, true, kRegionLandmarks_forehead, 17, -0.42f, 0.24f, 0.42f, 0.68f, 0.0f},
    {"left_cheek", "Left Cheek", true, true, kRegionLandmarks_left_cheek, 13, -0.62f, -0.26f, -0.14f, 0.14f, 0.0f},
    {"right_cheek", "Right Cheek", true, true, kRegionLandmarks_right_cheek, 13, 0.14f, -0.26f, 0.62f, 0.14f, 0.0f},
    {"nose", "Nose", false, true, kRegionLandmarks_nose, 12, -0.14f, -0.14f, 0.14f, 0.24f, 0.0f},
    {"chin", "Chin", false, true, kRegionLandmarks_chin, 11, -0.24f, -0.68f, 0.24f, -0.38f, 0.0f},
    {"upper_lip", "Upper Lip", false, true, kRegionLandmarks_upper_lip, 20, -0.26f, -0.28f, 0.26f, -0.15f, 0.0f},
    {"lower_lip", "Lower Lip", false, true, kRegionLandmarks_lower_lip, 20, -0.26f, -0.38f, 0.26f, -0.26f, 0.0f},
    {"left_eyelid", "Left Eyelid", false, true, kRegionLandmarks_left_eyelid, 16, -0.46f, 0.08f, -0.14f, 0.24f, 0.0f},
    {"right_eyelid", "Right Eyelid", false, true, kRegionLandmarks_right_eyelid, 16, 0.14f, 0.08f, 0.46f, 0.24f, 0.0f},
    {"left_ear", "Left Ear", false, true, kRegionLandmarks_left_ear, 6, -0.84f, -0.18f, -0.58f, 0.2f, 0.0f},
    {"right_ear", "Right Ear", false, true, kRegionLandmarks_right_ear, 6, 0.58f, -0.18f, 0.84f, 0.2f, 0.0f},
    {"neck", "Neck", false, true, kRegionLandmarks_neck, 7, -0.3f, -0.95f, 0.3f, -0.66f, 0.22f},
};

inline constexpr std::array<const char*, 12> kAllowedQualityFlags = {"low_color_fidelity", "wb_drift", "ae_drift", "high_motion", "specular_glare", "occluded", "low_fps_nyquist", "no_baseline", "offline_fallback", "v4l2_unavailable", "background_oscillation", "low_pixel_count"};
inline constexpr std::array<const char*, 2> kAllowedMetricSources = {"cpp20_engine", "offline_fallback"};

inline bool is_allowed_quality_flag(const std::string& flag) {
    for (const char* f : kAllowedQualityFlags) {
        if (flag == f) return true;
    }
    return false;
}

inline Json make_metric_envelope(
    const std::string& metric,
    double value,
    bool has_value,
    const std::string& unit,
    double timestamp_ms,
    double confidence,
    const std::vector<std::string>& quality_flags,
    const std::string& source = "cpp20_engine",
    bool has_delta = false,
    double delta_from_baseline = 0.0,
    const std::string& region = "",
    const std::string& baseline_profile_id = ""
) {
    Json m = Json::object();
    m["metric"] = metric;
    m["value"] = (has_value && std::isfinite(value)) ? Json(std::round(value * 1000.0) / 1000.0) : Json(nullptr);
    m["delta_from_baseline"] = (has_delta && std::isfinite(delta_from_baseline)) ? Json(std::round(delta_from_baseline * 1000.0) / 1000.0) : Json(nullptr);
    m["unit"] = unit;
    m["timestamp_ms"] = std::max(0.0, std::round(timestamp_ms * 100.0) / 100.0);
    m["confidence"] = std::round(std::clamp(confidence, 0.0, 1.0) * 1000.0) / 1000.0;
    Json flags = Json::array();
    for (const auto& f : quality_flags) {
        if (is_allowed_quality_flag(f)) flags.push_back(f);
    }
    m["quality_flags"] = std::move(flags);
    m["source"] = (source == "offline_fallback") ? "offline_fallback" : "cpp20_engine";
    m["region"] = region.empty() ? Json(nullptr) : Json(region);
    m["baseline_profile_id"] = baseline_profile_id.empty() ? Json(nullptr) : Json(baseline_profile_id);
    return m;
}

inline bool validate_metric_envelope(const Json& m, std::string* err = nullptr) {
    auto fail = [&](const char* msg) { if (err) *err = msg; return false; };
    if (!m.is_object()) return fail("metric envelope must be an object");
    if (m.get_string("metric", "").empty()) return fail("missing metric name");
    if (!m.contains("value")) return fail("missing value field");
    const auto& val = m.at_or_null("value");
    if (!val.is_null() && !val.is_number()) return fail("value must be number or null");
    if (!m.contains("unit") || !m.at_or_null("unit").is_string()) return fail("missing unit");
    if (!m.contains("timestamp_ms") || !m.at_or_null("timestamp_ms").is_number()) return fail("missing timestamp_ms");
    if (m.get_double("timestamp_ms", -1.0) < 0.0) return fail("timestamp_ms must be >= 0");
    if (!m.contains("confidence") || !m.at_or_null("confidence").is_number()) return fail("missing confidence");
    double conf = m.get_double("confidence", -1.0);
    if (conf < 0.0 || conf > 1.0) return fail("confidence must be in [0, 1]");
    if (!m.contains("quality_flags") || !m.at_or_null("quality_flags").is_array()) return fail("missing quality_flags array");
    for (const auto& f : m.at_or_null("quality_flags").as_array()) {
        if (!f.is_string() || !is_allowed_quality_flag(f.as_string())) return fail("unknown quality_flag");
    }
    std::string src = m.get_string("source", "");
    bool src_ok = false;
    for (const char* s : kAllowedMetricSources) if (src == s) src_ok = true;
    if (!src_ok) return fail("invalid metric source");
    return true;
}

} // namespace neuropain
