#include "depth_ai_node.hpp"
#include "neuropain_core.h"
#ifdef NEUROPAIN_HAS_CUDA
#include "neuropain_cuda.h"
#endif

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>

namespace fs = std::filesystem;

namespace neuropain {

namespace {

constexpr int kDepthSize = 196; // 14x14 ViT-Small patch14 aligned (~2.2x faster on laptop CPU!)
constexpr uint64_t kDepthFrameStride = 10; // Run every ~10th frame (~2-3 Hz) and serve cached maps in between
constexpr double kDepthMinIntervalMs = 400.0; // Max 2.5 Hz cadence so CPU never chokes camera/3D loop

std::string find_depth_model(const std::string& root) {
    std::error_code ec;
    if (!fs::exists(root, ec)) return "";
    std::string fallback;
    for (auto it = fs::recursive_directory_iterator(root, ec); it != fs::recursive_directory_iterator(); it.increment(ec)) {
        if (ec) break;
        const std::string p = it->path().string();
        if (p.find("depth-anything-v2") == std::string::npos) continue;
        if (it->path().filename() == "model_quantized.onnx") return p;
        if (it->path().filename() == "model.onnx") fallback = p;
    }
    return fallback;
}

float percentile_copy(std::vector<float>& vals, float pct) {
    if (vals.empty()) return 0.5f;
    size_t idx = static_cast<size_t>(std::clamp(pct / 100.0f, 0.0f, 1.0f) * (vals.size() - 1));
    std::nth_element(vals.begin(), vals.begin() + idx, vals.end());
    return vals[idx];
}

} // namespace

DepthAINode::DepthAINode(ROS2TopicBus& bus, const std::string& models_cache_dir)
    : bus_(bus), models_cache_dir_(models_cache_dir) {
    // Dedicated non-blocking async latest-only worker thread (never stalls 60 FPS camera/3D loop!)
    bus_.subscribe("/camera/image_raw", [this](const auto& m) { on_camera_frame(m); }, true);
}

bool DepthAINode::init() {
    std::string model_path = find_depth_model(models_cache_dir_);
    if (model_path.empty()) {
        load_error_ = "Depth Anything V2 Small ONNX weights not found in models_cache";
        return false;
    }
    // Cap CUDAExecutionProvider at 1024 MB VRAM for NVIDIA MX130 stability
    bool ok = depth_sess_.load(model_path, 4, true, 1024ULL * 1024ULL * 1024ULL);
    if (!ok) {
        load_error_ = depth_sess_.last_error();
    } else {
        load_error_.clear();
        std::cout << "[ROS2:depth_ai_node] Ready | Depth Anything V2 Small ("
                  << (depth_sess_.uses_cuda() ? "CUDA 1GB cap" : "CPUExecutionProvider")
                  << ")\n";
    }
    return ok;
}

Json DepthAINode::estimate_from_rgb(
    const ImageRGB& rgb,
    const std::vector<float>& landmarks_xyz,
    int landmark_count,
    float normal_strength,
    std::shared_ptr<std::vector<float>>* out_depth_unit,
    std::array<float, 4>* out_crop_bounds
) {
    const double t0 = now_monotonic_ms();
    if (!depth_sess_.loaded() || rgb.empty()) {
        Json err = Json::object();
        err["ok"] = false;
        err["error"] = "Depth Anything V2 ONNX session unavailable";
        return err;
    }

    // Compute padded face ROI crop box matching Face3DViewer UV alignment 1:1
    float u0 = 0.22f, v0 = 0.10f, u1 = 0.78f, v1 = 0.86f;
    if (landmark_count >= 300 && landmarks_xyz.size() >= static_cast<size_t>(landmark_count) * 3) {
        float min_x = 1.0f, max_x = 0.0f, min_y = 1.0f, max_y = 0.0f;
        const int lim = std::min(468, landmark_count);
        for (int i = 0; i < lim; ++i) {
            min_x = std::min(min_x, landmarks_xyz[i * 3 + 0]);
            max_x = std::max(max_x, landmarks_xyz[i * 3 + 0]);
            min_y = std::min(min_y, landmarks_xyz[i * 3 + 1]);
            max_y = std::max(max_y, landmarks_xyz[i * 3 + 1]);
        }
        min_x = std::clamp(min_x, 0.0f, 1.0f);
        max_x = std::clamp(max_x, 0.0f, 1.0f);
        min_y = std::clamp(min_y, 0.0f, 1.0f);
        max_y = std::clamp(max_y, 0.0f, 1.0f);
        float bw = std::max(0.12f, max_x - min_x);
        float bh = std::max(0.16f, max_y - min_y);
        u0 = std::max(0.0f, min_x - bw * 0.14f);
        u1 = std::min(1.0f, max_x + bw * 0.14f);
        v0 = std::max(0.0f, min_y - bh * 0.12f);
        v1 = std::min(1.0f, max_y + bh * 0.10f);
    }

    int x0 = std::clamp(static_cast<int>(std::lround(u0 * rgb.width)), 0, std::max(0, rgb.width - 1));
    int y0 = std::clamp(static_cast<int>(std::lround(v0 * rgb.height)), 0, std::max(0, rgb.height - 1));
    int x1 = std::clamp(std::max(x0 + 32, static_cast<int>(std::lround(u1 * rgb.width))), 1, rgb.width);
    int y1 = std::clamp(std::max(y0 + 32, static_cast<int>(std::lround(v1 * rgb.height))), 1, rgb.height);
    std::array<float, 4> crop_bounds = {
        static_cast<float>(x0) / std::max(1, rgb.width),
        static_cast<float>(y0) / std::max(1, rgb.height),
        static_cast<float>(x1) / std::max(1, rgb.width),
        static_cast<float>(y1) / std::max(1, rgb.height)
    };

    ImageRGB face_crop = crop_rgb(rgb, x0, y0, x1, y1);
    ImageRGB resized = resize_bilinear_rgb(face_crop.empty() ? rgb : face_crop, kDepthSize, kDepthSize);

    constexpr int plane = kDepthSize * kDepthSize;
    std::vector<float> inp(3 * plane);
    constexpr float mean[3] = {0.485f, 0.456f, 0.406f};
    constexpr float stdv[3] = {0.229f, 0.224f, 0.225f};
    for (int i = 0; i < plane; ++i) {
        inp[0 * plane + i] = (resized.data[i * 3 + 0] / 255.0f - mean[0]) / stdv[0];
        inp[1 * plane + i] = (resized.data[i * 3 + 1] / 255.0f - mean[1]) / stdv[1];
        inp[2 * plane + i] = (resized.data[i * 3 + 2] / 255.0f - mean[2]) / stdv[2];
    }

    std::vector<OrtTensorOutput> outs;
    if (!depth_sess_.run({"pixel_values"}, {inp.data()}, {{1, 3, kDepthSize, kDepthSize}}, {"predicted_depth"}, outs) ||
        outs.empty() || outs[0].data.size() < static_cast<size_t>(plane)) {
        Json err = Json::object();
        err["ok"] = false;
        err["error"] = "Depth Anything V2 inference failed: " + depth_sess_.last_error();
        return err;
    }

    const int ph = kDepthSize, pw = kDepthSize;
    const float* pred = outs[0].data.data();

    // Inner facial ellipse robust percentile normalization (4% .. 98.5%)
    std::vector<float> inner;
    inner.reserve(static_cast<size_t>(ph * pw));
    for (int y = static_cast<int>(ph * 0.12f); y < static_cast<int>(ph * 0.88f); ++y) {
        for (int x = static_cast<int>(pw * 0.15f); x < static_cast<int>(pw * 0.85f); ++x) {
            inner.push_back(pred[y * pw + x]);
        }
    }
    const float lo = percentile_copy(inner, 4.0f);
    const float hi = percentile_copy(inner, 98.5f);
    const float span = std::max(1e-5f, hi - lo);

    std::vector<float> depth_unit(plane);
    for (int i = 0; i < plane; ++i) {
        depth_unit[i] = std::clamp((pred[i] - lo) / span, 0.0f, 1.0f);
    }

    // Hybrid CUDA C (if compiled with nvcc) -> OpenMP CPU C edge-preserving ROI bilateral + Sobel normal map
    std::vector<uint8_t> rgb_smooth(plane * 3);
    auto depth_smooth = std::make_shared<std::vector<float>>(plane);
    std::vector<uint8_t> normal_rgb(plane * 3);
    float skin_rgb3[3] = {208.0f, 166.0f, 142.0f};
    int roi_box[4] = {
        static_cast<int>(pw * 0.08f),
        static_cast<int>(ph * 0.08f),
        static_cast<int>(pw * 0.92f),
        static_cast<int>(ph * 0.92f)
    };

    const double tb0 = now_monotonic_ms();
    const char* bilat_be = "openmp-c";
    const char* norm_be = "openmp-c";
#ifdef NEUROPAIN_HAS_CUDA
    if (neuropain_cuda_skin_rgb_roi_bilateral(
            resized.data.data(), depth_unit.data(), ph, pw, roi_box, 2.0f, 26.0f,
            rgb_smooth.data(), depth_smooth->data(), skin_rgb3) == 0) {
        bilat_be = "cuda-c";
    } else
#endif
    {
        skin_rgb_roi_bilateral_cpu(
            resized.data.data(), depth_unit.data(), ph, pw, roi_box, 2.0f, 26.0f,
            rgb_smooth.data(), depth_smooth->data(), skin_rgb3
        );
    }
    const double bilat_ms = now_monotonic_ms() - tb0;

    const double tn0 = now_monotonic_ms();
#ifdef NEUROPAIN_HAS_CUDA
    if (neuropain_cuda_depth_to_normal(depth_smooth->data(), ph, pw, normal_strength, normal_rgb.data()) == 0) {
        norm_be = "cuda-c";
    } else
#endif
    {
        depth_to_normal_cpu(depth_smooth->data(), ph, pw, normal_strength, normal_rgb.data());
    }
    const double norm_ms = now_monotonic_ms() - tn0;

    std::vector<uint8_t> depth_u8(plane);
    for (int i = 0; i < plane; ++i) {
        depth_u8[i] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((*depth_smooth)[i] * 255.0f)), 0, 255));
    }

    // Concave/convex relief contrast (nose center vs orbital band)
    double c_sum = 0.0, o_sum = 0.0;
    int c_cnt = 0, o_cnt = 0;
    for (int y = static_cast<int>(ph * 0.42f); y < static_cast<int>(ph * 0.62f); ++y)
        for (int x = static_cast<int>(pw * 0.42f); x < static_cast<int>(pw * 0.58f); ++x) {
            c_sum += (*depth_smooth)[y * pw + x]; ++c_cnt;
        }
    for (int y = static_cast<int>(ph * 0.28f); y < static_cast<int>(ph * 0.42f); ++y)
        for (int x = static_cast<int>(pw * 0.24f); x < static_cast<int>(pw * 0.76f); ++x) {
            o_sum += (*depth_smooth)[y * pw + x]; ++o_cnt;
        }
    double relief_contrast = std::max(0.0, (c_cnt ? c_sum / c_cnt : 0.5) - (o_cnt ? o_sum / o_cnt : 0.5));

    {
        std::lock_guard<std::mutex> lk(skin_mu_);
        last_skin_rgb_ = {skin_rgb3[0], skin_rgb3[1], skin_rgb3[2]};
    }
    if (out_depth_unit) *out_depth_unit = depth_smooth;
    if (out_crop_bounds) *out_crop_bounds = crop_bounds;

    const double total_ms = now_monotonic_ms() - t0;
    inferences_.fetch_add(1, std::memory_order_relaxed);
    last_latency_ms_.store(total_ms, std::memory_order_relaxed);
    double prev_ema = ema_latency_ms_.load(std::memory_order_relaxed);
    double next_ema = prev_ema <= 0.0 ? total_ms : (prev_ema * 0.80 + total_ms * 0.20);
    ema_latency_ms_.store(next_ema, std::memory_order_relaxed);

    Json out = Json::object();
    out["ok"] = true;
    out["engine"] = std::string("depth-anything-v2-small-onnx+") + norm_be;
    out["width"] = pw;
    out["height"] = ph;
    out["faceCropBounds"] = Json::array({
        std::round(crop_bounds[0] * 100000.0) / 100000.0,
        std::round(crop_bounds[1] * 100000.0) / 100000.0,
        std::round(crop_bounds[2] * 100000.0) / 100000.0,
        std::round(crop_bounds[3] * 100000.0) / 100000.0
    });
    out["depthMapBase64"] = encode_gray_png_data_url(depth_u8.data(), pw, ph);
    out["normalMapBase64"] = encode_rgb_png_data_url(normal_rgb.data(), pw, ph);
    out["depthSnapshotPath"] = Json(nullptr);
    out["reliefContrast"] = std::round(relief_contrast * 10000.0) / 10000.0;
    out["skinRgb255"] = Json::array({
        std::round(skin_rgb3[0] * 10.0) / 10.0,
        std::round(skin_rgb3[1] * 10.0) / 10.0,
        std::round(skin_rgb3[2] * 10.0) / 10.0
    });
    out["normalMs"] = std::round(norm_ms * 100.0) / 100.0;
    out["normalBackend"] = norm_be;
    out["bilateralMs"] = std::round(bilat_ms * 100.0) / 100.0;
    out["bilateralBackend"] = bilat_be;
    out["inferenceMs"] = std::round(total_ms * 10.0) / 10.0;
    out["emaLatencyMs"] = std::round(next_ema * 10.0) / 10.0;
    return out;
}

Json DepthAINode::estimate_from_base64(const std::string& img_b64, const Json& landmarks_json, float normal_strength) {
    ImageRGB rgb;
    if (!decode_base64_image(img_b64, rgb)) {
        Json err = Json::object();
        err["ok"] = false;
        err["error"] = "Invalid base64 image";
        return err;
    }
    std::vector<float> lms;
    int lm_cnt = 0;
    if (landmarks_json.is_array() && landmarks_json.as_array().size() >= 300) {
        const auto& arr = landmarks_json.as_array();
        lm_cnt = static_cast<int>(std::min<size_t>(478, arr.size()));
        lms.resize(static_cast<size_t>(lm_cnt) * 3);
        for (int i = 0; i < lm_cnt; ++i) {
            lms[i * 3 + 0] = static_cast<float>(arr[i].get_double("x", 0.5));
            lms[i * 3 + 1] = static_cast<float>(arr[i].get_double("y", 0.5));
            lms[i * 3 + 2] = static_cast<float>(arr[i].get_double("z", 0.0));
        }
    }
    return estimate_from_rgb(rgb, lms, lm_cnt, normal_strength);
}

void DepthAINode::on_camera_frame(const std::shared_ptr<const TopicMessage>& msg) {
    if (!msg || !msg->frame_packet) return;
    const auto& pkt = *msg->frame_packet;
    if (!pkt.request_depth || pkt.rgb.empty() || !depth_sess_.loaded()) return;

    // Step 1: Decoupled 2-3 Hz cadence (every ~10th requested frame & >= 400 ms);
    // cache last depth/normal map so we never block camera_node or web_bridge_node!
    const uint64_t fidx = depth_frame_counter_++;
    const double now = now_monotonic_ms();
    const bool has_cache = (inferences_.load(std::memory_order_relaxed) > 0);
    if (has_cache && (now - last_run_ms_ < kDepthMinIntervalMs || (fidx % kDepthFrameStride != 0 && now - last_run_ms_ < 1000.0))) {
        return;
    }
    last_run_ms_ = now;

    std::shared_ptr<std::vector<float>> d_arr;
    std::array<float, 4> bounds{};
    Json res = estimate_from_rgb(pkt.rgb, pkt.landmarks_xyz, pkt.landmark_count, 5.6f, &d_arr, &bounds);
    if (!res.get_bool("ok", false)) return;

    {
        std::lock_guard<std::mutex> lk(cache_mu_);
        cached_depth_json_ = res;
        cached_depth_arr_ = d_arr;
        cached_crop_bounds_ = bounds;
    }

    auto dmsg = std::make_shared<TopicMessage>();
    dmsg->topic = "/face/depth_normal";
    dmsg->target_client_id = pkt.client_id;
    dmsg->depth_array = d_arr;
    dmsg->crop_bounds = bounds;
    dmsg->json_payload = res;
    bus_.publish(dmsg);

    Json skin = Json::object();
    skin["skinRgb255"] = res.at_or_null("skinRgb255");
    const auto& sarr = res.at_or_null("skinRgb255").as_array();
    if (sarr.size() >= 3) {
        skin["skinRgbNorm"] = Json::array({
            std::round((sarr[0].as_double() / 255.0) * 10000.0) / 10000.0,
            std::round((sarr[1].as_double() / 255.0) * 10000.0) / 10000.0,
            std::round((sarr[2].as_double() / 255.0) * 10000.0) / 10000.0
        });
    }
    skin["bilateralMs"] = res.at_or_null("bilateralMs");
    skin["backend"] = res.at_or_null("bilateralBackend");

    auto smsg = std::make_shared<TopicMessage>();
    smsg->topic = "/face/skin_rgb";
    smsg->target_client_id = pkt.client_id;
    smsg->json_payload = std::move(skin);
    bus_.publish(smsg);
}

Json DepthAINode::status() const {
    Json s = Json::object();
    s["depthReady"] = depth_sess_.loaded();
#ifdef NEUROPAIN_HAS_CUDA
    const char* be = "cuda-c";
#else
    const char* be = "openmp-c";
#endif
    s["engine"] = depth_sess_.loaded() ? (std::string("depth-anything-v2-small-onnx+") + be) : "fallback";
    s["inputSize"] = kDepthSize;
    s["ortProviders"] = Json::array({depth_sess_.uses_cuda() ? "CUDAExecutionProvider" : "CPUExecutionProvider"});
    s["cCoreBackend"] = be;
    s["loadError"] = load_error_.empty() ? Json(nullptr) : Json(load_error_);
    return s;
}

Json DepthAINode::health() const {
    std::array<float, 3> skin;
    {
        std::lock_guard<std::mutex> lk(skin_mu_);
        skin = last_skin_rgb_;
    }
    Json h = Json::object();
    h["node"] = "depth_ai_node";
    h["ready"] = true;
    h["inferences"] = static_cast<int64_t>(inferences_.load());
    h["lastLatencyMs"] = std::round(last_latency_ms_.load() * 100.0) / 100.0;
    h["emaLatencyMs"] = std::round(ema_latency_ms_.load() * 100.0) / 100.0;
#ifdef NEUROPAIN_HAS_CUDA
    h["cCoreBackend"] = "cuda-c";
#else
    h["cCoreBackend"] = "openmp-cpu-c";
#endif
    h["lastSkinRgb255"] = Json::array({skin[0], skin[1], skin[2]});
    h["publishers"] = Json::array({"/face/depth_normal", "/face/skin_rgb"});
    h["subscriptions"] = Json::array({"/camera/image_raw"});
    h["services"] = Json::array({});
    return h;
}

} // namespace neuropain
