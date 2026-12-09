#include "vision_c_core_node.hpp"
#include "neuropain_core.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;

namespace neuropain {

namespace {

std::string find_cached_file(const std::string& root, const std::string& filename) {
    std::error_code ec;
    if (!fs::exists(root, ec)) return "";
    for (auto it = fs::recursive_directory_iterator(root, ec); it != fs::recursive_directory_iterator(); it.increment(ec)) {
        if (ec) break;
        if (it->is_regular_file() && it->path().filename() == filename) {
            return it->path().string();
        }
    }
    return "";
}

// Gram-Schmidt / polar-step orthogonalization onto SO(3) (det = +1)
std::array<float, 9> orthogonalize_rot3(const float* R_in) {
    // Normalize row 0, orthogonalize row 1, cross for row 2 (exact SO(3) projection)
    auto norm3 = [](float& x, float& y, float& z) {
        float l = std::sqrt(x * x + y * y + z * z);
        if (l > 1e-7f) { x /= l; y /= l; z /= l; }
    };
    float r0x = R_in[0], r0y = R_in[1], r0z = R_in[2];
    float r1x = R_in[3], r1y = R_in[4], r1z = R_in[5];
    norm3(r0x, r0y, r0z);
    float d01 = r0x * r1x + r0y * r1y + r0z * r1z;
    r1x -= d01 * r0x; r1y -= d01 * r0y; r1z -= d01 * r0z;
    norm3(r1x, r1y, r1z);
    float r2x = r0y * r1z - r0z * r1y;
    float r2y = r0z * r1x - r0x * r1z;
    float r2z = r0x * r1y - r0y * r1x;
    norm3(r2x, r2y, r2z);
    return {r0x, r0y, r0z, r1x, r1y, r1z, r2x, r2y, r2z};
}

void rot3_to_euler_deg(const std::array<float, 9>& R, float& yaw, float& pitch, float& roll) {
    constexpr float kRad2Deg = 57.295779513f;
    float sy = std::sqrt(R[0] * R[0] + R[3] * R[3]);
    bool singular = sy < 1e-6f;
    float p_rad, y_rad, r_rad;
    if (!singular) {
        p_rad = std::atan2(R[7], R[8]);
        y_rad = std::atan2(-R[6], sy);
        r_rad = std::atan2(R[3], R[0]);
    } else {
        p_rad = std::atan2(-R[5], R[4]);
        y_rad = std::atan2(-R[6], sy);
        r_rad = 0.0f;
    }
    yaw = std::clamp(y_rad * kRad2Deg, -90.0f, 90.0f);
    pitch = std::clamp(p_rad * kRad2Deg, -75.0f, 75.0f);
    roll = std::clamp(r_rad * kRad2Deg, -75.0f, 75.0f);
}

double r4(double v) { return std::round(v * 10000.0) / 10000.0; }
double r3(double v) { return std::round(v * 1000.0) / 1000.0; }
double r2(double v) { return std::round(v * 100.0) / 100.0; }
double r1(double v) { return std::round(v * 10.0) / 10.0; }

} // namespace

VisionCCoreNode::VisionCCoreNode(ROS2TopicBus& bus, const std::string& models_cache_dir, const std::string& bfm_bin_path)
    : bus_(bus), models_cache_dir_(models_cache_dir), bfm_bin_path_(bfm_bin_path) {
    build_faceboxes_priors(240, 320);
    // Fast C/OpenMP geometry & ear kernels run synchronously (<0.4 ms)
    bus_.subscribe("/camera/image_raw", [this](const auto& m) { on_camera_frame(m); }, false);
    // Heavy 6DRepNet / 3DDFA-V2 profile tracking runs strictly asynchronously on its own latest-only thread!
    bus_.subscribe("/camera/image_raw", [this](const auto& m) { on_profile_frame(m); }, true);
    bus_.subscribe("/face/depth_normal", [this](const auto& m) { on_depth_update(m); }, false);
}

bool VisionCCoreNode::init() {
    bfm_loaded_ = load_bfm_binary(bfm_bin_path_);
    const std::string fb_p = find_cached_file(models_cache_dir_, "FaceBoxesProd.onnx");
    const std::string td_p = find_cached_file(models_cache_dir_, "mb1_120x120.onnx");
    const std::string p6_p = find_cached_file(models_cache_dir_, "pose_estimator.onnx");

    if (!fb_p.empty()) faceboxes_sess_.load(fb_p, 4, true);
    if (!td_p.empty()) tddfa_sess_.load(td_p, 4, true);
    if (!p6_p.empty()) pose6d_sess_.load(p6_p, 4, true);

    std::cout << "[ROS2:vision_c_core_node] Ready | 3DDFA_V2=" << tddfa_sess_.loaded()
              << " 6DRepNet=" << pose6d_sess_.loaded()
              << " FaceBoxes=" << faceboxes_sess_.loaded()
              << " BFM=" << (bfm_loaded_ ? bfm_n_verts_ : 0) << " verts\n";
    return tddfa_sess_.loaded() || pose6d_sess_.loaded();
}

bool VisionCCoreNode::load_bfm_binary(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[4] = {};
    uint32_t nv = 0, nt = 0, nkp = 0;
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&nv), 4);
    f.read(reinterpret_cast<char*>(&nt), 4);
    f.read(reinterpret_cast<char*>(&nkp), 4);
    if (std::memcmp(magic, "BFM1", 4) != 0 || nv == 0 || nkp != 68) return false;

    bfm_n_verts_ = nv;
    bfm_n_tris_ = nt;
    f.read(reinterpret_cast<char*>(param_mean_.data()), 62 * sizeof(float));
    f.read(reinterpret_cast<char*>(param_std_.data()), 62 * sizeof(float));
    bfm_u_.resize(static_cast<size_t>(nv) * 3);
    bfm_w_shp_.resize(static_cast<size_t>(nv) * 3 * 40);
    bfm_kp68_.resize(68);
    bfm_tris_.resize(static_cast<size_t>(nt) * 3);
    f.read(reinterpret_cast<char*>(bfm_u_.data()), static_cast<std::streamsize>(bfm_u_.size() * sizeof(float)));
    f.read(reinterpret_cast<char*>(bfm_w_shp_.data()), static_cast<std::streamsize>(bfm_w_shp_.size() * sizeof(float)));
    f.read(reinterpret_cast<char*>(bfm_kp68_.data()), static_cast<std::streamsize>(bfm_kp68_.size() * sizeof(int32_t)));
    f.read(reinterpret_cast<char*>(bfm_tris_.data()), static_cast<std::streamsize>(bfm_tris_.size() * sizeof(int32_t)));
    return f.good();
}

void VisionCCoreNode::build_faceboxes_priors(int h, int w) {
    priors_320x240_.clear();
    const std::vector<std::vector<int>> min_sizes = {{32, 64, 128}, {256}, {512}};
    const std::vector<int> steps = {32, 64, 128};
    for (size_t k = 0; k < steps.size(); ++k) {
        const int step = steps[k];
        const int fh = (h + step - 1) / step;
        const int fw = (w + step - 1) / step;
        for (int i = 0; i < fh; ++i) {
            for (int j = 0; j < fw; ++j) {
                for (int ms : min_sizes[k]) {
                    float sx = static_cast<float>(ms) / w;
                    float sy = static_cast<float>(ms) / h;
                    if (ms == 32) {
                        const float offs[4] = {0.0f, 0.25f, 0.5f, 0.75f};
                        for (float oy : offs)
                            for (float ox : offs)
                                priors_320x240_.push_back({(j + ox) * step / w, (i + oy) * step / h, sx, sy});
                    } else if (ms == 64) {
                        const float offs[2] = {0.0f, 0.5f};
                        for (float oy : offs)
                            for (float ox : offs)
                                priors_320x240_.push_back({(j + ox) * step / w, (i + oy) * step / h, sx, sy});
                    } else {
                        priors_320x240_.push_back({(j + 0.5f) * step / w, (i + 0.5f) * step / h, sx, sy});
                    }
                }
            }
        }
    }
}

std::pair<RectF, float> VisionCCoreNode::detect_face_box(const ImageRGB& rgb, bool force_detect) {
    const double now = now_monotonic_ms();
    // Run FaceBoxes ONLY when tracking is lost (no valid recent bbox or forced) -> saves ~120ms/frame!
    if (!force_detect && has_tracked_bbox_ && (now - last_bbox_ts_ms_) < 1600.0 &&
        last_tracked_bbox_.x1 > last_tracked_bbox_.x0 + 24.0f &&
        last_tracked_bbox_.x1 <= static_cast<float>(rgb.width) + 2.0f &&
        last_tracked_bbox_.y1 <= static_cast<float>(rgb.height) + 2.0f) {
        return {last_tracked_bbox_, 0.90f};
    }

    if (faceboxes_sess_.loaded() && !rgb.empty()) {
        constexpr int dw = 320, dh = 240;
        ImageRGB resized = resize_bilinear_rgb(rgb, dw, dh);
        std::vector<float> inp(3 * dh * dw);
        const int plane = dh * dw;
        // FaceBoxesProd expects BGR - [104, 117, 123] in CHW
        for (int i = 0; i < plane; ++i) {
            inp[0 * plane + i] = static_cast<float>(resized.data[i * 3 + 2]) - 104.0f;
            inp[1 * plane + i] = static_cast<float>(resized.data[i * 3 + 1]) - 117.0f;
            inp[2 * plane + i] = static_cast<float>(resized.data[i * 3 + 0]) - 123.0f;
        }
        std::vector<OrtTensorOutput> outs;
        if (faceboxes_sess_.run({"input"}, {inp.data()}, {{1, 3, dh, dw}}, {"output", "353"}, outs) && outs.size() == 2) {
            const auto& loc = outs[0].data;
            const auto& conf = outs[1].data;
            const size_t n_priors = priors_320x240_.size();
            if (conf.size() == n_priors * 2 && loc.size() == n_priors * 4) {
                size_t best_i = 0;
                float best_s = -1.0f;
                for (size_t i = 0; i < n_priors; ++i) {
                    float s = conf[i * 2 + 1];
                    if (s > best_s) { best_s = s; best_i = i; }
                }
                if (best_s >= 0.35f) {
                    const auto& p = priors_320x240_[best_i];
                    const float l0 = loc[best_i * 4 + 0];
                    const float l1 = loc[best_i * 4 + 1];
                    const float l2 = loc[best_i * 4 + 2];
                    const float l3 = loc[best_i * 4 + 3];
                    float cx = p.cx + l0 * 0.1f * p.sx;
                    float cy = p.cy + l1 * 0.1f * p.sy;
                    float bw = p.sx * std::exp(l2 * 0.2f);
                    float bh = p.sy * std::exp(l3 * 0.2f);
                    RectF box{
                        std::max(0.0f, (cx - bw * 0.5f) * rgb.width),
                        std::max(0.0f, (cy - bh * 0.5f) * rgb.height),
                        std::min(static_cast<float>(rgb.width), (cx + bw * 0.5f) * rgb.width),
                        std::min(static_cast<float>(rgb.height), (cy + bh * 0.5f) * rgb.height)
                    };
                    if (box.x1 - box.x0 >= 24.0f && box.y1 - box.y0 >= 24.0f) {
                        last_tracked_bbox_ = box;
                        last_bbox_ts_ms_ = now;
                        has_tracked_bbox_ = true;
                        return {box, best_s};
                    }
                }
            }
        }
    }
    return {fallback_skin_face_box(rgb), 0.55f};
}

VisionCCoreNode::TddfaResult VisionCCoreNode::run_tddfa(const ImageRGB& rgb, const RectF& bbox) {
    TddfaResult res;
    if (!tddfa_sess_.loaded() || !bfm_loaded_) return res;
    ImageRGB crop = crop_box_square_replicate(rgb, bbox, 120, 1.58f);
    if (crop.empty()) return res;

    constexpr int plane = 120 * 120;
    std::vector<float> inp(3 * plane);
    // 3DDFA_V2 expects BGR (x - 127.5) / 128.0 in CHW
    for (int i = 0; i < plane; ++i) {
        inp[0 * plane + i] = (static_cast<float>(crop.data[i * 3 + 2]) - 127.5f) / 128.0f;
        inp[1 * plane + i] = (static_cast<float>(crop.data[i * 3 + 1]) - 127.5f) / 128.0f;
        inp[2 * plane + i] = (static_cast<float>(crop.data[i * 3 + 0]) - 127.5f) / 128.0f;
    }

    std::vector<OrtTensorOutput> outs;
    if (!tddfa_sess_.run({"input"}, {inp.data()}, {{1, 3, 120, 120}}, {"output"}, outs) || outs[0].data.size() < 62) {
        return res;
    }

    float param[62];
    for (int i = 0; i < 62; ++i) param[i] = outs[0].data[i] * param_std_[i] + param_mean_[i];

    // P is 3x4 stored row-major in param[0..11]; R_raw is first 3 cols
    float R_raw[9] = {
        param[0], param[1], param[2],
        param[4], param[5], param[6],
        param[8], param[9], param[10]
    };
    res.rot = orthogonalize_rot3(R_raw);
    rot3_to_euler_deg(res.rot, res.yaw, res.pitch, res.roll);
    for (int i = 0; i < 40; ++i) res.alpha_shp[i] = param[12 + i];
    res.ok = true;
    return res;
}

VisionCCoreNode::Pose6DResult VisionCCoreNode::run_6drepnet(const ImageRGB& rgb, const RectF& bbox) {
    Pose6DResult res;
    if (!pose6d_sess_.loaded()) return res;
    ImageRGB crop = crop_box_square_replicate(rgb, bbox, 224, 1.45f);
    if (crop.empty()) return res;

    constexpr int plane = 224 * 224;
    std::vector<float> inp(3 * plane);
    constexpr float mean[3] = {0.485f, 0.456f, 0.406f};
    constexpr float stdv[3] = {0.229f, 0.224f, 0.225f};
    for (int i = 0; i < plane; ++i) {
        inp[0 * plane + i] = (crop.data[i * 3 + 0] / 255.0f - mean[0]) / stdv[0];
        inp[1 * plane + i] = (crop.data[i * 3 + 1] / 255.0f - mean[1]) / stdv[1];
        inp[2 * plane + i] = (crop.data[i * 3 + 2] / 255.0f - mean[2]) / stdv[2];
    }

    std::vector<OrtTensorOutput> outs;
    if (!pose6d_sess_.run({"image"}, {inp.data()}, {{1, 3, 224, 224}}, {"rotation_matrix"}, outs) || outs[0].data.size() < 9) {
        return res;
    }
    res.rot = orthogonalize_rot3(outs[0].data.data());
    rot3_to_euler_deg(res.rot, res.yaw, res.pitch, res.roll);
    res.ok = true;
    return res;
}

Json VisionCCoreNode::track_profile_rgb(const ImageRGB& rgb, bool force_6drepnet) {
    const double t0 = now_monotonic_ms();
    if (rgb.empty()) {
        Json err = Json::object();
        err["mode"] = "track_profile";
        err["ok"] = false;
        err["error"] = "Empty RGB frame";
        return err;
    }

    auto [bbox, det_conf] = detect_face_box(rgb);
    float cx_n = ((bbox.x0 + bbox.x1) * 0.5f) / std::max(1, rgb.width) - 0.5f;
    float cy_n = ((bbox.y0 + bbox.y1) * 0.5f) / std::max(1, rgb.height) - 0.5f;
    float box_sc = std::max(bbox.x1 - bbox.x0, bbox.y1 - bbox.y0) / std::max(1, std::min(rgb.width, rgb.height));

    const uint64_t cnt = ++profile_counter_;
    TddfaResult td = run_tddfa(rgb, bbox);

    const bool use_6d = force_6drepnet || (
        pose6d_sess_.loaded() && (
            !td.ok ||
            (std::abs(td.yaw) >= 55.0f && (cnt % 4 == 0)) ||
            (cnt % 10 == 0)
        )
    );

    std::array<float, 9> R_mat{};
    float yaw = 0.0f, pitch = 0.0f, roll = 0.0f;
    std::string engine_used;

    if (use_6d) {
        Pose6DResult p6 = run_6drepnet(rgb, bbox);
        if (p6.ok) {
            R_mat = p6.rot; yaw = p6.yaw; pitch = p6.pitch; roll = p6.roll;
            engine_used = td.ok ? "6drepnet+3ddfa-v2-cpp20" : "6drepnet-cpp20";
        } else if (td.ok) {
            R_mat = td.rot; yaw = td.yaw; pitch = td.pitch; roll = td.roll;
            engine_used = "3ddfa-v2-cpp20";
        } else {
            Json err = Json::object();
            err["mode"] = "track_profile"; err["ok"] = false; err["error"] = "3D pose models unavailable";
            return err;
        }
    } else if (td.ok) {
        R_mat = td.rot; yaw = td.yaw; pitch = td.pitch; roll = td.roll;
        engine_used = "3ddfa-v2-cpp20";
    } else {
        Json err = Json::object();
        err["mode"] = "track_profile"; err["ok"] = false; err["error"] = "3D pose models unavailable";
        return err;
    }

    Json rot_json = Json::array();
    for (int r = 0; r < 3; ++r) {
        rot_json.push_back(Json::array({r4(R_mat[r * 3 + 0]), r4(R_mat[r * 3 + 1]), r4(R_mat[r * 3 + 2])}));
    }

    Json out = Json::object();
    out["mode"] = "track_profile";
    out["ok"] = true;
    out["yaw"] = r2(yaw);
    out["pitch"] = r2(pitch);
    out["roll"] = r2(roll);
    out["rotation_matrix"] = std::move(rot_json);
    out["translation"] = Json::array({r4(cx_n), r4(-cy_n), r4(box_sc)});
    out["confidence"] = r3(std::clamp(det_conf, 0.35f, 0.99f));
    out["engine"] = engine_used;
    out["inferenceMs"] = r1(now_monotonic_ms() - t0);
    return out;
}

Json VisionCCoreNode::track_profile_base64(const std::string& img_b64, bool force_6drepnet) {
    ImageRGB rgb;
    if (!decode_base64_image(img_b64, rgb)) {
        Json err = Json::object();
        err["mode"] = "track_profile"; err["ok"] = false; err["error"] = "Invalid JPEG frame";
        return err;
    }
    return track_profile_rgb(rgb, force_6drepnet);
}

Json VisionCCoreNode::calibrate_multiview(const std::vector<std::string>& frames_b64) {
    const double t0 = now_monotonic_ms();
    if (!tddfa_sess_.loaded() || !bfm_loaded_) {
        Json err = Json::object();
        err["mode"] = "calibrate"; err["ok"] = false; err["error"] = "3DDFA_V2 or BFM basis unavailable";
        return err;
    }

    std::array<double, 40> fused{};
    double w_sum = 0.0;
    int views_used = 0;
    const size_t limit = std::min<size_t>(5, frames_b64.size());
    for (size_t k = 0; k < limit; ++k) {
        ImageRGB rgb;
        if (!decode_base64_image(frames_b64[k], rgb)) continue;
        auto [bbox, det_conf] = detect_face_box(rgb);
        TddfaResult td = run_tddfa(rgb, bbox);
        if (!td.ok) continue;
        double yaw_abs = std::abs(td.yaw);
        double w = std::max(0.3, static_cast<double>(det_conf)) * ((yaw_abs >= 22.0 && yaw_abs <= 75.0) ? 1.25 : 1.0);
        for (int i = 0; i < 40; ++i) fused[i] += static_cast<double>(td.alpha_shp[i]) * w;
        w_sum += w;
        ++views_used;
    }

    if (views_used == 0 || w_sum <= 1e-6) {
        Json err = Json::object();
        err["mode"] = "calibrate"; err["ok"] = false; err["error"] = "No valid face frames decoded";
        return err;
    }

    float alpha[40];
    for (int i = 0; i < 40; ++i) alpha[i] = static_cast<float>(fused[i] / w_sum);

    // Reconstruct compact neutral 3DMM shape in parallel with OpenMP
    std::vector<float> verts(static_cast<size_t>(bfm_n_verts_) * 3);
    #pragma omp parallel for schedule(static)
    for (uint32_t v = 0; v < bfm_n_verts_; ++v) {
        for (int c = 0; c < 3; ++c) {
            float acc = bfm_u_[v * 3 + c];
            const float* wrow = bfm_w_shp_.data() + (static_cast<size_t>(v) * 3 + c) * 40;
            for (int k = 0; k < 40; ++k) acc += wrow[k] * alpha[k];
            verts[v * 3 + c] = acc;
        }
    }

    auto kp_pt = [&](int k) -> std::array<float, 3> {
        int idx = bfm_kp68_[k];
        return {verts[idx * 3 + 0], verts[idx * 3 + 1], verts[idx * 3 + 2]};
    };
    auto p0 = kp_pt(0), p16 = kp_pt(16);
    float bi_temp = std::sqrt((p16[0] - p0[0]) * (p16[0] - p0[0]) + (p16[1] - p0[1]) * (p16[1] - p0[1]) + (p16[2] - p0[2]) * (p16[2] - p0[2]));
    float norm_scale = 1.15f / std::max(bi_temp, 1e-4f);

    float vmin[3] = {1e9f, 1e9f, 1e9f};
    float vmax[3] = {-1e9f, -1e9f, -1e9f};
    for (uint32_t v = 0; v < bfm_n_verts_; ++v) {
        for (int c = 0; c < 3; ++c) {
            verts[v * 3 + c] *= norm_scale;
            vmin[c] = std::min(vmin[c], verts[v * 3 + c]);
            vmax[c] = std::max(vmax[c], verts[v * 3 + c]);
        }
    }
    float vcenter[3] = {0.5f * (vmin[0] + vmax[0]), 0.5f * (vmin[1] + vmax[1]), 0.5f * (vmin[2] + vmax[2])};
    float vspan[3] = {std::max(1e-4f, vmax[0] - vmin[0]), std::max(1e-4f, vmax[1] - vmin[1]), std::max(1e-4f, vmax[2] - vmin[2])};

    Json verts_j = Json::array();
    verts_j.as_array_mut().reserve(verts.size());
    Json uvs_j = Json::array();
    uvs_j.as_array_mut().reserve(static_cast<size_t>(bfm_n_verts_) * 2);
    for (uint32_t v = 0; v < bfm_n_verts_; ++v) {
        float x = verts[v * 3 + 0] - vcenter[0];
        float y = verts[v * 3 + 1] - vcenter[1];
        float z = verts[v * 3 + 2] - vcenter[2];
        verts[v * 3 + 0] = x; verts[v * 3 + 1] = y; verts[v * 3 + 2] = z;
        verts_j.push_back(r4(x));
        verts_j.push_back(r4(y));
        verts_j.push_back(r4(z));
        uvs_j.push_back(r4((x - (vmin[0] - vcenter[0])) / vspan[0]));
        uvs_j.push_back(r4((y - (vmin[1] - vcenter[1])) / vspan[1]));
    }

    Json tris_j = Json::array();
    tris_j.as_array_mut().reserve(bfm_tris_.size());
    for (int32_t idx : bfm_tris_) tris_j.push_back(idx);

    Json lm68_j = Json::array();
    for (int k = 0; k < 68; ++k) {
        auto pt = kp_pt(k);
        lm68_j.push_back(Json::array({r4(pt[0]), r4(pt[1]), r4(pt[2])}));
    }

    auto br = kp_pt(27), t0p = kp_pt(0), t16p = kp_pt(16);
    float w_norm = std::max(0.2f, std::sqrt(
        (t16p[0] - t0p[0]) * (t16p[0] - t0p[0]) +
        (t16p[1] - t0p[1]) * (t16p[1] - t0p[1]) +
        (t16p[2] - t0p[2]) * (t16p[2] - t0p[2])
    ));
    float temple_mid_z = 0.5f * (t0p[2] + t16p[2]);
    Json ratios = Json::object();
    ratios["noseTipZRatio"] = r4((kp_pt(30)[2] - br[2]) / w_norm);
    ratios["subnasaleZRatio"] = r4((kp_pt(33)[2] - br[2]) / w_norm);
    ratios["upperLipZRatio"] = r4((kp_pt(51)[2] - br[2]) / w_norm);
    ratios["lowerLipZRatio"] = r4((kp_pt(57)[2] - br[2]) / w_norm);
    ratios["chinZRatio"] = r4((kp_pt(8)[2] - br[2]) / w_norm);
    ratios["cheekZRatio"] = r4((0.5f * (kp_pt(2)[2] + kp_pt(14)[2]) - br[2]) / w_norm);
    ratios["jawGonionZRatio"] = r4((0.5f * (kp_pt(4)[2] + kp_pt(12)[2]) - br[2]) / w_norm);
    ratios["browZRatio"] = r4((0.5f * (kp_pt(19)[2] + kp_pt(24)[2]) - br[2]) / w_norm);
    ratios["depthToWidthRatio"] = r4(std::abs(kp_pt(30)[2] - temple_mid_z) / w_norm);

    Json alpha_j = Json::array();
    for (int i = 0; i < 40; ++i) alpha_j.push_back(r4(alpha[i]));

    Json tmj = Json::object();
    tmj["rightCondyle"] = bfm_kp68_[0];
    tmj["rightGonion"] = bfm_kp68_[4];
    tmj["chinMenton"] = bfm_kp68_[8];
    tmj["leftGonion"] = bfm_kp68_[12];
    tmj["leftCondyle"] = bfm_kp68_[16];

    Json out = Json::object();
    out["mode"] = "calibrate";
    out["ok"] = true;
    out["engine"] = "3ddfa-v2-cpp20";
    out["viewsUsed"] = views_used;
    out["alphaShp"] = std::move(alpha_j);
    out["vertices"] = std::move(verts_j);
    out["triangles"] = std::move(tris_j);
    out["uvs"] = std::move(uvs_j);
    out["tmj_indices"] = std::move(tmj);
    out["landmarks68"] = std::move(lm68_j);
    out["anthropometricRatios"] = std::move(ratios);
    out["inferenceMs"] = r1(now_monotonic_ms() - t0);
    return out;
}

void VisionCCoreNode::on_depth_update(const std::shared_ptr<const TopicMessage>& msg) {
    if (!msg || !msg->depth_array) return;
    std::lock_guard<std::mutex> lk(depth_mu_);
    last_depth_unit_ = msg->depth_array;
    last_depth_w_ = msg->json_payload.get_int("width", 252);
    last_depth_h_ = msg->json_payload.get_int("height", 252);
    last_crop_bounds_ = msg->crop_bounds;
}

void VisionCCoreNode::on_camera_frame(const std::shared_ptr<const TopicMessage>& msg) {
    if (!msg || !msg->frame_packet) return;
    const auto& pkt = *msg->frame_packet;
    frames_processed_.fetch_add(1, std::memory_order_relaxed);

    // 1. Sub-millisecond OpenMP C Ear & TMJ + 3D Face Geometry kernels
    if (pkt.landmark_count >= 468 && pkt.landmarks_xyz.size() >= 468 * 3) {
        const double t0 = now_monotonic_ms();
        float metrics[16] = {};
        float sig8[8] = {};
        compute_ear_and_tmj_metrics(pkt.landmarks_xyz.data(), pkt.landmark_count, pkt.video_aspect, metrics, sig8);
        const int st_code = static_cast<int>(std::lround(metrics[15]));
        const char* status_str = st_code == 2 ? "asymmetric" : (st_code == 1 ? "mild_tilt" : "balanced");
        last_ear_status_ = status_str;

        Json ear = Json::object();
        ear["leftEarToTmjMm"] = r1(metrics[0]);
        ear["rightEarToTmjMm"] = r1(metrics[1]);
        ear["earToTmjAsymmetryPct"] = r1(metrics[2]);
        ear["interAuricularTiltDeg"] = r1(metrics[3]);
        ear["headPostureShiftPct"] = r1(metrics[4]);
        ear["earHeightRatio"] = r3(metrics[5]);
        ear["chinDeviationMm"] = r1(metrics[6]);
        ear["chinDeviationPct"] = r1(metrics[7]);
        ear["rightEarAnchor"] = Json::array({r4(metrics[8]), r4(metrics[9]), r4(metrics[10])});
        ear["leftEarAnchor"] = Json::array({r4(metrics[11]), r4(metrics[12]), r4(metrics[13])});
        ear["earScale"] = r3(metrics[14]);
        ear["earAlignmentStatus"] = status_str;
        Json sig_arr = Json::array();
        for (int i = 0; i < 8; ++i) sig_arr.push_back(r4(sig8[i]));
        ear["earProfileSignature"] = std::move(sig_arr);
        ear["computeMs"] = r3(now_monotonic_ms() - t0);
        ear["engine"] = "neuropain_engine (C++20 + OpenMP C)";

        auto ear_msg = std::make_shared<TopicMessage>();
        ear_msg->topic = "/ear/metrics";
        ear_msg->target_client_id = pkt.client_id;
        ear_msg->json_payload = std::move(ear);
        bus_.publish(ear_msg);

        if (pkt.request_mesh || pkt.request_binary_mesh) {
            const double tm0 = now_monotonic_ms();
            std::shared_ptr<const std::vector<float>> d_ptr;
            int dh = 0, dw = 0;
            std::array<float, 4> bounds = {0.22f, 0.10f, 0.78f, 0.86f};
            {
                std::lock_guard<std::mutex> lk(depth_mu_);
                d_ptr = last_depth_unit_;
                dh = last_depth_h_;
                dw = last_depth_w_;
                bounds = last_crop_bounds_;
            }
            const float d_str = std::clamp((pkt.z_depth_gain - 0.55f) * 0.28f, 0.04f, 0.18f);
            std::vector<float> pos3d(static_cast<size_t>(pkt.landmark_count) * 3);
            compute_3d_face_geometry(
                pkt.landmarks_xyz.data(),
                pkt.landmark_count,
                pkt.video_aspect,
                pkt.z_depth_gain,
                pkt.cheek_puff,
                pkt.cheek_squint_l,
                pkt.cheek_squint_r,
                pkt.mouth_pucker,
                d_ptr ? d_ptr->data() : nullptr,
                dh,
                dw,
                d_str,
                bounds.data(),
                pos3d.data()
            );

            auto mesh_msg = std::make_shared<TopicMessage>();
            mesh_msg->topic = "/face/mesh_3d";
            mesh_msg->target_client_id = pkt.client_id;

            if (pkt.request_binary_mesh) {
                // Binary Float32Array frame: 4-byte magic "NP3D" + uint32 vertexCount + float32[N*3]
                auto bin = std::make_shared<std::vector<uint8_t>>(8 + pos3d.size() * sizeof(float));
                std::memcpy(bin->data(), "NP3D", 4);
                uint32_t vc = static_cast<uint32_t>(pkt.landmark_count);
                std::memcpy(bin->data() + 4, &vc, 4);
                std::memcpy(bin->data() + 8, pos3d.data(), pos3d.size() * sizeof(float));
                mesh_msg->binary_payload = bin;
            }

            Json mjson = Json::object();
            mjson["vertexCount"] = pkt.landmark_count;
            if (!pkt.request_binary_mesh) {
                Json pos_arr = Json::array();
                pos_arr.as_array_mut().reserve(pos3d.size());
                for (float v : pos3d) pos_arr.push_back(r4(v));
                mjson["positions"] = std::move(pos_arr);
            }
            mjson["cheekPuff"] = r3(pkt.cheek_puff);
            mjson["depthStrengthClamped"] = r3(d_str);
            mjson["smoothingPasses"] = 1;
            mjson["smoothingLambda"] = 0.25;
            const double mesh_ms = now_monotonic_ms() - tm0;
            double prev_ema = ema_compute_ms_.load(std::memory_order_relaxed);
            double next_ema = prev_ema <= 0.0 ? mesh_ms : (prev_ema * 0.85 + mesh_ms * 0.15);
            ema_compute_ms_.store(next_ema, std::memory_order_relaxed);
            mjson["computeMs"] = r3(mesh_ms);
            mjson["emaComputeMs"] = r3(next_ema);
            mjson["engine"] = "neuropain_engine (C++20 + OpenMP C)";
            mesh_msg->json_payload = std::move(mjson);
            bus_.publish(mesh_msg);
        }

        // Keep face bbox warm from live MediaPipe landmarks so FaceBoxes only runs when tracking is lost!
        if (!pkt.rgb.empty()) {
            float min_x = 1.0f, max_x = 0.0f, min_y = 1.0f, max_y = 0.0f;
            for (int i = 0; i < 468; ++i) {
                min_x = std::min(min_x, pkt.landmarks_xyz[i * 3 + 0]);
                max_x = std::max(max_x, pkt.landmarks_xyz[i * 3 + 0]);
                min_y = std::min(min_y, pkt.landmarks_xyz[i * 3 + 1]);
                max_y = std::max(max_y, pkt.landmarks_xyz[i * 3 + 1]);
            }
            if (max_x - min_x > 0.06f && max_y - min_y > 0.08f) {
                std::unique_lock<std::mutex> lk(pose_mu_, std::try_to_lock);
                if (lk.owns_lock()) {
                    last_tracked_bbox_ = {
                        std::max(0.0f, min_x * pkt.rgb.width),
                        std::max(0.0f, min_y * pkt.rgb.height),
                        std::min(static_cast<float>(pkt.rgb.width), max_x * pkt.rgb.width),
                        std::min(static_cast<float>(pkt.rgb.height), max_y * pkt.rgb.height)
                    };
                    last_bbox_ts_ms_ = now_monotonic_ms();
                    has_tracked_bbox_ = true;
                }
            }
        }
    }
}

void VisionCCoreNode::on_profile_frame(const std::shared_ptr<const TopicMessage>& msg) {
    if (!msg || !msg->frame_packet) return;
    const auto& pkt = *msg->frame_packet;

    // Step 1: Run 6DRepNet / 3DDFA-V2 strictly in profile mode (|yaw| >= 32°), explicit request, or tracking lost!
    // Runs on dedicated async_latest_only thread so 30-60 FPS camera/mesh pipeline NEVER stalls!
    const bool tracking_lost = pkt.landmark_count < 468;
    const bool want_pose = pkt.request_pose_90 || std::abs(pkt.yaw_hint) >= 32.0f || (tracking_lost && !pkt.client_id.empty());
    if (!want_pose || pkt.rgb.empty() || (!tddfa_sess_.loaded() && !pose6d_sess_.loaded())) return;

    const double now = now_monotonic_ms();
    std::lock_guard<std::mutex> lk(pose_mu_);
    if (now - last_profile_ms_ < 200.0) return; // <= 5 Hz profile cadence
    last_profile_ms_ = now;
    if (tracking_lost) has_tracked_bbox_ = false; // Force FaceBoxes re-acquire when tracking is lost

    const double tp0 = now_monotonic_ms();
    Json pose = track_profile_rgb(pkt.rgb, false);
    const double prof_ms = now_monotonic_ms() - tp0;
    double prev_pema = ema_profile_ms_.load(std::memory_order_relaxed);
    ema_profile_ms_.store(prev_pema <= 0.0 ? prof_ms : (prev_pema * 0.80 + prof_ms * 0.20), std::memory_order_relaxed);

    if (pose.get_bool("ok", false)) {
        pose["mode"] = std::abs(pose.get_double("yaw", 0.0)) >= 32.0 ? "backend_profile" : "mediapipe_frontal";
        pose["emaProfileMs"] = r1(ema_profile_ms_.load(std::memory_order_relaxed));
        auto pmsg = std::make_shared<TopicMessage>();
        pmsg->topic = "/face/pose_90";
        pmsg->target_client_id = pkt.client_id;
        pmsg->json_payload = std::move(pose);
        bus_.publish(pmsg);
    }
}

Json VisionCCoreNode::status() const {
    Json s = Json::object();
    s["tddfaReady"] = tddfa_sess_.loaded() && bfm_loaded_;
    s["repnet6dReady"] = pose6d_sess_.loaded();
    s["faceboxesReady"] = faceboxes_sess_.loaded();
    s["compactVertexCount"] = static_cast<int>(bfm_n_verts_);
    s["ortProviders"] = Json::array({OrtRuntime::instance().active_provider()});
    s["engine"] = (tddfa_sess_.loaded() && pose6d_sess_.loaded()) ? "3ddfa-v2-onnx+6drepnet-onnx-cpp20" : "fallback";
    s["loadError"] = load_error_.empty() ? Json(nullptr) : Json(load_error_);
    return s;
}

Json VisionCCoreNode::health() const {
    Json h = Json::object();
    h["node"] = "vision_c_core_node";
    h["ready"] = true;
    h["framesProcessed"] = static_cast<int64_t>(frames_processed_.load());
    h["emaComputeMs"] = r3(ema_compute_ms_.load());
    h["emaProfileMs"] = r1(ema_profile_ms_.load());
    h["cCoreReady"] = true;
    h["lastEarStatus"] = last_ear_status_;
    h["publishers"] = Json::array({"/face/mesh_3d", "/face/pose_90", "/ear/metrics"});
    h["subscriptions"] = Json::array({"/camera/image_raw", "/face/depth_normal"});
    h["services"] = Json::array({});
    return h;
}

} // namespace neuropain
