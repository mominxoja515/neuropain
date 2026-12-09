#include "camera_node.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace neuropain {

namespace {

inline uint8_t clamp_u8(int v) {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

// Fast integer BT.601 YUYV (4:2:2 uncompressed) -> RGB24 conversion (zero JPEG artifacts!)
void yuyv_to_rgb24(const uint8_t* yuyv, int width, int height, std::vector<uint8_t>& out_rgb) {
    out_rgb.resize(static_cast<size_t>(width) * height * 3u);
    const int pairs = (width * height) / 2;
    #pragma omp parallel for schedule(static) if(pairs > 32768)
    for (int i = 0; i < pairs; ++i) {
        const uint8_t* src = yuyv + static_cast<size_t>(i) * 4u;
        uint8_t* dst = out_rgb.data() + static_cast<size_t>(i) * 6u;

        const int y0 = static_cast<int>(src[0]) - 16;
        const int u  = static_cast<int>(src[1]) - 128;
        const int y1 = static_cast<int>(src[2]) - 16;
        const int v  = static_cast<int>(src[3]) - 128;

        const int c0 = 298 * y0;
        const int c1 = 298 * y1;
        const int r_add = 409 * v + 128;
        const int g_add = -100 * u - 208 * v + 128;
        const int b_add = 516 * u + 128;

        dst[0] = clamp_u8((c0 + r_add) >> 8);
        dst[1] = clamp_u8((c0 + g_add) >> 8);
        dst[2] = clamp_u8((c0 + b_add) >> 8);
        dst[3] = clamp_u8((c1 + r_add) >> 8);
        dst[4] = clamp_u8((c1 + g_add) >> 8);
        dst[5] = clamp_u8((c1 + b_add) >> 8);
    }
}

int xioctl(int fd, unsigned long request, void* arg) {
    int r = 0;
    do {
        r = ioctl(fd, request, arg);
    } while (r == -1 && errno == EINTR);
    return r;
}

bool set_v4l2_ctrl(int fd, uint32_t id, int32_t value) {
    struct v4l2_control ctrl{};
    ctrl.id = id;
    ctrl.value = value;
    return xioctl(fd, VIDIOC_S_CTRL, &ctrl) == 0;
}

bool get_v4l2_ctrl(int fd, uint32_t id, int32_t& out_value) {
    struct v4l2_control ctrl{};
    ctrl.id = id;
    if (xioctl(fd, VIDIOC_G_CTRL, &ctrl) != 0) return false;
    out_value = ctrl.value;
    return true;
}

std::string reset_v4l2_ctrl_to_default_and_describe(int fd, uint32_t id, const char* name) {
    struct v4l2_queryctrl qctrl{};
    qctrl.id = id;
    if (xioctl(fd, VIDIOC_QUERYCTRL, &qctrl) != 0 || (qctrl.flags & V4L2_CTRL_FLAG_DISABLED)) {
        return std::string(name) + "=unsupported";
    }
    int32_t before = 0;
    const bool got_before = get_v4l2_ctrl(fd, id, before);
    bool set_ok = false;
    if (!(qctrl.flags & V4L2_CTRL_FLAG_READ_ONLY)) {
        set_ok = set_v4l2_ctrl(fd, id, qctrl.default_value);
    }
    int32_t after = before;
    get_v4l2_ctrl(fd, id, after);
    return std::string(name) + "=[before:" + (got_before ? std::to_string(before) : "?") +
           " def:" + std::to_string(qctrl.default_value) +
           " range:" + std::to_string(qctrl.minimum) + ".." + std::to_string(qctrl.maximum) +
           " after:" + std::to_string(after) + (set_ok ? " reset:ok]" : " reset:ro/err]");
}

} // namespace

// ============================================================================
// BackgroundDriftDetector
// ============================================================================

void BackgroundDriftDetector::reset() {
    baseline_ready_ = false;
    settle_accum_count_ = 0;
    base_r_ = 0.0;
    base_g_ = 0.0;
    base_b_ = 0.0;
}

BackgroundDriftDetector::DriftStatus BackgroundDriftDetector::update_from_patch_rgb(
    float r,
    float g,
    float b,
    bool settled
) {
    DriftStatus st;
    st.bg_mean_rgb = {r, g, b};
    if (!settled) return st;

    if (!baseline_ready_) {
        base_r_ += r;
        base_g_ += g;
        base_b_ += b;
        ++settle_accum_count_;
        if (settle_accum_count_ >= 10) {
            base_r_ /= settle_accum_count_;
            base_g_ /= settle_accum_count_;
            base_b_ /= settle_accum_count_;
            baseline_ready_ = true;
        }
        st.baseline_ready = baseline_ready_;
        return st;
    }

    st.baseline_ready = true;
    const double base_luma = std::max(15.0, 0.2126 * base_r_ + 0.7152 * base_g_ + 0.0722 * base_b_);
    const double cur_luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    st.luma_rel_delta = static_cast<float>(std::abs(cur_luma - base_luma) / base_luma);

    const double base_g_safe = std::max(12.0, base_g_);
    const double cur_g_safe = std::max(12.0, static_cast<double>(g));
    const double base_rg = base_r_ / base_g_safe;
    const double base_bg = base_b_ / base_g_safe;
    const double cur_rg = static_cast<double>(r) / cur_g_safe;
    const double cur_bg = static_cast<double>(b) / cur_g_safe;

    st.chroma_rg_delta = static_cast<float>(std::abs(cur_rg - base_rg));
    st.chroma_bg_delta = static_cast<float>(std::abs(cur_bg - base_bg));
    st.ae_drift = st.luma_rel_delta > 0.085f;
    st.wb_drift = (st.chroma_rg_delta > 0.055f || st.chroma_bg_delta > 0.055f);
    return st;
}

BackgroundDriftDetector::DriftStatus BackgroundDriftDetector::update_from_rgb(
    const ImageRGB& rgb,
    bool settled
) {
    if (rgb.empty() || rgb.width < 32 || rgb.height < 32) return DriftStatus{};
    const int pw = std::max(8, rgb.width / 10);
    const int ph = std::max(8, rgb.height / 10);
    double sr = 0.0, sg = 0.0, sb = 0.0;
    int cnt = 0;

    // Sample top-left and top-right background corners (outside typical face ROI)
    for (int corner = 0; corner < 2; ++corner) {
        const int x0 = corner == 0 ? 4 : std::max(4, rgb.width - pw - 4);
        const int x1 = std::min(rgb.width - 1, x0 + pw);
        const int y0 = 4;
        const int y1 = std::min(rgb.height - 1, y0 + ph);
        for (int y = y0; y < y1; y += 2) {
            const uint8_t* row = rgb.data.data() + static_cast<size_t>(y) * rgb.width * 3u;
            for (int x = x0; x < x1; x += 2) {
                sr += row[x * 3 + 0];
                sg += row[x * 3 + 1];
                sb += row[x * 3 + 2];
                ++cnt;
            }
        }
    }
    if (cnt <= 0) return DriftStatus{};
    return update_from_patch_rgb(
        static_cast<float>(sr / cnt),
        static_cast<float>(sg / cnt),
        static_cast<float>(sb / cnt),
        settled
    );
}

// ============================================================================
// CameraNode
// ============================================================================

CameraNode::CameraNode(ROS2TopicBus& bus) : bus_(bus) {
    std::error_code ec;
    v4l2_present_ = std::filesystem::exists("/dev/video0", ec);
}

CameraNode::~CameraNode() {
    stop_v4l2();
}

void CameraNode::reset_v4l2_ptz_defaults(int fd) {
    if (fd < 0) return;
    // Reset hardware zoom/pan/tilt controls to driver defaults ONCE at startup; never drive PTZ dynamically.
    std::string report;
    auto append_ctrl = [&](uint32_t id, const char* label) {
        if (!report.empty()) report += " | ";
        report += reset_v4l2_ctrl_to_default_and_describe(fd, id, label);
    };
#ifdef V4L2_CID_ZOOM_ABSOLUTE
    append_ctrl(V4L2_CID_ZOOM_ABSOLUTE, "zoom_absolute");
#endif
#ifdef V4L2_CID_PAN_ABSOLUTE
    append_ctrl(V4L2_CID_PAN_ABSOLUTE, "pan_absolute");
#endif
#ifdef V4L2_CID_TILT_ABSOLUTE
    append_ctrl(V4L2_CID_TILT_ABSOLUTE, "tilt_absolute");
#endif
#ifdef V4L2_CID_ZOOM_CONTINUOUS
    append_ctrl(V4L2_CID_ZOOM_CONTINUOUS, "zoom_continuous");
#endif
#ifdef V4L2_CID_PAN_SPEED
    append_ctrl(V4L2_CID_PAN_SPEED, "pan_speed");
#endif
#ifdef V4L2_CID_TILT_SPEED
    append_ctrl(V4L2_CID_TILT_SPEED, "tilt_speed");
#endif
    int32_t exp_prio_before = -1;
    const bool had_exp_prio = get_v4l2_ctrl(fd, V4L2_CID_EXPOSURE_AUTO_PRIORITY, exp_prio_before);
    const bool exp_prio_ok = set_v4l2_ctrl(fd, V4L2_CID_EXPOSURE_AUTO_PRIORITY, 0);
    int32_t exp_prio_after = -1;
    get_v4l2_ctrl(fd, V4L2_CID_EXPOSURE_AUTO_PRIORITY, exp_prio_after);

    std::cout << "[ROS2:camera_node] V4L2 PTZ startup reset -> " << report
              << " | exposure_dynamic_framerate(0)="
              << (had_exp_prio ? (std::to_string(exp_prio_before) + "->" + std::to_string(exp_prio_after) + (exp_prio_ok ? " ok" : " err")) : "unsupported")
              << "\n";
}

void CameraNode::enable_v4l2_auto_controls(int fd) {
    if (fd < 0) return;
    // Allow continuous auto white-balance & auto-exposure adaptation (prevent dark/red lock)
    set_v4l2_ctrl(fd, V4L2_CID_AUTO_WHITE_BALANCE, 1);
    set_v4l2_ctrl(fd, V4L2_CID_EXPOSURE_AUTO, V4L2_EXPOSURE_APERTURE_PRIORITY);
    set_v4l2_ctrl(fd, V4L2_CID_AUTOGAIN, 1);
    // Disable dynamic low-light framerate throttling so UVC keeps max sensor FPS
    set_v4l2_ctrl(fd, V4L2_CID_EXPOSURE_AUTO_PRIORITY, 0);
    awb_locked_.store(false, std::memory_order_relaxed);
    ae_locked_.store(false, std::memory_order_relaxed);
    gain_locked_.store(false, std::memory_order_relaxed);
}

void CameraNode::attempt_v4l2_control_lock(int fd) {
    // 1. Lock Auto White Balance
    bool awb_ok = set_v4l2_ctrl(fd, V4L2_CID_AUTO_WHITE_BALANCE, 0);
    awb_locked_.store(awb_ok, std::memory_order_relaxed);

    // 2. Lock Auto Exposure (read current absolute exposure first, then switch to manual)
    int32_t cur_exp = 0;
    bool has_exp = get_v4l2_ctrl(fd, V4L2_CID_EXPOSURE_ABSOLUTE, cur_exp);
    bool ae_ok = set_v4l2_ctrl(fd, V4L2_CID_EXPOSURE_AUTO, V4L2_EXPOSURE_MANUAL);
    if (ae_ok && has_exp && cur_exp > 0) {
        set_v4l2_ctrl(fd, V4L2_CID_EXPOSURE_ABSOLUTE, cur_exp);
    }
    ae_locked_.store(ae_ok, std::memory_order_relaxed);

    // 3. Lock Auto Gain
    int32_t cur_gain = 0;
    bool has_gain = get_v4l2_ctrl(fd, V4L2_CID_GAIN, cur_gain);
    bool gain_ok = set_v4l2_ctrl(fd, V4L2_CID_AUTOGAIN, 0);
    if (gain_ok && has_gain) {
        set_v4l2_ctrl(fd, V4L2_CID_GAIN, cur_gain);
    }
    gain_locked_.store(gain_ok, std::memory_order_relaxed);

    std::cout << "[ROS2:camera_node] V4L2 settle lock -> AWB:" << (awb_ok ? "LOCKED" : "auto/unsupported")
              << " AE:" << (ae_ok ? "LOCKED" : "auto/unsupported")
              << " Gain:" << (gain_ok ? "LOCKED" : "auto/unsupported") << "\n";
}

bool CameraNode::apply_low_light_gamma_clahe_lift(
    ImageRGB& rgb,
    float raw_mean_luma,
    float gamma,
    float luma_threshold
) {
    if (rgb.empty() || rgb.width < 16 || rgb.height < 16 || raw_mean_luma >= luma_threshold) {
        return false;
    }

    const int w = rgb.width;
    const int h = rgb.height;
    const float safe_gamma = std::max(1.01f, gamma);
    const float inv_gamma = 1.0f / safe_gamma;
    const float alpha = std::clamp((luma_threshold - raw_mean_luma) / 36.0f, 0.25f, 1.0f);

    // 1. Subsampled mean RGB to gently neutralize UVC dark-red indoor cast without harming skin chroma
    double sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
    int sample_cnt = 0;
    for (int y = 0; y < h; y += 4) {
        const uint8_t* row = rgb.data.data() + static_cast<size_t>(y) * w * 3u;
        for (int x = 0; x < w; x += 4) {
            sum_r += row[x * 3 + 0];
            sum_g += row[x * 3 + 1];
            sum_b += row[x * 3 + 2];
            ++sample_cnt;
        }
    }
    float sR = 1.0f, sG = 1.0f, sB = 1.0f;
    if (sample_cnt > 0) {
        const float mR = static_cast<float>(sum_r / sample_cnt);
        const float mG = static_cast<float>(sum_g / sample_cnt);
        const float mB = static_cast<float>(sum_b / sample_cnt);
        const float gray = (mR + mG + mB) / 3.0f;
        const float wb_w = 0.55f * alpha;
        const float tR = std::clamp(gray / std::max(8.0f, mR), 0.85f, 1.16f);
        const float tG = std::clamp(gray / std::max(8.0f, mG), 0.92f, 1.12f);
        const float tB = std::clamp(gray / std::max(8.0f, mB), 0.90f, 1.20f);
        sR = 1.0f + (tR - 1.0f) * wb_w;
        sG = 1.0f + (tG - 1.0f) * wb_w;
        sB = 1.0f + (tB - 1.0f) * wb_w;
    }

    // 2. Precomputed 256-entry Gamma Lift LUT (`gamma = 1.35` -> `x^(1/1.35)`)
    std::array<uint8_t, 256> gamma_lut{};
    for (int i = 0; i < 256; ++i) {
        const float xn = static_cast<float>(i) / 255.0f;
        const float lifted = (1.0f - alpha) * xn + alpha * std::pow(xn, inv_gamma);
        gamma_lut[static_cast<size_t>(i)] = clamp_u8(static_cast<int>(std::lround(lifted * 255.0f)));
    }

    // 3. Lightweight 4x4 tile luminance CLAHE (64 bins, clipLimit = 2.0) on post-gamma luma
    constexpr int kTilesX = 4;
    constexpr int kTilesY = 4;
    constexpr int kBins = 64;
    std::array<std::array<std::array<uint8_t, kBins>, kTilesX>, kTilesY> tile_cdf{};

    for (int ty = 0; ty < kTilesY; ++ty) {
        const int y0 = (ty * h) / kTilesY;
        const int y1 = ((ty + 1) * h) / kTilesY;
        for (int tx = 0; tx < kTilesX; ++tx) {
            const int x0 = (tx * w) / kTilesX;
            const int x1 = ((tx + 1) * w) / kTilesX;
            std::array<int, kBins> hist{};
            int total = 0;
            for (int y = y0; y < y1; y += 2) {
                const uint8_t* row = rgb.data.data() + static_cast<size_t>(y) * w * 3u;
                for (int x = x0; x < x1; x += 2) {
                    const int r = gamma_lut[clamp_u8(static_cast<int>(row[x * 3 + 0] * sR))];
                    const int g = gamma_lut[clamp_u8(static_cast<int>(row[x * 3 + 1] * sG))];
                    const int b = gamma_lut[clamp_u8(static_cast<int>(row[x * 3 + 2] * sB))];
                    const int yv = (77 * r + 150 * g + 29 * b) >> 8;
                    ++hist[yv >> 2];
                    ++total;
                }
            }
            if (total <= 0) {
                for (int b = 0; b < kBins; ++b) {
                    tile_cdf[ty][tx][b] = static_cast<uint8_t>(std::min(255, b * 4 + 2));
                }
                continue;
            }
            const int clip_limit = std::max(2, static_cast<int>(2.0f * static_cast<float>(total) / kBins));
            int excess = 0;
            for (int b = 0; b < kBins; ++b) {
                if (hist[b] > clip_limit) {
                    excess += hist[b] - clip_limit;
                    hist[b] = clip_limit;
                }
            }
            const int add_all = excess / kBins;
            const int rem = excess % kBins;
            int accum = 0;
            for (int b = 0; b < kBins; ++b) {
                hist[b] += add_all + (b < rem ? 1 : 0);
                accum += hist[b];
                tile_cdf[ty][tx][b] = clamp_u8(static_cast<int>(std::lround(255.0f * accum / total)));
            }
        }
    }

    // 4. Apply WB neutralization + gamma lift + luminance-preserving CLAHE blend (OpenMP SIMD)
    const float clahe_w = 0.32f * alpha;
    const float inv_tw = static_cast<float>(kTilesX) / static_cast<float>(w);
    const float inv_th = static_cast<float>(kTilesY) / static_cast<float>(h);

    #pragma omp parallel for schedule(static) if(h >= 120)
    for (int y = 0; y < h; ++y) {
        uint8_t* row = rgb.data.data() + static_cast<size_t>(y) * w * 3u;
        const float fy = (static_cast<float>(y) + 0.5f) * inv_th - 0.5f;
        const int ty0 = std::clamp(static_cast<int>(std::floor(fy)), 0, kTilesY - 1);
        const int ty1 = std::min(kTilesY - 1, ty0 + 1);
        const float wy = std::clamp(fy - static_cast<float>(ty0), 0.0f, 1.0f);

        for (int x = 0; x < w; ++x) {
            const float fx = (static_cast<float>(x) + 0.5f) * inv_tw - 0.5f;
            const int tx0 = std::clamp(static_cast<int>(std::floor(fx)), 0, kTilesX - 1);
            const int tx1 = std::min(kTilesX - 1, tx0 + 1);
            const float wx = std::clamp(fx - static_cast<float>(tx0), 0.0f, 1.0f);

            const int r = gamma_lut[clamp_u8(static_cast<int>(row[x * 3 + 0] * sR))];
            const int g = gamma_lut[clamp_u8(static_cast<int>(row[x * 3 + 1] * sG))];
            const int b = gamma_lut[clamp_u8(static_cast<int>(row[x * 3 + 2] * sB))];

            const int yv = (77 * r + 150 * g + 29 * b) >> 8;
            const int bin = std::clamp(yv >> 2, 0, kBins - 1);

            const float c00 = tile_cdf[ty0][tx0][bin];
            const float c10 = tile_cdf[ty0][tx1][bin];
            const float c01 = tile_cdf[ty1][tx0][bin];
            const float c11 = tile_cdf[ty1][tx1][bin];
            const float top = c00 + (c10 - c00) * wx;
            const float bot = c01 + (c11 - c01) * wx;
            const float y_clahe = top + (bot - top) * wy;

            const float y_in = static_cast<float>(std::max(1, yv));
            const float y_target = y_in * (1.0f - clahe_w) + y_clahe * clahe_w;
            // Clamp per-pixel gain so shadows lift gently without blowing out skin noise
            const float scale = std::clamp(y_target / y_in, 0.85f, 1.55f);

            row[x * 3 + 0] = clamp_u8(static_cast<int>(std::lround(r * scale)));
            row[x * 3 + 1] = clamp_u8(static_cast<int>(std::lround(g * scale)));
            row[x * 3 + 2] = clamp_u8(static_cast<int>(std::lround(b * scale)));
        }
    }
    return true;
}

bool CameraNode::start_v4l2(
    const std::string& device_path,
    int req_width,
    int req_height,
    int req_fps,
    const std::string& shm_name
) {
    stop_v4l2();
    v4l2_device_ = device_path;
    req_width_ = std::max(160, std::min(static_cast<int>(kShmMaxWidth), req_width));
    req_height_ = std::max(120, std::min(static_cast<int>(kShmMaxHeight), req_height));
    req_fps_ = std::max(10, std::min(60, req_fps));
    v4l2_error_.clear();

    // Always open shared memory buffer so external tools can attach cleanly
    if (!shm_writer_.open(shm_name, false)) {
        std::cerr << "[ROS2:camera_node] Warning: could not open POSIX SHM " << shm_name << "\n";
    }

    int fd = ::open(device_path.c_str(), O_RDWR | O_NONBLOCK);
    if (fd < 0) {
        v4l2_error_ = std::string("open(") + device_path + ") failed: " + std::strerror(errno);
        v4l2_present_ = false;
        v4l2_active_.store(false, std::memory_order_relaxed);
        return false;
    }

    struct v4l2_capability cap{};
    if (xioctl(fd, VIDIOC_QUERYCAP, &cap) != 0 || !(cap.capabilities & V4L2_CAP_VIDEO_CAPTURE)) {
        v4l2_error_ = "V4L2 device does not support video capture";
        ::close(fd);
        return false;
    }

    // Prefer V4L2_PIX_FMT_MJPEG (MJPG @ 60fps) to remove USB 24 FPS YUYV bandwidth cap;
    // fall back gracefully to YUYV on sensors whose firmware only exposes YUYV.
    struct v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width = static_cast<uint32_t>(req_width_);
    fmt.fmt.pix.height = static_cast<uint32_t>(req_height_);
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_MJPEG;
    fmt.fmt.pix.field = V4L2_FIELD_NONE;

    bool got_mjpeg = (xioctl(fd, VIDIOC_S_FMT, &fmt) == 0 && fmt.fmt.pix.pixelformat == V4L2_PIX_FMT_MJPEG);
    if (got_mjpeg) {
        v4l2_pixel_format_ = "MJPG";
        v4l2_is_mjpeg_.store(true, std::memory_order_relaxed);
    } else {
        fmt = {};
        fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        fmt.fmt.pix.width = static_cast<uint32_t>(req_width_);
        fmt.fmt.pix.height = static_cast<uint32_t>(req_height_);
        fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
        fmt.fmt.pix.field = V4L2_FIELD_NONE;
        if (xioctl(fd, VIDIOC_S_FMT, &fmt) != 0 || fmt.fmt.pix.pixelformat != V4L2_PIX_FMT_YUYV) {
            v4l2_error_ = "V4L2 camera supports neither MJPEG nor YUYV";
            ::close(fd);
            return false;
        }
        v4l2_pixel_format_ = "YUYV";
        v4l2_is_mjpeg_.store(false, std::memory_order_relaxed);
    }

    req_width_ = static_cast<int>(fmt.fmt.pix.width);
    req_height_ = static_cast<int>(fmt.fmt.pix.height);
    last_width_.store(req_width_, std::memory_order_relaxed);
    last_height_.store(req_height_, std::memory_order_relaxed);

    // Request target framerate (60 fps for MJPG; kernel clamps cleanly to sensor max)
    struct v4l2_streamparm parm{};
    parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    parm.parm.capture.timeperframe.numerator = 1;
    parm.parm.capture.timeperframe.denominator = static_cast<uint32_t>(req_fps_);
    if (xioctl(fd, VIDIOC_S_PARM, &parm) == 0 && parm.parm.capture.timeperframe.numerator > 0) {
        const int granted = static_cast<int>(
            parm.parm.capture.timeperframe.denominator / parm.parm.capture.timeperframe.numerator
        );
        if (granted >= 10 && granted <= 120) req_fps_ = granted;
    }

    // Reset hardware zoom/pan/tilt controls to defaults ONCE at startup & log camera report
    reset_v4l2_ptz_defaults(fd);
    // Start with continuous AWB/AE auto-adaptation and dynamic framerate throttling OFF
    enable_v4l2_auto_controls(fd);

    v4l2_fd_ = fd;
    v4l2_present_ = true;
    v4l2_stop_.store(false, std::memory_order_relaxed);
    v4l2_active_.store(true, std::memory_order_relaxed);
    drift_detector_.reset();
    recent_ts_ms_.clear();

    v4l2_thread_ = std::thread([this]() { v4l2_capture_loop(); });
    std::cout << "[ROS2:camera_node] V4L2 owner active: " << device_path
              << " (" << req_width_ << "x" << req_height_ << " " << v4l2_pixel_format_
              << " @ " << req_fps_ << "fps) | SHM: " << shm_writer_.path() << "\n";
    return true;
}

void CameraNode::stop_v4l2() {
    v4l2_stop_.store(true, std::memory_order_relaxed);
    preview_cv_.notify_all();
    if (v4l2_thread_.joinable()) {
        v4l2_thread_.join();
    }
    if (v4l2_fd_ >= 0) {
        ::close(v4l2_fd_);
        v4l2_fd_ = -1;
    }
    v4l2_active_.store(false, std::memory_order_relaxed);
    preview_cv_.notify_all();
}

void CameraNode::v4l2_capture_loop() {
    struct MappedBuf {
        void* start = nullptr;
        size_t length = 0;
    };

    // Zero-queue latest-frame V4L2 ring (equivalent to CAP_PROP_BUFFERSIZE = 1 with safe DMA ping-pong)
    struct v4l2_requestbuffers req{};
    req.count = 2;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(v4l2_fd_, VIDIOC_REQBUFS, &req) != 0 || req.count < 1) {
        req = {};
        req.count = 1;
        req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        req.memory = V4L2_MEMORY_MMAP;
        if (xioctl(v4l2_fd_, VIDIOC_REQBUFS, &req) != 0 || req.count < 1) {
            v4l2_error_ = "VIDIOC_REQBUFS failed";
            v4l2_active_.store(false, std::memory_order_relaxed);
            return;
        }
    }

    std::vector<MappedBuf> bufs(req.count);
    for (uint32_t i = 0; i < req.count; ++i) {
        struct v4l2_buffer buf{};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;
        if (xioctl(v4l2_fd_, VIDIOC_QUERYBUF, &buf) != 0) {
            v4l2_error_ = "VIDIOC_QUERYBUF failed";
            v4l2_active_.store(false, std::memory_order_relaxed);
            return;
        }
        void* ptr = mmap(nullptr, buf.length, PROT_READ | PROT_WRITE, MAP_SHARED, v4l2_fd_, buf.m.offset);
        if (ptr == MAP_FAILED) {
            v4l2_error_ = "V4L2 mmap failed";
            v4l2_active_.store(false, std::memory_order_relaxed);
            return;
        }
        bufs[i] = {ptr, buf.length};
        xioctl(v4l2_fd_, VIDIOC_QBUF, &buf);
    }

    enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(v4l2_fd_, VIDIOC_STREAMON, &type) != 0) {
        v4l2_error_ = "VIDIOC_STREAMON failed";
        v4l2_active_.store(false, std::memory_order_relaxed);
        return;
    }

    float raw_luma_ema = 0.0f;
    bool has_luma_ema = false;
    bool low_light_hyst_active = false;
    constexpr float kLowLightEnterThreshold = 96.0f;
    constexpr float kLowLightExitThreshold = 112.0f;

    // Continuously keep AWB/AE unlocked (auto-adaptation) & disable dynamic low-light FPS drop
    enable_v4l2_auto_controls(v4l2_fd_);

    while (!v4l2_stop_.load(std::memory_order_relaxed)) {
        struct pollfd pfd{};
        pfd.fd = v4l2_fd_;
        pfd.events = POLLIN;
        int pr = poll(&pfd, 1, 100);
        if (pr <= 0) continue;

        // Zero-queue drain: discard any stale queued V4L2 buffers and process ONLY the freshest frame
        struct v4l2_buffer latest_buf{};
        bool have_buf = false;
        while (true) {
            struct v4l2_buffer next_buf{};
            next_buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            next_buf.memory = V4L2_MEMORY_MMAP;
            if (xioctl(v4l2_fd_, VIDIOC_DQBUF, &next_buf) != 0) {
                if (errno == EAGAIN) break;
                have_buf = false;
                break;
            }
            if (have_buf) {
                xioctl(v4l2_fd_, VIDIOC_QBUF, &latest_buf);
            }
            latest_buf = next_buf;
            have_buf = true;
        }
        if (!have_buf) continue;

        const double capture_ms = now_monotonic_ms();
        const bool is_mjpeg = v4l2_is_mjpeg_.load(std::memory_order_relaxed);
        const uint64_t next_seq = frames_ingested_.fetch_add(1, std::memory_order_relaxed) + 1;

        // Direct zero-reencode MJPG passthrough: snapshot raw hardware MJPG bytes into single-slot buffer
        std::vector<uint8_t> raw_mjpg_copy;
        ImageRGB rgb;
        bool ok = false;
        if (latest_buf.index < bufs.size() && bufs[latest_buf.index].start && latest_buf.bytesused > 0) {
            const uint8_t* raw_ptr = static_cast<const uint8_t*>(bufs[latest_buf.index].start);
            if (!is_mjpeg) {
                const size_t expected = static_cast<size_t>(req_width_) * req_height_ * 2u;
                if (latest_buf.bytesused >= expected) {
                    rgb.width = req_width_;
                    rgb.height = req_height_;
                    yuyv_to_rgb24(raw_ptr, req_width_, req_height_, rgb.data);
                    ok = true;
                }
            } else {
                raw_mjpg_copy.assign(raw_ptr, raw_ptr + latest_buf.bytesused);
                // Publish raw hardware MJPG immediately if scene is not in low-light lift mode
                if (!low_light_boost_.load(std::memory_order_relaxed)) {
                    {
                        std::lock_guard<std::mutex> lk(raw_mjpg_mu_);
                        latest_raw_mjpg_ = raw_mjpg_copy;
                        latest_raw_mjpg_seq_ = next_seq;
                    }
                    preview_cv_.notify_all();
                }
                ok = decode_image_bytes(raw_mjpg_copy.data(), raw_mjpg_copy.size(), rgb);
            }
        }
        xioctl(v4l2_fd_, VIDIOC_QBUF, &latest_buf);
        if (!ok || rgb.empty()) continue;

        // Measure raw sensor luma BEFORE gamma/CLAHE lift
        const auto raw_lighting = evaluate_frame_lighting(rgb);
        raw_luma_ema = has_luma_ema
            ? (raw_luma_ema * 0.80f + raw_lighting.mean_luma * 0.20f)
            : raw_lighting.mean_luma;
        has_luma_ema = true;

        // Apply lightweight low-light gamma (1.35) + tile CLAHE lift with hysteresis (enter < 96, exit > 112)
        if (!low_light_hyst_active && raw_luma_ema < kLowLightEnterThreshold) {
            low_light_hyst_active = true;
        } else if (low_light_hyst_active && raw_luma_ema > kLowLightExitThreshold) {
            low_light_hyst_active = false;
        }
        const bool lifted = low_light_hyst_active
            ? apply_low_light_gamma_clahe_lift(rgb, raw_luma_ema, 1.35f, kLowLightExitThreshold + 1.0f)
            : false;
        low_light_boost_.store(lifted, std::memory_order_relaxed);
        if (is_mjpeg && lifted) {
            // Clear raw passthrough when low-light lift rewrote pixels so preview renders lifted frame
            std::lock_guard<std::mutex> lk(raw_mjpg_mu_);
            latest_raw_mjpg_seq_ = 0;
        }

        const auto final_lighting = lifted ? evaluate_frame_lighting(rgb) : raw_lighting;
        mean_luma_.store(final_lighting.mean_luma, std::memory_order_relaxed);

        // Measure actual rolling FPS from monotonic timestamps
        recent_ts_ms_.push_back(capture_ms);
        while (recent_ts_ms_.size() > 32) recent_ts_ms_.pop_front();
        float cur_fps = static_cast<float>(req_fps_);
        if (recent_ts_ms_.size() >= 6) {
            double span_sec = (recent_ts_ms_.back() - recent_ts_ms_.front()) / 1000.0;
            if (span_sec > 0.05) {
                cur_fps = static_cast<float>((recent_ts_ms_.size() - 1) / span_sec);
            }
        }
        actual_fps_.store(cur_fps, std::memory_order_relaxed);

        // Continuous AWB/AE auto-adaptation is active: track bg RGB cleanly without freezing/false drift flags
        auto drift = drift_detector_.update_from_rgb(rgb, false);
        wb_drift_.store(false, std::memory_order_relaxed);
        ae_drift_.store(false, std::memory_order_relaxed);

        uint32_t shm_flags = kShmFlagV4L2Active;

        // Publish uncompressed RGB24 frame into POSIX SHM for any external local process
        shm_writer_.publish_rgb24(
            rgb.data.data(),
            static_cast<uint32_t>(rgb.width),
            static_cast<uint32_t>(rgb.height),
            capture_ms,
            cur_fps,
            shm_flags,
            is_mjpeg ? 2u : 1u,
            drift.bg_mean_rgb[0],
            drift.bg_mean_rgb[1],
            drift.bg_mean_rgb[2]
        );

        auto pkt = std::make_shared<FramePacket>();
        pkt->seq = next_seq;
        v4l2_frames_.fetch_add(1, std::memory_order_relaxed);
        pkt->stamp = now_epoch_sec();
        pkt->capture_ts_ms = capture_ms;
        pkt->actual_fps = cur_fps;
        pkt->source = "v4l2_native";
        pkt->video_aspect = static_cast<float>(rgb.width) / std::max(1, rgb.height);
        pkt->color_fidelity = ColorFidelity::RawV4L2;
        pkt->is_compressed_jpeg = false;
        pkt->awb_locked = false;
        pkt->ae_locked = false;
        pkt->gain_locked = false;
        pkt->wb_drift = false;
        pkt->ae_drift = false;
        pkt->bg_mean_rgb = drift.bg_mean_rgb;
        if (cur_fps > 1.0f && cur_fps < 25.0f) pkt->quality_flags.push_back("low_fps_nyquist");
        pkt->lighting = final_lighting;
        pkt->rgb = std::move(rgb);

        {
            std::lock_guard<std::mutex> lk(ring_mu_);
            latest_v4l2_pkt_ = pkt;
            ring_[pkt->seq % kRingSize] = pkt;
        }
        preview_cv_.notify_all();
    }

    xioctl(v4l2_fd_, VIDIOC_STREAMOFF, &type);
    for (auto& b : bufs) {
        if (b.start && b.length > 0) munmap(b.start, b.length);
    }
    v4l2_active_.store(false, std::memory_order_relaxed);
    preview_cv_.notify_all();
}

std::shared_ptr<const FramePacket> CameraNode::ingest_frame(const Json& ws_msg, const std::string& client_id) {
    auto pkt = std::make_shared<FramePacket>();
    pkt->seq = frames_ingested_.fetch_add(1, std::memory_order_relaxed) + 1;
    pkt->stamp = now_epoch_sec();
    const double local_mono_ms = now_monotonic_ms();
    pkt->capture_ts_ms = ws_msg.get_double("captureTsMs", local_mono_ms);
    if (pkt->capture_ts_ms <= 0.0) pkt->capture_ts_ms = local_mono_ms;
    pkt->client_id = client_id;
    pkt->source = ws_msg.get_string("source", "browser_webrtc");
    pkt->video_aspect = static_cast<float>(ws_msg.get_double("videoAspect", 16.0 / 9.0));
    pkt->z_depth_gain = static_cast<float>(ws_msg.get_double("zDepthGain", 1.0));
    pkt->yaw_hint = static_cast<float>(ws_msg.get_double("yawHint", 0.0));
    pkt->pitch_hint = static_cast<float>(ws_msg.get_double("pitchHint", 0.0));
    pkt->roll_hint = static_cast<float>(ws_msg.get_double("rollHint", 0.0));
    pkt->actual_fps = static_cast<float>(ws_msg.get_double("actualFps", actual_fps_.load(std::memory_order_relaxed)));
    pkt->request_depth = ws_msg.get_bool("requestDepth", false);
    pkt->request_pose_90 = ws_msg.get_bool("requestPose90", false);
    pkt->request_mesh = ws_msg.get_bool("requestMesh", false);
    pkt->request_binary_mesh = ws_msg.get_bool("requestBinaryMesh", false);

    // Optional full ARKit blendshapes for true C++ PSPI & AU computation
    const auto& bs = ws_msg.at_or_null("blendshapes");
    if (bs.is_object()) {
        pkt->cheek_puff = static_cast<float>(bs.get_double("cheekPuff", 0.0));
        pkt->cheek_squint_l = static_cast<float>(bs.get_double("cheekSquintLeft", 0.0));
        pkt->cheek_squint_r = static_cast<float>(bs.get_double("cheekSquintRight", 0.0));
        pkt->mouth_pucker = static_cast<float>(bs.get_double("mouthPucker", 0.0));
        pkt->jaw_open = static_cast<float>(bs.get_double("jawOpen", 0.0));
        pkt->brow_down_l = static_cast<float>(bs.get_double("browDownLeft", 0.0));
        pkt->brow_down_r = static_cast<float>(bs.get_double("browDownRight", 0.0));
        pkt->brow_inner_up = static_cast<float>(bs.get_double("browInnerUp", 0.0));
        pkt->eye_squint_l = static_cast<float>(bs.get_double("eyeSquintLeft", 0.0));
        pkt->eye_squint_r = static_cast<float>(bs.get_double("eyeSquintRight", 0.0));
        pkt->eye_blink_l = static_cast<float>(bs.get_double("eyeBlinkLeft", 0.0));
        pkt->eye_blink_r = static_cast<float>(bs.get_double("eyeBlinkRight", 0.0));
        pkt->nose_sneer_l = static_cast<float>(bs.get_double("noseSneerLeft", 0.0));
        pkt->nose_sneer_r = static_cast<float>(bs.get_double("noseSneerRight", 0.0));
        pkt->mouth_upper_up_l = static_cast<float>(bs.get_double("mouthUpperUpLeft", 0.0));
        pkt->mouth_upper_up_r = static_cast<float>(bs.get_double("mouthUpperUpRight", 0.0));
        pkt->mouth_smile_l = static_cast<float>(bs.get_double("mouthSmileLeft", 0.0));
        pkt->mouth_smile_r = static_cast<float>(bs.get_double("mouthSmileRight", 0.0));
        pkt->mouth_press_l = static_cast<float>(bs.get_double("mouthPressLeft", 0.0));
        pkt->mouth_press_r = static_cast<float>(bs.get_double("mouthPressRight", 0.0));
        pkt->has_full_blendshapes =
            bs.contains("browDownLeft") || bs.contains("eyeBlinkLeft") || bs.contains("noseSneerLeft");
    }

    // Parse compact MediaPipe 468/478 landmarks
    const auto& lms = ws_msg.at_or_null("landmarks");
    if (lms.is_array() && lms.as_array().size() >= 468) {
        const auto& arr = lms.as_array();
        const int n = static_cast<int>(std::min<size_t>(478, arr.size()));
        pkt->landmark_count = n;
        pkt->landmarks_xyz.resize(static_cast<size_t>(n) * 3);
        for (int i = 0; i < n; ++i) {
            pkt->landmarks_xyz[i * 3 + 0] = static_cast<float>(arr[i].get_double("x", 0.5));
            pkt->landmarks_xyz[i * 3 + 1] = static_cast<float>(arr[i].get_double("y", 0.5));
            pkt->landmarks_xyz[i * 3 + 2] = static_cast<float>(arr[i].get_double("z", 0.0));
        }
    }

    // Parse optional uncompressed browser raw ROI RGB stats (used ONLY when V4L2 is not active!)
    const auto& raw_rois = ws_msg.at_or_null("rawRegionStats");
    if (raw_rois.is_array()) {
        for (const auto& item : raw_rois.as_array()) {
            if (!item.is_object()) continue;
            RawRegionRgbSample rs;
            rs.region_id = item.get_string("region", "");
            rs.r = static_cast<float>(item.get_double("r", 0.0));
            rs.g = static_cast<float>(item.get_double("g", 0.0));
            rs.b = static_cast<float>(item.get_double("b", 0.0));
            rs.specular_ratio = static_cast<float>(item.get_double("specularRatio", 0.0));
            rs.pixel_count = item.get_int("pixelCount", 0);
            if (!rs.region_id.empty() && rs.pixel_count > 0) {
                pkt->browser_raw_regions.push_back(std::move(rs));
            }
        }
    }

    // Determine color signal source & integrity (P0-2):
    //   Priority 1: Pair with C++ native V4L2 uncompressed RGB24 frame (unless source is phone JPEG!)
    const bool is_mobile_jpeg = (
        pkt->source == "mobile_jpeg" ||
        pkt->source == "phone_camera" ||
        pkt->source == "phone_jpeg" ||
        ws_msg.get_bool("isMobileJpeg", false) ||
        ws_msg.get_bool("isCompressedJpeg", false)
    );
    std::shared_ptr<const FramePacket> raw_v4l2 = latest_raw_v4l2_frame();
    const bool has_fresh_v4l2 =
        !is_mobile_jpeg && raw_v4l2 && !raw_v4l2->rgb.empty() &&
        (local_mono_ms - raw_v4l2->capture_ts_ms) < 350.0;

    if (has_fresh_v4l2) {
        pkt->rgb = raw_v4l2->rgb;
        pkt->capture_ts_ms = raw_v4l2->capture_ts_ms;
        pkt->actual_fps = raw_v4l2->actual_fps;
        pkt->color_fidelity = raw_v4l2->color_fidelity;
        pkt->is_compressed_jpeg = raw_v4l2->is_compressed_jpeg;
        pkt->awb_locked = raw_v4l2->awb_locked;
        pkt->ae_locked = raw_v4l2->ae_locked;
        pkt->gain_locked = raw_v4l2->gain_locked;
        pkt->wb_drift = raw_v4l2->wb_drift;
        pkt->ae_drift = raw_v4l2->ae_drift;
        pkt->bg_mean_rgb = raw_v4l2->bg_mean_rgb;
        pkt->lighting = raw_v4l2->lighting;
        pkt->quality_flags = raw_v4l2->quality_flags;
        pkt->source = "v4l2_native";
    } else {
        // Carry browser AWB/AE & drift metadata when browser camera is active
        const auto& cam_ctrl = ws_msg.at_or_null("cameraControl");
        if (cam_ctrl.is_object()) {
            pkt->awb_locked = cam_ctrl.get_bool("awbLocked", false);
            pkt->ae_locked = cam_ctrl.get_bool("aeLocked", false);
            pkt->gain_locked = cam_ctrl.get_bool("gainLocked", false);
            pkt->wb_drift = cam_ctrl.get_bool("wbDrift", false);
            pkt->ae_drift = cam_ctrl.get_bool("aeDrift", false);
            if (pkt->wb_drift) pkt->quality_flags.push_back("wb_drift");
            if (pkt->ae_drift) pkt->quality_flags.push_back("ae_drift");
        }

        const std::string& img_b64 = ws_msg.get_string("imageBase64", "");
        if (!img_b64.empty()) {
            if (decode_base64_image(img_b64, pkt->rgb)) {
                last_width_.store(pkt->rgb.width, std::memory_order_relaxed);
                last_height_.store(pkt->rgb.height, std::memory_order_relaxed);
                pkt->lighting = evaluate_frame_lighting(pkt->rgb);
            }
        }

        if (is_mobile_jpeg) {
            pkt->color_fidelity = ColorFidelity::CompressedJpeg;
            pkt->is_compressed_jpeg = true;
            pkt->quality_flags.push_back("low_color_fidelity");
        } else if (!pkt->browser_raw_regions.empty()) {
            pkt->color_fidelity = ColorFidelity::RawBrowserRoi;
            pkt->is_compressed_jpeg = false;
        } else if (!img_b64.empty()) {
            // Compressed base64 JPEG from legacy/unpaired client -> strictly flag low_color_fidelity!
            pkt->color_fidelity = ColorFidelity::CompressedJpeg;
            pkt->is_compressed_jpeg = true;
            pkt->quality_flags.push_back("low_color_fidelity");
        }
    }

    {
        std::lock_guard<std::mutex> lk(ring_mu_);
        ring_[pkt->seq % kRingSize] = pkt;
    }

    auto raw_msg = std::make_shared<TopicMessage>();
    raw_msg->topic = "/camera/image_raw";
    raw_msg->target_client_id = client_id;
    raw_msg->frame_packet = pkt;
    bus_.publish(raw_msg);

    auto info_msg = std::make_shared<TopicMessage>();
    info_msg->topic = "/camera/camera_info";
    info_msg->target_client_id = client_id;
    Json info = Json::object();
    info["source"] = pkt->source;
    info["width"] = pkt->rgb.empty() ? last_width_.load() : pkt->rgb.width;
    info["height"] = pkt->rgb.empty() ? last_height_.load() : pkt->rgb.height;
    info["videoAspect"] = pkt->video_aspect;
    info["actualFps"] = std::round(pkt->actual_fps * 10.0) / 10.0;
    info["captureTsMs"] = std::round(pkt->capture_ts_ms * 100.0) / 100.0;
    info["lightingOk"] = pkt->lighting.lighting_ok;
    info["meanLuma"] = std::round(pkt->lighting.mean_luma * 10.0) / 10.0;
    info["hasLandmarks"] = pkt->landmark_count >= 468;
    info["v4l2Active"] = v4l2_active_.load(std::memory_order_relaxed);
    info["pixelFormat"] = v4l2_pixel_format_;
    info["lowLightBoost"] = low_light_boost_.load(std::memory_order_relaxed);
    info["shmPath"] = shm_writer_.path();
    info["awbLocked"] = pkt->awb_locked;
    info["aeLocked"] = pkt->ae_locked;
    info["gainLocked"] = pkt->gain_locked;
    info["wbDrift"] = pkt->wb_drift;
    info["aeDrift"] = pkt->ae_drift;
    info["colorFidelity"] =
        pkt->color_fidelity == ColorFidelity::RawV4L2 ? "raw_v4l2" :
        pkt->color_fidelity == ColorFidelity::RawBrowserRoi ? "raw_browser_roi" :
        pkt->color_fidelity == ColorFidelity::CompressedJpeg ? "compressed_jpeg" : "unknown";
    info_msg->json_payload = std::move(info);
    bus_.publish(info_msg);

    return pkt;
}

std::shared_ptr<const FramePacket> CameraNode::latest_frame() const {
    std::lock_guard<std::mutex> lk(ring_mu_);
    uint64_t s = frames_ingested_.load(std::memory_order_relaxed);
    if (s == 0) return nullptr;
    return ring_[s % kRingSize];
}

std::shared_ptr<const FramePacket> CameraNode::latest_raw_v4l2_frame() const {
    std::lock_guard<std::mutex> lk(ring_mu_);
    return latest_v4l2_pkt_;
}

bool CameraNode::wait_for_new_v4l2_frame(uint64_t last_seq, int timeout_ms) const {
    std::unique_lock<std::mutex> lk(preview_cv_mu_);
    return preview_cv_.wait_for(lk, std::chrono::milliseconds(std::max(1, timeout_ms)), [&]() {
        if (v4l2_stop_.load(std::memory_order_relaxed)) return true;
        {
            std::lock_guard<std::mutex> mlk(raw_mjpg_mu_);
            if (latest_raw_mjpg_seq_ > 0 && latest_raw_mjpg_seq_ != last_seq) return true;
        }
        auto pkt = latest_raw_v4l2_frame();
        return pkt && pkt->seq != last_seq;
    });
}

bool CameraNode::encode_latest_preview_jpeg(
    std::vector<uint8_t>& out_jpeg,
    uint64_t* out_seq,
    int quality
) const {
    // Fast path: zero-reencode direct raw hardware V4L2 MJPG passthrough!
    {
        std::lock_guard<std::mutex> mlk(raw_mjpg_mu_);
        if (latest_raw_mjpg_seq_ > 0 && !latest_raw_mjpg_.empty()) {
            if (out_seq) *out_seq = latest_raw_mjpg_seq_;
            out_jpeg = latest_raw_mjpg_;
            return true;
        }
    }

    auto pkt = latest_raw_v4l2_frame();
    if (!pkt || pkt->rgb.empty()) return false;
    if (out_seq) *out_seq = pkt->seq;

    {
        std::lock_guard<std::mutex> lk(preview_jpg_mu_);
        if (cached_preview_seq_ == pkt->seq && !cached_preview_jpg_.empty()) {
            out_jpeg = cached_preview_jpg_;
            return true;
        }
    }

    std::vector<uint8_t> encoded;
    if (!encode_rgb_jpeg_bytes(pkt->rgb, quality, encoded)) return false;
    {
        std::lock_guard<std::mutex> lk(preview_jpg_mu_);
        cached_preview_seq_ = pkt->seq;
        cached_preview_jpg_ = encoded;
    }
    out_jpeg = std::move(encoded);
    return true;
}

Json CameraNode::status_json() const {
    Json s = Json::object();
    s["ok"] = true;
    s["v4l2Active"] = v4l2_active_.load(std::memory_order_relaxed);
    s["v4l2DevicePresent"] = v4l2_present_;
    s["device"] = v4l2_device_;
    s["pixelFormat"] = v4l2_pixel_format_;
    s["width"] = last_width_.load(std::memory_order_relaxed);
    s["height"] = last_height_.load(std::memory_order_relaxed);
    s["actualFps"] = std::round(actual_fps_.load(std::memory_order_relaxed) * 10.0) / 10.0;
    s["meanLuma"] = std::round(mean_luma_.load(std::memory_order_relaxed) * 10.0) / 10.0;
    s["lowLightBoost"] = low_light_boost_.load(std::memory_order_relaxed);
    s["v4l2Frames"] = static_cast<int64_t>(v4l2_frames_.load(std::memory_order_relaxed));
    s["shmOpen"] = shm_writer_.is_open();
    s["shmPath"] = shm_writer_.path();
    s["awbLocked"] = awb_locked_.load(std::memory_order_relaxed);
    s["aeLocked"] = ae_locked_.load(std::memory_order_relaxed);
    s["gainLocked"] = gain_locked_.load(std::memory_order_relaxed);
    s["wbDrift"] = wb_drift_.load(std::memory_order_relaxed);
    s["aeDrift"] = ae_drift_.load(std::memory_order_relaxed);
    s["colorFidelity"] =
        v4l2_active_.load(std::memory_order_relaxed)
            ? "raw_v4l2"
            : "browser_fallback";
    if (!v4l2_error_.empty()) s["v4l2Error"] = v4l2_error_;
    return s;
}

Json CameraNode::health() const {
    Json h = status_json();
    h["node"] = "camera_node";
    h["ready"] = true;
    h["framesIngested"] = static_cast<int64_t>(frames_ingested_.load());
    h["publishers"] = Json::array({"/camera/image_raw", "/camera/camera_info"});
    h["subscriptions"] = Json::array({});
    h["services"] = Json::array({});
    return h;
}

} // namespace neuropain
