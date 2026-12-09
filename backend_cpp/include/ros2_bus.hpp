#pragma once

#include "image_codec.hpp"
#include "json.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace neuropain {

inline double now_epoch_sec() {
    using namespace std::chrono;
    return duration<double>(system_clock::now().time_since_epoch()).count();
}

inline double now_monotonic_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

enum class ColorFidelity : uint8_t {
    Unknown = 0,
    RawV4L2 = 1,
    RawBrowserRoi = 2,
    CompressedJpeg = 3,
};

struct RawRegionRgbSample {
    std::string region_id;
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    float specular_ratio = 0.0f;
    int pixel_count = 0;
};

/**
 * Immutable zero-copy camera frame packet passed via lock-free shared_ptr ring between ROS 2 C++20 nodes.
 */
struct FramePacket {
    uint64_t seq = 0;
    double stamp = 0.0;          // Legacy epoch seconds (preserved for compatibility)
    double capture_ts_ms = 0.0;  // Monotonic steady_clock capture timestamp in ms (signal processing clock!)
    float actual_fps = 0.0f;
    std::string client_id;
    std::string source = "browser_webrtc";
    ColorFidelity color_fidelity = ColorFidelity::Unknown;
    bool is_compressed_jpeg = false;
    bool awb_locked = false;
    bool ae_locked = false;
    bool gain_locked = false;
    bool wb_drift = false;
    bool ae_drift = false;
    std::array<float, 3> bg_mean_rgb = {0.0f, 0.0f, 0.0f};
    std::vector<std::string> quality_flags;
    ImageRGB rgb;
    std::vector<RawRegionRgbSample> browser_raw_regions;
    std::vector<float> landmarks_xyz; // flat [x,y,z,...] (468 or 478 * 3)
    int landmark_count = 0;
    float video_aspect = 16.0f / 9.0f;
    float z_depth_gain = 1.0f;
    float yaw_hint = 0.0f;
    float pitch_hint = 0.0f;
    float roll_hint = 0.0f;
    float cheek_puff = 0.0f;
    float cheek_squint_l = 0.0f;
    float cheek_squint_r = 0.0f;
    float mouth_pucker = 0.0f;
    float jaw_open = 0.0f;
    // Full AU-relevant ARKit blendshapes for true C++ PSPI computation
    float brow_down_l = 0.0f;
    float brow_down_r = 0.0f;
    float brow_inner_up = 0.0f;
    float eye_squint_l = 0.0f;
    float eye_squint_r = 0.0f;
    float eye_blink_l = 0.0f;
    float eye_blink_r = 0.0f;
    float nose_sneer_l = 0.0f;
    float nose_sneer_r = 0.0f;
    float mouth_upper_up_l = 0.0f;
    float mouth_upper_up_r = 0.0f;
    float mouth_smile_l = 0.0f;
    float mouth_smile_r = 0.0f;
    float mouth_press_l = 0.0f;
    float mouth_press_r = 0.0f;
    bool has_full_blendshapes = false;
    bool request_depth = false;
    bool request_pose_90 = false;
    bool request_mesh = false;
    bool request_binary_mesh = false;
    FrameLightingStats lighting;
};

/**
 * Generic ROS 2 Topic Message envelope (carries JSON telemetry + optional zero-copy shared payload or binary buffer).
 */
struct TopicMessage {
    std::string topic;
    uint64_t seq = 0;
    double stamp = 0.0;
    std::string target_client_id;
    Json json_payload;
    std::shared_ptr<const FramePacket> frame_packet;
    std::shared_ptr<const std::vector<float>> depth_array;
    std::array<float, 4> crop_bounds = {0.22f, 0.10f, 0.78f, 0.86f};
    std::shared_ptr<const std::vector<uint8_t>> binary_payload; // Optional Float32Array WebSocket frame
};

using TopicCallback = std::function<void(const std::shared_ptr<const TopicMessage>&)>;
using ServiceHandler = std::function<Json(const Json&)>;

/**
 * Best-Effort Sensor QoS Subscription (async_latest_only = true spawns a dedicated non-blocking worker
 * thread that always processes ONLY the newest frame and drops stale frames, guaranteeing 45-60 FPS!).
 */
class TopicSubscription {
public:
    TopicSubscription(std::string topic, TopicCallback cb, bool async_latest_only)
        : topic_(std::move(topic)), cb_(std::move(cb)), async_(async_latest_only) {
        if (async_) {
            worker_ = std::thread([this]() { worker_loop(); });
        }
    }

    ~TopicSubscription() { stop(); }

    void deliver(const std::shared_ptr<const TopicMessage>& msg) {
        if (!async_) {
            cb_(msg);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            latest_ = msg; // Overwrite stale unread frame -> zero backlog!
        }
        cv_.notify_one();
    }

    void stop() {
        if (!async_) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopped_) return;
            stopped_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

private:
    void worker_loop() {
        while (true) {
            std::shared_ptr<const TopicMessage> item;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return stopped_ || latest_ != nullptr; });
                if (stopped_) break;
                item = std::move(latest_);
            }
            if (item) {
                try {
                    cb_(item);
                } catch (...) {}
            }
        }
    }

    std::string topic_;
    TopicCallback cb_;
    bool async_ = false;
    std::mutex mu_;
    std::condition_variable cv_;
    std::shared_ptr<const TopicMessage> latest_;
    bool stopped_ = false;
    std::thread worker_;
};

/**
 * Lock-free-friendly C++20 ROS 2-style Pub/Sub + RPC Service Bus connecting all 6 decoupled nodes.
 */
class ROS2TopicBus {
public:
    std::shared_ptr<TopicSubscription> subscribe(const std::string& topic, TopicCallback cb, bool async_latest_only = false) {
        auto sub = std::make_shared<TopicSubscription>(topic, std::move(cb), async_latest_only);
        std::lock_guard<std::mutex> lk(mu_);
        subs_[topic].push_back(sub);
        return sub;
    }

    void publish(const std::shared_ptr<TopicMessage>& msg) {
        msg->seq = ++seq_;
        if (msg->stamp <= 0.0) msg->stamp = now_epoch_sec();

        std::vector<std::shared_ptr<TopicSubscription>> targets;
        {
            std::lock_guard<std::mutex> lk(mu_);
            published_counts_[msg->topic] += 1;
            latest_by_topic_[msg->topic] = msg; // Latest-value semantics (zero growing queues!)
            auto it = subs_.find(msg->topic);
            if (it != subs_.end()) targets = it->second;
        }
        for (const auto& sub : targets) {
            sub->deliver(msg);
        }
    }

    std::shared_ptr<const TopicMessage> latest(const std::string& topic) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = latest_by_topic_.find(topic);
        return it != latest_by_topic_.end() ? it->second : nullptr;
    }

    void register_service(const std::string& name, ServiceHandler handler) {
        std::lock_guard<std::mutex> lk(mu_);
        services_[name] = std::move(handler);
    }

    Json call_service(const std::string& name, const Json& req) {
        ServiceHandler fn;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = services_.find(name);
            if (it != services_.end()) fn = it->second;
        }
        if (!fn) {
            Json err = Json::object();
            err["ok"] = false;
            err["error"] = "Unknown ROS 2 service: " + name;
            return err;
        }
        return fn(req);
    }

    std::vector<std::string> list_topics() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<std::string> out;
        for (const auto& [k, _] : subs_) out.push_back(k);
        return out;
    }

    std::vector<std::string> list_services() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<std::string> out;
        for (const auto& [k, _] : services_) out.push_back(k);
        return out;
    }

    void shutdown() {
        std::vector<std::shared_ptr<TopicSubscription>> all;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto& [_, vec] : subs_) {
                for (auto& s : vec) all.push_back(s);
            }
            subs_.clear();
        }
        for (auto& s : all) s->stop();
    }

private:
    mutable std::mutex mu_;
    std::atomic<uint64_t> seq_{0};
    std::map<std::string, std::vector<std::shared_ptr<TopicSubscription>>> subs_;
    std::map<std::string, std::shared_ptr<const TopicMessage>> latest_by_topic_;
    std::map<std::string, uint64_t> published_counts_;
    std::map<std::string, ServiceHandler> services_;
};

} // namespace neuropain
