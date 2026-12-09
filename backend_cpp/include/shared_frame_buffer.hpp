#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace neuropain {

inline constexpr const char* kDefaultShmFrameName = "/neuropain_cam_frame";
inline constexpr uint32_t kShmFrameMagic = 0x4E504642u; // "NPFB"
inline constexpr uint32_t kShmFrameVersion = 1u;
inline constexpr uint32_t kShmMaxWidth = 1280u;
inline constexpr uint32_t kShmMaxHeight = 720u;
inline constexpr uint32_t kShmMaxChannels = 3u;
inline constexpr size_t kShmMaxPayloadBytes =
    static_cast<size_t>(kShmMaxWidth) * kShmMaxHeight * kShmMaxChannels;

enum ShmControlFlags : uint32_t {
    kShmFlagAwbLocked   = 1u << 0,
    kShmFlagAeLocked    = 1u << 1,
    kShmFlagGainLocked  = 1u << 2,
    kShmFlagWbDrift     = 1u << 3,
    kShmFlagAeDrift     = 1u << 4,
    kShmFlagV4L2Active  = 1u << 5,
    kShmFlagLowColorFid = 1u << 6,
};

/**
 * Lock-free POSIX Shared Memory frame header (`/dev/shm/neuropain_cam_frame`).
 *
 * External C/C++/Python programs can open `/dev/shm/neuropain_cam_frame` read-only and read
 * uncompressed RGB24 frames using the standard seqlock pattern:
 *   1. Read `seq1 = seq.load(acquire)`. If `(seq1 & 1) != 0`, a write is in progress; retry.
 *   2. Copy header metadata and `width * height * 3` bytes starting at byte offset `sizeof(NeuropainShmFrameHeader)`.
 *   3. Read `seq2 = seq.load(acquire)`. If `seq1 == seq2 && seq1 != 0`, the frame is tear-free!
 */
struct alignas(64) NeuropainShmFrameHeader {
    uint32_t magic;
    uint32_t version;
    std::atomic<uint64_t> seq; // Even = consistent readable frame, Odd = writer updating
    double capture_ts_ms;      // Strictly monotonic steady_clock timestamp in ms
    uint32_t width;
    uint32_t height;
    uint32_t channels;         // 3 (RGB24)
    uint32_t stride;           // width * 3
    uint32_t pixel_format;     // 1 = RGB24_UNCOMPRESSED, 2 = RGB24_DECODED_JPEG
    float actual_fps;
    uint32_t control_flags;
    float bg_mean_r;
    float bg_mean_g;
    float bg_mean_b;
    uint32_t reserved[2];
};

static_assert(sizeof(NeuropainShmFrameHeader) % 64 == 0, "SHM header must stay 64-byte aligned");

inline constexpr size_t kShmTotalBytes = sizeof(NeuropainShmFrameHeader) + kShmMaxPayloadBytes;

/**
 * Writer half of the POSIX Shared Memory raw frame buffer (`/dev/shm/neuropain_cam_frame`).
 */
class SharedFrameBufferWriter {
public:
    SharedFrameBufferWriter() = default;
    ~SharedFrameBufferWriter() { close(); }

    SharedFrameBufferWriter(const SharedFrameBufferWriter&) = delete;
    SharedFrameBufferWriter& operator=(const SharedFrameBufferWriter&) = delete;

    bool open(const std::string& shm_name = kDefaultShmFrameName, bool unlink_on_close = false) {
        close();
        shm_name_ = shm_name.empty() ? std::string(kDefaultShmFrameName) : shm_name;
        if (shm_name_[0] != '/') shm_name_ = "/" + shm_name_;
        unlink_on_close_ = unlink_on_close;

        fd_ = shm_open(shm_name_.c_str(), O_CREAT | O_RDWR, 0644);
        if (fd_ < 0) return false;
        // Ensure world-readable permission even with strict umask so external local tools can attach
        fchmod(fd_, 0644);
        if (ftruncate(fd_, static_cast<off_t>(kShmTotalBytes)) != 0) {
            ::close(fd_);
            fd_ = -1;
            return false;
        }
        void* ptr = mmap(nullptr, kShmTotalBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (ptr == MAP_FAILED) {
            ::close(fd_);
            fd_ = -1;
            return false;
        }
        base_ = static_cast<uint8_t*>(ptr);
        hdr_ = reinterpret_cast<NeuropainShmFrameHeader*>(base_);
        hdr_->magic = kShmFrameMagic;
        hdr_->version = kShmFrameVersion;
        hdr_->seq.store(0, std::memory_order_release);
        hdr_->capture_ts_ms = 0.0;
        hdr_->width = 0;
        hdr_->height = 0;
        hdr_->channels = 3;
        hdr_->stride = 0;
        hdr_->pixel_format = 1;
        hdr_->actual_fps = 0.0f;
        hdr_->control_flags = 0;
        hdr_->bg_mean_r = 0.0f;
        hdr_->bg_mean_g = 0.0f;
        hdr_->bg_mean_b = 0.0f;
        return true;
    }

    bool publish_rgb24(
        const uint8_t* rgb_data,
        uint32_t width,
        uint32_t height,
        double capture_ts_ms,
        float actual_fps,
        uint32_t control_flags,
        uint32_t pixel_format,
        float bg_r,
        float bg_g,
        float bg_b
    ) {
        if (!hdr_ || !rgb_data || width == 0 || height == 0) return false;
        const size_t bytes = static_cast<size_t>(width) * height * 3u;
        if (bytes > kShmMaxPayloadBytes) return false;

        uint64_t cur = hdr_->seq.load(std::memory_order_relaxed);
        if ((cur & 1u) != 0u) ++cur;
        // Begin write (odd sequence)
        hdr_->seq.store(cur + 1u, std::memory_order_release);

        hdr_->capture_ts_ms = capture_ts_ms;
        hdr_->width = width;
        hdr_->height = height;
        hdr_->channels = 3u;
        hdr_->stride = width * 3u;
        hdr_->pixel_format = pixel_format;
        hdr_->actual_fps = actual_fps;
        hdr_->control_flags = control_flags;
        hdr_->bg_mean_r = bg_r;
        hdr_->bg_mean_g = bg_g;
        hdr_->bg_mean_b = bg_b;
        std::memcpy(base_ + sizeof(NeuropainShmFrameHeader), rgb_data, bytes);

        // Commit write (even sequence)
        hdr_->seq.store(cur + 2u, std::memory_order_release);
        return true;
    }

    void close() {
        if (base_) {
            munmap(base_, kShmTotalBytes);
            base_ = nullptr;
            hdr_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        if (unlink_on_close_ && !shm_name_.empty()) {
            shm_unlink(shm_name_.c_str());
        }
    }

    bool is_open() const { return hdr_ != nullptr; }
    std::string path() const { return "/dev/shm" + shm_name_; }
    std::string shm_name() const { return shm_name_; }

private:
    std::string shm_name_ = kDefaultShmFrameName;
    bool unlink_on_close_ = false;
    int fd_ = -1;
    uint8_t* base_ = nullptr;
    NeuropainShmFrameHeader* hdr_ = nullptr;
};

/**
 * Tear-free reader half for external consumers and unit tests.
 */
class SharedFrameBufferReader {
public:
    struct FrameSnapshot {
        uint64_t seq = 0;
        double capture_ts_ms = 0.0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t pixel_format = 0;
        float actual_fps = 0.0f;
        uint32_t control_flags = 0;
        float bg_mean_r = 0.0f;
        float bg_mean_g = 0.0f;
        float bg_mean_b = 0.0f;
        std::vector<uint8_t> rgb;
    };

    ~SharedFrameBufferReader() { close(); }

    bool open(const std::string& shm_name = kDefaultShmFrameName) {
        close();
        std::string name = shm_name.empty() ? std::string(kDefaultShmFrameName) : shm_name;
        if (name[0] != '/') name = "/" + name;
        fd_ = shm_open(name.c_str(), O_RDONLY, 0);
        if (fd_ < 0) return false;
        void* ptr = mmap(nullptr, kShmTotalBytes, PROT_READ, MAP_SHARED, fd_, 0);
        if (ptr == MAP_FAILED) {
            ::close(fd_);
            fd_ = -1;
            return false;
        }
        base_ = static_cast<const uint8_t*>(ptr);
        hdr_ = reinterpret_cast<const NeuropainShmFrameHeader*>(base_);
        return hdr_->magic == kShmFrameMagic && hdr_->version == kShmFrameVersion;
    }

    bool read_latest(FrameSnapshot& out, int max_retries = 8) const {
        if (!hdr_) return false;
        for (int attempt = 0; attempt < max_retries; ++attempt) {
            uint64_t s1 = hdr_->seq.load(std::memory_order_acquire);
            if (s1 == 0 || (s1 & 1u) != 0u) continue;

            uint32_t w = hdr_->width;
            uint32_t h = hdr_->height;
            size_t bytes = static_cast<size_t>(w) * h * 3u;
            if (w == 0 || h == 0 || bytes > kShmMaxPayloadBytes) return false;

            out.seq = s1 / 2u;
            out.capture_ts_ms = hdr_->capture_ts_ms;
            out.width = w;
            out.height = h;
            out.pixel_format = hdr_->pixel_format;
            out.actual_fps = hdr_->actual_fps;
            out.control_flags = hdr_->control_flags;
            out.bg_mean_r = hdr_->bg_mean_r;
            out.bg_mean_g = hdr_->bg_mean_g;
            out.bg_mean_b = hdr_->bg_mean_b;
            out.rgb.resize(bytes);
            std::memcpy(out.rgb.data(), base_ + sizeof(NeuropainShmFrameHeader), bytes);

            uint64_t s2 = hdr_->seq.load(std::memory_order_acquire);
            if (s1 == s2) return true;
        }
        return false;
    }

    void close() {
        if (base_) {
            munmap(const_cast<uint8_t*>(base_), kShmTotalBytes);
            base_ = nullptr;
            hdr_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

private:
    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    const NeuropainShmFrameHeader* hdr_ = nullptr;
};

} // namespace neuropain
