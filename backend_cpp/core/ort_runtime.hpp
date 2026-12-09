#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace neuropain {

struct OrtTensorOutput {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

/**
 * Zero-dependency Native C++20 ONNX Runtime C API Loader (v17+ ABI-compatible).
 * Dynamically opens system `libonnxruntime.so` or local `backend/venv/.../libonnxruntime.so.*`.
 * Automatically attempts `CUDAExecutionProvider` (with 1 GB VRAM cap for NVIDIA MX130 2 GB VRAM)
 * and falls back cleanly to multi-threaded `CPUExecutionProvider`.
 */
class OrtRuntime {
public:
    static OrtRuntime& instance();

    bool init(const std::string& explicit_lib_path = "");
    bool ready() const { return ready_; }
    bool cuda_provider_enabled() const { return cuda_enabled_; }
    std::string version() const { return version_; }
    std::string active_provider() const { return cuda_enabled_ ? "CUDAExecutionProvider" : "CPUExecutionProvider"; }
    std::string library_path() const { return lib_path_; }

    // Opaque raw pointers for OrtSession wrapper
    void* raw_api() const { return api_; }
    void* raw_env() const { return env_; }
    void* raw_mem_info() const { return mem_info_; }
    void* raw_dl_handle() const { return dl_handle_; }

    ~OrtRuntime();

private:
    OrtRuntime() = default;
    OrtRuntime(const OrtRuntime&) = delete;
    OrtRuntime& operator=(const OrtRuntime&) = delete;

    std::mutex init_mu_;
    bool initialized_ = false;
    bool ready_ = false;
    bool cuda_enabled_ = false;
    std::string version_ = "unavailable";
    std::string lib_path_;
    void* dl_handle_ = nullptr;
    void* api_ = nullptr;
    void* env_ = nullptr;
    void* mem_info_ = nullptr;
};

/**
 * Thread-safe ONNX Runtime C++ Session wrapping a single `.onnx` model.
 * Supports multi-input/multi-output float32 tensors with zero Python/GIL overhead.
 */
class OrtSessionWrapper {
public:
    OrtSessionWrapper() = default;
    ~OrtSessionWrapper();

    OrtSessionWrapper(const OrtSessionWrapper&) = delete;
    OrtSessionWrapper& operator=(const OrtSessionWrapper&) = delete;

    bool load(const std::string& model_path, int intra_threads = 4, bool try_cuda = true, size_t cuda_mem_limit_bytes = 1024ULL * 1024ULL * 1024ULL);
    bool loaded() const { return session_ != nullptr; }
    bool uses_cuda() const { return uses_cuda_; }
    const std::string& last_error() const { return last_error_; }

    bool run(
        const std::vector<std::string>& input_names,
        const std::vector<const float*>& input_ptrs,
        const std::vector<std::vector<int64_t>>& input_shapes,
        const std::vector<std::string>& output_names,
        std::vector<OrtTensorOutput>& outputs
    );

private:
    void release();
    mutable std::mutex run_mu_;
    void* session_ = nullptr;
    bool uses_cuda_ = false;
    std::string last_error_;
};

} // namespace neuropain
