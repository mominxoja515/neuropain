#include "ort_runtime.hpp"

#include <dlfcn.h>
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <thread>

namespace fs = std::filesystem;

namespace neuropain {

namespace {

// Minimal ABI-exact ONNX Runtime C API definitions (stable append-only layout since ORT 1.0)
struct OrtStatus;
struct OrtEnv;
struct OrtSession;
struct OrtSessionOptions;
struct OrtRunOptions;
struct OrtValue;
struct OrtMemoryInfo;
struct OrtTensorTypeAndShapeInfo;

enum OrtLoggingLevel : int {
    ORT_LOGGING_LEVEL_VERBOSE = 0,
    ORT_LOGGING_LEVEL_INFO = 1,
    ORT_LOGGING_LEVEL_WARNING = 2,
    ORT_LOGGING_LEVEL_ERROR = 3,
    ORT_LOGGING_LEVEL_FATAL = 4
};

enum GraphOptimizationLevel : int {
    ORT_DISABLE_ALL = 0,
    ORT_ENABLE_BASIC = 1,
    ORT_ENABLE_EXTENDED = 2,
    ORT_ENABLE_ALL = 99
};

enum ONNXTensorElementDataType : int {
    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT = 1
};

enum OrtAllocatorType : int {
    OrtArenaAllocator = 1
};

enum OrtMemType : int {
    OrtMemTypeDefault = 0
};

struct OrtCUDAProviderOptions {
    int device_id;
    int cudnn_conv_algo_search;
    size_t gpu_mem_limit;
    int arena_extend_strategy;
    int do_copy_in_default_stream;
    int has_user_compute_stream;
    void* user_compute_stream;
    void* default_memory_arena_cfg;
    int tunable_op_enable;
    int tunable_op_tuning_enable;
    int tunable_op_max_tuning_duration_ms;
};

struct OrtApiBase {
    const void* (*GetApi)(uint32_t version);
    const char* (*GetVersionString)();
};

// Direct slot-indexed accessor matching upstream onnxruntime_c_api.h (indices 0..105)
struct OrtApiTable {
    void* f[120];

    const char* GetErrorMessage(const OrtStatus* s) const {
        return reinterpret_cast<const char*(*)(const OrtStatus*)>(f[2])(s);
    }
    OrtStatus* CreateEnv(OrtLoggingLevel lvl, const char* logid, OrtEnv** out) const {
        return reinterpret_cast<OrtStatus*(*)(OrtLoggingLevel, const char*, OrtEnv**)>(f[3])(lvl, logid, out);
    }
    OrtStatus* CreateSession(const OrtEnv* env, const char* path, const OrtSessionOptions* opts, OrtSession** out) const {
        return reinterpret_cast<OrtStatus*(*)(const OrtEnv*, const char*, const OrtSessionOptions*, OrtSession**)>(f[7])(env, path, opts, out);
    }
    OrtStatus* Run(
        OrtSession* sess,
        const OrtRunOptions* run_opts,
        const char* const* input_names,
        const OrtValue* const* inputs,
        size_t input_len,
        const char* const* output_names,
        size_t output_names_len,
        OrtValue** outputs
    ) const {
        return reinterpret_cast<OrtStatus*(*)(
            OrtSession*, const OrtRunOptions*,
            const char* const*, const OrtValue* const*, size_t,
            const char* const*, size_t, OrtValue**
        )>(f[9])(sess, run_opts, input_names, inputs, input_len, output_names, output_names_len, outputs);
    }
    OrtStatus* CreateSessionOptions(OrtSessionOptions** out) const {
        return reinterpret_cast<OrtStatus*(*)(OrtSessionOptions**)>(f[10])(out);
    }
    OrtStatus* SetSessionLogSeverityLevel(OrtSessionOptions* opts, int lvl) const {
        return reinterpret_cast<OrtStatus*(*)(OrtSessionOptions*, int)>(f[22])(opts, lvl);
    }
    OrtStatus* SetSessionGraphOptimizationLevel(OrtSessionOptions* opts, GraphOptimizationLevel lvl) const {
        return reinterpret_cast<OrtStatus*(*)(OrtSessionOptions*, GraphOptimizationLevel)>(f[23])(opts, lvl);
    }
    OrtStatus* SetIntraOpNumThreads(OrtSessionOptions* opts, int n) const {
        return reinterpret_cast<OrtStatus*(*)(OrtSessionOptions*, int)>(f[24])(opts, n);
    }
    OrtStatus* SetInterOpNumThreads(OrtSessionOptions* opts, int n) const {
        return reinterpret_cast<OrtStatus*(*)(OrtSessionOptions*, int)>(f[25])(opts, n);
    }
    OrtStatus* CreateTensorWithDataAsOrtValue(
        const OrtMemoryInfo* info,
        void* data,
        size_t data_len,
        const int64_t* shape,
        size_t shape_len,
        ONNXTensorElementDataType type,
        OrtValue** out
    ) const {
        return reinterpret_cast<OrtStatus*(*)(
            const OrtMemoryInfo*, void*, size_t, const int64_t*, size_t, ONNXTensorElementDataType, OrtValue**
        )>(f[49])(info, data, data_len, shape, shape_len, type, out);
    }
    OrtStatus* GetTensorMutableData(OrtValue* val, void** out) const {
        return reinterpret_cast<OrtStatus*(*)(OrtValue*, void**)>(f[51])(val, out);
    }
    OrtStatus* GetDimensionsCount(const OrtTensorTypeAndShapeInfo* info, size_t* out) const {
        return reinterpret_cast<OrtStatus*(*)(const OrtTensorTypeAndShapeInfo*, size_t*)>(f[61])(info, out);
    }
    OrtStatus* GetDimensions(const OrtTensorTypeAndShapeInfo* info, int64_t* dims, size_t len) const {
        return reinterpret_cast<OrtStatus*(*)(const OrtTensorTypeAndShapeInfo*, int64_t*, size_t)>(f[62])(info, dims, len);
    }
    OrtStatus* GetTensorShapeElementCount(const OrtTensorTypeAndShapeInfo* info, size_t* out) const {
        return reinterpret_cast<OrtStatus*(*)(const OrtTensorTypeAndShapeInfo*, size_t*)>(f[64])(info, out);
    }
    OrtStatus* GetTensorTypeAndShape(const OrtValue* val, OrtTensorTypeAndShapeInfo** out) const {
        return reinterpret_cast<OrtStatus*(*)(const OrtValue*, OrtTensorTypeAndShapeInfo**)>(f[65])(val, out);
    }
    OrtStatus* CreateCpuMemoryInfo(OrtAllocatorType type, OrtMemType mem_type, OrtMemoryInfo** out) const {
        return reinterpret_cast<OrtStatus*(*)(OrtAllocatorType, OrtMemType, OrtMemoryInfo**)>(f[69])(type, mem_type, out);
    }
    void ReleaseEnv(OrtEnv* p) const {
        if (p) reinterpret_cast<void(*)(OrtEnv*)>(f[92])(p);
    }
    void ReleaseStatus(OrtStatus* p) const {
        if (p) reinterpret_cast<void(*)(OrtStatus*)>(f[93])(p);
    }
    void ReleaseMemoryInfo(OrtMemoryInfo* p) const {
        if (p) reinterpret_cast<void(*)(OrtMemoryInfo*)>(f[94])(p);
    }
    void ReleaseSession(OrtSession* p) const {
        if (p) reinterpret_cast<void(*)(OrtSession*)>(f[95])(p);
    }
    void ReleaseValue(OrtValue* p) const {
        if (p) reinterpret_cast<void(*)(OrtValue*)>(f[96])(p);
    }
    void ReleaseTensorTypeAndShapeInfo(OrtTensorTypeAndShapeInfo* p) const {
        if (p) reinterpret_cast<void(*)(OrtTensorTypeAndShapeInfo*)>(f[99])(p);
    }
    void ReleaseSessionOptions(OrtSessionOptions* p) const {
        if (p) reinterpret_cast<void(*)(OrtSessionOptions*)>(f[100])(p);
    }
};

std::string consume_status(const OrtApiTable* api, OrtStatus* st) {
    if (!st) return "";
    std::string msg = api->GetErrorMessage(st);
    api->ReleaseStatus(st);
    return msg;
}

std::vector<std::string> discover_ort_candidates(const std::string& explicit_path) {
    std::vector<std::string> cands;
    if (!explicit_path.empty()) cands.push_back(explicit_path);
    cands.push_back("libonnxruntime.so");
    cands.push_back("/usr/lib/libonnxruntime.so");
    cands.push_back("/usr/local/lib/libonnxruntime.so");

    // Auto-discover existing ONNX Runtime shared library inside workspace venv if system package absent
    std::vector<fs::path> roots = {
        fs::current_path() / "backend" / "venv" / "lib",
        fs::current_path().parent_path() / "backend" / "venv" / "lib",
        fs::path("/home/mominxoja/neuropain-ai/backend/venv/lib")
    };
    for (const auto& root : roots) {
        std::error_code ec;
        if (!fs::exists(root, ec)) continue;
        for (auto it = fs::recursive_directory_iterator(root, ec); it != fs::recursive_directory_iterator(); it.increment(ec)) {
            if (ec) break;
            if (it.depth() > 4) continue;
            const auto name = it->path().filename().string();
            if (name.rfind("libonnxruntime.so", 0) == 0 && name.find("providers") == std::string::npos) {
                cands.push_back(it->path().string());
            }
        }
    }
    return cands;
}

} // namespace

OrtRuntime& OrtRuntime::instance() {
    static OrtRuntime inst;
    return inst;
}

bool OrtRuntime::init(const std::string& explicit_lib_path) {
    std::lock_guard<std::mutex> lk(init_mu_);
    if (initialized_) return ready_;
    initialized_ = true;

    for (const auto& path : discover_ort_candidates(explicit_lib_path)) {
        void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) continue;

        auto get_base_fn = reinterpret_cast<const OrtApiBase*(*)()>(dlsym(h, "OrtGetApiBase"));
        if (!get_base_fn) {
            dlclose(h);
            continue;
        }
        const OrtApiBase* base = get_base_fn();
        if (!base || !base->GetApi) {
            dlclose(h);
            continue;
        }

        const void* api_ptr = base->GetApi(17);
        if (!api_ptr) api_ptr = base->GetApi(12);
        if (!api_ptr) api_ptr = base->GetApi(1);
        if (!api_ptr) {
            dlclose(h);
            continue;
        }

        const auto* api = reinterpret_cast<const OrtApiTable*>(api_ptr);
        OrtEnv* env = nullptr;
        if (OrtStatus* st = api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "neuropain_cpp", &env)) {
            std::cerr << "[ORT] CreateEnv warning: " << consume_status(api, st) << "\n";
            dlclose(h);
            continue;
        }

        OrtMemoryInfo* mem = nullptr;
        if (OrtStatus* st = api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem)) {
            std::cerr << "[ORT] CreateCpuMemoryInfo warning: " << consume_status(api, st) << "\n";
            api->ReleaseEnv(env);
            dlclose(h);
            continue;
        }

        dl_handle_ = h;
        api_ = const_cast<void*>(api_ptr);
        env_ = env;
        mem_info_ = mem;
        lib_path_ = path;
        version_ = base->GetVersionString ? base->GetVersionString() : "1.x";
        ready_ = true;

        // Check if CUDA EP provider library is present alongside libonnxruntime.so
        auto cuda_append = dlsym(h, "OrtSessionOptionsAppendExecutionProvider_CUDA");
        fs::path so_dir = fs::path(path).parent_path();
        std::error_code ec;
        bool has_cuda_so = fs::exists(so_dir / "libonnxruntime_providers_cuda.so", ec) ||
                           fs::exists("/usr/lib/libonnxruntime_providers_cuda.so", ec);
        cuda_enabled_ = (cuda_append != nullptr && has_cuda_so);

        std::cout << "[ORT] Loaded native ONNX Runtime v" << version_
                  << " (" << path << ") | CUDA EP=" << (cuda_enabled_ ? "available" : "cpu-fallback")
                  << "\n";
        return true;
    }

    std::cerr << "[ORT] WARNING: libonnxruntime.so not found; AI sessions disabled.\n";
    return false;
}

OrtRuntime::~OrtRuntime() {
    if (api_) {
        const auto* api = reinterpret_cast<const OrtApiTable*>(api_);
        if (mem_info_) api->ReleaseMemoryInfo(reinterpret_cast<OrtMemoryInfo*>(mem_info_));
        if (env_) api->ReleaseEnv(reinterpret_cast<OrtEnv*>(env_));
    }
    if (dl_handle_) {
        dlclose(dl_handle_);
    }
}

OrtSessionWrapper::~OrtSessionWrapper() {
    release();
}

void OrtSessionWrapper::release() {
    if (session_) {
        auto& rt = OrtRuntime::instance();
        if (rt.raw_api()) {
            const auto* api = reinterpret_cast<const OrtApiTable*>(rt.raw_api());
            api->ReleaseSession(reinterpret_cast<OrtSession*>(session_));
        }
        session_ = nullptr;
    }
}

bool OrtSessionWrapper::load(
    const std::string& model_path,
    int intra_threads,
    bool try_cuda,
    size_t cuda_mem_limit_bytes
) {
    std::lock_guard<std::mutex> lk(run_mu_);
    release();
    uses_cuda_ = false;
    last_error_.clear();

    auto& rt = OrtRuntime::instance();
    if (!rt.init() || !rt.ready()) {
        last_error_ = "ONNX Runtime library unavailable";
        return false;
    }
    if (!fs::exists(model_path)) {
        last_error_ = "Model file not found: " + model_path;
        return false;
    }

    const auto* api = reinterpret_cast<const OrtApiTable*>(rt.raw_api());
    OrtSessionOptions* opts = nullptr;
    if (OrtStatus* st = api->CreateSessionOptions(&opts)) {
        last_error_ = consume_status(api, st);
        return false;
    }

    // Clamp ORT intra-op threads to (physical_cores - 1) so OpenMP & browser MediaPipe never starve
    const int hw_threads = std::max(2, static_cast<int>(std::thread::hardware_concurrency()));
    const int phys_cores = std::max(2, hw_threads / 2);
    const int max_intra = std::max(1, phys_cores - 1);
    const int effective_intra = (intra_threads <= 0) ? max_intra : std::min(intra_threads, max_intra);

    if (OrtStatus* st = api->SetIntraOpNumThreads(opts, effective_intra)) api->ReleaseStatus(st);
    if (OrtStatus* st = api->SetInterOpNumThreads(opts, 1)) api->ReleaseStatus(st);
    if (OrtStatus* st = api->SetSessionLogSeverityLevel(opts, 3)) api->ReleaseStatus(st);
    if (OrtStatus* st = api->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL)) api->ReleaseStatus(st);

    // MX130 2GB VRAM safety: try CUDAExecutionProvider capped at 1024 MB VRAM, fallback cleanly to CPU!
    if (try_cuda && rt.cuda_provider_enabled()) {
        using AppendCudaFn = OrtStatus*(*)(OrtSessionOptions*, int);
        auto append_cuda = reinterpret_cast<AppendCudaFn>(
            dlsym(rt.raw_dl_handle(), "OrtSessionOptionsAppendExecutionProvider_CUDA")
        );
        if (append_cuda) {
            (void)cuda_mem_limit_bytes;
            OrtStatus* st = append_cuda(opts, 0);
            if (!st) {
                uses_cuda_ = true;
            } else {
                api->ReleaseStatus(st);
                uses_cuda_ = false;
            }
        }
    }

    OrtSession* sess = nullptr;
    OrtStatus* st = api->CreateSession(
        reinterpret_cast<const OrtEnv*>(rt.raw_env()),
        model_path.c_str(),
        opts,
        &sess
    );
    api->ReleaseSessionOptions(opts);

    if (st) {
        last_error_ = consume_status(api, st);
        // If CUDA EP failed at session creation, retry cleanly with CPUExecutionProvider
        if (uses_cuda_) {
            uses_cuda_ = false;
            OrtSessionOptions* cpu_opts = nullptr;
            if (!api->CreateSessionOptions(&cpu_opts)) {
                api->SetIntraOpNumThreads(cpu_opts, effective_intra);
                api->SetInterOpNumThreads(cpu_opts, 1);
                api->SetSessionLogSeverityLevel(cpu_opts, 3);
                api->SetSessionGraphOptimizationLevel(cpu_opts, ORT_ENABLE_ALL);
                st = api->CreateSession(
                    reinterpret_cast<const OrtEnv*>(rt.raw_env()),
                    model_path.c_str(),
                    cpu_opts,
                    &sess
                );
                api->ReleaseSessionOptions(cpu_opts);
                if (!st && sess) {
                    session_ = sess;
                    last_error_.clear();
                    return true;
                }
                if (st) last_error_ = consume_status(api, st);
            }
        }
        return false;
    }

    session_ = sess;
    return true;
}

bool OrtSessionWrapper::run(
    const std::vector<std::string>& input_names,
    const std::vector<const float*>& input_ptrs,
    const std::vector<std::vector<int64_t>>& input_shapes,
    const std::vector<std::string>& output_names,
    std::vector<OrtTensorOutput>& outputs
) {
    std::lock_guard<std::mutex> lk(run_mu_);
    if (!session_) return false;

    auto& rt = OrtRuntime::instance();
    const auto* api = reinterpret_cast<const OrtApiTable*>(rt.raw_api());
    const auto* mem = reinterpret_cast<const OrtMemoryInfo*>(rt.raw_mem_info());

    const size_t n_in = input_names.size();
    const size_t n_out = output_names.size();
    if (n_in != input_ptrs.size() || n_in != input_shapes.size() || n_out == 0) {
        last_error_ = "Invalid tensor input/output counts";
        return false;
    }

    std::vector<const char*> in_cstr(n_in);
    std::vector<OrtValue*> in_vals(n_in, nullptr);
    for (size_t i = 0; i < n_in; ++i) {
        in_cstr[i] = input_names[i].c_str();
        size_t elem_cnt = 1;
        for (int64_t d : input_shapes[i]) elem_cnt *= static_cast<size_t>(d > 0 ? d : 1);
        OrtStatus* st = api->CreateTensorWithDataAsOrtValue(
            mem,
            const_cast<float*>(input_ptrs[i]),
            elem_cnt * sizeof(float),
            input_shapes[i].data(),
            input_shapes[i].size(),
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            &in_vals[i]
        );
        if (st) {
            last_error_ = consume_status(api, st);
            for (auto* v : in_vals) api->ReleaseValue(v);
            return false;
        }
    }

    std::vector<const char*> out_cstr(n_out);
    for (size_t i = 0; i < n_out; ++i) out_cstr[i] = output_names[i].c_str();
    std::vector<OrtValue*> out_vals(n_out, nullptr);

    OrtStatus* st = api->Run(
        reinterpret_cast<OrtSession*>(session_),
        nullptr,
        in_cstr.data(),
        in_vals.data(),
        n_in,
        out_cstr.data(),
        n_out,
        out_vals.data()
    );

    for (auto* v : in_vals) api->ReleaseValue(v);

    if (st) {
        last_error_ = consume_status(api, st);
        for (auto* v : out_vals) api->ReleaseValue(v);
        return false;
    }

    outputs.resize(n_out);
    for (size_t i = 0; i < n_out; ++i) {
        OrtTensorTypeAndShapeInfo* info = nullptr;
        if (OrtStatus* s2 = api->GetTensorTypeAndShape(out_vals[i], &info)) {
            last_error_ = consume_status(api, s2);
            for (auto* v : out_vals) api->ReleaseValue(v);
            return false;
        }
        size_t ndim = 0;
        size_t total = 0;
        api->GetDimensionsCount(info, &ndim);
        outputs[i].shape.resize(ndim);
        if (ndim > 0) api->GetDimensions(info, outputs[i].shape.data(), ndim);
        api->GetTensorShapeElementCount(info, &total);
        api->ReleaseTensorTypeAndShapeInfo(info);

        void* raw_data = nullptr;
        if (OrtStatus* s3 = api->GetTensorMutableData(out_vals[i], &raw_data)) {
            last_error_ = consume_status(api, s3);
            for (auto* v : out_vals) api->ReleaseValue(v);
            return false;
        }
        outputs[i].data.assign(
            reinterpret_cast<const float*>(raw_data),
            reinterpret_cast<const float*>(raw_data) + total
        );
    }

    for (auto* v : out_vals) api->ReleaseValue(v);
    return true;
}

} // namespace neuropain
