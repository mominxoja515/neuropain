#include "biometrics_telemetry_node.hpp"
#include "camera_node.hpp"
#include "depth_ai_node.hpp"
#include "history_db_node.hpp"
#include "neuropain_core.h"
#include "ort_runtime.hpp"
#include "ros2_bus.hpp"
#include "vision_c_core_node.hpp"
#include "web_bridge_node.hpp"

#ifdef NEUROPAIN_HAS_CUDA
#include "neuropain_cuda.h"
#endif

#include <curl/curl.h>
#include <omp.h>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>

namespace fs = std::filesystem;

namespace {

std::atomic<bool> g_stop_requested{false};

void signal_handler(int) {
    g_stop_requested.store(true);
}

std::string resolve_repo_root(const char* argv0) {
    std::error_code ec;
    fs::path exe = fs::weakly_canonical(fs::path(argv0 ? argv0 : "."), ec);
    // Expected layout: <repo>/backend_cpp/build/neuropain_engine
    fs::path cur = exe.parent_path();
    for (int i = 0; i < 4 && !cur.empty(); ++i) {
        if (fs::exists(cur / "backend" / "neuropain_history.db", ec) ||
            fs::exists(cur / "backend_cpp" / "assets" / "bfm_compact.bin", ec)) {
            return cur.string();
        }
        cur = cur.parent_path();
    }
    return fs::current_path(ec).string();
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);
    curl_global_init(CURL_GLOBAL_DEFAULT);

    // Prevent OpenMP/ORT thread oversubscription on 4-core/8-thread laptop CPUs:
    // Use (physical_cores - 1) consistently for both OpenMP and ONNX Runtime intra-op threads!
    const int hw_threads = std::max(2, static_cast<int>(std::thread::hardware_concurrency()));
    const int phys_cores = std::max(2, hw_threads / 2);
    const int tuned_threads = std::max(1, phys_cores - 1);
    neuropain_core_set_max_threads(tuned_threads);
    ::setenv("OMP_NUM_THREADS", std::to_string(tuned_threads).c_str(), 1);

    const std::string repo_root = resolve_repo_root(argc > 0 ? argv[0] : nullptr);
    std::string host = "0.0.0.0";
    int port = 8000;
    std::string models_dir = (fs::path(repo_root) / "backend" / "models_cache").string();
    std::string bfm_path = (fs::path(repo_root) / "backend_cpp" / "assets" / "bfm_compact.bin").string();
    std::string db_path = (fs::path(repo_root) / "backend" / "neuropain_history.db").string();
    std::string ort_lib;
    std::string v4l2_dev = "/dev/video0";
    std::string shm_name = neuropain::kDefaultShmFrameName;
    bool enable_v4l2 = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "--host" || arg == "-H") && i + 1 < argc) host = argv[++i];
        else if ((arg == "--port" || arg == "-p") && i + 1 < argc) port = std::stoi(argv[++i]);
        else if (arg == "--models-dir" && i + 1 < argc) models_dir = argv[++i];
        else if (arg == "--bfm" && i + 1 < argc) bfm_path = argv[++i];
        else if (arg == "--db" && i + 1 < argc) db_path = argv[++i];
        else if (arg == "--ort-lib" && i + 1 < argc) ort_lib = argv[++i];
        else if (arg == "--v4l2-dev" && i + 1 < argc) v4l2_dev = argv[++i];
        else if (arg == "--shm-name" && i + 1 < argc) shm_name = argv[++i];
        else if (arg == "--no-v4l2") enable_v4l2 = false;
    }

    std::cout << "====================================================================\n";
    std::cout << "  NeuroPain AI — Native C++20 ROS 2 Engine (`neuropain_engine`)\n";
    std::cout << "  Zero Python GIL | OpenMP + CUDA C | ONNX Runtime C++ | FFTW3\n";
    std::cout << "====================================================================\n";

    // 1. Initialize ONNX Runtime C++ Engine (CUDA EP w/ 1 GB cap + CPU fallback)
    auto& ort = neuropain::OrtRuntime::instance();
    if (!ort.init(ort_lib)) {
        std::cerr << "[WARN] ONNX Runtime shared library not loaded — geometric/fallback mode active.\n";
    } else {
        std::cout << "[ORT-C++] Loaded ONNX Runtime " << ort.version()
                  << " (" << ort.active_provider() << ") from " << ort.library_path() << "\n";
    }

    // 2. Construct ROS 2 Topic Bus & all 6 decoupled native C++20 nodes
    neuropain::ROS2TopicBus bus;
    neuropain::CameraNode camera_node(bus);
    neuropain::VisionCCoreNode vision_node(bus, models_dir, bfm_path);
    neuropain::DepthAINode depth_node(bus, models_dir);
    neuropain::BiometricsTelemetryNode biometrics_node(bus, models_dir);
    neuropain::HistoryDBNode history_node(bus, db_path);
    neuropain::WebBridgeNode web_bridge(
        bus,
        camera_node,
        vision_node,
        depth_node,
        biometrics_node,
        history_node
    );

    // 3. Initialize nodes (models + SQLite DB + Native V4L2 camera ownership + POSIX SHM)
    history_node.init();
    biometrics_node.set_history_db(&history_node);
    vision_node.init();
    depth_node.init();
    biometrics_node.init();
    if (enable_v4l2) {
        if (!camera_node.start_v4l2(v4l2_dev, 640, 480, 60, shm_name)) {
            std::cout << "[ROS2:camera_node] Native V4L2 unavailable (" << v4l2_dev
                      << ") — browser/WS raw ROI fallback ready.\n";
        }
    }

    // 4. Start native multi-threaded HTTP/1.1 + WebSocket server on port 8000
    if (!web_bridge.start(host, port)) {
        std::cerr << "[FATAL] Failed to start web_bridge_node on " << host << ":" << port << "\n";
        camera_node.stop_v4l2();
        bus.shutdown();
        curl_global_cleanup();
        return 1;
    }

    std::cout << "[READY] All 6 C++20 ROS 2 nodes active. Serving http://" << host << ":" << port << "\n" << std::flush;

    while (!g_stop_requested.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
    }

    std::cout << "\n[SHUTDOWN] Stopping NeuroPain C++20 Engine gracefully...\n" << std::flush;
    web_bridge.stop();
    camera_node.stop_v4l2();
    bus.shutdown();
#ifdef NEUROPAIN_HAS_CUDA
    neuropain_cuda_release();
#endif
    curl_global_cleanup();
    std::cout << "[SHUTDOWN] Clean exit.\n";
    return 0;
}
