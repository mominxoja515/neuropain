#!/usr/bin/env python3
"""
NeuroPain AI Unified ROS 2 + Hybrid CUDA/OpenMP C + Next.js Launch Orchestrator.

Workflow:
  1. Verifies/builds `neuropain_c_core/build/libneuropain_core.so` (and `libneuropain_cuda.so` if `nvcc` is present).
  2. Launches the 5-node ROS 2 perception & history backend (`camera_node`, `vision_c_core_node`,
     `depth_ai_node`, `history_db_node`, `web_bridge_node` on `http://localhost:8000`, `ws://localhost:8000/ws`).
  3. Runs live health probes against `/api/health` and `/api/ros2/status` until all 5 nodes are active.
  4. Launches the Next.js Three.js/WebGL frontend on `http://localhost:3000`.
  5. Handles SIGINT/SIGTERM gracefully with clean child-process teardown.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
C_CORE_DIR = REPO_ROOT / "neuropain_c_core"
C_CORE_SO = C_CORE_DIR / "build" / "libneuropain_core.so"
CUDA_CORE_SO = C_CORE_DIR / "build" / "libneuropain_cuda.so"
BACKEND_DIR = REPO_ROOT / "backend"
FRONTEND_DIR = REPO_ROOT / "frontend"
VENV_PYTHON = BACKEND_DIR / "venv" / "bin" / "python"
VENV_UVICORN = BACKEND_DIR / "venv" / "bin" / "uvicorn"

_PROCS: List[subprocess.Popen] = []


def _log(tag: str, msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [{tag}] {msg}", flush=True)


def ensure_c_cuda_libraries(force_rebuild: bool = False) -> None:
    """Compile OpenMP CPU C core (and CUDA C sm_61/sm_50 core if nvcc exists)."""
    has_nvcc = shutil.which("nvcc") is not None
    needs_build = force_rebuild or not C_CORE_SO.exists() or (has_nvcc and not CUDA_CORE_SO.exists())
    if not needs_build:
        _log(
            "C-CORE",
            f"Native libraries ready: cpu={C_CORE_SO.name}, cuda={'yes' if CUDA_CORE_SO.exists() else 'fallback-openmp-c'}",
        )
        return

    _log("C-CORE", "Compiling neuropain_c_core (OpenMP C + optional CUDA sm_61/sm_50)...")
    cmd = ["make", "-C", str(C_CORE_DIR)]
    if force_rebuild:
        cmd.append("clean")
        subprocess.run(cmd, check=False)
        cmd = ["make", "-C", str(C_CORE_DIR), "all"]
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0 or not C_CORE_SO.exists():
        _log("C-CORE", "WARNING: C core build failed; Python fallback will be used.")
    else:
        _log(
            "C-CORE",
            f"Build succeeded: cpu={C_CORE_SO.exists()}, cuda={CUDA_CORE_SO.exists()}",
        )


def _http_get_json(url: str, timeout: float = 2.0) -> Optional[Dict[str, Any]]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    return None


def wait_for_ros2_backend(backend_port: int, timeout_sec: float = 35.0) -> bool:
    """Poll /api/health and /api/ros2/status until all 5 ROS 2 nodes report ready."""
    t0 = time.perf_counter()
    ros_url = f"http://127.0.0.1:{backend_port}/api/ros2/status"
    health_url = f"http://127.0.0.1:{backend_port}/api/health"

    while time.perf_counter() - t0 < timeout_sec:
        ros_status = _http_get_json(ros_url, timeout=1.5)
        if ros_status and ros_status.get("nodeCount", 0) >= 5:
            nodes = ros_status.get("nodes", {})
            all_ready = all(bool(n.get("ready")) for n in nodes.values())
            if all_ready:
                c_core = ros_status.get("cCore", {})
                health = _http_get_json(health_url, timeout=1.5) or {}
                _log("ROS2", f"Graph READY ({ros_status.get('mode')}) — {len(nodes)}/5 nodes online:")
                for n_name, n_info in nodes.items():
                    _log("ROS2", f"  • {n_name:<20} ready={n_info.get('ready')} subs={n_info.get('subscriptions')} pubs={n_info.get('publishers')} srvs={n_info.get('services')}")
                _log(
                    "C-CORE",
                    f"Active backend: {c_core.get('activeImageBackend')} | CPU-C={c_core.get('cpuCoreReady')} | CUDA-C={c_core.get('cudaCoreReady')} | ORT={c_core.get('ortProviders')}",
                )
                _log(
                    "BACKEND",
                    f"AI warmup status: detectorReady={health.get('detectorReady')} loading={health.get('detectorLoading')} | WS Bridge: ws://localhost:{backend_port}/ws",
                )
                return True
        time.sleep(0.6)

    _log("ROS2", "WARNING: Timed out waiting for /api/ros2/status health check.")
    return False


def _shutdown_all(*_args: Any) -> None:
    _log("LAUNCH", "Shutting down NeuroPain AI services gracefully...")
    for proc in reversed(_PROCS):
        if proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
    deadline = time.perf_counter() + 5.0
    for proc in reversed(_PROCS):
        if proc.poll() is None:
            rem = max(0.2, deadline - time.perf_counter())
            try:
                proc.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except Exception:
                    pass
    sys.exit(0)


def main() -> int:
    parser = argparse.ArgumentParser(description="NeuroPain AI Unified ROS 2 + CUDA/OpenMP C Launcher")
    parser.add_argument("--backend-port", type=int, default=8000, help="FastAPI + ROS 2 web_bridge_node port")
    parser.add_argument("--frontend-port", type=int, default=3000, help="Next.js frontend port")
    parser.add_argument("--rebuild-c", action="store_true", help="Force rebuild of C/CUDA shared libraries")
    parser.add_argument("--rebuild-web", action="store_true", help="Force Next.js production build before starting")
    parser.add_argument("--dev", action="store_true", help="Run Next.js in dev mode instead of production start")
    parser.add_argument("--backend-only", action="store_true", help="Launch only the 5-node ROS 2 backend")
    args = parser.parse_args()

    signal.signal(signal.SIGINT, _shutdown_all)
    signal.signal(signal.SIGTERM, _shutdown_all)

    ensure_c_cuda_libraries(force_rebuild=args.rebuild_c)

    uvicorn_bin = str(VENV_UVICORN) if VENV_UVICORN.exists() else "uvicorn"
    backend_cmd = [
        uvicorn_bin,
        "main:app",
        "--app-dir",
        str(BACKEND_DIR),
        "--host",
        "0.0.0.0",
        "--port",
        str(args.backend_port),
    ]
    _log("BACKEND", f"Starting 5-node ROS 2 + FastAPI server on http://0.0.0.0:{args.backend_port} ...")
    backend_proc = subprocess.Popen(backend_cmd, cwd=str(REPO_ROOT))
    _PROCS.append(backend_proc)

    wait_for_ros2_backend(args.backend_port)

    if not args.backend_only:
        next_bin = FRONTEND_DIR / "node_modules" / ".bin" / "next"
        build_id = FRONTEND_DIR / ".next" / "BUILD_ID"
        if not args.dev and (args.rebuild_web or not build_id.exists()):
            _log("FRONTEND", "Building Next.js production bundle...")
            subprocess.run(["npm", "run", "build"], cwd=str(FRONTEND_DIR), check=True)

        next_mode = "dev" if args.dev else "start"
        frontend_cmd = [
            str(next_bin) if next_bin.exists() else "npx",
            *([] if next_bin.exists() else ["next"]),
            next_mode,
            "-H",
            "0.0.0.0",
            "-p",
            str(args.frontend_port),
        ]
        _log("FRONTEND", f"Starting Next.js ({next_mode}) on http://localhost:{args.frontend_port} ...")
        frontend_proc = subprocess.Popen(frontend_cmd, cwd=str(FRONTEND_DIR))
        _PROCS.append(frontend_proc)

    _log(
        "READY",
        f"NeuroPain AI live! Frontend: http://localhost:{args.frontend_port} | Backend: http://localhost:{args.backend_port} | ROS2 WS: ws://localhost:{args.backend_port}/ws",
    )

    # Supervise child processes until Ctrl+C or exit
    while True:
        for proc in _PROCS:
            code = proc.poll()
            if code is not None:
                _log("LAUNCH", f"Child process exited with code {code}; shutting down remaining services.")
                _shutdown_all()
        time.sleep(1.0)


if __name__ == "__main__":
    raise SystemExit(main())
