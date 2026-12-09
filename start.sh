#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CPP_DIR="${ROOT_DIR}/backend_cpp"
CPP_BIN="${CPP_DIR}/build/neuropain_engine"
FRONTEND_DIR="${ROOT_DIR}/frontend"

BACKEND_PORT=8000
FRONTEND_PORT=3000
REBUILD_CPP=0
REBUILD_WEB=0
DEV_MODE=0
BACKEND_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend-port)  BACKEND_PORT="$2"; shift 2 ;;
    --frontend-port) FRONTEND_PORT="$2"; shift 2 ;;
    --rebuild|--rebuild-c|--rebuild-cpp) REBUILD_CPP=1; shift ;;
    --rebuild-web)   REBUILD_WEB=1; shift ;;
    --dev)           DEV_MODE=1; shift ;;
    --backend-only)  BACKEND_ONLY=1; shift ;;
    *)               shift ;;
  esac
done

echo "=================================================================="
echo "  NeuroPain AI — Native C++20 ROS 2 Engine + Next.js Launcher"
echo "  Zero Python GIL | OpenMP + CUDA C | ONNX Runtime C++ | FFTW3"
echo "=================================================================="

# 1. Build native C++20 engine if missing or --rebuild requested
if [[ "${REBUILD_CPP}" -eq 1 || ! -x "${CPP_BIN}" ]]; then
  echo "[BUILD] Compiling native C++20 engine (${CPP_BIN})..."
  if command -v cmake >/dev/null 2>&1; then
    cmake -S "${CPP_DIR}" -B "${CPP_DIR}/build" -DCMAKE_BUILD_TYPE=Release
    cmake --build "${CPP_DIR}/build" -j"$(nproc)"
  else
    if [[ "${REBUILD_CPP}" -eq 1 ]]; then
      make -C "${CPP_DIR}" clean
    fi
    make -C "${CPP_DIR}" -j"$(nproc)"
  fi
fi

PIDS=()
cleanup() {
  echo ""
  echo "[SHUTDOWN] Stopping NeuroPain AI C++20 engine & frontend..."
  for pid in "${PIDS[@]:-}"; do
    if kill -0 "${pid}" 2>/dev/null; then
      kill -TERM "${pid}" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
  exit 0
}
trap cleanup SIGINT SIGTERM

# 2. Launch native C++20 backend on port 8000
echo "[BACKEND] Starting native C++20 neuropain_engine on http://0.0.0.0:${BACKEND_PORT} ..."
"${CPP_BIN}" --host 0.0.0.0 --port "${BACKEND_PORT}" &
BACKEND_PID=$!
PIDS+=("${BACKEND_PID}")

# Wait for native C++20 engine health probe
echo "[HEALTH] Waiting for http://127.0.0.1:${BACKEND_PORT}/api/ros2/status ..."
READY=0
for _ in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:${BACKEND_PORT}/api/health" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 0.25
done

if [[ "${READY}" -eq 1 ]]; then
  echo "[HEALTH] Native C++20 6-node ROS 2 engine READY on http://localhost:${BACKEND_PORT} (ws://localhost:${BACKEND_PORT}/ws)"
else
  echo "[WARN] Backend health probe timed out; check logs above."
fi

# 3. Launch Next.js Three.js/WebGL frontend on port 3000
if [[ "${BACKEND_ONLY}" -eq 0 ]]; then
  if [[ "${DEV_MODE}" -eq 0 && ( "${REBUILD_WEB}" -eq 1 || ! -f "${FRONTEND_DIR}/.next/BUILD_ID" ) ]]; then
    echo "[FRONTEND] Building Next.js production bundle..."
    (cd "${FRONTEND_DIR}" && npm run build)
  fi

  NEXT_MODE="start"
  [[ "${DEV_MODE}" -eq 1 ]] && NEXT_MODE="dev"
  NEXT_BIN="${FRONTEND_DIR}/node_modules/.bin/next"

  echo "[FRONTEND] Starting Next.js (${NEXT_MODE}) on http://localhost:${FRONTEND_PORT} ..."
  if [[ -x "${NEXT_BIN}" ]]; then
    (cd "${FRONTEND_DIR}" && "${NEXT_BIN}" "${NEXT_MODE}" -H 0.0.0.0 -p "${FRONTEND_PORT}") &
  else
    (cd "${FRONTEND_DIR}" && npx next "${NEXT_MODE}" -H 0.0.0.0 -p "${FRONTEND_PORT}") &
  fi
  PIDS+=("$!")
fi

echo "[READY] NeuroPain AI live -> Frontend: http://localhost:${FRONTEND_PORT} | C++20 Engine: http://localhost:${BACKEND_PORT}"
wait -n "${PIDS[@]}" || true
cleanup
