#!/usr/bin/env python3
"""
Download the 5 required ONNX models into `backend/models_cache/` for the C++20 engine.

Usage:
    backend/venv/bin/python scripts/download_models.py
"""

from pathlib import Path
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / "backend" / "models_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    ("deepghs/insightface", "buffalo_l/genderage.onnx"),
    ("onnx-community/depth-anything-v2-small", "onnx/model_quantized.onnx"),
    ("Stable-Human/3ddfa_v2", "FaceBoxesProd.onnx"),
    ("Stable-Human/3ddfa_v2", "mb1_120x120.onnx"),
    ("AxVxRxA/headpose-6drepnet", "pose_estimator.onnx"),
]


def main() -> None:
    print(f"[NeuroPain AI] Downloading {len(MODELS)} ONNX models into: {CACHE_DIR}")
    for repo_id, filename in MODELS:
        print(f"  -> {repo_id} :: {filename}")
        path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            cache_dir=str(CACHE_DIR),
        )
        print(f"     OK: {path}")
    print("[NeuroPain AI] All models ready.")


if __name__ == "__main__":
    main()
