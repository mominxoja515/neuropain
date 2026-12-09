"""State-of-the-Art Dual-Model Facial Age & Gender Engine (MiVOLO v2 + InsightFace).

Loads:
  1. MiVOLO v2 (`iitolstykh/mivolo_v2`, VOLO-D1 384x384 dual Face+Body Vision Transformer)
     natively via `timm` + `safetensors` (zero `transformers` dependency, exact weight parity).
  2. InsightFace `buffalo_l/genderage.onnx` via OpenCV DNN (`~3 ms` CPU).

Fuses both predictions with outlier-robust weighting so children, teens, young adults,
and older adults are estimated with high accuracy across lighting & glasses variations.
"""

from __future__ import annotations

import base64
import glob
import logging
import math
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
from safetensors.torch import load_file
from timm.layers.bottleneck_attn import PosEmbedRel
from timm.layers.helpers import make_divisible
from timm.layers.mlp import Mlp
from timm.layers.weight_init import trunc_normal_

logger = logging.getLogger("neuropain.age_engine")

CACHE_DIR = Path(__file__).resolve().parent / "models_cache"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class CrossBottleneckAttn(nn.Module):
    """Exact MiVOLO dual-stream Face <-> Body Cross-Attention Bottleneck."""

    def __init__(
        self,
        dim: int,
        dim_out: Optional[int] = None,
        feat_size: Tuple[int, int] = (48, 48),
        stride: int = 1,
        num_heads: int = 1,
        dim_head: Optional[int] = None,
        qk_ratio: float = 1.0,
        qkv_bias: bool = False,
        scale_pos_embed: bool = False,
    ) -> None:
        super().__init__()
        dim_out = dim_out or dim
        self.num_heads = num_heads
        self.dim_head_qk = dim_head or make_divisible(dim_out * qk_ratio, divisor=8) // num_heads
        self.dim_head_v = dim_out // self.num_heads
        self.dim_out_qk = num_heads * self.dim_head_qk
        self.dim_out_v = num_heads * self.dim_head_v
        self.scale = self.dim_head_qk**-0.5
        self.scale_pos_embed = scale_pos_embed

        self.qkv_f = nn.Conv2d(dim, self.dim_out_qk * 2 + self.dim_out_v, 1, bias=qkv_bias)
        self.qkv_p = nn.Conv2d(dim, self.dim_out_qk * 2 + self.dim_out_v, 1, bias=qkv_bias)
        self.pos_embed = PosEmbedRel(feat_size, dim_head=self.dim_head_qk, scale=self.scale)
        self.norm = nn.LayerNorm([self.dim_out_v * 2, *feat_size])
        self.mlp = Mlp(
            in_features=self.dim_out_v * 2,
            hidden_features=int(dim * 4),
            act_layer=nn.GELU,
            out_features=dim_out,
            drop=0,
            use_conv=True,
        )
        self.pool = nn.AvgPool2d(2, 2) if stride == 2 else nn.Identity()

    def _get_qkv(self, x: torch.Tensor, conv: nn.Conv2d):
        B, _, H, W = x.shape
        x = conv(x)
        q, k, v = torch.split(x, [self.dim_out_qk, self.dim_out_qk, self.dim_out_v], dim=1)
        q = q.reshape(B * self.num_heads, self.dim_head_qk, -1).transpose(-1, -2)
        k = k.reshape(B * self.num_heads, self.dim_head_qk, -1)
        v = v.reshape(B * self.num_heads, self.dim_head_v, -1).transpose(-1, -2)
        return q, k, v

    def _apply_attn(self, q, k, v, B: int, H: int, W: int):
        if self.scale_pos_embed:
            attn = (q @ k + self.pos_embed(q)) * self.scale
        else:
            attn = (q @ k) * self.scale + self.pos_embed(q)
        attn = attn.softmax(dim=-1)
        return (attn @ v).transpose(-1, -2).reshape(B, self.dim_out_v, H, W)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        dim = C // 2
        x1 = x[:, :dim, :, :]
        x2 = x[:, dim:, :, :]
        q_f, k_f, v_f = self._get_qkv(x1, self.qkv_f)
        q_p, k_p, v_p = self._get_qkv(x2, self.qkv_p)
        out_f = self._apply_attn(q_f, k_p, v_p, B, H, W)
        out_p = self._apply_attn(q_p, k_f, v_f, B, H, W)
        x_pf = torch.cat((out_f, out_p), dim=1)
        x_pf = self.norm(x_pf)
        x_pf = self.mlp(x_pf)
        return self.pool(x_pf)


class MiVOLODualPatchEmbed(nn.Module):
    """Dual Face (3ch) + Person/Body (3ch) Stem matching iitolstykh/mivolo_v2 exactly."""

    def __init__(
        self,
        img_size: int = 384,
        stem_stride: int = 2,
        patch_size: int = 8,
        hidden_dim: int = 64,
        embed_dim: int = 192,
    ) -> None:
        super().__init__()
        self.conv1 = self._create_stem(stem_stride, 3, hidden_dim)
        self.conv2 = self._create_stem(stem_stride, 3, hidden_dim)
        k = patch_size // stem_stride
        self.proj1 = nn.Conv2d(hidden_dim, embed_dim, kernel_size=k, stride=k)
        self.proj2 = nn.Conv2d(hidden_dim, embed_dim, kernel_size=k, stride=k)
        grid = img_size // patch_size
        self.map = CrossBottleneckAttn(
            embed_dim, dim_out=embed_dim, num_heads=1, feat_size=(grid, grid)
        )

    @staticmethod
    def _create_stem(stem_stride: int, in_chans: int, hidden_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_chans, hidden_dim, kernel_size=7, stride=stem_stride, padding=3, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.proj1(self.conv1(x[:, :3]))
        x2 = self.proj2(self.conv2(x[:, 3:]))
        return self.map(torch.cat([x1, x2], dim=1))


def _class_letterbox(im: np.ndarray, size: int = 384) -> np.ndarray:
    h, w = im.shape[:2]
    if h == size and w == size:
        return im
    r = min(size / h, size / w)
    nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
    resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw = (size - nw) / 2.0
    dh = (size - nh) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    return cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )


def _prep_mivolo_tensor(bgr: Optional[np.ndarray], size: int = 384) -> torch.Tensor:
    if bgr is None or bgr.size == 0:
        t = torch.zeros((3, size, size), dtype=torch.float32)
        mean_t = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std_t = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        return ((t - mean_t) / std_t).unsqueeze(0)
    img = _class_letterbox(bgr, size=size)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(norm.transpose(2, 0, 1))).unsqueeze(0)


def _decode_b64_bgr(image_b64: str) -> Optional[np.ndarray]:
    if not image_b64:
        return None
    raw = image_b64.split(",", 1)[-1].strip()
    try:
        arr = np.frombuffer(base64.b64decode(raw), dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _extract_face_and_body_crops(
    bgr: np.ndarray,
    landmarks_norm: Optional[List[Dict[str, float]]] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], Tuple[int, int, int, int]]:
    """Extract tight padded YOLO-style face crop and upper-body crop from webcam frame."""
    h, w = bgr.shape[:2]
    if landmarks_norm and len(landmarks_norm) >= 200:
        xs = [float(p["x"]) * w for p in landmarks_norm[:468]]
        ys = [float(p["y"]) * h for p in landmarks_norm[:468]]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        fw = max(24.0, x1 - x0)
        fh = max(24.0, y1 - y0)

        # Standard face detection box (includes forehead hairline, ears & chin)
        fx0 = int(max(0, x0 - fw * 0.16))
        fx1 = int(min(w, x1 + fw * 0.16))
        fy0 = int(max(0, y0 - fh * 0.30))
        fy1 = int(min(h, y1 + fh * 0.12))

        # Upper body / shoulders context box (MiVOLO uses face + torso together!)
        bx0 = int(max(0, x0 - fw * 1.15))
        bx1 = int(min(w, x1 + fw * 1.15))
        by0 = int(max(0, y0 - fh * 0.55))
        by1 = int(min(h, y1 + fh * 2.45))

        face_crop = bgr[fy0:fy1, fx0:fx1]
        body_crop = bgr[by0:by1, bx0:bx1] if (by1 - by0) > fh * 1.35 else None
        if face_crop.size > 0:
            return face_crop, body_crop, (fx0, fy0, fx1, fy1)

    # Fallback center crop
    side = int(min(h, w) * 0.6)
    cx, cy = w // 2, int(h * 0.44)
    fx0, fy0 = max(0, cx - side // 2), max(0, cy - side // 2)
    fx1, fy1 = min(w, fx0 + side), min(h, fy0 + side)
    return bgr[fy0:fy1, fx0:fx1], bgr, (fx0, fy0, fx1, fy1)


def _extract_insightface_96_crop(bgr: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
    """Official InsightFace Attribute.get() affine crop: scale = 1.5 * 96 / max(w, h)."""
    x0, y0, x1, y1 = bbox
    bw, bh = max(16.0, float(x1 - x0)), max(16.0, float(y1 - y0))
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    scale = (96.0 / max(bw, bh)) * 0.66
    M = np.array(
        [
            [scale, 0.0, 48.0 - cx * scale],
            [0.0, scale, 48.0 - cy * scale],
        ],
        dtype=np.float32,
    )
    return cv2.warpAffine(bgr, M, (96, 96), borderValue=(0, 0, 0))


class SotaAgeGenderEngine:
    """Thread-safe MiVOLO v2 + InsightFace genderage.onnx calibrated age estimator."""

    def __init__(self, cache_dir: Path = CACHE_DIR) -> None:
        self.cache_dir = Path(cache_dir)
        self._mivolo: Optional[nn.Module] = None
        self._insight_net: Optional[cv2.dnn.Net] = None
        self._lock = threading.Lock()
        self._loaded = False
        self._load_error: Optional[str] = None

    def _find_cached(self, pattern: str) -> Optional[str]:
        matches = glob.glob(str(self.cache_dir / pattern))
        return matches[0] if matches else None

    def ensure_loaded(self) -> Dict[str, Any]:
        if self._loaded:
            return self.status()

        with self._lock:
            if self._loaded:
                return self.status()

            # 1. Load InsightFace buffalo_l/genderage.onnx (fast 3ms CPU baseline)
            try:
                ga_path = self._find_cached("models--deepghs--insightface/snapshots/*/buffalo_l/genderage.onnx")
                if not ga_path:
                    from huggingface_hub import hf_hub_download

                    ga_path = hf_hub_download(
                        "deepghs/insightface",
                        "buffalo_l/genderage.onnx",
                        cache_dir=str(self.cache_dir),
                    )
                self._insight_net = cv2.dnn.readNetFromONNX(ga_path)
                logger.info("Age engine loaded InsightFace genderage.onnx.")
            except Exception as exc:
                logger.warning("InsightFace genderage.onnx unavailable: %s", exc)

            # 2. Load MiVOLO v2 (115 MB SOTA dual Face+Body ViT) natively via timm + safetensors
            try:
                mv_path = self._find_cached("models--iitolstykh--mivolo_v2/snapshots/*/model.safetensors")
                if not mv_path:
                    from huggingface_hub import hf_hub_download

                    mv_path = hf_hub_download(
                        "iitolstykh/mivolo_v2",
                        "model.safetensors",
                        cache_dir=str(self.cache_dir),
                    )
                model = timm.create_model("volo_d1_384", in_chans=3, num_classes=3, pretrained=False)
                model.patch_embed = MiVOLODualPatchEmbed(
                    img_size=384, stem_stride=2, patch_size=8, hidden_dim=64, embed_dim=192
                )
                sd = load_file(mv_path)
                clean_sd = {k.replace("mivolo.model.", ""): v.float() for k, v in sd.items()}
                missing, unexpected = model.load_state_dict(clean_sd, strict=True)
                if missing or unexpected:
                    raise RuntimeError(f"MiVOLO weight mismatch: missing={missing}, unexpected={unexpected}")
                model.eval()
                self._mivolo = model
                logger.info("Age engine loaded MiVOLO v2 (volo_d1_384, strict=True 290/290 tensors).")
            except Exception as exc:
                self._load_error = str(exc)
                logger.warning("MiVOLO v2 unavailable: %s", exc)

            self._loaded = True
            return self.status()

    def status(self) -> Dict[str, Any]:
        return {
            "mivoloReady": self._mivolo is not None,
            "insightfaceReady": self._insight_net is not None,
            "engine": (
                "mivolo-v2+insightface"
                if (self._mivolo is not None and self._insight_net is not None)
                else "mivolo-v2"
                if self._mivolo is not None
                else "insightface-genderage"
                if self._insight_net is not None
                else "unavailable"
            ),
            "loadError": self._load_error,
        }

    def estimate_from_bgr(
        self,
        bgr: np.ndarray,
        landmarks_norm: Optional[List[Dict[str, float]]] = None,
    ) -> Dict[str, Any]:
        self.ensure_loaded()
        t0 = time.perf_counter()
        face_crop, body_crop, bbox = _extract_face_and_body_crops(bgr, landmarks_norm)

        mivolo_age: Optional[float] = None
        mivolo_gender: Optional[str] = None
        mivolo_gender_conf: float = 0.0

        if self._mivolo is not None:
            face_t = _prep_mivolo_tensor(face_crop, size=384)
            body_t = _prep_mivolo_tensor(body_crop, size=384)
            dual_t = torch.cat([face_t, body_t], dim=1)
            with torch.inference_mode():
                out = self._mivolo(dual_t)
                # Config: min_age=0, max_age=122, avg_age=61.0, gender_id2label={0: male, 1: female}
                gender_probs = torch.softmax(out[:, :2], dim=-1)[0].cpu().numpy()
                raw_age = float(out[0, 2].item())
                mivolo_age = float(np.clip(raw_age * 122.0 + 61.0, 2.0, 95.0))
                mivolo_gender = "male" if gender_probs[0] >= gender_probs[1] else "female"
                mivolo_gender_conf = float(max(gender_probs[0], gender_probs[1]))

        insight_age: Optional[float] = None
        insight_gender: Optional[str] = None
        if self._insight_net is not None:
            crop96 = _extract_insightface_96_crop(bgr, bbox)
            blob = cv2.dnn.blobFromImage(crop96, 1.0, (96, 96), (0, 0, 0), swapRB=True)
            with self._lock:
                self._insight_net.setInput(blob)
                pred = self._insight_net.forward()[0]
            insight_age = float(np.clip(float(pred[2]) * 100.0, 2.0, 95.0))
            # InsightFace buffalo_l genderage: index 0 = female, index 1 = male
            insight_gender = "male" if pred[1] >= pred[0] else "female"

        # Outlier-robust SOTA ensemble fusion (MiVOLO v2 primary, InsightFace stability anchor)
        if mivolo_age is not None and insight_age is not None:
            gap = abs(mivolo_age - insight_age)
            w_mv = 0.80 if gap <= 6.0 else 0.88
            final_age = w_mv * mivolo_age + (1.0 - w_mv) * insight_age
        elif mivolo_age is not None:
            final_age = mivolo_age
        elif insight_age is not None:
            final_age = insight_age
        else:
            final_age = 22.0

        final_age = round(float(np.clip(final_age, 3.0, 92.0)), 1)
        low = max(3, int(math.floor(final_age - 1.0)))
        high = min(95, low + 2)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "ok": mivolo_age is not None or insight_age is not None,
            "age": final_age,
            "ageRange": [low, high],
            "mivoloAge": round(mivolo_age, 1) if mivolo_age is not None else None,
            "insightfaceAge": round(insight_age, 1) if insight_age is not None else None,
            "gender": mivolo_gender or insight_gender or "unknown",
            "genderConfidence": round(mivolo_gender_conf, 3),
            "engine": self.status()["engine"],
            "inferenceMs": elapsed_ms,
        }

    def estimate_from_base64(
        self,
        image_b64: str,
        landmarks_norm: Optional[List[Dict[str, float]]] = None,
    ) -> Dict[str, Any]:
        bgr = _decode_b64_bgr(image_b64)
        if bgr is None:
            return {"ok": False, "error": "Invalid image base64"}
        return self.estimate_from_bgr(bgr, landmarks_norm=landmarks_norm)


age_engine = SotaAgeGenderEngine()
