"""Multimodal Human Behavioral Micro-Signal Research Engine (NeuroPain AI Lab).

Implements a reproducible, strictly neutral temporal research pipeline for analyzing
video recordings across FACE, EYES, HEAD, BODY, HANDS, MICRO-EXPRESSIONS, and OPTICAL FLOW:
  - Dense Farneback Optical Flow across facial sub-ROIs, shoulders/torso & hand zones
  - Pluggable MicroExpressionModel interface with SOFP Optical-Flow + AU derivative spotter
  - Multi-window temporal analysis (100ms, 250ms, 500ms, 1s, 2s, 5s)
  - Onset -> Apex -> Offset -> Recovery segmentation
  - Cross-modal synchronization detection
  - Standardized JSON Event Stream, CSV Feature Matrix & Standalone HTML Research Report

SCIENTIFIC DISCLAIMER:
This module measures observable behavioral micro-signals ONLY. It never outputs
deception, lying, or psychological diagnoses; all terminology is strictly descriptive.
"""

from __future__ import annotations

import abc
import csv
import html
import io
import logging
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d

logger = logging.getLogger("neuropain.microsignal")

TEMPORAL_WINDOWS_MS = [100, 250, 500, 1000, 2000, 5000]
TRACK_NAMES = [
    "FACE",
    "EYES",
    "HEAD",
    "BODY",
    "HANDS",
    "MICRO-EXPRESSIONS",
    "OPTICAL FLOW",
]

SCIENTIFIC_DISCLAIMER = (
    "Research-only behavioral micro-signal telemetry. Observable kinematic & optical-flow "
    "measurements are non-diagnostic and must never be interpreted as deception or lie detection."
)


@dataclass
class BehavioralEvent:
    timestamp_start: float
    timestamp_end: float
    duration: float
    onset_sec: float
    apex_sec: float
    offset_sec: float
    recovery_sec: float
    track: str
    feature_type: str
    feature_name: str
    intensity: float
    velocity: float
    confidence: float
    source_module: str
    frame_start: int
    frame_end: int
    window_ms: int = 250


class MicroExpressionModel(abc.ABC):
    """Pluggable micro-expression model interface (SOFP, MEMix, Micron-BERT adapters)."""

    @abc.abstractmethod
    def load_model(self) -> bool:
        ...

    @abc.abstractmethod
    def predict(
        self,
        upper_flow: np.ndarray,
        lower_flow: np.ndarray,
        asym_series: np.ndarray,
        fps: float,
    ) -> List[BehavioralEvent]:
        ...

    @abc.abstractmethod
    def detect_onset(self, signal: np.ndarray, peak_idx: int, baseline: float) -> int:
        ...

    @abc.abstractmethod
    def detect_offset(self, signal: np.ndarray, peak_idx: int, baseline: float) -> int:
        ...

    @abc.abstractmethod
    def get_confidence(self, peak_z: float, duration_ms: float) -> float:
        ...


class SOFPOpticalFlowSpotter(MicroExpressionModel):
    """Symmetric Optical-Flow Pattern (SOFP) micro-expression candidate spotter (40–550 ms)."""

    def __init__(self) -> None:
        self.ready = True

    def load_model(self) -> bool:
        self.ready = True
        return True

    def detect_onset(self, signal: np.ndarray, peak_idx: int, baseline: float) -> int:
        idx = peak_idx
        while idx > 0 and signal[idx] > baseline:
            idx -= 1
        return idx

    def detect_offset(self, signal: np.ndarray, peak_idx: int, baseline: float) -> int:
        n = len(signal)
        idx = peak_idx
        while idx < n - 1 and signal[idx] > baseline:
            idx += 1
        return idx

    def get_confidence(self, peak_z: float, duration_ms: float) -> float:
        # Micro-expressions peak sharply inside 60–500 ms
        dur_bonus = 0.14 if 60 <= duration_ms <= 500 else 0.0
        return round(float(np.clip(0.45 + peak_z * 0.11 + dur_bonus, 0.35, 0.96)), 3)

    def predict(
        self,
        upper_flow: np.ndarray,
        lower_flow: np.ndarray,
        asym_series: np.ndarray,
        fps: float,
    ) -> List[BehavioralEvent]:
        events: List[BehavioralEvent] = []
        n = len(upper_flow)
        if n < 8 or fps <= 1.0:
            return events

        # Combine upper + lower facial optical flow + asymmetry burst energy
        combined = 0.45 * upper_flow + 0.40 * lower_flow + 0.15 * asym_series
        smooth = uniform_filter1d(combined, size=max(1, int(round(fps * 0.08))))
        mu = float(np.median(smooth))
        mad = float(np.median(np.abs(smooth - mu))) * 1.4826 + 1e-4
        z_scores = (smooth - mu) / mad

        min_frames = max(1, int(math.floor(fps * 0.04)))
        max_frames = max(3, int(math.ceil(fps * 0.58)))
        threshold_z = 2.65
        base_lvl = mu + 0.85 * mad

        i = 1
        while i < n - 1:
            if z_scores[i] >= threshold_z and z_scores[i] >= z_scores[i - 1] and z_scores[i] >= z_scores[i + 1]:
                onset = self.detect_onset(smooth, i, base_lvl)
                offset = self.detect_offset(smooth, i, base_lvl)
                span = max(1, offset - onset)
                if min_frames <= span <= max_frames:
                    dur_ms = (span / fps) * 1000.0
                    recovery = min(n - 1, offset + max(1, int(round(fps * 0.12))))
                    region = (
                        "upper_face_micro_expression_candidate"
                        if upper_flow[i] >= lower_flow[i]
                        else "lower_face_micro_expression_candidate"
                    )
                    vel = float((smooth[i] - smooth[onset]) / max(1e-3, (i - onset) / fps))
                    events.append(
                        BehavioralEvent(
                            timestamp_start=round(onset / fps, 3),
                            timestamp_end=round(offset / fps, 3),
                            duration=round(span / fps, 3),
                            onset_sec=round(onset / fps, 3),
                            apex_sec=round(i / fps, 3),
                            offset_sec=round(offset / fps, 3),
                            recovery_sec=round(recovery / fps, 3),
                            track="MICRO-EXPRESSIONS",
                            feature_type="micro_expression_candidate",
                            feature_name=region,
                            intensity=round(float(np.clip(z_scores[i] / 6.0, 0.1, 1.0)), 3),
                            velocity=round(abs(vel), 3),
                            confidence=self.get_confidence(float(z_scores[i]), dur_ms),
                            source_module="SOFP-OpticalFlow",
                            frame_start=int(onset),
                            frame_end=int(offset),
                            window_ms=250 if dur_ms <= 300 else 500,
                        )
                    )
                    i = offset + 1
                    continue
            i += 1
        return events


def _detect_burst_events(
    series: np.ndarray,
    fps: float,
    track: str,
    feature_type: str,
    feature_name: str,
    source_module: str,
    z_thresh: float = 2.15,
    min_dur_sec: float = 0.12,
    max_events: int = 18,
) -> List[BehavioralEvent]:
    """Detect standardized onset -> apex -> offset -> recovery temporal bursts."""
    n = len(series)
    if n < 6 or fps <= 1.0:
        return []

    smooth = uniform_filter1d(series, size=max(1, int(round(fps * 0.12))))
    mu = float(np.median(smooth))
    mad = float(np.median(np.abs(smooth - mu))) * 1.4826 + 1e-4
    z = (smooth - mu) / mad
    base_lvl = mu + 0.75 * mad

    events: List[BehavioralEvent] = []
    i = 0
    while i < n:
        if z[i] >= z_thresh:
            start = i
            peak_idx = i
            while i < n and z[i] >= z_thresh * 0.55:
                if z[i] > z[peak_idx]:
                    peak_idx = i
                i += 1
            end = min(n - 1, i)
            onset = start
            while onset > 0 and smooth[onset] > base_lvl:
                onset -= 1
            offset = end
            while offset < n - 1 and smooth[offset] > base_lvl:
                offset += 1
            dur = max(1, offset - onset) / fps
            if dur >= min_dur_sec:
                rec = min(n - 1, offset + max(1, int(round(fps * 0.2))))
                vel = float((smooth[peak_idx] - smooth[onset]) / max(1e-3, (peak_idx - onset) / fps))
                peak_z = float(z[peak_idx])
                win_ms = 100
                for w in TEMPORAL_WINDOWS_MS:
                    if dur * 1000.0 <= w:
                        win_ms = w
                        break
                    win_ms = w
                events.append(
                    BehavioralEvent(
                        timestamp_start=round(onset / fps, 3),
                        timestamp_end=round(offset / fps, 3),
                        duration=round(dur, 3),
                        onset_sec=round(onset / fps, 3),
                        apex_sec=round(peak_idx / fps, 3),
                        offset_sec=round(offset / fps, 3),
                        recovery_sec=round(rec / fps, 3),
                        track=track,
                        feature_type=feature_type,
                        feature_name=feature_name,
                        intensity=round(float(np.clip(peak_z / 5.5, 0.12, 1.0)), 3),
                        velocity=round(abs(vel), 3),
                        confidence=round(float(np.clip(0.50 + peak_z * 0.09, 0.45, 0.96)), 3),
                        source_module=source_module,
                        frame_start=int(onset),
                        frame_end=int(offset),
                        window_ms=win_ms,
                    )
                )
        else:
            i += 1

    # Keep highest-salience events sorted chronologically
    events.sort(key=lambda e: e.intensity, reverse=True)
    events = events[:max_events]
    events.sort(key=lambda e: e.timestamp_start)
    return events


def _load_optional_cascade() -> Any:
    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    data_mod = getattr(cv2, "data", None)
    if cascade_cls is None or data_mod is None:
        return None
    try:
        cascade_path = getattr(data_mod, "haarcascades", "") + "haarcascade_frontalface_default.xml"
        clf = cascade_cls(cascade_path)
        return clf if not clf.empty() else None
    except Exception:
        return None


def _detect_face_box(
    bgr: np.ndarray,
    gray: np.ndarray,
    cascade: Any = None,
) -> Optional[Tuple[int, int, int, int]]:
    """Locate primary face ROI using Haar cascade when available, else YCrCb skin-ellipse tracker."""
    if cascade is not None:
        try:
            faces = cascade.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=4, minSize=(48, 48))
            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                return int(x), int(y), int(w), int(h)
        except Exception:
            pass

    # OpenCV 5.x native fast YCrCb skin-chroma + upper-center head contour localizer
    h_img, w_img = bgr.shape[:2]
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, np.array([45, 133, 77], dtype=np.uint8), np.array([245, 178, 128], dtype=np.uint8))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_box: Optional[Tuple[int, int, int, int]] = None
    best_score = 0.0
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        if area < (w_img * h_img) * 0.025 or w < 36 or h < 36:
            continue
        aspect = h / max(float(w), 1.0)
        if aspect < 0.65 or aspect > 2.35:
            continue
        # Prefer blobs near the upper-central portrait zone
        cx_norm = (x + w * 0.5) / max(w_img, 1)
        cy_norm = (y + h * 0.5) / max(h_img, 1)
        center_weight = max(0.25, 1.0 - abs(cx_norm - 0.5) * 1.4 - abs(cy_norm - 0.42) * 0.9)
        score = float(area) * center_weight
        if score > best_score:
            best_score = score
            # If neck/torso merged into lower blob, clamp face height to realistic cranial ratio
            face_h = min(h, int(round(w * 1.38)))
            best_box = (int(x), int(y), int(w), int(max(36, face_h)))

    return best_box


def _compute_multi_window_summaries(
    frame_rows: List[Dict[str, float]],
    fps: float,
) -> List[Dict[str, Any]]:
    """Aggregate temporal statistics across 100ms, 250ms, 500ms, 1s, 2s, 5s windows."""
    if not frame_rows or fps <= 0:
        return []
    face_m = np.array([r["face_motion"] for r in frame_rows], dtype=np.float32)
    flow_m = np.array([r["optical_flow"] for r in frame_rows], dtype=np.float32)
    body_m = np.array([r["body_motion"] for r in frame_rows], dtype=np.float32)
    asym_m = np.array([r["facial_asymmetry"] for r in frame_rows], dtype=np.float32)

    summaries: List[Dict[str, Any]] = []
    for win_ms in TEMPORAL_WINDOWS_MS:
        k = max(1, int(round(fps * (win_ms / 1000.0))))
        if k > len(face_m):
            k = len(face_m)
        f_w = uniform_filter1d(face_m, size=k)
        fl_w = uniform_filter1d(flow_m, size=k)
        b_w = uniform_filter1d(body_m, size=k)
        a_w = uniform_filter1d(asym_m, size=k)
        accel = np.abs(np.diff(f_w)) * fps if len(f_w) > 1 else np.array([0.0])
        summaries.append(
            {
                "windowMs": win_ms,
                "meanFaceMotion": round(float(np.mean(f_w)), 4),
                "peakFaceMotion": round(float(np.max(f_w)), 4),
                "peakAcceleration": round(float(np.max(accel)), 4),
                "meanOpticalFlow": round(float(np.mean(fl_w)), 4),
                "meanBodyMotion": round(float(np.mean(b_w)), 4),
                "meanAsymmetry": round(float(np.mean(a_w)), 4),
            }
        )
    return summaries


def _detect_cross_modal_sync(events: List[BehavioralEvent]) -> List[Dict[str, Any]]:
    """Find moments where >= 2 distinct tracks exhibit overlapping behavioral events within 500 ms."""
    sync_list: List[Dict[str, Any]] = []
    sorted_ev = sorted(events, key=lambda e: e.timestamp_start)
    used_windows: List[float] = []

    for ev in sorted_ev:
        if any(abs(ev.timestamp_start - t) < 0.75 for t in used_windows):
            continue
        cluster = [
            other
            for other in sorted_ev
            if other.track != ev.track
            and abs(other.apex_sec - ev.apex_sec) <= 0.50
        ]
        if cluster:
            tracks = sorted({ev.track, *[c.track for c in cluster]})
            if len(tracks) >= 2:
                used_windows.append(ev.timestamp_start)
                sync_list.append(
                    {
                        "timestampSec": round(ev.apex_sec, 3),
                        "tracks": tracks,
                        "eventCount": 1 + len(cluster),
                        "summary": f"Synchronized activity across {', '.join(tracks)}",
                        "maxIntensity": round(max(ev.intensity, *[c.intensity for c in cluster]), 3),
                    }
                )
    return sync_list[:15]


def _build_csv_matrix(frame_rows: List[Dict[str, float]]) -> str:
    if not frame_rows:
        return ""
    buf = io.StringIO()
    cols = list(frame_rows[0].keys())
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for row in frame_rows:
        writer.writerow(row)
    return buf.getvalue()


def _build_html_report(result: Dict[str, Any]) -> str:
    meta = result["metadata"]
    events = result["events"]
    syncs = result["crossModalSync"]
    rows_html = "\n".join(
        f"<tr><td>{e['timestamp_start']:.2f}s–{e['timestamp_end']:.2f}s</td>"
        f"<td><strong>{html.escape(e['track'])}</strong></td>"
        f"<td>{html.escape(e['feature_name'])}</td>"
        f"<td>{e['onset_sec']:.2f}s / {e['apex_sec']:.2f}s / {e['offset_sec']:.2f}s</td>"
        f"<td>{e['intensity']:.2f}</td><td>{e['confidence']:.2f}</td>"
        f"<td>{html.escape(e['source_module'])}</td></tr>"
        for e in events
    )
    sync_html = (
        "".join(
            f"<li><strong>{s['timestampSec']:.2f}s</strong> — {html.escape(s['summary'])} "
            f"(intensity {s['maxIntensity']:.2f})</li>"
            for s in syncs
        )
        or "<li>No multi-track synchronized bursts detected.</li>"
    )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>NeuroPain AI — Behavioral Micro-Signal Research Report</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;max-width:1040px;margin:28px auto;padding:0 18px;color:#0f172a;background:#f8fafc}}
h1,h2{{color:#0c4a6e}} .card{{background:#fff;border:1px solid #cbd5e1;border-radius:12px;padding:16px;margin:14px 0}}
.warn{{background:#fffbeb;border:1px solid #f59e0b;color:#78350f;padding:12px;border-radius:10px;font-size:13px}}
table{{width:100%;border-collapse:collapse;font-size:12.5px}} th,td{{border-bottom:1px solid #e2e8f0;padding:7px 8px;text-align:left}}
th{{background:#f1f5f9}}
</style></head><body>
<h1>Multimodal Human Behavioral Micro-Signal Research Report</h1>
<div class="warn"><strong>Scientific Notice:</strong> {html.escape(SCIENTIFIC_DISCLAIMER)}</div>
<div class="card">
  <strong>Video:</strong> {html.escape(meta['filename'])} &nbsp;|&nbsp;
  <strong>Duration:</strong> {meta['durationSec']:.2f}s &nbsp;|&nbsp;
  <strong>Analyzed FPS:</strong> {meta['analyzedFps']:.1f} &nbsp;|&nbsp;
  <strong>Events Detected:</strong> {len(events)} &nbsp;|&nbsp;
  <strong>Engine:</strong> {html.escape(meta['engine'])}
</div>
<div class="card"><h2>Cross-Modal Synchronization</h2><ul>{sync_html}</ul></div>
<div class="card"><h2>Standardized Temporal Event Stream</h2>
<table><thead><tr><th>Time</th><th>Track</th><th>Observable Feature</th><th>Onset / Apex / Offset</th><th>Intensity</th><th>Conf.</th><th>Module</th></tr></thead>
<tbody>{rows_html}</tbody></table></div>
</body></html>"""


def _resolve_stage_for_time(
    t_sec: float,
    stage_timings: Optional[List[Dict[str, Any]]],
) -> Optional[str]:
    if not stage_timings:
        return None
    for st in stage_timings:
        try:
            s0 = float(st.get("startSec", -1.0))
            s1 = float(st.get("endSec", -1.0))
            if s0 <= t_sec <= s1 + 0.15:
                return str(st.get("stageKey"))
        except Exception:
            continue
    # Nearest stage fallback
    best_key: Optional[str] = None
    best_dist = 1e9
    for st in stage_timings:
        try:
            mid = 0.5 * (float(st.get("startSec", 0.0)) + float(st.get("endSec", 0.0)))
            d = abs(t_sec - mid)
            if d < best_dist:
                best_dist = d
                best_key = str(st.get("stageKey"))
        except Exception:
            continue
    return best_key


def _is_track_allowed(track: str, executed_modules: Optional[Dict[str, Any]]) -> bool:
    if not executed_modules:
        return True
    if track == "HANDS":
        return bool(executed_modules.get("handTremor", False))
    if track == "EYES":
        return bool(executed_modules.get("eyesPupils", False) or executed_modules.get("faceSymmetry", False))
    if track == "BODY":
        return bool(
            executed_modules.get("lowerLimbPain", False)
            or executed_modules.get("jawTmj", False)
            or executed_modules.get("vitalsStress", False)
        )
    return True


def analyze_video_microsignals(
    video_path: str,
    filename: str = "recording.webm",
    max_duration_sec: float = 55.0,
    target_fps: float = 15.0,
    stage_timings: Optional[List[Dict[str, Any]]] = None,
    executed_modules: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Analyze a speaking video across optical flow, facial asymmetry, head/eye/body/hand motion & SOFP."""
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open uploaded video file.")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if not math.isfinite(native_fps) or native_fps < 5.0 or native_fps > 120.0:
        native_fps = 25.0

    stride = max(1, int(round(native_fps / target_fps)))
    eff_fps = native_fps / stride
    max_frames = int(max_duration_sec * native_fps)

    face_cascade = _load_optional_cascade()

    prev_gray: Optional[np.ndarray] = None
    last_box: Optional[Tuple[int, int, int, int]] = None
    prev_box_center: Optional[Tuple[float, float]] = None

    frame_rows: List[Dict[str, float]] = []
    upper_flow_arr: List[float] = []
    eye_flow_arr: List[float] = []
    lower_flow_arr: List[float] = []
    asym_arr: List[float] = []
    head_vel_arr: List[float] = []
    body_flow_arr: List[float] = []
    hand_flow_arr: List[float] = []
    global_flow_arr: List[float] = []

    frame_idx = 0
    sampled_idx = 0

    try:
        while frame_idx < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame_idx % stride != 0:
                frame_idx += 1
                continue

            # Resize to deterministic 320px width for fast, consistent Farneback optical flow
            h0, w0 = frame.shape[:2]
            scale = 320.0 / max(w0, 1)
            new_w = 320
            new_h = max(160, int(round(h0 * scale)))
            small = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            # Refresh face box every 5 sampled frames
            if last_box is None or sampled_idx % 5 == 0:
                det = _detect_face_box(small, gray, face_cascade)
                if det is not None:
                    last_box = det

            if last_box is None:
                # Centered anthropometric fallback region if face temporarily turns sharply
                fx, fy, fw, fh = int(new_w * 0.30), int(new_h * 0.12), int(new_w * 0.40), int(new_h * 0.46)
            else:
                fx, fy, fw, fh = last_box

            fx = max(0, min(new_w - 24, fx))
            fy = max(0, min(new_h - 24, fy))
            fw = max(24, min(new_w - fx, fw))
            fh = max(24, min(new_h - fy, fh))
            cx, cy = fx + fw * 0.5, fy + fh * 0.5

            if prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray, gray, None, 0.5, 3, 13, 2, 5, 1.1, 0
                )
                mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)

                # Facial anatomical sub-ROIs
                brow_roi = mag[fy : fy + int(fh * 0.34), fx : fx + fw]
                eye_roi = mag[fy + int(fh * 0.24) : fy + int(fh * 0.52), fx : fx + fw]
                mouth_roi = mag[fy + int(fh * 0.62) : fy + fh, fx : fx + fw]

                # Left vs Right midface optical-flow asymmetry
                mid_x = fx + fw // 2
                left_face = mag[fy + int(fh * 0.30) : fy + fh, fx:mid_x]
                right_face = mag[fy + int(fh * 0.30) : fy + fh, mid_x : fx + fw]
                l_val = float(np.mean(left_face)) if left_face.size else 0.0
                r_val = float(np.mean(right_face)) if right_face.size else 0.0
                asym_val = abs(l_val - r_val) / (l_val + r_val + 0.15)

                # Head center velocity (normalized by face width)
                if prev_box_center is not None:
                    head_vel = math.hypot(cx - prev_box_center[0], cy - prev_box_center[1]) / max(fw, 20.0)
                else:
                    head_vel = 0.0

                # Upper body / shoulders band directly below chin
                by0 = min(new_h - 8, fy + fh)
                by1 = min(new_h, fy + int(fh * 1.95))
                body_roi = mag[by0:by1, max(0, fx - int(fw * 0.6)) : min(new_w, fx + int(fw * 1.6))]

                # Lower-frame & lateral hand/gesture periphery
                hand_left = mag[max(0, by0 - int(fh * 0.3)) : new_h, 0 : max(8, fx - int(fw * 0.15))]
                hand_right = mag[max(0, by0 - int(fh * 0.3)) : new_h, min(new_w - 8, fx + int(fw * 1.15)) : new_w]
                hl_m = float(np.percentile(hand_left, 85)) if hand_left.size else 0.0
                hr_m = float(np.percentile(hand_right, 85)) if hand_right.size else 0.0

                u_val = float(np.mean(brow_roi)) if brow_roi.size else 0.0
                e_val = float(np.mean(eye_roi)) if eye_roi.size else 0.0
                lo_val = float(np.mean(mouth_roi)) if mouth_roi.size else 0.0
                b_val = float(np.mean(body_roi)) if body_roi.size else 0.0
                h_val = max(hl_m, hr_m)
                g_val = float(np.mean(mag))
            else:
                u_val = e_val = lo_val = asym_val = head_vel = b_val = h_val = g_val = 0.0

            prev_gray = gray
            prev_box_center = (cx, cy)

            t_sec = round(sampled_idx / eff_fps, 3)
            upper_flow_arr.append(u_val)
            eye_flow_arr.append(e_val)
            lower_flow_arr.append(lo_val)
            asym_arr.append(asym_val)
            head_vel_arr.append(head_vel)
            body_flow_arr.append(b_val)
            hand_flow_arr.append(h_val)
            global_flow_arr.append(g_val)

            frame_rows.append(
                {
                    "frame": sampled_idx,
                    "timestamp_sec": t_sec,
                    "face_motion": round(0.5 * (u_val + lo_val), 4),
                    "upper_brow_flow": round(u_val, 4),
                    "eye_gaze_flow": round(e_val, 4),
                    "lower_mouth_flow": round(lo_val, 4),
                    "facial_asymmetry": round(asym_val, 4),
                    "head_velocity": round(head_vel, 4),
                    "body_motion": round(b_val, 4),
                    "hand_motion": round(h_val, 4),
                    "optical_flow": round(g_val, 4),
                }
            )
            sampled_idx += 1
            frame_idx += 1
    finally:
        cap.release()

    duration_sec = round(sampled_idx / max(eff_fps, 1.0), 3)
    np_upper = np.array(upper_flow_arr, dtype=np.float32)
    np_eye = np.array(eye_flow_arr, dtype=np.float32)
    np_lower = np.array(lower_flow_arr, dtype=np.float32)
    np_asym = np.array(asym_arr, dtype=np.float32)
    np_head = np.array(head_vel_arr, dtype=np.float32)
    np_body = np.array(body_flow_arr, dtype=np.float32)
    np_hand = np.array(hand_flow_arr, dtype=np.float32)
    np_flow = np.array(global_flow_arr, dtype=np.float32)

    spotter = SOFPOpticalFlowSpotter()
    spotter.load_model()

    events: List[BehavioralEvent] = []
    events.extend(spotter.predict(np_upper, np_lower, np_asym, eff_fps))
    events.extend(
        _detect_burst_events(
            0.5 * (np_upper + np_lower), eff_fps, "FACE", "facial_micro_motion", "au_activation_burst", "FaceMotionAnalyzer"
        )
    )
    events.extend(
        _detect_burst_events(
            np_asym, eff_fps, "FACE", "facial_asymmetry", "bilateral_facial_asymmetry_shift", "FaceMotionAnalyzer", z_thresh=2.3
        )
    )
    events.extend(
        _detect_burst_events(
            np_eye, eff_fps, "EYES", "ocular_micro_motion", "blink_or_gaze_deviation", "EyeMotionAnalyzer"
        )
    )
    events.extend(
        _detect_burst_events(
            np_head, eff_fps, "HEAD", "head_kinematics", "head_movement_shift", "HeadMotionAnalyzer", z_thresh=2.0
        )
    )
    events.extend(
        _detect_burst_events(
            np_body, eff_fps, "BODY", "posture_kinematics", "shoulder_torso_posture_change", "BodyMotionAnalyzer"
        )
    )
    events.extend(
        _detect_burst_events(
            np_hand, eff_fps, "HANDS", "gesture_kinematics", "hand_gesture_movement_burst", "HandMotionAnalyzer"
        )
    )
    events.extend(
        _detect_burst_events(
            np_flow, eff_fps, "OPTICAL FLOW", "optical_flow_spike", "temporal_optical_flow_anomaly", "FarnebackOpticalFlow", z_thresh=2.2
        )
    )
    events.sort(key=lambda e: e.timestamp_start)
    events = [e for e in events if _is_track_allowed(e.track, executed_modules)]

    cross_sync = _detect_cross_modal_sync(events)
    for cs in cross_sync:
        cs["stageKey"] = _resolve_stage_for_time(float(cs.get("timestamp_start", 0.0)), stage_timings)

    window_summaries = _compute_multi_window_summaries(frame_rows, eff_fps)
    event_dicts: List[Dict[str, Any]] = []
    for e in events:
        d = asdict(e)
        d["stageKey"] = _resolve_stage_for_time(e.apex_sec, stage_timings)
        event_dicts.append(d)

    # Bilateral optical-flow asymmetry % (focused on smile/brow stages when timings supplied)
    if stage_timings:
        sym_vals = [
            r["facial_asymmetry"]
            for r in frame_rows
            if _resolve_stage_for_time(r["timestamp_sec"], stage_timings) in ("stage3_smile", "stage4_brow")
        ]
    else:
        sym_vals = []
    if not sym_vals and len(np_asym) > 0:
        sym_vals = [float(x) for x in np_asym]
    bilateral_flow_asym_pct = round(float(np.percentile(sym_vals, 85)) * 100.0, 1) if sym_vals else 0.0

    # Downsample timeline sparkline series cleanly (max 160 points for smooth web chart)
    step_chart = max(1, len(frame_rows) // 160)
    chart_series = frame_rows[::step_chart]

    result: Dict[str, Any] = {
        "ok": True,
        "disclaimer": SCIENTIFIC_DISCLAIMER,
        "metadata": {
            "filename": filename,
            "durationSec": duration_sec,
            "nativeFps": round(native_fps, 2),
            "analyzedFps": round(eff_fps, 2),
            "framesAnalyzed": sampled_idx,
            "processingMs": round((time.perf_counter() - t0) * 1000.0, 1),
            "engine": "SOFP-OpticalFlow + MultiWindow Temporal Analyzer (Neutral Research Mode)",
            "tracks": [tr for tr in TRACK_NAMES if _is_track_allowed(tr, executed_modules)],
            "bilateralFlowAsymmetryPct": bilateral_flow_asym_pct,
        },
        "events": event_dicts,
        "crossModalSync": cross_sync,
        "temporalWindows": window_summaries,
        "timelineSeries": chart_series,
        "csvMatrix": _build_csv_matrix(frame_rows),
    }
    result["htmlReport"] = _build_html_report(result)
    return result
