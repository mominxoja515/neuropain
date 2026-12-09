'use client';

import {
  MetricEnvelope,
  MetricQualityFlag,
  MetricSource,
  SHARED_FACE_REGIONS,
  validateMetricEnvelope,
} from '@/lib/faceRegionsGenerated';
import type { Point3D } from '@/types/diagnostic';
import { perfProfiler } from '@/lib/perfProfiler';

const BACKEND_HTTP_URL = process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:8000';
const BASELINE_STORAGE_KEY = 'neuropain_active_baseline_id';

function getBackendWsUrl(path: string): string {
  try {
    const u = new URL(BACKEND_HTTP_URL);
    u.protocol = u.protocol === 'https:' ? 'wss:' : 'ws:';
    u.pathname = path;
    u.search = '';
    return u.toString();
  } catch {
    return `ws://localhost:8000${path}`;
  }
}

export interface CameraControlStatus {
  v4l2Active: boolean;
  shmOpen: boolean;
  shmPath: string;
  device: string;
  pixelFormat: string;
  actualFps: number;
  meanLuma?: number;
  lowLightBoost?: boolean;
  awbLocked: boolean;
  aeLocked: boolean;
  gainLocked: boolean;
  wbDrift: boolean;
  aeDrift: boolean;
  colorFidelity: 'raw_v4l2' | 'raw_browser_roi' | 'compressed_jpeg' | 'browser_fallback' | 'unknown';
}

export interface RawBrowserRegionStat {
  region: string;
  r: number;
  g: number;
  b: number;
  specularRatio: number;
  pixelCount: number;
}

export interface LiveCppVitalsPayload {
  bpm: number | null;
  bpmConfidence: number;
  pspi: number;
  rawPspi: number;
  alertnessPct: number;
  rppgSamples: number;
  source: MetricSource;
  timestampMs: number;
  colorFidelity: string;
  baselineProfileId: string | null;
  calibrationActive: boolean;
  calibrationElapsedSec?: number;
  calibrationTargetSec?: number;
  calibrationSamples?: number;
  qualityFlags: MetricQualityFlag[];
  metrics: MetricEnvelope[];
  validSchemaCount: number;
  invalidSchemaCount: number;
}

export interface CalibrationStatusResponse {
  ok: boolean;
  active: boolean;
  profile_id: string | null;
  active_baseline_id: string | null;
  elapsed_sec: number;
  target_sec: number;
  progress_pct: number;
  sample_count: number;
  ready_to_finish: boolean;
}

export interface CalibrationProfileSummary {
  profile_id: string;
  created_at: string;
  updated_at: string;
  duration_sec: number;
  sample_count: number;
  resting_bpm: number | null;
  resting_bpm_confidence: number;
}

/**
 * Fetch native C++ `camera_node` V4L2 + POSIX SHM status (`GET /api/camera/status`).
 */
export async function fetchNativeCameraStatus(): Promise<CameraControlStatus | null> {
  try {
    const ctrl = new AbortController();
    const timer = window.setTimeout(() => ctrl.abort(), 1400);
    const res = await fetch(`${BACKEND_HTTP_URL}/api/camera/status`, {
      cache: 'no-store',
      signal: ctrl.signal,
    });
    window.clearTimeout(timer);
    if (!res.ok) return null;
    const data = await res.json();
    if (!data?.ok) return null;
    return {
      v4l2Active: Boolean(data.v4l2Active),
      shmOpen: Boolean(data.shmOpen),
      shmPath: String(data.shmPath || '/dev/shm/neuropain_cam_frame'),
      device: String(data.device || '/dev/video0'),
      pixelFormat: String(data.pixelFormat || 'none'),
      actualFps: Number(data.actualFps ?? 0),
      meanLuma: typeof data.meanLuma === 'number' ? data.meanLuma : undefined,
      lowLightBoost: Boolean(data.lowLightBoost),
      awbLocked: Boolean(data.awbLocked),
      aeLocked: Boolean(data.aeLocked),
      gainLocked: Boolean(data.gainLocked),
      wbDrift: Boolean(data.wbDrift),
      aeDrift: Boolean(data.aeDrift),
      colorFidelity: data.colorFidelity || 'unknown',
    };
  } catch {
    return null;
  }
}

export interface NativeV4L2PreviewHandle {
  stream: MediaStream;
  canvas: HTMLCanvasElement;
  getFrameSeq: () => number;
  attachDisplayCanvas: (displayCanvas: HTMLCanvasElement | null) => void;
  stop: () => void;
}

/**
 * Connect to C++ `camera_node`'s `/ws/v4l2-preview` zero-copy MJPG binary stream.
 * Renders incoming frames directly via `createImageBitmap()` inside `requestAnimationFrame`
 * onto both the backing canvas (for MediaPipe & 3D texture) and the visible display `<canvas>`
 * with ZERO React `setState` per frame and single-slot stale-frame dropping (45-60 FPS!).
 */
export function connectNativeV4L2Preview(
  width = 640,
  height = 480
): NativeV4L2PreviewHandle | null {
  if (typeof document === 'undefined' || typeof WebSocket === 'undefined') return null;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { alpha: false, desynchronized: true });
  if (!ctx || typeof canvas.captureStream !== 'function') return null;

  const stream = canvas.captureStream(30);
  let closed = false;
  let decoding = false;
  let pendingBlob: Blob | null = null;
  let latestBitmap: ImageBitmap | null = null;
  let displayCanvas: HTMLCanvasElement | null = null;
  let displayCtx: CanvasRenderingContext2D | null = null;
  let frameSeq = 0;
  let rafId = 0;
  let ws: WebSocket | null = null;
  let reconnectTimer: number | null = null;

  const paintLoop = () => {
    if (closed) return;
    const bmp = latestBitmap;
    if (bmp) {
      const tDraw0 = performance.now();
      latestBitmap = null;
      if (canvas.width !== bmp.width || canvas.height !== bmp.height) {
        canvas.width = bmp.width;
        canvas.height = bmp.height;
      }
      ctx.drawImage(bmp, 0, 0, canvas.width, canvas.height);

      if (displayCanvas && displayCtx) {
        if (displayCanvas.width !== bmp.width || displayCanvas.height !== bmp.height) {
          displayCanvas.width = bmp.width;
          displayCanvas.height = bmp.height;
        }
        displayCtx.drawImage(bmp, 0, 0, displayCanvas.width, displayCanvas.height);
      }
      frameSeq += 1;
      bmp.close();
      perfProfiler.recordStage('cameraCapture', performance.now() - tDraw0);
    }
    rafId = window.requestAnimationFrame(paintLoop);
  };
  rafId = window.requestAnimationFrame(paintLoop);

  const decodeLatest = (blob: Blob) => {
    decoding = true;
    const tDec0 = performance.now();
    createImageBitmap(blob)
      .then((bmp) => {
        perfProfiler.recordStage('wsPreviewDecode', performance.now() - tDec0);
        if (closed) {
          bmp.close();
          return;
        }
        // Single-slot latest-frame atomic swap: drop any older unpainted bitmap immediately!
        if (latestBitmap) {
          latestBitmap.close();
          perfProfiler.recordWsPreviewDrop();
        }
        latestBitmap = bmp;
      })
      .catch(() => {})
      .finally(() => {
        decoding = false;
        if (!closed && pendingBlob) {
          const next = pendingBlob;
          pendingBlob = null;
          decodeLatest(next);
        }
      });
  };

  const openWs = () => {
    if (closed) return;
    try {
      const sock = new WebSocket(getBackendWsUrl('/ws/v4l2-preview'));
      sock.binaryType = 'blob';
      ws = sock;
      sock.onmessage = (ev) => {
        if (closed || !(ev.data instanceof Blob)) return;
        if (decoding) {
          // Single-slot latest-frame drop: keep strictly the newest incoming MJPG packet
          if (pendingBlob) perfProfiler.recordWsPreviewDrop();
          pendingBlob = ev.data;
          return;
        }
        decodeLatest(ev.data);
      };
      sock.onclose = () => {
        if (!closed && reconnectTimer === null) {
          reconnectTimer = window.setTimeout(() => {
            reconnectTimer = null;
            openWs();
          }, 1500);
        }
      };
      sock.onerror = () => {};
    } catch {}
  };

  openWs();

  return {
    stream,
    canvas,
    getFrameSeq: () => frameSeq,
    attachDisplayCanvas: (el) => {
      displayCanvas = el;
      displayCtx = el ? el.getContext('2d', { alpha: false, desynchronized: true }) : null;
    },
    stop: () => {
      closed = true;
      if (rafId) window.cancelAnimationFrame(rafId);
      if (latestBitmap) {
        latestBitmap.close();
        latestBitmap = null;
      }
      pendingBlob = null;
      if (reconnectTimer !== null) {
        window.clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
      try {
        ws?.close();
      } catch {}
      stream.getTracks().forEach((tr) => tr.stop());
    },
  };
}

/**
 * P0-3: Attempt to lock browser webcam Auto White Balance and Auto Exposure after a 2.5 s settle period
 * via `MediaTrackConstraints` where supported by the browser/camera driver.
 */
export async function lockBrowserCameraControls(
  stream: MediaStream | null
): Promise<{ awbLocked: boolean; aeLocked: boolean; gainLocked: boolean }> {
  const result = { awbLocked: false, aeLocked: false, gainLocked: false };
  if (!stream) return result;
  const track = stream.getVideoTracks()[0];
  if (!track || typeof track.applyConstraints !== 'function') return result;

  try {
    const caps = (typeof track.getCapabilities === 'function' ? track.getCapabilities() : {}) as Record<
      string,
      unknown
    >;
    const advanced: Record<string, unknown> = {};

    const wbModes = Array.isArray(caps.whiteBalanceMode) ? (caps.whiteBalanceMode as string[]) : [];
    if (wbModes.includes('manual')) {
      advanced.whiteBalanceMode = 'manual';
    }
    const expModes = Array.isArray(caps.exposureMode) ? (caps.exposureMode as string[]) : [];
    if (expModes.includes('manual')) {
      advanced.exposureMode = 'manual';
    }

    if (Object.keys(advanced).length > 0) {
      await track.applyConstraints({ advanced: [advanced as MediaTrackConstraintSet] });
      const settings = (typeof track.getSettings === 'function' ? track.getSettings() : {}) as Record<
        string,
        unknown
      >;
      result.awbLocked = settings.whiteBalanceMode === 'manual';
      result.aeLocked = settings.exposureMode === 'manual';
    }
  } catch {
    // Graceful fallback: drift detector will raise quality flags if AWB/AE drifts
  }
  return result;
}

/**
 * P0-3: Background corner gray/chroma patch drift detector for browser-camera fallback mode.
 */
export class BrowserBackgroundDriftTracker {
  private settled = false;
  private startMs = 0;
  private accumCount = 0;
  private baseR = 0;
  private baseG = 0;
  private baseB = 0;
  private baselineReady = false;

  public reset(): void {
    this.settled = false;
    this.startMs = 0;
    this.accumCount = 0;
    this.baseR = 0;
    this.baseG = 0;
    this.baseB = 0;
    this.baselineReady = false;
  }

  public update(
    imgData: ImageData | null,
    nowMs: number
  ): { wbDrift: boolean; aeDrift: boolean } {
    if (!imgData || imgData.width < 32 || imgData.height < 32) {
      return { wbDrift: false, aeDrift: false };
    }
    if (this.startMs === 0) this.startMs = nowMs;
    if (!this.settled && nowMs - this.startMs >= 2500) {
      this.settled = true;
    }
    if (!this.settled) return { wbDrift: false, aeDrift: false };

    const { width, height, data } = imgData;
    const pw = Math.max(6, Math.floor(width / 10));
    const ph = Math.max(6, Math.floor(height / 10));
    let sr = 0;
    let sg = 0;
    let sb = 0;
    let cnt = 0;

    for (let corner = 0; corner < 2; corner++) {
      const x0 = corner === 0 ? 2 : Math.max(2, width - pw - 2);
      const x1 = Math.min(width - 1, x0 + pw);
      const y0 = 2;
      const y1 = Math.min(height - 1, y0 + ph);
      for (let y = y0; y < y1; y += 2) {
        for (let x = x0; x < x1; x += 2) {
          const o = (y * width + x) * 4;
          sr += data[o];
          sg += data[o + 1];
          sb += data[o + 2];
          cnt++;
        }
      }
    }
    if (cnt === 0) return { wbDrift: false, aeDrift: false };
    const r = sr / cnt;
    const g = sg / cnt;
    const b = sb / cnt;

    if (!this.baselineReady) {
      this.baseR += r;
      this.baseG += g;
      this.baseB += b;
      this.accumCount++;
      if (this.accumCount >= 10) {
        this.baseR /= this.accumCount;
        this.baseG /= this.accumCount;
        this.baseB /= this.accumCount;
        this.baselineReady = true;
      }
      return { wbDrift: false, aeDrift: false };
    }

    const baseLuma = Math.max(15, 0.2126 * this.baseR + 0.7152 * this.baseG + 0.0722 * this.baseB);
    const curLuma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const aeDrift = Math.abs(curLuma - baseLuma) / baseLuma > 0.085;

    const baseRg = this.baseR / Math.max(12, this.baseG);
    const baseBg = this.baseB / Math.max(12, this.baseG);
    const curRg = r / Math.max(12, g);
    const curBg = b / Math.max(12, g);
    const wbDrift = Math.abs(curRg - baseRg) > 0.055 || Math.abs(curBg - baseBg) > 0.055;
    return { wbDrift, aeDrift };
  }
}

/**
 * P0-2 / P0-5: Extract uncompressed per-region RGB means directly from raw `<video>` ImageData
 * (NEVER from JPEG or CleanFaceTextureBaker!). Used ONLY when native V4L2 is unavailable.
 */
export function extractRawRegionRgbStats(
  imgData: ImageData | null,
  landmarks: Point3D[]
): RawBrowserRegionStat[] {
  if (!imgData || landmarks.length < 468) return [];
  const { width, height, data } = imgData;
  const faceH = Math.max(0.12, Math.abs(landmarks[152].y - landmarks[10].y));
  const out: RawBrowserRegionStat[] = [];

  for (const spec of SHARED_FACE_REGIONS) {
    let minX = 1;
    let maxX = 0;
    let minY = 1;
    let maxY = 0;
    for (const idx of spec.landmarks) {
      const p = landmarks[idx];
      if (!p) continue;
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    if (spec.offsetBelowChinRatio > 0) {
      const shift = faceH * spec.offsetBelowChinRatio;
      minY = Math.min(0.96, maxY + shift * 0.25);
      maxY = Math.min(0.99, minY + shift * 0.9);
    }
    const x0 = Math.max(0, Math.min(width - 1, Math.floor(minX * width)));
    const x1 = Math.max(x0 + 1, Math.min(width, Math.ceil(maxX * width)));
    const y0 = Math.max(0, Math.min(height - 1, Math.floor(minY * height)));
    const y1 = Math.max(y0 + 1, Math.min(height, Math.ceil(maxY * height)));

    let sr = 0;
    let sg = 0;
    let sb = 0;
    let total = 0;
    let specPx = 0;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const o = (y * width + x) * 4;
        const r = data[o];
        const g = data[o + 1];
        const b = data[o + 2];
        total++;
        const mx = Math.max(r, g, b);
        const mn = Math.min(r, g, b);
        if (mx >= 244 && mx - mn < 28) {
          specPx++;
          continue;
        }
        sr += r;
        sg += g;
        sb += b;
      }
    }
    const usable = Math.max(0, total - specPx);
    if (usable > 0) {
      out.push({
        region: spec.id,
        r: Math.round((sr / usable) * 100) / 100,
        g: Math.round((sg / usable) * 100) / 100,
        b: Math.round((sb / usable) * 100) / 100,
        specularRatio: total > 0 ? Math.round((specPx / total) * 1000) / 1000 : 0,
        pixelCount: usable,
      });
    }
  }
  return out;
}

/**
 * Validate and normalize an incoming `/telemetry/vitals` payload from C++ `biometrics_telemetry_node`.
 */
export function parseAndValidateCppVitals(raw: Record<string, unknown>): LiveCppVitalsPayload {
  const rawMetrics = Array.isArray(raw.metrics) ? raw.metrics : [];
  const validMetrics: MetricEnvelope[] = [];
  let invalidCount = 0;
  for (const item of rawMetrics) {
    if (validateMetricEnvelope(item).ok) {
      validMetrics.push(item as MetricEnvelope);
    } else {
      invalidCount++;
    }
  }
  return {
    bpm: typeof raw.bpm === 'number' && Number.isFinite(raw.bpm) ? raw.bpm : null,
    bpmConfidence: Number(raw.bpmConfidence ?? 0),
    pspi: Number(raw.pspi ?? 0),
    rawPspi: Number(raw.rawPspi ?? 0),
    alertnessPct: Number(raw.alertnessPct ?? 92),
    rppgSamples: Number(raw.rppgSamples ?? 0),
    source: raw.source === 'offline_fallback' ? 'offline_fallback' : 'cpp20_engine',
    timestampMs: Number(raw.timestampMs ?? 0),
    colorFidelity: String(raw.colorFidelity || 'unknown'),
    baselineProfileId: typeof raw.baselineProfileId === 'string' ? raw.baselineProfileId : null,
    calibrationActive: Boolean(raw.calibrationActive),
    calibrationElapsedSec:
      typeof raw.calibrationElapsedSec === 'number' ? raw.calibrationElapsedSec : undefined,
    calibrationTargetSec:
      typeof raw.calibrationTargetSec === 'number' ? raw.calibrationTargetSec : undefined,
    calibrationSamples:
      typeof raw.calibrationSamples === 'number' ? raw.calibrationSamples : undefined,
    qualityFlags: Array.isArray(raw.qualityFlags)
      ? (raw.qualityFlags as MetricQualityFlag[])
      : [],
    metrics: validMetrics,
    validSchemaCount: validMetrics.length,
    invalidSchemaCount: invalidCount,
  };
}

// --- P0-4: 60-Second Anonymous Calibration REST Helpers ---

export function getSavedBaselineProfileId(): string | null {
  if (typeof window === 'undefined') return null;
  try {
    return window.localStorage.getItem(BASELINE_STORAGE_KEY);
  } catch {
    return null;
  }
}

export function setSavedBaselineProfileId(profileId: string | null): void {
  if (typeof window === 'undefined') return;
  try {
    if (profileId) window.localStorage.setItem(BASELINE_STORAGE_KEY, profileId);
    else window.localStorage.removeItem(BASELINE_STORAGE_KEY);
  } catch {}
}

export async function startCalibration60s(
  consent = true,
  durationSec = 60
): Promise<{ ok: boolean; profile_id?: string; error?: string }> {
  try {
    const res = await fetch(`${BACKEND_HTTP_URL}/api/calibration/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ consent, duration_sec: durationSec }),
    });
    return await res.json();
  } catch (e: any) {
    return { ok: false, error: e?.message || 'Engine unreachable' };
  }
}

export async function fetchCalibrationStatus(): Promise<CalibrationStatusResponse | null> {
  try {
    const res = await fetch(`${BACKEND_HTTP_URL}/api/calibration/status`, { cache: 'no-store' });
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  }
}

export async function finishCalibration60s(
  force = false
): Promise<{ ok: boolean; profile_id?: string; error?: string }> {
  try {
    const res = await fetch(`${BACKEND_HTTP_URL}/api/calibration/finish`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ force }),
    });
    const data = await res.json();
    if (data?.ok && data.profile_id) {
      setSavedBaselineProfileId(String(data.profile_id));
    }
    return data;
  } catch (e: any) {
    return { ok: false, error: e?.message || 'Engine unreachable' };
  }
}

export async function activateCalibrationProfile(
  profileId: string
): Promise<{ ok: boolean; profile_id?: string; error?: string }> {
  try {
    const res = await fetch(`${BACKEND_HTTP_URL}/api/calibration/activate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ profile_id: profileId }),
    });
    const data = await res.json();
    if (data?.ok) setSavedBaselineProfileId(profileId);
    return data;
  } catch (e: any) {
    return { ok: false, error: e?.message || 'Engine unreachable' };
  }
}

export async function listCalibrationProfiles(): Promise<CalibrationProfileSummary[]> {
  try {
    const res = await fetch(`${BACKEND_HTTP_URL}/api/calibration/profiles`, { cache: 'no-store' });
    if (!res.ok) return [];
    const data = await res.json();
    return Array.isArray(data?.profiles) ? data.profiles : [];
  } catch {
    return [];
  }
}
