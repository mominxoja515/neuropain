'use client';

import * as THREE from 'three';

export type AvatarTextureSourceMode = 'atlas' | 'live' | 'blend';

export type AvatarDebugViewMode =
  | 'final'
  | 'albedo'
  | 'normals'
  | 'uv_checker'
  | 'depth'
  | 'eye_penetration'
  | 'silhouette';

export const AVATAR_DEBUG_VIEW_ORDER: readonly AvatarDebugViewMode[] = [
  'final',
  'albedo',
  'normals',
  'uv_checker',
  'depth',
  'eye_penetration',
  'silhouette',
];

export interface KeptFrameDebugEntry {
  poseId: string;
  yaw: number;
  pitch: number;
  sharpness: number;
  usedInBake: boolean;
}

export interface AvatarLayerToggles {
  shape: boolean;
  atlas: boolean;
  hair: boolean;
  extraShaders: boolean;
  eyePersonalization: boolean;
  mediapipe: boolean;
  wsPreview: boolean;
  backendDepth: boolean;
}

export interface EyeSocketProbeSnapshot {
  eyeballCenterZ: number;
  eyelidMarginPlaneZ: number;
  corneaApexZ: number;
  corneaProtrusionMm: number;
  maxPenetrationMm: number;
  penetratingVertCount: number;
  mmPerUnit: number;
}

export interface AvatarQualityMetrics {
  reprojectionL1: number;
  reprojectionSsim: number;
  silhouetteIoUFrontal: number;
  silhouetteIoUYaw30: number;
  silhouetteIoU: number;
  eyePenetrationMm: number;
  framesUsed: number;
  qualityScore: number;
  safetyNetFallback: boolean;
  safetyNetReason: string;
  atlasWarning: boolean;
}

export interface AvatarSolverMetrics {
  rawLandmarkErrMm: number;
  solvedLandmarkErrMm: number;
  solverMs: number;
  activeExtraChannels: Array<{ name: string; value: number; tag: 'approx' | 'direct' }>;
}

export interface AvatarLayerTimings {
  shapeMs: number;
  atlasMs: number;
  hairMs: number;
  mediapipeMs: number;
  wsPreviewMs: number;
  backendDepthMs: number;
  threeTotalMs: number;
  movingAvgFps: number;
}

export interface AvatarDebugState {
  debugViewMode: AvatarDebugViewMode;
  atlasPreviewUrl: string | null;
  heatmapPreviewUrl: string | null;
  keptFrames: KeptFrameDebugEntry[];
  framesUsedCount: number;
  uvCheckerEnabled: boolean;
  textureSourceMode: AvatarTextureSourceMode;
  layerToggles: AvatarLayerToggles;
  timings: AvatarLayerTimings;
  eyeProbeGeneric: EyeSocketProbeSnapshot | null;
  eyeProbePersonalized: EyeSocketProbeSnapshot | null;
  metrics: AvatarQualityMetrics;
  solverMetrics: AvatarSolverMetrics;
}

class AvatarDebugStore {
  public state: AvatarDebugState = {
    debugViewMode: 'final',
    atlasPreviewUrl: null,
    heatmapPreviewUrl: null,
    keptFrames: [],
    framesUsedCount: 0,
    uvCheckerEnabled: false,
    textureSourceMode: 'atlas',
    layerToggles: {
      shape: true,
      atlas: true,
      hair: true,
      extraShaders: true,
      eyePersonalization: true,
      mediapipe: true,
      wsPreview: true,
      backendDepth: false,
    },
    timings: {
      shapeMs: 0,
      atlasMs: 0,
      hairMs: 0,
      mediapipeMs: 0,
      wsPreviewMs: 0,
      backendDepthMs: 0,
      threeTotalMs: 0,
      movingAvgFps: 30,
    },
    eyeProbeGeneric: null,
    eyeProbePersonalized: null,
    metrics: {
      reprojectionL1: 0,
      reprojectionSsim: 1,
      silhouetteIoUFrontal: 0,
      silhouetteIoUYaw30: 0,
      silhouetteIoU: 0,
      eyePenetrationMm: 0,
      framesUsed: 0,
      qualityScore: 0,
      safetyNetFallback: false,
      safetyNetReason: '',
      atlasWarning: false,
    },
    solverMetrics: {
      rawLandmarkErrMm: 0,
      solvedLandmarkErrMm: 0,
      solverMs: 0,
      activeExtraChannels: [],
    },
  };

  private listeners = new Set<() => void>();

  public subscribe(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  private emit(): void {
    this.listeners.forEach((fn) => fn());
  }

  public setDebugViewMode(mode: AvatarDebugViewMode): void {
    this.state = {
      ...this.state,
      debugViewMode: mode,
      uvCheckerEnabled: mode === 'uv_checker',
    };
    this.emit();
  }

  public cycleDebugViewMode(): AvatarDebugViewMode {
    const idx = AVATAR_DEBUG_VIEW_ORDER.indexOf(this.state.debugViewMode);
    const next = AVATAR_DEBUG_VIEW_ORDER[(idx + 1) % AVATAR_DEBUG_VIEW_ORDER.length];
    this.setDebugViewMode(next);
    return next;
  }

  public setBakeDiagnostics(data: {
    atlasPreviewUrl: string | null;
    heatmapPreviewUrl: string | null;
    keptFrames: KeptFrameDebugEntry[];
    framesUsedCount: number;
  }): void {
    this.state = { ...this.state, ...data };
    this.emit();
  }

  public setEyeProbes(generic: EyeSocketProbeSnapshot | null, personalized: EyeSocketProbeSnapshot | null): void {
    const nextGen = generic ?? this.state.eyeProbeGeneric;
    const nextPen = (personalized ?? nextGen)?.maxPenetrationMm ?? 0;
    const sameGen = JSON.stringify(nextGen) === JSON.stringify(this.state.eyeProbeGeneric);
    const samePer = JSON.stringify(personalized) === JSON.stringify(this.state.eyeProbePersonalized);
    if (sameGen && samePer && this.state.metrics.eyePenetrationMm === nextPen) return;
    this.state = {
      ...this.state,
      eyeProbeGeneric: nextGen,
      eyeProbePersonalized: personalized,
      metrics: {
        ...this.state.metrics,
        eyePenetrationMm: nextPen,
      },
    };
    this.emit();
  }

  public setQualityMetrics(patch: Partial<AvatarQualityMetrics>): void {
    const cur = this.state.metrics;
    let changed = false;
    for (const k of Object.keys(patch) as Array<keyof AvatarQualityMetrics>) {
      if (cur[k] !== patch[k]) { changed = true; break; }
    }
    if (!changed) return;
    this.state = { ...this.state, metrics: { ...cur, ...patch } };
    this.emit();
  }

  public setSolverMetrics(patch: Partial<AvatarSolverMetrics>): void {
    this.state = { ...this.state, solverMetrics: { ...this.state.solverMetrics, ...patch } };
  }

  public setUvChecker(enabled: boolean): void {
    this.state = {
      ...this.state,
      uvCheckerEnabled: enabled,
      debugViewMode: enabled ? 'uv_checker' : this.state.debugViewMode === 'uv_checker' ? 'final' : this.state.debugViewMode,
    };
    this.emit();
  }

  public setTextureSourceMode(mode: AvatarTextureSourceMode): void {
    this.state = { ...this.state, textureSourceMode: mode };
    this.emit();
  }

  public toggleLayer(key: keyof AvatarLayerToggles): void {
    this.state = {
      ...this.state,
      layerToggles: { ...this.state.layerToggles, [key]: !this.state.layerToggles[key] },
    };
    this.emit();
  }

  public recordTiming(patch: Partial<AvatarLayerTimings>): void {
    const t = this.state.timings;
    for (const [k, v] of Object.entries(patch)) {
      if (typeof v !== 'number' || !Number.isFinite(v)) continue;
      const key = k as keyof AvatarLayerTimings;
      t[key] = key === 'movingAvgFps' ? v : t[key] === 0 ? v : t[key] * 0.85 + v * 0.15;
    }
  }
}

export const avatarDebugStore = new AvatarDebugStore();

/** Crisp labeled 512x512 UV checkerboard texture to visually verify flipY and UV island alignment. */
export function createUvCheckerboardTexture(): THREE.CanvasTexture {
  const S = 512;
  const c = document.createElement('canvas');
  c.width = S; c.height = S;
  const ctx = c.getContext('2d')!;
  const cells = 16;
  const step = S / cells;
  for (let y = 0; y < cells; y++) {
    for (let x = 0; x < cells; x++) {
      const dark = (x + y) % 2 === 0;
      const hue = Math.round(((x + y * 0.5) / (cells * 1.5)) * 280);
      ctx.fillStyle = dark ? `hsl(${hue}, 45%, 28%)` : `hsl(${hue}, 55%, 78%)`;
      ctx.fillRect(x * step, y * step, step, step);
    }
  }
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 3;
  ctx.strokeRect(2, 2, S - 4, S - 4);
  ctx.fillStyle = '#000000';
  ctx.font = 'bold 24px monospace';
  ctx.fillText('V=0 TOP (TL)', 16, 36);
  ctx.fillText('U=1 (TR)', S - 140, 36);
  ctx.fillText('V=1 BOT (BL)', 16, S - 18);
  ctx.fillText('U=1 V=1 (BR)', S - 180, S - 18);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.flipY = false; // glTF standard: v=0 top of image!
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  return tex;
}
