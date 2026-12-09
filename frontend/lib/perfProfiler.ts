'use client';

export type QualityTier = 'Q3_ULTRA' | 'Q2_HIGH' | 'Q1_MED' | 'Q0_LOW';

export interface StageMetric {
  emaMs: number;
  maxMs: number;
  fps: number;
  countWindow: number;
  lastStampMs: number;
}

export interface ThreeRendererStats {
  calls: number;
  triangles: number;
  geometries: number;
  textures: number;
  pixelRatio: number;
  headMode: 'arkit_glb' | 'legacy_mesh';
}

export interface BackendNodeStats {
  visionCCoreMs: number;
  depthAiMs: number;
  biometricsMs: number;
  cameraNodeFps: number;
  wsPreviewDropped: number;
}

export interface PerfSnapshot {
  cameraCapture: StageMetric;
  wsPreviewDecode: StageMetric;
  mediapipeFace: StageMetric;
  mediapipeHand: StageMetric;
  threeRender: StageMetric;
  threeInfo: ThreeRendererStats;
  backend: BackendNodeStats;
  qualityTier: QualityTier;
  updatedAtMs: number;
}

function makeStage(): StageMetric {
  return { emaMs: 0, maxMs: 0, fps: 0, countWindow: 0, lastStampMs: 0 };
}

class NeuroPainPerfProfiler {
  private stages = {
    cameraCapture: makeStage(),
    wsPreviewDecode: makeStage(),
    mediapipeFace: makeStage(),
    mediapipeHand: makeStage(),
    threeRender: makeStage(),
  };

  private threeInfo: ThreeRendererStats = {
    calls: 0,
    triangles: 0,
    geometries: 0,
    textures: 0,
    pixelRatio: 1,
    headMode: 'legacy_mesh',
  };

  private backend: BackendNodeStats = {
    visionCCoreMs: 0,
    depthAiMs: 0,
    biometricsMs: 0,
    cameraNodeFps: 0,
    wsPreviewDropped: 0,
  };

  private qualityTier: QualityTier = 'Q3_ULTRA';
  private windowStartMs = 0;
  private lastConsoleMs = 0;
  private timerStarted = false;

  public ensureConsoleSummaryLoop(): void {
    if (this.timerStarted || typeof window === 'undefined') return;
    this.timerStarted = true;
    this.windowStartMs = performance.now();
    this.lastConsoleMs = this.windowStartMs;

    window.setInterval(() => {
      const now = performance.now();
      this.flushWindowFps(now);
      if (now - this.lastConsoleMs >= 4900) {
        this.lastConsoleMs = now;
        const s = this.getSnapshot();
        // Compact 5-second console telemetry summary for bottleneck confirmation
        console.info(
          `[NeuroPain PERF 5s] tier=${s.qualityTier} mode=${s.threeInfo.headMode} | ` +
            `cam=${s.cameraCapture.fps.toFixed(1)}fps(${s.cameraCapture.emaMs.toFixed(1)}ms) ` +
            `wsDec=${s.wsPreviewDecode.fps.toFixed(1)}fps(${s.wsPreviewDecode.emaMs.toFixed(1)}ms,drop=${s.backend.wsPreviewDropped}) ` +
            `mpFace=${s.mediapipeFace.fps.toFixed(1)}fps(${s.mediapipeFace.emaMs.toFixed(1)}ms) ` +
            `mpHand=${s.mediapipeHand.fps.toFixed(1)}fps(${s.mediapipeHand.emaMs.toFixed(1)}ms) ` +
            `three=${s.threeRender.fps.toFixed(1)}fps(${s.threeRender.emaMs.toFixed(1)}ms,calls=${s.threeInfo.calls},tris=${s.threeInfo.triangles},dpr=${s.threeInfo.pixelRatio.toFixed(2)}) | ` +
            `be(vis=${s.backend.visionCCoreMs.toFixed(1)}ms,dep=${s.backend.depthAiMs.toFixed(1)}ms,bio=${s.backend.biometricsMs.toFixed(1)}ms,v4l2=${s.backend.cameraNodeFps.toFixed(1)}fps)`
        );
      }
    }, 1000);
  }

  private flushWindowFps(nowMs: number): void {
    const dtSec = (nowMs - this.windowStartMs) / 1000;
    if (dtSec < 0.5) return;
    const keys = Object.keys(this.stages) as Array<keyof typeof this.stages>;
    for (const k of keys) {
      const st = this.stages[k];
      st.fps = st.countWindow / dtSec;
      st.countWindow = 0;
      if (nowMs - st.lastStampMs > 1800) {
        st.emaMs *= 0.5;
        st.maxMs *= 0.5;
      }
    }
    this.windowStartMs = nowMs;
  }

  public recordStage(stage: keyof typeof this.stages, durationMs: number): void {
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    if (!this.timerStarted && typeof window !== 'undefined') {
      this.ensureConsoleSummaryLoop();
    }
    const st = this.stages[stage];
    const safeMs = Number.isFinite(durationMs) && durationMs >= 0 ? durationMs : 0;
    st.emaMs = st.emaMs === 0 ? safeMs : st.emaMs * 0.85 + safeMs * 0.15;
    if (safeMs > st.maxMs) st.maxMs = safeMs;
    st.countWindow += 1;
    st.lastStampMs = now;
  }

  public recordWsPreviewDrop(): void {
    this.backend.wsPreviewDropped += 1;
  }

  public recordThreeInfo(info: Partial<ThreeRendererStats>): void {
    Object.assign(this.threeInfo, info);
  }

  public recordBackendTiming(update: Partial<BackendNodeStats>): void {
    if (typeof update.visionCCoreMs === 'number' && Number.isFinite(update.visionCCoreMs)) {
      this.backend.visionCCoreMs =
        this.backend.visionCCoreMs === 0
          ? update.visionCCoreMs
          : this.backend.visionCCoreMs * 0.8 + update.visionCCoreMs * 0.2;
    }
    if (typeof update.depthAiMs === 'number' && Number.isFinite(update.depthAiMs)) {
      this.backend.depthAiMs =
        this.backend.depthAiMs === 0
          ? update.depthAiMs
          : this.backend.depthAiMs * 0.8 + update.depthAiMs * 0.2;
    }
    if (typeof update.biometricsMs === 'number' && Number.isFinite(update.biometricsMs)) {
      this.backend.biometricsMs =
        this.backend.biometricsMs === 0
          ? update.biometricsMs
          : this.backend.biometricsMs * 0.8 + update.biometricsMs * 0.2;
    }
    if (typeof update.cameraNodeFps === 'number' && Number.isFinite(update.cameraNodeFps)) {
      this.backend.cameraNodeFps = update.cameraNodeFps;
    }
  }

  public setQualityTier(tier: QualityTier): void {
    this.qualityTier = tier;
  }

  public getQualityTier(): QualityTier {
    return this.qualityTier;
  }

  public getSnapshot(): PerfSnapshot {
    return {
      cameraCapture: { ...this.stages.cameraCapture },
      wsPreviewDecode: { ...this.stages.wsPreviewDecode },
      mediapipeFace: { ...this.stages.mediapipeFace },
      mediapipeHand: { ...this.stages.mediapipeHand },
      threeRender: { ...this.stages.threeRender },
      threeInfo: { ...this.threeInfo },
      backend: { ...this.backend },
      qualityTier: this.qualityTier,
      updatedAtMs: typeof performance !== 'undefined' ? performance.now() : Date.now(),
    };
  }
}

export const perfProfiler = new NeuroPainPerfProfiler();
