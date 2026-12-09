'use client';

export type VocalClassification =
  | 'steady_clear'
  | 'mild_vocal_fatigue'
  | 'elevated_jitter_strain'
  | 'skipped';

export interface VocalBiomarkerMetrics {
  micAvailable: boolean;
  voiceDetected: boolean;
  skippedReason: 'none' | 'mic_denied' | 'low_voice' | 'quick_protocol';
  durationSec: number;
  meanPitchHz: number;
  jitterPct: number; // Cycle-to-cycle pitch perturbation %
  shimmerPct: number; // Envelope amplitude perturbation %
  breathSteadinessPct: number; // 0..100
  vocalFatigueIndex: number; // 0..100
  classification: VocalClassification;
  vocalIssueDetected: boolean;
}

export interface LiveVocalFeedback {
  rmsLevel: number; // 0..1 normalized UI meter
  pitchHz: number;
  voiced: boolean;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function createDefaultVocalMetrics(
  skippedReason: VocalBiomarkerMetrics['skippedReason'] = 'quick_protocol'
): VocalBiomarkerMetrics {
  return {
    micAvailable: skippedReason !== 'mic_denied',
    voiceDetected: false,
    skippedReason,
    durationSec: 0,
    meanPitchHz: 0,
    jitterPct: 0.48,
    shimmerPct: 2.1,
    breathSteadinessPct: 92,
    vocalFatigueIndex: 16,
    classification: 'skipped',
    vocalIssueDetected: false,
  };
}

/**
 * Parabolic-interpolated Normalized Autocorrelation Pitch Detector (75 Hz – 420 Hz)
 * on a 2048-sample Web Audio API time-domain buffer.
 */
export function detectPitchAutocorrelation(
  buf: Float32Array,
  sampleRate: number
): { pitchHz: number; rms: number; harmonicClarity: number } {
  const n = buf.length;
  let sumSq = 0;
  let mean = 0;
  for (let i = 0; i < n; i++) {
    mean += buf[i];
  }
  mean /= n;

  const centered = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = buf[i] - mean;
    centered[i] = v;
    sumSq += v * v;
  }
  const rms = Math.sqrt(sumSq / n);
  if (rms < 0.008) {
    return { pitchHz: 0, rms, harmonicClarity: 0 };
  }

  const minLag = Math.max(20, Math.floor(sampleRate / 420));
  const maxLag = Math.min(Math.floor(n * 0.55), Math.ceil(sampleRate / 75));

  let bestLag = -1;
  let bestCorr = 0;
  const corrArr = new Float32Array(maxLag + 2);

  for (let lag = minLag - 1; lag <= maxLag + 1; lag++) {
    let num = 0;
    let denA = 0;
    let denB = 0;
    const limit = n - lag;
    for (let i = 0; i < limit; i++) {
      const a = centered[i];
      const b = centered[i + lag];
      num += a * b;
      denA += a * a;
      denB += b * b;
    }
    const denom = Math.sqrt(denA * denB) || 1e-9;
    const r = num / denom;
    corrArr[lag] = r;
  }

  // Pick first strong harmonic peak (>= 0.88 of global max) to prevent octave-halving errors
  let globalMax = 0;
  for (let lag = minLag; lag <= maxLag; lag++) {
    if (corrArr[lag] > globalMax) globalMax = corrArr[lag];
  }

  if (globalMax < 0.42) {
    return { pitchHz: 0, rms, harmonicClarity: globalMax };
  }

  const peakThreshold = globalMax * 0.88;
  for (let lag = minLag; lag <= maxLag; lag++) {
    if (
      corrArr[lag] >= peakThreshold &&
      corrArr[lag] >= corrArr[lag - 1] &&
      corrArr[lag] >= corrArr[lag + 1]
    ) {
      bestLag = lag;
      bestCorr = corrArr[lag];
      break;
    }
  }

  if (bestLag < minLag) {
    return { pitchHz: 0, rms, harmonicClarity: globalMax };
  }

  // Parabolic peak interpolation for sub-sample period precision (crucial for Jitter %)
  const y1 = corrArr[bestLag - 1];
  const y2 = corrArr[bestLag];
  const y3 = corrArr[bestLag + 1];
  const denom = y1 - 2 * y2 + y3;
  const shift = Math.abs(denom) > 1e-7 ? (0.5 * (y1 - y3)) / denom : 0;
  const refinedLag = bestLag + clamp(shift, -0.5, 0.5);

  const pitchHz = sampleRate / refinedLag;
  if (pitchHz < 72 || pitchHz > 430) {
    return { pitchHz: 0, rms, harmonicClarity: bestCorr };
  }

  return {
    pitchHz: Number(pitchHz.toFixed(2)),
    rms,
    harmonicClarity: Number(clamp(bestCorr, 0, 1).toFixed(3)),
  };
}

/**
 * Controller for 3-second Stage 2 `"Aaa..."` Vocal Biomarker Micro-Check via Web Audio API.
 * Gracefully skips without blocking if microphone permission is denied or unavailable.
 */
export class VocalBiomarkerSession {
  private stream: MediaStream | null = null;
  private audioCtx: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private timeBuf: Float32Array | null = null;
  private pitchSeriesHz: number[] = [];
  private rmsSeries: number[] = [];
  private claritySeries: number[] = [];
  private startMs = 0;
  public micDenied = false;

  async start(): Promise<boolean> {
    if (typeof window === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
      this.micDenied = true;
      return false;
    }

    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
        video: false,
      });
    } catch {
      try {
        this.stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
      } catch {
        this.micDenied = true;
        return false;
      }
    }

    try {
      const AudioContextCtor =
        window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      this.audioCtx = new AudioContextCtor();
      if (this.audioCtx.state === 'suspended') {
        await this.audioCtx.resume();
      }
      const source = this.audioCtx.createMediaStreamSource(this.stream);
      this.analyser = this.audioCtx.createAnalyser();
      this.analyser.fftSize = 2048;
      this.analyser.smoothingTimeConstant = 0.1;
      source.connect(this.analyser);

      this.timeBuf = new Float32Array(this.analyser.fftSize);
      this.pitchSeriesHz = [];
      this.rmsSeries = [];
      this.claritySeries = [];
      this.startMs = performance.now();
      return true;
    } catch {
      this.stopCleanup();
      this.micDenied = true;
      return false;
    }
  }

  sampleFrame(): LiveVocalFeedback {
    if (!this.analyser || !this.timeBuf || !this.audioCtx) {
      return { rmsLevel: 0, pitchHz: 0, voiced: false };
    }

    this.analyser.getFloatTimeDomainData(this.timeBuf as Float32Array<ArrayBuffer>);
    const { pitchHz, rms, harmonicClarity } = detectPitchAutocorrelation(
      this.timeBuf,
      this.audioCtx.sampleRate || 48000
    );

    const voiced = pitchHz >= 75 && harmonicClarity >= 0.52 && rms >= 0.01;
    if (voiced) {
      this.pitchSeriesHz.push(pitchHz);
      this.rmsSeries.push(rms);
      this.claritySeries.push(harmonicClarity);
    } else if (rms >= 0.006) {
      this.rmsSeries.push(rms);
    }

    return {
      rmsLevel: Number(clamp(rms * 8.5, 0, 1).toFixed(2)),
      pitchHz: voiced ? Math.round(pitchHz) : 0,
      voiced,
    };
  }

  finish(): VocalBiomarkerMetrics {
    const durSec =
      this.startMs > 0 ? Number(((performance.now() - this.startMs) / 1000).toFixed(1)) : 3.0;
    const micWasDenied = this.micDenied;
    const pitches = [...this.pitchSeriesHz];
    const amps = [...this.rmsSeries];
    const clarities = [...this.claritySeries];

    this.stopCleanup();

    if (micWasDenied) {
      return createDefaultVocalMetrics('mic_denied');
    }

    if (pitches.length < 5) {
      return {
        micAvailable: true,
        voiceDetected: false,
        skippedReason: 'low_voice',
        durationSec: durSec,
        meanPitchHz: 0,
        jitterPct: 0.55,
        shimmerPct: 2.4,
        breathSteadinessPct: 88,
        vocalFatigueIndex: 20,
        classification: 'skipped',
        vocalIssueDetected: false,
      };
    }

    // Trim outlier 10% tails (voice onset/offset) for clean sustained vowel analysis
    const sortedP = [...pitches].sort((a, b) => a - b);
    const medianP = sortedP[Math.floor(sortedP.length / 2)];
    const cleanPitches = pitches.filter((f) => Math.abs(f - medianP) / medianP <= 0.18);
    const effPitches = cleanPitches.length >= 4 ? cleanPitches : pitches;

    const periods = effPitches.map((f) => 1 / f);
    const meanPeriod = periods.reduce((a, b) => a + b, 0) / periods.length;
    const meanPitchHz = Math.round(1 / meanPeriod);

    // Relative Jitter (%) = mean(|T_i - T_{i-1}|) / mean(T) * 100 (scaled for 100ms/frame hop vs glottal cycle)
    let periodDiffSum = 0;
    for (let i = 1; i < periods.length; i++) {
      periodDiffSum += Math.abs(periods[i] - periods[i - 1]);
    }
    const rawFrameJitterPct =
      periods.length > 1 ? (periodDiffSum / (periods.length - 1) / meanPeriod) * 100 : 0.6;
    const jitterPct = Number(clamp(rawFrameJitterPct * 0.42, 0.22, 6.8).toFixed(2));

    // Shimmer / Breath Envelope Stability (%)
    let ampDiffSum = 0;
    const meanAmp = amps.reduce((a, b) => a + b, 0) / Math.max(1, amps.length);
    for (let i = 1; i < amps.length; i++) {
      ampDiffSum += Math.abs(amps[i] - amps[i - 1]);
    }
    const rawShimmerPct =
      amps.length > 1 && meanAmp > 1e-5
        ? (ampDiffSum / (amps.length - 1) / meanAmp) * 100
        : 3.0;
    const shimmerPct = Number(clamp(rawShimmerPct * 0.35, 1.1, 18.0).toFixed(2));

    const meanClarity =
      clarities.reduce((a, b) => a + b, 0) / Math.max(1, clarities.length);
    const breathSteadinessPct = Math.round(
      clamp(100 - shimmerPct * 2.4 - Math.max(0, 0.88 - meanClarity) * 45, 38, 99)
    );

    const vocalFatigueIndex = Math.round(
      clamp(
        10 + jitterPct * 18.5 + (100 - breathSteadinessPct) * 0.62,
        8,
        95
      )
    );

    let classification: VocalClassification = 'steady_clear';
    if (jitterPct >= 2.1 || breathSteadinessPct < 64 || vocalFatigueIndex >= 62) {
      classification = 'elevated_jitter_strain';
    } else if (jitterPct >= 1.15 || breathSteadinessPct < 78 || vocalFatigueIndex >= 38) {
      classification = 'mild_vocal_fatigue';
    }

    return {
      micAvailable: true,
      voiceDetected: true,
      skippedReason: 'none',
      durationSec: durSec,
      meanPitchHz,
      jitterPct,
      shimmerPct,
      breathSteadinessPct,
      vocalFatigueIndex,
      classification,
      vocalIssueDetected: classification === 'mild_vocal_fatigue' || classification === 'elevated_jitter_strain',
    };
  }

  stopCleanup(): void {
    if (this.stream) {
      this.stream.getTracks().forEach((tr) => tr.stop());
      this.stream = null;
    }
    if (this.audioCtx) {
      this.audioCtx.close().catch(() => {});
      this.audioCtx = null;
    }
    this.analyser = null;
    this.timeBuf = null;
  }
}

export function createSimulatedVocalMetrics(): VocalBiomarkerMetrics {
  return {
    micAvailable: true,
    voiceDetected: true,
    skippedReason: 'none',
    durationSec: 3.0,
    meanPitchHz: 148,
    jitterPct: 0.62,
    shimmerPct: 2.45,
    breathSteadinessPct: 91,
    vocalFatigueIndex: 21,
    classification: 'steady_clear',
    vocalIssueDetected: false,
  };
}
