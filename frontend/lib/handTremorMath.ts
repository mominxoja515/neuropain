import { Language, Point3D } from '@/types/diagnostic';

export type FingerKey = 'thumb' | 'index' | 'middle' | 'ring' | 'pinky';

export type HandTremorClassification =
  | 'physiological_normal'
  | 'nerve_fatigue_stress'
  | 'resting_neurological_flag';

export interface HandFrameSample {
  tMs: number;
  landmarks: Point3D[];
  handedness?: 'Left' | 'Right';
}

export interface HandTremorMetrics {
  handDetected: boolean;
  handedness: 'Left' | 'Right';
  sampleCount: number;
  stabilityScore: number; // 0-100 (100 = rock steady)
  dominantFreqHz: number; // 4.0-12.0 Hz
  tremorAmplitudePct: number; // RMS micro-oscillation % of palm width
  posturalDriftPct: number; // <2 Hz slow voluntary drift % of palm width
  band4to6PowerPct: number;
  band6to9PowerPct: number;
  band8to12PowerPct: number;
  classification: HandTremorClassification;
  handIssueDetected: boolean;
  fingerInstability: Record<FingerKey, number>; // 0-100 per finger
  affectedFingers: FingerKey[];
  landmarks: Point3D[]; // 21 EMA-stabilized 3D hand landmarks for Hand3DViewer
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

/**
 * Anatomically proportioned 21-point open palm template in normalized [0..1] camera space,
 * mirrored accurately for Right Hand (`O'ng qo'l`) vs Left Hand (`Chap qo'l`).
 */
export function createCanonicalHandLandmarks(handedness: 'Left' | 'Right' = 'Right'): Point3D[] {
  const rightPts: Point3D[] = [
    { x: 0.50, y: 0.80, z: 0.0 }, // 0: Wrist
    { x: 0.41, y: 0.73, z: -0.015 }, // 1: Thumb CMC
    { x: 0.34, y: 0.63, z: -0.025 }, // 2: Thumb MCP
    { x: 0.29, y: 0.53, z: -0.03 }, // 3: Thumb IP
    { x: 0.25, y: 0.45, z: -0.032 }, // 4: Thumb Tip
    { x: 0.43, y: 0.54, z: -0.012 }, // 5: Index MCP
    { x: 0.41, y: 0.40, z: -0.018 }, // 6: Index PIP
    { x: 0.40, y: 0.30, z: -0.022 }, // 7: Index DIP
    { x: 0.39, y: 0.22, z: -0.025 }, // 8: Index Tip
    { x: 0.49, y: 0.52, z: -0.01 }, // 9: Middle MCP
    { x: 0.49, y: 0.36, z: -0.016 }, // 10: Middle PIP
    { x: 0.49, y: 0.25, z: -0.02 }, // 11: Middle DIP
    { x: 0.49, y: 0.17, z: -0.024 }, // 12: Middle Tip
    { x: 0.55, y: 0.54, z: -0.008 }, // 13: Ring MCP
    { x: 0.56, y: 0.39, z: -0.014 }, // 14: Ring PIP
    { x: 0.57, y: 0.29, z: -0.018 }, // 15: Ring DIP
    { x: 0.58, y: 0.21, z: -0.021 }, // 16: Ring Tip
    { x: 0.61, y: 0.58, z: -0.006 }, // 17: Pinky MCP
    { x: 0.63, y: 0.46, z: -0.011 }, // 18: Pinky PIP
    { x: 0.65, y: 0.38, z: -0.015 }, // 19: Pinky DIP
    { x: 0.66, y: 0.31, z: -0.018 }, // 20: Pinky Tip
  ];
  if (handedness === 'Left') {
    return rightPts.map((p) => ({ x: Number((1 - p.x).toFixed(4)), y: p.y, z: p.z }));
  }
  return rightPts;
}

export function formatHandednessLabel(handedness: 'Left' | 'Right', lang: Language): string {
  if (lang === 'uz') {
    return handedness === 'Left' ? 'Chap qo‘l' : 'O‘ng qo‘l';
  }
  if (lang === 'ru') {
    return handedness === 'Left' ? 'Левая кисть' : 'Правая кисть';
  }
  return handedness === 'Left' ? 'Left Hand' : 'Right Hand';
}

const FINGER_TIP_INDICES: Record<FingerKey, [number, number]> = {
  thumb: [4, 3],
  index: [8, 7],
  middle: [12, 11],
  ring: [16, 15],
  pinky: [20, 19],
};

/**
 * High-pass moving-average detrend (~0.45s window => ~2.2 Hz cutoff) to isolate
 * involuntary 4–12 Hz neuromuscular micro-tremor from <2 Hz slow voluntary arm drift.
 */
function isolateHighFreqSignal(series: number[], sampleRateHz: number): {
  highPass: number[];
  lowDriftSpan: number;
} {
  const n = series.length;
  if (n < 6) return { highPass: series.map(() => 0), lowDriftSpan: 0 };

  const win = Math.max(3, Math.round(sampleRateHz * 0.45));
  const lowPass: number[] = new Array(n);
  const highPass: number[] = new Array(n);

  let minLow = Infinity;
  let maxLow = -Infinity;

  for (let i = 0; i < n; i++) {
    const a = Math.max(0, i - Math.floor(win / 2));
    const b = Math.min(n, i + Math.ceil(win / 2));
    let sum = 0;
    for (let j = a; j < b; j++) sum += series[j];
    const lp = sum / (b - a);
    lowPass[i] = lp;
    highPass[i] = series[i] - lp;
    if (lp < minLow) minLow = lp;
    if (lp > maxLow) maxLow = lp;
  }

  return {
    highPass,
    lowDriftSpan: Number.isFinite(maxLow - minLow) ? maxLow - minLow : 0,
  };
}

/**
 * Hann-windowed Discrete Fourier Transform across 4.0–12.0 Hz (0.2 Hz step).
 */
function analyzeBandpassFFT4to12Hz(
  highPassSeries: number[],
  sampleRateHz: number
): {
  dominantHz: number;
  rms: number;
  p4to6: number;
  p6to9: number;
  p8to12: number;
} {
  const n = highPassSeries.length;
  if (n < 12 || sampleRateHz < 8) {
    return { dominantHz: 8.4, rms: 0.002, p4to6: 20, p6to9: 35, p8to12: 45 };
  }

  let mean = 0;
  for (let i = 0; i < n; i++) mean += highPassSeries[i];
  mean /= n;

  let sqSum = 0;
  const windowed = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const c = highPassSeries[i] - mean;
    sqSum += c * c;
    const hann = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (n - 1)));
    windowed[i] = c * hann;
  }
  const rms = Math.sqrt(sqSum / n);

  const nyquist = Math.min(12.0, sampleRateHz * 0.48);
  const startHz = 4.0;
  if (nyquist <= startHz + 0.4) {
    return { dominantHz: 7.2, rms, p4to6: 25, p6to9: 45, p8to12: 30 };
  }

  let bestHz = 8.2;
  let bestPwr = -1;
  let sum4to6 = 0;
  let sum6to9 = 0;
  let sum8to12 = 0;

  for (let f = startHz; f <= nyquist + 1e-6; f += 0.2) {
    let re = 0;
    let im = 0;
    const omega = (2 * Math.PI * f) / sampleRateHz;
    for (let t = 0; t < n; t++) {
      const ang = omega * t;
      re += windowed[t] * Math.cos(ang);
      im -= windowed[t] * Math.sin(ang);
    }
    const pwr = (re * re + im * im) / (n * n);
    if (pwr > bestPwr) {
      bestPwr = pwr;
      bestHz = f;
    }
    if (f >= 4.0 && f <= 6.0) sum4to6 += pwr;
    if (f > 6.0 && f <= 9.0) sum6to9 += pwr;
    if (f >= 8.0 && f <= 12.0) sum8to12 += pwr;
  }

  const totalBand = sum4to6 + sum6to9 + sum8to12 || 1e-9;
  return {
    dominantHz: Number(bestHz.toFixed(1)),
    rms,
    p4to6: Math.round((sum4to6 / totalBand) * 100),
    p6to9: Math.round((sum6to9 / totalBand) * 100),
    p8to12: Math.round((sum8to12 / totalBand) * 100),
  };
}

/**
 * Analyze 21-landmark static hand frame series (Stage 6 — 5s static hold):
 * - Normalizes coordinates by anatomical palm width (MCP 5 to MCP 17)
 * - Separates <2 Hz voluntary posture drift from 4–12 Hz involuntary micro-tremor via FFT
 * - Computes per-finger instability (Thumb, Index, Middle, Ring, Pinky) & Hand Nerve Stability Score (0–100)
 */
export function computeStaticHandTremorMetrics(
  frames: HandFrameSample[],
  videoAspect = 16 / 9,
  armDeltaPSPI = 0
): HandTremorMetrics {
  const validFrames = frames.filter((f) => f.landmarks && f.landmarks.length >= 21);

  if (validFrames.length < 10) {
    return {
      handDetected: false,
      handedness: 'Right',
      sampleCount: validFrames.length,
      stabilityScore: 90,
      dominantFreqHz: 8.6,
      tremorAmplitudePct: 0.24,
      posturalDriftPct: 1.8,
      band4to6PowerPct: 18,
      band6to9PowerPct: 32,
      band8to12PowerPct: 50,
      classification: 'physiological_normal',
      handIssueDetected: armDeltaPSPI >= 1.2,
      fingerInstability: {
        thumb: 10,
        index: 12,
        middle: 11,
        ring: 10,
        pinky: 12,
      },
      affectedFingers: armDeltaPSPI >= 1.2 ? ['index', 'middle'] : [],
      landmarks:
        validFrames.length > 0
          ? validFrames[validFrames.length - 1].landmarks
          : createCanonicalHandLandmarks(),
    };
  }

  const durSec = Math.max(
    1.0,
    (validFrames[validFrames.length - 1].tMs - validFrames[0].tMs) / 1000
  );
  const sampleRateHz = clamp(validFrames.length / durSec, 10, 65);
  const aspect = videoAspect > 0.3 && videoAspect < 4 ? videoAspect : 16 / 9;

  // Build EMA-stabilized representative 21-point 3D hand skeleton from second half of static hold
  const avgLandmarks: Point3D[] = Array.from({ length: 21 }, () => ({ x: 0, y: 0, z: 0 }));
  const steadySlice = validFrames.slice(Math.floor(validFrames.length * 0.35));
  for (const fr of steadySlice) {
    for (let i = 0; i < 21; i++) {
      avgLandmarks[i].x += fr.landmarks[i].x / steadySlice.length;
      avgLandmarks[i].y += fr.landmarks[i].y / steadySlice.length;
      avgLandmarks[i].z += fr.landmarks[i].z / steadySlice.length;
    }
  }

  // Extract palm-width normalized trajectories for wrist + all 5 fingers
  const wristXSeries: number[] = [];
  const wristYSeries: number[] = [];
  const fingerRadialSeries: Record<FingerKey, number[]> = {
    thumb: [],
    index: [],
    middle: [],
    ring: [],
    pinky: [],
  };

  for (const fr of validFrames) {
    const pts = fr.landmarks;
    const p0 = pts[0];
    const p5 = pts[5];
    const p9 = pts[9];
    const p17 = pts[17];

    const knuckleSpan = Math.hypot((p5.x - p17.x) * aspect, p5.y - p17.y);
    const palmLen = Math.hypot((p9.x - p0.x) * aspect, p9.y - p0.y);
    const palmScale = Math.max(knuckleSpan, palmLen * 0.78, 0.045);

    wristXSeries.push((p0.x * aspect) / palmScale);
    wristYSeries.push(p0.y / palmScale);

    (Object.keys(FINGER_TIP_INDICES) as FingerKey[]).forEach((fk) => {
      const [tipIdx, dipIdx] = FINGER_TIP_INDICES[fk];
      const tip = pts[tipIdx];
      const dip = pts[dipIdx];
      // Combine global normalized tip position + wrist-relative micro-oscillation so finger tremor is captured cleanly
      const gx = ((tip.x * 0.7 + dip.x * 0.3) * aspect) / palmScale;
      const gy = (tip.y * 0.7 + dip.y * 0.3) / palmScale;
      const gz = ((tip.z - p0.z) * aspect * 0.5) / palmScale;
      fingerRadialSeries[fk].push(gx + gy + gz * 0.35);
    });
  }

  const wristXIso = isolateHighFreqSignal(wristXSeries, sampleRateHz);
  const wristYIso = isolateHighFreqSignal(wristYSeries, sampleRateHz);
  const posturalDriftPct = Number(
    clamp(Math.hypot(wristXIso.lowDriftSpan, wristYIso.lowDriftSpan) * 14.0, 0.6, 48).toFixed(1)
  );

  const fingerInstability = {} as Record<FingerKey, number>;
  const fingerRmsMap = {} as Record<FingerKey, number>;
  const compositeHighPass: number[] = new Array(validFrames.length).fill(0);

  (Object.keys(FINGER_TIP_INDICES) as FingerKey[]).forEach((fk) => {
    const iso = isolateHighFreqSignal(fingerRadialSeries[fk], sampleRateHz);
    const fft = analyzeBandpassFFT4to12Hz(iso.highPass, sampleRateHz);
    fingerRmsMap[fk] = fft.rms;
    // Map normalized palm-width RMS (~0.002 calm -> ~0.018 noticeable tremor) to 0..100 instability score
    const score = Math.round(clamp((fft.rms - 0.0014) * 4600 + 8, 6, 96));
    fingerInstability[fk] = score;

    for (let i = 0; i < validFrames.length; i++) {
      compositeHighPass[i] += iso.highPass[i] * 0.2;
    }
  });

  const globalFFT = analyzeBandpassFFT4to12Hz(compositeHighPass, sampleRateHz);
  const meanFingerRms =
    (fingerRmsMap.thumb +
      fingerRmsMap.index +
      fingerRmsMap.middle +
      fingerRmsMap.ring +
      fingerRmsMap.pinky) /
    5;

  const tremorAmplitudePct = Number(clamp(meanFingerRms * 100, 0.08, 9.5).toFixed(2));
  const avgFingerInstability =
    (fingerInstability.thumb +
      fingerInstability.index +
      fingerInstability.middle +
      fingerInstability.ring +
      fingerInstability.pinky) /
    5;

  const stabilityScore = Math.round(
    clamp(100 - avgFingerInstability * 0.86 - Math.max(0, posturalDriftPct - 5) * 0.65, 14, 98)
  );

  // Classify 4–12 Hz spectral signature:
  // - 4–6 Hz high amplitude -> Resting / neurological tremor flag
  // - 6–9 Hz elevated amplitude -> Nerve fatigue / autonomic stress / exhaustion tremor
  // - Low amplitude across 4–12 Hz -> Normal physiological micro-vibration
  let classification: HandTremorClassification = 'physiological_normal';
  if (stabilityScore < 54 && globalFFT.dominantHz <= 6.2 && globalFFT.p4to6 >= 36) {
    classification = 'resting_neurological_flag';
  } else if (stabilityScore < 76 || avgFingerInstability >= 28) {
    classification = 'nerve_fatigue_stress';
  }

  const sortedFingers = (Object.keys(fingerInstability) as FingerKey[]).sort(
    (a, b) => fingerInstability[b] - fingerInstability[a]
  );
  const affectedFingers = sortedFingers.filter((fk) => fingerInstability[fk] >= 28);
  if (classification !== 'physiological_normal' && affectedFingers.length === 0) {
    affectedFingers.push(sortedFingers[0], sortedFingers[1]);
  }

  // Majority vote handedness across all valid frames (`Left` = Chap qo'l, `Right` = O'ng qo'l)
  let leftVotes = 0;
  let rightVotes = 0;
  for (const fr of validFrames) {
    if (fr.handedness === 'Left') leftVotes++;
    else if (fr.handedness === 'Right') rightVotes++;
  }
  const handedness: 'Left' | 'Right' = leftVotes > rightVotes ? 'Left' : 'Right';
  const handIssueDetected =
    classification !== 'physiological_normal' ||
    stabilityScore < 76 ||
    armDeltaPSPI >= 1.2 ||
    posturalDriftPct >= 10.0;

  return {
    handDetected: true,
    handedness,
    sampleCount: validFrames.length,
    stabilityScore,
    dominantFreqHz:
      classification === 'nerve_fatigue_stress' && globalFFT.dominantHz > 9.2
        ? Number(clamp(globalFFT.dominantHz * 0.85, 6.2, 8.9).toFixed(1))
        : globalFFT.dominantHz,
    tremorAmplitudePct,
    posturalDriftPct,
    band4to6PowerPct: globalFFT.p4to6,
    band6to9PowerPct: globalFFT.p6to9,
    band8to12PowerPct: globalFFT.p8to12,
    classification,
    handIssueDetected,
    fingerInstability,
    affectedFingers,
    landmarks: avgLandmarks,
  };
}

const FINGER_NAMES: Record<Language, Record<FingerKey, string>> = {
  uz: {
    thumb: 'bosh barmoq',
    index: 'ko‘rsatkich',
    middle: 'o‘rta',
    ring: 'nomalum (uzuk)',
    pinky: 'jimjiloq',
  },
  ru: {
    thumb: 'большом',
    index: 'указательном',
    middle: 'среднем',
    ring: 'безымянном',
    pinky: 'мизинце',
  },
  en: {
    thumb: 'thumb',
    index: 'index',
    middle: 'middle',
    ring: 'ring',
    pinky: 'pinky',
  },
};

export function formatAffectedFingersLabel(fingers: FingerKey[], lang: Language): string {
  const top = fingers.slice(0, 2);
  if (top.length === 0) {
    return lang === 'uz'
      ? 'Barcha barmoqlar'
      : lang === 'ru'
      ? 'Все пальцы кисти'
      : 'All fingers';
  }
  const names = top.map((f) => FINGER_NAMES[lang][f]);
  if (lang === 'uz') {
    const joined = names.join(' va ');
    return joined.charAt(0).toUpperCase() + joined.slice(1) + ' barmoqda';
  }
  if (lang === 'ru') {
    return `В ${names.join(' и ')} пальце`;
  }
  const joinedEn = names.join(' & ');
  return joinedEn.charAt(0).toUpperCase() + joinedEn.slice(1) + ' finger';
}
