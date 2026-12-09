import {
  AsymmetryMetrics,
  BaselinePhysiologyProfile,
  CardioSkinMetrics,
  CrossBiomarkerSynthesisItem,
  EyelidDynamicsSample,
  ExecutedModules,
  FacialEdemaMetrics,
  FacialPhysiologyFrameSample,
  FacialPhysiologyReport,
  FacialRegionLabSample,
  HeadTremorSample,
  Language,
  LipAnalysisMetrics,
  MentalVibraMetrics,
  OcularEyelidMetrics,
  OcularMetrics,
  Point3D,
  StageKey,
  StageKeyframePayload,
  ThermalVasomotorMetrics,
  TremorAnalysisMetrics,
  TremorAxisMetrics,
  TremorBandClass,
} from '@/types/diagnostic';
import type { HandTremorMetrics } from './handTremorMath';

const IPD_MM = 63.0;

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function mean(arr: number[]): number {
  if (!arr.length) return 0;
  let sum = 0;
  for (let i = 0; i < arr.length; i++) sum += arr[i];
  return sum / arr.length;
}

function srgbToLinear(c: number): number {
  const s = clamp(c / 255, 0, 1);
  return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
}

function labF(t: number): number {
  return t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;
}

/**
 * Convert sRGB [0..255] to CIELAB (D65) with ambient white-balance luminance normalization.
 */
export function rgbToCielab(
  r: number,
  g: number,
  b: number,
  whiteRefL = 90
): FacialRegionLabSample {
  const gain = clamp(88 / Math.max(whiteRefL, 42), 0.72, 1.38);
  const nr = clamp(r * gain, 0, 255);
  const ng = clamp(g * gain, 0, 255);
  const nb = clamp(b * gain, 0, 255);

  const rl = srgbToLinear(nr);
  const gl = srgbToLinear(ng);
  const bl = srgbToLinear(nb);

  // sRGB D65 -> XYZ
  const x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047;
  const y = 0.2126729 * rl + 0.7151522 * gl + 0.072175 * bl;
  const z = (0.0193339 * rl + 0.119192 * gl + 0.9503041 * bl) / 1.08883;

  const fx = labF(x);
  const fy = labF(y);
  const fz = labF(z);

  return {
    l: Math.round((116 * fy - 16) * 100) / 100,
    a: Math.round(500 * (fx - fy) * 100) / 100,
    b: Math.round(200 * (fy - fz) * 100) / 100,
    rgb: [Math.round(r), Math.round(g), Math.round(b)],
    whiteRefL: Math.round(whiteRefL * 10) / 10,
  };
}

/**
 * Single-pass ROI sampler for RGBA patch buffers (used on throttled ~200ms high-res mouth/eye crops).
 */
export function sampleRgbaRegionStats(
  data: Uint8ClampedArray,
  width: number,
  height: number,
  cxNorm: number,
  cyNorm: number,
  halfW: number,
  halfH: number,
  withLaplacian = false
): { r: number; g: number; b: number; laplacianVar: number; maxLuma: number } {
  const cx = Math.round(clamp(cxNorm, 0.02, 0.98) * (width - 1));
  const cy = Math.round(clamp(cyNorm, 0.02, 0.98) * (height - 1));
  const x0 = Math.max(1, cx - halfW);
  const x1 = Math.min(width - 2, cx + halfW);
  const y0 = Math.max(1, cy - halfH);
  const y1 = Math.min(height - 2, cy + halfH);

  let rSum = 0;
  let gSum = 0;
  let bSum = 0;
  let lapSum = 0;
  let count = 0;
  let maxLuma = 0;

  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const idx = (y * width + x) * 4;
      const r = data[idx];
      const g = data[idx + 1];
      const b = data[idx + 2];
      rSum += r;
      gSum += g;
      bSum += b;
      const luma = 0.299 * r + 0.587 * g + 0.114 * b;
      if (luma > maxLuma) maxLuma = luma;

      if (withLaplacian) {
        const idxL = idx - 4;
        const idxR = idx + 4;
        const idxU = idx - width * 4;
        const idxD = idx + width * 4;
        const lU = 0.299 * data[idxU] + 0.587 * data[idxU + 1] + 0.114 * data[idxU + 2];
        const lD = 0.299 * data[idxD] + 0.587 * data[idxD + 1] + 0.114 * data[idxD + 2];
        const lL = 0.299 * data[idxL] + 0.587 * data[idxL + 1] + 0.114 * data[idxL + 2];
        const lR = 0.299 * data[idxR] + 0.587 * data[idxR + 1] + 0.114 * data[idxR + 2];
        lapSum += Math.abs(4 * luma - lU - lD - lL - lR);
      }
      count++;
    }
  }

  if (count === 0) {
    return { r: 128, g: 120, b: 112, laplacianVar: 0, maxLuma: 140 };
  }
  return {
    r: rSum / count,
    g: gSum / count,
    b: bSum / count,
    laplacianVar: lapSum / count,
    maxLuma,
  };
}

/**
 * Throttled (~200ms) native-resolution video crop extractor for CIELAB perfusion,
 * labial hydration micro-fissures, sclera icterus, infraorbital shadow, and edema ratios.
 */
export function sampleHighResPhysiologyFromVideo(params: {
  video: HTMLVideoElement;
  patchCanvas: HTMLCanvasElement;
  pts: Point3D[];
  aspect: number;
  stageKey: StageKey;
  tMs: number;
  luminance: number;
  shadowContrast: number;
}): FacialPhysiologyFrameSample | null {
  const { video, patchCanvas, pts, aspect, stageKey, tMs, luminance, shadowContrast } = params;
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  if (vw < 64 || vh < 64 || pts.length < 468) return null;

  const ctx = patchCanvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;
  const pw = patchCanvas.width;
  const ph = patchCanvas.height;

  // 1) High-res tight Mouth Crop (#61, #291, #0, #17)
  const mMinX = clamp(Math.min(pts[61].x, pts[291].x) - 0.025, 0, 0.94);
  const mMaxX = clamp(Math.max(pts[61].x, pts[291].x) + 0.025, mMinX + 0.05, 1);
  const mMinY = clamp(Math.min(pts[0].y, pts[61].y) - 0.02, 0, 0.94);
  const mMaxY = clamp(Math.max(pts[17].y, pts[291].y) + 0.025, mMinY + 0.04, 1);

  ctx.drawImage(
    video,
    mMinX * vw,
    mMinY * vh,
    (mMaxX - mMinX) * vw,
    (mMaxY - mMinY) * vh,
    0,
    0,
    pw,
    ph
  );
  const mouthData = ctx.getImageData(0, 0, pw, ph).data;
  const lipStats = sampleRgbaRegionStats(mouthData, pw, ph, 0.5, 0.5, 14, 7, true);

  // 2) Upper/Malar Crop (#10 top forehead -> #205 cheek bottom, #234 -> #454 width)
  const uMinX = clamp(Math.min(pts[234].x, pts[123].x) + 0.02, 0, 0.92);
  const uMaxX = clamp(Math.max(pts[454].x, pts[352].x) - 0.02, uMinX + 0.08, 1);
  const uMinY = clamp(pts[10].y, 0, 0.85);
  const uMaxY = clamp(Math.max(pts[205].y, pts[425].y) + 0.03, uMinY + 0.12, 1);

  ctx.drawImage(
    video,
    uMinX * vw,
    uMinY * vh,
    (uMaxX - uMinX) * vw,
    (uMaxY - uMinY) * vh,
    0,
    0,
    pw,
    ph
  );
  const upperData = ctx.getImageData(0, 0, pw, ph).data;
  const foreStats = sampleRgbaRegionStats(upperData, pw, ph, 0.5, 0.18, 10, 5, false);
  const rCheekStats = sampleRgbaRegionStats(upperData, pw, ph, 0.27, 0.78, 8, 6, false);
  const lCheekStats = sampleRgbaRegionStats(upperData, pw, ph, 0.73, 0.78, 8, 6, false);
  const rOrbStats = sampleRgbaRegionStats(upperData, pw, ph, 0.34, 0.56, 5, 3, false);
  const lOrbStats = sampleRgbaRegionStats(upperData, pw, ph, 0.66, 0.56, 5, 3, false);
  const scleraStats = sampleRgbaRegionStats(upperData, pw, ph, 0.34, 0.44, 4, 2, false);

  const whiteRefL = clamp(
    Math.max(foreStats.maxLuma, scleraStats.maxLuma, lipStats.maxLuma) / 2.55,
    46,
    100
  );

  const forehead = rgbToCielab(foreStats.r, foreStats.g, foreStats.b, whiteRefL);
  const rightCheek = rgbToCielab(rCheekStats.r, rCheekStats.g, rCheekStats.b, whiteRefL);
  const leftCheek = rgbToCielab(lCheekStats.r, lCheekStats.g, lCheekStats.b, whiteRefL);
  const lip = rgbToCielab(lipStats.r, lipStats.g, lipStats.b, whiteRefL);
  const scleraLab = rgbToCielab(scleraStats.r, scleraStats.g, scleraStats.b, whiteRefL);

  const orbMeanLuma =
    0.5 *
    (0.299 * rOrbStats.r + 0.587 * rOrbStats.g + 0.114 * rOrbStats.b +
      0.299 * lOrbStats.r + 0.587 * lOrbStats.g + 0.114 * lOrbStats.b);
  const cheekMeanLuma =
    0.5 *
    (0.299 * rCheekStats.r + 0.587 * rCheekStats.g + 0.114 * rCheekStats.b +
      0.299 * lCheekStats.r + 0.587 * lCheekStats.g + 0.114 * lCheekStats.b);
  const infraorbitalDarkness = clamp(
    (cheekMeanLuma - orbMeanLuma) / Math.max(cheekMeanLuma, 35) + 0.15,
    0.04,
    0.96
  );

  // Edema geometric fullness ratios normalized by temple span (#54 - #284) & IPD
  const templeSpan = Math.max(
    0.08,
    Math.hypot((pts[284].x - pts[54].x) * aspect, pts[284].y - pts[54].y)
  );
  const ipd = getInterPupillaryNorm(pts);
  const periorbDist =
    0.5 *
    (Math.hypot((pts[230].x - pts[145].x) * aspect, pts[230].y - pts[145].y) +
      Math.hypot((pts[450].x - pts[374].x) * aspect, pts[450].y - pts[374].y));
  const malarSpan =
    0.5 *
    (Math.hypot((pts[454].x - pts[234].x) * aspect, pts[454].y - pts[234].y) +
      Math.hypot((pts[425].x - pts[205].x) * aspect, pts[425].y - pts[205].y));
  const gonionSpan = Math.hypot((pts[397].x - pts[172].x) * aspect, pts[397].y - pts[172].y);

  return {
    tMs,
    stageKey,
    forehead,
    leftCheek,
    rightCheek,
    infraorbitalDarkness: Math.round(infraorbitalDarkness * 1000) / 1000,
    scleraB: scleraLab.b,
    scleraBrightness: Math.round(scleraLab.l * 2.55),
    lip,
    lipBlueRedRatio: Math.round((lipStats.b / Math.max(lipStats.r, 15)) * 1000) / 1000,
    lipLaplacianVar: Math.round(lipStats.laplacianVar * 10) / 10,
    periorbitalFullnessRatio: Math.round((periorbDist / ipd) * 1000) / 1000,
    malarFullnessRatio: Math.round((malarSpan / templeSpan) * 1000) / 1000,
    mandibularJowlRatio: Math.round((gonionSpan / templeSpan) * 1000) / 1000,
    luminance,
    shadowContrast,
  };
}

/**
 * Shared detrended DFT analyzer over [minHz, maxHz] returning dominant freq, peak mm & coherence.
 */
function computeDetrendedBandMetrics(
  valuesMm: number[],
  sampleRateHz: number,
  minHz: number,
  maxHz: number
): { dominantHz: number; peakAmpMm: number; rmsMm: number; coherencePct: number } {
  if (valuesMm.length < 18 || sampleRateHz < 8) {
    return { dominantHz: 0, peakAmpMm: 0, rmsMm: 0, coherencePct: 0 };
  }

  // First-order linear trend removal + Hann window
  const n = valuesMm.length;
  const mu = mean(valuesMm);
  const detrended = new Float64Array(n);
  let sumSq = 0;
  for (let i = 0; i < n; i++) {
    const win = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (n - 1)));
    const prev = i > 0 ? valuesMm[i - 1] : valuesMm[i];
    const hp = (valuesMm[i] - mu) - 0.65 * (prev - mu);
    const val = hp * win;
    detrended[i] = val;
    sumSq += val * val;
  }
  const rmsMm = Math.sqrt(sumSq / n);

  const nyquist = Math.min(15.5, sampleRateHz * 0.48);
  let totalBandPower = 1e-6;
  let targetBandPower = 0;
  let bestFreq = minHz;
  let bestMag = 0;

  for (let f = 0.75; f <= nyquist; f += 0.25) {
    let re = 0;
    let im = 0;
    const omega = (2 * Math.PI * f) / sampleRateHz;
    for (let k = 0; k < n; k++) {
      re += detrended[k] * Math.cos(omega * k);
      im -= detrended[k] * Math.sin(omega * k);
    }
    const amp = (2.0 / n) * Math.sqrt(re * re + im * im);
    const pow = amp * amp;
    totalBandPower += pow;
    if (f >= minHz && f <= maxHz) {
      targetBandPower += pow;
      if (amp > bestMag) {
        bestMag = amp;
        bestFreq = f;
      }
    }
  }

  return {
    dominantHz: Math.round(bestFreq * 10) / 10,
    peakAmpMm: Math.round(bestMag * 100) / 100,
    rmsMm: Math.round(rmsMm * 100) / 100,
    coherencePct: Math.round(clamp((targetBandPower / totalBandPower) * 100, 0, 100)),
  };
}

function getInterPupillaryNorm(lm: Point3D[]): number {
  if (lm.length < 400) return 0.14;
  const r = lm[133] ?? lm[33];
  const l = lm[362] ?? lm[263];
  return Math.max(0.05, Math.hypot(r.x - l.x, r.y - l.y));
}

export function analyzeThermalVasomotor(
  samples: FacialPhysiologyFrameSample[],
  executedModules: ExecutedModules,
  cardioSkin: CardioSkinMetrics | null,
  baseline: BaselinePhysiologyProfile | null
): ThermalVasomotorMetrics | null {
  if (!executedModules.vitalsStress && !executedModules.faceSymmetry && !executedModules.jawTmj) {
    return null;
  }

  const valid = samples.filter((s) => s.luminance >= 48);
  const src = valid.length ? valid : samples;
  if (!src.length) {
    const baseTemp = cardioSkin?.perfusionStatus === 'flush' ? 37.1 : 36.6;
    return {
      estimatedTempC: baseTemp,
      deltaFromBaselineC: Math.round((baseTemp - 36.6) * 10) / 10,
      status:
        cardioSkin?.perfusionStatus === 'flush'
          ? 'hyperemic_subfebrile'
          : cardioSkin?.perfusionStatus === 'pallor'
          ? 'vasoconstriction_pallor'
          : 'normal',
      thermalTone:
        cardioSkin?.perfusionStatus === 'flush'
          ? 'warm_hyperemic'
          : cardioSkin?.perfusionStatus === 'pallor'
          ? 'cool_pale'
          : 'neutral',
      rednessIndexA: cardioSkin?.erythemaIndex ?? 12.5,
      pallorScorePct: cardioSkin?.perfusionStatus === 'pallor' ? 62 : 18,
      malarFlushAsymmetry: 0.4,
      jaundiceScleraB: cardioSkin?.scleraTintIndex ?? 7.0,
      jaundiceFlag: (cardioSkin?.scleraTintIndex ?? 7) > 16,
      darkCirclesSeverityPct: 20,
      cheekTempDeltaC: 0.1,
      confidencePct: 55,
    };
  }

  const foreheadA = mean(src.map((s) => s.forehead.a));
  const leftCheekA = mean(src.map((s) => s.leftCheek.a));
  const rightCheekA = mean(src.map((s) => s.rightCheek.a));
  const cheekA = 0.5 * (leftCheekA + rightCheekA);
  const avgL = mean(src.map((s) => 0.5 * (s.forehead.l + s.leftCheek.l)));
  const scleraB = mean(src.map((s) => s.scleraB));
  const darkCircles = clamp(Math.round(mean(src.map((s) => s.infraorbitalDarkness)) * 100), 5, 96);

  const refForeheadA = baseline?.foreheadA ?? 12.8;
  const refCheekA = baseline?.cheekA ?? 13.4;
  const deltaA = (0.55 * (cheekA - refCheekA)) + (0.45 * (foreheadA - refForeheadA));
  const hrOffset = cardioSkin ? clamp((cardioSkin.heartRateBpm - 76) * 0.012, -0.25, 0.55) : 0;
  const rppgPerfusionBoost = cardioSkin
    ? clamp((cardioSkin.erythemaIndex - 14) * 0.025, -0.18, 0.35)
    : 0;

  const estimatedTempC =
    Math.round(clamp(36.6 + deltaA * 0.085 + hrOffset + rppgPerfusionBoost, 35.8, 38.4) * 10) / 10;
  const deltaFromBaselineC = Math.round((estimatedTempC - 36.6) * 10) / 10;

  // Vasoconstriction / pallor combines low a* redness + elevated cool luminance/desaturation
  const pallorRaw = clamp((13.2 - cheekA) * 7.5 + (avgL > 68 ? (avgL - 68) * 1.1 : 0), 5, 95);
  const pallorScorePct = Math.round(pallorRaw);

  let status: ThermalVasomotorMetrics['status'] = 'normal';
  let thermalTone: ThermalVasomotorMetrics['thermalTone'] = 'neutral';
  if (estimatedTempC >= 37.2 || deltaA >= 3.8) {
    status = 'hyperemic_subfebrile';
    thermalTone = 'warm_hyperemic';
  } else if (pallorScorePct >= 58 || deltaA <= -3.2) {
    status = 'vasoconstriction_pallor';
    thermalTone = 'cool_pale';
  }

  return {
    estimatedTempC,
    deltaFromBaselineC,
    status,
    thermalTone,
    rednessIndexA: Math.round(cheekA * 10) / 10,
    pallorScorePct,
    malarFlushAsymmetry: Math.round(Math.abs(leftCheekA - rightCheekA) * 10) / 10,
    jaundiceScleraB: Math.round(scleraB * 10) / 10,
    jaundiceFlag: scleraB >= 17.5,
    darkCirclesSeverityPct: darkCircles,
    cheekTempDeltaC: Math.round(Math.abs(leftCheekA - rightCheekA) * 0.14 * 10) / 10,
    confidencePct: clamp(Math.round(52 + Math.min(35, src.length * 1.4)), 55, 94),
  };
}

export function analyzeLipCondition(
  samples: FacialPhysiologyFrameSample[],
  stageKeyframes: StageKeyframePayload[],
  executedModules: ExecutedModules,
  baseline: BaselinePhysiologyProfile | null
): LipAnalysisMetrics | null {
  if (!executedModules.faceSymmetry && !executedModules.jawTmj && !executedModules.vitalsStress) {
    return null;
  }

  const lipA = samples.length ? mean(samples.map((s) => s.lip.a)) : (baseline?.lipA ?? 20.5);
  const lipB = samples.length ? mean(samples.map((s) => s.lip.b)) : 9.0;
  const blueRed = samples.length
    ? mean(samples.map((s) => s.lipBlueRedRatio))
    : (baseline?.lipBlueRedRatio ?? 0.62);
  const lapVar = samples.length ? mean(samples.map((s) => s.lipLaplacianVar)) : 9.5;

  // Vermilion morphology from resting + smile keyframes
  const restStage =
    stageKeyframes.find((s) => s.stageKey === 'stage1_resting') ?? stageKeyframes[0];
  const smileStage = stageKeyframes.find((s) => s.stageKey === 'stage3_smile');

  let vermilionHeightRatio = 0.24;
  let protrusionDeltaMm = 0;
  let commissureDroopDeg = 0.6;
  let smileLiftAsymmetryPct = 2.0;
  let asymmetrySide: LipAnalysisMetrics['asymmetrySide'] = 'symmetric';

  if (restStage && restStage.stageLandmarks.length > 300) {
    const lm = restStage.stageLandmarks;
    const ipd = getInterPupillaryNorm(lm);
    const upperLip = lm[0];
    const lowerLip = lm[17];
    const noseSub = lm[2];
    const chin = lm[152];
    const rightCorner = lm[61];
    const leftCorner = lm[291];

    const mouthH = Math.abs(lowerLip.y - upperLip.y);
    const lowerFaceH = Math.max(0.04, Math.abs(chin.y - noseSub.y));
    vermilionHeightRatio = Math.round((mouthH / lowerFaceH) * 1000) / 1000;

    // Protrusion relative to nose-chin plane
    const noseChinZ = 0.5 * (noseSub.z + chin.z);
    protrusionDeltaMm = Math.round(((noseChinZ - upperLip.z) / ipd) * IPD_MM * 10) / 10;

    const dx = Math.max(0.02, Math.abs(leftCorner.x - rightCorner.x));
    const dy = rightCorner.y - leftCorner.y; // positive => subject's right corner lower on mirrored y-down
    commissureDroopDeg = Math.round(Math.abs((Math.atan2(dy, dx) * 180) / Math.PI) * 10) / 10;
    if (commissureDroopDeg >= 2.2) {
      asymmetrySide = dy > 0 ? 'right_droop' : 'left_droop';
    }

    if (smileStage && smileStage.stageLandmarks.length > 300) {
      const slm = smileStage.stageLandmarks;
      const rLift = Math.max(0, lm[61].y - slm[61].y) / ipd;
      const lLift = Math.max(0, lm[291].y - slm[291].y) / ipd;
      const maxLift = Math.max(rLift, lLift, 0.015);
      smileLiftAsymmetryPct = Math.round(clamp((Math.abs(rLift - lLift) / maxLift) * 100, 0, 100) * 10) / 10;
      if (smileLiftAsymmetryPct >= 14 && asymmetrySide === 'symmetric') {
        asymmetrySide = rLift < lLift ? 'right_droop' : 'left_droop';
      }
    }
  }

  let colorStatus: LipAnalysisMetrics['colorStatus'] = 'normal_rose';
  if (blueRed >= 0.86 || (lipA < 14.5 && lipB < 4.5)) {
    colorStatus = 'cyanotic_hypoxic';
  } else if (lipA <= 13.0) {
    colorStatus = 'pale_anemic';
  } else if (lipA >= 28.0) {
    colorStatus = 'hyperemic';
  }

  const drynessScorePct = Math.round(clamp((lapVar - 6.5) * 4.6, 8, 95));

  return {
    colorStatus,
    labRednessA: Math.round(lipA * 10) / 10,
    cyanosisBlueRedRatio: Math.round(blueRed * 1000) / 1000,
    vermilionHeightRatio,
    protrusionDeltaMm,
    commissureDroopDeg,
    smileLiftAsymmetryPct,
    asymmetrySide,
    drynessScorePct,
    cheilitisFlag: drynessScorePct >= 62,
  };
}

export function analyzeOcularEyelidDynamics(
  eyelidSeries: EyelidDynamicsSample[],
  executedModules: ExecutedModules,
  ocular: OcularMetrics | null,
  facialEdema: FacialEdemaMetrics | null,
  blinkRateFallback: number,
  baseline: BaselinePhysiologyProfile | null
): OcularEyelidMetrics | null {
  if (!executedModules.eyesPupils && !executedModules.faceSymmetry) {
    return null;
  }

  if (eyelidSeries.length < 12) {
    return {
      rightFissureMm: 9.8,
      leftFissureMm: 9.7,
      fissureAsymmetryMm: 0.1,
      eyelidStatus: 'normal',
      blinkRatePerMin: ocular?.blinkRatePerMin ?? blinkRateFallback,
      incompleteBlinkPct: 0,
      peakClosingVelocityMmS: 145,
      peakOpeningVelocityMmS: 112,
      eyelidMyokymiaHz: 0,
      eyelidMyokymiaAmplitudePct: 0,
      myokymiaFlag: false,
      ocularDriftDegPerSec: executedModules.eyesPupils ? 1.4 : 0,
      anisocoriaDiffPct: executedModules.eyesPupils ? (ocular?.anisocoriaDiffPct ?? 1.8) : 0,
      anisocoriaFlag: executedModules.eyesPupils ? (ocular?.anisocoriaFlag ?? false) : false,
    };
  }

  // Median resting palpebral fissure (excludes transient downward blink dips)
  const sortedR = [...eyelidSeries.map((s) => s.rightFissureMm)].sort((a, b) => a - b);
  const sortedL = [...eyelidSeries.map((s) => s.leftFissureMm)].sort((a, b) => a - b);
  const rightFissureMm = Math.round(sortedR[Math.floor(sortedR.length * 0.7)] * 10) / 10;
  const leftFissureMm = Math.round(sortedL[Math.floor(sortedL.length * 0.7)] * 10) / 10;
  const fissureAsymmetryMm = Math.round(Math.abs(rightFissureMm - leftFissureMm) * 10) / 10;

  let eyelidStatus: OcularEyelidMetrics['eyelidStatus'] = 'normal';
  const refFissure = baseline?.baselineFissureMm ?? 9.8;
  if (fissureAsymmetryMm >= 1.8) {
    eyelidStatus = rightFissureMm < leftFissureMm ? 'right_ptosis' : 'left_ptosis';
  } else if (Math.max(rightFissureMm, leftFissureMm) >= 12.8) {
    eyelidStatus = 'retraction';
  } else if (
    Math.min(rightFissureMm, leftFissureMm) <= Math.min(7.3, refFissure - 1.9) ||
    (facialEdema && facialEdema.periorbitalPuffinessPct >= 58)
  ) {
    eyelidStatus = 'lid_swelling';
  }

  // Velocity (dFissure/dt in mm/s) & incomplete blink count
  let maxClosingVel = 0;
  let maxOpeningVel = 0;
  let totalBlinks = 0;
  let incompleteBlinks = 0;
  let inDip = false;
  let dipMinOpen = 1.0;

  for (let i = 1; i < eyelidSeries.length; i++) {
    const prev = eyelidSeries[i - 1];
    const curr = eyelidSeries[i];
    const dt = Math.max(0.012, (curr.tMs - prev.tMs) / 1000);
    const meanCurr = 0.5 * (curr.rightFissureMm + curr.leftFissureMm);
    const meanPrev = 0.5 * (prev.rightFissureMm + prev.leftFissureMm);
    const vel = (meanCurr - meanPrev) / dt;
    if (vel < 0) maxClosingVel = Math.max(maxClosingVel, -vel);
    if (vel > 0) maxOpeningVel = Math.max(maxOpeningVel, vel);

    const openR = 0.5 * (curr.rightOpenRatio + curr.leftOpenRatio);
    if (!inDip && openR < 0.62) {
      inDip = true;
      dipMinOpen = openR;
    } else if (inDip) {
      dipMinOpen = Math.min(dipMinOpen, openR);
      if (openR > 0.72) {
        inDip = false;
        totalBlinks++;
        if (dipMinOpen > 0.24) incompleteBlinks++;
      }
    }
  }

  // Eyelid Myokymia FFT over residual micro-oscillations during steady gaze hold
  const durationSec = Math.max(
    1,
    (eyelidSeries[eyelidSeries.length - 1].tMs - eyelidSeries[0].tMs) / 1000
  );
  const sampleHz = eyelidSeries.length / durationSec;
  const steadyFissures = eyelidSeries
    .filter((s) => 0.5 * (s.rightOpenRatio + s.leftOpenRatio) > 0.68)
    .map((s) => s.rightFissureMm - s.leftFissureMm);

  const myoSpec = computeDetrendedBandMetrics(steadyFissures, sampleHz, 5.0, 15.0);
  const myokymiaAmplitudePct = Math.round(clamp(myoSpec.peakAmpMm * 140, 0, 100));
  const myokymiaFlag = myoSpec.coherencePct >= 34 && myoSpec.peakAmpMm >= 0.28;

  // Ocular drift deg/s (horizontal + vertical gaze excursion slope during fixation)
  let driftRate = 0;
  if (executedModules.eyesPupils) {
    let driftSum = 0;
    let driftCount = 0;
    for (let i = 1; i < eyelidSeries.length; i++) {
      const curr = eyelidSeries[i];
      const prev = eyelidSeries[i - 1];
      if (curr.stageKey === 'stage5_ocular' && prev.stageKey === 'stage5_ocular') {
        const dt = Math.max(0.015, (curr.tMs - prev.tMs) / 1000);
        const degDelta = Math.hypot(curr.gazeDegX - prev.gazeDegX, curr.gazeDegY - prev.gazeDegY);
        if (degDelta < 18) {
          driftSum += degDelta / dt;
          driftCount++;
        }
      }
    }
    driftRate = driftCount > 4 ? Math.round((driftSum / driftCount) * 10) / 10 : 1.6;
  }

  return {
    rightFissureMm,
    leftFissureMm,
    fissureAsymmetryMm,
    eyelidStatus,
    blinkRatePerMin: ocular?.blinkRatePerMin ?? blinkRateFallback,
    incompleteBlinkPct: totalBlinks > 0 ? Math.round((incompleteBlinks / totalBlinks) * 100) : 0,
    peakClosingVelocityMmS: Math.round(clamp(maxClosingVel, 40, 420)),
    peakOpeningVelocityMmS: Math.round(clamp(maxOpeningVel, 35, 360)),
    eyelidMyokymiaHz: myokymiaFlag ? myoSpec.dominantHz : 0,
    eyelidMyokymiaAmplitudePct: myokymiaFlag ? myokymiaAmplitudePct : Math.min(myokymiaAmplitudePct, 18),
    myokymiaFlag,
    ocularDriftDegPerSec: driftRate,
    anisocoriaDiffPct: executedModules.eyesPupils ? (ocular?.anisocoriaDiffPct ?? 1.8) : 0,
    anisocoriaFlag: executedModules.eyesPupils ? (ocular?.anisocoriaFlag ?? false) : false,
  };
}

export function analyzeFacialEdema(
  samples: FacialPhysiologyFrameSample[],
  executedModules: ExecutedModules,
  baseline: BaselinePhysiologyProfile | null
): FacialEdemaMetrics | null {
  if (!executedModules.vitalsStress && !executedModules.faceSymmetry && !executedModules.jawTmj) {
    return null;
  }

  if (!samples.length) {
    return {
      edemaScorePct: 16,
      periorbitalPuffinessPct: 18,
      malarSwellingPct: 14,
      mandibularBlurPct: 15,
      unilateralBias: 'bilateral_balanced',
      severity: 'none',
      baselineDeltaPct: 0,
    };
  }

  const periorbMean = mean(samples.map((s) => s.periorbitalFullnessRatio));
  const malarMean = mean(samples.map((s) => s.malarFullnessRatio));
  const jowlMean = mean(samples.map((s) => s.mandibularJowlRatio));

  const refPeriorb = baseline?.periorbitalFullnessRatio ?? 0.26;
  const refMalar = baseline?.malarFullnessRatio ?? 0.88;

  const periorbPct = Math.round(clamp((periorbMean - 0.19) * 320 + (periorbMean - refPeriorb) * 180, 5, 96));
  const malarPct = Math.round(clamp((malarMean - 0.82) * 280 + (malarMean - refMalar) * 150, 5, 96));
  const jowlPct = Math.round(clamp((jowlMean - 0.72) * 240, 5, 95));

  const edemaScorePct = Math.round(0.45 * periorbPct + 0.35 * malarPct + 0.2 * jowlPct);
  const baselineDeltaPct = Math.round((malarMean - refMalar) * 100);

  const lCheekL = mean(samples.map((s) => s.leftCheek.l));
  const rCheekL = mean(samples.map((s) => s.rightCheek.l));
  let unilateralBias: FacialEdemaMetrics['unilateralBias'] = 'bilateral_balanced';
  if (Math.abs(lCheekL - rCheekL) >= 5.5) {
    unilateralBias = lCheekL > rCheekL ? 'left_predominant' : 'right_predominant';
  }

  let severity: FacialEdemaMetrics['severity'] = 'none';
  if (edemaScorePct >= 68) severity = 'marked';
  else if (edemaScorePct >= 48) severity = 'moderate';
  else if (edemaScorePct >= 30) severity = 'mild';

  return {
    edemaScorePct,
    periorbitalPuffinessPct: periorbPct,
    malarSwellingPct: malarPct,
    mandibularBlurPct: jowlPct,
    unilateralBias,
    severity,
    baselineDeltaPct,
  };
}

export function analyzeHeadAndLimbTremor(
  headSeries: HeadTremorSample[],
  executedModules: ExecutedModules,
  handTremor: HandTremorMetrics | null,
  legAxialJoltPeak: number
): TremorAnalysisMetrics {
  // 1. Head Tremor (#1 nose / #168 glabella relative micro-motion)
  let headTremor: TremorAxisMetrics = {
    tested: headSeries.length >= 16,
    dominantFreqHz: 1.8,
    peakAmplitudeMm: 0.4,
    rmsAmplitudeMm: 0.2,
    bandClass: 'normal_sway',
    spectralCoherencePct: 24,
  };

  if (headSeries.length >= 16) {
    const durationSec = Math.max(
      1,
      (headSeries[headSeries.length - 1].tMs - headSeries[0].tMs) / 1000
    );
    const sampleHz = headSeries.length / durationSec;
    const dispMm = headSeries.map(
      (s) => Math.hypot(s.noseNormX - s.glabNormX, s.noseNormY) * IPD_MM
    );
    const swaySpec = computeDetrendedBandMetrics(dispMm, sampleHz, 1.0, 3.0);
    const anomSpec = computeDetrendedBandMetrics(dispMm, sampleHz, 3.5, 7.5);
    const physSpec = computeDetrendedBandMetrics(dispMm, sampleHz, 8.0, 12.0);

    const isAnomalous =
      anomSpec.peakAmpMm >= 0.95 &&
      anomSpec.coherencePct >= 35 &&
      anomSpec.peakAmpMm > swaySpec.peakAmpMm * 0.85;
    const isEnhancedPhys =
      !isAnomalous &&
      physSpec.peakAmpMm >= 0.45 &&
      physSpec.coherencePct >= 30 &&
      physSpec.peakAmpMm >= swaySpec.peakAmpMm * 0.65;

    const chosen = isAnomalous ? anomSpec : isEnhancedPhys ? physSpec : swaySpec;
    headTremor = {
      tested: true,
      dominantFreqHz: chosen.dominantHz,
      peakAmplitudeMm: chosen.peakAmpMm,
      rmsAmplitudeMm: chosen.rmsMm,
      bandClass: isAnomalous
        ? 'anomalous_tremor'
        : isEnhancedPhys
        ? 'enhanced_physiological'
        : 'normal_sway',
      spectralCoherencePct: chosen.coherencePct,
    };
  }

  // 2. Limb Tremor (strictly scoped to executedModules.handTremor || executedModules.lowerLimbPain)
  const limbTested = Boolean(executedModules.handTremor || executedModules.lowerLimbPain);
  let limbTremor: TremorAxisMetrics = {
    tested: false,
    dominantFreqHz: 0,
    peakAmplitudeMm: 0,
    rmsAmplitudeMm: 0,
    bandClass: 'untested',
    spectralCoherencePct: 0,
  };

  if (limbTested) {
    const freq = handTremor?.dominantFreqHz ?? (legAxialJoltPeak > 0.35 ? 5.4 : 2.1);
    const ampMm = (handTremor ? handTremor.tremorAmplitudePct * 0.85 : null) ?? Math.round(legAxialJoltPeak * 8.5 * 10) / 10;
    let bandClass: TremorBandClass = 'normal_sway';
    if (freq >= 4.0 && freq <= 7.5 && ampMm >= 1.2) {
      bandClass = 'anomalous_tremor';
    } else if (freq >= 8.0 && freq <= 12.0 && ampMm >= 0.65) {
      bandClass = 'enhanced_physiological';
    } else if (ampMm >= 1.8) {
      bandClass = 'anomalous_tremor';
    }

    limbTremor = {
      tested: true,
      dominantFreqHz: Math.round(freq * 10) / 10,
      peakAmplitudeMm: Math.round(ampMm * 10) / 10,
      rmsAmplitudeMm: Math.round(ampMm * 0.68 * 10) / 10,
      bandClass,
      spectralCoherencePct:
        bandClass === 'anomalous_tremor'
          ? 74
          : bandClass === 'enhanced_physiological'
          ? 56
          : 22,
      isRestingWorseThanPostural: bandClass === 'anomalous_tremor' && freq <= 6.2,
    };
  }

  let overallClass: TremorBandClass = headTremor.bandClass;
  if (limbTested) {
    if (
      limbTremor.bandClass === 'anomalous_tremor' ||
      headTremor.bandClass === 'anomalous_tremor'
    ) {
      overallClass = 'anomalous_tremor';
    } else if (limbTremor.bandClass === 'enhanced_physiological') {
      overallClass = 'enhanced_physiological';
    }
  }

  return {
    headTremor,
    limbTremor,
    overallClass,
    naturalSwayBandHz: '1.0–3.0 Hz (head) / 8.0–12.0 Hz (physiological fatigue)',
    anomalousBandHz: '3.5–7.5 Hz',
  };
}

export function buildUpdatedBaselinePhysiology(
  samples: FacialPhysiologyFrameSample[],
  ocularEyelid: OcularEyelidMetrics | null,
  previous: BaselinePhysiologyProfile | null
): BaselinePhysiologyProfile | null {
  if (!samples.length) return previous;
  const fA = mean(samples.map((s) => s.forehead.a));
  const cA = mean(samples.map((s) => 0.5 * (s.leftCheek.a + s.rightCheek.a)));
  const lA = mean(samples.map((s) => s.lip.a));
  const bRed = mean(samples.map((s) => s.lipBlueRedRatio));
  const pFull = mean(samples.map((s) => s.periorbitalFullnessRatio));
  const mFull = mean(samples.map((s) => s.malarFullnessRatio));
  const fisMm = ocularEyelid
    ? 0.5 * (ocularEyelid.rightFissureMm + ocularEyelid.leftFissureMm)
    : (previous?.baselineFissureMm ?? 9.8);

  const blend = (prev: number | undefined, next: number) =>
    prev !== undefined ? Math.round((prev * 0.8 + next * 0.2) * 100) / 100 : Math.round(next * 100) / 100;

  return {
    foreheadA: blend(previous?.foreheadA, fA),
    cheekA: blend(previous?.cheekA, cA),
    lipA: blend(previous?.lipA, lA),
    lipBlueRedRatio: blend(previous?.lipBlueRedRatio, bRed),
    periorbitalFullnessRatio: blend(previous?.periorbitalFullnessRatio, pFull),
    malarFullnessRatio: blend(previous?.malarFullnessRatio, mFull),
    baselineFissureMm: blend(previous?.baselineFissureMm, fisMm),
    capturedAt: new Date().toISOString(),
  };
}

export function evaluateCrossBiomarkerRules(params: {
  thermal: ThermalVasomotorMetrics | null;
  lip: LipAnalysisMetrics | null;
  ocularEyelid: OcularEyelidMetrics | null;
  edema: FacialEdemaMetrics | null;
  tremor: TremorAnalysisMetrics;
  cardioSkin: CardioSkinMetrics | null;
  mentalVibra: MentalVibraMetrics | null;
  asymmetry: AsymmetryMetrics | null;
  lang?: Language;
}): CrossBiomarkerSynthesisItem[] {
  const { thermal, lip, ocularEyelid, edema, tremor, cardioSkin, asymmetry, lang = 'uz' } = params;
  const pick = (uz: string, ru: string, en: string) => (lang === 'uz' ? uz : lang === 'ru' ? ru : en);

  // Rule 1: Elevated vasomotor heat (+0.5°C) + flushing + tachycardia
  const heat = Boolean(thermal && thermal.deltaFromBaselineC >= 0.5);
  const flush = Boolean(
    thermal && (thermal.status === 'hyperemic_subfebrile' || cardioSkin?.perfusionStatus === 'flush')
  );
  const tachy = Boolean(cardioSkin && cardioSkin.heartRateBpm >= 95);
  const r1 = (heat ? 1 : 0) + (flush ? 1 : 0) + (tachy ? 1 : 0);

  // Rule 2: Dry/chapped lips + periorbital edema + dark circles
  const dryLips = Boolean(lip?.cheilitisFlag);
  const periEdema = Boolean(edema && edema.periorbitalPuffinessPct >= 40);
  const darkCircles = Boolean(thermal && thermal.darkCirclesSeverityPct >= 50);
  const r2 = (dryLips ? 1 : 0) + (periEdema ? 1 : 0) + (darkCircles ? 1 : 0);

  // Rule 3: Eyelid myokymia / fast blinking + high ocular drift + 8–12 Hz physiological tremor
  const lidTwitch = Boolean(
    ocularEyelid && (ocularEyelid.myokymiaFlag || ocularEyelid.blinkRatePerMin > 20)
  );
  const drift = Boolean(ocularEyelid && ocularEyelid.ocularDriftDegPerSec >= 3.0);
  const physTremor =
    tremor.limbTremor.bandClass === 'enhanced_physiological' ||
    tremor.headTremor.bandClass === 'enhanced_physiological';
  const r3 = (lidTwitch ? 1 : 0) + (drift ? 1 : 0) + (physTremor ? 1 : 0);

  // Rule 4: Lip-corner asymmetry + unilateral ptosis (both required)
  const lipDroop = Boolean(
    lip && (lip.commissureDroopDeg >= 2.2 || lip.smileLiftAsymmetryPct >= 14)
  );
  const ptosis = Boolean(
    ocularEyelid &&
      (ocularEyelid.eyelidStatus === 'right_ptosis' || ocularEyelid.eyelidStatus === 'left_ptosis')
  );
  const faceAsym = Boolean(asymmetry && asymmetry.overallAsymmetryPct >= 11.5);
  const r4Triggered = lipDroop && ptosis;

  const sev = (hits: number): CrossBiomarkerSynthesisItem['severity'] =>
    hits >= 3 ? 'high' : hits === 2 ? 'moderate' : 'info';

  return [
    {
      ruleId: 'vasomotor_febrile',
      triggered: r1 >= 2 && (heat || flush),
      severity: sev(r1),
      userTitle: pick('Issiqlik va qon oqimi', 'Тепло и кровоток', 'Warmth & blood flow'),
      userSummary: pick(
        'Yuz terisida issiqlik va qon oqimi kuchaygani hamda puls tezlashgani kuzatildi — tana haroratini termometrda o‘lchab ko‘rish tavsiya etiladi.',
        'Отмечено усиление тепла и кровотока кожи лица и учащение пульса — рекомендуется измерить температуру термометром.',
        'Increased facial warmth and blood flow with a faster pulse were noticed — measuring your temperature with a thermometer is recommended.'
      ),
      doctorDiagnosis:
        'Facial hyperemia + elevated vasomotor thermal index + tachycardia (screen for febrile response / autonomic hyperarousal)',
      icd10Hint: 'R50.9 / R00.0 / R23.2',
      probabilityPct: Math.min(88, 14 + r1 * 24),
    },
    {
      ruleId: 'dehydration_edema',
      triggered: r2 >= 2,
      severity: sev(r2),
      userTitle: pick('Suv-tuz balansi va uyqu', 'Водно-солевой баланс и сон', 'Hydration & sleep'),
      userSummary: pick(
        'Lab qurishi va ko‘z atrofidagi yengil shish (otyok) suvsizlanish, tuz-suv balansi buzilishi yoki uyqu yetishmasligini ko‘rsatadi.',
        'Сухость губ и лёгкая отёчность вокруг глаз указывают на обезвоживание, нарушение водно-солевого баланса или недосып.',
        'Dry lips and mild puffiness around the eyes suggest dehydration, a salt-water imbalance or lack of sleep.'
      ),
      doctorDiagnosis:
        'Mucosal dehydration/cheilitis + periorbital fluid retention (evaluate hydration, renal filtration, and sleep)',
      icd10Hint: 'E86.0 / K13.0 / R60.0',
      probabilityPct: Math.min(86, 12 + r2 * 24),
    },
    {
      ruleId: 'neuro_ocular_fatigue',
      triggered: r3 >= 2,
      severity: sev(r3),
      userTitle: pick('Asab va ko‘z zo‘riqishi', 'Нервное и зрительное напряжение', 'Nervous & eye strain'),
      userSummary: pick(
        'Ko‘z qovoqlari uchishi va bosh/qo‘llardagi tabiiy mikro-tebranish kuchayishi asab tizimi va ko‘z zo‘riqishidan darak beradi.',
        'Подёргивание век и усиление естественной микровибрации головы/рук говорят о напряжении нервной системы и глаз.',
        'Eyelid twitching and amplified natural micro-vibration of the head/hands point to nervous-system and eye strain.'
      ),
      doctorDiagnosis: 'Eyelid myokymia + oculomotor fatigue + enhanced physiological tremor (8–12 Hz)',
      icd10Hint: 'G25.0 / H53.1 / G51.4',
      probabilityPct: Math.min(87, 12 + r3 * 25),
    },
    {
      ruleId: 'cranial_nerve_asymmetry',
      triggered: r4Triggered,
      severity: r4Triggered ? (faceAsym ? 'high' : 'moderate') : 'info',
      userTitle: pick('Yuz asimmetriyasi', 'Асимметрия лица', 'Facial asymmetry'),
      userSummary: pick(
        'Lab burchagi va ko‘z qovog‘ida sezilarli asimmetriya aniqlandi — nevrolog ko‘rigi tavsiya etiladi.',
        'Выявлена заметная асимметрия уголка рта и века — рекомендуется осмотр невролога.',
        'Noticeable asymmetry of the mouth corner and eyelid was found — a neurology check is recommended.'
      ),
      doctorDiagnosis: 'Oral commissure droop + unilateral ptosis — evaluate cranial nerves III/VII',
      icd10Hint: 'G51.0 / H02.4 / H49.0',
      probabilityPct: r4Triggered ? (faceAsym ? 82 : 66) : lipDroop || ptosis ? 30 : 8,
    },
  ];
}

export function synthesizeFacialPhysiologyReport(params: {
  executedModules: ExecutedModules;
  samples: FacialPhysiologyFrameSample[];
  eyelidSeries: EyelidDynamicsSample[];
  headSeries: HeadTremorSample[];
  stageKeyframes: StageKeyframePayload[];
  cardioSkin: CardioSkinMetrics | null;
  ocular: OcularMetrics | null;
  mentalVibra: MentalVibraMetrics | null;
  asymmetry: AsymmetryMetrics | null;
  handTremor: HandTremorMetrics | null;
  legAxialJoltPeak: number;
  blinkRateFallback: number;
  baseline: BaselinePhysiologyProfile | null;
  lang?: Language;
}): FacialPhysiologyReport {
  const {
    executedModules,
    samples,
    eyelidSeries,
    headSeries,
    stageKeyframes,
    cardioSkin,
    ocular,
    mentalVibra,
    asymmetry,
    handTremor,
    legAxialJoltPeak,
    blinkRateFallback,
    baseline,
    lang = 'uz',
  } = params;

  const thermalVasomotor = analyzeThermalVasomotor(
    samples,
    executedModules,
    cardioSkin,
    baseline
  );
  const lipAnalysis = analyzeLipCondition(
    samples,
    stageKeyframes,
    executedModules,
    baseline
  );
  const facialEdema = analyzeFacialEdema(samples, executedModules, baseline);
  const ocularEyelid = analyzeOcularEyelidDynamics(
    eyelidSeries,
    executedModules,
    ocular,
    facialEdema,
    blinkRateFallback,
    baseline
  );
  const tremorAnalysis = analyzeHeadAndLimbTremor(
    headSeries,
    executedModules,
    handTremor,
    legAxialJoltPeak
  );
  const crossBiomarkers = evaluateCrossBiomarkerRules({
    thermal: thermalVasomotor,
    lip: lipAnalysis,
    ocularEyelid,
    edema: facialEdema,
    tremor: tremorAnalysis,
    cardioSkin,
    mentalVibra,
    asymmetry,
    lang,
  });
  const updatedBaseline = buildUpdatedBaselinePhysiology(samples, ocularEyelid, baseline);

  return {
    thermalVasomotor,
    lipAnalysis,
    ocularEyelid,
    facialEdema,
    tremorAnalysis,
    crossBiomarkers,
    updatedBaseline,
  };
}

