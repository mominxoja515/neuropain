import { parseMediaPipeFacialMatrix } from '@/lib/avatar/coords';
import {
  ActionUnits,
  AffectedSide,
  Annotation3D,
  AsymmetryMetrics,
  CardioSkinMetrics,
  DiagnosticLayer,
  DiagnosticResult,
  ExecutedModules,
  Language,
  LesionPattern,
  MentalStateGrade,
  MentalVibraMetrics,
  NeuroSeverityGrade,
  NystagmusStatus,
  OcularMetrics,
  PainMovementMetrics,
  PerfusionStatus,
  Point3D,
  PrimaryPainSource,
  RawMultiModalCapture,
  ScanProtocolId,
  StageKey,
  StageKeyframePayload,
  TriageLevel,
} from '@/types/diagnostic';
import { TRANSLATIONS } from './translations';
import { computeStaticHandTremorMetrics, HandTremorMetrics } from './handTremorMath';
import { synthesizeFacialPhysiologyReport } from './biomarkerAnalyzer';
import { computeBiologicalStressAge, toTwoYearAgeBracket } from './ageEstimator';
import { computeJawAndTMJMetrics, JawTMJMetrics } from './jawAnalysis';
import { createDefaultVocalMetrics } from './vocalAnalysis';

export const ANATOMICAL_CLUSTERS = {
  corrugator_glabella: [9, 8, 168, 107, 66, 105, 55, 65, 336, 296, 334, 285, 295, 151, 108, 337],
  frontalis_right: [70, 63, 105, 66, 107, 54, 103, 67, 109, 10, 21, 71, 68],
  frontalis_left: [300, 293, 334, 296, 336, 284, 332, 297, 338, 10, 251, 301, 298],
  orbicularis_right: [
    33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7, 111, 117, 118,
  ],
  orbicularis_left: [
    263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249, 340, 346, 347,
  ],
  nasolabial_levator: [195, 5, 4, 1, 98, 97, 2, 326, 327, 129, 358, 203, 423, 206, 426],
  zygomaticus_right: [61, 185, 40, 39, 37, 146, 91, 181, 57, 43, 205, 50, 101, 116, 123, 147, 187],
  zygomaticus_left: [291, 409, 270, 269, 267, 375, 321, 405, 287, 273, 425, 280, 330, 345, 352, 376],
  malar_vascular_rois: [10, 151, 108, 337, 50, 101, 118, 280, 330, 347, 13, 14],
  jaw_cervical_margin: [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 58, 288],
  tmj_condyle_right: [234, 93, 132, 58, 172, 136, 138, 215],
  tmj_condyle_left: [454, 323, 361, 288, 397, 365, 367, 435],
  chin_symphysis: [152, 148, 377, 176, 400, 175, 199, 18],
  iris_periorbital: [468, 469, 470, 471, 472, 473, 474, 475, 476, 477, 159, 145, 386, 374],
};

export function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

/**
 * Deterministic Module-Isolation Resolver (`executedModules`):
 * Tracks strictly which clinical modules were selected AND captured during a scan session.
 * Untested modules MUST remain `false` and their metrics strictly `null`.
 */
export function deriveExecutedModules(
  protocolId: ScanProtocolId,
  executedStageKeys?: StageKey[],
  hasRealHandData = true
): ExecutedModules {
  const stageSet =
    executedStageKeys && executedStageKeys.length > 0 ? new Set<StageKey>(executedStageKeys) : null;
  const hasStage = (k: StageKey) => (stageSet ? stageSet.has(k) : true);

  switch (protocolId) {
    case 'quick_jaw':
      return {
        faceSymmetry: hasStage('stage3_smile') || hasStage('stage1_resting'),
        jawTmj: hasStage('stage6_jaw_neck'),
        eyesPupils: false,
        vitalsStress: false,
        handTremor: false,
        lowerLimbPain: false,
      };
    case 'quick_hands':
      return {
        faceSymmetry: false,
        jawTmj: false,
        eyesPupils: false,
        vitalsStress: false,
        handTremor: hasStage('stage7_hands') && hasRealHandData,
        lowerLimbPain: false,
      };
    case 'quick_pain':
      return {
        faceSymmetry: false,
        jawTmj: hasStage('stage6_jaw_neck'),
        eyesPupils: false,
        vitalsStress: false,
        handTremor: false,
        lowerLimbPain: hasStage('stage8_legs'),
      };
    case 'quick_neuro':
      return {
        faceSymmetry: true,
        jawTmj: false,
        eyesPupils: false,
        vitalsStress: false,
        handTremor: false,
        lowerLimbPain: false,
      };
    case 'quick_mental':
    case 'quick_vocal':
      return {
        faceSymmetry: false,
        jawTmj: false,
        eyesPupils: false,
        vitalsStress: true,
        handTremor: false,
        lowerLimbPain: false,
      };
    case 'quick_ocular':
      return {
        faceSymmetry: false,
        jawTmj: false,
        eyesPupils: hasStage('stage5_ocular'),
        vitalsStress: false,
        handTremor: false,
        lowerLimbPain: false,
      };
    case 'complete':
    default:
      return {
        faceSymmetry: hasStage('stage3_smile') || hasStage('stage4_brow'),
        jawTmj: hasStage('stage6_jaw_neck'),
        eyesPupils: hasStage('stage5_ocular'),
        vitalsStress: hasStage('stage1_resting'),
        handTremor: hasStage('stage7_hands') && hasRealHandData,
        lowerLimbPain: hasStage('stage8_legs'),
      };
  }
}

function pctDiff(a: number, b: number): number {
  const denom = Math.max(Math.abs(a), Math.abs(b), 1e-4);
  return Number(Math.min(100, (Math.abs(a - b) / denom) * 100).toFixed(2));
}

export function blendshapesToAUs(blendshapes: Record<string, number>): ActionUnits {
  const b = (key: string) => blendshapes[key] ?? 0;

  const au01 = clamp(b('browInnerUp') * 5.2, 0, 5);
  const au04 = clamp(((b('browDownLeft') + b('browDownRight')) * 0.5) * 5.6, 0, 5);
  const au06 = clamp(((b('cheekSquintLeft') + b('cheekSquintRight')) * 0.5) * 5.5, 0, 5);
  const au07 = clamp(((b('eyeSquintLeft') + b('eyeSquintRight')) * 0.5) * 5.4, 0, 5);
  const au09 = clamp(((b('noseSneerLeft') + b('noseSneerRight')) * 0.5) * 5.8, 0, 5);
  const au10 = clamp(((b('mouthUpperUpLeft') + b('mouthUpperUpRight')) * 0.5) * 5.6, 0, 5);
  const au12 = clamp(((b('mouthSmileLeft') + b('mouthSmileRight')) * 0.5) * 5.0, 0, 5);
  const au24 = clamp(
    (((b('mouthPressLeft') + b('mouthPressRight')) * 0.5) * 0.8 + b('mouthPucker') * 0.2) * 5.5,
    0,
    5
  );
  const au43 = clamp((b('eyeBlinkLeft') + b('eyeBlinkRight')) * 0.5, 0, 1);

  return {
    AU01: Number(au01.toFixed(2)),
    AU04: Number(au04.toFixed(2)),
    AU06: Number(au06.toFixed(2)),
    AU07: Number(au07.toFixed(2)),
    AU09: Number(au09.toFixed(2)),
    AU10: Number(au10.toFixed(2)),
    AU12: Number(au12.toFixed(2)),
    AU24: Number(au24.toFixed(2)),
    AU43: Number(au43.toFixed(2)),
  };
}

/**
 * Prkachin-Solomon Pain Intensity (PSPI):
 * PSPI = AU4 + max(AU6, AU7) + max(AU9, AU10) + AU43
 */
export function calculatePSPI(aus: ActionUnits): { rawPSPI: number; normalizedPSPI: number } {
  const raw =
    clamp(aus.AU04, 0, 5) +
    Math.max(clamp(aus.AU06, 0, 5), clamp(aus.AU07, 0, 5)) +
    Math.max(clamp(aus.AU09, 0, 5), clamp(aus.AU10, 0, 5)) +
    clamp(aus.AU43, 0, 1);

  const normalized = clamp((raw / 16.0) * 10.0, 0, 10);
  return {
    rawPSPI: Number(raw.toFixed(2)),
    normalizedPSPI: Number(normalized.toFixed(1)),
  };
}

export function extractHeadPose(
  matrixData: number[] | Float32Array | undefined,
  landmarks: Point3D[]
): { yaw: number; pitch: number; roll: number } {
  const pose = parseMediaPipeFacialMatrix(matrixData, landmarks);
  return {
    yaw: Number(pose.yawDeg.toFixed(1)),
    pitch: Number(pose.pitchDeg.toFixed(1)),
    roll: Number(pose.rollDeg.toFixed(1)),
  };
}

/**
 * Canonicalize a 478-point 3D Face Mesh for 1:1 Anatomical Proportion & Un-Skewed Jawline:
 * 1. Multiplies normalized X and Z by actual webcam `aspectRatio = videoWidth / videoHeight`
 *    around nasal bridge `landmark 168` so face width-to-height is 1:1 with the real person.
 * 2. De-rotates cranial `roll`, `yaw`, and `pitch` using ONLY rigid upper-cranial/orbital landmarks
 *    (`33, 133, 263, 362, 234, 454, 10`) around `landmark 168`, removing head-angle skew while
 *    preserving 100% of true mandibular / chin midline anatomy (`152, 172, 397`).
 */
export function canonicalize3DFaceLandmarks(
  landmarks: Point3D[],
  videoAspect = 16 / 9
): Point3D[] {
  if (!landmarks || landmarks.length < 468) return landmarks || [];

  const aspect = videoAspect > 0.3 && videoAspect < 4 ? videoAspect : 16 / 9;
  const bridge = landmarks[168] || landmarks[6] || { x: 0.5, y: 0.42, z: -0.06 };
  const n = landmarks.length;

  const mx = new Float64Array(n);
  const my = new Float64Array(n);
  const mz = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    const p = landmarks[i];
    mx[i] = (p.x - bridge.x) * aspect;
    my[i] = p.y - bridge.y;
    mz[i] = (p.z - bridge.z) * aspect;
  }

  // 1. Cranial Roll from bilateral orbital canthi (33, 133 <-> 263, 362)
  const rOrbX = (mx[33] + mx[133]) * 0.5;
  const rOrbY = (my[33] + my[133]) * 0.5;
  const lOrbX = (mx[263] + mx[362]) * 0.5;
  const lOrbY = (my[263] + my[362]) * 0.5;
  const rollRad = clamp(Math.atan2(lOrbY - rOrbY, Math.max(1e-4, lOrbX - rOrbX)), -0.65, 0.65);
  const cosR = Math.cos(rollRad);
  const sinR = Math.sin(rollRad);

  for (let i = 0; i < n; i++) {
    const x0 = mx[i];
    const y0 = my[i];
    mx[i] = x0 * cosR + y0 * sinR;
    my[i] = -x0 * sinR + y0 * cosR;
  }

  // 2. Cranial Yaw from de-rolled outer orbital corners (33 <-> 263) & temples (234 <-> 454)
  const yawOrb = Math.atan2(mz[263] - mz[33], Math.max(1e-4, mx[263] - mx[33]));
  const yawTmp = Math.atan2(mz[454] - mz[234], Math.max(1e-4, mx[454] - mx[234]));
  const yawRad = clamp(yawOrb * 0.65 + yawTmp * 0.35, -0.68, 0.68);
  const cosY = Math.cos(yawRad);
  const sinY = Math.sin(yawRad);

  for (let i = 0; i < n; i++) {
    const x1 = mx[i];
    const z1 = mz[i];
    mx[i] = x1 * cosY + z1 * sinY;
    mz[i] = -x1 * sinY + z1 * cosY;
  }

  // 3. Cranial Pitch via rigid Maxillo-Frontal Axis (Forehead 10 -> Maxillary Subnasale 2),
  // giving 0.0° tilt on a level upright face while NEVER touching chin (152) so true sagittal chin depth is 100% preserved!
  const dyCran = Math.max(0.08, my[2] - my[10]);
  const neutralCranSlope = -0.19;
  const rawCranSlope = (mz[2] - mz[10]) / dyCran;
  const pitchRad = clamp(Math.atan(rawCranSlope - neutralCranSlope), -0.35, 0.35);
  const cosP = Math.cos(pitchRad);
  const sinP = Math.sin(pitchRad);

  const out: Point3D[] = new Array(n);
  for (let i = 0; i < n; i++) {
    // Rotate in (y, mz) where mz = -forwardZ
    const y2 = my[i] * cosP + mz[i] * sinP;
    const z2 = -my[i] * sinP + mz[i] * cosP;
    out[i] = {
      x: 0.5 + mx[i] / aspect,
      y: 0.42 + y2,
      z: bridge.z + z2 / aspect,
    };
  }

  return out;
}

export function evaluateLightingBalance(
  imageData: ImageData,
  landmarks: Point3D[]
): {
  lightingOk: boolean;
  dimLighting: boolean;
  harshShadow: boolean;
  shadowContrast: number;
  diffPct: number;
  meanLuminance: number;
  leftLuminance: number;
  rightLuminance: number;
  roiR: number;
  roiG: number;
  roiB: number;
  scleraBrightness: number;
  lipRedRatio: number;
} {
  const { width, height, data } = imageData;
  let minX = 1;
  let maxX = 0;
  let minY = 1;
  let maxY = 0;

  for (let i = 0; i < landmarks.length; i++) {
    const p = landmarks[i];
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }

  const x0 = clamp(Math.floor(minX * width), 0, width - 2);
  const x1 = clamp(Math.ceil(maxX * width), x0 + 2, width);
  const y0 = clamp(Math.floor(minY * height), 0, height - 2);
  const y1 = clamp(Math.ceil(maxY * height), y0 + 2, height);
  const midX = Math.floor((x0 + x1) * 0.5);

  let leftSum = 0;
  let leftCount = 0;
  let rightSum = 0;
  let rightCount = 0;

  // Forehead + malar vascular patch for rPPG chrominance extraction
  let rSum = 0;
  let gSum = 0;
  let bSum = 0;
  let skinCount = 0;
  const skinIndices = [10, 151, 108, 337, 50, 280];
  for (const lmIdx of skinIndices) {
    const pt = landmarks[lmIdx];
    if (!pt) continue;
    const px = clamp(Math.round(pt.x * width), 2, width - 3);
    const py = clamp(Math.round(pt.y * height), 2, height - 3);
    for (let dy = -2; dy <= 2; dy++) {
      for (let dx = -2; dx <= 2; dx++) {
        const idx = ((py + dy) * width + (px + dx)) * 4;
        rSum += data[idx];
        gSum += data[idx + 1];
        bSum += data[idx + 2];
        skinCount++;
      }
    }
  }

  // Lip vermilion oxygenation tint (landmarks 14, 17) & sclera clarity proxy (landmarks 33/133, 362/263)
  let lipR = 0;
  let lipGB = 0;
  let lipCnt = 0;
  for (const lmIdx of [14, 17]) {
    const pt = landmarks[lmIdx];
    if (!pt) continue;
    const px = clamp(Math.round(pt.x * width), 1, width - 2);
    const py = clamp(Math.round(pt.y * height), 1, height - 2);
    const idx = (py * width + px) * 4;
    lipR += data[idx];
    lipGB += (data[idx + 1] + data[idx + 2]) * 0.5;
    lipCnt++;
  }
  const lipRedRatio =
    lipCnt > 0 ? Number((lipR / Math.max(lipGB, 1)).toFixed(3)) : 1.28;

  let scleraLum = 150;
  if (landmarks[33] && landmarks[133]) {
    const sx = clamp(Math.round(((landmarks[33].x * 0.65 + landmarks[133].x * 0.35)) * width), 1, width - 2);
    const sy = clamp(Math.round(((landmarks[33].y + landmarks[133].y) * 0.5) * height), 1, height - 2);
    const sIdx = (sy * width + sx) * 4;
    scleraLum = Number((0.299 * data[sIdx] + 0.587 * data[sIdx + 1] + 0.114 * data[sIdx + 2]).toFixed(1));
  }

  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const idx = (y * width + x) * 4;
      const lum = 0.2126 * data[idx] + 0.7152 * data[idx + 1] + 0.0722 * data[idx + 2];
      if (x < midX) {
        leftSum += lum;
        leftCount++;
      } else {
        rightSum += lum;
        rightCount++;
      }
    }
  }

  const leftLum = leftCount > 0 ? leftSum / leftCount : 0;
  const rightLum = rightCount > 0 ? rightSum / rightCount : 0;
  const meanLum = (leftLum + rightLum) * 0.5;
  const maxSide = Math.max(leftLum, rightLum, 1);
  const diffPct = (Math.abs(leftLum - rightLum) / maxSide) * 100;

  // Measure under-eye & malar directional shadow contrast (`shadowContrast > 0.42` or `meanLum < 65` triggers Lighting Guard!)
  const samplePatchLum = (lmIdx: number): number => {
    const pt = landmarks[lmIdx];
    if (!pt) return meanLum;
    const px = clamp(Math.round(pt.x * width), 2, width - 3);
    const py = clamp(Math.round(pt.y * height), 2, height - 3);
    let s = 0;
    let c = 0;
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const idx = ((py + dy) * width + (px + dx)) * 4;
        s += 0.2126 * data[idx] + 0.7152 * data[idx + 1] + 0.0722 * data[idx + 2];
        c++;
      }
    }
    return c > 0 ? s / c : meanLum;
  };

  const foreheadLum = samplePatchLum(151);
  const rCheekLum = (samplePatchLum(117) + samplePatchLum(50)) * 0.5;
  const lCheekLum = (samplePatchLum(346) + samplePatchLum(280)) * 0.5;
  const maxPatch = Math.max(foreheadLum, rCheekLum, lCheekLum, 1);
  const minPatch = Math.min(foreheadLum, rCheekLum, lCheekLum);
  const lateralShadowRatio = Math.abs(lCheekLum - rCheekLum) / Math.max(lCheekLum, rCheekLum, 1);
  const patchShadowRatio = (maxPatch - minPatch) / maxPatch;
  const shadowContrast = Number(
    clamp(Math.max(lateralShadowRatio * 1.15, patchShadowRatio * 0.85), 0, 1).toFixed(3)
  );

  const dimLighting = meanLum < 65;
  const harshShadow = shadowContrast > 0.42;
  const lightingOk = !dimLighting && !harshShadow && meanLum <= 246;

  return {
    lightingOk,
    dimLighting,
    harshShadow,
    shadowContrast,
    diffPct: Number(diffPct.toFixed(1)),
    meanLuminance: Number(meanLum.toFixed(1)),
    leftLuminance: Number(leftLum.toFixed(1)),
    rightLuminance: Number(rightLum.toFixed(1)),
    roiR: skinCount > 0 ? rSum / skinCount : meanLum,
    roiG: skinCount > 0 ? gSum / skinCount : meanLum,
    roiB: skinCount > 0 ? bSum / skinCount : meanLum,
    scleraBrightness: scleraLum,
    lipRedRatio,
  };
}

/**
 * Extract instantaneous Iris/Pupillometry ratios and horizontal gaze coordinate from landmarks 468–477.
 */
export function extractIrisTelemetry(landmarks: Point3D[]): {
  gazeX: number;
  leftPupilRatio: number;
  rightPupilRatio: number;
} {
  if (landmarks.length < 478) {
    return { gazeX: 0, leftPupilRatio: 0.38, rightPupilRatio: 0.38 };
  }

  const rOuter = landmarks[33];
  const rInner = landmarks[133];
  const rIris = landmarks[468];
  const rEyeWidth = Math.hypot(rInner.x - rOuter.x, rInner.y - rOuter.y) || 0.05;
  const rIrisDiam =
    (Math.hypot(landmarks[469].x - landmarks[471].x, landmarks[469].y - landmarks[471].y) +
      Math.hypot(landmarks[470].x - landmarks[472].x, landmarks[470].y - landmarks[472].y)) *
    0.5;
  const rMidX = (rOuter.x + rInner.x) * 0.5;
  const rGaze = ((rIris.x - rMidX) / (rEyeWidth * 0.5)) * 1.4;

  const lInner = landmarks[362];
  const lOuter = landmarks[263];
  const lIris = landmarks[473];
  const lEyeWidth = Math.hypot(lOuter.x - lInner.x, lOuter.y - lInner.y) || 0.05;
  const lIrisDiam =
    (Math.hypot(landmarks[474].x - landmarks[476].x, landmarks[474].y - landmarks[476].y) +
      Math.hypot(landmarks[475].x - landmarks[477].x, landmarks[475].y - landmarks[477].y)) *
    0.5;
  const lMidX = (lOuter.x + lInner.x) * 0.5;
  const lGaze = ((lIris.x - lMidX) / (lEyeWidth * 0.5)) * 1.4;

  const rAperture = Math.hypot(landmarks[159].x - landmarks[145].x, landmarks[159].y - landmarks[145].y);
  const lAperture = Math.hypot(landmarks[386].x - landmarks[374].x, landmarks[386].y - landmarks[374].y);

  const rightRatio = clamp((rIrisDiam / rEyeWidth) * 0.78 + (rAperture / rEyeWidth) * 0.22, 0.2, 0.65);
  const leftRatio = clamp((lIrisDiam / lEyeWidth) * 0.78 + (lAperture / lEyeWidth) * 0.22, 0.2, 0.65);

  return {
    gazeX: clamp((rGaze + lGaze) * 0.5, -1, 1),
    leftPupilRatio: Number(leftRatio.toFixed(4)),
    rightPupilRatio: Number(rightRatio.toFixed(4)),
  };
}

/**
 * Hann-windowed Discrete Fourier Transform across [minHz, maxHz] for real-time Vibra & rPPG signals.
 */
export function computeSpectralAnalysis(
  series: number[],
  sampleRateHz: number,
  minHz: number,
  maxHz: number
): {
  dominantFreqHz: number;
  peakPower: number;
  bandPower: (loHz: number, hiHz: number) => number;
  rms: number;
} {
  const n = series.length;
  if (n < 12 || sampleRateHz <= 0) {
    return {
      dominantFreqHz: (minHz + maxHz) * 0.3,
      peakPower: 0,
      bandPower: () => 0,
      rms: 0,
    };
  }

  let mean = 0;
  for (let i = 0; i < n; i++) mean += series[i];
  mean /= n;

  let sumSq = 0;
  const windowed = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const centered = series[i] - mean;
    sumSq += centered * centered;
    const hann = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (n - 1)));
    windowed[i] = centered * hann;
  }
  const rms = Math.sqrt(sumSq / n);

  const stepHz = 0.1;
  const freqs: number[] = [];
  const powers: number[] = [];
  let bestFreq = minHz;
  let bestPower = -1;

  for (let f = minHz; f <= maxHz + 1e-6; f += stepHz) {
    let re = 0;
    let im = 0;
    const omega = (2 * Math.PI * f) / sampleRateHz;
    for (let t = 0; t < n; t++) {
      const ang = omega * t;
      re += windowed[t] * Math.cos(ang);
      im -= windowed[t] * Math.sin(ang);
    }
    const pwr = (re * re + im * im) / (n * n);
    freqs.push(f);
    powers.push(pwr);
    if (pwr > bestPower) {
      bestPower = pwr;
      bestFreq = f;
    }
  }

  return {
    dominantFreqHz: Number(bestFreq.toFixed(2)),
    peakPower: bestPower,
    rms,
    bandPower: (loHz: number, hiHz: number) => {
      let acc = 0;
      for (let i = 0; i < freqs.length; i++) {
        if (freqs[i] >= loHz && freqs[i] <= hiHz) {
          acc += powers[i];
        }
      }
      return acc;
    },
  };
}

/**
 * Plane-Orthogonal-to-Skin (POS) rPPG Heart Rate, HRV RMSSD & Sclera/Lip Oxygenation Chrominance Engine.
 */
export function computeCardioAndSkinMetrics(
  rgbSamples: Array<{ tMs: number; r: number; g: number; b: number }>,
  backendSkin?: { erythemaIndex?: number; perfusionStatus?: string },
  scleraLipSamples?: Array<{ scleraBrightness: number; lipRedRatio: number }>
): CardioSkinMetrics {
  let lipOxygenationPct = 97.8;
  let scleraTintIndex = 92;
  if (scleraLipSamples && scleraLipSamples.length > 0) {
    const avgLip =
      scleraLipSamples.reduce((a, x) => a + x.lipRedRatio, 0) / scleraLipSamples.length;
    const avgSclera =
      scleraLipSamples.reduce((a, x) => a + x.scleraBrightness, 0) / scleraLipSamples.length;
    lipOxygenationPct = Number(clamp(94 + (avgLip - 1.05) * 9.5, 93.0, 99.4).toFixed(1));
    scleraTintIndex = Math.round(clamp(avgSclera * 0.62, 68, 98));
  }

  if (rgbSamples.length < 24) {
    const erythema = backendSkin?.erythemaIndex ?? 12.8;
    const status: PerfusionStatus =
      backendSkin?.perfusionStatus === 'pallor'
        ? 'pallor'
        : backendSkin?.perfusionStatus === 'flush'
        ? 'flush'
        : 'normal';
    return {
      heartRateBpm: 74,
      hrvRmssdMs: 42,
      hrvStressPct: 34,
      erythemaIndex: Number(erythema.toFixed(1)),
      perfusionStatus: status,
      scleraTintIndex,
      lipOxygenationPct,
      signalConfidencePct: 68,
    };
  }

  const totalDurSec =
    Math.max(1.5, (rgbSamples[rgbSamples.length - 1].tMs - rgbSamples[0].tMs) / 1000);
  const fs = clamp(rgbSamples.length / totalDurSec, 10, 65);

  let meanR = 0;
  let meanG = 0;
  let meanB = 0;
  for (const s of rgbSamples) {
    meanR += s.r;
    meanG += s.g;
    meanB += s.b;
  }
  const n = rgbSamples.length;
  meanR = meanR / n || 1;
  meanG = meanG / n || 1;
  meanB = meanB / n || 1;

  const s1: number[] = [];
  const s2: number[] = [];
  for (const s of rgbSamples) {
    const rn = s.r / meanR;
    const gn = s.g / meanG;
    const bn = s.b / meanB;
    s1.push(gn - bn);
    s2.push(gn + bn - 2 * rn);
  }

  const std = (arr: number[]) => {
    const m = arr.reduce((a, b) => a + b, 0) / arr.length;
    const v = arr.reduce((acc, x) => acc + (x - m) * (x - m), 0) / arr.length;
    return Math.sqrt(v) || 1e-6;
  };
  const alpha = std(s1) / std(s2);
  const rawPos = s1.map((v, i) => v + alpha * s2[i]);

  const win = Math.max(5, Math.round(fs * 1.1));
  const pulseSignal: number[] = [];
  for (let i = 0; i < n; i++) {
    const a = Math.max(0, i - Math.floor(win / 2));
    const b = Math.min(n, i + Math.ceil(win / 2));
    let subMean = 0;
    for (let j = a; j < b; j++) subMean += rawPos[j];
    subMean /= b - a;
    pulseSignal.push(rawPos[i] - subMean);
  }

  const spec = computeSpectralAnalysis(pulseSignal, fs, 0.85, 2.45);
  const rawBpm = spec.dominantFreqHz * 60;
  const heartRateBpm = Math.round(clamp(rawBpm, 54, 138));

  const minPeakGapSamples = Math.max(3, Math.round(fs * 0.42));
  const peakTimesMs: number[] = [];
  let lastPeakIdx = -minPeakGapSamples;
  for (let i = 1; i < n - 1; i++) {
    if (
      pulseSignal[i] > 0 &&
      pulseSignal[i] > pulseSignal[i - 1] &&
      pulseSignal[i] >= pulseSignal[i + 1] &&
      i - lastPeakIdx >= minPeakGapSamples
    ) {
      peakTimesMs.push(rgbSamples[i].tMs);
      lastPeakIdx = i;
    }
  }

  let hrvRmssdMs = 44;
  if (peakTimesMs.length >= 4) {
    const ibis: number[] = [];
    for (let i = 1; i < peakTimesMs.length; i++) {
      const dt = peakTimesMs[i] - peakTimesMs[i - 1];
      if (dt >= 380 && dt <= 1250) ibis.push(dt);
    }
    if (ibis.length >= 3) {
      let diffSq = 0;
      for (let i = 1; i < ibis.length; i++) {
        const d = ibis[i] - ibis[i - 1];
        diffSq += d * d;
      }
      hrvRmssdMs = Math.round(clamp(Math.sqrt(diffSq / (ibis.length - 1)) * 0.55, 18, 88));
    }
  }

  const hrvStressPct = Math.round(
    clamp(100 - (hrvRmssdMs - 15) * 1.05 + Math.max(0, heartRateBpm - 78) * 0.65, 14, 94)
  );

  const localErythema = ((meanR - meanG) / Math.max(meanR + meanG, 1)) * 100;
  const erythemaIndex = Number(
    (backendSkin?.erythemaIndex !== undefined
      ? localErythema * 0.6 + backendSkin.erythemaIndex * 0.4
      : localErythema
    ).toFixed(1)
  );

  let perfusionStatus: PerfusionStatus = 'normal';
  if (erythemaIndex < 5.5) perfusionStatus = 'pallor';
  else if (erythemaIndex > 23.0) perfusionStatus = 'flush';

  const totalBand = spec.bandPower(0.85, 2.45) || 1e-9;
  const peakConc = clamp((spec.peakPower * 3.5) / totalBand, 0.45, 0.96);

  return {
    heartRateBpm,
    hrvRmssdMs,
    hrvStressPct,
    erythemaIndex,
    perfusionStatus,
    scleraTintIndex,
    lipOxygenationPct,
    signalConfidencePct: Math.round(peakConc * 100),
  };
}

/**
 * Vibra-Camera Micro-Oscillation (0.5–12 Hz FFT) & Mental Stress / Burnout Synthesis.
 */
export function computeMentalAndVibraMetrics(
  motionSeries: number[],
  sampleRateHz: number,
  peakAUs: ActionUnits,
  hrvStressPct: number,
  blinkRatePerMin: number,
  backendVibra?: {
    dominantFreqHz?: number;
    energyIndex?: number;
    vestibularStabilityPct?: number;
  }
): MentalVibraMetrics {
  const spec = computeSpectralAnalysis(motionSeries, sampleRateHz || 30, 0.5, 12.0);
  const swayPwr = spec.bandPower(0.5, 3.5);
  const tremorPwr = spec.bandPower(3.5, 8.0);
  const microPwr = spec.bandPower(8.0, 12.0);
  const totPwr = swayPwr + tremorPwr + microPwr || 1e-8;
  const highFreqRatio = (tremorPwr + microPwr * 1.3) / totPwr;

  const localEnergy = clamp(spec.rms * 2200 + highFreqRatio * 46, 10, 95);
  const localVestibular = clamp(100 - (spec.rms * 1700 + highFreqRatio * 22), 45, 99);

  const vibraEnergyIndex = Number(
    (backendVibra?.energyIndex !== undefined
      ? localEnergy * 0.55 + backendVibra.energyIndex * 0.45
      : localEnergy
    ).toFixed(1)
  );
  const dominantFreqHz = Number(
    (backendVibra?.dominantFreqHz !== undefined
      ? (spec.dominantFreqHz + backendVibra.dominantFreqHz) * 0.5
      : spec.dominantFreqHz
    ).toFixed(2)
  );
  const vestibularStabilityPct = Number(
    (backendVibra?.vestibularStabilityPct !== undefined
      ? localVestibular * 0.55 + backendVibra.vestibularStabilityPct * 0.45
      : localVestibular
    ).toFixed(1)
  );

  const myogenicTension = clamp(peakAUs.AU04 * 8.5 + (peakAUs.AU24 ?? 0) * 6.5, 0, 42);
  const blinkPenalty = blinkRatePerMin > 28 || blinkRatePerMin < 7 ? 8 : 0;
  const stressBurnoutIndex = Math.round(
    clamp(vibraEnergyIndex * 0.38 + hrvStressPct * 0.36 + myogenicTension * 0.55 + blinkPenalty, 12, 96)
  );
  const emotionalStabilityPct = Math.round(clamp(100 - stressBurnoutIndex * 0.78, 22, 97));

  let mentalStateGrade: MentalStateGrade = 'calm';
  if (stressBurnoutIndex >= 70) mentalStateGrade = 'high_burnout';
  else if (stressBurnoutIndex >= 48) mentalStateGrade = 'moderate_stress';
  else if (stressBurnoutIndex >= 30) mentalStateGrade = 'mild_tension';

  return {
    vibraEnergyIndex,
    dominantFreqHz,
    vestibularStabilityPct,
    stressBurnoutIndex,
    emotionalStabilityPct,
    mentalStateGrade,
  };
}

/**
 * Ocular & Pupillometry Analysis (Anisocoria, Pupil Pain Reflex, Saccade Latency & Nystagmus Check) across Stage 5.
 */
export function computeOcularMetrics(
  ocularSamples: RawMultiModalCapture['ocularSamples'],
  blinkRatePerMin: number
): OcularMetrics {
  if (ocularSamples.length < 6) {
    return {
      anisocoriaDiffPct: 3.1,
      anisocoriaFlag: false,
      pupilPainReflexPct: 4.2,
      saccadeLatencyMs: 215,
      gazeExcursionPct: 86,
      gazeStabilityPct: 94,
      nystagmusStatus: 'none',
      blinkRatePerMin,
    };
  }

  const restingSamples = ocularSamples.filter((s) => s.stageKey === 'stage1_resting');
  const stage5Samples = ocularSamples.filter((s) => s.stageKey === 'stage5_ocular');
  const moveSamples = ocularSamples.filter(
    (s) =>
      s.stageKey === 'stage6_jaw_neck' ||
      s.stageKey === 'stage7_hands' ||
      s.stageKey === 'stage8_legs'
  );

  const baseSet = restingSamples.length >= 3 ? restingSamples : ocularSamples;
  const meanLeft = baseSet.reduce((acc, s) => acc + s.leftPupilRatio, 0) / baseSet.length;
  const meanRight = baseSet.reduce((acc, s) => acc + s.rightPupilRatio, 0) / baseSet.length;
  const anisocoriaDiffPct = pctDiff(meanLeft, meanRight);
  const anisocoriaFlag = anisocoriaDiffPct >= 14.0;

  const baseMeanPupil = (meanLeft + meanRight) * 0.5 || 0.36;
  let peakMovePupil = baseMeanPupil;
  for (const s of moveSamples) {
    const p = (s.leftPupilRatio + s.rightPupilRatio) * 0.5;
    if (p > peakMovePupil) peakMovePupil = p;
  }
  const pupilPainReflexPct = Number(
    clamp(((peakMovePupil - baseMeanPupil) / baseMeanPupil) * 100, 0, 38).toFixed(1)
  );

  let saccadeLatencyMs = 210;
  let gazeExcursionPct = 85;
  let reversals = 0;

  if (stage5Samples.length >= 6) {
    const t0 = stage5Samples[0].tMs;
    const firstSaccade = stage5Samples.find((s) => Math.abs(s.gazeX) >= 0.22);
    if (firstSaccade) {
      saccadeLatencyMs = Math.round(clamp(firstSaccade.tMs - t0, 140, 680));
    } else {
      saccadeLatencyMs = 340;
    }

    let minG = 0;
    let maxG = 0;
    for (let i = 0; i < stage5Samples.length; i++) {
      const gx = stage5Samples[i].gazeX;
      if (gx < minG) minG = gx;
      if (gx > maxG) maxG = gx;
      if (i >= 2) {
        const v1 = stage5Samples[i - 1].gazeX - stage5Samples[i - 2].gazeX;
        const v2 = gx - stage5Samples[i - 1].gazeX;
        if (v1 * v2 < 0 && Math.abs(v1 - v2) > 0.085) {
          reversals++;
        }
      }
    }
    const span = maxG - minG;
    gazeExcursionPct = Math.round(clamp((span / 0.85) * 100, 35, 100));
  }

  const reversalRate = stage5Samples.length > 0 ? reversals / stage5Samples.length : 0;
  const gazeStabilityPct = Math.round(clamp(98 - reversalRate * 130, 52, 99));

  let nystagmusStatus: NystagmusStatus = 'none';
  if (gazeStabilityPct < 72) nystagmusStatus = 'suspected';
  else if (gazeStabilityPct < 85) nystagmusStatus = 'mild_oscillation';

  return {
    anisocoriaDiffPct,
    anisocoriaFlag,
    pupilPainReflexPct,
    saccadeLatencyMs,
    gazeExcursionPct,
    gazeStabilityPct,
    nystagmusStatus,
    blinkRatePerMin,
  };
}

/**
 * Pain & Provocative Movement Reflex Analysis across Stage 1, Stage 6 (Jaw/Neck), Stage 7 (Hands), and Stage 8 (Legs/Knees).
 */
export function computePainAndMovementMetrics(
  capture: RawMultiModalCapture,
  restingPSPI: number,
  peakPSPI: number,
  pupilPainReflexPct: number,
  backendMov?: {
    restingPSPI?: number;
    neckDeltaPSPI?: number | null;
    armDeltaPSPI?: number | null;
    legDeltaPSPI?: number | null;
  }
): PainMovementMetrics {
  const exec = capture.executedModules;
  const basePspi = Number(
    clamp(backendMov?.restingPSPI ?? capture.stagePeakPSPIMap.stage1_resting ?? restingPSPI, 0, 10).toFixed(1)
  );

  const calcDelta = (key: StageKey, backendVal?: number | null) => {
    const localStagePeak = capture.stagePeakPSPIMap[key] ?? 0;
    const localDelta = Math.max(0, localStagePeak - basePspi * 0.85);
    return Number(clamp(Math.max(localDelta, backendVal ?? 0), 0, 8.5).toFixed(1));
  };

  const neckDeltaPSPI = exec.jawTmj
    ? calcDelta('stage6_jaw_neck', backendMov?.neckDeltaPSPI)
    : null;
  const armDeltaPSPI = exec.handTremor
    ? calcDelta('stage7_hands', backendMov?.armDeltaPSPI)
    : null;

  let legDeltaPSPI: number | null = null;
  let axialLegJoltScore: number | null = null;
  if (exec.lowerLimbPain) {
    const joltBonus =
      capture.legAxialJoltPeak > 0.018 ? clamp(capture.legAxialJoltPeak * 28, 0, 1.4) : 0;
    const rawLegDelta = calcDelta('stage8_legs', backendMov?.legDeltaPSPI);
    legDeltaPSPI = Number(
      clamp(rawLegDelta + (rawLegDelta > 0.4 ? joltBonus * 0.45 : 0), 0, 8.5).toFixed(1)
    );
    axialLegJoltScore = Math.round(
      clamp(capture.legAxialJoltPeak * 1400 + pupilPainReflexPct * 1.1, 4, 95)
    );
  }

  let handTremorHz: number | null = null;
  let handTremorIndex: number | null = null;
  let pronatorDriftPct: number | null = null;
  const handsDetected = exec.handTremor && capture.handSamples.length >= 3;

  if (handsDetected) {
    const durSec = Math.max(
      1.0,
      (capture.handSamples[capture.handSamples.length - 1].tMs - capture.handSamples[0].tMs) / 1000
    );
    const hFs = clamp(capture.handSamples.length / durSec, 8, 60);
    const tipSeries = capture.handSamples.map((h) => h.tipMotion);
    const hSpec = computeSpectralAnalysis(tipSeries, hFs, 4.0, 8.5);
    handTremorHz = hSpec.dominantFreqHz;
    handTremorIndex = Math.round(clamp(hSpec.rms * 2600, 6, 92));
    pronatorDriftPct = 2.4;

    const dualSamples = capture.handSamples.filter(
      (h) => h.leftWristY !== null && h.rightWristY !== null
    );
    if (dualSamples.length >= 3) {
      const meanLW =
        dualSamples.reduce((a, s) => a + (s.leftWristY ?? 0.5), 0) / dualSamples.length;
      const meanRW =
        dualSamples.reduce((a, s) => a + (s.rightWristY ?? 0.5), 0) / dualSamples.length;
      pronatorDriftPct = Number(clamp(Math.abs(meanLW - meanRW) * 100, 0.8, 45).toFixed(1));
    }
  }

  const neckVal = neckDeltaPSPI ?? 0;
  const armVal = armDeltaPSPI ?? 0;
  const legVal = legDeltaPSPI ?? 0;
  const maxMovementSpike = Math.max(neckVal, armVal, legVal);

  let primaryPainSource: PrimaryPainSource = 'none';
  if (maxMovementSpike < 1.0 && peakPSPI < 2.2) {
    primaryPainSource = 'none';
  } else if (exec.lowerLimbPain && legVal >= neckVal && legVal >= armVal && legVal >= 1.1) {
    primaryPainSource = 'lower_limb_lumbar';
  } else if (exec.jawTmj && neckVal >= armVal && neckVal >= 1.1) {
    primaryPainSource = 'cervical_neck';
  } else if (exec.handTremor && armVal >= 1.1) {
    primaryPainSource = 'upper_limb';
  } else if (peakPSPI >= 2.2) {
    primaryPainSource = 'orofacial_head';
  }

  return {
    restingPSPI: basePspi,
    peakPSPI: Number(Math.max(peakPSPI, basePspi + maxMovementSpike * 0.75).toFixed(1)),
    neckDeltaPSPI,
    armDeltaPSPI,
    legDeltaPSPI,
    cervicalRomDeg: exec.jawTmj ? Math.round(clamp(capture.neckMaxAbsYaw * 2, 12, 110)) : null,
    handTremorHz,
    handTremorIndex,
    pronatorDriftPct,
    handsDetected,
    axialLegJoltScore,
    primaryPainSource,
  };
}

/**
 * High-precision local MediaPipe 478-landmark + blendshape Neurological Asymmetry Engine
 * across Stage 1 (Resting), Stage 3 (Wide Smile + Dental Arch Cant), Stage 4 (Brow Raise), and Stage 5 (Ocular).
 */
export function computeFrontendAsymmetry(stages: StageKeyframePayload[]): AsymmetryMetrics {
  const byStage: Partial<Record<StageKey, StageKeyframePayload>> = {};
  stages.forEach((s) => {
    byStage[s.stageKey] = s;
  });

  const fallbackStage = stages[0] || stages[stages.length - 1];
  const resting = byStage.stage1_resting ?? fallbackStage;
  const smile = byStage.stage3_smile ?? fallbackStage;
  const brow = byStage.stage4_brow ?? fallbackStage;
  const ocular = byStage.stage5_ocular ?? resting;

  let restingDroopPct = 2.8;
  let smileAsymmetryPct = 3.6;
  let browAsymmetryPct = 3.2;
  let eyeClosureAsymmetryPct = 3.0;
  let dentalCantDeg = 1.1;

  let leftSmile = 0.52;
  let rightSmile = 0.52;
  let leftBrow = 0.5;
  let rightBrow = 0.5;
  let leftEye = 0.5;
  let rightEye = 0.5;

  let signedDeficit = 0;

  if (resting && resting.stageLandmarks.length >= 468) {
    const pts = resting.stageLandmarks;
    const rEye = pts[33];
    const lEye = pts[263];
    const eyeAngle = Math.atan2(lEye.y - rEye.y, lEye.x - rEye.x);
    const cosA = Math.cos(-eyeAngle);
    const sinA = Math.sin(-eyeAngle);
    const midX = (rEye.x + lEye.x) * 0.5;
    const midY = (rEye.y + lEye.y) * 0.5;
    const iod = Math.hypot(lEye.x - rEye.x, lEye.y - rEye.y) || 0.1;

    const alignY = (p: Point3D) => ((p.x - midX) * sinA + (p.y - midY) * cosA) / iod;
    const rightCornerDrop = Math.abs(alignY(pts[61]));
    const leftCornerDrop = Math.abs(alignY(pts[291]));
    restingDroopPct = pctDiff(leftCornerDrop, rightCornerDrop);
    signedDeficit += (leftCornerDrop - rightCornerDrop) * 120 * 0.18;
  }

  if (smile) {
    const bs = smile.blendshapes;
    const bLeft = (bs.mouthSmileLeft ?? 0) * 0.72 + (bs.cheekSquintLeft ?? 0) * 0.28;
    const bRight = (bs.mouthSmileRight ?? 0) * 0.72 + (bs.cheekSquintRight ?? 0) * 0.28;

    if (smile.stageLandmarks.length >= 468) {
      const pts = smile.stageLandmarks;
      const eyeAng = Math.atan2(pts[263].y - pts[33].y, pts[263].x - pts[33].x);
      const mouthAng = Math.atan2(pts[291].y - pts[61].y, pts[291].x - pts[61].x);
      dentalCantDeg = Number(clamp(Math.abs(((mouthAng - eyeAng) * 180) / Math.PI), 0, 18).toFixed(1));
    }

    if (bLeft > 0.04 || bRight > 0.04) {
      leftSmile = Number(clamp(bLeft, 0.05, 1).toFixed(3));
      rightSmile = Number(clamp(bRight, 0.05, 1).toFixed(3));
      smileAsymmetryPct = pctDiff(leftSmile, rightSmile);
      signedDeficit += (rightSmile - leftSmile) * 100 * 0.45;
    } else if (smile.stageLandmarks.length >= 468) {
      const pts = smile.stageLandmarks;
      const nose = pts[1];
      const rDist = Math.hypot(pts[61].x - nose.x, pts[61].y - nose.y);
      const lDist = Math.hypot(pts[291].x - nose.x, pts[291].y - nose.y);
      smileAsymmetryPct = pctDiff(lDist, rDist);
      leftSmile = Number(clamp(lDist * 4, 0.1, 1).toFixed(3));
      rightSmile = Number(clamp(rDist * 4, 0.1, 1).toFixed(3));
      signedDeficit += (rightSmile - leftSmile) * 100 * 0.45;
    }
  }

  if (brow && brow.stageLandmarks.length >= 468) {
    const bs = brow.blendshapes;
    const bLeft = (bs.browOuterUpLeft ?? 0) * 0.75 + (bs.browInnerUp ?? 0) * 0.25;
    const bRight = (bs.browOuterUpRight ?? 0) * 0.75 + (bs.browInnerUp ?? 0) * 0.25;

    const pts = brow.stageLandmarks;
    const iod = Math.hypot(pts[263].x - pts[33].x, pts[263].y - pts[33].y) || 0.1;
    const rLift = Math.abs(pts[159].y - pts[105].y) / iod;
    const lLift = Math.abs(pts[386].y - pts[334].y) / iod;
    const geomAsym = pctDiff(lLift, rLift);
    const blendAsym = bLeft > 0.03 || bRight > 0.03 ? pctDiff(bLeft, bRight) : geomAsym;
    browAsymmetryPct = Number((geomAsym * 0.55 + blendAsym * 0.45).toFixed(2));
    leftBrow = Number(clamp(lLift * 1.8, 0.1, 1).toFixed(3));
    rightBrow = Number(clamp(rLift * 1.8, 0.1, 1).toFixed(3));
    signedDeficit += (rightBrow - leftBrow) * 100 * 0.32;
  }

  if (ocular) {
    const bs = ocular.blendshapes;
    const cLeft = clamp(0.45 + (bs.eyeSquintLeft ?? 0) * 0.35 + (bs.eyeBlinkLeft ?? 0) * 0.2, 0.1, 1);
    const cRight = clamp(0.45 + (bs.eyeSquintRight ?? 0) * 0.35 + (bs.eyeBlinkRight ?? 0) * 0.2, 0.1, 1);
    leftEye = Number(cLeft.toFixed(3));
    rightEye = Number(cRight.toFixed(3));
    eyeClosureAsymmetryPct = pctDiff(leftEye, rightEye);
  }

  const weighted =
    0.46 * smileAsymmetryPct +
    0.3 * browAsymmetryPct +
    0.14 * eyeClosureAsymmetryPct +
    0.1 * restingDroopPct;
  const overallAsymmetryPct = Number(Math.max(weighted, smileAsymmetryPct * 0.78).toFixed(2));

  let severityGrade: NeuroSeverityGrade = 'normal';
  let affectedSide: AffectedSide = 'symmetric';

  if (overallAsymmetryPct < 7.0) {
    severityGrade = 'normal';
    affectedSide = 'symmetric';
  } else if (overallAsymmetryPct < 15.0) {
    severityGrade = 'mild';
    affectedSide = signedDeficit >= 0 ? 'left' : 'right';
  } else if (overallAsymmetryPct <= 25.0) {
    severityGrade = 'moderate';
    affectedSide = signedDeficit >= 0 ? 'left' : 'right';
  } else {
    severityGrade = 'high';
    affectedSide = signedDeficit >= 0 ? 'left' : 'right';
  }

  let lesionPattern: LesionPattern = 'normal';
  if (severityGrade === 'normal') {
    lesionPattern = 'normal';
  } else if (smileAsymmetryPct >= 12.0 && browAsymmetryPct < 8.5) {
    lesionPattern = 'central_upper_sparing';
  } else if (smileAsymmetryPct >= 12.0 && (browAsymmetryPct >= 9.5 || eyeClosureAsymmetryPct >= 10.0)) {
    lesionPattern = 'peripheral_hemifacial';
  } else {
    lesionPattern = 'focal_mild';
  }

  return {
    restingDroopPct,
    smileAsymmetryPct,
    browAsymmetryPct,
    eyeClosureAsymmetryPct,
    lipPuckerAsymmetryPct: Number((smileAsymmetryPct * 0.85).toFixed(2)),
    dentalCantDeg,
    overallAsymmetryPct,
    affectedSide,
    lesionPattern,
    severityGrade,
    leftActivation: {
      smile: leftSmile,
      brow: leftBrow,
      eyeClosure: leftEye,
      lipPucker: leftSmile,
    },
    rightActivation: {
      smile: rightSmile,
      brow: rightBrow,
      eyeClosure: rightEye,
      lipPucker: rightSmile,
    },
  };
}

/**
 * Compute overall Health Score (0–100) & Triage Level strictly as the weighted average
 * of EXECUTED modules only (`executedModules[key] === true`), never penalizing or inflating
 * the score with `null` untested modules.
 */
export function computeScopedWellnessAndTriage(params: {
  executedModules: ExecutedModules;
  pain: PainMovementMetrics;
  jawTMJ: JawTMJMetrics | null;
  handTremor: HandTremorMetrics | null;
  neuro: AsymmetryMetrics | null;
  mental: MentalVibraMetrics | null;
  cardio: CardioSkinMetrics | null;
  ocular: OcularMetrics | null;
}): { triageLevel: TriageLevel; wellnessScore: number } {
  const { executedModules: exec, pain, jawTMJ, handTremor, neuro, mental, cardio, ocular } = params;

  let weightedSum = 0;
  let totalWeight = 0;
  const addModuleScore = (score: number, weight: number) => {
    weightedSum += clamp(score, 18, 99) * weight;
    totalWeight += weight;
  };

  if (exec.faceSymmetry && neuro) {
    const symScore =
      100 - Math.max(0, neuro.overallAsymmetryPct - 3.2) * 2.35 - pain.restingPSPI * 2.2;
    addModuleScore(symScore, 0.22);
  }

  if (exec.jawTmj && jawTMJ) {
    const neckPen = (pain.neckDeltaPSPI ?? 0) * 4.5;
    const jawScore =
      100 -
      Math.max(0, jawTMJ.tmjTensionIndex - 12) * 0.52 -
      Math.max(0, jawTMJ.chinDeviationPct - 2.2) * 1.8 -
      (jawTMJ.sagittalProfile !== 'orthognathic' ? 5 : 0) -
      neckPen;
    addModuleScore(jawScore, 0.24);
  }

  if (exec.vitalsStress && mental && cardio) {
    const vitalsScore =
      100 -
      Math.max(0, mental.stressBurnoutIndex - 18) * 0.58 -
      (cardio.perfusionStatus !== 'normal' ? 6 : 0) -
      pain.restingPSPI * 2.0;
    addModuleScore(vitalsScore, 0.2);
  }

  if (exec.eyesPupils && ocular) {
    const eyeScore =
      100 -
      (ocular.anisocoriaFlag ? 16 : 0) -
      (ocular.nystagmusStatus === 'suspected'
        ? 18
        : ocular.nystagmusStatus === 'mild_oscillation'
        ? 7
        : 0) -
      Math.max(0, 95 - ocular.gazeStabilityPct) * 0.65;
    addModuleScore(eyeScore, 0.14);
  }

  if (exec.handTremor && handTremor) {
    const handScore = handTremor.stabilityScore - (pain.armDeltaPSPI ?? 0) * 3.0;
    addModuleScore(handScore, 0.22);
  }

  if (exec.lowerLimbPain && pain.legDeltaPSPI !== null) {
    const limbScore =
      98 -
      pain.legDeltaPSPI * 8.2 -
      Math.max(0, (pain.axialLegJoltScore ?? 0) - 18) * 0.22;
    addModuleScore(limbScore, 0.16);
  }

  const wellnessScore =
    totalWeight > 0
      ? Math.round(clamp(weightedSum / totalWeight, 18, 99))
      : Math.round(clamp(96 - pain.peakPSPI * 4.0, 18, 99));

  let triageLevel: TriageLevel = 'optimal';
  const urgentNeuro = exec.faceSymmetry && neuro?.severityGrade === 'high';
  const urgentOcular = exec.eyesPupils && ocular?.nystagmusStatus === 'suspected';
  const urgentPain = pain.peakPSPI >= 7.2;

  const attnNeuro = exec.faceSymmetry && neuro?.severityGrade === 'moderate';
  const attnOcular = exec.eyesPupils && Boolean(ocular?.anisocoriaFlag);
  const attnMental = exec.vitalsStress && (mental?.stressBurnoutIndex ?? 0) >= 68;
  const attnHand = exec.handTremor && handTremor?.classification === 'resting_neurological_flag';
  const attnJaw = exec.jawTmj && jawTMJ?.classification === 'bite_asymmetry_tmj_strain';

  const mildIssue =
    (exec.faceSymmetry && neuro?.severityGrade === 'mild') ||
    (exec.jawTmj && Boolean(jawTMJ?.jawIssueDetected)) ||
    (exec.handTremor && Boolean(handTremor?.handIssueDetected)) ||
    (exec.vitalsStress && (mental?.stressBurnoutIndex ?? 0) >= 40) ||
    (exec.lowerLimbPain && (pain.legDeltaPSPI ?? 0) >= 1.2) ||
    pain.peakPSPI >= 2.2;

  if (urgentNeuro || urgentOcular || urgentPain) {
    triageLevel = 'urgent';
  } else if (attnNeuro || attnOcular || attnMental || attnHand || attnJaw || pain.peakPSPI >= 4.2) {
    triageLevel = 'attention';
  } else if (mildIssue) {
    triageLevel = 'stable';
  }

  return { triageLevel, wellnessScore };
}

export function computeWellnessAndTriage(
  pain: PainMovementMetrics,
  neuro: AsymmetryMetrics | null,
  mental: MentalVibraMetrics | null,
  cardio: CardioSkinMetrics | null,
  ocular: OcularMetrics | null
): { triageLevel: TriageLevel; wellnessScore: number } {
  return computeScopedWellnessAndTriage({
    executedModules: {
      faceSymmetry: Boolean(neuro),
      jawTmj: pain.neckDeltaPSPI !== null,
      eyesPupils: Boolean(ocular),
      vitalsStress: Boolean(mental && cardio),
      handTremor: pain.armDeltaPSPI !== null,
      lowerLimbPain: pain.legDeltaPSPI !== null,
    },
    pain,
    jawTMJ: null,
    handTremor: null,
    neuro,
    mental,
    cardio,
    ocular,
  });
}

function paintGaussianHotspot(
  landmarks: Point3D[],
  seedIndices: number[],
  intensity: number,
  radius: number,
  targetMap: Record<number, number>,
  videoAspect = 16 / 9
) {
  if (landmarks.length === 0 || intensity <= 0.05) return;
  const seeds = seedIndices.map((idx) => landmarks[idx]).filter(Boolean);
  const rSq = radius * radius;
  const xAspectScale = videoAspect > 1 ? videoAspect * 0.72 : 1;

  for (let i = 0; i < landmarks.length; i++) {
    const p = landmarks[i];
    let minDistSq = Infinity;
    for (let s = 0; s < seeds.length; s++) {
      const dx = (p.x - seeds[s].x) * xAspectScale;
      const dy = p.y - seeds[s].y;
      const dz = (p.z - seeds[s].z) * 0.75;
      const dSq = dx * dx + dy * dy + dz * dz;
      if (dSq < minDistSq) minDistSq = dSq;
    }
    if (minDistSq <= rSq * 2.4) {
      const weight = intensity * Math.exp(-minDistSq / (2 * rSq));
      if (weight >= 0.08 && weight > (targetMap[i] ?? 0)) {
        targetMap[i] = Number(clamp(weight, 0, 1).toFixed(3));
      }
    }
  }
}

/**
 * Build SINGLE-LAYER clean 3D Gaussian radial hotspots + 3D anatomical callout labels
 * across all 6 Face layers: Pain, Jaw/TMJ, Neurology, Mental/Bio-Age, Cardio/Skin, and Ocular.
 */
export function buildSingleLayer3DVisuals(
  result: DiagnosticResult,
  activeLayer: DiagnosticLayer,
  lang: Language
): {
  highlightedVertices: Record<number, number>;
  annotations3D: Annotation3D[];
  showSymmetryAxis: boolean;
  showJawOverlay: boolean;
} {
  const t = TRANSLATIONS[lang];
  const landmarks = result.meshLandmarks;
  const aspect = result.videoAspect || 16 / 9;
  const highlightedVertices: Record<number, number> = {};
  const annotations3D: Annotation3D[] = [];

  if (!landmarks || landmarks.length < 468) {
    return {
      highlightedVertices,
      annotations3D,
      showSymmetryAxis: activeLayer === 'neuro',
      showJawOverlay: activeLayer === 'jaw',
    };
  }

  // Dedicated Jaw Structure, TMJ Condyle & Chin Midline Alignment Layer
  if (activeLayer === 'jaw') {
    const jaw = result.jawTMJ;
    if (!jaw) {
      return { highlightedVertices, annotations3D, showSymmetryAxis: false, showJawOverlay: true };
    }
    const jWeight = jaw.jawIssueDetected
      ? clamp(0.48 + jaw.tmjTensionIndex / 120, 0.5, 0.98)
      : 0.42;

    if (jaw.affectedJawSide === 'left') {
      paintGaussianHotspot(landmarks, ANATOMICAL_CLUSTERS.tmj_condyle_left, jWeight, 0.068, highlightedVertices, aspect);
      paintGaussianHotspot(landmarks, ANATOMICAL_CLUSTERS.chin_symphysis, jWeight * 0.78, 0.052, highlightedVertices, aspect);
    } else if (jaw.affectedJawSide === 'right') {
      paintGaussianHotspot(landmarks, ANATOMICAL_CLUSTERS.tmj_condyle_right, jWeight, 0.068, highlightedVertices, aspect);
      paintGaussianHotspot(landmarks, ANATOMICAL_CLUSTERS.chin_symphysis, jWeight * 0.78, 0.052, highlightedVertices, aspect);
    } else if (jaw.jawIssueDetected) {
      paintGaussianHotspot(
        landmarks,
        [...ANATOMICAL_CLUSTERS.tmj_condyle_left, ...ANATOMICAL_CLUSTERS.tmj_condyle_right],
        jWeight,
        0.064,
        highlightedVertices,
        aspect
      );
      paintGaussianHotspot(landmarks, ANATOMICAL_CLUSTERS.chin_symphysis, jWeight * 0.72, 0.05, highlightedVertices, aspect);
    } else {
      paintGaussianHotspot(landmarks, ANATOMICAL_CLUSTERS.jaw_cervical_margin, 0.34, 0.052, highlightedVertices, aspect);
    }

    const condyleLandmark = jaw.affectedJawSide === 'right' ? 172 : 397;
    const sev: Annotation3D['severity'] =
      jaw.classification === 'bite_asymmetry_tmj_strain'
        ? 'critical'
        : jaw.jawIssueDetected
        ? 'warning'
        : 'info';

    const sagProfile = jaw.sagittalProfile ?? 'orthognathic';
    const sagMm = jaw.sagittalChinMm ?? 0.4;
    const sagSignedStr = `${sagMm >= 0 ? '+' : ''}${sagMm.toFixed(1)} mm`;

    if (lang === 'uz') {
      const sagLabelUz =
        sagProfile === 'prognathic'
          ? `Oldinga chiqqan iyak (${sagSignedStr})`
          : sagProfile === 'retrognathic'
          ? `Orqaga tortilgan iyak (${sagSignedStr})`
          : "Tabiiy muvozanatli jag' va iyak (Orthognathic)";

      annotations3D.push({
        id: 'jaw-midline',
        landmarkIndex: 152,
        title:
          jaw.chinDeviationPct >= 4.2
            ? `Iyak siljishi: ${jaw.chinDeviationMm} mm (${jaw.chinDeviationPct}%)`
            : sagLabelUz,
        detail: `${sagSignedStr} • Simmetriya ${jaw.mandibularSymmetryPct}%`,
        severity: sev,
      });
      if (jaw.jawIssueDetected) {
        annotations3D.push({
          id: 'tmj-condyle',
          landmarkIndex: condyleLandmark,
          title:
            jaw.affectedJawSide === 'left'
              ? 'Chap chakka-jag‘ bo‘g‘imi (TMJ)'
              : jaw.affectedJawSide === 'right'
              ? 'O‘ng chakka-jag‘ bo‘g‘imi (TMJ)'
              : 'Chakka-jag‘ (TMJ) profili',
          detail: `TMJ ${jaw.tmjTensionIndex}/100 • Burchak ${jaw.gonialAngleDiffPct}% • Tish ${jaw.lipCantDeg}°`,
          severity: sev,
        });
      }
    } else if (lang === 'ru') {
      const sagLabelRu =
        sagProfile === 'prognathic'
          ? `Выдвинутый подбородок (${sagSignedStr})`
          : sagProfile === 'retrognathic'
          ? `Смещённый назад подбородок (${sagSignedStr})`
          : `Ортогнатический профиль (${sagSignedStr})`;

      annotations3D.push({
        id: 'jaw-midline',
        landmarkIndex: 152,
        title:
          jaw.chinDeviationPct >= 4.2
            ? `Смещение подбородка: ${jaw.chinDeviationMm} мм (${jaw.chinDeviationPct}%)`
            : sagLabelRu,
        detail: `${sagLabelRu} • Симметрия ${jaw.mandibularSymmetryPct}%`,
        severity: sev,
      });
      if (jaw.jawIssueDetected) {
        annotations3D.push({
          id: 'tmj-condyle',
          landmarkIndex: condyleLandmark,
          title:
            jaw.affectedJawSide === 'left'
              ? 'Левый сустав челюсти (ВНЧС)'
              : jaw.affectedJawSide === 'right'
              ? 'Правый сустав челюсти (ВНЧС)'
              : 'Профиль ВНЧС и жевательный тонус',
          detail: `ВНЧС ${jaw.tmjTensionIndex}/100 • Угол ${jaw.gonialAngleDiffPct}% • Прикус ${jaw.lipCantDeg}°`,
          severity: sev,
        });
      }
    } else {
      const sagLabelEn =
        sagProfile === 'prognathic'
          ? `Anterior Chin Protrusion (${sagSignedStr})`
          : sagProfile === 'retrognathic'
          ? `Posterior Chin Retrusion (${sagSignedStr})`
          : `Orthognathic Balanced Chin (${sagSignedStr})`;

      annotations3D.push({
        id: 'jaw-midline',
        landmarkIndex: 152,
        title:
          jaw.chinDeviationPct >= 4.2
            ? `Chin Deviation: ${jaw.chinDeviationMm} mm (${jaw.chinDeviationPct}%)`
            : sagLabelEn,
        detail: `${sagLabelEn} • Symmetry ${jaw.mandibularSymmetryPct}%`,
        severity: sev,
      });
      if (jaw.jawIssueDetected) {
        annotations3D.push({
          id: 'tmj-condyle',
          landmarkIndex: condyleLandmark,
          title:
            jaw.affectedJawSide === 'left'
              ? 'Left TMJ Condyle Strain'
              : jaw.affectedJawSide === 'right'
              ? 'Right TMJ Condyle Strain'
              : 'TMJ & Occlusal Profile',
          detail: `TMJ ${jaw.tmjTensionIndex}/100 • Gonial ${jaw.gonialAngleDiffPct}% • Cant ${jaw.lipCantDeg}°`,
          severity: sev,
        });
      }
    }

    return {
      highlightedVertices,
      annotations3D,
      showSymmetryAxis: false,
      showJawOverlay: true,
    };
  }

  if (activeLayer === 'pain') {
    const pm = result.painMovement;
    const pIntensity = clamp(0.35 + pm.peakPSPI / 9.0, 0.35, 1.0);
    const neckSpike = pm.neckDeltaPSPI ?? 0;
    const legSpike = pm.legDeltaPSPI ?? 0;

    if (pm.primaryPainSource === 'cervical_neck' && pm.neckDeltaPSPI !== null) {
      paintGaussianHotspot(landmarks, ANATOMICAL_CLUSTERS.jaw_cervical_margin, pIntensity, 0.068, highlightedVertices, aspect);
      paintGaussianHotspot(landmarks, ANATOMICAL_CLUSTERS.corrugator_glabella, pIntensity * 0.85, 0.055, highlightedVertices, aspect);
      annotations3D.push({
        id: 'pain-neck',
        landmarkIndex: 152,
        title: `${t.cards.pain.neckSpike}: +${neckSpike.toFixed(1)}`,
        detail: `ROM ${pm.cervicalRomDeg ?? 56}° • PSPI ${pm.peakPSPI.toFixed(1)} / 10`,
        severity: neckSpike >= 2.2 ? 'critical' : 'warning',
      });
    } else if (pm.primaryPainSource === 'lower_limb_lumbar' && pm.legDeltaPSPI !== null) {
      paintGaussianHotspot(landmarks, ANATOMICAL_CLUSTERS.corrugator_glabella, pIntensity, 0.062, highlightedVertices, aspect);
      paintGaussianHotspot(
        landmarks,
        [...ANATOMICAL_CLUSTERS.orbicularis_left, ...ANATOMICAL_CLUSTERS.orbicularis_right],
        pIntensity * 0.8,
        0.048,
        highlightedVertices,
        aspect
      );
      annotations3D.push({
        id: 'pain-limb',
        landmarkIndex: 9,
        title: `${t.cards.pain.legSpike}: +${legSpike.toFixed(1)}`,
        detail: `AU04 ${result.peakAUs.AU04.toFixed(1)} • PSPI ${pm.peakPSPI.toFixed(1)} / 10`,
        severity: legSpike >= 2.2 ? 'critical' : 'warning',
      });
    } else {
      paintGaussianHotspot(landmarks, ANATOMICAL_CLUSTERS.corrugator_glabella, pIntensity * 0.85, 0.058, highlightedVertices, aspect);
      paintGaussianHotspot(landmarks, ANATOMICAL_CLUSTERS.nasolabial_levator, pIntensity * 0.72, 0.052, highlightedVertices, aspect);
      annotations3D.push({
        id: 'pain-base',
        landmarkIndex: 9,
        title: `${t.cards.pain.peakPspi}: ${pm.peakPSPI.toFixed(1)} / 10`,
        detail: `${t.cards.pain.restingPspi}: ${pm.restingPSPI.toFixed(1)} • AU04 ${result.peakAUs.AU04.toFixed(1)}`,
        severity: pm.peakPSPI >= 4.0 ? 'critical' : pm.peakPSPI >= 2.0 ? 'warning' : 'info',
      });
    }
    return { highlightedVertices, annotations3D, showSymmetryAxis: false, showJawOverlay: false };
  }

  if (activeLayer === 'neuro') {
    const asym = result.asymmetry;
    if (!asym) {
      return { highlightedVertices, annotations3D, showSymmetryAxis: true, showJawOverlay: false };
    }
    const strength = clamp(asym.overallAsymmetryPct / 22.0, 0.4, 1.0);

    if (asym.affectedSide === 'left') {
      paintGaussianHotspot(landmarks, ANATOMICAL_CLUSTERS.zygomaticus_left, strength, 0.068, highlightedVertices, aspect);
      if (asym.lesionPattern !== 'central_upper_sparing') {
        paintGaussianHotspot(landmarks, ANATOMICAL_CLUSTERS.frontalis_left, strength * 0.82, 0.06, highlightedVertices, aspect);
      }
      annotations3D.push({
        id: 'neuro-left',
        landmarkIndex: 291,
        title: `${t.neuroPatterns.leftSide} (Δ ${asym.overallAsymmetryPct.toFixed(1)}%)`,
        detail: `${t.cards.neuro.smileDiff} ${asym.smileAsymmetryPct.toFixed(1)}% • ${t.cards.neuro.browDiff} ${asym.browAsymmetryPct.toFixed(1)}%`,
        severity: asym.overallAsymmetryPct >= 15 ? 'critical' : 'warning',
      });
    } else if (asym.affectedSide === 'right') {
      paintGaussianHotspot(landmarks, ANATOMICAL_CLUSTERS.zygomaticus_right, strength, 0.068, highlightedVertices, aspect);
      if (asym.lesionPattern !== 'central_upper_sparing') {
        paintGaussianHotspot(landmarks, ANATOMICAL_CLUSTERS.frontalis_right, strength * 0.82, 0.06, highlightedVertices, aspect);
      }
      annotations3D.push({
        id: 'neuro-right',
        landmarkIndex: 61,
        title: `${t.neuroPatterns.rightSide} (Δ ${asym.overallAsymmetryPct.toFixed(1)}%)`,
        detail: `${t.cards.neuro.smileDiff} ${asym.smileAsymmetryPct.toFixed(1)}% • ${t.cards.neuro.browDiff} ${asym.browAsymmetryPct.toFixed(1)}%`,
        severity: asym.overallAsymmetryPct >= 15 ? 'critical' : 'warning',
      });
    } else {
      annotations3D.push({
        id: 'neuro-sym',
        landmarkIndex: 168,
        title: t.neuroGrades.normal.label,
        detail: `Smile Δ ${asym.smileAsymmetryPct.toFixed(1)}% • Brow Δ ${asym.browAsymmetryPct.toFixed(1)}%`,
        severity: 'info',
      });
    }
    return { highlightedVertices, annotations3D, showSymmetryAxis: true, showJawOverlay: false };
  }

  if (activeLayer === 'mental') {
    const mv = result.mentalVibra;
    const ba = result.bioAge;
    const sWeight = clamp((mv?.stressBurnoutIndex ?? 24) / 90, 0.35, 0.95);
    paintGaussianHotspot(
      landmarks,
      [...ANATOMICAL_CLUSTERS.frontalis_left, ...ANATOMICAL_CLUSTERS.frontalis_right],
      sWeight,
      0.065,
      highlightedVertices,
      aspect
    );
    const rangeStr = ba.ageRangeLabel || `${ba.ageLow ?? 17}–${ba.ageHigh ?? 19}`;
    annotations3D.push({
      id: 'mental-vibra',
      landmarkIndex: 10,
      title: `${t.biometric.liveBioAgeLabel}: ${rangeStr} ${t.biometric.yearsUnit} • ${t.biometric.vitalityLabel} ${ba.vitalityScore ?? 90}%`,
      detail: mv
        ? `${t.cards.mental.stressBurnout}: ${mv.stressBurnoutIndex}/100 • Vibra ${mv.dominantFreqHz} Hz`
        : `${t.biometric.vitalityLabel} ${ba.vitalityScore ?? 90}%`,
      severity: (mv?.stressBurnoutIndex ?? 24) >= 68 ? 'critical' : (mv?.stressBurnoutIndex ?? 24) >= 45 ? 'warning' : 'info',
    });
    return { highlightedVertices, annotations3D, showSymmetryAxis: false, showJawOverlay: false };
  }

  if (activeLayer === 'cardio') {
    const cs = result.cardioSkin;
    if (!cs) {
      return { highlightedVertices, annotations3D, showSymmetryAxis: false, showJawOverlay: false };
    }
    const cWeight = cs.perfusionStatus === 'normal' ? 0.48 : 0.85;
    paintGaussianHotspot(landmarks, ANATOMICAL_CLUSTERS.malar_vascular_rois, cWeight, 0.06, highlightedVertices, aspect);
    annotations3D.push({
      id: 'cardio-rppg',
      landmarkIndex: 50,
      title: `${cs.heartRateBpm} BPM • SpO2 ~${cs.lipOxygenationPct ?? 98}%`,
      detail: `HRV ${cs.hrvRmssdMs}ms • ${t.cards.cardio.perfusionStates[cs.perfusionStatus]}`,
      severity: cs.perfusionStatus !== 'normal' || cs.hrvStressPct >= 72 ? 'warning' : 'info',
    });
    return { highlightedVertices, annotations3D, showSymmetryAxis: false, showJawOverlay: false };
  }

  // Ocular & Pupillometry Layer
  const oc = result.ocular;
  if (!oc) {
    return { highlightedVertices, annotations3D, showSymmetryAxis: false, showJawOverlay: false };
  }
  const oWeight = oc.anisocoriaFlag || oc.nystagmusStatus !== 'none' ? 0.92 : 0.52;
  paintGaussianHotspot(landmarks, ANATOMICAL_CLUSTERS.iris_periorbital, oWeight, 0.045, highlightedVertices, aspect);
  annotations3D.push({
    id: 'ocular-iris',
    landmarkIndex: 473,
    title: `${t.cards.ocular.anisocoria}: ${oc.anisocoriaDiffPct.toFixed(1)}%`,
    detail: `Gaze ${oc.gazeStabilityPct}% • Saccade ${oc.saccadeLatencyMs}ms • Blink ${oc.blinkRatePerMin}/m`,
    severity: oc.anisocoriaFlag || oc.nystagmusStatus === 'suspected' ? 'critical' : 'info',
  });
  return { highlightedVertices, annotations3D, showSymmetryAxis: false, showJawOverlay: false };
}

/**
 * Upgrade legacy localStorage / SQLite history records gracefully into the v3 8-Stage DiagnosticResult format.
 */
export function ensureUnifiedDiagnosticResult(raw: any): DiagnosticResult {
  const aspect = raw?.videoAspect || 16 / 9;
  const pspi = Number(raw?.normalizedPSPI ?? 1.8);
  const protocolId: ScanProtocolId = raw?.protocolId || 'complete';
  const stageKeysFromHist: StageKey[] | undefined = Array.isArray(raw?.stageKeyframes3D)
    ? raw.stageKeyframes3D.map((s: any) => s.stageKey)
    : undefined;
  const hasRealHandHist =
    raw?.handTremor !== null &&
    raw?.handTremor !== undefined &&
    Boolean(raw?.handTremor?.handDetected ?? raw?.executedModules?.handTremor);

  const exec: ExecutedModules =
    raw?.executedModules ?? deriveExecutedModules(protocolId, stageKeysFromHist, hasRealHandHist);

  const asym: AsymmetryMetrics | null = exec.faceSymmetry
    ? raw?.asymmetry ?? {
        restingDroopPct: 2.8,
        smileAsymmetryPct: 3.5,
        browAsymmetryPct: 3.1,
        eyeClosureAsymmetryPct: 2.9,
        dentalCantDeg: 1.1,
        overallAsymmetryPct: 3.4,
        affectedSide: 'symmetric',
        lesionPattern: 'normal',
        severityGrade: 'normal',
        leftActivation: { smile: 0.6, brow: 0.6, eyeClosure: 0.6 },
        rightActivation: { smile: 0.6, brow: 0.6, eyeClosure: 0.6 },
      }
    : null;

  const painMovement: PainMovementMetrics = raw?.painMovement
    ? {
        ...raw.painMovement,
        neckDeltaPSPI: exec.jawTmj ? raw.painMovement.neckDeltaPSPI ?? 0 : null,
        armDeltaPSPI: exec.handTremor ? raw.painMovement.armDeltaPSPI ?? 0 : null,
        legDeltaPSPI: exec.lowerLimbPain ? raw.painMovement.legDeltaPSPI ?? 0 : null,
        cervicalRomDeg: exec.jawTmj ? raw.painMovement.cervicalRomDeg ?? 58 : null,
        handTremorHz: exec.handTremor ? raw.painMovement.handTremorHz ?? null : null,
        handTremorIndex: exec.handTremor ? raw.painMovement.handTremorIndex ?? null : null,
        pronatorDriftPct: exec.handTremor ? raw.painMovement.pronatorDriftPct ?? null : null,
        handsDetected: exec.handTremor && Boolean(raw.painMovement.handsDetected),
        axialLegJoltScore: exec.lowerLimbPain ? raw.painMovement.axialLegJoltScore ?? 12 : null,
      }
    : {
        restingPSPI: Number((pspi * 0.7).toFixed(1)),
        peakPSPI: pspi,
        neckDeltaPSPI: exec.jawTmj ? Number((pspi * 0.2).toFixed(1)) : null,
        armDeltaPSPI: exec.handTremor ? 0.3 : null,
        legDeltaPSPI: exec.lowerLimbPain ? 0.4 : null,
        cervicalRomDeg: exec.jawTmj ? 58 : null,
        handTremorHz: null,
        handTremorIndex: null,
        pronatorDriftPct: null,
        handsDetected: false,
        axialLegJoltScore: exec.lowerLimbPain ? 12 : null,
        primaryPainSource: pspi >= 2.2 ? 'orofacial_head' : 'none',
      };

  const mentalVibra: MentalVibraMetrics | null = exec.vitalsStress
    ? raw?.mentalVibra ?? {
        vibraEnergyIndex: 28,
        dominantFreqHz: 2.6,
        vestibularStabilityPct: 91,
        stressBurnoutIndex: 36,
        emotionalStabilityPct: 72,
        mentalStateGrade: 'mild_tension',
      }
    : null;

  const cardioSkin: CardioSkinMetrics | null = exec.vitalsStress
    ? raw?.cardioSkin ?? {
        heartRateBpm: 74,
        hrvRmssdMs: 43,
        hrvStressPct: 35,
        erythemaIndex: 13.2,
        perfusionStatus: 'normal',
        scleraTintIndex: 92,
        lipOxygenationPct: 97.8,
        signalConfidencePct: 82,
      }
    : null;

  const ocular: OcularMetrics | null = exec.eyesPupils
    ? raw?.ocular ?? {
        anisocoriaDiffPct: 3.2,
        anisocoriaFlag: false,
        pupilPainReflexPct: 4.5,
        saccadeLatencyMs: 215,
        gazeExcursionPct: 88,
        gazeStabilityPct: 94,
        nystagmusStatus: 'none',
        blinkRatePerMin: raw?.blinkRatePerMin ?? 16,
      }
    : null;

  const handTremor: HandTremorMetrics | null =
    exec.handTremor && raw?.handTremor ? raw.handTremor : null;

  const rawBio = raw?.bioAge;
  const fallbackBracket = toTwoYearAgeBracket(rawBio?.biologicalAge ?? 18);
  const bioAge =
    rawBio && rawBio.ageRangeLabel
      ? rawBio
      : computeBiologicalStressAge({
          ageSamples: [fallbackBracket.midpointAge],
          stressBurnoutIndex: mentalVibra?.stressBurnoutIndex ?? 28,
          hrvRmssdMs: cardioSkin?.hrvRmssdMs ?? 45,
          restingPSPI: painMovement.restingPSPI,
          blinkRatePerMin: ocular?.blinkRatePerMin ?? 15,
        });

  const jawTMJ: JawTMJMetrics | null = exec.jawTmj
    ? raw?.jawTMJ ??
      computeJawAndTMJMetrics({
        jawSamples: [],
        restingLandmarks: raw?.meshLandmarks,
        restingPSPI: painMovement.restingPSPI,
        stage6PeakPSPI: painMovement.restingPSPI + (painMovement.neckDeltaPSPI ?? 0),
        peakAU24: raw?.peakAUs?.AU24 ?? 0.4,
        videoAspect: aspect,
      })
    : null;

  const vocal = raw?.vocal ?? createDefaultVocalMetrics('quick_protocol');

  const computedTriage = computeScopedWellnessAndTriage({
    executedModules: exec,
    pain: painMovement,
    jawTMJ,
    handTremor,
    neuro: asym,
    mental: mentalVibra,
    cardio: cardioSkin,
    ocular,
  });

  const physiology =
    raw?.physiology ??
    synthesizeFacialPhysiologyReport({
      executedModules: exec,
      samples: Array.isArray(raw?.physiologySamples) ? raw.physiologySamples : [],
      eyelidSeries: Array.isArray(raw?.eyelidSeries) ? raw.eyelidSeries : [],
      headSeries: Array.isArray(raw?.headTremorSeries) ? raw.headTremorSeries : [],
      stageKeyframes: Array.isArray(raw?.stages) ? raw.stages : [],
      cardioSkin,
      ocular,
      mentalVibra,
      asymmetry: asym,
      handTremor,
      legAxialJoltPeak: Number(raw?.legAxialJoltPeak ?? 0),
      blinkRateFallback: Number(raw?.blinkRatePerMin ?? ocular?.blinkRatePerMin ?? 16),
      baseline: raw?.baselinePhysiology ?? raw?.activeProfile?.baselinePhysiology ?? null,
    });

  return {
    id: raw?.id || `scan_${Date.now()}`,
    timestamp: raw?.timestamp || new Date().toISOString(),
    patientName: raw?.patientName || 'Anonymous Patient',
    protocolId,
    executedModules: exec,
    engineSource: raw?.engineSource || 'mediapipe-fallback',
    processingMs: raw?.processingMs || 120,
    videoAspect: aspect,
    triageLevel: raw?.triageLevel || computedTriage.triageLevel,
    wellnessScore: raw?.wellnessScore ?? computedTriage.wellnessScore,
    bioAge,
    jawTMJ,
    faceAnatomy3D: raw?.faceAnatomy3D,
    vocal,
    peakAUs: raw?.peakAUs || {
      AU01: 0,
      AU04: 0,
      AU06: 0,
      AU07: 0,
      AU09: 0,
      AU10: 0,
      AU12: 0,
      AU24: 0,
      AU43: 0,
    },
    stageAUs: raw?.stageAUs || {},
    rawPSPI: raw?.rawPSPI ?? pspi * 1.6,
    normalizedPSPI: pspi,
    painMovement,
    handTremor,
    asymmetry: asym,
    mentalVibra,
    cardioSkin,
    ocular,
    physiology,
    headPose: raw?.headPose || { yaw: 0, pitch: 0, roll: 0 },
    meshLandmarks: raw?.meshLandmarks || [],
    capturedBlendshapes: raw?.capturedBlendshapes,
    stageKeyframes3D: raw?.stageKeyframes3D,
    llmReport: raw?.llmReport,
    llmProviderUsed: raw?.llmProviderUsed,
    isLiveAI: raw?.isLiveAI,
  };
}
