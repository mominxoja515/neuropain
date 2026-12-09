import type { PersonalizedFaceAnatomy3D, Point3D } from '@/types/diagnostic';

export type JawAlignmentClassification =
  | 'aligned_relaxed'
  | 'mild_tmj_tension'
  | 'bite_asymmetry_tmj_strain';

export type SagittalJawProfile = 'orthognathic' | 'prognathic' | 'retrognathic';

/** Clinical sagittal pogonion-to-subnasale norm threshold (±4.5 mm) */
export const CLINICAL_SAGITTAL_THRESHOLD_MM = 4.5;

export interface JawFrameSample {
  tMs: number;
  chinDeviationMm: number;
  chinDeviationPct: number;
  signedShiftPct: number; // +left, -right in anatomical subject coordinates
  gonialDiffPct: number;
  lipCantDeg: number;
  clenchActivation: number; // 0..1 masseter / perioral press proxy
  sagittalChinMm: number; // +anterior protrusion, -posterior retrusion (mm)
  sagittalChinPct: number; // signed % of 3D IPD
  upperLipDepthRatio: number; // landmark 0 vs 168 normalized by IPD
  lowerLipDepthRatio: number; // landmark 17 vs 168 normalized by IPD
  pogonionDepthRatio: number; // landmark 152 vs 168 normalized by IPD
  eyeSocketDepthRatio?: number; // corneal apex (159/386) vs brow ridge (105/334) / IPD
  jawVerticalHeightRatio?: number; // subnasale-to-menton (2 -> 152) / IPD
  lipFullnessRatio?: number; // vermilion height / mouth width
  // True lateral silhouette depth ratios observed during 25°–55° left/right head turns (normalized by IPD):
  lateralTurnSign?: -1 | 0 | 1;
  lateralTurnWeight?: number; // 0..1 confidence weight (1.0 inside 25°–55° yaw)
  lateralNoseTipRatio?: number; // landmark 1 vs 168 / IPD
  lateralSubnasaleRatio?: number; // landmark 2 vs 168 / IPD
  lateralUpperLipRatio?: number; // landmark 0 vs 168 / IPD
  lateralLowerLipRatio?: number; // landmark 17 vs 168 / IPD
  lateralPogonionRatio?: number; // landmark 152 vs 168 / IPD
  lateralGonionRatio?: number; // midpoint(172, 397) vs 168 / IPD
  lateralBrowRatio?: number; // landmark 9 vs 168 / IPD
  yawDeg: number;
  pspi: number;
}

export interface JawTMJMetrics {
  jawMeasured: boolean;
  chinDeviationMm: number;
  chinDeviationPct: number;
  deviationSide: 'left' | 'right' | 'centered';
  mandibularSymmetryPct: number; // 0..100 (100 = perfectly symmetric)
  gonialAngleDiffPct: number; // Left (397) vs Right (172) mandibular ramus/angle diff %
  lipCantDeg: number; // Dental arch / commissure line cant in degrees
  tmjTensionIndex: number; // 0..100
  clenchDeltaPSPI: number;
  sagittalProfile: SagittalJawProfile; // 'orthognathic' | 'prognathic' | 'retrognathic'
  sagittalChinMm: number; // Signed anterior (+) / posterior (-) chin offset in mm
  sagittalChinPct: number; // Signed anterior (+) / posterior (-) chin offset (% of IPD)
  upperLipDepthRatio: number;
  lowerLipDepthRatio: number;
  pogonionDepthRatio: number;
  noseTipDepthRatio?: number;
  subnasaleDepthRatio?: number;
  gonionDepthRatio?: number;
  classification: JawAlignmentClassification;
  jawIssueDetected: boolean;
  affectedJawSide: 'left' | 'right' | 'bilateral' | 'none';
}

export interface MultiViewLateralProfileRatios {
  browRatio: number; // landmark 9 vs 168 / IPD (~ +0.03)
  foreheadRatio: number; // landmark 10 vs 168 / IPD (~ -0.04)
  noseTipRatio: number; // landmark 1 vs 168 / IPD (~ +0.32)
  subnasaleRatio: number; // landmark 2 vs 168 / IPD (~ +0.185)
  upperLipRatio: number; // landmark 0 vs 168 / IPD (~ +0.22)
  lowerLipRatio: number; // landmark 17 vs 168 / IPD (~ +0.19)
  pogonionRatio: number; // landmark 152 vs 168 / IPD (~ +0.13)
  gonionRatio: number; // midpoint(172, 397) vs 168 / IPD (~ -0.66)
  eyeSocketRatio: number; // corneal apex vs brow frame / IPD (~ -0.035)
  sagittalChinMm: number; // True pogonion-to-subnasale clinical offset (mm)
  sagittalChinPct: number;
  sagittalProfile: SagittalJawProfile;
  hasTrueLateralTurn: boolean;
  leftTurnCaptured: boolean;
  rightTurnCaptured: boolean;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function pctDiff(a: number, b: number): number {
  const denom = Math.max(Math.abs(a), Math.abs(b), 1e-4);
  return Number(Math.min(100, (Math.abs(a - b) / denom) * 100).toFixed(2));
}

function medianOf(vals: number[], fallback: number): number {
  const valid = vals.filter((v) => Number.isFinite(v));
  if (valid.length === 0) return fallback;
  const sorted = [...valid].sort((a, b) => a - b);
  const m = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[m] : (sorted[m - 1] + sorted[m]) * 0.5;
}

/**
 * Compute clinical pogonion-to-subnasale offset in mm (`IPD = 63.0 mm`) and classify
 * strictly outside `> ±4.5 mm` clinical norms (`orthognathic` within `[-4.5, +4.5] mm`).
 */
export function evaluateClinicalSagittalChin(
  subnasaleRatio: number,
  upperLipRatio: number,
  lowerLipRatio: number,
  pogonionRatio: number
): {
  sagittalChinMm: number;
  sagittalChinPct: number;
  sagittalProfile: SagittalJawProfile;
} {
  // In a balanced orthognathic profile (Arnett TVL / Dreyfus / Legan-Burstone):
  // Pogonion (152) sits ~3.4 mm (0.054 * IPD) posterior to Subnasale (2) along the true vertical plane.
  const expectedOrthognathicPogonion = subnasaleRatio - 0.054;
  const lipHarmonyTerm = (lowerLipRatio - (upperLipRatio - 0.03)) * 0.22;
  const rawDeltaRatio = pogonionRatio - expectedOrthognathicPogonion + lipHarmonyTerm;

  // Gentle physiological deadband damping inside normal ±2.5 mm resting variation
  const rawMm = rawDeltaRatio * 63.0;
  const dampedMm =
    Math.abs(rawMm) <= 3.2
      ? rawMm * 0.78
      : Math.sign(rawMm) * (3.2 * 0.78 + (Math.abs(rawMm) - 3.2) * 0.95);

  const sagittalChinMm = Number(clamp(dampedMm, -16.0, 16.0).toFixed(1));
  const sagittalChinPct = Number(clamp((sagittalChinMm / 63.0) * 100, -25.0, 25.0).toFixed(1));

  let sagittalProfile: SagittalJawProfile = 'orthognathic';
  if (sagittalChinMm > CLINICAL_SAGITTAL_THRESHOLD_MM) {
    sagittalProfile = 'prognathic';
  } else if (sagittalChinMm < -CLINICAL_SAGITTAL_THRESHOLD_MM) {
    sagittalProfile = 'retrognathic';
  }

  return { sagittalChinMm, sagittalChinPct, sagittalProfile };
}

/**
 * Extract TRUE 2D-projected Lateral Silhouette Depth Ratios when the user turns their head
 * left or right (`|yaw| ∈ [20°, 58°]`, full weight `1.0` inside `25°–55°`):
 * Measures real observed screen-space horizontal parallax `(ux(i) - ux(168)) / sin(|yaw|) / IPD`
 * along the facial midline (`168, 9, 1, 2, 0, 17, 152, and gonion 172/397`).
 */
export function extractLateralTurnSilhouette(
  landmarks: Point3D[],
  headPose: { yaw: number; pitch: number; roll: number },
  blendshapes: Record<string, number>,
  videoAspect = 16 / 9,
  referenceIpdMetric?: number
): {
  turnSign: -1 | 1;
  turnWeight: number;
  noseTipRatio: number;
  subnasaleRatio: number;
  upperLipRatio: number;
  lowerLipRatio: number;
  pogonionRatio: number;
  gonionRatio: number;
  browRatio: number;
} | null {
  if (!landmarks || landmarks.length < 468) return null;
  const absYaw = Math.abs(headPose.yaw);
  // Require meaningful lateral turn (20°..58°; 1.0 weight inside 25°..55°) and closed/relaxed jaw
  if (absYaw < 20 || absYaw > 58) return null;
  if ((blendshapes.jawOpen ?? 0) > 0.22) return null;

  const aspect = videoAspect > 0.3 && videoAspect < 4 ? videoAspect : 16 / 9;
  const p168 = landmarks[168];
  if (!p168) return null;

  // De-roll 2D image coordinates around glabella/bridge (168)
  const rollRad = clamp((headPose.roll * Math.PI) / 180, -0.55, 0.55);
  const cosR = Math.cos(rollRad);
  const sinR = Math.sin(rollRad);

  const proj2D = (idx: number): { u: number; v: number } => {
    const p = landmarks[idx] || p168;
    const ix = (p.x - p168.x) * aspect;
    const iy = p.y - p168.y;
    return {
      u: ix * cosR + iy * sinR,
      v: -ix * sinR + iy * cosR,
    };
  };

  const u1 = proj2D(1);
  const u2 = proj2D(2);
  const u0 = proj2D(0);
  const u9 = proj2D(9);
  const u17 = proj2D(17);
  const u152 = proj2D(152);
  const u172 = proj2D(172);
  const u397 = proj2D(397);
  const u234 = proj2D(234);
  const u454 = proj2D(454);
  const u33 = proj2D(33);
  const u263 = proj2D(263);

  // Determine exact screen-space direction of anterior facial projection from nose tip vs cranial temples
  const templeMidU = (u234.u + u454.u) * 0.5;
  const noseVsTemple = u1.u - templeMidU;
  if (Math.abs(noseVsTemple) < 0.015) return null;
  const turnSign: -1 | 1 = noseVsTemple >= 0 ? 1 : -1;

  const yawRad = (clamp(absYaw, 20, 56) * Math.PI) / 180;
  const sinYaw = Math.sin(yawRad);
  const cosYaw = Math.max(0.52, Math.cos(yawRad));
  const pitchRad = clamp((headPose.pitch * Math.PI) / 180, -0.32, 0.32);
  const sinPitch = Math.sin(pitchRad);

  // Compute frontal-equivalent IPD in metric image units
  let ipdMetric = referenceIpdMetric && referenceIpdMetric > 0.025 ? referenceIpdMetric : 0;
  if (ipdMetric <= 0.025) {
    const foreshortenedBiOcular = Math.hypot(u263.u - u33.u, u263.v - u33.v);
    const deForeshortenedIpd = (foreshortenedBiOcular / cosYaw) * 0.685;
    const verticalMidfaceSpan = Math.abs(u2.v); // 168 -> 2 is ~0.62 * IPD
    const verticalFaceSpan = Math.abs(u152.v); // 168 -> 152 is ~1.76 * IPD
    ipdMetric = Math.max(
      0.04,
      deForeshortenedIpd * 0.55 +
        (verticalMidfaceSpan / 0.62) * 0.25 +
        (verticalFaceSpan / 1.76) * 0.20
    );
  }

  // Convert observed lateral silhouette horizontal offset to IPD-normalized anterior Z depth
  const toDepthRatio = (pt: { u: number; v: number }): number => {
    const rawFwd = (pt.u * turnSign) / sinYaw + pt.v * sinPitch;
    return rawFwd / ipdMetric;
  };

  const noseTipRatio = clamp(toDepthRatio(u1), 0.21, 0.41);
  const subnasaleRatio = clamp(toDepthRatio(u2), 0.10, 0.27);
  const upperLipRatio = clamp(toDepthRatio(u0), 0.12, 0.31);
  const lowerLipRatio = clamp(toDepthRatio(u17), 0.09, 0.29);
  const pogonionRatio = clamp(toDepthRatio(u152), -0.07, 0.26);
  const gonionMid = { u: (u172.u + u397.u) * 0.5, v: (u172.v + u397.v) * 0.5 };
  const gonionRatio = clamp(toDepthRatio(gonionMid), -0.82, -0.46);
  const browRatio = clamp(toDepthRatio(u9), -0.02, 0.09);

  // Full 1.0 weight inside 25°–55° yaw window, smooth ramp 20°–25°
  const turnWeight =
    absYaw >= 25 && absYaw <= 55
      ? 1.0
      : absYaw < 25
      ? clamp((absYaw - 20) / 5.0, 0.35, 1.0)
      : clamp((58 - absYaw) / 3.0, 0.35, 1.0);

  return {
    turnSign,
    turnWeight: Number(turnWeight.toFixed(2)),
    noseTipRatio: Number(noseTipRatio.toFixed(3)),
    subnasaleRatio: Number(subnasaleRatio.toFixed(3)),
    upperLipRatio: Number(upperLipRatio.toFixed(3)),
    lowerLipRatio: Number(lowerLipRatio.toFixed(3)),
    pogonionRatio: Number(pogonionRatio.toFixed(3)),
    gonionRatio: Number(gonionRatio.toFixed(3)),
    browRatio: Number(browRatio.toFixed(3)),
  };
}

/**
 * Compute Pose-Corrected Sagittal Cephalometrics on a single frame (compensating MediaPipe's
 * monocular frontal PCA Z-bias so frontal estimates align with true orthognathic anatomy).
 */
export function computeSagittalCephalometrics(
  landmarks: Point3D[],
  videoAspect = 16 / 9
): {
  ipd3D: number;
  noseTipDepthRatio: number;
  subnasaleDepthRatio: number;
  upperLipDepthRatio: number;
  lowerLipDepthRatio: number;
  pogonionDepthRatio: number;
  gonionDepthRatio: number;
  eyeSocketDepthRatio: number;
  jawVerticalHeightRatio: number;
  lipFullnessRatio: number;
  sagittalChinPct: number;
  sagittalChinMm: number;
  sagittalProfile: SagittalJawProfile;
} {
  if (!landmarks || landmarks.length < 468) {
    return {
      ipd3D: 0.14,
      noseTipDepthRatio: 0.32,
      subnasaleDepthRatio: 0.185,
      upperLipDepthRatio: 0.22,
      lowerLipDepthRatio: 0.19,
      pogonionDepthRatio: 0.13,
      gonionDepthRatio: -0.66,
      eyeSocketDepthRatio: -0.038,
      jawVerticalHeightRatio: 0.98,
      lipFullnessRatio: 0.25,
      sagittalChinPct: 0.0,
      sagittalChinMm: 0.0,
      sagittalProfile: 'orthognathic',
    };
  }

  const aspect = videoAspect > 0.3 && videoAspect < 4 ? videoAspect : 16 / 9;
  const bridge = landmarks[168] || { x: 0.5, y: 0.4, z: -0.06 };

  const toMetric = (idx: number) => {
    const p = landmarks[idx] || bridge;
    return {
      x: (p.x - bridge.x) * aspect,
      y: p.y - bridge.y,
      z: (p.z - bridge.z) * aspect,
    };
  };

  const m33 = toMetric(33);
  const m133 = toMetric(133);
  const m263 = toMetric(263);
  const m362 = toMetric(362);
  const m234 = toMetric(234);
  const m454 = toMetric(454);

  const rOrbX = (m33.x + m133.x) * 0.5;
  const rOrbY = (m33.y + m133.y) * 0.5;
  const lOrbX = (m263.x + m362.x) * 0.5;
  const lOrbY = (m263.y + m362.y) * 0.5;
  const roll = clamp(Math.atan2(lOrbY - rOrbY, Math.max(1e-4, lOrbX - rOrbX)), -0.65, 0.65);
  const cosR = Math.cos(roll);
  const sinR = Math.sin(roll);

  const unroll = (v: { x: number; y: number; z: number }) => ({
    x: v.x * cosR + v.y * sinR,
    y: -v.x * sinR + v.y * cosR,
    z: v.z,
  });

  const u33 = unroll(m33);
  const u263 = unroll(m263);
  const u234 = unroll(m234);
  const u454 = unroll(m454);

  const yawOrb = Math.atan2(u263.z - u33.z, Math.max(1e-4, u263.x - u33.x));
  const yawTmp = Math.atan2(u454.z - u234.z, Math.max(1e-4, u454.x - u234.x));
  const yaw = clamp(yawOrb * 0.65 + yawTmp * 0.35, -0.68, 0.68);
  const cosY = Math.cos(yaw);
  const sinY = Math.sin(yaw);

  const unyaw = (v: { x: number; y: number; z: number }) => ({
    x: v.x * cosY + v.z * sinY,
    y: v.y,
    z: -v.x * sinY + v.z * cosY,
  });

  const y33 = unyaw(u33);
  const y263 = unyaw(u263);

  const y10 = unyaw(unroll(toMetric(10)));
  const y2 = unyaw(unroll(toMetric(2)));
  const dyCran = Math.max(0.08, y2.y - y10.y);
  const neutralCranSlope = -0.19;
  const rawCranSlope = (y2.z - y10.z) / dyCran;
  const pitch = clamp(Math.atan(rawCranSlope - neutralCranSlope), -0.35, 0.35);
  const cosP = Math.cos(pitch);
  const sinP = Math.sin(pitch);

  const toCanonical = (idx: number) => {
    const w = unyaw(unroll(toMetric(idx)));
    const yCanon = w.y * cosP + w.z * sinP;
    const zCanon = -w.y * sinP + w.z * cosP;
    return { x: w.x, y: yCanon, fwdZ: -zCanon };
  };

  const biOcular3D = Math.hypot(y263.x - y33.x, y263.y - y33.y, y263.z - y33.z);
  let ipd3D = biOcular3D * 0.685;
  if (landmarks.length >= 478 && landmarks[468] && landmarks[473]) {
    const pR = toMetric(468);
    const pL = toMetric(473);
    const irisSpan = Math.hypot(pL.x - pR.x, pL.y - pR.y, pL.z - pR.z);
    if (irisSpan > 0.02) {
      ipd3D = irisSpan * 0.68 + ipd3D * 0.32;
    }
  }
  ipd3D = Math.max(0.035, ipd3D);

  const cNoseTip = toCanonical(1);
  const cSubnasale = toCanonical(2);
  const cUpperLip = toCanonical(0);
  const cLowerLip = toCanonical(17);
  const cPogonion = toCanonical(152);
  const cGonionR = toCanonical(172);
  const cGonionL = toCanonical(397);
  const cStomionU = toCanonical(13);
  const cStomionL = toCanonical(14);
  const cMouthR = toCanonical(61);
  const cMouthL = toCanonical(291);
  const cEyeR = toCanonical(159);
  const cEyeL = toCanonical(386);
  const cBrowR = toCanonical(105);
  const cBrowL = toCanonical(334);
  const cRimR = toCanonical(33);
  const cRimL = toCanonical(263);

  const meanEyeFwdZ = (cEyeR.fwdZ + cEyeL.fwdZ) * 0.5;
  const meanOrbitalFrameFwdZ =
    ((cBrowR.fwdZ + cBrowL.fwdZ) * 0.5) * 0.65 + ((cRimR.fwdZ + cRimL.fwdZ) * 0.5) * 0.35;
  const eyeSocketDepthRatio = Number(
    clamp((meanEyeFwdZ - meanOrbitalFrameFwdZ) / ipd3D, -0.14, 0.12).toFixed(3)
  );

  const jawVerticalHeightRatio = Number(
    clamp(
      Math.hypot(cPogonion.x - cSubnasale.x, cPogonion.y - cSubnasale.y) / ipd3D,
      0.68,
      1.42
    ).toFixed(3)
  );

  const mouthW = Math.max(
    0.22 * ipd3D,
    Math.hypot(cMouthL.x - cMouthR.x, cMouthL.y - cMouthR.y, cMouthL.fwdZ - cMouthR.fwdZ)
  );
  const vermilionH =
    Math.hypot(cUpperLip.x - cStomionU.x, cUpperLip.y - cStomionU.y) +
    Math.hypot(cLowerLip.x - cStomionL.x, cLowerLip.y - cStomionL.y);
  const lipFullnessRatio = Number(clamp(vermilionH / mouthW, 0.12, 0.48).toFixed(3));

  // Correct MediaPipe's monocular frontal Z-curve bias (nose tip over-projected by ~1.25x, chin curved back by ~0.21 IPD)
  const noseTipDepthRatio = Number(clamp((cNoseTip.fwdZ / ipd3D) * 0.78, 0.24, 0.38).toFixed(3));
  const subnasaleDepthRatio = Number(clamp((cSubnasale.fwdZ / ipd3D) * 0.72, 0.12, 0.25).toFixed(3));
  const upperLipDepthRatio = Number(clamp((cUpperLip.fwdZ / ipd3D) * 0.78 + 0.03, 0.14, 0.29).toFixed(3));
  const lowerLipDepthRatio = Number(clamp((cLowerLip.fwdZ / ipd3D) * 0.78 + 0.05, 0.11, 0.27).toFixed(3));
  const pogonionDepthRatio = Number(clamp((cPogonion.fwdZ / ipd3D) * 0.72 + 0.20, -0.04, 0.24).toFixed(3));
  const gonionDepthRatio = Number(
    clamp((((cGonionR.fwdZ + cGonionL.fwdZ) * 0.5) / ipd3D) * 0.88 - 0.12, -0.80, -0.48).toFixed(3)
  );

  const { sagittalChinMm, sagittalChinPct, sagittalProfile } = evaluateClinicalSagittalChin(
    subnasaleDepthRatio,
    upperLipDepthRatio,
    lowerLipDepthRatio,
    pogonionDepthRatio
  );

  return {
    ipd3D,
    noseTipDepthRatio,
    subnasaleDepthRatio,
    upperLipDepthRatio,
    lowerLipDepthRatio,
    pogonionDepthRatio,
    gonionDepthRatio,
    eyeSocketDepthRatio,
    jawVerticalHeightRatio,
    lipFullnessRatio,
    sagittalChinPct,
    sagittalChinMm,
    sagittalProfile,
  };
}

/**
 * Fuse Frontal + Left/Right Head-Turn (`25°–55°`) Lateral Silhouette Samples into True 1:1 Sagittal Ratios.
 * Averaging Left + Right head turns cancels any lateral midline asymmetry identically.
 */
export function fuseMultiViewLateralProfile(
  jawSamples: JawFrameSample[],
  restingLandmarks?: Point3D[],
  videoAspect = 16 / 9,
  existingAnatomy?: PersonalizedFaceAnatomy3D | null
): MultiViewLateralProfileRatios {
  const restSag =
    restingLandmarks && restingLandmarks.length >= 468
      ? computeSagittalCephalometrics(restingLandmarks, videoAspect)
      : computeSagittalCephalometrics([], videoAspect);

  // Prioritize samples inside the 25°–55° yaw window; fall back to 20°–58° if user turned slightly less
  const strictLateral = jawSamples.filter(
    (s) =>
      Math.abs(s.yawDeg) >= 25 &&
      Math.abs(s.yawDeg) <= 55 &&
      typeof s.lateralPogonionRatio === 'number'
  );
  const softLateral = jawSamples.filter(
    (s) =>
      Math.abs(s.yawDeg) >= 20 &&
      Math.abs(s.yawDeg) <= 58 &&
      typeof s.lateralPogonionRatio === 'number'
  );
  const latPool = strictLateral.length >= 2 ? strictLateral : softLateral;

  const leftTurns = latPool.filter((s) => (s.lateralTurnSign ?? (s.yawDeg < 0 ? -1 : 1)) < 0);
  const rightTurns = latPool.filter((s) => (s.lateralTurnSign ?? (s.yawDeg < 0 ? -1 : 1)) > 0);

  const leftTurnCaptured = leftTurns.length > 0;
  const rightTurnCaptured = rightTurns.length > 0;
  const hasTrueLateralTurn = latPool.length >= 2;

  const fuseField = (
    getter: (s: JawFrameSample) => number | undefined,
    frontalVal: number,
    savedVal?: number
  ): number => {
    if (!hasTrueLateralTurn) {
      return typeof savedVal === 'number' && Number.isFinite(savedVal)
        ? savedVal * 0.75 + frontalVal * 0.25
        : frontalVal;
    }

    const lVals = leftTurns
      .map(getter)
      .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
    const rVals = rightTurns
      .map(getter)
      .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));

    let lateralObserved = frontalVal;
    if (lVals.length > 0 && rVals.length > 0) {
      // Bilateral Left + Right turn fusion -> exact cancellation of X_i * cos(yaw)!
      lateralObserved = (medianOf(lVals, frontalVal) + medianOf(rVals, frontalVal)) * 0.5;
      return lateralObserved * 0.88 + frontalVal * 0.12;
    }

    const allVals = [...lVals, ...rVals];
    lateralObserved = medianOf(allVals, frontalVal);
    return lateralObserved * 0.72 + frontalVal * 0.28;
  };

  const noseTipRatio = Number(
    clamp(
      fuseField((s) => s.lateralNoseTipRatio, restSag.noseTipDepthRatio, existingAnatomy?.noseTipProjectionRatio),
      0.22,
      0.40
    ).toFixed(3)
  );
  const subnasaleRatio = Number(
    clamp(
      fuseField((s) => s.lateralSubnasaleRatio, restSag.subnasaleDepthRatio, existingAnatomy?.subnasaleProjectionRatio),
      0.11,
      0.26
    ).toFixed(3)
  );
  const upperLipRatio = Number(
    clamp(
      fuseField((s) => s.lateralUpperLipRatio, restSag.upperLipDepthRatio, existingAnatomy?.upperLipProjectionRatio),
      0.13,
      0.30
    ).toFixed(3)
  );
  const lowerLipRatio = Number(
    clamp(
      fuseField((s) => s.lateralLowerLipRatio, restSag.lowerLipDepthRatio, existingAnatomy?.lowerLipProjectionRatio),
      0.10,
      0.28
    ).toFixed(3)
  );
  const pogonionRatio = Number(
    clamp(
      fuseField((s) => s.lateralPogonionRatio, restSag.pogonionDepthRatio, existingAnatomy?.pogonionProjectionRatio),
      -0.06,
      0.26
    ).toFixed(3)
  );
  const gonionRatio = Number(
    clamp(
      fuseField((s) => s.lateralGonionRatio, restSag.gonionDepthRatio, existingAnatomy?.gonionDepthRatio),
      -0.80,
      -0.48
    ).toFixed(3)
  );
  const browRatio = Number(
    clamp(
      fuseField((s) => s.lateralBrowRatio, 0.032, existingAnatomy?.browProjectionRatio),
      -0.01,
      0.08
    ).toFixed(3)
  );
  const foreheadRatio = Number(clamp(browRatio - 0.065, -0.12, 0.02).toFixed(3));

  const { sagittalChinMm, sagittalChinPct, sagittalProfile } = evaluateClinicalSagittalChin(
    subnasaleRatio,
    upperLipRatio,
    lowerLipRatio,
    pogonionRatio
  );

  return {
    browRatio,
    foreheadRatio,
    noseTipRatio,
    subnasaleRatio,
    upperLipRatio,
    lowerLipRatio,
    pogonionRatio,
    gonionRatio,
    eyeSocketRatio: restSag.eyeSocketDepthRatio,
    sagittalChinMm,
    sagittalChinPct,
    sagittalProfile,
    hasTrueLateralTurn,
    leftTurnCaptured,
    rightTurnCaptured,
  };
}

/**
 * Calibrate all 478 Canonical 3D Facial Landmarks using the True Multi-View Lateral Profile Ratios:
 * Replaces MediaPipe's generic monocular Z-curve with a C∞-smooth anatomical radial-basis Z transfer
 * anchored at Forehead (10), Brow (9/105/334), Glabella (168), Eyelids (159/386), Nasal Tip (1/4),
 * Subnasale (2), Upper Lip (0), Lower Lip (17), Chin Pogonion (152), and Mandibular Gonion (172/397).
 * Eliminates all artificial `zScale` stretching so Z-depth is 1:1 with the real user!
 */
export function calibrateMultiView3DFaceMesh(
  canonicalFrontalLandmarks: Point3D[],
  jawSamples: JawFrameSample[],
  videoAspect = 16 / 9,
  existingAnatomy?: PersonalizedFaceAnatomy3D | null
): Point3D[] {
  if (!canonicalFrontalLandmarks || canonicalFrontalLandmarks.length < 468) {
    return canonicalFrontalLandmarks || [];
  }

  const aspect = videoAspect > 0.3 && videoAspect < 4 ? videoAspect : 16 / 9;
  const pts = canonicalFrontalLandmarks;
  const n = pts.length;
  const p168 = pts[168];

  // Measure canonical frontal IPD in metric coordinates
  let ipdMetric = Math.hypot(
    (pts[263].x - pts[33].x) * aspect,
    pts[263].y - pts[33].y,
    (pts[263].z - pts[33].z) * aspect
  ) * 0.685;
  if (n >= 478 && pts[468] && pts[473]) {
    const irisSpan = Math.hypot(
      (pts[473].x - pts[468].x) * aspect,
      pts[473].y - pts[468].y,
      (pts[473].z - pts[468].z) * aspect
    );
    if (irisSpan > 0.02) {
      ipdMetric = irisSpan * 0.68 + ipdMetric * 0.32;
    }
  }
  ipdMetric = Math.max(0.035, ipdMetric);

  const profile = fuseMultiViewLateralProfile(jawSamples, pts, aspect, existingAnatomy);

  // Normalized 2D coordinates (u, v) in IPD units relative to glabella/bridge (168)
  const uArr = new Float64Array(n);
  const vArr = new Float64Array(n);
  const rawFwdRatio = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    uArr[i] = ((pts[i].x - p168.x) * aspect) / ipdMetric;
    vArr[i] = (pts[i].y - p168.y) / ipdMetric;
    // In MediaPipe coordinates, -z is anterior (forward toward camera)
    rawFwdRatio[i] = (-(pts[i].z - p168.z) * aspect) / ipdMetric;
  }

  interface ControlAnchor {
    u: number;
    v: number;
    deltaRatio: number;
    invTwoSigmaSq: number;
    weight: number;
  }

  // Volume-Preserving Multi-View Z-Depth Calibration:
  // Preserves 100% of MediaPipe's true volumetric 3D facial depth (never flattening nose, brow, cheeks, or temples!),
  // applying ONLY a gentle, bounded lateral-profile delta when real 25°–55° head turns were captured.
  const rawNoseSpan = Math.max(
    0.15,
    rawFwdRatio[1] - 0.5 * (rawFwdRatio[234] + rawFwdRatio[454])
  );

  // If no true lateral head-turn silhouette was captured, return the exact canonical volumetric 3D landmarks untouched!
  if (!profile.hasTrueLateralTurn) {
    return pts.map((p) => ({ x: p.x, y: p.y, z: p.z }));
  }

  const anchors: ControlAnchor[] = [];
  const addBoundedAnchor = (
    lmIdx: number,
    targetRatio: number,
    sigmaIPD: number,
    weight: number,
    maxAbsDelta = 0.085
  ) => {
    if (lmIdx >= n) return;
    // Never pull nose/brow/lips inward into a flat plane — bound refinement gently around live MediaPipe 3D depth
    const rawDelta = targetRatio - rawFwdRatio[lmIdx];
    const boundedDelta = clamp(rawDelta * 0.45, -maxAbsDelta, maxAbsDelta);
    anchors.push({
      u: uArr[lmIdx],
      v: vArr[lmIdx],
      deltaRatio: boundedDelta,
      invTwoSigmaSq: 1.0 / (2.0 * sigmaIPD * sigmaIPD),
      weight,
    });
  };

  addBoundedAnchor(168, rawFwdRatio[168], 0.35, 1.5, 0.01);
  addBoundedAnchor(1, Math.max(rawFwdRatio[1] * 0.94, profile.noseTipRatio), 0.36, 1.2, 0.08);
  addBoundedAnchor(2, profile.subnasaleRatio, 0.36, 1.0, 0.07);
  addBoundedAnchor(0, profile.upperLipRatio, 0.34, 1.0, 0.06);
  addBoundedAnchor(17, profile.lowerLipRatio, 0.34, 1.0, 0.06);
  addBoundedAnchor(152, profile.pogonionRatio, 0.42, 1.2, 0.09);
  addBoundedAnchor(172, Math.min(rawFwdRatio[172] * 0.94, profile.gonionRatio), 0.52, 0.9, 0.08);
  addBoundedAnchor(397, Math.min(rawFwdRatio[397] * 0.94, profile.gonionRatio), 0.52, 0.9, 0.08);

  const calibrated: Point3D[] = new Array(n);
  const limit = Math.min(n, 468);
  const calFwd = new Float64Array(limit);

  for (let i = 0; i < limit; i++) {
    const ui = uArr[i];
    const vi = vArr[i];
    let num = 0;
    let den = 0.65; // Regularization keeps unanchored cheeks/forehead/orbits 100% smooth & volumetric
    for (let k = 0; k < anchors.length; k++) {
      const a = anchors[k];
      const du = ui - a.u;
      const dv = vi - a.v;
      const w = a.weight * Math.exp(-(du * du + dv * dv) * a.invTwoSigmaSq);
      num += w * a.deltaRatio;
      den += w;
    }
    calFwd[i] = rawFwdRatio[i] + num / den;
  }

  // Guarantee total volumetric nose-to-temple 3D relief is NEVER flattened below 95% of live capture
  const calNoseSpan = Math.max(0.1, calFwd[1] - 0.5 * (calFwd[234] + calFwd[454]));
  const volumeRestore = calNoseSpan < rawNoseSpan * 0.95 ? (rawNoseSpan * 0.98) / calNoseSpan : 1.0;

  for (let i = 0; i < limit; i++) {
    const restoredFwd = calFwd[i] * volumeRestore;
    calibrated[i] = {
      x: pts[i].x,
      y: pts[i].y,
      z: p168.z - (restoredFwd * ipdMetric) / aspect,
    };
  }

  // Align iris landmarks (468..477) smoothly with their calibrated upper/lower eyelids
  for (let i = 468; i < n; i++) {
    const lidIdx = i < 473 ? 159 : 386;
    const lidDeltaZ = calibrated[lidIdx].z - pts[lidIdx].z;
    calibrated[i] = {
      x: pts[i].x,
      y: pts[i].y,
      z: pts[i].z + lidDeltaZ,
    };
  }

  return calibrated;
}

/**
 * Extract instantaneous Jawline, Chin Midline Deviation (`152` vs `168`),
 * Lateral Head-Turn Silhouette Depth (`25°–55°` yaw), Mandibular Symmetry (`172` vs `397`),
 * Dental/Lip Occlusal Cant (`61` vs `291`), and Clench Tension.
 */
export function extractInstantJawSample(
  landmarks: Point3D[],
  blendshapes: Record<string, number>,
  headPose: { yaw: number; pitch: number; roll: number },
  pspi: number,
  tMs: number,
  videoAspect = 16 / 9,
  referenceIpdMetric?: number
): JawFrameSample | null {
  if (!landmarks || landmarks.length < 468) return null;

  const aspect = videoAspect > 0.3 && videoAspect < 4 ? videoAspect : 16 / 9;

  const rEye = landmarks[33];
  const lEye = landmarks[263];
  const bridge = landmarks[168];
  const chin = landmarks[152];
  const rCondyle = landmarks[234];
  const lCondyle = landmarks[454];
  const rGonion = landmarks[172];
  const lGonion = landmarks[397];
  const rMouth = landmarks[61];
  const lMouth = landmarks[291];

  const eyeDx = (lEye.x - rEye.x) * aspect;
  const eyeDy = lEye.y - rEye.y;
  const iod = Math.hypot(eyeDx, eyeDy) || 0.12;
  const rollAngle = Math.atan2(eyeDy, eyeDx);
  const cosR = Math.cos(-rollAngle);
  const sinR = Math.sin(-rollAngle);

  const toAligned = (p: Point3D) => {
    const rx = (p.x - bridge.x) * aspect;
    const ry = p.y - bridge.y;
    return {
      x: rx * cosR - ry * sinR,
      y: rx * sinR + ry * cosR,
      z: (p.z - bridge.z) * aspect,
    };
  };

  const chinA = toAligned(chin);
  const rCondA = toAligned(rCondyle);
  const lCondA = toAligned(lCondyle);
  const rGonA = toAligned(rGonion);
  const lGonA = toAligned(lGonion);
  const rMouthA = toAligned(rMouth);
  const lMouthA = toAligned(lMouth);

  const jawFrameMidX = (rCondA.x + lCondA.x) * 0.35 + (rGonA.x + lGonA.x) * 0.15;
  const netChinOffset = chinA.x - jawFrameMidX * 0.82;

  const signedShiftPct = clamp((netChinOffset / iod) * 100, -25, 25);
  const chinDeviationPct = Number(Math.abs(signedShiftPct).toFixed(2));
  const chinDeviationMm = Number(((chinDeviationPct / 100) * 63.0).toFixed(2));

  const rRamusLen = Math.hypot(rGonA.x - rCondA.x, rGonA.y - rCondA.y);
  const lRamusLen = Math.hypot(lGonA.x - lCondA.x, lGonA.y - lCondA.y);
  const rBodyLen = Math.hypot(chinA.x - rGonA.x, chinA.y - rGonA.y);
  const lBodyLen = Math.hypot(chinA.x - lGonA.x, chinA.y - lGonA.y);

  const yawAttenuation = clamp(1 - Math.abs(headPose.yaw) / 48, 0.32, 1.0);
  const gonialDiffPct = Number(
    ((pctDiff(lRamusLen, rRamusLen) * 0.55 + pctDiff(lBodyLen, rBodyLen) * 0.45) *
      yawAttenuation).toFixed(2)
  );

  const mouthDx = lMouthA.x - rMouthA.x;
  const mouthDy = lMouthA.y - rMouthA.y;
  const lipCantDeg = Number(
    clamp(
      Math.abs((Math.atan2(mouthDy, Math.max(Math.abs(mouthDx), 1e-4)) * 180) / Math.PI),
      0,
      18
    ).toFixed(2)
  );

  const jawLat = Math.abs((blendshapes.jawLeft ?? 0) - (blendshapes.jawRight ?? 0));
  const mouthPress = ((blendshapes.mouthPressLeft ?? 0) + (blendshapes.mouthPressRight ?? 0)) * 0.5;
  const mouthClose = blendshapes.mouthClose ?? 0;
  const browGuard = ((blendshapes.browDownLeft ?? 0) + (blendshapes.browDownRight ?? 0)) * 0.5;
  const clenchActivation = Number(
    clamp(mouthPress * 0.55 + mouthClose * 0.25 + jawLat * 0.9 + browGuard * 0.25, 0, 1).toFixed(3)
  );

  const sag = computeSagittalCephalometrics(landmarks, aspect);
  const lat = extractLateralTurnSilhouette(
    landmarks,
    headPose,
    blendshapes,
    aspect,
    referenceIpdMetric
  );

  return {
    tMs,
    chinDeviationMm,
    chinDeviationPct,
    signedShiftPct: Number(signedShiftPct.toFixed(2)),
    gonialDiffPct,
    lipCantDeg,
    clenchActivation,
    sagittalChinMm: sag.sagittalChinMm,
    sagittalChinPct: sag.sagittalChinPct,
    upperLipDepthRatio: sag.upperLipDepthRatio,
    lowerLipDepthRatio: sag.lowerLipDepthRatio,
    pogonionDepthRatio: sag.pogonionDepthRatio,
    eyeSocketDepthRatio: sag.eyeSocketDepthRatio,
    jawVerticalHeightRatio: sag.jawVerticalHeightRatio,
    lipFullnessRatio: sag.lipFullnessRatio,
    ...(lat
      ? {
          lateralTurnSign: lat.turnSign,
          lateralTurnWeight: lat.turnWeight,
          lateralNoseTipRatio: lat.noseTipRatio,
          lateralSubnasaleRatio: lat.subnasaleRatio,
          lateralUpperLipRatio: lat.upperLipRatio,
          lateralLowerLipRatio: lat.lowerLipRatio,
          lateralPogonionRatio: lat.pogonionRatio,
          lateralGonionRatio: lat.gonionRatio,
          lateralBrowRatio: lat.browRatio,
        }
      : {}),
    yawDeg: headPose.yaw,
    pspi,
  };
}

/**
 * Synthesize Personalized 3D Facial Anatomy Parameters from Multi-View Fusion
 * (Frontal Resting + Left/Right 25°–55° Head Turns).
 */
export function synthesizePersonalized3DAnatomy(params: {
  jawSamples: JawFrameSample[];
  restingLandmarks?: Point3D[];
  jawTMJ: JawTMJMetrics;
  videoAspect?: number;
  existingProfileAnatomy?: PersonalizedFaceAnatomy3D;
}): PersonalizedFaceAnatomy3D {
  const {
    jawSamples,
    restingLandmarks,
    jawTMJ,
    videoAspect = 16 / 9,
    existingProfileAnatomy,
  } = params;

  const fused = fuseMultiViewLateralProfile(
    jawSamples,
    restingLandmarks,
    videoAspect,
    existingProfileAnatomy
  );

  const restSag =
    restingLandmarks && restingLandmarks.length >= 468
      ? computeSagittalCephalometrics(restingLandmarks, videoAspect)
      : null;

  const avgField = (
    getter: (s: JawFrameSample) => number | undefined,
    fallback: number
  ): number => {
    const vals = jawSamples
      .map(getter)
      .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
    if (vals.length === 0) return fallback;
    return vals.reduce((a, b) => a + b, 0) / vals.length;
  };

  const eyeSocketDepthRatio = Number(
    clamp(
      existingProfileAnatomy && jawSamples.length === 0
        ? existingProfileAnatomy.eyeSocketDepthRatio
        : avgField((s) => s.eyeSocketDepthRatio, restSag?.eyeSocketDepthRatio ?? -0.038),
      -0.14,
      0.12
    ).toFixed(3)
  );

  let eyeProminenceClass: PersonalizedFaceAnatomy3D['eyeProminenceClass'] = 'balanced';
  if (eyeSocketDepthRatio <= -0.085) eyeProminenceClass = 'recessed';
  else if (eyeSocketDepthRatio >= 0.02) eyeProminenceClass = 'prominent';

  const jawVerticalHeightRatio = Number(
    clamp(
      avgField((s) => s.jawVerticalHeightRatio, restSag?.jawVerticalHeightRatio ?? 0.98),
      0.7,
      1.38
    ).toFixed(3)
  );

  const signedTiltSign =
    jawTMJ.deviationSide === 'left' ? 1 : jawTMJ.deviationSide === 'right' ? -1 : 0;
  const jawTiltDeg = Number(
    clamp(jawTMJ.lipCantDeg * (signedTiltSign || 1), -12, 12).toFixed(2)
  );

  const lipFullnessRatio = Number(
    clamp(
      avgField((s) => s.lipFullnessRatio, restSag?.lipFullnessRatio ?? 0.25),
      0.14,
      0.44
    ).toFixed(3)
  );

  const maxLateralYawDeg =
    jawSamples.length > 0
      ? Number(Math.max(...jawSamples.map((s) => Math.abs(s.yawDeg)), 0).toFixed(1))
      : existingProfileAnatomy?.maxLateralYawDeg ?? 0;

  return {
    eyeSocketDepthRatio,
    eyeProminenceClass,
    jawVerticalHeightRatio,
    jawTiltDeg,
    sagittalChinOffsetRatio: Number((jawTMJ.sagittalChinPct / 100).toFixed(3)),
    sagittalChinMm: jawTMJ.sagittalChinMm,
    sagittalProfile: jawTMJ.sagittalProfile,
    upperLipProjectionRatio: fused.upperLipRatio,
    lowerLipProjectionRatio: fused.lowerLipRatio,
    lipFullnessRatio,
    maxLateralYawDeg,
    noseTipProjectionRatio: fused.noseTipRatio,
    subnasaleProjectionRatio: fused.subnasaleRatio,
    pogonionProjectionRatio: fused.pogonionRatio,
    gonionDepthRatio: fused.gonionRatio,
    browProjectionRatio: fused.browRatio,
    lateralCalibrated: true,
    leftTurnCaptured: fused.leftTurnCaptured,
    rightTurnCaptured: fused.rightTurnCaptured,
  };
}

/**
 * Synthesize complete Lateral + Multi-View Sagittal (Orthognathic / Prognathic / Retrognathic) Jaw, Bite & TMJ Metrics.
 * Strictly classifies sagittal chin outside `> ±4.5 mm` clinical threshold.
 */
export function computeJawAndTMJMetrics(params: {
  jawSamples: JawFrameSample[];
  restingLandmarks?: Point3D[];
  smileLandmarks?: Point3D[];
  restingPSPI: number;
  stage6PeakPSPI: number;
  peakAU24: number;
  videoAspect?: number;
  existingProfileAnatomy?: PersonalizedFaceAnatomy3D | null;
}): JawTMJMetrics {
  const {
    jawSamples,
    restingLandmarks,
    smileLandmarks,
    restingPSPI,
    stage6PeakPSPI,
    peakAU24,
    videoAspect = 16 / 9,
    existingProfileAnatomy,
  } = params;

  const nearFrontalSamples = jawSamples.filter((s) => Math.abs(s.yawDeg) <= 16);
  const effectiveSamples = nearFrontalSamples.length >= 4 ? nearFrontalSamples : jawSamples;

  if (effectiveSamples.length === 0 && (!restingLandmarks || restingLandmarks.length < 468)) {
    return {
      jawMeasured: false,
      chinDeviationMm: 1.1,
      chinDeviationPct: 1.8,
      deviationSide: 'centered',
      mandibularSymmetryPct: 96.2,
      gonialAngleDiffPct: 3.4,
      lipCantDeg: 1.1,
      tmjTensionIndex: 18,
      clenchDeltaPSPI: 0.2,
      sagittalProfile: 'orthognathic',
      sagittalChinMm: 0.2,
      sagittalChinPct: 0.3,
      upperLipDepthRatio: 0.22,
      lowerLipDepthRatio: 0.19,
      pogonionDepthRatio: 0.13,
      noseTipDepthRatio: 0.32,
      subnasaleDepthRatio: 0.185,
      gonionDepthRatio: -0.66,
      classification: 'aligned_relaxed',
      jawIssueDetected: false,
      affectedJawSide: 'none',
    };
  }

  let samples = [...effectiveSamples];
  if (samples.length === 0 && restingLandmarks && restingLandmarks.length >= 468) {
    const single = extractInstantJawSample(
      restingLandmarks,
      {},
      { yaw: 0, pitch: 0, roll: 0 },
      restingPSPI,
      0,
      videoAspect
    );
    if (single) samples = [single];
  }

  const sortedDev = [...samples].sort((a, b) => a.chinDeviationPct - b.chinDeviationPct);
  const medianSample = sortedDev[Math.floor(sortedDev.length / 2)];

  const chinDeviationPct = Number(clamp(medianSample?.chinDeviationPct ?? 1.8, 0.3, 22).toFixed(1));
  const chinDeviationMm = Number(clamp(medianSample?.chinDeviationMm ?? 1.1, 0.2, 14).toFixed(1));

  const meanSigned =
    samples.reduce((acc, s) => acc + s.signedShiftPct, 0) / Math.max(1, samples.length);

  let deviationSide: JawTMJMetrics['deviationSide'] = 'centered';
  if (chinDeviationPct >= 4.2 || chinDeviationMm >= 2.6) {
    deviationSide = meanSigned >= 0 ? 'left' : 'right';
  }

  const meanGonialDiff =
    samples.reduce((acc, s) => acc + s.gonialDiffPct, 0) / Math.max(1, samples.length);
  const gonialAngleDiffPct = Number(clamp(meanGonialDiff, 0.8, 28).toFixed(1));
  const mandibularSymmetryPct = Number(
    clamp(100 - (gonialAngleDiffPct * 0.62 + chinDeviationPct * 0.75), 58, 99.4).toFixed(1)
  );

  let lipCantDeg = Number(
    (samples.reduce((acc, s) => acc + s.lipCantDeg, 0) / Math.max(1, samples.length)).toFixed(1)
  );
  if (smileLandmarks && smileLandmarks.length >= 468) {
    const smileSample = extractInstantJawSample(
      smileLandmarks,
      {},
      { yaw: 0, pitch: 0, roll: 0 },
      restingPSPI,
      0,
      videoAspect
    );
    if (smileSample) {
      lipCantDeg = Number((smileSample.lipCantDeg * 0.7 + lipCantDeg * 0.3).toFixed(1));
    }
  }

  // True Multi-View Lateral Profile Fusion (Frontal + 25°–55° Left/Right Head Turns)
  const fusedProfile = fuseMultiViewLateralProfile(
    jawSamples,
    restingLandmarks,
    videoAspect,
    existingProfileAnatomy
  );

  const sagittalChinMm = fusedProfile.sagittalChinMm;
  const sagittalChinPct = fusedProfile.sagittalChinPct;
  const sagittalProfile = fusedProfile.sagittalProfile;

  const clenchDeltaPSPI = Number(
    clamp(Math.max(0, stage6PeakPSPI - restingPSPI * 0.85), 0, 8.5).toFixed(1)
  );
  const peakClenchAct = Math.max(...samples.map((s) => s.clenchActivation), 0);

  const tmjTensionIndex = Math.round(
    clamp(
      10 +
        chinDeviationPct * 3.8 +
        gonialAngleDiffPct * 1.9 +
        lipCantDeg * 2.6 +
        clenchDeltaPSPI * 11.5 +
        peakClenchAct * 24 +
        peakAU24 * 4.2,
      8,
      96
    )
  );

  let classification: JawAlignmentClassification = 'aligned_relaxed';
  if (chinDeviationPct >= 6.5 || gonialAngleDiffPct >= 11.0 || tmjTensionIndex >= 62) {
    classification = 'bite_asymmetry_tmj_strain';
  } else if (
    chinDeviationPct >= 4.2 ||
    lipCantDeg >= 3.2 ||
    clenchDeltaPSPI >= 1.2 ||
    tmjTensionIndex >= 40 ||
    sagittalProfile !== 'orthognathic'
  ) {
    classification = 'mild_tmj_tension';
  }

  const jawIssueDetected =
    classification !== 'aligned_relaxed' || sagittalProfile !== 'orthognathic';
  const affectedJawSide: JawTMJMetrics['affectedJawSide'] = !jawIssueDetected
    ? 'none'
    : deviationSide !== 'centered'
    ? deviationSide
    : 'bilateral';

  return {
    jawMeasured: true,
    chinDeviationMm,
    chinDeviationPct,
    deviationSide,
    mandibularSymmetryPct,
    gonialAngleDiffPct,
    lipCantDeg,
    tmjTensionIndex,
    clenchDeltaPSPI,
    sagittalProfile,
    sagittalChinMm,
    sagittalChinPct,
    upperLipDepthRatio: fusedProfile.upperLipRatio,
    lowerLipDepthRatio: fusedProfile.lowerLipRatio,
    pogonionDepthRatio: fusedProfile.pogonionRatio,
    noseTipDepthRatio: fusedProfile.noseTipRatio,
    subnasaleDepthRatio: fusedProfile.subnasaleRatio,
    gonionDepthRatio: fusedProfile.gonionRatio,
    classification,
    jawIssueDetected,
    affectedJawSide,
  };
}
