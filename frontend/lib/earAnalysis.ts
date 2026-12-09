'use client';

import * as THREE from 'three';
import type { EarAnalysisMetrics, Language, Point3D } from '@/types/diagnostic';
import type { JawFrameSample } from './jawAnalysis';

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function dist3DMetric(a: Point3D, b: Point3D, aspect: number): number {
  return Math.hypot((a.x - b.x) * aspect, a.y - b.y, (a.z - b.z) * aspect);
}

/**
 * Biomechanical & Biometric Ear (Quloq) Analysis:
 * Uses pre-auricular/tragus landmarks (Right: 234, 127, 93, 132 | Left: 454, 356, 323, 361),
 * mandibular TMJ gonion (172, 397), cheek zygoma (50, 280), and orbital axis (33, 263),
 * calibrated to real millimeters via IPD = 63 mm.
 */
export function computeEarBiomechanics(params: {
  restingLandmarks: Point3D[];
  jawSamples?: JawFrameSample[];
  videoAspect?: number;
  leftProfileCaptured?: boolean;
  rightProfileCaptured?: boolean;
}): EarAnalysisMetrics | null {
  const { restingLandmarks: pts, jawSamples = [], videoAspect = 16 / 9 } = params;
  if (!pts || pts.length < 468) return null;

  const aspect = videoAspect > 0.3 && videoAspect < 4 ? videoAspect : 16 / 9;

  // Calibrate millimeter scale using inter-pupillary distance (63.0 mm adult reference)
  let ipdMetric = dist3DMetric(pts[33], pts[263], aspect) * 0.685;
  if (pts.length >= 478 && pts[468] && pts[473]) {
    const irisSpan = dist3DMetric(pts[468], pts[473], aspect);
    if (irisSpan > 0.02) ipdMetric = irisSpan * 0.7 + ipdMetric * 0.3;
  }
  const mmPerUnit = 63.0 / Math.max(0.035, ipdMetric);

  // 1. Ear-to-TMJ distance & bilateral alignment (Right: tragus 234/93 -> gonion 172; Left: 454/323 -> 397)
  const rEarTragus: Point3D = {
    x: pts[234].x * 0.6 + pts[93].x * 0.4,
    y: pts[234].y * 0.6 + pts[93].y * 0.4,
    z: pts[234].z * 0.6 + pts[93].z * 0.4,
  };
  const lEarTragus: Point3D = {
    x: pts[454].x * 0.6 + pts[323].x * 0.4,
    y: pts[454].y * 0.6 + pts[323].y * 0.4,
    z: pts[454].z * 0.6 + pts[323].z * 0.4,
  };

  const rightEarToTmjMm = clamp(dist3DMetric(rEarTragus, pts[172], aspect) * mmPerUnit, 18, 72);
  const leftEarToTmjMm = clamp(dist3DMetric(lEarTragus, pts[397], aspect) * mmPerUnit, 18, 72);
  const meanEarTmj = Math.max(10, 0.5 * (rightEarToTmjMm + leftEarToTmjMm));
  const earToTmjAsymmetryPct = clamp(
    (Math.abs(leftEarToTmjMm - rightEarToTmjMm) / meanEarTmj) * 100,
    0,
    35
  );

  // 2. Inter-auricular tilt (ear-level roll asymmetry relative to horizontal & eye plane)
  const earDx = (lEarTragus.x - rEarTragus.x) * aspect;
  const earDy = lEarTragus.y - rEarTragus.y;
  const earRollDeg = (Math.atan2(earDy, Math.max(0.03, Math.abs(earDx))) * 180) / Math.PI;
  const eyeDx = (pts[263].x - pts[33].x) * aspect;
  const eyeDy = pts[263].y - pts[33].y;
  const eyeRollDeg = (Math.atan2(eyeDy, Math.max(0.03, Math.abs(eyeDx))) * 180) / Math.PI;
  // Intrinsic structural ear-vs-eye roll difference + resting posture roll
  const interAuricularTiltDeg = clamp(earRollDeg - eyeRollDeg * 0.45, -18, 18);

  // 3. Head posture shift (horizontal offset of ear midpoint vs facial midline 168/152)
  const earMidX = 0.5 * (rEarTragus.x + lEarTragus.x);
  const faceMidX = 0.5 * (pts[168].x + pts[152].x);
  const biTempW = Math.max(0.05, dist3DMetric(rEarTragus, lEarTragus, aspect));
  const lateralShiftPct = (Math.abs(earMidX - faceMidX) * aspect / biTempW) * 100;
  const headPostureShiftPct = clamp(
    lateralShiftPct * 1.15 + Math.abs(interAuricularTiltDeg) * 1.4,
    0,
    45
  );

  // 4. Anatomical ear vertical height ratio (upper helix 127/356 -> lower lobule 132/361 vs face height 10->152)
  const rSpan = dist3DMetric(pts[127], pts[132], aspect);
  const lSpan = dist3DMetric(pts[356], pts[361], aspect);
  const faceH = Math.max(0.08, dist3DMetric(pts[10], pts[152], aspect));
  const earHeightRatio = clamp(((rSpan + lSpan) * 0.5 * 1.32) / faceH, 0.24, 0.44);

  // 5. Profile capture flags (from Stage 6 lateral turns >= 28° yaw or explicit profile captures)
  const leftTurnSeen =
    Boolean(params.leftProfileCaptured) || jawSamples.some((s) => s.yawDeg >= 25);
  const rightTurnSeen =
    Boolean(params.rightProfileCaptured) || jawSamples.some((s) => s.yawDeg <= -25);

  // 6. Compact 8-D geometric ear-attachment signature (secondary biometric cue)
  const rCanthEar = dist3DMetric(pts[33], rEarTragus, aspect) / biTempW;
  const lCanthEar = dist3DMetric(pts[263], lEarTragus, aspect) / biTempW;
  const rCheekEar = dist3DMetric(pts[50], rEarTragus, aspect) / biTempW;
  const lCheekEar = dist3DMetric(pts[280], lEarTragus, aspect) / biTempW;
  const rawSig = [
    rightEarToTmjMm / 50,
    leftEarToTmjMm / 50,
    earHeightRatio * 2.5,
    rCanthEar,
    lCanthEar,
    rCheekEar,
    lCheekEar,
    (rSpan + lSpan) / Math.max(0.05, biTempW),
  ];
  const sigNorm = Math.hypot(...rawSig) || 1;
  const earProfileSignature = rawSig.map((v) => Number((v / sigNorm).toFixed(5)));

  const earAlignmentStatus: EarAnalysisMetrics['earAlignmentStatus'] =
    earToTmjAsymmetryPct >= 9.0 || Math.abs(interAuricularTiltDeg) >= 4.2
      ? 'asymmetric'
      : earToTmjAsymmetryPct >= 4.8 || Math.abs(interAuricularTiltDeg) >= 2.2
      ? 'mild_tilt'
      : 'balanced';

  return {
    leftEarToTmjMm: Number(leftEarToTmjMm.toFixed(1)),
    rightEarToTmjMm: Number(rightEarToTmjMm.toFixed(1)),
    earToTmjAsymmetryPct: Number(earToTmjAsymmetryPct.toFixed(1)),
    interAuricularTiltDeg: Number(interAuricularTiltDeg.toFixed(1)),
    headPostureShiftPct: Number(headPostureShiftPct.toFixed(1)),
    earHeightRatio: Number(earHeightRatio.toFixed(3)),
    earAlignmentStatus,
    leftProfileCaptured: leftTurnSeen,
    rightProfileCaptured: rightTurnSeen,
    earProfileSignature,
  };
}

/**
 * Plain-language UZ/RU/EN clinical summary for the Ear (Quloq) biomechanical & biometric module.
 */
export function getEarPlainSummary(ear: EarAnalysisMetrics, lang: Language): {
  title: string;
  badge: string;
  summary: string;
} {
  if (lang === 'uz') {
    const badge =
      ear.earAlignmentStatus === 'balanced'
        ? 'Muvozanatli'
        : ear.earAlignmentStatus === 'mild_tilt'
        ? `Yengil og‘ish (${Math.abs(ear.interAuricularTiltDeg)}°)`
        : `Asimmetriya (${ear.earToTmjAsymmetryPct}%)`;
    const summary =
      ear.earAlignmentStatus === 'balanced'
        ? `Chap va o‘ng quloqlar jag‘ bo‘g‘imi (TMJ) chizig‘iga nisbatan tekis joylashgan (L/R: ${ear.leftEarToTmjMm}/${ear.rightEarToTmjMm} mm, og‘ish ${Math.abs(ear.interAuricularTiltDeg)}°).`
        : `Quloqlar sathi va TMJ oralig‘ida ${ear.earToTmjAsymmetryPct}% farq hamda ${Math.abs(ear.interAuricularTiltDeg)}° bosh pozasi og‘ishi aniqlandi — jag‘/bo‘yin muvozanatini tekshirish foydali.`;
    return { title: 'Quloq va TMJ Muvozanati', badge, summary };
  }
  if (lang === 'ru') {
    const badge =
      ear.earAlignmentStatus === 'balanced'
        ? 'Сбалансировано'
        : ear.earAlignmentStatus === 'mild_tilt'
        ? `Наклон (${Math.abs(ear.interAuricularTiltDeg)}°)`
        : `Асимметрия (${ear.earToTmjAsymmetryPct}%)`;
    const summary =
      ear.earAlignmentStatus === 'balanced'
        ? `Левое и правое уши симметричны относительно линии ВНЧС (L/R: ${ear.leftEarToTmjMm}/${ear.rightEarToTmjMm} мм, наклон ${Math.abs(ear.interAuricularTiltDeg)}°).`
        : `Выявлена разница ухо-ВНЧС ${ear.earToTmjAsymmetryPct}% и наклон оси ушей ${Math.abs(ear.interAuricularTiltDeg)}° — полезно оценить тонус шеи и ВНЧС.`;
    return { title: 'Уши и Баланс ВНЧС', badge, summary };
  }
  const badge =
    ear.earAlignmentStatus === 'balanced'
      ? 'Balanced'
      : ear.earAlignmentStatus === 'mild_tilt'
      ? `Mild Tilt (${Math.abs(ear.interAuricularTiltDeg)}°)`
      : `Asymmetry (${ear.earToTmjAsymmetryPct}%)`;
  const summary =
    ear.earAlignmentStatus === 'balanced'
      ? `Left and right ears align evenly with the TMJ plane (L/R: ${ear.leftEarToTmjMm}/${ear.rightEarToTmjMm} mm, roll ${Math.abs(ear.interAuricularTiltDeg)}°).`
      : `Detected ${ear.earToTmjAsymmetryPct}% ear-to-TMJ spacing difference and ${Math.abs(ear.interAuricularTiltDeg)}° inter-auricular tilt, indicating mild cervical/jaw posture shift.`;
  return { title: 'Ear & TMJ Alignment', badge, summary };
}

/**
 * Helper: distance squared from point (pz, py) to a 2D line segment (az, ay) -> (bz, by),
 * returning both min squared distance and clamped projection parameter t in [0..1].
 */
function distSqToSegment2D(
  pz: number,
  py: number,
  az: number,
  ay: number,
  bz: number,
  by: number
): { d2: number; t: number } {
  const dz = bz - az;
  const dy = by - ay;
  const len2 = dz * dz + dy * dy;
  if (len2 < 1e-8) {
    const ez = pz - az;
    const ey = py - ay;
    return { d2: ez * ez + ey * ey, t: 0 };
  }
  const t = clamp(((pz - az) * dz + (py - ay) * dy) / len2, 0, 1);
  const cz = az + dz * t;
  const cy = ay + dy * t;
  const ez = pz - cz;
  const ey = py - cy;
  return { d2: ez * ez + ey * ey, t };
}

/**
 * Minimum distance squared from point (pz, py) to an open polyline of [z, y] anatomical curve knots.
 */
function distSqToPolyline2D(pz: number, py: number, pts: ReadonlyArray<[number, number]>): number {
  let best = 1e9;
  for (let i = 0; i < pts.length - 1; i++) {
    const r = distSqToSegment2D(pz, py, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]);
    if (r.d2 < best) best = r.d2;
  }
  return best;
}

// Anatomical ear cartilage spline knots in local (z_anterior_positive, y_superior_positive) space:
// Height = 1.0 (y in [-0.50, +0.50]), Depth = ~0.58 (z in [-0.56, +0.04])
const HELIX_CURVE: ReadonlyArray<[number, number]> = [
  [-0.17, 0.04], // Crus of helix (enters upper concha)
  [-0.06, 0.14], // Anterior ascending helix
  [-0.07, 0.30], // Anterosuperior bend
  [-0.17, 0.44], // Superior apex
  [-0.34, 0.46], // Posterosuperior arch
  [-0.47, 0.34], // Upper descending helix
  [-0.51, 0.14], // Mid posterior rim
  [-0.46, -0.06], // Lower posterior rim
  [-0.36, -0.24], // Cauda helicis merging into earlobe
];

const ANTIHELIX_STEM: ReadonlyArray<[number, number]> = [
  [-0.22, -0.21], // Antitragus / inferior antihelix base
  [-0.34, -0.09], // Lower antihelix body
  [-0.37, 0.06],  // Mid antihelix curve
  [-0.31, 0.19],  // Bifurcation point
];

const ANTIHELIX_INF_CRUS: ReadonlyArray<[number, number]> = [
  [-0.31, 0.19],
  [-0.22, 0.21],
  [-0.13, 0.19], // Tucks cleanly beneath anterior helix
];

const ANTIHELIX_SUP_CRUS: ReadonlyArray<[number, number]> = [
  [-0.31, 0.19],
  [-0.29, 0.31],
  [-0.23, 0.38], // Rises into upper fossa
];

const SCAPHA_GROOVE: ReadonlyArray<[number, number]> = [
  [-0.16, 0.38],
  [-0.32, 0.39],
  [-0.42, 0.25],
  [-0.43, 0.07],
  [-0.39, -0.10],
];

/**
 * Evaluate the authentic outer silhouette boundary (z, y) of a human pinna for angle theta in [0, 2*pi).
 * Center of polar expansion sits inside the mid-concha at (z0 = -0.22, y0 = 0.02).
 */
function samplePinnaBoundary(theta: number): [number, number] {
  // Base anatomical C-bean ear profile (wider superiorly, softly tapered waist, rounded hanging lobe)
  const c = Math.cos(theta);
  const s = Math.sin(theta);

  // Asymmetric ear radii: narrower anterior (+Z), broader superior-posterior helix (-Z, +Y), plump hanging lobe (-Y)
  let rz = 0.25;
  let ry = 0.46;

  // Superior widening (s > 0) and slight posterior sweep
  const supFactor = Math.max(0, s);
  const infFactor = Math.max(0, -s);
  const postFactor = Math.max(0, -c);
  const antFactor = Math.max(0, c);

  // Broad upper pinna + Darwin's tubercle subtle contour on posterosuperior rim
  const upperSweep = 1.0 + 0.22 * supFactor * postFactor + 0.08 * supFactor;
  // Waist tuck just above the earlobe on posterior edge (theta around -2.45 rad)
  const waistNotch = 1.0 - 0.14 * Math.exp(-Math.pow((theta - 3.85) / 0.42, 2));
  // Plump rounded hanging earlobe at bottom (theta ~ 4.75 rad)
  const lobeRound = 1.0 + 0.09 * Math.exp(-Math.pow((theta - 4.75) / 0.55, 2));
  // Anterior pre-auricular indentation above/below tragus so ear seats flush on temporal cheek
  const antFlatten = 1.0 - 0.18 * antFactor * (1.0 - 0.55 * Math.exp(-Math.pow((s + 0.20) / 0.26, 2)));

  rz *= upperSweep * waistNotch * antFlatten;
  ry *= lobeRound;

  // Center shift + natural 12 deg posterior-superior anatomical slant
  const y = 0.01 + s * ry;
  const slantZ = (y - 0.02) * -0.11;
  const z = -0.22 + slantZ + c * rz;

  return [z, y];
}

/**
 * Procedurally generate a watertight, anatomically sculpted 3D Human Ear (Pinna) BufferGeometry
 * with clearly defined:
 *  - Outer rolled C-shaped helix rim + crus of helix + scaphoid fossa groove
 *  - Y-shaped bifurcating antihelix (stem + superior & inferior crura) + triangular fossa
 *  - Deep concave concha bowl & recessed external auditory meatus (ear canal)
 *  - Protruding tragus flap, antitragus & carved intertragic notch
 *  - Soft fleshy hanging earlobe (lobule) + closed posterior cranial shell
 *
 * Includes custom vertex attributes `aEarAo` (ambient occlusion in cavities) and `aEarThinness`
 * (thin helix/earlobe translucency for warm SSS in the custom GLSL Ear Skin Shader).
 *
 * Local ear coordinate frame (normalized to unit ear height = 1.0):
 *  - +X: outward laterally from skull (+1 right ear, mirrored -1 left ear)
 *  - +Y: superiorly (top of helix +0.50 -> bottom of earlobe -0.50)
 *  - +Z: anteriorly toward cheek/TMJ (tragus at z ~ 0, posterior helix at z ~ -0.54)
 */
export function buildAnatomicalEarGeometry(side: 'left' | 'right'): THREE.BufferGeometry {
  const mirrorX = side === 'right' ? 1 : -1;
  const angSegs = 48;
  const radSegs = 16;

  // Build smooth, spike-free Anterior + Posterior ear shells joined seamlessly around the rolled helix rim,
  // with a broad medial attachment collar tucked cleanly INTO the temporal cranium wall (zero floating gap!).
  const totalRings = radSegs * 2 + 1;
  const stride = angSegs + 1;

  const positions: number[] = [];
  const uvs: number[] = [];
  const earAo: number[] = [];
  const earThinness: number[] = [];
  const indices: number[] = [];

  const zCenter = -0.17;
  const yCenter = -0.04;

  for (let ring = 0; ring < totalRings; ring++) {
    const isPosterior = ring > radSegs;
    const rRaw = isPosterior ? (2 * radSegs - ring) / radSegs : ring / radSegs;
    // Clamp minimum radius >= 0.04 on anterior center to prevent pinched star-pole spikes!
    const r = isPosterior
      ? Math.pow(clamp(rRaw, 0, 1), 0.92)
      : 0.04 + 0.96 * Math.pow(clamp(rRaw, 0, 1), 0.90);

    for (let ia = 0; ia <= angSegs; ia++) {
      const u = ia / angSegs;
      const theta = u * Math.PI * 2;
      const [bz, by] = samplePinnaBoundary(theta);

      const z = zCenter + (bz - zCenter) * r;
      const y = yCenter + (by - yCenter) * r;

      // Gentle anatomical auriculocephalic flare (~20-24 deg); anterior cheek edge embeds smoothly into skull!
      const distFromCheek = clamp((-z + 0.02) / 0.56, 0, 1);
      const baseFlare =
        Math.pow(distFromCheek, 0.92) *
        0.135 *
        (0.72 + 0.28 * Math.sin(clamp((y + 0.52) / 1.04, 0, 1) * Math.PI));

      // Broad, smooth anatomical ear contours (gentler Gaussian widths -> silky sculpted surface, zero spikes!)
      const d2Helix = distSqToPolyline2D(z, y, HELIX_CURVE);
      const helixRidge = 0.056 * Math.exp(-d2Helix / (0.068 * 0.068));

      const d2Scapha = distSqToPolyline2D(z, y, SCAPHA_GROOVE);
      const scaphaGroove = -0.028 * Math.exp(-d2Scapha / (0.065 * 0.065));

      const d2AntiStem = distSqToPolyline2D(z, y, ANTIHELIX_STEM);
      const d2AntiInf = distSqToPolyline2D(z, y, ANTIHELIX_INF_CRUS);
      const d2AntiSup = distSqToPolyline2D(z, y, ANTIHELIX_SUP_CRUS);
      const antiRidge =
        0.046 * Math.exp(-d2AntiStem / (0.072 * 0.072)) +
        0.036 * Math.exp(-d2AntiInf / (0.062 * 0.062)) +
        0.032 * Math.exp(-d2AntiSup / (0.064 * 0.064));

      const d2TriFossa = Math.pow((z + 0.21) / 0.085, 2) + Math.pow((y - 0.27) / 0.072, 2);
      const triFossa = -0.026 * Math.exp(-d2TriFossa);

      const d2Concha = Math.pow((z + 0.17) / 0.135, 2) + Math.pow((y + 0.04) / 0.17, 2);
      const conchaBowl = -0.058 * Math.exp(-d2Concha);

      const d2Canal = Math.pow((z + 0.10) / 0.065, 2) + Math.pow((y + 0.07) / 0.075, 2);
      const earCanal = -0.038 * Math.exp(-d2Canal);

      const d2Tragus = Math.pow((z + 0.015) / 0.065, 2) + Math.pow((y + 0.08) / 0.085, 2);
      const tragusFlap = 0.048 * Math.exp(-d2Tragus);

      const d2Antitragus = Math.pow((z + 0.185) / 0.068, 2) + Math.pow((y + 0.215) / 0.065, 2);
      const antitragusBump = 0.034 * Math.exp(-d2Antitragus);

      const d2Lobe = Math.pow((z + 0.19) / 0.165, 2) + Math.pow((y + 0.37) / 0.145, 2);
      const lobePad = 0.042 * Math.exp(-d2Lobe);

      // Thick rounded outer helix rim curl
      const rimThickness = 0.044 * (0.72 + 0.28 * Math.exp(-d2Lobe));
      const rimRoll = Math.sin(Math.min(1, (1 - r) / 0.24) * Math.PI * 0.5);

      let xLocal: number;
      let ao: number;
      let thinness: number;

      // Embed anterior attachment margin cleanly inward (-0.055) into the temporal cranium shell
      const skullEmbed = -0.055 * (1.0 - clamp((-z + 0.03) / 0.18, 0, 1));
      const cheekWeld = clamp((-z + 0.06) / 0.14, 0.20, 1.0);

      if (!isPosterior) {
        const anteriorSculpt =
          helixRidge +
          scaphaGroove +
          antiRidge +
          triFossa +
          conchaBowl +
          earCanal +
          tragusFlap +
          antitragusBump +
          lobePad;

        const xRimMid = skullEmbed + baseFlare * cheekWeld + rimThickness * 0.48;
        const xFront = skullEmbed + baseFlare * cheekWeld + anteriorSculpt + rimThickness;
        xLocal = xRimMid + (xFront - xRimMid) * rimRoll;

        const canalOccl = 0.58 * Math.exp(-d2Canal);
        const conchaOccl = 0.32 * Math.exp(-d2Concha);
        const scaphaOccl = 0.18 * Math.exp(-d2Scapha);
        const triOccl = 0.20 * Math.exp(-d2TriFossa);
        const ridgeLift = 0.05 * Math.exp(-d2Helix / (0.065 * 0.065)) + 0.035 * Math.exp(-d2AntiStem / (0.065 * 0.065));
        ao = clamp(0.98 - canalOccl - conchaOccl - scaphaOccl - triOccl + ridgeLift, 0.28, 1.02);

        thinness = clamp(
          0.12 +
            0.72 * Math.exp(-d2Lobe) +
            0.55 * Math.exp(-d2Helix / (0.075 * 0.075)) * (0.45 + 0.55 * r),
          0.08,
          0.90
        );
      } else {
        // Posterior ear shell tapers smoothly INWARD (-0.095) into the solid cranium mastoid wall (zero floating gap!)
        const xRimMid = skullEmbed + baseFlare * cheekWeld + rimThickness * 0.48;
        const backProfile = baseFlare * cheekWeld * Math.pow(r, 0.85) - 0.095 * (1.0 - r);
        const xBack = backProfile;
        xLocal = xRimMid + (xBack - xRimMid) * rimRoll;

        ao = clamp(0.58 + 0.36 * Math.pow(r, 0.72), 0.50, 0.96);
        thinness = clamp(0.16 + 0.60 * Math.exp(-d2Lobe) + 0.42 * Math.pow(r, 2.0), 0.10, 0.84);
      }

      positions.push(xLocal * mirrorX, y, z);
      uvs.push(clamp((-z + 0.04) / 0.62, 0, 1), clamp(y + 0.5, 0, 1));
      earAo.push(ao);
      earThinness.push(thinness);
    }
  }

  // 2 passes of smooth Laplacian grid relaxation (preserving outer silhouette & seam wrap) -> zero faceted spikes!
  const smoothed = Float32Array.from(positions);
  const scratch = new Float32Array(positions.length);
  for (let pass = 0; pass < 2; pass++) {
    scratch.set(smoothed);
    for (let ring = 1; ring < totalRings - 1; ring++) {
      for (let ia = 0; ia <= angSegs; ia++) {
        const iaPrev = ia === 0 ? angSegs - 1 : ia - 1;
        const iaNext = ia === angSegs ? 1 : ia + 1;
        const idx = (ring * stride + ia) * 3;
        const up = ((ring - 1) * stride + ia) * 3;
        const dn = ((ring + 1) * stride + ia) * 3;
        const lf = (ring * stride + iaPrev) * 3;
        const rt = (ring * stride + iaNext) * 3;
        // Relax x (sculpt depth) more gently along rim, strongly across interior
        const w = ring === radSegs ? 0.22 : 0.36;
        for (let k = 0; k < 3; k++) {
          const avg = 0.25 * (smoothed[up + k] + smoothed[dn + k] + smoothed[lf + k] + smoothed[rt + k]);
          scratch[idx + k] = smoothed[idx + k] * (1 - w) + avg * w;
        }
      }
    }
    smoothed.set(scratch);
  }

  for (let ring = 0; ring < totalRings - 1; ring++) {
    for (let ia = 0; ia < angSegs; ia++) {
      const a = ring * stride + ia;
      const b = a + 1;
      const c = (ring + 1) * stride + ia;
      const d = c + 1;
      if (mirrorX > 0) {
        indices.push(a, b, c);
        indices.push(b, d, c);
      } else {
        indices.push(a, c, b);
        indices.push(b, c, d);
      }
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(smoothed, 3));
  geom.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geom.setAttribute('aEarAo', new THREE.Float32BufferAttribute(earAo, 1));
  geom.setAttribute('aEarThinness', new THREE.Float32BufferAttribute(earThinness, 1));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  return geom;
}
