'use client';

import React, { forwardRef, useEffect, useImperativeHandle, useMemo, useRef } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { Grid, OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import { Hand, RotateCcw, ScanLine } from 'lucide-react';
import { DigitalTwinViewerHandle, Language, Point3D, ThemeMode } from '@/types/diagnostic';
import { TRANSLATIONS } from '@/lib/translations';
import {
  createCanonicalHandLandmarks,
  FingerKey,
  formatAffectedFingersLabel,
  formatHandednessLabel,
  HandTremorMetrics,
} from '@/lib/handTremorMath';
import {
  ProjectedCallout2D,
  renderCalloutBadgesOnSnapshot2D,
  renderSnapshotCanvasBackground,
  ThreeSceneContext,
} from './Face3DViewer';

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/**
 * Anatomically Proportioned Tapered Finger Phalanx Specifications
 * (`rBaseRatio` and `rTipRatio` are fractions of real 3D palm width `MCP 5 <-> MCP 17`).
 */
export interface PhalanxSegmentSpec {
  a: number;
  b: number;
  rBaseRatio: number;
  rTipRatio: number;
  finger: FingerKey;
  isDistal: boolean;
}

export const PHALANX_SEGMENTS: PhalanxSegmentSpec[] = [
  // Thumb (Metacarpal 1->2, Proximal 2->3, Distal 3->4)
  { a: 1, b: 2, rBaseRatio: 0.136, rTipRatio: 0.114, finger: 'thumb', isDistal: false },
  { a: 2, b: 3, rBaseRatio: 0.113, rTipRatio: 0.097, finger: 'thumb', isDistal: false },
  { a: 3, b: 4, rBaseRatio: 0.096, rTipRatio: 0.078, finger: 'thumb', isDistal: true },
  // Index Finger (Proximal 5->6, Middle 6->7, Distal 7->8)
  { a: 5, b: 6, rBaseRatio: 0.108, rTipRatio: 0.091, finger: 'index', isDistal: false },
  { a: 6, b: 7, rBaseRatio: 0.090, rTipRatio: 0.078, finger: 'index', isDistal: false },
  { a: 7, b: 8, rBaseRatio: 0.077, rTipRatio: 0.064, finger: 'index', isDistal: true },
  // Middle Finger (Proximal 9->10, Middle 10->11, Distal 11->12)
  { a: 9, b: 10, rBaseRatio: 0.114, rTipRatio: 0.096, finger: 'middle', isDistal: false },
  { a: 10, b: 11, rBaseRatio: 0.095, rTipRatio: 0.082, finger: 'middle', isDistal: false },
  { a: 11, b: 12, rBaseRatio: 0.081, rTipRatio: 0.067, finger: 'middle', isDistal: true },
  // Ring Finger (Proximal 13->14, Middle 14->15, Distal 15->16)
  { a: 13, b: 14, rBaseRatio: 0.105, rTipRatio: 0.089, finger: 'ring', isDistal: false },
  { a: 14, b: 15, rBaseRatio: 0.088, rTipRatio: 0.075, finger: 'ring', isDistal: false },
  { a: 15, b: 16, rBaseRatio: 0.074, rTipRatio: 0.061, finger: 'ring', isDistal: true },
  // Pinky Finger (Proximal 17->18, Middle 18->19, Distal 19->20)
  { a: 17, b: 18, rBaseRatio: 0.091, rTipRatio: 0.077, finger: 'pinky', isDistal: false },
  { a: 18, b: 19, rBaseRatio: 0.076, rTipRatio: 0.065, finger: 'pinky', isDistal: false },
  { a: 19, b: 20, rBaseRatio: 0.064, rTipRatio: 0.053, finger: 'pinky', isDistal: true },
];

// Exported with realistic volumetric widths for offscreen 2D PDF fallback compatibility
export const HAND_BONE_SEGMENTS: Array<{
  a: number;
  b: number;
  rA: number;
  rB: number;
  finger: FingerKey | 'palm';
}> = PHALANX_SEGMENTS.map((s) => ({
  a: s.a,
  b: s.b,
  rA: Number((s.rBaseRatio * 0.68).toFixed(4)),
  rB: Number((s.rTipRatio * 0.68).toFixed(4)),
  finger: s.finger,
}));

// Joint knuckle radius ratio relative to 3D palm width `W` (indices 1..20)
const JOINT_RADIUS_RATIO: number[] = [
  0.0, // 0: Wrist (covered seamlessly by sculpted palm + wrist cuff)
  0.138, 0.114, 0.097, 0.078, // Thumb 1..4
  0.108, 0.091, 0.078, 0.064, // Index 5..8
  0.114, 0.096, 0.082, 0.067, // Middle 9..12
  0.105, 0.089, 0.075, 0.061, // Ring 13..16
  0.091, 0.077, 0.065, 0.053, // Pinky 17..20
];

const JOINT_TO_FINGER: Array<FingerKey | 'palm'> = [
  'palm',
  'thumb', 'thumb', 'thumb', 'thumb',
  'index', 'index', 'index', 'index',
  'middle', 'middle', 'middle', 'middle',
  'ring', 'ring', 'ring', 'ring',
  'pinky', 'pinky', 'pinky', 'pinky',
];

const FINGER_TIP_LANDMARK: Record<FingerKey, number> = {
  thumb: 4,
  index: 8,
  middle: 12,
  ring: 16,
  pinky: 20,
};

const DISTAL_PHALANX_INDICES = [2, 5, 8, 11, 14]; // Indices into PHALANX_SEGMENTS for the 5 fingernails

// Parametric Lofted Volumetric Palm & Forearm Wrist Constants
const PALM_ROWS = 10;
const PALM_SEGS = 32;
const PALM_RING_VERTS = PALM_SEGS + 1;
const PALM_CAP_START = PALM_ROWS * PALM_RING_VERTS; // +2 cap poles (proximal & distal)

// Parametric Lofted Thenar Thumb-Web Volume Constants
const THENAR_ROWS = 6;
const THENAR_SEGS = 20;
const THENAR_RING_VERTS = THENAR_SEGS + 1;

function buildClosedLoftGeometry(rows: number, segs: number): {
  surfaceGeom: THREE.BufferGeometry;
  wireGeom: THREE.BufferGeometry;
} {
  const ringVerts = segs + 1;
  const capStart = rows * ringVerts;
  const totalVerts = capStart + 2;
  const posAttr = new THREE.BufferAttribute(new Float32Array(totalVerts * 3), 3);

  const triIndices: number[] = [];
  const wireIndices: number[] = [];

  for (let r = 0; r < rows - 1; r++) {
    const r0 = r * ringVerts;
    const r1 = (r + 1) * ringVerts;
    for (let s = 0; s < segs; s++) {
      const a = r0 + s;
      const b = r0 + s + 1;
      const c = r1 + s;
      const d = r1 + s + 1;
      triIndices.push(a, c, b, b, c, d);

      // Subtle anatomical mesh grid (every 2nd longitudinal rib + every 2nd transverse ring)
      if (r % 2 === 1) wireIndices.push(a, b);
      if (s % 4 === 0) wireIndices.push(a, c);
    }
  }

  // Proximal & distal smooth cap fans
  const proxPole = capStart;
  const distPole = capStart + 1;
  const lastRowBase = (rows - 1) * ringVerts;
  for (let s = 0; s < segs; s++) {
    triIndices.push(proxPole, s, s + 1);
    triIndices.push(lastRowBase + s, distPole, lastRowBase + s + 1);
  }

  const surfaceGeom = new THREE.BufferGeometry();
  surfaceGeom.setAttribute('position', posAttr);
  surfaceGeom.setIndex(triIndices);

  const wireGeom = new THREE.BufferGeometry();
  wireGeom.setAttribute('position', posAttr);
  wireGeom.setIndex(wireIndices);

  return { surfaceGeom, wireGeom };
}

/**
 * Evaluate smooth curved metacarpal knuckle arch across Pinky(17) -> Ring(13) -> Middle(9) -> Index(5)
 * for normalized transverse parameter `u` in [-1, +1] (-1 = ulnar pinky, +1 = radial index).
 */
function sampleKnuckleArchPoint(
  ema: Float32Array,
  u: number,
  out: THREE.Vector3
): THREE.Vector3 {
  // Map u in [-1, 1] -> t in [0, 3] across [17, 13, 9, 5]
  const knots = [17, 13, 9, 5];
  const t = clamp((u + 1) * 1.5, 0, 3);
  const seg = Math.min(2, Math.floor(t));
  const f = t - seg;

  const idx0 = knots[Math.max(0, seg - 1)] * 3;
  const idx1 = knots[seg] * 3;
  const idx2 = knots[seg + 1] * 3;
  const idx3 = knots[Math.min(3, seg + 2)] * 3;

  // Catmull-Rom spline evaluation
  const f2 = f * f;
  const f3 = f2 * f;
  const c0 = -0.5 * f3 + f2 - 0.5 * f;
  const c1 = 1.5 * f3 - 2.5 * f2 + 1.0;
  const c2 = -1.5 * f3 + 2.0 * f2 + 0.5 * f;
  const c3 = 0.5 * f3 - 0.5 * f2;

  out.set(
    c0 * ema[idx0] + c1 * ema[idx1] + c2 * ema[idx2] + c3 * ema[idx3],
    c0 * ema[idx0 + 1] + c1 * ema[idx1 + 1] + c2 * ema[idx2 + 1] + c3 * ema[idx3 + 1],
    c0 * ema[idx0 + 2] + c1 * ema[idx1 + 2] + c2 * ema[idx2 + 2] + c3 * ema[idx3 + 2]
  );
  return out;
}

export function computeHandTransform1to1(
  landmarks: Point3D[],
  videoAspect = 16 / 9,
  zScale = 1.35
): {
  cx: number;
  cy: number;
  cz: number;
  aspect: number;
  zScale: number;
  uniformScale: number;
} {
  const aspect = videoAspect > 0.3 && videoAspect < 4 ? videoAspect : 16 / 9;
  const pts = landmarks.length >= 21 ? landmarks : createCanonicalHandLandmarks();

  const anchorIndices = [0, 5, 9, 13, 17, 8, 12, 16];
  let cx = 0;
  let cy = 0;
  let cz = 0;
  for (const idx of anchorIndices) {
    cx += pts[idx].x;
    cy += pts[idx].y;
    cz += pts[idx].z;
  }
  cx /= anchorIndices.length;
  cy /= anchorIndices.length;
  cz /= anchorIndices.length;

  const wrist = pts[0];
  const midMcp = pts[9];
  const idxMcp = pts[5];
  const pnkMcp = pts[17];

  const palmLen = Math.hypot((midMcp.x - wrist.x) * aspect, midMcp.y - wrist.y) || 0.16;
  const knuckleW = Math.hypot((idxMcp.x - pnkMcp.x) * aspect, idxMcp.y - pnkMcp.y) || 0.12;
  const refSpan = palmLen * 0.6 + knuckleW * 0.55;
  const uniformScale = clamp(0.70 / refSpan, 1.4, 14.0);

  return { cx, cy, cz, aspect, zScale, uniformScale };
}

export function buildHandCalloutSpec(
  handTremor: HandTremorMetrics | null | undefined,
  lang: Language,
  fallbackHandedness: 'Left' | 'Right' = 'Right'
): Array<{
  id: string;
  landmarkIndex: number;
  title: string;
  detail: string;
  severity: 'critical' | 'warning' | 'info';
}> {
  if (!handTremor) return [];
  const sideLabel = formatHandednessLabel(handTremor.handedness || fallbackHandedness, lang);

  const topFinger: FingerKey = handTremor.affectedFingers[0] || 'index';
  const anchorIdx = FINGER_TIP_LANDMARK[topFinger] ?? 8;

  if (handTremor.handIssueDetected) {
    const fingerTitle = formatAffectedFingersLabel(handTremor.affectedFingers, lang);
    const isCritical = handTremor.classification === 'resting_neurological_flag';

    if (lang === 'uz') {
      const bandType =
        handTremor.dominantFreqHz >= 8.0 && handTremor.dominantFreqHz <= 12.0
          ? 'fiziologik charchoq (8–12 Gs)'
          : handTremor.dominantFreqHz >= 4.0 && handTremor.dominantFreqHz <= 7.5
          ? 'anomal ritmik tremor (4–7.5 Gs)'
          : 'tabiiy tebranish (1–3 Gs)';
      return [
        {
          id: 'hand-tremor-primary',
          landmarkIndex: anchorIdx,
          title: `${fingerTitle} — ${bandType}`,
          detail: `${handTremor.dominantFreqHz} Gs (${(handTremor.tremorAmplitudePct * 0.85).toFixed(1)} mm) • ${handTremor.stabilityScore}/100`,
          severity: isCritical ? 'critical' : 'warning',
        },
      ];
    }

    if (lang === 'ru') {
      const reason =
        handTremor.dominantFreqHz >= 8.0 && handTremor.dominantFreqHz <= 12.0
          ? 'физиол. усталость (8–12 Гц)'
          : handTremor.dominantFreqHz >= 4.0 && handTremor.dominantFreqHz <= 7.5
          ? 'аномальный тремор (4–7.5 Гц)'
          : 'физиол. качание (1–3 Гц)';
      return [
        {
          id: 'hand-tremor-primary',
          landmarkIndex: anchorIdx,
          title: `${fingerTitle} — ${reason}`,
          detail: `${handTremor.dominantFreqHz} Гц (${(handTremor.tremorAmplitudePct * 0.85).toFixed(1)} мм) • ${handTremor.stabilityScore}/100`,
          severity: isCritical ? 'critical' : 'warning',
        },
      ];
    }

    const reasonEn =
      handTremor.dominantFreqHz >= 8.0 && handTremor.dominantFreqHz <= 12.0
        ? 'enhanced physiological fatigue (8–12 Hz)'
        : handTremor.dominantFreqHz >= 4.0 && handTremor.dominantFreqHz <= 7.5
        ? 'anomalous rhythmic tremor (4–7.5 Hz)'
        : 'natural balance sway (1–3 Hz)';
    return [
      {
        id: 'hand-tremor-primary',
        landmarkIndex: anchorIdx,
        title: `${fingerTitle} — ${reasonEn}`,
        detail: `${handTremor.dominantFreqHz} Hz (${(handTremor.tremorAmplitudePct * 0.85).toFixed(1)} mm) • ${handTremor.stabilityScore}/100`,
        severity: isCritical ? 'critical' : 'warning',
      },
    ];
  }

  if (lang === 'uz') {
    return [
      {
        id: 'hand-steady',
        landmarkIndex: 9,
        title: `${sideLabel} — barqaror`,
        detail: `Asab barqarorligi ${handTremor.stabilityScore}/100 • Me’yor (${handTremor.dominantFreqHz} Gs)`,
        severity: 'info',
      },
    ];
  }
  if (lang === 'ru') {
    return [
      {
        id: 'hand-steady',
        landmarkIndex: 9,
        title: `${sideLabel} — стабильна`,
        detail: `Стабильность ${handTremor.stabilityScore}/100 • Норма (${handTremor.dominantFreqHz} Гц)`,
        severity: 'info',
      },
    ];
  }
  return [
    {
      id: 'hand-steady',
      landmarkIndex: 9,
      title: `${sideLabel} — steady`,
      detail: `Nerve stability ${handTremor.stabilityScore}/100 • Normal (${handTremor.dominantFreqHz} Hz)`,
      severity: 'info',
    },
  ];
}

interface HandTwinSceneProps {
  landmarks: Point3D[];
  handedness: 'Left' | 'Right';
  videoAspect: number;
  handTremor: HandTremorMetrics | null;
  liveHandLandmarksRef?: React.MutableRefObject<Point3D[]>;
  liveHandednessRef?: React.MutableRefObject<'Left' | 'Right'>;
  scanPhase: 'idle' | 'scanning' | 'analyzing' | 'complete';
  lang: Language;
  theme: ThemeMode;
  sceneCtxRef: React.MutableRefObject<ThreeSceneContext | null>;
}

function HandTwinScene({
  landmarks,
  handedness,
  videoAspect,
  handTremor,
  liveHandLandmarksRef,
  liveHandednessRef,
  scanPhase,
  lang,
  theme,
  sceneCtxRef,
}: HandTwinSceneProps) {
  const { camera, gl, scene } = useThree();
  const isDark = theme === 'dark';
  const timeRef = useRef(0);
  const emaRef = useRef<Float32Array | null>(null);
  const projVec = useMemo(() => new THREE.Vector3(), []);

  useEffect(() => {
    sceneCtxRef.current = { gl, scene, camera };
  }, [gl, scene, camera, sceneCtxRef]);

  // 1. Sculpted Closed 3D Palm + Wrist Volume & Muscular Thenar Thumb-Web Volume
  const palmLoft = useMemo(() => buildClosedLoftGeometry(PALM_ROWS, PALM_SEGS), []);
  const thenarLoft = useMemo(() => buildClosedLoftGeometry(THENAR_ROWS, THENAR_SEGS), []);

  // Subtle holographic wrist cuff rings beneath the sculpted forearm base
  const wristCuffGeom = useMemo(() => {
    const segs = 32;
    const rings = 2;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(rings * (segs + 1) * 3), 3));
    const idx: number[] = [];
    for (let r = 0; r < rings; r++) {
      const base = r * (segs + 1);
      for (let s = 0; s < segs; s++) idx.push(base + s, base + s + 1);
    }
    g.setIndex(idx);
    return g;
  }, []);

  // Reusable unit tapered phalanx geometries (15 phalanges, each with exact base-to-tip taper ratio!)
  const phalanxGeoms = useMemo(
    () =>
      PHALANX_SEGMENTS.map((seg) => {
        const taper = seg.rTipRatio / seg.rBaseRatio;
        // Bottom radius = 1.0 (at joint A), Top radius = taper (at joint B), height = 1.0
        return new THREE.CylinderGeometry(taper, 1.0, 1.0, 24, 3, false);
      }),
    []
  );

  // Subtle anatomical wireframe overlay per phalanx (every 4th meridian + mid-ring)
  const phalanxWireGeoms = useMemo(
    () => phalanxGeoms.map((g) => new THREE.EdgesGeometry(g, 28)),
    [phalanxGeoms]
  );

  const phalanxMeshRefs = useRef<Array<THREE.Mesh | null>>([]);
  const phalanxGlowRefs = useRef<Array<THREE.Mesh | null>>([]);
  const phalanxWireRefs = useRef<Array<THREE.LineSegments | null>>([]);
  const jointMeshRefs = useRef<Array<THREE.Mesh | null>>([]);
  const jointGlowRefs = useRef<Array<THREE.Mesh | null>>([]);
  const nailMeshRefs = useRef<Array<THREE.Mesh | null>>([]);

  const fingerStrainWeight = useMemo(() => {
    const w: Record<FingerKey | 'palm', number> = {
      palm: 0,
      thumb: 0,
      index: 0,
      middle: 0,
      ring: 0,
      pinky: 0,
    };
    if (!handTremor || !handTremor.handIssueDetected) return w;
    (Object.keys(handTremor.fingerInstability) as FingerKey[]).forEach((fk) => {
      const raw = handTremor.fingerInstability[fk] ?? 0;
      if (handTremor.affectedFingers.includes(fk) || raw >= 28) {
        w[fk] = clamp((raw - 16) / 60, 0.36, 1.0);
      }
    });
    return w;
  }, [handTremor]);

  // Porcelain / Biometric Clinical Skin Palette (matched across palm, tapered phalanges & spherical knuckles!)
  const baseSkinColor = useMemo(
    () => (isDark ? new THREE.Color('#134e6f') : new THREE.Color('#EDF2F7')),
    [isDark]
  );
  const baseEmissiveColor = useMemo(
    () => (isDark ? new THREE.Color('#082f49') : new THREE.Color('#E2E8F0')),
    [isDark]
  );
  const tremorSkinTint = useMemo(
    () =>
      handTremor?.classification === 'resting_neurological_flag'
        ? new THREE.Color(isDark ? '#dc2626' : '#ef4444')
        : new THREE.Color(isDark ? '#f59e0b' : '#f97316'),
    [handTremor?.classification, isDark]
  );
  const tremorAuraHex =
    handTremor?.classification === 'resting_neurological_flag' ? '#ef4444' : '#f59e0b';

  const calloutSpecs = useMemo(() => buildHandCalloutSpec(handTremor, lang), [handTremor, lang]);

  const calloutItems = useMemo(() => {
    if (!handTremor) return [];
    const pts = landmarks.length >= 21 ? landmarks : createCanonicalHandLandmarks();
    const tf = computeHandTransform1to1(pts, videoAspect, 1.35);

    return calloutSpecs.map((spec, idx) => {
      const p = pts[spec.landmarkIndex] || pts[8];
      const wx = -(p.x - tf.cx) * tf.aspect * tf.uniformScale;
      const wy = -(p.y - tf.cy) * tf.uniformScale;
      const wz = -(p.z - tf.cz) * tf.aspect * tf.zScale * tf.uniformScale;

      const rightMargin = wx >= -0.05 ? 1 : -1;
      const anchor: [number, number, number] = [wx, wy, wz + 0.055];
      const pinTip: [number, number, number] = [
        wx + rightMargin * 0.14,
        wy + (idx % 2 === 0 ? 0.06 : -0.06),
        wz + 0.08,
      ];

      const accentHex =
        spec.severity === 'critical'
          ? '#DC2626'
          : spec.severity === 'warning'
          ? '#D97706'
          : '#0284C7';

      const leaderObj = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(...anchor),
          new THREE.Vector3(...pinTip),
        ]),
        new THREE.LineBasicMaterial({
          color: accentHex,
          transparent: true,
          opacity: 0.72,
          depthTest: false,
        })
      );
      leaderObj.renderOrder = 25;

      return {
        ...spec,
        side: (rightMargin > 0 ? 'right' : 'left') as 'left' | 'right',
        anchor,
        elbow: pinTip,
        labelPos: pinTip,
        leaderObj,
      };
    });
  }, [calloutSpecs, handTremor, landmarks, videoAspect]);

  // Scratch vectors & basis matrices for zero-GC 60-FPS sculpting
  const pWrist = useMemo(() => new THREE.Vector3(), []);
  const pThumbCmc = useMemo(() => new THREE.Vector3(), []);
  const pThumbMcp = useMemo(() => new THREE.Vector3(), []);
  const pIdxMcp = useMemo(() => new THREE.Vector3(), []);
  const pMidMcp = useMemo(() => new THREE.Vector3(), []);
  const pRngMcp = useMemo(() => new THREE.Vector3(), []);
  const pPnkMcp = useMemo(() => new THREE.Vector3(), []);
  const uAxisX = useMemo(() => new THREE.Vector3(), []);
  const uAxisY = useMemo(() => new THREE.Vector3(), []);
  const uAxisZ = useMemo(() => new THREE.Vector3(), []);
  const archPt = useMemo(() => new THREE.Vector3(), []);
  const spineCenter = useMemo(() => new THREE.Vector3(), []);
  const tmpA = useMemo(() => new THREE.Vector3(), []);
  const tmpB = useMemo(() => new THREE.Vector3(), []);
  const tmpDir = useMemo(() => new THREE.Vector3(), []);
  const segAxisX = useMemo(() => new THREE.Vector3(), []);
  const segAxisZ = useMemo(() => new THREE.Vector3(), []);
  const rotMat = useMemo(() => new THREE.Matrix4(), []);
  const tmpQuat = useMemo(() => new THREE.Quaternion(), []);
  const tmpCol = useMemo(() => new THREE.Color(), []);
  const tmpEmissive = useMemo(() => new THREE.Color(), []);

  useFrame((_, delta) => {
    timeRef.current += delta;

    const livePts =
      scanPhase === 'scanning' &&
      liveHandLandmarksRef?.current &&
      liveHandLandmarksRef.current.length >= 21
        ? liveHandLandmarksRef.current
        : null;

    const activeSide =
      scanPhase === 'scanning' && liveHandednessRef?.current
        ? liveHandednessRef.current
        : handedness;

    const source =
      livePts ||
      (landmarks && landmarks.length >= 21
        ? landmarks
        : createCanonicalHandLandmarks(activeSide));
    const tf = computeHandTransform1to1(source, videoAspect, 1.35);

    if (!emaRef.current) {
      emaRef.current = new Float32Array(21 * 3);
      for (let i = 0; i < 21; i++) {
        emaRef.current[i * 3] = -(source[i].x - tf.cx) * tf.aspect * tf.uniformScale;
        emaRef.current[i * 3 + 1] = -(source[i].y - tf.cy) * tf.uniformScale;
        emaRef.current[i * 3 + 2] = -(source[i].z - tf.cz) * tf.aspect * tf.zScale * tf.uniformScale;
      }
    }

    const ema = emaRef.current;
    const alpha = livePts ? 1 - Math.exp(-20 * Math.min(delta, 0.05)) : 0.35;
    const freqHz = handTremor?.dominantFreqHz || 7.2;
    const pulse = 0.5 + 0.5 * Math.sin(timeRef.current * 4.6);

    for (let i = 0; i < 21; i++) {
      const fk = JOINT_TO_FINGER[i];
      const strain = fingerStrainWeight[fk];
      const isDistalOrMid =
        i === 3 || i === 4 || i === 7 || i === 8 || i === 11 || i === 12 || i === 15 || i === 16 || i === 19 || i === 20;
      const microOsc =
        !livePts && strain > 0.25 && isDistalOrMid
          ? Math.sin(timeRef.current * Math.PI * 2 * Math.min(freqHz, 8.5) + i * 0.6) * 0.0065 * strain
          : 0;

      const tx = -(source[i].x - tf.cx) * tf.aspect * tf.uniformScale + microOsc;
      const ty = -(source[i].y - tf.cy) * tf.uniformScale;
      const tz = -(source[i].z - tf.cz) * tf.aspect * tf.zScale * tf.uniformScale;

      ema[i * 3] += (tx - ema[i * 3]) * alpha;
      ema[i * 3 + 1] += (ty - ema[i * 3 + 1]) * alpha;
      ema[i * 3 + 2] += (tz - ema[i * 3 + 2]) * alpha;
    }

    // Build Orthonormal Hand Coordinate Basis & True 3D Palm Width `W`
    pWrist.set(ema[0], ema[1], ema[2]);
    pThumbCmc.set(ema[3], ema[4], ema[5]);
    pThumbMcp.set(ema[6], ema[7], ema[8]);
    pIdxMcp.set(ema[15], ema[16], ema[17]);
    pMidMcp.set(ema[27], ema[28], ema[29]);
    pRngMcp.set(ema[39], ema[40], ema[41]);
    pPnkMcp.set(ema[51], ema[52], ema[53]);

    const palmW = clamp(pIdxMcp.distanceTo(pPnkMcp), 0.42, 1.05);

    // Longitudinal axis uAxisY: Wrist(0) -> Midpoint of Middle(9) & Ring(13) MCPs
    uAxisY.addVectors(pMidMcp, pRngMcp).multiplyScalar(0.5).sub(pWrist);
    if (uAxisY.lengthSq() < 1e-5) uAxisY.set(0, 1, 0);
    uAxisY.normalize();

    // Transverse axis uAxisX: Pinky MCP(17) -> Index MCP(5) orthogonalized against uAxisY (+uAxisX = radial / thumb side)
    uAxisX.subVectors(pIdxMcp, pPnkMcp);
    uAxisX.addScaledVector(uAxisY, -uAxisX.dot(uAxisY));
    if (uAxisX.lengthSq() < 1e-5) uAxisX.set(1, 0, 0);
    uAxisX.normalize();

    // Thickness normal uAxisZ: points forward (+Z toward viewer) for consistent palmar/dorsal relief
    uAxisZ.crossVectors(uAxisX, uAxisY).normalize();
    if (uAxisZ.z < 0) {
      uAxisZ.negate();
    }

    // =========================================================================
    // A. SCULPTED 3D LOFTED PALM + FOREARM WRIST VOLUME (Water-Tight Closed Solid)
    // =========================================================================
    const palmPos = palmLoft.surfaceGeom.attributes.position.array as Float32Array;
    // Row normalized heights from forearm cuff (-0.28) -> wrist (0.0) -> distal web margin (1.07)
    const rowAlphas = [-0.28, -0.13, 0.0, 0.18, 0.38, 0.58, 0.76, 0.91, 1.0, 1.065];
    const rowHalfWidths = [0.35, 0.365, 0.385, 0.44, 0.51, 0.545, 0.555, 0.56, 0.555, 0.50];
    const rowHalfThicks = [0.22, 0.228, 0.235, 0.245, 0.24, 0.22, 0.195, 0.172, 0.145, 0.032];

    for (let r = 0; r < PALM_ROWS; r++) {
      const v = rowAlphas[r];
      const hw = rowHalfWidths[r] * palmW;
      const ht = rowHalfThicks[r] * palmW;

      for (let s = 0; s <= PALM_SEGS; s++) {
        const ang = (s / PALM_SEGS) * Math.PI * 2;
        const cosA = Math.cos(ang); // -1 = ulnar (pinky), +1 = radial (thumb/index)
        const sinA = Math.sin(ang); // +1 = front (+uAxisZ), -1 = back (-uAxisZ)

        if (v <= 0) {
          // Smooth elliptical wrist & distal forearm cross-section
          spineCenter.copy(pWrist).addScaledVector(uAxisY, v * palmW);
          // Superellipse rounding for natural anatomical wrist cross-section
          const radX = Math.sign(cosA) * Math.pow(Math.abs(cosA), 0.88) * hw;
          const radZ = Math.sign(sinA) * Math.pow(Math.abs(sinA), 0.92) * ht;

          const dst = (r * PALM_RING_VERTS + s) * 3;
          palmPos[dst] = spineCenter.x + uAxisX.x * radX + uAxisZ.x * radZ;
          palmPos[dst + 1] = spineCenter.y + uAxisX.y * radX + uAxisZ.y * radZ;
          palmPos[dst + 2] = spineCenter.z + uAxisX.z * radX + uAxisZ.z * radZ;
        } else {
          // Interpolate smoothly from Carpal Wrist(0) to Curved 3D Metacarpal Knuckle Arch (17-13-9-5)
          const archT = clamp(v, 0, 1);
          sampleKnuckleArchPoint(ema, cosA, archPt);

          // Extend slightly beyond outer MCP centers (5 and 17) so outer palm borders wrap around proximal finger bases!
          const edgePad = cosA * 0.115 * palmW * smoothStep(0.15, 0.95, archT);
          archPt.addScaledVector(uAxisX, edgePad);

          if (v > 1.0) {
            // Distal web arch advancing slightly into finger bases with subtle interdigital scallops
            const scallop = 1.0 - 0.35 * Math.pow(Math.sin(cosA * Math.PI * 1.5), 2);
            archPt.addScaledVector(uAxisY, (v - 1.0) * palmW * scallop);
          }

          // Wrist anchor point at matching transverse coordinate
          tmpA.copy(pWrist).addScaledVector(uAxisX, cosA * 0.385 * palmW);

          // Blend wrist point -> knuckle arch point
          spineCenter.lerpVectors(tmpA, archPt, smoothStep(0, 1, archT));

          // Radial Thenar Eminence muscular bulge around Thumb CMC(1) for v in [0.1..0.75]
          const thenarWeight =
            cosA > 0
              ? Math.pow(cosA, 1.6) * Math.sin(clamp((archT - 0.04) / 0.78, 0, 1) * Math.PI)
              : 0;
          if (thenarWeight > 0.001) {
            tmpB.lerpVectors(pThumbCmc, pThumbMcp, 0.32);
            spineCenter.lerp(tmpB, thenarWeight * 0.42);
          }

          // Ulnar Hypothenar muscular curve on pinky border
          const hypothenarWeight =
            cosA < 0
              ? Math.pow(-cosA, 1.8) * Math.sin(clamp(archT / 0.92, 0, 1) * Math.PI)
              : 0;

          // Thickness profile: tapers at extreme radial/ulnar borders (`sqrt(1 - 0.42*cosA^4)`),
          // swells over thenar & hypothenar pads, and dips subtly in the central palmar hollow!
          const borderRound = Math.sqrt(Math.max(0.18, 1.0 - 0.44 * Math.pow(cosA, 4)));
          const centralHollow =
            sinA > 0 && archT > 0.28 && archT < 0.86
              ? -0.032 * palmW * (1 - Math.min(1, cosA * cosA * 1.8)) * Math.sin(((archT - 0.28) / 0.58) * Math.PI)
              : 0;
          const padSwell =
            sinA > 0 ? (thenarWeight * 0.068 + hypothenarWeight * 0.038) * palmW : thenarWeight * 0.02 * palmW;

          const thickOffset = sinA * ht * borderRound + centralHollow + padSwell;

          const dst = (r * PALM_RING_VERTS + s) * 3;
          palmPos[dst] = spineCenter.x + uAxisZ.x * thickOffset;
          palmPos[dst + 1] = spineCenter.y + uAxisZ.y * thickOffset;
          palmPos[dst + 2] = spineCenter.z + uAxisZ.z * thickOffset;
        }
      }
    }

    // Proximal & distal poles for 100% water-tight closed palm solid
    const proxIdx = PALM_CAP_START * 3;
    tmpA.copy(pWrist).addScaledVector(uAxisY, -0.29 * palmW);
    palmPos[proxIdx] = tmpA.x;
    palmPos[proxIdx + 1] = tmpA.y;
    palmPos[proxIdx + 2] = tmpA.z;

    const distIdx = (PALM_CAP_START + 1) * 3;
    sampleKnuckleArchPoint(ema, 0, archPt);
    archPt.addScaledVector(uAxisY, 0.065 * palmW);
    palmPos[distIdx] = archPt.x;
    palmPos[distIdx + 1] = archPt.y;
    palmPos[distIdx + 2] = archPt.z;

    palmLoft.surfaceGeom.attributes.position.needsUpdate = true;
    palmLoft.surfaceGeom.computeVertexNormals();

    // =========================================================================
    // B. SCULPTED THENAR THUMB-BASE & ADDUCTOR POLLICIS WEB VOLUME
    // =========================================================================
    const thPos = thenarLoft.surfaceGeom.attributes.position.array as Float32Array;
    // Anchor inside radial palm (`0.42*P_0 + 0.38*P_5 + 0.20*P_9`) -> Thumb CMC(1) -> Thumb MCP(2)
    tmpA
      .copy(pWrist)
      .multiplyScalar(0.42)
      .addScaledVector(pIdxMcp, 0.38)
      .addScaledVector(pMidMcp, 0.2);

    for (let r = 0; r < THENAR_ROWS; r++) {
      const tv = r / (THENAR_ROWS - 1); // 0 = deep palm root, 0.55 = CMC(1), 1.0 = MCP(2)
      if (tv < 0.5) {
        spineCenter.lerpVectors(tmpA, pThumbCmc, tv * 2.0);
      } else {
        spineCenter.lerpVectors(pThumbCmc, pThumbMcp, (tv - 0.5) * 2.0);
      }
      // Gently pull upper web toward Index MCP(5) to form smooth thumb-index webbing
      const webPull = Math.sin(tv * Math.PI) * 0.22;
      spineCenter.lerp(pIdxMcp, webPull);

      const rx = lerp(0.185, 0.114, tv) * palmW;
      const rz = lerp(0.175, 0.106, tv) * palmW;

      for (let s = 0; s <= THENAR_SEGS; s++) {
        const ang = (s / THENAR_SEGS) * Math.PI * 2;
        const lx = Math.cos(ang) * rx;
        const lz = Math.sin(ang) * rz;
        const dst = (r * THENAR_RING_VERTS + s) * 3;
        thPos[dst] = spineCenter.x + uAxisX.x * lx + uAxisZ.x * lz;
        thPos[dst + 1] = spineCenter.y + uAxisX.y * lx + uAxisZ.y * lz;
        thPos[dst + 2] = spineCenter.z + uAxisX.z * lx + uAxisZ.z * lz;
      }
    }

    const thCapStart = THENAR_ROWS * THENAR_RING_VERTS;
    thPos[thCapStart * 3] = tmpA.x;
    thPos[thCapStart * 3 + 1] = tmpA.y;
    thPos[thCapStart * 3 + 2] = tmpA.z;
    thPos[(thCapStart + 1) * 3] = pThumbMcp.x;
    thPos[(thCapStart + 1) * 3 + 1] = pThumbMcp.y;
    thPos[(thCapStart + 1) * 3 + 2] = pThumbMcp.z;

    thenarLoft.surfaceGeom.attributes.position.needsUpdate = true;
    thenarLoft.surfaceGeom.computeVertexNormals();

    // =========================================================================
    // C. TAPERED CAPSULE PHALANGES, SPHERICAL KNUCKLES & 3D FINGERNAIL CAPS
    // =========================================================================
    for (let i = 1; i < 21; i++) {
      const jMesh = jointMeshRefs.current[i];
      const gMesh = jointGlowRefs.current[i];
      const fk = JOINT_TO_FINGER[i];
      const strain = fingerStrainWeight[fk];
      const rWorld = JOINT_RADIUS_RATIO[i] * palmW;

      if (jMesh) {
        jMesh.position.set(ema[i * 3], ema[i * 3 + 1], ema[i * 3 + 2]);
        // Slightly elliptical dorsal-palmar knuckle & fingertip pad shape aligned to hand orientation
        rotMat.makeBasis(uAxisX, uAxisY, uAxisZ);
        tmpQuat.setFromRotationMatrix(rotMat);
        jMesh.quaternion.copy(tmpQuat);
        jMesh.scale.set(rWorld * 1.02, rWorld * 1.02, rWorld * 0.88);

        const mat = jMesh.material as THREE.MeshPhysicalMaterial;
        tmpCol.copy(baseSkinColor).lerp(tremorSkinTint, strain * 0.62);
        mat.color.copy(tmpCol);
        tmpEmissive.copy(baseEmissiveColor).lerp(tremorSkinTint, strain * (0.55 + 0.25 * pulse));
        mat.emissive.copy(tmpEmissive);
        mat.emissiveIntensity = strain > 0.15 ? 0.28 + 0.24 * strain * pulse : isDark ? 0.24 : 0.04;
      }

      if (gMesh) {
        const showGlow = strain > 0.18 && (i === 4 || i === 8 || i === 12 || i === 16 || i === 20);
        gMesh.visible = showGlow;
        if (showGlow) {
          gMesh.position.set(ema[i * 3], ema[i * 3 + 1], ema[i * 3 + 2]);
          const haloR = rWorld * (1.75 + 0.35 * pulse * strain);
          gMesh.scale.set(haloR, haloR, haloR);
          (gMesh.material as THREE.MeshBasicMaterial).opacity = 0.16 + 0.16 * strain * pulse;
        }
      }
    }

    let nailCursor = 0;
    for (let b = 0; b < PHALANX_SEGMENTS.length; b++) {
      const seg = PHALANX_SEGMENTS[b];
      const mesh = phalanxMeshRefs.current[b];
      const wire = phalanxWireRefs.current[b];
      const glow = phalanxGlowRefs.current[b];
      if (!mesh) continue;

      tmpA.set(ema[seg.a * 3], ema[seg.a * 3 + 1], ema[seg.a * 3 + 2]);
      tmpB.set(ema[seg.b * 3], ema[seg.b * 3 + 1], ema[seg.b * 3 + 2]);
      tmpDir.subVectors(tmpB, tmpA);
      const len = tmpDir.length() || 0.001;
      tmpDir.normalize();

      // Build smooth local anatomical basis for this phalanx so cross-section flattens naturally along uAxisZ
      segAxisX.crossVectors(tmpDir, uAxisZ);
      if (segAxisX.lengthSq() < 1e-5) {
        segAxisX.copy(uAxisX);
      } else {
        segAxisX.normalize();
      }
      segAxisZ.crossVectors(segAxisX, tmpDir).normalize();
      rotMat.makeBasis(segAxisX, tmpDir, segAxisZ);
      tmpQuat.setFromRotationMatrix(rotMat);

      const rBase = seg.rBaseRatio * palmW;
      mesh.position.copy(tmpA).add(tmpB).multiplyScalar(0.5);
      mesh.quaternion.copy(tmpQuat);
      mesh.scale.set(rBase, len, rBase * 0.87);

      const strain = fingerStrainWeight[seg.finger];
      const mat = mesh.material as THREE.MeshPhysicalMaterial;
      tmpCol.copy(baseSkinColor).lerp(tremorSkinTint, strain * 0.62);
      mat.color.copy(tmpCol);
      tmpEmissive.copy(baseEmissiveColor).lerp(tremorSkinTint, strain * (0.55 + 0.25 * pulse));
      mat.emissive.copy(tmpEmissive);
      mat.emissiveIntensity = strain > 0.15 ? 0.28 + 0.24 * strain * pulse : isDark ? 0.24 : 0.04;

      if (wire) {
        wire.position.copy(mesh.position);
        wire.quaternion.copy(tmpQuat);
        wire.scale.set(rBase * 1.004, len, rBase * 0.874);
      }

      // Soft volumetric outer aura shell around tremoring phalanges (zero harsh stick lines!)
      if (glow) {
        const showGlow = strain > 0.18;
        glow.visible = showGlow;
        if (showGlow) {
          const swell = 1.32 + 0.18 * pulse * strain;
          glow.position.copy(mesh.position);
          glow.quaternion.copy(tmpQuat);
          glow.scale.set(rBase * swell, len * 1.04, rBase * 0.87 * swell);
          (glow.material as THREE.MeshBasicMaterial).opacity = 0.12 + 0.13 * strain * pulse;
        }
      }

      // Position subtle pearlescent 3D fingernail cap on distal phalanx
      if (seg.isDistal) {
        const nail = nailMeshRefs.current[nailCursor++];
        if (nail) {
          const rTip = seg.rTipRatio * palmW;
          nail.position
            .copy(tmpA)
            .lerp(tmpB, 0.66)
            .addScaledVector(segAxisZ, rTip * 0.74);
          nail.quaternion.copy(tmpQuat);
          nail.scale.set(rTip * 0.76, Math.min(len * 0.48, rTip * 1.28), rTip * 0.22);
        }
      }
    }

    // Update subtle holographic forearm cuff rings below wrist
    const cArr = wristCuffGeom.attributes.position.array as Float32Array;
    const segs = 32;
    for (let r = 0; r < 2; r++) {
      const yDist = (-0.28 - r * 0.085) * palmW;
      const rx = (0.365 + r * 0.015) * palmW;
      const rz = (0.235 + r * 0.01) * palmW;
      spineCenter.copy(pWrist).addScaledVector(uAxisY, yDist);
      for (let s = 0; s <= segs; s++) {
        const ang = (s / segs) * Math.PI * 2;
        const lx = Math.cos(ang) * rx;
        const lz = Math.sin(ang) * rz;
        const dst = (r * (segs + 1) + s) * 3;
        cArr[dst] = spineCenter.x + uAxisX.x * lx + uAxisZ.x * lz;
        cArr[dst + 1] = spineCenter.y + uAxisX.y * lx + uAxisZ.y * lz;
        cArr[dst + 2] = spineCenter.z + uAxisX.z * lx + uAxisZ.z * lz;
      }
    }
    wristCuffGeom.attributes.position.needsUpdate = true;

    if (gl?.domElement) {
      const toUV = (pt: [number, number, number]): [number, number] => {
        projVec.set(pt[0], pt[1], pt[2]).project(camera);
        return [(projVec.x + 1) * 0.5, (1 - projVec.y) * 0.5];
      };
      const projectedList: ProjectedCallout2D[] = calloutItems.map((c) => ({
        id: c.id,
        title: c.title,
        detail: c.detail,
        severity: c.severity,
        side: c.side,
        anchorUV: toUV(c.anchor),
        elbowUV: toUV(c.elbow),
        labelUV: toUV(c.labelPos),
      }));
      (gl.domElement as any).__neuropainHandCallouts = projectedList;
    }
  });

  const skinMeshProps = {
    color: isDark ? '#134e6f' : '#EDF2F7',
    emissive: isDark ? '#082f49' : '#E2E8F0',
    emissiveIntensity: isDark ? 0.24 : 0.04,
    roughness: isDark ? 0.30 : 0.36,
    metalness: isDark ? 0.08 : 0.02,
    sheen: 0.62,
    sheenRoughness: 0.35,
    sheenColor: isDark ? '#67e8f9' : '#BAE6FD',
    clearcoat: isDark ? 0.45 : 0.36,
    clearcoatRoughness: 0.28,
  };

  const faintMeshLineColor = isDark ? '#38bdf8' : '#0284C7';
  const faintMeshLineOpacity = isDark ? 0.12 : 0.09;

  return (
    <group>
      {/* 1. Sculpted Closed 3D Volumetric Palm + Wrist Mesh */}
      <mesh geometry={palmLoft.surfaceGeom}>
        <meshPhysicalMaterial {...skinMeshProps} side={THREE.DoubleSide} />
      </mesh>
      <lineSegments geometry={palmLoft.wireGeom} renderOrder={4}>
        <lineBasicMaterial
          color={faintMeshLineColor}
          transparent
          opacity={faintMeshLineOpacity}
          depthWrite={false}
        />
      </lineSegments>

      {/* 2. Sculpted Muscular Thenar Thumb-Web Volume */}
      <mesh geometry={thenarLoft.surfaceGeom}>
        <meshPhysicalMaterial {...skinMeshProps} side={THREE.DoubleSide} />
      </mesh>

      {/* 3. Anatomically Tapered Phalanges + Faint Clinical Mesh Lines + Soft Volumetric Tremor Aura */}
      {PHALANX_SEGMENTS.map((_, idx) => (
        <React.Fragment key={`phalanx_${idx}`}>
          <mesh
            geometry={phalanxGeoms[idx]}
            ref={(el) => {
              phalanxMeshRefs.current[idx] = el;
            }}
          >
            <meshPhysicalMaterial {...skinMeshProps} />
          </mesh>

          <lineSegments
            geometry={phalanxWireGeoms[idx]}
            renderOrder={4}
            ref={(el) => {
              phalanxWireRefs.current[idx] = el;
            }}
          >
            <lineBasicMaterial
              color={faintMeshLineColor}
              transparent
              opacity={faintMeshLineOpacity * 0.85}
              depthWrite={false}
            />
          </lineSegments>

          <mesh
            geometry={phalanxGeoms[idx]}
            visible={false}
            renderOrder={14}
            ref={(el) => {
              phalanxGlowRefs.current[idx] = el;
            }}
          >
            <meshBasicMaterial
              color={tremorAuraHex}
              transparent
              opacity={0.16}
              depthWrite={false}
              side={THREE.FrontSide}
            />
          </mesh>
        </React.Fragment>
      ))}

      {/* 4. Seamless Skin-Blended Spherical Knuckles (MCP, PIP, DIP) & Rounded Fingertip Pads */}
      {Array.from({ length: 21 }, (_, idx) => {
        if (idx === 0) return null;
        return (
          <React.Fragment key={`knuckle_${idx}`}>
            <mesh
              ref={(el) => {
                jointMeshRefs.current[idx] = el;
              }}
            >
              <sphereGeometry args={[1, 22, 20]} />
              <meshPhysicalMaterial {...skinMeshProps} />
            </mesh>

            <mesh
              visible={false}
              renderOrder={15}
              ref={(el) => {
                jointGlowRefs.current[idx] = el;
              }}
            >
              <sphereGeometry args={[1, 18, 16]} />
              <meshBasicMaterial
                color={tremorAuraHex}
                transparent
                opacity={0.2}
                depthWrite={false}
              />
            </mesh>
          </React.Fragment>
        );
      })}

      {/* 5. Subtle Pearlescent 3D Fingernail Caps on All 5 Distal Phalanges */}
      {DISTAL_PHALANX_INDICES.map((_, nIdx) => (
        <mesh
          key={`nail_${nIdx}`}
          ref={(el) => {
            nailMeshRefs.current[nIdx] = el;
          }}
        >
          <sphereGeometry args={[1, 18, 14]} />
          <meshPhysicalMaterial
            color={isDark ? '#bae6fd' : '#F8FAFC'}
            emissive={isDark ? '#0e7490' : '#E2E8F0'}
            emissiveIntensity={isDark ? 0.18 : 0.05}
            roughness={0.18}
            metalness={0.04}
            clearcoat={0.88}
            clearcoatRoughness={0.14}
            transparent
            opacity={isDark ? 0.72 : 0.88}
          />
        </mesh>
      ))}

      {/* Subtle Biometric Wrist Cuff Rings */}
      <lineSegments geometry={wristCuffGeom}>
        <lineBasicMaterial
          color={isDark ? '#22d3ee' : '#0284C7'}
          transparent
          opacity={isDark ? 0.24 : 0.28}
        />
      </lineSegments>

      {/* Tiny Glowing 3D Joint Dot Markers + Thin Radial Pins (Zero overlapping <Html> boxes!) */}
      {calloutItems.map((c) => {
        const isCritical = c.severity === 'critical';
        const isWarning = c.severity === 'warning';
        const dotColor = isCritical ? '#DC2626' : isWarning ? '#D97706' : '#0284C7';

        return (
          <group key={c.id}>
            <mesh position={c.anchor} renderOrder={26}>
              <sphereGeometry args={[0.026, 16, 16]} />
              <meshBasicMaterial color={dotColor} depthTest={false} />
            </mesh>
            <mesh position={c.anchor} renderOrder={25}>
              <sphereGeometry args={[0.05, 16, 16]} />
              <meshBasicMaterial color={dotColor} transparent opacity={0.25} depthTest={false} />
            </mesh>
            <primitive object={c.leaderObj} />
            <mesh position={c.elbow} renderOrder={26}>
              <sphereGeometry args={[0.013, 12, 12]} />
              <meshBasicMaterial color={dotColor} depthTest={false} />
            </mesh>
          </group>
        );
      })}
    </group>
  );
}

function smoothStep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / Math.max(1e-5, edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

interface Hand3DViewerProps {
  lang: Language;
  theme: ThemeMode;
  scanPhase: 'idle' | 'scanning' | 'analyzing' | 'complete';
  handTremor: HandTremorMetrics | null;
  videoAspect?: number;
  liveHandLandmarksRef?: React.MutableRefObject<Point3D[]>;
  liveHandednessRef?: React.MutableRefObject<'Left' | 'Right'>;
  viewerRef?: React.MutableRefObject<DigitalTwinViewerHandle | null>;
}

const Hand3DViewer = forwardRef<DigitalTwinViewerHandle, Hand3DViewerProps>(function Hand3DViewer(
  {
    lang,
    theme,
    scanPhase,
    handTremor,
    videoAspect = 16 / 9,
    liveHandLandmarksRef,
    liveHandednessRef,
    viewerRef,
  },
  ref
) {
  const t = TRANSLATIONS[lang];
  const isDark = theme === 'dark';
  const controlsRef = useRef<any>(null);
  const sceneCtxRef = useRef<ThreeSceneContext | null>(null);
  const [liveSideUi, setLiveSideUi] = React.useState<'Left' | 'Right'>('Right');

  useEffect(() => {
    if (scanPhase !== 'scanning') return;
    const id = window.setInterval(() => {
      if (liveHandednessRef?.current) {
        setLiveSideUi(liveHandednessRef.current);
      }
    }, 180);
    return () => window.clearInterval(id);
  }, [liveHandednessRef, scanPhase]);

  const activeHandedness: 'Left' | 'Right' =
    scanPhase === 'scanning' ? liveSideUi : handTremor?.handedness || liveSideUi || 'Right';
  const landmarks = handTremor?.landmarks || createCanonicalHandLandmarks(activeHandedness);
  const cornerHudCallouts = useMemo(
    () => buildHandCalloutSpec(handTremor, lang, activeHandedness),
    [activeHandedness, handTremor, lang]
  );

  const captureSnapshotFn = React.useCallback((): string | null => {
    if (typeof document === 'undefined') return null;
    const ctx3d = sceneCtxRef.current;
    if (!ctx3d || !ctx3d.gl?.domElement) return null;

    try {
      ctx3d.gl.render(ctx3d.scene, ctx3d.camera);

      const webglCanvas = ctx3d.gl.domElement;
      if (webglCanvas.width === 0 || webglCanvas.height === 0) return null;

      const W = 960;
      const H = 540;
      const outCanvas = document.createElement('canvas');
      outCanvas.width = W;
      outCanvas.height = H;
      const ctx = outCanvas.getContext('2d');
      if (!ctx) return null;

      renderSnapshotCanvasBackground(ctx, W, H, isDark);

      const srcAspect = webglCanvas.width / webglCanvas.height;
      const dstAspect = W / H;
      let drawW = W;
      let drawH = H;
      if (srcAspect > dstAspect) drawH = W / srcAspect;
      else drawW = H * srcAspect;
      const ox = (W - drawW) * 0.5;
      const oy = (H - drawH) * 0.5;

      ctx.drawImage(webglCanvas, ox, oy, drawW, drawH);

      const liveCallouts: ProjectedCallout2D[] =
        (webglCanvas as any).__neuropainHandCallouts || [];
      const remapped: ProjectedCallout2D[] = liveCallouts.map((c) => ({
        ...c,
        anchorUV: [(ox + c.anchorUV[0] * drawW) / W, (oy + c.anchorUV[1] * drawH) / H],
        elbowUV: [(ox + c.elbowUV[0] * drawW) / W, (oy + c.elbowUV[1] * drawH) / H],
        labelUV: [(ox + c.labelUV[0] * drawW) / W, (oy + c.labelUV[1] * drawH) / H],
      }));

      renderCalloutBadgesOnSnapshot2D(ctx, W, H, remapped, isDark, t.viewer3d.handTitle);

      return outCanvas.toDataURL('image/png');
    } catch {
      return null;
    }
  }, [isDark, t]);

  useImperativeHandle(ref, () => ({ captureSnapshot: captureSnapshotFn }), [captureSnapshotFn]);

  useEffect(() => {
    if (viewerRef) {
      viewerRef.current = { captureSnapshot: captureSnapshotFn };
      return () => {
        viewerRef.current = null;
      };
    }
  }, [viewerRef, captureSnapshotFn]);

  return (
    <div
      className={`flex flex-col rounded-2xl border p-4 transition-colors ${
        isDark
          ? 'border-medtech-border bg-medtech-panel/90 text-slate-100 shadow-xl shadow-black/30'
          : 'border-[#CBD5E1] bg-[#FFFFFF] text-[#0F172A] shadow-hospital'
      }`}
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Hand className={`h-4 w-4 ${isDark ? 'text-emerald-400' : 'text-[#0D9488]'}`} />
          <h2 className="text-sm font-extrabold">{t.viewer3d.handTitle}</h2>
          <span
            className={`rounded px-2 py-0.5 font-mono text-[10px] font-bold ${
              isDark
                ? 'bg-emerald-500/15 text-emerald-400'
                : 'border border-[#99F6E4] bg-[#CCFBF1] text-[#0F766E]'
            }`}
          >
            {formatHandednessLabel(activeHandedness, lang)} • {t.viewer3d.handMetricBadge}
          </span>
        </div>

        <button
          type="button"
          onClick={() => controlsRef.current?.reset()}
          className={`flex items-center gap-1 rounded-lg border px-2.5 py-1 text-[11px] font-semibold transition ${
            isDark
              ? 'border-slate-700 text-slate-300 hover:bg-slate-800'
              : 'border-[#CBD5E1] bg-[#F8FAFC] text-[#0F172A] hover:bg-[#E2E8F0]'
          }`}
        >
          <RotateCcw className="h-3 w-3" />
          <span>{t.viewer3d.resetCamera}</span>
        </button>
      </div>

      <div
        id="neuropain-hand-3d-canvas-wrapper"
        className={`relative z-0 h-[385px] w-full overflow-hidden rounded-xl border sm:h-[415px] ${
          isDark
            ? 'border-slate-800 bg-[#050a14]'
            : 'border-[#CBD5E1] bg-gradient-to-b from-[#E2E8F0] to-[#F8FAFC]'
        }`}
      >
        <Canvas
          camera={{ position: [0, 0, 3.3], fov: 40 }}
          gl={{ preserveDrawingBuffer: true, antialias: true, alpha: true }}
        >
          <ambientLight intensity={isDark ? 0.68 : 0.84} />
          <directionalLight position={[2.3, 3.1, 4.3]} intensity={isDark ? 1.52 : 1.42} />
          <directionalLight
            position={[-2.4, -1.0, 2.6]}
            intensity={0.54}
            color={isDark ? '#38bdf8' : '#94a3b8'}
          />
          <pointLight
            position={[0, 1.4, -2.5]}
            intensity={0.38}
            color={isDark ? '#14b8a6' : '#0284C7'}
          />

          <Grid
            position={[0, -1.45, 0]}
            args={[10, 10]}
            cellSize={0.35}
            cellThickness={0.65}
            cellColor={isDark ? '#0f2942' : '#CBD5E1'}
            sectionSize={1.4}
            sectionThickness={1.1}
            sectionColor={isDark ? '#0e7490' : '#94A3B8'}
            fadeDistance={8.5}
            infiniteGrid
          />

          <HandTwinScene
            landmarks={landmarks}
            handedness={activeHandedness}
            videoAspect={videoAspect}
            handTremor={handTremor}
            liveHandLandmarksRef={liveHandLandmarksRef}
            liveHandednessRef={liveHandednessRef}
            scanPhase={scanPhase}
            lang={lang}
            theme={theme}
            sceneCtxRef={sceneCtxRef}
          />

          <OrbitControls
            ref={controlsRef}
            enablePan={false}
            minDistance={2.0}
            maxDistance={5.0}
            enableDamping
            dampingFactor={0.08}
          />
        </Canvas>

        {/* SINGLE NON-OVERLAPPING TOP-RIGHT CORNER DIAGNOSTIC HUD CARD (Unobstructed 3D Hand!) */}
        {cornerHudCallouts.length > 0 && scanPhase !== 'scanning' && (
          <div
            className={`pointer-events-none absolute right-3 top-3 z-20 max-w-[225px] space-y-1.5 rounded-xl border px-3 py-2 shadow-lg backdrop-blur-md sm:max-w-[255px] ${
              isDark
                ? 'border-slate-700/85 bg-slate-950/88 text-slate-100'
                : 'border-[#CBD5E1] bg-white/92 text-[#0F172A]'
            }`}
          >
            {cornerHudCallouts.map((c, idx) => {
              const isCrit = c.severity === 'critical';
              const isWarn = c.severity === 'warning';
              const dotHex = isCrit ? '#DC2626' : isWarn ? '#D97706' : '#0284C7';
              return (
                <div
                  key={c.id}
                  className={
                    idx > 0
                      ? `border-t pt-1.5 ${isDark ? 'border-slate-800' : 'border-slate-200/80'}`
                      : ''
                  }
                >
                  <div className="flex items-center gap-1.5 text-[11px] font-extrabold leading-tight">
                    <span
                      style={{ backgroundColor: dotHex }}
                      className={`h-2 w-2 shrink-0 rounded-full ${
                        isCrit || isWarn ? 'animate-pulse' : ''
                      }`}
                    />
                    <span className="truncate">{c.title}</span>
                  </div>
                  <div
                    className={`mt-0.5 pl-3.5 font-mono text-[10px] font-semibold leading-snug ${
                      isDark ? 'text-slate-300' : 'text-[#334155]'
                    }`}
                  >
                    {c.detail}
                  </div>
                </div>
              );
            })}
          </div>
        )}

        {(scanPhase === 'scanning' || scanPhase === 'analyzing') && (
          <div
            className={`pointer-events-none absolute left-3 top-3 z-20 flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-bold shadow-md backdrop-blur ${
              isDark
                ? 'border-emerald-500/45 bg-slate-950/90 text-emerald-300'
                : 'border-[#0D9488] bg-white/95 text-[#0F172A]'
            }`}
          >
            <ScanLine
              className={`h-3.5 w-3.5 animate-pulse ${
                isDark ? 'text-emerald-400' : 'text-[#0D9488]'
              }`}
            />
            <span>4–12 Hz Static Hand Tremor Scan</span>
          </div>
        )}

        <div
          className={`pointer-events-none absolute inset-x-3 bottom-2.5 z-20 flex flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-1.5 text-[10px] font-semibold backdrop-blur ${
            isDark
              ? 'border-slate-800 bg-slate-950/80 text-slate-200'
              : 'border-[#CBD5E1] bg-white/92 text-[#0F172A] shadow-sm'
          }`}
        >
          <div className="flex items-center gap-3">
            {handTremor?.handIssueDetected ? (
              <span className="flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-[#DC2626]" />
                {t.viewer3d.hotspotLegend} ({handTremor.dominantFreqHz} Hz)
              </span>
            ) : (
              <span className="flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-[#16A34A]" />
                {t.cards.hand.stability}: {handTremor?.stabilityScore ?? 90}/100
              </span>
            )}
          </div>
          <span className={`font-mono ${isDark ? 'text-slate-300' : 'text-[#334155]'}`}>
            {t.viewer3d.orbitHint}
          </span>
        </div>
      </div>
    </div>
  );
});

export default Hand3DViewer;
