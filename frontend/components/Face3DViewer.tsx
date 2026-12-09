'use client';

import React, { forwardRef, useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState } from 'react';
import { Canvas } from '@react-three/fiber';
import { Grid, OrbitControls } from '@react-three/drei';
import { FaceLandmarker } from '@mediapipe/tasks-vision';
import * as THREE from 'three';
import { Box, Cpu, Download, Pause, Play, RotateCcw, ScanLine, Sliders, Trash2, UserCheck } from 'lucide-react';
import {
  DepthNormalReliefMaps,
  DiagnosticLayer,
  DiagnosticResult,
  DigitalTwinViewerHandle,
  FrozenFace3DSnapshot,
  Language,
  PersonalizedFaceAnatomy3D,
  PhysiologicalOverlayPluginMode,
  Point3D,
  ThemeMode,
} from '@/types/diagnostic';
import { requestDepthAndNormalMaps } from '@/lib/hybridFaceTracker';
import NeuroHeadTwinScene, {
  GizmoAxisRefs,
  LiveTwinTelemetry,
  TwinSurfaceMode,
} from '@/components/NeuroHeadTwinScene';
import AvatarEnrollment from '@/components/AvatarEnrollment';
import AvatarProgress from '@/components/AvatarProgress';
import AvatarLrSelfCheck from '@/components/AvatarLrSelfCheck';
import type { LoadedArkitHeadAsset } from '@/lib/face3d/arkitHeadModule';
import {
  deleteAvatarProfile,
  exportAvatarProfileJson,
  getSavedAvatarConsent,
  loadAvatarProfile,
  saveAvatarProfile,
  setSavedAvatarConsent,
  type AvatarProfile,
  type HairPreset,
} from '@/lib/avatar/profileStore';
import { PassiveAvatarBuilder, type AutoBuilderSnapshot } from '@/lib/avatar/autoBuilder';
import { TRANSLATIONS } from '@/lib/translations';
import { avatarDebugStore, type AvatarTextureSourceMode } from '@/lib/avatar/avatarDebug';
import { buildSingleLayer3DVisuals, clamp } from '@/lib/facialMath';
import { buildPluginOverlayVisuals } from '@/plugins/BioFace3DPlugin';
import {
  Calibrated3DMMMesh,
  HybridFaceTracker,
  LiveDepthStreamClient,
  UnifiedHeadPoseRefData,
} from '@/lib/hybridFaceTracker';

const NUM_VERTICES = 478;
const CANONICAL_FACE_VERTICES = 468;
export const DEFAULT_Z_SCALE = 1.0;

const NOSE_CONTOUR_CHAINS: number[][] = [
  [168, 6, 197, 195, 5, 4, 1, 2],
  [129, 98, 97, 2, 326, 327, 358],
];

const SAGITTAL_SYMMETRY_CHAIN = [10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 2, 0, 17, 152];

// Sagittal Cephalometric Profile Chain: Nasal Bridge (168) -> Nasal Tip (4) -> Subnasale (2) -> Upper Lip (0) -> Lower Lip (17) -> Labiomental (18) -> Chin Pogonion (152)
const SAGITTAL_PROFILE_CHAIN = [168, 6, 4, 2, 0, 13, 14, 17, 18, 152];

// Mandibular Arch from Right TMJ Condyle (234) -> Right Gonion (172) -> Chin Menton (152) -> Left Gonion (397) -> Left TMJ Condyle (454)
export const MANDIBLE_ARCH_CHAIN = [
  234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454,
];

const UPPER_HAIRLINE_VERTICES = new Set<number>([
  10, 109, 67, 103, 54, 21, 162, 127, 338, 297, 332, 284, 251, 389, 356,
]);

// Anatomical Sub-Regions for Subtle Lifelike Vermilion Lip, Brow, Alar Wing & Eyelid Definition
const VERMILION_LIP_VERTICES = new Set<number>([
  0, 11, 12, 13, 14, 15, 16, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146, 178, 181,
  185, 191, 267, 269, 270, 291, 308, 310, 311, 312, 314, 317, 318, 321, 324, 375, 402, 405, 409, 415,
]);

const BROW_RIDGE_VERTICES = new Set<number>([
  46, 52, 53, 55, 63, 65, 66, 70, 105, 107, 276, 282, 283, 285, 293, 295, 296, 300, 334, 336,
]);

const CRANIAL_ARC_SEGMENTS = 28;
const CRANIAL_ARCS = 4;
const CRANIAL_TOTAL_VERTS = CRANIAL_ARCS * (CRANIAL_ARC_SEGMENTS + 1);

/**
 * Authentic 1:1 Captured User 478-Point MediaPipe Geometry (Zero Artificial Mannequin Distortion):
 * Uses the user's exact pose-de-rotated MediaPipe 3D coordinates (`x * aspectRatio`, `-y`, `-z * 1.35`)
 * with naturally shallow eye sockets (zero deep Z-recess) and authentic lip/nose/jaw proportions.
 */
function buildAnatomicalReliefOffsets(): Float32Array {
  return new Float32Array(NUM_VERTICES);
}

/**
 * Apply subtle 52-Blendshape vertex displacements (blink, brow lift, smile, jaw open/lateral)
 * on top of canonical resting landmarks during Expression Replay in REPORT_VIEW.
 */
function applyBlendshapeReplayOffset(
  idx: number,
  vx: number,
  vy: number,
  vz: number,
  bs: Record<string, number>,
  out: [number, number, number]
): void {
  let dx = 0;
  let dy = 0;
  let dz = 0;

  const blinkR = bs.eyeBlinkRight ?? 0;
  const blinkL = bs.eyeBlinkLeft ?? 0;
  const browUpR = Math.max(bs.browOuterUpRight ?? 0, bs.browInnerUp ?? 0);
  const browUpL = Math.max(bs.browOuterUpLeft ?? 0, bs.browInnerUp ?? 0);
  const smileR = bs.mouthSmileRight ?? 0;
  const smileL = bs.mouthSmileLeft ?? 0;
  const jawOpen = bs.jawOpen ?? 0;
  const jawShift = (bs.jawLeft ?? 0) - (bs.jawRight ?? 0);

  // Upper eyelids close smoothly on blink
  if (idx === 159 || idx === 160 || idx === 158) dy -= blinkR * 0.028;
  if (idx === 386 || idx === 387 || idx === 385) dy -= blinkL * 0.028;

  // Eyebrows elevate on frontalis activation
  if (BROW_RIDGE_VERTICES.has(idx)) {
    dy += (vx < 0 ? browUpR : browUpL) * 0.032;
  }

  // Oral commissures & cheeks lift on zygomaticus smile
  if (idx === 61 || idx === 185 || idx === 40 || idx === 91) {
    dx -= smileR * 0.024;
    dy += smileR * 0.022;
    dz += smileR * 0.008;
  }
  if (idx === 291 || idx === 409 || idx === 270 || idx === 321) {
    dx += smileL * 0.024;
    dy += smileL * 0.022;
    dz += smileL * 0.008;
  }

  // Lower lip & mandible translate on jawOpen / lateral jaw movement
  if (
    idx === 14 ||
    idx === 17 ||
    idx === 18 ||
    idx === 152 ||
    idx === 148 ||
    idx === 377 ||
    idx === 176 ||
    idx === 400 ||
    idx === 149 ||
    idx === 378 ||
    idx === 150 ||
    idx === 379
  ) {
    dy -= jawOpen * 0.055;
    dx += jawShift * 0.028;
  }

  out[0] = vx + dx;
  out[1] = vy + dy;
  out[2] = vz + dz;
}

export interface ProjectedCallout2D {
  id: string;
  title: string;
  detail: string;
  severity: 'critical' | 'warning' | 'info';
  anchorUV: [number, number];
  elbowUV: [number, number];
  labelUV: [number, number];
  side: 'left' | 'right';
}

export interface ThreeSceneContext {
  gl: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.Camera;
}

function drawRoundedRect2D(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

export function renderSnapshotCanvasBackground(
  ctx: CanvasRenderingContext2D,
  W: number,
  H: number,
  isDark: boolean
) {
  const grad = ctx.createLinearGradient(0, 0, 0, H);
  if (isDark) {
    grad.addColorStop(0, '#050a14');
    grad.addColorStop(1, '#0d182c');
  } else {
    grad.addColorStop(0, '#E2E8F0');
    grad.addColorStop(1, '#F8FAFC');
  }
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, W, H);

  ctx.strokeStyle = isDark ? 'rgba(14, 116, 144, 0.16)' : 'rgba(148, 163, 184, 0.25)';
  ctx.lineWidth = 1;
  for (let gx = 75; gx < W; gx += 75) {
    ctx.beginPath();
    ctx.moveTo(gx, 0);
    ctx.lineTo(gx, H);
    ctx.stroke();
  }
  for (let gy = 75; gy < H; gy += 75) {
    ctx.beginPath();
    ctx.moveTo(0, gy);
    ctx.lineTo(W, gy);
    ctx.stroke();
  }
}

export function renderCalloutBadgesOnSnapshot2D(
  ctx: CanvasRenderingContext2D,
  W: number,
  H: number,
  callouts: ProjectedCallout2D[],
  isDark: boolean,
  badgeHeaderLabel?: string
) {
  if (badgeHeaderLabel) {
    ctx.save();
    ctx.font = 'bold 12px ui-monospace, monospace';
    const tw = ctx.measureText(badgeHeaderLabel).width;
    const pw = tw + 24;
    ctx.fillStyle = isDark ? 'rgba(15, 23, 42, 0.88)' : 'rgba(255, 255, 255, 0.94)';
    drawRoundedRect2D(ctx, 14, 14, pw, 26, 8);
    ctx.fill();
    ctx.strokeStyle = isDark ? 'rgba(34, 211, 238, 0.5)' : '#0284C7';
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.fillStyle = isDark ? '#67e8f9' : '#0369A1';
    ctx.fillText(badgeHeaderLabel, 26, 31);
    ctx.restore();
  }

  if (!callouts || callouts.length === 0) return;

  ctx.save();
  let maxContentW = 210;
  for (const c of callouts) {
    ctx.font = 'bold 12.5px system-ui, -apple-system, sans-serif';
    const tW = ctx.measureText(c.title).width + 26;
    ctx.font = '600 11px ui-monospace, monospace';
    const dW = ctx.measureText(c.detail).width + 20;
    maxContentW = Math.max(maxContentW, tW, dW);
  }

  const cardW = clamp(maxContentW + 16, 195, Math.min(260, W * 0.36));
  const rowH = 42;
  const cardPadY = 9;
  const cardGap = 6;
  const cardH = cardPadY * 2 + callouts.length * rowH + Math.max(0, callouts.length - 1) * cardGap;
  const cardX = W - cardW - 14;
  const cardY = 14;

  callouts.forEach((c, idx) => {
    const ax = clamp(c.anchorUV[0] * W, 36, W - 36);
    const ay = clamp(c.anchorUV[1] * H, 42, H - 36);
    const rowCenterY = cardY + cardPadY + idx * (rowH + cardGap) + rowH * 0.5;
    const elbowX = Math.max(ax + 24, cardX - 22);

    const accent =
      c.severity === 'critical'
        ? '#DC2626'
        : c.severity === 'warning'
        ? '#D97706'
        : '#0284C7';

    ctx.save();
    ctx.strokeStyle = accent;
    ctx.globalAlpha = 0.52;
    ctx.lineWidth = 1.3;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(elbowX, rowCenterY);
    ctx.lineTo(cardX, rowCenterY);
    ctx.stroke();
    ctx.restore();

    ctx.save();
    ctx.fillStyle = accent;
    ctx.globalAlpha = 0.24;
    ctx.beginPath();
    ctx.arc(ax, ay, 9.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.globalAlpha = 1.0;
    ctx.beginPath();
    ctx.arc(ax, ay, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.restore();
  });

  ctx.shadowColor = 'rgba(15, 23, 42, 0.20)';
  ctx.shadowBlur = 12;
  ctx.shadowOffsetY = 3;
  ctx.fillStyle = isDark ? 'rgba(15, 23, 42, 0.94)' : 'rgba(255, 255, 255, 0.96)';
  drawRoundedRect2D(ctx, cardX, cardY, cardW, cardH, 12);
  ctx.fill();

  ctx.shadowBlur = 0;
  ctx.shadowOffsetY = 0;
  ctx.strokeStyle = isDark ? 'rgba(56, 189, 248, 0.38)' : '#CBD5E1';
  ctx.lineWidth = 1.4;
  drawRoundedRect2D(ctx, cardX, cardY, cardW, cardH, 12);
  ctx.stroke();

  ctx.save();
  ctx.beginPath();
  ctx.rect(cardX + 6, cardY, cardW - 12, cardH);
  ctx.clip();

  callouts.forEach((c, idx) => {
    const ry = cardY + cardPadY + idx * (rowH + cardGap);
    const accent =
      c.severity === 'critical'
        ? '#DC2626'
        : c.severity === 'warning'
        ? '#D97706'
        : '#0284C7';

    if (idx > 0) {
      ctx.strokeStyle = isDark ? 'rgba(51, 65, 85, 0.65)' : '#E2E8F0';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cardX + 10, ry - cardGap * 0.5);
      ctx.lineTo(cardX + cardW - 10, ry - cardGap * 0.5);
      ctx.stroke();
    }

    ctx.fillStyle = accent;
    ctx.beginPath();
    ctx.arc(cardX + 13, ry + 13, 3.8, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = isDark ? '#FFFFFF' : '#0F172A';
    ctx.font = 'bold 11.5px system-ui, -apple-system, sans-serif';
    ctx.fillText(c.title, cardX + 22, ry + 17);

    ctx.fillStyle = isDark ? '#CBD5E1' : '#334155';
    ctx.font = '600 10.5px ui-monospace, monospace';
    ctx.fillText(c.detail, cardX + 22, ry + 33);
  });

  ctx.restore();
  ctx.restore();
}

interface Face3DViewerProps {
  lang: Language;
  theme: ThemeMode;
  scanPhase: 'idle' | 'scanning' | 'analyzing' | 'complete';
  liveLandmarksRef: React.MutableRefObject<Point3D[]>;
  liveBlendshapesRef?: React.MutableRefObject<Record<string, number>>;
  liveVideoAspectRef?: React.MutableRefObject<number>;
  liveVideoElementRef?: React.MutableRefObject<HTMLVideoElement | null>;
  liveLightingLumRef?: React.MutableRefObject<number>;
  liveUnifiedPoseRef?: React.MutableRefObject<UnifiedHeadPoseRefData>;
  capturedFaceTexture?: { imageBase64: string; landmarks: Point3D[] } | null;
  calibrated3DMM?: Calibrated3DMMMesh | null;
  depthRelief?: DepthNormalReliefMaps | null;
  frozenSnapshot?: FrozenFace3DSnapshot | null;
  personalizedAnatomy?: PersonalizedFaceAnatomy3D | null;
  result: DiagnosticResult | null;
  activeLayer: DiagnosticLayer;
  onSelectLayer: (layer: DiagnosticLayer) => void;
  pluginOverlay?: PhysiologicalOverlayPluginMode | null;
  onSelectPluginOverlay?: (mode: PhysiologicalOverlayPluginMode | null) => void;
  focusRegion?: 'full' | 'eyes_lips' | 'jaw';
  viewerRef?: React.MutableRefObject<DigitalTwinViewerHandle | null>;
  patientName?: string;
}

function buildCranialHaloIndices(): Uint16Array {
  const indices: number[] = [];
  for (let arc = 0; arc < CRANIAL_ARCS; arc++) {
    const base = arc * (CRANIAL_ARC_SEGMENTS + 1);
    for (let s = 0; s < CRANIAL_ARC_SEGMENTS; s++) {
      indices.push(base + s, base + s + 1);
    }
  }
  return new Uint16Array(indices);
}

function buildCleanCanonicalTopology(): {
  triangleIndicesCCW: Uint16Array;
  triangleIndicesCW: Uint16Array;
  wireframeIndices: Uint16Array;
  featureContourIndices: Uint16Array;
  eyeContourIndices: Uint16Array;
  irisIndices: Uint16Array;
  edgeAlphaWeights: Float32Array;
} {
  const tess = FaceLandmarker.FACE_LANDMARKS_TESSELATION || [];
  const trisCCW: number[] = [];
  const trisCW: number[] = [];
  const wirePairs: number[] = [];
  const seenWire = new Set<string>();
  const adjacency: Array<Set<number>> = Array.from({ length: NUM_VERTICES }, () => new Set<number>());

  for (let i = 0; i + 2 < tess.length; i += 3) {
    const e0 = tess[i];
    const e1 = tess[i + 1];
    const e2 = tess[i + 2];
    if (
      e0.end === e1.start &&
      e1.end === e2.start &&
      e2.end === e0.start &&
      e0.start < CANONICAL_FACE_VERTICES &&
      e1.start < CANONICAL_FACE_VERTICES &&
      e2.start < CANONICAL_FACE_VERTICES
    ) {
      trisCCW.push(e0.start, e1.start, e2.start);
      trisCW.push(e0.start, e2.start, e1.start);
    }

    for (const edge of [e0, e1, e2]) {
      const a = Math.min(edge.start, edge.end);
      const b = Math.max(edge.start, edge.end);
      if (b < CANONICAL_FACE_VERTICES) {
        adjacency[a].add(b);
        adjacency[b].add(a);
        const key = `${a}_${b}`;
        if (!seenWire.has(key)) {
          seenWire.add(key);
          wirePairs.push(a, b);
        }
      }
    }
  }

  const hairlineDist = new Int16Array(NUM_VERTICES).fill(99);
  const queue: number[] = [];
  UPPER_HAIRLINE_VERTICES.forEach((v) => {
    hairlineDist[v] = 0;
    queue.push(v);
  });
  let head = 0;
  while (head < queue.length) {
    const u = queue[head++];
    const nextD = hairlineDist[u] + 1;
    if (nextD > 2) continue;
    adjacency[u].forEach((v) => {
      if (hairlineDist[v] > nextD) {
        hairlineDist[v] = nextD;
        queue.push(v);
      }
    });
  }

  const edgeAlphaWeights = new Float32Array(NUM_VERTICES);
  for (let i = 0; i < NUM_VERTICES; i++) {
    const d = hairlineDist[i];
    if (d === 0) edgeAlphaWeights[i] = 0.54;
    else if (d === 1) edgeAlphaWeights[i] = 0.84;
    else edgeAlphaWeights[i] = 0.99;
  }

  const contourPairs: number[] = [];
  const seenContour = new Set<string>();
  const addEdgeList = (
    list: Array<{ start: number; end: number }> | undefined,
    target: number[],
    seen: Set<string>
  ) => {
    if (!list) return;
    for (let i = 0; i < list.length; i++) {
      const u = list[i].start;
      const v = list[i].end;
      if (u === v || u >= NUM_VERTICES || v >= NUM_VERTICES) continue;
      const a = Math.min(u, v);
      const b = Math.max(u, v);
      const key = `${a}_${b}`;
      if (!seen.has(key)) {
        seen.add(key);
        target.push(a, b);
      }
    }
  };

  const eyePairs: number[] = [];
  const seenEye = new Set<string>();
  addEdgeList(FaceLandmarker.FACE_LANDMARKS_LEFT_EYE, eyePairs, seenEye);
  addEdgeList(FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE, eyePairs, seenEye);

  addEdgeList(FaceLandmarker.FACE_LANDMARKS_LEFT_EYEBROW, contourPairs, seenContour);
  addEdgeList(FaceLandmarker.FACE_LANDMARKS_RIGHT_EYEBROW, contourPairs, seenContour);
  addEdgeList(FaceLandmarker.FACE_LANDMARKS_LIPS, contourPairs, seenContour);
  addEdgeList(FaceLandmarker.FACE_LANDMARKS_FACE_OVAL, contourPairs, seenContour);

  for (const chain of NOSE_CONTOUR_CHAINS) {
    for (let i = 0; i + 1 < chain.length; i++) {
      contourPairs.push(chain[i], chain[i + 1]);
    }
  }

  const irisPairs: number[] = [];
  const rightIris = FaceLandmarker.FACE_LANDMARKS_RIGHT_IRIS || [];
  const leftIris = FaceLandmarker.FACE_LANDMARKS_LEFT_IRIS || [];
  for (const e of [...rightIris, ...leftIris]) {
    if (e.start < NUM_VERTICES && e.end < NUM_VERTICES) {
      irisPairs.push(e.start, e.end);
    }
  }

  return {
    triangleIndicesCCW: new Uint16Array(trisCCW),
    triangleIndicesCW: new Uint16Array(trisCW),
    wireframeIndices: new Uint16Array(wirePairs),
    featureContourIndices: new Uint16Array(contourPairs),
    eyeContourIndices: new Uint16Array(eyePairs),
    irisIndices: new Uint16Array(irisPairs),
    edgeAlphaWeights,
  };
}

export function computeMetricTransform1to1(
  landmarks: Point3D[],
  videoAspect: number,
  zScale: number = DEFAULT_Z_SCALE
): {
  cx: number;
  cy: number;
  cz: number;
  aspect: number;
  effectiveZScale: number;
  uniformScale: number;
} {
  const aspect = videoAspect > 0.3 && videoAspect < 4 ? videoAspect : 16 / 9;
  const bridge = landmarks[168] || landmarks[6] || { x: 0.5, y: 0.42, z: -0.05 };
  const forehead = landmarks[10] || { x: 0.5, y: 0.26, z: -0.03 };
  const chin = landmarks[152] || { x: 0.5, y: 0.74, z: -0.03 };

  const faceVerticalSpan = Math.abs(chin.y - forehead.y) || 0.44;
  const cx = bridge.x;
  const cy = bridge.y + faceVerticalSpan * 0.14;
  const cz = bridge.z;

  let ipdMetric = 0;
  if (landmarks.length >= 478 && landmarks[468] && landmarks[473]) {
    const pR = landmarks[468];
    const pL = landmarks[473];
    ipdMetric = Math.hypot(
      (pL.x - pR.x) * aspect,
      pL.y - pR.y,
      (pL.z - pR.z) * aspect
    );
  }
  if (ipdMetric < 0.02 && landmarks[33] && landmarks[263]) {
    const eR = landmarks[33];
    const eL = landmarks[263];
    ipdMetric =
      Math.hypot((eL.x - eR.x) * aspect, eL.y - eR.y, (eL.z - eR.z) * aspect) * 0.74;
  }
  if (ipdMetric < 0.02) {
    ipdMetric = 0.19;
  }

  const uniformScale = clamp(0.54 / ipdMetric, 1.35, 9.2);

  return {
    cx,
    cy,
    cz,
    aspect,
    effectiveZScale: zScale,
    uniformScale,
  };
}


const LAYER_ORDER: DiagnosticLayer[] = ['pain', 'jaw', 'neuro', 'mental', 'cardio', 'ocular'];

const Face3DViewer = forwardRef<DigitalTwinViewerHandle, Face3DViewerProps>(function Face3DViewer(
  {
    lang,
    theme,
    scanPhase,
    liveLandmarksRef,
    liveBlendshapesRef,
    liveVideoAspectRef,
    liveVideoElementRef,
    liveLightingLumRef,
    liveUnifiedPoseRef,
    capturedFaceTexture,
    calibrated3DMM = null,
    depthRelief = null,
    frozenSnapshot = null,
    personalizedAnatomy,
    result,
    activeLayer,
    onSelectLayer,
    pluginOverlay: controlledPluginOverlay,
    onSelectPluginOverlay,
    focusRegion = 'full',
    viewerRef,
    patientName = '',
  },
  ref
) {
  const t = TRANSLATIONS[lang];
  const isDark = theme === 'dark';

  const [internalPluginOverlay, setInternalPluginOverlay] =
    useState<PhysiologicalOverlayPluginMode | null>(null);
  const effectivePluginOverlay =
    controlledPluginOverlay !== undefined ? controlledPluginOverlay : internalPluginOverlay;

  const handleSelectPlugin = useCallback(
    (mode: PhysiologicalOverlayPluginMode | null) => {
      if (onSelectPluginOverlay) {
        onSelectPluginOverlay(mode);
      } else {
        setInternalPluginOverlay(mode);
      }
    },
    [onSelectPluginOverlay]
  );

  const [surfaceMode, setSurfaceMode] = useState<TwinSurfaceMode>('skin');
  // Plain skin shading by default: wireframe/contour lines appear ONLY in "To'r" or "Konturlar" modes!
  const [showVectors, setShowVectors] = useState(false);
  const [replayExpressions, setReplayExpressions] = useState(false);
  const [zDepthGain, setZDepthGain] = useState(DEFAULT_Z_SCALE);
  const [textureResetSignal, setTextureResetSignal] = useState(0);
  const [showEnrollment, setShowEnrollment] = useState(false);
  const [showLrCheck, setShowLrCheck] = useState(false);
  const [avatarProfile, setAvatarProfile] = useState<AvatarProfile | null>(null);
  const [hairPresetOverride, setHairPresetOverride] = useState<HairPreset | null>(null);
  const [hairColorOverride, setHairColorOverride] = useState<string | null>(null);
  const [texSourceMode, setTexSourceMode] = useState<AvatarTextureSourceMode>(avatarDebugStore.state.textureSourceMode);
  const [debugViewMode, setDebugViewMode] = useState(avatarDebugStore.state.debugViewMode);
  const [safetyNetFallback, setSafetyNetFallback] = useState(false);
  const [atlasWarningChip, setAtlasWarningChip] = useState(false);
  const [avatarConsent, setAvatarConsent] = useState<'granted' | 'declined' | null>(() => getSavedAvatarConsent());
  const [autoState, setAutoState] = useState<AutoBuilderSnapshot>({
    stage: 0,
    avatarQuality: 0,
    buckets: {},
    keptCount: 0,
    isCollecting: false,
    isBaking: false,
    neutralSec: 0,
    lastQualityChangeMs: Date.now(),
    activeProfileName: '',
    wearingGlasses: false,
  });
  const externalArkitAssetRef = useRef<LoadedArkitHeadAsset | null>(null);
  const autoBuilderRef = useRef<PassiveAvatarBuilder | null>(null);
  const patientNameRef = useRef(patientName);
  patientNameRef.current = patientName;
  const showEnrollmentRef = useRef(showEnrollment);
  showEnrollmentRef.current = showEnrollment;
  const lowQualityTierRef = useRef(false);

  useEffect(() => {
    return avatarDebugStore.subscribe(() => {
      setTexSourceMode(avatarDebugStore.state.textureSourceMode);
      setDebugViewMode(avatarDebugStore.state.debugViewMode);
      setSafetyNetFallback(avatarDebugStore.state.metrics.safetyNetFallback);
      setAtlasWarningChip(avatarDebugStore.state.metrics.atlasWarning);
    });
  }, []);

  const silhouetteVideoCanvasRef = useRef<HTMLCanvasElement | null>(null);
  // Part A0: When debugViewMode === 'silhouette' (key V), draw mirrored live webcam behind transparent Canvas!
  useEffect(() => {
    if (debugViewMode !== 'silhouette') return;
    let rafId = 0;
    const drawBg = () => {
      rafId = requestAnimationFrame(drawBg);
      const vid = liveVideoElementRef?.current;
      const c = silhouetteVideoCanvasRef.current;
      if (!vid || !c || vid.readyState < 2 || vid.videoWidth < 32) return;
      if (c.width !== 480 || c.height !== 270) { c.width = 480; c.height = 270; }
      const ctx = c.getContext('2d');
      if (!ctx) return;
      ctx.save();
      ctx.translate(c.width, 0);
      ctx.scale(-1, 1);
      ctx.drawImage(vid, 0, 0, c.width, c.height);
      ctx.restore();
    };
    rafId = requestAnimationFrame(drawBg);
    return () => cancelAnimationFrame(rafId);
  }, [debugViewMode, liveVideoElementRef]);

  // Load personal avatar from local IndexedDB whenever "Bemor ismi" changes
  useEffect(() => {
    const trimmed = patientName.trim();
    if (!trimmed) {
      return;
    }
    let cancelled = false;
    const tId = window.setTimeout(() => {
      void loadAvatarProfile(trimmed).then((loaded) => {
        if (cancelled) return;
        setAvatarProfile(loaded);
        setHairPresetOverride(loaded ? loaded.hair.preset : null);
        setHairColorOverride(loaded ? loaded.hair.colorHex : null);
        autoBuilderRef.current?.hydrateExternalProfile(loaded);
      });
    }, 240);
    return () => {
      cancelled = true;
      window.clearTimeout(tId);
    };
  }, [patientName]);

  // Passive Background Avatar Builder (~2 Hz on 160 px copy, Web Worker <= once/10s, zero render-loop work)
  useEffect(() => {
    const builder = new PassiveAvatarBuilder({
      getVideo: () => liveVideoElementRef?.current ?? null,
      getLandmarks: () => liveLandmarksRef.current || [],
      getBlendshapes: () => liveBlendshapesRef?.current || {},
      getAspect: () => liveVideoAspectRef?.current || 16 / 9,
      getPose: () => liveUnifiedPoseRef?.current,
      getAsset: () => externalArkitAssetRef.current,
      getPatientName: () => patientNameRef.current,
      getLowQualityTier: () => lowQualityTierRef.current,
      isPausedByUi: () => showEnrollmentRef.current,
      onProfileUpdate: (profile) => {
        setAvatarProfile(profile);
        setHairPresetOverride(profile.hair.preset);
        setHairColorOverride(profile.hair.colorHex);
      },
      onStateChange: (snap) => setAutoState(snap),
    });
    autoBuilderRef.current = builder;
    if (avatarConsent === 'granted') {
      builder.setConsent(true);
    }
    return () => {
      builder.dispose();
      autoBuilderRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    autoBuilderRef.current?.setConsent(avatarConsent === 'granted');
  }, [avatarConsent]);

  const handleConsentDecision = useCallback((decision: 'granted' | 'declined') => {
    setSavedAvatarConsent(decision);
    setAvatarConsent(decision);
    autoBuilderRef.current?.setConsent(decision === 'granted');
  }, []);

  const handleHairOverrideChange = useCallback(
    (nextPreset: HairPreset, nextColor: string) => {
      setHairPresetOverride(nextPreset);
      setHairColorOverride(nextColor);
      if (avatarProfile) {
        const updated: AvatarProfile = {
          ...avatarProfile,
          hair: { ...avatarProfile.hair, preset: nextPreset, colorHex: nextColor },
          colors: { ...avatarProfile.colors, hairHex: nextColor },
        };
        setAvatarProfile(updated);
        void saveAvatarProfile(updated);
      }
    },
    [avatarProfile]
  );

  const handleDeleteAvatar = useCallback(() => {
    const targetName = avatarProfile?.name || autoState.activeProfileName || patientName.trim();
    if (targetName) {
      void deleteAvatarProfile(targetName);
    }
    setAvatarProfile(null);
    setHairPresetOverride(null);
    setHairColorOverride(null);
    autoBuilderRef.current?.resetSession();
  }, [autoState.activeProfileName, avatarProfile, patientName]);
  const [hasLiveFace, setHasLiveFace] = useState(false);
  const [hasLiveDepthBadge, setHasLiveDepthBadge] = useState(false);
  const [ros2BridgeBadge, setRos2BridgeBadge] = useState<string | null>(null);
  const [isViewerInView, setIsViewerInView] = useState(true);
  const [isTabVisible, setIsTabVisible] = useState(true);
  const canvasWrapperRef = useRef<HTMLDivElement | null>(null);
  const liveDepthCapturedRef = useRef<boolean>(false);
  const liveDepthMapsRef = useRef<DepthNormalReliefMaps | null>(null);
  const liveDepthVersionRef = useRef<number>(0);
  const liveBackendSkinRgbRef = useRef<[number, number, number] | null>(null);
  const [twinTelemetry, setTwinTelemetry] = useState<LiveTwinTelemetry>({
    fitConfidencePct: 0,
    hybridMode: 'mediapipe_frontal',
    wsConnected: false,
    headYawDeg: 0,
    qualityTier: 'Q3_ULTRA',
    headMode: 'arkit_glb',
  });
  const controlsRef = useRef<any>(null);
  const sceneCtxRef = useRef<ThreeSceneContext | null>(null);
  const hybridTrackerRef = useRef<HybridFaceTracker | null>(null);
  const depthStreamRef = useRef<LiveDepthStreamClient | null>(null);
  const frozenCaptureFnRef = useRef<(() => FrozenFace3DSnapshot | null) | null>(null);
  const gizmoRefs = useRef<GizmoAxisRefs>({
    lineX: null,
    lineY: null,
    lineZ: null,
    labelX: null,
    labelY: null,
    labelZ: null,
  });
  const telemetryRef = useRef<LiveTwinTelemetry>({
    fitConfidencePct: 0,
    hybridMode: 'mediapipe_frontal',
    wsConnected: false,
    headYawDeg: 0,
    qualityTier: 'Q3_ULTRA',
    headMode: 'arkit_glb',
  });

  // Step 1: Pause/demand-throttle Three.js render loop whenever tab is hidden or 3D viewer is off-screen
  useEffect(() => {
    if (typeof document === 'undefined') return;
    const onVis = () => setIsTabVisible(document.visibilityState !== 'hidden');
    onVis();
    document.addEventListener('visibilitychange', onVis);

    let io: IntersectionObserver | null = null;
    if (typeof IntersectionObserver !== 'undefined' && canvasWrapperRef.current) {
      io = new IntersectionObserver(
        (entries) => {
          const entry = entries[0];
          if (entry) setIsViewerInView(entry.isIntersecting);
        },
        { threshold: 0.05 }
      );
      io.observe(canvasWrapperRef.current);
    }

    return () => {
      document.removeEventListener('visibilitychange', onVis);
      io?.disconnect();
    };
  }, []);

  useEffect(() => {
    const tracker = new HybridFaceTracker();
    hybridTrackerRef.current = tracker;
    tracker.connect();

    const depthStream = new LiveDepthStreamClient(
      (maps) => {
        // Zero-React-re-render 4–5 Hz depth/normal texture delivery directly into GPU TwinScene ref!
        liveDepthMapsRef.current = maps;
        liveDepthVersionRef.current += 1;
        setHasLiveDepthBadge((prev) => (prev ? prev : true));
      },
      {
        onSkinRgb: (rgb255) => {
          liveBackendSkinRgbRef.current = rgb255;
        },
        onBridgeStatus: (st) => {
          if (st.connected) {
            const accel = st.cCoreBackend === 'cuda-c' ? 'CUDA-C' : 'C-Core';
            setRos2BridgeBadge(`ROS2 (${st.nodeCount}) • ${accel}`);
          } else {
            setRos2BridgeBadge(null);
          }
        },
      }
    );
    depthStreamRef.current = depthStream;
    depthStream.connect();

    return () => {
      tracker.dispose();
      hybridTrackerRef.current = null;
      depthStream.dispose();
      depthStreamRef.current = null;
    };
  }, []);

  useEffect(() => {
    setReplayExpressions(false);
  }, [result?.id]);

  // One-shot Depth Anything V2 + Normal Map capture during live frontal preview (256x256, offline-safe)
  useEffect(() => {
    if (!hasLiveFace) {
      liveDepthCapturedRef.current = false;
      liveDepthMapsRef.current = null;
      liveDepthVersionRef.current += 1;
      setHasLiveDepthBadge(false);
      return;
    }
    if (result || depthRelief?.depthMapBase64 || liveDepthCapturedRef.current || hasLiveDepthBadge) return;

    const timer = window.setTimeout(() => {
      if (liveDepthMapsRef.current) return;
      const video = liveVideoElementRef?.current;
      const lms = liveLandmarksRef.current;
      if (!video || video.videoWidth === 0 || !lms || lms.length < CANONICAL_FACE_VERTICES) return;
      if (Math.abs(telemetryRef.current.headYawDeg) > 18) return;

      liveDepthCapturedRef.current = true;
      try {
        const canvas = document.createElement('canvas');
        canvas.width = 256;
        canvas.height = 256;
        const ctx = canvas.getContext('2d');
        if (!ctx) return;
        ctx.drawImage(video, 0, 0, 256, 256);
        const b64 = canvas.toDataURL('image/jpeg', 0.72);
        void requestDepthAndNormalMaps({
          imageBase64: b64,
          landmarks: lms,
        }).then((maps) => {
          if (maps) {
            liveDepthMapsRef.current = maps;
            liveDepthVersionRef.current += 1;
            setHasLiveDepthBadge(true);
          }
        });
      } catch {}
    }, 1200);

    return () => window.clearTimeout(timer);
  }, [depthRelief?.depthMapBase64, hasLiveDepthBadge, hasLiveFace, liveLandmarksRef, liveVideoElementRef, result]);

  const effectiveDepthRelief =
    result?.depthRelief?.depthMapBase64 && result?.depthRelief?.normalMapBase64
      ? result.depthRelief
      : depthRelief?.depthMapBase64 && depthRelief?.normalMapBase64
      ? depthRelief
      : null;
  const showDepthBadge = Boolean(effectiveDepthRelief?.depthMapBase64 || hasLiveDepthBadge);

  const activePluginVisuals = useMemo(
    () => buildPluginOverlayVisuals(result, effectivePluginOverlay, lang),
    [result, effectivePluginOverlay, lang]
  );

  const cornerHudCallouts = useMemo(() => {
    if (!result) return [];
    if (activePluginVisuals) {
      return [
        {
          id: `plugin-summary-${activePluginVisuals.mode}`,
          landmarkIndex: 9,
          title: activePluginVisuals.badgeTitle,
          detail: activePluginVisuals.badgeDetail,
          severity:
            activePluginVisuals.badgeTone === 'critical'
              ? ('critical' as const)
              : activePluginVisuals.badgeTone === 'warning'
              ? ('warning' as const)
              : ('info' as const),
        },
        ...activePluginVisuals.annotations,
      ];
    }
    return buildSingleLayer3DVisuals(result, activeLayer, lang).annotations3D;
  }, [activeLayer, activePluginVisuals, lang, result]);

  useEffect(() => {
    const id = window.setInterval(() => {
      const ok =
        liveLandmarksRef.current && liveLandmarksRef.current.length >= CANONICAL_FACE_VERTICES;
      setHasLiveFace(Boolean(ok));
      const snap = telemetryRef.current;
      lowQualityTierRef.current = snap.qualityTier === 'Q1_MED' || snap.qualityTier === 'Q0_LOW';
      setTwinTelemetry((prev) =>
        prev.fitConfidencePct === snap.fitConfidencePct &&
        prev.hybridMode === snap.hybridMode &&
        prev.wsConnected === snap.wsConnected &&
        prev.qualityTier === snap.qualityTier &&
        prev.headMode === snap.headMode &&
        Math.abs(prev.headYawDeg - snap.headYawDeg) < 2
          ? prev
          : { ...snap }
      );
    }, 250);
    return () => window.clearInterval(id);
  }, [liveLandmarksRef]);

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
        (webglCanvas as any).__neuropainCallouts || [];
      const remapped: ProjectedCallout2D[] = liveCallouts.map((c) => ({
        ...c,
        anchorUV: [(ox + c.anchorUV[0] * drawW) / W, (oy + c.anchorUV[1] * drawH) / H],
        elbowUV: [(ox + c.elbowUV[0] * drawW) / W, (oy + c.elbowUV[1] * drawH) / H],
        labelUV: [(ox + c.labelUV[0] * drawW) / W, (oy + c.labelUV[1] * drawH) / H],
      }));

      const headerTag = `${t.viewer3d.title} • ${t.viewer3d.layers[activeLayer]}`;
      renderCalloutBadgesOnSnapshot2D(ctx, W, H, remapped, isDark, headerTag);

      return outCanvas.toDataURL('image/png');
    } catch {
      return null;
    }
  }, [activeLayer, isDark, t]);

  const captureFrozenMeshFn = useCallback((): FrozenFace3DSnapshot | null => {
    return frozenCaptureFnRef.current ? frozenCaptureFnRef.current() : null;
  }, []);

  useImperativeHandle(
    ref,
    () => ({
      captureSnapshot: captureSnapshotFn,
      captureFrozenMesh: captureFrozenMeshFn,
    }),
    [captureFrozenMeshFn, captureSnapshotFn]
  );

  useEffect(() => {
    if (viewerRef) {
      viewerRef.current = {
        captureSnapshot: captureSnapshotFn,
        captureFrozenMesh: captureFrozenMeshFn,
      };
      return () => {
        viewerRef.current = null;
      };
    }
  }, [viewerRef, captureSnapshotFn, captureFrozenMeshFn]);

  const cycleSurfaceMode = useCallback(() => {
    setSurfaceMode((prev) => (prev === 'skin' ? 'wireframe' : 'skin'));
  }, []);

  const surfaceModeLabel =
    surfaceMode === 'skin'
      ? lang === 'uz'
        ? `${t.viewer3d.wireframe}: Teri`
        : lang === 'ru'
        ? `${t.viewer3d.wireframe}: Кожа`
        : `${t.viewer3d.wireframe}: Skin`
      : lang === 'uz'
      ? `${t.viewer3d.wireframe}: To‘r`
      : lang === 'ru'
      ? `${t.viewer3d.wireframe}: Сетка`
      : `${t.viewer3d.wireframe}: Wire`;

  const isBlank = !hasLiveFace && !result && scanPhase === 'idle';
  const replayLabel =
    lang === 'uz' ? 'Mimika 52-BS' : lang === 'ru' ? 'Мимика 52-BS' : '52-BS Replay';

  return (
    <div
      className={`flex min-w-0 w-full flex-col overflow-hidden rounded-2xl border p-4 transition-colors ${
        isDark
          ? 'border-medtech-border bg-medtech-panel/90 text-slate-100 shadow-xl shadow-black/30'
          : 'border-[#CBD5E1] bg-[#FFFFFF] text-[#0F172A] shadow-hospital'
      }`}
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Box className={`h-4 w-4 ${isDark ? 'text-cyan-400' : 'text-[#0284C7]'}`} />
          <h2 className="text-sm font-extrabold">{t.viewer3d.title}</h2>
          <span
            className={`rounded px-2 py-0.5 font-mono text-[10px] font-bold ${
              isDark
                ? 'bg-cyan-500/15 text-cyan-400'
                : 'border border-[#BAE6FD] bg-[#E0F2FE] text-[#0369A1]'
            }`}
          >
            {t.viewer3d.metricBadge}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {result && (
            <button
              type="button"
              onClick={() => setReplayExpressions((v) => !v)}
              className={`flex items-center gap-1 rounded-lg border px-2.5 py-1 text-[11px] font-bold transition ${
                replayExpressions
                  ? 'border-emerald-500/60 bg-emerald-500/20 text-emerald-300'
                  : isDark
                  ? 'border-slate-700 text-slate-300 hover:bg-slate-800'
                  : 'border-[#CBD5E1] bg-[#F8FAFC] text-[#0F172A] hover:bg-[#E2E8F0]'
              }`}
            >
              {replayExpressions ? (
                <Pause className="h-3 w-3" />
              ) : (
                <Play className="h-3 w-3" />
              )}
              <span>{replayLabel}</span>
            </button>
          )}

          <label
            title="Calibrate 1:1 Z-Depth Scale"
            className={`hidden items-center gap-1.5 rounded-lg border px-2 py-1 text-[10px] font-semibold sm:flex ${
              isDark
                ? 'border-slate-700 bg-slate-900/70 text-slate-300'
                : 'border-[#CBD5E1] bg-[#F8FAFC] text-[#334155]'
            }`}
          >
            <Sliders className={`h-3 w-3 ${isDark ? 'text-cyan-400' : 'text-[#0284C7]'}`} />
            <span className="font-mono">Z:{zDepthGain.toFixed(2)}x</span>
            <input
              type="range"
              min={0.85}
              max={1.35}
              step={0.05}
              value={zDepthGain}
              onChange={(e) => setZDepthGain(parseFloat(e.target.value))}
              className="h-1 w-12 accent-[#0284C7]"
            />
          </label>

          <button
            type="button"
            onClick={cycleSurfaceMode}
            title="Surface Skin (Teri) / Holographic Wireframe (To'r)"
            className={`rounded-lg border px-2.5 py-1 text-[11px] font-bold transition ${
              surfaceMode === 'skin'
                ? isDark
                  ? 'border-emerald-500/55 bg-emerald-500/15 text-emerald-300'
                  : 'border-[#16A34A] bg-[#DCFCE7] text-[#15803D]'
                : isDark
                ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-300'
                : 'border-[#0284C7] bg-[#E0F2FE] text-[#0369A1]'
            }`}
          >
            {surfaceModeLabel}
          </button>

          <button
            type="button"
            onClick={() => setShowVectors((v) => !v)}
            className={`rounded-lg border px-2.5 py-1 text-[11px] font-bold transition ${
              showVectors
                ? isDark
                  ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-300'
                  : 'border-[#0284C7] bg-[#E0F2FE] text-[#0369A1]'
                : isDark
                ? 'border-slate-700 text-slate-400'
                : 'border-[#CBD5E1] bg-[#F8FAFC] text-[#334155]'
            }`}
          >
            {t.viewer3d.contours}
          </button>

          <button
            type="button"
            onClick={() => setShowLrCheck((v) => !v)}
            title="10 soniyalik chap/o'ng o'z-o'zini tekshirish"
            className={`rounded-lg border px-2 py-1 text-[11px] font-bold transition ${
              showLrCheck
                ? 'border-emerald-400 bg-emerald-500/20 text-emerald-200'
                : isDark
                ? 'border-slate-700 bg-slate-900 text-slate-300 hover:bg-slate-800'
                : 'border-slate-300 bg-slate-50 text-slate-700 hover:bg-slate-200'
            }`}
          >
            L/R tekshiruv
          </button>

          <button
            type="button"
            onClick={() => setShowEnrollment(true)}
            title="Qo'lda boshqariladigan avatar aniqlashtirish"
            className={`flex items-center gap-1 rounded-lg border px-2.5 py-1 text-[11px] font-bold transition ${
              avatarProfile
                ? isDark
                  ? 'border-violet-400/60 bg-violet-500/20 text-violet-200'
                  : 'border-violet-500 bg-violet-100 text-violet-800'
                : isDark
                ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-300 hover:bg-cyan-500/25'
                : 'border-[#0284C7] bg-[#E0F2FE] text-[#0369A1] hover:bg-[#BAE6FD]'
            }`}
          >
            <UserCheck className="h-3 w-3" />
            <span>{avatarProfile ? 'Avatar ✓' : 'Avatarni aniqlashtirish'}</span>
          </button>

          <button
            type="button"
            onClick={() => {
              controlsRef.current?.reset();
              setTextureResetSignal((n) => n + 1);
            }}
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
      </div>

      {/* Milestone 1 Local Privacy & Hair Customization Strip */}
      <div className="mb-2 flex flex-wrap items-center justify-between gap-1.5 text-[10.5px]">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className={`font-bold ${isDark ? 'text-slate-400' : 'text-slate-600'}`}>Soch:</span>
          <select
            aria-label="Hair preset"
            value={hairPresetOverride ?? avatarProfile?.hair.preset ?? 'bald'}
            onChange={(e) =>
              handleHairOverrideChange(
                e.target.value as HairPreset,
                hairColorOverride ?? avatarProfile?.hair.colorHex ?? '#2c221e'
              )
            }
            className={`rounded-md border px-1.5 py-0.5 text-[10.5px] font-semibold outline-none ${
              isDark
                ? 'border-slate-700 bg-slate-900 text-slate-200'
                : 'border-slate-300 bg-slate-50 text-slate-800'
            }`}
          >
            <option value="bald">Kal (yo&apos;q)</option>
            <option value="short">Qisqa</option>
            <option value="medium">O&apos;rta</option>
            <option value="long">Uzun</option>
            <option value="tied_back">Bog&apos;langan</option>
          </select>
          <input
            type="color"
            aria-label="Hair color"
            value={hairColorOverride ?? avatarProfile?.hair.colorHex ?? '#2c221e'}
            onChange={(e) =>
              handleHairOverrideChange(
                hairPresetOverride ?? avatarProfile?.hair.preset ?? 'short',
                e.target.value
              )
            }
            className="h-5 w-6 cursor-pointer rounded border border-slate-600 bg-transparent p-0"
          />
          <div className={`ml-1 inline-flex overflow-hidden rounded-md border text-[10px] font-bold ${isDark ? 'border-slate-700 bg-slate-900' : 'border-slate-300 bg-slate-50'}`}>
            {(
              [
                ['atlas', 'Atlas'],
                ['live', 'Jonli'],
                ['blend', 'Aralash'],
              ] as Array<[AvatarTextureSourceMode, string]>
            ).map(([m, label]) => (
              <button
                key={m}
                type="button"
                onClick={() => avatarDebugStore.setTextureSourceMode(m)}
                className={`px-2 py-0.5 transition ${
                  texSourceMode === m
                    ? isDark
                      ? 'bg-cyan-500/25 text-cyan-200'
                      : 'bg-sky-600 text-white'
                    : isDark
                    ? 'text-slate-400 hover:text-slate-200'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
        {avatarProfile && (
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => exportAvatarProfileJson(avatarProfile)}
              className={`flex items-center gap-1 rounded-md border px-2 py-0.5 font-semibold ${
                isDark
                  ? 'border-slate-700 bg-slate-900 text-slate-200 hover:bg-slate-800'
                  : 'border-slate-300 bg-slate-50 text-slate-700 hover:bg-slate-200'
              }`}
            >
              <Download className="h-3 w-3" /> Eksport
            </button>
            <button
              type="button"
              onClick={handleDeleteAvatar}
              className="flex items-center gap-1 rounded-md border border-rose-500/40 bg-rose-500/10 px-2 py-0.5 font-semibold text-rose-400 hover:bg-rose-500/20"
            >
              <Trash2 className="h-3 w-3" /> Avatarni o&apos;chirish
            </button>
          </div>
        )}
      </div>

      {result && (
        <div className="mb-2.5 flex w-full min-w-0 flex-wrap items-center gap-1.5">
          <span
            className={`text-[11px] font-bold ${isDark ? 'text-slate-400' : 'text-[#334155]'}`}
          >
            {t.viewer3d.activeLayerLabel}
          </span>
          {LAYER_ORDER.filter((layer) => {
            const ex = result.executedModules;
            if (!ex) return true;
            if (layer === 'jaw') return ex.jawTmj;
            if (layer === 'neuro') return ex.faceSymmetry;
            if (layer === 'ocular') return ex.eyesPupils;
            if (layer === 'cardio') return ex.vitalsStress;
            if (layer === 'mental') return ex.vitalsStress || ex.faceSymmetry || ex.jawTmj;
            if (layer === 'pain') return ex.lowerLimbPain || ex.jawTmj || ex.vitalsStress;
            return true;
          }).map((layer) => {
            const active = activeLayer === layer;
            return (
              <button
                key={layer}
                type="button"
                onClick={() => {
                  handleSelectPlugin(null);
                  onSelectLayer(layer);
                }}
                className={`flex items-center gap-1 rounded-lg border px-2.5 py-1 text-[11px] font-bold transition ${
                  active && !effectivePluginOverlay
                    ? layer === 'jaw'
                      ? isDark
                        ? 'border-amber-400/85 bg-amber-500/20 text-amber-200 shadow-sm'
                        : 'border-[#D97706] bg-[#FEF3C7] text-[#92400E] shadow-sm'
                      : isDark
                      ? 'border-rose-500/80 bg-rose-500/20 text-rose-300 shadow-sm'
                      : 'border-[#DC2626] bg-[#FEE2E2] text-[#991B1B] shadow-sm'
                    : isDark
                    ? 'border-slate-800 bg-slate-900/80 text-slate-300 hover:border-slate-700'
                    : 'border-[#CBD5E1] bg-[#F8FAFC] text-[#334155] hover:border-[#0284C7] hover:text-[#0F172A]'
                }`}
              >
                <span>{t.viewer3d.layers[layer]}</span>
                {layer === 'jaw' && result.jawTMJ?.jawIssueDetected && (
                  <span className="h-1.5 w-1.5 rounded-full bg-amber-500" />
                )}
              </button>
            );
          })}
        </div>
      )}

      {result && result.physiology && (
        <div className="mb-2.5 flex w-full min-w-0 flex-wrap items-center gap-1.5">
          <span
            className={`shrink-0 text-[10.5px] font-extrabold uppercase tracking-wider ${
              isDark ? 'text-cyan-400' : 'text-[#0284C7]'
            }`}
          >
            BioFace3D:
          </span>
          {(
            ['thermal', 'oral_lip', 'ocular_eyelid', 'edema', 'tremor'] as PhysiologicalOverlayPluginMode[]
          )
            .filter((pm) => {
              const p = result.physiology;
              if (!p) return false;
              if (pm === 'thermal') return Boolean(p.thermalVasomotor);
              if (pm === 'oral_lip') return Boolean(p.lipAnalysis);
              if (pm === 'ocular_eyelid') return Boolean(p.ocularEyelid);
              if (pm === 'edema') return Boolean(p.facialEdema);
              if (pm === 'tremor') return Boolean(p.tremorAnalysis.headTremor.tested || p.tremorAnalysis.limbTremor.tested);
              return true;
            })
            .map((pm) => {
              const active = effectivePluginOverlay === pm;
              return (
                <button
                  key={pm}
                  type="button"
                  onClick={() => handleSelectPlugin(active ? null : pm)}
                  className={`whitespace-nowrap rounded-lg border px-2 py-0.5 text-[10.5px] font-bold transition ${
                    active
                      ? isDark
                        ? 'border-cyan-400 bg-cyan-500/20 text-cyan-200 shadow-sm'
                        : 'border-[#0284C7] bg-[#E0F2FE] text-[#0369A1] shadow-sm'
                      : isDark
                      ? 'border-slate-800 bg-slate-900/70 text-slate-300 hover:border-slate-700'
                      : 'border-[#CBD5E1] bg-white text-[#475569] hover:border-[#0284C7]'
                  }`}
                >
                  {t.viewer3d.pluginOverlays[pm]}
                </button>
              );
            })}
          {effectivePluginOverlay && (
            <button
              type="button"
              onClick={() => handleSelectPlugin(null)}
              className={`rounded-lg border px-2 py-0.5 text-[10.5px] font-semibold ${
                isDark
                  ? 'border-slate-700 bg-slate-800 text-slate-300 hover:text-white'
                  : 'border-slate-300 bg-slate-100 text-slate-700'
              }`}
            >
              {t.viewer3d.pluginOff}
            </button>
          )}
        </div>
      )}

      <div
        id="neuropain-3d-canvas-wrapper"
        ref={canvasWrapperRef}
        className={`relative z-0 h-[385px] w-full overflow-hidden rounded-xl border sm:h-[415px] ${
          isDark
            ? 'border-slate-800 bg-[#050a14]'
            : 'border-[#CBD5E1] bg-gradient-to-b from-[#E2E8F0] to-[#F8FAFC]'
        }`}
      >
        {/* Part A0 Silhouette Debug Backing: mirrored live webcam behind transparent 3D silhouette */}
        {debugViewMode === 'silhouette' && (
          <canvas
            ref={silhouetteVideoCanvasRef}
            className="pointer-events-none absolute inset-0 z-0 h-full w-full object-cover opacity-65"
          />
        )}

        <Canvas
          frameloop={isViewerInView && isTabVisible ? 'always' : 'demand'}
          dpr={[1, 1.5]}
          camera={{ position: [0, 0, 3.35], fov: 38 }}
          gl={{ preserveDrawingBuffer: false, antialias: true, alpha: true, powerPreference: 'high-performance' }}
        >
          {/* Step 2: 3-Point Studio Lighting Rig (Key + Fill + Rim + Hemisphere; soft IBL attached in scene) */}
          <ambientLight intensity={isDark ? 0.36 : 0.48} />
          <hemisphereLight
            args={[isDark ? '#e0f2fe' : '#ffffff', isDark ? '#2a1f1d' : '#cbd5e1', isDark ? 0.52 : 0.60]}
          />
          {/* Key Light (warm 3/4 front-right) */}
          <directionalLight position={[2.4, 2.8, 4.2]} intensity={isDark ? 1.65 : 1.55} color="#fff4e8" />
          {/* Fill Light (soft cool-neutral front-left) */}
          <directionalLight
            position={[-2.8, 0.4, 2.8]}
            intensity={isDark ? 0.72 : 0.64}
            color={isDark ? '#b8dcff' : '#d8e6f5'}
          />
          {/* Rim Light (crisp 3D edge separation from back-top) */}
          <directionalLight
            position={[0.0, 2.1, -3.4]}
            intensity={isDark ? 0.92 : 0.76}
            color={isDark ? '#7dd3fc' : '#93c5fd'}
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

          {!isBlank && (
            <NeuroHeadTwinScene
              scanPhase={scanPhase}
              liveLandmarksRef={liveLandmarksRef}
              liveBlendshapesRef={liveBlendshapesRef}
              liveVideoAspectRef={liveVideoAspectRef}
              liveVideoElementRef={liveVideoElementRef}
              liveLightingLumRef={liveLightingLumRef}
              liveUnifiedPoseRef={liveUnifiedPoseRef}
              capturedFaceTexture={capturedFaceTexture}
              calibrated3DMM={calibrated3DMM}
              depthRelief={effectiveDepthRelief}
              frozenSnapshot={frozenSnapshot}
              personalizedAnatomy={personalizedAnatomy}
              result={result}
              activeLayer={activeLayer}
              lang={lang}
              surfaceMode={surfaceMode}
              showVectors={showVectors}
              replayExpressions={replayExpressions}
              zDepthGain={zDepthGain}
              theme={theme}
              pluginOverlay={effectivePluginOverlay}
              focusRegion={focusRegion}
              sceneCtxRef={sceneCtxRef}
              gizmoRefs={gizmoRefs}
              telemetryRef={telemetryRef}
              hybridTrackerRef={hybridTrackerRef}
              depthStreamRef={depthStreamRef}
              liveDepthMapsRef={liveDepthMapsRef}
              liveDepthVersionRef={liveDepthVersionRef}
              liveBackendSkinRgbRef={liveBackendSkinRgbRef}
              frozenCaptureFnRef={frozenCaptureFnRef}
              textureResetSignal={textureResetSignal}
              avatarProfile={avatarProfile}
              hairPresetOverride={hairPresetOverride}
              hairColorOverride={hairColorOverride}
              externalArkitAssetRef={externalArkitAssetRef}
            />
          )}

          <OrbitControls
            ref={controlsRef}
            enablePan={false}
            minDistance={2.0}
            maxDistance={5.2}
            enableDamping
            dampingFactor={0.08}
          />
        </Canvas>

        {/* Safety Net & Atlas Reprojection Warning Chips (Part A Global Rule) */}
        {(safetyNetFallback || atlasWarningChip) && !isBlank && (
          <div className="pointer-events-none absolute right-3 top-3 z-20 flex flex-col items-end gap-1">
            {safetyNetFallback && (
              <span className="rounded-lg border border-amber-500/60 bg-slate-950/90 px-2.5 py-1 text-[10.5px] font-bold text-amber-300 shadow backdrop-blur">
                Umumiy model (shaxsiy model sifati past)
              </span>
            )}
            {!safetyNetFallback && atlasWarningChip && (
              <span className="rounded-lg border border-amber-500/50 bg-slate-950/88 px-2 py-0.5 text-[10px] font-bold text-amber-300 backdrop-blur">
                Atlas reproyeksiya ogohlantirishi → Aralash
              </span>
            )}
          </div>
        )}

        {/* Part A1 Live 10s L/R Self-Check Widget */}
        <AvatarLrSelfCheck
          open={showLrCheck}
          isDark={isDark}
          assetRef={externalArkitAssetRef}
          liveLandmarksRef={liveLandmarksRef}
          liveBlendshapesRef={liveBlendshapesRef}
          liveUnifiedPoseRef={liveUnifiedPoseRef}
          onClose={() => setShowLrCheck(false)}
        />

        {/* Non-intrusive passive avatar progress widget + rare calm yaw hint */}
        {!isBlank && scanPhase !== 'scanning' && scanPhase !== 'analyzing' && (
          <AvatarProgress
            isDark={isDark}
            consent={avatarConsent}
            hasLiveFace={hasLiveFace}
            hasProfile={Boolean(avatarProfile)}
            state={autoState}
            onToggleGlasses={(w) => autoBuilderRef.current?.setWearingGlasses(w)}
            onOpenGuided={() => setShowEnrollment(true)}
            onExport={() => {
              if (avatarProfile) exportAvatarProfileJson(avatarProfile);
            }}
            onDelete={handleDeleteAvatar}
            onEnableConsent={() => handleConsentDecision('granted')}
          />
        )}

        {/* First-time clear Uzbek local-only consent dialog */}
        {hasLiveFace && avatarConsent === null && (
          <div
            role="dialog"
            aria-label="Lokal avatar roziligi"
            className={`pointer-events-auto absolute inset-x-4 bottom-12 z-30 mx-auto max-w-md rounded-xl border p-3.5 text-xs shadow-2xl backdrop-blur-md ${
              isDark
                ? 'border-cyan-500/50 bg-slate-950/95 text-slate-100'
                : 'border-sky-600 bg-white/98 text-slate-900'
            }`}
          >
            <div className="font-extrabold">Shaxsiy 3D avatar (faqat lokal saqlash)</div>
            <p className={`mt-1 leading-relaxed ${isDark ? 'text-slate-300' : 'text-slate-700'}`}>
              Avataringiz avtomatik yaxshilanishi uchun kamera kadrlari faqat shu kompyuterda (IndexedDB) saqlansinmi?
              Hech qanday tasvir yoki ma&apos;lumot serverga yuborilmaydi.
            </p>
            <div className="mt-2.5 flex flex-wrap justify-end gap-2">
              <button
                type="button"
                onClick={() => handleConsentDecision('declined')}
                className={`rounded-lg border px-3 py-1.5 font-bold ${
                  isDark
                    ? 'border-slate-700 bg-slate-900 text-slate-300 hover:bg-slate-800'
                    : 'border-slate-300 bg-slate-100 text-slate-700 hover:bg-slate-200'
                }`}
              >
                Yo&apos;q, umumiy bosh
              </button>
              <button
                type="button"
                onClick={() => handleConsentDecision('granted')}
                className="rounded-lg bg-emerald-600 px-3 py-1.5 font-extrabold text-white hover:bg-emerald-500"
              >
                Ha, lokal saqlansin
              </button>
            </div>
          </div>
        )}

        {/* Live 3D XYZ Orientation Axis Gizmo (bottom-left corner, synchronized at 60 FPS) */}
        {!isBlank && (
          <div
            className={`pointer-events-none absolute bottom-12 left-3 z-20 flex h-14 w-14 items-center justify-center rounded-xl border backdrop-blur-sm ${
              isDark
                ? 'border-slate-700/70 bg-slate-950/75'
                : 'border-slate-300/80 bg-white/85 shadow-sm'
            }`}
            title="3D Orientation Axis (X / Y / Z)"
          >
            <svg width="56" height="56" viewBox="0 0 56 56" className="overflow-visible">
              <circle cx="28" cy="28" r="2.2" fill={isDark ? '#94a3b8' : '#475569'} />
              <line
                ref={(el) => {
                  gizmoRefs.current.lineX = el;
                }}
                x1="28"
                y1="28"
                x2="47"
                y2="28"
                stroke="#ef4444"
                strokeWidth="1.8"
                strokeLinecap="round"
              />
              <line
                ref={(el) => {
                  gizmoRefs.current.lineY = el;
                }}
                x1="28"
                y1="28"
                x2="28"
                y2="9"
                stroke="#22c55e"
                strokeWidth="1.8"
                strokeLinecap="round"
              />
              <line
                ref={(el) => {
                  gizmoRefs.current.lineZ = el;
                }}
                x1="28"
                y1="28"
                x2="28"
                y2="28"
                stroke="#3b82f6"
                strokeWidth="1.8"
                strokeLinecap="round"
              />
              <text
                ref={(el) => {
                  gizmoRefs.current.labelX = el;
                }}
                x="50"
                y="31"
                fill="#ef4444"
                fontSize="8.5"
                fontWeight="800"
                textAnchor="middle"
              >
                X
              </text>
              <text
                ref={(el) => {
                  gizmoRefs.current.labelY = el;
                }}
                x="28"
                y="7"
                fill="#22c55e"
                fontSize="8.5"
                fontWeight="800"
                textAnchor="middle"
              >
                Y
              </text>
              <text
                ref={(el) => {
                  gizmoRefs.current.labelZ = el;
                }}
                x="28"
                y="31"
                fill="#3b82f6"
                fontSize="8.5"
                fontWeight="800"
                textAnchor="middle"
              >
                Z
              </text>
            </svg>
          </div>
        )}

        {result && cornerHudCallouts.length > 0 && scanPhase !== 'scanning' && (
          <div
            className={`pointer-events-none absolute right-3 top-3 z-20 max-h-[calc(100%-74px)] w-auto max-w-[min(256px,calc(100%-24px))] space-y-1.5 overflow-y-auto overflow-x-hidden rounded-xl border px-2.5 py-2 text-xs shadow-lg backdrop-blur-md ${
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
                  className={`min-w-0 ${
                    idx > 0
                      ? `border-t pt-1.5 ${isDark ? 'border-slate-800' : 'border-slate-200/80'}`
                      : ''
                  }`}
                >
                  <div className="flex min-w-0 items-start gap-1.5 text-[11.5px] font-extrabold leading-tight">
                    <span
                      style={{ backgroundColor: dotHex }}
                      className={`mt-1 h-2 w-2 shrink-0 rounded-full ${
                        isCrit || isWarn ? 'animate-pulse' : ''
                      }`}
                    />
                    <span className="min-w-0 break-words whitespace-normal">{c.title}</span>
                  </div>
                  <div
                    className={`mt-0.5 break-words whitespace-normal pl-3.5 font-mono text-[10.5px] font-semibold leading-snug ${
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

        {isBlank && (
          <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center p-6 text-center">
            <div
              className={`mb-3 flex h-12 w-12 items-center justify-center rounded-2xl border ${
                isDark
                  ? 'border-cyan-500/30 bg-cyan-500/10 text-cyan-400'
                  : 'border-[#0284C7]/40 bg-[#FFFFFF] text-[#0284C7] shadow-hospital'
              }`}
            >
              <Cpu className="h-6 w-6 animate-pulse" />
            </div>
            <p className={`text-sm font-extrabold ${isDark ? 'text-white' : 'text-[#0F172A]'}`}>
              {t.viewer3d.awaitingScan}
            </p>
            <p
              className={`mt-1 max-w-xs text-xs font-medium ${
                isDark ? 'text-slate-400' : 'text-[#334155]'
              }`}
            >
              {t.viewer3d.awaitingSub}
            </p>
          </div>
        )}

        {(scanPhase === 'scanning' || scanPhase === 'analyzing') && (
          <div
            className={`pointer-events-none absolute left-3 top-3 z-20 flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-bold shadow-md backdrop-blur ${
              isDark
                ? 'border-cyan-500/45 bg-slate-950/90 text-cyan-300'
                : 'border-[#0284C7] bg-white/95 text-[#0F172A]'
            }`}
          >
            <ScanLine
              className={`h-3.5 w-3.5 animate-pulse ${
                isDark ? 'text-cyan-400' : 'text-[#0284C7]'
              }`}
            />
            <span>{t.viewer3d.laserScanning}</span>
          </div>
        )}

        {!isBlank && (
          <div
            className={`pointer-events-none absolute inset-x-3 bottom-2.5 z-20 flex flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-1.5 text-[10px] font-semibold backdrop-blur ${
              isDark
                ? 'border-slate-800 bg-slate-950/80 text-slate-200'
                : 'border-[#CBD5E1] bg-white/92 text-[#0F172A] shadow-sm'
            }`}
          >
            <div className="flex items-center gap-2.5">
              {result ? (
                <>
                  {activeLayer === 'jaw' ? (
                    <span className="flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-full bg-[#F59E0B]" />
                      {t.viewer3d.jawLegend}
                    </span>
                  ) : activeLayer === 'neuro' ? (
                    <span className="flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-full bg-[#0284C7]" />
                      {t.viewer3d.symmetryLegend}
                    </span>
                  ) : (
                    <span className="flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-full bg-[#DC2626]" />
                      {t.viewer3d.hotspotLegend} ({t.viewer3d.layers[activeLayer]})
                    </span>
                  )}
                  {twinTelemetry.fitConfidencePct > 0 && (
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono text-[9.5px] font-bold ${
                        isDark
                          ? 'bg-emerald-500/15 text-emerald-300'
                          : 'bg-emerald-100 text-emerald-800'
                      }`}
                    >
                      {lang === 'uz' ? 'Moslik' : lang === 'ru' ? 'Точность' : 'Fit'}:{' '}
                      {twinTelemetry.fitConfidencePct}%
                    </span>
                  )}
                  {showDepthBadge && (
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono text-[9.5px] font-bold ${
                        isDark
                          ? 'bg-violet-500/20 text-violet-200'
                          : 'bg-violet-100 text-violet-800'
                      }`}
                    >
                      DepthV2+Normal
                    </span>
                  )}
                  {ros2BridgeBadge && (
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono text-[9.5px] font-bold ${
                        isDark
                          ? 'bg-teal-500/15 text-teal-300'
                          : 'bg-teal-100 text-teal-800'
                      }`}
                    >
                      {ros2BridgeBadge}
                    </span>
                  )}
                  <span
                    className={`rounded px-1.5 py-0.5 font-mono text-[9.5px] font-bold ${
                      isDark ? 'bg-cyan-500/15 text-cyan-300' : 'bg-sky-100 text-sky-800'
                    }`}
                  >
                    {twinTelemetry.qualityTier}
                  </span>
                </>
              ) : (
                <span className="flex flex-wrap items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full bg-cyan-400" />
                  <span>
                    {twinTelemetry.headMode === 'arkit_glb'
                      ? lang === 'uz'
                        ? surfaceMode === 'skin'
                          ? 'ARKit-52 3D Bosh • CIELAB Teri'
                          : 'ARKit-52 3D Karkas (To‘r)'
                        : lang === 'ru'
                        ? surfaceMode === 'skin'
                          ? 'ARKit-52 3D Голова • Кожа CIELAB'
                          : 'ARKit-52 3D Каркас (Сетка)'
                        : surfaceMode === 'skin'
                        ? 'ARKit-52 3D Head • CIELAB Skin'
                        : 'ARKit-52 3D Wireframe'
                      : lang === 'uz'
                      ? surfaceMode === 'skin'
                        ? '1:1 Fotorealistik Teri + DepthV2 • 3,408 Tri'
                        : 'Golografik 3D Karkas (To‘r)'
                      : lang === 'ru'
                      ? surfaceMode === 'skin'
                        ? '1:1 Фотореалистичная Кожа + DepthV2 • 3,408 Tri'
                        : 'Голографический 3D Каркас'
                      : surfaceMode === 'skin'
                      ? '1:1 Photorealistic Skin + DepthV2 • 3,408 Tris'
                      : 'Holographic 3D Wireframe'}
                  </span>
                  {twinTelemetry.fitConfidencePct > 0 && (
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono text-[9.5px] font-bold ${
                        isDark
                          ? 'bg-emerald-500/15 text-emerald-300'
                          : 'bg-emerald-100 text-emerald-800'
                      }`}
                    >
                      {lang === 'uz' ? 'Moslik' : lang === 'ru' ? 'Точность' : 'Fit'}:{' '}
                      {twinTelemetry.fitConfidencePct}%
                    </span>
                  )}
                  {showDepthBadge && (
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono text-[9.5px] font-bold ${
                        isDark
                          ? 'bg-violet-500/20 text-violet-200'
                          : 'bg-violet-100 text-violet-800'
                      }`}
                    >
                      DepthV2+Normal
                    </span>
                  )}
                  {ros2BridgeBadge && (
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono text-[9.5px] font-bold ${
                        isDark
                          ? 'bg-teal-500/15 text-teal-300'
                          : 'bg-teal-100 text-teal-800'
                      }`}
                    >
                      {ros2BridgeBadge}
                    </span>
                  )}
                  <span
                    className={`rounded px-1.5 py-0.5 font-mono text-[9.5px] font-bold ${
                      twinTelemetry.qualityTier === 'Q3_ULTRA'
                        ? isDark
                          ? 'bg-emerald-500/15 text-emerald-300'
                          : 'bg-emerald-100 text-emerald-800'
                        : twinTelemetry.qualityTier === 'Q2_HIGH'
                        ? isDark
                          ? 'bg-cyan-500/15 text-cyan-300'
                          : 'bg-sky-100 text-sky-800'
                        : isDark
                        ? 'bg-amber-500/20 text-amber-300'
                        : 'bg-amber-100 text-amber-800'
                    }`}
                  >
                    {twinTelemetry.qualityTier}
                  </span>
                  {twinTelemetry.wsConnected && (
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono text-[9.5px] font-bold ${
                        twinTelemetry.hybridMode === 'backend_profile'
                          ? isDark
                            ? 'bg-violet-500/25 text-violet-200'
                            : 'bg-violet-100 text-violet-800'
                          : isDark
                          ? 'bg-cyan-500/15 text-cyan-300'
                          : 'bg-sky-100 text-sky-800'
                      }`}
                    >
                      {twinTelemetry.hybridMode === 'backend_profile'
                        ? `6DRepNet/3DDFA (${Math.round(twinTelemetry.headYawDeg)}°)`
                        : '0°–90° Gibrid'}
                    </span>
                  )}
                </span>
              )}
            </div>
            <span className={`font-mono ${isDark ? 'text-slate-300' : 'text-[#334155]'}`}>
              {t.viewer3d.orbitHint}
            </span>
          </div>
        )}
      </div>
      <AvatarEnrollment
        open={showEnrollment}
        isDark={isDark}
        patientName={patientName}
        lowQualityTier={twinTelemetry.qualityTier === 'Q1_MED' || twinTelemetry.qualityTier === 'Q0_LOW'}
        liveVideoElementRef={liveVideoElementRef}
        liveLandmarksRef={liveLandmarksRef}
        liveBlendshapesRef={liveBlendshapesRef}
        liveVideoAspectRef={liveVideoAspectRef}
        liveUnifiedPoseRef={liveUnifiedPoseRef}
        arkitAssetRef={externalArkitAssetRef}
        onClose={() => setShowEnrollment(false)}
        onComplete={(profile) => {
          setAvatarProfile(profile);
          setHairPresetOverride(profile.hair.preset);
          setHairColorOverride(profile.hair.colorHex);
          autoBuilderRef.current?.hydrateExternalProfile(profile);
        }}
      />
    </div>
  );
});

export default Face3DViewer;
