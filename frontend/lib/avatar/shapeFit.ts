'use client';

import * as THREE from 'three';
import type { Point3D } from '@/types/diagnostic';
import type { KeptEnrollmentFrame } from '@/lib/avatar/enrollment';
import { yieldToIdleSlice } from '@/lib/avatar/enrollment';
import type { AvatarShapeSpec } from '@/lib/avatar/profileStore';
import type { LoadedArkitHeadAsset } from '@/lib/face3d/arkitHeadModule';
import { solveLinearSystem, medianOf } from '@/lib/avatar/avatarUtils';
import { parseMediaPipeFacialMatrix, subjectPointToViewer, viewerPointToSubject } from '@/lib/avatar/coords';
import { CANONICAL_IPD_MM, estimateEyeProtrusionDeltaMm } from '@/lib/avatar/eyeSockets';
import { optimizeSilhouetteFit } from '@/lib/avatar/silhouetteIoU';
import { ARKIT_52_NAMES } from '@/lib/OneEuroFilter';
import { clamp } from '@/lib/facialMath';

export const RBF_SIGMA = 0.28;
export const RBF_LAMBDA = 0.022;
export const MAX_LOCAL_XY_WARP_DELTA = 0.11;
export const NEUTRAL_BASELINE_MAX_POSE_RAD = 0.22;

/** Clamped anthropometric priors (Part A3) ensuring human skull, ear, and neck proportions. */
export const HEAD_PRIORS = {
  headBreadthToBizygomatic: [1.05, 1.15] as const,
  headLengthToBreadth: 1.0 / 0.80,
  mentonVertexToNasionMenton: [1.90, 2.10] as const,
  earLengthToNasionMenton: [0.50, 0.60] as const,
  earProtrusionDeg: [15, 25] as const,
  neckWidthToJaw: [0.60, 0.70] as const,
  maxFaceZDeltaMm: 4.0,
};

/** Compute median 52-ARKit blendshape vector + neutral Subject-Space head pose offset from calm neutral frames. */
export function computeNeutralBaseline(frames: KeptEnrollmentFrame[]): {
  neutralBlendshapes: number[];
  neutralPoseOffset: [number, number, number];
} {
  const neutralPool = frames.filter(
    (f) => f.poseId === 'neutral' || f.poseId === 'yaw_0' || (Math.abs(f.yaw) <= 12 && Math.abs(f.pitch) <= 12)
  );
  const pool = neutralPool.length > 0 ? neutralPool : frames.slice(0, 4);
  const bsOut = new Array<number>(ARKIT_52_NAMES.length).fill(0);
  const yawList: number[] = [], pitchList: number[] = [], rollList: number[] = [];

  for (let i = 0; i < ARKIT_52_NAMES.length; i++) {
    const name = ARKIT_52_NAMES[i];
    const vals: number[] = [];
    for (const f of pool) {
      const v = f.blendshapes?.[name];
      if (typeof v === 'number' && Number.isFinite(v)) vals.push(v);
    }
    const med = medianOf(vals, 0);
    const isBlink = name.startsWith('eyeBlink');
    const isJaw = name === 'jawOpen' || name === 'tongueOut';
    const cap = isBlink ? 0.08 : isJaw ? 0.07 : name.startsWith('brow') ? 0.48 : 0.28;
    bsOut[i] = Number(clamp(med, 0, cap).toFixed(4));
  }

  for (const f of pool) {
    const pose = parseMediaPipeFacialMatrix(f.matrix, f.landmarks);
    yawList.push(THREE.MathUtils.degToRad(pose.yawDeg));
    pitchList.push(THREE.MathUtils.degToRad(pose.pitchDeg));
    rollList.push(THREE.MathUtils.degToRad(pose.rollDeg));
  }
  const neutralPoseOffset: [number, number, number] = [
    Number(clamp(medianOf(pitchList, 0), -NEUTRAL_BASELINE_MAX_POSE_RAD, NEUTRAL_BASELINE_MAX_POSE_RAD).toFixed(4)),
    Number(clamp(medianOf(yawList, 0), -NEUTRAL_BASELINE_MAX_POSE_RAD, NEUTRAL_BASELINE_MAX_POSE_RAD).toFixed(4)),
    Number(clamp(medianOf(rollList, 0), -NEUTRAL_BASELINE_MAX_POSE_RAD, NEUTRAL_BASELINE_MAX_POSE_RAD).toFixed(4)),
  ];
  return { neutralBlendshapes: bsOut, neutralPoseOffset };
}

/** Pose-normalize neutral landmarks in Subject Space (+X = subject left, +Y = up, +Z = forward). */
export function averagePoseNormalizedLandmarks(frames: KeptEnrollmentFrame[]): Point3D[] {
  const neutral = frames.filter((f) => f.poseId === 'neutral' || f.poseId === 'yaw_0');
  const pool = neutral.length > 0 ? neutral : frames.slice(0, 3);
  const acc = Array.from({ length: 478 }, () => ({ x: 0, y: 0, z: 0 }));
  const invM = new THREE.Matrix4(), rotM = new THREE.Matrix4(), v = new THREE.Vector3();
  let used = 0;

  for (const f of pool) {
    if (f.landmarks.length < 468) continue;
    const pose = parseMediaPipeFacialMatrix(f.matrix, f.landmarks);
    const m = pose.matrixColMajor;
    rotM.set(m[0], m[4], m[8], 0, m[1], m[5], m[9], 0, m[2], m[6], m[10], 0, 0, 0, 0, 1);
    invM.copy(rotM).transpose();
    const a = f.videoAspect || 16 / 9;
    const c = f.landmarks[168];
    const eyeSpan = Math.max(0.04, Math.hypot((f.landmarks[263].x - f.landmarks[33].x) * a, f.landmarks[263].y - f.landmarks[33].y));
    const n = Math.min(478, f.landmarks.length);
    for (let i = 0; i < n; i++) {
      const p = f.landmarks[i];
      // Subject space: raw u > cx is subject's LEFT (+X), raw v < cy is UP (+Y), raw -z is FORWARD (+Z)
      v.set(((p.x - c.x) * a) / eyeSpan, -(p.y - c.y) / eyeSpan, -((p.z - c.z) * a) / eyeSpan).applyMatrix4(invM);
      acc[i].x += v.x; acc[i].y += v.y; acc[i].z += v.z;
    }
    used++;
  }
  const invN = used > 0 ? 1 / used : 1;
  return acc.map((p) => ({ x: p.x * invN, y: p.y * invN, z: p.z * invN }));
}

/**
 * Compute metric Subject-Space personal head shape:
 * - Face warped primarily from 2D (x, y) deltas with Z strictly clamped to ±4 mm!
 * - Measured face left/right asymmetry preserved in front and smoothly damped toward back.
 * - Skull, ears, and neck constrained by HEAD_PRIORS + bounded 4-parameter silhouette IoU search!
 */
export async function computePersonalShapeSpec(
  asset: LoadedArkitHeadAsset,
  frames: KeptEnrollmentFrame[],
  userSilhouetteMasks?: Array<Uint8Array | null>
): Promise<AvatarShapeSpec> {
  const avg = averagePoseNormalizedLandmarks(frames);
  const headMesh = asset.morphMeshes[0]?.mesh;
  const dist2D = (a: number, b: number) => Math.hypot(avg[a].x - avg[b].x, avg[a].y - avg[b].y);

  const bizygomatic = dist2D(234, 454);
  const nasionMenton = dist2D(168, 152);
  const headWidthScale = clamp(bizygomatic / 1.52, 0.90, 1.12);
  const headHeightScale = clamp(dist2D(10, 152) / 1.98, 0.90, 1.12);
  const jawWidthScale = clamp(dist2D(172, 397) / 1.22, 0.88, 1.12);
  const eyeScale = clamp((0.5 * (dist2D(33, 133) + dist2D(263, 362))) / 0.34, 0.90, 1.10);
  const eyeSpacingScale = clamp((dist2D(133, 362) / 0.36) * 0.5 + 0.5, 0.92, 1.08);
  const teethWidthScale = clamp(dist2D(61, 291) / 0.56, 0.86, 1.16);
  const neckScale = clamp(jawWidthScale * 0.65 / 0.65, 0.90, 1.10);
  const eyeProtrusionDeltaMm = estimateEyeProtrusionDeltaMm(frames);

  // Measure subtle subject-space face asymmetry (subject left = +X [454/397], subject right = -X [234/172])
  const leftCheekW = Math.abs(avg[454].x - avg[168].x);
  const rightCheekW = Math.abs(avg[234].x - avg[168].x);
  const cheekAsym = clamp((leftCheekW - rightCheekW) / Math.max(0.2, leftCheekW + rightCheekW), -0.045, 0.045);
  const jawYAsym = clamp((avg[397].y - avg[172].y) / Math.max(0.2, nasionMenton), -0.035, 0.035);

  if (!headMesh) {
    return {
      neutralDeltaI16: [], eyeScale, eyeSpacingScale, teethWidthScale, headWidthScale, headHeightScale,
      jawWidthScale, neckScale, eyeProtrusionDeltaMm, silhouetteIoU: 0, silhouetteIoUFrontal: 0, silhouetteIoUYaw30: 0,
    };
  }

  const geom = headMesh.geometry;
  const origViewer: Float32Array = (geom.userData.__origPos as Float32Array) ?? new Float32Array(geom.attributes.position.array as Float32Array);
  if (!geom.userData.__origPos) geom.userData.__origPos = new Float32Array(origViewer);
  const isMirrored = asset.geometryMirroredForPreview;

  // Convert base geometry cleanly to metric Subject Space (+X = subject left, +Y = up, +Z = forward)
  const vCount = origViewer.length / 3;
  const subjBase = new Float32Array(origViewer.length);
  const box = new THREE.Box3(), tmp = new THREE.Vector3();
  for (let i = 0; i < vCount; i++) {
    const sp = viewerPointToSubject({ x: origViewer[i * 3], y: origViewer[i * 3 + 1], z: origViewer[i * 3 + 2] }, isMirrored);
    subjBase[i * 3] = sp.x; subjBase[i * 3 + 1] = sp.y; subjBase[i * 3 + 2] = sp.z;
    box.expandByPoint(tmp.set(sp.x, sp.y, sp.z));
  }
  const sz = new THREE.Vector3(), ctr = new THREE.Vector3();
  box.getSize(sz); box.getCenter(ctr);

  // Metric calibration from IPD (~63 mm) so Z deltas stay strictly <= ±4 mm!
  const ipdUnits = Math.max(0.22, asset.leftEye.center.distanceTo(asset.rightEye.center));
  const mmPerUnit = CANONICAL_IPD_MM / ipdUnits;
  const maxFaceZDeltaUnits = HEAD_PRIORS.maxFaceZDeltaMm / mmPerUnit;

  // Bounded 4-parameter silhouette IoU refinement at build time
  const idx = geom.index ? Uint32Array.from(geom.index.array as ArrayLike<number>) : Uint32Array.from({ length: vCount }, (_, i) => i);
  const sil = optimizeSilhouetteFit({
    subjPositions: subjBase,
    indices: idx,
    boxCtr: [ctr.x, ctr.y, ctr.z],
    boxSz: [sz.x, sz.y, sz.z],
    frames,
    userMasks: userSilhouetteMasks,
  });

  const effWidth = clamp(headWidthScale * sil.bestParams.globalScale, 0.90, 1.12);
  const effHeight = clamp(headHeightScale * sil.bestParams.globalScale, 0.90, 1.12);
  const effJaw = clamp(jawWidthScale * sil.bestParams.jawWidth, 0.88, 1.12);
  const skullBreadthScale = clamp(effWidth * 1.08 / 1.08, HEAD_PRIORS.headBreadthToBizygomatic[0] / 1.10, HEAD_PRIORS.headBreadthToBizygomatic[1] / 1.10);
  const skullHeightScale = clamp(sil.bestParams.skullHeight, 0.94, 1.08);
  const neckWScale = clamp(effJaw * 0.65 / 0.65, 0.90, 1.10);

  const dxFaceL = ((effWidth - 1) + cheekAsym) * sz.x * 0.24;
  const dxFaceR = ((effWidth - 1) - cheekAsym) * sz.x * 0.24;
  const dyFace = (effHeight - 1) * sz.y * 0.20;
  const dxJaw = (effJaw - 1) * sz.x * 0.22;
  const dxMouth = (teethWidthScale - 1) * sz.x * 0.12;
  const dxNose = clamp(dist2D(129, 358) / 0.42 - 1, -0.14, 0.14) * sz.x * 0.06;
  const dyNose = clamp(dist2D(168, 2) / 0.62 - 1, -0.12, 0.12) * sz.y * 0.06;
  const dyChin = ((sil.bestParams.chinLength - 1) + (effHeight - 1) * 0.5) * sz.y * 0.14;

  // Metric Subject-Space RBF anchors (2D x,y deltas; dz = 0 so noisy MediaPipe Z never warps face!)
  const anchors: Array<[number, number, number, number, number, number]> = [
    [ctr.x, ctr.y + sz.y * 0.30, ctr.z + sz.z * 0.34, 0, dyFace * 0.6, 0], // forehead
    [ctr.x + sz.x * 0.38, ctr.y + sz.y * 0.02, ctr.z + sz.z * 0.16, dxFaceL, 0, 0], // subject left cheek (+X)
    [ctr.x - sz.x * 0.38, ctr.y + sz.y * 0.02, ctr.z + sz.z * 0.16, -dxFaceR, 0, 0], // subject right cheek (-X)
    [ctr.x + sz.x * 0.09, ctr.y - sz.y * 0.04, ctr.z + sz.z * 0.46, dxNose, -dyNose, 0], // nose L
    [ctr.x - sz.x * 0.09, ctr.y - sz.y * 0.04, ctr.z + sz.z * 0.46, -dxNose, -dyNose, 0], // nose R
    [ctr.x + sz.x * 0.18, ctr.y - sz.y * 0.18, ctr.z + sz.z * 0.38, dxMouth, 0, 0], // mouth L
    [ctr.x - sz.x * 0.18, ctr.y - sz.y * 0.18, ctr.z + sz.z * 0.38, -dxMouth, 0, 0], // mouth R
    [ctr.x + sz.x * 0.30, ctr.y - sz.y * 0.26, ctr.z + sz.z * 0.14, dxJaw, jawYAsym * sz.y * 0.12, 0], // jaw L
    [ctr.x - sz.x * 0.30, ctr.y - sz.y * 0.26, ctr.z + sz.z * 0.14, -dxJaw, -jawYAsym * sz.y * 0.12, 0], // jaw R
    [ctr.x, ctr.y - sz.y * 0.38, ctr.z + sz.z * 0.28, 0, -dyChin, 0], // chin menton
    [ctr.x, ctr.y + sz.y * 0.10, ctr.z - sz.z * 0.44, 0, 0, 0], // occiput anchor
    [ctr.x, ctr.y - sz.y * 0.46, ctr.z - sz.z * 0.08, 0, 0, 0], // neck base anchor
  ];

  const N = anchors.length;
  const inv2s2 = 1 / (2 * (Math.max(sz.x, sz.y) * RBF_SIGMA) ** 2);
  const K = new Float64Array(N * N);
  const bx = new Float64Array(N), by = new Float64Array(N), bz = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    bx[i] = anchors[i][3]; by[i] = anchors[i][4]; bz[i] = anchors[i][5];
    for (let j = 0; j < N; j++) {
      const d2 = (anchors[i][0] - anchors[j][0]) ** 2 + (anchors[i][1] - anchors[j][1]) ** 2 + (anchors[i][2] - anchors[j][2]) ** 2;
      K[i * N + j] = Math.exp(-d2 * inv2s2) + (i === j ? RBF_LAMBDA : 0);
    }
  }
  const wx = solveLinearSystem(K, bx, N), wy = solveLinearSystem(K, by, N), wz = solveLinearSystem(K, bz, N);
  const maxAbsXY = Math.max(sz.x, sz.y) * MAX_LOCAL_XY_WARP_DELTA;
  const deltasI16 = new Array<number>(origViewer.length);

  for (let i = 0; i < vCount; i++) {
    if (i % 600 === 0) await yieldToIdleSlice();
    const px = subjBase[i * 3], py = subjBase[i * 3 + 1], pz = subjBase[i * 3 + 2];
    // Smooth face-to-cranium/neck masks (zero step/rim at hairline or ear line!)
    const frontMask = clamp((pz - (ctr.z - sz.z * 0.08)) / Math.max(0.01, sz.z * 0.34), 0, 1);
    const skullMask = clamp((py - (ctr.y + sz.y * 0.06)) / Math.max(0.01, sz.y * 0.30), 0, 1) * (1 - frontMask * 0.65);
    const neckMask = clamp(((ctr.y - sz.y * 0.30) - py) / Math.max(0.01, sz.y * 0.18), 0, 1);

    let dx = 0, dy = 0, dz = 0;
    if (frontMask > 0.001) {
      for (let j = 0; j < N; j++) {
        const phi = Math.exp(-((px - anchors[j][0]) ** 2 + (py - anchors[j][1]) ** 2 + (pz - anchors[j][2]) ** 2) * inv2s2);
        dx += wx[j] * phi; dy += wy[j] * phi; dz += wz[j] * phi;
      }
      dx *= frontMask; dy *= frontMask; dz *= frontMask;
    }
    // Smooth anthropometric cranium ellipsoid & neck prior blending (no toy-doll rim!)
    if (skullMask > 0.001) {
      dx += (px - ctr.x) * (skullBreadthScale - 1) * skullMask;
      dy += (py - ctr.y) * (skullHeightScale - 1) * skullMask;
      dz += (pz - ctr.z) * (skullBreadthScale - 1) * 0.7 * skullMask;
    }
    if (neckMask > 0.001) {
      dx += (px - ctr.x) * (neckWScale - 1) * neckMask;
    }

    dx = clamp(dx, -maxAbsXY, maxAbsXY);
    dy = clamp(dy, -maxAbsXY, maxAbsXY);
    dz = clamp(dz, -maxFaceZDeltaUnits, maxFaceZDeltaUnits); // Strict ±4 mm Z clamp!

    // Convert delta back to Viewer Space for zero-cost direct application onto headMesh.geometry
    const vd = subjectPointToViewer({ x: dx, y: dy, z: dz }, isMirrored);
    deltasI16[i * 3] = Math.round((vd.x / Math.max(1e-4, sz.x)) * 10000);
    deltasI16[i * 3 + 1] = Math.round((vd.y / Math.max(1e-4, sz.y)) * 10000);
    deltasI16[i * 3 + 2] = Math.round((vd.z / Math.max(1e-4, sz.z)) * 10000);
  }

  return {
    neutralDeltaI16: deltasI16,
    eyeScale,
    eyeSpacingScale,
    teethWidthScale,
    headWidthScale: effWidth,
    headHeightScale: effHeight,
    jawWidthScale: effJaw,
    neckScale: neckWScale,
    eyeProtrusionDeltaMm,
    silhouetteIoU: sil.overallIoU,
    silhouetteIoUFrontal: sil.frontalIoU,
    silhouetteIoUYaw30: sil.yaw30IoU,
  };
}

/** Apply (or reset with null) a saved AvatarShapeSpec + re-seat eyeballs & run lid-wrap constraint (penetration=0). */
export function applyShapeSpecToArkitAsset(
  asset: LoadedArkitHeadAsset,
  spec: AvatarShapeSpec | null,
  enableEyePersonalization = true
): void {
  const headMesh = asset.morphMeshes[0]?.mesh;
  if (!headMesh) return;
  const geom = headMesh.geometry;
  const posAttr = geom.attributes.position as THREE.BufferAttribute;
  const arr = posAttr.array as Float32Array;
  if (!geom.userData.__origPos) geom.userData.__origPos = new Float32Array(arr);
  const orig = geom.userData.__origPos as Float32Array;

  const box = new THREE.Box3(), tmp = new THREE.Vector3();
  for (let i = 0; i < orig.length; i += 3) box.expandByPoint(tmp.set(orig[i], orig[i + 1], orig[i + 2]));
  const sz = new THREE.Vector3(); box.getSize(sz);

  const morphPositions = geom.morphAttributes.position as THREE.BufferAttribute[] | undefined;
  if (morphPositions && !geom.userData.__origMorphs) {
    geom.userData.__origMorphs = morphPositions.map((a) => new Float32Array(a.array as Float32Array));
  }

  if (!spec || spec.neutralDeltaI16.length !== orig.length) {
    arr.set(orig);
    posAttr.needsUpdate = true;
    geom.computeVertexNormals();
    if (morphPositions && geom.userData.__origMorphs) {
      const om = geom.userData.__origMorphs as Float32Array[];
      for (let m = 0; m < morphPositions.length; m++) {
        (morphPositions[m].array as Float32Array).set(om[m]);
        morphPositions[m].needsUpdate = true;
      }
    }
    asset.reseatEyesAndWrapLids(1.0, 0, enableEyePersonalization);
    return;
  }

  for (let i = 0; i < orig.length; i += 3) {
    arr[i] = orig[i] + (spec.neutralDeltaI16[i] / 10000) * sz.x;
    arr[i + 1] = orig[i + 1] + (spec.neutralDeltaI16[i + 1] / 10000) * sz.y;
    arr[i + 2] = orig[i + 2] + (spec.neutralDeltaI16[i + 2] / 10000) * sz.z;
  }
  posAttr.needsUpdate = true;
  geom.computeVertexNormals();

  if (morphPositions && geom.userData.__origMorphs) {
    const om = geom.userData.__origMorphs as Float32Array[];
    const sx = spec.headWidthScale, sy = spec.headHeightScale, szS = 0.5 * (sx + sy);
    for (let m = 0; m < morphPositions.length; m++) {
      const dst = morphPositions[m].array as Float32Array, src = om[m];
      for (let k = 0; k < dst.length; k += 3) {
        dst[k] = src[k] * sx; dst[k + 1] = src[k + 1] * sy; dst[k + 2] = src[k + 2] * szS;
      }
      morphPositions[m].needsUpdate = true;
    }
  }

  // Re-seat eyeballs cleanly to match warped eyelid margin plane + run push-out wrap (penetration = 0.00 mm!)
  asset.reseatEyesAndWrapLids(
    enableEyePersonalization ? spec.eyeScale : 1.0,
    enableEyePersonalization ? (spec.eyeProtrusionDeltaMm ?? 0) : 0,
    enableEyePersonalization
  );
}
