'use client';

import * as THREE from 'three';
import { clamp } from '@/lib/facialMath';
import {
  updateCraniumShellGeometry,
  updateMouthCavityGeometry,
  updateNeckGeometry,
} from '@/lib/faceAnatomyMeshes';
import {
  CRANIAL_ARC_SEGMENTS,
  MANDIBLE_ARCH_CHAIN,
  SAGITTAL_PROFILE_CHAIN,
  SAGITTAL_SYMMETRY_CHAIN,
} from '@/lib/face3d/faceTopologyModule';
import type { RigidSkullBasis } from '@/lib/face3d/faceTrackingModule';
import type { DiagnosticLayer, DiagnosticResult } from '@/types/diagnostic';

export interface AnatomyMeshRefs {
  craniumShell: THREE.Mesh | null;
  craniumGeom: THREE.BufferGeometry;
  neckMesh: THREE.Mesh | null;
  neckGeom: THREE.BufferGeometry;
  rightEar: THREE.Mesh | null;
  leftEar: THREE.Mesh | null;
  mouthCavity: THREE.Mesh | null;
  mouthCavityGeom: THREE.BufferGeometry;
  upperTeeth: THREE.Mesh | null;
  lowerTeeth: THREE.Mesh | null;
  tongue: THREE.Mesh | null;
  rightEyeball: THREE.Mesh | null;
  leftEyeball: THREE.Mesh | null;
}

export interface AnatomyExpressionWeights {
  jawOpen: number;
  jawShift: number;
  jawForward: number;
  mouthClose: number;
  mouthUpperUp: number;
  mouthLowerDown: number;
  mouthSmile: number;
  mouthPucker: number;
  mouthFunnel: number;
  tongueOut: number;
  eyeBlinkL: number;
  eyeBlinkR: number;
  eyeSquintL: number;
  eyeSquintR: number;
  eyeWideL: number;
  eyeWideR: number;
  eyeLookH: number;
  eyeLookV: number;
}

export interface ClinicalOverlayGeometries {
  cranialHaloGeom: THREE.BufferGeometry;
  mandibleArchGeom: THREE.BufferGeometry;
  symmetryAxisGeom: THREE.BufferGeometry;
  occlusalPlaneGeom: THREE.BufferGeometry;
  jawMidlineRefGeom: THREE.BufferGeometry;
  sagittalProfileGeom: THREE.BufferGeometry;
  sagittalChinDepthVecGeom: THREE.BufferGeometry;
  rightCondyle: THREE.Mesh | null;
  leftCondyle: THREE.Mesh | null;
  chinMarker: THREE.Mesh | null;
}

const tmpEuler = new THREE.Euler(0, 0, 0, 'YXZ');
const tmpQuat = new THREE.Quaternion();
const tmpForehead = new THREE.Vector3();

/**
 * Module 5 — Anatomical Sub-Meshes (Ears, Eyeballs, Mouth Cavity, Teeth, Tongue)
 * & Clinical Overlays Updater. Zero heap allocations per frame!
 */
export function updateFacialAnatomyMeshes(params: {
  refs: AnatomyMeshRefs;
  basePos: Float32Array;
  landmarkCount: number;
  basis: RigidSkullBasis;
  expr: AnatomyExpressionWeights;
  showSurface: boolean;
  usingExactFrozenLock: boolean;
  earHeightRatio: number;
}): void {
  const {
    refs,
    basePos,
    landmarkCount,
    basis,
    expr,
    showSurface,
    usingExactFrozenLock,
    earHeightRatio,
  } = params;

  const { uAxis, vAxis, wAxis, templeMid, headBasisQuat, biTemporalWidth, faceHeight } = basis;

  // 0. Closed Solid 3D Cranium, Back-of-Head & Upper Neck Bust (stitched 1:1 to face perimeter!)
  updateCraniumShellGeometry(
    refs.craniumGeom,
    basePos,
    templeMid,
    uAxis,
    vAxis,
    wAxis,
    biTemporalWidth,
    faceHeight
  );
  updateNeckGeometry(
    refs.neckGeom,
    basePos,
    templeMid,
    uAxis,
    vAxis,
    wAxis,
    biTemporalWidth,
    faceHeight
  );

  // 1. Sculpted Anatomical 3D Ears firmly fused into left/right temporal sides of the solid head
  const earH = clamp(faceHeight * earHeightRatio, 0.30, 0.48);
  const earScaleXZ = earH * 0.90;

  if (refs.rightEar) {
    const i234 = 234 * 3;
    const i127 = 127 * 3;
    const i132 = 132 * 3;
    const ax = basePos[i234] * 0.54 + basePos[i127] * 0.22 + basePos[i132] * 0.24;
    const ay = basePos[i234 + 1] * 0.54 + basePos[i127 + 1] * 0.22 + basePos[i132 + 1] * 0.24;
    const az = basePos[i234 + 2] * 0.54 + basePos[i127 + 2] * 0.22 + basePos[i132 + 2] * 0.24;
    // Tuck medial root cleanly INTO the temporal cranium wall (+uAxis inward on right side) -> zero air gap!
    refs.rightEar.position.set(
      ax + uAxis.x * 0.020 - wAxis.x * 0.036,
      ay + uAxis.y * 0.020 - wAxis.y * 0.036,
      az + uAxis.z * 0.020 - wAxis.z * 0.036
    );
    tmpEuler.set(0, -0.10, 0, 'YXZ');
    tmpQuat.setFromEuler(tmpEuler);
    refs.rightEar.quaternion.copy(headBasisQuat).multiply(tmpQuat);
    refs.rightEar.scale.set(earScaleXZ, earH, earScaleXZ);
  }
  if (refs.leftEar) {
    const i454 = 454 * 3;
    const i356 = 356 * 3;
    const i361 = 361 * 3;
    const ax = basePos[i454] * 0.54 + basePos[i356] * 0.22 + basePos[i361] * 0.24;
    const ay = basePos[i454 + 1] * 0.54 + basePos[i356 + 1] * 0.22 + basePos[i361 + 1] * 0.24;
    const az = basePos[i454 + 2] * 0.54 + basePos[i356 + 2] * 0.22 + basePos[i361 + 2] * 0.24;
    // Tuck medial root cleanly INTO the temporal cranium wall (-uAxis inward on left side) -> zero air gap!
    refs.leftEar.position.set(
      ax - uAxis.x * 0.020 - wAxis.x * 0.036,
      ay - uAxis.y * 0.020 - wAxis.y * 0.036,
      az - uAxis.z * 0.020 - wAxis.z * 0.036
    );
    tmpEuler.set(0, 0.10, 0, 'YXZ');
    tmpQuat.setFromEuler(tmpEuler);
    refs.leftEar.quaternion.copy(headBasisQuat).multiply(tmpQuat);
    refs.leftEar.scale.set(earScaleXZ, earH, earScaleXZ);
  }

  // 2. Sealed Oral Cavity Dome, Rounded Upper/Lower Teeth Arches & Chin-Safe Articulated 3D Tongue
  if (showSurface) {
    updateMouthCavityGeometry(
      refs.mouthCavityGeom,
      basePos,
      uAxis,
      vAxis,
      wAxis,
      biTemporalWidth,
      faceHeight
    );
  }

  const i13 = 13 * 3;
  const i82 = 82 * 3;
  const i312 = 312 * 3;
  const i14 = 14 * 3;
  const i87 = 87 * 3;
  const i317 = 317 * 3;
  const i78 = 78 * 3;
  const i308 = 308 * 3;
  const i152 = 152 * 3;

  const i61 = 61 * 3;
  const i291 = 291 * 3;
  const mouthOuterW = Math.hypot(
    basePos[i61] - basePos[i291],
    basePos[i61 + 1] - basePos[i291 + 1],
    basePos[i61 + 2] - basePos[i291 + 2]
  );
  const mouthInnerW = Math.hypot(
    basePos[i78] - basePos[i308],
    basePos[i78 + 1] - basePos[i308 + 1],
    basePos[i78 + 2] - basePos[i308 + 2]
  );
  const measuredMouthW = mouthOuterW > 0.02 ? mouthOuterW * 0.78 : mouthInnerW;
  const safeMouthW = clamp(measuredMouthW || biTemporalWidth * 0.32, biTemporalWidth * 0.22, biTemporalWidth * 0.44);
  const lipOpenGap =
    (basePos[i13] - basePos[i14]) * vAxis.x +
    (basePos[i13 + 1] - basePos[i14 + 1]) * vAxis.y +
    (basePos[i13 + 2] - basePos[i14 + 2]) * vAxis.z;
  const netJawOpen = Math.max(0, expr.jawOpen - expr.mouthClose * 0.88);
  const lipRatio = lipOpenGap / Math.max(0.04, safeMouthW);
  const isUpperTeethVisible =
    showSurface &&
    (netJawOpen + expr.mouthUpperUp * 0.50 > 0.095 ||
      (lipRatio > 0.068 && expr.mouthClose < 0.35) ||
      expr.tongueOut > 0.07);
  const isLowerTeethVisible =
    showSurface &&
    (netJawOpen + expr.mouthLowerDown * 0.52 > 0.095 ||
      (lipRatio > 0.092 && expr.mouthClose < 0.30) ||
      expr.tongueOut > 0.07);
  const isMouthParted = isUpperTeethVisible || isLowerTeethVisible;

  if (refs.mouthCavity) refs.mouthCavity.visible = isMouthParted;

  const upAncX = basePos[i13] * 0.5 + basePos[i82] * 0.25 + basePos[i312] * 0.25;
  const upAncY = basePos[i13 + 1] * 0.5 + basePos[i82 + 1] * 0.25 + basePos[i312 + 1] * 0.25;
  const upAncZ = basePos[i13 + 2] * 0.5 + basePos[i82 + 2] * 0.25 + basePos[i312 + 2] * 0.25;

  if (refs.upperTeeth) {
    refs.upperTeeth.visible = isUpperTeethVisible;
    if (isUpperTeethVisible) {
      const recessUp = biTemporalWidth * 0.050 + expr.mouthPucker * 0.018 + expr.mouthFunnel * 0.010;
      const dropUp = biTemporalWidth * (0.012 + expr.mouthSmile * 0.008);
      refs.upperTeeth.position.set(
        upAncX - wAxis.x * recessUp - vAxis.x * dropUp,
        upAncY - wAxis.y * recessUp - vAxis.y * dropUp,
        upAncZ - wAxis.z * recessUp - vAxis.z * dropUp
      );
      refs.upperTeeth.quaternion.copy(headBasisQuat);
      const uScaleT = safeMouthW * 0.78;
      refs.upperTeeth.scale.set(uScaleT, uScaleT, uScaleT);
    }
  }

  const loAncX = basePos[i14] * 0.5 + basePos[i87] * 0.25 + basePos[i317] * 0.25;
  const loAncY = basePos[i14 + 1] * 0.5 + basePos[i87 + 1] * 0.25 + basePos[i317 + 1] * 0.25;
  const loAncZ = basePos[i14 + 2] * 0.5 + basePos[i87 + 2] * 0.25 + basePos[i317 + 2] * 0.25;

  // Compute chin vertical floor in skull coordinates so lower teeth & tongue NEVER pierce the chin!
  const chinV =
    (basePos[i152] - templeMid.x) * vAxis.x +
    (basePos[i152 + 1] - templeMid.y) * vAxis.y +
    (basePos[i152 + 2] - templeMid.z) * vAxis.z;
  const loAncV =
    (loAncX - templeMid.x) * vAxis.x +
    (loAncY - templeMid.y) * vAxis.y +
    (loAncZ - templeMid.z) * vAxis.z;
  const minSafeFloorV = chinV + faceHeight * 0.115;

  if (refs.lowerTeeth) {
    refs.lowerTeeth.visible = isLowerTeethVisible;
    if (isLowerTeethVisible) {
      const jawFwd = clamp(expr.jawForward, 0, 1) * biTemporalWidth * 0.012;
      const recessLo = Math.max(
        biTemporalWidth * 0.048,
        biTemporalWidth * 0.064 - jawFwd + expr.mouthPucker * 0.018 + expr.mouthFunnel * 0.010
      );
      const rawLiftLo = biTemporalWidth * 0.012;
      const extraChinSafety = Math.max(0, minSafeFloorV - (loAncV + rawLiftLo));
      const liftLo = rawLiftLo + extraChinSafety;
      const shiftLat = expr.jawShift * biTemporalWidth * 0.014;
      refs.lowerTeeth.position.set(
        loAncX - wAxis.x * recessLo + vAxis.x * liftLo + uAxis.x * shiftLat,
        loAncY - wAxis.y * recessLo + vAxis.y * liftLo + uAxis.y * shiftLat,
        loAncZ - wAxis.z * recessLo + vAxis.z * liftLo + uAxis.z * shiftLat
      );
      tmpEuler.set(clamp(expr.jawOpen * 0.15 + expr.mouthFunnel * 0.05, 0, 0.22), 0, 0, 'YXZ');
      tmpQuat.setFromEuler(tmpEuler);
      refs.lowerTeeth.quaternion.copy(headBasisQuat).multiply(tmpQuat);
      const lScaleT = safeMouthW * 0.72;
      refs.lowerTeeth.scale.set(lScaleT, lScaleT, lScaleT);
    }
  }

  if (refs.tongue) {
    const showTongue =
      isMouthParted && (expr.tongueOut > 0.06 || lipOpenGap > biTemporalWidth * 0.018 || expr.jawOpen > 0.08);
    refs.tongue.visible = showTongue;
    if (showTongue) {
      // Anchor tongue strictly ON the lower oral floor well above chin landmark 152 (0% chin clipping!)
      const recessTongue = biTemporalWidth * 0.095 + expr.mouthFunnel * 0.010;
      const targetV = Math.max(
        chinV + faceHeight * 0.125,
        loAncV + biTemporalWidth * (0.008 + expr.tongueOut * 0.012 - expr.jawOpen * 0.004)
      );
      const deltaV = targetV - loAncV;
      const shiftLat = expr.jawShift * biTemporalWidth * 0.012;
      refs.tongue.position.set(
        loAncX - wAxis.x * recessTongue + vAxis.x * deltaV + uAxis.x * shiftLat,
        loAncY - wAxis.y * recessTongue + vAxis.y * deltaV + uAxis.y * shiftLat,
        loAncZ - wAxis.z * recessTongue + vAxis.z * deltaV + uAxis.z * shiftLat
      );
      tmpEuler.set(clamp(expr.jawOpen * 0.09 + expr.tongueOut * 0.04, 0, 0.14), 0, 0, 'YXZ');
      tmpQuat.setFromEuler(tmpEuler);
      refs.tongue.quaternion.copy(headBasisQuat).multiply(tmpQuat);
      const tScale = safeMouthW * 0.56;
      refs.tongue.scale.set(tScale, tScale, tScale);
    }
  }

  // 3. True-Proportion Anatomical 3D Eyeballs (~24 mm relative to face width, sealed strictly inside orbits)
  const placeEyeball = (
    mesh: THREE.Mesh | null,
    outIdx: number,
    inIdx: number,
    upIdx: number,
    loIdx: number,
    irisIdx: number,
    blinkVal: number,
    squintVal: number,
    wideVal: number
  ) => {
    if (!mesh) return;
    mesh.visible = showSurface;
    if (!showSurface) return;

    const o3 = outIdx * 3;
    const i3 = inIdx * 3;
    const u3 = upIdx * 3;
    const l3 = loIdx * 3;
    const ox = basePos[o3];
    const oy = basePos[o3 + 1];
    const oz = basePos[o3 + 2];
    const ix = basePos[i3];
    const iy = basePos[i3 + 1];
    const iz = basePos[i3 + 2];
    const ux = basePos[u3];
    const uy = basePos[u3 + 1];
    const uz = basePos[u3 + 2];
    const lx = basePos[l3];
    const ly = basePos[l3 + 1];
    const lz = basePos[l3 + 2];

    const eyeW = Math.hypot(ox - ix, oy - iy, oz - iz) || biTemporalWidth * 0.21;
    // Anatomical ~24 mm eyeball diameter relative to inter-canthal width -> zero oversized protrusion!
    const eyeR = clamp(eyeW * 0.34, 0.042, 0.076);

    const midX = (ox + ix) * 0.38 + (ux + lx) * 0.12;
    const midY = (oy + iy) * 0.38 + (uy + ly) * 0.12;
    const midZ = (oz + iz) * 0.38 + (uz + lz) * 0.12;

    const wMid = midX * wAxis.x + midY * wAxis.y + midZ * wAxis.z;
    const wUp = ux * wAxis.x + uy * wAxis.y + uz * wAxis.z;
    const wLo = lx * wAxis.x + ly * wAxis.y + lz * wAxis.z;
    const minLidW = Math.min(wUp, wLo);
    const lidClearance =
      0.014 +
      clamp(blinkVal, 0, 1) * 0.016 +
      clamp(squintVal, 0, 1) * 0.008 -
      clamp(wideVal, 0, 1) * 0.003;
    const recessW = Math.max(0, wMid - minLidW) + eyeR * 0.90 + Math.max(0.012, lidClearance);

    mesh.position.set(midX - wAxis.x * recessW, midY - wAxis.y * recessW, midZ - wAxis.z * recessW);
    mesh.scale.setScalar(eyeR);

    let gazeH = expr.eyeLookH;
    let gazeV = expr.eyeLookV;
    if (landmarkCount >= 478 && !usingExactFrozenLock) {
      const ir3 = irisIdx * 3;
      const irx = basePos[ir3] - midX;
      const iry = basePos[ir3 + 1] - midY;
      const irz = basePos[ir3 + 2] - midZ;
      const irisU = clamp((irx * uAxis.x + iry * uAxis.y + irz * uAxis.z) / Math.max(eyeW * 0.28, 0.02), -1, 1);
      const irisV = clamp((irx * vAxis.x + iry * vAxis.y + irz * vAxis.z) / Math.max(eyeW * 0.22, 0.02), -1, 1);
      gazeH = gazeH * 0.50 + irisU * 0.50;
      gazeV = gazeV * 0.50 + irisV * 0.50;
    }
    tmpEuler.set(clamp(-gazeV * 0.32, -0.34, 0.34), clamp(gazeH * 0.40, -0.44, 0.44), 0, 'YXZ');
    tmpQuat.setFromEuler(tmpEuler);
    mesh.quaternion.copy(headBasisQuat).multiply(tmpQuat);
  };

  placeEyeball(refs.rightEyeball, 33, 133, 159, 145, 468, expr.eyeBlinkR, expr.eyeSquintR, expr.eyeWideR);
  placeEyeball(refs.leftEyeball, 263, 362, 386, 374, 473, expr.eyeBlinkL, expr.eyeSquintL, expr.eyeWideL);
}

/**
 * Update cranial halo, mandible arch, symmetry axis, and jaw/TMJ diagnostic overlays.
 */
export function updateClinicalOverlayGeometries(params: {
  geoms: ClinicalOverlayGeometries;
  basePos: Float32Array;
  baseNormals: Float32Array;
  basis: RigidSkullBasis;
  showVectors: boolean;
  activeLayer: DiagnosticLayer;
  showSymmetryAxis: boolean;
  result: DiagnosticResult | null;
  timeSec: number;
}): void {
  const { geoms, basePos, baseNormals, basis, showVectors, activeLayer, showSymmetryAxis, result, timeSec } = params;
  const { uAxis, vAxis, wAxis, templeMid, biTemporalWidth, faceHeight } = basis;

  const writeNormalOffsetPt = (dst: Float32Array, dstOffset: number, lmIdx: number, nOff: number) => {
    const src = lmIdx * 3;
    dst[dstOffset] = basePos[src] + baseNormals[src] * nOff;
    dst[dstOffset + 1] = basePos[src + 1] + baseNormals[src + 1] * nOff;
    dst[dstOffset + 2] = basePos[src + 2] + baseNormals[src + 2] * nOff;
  };

  if (showVectors) {
    tmpForehead.set(basePos[10 * 3], basePos[10 * 3 + 1], basePos[10 * 3 + 2]);
    const foreheadUp = Math.max(
      faceHeight * 0.36,
      (tmpForehead.x - templeMid.x) * vAxis.x +
        (tmpForehead.y - templeMid.y) * vAxis.y +
        (tmpForehead.z - templeMid.z) * vAxis.z
    );
    const rx = biTemporalWidth * 0.5;
    const ry = foreheadUp * 1.18;
    const craniumDepth = Math.max(biTemporalWidth * 0.54, faceHeight * 0.44);
    const cranArr = geoms.cranialHaloGeom.attributes.position.array as Float32Array;
    const writeHalo = (arcIdx: number, segIdx: number, lu: number, lv: number, lw: number) => {
      const idx3 = (arcIdx * (CRANIAL_ARC_SEGMENTS + 1) + segIdx) * 3;
      cranArr[idx3] = templeMid.x + uAxis.x * lu + vAxis.x * lv + wAxis.x * lw;
      cranArr[idx3 + 1] = templeMid.y + uAxis.y * lu + vAxis.y * lv + wAxis.y * lw;
      cranArr[idx3 + 2] = templeMid.z + uAxis.z * lu + vAxis.z * lv + wAxis.z * lw;
    };
    const foreheadFwd =
      (tmpForehead.x - templeMid.x) * wAxis.x +
      (tmpForehead.y - templeMid.y) * wAxis.y +
      (tmpForehead.z - templeMid.z) * wAxis.z;
    for (let s = 0; s <= CRANIAL_ARC_SEGMENTS; s++) {
      const frac = s / CRANIAL_ARC_SEGMENTS;
      const a = frac * Math.PI;
      writeHalo(0, s, Math.cos(a) * rx, Math.sin(a) * ry, -Math.sin(a) * craniumDepth * 0.14);
      writeHalo(
        1,
        s,
        0,
        foreheadUp * (1 - frac * 0.85) + Math.sin(a) * ry * 0.55,
        foreheadFwd * Math.cos(a * 0.5) - Math.sin(a * 0.5) * craniumDepth * 0.88
      );
      writeHalo(
        2,
        s,
        Math.cos(a) * rx,
        Math.sin(a) * foreheadUp * 1.02,
        Math.sin(a) * Math.max(foreheadFwd, craniumDepth * 0.24)
      );
      writeHalo(3, s, Math.cos(a) * rx, Math.sin(a) * ry * 0.22, -Math.sin(a) * craniumDepth * 0.86);
    }
    geoms.cranialHaloGeom.attributes.position.needsUpdate = true;
  }

  if (showVectors || activeLayer === 'jaw') {
    const mArr = geoms.mandibleArchGeom.attributes.position.array as Float32Array;
    const mBoost = activeLayer === 'jaw' ? 0.008 : 0.004;
    for (let k = 0; k < MANDIBLE_ARCH_CHAIN.length; k++) {
      writeNormalOffsetPt(mArr, k * 3, MANDIBLE_ARCH_CHAIN[k], mBoost);
    }
    geoms.mandibleArchGeom.attributes.position.needsUpdate = true;
  }

  if (result && showSymmetryAxis) {
    const symArr = geoms.symmetryAxisGeom.attributes.position.array as Float32Array;
    const topIdx = SAGITTAL_SYMMETRY_CHAIN[0] * 3;
    symArr[0] = basePos[topIdx] + vAxis.x * 0.22 + wAxis.x * 0.018;
    symArr[1] = basePos[topIdx + 1] + vAxis.y * 0.22 + wAxis.y * 0.018;
    symArr[2] = basePos[topIdx + 2] + vAxis.z * 0.22 + wAxis.z * 0.018;
    for (let k = 0; k < SAGITTAL_SYMMETRY_CHAIN.length; k++) {
      writeNormalOffsetPt(symArr, (k + 1) * 3, SAGITTAL_SYMMETRY_CHAIN[k], 0.016);
    }
    const botIdx = SAGITTAL_SYMMETRY_CHAIN[SAGITTAL_SYMMETRY_CHAIN.length - 1] * 3;
    const lastDst = (SAGITTAL_SYMMETRY_CHAIN.length + 1) * 3;
    symArr[lastDst] = basePos[botIdx] - vAxis.x * 0.18 + wAxis.x * 0.018;
    symArr[lastDst + 1] = basePos[botIdx + 1] - vAxis.y * 0.18 + wAxis.y * 0.018;
    symArr[lastDst + 2] = basePos[botIdx + 2] - vAxis.z * 0.18 + wAxis.z * 0.018;
    geoms.symmetryAxisGeom.attributes.position.needsUpdate = true;
  }

  if (activeLayer === 'jaw') {
    const oArr = geoms.occlusalPlaneGeom.attributes.position.array as Float32Array;
    writeNormalOffsetPt(oArr, 0, 61, 0.018);
    writeNormalOffsetPt(oArr, 3, 291, 0.018);
    geoms.occlusalPlaneGeom.attributes.position.needsUpdate = true;

    const jRef = geoms.jawMidlineRefGeom.attributes.position.array as Float32Array;
    writeNormalOffsetPt(jRef, 0, 10, 0.02);
    writeNormalOffsetPt(jRef, 3, 168, 0.02);
    const bx = jRef[3];
    writeNormalOffsetPt(jRef, 9, 152, 0.02);
    jRef[6] = bx;
    jRef[7] = jRef[10];
    jRef[8] = jRef[11];
    geoms.jawMidlineRefGeom.attributes.position.needsUpdate = true;

    const sProfArr = geoms.sagittalProfileGeom.attributes.position.array as Float32Array;
    for (let k = 0; k < SAGITTAL_PROFILE_CHAIN.length; k++) {
      writeNormalOffsetPt(sProfArr, k * 3, SAGITTAL_PROFILE_CHAIN[k], 0.014);
    }
    geoms.sagittalProfileGeom.attributes.position.needsUpdate = true;

    const sVecArr = geoms.sagittalChinDepthVecGeom.attributes.position.array as Float32Array;
    const idealChinZ = basePos[2 * 3 + 2] * 0.55 + basePos[168 * 3 + 2] * 0.45 - 0.02;
    sVecArr[0] = basePos[0];
    sVecArr[1] = basePos[1];
    sVecArr[2] = idealChinZ;
    sVecArr[3] = basePos[152 * 3];
    sVecArr[4] = basePos[152 * 3 + 1];
    sVecArr[5] = idealChinZ;
    writeNormalOffsetPt(sVecArr, 6, 152, 0.016);
    geoms.sagittalChinDepthVecGeom.attributes.position.needsUpdate = true;

    const tmjScale = 1 + 0.12 * Math.sin(timeSec * 5.0);
    if (geoms.rightCondyle) {
      const iA = 234 * 3;
      const iB = 172 * 3;
      geoms.rightCondyle.position.set(
        basePos[iA] * 0.45 + basePos[iB] * 0.55 + uAxis.x * 0.018,
        basePos[iA + 1] * 0.45 + basePos[iB + 1] * 0.55,
        basePos[iA + 2] * 0.45 + basePos[iB + 2] * 0.55 + wAxis.z * 0.018
      );
      geoms.rightCondyle.scale.setScalar(tmjScale);
    }
    if (geoms.leftCondyle) {
      const iA = 454 * 3;
      const iB = 397 * 3;
      geoms.leftCondyle.position.set(
        basePos[iA] * 0.45 + basePos[iB] * 0.55 - uAxis.x * 0.018,
        basePos[iA + 1] * 0.45 + basePos[iB + 1] * 0.55,
        basePos[iA + 2] * 0.45 + basePos[iB + 2] * 0.55 + wAxis.z * 0.018
      );
      geoms.leftCondyle.scale.setScalar(tmjScale);
    }
    if (geoms.chinMarker) {
      const iC = 152 * 3;
      geoms.chinMarker.position.set(
        basePos[iC] + wAxis.x * 0.018,
        basePos[iC + 1] + wAxis.y * 0.018,
        basePos[iC + 2] + wAxis.z * 0.018
      );
    }
  }
}
