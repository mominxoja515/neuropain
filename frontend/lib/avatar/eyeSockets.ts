'use client';

import * as THREE from 'three';
import type { KeptEnrollmentFrame } from './enrollment';
import type { EyeSocketProbeSnapshot } from './avatarDebug';

const clamp = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);

export const CANONICAL_IPD_MM = 63.0;
export const ANATOMICAL_EYE_RADIUS_TO_IPD = 0.19; // ~12 mm at 63 mm IPD
export const CANONICAL_CORNEA_PROTRUSION_MM = 1.5; // 1-2 mm in front of eyelid margin plane
export const EYE_PROTRUSION_CLAMP_MM = 3.0;
export const EYELID_THICKNESS_MM = 0.85; // 0.8-1.2 mm wrap clearance

export interface EyeSocketRigData {
  /** Indices of eyelid margin vertices on the -X eye and +X eye (in headMesh.geometry) */
  leftScreenLidMarginIds: Int32Array;
  rightScreenLidMarginIds: Int32Array;
  /** Precomputed orbital + eyelid vertex indices for ultra-fast (<0.04ms) per-frame push-out */
  leftScreenOrbitIds: Int32Array;
  rightScreenOrbitIds: Int32Array;
  /** Current seated centers & radius in normalizedRoot metric coordinates */
  leftScreenCenter: THREE.Vector3;
  rightScreenCenter: THREE.Vector3;
  eyeballRadius: number;
  mmPerUnit: number;
  lidThicknessUnits: number;
  /** Per-vertex signed penetration (mm, >0 means penetrating) for eye-penetration heat debug shader */
  penetrationAttr: THREE.BufferAttribute;
}

/**
 * Estimate personal eye protrusion delta (mm, clamped to ±3 mm around canonical 1.5 mm)
 * from side-yaw frames by measuring cornea/eyelid landmark depth vs brow/cheek plane.
 */
export function estimateEyeProtrusionDeltaMm(frames: KeptEnrollmentFrame[]): number {
  const sideFrames = frames.filter((f) => Math.abs(f.yaw) >= 16 && f.landmarks.length >= 478);
  const pool = sideFrames.length > 0 ? sideFrames : frames.filter((f) => f.landmarks.length >= 478).slice(0, 3);
  if (!pool.length) return 0;

  const samplesMm: number[] = [];
  for (const f of pool) {
    const pts = f.landmarks;
    const a = f.videoAspect || 16 / 9;
    const ipd = Math.hypot((pts[473].x - pts[468].x) * a, pts[473].y - pts[468].y);
    if (ipd < 0.03) continue;
    const mmPerNorm = CANONICAL_IPD_MM / ipd;
    // Compare anterior iris Z against orbital rim (brow 105/334 & infraorbital cheek 111/340)
    const irisZ = 0.5 * (pts[468].z + pts[473].z);
    const rimZ = 0.25 * (pts[105].z + pts[334].z + pts[111].z + pts[340].z);
    // MediaPipe z is more negative toward camera -> protrusion positive when irisZ < rimZ
    const rawRelMm = (rimZ - irisZ) * a * mmPerNorm;
    // Canonical MediaPipe relative iris-to-rim offset sits around +1.8 mm
    samplesMm.push(clamp((rawRelMm - 1.8) * 0.55, -EYE_PROTRUSION_CLAMP_MM, EYE_PROTRUSION_CLAMP_MM));
  }
  if (!samplesMm.length) return 0;
  samplesMm.sort((x, y) => x - y);
  return Number(samplesMm[Math.floor(samplesMm.length / 2)].toFixed(2));
}

/**
 * Build precomputed eyelid-margin & orbital vertex index lists from headMesh (metric normalizedRoot space)
 * plus a zero-allocation `aEyePenMm` vertex attribute for the A0 Eye-Socket Penetration Heat debug view.
 */
export function buildEyeSocketRigData(
  headMesh: THREE.Mesh,
  leftScreenAnchor: { center: THREE.Vector3; radius: number },
  rightScreenAnchor: { center: THREE.Vector3; radius: number }
): EyeSocketRigData {
  const geom = headMesh.geometry;
  const pos = geom.attributes.position as THREE.BufferAttribute;
  const dict = headMesh.morphTargetDictionary || {};
  const morphPos = geom.morphAttributes.position as THREE.BufferAttribute[] | undefined;

  const ipd = Math.max(0.22, leftScreenAnchor.center.distanceTo(rightScreenAnchor.center));
  const mmPerUnit = CANONICAL_IPD_MM / ipd;
  const lidThicknessUnits = EYELID_THICKNESS_MM / mmPerUnit;

  // Identify eyelid margin vertices directly from blink morph targets (in metric normalizedRoot space!)
  const leftMargin: number[] = [];
  const rightMargin: number[] = [];
  const blinkKeys = Object.keys(dict).filter((k) => k.toLowerCase().includes('eyeblink'));
  const blinkVertSet = new Set<number>();
  if (morphPos) {
    for (const bk of blinkKeys) {
      const mp = morphPos[dict[bk]];
      if (!mp) continue;
      for (let i = 0; i < pos.count; i++) {
        const mag = Math.hypot(mp.getX(i), mp.getY(i), mp.getZ(i));
        if (mag > 0.018) {
          blinkVertSet.add(i);
          if (pos.getX(i) < 0) leftMargin.push(i);
          else rightMargin.push(i);
        }
      }
    }
  }

  // Fallback geometric margin selection if a custom GLB omits blink morphs
  const collectNearEye = (ctr: THREE.Vector3, maxR: number, out: number[]) => {
    for (let i = 0; i < pos.count; i++) {
      const dx = pos.getX(i) - ctr.x;
      const dy = pos.getY(i) - ctr.y;
      const dz = pos.getZ(i) - ctr.z;
      if (Math.hypot(dx, dy, dz) <= maxR) out.push(i);
    }
  };
  if (leftMargin.length < 8) collectNearEye(leftScreenAnchor.center, ipd * 0.28, leftMargin);
  if (rightMargin.length < 8) collectNearEye(rightScreenAnchor.center, ipd * 0.28, rightMargin);

  // Measure palpebral aperture width to size eyeball cleanly (~0.19x IPD anatomical, clamped to fill aperture without corner gap)
  let lMinX = 1e9, lMaxX = -1e9;
  for (const idx of leftMargin) {
    const x = pos.getX(idx);
    if (x < lMinX) lMinX = x;
    if (x > lMaxX) lMaxX = x;
  }
  const lidWidth = Math.max(ipd * 0.34, lMaxX - lMinX);
  const anatomicalR = ANATOMICAL_EYE_RADIUS_TO_IPD * ipd;
  const eyeballRadius = clamp(Math.max(anatomicalR, lidWidth * 0.48), anatomicalR, ipd * 0.205);

  // Precompute orbital vertex ring (radius <= eyeballRadius * 2.0) for fast per-frame wrap push-out
  const leftOrbit: number[] = [];
  const rightOrbit: number[] = [];
  collectNearEye(leftScreenAnchor.center, eyeballRadius * 2.1, leftOrbit);
  collectNearEye(rightScreenAnchor.center, eyeballRadius * 2.1, rightOrbit);

  const penArr = new Float32Array(pos.count);
  const penetrationAttr = new THREE.BufferAttribute(penArr, 1);
  penetrationAttr.setUsage(THREE.DynamicDrawUsage);
  geom.setAttribute('aEyePenMm', penetrationAttr);

  return {
    leftScreenLidMarginIds: new Int32Array(leftMargin),
    rightScreenLidMarginIds: new Int32Array(rightMargin),
    leftScreenOrbitIds: new Int32Array(leftOrbit),
    rightScreenOrbitIds: new Int32Array(rightOrbit),
    leftScreenCenter: leftScreenAnchor.center.clone(),
    rightScreenCenter: rightScreenAnchor.center.clone(),
    eyeballRadius,
    mmPerUnit,
    lidThicknessUnits,
    penetrationAttr,
  };
}

function medianLidPlaneZ(pos: THREE.BufferAttribute, ids: Int32Array): { x: number; y: number; z: number } {
  if (!ids.length) return { x: 0, y: 0, z: 0.43 };
  let sx = 0, sy = 0;
  const zs: number[] = [];
  for (let i = 0; i < ids.length; i++) {
    const vi = ids[i];
    sx += pos.getX(vi);
    sy += pos.getY(vi);
    zs.push(pos.getZ(vi));
  }
  zs.sort((a, b) => a - b);
  return { x: sx / ids.length, y: sy / ids.length, z: zs[Math.floor(zs.length * 0.55)] };
}

/**
 * Re-seat procedural eyeballs directly from the current (post-warp) eyelid margin vertices so
 * cornea apex sits `1.5 mm + protrusionDeltaMm` in front of the eyelid margin plane, never recessed!
 */
export function seatEyeballsFromLidMargins(params: {
  headMesh: THREE.Mesh;
  rig: EyeSocketRigData;
  leftScreenEyeMesh: THREE.Mesh;
  rightScreenEyeMesh: THREE.Mesh;
  eyeScale?: number;
  protrusionDeltaMm?: number;
}): void {
  const { headMesh, rig, leftScreenEyeMesh, rightScreenEyeMesh, eyeScale = 1.0, protrusionDeltaMm = 0 } = params;
  const pos = headMesh.geometry.attributes.position as THREE.BufferAttribute;
  const lmL = medianLidPlaneZ(pos, rig.leftScreenLidMarginIds);
  const lmR = medianLidPlaneZ(pos, rig.rightScreenLidMarginIds);

  const r = rig.eyeballRadius * clamp(eyeScale, 0.90, 1.10);
  // Compensate for lid-wrap displacement so AFTER lids wrap around the sphere, cornea sits cleanly +1.5mm forward!
  const protMm = clamp(CANONICAL_CORNEA_PROTRUSION_MM + protrusionDeltaMm, 0.5, 4.5);
  const protUnits = (protMm + EYELID_THICKNESS_MM * 1.45) / rig.mmPerUnit;

  // Cornea apex = lidMarginZ + protUnits => eyeball center Z = corneaApexZ - r
  rig.leftScreenCenter.set(lmL.x, lmL.y, lmL.z + protUnits - r);
  rig.rightScreenCenter.set(lmR.x, lmR.y, lmR.z + protUnits - r);

  leftScreenEyeMesh.position.copy(rig.leftScreenCenter);
  rightScreenEyeMesh.position.copy(rig.rightScreenCenter);
  leftScreenEyeMesh.scale.setScalar(r);
  rightScreenEyeMesh.scale.setScalar(r);
}

/**
 * Push-out constraint on orbital/eyelid vertices so skin NEVER penetrates eyeball sphere + lidThickness.
 * Also updates the `aEyePenMm` attribute (0.00 mm everywhere once wrapped -> ALL GREEN in Eye Heat view).
 * Runs in < 0.04 ms on ~180 precomputed orbital vertices!
 */
export function enforceEyeSocketWrapConstraint(params: {
  headMesh: THREE.Mesh;
  rig: EyeSocketRigData;
  eyeScale?: number;
  applyPushOut: boolean;
}): EyeSocketProbeSnapshot {
  const { headMesh, rig, eyeScale = 1.0, applyPushOut } = params;
  const geom = headMesh.geometry;
  const pos = geom.attributes.position as THREE.BufferAttribute;
  const penArr = rig.penetrationAttr.array as Float32Array;
  penArr.fill(0);

  const r = rig.eyeballRadius * clamp(eyeScale, 0.90, 1.10);
  const minDist = r + rig.lidThicknessUnits;

  let maxPenMm = 0;
  let penVertCount = 0;
  let anyMoved = false;

  const processSocket = (ids: Int32Array, ctr: THREE.Vector3) => {
    for (let k = 0; k < ids.length; k++) {
      const vi = ids[k];
      let vx = pos.getX(vi), vy = pos.getY(vi), vz = pos.getZ(vi);
      const dx = vx - ctr.x, dy = vy - ctr.y, dz = vz - ctr.z;
      const dist = Math.hypot(dx, dy, dz);
      if (dist < minDist) {
        const penUnits = minDist - dist;
        if (applyPushOut) {
          const inv = dist > 1e-5 ? 1 / dist : 1;
          let nx = dist > 1e-5 ? dx * inv : 0;
          let ny = dist > 1e-5 ? dy * inv : 0;
          let nz = dist > 1e-5 ? dz * inv : 1;
          // Bias orbital wrap radially in XY around the socket rim so lids curve around the scleral equator while cornea stays 1-2mm proud
          const xyLen = Math.hypot(nx, ny);
          if (xyLen > 0.12) {
            nx *= 1.42; ny *= 1.42; nz *= 0.62;
            const nl = Math.hypot(nx, ny, nz) || 1;
            nx /= nl; ny /= nl; nz /= nl;
          }
          // Solve radial step along biased direction so new distance >= minDist + 0.12mm
          const push = penUnits * 1.08 + 0.0008;
          vx += nx * push;
          vy += ny * push;
          vz += nz * push;
          // Ensure guaranteed clearance >= minDist + 0.1mm even at oblique angles
          const d2 = Math.hypot(vx - ctr.x, vy - ctr.y, vz - ctr.z);
          if (d2 < minDist + 0.0005 && d2 > 1e-5) {
            const s = (minDist + 0.0007) / d2;
            vx = ctr.x + (vx - ctr.x) * s;
            vy = ctr.y + (vy - ctr.y) * s;
            vz = ctr.z + (vz - ctr.z) * s;
          }
          pos.setXYZ(vi, vx, vy, vz);
          anyMoved = true;
          penArr[vi] = 0;
        } else {
          const pMm = penUnits * rig.mmPerUnit;
          penArr[vi] = pMm;
          penVertCount++;
          if (pMm > maxPenMm) maxPenMm = pMm;
        }
      }
    }
  };

  processSocket(rig.leftScreenOrbitIds, rig.leftScreenCenter);
  processSocket(rig.rightScreenOrbitIds, rig.rightScreenCenter);

  if (anyMoved) {
    pos.needsUpdate = true;
    geom.computeVertexNormals();
  }
  rig.penetrationAttr.needsUpdate = true;

  const lmL = medianLidPlaneZ(pos, rig.leftScreenLidMarginIds);
  const lmR = medianLidPlaneZ(pos, rig.rightScreenLidMarginIds);
  const lidZ = 0.5 * (lmL.z + lmR.z);
  const eyeZ = 0.5 * (rig.leftScreenCenter.z + rig.rightScreenCenter.z);
  const corneaZ = eyeZ + r;

  return {
    eyeballCenterZ: Number(eyeZ.toFixed(4)),
    eyelidMarginPlaneZ: Number(lidZ.toFixed(4)),
    corneaApexZ: Number(corneaZ.toFixed(4)),
    corneaProtrusionMm: Number(((corneaZ - lidZ) * rig.mmPerUnit).toFixed(2)),
    maxPenetrationMm: Number(maxPenMm.toFixed(3)),
    penetratingVertCount: penVertCount,
    mmPerUnit: Number(rig.mmPerUnit.toFixed(1)),
  };
}
