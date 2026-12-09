'use client';

import * as THREE from 'three';
import {
  ARKIT_52_NAMES,
  OneEuroBlendshapeBank,
  OneEuroLandmarkBank,
} from '@/lib/OneEuroFilter';
import { clamp } from '@/lib/facialMath';
import { BASE_FACE_VERTICES, TOTAL_MEDIAPIPE_VERTICES } from '@/lib/face3d/faceTopologyModule';
import type { Point3D } from '@/types/diagnostic';

// Fast O(1) blendshape indices into OneEuroBlendshapeBank.values
export const BS_IDX: Record<string, number> = (() => {
  const m: Record<string, number> = {};
  ARKIT_52_NAMES.forEach((n, i) => {
    m[n] = i;
  });
  return m;
})();

export interface RigidMetricTransform {
  cx: number;
  cy: number;
  cz: number;
  aspect: number;
  effectiveZScale: number;
  uniformScale: number;
}

export interface RigidSkullBasis {
  uAxis: THREE.Vector3;
  vAxis: THREE.Vector3;
  wAxis: THREE.Vector3;
  templeMid: THREE.Vector3;
  headBasisMat3: THREE.Matrix3;
  headBasisQuat: THREE.Quaternion;
  biTemporalWidth: number;
  faceHeight: number;
}

export function createRigidSkullBasis(): RigidSkullBasis {
  return {
    uAxis: new THREE.Vector3(1, 0, 0),
    vAxis: new THREE.Vector3(0, 1, 0),
    wAxis: new THREE.Vector3(0, 0, 1),
    templeMid: new THREE.Vector3(0, 0, 0),
    headBasisMat3: new THREE.Matrix3().identity(),
    headBasisQuat: new THREE.Quaternion(),
    biTemporalWidth: 1.15,
    faceHeight: 1.45,
  };
}

// Rigid upper-skull landmarks for whole-frame teleport detection (bone-fixed, unaffected by talking/blinking)
const TELEPORT_CHECK_INDICES = [10, 33, 133, 168, 234, 263, 362, 454, 1, 2];

/**
 * Module 2 — Rock-Solid 1:1 Facial Tracking, Rigid Upper-Cranial Anchoring & Temporal Filtering.
 *
 * Eliminates ALL autonomous drifting, bouncing, scale-pumping, and shape-morphing bugs:
 *  1. Origin anchored strictly to bone-fixed upper-cranial landmarks (glabella 168 + 4 eye canthi 33,133,263,362)
 *     -> Opening mouth or smiling NEVER shifts the skull vertically (`0.0000 mm` bounce!).
 *  2. Scale computed strictly from 2D aspect-exact rigid inter-canthal width (`33 <-> 263` & `133 <-> 362`)
 *     with hysteresis stillness deadband (`0.8%`) -> Blinking or glancing NEVER pumps head scale!
 *  3. Responsive OneEuroFilter (`minCutoff=3.2, beta=0.45`) + micro-stillness deadband (`0.0014`)
 *     -> Zero drift when motionless + instant 1:1 lock when blinking, talking, or turning!
 *  4. Zero partial-vertex stale-pose pull-back (whole-frame teleport guard only!).
 */
export class FaceTrackingController {
  public readonly lmFilter: OneEuroLandmarkBank;
  public readonly bsFilter: OneEuroBlendshapeBank;

  private smoothedScale: number | null = null;
  private smoothedCanthalSpan: number | null = null;
  private lastValidRawPts: Point3D[] | null = null;
  private teleportHoldMs = 0;

  // Reusable scratch vectors (zero per-frame GC!)
  private readonly pForehead = new THREE.Vector3();
  private readonly pSubnasale = new THREE.Vector3();
  private readonly pChin = new THREE.Vector3();
  private readonly pRightTemple = new THREE.Vector3();
  private readonly pLeftTemple = new THREE.Vector3();
  private readonly pRightCanthus = new THREE.Vector3();
  private readonly pLeftCanthus = new THREE.Vector3();
  private readonly pNoseTip = new THREE.Vector3();
  private readonly tmpVec = new THREE.Vector3();
  private readonly tmpMat4 = new THREE.Matrix4();

  constructor() {
    this.lmFilter = new OneEuroLandmarkBank(TOTAL_MEDIAPIPE_VERTICES, 3.2, 0.45, 1.2, 0.0014);
    this.bsFilter = new OneEuroBlendshapeBank(2.4, 0.25, 1.0);
  }

  public reset(): void {
    this.lmFilter.reset();
    this.bsFilter.reset();
    this.smoothedScale = null;
    this.smoothedCanthalSpan = null;
    this.lastValidRawPts = null;
    this.teleportHoldMs = 0;
  }

  /**
   * Whole-frame MediaPipe glitch / teleport guard.
   * Only rejects catastrophic single-frame landmark collapse (e.g. sudden full-hand cover) without
   * ever partially mixing half-old and half-new vertices!
   */
  public guardWholeFrame(
    rawLandmarks: Point3D[],
    deltaSec: number,
    isLive: boolean
  ): { landmarks: Point3D[]; held: boolean } {
    if (!isLive || !this.lastValidRawPts || this.lastValidRawPts.length < BASE_FACE_VERTICES) {
      this.lastValidRawPts = rawLandmarks;
      this.teleportHoldMs = 0;
      return { landmarks: rawLandmarks, held: false };
    }

    if (deltaSec < 0.08) {
      let jumped = 0;
      for (let k = 0; k < TELEPORT_CHECK_INDICES.length; k++) {
        const idx = TELEPORT_CHECK_INDICES[k];
        const cur = rawLandmarks[idx];
        const prev = this.lastValidRawPts[idx];
        if (!cur || !prev) continue;
        const d = Math.hypot(cur.x - prev.x, cur.y - prev.y);
        if (d > 0.14) jumped++;
      }
      if (jumped >= 4 && this.teleportHoldMs < 180) {
        this.teleportHoldMs += deltaSec * 1000;
        return { landmarks: this.lastValidRawPts, held: true };
      }
    }

    this.lastValidRawPts = rawLandmarks;
    this.teleportHoldMs = 0;
    return { landmarks: rawLandmarks, held: false };
  }

  /**
   * Compute rock-solid bone-anchored metric transform (`cx, cy, cz, uniformScale`).
   * Strictly independent of chin `152` and blinking irises `468/473`!
   */
  public computeRigidMetricTransform(
    landmarks: Point3D[],
    videoAspect: number,
    zScale: number,
    yawDeg: number,
    deltaSec: number,
    immediate = false
  ): RigidMetricTransform {
    const aspect = videoAspect > 0.3 && videoAspect < 4 ? videoAspect : 16 / 9;

    const p168 = landmarks[168] || landmarks[6] || { x: 0.5, y: 0.42, z: -0.05 };
    const p33 = landmarks[33] || { x: 0.38, y: 0.43, z: -0.04 };
    const p133 = landmarks[133] || { x: 0.45, y: 0.43, z: -0.05 };
    const p362 = landmarks[362] || { x: 0.55, y: 0.43, z: -0.05 };
    const p263 = landmarks[263] || { x: 0.62, y: 0.43, z: -0.04 };

    // Rigid 2D aspect-exact inter-canthal span (pure bone-fixed skull width; ZERO iris blink jitter!)
    const outerSpan = Math.hypot((p263.x - p33.x) * aspect, p263.y - p33.y);
    const innerSpan = Math.hypot((p362.x - p133.x) * aspect, p362.y - p133.y);
    const rawEyeSpan = Math.max(0.04, outerSpan * 0.65 + innerSpan * 2.55 * 0.35);

    // Mild yaw cosine compensation keeps face size steady during 0°–35° turns
    const yawRad = (clamp(yawDeg, -36, 36) * Math.PI) / 180;
    const compensatedSpan = rawEyeSpan / Math.max(0.78, Math.cos(yawRad));

    if (immediate || this.smoothedCanthalSpan === null) {
      this.smoothedCanthalSpan = compensatedSpan;
    } else {
      const relSpanDelta = Math.abs(compensatedSpan - this.smoothedCanthalSpan) / Math.max(0.04, this.smoothedCanthalSpan);
      if (relSpanDelta > 0.008) {
        const spanAlpha = 1 - Math.exp(-6.5 * Math.min(deltaSec, 0.05));
        this.smoothedCanthalSpan += (compensatedSpan - this.smoothedCanthalSpan) * spanAlpha;
      }
    }

    const stableSpan = this.smoothedCanthalSpan;
    const targetScale = clamp(0.76 / Math.max(0.04, stableSpan), 1.35, 9.2);

    if (immediate || this.smoothedScale === null) {
      this.smoothedScale = targetScale;
    } else {
      const relScaleDelta = Math.abs(targetScale - this.smoothedScale) / Math.max(0.1, this.smoothedScale);
      // 0.8% hysteresis deadband eliminates micro-zoom pumping completely when sitting still!
      if (relScaleDelta > 0.008) {
        const scaleAlpha = 1 - Math.exp(-7.5 * Math.min(deltaSec, 0.05));
        this.smoothedScale += (targetScale - this.smoothedScale) * scaleAlpha;
      }
    }

    // Bone-fixed upper-cranial anchor (glabella 168 + 4 orbital canthi -> ZERO jaw/mouth bounce!)
    const cx = p168.x * 0.36 + (p33.x + p133.x + p362.x + p263.x) * 0.16;
    const cranialY = p168.y * 0.36 + (p33.y + p133.y + p362.y + p263.y) * 0.16;
    // Fixed optical framing offset strictly proportional to rigid eye span (NEVER uses chin 152!)
    const cy = cranialY + stableSpan * 0.30;
    const cz = p168.z * 0.40 + (p33.z + p133.z + p362.z + p263.z) * 0.15;

    return {
      cx,
      cy,
      cz,
      aspect,
      effectiveZScale: zScale,
      uniformScale: this.smoothedScale,
    };
  }

  /**
   * Project all 468 (or 478) landmarks 1:1 into mirrored 3D canvas space and apply
   * responsive zero-drift OneEuroFilter (`minCutoff=3.2, beta=0.45, deadband=0.0014`).
   */
  public projectAndFilterLandmarks(params: {
    sourceLandmarks: Point3D[];
    replayNextLandmarks: Point3D[] | null;
    replayLerp: number;
    capturedTexPts: Point3D[] | null;
    tf: RigidMetricTransform;
    cropU0: number;
    cropV0: number;
    cropSpanU: number;
    cropSpanV: number;
    deltaSec: number;
    immediate: boolean;
    outBasePos: Float32Array;
    outLiveUV: Float32Array;
    outDepthUV: Float32Array;
  }): void {
    const {
      sourceLandmarks,
      replayNextLandmarks,
      replayLerp,
      capturedTexPts,
      tf,
      cropU0,
      cropV0,
      cropSpanU,
      cropSpanV,
      deltaSec,
      immediate,
      outBasePos,
      outLiveUV,
      outDepthUV,
    } = params;

    const count = Math.min(TOTAL_MEDIAPIPE_VERTICES, sourceLandmarks.length);
    const uScale = tf.uniformScale;
    const zScale = tf.effectiveZScale;
    const aspect = tf.aspect;

    for (let i = 0; i < count; i++) {
      const pA = sourceLandmarks[i];
      if (!pA) continue;
      let px = pA.x;
      let py = pA.y;
      let pz = pA.z;

      if (replayNextLandmarks && replayNextLandmarks[i]) {
        const pB = replayNextLandmarks[i];
        px += (pB.x - px) * replayLerp;
        py += (pB.y - py) * replayLerp;
        pz += (pB.z - pz) * replayLerp;
      }

      if (i < BASE_FACE_VERTICES) {
        const uRaw = clamp(capturedTexPts ? capturedTexPts[i].x : px, 0.002, 0.998);
        const yRaw = clamp(capturedTexPts ? capturedTexPts[i].y : py, 0.002, 0.998);
        outLiveUV[i * 2] = uRaw;
        outLiveUV[i * 2 + 1] = clamp(1.0 - yRaw, 0.002, 0.998);
        outDepthUV[i * 2] = clamp((uRaw - cropU0) / cropSpanU, 0.01, 0.99);
        outDepthUV[i * 2 + 1] = clamp(1.0 - (yRaw - cropV0) / cropSpanV, 0.01, 0.99);
      }

      // Exact aspect-ratio-preserving mirrored 3D projection (matches left-hand mirrored webcam 1:1!)
      const tx = -(px - tf.cx) * aspect * uScale;
      const ty = -(py - tf.cy) * uScale;
      const tz = -(pz - tf.cz) * aspect * zScale * uScale;

      const idx3 = i * 3;
      if (immediate) {
        this.lmFilter.values[idx3] = tx;
        this.lmFilter.values[idx3 + 1] = ty;
        this.lmFilter.values[idx3 + 2] = tz;
        outBasePos[idx3] = tx;
        outBasePos[idx3 + 1] = ty;
        outBasePos[idx3 + 2] = tz;
      } else {
        this.lmFilter.filterVertex(i, tx, ty, tz, deltaSec, 0);
        outBasePos[idx3] = this.lmFilter.values[idx3];
        outBasePos[idx3 + 1] = this.lmFilter.values[idx3 + 1];
        outBasePos[idx3 + 2] = this.lmFilter.values[idx3 + 2];
      }
    }

    if (!this.lmFilter.isInitialized) {
      this.lmFilter.markInitialized();
    }
  }

  /**
   * Compute exact orthonormal skull basis `[uAxis, vAxis, wAxis]` strictly from rigid
   * upper-skull anchors (temples `234/454`, outer canthi `33/263`, forehead `10`, subnasale `2`)
   * so jaw movement NEVER tilts ears, eyeballs, or head orientation!
   */
  public computeRigidSkullBasis(basePos: Float32Array, out: RigidSkullBasis): void {
    this.pForehead.set(basePos[10 * 3], basePos[10 * 3 + 1], basePos[10 * 3 + 2]);
    this.pSubnasale.set(basePos[2 * 3], basePos[2 * 3 + 1], basePos[2 * 3 + 2]);
    this.pChin.set(basePos[152 * 3], basePos[152 * 3 + 1], basePos[152 * 3 + 2]);
    this.pRightTemple.set(basePos[234 * 3], basePos[234 * 3 + 1], basePos[234 * 3 + 2]);
    this.pLeftTemple.set(basePos[454 * 3], basePos[454 * 3 + 1], basePos[454 * 3 + 2]);
    this.pRightCanthus.set(basePos[33 * 3], basePos[33 * 3 + 1], basePos[33 * 3 + 2]);
    this.pLeftCanthus.set(basePos[263 * 3], basePos[263 * 3 + 1], basePos[263 * 3 + 2]);
    this.pNoseTip.set(basePos[1 * 3], basePos[1 * 3 + 1], basePos[1 * 3 + 2]);

    out.templeMid.addVectors(this.pLeftTemple, this.pRightTemple).multiplyScalar(0.5);

    // Bi-temporal width & blend of temple + orbital axes for jitter-free lateral U axis
    out.uAxis.subVectors(this.pRightTemple, this.pLeftTemple);
    out.biTemporalWidth = out.uAxis.length() || 1.15;
    out.uAxis.normalize();

    this.tmpVec.subVectors(this.pRightCanthus, this.pLeftCanthus).normalize();
    out.uAxis.multiplyScalar(0.55).addScaledVector(this.tmpVec, 0.45).normalize();

    // Rigid vertical V axis: forehead (10) -> subnasale (2) (NEVER wobbles when jaw opens!)
    out.vAxis.subVectors(this.pForehead, this.pSubnasale);
    if (out.vAxis.lengthSq() < 1e-4) {
      out.vAxis.set(0, 1, 0);
    } else {
      out.vAxis.normalize();
    }

    out.faceHeight = this.pForehead.distanceTo(this.pChin) || 1.45;

    // Outward forward W axis guaranteed pointing toward nose tip
    out.wAxis.crossVectors(out.uAxis, out.vAxis).normalize();
    this.tmpVec.subVectors(this.pNoseTip, out.templeMid);
    if (out.wAxis.dot(this.tmpVec) < 0) out.wAxis.negate();

    // Re-orthogonalize V = W x U so [U, V, W] is strictly orthonormal right-handed
    out.vAxis.crossVectors(out.wAxis, out.uAxis).normalize();
    this.tmpVec.subVectors(this.pForehead, this.pSubnasale);
    if (out.vAxis.dot(this.tmpVec) < 0) out.vAxis.negate();

    out.headBasisMat3.set(
      out.uAxis.x, out.vAxis.x, out.wAxis.x,
      out.uAxis.y, out.vAxis.y, out.wAxis.y,
      out.uAxis.z, out.vAxis.z, out.wAxis.z
    );
    this.tmpMat4.makeBasis(out.uAxis, out.vAxis, out.wAxis);
    out.headBasisQuat.setFromRotationMatrix(this.tmpMat4);
  }
}
