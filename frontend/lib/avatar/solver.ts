'use client';

import * as THREE from 'three';
import { ARKIT_52_NAMES, OneEuroFilter } from '../OneEuroFilter.ts';
import { MIRROR_PREVIEW, type Vec3Like } from './coords.ts';

const clamp = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);

export const SOLVER_BUDGET_MS = 1.5;
const SOLVER_MAX_ITERS = 4;
const SOLVER_PRIOR_LAMBDA = 0.00035;
const IDX_JAW_OPEN = ARKIT_52_NAMES.indexOf('jawOpen');
const IDX_SMILE_L = ARKIT_52_NAMES.indexOf('mouthSmileLeft');
const IDX_SMILE_R = ARKIT_52_NAMES.indexOf('mouthSmileRight');

interface BoundLandmarkSpec { lmIdx: number; side: -1 | 0 | 1; region: 'brow' | 'eye' | 'nose' | 'mouth' | 'jaw' | 'cheek'; anchorMorph: string; axisPick: 'maxMag' | 'minY' | 'maxY' | 'sideLeft' | 'sideRight'; }

const SOLVER_LANDMARKS: readonly BoundLandmarkSpec[] = [
  { lmIdx: 70, side: -1, region: 'brow', anchorMorph: 'browOuterUpRight', axisPick: 'maxMag' },
  { lmIdx: 300, side: 1, region: 'brow', anchorMorph: 'browOuterUpLeft', axisPick: 'maxMag' },
  { lmIdx: 105, side: -1, region: 'brow', anchorMorph: 'browDownRight', axisPick: 'maxMag' },
  { lmIdx: 334, side: 1, region: 'brow', anchorMorph: 'browDownLeft', axisPick: 'maxMag' },
  { lmIdx: 107, side: -1, region: 'brow', anchorMorph: 'browInnerUp', axisPick: 'sideRight' },
  { lmIdx: 336, side: 1, region: 'brow', anchorMorph: 'browInnerUp', axisPick: 'sideLeft' },
  { lmIdx: 159, side: -1, region: 'eye', anchorMorph: 'eyeBlinkRight', axisPick: 'maxMag' },
  { lmIdx: 386, side: 1, region: 'eye', anchorMorph: 'eyeBlinkLeft', axisPick: 'maxMag' },
  { lmIdx: 145, side: -1, region: 'eye', anchorMorph: 'eyeSquintRight', axisPick: 'maxMag' },
  { lmIdx: 374, side: 1, region: 'eye', anchorMorph: 'eyeSquintLeft', axisPick: 'maxMag' },
  { lmIdx: 98, side: -1, region: 'nose', anchorMorph: 'noseSneerRight', axisPick: 'maxMag' },
  { lmIdx: 327, side: 1, region: 'nose', anchorMorph: 'noseSneerLeft', axisPick: 'maxMag' },
  { lmIdx: 61, side: -1, region: 'mouth', anchorMorph: 'mouthSmileRight', axisPick: 'maxMag' },
  { lmIdx: 291, side: 1, region: 'mouth', anchorMorph: 'mouthSmileLeft', axisPick: 'maxMag' },
  { lmIdx: 37, side: -1, region: 'mouth', anchorMorph: 'mouthUpperUpRight', axisPick: 'maxMag' },
  { lmIdx: 267, side: 1, region: 'mouth', anchorMorph: 'mouthUpperUpLeft', axisPick: 'maxMag' },
  { lmIdx: 13, side: 0, region: 'mouth', anchorMorph: 'mouthFunnel', axisPick: 'maxY' },
  { lmIdx: 14, side: 0, region: 'mouth', anchorMorph: 'mouthLowerDownLeft', axisPick: 'maxMag' },
  { lmIdx: 84, side: -1, region: 'mouth', anchorMorph: 'mouthLowerDownRight', axisPick: 'maxMag' },
  { lmIdx: 17, side: 0, region: 'mouth', anchorMorph: 'mouthPucker', axisPick: 'minY' },
  { lmIdx: 152, side: 0, region: 'jaw', anchorMorph: 'jawOpen', axisPick: 'minY' },
  { lmIdx: 205, side: -1, region: 'cheek', anchorMorph: 'cheekPuff', axisPick: 'sideRight' },
  { lmIdx: 425, side: 1, region: 'cheek', anchorMorph: 'cheekPuff', axisPick: 'sideLeft' },
  { lmIdx: 50, side: -1, region: 'cheek', anchorMorph: 'cheekSquintRight', axisPick: 'maxMag' },
  { lmIdx: 280, side: 1, region: 'cheek', anchorMorph: 'cheekSquintLeft', axisPick: 'maxMag' },
];

export interface BlendshapeSolverResult { weights: Float32Array; rawLandmarkErrMm: number; solvedLandmarkErrMm: number; solverMs: number; budgetSkipped: boolean; }

export class LandmarkBlendshapeSolver {
  public readonly boundVertIndices: Int32Array;
  private readonly activeMorphs: Int16Array;
  private readonly jacStart: Int32Array;
  private readonly jacEnd: Int32Array;
  private readonly jacSlot: Int16Array;
  private readonly jacX: Float32Array;
  private readonly jacY: Float32Array;
  private readonly jacZ: Float32Array;
  private readonly mmPerUnit: number;
  private readonly meshIpdUnits: number;
  private readonly mirrorPreview: boolean;
  private readonly wMp = new Float32Array(ARKIT_52_NAMES.length);
  private readonly wSolved = new Float32Array(ARKIT_52_NAMES.length);
  private readonly wOut = new Float32Array(ARKIT_52_NAMES.length);
  private readonly targetDx = new Float32Array(SOLVER_LANDMARKS.length);
  private readonly targetDy = new Float32Array(SOLVER_LANDMARKS.length);
  private readonly targetDz = new Float32Array(SOLVER_LANDMARKS.length);
  private readonly resX = new Float32Array(SOLVER_LANDMARKS.length);
  private readonly resY = new Float32Array(SOLVER_LANDMARKS.length);
  private readonly resZ = new Float32Array(SOLVER_LANDMARKS.length);
  private readonly conf = new Float32Array(SOLVER_LANDMARKS.length);
  private readonly neutralRel = new Float32Array(SOLVER_LANDMARKS.length * 3);
  private hasNeutralRel = false;
  private neutralFrames = 0;
  private readonly filters: OneEuroFilter[];

  constructor(headMesh: THREE.Mesh, arkitToMorphIdx: Int16Array, mmPerUnit = 166.1, mirrorPreview = MIRROR_PREVIEW) {
    this.mmPerUnit = mmPerUnit;
    this.meshIpdUnits = 63.0 / Math.max(40, mmPerUnit);
    this.mirrorPreview = mirrorPreview;
    this.boundVertIndices = new Int32Array(SOLVER_LANDMARKS.length).fill(-1);
    this.filters = ARKIT_52_NAMES.map(() => new OneEuroFilter(1.6, 0.08, 1.0));

    const pos = headMesh.geometry.attributes.position as THREE.BufferAttribute;
    const morphPos = headMesh.geometry.morphAttributes.position as THREE.BufferAttribute[] | undefined;
    const nameToArkit = new Map<string, number>();
    ARKIT_52_NAMES.forEach((n, i) => nameToArkit.set(n, i));

    for (let k = 0; k < SOLVER_LANDMARKS.length; k++) {
      const spec = SOLVER_LANDMARKS[k];
      const ai = nameToArkit.get(spec.anchorMorph) ?? -1;
      const mi = ai >= 0 ? arkitToMorphIdx[ai] : -1;
      const mp = morphPos && mi >= 0 ? morphPos[mi] : null;
      if (!mp) continue;
      const wantSign = spec.side === 0 ? 0 : mirrorPreview ? -spec.side : spec.side;
      let bestVi = -1, bestScore = -1e9;
      for (let i = 0; i < pos.count; i++) {
        const mag = Math.hypot(mp.getX(i), mp.getY(i), mp.getZ(i));
        if (mag < 0.008) continue;
        const vx = pos.getX(i), vy = pos.getY(i);
        if (spec.axisPick === 'sideLeft' && (mirrorPreview ? vx > -0.04 : vx < 0.04)) continue;
        if (spec.axisPick === 'sideRight' && (mirrorPreview ? vx < 0.04 : vx > -0.04)) continue;
        if (wantSign < 0 && vx > 0.02) continue;
        if (wantSign > 0 && vx < -0.02) continue;
        const score = spec.axisPick === 'minY' ? mag - vy * 0.25 : spec.axisPick === 'maxY' ? mag + vy * 0.25 : mag;
        if (score > bestScore) { bestScore = score; bestVi = i; }
      }
      this.boundVertIndices[k] = bestVi;
    }

    // Pack sparse Jacobian into cache-friendly flat typed arrays (zero object-chase overhead -> ~0.05 ms/frame!)
    const active: number[] = [], starts: number[] = [], ends: number[] = [];
    const slots: number[] = [], jxs: number[] = [], jys: number[] = [], jzs: number[] = [];
    if (morphPos) {
      for (let m = 0; m < ARKIT_52_NAMES.length; m++) {
        const nm = ARKIT_52_NAMES[m];
        if (nm.startsWith('eyeLook') || nm === 'tongueOut') continue;
        const mi = arkitToMorphIdx[m];
        const mp = mi >= 0 ? morphPos[mi] : null;
        if (!mp) continue;
        const st = slots.length;
        for (let k = 0; k < SOLVER_LANDMARKS.length; k++) {
          const vi = this.boundVertIndices[k];
          if (vi < 0) continue;
          const jx = mp.getX(vi), jy = mp.getY(vi), jz = mp.getZ(vi);
          if (jx * jx + jy * jy + jz * jz > 4e-6) { slots.push(k); jxs.push(jx); jys.push(jy); jzs.push(jz); }
        }
        if (slots.length > st) { active.push(m); starts.push(st); ends.push(slots.length); }
      }
    }
    this.activeMorphs = new Int16Array(active);
    this.jacStart = new Int32Array(starts);
    this.jacEnd = new Int32Array(ends);
    this.jacSlot = new Int16Array(slots);
    this.jacX = new Float32Array(jxs);
    this.jacY = new Float32Array(jys);
    this.jacZ = new Float32Array(jzs);
  }

  public resetNeutral(): void { this.hasNeutralRel = false; this.neutralFrames = 0; this.neutralRel.fill(0); }

  public solveFromTargetDeltas(
    mpWeights: ArrayLike<number>, targetDeltasX: Float32Array, targetDeltasY: Float32Array,
    targetDeltasZ: Float32Array, confidences: Float32Array, deltaSec = 1 / 60,
    applySmoothing = true, budgetMs = SOLVER_BUDGET_MS
  ): BlendshapeSolverResult {
    const t0 = performance.now();
    const M = ARKIT_52_NAMES.length, K = SOLVER_LANDMARKS.length, A = this.activeMorphs.length;
    const { wMp, wSolved, wOut, resX, resY, resZ, jacStart, jacEnd, jacSlot, jacX, jacY, jacZ, activeMorphs } = this;
    for (let m = 0; m < M; m++) { const v = clamp(mpWeights[m] ?? 0, 0, 1); wMp[m] = v; wSolved[m] = v; }
    for (let k = 0; k < K; k++) { resX[k] = -targetDeltasX[k]; resY[k] = -targetDeltasY[k]; resZ[k] = -targetDeltasZ[k]; }
    for (let a = 0; a < A; a++) {
      const wm = wSolved[activeMorphs[a]];
      if (wm <= 1e-5) continue;
      for (let e = jacStart[a], end = jacEnd[a]; e < end; e++) {
        const s = jacSlot[e];
        resX[s] += wm * jacX[e]; resY[s] += wm * jacY[e]; resZ[s] += wm * jacZ[e];
      }
    }
    let sq0 = 0, ws0 = 0;
    for (let k = 0; k < K; k++) {
      const c = confidences[k];
      if (c > 0.01 && this.boundVertIndices[k] >= 0) { sq0 += c * (resX[k] * resX[k] + resY[k] * resY[k] + resZ[k] * resZ[k]); ws0 += c; }
    }
    const rawLandmarkErrMm = ws0 > 0 ? Math.sqrt(sq0 / ws0) * this.mmPerUnit : 0;
    let budgetSkipped = false;
    const deadline = t0 + budgetMs * 0.72;
    for (let iter = 0; iter < SOLVER_MAX_ITERS; iter++) {
      if (performance.now() > deadline) { budgetSkipped = iter === 0; break; }
      for (let a = 0; a < A; a++) {
        const m = activeMorphs[a], st = jacStart[a], end = jacEnd[a];
        let grad = SOLVER_PRIOR_LAMBDA * (wSolved[m] - wMp[m]), denom = SOLVER_PRIOR_LAMBDA;
        for (let e = st; e < end; e++) {
          const s = jacSlot[e], c = confidences[s];
          if (c <= 0.01) continue;
          const jx = jacX[e], jy = jacY[e], jz = jacZ[e];
          grad += c * (jx * resX[s] + jy * resY[s] + jz * resZ[s]);
          denom += c * (jx * jx + jy * jy + jz * jz);
        }
        const nextW = clamp(wSolved[m] - grad / denom, 0, 1), dw = nextW - wSolved[m];
        if (dw > 1e-4 || dw < -1e-4) {
          wSolved[m] = nextW;
          for (let e = st; e < end; e++) {
            const s = jacSlot[e];
            resX[s] += dw * jacX[e]; resY[s] += dw * jacY[e]; resZ[s] += dw * jacZ[e];
          }
        }
      }
    }
    let sq1 = 0;
    for (let k = 0; k < K; k++) {
      const c = confidences[k];
      if (c > 0.01 && this.boundVertIndices[k] >= 0) sq1 += c * (resX[k] * resX[k] + resY[k] * resY[k] + resZ[k] * resZ[k]);
    }
    const solvedLandmarkErrMm = ws0 > 0 ? Math.sqrt(sq1 / ws0) * this.mmPerUnit : 0;
    for (let m = 0; m < M; m++) wOut[m] = applySmoothing ? clamp(this.filters[m].filter(wSolved[m], deltaSec), 0, 1) : wSolved[m];
    return { weights: wOut, rawLandmarkErrMm, solvedLandmarkErrMm, solverMs: performance.now() - t0, budgetSkipped };
  }

  public solveLiveFrame(params: {
    mpWeights: ArrayLike<number>; landmarks: ArrayLike<Vec3Like> | null;
    videoAspect: number; yawDeg: number; deltaSec: number; occluded?: boolean;
  }): BlendshapeSolverResult {
    const { mpWeights, landmarks, videoAspect, yawDeg, deltaSec, occluded = false } = params;
    const absYaw = Math.abs(yawDeg);
    if (!landmarks || landmarks.length < 468 || occluded || absYaw > 40) {
      for (let m = 0; m < ARKIT_52_NAMES.length; m++) this.wOut[m] = clamp(this.filters[m].filter(clamp(mpWeights[m] ?? 0, 0, 1), deltaSec), 0, 1);
      return { weights: this.wOut, rawLandmarkErrMm: 0, solvedLandmarkErrMm: 0, solverMs: 0, budgetSkipped: false };
    }
    const aspect = videoAspect > 0.3 && videoAspect < 4 ? videoAspect : 16 / 9;
    const p33 = landmarks[33], p263 = landmarks[263], p168 = landmarks[168];
    const ex = (p263.x - p33.x) * aspect, ey = p263.y - p33.y;
    const ipdImg = Math.max(0.03, Math.hypot(ex, ey));
    const cosR = ex / ipdImg, sinR = ey / ipdImg, scaleToMesh = (this.meshIpdUnits * 1.48) / ipdImg;
    const sX = this.mirrorPreview ? -1 : 1;

    const isCalm = absYaw < 14 && (mpWeights[IDX_JAW_OPEN] ?? 0) < 0.08 && 0.5 * ((mpWeights[IDX_SMILE_L] ?? 0) + (mpWeights[IDX_SMILE_R] ?? 0)) < 0.14;
    if (isCalm && this.neutralFrames < 90) {
      this.neutralFrames++;
      const a = this.neutralFrames <= 10 ? 0.35 : 0.04;
      for (let k = 0; k < SOLVER_LANDMARKS.length; k++) {
        const pt = landmarks[SOLVER_LANDMARKS[k].lmIdx], o = k * 3;
        const dx0 = (pt.x - p168.x) * aspect, dy0 = pt.y - p168.y;
        const rx = (dx0 * cosR + dy0 * sinR) * scaleToMesh * sX, ry = -(-dx0 * sinR + dy0 * cosR) * scaleToMesh, rz = -(pt.z - p168.z) * aspect * scaleToMesh * 0.45;
        if (!this.hasNeutralRel) { this.neutralRel[o] = rx; this.neutralRel[o + 1] = ry; this.neutralRel[o + 2] = rz; }
        else { this.neutralRel[o] += (rx - this.neutralRel[o]) * a; this.neutralRel[o + 1] += (ry - this.neutralRel[o + 1]) * a; this.neutralRel[o + 2] += (rz - this.neutralRel[o + 2]) * a; }
      }
      this.hasNeutralRel = true;
    }
    if (!this.hasNeutralRel) {
      for (let m = 0; m < ARKIT_52_NAMES.length; m++) this.wOut[m] = clamp(this.filters[m].filter(clamp(mpWeights[m] ?? 0, 0, 1), deltaSec), 0, 1);
      return { weights: this.wOut, rawLandmarkErrMm: 0, solvedLandmarkErrMm: 0, solverMs: 0, budgetSkipped: false };
    }
    const yawAtten = clamp(1 - (absYaw - 15) / 28, 0.2, 1.0);
    for (let k = 0; k < SOLVER_LANDMARKS.length; k++) {
      const spec = SOLVER_LANDMARKS[k], pt = landmarks[spec.lmIdx], o = k * 3;
      const dx0 = (pt.x - p168.x) * aspect, dy0 = pt.y - p168.y;
      this.targetDx[k] = clamp((dx0 * cosR + dy0 * sinR) * scaleToMesh * sX - this.neutralRel[o], -0.16, 0.16);
      this.targetDy[k] = clamp(-(-dx0 * sinR + dy0 * cosR) * scaleToMesh - this.neutralRel[o + 1], -0.22, 0.16);
      this.targetDz[k] = clamp(-(pt.z - p168.z) * aspect * scaleToMesh * 0.45 - this.neutralRel[o + 2], -0.05, 0.05);
      const isFar = (yawDeg > 16 && spec.side > 0) || (yawDeg < -16 && spec.side < 0);
      this.conf[k] = this.boundVertIndices[k] >= 0 ? (spec.region === 'mouth' || spec.region === 'brow' || spec.region === 'jaw' ? 1.0 : 0.65) * (isFar ? yawAtten * 0.35 : yawAtten) : 0;
    }
    return this.solveFromTargetDeltas(mpWeights, this.targetDx, this.targetDy, this.targetDz, this.conf, deltaSec, true);
  }
}
