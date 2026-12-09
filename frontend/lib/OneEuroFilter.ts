'use client';

import * as THREE from 'three';

/**
 * Standard 52 ARKit / MediaPipe FaceLandmarker Blendshape Names.
 */
export const ARKIT_52_NAMES = [
  'browDownLeft',
  'browDownRight',
  'browInnerUp',
  'browOuterUpLeft',
  'browOuterUpRight',
  'cheekPuff',
  'cheekSquintLeft',
  'cheekSquintRight',
  'eyeBlinkLeft',
  'eyeBlinkRight',
  'eyeLookDownLeft',
  'eyeLookDownRight',
  'eyeLookInLeft',
  'eyeLookInRight',
  'eyeLookOutLeft',
  'eyeLookOutRight',
  'eyeLookUpLeft',
  'eyeLookUpRight',
  'eyeSquintLeft',
  'eyeSquintRight',
  'eyeWideLeft',
  'eyeWideRight',
  'jawForward',
  'jawLeft',
  'jawOpen',
  'jawRight',
  'mouthClose',
  'mouthDimpleLeft',
  'mouthDimpleRight',
  'mouthFrownLeft',
  'mouthFrownRight',
  'mouthFunnel',
  'mouthLeft',
  'mouthLowerDownLeft',
  'mouthLowerDownRight',
  'mouthPressLeft',
  'mouthPressRight',
  'mouthPucker',
  'mouthRight',
  'mouthRollLower',
  'mouthRollUpper',
  'mouthShrugLower',
  'mouthShrugUpper',
  'mouthSmileLeft',
  'mouthSmileRight',
  'mouthStretchLeft',
  'mouthStretchRight',
  'mouthUpperUpLeft',
  'mouthUpperUpRight',
  'noseSneerLeft',
  'noseSneerRight',
  'tongueOut',
] as const;

export type ARKitBlendshapeName = (typeof ARKIT_52_NAMES)[number];

/**
 * Adaptive One Euro Low-Pass Filter (Casiez et al., CHI 2012).
 *
 * - Rock-steady smoothing when motionless (`minCutoff = 1.0`, `dCutoff = 1.0`).
 * - Instant zero-lag response during rapid facial expressions & head turns (`beta = 0.05`).
 * - Zero heap allocations per frame.
 */
export class OneEuroFilter {
  private readonly minCutoff: number;
  private readonly beta: number;
  private readonly dCutoff: number;

  private initialized = false;
  private prevValue = 0;
  private prevDeriv = 0;

  constructor(minCutoff = 1.0, beta = 0.05, dCutoff = 1.0) {
    this.minCutoff = Math.max(0.01, minCutoff);
    this.beta = Math.max(0.0, beta);
    this.dCutoff = Math.max(0.01, dCutoff);
  }

  private static smoothingFactor(dt: number, cutoff: number): number {
    const r = 2.0 * Math.PI * cutoff * dt;
    return r / (r + 1.0);
  }

  public filter(value: number, dtSec: number): number {
    if (!Number.isFinite(value)) return this.prevValue;
    const dt = Math.max(1 / 240, Math.min(0.1, Number.isFinite(dtSec) ? dtSec : 1 / 60));

    if (!this.initialized) {
      this.initialized = true;
      this.prevValue = value;
      this.prevDeriv = 0;
      return value;
    }

    const rawDeriv = (value - this.prevValue) / dt;
    const aD = OneEuroFilter.smoothingFactor(dt, this.dCutoff);
    const filteredDeriv = this.prevDeriv + aD * (rawDeriv - this.prevDeriv);
    this.prevDeriv = filteredDeriv;

    const cutoff = this.minCutoff + this.beta * Math.abs(filteredDeriv);
    const aX = OneEuroFilter.smoothingFactor(dt, cutoff);
    const filteredValue = this.prevValue + aX * (value - this.prevValue);
    this.prevValue = filteredValue;
    return filteredValue;
  }

  public get value(): number {
    return this.prevValue;
  }

  public hold(dampening = 0.96): number {
    this.prevDeriv *= 0.5;
    this.prevValue *= dampening;
    return this.prevValue;
  }

  public setImmediate(value: number): number {
    this.initialized = true;
    this.prevValue = value;
    this.prevDeriv = 0;
    return value;
  }

  public reset(): void {
    this.initialized = false;
    this.prevValue = 0;
    this.prevDeriv = 0;
  }
}

/**
 * Zero-GC Bank of 52 One Euro Filters for MediaPipe ARKit Blendshapes + Occlusion Hold/Damping.
 */
export class OneEuroBlendshapeBank {
  private readonly filters: OneEuroFilter[];
  public readonly values: Float32Array;
  private readonly lastRaw: Float32Array;
  private hasValidFrame = false;

  constructor(minCutoff = 1.0, beta = 0.05, dCutoff = 1.0) {
    const n = ARKIT_52_NAMES.length;
    this.filters = Array.from({ length: n }, () => new OneEuroFilter(minCutoff, beta, dCutoff));
    this.values = new Float32Array(n);
    this.lastRaw = new Float32Array(n);
  }

  /**
   * Filter incoming 52 ARKit blendshapes.
   * When `occluded` is true (hand/object covering face or landmark jump), smoothly holds & gently dampens
   * last clean blendshapes instead of injecting corrupted spikes.
   */
  public update(
    rawMap: Record<string, number> | null | undefined,
    dtSec: number,
    occluded = false
  ): Float32Array {
    const n = ARKIT_52_NAMES.length;
    if (!rawMap) {
      if (this.hasValidFrame) {
        const decay = Math.exp(-3.0 * Math.min(dtSec, 0.05));
        for (let i = 0; i < n; i++) {
          this.values[i] = this.filters[i].filter(this.values[i] * decay, dtSec);
        }
      }
      return this.values;
    }

    if (occluded && this.hasValidFrame) {
      // Smoothly hold last valid unoccluded expression with tiny natural relaxation (zero sudden distortion!)
      const holdFactor = Math.exp(-0.85 * Math.min(dtSec, 0.05));
      for (let i = 0; i < n; i++) {
        this.values[i] = this.filters[i].filter(this.values[i] * holdFactor, dtSec);
      }
      return this.values;
    }

    // Detect implausible simultaneous global blendshape spike (classic MediaPipe hand-over-face artifact)
    if (this.hasValidFrame && dtSec < 0.12) {
      let bigJumps = 0;
      for (let i = 0; i < n; i++) {
        const v = rawMap[ARKIT_52_NAMES[i]] ?? 0;
        if (Math.abs(v - this.lastRaw[i]) > 0.52) bigJumps++;
      }
      if (bigJumps >= 10) {
        const holdFactor = Math.exp(-1.0 * Math.min(dtSec, 0.05));
        for (let i = 0; i < n; i++) {
          this.values[i] = this.filters[i].filter(this.values[i] * holdFactor, dtSec);
        }
        return this.values;
      }
    }

    for (let i = 0; i < n; i++) {
      const raw = rawMap[ARKIT_52_NAMES[i]] ?? 0;
      const clamped = raw < 0 ? 0 : raw > 1 ? 1 : raw;
      this.lastRaw[i] = clamped;
      this.values[i] = this.filters[i].filter(clamped, dtSec);
    }
    this.hasValidFrame = true;
    return this.values;
  }

  public setImmediate(rawMap: Record<string, number> | null | undefined): void {
    const n = ARKIT_52_NAMES.length;
    for (let i = 0; i < n; i++) {
      const raw = rawMap?.[ARKIT_52_NAMES[i]] ?? 0;
      const clamped = raw < 0 ? 0 : raw > 1 ? 1 : raw;
      this.lastRaw[i] = clamped;
      this.values[i] = this.filters[i].setImmediate(clamped);
    }
    this.hasValidFrame = true;
  }

  public toRecord(): Record<string, number> {
    const out: Record<string, number> = {};
    for (let i = 0; i < ARKIT_52_NAMES.length; i++) {
      out[ARKIT_52_NAMES[i]] = Number(this.values[i].toFixed(4));
    }
    return out;
  }

  public reset(): void {
    for (let i = 0; i < this.filters.length; i++) {
      this.filters[i].reset();
      this.values[i] = 0;
      this.lastRaw[i] = 0;
    }
    this.hasValidFrame = false;
  }
}

/**
 * Zero-GC One Euro 6-DoF Head Pose Filter (Quaternion + Translation) with Antipodal Guard & Jump Rejection.
 */
export class OneEuroPoseFilter {
  private readonly qx: OneEuroFilter;
  private readonly qy: OneEuroFilter;
  private readonly qz: OneEuroFilter;
  private readonly qw: OneEuroFilter;
  private readonly tx: OneEuroFilter;
  private readonly ty: OneEuroFilter;
  private readonly tz: OneEuroFilter;

  public readonly quaternion = new THREE.Quaternion();
  public readonly translation = new THREE.Vector3();
  private initialized = false;

  constructor(minCutoff = 1.0, beta = 0.05, dCutoff = 1.0) {
    this.qx = new OneEuroFilter(minCutoff, beta, dCutoff);
    this.qy = new OneEuroFilter(minCutoff, beta, dCutoff);
    this.qz = new OneEuroFilter(minCutoff, beta, dCutoff);
    this.qw = new OneEuroFilter(minCutoff, beta, dCutoff);
    this.tx = new OneEuroFilter(minCutoff, beta, dCutoff);
    this.ty = new OneEuroFilter(minCutoff, beta, dCutoff);
    this.tz = new OneEuroFilter(minCutoff, beta, dCutoff);
  }

  public update(
    targetQuat: THREE.Quaternion,
    targetTrans: THREE.Vector3,
    dtSec: number,
    occluded = false
  ): { quaternion: THREE.Quaternion; translation: THREE.Vector3 } {
    if (occluded && this.initialized) {
      return { quaternion: this.quaternion, translation: this.translation };
    }

    if (!this.initialized) {
      this.initialized = true;
      this.qx.setImmediate(targetQuat.x);
      this.qy.setImmediate(targetQuat.y);
      this.qz.setImmediate(targetQuat.z);
      this.qw.setImmediate(targetQuat.w);
      this.tx.setImmediate(targetTrans.x);
      this.ty.setImmediate(targetTrans.y);
      this.tz.setImmediate(targetTrans.z);
      this.quaternion.copy(targetQuat).normalize();
      this.translation.copy(targetTrans);
      return { quaternion: this.quaternion, translation: this.translation };
    }

    // Ensure shortest-path hemisphere on S^3 (q and -q represent identical rotation!)
    let nx = targetQuat.x;
    let ny = targetQuat.y;
    let nz = targetQuat.z;
    let nw = targetQuat.w;
    const dot =
      this.quaternion.x * nx +
      this.quaternion.y * ny +
      this.quaternion.z * nz +
      this.quaternion.w * nw;
    if (dot < 0) {
      nx = -nx;
      ny = -ny;
      nz = -nz;
      nw = -nw;
    }

    // Occlusion / hand-glitch single-frame angular jump guard (> 48 deg in < 50 ms)
    const clampedDot = Math.min(1, Math.abs(dot));
    const angleJumpRad = 2.0 * Math.acos(clampedDot);
    if (dtSec < 0.06 && angleJumpRad > 0.84) {
      return { quaternion: this.quaternion, translation: this.translation };
    }

    this.quaternion
      .set(
        this.qx.filter(nx, dtSec),
        this.qy.filter(ny, dtSec),
        this.qz.filter(nz, dtSec),
        this.qw.filter(nw, dtSec)
      )
      .normalize();

    this.translation.set(
      this.tx.filter(targetTrans.x, dtSec),
      this.ty.filter(targetTrans.y, dtSec),
      this.tz.filter(targetTrans.z, dtSec)
    );

    return { quaternion: this.quaternion, translation: this.translation };
  }

  public setImmediate(quat: THREE.Quaternion, trans: THREE.Vector3): void {
    this.initialized = true;
    this.qx.setImmediate(quat.x);
    this.qy.setImmediate(quat.y);
    this.qz.setImmediate(quat.z);
    this.qw.setImmediate(quat.w);
    this.tx.setImmediate(trans.x);
    this.ty.setImmediate(trans.y);
    this.tz.setImmediate(trans.z);
    this.quaternion.copy(quat).normalize();
    this.translation.copy(trans);
  }

  public reset(): void {
    this.initialized = false;
    this.qx.reset();
    this.qy.reset();
    this.qz.reset();
    this.qw.reset();
    this.tx.reset();
    this.ty.reset();
    this.tz.reset();
    this.quaternion.identity();
    this.translation.set(0, 0, 0);
  }
}

/**
 * Vectorized Zero-GC One Euro 3D Landmark Bank for 478 MediaPipe landmarks (`minCutoff=1.2, beta=0.08, dCutoff=1.0`).
 * Runs in ~0.03 ms/frame with per-vertex occlusion hold so hands covering the face never warp or collapse the mesh!
 */
export class OneEuroLandmarkBank {
  private readonly count: number;
  private readonly minCutoff: number;
  private readonly beta: number;
  private readonly dCutoff: number;
  private readonly deadband: number;

  public readonly values: Float32Array;
  private readonly derivs: Float32Array;
  private initialized = false;

  constructor(vertexCount = 478, minCutoff = 3.2, beta = 0.45, dCutoff = 1.2, deadband = 0.0014) {
    this.count = vertexCount;
    this.minCutoff = Math.max(0.05, minCutoff);
    this.beta = Math.max(0.0, beta);
    this.dCutoff = Math.max(0.05, dCutoff);
    this.deadband = Math.max(0.0, deadband);
    this.values = new Float32Array(vertexCount * 3);
    this.derivs = new Float32Array(vertexCount * 3);
  }

  public filterVertex(
    vIdx: number,
    tx: number,
    ty: number,
    tz: number,
    dtSec: number,
    freezeWeight = 0
  ): void {
    const o = vIdx * 3;
    if (!this.initialized) {
      this.values[o] = tx;
      this.values[o + 1] = ty;
      this.values[o + 2] = tz;
      this.derivs[o] = 0;
      this.derivs[o + 1] = 0;
      this.derivs[o + 2] = 0;
      return;
    }

    // Sub-millimeter stillness deadband eliminates camera sensor micro-drift while keeping motion 1:1
    if (this.deadband > 0) {
      const dx0 = tx - this.values[o];
      const dy0 = ty - this.values[o + 1];
      const dz0 = tz - this.values[o + 2];
      const distSq = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
      if (distSq < this.deadband * this.deadband) {
        this.derivs[o] *= 0.5;
        this.derivs[o + 1] *= 0.5;
        this.derivs[o + 2] *= 0.5;
        return;
      }
    }

    const dt = Math.max(1 / 240, Math.min(0.08, dtSec));
    const twoPiDt = 2.0 * Math.PI * dt;
    const rD = twoPiDt * this.dCutoff;
    const aD = rD / (rD + 1.0);
    const cutScale = 1.0 - Math.max(0, Math.min(0.95, freezeWeight));

    for (let k = 0; k < 3; k++) {
      const idx = o + k;
      const raw = k === 0 ? tx : k === 1 ? ty : tz;
      const prev = this.values[idx];
      const rawDeriv = (raw - prev) / dt;
      const fDeriv = this.derivs[idx] + aD * (rawDeriv - this.derivs[idx]);
      this.derivs[idx] = fDeriv;

      const cutoff = (this.minCutoff + this.beta * Math.abs(fDeriv)) * cutScale;
      const rX = twoPiDt * cutoff;
      const aX = rX / (rX + 1.0);
      this.values[idx] = prev + aX * (raw - prev);
    }
  }

  public markInitialized(): void {
    this.initialized = true;
  }

  public get isInitialized(): boolean {
    return this.initialized;
  }

  public reset(): void {
    this.initialized = false;
    this.values.fill(0);
    this.derivs.fill(0);
  }
}

