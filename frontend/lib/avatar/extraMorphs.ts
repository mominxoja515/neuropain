'use client';

import * as THREE from 'three';
import { ARKIT_52_NAMES } from '../OneEuroFilter.ts';
import { MIRROR_PREVIEW, type Vec3Like } from './coords.ts';
import type { AvatarCalibrationData } from './profileStore.ts';

const clamp = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);

export const EXTRA_MORPH_NAMES = [
  'cheekPuffLeft', 'cheekPuffRight', 'cheekSuckLeft', 'cheekSuckRight',
  'lipRollInUpper', 'lipRollInLower', 'nasolabialDeepen', 'chinRaiseDimple', 'jawClench',
] as const;

export type ExtraMorphName = (typeof EXTRA_MORPH_NAMES)[number];

export const EXTRA_MORPH_TAGS: Record<ExtraMorphName, 'approx' | 'direct'> = {
  cheekPuffLeft: 'approx', cheekPuffRight: 'approx', cheekSuckLeft: 'approx', cheekSuckRight: 'approx',
  lipRollInUpper: 'direct', lipRollInLower: 'direct',
  nasolabialDeepen: 'approx', chinRaiseDimple: 'approx', jawClench: 'approx',
};

const BS_CHEEK_PUFF = ARKIT_52_NAMES.indexOf('cheekPuff');
const BS_SMILE_L = ARKIT_52_NAMES.indexOf('mouthSmileLeft');
const BS_SMILE_R = ARKIT_52_NAMES.indexOf('mouthSmileRight');
const BS_PUCKER = ARKIT_52_NAMES.indexOf('mouthPucker');
const BS_ROLL_UP = ARKIT_52_NAMES.indexOf('mouthRollUpper');
const BS_ROLL_LO = ARKIT_52_NAMES.indexOf('mouthRollLower');
const BS_SHRUG_LO = ARKIT_52_NAMES.indexOf('mouthShrugLower');
const BS_PRESS_L = ARKIT_52_NAMES.indexOf('mouthPressLeft');
const BS_PRESS_R = ARKIT_52_NAMES.indexOf('mouthPressRight');
const BS_JAW_OPEN = ARKIT_52_NAMES.indexOf('jawOpen');

export interface InstalledExtraMorphs { indices: Record<ExtraMorphName, number>; indexArray: Int16Array; }

/**
 * Append 9 anatomical extra morph targets onto headMesh.geometry while preserving
 * MIRROR_PREVIEW L/R conventions, original ARKit-52 dict entries, and zero orbital displacement!
 */
export function installExtraMorphTargets(
  headMesh: THREE.Mesh,
  anchors: { eyeCenterY: number; mouthCenter: THREE.Vector3; mouthWidth: number; mmPerUnit: number },
  mirrorPreview = MIRROR_PREVIEW
): InstalledExtraMorphs {
  const geom = headMesh.geometry;
  const pos = geom.attributes.position as THREE.BufferAttribute;
  const nrm = geom.attributes.normal as THREE.BufferAttribute;
  const vCount = pos.count;
  const morphPos = (geom.morphAttributes.position ??= []) as THREE.BufferAttribute[];
  const dict = (headMesh.morphTargetDictionary ??= {});
  const influences = (headMesh.morphTargetInfluences ??= []);

  const mc = anchors.mouthCenter;
  const mw = Math.max(0.24, anchors.mouthWidth);
  const mm = 1 / Math.max(40, anchors.mmPerUnit);
  const leftSign = mirrorPreview ? -1 : 1; // Subject LEFT -> viewer -X in MIRROR_PREVIEW
  const rightSign = -leftSign;
  const eyeGuardY = anchors.eyeCenterY - 0.14; // strictly 0 displacement on eyelids/orbits!
  const cheekY = mc.y + 0.08, cheekX = mw * 0.62, cheekZ = mc.z - 0.06;
  const gauss = (d2: number, r2: number) => Math.exp(-d2 / Math.max(1e-5, r2));

  const makeTarget = (name: string, fn: (vx: number, vy: number, vz: number, nx: number, ny: number, nz: number, out: [number, number, number]) => void) => {
    const arr = new Float32Array(vCount * 3);
    const tmp: [number, number, number] = [0, 0, 0];
    for (let i = 0; i < vCount; i++) {
      const vx = pos.getX(i), vy = pos.getY(i), vz = pos.getZ(i);
      if (vy > eyeGuardY || vz < mc.z - 0.45) continue;
      tmp[0] = 0; tmp[1] = 0; tmp[2] = 0;
      fn(vx, vy, vz, nrm.getX(i), nrm.getY(i), nrm.getZ(i), tmp);
      arr[i * 3] = tmp[0]; arr[i * 3 + 1] = tmp[1]; arr[i * 3 + 2] = tmp[2];
    }
    const attr = new THREE.BufferAttribute(arr, 3);
    attr.name = name;
    return attr;
  };

  const makeCheek = (name: string, sign: number, inward: boolean) =>
    makeTarget(name, (vx, vy, vz, nx, ny, nz, out) => {
      if (vx * sign < 0.02) return;
      const g = gauss((vx - sign * cheekX) ** 2 + (vy - (inward ? cheekY - 0.02 : cheekY)) ** 2 * 1.15 + (vz - cheekZ) ** 2 * 0.82, inward ? 0.028 : 0.032);
      const amp = g * (inward ? -8.8 : 10.5) * mm;
      out[0] = (nx * 0.70 + sign * 0.44) * amp;
      out[1] = inward ? amp * 0.14 : ny * amp * 0.35;
      out[2] = Math.max(0.18, nz) * amp * 0.76;
    });

  const builders: Record<ExtraMorphName, THREE.BufferAttribute> = {
    cheekPuffLeft: makeCheek('cheekPuffLeft', leftSign, false),
    cheekPuffRight: makeCheek('cheekPuffRight', rightSign, false),
    cheekSuckLeft: makeCheek('cheekSuckLeft', leftSign, true),
    cheekSuckRight: makeCheek('cheekSuckRight', rightSign, true),
    lipRollInUpper: makeTarget('lipRollInUpper', (vx, vy, vz, _nx, _ny, _nz, out) => {
      if (vy < mc.y - 0.01 || vy > mc.y + 0.11 || vz < mc.z) return;
      const g = gauss((vx / (mw * 0.56)) ** 2 + ((vy - (mc.y + 0.035)) / 0.048) ** 2, 0.9);
      out[1] = -g * 3.8 * mm; out[2] = -g * 5.2 * mm;
    }),
    lipRollInLower: makeTarget('lipRollInLower', (vx, vy, vz, _nx, _ny, _nz, out) => {
      if (vy > mc.y + 0.01 || vy < mc.y - 0.12 || vz < mc.z) return;
      const g = gauss((vx / (mw * 0.52)) ** 2 + ((vy - (mc.y - 0.042)) / 0.048) ** 2, 0.9);
      out[1] = g * 3.6 * mm; out[2] = -g * 5.2 * mm;
    }),
    nasolabialDeepen: makeTarget('nasolabialDeepen', (vx, vy, vz, nx, ny, nz, out) => {
      const dFold = Math.abs(vx) - (mw * 0.28 + clamp((mc.y + 0.22 - vy) * 0.42, 0, 0.18));
      const vW = gauss((vy - (mc.y + 0.11)) ** 2, 0.018) * (vz > mc.z - 0.05 ? 1 : 0);
      if (vW < 0.02) return;
      const groove = -gauss(dFold * dFold, 0.0018) * 3.2 * mm * vW;
      const bulge = gauss((dFold - 0.085) ** 2, 0.008) * 5.0 * mm * vW; // cheek bulge on smile!
      const net = groove + bulge;
      out[0] = nx * net * 0.55; out[1] = ny * net + Math.max(0, bulge) * 0.55; out[2] = nz * net * 0.85;
    }),
    chinRaiseDimple: makeTarget('chinRaiseDimple', (vx, vy, vz, _nx, _ny, nz, out) => {
      const g = gauss((vx / (mw * 0.36)) ** 2 + ((vy - (mc.y - 0.16)) / 0.075) ** 2, 0.9) * (vz > mc.z - 0.06 ? 1 : 0);
      out[1] = g * 4.5 * mm; out[2] = g * (3.2 * mm - Math.sin(vx * 80) * 0.5 * mm) * Math.max(0.2, nz);
    }),
    jawClench: makeTarget('jawClench', (vx, vy, vz, nx, _ny, _nz, out) => {
      const g = gauss((Math.abs(vx) - mw * 0.92) ** 2 + (vy - (mc.y - 0.05)) ** 2 * 1.1 + (vz - (mc.z - 0.26)) ** 2 * 0.8, 0.022);
      out[0] = Math.sign(vx || nx) * g * 5.4 * mm;
    }),
  };

  const indices = {} as Record<ExtraMorphName, number>;
  const indexArray = new Int16Array(EXTRA_MORPH_NAMES.length);
  for (let i = 0; i < EXTRA_MORPH_NAMES.length; i++) {
    const nm = EXTRA_MORPH_NAMES[i];
    if (typeof dict[nm] === 'number') {
      morphPos[dict[nm]] = builders[nm];
      indices[nm] = dict[nm];
    } else {
      const idx = morphPos.length;
      morphPos.push(builders[nm]);
      dict[nm] = idx;
      while (influences.length <= idx) influences.push(0);
      indices[nm] = idx;
    }
    indexArray[i] = indices[nm];
  }
  return { indices, indexArray };
}

export class ExtraMorphDriver {
  public readonly values = new Float32Array(EXTRA_MORPH_NAMES.length);
  private readonly latched = new Uint8Array(EXTRA_MORPH_NAMES.length);
  private readonly rawScratch = new Float32Array(EXTRA_MORPH_NAMES.length);
  private neutralCheekWidthRatio = 0.88;
  private neutralCheekZL = 0;
  private neutralCheekZR = 0;
  private neutralSamples = 0;

  public reset(): void { this.values.fill(0); this.latched.fill(0); this.neutralSamples = 0; }

  public update(params: {
    bs: ArrayLike<number>; landmarks: ArrayLike<Vec3Like> | null;
    videoAspect: number; yawDeg: number; deltaSec: number;
    calibration?: AvatarCalibrationData | null;
    backendCheekReliefLR?: [number, number] | null;
  }): Array<{ name: ExtraMorphName; value: number; tag: 'approx' | 'direct' }> {
    const { bs, landmarks, videoAspect, yawDeg, deltaSec, calibration, backendCheekReliefLR = null } = params;
    const raw = this.rawScratch;
    const mpPuff = clamp(bs[BS_CHEEK_PUFF] ?? 0, 0, 1);
    const smileL = clamp(bs[BS_SMILE_L] ?? 0, 0, 1), smileR = clamp(bs[BS_SMILE_R] ?? 0, 0, 1);
    const pucker = clamp(bs[BS_PUCKER] ?? 0, 0, 1), jawOpen = clamp(bs[BS_JAW_OPEN] ?? 0, 0, 1);
    const pressAvg = 0.5 * (clamp(bs[BS_PRESS_L] ?? 0, 0, 1) + clamp(bs[BS_PRESS_R] ?? 0, 0, 1));

    let puffL = mpPuff, puffR = mpPuff, suckL = 0, suckR = 0;
    if (landmarks && landmarks.length >= 468) {
      const a = videoAspect > 0.3 && videoAspect < 4 ? videoAspect : 16 / 9;
      const p33 = landmarks[33], p263 = landmarks[263], p168 = landmarks[168], p152 = landmarks[152];
      const p205 = landmarks[205], p425 = landmarks[425], p234 = landmarks[234], p454 = landmarks[454];
      const eyeOuter = Math.max(0.04, Math.hypot((p263.x - p33.x) * a, p263.y - p33.y));
      const cheekW = Math.hypot((p454.x - p234.x) * a, p454.y - p234.y) / eyeOuter;
      const planeZ = 0.5 * (p168.z + p152.z);
      const relZL = clamp((planeZ - p425.z) * a / eyeOuter, -0.35, 0.35); // Subject LEFT (425)
      const relZR = clamp((planeZ - p205.z) * a / eyeOuter, -0.35, 0.35); // Subject RIGHT (205)

      if (calibration?.neutral && this.neutralSamples === 0) {
        this.neutralCheekWidthRatio = calibration.neutral.cheekWidthRatio || cheekW;
        this.neutralCheekZL = calibration.neutral.leftCheekZ || relZL;
        this.neutralCheekZR = calibration.neutral.rightCheekZ || relZR;
        this.neutralSamples = 20;
      } else if (Math.abs(yawDeg) < 14 && jawOpen < 0.08 && mpPuff < 0.1 && pucker < 0.15 && this.neutralSamples < 60) {
        const lr = this.neutralSamples === 0 ? 1.0 : this.neutralSamples <= 8 ? 0.3 : 0.05;
        this.neutralSamples++;
        this.neutralCheekWidthRatio += (cheekW - this.neutralCheekWidthRatio) * lr;
        this.neutralCheekZL += (relZL - this.neutralCheekZL) * lr;
        this.neutralCheekZR += (relZR - this.neutralCheekZR) * lr;
      }
      const dW = (cheekW - this.neutralCheekWidthRatio) / 0.11;
      const dZL = (relZL - this.neutralCheekZL) / 0.095, dZR = (relZR - this.neutralCheekZR) / 0.095;
      const sideBoostL = yawDeg <= -25 ? clamp((dW + dZL) * 0.45, -0.5, 0.8) : 0;
      const sideBoostR = yawDeg >= 25 ? clamp((dW + dZR) * 0.45, -0.5, 0.8) : 0;
      const depthL = backendCheekReliefLR ? clamp(backendCheekReliefLR[0], -0.6, 0.8) * 0.35 : 0;
      const depthR = backendCheekReliefLR ? clamp(backendCheekReliefLR[1], -0.6, 0.8) * 0.35 : 0;
      const geoL = dW * 0.42 + dZL * 0.42 + sideBoostL + depthL;
      const geoR = dW * 0.42 + dZR * 0.42 + sideBoostR + depthR;
      puffL = clamp(mpPuff * 0.68 + Math.max(0, geoL) * 0.58, 0, 1);
      puffR = clamp(mpPuff * 0.68 + Math.max(0, geoR) * 0.58, 0, 1);
      const suckGate = clamp(1 - mpPuff * 2.2 - jawOpen * 1.4, 0, 1);
      suckL = clamp((Math.max(0, -geoL) * 0.72 + pucker * 0.35) * suckGate, 0, 1);
      suckR = clamp((Math.max(0, -geoR) * 0.72 + pucker * 0.35) * suckGate, 0, 1);
    }

    raw[0] = puffL; raw[1] = puffR; raw[2] = suckL; raw[3] = suckR;
    raw[4] = clamp((bs[BS_ROLL_UP] ?? 0) * 1.15, 0, 1);
    raw[5] = clamp((bs[BS_ROLL_LO] ?? 0) * 1.15, 0, 1);
    raw[6] = clamp(0.5 * (smileL + smileR) * 0.92, 0, 1);
    raw[7] = clamp((bs[BS_SHRUG_LO] ?? 0) * 0.85 + pressAvg * 0.25, 0, 1);
    raw[8] = clamp(pressAvg * (1 - jawOpen * 1.5) * 0.95, 0, 1);

    const alpha = clamp(1 - Math.exp(-Math.min(deltaSec, 0.05) * 14), 0.12, 0.55);
    const active: Array<{ name: ExtraMorphName; value: number; tag: 'approx' | 'direct' }> = [];
    for (let i = 0; i < EXTRA_MORPH_NAMES.length; i++) {
      const enter = i <= 3 ? 0.14 : 0.08, exit = i <= 3 ? 0.06 : 0.03;
      if (this.latched[i]) { if (raw[i] < exit) this.latched[i] = 0; }
      else if (raw[i] > enter) this.latched[i] = 1;
      const target = this.latched[i] ? clamp((raw[i] - exit) / (1 - exit), 0, 1) : 0;
      this.values[i] += (target - this.values[i]) * alpha;
      if (this.values[i] > 0.05) active.push({ name: EXTRA_MORPH_NAMES[i], value: Number(this.values[i].toFixed(2)), tag: EXTRA_MORPH_TAGS[EXTRA_MORPH_NAMES[i]] });
    }
    return active;
  }

  public applyToMesh(headMesh: THREE.Mesh, installed: InstalledExtraMorphs): void {
    const inf = headMesh.morphTargetInfluences;
    if (!inf) return;
    for (let i = 0; i < EXTRA_MORPH_NAMES.length; i++) {
      const idx = installed.indexArray[i];
      if (idx >= 0 && idx < inf.length) inf[idx] = this.values[i];
    }
  }
}
