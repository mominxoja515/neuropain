'use client';

import type { Point3D } from '@/types/diagnostic';
import type { AvatarCalibrationData, PoseCalibrationEntry } from '@/lib/avatar/profileStore';
import { clamp } from '@/lib/facialMath';

export type EnrollmentPoseId =
  | 'neutral'
  | 'turn_left'
  | 'turn_right'
  | 'turn_up'
  | 'turn_down'
  | 'smile_teeth'
  | 'brows_up'
  | 'frown'
  | 'eyes_squeezed'
  | 'mouth_open'
  | 'pucker'
  | 'puff_both'
  | 'suck_both'
  | 'puff_left'
  | 'puff_right';

export interface EnrollmentStepDef {
  id: EnrollmentPoseId;
  promptUz: string;
  durationSec: number;
  maxKeep: number;
  minYaw?: number;
  maxYaw?: number;
  minPitch?: number;
  maxPitch?: number;
}

export const MAX_ENROLLMENT_FRAMES = 40;
export const ENROLLMENT_CROP_SIZE = 512;
export const MIN_SHARPNESS_VARIANCE = 14;

/** ~25 s guided Uzbek enrollment sequence (neutral, 4 angles, 10 calibration poses @ 1.5 s each). */
export const ENROLLMENT_STEPS: readonly EnrollmentStepDef[] = [
  { id: 'neutral', promptUz: "Neytral yuz — to'g'riga qarang", durationSec: 2.0, maxKeep: 5, minYaw: -12, maxYaw: 12 },
  { id: 'turn_left', promptUz: 'Boshni sekin chapga buring', durationSec: 2.0, maxKeep: 5, minYaw: 14, maxYaw: 55 },
  { id: 'turn_right', promptUz: "Boshni sekin o'ngga buring", durationSec: 2.0, maxKeep: 5, minYaw: -55, maxYaw: -14 },
  { id: 'turn_up', promptUz: "Boshni biroz yuqoriga ko'taring", durationSec: 1.8, maxKeep: 3, minPitch: 7, maxPitch: 40 },
  { id: 'turn_down', promptUz: 'Boshni biroz pastga egib qarang', durationSec: 1.8, maxKeep: 3, minPitch: -40, maxPitch: -7 },
  { id: 'smile_teeth', promptUz: "Keng tabassum (tishlarni ko'rsating)", durationSec: 1.5, maxKeep: 2 },
  { id: 'brows_up', promptUz: "Qoshlarni yuqoriga ko'taring", durationSec: 1.5, maxKeep: 2 },
  { id: 'frown', promptUz: "Qoshlarni chimiring (xo'mraying)", durationSec: 1.5, maxKeep: 2 },
  { id: 'eyes_squeezed', promptUz: "Ko'zlarni qattiq qising", durationSec: 1.5, maxKeep: 2 },
  { id: 'mouth_open', promptUz: "Og'izni keng oching", durationSec: 1.5, maxKeep: 2 },
  { id: 'pucker', promptUz: "Lablarni cho'chaytiring (o'pich)", durationSec: 1.5, maxKeep: 2 },
  { id: 'puff_both', promptUz: 'Ikki yonoqni shishiring', durationSec: 1.5, maxKeep: 2 },
  { id: 'suck_both', promptUz: 'Ikki yonoqni ichiga torting', durationSec: 1.5, maxKeep: 2 },
  { id: 'puff_left', promptUz: 'Faqat chap yonoqni shishiring', durationSec: 1.5, maxKeep: 1 },
  { id: 'puff_right', promptUz: "Faqat o'ng yonoqni shishiring", durationSec: 1.5, maxKeep: 1 },
];

export type AutoBucketPoseId =
  | 'yaw_-45'
  | 'yaw_-30'
  | 'yaw_-15'
  | 'yaw_0'
  | 'yaw_15'
  | 'yaw_30'
  | 'yaw_45'
  | 'pitch_down'
  | 'pitch_up';

export type AvatarFramePoseId = EnrollmentPoseId | AutoBucketPoseId;

export interface KeptEnrollmentFrame {
  poseId: AvatarFramePoseId;
  landmarks: Point3D[];
  blendshapes: Record<string, number>;
  matrix: Float32Array;
  yaw: number;
  pitch: number;
  sharpness: number;
  videoAspect: number;
  cropBox: [number, number, number, number]; // [u0, v0, u1, v1] in full video UV
  cropCanvas: HTMLCanvasElement;
}

/** Fast 4-neighbor Laplacian variance on a 64x64 grayscale luma patch (zero allocation with scratch buffer). */
export function computeLaplacianVariance(imgData: ImageData): number {
  const { width: w, height: h, data } = imgData;
  if (w < 8 || h < 8) return 0;
  let sum = 0;
  let sumSq = 0;
  let n = 0;
  const lumaAt = (x: number, y: number) => {
    const o = (y * w + x) * 4;
    return 0.299 * data[o] + 0.587 * data[o + 1] + 0.114 * data[o + 2];
  };
  for (let y = 1; y < h - 1; y += 2) {
    for (let x = 1; x < w - 1; x += 2) {
      const lap = -4 * lumaAt(x, y) + lumaAt(x - 1, y) + lumaAt(x + 1, y) + lumaAt(x, y - 1) + lumaAt(x, y + 1);
      sum += lap;
      sumSq += lap * lap;
      n++;
    }
  }
  if (n < 16) return 0;
  const mean = sum / n;
  return Math.max(0, sumSq / n - mean * mean);
}

export function isFaceFullyVisible(landmarks: Point3D[]): boolean {
  if (!landmarks || landmarks.length < 468) return false;
  const checkIds = [10, 152, 234, 454, 33, 263, 1];
  for (const idx of checkIds) {
    const p = landmarks[idx];
    if (!p || p.x < 0.03 || p.x > 0.97 || p.y < 0.03 || p.y > 0.97) return false;
  }
  return true;
}

export function isHandOccludingFace(facePts: Point3D[], handPtsList: Point3D[][]): boolean {
  if (!handPtsList.length || facePts.length < 468) return false;
  const minX = Math.min(facePts[234].x, facePts[454].x) - 0.03;
  const maxX = Math.max(facePts[234].x, facePts[454].x) + 0.03;
  const minY = facePts[10].y - 0.04;
  const maxY = facePts[152].y + 0.03;
  for (const hand of handPtsList) {
    for (let i = 0; i < hand.length; i += 2) {
      const p = hand[i];
      if (p.x >= minX && p.x <= maxX && p.y >= minY && p.y <= maxY) return true;
    }
  }
  return false;
}

export function captureFaceCropCanvas(
  video: HTMLVideoElement,
  landmarks: Point3D[],
  outSize = ENROLLMENT_CROP_SIZE
): { canvas: HTMLCanvasElement; cropBox: [number, number, number, number] } | null {
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  if (vw < 64 || vh < 64 || landmarks.length < 468) return null;
  let minX = 1, maxX = 0, minY = 1, maxY = 0;
  for (let i = 0; i < 468; i++) {
    const p = landmarks[i];
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  const padX = (maxX - minX) * 0.42;
  const padY = (maxY - minY) * 0.48;
  const u0 = clamp(minX - padX, 0, 0.9);
  const v0 = clamp(minY - padY, 0, 0.9);
  const u1 = clamp(maxX + padX, u0 + 0.08, 1);
  const v1 = clamp(maxY + padY * 0.85, v0 + 0.08, 1);
  const canvas = document.createElement('canvas');
  canvas.width = outSize;
  canvas.height = outSize;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;
  ctx.drawImage(video, u0 * vw, v0 * vh, (u1 - u0) * vw, (v1 - v0) * vh, 0, 0, outSize, outSize);
  return { canvas, cropBox: [u0, v0, u1, v1] };
}

export function extractPoseCalibrationEntry(frame: KeptEnrollmentFrame): PoseCalibrationEntry {
  const pts = frame.landmarks;
  const a = frame.videoAspect || 16 / 9;
  const eyeW = Math.max(0.04, Math.hypot((pts[263].x - pts[33].x) * a, pts[263].y - pts[33].y));
  const cheekW = Math.hypot((pts[361].x - pts[132].x) * a, pts[361].y - pts[132].y);
  const mouthW = Math.hypot((pts[291].x - pts[61].x) * a, pts[291].y - pts[61].y);
  const facePlaneZ = (pts[33].z + pts[263].z + pts[1].z) / 3;
  return {
    cheekWidthRatio: Number((cheekW / eyeW).toFixed(4)),
    leftCheekZ: Number(((pts[425].z - facePlaneZ) * a / eyeW).toFixed(4)),
    rightCheekZ: Number(((pts[205].z - facePlaneZ) * a / eyeW).toFixed(4)),
    mouthWidthRatio: Number((mouthW / eyeW).toFixed(4)),
    jawOpen: Number((frame.blendshapes.jawOpen ?? 0).toFixed(3)),
    cheekPuff: Number((frame.blendshapes.cheekPuff ?? 0).toFixed(3)),
  };
}

export function buildCalibrationData(frames: KeptEnrollmentFrame[]): AvatarCalibrationData {
  const out: AvatarCalibrationData = {};
  const byPose = new Map<AvatarFramePoseId, KeptEnrollmentFrame>();
  for (const f of frames) {
    const key: AvatarFramePoseId = f.poseId === 'yaw_0' ? 'neutral' : f.poseId;
    const prev = byPose.get(key);
    if (!prev || f.sharpness > prev.sharpness) byPose.set(key, f);
  }
  const keys: Array<keyof AvatarCalibrationData> = [
    'neutral', 'smile_teeth', 'brows_up', 'frown', 'eyes_squeezed',
    'mouth_open', 'pucker', 'puff_both', 'suck_both', 'puff_left', 'puff_right',
  ];
  for (const k of keys) {
    const best = byPose.get(k);
    if (best) out[k] = extractPoseCalibrationEntry(best);
  }
  return out;
}

export function disposeEnrollmentFrames(frames: KeptEnrollmentFrame[]): void {
  for (const f of frames) { f.cropCanvas.width = 0; f.cropCanvas.height = 0; }
  frames.length = 0;
}

export function yieldToIdleSlice(): Promise<void> {
  return new Promise((resolve) => {
    const ric = typeof window !== 'undefined' ? (window as any).requestIdleCallback : null;
    if (typeof ric === 'function') ric(() => resolve(), { timeout: 60 });
    else window.setTimeout(resolve, 16);
  });
}
