'use client';

import type { Point3D } from '@/types/diagnostic';
import { loadAllAvatarProfiles, type AvatarProfile } from '@/lib/avatar/profileStore';
import { clamp } from '@/lib/facialMath';

/** Tunable Euclidean distance threshold for local returning-user descriptor matching (IndexedDB only). */
export const DESCRIPTOR_MATCH_THRESHOLD = 0.5;

let faceApiRecStatus: 'untested' | 'ready' | 'unavailable' = 'untested';
let faceApiMod: any = null;

async function tryFaceApiDescriptor(canvas: HTMLCanvasElement): Promise<number[] | null> {
  if (faceApiRecStatus === 'unavailable' || typeof window === 'undefined') return null;
  try {
    if (faceApiRecStatus === 'untested') {
      const probe = await fetch('/models/face_recognition_model-weights_manifest.json', { method: 'HEAD' });
      if (!probe.ok) {
        faceApiRecStatus = 'unavailable';
        return null;
      }
      faceApiMod = await import('@vladmandic/face-api');
      await faceApiMod.nets.faceRecognitionNet.loadFromUri('/models');
      faceApiRecStatus = 'ready';
    }
    if (faceApiRecStatus === 'ready' && faceApiMod?.computeFaceDescriptor) {
      const desc = await faceApiMod.computeFaceDescriptor(canvas);
      if (desc && desc.length === 128) return Array.from(desc as Float32Array);
    }
  } catch {
    faceApiRecStatus = 'unavailable';
  }
  return null;
}

const RATIO_PAIRS: ReadonlyArray<[number, number]> = [
  [33, 133], [263, 362], [133, 362], [33, 263], [159, 145], [386, 374],
  [70, 107], [300, 336], [105, 159], [334, 386], [168, 4], [4, 2],
  [129, 358], [64, 294], [61, 291], [0, 17], [13, 14], [2, 0],
  [17, 152], [10, 152], [10, 168], [168, 152], [234, 454], [172, 397],
  [127, 356], [58, 288], [132, 361], [93, 323], [21, 251], [54, 284],
  [67, 297], [103, 332], [150, 379], [149, 378], [176, 400], [148, 377],
  [33, 61], [263, 291], [133, 64], [362, 294], [4, 61], [4, 291],
  [1, 152], [168, 129], [168, 358], [10, 234], [10, 454], [152, 234],
];

const DEPTH_IDS: readonly number[] = [
  1, 2, 4, 5, 6, 8, 9, 10, 13, 14, 17, 33, 46, 52, 55, 61, 64, 70, 105, 107,
  129, 132, 133, 145, 152, 159, 168, 172, 195, 197, 205, 234, 263, 276, 282, 285,
  291, 294, 300, 334, 336, 358, 361, 362, 374, 386, 397, 425,
];

/**
 * Compute a compact 128-D local face descriptor (face-api faceRecognitionNet when bundled locally,
 * else deterministic pose-normalized landmark proportion + crop appearance descriptor).
 */
export async function computeLocalFaceDescriptor(
  cropCanvas: HTMLCanvasElement,
  landmarks: Point3D[],
  videoAspect = 16 / 9
): Promise<number[] | null> {
  if (!landmarks || landmarks.length < 468) return null;
  const fromFaceApi = await tryFaceApiDescriptor(cropCanvas);
  if (fromFaceApi) return fromFaceApi;

  const a = videoAspect > 0.3 && videoAspect < 4 ? videoAspect : 16 / 9;
  const p33 = landmarks[33], p263 = landmarks[263], p168 = landmarks[168];
  const eyeSpan = Math.max(0.03, Math.hypot((p263.x - p33.x) * a, p263.y - p33.y));
  const vec = new Array<number>(128).fill(0);

  // 0..47: Scale-invariant 2D anatomical proportion ratios
  for (let i = 0; i < 48; i++) {
    const [ia, ib] = RATIO_PAIRS[i];
    const pa = landmarks[ia], pb = landmarks[ib];
    const d = Math.hypot((pa.x - pb.x) * a, pa.y - pb.y) / eyeSpan;
    vec[i] = clamp(d * 0.45, 0, 2.0);
  }

  // 48..95: Relative 3D facial relief depths around nasal bridge
  for (let i = 0; i < 48; i++) {
    const p = landmarks[DEPTH_IDS[i]];
    vec[48 + i] = clamp(((p.z - p168.z) * a) / eyeSpan + 0.5, 0, 1.5);
  }

  // 96..127: 4x4 grid luminance + R-B warmth appearance features from crop
  const ctx = cropCanvas.getContext('2d', { willReadFrequently: true });
  if (ctx && cropCanvas.width >= 16 && cropCanvas.height >= 16) {
    const w = cropCanvas.width, h = cropCanvas.height;
    const data = ctx.getImageData(0, 0, w, h).data;
    const cellW = w / 4, cellH = h / 4;
    let meanL = 0;
    const cellL = new Float32Array(16), cellC = new Float32Array(16);
    for (let gy = 0; gy < 4; gy++) {
      for (let gx = 0; gx < 4; gx++) {
        const cx = Math.min(w - 1, Math.floor((gx + 0.5) * cellW));
        const cy = Math.min(h - 1, Math.floor((gy + 0.5) * cellH));
        const o = (cy * w + cx) * 4;
        const r = data[o] / 255, g = data[o + 1] / 255, b = data[o + 2] / 255;
        const l = 0.299 * r + 0.587 * g + 0.114 * b;
        cellL[gy * 4 + gx] = l;
        cellC[gy * 4 + gx] = r - b;
        meanL += l;
      }
    }
    meanL = Math.max(0.05, meanL / 16);
    for (let i = 0; i < 16; i++) {
      vec[96 + i] = clamp(cellL[i] / meanL * 0.5, 0, 1.5);
      vec[112 + i] = clamp(cellC[i] + 0.5, 0, 1.5);
    }
  }

  // L2-normalize and scale so Euclidean distance aligns cleanly with DESCRIPTOR_MATCH_THRESHOLD (0.5)
  let normSq = 0;
  for (let i = 0; i < 128; i++) normSq += vec[i] * vec[i];
  const invNorm = normSq > 1e-8 ? 1.65 / Math.sqrt(normSq) : 1;
  return vec.map((v) => Number((v * invNorm).toFixed(5)));
}

export function descriptorEuclideanDistance(a: number[], b: number[]): number {
  if (!a.length || a.length !== b.length) return 99;
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return Math.sqrt(sum);
}

/** Search local IndexedDB avatar profiles by descriptor Euclidean distance (zero network). */
export async function findMatchingAvatarByDescriptor(
  descriptor: number[],
  threshold = DESCRIPTOR_MATCH_THRESHOLD
): Promise<AvatarProfile | null> {
  if (!descriptor || descriptor.length < 32) return null;
  const all = await loadAllAvatarProfiles();
  let best: AvatarProfile | null = null;
  let bestDist = threshold;
  for (const p of all) {
    if (!p.descriptor || p.descriptor.length !== descriptor.length) continue;
    const d = descriptorEuclideanDistance(descriptor, p.descriptor);
    if (d < bestDist) {
      bestDist = d;
      best = p;
    }
  }
  return best;
}

export function buildGuestAvatarName(now = new Date()): string {
  const y = now.getFullYear();
  const m = String(now.getMonth() + 1).padStart(2, '0');
  const d = String(now.getDate()).padStart(2, '0');
  return `Mehmon ${y}-${m}-${d}`;
}
