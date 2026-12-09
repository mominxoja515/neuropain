'use client';

import type { KeptEnrollmentFrame } from './enrollment';
import { parseMediaPipeFacialMatrix, projectSubjectPointToRawImage } from './coords.ts';

const clamp = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);
const SIL_CAM_DIST = 4.2;

function fitCropIntrinsicsLocal(f: KeptEnrollmentFrame, szX: number, szY: number): [number, number, number, number] {
  const [u0, v0, u1, v1] = f.cropBox;
  const spanU = Math.max(0.01, u1 - u0), spanV = Math.max(0.01, v1 - v0);
  const p168 = f.landmarks[168], p152 = f.landmarks[152], p10 = f.landmarks[10], p234 = f.landmarks[234], p454 = f.landmarks[454];
  const cx = clamp(((p168?.x ?? 0.5) - u0) / spanU, 0.18, 0.82);
  const cy = clamp((((p10?.y ?? 0.25) + (p152?.y ?? 0.75)) * 0.5 - v0) / spanV, 0.18, 0.82);
  const faceW = clamp(Math.abs((p454?.x ?? 0.7) - (p234?.x ?? 0.3)) / spanU, 0.22, 0.92);
  const faceH = clamp(Math.abs((p152?.y ?? 0.75) - (p10?.y ?? 0.25)) / spanV, 0.22, 0.92);
  const effDepth = Math.max(0.8, SIL_CAM_DIST - 0.36);
  return [(faceW / Math.max(0.2, szX * 0.84)) * effDepth, (faceH / Math.max(0.2, szY * 0.68)) * effDepth, cx, cy];
}

export const SILHOUETTE_MASK_SIZE = 64;
export const SILHOUETTE_IOU_TARGET = 0.85;

export interface SilhouetteFitParams {
  globalScale: number;
  jawWidth: number;
  chinLength: number;
  skullHeight: number;
}

export interface SilhouetteValidationResult {
  frontalIoU: number;
  yaw30IoU: number;
  overallIoU: number;
  bestParams: SilhouetteFitParams;
}

const FACE_OVAL_IDS = [
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
  152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
];

/** Build 64x64 face/forehead/jaw reference silhouette mask from segmenter mask (if provided) or MediaPipe face-oval polygon. */
export function buildUserFaceSilhouetteMask(
  frame: KeptEnrollmentFrame,
  segMask?: { data: Uint8Array; width: number; height: number } | null
): Uint8Array {
  const S = SILHOUETTE_MASK_SIZE;
  const mask = new Uint8Array(S * S);
  const [u0, v0, u1, v1] = frame.cropBox;
  const spanU = Math.max(0.01, u1 - u0), spanV = Math.max(0.01, v1 - v0);

  // Extract face-oval polygon in crop [0..S] coordinates (slightly expanded upward for forehead/cranium)
  const polyX: number[] = [], polyY: number[] = [];
  const p10 = frame.landmarks[10], p152 = frame.landmarks[152];
  const faceH = Math.max(0.1, (p152?.y ?? 0.75) - (p10?.y ?? 0.25));
  for (const idx of FACE_OVAL_IDS) {
    const p = frame.landmarks[idx];
    if (!p) continue;
    const ux = ((p.x - u0) / spanU) * (S - 1);
    let vyNorm = (p.y - v0) / spanV;
    // Extend forehead landmarks gently upward to match cranium silhouette
    if (p.y < (p10?.y ?? 0.25) + faceH * 0.12) vyNorm -= (faceH * 0.22) / spanV;
    polyX.push(ux);
    polyY.push(vyNorm * (S - 1));
  }

  // Point-in-polygon rasterization for clean face/forehead/jaw contour
  const n = polyX.length;
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      let inside = false;
      for (let i = 0, j = n - 1; i < n; j = i++) {
        const yi = polyY[i], yj = polyY[j];
        const xi = polyX[i], xj = polyX[j];
        if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-6) + xi) {
          inside = !inside;
        }
      }
      if (inside) mask[y * S + x] = 1;
    }
  }

  // Intersect/union with MediaPipe selfie multiclass mask (categories 1=hair, 3=face-skin) if available!
  if (segMask && segMask.data.length >= segMask.width * segMask.height) {
    const { data, width, height } = segMask;
    const chinRow = Math.min(S - 1, Math.ceil((((p152?.y ?? 0.78) - v0) / spanV) * S + 2));
    for (let y = 0; y <= chinRow; y++) {
      const sy = Math.min(height - 1, Math.floor((y / S) * height));
      for (let x = 0; x < S; x++) {
        const sx = Math.min(width - 1, Math.floor((x / S) * width));
        const cat = data[sy * width + sx];
        if (cat === 3 || (cat === 1 && y < chinRow * 0.72)) {
          mask[y * S + x] = 1;
        }
      }
    }
  }
  return mask;
}

/** Rasterize Subject-Space avatar mesh silhouette at a frame's pose & intrinsics onto a 64x64 binary mask. */
export function rasterizeAvatarSilhouetteMask(params: {
  subjPositions: Float32Array;
  indices: Uint32Array;
  boxCtr: [number, number, number];
  boxSz: [number, number, number];
  fit: SilhouetteFitParams;
  frame: KeptEnrollmentFrame;
}): Uint8Array {
  const { subjPositions, indices, boxCtr, boxSz, fit, frame } = params;
  const S = SILHOUETTE_MASK_SIZE;
  const mask = new Uint8Array(S * S);
  const pose = parseMediaPipeFacialMatrix(frame.matrix, frame.landmarks);
  const intrArr = fitCropIntrinsicsLocal(frame, boxSz[0], boxSz[1]);
  const intr = { fx: intrArr[0], fy: intrArr[1], cx: intrArr[2], cy: intrArr[3] };

  const vCount = subjPositions.length / 3;
  const projU = new Float32Array(vCount);
  const projV = new Float32Array(vCount);
  const validV = new Uint8Array(vCount);
  const chinCutY = boxCtr[1] - boxSz[1] * 0.38;

  for (let i = 0; i < vCount; i++) {
    let x = subjPositions[i * 3];
    let y = subjPositions[i * 3 + 1];
    let z = subjPositions[i * 3 + 2];
    if (y < chinCutY) continue; // Focus silhouette IoU cleanly on face/forehead/jaw contour (exclude lower bust)

    // Apply bounded 4-parameter global deformation
    const jawMask = clamp((boxCtr[1] - y) / Math.max(0.1, boxSz[1] * 0.35), 0, 1);
    const skullMask = clamp((y - (boxCtr[1] + boxSz[1] * 0.08)) / Math.max(0.1, boxSz[1] * 0.35), 0, 1);
    x *= fit.globalScale * (1 + (fit.jawWidth - 1) * jawMask);
    y = boxCtr[1] + (y - boxCtr[1]) * fit.globalScale * (y < boxCtr[1] ? fit.chinLength : 1 + (fit.skullHeight - 1) * skullMask);
    z *= fit.globalScale;

    const p = projectSubjectPointToRawImage({ x, y, z }, pose, intr, SIL_CAM_DIST);
    projU[i] = p.u * (S - 1);
    projV[i] = p.v * (S - 1);
    validV[i] = 1;
  }

  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t], b = indices[t + 1], c = indices[t + 2];
    if (!validV[a] || !validV[b] || !validV[c]) continue;
    const x0 = projU[a], y0 = projV[a], x1 = projU[b], y1 = projV[b], x2 = projU[c], y2 = projV[c];
    const minX = Math.max(0, Math.floor(Math.min(x0, x1, x2))), maxX = Math.min(S - 1, Math.ceil(Math.max(x0, x1, x2)));
    const minY = Math.max(0, Math.floor(Math.min(y0, y1, y2))), maxY = Math.min(S - 1, Math.ceil(Math.max(y0, y1, y2)));
    const area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
    if (Math.abs(area) < 0.05) continue;
    const invA = 1 / area;
    for (let py = minY; py <= maxY; py++) {
      for (let px = minX; px <= maxX; px++) {
        const w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * invA;
        const w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * invA;
        const w2 = 1 - w0 - w1;
        if (w0 >= -0.02 && w1 >= -0.02 && w2 >= -0.02) {
          mask[py * S + px] = 1;
        }
      }
    }
  }
  return mask;
}

export function computeMaskIoU(a: Uint8Array, b: Uint8Array): number {
  let inter = 0, uni = 0;
  for (let i = 0; i < a.length; i++) {
    const av = a[i] > 0 ? 1 : 0, bv = b[i] > 0 ? 1 : 0;
    if (av && bv) inter++;
    if (av || bv) uni++;
  }
  return uni > 0 ? inter / uni : 0;
}

/**
 * Bounded 4-parameter search (globalScale, jawWidth, chinLength, skullHeight) at build time
 * optimizing face/forehead/jaw silhouette IoU across frontal and ±30° yaw frames.
 */
export function optimizeSilhouetteFit(params: {
  subjPositions: Float32Array;
  indices: Uint32Array;
  boxCtr: [number, number, number];
  boxSz: [number, number, number];
  frames: KeptEnrollmentFrame[];
  userMasks?: Array<Uint8Array | null>;
}): SilhouetteValidationResult {
  const { subjPositions, indices, boxCtr, boxSz, frames, userMasks } = params;
  const evalSet = frames
    .map((f, idx) => ({ f, mask: userMasks?.[idx] ?? buildUserFaceSilhouetteMask(f, null) }))
    .slice(0, 6);
  if (!evalSet.length) {
    return { frontalIoU: 0, yaw30IoU: 0, overallIoU: 0, bestParams: { globalScale: 1, jawWidth: 1, chinLength: 1, skullHeight: 1 } };
  }

  const scoreParams = (fit: SilhouetteFitParams) => {
    let fSum = 0, fCnt = 0, ySum = 0, yCnt = 0, allSum = 0;
    for (const item of evalSet) {
      const avMask = rasterizeAvatarSilhouetteMask({ subjPositions, indices, boxCtr, boxSz, fit, frame: item.f });
      const iou = computeMaskIoU(avMask, item.mask);
      allSum += iou;
      if (Math.abs(item.f.yaw) <= 14) { fSum += iou; fCnt++; }
      else { ySum += iou; yCnt++; }
    }
    const overall = allSum / evalSet.length;
    return {
      overall,
      frontal: fCnt > 0 ? fSum / fCnt : overall,
      yaw30: yCnt > 0 ? ySum / yCnt : overall,
    };
  };

  let best: SilhouetteFitParams = { globalScale: 1.0, jawWidth: 1.0, chinLength: 1.0, skullHeight: 1.0 };
  let bestScore = scoreParams(best);

  // Fast bounded coordinate descent (2 rounds, <= 24 evaluations total)
  const keys: Array<keyof SilhouetteFitParams> = ['globalScale', 'jawWidth', 'chinLength', 'skullHeight'];
  for (const step of [0.05, 0.025]) {
    for (const k of keys) {
      for (const delta of [-step, step]) {
        const cand: SilhouetteFitParams = { ...best, [k]: clamp(best[k] + delta, 0.90, 1.12) };
        const sc = scoreParams(cand);
        if (sc.overall > bestScore.overall + 0.002) {
          best = cand;
          bestScore = sc;
        }
      }
    }
  }

  return {
    frontalIoU: Number(bestScore.frontal.toFixed(4)),
    yaw30IoU: Number(bestScore.yaw30.toFixed(4)),
    overallIoU: Number(bestScore.overall.toFixed(4)),
    bestParams: best,
  };
}
