/**
 * Optional internal MediaPipe ROI-crop helper (NEVER shown to the user; live preview is always
 * the full, unmodified camera frame). Default OFF (`ENABLE_ROI_CROP = false`) unless proven
 * to measurably improve FPS on target hardware.
 */

export const ENABLE_ROI_CROP = false;

export interface InternalRoiBox {
  /** Normalized [0..1] top-left X in full camera frame */
  x: number;
  /** Normalized [0..1] top-left Y in full camera frame */
  y: number;
  /** Normalized [0..1] width in full camera frame */
  w: number;
  /** Normalized [0..1] height in full camera frame */
  h: number;
}

export interface Point3DLike {
  x: number;
  y: number;
  z: number;
}

const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v);

/**
 * Compute an internal face-centered ROI crop box in normalized [0..1] full-frame coords
 * from the previous frame's full-frame landmarks (strictly for optional internal MediaPipe speedup).
 */
export function computeInternalFaceRoi(
  prevFullLandmarks: ArrayLike<{ x: number; y: number }> | null | undefined,
  marginScale = 1.75
): InternalRoiBox | null {
  if (!prevFullLandmarks || prevFullLandmarks.length < 16) return null;
  let minX = 1;
  let maxX = 0;
  let minY = 1;
  let maxY = 0;
  for (let i = 0; i < prevFullLandmarks.length; i++) {
    const p = prevFullLandmarks[i];
    if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y)) continue;
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  if (maxX <= minX || maxY <= minY) return null;

  const cx = 0.5 * (minX + maxX);
  const cy = 0.5 * (minY + maxY);
  const w = Math.min(1, Math.max(0.32, (maxX - minX) * marginScale));
  const h = Math.min(1, Math.max(0.32, (maxY - minY) * marginScale));
  if (w >= 0.96 && h >= 0.96) return null;

  const x = clamp01(Math.min(1 - w, Math.max(0, cx - w * 0.5)));
  const y = clamp01(Math.min(1 - h, Math.max(0, cy - h * 0.5)));
  return { x, y, w, h };
}

/**
 * Map normalized [0..1] landmarks detected inside an internal ROI crop back into exact
 * full-frame normalized [0..1] coordinates (scaling z by roi.w to preserve MediaPipe width-normalized depth).
 */
export function mapRoiLandmarksToFullFrame<T extends Point3DLike>(
  roiLandmarks: readonly T[],
  roi: InternalRoiBox | null | undefined
): T[] {
  if (!roi || (roi.x === 0 && roi.y === 0 && roi.w >= 0.999 && roi.h >= 0.999)) {
    return roiLandmarks.slice();
  }
  return roiLandmarks.map((lm) => ({
    ...lm,
    x: roi.x + lm.x * roi.w,
    y: roi.y + lm.y * roi.h,
    z: lm.z * roi.w,
  }));
}

/**
 * Check whether the face sits inside the static dashed guide oval (never moves/zooms the preview!).
 */
export function evaluateFaceInStaticGuide(
  faceCx: number,
  faceCy: number,
  faceHeightRatio: number
): { inCenter: boolean; inDistance: boolean; hintKind: 'ok' | 'center' | 'too_close' | 'too_far' } {
  const inCenter = Math.abs(faceCx - 0.5) <= 0.17 && Math.abs(faceCy - 0.5) <= 0.19;
  const tooClose = faceHeightRatio > 0.68;
  const tooFar = faceHeightRatio < 0.25;
  const inDistance = !tooClose && !tooFar;
  const hintKind = !inCenter ? 'center' : tooClose ? 'too_close' : tooFar ? 'too_far' : 'ok';
  return { inCenter, inDistance, hintKind };
}
