'use client';

import * as THREE from 'three';
import type { KeptEnrollmentFrame } from '@/lib/avatar/enrollment';
import type { LoadedArkitHeadAsset } from '@/lib/face3d/arkitHeadModule';
import { cielabD65ToSrgb01 } from '@/lib/face3d/arkitHeadModule';
import { ARKIT_52_NAMES } from '@/lib/OneEuroFilter';
import { samplePatchMedianRgb } from '@/lib/avatar/avatarUtils';
import { avatarDebugStore } from '@/lib/avatar/avatarDebug';
import { parseMediaPipeFacialMatrix, viewerPointToSubject } from '@/lib/avatar/coords';
import {
  executePerTexelBake,
  type BakeWorkerFrameInput,
  type BakeWorkerRequest,
  type BakeWorkerResponse,
} from '@/lib/avatar/bakeWorker';
import { rgbToCielab } from '@/lib/biomarkerAnalyzer';
import { SHARED_FACE_REGIONS } from '@/lib/faceRegionsGenerated';
import { clamp } from '@/lib/facialMath';

export const AVATAR_ATLAS_SIZE_HIGH = 1024;
export const AVATAR_ATLAS_SIZE_LOW = 512;
export const EXPOSURE_GAIN_MIN = 0.72;
export const EXPOSURE_GAIN_MAX = 1.38;
export const REPROJECTION_L1_WARN_THRESHOLD = 0.16;
export const REPROJECTION_SSIM_WARN_THRESHOLD = 0.68;
export const BAKE_CAMERA_DIST_UNITS = 4.2;

export interface BakedAvatarTexturesResult {
  atlasPng: string;
  heatmapPng: string;
  atlasSize: number;
  framesUsedCount: number;
  reprojectionL1: number;
  reprojectionSsim: number;
  atlasWarning: boolean;
  skinLab: [number, number, number];
  skinSrgb: [number, number, number];
  lipSrgb: [number, number, number];
  browSrgb: [number, number, number];
}

const srgbByteToLin = (v: number) => {
  const c = clamp(v / 255, 0.01, 1);
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
};

function computeSkinPatchRgb(img: ImageData, f: KeptEnrollmentFrame): [number, number, number] | null {
  const specs = SHARED_FACE_REGIONS.filter((r) => r.id === 'left_cheek' || r.id === 'right_cheek' || r.id === 'forehead');
  const samples = specs
    .map((s) => samplePatchMedianRgb(img, f.cropBox, f.landmarks, s.landmarks, true))
    .filter((v): v is [number, number, number] => Boolean(v));
  if (!samples.length) return null;
  return [
    samples.reduce((a, c) => a + c[0], 0) / samples.length,
    samples.reduce((a, c) => a + c[1], 0) / samples.length,
    samples.reduce((a, c) => a + c[2], 0) / samples.length,
  ];
}

function rgbaToDataUrl(rgba: Uint8ClampedArray, size: number): string {
  const c = document.createElement('canvas');
  c.width = size; c.height = size;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  img.data.set(rgba);
  ctx.putImageData(img, 0, 0);
  return c.toDataURL('image/png');
}

export function runBakeWorkerTask(req: BakeWorkerRequest): Promise<BakeWorkerResponse> {
  if (typeof Worker === 'undefined') {
    return Promise.resolve(executePerTexelBake(req));
  }
  return new Promise((resolve) => {
    let settled = false;
    try {
      const worker = new Worker(new URL('./bakeWorker.ts', import.meta.url));
      const timer = window.setTimeout(() => {
        if (!settled) { settled = true; worker.terminate(); resolve(executePerTexelBake(req)); }
      }, 14000);
      worker.onmessage = (ev: MessageEvent<BakeWorkerResponse>) => {
        if (settled) return;
        settled = true;
        window.clearTimeout(timer);
        worker.terminate();
        resolve(ev.data);
      };
      worker.onerror = () => {
        if (settled) return;
        settled = true;
        window.clearTimeout(timer);
        worker.terminate();
        resolve(executePerTexelBake(req));
      };
      worker.postMessage(req);
    } catch {
      resolve(executePerTexelBake(req));
    }
  });
}

/** Fit pinhole intrinsics [fx, fy, cx, cy] in crop UV space from raw unmirrored landmarks & subject-space box size. */
export function fitFrameCropIntrinsics(
  f: KeptEnrollmentFrame,
  szX: number,
  szY: number,
  camDist = BAKE_CAMERA_DIST_UNITS
): [number, number, number, number] {
  const [u0, v0, u1, v1] = f.cropBox;
  const spanU = Math.max(0.01, u1 - u0);
  const spanV = Math.max(0.01, v1 - v0);
  const p168 = f.landmarks[168], p152 = f.landmarks[152], p10 = f.landmarks[10], p234 = f.landmarks[234], p454 = f.landmarks[454];
  const cx = clamp(((p168?.x ?? 0.5) - u0) / spanU, 0.18, 0.82);
  const cy = clamp((((p10?.y ?? 0.25) + (p152?.y ?? 0.75)) * 0.5 - v0) / spanV, 0.18, 0.82);
  const faceW = clamp(Math.abs((p454?.x ?? 0.7) - (p234?.x ?? 0.3)) / spanU, 0.22, 0.92);
  const faceH = clamp(Math.abs((p152?.y ?? 0.75) - (p10?.y ?? 0.25)) / spanV, 0.22, 0.92);
  // Perspective scale: at average face plane z ~ 0.36, depth = camDist - 0.36
  const effDepth = Math.max(0.8, camDist - 0.36);
  const fx = (faceW / Math.max(0.2, szX * 0.84)) * effDepth;
  const fy = (faceH / Math.max(0.2, szY * 0.68)) * effDepth;
  return [fx, fy, cx, cy];
}

/** Build posed Subject-Space vertex array for a single frame by applying its own blendshapes onto morph targets. */
function buildFramePosedSubjectPositions(
  baseSubjPos: Float32Array,
  headMesh: THREE.Mesh,
  arkitToMorphIdx: Int16Array,
  blendshapes: Record<string, number>,
  mirrorX: boolean
): Float32Array {
  const out = new Float32Array(baseSubjPos);
  const morphPositions = headMesh.geometry.morphAttributes.position as THREE.BufferAttribute[] | undefined;
  if (!morphPositions || !morphPositions.length) return out;
  const xSign = mirrorX ? -1 : 1;
  for (let i = 0; i < ARKIT_52_NAMES.length; i++) {
    const w = clamp(blendshapes[ARKIT_52_NAMES[i]] ?? 0, 0, 1);
    if (w < 0.04) continue;
    const mi = arkitToMorphIdx[i];
    if (mi < 0 || mi >= morphPositions.length) continue;
    const mArr = morphPositions[mi].array as Float32Array;
    if (mArr.length !== out.length) continue;
    for (let k = 0; k < out.length; k += 3) {
      out[k] += mArr[k] * w * xSign;
      out[k + 1] += mArr[k + 1] * w;
      out[k + 2] += mArr[k + 2] * w;
    }
  }
  return out;
}

/**
 * Per-texel Linear RGB multi-view UV atlas baker (Web Worker) with posed projection & L1/SSIM self-check.
 * Uses RAW unmirrored frames + Subject-Space coordinates from lib/avatar/coords.ts (never double-mirrored!).
 */
export async function bakePersonalAvatarAtlas(
  asset: LoadedArkitHeadAsset,
  frames: KeptEnrollmentFrame[],
  atlasSize = AVATAR_ATLAS_SIZE_HIGH,
  wearingGlasses = false
): Promise<BakedAvatarTexturesResult> {
  const t0 = performance.now();
  const neutral = frames.find((f) => f.poseId === 'neutral' || f.poseId === 'yaw_0') ?? frames[0];
  const nImg = neutral.cropCanvas.getContext('2d', { willReadFrequently: true })!
    .getImageData(0, 0, neutral.cropCanvas.width, neutral.cropCanvas.height);

  const neutralSkinRgb = computeSkinPatchRgb(nImg, neutral) ?? [202, 160, 134];
  const labObj = rgbToCielab(neutralSkinRgb[0], neutralSkinRgb[1], neutralSkinRgb[2], 88);
  const skinLab: [number, number, number] = [labObj.l, labObj.a, labObj.b];
  const skinSrgb = cielabD65ToSrgb01(labObj.l, labObj.a, labObj.b);

  const lipRgb = samplePatchMedianRgb(nImg, neutral.cropBox, neutral.landmarks, [0, 13, 14, 17, 61, 291], true) ?? [172, 102, 98];
  const browRgb = samplePatchMedianRgb(nImg, neutral.cropBox, neutral.landmarks, [70, 63, 105, 66, 107, 300, 293, 334, 296, 336], false) ?? [58, 44, 38];
  const lipSrgb: [number, number, number] = [lipRgb[0] / 255, lipRgb[1] / 255, lipRgb[2] / 255];
  const browSrgb: [number, number, number] = [browRgb[0] / 255, browRgb[1] / 255, browRgb[2] / 255];

  const viewFrames = frames.filter((f) =>
    f.poseId === 'neutral' ||
    f.poseId.startsWith('turn_') ||
    f.poseId.startsWith('yaw_') ||
    f.poseId.startsWith('pitch_')
  ).slice(0, 14);
  const useFrames = viewFrames.length > 0 ? viewFrames : frames.slice(0, 6);

  const refLin: [number, number, number] = [
    srgbByteToLin(neutralSkinRgb[0]), srgbByteToLin(neutralSkinRgb[1]), srgbByteToLin(neutralSkinRgb[2]),
  ];

  const headEntry = asset.morphMeshes[0];
  const headMesh = headEntry?.mesh;
  let atlasPng = '';
  let heatmapPng = '';
  let framesUsedCount = 0;
  let reprojectionL1 = 1.0;
  let reprojectionSsim = 0.0;

  if (headMesh) {
    const geom = headMesh.geometry;
    const pos = geom.attributes.position as THREE.BufferAttribute;
    const nrm = geom.attributes.normal as THREE.BufferAttribute;
    const uv = geom.attributes.uv as THREE.BufferAttribute;
    const idx = geom.index;
    const vCount = pos.count;
    const subjPts = new Float32Array(vCount * 3);
    const subjNrm = new Float32Array(vCount * 3);
    const uvFlat = new Float32Array(vCount * 2);
    const box = new THREE.Box3(), tmpV = new THREE.Vector3();
    const isMirrored = asset.geometryMirroredForPreview;

    // Geometry is already baked into metric normalizedRoot coordinates; convert cleanly to Subject Space!
    for (let i = 0; i < vCount; i++) {
      const sp = viewerPointToSubject({ x: pos.getX(i), y: pos.getY(i), z: pos.getZ(i) }, isMirrored);
      const sn = viewerPointToSubject({ x: nrm.getX(i), y: nrm.getY(i), z: nrm.getZ(i) }, isMirrored);
      subjPts[i * 3] = sp.x; subjPts[i * 3 + 1] = sp.y; subjPts[i * 3 + 2] = sp.z;
      subjNrm[i * 3] = sn.x; subjNrm[i * 3 + 1] = sn.y; subjNrm[i * 3 + 2] = sn.z;
      uvFlat[i * 2] = uv.getX(i); uvFlat[i * 2 + 1] = uv.getY(i);
      box.expandByPoint(tmpV.set(sp.x, sp.y, sp.z));
    }
    const szX = Math.max(0.2, box.max.x - box.min.x);
    const szY = Math.max(0.2, box.max.y - box.min.y);

    const workerFrames: BakeWorkerFrameInput[] = useFrames.map((f) => {
      const im = f.cropCanvas.getContext('2d', { willReadFrequently: true })!
        .getImageData(0, 0, f.cropCanvas.width, f.cropCanvas.height);
      const fSkin = computeSkinPatchRgb(im, f) ?? neutralSkinRgb;
      const gainLin: [number, number, number] = [
        clamp(refLin[0] / srgbByteToLin(fSkin[0]), EXPOSURE_GAIN_MIN, EXPOSURE_GAIN_MAX),
        clamp(refLin[1] / srgbByteToLin(fSkin[1]), EXPOSURE_GAIN_MIN, EXPOSURE_GAIN_MAX),
        clamp(refLin[2] / srgbByteToLin(fSkin[2]), EXPOSURE_GAIN_MIN, EXPOSURE_GAIN_MAX),
      ];
      const pose = parseMediaPipeFacialMatrix(f.matrix, f.landmarks);
      const intrinsics = fitFrameCropIntrinsics(f, szX, szY, BAKE_CAMERA_DIST_UNITS);
      const posedPositions = buildFramePosedSubjectPositions(
        subjPts,
        headMesh,
        headEntry.arkitToMorphIdx,
        f.blendshapes || {},
        isMirrored
      );
      let eyeExcl: [number, number, number, number] | undefined;
      if (wearingGlasses && f.landmarks.length >= 468) {
        const [u0, v0, u1, v1] = f.cropBox;
        const spanU = Math.max(0.01, u1 - u0), spanV = Math.max(0.01, v1 - v0);
        eyeExcl = [
          clamp((Math.min(f.landmarks[33].x, f.landmarks[234].x) - u0) / spanU - 0.03, 0, 1),
          clamp((Math.min(f.landmarks[70].y, f.landmarks[300].y) - v0) / spanV - 0.02, 0, 1),
          clamp((Math.max(f.landmarks[263].x, f.landmarks[454].x) - u0) / spanU + 0.03, 0, 1),
          clamp((Math.max(f.landmarks[111].y, f.landmarks[340].y) - v0) / spanV + 0.04, 0, 1),
        ];
      }
      return {
        yaw: pose.yawDeg,
        pitch: pose.pitchDeg,
        roll: pose.rollDeg,
        sharpness: f.sharpness,
        width: im.width,
        height: im.height,
        rgba: im.data,
        gainLin,
        poseColMajor: pose.matrixColMajor,
        posedPositions,
        intrinsics,
        camDist: BAKE_CAMERA_DIST_UNITS,
        eyeExcl,
      };
    });

    const indices = idx ? Uint32Array.from(idx.array as ArrayLike<number>) : Uint32Array.from({ length: vCount }, (_, i) => i);
    const res = await runBakeWorkerTask({
      atlasSize,
      positions: subjPts,
      normals: subjNrm,
      uvs: uvFlat,
      indices,
      boxMin: [box.min.x, box.min.y, box.min.z],
      boxMax: [box.max.x, box.max.y, box.max.z],
      skinSrgb,
      frames: workerFrames,
    });
    atlasPng = rgbaToDataUrl(res.atlasRgba, res.atlasSize);
    heatmapPng = rgbaToDataUrl(res.heatmapRgba, res.atlasSize);
    framesUsedCount = res.framesUsedCount;
    reprojectionL1 = res.reprojectionL1;
    reprojectionSsim = res.reprojectionSsim;
  }

  const atlasWarning =
    reprojectionL1 > REPROJECTION_L1_WARN_THRESHOLD || reprojectionSsim < REPROJECTION_SSIM_WARN_THRESHOLD;

  avatarDebugStore.recordTiming({ atlasMs: performance.now() - t0 });
  avatarDebugStore.setQualityMetrics({ reprojectionL1, reprojectionSsim, framesUsed: framesUsedCount, atlasWarning });
  avatarDebugStore.setBakeDiagnostics({
    atlasPreviewUrl: atlasPng || null,
    heatmapPreviewUrl: heatmapPng || null,
    framesUsedCount,
    keptFrames: frames.map((f) => ({
      poseId: f.poseId, yaw: f.yaw, pitch: f.pitch, sharpness: f.sharpness, usedInBake: useFrames.includes(f),
    })),
  });

  // If atlas reprojection error exceeds threshold, default viewer texture mode to "Aralash" (atlas + live center)
  if (atlasWarning && avatarDebugStore.state.textureSourceMode === 'atlas') {
    avatarDebugStore.setTextureSourceMode('blend');
  }

  return {
    atlasPng, heatmapPng, atlasSize, framesUsedCount, reprojectionL1, reprojectionSsim, atlasWarning,
    skinLab, skinSrgb, lipSrgb, browSrgb,
  };
}
