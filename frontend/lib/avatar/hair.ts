'use client';

import * as THREE from 'three';
import type { KeptEnrollmentFrame } from '@/lib/avatar/enrollment';
import type { AvatarHairProfile, HairPreset } from '@/lib/avatar/profileStore';
import type { LoadedArkitHeadAsset } from '@/lib/face3d/arkitHeadModule';
import { clamp } from '@/lib/facialMath';
import { medianOf, toHexRgb } from '@/lib/avatar/avatarUtils';
import { parseMediaPipeFacialMatrix, projectSubjectPointToRawImage, viewerPointToSubject } from '@/lib/avatar/coords';
import { BAKE_CAMERA_DIST_UNITS, fitFrameCropIntrinsics, runBakeWorkerTask } from '@/lib/avatar/textureBake';
import { CANONICAL_IPD_MM } from '@/lib/avatar/eyeSockets';
import { avatarDebugStore } from '@/lib/avatar/avatarDebug';
import type { BakeWorkerFrameInput } from '@/lib/avatar/bakeWorker';

export const HAIR_SEGMENTER_MODEL_URL = '/models/selfie_multiclass_256x256.tflite';
export const HAIR_MAX_OUTWARD_MM = 52; // 4-6 cm max carved visual-hull offset
export const HAIR_MAX_VOLUME_SCALE = 1.18;

export interface FrameSegMask {
  data: Uint8Array;
  width: number;
  height: number;
}

/** Run MediaPipe ImageSegmenter (selfie multiclass: 1=hair, 3=face-skin) across kept yaw frames & carve visual-hull hair + hair atlas. */
export async function analyzeHairFromEnrollment(
  frames: KeptEnrollmentFrame[],
  asset?: LoadedArkitHeadAsset | null
): Promise<{ hair: AvatarHairProfile; segMasks: Array<FrameSegMask | null> }> {
  const t0 = performance.now();
  const sampleFrames = frames
    .filter((f) => f.poseId === 'neutral' || f.poseId === 'yaw_0' || f.poseId.startsWith('turn_') || f.poseId.startsWith('yaw_') || f.poseId.startsWith('pitch_'))
    .slice(0, 6);
  const useFrames = sampleFrames.length > 0 ? sampleFrames : frames.slice(0, 3);
  const fallback: AvatarHairProfile = { preset: 'short', colorHex: '#241c18', hairlineY: 0.24, lengthRatio: 0.34, volumeRatio: 0.42 };
  if (!useFrames.length) return { hair: fallback, segMasks: [] };

  let segmenter: any = null;
  const rs: number[] = [], gs: number[] = [], bs: number[] = [];
  const segMasks: Array<FrameSegMask | null> = [];
  let totalHairPx = 0, totalPx = 0, belowEarPx = 0, minHairY = 1, maxHairY = 0;

  try {
    const { FilesetResolver, ImageSegmenter } = await import('@mediapipe/tasks-vision');
    const resolver = await FilesetResolver.forVisionTasks('/wasm').catch(() =>
      FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm')
    );
    segmenter = await ImageSegmenter.createFromOptions(resolver, {
      baseOptions: { modelAssetPath: HAIR_SEGMENTER_MODEL_URL, delegate: 'CPU' },
      runningMode: 'IMAGE', outputCategoryMask: true, outputConfidenceMasks: false,
    });
    for (const f of useFrames) {
      const res = segmenter.segment(f.cropCanvas);
      const mask = res?.categoryMask;
      const rawMask: Uint8Array | null = mask?.getAsUint8Array?.() ?? null;
      const mw = mask?.width ?? f.cropCanvas.width, mh = mask?.height ?? f.cropCanvas.height;
      const copy = rawMask ? new Uint8Array(rawMask) : null;
      segMasks.push(copy ? { data: copy, width: mw, height: mh } : null);
      const img = f.cropCanvas.getContext('2d', { willReadFrequently: true })?.getImageData(0, 0, f.cropCanvas.width, f.cropCanvas.height);
      const [, v0, , v1] = f.cropBox;
      const earYNorm = clamp(((f.landmarks[234]?.y ?? 0.5) - v0) / Math.max(0.01, v1 - v0), 0.1, 0.9);
      if (copy && img) {
        const sx = img.width / mw, sy = img.height / mh;
        for (let y = 0; y < mh; y += 2) {
          for (let x = 0; x < mw; x += 2) {
            totalPx++;
            if (copy[y * mw + x] !== 1) continue;
            totalHairPx++;
            const yn = y / mh;
            if (yn < minHairY) minHairY = yn;
            if (yn > maxHairY) maxHairY = yn;
            if (yn > earYNorm) belowEarPx++;
            const o = (clamp(Math.floor(y * sy), 0, img.height - 1) * img.width + clamp(Math.floor(x * sx), 0, img.width - 1)) * 4;
            const r = img.data[o], g = img.data[o + 1], b = img.data[o + 2];
            if (Math.max(r, g, b) > 215 && Math.max(r, g, b) - Math.min(r, g, b) < 25) continue;
            rs.push(r); gs.push(g); bs.push(b);
          }
        }
      }
      mask?.close?.();
    }
  } catch {
    const nf = useFrames[0];
    const img = nf.cropCanvas.getContext('2d', { willReadFrequently: true })?.getImageData(0, 0, nf.cropCanvas.width, nf.cropCanvas.height);
    if (img) {
      const [u0, v0, u1, v1] = nf.cropBox;
      const fx = clamp(((nf.landmarks[10].x - u0) / Math.max(0.01, u1 - u0)) * img.width, 16, img.width - 16);
      const fy = clamp(((nf.landmarks[10].y - v0) / Math.max(0.01, v1 - v0)) * img.height - 22, 6, img.height - 16);
      for (let dy = -10; dy <= 6; dy += 2) {
        for (let dx = -22; dx <= 22; dx += 2) {
          const o = (Math.round(fy + dy) * img.width + Math.round(fx + dx)) * 4;
          rs.push(img.data[o]); gs.push(img.data[o + 1]); bs.push(img.data[o + 2]);
        }
      }
      totalHairPx = 120; totalPx = 1000;
    }
  } finally {
    try { segmenter?.close?.(); } catch {}
  }

  const medR = clamp(medianOf(rs, 42), 18, 225), medG = clamp(medianOf(gs, 34), 14, 210), medB = clamp(medianOf(bs, 28), 12, 195);
  const colorHex = toHexRgb(medR, medG, medB);
  const areaRatio = totalPx > 0 ? totalHairPx / totalPx : 0.14;
  const belowEarRatio = totalHairPx > 0 ? belowEarPx / totalHairPx : 0.15;
  const extentY = maxHairY > minHairY ? maxHairY - minHairY : 0.35;
  let preset: HairPreset = 'short';
  if (areaRatio < 0.025) preset = 'bald';
  else if (belowEarRatio > 0.38 && extentY > 0.62) preset = 'long';
  else if (belowEarRatio > 0.18 && extentY > 0.46) preset = 'medium';
  else if (areaRatio > 0.08 && belowEarRatio < 0.10 && extentY < 0.38) preset = 'tied_back';

  // A5 Visual-Hull Carving + Real Hair Pixel Atlas Baking (in Subject Space, strictly child of head group!)
  let hullOffsetsMm: number[] | undefined;
  let hairAtlasPng: string | undefined;
  const capData = asset?.hairRig.getCapMeshData();
  if (asset && capData && preset !== 'bald' && segMasks.some((m) => m !== null)) {
    const ipd = Math.max(0.22, asset.leftEye.center.distanceTo(asset.rightEye.center));
    const mmPerUnit = CANONICAL_IPD_MM / ipd;
    const isMirrored = asset.geometryMirroredForPreview;
    const headBox = new THREE.Box3().setFromObject(asset.morphMeshes[0]?.mesh ?? asset.normalizedRoot);
    const hSz = new THREE.Vector3(); headBox.getSize(hSz);

    const vCount = capData.basePos.length / 3;
    const offsetsMm = new Float32Array(vCount);
    const seenCounts = new Uint8Array(vCount);
    const frameInfos = useFrames.map((f, i) => ({
      f,
      mask: segMasks[i] ?? null,
      pose: parseMediaPipeFacialMatrix(f.matrix, f.landmarks),
      intr: fitFrameCropIntrinsics(f, hSz.x, hSz.y, BAKE_CAMERA_DIST_UNITS),
    }));

    // Coarse ray-march visual-hull carving per skull vertex (4 mm steps up to 52 mm)
    let sumSeenMm = 0, cntSeen = 0;
    for (let i = 0; i < vCount; i++) {
      const alpha = capData.alphas[i];
      if (alpha < 0.08) { offsetsMm[i] = 1.5; continue; }
      const sp = viewerPointToSubject({ x: capData.basePos[i * 3], y: capData.basePos[i * 3 + 1], z: capData.basePos[i * 3 + 2] }, isMirrored);
      const sn = viewerPointToSubject({ x: capData.baseNrm[i * 3], y: capData.baseNrm[i * 3 + 1], z: capData.baseNrm[i * 3 + 2] }, isMirrored);

      let maxValidMm = 4.0;
      let visibleViews = 0;
      for (let stepMm = 4; stepMm <= HAIR_MAX_OUTWARD_MM; stepMm += 4) {
        const dU = stepMm / mmPerUnit;
        const cand = { x: sp.x + sn.x * dU, y: sp.y + sn.y * dU, z: sp.z + sn.z * dU };
        let insideAny = 0, tested = 0;
        for (const fi of frameInfos) {
          if (!fi.mask) continue;
          const m = fi.pose.matrixColMajor;
          const cosA = sn.x * m[2] + sn.y * m[6] + sn.z * m[10];
          if (cosA < -0.15) continue;
          const pr = projectSubjectPointToRawImage(cand, fi.pose, { fx: fi.intr[0], fy: fi.intr[1], cx: fi.intr[2], cy: fi.intr[3] }, BAKE_CAMERA_DIST_UNITS);
          if (pr.u < 0.02 || pr.u > 0.98 || pr.v < 0.02 || pr.v > 0.98) continue;
          tested++;
          const mx = Math.min(fi.mask.width - 1, Math.floor(pr.u * fi.mask.width));
          const my = Math.min(fi.mask.height - 1, Math.floor(pr.v * fi.mask.height));
          if (fi.mask.data[my * fi.mask.width + mx] === 1) insideAny++;
        }
        if (tested > 0) {
          visibleViews = Math.max(visibleViews, tested);
          if (insideAny >= Math.ceil(tested * 0.5)) maxValidMm = stepMm;
          else break;
        }
      }
      if (visibleViews > 0) {
        offsetsMm[i] = maxValidMm * Math.pow(alpha, 0.7);
        seenCounts[i] = 1;
        sumSeenMm += offsetsMm[i];
        cntSeen++;
      }
    }

    // Blend unseen back/sides smoothly to clamped ellipsoid offset
    const fallbackMm = cntSeen > 0 ? clamp(sumSeenMm / cntSeen, 6, 26) : preset === 'short' ? 8 : 16;
    for (let i = 0; i < vCount; i++) {
      if (!seenCounts[i]) offsetsMm[i] = fallbackMm * Math.pow(capData.alphas[i], 0.75);
    }

    // 3 Laplacian smoothing passes over cap triangles
    const adj: number[][] = Array.from({ length: vCount }, () => []);
    for (let t = 0; t < capData.indices.length; t += 3) {
      const a = capData.indices[t], b = capData.indices[t + 1], c = capData.indices[t + 2];
      adj[a].push(b, c); adj[b].push(a, c); adj[c].push(a, b);
    }
    const tmpOff = new Float32Array(vCount);
    for (let pass = 0; pass < 3; pass++) {
      for (let i = 0; i < vCount; i++) {
        const nb = adj[i];
        if (!nb.length) { tmpOff[i] = offsetsMm[i]; continue; }
        let s = offsetsMm[i] * 2;
        for (let k = 0; k < nb.length; k++) s += offsetsMm[nb[k]];
        tmpOff[i] = clamp(s / (nb.length + 2), 1.5, HAIR_MAX_OUTWARD_MM);
      }
      offsetsMm.set(tmpOff);
    }
    hullOffsetsMm = Array.from(offsetsMm, (v) => Number(v.toFixed(1)));

    // Bake REAL hair pixels onto carved hair cap using the exact same Web Worker bake pipeline!
    const carvedSubjPos = new Float32Array(vCount * 3);
    const carvedSubjNrm = new Float32Array(vCount * 3);
    const cBox = new THREE.Box3(), tv = new THREE.Vector3();
    for (let i = 0; i < vCount; i++) {
      const sp = viewerPointToSubject({ x: capData.basePos[i * 3], y: capData.basePos[i * 3 + 1], z: capData.basePos[i * 3 + 2] }, isMirrored);
      const sn = viewerPointToSubject({ x: capData.baseNrm[i * 3], y: capData.baseNrm[i * 3 + 1], z: capData.baseNrm[i * 3 + 2] }, isMirrored);
      const dU = offsetsMm[i] / mmPerUnit;
      carvedSubjPos[i * 3] = sp.x + sn.x * dU;
      carvedSubjPos[i * 3 + 1] = sp.y + sn.y * dU;
      carvedSubjPos[i * 3 + 2] = sp.z + sn.z * dU;
      carvedSubjNrm[i * 3] = sn.x; carvedSubjNrm[i * 3 + 1] = sn.y; carvedSubjNrm[i * 3 + 2] = sn.z;
      cBox.expandByPoint(tv.set(carvedSubjPos[i * 3], carvedSubjPos[i * 3 + 1], carvedSubjPos[i * 3 + 2]));
    }
    const hairBakeFrames: BakeWorkerFrameInput[] = frameInfos.map((fi) => {
      const im = fi.f.cropCanvas.getContext('2d', { willReadFrequently: true })!
        .getImageData(0, 0, fi.f.cropCanvas.width, fi.f.cropCanvas.height);
      return {
        yaw: fi.pose.yawDeg, pitch: fi.pose.pitchDeg, roll: fi.pose.rollDeg, sharpness: fi.f.sharpness,
        width: im.width, height: im.height, rgba: im.data, gainLin: [1, 1, 1],
        poseColMajor: fi.pose.matrixColMajor, posedPositions: carvedSubjPos,
        intrinsics: fi.intr, camDist: BAKE_CAMERA_DIST_UNITS,
      };
    });
    const bakedHair = await runBakeWorkerTask({
      atlasSize: 256,
      positions: carvedSubjPos,
      normals: carvedSubjNrm,
      uvs: capData.uvs,
      indices: capData.indices,
      boxMin: [cBox.min.x, cBox.min.y, cBox.min.z],
      boxMax: [cBox.max.x, cBox.max.y, cBox.max.z],
      skinSrgb: [medR / 255, medG / 255, medB / 255],
      frames: hairBakeFrames,
      fullSurfaceMode: true,
    });
    const hc = document.createElement('canvas');
    hc.width = bakedHair.atlasSize; hc.height = bakedHair.atlasSize;
    const hctx = hc.getContext('2d');
    if (hctx) {
      const himg = hctx.createImageData(bakedHair.atlasSize, bakedHair.atlasSize);
      himg.data.set(bakedHair.atlasRgba);
      hctx.putImageData(himg, 0, 0);
      hairAtlasPng = hc.toDataURL('image/png');
    }
  }

  avatarDebugStore.recordTiming({ hairMs: performance.now() - t0 });
  return {
    hair: {
      preset,
      colorHex,
      hairlineY: Number(clamp(minHairY, 0.08, 0.42).toFixed(3)),
      lengthRatio: Number(clamp(extentY, 0, 1).toFixed(3)),
      volumeRatio: Number(clamp(areaRatio * 3.5, 0, 1).toFixed(3)),
      hairAtlasPng,
      hullOffsetsMm,
    },
    segMasks,
  };
}

function createRadialStrandTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 256; c.height = 256;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#848484'; ctx.fillRect(0, 0, 256, 256);
  for (let i = 0; i < 640; i++) {
    const a = (i / 640) * Math.PI * 2;
    const lum = 100 + ((i * 47) % 88);
    ctx.strokeStyle = `rgba(${lum},${lum},${lum},0.62)`;
    ctx.lineWidth = 0.9 + (i % 3) * 0.4;
    ctx.beginPath();
    ctx.moveTo(128 + Math.cos(a) * 4, 128 + Math.sin(a) * 4);
    ctx.quadraticCurveTo(128 + Math.cos(a + 0.12) * 72, 128 + Math.sin(a + 0.12) * 72, 128 + Math.cos(a) * 182, 128 + Math.sin(a) * 182);
    ctx.stroke();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping; tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.flipY = false;
  tex.anisotropy = 4;
  return tex;
}

export interface PersonalHairRig {
  group: THREE.Group;
  setPreset: (preset: HairPreset) => void;
  setColor: (hex: string) => void;
  setRealHairVisualHull: (hullOffsetsMm?: number[] | null, hairAtlasTex?: THREE.Texture | null) => void;
  setDetailLevel: (level: 'high' | 'low' | 'off') => void;
  setWireframe: (wire: boolean) => void;
  getCapMeshData: () => { basePos: Float32Array; baseNrm: Float32Array; uvs: Float32Array; alphas: Float32Array; indices: Uint32Array } | null;
  dispose: () => void;
}

/**
 * Single-head-group skull-hugging hair rig (ZERO separate pivot or pose offset!).
 * Supports carved visual-hull real-pixel hair atlas + matte anisotropic sheen (roughness 0.66, zero clearcoat).
 */
export function createPersonalHairRig(
  headBox: THREE.Box3,
  headMesh?: THREE.Mesh | null,
  eyeCenterY?: number,
  mmPerUnit = 166.0
): PersonalHairRig {
  const sz = new THREE.Vector3(), ctr = new THREE.Vector3();
  headBox.getSize(sz); headBox.getCenter(ctr);
  const root = new THREE.Group();
  root.name = 'AvatarHairRoot';

  const fallbackStrandTex = createRadialStrandTexture();
  let realHairAtlasTex: THREE.Texture | null = null;
  const uHairSheenColor = { value: new THREE.Color('#5a4b42') };
  const mat = new THREE.MeshStandardMaterial({
    map: fallbackStrandTex, color: new THREE.Color('#241c18'), roughness: 0.66, metalness: 0.01,
    envMapIntensity: 0.30, transparent: true, alphaTest: 0.06, depthWrite: true, side: THREE.FrontSide,
  });
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uHairSheenColor = uHairSheenColor;
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nattribute float aHairAlpha;\nvarying float vHairAlpha;\nvarying vec3 vHairNrm;\nvarying vec3 vHairViewPos;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvHairAlpha = aHairAlpha;')
      .replace('#include <project_vertex>', '#include <project_vertex>\nvHairNrm = normalize(normalMatrix * objectNormal);\nvHairViewPos = -mvPosition.xyz;');
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\nuniform vec3 uHairSheenColor;\nvarying float vHairAlpha;\nvarying vec3 vHairNrm;\nvarying vec3 vHairViewPos;')
      .replace('#include <dithering_fragment>', `
        vec3 hV = normalize(vHairViewPos);
        vec3 hH = normalize(hV + normalize(vec3(0.35, 0.72, 0.60)));
        float aniso = pow(clamp(1.0 - abs(dot(normalize(vHairNrm), hH)), 0.0, 1.0), 4.0);
        gl_FragColor.rgb += uHairSheenColor * aniso * 0.07;
        gl_FragColor.a *= clamp(vHairAlpha, 0.0, 1.0);
        if (gl_FragColor.a < 0.06) discard;
        #include <dithering_fragment>
      `);
  };
  mat.customProgramCacheKey = () => 'neuropain-skull-hair-v3';

  let basePos = new Float32Array(0), baseNrm = new Float32Array(0), uvArr = new Float32Array(0), alphaArr = new Float32Array(0);
  let triIndicesArr = new Uint32Array(0);
  const capGeom = new THREE.BufferGeometry();
  let validSkullFit = false;
  let skullHalfW = sz.x * 0.48, skullCtrZ = ctr.z;
  const eY = eyeCenterY ?? (ctr.y + sz.y * 0.04);
  let skullH = Math.max(0.28, headBox.max.y - eY);

  if (headMesh) {
    // headMesh.geometry is ALREADY baked into metric normalizedRoot space!
    const g = headMesh.geometry;
    const pAttr = g.attributes.position as THREE.BufferAttribute;
    const nAttr = g.attributes.normal as THREE.BufferAttribute;
    const idx = g.index;
    const vCount = pAttr.count;
    const pts = new Float32Array(vCount * 3), nrms = new Float32Array(vCount * 3), signedD = new Float32Array(vCount);
    let maxY = -1e6, maxAbsX = 0, minZ = 1e6, maxZ = -1e6;
    for (let i = 0; i < vCount; i++) {
      const px = pAttr.getX(i), py = pAttr.getY(i), pz = pAttr.getZ(i);
      pts[i * 3] = px; pts[i * 3 + 1] = py; pts[i * 3 + 2] = pz;
      nrms[i * 3] = nAttr.getX(i); nrms[i * 3 + 1] = nAttr.getY(i); nrms[i * 3 + 2] = nAttr.getZ(i);
      if (py > maxY) maxY = py;
      if (py > eY - 0.05) {
        if (Math.abs(px) > maxAbsX) maxAbsX = Math.abs(px);
        if (pz < minZ) minZ = pz;
        if (pz > maxZ) maxZ = pz;
      }
    }
    skullHalfW = Math.max(0.24, maxAbsX); skullCtrZ = 0.5 * (minZ + maxZ);
    skullH = Math.max(0.26, maxY - eY);
    const fadeBand = skullH * 0.13;
    for (let i = 0; i < vCount; i++) {
      const px = pts[i * 3], py = pts[i * 3 + 1], pz = pts[i * 3 + 2];
      const ax = Math.abs(px) / skullHalfW;
      const zNorm = clamp((pz - skullCtrZ) / Math.max(0.2, (maxZ - minZ) * 0.5), -1, 1);
      const frontWeight = clamp((zNorm + 0.12) / 0.72, 0, 1);
      // Curved anatomical hairline strictly above forehead/brows and clear of ears!
      const frontLine = eY + skullH * (0.39 - 0.12 * ax * ax);
      const earClear = zNorm > -0.35 && zNorm < 0.30 && ax > 0.70 ? skullH * 0.15 : 0;
      const napeLine = eY - skullH * (0.32 - 0.16 * ax);
      const boundaryY = napeLine + (frontLine - napeLine) * frontWeight + earClear;
      const noise = (Math.sin(px * 44.0 + pz * 19.0) * 0.5 + Math.cos(px * 81.0 - pz * 31.0) * 0.5) * fadeBand * 0.28;
      signedD[i] = py - (boundaryY + noise);
    }

    const tris: number[] = [];
    const oldToNew = new Int32Array(vCount).fill(-1);
    const newPts: number[] = [], newNrms: number[] = [], newUvs: number[] = [], newAlphas: number[] = [];
    const getVert = (oi: number) => {
      let ni = oldToNew[oi];
      if (ni >= 0) return ni;
      ni = newPts.length / 3;
      oldToNew[oi] = ni;
      const px = pts[oi * 3], py = pts[oi * 3 + 1], pz = pts[oi * 3 + 2];
      newPts.push(px, py, pz);
      newNrms.push(nrms[oi * 3], nrms[oi * 3 + 1], nrms[oi * 3 + 2]);
      newUvs.push(clamp(0.5 + px / (skullHalfW * 2.2), 0.02, 0.98), clamp(0.5 + (pz - skullCtrZ) / (Math.max(0.25, maxZ - minZ) * 1.15), 0.02, 0.98));
      newAlphas.push(clamp((signedD[oi] + fadeBand * 0.45) / fadeBand, 0, 1));
      return ni;
    };
    const tCount = idx ? idx.count / 3 : vCount / 3;
    for (let t = 0; t < tCount; t++) {
      const a = idx ? idx.getX(t * 3) : t * 3;
      const b = idx ? idx.getX(t * 3 + 1) : t * 3 + 1;
      const c = idx ? idx.getX(t * 3 + 2) : t * 3 + 2;
      if (signedD[a] > -fadeBand * 0.35 || signedD[b] > -fadeBand * 0.35 || signedD[c] > -fadeBand * 0.35) {
        tris.push(getVert(a), getVert(b), getVert(c));
      }
    }
    if (tris.length >= 60) {
      basePos = new Float32Array(newPts);
      baseNrm = new Float32Array(newNrms);
      uvArr = new Float32Array(newUvs);
      alphaArr = new Float32Array(newAlphas);
      triIndicesArr = Uint32Array.from(tris);
      capGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(basePos), 3));
      capGeom.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(baseNrm), 3));
      capGeom.setAttribute('uv', new THREE.BufferAttribute(uvArr, 2));
      capGeom.setAttribute('aHairAlpha', new THREE.BufferAttribute(alphaArr, 1));
      capGeom.setIndex(tris);
      validSkullFit = true;
    }
  }

  let activeHullOffsetsMm: number[] | null = null;
  let curColorHex = '#241c18';

  const applyCapGeometry = (presetThickMm: number) => {
    if (!validSkullFit || basePos.length === 0) return;
    const pAttr = capGeom.attributes.position as THREE.BufferAttribute;
    const dst = pAttr.array as Float32Array;
    const useHull = activeHullOffsetsMm && activeHullOffsetsMm.length === alphaArr.length;
    for (let i = 0; i < alphaArr.length; i++) {
      const i3 = i * 3;
      const offMm = useHull
        ? clamp(activeHullOffsetsMm![i], 1.5, HAIR_MAX_OUTWARD_MM)
        : 1.5 + presetThickMm * Math.pow(alphaArr[i], 0.75);
      const tScale = offMm / mmPerUnit;
      dst[i3] = basePos[i3] + baseNrm[i3] * tScale;
      dst[i3 + 1] = basePos[i3 + 1] + baseNrm[i3 + 1] * tScale;
      dst[i3 + 2] = basePos[i3 + 2] + baseNrm[i3 + 2] * tScale;
    }
    pAttr.needsUpdate = true;
    capGeom.computeVertexNormals();
  };

  const capMesh = new THREE.Mesh(capGeom, mat);
  capMesh.renderOrder = 4;
  capMesh.frustumCulled = false;

  const drapeGeom = new THREE.CylinderGeometry(skullHalfW * 1.01, skullHalfW * 1.06, skullH * 1.20, 22, 6, true, Math.PI * 0.34, Math.PI * 1.32);
  const dAlphas = new Float32Array(drapeGeom.attributes.position.count);
  const dPos = drapeGeom.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < dPos.count; i++) {
    const yn = clamp(dPos.getY(i) / (skullH * 1.20) + 0.5, 0, 1);
    dAlphas[i] = clamp(Math.min(yn * 3.5, (1 - yn) * 4.5), 0.12, 1.0);
  }
  drapeGeom.setAttribute('aHairAlpha', new THREE.BufferAttribute(dAlphas, 1));
  const drapeMesh = new THREE.Mesh(drapeGeom, mat);
  drapeMesh.position.set(0, eY - skullH * 0.34, skullCtrZ - skullHalfW * 0.10);
  drapeMesh.renderOrder = 4;

  const bunGeom = new THREE.SphereGeometry(skullHalfW * 0.32, 14, 12);
  bunGeom.setAttribute('aHairAlpha', new THREE.BufferAttribute(new Float32Array(bunGeom.attributes.position.count).fill(1), 1));
  const bunMesh = new THREE.Mesh(bunGeom, mat);
  bunMesh.position.set(0, eY + skullH * 0.20, skullCtrZ - skullHalfW * 1.01);
  bunMesh.renderOrder = 4;
  root.add(capMesh, drapeMesh, bunMesh);

  let curPreset: HairPreset = 'bald', curDetail: 'high' | 'low' | 'off' = 'high';
  const syncVisibility = () => {
    const active = validSkullFit && curPreset !== 'bald' && curDetail !== 'off';
    root.visible = active;
    capMesh.visible = active;
    if (active) {
      const mm = curPreset === 'short' ? 6.5 : curPreset === 'tied_back' ? 5.0 : curPreset === 'medium' ? 12.0 : 14.0;
      applyCapGeometry(mm);
    }
    drapeMesh.visible = active && (curPreset === 'medium' || curPreset === 'long') && curDetail === 'high' && !activeHullOffsetsMm;
    drapeMesh.scale.y = curPreset === 'long' ? 1.35 : 0.78;
    drapeMesh.position.y = curPreset === 'long' ? eY - skullH * 0.52 : eY - skullH * 0.22;
    bunMesh.visible = active && curPreset === 'tied_back';
  };
  syncVisibility();

  return {
    group: root,
    setPreset: (p) => { curPreset = validSkullFit ? p : 'bald'; syncVisibility(); },
    setColor: (hex) => {
      curColorHex = hex;
      mat.color.set(realHairAtlasTex ? '#ffffff' : hex);
      uHairSheenColor.value.set(hex).offsetHSL(0, -0.1, 0.20);
    },
    setRealHairVisualHull: (hullOffsetsMm, hairAtlasTex) => {
      activeHullOffsetsMm = hullOffsetsMm && hullOffsetsMm.length === alphaArr.length ? hullOffsetsMm : null;
      if (realHairAtlasTex && realHairAtlasTex !== hairAtlasTex) realHairAtlasTex.dispose();
      realHairAtlasTex = hairAtlasTex ?? null;
      mat.map = realHairAtlasTex ?? fallbackStrandTex;
      mat.color.set(realHairAtlasTex ? '#ffffff' : curColorHex);
      mat.needsUpdate = true;
      syncVisibility();
    },
    setDetailLevel: (lvl) => { curDetail = lvl; syncVisibility(); },
    setWireframe: (wire) => { mat.wireframe = wire; },
    getCapMeshData: () => (validSkullFit ? { basePos, baseNrm, uvs: uvArr, alphas: alphaArr, indices: triIndicesArr } : null),
    dispose: () => {
      realHairAtlasTex?.dispose();
      capGeom.dispose(); drapeGeom.dispose(); bunGeom.dispose(); mat.dispose(); fallbackStrandTex.dispose();
    },
  };
}
