'use client';

import * as THREE from 'three';
import type { KeptEnrollmentFrame } from '@/lib/avatar/enrollment';
import type { LoadedArkitHeadAsset } from '@/lib/face3d/arkitHeadModule';
import { clamp } from '@/lib/facialMath';

export const toHexRgb = (r: number, g: number, b: number): string =>
  '#' + [r, g, b].map((v) => clamp(Math.round(v), 0, 255).toString(16).padStart(2, '0')).join('');

export function medianOf(arr: number[], fallback: number): number {
  if (arr.length < 4) return fallback;
  const copy = [...arr].sort((a, b) => a - b);
  return copy[Math.floor(copy.length * 0.5)];
}

/** Solve small dense linear system (A x = b) via Gaussian elimination with partial pivoting. */
export function solveLinearSystem(A: Float64Array, b: Float64Array, n: number): Float64Array {
  const M = new Float64Array(A);
  const rhs = new Float64Array(b);
  for (let i = 0; i < n; i++) {
    let piv = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(M[r * n + i]) > Math.abs(M[piv * n + i])) piv = r;
    if (piv !== i) {
      for (let c = i; c < n; c++) { const t = M[i * n + c]; M[i * n + c] = M[piv * n + c]; M[piv * n + c] = t; }
      const tb = rhs[i]; rhs[i] = rhs[piv]; rhs[piv] = tb;
    }
    const diag = M[i * n + i] || 1e-8;
    for (let r = i + 1; r < n; r++) {
      const f = M[r * n + i] / diag;
      for (let c = i; c < n; c++) M[r * n + c] -= f * M[i * n + c];
      rhs[r] -= f * rhs[i];
    }
  }
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let s = rhs[i];
    for (let c = i + 1; c < n; c++) s -= M[i * n + c] * x[c];
    x[i] = s / (M[i * n + i] || 1e-8);
  }
  return x;
}

export function samplePatchMedianRgb(
  img: ImageData,
  cropBox: [number, number, number, number],
  landmarks: Array<{ x: number; y: number }>,
  indices: readonly number[],
  excludeBright = true
): [number, number, number] | null {
  const { width: w, height: h, data } = img;
  const [u0, v0, u1, v1] = cropBox;
  const spanU = Math.max(0.01, u1 - u0), spanV = Math.max(0.01, v1 - v0);
  let minX = 1, maxX = 0, minY = 1, maxY = 0;
  for (const idx of indices) {
    const p = landmarks[idx];
    if (!p) continue;
    const x = (p.x - u0) / spanU, y = (p.y - v0) / spanV;
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
  }
  const x0 = clamp(Math.floor(minX * w), 0, w - 1), x1 = clamp(Math.ceil(maxX * w), x0, w - 1);
  const y0 = clamp(Math.floor(minY * h), 0, h - 1), y1 = clamp(Math.ceil(maxY * h), y0, h - 1);
  const rs: number[] = [], gs: number[] = [], bs: number[] = [];
  for (let y = y0; y <= y1; y += 2) {
    for (let x = x0; x <= x1; x += 2) {
      const o = (y * w + x) * 4;
      const r = data[o], g = data[o + 1], b = data[o + 2];
      if (excludeBright && Math.max(r, g, b) > 240 && Math.max(r, g, b) - Math.min(r, g, b) < 28) continue;
      rs.push(r); gs.push(g); bs.push(b);
    }
  }
  if (rs.length < 4) return null;
  return [medianOf(rs, 190), medianOf(gs, 150), medianOf(bs, 130)];
}

/** Sample median iris hex color (excluding catchlights/pupil) & off-white smile tooth hex color. */
export function sampleIrisAndTeethColors(frames: KeptEnrollmentFrame[]): { irisHex: string; teethHex: string } {
  const rs: number[] = [], gs: number[] = [], bs: number[] = [];
  for (const f of frames.filter((fr) => fr.poseId === 'neutral' && fr.landmarks.length >= 478).slice(0, 3)) {
    const ctx = f.cropCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) continue;
    const { width: w, height: h } = f.cropCanvas;
    const [u0, v0, u1, v1] = f.cropBox;
    const img = ctx.getImageData(0, 0, w, h).data;
    for (const irisIdx of [468, 473]) {
      const p = f.landmarks[irisIdx];
      const cx = Math.round(((p.x - u0) / Math.max(0.01, u1 - u0)) * w);
      const cy = Math.round(((p.y - v0) / Math.max(0.01, v1 - v0)) * h);
      for (let dy = -4; dy <= 4; dy++) {
        for (let dx = -4; dx <= 4; dx++) {
          const dist = Math.hypot(dx, dy);
          if (dist < 1.5 || dist > 4.2) continue;
          const o = (clamp(cy + dy, 0, h - 1) * w + clamp(cx + dx, 0, w - 1)) * 4;
          const r = img[o], g = img[o + 1], b = img[o + 2];
          if (Math.max(r, g, b) > 195 || r + g + b < 42) continue;
          rs.push(r); gs.push(g); bs.push(b);
        }
      }
    }
  }
  const irisHex = toHexRgb(clamp(medianOf(rs, 92), 38, 150), clamp(medianOf(gs, 60), 28, 135), clamp(medianOf(bs, 38), 22, 130));

  const tr: number[] = [], tg: number[] = [], tb: number[] = [];
  const smile = frames.find((f) => f.poseId === 'smile_teeth') ?? frames.find((f) => (f.blendshapes.mouthSmileLeft ?? 0) > 0.3);
  if (smile) {
    const ctx = smile.cropCanvas.getContext('2d', { willReadFrequently: true });
    if (ctx) {
      const { width: w, height: h } = smile.cropCanvas;
      const [u0, v0, u1, v1] = smile.cropBox;
      const img = ctx.getImageData(0, 0, w, h).data;
      const midX = ((smile.landmarks[13].x + smile.landmarks[14].x) * 0.5 - u0) / Math.max(0.01, u1 - u0);
      const midY = ((smile.landmarks[13].y + smile.landmarks[14].y) * 0.5 - v0) / Math.max(0.01, v1 - v0);
      for (let dy = -6; dy <= 6; dy++) {
        for (let dx = -12; dx <= 12; dx++) {
          const o = (clamp(Math.round(midY * h + dy), 0, h - 1) * w + clamp(Math.round(midX * w + dx), 0, w - 1)) * 4;
          const r = img[o], g = img[o + 1], b = img[o + 2];
          if (r > 145 && g > 135 && b > 120 && r - b < 45) { tr.push(r); tg.push(g); tb.push(b); }
        }
      }
    }
  }
  const teethHex = toHexRgb(clamp(medianOf(tr, 228), 205, 236), clamp(medianOf(tg, 220), 196, 230), clamp(medianOf(tb, 204), 178, 218));
  return { irisHex, teethHex };
}

/** Generate procedural alpha-textured eyebrow strand cards following brow ridges with sampled color. */
export function createEyebrowStrandCards(
  asset: LoadedArkitHeadAsset,
  browSrgb: [number, number, number]
): { group: THREE.Group; setColor: (srgb: [number, number, number]) => void; setWireframe: (w: boolean) => void; dispose: () => void } {
  const c = document.createElement('canvas');
  c.width = 128; c.height = 48;
  const ctx = c.getContext('2d')!;
  ctx.strokeStyle = '#ffffff';
  ctx.lineCap = 'round';
  for (let i = 0; i < 65; i++) {
    const t = i / 64;
    const x = 10 + t * 108;
    const archY = 26 - Math.sin(t * Math.PI) * 9;
    const len = 11 - Math.abs(t - 0.35) * 6;
    const tilt = -0.35 + t * 0.85;
    ctx.globalAlpha = 0.35 + Math.sin(t * Math.PI) * 0.55;
    ctx.lineWidth = 1.4 + (1 - t) * 0.9;
    ctx.beginPath();
    ctx.moveTo(x - Math.cos(tilt) * len * 0.4, archY + Math.sin(tilt) * len * 0.4);
    ctx.lineTo(x + Math.cos(tilt) * len * 0.6, archY - Math.sin(tilt) * len * 0.6);
    ctx.stroke();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.MeshStandardMaterial({
    map: tex,
    color: new THREE.Color().setRGB(browSrgb[0], browSrgb[1], browSrgb[2], THREE.SRGBColorSpace),
    transparent: true, alphaTest: 0.08, roughness: 0.78, depthWrite: false,
    side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -2,
  });
  const cardGeom = new THREE.PlaneGeometry(0.23, 0.064, 6, 2);
  const pos = cardGeom.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) pos.setZ(i, -pos.getX(i) * pos.getX(i) * 1.45);
  cardGeom.computeVertexNormals();

  const group = new THREE.Group();
  group.name = 'AvatarEyebrowCards';
  const eyL = asset.leftEye.center, eyR = asset.rightEye.center;
  const browZ = Math.max(eyL.z, eyR.z) + asset.leftEye.radius * 1.04;
  const browY = eyL.y + asset.leftEye.radius * 1.08;
  const leftCard = new THREE.Mesh(cardGeom, mat);
  leftCard.position.set(eyL.x * 1.02, browY, browZ);
  leftCard.rotation.set(-0.08, -0.22, 0.06);
  leftCard.renderOrder = 4;
  const rightCard = new THREE.Mesh(cardGeom, mat);
  rightCard.position.set(eyR.x * 1.02, browY, browZ);
  rightCard.scale.x = -1;
  rightCard.rotation.set(-0.08, 0.22, -0.06);
  rightCard.renderOrder = 4;
  group.add(leftCard, rightCard);
  return {
    group,
    setColor: (srgb) => mat.color.setRGB(srgb[0], srgb[1], srgb[2], THREE.SRGBColorSpace),
    setWireframe: (w) => { group.visible = !w; },
    dispose: () => { cardGeom.dispose(); mat.dispose(); tex.dispose(); },
  };
}
