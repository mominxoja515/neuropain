/* Web Worker: Posed per-texel Linear RGB multi-view UV baker + L1/SSIM reprojection self-check. */

export interface BakeWorkerFrameInput {
  yaw: number;
  pitch: number;
  roll: number;
  sharpness: number;
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
  gainLin: [number, number, number];
  /** Column-major 4x4 Subject-Space rotation+translation matrix (from coords.ts) */
  poseColMajor: Float32Array;
  /** Per-frame posed vertex positions in Subject Space (neutral + frame's active blendshapes) */
  posedPositions: Float32Array;
  /** Pinhole intrinsics [fx, fy, cx, cy] in crop [0..1] UV coords */
  intrinsics: [number, number, number, number];
  /** Camera distance in Subject Space norm units */
  camDist: number;
  /** Optional eye exclusion rect [x0,y0,x1,y1] in crop norm coords when wearing glasses */
  eyeExcl?: [number, number, number, number];
}

export interface BakeWorkerRequest {
  atlasSize: number;
  /** Neutral mesh positions & normals in Subject Space (+X = subject left, +Y = up, +Z = forward) */
  positions: Float32Array;
  normals: Float32Array;
  uvs: Float32Array;
  indices: Uint32Array;
  boxMin: [number, number, number];
  boxMax: [number, number, number];
  skinSrgb: [number, number, number];
  frames: BakeWorkerFrameInput[];
  /** Optional full-skull mode for hair atlas baking (skips front-face mask) */
  fullSurfaceMode?: boolean;
}

export interface BakeWorkerResponse {
  atlasSize: number;
  atlasRgba: Uint8ClampedArray;
  heatmapRgba: Uint8ClampedArray;
  framesUsedCount: number;
  reprojectionL1: number;
  reprojectionSsim: number;
}

const srgbToLin = (u8: number): number => {
  const c = u8 / 255;
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
};

const linToSrgbByte = (lin: number): number => {
  const c = lin <= 0 ? 0 : lin >= 1 ? 1 : lin <= 0.0031308 ? 12.92 * lin : 1.055 * Math.pow(lin, 1 / 2.4) - 0.055;
  return Math.max(0, Math.min(255, Math.round(c * 255)));
};

const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v);

function projectPosed(
  x: number, y: number, z: number,
  m: Float32Array, intr: [number, number, number, number], camDist: number,
  out: [number, number, number]
): void {
  const rx = m[0] * x + m[4] * y + m[8] * z;
  const ry = m[1] * x + m[5] * y + m[9] * z;
  const rz = m[2] * x + m[6] * y + m[10] * z;
  const depth = Math.max(0.25, camDist - rz);
  // Perspective projection in RAW unmirrored image space: +X_subj -> +u, +Y_subj -> -v!
  out[0] = intr[2] + (rx / depth) * intr[0];
  out[1] = intr[3] - (ry / depth) * intr[1];
  out[2] = rz;
}

function sampleBilinearLinear(
  rgba: Uint8ClampedArray, w: number, h: number, u: number, v: number,
  gain: [number, number, number], out: [number, number, number]
): void {
  const fx = clamp01(u) * (w - 1), fy = clamp01(v) * (h - 1);
  const x0 = Math.floor(fx), y0 = Math.floor(fy);
  const x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1);
  const tx = fx - x0, ty = fy - y0;
  const o00 = (y0 * w + x0) * 4, o10 = (y0 * w + x1) * 4, o01 = (y1 * w + x0) * 4, o11 = (y1 * w + x1) * 4;
  const w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
  for (let c = 0; c < 3; c++) {
    const lin = srgbToLin(rgba[o00 + c]) * w00 + srgbToLin(rgba[o10 + c]) * w10 + srgbToLin(rgba[o01 + c]) * w01 + srgbToLin(rgba[o11 + c]) * w11;
    out[c] = clamp01(lin * gain[c]);
  }
}

export function executePerTexelBake(req: BakeWorkerRequest): BakeWorkerResponse {
  const S = req.atlasSize;
  const N = S * S;
  const { positions, normals, uvs, indices, boxMin, boxMax, skinSrgb, frames, fullSurfaceMode = false } = req;
  const szY = Math.max(0.01, boxMax[1] - boxMin[1]);
  const szZ = Math.max(0.01, boxMax[2] - boxMin[2]);
  const ctrY = (boxMin[1] + boxMax[1]) * 0.5, ctrZ = (boxMin[2] + boxMax[2]) * 0.5;

  // Build 96x96 posed visibility Z-buffer per frame using perspective projection
  const ZN = 96;
  const projTmp: [number, number, number] = [0, 0, 0];
  const frameZBufs = frames.map((f) => {
    const zb = new Float32Array(ZN * ZN).fill(-1e6);
    const pArr = f.posedPositions && f.posedPositions.length === positions.length ? f.posedPositions : positions;
    const m = f.poseColMajor;
    for (let i = 0; i < pArr.length; i += 3) {
      projectPosed(pArr[i], pArr[i + 1], pArr[i + 2], m, f.intrinsics, f.camDist, projTmp);
      const u = projTmp[0], v = projTmp[1], rz = projTmp[2];
      if (u < 0 || u > 1 || v < 0 || v > 1) continue;
      const gx = Math.min(ZN - 1, Math.floor(u * ZN)), gy = Math.min(ZN - 1, Math.floor(v * ZN));
      const zi = gy * ZN + gx;
      if (rz > zb[zi]) zb[zi] = rz;
    }
    // Camera view direction in Subject Space = R^T * (0, 0, 1) = row 2 of R = (m[2], m[6], m[10])
    return {
      zb, pArr,
      camDirX: m[2], camDirY: m[6], camDirZ: m[10],
      sharpW: Math.max(0.35, Math.min(2.2, f.sharpness / 85)),
    };
  });

  const accR = new Float32Array(N), accG = new Float32Array(N), accB = new Float32Array(N), accW = new Float32Array(N);
  const bestR = new Float32Array(N), bestG = new Float32Array(N), bestB = new Float32Array(N), bestW = new Float32Array(N);
  const domFrame = new Int16Array(N).fill(-1);
  const usedFrameFlags = new Uint8Array(frames.length);
  const sampleLin: [number, number, number] = [0, 0, 0];

  const triCount = indices.length / 3;
  const depthBias = szZ * 0.065;

  for (let t = 0; t < triCount; t++) {
    const i0 = indices[t * 3], i1 = indices[t * 3 + 1], i2 = indices[t * 3 + 2];
    const uA = uvs[i0 * 2] * (S - 1), vA = uvs[i0 * 2 + 1] * (S - 1);
    const uB = uvs[i1 * 2] * (S - 1), vB = uvs[i1 * 2 + 1] * (S - 1);
    const uC = uvs[i2 * 2] * (S - 1), vC = uvs[i2 * 2 + 1] * (S - 1);
    const area = (uB - uA) * (vC - vA) - (uC - uA) * (vB - vA);
    if (Math.abs(area) < 1e-4) continue;
    const invA = 1 / area;
    const minU = Math.max(0, Math.floor(Math.min(uA, uB, uC))), maxU = Math.min(S - 1, Math.ceil(Math.max(uA, uB, uC)));
    const minV = Math.max(0, Math.floor(Math.min(vA, vB, vC))), maxV = Math.min(S - 1, Math.ceil(Math.max(vA, vB, vC)));
    const baryEps = Math.abs(area) < 1.5 ? -0.18 : -0.02;

    for (let py = minV; py <= maxV; py++) {
      for (let px = minU; px <= maxU; px++) {
        let w0 = ((uB - px) * (vC - py) - (uC - px) * (vB - py)) * invA;
        let w1 = ((uC - px) * (vA - py) - (uA - px) * (vC - py)) * invA;
        let w2 = 1 - w0 - w1;
        if (w0 < baryEps || w1 < baryEps || w2 < baryEps) continue;
        // Clamp conservative sub-pixel barycentrics smoothly into [0..1]
        w0 = clamp01(w0); w1 = clamp01(w1); w2 = clamp01(w2);
        const wSum = w0 + w1 + w2 || 1;
        w0 /= wSum; w1 /= wSum; w2 /= wSum;

        const ny0 = positions[i0 * 3 + 1] * w0 + positions[i1 * 3 + 1] * w1 + positions[i2 * 3 + 1] * w2;
        const nz0 = positions[i0 * 3 + 2] * w0 + positions[i1 * 3 + 2] * w1 + positions[i2 * 3 + 2] * w2;
        let nx = normals[i0 * 3] * w0 + normals[i1 * 3] * w1 + normals[i2 * 3] * w2;
        let ny = normals[i0 * 3 + 1] * w0 + normals[i1 * 3 + 1] * w1 + normals[i2 * 3 + 1] * w2;
        let nz = normals[i0 * 3 + 2] * w0 + normals[i1 * 3 + 2] * w1 + normals[i2 * 3 + 2] * w2;
        const nLen = Math.hypot(nx, ny, nz) || 1;
        nx /= nLen; ny /= nLen; nz /= nLen;

        let faceMask = 1.0;
        if (!fullSurfaceMode) {
          const fZ = clamp01((nz0 - (ctrZ - szZ * 0.04)) / (szZ * 0.24));
          const fTop = clamp01((ctrY + szY * 0.40 - ny0) / (szY * 0.14));
          const fBot = clamp01((ny0 - (ctrY - szY * 0.34)) / (szY * 0.14));
          faceMask = fZ * fTop * fBot;
          if (faceMask <= 0.02) continue;
        }

        const pIdx = py * S + px;
        for (let k = 0; k < frames.length; k++) {
          const f = frames[k], zf = frameZBufs[k];
          const cosA = nx * zf.camDirX + ny * zf.camDirY + nz * zf.camDirZ;
          if (cosA <= 0.25) continue;

          // Interpolate THIS frame's posed 3D position for exact mouth/eye/brow alignment
          const pArr = zf.pArr;
          const wx = pArr[i0 * 3] * w0 + pArr[i1 * 3] * w1 + pArr[i2 * 3] * w2;
          const wy = pArr[i0 * 3 + 1] * w0 + pArr[i1 * 3 + 1] * w1 + pArr[i2 * 3 + 1] * w2;
          const wz = pArr[i0 * 3 + 2] * w0 + pArr[i1 * 3 + 2] * w1 + pArr[i2 * 3 + 2] * w2;
          projectPosed(wx, wy, wz, f.poseColMajor, f.intrinsics, f.camDist, projTmp);
          const su = projTmp[0], sv = projTmp[1], rz = projTmp[2];
          if (su < 0.04 || su > 0.96 || sv < 0.04 || sv > 0.96) continue;
          if (f.eyeExcl && su >= f.eyeExcl[0] && su <= f.eyeExcl[2] && sv >= f.eyeExcl[1] && sv <= f.eyeExcl[3]) continue;

          const gx = Math.min(ZN - 1, Math.floor(su * ZN)), gy = Math.min(ZN - 1, Math.floor(sv * ZN));
          if (rz < zf.zb[gy * ZN + gx] - depthBias) continue;

          const edgeFade = Math.min(clamp01((su - 0.04) / 0.10), clamp01((0.96 - su) / 0.10), clamp01((sv - 0.04) / 0.10), clamp01((0.96 - sv) / 0.10));
          const wt = cosA * cosA * zf.sharpW * faceMask * edgeFade;
          if (wt <= 0.01) continue;

          sampleBilinearLinear(f.rgba, f.width, f.height, su, sv, f.gainLin, sampleLin);
          accR[pIdx] += sampleLin[0] * wt;
          accG[pIdx] += sampleLin[1] * wt;
          accB[pIdx] += sampleLin[2] * wt;
          accW[pIdx] += wt;
          usedFrameFlags[k] = 1;
          if (wt > bestW[pIdx]) {
            bestW[pIdx] = wt; bestR[pIdx] = sampleLin[0]; bestG[pIdx] = sampleLin[1]; bestB[pIdx] = sampleLin[2];
            domFrame[pIdx] = k;
          }
        }
      }
    }
  }

  // Multi-band Linear RGB blend (low-freq seam-free average + high-freq detail from strongest frame)
  const linR = new Float32Array(N), linG = new Float32Array(N), linB = new Float32Array(N), validMask = new Uint8Array(N);
  const bgLinR = srgbToLin(skinSrgb[0] * 255), bgLinG = srgbToLin(skinSrgb[1] * 255), bgLinB = srgbToLin(skinSrgb[2] * 255);
  for (let i = 0; i < N; i++) {
    if (accW[i] > 0.02) {
      validMask[i] = 1;
      const avgR = accR[i] / accW[i], avgG = accG[i] / accW[i], avgB = accB[i] / accW[i];
      linR[i] = avgR * 0.68 + bestR[i] * 0.32;
      linG[i] = avgG * 0.68 + bestG[i] * 0.32;
      linB[i] = avgB * 0.68 + bestB[i] * 0.32;
    } else {
      linR[i] = bgLinR; linG[i] = bgLinG; linB[i] = bgLinB;
    }
  }

  // Push-pull diffusion fill strictly for unseen regions (zero seam, zero noise on seen face!)
  const nxtR = new Float32Array(N), nxtG = new Float32Array(N), nxtB = new Float32Array(N);
  const filled = new Uint8Array(validMask);
  for (let pass = 0; pass < 14; pass++) {
    for (let y = 0; y < S; y++) {
      const yU = y > 0 ? y - 1 : 0, yD = y < S - 1 ? y + 1 : S - 1;
      for (let x = 0; x < S; x++) {
        const i = y * S + x;
        if (validMask[i]) { nxtR[i] = linR[i]; nxtG[i] = linG[i]; nxtB[i] = linB[i]; continue; }
        const xL = x > 0 ? x - 1 : 0, xR = x < S - 1 ? x + 1 : S - 1;
        const n0 = y * S + xL, n1 = y * S + xR, n2 = yU * S + x, n3 = yD * S + x;
        let sr = bgLinR * 0.14, sg = bgLinG * 0.14, sb = bgLinB * 0.14, sw = 0.14;
        if (filled[n0]) { sr += linR[n0]; sg += linG[n0]; sb += linB[n0]; sw += 1; }
        if (filled[n1]) { sr += linR[n1]; sg += linG[n1]; sb += linB[n1]; sw += 1; }
        if (filled[n2]) { sr += linR[n2]; sg += linG[n2]; sb += linB[n2]; sw += 1; }
        if (filled[n3]) { sr += linR[n3]; sg += linG[n3]; sb += linB[n3]; sw += 1; }
        nxtR[i] = sr / sw; nxtG[i] = sg / sw; nxtB[i] = sb / sw;
        if (sw > 0.5) filled[i] = 1;
      }
    }
    linR.set(nxtR); linG.set(nxtG); linB.set(nxtB);
  }

  // Encode sRGB atlas (ZERO random noise on seen texels!) & contribution heatmap
  const atlasRgba = new Uint8ClampedArray(N * 4);
  const heatmapRgba = new Uint8ClampedArray(N * 4);
  const palette: Array<[number, number, number]> = [[40, 220, 180], [60, 150, 255], [250, 180, 40], [235, 90, 140], [160, 110, 255], [90, 230, 90]];
  for (let i = 0; i < N; i++) {
    const o = i * 4;
    atlasRgba[o] = linToSrgbByte(linR[i]);
    atlasRgba[o + 1] = linToSrgbByte(linG[i]);
    atlasRgba[o + 2] = linToSrgbByte(linB[i]);
    atlasRgba[o + 3] = 255;

    if (domFrame[i] >= 0) {
      const col = palette[domFrame[i] % palette.length];
      const inten = Math.min(1, 0.35 + accW[i] * 0.35);
      heatmapRgba[o] = Math.round(col[0] * inten);
      heatmapRgba[o + 1] = Math.round(col[1] * inten);
      heatmapRgba[o + 2] = Math.round(col[2] * inten);
      heatmapRgba[o + 3] = 255;
    } else {
      heatmapRgba[o] = 18; heatmapRgba[o + 1] = 22; heatmapRgba[o + 2] = 32; heatmapRgba[o + 3] = 255;
    }
  }

  // A2 Self-Check: re-render baked atlas at each source frame's posed mesh & compute L1 + SSIM on luminance!
  let l1Acc = 0, ssimAcc = 0, evalFrames = 0;
  for (let k = 0; k < Math.min(frames.length, 6); k++) {
    const f = frames[k], zf = frameZBufs[k];
    const pArr = zf.pArr;
    let l1Sum = 0, sumX = 0, sumY = 0, sumXX = 0, sumYY = 0, sumXY = 0, cnt = 0;
    const step = Math.max(1, Math.floor((pArr.length / 3) / 650));
    for (let vi = 0; vi < pArr.length / 3; vi += step) {
      const cosA = normals[vi * 3] * zf.camDirX + normals[vi * 3 + 1] * zf.camDirY + normals[vi * 3 + 2] * zf.camDirZ;
      if (cosA <= 0.38) continue;
      projectPosed(pArr[vi * 3], pArr[vi * 3 + 1], pArr[vi * 3 + 2], f.poseColMajor, f.intrinsics, f.camDist, projTmp);
      const su = projTmp[0], sv = projTmp[1], rz = projTmp[2];
      if (su < 0.08 || su > 0.92 || sv < 0.08 || sv > 0.92) continue;
      if (f.eyeExcl && su >= f.eyeExcl[0] && su <= f.eyeExcl[2] && sv >= f.eyeExcl[1] && sv <= f.eyeExcl[3]) continue;
      const gx = Math.min(ZN - 1, Math.floor(su * ZN)), gy = Math.min(ZN - 1, Math.floor(sv * ZN));
      if (rz < zf.zb[gy * ZN + gx] - depthBias) continue;
      const ax = Math.min(S - 1, Math.max(0, Math.round(uvs[vi * 2] * (S - 1))));
      const ay = Math.min(S - 1, Math.max(0, Math.round(uvs[vi * 2 + 1] * (S - 1))));
      let aIdx = ay * S + ax;
      if (!validMask[aIdx]) {
        // Check 4-neighbor texels when vertex sits on a UV seam edge
        if (ax > 0 && validMask[aIdx - 1]) aIdx -= 1;
        else if (ax < S - 1 && validMask[aIdx + 1]) aIdx += 1;
        else if (ay > 0 && validMask[aIdx - S]) aIdx -= S;
        else if (ay < S - 1 && validMask[aIdx + S]) aIdx += S;
        else continue;
      }
      const ao = aIdx * 4;
      const rLum = (0.2126 * atlasRgba[ao] + 0.7152 * atlasRgba[ao + 1] + 0.0722 * atlasRgba[ao + 2]) / 255;
      sampleBilinearLinear(f.rgba, f.width, f.height, su, sv, f.gainLin, sampleLin);
      const tLum = (0.2126 * linToSrgbByte(sampleLin[0]) + 0.7152 * linToSrgbByte(sampleLin[1]) + 0.0722 * linToSrgbByte(sampleLin[2])) / 255;
      l1Sum += Math.abs(rLum - tLum);
      sumX += rLum; sumY += tLum; sumXX += rLum * rLum; sumYY += tLum * tLum; sumXY += rLum * tLum;
      cnt++;
    }
    if (cnt >= 20) {
      const mx = sumX / cnt, my = sumY / cnt;
      const vx = Math.max(0, sumXX / cnt - mx * mx), vy = Math.max(0, sumYY / cnt - my * my);
      const cov = sumXY / cnt - mx * my;
      const c1 = 0.01 * 0.01, c2 = 0.03 * 0.03;
      const ssim = ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2));
      l1Acc += l1Sum / cnt;
      ssimAcc += clamp01(ssim);
      evalFrames++;
    }
  }

  let framesUsedCount = 0;
  for (let k = 0; k < usedFrameFlags.length; k++) framesUsedCount += usedFrameFlags[k];
  return {
    atlasSize: S,
    atlasRgba,
    heatmapRgba,
    framesUsedCount,
    reprojectionL1: evalFrames > 0 ? Number((l1Acc / evalFrames).toFixed(4)) : 1.0,
    reprojectionSsim: evalFrames > 0 ? Number((ssimAcc / evalFrames).toFixed(4)) : 0.0,
  };
}

if (typeof self !== 'undefined' && typeof (self as any).postMessage === 'function' && typeof window === 'undefined') {
  (self as any).onmessage = (ev: MessageEvent<BakeWorkerRequest>) => {
    const res = executePerTexelBake(ev.data);
    (self as any).postMessage(res, [res.atlasRgba.buffer, res.heatmapRgba.buffer]);
  };
}
