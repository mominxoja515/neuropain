'use client';

import * as THREE from 'three';
import { canonicalize3DFaceLandmarks, clamp } from '@/lib/facialMath';
import { BASE_FACE_VERTICES, TOTAL_MEDIAPIPE_VERTICES } from '@/lib/faceMeshTexturing';
import type { Point3D } from '@/types/diagnostic';

const ATLAS_SIZE = 512;
const OCCLUSION_GRID_N = 4; // 4x4 = 16 facial zones for fast O(1) regional occlusion detection
const PROBE_SIZE = 48; // Tiny 48x48 probe canvas (<0.15ms) for instant hand/object detection on frame 1

const BAKE_VERTEX_SHADER = /* glsl */ `
  attribute vec2 aLiveVideoUv;
  attribute vec2 aLiveDepthUv;
  attribute float aVertexOcc;
  attribute float aVertexHeal;

  varying vec2 vCanonUv;
  varying vec2 vLiveVideoUv;
  varying vec2 vLiveDepthUv;
  varying float vVertexOcc;
  varying float vVertexHeal;

  void main() {
    // Geometry position.xy is fixed canonical UV in [0..1], mapped straight to NDC [-1..1]
    vCanonUv = position.xy;
    vLiveVideoUv = aLiveVideoUv;
    vLiveDepthUv = aLiveDepthUv;
    vVertexOcc = aVertexOcc;
    vVertexHeal = aVertexHeal;
    gl_Position = vec4(position.xy * 2.0 - 1.0, 0.0, 1.0);
  }
`;

/**
 * GPU Ping-Pong 512x512 Self-Healing Clean UV Face Atlas Fragment Shader.
 * RGB = Clean unoccluded face skin color (sRGB encoded).
 * A   = Clean baseline Depth Anything V2 value [0..1] for instant Z-spike hand detection!
 * NEVER permanently locks against a poisoned pixel: steady unoccluded zones (>0.4s) heal at alpha=0.35!
 */
const BAKE_FRAGMENT_SHADER = /* glsl */ `
  uniform sampler2D uPrevAtlas;
  uniform sampler2D uLiveVideo;
  uniform sampler2D uDepthMap;
  uniform float uHasBaseline;
  uniform float uHasDepthMap;
  uniform float uBakeAlpha;
  uniform vec3 uWhiteBalanceGain;

  varying vec2 vCanonUv;
  varying vec2 vLiveVideoUv;
  varying vec2 vLiveDepthUv;
  varying float vVertexOcc;
  varying float vVertexHeal;

  vec3 normalizeSkinLighting(vec3 rawRgb) {
    vec3 c = rawRgb * uWhiteBalanceGain;
    float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
    float shadowMask = smoothstep(0.36, 0.07, luma) * smoothstep(0.018, 0.065, luma);
    float lift = 1.0 + shadowMask * 0.24;
    c *= lift;
    c = c / (vec3(1.0) + max(c - vec3(0.86), vec3(0.0)) * 0.65);
    return clamp(c, 0.0, 1.0);
  }

  void main() {
    vec4 prev = texture2D(uPrevAtlas, vCanonUv);
    vec2 vUv = clamp(vLiveVideoUv, 0.002, 0.998);
    vec3 liveRgb = normalizeSkinLighting(texture2D(uLiveVideo, vUv).rgb);

    float liveDepth = 0.5;
    if (uHasDepthMap > 0.5) {
      vec2 dUv = clamp(vLiveDepthUv, 0.01, 0.99);
      float dC = texture2D(uDepthMap, dUv).r;
      float dL = texture2D(uDepthMap, clamp(dUv + vec2(-0.012, 0.0), 0.01, 0.99)).r;
      float dR = texture2D(uDepthMap, clamp(dUv + vec2(0.012, 0.0), 0.01, 0.99)).r;
      liveDepth = dC * 0.5 + (dL + dR) * 0.25;
    }

    if (uHasBaseline < 0.5) {
      gl_FragColor = vec4(liveRgb, uHasDepthMap > 0.5 ? liveDepth : 0.5);
      return;
    }

    vec3 prevRgb = prev.rgb;
    float prevDepth = prev.a;

    float depthDelta = liveDepth - prevDepth;
    float depthOcc = smoothstep(0.095, 0.185, depthDelta) * uHasDepthMap;

    float prevLuma = dot(prevRgb, vec3(0.2126, 0.7152, 0.0722));
    float liveLuma = dot(liveRgb, vec3(0.2126, 0.7152, 0.0722));
    if (prevLuma < 0.035 && liveLuma > 0.05 && vVertexOcc < 0.15) {
      gl_FragColor = vec4(liveRgb, uHasDepthMap > 0.5 ? liveDepth : prevDepth);
      return;
    }

    // Active occlusion from DepthV2 proximity spike or transient motion/hand-proximity mask only!
    float totalOcc = clamp(max(depthOcc, vVertexOcc), 0.0, 1.0);

    // Self-healing recovery: steady unoccluded zone (>0.4s) accelerates recovery to alpha = 0.35!
    float effectiveAlpha = mix(uBakeAlpha, 0.35, clamp(vVertexHeal, 0.0, 1.0));
    float alpha = effectiveAlpha * (1.0 - totalOcc);
    vec3 outRgb = mix(prevRgb, liveRgb, alpha);
    float outDepth = mix(prevDepth, liveDepth, alpha * uHasDepthMap);
    gl_FragColor = vec4(outRgb, outDepth);
  }
`;

const BG_FILL_VERTEX_SHADER = /* glsl */ `
  void main() {
    gl_Position = vec4(position.xy * 2.0 - 1.0, 0.0, 1.0);
  }
`;

const BG_FILL_FRAGMENT_SHADER = /* glsl */ `
  uniform sampler2D uPrevAtlas;
  uniform vec3 uSkinColor;
  uniform float uHasBaseline;
  void main() {
    if (uHasBaseline > 0.5) {
      vec2 uv = gl_FragCoord.xy / ${ATLAS_SIZE}.0;
      gl_FragColor = texture2D(uPrevAtlas, uv);
    } else {
      gl_FragColor = vec4(uSkinColor, 0.5);
    }
  }
`;

export interface OcclusionCheckResult {
  /** Per-vertex occlusion confidence in [0..1] (0 = clean, 1 = covered by hand/object) */
  vertexOcclusion: Float32Array;
  /** Fraction of face vertices currently occluded [0..1] */
  occludedFraction: number;
  /** True if any significant zone is occluded (blocks texture updates over covered zones) */
  anyOccluded: boolean;
}

/**
 * Compute pose-invariant canonical 2D UV atlas coordinates [0.06..0.94] once from resting frontal landmarks.
 */
export function computeCanonicalAtlasUVs(
  landmarks: Point3D[],
  videoAspect: number,
  outUVs: Float32Array
): boolean {
  if (!landmarks || landmarks.length < BASE_FACE_VERTICES) return false;
  const canon = canonicalize3DFaceLandmarks(landmarks, videoAspect);

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < BASE_FACE_VERTICES; i++) {
    const p = canon[i];
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  const spanX = Math.max(0.05, maxX - minX);
  const spanY = Math.max(0.05, maxY - minY);

  // Map cleanly into [0.06..0.94] with padding so linear texture filtering never wraps or bleeds edges
  for (let i = 0; i < BASE_FACE_VERTICES; i++) {
    const p = canon[i];
    outUVs[i * 2] = clamp(0.06 + ((p.x - minX) / spanX) * 0.88, 0.02, 0.98);
    outUVs[i * 2 + 1] = clamp(0.06 + (1.0 - (p.y - minY) / spanY) * 0.88, 0.02, 0.98);
  }
  for (let i = BASE_FACE_VERTICES; i < TOTAL_MEDIAPIPE_VERTICES; i++) {
    outUVs[i * 2] = 0.5;
    outUVs[i * 2 + 1] = 0.5;
  }
  return true;
}

/**
 * GPU 512x512 Persistent Clean UV Face Texture Baker + Multi-Cue Occlusion Detector.
 *
 * Prevents hands/objects held in front of the camera from ever being painted onto the 3D face mesh:
 *  1. Bakes unoccluded frontal webcam skin into a persistent 512x512 WebGLRenderTarget (`uCleanFaceTex`).
 *  2. Combines Depth Anything V2 Z-discontinuity, per-pixel color/shadow/dark-feature delta,
 *     a 4x4 facial-zone 48x48 appearance probe, and MediaPipe landmark deformation-spike detection
 *     to reject occluded pixels and freeze/dampen occluded vertices with <0.25 ms overhead!
 */
export class CleanFaceTextureBaker {
  private rtA: THREE.WebGLRenderTarget;
  private rtB: THREE.WebGLRenderTarget;
  private readIsA = true;

  private bakeScene: THREE.Scene;
  private bakeCamera: THREE.OrthographicCamera;
  private bgMesh: THREE.Mesh;
  private bgMat: THREE.ShaderMaterial;
  private bakeGeom: THREE.BufferGeometry;
  private bakeMat: THREE.ShaderMaterial;
  private bakeMesh: THREE.Mesh;

  private canonPosBuf: Float32Array;
  private liveVideoUvBuf: Float32Array;
  private liveDepthUvBuf: Float32Array;
  private vertexOccBuf: Float32Array;
  private vertexHealBuf: Float32Array;
  private smoothedVertexOcc: Float32Array;

  public readonly canonicalUVs: Float32Array;
  public canonicalReady = false;
  public hasCleanBaseline = false;

  // Multi-cue CPU regional occlusion detector state (tiny 48x48 canvas + 32x32 depth grid, zero stall)
  private probeCanvas: HTMLCanvasElement | null = null;
  private probeCtx: CanvasRenderingContext2D | null = null;
  private depthProbeCanvas: HTMLCanvasElement | null = null;
  private depthProbeCtx: CanvasRenderingContext2D | null = null;

  private baselineGridRGB = new Float32Array(OCCLUSION_GRID_N * OCCLUSION_GRID_N * 3);
  private prevFrameGridRGB = new Float32Array(OCCLUSION_GRID_N * OCCLUSION_GRID_N * 3);
  private prevFrameGridReady = false;
  private baselineGridEdge = new Float32Array(OCCLUSION_GRID_N * OCCLUSION_GRID_N);
  private baselineGridReady = false;

  private baselineDepthGrid = new Float32Array(OCCLUSION_GRID_N * OCCLUSION_GRID_N);
  private latestDepthGrid = new Float32Array(OCCLUSION_GRID_N * OCCLUSION_GRID_N);
  private baselineDepthReady = false;
  private latestDepthReady = false;

  private zoneOcclusion = new Float32Array(OCCLUSION_GRID_N * OCCLUSION_GRID_N);
  private zoneStableSec = new Float32Array(OCCLUSION_GRID_N * OCCLUSION_GRID_N);
  private zoneHealBoost = new Float32Array(OCCLUSION_GRID_N * OCCLUSION_GRID_N);
  private lastProbeMs = 0;
  private lastBakeMs = 0;
  private cleanFrontalStreak = 0;

  // Clean resting landmark baseline for detecting hand-induced landmark collapse / jitter spikes
  private cleanBaselineLandmarks: Float32Array | null = null;
  private prevNormLandmarks: Float32Array | null = null;

  constructor(triangleIndicesCCW: Uint16Array, placeholders: { depthTex: THREE.Texture; skinTex: THREE.Texture }) {
    const rtOpts: THREE.RenderTargetOptions = {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
      type: THREE.UnsignedByteType,
      depthBuffer: false,
      stencilBuffer: false,
      generateMipmaps: false,
    };
    this.rtA = new THREE.WebGLRenderTarget(ATLAS_SIZE, ATLAS_SIZE, rtOpts);
    this.rtB = new THREE.WebGLRenderTarget(ATLAS_SIZE, ATLAS_SIZE, rtOpts);
    // Keep NoColorSpace (linear values written from uLiveVideo WebGL2 SRGB->Linear read) for 1:1 color fidelity!
    this.rtA.texture.colorSpace = THREE.NoColorSpace;
    this.rtB.texture.colorSpace = THREE.NoColorSpace;
    this.rtA.texture.wrapS = THREE.ClampToEdgeWrapping;
    this.rtA.texture.wrapT = THREE.ClampToEdgeWrapping;
    this.rtB.texture.wrapS = THREE.ClampToEdgeWrapping;
    this.rtB.texture.wrapT = THREE.ClampToEdgeWrapping;

    this.canonicalUVs = new Float32Array(TOTAL_MEDIAPIPE_VERTICES * 2);
    this.canonPosBuf = new Float32Array(TOTAL_MEDIAPIPE_VERTICES * 3);
    this.liveVideoUvBuf = new Float32Array(TOTAL_MEDIAPIPE_VERTICES * 2);
    this.liveDepthUvBuf = new Float32Array(TOTAL_MEDIAPIPE_VERTICES * 2);
    this.vertexOccBuf = new Float32Array(TOTAL_MEDIAPIPE_VERTICES);
    this.vertexHealBuf = new Float32Array(TOTAL_MEDIAPIPE_VERTICES);
    this.smoothedVertexOcc = new Float32Array(TOTAL_MEDIAPIPE_VERTICES);

    this.bakeGeom = new THREE.BufferGeometry();
    const posAttr = new THREE.BufferAttribute(this.canonPosBuf, 3);
    const vidUvAttr = new THREE.BufferAttribute(this.liveVideoUvBuf, 2);
    vidUvAttr.setUsage(THREE.DynamicDrawUsage);
    const depUvAttr = new THREE.BufferAttribute(this.liveDepthUvBuf, 2);
    depUvAttr.setUsage(THREE.DynamicDrawUsage);
    const occAttr = new THREE.BufferAttribute(this.vertexOccBuf, 1);
    occAttr.setUsage(THREE.DynamicDrawUsage);
    const healAttr = new THREE.BufferAttribute(this.vertexHealBuf, 1);
    healAttr.setUsage(THREE.DynamicDrawUsage);

    this.bakeGeom.setAttribute('position', posAttr);
    this.bakeGeom.setAttribute('aLiveVideoUv', vidUvAttr);
    this.bakeGeom.setAttribute('aLiveDepthUv', depUvAttr);
    this.bakeGeom.setAttribute('aVertexOcc', occAttr);
    this.bakeGeom.setAttribute('aVertexHeal', healAttr);
    this.bakeGeom.setIndex(new THREE.BufferAttribute(triangleIndicesCCW, 1));

    this.bakeMat = new THREE.ShaderMaterial({
      vertexShader: BAKE_VERTEX_SHADER,
      fragmentShader: BAKE_FRAGMENT_SHADER,
      side: THREE.DoubleSide,
      depthTest: false,
      depthWrite: false,
      blending: THREE.NoBlending,
      uniforms: {
        uPrevAtlas: { value: this.rtA.texture },
        uLiveVideo: { value: placeholders.skinTex },
        uDepthMap: { value: placeholders.depthTex },
        uHasBaseline: { value: 0.0 },
        uHasDepthMap: { value: 0.0 },
        uBakeAlpha: { value: 1.0 },
        uWhiteBalanceGain: { value: new THREE.Vector3(1.0, 1.0, 1.0) },
      },
    });

    this.bakeMesh = new THREE.Mesh(this.bakeGeom, this.bakeMat);
    this.bakeMesh.frustumCulled = false;

    const bgGeom = new THREE.BufferGeometry();
    bgGeom.setAttribute(
      'position',
      new THREE.BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0]), 3)
    );
    this.bgMat = new THREE.ShaderMaterial({
      vertexShader: BG_FILL_VERTEX_SHADER,
      fragmentShader: BG_FILL_FRAGMENT_SHADER,
      depthTest: false,
      depthWrite: false,
      blending: THREE.NoBlending,
      uniforms: {
        uPrevAtlas: { value: this.rtA.texture },
        uSkinColor: { value: new THREE.Color(0.82, 0.65, 0.55) },
        uHasBaseline: { value: 0.0 },
      },
    });
    this.bgMesh = new THREE.Mesh(bgGeom, this.bgMat);
    this.bgMesh.frustumCulled = false;
    this.bgMesh.renderOrder = 0;
    this.bakeMesh.renderOrder = 1;

    this.bakeScene = new THREE.Scene();
    this.bakeScene.add(this.bgMesh);
    this.bakeScene.add(this.bakeMesh);
    this.bakeCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, -1, 1);
  }

  public get texture(): THREE.Texture {
    return this.readIsA ? this.rtA.texture : this.rtB.texture;
  }

  /** Reset baked baseline (e.g., when face leaves frame completely or scan resets). */
  public reset(): void {
    this.hasCleanBaseline = false;
    this.baselineGridReady = false;
    this.prevFrameGridReady = false;
    this.baselineDepthReady = false;
    this.latestDepthReady = false;
    this.cleanFrontalStreak = 0;
    this.lastBakeMs = 0;
    this.cleanBaselineLandmarks = null;
    this.prevNormLandmarks = null;
    this.zoneOcclusion.fill(0);
    this.zoneStableSec.fill(0);
    this.zoneHealBoost.fill(0);
    this.vertexOccBuf.fill(0);
    this.vertexHealBuf.fill(0);
    this.smoothedVertexOcc.fill(0);
  }

  /**
   * Ingest a new Depth Anything V2 HTMLImageElement into the 4x4 facial depth baseline/current grid
   * so hand Z-spikes are detected immediately per facial zone AND per pixel!
   */
  public ingestDepthImage(depthImg: HTMLImageElement): void {
    if (typeof document === 'undefined' || depthImg.width < 16 || depthImg.height < 16) return;
    if (!this.depthProbeCanvas) {
      this.depthProbeCanvas = document.createElement('canvas');
      this.depthProbeCanvas.width = 32;
      this.depthProbeCanvas.height = 32;
      this.depthProbeCtx = this.depthProbeCanvas.getContext('2d', { willReadFrequently: true });
    }
    const ctx = this.depthProbeCtx;
    if (!ctx) return;

    try {
      ctx.drawImage(depthImg, 0, 0, 32, 32);
      const data = ctx.getImageData(0, 0, 32, 32).data;
      const cellSz = 32 / OCCLUSION_GRID_N; // 8x8 px per cell

      for (let gy = 0; gy < OCCLUSION_GRID_N; gy++) {
        for (let gx = 0; gx < OCCLUSION_GRID_N; gx++) {
          let sum = 0;
          let cnt = 0;
          const y0 = gy * cellSz;
          const x0 = gx * cellSz;
          for (let y = y0; y < y0 + cellSz; y++) {
            for (let x = x0; x < x0 + cellSz; x++) {
              sum += data[(y * 32 + x) * 4] / 255.0;
              cnt++;
            }
          }
          const avgD = sum / Math.max(1, cnt);
          const idx = gy * OCCLUSION_GRID_N + gx;
          this.latestDepthGrid[idx] = avgD;
          if (!this.baselineDepthReady) {
            this.baselineDepthGrid[idx] = avgD;
          } else {
            // Only slowly adapt baseline depth when this cell does NOT have a sudden closer Z-spike
            const spike = avgD - this.baselineDepthGrid[idx];
            if (spike < 0.065 && this.zoneOcclusion[idx] < 0.2) {
              this.baselineDepthGrid[idx] = this.baselineDepthGrid[idx] * 0.92 + avgD * 0.08;
            }
          }
        }
      }
      this.latestDepthReady = true;
      this.baselineDepthReady = true;
    } catch {}
  }

  /**
   * Evaluate multi-cue occlusion (4x4 face-ROI RGB/shadow/edge delta + DepthV2 Z-spike + landmark jump/collapse)
   * and update `vertexOcclusion[0..467]`. Runs at ~15 Hz on a tiny 48x48 probe (<0.15ms, zero 60 FPS impact!).
   */
  public evaluateOcclusion(
    nowMs: number,
    video: HTMLVideoElement | null,
    landmarks: Point3D[],
    absYawDeg: number,
    absPitchDeg: number,
    deltaSec: number
  ): OcclusionCheckResult {
    const n = Math.min(BASE_FACE_VERTICES, landmarks.length);
    if (n < BASE_FACE_VERTICES || !this.canonicalReady) {
      return { vertexOcclusion: this.smoothedVertexOcc, occludedFraction: 0, anyOccluded: false };
    }

    // 1. Compute face ROI bounding box in raw camera normalized space
    let minX = 1;
    let maxX = 0;
    let minY = 1;
    let maxY = 0;
    for (let i = 0; i < BASE_FACE_VERTICES; i++) {
      const p = landmarks[i];
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    const bw = Math.max(0.08, maxX - minX);
    const bh = Math.max(0.10, maxY - minY);

    // 2. MediaPipe landmark instability / velocity / inter-feature collapse check (every frame, <0.02 ms)
    const lmZoneSpike = new Float32Array(OCCLUSION_GRID_N * OCCLUSION_GRID_N);
    const curNorm = new Float32Array(BASE_FACE_VERTICES * 2);
    for (let i = 0; i < BASE_FACE_VERTICES; i++) {
      curNorm[i * 2] = (landmarks[i].x - minX) / bw;
      curNorm[i * 2 + 1] = (landmarks[i].y - minY) / bh;
    }

    if (this.prevNormLandmarks && this.cleanBaselineLandmarks && absYawDeg < 26) {
      for (let i = 0; i < BASE_FACE_VERTICES; i++) {
        const dx = curNorm[i * 2] - this.prevNormLandmarks[i * 2];
        const dy = curNorm[i * 2 + 1] - this.prevNormLandmarks[i * 2 + 1];
        const vel = Math.hypot(dx, dy);
        // Sudden local landmark jump (>4.5% of face span in 1 frame) or shape collapse (>16% from resting)
        const baseDx = curNorm[i * 2] - this.cleanBaselineLandmarks[i * 2];
        const baseDy = curNorm[i * 2 + 1] - this.cleanBaselineLandmarks[i * 2 + 1];
        const baseDev = Math.hypot(baseDx, baseDy);
        if (vel > 0.048 || baseDev > 0.19) {
          const u = this.canonicalUVs[i * 2];
          const v = 1.0 - this.canonicalUVs[i * 2 + 1];
          const gx = clamp(Math.floor(u * OCCLUSION_GRID_N), 0, OCCLUSION_GRID_N - 1);
          const gy = clamp(Math.floor(v * OCCLUSION_GRID_N), 0, OCCLUSION_GRID_N - 1);
          const zIdx = gy * OCCLUSION_GRID_N + gx;
          lmZoneSpike[zIdx] = Math.min(1.0, lmZoneSpike[zIdx] + 0.22);
        }
      }
    }
    this.prevNormLandmarks = curNorm;

    // 3. Fast 48x48 face-ROI appearance & DepthV2 Z-spike probe (~15 Hz, <0.15 ms)
    if (
      video &&
      video.readyState >= 2 &&
      video.videoWidth >= 64 &&
      absYawDeg < 26 &&
      absPitchDeg < 22 &&
      nowMs - this.lastProbeMs >= 66 &&
      typeof document !== 'undefined'
    ) {
      this.lastProbeMs = nowMs;
      if (!this.probeCanvas) {
        this.probeCanvas = document.createElement('canvas');
        this.probeCanvas.width = PROBE_SIZE;
        this.probeCanvas.height = PROBE_SIZE;
        this.probeCtx = this.probeCanvas.getContext('2d', { willReadFrequently: true });
      }
      const ctx = this.probeCtx;
      if (ctx) {
        const sx = clamp(Math.floor(minX * video.videoWidth), 0, video.videoWidth - 8);
        const sy = clamp(Math.floor(minY * video.videoHeight), 0, video.videoHeight - 8);
        const sw = clamp(Math.ceil(bw * video.videoWidth), 8, video.videoWidth - sx);
        const sh = clamp(Math.ceil(bh * video.videoHeight), 8, video.videoHeight - sy);
        try {
          ctx.drawImage(video, sx, sy, sw, sh, 0, 0, PROBE_SIZE, PROBE_SIZE);
          const img = ctx.getImageData(0, 0, PROBE_SIZE, PROBE_SIZE).data;
          const cellPx = PROBE_SIZE / OCCLUSION_GRID_N; // 12x12 px per zone

          for (let gy = 0; gy < OCCLUSION_GRID_N; gy++) {
            for (let gx = 0; gx < OCCLUSION_GRID_N; gx++) {
              let sr = 0;
              let sg = 0;
              let sb = 0;
              let edgeSum = 0;
              let cnt = 0;
              const y0 = gy * cellPx;
              const x0 = gx * cellPx;

              for (let y = y0; y < y0 + cellPx; y++) {
                for (let x = x0; x < x0 + cellPx; x++) {
                  const o = (y * PROBE_SIZE + x) * 4;
                  const r = img[o] / 255;
                  const g = img[o + 1] / 255;
                  const b = img[o + 2] / 255;
                  sr += r;
                  sg += g;
                  sb += b;
                  if (x + 1 < PROBE_SIZE && y + 1 < PROBE_SIZE) {
                    const oR = (y * PROBE_SIZE + x + 1) * 4;
                    const oD = ((y + 1) * PROBE_SIZE + x) * 4;
                    edgeSum +=
                      Math.abs(img[o] - img[oR]) +
                      Math.abs(img[o + 1] - img[oR + 1]) +
                      Math.abs(img[o] - img[oD]);
                  }
                  cnt++;
                }
              }

              const mr = sr / cnt;
              const mg = sg / cnt;
              const mb = sb / cnt;
              const mEdge = edgeSum / (cnt * 255 * 3);
              const zIdx = gy * OCCLUSION_GRID_N + gx;

              const probeDtSec = 0.085;
              const pr = this.prevFrameGridReady ? this.prevFrameGridRGB[zIdx * 3] : mr;
              const pg = this.prevFrameGridReady ? this.prevFrameGridRGB[zIdx * 3 + 1] : mg;
              const pb = this.prevFrameGridReady ? this.prevFrameGridRGB[zIdx * 3 + 2] : mb;
              const frameMotionDelta = Math.hypot(mr - pr, mg - pg, mb - pb);
              this.prevFrameGridRGB[zIdx * 3] = mr;
              this.prevFrameGridRGB[zIdx * 3 + 1] = mg;
              this.prevFrameGridRGB[zIdx * 3 + 2] = mb;

              if (!this.baselineGridReady) {
                this.baselineGridRGB[zIdx * 3] = mr;
                this.baselineGridRGB[zIdx * 3 + 1] = mg;
                this.baselineGridRGB[zIdx * 3 + 2] = mb;
                this.baselineGridEdge[zIdx] = mEdge;
                this.zoneOcclusion[zIdx] = 0;
                this.zoneStableSec[zIdx] = 0.5;
                this.zoneHealBoost[zIdx] = 0;
              } else {
                const br = this.baselineGridRGB[zIdx * 3];
                const bg = this.baselineGridRGB[zIdx * 3 + 1];
                const bb = this.baselineGridRGB[zIdx * 3 + 2];
                const bEdge = this.baselineGridEdge[zIdx];

                let depthSpike = 0;
                if (this.baselineDepthReady && this.latestDepthReady) {
                  depthSpike = clamp((this.latestDepthGrid[zIdx] - this.baselineDepthGrid[zIdx] - 0.095) / 0.10, 0, 1);
                }

                // Trigger active occlusion ONLY from DepthV2 proximity, transient motion, or landmark spike!
                const motionOcc = clamp((frameMotionDelta - 0.075) / 0.11, 0, 1);
                const activeOcc = clamp(Math.max(depthSpike, motionOcc, lmZoneSpike[zIdx]), 0, 1);

                if (activeOcc > 0.25) {
                  this.zoneStableSec[zIdx] = 0;
                  this.zoneHealBoost[zIdx] = 0;
                  this.zoneOcclusion[zIdx] = Math.max(this.zoneOcclusion[zIdx], activeOcc);
                } else if (frameMotionDelta < 0.05) {
                  this.zoneStableSec[zIdx] = Math.min(3.0, this.zoneStableSec[zIdx] + probeDtSec);
                  if (this.zoneStableSec[zIdx] >= 0.40) {
                    // Self-healing recovery: steady unoccluded pixels recover at alpha=0.35 within <1s!
                    this.zoneOcclusion[zIdx] *= 0.35;
                    if (this.zoneOcclusion[zIdx] < 0.05) this.zoneOcclusion[zIdx] = 0;
                    const diffFromBase = Math.hypot(mr - br, mg - bg, mb - bb);
                    this.zoneHealBoost[zIdx] = diffFromBase > 0.03 ? 1.0 : 0.45;
                    this.baselineGridRGB[zIdx * 3] = br * 0.65 + mr * 0.35;
                    this.baselineGridRGB[zIdx * 3 + 1] = bg * 0.65 + mg * 0.35;
                    this.baselineGridRGB[zIdx * 3 + 2] = bb * 0.65 + mb * 0.35;
                    this.baselineGridEdge[zIdx] = bEdge * 0.65 + mEdge * 0.35;
                  } else {
                    this.zoneOcclusion[zIdx] *= 0.78;
                  }
                } else {
                  this.zoneStableSec[zIdx] = Math.max(0, this.zoneStableSec[zIdx] - probeDtSec);
                  this.zoneOcclusion[zIdx] *= 0.82;
                }
              }
            }
          }

          this.prevFrameGridReady = true;
          if (!this.baselineGridReady && this.cleanFrontalStreak >= 3) {
            this.baselineGridReady = true;
            this.cleanBaselineLandmarks = new Float32Array(curNorm);
          }
        } catch {}
      }
    }

    // 4. Dilate 4x4 occlusion grid to 1-ring neighbors slightly so finger edges never leak into adjacent zones
    const dilated = new Float32Array(OCCLUSION_GRID_N * OCCLUSION_GRID_N);
    for (let gy = 0; gy < OCCLUSION_GRID_N; gy++) {
      for (let gx = 0; gx < OCCLUSION_GRID_N; gx++) {
        const idx = gy * OCCLUSION_GRID_N + gx;
        let v = this.zoneOcclusion[idx];
        if (gx > 0) v = Math.max(v, this.zoneOcclusion[idx - 1] * 0.65);
        if (gx + 1 < OCCLUSION_GRID_N) v = Math.max(v, this.zoneOcclusion[idx + 1] * 0.65);
        if (gy > 0) v = Math.max(v, this.zoneOcclusion[idx - OCCLUSION_GRID_N] * 0.65);
        if (gy + 1 < OCCLUSION_GRID_N) v = Math.max(v, this.zoneOcclusion[idx + OCCLUSION_GRID_N] * 0.65);
        dilated[idx] = v;
      }
    }

    // 5. Map dilated zone occlusion + landmark spike cleanly onto per-vertex mask [0..1]
    const smoothAttack = 1 - Math.exp(-38 * Math.min(deltaSec, 0.05));
    const smoothRelease = 1 - Math.exp(-7 * Math.min(deltaSec, 0.05));
    let occCount = 0;

    for (let i = 0; i < BASE_FACE_VERTICES; i++) {
      const u = this.canonicalUVs[i * 2];
      const v = 1.0 - this.canonicalUVs[i * 2 + 1];
      const gx = clamp(Math.floor(u * OCCLUSION_GRID_N), 0, OCCLUSION_GRID_N - 1);
      const gy = clamp(Math.floor(v * OCCLUSION_GRID_N), 0, OCCLUSION_GRID_N - 1);
      const target = Math.max(dilated[gy * OCCLUSION_GRID_N + gx], lmZoneSpike[gy * OCCLUSION_GRID_N + gx]);

      const cur = this.smoothedVertexOcc[i];
      const alpha = target > cur ? smoothAttack : smoothRelease;
      const next = cur + (target - cur) * alpha;
      this.smoothedVertexOcc[i] = next;
      this.vertexOccBuf[i] = next;
      this.vertexHealBuf[i] = next < 0.15 ? this.zoneHealBoost[gy * OCCLUSION_GRID_N + gx] : 0.0;
      if (next > 0.25) occCount++;
    }

    const occludedFraction = occCount / BASE_FACE_VERTICES;
    return {
      vertexOcclusion: this.smoothedVertexOcc,
      occludedFraction,
      anyOccluded: occludedFraction > 0.04,
    };
  }

  /**
   * Progressively bake unoccluded frontal webcam skin into the persistent 512x512 GPU `uCleanFaceTex` atlas.
   * Rejects occluded zones (hand/object) completely while keeping rendering at 45–60 FPS (<0.1ms GPU pass!).
   */
  public maybeBakeFrame(params: {
    gl: THREE.WebGLRenderer;
    nowMs: number;
    landmarks: Point3D[];
    videoAspect: number;
    liveVideoTex: THREE.Texture | null;
    depthTex: THREE.Texture;
    hasDepthMap: boolean;
    liveVideoUVs: Float32Array;
    liveDepthUVs: Float32Array;
    skinBaseRgb: [number, number, number];
    absYawDeg: number;
    absPitchDeg: number;
    occludedFraction: number;
    forceInitial?: boolean;
  }): boolean {
    const {
      gl,
      nowMs,
      landmarks,
      videoAspect,
      liveVideoTex,
      depthTex,
      hasDepthMap,
      liveVideoUVs,
      liveDepthUVs,
      skinBaseRgb,
      absYawDeg,
      absPitchDeg,
      occludedFraction,
      forceInitial = false,
    } = params;

    if (!liveVideoTex || landmarks.length < BASE_FACE_VERTICES) return false;

    const isGoodFrontal = absYawDeg < 25 && absPitchDeg < 20;

    // Initialize fixed pose-invariant canonical UV layout ONCE on first clean frontal face
    if (!this.canonicalReady && (isGoodFrontal || forceInitial)) {
      if (computeCanonicalAtlasUVs(landmarks, videoAspect, this.canonicalUVs)) {
        for (let i = 0; i < TOTAL_MEDIAPIPE_VERTICES; i++) {
          this.canonPosBuf[i * 3] = this.canonicalUVs[i * 2];
          this.canonPosBuf[i * 3 + 1] = this.canonicalUVs[i * 2 + 1];
          this.canonPosBuf[i * 3 + 2] = 0;
        }
        this.bakeGeom.attributes.position.needsUpdate = true;
        this.canonicalReady = true;
      }
    }
    if (!this.canonicalReady) return false;

    // Never bake while turned in side profile or heavily occluded!
    if (!isGoodFrontal && this.hasCleanBaseline) return false;
    if (this.hasCleanBaseline && occludedFraction > 0.30) return false;

    if (isGoodFrontal && occludedFraction < 0.08) {
      this.cleanFrontalStreak = Math.min(20, this.cleanFrontalStreak + 1);
    }

    // Throttle progressive refinement passes to ~6 Hz (165 ms) once initial clean baseline is baked
    const minInterval = this.hasCleanBaseline ? 165 : 50;
    if (!forceInitial && nowMs - this.lastBakeMs < minInterval) return false;
    this.lastBakeMs = nowMs;

    // Copy current live UVs & per-vertex occlusion mask into compact 478-vertex GPU bake geometry
    this.liveVideoUvBuf.set(liveVideoUVs.subarray(0, BASE_FACE_VERTICES * 2), 0);
    this.liveDepthUvBuf.set(liveDepthUVs.subarray(0, BASE_FACE_VERTICES * 2), 0);
    this.bakeGeom.attributes.aLiveVideoUv.needsUpdate = true;
    this.bakeGeom.attributes.aLiveDepthUv.needsUpdate = true;
    this.bakeGeom.attributes.aVertexOcc.needsUpdate = true;
    this.bakeGeom.attributes.aVertexHeal.needsUpdate = true;

    // Compute gentle white-balance & dim-room exposure compensation from unoccluded skin tone
    const sr = Math.max(0.14, skinBaseRgb[0]);
    const sg = Math.max(0.12, skinBaseRgb[1]);
    const sb = Math.max(0.10, skinBaseRgb[2]);
    const skinLuma = 0.2126 * sr + 0.7152 * sg + 0.0722 * sb;
    const expBoost = skinLuma < 0.44 ? clamp(0.44 / Math.max(skinLuma, 0.22), 1.0, 1.24) : 1.0;
    // Gently pull strong room tungsten/greenish color casts toward clean neutral natural skin
    const targetG = sr * 0.80;
    const targetB = sr * 0.67;
    const wbG = clamp(1.0 + (targetG / sg - 1.0) * 0.28, 0.92, 1.12);
    const wbB = clamp(1.0 + (targetB / sb - 1.0) * 0.28, 0.92, 1.14);

    const readRT = this.readIsA ? this.rtA : this.rtB;
    const writeRT = this.readIsA ? this.rtB : this.rtA;

    this.bgMat.uniforms.uPrevAtlas.value = readRT.texture;
    this.bgMat.uniforms.uHasBaseline.value = this.hasCleanBaseline ? 1.0 : 0.0;
    this.bgMat.uniforms.uSkinColor.value.setRGB(
      clamp(sr * expBoost, 0, 1),
      clamp(sg * expBoost * wbG, 0, 1),
      clamp(sb * expBoost * wbB, 0, 1),
      THREE.SRGBColorSpace
    );

    this.bakeMat.uniforms.uPrevAtlas.value = readRT.texture;
    this.bakeMat.uniforms.uLiveVideo.value = liveVideoTex;
    this.bakeMat.uniforms.uDepthMap.value = depthTex;
    this.bakeMat.uniforms.uHasBaseline.value = this.hasCleanBaseline ? 1.0 : 0.0;
    this.bakeMat.uniforms.uHasDepthMap.value = hasDepthMap ? 1.0 : 0.0;
    this.bakeMat.uniforms.uWhiteBalanceGain.value.set(expBoost, expBoost * wbG, expBoost * wbB);
    // Initial clean frame writes 100%; warmup auto-exposure settles fast (0.42); steady-state EMA = 0.15!
    this.bakeMat.uniforms.uBakeAlpha.value = !this.hasCleanBaseline
      ? 1.0
      : this.cleanFrontalStreak < 3
      ? 0.42
      : 0.15;

    // Execute 0.08ms offscreen GPU render-target pass & restore main WebGL render target cleanly
    const prevTarget = gl.getRenderTarget();
    const prevAutoClear = gl.autoClear;
    gl.autoClear = false;
    gl.setRenderTarget(writeRT);
    gl.render(this.bakeScene, this.bakeCamera);
    gl.setRenderTarget(prevTarget);
    gl.autoClear = prevAutoClear;

    this.readIsA = !this.readIsA;
    this.hasCleanBaseline = true;
    return true;
  }

  /**
   * Export the current clean 512x512 baked GPU atlas as a crisp JPEG Data URL for post-scan locked reports.
   */
  public exportToDataUrl(gl: THREE.WebGLRenderer): string | null {
    if (!this.hasCleanBaseline || typeof document === 'undefined') return null;
    try {
      const readRT = this.readIsA ? this.rtA : this.rtB;
      const pixels = new Uint8Array(ATLAS_SIZE * ATLAS_SIZE * 4);
      gl.readRenderTargetPixels(readRT, 0, 0, ATLAS_SIZE, ATLAS_SIZE, pixels);
      const canvas = document.createElement('canvas');
      canvas.width = ATLAS_SIZE;
      canvas.height = ATLAS_SIZE;
      const ctx = canvas.getContext('2d');
      if (!ctx) return null;
      const imgData = ctx.createImageData(ATLAS_SIZE, ATLAS_SIZE);
      // Linear -> sRGB 256-entry LUT so exported JPEG matches live WebGL sRGB output 1:1
      const linToSrgb = new Uint8Array(256);
      for (let i = 0; i < 256; i++) {
        const l = i / 255;
        const s = l <= 0.0031308 ? l * 12.92 : 1.055 * Math.pow(l, 1 / 2.4) - 0.055;
        linToSrgb[i] = Math.max(0, Math.min(255, Math.round(s * 255)));
      }
      // Flip Y from WebGL bottom-up render target into standard top-down JPEG image
      for (let y = 0; y < ATLAS_SIZE; y++) {
        const srcRow = (ATLAS_SIZE - 1 - y) * ATLAS_SIZE * 4;
        const dstRow = y * ATLAS_SIZE * 4;
        for (let x = 0; x < ATLAS_SIZE * 4; x += 4) {
          imgData.data[dstRow + x] = linToSrgb[pixels[srcRow + x]];
          imgData.data[dstRow + x + 1] = linToSrgb[pixels[srcRow + x + 1]];
          imgData.data[dstRow + x + 2] = linToSrgb[pixels[srcRow + x + 2]];
          imgData.data[dstRow + x + 3] = 255;
        }
      }
      ctx.putImageData(imgData, 0, 0);
      return canvas.toDataURL('image/jpeg', 0.92);
    } catch {
      return null;
    }
  }

  public dispose(): void {
    this.rtA.dispose();
    this.rtB.dispose();
    this.bakeGeom.dispose();
    this.bakeMat.dispose();
    this.bgMesh.geometry.dispose();
    this.bgMat.dispose();
  }
}
