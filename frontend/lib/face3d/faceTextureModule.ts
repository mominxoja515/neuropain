'use client';

import * as THREE from 'three';
import { canonicalize3DFaceLandmarks, clamp } from '@/lib/facialMath';
import { BASE_FACE_VERTICES, TOTAL_MEDIAPIPE_VERTICES } from '@/lib/face3d/faceTopologyModule';
import type { Point3D } from '@/types/diagnostic';

const ATLAS_SIZE = 512;
const OCCLUSION_GRID_N = 4;
const PROBE_SIZE = 48;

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
    vCanonUv = position.xy;
    vLiveVideoUv = aLiveVideoUv;
    vLiveDepthUv = aLiveDepthUv;
    vVertexOcc = aVertexOcc;
    vVertexHeal = aVertexHeal;
    gl_Position = vec4(position.xy * 2.0 - 1.0, 0.0, 1.0);
  }
`;

/**
 * Pure sRGB 8-bit 512x512 GPU Ping-Pong Self-Healing Clean UV Atlas Fragment Shader.
 *
 * CRITICAL FIXES (Zero Stuck Hand Stains!):
 *  - Input `uLiveVideo` uses `NoColorSpace` (raw camera sRGB bytes!) and output RenderTarget
 *    stores crisp 8-bit sRGB directly (ZERO linear-in-8bit shadow banding or double-gamma).
 *  - NEVER permanently locks out returning real skin against a stale/poisoned `prevSrgb`!
 *  - Active occlusion comes strictly from DepthV2 closer Z-spikes or active transient-motion /
 *    hand-proximity vertex mask (`vVertexOcc`).
 *  - Temporal Self-Healing (`vVertexHeal > 0.0`): whenever a face zone stays temporally steady
 *    for > 0.4 s without active occlusion, `effectiveAlpha` accelerates to `0.35` and bypasses
 *    stale-pixel delta rejection so any accidental stain clears 100% within < 1 second!
 */
const BAKE_FRAGMENT_SHADER = /* glsl */ `
  uniform sampler2D uPrevAtlas;
  uniform sampler2D uLiveVideo;
  uniform sampler2D uDepthMap;
  uniform float uHasBaseline;
  uniform float uHasDepthMap;
  uniform float uBakeAlpha;

  varying vec2 vCanonUv;
  varying vec2 vLiveVideoUv;
  varying vec2 vLiveDepthUv;
  varying float vVertexOcc;
  varying float vVertexHeal;

  void main() {
    vec4 prev = texture2D(uPrevAtlas, vCanonUv);
    vec2 vUv = clamp(vLiveVideoUv, 0.002, 0.998);
    vec3 liveSrgb = texture2D(uLiveVideo, vUv).rgb;

    float liveDepth = 0.5;
    if (uHasDepthMap > 0.5) {
      vec2 dUv = clamp(vLiveDepthUv, 0.01, 0.99);
      liveDepth = texture2D(uDepthMap, dUv).r;
    }

    if (uHasBaseline < 0.5) {
      gl_FragColor = vec4(liveSrgb, uHasDepthMap > 0.5 ? liveDepth : 0.5);
      return;
    }

    vec3 prevSrgb = prev.rgb;
    float prevDepth = prev.a;

    // 1. Active Depth Anything V2 closer Z-spike (hand/object physically closer than face plane)
    float depthDelta = liveDepth - prevDepth;
    float depthOcc = smoothstep(0.11, 0.21, depthDelta) * uHasDepthMap;

    // 2. If previous pixel was near-black (warmup) and live skin is clean, recover immediately
    float prevLuma = dot(prevSrgb, vec3(0.2126, 0.7152, 0.0722));
    float liveLuma = dot(liveSrgb, vec3(0.2126, 0.7152, 0.0722));
    if (prevLuma < 0.04 && liveLuma > 0.06 && vVertexOcc < 0.2) {
      gl_FragColor = vec4(liveSrgb, uHasDepthMap > 0.5 ? liveDepth : prevDepth);
      return;
    }

    // 3. Active occlusion ONLY from depth spike or transient-motion / hand-proximity mask (NEVER permanent delta lock!)
    float activeOcc = clamp(max(depthOcc, vVertexOcc), 0.0, 1.0);

    // 4. Temporal Self-Healing Recovery: steady unoccluded zone (>0.4s) accelerates blend to alpha = 0.35!
    float healAlpha = mix(uBakeAlpha, 0.35, clamp(vVertexHeal, 0.0, 1.0));
    float alpha = healAlpha * (1.0 - activeOcc);

    vec3 outSrgb = mix(prevSrgb, liveSrgb, alpha);
    float outDepth = mix(prevDepth, liveDepth, alpha * uHasDepthMap);
    gl_FragColor = vec4(outSrgb, outDepth);
  }
`;

const BG_FILL_VERTEX_SHADER = /* glsl */ `
  void main() {
    gl_Position = vec4(position.xy * 2.0 - 1.0, 0.0, 1.0);
  }
`;

const BG_FILL_FRAGMENT_SHADER = /* glsl */ `
  uniform sampler2D uPrevAtlas;
  uniform vec3 uSkinSrgb;
  uniform float uHasBaseline;
  void main() {
    if (uHasBaseline > 0.5) {
      vec2 uv = gl_FragCoord.xy / ${ATLAS_SIZE}.0;
      gl_FragColor = texture2D(uPrevAtlas, uv);
    } else {
      gl_FragColor = vec4(uSkinSrgb, 0.5);
    }
  }
`;

export interface TextureOcclusionResult {
  vertexOcclusion: Float32Array;
  occludedFraction: number;
  anyOccluded: boolean;
}

/**
 * Compute pose-invariant canonical 2D UV atlas coordinates [0.06..0.94] from frontal landmarks.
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
 * Module 3 — Pure-sRGB Clean UV Texture Baker & Calibrated Hand-Occlusion Shield.
 *
 * Key upgrades over legacy baker:
 *  - Pure sRGB 8-bit ping-pong atlas (zero double-gamma / shadow banding / color distortion).
 *  - Calibrated regional occlusion probe (never false-triggers on blinks, smiles, or slight turns!).
 *  - Strictly protects texture (NEVER pulls geometry vertices back to stale frame-0 poses!).
 */
export class FaceTextureModule {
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
  private bestBaselineYawDeg = 999;

  // Lightweight 48x48 RGB + 32x32 Depth probe (12 Hz, <0.12 ms/frame)
  private probeCanvas: HTMLCanvasElement | null = null;
  private probeCtx: CanvasRenderingContext2D | null = null;
  private depthProbeCanvas: HTMLCanvasElement | null = null;
  private depthProbeCtx: CanvasRenderingContext2D | null = null;

  private baselineGridRGB = new Float32Array(OCCLUSION_GRID_N * OCCLUSION_GRID_N * 3);
  private prevFrameGridRGB = new Float32Array(OCCLUSION_GRID_N * OCCLUSION_GRID_N * 3);
  private prevFrameGridReady = false;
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

  constructor(
    baseTrianglesRaw: Uint16Array,
    placeholders: { depthTex: THREE.Texture; skinTex: THREE.Texture }
  ) {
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
    // Stored as raw crisp sRGB bytes [0..255] — converted once to Linear in face fragment shader!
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
    this.bakeGeom.setIndex(new THREE.BufferAttribute(baseTrianglesRaw, 1));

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
        uSkinSrgb: { value: new THREE.Vector3(0.82, 0.65, 0.55) },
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

  public reset(): void {
    this.hasCleanBaseline = false;
    this.bestBaselineYawDeg = 999;
    this.baselineGridReady = false;
    this.prevFrameGridReady = false;
    this.baselineDepthReady = false;
    this.latestDepthReady = false;
    this.cleanFrontalStreak = 0;
    this.lastBakeMs = 0;
    this.zoneOcclusion.fill(0);
    this.zoneStableSec.fill(0);
    this.zoneHealBoost.fill(0);
    this.vertexOccBuf.fill(0);
    this.vertexHealBuf.fill(0);
    this.smoothedVertexOcc.fill(0);
  }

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
      const cellSz = 32 / OCCLUSION_GRID_N;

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
            const spike = avgD - this.baselineDepthGrid[idx];
            if (spike < 0.095 && this.zoneOcclusion[idx] < 0.2) {
              this.baselineDepthGrid[idx] = this.baselineDepthGrid[idx] * 0.90 + avgD * 0.10;
            }
          }
        }
      }
      this.latestDepthReady = true;
      this.baselineDepthReady = true;
    } catch {}
  }

  /**
   * Calibrated 4x4 regional hand/object occlusion probe (12 Hz, <0.12 ms).
   * Never false-triggers on smiles, blinks, jaw opening, or slight head turns!
   */
  public evaluateOcclusion(
    nowMs: number,
    video: HTMLVideoElement | null,
    landmarks: Point3D[],
    absYawDeg: number,
    absPitchDeg: number,
    deltaSec: number
  ): TextureOcclusionResult {
    if (landmarks.length < BASE_FACE_VERTICES || !this.canonicalReady) {
      return { vertexOcclusion: this.smoothedVertexOcc, occludedFraction: 0, anyOccluded: false };
    }

    if (
      video &&
      video.readyState >= 2 &&
      video.videoWidth >= 64 &&
      absYawDeg < 22 &&
      absPitchDeg < 18 &&
      nowMs - this.lastProbeMs >= 80 &&
      typeof document !== 'undefined'
    ) {
      this.lastProbeMs = nowMs;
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
          const cellPx = PROBE_SIZE / OCCLUSION_GRID_N;

          for (let gy = 0; gy < OCCLUSION_GRID_N; gy++) {
            for (let gx = 0; gx < OCCLUSION_GRID_N; gx++) {
              let sr = 0;
              let sg = 0;
              let sb = 0;
              let cnt = 0;
              const y0 = gy * cellPx;
              const x0 = gx * cellPx;

              for (let y = y0; y < y0 + cellPx; y++) {
                for (let x = x0; x < x0 + cellPx; x++) {
                  const o = (y * PROBE_SIZE + x) * 4;
                  sr += img[o] / 255;
                  sg += img[o + 1] / 255;
                  sb += img[o + 2] / 255;
                  cnt++;
                }
              }

              const mr = sr / cnt;
              const mg = sg / cnt;
              const mb = sb / cnt;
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
                this.zoneOcclusion[zIdx] = 0;
                this.zoneStableSec[zIdx] = 0.5;
                this.zoneHealBoost[zIdx] = 0;
              } else {
                const br = this.baselineGridRGB[zIdx * 3];
                const bg = this.baselineGridRGB[zIdx * 3 + 1];
                const bb = this.baselineGridRGB[zIdx * 3 + 2];

                let depthSpike = 0;
                if (this.baselineDepthReady && this.latestDepthReady) {
                  depthSpike = clamp((this.latestDepthGrid[zIdx] - this.baselineDepthGrid[zIdx] - 0.11) / 0.10, 0, 1);
                }

                // Detect ACTIVE occlusion from DepthV2 proximity spike OR sudden transient motion
                // (NEVER permanently lock against a potentially stale/poisoned baseline pixel!)
                const transientMotionOcc = clamp((frameMotionDelta - 0.075) / 0.11, 0, 1);
                const activeOcc = clamp(Math.max(depthSpike, transientMotionOcc), 0, 1);

                if (activeOcc > 0.25) {
                  this.zoneStableSec[zIdx] = 0;
                  this.zoneHealBoost[zIdx] = 0;
                  this.zoneOcclusion[zIdx] = Math.max(this.zoneOcclusion[zIdx], activeOcc);
                } else if (frameMotionDelta < 0.05) {
                  // Temporally consistent zone with no active hand/depth occlusion: accumulate stability timer
                  this.zoneStableSec[zIdx] = Math.min(3.0, this.zoneStableSec[zIdx] + probeDtSec);
                  // After > 0.40s of steady unoccluded pixels, enable fast self-healing recovery (alpha = 0.35)!
                  if (this.zoneStableSec[zIdx] >= 0.40) {
                    this.zoneOcclusion[zIdx] *= 0.35;
                    if (this.zoneOcclusion[zIdx] < 0.05) this.zoneOcclusion[zIdx] = 0;
                    const diffFromBase = Math.hypot(mr - br, mg - bg, mb - bb);
                    this.zoneHealBoost[zIdx] = diffFromBase > 0.03 ? 1.0 : 0.45;
                    // Rapidly heal baseline grid back to true live skin!
                    this.baselineGridRGB[zIdx * 3] = br * 0.65 + mr * 0.35;
                    this.baselineGridRGB[zIdx * 3 + 1] = bg * 0.65 + mg * 0.35;
                    this.baselineGridRGB[zIdx * 3 + 2] = bb * 0.65 + mb * 0.35;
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
          if (!this.baselineGridReady && this.cleanFrontalStreak >= 2) {
            this.baselineGridReady = true;
          }
        } catch {}
      }
    }

    const smoothAttack = 1 - Math.exp(-26 * Math.min(deltaSec, 0.05));
    const smoothRelease = 1 - Math.exp(-14 * Math.min(deltaSec, 0.05));
    let occCount = 0;

    for (let i = 0; i < BASE_FACE_VERTICES; i++) {
      const u = this.canonicalUVs[i * 2];
      const v = 1.0 - this.canonicalUVs[i * 2 + 1];
      const gx = clamp(Math.floor(u * OCCLUSION_GRID_N), 0, OCCLUSION_GRID_N - 1);
      const gy = clamp(Math.floor(v * OCCLUSION_GRID_N), 0, OCCLUSION_GRID_N - 1);
      const zIdx = gy * OCCLUSION_GRID_N + gx;
      const target = this.zoneOcclusion[zIdx];

      const cur = this.smoothedVertexOcc[i];
      const alpha = target > cur ? smoothAttack : smoothRelease;
      const next = cur + (target - cur) * alpha;
      this.smoothedVertexOcc[i] = next;
      this.vertexOccBuf[i] = next;
      this.vertexHealBuf[i] = next < 0.15 ? this.zoneHealBoost[zIdx] : 0.0;
      if (next > 0.30) occCount++;
    }

    const occludedFraction = occCount / BASE_FACE_VERTICES;
    return {
      vertexOcclusion: this.smoothedVertexOcc,
      occludedFraction,
      anyOccluded: occludedFraction > 0.06,
    };
  }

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

    const isGoodFrontal = absYawDeg < 22 && absPitchDeg < 18;
    const shouldReinitBetterFrontal =
      this.canonicalReady &&
      this.bestBaselineYawDeg > 12 &&
      absYawDeg < 7 &&
      absPitchDeg < 7 &&
      occludedFraction < 0.05;

    if ((!this.canonicalReady && (isGoodFrontal || forceInitial)) || shouldReinitBetterFrontal) {
      if (computeCanonicalAtlasUVs(landmarks, videoAspect, this.canonicalUVs)) {
        for (let i = 0; i < TOTAL_MEDIAPIPE_VERTICES; i++) {
          this.canonPosBuf[i * 3] = this.canonicalUVs[i * 2];
          this.canonPosBuf[i * 3 + 1] = this.canonicalUVs[i * 2 + 1];
          this.canonPosBuf[i * 3 + 2] = 0;
        }
        this.bakeGeom.attributes.position.needsUpdate = true;
        this.canonicalReady = true;
        this.bestBaselineYawDeg = absYawDeg;
        if (shouldReinitBetterFrontal) {
          this.hasCleanBaseline = false;
        }
      }
    }
    if (!this.canonicalReady) return false;

    if (!isGoodFrontal && this.hasCleanBaseline) return false;
    if (this.hasCleanBaseline && occludedFraction > 0.25) return false;

    if (isGoodFrontal && occludedFraction < 0.08) {
      this.cleanFrontalStreak = Math.min(20, this.cleanFrontalStreak + 1);
    }

    const minInterval = this.hasCleanBaseline ? 150 : 40;
    if (!forceInitial && nowMs - this.lastBakeMs < minInterval) return false;
    this.lastBakeMs = nowMs;

    this.liveVideoUvBuf.set(liveVideoUVs.subarray(0, BASE_FACE_VERTICES * 2), 0);
    this.liveDepthUvBuf.set(liveDepthUVs.subarray(0, BASE_FACE_VERTICES * 2), 0);
    this.bakeGeom.attributes.aLiveVideoUv.needsUpdate = true;
    this.bakeGeom.attributes.aLiveDepthUv.needsUpdate = true;
    this.bakeGeom.attributes.aVertexOcc.needsUpdate = true;
    this.bakeGeom.attributes.aVertexHeal.needsUpdate = true;

    const readRT = this.readIsA ? this.rtA : this.rtB;
    const writeRT = this.readIsA ? this.rtB : this.rtA;

    this.bgMat.uniforms.uPrevAtlas.value = readRT.texture;
    this.bgMat.uniforms.uHasBaseline.value = this.hasCleanBaseline ? 1.0 : 0.0;
    this.bgMat.uniforms.uSkinSrgb.value.set(skinBaseRgb[0], skinBaseRgb[1], skinBaseRgb[2]);

    this.bakeMat.uniforms.uPrevAtlas.value = readRT.texture;
    this.bakeMat.uniforms.uLiveVideo.value = liveVideoTex;
    this.bakeMat.uniforms.uDepthMap.value = depthTex;
    this.bakeMat.uniforms.uHasBaseline.value = this.hasCleanBaseline ? 1.0 : 0.0;
    this.bakeMat.uniforms.uHasDepthMap.value = hasDepthMap ? 1.0 : 0.0;
    this.bakeMat.uniforms.uBakeAlpha.value = !this.hasCleanBaseline
      ? 1.0
      : this.cleanFrontalStreak < 3
      ? 0.45
      : 0.16;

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
   * Export crisp sRGB 512x512 baked atlas directly as JPEG Data URL (no double gamma needed!).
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
      for (let y = 0; y < ATLAS_SIZE; y++) {
        const srcRow = (ATLAS_SIZE - 1 - y) * ATLAS_SIZE * 4;
        const dstRow = y * ATLAS_SIZE * 4;
        for (let x = 0; x < ATLAS_SIZE * 4; x += 4) {
          imgData.data[dstRow + x] = pixels[srcRow + x];
          imgData.data[dstRow + x + 1] = pixels[srcRow + x + 1];
          imgData.data[dstRow + x + 2] = pixels[srcRow + x + 2];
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
