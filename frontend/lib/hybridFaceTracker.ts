'use client';

import * as THREE from 'three';
import type { DepthNormalReliefMaps, Point3D } from '@/types/diagnostic';
import { perfProfiler } from '@/lib/perfProfiler';

const BACKEND_HTTP_URL = process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:8000';

function getBackendWebSocketUrl(path: string): string {
  try {
    const u = new URL(BACKEND_HTTP_URL);
    u.protocol = u.protocol === 'https:' ? 'wss:' : 'ws:';
    u.pathname = path;
    u.search = '';
    return u.toString();
  } catch {
    return `ws://localhost:8000${path}`;
  }
}

function getFace3DWebSocketUrl(): string {
  return getBackendWebSocketUrl('/ws/face3d');
}

function getDepthWebSocketUrl(): string {
  return getBackendWebSocketUrl('/ws/depth');
}

export function getROS2BridgeWebSocketUrl(): string {
  return getBackendWebSocketUrl('/ws');
}

export interface ROS2BridgeStatus {
  connected: boolean;
  mode: string;
  nodeCount: number;
  cCoreBackend: string;
}

/**
 * Shared single-source-of-truth live head pose read by BOTH CameraScanner (left) and Face3DViewer (right)
 * so frontend and backend yaw angles NEVER disagree!
 */
export interface UnifiedHeadPoseRefData {
  mpYaw: number;
  mpPitch: number;
  mpRoll: number;
  activeYaw: number;
  activePitch: number;
  activeRoll: number;
  source: 'mediapipe_frontal' | 'backend_profile' | 'locked_report';
  /** Raw 16-float column-major MediaPipe facialTransformationMatrixes[0].data (zero-copy updated at 60 FPS) */
  facialMatrix?: Float32Array | null;
  /** Latest timestamp (ms) when facialMatrix was refreshed */
  facialMatrixMs?: number;
}

export type HybridTrackingMode = 'mediapipe_frontal' | 'backend_profile' | 'locked_report';

export interface ProfileTrackPose {
  ok: boolean;
  yaw: number;
  pitch: number;
  roll: number;
  rotation_matrix: number[][]; // 3x3 row-major orthonormal matrix
  translation: [number, number, number];
  confidence: number;
  engine?: string;
  inferenceMs?: number;
}

export interface Calibrated3DMMMesh {
  ok: boolean;
  engine: string;
  viewsUsed: number;
  alphaShp: number[];
  /** Compact calibrated 3DMM web mesh (vertices flat [x,y,z,...], triangles, uvs) */
  vertices: number[];
  triangles: number[];
  uvs: number[];
  tmj_indices: {
    rightCondyle: number;
    rightGonion: number;
    chinMenton: number;
    leftGonion: number;
    leftCondyle: number;
  };
  /** 68 canonical 3DMM landmarks (normalized around nasal bridge) */
  landmarks68: Array<[number, number, number]>;
  /** Anthropometric depth ratios derived from fused 3DDFA_V2 alpha_shp (used to calibrate 468 mesh 1:1!) */
  anthropometricRatios: {
    noseTipZRatio: number;
    subnasaleZRatio: number;
    upperLipZRatio: number;
    lowerLipZRatio: number;
    chinZRatio: number;
    cheekZRatio: number;
    jawGonionZRatio: number;
    browZRatio: number;
    depthToWidthRatio: number;
  };
}

/**
 * Adaptive One-Euro Low-Pass Filter for jitter-free yet zero-lag 60 FPS tracking.
 */
export class OneEuroFilter1D {
  private xPrev: number | null = null;
  private dxPrev = 0;

  constructor(
    private readonly minCutoff = 1.6,
    private readonly beta = 0.045,
    private readonly dCutoff = 1.0
  ) {}

  private alpha(cutoff: number, dt: number): number {
    const tau = 1.0 / (2.0 * Math.PI * Math.max(cutoff, 0.01));
    return 1.0 / (1.0 + tau / Math.max(dt, 1e-4));
  }

  public reset(): void {
    this.xPrev = null;
    this.dxPrev = 0;
  }

  public filter(x: number, dt: number): number {
    if (!Number.isFinite(x)) return this.xPrev ?? 0;
    if (this.xPrev === null) {
      this.xPrev = x;
      this.dxPrev = 0;
      return x;
    }
    const safeDt = Math.max(1 / 180, Math.min(dt, 0.25));
    const dx = (x - this.xPrev) / safeDt;
    const aD = this.alpha(this.dCutoff, safeDt);
    const dxHat = aD * dx + (1 - aD) * this.dxPrev;
    const cutoff = this.minCutoff + this.beta * Math.abs(dxHat);
    const aX = this.alpha(cutoff, safeDt);
    const xHat = aX * x + (1 - aX) * this.xPrev;
    this.xPrev = xHat;
    this.dxPrev = dxHat;
    return xHat;
  }
}

export interface HybridFrameState {
  mode: HybridTrackingMode;
  wsConnected: boolean;
  /** True when geometry should freeze calibrated personal shape & rotate parent group via quaternion */
  freezeMeshShape: boolean;
  /** Smoothed 3D head orientation quaternion for the parent THREE.Group (0°–±90°) */
  groupQuaternion: THREE.Quaternion;
  yawDeg: number;
  pitchDeg: number;
  rollDeg: number;
  confidence: number;
  backendEngine: string;
}

const ENTER_PROFILE_YAW_DEG = 35.0;
const EXIT_PROFILE_YAW_DEG = 29.0;
const MEDIAPIPE_DROP_GRACE_MS = 110;
const PROFILE_FRAME_MIN_INTERVAL_MS = 220; // Non-blocking async cadence so 3D viewer stays >= 30 FPS at yaw >= 45°!

/**
 * Async, non-blocking JPEG frame encoder using Offscreen/Canvas toBlob + FileReader
 * so video frame encoding NEVER blocks the WebGL animation loop!
 */
function encodeVideoFrameAsync(
  video: HTMLVideoElement,
  canvas: HTMLCanvasElement,
  targetW = 224,
  quality = 0.62,
  forceSquare = false
): Promise<string | null> {
  return new Promise((resolve) => {
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (vw < 64 || vh < 64 || video.readyState < 2) {
      resolve(null);
      return;
    }
    const targetH = forceSquare ? targetW : Math.max(126, Math.round((vh / vw) * targetW));
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      resolve(null);
      return;
    }
    ctx.drawImage(video, 0, 0, targetW, targetH);
    if (typeof canvas.toBlob === 'function') {
      canvas.toBlob(
        (blob) => {
          if (!blob) {
            resolve(null);
            return;
          }
          const reader = new FileReader();
          reader.onloadend = () => {
            resolve(typeof reader.result === 'string' ? reader.result : null);
          };
          reader.onerror = () => resolve(null);
          reader.readAsDataURL(blob);
        },
        'image/jpeg',
        quality
      );
    } else {
      try {
        resolve(canvas.toDataURL('image/jpeg', quality));
      } catch {
        resolve(null);
      }
    }
  });
}

/**
 * Seamless 0°–±90° Hybrid Face Tracker Controller:
 * - State A (|yaw| < 35° & MediaPipe active): 60 FPS MediaPipe frontal micro-expressions
 * - State B (|yaw| >= 35° OR MediaPipe dropped): Python ws/face3d (6DRepNet + 3DDFA_V2 ONNX)
 *   freezing personal 3D shape geometry and driving parent THREE.Group via Quaternion SLERP + One-Euro filter.
 * - Offline safe: gracefully falls back to MediaPipe-only without throwing if ws/face3d is unavailable.
 */
export class HybridFaceTracker {
  private ws: WebSocket | null = null;
  private wsConnected = false;
  private disposed = false;
  private reconnectTimer: number | null = null;
  private reconnectDelayMs = 1500;
  private inFlightProfileReq = false;
  private lastProfileSendMs = 0;

  private mode: HybridTrackingMode = 'mediapipe_frontal';
  private lastMediaPipeSeenMs = 0;
  private consecutiveFrontalFrames = 0;
  private lastBackendPose: ProfileTrackPose | null = null;
  private lastBackendPoseMs = 0;

  private captureCanvas: HTMLCanvasElement | null = null;
  private encodingFrame = false;
  private lastKnownYawDeg = 0;
  private lastKnownPitchDeg = 0;
  private lastKnownRollDeg = 0;
  private handoffBlendT = 1.0;
  private readonly handoffStartQuat = new THREE.Quaternion();

  private readonly yawFilter = new OneEuroFilter1D(1.8, 0.055, 1.0);
  private readonly pitchFilter = new OneEuroFilter1D(1.8, 0.05, 1.0);
  private readonly rollFilter = new OneEuroFilter1D(1.8, 0.05, 1.0);
  private readonly smoothedQuat = new THREE.Quaternion();
  private readonly targetQuat = new THREE.Quaternion();
  private readonly identityQuat = new THREE.Quaternion();
  private readonly tmpEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  private readonly tmpMat4 = new THREE.Matrix4();

  private pendingCalibrateResolve: ((val: Calibrated3DMMMesh | null) => void) | null = null;

  public connect(): void {
    if (this.disposed || typeof window === 'undefined') return;
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }

    try {
      const ws = new WebSocket(getFace3DWebSocketUrl());
      this.ws = ws;

      ws.onopen = () => {
        if (this.disposed) {
          ws.close();
          return;
        }
        this.wsConnected = true;
        this.reconnectDelayMs = 1500;
        this.inFlightProfileReq = false;
      };

      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(String(event.data));
          if (msg?.mode === 'track_profile') {
            this.inFlightProfileReq = false;
            if (typeof msg.inferenceMs === 'number' && Number.isFinite(msg.inferenceMs)) {
              perfProfiler.recordBackendTiming({ visionCCoreMs: msg.inferenceMs });
            }
            if (msg.ok && Array.isArray(msg.rotation_matrix)) {
              this.lastBackendPose = msg as ProfileTrackPose;
              this.lastBackendPoseMs = performance.now();
            }
          } else if (msg?.mode === 'calibrate' && this.pendingCalibrateResolve) {
            const cb = this.pendingCalibrateResolve;
            this.pendingCalibrateResolve = null;
            cb(msg.ok ? (msg as Calibrated3DMMMesh) : null);
          }
        } catch {
          this.inFlightProfileReq = false;
        }
      };

      ws.onerror = () => {
        this.wsConnected = false;
        this.inFlightProfileReq = false;
      };

      ws.onclose = () => {
        this.wsConnected = false;
        this.inFlightProfileReq = false;
        if (this.pendingCalibrateResolve) {
          const cb = this.pendingCalibrateResolve;
          this.pendingCalibrateResolve = null;
          cb(null);
        }
        if (!this.disposed) {
          this.scheduleReconnect();
        }
      };
    } catch {
      this.wsConnected = false;
      this.scheduleReconnect();
    }
  }

  private scheduleReconnect(): void {
    if (this.reconnectTimer !== null || this.disposed) return;
    this.reconnectTimer = window.setTimeout(() => {
      this.reconnectTimer = null;
      this.reconnectDelayMs = Math.min(25000, Math.round(this.reconnectDelayMs * 1.6));
      this.connect();
    }, this.reconnectDelayMs);
  }

  public dispose(): void {
    this.disposed = true;
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.ws) {
      try {
        this.ws.close();
      } catch {}
      this.ws = null;
    }
    this.wsConnected = false;
  }

  public isConnected(): boolean {
    return this.wsConnected;
  }

  public resetSmoothing(): void {
    this.yawFilter.reset();
    this.pitchFilter.reset();
    this.rollFilter.reset();
    this.smoothedQuat.identity();
    this.targetQuat.identity();
    this.lastBackendPose = null;
    this.mode = 'mediapipe_frontal';
  }

  private sendProfileFrameAsync(video: HTMLVideoElement, nowMs: number): void {
    if (this.encodingFrame || this.inFlightProfileReq || !this.ws || this.ws.readyState !== WebSocket.OPEN) {
      return;
    }
    if (!this.captureCanvas) {
      this.captureCanvas = document.createElement('canvas');
    }
    this.encodingFrame = true;
    this.lastProfileSendMs = nowMs;
    void encodeVideoFrameAsync(video, this.captureCanvas, 224, 0.62)
      .then((jpg) => {
        this.encodingFrame = false;
        if (!jpg || !this.ws || this.ws.readyState !== WebSocket.OPEN || this.disposed) return;
        this.inFlightProfileReq = true;
        try {
          this.ws.send(JSON.stringify({ mode: 'track_profile', imageBase64: jpg }));
        } catch {
          this.inFlightProfileReq = false;
        }
      })
      .catch(() => {
        this.encodingFrame = false;
      });
  }

  /**
   * Estimate signed head Euler angles (deg) directly from 3D MediaPipe landmarks for fast frontal handoff detection.
   */
  public estimateMediaPipePoseDeg(
    landmarks: Point3D[],
    aspect: number
  ): { yawDeg: number; pitchDeg: number; rollDeg: number } {
    const rEye = landmarks[33];
    const lEye = landmarks[263];
    const rTmp = landmarks[234];
    const lTmp = landmarks[454];
    const forehead = landmarks[10];
    const chin = landmarks[152];
    const nose = landmarks[1];
    if (!rEye || !lEye || !rTmp || !lTmp || !forehead || !chin || !nose) {
      return { yawDeg: 0, pitchDeg: 0, rollDeg: 0 };
    }

    const dxEye = (lEye.x - rEye.x) * aspect;
    const dyEye = lEye.y - rEye.y;
    const dzEye = (lEye.z - rEye.z) * aspect;
    const rollDeg = (Math.atan2(dyEye, Math.max(1e-4, dxEye)) * 180) / Math.PI;

    const dxTmp = (lTmp.x - rTmp.x) * aspect;
    const dzTmp = (lTmp.z - rTmp.z) * aspect;
    const yawOrb = Math.atan2(dzEye, Math.max(1e-4, dxEye));
    const yawTmp = Math.atan2(dzTmp, Math.max(1e-4, dxTmp));
    const yawDeg = ((yawOrb * 0.6 + yawTmp * 0.4) * 180) / Math.PI;

    const dyFace = Math.max(0.05, chin.y - forehead.y);
    const dzFace = (chin.z - forehead.z) * aspect;
    const pitchDeg = (Math.atan2(dzFace, dyFace) * 180) / Math.PI;

    return {
      yawDeg: Math.max(-90, Math.min(90, yawDeg)),
      pitchDeg: Math.max(-75, Math.min(75, pitchDeg)),
      rollDeg: Math.max(-75, Math.min(75, rollDeg)),
    };
  }

  /**
   * Step the hybrid state machine once per 60 FPS WebGL frame.
   */
  public step(params: {
    nowMs: number;
    deltaSec: number;
    isLockedReport: boolean;
    mediaPipeLandmarks: Point3D[] | null;
    videoElement: HTMLVideoElement | null;
    videoAspect: number;
    unifiedPoseRef?: { current: UnifiedHeadPoseRefData } | null;
  }): HybridFrameState {
    const {
      nowMs,
      deltaSec,
      isLockedReport,
      mediaPipeLandmarks,
      videoElement,
      videoAspect,
      unifiedPoseRef,
    } = params;

    if (isLockedReport) {
      this.mode = 'locked_report';
      this.smoothedQuat.slerp(this.identityQuat, Math.min(1, 1 - Math.exp(-14 * deltaSec)));
      if (unifiedPoseRef) {
        unifiedPoseRef.current.activeYaw = 0;
        unifiedPoseRef.current.activePitch = 0;
        unifiedPoseRef.current.activeRoll = 0;
        unifiedPoseRef.current.source = 'locked_report';
      }
      return {
        mode: 'locked_report',
        wsConnected: this.wsConnected,
        freezeMeshShape: false,
        groupQuaternion: this.smoothedQuat,
        yawDeg: 0,
        pitchDeg: 0,
        rollDeg: 0,
        confidence: 1,
        backendEngine: this.lastBackendPose?.engine || '3ddfa-v2+6drepnet',
      };
    }

    const hasMediaPipe = Boolean(mediaPipeLandmarks && mediaPipeLandmarks.length >= 468);
    let mpYaw = this.lastKnownYawDeg;
    let mpPitch = this.lastKnownPitchDeg;
    let mpRoll = this.lastKnownRollDeg;

    if (hasMediaPipe && mediaPipeLandmarks) {
      this.lastMediaPipeSeenMs = nowMs;
      // Prefer authoritative MediaPipe facialTransformationMatrix pose when provided by CameraScanner
      if (unifiedPoseRef && Number.isFinite(unifiedPoseRef.current.mpYaw)) {
        mpYaw = unifiedPoseRef.current.mpYaw;
        mpPitch = unifiedPoseRef.current.mpPitch;
        mpRoll = unifiedPoseRef.current.mpRoll;
      } else {
        const pose = this.estimateMediaPipePoseDeg(mediaPipeLandmarks, videoAspect);
        mpYaw = pose.yawDeg;
        mpPitch = pose.pitchDeg;
        mpRoll = pose.rollDeg;
      }
      this.lastKnownYawDeg = mpYaw;
      this.lastKnownPitchDeg = mpPitch;
      this.lastKnownRollDeg = mpRoll;
    }

    const mpDropped = !hasMediaPipe && nowMs - this.lastMediaPipeSeenMs > MEDIAPIPE_DROP_GRACE_MS;

    // Hysteresis handoff at |yaw| >= 35° (freeze MediaPipe deformation & smoothly hand off quaternion via SLERP)
    if (this.mode === 'mediapipe_frontal') {
      if ((Math.abs(mpYaw) >= ENTER_PROFILE_YAW_DEG || mpDropped) && this.wsConnected) {
        this.mode = 'backend_profile';
        this.consecutiveFrontalFrames = 0;
        // Seed SLERP directly from current MediaPipe 35° orientation so transition has ZERO visual snap!
        this.tmpEuler.set(
          THREE.MathUtils.degToRad(-mpPitch),
          THREE.MathUtils.degToRad(-mpYaw),
          THREE.MathUtils.degToRad(mpRoll),
          'YXZ'
        );
        this.smoothedQuat.setFromEuler(this.tmpEuler);
        this.handoffStartQuat.copy(this.smoothedQuat);
        this.handoffBlendT = 0.0;
      }
    } else {
      const backendYawAbs =
        this.lastBackendPose && nowMs - this.lastBackendPoseMs < 1500
          ? Math.abs(this.lastBackendPose.yaw)
          : Math.abs(mpYaw);
      if (
        hasMediaPipe &&
        Math.abs(mpYaw) < EXIT_PROFILE_YAW_DEG &&
        backendYawAbs < EXIT_PROFILE_YAW_DEG + 5
      ) {
        this.consecutiveFrontalFrames += 1;
        if (this.consecutiveFrontalFrames >= 4) {
          this.mode = 'mediapipe_frontal';
        }
      } else {
        this.consecutiveFrontalFrames = 0;
      }
      if (!this.wsConnected && hasMediaPipe) {
        this.mode = 'mediapipe_frontal';
      }
    }

    // Async non-blocking throttled WS stream (every 175 ms, 224x168 JPEG) while approaching/in profile
    const shouldQueryBackend =
      this.wsConnected &&
      videoElement &&
      !this.inFlightProfileReq &&
      !this.encodingFrame &&
      nowMs - this.lastProfileSendMs >= PROFILE_FRAME_MIN_INTERVAL_MS &&
      (this.mode === 'backend_profile' || Math.abs(mpYaw) >= 31.0 || mpDropped);

    if (shouldQueryBackend && videoElement) {
      this.sendProfileFrameAsync(videoElement, nowMs);
    }

    // Compute ONE single unified orientation & publish back to unifiedPoseRef
    let rawYaw = mpYaw;
    let rawPitch = mpPitch;
    let rawRoll = mpRoll;
    let conf = hasMediaPipe ? 0.96 : 0.4;

    if (this.mode === 'backend_profile') {
      const hasFreshBackend = Boolean(this.lastBackendPose && nowMs - this.lastBackendPoseMs < 1400);
      if (hasFreshBackend && this.lastBackendPose) {
        const bp = this.lastBackendPose;
        rawYaw = this.yawFilter.filter(bp.yaw, deltaSec);
        rawPitch = this.pitchFilter.filter(bp.pitch, deltaSec);
        rawRoll = this.rollFilter.filter(bp.roll, deltaSec);
        conf = bp.confidence;

        // Build smooth continuous gimbal-lock-free quaternion from filtered backend pose / rotation matrix
        const m = bp.rotation_matrix;
        if (m && m.length === 3 && m[0]?.length === 3) {
          this.tmpMat4.set(
            m[0][0], -m[0][1], -m[0][2], 0,
            -m[1][0], m[1][1], m[1][2], 0,
            -m[2][0], m[2][1], m[2][2], 0,
            0, 0, 0, 1
          );
          this.targetQuat.setFromRotationMatrix(this.tmpMat4);
        } else {
          this.tmpEuler.set(
            THREE.MathUtils.degToRad(-rawPitch),
            THREE.MathUtils.degToRad(-rawYaw),
            THREE.MathUtils.degToRad(rawRoll),
            'YXZ'
          );
          this.targetQuat.setFromEuler(this.tmpEuler);
        }
      } else {
        // Hold smooth last orientation during first 175ms before first backend response arrives
        rawYaw = this.yawFilter.filter(mpYaw, deltaSec);
        rawPitch = this.pitchFilter.filter(mpPitch, deltaSec);
        rawRoll = this.rollFilter.filter(mpRoll, deltaSec);
        this.tmpEuler.set(
          THREE.MathUtils.degToRad(-rawPitch),
          THREE.MathUtils.degToRad(-rawYaw),
          THREE.MathUtils.degToRad(rawRoll),
          'YXZ'
        );
        this.targetQuat.setFromEuler(this.tmpEuler);
      }

      this.handoffBlendT = Math.min(1.0, this.handoffBlendT + deltaSec * 5.0);
      const slerpAlpha = Math.min(1, 1 - Math.exp(-12 * Math.min(deltaSec, 0.05)));
      this.smoothedQuat.slerp(this.targetQuat, slerpAlpha);
    } else {
      // Frontal MediaPipe mode (< 35°): smooth pose tracking via MediaPipe, group quaternion stays identity
      rawYaw = this.yawFilter.filter(mpYaw, deltaSec);
      rawPitch = this.pitchFilter.filter(mpPitch, deltaSec);
      rawRoll = this.rollFilter.filter(mpRoll, deltaSec);
      const slerpAlpha = Math.min(1, 1 - Math.exp(-18 * Math.min(deltaSec, 0.05)));
      this.smoothedQuat.slerp(this.identityQuat, slerpAlpha);
    }

    const outYaw = Math.round(rawYaw * 10) / 10;
    const outPitch = Math.round(rawPitch * 10) / 10;
    const outRoll = Math.round(rawRoll * 10) / 10;

    if (unifiedPoseRef) {
      unifiedPoseRef.current.activeYaw = outYaw;
      unifiedPoseRef.current.activePitch = outPitch;
      unifiedPoseRef.current.activeRoll = outRoll;
      unifiedPoseRef.current.source = this.mode;
    }

    return {
      mode: this.mode,
      wsConnected: this.wsConnected,
      freezeMeshShape: this.mode === 'backend_profile',
      groupQuaternion: this.smoothedQuat,
      yawDeg: outYaw,
      pitchDeg: outPitch,
      rollDeg: outRoll,
      confidence: Number(conf.toFixed(2)),
      backendEngine: this.lastBackendPose?.engine || '6drepnet+3ddfa-v2',
    };
  }

  /**
   * Multi-View 3DDFA_V2 3DMM Calibration (`mode: "calibrate"`):
   * Accepts 3–5 keyframes (0°, ±45°, optional ±80°), averages alpha_shp across views, and returns
   * personalized 3D mesh + anthropometric ratios. Falls back cleanly to REST /api/face3d/calibrate if WS closed.
   */
  public async calibrateMultiView(framesBase64: string[]): Promise<Calibrated3DMMMesh | null> {
    const cleanFrames = framesBase64.filter((f) => typeof f === 'string' && f.length > 100).slice(0, 5);
    if (cleanFrames.length === 0) return null;

    // 1. Prefer open WebSocket ws/face3d
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      const wsResult = await new Promise<Calibrated3DMMMesh | null>((resolve) => {
        const timer = window.setTimeout(() => {
          if (this.pendingCalibrateResolve) {
            this.pendingCalibrateResolve = null;
            resolve(null);
          }
        }, 6500);
        this.pendingCalibrateResolve = (res) => {
          window.clearTimeout(timer);
          resolve(res);
        };
        try {
          this.ws!.send(JSON.stringify({ mode: 'calibrate', frames: cleanFrames }));
        } catch {
          window.clearTimeout(timer);
          this.pendingCalibrateResolve = null;
          resolve(null);
        }
      });
      if (wsResult?.ok) return wsResult;
    }

    // 2. HTTP fallback POST /api/face3d/calibrate
    try {
      const ctrl = new AbortController();
      const tId = window.setTimeout(() => ctrl.abort(), 7000);
      const res = await fetch(`${BACKEND_HTTP_URL}/api/face3d/calibrate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ frames: cleanFrames }),
        signal: ctrl.signal,
      });
      window.clearTimeout(tId);
      if (!res.ok) return null;
      const data = (await res.json()) as Calibrated3DMMMesh;
      return data?.ok ? data : null;
    } catch {
      return null;
    }
  }
}

/**
 * Apply fused 3DDFA_V2 3DMM anthropometric depth ratios gently onto 468 canonical MediaPipe landmarks
 * so the personalized 3D face matches nose bridge, chin projection, cheeks, and jawline 1:1 while
 * preserving exact MediaPipe topology (TMJ arches, BioFace3D overlays, 52-BS expressions).
 */
export function apply3DDFAAnthropometricCalibration(
  canonicalLandmarks: Point3D[],
  calibration: Calibrated3DMMMesh | null,
  videoAspect = 16 / 9
): Point3D[] {
  if (!calibration?.ok || !canonicalLandmarks || canonicalLandmarks.length < 468) {
    return canonicalLandmarks;
  }
  const r = calibration.anthropometricRatios;
  if (!r) return canonicalLandmarks;

  const aspect = Math.max(0.5, Math.min(3.0, Number.isFinite(videoAspect) ? videoAspect : 16 / 9));
  const p168 = canonicalLandmarks[168];
  const rTmp = canonicalLandmarks[234];
  const lTmp = canonicalLandmarks[454];
  if (!p168 || !rTmp || !lTmp) return canonicalLandmarks;

  const biTempW = Math.max(0.05, Math.hypot((lTmp.x - rTmp.x) * aspect, lTmp.y - rTmp.y));
  const curDepth = (0.5 * (rTmp.z + lTmp.z) - canonicalLandmarks[1].z) * aspect;
  const curRatio = curDepth / biTempW;
  const targetRatio = Math.max(0.48, Math.min(0.76, r.depthToWidthRatio || 0.58));
  // Smooth volumetric ratio blend (60% 3DDFA_V2 3DMM + 40% live stereo/MediaPipe)
  const scaleFactor =
    curRatio > 0.15 ? Math.max(0.86, Math.min(1.28, (targetRatio * 0.6 + curRatio * 0.4) / curRatio)) : 1.0;

  return canonicalLandmarks.map((p) => ({
    x: p.x,
    y: p.y,
    z: p168.z + (p.z - p168.z) * scaleFactor,
  }));
}

/**
 * Async, non-blocking ROS 2 `web_bridge_node` (`ws://localhost:8000/ws`) + Depth Anything V2 / C-Core client.
 * Publishes throttled frames to `camera_node` (min 360 ms, never overlaps in-flight requests, paused in profile
 * & locked report) and receives `/face/depth_normal`, `/face/skin_rgb`, and `/ear/metrics` topics without
 * ever blocking 30–60 FPS Three.js rendering. Automatically falls back to `/ws/depth` if `/ws` is unavailable.
 */
export class LiveDepthStreamClient {
  private ws: WebSocket | null = null;
  private connected = false;
  private disposed = false;
  private inFlight = false;
  private encoding = false;
  private lastSendMs = 0;
  private minIntervalMs = 400; // ~2.5 Hz default (matches backend Depth Anything V2 cadence)
  private streamEnabled = true;
  private reconnectTimer: number | null = null;
  private reconnectDelayMs = 2000;
  private canvas: HTMLCanvasElement | null = null;
  private useRos2Bridge = true;
  private pendingServiceCbs = new Map<string, (data: unknown) => void>();

  constructor(
    private readonly onDepthMaps: (maps: DepthNormalReliefMaps) => void,
    private readonly callbacks?: {
      onSkinRgb?: (rgb255: [number, number, number], backend: string) => void;
      onBridgeStatus?: (status: ROS2BridgeStatus) => void;
    }
  ) {}

  public connect(): void {
    if (this.disposed || typeof window === 'undefined') return;
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    try {
      const targetUrl = this.useRos2Bridge ? getROS2BridgeWebSocketUrl() : getDepthWebSocketUrl();
      const ws = new WebSocket(targetUrl);
      this.ws = ws;
      ws.onopen = () => {
        if (this.disposed) {
          ws.close();
          return;
        }
        this.connected = true;
        this.inFlight = false;
        this.reconnectDelayMs = 2000;
        if (this.useRos2Bridge) {
          try {
            ws.send(JSON.stringify({ type: 'status' }));
          } catch {}
        }
      };
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(String(ev.data));
          if (msg?.type === 'status' && msg?.data) {
            this.callbacks?.onBridgeStatus?.({
              connected: true,
              mode: String(msg.data.mode || 'ros2-lightweight-graph'),
              nodeCount: Number(msg.data.nodeCount ?? 5),
              cCoreBackend: String(msg.data?.cCore?.activeImageBackend || 'openmp-c'),
            });
            return;
          }
          if (msg?.type === 'service_response' && msg?.requestId) {
            const cb = this.pendingServiceCbs.get(String(msg.requestId));
            if (cb) {
              this.pendingServiceCbs.delete(String(msg.requestId));
              cb(msg.data);
            }
            return;
          }
          if (msg?.type === 'topic') {
            if (msg.topic === '/face/depth_normal' && msg.data?.ok) {
              this.inFlight = false;
              const d = msg.data;
              const depMs = Number(d.emaLatencyMs ?? d.computeMs ?? d.inferenceMs);
              if (Number.isFinite(depMs) && depMs > 0) {
                perfProfiler.recordBackendTiming({ depthAiMs: depMs });
              }
              if (d.depthMapBase64 && d.normalMapBase64) {
                this.onDepthMaps({
                  depthMapBase64: d.depthMapBase64,
                  normalMapBase64: d.normalMapBase64,
                  faceCropBounds:
                    Array.isArray(d.faceCropBounds) && d.faceCropBounds.length === 4
                      ? (d.faceCropBounds as [number, number, number, number])
                      : [0.22, 0.1, 0.78, 0.86],
                  depthSnapshotPath: d.depthSnapshotPath ?? null,
                  reliefContrast: Number(d.reliefContrast ?? 0),
                  engine: String(d.engine || 'depth-anything-v2-small-onnx+openmp-c'),
                });
              }
            } else if (msg.topic === '/face/skin_rgb' && Array.isArray(msg.data?.skinRgb255)) {
              const rgb = msg.data.skinRgb255 as number[];
              if (rgb.length >= 3) {
                this.callbacks?.onSkinRgb?.(
                  [Number(rgb[0]), Number(rgb[1]), Number(rgb[2])],
                  String(msg.data.backend || 'openmp-c')
                );
              }
            }
            return;
          }
          // Legacy `/ws/depth` direct response fallback
          this.inFlight = false;
          if (msg?.ok && msg.depthMapBase64 && msg.normalMapBase64) {
            this.onDepthMaps({
              depthMapBase64: msg.depthMapBase64,
              normalMapBase64: msg.normalMapBase64,
              faceCropBounds:
                Array.isArray(msg.faceCropBounds) && msg.faceCropBounds.length === 4
                  ? (msg.faceCropBounds as [number, number, number, number])
                  : [0.22, 0.1, 0.78, 0.86],
              depthSnapshotPath: msg.depthSnapshotPath ?? null,
              reliefContrast: Number(msg.reliefContrast ?? 0),
              engine: String(msg.engine || 'depth-anything-v2-small-onnx+sobel-normal'),
            });
          }
        } catch {
          this.inFlight = false;
        }
      };
      ws.onerror = () => {
        if (!this.connected && this.useRos2Bridge) {
          this.useRos2Bridge = false;
        }
        this.connected = false;
        this.inFlight = false;
      };
      ws.onclose = () => {
        this.connected = false;
        this.inFlight = false;
        this.callbacks?.onBridgeStatus?.({
          connected: false,
          mode: 'disconnected',
          nodeCount: 0,
          cCoreBackend: 'offline',
        });
        if (!this.disposed) {
          this.scheduleReconnect();
        }
      };
    } catch {
      this.connected = false;
      this.scheduleReconnect();
    }
  }

  public callService<T = unknown>(service: string, payload: Record<string, unknown>): Promise<T | null> {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN || !this.useRos2Bridge) {
      return Promise.resolve(null);
    }
    return new Promise((resolve) => {
      const requestId = `req-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      const timer = window.setTimeout(() => {
        if (this.pendingServiceCbs.delete(requestId)) resolve(null);
      }, 6000);
      this.pendingServiceCbs.set(requestId, (data) => {
        window.clearTimeout(timer);
        resolve((data as T) ?? null);
      });
      try {
        this.ws!.send(JSON.stringify({ type: 'service', service, requestId, payload }));
      } catch {
        window.clearTimeout(timer);
        this.pendingServiceCbs.delete(requestId);
        resolve(null);
      }
    });
  }

  private scheduleReconnect(): void {
    if (this.reconnectTimer !== null || this.disposed) return;
    this.reconnectTimer = window.setTimeout(() => {
      this.reconnectTimer = null;
      this.reconnectDelayMs = Math.min(25000, Math.round(this.reconnectDelayMs * 1.6));
      this.connect();
    }, this.reconnectDelayMs);
  }

  public setMinIntervalMs(ms: number): void {
    this.minIntervalMs = Math.max(220, Math.min(5000, ms));
  }

  public setEnabled(enabled: boolean): void {
    this.streamEnabled = enabled;
  }

  public maybeSendFrame(
    nowMs: number,
    video: HTMLVideoElement | null,
    landmarks: Point3D[] | null,
    absYawDeg: number,
    isLockedReport: boolean
  ): void {
    // Safety release if an async depth topic was dropped by best-effort sensor QoS (>2.4s)
    if (this.inFlight && nowMs - this.lastSendMs > 2400) {
      this.inFlight = false;
    }
    // Async depth cadence (~2.5 Hz default, stepped down automatically under Quality Scaling!)
    if (
      !this.streamEnabled ||
      isLockedReport ||
      !this.connected ||
      this.inFlight ||
      this.encoding ||
      !video ||
      !landmarks ||
      landmarks.length < 468 ||
      absYawDeg > 28 ||
      nowMs - this.lastSendMs < this.minIntervalMs ||
      !this.ws ||
      this.ws.readyState !== WebSocket.OPEN
    ) {
      return;
    }
    if (!this.canvas) {
      this.canvas = document.createElement('canvas');
    }
    this.encoding = true;
    this.lastSendMs = nowMs;
    const compactLms = landmarks.slice(0, 468).map((p) => ({ x: p.x, y: p.y, z: p.z }));
    void encodeVideoFrameAsync(video, this.canvas, 256, 0.65, true)
      .then((jpg) => {
        this.encoding = false;
        if (!jpg || !this.ws || this.ws.readyState !== WebSocket.OPEN || this.disposed) return;
        this.inFlight = true;
        try {
          if (this.useRos2Bridge) {
            this.ws.send(
              JSON.stringify({
                type: 'frame',
                source: 'browser_webrtc',
                imageBase64: jpg,
                landmarks: compactLms,
                videoAspect: video.videoWidth && video.videoHeight ? video.videoWidth / video.videoHeight : 16 / 9,
                yawHint: absYawDeg,
                requestDepth: true,
                requestPose90: false,
                requestMesh: false,
              })
            );
          } else {
            this.ws.send(
              JSON.stringify({
                imageBase64: jpg,
                landmarks: compactLms,
                normalStrength: 5.8,
              })
            );
          }
        } catch {
          this.inFlight = false;
        }
      })
      .catch(() => {
        this.encoding = false;
      });
  }

  public dispose(): void {
    this.disposed = true;
    this.pendingServiceCbs.clear();
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.ws) {
      try {
        this.ws.close();
      } catch {}
      this.ws = null;
    }
    this.connected = false;
  }
}

export { LiveDepthStreamClient as ROS2WebBridgeClient };

/**
 * Request Depth Anything V2 (Small, ONNX) Depth Map + CUDA/OpenMP C Sobel Normal Map from backend.
 * Gracefully returns null if offline.
 */
export async function requestDepthAndNormalMaps(params: {
  imageBase64: string;
  landmarks?: Point3D[];
  normalStrength?: number;
  saveSessionId?: string;
}): Promise<DepthNormalReliefMaps | null> {
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 5500);
    const res = await fetch(`${BACKEND_HTTP_URL}/api/depth/estimate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        imageBase64: params.imageBase64,
        landmarks: params.landmarks?.slice(0, 468).map((p) => ({ x: p.x, y: p.y })),
        normalStrength: params.normalStrength ?? 5.5,
        saveSessionId: params.saveSessionId,
      }),
      signal: controller.signal,
    });
    clearTimeout(timer);
    if (!res.ok) return null;
    const data = await res.json();
    if (!data?.ok || !data.depthMapBase64 || !data.normalMapBase64) return null;
    return {
      depthMapBase64: data.depthMapBase64,
      normalMapBase64: data.normalMapBase64,
      faceCropBounds:
        Array.isArray(data.faceCropBounds) && data.faceCropBounds.length === 4
          ? (data.faceCropBounds as [number, number, number, number])
          : [0.22, 0.1, 0.78, 0.86],
      depthSnapshotPath: data.depthSnapshotPath ?? null,
      reliefContrast: Number(data.reliefContrast ?? 0),
      engine: String(data.engine || 'depth-anything-v2-small-onnx+openmp-c'),
    };
  } catch {
    return null;
  }
}
