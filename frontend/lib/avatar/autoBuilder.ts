'use client';

import type { Point3D } from '@/types/diagnostic';
import type { UnifiedHeadPoseRefData } from '@/lib/hybridFaceTracker';
import type { LoadedArkitHeadAsset } from '@/lib/face3d/arkitHeadModule';
import {
  buildCalibrationData,
  captureFaceCropCanvas,
  computeLaplacianVariance,
  disposeEnrollmentFrames,
  isFaceFullyVisible,
  type AvatarFramePoseId,
  type KeptEnrollmentFrame,
} from '@/lib/avatar/enrollment';
import { computeNeutralBaseline, computePersonalShapeSpec } from '@/lib/avatar/shapeFit';
import { sampleIrisAndTeethColors } from '@/lib/avatar/avatarUtils';
import { AVATAR_ATLAS_SIZE_HIGH, AVATAR_ATLAS_SIZE_LOW, bakePersonalAvatarAtlas } from '@/lib/avatar/textureBake';
import { analyzeHairFromEnrollment } from '@/lib/avatar/hair';
import { buildUserFaceSilhouetteMask } from '@/lib/avatar/silhouetteIoU';
import {
  buildGuestAvatarName,
  computeLocalFaceDescriptor,
  DESCRIPTOR_MATCH_THRESHOLD,
  findMatchingAvatarByDescriptor,
} from '@/lib/avatar/identity';
import {
  AVATAR_PROFILE_VERSION,
  computeTrueAvatarQuality,
  evaluateAvatarSafetyNet,
  saveAvatarProfile,
  type AvatarProfile,
} from '@/lib/avatar/profileStore';
import { avatarDebugStore } from '@/lib/avatar/avatarDebug';
import { clamp } from '@/lib/facialMath';

export const AUTO_EVAL_INTERVAL_MS = 500; // ~2 Hz evaluation (never in render loop)
export const AUTO_EVAL_SIZE = 160; // Downscaled 160 px analysis buffer
export const AUTO_NEUTRAL_HOLD_SEC = 8.0; // Stage 1 personal shape after >= 8 s calm frontal neutral
export const AUTO_REBAKE_MIN_INTERVAL_MS = 10000; // Re-bake in Web Worker at most once every 10 s
export const AUTO_MAX_KEPT_FRAMES = 40;
export const AUTO_REPLACE_IMPROVEMENT_RATIO = 1.12;

export const AUTO_BUCKET_WEIGHTS: Readonly<Record<string, number>> = {
  yaw_0: 22,
  'yaw_-15': 14,
  yaw_15: 14,
  'yaw_-30': 11,
  yaw_30: 11,
  'yaw_-45': 6,
  yaw_45: 6,
  pitch_up: 5,
  pitch_down: 5,
  smile_teeth: 1.2,
  brows_up: 1.2,
  frown: 1.2,
  eyes_squeezed: 1.2,
  mouth_open: 1.2,
};

interface ScoredBucketFrame {
  frame: KeptEnrollmentFrame;
  score: number;
}

export interface AutoBuilderSnapshot {
  stage: 0 | 1 | 2;
  avatarQuality: number;
  buckets: Record<string, number>;
  keptCount: number;
  isCollecting: boolean;
  isBaking: boolean;
  neutralSec: number;
  lastQualityChangeMs: number;
  activeProfileName: string;
  wearingGlasses: boolean;
}

export interface AutoBuilderInputs {
  getVideo: () => HTMLVideoElement | null;
  getLandmarks: () => Point3D[];
  getBlendshapes: () => Record<string, number>;
  getAspect: () => number;
  getPose: () => UnifiedHeadPoseRefData | undefined;
  getAsset: () => LoadedArkitHeadAsset | null;
  getPatientName: () => string;
  getLowQualityTier: () => boolean;
  isPausedByUi: () => boolean;
  onProfileUpdate: (profile: AvatarProfile, fromIdentityMatch: boolean) => void;
  onStateChange: (state: AutoBuilderSnapshot) => void;
}

function classifyBucket(yaw: number, pitch: number, bs: Record<string, number>): AvatarFramePoseId | null {
  const smile = 0.5 * ((bs.mouthSmileLeft ?? 0) + (bs.mouthSmileRight ?? 0));
  const browUp = (bs.browInnerUp ?? 0) + 0.5 * ((bs.browOuterUpLeft ?? 0) + (bs.browOuterUpRight ?? 0));
  const frown = 0.5 * ((bs.browDownLeft ?? 0) + (bs.browDownRight ?? 0));
  const squint = 0.5 * ((bs.eyeSquintLeft ?? 0) + (bs.eyeSquintRight ?? 0));
  const jawOpen = bs.jawOpen ?? 0;

  if (Math.abs(yaw) <= 22 && Math.abs(pitch) <= 16) {
    if (jawOpen > 0.34) return 'mouth_open';
    if (smile > 0.48) return 'smile_teeth';
    if (browUp > 0.62) return 'brows_up';
    if (frown > 0.44) return 'frown';
    if (squint > 0.44) return 'eyes_squeezed';
  }
  if (Math.abs(yaw) <= 18 && pitch > 12) return 'pitch_up';
  if (Math.abs(yaw) <= 18 && pitch < -12) return 'pitch_down';
  if (Math.abs(pitch) > 22 || Math.abs(yaw) > 54) return null;

  const snapped = clamp(Math.round(yaw / 15) * 15, -45, 45);
  return `yaw_${snapped}` as AvatarFramePoseId;
}

function isCalmNeutralFrame(yaw: number, pitch: number, bs: Record<string, number>): boolean {
  if (Math.abs(yaw) > 14 || Math.abs(pitch) > 12) return false;
  const jaw = bs.jawOpen ?? 0;
  const smile = 0.5 * ((bs.mouthSmileLeft ?? 0) + (bs.mouthSmileRight ?? 0));
  const browUp = bs.browInnerUp ?? 0;
  const pucker = bs.mouthPucker ?? 0;
  return jaw < 0.10 && smile < 0.18 && browUp < 0.25 && pucker < 0.20;
}

/** Passive background avatar builder: ~2 Hz 160 px frame curation + throttled 10 s Web Worker baking. */
export class PassiveAvatarBuilder {
  private readonly inputs: AutoBuilderInputs;
  private readonly evalCanvas: HTMLCanvasElement | null;
  private readonly buckets = new Map<string, ScoredBucketFrame[]>();
  private timerId: number | null = null;
  private consentGranted = false;
  private wearingGlasses = false;
  private stage: 0 | 1 | 2 = 0;
  private neutralAccumSec = 0;
  private prevTickMs = 0;
  private prevYaw = 0;
  private prevPitch = 0;
  private prevNoseX = 0.5;
  private prevNoseY = 0.5;
  private dirtyForBake = false;
  private isBaking = false;
  private lastBakeMs = 0;
  private lastQuality = 0;
  private lastQualityChangeMs = Date.now();
  private identityResolved = false;
  private activeProfile: AvatarProfile | null = null;
  private activeName = '';

  constructor(inputs: AutoBuilderInputs) {
    this.inputs = inputs;
    this.evalCanvas = typeof document !== 'undefined' ? document.createElement('canvas') : null;
    if (this.evalCanvas) {
      this.evalCanvas.width = AUTO_EVAL_SIZE;
      this.evalCanvas.height = AUTO_EVAL_SIZE;
    }
  }

  public setConsent(granted: boolean): void {
    this.consentGranted = granted;
    if (granted) this.start();
    else this.stop();
    this.emitState(false);
  }

  public setWearingGlasses(wearing: boolean): void {
    if (this.wearingGlasses === wearing) return;
    this.wearingGlasses = wearing;
    if (this.activeProfile) {
      this.dirtyForBake = true;
      this.lastBakeMs = 0;
    }
    this.emitState(this.timerId !== null);
  }

  public hydrateExternalProfile(profile: AvatarProfile | null): void {
    this.activeProfile = profile;
    this.activeName = profile?.name ?? '';
    this.wearingGlasses = Boolean(profile?.wearingGlasses);
    this.identityResolved = Boolean(profile);
    this.stage = profile ? (profile.atlasPng ? 2 : 1) : 0;
    this.lastQuality = profile?.avatarQuality ?? this.computeQuality();
    this.lastQualityChangeMs = Date.now();
    this.emitState(this.timerId !== null);
  }

  public resetSession(): void {
    const allFrames = this.collectAllFrames();
    disposeEnrollmentFrames(allFrames);
    this.buckets.clear();
    this.stage = 0;
    this.neutralAccumSec = 0;
    this.dirtyForBake = false;
    this.identityResolved = false;
    this.activeProfile = null;
    this.activeName = '';
    this.lastQuality = 0;
    this.lastQualityChangeMs = Date.now();
    this.emitState(this.timerId !== null);
  }

  public start(): void {
    if (typeof window === 'undefined' || !this.consentGranted || this.timerId !== null) return;
    this.prevTickMs = performance.now();
    this.timerId = window.setInterval(() => {
      void this.tick();
    }, AUTO_EVAL_INTERVAL_MS);
  }

  public stop(): void {
    if (this.timerId !== null && typeof window !== 'undefined') {
      window.clearInterval(this.timerId);
      this.timerId = null;
    }
  }

  public dispose(): void {
    this.stop();
    const allFrames = this.collectAllFrames();
    disposeEnrollmentFrames(allFrames);
    this.buckets.clear();
  }

  private collectAllFrames(): KeptEnrollmentFrame[] {
    const out: KeptEnrollmentFrame[] = [];
    this.buckets.forEach((arr) => arr.forEach((entry) => out.push(entry.frame)));
    return out;
  }

  private computeCoverageFrac(): number {
    let pct = 0;
    for (const [k, w] of Object.entries(AUTO_BUCKET_WEIGHTS)) {
      const list = this.buckets.get(k);
      if (list && list.length > 0) pct += w;
    }
    return clamp(pct / 100, 0, 1);
  }

  private computeQuality(): number {
    const covFrac = this.computeCoverageFrac();
    if (!this.activeProfile) {
      // Before first verified bake, cap provisional display below 45% (never falsely report 100% from buckets alone!)
      return Math.round(covFrac * 45);
    }
    return computeTrueAvatarQuality({
      reprojectionL1: this.activeProfile.reprojectionL1 ?? 0.14,
      reprojectionSsim: this.activeProfile.reprojectionSsim ?? 0.75,
      coverageFrac: Math.max(covFrac, (this.activeProfile.avatarQuality ?? 0) / 100),
      silhouetteIoU: this.activeProfile.shape?.silhouetteIoU ?? 0.82,
    });
  }

  private emitState(collecting: boolean): void {
    const q = this.computeQuality();
    if (q !== this.lastQuality) {
      this.lastQuality = q;
      this.lastQualityChangeMs = Date.now();
    }
    const bucketFill: Record<string, number> = {};
    for (const k of Object.keys(AUTO_BUCKET_WEIGHTS)) {
      const list = this.buckets.get(k);
      bucketFill[k] = list && list.length > 0 ? clamp(list[0].score / 60, 0.35, 1) : 0;
    }
    this.inputs.onStateChange({
      stage: this.stage,
      avatarQuality: q,
      buckets: bucketFill,
      keptCount: this.collectAllFrames().length,
      isCollecting: collecting && this.consentGranted,
      isBaking: this.isBaking,
      neutralSec: Number(this.neutralAccumSec.toFixed(1)),
      lastQualityChangeMs: this.lastQualityChangeMs,
      activeProfileName: this.activeName || this.inputs.getPatientName().trim(),
      wearingGlasses: this.wearingGlasses,
    });
  }

  private async tick(): Promise<void> {
    if (!this.consentGranted || typeof document === 'undefined' || document.hidden || this.inputs.isPausedByUi()) {
      this.emitState(false);
      return;
    }
    const vid = this.inputs.getVideo();
    const pts = this.inputs.getLandmarks();
    const asset = this.inputs.getAsset();
    if (!vid || vid.readyState < 2 || vid.videoWidth < 64 || !isFaceFullyVisible(pts) || !asset) {
      this.emitState(false);
      return;
    }

    const nowMs = performance.now();
    const dtSec = clamp((nowMs - (this.prevTickMs || nowMs)) / 1000, 0.1, 1.0);
    this.prevTickMs = nowMs;

    const pose = this.inputs.getPose();
    const yaw = pose?.mpYaw ?? 0;
    const pitch = pose?.mpPitch ?? 0;
    const bs = this.inputs.getBlendshapes() || {};
    const nose = pts[1] ?? { x: 0.5, y: 0.5, z: 0 };

    // Low motion-blur check
    const angSpeed = (Math.abs(yaw - this.prevYaw) + Math.abs(pitch - this.prevPitch)) / dtSec;
    const posSpeed = Math.hypot(nose.x - this.prevNoseX, nose.y - this.prevNoseY) / dtSec;
    this.prevYaw = yaw; this.prevPitch = pitch; this.prevNoseX = nose.x; this.prevNoseY = nose.y;
    const motionFactor = clamp(1 - angSpeed / 90 - posSpeed / 0.45, 0.15, 1.0);

    // Evaluate on downscaled 160 px copy (NEVER in Three.js render loop!)
    if (!this.evalCanvas) return;
    const ctx = this.evalCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;
    ctx.drawImage(vid, 0, 0, AUTO_EVAL_SIZE, AUTO_EVAL_SIZE);
    const img = ctx.getImageData(0, 0, AUTO_EVAL_SIZE, AUTO_EVAL_SIZE);
    const sharp = computeLaplacianVariance(img);

    // Exposure sanity + rough face-patch occlusion sanity (average luma inside central face)
    let sumL = 0, cnt = 0;
    const x0 = Math.max(0, Math.floor(Math.min(pts[234].x, pts[454].x) * AUTO_EVAL_SIZE));
    const x1 = Math.min(AUTO_EVAL_SIZE - 1, Math.ceil(Math.max(pts[234].x, pts[454].x) * AUTO_EVAL_SIZE));
    const y0 = Math.max(0, Math.floor(pts[10].y * AUTO_EVAL_SIZE));
    const y1 = Math.min(AUTO_EVAL_SIZE - 1, Math.ceil(pts[152].y * AUTO_EVAL_SIZE));
    for (let y = y0; y <= y1; y += 3) {
      for (let x = x0; x <= x1; x += 3) {
        const o = (y * AUTO_EVAL_SIZE + x) * 4;
        sumL += 0.299 * img.data[o] + 0.587 * img.data[o + 1] + 0.114 * img.data[o + 2];
        cnt++;
      }
    }
    const meanL = cnt > 0 ? sumL / cnt : 120;
    const exposureSanity = meanL < 38 || meanL > 236 ? 0.15 : meanL >= 70 && meanL <= 198 ? 1.0 : 0.65;
    const noHandOcclusion = posSpeed < 0.35 && meanL > 32 ? 1.0 : 0.2;
    const score = sharp * exposureSanity * noHandOcclusion * motionFactor;

    const calmNeutral = isCalmNeutralFrame(yaw, pitch, bs);
    if (calmNeutral && score >= 10) {
      this.neutralAccumSec += dtSec;
    }

    // Classify into yaw / pitch / opportunistic expression bucket
    const bucketId = classifyBucket(yaw, pitch, bs);
    if (bucketId && score >= 11) {
      const capPerBucket = bucketId === 'yaw_0' ? 4 : bucketId.startsWith('yaw_') ? 3 : 2;
      const list = this.buckets.get(bucketId) ?? [];
      const worstIdx = list.reduce((wi, e, i) => (e.score < list[wi].score ? i : wi), 0);
      const totalKept = this.collectAllFrames().length;
      const shouldInsert =
        (list.length < capPerBucket && totalKept < AUTO_MAX_KEPT_FRAMES) ||
        (list.length > 0 && score > list[worstIdx].score * AUTO_REPLACE_IMPROVEMENT_RATIO);

      if (shouldInsert) {
        const cap = captureFaceCropCanvas(vid, pts, 384);
        if (cap) {
          const entry: ScoredBucketFrame = {
            score,
            frame: {
              poseId: bucketId,
              landmarks: pts.map((p) => ({ x: p.x, y: p.y, z: p.z })),
              blendshapes: { ...bs },
              matrix: pose?.facialMatrix ? new Float32Array(pose.facialMatrix) : new Float32Array(16),
              yaw, pitch, sharpness: sharp, videoAspect: this.inputs.getAspect() || 16 / 9,
              cropBox: cap.cropBox, cropCanvas: cap.canvas,
            },
          };
          if (list.length >= capPerBucket) {
            list[worstIdx].frame.cropCanvas.width = 0;
            list[worstIdx].frame.cropCanvas.height = 0;
            list[worstIdx] = entry;
          } else {
            list.push(entry);
          }
          list.sort((a, b) => b.score - a.score);
          this.buckets.set(bucketId, list);
          this.dirtyForBake = true;
        }
      }
    }

    // Identity match on first calm frontal frame if "Bemor ismi" is empty
    const explicitName = this.inputs.getPatientName().trim();
    if (!this.identityResolved && !explicitName && this.buckets.get('yaw_0')?.length) {
      this.identityResolved = true;
      const nf = this.buckets.get('yaw_0')![0].frame;
      const desc = await computeLocalFaceDescriptor(nf.cropCanvas, nf.landmarks, nf.videoAspect);
      if (desc) {
        const matched = await findMatchingAvatarByDescriptor(desc, DESCRIPTOR_MATCH_THRESHOLD);
        if (matched) {
          this.activeProfile = matched;
          this.activeName = matched.name;
          this.stage = matched.atlasPng ? 2 : 1;
          this.inputs.onProfileUpdate(matched, true);
          this.emitState(true);
          return;
        }
      }
      this.activeName = buildGuestAvatarName();
    }

    // Stage 1 -> Stage 2 background shape + Web Worker texture bake (throttled >= 10 s, never blocks render!)
    const readyForPersonal = this.neutralAccumSec >= AUTO_NEUTRAL_HOLD_SEC || this.stage >= 1;
    const dueForBake = this.lastBakeMs === 0 || nowMs - this.lastBakeMs >= AUTO_REBAKE_MIN_INTERVAL_MS;
    if (readyForPersonal && this.dirtyForBake && dueForBake && !this.isBaking) {
      const frames = this.collectAllFrames();
      if (frames.length > 0) {
        this.dirtyForBake = false;
        this.isBaking = true;
        this.lastBakeMs = nowMs;
        this.emitState(true);
        try {
          const hairRes = this.activeProfile?.hair?.hairAtlasPng
            ? { hair: this.activeProfile.hair, segMasks: [] as Array<null> }
            : await analyzeHairFromEnrollment(frames, asset);
          const userMasks = frames.slice(0, 6).map((f, i) => buildUserFaceSilhouetteMask(f, hairRes.segMasks[i] ?? null));
          const shape = this.stage >= 1 && this.activeProfile?.shape?.silhouetteIoU
            ? this.activeProfile.shape
            : await computePersonalShapeSpec(asset, frames, userMasks);
          const baseline = computeNeutralBaseline(frames);
          const { irisHex, teethHex } = sampleIrisAndTeethColors(frames);
          const atlasSize = this.inputs.getLowQualityTier() ? AVATAR_ATLAS_SIZE_LOW : AVATAR_ATLAS_SIZE_HIGH;
          const atlasRes = await bakePersonalAvatarAtlas(asset, frames, atlasSize, this.wearingGlasses);
          const hair = hairRes.hair;
          const neutralF = this.buckets.get('yaw_0')?.[0]?.frame ?? frames[0];
          const descriptor = this.activeProfile?.descriptor ?? await computeLocalFaceDescriptor(neutralF.cropCanvas, neutralF.landmarks, neutralF.videoAspect) ?? undefined;
          const targetName = explicitName || this.activeName || buildGuestAvatarName();
          this.activeName = targetName;
          const qualityScore = computeTrueAvatarQuality({
            reprojectionL1: atlasRes.reprojectionL1,
            reprojectionSsim: atlasRes.reprojectionSsim,
            coverageFrac: this.computeCoverageFrac(),
            silhouetteIoU: shape.silhouetteIoU ?? 0.82,
          });
          const profile: AvatarProfile = {
            version: AVATAR_PROFILE_VERSION,
            name: targetName,
            createdAt: this.activeProfile?.createdAt ?? Date.now(),
            updatedAt: Date.now(),
            wearingGlasses: this.wearingGlasses,
            avatarQuality: qualityScore,
            reprojectionL1: atlasRes.reprojectionL1,
            reprojectionSsim: atlasRes.reprojectionSsim,
            atlasWarning: atlasRes.atlasWarning,
            descriptor,
            neutralBlendshapes: baseline.neutralBlendshapes,
            neutralPoseOffset: baseline.neutralPoseOffset,
            shape,
            atlasPng: atlasRes.atlasPng,
            atlasSize: atlasRes.atlasSize,
            colors: { skinLab: atlasRes.skinLab, skinSrgb: atlasRes.skinSrgb, lipSrgb: atlasRes.lipSrgb, browSrgb: atlasRes.browSrgb, irisHex, teethHex, hairHex: hair.colorHex },
            hair,
            calibration: buildCalibrationData(frames),
          };
          const gate = evaluateAvatarSafetyNet(profile, 0);
          profile.safetyNetFallback = !gate.pass;
          avatarDebugStore.setQualityMetrics({
            reprojectionL1: atlasRes.reprojectionL1,
            reprojectionSsim: atlasRes.reprojectionSsim,
            silhouetteIoU: shape.silhouetteIoU ?? 0,
            silhouetteIoUFrontal: shape.silhouetteIoUFrontal ?? 0,
            silhouetteIoUYaw30: shape.silhouetteIoUYaw30 ?? 0,
            qualityScore,
            safetyNetFallback: !gate.pass,
            safetyNetReason: gate.reason,
            atlasWarning: atlasRes.atlasWarning,
          });
          this.activeProfile = profile;
          this.stage = 2;
          await saveAvatarProfile(profile);
          this.inputs.onProfileUpdate(profile, false);
        } catch (err) {
          console.warn('[PassiveAvatarBuilder] Background bake skipped:', err);
        } finally {
          this.isBaking = false;
        }
      }
    }
    this.emitState(true);
  }
}
