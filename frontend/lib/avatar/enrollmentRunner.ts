'use client';

import type { Point3D } from '@/types/diagnostic';
import type { UnifiedHeadPoseRefData } from '@/lib/hybridFaceTracker';
import type { LoadedArkitHeadAsset } from '@/lib/face3d/arkitHeadModule';
import {
  ENROLLMENT_STEPS,
  MAX_ENROLLMENT_FRAMES,
  MIN_SHARPNESS_VARIANCE,
  buildCalibrationData,
  captureFaceCropCanvas,
  computeLaplacianVariance,
  disposeEnrollmentFrames,
  isFaceFullyVisible,
  isHandOccludingFace,
  type KeptEnrollmentFrame,
} from '@/lib/avatar/enrollment';
import { computeNeutralBaseline, computePersonalShapeSpec } from '@/lib/avatar/shapeFit';
import { sampleIrisAndTeethColors } from '@/lib/avatar/avatarUtils';
import { AVATAR_ATLAS_SIZE_HIGH, AVATAR_ATLAS_SIZE_LOW, bakePersonalAvatarAtlas } from '@/lib/avatar/textureBake';
import { analyzeHairFromEnrollment } from '@/lib/avatar/hair';
import { computeLocalFaceDescriptor } from '@/lib/avatar/identity';
import { buildUserFaceSilhouetteMask } from '@/lib/avatar/silhouetteIoU';
import {
  AVATAR_PROFILE_VERSION,
  computeTrueAvatarQuality,
  evaluateAvatarSafetyNet,
  saveAvatarProfile,
  type AvatarProfile,
} from '@/lib/avatar/profileStore';
import { avatarDebugStore } from '@/lib/avatar/avatarDebug';

export interface EnrollmentRunnerCallbacks {
  onStep: (stepIdx: number) => void;
  onProgress: (pct: number) => void;
  onKeptCount: (count: number) => void;
  onHint: (hint: string) => void;
  onProcStage: (stage: string) => void;
}

export async function finalizeEnrollmentFrames(params: {
  frames: KeptEnrollmentFrame[];
  patientName: string;
  wearingGlasses: boolean;
  lowQualityTier: boolean;
  asset: LoadedArkitHeadAsset;
  onProcStage: (stage: string) => void;
}): Promise<AvatarProfile | null> {
  const { frames, patientName, wearingGlasses, lowQualityTier, asset, onProcStage } = params;
  if (!asset || frames.length === 0) return null;
  try {
    onProcStage('Soch va siluet segmentatsiyasi...');
    const { hair, segMasks } = await analyzeHairFromEnrollment(frames, asset);
    const userMasks = frames.slice(0, 6).map((f, i) => buildUserFaceSilhouetteMask(f, segMasks[i] ?? null));
    onProcStage('Shakl va siluet IoU hisoblanmoqda...');
    const shape = await computePersonalShapeSpec(asset, frames, userMasks);
    const baseline = computeNeutralBaseline(frames);
    const { irisHex, teethHex } = sampleIrisAndTeethColors(frames);
    onProcStage('Yuz teksturasi pishirilmoqda...');
    const atlasRes = await bakePersonalAvatarAtlas(
      asset,
      frames,
      lowQualityTier ? AVATAR_ATLAS_SIZE_LOW : AVATAR_ATLAS_SIZE_HIGH,
      wearingGlasses
    );
    const calibration = buildCalibrationData(frames);
    const neutralF = frames.find((f) => f.poseId === 'neutral' || f.poseId === 'yaw_0') ?? frames[0];
    const descriptor =
      (await computeLocalFaceDescriptor(neutralF.cropCanvas, neutralF.landmarks, neutralF.videoAspect)) ?? undefined;

    const qualityScore = computeTrueAvatarQuality({
      reprojectionL1: atlasRes.reprojectionL1,
      reprojectionSsim: atlasRes.reprojectionSsim,
      coverageFrac: Math.min(1, frames.length / 10),
      silhouetteIoU: shape.silhouetteIoU ?? 0.85,
    });

    const profile: AvatarProfile = {
      version: AVATAR_PROFILE_VERSION,
      name: patientName.trim() || 'Bemor',
      createdAt: Date.now(),
      updatedAt: Date.now(),
      glassesWarningSkipped: wearingGlasses,
      wearingGlasses,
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
      colors: {
        skinLab: atlasRes.skinLab,
        skinSrgb: atlasRes.skinSrgb,
        lipSrgb: atlasRes.lipSrgb,
        browSrgb: atlasRes.browSrgb,
        irisHex,
        teethHex,
        hairHex: hair.colorHex,
      },
      hair,
      calibration,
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
    await saveAvatarProfile(profile);
    return profile;
  } finally {
    disposeEnrollmentFrames(frames);
  }
}

export async function runGuidedAvatarEnrollment(params: {
  patientName: string;
  skippedGlasses: boolean;
  lowQualityTier: boolean;
  shouldAbort: () => boolean;
  getVideo: () => HTMLVideoElement | null;
  getLandmarks: () => Point3D[];
  getBlendshapes: () => Record<string, number>;
  getAspect: () => number;
  getPose: () => UnifiedHeadPoseRefData | undefined;
  getAsset: () => LoadedArkitHeadAsset | null;
  cb: EnrollmentRunnerCallbacks;
}): Promise<AvatarProfile | null> {
  const { patientName, skippedGlasses, lowQualityTier, shouldAbort, getVideo, getLandmarks, getBlendshapes, getAspect, getPose, getAsset, cb } = params;
  const frames: KeptEnrollmentFrame[] = [];
  let handLm: any = null;
  const scratch = document.createElement('canvas');
  scratch.width = 64; scratch.height = 64;

  try {
    // Load HandLandmarker ONLY during enrollment for occlusion filtering, disposed right after!
    try {
      const { FilesetResolver, HandLandmarker } = await import('@mediapipe/tasks-vision');
      const res = await FilesetResolver.forVisionTasks('/wasm').catch(() =>
        FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm')
      );
      handLm = await HandLandmarker.createFromOptions(res, {
        baseOptions: { modelAssetPath: '/models/hand_landmarker.task', delegate: 'CPU' },
        runningMode: 'VIDEO', numHands: 2, minHandDetectionConfidence: 0.35,
      });
    } catch { handLm = null; }

    const totalSec = ENROLLMENT_STEPS.reduce((a, s) => a + s.durationSec, 0);
    let elapsedTotal = 0;

    for (let si = 0; si < ENROLLMENT_STEPS.length; si++) {
      if (shouldAbort()) return null;
      const step = ENROLLMENT_STEPS[si];
      cb.onStep(si);
      const stepStart = performance.now();
      const bucketBest = new Map<string, KeptEnrollmentFrame>();

      while (!shouldAbort() && (performance.now() - stepStart) / 1000 < step.durationSec) {
        cb.onProgress(Math.min(100, ((elapsedTotal + (performance.now() - stepStart) / 1000) / totalSec) * 100));
        const vid = getVideo();
        const pts = getLandmarks();
        if (vid && vid.readyState >= 2 && isFaceFullyVisible(pts)) {
          let handOcc = false;
          if (handLm) {
            try { handOcc = isHandOccludingFace(pts, handLm.detectForVideo(vid, Math.round(performance.now()))?.landmarks || []); } catch {}
          }
          if (handOcc) {
            cb.onHint("Qo'lingizni yuzdan oling");
          } else {
            const pose = getPose();
            const yaw = pose?.mpYaw ?? 0, pitch = pose?.mpPitch ?? 0;
            const sctx = scratch.getContext('2d', { willReadFrequently: true });
            let sharp = 40;
            if (sctx) { sctx.drawImage(vid, 0, 0, 64, 64); sharp = computeLaplacianVariance(sctx.getImageData(0, 0, 64, 64)); }
            const yawOk = (step.minYaw === undefined || yaw >= step.minYaw) && (step.maxYaw === undefined || yaw <= step.maxYaw);
            const pitchOk = (step.minPitch === undefined || pitch >= step.minPitch) && (step.maxPitch === undefined || pitch <= step.maxPitch);
            cb.onHint(sharp < MIN_SHARPNESS_VARIANCE ? 'Tasvir biroz xira' : !yawOk || !pitchOk ? step.promptUz : 'Yaxshi kadr olindi');
            if (sharp >= MIN_SHARPNESS_VARIANCE && frames.length + bucketBest.size < MAX_ENROLLMENT_FRAMES + 4) {
              const bKey = `${Math.round(yaw / 12)}_${Math.round(pitch / 12)}`;
              const prev = bucketBest.get(bKey);
              if ((!prev || sharp > prev.sharpness) && (bucketBest.size < step.maxKeep || prev)) {
                const cap = captureFaceCropCanvas(vid, pts);
                if (cap) {
                  if (prev) { prev.cropCanvas.width = 0; prev.cropCanvas.height = 0; }
                  bucketBest.set(bKey, {
                    poseId: step.id, landmarks: pts.map((p) => ({ x: p.x, y: p.y, z: p.z })),
                    blendshapes: { ...getBlendshapes() },
                    matrix: pose?.facialMatrix ? new Float32Array(pose.facialMatrix) : new Float32Array(16),
                    yaw, pitch, sharpness: sharp, videoAspect: getAspect() || 16 / 9,
                    cropBox: cap.cropBox, cropCanvas: cap.canvas,
                  });
                }
              }
            }
          }
        }
        await new Promise((r) => window.setTimeout(r, 140));
      }
      bucketBest.forEach((fr) => { if (frames.length < MAX_ENROLLMENT_FRAMES) frames.push(fr); });
      cb.onKeptCount(frames.length);
      elapsedTotal += step.durationSec;
    }

    try { handLm?.close?.(); } catch {}
    handLm = null;
    if (shouldAbort()) return null;

    const asset = getAsset();
    if (!asset || frames.length === 0) return null;

    return finalizeEnrollmentFrames({
      frames,
      patientName,
      wearingGlasses: skippedGlasses,
      lowQualityTier,
      asset,
      onProcStage: cb.onProcStage,
    });
  } finally {
    try { handLm?.close?.(); } catch {}
    disposeEnrollmentFrames(frames);
  }
}
