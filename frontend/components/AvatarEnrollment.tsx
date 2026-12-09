'use client';

import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  ChevronRight,
  Glasses,
  Pause,
  Play,
  RotateCcw,
  ShieldCheck,
  SkipForward,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import type { Point3D } from '@/types/diagnostic';
import type { UnifiedHeadPoseRefData } from '@/lib/hybridFaceTracker';
import type { LoadedArkitHeadAsset } from '@/lib/face3d/arkitHeadModule';
import {
  captureFaceCropCanvas,
  computeLaplacianVariance,
  disposeEnrollmentFrames,
  ENROLLMENT_STEPS,
  isFaceFullyVisible,
  MAX_ENROLLMENT_FRAMES,
  MIN_SHARPNESS_VARIANCE,
  type KeptEnrollmentFrame,
} from '@/lib/avatar/enrollment';
import { finalizeEnrollmentFrames } from '@/lib/avatar/enrollmentRunner';
import type { AvatarProfile } from '@/lib/avatar/profileStore';
import {
  evaluateLiveCheckChips,
  GUIDED_MIN_ONSCREEN_SEC,
  GUIDED_POSE_HOLD_SEC,
  GUIDED_SUCCESS_FLASH_MS,
  isEnrollmentPoseSatisfied,
  prefersReducedMotion,
  speakGuidedPrompt,
  stopGuidedSpeech,
  type LiveCheckChip,
} from '@/lib/guidedPromptHelper';

interface AvatarEnrollmentProps {
  open: boolean;
  isDark: boolean;
  patientName: string;
  lowQualityTier: boolean;
  liveVideoElementRef?: React.MutableRefObject<HTMLVideoElement | null>;
  liveLandmarksRef: React.MutableRefObject<Point3D[]>;
  liveBlendshapesRef?: React.MutableRefObject<Record<string, number>>;
  liveVideoAspectRef?: React.MutableRefObject<number>;
  liveUnifiedPoseRef?: React.MutableRefObject<UnifiedHeadPoseRefData>;
  arkitAssetRef: React.MutableRefObject<LoadedArkitHeadAsset | null>;
  onClose: () => void;
  onComplete: (profile: AvatarProfile) => void;
}

export default function AvatarEnrollment({
  open,
  isDark,
  patientName,
  lowQualityTier,
  liveVideoElementRef,
  liveLandmarksRef,
  liveBlendshapesRef,
  liveVideoAspectRef,
  liveUnifiedPoseRef,
  arkitAssetRef,
  onClose,
  onComplete,
}: AvatarEnrollmentProps) {
  const [phase, setPhase] = useState<'glasses' | 'capturing' | 'processing' | 'done'>('glasses');
  const [wearingGlasses, setWearingGlasses] = useState(false);
  const [stepIdx, setStepIdx] = useState(0);
  const [holdPct, setHoldPct] = useState(0);
  const [keptCount, setKeptCount] = useState(0);
  const [isPaused, setIsPaused] = useState(false);
  const [faceLost, setFaceLost] = useState(false);
  const [successFlash, setSuccessFlash] = useState(false);
  const [voiceOn, setVoiceOn] = useState(false); // Default OFF
  const [procStage, setProcStage] = useState('');
  const [errorMsg, setErrorMsg] = useState('');
  const [chips, setChips] = useState<LiveCheckChip[]>([]);

  const previewCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const scratchCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const keptFramesRef = useRef<KeptEnrollmentFrame[]>([]);
  const stepFramesRef = useRef<KeptEnrollmentFrame[]>([]);
  const stepStartMsRef = useRef(0);
  const holdAccumMsRef = useRef(0);
  const prevTickMsRef = useRef(0);
  const prevNoseRef = useRef<{ x: number; y: number }>({ x: 0.5, y: 0.5 });
  const advancingRef = useRef(false);
  const isPausedRef = useRef(false);
  isPausedRef.current = isPaused;
  const voiceOnRef = useRef(false);
  voiceOnRef.current = voiceOn;

  const cleanupAll = useCallback(() => {
    stopGuidedSpeech();
    disposeEnrollmentFrames(keptFramesRef.current);
    disposeEnrollmentFrames(stepFramesRef.current);
    keptFramesRef.current = [];
    stepFramesRef.current = [];
    advancingRef.current = false;
  }, []);

  useEffect(() => {
    if (!open) {
      cleanupAll();
      setPhase('glasses');
      setStepIdx(0);
      setHoldPct(0);
      setKeptCount(0);
      setIsPaused(false);
      setFaceLost(false);
      setSuccessFlash(false);
      setErrorMsg('');
    }
    return () => cleanupAll();
  }, [cleanupAll, open]);

  const finishEnrollment = useCallback(async () => {
    stopGuidedSpeech();
    setPhase('processing');
    const asset = arkitAssetRef.current;
    const frames = [...keptFramesRef.current];
    keptFramesRef.current = [];
    if (!asset || frames.length === 0) {
      disposeEnrollmentFrames(frames);
      setErrorMsg("Kamida bitta aniq yuz kadri kerak.");
      setPhase('glasses');
      return;
    }
    const profile = await finalizeEnrollmentFrames({
      frames,
      patientName,
      wearingGlasses,
      lowQualityTier,
      asset,
      onProcStage: setProcStage,
    });
    if (profile) {
      setPhase('done');
      onComplete(profile);
    } else {
      setErrorMsg("Avatarni saqlab bo'lmadi.");
      setPhase('glasses');
    }
  }, [arkitAssetRef, lowQualityTier, onComplete, patientName, wearingGlasses]);

  const moveToStep = useCallback(
    (nextIdx: number, commitCurrent: boolean) => {
      if (commitCurrent) {
        const curStep = ENROLLMENT_STEPS[stepIdx];
        const sorted = [...stepFramesRef.current].sort((a, b) => b.sharpness - a.sharpness);
        const keep = sorted.slice(0, curStep?.maxKeep ?? 3);
        const drop = sorted.slice(keep.length);
        disposeEnrollmentFrames(drop);
        for (const f of keep) {
          if (keptFramesRef.current.length < MAX_ENROLLMENT_FRAMES) keptFramesRef.current.push(f);
          else { f.cropCanvas.width = 0; f.cropCanvas.height = 0; }
        }
        stepFramesRef.current = [];
        setKeptCount(keptFramesRef.current.length);
      } else {
        disposeEnrollmentFrames(stepFramesRef.current);
        stepFramesRef.current = [];
      }

      if (nextIdx >= ENROLLMENT_STEPS.length) {
        void finishEnrollment();
        return;
      }
      advancingRef.current = false;
      setSuccessFlash(false);
      setStepIdx(nextIdx);
      setHoldPct(0);
      stepStartMsRef.current = performance.now();
      holdAccumMsRef.current = 0;
      speakGuidedPrompt(ENROLLMENT_STEPS[nextIdx].promptUz, 'uz', voiceOnRef.current);
    },
    [finishEnrollment, stepIdx]
  );

  const handleStart = (glasses: boolean) => {
    cleanupAll();
    setWearingGlasses(glasses);
    setErrorMsg('');
    setIsPaused(false);
    setStepIdx(0);
    setHoldPct(0);
    setKeptCount(0);
    setPhase('capturing');
    stepStartMsRef.current = performance.now();
    holdAccumMsRef.current = 0;
    prevTickMsRef.current = performance.now();
    speakGuidedPrompt(ENROLLMENT_STEPS[0].promptUz, 'uz', voiceOnRef.current);
  };

  // Smooth mirrored camera preview loop (unobstructed) when modal is open
  useEffect(() => {
    if (!open || (phase !== 'capturing' && phase !== 'glasses')) return;
    let rafId = 0;
    let lastDraw = 0;
    const draw = (ts: number) => {
      rafId = requestAnimationFrame(draw);
      if (ts - lastDraw < 33) return;
      lastDraw = ts;
      const vid = liveVideoElementRef?.current;
      const c = previewCanvasRef.current;
      if (!vid || !c || vid.readyState < 2 || vid.videoWidth < 32) return;
      if (c.width !== 640 || c.height !== 360) {
        c.width = 640; c.height = 360;
      }
      const ctx = c.getContext('2d');
      if (!ctx) return;
      ctx.save();
      ctx.translate(c.width, 0);
      ctx.scale(-1, 1);
      ctx.drawImage(vid, 0, 0, c.width, c.height);
      ctx.restore();
    };
    rafId = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(rafId);
  }, [liveVideoElementRef, open, phase]);

  // Condition-gated step evaluation loop (~10 Hz, NEVER advances on timer alone!)
  useEffect(() => {
    if (!open || phase !== 'capturing') return;
    if (!scratchCanvasRef.current) {
      scratchCanvasRef.current = document.createElement('canvas');
      scratchCanvasRef.current.width = 64;
      scratchCanvasRef.current.height = 64;
    }

    const id = window.setInterval(() => {
      const now = performance.now();
      const dtMs = Math.min(250, Math.max(40, now - (prevTickMsRef.current || now)));
      prevTickMsRef.current = now;

      if (isPausedRef.current || advancingRef.current) return;

      const vid = liveVideoElementRef?.current ?? null;
      const pts = liveLandmarksRef.current || [];
      const faceOk = Boolean(vid && vid.readyState >= 2 && isFaceFullyVisible(pts));
      setFaceLost(!faceOk);

      const sctx = scratchCanvasRef.current?.getContext('2d', { willReadFrequently: true });
      let sharp = 0, meanLum = 120;
      if (vid && vid.readyState >= 2 && sctx) {
        sctx.drawImage(vid, 0, 0, 64, 64);
        const im = sctx.getImageData(0, 0, 64, 64);
        sharp = computeLaplacianVariance(im);
        let sum = 0;
        for (let i = 0; i < im.data.length; i += 16) {
          sum += 0.299 * im.data[i] + 0.587 * im.data[i + 1] + 0.114 * im.data[i + 2];
        }
        meanLum = sum / (im.data.length / 16);
      }

      const nose = pts[1] ?? { x: 0.5, y: 0.5, z: 0 };
      const moveSpeed = Math.hypot(nose.x - prevNoseRef.current.x, nose.y - prevNoseRef.current.y) / (dtMs / 1000);
      prevNoseRef.current = { x: nose.x, y: nose.y };
      const stillOk = moveSpeed < 0.22;

      const curStep = ENROLLMENT_STEPS[stepIdx];
      const allowTurn = curStep.id.startsWith('turn_');
      const liveChips = evaluateLiveCheckChips({
        faceDetected: faceOk,
        landmarks: pts,
        lightingOk: meanLum >= 50 && meanLum <= 238,
        meanLuminance: meanLum,
        isStill: stillOk,
        allowHeadTurn: allowTurn,
      });
      setChips(liveChips);

      if (!faceOk) return; // Auto-pause when face is lost!

      const pose = liveUnifiedPoseRef?.current;
      const yaw = pose?.mpYaw ?? 0;
      const pitch = pose?.mpPitch ?? 0;
      const bs = liveBlendshapesRef?.current || {};
      const condOk = isEnrollmentPoseSatisfied(curStep.id, yaw, pitch, bs, stillOk);

      if (condOk) {
        holdAccumMsRef.current = Math.min(GUIDED_POSE_HOLD_SEC * 1000, holdAccumMsRef.current + dtMs);
        if (vid && sharp >= MIN_SHARPNESS_VARIANCE && stepFramesRef.current.length < curStep.maxKeep + 2) {
          const cap = captureFaceCropCanvas(vid, pts, 384);
          if (cap) {
            stepFramesRef.current.push({
              poseId: curStep.id,
              landmarks: pts.map((p) => ({ x: p.x, y: p.y, z: p.z })),
              blendshapes: { ...bs },
              matrix: pose?.facialMatrix ? new Float32Array(pose.facialMatrix) : new Float32Array(16),
              yaw, pitch, sharpness: sharp,
              videoAspect: liveVideoAspectRef?.current || 16 / 9,
              cropBox: cap.cropBox,
              cropCanvas: cap.canvas,
            });
          }
        }
      } else {
        holdAccumMsRef.current = Math.max(0, holdAccumMsRef.current - dtMs * 0.45);
      }

      const pct = Math.min(100, Math.round((holdAccumMsRef.current / (GUIDED_POSE_HOLD_SEC * 1000)) * 100));
      setHoldPct(pct);

      const onScreenSec = (now - stepStartMsRef.current) / 1000;
      if (holdAccumMsRef.current >= GUIDED_POSE_HOLD_SEC * 1000 && onScreenSec >= GUIDED_MIN_ONSCREEN_SEC) {
        advancingRef.current = true;
        setSuccessFlash(true);
        const flashMs = prefersReducedMotion() ? 220 : GUIDED_SUCCESS_FLASH_MS;
        window.setTimeout(() => moveToStep(stepIdx + 1, true), flashMs);
      }
    }, 100);

    return () => window.clearInterval(id);
  }, [
    liveBlendshapesRef,
    liveLandmarksRef,
    liveUnifiedPoseRef,
    liveVideoAspectRef,
    liveVideoElementRef,
    moveToStep,
    open,
    phase,
    stepIdx,
  ]);

  if (!open) return null;
  const curStep = ENROLLMENT_STEPS[Math.min(stepIdx, ENROLLMENT_STEPS.length - 1)];
  const firstAmberReason = chips.find((c) => !c.ok && c.reason)?.reason;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-3 backdrop-blur-sm">
      <div
        className={`flex max-h-[94vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border shadow-2xl ${
          isDark ? 'border-slate-700 bg-slate-900 text-slate-100' : 'border-slate-300 bg-white text-slate-900'
        }`}
      >
        {/* Top bar */}
        <div className={`flex items-center justify-between border-b px-4 py-2.5 ${isDark ? 'border-slate-800' : 'border-slate-200'}`}>
          <div className="flex items-center gap-2">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/50 bg-emerald-600/15 px-2.5 py-0.5 text-xs font-bold text-emerald-500">
              <Camera className="h-3.5 w-3.5 motion-reduce:animate-none" /> kamera tahlili yoqilgan
            </span>
            {phase === 'capturing' && (
              <span className="rounded-md bg-slate-800 px-2 py-0.5 font-mono text-xs font-extrabold text-cyan-300">
                {stepIdx + 1} / {ENROLLMENT_STEPS.length}
              </span>
            )}
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => {
                const next = !voiceOn;
                setVoiceOn(next);
                if (!next) stopGuidedSpeech();
              }}
              aria-label="Ovozli yo'riqnoma"
              className={`flex items-center gap-1 rounded-lg border px-2 py-1 text-xs font-bold ${
                voiceOn
                  ? 'border-cyan-500 bg-cyan-500/20 text-cyan-300'
                  : isDark
                  ? 'border-slate-700 text-slate-400'
                  : 'border-slate-300 text-slate-600'
              }`}
            >
              {voiceOn ? <Volume2 className="h-3.5 w-3.5" /> : <VolumeX className="h-3.5 w-3.5" />}
              <span>{voiceOn ? 'Ovoz: ON' : 'Ovoz: OFF'}</span>
            </button>
            <button
              type="button"
              aria-label="Bekor qilish"
              onClick={() => { cleanupAll(); onClose(); }}
              className="rounded-lg p-1.5 opacity-80 hover:opacity-100"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Large mirrored unobstructed camera preview + face-guide oval (ZERO text over face!) */}
        {(phase === 'glasses' || phase === 'capturing') && (
          <div className="relative aspect-video w-full bg-slate-950">
            <canvas ref={previewCanvasRef} className="h-full w-full object-cover" />
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
              <div
                className={`h-[70%] w-[38%] rounded-[48%] border-2 border-dashed transition-colors motion-reduce:transition-none ${
                  successFlash
                    ? 'border-emerald-400 shadow-[0_0_24px_rgba(16,185,129,0.5)]'
                    : faceLost
                    ? 'border-amber-400'
                    : 'border-cyan-300/75'
                }`}
              />
            </div>
          </div>
        )}

        {/* Bottom instruction bar (STRICTLY below camera preview — NEVER over the face!) */}
        {phase === 'glasses' && (
          <div className="space-y-3 p-4 text-center">
            <div className="flex items-center justify-center gap-2 text-base font-extrabold">
              <Glasses className="h-5 w-5 text-cyan-500" />
              <span>Avatarni aniqlashtirish (lokal IndexedDB)</span>
            </div>
            <p className={`text-sm ${isDark ? 'text-slate-300' : 'text-slate-700'}`}>
              Ko&apos;zoynagingizni yechsangiz natija yanada aniq bo&apos;ladi. Har bir qadam faqat harakat bajarilganda yoki &laquo;Keyingisi&raquo; bosilganda o&apos;tadi.
            </p>
            {errorMsg && <p className="text-xs font-bold text-amber-500">{errorMsg}</p>}
            <div className="flex flex-wrap justify-center gap-2.5 pt-1">
              <button
                type="button"
                onClick={() => handleStart(false)}
                className="rounded-xl bg-cyan-600 px-5 py-2.5 text-sm font-extrabold text-white hover:bg-cyan-500"
              >
                Ko&apos;zoynaksiz boshlash
              </button>
              <button
                type="button"
                onClick={() => handleStart(true)}
                className="rounded-xl border border-amber-500/60 bg-amber-500/15 px-4 py-2.5 text-sm font-bold text-amber-400 hover:bg-amber-500/25"
              >
                Ko&apos;zoynak bilan (ko&apos;z sohasi yashiriladi)
              </button>
              <button
                type="button"
                onClick={() => { cleanupAll(); onClose(); }}
                className={`rounded-xl border px-4 py-2.5 text-sm font-bold ${isDark ? 'border-slate-700 text-slate-300' : 'border-slate-300 text-slate-700'}`}
              >
                Bekor qilish
              </button>
            </div>
          </div>
        )}

        {phase === 'capturing' && (
          <div className="space-y-3 p-4">
            {/* Step instruction + brief success flash or face-lost pause banner */}
            {faceLost ? (
              <div className="flex items-center gap-2.5 rounded-xl border-2 border-amber-500 bg-amber-950/90 px-4 py-3 text-amber-100">
                <AlertTriangle className="h-5 w-5 shrink-0 text-amber-400" />
                <div className="text-base font-extrabold">Yuz ko&apos;rinmayapti — qadam to&apos;xtatildi. Kameraga qarang.</div>
              </div>
            ) : successFlash ? (
              <div className="flex items-center gap-2.5 rounded-xl border-2 border-emerald-500 bg-emerald-950/90 px-4 py-3 text-emerald-100">
                <CheckCircle2 className="h-5 w-5 shrink-0 text-emerald-400" />
                <div className="text-base font-extrabold">Ajoyib! Keyingi qadamga o&apos;tilmoqda...</div>
              </div>
            ) : (
              <div className="flex items-center justify-between gap-3">
                <div className="text-lg font-extrabold leading-snug">
                  {curStep.promptUz}
                </div>
                <span className={`shrink-0 font-mono text-xs font-bold ${isDark ? 'text-slate-400' : 'text-slate-600'}`}>
                  Kadrlar: {keptCount}
                </span>
              </div>
            )}

            {/* Hold progress bar (fills over 1.0 s while pose satisfied) */}
            <div className="space-y-1">
              <div className="flex items-center justify-between text-xs font-bold">
                <span className={isDark ? 'text-slate-300' : 'text-slate-700'}>
                  {isPaused ? 'Pauzada' : holdPct > 0 ? "Holatni 1 soniya ushlab turing" : "Ko'rsatmani bajaring"}
                </span>
                <span className="font-mono text-cyan-500">{holdPct}%</span>
              </div>
              <div className={`h-2.5 w-full overflow-hidden rounded-full ${isDark ? 'bg-slate-800' : 'bg-slate-200'}`}>
                <div
                  className={`h-full rounded-full transition-all duration-100 motion-reduce:transition-none ${
                    successFlash ? 'bg-emerald-500' : 'bg-cyan-500'
                  }`}
                  style={{ width: `${successFlash ? 100 : holdPct}%` }}
                />
              </div>
            </div>

            {/* 4 WCAG AA live check chips + 1-line amber reason */}
            <div className="flex flex-wrap items-center gap-1.5">
              {chips.map((ch) => (
                <span
                  key={ch.id}
                  className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-1 text-xs font-bold ${
                    ch.ok
                      ? isDark
                        ? 'border-emerald-500/60 bg-emerald-950/80 text-emerald-200'
                        : 'border-emerald-700 bg-emerald-50 text-emerald-900'
                      : isDark
                      ? 'border-amber-500/70 bg-amber-950/80 text-amber-200'
                      : 'border-amber-700 bg-amber-50 text-amber-950'
                  }`}
                >
                  <span className={`h-2 w-2 rounded-full ${ch.ok ? 'bg-emerald-500' : 'bg-amber-500'}`} />
                  {ch.label}
                </span>
              ))}
            </div>
            {firstAmberReason && !faceLost && (
              <div className={`text-xs font-bold ${isDark ? 'text-amber-300' : 'text-amber-900'}`}>
                {firstAmberReason}
              </div>
            )}

            {/* Controls: Pauza, Qayta, O'tkazib yuborish, Keyingisi, Bekor qilish */}
            <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setIsPaused((p) => !p)}
                  className={`inline-flex items-center gap-1 rounded-lg border px-3 py-1.5 text-xs font-bold ${
                    isDark ? 'border-slate-700 bg-slate-800 text-slate-100 hover:bg-slate-700' : 'border-slate-300 bg-slate-100 text-slate-900 hover:bg-slate-200'
                  }`}
                >
                  {isPaused ? <Play className="h-3.5 w-3.5" /> : <Pause className="h-3.5 w-3.5" />}
                  <span>{isPaused ? 'Davom etish' : 'Pauza'}</span>
                </button>
                <button
                  type="button"
                  onClick={() => moveToStep(stepIdx, false)}
                  className={`inline-flex items-center gap-1 rounded-lg border px-3 py-1.5 text-xs font-bold ${
                    isDark ? 'border-slate-700 bg-slate-800 text-slate-100 hover:bg-slate-700' : 'border-slate-300 bg-slate-100 text-slate-900 hover:bg-slate-200'
                  }`}
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  <span>Qayta</span>
                </button>
                <button
                  type="button"
                  onClick={() => moveToStep(stepIdx + 1, false)}
                  className={`inline-flex items-center gap-1 rounded-lg border px-3 py-1.5 text-xs font-bold ${
                    isDark ? 'border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700' : 'border-slate-300 bg-slate-100 text-slate-800 hover:bg-slate-200'
                  }`}
                >
                  <SkipForward className="h-3.5 w-3.5" />
                  <span>O&apos;tkazib yuborish</span>
                </button>
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => moveToStep(stepIdx + 1, true)}
                  className="inline-flex items-center gap-1 rounded-lg bg-cyan-600 px-3.5 py-1.5 text-xs font-extrabold text-white hover:bg-cyan-500"
                >
                  <span>Keyingisi</span>
                  <ChevronRight className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => { cleanupAll(); onClose(); }}
                  className="rounded-lg border border-rose-500/50 bg-rose-500/15 px-3 py-1.5 text-xs font-bold text-rose-400 hover:bg-rose-500/25"
                >
                  Bekor qilish
                </button>
              </div>
            </div>
          </div>
        )}

        {phase === 'processing' && (
          <div className="space-y-2 p-8 text-center">
            <ShieldCheck className="mx-auto h-10 w-10 text-cyan-400" />
            <div className="text-base font-extrabold">{procStage}</div>
            <div className="text-xs opacity-75">Lokal Web Worker orqali hisoblanmoqda — internetga yuborilmaydi</div>
          </div>
        )}

        {phase === 'done' && (
          <div className="space-y-3 p-8 text-center">
            <CheckCircle2 className="mx-auto h-10 w-10 text-emerald-500" />
            <div className="text-base font-extrabold">Shaxsiy avatar lokal saqlandi!</div>
            <button type="button" onClick={onClose} className="rounded-xl bg-emerald-600 px-6 py-2 text-sm font-bold text-white hover:bg-emerald-500">
              Tayyor
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
