'use client';

import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { CheckCircle2, ShieldAlert, X, XCircle } from 'lucide-react';
import type { LoadedArkitHeadAsset } from '@/lib/face3d/arkitHeadModule';
import type { UnifiedHeadPoseRefData } from '@/lib/hybridFaceTracker';
import { MIRROR_PREVIEW, expectedViewerSideSignForSubjectChannel, parseMediaPipeFacialMatrix } from '@/lib/avatar/coords';
import type { Point3D } from '@/types/diagnostic';

interface AvatarLrSelfCheckProps {
  open: boolean;
  isDark: boolean;
  assetRef: React.MutableRefObject<LoadedArkitHeadAsset | null>;
  liveLandmarksRef: React.MutableRefObject<Point3D[]>;
  liveBlendshapesRef?: React.MutableRefObject<Record<string, number>>;
  liveUnifiedPoseRef?: React.MutableRefObject<UnifiedHeadPoseRefData>;
  onClose: () => void;
}

type CheckStatus = 'pending' | 'pass' | 'fail';

interface CheckItem {
  id: 'right_eye' | 'turn_right' | 'side_smile';
  promptUz: string;
  status: CheckStatus;
  detail: string;
}

const INITIAL_ITEMS: CheckItem[] = [
  { id: 'right_eye', promptUz: "1) O'ng ko'zingizni yuming (chap ochiq qolsin)", status: 'pending', detail: 'Kutilmoqda...' },
  { id: 'turn_right', promptUz: "2) Boshingizni o'ngga buring (~20°)", status: 'pending', detail: 'Kutilmoqda...' },
  { id: 'side_smile', promptUz: '3) Faqat bir tomondan tabassum qiling', status: 'pending', detail: 'Kutilmoqda...' },
];

export default function AvatarLrSelfCheck({
  open,
  isDark,
  assetRef,
  liveLandmarksRef,
  liveBlendshapesRef,
  liveUnifiedPoseRef,
  onClose,
}: AvatarLrSelfCheckProps) {
  const [items, setItems] = useState<CheckItem[]>(INITIAL_ITEMS);
  const [stepIdx, setStepIdx] = useState(0);
  const [remainingSec, setRemainingSec] = useState(10);
  const startMsRef = useRef(0);
  const eulerTmp = useRef(new THREE.Euler(0, 0, 0, 'YXZ'));

  useEffect(() => {
    if (!open) return;
    setItems(INITIAL_ITEMS.map((it) => ({ ...it })));
    setStepIdx(0);
    setRemainingSec(10);
    startMsRef.current = performance.now();

    const id = window.setInterval(() => {
      const elapsedSec = (performance.now() - startMsRef.current) / 1000;
      setRemainingSec(Math.max(0, Math.ceil(10 - elapsedSec)));

      const asset = assetRef.current;
      const bs = liveBlendshapesRef?.current || {};
      const poseRaw = liveUnifiedPoseRef?.current;
      const pts = liveLandmarksRef.current || [];
      const subjPose = parseMediaPipeFacialMatrix(poseRaw?.facialMatrix, pts);

      setItems((prev) => {
        const next = prev.map((it) => ({ ...it }));
        // Check 1: Subject right eye blink -> avatar screen-right eyelid (+X when MIRROR_PREVIEW=true)
        if (next[0].status === 'pending') {
          const bR = bs.eyeBlinkRight ?? 0;
          const bL = bs.eyeBlinkLeft ?? 0;
          if (bR > 0.42 && bL < 0.35 && asset) {
            const head = asset.morphMeshes[0];
            const dict = head?.mesh.morphTargetDictionary || {};
            const inf = head?.mesh.morphTargetInfluences || [];
            const rightEyeScreenSign = expectedViewerSideSignForSubjectChannel('eyeBlinkRight', MIRROR_PREVIEW);
            const targetName = asset.geometryMirroredForPreview ? 'eyeBlink_R' : 'eyeBlink_L';
            const idx = dict[targetName] ?? dict.eyeBlinkRight ?? -1;
            const avatarInf = idx >= 0 ? inf[idx] : 0;
            const ok = avatarInf > 0.25 && rightEyeScreenSign === (MIRROR_PREVIEW ? 1 : -1);
            next[0].status = ok ? 'pass' : 'fail';
            next[0].detail = ok
              ? `Avatar o'ng ko'zi yopildi (${(avatarInf * 100).toFixed(0)}%)`
              : `Noto'g'ri tomon (inf=${avatarInf.toFixed(2)})`;
            setStepIdx((s) => Math.max(s, 1));
          }
        }

        // Check 2: Subject turns right (subjPose.yawDeg < -14) -> mirrored avatar turns screen-right (ry > +0.16)
        if (next[1].status === 'pending' && Math.abs(subjPose.yawDeg) > 13 && asset) {
          if (subjPose.yawDeg < -13) {
            eulerTmp.current.setFromQuaternion(asset.normalizedRoot.quaternion, 'YXZ');
            const viewerYawDeg = THREE.MathUtils.radToDeg(eulerTmp.current.y);
            const ok = MIRROR_PREVIEW ? viewerYawDeg > 9 : viewerYawDeg < -9;
            next[1].status = ok ? 'pass' : 'fail';
            next[1].detail = ok
              ? `Subj ${subjPose.yawDeg.toFixed(0)}° → Avatar ${viewerYawDeg.toFixed(0)}° ✓`
              : `Teskari burilish: Subj ${subjPose.yawDeg.toFixed(0)}°, Avatar ${viewerYawDeg.toFixed(0)}°`;
            setStepIdx((s) => Math.max(s, 2));
          }
        }

        // Check 3: Unilateral smile -> avatar corner on matching screen side lifts
        if (next[2].status === 'pending' && asset) {
          const sR = bs.mouthSmileRight ?? 0;
          const sL = bs.mouthSmileLeft ?? 0;
          if (Math.abs(sR - sL) > 0.20 && Math.max(sR, sL) > 0.32) {
            const head = asset.morphMeshes[0];
            const dict = head?.mesh.morphTargetDictionary || {};
            const inf = head?.mesh.morphTargetInfluences || [];
            const isSubjRight = sR > sL;
            const tRight = dict[asset.geometryMirroredForPreview ? 'mouthSmile_R' : 'mouthSmile_L'] ?? -1;
            const tLeft = dict[asset.geometryMirroredForPreview ? 'mouthSmile_L' : 'mouthSmile_R'] ?? -1;
            const infR = tRight >= 0 ? inf[tRight] : 0;
            const infL = tLeft >= 0 ? inf[tLeft] : 0;
            const ok = isSubjRight ? infR > infL : infL > infR;
            next[2].status = ok ? 'pass' : 'fail';
            next[2].detail = ok
              ? `${isSubjRight ? "O'ng" : 'Chap'} tomon mos tushdi ✓`
              : `Tabassum tomoni teskari!`;
          }
        }

        return next;
      });
    }, 150);

    return () => window.clearInterval(id);
  }, [assetRef, liveBlendshapesRef, liveLandmarksRef, liveUnifiedPoseRef, open]);

  if (!open) return null;
  const allPassed = items.every((it) => it.status === 'pass');
  const anyFailed = items.some((it) => it.status === 'fail');

  return (
    <div
      role="dialog"
      aria-label="L/R tekshiruv"
      className={`pointer-events-auto absolute right-3 top-3 z-30 w-72 rounded-xl border p-3 text-xs shadow-2xl backdrop-blur-md ${
        isDark ? 'border-cyan-500/60 bg-slate-950/94 text-slate-100' : 'border-sky-600 bg-white/96 text-slate-900'
      }`}
    >
      <div className="mb-2 flex items-center justify-between border-b border-slate-700/60 pb-1.5">
        <span className="font-extrabold text-cyan-400">L/R tekshiruv ({remainingSec}s)</span>
        <button type="button" onClick={onClose} aria-label="Yopish" className="rounded p-0.5 opacity-75 hover:opacity-100">
          <X className="h-3.5 w-3.5" />
        </button>
      </div>
      <div className="space-y-2">
        {items.map((it, idx) => (
          <div
            key={it.id}
            className={`rounded-lg border p-2 ${
              it.status === 'pass'
                ? 'border-emerald-500/60 bg-emerald-500/10'
                : it.status === 'fail'
                ? 'border-rose-500/60 bg-rose-500/10'
                : idx === stepIdx
                ? 'border-cyan-500/60 bg-cyan-500/10'
                : 'border-slate-700/50 bg-slate-900/40'
            }`}
          >
            <div className="flex items-start justify-between gap-1.5 font-bold">
              <span>{it.promptUz}</span>
              {it.status === 'pass' ? (
                <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
              ) : it.status === 'fail' ? (
                <XCircle className="h-4 w-4 shrink-0 text-rose-400" />
              ) : (
                <ShieldAlert className="h-4 w-4 shrink-0 text-amber-400" />
              )}
            </div>
            <div className="mt-0.5 font-mono text-[10px] opacity-80">{it.detail}</div>
          </div>
        ))}
      </div>
      <div className="mt-2 flex items-center justify-between pt-1 text-[11px] font-extrabold">
        <span className={allPassed ? 'text-emerald-400' : anyFailed ? 'text-rose-400' : 'text-slate-400'}>
          {allPassed ? "Barcha 3 tekshiruv o'tdi ✓" : anyFailed ? "Xatolik aniqlandi!" : 'Ko‘rsatmalarni bajaring'}
        </span>
        <button type="button" onClick={onClose} className="rounded bg-slate-800 px-2 py-0.5 text-[10px] text-slate-200 hover:bg-slate-700">
          Yopish
        </button>
      </div>
    </div>
  );
}
