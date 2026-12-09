'use client';

import React, { useEffect, useRef, useState } from 'react';
import { Download, Eye, EyeOff, Sparkles, Trash2, X } from 'lucide-react';
import type { AutoBuilderSnapshot } from '@/lib/avatar/autoBuilder';

export const HINT_FLAT_QUALITY_MS = 20_000;
export const HINT_MIN_DISPLAY_MS = 4_000;
export const HINT_COOLDOWN_MS = 60_000;

interface AvatarProgressProps {
  isDark: boolean;
  consent: 'granted' | 'declined' | null;
  hasLiveFace: boolean;
  hasProfile: boolean;
  state: AutoBuilderSnapshot;
  onToggleGlasses: (wearing: boolean) => void;
  onOpenGuided: () => void;
  onExport: () => void;
  onDelete: () => void;
  onEnableConsent: () => void;
}

const YAW_SEGMENTS: ReadonlyArray<{ id: string; a0: number; a1: number; label: string }> = [
  { id: 'yaw_-45', a0: 185, a1: 206, label: '-45°' },
  { id: 'yaw_-30', a0: 210, a1: 231, label: '-30°' },
  { id: 'yaw_-15', a0: 235, a1: 256, label: '-15°' },
  { id: 'yaw_0', a0: 260, a1: 280, label: '0°' },
  { id: 'yaw_15', a0: 284, a1: 305, label: '+15°' },
  { id: 'yaw_30', a0: 309, a1: 330, label: '+30°' },
  { id: 'yaw_45', a0: 334, a1: 355, label: '+45°' },
];

function polarArcPath(cx: number, cy: number, r: number, a0Deg: number, a1Deg: number): string {
  const rad0 = (a0Deg * Math.PI) / 180;
  const rad1 = (a1Deg * Math.PI) / 180;
  const x0 = cx + r * Math.cos(rad0);
  const y0 = cy + r * Math.sin(rad0);
  const x1 = cx + r * Math.cos(rad1);
  const y1 = cy + r * Math.sin(rad1);
  return `M ${x0.toFixed(1)} ${y0.toFixed(1)} A ${r} ${r} 0 0 1 ${x1.toFixed(1)} ${y1.toFixed(1)}`;
}

export default function AvatarProgress({
  isDark,
  consent,
  hasLiveFace,
  hasProfile,
  state,
  onToggleGlasses,
  onOpenGuided,
  onExport,
  onDelete,
  onEnableConsent,
}: AvatarProgressProps) {
  const [activeHint, setActiveHint] = useState<{ side: 'left' | 'right'; text: string; shownAt: number } | null>(null);
  const lastDismissedAtRef = useRef(0);

  // Per coords.ts: +yaw = subject turns LEFT, -yaw = subject turns RIGHT
  const leftEmpty = (state.buckets.yaw_15 ?? 0) <= 0 && (state.buckets.yaw_30 ?? 0) <= 0;
  const rightEmpty = (state.buckets['yaw_-15'] ?? 0) <= 0 && (state.buckets['yaw_-30'] ?? 0) <= 0;

  // Rare calm hint: ONLY when quality stays flat for 20 s & a yaw side is empty; stays >= 4 s; 60 s cooldown
  useEffect(() => {
    if (consent !== 'granted' || !hasLiveFace) {
      setActiveHint(null);
      return;
    }
    const id = window.setInterval(() => {
      const now = Date.now();
      setActiveHint((cur) => {
        if (cur) {
          const filledNow = (cur.side === 'left' && !leftEmpty) || (cur.side === 'right' && !rightEmpty);
          if (filledNow && now - cur.shownAt >= HINT_MIN_DISPLAY_MS) {
            lastDismissedAtRef.current = now;
            return null;
          }
          return cur;
        }
        if (state.avatarQuality >= 90 || (!leftEmpty && !rightEmpty)) return null;
        if (now - state.lastQualityChangeMs < HINT_FLAT_QUALITY_MS) return null;
        if (now - lastDismissedAtRef.current < HINT_COOLDOWN_MS) return null;
        const side = leftEmpty ? 'left' : 'right';
        return {
          side,
          text: side === 'left' ? 'Boshingizni sekin chapga buring' : "Boshingizni sekin o'ngga buring",
          shownAt: now,
        };
      });
    }, 1000);
    return () => window.clearInterval(id);
  }, [consent, hasLiveFace, leftEmpty, rightEmpty, state.avatarQuality, state.lastQualityChangeMs]);

  const pitchUpOk = (state.buckets.pitch_up ?? 0) > 0;
  const pitchDownOk = (state.buckets.pitch_down ?? 0) > 0;

  return (
    <>
      {/* Non-intrusive compact corner widget beside 3D head */}
      <div
        className={`pointer-events-auto absolute left-3 top-3 z-20 flex max-w-[235px] flex-col gap-1.5 rounded-xl border px-2.5 py-2 text-[10.5px] shadow-md backdrop-blur-md ${
          isDark
            ? 'border-slate-700/80 bg-slate-950/85 text-slate-100'
            : 'border-slate-300 bg-white/92 text-slate-900'
        }`}
      >
        <div className="flex items-center gap-2">
          {/* Segmented half-ring around head icon lighting up as yaw/pitch buckets fill */}
          <svg width="46" height="32" viewBox="0 0 46 32" className="shrink-0" aria-label="Avatar qamrovi">
            {YAW_SEGMENTS.map((seg) => {
              const filled = (state.buckets[seg.id] ?? 0) > 0;
              return (
                <path
                  key={seg.id}
                  d={polarArcPath(23, 25, 19, seg.a0, seg.a1)}
                  fill="none"
                  stroke={filled ? '#10b981' : isDark ? '#334155' : '#cbd5e1'}
                  strokeWidth="3.2"
                  strokeLinecap="round"
                />
              );
            })}
            {/* Pitch up/down micro indicators */}
            <circle cx="23" cy="2.5" r="1.9" fill={pitchUpOk ? '#38bdf8' : isDark ? '#334155' : '#cbd5e1'} />
            <circle cx="23" cy="29.5" r="1.9" fill={pitchDownOk ? '#38bdf8' : isDark ? '#334155' : '#cbd5e1'} />
            {/* Minimal head silhouette */}
            <circle cx="23" cy="18" r="6.2" fill={isDark ? '#1e293b' : '#e2e8f0'} stroke={isDark ? '#64748b' : '#475569'} strokeWidth="1.2" />
            <path d="M 15.5 27 C 16.5 23.8 29.5 23.8 30.5 27" fill="none" stroke={isDark ? '#64748b' : '#475569'} strokeWidth="1.2" strokeLinecap="round" />
          </svg>

          <div className="min-w-0 flex-1">
            <div className="flex items-center justify-between gap-1 font-extrabold">
              <span className="truncate">Avatar sifati: {state.avatarQuality}%</span>
            </div>
            {state.isCollecting && consent === 'granted' ? (
              <div className="mt-0.5 flex items-center gap-1 text-[9.5px] font-bold text-emerald-400">
                <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                <span>kamera tahlili yoqilgan</span>
              </div>
            ) : consent === 'declined' ? (
              <button
                type="button"
                onClick={onEnableConsent}
                className="mt-0.5 text-[9.5px] font-bold text-cyan-400 underline hover:text-cyan-300"
              >
                Avtomatik avatarni yoqish
              </button>
            ) : (
              <div className={`mt-0.5 text-[9.5px] ${isDark ? 'text-slate-400' : 'text-slate-600'}`}>
                {state.stage === 0 ? 'Umumiy bosh' : state.isBaking ? 'Yangilanmoqda...' : 'Lokal saqlangan'}
              </div>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1">
          <button
            type="button"
            onClick={() => onToggleGlasses(!state.wearingGlasses)}
            title="Ko'zoynak bor bo'lsa ko'z sohasi teksturadan ajratiladi"
            className={`flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-[9.5px] font-bold transition ${
              state.wearingGlasses
                ? 'border-amber-500/60 bg-amber-500/15 text-amber-300'
                : isDark
                ? 'border-slate-700 bg-slate-900 text-slate-300 hover:bg-slate-800'
                : 'border-slate-300 bg-slate-50 text-slate-700 hover:bg-slate-200'
            }`}
          >
            {state.wearingGlasses ? <EyeOff className="h-2.5 w-2.5" /> : <Eye className="h-2.5 w-2.5" />}
            <span>{state.wearingGlasses ? "Ko'zoynak bor" : "Ko'zoynakni yechdim / yo'q"}</span>
          </button>

          <button
            type="button"
            onClick={onOpenGuided}
            className={`flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-[9.5px] font-bold transition ${
              isDark
                ? 'border-cyan-500/45 bg-cyan-500/15 text-cyan-200 hover:bg-cyan-500/25'
                : 'border-sky-500 bg-sky-50 text-sky-800 hover:bg-sky-100'
            }`}
          >
            <Sparkles className="h-2.5 w-2.5" />
            <span>Avatarni aniqlashtirish</span>
          </button>

          {hasProfile && (
            <>
              <button
                type="button"
                onClick={onExport}
                title="Avatarni JSON faylga eksport qilish"
                className={`flex items-center gap-0.5 rounded-md border px-1.5 py-0.5 text-[9.5px] font-bold ${
                  isDark
                    ? 'border-slate-700 bg-slate-900 text-slate-200 hover:bg-slate-800'
                    : 'border-slate-300 bg-slate-50 text-slate-700 hover:bg-slate-200'
                }`}
              >
                <Download className="h-2.5 w-2.5" />
                <span>Eksport</span>
              </button>
              <button
                type="button"
                onClick={onDelete}
                title="Lokal avatarni o'chirish"
                className="flex items-center gap-0.5 rounded-md border border-rose-500/45 bg-rose-500/10 px-1.5 py-0.5 text-[9.5px] font-bold text-rose-400 hover:bg-rose-500/20"
              >
                <Trash2 className="h-2.5 w-2.5" />
                <span>Avatarni o&apos;chirish</span>
              </button>
            </>
          )}
        </div>
      </div>

      {/* Rare calm bottom-bar hint (never blocks face, dismissible, 60 s cooldown) */}
      {activeHint && (
        <div
          role="status"
          className={`pointer-events-auto absolute bottom-11 left-1/2 z-20 flex -translate-x-1/2 items-center gap-2 rounded-full border px-3.5 py-1.5 text-xs font-bold shadow-lg backdrop-blur-md ${
            isDark
              ? 'border-cyan-500/50 bg-slate-950/92 text-cyan-100'
              : 'border-sky-600 bg-white/95 text-slate-900'
          }`}
        >
          <span>{activeHint.text}</span>
          <button
            type="button"
            aria-label="Yopish"
            onClick={() => {
              lastDismissedAtRef.current = Date.now();
              setActiveHint(null);
            }}
            className="rounded-full p-0.5 opacity-75 hover:opacity-100"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}
    </>
  );
}
