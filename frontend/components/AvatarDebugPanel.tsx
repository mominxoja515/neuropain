'use client';

import React, { useEffect, useState } from 'react';
import {
  AVATAR_DEBUG_VIEW_ORDER,
  avatarDebugStore,
  type AvatarDebugViewMode,
  type AvatarLayerToggles,
  type AvatarTextureSourceMode,
} from '@/lib/avatar/avatarDebug';
import { perfProfiler } from '@/lib/perfProfiler';

const STAGE_BISECT_ITEMS: Array<{ key: keyof AvatarLayerToggles; label: string }> = [
  { key: 'shape', label: 'Personalized shape warp' },
  { key: 'atlas', label: 'Personal atlas' },
  { key: 'hair', label: 'Hair rig / visual hull' },
  { key: 'extraShaders', label: 'Extra shader layers (AO/rim/live)' },
  { key: 'eyePersonalization', label: 'Eye personalization & lid wrap' },
  { key: 'backendDepth', label: 'Backend depth (legacy)' },
];

const VIEW_LABELS: Record<AvatarDebugViewMode, string> = {
  final: 'Final',
  albedo: 'Albedo',
  normals: 'Normals',
  uv_checker: 'UV Check',
  depth: 'Depth',
  eye_penetration: 'Eye Heat',
  silhouette: 'Silhouette',
};

export default function AvatarDebugPanel() {
  const [visible, setVisible] = useState(false);
  const [, setTick] = useState(0);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      const k = e.key.toLowerCase();
      if (k === 'a' || k === 'b') {
        setVisible((v) => !v);
      } else if (k === 'v') {
        avatarDebugStore.cycleDebugViewMode();
        setVisible(true);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('keydown', onKey);
    };
  }, []);

  useEffect(() => {
    if (!visible) return;
    const unsub = avatarDebugStore.subscribe(() => setTick((n) => n + 1));
    const id = window.setInterval(() => setTick((n) => n + 1), 300);
    return () => {
      unsub();
      window.clearInterval(id);
    };
  }, [visible]);

  if (!visible) return null;
  const st = avatarDebugStore.state;
  const perf = perfProfiler.getSnapshot();
  const m = st.metrics;
  const sm = st.solverMetrics;
  const gProbe = st.eyeProbeGeneric;
  const pProbe = st.eyeProbePersonalized;

  return (
    <div className="fixed bottom-3 left-3 z-50 max-h-[86vh] w-[395px] overflow-y-auto rounded-xl border border-violet-500/50 bg-slate-950/94 p-3 font-mono text-[10px] text-slate-100 shadow-2xl backdrop-blur-md">
      <div className="mb-2 flex items-center justify-between border-b border-slate-800 pb-1.5">
        <span className="font-extrabold text-violet-300">AVATAR DEBUG (V:view • B/A:bisect)</span>
        <span className="rounded bg-cyan-500/20 px-1.5 py-0.5 text-[10px] font-bold text-cyan-300">
          {perf.qualityTier} • {st.timings.movingAvgFps.toFixed(1)} FPS
        </span>
      </div>

      {/* Key V: Debug View Modes */}
      <div className="mb-2 rounded-lg border border-slate-800 bg-slate-900/60 p-2">
        <div className="mb-1 flex items-center justify-between text-[9.5px] font-bold uppercase text-cyan-300">
          <span>View Mode (key V cycles)</span>
          <span className="text-amber-300">{VIEW_LABELS[st.debugViewMode]}</span>
        </div>
        <div className="flex flex-wrap gap-1">
          {AVATAR_DEBUG_VIEW_ORDER.map((vm) => (
            <button
              key={vm}
              type="button"
              onClick={() => avatarDebugStore.setDebugViewMode(vm)}
              className={`rounded border px-1.5 py-0.5 text-[9.5px] font-bold ${
                st.debugViewMode === vm
                  ? 'border-cyan-400 bg-cyan-500/25 text-cyan-100'
                  : 'border-slate-700 bg-slate-900 text-slate-400 hover:text-slate-200'
              }`}
            >
              {VIEW_LABELS[vm]}
            </button>
          ))}
        </div>
        <div className="mt-1.5 flex items-center gap-1">
          <span className="text-[9.5px] text-slate-400">Tex:</span>
          {(['atlas', 'live', 'blend'] as AvatarTextureSourceMode[]).map((tm) => (
            <button
              key={tm}
              type="button"
              onClick={() => avatarDebugStore.setTextureSourceMode(tm)}
              className={`rounded border px-1.5 py-0.5 text-[9.5px] font-bold ${
                st.textureSourceMode === tm
                  ? 'border-emerald-400 bg-emerald-500/25 text-emerald-200'
                  : 'border-slate-700 bg-slate-900 text-slate-400'
              }`}
            >
              {tm === 'atlas' ? 'Atlas' : tm === 'live' ? 'Jonli' : 'Aralash'}
            </button>
          ))}
        </div>
      </div>

      {/* Key B: Stage Bisect Toggles */}
      <div className="mb-2 rounded-lg border border-slate-800 bg-slate-900/60 p-2">
        <div className="mb-1 text-[9.5px] font-bold uppercase text-amber-300">Stage Bisect Toggles (key B)</div>
        <div className="grid grid-cols-1 gap-1">
          {STAGE_BISECT_ITEMS.map((item) => {
            const on = st.layerToggles[item.key];
            return (
              <label key={item.key} className="flex cursor-pointer items-center justify-between text-[10px]">
                <span className="flex items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={on}
                    onChange={() => avatarDebugStore.toggleLayer(item.key)}
                    className="h-3 w-3 accent-amber-400"
                  />
                  <span className={on ? 'text-slate-200' : 'text-slate-500 line-through'}>{item.label}</span>
                </span>
                <span className={on ? 'text-emerald-400' : 'text-slate-500'}>{on ? 'ON' : 'OFF'}</span>
              </label>
            );
          })}
        </div>
      </div>

      {/* Part A Metrics Overlay */}
      <div className="mb-2 rounded-lg border border-slate-800 bg-slate-900/60 p-2">
        <div className="mb-1 flex items-center justify-between text-[9.5px] font-bold uppercase text-emerald-300">
          <span>Metrics &amp; Quality Gate</span>
          <span>Frames: {st.framesUsedCount}/{st.keptFrames.length}</span>
        </div>
        <div className="grid grid-cols-2 gap-x-2 gap-y-0.5 text-[9.5px]">
          <span>Reproj L1 / SSIM:</span>
          <span className="text-right text-cyan-200">
            {m.reprojectionL1.toFixed(3)} / {m.reprojectionSsim.toFixed(3)}
          </span>
          <span>Silhouette IoU (0° / ±30°):</span>
          <span className={`text-right font-bold ${m.silhouetteIoU >= 0.85 ? 'text-emerald-300' : 'text-amber-300'}`}>
            {(m.silhouetteIoUFrontal * 100).toFixed(1)}% / {(m.silhouetteIoUYaw30 * 100).toFixed(1)}%
          </span>
          <span>Eye Penetration:</span>
          <span className={`text-right font-bold ${m.eyePenetrationMm <= 0.05 ? 'text-emerald-300' : 'text-rose-400'}`}>
            {m.eyePenetrationMm.toFixed(2)} mm
          </span>
          <span>Solver Err (Raw → Solved):</span>
          <span className="text-right text-cyan-200">
            {sm.rawLandmarkErrMm.toFixed(2)} → {sm.solvedLandmarkErrMm.toFixed(2)} mm ({sm.solverMs.toFixed(2)}ms)
          </span>
        </div>
        {m.safetyNetFallback && (
          <div className="mt-1 rounded border border-amber-500/50 bg-amber-500/15 px-1.5 py-0.5 text-[9.5px] text-amber-200">
            Safety Net: {m.safetyNetReason || 'Umumiy model faol'}
          </div>
        )}
        {sm.activeExtraChannels.length > 0 && (
          <div className="mt-1 flex flex-wrap gap-1 border-t border-slate-800 pt-1">
            {sm.activeExtraChannels.map((c) => (
              <span key={c.name} className="rounded bg-slate-800 px-1 py-0.5 text-[9px] text-violet-200">
                {c.name}:{c.value.toFixed(2)} [{c.tag}]
              </span>
            ))}
          </div>
        )}
      </div>

      {/* Numeric Probe for D4 (Generic vs Personalized Eye Z Planes) */}
      <div className="mb-2 rounded-lg border border-slate-800 bg-slate-900/60 p-2">
        <div className="mb-1 text-[9.5px] font-bold uppercase text-sky-300">D4 Eye-Socket Z Probe (Generic vs Personal)</div>
        {gProbe ? (
          <div className="space-y-0.5 text-[9.5px]">
            <div className="text-slate-300">
              Gen: eyeZ={gProbe.eyeballCenterZ.toFixed(3)} lidZ={gProbe.eyelidMarginPlaneZ.toFixed(3)} cornZ={gProbe.corneaApexZ.toFixed(3)} (+{gProbe.corneaProtrusionMm.toFixed(1)}mm) pen={gProbe.maxPenetrationMm.toFixed(2)}mm
            </div>
            {pProbe && (
              <div className={pProbe.maxPenetrationMm <= 0.05 ? 'text-emerald-300' : 'text-rose-300'}>
                Per: eyeZ={pProbe.eyeballCenterZ.toFixed(3)} lidZ={pProbe.eyelidMarginPlaneZ.toFixed(3)} cornZ={pProbe.corneaApexZ.toFixed(3)} (+{pProbe.corneaProtrusionMm.toFixed(1)}mm) pen={pProbe.maxPenetrationMm.toFixed(2)}mm ({pProbe.penetratingVertCount}v)
              </div>
            )}
          </div>
        ) : (
          <div className="text-[9.5px] text-slate-500">Awaiting ARKit head load...</div>
        )}
      </div>

      {/* Atlas Preview & Heatmap */}
      <div className="mb-2 grid grid-cols-2 gap-2">
        <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-1 text-center">
          <div className="mb-1 text-[9px] text-slate-400">Baked Atlas</div>
          {st.atlasPreviewUrl ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img src={st.atlasPreviewUrl} alt="Atlas" className="mx-auto h-28 w-28 rounded object-cover" />
          ) : (
            <div className="flex h-28 items-center justify-center text-[9px] text-slate-500">No atlas</div>
          )}
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-1 text-center">
          <div className="mb-1 text-[9px] text-slate-400">Frame Weight Heatmap</div>
          {st.heatmapPreviewUrl ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img src={st.heatmapPreviewUrl} alt="Heatmap" className="mx-auto h-28 w-28 rounded object-cover" />
          ) : (
            <div className="flex h-28 items-center justify-center text-[9px] text-slate-500">No heatmap</div>
          )}
        </div>
      </div>

      <div className="flex justify-between text-[9.5px] text-emerald-300">
        <span>Three.js {perf.threeRender.emaMs.toFixed(2)}ms • {perf.threeInfo.calls}c • {perf.threeInfo.triangles}t</span>
        <span>MP {perf.mediapipeFace.emaMs.toFixed(1)}ms</span>
      </div>
    </div>
  );
}
