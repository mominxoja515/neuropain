'use client';

import React, { useEffect, useState } from 'react';
import { perfProfiler, PerfSnapshot } from '@/lib/perfProfiler';

/**
 * Step 0 — Lightweight DEBUG Performance Overlay (toggle with key `D`).
 * Zero React overhead when closed; polls profiler at 4 Hz when visible.
 */
export default function PerfDebugOverlay() {
  const [visible, setVisible] = useState(false);
  const [snap, setSnap] = useState<PerfSnapshot>(() => perfProfiler.getSnapshot());

  useEffect(() => {
    perfProfiler.ensureConsoleSummaryLoop();
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.key === 'd' || e.key === 'D') {
        setVisible((v) => !v);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  useEffect(() => {
    if (!visible) return;
    setSnap(perfProfiler.getSnapshot());
    const id = window.setInterval(() => {
      setSnap(perfProfiler.getSnapshot());
    }, 250);
    return () => window.clearInterval(id);
  }, [visible]);

  if (!visible) return null;

  const fmt = (n: number, digits = 1) => (Number.isFinite(n) ? n.toFixed(digits) : '0.0');

  return (
    <div
      className="fixed bottom-3 right-3 z-[90] w-[320px] rounded-xl border border-cyan-500/45 bg-slate-950/92 p-3 font-mono text-[10.5px] leading-snug text-slate-100 shadow-2xl backdrop-blur-md"
      role="status"
      aria-label="NeuroPain Performance Debug Overlay"
    >
      <div className="mb-1.5 flex items-center justify-between border-b border-slate-800 pb-1">
        <span className="font-bold text-cyan-300">DEBUG PERF [Key: D]</span>
        <span className="rounded bg-cyan-500/20 px-1.5 py-0.5 text-[9.5px] font-bold text-cyan-200">
          {snap.qualityTier}
        </span>
      </div>

      <div className="space-y-0.5">
        <div className="flex justify-between">
          <span className="text-slate-400">Camera Capture:</span>
          <span>
            {fmt(snap.cameraCapture.fps)} fps | {fmt(snap.cameraCapture.emaMs)} ms
          </span>
        </div>
        <div className="flex justify-between">
          <span className="text-slate-400">WS Preview Decode:</span>
          <span>
            {fmt(snap.wsPreviewDecode.fps)} fps | {fmt(snap.wsPreviewDecode.emaMs)} ms (drop:{snap.backend.wsPreviewDropped})
          </span>
        </div>
        <div className="flex justify-between">
          <span className="text-slate-400">MediaPipe Face:</span>
          <span>
            {fmt(snap.mediapipeFace.fps)} fps | {fmt(snap.mediapipeFace.emaMs)} ms
          </span>
        </div>
        <div className="flex justify-between">
          <span className="text-slate-400">MediaPipe Hand:</span>
          <span>
            {fmt(snap.mediapipeHand.fps)} fps | {fmt(snap.mediapipeHand.emaMs)} ms
          </span>
        </div>
        <div className="flex justify-between">
          <span className="text-slate-400">Three.js Render:</span>
          <span>
            {fmt(snap.threeRender.fps)} fps | {fmt(snap.threeRender.emaMs)} ms
          </span>
        </div>
        <div className="flex justify-between text-[10px] text-slate-300">
          <span className="text-slate-500">renderer.info:</span>
          <span>
            calls={snap.threeInfo.calls} tris={snap.threeInfo.triangles} geo={snap.threeInfo.geometries} dpr={fmt(snap.threeInfo.pixelRatio, 2)}
          </span>
        </div>
        <div className="flex justify-between text-[10px] text-slate-300">
          <span className="text-slate-500">Head Mode:</span>
          <span>{snap.threeInfo.headMode}</span>
        </div>
      </div>

      <div className="mt-1.5 border-t border-slate-800 pt-1 text-[10px]">
        <div className="mb-0.5 font-semibold text-emerald-300">Backend Nodes (C++20 :8000)</div>
        <div className="flex justify-between">
          <span className="text-slate-400">vision_c_core:</span>
          <span>{fmt(snap.backend.visionCCoreMs, 2)} ms</span>
        </div>
        <div className="flex justify-between">
          <span className="text-slate-400">depth_ai:</span>
          <span>{fmt(snap.backend.depthAiMs, 1)} ms</span>
        </div>
        <div className="flex justify-between">
          <span className="text-slate-400">biometrics:</span>
          <span>{fmt(snap.backend.biometricsMs, 2)} ms</span>
        </div>
        <div className="flex justify-between">
          <span className="text-slate-400">camera_node V4L2:</span>
          <span>{fmt(snap.backend.cameraNodeFps, 1)} fps</span>
        </div>
      </div>
    </div>
  );
}
