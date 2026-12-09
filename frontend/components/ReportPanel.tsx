'use client';

import React, { useRef, useState } from 'react';
import { FaceLandmarker } from '@mediapipe/tasks-vision';
import {
  Activity,
  AlertTriangle,
  Brain,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  Download,
  Droplets,
  Ear,
  Eye,
  FileSpreadsheet,
  Film,
  Hand,
  HeartPulse,
  Info,
  KeyRound,
  Loader2,
  Lock,
  Mic,
  Play,
  RefreshCw,
  ScanFace,
  ShieldCheck,
  Sparkles,
  Stethoscope,
  Thermometer,
  Waves,
} from 'lucide-react';
import {
  ActionUnits,
  AnatomyModelView,
  DiagnosticLayer,
  DiagnosticResult,
  DigitalTwinViewerHandle,
  Language,
  LLMSettings,
  PhysiologicalOverlayPluginMode,
  ThemeMode,
} from '@/types/diagnostic';
import { TRANSLATIONS } from '@/lib/translations';
import {
  buildSingleLayer3DVisuals,
  canonicalize3DFaceLandmarks,
  clamp,
} from '@/lib/facialMath';
import {
  computeDoctorDifferentialProbabilities,
  getPlainDomainSummaries,
} from '@/lib/clinicalTemplates';
import {
  createCanonicalHandLandmarks,
  formatHandednessLabel,
} from '@/lib/handTremorMath';
import { generateLocalClinicalSynthesis } from '@/lib/llmClient';
import { getMicroStageLabel } from '@/lib/microSignalFusion';
import { getEarPlainSummary } from '@/lib/earAnalysis';
import {
  computeMetricTransform1to1,
  MANDIBLE_ARCH_CHAIN,
  ProjectedCallout2D,
  renderCalloutBadgesOnSnapshot2D,
  renderSnapshotCanvasBackground,
} from './Face3DViewer';
import {
  buildHandCalloutSpec,
  computeHandTransform1to1,
  HAND_BONE_SEGMENTS,
} from './Hand3DViewer';

interface ReportPanelProps {
  result: DiagnosticResult;
  lang: Language;
  theme: ThemeMode;
  scanReplayUrl?: string | null;
  anatomyView: AnatomyModelView;
  activeLayer: DiagnosticLayer;
  onSelectAnatomyLayer: (anatomy: AnatomyModelView, layer?: DiagnosticLayer) => void;
  faceFocus?: 'full' | 'eyes_lips';
  onSelectEyesLips?: () => void;
  pluginOverlay?: PhysiologicalOverlayPluginMode | null;
  onSelectPluginOverlay?: (mode: PhysiologicalOverlayPluginMode | null) => void;
  faceViewerRef?: React.MutableRefObject<DigitalTwinViewerHandle | null>;
  handViewerRef?: React.MutableRefObject<DigitalTwinViewerHandle | null>;
  llmSettings: LLMSettings;
  isGeneratingLLM: boolean;
  llmError: string | null;
  onRegenerateLLM: () => void;
  onOpenSettings: () => void;
}

/**
 * Offscreen 1:1 3D Face / Jaw Digital Twin Snapshot Composer (used when WebGL Face3DViewer is unmounted
 * or during History PDF export — supports Pain, Jaw/TMJ Arch, Neurology, Mental, Cardio & Ocular!).
 */
export function compose3DSnapshotWithCallouts(
  result: DiagnosticResult,
  activeLayer: DiagnosticLayer,
  lang: Language,
  theme: ThemeMode,
  liveSnapshotDataUrl?: string | null
): string | null {
  if (liveSnapshotDataUrl && liveSnapshotDataUrl.startsWith('data:image/png;base64,')) {
    return liveSnapshotDataUrl;
  }
  if (typeof document === 'undefined') return null;

  const t = TRANSLATIONS[lang];
  const isDark = theme === 'dark';
  const W = 960;
  const H = 540;

  const outCanvas = document.createElement('canvas');
  outCanvas.width = W;
  outCanvas.height = H;
  const ctx = outCanvas.getContext('2d');
  if (!ctx) return null;

  renderSnapshotCanvasBackground(ctx, W, H, isDark);

  const rawPts = result.meshLandmarks;
  if (!rawPts || rawPts.length < 468) return null;

  const activeAspect = result.videoAspect || 16 / 9;
  const pts = result.faceAnatomy3D?.lateralCalibrated
    ? rawPts
    : canonicalize3DFaceLandmarks(rawPts, activeAspect);
  const tf = computeMetricTransform1to1(pts, activeAspect, 1.0);
  const visuals = buildSingleLayer3DVisuals(result, activeLayer, lang);

  const projectPt = (wx: number, wy: number) => {
    const scalePx = H * 0.42;
    return [W * 0.5 + wx * scalePx, H * 0.53 - wy * scalePx] as [number, number];
  };

  const worldCoords = pts.map((p) => {
    const wx = -(p.x - tf.cx) * tf.aspect * tf.uniformScale;
    const wy = -(p.y - tf.cy) * tf.uniformScale;
    return projectPt(wx, wy);
  });

  const tess = FaceLandmarker.FACE_LANDMARKS_TESSELATION || [];
  ctx.strokeStyle = isDark ? 'rgba(34, 211, 238, 0.24)' : 'rgba(2, 132, 199, 0.24)';
  ctx.lineWidth = 0.85;
  ctx.beginPath();
  for (let i = 0; i < tess.length; i += 2) {
    const e = tess[i];
    if (e.start < worldCoords.length && e.end < worldCoords.length) {
      const a = worldCoords[e.start];
      const b = worldCoords[e.end];
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
    }
  }
  ctx.stroke();

  for (const [idxStr, weight] of Object.entries(visuals.highlightedVertices)) {
    const idx = Number(idxStr);
    if (weight > 0.12 && worldCoords[idx]) {
      const [px, py] = worldCoords[idx];
      ctx.fillStyle = `rgba(220, 38, 38, ${clamp(weight * 0.42, 0.08, 0.48)})`;
      ctx.beginPath();
      ctx.arc(px, py, 11 * weight + 4, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  const contourSets = [
    FaceLandmarker.FACE_LANDMARKS_LEFT_EYE,
    FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE,
    FaceLandmarker.FACE_LANDMARKS_LEFT_EYEBROW,
    FaceLandmarker.FACE_LANDMARKS_RIGHT_EYEBROW,
    FaceLandmarker.FACE_LANDMARKS_LIPS,
    FaceLandmarker.FACE_LANDMARKS_FACE_OVAL,
  ];
  ctx.strokeStyle = isDark ? '#67e8f9' : '#1E3A8A';
  ctx.lineWidth = 1.7;
  ctx.beginPath();
  for (const list of contourSets) {
    if (!list) continue;
    for (const e of list) {
      if (e.start < worldCoords.length && e.end < worldCoords.length) {
        const a = worldCoords[e.start];
        const b = worldCoords[e.end];
        ctx.moveTo(a[0], a[1]);
        ctx.lineTo(b[0], b[1]);
      }
    }
  }
  ctx.stroke();

  // Render Jaw / TMJ Arch, Condyle Hotspots & Midline Vector when activeLayer === 'jaw'
  if (activeLayer === 'jaw') {
    const jawIssue = Boolean(result.jawTMJ?.jawIssueDetected);
    ctx.strokeStyle = jawIssue ? '#F59E0B' : '#10B981';
    ctx.lineWidth = 3.2;
    ctx.beginPath();
    MANDIBLE_ARCH_CHAIN.forEach((lmIdx, k) => {
      const pt = worldCoords[lmIdx];
      if (!pt) return;
      if (k === 0) ctx.moveTo(pt[0], pt[1]);
      else ctx.lineTo(pt[0], pt[1]);
    });
    ctx.stroke();

    // Cranial sagittal midline drop (10 -> 168 -> chin Y -> 152)
    if (worldCoords[10] && worldCoords[168] && worldCoords[152]) {
      ctx.save();
      ctx.strokeStyle = '#0284C7';
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.moveTo(worldCoords[10][0], worldCoords[10][1]);
      ctx.lineTo(worldCoords[168][0], worldCoords[168][1]);
      ctx.lineTo(worldCoords[168][0], worldCoords[152][1]);
      ctx.lineTo(worldCoords[152][0], worldCoords[152][1]);
      ctx.stroke();
      ctx.restore();
    }

    // Left & Right TMJ Condyle Hotspots
    for (const cPair of [
      [234, 172],
      [454, 397],
    ]) {
      const pA = worldCoords[cPair[0]];
      const pB = worldCoords[cPair[1]];
      if (pA && pB) {
        const mx = (pA[0] + pB[0]) * 0.5;
        const my = (pA[1] + pB[1]) * 0.5;
        ctx.fillStyle = jawIssue ? 'rgba(220, 38, 38, 0.85)' : 'rgba(16, 185, 129, 0.85)';
        ctx.beginPath();
        ctx.arc(mx, my, 9, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  const fallbackCallouts: ProjectedCallout2D[] = visuals.annotations3D.map((ann, idx) => {
    const [ax, ay] = worldCoords[ann.landmarkIndex] || [W * 0.5, H * 0.45];
    const rightSide = Math.abs(ax - W * 0.5) < 25 ? idx % 2 === 0 : ax >= W * 0.5;
    const lx = rightSide ? W * 0.78 : W * 0.22;
    const ex = rightSide ? W * 0.65 : W * 0.35;
    const ly = clamp(ay + (idx === 0 ? -36 : 44), 72, H - 68);
    return {
      id: ann.id,
      title: ann.title,
      detail: ann.detail,
      severity: ann.severity,
      side: rightSide ? 'right' : 'left',
      anchorUV: [ax / W, ay / H],
      elbowUV: [ex / W, ly / H],
      labelUV: [lx / W, ly / H],
    };
  });

  const headerTag = `${t.viewer3d.title} • ${t.viewer3d.layers[activeLayer]}`;
  renderCalloutBadgesOnSnapshot2D(ctx, W, H, fallbackCallouts, isDark, headerTag);
  return outCanvas.toDataURL('image/png');
}

/**
 * Offscreen 1:1 3D Hand Digital Twin Snapshot Composer (uses live imperative captureSnapshot() if mounted,
 * or renders articulated 21-joint 3D Hand Twin offscreen).
 */
export function composeHand3DSnapshotWithCallouts(
  result: DiagnosticResult,
  lang: Language,
  theme: ThemeMode,
  liveSnapshotDataUrl?: string | null
): string | null {
  if (liveSnapshotDataUrl && liveSnapshotDataUrl.startsWith('data:image/png;base64,')) {
    return liveSnapshotDataUrl;
  }
  if (typeof document === 'undefined' || !result.handTremor) return null;

  const t = TRANSLATIONS[lang];
  const isDark = theme === 'dark';
  const W = 960;
  const H = 540;

  const outCanvas = document.createElement('canvas');
  outCanvas.width = W;
  outCanvas.height = H;
  const ctx = outCanvas.getContext('2d');
  if (!ctx) return null;

  renderSnapshotCanvasBackground(ctx, W, H, isDark);

  const ht = result.handTremor;
  const pts =
    ht.landmarks && ht.landmarks.length >= 21 ? ht.landmarks : createCanonicalHandLandmarks();
  const tf = computeHandTransform1to1(pts, result.videoAspect || 16 / 9, 1.25);

  const projectPt = (wx: number, wy: number) => {
    const scalePx = H * 0.41;
    return [W * 0.5 + wx * scalePx, H * 0.53 - wy * scalePx] as [number, number];
  };

  const screenPts = pts.map((p) => {
    const wx = -(p.x - tf.cx) * tf.aspect * tf.uniformScale;
    const wy = -(p.y - tf.cy) * tf.uniformScale;
    return projectPt(wx, wy);
  });

  // Sculpted volumetric palm + tapered porcelain phalanges (offscreen fallback when WebGL Hand3DViewer is unmounted)
  const palmGrad = ctx.createLinearGradient(0, screenPts[9][1], 0, screenPts[0][1] + 28);
  if (isDark) {
    palmGrad.addColorStop(0, 'rgba(19, 78, 111, 0.92)');
    palmGrad.addColorStop(1, 'rgba(12, 54, 82, 0.95)');
  } else {
    palmGrad.addColorStop(0, '#EDF2F7');
    palmGrad.addColorStop(1, '#DCE5F0');
  }
  ctx.save();
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  ctx.fillStyle = palmGrad;
  ctx.strokeStyle = isDark ? 'rgba(56, 189, 248, 0.35)' : 'rgba(2, 132, 199, 0.28)';
  ctx.lineWidth = 18;
  ctx.beginPath();
  const palmRing = [0, 1, 2, 5, 9, 13, 17];
  palmRing.forEach((idx, k) => {
    const [px, py] = screenPts[idx];
    if (k === 0) ctx.moveTo(px, py + 12);
    else ctx.lineTo(px, py);
  });
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  ctx.restore();

  for (const seg of HAND_BONE_SEGMENTS) {
    const [ax, ay] = screenPts[seg.a];
    const [bx, by] = screenPts[seg.b];
    const isAffected =
      ht.handIssueDetected &&
      seg.finger !== 'palm' &&
      (ht.affectedFingers.includes(seg.finger) || (ht.fingerInstability[seg.finger] ?? 0) >= 28);

    const dx = bx - ax;
    const dy = by - ay;
    const len = Math.hypot(dx, dy) || 1;
    const nx = -dy / len;
    const ny = dx / len;
    const rA = seg.rA * 225;
    const rB = seg.rB * 225;

    if (isAffected) {
      ctx.save();
      ctx.strokeStyle =
        ht.classification === 'resting_neurological_flag'
          ? 'rgba(239, 68, 68, 0.26)'
          : 'rgba(245, 158, 11, 0.28)';
      ctx.lineWidth = rA * 2.7;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();
      ctx.restore();
    }

    // Draw smooth tapered frustum + spherical joint caps
    ctx.fillStyle = isAffected
      ? ht.classification === 'resting_neurological_flag'
        ? '#FCA5A5'
        : '#FDE68A'
      : isDark
      ? '#155e75'
      : '#EDF2F7';
    ctx.strokeStyle = isAffected
      ? ht.classification === 'resting_neurological_flag'
        ? '#DC2626'
        : '#D97706'
      : isDark
      ? 'rgba(56, 189, 248, 0.35)'
      : 'rgba(100, 116, 139, 0.32)';
    ctx.lineWidth = 1.4;

    ctx.beginPath();
    ctx.moveTo(ax + nx * rA, ay + ny * rA);
    ctx.lineTo(bx + nx * rB, by + ny * rB);
    ctx.arc(bx, by, rB, Math.atan2(ny, nx), Math.atan2(-ny, -nx), false);
    ctx.lineTo(ax - nx * rA, ay - ny * rA);
    ctx.arc(ax, ay, rA, Math.atan2(-ny, -nx), Math.atan2(ny, nx), false);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }

  const jointFingers = [
    'palm',
    'thumb', 'thumb', 'thumb', 'thumb',
    'index', 'index', 'index', 'index',
    'middle', 'middle', 'middle', 'middle',
    'ring', 'ring', 'ring', 'ring',
    'pinky', 'pinky', 'pinky', 'pinky',
  ] as const;

  for (let i = 0; i < 21; i++) {
    const [jx, jy] = screenPts[i];
    const fk = jointFingers[i];
    const isAffected =
      ht.handIssueDetected &&
      fk !== 'palm' &&
      (ht.affectedFingers[0] === fk ||
        ht.affectedFingers.includes(fk) ||
        (ht.fingerInstability[fk] ?? 0) >= 28);

    if (isAffected && (i === 4 || i === 8 || i === 12 || i === 16 || i === 20)) {
      const glow = ctx.createRadialGradient(jx, jy, 3, jx, jy, 28);
      glow.addColorStop(0, 'rgba(220, 38, 38, 0.65)');
      glow.addColorStop(1, 'rgba(220, 38, 38, 0)');
      ctx.fillStyle = glow;
      ctx.beginPath();
      ctx.arc(jx, jy, 28, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.fillStyle = isAffected ? '#DC2626' : isDark ? '#f8fafc' : '#1E3A8A';
    ctx.beginPath();
    ctx.arc(jx, jy, i === 0 ? 9 : 6, 0, Math.PI * 2);
    ctx.fill();
  }

  const specs = buildHandCalloutSpec(ht, lang);
  const callouts2D: ProjectedCallout2D[] = specs.map((sp) => {
    const [ax, ay] = screenPts[sp.landmarkIndex] || [W * 0.5, H * 0.3];
    const rightSide = ax >= W * 0.45;
    const lx = rightSide ? W * 0.77 : W * 0.23;
    const ex = rightSide ? W * 0.64 : W * 0.36;
    const ly = clamp(ay - 18, 72, H - 68);
    return {
      id: sp.id,
      title: sp.title,
      detail: sp.detail,
      severity: sp.severity,
      side: rightSide ? 'right' : 'left',
      anchorUV: [ax / W, ay / H],
      elbowUV: [ex / W, ly / H],
      labelUV: [lx / W, ly / H],
    };
  });

  renderCalloutBadgesOnSnapshot2D(ctx, W, H, callouts2D, isDark, t.viewer3d.handTitle);
  return outCanvas.toDataURL('image/png');
}

async function waitForAllImagesInContainer(container: HTMLElement): Promise<void> {
  const imgs = Array.from(container.querySelectorAll('img'));
  await Promise.all(
    imgs.map(
      (img) =>
        new Promise<void>((resolve) => {
          if (img.complete && img.naturalWidth > 0) {
            resolve();
            return;
          }
          img.onload = () => resolve();
          img.onerror = () => resolve();
        })
    )
  );
}

/**
 * High-Precision Unclipped Multi-Page PDF Renderer (`jsPDF` + `html2canvas`):
 * Renders a dedicated 860px clinical sheet with ZERO clipped titles, ZERO duplicate captions,
 * and guaranteed crisp 3D Digital Twin snapshot(s) on Page 1.
 */
export async function exportDiagnosticReportToPDF(params: {
  result: DiagnosticResult;
  lang: Language;
  theme: ThemeMode;
  anatomyView?: AnatomyModelView;
  activeLayer?: DiagnosticLayer;
  liveFaceSnapUrl?: string | null;
  liveHandSnapUrl?: string | null;
}): Promise<void> {
  if (typeof document === 'undefined') return;
  const {
    result,
    lang,
    anatomyView = 'face',
    activeLayer,
    liveFaceSnapUrl,
    liveHandSnapUrl,
  } = params;
  void params.theme;

  const t = TRANSLATIONS[lang];
  const exec = result.executedModules;
  const anyFaceModule =
    exec.faceSymmetry || exec.jawTmj || exec.eyesPupils || exec.vitalsStress || exec.lowerLimbPain;
  const hasTestedHand = Boolean(exec.handTremor && result.handTremor?.handDetected);

  const plain = getPlainDomainSummaries(result, lang);
  const differentials = computeDoctorDifferentialProbabilities(result, lang);
  const handSideStr = result.handTremor
    ? formatHandednessLabel(result.handTremor.handedness, lang)
    : '';
  const clinicalMd =
    result.llmReport && result.llmReport.trim().length > 0
      ? result.llmReport
      : generateLocalClinicalSynthesis(result, lang);

  // Strictly select ONLY executed 3D anatomy snapshot(s) for PDF export:
  const preferredFaceLayer: DiagnosticLayer =
    activeLayer ||
    (exec.jawTmj && (result.protocolId === 'quick_jaw' || result.jawTMJ?.jawIssueDetected)
      ? 'jaw'
      : exec.faceSymmetry && (result.asymmetry?.overallAsymmetryPct ?? 0) >= 7.0
      ? 'neuro'
      : exec.jawTmj
      ? 'jaw'
      : exec.faceSymmetry
      ? 'neuro'
      : exec.eyesPupils
      ? 'ocular'
      : exec.vitalsStress
      ? 'mental'
      : 'pain');

  const showFaceSnap =
    anyFaceModule && (anatomyView === 'face' || !hasTestedHand || Boolean(liveFaceSnapUrl));
  const showHandSnap =
    hasTestedHand && (anatomyView === 'hand' || !anyFaceModule || Boolean(liveHandSnapUrl));

  const faceSnapUrl = showFaceSnap
    ? compose3DSnapshotWithCallouts(result, preferredFaceLayer, lang, 'light', liveFaceSnapUrl)
    : null;
  const handSnapUrl = showHandSnap
    ? composeHand3DSnapshotWithCallouts(result, lang, 'light', liveHandSnapUrl)
    : null;

  const ba = result.bioAge;
  const ageRangeStr = ba.ageRangeLabel || `${ba.ageLow ?? 17}–${ba.ageHigh ?? 19}`;
  const vitPct = ba.vitalityScore ?? 90;
  const jaw = exec.jawTmj ? result.jawTMJ : null;
  const pm = result.painMovement;
  const ht = hasTestedHand ? result.handTremor : null;
  const asym = exec.faceSymmetry ? result.asymmetry : null;
  const mv = exec.vitalsStress ? result.mentalVibra : null;
  const cs = exec.vitalsStress ? result.cardioSkin : null;
  const oc = exec.eyesPupils ? result.ocular : null;

  const escapeHtml = (s: string) =>
    s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

  const mdHtml = clinicalMd
    .replace(/^```(?:markdown|md)?\s*/i, '')
    .replace(/```\s*$/, '')
    .split('\n')
    .map((ln) => {
      const tr = ln.trim();
      if (!tr) return '<div style="height:5px"></div>';
      const safe = escapeHtml(tr).replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
      if (/^#{1,4}\s+/.test(safe)) {
        return `<div data-pdf-block="true" style="margin-top:11px;margin-bottom:4px;font-size:13.5px;font-weight:800;color:#0284C7;line-height:1.45">${safe.replace(
          /^#{1,4}\s+/,
          ''
        )}</div>`;
      }
      return `<div data-pdf-block="true" style="font-size:12px;line-height:1.58;color:#1E293B;margin-bottom:3px;word-break:break-word">${safe}</div>`;
    })
    .join('');

  const visualSectionHtml =
    faceSnapUrl && handSnapUrl
      ? `<div data-pdf-block="true" style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:14px">
          <img src="${faceSnapUrl}" style="width:100%;height:235px;object-fit:contain;border-radius:12px;border:1px solid #CBD5E1;background:#F1F5F9;display:block" />
          <img src="${handSnapUrl}" style="width:100%;height:235px;object-fit:contain;border-radius:12px;border:1px solid #CBD5E1;background:#F1F5F9;display:block" />
        </div>`
      : handSnapUrl
      ? `<div data-pdf-block="true" style="margin-bottom:14px">
          <img src="${handSnapUrl}" style="width:100%;height:270px;object-fit:contain;border-radius:12px;border:1px solid #CBD5E1;background:#F1F5F9;display:block" />
        </div>`
      : faceSnapUrl
      ? `<div data-pdf-block="true" style="margin-bottom:14px">
          <img src="${faceSnapUrl}" style="width:100%;height:270px;object-fit:contain;border-radius:12px;border:1px solid #CBD5E1;background:#F1F5F9;display:block" />
        </div>`
      : '';

  const cardItem = (title: string, badge: string, text: string, accentHex: string) => `
    <div style="border:1px solid #CBD5E1;border-radius:11px;padding:11px 13px;background:#FFFFFF">
      <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;margin-bottom:5px">
        <div style="font-size:12px;font-weight:800;color:${accentHex};line-height:1.35">${escapeHtml(title)}</div>
        <div style="font-size:10.5px;font-weight:800;color:#0F172A;background:#F1F5F9;border:1px solid #CBD5E1;border-radius:999px;padding:2px 8px;white-space:nowrap">${escapeHtml(badge)}</div>
      </div>
      <div style="font-size:11.5px;line-height:1.5;color:#334155">${escapeHtml(text)}</div>
    </div>
  `;

  const pdfDomainCards: string[] = [];
  if (jaw && plain.jawText && plain.jawBadge) {
    pdfDomainCards.push(cardItem(t.cards.jaw.title, plain.jawBadge, plain.jawText, '#D97706'));
  }
  if (anyFaceModule && plain.bioAgeText && plain.bioAgeBadge) {
    pdfDomainCards.push(cardItem(t.cards.bioAge.title, plain.bioAgeBadge, plain.bioAgeText, '#0284C7'));
  }
  if (asym && plain.neuroText && plain.neuroBadge) {
    pdfDomainCards.push(cardItem(t.cards.neuro.title, plain.neuroBadge, plain.neuroText, '#0284C7'));
  }
  if ((exec.jawTmj || exec.lowerLimbPain) && plain.painText && plain.painBadge) {
    pdfDomainCards.push(cardItem(t.cards.pain.title, plain.painBadge, plain.painText, '#DC2626'));
  }
  if (ht && plain.handText && plain.handBadge) {
    pdfDomainCards.push(
      cardItem(`${t.cards.hand.title} (${handSideStr})`, plain.handBadge, plain.handText, '#0D9488')
    );
  }
  if (mv && plain.mentalText && plain.mentalBadge) {
    pdfDomainCards.push(cardItem(t.cards.mental.title, plain.mentalBadge, plain.mentalText, '#D97706'));
  }
  if (cs && plain.cardioText && plain.cardioBadge) {
    pdfDomainCards.push(cardItem(t.cards.cardio.title, plain.cardioBadge, plain.cardioText, '#16A34A'));
  }
  if (oc && plain.ocularText && plain.ocularBadge) {
    pdfDomainCards.push(cardItem(t.cards.ocular.title, plain.ocularBadge, plain.ocularText, '#0369A1'));
  }
  const physPdf = result.physiology;
  if (physPdf?.thermalVasomotor && plain.thermalText && plain.thermalBadge) {
    pdfDomainCards.push(
      cardItem(t.viewer3d.pluginOverlays.thermal, plain.thermalBadge, plain.thermalText, '#EA580C')
    );
  }
  if (physPdf?.lipAnalysis && plain.lipText && plain.lipBadge) {
    pdfDomainCards.push(
      cardItem(t.viewer3d.pluginOverlays.oral_lip, plain.lipBadge, plain.lipText, '#E11D48')
    );
  }
  if (physPdf?.ocularEyelid && plain.eyelidText && plain.eyelidBadge) {
    pdfDomainCards.push(
      cardItem(t.viewer3d.pluginOverlays.ocular_eyelid, plain.eyelidBadge, plain.eyelidText, '#7C3AED')
    );
  }
  if (physPdf?.facialEdema && plain.edemaText && plain.edemaBadge) {
    pdfDomainCards.push(
      cardItem(t.viewer3d.pluginOverlays.edema, plain.edemaBadge, plain.edemaText, '#0284C7')
    );
  }
  if (physPdf?.tremorAnalysis?.headTremor.tested && plain.tremorText && plain.tremorBadge) {
    pdfDomainCards.push(
      cardItem(t.viewer3d.pluginOverlays.tremor, plain.tremorBadge, plain.tremorText, '#0D9488')
    );
  }

  const pdfTechRows: string[] = [];
  if (anyFaceModule) {
    pdfTechRows.push(
      `<div>Age &amp; Vitality: <strong>${escapeHtml(ageRangeStr)} yrs</strong> • Vitality <strong>${vitPct}%</strong> (Skin ${ba.skinSmoothnessPct ?? 91}%)</div>`
    );
  }
  if (jaw) {
    pdfTechRows.push(
      `<div>Jaw / TMJ: <strong>Dev ${jaw.chinDeviationMm} mm (${jaw.chinDeviationPct}%)</strong> • Sagittal <strong>${escapeHtml(jaw.sagittalProfile ?? 'orthognathic')} (${(jaw.sagittalChinMm ?? 0) >= 0 ? '+' : ''}${jaw.sagittalChinMm ?? 0} mm)</strong> • TMJ ${jaw.tmjTensionIndex}/100</div>`
    );
  }
  if (asym) {
    pdfTechRows.push(
      `<div>CN VII Asym: <strong>${asym.overallAsymmetryPct.toFixed(1)}%</strong> (Smile ${asym.smileAsymmetryPct.toFixed(1)}%, Brow ${asym.browAsymmetryPct.toFixed(1)}%)</div>`
    );
  }
  if (exec.jawTmj || exec.lowerLimbPain) {
    const neckPart = pm.neckDeltaPSPI !== null ? `, Neck/Jaw +${pm.neckDeltaPSPI.toFixed(1)}` : '';
    const legPart = pm.legDeltaPSPI !== null ? `, Leg +${pm.legDeltaPSPI.toFixed(1)}` : '';
    pdfTechRows.push(
      `<div>PSPI Pain: <strong>Peak ${pm.peakPSPI.toFixed(1)}/10</strong> (Rest ${pm.restingPSPI.toFixed(1)}${neckPart}${legPart})</div>`
    );
  }
  if (ht) {
    pdfTechRows.push(
      `<div>${escapeHtml(handSideStr)} 4–12Hz: <strong>${ht.stabilityScore}/100</strong> (${ht.dominantFreqHz} Hz, Drift ${ht.posturalDriftPct}%)</div>`
    );
  }
  if (cs && mv) {
    pdfTechRows.push(
      `<div>Cardio &amp; Vibra: <strong>${cs.heartRateBpm} BPM</strong> • RMSSD ${cs.hrvRmssdMs} ms • Stress ${mv.stressBurnoutIndex}/100</div>`
    );
  }
  if (oc) {
    pdfTechRows.push(
      `<div>Ocular: <strong>Pupil Δ ${oc.anisocoriaDiffPct.toFixed(1)}%</strong> • Gaze ${oc.gazeStabilityPct}% • Blink ${oc.blinkRatePerMin}/m</div>`
    );
  }
  if (physPdf?.thermalVasomotor) {
    const th = physPdf.thermalVasomotor;
    pdfTechRows.push(
      `<div>Thermal Proxy: <strong>~${th.estimatedTempC.toFixed(1)}°C (${th.deltaFromBaselineC >= 0 ? '+' : ''}${th.deltaFromBaselineC.toFixed(1)}°C)</strong> • CIELAB a* ${th.rednessIndexA} • Sclera b* ${th.jaundiceScleraB} • Pallor ${th.pallorScorePct}%</div>`
    );
  }
  if (physPdf?.lipAnalysis) {
    const lp = physPdf.lipAnalysis;
    pdfTechRows.push(
      `<div>Lips &amp; Oral: <strong>${escapeHtml(lp.colorStatus)}</strong> • B/R ${lp.cyanosisBlueRedRatio.toFixed(2)} • Tilt ${lp.commissureDroopDeg}° • Dryness ${lp.drynessScorePct}%</div>`
    );
  }
  if (physPdf?.ocularEyelid) {
    const oe = physPdf.ocularEyelid;
    pdfTechRows.push(
      `<div>Eyelid &amp; Drift: <strong>R/L ${oe.rightFissureMm}/${oe.leftFissureMm} mm</strong> • Close ${oe.peakClosingVelocityMmS} mm/s • Myokymia ${oe.myokymiaFlag ? `${oe.eyelidMyokymiaHz} Hz` : 'none'} • Drift ${oe.ocularDriftDegPerSec}°/s</div>`
    );
  }
  if (physPdf?.facialEdema) {
    const ed = physPdf.facialEdema;
    pdfTechRows.push(
      `<div>Facial Edema: <strong>${ed.edemaScorePct}% (${escapeHtml(ed.severity)})</strong> • Periorbital ${ed.periorbitalPuffinessPct}% • Malar ${ed.malarSwellingPct}%</div>`
    );
  }
  if (physPdf?.tremorAnalysis) {
    const tr = physPdf.tremorAnalysis;
    const limbStr = tr.limbTremor.tested
      ? ` • Limb ${tr.limbTremor.dominantFreqHz} Hz (${escapeHtml(tr.limbTremor.bandClass)})`
      : '';
    if (tr.headTremor.tested || tr.limbTremor.tested) {
      pdfTechRows.push(
        `<div>Tremor FFT: <strong>Head ${tr.headTremor.dominantFreqHz} Hz (${escapeHtml(tr.headTremor.bandClass)})</strong>${limbStr}</div>`
      );
    }
  }
  if (result.microSignals) {
    const ms = result.microSignals;
    if (plain.microSignalText && plain.microSignalBadge) {
      pdfDomainCards.push(
        cardItem(
          lang === 'uz'
            ? 'Mikro-Signal va Optik-Oqim Tahlili'
            : lang === 'ru'
            ? 'Микро-Сигналы и Оптический Поток'
            : 'Micro-Signal & Optical-Flow Analysis',
          plain.microSignalBadge,
          plain.microSignalText,
          ms.painMicroFlinchCount > 0 || ms.autonomicMicroTensionIndex >= 58 ? '#D97706' : '#0284C7'
        )
      );
    }
    pdfTechRows.push(
      `<div>Micro-Signals (${escapeHtml(ms.opticalFlowUsed ? 'SOFP+Farneback' : '30FPS')}): <strong>Flinches ${ms.painMicroFlinchCount}${ms.painMicroFlinchPeakMs ? ` (${ms.painMicroFlinchPeakMs}ms)` : ''}</strong>${ms.bilateralOnsetLatencyMs !== null ? ` • CN7 Delay ${ms.bilateralOnsetLatencyMs}ms` : ''} • AutoTension ${ms.autonomicMicroTensionIndex}/100 • Sync ${ms.crossModalSyncCount}</div>`
    );
  }
  if (result.earAnalysis) {
    const ear = result.earAnalysis;
    const earPlain = getEarPlainSummary(ear, lang);
    pdfDomainCards.push(
      cardItem(
        earPlain.title,
        earPlain.badge,
        earPlain.summary,
        ear.earAlignmentStatus === 'balanced' ? '#0D9488' : '#D97706'
      )
    );
    pdfTechRows.push(
      `<div>Ear / TMJ Alignment: <strong>L/R ${ear.leftEarToTmjMm}/${ear.rightEarToTmjMm} mm (Δ ${ear.earToTmjAsymmetryPct}%)</strong> • Tilt <strong>${ear.interAuricularTiltDeg}°</strong> • Posture Shift ${ear.headPostureShiftPct}%${result.depthRelief ? ` • DepthV2 Contrast ${result.depthRelief.reliefContrast}` : ''}</div>`
    );
  }

  const host = document.createElement('div');
  host.style.position = 'fixed';
  host.style.left = '-9999px';
  host.style.top = '0';
  host.style.width = '860px';
  host.style.padding = '28px 32px';
  host.style.backgroundColor = '#FFFFFF';
  host.style.color = '#0F172A';
  host.style.fontFamily = 'system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  host.style.boxSizing = 'border-box';

  host.innerHTML = `
    <div data-pdf-block="true" style="border-bottom:2px solid #CBD5E1;padding-bottom:14px;margin-bottom:14px;display:flex;justify-content:space-between;align-items:flex-start;gap:16px">
      <div style="min-width:0;flex:1">
        <div style="font-size:20px;font-weight:900;color:#0F172A;line-height:1.3">${escapeHtml(t.appName)} — ${escapeHtml(t.report.title)}</div>
        <div style="font-size:12px;color:#334155;margin-top:5px;line-height:1.4">
          ${escapeHtml(t.header.patientLabel)}: <strong>${escapeHtml(result.patientName)}</strong> • ${escapeHtml(new Date(result.timestamp).toLocaleString())}
        </div>
      </div>
      <div style="display:flex;gap:8px;flex-shrink:0">
        ${
          anyFaceModule
            ? `<div style="background:#DCFCE7;border:1px solid #16A34A;color:#15803D;padding:6px 11px;border-radius:10px;font-weight:800;font-size:12px;white-space:nowrap">
                ${escapeHtml(t.biometric.liveBioAgeLabel)}: ${escapeHtml(ageRangeStr)} ${escapeHtml(t.biometric.yearsUnit)} • ${vitPct}%
              </div>`
            : ''
        }
        <div style="background:#E0F2FE;border:1px solid #0284C7;color:#0369A1;padding:6px 12px;border-radius:10px;font-weight:900;font-size:12.5px;white-space:nowrap">
          ${escapeHtml(t.triage.wellnessScore)}: ${result.wellnessScore} / 100
        </div>
      </div>
    </div>

    ${visualSectionHtml}

    <div data-pdf-block="true" style="background:#F8FAFC;border:1px solid #CBD5E1;border-radius:12px;padding:12px 15px;margin-bottom:14px;font-size:12.5px;font-weight:700;color:#0F172A;line-height:1.5">
      ${escapeHtml(plain.overallHeadline)}
    </div>

    ${
      pdfDomainCards.length > 0
        ? `<div data-pdf-block="true" style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:14px">
            ${pdfDomainCards.join('')}
          </div>`
        : ''
    }

    <div style="border:1px solid #CBD5E1;border-radius:12px;padding:15px 16px;background:#FFFFFF;margin-bottom:14px">
      <div data-pdf-block="true" style="font-size:14px;font-weight:800;color:#0F172A;margin-bottom:6px;line-height:1.4">${escapeHtml(t.report.llmSectionTitle)}</div>
      ${mdHtml}
    </div>

    <div data-pdf-block="true" style="border:1px solid #CBD5E1;border-radius:12px;padding:14px 16px;background:#F8FAFC;margin-bottom:12px">
      <div style="font-size:13px;font-weight:800;color:#0F172A;margin-bottom:8px;line-height:1.4">${escapeHtml(t.report.doctorDrawerTitle)}</div>
      ${
        differentials.length > 0
          ? `<div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:10px">
              ${differentials
                .map((d) => {
                  const cHex = d.severity === 'elevated' ? '#DC2626' : d.severity === 'moderate' ? '#D97706' : '#0284C7';
                  return `<div style="border:1px solid #CBD5E1;border-radius:9px;padding:8px 10px;background:#FFFFFF">
                    <div style="display:flex;justify-content:space-between;align-items:center;gap:6px">
                      <span style="font-size:11px;font-weight:800;color:#0F172A">${escapeHtml(d.conditionTitle)}</span>
                      <span style="font-family:ui-monospace,monospace;font-size:11.5px;font-weight:900;color:${cHex}">${d.probabilityPct}%</span>
                    </div>
                    <div style="font-family:ui-monospace,monospace;font-size:9.8px;color:#475569;margin-top:3px">ICD ${escapeHtml(d.icdCode)} • ${escapeHtml(d.evidenceDrivers)}</div>
                  </div>`;
                })
                .join('')}
            </div>`
          : ''
      }
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:7px 14px;font-family:ui-monospace,monospace;font-size:11px;color:#0F172A;line-height:1.45">
        ${pdfTechRows.join('')}
      </div>
    </div>
  `;

  document.body.appendChild(host);
  try {
    await waitForAllImagesInContainer(host);

    const [{ default: html2canvas }, { jsPDF }] = await Promise.all([
      import('html2canvas'),
      import('jspdf'),
    ]);

    const scale = 2;
    const containerRect = host.getBoundingClientRect();
    const blockEls = Array.from(host.querySelectorAll('[data-pdf-block="true"]'));
    const blockRanges = blockEls.map((el) => {
      const r = el.getBoundingClientRect();
      return {
        topPx: Math.max(0, Math.round((r.top - containerRect.top) * scale)),
        bottomPx: Math.round((r.bottom - containerRect.top) * scale),
      };
    });

    const fullCanvas = await html2canvas(host, {
      scale,
      useCORS: true,
      backgroundColor: '#FFFFFF',
    });

    const pdf = new jsPDF({ orientation: 'portrait', unit: 'mm', format: 'a4' });
    const pdfW = pdf.internal.pageSize.getWidth();
    const pdfH = pdf.internal.pageSize.getHeight();
    const marginMm = 9;
    const usableW = pdfW - marginMm * 2;
    const usableH = pdfH - marginMm * 2;

    const pxPerMm = fullCanvas.width / usableW;
    const maxPageSlicePx = Math.floor(usableH * pxPerMm);

    let yCursor = 0;
    let pageNum = 0;

    while (yCursor < fullCanvas.height - 4) {
      let sliceEnd = Math.min(fullCanvas.height, yCursor + maxPageSlicePx);

      if (sliceEnd < fullCanvas.height) {
        for (const blk of blockRanges) {
          const blkHeight = blk.bottomPx - blk.topPx;
          if (
            blk.topPx > yCursor + 40 &&
            blk.topPx < sliceEnd &&
            blk.bottomPx > sliceEnd &&
            blkHeight <= maxPageSlicePx * 0.92
          ) {
            sliceEnd = Math.min(sliceEnd, Math.max(yCursor + 60, blk.topPx - 12));
          }
        }
      }

      const sliceH = sliceEnd - yCursor;
      const pageCanvas = document.createElement('canvas');
      pageCanvas.width = fullCanvas.width;
      pageCanvas.height = sliceH;
      const pCtx = pageCanvas.getContext('2d');
      if (pCtx) {
        pCtx.fillStyle = '#FFFFFF';
        pCtx.fillRect(0, 0, pageCanvas.width, sliceH);
        pCtx.drawImage(
          fullCanvas,
          0,
          yCursor,
          fullCanvas.width,
          sliceH,
          0,
          0,
          fullCanvas.width,
          sliceH
        );
      }

      if (pageNum > 0) pdf.addPage();
      const renderedHeightMm = sliceH / pxPerMm;
      pdf.addImage(
        pageCanvas.toDataURL('image/png'),
        'PNG',
        marginMm,
        marginMm,
        usableW,
        renderedHeightMm
      );

      yCursor = sliceEnd;
      pageNum++;
    }

    const safePatient = (result.patientName || 'Patient').replace(/[^a-zA-Z0-9_-]/g, '_');
    pdf.save(`NeuroPainAI_Report_${safePatient}_${result.id.slice(0, 6)}.pdf`);
  } finally {
    document.body.removeChild(host);
  }
}

export async function exportHistoryRecordToPDF(
  result: DiagnosticResult,
  lang: Language,
  theme: ThemeMode
): Promise<void> {
  await exportDiagnosticReportToPDF({ result, lang, theme });
}

function renderClinicalMarkdown(md: string, isDark: boolean) {
  const cleanMd = md.replace(/^```(?:markdown|md)?\s*/i, '').replace(/```\s*$/, '');
  const lines = cleanMd.split('\n');

  const formatInline = (str: string) => {
    const parts = str.split(/(\*\*.*?\*\*|\*[^*\s][^*]*?\*)/g);
    return parts.map((p, idx) => {
      if (p.startsWith('**') && p.endsWith('**')) {
        return (
          <strong key={idx} className={`font-extrabold ${isDark ? 'text-white' : 'text-[#0F172A]'}`}>
            {p.slice(2, -2)}
          </strong>
        );
      }
      if (p.startsWith('*') && p.endsWith('*') && p.length > 2) {
        return (
          <em key={idx} className="italic">
            {p.slice(1, -1)}
          </em>
        );
      }
      return <span key={idx}>{p}</span>;
    });
  };

  return lines.map((line, i) => {
    const trimmed = line.trim();
    if (!trimmed) return <div key={i} className="h-1.5" />;
    if (trimmed === '---' || trimmed === '***') {
      return (
        <hr
          key={i}
          className={`my-2 ${isDark ? 'border-slate-700/40' : 'border-[#CBD5E1]'}`}
        />
      );
    }
    if (/^#{1,4}\s+/.test(trimmed)) {
      return (
        <h4
          key={i}
          className={`mt-3.5 mb-1.5 text-sm font-extrabold ${
            isDark ? 'text-cyan-400' : 'text-[#0284C7]'
          }`}
        >
          {trimmed.replace(/^#{1,4}\s+/, '')}
        </h4>
      );
    }
    if (trimmed.startsWith('- ') || trimmed.startsWith('* ') || trimmed.startsWith('• ')) {
      return (
        <div
          key={i}
          className={`ml-1.5 flex items-start gap-2 py-0.5 text-xs leading-relaxed sm:text-[13px] ${
            isDark ? 'text-slate-200' : 'text-[#334155]'
          }`}
        >
          <span
            className={`mt-2 h-1.5 w-1.5 shrink-0 rounded-full ${
              isDark ? 'bg-cyan-400' : 'bg-[#0284C7]'
            }`}
          />
          <span>{formatInline(trimmed.replace(/^[-*•]\s+/, ''))}</span>
        </div>
      );
    }
    const numMatch = trimmed.match(/^(\d+\.)\s+(.*)$/);
    if (numMatch) {
      return (
        <div
          key={i}
          className={`ml-1.5 flex items-start gap-2 py-0.5 text-xs leading-relaxed sm:text-[13px] ${
            isDark ? 'text-slate-200' : 'text-[#334155]'
          }`}
        >
          <span className={`font-mono font-extrabold ${isDark ? 'text-cyan-400' : 'text-[#0284C7]'}`}>
            {numMatch[1]}
          </span>
          <span>{formatInline(numMatch[2])}</span>
        </div>
      );
    }
    return (
      <p
        key={i}
        className={`py-0.5 text-xs leading-relaxed sm:text-[13px] ${
          isDark ? 'text-slate-200' : 'text-[#334155]'
        }`}
      >
        {formatInline(trimmed)}
      </p>
    );
  });
}

export function exportDiagnosticToCSV(records: DiagnosticResult[], filename: string) {
  const headers = [
    'ID',
    'Timestamp',
    'PatientName',
    'Protocol',
    'TriageLevel',
    'WellnessScore',
    'BiologicalAgeYears',
    'JawDeviationMm',
    'JawDeviationPct',
    'JawSymmetryPct',
    'TMJTensionIndex',
    'VocalPitchHz',
    'VocalJitterPct',
    'VocalBreathSteadinessPct',
    'RestingPSPI',
    'PeakPSPI',
    'NeckJawDeltaPSPI',
    'LegDeltaPSPI',
    'HandStabilityScore_0_100',
    'HandTremorHz_4_12',
    'OverallAsymmetryPct',
    'StressBurnoutIndex',
    'HeartRateBPM',
    'HRV_RMSSD_ms',
    'AnisocoriaDiffPct',
    'BlinkRatePerMin',
    'EstimatedFacialTempC',
    'FacialThermalDeltaC',
    'LipColorStatus',
    'LipDrynessPct',
    'EyelidFissureAsymMm',
    'EyelidClosingVelMmS',
    'FacialEdemaPct',
    'HeadTremorHz',
    'HeadTremorClass',
    'MicroPainFlinchCount',
    'MicroPainFlinchPeakMs',
    'BilateralOnsetLatencyMs',
    'BilateralFlowAsymPct',
    'AutonomicMicroTension_0_100',
    'CrossModalSyncCount',
    'LeftEarToTmjMm',
    'RightEarToTmjMm',
    'EarToTmjAsymPct',
    'InterAuricularTiltDeg',
    'HeadPostureShiftPct',
    'DepthReliefContrast',
  ];

  const escapeCsv = (val: unknown) => {
    const s = String(val ?? '');
    if (s.includes(',') || s.includes('"') || s.includes('\n')) {
      return `"${s.replace(/"/g, '""')}"`;
    }
    return s;
  };

  const rows = records.map((r) => {
    const ex = r.executedModules;
    const anyFace =
      !ex || ex.faceSymmetry || ex.jawTmj || ex.eyesPupils || ex.vitalsStress || ex.lowerLimbPain;
    return [
      r.id,
      r.timestamp,
      r.patientName,
      r.protocolId,
      r.triageLevel,
      r.wellnessScore,
      anyFace ? r.bioAge?.ageRangeLabel || `${r.bioAge?.ageLow ?? 17}-${r.bioAge?.ageHigh ?? 19}` : '',
      ex?.jawTmj && r.jawTMJ ? r.jawTMJ.chinDeviationMm : '',
      ex?.jawTmj && r.jawTMJ ? r.jawTMJ.chinDeviationPct : '',
      ex?.jawTmj && r.jawTMJ ? r.jawTMJ.mandibularSymmetryPct : '',
      ex?.jawTmj && r.jawTMJ ? r.jawTMJ.tmjTensionIndex : '',
      r.vocal?.meanPitchHz || '',
      r.vocal?.jitterPct || '',
      r.vocal?.breathSteadinessPct || '',
      r.painMovement.restingPSPI,
      r.painMovement.peakPSPI,
      r.painMovement.neckDeltaPSPI ?? '',
      r.painMovement.legDeltaPSPI ?? '',
      ex?.handTremor && r.handTremor?.handDetected ? r.handTremor.stabilityScore : '',
      ex?.handTremor && r.handTremor?.handDetected ? r.handTremor.dominantFreqHz : '',
      ex?.faceSymmetry && r.asymmetry ? r.asymmetry.overallAsymmetryPct : '',
      ex?.vitalsStress && r.mentalVibra ? r.mentalVibra.stressBurnoutIndex : '',
      ex?.vitalsStress && r.cardioSkin ? r.cardioSkin.heartRateBpm : '',
      ex?.vitalsStress && r.cardioSkin ? r.cardioSkin.hrvRmssdMs : '',
      ex?.eyesPupils && r.ocular ? r.ocular.anisocoriaDiffPct : '',
      ex?.eyesPupils && r.ocular ? r.ocular.blinkRatePerMin : '',
      r.physiology?.thermalVasomotor ? r.physiology.thermalVasomotor.estimatedTempC : '',
      r.physiology?.thermalVasomotor ? r.physiology.thermalVasomotor.deltaFromBaselineC : '',
      r.physiology?.lipAnalysis ? r.physiology.lipAnalysis.colorStatus : '',
      r.physiology?.lipAnalysis ? r.physiology.lipAnalysis.drynessScorePct : '',
      r.physiology?.ocularEyelid ? r.physiology.ocularEyelid.fissureAsymmetryMm : '',
      r.physiology?.ocularEyelid ? r.physiology.ocularEyelid.peakClosingVelocityMmS : '',
      r.physiology?.facialEdema ? r.physiology.facialEdema.edemaScorePct : '',
      r.physiology?.tremorAnalysis?.headTremor.tested
        ? r.physiology.tremorAnalysis.headTremor.dominantFreqHz
        : '',
      r.physiology?.tremorAnalysis?.headTremor.tested
        ? r.physiology.tremorAnalysis.headTremor.bandClass
        : '',
      r.microSignals ? r.microSignals.painMicroFlinchCount : '',
      r.microSignals?.painMicroFlinchPeakMs ?? '',
      r.microSignals?.bilateralOnsetLatencyMs ?? '',
      r.microSignals?.bilateralFlowAsymmetryPct ?? '',
      r.microSignals ? r.microSignals.autonomicMicroTensionIndex : '',
      r.microSignals ? r.microSignals.crossModalSyncCount : '',
      r.earAnalysis ? r.earAnalysis.leftEarToTmjMm : '',
      r.earAnalysis ? r.earAnalysis.rightEarToTmjMm : '',
      r.earAnalysis ? r.earAnalysis.earToTmjAsymmetryPct : '',
      r.earAnalysis ? r.earAnalysis.interAuricularTiltDeg : '',
      r.earAnalysis ? r.earAnalysis.headPostureShiftPct : '',
      r.depthRelief ? r.depthRelief.reliefContrast : '',
    ]
      .map(escapeCsv)
      .join(',');
  });

  const csvContent = '\uFEFF' + [headers.join(','), ...rows].join('\n');
  const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

export default function ReportPanel({
  result,
  lang,
  theme,
  scanReplayUrl = null,
  anatomyView,
  activeLayer,
  onSelectAnatomyLayer,
  faceFocus = 'full',
  onSelectEyesLips,
  pluginOverlay,
  onSelectPluginOverlay,
  faceViewerRef,
  handViewerRef,
  llmSettings,
  isGeneratingLLM,
  llmError,
  onRegenerateLLM,
  onOpenSettings,
}: ReportPanelProps) {
  const t = TRANSLATIONS[lang];
  const isDark = theme === 'dark';
  const [exportingPdf, setExportingPdf] = useState(false);
  const [showDoctorDrawer, setShowDoctorDrawer] = useState(true);
  const [showMicroReplay, setShowMicroReplay] = useState(false);
  const [replayRate, setReplayRate] = useState<number>(0.5);
  const [activeReplayLabel, setActiveReplayLabel] = useState<string>('');
  const replayVideoRef = useRef<HTMLVideoElement | null>(null);

  const jumpToMicroMoment = (sec: number, label: string, rate = 0.5) => {
    setShowMicroReplay(true);
    setReplayRate(rate);
    setActiveReplayLabel(label);
    window.setTimeout(() => {
      const v = replayVideoRef.current;
      if (!v) return;
      v.playbackRate = rate;
      const target = Math.max(0, sec - 0.15);
      v.currentTime = Number.isFinite(v.duration) ? Math.min(target, Math.max(0, v.duration - 0.1)) : target;
      v.play().catch(() => {});
    }, 60);
  };

  void llmError;

  const handleExportPDF = async () => {
    try {
      setExportingPdf(true);
      // Imperatively capture live WebGL 3D snapshot(s) synchronously from mounted viewer(s)
      const liveFaceSnapUrl =
        anatomyView === 'face' ? faceViewerRef?.current?.captureSnapshot() : null;
      const liveHandSnapUrl =
        anatomyView === 'hand' ? handViewerRef?.current?.captureSnapshot() : null;

      await exportDiagnosticReportToPDF({
        result,
        lang,
        theme,
        anatomyView,
        activeLayer,
        liveFaceSnapUrl,
        liveHandSnapUrl,
      });
    } finally {
      setExportingPdf(false);
    }
  };

  const triageStyles =
    result.triageLevel === 'urgent'
      ? isDark
        ? 'border-rose-500/60 bg-rose-500/15 text-rose-100'
        : 'border-[#DC2626]/45 bg-[#FEE2E2] text-[#0F172A]'
      : result.triageLevel === 'attention'
      ? isDark
        ? 'border-amber-500/55 bg-amber-500/15 text-amber-100'
        : 'border-[#D97706]/45 bg-[#FEF3C7] text-[#0F172A]'
      : result.triageLevel === 'stable'
      ? isDark
        ? 'border-cyan-500/50 bg-cyan-500/10 text-cyan-100'
        : 'border-[#0284C7]/40 bg-[#E0F2FE]/80 text-[#0F172A]'
      : isDark
      ? 'border-emerald-500/50 bg-emerald-500/12 text-emerald-100'
      : 'border-[#16A34A]/45 bg-[#DCFCE7]/80 text-[#0F172A]';

  const exec = result.executedModules;
  const anyFaceModule =
    exec.faceSymmetry || exec.jawTmj || exec.eyesPupils || exec.vitalsStress || exec.lowerLimbPain;
  const hasTestedHand = Boolean(exec.handTremor && result.handTremor?.handDetected);
  const defaultFaceLayer: DiagnosticLayer = exec.faceSymmetry
    ? 'neuro'
    : exec.eyesPupils
    ? 'ocular'
    : exec.vitalsStress
    ? 'mental'
    : 'pain';

  const plain = getPlainDomainSummaries(result, lang);
  const differentials = computeDoctorDifferentialProbabilities(result, lang);
  const handSideLabel = result.handTremor
    ? formatHandednessLabel(result.handTremor.handedness, lang)
    : '';
  const effectiveReportMarkdown =
    result.llmReport && result.llmReport.trim().length > 0
      ? result.llmReport
      : generateLocalClinicalSynthesis(result, lang);

  const ba = result.bioAge;
  const ageRangeStr = ba.ageRangeLabel || `${ba.ageLow ?? 17}–${ba.ageHigh ?? 19}`;
  const vitPct = ba.vitalityScore ?? 90;
  const jaw = exec.jawTmj ? result.jawTMJ : null;
  const pm = result.painMovement;
  const ht = hasTestedHand ? result.handTremor : null;
  const asym = exec.faceSymmetry ? result.asymmetry : null;
  const mv = exec.vitalsStress ? result.mentalVibra : null;
  const cs = exec.vitalsStress ? result.cardioSkin : null;
  const oc = exec.eyesPupils ? result.ocular : null;

  const faceCardClass = (layer: DiagnosticLayer) => {
    const selected = anatomyView === 'face' && activeLayer === layer;
    if (selected) {
      return isDark
        ? 'border-cyan-400/80 bg-slate-900/95 ring-2 ring-cyan-500/35 shadow-lg'
        : 'border-[#0284C7] bg-[#FFFFFF] ring-2 ring-[#0284C7]/25 shadow-hospital-hover';
    }
    return isDark
      ? 'border-slate-800 bg-slate-950/65 hover:border-cyan-500/45'
      : 'border-[#CBD5E1] bg-[#FFFFFF] shadow-hospital hover:border-[#0284C7]';
  };

  const handCardClass = () => {
    const selected = anatomyView === 'hand';
    if (selected) {
      return isDark
        ? 'border-emerald-400/85 bg-slate-900/95 ring-2 ring-emerald-500/35 shadow-lg'
        : 'border-[#0D9488] bg-[#FFFFFF] ring-2 ring-[#0D9488]/25 shadow-hospital-hover';
    }
    return isDark
      ? 'border-slate-800 bg-slate-950/65 hover:border-emerald-500/45'
      : 'border-[#CBD5E1] bg-[#FFFFFF] shadow-hospital hover:border-[#0D9488]';
  };

  const techBoxCls = isDark
    ? 'rounded-lg border border-slate-800 bg-slate-900/90 p-2.5 text-slate-200'
    : 'rounded-lg border border-[#CBD5E1] bg-[#FFFFFF] p-2.5 text-[#0F172A]';

  return (
    <div
      className={`rounded-2xl border p-4 transition-colors sm:p-5 ${
        isDark
          ? 'border-medtech-border bg-medtech-panel/95 text-slate-100 shadow-xl'
          : 'border-[#CBD5E1] bg-[#FFFFFF] text-[#0F172A] shadow-hospital'
      }`}
    >
      {/* Header Toolbar */}
      <div
        className={`mb-4 flex flex-wrap items-center justify-between gap-3 border-b pb-3 ${
          isDark ? 'border-slate-700/40' : 'border-[#CBD5E1]'
        }`}
      >
        <div>
          <h2 className="text-base font-extrabold tracking-tight">{t.report.title}</h2>
          <div
            className={`mt-0.5 flex flex-wrap items-center gap-2 text-[11px] font-medium ${
              isDark ? 'text-slate-300' : 'text-[#334155]'
            }`}
          >
            <span>
              {t.header.patientLabel}:{' '}
              <strong className={isDark ? 'text-white' : 'text-[#0F172A]'}>
                {result.patientName}
              </strong>
            </span>
            <span>•</span>
            <span>{new Date(result.timestamp).toLocaleTimeString()}</span>
            <span>•</span>
            <span
              className={`inline-flex items-center gap-1 rounded px-2 py-0.5 font-mono text-[10px] font-bold ${
                result.measurementMode === 'offline_fallback' || result.engineSource !== 'py-feat-hybrid'
                  ? isDark
                    ? 'border border-amber-500/40 bg-amber-500/15 text-amber-300'
                    : 'border border-amber-300 bg-amber-50 text-amber-800'
                  : isDark
                  ? 'bg-cyan-500/15 text-cyan-400'
                  : 'border border-[#BAE6FD] bg-[#E0F2FE] text-[#0369A1]'
              }`}
            >
              <Cpu className="h-3 w-3" />
              {result.engineSource === 'py-feat-hybrid' && result.measurementMode !== 'offline_fallback'
                ? `${t.report.engineHybrid} (${result.processingMs}ms)`
                : lang === 'uz'
                ? 'Offline / Demo Fallback (C++ engine uzilgan)'
                : lang === 'ru'
                ? 'Offline / Demo режим (C++ engine недоступен)'
                : 'Offline / Demo Mode (C++ Engine Unreachable)'}
            </span>
            {result.baselineProfileId && (
              <span
                className={`inline-flex items-center rounded px-1.5 py-0.5 font-mono text-[9px] font-bold ${
                  isDark
                    ? 'bg-emerald-500/15 text-emerald-300'
                    : 'border border-emerald-200 bg-emerald-50 text-emerald-700'
                }`}
              >
                Baseline: {result.baselineProfileId.slice(0, 8)}
              </span>
            )}
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={exportingPdf}
            onClick={handleExportPDF}
            className="flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-[#0284C7] to-[#0D9488] px-3.5 py-1.5 text-xs font-extrabold text-white shadow transition hover:brightness-110 disabled:opacity-50"
          >
            {exportingPdf ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Download className="h-3.5 w-3.5" />
            )}
            <span>{exportingPdf ? t.report.exportingPdf : t.report.exportPdf}</span>
          </button>

          <button
            type="button"
            onClick={() =>
              exportDiagnosticToCSV([result], `NeuroPainAI_${result.id.slice(0, 6)}.csv`)
            }
            className={`flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-bold transition ${
              isDark
                ? 'border-slate-700 bg-slate-900 text-slate-200 hover:bg-slate-800'
                : 'border-[#CBD5E1] bg-[#F8FAFC] text-[#0F172A] hover:bg-[#E2E8F0]'
            }`}
          >
            <FileSpreadsheet
              className={`h-3.5 w-3.5 ${isDark ? 'text-emerald-400' : 'text-[#16A34A]'}`}
            />
            <span>{t.report.exportCsv}</span>
          </button>
        </div>
      </div>

      <div className="space-y-4">
        {/* 1. Warm Plain-Language Overall Wellness & Biological Age Banner */}
        <div
          className={`flex flex-col justify-between gap-3 rounded-xl border p-4 sm:flex-row sm:items-center ${triageStyles}`}
        >
          <div className="flex items-start gap-2.5">
            <CheckCircle2
              className={`mt-0.5 h-5 w-5 shrink-0 ${
                isDark
                  ? ''
                  : result.triageLevel === 'urgent'
                  ? 'text-[#DC2626]'
                  : result.triageLevel === 'attention'
                  ? 'text-[#D97706]'
                  : result.triageLevel === 'stable'
                  ? 'text-[#0284C7]'
                  : 'text-[#16A34A]'
              }`}
            />
            <div>
              <p className="text-xs font-extrabold leading-relaxed sm:text-sm">
                {plain.overallHeadline}
              </p>
              <p
                className={`mt-1 text-[11px] font-medium ${
                  isDark ? 'opacity-80' : 'text-[#334155]'
                }`}
              >
                {t.triage.clickCardHint}
              </p>
            </div>
          </div>

          <div className="flex shrink-0 flex-wrap items-center gap-2 self-end sm:self-center">
            {anyFaceModule && (
              <div
                className={`flex items-baseline gap-1.5 rounded-xl border px-3 py-2 ${
                  isDark
                    ? 'border-emerald-500/40 bg-emerald-950/50 text-emerald-300'
                    : 'border-[#16A34A]/40 bg-[#FFFFFF] text-[#15803D] shadow-sm'
                }`}
              >
                <span className="text-[10px] font-extrabold uppercase tracking-wider">
                  {t.biometric.liveBioAgeLabel}
                </span>
                <span className="whitespace-nowrap font-mono text-sm font-black sm:text-base">
                  {ageRangeStr} {t.biometric.yearsUnit} • {vitPct}%
                </span>
              </div>
            )}

            <div
              className={`flex items-baseline gap-1.5 rounded-xl border px-3.5 py-2 ${
                isDark
                  ? 'border-slate-700 bg-slate-950/60 text-white'
                  : 'border-[#CBD5E1] bg-[#FFFFFF] text-[#0F172A] shadow-sm'
              }`}
            >
              <span
                className={`mr-1 text-[10px] font-extrabold uppercase tracking-wider ${
                  isDark ? 'text-slate-300' : 'text-[#334155]'
                }`}
              >
                {t.triage.wellnessScore}
              </span>
              <span className="whitespace-nowrap font-mono text-xl font-black">
                {`${result.wellnessScore} / 100`}
              </span>
            </div>
          </div>
        </div>

        {/* Module-Scoped 3D Viewer Anatomy Tabs (Shows ONLY Executed Anatomy Tabs!) */}
        <div
          className={`inline-flex flex-wrap items-center gap-1 rounded-xl border p-1 ${
            isDark
              ? 'border-slate-800 bg-slate-950/80'
              : 'border-[#CBD5E1] bg-[#F8FAFC]'
          }`}
        >
          {anyFaceModule && (
            <button
              type="button"
              onClick={() => onSelectAnatomyLayer('face', defaultFaceLayer)}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-extrabold transition ${
                anatomyView === 'face' &&
                faceFocus === 'full' &&
                activeLayer !== 'jaw' &&
                activeLayer !== 'cardio'
                  ? 'bg-[#0284C7] text-white shadow-sm'
                  : isDark
                  ? 'text-slate-300 hover:text-white'
                  : 'text-[#334155] hover:text-[#0F172A]'
              }`}
            >
              <ScanFace className="h-3.5 w-3.5" />
              <span>{t.viewer3d.tabFace}</span>
            </button>
          )}

          {exec.jawTmj && jaw && (
            <button
              type="button"
              onClick={() => onSelectAnatomyLayer('face', 'jaw')}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-extrabold transition ${
                anatomyView === 'face' && faceFocus === 'full' && activeLayer === 'jaw'
                  ? 'bg-[#D97706] text-white shadow-sm'
                  : isDark
                  ? 'text-slate-300 hover:text-white'
                  : 'text-[#334155] hover:text-[#0F172A]'
              }`}
            >
              <Sparkles className="h-3.5 w-3.5" />
              <span>{t.viewer3d.tabJaw}</span>
              {jaw.jawIssueDetected && (
                <span className="h-2 w-2 animate-pulse rounded-full bg-amber-300" />
              )}
            </button>
          )}

          {(result.physiology?.ocularEyelid || result.physiology?.lipAnalysis) && (
            <button
              type="button"
              onClick={() => {
                if (onSelectEyesLips) {
                  onSelectEyesLips();
                } else {
                  onSelectAnatomyLayer('face', exec.eyesPupils ? 'ocular' : 'neuro');
                }
              }}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-extrabold transition ${
                anatomyView === 'face' && faceFocus === 'eyes_lips'
                  ? 'bg-[#7C3AED] text-white shadow-sm'
                  : isDark
                  ? 'text-slate-300 hover:text-white'
                  : 'text-[#334155] hover:text-[#0F172A]'
              }`}
            >
              <Eye className="h-3.5 w-3.5" />
              <span>{t.viewer3d.tabEyesLips}</span>
            </button>
          )}

          {hasTestedHand && ht && (
            <button
              type="button"
              onClick={() => onSelectAnatomyLayer('hand')}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-extrabold transition ${
                anatomyView === 'hand'
                  ? 'bg-[#0D9488] text-white shadow-sm'
                  : isDark
                  ? 'text-slate-300 hover:text-white'
                  : 'text-[#334155] hover:text-[#0F172A]'
              }`}
            >
              <Hand className="h-3.5 w-3.5" />
              <span>{t.viewer3d.tabHand}</span>
              {ht.handIssueDetected && (
                <span className="h-2 w-2 animate-pulse rounded-full bg-[#DC2626]" />
              )}
            </button>
          )}

          {exec.vitalsStress && cs && (
            <button
              type="button"
              onClick={() => onSelectAnatomyLayer('face', 'cardio')}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-extrabold transition ${
                anatomyView === 'face' && activeLayer === 'cardio'
                  ? 'bg-[#16A34A] text-white shadow-sm'
                  : isDark
                  ? 'text-slate-300 hover:text-white'
                  : 'text-[#334155] hover:text-[#0F172A]'
              }`}
            >
              <HeartPulse className="h-3.5 w-3.5" />
              <span>{t.viewer3d.tabCardio}</span>
            </button>
          )}
        </div>

        {/* 2. Strictly Module-Scoped Result Cards (ONLY Executed Modules Rendered!) */}
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {jaw && plain.jawText && plain.jawBadge && (
            <button
              type="button"
              onClick={() => onSelectAnatomyLayer('face', 'jaw')}
              className={`flex flex-col justify-between rounded-xl border p-3.5 text-left transition-all ${faceCardClass(
                'jaw'
              )}`}
            >
              <div className="flex items-center justify-between gap-2">
                <span
                  className={`flex items-center gap-1.5 text-xs font-extrabold ${
                    isDark ? 'text-amber-300' : 'text-[#B45309]'
                  }`}
                >
                  <ScanFace className="h-4 w-4 shrink-0" />
                  <span>{t.cards.jaw.title}</span>
                </span>
                <span
                  className={`rounded-full px-2.5 py-0.5 text-[11px] font-extrabold ${
                    !jaw.jawIssueDetected
                      ? isDark
                        ? 'bg-emerald-500/20 text-emerald-300'
                        : 'border border-[#86EFAC] bg-[#DCFCE7] text-[#15803D]'
                      : isDark
                      ? 'bg-amber-500/20 text-amber-300'
                      : 'border border-[#FCD34D] bg-[#FEF3C7] text-[#B45309]'
                  }`}
                >
                  {plain.jawBadge}
                </span>
              </div>
              <p
                className={`mt-2 text-xs leading-relaxed ${
                  isDark ? 'text-slate-200' : 'text-[#334155]'
                }`}
              >
                {plain.jawText}
              </p>
            </button>
          )}

          {anyFaceModule && plain.bioAgeText && plain.bioAgeBadge && (
            <button
              type="button"
              onClick={() => onSelectAnatomyLayer('face', exec.vitalsStress ? 'mental' : defaultFaceLayer)}
              className={`flex flex-col justify-between rounded-xl border p-3.5 text-left transition-all ${faceCardClass(
                exec.vitalsStress ? 'mental' : defaultFaceLayer
              )}`}
            >
              <div className="flex items-center justify-between gap-2">
                <span
                  className={`flex items-center gap-1.5 text-xs font-extrabold ${
                    isDark ? 'text-cyan-300' : 'text-[#0284C7]'
                  }`}
                >
                  <Sparkles className="h-4 w-4 shrink-0" />
                  <span>{t.cards.bioAge.title}</span>
                </span>
                <span
                  className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] font-extrabold ${
                    isDark
                      ? 'bg-emerald-500/20 text-emerald-300'
                      : 'border border-[#86EFAC] bg-[#DCFCE7] text-[#15803D]'
                  }`}
                >
                  {plain.bioAgeBadge}
                </span>
              </div>
              <p
                className={`mt-2 text-xs leading-relaxed ${
                  isDark ? 'text-slate-200' : 'text-[#334155]'
                }`}
              >
                {plain.bioAgeText}
              </p>
            </button>
          )}

          {ht && plain.handText && plain.handBadge && (
            <button
              type="button"
              onClick={() => onSelectAnatomyLayer('hand')}
              className={`flex flex-col justify-between rounded-xl border p-3.5 text-left transition-all ${handCardClass()}`}
            >
              <div className="flex items-center justify-between gap-2">
                <span
                  className={`flex items-center gap-1.5 text-xs font-extrabold ${
                    isDark ? 'text-emerald-400' : 'text-[#0D9488]'
                  }`}
                >
                  <Hand className="h-4 w-4 shrink-0" />
                  <span>
                    {t.cards.hand.title} ({handSideLabel})
                  </span>
                </span>
                <span
                  className={`rounded-full px-2.5 py-0.5 text-[11px] font-extrabold ${
                    !ht.handIssueDetected
                      ? isDark
                        ? 'bg-emerald-500/20 text-emerald-300'
                        : 'border border-[#86EFAC] bg-[#DCFCE7] text-[#15803D]'
                      : isDark
                      ? 'bg-rose-500/20 text-rose-300'
                      : 'border border-[#FCA5A5] bg-[#FEE2E2] text-[#991B1B]'
                  }`}
                >
                  {plain.handBadge}
                </span>
              </div>
              <p
                className={`mt-2 text-xs leading-relaxed ${
                  isDark ? 'text-slate-200' : 'text-[#334155]'
                }`}
              >
                {plain.handText}
              </p>
            </button>
          )}

          {(exec.jawTmj || exec.lowerLimbPain) && plain.painText && plain.painBadge && (
            <button
              type="button"
              onClick={() => onSelectAnatomyLayer('face', 'pain')}
              className={`flex flex-col justify-between rounded-xl border p-3.5 text-left transition-all ${faceCardClass(
                'pain'
              )}`}
            >
              <div className="flex items-center justify-between gap-2">
                <span
                  className={`flex items-center gap-1.5 text-xs font-extrabold ${
                    isDark ? 'text-rose-400' : 'text-[#DC2626]'
                  }`}
                >
                  <Activity className="h-4 w-4 shrink-0" />
                  <span>{t.cards.pain.title}</span>
                </span>
                <span
                  className={`rounded-full px-2.5 py-0.5 text-[11px] font-extrabold ${
                    pm.peakPSPI < 2.5 &&
                    (pm.neckDeltaPSPI ?? 0) < 1.0 &&
                    (pm.legDeltaPSPI ?? 0) < 1.0
                      ? isDark
                        ? 'bg-emerald-500/20 text-emerald-300'
                        : 'border border-[#86EFAC] bg-[#DCFCE7] text-[#15803D]'
                      : isDark
                      ? 'bg-amber-500/20 text-amber-300'
                      : 'border border-[#FCD34D] bg-[#FEF3C7] text-[#B45309]'
                  }`}
                >
                  {plain.painBadge}
                </span>
              </div>
              <p
                className={`mt-2 text-xs leading-relaxed ${
                  isDark ? 'text-slate-200' : 'text-[#334155]'
                }`}
              >
                {plain.painText}
              </p>
            </button>
          )}

          {asym && plain.neuroText && plain.neuroBadge && (
            <button
              type="button"
              onClick={() => onSelectAnatomyLayer('face', 'neuro')}
              className={`flex flex-col justify-between rounded-xl border p-3.5 text-left transition-all ${faceCardClass(
                'neuro'
              )}`}
            >
              <div className="flex items-center justify-between gap-2">
                <span
                  className={`flex items-center gap-1.5 text-xs font-extrabold ${
                    isDark ? 'text-cyan-400' : 'text-[#0284C7]'
                  }`}
                >
                  <Brain className="h-4 w-4 shrink-0" />
                  <span>{t.cards.neuro.title}</span>
                </span>
                <span
                  className={`rounded-full px-2.5 py-0.5 text-[11px] font-extrabold ${
                    asym.overallAsymmetryPct < 7.0
                      ? isDark
                        ? 'bg-emerald-500/20 text-emerald-300'
                        : 'border border-[#86EFAC] bg-[#DCFCE7] text-[#15803D]'
                      : isDark
                      ? 'bg-amber-500/20 text-amber-300'
                      : 'border border-[#FCD34D] bg-[#FEF3C7] text-[#B45309]'
                  }`}
                >
                  {plain.neuroBadge}
                </span>
              </div>
              <p
                className={`mt-2 text-xs leading-relaxed ${
                  isDark ? 'text-slate-200' : 'text-[#334155]'
                }`}
              >
                {plain.neuroText}
              </p>
            </button>
          )}

          {mv && plain.mentalText && plain.mentalBadge && (
            <button
              type="button"
              onClick={() => onSelectAnatomyLayer('face', 'mental')}
              className={`flex flex-col justify-between rounded-xl border p-3.5 text-left transition-all ${faceCardClass(
                'mental'
              )}`}
            >
              <div className="flex items-center justify-between gap-2">
                <span
                  className={`flex items-center gap-1.5 text-xs font-extrabold ${
                    isDark ? 'text-amber-400' : 'text-[#D97706]'
                  }`}
                >
                  <Waves className="h-4 w-4 shrink-0" />
                  <span>{t.cards.mental.title}</span>
                </span>
                <span
                  className={`rounded-full px-2.5 py-0.5 text-[11px] font-extrabold ${
                    mv.stressBurnoutIndex < 40
                      ? isDark
                        ? 'bg-emerald-500/20 text-emerald-300'
                        : 'border border-[#86EFAC] bg-[#DCFCE7] text-[#15803D]'
                      : isDark
                      ? 'bg-amber-500/20 text-amber-300'
                      : 'border border-[#FCD34D] bg-[#FEF3C7] text-[#B45309]'
                  }`}
                >
                  {plain.mentalBadge}
                </span>
              </div>
              <p
                className={`mt-2 text-xs leading-relaxed ${
                  isDark ? 'text-slate-200' : 'text-[#334155]'
                }`}
              >
                {plain.mentalText}
              </p>
            </button>
          )}

          {cs && plain.cardioText && plain.cardioBadge && (
            <button
              type="button"
              onClick={() => onSelectAnatomyLayer('face', 'cardio')}
              className={`flex flex-col justify-between rounded-xl border p-3.5 text-left transition-all ${faceCardClass(
                'cardio'
              )}`}
            >
              <div className="flex items-center justify-between gap-2">
                <span
                  className={`flex items-center gap-1.5 text-xs font-extrabold ${
                    isDark ? 'text-emerald-400' : 'text-[#16A34A]'
                  }`}
                >
                  <HeartPulse className="h-4 w-4 shrink-0" />
                  <span>{t.cards.cardio.title}</span>
                </span>
                <span
                  className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] font-extrabold ${
                    isDark
                      ? 'bg-emerald-500/20 text-emerald-300'
                      : 'border border-[#86EFAC] bg-[#DCFCE7] text-[#15803D]'
                  }`}
                >
                  {plain.cardioBadge}
                </span>
              </div>
              <p
                className={`mt-2 text-xs leading-relaxed ${
                  isDark ? 'text-slate-200' : 'text-[#334155]'
                }`}
              >
                {plain.cardioText}
              </p>
            </button>
          )}

          {oc && plain.ocularText && plain.ocularBadge && (
            <button
              type="button"
              onClick={() => onSelectAnatomyLayer('face', 'ocular')}
              className={`flex flex-col justify-between rounded-xl border p-3.5 text-left transition-all ${faceCardClass(
                'ocular'
              )}`}
            >
              <div className="flex items-center justify-between gap-2">
                <span
                  className={`flex items-center gap-1.5 text-xs font-extrabold ${
                    isDark ? 'text-sky-400' : 'text-[#0D9488]'
                  }`}
                >
                  <Eye className="h-4 w-4 shrink-0" />
                  <span>{t.cards.ocular.title}</span>
                </span>
                <span
                  className={`rounded-full px-2.5 py-0.5 text-[11px] font-extrabold ${
                    oc.blinkRatePerMin <= 17 &&
                    oc.blinkRatePerMin >= 9 &&
                    oc.nystagmusStatus === 'none'
                      ? isDark
                        ? 'bg-emerald-500/20 text-emerald-300'
                        : 'border border-[#86EFAC] bg-[#DCFCE7] text-[#15803D]'
                      : isDark
                      ? 'bg-cyan-500/20 text-cyan-300'
                      : 'border border-[#BAE6FD] bg-[#E0F2FE] text-[#0369A1]'
                  }`}
                >
                  {plain.ocularBadge}
                </span>
              </div>
              <p
                className={`mt-2 text-xs leading-relaxed ${
                  isDark ? 'text-slate-200' : 'text-[#334155]'
                }`}
              >
                {plain.ocularText}
              </p>
            </button>
          )}

          {result.physiology?.thermalVasomotor && plain.thermalText && plain.thermalBadge && (
            <button
              type="button"
              onClick={() => onSelectPluginOverlay?.('thermal')}
              className={`flex flex-col justify-between rounded-xl border p-3.5 text-left transition-all ${
                pluginOverlay === 'thermal'
                  ? isDark
                    ? 'border-orange-400 bg-orange-500/15 shadow-sm'
                    : 'border-[#EA580C] bg-[#FFF7ED] shadow-sm'
                  : isDark
                  ? 'border-slate-800 bg-slate-900/75 hover:border-slate-700'
                  : 'border-[#CBD5E1] bg-[#FFFFFF] hover:border-[#EA580C]'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span
                  className={`flex items-center gap-1.5 text-xs font-extrabold ${
                    isDark ? 'text-orange-400' : 'text-[#EA580C]'
                  }`}
                >
                  <Thermometer className="h-4 w-4 shrink-0" />
                  <span>{t.viewer3d.pluginOverlays.thermal}</span>
                </span>
                <span
                  className={`rounded-full px-2.5 py-0.5 text-[11px] font-extrabold ${
                    result.physiology.thermalVasomotor.status === 'normal'
                      ? isDark
                        ? 'bg-emerald-500/20 text-emerald-300'
                        : 'border border-[#86EFAC] bg-[#DCFCE7] text-[#15803D]'
                      : isDark
                      ? 'bg-orange-500/20 text-orange-300'
                      : 'border border-[#FDBA74] bg-[#FFEDD5] text-[#C2410C]'
                  }`}
                >
                  {plain.thermalBadge}
                </span>
              </div>
              <p
                className={`mt-2 text-xs leading-relaxed ${
                  isDark ? 'text-slate-200' : 'text-[#334155]'
                }`}
              >
                {plain.thermalText}
              </p>
            </button>
          )}

          {result.physiology?.lipAnalysis && plain.lipText && plain.lipBadge && (
            <button
              type="button"
              onClick={() => onSelectPluginOverlay?.('oral_lip')}
              className={`flex flex-col justify-between rounded-xl border p-3.5 text-left transition-all ${
                pluginOverlay === 'oral_lip'
                  ? isDark
                    ? 'border-rose-400 bg-rose-500/15 shadow-sm'
                    : 'border-[#E11D48] bg-[#FFF1F2] shadow-sm'
                  : isDark
                  ? 'border-slate-800 bg-slate-900/75 hover:border-slate-700'
                  : 'border-[#CBD5E1] bg-[#FFFFFF] hover:border-[#E11D48]'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span
                  className={`flex items-center gap-1.5 text-xs font-extrabold ${
                    isDark ? 'text-rose-400' : 'text-[#E11D48]'
                  }`}
                >
                  <Sparkles className="h-4 w-4 shrink-0" />
                  <span>{t.viewer3d.pluginOverlays.oral_lip}</span>
                </span>
                <span
                  className={`rounded-full px-2.5 py-0.5 text-[11px] font-extrabold ${
                    result.physiology.lipAnalysis.colorStatus === 'normal_rose' &&
                    !result.physiology.lipAnalysis.cheilitisFlag
                      ? isDark
                        ? 'bg-emerald-500/20 text-emerald-300'
                        : 'border border-[#86EFAC] bg-[#DCFCE7] text-[#15803D]'
                      : isDark
                      ? 'bg-rose-500/20 text-rose-300'
                      : 'border border-[#FDA4AF] bg-[#FFE4E6] text-[#BE123C]'
                  }`}
                >
                  {plain.lipBadge}
                </span>
              </div>
              <p
                className={`mt-2 text-xs leading-relaxed ${
                  isDark ? 'text-slate-200' : 'text-[#334155]'
                }`}
              >
                {plain.lipText}
              </p>
            </button>
          )}

          {result.physiology?.ocularEyelid && plain.eyelidText && plain.eyelidBadge && (
            <button
              type="button"
              onClick={() => onSelectPluginOverlay?.('ocular_eyelid')}
              className={`flex flex-col justify-between rounded-xl border p-3.5 text-left transition-all ${
                pluginOverlay === 'ocular_eyelid'
                  ? isDark
                    ? 'border-violet-400 bg-violet-500/15 shadow-sm'
                    : 'border-[#7C3AED] bg-[#F5F3FF] shadow-sm'
                  : isDark
                  ? 'border-slate-800 bg-slate-900/75 hover:border-slate-700'
                  : 'border-[#CBD5E1] bg-[#FFFFFF] hover:border-[#7C3AED]'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span
                  className={`flex items-center gap-1.5 text-xs font-extrabold ${
                    isDark ? 'text-violet-400' : 'text-[#7C3AED]'
                  }`}
                >
                  <Eye className="h-4 w-4 shrink-0" />
                  <span>{t.viewer3d.pluginOverlays.ocular_eyelid}</span>
                </span>
                <span
                  className={`rounded-full px-2.5 py-0.5 text-[11px] font-extrabold ${
                    result.physiology.ocularEyelid.eyelidStatus === 'normal' &&
                    !result.physiology.ocularEyelid.myokymiaFlag
                      ? isDark
                        ? 'bg-emerald-500/20 text-emerald-300'
                        : 'border border-[#86EFAC] bg-[#DCFCE7] text-[#15803D]'
                      : isDark
                      ? 'bg-violet-500/20 text-violet-300'
                      : 'border border-[#C4B5FD] bg-[#EDE9FE] text-[#6D28D9]'
                  }`}
                >
                  {plain.eyelidBadge}
                </span>
              </div>
              <p
                className={`mt-2 text-xs leading-relaxed ${
                  isDark ? 'text-slate-200' : 'text-[#334155]'
                }`}
              >
                {plain.eyelidText}
              </p>
            </button>
          )}

          {result.physiology?.facialEdema && plain.edemaText && plain.edemaBadge && (
            <button
              type="button"
              onClick={() => onSelectPluginOverlay?.('edema')}
              className={`flex flex-col justify-between rounded-xl border p-3.5 text-left transition-all ${
                pluginOverlay === 'edema'
                  ? isDark
                    ? 'border-cyan-400 bg-cyan-500/15 shadow-sm'
                    : 'border-[#0284C7] bg-[#F0F9FF] shadow-sm'
                  : isDark
                  ? 'border-slate-800 bg-slate-900/75 hover:border-slate-700'
                  : 'border-[#CBD5E1] bg-[#FFFFFF] hover:border-[#0284C7]'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span
                  className={`flex items-center gap-1.5 text-xs font-extrabold ${
                    isDark ? 'text-cyan-400' : 'text-[#0284C7]'
                  }`}
                >
                  <Droplets className="h-4 w-4 shrink-0" />
                  <span>{t.viewer3d.pluginOverlays.edema}</span>
                </span>
                <span
                  className={`rounded-full px-2.5 py-0.5 text-[11px] font-extrabold ${
                    result.physiology.facialEdema.severity === 'none'
                      ? isDark
                        ? 'bg-emerald-500/20 text-emerald-300'
                        : 'border border-[#86EFAC] bg-[#DCFCE7] text-[#15803D]'
                      : isDark
                      ? 'bg-amber-500/20 text-amber-300'
                      : 'border border-[#FCD34D] bg-[#FEF3C7] text-[#B45309]'
                  }`}
                >
                  {plain.edemaBadge}
                </span>
              </div>
              <p
                className={`mt-2 text-xs leading-relaxed ${
                  isDark ? 'text-slate-200' : 'text-[#334155]'
                }`}
              >
                {plain.edemaText}
              </p>
            </button>
          )}

          {result.physiology?.tremorAnalysis?.headTremor.tested &&
            plain.tremorText &&
            plain.tremorBadge && (
              <button
                type="button"
                onClick={() => onSelectPluginOverlay?.('tremor')}
                className={`flex flex-col justify-between rounded-xl border p-3.5 text-left transition-all ${
                  pluginOverlay === 'tremor'
                    ? isDark
                      ? 'border-teal-400 bg-teal-500/15 shadow-sm'
                      : 'border-[#0D9488] bg-[#F0FDFA] shadow-sm'
                    : isDark
                    ? 'border-slate-800 bg-slate-900/75 hover:border-slate-700'
                    : 'border-[#CBD5E1] bg-[#FFFFFF] hover:border-[#0D9488]'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span
                    className={`flex items-center gap-1.5 text-xs font-extrabold ${
                      isDark ? 'text-teal-400' : 'text-[#0D9488]'
                    }`}
                  >
                    <Activity className="h-4 w-4 shrink-0" />
                    <span>{t.viewer3d.pluginOverlays.tremor}</span>
                  </span>
                  <span
                    className={`rounded-full px-2.5 py-0.5 text-[11px] font-extrabold ${
                      result.physiology.tremorAnalysis.overallClass === 'normal_sway'
                        ? isDark
                          ? 'bg-emerald-500/20 text-emerald-300'
                          : 'border border-[#86EFAC] bg-[#DCFCE7] text-[#15803D]'
                        : result.physiology.tremorAnalysis.overallClass === 'enhanced_physiological'
                        ? isDark
                          ? 'bg-amber-500/20 text-amber-300'
                          : 'border border-[#FCD34D] bg-[#FEF3C7] text-[#B45309]'
                        : isDark
                        ? 'bg-rose-500/20 text-rose-300'
                        : 'border border-[#FDA4AF] bg-[#FFE4E6] text-[#BE123C]'
                    }`}
                  >
                    {plain.tremorBadge}
                  </span>
                </div>
                <p
                  className={`mt-2 text-xs leading-relaxed ${
                    isDark ? 'text-slate-200' : 'text-[#334155]'
                  }`}
                >
                  {plain.tremorText}
                </p>
              </button>
            )}

          {result.earAnalysis && (() => {
            const ear = result.earAnalysis;
            const earPlain = getEarPlainSummary(ear, lang);
            return (
              <button
                type="button"
                onClick={() => onSelectAnatomyLayer('face', 'jaw')}
                className={`flex min-w-0 flex-col justify-between rounded-xl border p-3.5 text-left transition-all ${faceCardClass(
                  'jaw'
                )}`}
              >
                <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
                  <span
                    className={`flex items-center gap-1.5 text-xs font-extrabold ${
                      isDark ? 'text-cyan-300' : 'text-[#0284C7]'
                    }`}
                  >
                    <Ear className="h-4 w-4 shrink-0" />
                    <span className="break-words">{earPlain.title}</span>
                  </span>
                  <span
                    className={`rounded-full px-2.5 py-0.5 text-[11px] font-extrabold ${
                      ear.earAlignmentStatus === 'balanced'
                        ? isDark
                          ? 'bg-emerald-500/20 text-emerald-300'
                          : 'border border-[#86EFAC] bg-[#DCFCE7] text-[#15803D]'
                        : isDark
                        ? 'bg-amber-500/20 text-amber-300'
                        : 'border border-[#FCD34D] bg-[#FEF3C7] text-[#B45309]'
                    }`}
                  >
                    {earPlain.badge}
                  </span>
                </div>
                <p
                  className={`mt-2 break-words text-xs leading-relaxed ${
                    isDark ? 'text-slate-200' : 'text-[#334155]'
                  }`}
                >
                  {earPlain.summary}
                </p>
                <div className="mt-2 flex flex-wrap items-center gap-1.5 font-mono text-[10px] opacity-85">
                  <span
                    className={`rounded px-1.5 py-0.5 ${
                      isDark ? 'bg-slate-800 text-cyan-200' : 'bg-slate-100 text-slate-700'
                    }`}
                  >
                    TMJ L/R: {ear.leftEarToTmjMm}/{ear.rightEarToTmjMm} mm
                  </span>
                  <span
                    className={`rounded px-1.5 py-0.5 ${
                      isDark ? 'bg-slate-800 text-slate-200' : 'bg-slate-100 text-slate-700'
                    }`}
                  >
                    {lang === 'uz' ? 'Poza' : lang === 'ru' ? 'Сдвиг' : 'Shift'}:{' '}
                    {ear.headPostureShiftPct}%
                  </span>
                  {(ear.leftProfileCaptured || ear.rightProfileCaptured) && (
                    <span
                      className={`rounded px-1.5 py-0.5 ${
                        isDark
                          ? 'bg-emerald-500/15 text-emerald-300'
                          : 'bg-emerald-50 text-emerald-700'
                      }`}
                    >
                      {lang === 'uz'
                        ? `Profil: ${ear.leftProfileCaptured ? 'Chap' : ''}${ear.leftProfileCaptured && ear.rightProfileCaptured ? '+' : ''}${ear.rightProfileCaptured ? 'O‘ng' : ''}`
                        : lang === 'ru'
                        ? `Профиль: ${ear.leftProfileCaptured ? 'Лев' : ''}${ear.leftProfileCaptured && ear.rightProfileCaptured ? '+' : ''}${ear.rightProfileCaptured ? 'Прав' : ''}`
                        : `Profile: ${ear.leftProfileCaptured ? 'L' : ''}${ear.leftProfileCaptured && ear.rightProfileCaptured ? '+' : ''}${ear.rightProfileCaptured ? 'R' : ''}`}
                    </span>
                  )}
                </div>
              </button>
            );
          })()}
        </div>

        {(result.physiology?.crossBiomarkers ?? []).some((cb) => cb.triggered) && (
          <div className="space-y-2">
            {(result.physiology?.crossBiomarkers ?? [])
              .filter((cb) => cb.triggered)
              .map((cb) => (
                <div
                  key={cb.ruleId}
                  className={`flex items-start gap-2.5 rounded-xl border p-3 text-xs ${
                    cb.severity === 'high'
                      ? isDark
                        ? 'border-rose-500/50 bg-rose-500/12 text-rose-100'
                        : 'border-[#DC2626]/40 bg-[#FEF2F2] text-[#7F1D1D]'
                      : isDark
                      ? 'border-amber-500/50 bg-amber-500/12 text-amber-100'
                      : 'border-[#D97706]/40 bg-[#FFFBEB] text-[#78350F]'
                  }`}
                >
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                  <div className="min-w-0">
                    <div className="font-extrabold">{cb.userTitle}</div>
                    <p className="mt-0.5 leading-relaxed opacity-95">{cb.userSummary}</p>
                  </div>
                </div>
              ))}
          </div>
        )}

        {/* 2.5 Embedded Micro-Signal & Optical-Flow Deep Telemetry Card (Scoped to Executed Stages) */}
        {result.microSignals && (
          <div
            className={`rounded-xl border p-4 ${
              isDark
                ? 'border-violet-500/35 bg-gradient-to-br from-slate-950/90 via-slate-900/90 to-violet-950/25'
                : 'border-[#C4B5FD] bg-gradient-to-br from-[#FFFFFF] to-[#F5F3FF]'
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <Activity
                  className={`h-4 w-4 ${isDark ? 'text-violet-400' : 'text-[#7C3AED]'}`}
                />
                <h3 className="text-xs font-extrabold tracking-tight sm:text-sm">
                  {lang === 'uz'
                    ? 'Mikro-Signal va Optik-Oqim Chuqur Tahlili'
                    : lang === 'ru'
                    ? 'Глубокий Анализ Микро-Сигналов и Оптического Потока'
                    : 'Embedded Micro-Signal & Optical-Flow Deep Analysis'}
                </h3>
                <span
                  className={`rounded-full border px-2 py-0.5 font-mono text-[10px] font-bold ${
                    isDark
                      ? 'border-violet-500/40 bg-violet-500/15 text-violet-300'
                      : 'border-[#A78BFA] bg-[#EDE9FE] text-[#6D28D9]'
                  }`}
                >
                  {result.microSignals.opticalFlowUsed
                    ? 'SOFP Farneback + 30FPS'
                    : '30FPS Micro-Kinematic'}
                </span>
              </div>

              {scanReplayUrl && (
                <button
                  type="button"
                  onClick={() => setShowMicroReplay((prev) => !prev)}
                  className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11px] font-bold transition ${
                    showMicroReplay
                      ? 'border-violet-500 bg-violet-600 text-white'
                      : isDark
                      ? 'border-violet-500/40 bg-violet-500/10 text-violet-300 hover:bg-violet-500/20'
                      : 'border-[#7C3AED]/40 bg-white text-[#6D28D9] hover:bg-[#EDE9FE]'
                  }`}
                >
                  <Film className="h-3.5 w-3.5" />
                  <span>
                    {lang === 'uz'
                      ? showMicroReplay
                        ? 'Replay yopish'
                        : 'Sekinlashtirilgan Replay (0.5x)'
                      : lang === 'ru'
                      ? showMicroReplay
                        ? 'Скрыть повтор'
                        : 'Замедленный повтор (0.5x)'
                      : showMicroReplay
                      ? 'Hide Replay'
                      : 'Slow-Mo Replay (0.5x)'}
                  </span>
                </button>
              )}
            </div>

            {/* 4 Concrete Clinical Micro-KPIs */}
            <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
              {(exec.jawTmj || exec.handTremor || exec.lowerLimbPain) && (
                <div
                  className={`rounded-lg border px-2.5 py-2 ${
                    isDark ? 'border-slate-800 bg-slate-950/75' : 'border-slate-200 bg-white'
                  }`}
                >
                  <div className="text-[10px] font-bold opacity-65">
                    {lang === 'uz'
                      ? 'Og‘riq mikro-refleksi'
                      : lang === 'ru'
                      ? 'Микро-рефлекс боли'
                      : 'Pain Micro-Flinch'}
                  </div>
                  <div
                    className={`mt-0.5 font-mono text-sm font-extrabold ${
                      result.microSignals.painMicroFlinchCount > 0
                        ? 'text-amber-400'
                        : 'text-emerald-400'
                    }`}
                  >
                    {result.microSignals.painMicroFlinchCount > 0
                      ? `${result.microSignals.painMicroFlinchCount} (${result.microSignals.painMicroFlinchPeakMs ?? 240} ms)`
                      : lang === 'uz'
                      ? '0 (Me’yor)'
                      : lang === 'ru'
                      ? '0 (Норма)'
                      : '0 (Clear)'}
                  </div>
                </div>
              )}

              {exec.faceSymmetry && result.microSignals.bilateralOnsetLatencyMs !== null && (
                <div
                  className={`rounded-lg border px-2.5 py-2 ${
                    isDark ? 'border-slate-800 bg-slate-950/75' : 'border-slate-200 bg-white'
                  }`}
                >
                  <div className="text-[10px] font-bold opacity-65">
                    {lang === 'uz'
                      ? 'Mushak sinxronligi (ms)'
                      : lang === 'ru'
                      ? 'Задержка ЧМН VII'
                      : 'CN VII Onset Δ'}
                  </div>
                  <div
                    className={`mt-0.5 font-mono text-sm font-extrabold ${
                      result.microSignals.bilateralOnsetLatencyMs >= 85
                        ? 'text-amber-400'
                        : 'text-emerald-400'
                    }`}
                  >
                    {result.microSignals.bilateralOnsetLatencyMs} ms
                  </div>
                </div>
              )}

              {(exec.vitalsStress || exec.eyesPupils) && (
                <div
                  className={`rounded-lg border px-2.5 py-2 ${
                    isDark ? 'border-slate-800 bg-slate-950/75' : 'border-slate-200 bg-white'
                  }`}
                >
                  <div className="text-[10px] font-bold opacity-65">
                    {lang === 'uz'
                      ? 'Avtonom mikro-zo‘riqish'
                      : lang === 'ru'
                      ? 'Микро-напряжение'
                      : 'Autonomic Tension'}
                  </div>
                  <div
                    className={`mt-0.5 font-mono text-sm font-extrabold ${
                      result.microSignals.autonomicMicroTensionIndex >= 62
                        ? 'text-rose-400'
                        : result.microSignals.autonomicMicroTensionIndex >= 42
                        ? 'text-amber-400'
                        : 'text-cyan-400'
                    }`}
                  >
                    {result.microSignals.autonomicMicroTensionIndex}/100
                  </div>
                </div>
              )}

              <div
                className={`rounded-lg border px-2.5 py-2 ${
                  isDark ? 'border-slate-800 bg-slate-950/75' : 'border-slate-200 bg-white'
                }`}
              >
                <div className="text-[10px] font-bold opacity-65">
                  {lang === 'uz'
                    ? 'Sinxron mikro-hodisalar'
                    : lang === 'ru'
                    ? 'Синхр. всплески'
                    : 'Cross-Modal Sync'}
                </div>
                <div className="mt-0.5 font-mono text-sm font-extrabold text-violet-400">
                  {result.microSignals.crossModalSyncCount}{' '}
                  <span className="text-[10px] font-semibold opacity-70">
                    ({result.microSignals.events.length} ev)
                  </span>
                </div>
              </div>
            </div>

            {/* Concrete Plain-Language + Click-to-Replay Insights */}
            {result.microSignals.insights.length > 0 && (
              <div className="mt-3 space-y-2">
                {result.microSignals.insights.map((ins) => {
                  const sevCls =
                    ins.severity === 'high'
                      ? isDark
                        ? 'border-rose-500/45 bg-rose-500/10'
                        : 'border-rose-300 bg-rose-50/80'
                      : ins.severity === 'moderate' || ins.severity === 'mild'
                      ? isDark
                        ? 'border-amber-500/45 bg-amber-500/10'
                        : 'border-amber-300 bg-amber-50/80'
                      : isDark
                      ? 'border-slate-800 bg-slate-950/65'
                      : 'border-slate-200 bg-white';
                  return (
                    <div
                      key={ins.id}
                      className={`flex flex-wrap items-start justify-between gap-2 rounded-lg border px-3 py-2 text-xs ${sevCls}`}
                    >
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-1.5 font-extrabold">
                          <span>{ins.title}</span>
                          {ins.stageKey && (
                            <span
                              className={`rounded px-1.5 py-0.5 font-mono text-[9px] font-bold ${
                                isDark
                                  ? 'bg-slate-800 text-cyan-300'
                                  : 'bg-slate-100 text-slate-700'
                              }`}
                            >
                              {getMicroStageLabel(ins.stageKey, lang)}
                            </span>
                          )}
                          <span className="font-mono text-[10px] opacity-60">
                            {ins.confidencePct}%
                          </span>
                        </div>
                        <p className="mt-0.5 leading-relaxed opacity-90">{ins.plainSummary}</p>
                      </div>

                      {scanReplayUrl && typeof ins.timestampSec === 'number' && (
                        <button
                          type="button"
                          onClick={() =>
                            jumpToMicroMoment(ins.timestampSec!, ins.title, 0.5)
                          }
                          className={`flex shrink-0 items-center gap-1 rounded-lg border px-2 py-1 font-mono text-[10px] font-extrabold transition ${
                            isDark
                              ? 'border-cyan-500/40 bg-cyan-500/15 text-cyan-300 hover:bg-cyan-500/25'
                              : 'border-[#0284C7]/40 bg-[#E0F2FE] text-[#0369A1]'
                          }`}
                        >
                          <Play className="h-3 w-3 fill-current" />
                          <span>{ins.timestampSec.toFixed(1)}s</span>
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>
            )}

            {/* Expandable Micro-Moment Slow-Mo Video Replay & Clickable Event Capsules */}
            {showMicroReplay && scanReplayUrl && (
              <div
                className={`mt-3 space-y-2.5 rounded-xl border p-3 ${
                  isDark ? 'border-slate-800 bg-slate-950/90' : 'border-slate-200 bg-white'
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono text-[11px] font-bold text-cyan-400">
                    {activeReplayLabel ||
                      (lang === 'uz'
                        ? 'Skaner sekinlashtirilgan videosi'
                        : lang === 'ru'
                        ? 'Замедленная запись сканирования'
                        : 'Recorded Scan Slow-Mo Replay')}
                  </span>
                  <div className="flex items-center gap-1">
                    {[0.25, 0.5, 1].map((r) => (
                      <button
                        key={r}
                        type="button"
                        onClick={() => {
                          setReplayRate(r);
                          if (replayVideoRef.current) replayVideoRef.current.playbackRate = r;
                        }}
                        className={`rounded px-2 py-0.5 font-mono text-[10px] font-bold ${
                          replayRate === r
                            ? 'bg-violet-600 text-white'
                            : isDark
                            ? 'bg-slate-800 text-slate-300'
                            : 'bg-slate-100 text-slate-700'
                        }`}
                      >
                        {r}x
                      </button>
                    ))}
                  </div>
                </div>

                <video
                  ref={replayVideoRef}
                  src={scanReplayUrl}
                  controls
                  playsInline
                  className="max-h-56 w-full rounded-lg border border-slate-800 bg-black object-contain"
                />

                {result.microSignals.events.length > 0 && (
                  <div className="flex flex-wrap gap-1.5">
                    {result.microSignals.events.slice(0, 12).map((ev, idx) => (
                      <button
                        key={`${ev.track}-${ev.timestamp_start}-${idx}`}
                        type="button"
                        onClick={() =>
                          jumpToMicroMoment(
                            ev.timestamp_start,
                            `${ev.track} • ${ev.feature_name} (${ev.onset_sec.toFixed(2)}s→${ev.apex_sec.toFixed(2)}s→${ev.offset_sec.toFixed(2)}s)`,
                            replayRate
                          )
                        }
                        className={`rounded-md border px-2 py-1 font-mono text-[10px] font-bold transition ${
                          isDark
                            ? 'border-slate-700 bg-slate-900 text-slate-200 hover:border-violet-400'
                            : 'border-slate-200 bg-slate-50 text-slate-800 hover:border-violet-500'
                        }`}
                      >
                        <span className="text-violet-400">{ev.track}</span>{' '}
                        <span>{ev.timestamp_start.toFixed(2)}s</span>{' '}
                        <span className="opacity-65">({Math.round(ev.duration * 1000)}ms)</span>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}

            <div className="mt-2.5 flex items-center gap-1.5 text-[10px] opacity-65">
              <ShieldCheck className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
              <span>{result.microSignals.disclaimer}</span>
            </div>
          </div>
        )}

        {/* 3. Plain-Language Diagnosis & Home Care Guide */}
        <div
          className={`rounded-xl border p-4 sm:p-5 ${
            isDark
              ? 'border-cyan-500/35 bg-slate-950/85'
              : 'border-[#CBD5E1] bg-[#F8FAFC]'
          }`}
        >
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <Sparkles className={`h-4 w-4 ${isDark ? 'text-cyan-400' : 'text-[#0284C7]'}`} />
              <h3 className="text-sm font-extrabold">{t.report.llmSectionTitle}</h3>
              <span
                className={`rounded-full px-2.5 py-0.5 font-mono text-[10px] font-bold ${
                  result.isLiveAI
                    ? isDark
                      ? 'bg-emerald-500/20 text-emerald-400'
                      : 'border border-[#86EFAC] bg-[#DCFCE7] text-[#15803D]'
                    : isDark
                    ? 'bg-cyan-500/15 text-cyan-300'
                    : 'border border-[#BAE6FD] bg-[#E0F2FE] text-[#0369A1]'
                }`}
              >
                {result.llmProviderUsed || t.report.offlineFallbackBadge}
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={onOpenSettings}
                className={`flex items-center gap-1 rounded-lg border px-2.5 py-1 text-[11px] font-bold transition ${
                  llmSettings.apiKey
                    ? isDark
                      ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-400'
                      : 'border-[#16A34A]/45 bg-[#DCFCE7] text-[#15803D]'
                    : isDark
                    ? 'border-cyan-500/40 bg-cyan-500/10 text-cyan-300'
                    : 'border-[#0284C7] bg-[#FFFFFF] text-[#0284C7] hover:bg-[#E0F2FE]'
                }`}
              >
                <KeyRound className="h-3 w-3" />
                <span>{t.header.apiSettings}</span>
              </button>

              {llmSettings.apiKey && (
                <button
                  type="button"
                  disabled={isGeneratingLLM}
                  onClick={onRegenerateLLM}
                  className="flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-[#0284C7] to-[#0D9488] px-3 py-1 text-[11px] font-extrabold text-white shadow transition hover:brightness-110 disabled:opacity-50"
                >
                  <RefreshCw className={`h-3 w-3 ${isGeneratingLLM ? 'animate-spin' : ''}`} />
                  <span>{t.report.generateAiReport}</span>
                </button>
              )}
            </div>
          </div>

          {!result.isLiveAI && !isGeneratingLLM && (
            <div
              className={`mb-3 flex items-center gap-2 rounded-lg border px-3 py-2 text-xs font-medium ${
                isDark
                  ? 'border-slate-700/70 bg-slate-900/70 text-slate-300'
                  : 'border-[#CBD5E1] bg-[#FFFFFF] text-[#334155]'
              }`}
            >
              <Info className={`h-3.5 w-3.5 shrink-0 ${isDark ? 'text-cyan-400' : 'text-[#0284C7]'}`} />
              <span>{t.report.offlineCalmNotice}</span>
            </div>
          )}

          {isGeneratingLLM && (
            <div
              className={`mb-3 flex items-center gap-3 rounded-xl border px-4 py-2.5 text-xs font-bold ${
                isDark
                  ? 'border-cyan-500/40 bg-cyan-500/10 text-cyan-300'
                  : 'border-[#0284C7]/40 bg-[#E0F2FE] text-[#0369A1]'
              }`}
            >
              <Loader2 className="h-4 w-4 shrink-0 animate-spin" />
              <span>{t.report.generatingAi}</span>
            </div>
          )}

          <div className="space-y-1">
            {renderClinicalMarkdown(effectiveReportMarkdown, isDark)}
          </div>

          <div
            className={`mt-4 flex items-center gap-1.5 border-t pt-2.5 text-[11px] font-medium ${
              isDark
                ? 'border-slate-700/40 text-slate-400'
                : 'border-[#CBD5E1] text-[#334155]'
            }`}
          >
            <ShieldCheck className={`h-3.5 w-3.5 ${isDark ? 'text-emerald-400' : 'text-[#16A34A]'}`} />
            <Lock className={`h-3 w-3 ${isDark ? 'text-emerald-400' : 'text-[#16A34A]'}`} />
            <span>{t.report.privacyNotice}</span>
          </div>
        </div>

        {/* 4. Collapsible "Shifokorlar uchun texnik raqamlar (Medical Data)" Drawer */}
        <div
          className={`rounded-xl border transition-colors ${
            isDark
              ? 'border-slate-800 bg-slate-950/70'
              : 'border-[#CBD5E1] bg-[#F8FAFC]'
          }`}
        >
          <button
            type="button"
            onClick={() => setShowDoctorDrawer((prev) => !prev)}
            className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left"
          >
            <div className="flex items-center gap-2.5">
              <Stethoscope
                className={`h-4 w-4 shrink-0 ${isDark ? 'text-cyan-400' : 'text-[#0284C7]'}`}
              />
              <div>
                <div className="text-xs font-extrabold">{t.report.doctorDrawerTitle}</div>
                <div
                  className={`text-[11px] font-medium ${
                    isDark ? 'text-slate-400' : 'text-[#334155]'
                  }`}
                >
                  {t.report.doctorDrawerSub}
                </div>
              </div>
            </div>
            {showDoctorDrawer ? (
              <ChevronUp className="h-4 w-4 shrink-0" />
            ) : (
              <ChevronDown className="h-4 w-4 shrink-0" />
            )}
          </button>

          {showDoctorDrawer && (
            <div
              className={`space-y-3 border-t px-4 py-3.5 ${
                isDark ? 'border-slate-800' : 'border-[#CBD5E1]'
              }`}
            >
              {/* Differential Condition Hypotheses with Probability Percentages (%) */}
              <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                {differentials.map((item) => {
                  const isElev = item.severity === 'elevated';
                  const isMod = item.severity === 'moderate';
                  const barColor = isElev
                    ? 'bg-rose-500'
                    : isMod
                    ? 'bg-amber-500'
                    : 'bg-cyan-500';
                  const pctColor = isElev
                    ? isDark
                      ? 'text-rose-400'
                      : 'text-[#DC2626]'
                    : isMod
                    ? isDark
                      ? 'text-amber-300'
                      : 'text-[#D97706]'
                    : isDark
                    ? 'text-cyan-300'
                    : 'text-[#0284C7]';

                  return (
                    <div key={item.id} className={techBoxCls}>
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <div className="text-xs font-extrabold leading-snug">
                            {item.conditionTitle}
                          </div>
                          <div
                            className={`mt-0.5 font-mono text-[10px] ${
                              isDark ? 'text-slate-400' : 'text-[#475569]'
                            }`}
                          >
                            ICD-10: {item.icdCode} • {item.specialist}
                          </div>
                        </div>
                        <span className={`shrink-0 font-mono text-sm font-black ${pctColor}`}>
                          {item.probabilityPct}%
                        </span>
                      </div>

                      <div
                        className={`mt-2 h-1.5 w-full overflow-hidden rounded-full ${
                          isDark ? 'bg-slate-800' : 'bg-slate-200'
                        }`}
                      >
                        <div
                          className={`h-full rounded-full transition-all ${barColor}`}
                          style={{ width: `${item.probabilityPct}%` }}
                        />
                      </div>

                      <div
                        className={`mt-1.5 font-mono text-[10px] ${
                          isDark ? 'text-slate-300' : 'text-[#334155]'
                        }`}
                      >
                        {item.evidenceDrivers}
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="grid grid-cols-1 gap-2.5 font-mono text-[11px] sm:grid-cols-2">
                {jaw && (
                  <div className={techBoxCls}>
                    <div className={`font-sans text-[11px] font-extrabold ${isDark ? 'text-amber-300' : 'text-[#B45309]'}`}>
                      3D Jaw / TMJ, Sagittal Chin & Orbital Profile
                    </div>
                    <div className="mt-1 space-y-0.5">
                      <div>Chin Deviation: <strong>{jaw.chinDeviationMm} mm ({jaw.chinDeviationPct}% • {jaw.deviationSide})</strong></div>
                      <div>Sagittal Profile: <strong>{jaw.sagittalProfile ?? 'orthognathic'} ({(jaw.sagittalChinMm ?? 0) >= 0 ? '+' : ''}{jaw.sagittalChinMm ?? 0} mm)</strong></div>
                      <div>Mandibular Sym: <strong>{jaw.mandibularSymmetryPct}%</strong> • TMJ Strain: <strong>{jaw.tmjTensionIndex}/100</strong></div>
                      <div>
                        Eye-Socket Depth: <strong>{(result.faceAnatomy3D?.eyeSocketDepthRatio ?? -0.038).toFixed(3)} ({result.faceAnatomy3D?.eyeProminenceClass ?? 'balanced'})</strong> • Lip Fullness: <strong>{(result.faceAnatomy3D?.lipFullnessRatio ?? 0.25).toFixed(2)}</strong>
                      </div>
                    </div>
                  </div>
                )}

                {ht && (
                  <div className={techBoxCls}>
                    <div className={`font-sans text-[11px] font-extrabold ${isDark ? 'text-emerald-400' : 'text-[#0D9488]'}`}>
                      {handSideLabel} Nerve & Postural Tremor (4–12 Hz)
                    </div>
                    <div className="mt-1 space-y-0.5">
                      <div>{handSideLabel} Stability: <strong>{`${ht.stabilityScore} / 100`}</strong> • Peak: <strong>{ht.dominantFreqHz} Hz</strong></div>
                      <div>Postural Drift: <strong>{ht.posturalDriftPct}%</strong> • Class: <strong>{ht.classification}</strong></div>
                      <div>Bands: 4–6Hz {ht.band4to6PowerPct}% • 6–9Hz {ht.band6to9PowerPct}% • 8–12Hz {ht.band8to12PowerPct}%</div>
                    </div>
                  </div>
                )}

                {(exec.jawTmj || exec.lowerLimbPain) && (
                  <div className={techBoxCls}>
                    <div className={`font-sans text-[11px] font-extrabold ${isDark ? 'text-rose-400' : 'text-[#DC2626]'}`}>
                      Nociceptive Pain & Movement Reflex (PSPI)
                    </div>
                    <div className="mt-1 space-y-0.5">
                      <div>Resting PSPI: <strong>{`${pm.restingPSPI.toFixed(1)} / 10`}</strong> • Peak: <strong>{`${pm.peakPSPI.toFixed(1)} / 10`}</strong></div>
                      {pm.neckDeltaPSPI !== null && (
                        <div>Neck/Jaw ΔPSPI: <strong>+{pm.neckDeltaPSPI.toFixed(1)}</strong> • Cervical ROM: <strong>{pm.cervicalRomDeg ?? 56}°</strong></div>
                      )}
                      {pm.legDeltaPSPI !== null && (
                        <div>Leg/Lumbar ΔPSPI: <strong>+{pm.legDeltaPSPI.toFixed(1)}</strong> • Axial Impulse: <strong>{pm.axialLegJoltScore ?? 0}/100</strong></div>
                      )}
                    </div>
                  </div>
                )}

                {mv && cs && (
                  <div className={techBoxCls}>
                    <div className={`font-sans text-[11px] font-extrabold ${isDark ? 'text-cyan-400' : 'text-[#0284C7]'}`}>
                      Biological Age, Vibra & rPPG Cardio
                    </div>
                    <div className="mt-1 space-y-0.5">
                      <div>Age Bracket: <strong>{ageRangeStr} yrs</strong> • Vitality: <strong>{vitPct}%</strong> (Skin {ba.skinSmoothnessPct ?? 91}%)</div>
                      <div>Stress / Burnout: <strong>{`${mv.stressBurnoutIndex} / 100`}</strong> • Vibra: <strong>{mv.dominantFreqHz} Hz ({mv.vibraEnergyIndex})</strong></div>
                      <div>rPPG: <strong>{cs.heartRateBpm} BPM</strong> • HRV RMSSD: <strong>{cs.hrvRmssdMs} ms</strong></div>
                      <div>Lip SpO2 Proxy: <strong>~{cs.lipOxygenationPct ?? 98}%</strong> • Skin EI: <strong>{cs.erythemaIndex}</strong></div>
                    </div>
                  </div>
                )}

                {(asym || oc || anyFaceModule) && (
                  <div className={techBoxCls}>
                    <div className={`font-sans text-[11px] font-extrabold ${isDark ? 'text-emerald-400' : 'text-[#0D9488]'}`}>
                      {[
                        asym ? 'CN VII Neurology' : null,
                        oc ? 'Ocular' : null,
                        'FACS AUs',
                      ]
                        .filter(Boolean)
                        .join(', ')}
                    </div>
                    <div className="mt-1 space-y-0.5">
                      {!mv && anyFaceModule && (
                        <div>Age Bracket: <strong>{ageRangeStr} yrs</strong> • Vitality: <strong>{vitPct}%</strong></div>
                      )}
                      {asym && (
                        <div>CN VII Diff: <strong>{asym.overallAsymmetryPct.toFixed(1)}%</strong> (Smile {asym.smileAsymmetryPct.toFixed(1)}%, Brow {asym.browAsymmetryPct.toFixed(1)}%)</div>
                      )}
                      {oc && (
                        <div>Pupil L/R Diff: <strong>{oc.anisocoriaDiffPct.toFixed(1)}%</strong> • Gaze: <strong>{oc.gazeStabilityPct}%</strong> • Blink: <strong>{oc.blinkRatePerMin}/m</strong></div>
                      )}
                      <div className="pt-0.5 text-[10px]">
                        {(Object.keys(result.peakAUs) as Array<keyof ActionUnits>)
                          .map((k) => `${k}:${result.peakAUs[k].toFixed(1)}`)
                          .join(' • ')}
                      </div>
                    </div>
                  </div>
                )}

                {result.physiology && (
                  <div className={techBoxCls}>
                    <div
                      className={`font-sans text-[11px] font-extrabold ${
                        isDark ? 'text-violet-300' : 'text-[#6D28D9]'
                      }`}
                    >
                      BioFace3D Physiological Telemetry
                    </div>
                    <div className="mt-1 space-y-0.5">
                      {result.physiology.thermalVasomotor && (
                        <div>
                          Thermal Proxy:{' '}
                          <strong>
                            ~{result.physiology.thermalVasomotor.estimatedTempC.toFixed(1)}°C (
                            {result.physiology.thermalVasomotor.deltaFromBaselineC >= 0 ? '+' : ''}
                            {result.physiology.thermalVasomotor.deltaFromBaselineC.toFixed(1)}°C)
                          </strong>{' '}
                          • a* {result.physiology.thermalVasomotor.rednessIndexA} • Sclera b*{' '}
                          {result.physiology.thermalVasomotor.jaundiceScleraB}
                        </div>
                      )}
                      {result.physiology.lipAnalysis && (
                        <div>
                          Lip Lab:{' '}
                          <strong>{result.physiology.lipAnalysis.colorStatus}</strong> • B/R{' '}
                          {result.physiology.lipAnalysis.cyanosisBlueRedRatio.toFixed(2)} • Tilt{' '}
                          {result.physiology.lipAnalysis.commissureDroopDeg}° • Dry{' '}
                          {result.physiology.lipAnalysis.drynessScorePct}%
                        </div>
                      )}
                      {result.physiology.ocularEyelid && (
                        <div>
                          Eyelid:{' '}
                          <strong>
                            {result.physiology.ocularEyelid.rightFissureMm}/
                            {result.physiology.ocularEyelid.leftFissureMm} mm
                          </strong>{' '}
                          • Close {result.physiology.ocularEyelid.peakClosingVelocityMmS} mm/s •
                          Myokymia{' '}
                          {result.physiology.ocularEyelid.myokymiaFlag
                            ? `${result.physiology.ocularEyelid.eyelidMyokymiaHz} Hz`
                            : '0 Hz'}{' '}
                          • Drift {result.physiology.ocularEyelid.ocularDriftDegPerSec}°/s
                        </div>
                      )}
                      {result.physiology.facialEdema && (
                        <div>
                          Edema:{' '}
                          <strong>
                            {result.physiology.facialEdema.edemaScorePct}% (
                            {result.physiology.facialEdema.severity})
                          </strong>{' '}
                          • Periorb {result.physiology.facialEdema.periorbitalPuffinessPct}% • Malar{' '}
                          {result.physiology.facialEdema.malarSwellingPct}%
                        </div>
                      )}
                      <div>
                        Tremor FFT:{' '}
                        <strong>
                          Head {result.physiology.tremorAnalysis.headTremor.dominantFreqHz} Hz (
                          {result.physiology.tremorAnalysis.headTremor.bandClass})
                        </strong>
                        {result.physiology.tremorAnalysis.limbTremor.tested && (
                          <>
                            {' '}
                            • Limb{' '}
                            <strong>
                              {result.physiology.tremorAnalysis.limbTremor.dominantFreqHz} Hz (
                              {result.physiology.tremorAnalysis.limbTremor.bandClass})
                            </strong>
                          </>
                        )}
                      </div>
                    </div>
                  </div>
                )}

                {(result.earAnalysis || result.depthRelief) && (
                  <div className={techBoxCls}>
                    <div
                      className={`font-sans text-[11px] font-extrabold ${
                        isDark ? 'text-cyan-300' : 'text-[#0284C7]'
                      }`}
                    >
                      Ear (Quloq) Biomechanics &amp; Depth Anything V2 Relief
                    </div>
                    <div className="mt-1 space-y-0.5">
                      {result.earAnalysis && (
                        <>
                          <div>
                            Ear-to-TMJ:{' '}
                            <strong>
                              L {result.earAnalysis.leftEarToTmjMm} mm / R{' '}
                              {result.earAnalysis.rightEarToTmjMm} mm (Δ{' '}
                              {result.earAnalysis.earToTmjAsymmetryPct}%)
                            </strong>
                          </div>
                          <div>
                            Inter-Auricular Tilt:{' '}
                            <strong>{result.earAnalysis.interAuricularTiltDeg}°</strong> • Posture
                            Shift: <strong>{result.earAnalysis.headPostureShiftPct}%</strong> •
                            Height Ratio: <strong>{result.earAnalysis.earHeightRatio}</strong>
                          </div>
                          <div>
                            Profile Capture:{' '}
                            <strong>
                              L:{result.earAnalysis.leftProfileCaptured ? 'Yes' : 'No'} / R:
                              {result.earAnalysis.rightProfileCaptured ? 'Yes' : 'No'}
                            </strong>{' '}
                            • Biometric Sig: <strong>8-D Active</strong>
                          </div>
                        </>
                      )}
                      {result.depthRelief && (
                        <div>
                          Depth Engine: <strong>{result.depthRelief.engine}</strong> • Contrast:{' '}
                          <strong>{result.depthRelief.reliefContrast}</strong>
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {result.microSignals && (
                  <div className={techBoxCls}>
                    <div
                      className={`font-sans text-[11px] font-extrabold ${
                        isDark ? 'text-cyan-300' : 'text-[#0369A1]'
                      }`}
                    >
                      Micro-Signal &amp; Farneback Optical-Flow Telemetry ({result.microSignals.engine})
                    </div>
                    <div className="mt-1 space-y-1">
                      <div>
                        Duration: <strong>{result.microSignals.durationSec}s</strong> • Frames:{' '}
                        <strong>{result.microSignals.framesAnalyzed}</strong> @{' '}
                        {result.microSignals.analyzedFps}fps • Events:{' '}
                        <strong>{result.microSignals.events.length}</strong> • Cross-Sync:{' '}
                        <strong>{result.microSignals.crossModalSyncCount}</strong>
                      </div>
                      <div>
                        Pain Micro-Flinches:{' '}
                        <strong>
                          {result.microSignals.painMicroFlinchCount}
                          {result.microSignals.painMicroFlinchPeakMs
                            ? ` (peak ${result.microSignals.painMicroFlinchPeakMs} ms)`
                            : ''}
                        </strong>
                        {result.microSignals.bilateralOnsetLatencyMs !== null && (
                          <>
                            {' '}
                            • CN VII Onset Δ:{' '}
                            <strong>
                              {result.microSignals.bilateralOnsetLatencyMs} ms (
                              {result.microSignals.slowerSide})
                            </strong>{' '}
                            • Flow Asym:{' '}
                            <strong>{result.microSignals.bilateralFlowAsymmetryPct ?? 0}%</strong>
                          </>
                        )}
                      </div>
                      {result.microSignals.temporalWindows.length > 0 && (
                        <div className="mt-1 flex flex-wrap gap-1.5 text-[10px]">
                          {result.microSignals.temporalWindows.map((w) => (
                            <span
                              key={w.windowMs}
                              className={`rounded border px-1.5 py-0.5 ${
                                isDark
                                  ? 'border-slate-700 bg-slate-900/90 text-slate-200'
                                  : 'border-slate-200 bg-white text-slate-800'
                              }`}
                            >
                              {w.windowMs >= 1000 ? `${w.windowMs / 1000}s` : `${w.windowMs}ms`}: flow{' '}
                              {w.meanOpticalFlow.toFixed(2)} • peak {w.peakFaceMotion.toFixed(2)}
                            </span>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
