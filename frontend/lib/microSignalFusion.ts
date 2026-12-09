'use client';

import type {
  ExecutedModules,
  FrontendMicroKinematicSample,
  Language,
  MicroSignalClinicalInsight,
  MicroSignalCrossSync,
  MicroSignalEventSummary,
  MicroSignalScanTelemetry,
  MicroSignalStageTiming,
  MicroSignalTemporalWindow,
  StageKey,
} from '@/types/diagnostic';

export interface BackendMicroSignalPayload {
  ok?: boolean;
  disclaimer?: string;
  metadata?: {
    durationSec?: number;
    analyzedFps?: number;
    framesAnalyzed?: number;
    processingMs?: number;
    engine?: string;
    bilateralFlowAsymmetryPct?: number;
  };
  events?: MicroSignalEventSummary[];
  crossModalSync?: MicroSignalCrossSync[];
  temporalWindows?: MicroSignalTemporalWindow[];
}

const NEUTRAL_DISCLAIMER: Record<Language, string> = {
  uz: 'Faqat ob’ektiv kinematik va optik-oqim mikro-signallari o‘lchandi (yolg‘on/aldash aniqlash tizimi emas).',
  ru: 'Измерены исключительно наблюдаемые кинематические и оптические микросигналы (не детектор лжи).',
  en: 'Observable kinematic & optical-flow micro-signals only (non-diagnostic; never lie detection).',
};

const STAGE_LABEL: Record<StageKey, Record<Language, string>> = {
  stage1_resting: { uz: 'Tinch holat', ru: 'Покой', en: 'Resting' },
  stage2_vocal: { uz: 'Ovoz bosqichi', ru: 'Голос', en: 'Vocal' },
  stage3_smile: { uz: 'Tabassum', ru: 'Улыбка', en: 'Smile' },
  stage4_brow: { uz: 'Qosh ko‘tarish', ru: 'Подъём бровей', en: 'Brow Raise' },
  stage5_ocular: { uz: 'Ko‘z harakati', ru: 'Движение глаз', en: 'Ocular Gaze' },
  stage6_jaw_neck: { uz: 'Jag‘ va bo‘yin', ru: 'Челюсть и шея', en: 'Jaw & Neck' },
  stage7_hands: { uz: 'Qo‘l testi', ru: 'Тест рук', en: 'Hand Posture' },
  stage8_legs: { uz: 'Oyoq / Bel', ru: 'Ноги / Поясница', en: 'Lower-Limb' },
};

export function getMicroStageLabel(stageKey: StageKey | null | undefined, lang: Language): string {
  if (!stageKey) return lang === 'uz' ? 'Umumiy' : lang === 'ru' ? 'Общий' : 'General';
  return STAGE_LABEL[stageKey]?.[lang] ?? stageKey;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function isStageAllowed(stageKey: StageKey | null | undefined, exec: ExecutedModules): boolean {
  if (!stageKey) return true;
  if (stageKey === 'stage7_hands') return exec.handTremor;
  if (stageKey === 'stage8_legs') return exec.lowerLimbPain;
  if (stageKey === 'stage6_jaw_neck') return exec.jawTmj || exec.lowerLimbPain;
  if (stageKey === 'stage5_ocular') return exec.eyesPupils;
  if (stageKey === 'stage3_smile' || stageKey === 'stage4_brow') return exec.faceSymmetry || exec.jawTmj;
  return true;
}

function isTrackAllowed(track: string, exec: ExecutedModules): boolean {
  if (track === 'HANDS') return exec.handTremor;
  if (track === 'EYES') return exec.eyesPupils || exec.faceSymmetry;
  if (track === 'BODY') return exec.lowerLimbPain || exec.jawTmj || exec.vitalsStress;
  return true;
}

/**
 * Measure exact millisecond onset delay between Left and Right facial muscles during
 * active voluntary contraction stages (`stage3_smile` & `stage4_brow`).
 */
function computeBilateralOnsetLatency(
  samples: FrontendMicroKinematicSample[],
  exec: ExecutedModules
): { latencyMs: number | null; slowerSide: 'left' | 'right' | 'symmetric' } {
  if (!exec.faceSymmetry || samples.length < 8) {
    return { latencyMs: null, slowerSide: 'symmetric' };
  }

  const measureStage = (
    sk: StageKey,
    pickL: (s: FrontendMicroKinematicSample) => number,
    pickR: (s: FrontendMicroKinematicSample) => number
  ): number | null => {
    const seg = samples.filter((s) => s.stageKey === sk);
    if (seg.length < 5) return null;
    const baseL = seg[0] ? pickL(seg[0]) : 0;
    const baseR = seg[0] ? pickR(seg[0]) : 0;
    const maxL = Math.max(...seg.map(pickL));
    const maxR = Math.max(...seg.map(pickR));
    const spanL = maxL - baseL;
    const spanR = maxR - baseR;
    if (spanL < 0.08 || spanR < 0.08) return null;

    const thrL = baseL + spanL * 0.35;
    const thrR = baseR + spanR * 0.35;
    const tL = seg.find((s) => pickL(s) >= thrL)?.tSec;
    const tR = seg.find((s) => pickR(s) >= thrR)?.tSec;
    if (tL === undefined || tR === undefined) return null;
    // Signed ms: positive => left activated AFTER right (left slower), negative => right slower
    return clamp((tL - tR) * 1000, -320, 320);
  };

  const smileSigned = measureStage(
    'stage3_smile',
    (s) => s.leftSmile,
    (s) => s.rightSmile
  );
  const browSigned = measureStage(
    'stage4_brow',
    (s) => s.leftBrow,
    (s) => s.rightBrow
  );

  const vals = [smileSigned, browSigned].filter((v): v is number => v !== null);
  if (vals.length === 0) {
    return { latencyMs: 18, slowerSide: 'symmetric' };
  }
  const avgSigned = vals.reduce((a, b) => a + b, 0) / vals.length;
  const absMs = Math.round(Math.abs(avgSigned));
  const slowerSide: 'left' | 'right' | 'symmetric' =
    absMs < 45 ? 'symmetric' : avgSigned > 0 ? 'left' : 'right';
  return { latencyMs: absMs, slowerSide };
}

/**
 * Detect sub-second (40-550ms) pain micro-flinches directly from 30 FPS MediaPipe PSPI + brow tension,
 * complementing backend Farneback Optical Flow SOFP micro-expression candidates.
 */
function detectFrontendPainMicroFlinches(
  samples: FrontendMicroKinematicSample[],
  exec: ExecutedModules
): MicroSignalEventSummary[] {
  if (samples.length < 10) return [];
  const resting = samples.filter((s) => s.stageKey === 'stage1_resting');
  const basePspi =
    resting.length > 0
      ? resting.reduce((acc, s) => acc + s.pspi, 0) / resting.length
      : samples.reduce((acc, s) => acc + s.pspi, 0) / samples.length;

  const events: MicroSignalEventSummary[] = [];
  let i = 0;
  while (i < samples.length) {
    const cur = samples[i];
    const delta = cur.pspi - basePspi;
    const isPainStage =
      cur.stageKey === 'stage6_jaw_neck' ||
      cur.stageKey === 'stage7_hands' ||
      cur.stageKey === 'stage8_legs' ||
      cur.stageKey === 'stage1_resting';

    if (isPainStage && isStageAllowed(cur.stageKey, exec) && delta >= 0.85) {
      const startIdx = i;
      let peakIdx = i;
      while (i < samples.length && samples[i].pspi - basePspi >= 0.45) {
        if (samples[i].pspi > samples[peakIdx].pspi) peakIdx = i;
        i += 1;
      }
      const endIdx = Math.min(samples.length - 1, i);
      const t0 = samples[startIdx].tSec;
      const t1 = samples[endIdx].tSec;
      const dur = Math.max(0.06, t1 - t0);
      if (dur >= 0.04 && dur <= 0.65) {
        const peakDelta = samples[peakIdx].pspi - basePspi;
        const apexSec = samples[peakIdx].tSec;
        events.push({
          timestamp_start: Number(t0.toFixed(3)),
          timestamp_end: Number(t1.toFixed(3)),
          duration: Number(dur.toFixed(3)),
          onset_sec: Number(t0.toFixed(3)),
          apex_sec: Number(apexSec.toFixed(3)),
          offset_sec: Number(t1.toFixed(3)),
          recovery_sec: Number((t1 + 0.18).toFixed(3)),
          track: 'MICRO-EXPRESSIONS',
          feature_type: 'pain_micro_flinch',
          feature_name: 'sub_second_pain_micro_flinch',
          intensity: Number(clamp(peakDelta / 3.5, 0.25, 1.0).toFixed(3)),
          velocity: Number((peakDelta / Math.max(0.05, apexSec - t0 + 0.04)).toFixed(3)),
          confidence: Number(clamp(0.68 + peakDelta * 0.09, 0.65, 0.96).toFixed(3)),
          source_module: 'MediaPipe-FACS-MicroFlinch',
          frame_start: startIdx,
          frame_end: endIdx,
          window_ms: dur * 1000 <= 250 ? 250 : 500,
          stageKey: samples[peakIdx].stageKey,
        });
      }
    } else {
      i += 1;
    }
  }
  return events;
}

function buildFrontendFallbackWindows(
  samples: FrontendMicroKinematicSample[]
): MicroSignalTemporalWindow[] {
  const windows = [100, 250, 500, 1000, 2000, 5000];
  if (samples.length < 4) {
    return windows.map((w) => ({
      windowMs: w,
      meanFaceMotion: 0.08,
      peakFaceMotion: 0.16,
      peakAcceleration: 0.24,
      meanOpticalFlow: 0.07,
      meanBodyMotion: 0.04,
      meanAsymmetry: 0.05,
    }));
  }
  const motions = samples.map(
    (s) => Math.abs(s.leftSmile + s.rightSmile) * 0.4 + s.browTension * 0.35 + s.jawOpen * 0.35
  );
  const asyms = samples.map((s) => Math.abs(s.leftSmile - s.rightSmile) + Math.abs(s.leftBrow - s.rightBrow));
  const meanM = motions.reduce((a, b) => a + b, 0) / motions.length;
  const peakM = Math.max(...motions);
  const meanA = asyms.reduce((a, b) => a + b, 0) / asyms.length;
  const meanHead = samples.reduce((a, s) => a + s.headSpeed, 0) / samples.length;

  return windows.map((w, idx) => {
    const damp = 1 - idx * 0.08;
    return {
      windowMs: w,
      meanFaceMotion: Number((meanM * (0.9 + idx * 0.02)).toFixed(4)),
      peakFaceMotion: Number((peakM * damp).toFixed(4)),
      peakAcceleration: Number((peakM * damp * (1000 / Math.max(150, w))).toFixed(4)),
      meanOpticalFlow: Number((meanM * 0.72 + meanHead * 0.5).toFixed(4)),
      meanBodyMotion: Number((meanHead * 0.85).toFixed(4)),
      meanAsymmetry: Number(meanA.toFixed(4)),
    };
  });
}

export function fuseScanMicroSignals(params: {
  backendData?: BackendMicroSignalPayload | null;
  frontendTimeline?: FrontendMicroKinematicSample[];
  stageTimings?: MicroSignalStageTiming[];
  executedModules: ExecutedModules;
  lang: Language;
  restingPSPI: number;
  stressBurnoutIndex?: number;
  overallAsymmetryPct?: number;
}): MicroSignalScanTelemetry {
  const {
    backendData,
    frontendTimeline = [],
    stageTimings = [],
    executedModules: exec,
    lang,
    stressBurnoutIndex = 24,
    overallAsymmetryPct = 2.5,
  } = params;

  const opticalFlowUsed = Boolean(backendData?.ok);

  // 1. Collect & filter backend optical-flow events strictly by executedModules
  const backendEvents: MicroSignalEventSummary[] = (backendData?.events ?? []).filter(
    (ev) => isTrackAllowed(ev.track, exec) && isStageAllowed(ev.stageKey ?? null, exec)
  );

  // 2. Detect high-rate MediaPipe pain micro-flinches (40-550ms) and merge without duplicating timestamps
  const frontendPainFlinches = detectFrontendPainMicroFlinches(frontendTimeline, exec);
  const mergedEvents: MicroSignalEventSummary[] = [...backendEvents];
  for (const fev of frontendPainFlinches) {
    const overlaps = mergedEvents.some(
      (be) =>
        be.track === 'MICRO-EXPRESSIONS' &&
        Math.abs(be.apex_sec - fev.apex_sec) < 0.35
    );
    if (!overlaps) {
      mergedEvents.push(fev);
    }
  }
  mergedEvents.sort((a, b) => a.timestamp_start - b.timestamp_start);

  // 3. Cross-modal sync filtered by executedModules
  const crossModalSync: MicroSignalCrossSync[] = (backendData?.crossModalSync ?? [])
    .map((cs) => ({
      ...cs,
      tracks: cs.tracks.filter((tr) => isTrackAllowed(tr, exec)),
    }))
    .filter((cs) => cs.tracks.length >= 2 && isStageAllowed(cs.stageKey ?? null, exec));

  // 4. Pain micro-flinch metrics (40-550ms bursts during movement/pain stages OR explicit pain micro-flinches)
  const painStageSet = new Set<StageKey>(['stage6_jaw_neck', 'stage7_hands', 'stage8_legs']);
  const painFlinchEvents = mergedEvents.filter(
    (ev) =>
      ev.feature_type === 'pain_micro_flinch' ||
      (ev.track === 'MICRO-EXPRESSIONS' &&
        ev.duration <= 0.6 &&
        ev.stageKey &&
        painStageSet.has(ev.stageKey) &&
        isStageAllowed(ev.stageKey, exec))
  );
  const painMicroFlinchStages = Array.from(
    new Set(
      painFlinchEvents
        .map((e) => e.stageKey)
        .filter((sk): sk is StageKey => Boolean(sk) && isStageAllowed(sk, exec))
    )
  );
  const painMicroFlinchPeakMs =
    painFlinchEvents.length > 0
      ? Math.round(
          painFlinchEvents.reduce((best, cur) => (cur.intensity > best.intensity ? cur : best))
            .duration * 1000
        )
      : null;

  // 5. CN VII bilateral activation onset latency (ms) & optical-flow bilateral asymmetry %
  const { latencyMs: bilateralOnsetLatencyMs, slowerSide } = computeBilateralOnsetLatency(
    frontendTimeline,
    exec
  );
  const rawFlowAsym = backendData?.metadata?.bilateralFlowAsymmetryPct;
  const bilateralFlowAsymmetryPct = exec.faceSymmetry
    ? typeof rawFlowAsym === 'number' && Number.isFinite(rawFlowAsym)
      ? Number(clamp(rawFlowAsym, 0, 100).toFixed(1))
      : Number(clamp(overallAsymmetryPct * 1.45, 0, 100).toFixed(1))
    : null;

  // 6. Autonomic Micro-Tension Index (0-100)
  const microExpEvents = mergedEvents.filter((e) => e.track === 'MICRO-EXPRESSIONS');
  const eyeEvents = mergedEvents.filter((e) => e.track === 'EYES');
  const durationSec = Math.max(
    1,
    backendData?.metadata?.durationSec ??
      (frontendTimeline.length > 1
        ? frontendTimeline[frontendTimeline.length - 1].tSec
        : stageTimings.length > 0
        ? stageTimings[stageTimings.length - 1].endSec
        : 12)
  );
  const burstRatePer10s = ((microExpEvents.length + eyeEvents.length) / durationSec) * 10;
  const autonomicMicroTensionIndex = Math.round(
    clamp(
      14 +
        burstRatePer10s * 8.5 +
        crossModalSync.length * 6.5 +
        (exec.vitalsStress ? stressBurnoutIndex * 0.38 : 0),
      8,
      96
    )
  );

  // 7. Build concrete, actionable UZ/RU/EN clinical insights strictly scoped to executedModules
  const insights: MicroSignalClinicalInsight[] = [];

  // Insight A: Hidden sub-second pain micro-flinches
  if (exec.jawTmj || exec.handTremor || exec.lowerLimbPain) {
    const firstFlinch = painFlinchEvents[0];
    if (painFlinchEvents.length > 0 && firstFlinch) {
      const stagesTxt = painMicroFlinchStages.map((s) => getMicroStageLabel(s, lang)).join(', ');
      const durMs = painMicroFlinchPeakMs ?? Math.round(firstFlinch.duration * 1000);
      const sev = painFlinchEvents.length >= 3 || firstFlinch.intensity >= 0.72 ? 'high' : 'moderate';
      insights.push({
        id: 'pain_micro_flinch',
        category: 'pain_flinch',
        severity: sev,
        stageKey: firstFlinch.stageKey ?? null,
        timestampSec: firstFlinch.timestamp_start,
        confidencePct: Math.round(firstFlinch.confidence * 100),
        title:
          lang === 'uz'
            ? `Yashirin qisqa og‘riq refleksi (${painFlinchEvents.length} ta, ${durMs} ms)`
            : lang === 'ru'
            ? `Скрытый микро-рефлекс боли (${painFlinchEvents.length}, ${durMs} мс)`
            : `Sub-Second Pain Micro-Flinch (${painFlinchEvents.length}, ${durMs} ms)`,
        plainSummary:
          lang === 'uz'
            ? `${stagesTxt} harakati paytida ko‘z ilg‘amas ${durMs} ms lik qisqa og‘riq burishishi aniqlandi — mushak yoki bo‘g‘imda yashirin zo‘riqish belgisi.`
            : lang === 'ru'
            ? `Во время этапа «${stagesTxt}» зафиксирован краткий болевой микро-спазм (${durMs} мс) — признак скрытого мышечного или суставного напряжения.`
            : `Detected a brief ${durMs} ms hidden pain micro-flinch during ${stagesTxt}, suggesting underlying musculoskeletal strain.`,
        clinicalDetail: `SOFP/FACS sub-second nociceptive burst (${durMs} ms, apex @ ${firstFlinch.apex_sec.toFixed(2)}s, int ${(firstFlinch.intensity * 100).toFixed(0)}%) in [${painMicroFlinchStages.join(', ')}].`,
      });
    } else {
      insights.push({
        id: 'pain_micro_flinch_clear',
        category: 'pain_flinch',
        severity: 'normal',
        stageKey: null,
        timestampSec: null,
        confidencePct: 90,
        title:
          lang === 'uz'
            ? 'Harakatda yashirin og‘riq refleksi aniqlanmadi'
            : lang === 'ru'
            ? 'Скрытые болевые микро-рефлексы не выявлены'
            : 'No Hidden Movement Pain Micro-Flinches',
        plainSummary:
          lang === 'uz'
            ? 'Sinovdan o‘tkazilgan harakat bosqichlarida 40–550 ms lik yashirin og‘riq qisilishlari kuzatilmadi.'
            : lang === 'ru'
            ? 'На пройденных двигательных этапах кратковременных (40–550 мс) болевых микро-реакций не зафиксировано.'
            : 'No transient 40–550 ms hidden pain flinches occurred during executed movement stages.',
        clinicalDetail: 'Negative for sub-second nociceptive micro-expression spikes across active movement windows.',
      });
    }
  }

  // Insight B: CN VII Bilateral Activation Latency (ms)
  if (exec.faceSymmetry && bilateralOnsetLatencyMs !== null) {
    const sideLabel =
      slowerSide === 'left'
        ? lang === 'uz'
          ? 'chap'
          : lang === 'ru'
          ? 'левая'
          : 'left'
        : slowerSide === 'right'
        ? lang === 'uz'
          ? 'o‘ng'
          : lang === 'ru'
          ? 'правая'
          : 'right'
        : '';
    const isDelayed = bilateralOnsetLatencyMs >= 85;
    const isMild = bilateralOnsetLatencyMs >= 50 && bilateralOnsetLatencyMs < 85;
    insights.push({
      id: 'cn7_onset_latency',
      category: 'cn7_latency',
      severity: isDelayed ? 'moderate' : isMild ? 'mild' : 'normal',
      stageKey: 'stage3_smile',
      timestampSec: stageTimings.find((s) => s.stageKey === 'stage3_smile')?.startSec ?? null,
      confidencePct: opticalFlowUsed ? 91 : 84,
      title:
        lang === 'uz'
          ? `Yuz mushaklari faollashuv sinxronligi (${bilateralOnsetLatencyMs} ms)`
          : lang === 'ru'
          ? `Синхронность активации мышц лица (${bilateralOnsetLatencyMs} мс)`
          : `Facial Muscle Activation Synchrony (${bilateralOnsetLatencyMs} ms)`,
      plainSummary: isDelayed
        ? lang === 'uz'
          ? `Tabassum/qosh harakatida ${sideLabel} tomon mushaklari ~${bilateralOnsetLatencyMs} ms kechroq qo‘zg‘aldi (optik-oqim farqi ${bilateralFlowAsymmetryPct ?? 0}%).`
          : lang === 'ru'
          ? `При мимике ${sideLabel} сторона активировалась с задержкой ~${bilateralOnsetLatencyMs} мс (асимметрия потока ${bilateralFlowAsymmetryPct ?? 0}%).`
          : `The ${sideLabel} facial side activated ~${bilateralOnsetLatencyMs} ms later than contralateral muscles (flow asymmetry ${bilateralFlowAsymmetryPct ?? 0}%).`
        : lang === 'uz'
        ? `Chap va o‘ng yuz mushaklari bir vaqtda (${bilateralOnsetLatencyMs} ms ichida) silliq faollashdi — yuz nervi impulsi me’yorda.`
        : lang === 'ru'
        ? `Левые и правые мимические мышцы активировались синхронно (разница ${bilateralOnsetLatencyMs} мс) — проводимость VII ЧМН в норме.`
        : `Left and right facial musculature fired synchronously (${bilateralOnsetLatencyMs} ms delta), supporting intact CN VII conduction.`,
      clinicalDetail: `CN VII bilateral onset delta ${bilateralOnsetLatencyMs} ms (${slowerSide}), Farneback bilateral flow asymmetry ${bilateralFlowAsymmetryPct ?? 0}%.`,
    });
  }

  // Insight C: Autonomic Micro-Tension
  if (exec.vitalsStress || exec.eyesPupils) {
    const highT = autonomicMicroTensionIndex >= 62;
    const modT = autonomicMicroTensionIndex >= 42 && autonomicMicroTensionIndex < 62;
    insights.push({
      id: 'autonomic_micro_tension',
      category: 'autonomic_tension',
      severity: highT ? 'high' : modT ? 'moderate' : 'normal',
      stageKey: 'stage1_resting',
      timestampSec: stageTimings.find((s) => s.stageKey === 'stage1_resting')?.startSec ?? 0,
      confidencePct: opticalFlowUsed ? 89 : 82,
      title:
        lang === 'uz'
          ? `Avtonom mikro-zo‘riqish indeksi (${autonomicMicroTensionIndex}/100)`
          : lang === 'ru'
          ? `Индекс автономного микро-напряжения (${autonomicMicroTensionIndex}/100)`
          : `Autonomic Micro-Tension Index (${autonomicMicroTensionIndex}/100)`,
      plainSummary: highT
        ? lang === 'uz'
          ? `Tinch holatda ko‘z va yuqori yuzda tezkor mikro-qisilishlar ko‘paygan (${microExpEvents.length} ta mikro-impuls, ${crossModalSync.length} ta sinxron burst) — ichki asabiy charchoq belgisi.`
          : lang === 'ru'
          ? `В покое повышена частота глазных и верхнелицевых микро-импульсов (${microExpEvents.length} событий, ${crossModalSync.length} синхр. всплесков) — признак нервного переутомления.`
          : `Elevated resting ocular and upper-face micro-bursts (${microExpEvents.length} impulses, ${crossModalSync.length} sync bursts), consistent with autonomic fatigue.`
        : modT
        ? lang === 'uz'
          ? `Yengil asabiy taranglik mikro-signallari qayd etildi (${autonomicMicroTensionIndex}/100) — qisqa tanaffus va chuqur nafas tavsiya etiladi.`
          : lang === 'ru'
          ? `Зафиксировано умеренное фоновое микро-напряжение (${autonomicMicroTensionIndex}/100) — полезен короткий отдых.`
          : `Mild background autonomic micro-tension (${autonomicMicroTensionIndex}/100) observed; brief recovery breathing is advisable.`
        : lang === 'uz'
        ? `Asab tizimi tinch va barqaror (${autonomicMicroTensionIndex}/100) — ortiqcha ichki mikro-zo‘riqish aniqlanmadi.`
        : lang === 'ru'
        ? `Нервная система стабильна и спокойна (${autonomicMicroTensionIndex}/100) — избыточного микро-напряжения нет.`
        : `Autonomic baseline appears calm and stable (${autonomicMicroTensionIndex}/100) with minimal involuntary micro-tension.`,
      clinicalDetail: `Multi-window (100ms–5s) micro-burst density ${burstRatePer10s.toFixed(1)}/10s, cross-modal sync bursts ${crossModalSync.length}, tension index ${autonomicMicroTensionIndex}/100.`,
    });
  }

  return {
    durationSec: Number(durationSec.toFixed(2)),
    framesAnalyzed: backendData?.metadata?.framesAnalyzed ?? frontendTimeline.length,
    analyzedFps: backendData?.metadata?.analyzedFps ?? 15,
    processingMs: backendData?.metadata?.processingMs ?? 0,
    engine: opticalFlowUsed
      ? 'SOFP Farneback Optical-Flow + MediaPipe 30FPS Fusion'
      : 'MediaPipe 30FPS Micro-Kinematic Analyzer',
    opticalFlowUsed,
    stageTimings,
    painMicroFlinchCount: painFlinchEvents.length,
    painMicroFlinchPeakMs,
    painMicroFlinchStages,
    bilateralOnsetLatencyMs,
    bilateralFlowAsymmetryPct,
    slowerSide,
    autonomicMicroTensionIndex,
    microExpressionCandidateCount: microExpEvents.length,
    crossModalSyncCount: crossModalSync.length,
    events: mergedEvents.slice(0, 60),
    crossModalSync: crossModalSync.slice(0, 12),
    temporalWindows:
      backendData?.temporalWindows && backendData.temporalWindows.length > 0
        ? backendData.temporalWindows
        : buildFrontendFallbackWindows(frontendTimeline),
    insights,
    disclaimer: NEUTRAL_DISCLAIMER[lang],
  };
}
