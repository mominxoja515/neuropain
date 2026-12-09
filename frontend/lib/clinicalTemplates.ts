import { DiagnosticResult, Language } from '@/types/diagnostic';
import { formatAffectedFingersLabel, formatHandednessLabel } from './handTremorMath';

export interface DifferentialDiagnosisItem {
  id: string;
  conditionTitle: string;
  icdCode: string;
  probabilityPct: number;
  severity: 'low' | 'moderate' | 'elevated';
  evidenceDrivers: string;
  specialist: string;
}

function clampProb(v: number, lo = 6, hi = 92): number {
  return Math.round(Math.max(lo, Math.min(hi, v)));
}

/**
 * Calculate evidence-based clinical differential condition hypotheses with probability percentages (%)
 * STRICTLY for modules where `executedModules[key] === true` and real sensor data was captured.
 * Untested modules (e.g., Hand Tremor or Lower-Limb Pain in a Face/Jaw-only scan) are NEVER emitted.
 */
export function computeDoctorDifferentialProbabilities(
  result: DiagnosticResult,
  lang: Language
): DifferentialDiagnosisItem[] {
  const exec = result.executedModules;
  const pm = result.painMovement;
  const jaw = result.jawTMJ;
  const mv = result.mentalVibra;
  const cs = result.cardioSkin;
  const ht = result.handTremor;
  const oc = result.ocular;
  const asym = result.asymmetry;

  const getSev = (p: number): DifferentialDiagnosisItem['severity'] =>
    p >= 60 ? 'elevated' : p >= 35 ? 'moderate' : 'low';

  const items: DifferentialDiagnosisItem[] = [];

  // 1. Cervical / Neck Myofascial Strain — ONLY when head/neck turn (jawTmj) was executed
  if (exec.jawTmj && jaw && pm.neckDeltaPSPI !== null) {
    const rom = pm.cervicalRomDeg ?? 56;
    const cervProb = clampProb(
      11 +
        pm.neckDeltaPSPI * 21.5 +
        Math.max(0, 56 - rom) * 0.42 +
        result.peakAUs.AU04 * 4.8 +
        jaw.tmjTensionIndex * 0.16
    );
    items.push({
      id: 'cervical',
      conditionTitle:
        lang === 'uz'
          ? 'Bo‘yin osteoxondrozi / Servikal miofatsial zo‘riqish'
          : lang === 'ru'
          ? 'Шейный остеохондроз / Цервикальный миофасциальный синдром'
          : 'Cervical Osteochondrosis / Myofascial Neck Strain',
      icdCode: 'M42.1 / M54.2',
      probabilityPct: cervProb,
      severity: getSev(cervProb),
      evidenceDrivers:
        lang === 'uz'
          ? `Bo‘yin ΔPSPI +${pm.neckDeltaPSPI.toFixed(1)} • ROM ${rom}° • AU04 ${result.peakAUs.AU04.toFixed(1)}`
          : lang === 'ru'
          ? `Шея ΔPSPI +${pm.neckDeltaPSPI.toFixed(1)} • ROM ${rom}° • AU04 ${result.peakAUs.AU04.toFixed(1)}`
          : `Neck ΔPSPI +${pm.neckDeltaPSPI.toFixed(1)} • ROM ${rom}° • AU04 ${result.peakAUs.AU04.toFixed(1)}`,
      specialist:
        lang === 'uz'
          ? 'Nevrolog / Vertebrolog'
          : lang === 'ru'
          ? 'Невролог / Вертебролог'
          : 'Neurologist / Physical Medicine',
    });
  }

  // 2. TMJ Dysfunction & Occlusal / Sagittal Bite Alignment — ONLY when jawTmj was executed
  if (exec.jawTmj && jaw) {
    const tmjProb = clampProb(
      9 +
        jaw.tmjTensionIndex * 0.62 +
        jaw.chinDeviationMm * 4.2 +
        Math.abs(jaw.sagittalChinMm ?? 0) * 1.45 +
        jaw.lipCantDeg * 2.4
    );
    items.push({
      id: 'tmj',
      conditionTitle:
        lang === 'uz'
          ? 'Chakka-pastki jag‘ bo‘g‘imi (TMJ) disfunksiyasi va okklyuzion siljish'
          : lang === 'ru'
          ? 'Дисфункция ВНЧС и окклюзионная асимметрия прикуса'
          : 'Temporomandibular Joint (TMJ) Dysfunction & Occlusal Shift',
      icdCode: 'K07.6',
      probabilityPct: tmjProb,
      severity: getSev(tmjProb),
      evidenceDrivers:
        lang === 'uz'
          ? `TMJ ${jaw.tmjTensionIndex}/100 • Iyak ${jaw.chinDeviationMm} mm • Sagittal ${(jaw.sagittalChinMm ?? 0) >= 0 ? '+' : ''}${jaw.sagittalChinMm ?? 0} mm`
          : lang === 'ru'
          ? `ВНЧС ${jaw.tmjTensionIndex}/100 • Сдвиг ${jaw.chinDeviationMm} мм • Сагитталь ${(jaw.sagittalChinMm ?? 0) >= 0 ? '+' : ''}${jaw.sagittalChinMm ?? 0} мм`
          : `TMJ ${jaw.tmjTensionIndex}/100 • Chin ${jaw.chinDeviationMm} mm • Sagittal ${(jaw.sagittalChinMm ?? 0) >= 0 ? '+' : ''}${jaw.sagittalChinMm ?? 0} mm`,
      specialist:
        lang === 'uz'
          ? 'Stomatolog-gnatolog'
          : lang === 'ru'
          ? 'Стоматолог-гнатолог'
          : 'TMJ Dentist / Prosthodontist',
    });
  }

  // 3. Autonomic Nervous Exhaustion (Vegetative Asthenia) — ONLY when vitalsStress was executed
  if (exec.vitalsStress && mv && cs) {
    const astheniaProb = clampProb(
      12 +
        mv.stressBurnoutIndex * 0.64 +
        Math.max(0, 44 - cs.hrvRmssdMs) * 0.68 +
        Math.max(0, 88 - (result.bioAge.vitalityScore ?? 90)) * 0.55
    );
    items.push({
      id: 'asthenia',
      conditionTitle:
        lang === 'uz'
          ? 'Vegetativ-asabiy toliqish (Asteniya / Simpatoadrenal zo‘riqish)'
          : lang === 'ru'
          ? 'Вегетативно-нервное утомление (Астенический синдром)'
          : 'Autonomic Nervous Fatigue (Vegetative Asthenia)',
      icdCode: 'G90.8 / F48.0',
      probabilityPct: astheniaProb,
      severity: getSev(astheniaProb),
      evidenceDrivers:
        lang === 'uz'
          ? `Stress ${mv.stressBurnoutIndex}/100 • RMSSD ${cs.hrvRmssdMs} ms • Vibra ${mv.dominantFreqHz} Gs`
          : lang === 'ru'
          ? `Стресс ${mv.stressBurnoutIndex}/100 • RMSSD ${cs.hrvRmssdMs} мс • Вибра ${mv.dominantFreqHz} Гц`
          : `Stress ${mv.stressBurnoutIndex}/100 • RMSSD ${cs.hrvRmssdMs} ms • Vibra ${mv.dominantFreqHz} Hz`,
      specialist:
        lang === 'uz'
          ? 'Nevrolog / Terapevt'
          : lang === 'ru'
          ? 'Невролог / Терапевт'
          : 'Neurologist / Primary Care',
    });
  }

  // 4. Postural / Resting Hand Tremor (4–12 Hz) — STRICTLY ONLY when handTremor was executed AND captured!
  if (exec.handTremor && ht && ht.handDetected) {
    const handSide = formatHandednessLabel(ht.handedness, lang);
    const tremorProb = clampProb(
      8 +
        (100 - ht.stabilityScore) * 0.88 +
        (ht.classification === 'resting_neurological_flag' ? 18 : 0) +
        Math.max(0, ht.posturalDriftPct - 3.5) * 1.4
    );
    items.push({
      id: 'tremor',
      conditionTitle:
        lang === 'uz'
          ? `Fiziologik / Asabiy postural tremor (${handSide})`
          : lang === 'ru'
          ? `Физиологический / Постуральный тремор (${handSide})`
          : `Physiological / Postural Micro-Tremor (${handSide})`,
      icdCode: 'R25.1',
      probabilityPct: tremorProb,
      severity: getSev(tremorProb),
      evidenceDrivers:
        lang === 'uz'
          ? `Barqarorlik ${ht.stabilityScore}/100 • Chastota ${ht.dominantFreqHz} Gs • 6–9Gs ${ht.band6to9PowerPct}%`
          : lang === 'ru'
          ? `Стабильность ${ht.stabilityScore}/100 • Пик ${ht.dominantFreqHz} Гц • 6–9Гц ${ht.band6to9PowerPct}%`
          : `Stability ${ht.stabilityScore}/100 • Peak ${ht.dominantFreqHz} Hz • 6–9Hz ${ht.band6to9PowerPct}%`,
      specialist: lang === 'uz' ? 'Nevrolog' : lang === 'ru' ? 'Невролог' : 'Neurologist',
    });
  }

  // 5. Lumbar / Lower-Limb Nociceptive Myofascial Syndrome — STRICTLY ONLY when lowerLimbPain was executed!
  if (exec.lowerLimbPain && pm.legDeltaPSPI !== null) {
    const pupRef = oc?.pupilPainReflexPct ?? 0;
    const lumbarProb = clampProb(
      8 + pm.legDeltaPSPI * 23.0 + (pm.axialLegJoltScore ?? 0) * 0.22 + pupRef * 0.55
    );
    items.push({
      id: 'lumbar',
      conditionTitle:
        lang === 'uz'
          ? 'Bel-dumg‘aza yoki tizza bo‘g‘imi miofatsial zo‘riqishi'
          : lang === 'ru'
          ? 'Пояснично-крестцовое или суставное перенапряжение'
          : 'Lumbar or Lower-Limb Joint Myofascial Strain',
      icdCode: 'M54.5 / M25.5',
      probabilityPct: lumbarProb,
      severity: getSev(lumbarProb),
      evidenceDrivers:
        lang === 'uz'
          ? `Oyoq ΔPSPI +${pm.legDeltaPSPI.toFixed(1)} • Eksial silkinish ${pm.axialLegJoltScore ?? 0}/100`
          : lang === 'ru'
          ? `Ноги ΔPSPI +${pm.legDeltaPSPI.toFixed(1)} • Осевой импульс ${pm.axialLegJoltScore ?? 0}/100`
          : `Leg ΔPSPI +${pm.legDeltaPSPI.toFixed(1)} • Axial Impulse ${pm.axialLegJoltScore ?? 0}/100`,
      specialist:
        lang === 'uz'
          ? 'Ortoped / Nevrolog'
          : lang === 'ru'
          ? 'Ортопед / Невролог'
          : 'Orthopedics / Physical Medicine',
    });
  }

  // 6a. CN VII Facial Motor Symmetry — ONLY when faceSymmetry was executed
  if (exec.faceSymmetry && asym) {
    const cn7Prob = clampProb(9 + asym.overallAsymmetryPct * 2.4 + asym.smileAsymmetryPct * 0.75);
    items.push({
      id: 'cn7_symmetry',
      conditionTitle:
        lang === 'uz'
          ? 'VII juft yuz nervi motor asimmetriyasi tekshiruvi'
          : lang === 'ru'
          ? 'Моторная симметрия ветвей VII ЧМН'
          : 'Cranial Nerve VII Facial Motor Symmetry Check',
      icdCode: 'G51.0',
      probabilityPct: cn7Prob,
      severity: getSev(cn7Prob),
      evidenceDrivers:
        lang === 'uz'
          ? `CN VII L/R Δ ${asym.overallAsymmetryPct.toFixed(1)}% • Tabassum ${asym.smileAsymmetryPct.toFixed(1)}%`
          : lang === 'ru'
          ? `ЧМН VII Δ ${asym.overallAsymmetryPct.toFixed(1)}% • Улыбка ${asym.smileAsymmetryPct.toFixed(1)}%`
          : `CN VII Δ ${asym.overallAsymmetryPct.toFixed(1)}% • Smile ${asym.smileAsymmetryPct.toFixed(1)}%`,
      specialist: lang === 'uz' ? 'Nevrolog' : lang === 'ru' ? 'Невролог' : 'Neurologist',
    });
  }

  // 6b. Computer Vision Syndrome / Oculomotor — ONLY when eyesPupils was executed
  if (exec.eyesPupils && oc) {
    const ocularProb = clampProb(
      10 +
        Math.abs(oc.blinkRatePerMin - 14) * 2.1 +
        Math.max(0, 95 - oc.gazeStabilityPct) * 1.3 +
        oc.anisocoriaDiffPct * 1.4
    );
    items.push({
      id: 'asthenopia',
      conditionTitle:
        lang === 'uz'
          ? 'Kompyuter ko‘rish sindromi (Raqamli astenopiya)'
          : lang === 'ru'
          ? 'Компьютерный зрительный синдром (Астенопия)'
          : 'Digital Eye Strain (Computer Vision Asthenopia)',
      icdCode: 'H53.1',
      probabilityPct: ocularProb,
      severity: getSev(ocularProb),
      evidenceDrivers:
        lang === 'uz'
          ? `Pirpirash ${oc.blinkRatePerMin}/daq • Nigoh ${oc.gazeStabilityPct}% • Qorachiq Δ ${oc.anisocoriaDiffPct.toFixed(1)}%`
          : lang === 'ru'
          ? `Моргание ${oc.blinkRatePerMin}/мин • Взор ${oc.gazeStabilityPct}% • Зрачок Δ ${oc.anisocoriaDiffPct.toFixed(1)}%`
          : `Blink ${oc.blinkRatePerMin}/min • Gaze ${oc.gazeStabilityPct}% • Pupil Δ ${oc.anisocoriaDiffPct.toFixed(1)}%`,
      specialist: lang === 'uz' ? 'Oftalmolog' : lang === 'ru' ? 'Офтальмолог' : 'Ophthalmologist',
    });
  }

  // 7. Cross-Biomarker Clinical Synthesis (derived ONLY from executed physiology metrics)
  for (const cb of result.physiology?.crossBiomarkers ?? []) {
    if (!cb.triggered) continue;
    items.push({
      id: `cb-${cb.ruleId}`,
      conditionTitle: cb.doctorDiagnosis,
      icdCode: cb.icd10Hint,
      probabilityPct: clampProb(cb.probabilityPct),
      severity: getSev(cb.probabilityPct),
      evidenceDrivers: cb.userTitle,
      specialist:
        cb.ruleId === 'cranial_nerve_asymmetry' || cb.ruleId === 'neuro_ocular_fatigue'
          ? lang === 'uz'
            ? 'Nevrolog'
            : lang === 'ru'
            ? 'Невролог'
            : 'Neurologist'
          : cb.ruleId === 'dehydration_edema'
          ? lang === 'uz'
            ? 'Terapevt / Nefrolog'
            : lang === 'ru'
            ? 'Терапевт / Нефролог'
            : 'Internal Medicine / Nephrology'
          : lang === 'uz'
          ? 'Oilaviy shifokor / Nevrolog'
          : lang === 'ru'
          ? 'Терапевт / Невролог'
          : 'Family Physician / Neurologist',
    });
  }

  // 8. Embedded Micro-Signal & Optical-Flow Clinical Synthesis (strictly scoped to executedModules)
  const ms = result.microSignals;
  if (ms) {
    if (
      ms.painMicroFlinchCount > 0 &&
      (exec.jawTmj || exec.handTremor || exec.lowerLimbPain)
    ) {
      const flinchProb = clampProb(
        26 + ms.painMicroFlinchCount * 14 + (ms.painMicroFlinchPeakMs && ms.painMicroFlinchPeakMs >= 220 ? 10 : 0)
      );
      items.push({
        id: 'micro_pain_flinch',
        conditionTitle:
          lang === 'uz'
            ? 'Harakatda yashirin nositseptiv mikro-refleks (40–550 ms)'
            : lang === 'ru'
            ? 'Скрытый ноцицептивный микро-рефлекс при движении (40–550 мс)'
            : 'Transient Movement-Evoked Nociceptive Micro-Flinch (40–550 ms)',
        icdCode: 'R52.9 / M79.1',
        probabilityPct: flinchProb,
        severity: getSev(flinchProb),
        evidenceDrivers:
          lang === 'uz'
            ? `${ms.painMicroFlinchCount} ta mikro-impuls • Pik ${ms.painMicroFlinchPeakMs ?? 240} ms • Optik oqim`
            : lang === 'ru'
            ? `${ms.painMicroFlinchCount} микро-всплеск. • Пик ${ms.painMicroFlinchPeakMs ?? 240} мс • Опт. поток`
            : `${ms.painMicroFlinchCount} micro-flinch(es) • Peak ${ms.painMicroFlinchPeakMs ?? 240} ms • SOFP Optical Flow`,
        specialist:
          lang === 'uz'
            ? 'Nevrolog / Ortoped'
            : lang === 'ru'
            ? 'Невролог / Ортопед'
            : 'Neurologist / Physical Medicine',
      });
    }

    if (
      exec.faceSymmetry &&
      ms.bilateralOnsetLatencyMs !== null &&
      ms.bilateralOnsetLatencyMs >= 85
    ) {
      const latProb = clampProb(24 + (ms.bilateralOnsetLatencyMs - 60) * 0.45);
      items.push({
        id: 'micro_cn7_latency',
        conditionTitle:
          lang === 'uz'
            ? 'Yuz nervi (CN VII) mushak faollashuv kechikishi'
            : lang === 'ru'
            ? 'Задержка моторной активации лицевого нерва (ЧМН VII)'
            : 'Facial Nerve (CN VII) Bilateral Activation Onset Delay',
        icdCode: 'G51.8',
        probabilityPct: latProb,
        severity: getSev(latProb),
        evidenceDrivers:
          lang === 'uz'
            ? `L/R kechikish ${ms.bilateralOnsetLatencyMs} ms (${ms.slowerSide}) • Optik oqim Δ ${ms.bilateralFlowAsymmetryPct ?? 0}%`
            : lang === 'ru'
            ? `Задержка L/R ${ms.bilateralOnsetLatencyMs} мс (${ms.slowerSide}) • Поток Δ ${ms.bilateralFlowAsymmetryPct ?? 0}%`
            : `L/R Onset Δ ${ms.bilateralOnsetLatencyMs} ms (${ms.slowerSide}) • Flow Asym ${ms.bilateralFlowAsymmetryPct ?? 0}%`,
        specialist: lang === 'uz' ? 'Nevrolog' : lang === 'ru' ? 'Невролог' : 'Neurologist',
      });
    }

    if ((exec.vitalsStress || exec.eyesPupils) && ms.autonomicMicroTensionIndex >= 58) {
      const autoProb = clampProb(18 + (ms.autonomicMicroTensionIndex - 35) * 1.05);
      items.push({
        id: 'micro_autonomic_tension',
        conditionTitle:
          lang === 'uz'
            ? 'Avtonom asabiy mikro-zo‘riqish (yuqori faollik)'
            : lang === 'ru'
            ? 'Повышенное автономное микро-напряжение нервной системы'
            : 'Elevated Autonomic Neuromuscular Micro-Tension',
        icdCode: 'F45.3 / G90.9',
        probabilityPct: autoProb,
        severity: getSev(autoProb),
        evidenceDrivers:
          lang === 'uz'
            ? `Indeks ${ms.autonomicMicroTensionIndex}/100 • ${ms.microExpressionCandidateCount} mikro-impuls • ${ms.crossModalSyncCount} sinxron burst`
            : lang === 'ru'
            ? `Индекс ${ms.autonomicMicroTensionIndex}/100 • ${ms.microExpressionCandidateCount} микро-имп. • ${ms.crossModalSyncCount} синхр.`
            : `Index ${ms.autonomicMicroTensionIndex}/100 • ${ms.microExpressionCandidateCount} micro-bursts • ${ms.crossModalSyncCount} cross-sync`,
        specialist:
          lang === 'uz'
            ? 'Nevrolog / Terapevt'
            : lang === 'ru'
            ? 'Невролог / Терапевт'
            : 'Neurologist / Primary Care',
      });
    }
  }

  return items.sort((a, b) => b.probabilityPct - a.probabilityPct);
}

export interface PlainDomainSummaries {
  overallHeadline: string;
  bioAgeText: string | null;
  bioAgeBadge: string | null;
  jawText: string | null;
  jawBadge: string | null;
  painText: string | null;
  painBadge: string | null;
  handText: string | null;
  handBadge: string | null;
  neuroText: string | null;
  neuroBadge: string | null;
  mentalText: string | null;
  mentalBadge: string | null;
  cardioText: string | null;
  cardioBadge: string | null;
  ocularText: string | null;
  ocularBadge: string | null;
  thermalText: string | null;
  thermalBadge: string | null;
  lipText: string | null;
  lipBadge: string | null;
  eyelidText: string | null;
  eyelidBadge: string | null;
  edemaText: string | null;
  edemaBadge: string | null;
  tremorText: string | null;
  tremorBadge: string | null;
  microSignalText: string | null;
  microSignalBadge: string | null;
}

type PhysiologyPlain = Pick<
  PlainDomainSummaries,
  | 'thermalText'
  | 'thermalBadge'
  | 'lipText'
  | 'lipBadge'
  | 'eyelidText'
  | 'eyelidBadge'
  | 'edemaText'
  | 'edemaBadge'
  | 'tremorText'
  | 'tremorBadge'
  | 'microSignalText'
  | 'microSignalBadge'
>;

/** Plain-language UZ/RU/EN summaries for the BioFace3D physiology & Micro-Signal modules (null when untested). */
function buildPlainPhysiologySummaries(result: DiagnosticResult, lang: Language): PhysiologyPlain {
  const empty: PhysiologyPlain = {
    thermalText: null,
    thermalBadge: null,
    lipText: null,
    lipBadge: null,
    eyelidText: null,
    eyelidBadge: null,
    edemaText: null,
    edemaBadge: null,
    tremorText: null,
    tremorBadge: null,
    microSignalText: null,
    microSignalBadge: null,
  };
  const phys = result.physiology;
  const pick = (uz: string, ru: string, en: string) => (lang === 'uz' ? uz : lang === 'ru' ? ru : en);
  const out: PhysiologyPlain = { ...empty };

  const ms = result.microSignals;
  if (ms && ms.insights.length > 0) {
    out.microSignalText = ms.insights.map((ins) => ins.plainSummary).join(' ');
    out.microSignalBadge =
      ms.painMicroFlinchCount > 0
        ? pick(
            `${ms.painMicroFlinchCount} ta mikro-refleks`,
            `${ms.painMicroFlinchCount} микро-рефл.`,
            `${ms.painMicroFlinchCount} micro-flinch`
          )
        : pick(
            `Mikro-zo‘riqish ${ms.autonomicMicroTensionIndex}/100`,
            `Микро-тонус ${ms.autonomicMicroTensionIndex}/100`,
            `Micro-tension ${ms.autonomicMicroTensionIndex}/100`
          );
  }

  if (!phys) return out;

  const th = phys.thermalVasomotor;
  const lp = phys.lipAnalysis;
  const oc = phys.ocularEyelid;
  const ed = phys.facialEdema;
  const tr = phys.tremorAnalysis;

  if (th) {
    const tStr = th.estimatedTempC.toFixed(1);
    out.thermalText =
      th.status === 'hyperemic_subfebrile'
        ? pick(
            `Yuz terisida issiqlik va qon oqimi kuchaygani kuzatildi (optik baho ~${tStr}°C).`,
            `Отмечено усиление кровотока и тепла кожи лица (оптическая оценка ~${tStr}°C).`,
            `Increased facial warmth and blood flow noted (optical estimate ~${tStr}°C).`
          )
        : th.status === 'vasoconstriction_pallor'
        ? pick(
            `Yuz terisi biroz oqargan va sovuqroq ko‘rinadi (oqarish ${th.pallorScorePct}%).`,
            `Кожа лица выглядит бледнее и прохладнее (бледность ${th.pallorScorePct}%).`,
            `Facial skin looks paler and cooler (pallor ${th.pallorScorePct}%).`
          )
        : pick(
            `Yuz terisi rangi va qon oqimi me’yorda (optik baho ~${tStr}°C).`,
            `Цвет кожи и кровоток лица в норме (оптическая оценка ~${tStr}°C).`,
            `Facial skin tone and blood flow look normal (optical estimate ~${tStr}°C).`
          );
    if (th.jaundiceFlag) {
      out.thermalText += pick(
        ' Ko‘z oqida sarg‘ish tus sezildi.',
        ' Замечен желтоватый оттенок склер.',
        ' A yellowish tint of the eye whites was noticed.'
      );
    }
    out.thermalBadge = `~${tStr}°C`;
  }

  if (lp) {
    out.lipText =
      lp.colorStatus === 'cyanotic_hypoxic'
        ? pick(
            'Lablarda biroz ko‘kimtir tus kuzatildi — toza havo va kislorod darajasini tekshirish foydali.',
            'Замечен синеватый оттенок губ — полезно проверить уровень кислорода.',
            'A slightly bluish lip tint was noticed — checking oxygen levels is worthwhile.'
          )
        : lp.colorStatus === 'pale_anemic'
        ? pick(
            'Lablar rangi odatdagidan ochroq — qondagi gemoglobinni tekshirish tavsiya etiladi.',
            'Губы бледнее обычного — рекомендуется проверить гемоглобин.',
            'Lips look paler than usual — a hemoglobin check is recommended.'
          )
        : lp.cheilitisFlag
        ? pick(
            'Lab chetlarida quruqlik/yorilish belgilari bor — ko‘proq suv iching va labni namlang.',
            'Есть признаки сухости/трещин губ — пейте больше воды и увлажняйте губы.',
            'Signs of lip dryness/chapping — drink more water and moisturize your lips.'
          )
        : pick(
            'Lablar rangi, namligi va og‘iz burchaklari simmetriyasi me’yorda.',
            'Цвет, увлажнённость губ и симметрия уголков рта в норме.',
            'Lip color, moisture and mouth-corner symmetry look normal.'
          );
    out.lipBadge =
      lp.colorStatus === 'cyanotic_hypoxic'
        ? pick('Ko‘kimtir', 'Цианоз', 'Bluish')
        : lp.colorStatus === 'pale_anemic'
        ? pick('Och rang', 'Бледность', 'Pale')
        : lp.cheilitisFlag
        ? pick('Quruq', 'Сухость', 'Dry')
        : pick('Me’yor', 'Норма', 'Normal');
  }

  if (oc) {
    const ptosis = oc.eyelidStatus === 'right_ptosis' || oc.eyelidStatus === 'left_ptosis';
    out.eyelidText = ptosis
      ? pick(
          `Bir ko‘z qovog‘i biroz pastroq turibdi (farq ${oc.fissureAsymmetryMm} mm).`,
          `Одно веко опущено чуть ниже (разница ${oc.fissureAsymmetryMm} мм).`,
          `One eyelid sits slightly lower (difference ${oc.fissureAsymmetryMm} mm).`
        )
      : oc.myokymiaFlag
      ? pick(
          'Ko‘z qovog‘ida mayda uchish kuzatildi — uyqu va ekrandan dam olish foydali.',
          'Замечено подёргивание века — полезны сон и отдых от экрана.',
          'Small eyelid twitching was noticed — sleep and screen breaks help.'
        )
      : pick(
          `Ko‘z qovoqlari holati va pirpiratish tezligi me’yorda (${oc.blinkRatePerMin}/daq).`,
          `Положение век и частота моргания в норме (${oc.blinkRatePerMin}/мин).`,
          `Eyelid position and blinking look normal (${oc.blinkRatePerMin}/min).`
        );
    out.eyelidBadge = ptosis
      ? pick('Asimmetriya', 'Асимметрия', 'Asymmetry')
      : oc.myokymiaFlag
      ? pick('Uchish', 'Миокимия', 'Twitching')
      : pick('Me’yor', 'Норма', 'Normal');
  }

  if (ed) {
    out.edemaText =
      ed.severity === 'none'
        ? pick(
            `Yuzda shish (otyok) aniqlanmadi (${ed.edemaScorePct}%).`,
            `Отёчности лица не выявлено (${ed.edemaScorePct}%).`,
            `No facial puffiness detected (${ed.edemaScorePct}%).`
          )
        : pick(
            `Ko‘z atrofi va yonoqlarda yengil shish kuzatildi (${ed.edemaScorePct}%) — tuz va kechki suyuqlikni kamaytiring.`,
            `Замечена отёчность вокруг глаз и щёк (${ed.edemaScorePct}%) — уменьшите соль и вечернюю жидкость.`,
            `Mild puffiness around the eyes and cheeks (${ed.edemaScorePct}%) — reduce salt and late-evening fluids.`
          );
    out.edemaBadge = `${ed.edemaScorePct}%`;
  }

  if (tr.headTremor.tested || tr.limbTremor.tested) {
    out.tremorText =
      tr.overallClass === 'anomalous_tremor'
        ? pick(
            'Ritmik g‘ayritabiiy titrash belgisi qayd etildi — nevrolog ko‘rigi tavsiya etiladi.',
            'Отмечены признаки ритмичного аномального тремора — рекомендован осмотр невролога.',
            'A rhythmic anomalous tremor pattern was noticed — a neurology check is recommended.'
          )
        : tr.overallClass === 'enhanced_physiological'
        ? pick(
            'Tabiiy mikro-tebranish biroz kuchaygan (charchoq, kofe yoki stress) — dam oling.',
            'Естественная микровибрация усилена (усталость, кофе или стресс) — отдохните.',
            'Natural micro-vibration is slightly amplified (fatigue, caffeine or stress) — rest up.'
          )
        : pick(
            'Bosh va tana muvozanati tabiiy, titrash belgisi yo‘q.',
            'Баланс головы и тела естественный, признаков тремора нет.',
            'Head and body balance look natural, no tremor signs.'
          );
    out.tremorBadge = `${(tr.limbTremor.tested ? tr.limbTremor : tr.headTremor).dominantFreqHz} Hz`;
  }

  return out;
}

/**
 * Translate ONLY the EXECUTED biometric findings into warm, reassuring everyday language.
 * Untested modules return `null` so UI cards, AI prompts, and PDF exports never show fabricated text.
 */
export function getPlainDomainSummaries(
  result: DiagnosticResult,
  lang: Language
): PlainDomainSummaries {
  const exec = result.executedModules;
  const ba = result.bioAge;
  const ageRangeStr = ba.ageRangeLabel || `${ba.ageLow ?? 17}–${ba.ageHigh ?? 19}`;
  const vitScore = ba.vitalityScore ?? 90;
  const jaw = exec.jawTmj ? result.jawTMJ : null;
  const pm = result.painMovement;
  const ht = exec.handTremor && result.handTremor?.handDetected ? result.handTremor : null;
  const asym = exec.faceSymmetry ? result.asymmetry : null;
  const mv = exec.vitalsStress ? result.mentalVibra : null;
  const cs = exec.vitalsStress ? result.cardioSkin : null;
  const oc = exec.eyesPupils ? result.ocular : null;

  const anyFaceScanned =
    exec.faceSymmetry || exec.jawTmj || exec.eyesPupils || exec.vitalsStress || exec.lowerLimbPain;
  const painTested = exec.jawTmj || exec.lowerLimbPain;

  const neckVal = exec.jawTmj ? pm.neckDeltaPSPI ?? 0 : 0;
  const legVal = exec.lowerLimbPain ? pm.legDeltaPSPI ?? 0 : 0;
  const noBodyPain = pm.peakPSPI < 2.5 && neckVal < 1.0 && legVal < 1.0;
  const neckPain = exec.jawTmj && neckVal >= 1.2;
  const legPain = exec.lowerLimbPain && legVal >= 1.2;

  const jawIssue = Boolean(jaw?.jawIssueDetected);
  const jawBiteStrain = jaw?.classification === 'bite_asymmetry_tmj_strain';

  const handIssue = Boolean(ht?.handIssueDetected);
  const handRestingFlag = ht?.classification === 'resting_neurological_flag';
  const affectedFingersStr = ht ? formatAffectedFingersLabel(ht.affectedFingers, lang) : '';

  const neuroNormal = !asym || asym.overallAsymmetryPct < 7.0;
  const stressLow = !mv || mv.stressBurnoutIndex < 40;
  const stressMid = Boolean(mv && mv.stressBurnoutIndex >= 40 && mv.stressBurnoutIndex <= 65);

  const bpmNormal = !cs || (cs.heartRateBpm >= 55 && cs.heartRateBpm <= 90);
  const bpmLow = Boolean(cs && cs.heartRateBpm < 55);

  const eyeFatigue = Boolean(
    oc &&
      (oc.blinkRatePerMin > 17 ||
        oc.blinkRatePerMin < 9 ||
        oc.nystagmusStatus !== 'none' ||
        oc.anisocoriaFlag)
  );

  if (lang === 'uz') {
    const progressSuffix =
      ba?.previousWellnessScore !== undefined
        ? result.wellnessScore >= ba.previousWellnessScore
          ? ` Avvalgi tekshiruvga nisbatan ko‘rsatkichingiz yaxshilangan (${ba.previousWellnessScore} -> ${result.wellnessScore}/100).`
          : ` Avvalgi natija: ${ba.previousWellnessScore}/100.`
        : '';

    const bioAgeCore =
      ba.vitalityStatus === 'rejuvenated'
        ? `Taxminiy yosh oralig‘ingiz ${ageRangeStr} yosh, organizm tetiklik ko‘rsatkichi esa ${vitScore}% — yuz terisi va asab tizimi yaxshi dam olgan.${progressSuffix}`
        : ba.vitalityStatus === 'stressed_aging'
        ? `Taxminiy yosh oralig‘ingiz ${ageRangeStr} yosh (tetiklik: ${vitScore}%) — biroz charchoq sezilmoqda, sifatli uyqu buni tez tiklaydi.${progressSuffix}`
        : `Taxminiy yosh oralig‘ingiz ${ageRangeStr} yosh, umumiy tetiklik darajasi ${vitScore}% — me’yoriy sog‘lom muvozanatda.${progressSuffix}`;

    const bioAgeText = anyFaceScanned ? bioAgeCore : null;
    const bioAgeBadge = anyFaceScanned ? `${ageRangeStr} yosh • ${vitScore}%` : null;

    let jawText: string | null = null;
    let jawBadge: string | null = null;
    if (jaw) {
      const jawSideUz =
        jaw.deviationSide === 'left'
          ? 'chap tomonga'
          : jaw.deviationSide === 'right'
          ? 'o‘ng tomonga'
          : '';
      const sagProf = jaw.sagittalProfile ?? 'orthognathic';
      const sagNoteUz =
        sagProf === 'prognathic'
          ? ' Iyak oldinga bo‘rtib chiqqan tuzilishga ega (Oldinga chiqqan iyak).'
          : sagProf === 'retrognathic'
          ? ' Iyak profil bo‘yicha orqaga tortilgan tuzilishga ega (Orqaga tortilgan iyak).'
          : " Tabiiy muvozanatli jag' va iyak (Orthognathic).";

      jawText =
        (!jawIssue
          ? 'Jag‘ chizig‘i va iyak markazi tekis joylashgan, tishlarni jipslaganda chakka-jag‘ bo‘g‘imida zo‘riqish sezilmadi.'
          : jawBiteStrain
          ? `Tishlarni jipslaganda va boshni burganda iyak markazi biroz ${jawSideUz || 'bir tomonga'} tortishdi hamda chakka-jag‘ bo‘g‘imida taranglik sezildi.`
          : 'Jag‘ va chakka mushaklarida yengil siqilish (asabiy tish jipslash) alomati bor — jag‘ni bo‘sh qo‘yib dam oldirish foydali.') +
        sagNoteUz;
      jawBadge = !jawIssue ? 'Jag‘ tekis' : jawBiteStrain ? 'Tishlash farqi' : 'Jag‘ tarangligi';
    }

    let painText: string | null = null;
    let painBadge: string | null = null;
    if (painTested) {
      if (exec.lowerLimbPain) {
        painText = noBodyPain
          ? 'Tanangizda, bo‘yin va oyoq bo‘g‘imlarida og‘riq belgilari aniqlanmadi, harakatlar erkin.'
          : neckPain && legPain
          ? 'Boshingizni burganda bo‘yin sohasida hamda oyoq/tizza harakatlarida yengil mushak va bo‘g‘im zo‘riqishi sezildi.'
          : neckPain
          ? 'Boshingizni burganda bo‘yin mushaklarida yengil tortishish sezildi (ko‘pincha kompyuterda uzoq o‘tirishdan kelib chiqadi).'
          : legPain
          ? 'Oyoq yoki tizzani qimirlatganda yuz mushaklari yengil og‘riq signalini ko‘rsatdi — bel yoki tizza bo‘g‘imida zo‘riqish bor.'
          : 'Bosh va bo‘yin mushaklarida yengil umumiy taranglik sezildi — biroz dam olish foydali.';
      } else {
        // Strictly cervical / facial scope ONLY (no leg/knee/lumbar claims when lowerLimbPain === false!)
        painText = noBodyPain
          ? 'Bosh va bo‘yin burilishida og‘riq mimikasi aniqlanmadi, bo‘yin harakatlari erkin.'
          : neckPain
          ? 'Boshingizni chap va o‘ngga burganda bo‘yin mushaklarida yengil tortishish sezildi.'
          : 'Yuz va chakka-bo‘yin mushaklarida yengil taranglik sezildi — biroz bo‘shashish foydali.';
      }
      painBadge = noBodyPain ? 'Og‘riq yo‘q' : 'Yengil zo‘riqish';
    }

    let handText: string | null = null;
    let handBadge: string | null = null;
    if (ht) {
      const handSideLabelUz = formatHandednessLabel(ht.handedness, 'uz');
      handText = !handIssue
        ? `${handSideLabelUz} kaftingizni ochiq tutganingizda barmoqlaringiz tekis va barqaror turdi — asab toliqishi yoki titrash yo‘q.`
        : handRestingFlag
        ? `${handSideLabelUz}: ${affectedFingersStr.toLowerCase()} tinch holatda sezilarli titrash aniqlandi — qo‘l nervlari holatini nevrolog shifokor bilan tekshirtirish tavsiya etiladi.`
        : `${handSideLabelUz}ni tutganingizda barmoq uchlarida mayda asabiy titrash sezildi — bu asab tizimi charchagani yoki ko‘p kompyuterda ishlash belgisidir.`;
      handBadge = !handIssue
        ? 'Qo‘l barqaror'
        : handRestingFlag
        ? 'Titrash tekshiruvi'
        : 'Asab charchog‘i';
    }

    const neuroText = asym
      ? neuroNormal
        ? 'Yuzingiz ikki tomoni ham tabassum va mimikada bir xil, ravon ishlayapti — yuz nervi asimmetriyasi yo‘q.'
        : 'Yuzning chap va o‘ng tomoni harakatida biroz farq sezildi. Ehtiyot chorasi sifatida nevrolog shifokorga ko‘rinish tavsiya etiladi.'
      : null;
    const neuroBadge = asym ? (neuroNormal ? 'Bir tekis va sog‘lom' : 'Tekshirish foydali') : null;

    const mentalText = mv
      ? stressLow
        ? `Asab tizimingiz tinch va xotirjam. ${bioAgeCore}`
        : stressMid
        ? `Organizmda yengil charchoq va asab tarangligi bor. ${bioAgeCore}`
        : `Kuchli toliqish va stress belgilari aniqlandi — uyqu rejimini tiklash zarur. ${bioAgeCore}`
      : null;
    const mentalBadge = mv ? `${ageRangeStr} yosh • ${vitScore}%` : null;

    let cardioText: string | null = null;
    let cardioBadge: string | null = null;
    if (cs) {
      const bpmState = bpmNormal
        ? 'tinch va me’yorda'
        : bpmLow
        ? 'biroz sekinlashgan'
        : 'biroz tezlashgan';
      const skinState =
        cs.perfusionStatus === 'pallor'
          ? 'Yuz va lab rangida biroz charchoq oqarishi bor.'
          : cs.perfusionStatus === 'flush'
          ? 'Yuz terisida qon aylanishi biroz faollashgan.'
          : 'Teri va lablarning kislorod bilan to‘yinish rangi sog‘lom.';
      cardioText = `Yurak urishingiz daqiqasiga ${cs.heartRateBpm} marta — ${bpmState}. ${skinState}`;
      cardioBadge = `${cs.heartRateBpm} zarba/daq`;
    }

    const ocularText = oc
      ? eyeFatigue
        ? 'Ko‘zlaringizda ekran charchog‘i va qurish belgilari bor — har 20 daqiqada monitordan uzoqqa qarang.'
        : 'Ko‘zlaringiz ravon harakatlanmoqda, kuchli ekran toliqishi yoki qorachiq o‘zgarishi sezilmadi.'
      : null;
    const ocularBadge = oc ? (eyeFatigue ? 'Ekran charchog‘i' : 'Ko‘zlar tetik') : null;

    // Scoped overall headline — NEVER mentions untested modules!
    const overallHeadline = !anyFaceScanned && ht
      ? !handIssue
        ? 'Qo‘l va barmoq nervlari barqaror va tekis ishlamoqda — patologik titrash aniqlanmadi.'
        : 'Qo‘l barmoqlarida yengil asab charchog‘i (mikro-tremor) kuzatildi (3D Qo‘l modelida ko‘rsatildi).'
      : asym && !neuroNormal
      ? 'Tekshiruv yakunlandi — yuz harakatlarida yengil chap-o‘ng farq sezilgani sababli shifokor maslahati foydali.'
      : jaw && jawIssue
      ? 'Tekshiruv yakunlandi — jag‘ bo‘g‘imi va 3D iyak profilida yengil zo‘riqish aniqlandi (3D Jag‘ modelida ko‘rsatildi).'
      : ht && handIssue
      ? 'Umumiy holatingiz barqaror — qo‘l barmoqlarida yengil asab charchog‘i aniqlandi (3D Qo‘l modelida ko‘rsatildi).'
      : result.triageLevel === 'optimal'
      ? 'Tanlangan tekshiruv bo‘yicha ko‘rsatkichlaringiz a’lo va muvozanatli holatda!'
      : 'Tekshiruv bo‘yicha umumiy holatingiz barqaror — faqat yengil kundalik mushak yoki charchoq tarangligi kuzatildi.';

    return {
      ...buildPlainPhysiologySummaries(result, lang),
      overallHeadline,
      bioAgeText,
      bioAgeBadge,
      jawText,
      jawBadge,
      painText,
      painBadge,
      handText,
      handBadge,
      neuroText,
      neuroBadge,
      mentalText,
      mentalBadge,
      cardioText,
      cardioBadge,
      ocularText,
      ocularBadge,
    };
  }

  if (lang === 'ru') {
    const progressSuffix =
      ba?.previousWellnessScore !== undefined
        ? result.wellnessScore >= ba.previousWellnessScore
          ? ` По сравнению с прошлым сканом индекс вырос (${ba.previousWellnessScore} -> ${result.wellnessScore}/100).`
          : ` Прошлый индекс: ${ba.previousWellnessScore}/100.`
        : '';

    const bioAgeCore =
      ba.vitalityStatus === 'rejuvenated'
        ? `Ваш возрастной диапазон ${ageRangeStr} лет, уровень бодрости ${vitScore}% — отличный запас свежести.${progressSuffix}`
        : ba.vitalityStatus === 'stressed_aging'
        ? `Возрастной диапазон ${ageRangeStr} лет (бодрость: ${vitScore}%) — заметна лёгкая усталость.${progressSuffix}`
        : `Возрастной диапазон ${ageRangeStr} лет, индекс бодрости ${vitScore}% — здоровый баланс.${progressSuffix}`;

    const bioAgeText = anyFaceScanned ? bioAgeCore : null;
    const bioAgeBadge = anyFaceScanned ? `${ageRangeStr} лет • ${vitScore}%` : null;

    let jawText: string | null = null;
    let jawBadge: string | null = null;
    if (jaw) {
      const jawSideRu =
        jaw.deviationSide === 'left' ? 'влево' : jaw.deviationSide === 'right' ? 'вправо' : '';
      const sagProfRu = jaw.sagittalProfile ?? 'orthognathic';
      const sagNoteRu =
        sagProfRu === 'prognathic'
          ? ' По профилю подбородок выдвинут вперёд.'
          : sagProfRu === 'retrognathic'
          ? ' По профилю подбородок смещён назад.'
          : ' Передне-задний профиль подбородка гармонично сбалансирован (Orthognathic).';
      jawText =
        (!jawIssue
          ? 'Линия челюсти и центр подбородка расположены ровно, зажима в челюстных суставах нет.'
          : jawBiteStrain
          ? `При повороте головы подбородок смещается ${jawSideRu || 'в сторону'}, замечено напряжение ВНЧС.`
          : 'Замечено лёгкое напряжение жевательных мышц.') + sagNoteRu;
      jawBadge = !jawIssue ? 'Челюсть ровно' : jawBiteStrain ? 'Асимметрия прикуса' : 'Зажим челюсти';
    }

    let painText: string | null = null;
    let painBadge: string | null = null;
    if (painTested) {
      painText = exec.lowerLimbPain
        ? noBodyPain
          ? 'Признаков боли в шее, спине и суставах ног не выявлено, движения свободные.'
          : neckPain && legPain
          ? 'При повороте головы и движении ногами замечено лёгкое мышечно-суставное напряжение.'
          : neckPain
          ? 'При повороте головы замечено лёгкое натяжение в мышцах шеи.'
          : legPain
          ? 'При движении ногами мышцы лица показали лёгкий сигнал дискомфорта в пояснице или коленях.'
          : 'Отмечается небольшая усталость мышц головы и шеи.'
        : noBodyPain
        ? 'При поворотах головы признаков боли в лице и шее не выявлено, движения свободные.'
        : 'При поворотах головы замечено лёгкое натяжение мышц шеи.';
      painBadge = noBodyPain ? 'Боли нет' : 'Лёгкий зажим';
    }

    let handText: string | null = null;
    let handBadge: string | null = null;
    if (ht) {
      handText = !handIssue
        ? 'Когда вы держали ладонь неподвижно, пальцы оставались ровными и устойчивыми — нервной дрожи нет.'
        : handRestingFlag
        ? `${affectedFingersStr} замечена выраженная дрожь в покое — рекомендуется консультация невролога.`
        : 'В кончиках пальцев замечена мелкая усталостная микро-дрожь — признак утомления нервной системы.';
      handBadge = !handIssue ? 'Кисть стабильна' : handRestingFlag ? 'Проверка тремора' : 'Усталость нервов';
    }

    const neuroText = asym
      ? neuroNormal
        ? 'Обе стороны лица работают ровно и симметрично — признаков слабости лицевого нерва нет.'
        : 'Замечена небольшая разница в движении левой и правой стороны лица.'
      : null;
    const neuroBadge = asym ? (neuroNormal ? 'Ровно и симметрично' : 'Нужно внимание') : null;

    const mentalText = mv
      ? stressLow
        ? `Ваша нервная система спокойна и устойчива. ${bioAgeCore}`
        : stressMid
        ? `В организме есть лёгкая усталость и напряжение. ${bioAgeCore}`
        : `Обнаружены признаки сильного переутомления. ${bioAgeCore}`
      : null;
    const mentalBadge = mv ? `${ageRangeStr} лет • ${vitScore}%` : null;

    let cardioText: string | null = null;
    let cardioBadge: string | null = null;
    if (cs) {
      const bpmState = bpmNormal ? 'спокойный и в норме' : bpmLow ? 'слегка замедленный' : 'слегка учащённый';
      cardioText = `Ваш пульс ${cs.heartRateBpm} уд/мин — ${bpmState}.`;
      cardioBadge = `${cs.heartRateBpm} уд/мин`;
    }

    const ocularText = oc
      ? eyeFatigue
        ? 'В глазах заметны признаки экранной усталости — каждые 20 минут переводите взгляд вдаль.'
        : 'Движения глаз ровные и спокойные, выраженной зрительной усталости нет.'
      : null;
    const ocularBadge = oc ? (eyeFatigue ? 'Усталость от экрана' : 'Глаза в норме') : null;

    const overallHeadline = !anyFaceScanned && ht
      ? !handIssue
        ? 'Кисть и нервы пальцев стабильны — патологического тремора не выявлено.'
        : 'В кончиках пальцев замечена лёгкая усталостная микро-дрожь (показана на 3D-модели кисти).'
      : asym && !neuroNormal
      ? 'Проверка завершена — из-за небольшой разницы в мимике лица желательно проконсультироваться с врачом.'
      : jaw && jawIssue
      ? 'Проверка завершена — замечено лёгкое напряжение челюстного сустава и прикуса (показано на 3D-модели челюсти).'
      : ht && handIssue
      ? 'Состояние стабильное — в кончиках пальцев замечена лёгкая усталостная микро-дрожь.'
      : result.triageLevel === 'optimal'
      ? 'По проверенным модулям ваши показатели отличные и гармонично сбалансированы!'
      : 'По проверенным модулям состояние стабильное — отмечено лишь лёгкое повседневное напряжение.';

    return {
      ...buildPlainPhysiologySummaries(result, lang),
      overallHeadline,
      bioAgeText,
      bioAgeBadge,
      jawText,
      jawBadge,
      painText,
      painBadge,
      handText,
      handBadge,
      neuroText,
      neuroBadge,
      mentalText,
      mentalBadge,
      cardioText,
      cardioBadge,
      ocularText,
      ocularBadge,
    };
  }

  // English
  const progressSuffix =
    ba?.previousWellnessScore !== undefined
      ? result.wellnessScore >= ba.previousWellnessScore
        ? ` Your score improved since your last visit (${ba.previousWellnessScore} -> ${result.wellnessScore}/100).`
        : ` Previous score: ${ba.previousWellnessScore}/100.`
      : '';

  const bioAgeCore =
    ba.vitalityStatus === 'rejuvenated'
      ? `Your estimated age bracket is ${ageRangeStr} yrs with a Vitality Score of ${vitScore}% — looking fresh and resilient.${progressSuffix}`
      : ba.vitalityStatus === 'stressed_aging'
      ? `Your estimated age bracket is ${ageRangeStr} yrs (Vitality: ${vitScore}%) — showing mild fatigue.${progressSuffix}`
      : `Your estimated age bracket is ${ageRangeStr} yrs with a healthy Vitality Score of ${vitScore}%.${progressSuffix}`;

  const bioAgeText = anyFaceScanned ? bioAgeCore : null;
  const bioAgeBadge = anyFaceScanned ? `${ageRangeStr} yrs • ${vitScore}%` : null;

  let jawText: string | null = null;
  let jawBadge: string | null = null;
  if (jaw) {
    const jawSideEn =
      jaw.deviationSide === 'left'
        ? 'slightly to the left'
        : jaw.deviationSide === 'right'
        ? 'slightly to the right'
        : '';
    const sagProfEn = jaw.sagittalProfile ?? 'orthognathic';
    const sagNoteEn =
      sagProfEn === 'prognathic'
        ? ' Sagittal profile shows anterior chin protrusion.'
        : sagProfEn === 'retrognathic'
        ? ' Sagittal profile shows posterior chin retrusion.'
        : ' Sagittal front-to-back chin projection is orthognathically balanced.';
    jawText =
      (!jawIssue
        ? 'Your jawline and chin sit centered and balanced, with no signs of jaw-joint clenching.'
        : jawBiteStrain
        ? `During head turns, your chin shifts ${jawSideEn || 'off-center'} with mild TMJ tension.`
        : 'Mild jaw-muscle tightness was noticed — unclenching your teeth during desk work will help.') +
      sagNoteEn;
    jawBadge = !jawIssue ? 'Jaw Aligned' : jawBiteStrain ? 'Bite Shift' : 'Mild TMJ Tension';
  }

  let painText: string | null = null;
  let painBadge: string | null = null;
  if (painTested) {
    painText = exec.lowerLimbPain
      ? noBodyPain
        ? 'No signs of neck, back, or leg joint pain were detected — movements look comfortable.'
        : neckPain && legPain
        ? 'Head turns and leg movements showed mild neck and lower-body joint tightness.'
        : neckPain
        ? 'Turning your head showed mild neck muscle tightness.'
        : legPain
        ? 'Leg movement triggered a subtle discomfort reflex indicating mild lower-back or knee strain.'
        : 'Mild tension in the forehead and neck muscles was noticed.'
      : noBodyPain
      ? 'No signs of facial or cervical neck pain were detected during head turns.'
      : 'Turning your head showed mild cervical neck muscle tightness.';
    painBadge = noBodyPain ? 'No Pain' : 'Mild Tightness';
  }

  let handText: string | null = null;
  let handBadge: string | null = null;
  if (ht) {
    handText = !handIssue
      ? 'When holding your open palm still, your fingers stayed steady and calm with no signs of nerve fatigue or tremor.'
      : handRestingFlag
      ? `Noticeable resting tremor was detected in the ${affectedFingersStr.toLowerCase()} — checking in with a neurologist is advised.`
      : 'While holding your hand still, tiny nerve micro-tremors were noticed in your fingertips.';
    handBadge = !handIssue ? 'Steady Hand' : handRestingFlag ? 'Tremor Check' : 'Nerve Fatigue';
  }

  const neuroText = asym
    ? neuroNormal
      ? 'Both sides of your face move evenly — no signs of facial nerve weakness.'
      : 'A slight difference in movement between the left and right sides of your face was noticed.'
    : null;
  const neuroBadge = asym ? (neuroNormal ? 'Even & Healthy' : 'Check Advised') : null;

  const mentalText = mv
    ? stressLow
      ? `Your nervous system is calm and steady. ${bioAgeCore}`
      : stressMid
      ? `Your body shows mild tiredness and nervous tension. ${bioAgeCore}`
      : `Signs of strong fatigue and stress were detected. ${bioAgeCore}`
    : null;
  const mentalBadge = mv ? `${ageRangeStr} yrs • ${vitScore}%` : null;

  let cardioText: string | null = null;
  let cardioBadge: string | null = null;
  if (cs) {
    const bpmState = bpmNormal ? 'calm and normal' : bpmLow ? 'slightly slower' : 'slightly faster';
    cardioText = `Your heart beats ${cs.heartRateBpm} times per minute — ${bpmState}.`;
    cardioBadge = `${cs.heartRateBpm} BPM`;
  }

  const ocularText = oc
    ? eyeFatigue
      ? 'Your eyes show signs of screen tiredness — look away from the monitor every 20 minutes.'
      : 'Your eyes move smoothly and look well-rested.'
    : null;
  const ocularBadge = oc ? (eyeFatigue ? 'Screen Fatigue' : 'Eyes Rested') : null;

  const overallHeadline = !anyFaceScanned && ht
    ? !handIssue
      ? 'Your hand and finger nerves look steady and calm — no pathological tremor detected.'
      : 'Mild nerve-fatigue fingertip tremor was noticed (highlighted on your 3D Hand model).'
    : asym && !neuroNormal
    ? 'Scan complete — a slight left-right facial movement difference makes a routine neurology checkup worthwhile.'
    : jaw && jawIssue
    ? 'Scan complete — mild jaw-joint / bite tension was noticed (highlighted on your 3D Jaw/TMJ model).'
    : ht && handIssue
    ? 'Overall state is steady — mild fingertip micro-tremor was noticed (highlighted on your 3D Hand model).'
    : result.triageLevel === 'optimal'
    ? 'Across all tested modules, your measurements look calm, aligned, and healthy!'
    : 'Across the tested modules, your state is stable — showing only mild everyday muscle tension.';

  const physPlain = buildPlainPhysiologySummaries(result, lang);

  return {
    overallHeadline,
    bioAgeText,
    bioAgeBadge,
    jawText,
    jawBadge,
    painText,
    painBadge,
    handText,
    handBadge,
    neuroText,
    neuroBadge,
    mentalText,
    mentalBadge,
    cardioText,
    cardioBadge,
    ocularText,
    ocularBadge,
    ...physPlain,
  };
}

/**
 * Module-Scoped Human-Friendly Clinical Report Engine:
 * Outputs bullets, home-care steps, and doctor guidance ONLY for modules executed in the current scan.
 */
export function generateCombinatorialClinicalReport(
  result: DiagnosticResult,
  lang: Language
): string {
  const exec = result.executedModules;
  const plain = getPlainDomainSummaries(result, lang);
  const jaw = exec.jawTmj ? result.jawTMJ : null;
  const pm = result.painMovement;
  const ht = exec.handTremor && result.handTremor?.handDetected ? result.handTremor : null;
  const asym = exec.faceSymmetry ? result.asymmetry : null;
  const mv = exec.vitalsStress ? result.mentalVibra : null;
  const oc = exec.eyesPupils ? result.ocular : null;

  const jawStrain = Boolean(jaw?.jawIssueDetected);
  const neckPain = exec.jawTmj && (pm.neckDeltaPSPI ?? 0) >= 1.2;
  const legPain = exec.lowerLimbPain && (pm.legDeltaPSPI ?? 0) >= 1.2;
  const handFatigue = Boolean(ht?.handIssueDetected);
  const neuroAlert = Boolean(asym && asym.overallAsymmetryPct >= 7.0);
  const highStress = Boolean(mv && mv.stressBurnoutIndex >= 40);
  const eyeStrain = Boolean(
    oc && (oc.blinkRatePerMin > 17 || oc.blinkRatePerMin < 9 || oc.nystagmusStatus !== 'none')
  );

  if (lang === 'uz') {
    const bulletsUz: string[] = [];
    if (plain.jawText) bulletsUz.push(`- **Jag‘ tuzilishi, iyak va tishlash muvozanati:** ${plain.jawText}`);
    if (plain.neuroText) bulletsUz.push(`- **Yuz simmetriyasi:** ${plain.neuroText}`);
    if (plain.painText) bulletsUz.push(`- **Bo‘yin va harakat qulayligi:** ${plain.painText}`);
    if (plain.handText) bulletsUz.push(`- **Qo‘l va barmoq asablari:** ${plain.handText}`);
    if (plain.cardioText) bulletsUz.push(`- **Yurak va qon aylanishi:** ${plain.cardioText}`);
    if (plain.ocularText) bulletsUz.push(`- **Ko‘zlar va nigoh barqarorligi:** ${plain.ocularText}`);
    if (plain.thermalText) bulletsUz.push(`- **Termo va teri qon oqimi:** ${plain.thermalText}`);
    if (plain.lipText) bulletsUz.push(`- **Lablar va og‘iz burchaklari:** ${plain.lipText}`);
    if (plain.eyelidText) bulletsUz.push(`- **Qovoq dinamikasi:** ${plain.eyelidText}`);
    if (plain.edemaText) bulletsUz.push(`- **Shish (Edema) tekshiruvi:** ${plain.edemaText}`);
    if (plain.tremorText) bulletsUz.push(`- **Tremor va muvozanat:** ${plain.tremorText}`);
    if (plain.microSignalText) {
      bulletsUz.push(`- **Mikro-harakat va tez reaksiya tahlili:** ${plain.microSignalText}`);
    }
    for (const cb of result.physiology?.crossBiomarkers ?? []) {
      if (cb.triggered) bulletsUz.push(`- **Majmuaviy tahlil (${cb.userTitle}):** ${cb.userSummary}`);
    }
    if (bulletsUz.length === 0 && plain.bioAgeText) {
      bulletsUz.push(`- **Umumiy tetiklik:** ${plain.bioAgeText}`);
    }

    const tipsUz: string[] = [];
    if (exec.jawTmj && (jawStrain || tipsUz.length === 0)) {
      tipsUz.push(
        '**Jag‘ va tish bo‘g‘imini bo‘shashtiring:** Ish paytida tishlarni qattiq jipslab o‘tirmaslikka e’tibor bering (til uchi tanglayda, tishlar orasida 2 mm bo‘shliq tursin), ovqatni ikkala tomonda teng chaynang.'
      );
    }
    if (exec.handTremor && ht && (handFatigue || tipsUz.length === 0)) {
      tipsUz.push(
        '**Qo‘l va bilak asablarini dam oldiring:** Sichqoncha va klaviaturadan 15–20 daqiqa tanaffus qiling, barmoqlarni ohista cho‘zing hamda qahva iste’molini kamaytiring.'
      );
    }
    if (exec.jawTmj && neckPain) {
      tipsUz.push(
        '**Bo‘yin va yelkani bo‘shashtiring:** Kompyuter ekranini ko‘z balandligiga to‘g‘rilang va yelkalarni sekin aylantiring.'
      );
    }
    if (exec.lowerLimbPain && legPain) {
      tipsUz.push(
        '**Bel va tizzalarni asrang:** Har 40 daqiqada o‘rindan turib yengil yuring va stulda belingizga tayanch qo‘ying.'
      );
    }
    if ((exec.eyesPupils && eyeStrain) || (exec.vitalsStress && highStress) || tipsUz.length === 0) {
      tipsUz.push(
        '**Dam olish va tiklanish:** Ekran oldida muntazam tanaffus qiling, 3 daqiqa sokin chuqur nafas mashqini bajaring va sifatli uyquga e’tibor bering.'
      );
    }

    const doctorUz =
      neuroAlert || ht?.classification === 'resting_neurological_flag'
        ? '**Nevrolog shifokorga** ko‘rinish foydali.'
        : jaw?.classification === 'bite_asymmetry_tmj_strain' || (exec.jawTmj && jawStrain)
        ? 'Jag‘ bo‘g‘imi qirsillashi yoki tishlash noqulayligi saqlansa, **Stomatolog-gnatolog** maslahatini oling.'
        : handFatigue
        ? 'Agar barmoqlardagi mayda titrash dam olgandan keyin ham saqlansa, **Nevrolog** maslahatini oling.'
        : legPain || neckPain
        ? 'Agar mushak yoki bo‘g‘im tortishishi saqlansa, **Ortoped** yoki **Nevrologga** uchrang.'
        : 'Hozircha shoshilinch shifokor ko‘rigiga ehtiyoj yo‘q — profilaktika uchun **Oilaviy shifokor / Stomatolog** ko‘rigi yetarli.';

    return `### 1. Umumiy holatingiz qanday?
${plain.overallHeadline}${plain.bioAgeText ? ` ${plain.bioAgeText}` : ''}

### 2. Tekshirilgan yo‘nalishlarda nimalar kuzatildi?
${bulletsUz.join('\n')}

### 3. Bugun o‘zingizga qanday yordam berishingiz mumkin?
${tipsUz.slice(0, 4).map((tItem, i) => `${i + 1}. ${tItem}`).join('\n')}

### 4. Qaysi shifokorga ko‘rinish foydali?
- ${doctorUz}
- **Muhim eslatma:** Agar to‘satdan yuz qiyshayishi, nutq buzilishi yoki kuchli og‘riq paydo bo‘lsa, darhol **103 tez yordamga** murojaat qiling.`;
  }

  if (lang === 'ru') {
    const bulletsRu: string[] = [];
    if (plain.jawText) bulletsRu.push(`- **Челюсть, профиль подбородка и ВНЧС:** ${plain.jawText}`);
    if (plain.neuroText) bulletsRu.push(`- **Симметрия лица:** ${plain.neuroText}`);
    if (plain.painText) bulletsRu.push(`- **Комфорт движений:** ${plain.painText}`);
    if (plain.handText) bulletsRu.push(`- **Кисть и нервы пальцев:** ${plain.handText}`);
    if (plain.cardioText) bulletsRu.push(`- **Сердце и кровообращение:** ${plain.cardioText}`);
    if (plain.ocularText) bulletsRu.push(`- **Глаза и зрительный тонус:** ${plain.ocularText}`);
    if (plain.thermalText) bulletsRu.push(`- **Термо-прокси и перфузия:** ${plain.thermalText}`);
    if (plain.lipText) bulletsRu.push(`- **Губы и уголки рта:** ${plain.lipText}`);
    if (plain.eyelidText) bulletsRu.push(`- **Динамика век:** ${plain.eyelidText}`);
    if (plain.edemaText) bulletsRu.push(`- **Отёчность лица:** ${plain.edemaText}`);
    if (plain.tremorText) bulletsRu.push(`- **Микротремор и баланс:** ${plain.tremorText}`);
    if (plain.microSignalText) {
      bulletsRu.push(`- **Анализ микро-сигналов и скорости реакции:** ${plain.microSignalText}`);
    }
    for (const cb of result.physiology?.crossBiomarkers ?? []) {
      if (cb.triggered) bulletsRu.push(`- **Комплексный синтез (${cb.userTitle}):** ${cb.userSummary}`);
    }
    if (bulletsRu.length === 0 && plain.bioAgeText) {
      bulletsRu.push(`- **Бодрость организма:** ${plain.bioAgeText}`);
    }

    const tipsRu: string[] = [];
    if (exec.jawTmj && (jawStrain || tipsRu.length === 0)) {
      tipsRu.push(
        '**Расслабьте челюсть и суставы ВНЧС:** Следите, чтобы днём зубы не были плотно сжаты (кончик языка у нёба, между зубами зазор 2 мм).'
      );
    }
    if (exec.handTremor && ht && (handFatigue || tipsRu.length === 0)) {
      tipsRu.push(
        '**Дайте отдых кистям:** Отложите мышь и телефон на 15–20 минут и плавно разомните запястья.'
      );
    }
    if (exec.jawTmj && neckPain) {
      tipsRu.push('**Разгрузите шею:** Поднимите экран на уровень глаз и мягко разомните плечи.');
    }
    if (exec.lowerLimbPain && legPain) {
      tipsRu.push('**Поддержите поясницу и суставы:** Вставайте пройтись каждые 40 минут.');
    }
    if ((exec.eyesPupils && eyeStrain) || (exec.vitalsStress && highStress) || tipsRu.length === 0) {
      tipsRu.push('**Восстановление:** Делайте короткие паузы у экрана, подышите спокойно 3 минуты и выспитесь.');
    }

    const doctorRu =
      neuroAlert || ht?.classification === 'resting_neurological_flag'
        ? 'Рекомендуется показаться **врачу-неврологу**.'
        : jaw?.classification === 'bite_asymmetry_tmj_strain' || (exec.jawTmj && jawStrain)
        ? 'При щелчках или дискомфорте прикуса полезна консультация **стоматолога-гнатолога**.'
        : handFatigue
        ? 'Если дрожь в пальцах сохраняется после отдыха, обратитесь к **неврологу**.'
        : legPain || neckPain
        ? 'При сохраняющемся дискомфорте полезно обратиться к **ортопеду** или **неврологу**.'
        : 'Срочный визит к врачу сейчас не требуется — достаточно плановой профилактики.';

    return `### 1. Как ваше общее состояние?
${plain.overallHeadline}${plain.bioAgeText ? ` ${plain.bioAgeText}` : ''}

### 2. Что наблюдалось в проверенных модулях?
${bulletsRu.join('\n')}

### 3. Как вы можете помочь себе уже сегодня?
${tipsRu.slice(0, 4).map((tItem, i) => `${i + 1}. ${tItem}`).join('\n')}

### 4. К какому врачу полезно обратиться?
- ${doctorRu}
- **Важно помнить:** При внезапной асимметрии лица, нарушении речи или острой боли немедленно вызывайте **скорую помощь (103 / 112)**.`;
  }

  const bulletsEn: string[] = [];
  if (plain.jawText) bulletsEn.push(`- **Jaw, Chin Profile & TMJ Alignment:** ${plain.jawText}`);
  if (plain.neuroText) bulletsEn.push(`- **Face Symmetry:** ${plain.neuroText}`);
  if (plain.painText) bulletsEn.push(`- **Movement Comfort:** ${plain.painText}`);
  if (plain.handText) bulletsEn.push(`- **Hand & Finger Nerves:** ${plain.handText}`);
  if (plain.cardioText) bulletsEn.push(`- **Heart & Circulation:** ${plain.cardioText}`);
  if (plain.ocularText) bulletsEn.push(`- **Eyes & Gaze Stability:** ${plain.ocularText}`);
  if (plain.thermalText) bulletsEn.push(`- **Thermal & Vasomotor Status:** ${plain.thermalText}`);
  if (plain.lipText) bulletsEn.push(`- **Lip Color & Moisture:** ${plain.lipText}`);
  if (plain.eyelidText) bulletsEn.push(`- **Eyelid Dynamics:** ${plain.eyelidText}`);
  if (plain.edemaText) bulletsEn.push(`- **Facial Edema Check:** ${plain.edemaText}`);
  if (plain.tremorText) bulletsEn.push(`- **Tremor & Balance Spectrum:** ${plain.tremorText}`);
  if (plain.microSignalText) {
    bulletsEn.push(`- **Micro-Movement & Reflex Speed Analysis:** ${plain.microSignalText}`);
  }
  for (const cb of result.physiology?.crossBiomarkers ?? []) {
    if (cb.triggered) bulletsEn.push(`- **Cross-Biomarker Alert (${cb.userTitle}):** ${cb.userSummary}`);
  }
  if (bulletsEn.length === 0 && plain.bioAgeText) {
    bulletsEn.push(`- **Vitality:** ${plain.bioAgeText}`);
  }

  const tipsEn: string[] = [];
  if (exec.jawTmj && (jawStrain || tipsEn.length === 0)) {
    tipsEn.push(
      '**Unclench & relax your jaw:** Keep a tiny 2 mm gap between your upper and lower teeth while working at a screen and chew evenly on both sides.'
    );
  }
  if (exec.handTremor && ht && (handFatigue || tipsEn.length === 0)) {
    tipsEn.push(
      '**Rest your hands and wrist nerves:** Step away from your mouse and keyboard for 15–20 minutes and gently stretch your fingers.'
    );
  }
  if (exec.jawTmj && neckPain) {
    tipsEn.push('**Ease neck posture:** Align your monitor with eye level and relax your shoulders.');
  }
  if (exec.lowerLimbPain && legPain) {
    tipsEn.push('**Support lower back & knees:** Stand up for a light walk every 40 minutes.');
  }
  if ((exec.eyesPupils && eyeStrain) || (exec.vitalsStress && highStress) || tipsEn.length === 0) {
    tipsEn.push(
      '**Rest & recovery:** Take short screen breaks, practice 3 minutes of slow breathing, and get restorative sleep tonight.'
    );
  }

  const doctorEn =
    neuroAlert || ht?.classification === 'resting_neurological_flag'
      ? 'Checking in with a **Neurologist** is recommended.'
      : jaw?.classification === 'bite_asymmetry_tmj_strain' || (exec.jawTmj && jawStrain)
      ? 'If you notice jaw clicking or bite soreness, a **TMJ Dentist / Prosthodontist** checkup is helpful.'
      : handFatigue
      ? 'If mild fingertip tremor persists after good rest, consider seeing a **Neurologist**.'
      : legPain || neckPain
      ? 'If muscle or joint tightness persists, consider seeing an **Orthopedic / Physical Medicine doctor**.'
      : 'No urgent specialist visit is needed right now — routine preventive care is sufficient.';

  return `### 1. How is your overall health today?
${plain.overallHeadline}${plain.bioAgeText ? ` ${plain.bioAgeText}` : ''}

### 2. What did we notice in the tested modules?
${bulletsEn.join('\n')}

### 3. How can you help yourself feel better today?
${tipsEn.slice(0, 4).map((tItem, i) => `${i + 1}. ${tItem}`).join('\n')}

### 4. Which doctor would be helpful to see?
- ${doctorEn}
- **Important safety note:** If you ever notice sudden facial drooping, speech trouble, or severe acute pain, call **Emergency Services** right away.`;
}
