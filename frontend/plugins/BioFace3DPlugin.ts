import { canonicalize3DFaceLandmarks } from '@/lib/facialMath';
import {
  Annotation3D,
  DiagnosticResult,
  Language,
  PersonalizedFaceAnatomy3D,
  PhysiologicalOverlayPluginMode,
  Point3D,
} from '@/types/diagnostic';

export interface AnthropometricLandmarkSpec {
  code: string;
  index: number;
  label: string;
  region:
    | 'forehead'
    | 'nasal'
    | 'periorbital'
    | 'eyelid_right'
    | 'eyelid_left'
    | 'malar_right'
    | 'malar_left'
    | 'oral_lip'
    | 'jaw_chin';
}

/**
 * Standardized Anthropometric Craniofacial Topology mapped onto MediaPipe 478 vertices.
 */
export const ANTHROPOMETRIC_LANDMARKS: Record<string, AnthropometricLandmarkSpec> = {
  GLABELLA: { code: 'G', index: 9, label: 'Glabella', region: 'forehead' },
  NASION: { code: 'N', index: 168, label: 'Nasion', region: 'nasal' },
  PRONASALE: { code: 'Prn', index: 1, label: 'Pronasale', region: 'nasal' },
  SUBNASALE: { code: 'Sn', index: 2, label: 'Subnasale', region: 'nasal' },
  LABIALE_SUPERIUS: { code: 'Ls', index: 0, label: 'Labiale Superius', region: 'oral_lip' },
  STOMION: { code: 'Sto', index: 13, label: 'Stomion', region: 'oral_lip' },
  LABIALE_INFERIUS: { code: 'Li', index: 17, label: 'Labiale Inferius', region: 'oral_lip' },
  CHEILION_RIGHT: { code: 'ChR', index: 61, label: 'Cheilion (R)', region: 'oral_lip' },
  CHEILION_LEFT: { code: 'ChL', index: 291, label: 'Cheilion (L)', region: 'oral_lip' },
  POGONION: { code: 'Pg', index: 199, label: 'Pogonion', region: 'jaw_chin' },
  GNATHION: { code: 'Gn', index: 152, label: 'Gnathion', region: 'jaw_chin' },
  GONION_RIGHT: { code: 'GoR', index: 172, label: 'Gonion (R)', region: 'jaw_chin' },
  GONION_LEFT: { code: 'GoL', index: 397, label: 'Gonion (L)', region: 'jaw_chin' },
  ZYGION_RIGHT: { code: 'ZyR', index: 123, label: 'Zygion (R)', region: 'malar_right' },
  ZYGION_LEFT: { code: 'ZyL', index: 352, label: 'Zygion (L)', region: 'malar_left' },
  MALAR_RIGHT: { code: 'MaR', index: 50, label: 'Malar Eminence (R)', region: 'malar_right' },
  MALAR_LEFT: { code: 'MaL', index: 280, label: 'Malar Eminence (L)', region: 'malar_left' },
  INFRAORBITAL_RIGHT: { code: 'OrR', index: 230, label: 'Infraorbital (R)', region: 'periorbital' },
  INFRAORBITAL_LEFT: { code: 'OrL', index: 450, label: 'Infraorbital (L)', region: 'periorbital' },
  ENDOCANTHION_RIGHT: { code: 'EnR', index: 133, label: 'Endocanthion (R)', region: 'eyelid_right' },
  EXOCANTHION_RIGHT: { code: 'ExR', index: 33, label: 'Exocanthion (R)', region: 'eyelid_right' },
  PALPEBRALE_SUP_RIGHT: { code: 'PsR', index: 159, label: 'Palpebrale Sup. (R)', region: 'eyelid_right' },
  PALPEBRALE_INF_RIGHT: { code: 'PiR', index: 145, label: 'Palpebrale Inf. (R)', region: 'eyelid_right' },
  ENDOCANTHION_LEFT: { code: 'EnL', index: 362, label: 'Endocanthion (L)', region: 'eyelid_left' },
  EXOCANTHION_LEFT: { code: 'ExL', index: 263, label: 'Exocanthion (L)', region: 'eyelid_left' },
  PALPEBRALE_SUP_LEFT: { code: 'PsL', index: 386, label: 'Palpebrale Sup. (L)', region: 'eyelid_left' },
  PALPEBRALE_INF_LEFT: { code: 'PiL', index: 374, label: 'Palpebrale Inf. (L)', region: 'eyelid_left' },
};

export interface BioFaceVectorMarker {
  id: string;
  landmarkIndex: number;
  dx: number;
  dy: number;
  dz: number;
  color: string;
  label: string;
}

export interface BioFaceRegionTint {
  anchorLandmark: number;
  radius: number;
  colorRgb: [number, number, number];
  intensity: number;
}

export interface BioFacePluginVisuals {
  mode: PhysiologicalOverlayPluginMode;
  badgeTitle: string;
  badgeDetail: string;
  badgeTone: 'normal' | 'warning' | 'critical';
  regionTints: BioFaceRegionTint[];
  annotations: Annotation3D[];
  vectors: BioFaceVectorMarker[];
}

/**
 * Multi-view canonical 1:1 sculpted mesh preserving authentic user cranial, malar & jaw proportions.
 */
export function buildCanonicalPhysiologicalMesh(
  rawLandmarks: Point3D[],
  videoAspect: number,
  anatomy3D?: PersonalizedFaceAnatomy3D | null
): Point3D[] {
  // Multi-view lateral calibration already embeds true sagittal Z-depth — never re-pitch it.
  if (anatomy3D?.lateralCalibrated) return rawLandmarks;
  return canonicalize3DFaceLandmarks(rawLandmarks, videoAspect);
}

/**
 * Generate interactive 3D physiological layer overlays (colortints, callout anchors, vector arrows)
 * scoped strictly to evaluated physiological outputs inside DiagnosticResult.
 */
export function buildPluginOverlayVisuals(
  result: DiagnosticResult | null,
  mode: PhysiologicalOverlayPluginMode | null,
  lang: Language
): BioFacePluginVisuals | null {
  if (!result || !mode) return null;

  const phys = result.physiology;
  const thermal = phys?.thermalVasomotor ?? null;
  const lip = phys?.lipAnalysis ?? null;
  const ocular = phys?.ocularEyelid ?? null;
  const edema = phys?.facialEdema ?? null;
  const tremor = phys?.tremorAnalysis ?? null;

  if (mode === 'thermal') {
    const temp = thermal?.estimatedTempC ?? 36.6;
    const isHot = thermal?.status === 'hyperemic_subfebrile';
    const isCold = thermal?.status === 'vasoconstriction_pallor';
    const malarRgb: [number, number, number] = isHot
      ? [239, 68, 68]
      : isCold
      ? [96, 165, 250]
      : [251, 146, 60];
    const foreheadRgb: [number, number, number] = isHot
      ? [249, 115, 22]
      : isCold
      ? [56, 189, 248]
      : [52, 211, 153];

    const regionTints: BioFaceRegionTint[] = [
      { anchorLandmark: 9, radius: 0.24, colorRgb: foreheadRgb, intensity: isHot || isCold ? 0.85 : 0.48 },
      { anchorLandmark: 50, radius: 0.19, colorRgb: malarRgb, intensity: isHot || isCold ? 0.9 : 0.56 },
      { anchorLandmark: 280, radius: 0.19, colorRgb: malarRgb, intensity: isHot || isCold ? 0.9 : 0.56 },
      {
        anchorLandmark: 230,
        radius: 0.11,
        colorRgb: [99, 102, 241],
        intensity: (thermal?.darkCirclesSeverityPct ?? 20) >= 48 ? 0.72 : 0.25,
      },
      {
        anchorLandmark: 450,
        radius: 0.11,
        colorRgb: [99, 102, 241],
        intensity: (thermal?.darkCirclesSeverityPct ?? 20) >= 48 ? 0.72 : 0.25,
      },
    ];

    const badgeTitle =
      lang === 'uz'
        ? `Termo / Qon oqimi (~${temp.toFixed(1)}°C)`
        : lang === 'ru'
        ? `Термо / Перфузия (~${temp.toFixed(1)}°C)`
        : `Thermal / Vasomotor (~${temp.toFixed(1)}°C)`;
    const badgeDetail = isHot
      ? lang === 'uz'
        ? `Yonoq/peshona qizarishi va harorat proksisi oshgan (a*=${thermal?.rednessIndexA ?? 14}).`
        : lang === 'ru'
        ? `Повышенная гиперемия и прокси-температура (a*=${thermal?.rednessIndexA ?? 14}).`
        : `Elevated facial hyperemia / warm vascular proxy (a*=${thermal?.rednessIndexA ?? 14}).`
      : isCold
      ? lang === 'uz'
        ? `Teri oqarishi va tomir torayishi (${thermal?.pallorScorePct ?? 60}%).`
        : lang === 'ru'
        ? `Бледность кожи и вазоконстрикция (${thermal?.pallorScorePct ?? 60}%).`
        : `Vasoconstriction / pale cutaneous perfusion (${thermal?.pallorScorePct ?? 60}%).`
      : lang === 'uz'
      ? `Me'yoriy teri qon oqimi (ko'z osti soyasi ${thermal?.darkCirclesSeverityPct ?? 20}%).`
      : lang === 'ru'
      ? `Нормальный тонус сосудов (тёмные круги ${thermal?.darkCirclesSeverityPct ?? 20}%).`
      : `Balanced facial perfusion (dark circles ${thermal?.darkCirclesSeverityPct ?? 20}%).`;

    return {
      mode,
      badgeTitle,
      badgeDetail,
      badgeTone: isHot ? 'critical' : isCold ? 'warning' : 'normal',
      regionTints,
      annotations: [
        {
          id: 'plug-thermal-forehead',
          landmarkIndex: ANTHROPOMETRIC_LANDMARKS.GLABELLA.index,
          title: `T_est ~${temp.toFixed(1)}°C`,
          detail: `CIELAB a* ${thermal?.rednessIndexA ?? 12.5} · Pallor ${thermal?.pallorScorePct ?? 18}%`,
          severity: isHot ? 'critical' : isCold ? 'warning' : 'info',
        },
        {
          id: 'plug-thermal-malar',
          landmarkIndex: ANTHROPOMETRIC_LANDMARKS.MALAR_RIGHT.index,
          title: lang === 'uz' ? 'Yanoq tomir zonasi' : lang === 'ru' ? 'Скуловая зона' : 'Malar Perfusion',
          detail: `Sclera b* ${thermal?.jaundiceScleraB ?? 7} · Dark Circles ${thermal?.darkCirclesSeverityPct ?? 20}%`,
          severity: thermal?.jaundiceFlag ? 'warning' : 'info',
        },
      ],
      vectors: [],
    };
  }

  if (mode === 'oral_lip') {
    const isCyanotic = lip?.colorStatus === 'cyanotic_hypoxic';
    const isPale = lip?.colorStatus === 'pale_anemic';
    const lipRgb: [number, number, number] = isCyanotic
      ? [139, 92, 246]
      : isPale
      ? [226, 232, 240]
      : [244, 63, 94];

    const droopSideIdx =
      lip?.asymmetrySide === 'left_droop'
        ? ANTHROPOMETRIC_LANDMARKS.CHEILION_LEFT.index
        : ANTHROPOMETRIC_LANDMARKS.CHEILION_RIGHT.index;

    const vectors: BioFaceVectorMarker[] =
      lip && (lip.commissureDroopDeg >= 1.8 || lip.smileLiftAsymmetryPct >= 12)
        ? [
            {
              id: 'vec-lip-droop',
              landmarkIndex: droopSideIdx,
              dx: 0,
              dy: -0.055,
              dz: 0.015,
              color: '#f59e0b',
              label: `${lip.commissureDroopDeg.toFixed(1)}°`,
            },
          ]
        : [];

    return {
      mode,
      badgeTitle:
        lang === 'uz'
          ? 'Lab va Og‘iz Holati'
          : lang === 'ru'
          ? 'Губы и Периоральная зона'
          : 'Lip & Oral Vascular Map',
      badgeDetail: lip
        ? `a*=${lip.labRednessA} · B/R=${lip.cyanosisBlueRedRatio.toFixed(2)} · Dry=${lip.drynessScorePct}% · Tilt=${lip.commissureDroopDeg}°`
        : lang === 'uz'
        ? 'Lab kislorodi va namligi baholandi'
        : 'Perioral vascularity assessed',
      badgeTone: isCyanotic || (lip?.commissureDroopDeg ?? 0) >= 3 ? 'critical' : isPale || lip?.cheilitisFlag ? 'warning' : 'normal',
      regionTints: [
        { anchorLandmark: 0, radius: 0.13, colorRgb: lipRgb, intensity: 0.92 },
        { anchorLandmark: 17, radius: 0.13, colorRgb: lipRgb, intensity: 0.92 },
        { anchorLandmark: 61, radius: 0.09, colorRgb: [251, 191, 36], intensity: lip?.cheilitisFlag ? 0.78 : 0.35 },
        { anchorLandmark: 291, radius: 0.09, colorRgb: [251, 191, 36], intensity: lip?.cheilitisFlag ? 0.78 : 0.35 },
      ],
      annotations: [
        {
          id: 'plug-lip-vermilion',
          landmarkIndex: ANTHROPOMETRIC_LANDMARKS.LABIALE_INFERIUS.index,
          title: isCyanotic
            ? lang === 'uz'
              ? 'Lab ko‘karishi (Sianoz)'
              : 'Cyanotic Lip Shift'
            : isPale
            ? lang === 'uz'
              ? 'Lab oqarishi'
              : 'Pale Vermilion'
            : lang === 'uz'
            ? 'Lab pushti rangi me’yorda'
            : 'Normal Rose Lip Tone',
          detail: `Dryness ${lip?.drynessScorePct ?? 18}% · Vermilion ratio ${lip?.vermilionHeightRatio ?? 0.24}`,
          severity: isCyanotic ? 'critical' : lip?.cheilitisFlag || isPale ? 'warning' : 'info',
        },
      ],
      vectors,
    };
  }

  if (mode === 'ocular_eyelid') {
    const ptosisRight = ocular?.eyelidStatus === 'right_ptosis';
    const ptosisLeft = ocular?.eyelidStatus === 'left_ptosis';
    const myo = Boolean(ocular?.myokymiaFlag);

    const vectors: BioFaceVectorMarker[] = [];
    if (ptosisRight || ptosisLeft) {
      vectors.push({
        id: 'vec-ptosis',
        landmarkIndex: ptosisRight
          ? ANTHROPOMETRIC_LANDMARKS.PALPEBRALE_SUP_RIGHT.index
          : ANTHROPOMETRIC_LANDMARKS.PALPEBRALE_SUP_LEFT.index,
        dx: 0,
        dy: -0.045,
        dz: 0.02,
        color: '#ef4444',
        label: `Δ${ocular?.fissureAsymmetryMm.toFixed(1)}mm`,
      });
    }

    return {
      mode,
      badgeTitle:
        lang === 'uz'
          ? 'Ko‘z va Qovoq Dinamikasi'
          : lang === 'ru'
          ? 'Веки и Глазная динамика'
          : 'Ocular & Eyelid Dynamics',
      badgeDetail: ocular
        ? `R/L ${ocular.rightFissureMm}/${ocular.leftFissureMm}mm · Close ${ocular.peakClosingVelocityMmS}mm/s · ${
            myo ? `Myokymia ${ocular.eyelidMyokymiaHz}Hz` : `Drift ${ocular.ocularDriftDegPerSec}°/s`
          }`
        : 'Palpebral fissure & blink kinematics',
      badgeTone:
        ptosisRight || ptosisLeft || ocular?.anisocoriaFlag
          ? 'critical'
          : myo || (ocular?.incompleteBlinkPct ?? 0) >= 22
          ? 'warning'
          : 'normal',
      regionTints: [
        {
          anchorLandmark: 159,
          radius: 0.11,
          colorRgb: ptosisRight ? [239, 68, 68] : myo ? [245, 158, 11] : [56, 189, 248],
          intensity: 0.85,
        },
        {
          anchorLandmark: 386,
          radius: 0.11,
          colorRgb: ptosisLeft ? [239, 68, 68] : myo ? [245, 158, 11] : [56, 189, 248],
          intensity: 0.85,
        },
      ],
      annotations: [
        {
          id: 'plug-eye-right',
          landmarkIndex: ANTHROPOMETRIC_LANDMARKS.PALPEBRALE_SUP_RIGHT.index,
          title: `Fissure ${ocular?.rightFissureMm ?? 9.8} / ${ocular?.leftFissureMm ?? 9.7} mm`,
          detail: `Blink ${ocular?.blinkRatePerMin ?? 16}/min · Incomp ${ocular?.incompleteBlinkPct ?? 0}%`,
          severity: ptosisRight || ptosisLeft ? 'critical' : myo ? 'warning' : 'info',
        },
      ],
      vectors,
    };
  }

  if (mode === 'edema') {
    const score = edema?.edemaScorePct ?? 18;
    const edemaRgb: [number, number, number] =
      score >= 55 ? [239, 68, 68] : score >= 32 ? [245, 158, 11] : [14, 165, 233];
    const leftExtra = edema?.unilateralBias === 'left_predominant' ? 0.92 : 0.65;
    const rightExtra = edema?.unilateralBias === 'right_predominant' ? 0.92 : 0.65;

    return {
      mode,
      badgeTitle:
        lang === 'uz'
          ? `Yuz Shishi / Edema (${score}%)`
          : lang === 'ru'
          ? `Отёчность лица (${score}%)`
          : `Facial Edema Contours (${score}%)`,
      badgeDetail: edema
        ? `Periorbital ${edema.periorbitalPuffinessPct}% · Malar ${edema.malarSwellingPct}% · Jawline ${edema.mandibularBlurPct}%`
        : 'Periorbital & malar volume contours',
      badgeTone: score >= 55 ? 'critical' : score >= 30 ? 'warning' : 'normal',
      regionTints: [
        { anchorLandmark: 230, radius: 0.12, colorRgb: edemaRgb, intensity: rightExtra },
        { anchorLandmark: 450, radius: 0.12, colorRgb: edemaRgb, intensity: leftExtra },
        { anchorLandmark: 50, radius: 0.19, colorRgb: edemaRgb, intensity: rightExtra * 0.85 },
        { anchorLandmark: 280, radius: 0.19, colorRgb: edemaRgb, intensity: leftExtra * 0.85 },
        { anchorLandmark: 172, radius: 0.16, colorRgb: [168, 85, 247], intensity: score >= 32 ? 0.68 : 0.3 },
        { anchorLandmark: 397, radius: 0.16, colorRgb: [168, 85, 247], intensity: score >= 32 ? 0.68 : 0.3 },
      ],
      annotations: [
        {
          id: 'plug-edema-malar',
          landmarkIndex: ANTHROPOMETRIC_LANDMARKS.INFRAORBITAL_LEFT.index,
          title: `${lang === 'uz' ? 'Edema indeksi' : 'Edema Index'}: ${score}%`,
          detail: `${edema?.severity ?? 'none'} · Baseline Δ ${edema?.baselineDeltaPct ?? 0}%`,
          severity: score >= 55 ? 'critical' : score >= 30 ? 'warning' : 'info',
        },
      ],
      vectors: [],
    };
  }

  // 'tremor'
  const headClass = tremor?.headTremor.bandClass ?? 'normal_sway';
  const isHeadAnom = headClass === 'anomalous_tremor';
  const vecColor = isHeadAnom ? '#ef4444' : '#22d3ee';
  const mag = isHeadAnom ? 0.08 : 0.032;

  return {
    mode,
    badgeTitle:
      lang === 'uz'
        ? 'Tremor Harakat Vektorlari'
        : lang === 'ru'
        ? 'Векторы тремора (Гц)'
        : 'Tremor Motion Vectors',
    badgeDetail: tremor
      ? `Head: ${tremor.headTremor.dominantFreqHz} Hz (${tremor.headTremor.peakAmplitudeMm}mm) · ${
          tremor.limbTremor.tested
            ? `Limb: ${tremor.limbTremor.dominantFreqHz} Hz`
            : 'Head-only scope'
        }`
      : '1–3 Hz sway vs 3.5–7.5 Hz tremor',
    badgeTone:
      tremor?.overallClass === 'anomalous_tremor'
        ? 'critical'
        : tremor?.overallClass === 'enhanced_physiological'
        ? 'warning'
        : 'normal',
    regionTints: [
      {
        anchorLandmark: 1,
        radius: 0.16,
        colorRgb: isHeadAnom ? [239, 68, 68] : [34, 211, 238],
        intensity: isHeadAnom ? 0.85 : 0.55,
      },
      {
        anchorLandmark: 152,
        radius: 0.15,
        colorRgb: isHeadAnom ? [245, 158, 11] : [56, 189, 248],
        intensity: 0.45,
      },
    ],
    annotations: [
      {
        id: 'plug-tremor-head',
        landmarkIndex: ANTHROPOMETRIC_LANDMARKS.PRONASALE.index,
        title: `${tremor?.headTremor.dominantFreqHz ?? 1.8} Hz (${
          isHeadAnom ? 'Anomalous' : 'Normal Sway'
        })`,
        detail: `Amp ${tremor?.headTremor.peakAmplitudeMm ?? 0.4} mm · Coherence ${
          tremor?.headTremor.spectralCoherencePct ?? 24
        }%`,
        severity: isHeadAnom ? 'critical' : 'info',
      },
    ],
    vectors: [
      {
        id: 'vec-head-x',
        landmarkIndex: ANTHROPOMETRIC_LANDMARKS.PRONASALE.index,
        dx: mag,
        dy: 0.01,
        dz: 0.02,
        color: vecColor,
        label: `${tremor?.headTremor.dominantFreqHz ?? 1.8}Hz`,
      },
      {
        id: 'vec-head-neg-x',
        landmarkIndex: ANTHROPOMETRIC_LANDMARKS.PRONASALE.index,
        dx: -mag,
        dy: -0.01,
        dz: 0.02,
        color: vecColor,
        label: `${tremor?.headTremor.peakAmplitudeMm ?? 0.4}mm`,
      },
    ],
  };
}
