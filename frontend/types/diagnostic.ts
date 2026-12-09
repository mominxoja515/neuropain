import { HandFrameSample, HandTremorMetrics } from '@/lib/handTremorMath';
import type { BiologicalAgeMetrics, FrameAgeVitalitySample } from '@/lib/ageEstimator';
import type { JawFrameSample, JawTMJMetrics } from '@/lib/jawAnalysis';
import type { VocalBiomarkerMetrics } from '@/lib/vocalAnalysis';

export type AppView = 'scanner' | 'history';
export type ScannerMode = 'GREETING' | 'SCANNING' | 'REPORT_VIEW';
export type AnatomyModelView = 'face' | 'hand';
export type ScanProtocolId =
  | 'complete'
  | 'quick_pain'
  | 'quick_jaw'
  | 'quick_vocal'
  | 'quick_neuro'
  | 'quick_mental'
  | 'quick_ocular'
  | 'quick_hands';

export type DiagnosticLayer = 'pain' | 'jaw' | 'neuro' | 'mental' | 'cardio' | 'ocular';

export interface ExecutedModules {
  faceSymmetry: boolean;
  jawTmj: boolean;
  eyesPupils: boolean;
  vitalsStress: boolean;
  handTremor: boolean;
  lowerLimbPain: boolean;
}
export type Language = 'uz' | 'ru' | 'en';
export type ThemeMode = 'dark' | 'light';
export type LLMProvider =
  | 'auto'
  | 'gemini'
  | 'vertex_express'
  | 'openai'
  | 'anthropic'
  | 'groq'
  | 'openrouter'
  | 'deepseek'
  | 'mistral'
  | 'xai'
  | 'cerebras'
  | string;

export interface LLMSettings {
  provider: LLMProvider;
  providerLabel?: string;
  apiKey: string;
  model: string;
}

export interface Point3D {
  x: number;
  y: number;
  z: number;
}

export interface PersonalizedFaceAnatomy3D {
  eyeSocketDepthRatio: number; // + = prominent eyes, - = recessed eyes relative to brow ridge (/ IPD)
  eyeProminenceClass: 'recessed' | 'balanced' | 'prominent';
  jawVerticalHeightRatio: number; // Subnasale-to-Menton (2 -> 152) / IPD
  jawTiltDeg: number; // Signed mandibular cant/tilt (deg)
  sagittalChinOffsetRatio: number; // Signed anterior (+) / posterior (-) chin offset / IPD
  sagittalChinMm: number;
  sagittalProfile: 'orthognathic' | 'prognathic' | 'retrognathic';
  upperLipProjectionRatio: number; // Upper lip (0) anterior Z / IPD
  lowerLipProjectionRatio: number; // Lower lip (17) anterior Z / IPD
  lipFullnessRatio: number; // Vermilion height / mouth width
  maxLateralYawDeg: number; // Peak head turn angle captured in Stage 5
  noseTipProjectionRatio?: number; // True observed lateral nasal tip (1) Z / IPD
  subnasaleProjectionRatio?: number; // True observed lateral subnasale (2) Z / IPD
  pogonionProjectionRatio?: number; // True observed lateral chin pogonion (152) Z / IPD
  gonionDepthRatio?: number; // True observed lateral mandibular gonion (172/397) Z / IPD
  browProjectionRatio?: number; // True observed lateral glabella/brow (9) Z / IPD
  lateralCalibrated?: boolean; // True when meshLandmarks Z is calibrated from multi-view fusion
  leftTurnCaptured?: boolean;
  rightTurnCaptured?: boolean;
}

export interface CalibrationState {
  faceDetected: boolean;
  lightingOk: boolean;
  dimLighting?: boolean;
  harshShadow?: boolean;
  shadowContrast?: number;
  lightingDiffPct: number;
  meanLuminance: number;
  leftLuminance: number;
  rightLuminance: number;
  alignmentOk: boolean;
  yaw: number;
  pitch: number;
  roll: number;
  distanceOk: boolean;
  faceHeightRatio: number;
  forceOverride: boolean;
}

export interface ActionUnits {
  AU01: number;
  AU04: number;
  AU06: number;
  AU07: number;
  AU09: number;
  AU10: number;
  AU12: number;
  AU24: number;
  AU43: number;
}

export type StageKey =
  | 'stage1_resting'
  | 'stage2_vocal'
  | 'stage3_smile'
  | 'stage4_brow'
  | 'stage5_ocular'
  | 'stage6_jaw_neck'
  | 'stage7_hands'
  | 'stage8_legs';

export interface StageKeyframePayload {
  stage: number;
  stageKey: StageKey;
  imageBase64: string;
  frontendAUs: ActionUnits;
  headPose: { yaw: number; pitch: number; roll: number };
  stageLandmarks: Point3D[];
  blendshapes: Record<string, number>;
  stagePeakPSPI: number;
}

export type NeuroSeverityGrade = 'normal' | 'mild' | 'moderate' | 'high';
export type AffectedSide = 'left' | 'right' | 'symmetric';
export type LesionPattern =
  | 'normal'
  | 'central_upper_sparing'
  | 'peripheral_hemifacial'
  | 'focal_mild';

export interface AsymmetryMetrics {
  restingDroopPct: number;
  smileAsymmetryPct: number;
  browAsymmetryPct: number;
  eyeClosureAsymmetryPct: number;
  lipPuckerAsymmetryPct?: number;
  dentalCantDeg?: number;
  overallAsymmetryPct: number;
  affectedSide: AffectedSide;
  lesionPattern: LesionPattern;
  severityGrade: NeuroSeverityGrade;
  leftActivation: {
    smile: number;
    brow: number;
    eyeClosure: number;
    lipPucker?: number;
  };
  rightActivation: {
    smile: number;
    brow: number;
    eyeClosure: number;
    lipPucker?: number;
  };
}

export type PrimaryPainSource =
  | 'none'
  | 'orofacial_head'
  | 'cervical_neck'
  | 'upper_limb'
  | 'lower_limb_lumbar';

export interface PainMovementMetrics {
  restingPSPI: number;
  peakPSPI: number;
  neckDeltaPSPI: number | null;
  armDeltaPSPI: number | null;
  legDeltaPSPI: number | null;
  cervicalRomDeg: number | null;
  handTremorHz: number | null;
  handTremorIndex: number | null;
  pronatorDriftPct: number | null;
  handsDetected: boolean;
  axialLegJoltScore: number | null;
  primaryPainSource: PrimaryPainSource;
}

export type MentalStateGrade = 'calm' | 'mild_tension' | 'moderate_stress' | 'high_burnout';

export interface MentalVibraMetrics {
  vibraEnergyIndex: number;
  dominantFreqHz: number;
  vestibularStabilityPct: number;
  stressBurnoutIndex: number;
  emotionalStabilityPct: number;
  mentalStateGrade: MentalStateGrade;
}

export type PerfusionStatus = 'normal' | 'pallor' | 'flush';

export interface CardioSkinMetrics {
  heartRateBpm: number;
  hrvRmssdMs: number;
  hrvStressPct: number;
  erythemaIndex: number;
  perfusionStatus: PerfusionStatus;
  scleraTintIndex?: number;
  lipOxygenationPct?: number;
  signalConfidencePct: number;
}

export type NystagmusStatus = 'none' | 'mild_oscillation' | 'suspected';

export interface OcularMetrics {
  anisocoriaDiffPct: number;
  anisocoriaFlag: boolean;
  pupilPainReflexPct: number;
  saccadeLatencyMs: number;
  gazeExcursionPct: number;
  gazeStabilityPct: number;
  nystagmusStatus: NystagmusStatus;
  blinkRatePerMin: number;
}

export type TriageLevel = 'optimal' | 'stable' | 'attention' | 'urgent';

export type PhysiologicalOverlayPluginMode =
  | 'thermal'
  | 'oral_lip'
  | 'ocular_eyelid'
  | 'edema'
  | 'tremor';

export interface FacialRegionLabSample {
  l: number;
  a: number;
  b: number;
  rgb: [number, number, number];
  whiteRefL: number;
}

export interface FacialPhysiologyFrameSample {
  tMs: number;
  stageKey: StageKey;
  forehead: FacialRegionLabSample;
  leftCheek: FacialRegionLabSample;
  rightCheek: FacialRegionLabSample;
  infraorbitalDarkness: number;
  scleraB: number;
  scleraBrightness: number;
  lip: FacialRegionLabSample;
  lipBlueRedRatio: number;
  lipLaplacianVar: number;
  periorbitalFullnessRatio: number;
  malarFullnessRatio: number;
  mandibularJowlRatio: number;
  luminance: number;
  shadowContrast: number;
}

export interface EyelidDynamicsSample {
  tMs: number;
  stageKey: StageKey;
  rightFissureMm: number;
  leftFissureMm: number;
  rightOpenRatio: number;
  leftOpenRatio: number;
  ipdPx: number;
  gazeDegX: number;
  gazeDegY: number;
  irisDiamLeftPx: number;
  irisDiamRightPx: number;
}

export interface HeadTremorSample {
  tMs: number;
  stageKey: StageKey;
  noseNormX: number;
  noseNormY: number;
  glabNormX: number;
  glabNormY: number;
}

export interface BaselinePhysiologyProfile {
  foreheadA: number;
  cheekA: number;
  lipA: number;
  lipBlueRedRatio: number;
  periorbitalFullnessRatio: number;
  malarFullnessRatio: number;
  baselineFissureMm: number;
  capturedAt: string;
}

export interface ThermalVasomotorMetrics {
  estimatedTempC: number;
  deltaFromBaselineC: number;
  status: 'normal' | 'hyperemic_subfebrile' | 'vasoconstriction_pallor';
  thermalTone: 'warm_hyperemic' | 'cool_pale' | 'neutral';
  rednessIndexA: number;
  pallorScorePct: number;
  malarFlushAsymmetry: number;
  jaundiceScleraB: number;
  jaundiceFlag: boolean;
  darkCirclesSeverityPct: number;
  cheekTempDeltaC: number;
  confidencePct: number;
}

export interface LipAnalysisMetrics {
  colorStatus: 'normal_rose' | 'cyanotic_hypoxic' | 'pale_anemic' | 'hyperemic';
  labRednessA: number;
  cyanosisBlueRedRatio: number;
  vermilionHeightRatio: number;
  protrusionDeltaMm: number;
  commissureDroopDeg: number;
  smileLiftAsymmetryPct: number;
  asymmetrySide: 'symmetric' | 'left_droop' | 'right_droop';
  drynessScorePct: number;
  cheilitisFlag: boolean;
}

export interface OcularEyelidMetrics {
  rightFissureMm: number;
  leftFissureMm: number;
  fissureAsymmetryMm: number;
  eyelidStatus: 'normal' | 'right_ptosis' | 'left_ptosis' | 'retraction' | 'lid_swelling';
  blinkRatePerMin: number;
  incompleteBlinkPct: number;
  peakClosingVelocityMmS: number;
  peakOpeningVelocityMmS: number;
  eyelidMyokymiaHz: number;
  eyelidMyokymiaAmplitudePct: number;
  myokymiaFlag: boolean;
  ocularDriftDegPerSec: number;
  anisocoriaDiffPct: number;
  anisocoriaFlag: boolean;
}

export interface FacialEdemaMetrics {
  edemaScorePct: number;
  periorbitalPuffinessPct: number;
  malarSwellingPct: number;
  mandibularBlurPct: number;
  unilateralBias: 'bilateral_balanced' | 'left_predominant' | 'right_predominant';
  severity: 'none' | 'mild' | 'moderate' | 'marked';
  baselineDeltaPct: number;
}

export type TremorBandClass =
  | 'normal_sway'
  | 'enhanced_physiological'
  | 'anomalous_tremor'
  | 'untested';

export interface TremorAxisMetrics {
  tested: boolean;
  dominantFreqHz: number;
  peakAmplitudeMm: number;
  rmsAmplitudeMm: number;
  bandClass: TremorBandClass;
  spectralCoherencePct: number;
  isRestingWorseThanPostural?: boolean;
}

export interface TremorAnalysisMetrics {
  headTremor: TremorAxisMetrics;
  limbTremor: TremorAxisMetrics;
  overallClass: TremorBandClass;
  naturalSwayBandHz: string;
  anomalousBandHz: string;
}

export interface CrossBiomarkerSynthesisItem {
  ruleId:
    | 'vasomotor_febrile'
    | 'dehydration_edema'
    | 'neuro_ocular_fatigue'
    | 'cranial_nerve_asymmetry';
  triggered: boolean;
  severity: 'info' | 'moderate' | 'high';
  userTitle: string;
  userSummary: string;
  doctorDiagnosis: string;
  icd10Hint: string;
  probabilityPct: number;
}

export interface FacialPhysiologyReport {
  thermalVasomotor: ThermalVasomotorMetrics | null;
  lipAnalysis: LipAnalysisMetrics | null;
  ocularEyelid: OcularEyelidMetrics | null;
  facialEdema: FacialEdemaMetrics | null;
  tremorAnalysis: TremorAnalysisMetrics;
  crossBiomarkers: CrossBiomarkerSynthesisItem[];
  updatedBaseline: BaselinePhysiologyProfile | null;
}

export interface FrontendMicroKinematicSample {
  tSec: number;
  stageKey: StageKey;
  pspi: number;
  leftSmile: number;
  rightSmile: number;
  leftBrow: number;
  rightBrow: number;
  eyeBlink: number;
  browTension: number;
  jawOpen: number;
  headSpeed: number;
}

export interface MicroSignalStageTiming {
  stageKey: StageKey;
  startSec: number;
  endSec: number;
}

export interface MicroSignalEventSummary {
  timestamp_start: number;
  timestamp_end: number;
  duration: number;
  onset_sec: number;
  apex_sec: number;
  offset_sec: number;
  recovery_sec: number;
  track: string;
  feature_type: string;
  feature_name: string;
  intensity: number;
  velocity: number;
  confidence: number;
  source_module: string;
  frame_start: number;
  frame_end: number;
  window_ms: number;
  stageKey?: StageKey | null;
}

export interface MicroSignalCrossSync {
  timestamp_start: number;
  timestamp_end: number;
  tracks: string[];
  eventCount: number;
  featureSummary: string[];
  stageKey?: StageKey | null;
}

export interface MicroSignalTemporalWindow {
  windowMs: number;
  meanFaceMotion: number;
  peakFaceMotion: number;
  peakAcceleration: number;
  meanOpticalFlow: number;
  meanBodyMotion: number;
  meanAsymmetry: number;
}

export interface MicroSignalClinicalInsight {
  id: string;
  category: 'pain_flinch' | 'cn7_latency' | 'autonomic_tension' | 'cross_modal';
  severity: 'normal' | 'mild' | 'moderate' | 'high';
  title: string;
  plainSummary: string;
  clinicalDetail: string;
  stageKey?: StageKey | null;
  timestampSec?: number | null;
  confidencePct: number;
}

export interface MicroSignalScanTelemetry {
  durationSec: number;
  framesAnalyzed: number;
  analyzedFps: number;
  processingMs: number;
  engine: string;
  opticalFlowUsed: boolean;
  stageTimings: MicroSignalStageTiming[];
  /** 1) Sub-second (40-550ms) hidden pain micro-flinches during movement/stress stages */
  painMicroFlinchCount: number;
  painMicroFlinchPeakMs: number | null;
  painMicroFlinchStages: StageKey[];
  /** 2) CN VII bilateral left-vs-right muscle activation onset latency (ms) & optical-flow asymmetry */
  bilateralOnsetLatencyMs: number | null;
  bilateralFlowAsymmetryPct: number | null;
  slowerSide: 'left' | 'right' | 'symmetric';
  /** 3) Autonomic micro-tension composite index (0-100) from resting/ocular micro-signals */
  autonomicMicroTensionIndex: number;
  /** 4) Event & cross-modal sync counts */
  microExpressionCandidateCount: number;
  crossModalSyncCount: number;
  events: MicroSignalEventSummary[];
  crossModalSync: MicroSignalCrossSync[];
  temporalWindows: MicroSignalTemporalWindow[];
  insights: MicroSignalClinicalInsight[];
  disclaimer: string;
}

export interface EarAnalysisMetrics {
  leftEarToTmjMm: number;
  rightEarToTmjMm: number;
  earToTmjAsymmetryPct: number;
  interAuricularTiltDeg: number;
  headPostureShiftPct: number;
  earHeightRatio: number;
  earAlignmentStatus: 'balanced' | 'mild_tilt' | 'asymmetric';
  leftProfileCaptured: boolean;
  rightProfileCaptured: boolean;
  earProfileSignature?: number[];
}

export interface DepthNormalReliefMaps {
  depthMapBase64: string;
  normalMapBase64: string;
  faceCropBounds: [number, number, number, number];
  depthSnapshotPath?: string | null;
  reliefContrast: number;
  engine: string;
}

export interface RawMultiModalCapture {
  protocolId: ScanProtocolId;
  executedModules: ExecutedModules;
  stages: StageKeyframePayload[];
  finalLandmarks: Point3D[];
  videoAspect: number;
  blinkRatePerMin: number;
  vibraSampleRateHz: number;
  vibraMotionSeries: number[];
  vibraLumSeries: number[];
  rppgRgbSamples: Array<{ tMs: number; r: number; g: number; b: number }>;
  scleraLipSamples: Array<{ scleraBrightness: number; lipRedRatio: number }>;
  physiologySamples?: FacialPhysiologyFrameSample[];
  eyelidSeries?: EyelidDynamicsSample[];
  headTremorSeries?: HeadTremorSample[];
  baselinePhysiology?: BaselinePhysiologyProfile | null;
  ocularSamples: Array<{
    tMs: number;
    stageKey: StageKey;
    gazeX: number;
    leftPupilRatio: number;
    rightPupilRatio: number;
  }>;
  neckMaxAbsYaw: number;
  jawSamples: JawFrameSample[];
  faceAnatomy3D?: PersonalizedFaceAnatomy3D;
  vocalMetrics: VocalBiomarkerMetrics;
  bioAgeSamples: FrameAgeVitalitySample[];
  handSamples: Array<{
    tMs: number;
    leftWristY: number | null;
    rightWristY: number | null;
    tipMotion: number;
  }>;
  handFrames21: HandFrameSample[];
  legAxialJoltPeak: number;
  stagePeakPSPIMap: Partial<Record<StageKey, number>>;
  /** In-memory scan recording & high-rate kinematic stream (never persisted to storage) */
  scanVideoBlob?: Blob | null;
  scanStageTimings?: MicroSignalStageTiming[];
  frontendMicroTimeline?: FrontendMicroKinematicSample[];
  /** Multi-angle FaceID_UZ keyframes captured automatically during the 7-step scan */
  frontalFrameBase64?: string | null;
  leftProfileFrameBase64?: string | null;
  leftProfileLandmarks?: Point3D[];
  rightProfileFrameBase64?: string | null;
  rightProfileLandmarks?: Point3D[];
}

export interface Annotation3D {
  id: string;
  landmarkIndex: number;
  title: string;
  detail: string;
  severity: 'critical' | 'warning' | 'info';
}

export interface FrozenFace3DSnapshot {
  /** Exact frozen 478 base landmark world positions from the live Three.js mesh */
  basePositions: Float32Array;
  /** Exact frozen 2-level subdivided (~7,150-vertex) mesh positions */
  subPositions: Float32Array;
  /** Exact frozen DepthV2 crop UVs for subdivided vertices */
  subDepthUVs: Float32Array;
  /** Exact frozen RGB webcam skin UVs for subdivided vertices */
  subVideoUVs: Float32Array;
  /** Exact frozen frontal 512x512 RGB skin snapshot data URL */
  skinImageDataUrl: string | null;
  /** Exact frozen sampled user skin RGB [0..1] for edge feathering & ear skin shading */
  skinToneRgb: [number, number, number];
  /** Exact frozen Depth Anything V2 & OpenCV Normal maps active when scan completed */
  depthRelief: DepthNormalReliefMaps | null;
  /** Exact frozen MediaPipe blendshapes (cheekPuff, cheekSquint, mouthPucker, jawOpen) */
  blendshapes: {
    cheekPuff: number;
    cheekSquintL: number;
    cheekSquintR: number;
    mouthPucker: number;
    jawOpen: number;
  };
  /** Optional full 52 ARKit One-Euro-filtered blendshape weights frozen at scan lock */
  allBlendshapes?: Record<string, number>;
  /** Optional frozen calibrated head orientation quaternion [x, y, z, w] */
  headQuaternion?: [number, number, number, number];
  videoAspect: number;
}

export interface DigitalTwinViewerHandle {
  captureSnapshot: () => string | null;
  captureFrozenMesh?: () => FrozenFace3DSnapshot | null;
}

export type DiagnosticScanPayload = RawMultiModalCapture;

export interface DiagnosticResult {
  id: string;
  timestamp: string;
  patientName: string;
  protocolId: ScanProtocolId;
  executedModules: ExecutedModules;
  engineSource: 'py-feat-hybrid' | 'mediapipe-fallback';
  /** P0-1: Authoritative measurement source (`cpp20_engine` vs clearly labelled `offline_fallback`) */
  measurementMode?: 'cpp20_engine' | 'offline_fallback';
  /** P0-4: Anonymous UUID baseline calibration profile active during this session */
  baselineProfileId?: string | null;
  /** P0-5: Quality flags recorded during measurement (e.g., low_color_fidelity, wb_drift, offline_fallback) */
  qualityFlags?: string[];
  processingMs: number;
  videoAspect: number;
  triageLevel: TriageLevel;
  wellnessScore: number;
  bioAge: BiologicalAgeMetrics;
  jawTMJ: JawTMJMetrics | null;
  faceAnatomy3D?: PersonalizedFaceAnatomy3D;
  vocal: VocalBiomarkerMetrics;
  peakAUs: ActionUnits;
  stageAUs: Partial<Record<StageKey, ActionUnits>>;
  rawPSPI: number;
  normalizedPSPI: number;
  painMovement: PainMovementMetrics;
  handTremor: HandTremorMetrics | null;
  asymmetry: AsymmetryMetrics | null;
  mentalVibra: MentalVibraMetrics | null;
  cardioSkin: CardioSkinMetrics | null;
  ocular: OcularMetrics | null;
  physiology?: FacialPhysiologyReport | null;
  microSignals?: MicroSignalScanTelemetry | null;
  earAnalysis?: EarAnalysisMetrics | null;
  depthRelief?: DepthNormalReliefMaps | null;
  headPose: { yaw: number; pitch: number; roll: number };
  meshLandmarks: Point3D[];
  capturedBlendshapes?: Record<string, number>;
  stageKeyframes3D?: Array<{
    stageKey: StageKey;
    landmarks: Point3D[];
    blendshapes: Record<string, number>;
  }>;
  llmReport?: string;
  llmProviderUsed?: string;
  isLiveAI?: boolean;
  mode?: string;
}
