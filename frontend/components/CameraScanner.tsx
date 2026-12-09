'use client';

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowUpCircle,
  CheckCircle2,
  ChevronRight,
  Eye,
  Hand,
  HeartPulse,
  Lock,
  Maximize2,
  Mic,
  MicOff,
  Move,
  MoveHorizontal,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  ScanFace,
  SkipForward,
  Smartphone,
  Smile,
  Sun,
  Volume2,
  VolumeX,
  Wind,
  X,
} from 'lucide-react';
import {
  ActionUnits,
  CalibrationState,
  EyelidDynamicsSample,
  FacialPhysiologyFrameSample,
  FrontendMicroKinematicSample,
  HeadTremorSample,
  Language,
  MicroSignalStageTiming,
  Point3D,
  RawMultiModalCapture,
  ScannerMode,
  ScanProtocolId,
  StageKey,
  StageKeyframePayload,
  ThemeMode,
} from '@/types/diagnostic';
import { TRANSLATIONS } from '@/lib/translations';
import {
  blendshapesToAUs,
  calculatePSPI,
  canonicalize3DFaceLandmarks,
  clamp,
  deriveExecutedModules,
  evaluateLightingBalance,
  extractHeadPose,
  extractIrisTelemetry,
} from '@/lib/facialMath';
import {
  createCanonicalHandLandmarks,
  formatHandednessLabel,
  HandFrameSample,
} from '@/lib/handTremorMath';
import { sampleHighResPhysiologyFromVideo } from '@/lib/biomarkerAnalyzer';
import {
  CNN_TARGET_SHOTS,
  computeMedian,
  computeStabilizedAgeRange,
  computeVitalityMetricsFromFrame,
  estimateFrameAgeAndVitality,
  formatAgeRangeWithUnit,
  FrameAgeVitalitySample,
  initAgeGenderCNN,
  predictSingleShotAgeCNN,
} from '@/lib/ageEstimator';
import {
  calibrateMultiView3DFaceMesh,
  extractInstantJawSample,
  JawFrameSample,
} from '@/lib/jawAnalysis';
import {
  activateCalibrationProfile,
  BrowserBackgroundDriftTracker,
  CameraControlStatus,
  connectNativeV4L2Preview,
  extractRawRegionRgbStats,
  fetchNativeCameraStatus,
  finishCalibration60s,
  getSavedBaselineProfileId,
  LiveCppVitalsPayload,
  lockBrowserCameraControls,
  NativeV4L2PreviewHandle,
  parseAndValidateCppVitals,
  startCalibration60s,
} from '@/lib/p0TelemetryClient';
import { getROS2BridgeWebSocketUrl } from '@/lib/hybridFaceTracker';
import { perfProfiler } from '@/lib/perfProfiler';
import {
  createDefaultVocalMetrics,
  createSimulatedVocalMetrics,
  LiveVocalFeedback,
  VocalBiomarkerMetrics,
  VocalBiomarkerSession,
} from '@/lib/vocalAnalysis';
import MobileCameraBridgeModal, {
  DesktopMobileBridgeReceiver,
} from '@/components/MobileCameraBridge';
import type { UnifiedHeadPoseRefData } from '@/lib/hybridFaceTracker';
import { MIRROR_PREVIEW } from '@/lib/avatar/coords';
import {
  ENABLE_ROI_CROP,
  computeInternalFaceRoi,
  evaluateFaceInStaticGuide,
  mapRoiLandmarksToFullFrame,
  type InternalRoiBox,
} from '@/lib/cameraRoi';
import {
  evaluateLiveCheckChips,
  getShortScanPrompt,
  GUIDED_MIN_ONSCREEN_SEC,
  GUIDED_POSE_HOLD_SEC,
  GUIDED_SUCCESS_FLASH_MS,
  isHealthScanStageSatisfied,
  prefersReducedMotion,
  speakGuidedPrompt,
  stopGuidedSpeech,
  type LiveCheckChip,
} from '@/lib/guidedPromptHelper';

export const PROTOCOL_STAGE_SEQUENCES: Record<ScanProtocolId, StageKey[]> = {
  complete: [
    'stage1_resting',
    'stage3_smile',
    'stage4_brow',
    'stage5_ocular',
    'stage6_jaw_neck',
    'stage7_hands',
    'stage8_legs',
  ],
  quick_pain: ['stage1_resting', 'stage6_jaw_neck', 'stage8_legs'],
  quick_jaw: ['stage1_resting', 'stage3_smile', 'stage6_jaw_neck'],
  quick_vocal: ['stage1_resting'],
  quick_neuro: ['stage1_resting', 'stage3_smile', 'stage4_brow'],
  quick_mental: ['stage1_resting'],
  quick_ocular: ['stage1_resting', 'stage5_ocular'],
  quick_hands: ['stage1_resting', 'stage7_hands'],
};

const PREP_BUFFER_SEC = 1.3;
const TICK_INTERVAL_MS = 100;
const WATCHDOG_INTERVAL_MS = 350;
const FACE_EXIT_RESET_MS = 800;
const MEDIAPIPE_FACE_MAX_HZ = 30;
const MEDIAPIPE_FACE_MIN_INTERVAL_MS = 1000 / MEDIAPIPE_FACE_MAX_HZ;
const MEDIAPIPE_INPUT_WIDTH = 480;

const EMPTY_AUS: ActionUnits = {
  AU01: 0,
  AU04: 0,
  AU06: 0,
  AU07: 0,
  AU09: 0,
  AU10: 0,
  AU12: 0,
  AU24: 0,
  AU43: 0,
};

interface CameraScannerProps {
  protocolId: ScanProtocolId;
  lang: Language;
  theme: ThemeMode;
  scanPhase: 'idle' | 'scanning' | 'analyzing' | 'complete';
  scannerMode?: ScannerMode;
  liveLandmarksRef: React.MutableRefObject<Point3D[]>;
  liveBlendshapesRef?: React.MutableRefObject<Record<string, number>>;
  liveHandLandmarksRef?: React.MutableRefObject<Point3D[]>;
  liveHandednessRef?: React.MutableRefObject<'Left' | 'Right'>;
  liveVideoAspectRef: React.MutableRefObject<number>;
  liveVideoElementRef?: React.MutableRefObject<HTMLVideoElement | null>;
  liveLightingLumRef?: React.MutableRefObject<number>;
  liveUnifiedPoseRef?: React.MutableRefObject<UnifiedHeadPoseRefData>;
  onStageChange?: (stageKey: StageKey | null) => void;
  onScanStarted: () => void;
  onScanCaptured: (capture: RawMultiModalCapture) => void;
  onResetScan: () => void;
}

function getStageIcon(stageKey: StageKey) {
  switch (stageKey) {
    case 'stage1_resting':
      return Wind;
    case 'stage2_vocal':
      return Mic;
    case 'stage3_smile':
      return Smile;
    case 'stage4_brow':
      return ArrowUpCircle;
    case 'stage5_ocular':
      return Eye;
    case 'stage6_jaw_neck':
      return MoveHorizontal;
    case 'stage7_hands':
      return Hand;
    case 'stage8_legs':
      return Activity;
  }
}

export default function CameraScanner({
  protocolId,
  lang,
  theme,
  scanPhase,
  scannerMode,
  liveLandmarksRef,
  liveBlendshapesRef,
  liveHandLandmarksRef,
  liveHandednessRef,
  liveVideoAspectRef,
  liveVideoElementRef,
  liveLightingLumRef,
  liveUnifiedPoseRef,
  onStageChange,
  onScanStarted,
  onScanCaptured,
  onResetScan,
}: CameraScannerProps) {
  const t = TRANSLATIONS[lang];
  const isDark = theme === 'dark';

  const effectiveScannerMode: ScannerMode =
    scannerMode ??
    (scanPhase === 'complete'
      ? 'REPORT_VIEW'
      : scanPhase === 'idle'
      ? 'GREETING'
      : 'SCANNING');

  const activeStages = useMemo(() => PROTOCOL_STAGE_SEQUENCES[protocolId], [protocolId]);
  const totalCaptureSeconds = useMemo(
    () =>
      Number(
        activeStages.reduce((acc, sk) => acc + t.stages[sk].durationSec, 0).toFixed(1)
      ),
    [activeStages, t]
  );

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const lumCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const roiPatchCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const faceLandmarkerRef = useRef<any>(null);
  const handLandmarkerRef = useRef<any>(null);
  const visionResolverRef = useRef<any>(null);
  const handModelLoadingRef = useRef<boolean>(false);
  const mpInputCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const faceInferBusyRef = useRef<boolean>(false);
  const lastFaceInferMsRef = useRef<number>(0);
  const videoFrameReadySeqRef = useRef<number>(0);
  const handConnectionsRef = useRef<Array<{ start: number; end: number }>>([]);
  const tesselationEdgesRef = useRef<Array<{ start: number; end: number }>>([]);
  const rafRef = useRef<number | null>(null);
  const timerRef = useRef<number | null>(null);
  const vocalSessionRef = useRef<VocalBiomarkerSession | null>(null);

  const [cameraReady, setCameraReady] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [modelLoading, setModelLoading] = useState(true);
  const [showMeshOverlay, setShowMeshOverlay] = useState(true);
  const [voiceEnabled, setVoiceEnabled] = useState(false); // Optional voice guide: default OFF
  const [fps, setFps] = useState(60);

  // Optional Wireless Mobile HD Camera Bridge State
  const [mobileSessionId] = useState<string>(() =>
    Math.random().toString(36).slice(2, 10).toUpperCase()
  );
  const [showMobileModal, setShowMobileModal] = useState<boolean>(false);
  const [mobileCamConnected, setMobileCamConnected] = useState<boolean>(false);
  const [mobileCamResolution, setMobileCamResolution] = useState<string>('1080p HD');
  const laptopStreamRef = useRef<MediaStream | null>(null);
  const mobileReceiverRef = useRef<DesktopMobileBridgeReceiver | null>(null);

  // Lightweight Live Age & Vitality State (Step 6 Data Honesty: null -> "—" until real measured CNN shots!)
  const [liveAgeRange, setLiveAgeRange] = useState<[number, number] | null>(null);
  const [liveVitalityScore, setLiveVitalityScore] = useState<number | null>(null);
  const [liveAgeLowSignal, setLiveAgeLowSignal] = useState<'ok' | 'low_signal' | 'moving'>('low_signal');

  // 3-Shot Aligned 128x128 CNN Age State (Triggered once while idle, max 3 shots @ 350 ms apart)
  const cnnAgeStateRef = useRef<{
    shots: FrameAgeVitalitySample[];
    inFlight: boolean;
    doneForCurrentSeat: boolean;
    failedCount: number;
    seatGeneration: number;
  }>({
    shots: [],
    inFlight: false,
    doneForCurrentSeat: false,
    failedCount: 0,
    seatGeneration: 0,
  });
  const latestImageDataRef = useRef<ImageData | null>(null);
  const lightingValidRef = useRef<boolean>(true);
  const rollingAgeSamplesRef = useRef<FrameAgeVitalitySample[]>([]);

  const v4l2DisplayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [useDirectV4L2Canvas, setUseDirectV4L2Canvas] = useState<boolean>(false);
  const internalRoiRef = useRef<InternalRoiBox | null>(null);
  const [guideHintKind, setGuideHintKind] = useState<'ok' | 'center' | 'too_close' | 'too_far'>('ok');

  const [calibration, setCalibration] = useState<CalibrationState>({
    faceDetected: false,
    lightingOk: false,
    dimLighting: false,
    harshShadow: false,
    shadowContrast: 0,
    lightingDiffPct: 0,
    meanLuminance: 0,
    leftLuminance: 0,
    rightLuminance: 0,
    alignmentOk: false,
    yaw: 0,
    pitch: 0,
    roll: 0,
    distanceOk: false,
    faceHeightRatio: 0,
    forceOverride: false,
  });

  const [livePSPI, setLivePSPI] = useState<number>(0);
  const [liveHeartBpm, setLiveHeartBpm] = useState<number | null>(null);
  const [liveBpmStatus, setLiveBpmStatus] = useState<'ok' | 'low_signal' | 'moving'>('low_signal');
  const [liveBlinkCount, setLiveBlinkCount] = useState<number>(0);
  const [p0CameraStatus, setP0CameraStatus] = useState<CameraControlStatus | null>(null);
  const [p0Vitals, setP0Vitals] = useState<LiveCppVitalsPayload | null>(null);
  const [p0EngineConnected, setP0EngineConnected] = useState<boolean>(false);
  const [calibConsent, setCalibConsent] = useState<boolean>(true);
  const [calibRunning, setCalibRunning] = useState<boolean>(false);
  const [calibElapsedSec, setCalibElapsedSec] = useState<number>(0);
  const [calibBaselineId, setCalibBaselineId] = useState<string | null>(null);
  const [calibError, setCalibError] = useState<string | null>(null);

  const p0EngineConnectedRef = useRef<boolean>(false);
  const p0UsingV4L2Ref = useRef<boolean>(false);
  const p0NativePreviewRef = useRef<NativeV4L2PreviewHandle | null>(null);
  const p0BrowserLockRef = useRef<{ awbLocked: boolean; aeLocked: boolean; gainLocked: boolean }>({
    awbLocked: false,
    aeLocked: false,
    gainLocked: false,
  });
  const p0DriftTrackerRef = useRef<BrowserBackgroundDriftTracker>(new BrowserBackgroundDriftTracker());
  const p0WsRef = useRef<WebSocket | null>(null);
  const p0LastWsSendMsRef = useRef<number>(0);
  const p0LastHudUiSyncMsRef = useRef<number>(0);
  const p0LastCamStatusSyncMsRef = useRef<number>(0);
  const p0FrameTimesRef = useRef<number[]>([]);
  const p0CalibAutoFinishRef = useRef<boolean>(false);
  const [handLockedInBox, setHandLockedInBox] = useState<boolean>(false);
  const [detectedHandSide, setDetectedHandSide] = useState<'Left' | 'Right'>('Right');
  const handednessVotesRef = useRef<Array<'Left' | 'Right'>>([]);
  const [liveVocalState, setLiveVocalState] = useState<LiveVocalFeedback & { micSkipped: boolean }>({
    rmsLevel: 0,
    pitchHz: 0,
    voiced: false,
    micSkipped: false,
  });

  const [activeStageIdx, setActiveStageIdx] = useState<number>(0);
  const [stageSubPhase, setStageSubPhase] = useState<'prep' | 'capture'>('capture');
  const [stageRemainingSec, setStageRemainingSec] = useState<number>(GUIDED_MIN_ONSCREEN_SEC);
  const [stageTotalSec, setStageTotalSec] = useState<number>(GUIDED_MIN_ONSCREEN_SEC);
  const [overallProgressPct, setOverallProgressPct] = useState<number>(0);
  const [isAutoPaused, setIsAutoPaused] = useState<boolean>(false);
  const [isManualPaused, setIsManualPaused] = useState<boolean>(false);
  const [stageHoldPct, setStageHoldPct] = useState<number>(0);
  const [stageSuccessFlash, setStageSuccessFlash] = useState<boolean>(false);
  const [liveCheckChips, setLiveCheckChips] = useState<LiveCheckChip[]>([]);

  const manualPausedRef = useRef<boolean>(false);
  manualPausedRef.current = isManualPaused;
  const scanControlActionRef = useRef<'next' | 'skip' | 'retry' | 'cancel' | null>(null);
  const latestIrisGazeAbsXRef = useRef<number>(0);
  const latestMeanLumRef = useRef<number>(120);
  const prevGuidedNoseRef = useRef<{ x: number; y: number; tMs: number }>({ x: 0.5, y: 0.5, tMs: 0 });
  const forceOverrideRef = useRef<boolean>(false);
  forceOverrideRef.current = calibration.forceOverride;

  const showMeshRef = useRef(showMeshOverlay);
  showMeshRef.current = showMeshOverlay;

  const voiceEnabledRef = useRef(voiceEnabled);
  voiceEnabledRef.current = voiceEnabled;

  const langRef = useRef(lang);
  langRef.current = lang;

  const scanPhaseRef = useRef(scanPhase);
  scanPhaseRef.current = scanPhase;

  const scannerModeRef = useRef<ScannerMode>(effectiveScannerMode);
  scannerModeRef.current = effectiveScannerMode;

  const onStageChangeRef = useRef(onStageChange);
  onStageChangeRef.current = onStageChange;

  const facePresentRef = useRef<{ detected: boolean; lastSeenMs: number }>({
    detected: false,
    lastSeenMs: 0,
  });

  const handBoxPresentRef = useRef<{ locked: boolean; lastSeenMs: number }>({
    locked: false,
    lastSeenMs: 0,
  });

  const blinkTrackerRef = useRef<{
    currentlyClosed: boolean;
    lastBlinkMs: number;
    scanBlinkCount: number;
  }>({
    currentlyClosed: false,
    lastBlinkMs: 0,
    scanBlinkCount: 0,
  });

  const multiModalRef = useRef<{
    vibraStartMs: number;
    vibraEndMs: number;
    prevNoseX: number | null;
    prevNoseY: number | null;
    vibraMotionSeries: number[];
    vibraLumSeries: number[];
    rppgRgbSamples: Array<{ tMs: number; r: number; g: number; b: number }>;
    scleraLipSamples: Array<{ scleraBrightness: number; lipRedRatio: number }>;
    lastPhysSampleMs: number;
    physiologySamples: FacialPhysiologyFrameSample[];
    eyelidSeries: EyelidDynamicsSample[];
    headTremorSeries: HeadTremorSample[];
    ocularSamples: RawMultiModalCapture['ocularSamples'];
    neckMaxAbsYaw: number;
    frontalIpdMetric: number;
    jawSamples: JawFrameSample[];
    vocalMetrics: VocalBiomarkerMetrics;
    scanAgeSamples: FrameAgeVitalitySample[];
    prevHandTipX: number | null;
    prevHandTipY: number | null;
    handSamples: RawMultiModalCapture['handSamples'];
    handFrames21: HandFrameSample[];
    prevStage8NoseY: number | null;
    legAxialJoltPeak: number;
    stagePeakPSPIMap: Partial<Record<StageKey, number>>;
    microTimeline: FrontendMicroKinematicSample[];
    frontalFrameBase64: string | null;
    leftProfileFrameBase64: string | null;
    leftProfileLandmarks: Point3D[] | null;
    leftProfileBestYaw: number;
    rightProfileFrameBase64: string | null;
    rightProfileLandmarks: Point3D[] | null;
    rightProfileBestYaw: number;
  }>({
    vibraStartMs: 0,
    vibraEndMs: 0,
    prevNoseX: null,
    prevNoseY: null,
    vibraMotionSeries: [],
    vibraLumSeries: [],
    rppgRgbSamples: [],
    scleraLipSamples: [],
    lastPhysSampleMs: 0,
    physiologySamples: [],
    eyelidSeries: [],
    headTremorSeries: [],
    ocularSamples: [],
    neckMaxAbsYaw: 0,
    frontalIpdMetric: 0,
    jawSamples: [],
    vocalMetrics: createDefaultVocalMetrics('quick_protocol'),
    scanAgeSamples: [],
    prevHandTipX: null,
    prevHandTipY: null,
    handSamples: [],
    handFrames21: [],
    prevStage8NoseY: null,
    legAxialJoltPeak: 0,
    stagePeakPSPIMap: {},
    microTimeline: [],
    frontalFrameBase64: null,
    leftProfileFrameBase64: null,
    leftProfileLandmarks: null,
    leftProfileBestYaw: 0,
    rightProfileFrameBase64: null,
    rightProfileLandmarks: null,
    rightProfileBestYaw: 0,
  });

  // Silent background MediaRecorder for embedded Optical-Flow + Micro-Signal analysis during main scan
  const scanRecorderRef = useRef<{
    recorder: MediaRecorder | null;
    chunks: Blob[];
    startPerfMs: number;
    stageTimings: MicroSignalStageTiming[];
    activeStageStartSec: number | null;
    prevNoseX: number | null;
    prevNoseY: number | null;
  }>({
    recorder: null,
    chunks: [],
    startPerfMs: 0,
    stageTimings: [],
    activeStageStartSec: null,
    prevNoseX: null,
    prevNoseY: null,
  });

  const stopBackgroundScanRecorder = useCallback((): Promise<Blob | null> => {
    return new Promise((resolve) => {
      const recState = scanRecorderRef.current;
      const mr = recState.recorder;
      if (!mr || mr.state === 'inactive') {
        const chunks = recState.chunks;
        recState.recorder = null;
        recState.chunks = [];
        if (chunks.length > 0) {
          resolve(new Blob(chunks, { type: chunks[0].type || 'video/webm' }));
        } else {
          resolve(null);
        }
        return;
      }

      let settled = false;
      const finish = () => {
        if (settled) return;
        settled = true;
        const chunks = recState.chunks;
        const mime = mr.mimeType || 'video/webm';
        recState.recorder = null;
        recState.chunks = [];
        if (chunks.length > 0) {
          resolve(new Blob(chunks, { type: mime }));
        } else {
          resolve(null);
        }
      };

      const guard = window.setTimeout(finish, 750);
      mr.onstop = () => {
        window.clearTimeout(guard);
        finish();
      };
      try {
        mr.stop();
      } catch {
        window.clearTimeout(guard);
        finish();
      }
    });
  }, []);

  const scanStateRef = useRef<{
    active: boolean;
    protocolStages: StageKey[];
    stageKey: StageKey;
    subPhase: 'prep' | 'capture';
    peakScoreForStage: number;
    bestFrame: StageKeyframePayload | null;
    collectedStages: StageKeyframePayload[];
  }>({
    active: false,
    protocolStages: PROTOCOL_STAGE_SEQUENCES.complete,
    stageKey: 'stage1_resting',
    subPhase: 'prep',
    peakScoreForStage: -1,
    bestFrame: null,
    collectedStages: [],
  });

  const latestFrameTelemetryRef = useRef<{
    landmarks: Point3D[];
    blendshapes: Record<string, number>;
    aus: ActionUnits;
    pspi: number;
    headPose: { yaw: number; pitch: number; roll: number };
  }>({
    landmarks: [],
    blendshapes: {},
    aus: EMPTY_AUS,
    pspi: 0,
    headPose: { yaw: 0, pitch: 0, roll: 0 },
  });

  const speakInstruction = useCallback((text: string) => {
    speakGuidedPrompt(text, langRef.current, voiceEnabledRef.current);
  }, []);

  useEffect(() => {
    return () => {
      if (timerRef.current) window.clearInterval(timerRef.current);
      if (scanRecorderRef.current.recorder && scanRecorderRef.current.recorder.state !== 'inactive') {
        try {
          scanRecorderRef.current.recorder.stop();
        } catch {}
      }
      scanRecorderRef.current.recorder = null;
      vocalSessionRef.current?.stopCleanup();
      mobileReceiverRef.current?.stop();
      mobileReceiverRef.current = null;
      if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        try {
          window.speechSynthesis.cancel();
        } catch {}
      }
    };
  }, []);

  // STRICT FINITE STATE MACHINE (`GREETING` | `SCANNING` | `REPORT_VIEW`):
  // Pause webcam stream immediately upon entering REPORT_VIEW so reading results never resets or wastes GPU;
  // resume stream only when user explicitly starts a new scan or switches user.
  useEffect(() => {
    const video = videoRef.current;
    if (effectiveScannerMode === 'REPORT_VIEW') {
      if (video && !video.paused) {
        try {
          video.pause();
        } catch {}
      }
      return;
    }

    facePresentRef.current.lastSeenMs = performance.now();
    if (video && video.paused && video.srcObject) {
      video.play().catch(() => {});
    }
  }, [effectiveScannerMode]);

  const ensureMobileBridgeStarted = useCallback(() => {
    if (mobileReceiverRef.current) return;
    const receiver = new DesktopMobileBridgeReceiver(mobileSessionId, {
      onStreamReady: (remoteStream, resLabel) => {
        setMobileCamConnected(true);
        setMobileCamResolution(resLabel);
        setCameraError(null);
        setCameraReady(true);
        if (videoRef.current) {
          videoRef.current.srcObject = remoteStream;
          if (scannerModeRef.current !== 'REPORT_VIEW') {
            videoRef.current.play().catch(() => {});
          }
        }
      },
      onMobileDisconnected: () => {
        setMobileCamConnected(false);
        if (videoRef.current && laptopStreamRef.current) {
          videoRef.current.srcObject = laptopStreamRef.current;
          if (scannerModeRef.current !== 'REPORT_VIEW') {
            videoRef.current.play().catch(() => {});
          }
        } else if (!laptopStreamRef.current) {
          setCameraReady(false);
        }
      },
    });
    mobileReceiverRef.current = receiver;
    receiver.start();
  }, [mobileSessionId]);

  const handleDisconnectMobileCam = useCallback(() => {
    mobileReceiverRef.current?.stop();
    mobileReceiverRef.current = null;
    setMobileCamConnected(false);
    if (videoRef.current && laptopStreamRef.current) {
      videoRef.current.srcObject = laptopStreamRef.current;
      if (scannerModeRef.current !== 'REPORT_VIEW') {
        videoRef.current.play().catch(() => {});
      }
    } else if (!laptopStreamRef.current) {
      setCameraReady(false);
    }
  }, []);

  const captureCurrentVideoFrameBase64 = useCallback((): string => {
    const video = videoRef.current;
    if (!video || video.videoWidth === 0) return '';
    if (!captureCanvasRef.current) {
      captureCanvasRef.current = document.createElement('canvas');
    }
    const canvas = captureCanvasRef.current;
    const scale = Math.min(1, 560 / Math.max(video.videoWidth, video.videoHeight));
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    const ctx = canvas.getContext('2d');
    if (!ctx) return '';
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/jpeg', 0.85);
  }, []);

  // Launch Built-In Laptop Webcam IMMEDIATELY on Startup + Load Unified GPU MediaPipe Vision in Parallel
  useEffect(() => {
    let cancelled = false;
    let stream: MediaStream | null = null;
    let settleTimer: number | null = null;

    async function launchCameraImmediately() {
      // P0-2 / P0-3: Prefer native C++ V4L2 camera_node (owns /dev/video0 & /dev/shm/neuropain_cam_frame!)
      try {
        const camSt = await fetchNativeCameraStatus();
        if (!cancelled && camSt) {
          setP0CameraStatus(camSt);
        }
        if (!cancelled && camSt?.v4l2Active) {
          const nativeHandle = connectNativeV4L2Preview(640, 480);
          if (nativeHandle) {
            p0NativePreviewRef.current = nativeHandle;
            p0UsingV4L2Ref.current = true;
            setUseDirectV4L2Canvas(true);
            nativeHandle.attachDisplayCanvas(v4l2DisplayCanvasRef.current);
            stream = nativeHandle.stream;
            laptopStreamRef.current = stream;
            if (videoRef.current && !mobileReceiverRef.current) {
              videoRef.current.srcObject = stream;
              if (scannerModeRef.current !== 'REPORT_VIEW') {
                await videoRef.current.play().catch(() => {});
              }
              setCameraReady(true);
              setCameraError(null);
            }
            return;
          }
        }
      } catch {}

      // Seamless automatic fallback to browser getUserMedia when V4L2 is absent or unavailable
      try {
        p0UsingV4L2Ref.current = false;
        stream = await navigator.mediaDevices.getUserMedia({
          video: {
            width: { ideal: 1280 },
            height: { ideal: 720 },
            frameRate: { ideal: 60, min: 30 },
            facingMode: 'user',
          },
          audio: false,
        });

        if (cancelled) {
          stream.getTracks().forEach((tr) => tr.stop());
          return;
        }

        laptopStreamRef.current = stream;
        if (videoRef.current && !mobileReceiverRef.current) {
          videoRef.current.srcObject = stream;
          if (scannerModeRef.current !== 'REPORT_VIEW') {
            await videoRef.current.play();
          }
          setCameraReady(true);
          setCameraError(null);
        }

        // Keep browser AWB & AE unlocked in auto-adaptation mode so exposure never freezes dark
        p0DriftTrackerRef.current.reset();
        p0BrowserLockRef.current = { awbLocked: false, aeLocked: false, gainLocked: false };
        void lockBrowserCameraControls;
      } catch (err: any) {
        if (!cancelled && !mobileReceiverRef.current) {
          setCameraError(err?.message || 'Webcam unavailable — enable Demo / Force to test.');
        }
      }
    }

    async function initVisionModels() {
      try {
        setModelLoading(true);
        const visionPkg = await import('@mediapipe/tasks-vision');
        const { FaceLandmarker, HandLandmarker, FilesetResolver } = visionPkg;

        if (FaceLandmarker.FACE_LANDMARKS_TESSELATION) {
          tesselationEdgesRef.current = FaceLandmarker.FACE_LANDMARKS_TESSELATION;
        }
        if (HandLandmarker.HAND_CONNECTIONS) {
          handConnectionsRef.current = HandLandmarker.HAND_CONNECTIONS;
        }

        let filesetResolver: any;
        try {
          filesetResolver = await FilesetResolver.forVisionTasks('/wasm');
        } catch {
          filesetResolver = await FilesetResolver.forVisionTasks(
            'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm'
          );
        }

        visionResolverRef.current = filesetResolver;

        const createFace = async (delegate: 'GPU' | 'CPU', modelPath: string) =>
          FaceLandmarker.createFromOptions(filesetResolver, {
            baseOptions: { modelAssetPath: modelPath, delegate },
            outputFaceBlendshapes: true,
            outputFacialTransformationMatrixes: true,
            runningMode: 'VIDEO',
            numFaces: 1,
          });

        let faceLm: any;
        try {
          faceLm = await createFace('GPU', '/models/face_landmarker.task');
        } catch {
          try {
            faceLm = await createFace('CPU', '/models/face_landmarker.task');
          } catch {
            faceLm = await createFace(
              'GPU',
              'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'
            );
          }
        }

        if (cancelled) {
          faceLm?.close();
          return;
        }

        // Step 1 FPS: Reuse single FaceLandmarker instance; HandLandmarker is created ONLY on Step 7 and disposed afterwards!
        faceLandmarkerRef.current = faceLm;
        handLandmarkerRef.current = null;
        setModelLoading(false);
      } catch {
        if (!cancelled) {
          setModelLoading(false);
        }
      }
    }

    // Start webcam, GPU MediaPipe models, and lightweight AgeGenderNet (~420 KB) concurrently!
    launchCameraImmediately();
    initVisionModels();
    initAgeGenderCNN();

    return () => {
      cancelled = true;
      if (settleTimer !== null) window.clearTimeout(settleTimer);
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      if (p0NativePreviewRef.current) {
        p0NativePreviewRef.current.stop();
        p0NativePreviewRef.current = null;
      } else if (stream) {
        stream.getTracks().forEach((tr) => tr.stop());
      }
      try {
        faceLandmarkerRef.current?.close();
      } catch {}
      try {
        handLandmarkerRef.current?.close();
      } catch {}
    };
  }, []);

  // P0-1 / P0-4: Authoritative C++ `/ws` telemetry bridge + saved anonymous baseline auto-activation
  useEffect(() => {
    if (typeof window === 'undefined') return;
    let disposed = false;
    let reconnectTimer: number | null = null;

    const connectTelemetryWs = () => {
      if (disposed) return;
      try {
        const ws = new WebSocket(getROS2BridgeWebSocketUrl());
        p0WsRef.current = ws;
        ws.onopen = () => {
          if (disposed) {
            ws.close();
            return;
          }
          p0EngineConnectedRef.current = true;
          setP0EngineConnected(true);
          const savedId = getSavedBaselineProfileId();
          if (savedId) {
            void activateCalibrationProfile(savedId).then((res) => {
              if (!disposed && res?.ok) {
                setCalibBaselineId(savedId);
              }
            });
          }
        };
        ws.onmessage = (ev) => {
          if (disposed || typeof ev.data !== 'string') return;
          try {
            const msg = JSON.parse(ev.data);
            const rxNow = performance.now();
            if (msg?.type === 'topic' && msg.data) {
              const td = msg.data as Record<string, unknown>;
              if (msg.topic === '/face/mesh_3d' && typeof td.computeMs === 'number') {
                perfProfiler.recordBackendTiming({ visionCCoreMs: td.computeMs });
              } else if (msg.topic === '/face/depth_normal' && typeof td.inferenceMs === 'number') {
                perfProfiler.recordBackendTiming({ depthAiMs: td.inferenceMs });
              } else if (msg.topic === '/telemetry/vitals' && typeof td.computeMs === 'number') {
                perfProfiler.recordBackendTiming({ biometricsMs: td.computeMs });
              } else if (msg.topic === '/camera/camera_info' && typeof td.actualFps === 'number') {
                perfProfiler.recordBackendTiming({ cameraNodeFps: td.actualFps });
              }
            }
            if (
              msg?.type === 'topic' &&
              msg.topic === '/camera/camera_info' &&
              msg.data &&
              rxNow - p0LastCamStatusSyncMsRef.current >= 450
            ) {
              p0LastCamStatusSyncMsRef.current = rxNow;
              const ci = msg.data as Record<string, unknown>;
              setP0CameraStatus((prev) => ({
                v4l2Active: Boolean(ci.v4l2Active ?? prev?.v4l2Active ?? false),
                shmOpen: prev?.shmOpen ?? true,
                shmPath: String(ci.shmPath || prev?.shmPath || '/dev/shm/neuropain_cam_frame'),
                device: prev?.device || '/dev/video0',
                pixelFormat: String(ci.pixelFormat || prev?.pixelFormat || 'MJPG'),
                actualFps: Number(ci.actualFps ?? prev?.actualFps ?? 0),
                meanLuma: typeof ci.meanLuma === 'number' ? ci.meanLuma : prev?.meanLuma,
                lowLightBoost: Boolean(ci.lowLightBoost ?? prev?.lowLightBoost ?? false),
                awbLocked: Boolean(ci.awbLocked ?? false),
                aeLocked: Boolean(ci.aeLocked ?? false),
                gainLocked: Boolean(ci.gainLocked ?? false),
                wbDrift: Boolean(ci.wbDrift ?? false),
                aeDrift: Boolean(ci.aeDrift ?? false),
                colorFidelity: (ci.colorFidelity as CameraControlStatus['colorFidelity']) || prev?.colorFidelity || 'raw_v4l2',
              }));
            }
            if (msg?.type === 'topic' && msg.topic === '/telemetry/vitals' && msg.data) {
              const parsed = parseAndValidateCppVitals(msg.data as Record<string, unknown>);
              if (rxNow - p0LastHudUiSyncMsRef.current >= 220) {
                p0LastHudUiSyncMsRef.current = rxNow;
                setP0Vitals(parsed);
                if (parsed.baselineProfileId) {
                  setCalibBaselineId(parsed.baselineProfileId);
                }
                // P0-1 Single Source of Truth + Step 6 Data Honesty: show null ("—") when signal quality is low or head is moving!
                setLivePSPI(parsed.pspi);
                const hasHighMotion = parsed.qualityFlags.includes('high_motion');
                if (parsed.bpm !== null && parsed.bpmConfidence >= 0.28 && !hasHighMotion) {
                  setLiveHeartBpm(Math.round(parsed.bpm));
                  setLiveBpmStatus('ok');
                } else {
                  setLiveHeartBpm(null);
                  setLiveBpmStatus(hasHighMotion ? 'moving' : 'low_signal');
                }
                if (parsed.calibrationActive) {
                  setCalibRunning(true);
                  setCalibElapsedSec(parsed.calibrationElapsedSec ?? 0);
                }
              }
              if (parsed.calibrationActive) {
                const el = parsed.calibrationElapsedSec ?? 0;
                const tgt = parsed.calibrationTargetSec ?? 60;
                if (el >= tgt && !p0CalibAutoFinishRef.current) {
                  p0CalibAutoFinishRef.current = true;
                  void finishCalibration60s(false).then((fin) => {
                    p0CalibAutoFinishRef.current = false;
                    if (!disposed) {
                      setCalibRunning(false);
                      if (fin?.ok && fin.profile_id) {
                        setCalibBaselineId(fin.profile_id);
                        setCalibError(null);
                      } else if (fin?.error) {
                        setCalibError(fin.error);
                      }
                    }
                  });
                }
              }
            }
          } catch {}
        };
        ws.onerror = () => {
          p0EngineConnectedRef.current = false;
          setP0EngineConnected(false);
        };
        ws.onclose = () => {
          p0EngineConnectedRef.current = false;
          setP0EngineConnected(false);
          if (!disposed && reconnectTimer === null) {
            reconnectTimer = window.setTimeout(() => {
              reconnectTimer = null;
              connectTelemetryWs();
            }, 2500);
          }
        };
      } catch {
        p0EngineConnectedRef.current = false;
        setP0EngineConnected(false);
      }
    };

    connectTelemetryWs();
    return () => {
      disposed = true;
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
      try {
        p0WsRef.current?.close();
      } catch {}
      p0WsRef.current = null;
    };
  }, []);

  /**
   * Lightweight 3-Shot Age & Vitality Calibration (runs at most 3 shots @ 350 ms while frontal in idle mode,
   * then stops cleanly; zero Face ID, zero biometric locking, zero recognition overhead).
   */
  useEffect(() => {
    if (!cameraReady || effectiveScannerMode !== 'GREETING') return;

    const ageTimerId = window.setInterval(() => {
      if (
        scannerModeRef.current !== 'GREETING' ||
        scanStateRef.current.active ||
        scanPhaseRef.current !== 'idle'
      ) {
        return;
      }

      const now = performance.now();
      const noFaceDurationMs =
        facePresentRef.current.lastSeenMs > 0 ? now - facePresentRef.current.lastSeenMs : 0;
      const faceGone = !facePresentRef.current.detected || noFaceDurationMs >= FACE_EXIT_RESET_MS;

      if (faceGone) {
        if (facePresentRef.current.lastSeenMs > 0 && noFaceDurationMs >= FACE_EXIT_RESET_MS) {
          if (cnnAgeStateRef.current.shots.length > 0 || cnnAgeStateRef.current.doneForCurrentSeat) {
            rollingAgeSamplesRef.current = [];
            cnnAgeStateRef.current = {
              shots: [],
              inFlight: false,
              doneForCurrentSeat: false,
              failedCount: 0,
              seatGeneration: cnnAgeStateRef.current.seatGeneration + 1,
            };
          }
          setLiveAgeRange(null);
          setLiveVitalityScore(null);
          setLiveAgeLowSignal('low_signal');
        }
        return;
      }

      const cnnState = cnnAgeStateRef.current;
      const pose = latestFrameTelemetryRef.current.headPose;
      const isFrontalAligned = Math.abs(pose.yaw) <= 20 && Math.abs(pose.pitch) <= 18 && Math.abs(pose.roll) <= 16;
      const videoEl = videoRef.current;
      const curPts = latestFrameTelemetryRef.current.landmarks;

      if (!isFrontalAligned) {
        setLiveAgeLowSignal('moving');
        return;
      }
      if (!lightingValidRef.current) {
        setLiveAgeLowSignal('low_signal');
        return;
      }

      if (
        !cnnState.doneForCurrentSeat &&
        !cnnState.inFlight &&
        isFrontalAligned &&
        lightingValidRef.current &&
        videoEl &&
        curPts.length >= 468
      ) {
        cnnState.inFlight = true;
        const genAtStart = cnnState.seatGeneration;
        const blendSnap = latestFrameTelemetryRef.current.blendshapes;
        const imgSnap = latestImageDataRef.current;
        const aspectSnap = liveVideoAspectRef.current || 16 / 9;

        predictSingleShotAgeCNN(videoEl, curPts, blendSnap, imgSnap, aspectSnap)
          .then((cnnSample) => {
            const latestCnn = cnnAgeStateRef.current;
            if (latestCnn.seatGeneration !== genAtStart) return;
            latestCnn.inFlight = false;

            if (scannerModeRef.current !== 'GREETING' || !facePresentRef.current.detected) {
              return;
            }

            if (cnnSample) {
              latestCnn.shots.push(cnnSample);
              rollingAgeSamplesRef.current.push(cnnSample);
              if (rollingAgeSamplesRef.current.length > 12) rollingAgeSamplesRef.current.shift();
              if (latestCnn.shots.length >= CNN_TARGET_SHOTS) {
                latestCnn.doneForCurrentSeat = true;
              }
            } else {
              // Step 6 Data Honesty: DO NOT fall back to hardcoded age constant; keep null ("—")!
              latestCnn.failedCount += 1;
              if (latestCnn.failedCount >= CNN_TARGET_SHOTS) {
                latestCnn.doneForCurrentSeat = true;
                if (latestCnn.shots.length === 0) {
                  setLiveAgeRange(null);
                  setLiveVitalityScore(null);
                  setLiveAgeLowSignal('low_signal');
                }
              }
            }

            if (latestCnn.shots.length > 0) {
              const refinedEst = computeStabilizedAgeRange({
                samples: latestCnn.shots,
                lockedAgeRange: null,
              });
              setLiveAgeRange([refinedEst.ageLow, refinedEst.ageHigh]);
              setLiveVitalityScore(refinedEst.vitalityScore);
              setLiveAgeLowSignal('ok');
            }
          })
          .catch(() => {
            if (cnnAgeStateRef.current.seatGeneration === genAtStart) {
              cnnAgeStateRef.current.inFlight = false;
            }
          });
      }
    }, WATCHDOG_INTERVAL_MS);

    return () => {
      window.clearInterval(ageTimerId);
    };
  }, [cameraReady, effectiveScannerMode, liveVideoAspectRef]);

  // Unified 60-FPS GPU Tracking Loop (Zero duplicate networks, 0 ms extra latency)
  useEffect(() => {
    if (!cameraReady) return;

    let lastVideoTime = -1;
    let lastNativeFrameSeq = -1;
    let lastVideoCallbackSeq = -1;
    let lastUiSyncMs = 0;
    let frameCounter = 0;
    let fpsTimerMs = performance.now();
    const rollingGreenVals: Array<{ t: number; g: number }> = [];

    // Step 1: Decoupled display-rate camera capture notification via requestVideoFrameCallback
    let rvfcId = 0;
    const vidForRvfc = videoRef.current as (HTMLVideoElement & {
      requestVideoFrameCallback?: (cb: () => void) => number;
      cancelVideoFrameCallback?: (id: number) => void;
    }) | null;
    const onVideoFrame = () => {
      videoFrameReadySeqRef.current += 1;
      if (!p0UsingV4L2Ref.current) {
        perfProfiler.recordStage('cameraCapture', 0.4);
      }
      if (vidForRvfc && typeof vidForRvfc.requestVideoFrameCallback === 'function') {
        rvfcId = vidForRvfc.requestVideoFrameCallback(onVideoFrame);
      }
    };
    if (vidForRvfc && typeof vidForRvfc.requestVideoFrameCallback === 'function') {
      rvfcId = vidForRvfc.requestVideoFrameCallback(onVideoFrame);
    }

    const ensureStep7HandLandmarker = () => {
      if (handLandmarkerRef.current || handModelLoadingRef.current || !visionResolverRef.current) return;
      handModelLoadingRef.current = true;
      void (async () => {
        try {
          const { HandLandmarker } = await import('@mediapipe/tasks-vision');
          const resolver = visionResolverRef.current;
          if (!resolver) return;
          const createHand = async (delegate: 'GPU' | 'CPU', modelPath: string) =>
            HandLandmarker.createFromOptions(resolver, {
              baseOptions: { modelAssetPath: modelPath, delegate },
              runningMode: 'VIDEO',
              numHands: 2,
              minHandDetectionConfidence: 0.3,
              minHandPresenceConfidence: 0.3,
              minTrackingConfidence: 0.3,
            });
          let h: any = null;
          try {
            h = await createHand('GPU', '/models/hand_landmarker.task');
          } catch {
            try {
              h = await createHand('CPU', '/models/hand_landmarker.task');
            } catch {
              h = null;
            }
          }
          const stNow = scanStateRef.current;
          const stillNeedsHand =
            (stNow.active && stNow.stageKey === 'stage7_hands') || protocolId === 'quick_hands';
          if (stillNeedsHand && h) {
            handLandmarkerRef.current = h;
          } else {
            h?.close?.();
          }
        } catch {
        } finally {
          handModelLoadingRef.current = false;
        }
      })();
    };

    const disposeStep7HandLandmarker = () => {
      if (handLandmarkerRef.current) {
        try {
          handLandmarkerRef.current.close?.();
        } catch {}
        handLandmarkerRef.current = null;
      }
    };

    if (!lumCanvasRef.current) {
      lumCanvasRef.current = document.createElement('canvas');
      lumCanvasRef.current.width = 160;
      lumCanvasRef.current.height = 120;
    }
    if (!roiPatchCanvasRef.current) {
      roiPatchCanvasRef.current = document.createElement('canvas');
      roiPatchCanvasRef.current.width = 96;
      roiPatchCanvasRef.current.height = 64;
    }

    const tick = () => {
      const video = videoRef.current;
      const faceLm = faceLandmarkerRef.current;
      const overlay = overlayCanvasRef.current;
      const now = performance.now();

      frameCounter++;
      if (now - fpsTimerMs >= 1000) {
        setFps(Math.min(60, Math.round((frameCounter * 1000) / (now - fpsTimerMs))));
        frameCounter = 0;
        fpsTimerMs = now;
      }

      const sState = scanStateRef.current;
      if (
        sState.active &&
        sState.stageKey === 'stage2_vocal' &&
        sState.subPhase === 'capture' &&
        vocalSessionRef.current &&
        !vocalSessionRef.current.micDenied
      ) {
        const vf = vocalSessionRef.current.sampleFrame();
        if (now - lastUiSyncMs >= 75) {
          setLiveVocalState({ ...vf, micSkipped: false });
        }
      }

      // Freeze GPU inference while report is pinned in REPORT_VIEW
      if (scannerModeRef.current === 'REPORT_VIEW') {
        rafRef.current = requestAnimationFrame(tick);
        return;
      }

      const nativeHandle = p0UsingV4L2Ref.current && !mobileReceiverRef.current ? p0NativePreviewRef.current : null;
      const nativeSeq = nativeHandle ? nativeHandle.getFrameSeq() : -1;
      const hasNewNativeFrame = Boolean(nativeHandle && nativeSeq > 0 && nativeSeq !== lastNativeFrameSeq);
      const curRvfcSeq = videoFrameReadySeqRef.current;
      const hasNewVideoFrame = Boolean(
        video &&
          video.readyState >= 2 &&
          (curRvfcSeq > 0 ? curRvfcSeq !== lastVideoCallbackSeq : video.currentTime !== lastVideoTime)
      );

      // Step 1: Lazy-load HandLandmarker ONLY during step 7 (hand tremor), dispose immediately afterwards!
      const isStage7HandActive =
        (sState.active && sState.stageKey === 'stage7_hands') || protocolId === 'quick_hands';
      if (isStage7HandActive) {
        ensureStep7HandLandmarker();
      } else if (handLandmarkerRef.current) {
        disposeStep7HandLandmarker();
      }

      // Step 1: Rate-limit MediaPipe FaceLandmarker to <= 30 Hz, never queue if busy, downscale input to width 480!
      const canRunFaceRate = now - lastFaceInferMsRef.current >= MEDIAPIPE_FACE_MIN_INTERVAL_MS;
      if (
        faceLm &&
        !faceInferBusyRef.current &&
        canRunFaceRate &&
        (hasNewNativeFrame || (!nativeHandle && hasNewVideoFrame))
      ) {
        faceInferBusyRef.current = true;
        lastFaceInferMsRef.current = now;
        if (hasNewNativeFrame) {
          lastNativeFrameSeq = nativeSeq;
        }
        if (curRvfcSeq > 0) {
          lastVideoCallbackSeq = curRvfcSeq;
        }
        if (video && video.readyState >= 2) {
          lastVideoTime = video.currentTime;
        }
        const detectSource: HTMLCanvasElement | HTMLVideoElement | null = hasNewNativeFrame
          ? nativeHandle!.canvas
          : video;
        if (!detectSource) {
          faceInferBusyRef.current = false;
          rafRef.current = requestAnimationFrame(tick);
          return;
        }
        const srcW = detectSource instanceof HTMLVideoElement ? detectSource.videoWidth : detectSource.width;
        const srcH = detectSource instanceof HTMLVideoElement ? detectSource.videoHeight : detectSource.height;
        if (srcW > 0 && srcH > 0) {
          liveVideoAspectRef.current = srcW / srcH;
        }

        // Internal MediaPipe input preparation (NEVER shown in preview; preview always shows full unmodified frame).
        // Optional internal ROI crop is strictly gated behind ENABLE_ROI_CROP (default OFF).
        const activeInternalRoi =
          ENABLE_ROI_CROP && !isStage7HandActive ? internalRoiRef.current : null;
        let mpSource: HTMLCanvasElement | HTMLVideoElement = detectSource;
        if (activeInternalRoi && srcW > 0 && srcH > 0) {
          const sx = Math.round(activeInternalRoi.x * srcW);
          const sy = Math.round(activeInternalRoi.y * srcH);
          const sw = Math.max(32, Math.round(activeInternalRoi.w * srcW));
          const sh = Math.max(32, Math.round(activeInternalRoi.h * srcH));
          const targetW = Math.min(MEDIAPIPE_INPUT_WIDTH, sw);
          const targetH = Math.max(64, Math.round((sh * targetW) / sw));
          if (!mpInputCanvasRef.current) {
            mpInputCanvasRef.current = document.createElement('canvas');
          }
          const mpC = mpInputCanvasRef.current;
          if (mpC.width !== targetW || mpC.height !== targetH) {
            mpC.width = targetW;
            mpC.height = targetH;
          }
          const mpCtx = mpC.getContext('2d', { alpha: false });
          if (mpCtx) {
            mpCtx.drawImage(detectSource, sx, sy, sw, sh, 0, 0, targetW, targetH);
            mpSource = mpC;
          }
        } else if (srcW > MEDIAPIPE_INPUT_WIDTH && srcH > 0) {
          const targetW = MEDIAPIPE_INPUT_WIDTH;
          const targetH = Math.max(64, Math.round((srcH * targetW) / srcW));
          if (!mpInputCanvasRef.current) {
            mpInputCanvasRef.current = document.createElement('canvas');
          }
          const mpC = mpInputCanvasRef.current;
          if (mpC.width !== targetW || mpC.height !== targetH) {
            mpC.width = targetW;
            mpC.height = targetH;
          }
          const mpCtx = mpC.getContext('2d', { alpha: false });
          if (mpCtx) {
            mpCtx.drawImage(detectSource, 0, 0, targetW, targetH);
            mpSource = mpC;
          }
        }

        const tFace0 = performance.now();
        let detection: any = null;
        try {
          detection = faceLm.detectForVideo(mpSource, now);
        } finally {
          faceInferBusyRef.current = false;
        }
        perfProfiler.recordStage('mediapipeFace', performance.now() - tFace0);
        if (activeInternalRoi && detection?.faceLandmarks && detection.faceLandmarks.length > 0) {
          detection.faceLandmarks[0] = mapRoiLandmarksToFullFrame(
            detection.faceLandmarks[0],
            activeInternalRoi
          );
        }
        const hasFace = Boolean(detection?.faceLandmarks && detection.faceLandmarks.length > 0);
        if (ENABLE_ROI_CROP) {
          internalRoiRef.current = hasFace
            ? computeInternalFaceRoi(detection.faceLandmarks[0])
            : null;
        } else {
          internalRoiRef.current = null;
        }

        let handRes: any = null;
        const activeHandLm = handLandmarkerRef.current;
        if (Boolean(activeHandLm) && isStage7HandActive) {
          try {
            const tHand0 = performance.now();
            handRes = activeHandLm.detectForVideo(mpSource, Math.round(now) + 1);
            perfProfiler.recordStage('mediapipeHand', performance.now() - tHand0);
          } catch {}
        }
        const detectedHands: Point3D[][] = handRes?.landmarks || [];
        const handednesses = handRes?.handednesses || [];

        let lockedHandPts: Point3D[] | null = null;
        let lockedHandSide: 'Left' | 'Right' = 'Right';
        let bestHandScore = -1;

        for (let hi = 0; hi < detectedHands.length; hi++) {
          const hPts = detectedHands[hi];
          if (!hPts || hPts.length < 21) continue;

          // Auto Left/Right Open-Palm Detection ANYWHERE in frame (no rigid target box restriction!)
          const knuckleRawX = (hPts[5].x + hPts[9].x + hPts[13].x + hPts[17].x) * 0.25;
          const knuckleY = (hPts[5].y + hPts[9].y + hPts[13].y + hPts[17].y) * 0.25;
          const mirroredX = 1 - knuckleRawX;

          const knuckleSpan = Math.hypot(
            hPts[5].x - hPts[17].x,
            hPts[5].y - hPts[17].y
          );
          const fingerExtendSpan = Math.hypot(
            hPts[12].x - hPts[0].x,
            hPts[12].y - hPts[0].y
          );

          const validOpenHandAnywhere =
            knuckleY >= 0.03 &&
            knuckleY <= 0.98 &&
            (knuckleSpan >= 0.025 || fingerExtendSpan >= 0.07);

          if (validOpenHandAnywhere) {
            const score = knuckleSpan * 4 + fingerExtendSpan * 2 - Math.abs(mirroredX - 0.5) * 0.25;
            if (score > bestHandScore) {
              bestHandScore = score;
              lockedHandPts = hPts.map((p) => ({ x: p.x, y: p.y, z: p.z }));
              // MediaPipe handedness on raw un-mirrored webcam frame: 'Left' = physical Right Hand (`O'ng qo'l`), 'Right' = physical Left Hand (`Chap qo'l`)
              const catName = handednesses?.[hi]?.[0]?.categoryName;
              lockedHandSide = catName === 'Left' ? 'Right' : 'Left';
            }
          }
        }

        if (lockedHandPts) {
          const votes = handednessVotesRef.current;
          votes.push(lockedHandSide);
          if (votes.length > 7) votes.shift();
          const leftCnt = votes.filter((v) => v === 'Left').length;
          const smoothedSide: 'Left' | 'Right' = leftCnt > votes.length / 2 ? 'Left' : 'Right';
          lockedHandSide = smoothedSide;

          const wasLocked = handBoxPresentRef.current.locked;
          handBoxPresentRef.current = { locked: true, lastSeenMs: now };
          if (!wasLocked) {
            setHandLockedInBox(true);
          }
          setDetectedHandSide(smoothedSide);
          if (liveHandednessRef) {
            liveHandednessRef.current = smoothedSide;
          }
          if (liveHandLandmarksRef) {
            liveHandLandmarksRef.current = lockedHandPts;
          }
        } else if (now - handBoxPresentRef.current.lastSeenMs > 240) {
          if (handBoxPresentRef.current.locked) {
            handBoxPresentRef.current.locked = false;
            handednessVotesRef.current = [];
            setHandLockedInBox(false);
          }
        }

        if (overlay && srcW > 0 && srcH > 0) {
          if (overlay.width !== srcW || overlay.height !== srcH) {
            overlay.width = srcW;
            overlay.height = srcH;
          }
          const ctx = overlay.getContext('2d');
          if (ctx) {
            ctx.clearRect(0, 0, overlay.width, overlay.height);
            const w = overlay.width;
            const h = overlay.height;

            if (hasFace && showMeshRef.current) {
              const pts: Point3D[] = detection.faceLandmarks[0];
              const edges = tesselationEdgesRef.current;
              ctx.strokeStyle =
                theme === 'dark' ? 'rgba(34, 211, 238, 0.20)' : 'rgba(2, 132, 199, 0.20)';
              ctx.lineWidth = 0.8;
              ctx.beginPath();
              for (let i = 0; i < edges.length; i += 3) {
                const e = edges[i];
                const p1 = pts[e.start];
                const p2 = pts[e.end];
                if (p1 && p2) {
                  ctx.moveTo(p1.x * w, p1.y * h);
                  ctx.lineTo(p2.x * w, p2.y * h);
                }
              }
              ctx.stroke();

              if (pts.length >= 478) {
                ctx.strokeStyle = '#22d3ee';
                ctx.lineWidth = 1.6;
                for (const irisIdx of [468, 473]) {
                  const ip = pts[irisIdx];
                  ctx.beginPath();
                  ctx.arc(
                    ip.x * w,
                    ip.y * h,
                    sState.stageKey === 'stage5_ocular' ? 6 : 3.5,
                    0,
                    Math.PI * 2
                  );
                  ctx.stroke();
                }
              }

              if (
                (sState.active && sState.stageKey === 'stage6_jaw_neck') ||
                protocolId === 'quick_jaw'
              ) {
                const jawChain = [234, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 454];
                ctx.strokeStyle = 'rgba(245, 158, 11, 0.92)';
                ctx.lineWidth = 2.5;
                ctx.beginPath();
                jawChain.forEach((lmIdx, k) => {
                  const p = pts[lmIdx];
                  if (!p) return;
                  if (k === 0) ctx.moveTo(p.x * w, p.y * h);
                  else ctx.lineTo(p.x * w, p.y * h);
                });
                ctx.stroke();

                if (pts[168] && pts[152]) {
                  ctx.strokeStyle = 'rgba(34, 211, 238, 0.9)';
                  ctx.setLineDash([4, 4]);
                  ctx.lineWidth = 1.8;
                  ctx.beginPath();
                  ctx.moveTo(pts[168].x * w, pts[168].y * h);
                  ctx.lineTo(pts[152].x * w, pts[152].y * h);
                  ctx.stroke();
                  ctx.setLineDash([]);
                }

                for (const jIdx of [234, 172, 152, 397, 454]) {
                  const jp = pts[jIdx];
                  if (!jp) continue;
                  ctx.fillStyle = jIdx === 152 ? '#22d3ee' : '#f59e0b';
                  ctx.beginPath();
                  ctx.arc(jp.x * w, jp.y * h, jIdx === 152 ? 5 : 4.2, 0, Math.PI * 2);
                  ctx.fill();
                }
              }
            }

            if (detectedHands.length > 0) {
              const hConns = handConnectionsRef.current;
              for (const hPts of detectedHands) {
                ctx.strokeStyle = 'rgba(16, 185, 129, 0.92)';
                ctx.lineWidth = 2.4;
                ctx.beginPath();
                for (const c of hConns) {
                  const a = hPts[c.start];
                  const b = hPts[c.end];
                  if (a && b) {
                    ctx.moveTo(a.x * w, a.y * h);
                    ctx.lineTo(b.x * w, b.y * h);
                  }
                }
                ctx.stroke();

                for (let j = 0; j < hPts.length; j++) {
                  const hp = hPts[j];
                  const isTip = j === 4 || j === 8 || j === 12 || j === 16 || j === 20;
                  ctx.fillStyle = isTip ? '#34d399' : '#ecfeff';
                  ctx.beginPath();
                  ctx.arc(hp.x * w, hp.y * h, isTip ? 4.4 : 3.0, 0, Math.PI * 2);
                  ctx.fill();
                }
              }
            }
          }
        }

        if (hasFace) {
          facePresentRef.current = { detected: true, lastSeenMs: now };

          const pts: Point3D[] = detection.faceLandmarks[0].map((p: any) => ({
            x: p.x,
            y: p.y,
            z: p.z,
          }));
          liveLandmarksRef.current = pts;

          const blendMap: Record<string, number> = {};
          const categories = detection.faceBlendshapes?.[0]?.categories || [];
          for (let i = 0; i < categories.length; i++) {
            blendMap[categories[i].categoryName] = categories[i].score;
          }
          if (liveBlendshapesRef) {
            liveBlendshapesRef.current = blendMap;
          }

          const aus = blendshapesToAUs(blendMap);
          const pspiObj = calculatePSPI(aus);
          const matrixData = detection.facialTransformationMatrixes?.[0]?.data;
          const headPose = extractHeadPose(matrixData, pts);
          if (liveUnifiedPoseRef) {
            liveUnifiedPoseRef.current.mpYaw = headPose.yaw;
            liveUnifiedPoseRef.current.mpPitch = headPose.pitch;
            liveUnifiedPoseRef.current.mpRoll = headPose.roll;
            if (matrixData && matrixData.length >= 16) {
              if (!liveUnifiedPoseRef.current.facialMatrix) {
                liveUnifiedPoseRef.current.facialMatrix = new Float32Array(16);
              }
              liveUnifiedPoseRef.current.facialMatrix.set(
                matrixData instanceof Float32Array ? matrixData.subarray(0, 16) : matrixData.slice(0, 16)
              );
              liveUnifiedPoseRef.current.facialMatrixMs = now;
            }
          }
          const unifiedYaw =
            liveUnifiedPoseRef && liveUnifiedPoseRef.current.source === 'backend_profile'
              ? liveUnifiedPoseRef.current.activeYaw
              : headPose.yaw;
          const unifiedPitch =
            liveUnifiedPoseRef && liveUnifiedPoseRef.current.source === 'backend_profile'
              ? liveUnifiedPoseRef.current.activePitch
              : headPose.pitch;
          const unifiedRoll =
            liveUnifiedPoseRef && liveUnifiedPoseRef.current.source === 'backend_profile'
              ? liveUnifiedPoseRef.current.activeRoll
              : headPose.roll;
          const irisData = extractIrisTelemetry(pts);
          latestIrisGazeAbsXRef.current = Math.abs(irisData.gazeX || 0);

          const bTrk = blinkTrackerRef.current;
          if (aus.AU43 >= 0.52 && !bTrk.currentlyClosed && now - bTrk.lastBlinkMs > 200) {
            bTrk.currentlyClosed = true;
            bTrk.lastBlinkMs = now;
            if (sState.active) bTrk.scanBlinkCount += 1;
          } else if (aus.AU43 < 0.28) {
            bTrk.currentlyClosed = false;
          }

          latestFrameTelemetryRef.current = {
            landmarks: pts,
            blendshapes: blendMap,
            aus,
            pspi: pspiObj.normalizedPSPI,
            headPose,
          };

          let minX = 1;
          let maxX = 0;
          let minY = 1;
          let maxY = 0;
          for (let i = 0; i < pts.length; i++) {
            if (pts[i].x < minX) minX = pts[i].x;
            if (pts[i].x > maxX) maxX = pts[i].x;
            if (pts[i].y < minY) minY = pts[i].y;
            if (pts[i].y > maxY) maxY = pts[i].y;
          }
          const faceCx = (minX + maxX) * 0.5;
          const faceCy = (minY + maxY) * 0.5;
          const faceHeightRatio = Number((maxY - minY).toFixed(2));
          const guideStatus = evaluateFaceInStaticGuide(faceCx, faceCy, faceHeightRatio);

          let lightingOk = true;
          let dimLighting = false;
          let harshShadow = false;
          let shadowContrast = 0;
          let diffPct = 0;
          let meanLum = 120;
          let leftLum = 120;
          let rightLum = 120;
          let roiR = 135;
          let roiG = 115;
          let roiB = 105;
          let scleraBrightness = 152;
          let lipRedRatio = 1.28;
          let currentImgData: ImageData | null = null;

          const lumCanvas = lumCanvasRef.current;
          const lumCtx = lumCanvas?.getContext('2d', { willReadFrequently: true });
          const shouldReadLumNow = sState.active || now - lastUiSyncMs >= 220;
          if (lumCanvas && lumCtx && shouldReadLumNow) {
            lumCtx.drawImage(detectSource, 0, 0, lumCanvas.width, lumCanvas.height);
            currentImgData = lumCtx.getImageData(0, 0, lumCanvas.width, lumCanvas.height);
            const lumRes = evaluateLightingBalance(currentImgData, pts);
            lightingOk = lumRes.lightingOk;
            dimLighting = lumRes.dimLighting;
            harshShadow = lumRes.harshShadow;
            shadowContrast = lumRes.shadowContrast;
            diffPct = lumRes.diffPct;
            meanLum = lumRes.meanLuminance;
            if (liveLightingLumRef) liveLightingLumRef.current = meanLum;
            leftLum = lumRes.leftLuminance;
            rightLum = lumRes.rightLuminance;
            roiR = lumRes.roiR;
            roiG = lumRes.roiG;
            roiB = lumRes.roiB;
            scleraBrightness = lumRes.scleraBrightness;
            lipRedRatio = lumRes.lipRedRatio;
            latestImageDataRef.current = currentImgData;
            lightingValidRef.current = meanLum >= 50 && shadowContrast <= 0.48;
          } else if (latestImageDataRef.current) {
            currentImgData = latestImageDataRef.current;
            lightingOk = lightingValidRef.current;
            meanLum = liveLightingLumRef?.current ?? 120;
          }

          // Lightweight vitality-only sampling during Stage 1 Resting scan capture (0 Face ID / 0 recognition overhead!)
          const aspect = liveVideoAspectRef.current || 16 / 9;
          if (
            Math.abs(headPose.yaw) <= 22 &&
            Math.abs(headPose.roll) <= 18 &&
            aus.AU12 < 2.2 &&
            sState.active &&
            sState.stageKey === 'stage1_resting' &&
            sState.subPhase === 'capture' &&
            now - lastUiSyncMs >= 100 &&
            meanLum >= 50 &&
            shadowContrast <= 0.48
          ) {
            const vit = computeVitalityMetricsFromFrame(pts, blendMap, currentImgData, aspect);
            const cnnShots = cnnAgeStateRef.current.shots;
            const lockedCnnAge =
              cnnShots.length > 0
                ? computeMedian(
                    cnnShots.map((s) => s.rawAge),
                    18.0
                  )
                : 18.0;
            multiModalRef.current.scanAgeSamples.push({
              rawAge: lockedCnnAge,
              vitalityScore: vit.vitalityScore,
              skinSmoothnessPct: vit.skinSmoothnessPct,
              neotenyScore: Math.round(clamp(100 - Math.max(0, lockedCnnAge - 14) * 1.45, 25, 99)),
              isCnnSample: cnnShots.length > 0,
            });
          }

          rollingGreenVals.push({ t: now, g: roiG });
          while (rollingGreenVals.length > 180) rollingGreenVals.shift();

          if (sState.active && sState.subPhase === 'capture') {
            const mm = multiModalRef.current;
            const sk = sState.stageKey;

            const prevPeak = mm.stagePeakPSPIMap[sk] ?? 0;
            if (pspiObj.normalizedPSPI > prevPeak) {
              mm.stagePeakPSPIMap[sk] = pspiObj.normalizedPSPI;
            }

            if (
              sk === 'stage1_resting' ||
              sk === 'stage2_vocal' ||
              sk === 'stage4_brow' ||
              sk === 'stage5_ocular' ||
              sk === 'stage8_legs'
            ) {
              mm.rppgRgbSamples.push({ tMs: now, r: roiR, g: roiG, b: roiB });
            }

            mm.ocularSamples.push({
              tMs: now,
              stageKey: sk,
              gazeX: irisData.gazeX,
              leftPupilRatio: irisData.leftPupilRatio,
              rightPupilRatio: irisData.rightPupilRatio,
            });

            // >= 30 FPS pure-arithmetic Eyelid Fissure (mm), Ocular Drift & Head Micro-Tremor
            const curIpdNorm = Math.max(
              0.04,
              Math.hypot((pts[263].x - pts[33].x) * aspect, pts[263].y - pts[33].y) * 0.685
            );
            const rFisNorm = Math.hypot((pts[159].x - pts[145].x) * aspect, pts[159].y - pts[145].y);
            const lFisNorm = Math.hypot((pts[386].x - pts[374].x) * aspect, pts[386].y - pts[374].y);
            const rSpanNorm = Math.max(0.015, Math.hypot((pts[133].x - pts[33].x) * aspect, pts[133].y - pts[33].y));
            const lSpanNorm = Math.max(0.015, Math.hypot((pts[263].x - pts[362].x) * aspect, pts[263].y - pts[362].y));
            const rFisMm = (rFisNorm / curIpdNorm) * 63.0;
            const lFisMm = (lFisNorm / curIpdNorm) * 63.0;
            const vw = srcW || 640;
            const vh = srcH || 480;
            const rIrisPx = pts.length >= 478 && pts[469] && pts[471]
              ? Math.hypot((pts[469].x - pts[471].x) * vw, (pts[469].y - pts[471].y) * vh)
              : 14;
            const lIrisPx = pts.length >= 478 && pts[474] && pts[476]
              ? Math.hypot((pts[474].x - pts[476].x) * vw, (pts[474].y - pts[476].y) * vh)
              : 14;
            const vertGaze = pts.length >= 478 && pts[468]
              ? (pts[468].y - 0.5 * (pts[159].y + pts[145].y)) / Math.max(0.01, rFisNorm)
              : 0;
            if (mm.eyelidSeries.length < 1800) {
              mm.eyelidSeries.push({
                tMs: now,
                stageKey: sk,
                rightFissureMm: Math.round(rFisMm * 100) / 100,
                leftFissureMm: Math.round(lFisMm * 100) / 100,
                rightOpenRatio: clamp(rFisNorm / (rSpanNorm * 0.42), 0, 1.5),
                leftOpenRatio: clamp(lFisNorm / (lSpanNorm * 0.42), 0, 1.5),
                ipdPx: Math.round(curIpdNorm * vw),
                gazeDegX: Math.round(irisData.gazeX * 26 * 10) / 10,
                gazeDegY: Math.round(vertGaze * 18 * 10) / 10,
                irisDiamLeftPx: Math.round(lIrisPx * 10) / 10,
                irisDiamRightPx: Math.round(rIrisPx * 10) / 10,
              });
            }

            if (mm.headTremorSeries.length < 1200) {
              mm.headTremorSeries.push({
                tMs: now,
                stageKey: sk,
                noseNormX: pts[1].x * aspect,
                noseNormY: pts[1].y,
                glabNormX: pts[168].x * aspect,
                glabNormY: pts[168].y,
              });
            }

            // High-rate 30-60 FPS Micro-Kinematic Timeline for ms-level CN VII onset latency & 40-550ms pain micro-flinches
            if (mm.microTimeline.length < 2400) {
              const recSt = scanRecorderRef.current;
              const tSec = recSt.startPerfMs > 0 ? Math.max(0, (now - recSt.startPerfMs) / 1000) : 0;
              const nX = pts[1].x * aspect;
              const nY = pts[1].y;
              const headSpeed =
                recSt.prevNoseX !== null && recSt.prevNoseY !== null
                  ? Math.hypot(nX - recSt.prevNoseX, nY - recSt.prevNoseY) / Math.max(0.03, curIpdNorm)
                  : 0;
              recSt.prevNoseX = nX;
              recSt.prevNoseY = nY;
              mm.microTimeline.push({
                tSec: Math.round(tSec * 1000) / 1000,
                stageKey: sk,
                pspi: pspiObj.normalizedPSPI,
                leftSmile: blendMap.mouthSmileLeft ?? 0,
                rightSmile: blendMap.mouthSmileRight ?? 0,
                leftBrow: Math.max(blendMap.browOuterUpLeft ?? 0, blendMap.browInnerUp ?? 0),
                rightBrow: Math.max(blendMap.browOuterUpRight ?? 0, blendMap.browInnerUp ?? 0),
                eyeBlink: 0.5 * ((blendMap.eyeBlinkLeft ?? 0) + (blendMap.eyeBlinkRight ?? 0)),
                browTension: 0.5 * ((blendMap.browDownLeft ?? 0) + (blendMap.browDownRight ?? 0)),
                jawOpen: blendMap.jawOpen ?? 0,
                headSpeed: Math.round(headSpeed * 1000) / 1000,
              });
            }

            // Throttled (>= 200ms) high-resolution native video ROI CIELAB & dryness sampling (<0.25 ms)
            if (
              video &&
              roiPatchCanvasRef.current &&
              now - mm.lastPhysSampleMs >= 200 &&
              mm.physiologySamples.length < 160 &&
              Math.abs(headPose.yaw) <= 20 &&
              (sk === 'stage1_resting' ||
                sk === 'stage3_smile' ||
                sk === 'stage4_brow' ||
                sk === 'stage5_ocular')
            ) {
              mm.lastPhysSampleMs = now;
              const physSample = sampleHighResPhysiologyFromVideo({
                video,
                patchCanvas: roiPatchCanvasRef.current,
                pts,
                aspect,
                stageKey: sk,
                tMs: now,
                luminance: meanLum,
                shadowContrast,
              });
              if (physSample) {
                mm.physiologySamples.push(physSample);
              }
            }

            if (sk === 'stage1_resting') {
              if (mm.vibraStartMs === 0) mm.vibraStartMs = now;
              mm.vibraEndMs = now;
              const iod = Math.hypot(pts[263].x - pts[33].x, pts[263].y - pts[33].y) || 0.1;
              const nose = pts[168];
              if (mm.prevNoseX !== null && mm.prevNoseY !== null) {
                const disp = Math.hypot(nose.x - mm.prevNoseX, nose.y - mm.prevNoseY) / iod;
                mm.vibraMotionSeries.push(disp);
                mm.vibraLumSeries.push(meanLum);
              }
              mm.prevNoseX = nose.x;
              mm.prevNoseY = nose.y;
              mm.scleraLipSamples.push({ scleraBrightness, lipRedRatio });
            }

            if (Math.abs(headPose.yaw) <= 12 && Math.abs(headPose.roll) <= 14) {
              let curIpd =
                Math.hypot((pts[263].x - pts[33].x) * aspect, pts[263].y - pts[33].y) * 0.685;
              if (pts.length >= 478 && pts[468] && pts[473]) {
                const irisSpan = Math.hypot(
                  (pts[473].x - pts[468].x) * aspect,
                  pts[473].y - pts[468].y
                );
                if (irisSpan > 0.02) curIpd = irisSpan * 0.68 + curIpd * 0.32;
              }
              mm.frontalIpdMetric =
                mm.frontalIpdMetric > 0 ? mm.frontalIpdMetric * 0.85 + curIpd * 0.15 : curIpd;
            }

            // Capture frontal jaw alignment + true 25°–55° left/right lateral silhouette depth samples
            const isLateralSilhouetteTurn =
              Math.abs(headPose.yaw) >= 22 && Math.abs(headPose.yaw) <= 56;
            if (sk === 'stage1_resting' || sk === 'stage6_jaw_neck' || isLateralSilhouetteTurn) {
              const jawSample = extractInstantJawSample(
                pts,
                blendMap,
                headPose,
                pspiObj.normalizedPSPI,
                now,
                aspect,
                mm.frontalIpdMetric > 0.025 ? mm.frontalIpdMetric : undefined
              );
              if (jawSample) {
                mm.jawSamples.push(jawSample);
              }
            }

            if (sk === 'stage1_resting' && Math.abs(headPose.yaw) <= 10 && !mm.frontalFrameBase64) {
              const b64Frontal = captureCurrentVideoFrameBase64();
              if (b64Frontal) mm.frontalFrameBase64 = b64Frontal;
            }
            if (
              headPose.yaw >= 25 &&
              headPose.yaw <= 88 &&
              headPose.yaw > mm.leftProfileBestYaw + 3
            ) {
              const b64Left = captureCurrentVideoFrameBase64();
              if (b64Left) {
                mm.leftProfileBestYaw = headPose.yaw;
                mm.leftProfileFrameBase64 = b64Left;
                mm.leftProfileLandmarks = pts.map((p) => ({ x: p.x, y: p.y, z: p.z }));
              }
            }
            if (
              headPose.yaw <= -25 &&
              headPose.yaw >= -88 &&
              Math.abs(headPose.yaw) > mm.rightProfileBestYaw + 3
            ) {
              const b64Right = captureCurrentVideoFrameBase64();
              if (b64Right) {
                mm.rightProfileBestYaw = Math.abs(headPose.yaw);
                mm.rightProfileFrameBase64 = b64Right;
                mm.rightProfileLandmarks = pts.map((p) => ({ x: p.x, y: p.y, z: p.z }));
              }
            }

            if (sk === 'stage6_jaw_neck') {
              if (Math.abs(headPose.yaw) > mm.neckMaxAbsYaw) {
                mm.neckMaxAbsYaw = Math.abs(headPose.yaw);
              }
            }

            if (sk === 'stage7_hands' && lockedHandPts) {
              mm.handFrames21.push({
                tMs: now,
                landmarks: lockedHandPts,
                handedness: lockedHandSide,
              });
              const tip = lockedHandPts[8];
              let tipMotion = 0;
              if (mm.prevHandTipX !== null && mm.prevHandTipY !== null) {
                tipMotion = Math.hypot(tip.x - mm.prevHandTipX, tip.y - mm.prevHandTipY);
              }
              mm.prevHandTipX = tip.x;
              mm.prevHandTipY = tip.y;
              mm.handSamples.push({
                tMs: now,
                leftWristY: lockedHandPts[0].y,
                rightWristY: null,
                tipMotion,
              });
            }

            if (sk === 'stage8_legs') {
              const ny = pts[1].y;
              if (mm.prevStage8NoseY !== null) {
                const jolt = Math.abs(ny - mm.prevStage8NoseY);
                if (jolt > mm.legAxialJoltPeak) mm.legAxialJoltPeak = jolt;
              }
              mm.prevStage8NoseY = ny;
            }

            let stageMetric = pspiObj.rawPSPI;
            switch (sk) {
              case 'stage1_resting':
                // Pick calmest, closed-mouth, eyes-open frontal frame so canonical 3D face is 1:1 authentic!
                stageMetric =
                  20 -
                  (Math.abs(headPose.yaw) +
                    Math.abs(headPose.pitch) +
                    Math.abs(headPose.roll)) *
                    0.18 -
                  (blendMap.jawOpen ?? 0) * 14.0 -
                  aus.AU43 * 6.0;
                break;
              case 'stage2_vocal':
                stageMetric =
                  10 -
                  (Math.abs(headPose.yaw) + Math.abs(headPose.roll)) * 0.1 +
                  (blendMap.jawOpen ?? 0) * 2.0;
                break;
              case 'stage3_smile':
                stageMetric = aus.AU12 * 2.4 + aus.AU06;
                break;
              case 'stage4_brow':
                stageMetric =
                  aus.AU01 * 2.0 +
                  ((blendMap.browOuterUpLeft ?? 0) + (blendMap.browOuterUpRight ?? 0)) * 5.2;
                break;
              case 'stage5_ocular':
                stageMetric = Math.abs(irisData.gazeX) * 6.0;
                break;
              case 'stage6_jaw_neck':
              case 'stage7_hands':
              case 'stage8_legs':
                stageMetric = pspiObj.rawPSPI * 1.6 + aus.AU04 + aus.AU24 * 0.85;
                break;
            }

            if (stageMetric > sState.peakScoreForStage || !sState.bestFrame) {
              sState.peakScoreForStage = stageMetric;
              const stageIdx = sState.protocolStages.indexOf(sk) + 1;
              sState.bestFrame = {
                stage: stageIdx,
                stageKey: sk,
                imageBase64: captureCurrentVideoFrameBase64(),
                frontendAUs: aus,
                headPose,
                stageLandmarks: pts,
                blendshapes: blendMap,
                stagePeakPSPI: pspiObj.normalizedPSPI,
              };
            }
          }

          // P0-1 / P0-2 / P0-3: Stream landmarks, full 52 blendshapes & raw uncompressed ROI stats to C++ engine (~10 Hz)
          const ft = p0FrameTimesRef.current;
          ft.push(now);
          while (ft.length > 32) ft.shift();
          const measuredFps =
            ft.length >= 6 ? ((ft.length - 1) / Math.max(0.05, (ft[ft.length - 1] - ft[0]) / 1000)) : 30;

          const p0Sock = p0WsRef.current;
          if (
            p0Sock &&
            p0Sock.readyState === WebSocket.OPEN &&
            now - p0LastWsSendMsRef.current >= 95
          ) {
            p0LastWsSendMsRef.current = now;
            const isMobileNow = Boolean(mobileReceiverRef.current);
            const driftSt =
              !p0UsingV4L2Ref.current && !isMobileNow
                ? p0DriftTrackerRef.current.update(currentImgData, now)
                : { wbDrift: false, aeDrift: false };
            const rawRois =
              !p0UsingV4L2Ref.current && !isMobileNow
                ? extractRawRegionRgbStats(currentImgData, pts)
                : undefined;
            try {
              p0Sock.send(
                JSON.stringify({
                  type: 'frame',
                  source: isMobileNow
                    ? 'mobile_jpeg'
                    : p0UsingV4L2Ref.current
                    ? 'v4l2_native'
                    : 'browser_webrtc',
                  isMobileJpeg: isMobileNow,
                  captureTsMs: now,
                  actualFps: Number(measuredFps.toFixed(1)),
                  videoAspect: liveVideoAspectRef.current || 16 / 9,
                  yawHint: headPose.yaw,
                  pitchHint: headPose.pitch,
                  rollHint: headPose.roll,
                  blendshapes: blendMap,
                  landmarks: pts.map((p) => ({
                    x: Math.round(p.x * 10000) / 10000,
                    y: Math.round(p.y * 10000) / 10000,
                    z: Math.round(p.z * 10000) / 10000,
                  })),
                  cameraControl: {
                    ...p0BrowserLockRef.current,
                    wbDrift: driftSt.wbDrift,
                    aeDrift: driftSt.aeDrift,
                  },
                  ...(rawRois && rawRois.length > 0 ? { rawRegionStats: rawRois } : {}),
                })
              );
            } catch {}
          }

          // Static camera preview: NEVER auto-zoom, auto-pan, or auto-follow the face.
          if (now - lastUiSyncMs >= 220) {
            lastUiSyncMs = now;
            // P0-1: Browser PSPI & rolling-green BPM act strictly as OFFLINE FALLBACK when C++ engine is unreachable!
            if (!p0EngineConnectedRef.current) {
              setLivePSPI(pspiObj.normalizedPSPI);
            }
            setLiveBlinkCount(blinkTrackerRef.current.scanBlinkCount);
            setHandLockedInBox(handBoxPresentRef.current.locked);

            if (!p0EngineConnectedRef.current) {
              const stillFrontal =
                lightingOk &&
                Math.abs(unifiedYaw) <= 18 &&
                Math.abs(unifiedPitch) <= 18 &&
                Math.abs(unifiedRoll) <= 16;
              if (!stillFrontal) {
                rollingGreenVals.length = 0;
                setLiveHeartBpm(null);
                setLiveBpmStatus(!lightingOk ? 'low_signal' : 'moving');
              } else if (rollingGreenVals.length >= 60) {
                let zc = 0;
                const meanG =
                  rollingGreenVals.reduce((a, x) => a + x.g, 0) / rollingGreenVals.length;
                let varG = 0;
                for (let i = 0; i < rollingGreenVals.length; i++) {
                  const d = rollingGreenVals[i].g - meanG;
                  varG += d * d;
                }
                const stdG = Math.sqrt(varG / rollingGreenVals.length);
                for (let i = 1; i < rollingGreenVals.length; i++) {
                  if ((rollingGreenVals[i - 1].g - meanG) * (rollingGreenVals[i].g - meanG) < 0) {
                    zc++;
                  }
                }
                const spanSec =
                  (rollingGreenVals[rollingGreenVals.length - 1].t - rollingGreenVals[0].t) / 1000;
                const rawBpm = spanSec >= 3.5 ? Math.round(((zc * 0.5) / spanSec) * 60) : 0;
                if (stdG > 0.15 && rawBpm >= 48 && rawBpm <= 165) {
                  setLiveHeartBpm((prev) => (prev === null ? rawBpm : Math.round(prev * 0.8 + rawBpm * 0.2)));
                  setLiveBpmStatus('ok');
                } else {
                  setLiveHeartBpm(null);
                  setLiveBpmStatus('low_signal');
                }
              } else {
                setLiveHeartBpm(null);
                setLiveBpmStatus('low_signal');
              }
            } else if (Math.abs(unifiedYaw) > 22 || !lightingOk) {
              setLiveHeartBpm(null);
              setLiveBpmStatus(Math.abs(unifiedYaw) > 22 ? 'moving' : 'low_signal');
            }

            const distanceOk = guideStatus.inDistance;
            const alignmentOk =
              guideStatus.inCenter &&
              Math.abs(unifiedYaw) <= 17 &&
              Math.abs(unifiedPitch) <= 17 &&
              Math.abs(unifiedRoll) <= 15;
            setGuideHintKind(guideStatus.hintKind);

            setCalibration((prev) => ({
              ...prev,
              faceDetected: true,
              lightingOk,
              dimLighting,
              harshShadow,
              shadowContrast,
              lightingDiffPct: diffPct,
              meanLuminance: meanLum,
              leftLuminance: leftLum,
              rightLuminance: rightLum,
              alignmentOk,
              yaw: unifiedYaw,
              pitch: unifiedPitch,
              roll: unifiedRoll,
              distanceOk,
              faceHeightRatio,
            }));
            latestMeanLumRef.current = meanLum;
          }
        } else {
          if (now - facePresentRef.current.lastSeenMs > 200) {
            facePresentRef.current.detected = false;
          }
          if (now - lastUiSyncMs >= 140) {
            lastUiSyncMs = now;
            setHandLockedInBox(handBoxPresentRef.current.locked);
            setLiveHeartBpm(null);
            setLiveBpmStatus('low_signal');
            setGuideHintKind('ok');
            setCalibration((prev) => ({
              ...prev,
              faceDetected: false,
              lightingOk: false,
              alignmentOk: false,
              distanceOk: false,
            }));
          }
        }
      }

      rafRef.current = requestAnimationFrame(tick);
    };

    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      if (rvfcId && vidForRvfc && typeof vidForRvfc.cancelVideoFrameCallback === 'function') {
        try {
          vidForRvfc.cancelVideoFrameCallback(rvfcId);
        } catch {}
      }
      disposeStep7HandLandmarker();
    };
  }, [
    cameraReady,
    captureCurrentVideoFrameBase64,
    liveBlendshapesRef,
    liveHandLandmarksRef,
    liveHandednessRef,
    liveLandmarksRef,
    liveLightingLumRef,
    liveUnifiedPoseRef,
    liveVideoAspectRef,
    protocolId,
    theme,
  ]);

  const startAutonomousProtocol = useCallback(() => {
    onScanStarted();

    const stagesToRun = PROTOCOL_STAGE_SEQUENCES[protocolId];
    const totalDurMs = stagesToRun.reduce(
      (acc, sk) => acc + TRANSLATIONS[langRef.current].stages[sk].durationSec * 1000,
      0
    );

    blinkTrackerRef.current.scanBlinkCount = 0;
    setLiveBlinkCount(0);
    setIsAutoPaused(false);
    setHandLockedInBox(false);
    setLiveVocalState({ rmsLevel: 0, pitchHz: 0, voiced: false, micSkipped: false });

    multiModalRef.current = {
      vibraStartMs: 0,
      vibraEndMs: 0,
      prevNoseX: null,
      prevNoseY: null,
      vibraMotionSeries: [],
      vibraLumSeries: [],
      rppgRgbSamples: [],
      scleraLipSamples: [],
      lastPhysSampleMs: 0,
      physiologySamples: [],
      eyelidSeries: [],
      headTremorSeries: [],
      ocularSamples: [],
      neckMaxAbsYaw: 0,
      frontalIpdMetric: 0,
      jawSamples: [],
      vocalMetrics: createDefaultVocalMetrics(
        stagesToRun.includes('stage2_vocal') ? 'none' : 'quick_protocol'
      ),
      scanAgeSamples: [...rollingAgeSamplesRef.current],
      prevHandTipX: null,
      prevHandTipY: null,
      handSamples: [],
      handFrames21: [],
      prevStage8NoseY: null,
      legAxialJoltPeak: 0,
      stagePeakPSPIMap: {},
      microTimeline: [],
      frontalFrameBase64: null,
      leftProfileFrameBase64: null,
      leftProfileLandmarks: null,
      leftProfileBestYaw: 0,
      rightProfileFrameBase64: null,
      rightProfileLandmarks: null,
      rightProfileBestYaw: 0,
    };

    // Start silent background video recorder for integrated Farneback Optical-Flow + Micro-Signal analysis
    if (scanRecorderRef.current.recorder && scanRecorderRef.current.recorder.state !== 'inactive') {
      try {
        scanRecorderRef.current.recorder.stop();
      } catch {}
    }
    scanRecorderRef.current = {
      recorder: null,
      chunks: [],
      startPerfMs: performance.now(),
      stageTimings: [],
      activeStageStartSec: null,
      prevNoseX: null,
      prevNoseY: null,
    };
    try {
      const liveStream = videoRef.current?.srcObject;
      if (
        typeof MediaRecorder !== 'undefined' &&
        liveStream &&
        liveStream instanceof MediaStream &&
        liveStream.getVideoTracks().length > 0
      ) {
        const mimeChoices = ['video/webm;codecs=vp8', 'video/webm;codecs=vp9', 'video/webm'];
        const chosenMime = mimeChoices.find((m) => MediaRecorder.isTypeSupported(m));
        const mr = chosenMime
          ? new MediaRecorder(liveStream, { mimeType: chosenMime, videoBitsPerSecond: 650000 })
          : new MediaRecorder(liveStream, { videoBitsPerSecond: 650000 });
        mr.ondataavailable = (ev) => {
          if (ev.data && ev.data.size > 0) {
            scanRecorderRef.current.chunks.push(ev.data);
          }
        };
        mr.start(400);
        scanRecorderRef.current.recorder = mr;
      }
    } catch {
      // Fallback cleanly to 30 FPS MediaPipe micro-kinematic timeline if MediaRecorder unsupported
    }

    scanStateRef.current = {
      active: true,
      protocolStages: stagesToRun,
      stageKey: stagesToRun[0],
      subPhase: 'capture',
      peakScoreForStage: -1,
      bestFrame: null,
      collectedStages: [],
    };
    scanRecorderRef.current.activeStageStartSec = 0;

    let currentIdx = 0;
    let stepOnScreenMs = 0;
    let poseHoldMs = 0;
    let successFlashRemainingMs = 0;
    let pendingCommitOnFlash = true;
    let spokePauseAlert = false;
    scanControlActionRef.current = null;
    manualPausedRef.current = false;

    const enterStage = (idx: number) => {
      const sk = stagesToRun[idx];
      stepOnScreenMs = 0;
      poseHoldMs = 0;
      successFlashRemainingMs = 0;
      scanStateRef.current.stageKey = sk;
      scanStateRef.current.subPhase = 'capture';
      scanStateRef.current.peakScoreForStage = -1;
      scanStateRef.current.bestFrame = null;
      scanRecorderRef.current.activeStageStartSec = Number(
        Math.max(0, (performance.now() - scanRecorderRef.current.startPerfMs) / 1000).toFixed(3)
      );

      if (sk === 'stage2_vocal') {
        stopGuidedSpeech();
        const session = new VocalBiomarkerSession();
        vocalSessionRef.current = session;
        session.start().then((ok) => {
          if (!ok) {
            setLiveVocalState({ rmsLevel: 0, pitchHz: 0, voiced: false, micSkipped: true });
          }
        });
      }

      setActiveStageIdx(idx);
      setStageSubPhase('capture');
      setStageTotalSec(GUIDED_POSE_HOLD_SEC);
      setStageRemainingSec(GUIDED_POSE_HOLD_SEC);
      setStageHoldPct(0);
      setStageSuccessFlash(false);
      setOverallProgressPct(Math.round((idx / stagesToRun.length) * 100));
      onStageChangeRef.current?.(sk);
      speakInstruction(getShortScanPrompt(sk, langRef.current));
    };

    setIsManualPaused(false);
    enterStage(0);

    if (timerRef.current) window.clearInterval(timerRef.current);

    const finalizeAndFinishScan = () => {
      if (timerRef.current) window.clearInterval(timerRef.current);
      timerRef.current = null;
      scanStateRef.current.active = false;
      setStageSuccessFlash(false);
      setOverallProgressPct(100);
      onStageChangeRef.current?.(null);

      const allStages = scanStateRef.current.collectedStages;
      const restingFramePts =
        allStages.find((s) => s.stageKey === 'stage1_resting')?.stageLandmarks || [];
      const rawCanonicalPts =
        restingFramePts.length >= 468
          ? restingFramePts
          : latestFrameTelemetryRef.current.landmarks.length >= 468
          ? latestFrameTelemetryRef.current.landmarks
          : allStages[0]?.stageLandmarks || [];
      const capturedAspect = liveVideoAspectRef.current || 16 / 9;
      const finalPts = canonicalize3DFaceLandmarks(rawCanonicalPts, capturedAspect);
      const mm = multiModalRef.current;
      const vibraDurSec = Math.max(1.0, (mm.vibraEndMs - mm.vibraStartMs) / 1000);
      const vibraFs = clamp(mm.vibraMotionSeries.length / vibraDurSec, 10, 60);
      const totalScanSec = Math.max(4, totalDurMs / 1000);
      const blinkRatePerMin = Math.round(
        (blinkTrackerRef.current.scanBlinkCount / totalScanSec) * 60
      );

      const fallbackAgeSample: FrameAgeVitalitySample | null = liveAgeRange
        ? {
            rawAge: (liveAgeRange[0] + liveAgeRange[1]) * 0.5,
            vitalityScore: liveVitalityScore ?? 88,
            skinSmoothnessPct: 91,
            neotenyScore: 90,
          }
        : null;

      const executedStageKeys = allStages.map((s) => s.stageKey);
      const hasRealHandCaptured =
        executedStageKeys.includes('stage7_hands') && mm.handFrames21.length >= 3;
      const executedModules = deriveExecutedModules(
        protocolId,
        executedStageKeys,
        hasRealHandCaptured
      );

      const stageTimingsSnapshot = [...scanRecorderRef.current.stageTimings];
      const microTimelineSnapshot = [...mm.microTimeline];
      const payloadBase: RawMultiModalCapture = {
        protocolId,
        executedModules,
        stages: allStages,
        finalLandmarks: finalPts,
        videoAspect: liveVideoAspectRef.current || 16 / 9,
        blinkRatePerMin,
        vibraSampleRateHz: Number(vibraFs.toFixed(1)),
        vibraMotionSeries: executedModules.vitalsStress ? mm.vibraMotionSeries : [],
        vibraLumSeries: executedModules.vitalsStress ? mm.vibraLumSeries : [],
        rppgRgbSamples: executedModules.vitalsStress ? mm.rppgRgbSamples : [],
        scleraLipSamples: executedModules.vitalsStress ? mm.scleraLipSamples : [],
        physiologySamples: mm.physiologySamples,
        eyelidSeries:
          executedModules.eyesPupils || executedModules.faceSymmetry ? mm.eyelidSeries : [],
        headTremorSeries: mm.headTremorSeries,
        baselinePhysiology: null,
        ocularSamples: executedModules.eyesPupils ? mm.ocularSamples : [],
        neckMaxAbsYaw: executedModules.jawTmj ? mm.neckMaxAbsYaw || 24 : 0,
        jawSamples: executedModules.jawTmj ? mm.jawSamples : [],
        vocalMetrics: mm.vocalMetrics,
        bioAgeSamples:
          mm.scanAgeSamples.length > 0
            ? mm.scanAgeSamples
            : fallbackAgeSample
            ? [fallbackAgeSample]
            : [],
        handSamples: executedModules.handTremor ? mm.handSamples : [],
        handFrames21: executedModules.handTremor ? mm.handFrames21 : [],
        legAxialJoltPeak: executedModules.lowerLimbPain ? mm.legAxialJoltPeak : 0,
        stagePeakPSPIMap: mm.stagePeakPSPIMap,
        scanStageTimings: stageTimingsSnapshot,
        frontendMicroTimeline: microTimelineSnapshot,
        frontalFrameBase64: mm.frontalFrameBase64 || allStages[0]?.imageBase64 || null,
        leftProfileFrameBase64: mm.leftProfileFrameBase64,
        leftProfileLandmarks: mm.leftProfileLandmarks ?? undefined,
        rightProfileFrameBase64: mm.rightProfileFrameBase64,
        rightProfileLandmarks: mm.rightProfileLandmarks ?? undefined,
      };

      void stopBackgroundScanRecorder().then((scanVideoBlob) => {
        onScanCaptured({
          ...payloadBase,
          scanVideoBlob,
        });
      });
    };

    const advanceStageNow = (commitFrame: boolean) => {
      const stKey = stagesToRun[currentIdx];
      if (stKey === 'stage2_vocal' && vocalSessionRef.current) {
        multiModalRef.current.vocalMetrics = vocalSessionRef.current.finish();
        vocalSessionRef.current = null;
      }
      if (scanRecorderRef.current.activeStageStartSec !== null) {
        const endSec = Number(
          Math.max(
            scanRecorderRef.current.activeStageStartSec + 0.1,
            (performance.now() - scanRecorderRef.current.startPerfMs) / 1000
          ).toFixed(3)
        );
        scanRecorderRef.current.stageTimings.push({
          stageKey: stKey,
          startSec: scanRecorderRef.current.activeStageStartSec,
          endSec,
        });
        scanRecorderRef.current.activeStageStartSec = null;
      }
      if (commitFrame) {
        let lockedFrame = scanStateRef.current.bestFrame;
        if (!lockedFrame) {
          const snap = latestFrameTelemetryRef.current;
          lockedFrame = {
            stage: currentIdx + 1,
            stageKey: stKey,
            imageBase64: captureCurrentVideoFrameBase64(),
            frontendAUs: snap.aus,
            headPose: snap.headPose,
            stageLandmarks: snap.landmarks,
            blendshapes: snap.blendshapes,
            stagePeakPSPI: snap.pspi,
          };
        }
        scanStateRef.current.collectedStages.push(lockedFrame);
      }

      currentIdx += 1;
      if (currentIdx < stagesToRun.length) {
        enterStage(currentIdx);
      } else {
        finalizeAndFinishScan();
      }
    };

    timerRef.current = window.setInterval(() => {
      const stKey = stagesToRun[currentIdx];
      const action = scanControlActionRef.current;
      if (action) {
        scanControlActionRef.current = null;
        if (action === 'cancel') {
          if (timerRef.current) window.clearInterval(timerRef.current);
          timerRef.current = null;
          scanStateRef.current.active = false;
          stopGuidedSpeech();
          vocalSessionRef.current?.stopCleanup();
          vocalSessionRef.current = null;
          void stopBackgroundScanRecorder();
          setIsAutoPaused(false);
          setIsManualPaused(false);
          setStageSuccessFlash(false);
          setStageHoldPct(0);
          onStageChangeRef.current?.(null);
          onResetScan();
          return;
        }
        if (action === 'retry') {
          if (stKey === 'stage2_vocal' && vocalSessionRef.current) {
            vocalSessionRef.current.stopCleanup();
            vocalSessionRef.current = null;
          }
          enterStage(currentIdx);
          return;
        }
        if (action === 'skip') {
          advanceStageNow(false);
          return;
        }
        if (action === 'next') {
          advanceStageNow(true);
          return;
        }
      }

      if (successFlashRemainingMs > 0) {
        successFlashRemainingMs -= TICK_INTERVAL_MS;
        if (successFlashRemainingMs <= 0) {
          advanceStageNow(pendingCommitOnFlash);
        }
        return;
      }

      if (manualPausedRef.current) {
        return;
      }

      const faceVisible = facePresentRef.current.detected || forceOverrideRef.current;
      const snap = latestFrameTelemetryRef.current;
      const nowPerf = performance.now();
      const nose = snap.landmarks[1] ?? { x: 0.5, y: 0.5, z: 0 };
      const dtS = Math.max(0.05, (nowPerf - (prevGuidedNoseRef.current.tMs || nowPerf - 100)) / 1000);
      const noseSpeed = Math.hypot(nose.x - prevGuidedNoseRef.current.x, nose.y - prevGuidedNoseRef.current.y) / dtS;
      prevGuidedNoseRef.current = { x: nose.x, y: nose.y, tMs: nowPerf };
      const stillOk = noseSpeed < 0.24;

      setLiveCheckChips(
        evaluateLiveCheckChips({
          faceDetected: faceVisible,
          landmarks: snap.landmarks,
          lightingOk: lightingValidRef.current,
          meanLuminance: latestMeanLumRef.current,
          isStill: stillOk,
          allowHeadTurn: stKey === 'stage6_jaw_neck' || stKey === 'stage5_ocular',
        })
      );

      if (!faceVisible) {
        setIsAutoPaused(true);
        if (!spokePauseAlert) {
          spokePauseAlert = true;
          speakInstruction(TRANSLATIONS[langRef.current].calibration.autoPauseBanner);
        }
        return;
      }

      if (spokePauseAlert) spokePauseAlert = false;
      setIsAutoPaused(false);

      stepOnScreenMs += TICK_INTERVAL_MS;

      const condSatisfied =
        forceOverrideRef.current ||
        isHealthScanStageSatisfied({
          stageKey: stKey,
          yaw: snap.headPose.yaw,
          pitch: snap.headPose.pitch,
          bs: snap.blendshapes,
          handLocked: handBoxPresentRef.current.locked,
          irisGazeAbsX: latestIrisGazeAbsXRef.current,
          stillOk,
        });

      const targetHoldMs = stKey === 'stage1_resting' ? 2500 : GUIDED_POSE_HOLD_SEC * 1000;
      if (condSatisfied) {
        poseHoldMs = Math.min(targetHoldMs, poseHoldMs + TICK_INTERVAL_MS);
      } else {
        poseHoldMs = Math.max(0, poseHoldMs - TICK_INTERVAL_MS * 0.4);
      }

      const holdPct = Math.min(100, Math.round((poseHoldMs / targetHoldMs) * 100));
      setStageHoldPct(holdPct);
      setStageRemainingSec(Number(Math.max(0, (targetHoldMs - poseHoldMs) / 1000).toFixed(1)));
      setOverallProgressPct(
        Math.min(99, Math.round(((currentIdx + poseHoldMs / targetHoldMs) / stagesToRun.length) * 100))
      );

      // Advance ONLY when condition is held >= 1.0 s (2.5 s for resting) AND instruction stayed on screen >= 2.5 s!
      if (poseHoldMs >= targetHoldMs && stepOnScreenMs >= GUIDED_MIN_ONSCREEN_SEC * 1000) {
        setStageSuccessFlash(true);
        setStageHoldPct(100);
        pendingCommitOnFlash = true;
        successFlashRemainingMs = prefersReducedMotion() ? 250 : GUIDED_SUCCESS_FLASH_MS;
      }
    }, TICK_INTERVAL_MS);
  }, [
    captureCurrentVideoFrameBase64,
    liveAgeRange,
    liveVideoAspectRef,
    liveVitalityScore,
    onResetScan,
    onScanCaptured,
    onScanStarted,
    protocolId,
    speakInstruction,
    stopBackgroundScanRecorder,
  ]);

  // Synthetic 8-Stage Demo Scan (calibrated to 18–20 yosh youthful default!)
  const runSimulatedDemoScan = useCallback(() => {
    onScanStarted();
    const stagesToRun = PROTOCOL_STAGE_SEQUENCES[protocolId];
    const aspect = 16 / 9;
    liveVideoAspectRef.current = aspect;

    const hasLiveFacePts = latestFrameTelemetryRef.current.landmarks.length >= 468;
    const syntheticPts: Point3D[] = hasLiveFacePts
      ? latestFrameTelemetryRef.current.landmarks.map((p) => ({ x: p.x, y: p.y, z: p.z }))
      : Array.from({ length: 478 }, (_, idx) => {
          const tNorm = idx / 477;
          const angle = (idx * 2.399963) % (Math.PI * 2);
          const r = Math.sqrt(tNorm) * 0.22;
          const ux = (Math.cos(angle) * r * 0.78) / aspect;
          const uy = Math.sin(angle) * r * 1.05;
          const noseBump = Math.exp(-((ux * aspect) ** 2 + (uy + 0.01) ** 2) / 0.0025) * 0.045;
          const z = -(Math.cos(clamp(r / 0.24, 0, 1) * 1.35) * 0.075 + noseBump);
          return { x: 0.5 + ux, y: 0.5 + uy, z };
        });
    if (!hasLiveFacePts) {
      syntheticPts[10] = { x: 0.5, y: 0.27, z: -0.05 };
      syntheticPts[9] = { x: 0.5, y: 0.36, z: -0.075 };
      syntheticPts[168] = { x: 0.5, y: 0.39, z: -0.082 };
      syntheticPts[1] = { x: 0.5, y: 0.52, z: -0.118 };
      syntheticPts[2] = { x: 0.5, y: 0.555, z: -0.092 };
      syntheticPts[0] = { x: 0.5, y: 0.598, z: -0.088 };
      syntheticPts[13] = { x: 0.5, y: 0.616, z: -0.084 };
      syntheticPts[14] = { x: 0.5, y: 0.622, z: -0.084 };
      syntheticPts[17] = { x: 0.5, y: 0.642, z: -0.082 };
      syntheticPts[152] = { x: 0.504, y: 0.74, z: -0.048 };
      syntheticPts[234] = { x: 0.5 - 0.16 / aspect, y: 0.47, z: 0.01 };
      syntheticPts[454] = { x: 0.5 + 0.16 / aspect, y: 0.47, z: 0.01 };
      syntheticPts[172] = { x: 0.5 - 0.125 / aspect, y: 0.65, z: -0.02 };
      syntheticPts[397] = { x: 0.5 + 0.132 / aspect, y: 0.655, z: -0.02 };
      syntheticPts[33] = { x: 0.5 - 0.095 / aspect, y: 0.41, z: -0.058 };
      syntheticPts[133] = { x: 0.5 - 0.038 / aspect, y: 0.41, z: -0.056 };
      syntheticPts[362] = { x: 0.5 + 0.038 / aspect, y: 0.41, z: -0.056 };
      syntheticPts[263] = { x: 0.5 + 0.095 / aspect, y: 0.41, z: -0.058 };
      syntheticPts[61] = { x: 0.5 - 0.068 / aspect, y: 0.616, z: -0.072 };
      syntheticPts[291] = { x: 0.5 + 0.068 / aspect, y: 0.618, z: -0.072 };
      syntheticPts[50] = { x: 0.5 - 0.085 / aspect, y: 0.52, z: -0.066 };
      syntheticPts[280] = { x: 0.5 + 0.085 / aspect, y: 0.52, z: -0.066 };
      syntheticPts[468] = { x: 0.5 - 0.066 / aspect, y: 0.41, z: -0.064 };
      syntheticPts[473] = { x: 0.5 + 0.066 / aspect, y: 0.41, z: -0.064 };
    }

    liveLandmarksRef.current = syntheticPts;

    const baseHand = createCanonicalHandLandmarks();
    if (liveHandLandmarksRef) {
      liveHandLandmarksRef.current = baseHand;
    }

    const demoHandFrames21: HandFrameSample[] = Array.from({ length: 135 }, (_, fIdx) => {
      const tSec = fIdx / 30;
      const pts21 = baseHand.map((pt, jIdx) => {
        const isIdxOrMid = jIdx >= 6 && jIdx <= 12;
        const amp = isIdxOrMid ? 0.0025 : jIdx > 0 ? 0.0009 : 0.0003;
        const osc = amp * Math.sin(2 * Math.PI * 7.4 * tSec + jIdx * 0.4);
        return { x: pt.x + osc, y: pt.y + osc * 0.7, z: pt.z };
      });
      return { tMs: fIdx * 33.33, landmarks: pts21, handedness: 'Right' };
    });

    const c = document.createElement('canvas');
    c.width = 160;
    c.height = 90;
    const ctx = c.getContext('2d');
    if (ctx) {
      ctx.fillStyle = '#d6b19d';
      ctx.fillRect(0, 0, 160, 90);
    }
    const base64 = c.toDataURL('image/jpeg', 0.8);

    const baseAUs: ActionUnits = {
      AU01: 0.6,
      AU04: 0.9,
      AU06: 0.7,
      AU07: 0.8,
      AU09: 0.4,
      AU10: 0.4,
      AU12: 0.5,
      AU24: 0.85,
      AU43: 0.18,
    };

    const demoStages: StageKeyframePayload[] = stagesToRun.map((sk, idx) => ({
      stage: idx + 1,
      stageKey: sk,
      imageBase64: base64,
      frontendAUs: baseAUs,
      headPose: { yaw: sk === 'stage6_jaw_neck' ? 26 : 1.1, pitch: -0.6, roll: 0.7 },
      stageLandmarks: syntheticPts,
      blendshapes: {
        mouthSmileLeft: 0.68,
        mouthSmileRight: 0.69,
        browOuterUpLeft: 0.63,
        browOuterUpRight: 0.64,
        browDownLeft: 0.18,
        browDownRight: 0.18,
        mouthPressLeft: 0.28,
        mouthPressRight: 0.32,
      },
      stagePeakPSPI: calculatePSPI(baseAUs).normalizedPSPI,
    }));

    const demoJawSamples: JawFrameSample[] = Array.from({ length: 24 }, (_, k) => ({
      tMs: k * 80,
      chinDeviationMm: 2.9,
      chinDeviationPct: 4.6,
      signedShiftPct: 4.6,
      gonialDiffPct: 5.4,
      lipCantDeg: 1.8,
      clenchActivation: 0.42,
      yawDeg: (k - 12) * 1.2,
      pspi: 1.9,
      sagittalChinMm: 0.6,
      sagittalChinPct: 1.0,
      upperLipDepthRatio: 0.24,
      lowerLipDepthRatio: 0.19,
      pogonionDepthRatio: 0.02,
      eyeSocketDepthRatio: -0.045,
      jawVerticalHeightRatio: 0.98,
      lipFullnessRatio: 0.25,
    }));

    const vibraSeries = Array.from(
      { length: 120 },
      (_, i) =>
        0.0032 * Math.sin((2 * Math.PI * 2.4 * i) / 30) +
        0.0014 * Math.sin((2 * Math.PI * 6.4 * i) / 30)
    );
    const rppgSamples = Array.from({ length: 120 }, (_, i) => ({
      tMs: i * 33.3,
      r: 148 + 0.8 * Math.sin((2 * Math.PI * 1.23 * i) / 30),
      g: 118 + 1.9 * Math.sin((2 * Math.PI * 1.23 * i) / 30),
      b: 102 + 0.5 * Math.sin((2 * Math.PI * 1.23 * i) / 30),
    }));
    const ocularSamples: RawMultiModalCapture['ocularSamples'] = Array.from(
      { length: 40 },
      (_, i) => ({
        tMs: i * 75,
        stageKey: i < 20 ? 'stage1_resting' : 'stage5_ocular',
        gazeX: i >= 20 ? Math.sin(((i - 20) / 20) * Math.PI * 2) * 0.52 : 0.02,
        leftPupilRatio: 0.38,
        rightPupilRatio: 0.378,
      })
    );

    const demoExecutedModules = deriveExecutedModules(
      protocolId,
      stagesToRun,
      stagesToRun.includes('stage7_hands')
    );

    const calibratedDemoPts = calibrateMultiView3DFaceMesh(
      canonicalize3DFaceLandmarks(syntheticPts, aspect),
      demoExecutedModules.jawTmj ? demoJawSamples : [],
      aspect
    );

    const demoStagePeakMap: Partial<Record<StageKey, number>> = { stage1_resting: 1.4 };
    if (demoExecutedModules.jawTmj) demoStagePeakMap.stage6_jaw_neck = 2.1;
    if (demoExecutedModules.handTremor) demoStagePeakMap.stage7_hands = 1.6;
    if (demoExecutedModules.lowerLimbPain) demoStagePeakMap.stage8_legs = 1.7;

    setTimeout(() => {
      onScanCaptured({
        protocolId,
        executedModules: demoExecutedModules,
        stages: demoStages,
        finalLandmarks: calibratedDemoPts,
        videoAspect: aspect,
        blinkRatePerMin: 16,
        vibraSampleRateHz: 30,
        vibraMotionSeries: demoExecutedModules.vitalsStress ? vibraSeries : [],
        vibraLumSeries: demoExecutedModules.vitalsStress
          ? Array.from({ length: 120 }, () => 124)
          : [],
        rppgRgbSamples: demoExecutedModules.vitalsStress ? rppgSamples : [],
        scleraLipSamples: demoExecutedModules.vitalsStress
          ? Array.from({ length: 30 }, () => ({
              scleraBrightness: 156,
              lipRedRatio: 1.34,
            }))
          : [],
        eyelidSeries:
          demoExecutedModules.eyesPupils || demoExecutedModules.faceSymmetry
            ? Array.from({ length: 48 }, (_, i) => ({
                tMs: i * 33.3,
                stageKey: i < 24 ? 'stage1_resting' : 'stage5_ocular',
                rightFissureMm: i === 14 ? 1.8 : 9.8,
                leftFissureMm: i === 14 ? 1.9 : 9.7,
                rightOpenRatio: i === 14 ? 0.16 : 0.96,
                leftOpenRatio: i === 14 ? 0.17 : 0.95,
                ipdPx: 142,
                gazeDegX: Math.sin(i * 0.25) * 4,
                gazeDegY: 0.4,
                irisDiamLeftPx: 15.2,
                irisDiamRightPx: 15.0,
              }))
            : [],
        headTremorSeries: Array.from({ length: 48 }, (_, i) => ({
          tMs: i * 33.3,
          stageKey: 'stage1_resting',
          noseNormX: 0.5 + 0.002 * Math.sin((2 * Math.PI * 1.8 * i) / 30),
          noseNormY: 0.5 + 0.001 * Math.cos((2 * Math.PI * 1.8 * i) / 30),
          glabNormX: 0.5,
          glabNormY: 0.36,
        })),
        baselinePhysiology: null,
        ocularSamples: demoExecutedModules.eyesPupils ? ocularSamples : [],
        neckMaxAbsYaw: demoExecutedModules.jawTmj ? 30 : 0,
        jawSamples: demoExecutedModules.jawTmj ? demoJawSamples : [],
        vocalMetrics: createSimulatedVocalMetrics(),
        bioAgeSamples: [
          { rawAge: 18.0, vitalityScore: 93, skinSmoothnessPct: 95, neotenyScore: 94, isCnnSample: true },
          { rawAge: 18.2, vitalityScore: 92, skinSmoothnessPct: 94, neotenyScore: 93, isCnnSample: true },
          { rawAge: 18.1, vitalityScore: 93, skinSmoothnessPct: 95, neotenyScore: 94, isCnnSample: true },
        ],
        handSamples: demoExecutedModules.handTremor
          ? demoHandFrames21.map((f) => ({
              tMs: f.tMs,
              leftWristY: 0.54,
              rightWristY: 0.54,
              tipMotion: 0.0038,
            }))
          : [],
        handFrames21: demoExecutedModules.handTremor ? demoHandFrames21 : [],
        legAxialJoltPeak: demoExecutedModules.lowerLimbPain ? 0.008 : 0,
        stagePeakPSPIMap: demoStagePeakMap,
        scanStageTimings: stagesToRun.map((sk, idx) => ({
          stageKey: sk,
          startSec: idx * 3.0,
          endSec: (idx + 1) * 3.0,
        })),
        frontendMicroTimeline: stagesToRun.flatMap((sk, idx) =>
          Array.from({ length: 24 }, (_, k) => {
            const tSec = Number((idx * 3.0 + k * 0.125).toFixed(3));
            const isSmile = sk === 'stage3_smile';
            const isJawPainPulse = sk === 'stage6_jaw_neck' && k >= 10 && k <= 12;
            return {
              tSec,
              stageKey: sk,
              pspi: isJawPainPulse ? 2.55 : 1.15,
              leftSmile: isSmile && k >= 6 ? Math.min(0.85, (k - 5) * 0.12) : 0.04,
              rightSmile: isSmile && k >= 6 ? Math.min(0.84, (k - 5) * 0.118) : 0.04,
              leftBrow: sk === 'stage4_brow' && k >= 5 ? 0.65 : 0.05,
              rightBrow: sk === 'stage4_brow' && k >= 5 ? 0.64 : 0.05,
              eyeBlink: k === 12 ? 0.85 : 0.05,
              browTension: isJawPainPulse ? 0.55 : 0.08,
              jawOpen: sk === 'stage6_jaw_neck' && k >= 7 && k <= 16 ? 0.52 : 0.04,
              headSpeed: sk === 'stage6_jaw_neck' ? 0.09 : 0.02,
            };
          })
        ),
      });
    }, 850);
  }, [
    liveHandLandmarksRef,
    liveLandmarksRef,
    liveVideoAspectRef,
    onScanCaptured,
    onScanStarted,
    protocolId,
  ]);

  const allGatesGreen =
    calibration.faceDetected &&
    calibration.lightingOk &&
    calibration.alignmentOk &&
    calibration.distanceOk;

  const canStartScan =
    (allGatesGreen || calibration.forceOverride) &&
    scanPhase !== 'scanning' &&
    scanPhase !== 'analyzing';

  let preScanHint: string | null = null;
  if (scanPhase === 'idle') {
    if (!calibration.faceDetected) {
      preScanHint = cameraError || t.calibration.noFaceAlert;
    } else if (!calibration.lightingOk) {
      preScanHint = t.calibration.lightingAlert;
    } else if (!calibration.alignmentOk) {
      preScanHint = t.calibration.alignmentAlert;
    } else if (!calibration.distanceOk) {
      preScanHint =
        calibration.faceHeightRatio > 0.68
          ? t.calibration.distanceCloseAlert
          : t.calibration.distanceFarAlert;
    }
  }

  const currentStageKey =
    activeStages[Math.min(activeStageIdx, activeStages.length - 1)] || activeStages[0];
  const currentStageMeta = t.stages[currentStageKey];
  const StageIcon = getStageIcon(currentStageKey);

  const showStage7HandBox = false;
  const showStage2VocalMeter = false;

  const ringRadius = 22;
  const ringCircumference = 2 * Math.PI * ringRadius;
  const stageFraction =
    stageTotalSec > 0 ? clamp(stageRemainingSec / stageTotalSec, 0, 1) : 0;
  const ringDashOffset = ringCircumference * (1 - stageFraction);

  const isHeadStillAndLit =
    calibration.faceDetected &&
    calibration.lightingOk &&
    Math.abs(calibration.yaw) <= 22 &&
    Math.abs(calibration.pitch) <= 20;
  const formattedAgeRange =
    liveAgeRange && isHeadStillAndLit
      ? formatAgeRangeWithUnit(liveAgeRange[0], liveAgeRange[1], lang)
      : '—';
  const lowSignalTag =
    lang === 'uz' ? 'past signal' : lang === 'ru' ? 'слабый сигнал' : 'low signal';
  const movingTag =
    lang === 'uz' ? 'harakat' : lang === 'ru' ? 'движение' : 'moving';

  return (
    <div
      className={`flex flex-col rounded-2xl border p-4 transition-colors ${
        isDark
          ? 'border-medtech-border bg-medtech-panel/90 text-slate-100 shadow-xl shadow-black/30'
          : 'border-[#CBD5E1] bg-[#FFFFFF] text-[#0F172A] shadow-hospital'
      }`}
    >
      {/* Top Row: 3 Pre-Scan Calibration Pills + Subtle Voice & Mesh Controls */}
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <div
            className={`flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-bold transition-all ${
              calibration.lightingOk
                ? isDark
                  ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-400'
                  : 'border-[#16A34A]/45 bg-[#DCFCE7] text-[#15803D]'
                : isDark
                ? 'border-amber-500/40 bg-amber-500/10 text-amber-400'
                : 'border-[#D97706]/45 bg-[#FEF3C7] text-[#B45309]'
            }`}
          >
            <Sun className="h-3 w-3" />
            <span>{t.calibration.lighting}:</span>
            <span>{calibration.lightingOk ? t.calibration.ready : t.calibration.warning}</span>
          </div>

          <div
            className={`flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-bold transition-all ${
              calibration.alignmentOk
                ? isDark
                  ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-400'
                  : 'border-[#16A34A]/45 bg-[#DCFCE7] text-[#15803D]'
                : isDark
                ? 'border-amber-500/40 bg-amber-500/10 text-amber-400'
                : 'border-[#D97706]/45 bg-[#FEF3C7] text-[#B45309]'
            }`}
          >
            <Move className="h-3 w-3" />
            <span>{t.calibration.alignment}:</span>
            <span>
              {calibration.faceDetected ? `${Math.round(calibration.yaw)}°` : '--'}
            </span>
          </div>

          <div
            className={`flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-bold transition-all ${
              calibration.distanceOk
                ? isDark
                  ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-400'
                  : 'border-[#16A34A]/45 bg-[#DCFCE7] text-[#15803D]'
                : isDark
                ? 'border-amber-500/40 bg-amber-500/10 text-amber-400'
                : 'border-[#D97706]/45 bg-[#FEF3C7] text-[#B45309]'
            }`}
          >
            <Maximize2 className="h-3 w-3" />
            <span>{t.calibration.distance}:</span>
            <span>
              {calibration.faceDetected
                ? `${Math.round(calibration.faceHeightRatio * 100)}%`
                : '--'}
            </span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {mobileCamConnected ? (
            <>
              <button
                type="button"
                onClick={() => setShowMobileModal(true)}
                className={`flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-bold transition ${
                  isDark
                    ? 'border-emerald-400/60 bg-emerald-500/20 text-emerald-300 shadow-[0_0_12px_rgba(16,185,129,0.25)]'
                    : 'border-[#16A34A] bg-[#DCFCE7] text-[#15803D]'
                }`}
              >
                <Smartphone className="h-3.5 w-3.5" />
                <span>{t.controls.mobileCamConnected}</span>
              </button>
              <button
                type="button"
                onClick={handleDisconnectMobileCam}
                className={`flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-bold transition ${
                  isDark
                    ? 'border-cyan-500/45 bg-slate-900 text-cyan-300 hover:bg-slate-800'
                    : 'border-[#0284C7] bg-[#E0F2FE] text-[#0369A1] hover:bg-[#BAE6FD]'
                }`}
              >
                <RefreshCw className="h-3 w-3" />
                <span>{t.controls.disconnectMobileCam}</span>
              </button>
            </>
          ) : (
            <button
              type="button"
              onClick={() => {
                ensureMobileBridgeStarted();
                setShowMobileModal(true);
              }}
              className={`flex items-center gap-1 rounded-lg border px-2.5 py-1 text-[11px] font-bold transition ${
                isDark
                  ? 'border-cyan-500/45 bg-cyan-500/15 text-cyan-300 hover:bg-cyan-500/25'
                  : 'border-[#0284C7] bg-[#E0F2FE] text-[#0369A1] hover:bg-[#BAE6FD]'
              }`}
              title={t.controls.connectMobileCam}
            >
              <Smartphone className="h-3.5 w-3.5" />
              <span>{t.controls.connectMobileCam}</span>
            </button>
          )}

          <button
            type="button"
            onClick={() => {
              const next = !voiceEnabled;
              setVoiceEnabled(next);
              if (!next && typeof window !== 'undefined' && 'speechSynthesis' in window) {
                window.speechSynthesis.cancel();
              }
            }}
            className={`flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-bold transition ${
              voiceEnabled
                ? isDark
                  ? 'border-cyan-500/40 bg-cyan-500/15 text-cyan-400'
                  : 'border-[#0284C7] bg-[#E0F2FE] text-[#0369A1]'
                : isDark
                ? 'border-slate-700/50 text-slate-400'
                : 'border-[#CBD5E1] bg-[#F8FAFC] text-[#334155]'
            }`}
            title={voiceEnabled ? t.controls.voiceGuide : t.controls.voiceMuted}
          >
            {voiceEnabled ? <Volume2 className="h-3.5 w-3.5" /> : <VolumeX className="h-3.5 w-3.5" />}
            <span className="hidden sm:inline">
              {voiceEnabled ? t.controls.voiceGuide : t.controls.voiceMuted}
            </span>
          </button>

          <button
            type="button"
            onClick={() => setShowMeshOverlay((v) => !v)}
            className={`flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-bold transition ${
              showMeshOverlay
                ? isDark
                  ? 'border-cyan-500/40 bg-cyan-500/15 text-cyan-400'
                  : 'border-[#0284C7] bg-[#E0F2FE] text-[#0369A1]'
                : isDark
                ? 'border-slate-700/50 text-slate-400'
                : 'border-[#CBD5E1] bg-[#F8FAFC] text-[#334155]'
            }`}
          >
            <ScanFace className="h-3.5 w-3.5" />
            <span>{t.controls.meshOverlay}</span>
          </button>

          <label
            className={`flex cursor-pointer items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-bold ${
              isDark
                ? 'border-amber-500/30 bg-amber-500/10 text-amber-400'
                : 'border-[#D97706]/45 bg-[#FEF3C7] text-[#B45309]'
            }`}
          >
            <input
              type="checkbox"
              checked={calibration.forceOverride}
              onChange={(e) =>
                setCalibration((prev) => ({ ...prev, forceOverride: e.target.checked }))
              }
              className="h-3 w-3 accent-[#D97706]"
            />
            <span>{t.controls.forceOverride}</span>
          </label>
        </div>
      </div>

      {/* P0-1..P0-5: Single-Source Telemetry Mode, V4L2/SHM Integrity & 60s Anonymous Baseline Calibration Bar */}
      <div
        className={`flex flex-wrap items-center justify-between gap-2 rounded-xl border px-3 py-1.5 text-[11px] ${
          isDark
            ? 'border-slate-800 bg-slate-900/75 text-slate-300'
            : 'border-slate-200 bg-slate-50 text-slate-700'
        }`}
      >
        <div className="flex flex-wrap items-center gap-1.5">
          {p0EngineConnected ? (
            <span
              className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 font-mono text-[10px] font-bold ${
                mobileCamConnected
                  ? 'border border-amber-500/40 bg-amber-500/15 text-amber-300'
                  : 'border border-emerald-500/40 bg-emerald-500/15 text-emerald-400'
              }`}
              title={
                p0CameraStatus?.shmPath
                  ? `Shared Frame Buffer: ${p0CameraStatus.shmPath} | Format: ${p0CameraStatus.pixelFormat} @ ${p0CameraStatus.actualFps || 0} fps`
                  : 'C++20 Single Source Telemetry'
              }
            >
              {mobileCamConnected
                ? 'Phone JPEG • low_color_fidelity'
                : p0CameraStatus?.v4l2Active
                ? 'C++ V4L2 MJPG • SHM'
                : 'C++ Engine (Raw ROI)'}
            </span>
          ) : (
            <span className="inline-flex items-center gap-1 rounded-md border border-amber-500/50 bg-amber-500/15 px-2 py-0.5 font-mono text-[10px] font-bold text-amber-400">
              Offline / Demo Fallback
            </span>
          )}

          {p0CameraStatus?.v4l2Active && (
            <span className="font-mono text-[10px] opacity-80">
              {p0CameraStatus.awbLocked || p0CameraStatus.aeLocked ? 'AWB/AE Locked' : 'AWB/AE Auto'}
            </span>
          )}

          {p0CameraStatus?.v4l2Active && p0CameraStatus.lowLightBoost && (
            <span className="rounded border border-emerald-500/35 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[9px] font-semibold text-emerald-400">
              CLAHE + γ1.35
            </span>
          )}

          {p0Vitals?.qualityFlags &&
            p0Vitals.qualityFlags
              .filter((f) => f !== 'no_baseline')
              .slice(0, 3)
              .map((flag) => (
                <span
                  key={flag}
                  className="rounded border border-amber-500/35 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[9px] font-semibold text-amber-400"
                >
                  {flag}
                </span>
              ))}

          {calibBaselineId && (
            <span className="rounded border border-cyan-500/35 bg-cyan-500/10 px-1.5 py-0.5 font-mono text-[9px] font-bold text-cyan-400">
              Baseline: {calibBaselineId.slice(0, 8)}
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {!calibRunning ? (
            <>
              <label className="flex cursor-pointer items-center gap-1 text-[10px] opacity-85">
                <input
                  type="checkbox"
                  checked={calibConsent}
                  onChange={(e) => setCalibConsent(e.target.checked)}
                  className="h-3 w-3 accent-cyan-500"
                />
                <span>{lang === 'uz' ? 'Anonim rozilik' : lang === 'ru' ? 'Анон. согласие' : 'Anon consent'}</span>
              </label>
              <button
                type="button"
                disabled={!p0EngineConnected || !calibConsent}
                onClick={async () => {
                  setCalibError(null);
                  p0CalibAutoFinishRef.current = false;
                  const res = await startCalibration60s(calibConsent, 60);
                  if (res.ok) {
                    setCalibRunning(true);
                    setCalibElapsedSec(0);
                  } else {
                    setCalibError(res.error || 'Calibration error');
                  }
                }}
                className={`rounded-lg border px-2.5 py-0.5 text-[10px] font-bold transition disabled:opacity-45 ${
                  isDark
                    ? 'border-cyan-500/45 bg-cyan-500/15 text-cyan-300 hover:bg-cyan-500/25'
                    : 'border-[#0284C7] bg-[#E0F2FE] text-[#0369A1] hover:bg-[#BAE6FD]'
                }`}
              >
                {lang === 'uz'
                  ? 'Kalibratsiya (60s)'
                  : lang === 'ru'
                  ? 'Калибровка (60с)'
                  : 'Calibrate Baseline (60s)'}
              </button>
            </>
          ) : (
            <div className="flex items-center gap-2">
              <div className="h-1.5 w-24 overflow-hidden rounded-full bg-slate-700/60">
                <div
                  className="h-full bg-cyan-400 transition-all duration-200"
                  style={{ width: `${Math.min(100, Math.round((calibElapsedSec / 60) * 100))}%` }}
                />
              </div>
              <span className="font-mono text-[10px] font-bold text-cyan-400">
                {Math.min(60, Math.round(calibElapsedSec))}s / 60s
              </span>
              <button
                type="button"
                onClick={async () => {
                  const fin = await finishCalibration60s(true);
                  setCalibRunning(false);
                  if (fin?.ok && fin.profile_id) {
                    setCalibBaselineId(fin.profile_id);
                    setCalibError(null);
                  } else if (fin?.error) {
                    setCalibError(fin.error);
                  }
                }}
                className="rounded border border-emerald-500/45 bg-emerald-500/15 px-2 py-0.5 text-[10px] font-bold text-emerald-300"
              >
                {lang === 'uz' ? 'Saqlash' : lang === 'ru' ? 'Сохранить' : 'Finish'}
              </button>
            </div>
          )}
          {calibError && <span className="text-[10px] font-semibold text-rose-400">{calibError}</span>}
        </div>
      </div>

      {/* Static Full-Frame Live Camera Viewport (no auto-follow, no auto-zoom, no auto-pan; CSS mirror only if MIRROR_PREVIEW) */}
      <div className="relative aspect-video w-full overflow-hidden rounded-xl border border-slate-700/60 bg-slate-950">
        <div className="relative h-full w-full">
          <video
            ref={(el) => {
              videoRef.current = el;
              if (liveVideoElementRef) liveVideoElementRef.current = el;
            }}
            playsInline
            muted
            className={`h-full w-full object-contain ${MIRROR_PREVIEW ? '-scale-x-100' : ''} ${
              useDirectV4L2Canvas && !mobileCamConnected ? 'opacity-0' : ''
            }`}
          />
          {useDirectV4L2Canvas && !mobileCamConnected && (
            <canvas
              ref={(el) => {
                v4l2DisplayCanvasRef.current = el;
                p0NativePreviewRef.current?.attachDisplayCanvas(el);
              }}
              className={`pointer-events-none absolute inset-0 h-full w-full object-contain ${
                MIRROR_PREVIEW ? '-scale-x-100' : ''
              }`}
            />
          )}
          <canvas
            ref={overlayCanvasRef}
            className={`pointer-events-none absolute inset-0 h-full w-full object-contain ${
              MIRROR_PREVIEW ? '-scale-x-100' : ''
            }`}
          />
        </div>

        {/* STAGE 2: Live Web Audio Vocal Biomarker ("Aaa...") Pitch & Steadiness Meter */}
        {showStage2VocalMeter && (
          <div className="pointer-events-none absolute inset-x-6 bottom-20 z-20 flex flex-col items-center">
            <div className="w-full max-w-sm rounded-2xl border border-cyan-400/60 bg-slate-950/90 px-4 py-2.5 text-white shadow-2xl backdrop-blur-md">
              <div className="flex items-center justify-between text-xs font-extrabold">
                <span className="flex items-center gap-1.5 text-cyan-300">
                  {liveVocalState.micSkipped ? (
                    <MicOff className="h-4 w-4 text-amber-400" />
                  ) : (
                    <Mic
                      className={`h-4 w-4 ${
                        liveVocalState.voiced ? 'animate-pulse text-emerald-400' : 'text-cyan-400'
                      }`}
                    />
                  )}
                  <span>
                    {liveVocalState.micSkipped
                      ? t.hud.vocalMicSkipped
                      : liveVocalState.voiced
                      ? t.hud.vocalVoiced
                      : t.hud.vocalListening}
                  </span>
                </span>
                {liveVocalState.pitchHz > 0 && (
                  <span className="font-mono text-[11px] text-emerald-300">
                    {liveVocalState.pitchHz} Hz
                  </span>
                )}
              </div>
              {!liveVocalState.micSkipped && (
                <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className={`h-full rounded-full transition-all duration-75 ${
                      liveVocalState.voiced ? 'bg-emerald-400' : 'bg-cyan-400'
                    }`}
                    style={{ width: `${Math.max(8, Math.round(liveVocalState.rmsLevel * 100))}%` }}
                  />
                </div>
              )}
            </div>
          </div>
        )}

        {/* STAGE 7: Mirror-Aligned Glowing Hand Target Frame (Instant Either-Hand Lock-On) */}
        {showStage7HandBox && (
          <div
            className={`pointer-events-none absolute bottom-14 right-3 top-20 z-20 flex w-[42%] min-w-[155px] max-w-[260px] flex-col items-center justify-between rounded-2xl border-2 p-2.5 transition-all duration-150 ${
              handLockedInBox
                ? 'border-emerald-400 bg-emerald-500/18 shadow-[0_0_30px_rgba(16,185,129,0.45)]'
                : 'border-amber-400 border-dashed bg-amber-500/12 shadow-[0_0_24px_rgba(245,158,11,0.3)]'
            }`}
          >
            <div
              className={`flex items-center gap-1 rounded-full px-2 py-0.5 text-[9px] font-extrabold uppercase tracking-wider ${
                handLockedInBox
                  ? 'bg-emerald-500/90 text-slate-950'
                  : 'bg-amber-400/90 text-slate-950'
              }`}
            >
              {handLockedInBox ? (
                <CheckCircle2 className="h-3 w-3" />
              ) : (
                <Hand className="h-3 w-3 animate-pulse" />
              )}
              <span>{t.hud.handBoxTitle}</span>
            </div>

            <svg
              viewBox="0 0 120 140"
              className={`h-24 w-20 transition-colors sm:h-28 sm:w-24 ${
                handLockedInBox
                  ? 'stroke-emerald-300 text-emerald-400/20'
                  : 'stroke-amber-300/85 text-amber-400/10'
              }`}
              fill="currentColor"
              strokeWidth="2.6"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M40 75 V32 a6 6 0 0 1 12 0 V68 M52 68 V22 a6 6 0 0 1 12 0 V68 M64 68 V28 a6 6 0 0 1 12 0 V72 M76 72 V42 a5.5 5.5 0 0 1 11 0 V88 C87 110 74 124 56 124 C38 124 29 112 25 94 L16 74 a6 6 0 0 1 10-6 L36 82 V75 Z" />
            </svg>

            <div
              className={`w-full rounded-lg px-2 py-1 text-center text-[10px] font-bold leading-tight backdrop-blur ${
                handLockedInBox
                  ? 'bg-emerald-950/90 text-emerald-200'
                  : 'bg-amber-950/90 text-amber-200'
              }`}
            >
              {handLockedInBox ? t.hud.handBoxLocked : t.hud.handBoxWaiting}
            </div>
          </div>
        )}

        {/* Report locked badge only when locked; NEVER put active scan prompts over the face! */}
        {effectiveScannerMode === 'REPORT_VIEW' && (
          <div className="pointer-events-none absolute inset-x-3 top-3 z-20 flex items-center gap-2.5 rounded-xl border border-emerald-400/60 bg-slate-950/90 px-3.5 py-2.5 text-xs text-emerald-100 shadow-xl backdrop-blur-md">
            <Lock className="h-4 w-4 shrink-0 text-emerald-400" />
            <div className="min-w-0 flex-1">
              <div className="font-extrabold text-emerald-300">{t.controls.reportLockedBadge}</div>
              <div className="truncate text-[11px] text-slate-300">{t.controls.reportLockedSub}</div>
            </div>
          </div>
        )}

        {/* Static Dashed Face-Guide Oval during idle preview AND active scanning (never moves/pans/zooms camera) */}
        {(effectiveScannerMode === 'GREETING' || scanPhase === 'scanning') && (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
            <div
              className={`h-[66%] w-[36%] rounded-[48%] border-2 border-dashed transition-colors duration-300 motion-reduce:transition-none ${
                stageSuccessFlash
                  ? 'border-emerald-400 shadow-[0_0_24px_rgba(16,185,129,0.5)]'
                  : isAutoPaused || guideHintKind !== 'ok'
                  ? 'border-amber-400'
                  : allGatesGreen
                  ? 'border-emerald-400/70'
                  : 'border-cyan-400/45'
              }`}
            />
          </div>
        )}

        {/* Gentle on-screen Joylashuv / Masofa hint when face leaves static guide oval (preview image stays fixed) */}
        {calibration.faceDetected &&
          guideHintKind !== 'ok' &&
          (effectiveScannerMode === 'GREETING' || scanPhase === 'scanning') && (
            <div className="pointer-events-none absolute inset-x-0 top-3 z-20 flex justify-center px-3">
              <div className="rounded-full border border-amber-400/55 bg-slate-950/85 px-3 py-1 text-[11px] font-semibold text-amber-200 shadow-lg backdrop-blur">
                {guideHintKind === 'center'
                  ? lang === 'uz'
                    ? 'Joylashuv: yuzingizni doira markaziga oling'
                    : lang === 'ru'
                    ? 'Положение: поместите лицо в центр овала'
                    : 'Position: center your face inside the guide'
                  : guideHintKind === 'too_close'
                  ? t.calibration.distanceCloseAlert
                  : t.calibration.distanceFarAlert}
              </div>
            </div>
          )}

        {/* Bottom Compact Live Telemetry Strip */}
        <div className="pointer-events-none absolute inset-x-3 bottom-3 z-20 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-1.5">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="flex items-center gap-1.5 rounded-md bg-slate-950/80 px-2 py-1 font-mono text-[10px] font-semibold text-cyan-400 backdrop-blur">
                <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-emerald-400" />
                {cameraReady ? `${fps} FPS` : modelLoading ? 'WASM...' : 'DEMO'}
              </span>
              <span
                className={`rounded-md bg-slate-950/80 px-2 py-1 font-mono text-[10px] backdrop-blur ${
                  liveAgeRange && isHeadStillAndLit ? 'text-emerald-300' : 'text-amber-300'
                }`}
                title={
                  liveAgeRange && isHeadStillAndLit
                    ? undefined
                    : 'Age estimation requires a still frontal face in steady lighting'
                }
              >
                {liveAgeRange && isHeadStillAndLit
                  ? `${formattedAgeRange} • ${t.biometric.vitalityLabel} ${liveVitalityScore ?? '—'}%`
                  : `— (${liveAgeLowSignal === 'moving' || (calibration.faceDetected && Math.abs(calibration.yaw) > 22) ? movingTag : lowSignalTag})`}
              </span>
              {handLockedInBox && (
                <span className="rounded-md bg-emerald-950/90 px-2 py-1 font-mono text-[10px] font-bold text-emerald-300 backdrop-blur">
                  ✋ {formatHandednessLabel(detectedHandSide, lang)} • {t.hud.handsTracked}
                </span>
              )}
            </div>

            <div className="flex items-center gap-1.5">
              <span
                className={`flex items-center gap-1 rounded-md bg-slate-950/80 px-2 py-1 font-mono text-[10px] backdrop-blur ${
                  liveHeartBpm !== null && isHeadStillAndLit ? 'text-rose-300' : 'text-amber-300'
                }`}
                title={
                  liveHeartBpm !== null && isHeadStillAndLit
                    ? undefined
                    : 'rPPG BPM requires steady lighting and a still frontal face'
                }
              >
                <HeartPulse
                  className={`h-3 w-3 ${
                    liveHeartBpm !== null && isHeadStillAndLit ? 'text-rose-400' : 'text-amber-400'
                  }`}
                />
                {liveHeartBpm !== null && isHeadStillAndLit
                  ? `${liveHeartBpm} BPM`
                  : `— BPM (${liveBpmStatus === 'moving' || (calibration.faceDetected && Math.abs(calibration.yaw) > 22) ? movingTag : lowSignalTag})`}
              </span>
              <span className="rounded-md bg-slate-950/80 px-2 py-1 font-mono text-[10px] text-slate-200 backdrop-blur">
                {t.hud.livePspi}:{' '}
                <strong className={livePSPI >= 4.5 ? 'text-rose-400' : 'text-cyan-300'}>
                  {livePSPI.toFixed(1)}
                </strong>
              </span>
              {scanPhase === 'scanning' && (
                <span className="rounded-md bg-slate-950/80 px-2 py-1 font-mono text-[10px] text-amber-300 backdrop-blur">
                  {t.hud.liveBlinks}: {liveBlinkCount}
                </span>
              )}
            </div>
          </div>

          {scanPhase === 'scanning' && (
            <div className="space-y-1 rounded-lg bg-slate-950/85 p-2 backdrop-blur">
              <div className="flex items-center justify-between gap-1">
                {activeStages.map((sk, idx) => {
                  const done = idx < activeStageIdx;
                  const current = idx === activeStageIdx;
                  return (
                    <div
                      key={sk}
                      className={`h-1.5 flex-1 rounded-full transition-all ${
                        done
                          ? 'bg-emerald-400'
                          : current
                          ? 'bg-cyan-400 animate-pulse'
                          : 'bg-slate-700/70'
                      }`}
                    />
                  );
                })}
              </div>
              <div className="flex items-center justify-between font-mono text-[10px] text-slate-300">
                <span>{t.protocols[protocolId]}</span>
                <span>
                  {Math.round(overallProgressPct)}% • ~{totalCaptureSeconds}s
                </span>
              </div>
            </div>
          )}
        </div>

        {scanPhase === 'analyzing' && (
          <div className="absolute inset-0 z-30 flex flex-col items-center justify-center bg-slate-950/85 text-white backdrop-blur-sm">
            <RefreshCw className="mb-3 h-9 w-9 animate-spin motion-reduce:animate-none text-cyan-400" />
            <p className="text-sm font-bold">{t.controls.analyzingBackend}</p>
          </div>
        )}
      </div>

      {/* Dedicated Readable Guided Instruction Bar STRICTLY BELOW camera preview (NEVER over the face!) */}
      {scanPhase === 'idle' && preScanHint && (
        <div
          className={`mt-2.5 flex items-center gap-2 rounded-xl border px-3.5 py-2 text-xs font-bold ${
            isDark
              ? 'border-amber-500/60 bg-amber-950/75 text-amber-200'
              : 'border-amber-600 bg-amber-50 text-amber-950'
          }`}
        >
          <AlertTriangle className="h-4 w-4 shrink-0 text-amber-500" />
          <span>{preScanHint}</span>
        </div>
      )}

      {scanPhase === 'scanning' && (
        <div
          className={`mt-3 space-y-2.5 rounded-xl border p-3.5 shadow-sm ${
            stageSuccessFlash
              ? isDark
                ? 'border-emerald-500 bg-emerald-950/75 text-emerald-100'
                : 'border-emerald-600 bg-emerald-50 text-emerald-950'
              : isAutoPaused
              ? isDark
                ? 'border-amber-500 bg-amber-950/80 text-amber-100'
                : 'border-amber-600 bg-amber-50 text-amber-950'
              : isDark
              ? 'border-cyan-500/50 bg-slate-950/90 text-slate-100'
              : 'border-sky-600 bg-slate-50 text-slate-950'
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span
                className={`rounded-md px-2 py-0.5 font-mono text-xs font-extrabold ${
                  isDark ? 'bg-cyan-500/20 text-cyan-200' : 'bg-sky-700 text-white'
                }`}
              >
                {activeStageIdx + 1} / {activeStages.length}
              </span>
              <span className={`text-xs font-bold ${isDark ? 'text-slate-300' : 'text-slate-700'}`}>
                {currentStageMeta.badge}
              </span>
            </div>
            <span className="font-mono text-xs font-bold opacity-80">{Math.round(overallProgressPct)}%</span>
          </div>

          {isAutoPaused ? (
            <div className="flex items-center gap-2 text-base font-extrabold">
              <AlertTriangle className="h-5 w-5 shrink-0 text-amber-500" />
              <span>Yuz ko&apos;rinmayapti — qadam to&apos;xtatildi. Kameraga qarang.</span>
            </div>
          ) : stageSuccessFlash ? (
            <div className="flex items-center gap-2 text-base font-extrabold">
              <CheckCircle2 className="h-5 w-5 shrink-0 text-emerald-500" />
              <span>Ajoyib! Keyingi bosqichga o&apos;tilmoqda...</span>
            </div>
          ) : (
            <div className="flex items-center gap-2.5 text-base font-extrabold leading-snug sm:text-lg">
              <StageIcon className="h-5 w-5 shrink-0 text-cyan-500" />
              <span>{getShortScanPrompt(currentStageKey, lang)}</span>
            </div>
          )}

          {/* Hold progress bar (advances ONLY when condition held >= 1.0 s or user clicks Keyingisi) */}
          <div className="space-y-1">
            <div className="flex items-center justify-between text-xs font-bold">
              <span>
                {isManualPaused
                  ? 'Pauzada'
                  : stageHoldPct > 0
                  ? 'Holat aniqlandi — ushlab turing'
                  : "Ko'rsatmani bajaring"}
              </span>
              <span className="font-mono">{stageSuccessFlash ? '100%' : `${stageHoldPct}%`}</span>
            </div>
            <div className={`h-2.5 w-full overflow-hidden rounded-full ${isDark ? 'bg-slate-800' : 'bg-slate-200'}`}>
              <div
                className={`h-full rounded-full transition-all duration-100 motion-reduce:transition-none ${
                  stageSuccessFlash ? 'bg-emerald-500' : 'bg-cyan-500'
                }`}
                style={{ width: `${stageSuccessFlash ? 100 : stageHoldPct}%` }}
              />
            </div>
          </div>

          {/* 4 WCAG AA live check chips + 1-line reason when amber */}
          {liveCheckChips.length > 0 && (
            <div className="space-y-1">
              <div className="flex flex-wrap items-center gap-1.5">
                {liveCheckChips.map((ch) => (
                  <span
                    key={ch.id}
                    className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-bold ${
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
              {(() => {
                const reason = liveCheckChips.find((c) => !c.ok && c.reason)?.reason;
                return reason && !isAutoPaused ? (
                  <div className={`text-xs font-bold ${isDark ? 'text-amber-300' : 'text-amber-900'}`}>
                    {reason}
                  </div>
                ) : null;
              })()}
            </div>
          )}

          {/* Controls: Pauza, Qayta, O'tkazib yuborish, Keyingisi, Bekor qilish */}
          <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={() => setIsManualPaused((p) => !p)}
                className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs font-bold ${
                  isDark
                    ? 'border-slate-700 bg-slate-800 text-slate-100 hover:bg-slate-700'
                    : 'border-slate-300 bg-white text-slate-900 hover:bg-slate-100'
                }`}
              >
                {isManualPaused ? <Play className="h-3.5 w-3.5" /> : <Pause className="h-3.5 w-3.5" />}
                <span>{isManualPaused ? 'Davom etish' : 'Pauza'}</span>
              </button>
              <button
                type="button"
                onClick={() => { scanControlActionRef.current = 'retry'; }}
                className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs font-bold ${
                  isDark
                    ? 'border-slate-700 bg-slate-800 text-slate-100 hover:bg-slate-700'
                    : 'border-slate-300 bg-white text-slate-900 hover:bg-slate-100'
                }`}
              >
                <RotateCcw className="h-3.5 w-3.5" />
                <span>Qayta</span>
              </button>
              <button
                type="button"
                onClick={() => { scanControlActionRef.current = 'skip'; }}
                className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs font-bold ${
                  isDark
                    ? 'border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700'
                    : 'border-slate-300 bg-white text-slate-800 hover:bg-slate-100'
                }`}
              >
                <SkipForward className="h-3.5 w-3.5" />
                <span>O&apos;tkazib yuborish</span>
              </button>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => { scanControlActionRef.current = 'next'; }}
                className="inline-flex items-center gap-1 rounded-lg bg-cyan-600 px-3 py-1.5 text-xs font-extrabold text-white hover:bg-cyan-500"
              >
                <span>Keyingisi</span>
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => { scanControlActionRef.current = 'cancel'; }}
                className="inline-flex items-center gap-1 rounded-lg border border-rose-500/50 bg-rose-500/15 px-2.5 py-1.5 text-xs font-bold text-rose-400 hover:bg-rose-500/25"
              >
                <X className="h-3.5 w-3.5" />
                <span>Bekor qilish</span>
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Prominent Scan / Explicit Report Unlock Controls */}
      <div className="mt-3.5">
        {effectiveScannerMode === 'REPORT_VIEW' ? (
          <button
            type="button"
            onClick={onResetScan}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-[#0284C7] to-[#0D9488] px-5 py-3.5 text-sm font-extrabold text-white shadow-lg transition hover:brightness-110"
          >
            <RefreshCw className="h-4 w-4" />
            <span>{t.controls.resetScan}</span>
          </button>
        ) : (
          <button
            type="button"
            disabled={!canStartScan}
            onClick={cameraReady ? startAutonomousProtocol : runSimulatedDemoScan}
            className={`flex w-full items-center justify-center gap-2.5 rounded-xl px-6 py-3.5 text-sm font-extrabold tracking-wide transition sm:text-base ${
              canStartScan
                ? 'bg-gradient-to-r from-[#0284C7] via-sky-500 to-[#0D9488] text-white shadow-lg shadow-sky-500/25 hover:brightness-110'
                : 'cursor-not-allowed bg-slate-700/40 text-slate-400'
            }`}
          >
            <Play className="h-4 w-4 fill-current" />
            <span>
              {scanPhase === 'scanning'
                ? t.controls.scanningActive
                : protocolId === 'complete'
                ? t.controls.startCompleteScan
                : t.controls.startQuickScan}
            </span>
          </button>
        )}
      </div>

      <MobileCameraBridgeModal
        isOpen={showMobileModal}
        sessionId={mobileSessionId}
        isConnected={mobileCamConnected}
        resolutionLabel={mobileCamResolution}
        lang={lang}
        theme={theme}
        onSwitchMobileLens={() => mobileReceiverRef.current?.requestMobileLensSwitch()}
        onDisconnectMobile={handleDisconnectMobileCam}
        onClose={() => setShowMobileModal(false)}
      />
    </div>
  );
}
