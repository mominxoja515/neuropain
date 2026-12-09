'use client';

import React, { useCallback, useEffect, useRef, useState } from 'react';
import dynamic from 'next/dynamic';
import {
  ArrowLeft,
  BrainCircuit,
  CheckCircle2,
  Eye,
  Hand,
  HeartPulse,
  History,
  KeyRound,
  Moon,
  ScanFace,
  SlidersHorizontal,
  Sparkles,
  Sun,
  User,
} from 'lucide-react';
import {
  ActionUnits,
  AnatomyModelView,
  AppView,
  DepthNormalReliefMaps,
  DiagnosticLayer,
  DiagnosticResult,
  DigitalTwinViewerHandle,
  FrozenFace3DSnapshot,
  Language,
  LLMSettings,
  PersonalizedFaceAnatomy3D,
  PhysiologicalOverlayPluginMode,
  Point3D,
  RawMultiModalCapture,
  ScannerMode,
  ScanProtocolId,
  StageKey,
  ThemeMode,
} from '@/types/diagnostic';
import { TRANSLATIONS } from '@/lib/translations';
import {
  calculatePSPI,
  computeCardioAndSkinMetrics,
  computeFrontendAsymmetry,
  computeMentalAndVibraMetrics,
  computeOcularMetrics,
  computePainAndMovementMetrics,
  computeScopedWellnessAndTriage,
  deriveExecutedModules,
  ensureUnifiedDiagnosticResult,
} from '@/lib/facialMath';
import { computeStaticHandTremorMetrics } from '@/lib/handTremorMath';
import { synthesizeFacialPhysiologyReport } from '@/lib/biomarkerAnalyzer';
import {
  BackendMicroSignalPayload,
  fuseScanMicroSignals,
} from '@/lib/microSignalFusion';
import {
  Calibrated3DMMMesh,
  requestDepthAndNormalMaps,
  UnifiedHeadPoseRefData,
} from '@/lib/hybridFaceTracker';
import { computeBiologicalStressAge } from '@/lib/ageEstimator';
import { computeEarBiomechanics } from '@/lib/earAnalysis';
import {
  computeJawAndTMJMetrics,
  synthesizePersonalized3DAnatomy,
} from '@/lib/jawAnalysis';
import {
  DEFAULT_MODELS,
  generateLocalClinicalSynthesis,
  requestLLMClinicalReport,
  STORAGE_LLM_KEY,
} from '@/lib/llmClient';
import ReportPanel from '@/components/ReportPanel';
import SettingsModal from '@/components/SettingsModal';
import HistoryPanel from '@/components/HistoryPanel';
import PerfDebugOverlay from '@/components/PerfDebugOverlay';
import AvatarDebugPanel from '@/components/AvatarDebugPanel';

const CameraScanner = dynamic(() => import('@/components/CameraScanner'), {
  ssr: false,
});

const Face3DViewer = dynamic(() => import('@/components/Face3DViewer'), {
  ssr: false,
});

const Hand3DViewer = dynamic(() => import('@/components/Hand3DViewer'), {
  ssr: false,
});

const STORAGE_HISTORY_KEY = 'neuropain_scan_history_v2';
const LEGACY_STORAGE_KEYS_TO_PURGE = [
  'neuropain_scan_history_v1',
  'neuropain_profiles',
  'neuropain_face_profiles',
  'neuropain_biometric_profiles',
  'neuropain_biometric_profiles_v1',
  'neuropain_biometric_profiles_v2',
];
const BACKEND_URL = process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:8000';
const BACKEND_TIMEOUT_MS = 5500;

const PROTOCOL_OPTIONS: ScanProtocolId[] = [
  'complete',
  'quick_jaw',
  'quick_hands',
  'quick_pain',
  'quick_neuro',
  'quick_mental',
  'quick_ocular',
];

export default function NeuroPainAppPage() {
  const [view, setView] = useState<AppView>('scanner');
  const [protocolId, setProtocolId] = useState<ScanProtocolId>('complete');
  const [lang, setLang] = useState<Language>('uz');
  const [theme, setTheme] = useState<ThemeMode>('dark');
  const [patientName, setPatientName] = useState<string>('');
  const [backendReady, setBackendReady] = useState<boolean>(false);

  const [scanPhase, setScanPhase] = useState<'idle' | 'scanning' | 'analyzing' | 'complete'>('idle');
  const [currentResult, setCurrentResult] = useState<DiagnosticResult | null>(null);
  const scannerMode: ScannerMode =
    scanPhase === 'complete' || currentResult !== null
      ? 'REPORT_VIEW'
      : scanPhase === 'idle'
      ? 'GREETING'
      : 'SCANNING';
  const scannerModeRef = useRef<ScannerMode>(scannerMode);
  scannerModeRef.current = scannerMode;
  const [anatomyView, setAnatomyView] = useState<AnatomyModelView>('face');
  const [activeLayer, setActiveLayer] = useState<DiagnosticLayer>('pain');
  const [faceFocus, setFaceFocus] = useState<'full' | 'eyes_lips'>('full');
  const [pluginOverlay, setPluginOverlay] = useState<PhysiologicalOverlayPluginMode | null>(null);
  const [historyRecords, setHistoryRecords] = useState<DiagnosticResult[]>([]);

  const [showSettingsModal, setShowSettingsModal] = useState<boolean>(false);
  const [isGeneratingLLM, setIsGeneratingLLM] = useState<boolean>(false);
  const [llmError, setLlmError] = useState<string | null>(null);
  const [toastBanner, setToastBanner] = useState<string | null>(null);

  const [llmSettings, setLlmSettings] = useState<LLMSettings>({
    provider: 'auto',
    apiKey: '',
    model: 'gemini-2.5-flash',
  });

  const liveLandmarksRef = useRef<Point3D[]>([]);
  const liveBlendshapesRef = useRef<Record<string, number>>({});
  const liveHandLandmarksRef = useRef<Point3D[]>([]);
  const liveHandednessRef = useRef<'Left' | 'Right'>('Right');
  const liveVideoAspectRef = useRef<number>(16 / 9);
  const liveVideoElementRef = useRef<HTMLVideoElement | null>(null);
  const liveLightingLumRef = useRef<number>(128);
  const liveUnifiedPoseRef = useRef<UnifiedHeadPoseRefData>({
    mpYaw: 0,
    mpPitch: 0,
    mpRoll: 0,
    activeYaw: 0,
    activePitch: 0,
    activeRoll: 0,
    source: 'mediapipe_frontal',
  });
  const [capturedFaceTexture, setCapturedFaceTexture] = useState<{
    imageBase64: string;
    landmarks: Point3D[];
  } | null>(null);
  const [calibrated3DMM, setCalibrated3DMM] = useState<Calibrated3DMMMesh | null>(null);
  const [activeDepthRelief, setActiveDepthRelief] = useState<DepthNormalReliefMaps | null>(null);
  const [frozenFaceSnapshot, setFrozenFaceSnapshot] = useState<FrozenFace3DSnapshot | null>(null);
  const restingFrozenMeshRef = useRef<FrozenFace3DSnapshot | null>(null);
  const prevLiveStageRef = useRef<StageKey | null>(null);
  const [scanReplayUrl, setScanReplayUrl] = useState<string | null>(null);
  const scanReplayUrlRef = useRef<string | null>(null);

  const replaceScanReplayUrl = useCallback((nextUrl: string | null) => {
    if (scanReplayUrlRef.current) {
      try {
        URL.revokeObjectURL(scanReplayUrlRef.current);
      } catch {}
    }
    scanReplayUrlRef.current = nextUrl;
    setScanReplayUrl(nextUrl);
  }, []);

  useEffect(() => {
    return () => {
      if (scanReplayUrlRef.current) {
        try {
          URL.revokeObjectURL(scanReplayUrlRef.current);
        } catch {}
      }
    };
  }, []);
  const [activeProfileAnatomy, setActiveProfileAnatomy] =
    useState<PersonalizedFaceAnatomy3D | null>(null);
  const faceViewerRef = useRef<DigitalTwinViewerHandle | null>(null);
  const handViewerRef = useRef<DigitalTwinViewerHandle | null>(null);
  const llmReqSeqRef = useRef<number>(0);
  const toastTimerRef = useRef<number | null>(null);

  const t = TRANSLATIONS[lang];
  const isDark = theme === 'dark';

  const triggerGreenToast = useCallback((msg: string) => {
    setToastBanner(msg);
    if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = window.setTimeout(() => {
      setToastBanner(null);
    }, 4200);
  }, []);

  useEffect(() => {
    // Purge legacy Face ID / old history browser storage keys cleanly so Tarix starts fresh
    try {
      for (const oldKey of LEGACY_STORAGE_KEYS_TO_PURGE) {
        localStorage.removeItem(oldKey);
      }
      const savedHist = localStorage.getItem(STORAGE_HISTORY_KEY);
      if (savedHist) {
        const parsed = JSON.parse(savedHist);
        if (Array.isArray(parsed)) {
          setHistoryRecords(parsed.map(ensureUnifiedDiagnosticResult));
        }
      }
      const savedLlm = localStorage.getItem(STORAGE_LLM_KEY);
      if (savedLlm) {
        setLlmSettings(JSON.parse(savedLlm));
      }
    } catch {}

    // Backend SQLite /api/history is authoritative (when wiped, Tarix immediately shows 0!)
    let active = true;
    (async () => {
      try {
        const res = await fetch(`${BACKEND_URL}/api/history`);
        if (!res.ok || !active) return;
        const data = await res.json();
        const remoteItems: DiagnosticResult[] = Array.isArray(data?.records)
          ? data.records.map(ensureUnifiedDiagnosticResult)
          : [];
        const sorted = remoteItems
          .sort((a, b) => new Date(b.timestamp).getTime() - new Date(a.timestamp).getTime())
          .slice(0, 80);

        if (active) {
          setHistoryRecords(sorted);
          try {
            if (sorted.length === 0) {
              localStorage.removeItem(STORAGE_HISTORY_KEY);
            } else {
              localStorage.setItem(STORAGE_HISTORY_KEY, JSON.stringify(sorted));
            }
          } catch {}
        }
      } catch {}
    })();

    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;
    const checkHealth = async () => {
      try {
        const ctrl = new AbortController();
        const timer = setTimeout(() => ctrl.abort(), 2500);
        const res = await fetch(`${BACKEND_URL}/api/health`, { signal: ctrl.signal });
        clearTimeout(timer);
        if (!active) return;
        if (res.ok) {
          const data = await res.json();
          setBackendReady(Boolean(data.detectorReady));
        } else {
          setBackendReady(false);
        }
      } catch {
        if (active) setBackendReady(false);
      }
    };

    checkHealth();
    const id = setInterval(checkHealth, 8000);
    return () => {
      active = false;
      clearInterval(id);
    };
  }, []);

  const persistResultToHistory = useCallback((updated: DiagnosticResult) => {
    const compactForStorage: DiagnosticResult = updated.depthRelief
      ? {
          ...updated,
          depthRelief: {
            ...updated.depthRelief,
            depthMapBase64: '',
            normalMapBase64: '',
          },
        }
      : updated;

    setHistoryRecords((prev) => {
      const existsIdx = prev.findIndex((r) => r.id === compactForStorage.id);
      let next: DiagnosticResult[];
      if (existsIdx >= 0) {
        next = [...prev];
        next[existsIdx] = compactForStorage;
      } else {
        next = [compactForStorage, ...prev].slice(0, 80);
      }
      try {
        localStorage.setItem(STORAGE_HISTORY_KEY, JSON.stringify(next));
      } catch {}
      return next;
    });

    fetch(`${BACKEND_URL}/api/history`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(compactForStorage),
    }).catch(() => {});
  }, []);

  const triggerLLMGeneration = useCallback(
    async (targetResult: DiagnosticResult, activeSettings: LLMSettings, activeLang: Language) => {
      const reqId = ++llmReqSeqRef.current;
      setLlmError(null);

      const offlineClinicalText = generateLocalClinicalSynthesis(targetResult, activeLang);

      if (!activeSettings.apiKey.trim()) {
        setIsGeneratingLLM(false);
        const withOffline: DiagnosticResult = {
          ...targetResult,
          llmReport: offlineClinicalText,
          llmProviderUsed: TRANSLATIONS[activeLang].report.offlineFallbackBadge,
          isLiveAI: false,
        };
        setCurrentResult(withOffline);
        persistResultToHistory(withOffline);
        return;
      }

      setCurrentResult((prev) => ({
        ...targetResult,
        llmReport: prev?.isLiveAI && prev.id === targetResult.id ? prev.llmReport : offlineClinicalText,
        llmProviderUsed:
          prev?.id === targetResult.id && prev.llmProviderUsed
            ? prev.llmProviderUsed
            : TRANSLATIONS[activeLang].report.offlineFallbackBadge,
      }));

      setIsGeneratingLLM(true);
      try {
        let resolvedModel = activeSettings.model;
        let resolvedLabel = activeSettings.providerLabel || activeSettings.provider.toUpperCase();
        const aiText = await requestLLMClinicalReport(
          targetResult,
          activeSettings,
          activeLang,
          (fallbackModel, detectedProvider, provLabel) => {
            resolvedModel = fallbackModel;
            resolvedLabel = provLabel || detectedProvider.toUpperCase();
            setLlmSettings((prev) => ({
              ...prev,
              provider: detectedProvider,
              providerLabel: provLabel,
              model: fallbackModel,
            }));
          }
        );

        if (reqId !== llmReqSeqRef.current) return;

        const enriched: DiagnosticResult = {
          ...targetResult,
          llmReport: aiText,
          llmProviderUsed: `${resolvedLabel} (${resolvedModel})`,
          isLiveAI: true,
        };
        setCurrentResult(enriched);
        persistResultToHistory(enriched);
      } catch (err: any) {
        if (reqId !== llmReqSeqRef.current) return;
        setLlmError(err?.message || null);
        const fallbackRes: DiagnosticResult = {
          ...targetResult,
          llmReport: offlineClinicalText,
          llmProviderUsed: TRANSLATIONS[activeLang].report.offlineFallbackBadge,
          isLiveAI: false,
        };
        setCurrentResult(fallbackRes);
        persistResultToHistory(fallbackRes);
      } finally {
        if (reqId === llmReqSeqRef.current) {
          setIsGeneratingLLM(false);
        }
      }
    },
    [persistResultToHistory]
  );

  useEffect(() => {
    setCurrentResult((prev) => {
      if (!prev) return null;
      if (prev.isLiveAI) return prev;
      return {
        ...prev,
        llmReport: generateLocalClinicalSynthesis(prev, lang),
        llmProviderUsed: TRANSLATIONS[lang].report.offlineFallbackBadge,
      };
    });
  }, [lang]);

  const handleSaveSettings = useCallback(
    (next: LLMSettings, showConnectedToast = false) => {
      setLlmSettings(next);
      try {
        localStorage.setItem(STORAGE_LLM_KEY, JSON.stringify(next));
      } catch {}
      if (showConnectedToast) {
        const modelTag = next.model ? ` (Model: ${next.model})` : '';
        const modelTagRu = next.model ? ` (Модель: ${next.model})` : '';
        const toastMsg =
          lang === 'ru'
            ? `${TRANSLATIONS.ru.settings.connectedToast}${modelTagRu}`
            : `${TRANSLATIONS[lang].settings.connectedToast}${modelTag}`;
        triggerGreenToast(toastMsg);
      }
      if (currentResult) {
        triggerLLMGeneration(currentResult, next, lang);
      }
    },
    [currentResult, lang, triggerGreenToast, triggerLLMGeneration]
  );

  const handleDisconnectSettings = useCallback(() => {
    const cleared: LLMSettings = {
      provider: 'auto',
      apiKey: '',
      model: DEFAULT_MODELS.gemini,
    };
    setLlmSettings(cleared);
    try {
      localStorage.setItem(STORAGE_LLM_KEY, JSON.stringify(cleared));
    } catch {}
    triggerGreenToast(TRANSLATIONS[lang].settings.disconnectedToast);
    if (currentResult) {
      triggerLLMGeneration(currentResult, cleared, lang);
    }
  }, [currentResult, lang, triggerGreenToast, triggerLLMGeneration]);

  const handleLiveStageChange = useCallback((stKey: StageKey | null) => {
    // Capture an exact calm frontal Three.js snapshot right as Stage 1 Resting concludes!
    if (prevLiveStageRef.current === 'stage1_resting' && stKey !== 'stage1_resting') {
      const snap = faceViewerRef.current?.captureFrozenMesh?.() ?? null;
      if (snap) {
        restingFrozenMeshRef.current = snap;
      }
    }
    prevLiveStageRef.current = stKey;
    if (stKey === 'stage7_hands') {
      setAnatomyView('hand');
    } else if (stKey === 'stage6_jaw_neck') {
      setAnatomyView('face');
      setActiveLayer('jaw');
    } else if (stKey) {
      setAnatomyView('face');
    }
  }, []);

  const handleScanCaptured = useCallback(
    async (capture: RawMultiModalCapture) => {
      // Capture exact live Three.js mesh buffers right as scan finishes (0.000 mm post-scan shift!)
      const endLiveSnap = faceViewerRef.current?.captureFrozenMesh?.() ?? null;
      const chosenLiveFrozen =
        Math.abs(liveUnifiedPoseRef.current.activeYaw) <= 18 && endLiveSnap
          ? endLiveSnap
          : restingFrozenMeshRef.current ?? endLiveSnap;
      setScanPhase('analyzing');
      const t0 = performance.now();

      const auKeys: Array<keyof ActionUnits> = [
        'AU01',
        'AU04',
        'AU06',
        'AU07',
        'AU09',
        'AU10',
        'AU12',
        'AU24',
        'AU43',
      ];

      const stageAUsLocal: Partial<Record<StageKey, ActionUnits>> = {};
      capture.stages.forEach((st) => {
        stageAUsLocal[st.stageKey] = st.frontendAUs;
      });

      const painStages = capture.stages.filter(
        (s) => s.stageKey !== 'stage3_smile' && s.stageKey !== 'stage4_brow'
      );
      const effectivePainStages = painStages.length > 0 ? painStages : capture.stages;

      const peakAUsLocal = {} as ActionUnits;
      auKeys.forEach((k) => {
        const src = k === 'AU12' || k === 'AU01' ? capture.stages : effectivePainStages;
        peakAUsLocal[k] = Number(
          Math.max(...src.map((s) => s.frontendAUs[k] ?? 0), 0).toFixed(2)
        );
      });

      const restingStage =
        capture.stages.find((s) => s.stageKey === 'stage1_resting') || capture.stages[0];
      const smileStage = capture.stages.find((s) => s.stageKey === 'stage3_smile');
      const localRestingPspi = restingStage
        ? calculatePSPI(restingStage.frontendAUs).normalizedPSPI
        : 1.2;
      const localPeakPspiObj = calculatePSPI(peakAUsLocal);
      const hasRealHandFrames = (capture.handFrames21?.length ?? 0) >= 3;
      const exec = capture.executedModules
        ? {
            ...capture.executedModules,
            handTremor: Boolean(capture.executedModules.handTremor && hasRealHandFrames),
          }
        : deriveExecutedModules(
            capture.protocolId,
            capture.stages.map((s) => s.stageKey),
            hasRealHandFrames
          );
      const scopedCapture: RawMultiModalCapture = { ...capture, executedModules: exec };

      const localAsymmetry = exec.faceSymmetry ? computeFrontendAsymmetry(capture.stages) : null;
      const localPose = restingStage?.headPose || { yaw: 0, pitch: 0, roll: 0 };

      const resolvedName = patientName.trim() || 'Anonymous Patient';

      let engineSource: 'py-feat-hybrid' | 'mediapipe-fallback' = 'mediapipe-fallback';
      let measurementMode: 'cpp20_engine' | 'offline_fallback' = 'offline_fallback';
      let baselineProfileId: string | null = null;
      let backendRppgBpm: number | null = null;
      let backendRppgConf = 0;
      let finalPeakAUs: ActionUnits = peakAUsLocal;
      let finalStageAUs: Partial<Record<StageKey, ActionUnits>> = stageAUsLocal;
      let rawPSPI = localPeakPspiObj.rawPSPI;
      let normalizedPSPI = Math.max(
        localPeakPspiObj.normalizedPSPI,
        ...Object.values(capture.stagePeakPSPIMap).map((v) => v ?? 0)
      );
      let finalAsymmetry = localAsymmetry;
      let finalPose = localPose;
      let backendVibra: any = undefined;
      let backendSkin: any = undefined;
      let backendMov: any = undefined;
      let backendMicroPayload: BackendMicroSignalPayload | null = null;
      let calibrated3dRes: Calibrated3DMMMesh | null = null;
      let depthReliefRes: DepthNormalReliefMaps | null = null;
      let processingMs = Math.round(performance.now() - t0);

      const scanId =
        typeof crypto !== 'undefined' && crypto.randomUUID
          ? crypto.randomUUID()
          : `scan_${Date.now()}`;
      const nowIso = new Date().toISOString();

      // Keep in-memory replay clip URL for interactive micro-moment playback (never saved to storage)
      if (capture.scanVideoBlob && capture.scanVideoBlob.size > 512) {
        replaceScanReplayUrl(URL.createObjectURL(capture.scanVideoBlob));
      } else {
        replaceScanReplayUrl(null);
      }

      // Run Depth Anything V2 (Small, ONNX) + OpenCV Sobel Normal Map in parallel (~200-350 ms)
      const frontalB64ForDepth = capture.frontalFrameBase64 || restingStage?.imageBase64 || '';
      const depthPromise: Promise<DepthNormalReliefMaps | null> =
        frontalB64ForDepth.length > 256
          ? requestDepthAndNormalMaps({
              imageBase64: frontalB64ForDepth,
              landmarks: restingStage?.stageLandmarks || capture.finalLandmarks,
              saveSessionId: scanId,
            })
          : Promise.resolve(null);

      // Run 3DDFA_V2 Multi-View 3DMM Calibration in parallel (~120 ms) using frontal + turn keyframes!
      const calKeyframes = capture.stages
        .map((s) => s.imageBase64)
        .filter((b64): b64 is string => typeof b64 === 'string' && b64.length > 256)
        .slice(0, 4);
      const face3dCalPromise: Promise<Calibrated3DMMMesh | null> =
        calKeyframes.length > 0
          ? (async () => {
              const cCtrl = new AbortController();
              const cTimer = window.setTimeout(() => cCtrl.abort(), 4500);
              try {
                const cRes = await fetch(`${BACKEND_URL}/api/face3d/calibrate`, {
                  method: 'POST',
                  headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify({ frames: calKeyframes }),
                  signal: cCtrl.signal,
                });
                window.clearTimeout(cTimer);
                if (!cRes.ok) return null;
                const cData = (await cRes.json()) as Calibrated3DMMMesh;
                return cData?.ok ? cData : null;
              } catch {
                window.clearTimeout(cTimer);
                return null;
              }
            })()
          : Promise.resolve(null);

      // Run Py-Feat keyframe analysis AND SOFP Farneback Optical-Flow micro-signal video analysis IN PARALLEL!
      const microPromise: Promise<BackendMicroSignalPayload | null> =
        capture.scanVideoBlob && capture.scanVideoBlob.size > 512
          ? (async () => {
              const mCtrl = new AbortController();
              const mTimer = window.setTimeout(() => mCtrl.abort(), 9000);
              try {
                const form = new FormData();
                form.append('file', capture.scanVideoBlob!, 'scan_microsignal.webm');
                if (capture.scanStageTimings && capture.scanStageTimings.length > 0) {
                  form.append('stageTimingsJson', JSON.stringify(capture.scanStageTimings));
                }
                form.append('executedModulesJson', JSON.stringify(exec));
                const mRes = await fetch(`${BACKEND_URL}/api/research/analyze-video`, {
                  method: 'POST',
                  body: form,
                  signal: mCtrl.signal,
                });
                window.clearTimeout(mTimer);
                if (!mRes.ok) return null;
                return (await mRes.json()) as BackendMicroSignalPayload;
              } catch {
                window.clearTimeout(mTimer);
                return null;
              }
            })()
          : Promise.resolve(null);

      try {
        const controller = new AbortController();
        const timeoutId = window.setTimeout(() => controller.abort(), BACKEND_TIMEOUT_MS);

        const framePromise = fetch(`${BACKEND_URL}/api/analyze-frames`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          signal: controller.signal,
          body: JSON.stringify({
            mode: capture.protocolId,
            executedModules: exec,
            patientName: resolvedName,
            frames: capture.stages.map((s) => ({
              stage: s.stage,
              stageKey: s.stageKey,
              imageBase64: s.imageBase64,
              frontendAUs: s.frontendAUs,
              blendshapes: s.blendshapes,
              headPose: s.headPose,
              stagePeakPSPI: s.stagePeakPSPI,
            })),
            vibraTelemetry: exec.vitalsStress
              ? {
                  sampleRateHz: capture.vibraSampleRateHz,
                  motionSeries: capture.vibraMotionSeries.slice(0, 300),
                  luminanceSeries: capture.vibraLumSeries.slice(0, 300),
                }
              : undefined,
            stagePeakPSPIMap: capture.stagePeakPSPIMap,
          }),
        });

        const [frameSettled, microSettled, face3dSettled, depthSettled] = await Promise.allSettled([
          framePromise,
          microPromise,
          face3dCalPromise,
          depthPromise,
        ]);
        window.clearTimeout(timeoutId);

        if (microSettled.status === 'fulfilled' && microSettled.value) {
          backendMicroPayload = microSettled.value;
        }
        if (face3dSettled.status === 'fulfilled' && face3dSettled.value) {
          calibrated3dRes = face3dSettled.value;
          setCalibrated3DMM(face3dSettled.value);
        }
        if (depthSettled.status === 'fulfilled' && depthSettled.value) {
          depthReliefRes = depthSettled.value;
          setActiveDepthRelief(depthSettled.value);
        } else {
          setActiveDepthRelief(null);
        }

        if (frameSettled.status === 'fulfilled' && frameSettled.value.ok) {
          const backendData = await frameSettled.value.json();
          engineSource =
            backendData.engineSource === 'py-feat-hybrid' ? 'py-feat-hybrid' : 'mediapipe-fallback';
          measurementMode =
            engineSource === 'py-feat-hybrid' ? 'cpp20_engine' : 'offline_fallback';
          baselineProfileId =
            typeof backendData.baselineProfileId === 'string' ? backendData.baselineProfileId : null;
          if (typeof backendData.rppgBpm === 'number' && Number.isFinite(backendData.rppgBpm)) {
            backendRppgBpm = backendData.rppgBpm;
            backendRppgConf = Number(backendData.rppgConfidence ?? 0);
          }
          processingMs = backendData.processingMs || Math.round(performance.now() - t0);

          if (backendData.peakAUs) {
            // P0-1 Single Source of Truth: trust C++ biometrics_telemetry_node AUs directly!
            const cppPeak = {} as ActionUnits;
            auKeys.forEach((k) => {
              cppPeak[k] = Number((backendData.peakAUs?.[k] ?? peakAUsLocal[k]).toFixed(2));
            });
            finalPeakAUs = cppPeak;
          }
          finalStageAUs = { ...stageAUsLocal, ...(backendData.stageAUs || {}) };

          // P0-1 Single Source of Truth: C++ engine owns PSPI when reachable
          if (typeof backendData.rawPSPI === 'number') {
            rawPSPI = backendData.rawPSPI;
          }
          if (typeof backendData.normalizedPSPI === 'number') {
            normalizedPSPI = backendData.normalizedPSPI;
          }
          if (exec.faceSymmetry && backendData.asymmetry && localAsymmetry) {
            finalAsymmetry = { ...localAsymmetry, ...backendData.asymmetry };
          }
          if (backendData.headPose) finalPose = backendData.headPose;
          backendVibra = exec.vitalsStress ? backendData.vibraMetrics : undefined;
          backendSkin = exec.vitalsStress ? backendData.skinMetrics : undefined;
          backendMov = backendData.movementReflexes;
          setBackendReady(engineSource === 'py-feat-hybrid');
        }
      } catch {
        processingMs = Math.round(performance.now() - t0);
        try {
          backendMicroPayload = await microPromise;
        } catch {}
      }

      // Strictly compute ONLY executed modules — untested modules remain `null`!
      const cardioSkinRaw = exec.vitalsStress
        ? computeCardioAndSkinMetrics(
            capture.rppgRgbSamples,
            backendSkin,
            capture.scleraLipSamples
          )
        : null;
      // P0-1 Single Source of Truth: prefer authoritative C++ rPPG BPM over browser fallback
      const cardioSkin =
        cardioSkinRaw && backendRppgBpm !== null && backendRppgConf > 0.15
          ? {
              ...cardioSkinRaw,
              heartRateBpm: Math.round(backendRppgBpm),
              signalConfidencePct: Math.round(backendRppgConf * 100),
            }
          : cardioSkinRaw;
      const mentalVibra =
        exec.vitalsStress && cardioSkin
          ? computeMentalAndVibraMetrics(
              capture.vibraMotionSeries,
              capture.vibraSampleRateHz,
              finalPeakAUs,
              cardioSkin.hrvStressPct,
              capture.blinkRatePerMin,
              backendVibra
            )
          : null;
      const ocular = exec.eyesPupils
        ? computeOcularMetrics(capture.ocularSamples, capture.blinkRatePerMin)
        : null;
      const painMovement = computePainAndMovementMetrics(
        scopedCapture,
        localRestingPspi,
        normalizedPSPI,
        ocular?.pupilPainReflexPct ?? 0,
        backendMov
      );

      const jawTMJ = exec.jawTmj
        ? computeJawAndTMJMetrics({
            jawSamples: capture.jawSamples || [],
            restingLandmarks: restingStage?.stageLandmarks || capture.finalLandmarks,
            smileLandmarks: smileStage?.stageLandmarks,
            restingPSPI: painMovement.restingPSPI,
            stage6PeakPSPI:
              capture.stagePeakPSPIMap.stage6_jaw_neck ??
              painMovement.restingPSPI + (painMovement.neckDeltaPSPI ?? 0),
            peakAU24: finalPeakAUs.AU24,
            videoAspect: capture.videoAspect,
          })
        : null;

      const faceAnatomy3D = jawTMJ
        ? synthesizePersonalized3DAnatomy({
            jawSamples: capture.jawSamples || [],
            restingLandmarks: restingStage?.stageLandmarks || capture.finalLandmarks,
            jawTMJ,
            videoAspect: capture.videoAspect,
          })
        : undefined;
      if (faceAnatomy3D) {
        setActiveProfileAnatomy(faceAnatomy3D);
      }

      const bioAge = computeBiologicalStressAge({
        ageSamples: capture.bioAgeSamples || [],
        stressBurnoutIndex: mentalVibra?.stressBurnoutIndex ?? 26,
        hrvRmssdMs: cardioSkin?.hrvRmssdMs ?? 45,
        restingPSPI: painMovement.restingPSPI,
        blinkRatePerMin: capture.blinkRatePerMin,
      });

      const handTremor =
        exec.handTremor && hasRealHandFrames
          ? computeStaticHandTremorMetrics(
              capture.handFrames21,
              capture.videoAspect,
              painMovement.armDeltaPSPI ?? 0
            )
          : null;
      painMovement.handTremorHz = handTremor ? handTremor.dominantFreqHz : null;
      painMovement.handTremorIndex = handTremor ? 100 - handTremor.stabilityScore : null;
      painMovement.pronatorDriftPct = handTremor ? handTremor.posturalDriftPct : null;
      painMovement.handsDetected = Boolean(handTremor?.handDetected);

      // Health Score strictly from weighted average of EXECUTED modules only!
      const { wellnessScore, triageLevel } = computeScopedWellnessAndTriage({
        executedModules: exec,
        pain: painMovement,
        jawTMJ,
        handTremor,
        neuro: finalAsymmetry,
        mental: mentalVibra,
        cardio: cardioSkin,
        ocular,
      });

      const anyFaceModule =
        exec.faceSymmetry || exec.jawTmj || exec.eyesPupils || exec.vitalsStress || exec.lowerLimbPain;
      const faceNeuroOrBodyMajor =
        (finalAsymmetry?.overallAsymmetryPct ?? 0) >= 7.0 ||
        (painMovement.legDeltaPSPI ?? 0) >= 1.5;

      if (
        (exec.handTremor && !anyFaceModule) ||
        (exec.handTremor &&
          handTremor?.handIssueDetected &&
          !faceNeuroOrBodyMajor &&
          !jawTMJ?.jawIssueDetected)
      ) {
        setAnatomyView('hand');
      } else {
        setAnatomyView('face');
      }

      let defaultLayer: DiagnosticLayer = 'pain';
      if (exec.jawTmj && (capture.protocolId === 'quick_jaw' || jawTMJ?.jawIssueDetected)) {
        defaultLayer = 'jaw';
      } else if (
        exec.faceSymmetry &&
        (capture.protocolId === 'quick_neuro' ||
          finalAsymmetry?.severityGrade === 'high' ||
          finalAsymmetry?.severityGrade === 'moderate' ||
          !exec.jawTmj)
      ) {
        defaultLayer = 'neuro';
      } else if (exec.eyesPupils && (capture.protocolId === 'quick_ocular' || ocular?.anisocoriaFlag)) {
        defaultLayer = 'ocular';
      } else if (exec.vitalsStress && capture.protocolId === 'quick_mental') {
        defaultLayer = 'mental';
      } else if (exec.jawTmj) {
        defaultLayer = 'jaw';
      } else if (exec.eyesPupils) {
        defaultLayer = 'ocular';
      } else if (exec.vitalsStress) {
        defaultLayer = 'cardio';
      }
      setActiveLayer(defaultLayer);

      // Ear (Quloq) Biomechanical & Biometric Alignment Analysis (IPD=63mm calibrated)
      const earAnalysis = computeEarBiomechanics({
        restingLandmarks: restingStage?.stageLandmarks || capture.finalLandmarks,
        jawSamples: capture.jawSamples || [],
        videoAspect: capture.videoAspect,
        leftProfileCaptured: Boolean(capture.leftProfileFrameBase64),
        rightProfileCaptured: Boolean(capture.rightProfileFrameBase64),
      });

      // BioFace3D multi-modal physiology (strictly scoped to executedModules inside the analyzer)
      const physiology = synthesizeFacialPhysiologyReport({
        executedModules: exec,
        samples: capture.physiologySamples ?? [],
        eyelidSeries: capture.eyelidSeries ?? [],
        headSeries: capture.headTremorSeries ?? [],
        stageKeyframes: capture.stages,
        cardioSkin,
        ocular,
        mentalVibra,
        asymmetry: finalAsymmetry,
        handTremor,
        legAxialJoltPeak: capture.legAxialJoltPeak,
        blinkRateFallback: capture.blinkRatePerMin,
        baseline: capture.baselinePhysiology ?? null,
        lang,
      });

      // Embedded Micro-Signal + Farneback Optical-Flow Clinical Telemetry (strictly scoped to executedModules)
      const microSignals = fuseScanMicroSignals({
        backendData: backendMicroPayload,
        frontendTimeline: capture.frontendMicroTimeline ?? [],
        stageTimings: capture.scanStageTimings ?? [],
        executedModules: exec,
        lang,
        restingPSPI: painMovement.restingPSPI,
        stressBurnoutIndex: mentalVibra?.stressBurnoutIndex ?? 26,
        overallAsymmetryPct: finalAsymmetry?.overallAsymmetryPct ?? 2.0,
      });

      const newResult: DiagnosticResult = {
        id: scanId,
        timestamp: nowIso,
        patientName: resolvedName,
        protocolId: capture.protocolId,
        executedModules: exec,
        engineSource,
        measurementMode,
        baselineProfileId,
        qualityFlags: [
          ...(measurementMode === 'offline_fallback' ? ['offline_fallback'] : []),
          ...(!baselineProfileId ? ['no_baseline'] : []),
        ],
        processingMs,
        videoAspect: capture.videoAspect,
        triageLevel,
        wellnessScore,
        bioAge,
        jawTMJ,
        earAnalysis,
        depthRelief: depthReliefRes,
        faceAnatomy3D,
        vocal: capture.vocalMetrics,
        peakAUs: finalPeakAUs,
        stageAUs: finalStageAUs,
        rawPSPI: Number(rawPSPI.toFixed(2)),
        normalizedPSPI: Number(painMovement.peakPSPI.toFixed(1)),
        painMovement,
        handTremor,
        asymmetry: finalAsymmetry,
        mentalVibra,
        cardioSkin,
        ocular,
        physiology,
        microSignals,
        headPose: finalPose,
        meshLandmarks: capture.finalLandmarks,
        capturedBlendshapes: restingStage?.blendshapes || capture.stages[0]?.blendshapes || {},
        stageKeyframes3D: capture.stages
          .filter((s) => s.stageLandmarks && s.stageLandmarks.length >= 468)
          .map((s) => ({
            stageKey: s.stageKey,
            landmarks: s.stageLandmarks,
            blendshapes: s.blendshapes || {},
          })),
        isLiveAI: false,
      };

      newResult.llmReport = generateLocalClinicalSynthesis(newResult, lang);
      newResult.llmProviderUsed = TRANSLATIONS[lang].report.offlineFallbackBadge;

      // Capture in-memory frontal skin texture for photorealistic 3D REPORT_VIEW orbiting (never persisted to disk)
      const texStage =
        capture.stages.find(
          (s) => s.stageKey === 'stage1_resting' && s.imageBase64 && s.stageLandmarks.length >= 468
        ) ??
        capture.stages.find((s) => s.imageBase64 && s.stageLandmarks.length >= 468);
      setCapturedFaceTexture(
        texStage
          ? { imageBase64: texStage.imageBase64, landmarks: texStage.stageLandmarks }
          : null
      );

      // Lock exact Three.js vertex buffer + skin texture + DepthV2/Normal snapshots so post-scan geometry NEVER shifts!
      if (chosenLiveFrozen) {
        setFrozenFaceSnapshot({
          ...chosenLiveFrozen,
          depthRelief: depthReliefRes ?? chosenLiveFrozen.depthRelief,
        });
      } else {
        setFrozenFaceSnapshot(null);
      }

      setCurrentResult(newResult);
      setScanPhase('complete');
      persistResultToHistory(newResult);

      triggerLLMGeneration(newResult, llmSettings, lang);
    },
    [lang, llmSettings, patientName, persistResultToHistory, replaceScanReplayUrl, triggerLLMGeneration]
  );

  const handleResetScan = () => {
    scannerModeRef.current = 'GREETING';
    setCurrentResult(null);
    setCapturedFaceTexture(null);
    setActiveDepthRelief(null);
    setFrozenFaceSnapshot(null);
    restingFrozenMeshRef.current = null;
    replaceScanReplayUrl(null);
    setLlmError(null);
    setFaceFocus('full');
    setPluginOverlay(null);
    setAnatomyView(protocolId === 'quick_hands' ? 'hand' : 'face');
    setActiveLayer(protocolId === 'quick_jaw' ? 'jaw' : 'pain');
    setScanPhase('idle');
  };

  const handleLoadHistoryRecord = (rec: DiagnosticResult) => {
    const unified = ensureUnifiedDiagnosticResult(rec);
    const ex = unified.executedModules;
    const anyFace =
      ex.faceSymmetry || ex.jawTmj || ex.eyesPupils || ex.vitalsStress || ex.lowerLimbPain;
    setCurrentResult(unified);
    setCapturedFaceTexture(null);
    setActiveDepthRelief(unified.depthRelief?.depthMapBase64 ? unified.depthRelief : null);
    setFrozenFaceSnapshot(null);
    replaceScanReplayUrl(null);
    setFaceFocus('full');
    setPluginOverlay(null);
    setAnatomyView(
      (ex.handTremor && !anyFace) ||
        (ex.handTremor && unified.handTremor?.handIssueDetected && !unified.jawTMJ?.jawIssueDetected)
        ? 'hand'
        : 'face'
    );
    setActiveLayer(
      ex.jawTmj && (unified.protocolId === 'quick_jaw' || unified.jawTMJ?.jawIssueDetected)
        ? 'jaw'
        : ex.faceSymmetry && !ex.jawTmj
        ? 'neuro'
        : ex.eyesPupils && !ex.jawTmj
        ? 'ocular'
        : ex.vitalsStress && !ex.jawTmj
        ? 'mental'
        : 'pain'
    );
    setLlmError(null);
    setScanPhase('complete');
    setView('scanner');
  };

  const handleDeleteHistoryRecord = useCallback((id: string) => {
    setHistoryRecords((prev) => {
      const next = prev.filter((r) => r.id !== id);
      try {
        localStorage.setItem(STORAGE_HISTORY_KEY, JSON.stringify(next));
      } catch {}
      return next;
    });
    setCurrentResult((prev) => (prev?.id === id ? null : prev));
    fetch(`${BACKEND_URL}/api/history/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }).catch(() => {});
  }, []);

  const handleClearHistory = useCallback(() => {
    setHistoryRecords([]);
    try {
      localStorage.removeItem(STORAGE_HISTORY_KEY);
    } catch {}
    fetch(`${BACKEND_URL}/api/history`, { method: 'DELETE' }).catch(() => {});
  }, []);

  const handleSelectAnatomyLayer = useCallback(
    (anatomy: AnatomyModelView, layer?: DiagnosticLayer) => {
      setAnatomyView(anatomy);
      setFaceFocus('full');
      setPluginOverlay(null);
      if (layer) {
        setActiveLayer(layer);
      }
    },
    []
  );

  // "Ko'z & Lab" tab: zoomed eye/lip region with the ocular-eyelid or lip BioFace3D overlay
  const handleSelectEyesLips = useCallback(() => {
    const phys = currentResult?.physiology;
    setAnatomyView('face');
    setFaceFocus('eyes_lips');
    setActiveLayer(currentResult?.executedModules.eyesPupils ? 'ocular' : 'neuro');
    setPluginOverlay(phys?.ocularEyelid ? 'ocular_eyelid' : phys?.lipAnalysis ? 'oral_lip' : null);
  }, [currentResult]);

  return (
    <div
      className={`min-h-screen transition-colors duration-200 ${
        isDark
          ? 'dark bg-medtech-bg text-slate-100'
          : 'bg-[#F4F7FB] text-[#0F172A]'
      }`}
    >
      {toastBanner && (
        <div className="fixed right-4 top-16 z-50 flex items-center gap-2.5 rounded-xl border-2 border-[#16A34A] bg-[#16A34A] px-4 py-3 text-xs font-extrabold text-white shadow-2xl">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{toastBanner}</span>
        </div>
      )}

      {/* Minimalist Zero-Clutter Top Header */}
      <header
        className={`sticky top-0 z-40 border-b backdrop-blur-md ${
          isDark
            ? 'border-medtech-border bg-medtech-bg/90'
            : 'border-[#CBD5E1] bg-[#FFFFFF]/95 shadow-sm'
        }`}
      >
        <div className="mx-auto flex max-w-[1540px] flex-wrap items-center justify-between gap-3 px-4 py-2.5">
          <button
            type="button"
            onClick={() => setView('scanner')}
            className="flex items-center gap-2.5 text-left transition hover:opacity-90"
          >
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-[#0284C7] to-[#0D9488] text-white shadow-md">
              <BrainCircuit className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-base font-extrabold tracking-tight">{t.appName}</span>
                <span
                  className={`hidden items-center gap-1 rounded-full border px-2 py-0.5 font-mono text-[10px] font-bold md:inline-flex ${
                    backendReady
                      ? isDark
                        ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-400'
                        : 'border-[#16A34A]/45 bg-[#DCFCE7] text-[#15803D]'
                      : isDark
                      ? 'border-cyan-500/35 bg-cyan-500/10 text-cyan-400'
                      : 'border-[#0284C7]/40 bg-[#E0F2FE] text-[#0369A1]'
                  }`}
                >
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      backendReady ? 'bg-[#16A34A]' : 'bg-[#0284C7]'
                    }`}
                  />
                  {backendReady ? t.header.backendOnline : t.header.backendFallback}
                </span>
              </div>
              <p
                className={`hidden text-[11px] font-medium xl:block ${
                  isDark ? 'text-slate-400' : 'text-[#334155]'
                }`}
              >
                {t.appSubtitle}
              </p>
            </div>
          </button>

          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <User
                className={`pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 ${
                  isDark ? 'text-slate-400' : 'text-[#334155]'
                }`}
              />
              <input
                type="text"
                value={patientName}
                onChange={(e) => setPatientName(e.target.value)}
                placeholder={t.header.patientPlaceholder}
                className={`w-36 rounded-xl border py-1.5 pl-8 pr-2.5 text-xs font-medium outline-none transition sm:w-44 ${
                  isDark
                    ? 'border-slate-700 bg-slate-900 text-white focus:border-cyan-500'
                    : 'border-[#CBD5E1] bg-[#F8FAFC] text-[#0F172A] placeholder-[#64748B] focus:border-[#0284C7] focus:bg-[#FFFFFF]'
                }`}
              />
            </div>

            <div
              className={`flex items-center rounded-xl border p-0.5 text-xs font-extrabold ${
                isDark
                  ? 'border-slate-700 bg-slate-900'
                  : 'border-[#CBD5E1] bg-[#F8FAFC]'
              }`}
            >
              {(['uz', 'ru', 'en'] as Language[]).map((l) => (
                <button
                  key={l}
                  type="button"
                  onClick={() => setLang(l)}
                  className={`rounded-lg px-2.5 py-1 uppercase transition ${
                    lang === l
                      ? 'bg-[#0284C7] text-white shadow-sm'
                      : isDark
                      ? 'text-slate-300 hover:text-white'
                      : 'text-[#334155] hover:text-[#0F172A]'
                  }`}
                >
                  {l}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={() => setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'))}
              title={isDark ? t.header.lightMode : t.header.darkMode}
              className={`flex items-center gap-1.5 rounded-xl border px-2.5 py-1.5 text-xs font-bold transition ${
                isDark
                  ? 'border-slate-700 bg-slate-900 text-amber-300 hover:bg-slate-800'
                  : 'border-[#CBD5E1] bg-[#F8FAFC] text-[#0F172A] hover:bg-[#E2E8F0]'
              }`}
            >
              {isDark ? (
                <Sun className="h-3.5 w-3.5" />
              ) : (
                <Moon className="h-3.5 w-3.5 text-[#0284C7]" />
              )}
              <span className="hidden lg:inline">
                {isDark ? t.header.darkMode : t.header.lightMode}
              </span>
            </button>

            <button
              type="button"
              onClick={() => setView((prev) => (prev === 'history' ? 'scanner' : 'history'))}
              className={`flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-bold transition ${
                view === 'history'
                  ? isDark
                    ? 'border-cyan-500 bg-cyan-500/20 text-cyan-300'
                    : 'border-[#0284C7] bg-[#E0F2FE] text-[#0369A1]'
                  : isDark
                  ? 'border-slate-700 bg-slate-900 text-slate-200 hover:bg-slate-800'
                  : 'border-[#CBD5E1] bg-[#F8FAFC] text-[#0F172A] hover:bg-[#E2E8F0]'
              }`}
            >
              {view === 'history' ? (
                <>
                  <ArrowLeft className="h-3.5 w-3.5" />
                  <span>{t.header.backToScanner}</span>
                </>
              ) : (
                <>
                  <History className="h-3.5 w-3.5" />
                  <span>{t.header.historyBtn}</span>
                  {historyRecords.length > 0 && (
                    <span
                      className={`rounded-full px-1.5 text-[10px] font-extrabold ${
                        isDark
                          ? 'bg-cyan-500/20 text-cyan-300'
                          : 'bg-[#0284C7] text-white'
                      }`}
                    >
                      {historyRecords.length}
                    </span>
                  )}
                </>
              )}
            </button>

            <button
              type="button"
              onClick={() => setShowSettingsModal(true)}
              className={`flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-bold transition ${
                llmSettings.apiKey
                  ? isDark
                    ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-400'
                    : 'border-[#16A34A]/50 bg-[#DCFCE7] text-[#15803D]'
                  : isDark
                  ? 'border-slate-700 bg-slate-900 text-cyan-300 hover:border-cyan-500/50'
                  : 'border-[#0284C7] bg-[#E0F2FE] text-[#0369A1] hover:bg-[#BAE6FD]'
              }`}
            >
              <KeyRound className="h-3.5 w-3.5" />
              <span>{t.header.apiSettings}</span>
            </button>

            <div className="relative flex items-center">
              <SlidersHorizontal
                className={`pointer-events-none absolute left-2.5 h-3 w-3 ${
                  isDark ? 'text-slate-400' : 'text-[#334155]'
                }`}
              />
              <select
                aria-label={t.header.quickTestLabel}
                value={protocolId}
                disabled={scanPhase === 'scanning' || scanPhase === 'analyzing'}
                onChange={(e) => {
                  const nextP = e.target.value as ScanProtocolId;
                  setProtocolId(nextP);
                  if (nextP === 'quick_hands') {
                    setAnatomyView('hand');
                  } else if (nextP === 'quick_jaw') {
                    setAnatomyView('face');
                    setActiveLayer('jaw');
                  } else {
                    setAnatomyView('face');
                  }
                  setView('scanner');
                }}
                className={`max-w-[190px] truncate rounded-xl border py-1.5 pl-7 pr-2 text-[11px] font-bold outline-none transition ${
                  isDark
                    ? 'border-slate-800 bg-slate-950/90 text-slate-300 focus:border-cyan-500'
                    : 'border-[#CBD5E1] bg-[#F8FAFC] text-[#0F172A] focus:border-[#0284C7]'
                }`}
              >
                {PROTOCOL_OPTIONS.map((pid) => (
                  <option key={pid} value={pid}>
                    {t.protocols[pid]}
                  </option>
                ))}
              </select>
            </div>
          </div>
        </div>
      </header>

      {/* Main Split-Screen Workspace */}
      <main className="mx-auto max-w-[1540px] px-4 py-4 pb-16">
        {view === 'history' ? (
          <HistoryPanel
            records={historyRecords}
            lang={lang}
            theme={theme}
            onSelectRecord={handleLoadHistoryRecord}
            onDeleteRecord={handleDeleteHistoryRecord}
            onClearHistory={handleClearHistory}
          />
        ) : (
          <div className="grid grid-cols-1 items-start gap-5 lg:grid-cols-12">
            {/* LEFT PANEL: Biometric Greeting + 8-Stage Autonomous Guided Scanner */}
            <div className="min-w-0 lg:sticky lg:top-20 lg:col-span-6">
              <CameraScanner
                protocolId={protocolId}
                lang={lang}
                theme={theme}
                scanPhase={scanPhase}
                scannerMode={scannerMode}
                liveLandmarksRef={liveLandmarksRef}
                liveBlendshapesRef={liveBlendshapesRef}
                liveHandLandmarksRef={liveHandLandmarksRef}
                liveHandednessRef={liveHandednessRef}
                liveVideoAspectRef={liveVideoAspectRef}
                liveVideoElementRef={liveVideoElementRef}
                liveLightingLumRef={liveLightingLumRef}
                liveUnifiedPoseRef={liveUnifiedPoseRef}
                onStageChange={handleLiveStageChange}
                onScanStarted={() => {
                  setCurrentResult(null);
                  setFrozenFaceSnapshot(null);
                  restingFrozenMeshRef.current = null;
                  setLlmError(null);
                  setAnatomyView(protocolId === 'quick_hands' ? 'hand' : 'face');
                  if (protocolId === 'quick_jaw') setActiveLayer('jaw');
                  setScanPhase('scanning');
                }}
                onScanCaptured={handleScanCaptured}
                onResetScan={handleResetScan}
              />
            </div>

            {/* RIGHT PANEL: Auto-Switching Live 3D Twin + 4-Tab REPORT_VIEW Switcher [ Yuz | Jag‘ | Qo‘l | Yurak / Umumiy ] */}
            <div className="min-w-0 space-y-4 lg:col-span-6">
              {scannerMode === 'REPORT_VIEW' && currentResult && (() => {
                const ex = currentResult.executedModules;
                const showFaceTab =
                  ex.faceSymmetry ||
                  ex.jawTmj ||
                  ex.eyesPupils ||
                  ex.vitalsStress ||
                  ex.lowerLimbPain;
                const defaultFaceTabLayer: DiagnosticLayer = ex.faceSymmetry
                  ? 'neuro'
                  : ex.eyesPupils
                  ? 'ocular'
                  : ex.vitalsStress
                  ? 'mental'
                  : 'pain';

                return (
                  <div
                    className={`flex max-w-full flex-wrap items-center gap-1 rounded-xl border p-1 ${
                      isDark
                        ? 'border-slate-800 bg-slate-900/90'
                        : 'border-[#CBD5E1] bg-[#FFFFFF] shadow-sm'
                    }`}
                  >
                    {showFaceTab && (
                      <button
                        type="button"
                        onClick={() => handleSelectAnatomyLayer('face', defaultFaceTabLayer)}
                        className={`flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-extrabold transition ${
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

                    {ex.jawTmj && (
                      <button
                        type="button"
                        onClick={() => handleSelectAnatomyLayer('face', 'jaw')}
                        className={`flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-extrabold transition ${
                          anatomyView === 'face' && faceFocus === 'full' && activeLayer === 'jaw'
                            ? 'bg-[#D97706] text-white shadow-sm'
                            : isDark
                            ? 'text-slate-300 hover:text-white'
                            : 'text-[#334155] hover:text-[#0F172A]'
                        }`}
                      >
                        <Sparkles className="h-3.5 w-3.5" />
                        <span>{t.viewer3d.tabJaw}</span>
                        {currentResult.jawTMJ?.jawIssueDetected && (
                          <span className="h-2 w-2 animate-pulse rounded-full bg-amber-300" />
                        )}
                      </button>
                    )}

                    {(currentResult.physiology?.ocularEyelid || currentResult.physiology?.lipAnalysis) && (
                      <button
                        type="button"
                        onClick={handleSelectEyesLips}
                        className={`flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-extrabold transition ${
                          anatomyView === 'face' && faceFocus === 'eyes_lips'
                            ? 'bg-[#7C3AED] text-white shadow-sm'
                            : isDark
                            ? 'text-slate-300 hover:text-white'
                            : 'text-[#334155] hover:text-[#0F172A]'
                        }`}
                      >
                        <Eye className="h-3.5 w-3.5" />
                        <span>{t.viewer3d.tabEyesLips}</span>
                        {(currentResult.physiology?.crossBiomarkers ?? []).some(
                          (cb) => cb.triggered && cb.ruleId === 'cranial_nerve_asymmetry'
                        ) && <span className="h-2 w-2 animate-pulse rounded-full bg-[#DC2626]" />}
                      </button>
                    )}

                    {ex.handTremor && currentResult.handTremor && (
                      <button
                        type="button"
                        onClick={() => handleSelectAnatomyLayer('hand')}
                        className={`flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-extrabold transition ${
                          anatomyView === 'hand'
                            ? 'bg-[#0D9488] text-white shadow-sm'
                            : isDark
                            ? 'text-slate-300 hover:text-white'
                            : 'text-[#334155] hover:text-[#0F172A]'
                        }`}
                      >
                        <Hand className="h-3.5 w-3.5" />
                        <span>{t.viewer3d.tabHand}</span>
                        {currentResult.handTremor.handIssueDetected && (
                          <span className="h-2 w-2 animate-pulse rounded-full bg-[#DC2626]" />
                        )}
                      </button>
                    )}

                    {ex.vitalsStress && currentResult.cardioSkin && (
                      <button
                        type="button"
                        onClick={() => handleSelectAnatomyLayer('face', 'cardio')}
                        className={`flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-extrabold transition ${
                          anatomyView === 'face' && faceFocus === 'full' && activeLayer === 'cardio'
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
                );
              })()}

              {anatomyView === 'hand' ? (
                <Hand3DViewer
                  viewerRef={handViewerRef}
                  lang={lang}
                  theme={theme}
                  scanPhase={scanPhase}
                  handTremor={currentResult?.handTremor || null}
                  videoAspect={currentResult?.videoAspect || liveVideoAspectRef.current || 16 / 9}
                  liveHandLandmarksRef={liveHandLandmarksRef}
                  liveHandednessRef={liveHandednessRef}
                />
              ) : (
                <Face3DViewer
                  viewerRef={faceViewerRef}
                  patientName={patientName}
                  lang={lang}
                  theme={theme}
                  scanPhase={scanPhase}
                  liveLandmarksRef={liveLandmarksRef}
                  liveBlendshapesRef={liveBlendshapesRef}
                  liveVideoAspectRef={liveVideoAspectRef}
                  liveVideoElementRef={liveVideoElementRef}
                  liveLightingLumRef={liveLightingLumRef}
                  liveUnifiedPoseRef={liveUnifiedPoseRef}
                  capturedFaceTexture={capturedFaceTexture}
                  calibrated3DMM={calibrated3DMM}
                  depthRelief={activeDepthRelief}
                  frozenSnapshot={frozenFaceSnapshot}
                  personalizedAnatomy={activeProfileAnatomy}
                  result={currentResult}
                  activeLayer={activeLayer}
                  onSelectLayer={setActiveLayer}
                  pluginOverlay={pluginOverlay}
                  onSelectPluginOverlay={setPluginOverlay}
                  focusRegion={faceFocus}
                />
              )}

              {currentResult && (
                <ReportPanel
                  result={currentResult}
                  lang={lang}
                  theme={theme}
                  scanReplayUrl={scanReplayUrl}
                  anatomyView={anatomyView}
                  activeLayer={activeLayer}
                  onSelectAnatomyLayer={handleSelectAnatomyLayer}
                  faceFocus={faceFocus}
                  onSelectEyesLips={handleSelectEyesLips}
                  pluginOverlay={pluginOverlay}
                  onSelectPluginOverlay={(mode) => {
                    setAnatomyView('face');
                    setFaceFocus(mode === 'ocular_eyelid' || mode === 'oral_lip' ? 'eyes_lips' : 'full');
                    setPluginOverlay(mode);
                  }}
                  faceViewerRef={faceViewerRef}
                  handViewerRef={handViewerRef}
                  llmSettings={llmSettings}
                  isGeneratingLLM={isGeneratingLLM}
                  llmError={llmError}
                  onRegenerateLLM={() =>
                    triggerLLMGeneration(currentResult, llmSettings, lang)
                  }
                  onOpenSettings={() => setShowSettingsModal(true)}
                />
              )}
            </div>
          </div>
        )}
      </main>

      <SettingsModal
        isOpen={showSettingsModal}
        lang={lang}
        theme={theme}
        settings={llmSettings}
        onSave={handleSaveSettings}
        onDisconnect={handleDisconnectSettings}
        onClose={() => setShowSettingsModal(false)}
      />

      <PerfDebugOverlay />
      <AvatarDebugPanel />
    </div>
  );
}
