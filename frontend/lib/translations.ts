import {
  DiagnosticLayer,
  Language,
  MentalStateGrade,
  PhysiologicalOverlayPluginMode,
  NeuroSeverityGrade,
  NystagmusStatus,
  PerfusionStatus,
  PrimaryPainSource,
  ScanProtocolId,
  StageKey,
  TriageLevel,
} from '@/types/diagnostic';

export interface TranslationDictionary {
  appName: string;
  appSubtitle: string;
  biometric: {
    scanningFace: string;
    lockedBadge: string;
    welcomePrefix: string;
    lastCheckLabel: string;
    indexLabel: string;
    firstScanReady: string;
    newUserPrompt: string;
    switchedUserPrompt: string;
    nameInputPlaceholder: string;
    saveProfileBtn: string;
    switchPersonBtn: string;
    liveBioAgeLabel: string;
    vitalityLabel: string;
    yearsUnit: string;
    editAgeTooltip: string;
  };
  header: {
    patientPlaceholder: string;
    patientLabel: string;
    historyBtn: string;
    backToScanner: string;
    apiSettings: string;
    darkMode: string;
    lightMode: string;
    quickTestLabel: string;
    backendOnline: string;
    backendFallback: string;
  };
  protocols: Record<ScanProtocolId, string>;
  controls: {
    startCompleteScan: string;
    startQuickScan: string;
    scanningActive: string;
    analyzingBackend: string;
    resetScan: string;
    switchUserReset: string;
    reportLockedBadge: string;
    reportLockedSub: string;
    connectMobileCam: string;
    mobileCamConnected: string;
    disconnectMobileCam: string;
    meshOverlay: string;
    voiceGuide: string;
    voiceMuted: string;
    forceOverride: string;
    autoFramingBadge: string;
  };
  calibration: {
    lighting: string;
    alignment: string;
    distance: string;
    ready: string;
    warning: string;
    lightingAlert: string;
    alignmentAlert: string;
    distanceCloseAlert: string;
    distanceFarAlert: string;
    noFaceAlert: string;
    autoPauseBanner: string;
    autoPauseSub: string;
  };
  stages: Record<
    StageKey,
    {
      stepNum: number;
      durationSec: number;
      badge: string;
      instruction: string;
      voicePrompt: string;
      measuresCaption: string;
    }
  >;
  hud: {
    prepBadge: string;
    liveCaptureBadge: string;
    livePspi: string;
    liveHeartRate: string;
    liveBlinks: string;
    handsTracked: string;
    handBoxWaiting: string;
    handBoxLocked: string;
    handBoxTitle: string;
    vocalListening: string;
    vocalVoiced: string;
    vocalMicSkipped: string;
  };
  viewer3d: {
    title: string;
    handTitle: string;
    tabFace: string;
    tabJaw: string;
    tabEyesLips: string;
    tabHand: string;
    tabCardio: string;
    metricBadge: string;
    handMetricBadge: string;
    awaitingScan: string;
    awaitingSub: string;
    laserScanning: string;
    orbitHint: string;
    resetCamera: string;
    wireframe: string;
    contours: string;
    activeLayerLabel: string;
    hotspotLegend: string;
    jawLegend: string;
    symmetryLegend: string;
    baselineLegend: string;
    layers: Record<DiagnosticLayer, string>;
    pluginOverlays: Record<PhysiologicalOverlayPluginMode, string>;
    pluginOff: string;
  };
  triage: {
    bannerTitle: string;
    wellnessScore: string;
    bioAgeLabel: string;
    levels: Record<TriageLevel, string>;
    clickCardHint: string;
  };
  cards: {
    bioAge: {
      title: string;
    };
    jaw: {
      title: string;
      deviation: string;
      symmetry: string;
      tmjStrain: string;
    };
    vocal: {
      title: string;
      jitter: string;
      steadiness: string;
      pitch: string;
    };
    pain: {
      title: string;
      restingPspi: string;
      peakPspi: string;
      neckSpike: string;
      armSpike: string;
      legSpike: string;
      handTremor: string;
      sources: Record<PrimaryPainSource, string>;
    };
    hand: {
      title: string;
      stability: string;
      frequency: string;
      drift: string;
    };
    neuro: {
      title: string;
      overallDiff: string;
      smileDiff: string;
      browDiff: string;
      restingDroop: string;
      affectedSide: string;
    };
    mental: {
      title: string;
      stressBurnout: string;
      vibraEnergy: string;
      dominantFreq: string;
      vestibular: string;
      emotionalStability: string;
      grades: Record<MentalStateGrade, string>;
    };
    cardio: {
      title: string;
      heartRate: string;
      hrvStress: string;
      rmssd: string;
      skinPerfusion: string;
      perfusionStates: Record<PerfusionStatus, string>;
    };
    ocular: {
      title: string;
      anisocoria: string;
      pupilReflex: string;
      gazeStability: string;
      saccadeLatency: string;
      blinkRate: string;
      symmetricPupils: string;
      asymmetricPupils: string;
      nystagmusStates: Record<NystagmusStatus, string>;
    };
  };
  neuroGrades: Record<
    NeuroSeverityGrade,
    {
      label: string;
      summary: string;
    }
  >;
  neuroPatterns: {
    normal: string;
    central_upper_sparing: string;
    peripheral_hemifacial: string;
    focal_mild: string;
    leftSide: string;
    rightSide: string;
    symmetric: string;
  };
  report: {
    title: string;
    llmSectionTitle: string;
    generateAiReport: string;
    generatingAi: string;
    aiErrorTitle: string;
    offlineFallbackBadge: string;
    offlineCalmNotice: string;
    configureApiHint: string;
    doctorDrawerTitle: string;
    doctorDrawerSub: string;
    exportPdf: string;
    exportCsv: string;
    exportingPdf: string;
    engineHybrid: string;
    engineFallback: string;
    privacyNotice: string;
  };
  settings: {
    title: string;
    subtitle: string;
    providerLabel: string;
    modelLabel: string;
    customModelToggle: string;
    customModelPlaceholder: string;
    recommendedTag: string;
    fetchModels: string;
    fetchingModels: string;
    modelsLoadedCount: string;
    apiKeyLabel: string;
    apiKeyPlaceholder: string;
    autoDetectHint: string;
    connectAndSave: string;
    connecting: string;
    disconnect: string;
    connectedBadge: string;
    connectedToast: string;
    disconnectedToast: string;
    testConnection: string;
    testingConnection: string;
    testSuccess: string;
    testFailed: string;
    enterKeyFirst: string;
    privacyNote: string;
    save: string;
    clearKey: string;
    close: string;
  };
  history: {
    title: string;
    subtitle: string;
    empty: string;
    searchPlaceholder: string;
    exportAllCsv: string;
    clearAll: string;
    loadScan: string;
    openReport: string;
    downloadPdf: string;
    deleteRecord: string;
    columns: {
      date: string;
      patient: string;
      triage: string;
      primaryMetric: string;
      engine: string;
      actions: string;
    };
  };
}

export const TRANSLATIONS: Record<Language, TranslationDictionary> = {
  en: {
    appName: 'NeuroPain AI',
    appSubtitle: 'Zero-Friction Biometric Face, Jaw/TMJ, Voice & Nerve Diagnostic Platform',
    biometric: {
      scanningFace: 'Scanning new face...',
      lockedBadge: 'Biometric Lock',
      welcomePrefix: 'Welcome back,',
      lastCheckLabel: 'Last checkup:',
      indexLabel: 'Index:',
      firstScanReady: 'Personal baseline ready',
      newUserPrompt: "Hello! I don't recognize you yet. What is your name?",
      switchedUserPrompt: 'New user detected! What is your name?',
      nameInputPlaceholder: 'Your name...',
      saveProfileBtn: 'Save',
      switchPersonBtn: 'Switch Person',
      liveBioAgeLabel: 'Age',
      vitalityLabel: 'Vitality',
      yearsUnit: 'yrs',
      editAgeTooltip: 'Calibrate exact age',
    },
    header: {
      patientLabel: 'Patient',
      patientPlaceholder: 'Patient Name...',
      historyBtn: 'History',
      backToScanner: 'Scanner',
      apiSettings: 'API Settings',
      darkMode: 'MedTech Dark',
      lightMode: 'Hospital Light',
      quickTestLabel: 'Quick Single-Test',
      backendOnline: 'Py-Feat Hybrid',
      backendFallback: 'MediaPipe 60FPS GPU',
    },
    protocols: {
      complete: 'Complete 7-Stage Scan (25.0s)',
      quick_pain: 'Quick: Pain & Limb Reflexes',
      quick_jaw: 'Quick: 3D Jaw, Chin & TMJ Scan',
      quick_vocal: 'Quick: Baseline Biometric Check',
      quick_neuro: 'Quick: Neurology & Symmetry',
      quick_mental: 'Quick: Stress & Bio-Age',
      quick_ocular: 'Quick: Ocular & Pupillometry',
      quick_hands: 'Quick: Auto Left/Right Hand Tremor',
    },
    controls: {
      startCompleteScan: 'Start Complete 7-Stage Health Scan',
      startQuickScan: 'Start Quick Diagnostic Scan',
      scanningActive: 'Autonomous 7-Stage Scan in Progress...',
      analyzingBackend: 'Synthesizing Multi-Modal Telemetry...',
      resetScan: 'Start New Scan',
      switchUserReset: 'Switch User',
      reportLockedBadge: 'Report View Locked — Camera Paused',
      reportLockedSub: 'Take your time reading your report. It stays pinned until you start a new scan.',
      connectMobileCam: 'Switch to Phone Camera',
      mobileCamConnected: 'Phone HD Active',
      disconnectMobileCam: 'Back to Laptop Webcam',
      meshOverlay: 'Mesh',
      voiceGuide: 'Voice On',
      voiceMuted: 'Voice Muted',
      forceOverride: 'Demo / Force',
      autoFramingBadge: 'AUTO-FRAME',
    },
    calibration: {
      lighting: 'Lighting',
      alignment: 'Alignment',
      distance: 'Distance',
      ready: 'OK',
      warning: 'Adjust',
      lightingAlert: 'Low lighting or harsh facial shadow detected — turn toward a brighter, even light source.',
      alignmentAlert: 'Center your face straight toward the camera to begin.',
      distanceCloseAlert: 'Move slightly back (ideal face height: 26%–66% of frame).',
      distanceFarAlert: 'Move slightly closer (ideal face height: 26%–66% of frame).',
      noFaceAlert: 'Position your face in front of the camera to begin the scan.',
      autoPauseBanner: 'Return your face to the center frame',
      autoPauseSub: 'Scan countdown paused — resumes automatically once your face is visible.',
    },
    stages: {
      stage1_resting: {
        stepNum: 1,
        durationSec: 4.0,
        badge: 'Stage 1 / 7 • Baseline, Heart & Bio-Age',
        instruction: 'Stay still & breathe deeply',
        voicePrompt: 'Stage 1. Stay still and breathe deeply.',
        measuresCaption: 'Resting PSPI • rPPG BPM & HRV • Vibra FFT • Sclera/Lip oxygenation • Lighting-Verified Age',
      },
      stage2_vocal: {
        stepNum: 1,
        durationSec: 0,
        badge: 'Baseline',
        instruction: 'Stay still',
        voicePrompt: '',
        measuresCaption: '',
      },
      stage3_smile: {
        stepNum: 2,
        durationSec: 3.0,
        badge: 'Stage 2 / 7 • Wide Smile & Lip Symmetry',
        instruction: 'Give a wide smile showing teeth',
        voicePrompt: 'Give a wide smile showing your teeth.',
        measuresCaption: 'Lower facial nerve (zygomaticus) symmetry + lip-line & dental canting',
      },
      stage4_brow: {
        stepNum: 3,
        durationSec: 3.0,
        badge: 'Stage 3 / 7 • Raise Eyebrows High',
        instruction: 'Raise your eyebrows high',
        voicePrompt: 'Raise your eyebrows high.',
        measuresCaption: 'Upper facial (frontalis) symmetry — central vs. peripheral CN VII check',
      },
      stage5_ocular: {
        stepNum: 4,
        durationSec: 3.0,
        badge: 'Stage 4 / 7 • Ocular & Iris Scan',
        instruction: 'Look right, then look left',
        voicePrompt: 'Look right, then look left.',
        measuresCaption: 'Ocular Nystagmus, saccade latency & pupil Anisocoria (landmarks 468–477)',
      },
      stage6_jaw_neck: {
        stepNum: 5,
        durationSec: 4.5,
        badge: 'Stage 5 / 7 • 3D Profile, Jaw & TMJ Calibration',
        instruction: 'Slowly turn head left & right, then gently clench your jaw',
        voicePrompt: 'Slowly turn your head left and right, then gently clench your jaw.',
        measuresCaption: 'Eye-socket depth, 3D jaw structure, sagittal chin protrusion/retrusion, lip projection & TMJ',
      },
      stage7_hands: {
        stepNum: 6,
        durationSec: 4.0,
        badge: 'Stage 6 / 7 • Auto Left/Right Hand Tremor',
        instruction: 'Show your open palm to the camera & hold still',
        voicePrompt: 'Show your open palm to the camera and hold still.',
        measuresCaption: 'Auto Left/Right hand detection + 21-pt 4–12 Hz static micro-tremor & live 3D Hand',
      },
      stage8_legs: {
        stepNum: 7,
        durationSec: 3.5,
        badge: 'Stage 7 / 7 • Lower Limbs & Lumbar',
        instruction: 'While seated, gently lift or move your legs',
        voicePrompt: 'While seated, gently lift or move your legs.',
        measuresCaption: 'Lower-limb / lumbar pain reflex (ΔPSPI + pupil dilation)',
      },
    },
    hud: {
      prepBadge: 'GET READY',
      liveCaptureBadge: 'MEASURING',
      livePspi: 'PSPI',
      liveHeartRate: 'rPPG',
      liveBlinks: 'Blinks',
      handsTracked: '21-Pt Palm Tracked',
      handBoxWaiting: 'Show your open palm anywhere in front of the camera',
      handBoxLocked: 'Palm detected! Hold still — measuring 4–12 Hz micro-tremor...',
      handBoxTitle: 'AUTO HAND DETECTION',
      vocalListening: '',
      vocalVoiced: '',
      vocalMicSkipped: '',
    },
    viewer3d: {
      title: '1:1 Sculpted 3D Face & Jaw Twin',
      handTitle: '1:1 Sculpted 3D Hand Twin',
      tabFace: 'Face',
      tabJaw: 'Jaw',
      tabEyesLips: 'Eyes & Lips',
      tabHand: 'Hand',
      tabCardio: 'Heart / Overall',
      metricBadge: '478-PT + TMJ ARCH',
      handMetricBadge: '21-PT PALM + 4–12Hz',
      awaitingScan: 'Ready for 1:1 Biometric Twin',
      awaitingSub: 'Position your face in frame or click Start Complete Health Scan to activate real-time 3D tracking.',
      laserScanning: 'Biometric Laser Topology Scan Active',
      orbitHint: 'Drag 360° • Scroll Zoom',
      resetCamera: 'Reset',
      wireframe: 'Surface',
      contours: 'Vectors',
      activeLayerLabel: '3D Layer:',
      hotspotLegend: 'Active Diagnostic Hotspot',
      jawLegend: 'Mandible Arch, TMJ Condyles & Chin Midline',
      symmetryLegend: 'Sagittal Symmetry Axis',
      baselineLegend: 'Clean Holographic Base',
      layers: {
        pain: 'Pain',
        jaw: 'Jaw / TMJ',
        neuro: 'Neurology',
        mental: 'Stress / Bio-Age',
        cardio: 'Heart / Skin',
        ocular: 'Ocular',
      },
      pluginOverlays: {
        thermal: 'Thermal / Perfusion',
        oral_lip: 'Lip & Oral Vascular',
        ocular_eyelid: 'Ocular & Eyelid',
        edema: 'Edema / Swelling',
        tremor: 'Tremor Vectors',
      },
      pluginOff: 'Standard 3D',
    },
    triage: {
      bannerTitle: 'Overall Status',
      wellnessScore: 'Wellness Index',
      bioAgeLabel: 'Biological Age',
      levels: {
        optimal: 'Optimal',
        stable: 'Stable',
        attention: 'Moderate Attention',
        urgent: 'Priority Clinical Review',
      },
      clickCardHint: 'Click any health card below to inspect that exact 3D anatomy (Face, Jaw/TMJ, or Hand)',
    },
    cards: {
      bioAge: {
        title: 'Biological Age & Vitality',
      },
      jaw: {
        title: 'Jaw, Bite & TMJ Alignment',
        deviation: 'Chin Midline',
        symmetry: 'Jaw Symmetry',
        tmjStrain: 'TMJ Strain',
      },
      vocal: {
        title: 'Voice & Breath Steadiness',
        jitter: 'Vocal Jitter',
        steadiness: 'Breath Stability',
        pitch: 'Mean Pitch',
      },
      pain: {
        title: 'Neck, Back & Body Comfort',
        restingPspi: 'Resting PSPI',
        peakPspi: 'Peak PSPI',
        neckSpike: 'Neck/Jaw ΔPSPI',
        armSpike: 'Arm ΔPSPI',
        legSpike: 'Leg/Knee ΔPSPI',
        handTremor: 'Hand Tremor',
        sources: {
          none: 'No Significant Pain Reflex',
          orofacial_head: 'Orofacial / Jaw Tension',
          cervical_neck: 'Cervical / Neck & TMJ Reflex',
          upper_limb: 'Shoulder / Upper-Limb Reflex',
          lower_limb_lumbar: 'Lower-Limb / Knee / Lumbar Reflex',
        },
      },
      hand: {
        title: 'Hand & Nerve Micro-Tremor',
        stability: 'Nerve Stability',
        frequency: 'Micro-Tremor',
        drift: 'Postural Drift',
      },
      neuro: {
        title: 'Neurology & Facial Symmetry',
        overallDiff: 'Composite L/R Diff',
        smileDiff: 'Smile (Zygomaticus)',
        browDiff: 'Brow (Frontalis)',
        restingDroop: 'Resting Commissure',
        affectedSide: 'Focus Side',
      },
      mental: {
        title: 'Stress, Fatigue & Biological Age',
        stressBurnout: 'Stress / Burnout',
        vibraEnergy: 'Vibra Energy',
        dominantFreq: 'Dominant Osc.',
        vestibular: 'Vestibular Stability',
        emotionalStability: 'Emotional Balance',
        grades: {
          calm: 'Calm & Regulated',
          mild_tension: 'Mild Neuromuscular Tension',
          moderate_stress: 'Moderate Stress Load',
          high_burnout: 'Elevated Stress / Fatigue',
        },
      },
      cardio: {
        title: 'Heart, Skin & Oxygenation',
        heartRate: 'rPPG Heart Rate',
        hrvStress: 'HRV Stress',
        rmssd: 'HRV RMSSD',
        skinPerfusion: 'Skin Perfusion',
        perfusionStates: {
          normal: 'Healthy Capillary & Lip Tint',
          pallor: 'Mild Tired Pallor',
          flush: 'Warm Facial Flush',
        },
      },
      ocular: {
        title: 'Eyes & Screen Fatigue',
        anisocoria: 'Pupil L/R Diff',
        pupilReflex: 'Dilation Reflex',
        gazeStability: 'Gaze Stability',
        saccadeLatency: 'Saccade Latency',
        blinkRate: 'Blink Rate',
        symmetricPupils: 'Symmetric (Isochoric)',
        asymmetricPupils: 'Anisocoria Check',
        nystagmusStates: {
          none: 'Stable Fixation (No Nystagmus)',
          mild_oscillation: 'Mild Gaze Micro-Saccades',
          suspected: 'Oscillatory Gaze Instability',
        },
      },
    },
    neuroGrades: {
      normal: {
        label: 'Normal (<7%)',
        summary: 'Balanced bilateral cranial nerve VII facial motor activation.',
      },
      mild: {
        label: 'Mild Asymmetry (7–15%)',
        summary: 'Subtle unilateral facial motor difference; correlate with baseline habitus.',
      },
      moderate: {
        label: 'Moderate Risk (15–25%)',
        summary: 'Clinically notable unilateral motor lag; neurological follow-up recommended.',
      },
      high: {
        label: 'High Risk (>25%)',
        summary: 'Marked hemifacial motor asymmetry; urgent FAST stroke / CN VII evaluation advised.',
      },
    },
    neuroPatterns: {
      normal: 'Symmetric Upper & Lower Innervation',
      central_upper_sparing: 'Forehead-Sparing Lower Weakness (Central Pattern)',
      peripheral_hemifacial: 'Upper + Lower Hemifacial Weakness (Peripheral CN VII)',
      focal_mild: 'Focal Regional Motor Asymmetry',
      leftSide: 'Left Side',
      rightSide: 'Right Side',
      symmetric: 'Symmetric',
    },
    report: {
      title: 'Multi-Modal Biometric Diagnostic Report',
      llmSectionTitle: 'Plain-Language Health Summary & Daily Care',
      generateAiReport: 'Regenerate AI Report',
      generatingAi: 'Writing your clear, everyday-language health summary...',
      aiErrorTitle: 'Offline Analysis Active',
      offlineFallbackBadge: 'Built-in Health Guide',
      offlineCalmNotice: 'Offline analysis mode active — all 7-stage biometric indicators accurately calculated',
      configureApiHint: 'Optional: Connect any AI API key in API Settings for cloud AI wording.',
      doctorDrawerTitle: 'Clinical Differential Diagnosis & Metrics for Doctors',
      doctorDrawerSub: 'Differential Probabilities (%), PSPI, Sagittal Chin mm, RMSSD, 4–12 Hz FFT & FACS AUs',
      exportPdf: 'Export PDF',
      exportCsv: 'Export CSV',
      exportingPdf: 'Rendering PDF...',
      engineHybrid: 'Py-Feat + Human + MediaPipe',
      engineFallback: 'Human + MediaPipe 60FPS',
      privacyNotice: 'Zero-Photo Privacy: Only 128-d numeric vectors & anonymized metrics are stored.',
    },
    settings: {
      title: 'Universal AI Auto-Connect',
      subtitle: 'Paste any API key once — the system automatically discovers working/free models and connects to the fastest one.',
      providerLabel: 'AI Provider',
      modelLabel: 'Model Selection',
      customModelToggle: 'Custom Model ID',
      customModelPlaceholder: 'e.g., gemini-2.5-flash',
      recommendedTag: 'Recommended',
      fetchModels: 'Auto-Fetch Models',
      fetchingModels: 'Fetching...',
      modelsLoadedCount: 'verified models loaded',
      apiKeyLabel: 'Universal API Key',
      apiKeyPlaceholder: 'Paste any key (AIza... / AQ.... / sk-... / gsk_... / sk-or-...)',
      autoDetectHint: 'Supports Google Gemini (AIza / AQ), OpenAI, Claude, Groq, OpenRouter, DeepSeek & Mistral automatically.',
      connectAndSave: 'Save & Connect',
      connecting: 'Auto-discovering models...',
      disconnect: 'Disconnect',
      connectedBadge: 'Active',
      connectedToast: 'AI connected successfully!',
      disconnectedToast: 'AI key disconnected',
      testConnection: 'Test Connection',
      testingConnection: 'Testing...',
      testSuccess: 'Connection verified',
      testFailed: 'Connection failed',
      enterKeyFirst: 'Enter an API key first.',
      privacyNote: 'Strictly numerical telemetry (PSPI, jaw %, vocal %, 4–12 Hz, BPM, pupillometry) is transmitted.',
      save: 'Save Key',
      clearKey: 'Clear Key',
      close: 'Close',
    },
    history: {
      title: 'Patient Scan History',
      subtitle: 'Locally & database-synced multi-modal scans with instant PDF download & 3D report review.',
      empty: 'No scans archived yet. Click "Start Complete Health Scan" to run your first assessment.',
      searchPlaceholder: 'Search patient name or ID...',
      exportAllCsv: 'Export All CSV',
      clearAll: 'Clear All',
      loadScan: 'Open Report',
      openReport: 'Open Report',
      downloadPdf: 'Download PDF',
      deleteRecord: 'Delete',
      columns: {
        date: 'Date & Time',
        patient: 'Patient',
        triage: 'Status',
        primaryMetric: 'Key Telemetry',
        engine: 'Engine',
        actions: 'Action',
      },
    },
  },

  ru: {
    appName: 'NeuroPain AI',
    appSubtitle: 'Мультимодальная биометрическая платформа: Лицо, Челюсть/ВНЧС, Голос и Нервная система',
    biometric: {
      scanningFace: 'Сканирование нового лица...',
      lockedBadge: 'Биометрия активна',
      welcomePrefix: 'С возвращением,',
      lastCheckLabel: 'Последняя проверка:',
      indexLabel: 'Индекс:',
      firstScanReady: 'Личный профиль загружен',
      newUserPrompt: 'Здравствуйте! Я вас ещё не знаю. Как вас зовут?',
      switchedUserPrompt: 'Обнаружен новый пользователь! Как вас зовут?',
      nameInputPlaceholder: 'Ваше имя...',
      saveProfileBtn: 'Сохранить',
      switchPersonBtn: 'Другой человек',
      liveBioAgeLabel: 'Возраст',
      vitalityLabel: 'Бодрость',
      yearsUnit: 'лет',
      editAgeTooltip: 'Указать точный возраст',
    },
    header: {
      patientLabel: 'Пациент',
      patientPlaceholder: 'Имя пациента...',
      historyBtn: 'История',
      backToScanner: 'Сканер',
      apiSettings: 'API Настройки',
      darkMode: 'MedTech Тёмная',
      lightMode: 'Клиника Светлая',
      quickTestLabel: 'Быстрый тест',
      backendOnline: 'Py-Feat Гибрид',
      backendFallback: 'MediaPipe 60FPS GPU',
    },
    protocols: {
      complete: 'Полный скан 7 этапов (25.0 с)',
      quick_pain: 'Быстрый: Боль и движения',
      quick_jaw: 'Быстрый: 3D Челюсть, подбородок и ВНЧС',
      quick_vocal: 'Быстрый: Базовый биометрический тест',
      quick_neuro: 'Быстрый: Неврология и симметрия',
      quick_mental: 'Быстрый: Стресс и био-возраст',
      quick_ocular: 'Быстрый: Зрачки и окуломоторика',
      quick_hands: 'Быстрый: Авто Левая/Правая кисть (4–12 Гц)',
    },
    controls: {
      startCompleteScan: 'Начать полное 7-этапное сканирование',
      startQuickScan: 'Запустить быстрый тест',
      scanningActive: 'Выполняется протокол из 7 этапов...',
      analyzingBackend: 'Синтез мультимодальной телеметрии...',
      resetScan: 'Новая проверка',
      switchUserReset: 'Другой пользователь',
      reportLockedBadge: 'Отчёт зафиксирован — Камера на паузе',
      reportLockedSub: 'Спокойно читайте результаты — экран не сбросится автоматически.',
      connectMobileCam: 'Перейти на камеру телефона',
      mobileCamConnected: 'HD Телефон активен',
      disconnectMobileCam: 'Вернуть камеру ноутбука',
      meshOverlay: 'Сетка',
      voiceGuide: 'Голос Вкл',
      voiceMuted: 'Без звука',
      forceOverride: 'Демо / Старт',
      autoFramingBadge: 'АВТО-КАДР',
    },
    calibration: {
      lighting: 'Свет',
      alignment: 'Центровка',
      distance: 'Дистанция',
      ready: 'Норма',
      warning: 'Проверьте',
      lightingAlert: 'Слабое освещение или тень на лице — направьте камеру в более светлую сторону.',
      alignmentAlert: 'Расположите лицо ровно перед камерой.',
      distanceCloseAlert: 'Отодвиньтесь немного назад (оптимально 26%–66% высоты кадра).',
      distanceFarAlert: 'Приблизьтесь немного к камере (оптимально 26%–66% высоты кадра).',
      noFaceAlert: 'Расположите лицо перед камерой для начала сканирования.',
      autoPauseBanner: 'Верните лицо в центр кадра',
      autoPauseSub: 'Таймер на паузе — сканирование продолжится автоматически.',
    },
    stages: {
      stage1_resting: {
        stepNum: 1,
        durationSec: 4.0,
        badge: 'Этап 1 / 7 • Покой, Пульс и Био-возраст',
        instruction: 'Сохраняйте покой и глубоко дышите',
        voicePrompt: 'Этап первый. Сохраняйте покой и глубоко дышите.',
        measuresCaption: 'Базовый PSPI • Пульс rPPG и ВСР • Вибра БПФ • Тон склер/губ • Калиброванный возраст',
      },
      stage2_vocal: {
        stepNum: 1,
        durationSec: 0,
        badge: 'Покой',
        instruction: 'Сохраняйте покой',
        voicePrompt: '',
        measuresCaption: '',
      },
      stage3_smile: {
        stepNum: 2,
        durationSec: 3.0,
        badge: 'Этап 2 / 7 • Широкая улыбка и симметрия губ',
        instruction: 'Широко улыбнитесь, показав зубы',
        voicePrompt: 'Широко улыбнитесь, показав зубы.',
        measuresCaption: 'Симметрия нижней ветви лицевого нерва (zygomaticus) + линия прикуса и губ',
      },
      stage4_brow: {
        stepNum: 3,
        durationSec: 3.0,
        badge: 'Этап 3 / 7 • Поднимите брови высоко',
        instruction: 'Высоко поднимите брови',
        voicePrompt: 'Высоко поднимите брови.',
        measuresCaption: 'Симметрия лобной мышцы (frontalis) — центральный и периферический тип VII ЧМН',
      },
      stage5_ocular: {
        stepNum: 4,
        durationSec: 3.0,
        badge: 'Этап 4 / 7 • Глаза и зрачки',
        instruction: 'Посмотрите направо, затем налево',
        voicePrompt: 'Посмотрите направо, затем налево.',
        measuresCaption: 'Нистагм, скорость саккад и симметрия зрачков (анизокория, точки 468–477)',
      },
      stage6_jaw_neck: {
        stepNum: 5,
        durationSec: 4.5,
        badge: 'Этап 5 / 7 • 3D Профиль, Челюсть и ВНЧС',
        instruction: 'Плавно поверните голову влево и вправо, затем мягко сомкните зубы',
        voicePrompt: 'Плавно поверните голову влево и вправо и мягко сомкните зубы.',
        measuresCaption: 'Глубина глазниц, 3D структура челюсти, профиль подбородка, контур губ и ВНЧС',
      },
      stage7_hands: {
        stepNum: 6,
        durationSec: 4.0,
        badge: 'Этап 6 / 7 • Авто Левая/Правая кисть (4–12 Гц)',
        instruction: 'Покажите открытую ладонь камере и держите неподвижно',
        voicePrompt: 'Покажите открытую ладонь камере и держите неподвижно.',
        measuresCaption: 'Автоопределение Левой/Правой кисти + микротремор 21 точки (4–12 Гц БПФ)',
      },
      stage8_legs: {
        stepNum: 7,
        durationSec: 3.5,
        badge: 'Этап 7 / 7 • Ноги и поясница',
        instruction: 'Сидя, плавно приподнимите или подвигайте ногами',
        voicePrompt: 'Сидя, плавно приподнимите или подвигайте ногами.',
        measuresCaption: 'Болевой рефлекс ног и поясницы по мимике и зрачкам (ΔPSPI)',
      },
    },
    hud: {
      prepBadge: 'ПОДГОТОВКА',
      liveCaptureBadge: 'ИЗМЕРЕНИЕ',
      livePspi: 'PSPI',
      liveHeartRate: 'Пульс',
      liveBlinks: 'Моргания',
      handsTracked: 'Кисть 21-тчк активна',
      handBoxWaiting: 'Покажите открытую ладонь перед камерой',
      handBoxLocked: 'Ладонь распознана! Держите неподвижно — измеряем тремор 4–12 Гц...',
      handBoxTitle: 'АВТО-ДЕТЕКЦИЯ КИСТИ',
      vocalListening: '',
      vocalVoiced: '',
      vocalMicSkipped: '',
    },
    viewer3d: {
      title: '1:1 Скульптурный 3D Двойник Лица',
      handTitle: '1:1 Скульптурный 3D Двойник Кисти',
      tabFace: 'Лицо',
      tabJaw: 'Челюсть',
      tabEyesLips: 'Глаза и Губы',
      tabHand: 'Кисть',
      tabCardio: 'Сердце / Общее',
      metricBadge: '478-ТЧК + ДУГА ВНЧС',
      handMetricBadge: '21-ТЧК КИСТЬ + 4–12Гц',
      awaitingScan: 'Готов к построению 3D-двойника',
      awaitingSub: 'Поместите лицо в кадр или нажмите «Начать полное сканирование здоровья».',
      laserScanning: 'Лазерное биометрическое 3D-сканирование',
      orbitHint: 'Вращение 360° • Масштаб колесом',
      resetCamera: 'Сброс',
      wireframe: 'Поверхность',
      contours: 'Контуры',
      activeLayerLabel: '3D Слой:',
      hotspotLegend: 'Активный очаг диагностики',
      jawLegend: 'Дуга нижней челюсти, суставы ВНЧС и ось подбородка',
      symmetryLegend: 'Ось симметрии',
      baselineLegend: 'Чистая 3D топология',
      layers: {
        pain: 'Боль',
        jaw: 'Челюсть/ВНЧС',
        neuro: 'Неврология',
        mental: 'Стресс/Возраст',
        cardio: 'Пульс/Кожа',
        ocular: 'Зрение',
      },
      pluginOverlays: {
        thermal: 'Термо / Кровоток',
        oral_lip: 'Губы и Ротовая полость',
        ocular_eyelid: 'Глаза и Веки',
        edema: 'Отёк / Пастозность',
        tremor: 'Векторы тремора',
      },
      pluginOff: 'Стандарт 3D',
    },
    triage: {
      bannerTitle: 'Общий статус',
      wellnessScore: 'Индекс здоровья',
      bioAgeLabel: 'Био-возраст',
      levels: {
        optimal: 'Оптимально',
        stable: 'Стабильно',
        attention: 'Требует внимания',
        urgent: 'Приоритетный осмотр врача',
      },
      clickCardHint: 'Нажмите на любую карточку ниже, чтобы показать точную 3D-анатомию (Лицо, Челюсть/ВНЧС или Кисть)',
    },
    cards: {
      bioAge: {
        title: 'Биологический возраст и тонус',
      },
      jaw: {
        title: 'Челюсть, прикус и суставы ВНЧС',
        deviation: 'Центр подбородка',
        symmetry: 'Симметрия челюсти',
        tmjStrain: 'Тонус ВНЧС',
      },
      vocal: {
        title: 'Голос и ровность дыхания',
        jitter: 'Джиттер связок',
        steadiness: 'Ровность дыхания',
        pitch: 'Тон голоса',
      },
      pain: {
        title: 'Шея, спина и суставы',
        restingPspi: 'PSPI в покое',
        peakPspi: 'Пиковый PSPI',
        neckSpike: 'Шея/Челюсть ΔPSPI',
        armSpike: 'Руки ΔPSPI',
        legSpike: 'Ноги/Колени ΔPSPI',
        handTremor: 'Тремор кистей',
        sources: {
          none: 'Без выраженного болевого рефлекса',
          orofacial_head: 'Челюстно-лицевое напряжение',
          cervical_neck: 'Болевой рефлекс шеи и ВНЧС',
          upper_limb: 'Болевой отклик плеча / рук',
          lower_limb_lumbar: 'Болевой рефлекс ног / коленей / поясницы',
        },
      },
      hand: {
        title: 'Кисть и нервный микротремор',
        stability: 'Стабильность кисти',
        frequency: 'Микротремор',
        drift: 'Дрейф руки',
      },
      neuro: {
        title: 'Неврология и симметрия лица',
        overallDiff: 'Общая разница Л/П',
        smileDiff: 'Улыбка (скуловая)',
        browDiff: 'Брови (лобная)',
        restingDroop: 'Углы рта в покое',
        affectedSide: 'Сторона',
      },
      mental: {
        title: 'Стресс, усталость и био-возраст',
        stressBurnout: 'Стресс / Выгорание',
        vibraEnergy: 'Вибра-энергия',
        dominantFreq: 'Пик частоты',
        vestibular: 'Вестиб. стабильность',
        emotionalStability: 'Эмоц. баланс',
        grades: {
          calm: 'Спокойствие и баланс',
          mild_tension: 'Лёгкое нейромышечное напряжение',
          moderate_stress: 'Умеренная стрессовая нагрузка',
          high_burnout: 'Высокий стресс / утомление',
        },
      },
      cardio: {
        title: 'Сердце, кожа и оксигенация',
        heartRate: 'Пульс rPPG',
        hrvStress: 'ВСР-стресс',
        rmssd: 'ВСР RMSSD',
        skinPerfusion: 'Тон кожи и губ',
        perfusionStates: {
          normal: 'Здоровый кровоток кожи и губ',
          pallor: 'Лёгкая бледность от усталости',
          flush: 'Тёплый прилив крови',
        },
      },
      ocular: {
        title: 'Глаза и усталость от экрана',
        anisocoria: 'Асимметрия зрачков',
        pupilReflex: 'Зрачковый рефлекс',
        gazeStability: 'Стабильность взора',
        saccadeLatency: 'Латентность саккад',
        blinkRate: 'Моргание',
        symmetricPupils: 'Норма (изокория)',
        asymmetricPupils: 'Проверка анизокории',
        nystagmusStates: {
          none: 'Устойчивый взор (без нистагма)',
          mild_oscillation: 'Лёгкие микросаккады',
          suspected: 'Признаки осцилляции взора',
        },
      },
    },
    neuroGrades: {
      normal: {
        label: 'Норма (<7%)',
        summary: 'Симметричная иннервация мимических мышц VII черепного нерва.',
      },
      mild: {
        label: 'Лёгкая асимметрия (7–15%)',
        summary: 'Небольшая разница тонуса; сопоставьте с привычной мимикой.',
      },
      moderate: {
        label: 'Умеренный риск (15–25%)',
        summary: 'Заметная односторонняя слабость; рекомендована консультация невролога.',
      },
      high: {
        label: 'Высокий риск (>25%)',
        summary: 'Выраженная гемифациальная асимметрия; требуется срочное исключение инсульта/пареза.',
      },
    },
    neuroPatterns: {
      normal: 'Симметричная верхняя и нижняя иннервация',
      central_upper_sparing: 'Слабость низа лица при сохранном лбе (центральный тип)',
      peripheral_hemifacial: 'Слабость верха и низа лица (периферический тип Белла)',
      focal_mild: 'Локальная моторная асимметрия',
      leftSide: 'Слева',
      rightSide: 'Справа',
      symmetric: 'Симметрично',
    },
    report: {
      title: 'Мультимодальный биометрический отчёт о здоровье',
      llmSectionTitle: 'Понятное заключение и рекомендации на каждый день',
      generateAiReport: 'Обновить отчёт ИИ',
      generatingAi: 'Подготовка понятного разбора вашего здоровья простыми словами...',
      aiErrorTitle: 'Активен офлайн-анализ',
      offlineFallbackBadge: 'Встроенный понятный гид',
      offlineCalmNotice: 'Активен офлайн-режим анализа — все показатели 7 этапов точно рассчитаны',
      configureApiHint: 'Опционально: подключите любой API ключ в «API Настройки» для облачного ИИ.',
      doctorDrawerTitle: 'Точный дифференциальный диагноз и клинические цифры для врачей',
      doctorDrawerSub: 'Вероятности состояний (%), PSPI, Сагитталь подбородка мм, RMSSD, 4–12 Гц БПФ и FACS AU',
      exportPdf: 'Скачать PDF',
      exportCsv: 'Экспорт CSV',
      exportingPdf: 'Создание PDF...',
      engineHybrid: 'Гибрид Py-Feat + Human + MediaPipe',
      engineFallback: 'Human + MediaPipe 60FPS',
      privacyNotice: 'Приватность без фото: хранятся только числовые 128-d векторы и обезличенные индексы.',
    },
    settings: {
      title: 'Универсальное подключение ИИ',
      subtitle: 'Вставьте любой API ключ — система сама найдёт доступные/бесплатные модели и подключит самую быструю.',
      providerLabel: 'Провайдер ИИ',
      modelLabel: 'Модель',
      customModelToggle: 'Свой ID модели',
      customModelPlaceholder: 'напр., gemini-2.5-flash',
      recommendedTag: 'Рекомендуется',
      fetchModels: 'Загрузить модели',
      fetchingModels: 'Загрузка...',
      modelsLoadedCount: 'моделей загружено',
      apiKeyLabel: 'Универсальный API Ключ',
      apiKeyPlaceholder: 'Вставьте ключ (AIza... / AQ.... / sk-... / gsk_... / sk-or-...)',
      autoDetectHint: 'Автоопределение Gemini (AIza / AQ), OpenAI, Claude, Groq, OpenRouter, DeepSeek и Mistral.',
      connectAndSave: 'Подключить и сохранить',
      connecting: 'Поиск рабочей модели...',
      disconnect: 'Отключить',
      connectedBadge: 'Активен',
      connectedToast: 'ИИ успешно подключён!',
      disconnectedToast: 'API токен отключён',
      testConnection: 'Проверить связь',
      testingConnection: 'Проверка...',
      testSuccess: 'Связь подтверждена',
      testFailed: 'Ошибка подключения',
      enterKeyFirst: 'Сначала введите API ключ.',
      privacyNote: 'Передаются только числовые биометрические индексы (PSPI, челюсть %, голос %, тремор Гц, пульс).',
      save: 'Сохранить',
      clearKey: 'Очистить',
      close: 'Закрыть',
    },
    history: {
      title: 'История обследований',
      subtitle: 'Синхронизированный архив сканирований с мгновенным скачиванием PDF и просмотром 3D.',
      empty: 'Архив пуст. Нажмите «Начать полное сканирование здоровья» для первого обследования.',
      searchPlaceholder: 'Поиск по имени или ID пациента...',
      exportAllCsv: 'Экспорт всех CSV',
      clearAll: 'Очистить всё',
      loadScan: 'Открыть отчёт',
      openReport: 'Открыть отчёт',
      downloadPdf: 'Скачать PDF',
      deleteRecord: 'Удалить',
      columns: {
        date: 'Дата и время',
        patient: 'Пациент',
        triage: 'Статус',
        primaryMetric: 'Ключевые метрики',
        engine: 'Движок',
        actions: 'Действие',
      },
    },
  },

  uz: {
    appName: 'NeuroPain AI',
    appSubtitle: 'Biometrik Yuz, Jag‘/TMJ, Ovoz va Asab Tizimi Avtonom Diagnostika Platformasi',
    biometric: {
      scanningFace: 'Yangi yuz skanerlanmoqda...',
      lockedBadge: 'Biometrik qulf',
      welcomePrefix: 'Xush kelibsiz,',
      lastCheckLabel: 'Oxirgi tekshiruv:',
      indexLabel: 'Indeks:',
      firstScanReady: 'Shaxsiy profil tayyor',
      newUserPrompt: 'Salom! Men sizni hali tanimayman. Ismingiz nima?',
      switchedUserPrompt: 'Yangi foydalanuvchi aniqlandi! Ismingiz nima?',
      nameInputPlaceholder: 'Ismingiz...',
      saveProfileBtn: 'Saqlash',
      switchPersonBtn: 'Boshqa odam',
      liveBioAgeLabel: 'Yosh',
      vitalityLabel: 'Tetiklik',
      yearsUnit: 'yosh',
      editAgeTooltip: 'Aniq yoshni belgilash',
    },
    header: {
      patientLabel: 'Bemor',
      patientPlaceholder: 'Bemor ismi...',
      historyBtn: 'Tarix',
      backToScanner: 'Skaner',
      apiSettings: 'API Sozlamalari',
      darkMode: 'MedTech Tungi',
      lightMode: 'Shifoxona Kunduzgi',
      quickTestLabel: 'Tezkor sinov',
      backendOnline: 'Py-Feat Gibrid',
      backendFallback: 'MediaPipe 60FPS GPU',
    },
    protocols: {
      complete: 'To‘liq 7-bosqichli skan (25.0 s)',
      quick_pain: 'Tezkor: Og‘riq va harakat',
      quick_jaw: 'Tezkor: 3D Jag‘, iyak va TMJ',
      quick_vocal: 'Tezkor: Tinch biometrik tahlil',
      quick_neuro: 'Tezkor: Nevrologiya va simmetriya',
      quick_mental: 'Tezkor: Stress va biologik yosh',
      quick_ocular: 'Tezkor: Ko‘z va qorachiq',
      quick_hands: 'Tezkor: Avto Chap/O‘ng qo‘l titrashi',
    },
    controls: {
      startCompleteScan: 'To‘liq 7-bosqichli sog‘liq skanerini boshlash',
      startQuickScan: 'Tezkor tekshiruvni boshlash',
      scanningActive: '7-bosqichli avtonom tekshiruv bajarilmoqda...',
      analyzingBackend: 'Multi-modal ko‘rsatkichlar tahlil qilinmoqda...',
      resetScan: 'Yangi tekshiruv',
      switchUserReset: 'Boshqa foydalanuvchi',
      reportLockedBadge: 'Hisobot qulflangan — Kamera pauzada',
      reportLockedSub: 'Natijalarni bemalol o‘qing — «Yangi tekshiruv» bosilmaguncha ekran o‘zgarmaydi.',
      connectMobileCam: 'Telefon kamerasiga o‘tish',
      mobileCamConnected: 'Telefon HD faol',
      disconnectMobileCam: 'Noutbuk kamerasiga qaytish',
      meshOverlay: 'To‘r',
      voiceGuide: 'Ovoz Yoqilgan',
      voiceMuted: 'Ovoz O‘chiq',
      forceOverride: 'Demo / Start',
      autoFramingBadge: 'AVTO-KADR',
    },
    calibration: {
      lighting: 'Yorug‘lik',
      alignment: 'Joylashuv',
      distance: 'Masofa',
      ready: 'Tayyor',
      warning: 'Tekshiring',
      lightingAlert: 'Yorug‘lik past yoki yuzga soya tushmoqda — kamerani yorug‘roq tomonga to‘g‘rilang',
      alignmentAlert: 'Boshlash uchun yuzingizni kamera markazida to‘g‘ri tuting.',
      distanceCloseAlert: 'Biroz orqaga suriling (yuz kadrning 26%–66% qismini egallashi kerak).',
      distanceFarAlert: 'Kameraga biroz yaqinlashing (yuz kadrning 26%–66% qismini egallashi kerak).',
      noFaceAlert: 'Tekshiruvni boshlash uchun yuzingizni kamera oldiga tuting.',
      autoPauseBanner: 'Yuzingizni kadr markaziga qaytaring',
      autoPauseSub: 'Sanoq vaqtincha to‘xtatildi — yuz ko‘rinishi bilan avtomatik davom etadi.',
    },
    stages: {
      stage1_resting: {
        stepNum: 1,
        durationSec: 4.0,
        badge: '1-bosqich / 7 • Tinch holat, Yurak va Bio-yosh',
        instruction: 'Jim turing va chuqur nafas oling',
        voicePrompt: 'Birinchi bosqich. Jim turing va chuqur nafas oling.',
        measuresCaption: 'Tinch PSPI • rPPG yurak urishi va HRV • Vibra FFT • Ko‘z/lab kislorodi • Yorug‘likda tasdiqlangan yosh',
      },
      stage2_vocal: {
        stepNum: 1,
        durationSec: 0,
        badge: 'Tinch holat',
        instruction: 'Jim turing',
        voicePrompt: '',
        measuresCaption: '',
      },
      stage3_smile: {
        stepNum: 2,
        durationSec: 3.0,
        badge: '2-bosqich / 7 • Keng tabassum va lab simmetriyasi',
        instruction: 'Tishlaringizni ko‘rsatib keng tabassum qiling',
        voicePrompt: 'Tishlaringizni ko‘rsatib keng tabassum qiling.',
        measuresCaption: 'Pastki yuz nervi (zygomaticus) va lab chizig‘i simmetriyasi',
      },
      stage4_brow: {
        stepNum: 3,
        durationSec: 3.0,
        badge: '3-bosqich / 7 • Qoshlarni baland ko‘tarish',
        instruction: 'Qoshlaringizni baland ko‘taring',
        voicePrompt: 'Qoshlaringizni baland ko‘taring.',
        measuresCaption: 'Yuqori yuz (frontalis) simmetriyasi — VII juft yuz nervi tekshiruvi',
      },
      stage5_ocular: {
        stepNum: 4,
        durationSec: 3.0,
        badge: '4-bosqich / 7 • Ko‘z harakati va Qorachiq',
        instruction: 'Avval o‘ngga, keyin chapga qarang',
        voicePrompt: 'Avval o‘ngga, keyin chapga qarang.',
        measuresCaption: 'Nistagm, sakkada tezligi va qorachiq simmetriyasi (Anizokoriya, 468–477)',
      },
      stage6_jaw_neck: {
        stepNum: 5,
        durationSec: 4.5,
        badge: '5-bosqich / 7 • 3D Profil, Jag‘ va TMJ Kalibrlash',
        instruction: 'Boshingizni sekin chapga va o‘ngga buring hamda jag‘ni ohista jipslang',
        voicePrompt: 'Boshingizni sekin chapga va o‘ngga buring, so‘ng tishlaringizni yengil jipslang.',
        measuresCaption: 'Ko‘z chuqurligi, 3D jag‘ tuzilishi, oldinga/orqaga iyak profili, lab konturi va TMJ',
      },
      stage7_hands: {
        stepNum: 6,
        durationSec: 4.0,
        badge: '6-bosqich / 7 • Avto Chap / O‘ng Qo‘l Titrashi',
        instruction: 'Kameraga ochiq kaftingizni ko‘rsating',
        voicePrompt: 'Kameraga ochiq kaftingizni ko‘rsating va qimirlamay turing.',
        measuresCaption: 'Chap yoki O‘ng qo‘lni avtomatik aniqlash + 21 nuqtali 4–12 Gs mikro-titrash va 3D Qo‘l',
      },
      stage8_legs: {
        stepNum: 7,
        durationSec: 3.5,
        badge: '7-bosqich / 7 • Oyoq va bel refleksi',
        instruction: 'O‘tirgan holda oyoqlaringizni ohista ko‘taring yoki qimirlating',
        voicePrompt: 'O‘tirgan holda oyoqlaringizni ohista ko‘taring yoki qimirlating.',
        measuresCaption: 'Oyoq va bel sohasidagi og‘riq refleksi (ΔPSPI)',
      },
    },
    hud: {
      prepBadge: 'TAYYORLANING',
      liveCaptureBadge: 'O‘LCHANMOQDA',
      livePspi: 'PSPI',
      liveHeartRate: 'Yurak',
      liveBlinks: 'Pirpirash',
      handsTracked: 'Qo‘l 21-nuqta aniqlandi',
      handBoxWaiting: 'Kameraga ochiq kaftingizni ko‘rsating',
      handBoxLocked: 'Kaft aniqlandi! Qimirlamay turing — 4–12 Gs mikro-titrash o‘lchanmoqda...',
      handBoxTitle: 'AVTO QO‘L ANIQLASH',
      vocalListening: '',
      vocalVoiced: '',
      vocalMicSkipped: '',
    },
    viewer3d: {
      title: '1:1 Jonli 3D Yuz va Jag‘ Egizagi',
      handTitle: '1:1 3D Qo‘l va Asab Egizagi',
      tabFace: 'Yuz',
      tabJaw: 'Jag‘',
      tabEyesLips: 'Ko‘z & Lab',
      tabHand: 'Qo‘l',
      tabCardio: 'Yurak / Umumiy',
      metricBadge: '478-NQ + TMJ YOYI',
      handMetricBadge: '21-NQ KAFT + 4–12Gs',
      awaitingScan: '1:1 3D Egizak uchun tayyor',
      awaitingSub: 'Yuzingizni kameraga to‘g‘rilang yoki "To‘liq sog‘liq skanerini boshlash" tugmasini bosing.',
      laserScanning: 'Biometrik lazerli 3D skanerlash faol',
      orbitHint: '360° surish • Masshtab',
      resetCamera: 'Tiklash',
      wireframe: 'Yuz qatlami',
      contours: 'Konturlar',
      activeLayerLabel: '3D Qatlam:',
      hotspotLegend: 'Faol diagnostik o‘choq',
      jawLegend: 'Pastki jag‘ yoyi, TMJ bo‘g‘imlari va iyak o‘qi',
      symmetryLegend: 'Simmetriya o‘qi',
      baselineLegend: 'Toza golografik sirt',
      layers: {
        pain: 'Og‘riq',
        jaw: 'Jag‘ / TMJ',
        neuro: 'Nevrologiya',
        mental: 'Stress / Bio-yosh',
        cardio: 'Yurak / Teri',
        ocular: 'Ko‘z',
      },
      pluginOverlays: {
        thermal: 'Termo / Qon oqimi',
        oral_lip: 'Lab va Og‘iz holati',
        ocular_eyelid: 'Ko‘z va Qovoq',
        edema: 'Shish / Edema',
        tremor: 'Tremor vektorlari',
      },
      pluginOff: 'Standart 3D',
    },
    triage: {
      bannerTitle: 'Umumiy holat',
      wellnessScore: 'Salomatlik indeksi',
      bioAgeLabel: 'Biologik yosh',
      levels: {
        optimal: 'A’lo / Me’yorda',
        stable: 'Barqaror',
        attention: 'E’tibor talab etiladi',
        urgent: 'Shifokor ko‘rigi zarur',
      },
      clickCardHint: 'Mos 3D modelni (Yuz, Jag‘/TMJ yoki Qo‘l) ko‘rish uchun quyidagi kartalardan birini bosing',
    },
    cards: {
      bioAge: {
        title: 'Biologik yosh va tetiklik',
      },
      jaw: {
        title: 'Jag‘ tuzilishi va tishlash muvozanati',
        deviation: 'Iyak markazi',
        symmetry: 'Jag‘ simmetriyasi',
        tmjStrain: 'Bo‘g‘im zo‘riqishi',
      },
      vocal: {
        title: 'Ovoz va nafas ravonligi',
        jitter: 'Ovoz titrashi',
        steadiness: 'Nafas ravonligi',
        pitch: 'Ovoz toni',
      },
      pain: {
        title: 'Bo‘yin, bel va bo‘g‘imlar',
        restingPspi: 'Tinch PSPI',
        peakPspi: 'Maksimal PSPI',
        neckSpike: 'Bo‘yin/Jag‘ ΔPSPI',
        armSpike: 'Qo‘l ΔPSPI',
        legSpike: 'Oyoq/Tizza ΔPSPI',
        handTremor: 'Qo‘l titrashi',
        sources: {
          none: 'Kuchli og‘riq refleksi aniqlanmadi',
          orofacial_head: 'Yuz va jag‘ mushaklari tarangligi',
          cervical_neck: 'Bo‘yin va jag‘ bo‘g‘imi og‘riq refleksi',
          upper_limb: 'Yelka / Qo‘l harakati og‘riq refleksi',
          lower_limb_lumbar: 'Oyoq / Tizza / Bel og‘riq refleksi',
        },
      },
      hand: {
        title: 'Qo‘l va barmoq asablari',
        stability: 'Asab barqarorligi',
        frequency: 'Mikro-titrash',
        drift: 'Qo‘l og‘ishi',
      },
      neuro: {
        title: 'Yuz va asab simmetriyasi',
        overallDiff: 'Umumiy Ch/O‘ farq',
        smileDiff: 'Tabassum (Zygomaticus)',
        browDiff: 'Qosh (Frontalis)',
        restingDroop: 'Tinch lab burchagi',
        affectedSide: 'Tomon',
      },
      mental: {
        title: 'Charchoq, stress va biologik yosh',
        stressBurnout: 'Stress / Toliqish',
        vibraEnergy: 'Vibra energiya',
        dominantFreq: 'Asosiy chastota',
        vestibular: 'Vestibulyar muvozanat',
        emotionalStability: 'Emotsional barqarorlik',
        grades: {
          calm: 'Xotirjam va barqaror',
          mild_tension: 'Yengil asab-mushak tarangligi',
          moderate_stress: 'O‘rtacha stress yuklamasi',
          high_burnout: 'Yuqori stress / charchoq',
        },
      },
      cardio: {
        title: 'Yurak, teri va kislorod ta’minoti',
        heartRate: 'rPPG Yurak urishi',
        hrvStress: 'HRV Stress',
        rmssd: 'HRV RMSSD',
        skinPerfusion: 'Teri va lab rangi',
        perfusionStates: {
          normal: 'Teri va lab qon aylanishi sog‘lom',
          pallor: 'Yengil charchoq oqarishi',
          flush: 'Yuzda qon aylanishi faollashgan',
        },
      },
      ocular: {
        title: 'Ko‘zlar va ekran charchog‘i',
        anisocoria: 'Qorachiq Ch/O‘ farqi',
        pupilReflex: 'Qorachiq refleksi',
        gazeStability: 'Nigoh barqarorligi',
        saccadeLatency: 'Nigoh kechikishi',
        blinkRate: 'Pirpirash',
        symmetricPupils: 'Simmetrik (me’yor)',
        asymmetricPupils: 'Anizokoriya tekshiruvi',
        nystagmusStates: {
          none: 'Barqaror nigoh (nistagm yo‘q)',
          mild_oscillation: 'Yengil mikro-tebranish',
          suspected: 'Nigoh beqarorligi aniqlandi',
        },
      },
    },
    neuroGrades: {
      normal: {
        label: 'Me’yor (<7%)',
        summary: 'VII juft yuz nervi ikki tomonlama simmetrik ishlamoqda.',
      },
      mild: {
        label: 'Yengil farq (7–15%)',
        summary: 'Biroz mimik farq; individual yuz tuzilishi bilan solishtiring.',
      },
      moderate: {
        label: 'O‘rtacha xavf (15–25%)',
        summary: 'Sezilarli bir tomonlama mushak sustligi; nevrolog ko‘rigi tavsiya etiladi.',
      },
      high: {
        label: 'Yuqori xavf (>25%)',
        summary: 'Yaqqol gemifatsial assimmetriya; shoshilinch insult/parez tekshiruvi zarur.',
      },
    },
    neuroPatterns: {
      normal: 'Yuqori va pastki yuz simmetrik innervatsiyasi',
      central_upper_sparing: 'Peshona saqlangan pastki yuz sustligi (Markaziy tip)',
      peripheral_hemifacial: 'Yuqori + pastki yuz sustligi (Periferik Bell tipi)',
      focal_mild: 'Mahalliy harakat farqi',
      leftSide: 'Chap tomon',
      rightSide: 'O‘ng tomon',
      symmetric: 'Simmetrik',
    },
    report: {
      title: 'Yagona Multi-Modal Biometrik Hisobot',
      llmSectionTitle: 'Sodda va Tushunarli Sog‘liq Xulosasi hamda Tavsiyalar',
      generateAiReport: 'AI xulosani yangilash',
      generatingAi: 'Sog‘lig‘ingiz haqida sodda va tushunarli xulosa yozilmoqda...',
      aiErrorTitle: 'Oflayn tahlil faol',
      offlineFallbackBadge: 'Tushunarli Sog‘liq Yo‘riqnomasi',
      offlineCalmNotice: 'Oflayn tahlil rejimi faol — barcha 7-bosqichli ko‘rsatkichlar aniq hisoblandi',
      configureApiHint: 'Ixtiyoriy: bulutli AI tahlili uchun API Sozlamalarida istalgan kalitni ulashingiz mumkin.',
      doctorDrawerTitle: 'Shifokorlar uchun aniq tashxis va klinik raqamlar',
      doctorDrawerSub: 'Differensial tashxis ehtimolliklari (%), PSPI, Sagittal iyak mm, RMSSD, 4–12 Gs FFT va FACS AU',
      exportPdf: 'PDF yuklash',
      exportCsv: 'CSV eksport',
      exportingPdf: 'PDF tayyorlanmoqda...',
      engineHybrid: 'Py-Feat + Human + MediaPipe',
      engineFallback: 'Human + MediaPipe 60FPS',
      privacyNotice: 'Maxfiylik kafolati: Rasm saqlanmaydi — faqat 128-o‘lchamli raqamli vektor va ko‘rsatkichlar saqlanadi.',
    },
    settings: {
      title: 'Universal AI Avto-Ulanish',
      subtitle: 'Istalgan API kalitni bir marta joylang — tizim ishlaydigan bepul/tezkor modelni o‘zi topib ulanadi.',
      providerLabel: 'AI Provayder',
      modelLabel: 'Modelni tanlash',
      customModelToggle: 'Maxsus Model ID',
      customModelPlaceholder: 'masalan: gemini-2.5-flash',
      recommendedTag: 'Tavsiya etiladi',
      fetchModels: 'Modellarni yuklash',
      fetchingModels: 'Yuklanmoqda...',
      modelsLoadedCount: 'ta model aniqlandi',
      apiKeyLabel: 'Universal API Kalit',
      apiKeyPlaceholder: 'Istalgan kalitni joylang (AIza... / AQ.... / sk-... / gsk_... / sk-or-...)',
      autoDetectHint: 'Google Gemini (AIza / AQ), OpenAI, Claude, Groq, OpenRouter, DeepSeek va Mistral kalitlarini avtomatik taniydi.',
      connectAndSave: 'Ulash va Saqlash',
      connecting: 'Ishlaydigan model qidirilmoqda...',
      disconnect: 'Uzish',
      connectedBadge: 'Ulangan',
      connectedToast: 'AI muvaffaqiyatli ulandi!',
      disconnectedToast: 'API kalit uzildi',
      testConnection: 'Ulanishni tekshirish',
      testingConnection: 'Tekshirilmoqda...',
      testSuccess: 'Muvaffaqiyatli ulandi',
      testFailed: 'Ulanish xatosi',
      enterKeyFirst: 'Avval API kalitni kiriting.',
      privacyNote: 'Faqat raqamli ko‘rsatkichlar (PSPI, jag‘ %, ovoz %, vibra Gs, puls, qorachiq) yuboriladi.',
      save: 'Saqlash',
      clearKey: 'O‘chirish',
      close: 'Yopish',
    },
    history: {
      title: 'Bemor Tekshiruvlari Tarixi',
      subtitle: 'Ma’lumotlar bazasida saqlangan tekshiruvlar — PDF yuklab olish, 3D ko‘rish va o‘chirish.',
      empty: 'Hozircha tekshiruvlar yo‘q. Birinchi tahlil uchun "To‘liq sog‘liq skanerini boshlash" tugmasini bosing.',
      searchPlaceholder: 'Bemor ismi yoki ID bo‘yicha qidirish...',
      exportAllCsv: 'Barchasini CSV yuklash',
      clearAll: 'Barchasini tozalash',
      loadScan: 'Hisobotni ochish',
      openReport: 'Hisobotni ochish',
      downloadPdf: 'PDF yuklash',
      deleteRecord: 'O‘chirish',
      columns: {
        date: 'Sana va vaqt',
        patient: 'Bemor',
        triage: 'Holat',
        primaryMetric: 'Asosiy natijalar',
        engine: 'Tizim',
        actions: 'Amal',
      },
    },
  },
};
