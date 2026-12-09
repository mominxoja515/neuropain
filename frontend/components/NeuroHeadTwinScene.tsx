'use client';

import React, { useEffect, useMemo, useRef, useState } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import {
  Annotation3D,
  DepthNormalReliefMaps,
  DiagnosticLayer,
  DiagnosticResult,
  FrozenFace3DSnapshot,
  Language,
  PersonalizedFaceAnatomy3D,
  PhysiologicalOverlayPluginMode,
  Point3D,
  ThemeMode,
} from '@/types/diagnostic';
import { ARKIT_52_NAMES } from '@/lib/OneEuroFilter';
import { buildAnatomicalEarGeometry } from '@/lib/earAnalysis';
import {
  buildCraniumShellGeometry,
  buildEyeballGeometry,
  buildMouthCavityGeometry,
  buildNeckGeometry,
  buildTeethArchGeometry,
  buildTongueGeometry,
  createCraniumShaderMaterial,
  createEyeballShaderMaterial,
  createTongueShaderMaterial,
} from '@/lib/faceAnatomyMeshes';
import {
  computeShapeFitConfidence,
  computeWebcamVerticalFovDeg,
  ensureVolumetricFaceDepth,
} from '@/lib/faceMeshTexturing';
import {
  buildSingleLayer3DVisuals,
  canonicalize3DFaceLandmarks,
  clamp,
} from '@/lib/facialMath';
import { buildPluginOverlayVisuals } from '@/plugins/BioFace3DPlugin';
import {
  Calibrated3DMMMesh,
  HybridFaceTracker,
  HybridTrackingMode,
  LiveDepthStreamClient,
  UnifiedHeadPoseRefData,
} from '@/lib/hybridFaceTracker';
import {
  BASE_FACE_VERTICES,
  CRANIAL_TOTAL_VERTS,
  MANDIBLE_ARCH_CHAIN,
  SAGITTAL_PROFILE_CHAIN,
  SAGITTAL_SYMMETRY_CHAIN,
  TOTAL_MEDIAPIPE_VERTICES,
  buildModularFaceTopology,
  computeLiveSmoothNormals,
  updateSubdividedFaceBuffers,
} from '@/lib/face3d/faceTopologyModule';
import {
  BS_IDX,
  FaceTrackingController,
  createRigidSkullBasis,
} from '@/lib/face3d/faceTrackingModule';
import { FaceTextureModule } from '@/lib/face3d/faceTextureModule';
import {
  createEarSkinShaderMaterial,
  createModularFaceSkinMaterial,
  createModularShaderPlaceholders,
  updateLiveSkinCanvasAndSampleTone,
} from '@/lib/face3d/faceShaderModule';
import {
  updateClinicalOverlayGeometries,
  updateFacialAnatomyMeshes,
} from '@/lib/face3d/faceAnatomyModule';
import {
  ARKIT_HEAD_MODEL_URL,
  ArkitHeadDriver,
  DEFAULT_IRIS_COLOR_HEX,
  IdleAnimationController,
  PUPIL_RADIUS_BRIGHT,
  PUPIL_RADIUS_DIM,
  USE_LEGACY_MESH,
  loadArkitHeadModel,
  type LoadedArkitHeadAsset,
} from '@/lib/face3d/arkitHeadModule';
import { applyShapeSpecToArkitAsset } from '@/lib/avatar/shapeFit';
import { ExtraMorphDriver } from '@/lib/avatar/extraMorphs';
import { evaluateAvatarSafetyNet, type AvatarProfile, type HairPreset } from '@/lib/avatar/profileStore';
import { avatarDebugStore } from '@/lib/avatar/avatarDebug';
import { perfProfiler, type QualityTier } from '@/lib/perfProfiler';

export const NORMAL_RECOMPUTE_STRIDE = 3;
export const MAX_THREE_PIXEL_RATIO = 1.5;
export const HIGH_QUALITY_PIXEL_RATIO = 1.25;
export const MED_QUALITY_PIXEL_RATIO = 1.0;
export const LOW_QUALITY_PIXEL_RATIO = 0.85;
export const QUALITY_DOWNGRADE_FPS = 24;
export const QUALITY_DOWNGRADE_HOLD_SEC = 2.0;
export const QUALITY_UPGRADE_FPS = 40;
export const QUALITY_UPGRADE_HOLD_SEC = 5.0;
export const FPS_MOVING_WINDOW_MS = 2000;
const QUALITY_TIER_ORDER: QualityTier[] = ['Q3_ULTRA', 'Q2_HIGH', 'Q1_MED', 'Q0_LOW'];

export type TwinSurfaceMode = 'skin' | 'wireframe';

export interface GizmoAxisRefs {
  lineX: SVGLineElement | null;
  lineY: SVGLineElement | null;
  lineZ: SVGLineElement | null;
  labelX: SVGTextElement | null;
  labelY: SVGTextElement | null;
  labelZ: SVGTextElement | null;
}

export interface ThreeSceneContext {
  gl: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.Camera;
}

export interface LiveTwinTelemetry {
  fitConfidencePct: number;
  hybridMode: HybridTrackingMode;
  wsConnected: boolean;
  headYawDeg: number;
  qualityTier: QualityTier;
  headMode: 'arkit_glb' | 'legacy_mesh';
}

export interface ProjectedCallout2D {
  id: string;
  title: string;
  detail: string;
  severity: 'critical' | 'warning' | 'info';
  anchorUV: [number, number];
  elbowUV: [number, number];
  labelUV: [number, number];
  side: 'left' | 'right';
}

export interface NeuroHeadTwinSceneProps {
  scanPhase: 'idle' | 'scanning' | 'analyzing' | 'complete';
  liveLandmarksRef: React.MutableRefObject<Point3D[]>;
  liveBlendshapesRef?: React.MutableRefObject<Record<string, number>>;
  liveVideoAspectRef?: React.MutableRefObject<number>;
  liveVideoElementRef?: React.MutableRefObject<HTMLVideoElement | null>;
  liveLightingLumRef?: React.MutableRefObject<number>;
  liveUnifiedPoseRef?: React.MutableRefObject<UnifiedHeadPoseRefData>;
  capturedFaceTexture?: { imageBase64: string; landmarks: Point3D[] } | null;
  calibrated3DMM?: Calibrated3DMMMesh | null;
  depthRelief?: DepthNormalReliefMaps | null;
  frozenSnapshot?: FrozenFace3DSnapshot | null;
  personalizedAnatomy?: PersonalizedFaceAnatomy3D | null;
  result: DiagnosticResult | null;
  activeLayer: DiagnosticLayer;
  lang: Language;
  surfaceMode: TwinSurfaceMode;
  showVectors: boolean;
  replayExpressions: boolean;
  zDepthGain: number;
  theme: ThemeMode;
  pluginOverlay?: PhysiologicalOverlayPluginMode | null;
  focusRegion?: 'full' | 'eyes_lips' | 'jaw';
  sceneCtxRef: React.MutableRefObject<ThreeSceneContext | null>;
  gizmoRefs: React.MutableRefObject<GizmoAxisRefs>;
  telemetryRef: React.MutableRefObject<LiveTwinTelemetry>;
  hybridTrackerRef: React.MutableRefObject<HybridFaceTracker | null>;
  depthStreamRef: React.MutableRefObject<LiveDepthStreamClient | null>;
  liveDepthMapsRef: React.MutableRefObject<DepthNormalReliefMaps | null>;
  liveDepthVersionRef: React.MutableRefObject<number>;
  liveBackendSkinRgbRef: React.MutableRefObject<[number, number, number] | null>;
  frozenCaptureFnRef: React.MutableRefObject<(() => FrozenFace3DSnapshot | null) | null>;
  textureResetSignal?: number;
  avatarProfile?: AvatarProfile | null;
  hairPresetOverride?: HairPreset | null;
  hairColorOverride?: string | null;
  externalArkitAssetRef?: React.MutableRefObject<LoadedArkitHeadAsset | null>;
}

/**
 * Modular 5-Pipeline 1:1 Photorealistic 3D Digital Twin Scene:
 *  1. `faceTopologyModule` — 100%-outward 3,408-tri subdivided mesh + 0.025ms exact live smooth normals.
 *  2. `faceTrackingModule` — Rigid upper-cranial anchor (zero jaw/Box3 bounce!), rigid inter-canthal scale
 *                            (zero iris blink pumping!), deadband OneEuroFilter (zero drift, 1:1 motion).
 *  3. `faceTextureModule`  — Pure-sRGB 512x512 clean atlas + calibrated 0ms hand-occlusion shield.
 *  4. `faceShaderModule`   — Dual-source 60 FPS live + clean atlas GLSL skin shader (10 attributes <= 16).
 *  5. `faceAnatomyModule`  — Ears, recessed eyeballs, inner mouth, teeth, tongue & clinical overlays.
 */
export default function NeuroHeadTwinScene({
  scanPhase,
  liveLandmarksRef,
  liveBlendshapesRef,
  liveVideoAspectRef,
  liveVideoElementRef,
  liveLightingLumRef,
  liveUnifiedPoseRef,
  capturedFaceTexture,
  calibrated3DMM,
  depthRelief,
  frozenSnapshot,
  personalizedAnatomy,
  result,
  activeLayer,
  lang,
  surfaceMode,
  showVectors,
  replayExpressions,
  zDepthGain,
  theme,
  pluginOverlay,
  focusRegion = 'full',
  sceneCtxRef,
  gizmoRefs,
  telemetryRef,
  hybridTrackerRef,
  depthStreamRef,
  liveDepthMapsRef,
  liveDepthVersionRef,
  liveBackendSkinRgbRef,
  frozenCaptureFnRef,
  textureResetSignal = 0,
  avatarProfile = null,
  hairPresetOverride = null,
  hairColorOverride = null,
  externalArkitAssetRef,
}: NeuroHeadTwinSceneProps) {
  void calibrated3DMM;

  const { camera, gl, scene } = useThree();

  // Module 1: Canonical 1-level subdivided topology (1,808 verts, 3,408 outward tris)
  const topo = useMemo(() => buildModularFaceTopology(), []);
  // Module 2: Rigid upper-cranial tracking & deadband OneEuroFilter controller
  const tracker = useMemo(() => new FaceTrackingController(), []);
  const skullBasis = useMemo(() => createRigidSkullBasis(), []);
  // Primary Step 2 ARKit-52 Rigged Head Driver (CIELAB 2s EMA + facialTransformationMatrix + 52 morphs)
  const arkitDriver = useMemo(() => new ArkitHeadDriver(), []);
  const extraMorphDriver = useMemo(() => new ExtraMorphDriver(), []);
  const idleController = useMemo(() => new IdleAnimationController(), []);
  const neutralBsScratch = useMemo(() => new Float32Array(ARKIT_52_NAMES.length), []);
  const backendCheekReliefRef = useRef<[number, number] | null>(null);
  const depthCheekBaselineRef = useRef<[number, number] | null>(null);
  const depthCheekCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const lastSolverHudMsRef = useRef<number>(0);
  const prevYawForStillnessRef = useRef<number>(0);
  const arkitAssetRef = useRef<LoadedArkitHeadAsset | null>(null);
  const arkitMountRef = useRef<THREE.Group | null>(null);
  const [arkitReady, setArkitReady] = useState(false);
  const getProfileLayerKey = () => {
    const t = avatarDebugStore.state.layerToggles;
    return `${t.shape ? 1 : 0}${t.atlas ? 1 : 0}${t.hair ? 1 : 0}${t.eyePersonalization ? 1 : 0}`;
  };
  const [layerToggleKey, setLayerToggleKey] = useState(getProfileLayerKey);

  useEffect(() => {
    return avatarDebugStore.subscribe(() => {
      const next = getProfileLayerKey();
      setLayerToggleKey((prev) => (prev === next ? prev : next));
    });
  }, []);

  // Pre-allocated zero-GC typed buffers
  const buffers = useMemo(() => {
    const sv = topo.subVertexCount;
    const basePos = new Float32Array(TOTAL_MEDIAPIPE_VERTICES * 3);
    const contPos = new Float32Array(TOTAL_MEDIAPIPE_VERTICES * 3);
    const baseNormals = new Float32Array(TOTAL_MEDIAPIPE_VERTICES * 3);
    const baseLiveUV = new Float32Array(TOTAL_MEDIAPIPE_VERTICES * 2);
    const baseCleanUV = new Float32Array(TOTAL_MEDIAPIPE_VERTICES * 2);
    const baseDepthUV = new Float32Array(TOTAL_MEDIAPIPE_VERTICES * 2);
    const baseOverlayRGBA = new Float32Array(TOTAL_MEDIAPIPE_VERTICES * 4);

    const subPos = new Float32Array(sv * 3);
    const subNormals = new Float32Array(sv * 3);
    const subLiveUV = new Float32Array(sv * 2);
    const subCleanUV = new Float32Array(sv * 2);
    const subDepthUV = new Float32Array(sv * 2);
    const subOverlayRGBA = new Float32Array(sv * 4);

    for (let i = 0; i < sv; i++) {
      subNormals[i * 3 + 2] = 1.0;
      subLiveUV[i * 2] = 0.5;
      subLiveUV[i * 2 + 1] = 0.5;
      subCleanUV[i * 2] = 0.5;
      subCleanUV[i * 2 + 1] = 0.5;
      subDepthUV[i * 2] = 0.5;
      subDepthUV[i * 2 + 1] = 0.5;
    }
    for (let i = 0; i < TOTAL_MEDIAPIPE_VERTICES; i++) {
      baseNormals[i * 3 + 2] = 1.0;
      baseLiveUV[i * 2] = 0.5;
      baseLiveUV[i * 2 + 1] = 0.5;
      baseCleanUV[i * 2] = 0.5;
      baseCleanUV[i * 2 + 1] = 0.5;
      baseDepthUV[i * 2] = 0.5;
      baseDepthUV[i * 2 + 1] = 0.5;
    }
    return {
      basePos,
      contPos,
      baseNormals,
      baseLiveUV,
      baseCleanUV,
      baseDepthUV,
      baseOverlayRGBA,
      subPos,
      subNormals,
      subLiveUV,
      subCleanUV,
      subDepthUV,
      subOverlayRGBA,
    };
  }, [topo.subVertexCount]);

  // Module 3 & 4: Pure-sRGB Clean Texture Baker + Dual-Source Photographic Skin Shader
  const placeholders = useMemo(() => createModularShaderPlaceholders(), []);
  const textureModule = useMemo(
    () => new FaceTextureModule(topo.baseTrianglesRaw, placeholders),
    [placeholders, topo.baseTrianglesRaw]
  );
  const faceShaderMat = useMemo(
    () => createModularFaceSkinMaterial(placeholders, theme === 'dark'),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [placeholders]
  );
  const earShaderMat = useMemo(
    () => createEarSkinShaderMaterial(theme === 'dark'),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    []
  );
  const craniumShaderMat = useMemo(
    () => createCraniumShaderMaterial(theme === 'dark'),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    []
  );
  const rightEyeballShaderMat = useMemo(() => createEyeballShaderMaterial(DEFAULT_IRIS_COLOR_HEX), []);
  const leftEyeballShaderMat = useMemo(() => createEyeballShaderMaterial(DEFAULT_IRIS_COLOR_HEX), []);
  const tongueShaderMat = useMemo(() => createTongueShaderMaterial(), []);
  const teethMat = useMemo(
    () =>
      new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.26,
        metalness: 0.03,
        side: THREE.FrontSide,
      }),
    []
  );
  const mouthCavityMat = useMemo(
    () => new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide }),
    []
  );

  // Module 5: Anatomical Sub-Geometries (Solid Cranium + Neck + Smooth Ears + Oral Cavity + Teeth + Tongue + Eyes)
  const craniumGeom = useMemo(() => buildCraniumShellGeometry(), []);
  const neckGeom = useMemo(() => buildNeckGeometry(), []);
  const rightEarGeom = useMemo(() => buildAnatomicalEarGeometry('right'), []);
  const leftEarGeom = useMemo(() => buildAnatomicalEarGeometry('left'), []);
  const mouthCavityGeom = useMemo(() => buildMouthCavityGeometry(), []);
  const upperTeethGeom = useMemo(() => buildTeethArchGeometry('upper'), []);
  const lowerTeethGeom = useMemo(() => buildTeethArchGeometry('lower'), []);
  const tongueGeom = useMemo(() => buildTongueGeometry(), []);
  const eyeballGeom = useMemo(() => buildEyeballGeometry(), []);

  // Pre-allocated index buffers for zero-GC Quality Scaling (Q3/Q2 = 3,408 tris subdivided; Q1/Q0 = 852 base tris)
  const subIndexAttr = useMemo(() => new THREE.BufferAttribute(topo.subTrianglesOutward, 1), [topo.subTrianglesOutward]);
  const baseIndexAttr = useMemo(() => new THREE.BufferAttribute(topo.baseTrianglesOutward, 1), [topo.baseTrianglesOutward]);

  // Main Subdivided 1-Level GPU Surface Geometry (1,808 verts, 3,408 outward tris, ONLY 10 attributes!)
  const surfaceGeom = useMemo(() => {
    const g = new THREE.BufferGeometry();
    const posAttr = new THREE.BufferAttribute(buffers.subPos, 3);
    posAttr.setUsage(THREE.DynamicDrawUsage);
    const normAttr = new THREE.BufferAttribute(buffers.subNormals, 3);
    normAttr.setUsage(THREE.DynamicDrawUsage);
    const uvAttr = new THREE.BufferAttribute(buffers.subLiveUV, 2);
    uvAttr.setUsage(THREE.DynamicDrawUsage);
    const cleanUvAttr = new THREE.BufferAttribute(buffers.subCleanUV, 2);
    cleanUvAttr.setUsage(THREE.DynamicDrawUsage);
    const depthUvAttr = new THREE.BufferAttribute(buffers.subDepthUV, 2);
    depthUvAttr.setUsage(THREE.DynamicDrawUsage);
    const ovAttr = new THREE.BufferAttribute(buffers.subOverlayRGBA, 4);
    ovAttr.setUsage(THREE.DynamicDrawUsage);

    g.setAttribute('position', posAttr);
    g.setAttribute('normal', normAttr);
    g.setAttribute('uv', uvAttr);
    g.setAttribute('aCleanUv', cleanUvAttr);
    g.setAttribute('aDepthUv', depthUvAttr);
    g.setAttribute('aOverlayColor', ovAttr);
    g.setAttribute('aMaskA', new THREE.BufferAttribute(topo.maskA, 4));
    g.setAttribute('aMaskB', new THREE.BufferAttribute(topo.maskB, 4));
    g.setAttribute('aLipNosePack', new THREE.BufferAttribute(topo.lipNosePack, 4));
    g.setAttribute('aExprMasks', new THREE.BufferAttribute(topo.exprMasks, 4));
    g.setIndex(subIndexAttr);
    return g;
  }, [buffers, subIndexAttr, topo]);

  // Contour, Wireframe & Clinical Overlay Geometries
  const wireGeom = useMemo(() => {
    const g = new THREE.BufferGeometry();
    const attr = new THREE.BufferAttribute(buffers.contPos, 3);
    attr.setUsage(THREE.DynamicDrawUsage);
    g.setAttribute('position', attr);
    g.setIndex(new THREE.BufferAttribute(topo.wireframeIndices, 1));
    return g;
  }, [buffers.contPos, topo.wireframeIndices]);

  const contourGeom = useMemo(() => {
    const g = new THREE.BufferGeometry();
    const attr = new THREE.BufferAttribute(buffers.contPos, 3);
    attr.setUsage(THREE.DynamicDrawUsage);
    g.setAttribute('position', attr);
    g.setIndex(new THREE.BufferAttribute(topo.featureContourIndices, 1));
    return g;
  }, [buffers.contPos, topo.featureContourIndices]);

  const eyeContourGeom = useMemo(() => {
    const g = new THREE.BufferGeometry();
    const attr = new THREE.BufferAttribute(buffers.contPos, 3);
    attr.setUsage(THREE.DynamicDrawUsage);
    g.setAttribute('position', attr);
    g.setIndex(new THREE.BufferAttribute(topo.eyeContourIndices, 1));
    return g;
  }, [buffers.contPos, topo.eyeContourIndices]);

  const cranialHaloGeom = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(CRANIAL_TOTAL_VERTS * 3), 3));
    g.setIndex(new THREE.BufferAttribute(topo.cranialHaloIndices, 1));
    return g;
  }, [topo.cranialHaloIndices]);

  const mandibleArchGeom = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(MANDIBLE_ARCH_CHAIN.length * 3), 3));
    return g;
  }, []);

  const symmetryAxisGeom = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute(
      'position',
      new THREE.BufferAttribute(new Float32Array((SAGITTAL_SYMMETRY_CHAIN.length + 2) * 3), 3)
    );
    return g;
  }, []);

  const jawMidlineRefGeom = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(4 * 3), 3));
    return g;
  }, []);

  const sagittalProfileGeom = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(SAGITTAL_PROFILE_CHAIN.length * 3), 3));
    return g;
  }, []);

  const sagittalChinDepthVecGeom = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * 3), 3));
    return g;
  }, []);

  const occlusalPlaneGeom = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(2 * 3), 3));
    return g;
  }, []);

  const mandibleArchObj = useMemo(() => {
    const line = new THREE.Line(
      mandibleArchGeom,
      new THREE.LineBasicMaterial({
        color: activeLayer === 'jaw' ? '#f59e0b' : theme === 'dark' ? '#38bdf8' : '#0284C7',
        transparent: true,
        opacity: activeLayer === 'jaw' ? 0.94 : 0.42,
      })
    );
    line.renderOrder = 12;
    return line;
  }, [activeLayer, mandibleArchGeom, theme]);

  const symmetryLineObj = useMemo(() => {
    const line = new THREE.Line(
      symmetryAxisGeom,
      new THREE.LineBasicMaterial({
        color: theme === 'dark' ? '#38bdf8' : '#0284C7',
        transparent: true,
        opacity: 0.92,
        depthTest: false,
      })
    );
    line.renderOrder = 18;
    return line;
  }, [symmetryAxisGeom, theme]);

  const jawMidlineObj = useMemo(() => {
    const line = new THREE.Line(
      jawMidlineRefGeom,
      new THREE.LineBasicMaterial({ color: '#f59e0b', transparent: true, opacity: 0.95, depthTest: false })
    );
    line.renderOrder = 22;
    return line;
  }, [jawMidlineRefGeom]);

  const occlusalPlaneObj = useMemo(() => {
    const line = new THREE.Line(
      occlusalPlaneGeom,
      new THREE.LineBasicMaterial({ color: '#38bdf8', transparent: true, opacity: 0.9, depthTest: false })
    );
    line.renderOrder = 21;
    return line;
  }, [occlusalPlaneGeom]);

  const sagittalProfileObj = useMemo(() => {
    const line = new THREE.Line(
      sagittalProfileGeom,
      new THREE.LineBasicMaterial({ color: '#38bdf8', transparent: true, opacity: 0.92, depthTest: false })
    );
    line.renderOrder = 23;
    return line;
  }, [sagittalProfileGeom]);

  const sagittalDepthVecObj = useMemo(() => {
    const line = new THREE.Line(
      sagittalChinDepthVecGeom,
      new THREE.LineBasicMaterial({ color: '#f59e0b', transparent: true, opacity: 0.94, depthTest: false })
    );
    line.renderOrder = 24;
    return line;
  }, [sagittalChinDepthVecGeom]);

  // Scene refs
  const headGroupRef = useRef<THREE.Group | null>(null);
  const craniumMeshRef = useRef<THREE.Mesh | null>(null);
  const neckMeshRef = useRef<THREE.Mesh | null>(null);
  const rightEarMeshRef = useRef<THREE.Mesh | null>(null);
  const leftEarMeshRef = useRef<THREE.Mesh | null>(null);
  const mouthCavityMeshRef = useRef<THREE.Mesh | null>(null);
  const upperTeethRef = useRef<THREE.Mesh | null>(null);
  const lowerTeethRef = useRef<THREE.Mesh | null>(null);
  const tongueRef = useRef<THREE.Mesh | null>(null);
  const rightEyeballRef = useRef<THREE.Mesh | null>(null);
  const leftEyeballRef = useRef<THREE.Mesh | null>(null);
  const wireMatRef = useRef<THREE.LineBasicMaterial | null>(null);
  const laserGroupRef = useRef<THREE.Group | null>(null);
  const rightCondyleRef = useRef<THREE.Mesh | null>(null);
  const leftCondyleRef = useRef<THREE.Mesh | null>(null);
  const chinMarkerRef = useRef<THREE.Mesh | null>(null);
  const calloutDotRefs = useRef<Array<THREE.Mesh | null>>([]);
  const calloutHaloRefs = useRef<Array<THREE.Mesh | null>>([]);
  const calloutTipRefs = useRef<Array<THREE.Mesh | null>>([]);
  const pluginTipRefs = useRef<Array<THREE.Mesh | null>>([]);

  // Runtime state refs (zero React re-renders during 60 FPS loop!)
  const timeRef = useRef(0);
  const frameIndexRef = useRef(0);
  const qualityTierIdxRef = useRef(0); // 0=Q3_ULTRA, 1=Q2_HIGH, 2=Q1_MED, 3=Q0_LOW
  const lowFpsAccumSecRef = useRef(0);
  const highFpsAccumSecRef = useRef(0);
  const frameTimestampsRef = useRef<number[]>([]);
  const prevWallMsRef = useRef(0);
  const movingAvgFpsRef = useRef(30);
  const envTexRef = useRef<THREE.Texture | null>(null);
  const hadPersonalAtlasRef = useRef(false);
  const lastAppliedTierIdxRef = useRef(-1);
  const lastFovDegRef = useRef(0);
  const lastFitComputeMsRef = useRef(0);
  const lastOfflineToneMsRef = useRef(0);
  const lastCanonicalFreezeMsRef = useRef(0);
  const lastOverlayNonZeroRef = useRef(false);
  const frozenCanonicalLandmarksRef = useRef<Point3D[] | null>(null);
  const skinToneRgbRef = useRef<[number, number, number]>([0.82, 0.65, 0.55]);
  const tinySkinCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // GPU Texture refs
  const liveVideoTexRef = useRef<THREE.VideoTexture | null>(null);
  const liveVideoTexElRef = useRef<HTMLVideoElement | null>(null);
  const frozenSkinTexRef = useRef<THREE.Texture | null>(null);
  const depthTexRef = useRef<THREE.Texture | null>(null);
  const normalTexRef = useRef<THREE.Texture | null>(null);
  const activeDepthBoundsRef = useRef<[number, number, number, number] | null>(null);
  const appliedLiveDepthVerRef = useRef(-1);
  const loadingLiveDepthVerRef = useRef(-1);

  // Scratch vectors
  const projVec = useMemo(() => new THREE.Vector3(), []);
  const gizmoInvQuat = useMemo(() => new THREE.Quaternion(), []);
  const gizmoVecX = useMemo(() => new THREE.Vector3(), []);
  const gizmoVecY = useMemo(() => new THREE.Vector3(), []);
  const gizmoVecZ = useMemo(() => new THREE.Vector3(), []);
  const laserSweepColor = useMemo(() => new THREE.Color('#22d3ee'), []);
  const crimsonHotspotColor = useMemo(() => new THREE.Color('#dc2626'), []);
  const pluginColorObj = useMemo(() => new THREE.Color(), []);
  const holoWireColorObj = useMemo(
    () => new THREE.Color(theme === 'dark' ? '#38bdf8' : '#0284C7'),
    [theme]
  );
  const replayBsScratch = useMemo<Record<string, number>>(() => ({}), []);

  // Resource disposal on unmount
  useEffect(() => {
    return () => {
      faceShaderMat.dispose();
      earShaderMat.dispose();
      craniumShaderMat.dispose();
      rightEyeballShaderMat.dispose();
      leftEyeballShaderMat.dispose();
      tongueShaderMat.dispose();
      teethMat.dispose();
      mouthCavityMat.dispose();
      surfaceGeom.dispose();
      craniumGeom.dispose();
      neckGeom.dispose();
      wireGeom.dispose();
      contourGeom.dispose();
      eyeContourGeom.dispose();
      cranialHaloGeom.dispose();
      mandibleArchGeom.dispose();
      symmetryAxisGeom.dispose();
      jawMidlineRefGeom.dispose();
      sagittalProfileGeom.dispose();
      sagittalChinDepthVecGeom.dispose();
      occlusalPlaneGeom.dispose();
      rightEarGeom.dispose();
      leftEarGeom.dispose();
      mouthCavityGeom.dispose();
      upperTeethGeom.dispose();
      lowerTeethGeom.dispose();
      tongueGeom.dispose();
      eyeballGeom.dispose();
      textureModule.dispose();
      placeholders.depthTex.dispose();
      placeholders.normalTex.dispose();
      placeholders.skinTex.dispose();
      depthTexRef.current?.dispose();
      normalTexRef.current?.dispose();
      liveVideoTexRef.current?.dispose();
      frozenSkinTexRef.current?.dispose();
    };
  }, [
    contourGeom,
    cranialHaloGeom,
    craniumGeom,
    craniumShaderMat,
    earShaderMat,
    eyeContourGeom,
    eyeballGeom,
    faceShaderMat,
    jawMidlineRefGeom,
    leftEarGeom,
    leftEyeballShaderMat,
    lowerTeethGeom,
    mandibleArchGeom,
    mouthCavityGeom,
    mouthCavityMat,
    neckGeom,
    occlusalPlaneGeom,
    placeholders,
    rightEarGeom,
    rightEyeballShaderMat,
    sagittalChinDepthVecGeom,
    sagittalProfileGeom,
    surfaceGeom,
    symmetryAxisGeom,
    teethMat,
    textureModule,
    tongueGeom,
    tongueShaderMat,
    upperTeethGeom,
    wireGeom,
  ]);

  useEffect(() => {
    if (focusRegion === 'eyes_lips') {
      camera.position.set(0, 0.05, 2.55);
    } else if (focusRegion === 'jaw') {
      camera.position.set(0, -0.10, 2.70);
    } else {
      camera.position.set(0, 0, 3.35);
    }
    camera.updateProjectionMatrix();
  }, [camera, focusRegion]);

  useEffect(() => {
    sceneCtxRef.current = { gl, scene, camera };
  }, [gl, scene, camera, sceneCtxRef]);

  // Step 2: Soft studio IBL environment map via PMREMGenerator + RoomEnvironment (zero external HDR download)
  useEffect(() => {
    let pmrem: THREE.PMREMGenerator | null = null;
    let roomEnv: RoomEnvironment | null = null;
    let envRt: THREE.WebGLRenderTarget | null = null;
    try {
      pmrem = new THREE.PMREMGenerator(gl);
      pmrem.compileEquirectangularShader();
      roomEnv = new RoomEnvironment();
      envRt = pmrem.fromScene(roomEnv, 0.04);
      envTexRef.current = envRt.texture;
      scene.environment = qualityTierIdxRef.current <= 1 ? envRt.texture : null;
    } catch {
      // Fallback gracefully to direct studio key/fill/rim lights if PMREM fails
    }
    return () => {
      envTexRef.current = null;
      if (scene.environment === envRt?.texture) {
        scene.environment = null;
      }
      envRt?.dispose();
      roomEnv?.dispose();
      pmrem?.dispose();
    };
  }, [gl, scene]);

  // Step 2: Load primary ARKit-rigged head GLB (falls back gracefully to legacy mesh on error or USE_LEGACY_MESH)
  useEffect(() => {
    if (USE_LEGACY_MESH) {
      setArkitReady(false);
      telemetryRef.current.headMode = 'legacy_mesh';
      perfProfiler.recordThreeInfo({ headMode: 'legacy_mesh' });
      return;
    }

    let cancelled = false;
    void loadArkitHeadModel(gl, ARKIT_HEAD_MODEL_URL)
      .then((asset) => {
        if (cancelled) {
          asset.dispose();
          return;
        }
        arkitAssetRef.current?.dispose();
        arkitAssetRef.current = asset;
        if (externalArkitAssetRef) externalArkitAssetRef.current = asset;
        if (arkitMountRef.current) {
          arkitMountRef.current.clear();
          arkitMountRef.current.add(asset.normalizedRoot);
        }
        setArkitReady(true);
        telemetryRef.current.headMode = 'arkit_glb';
        perfProfiler.recordThreeInfo({ headMode: 'arkit_glb' });
      })
      .catch((err) => {
        console.warn('[NeuroPain ARKit] GLB load failed, falling back to legacy mesh:', err);
        if (!cancelled) {
          setArkitReady(false);
          if (externalArkitAssetRef) externalArkitAssetRef.current = null;
          telemetryRef.current.headMode = 'legacy_mesh';
          perfProfiler.recordThreeInfo({ headMode: 'legacy_mesh' });
        }
      });

    return () => {
      cancelled = true;
      if (arkitMountRef.current) {
        arkitMountRef.current.clear();
      }
      arkitAssetRef.current?.dispose();
      arkitAssetRef.current = null;
      if (externalArkitAssetRef) externalArkitAssetRef.current = null;
    };
  }, [externalArkitAssetRef, gl, telemetryRef]);

  // Part A: Apply personal AvatarProfile with Safety Net Gate + Key B stage toggles + Visual-Hull Hair Atlas + D4 Eye Probe
  useEffect(() => {
    const asset = arkitAssetRef.current;
    if (!asset || !arkitReady) return;
    const toggles = avatarDebugStore.state.layerToggles;

    const clearToGeneric = (reason = '', isSafetyFallback = false) => {
      hadPersonalAtlasRef.current = false;
      applyShapeSpecToArkitAsset(asset, null, toggles.eyePersonalization);
      const genProbe = asset.reseatEyesAndWrapLids(1.0, 0, toggles.eyePersonalization);
      if (genProbe) avatarDebugStore.setEyeProbes(genProbe, null);
      asset.setPersonalAtlasTexture(null);
      asset.teethMat.color.set('#ffffff');
      asset.eyebrowCards.group.visible = false;
      asset.hairRig.setRealHairVisualHull(null, null);
      asset.hairRig.setPreset(toggles.hair ? (hairPresetOverride ?? 'bald') : 'bald');
      if (hairColorOverride) asset.hairRig.setColor(hairColorOverride);
      avatarDebugStore.setQualityMetrics({
        safetyNetFallback: isSafetyFallback,
        safetyNetReason: reason,
      });
    };

    if (!avatarProfile) {
      clearToGeneric('', false);
      return;
    }

    // Apply shape warp (respects Key B `shape` & `eyePersonalization` bisect toggles) & probe eye penetration!
    const tShape0 = performance.now();
    applyShapeSpecToArkitAsset(asset, toggles.shape ? avatarProfile.shape : null, toggles.eyePersonalization);
    const perProbe = asset.reseatEyesAndWrapLids(
      toggles.eyePersonalization ? avatarProfile.shape.eyeScale : 1.0,
      toggles.eyePersonalization ? (avatarProfile.shape.eyeProtrusionDeltaMm ?? 0) : 0,
      toggles.eyePersonalization
    );
    avatarDebugStore.recordTiming({ shapeMs: performance.now() - tShape0 });
    if (perProbe) avatarDebugStore.setEyeProbes(null, perProbe);

    // SAFETY NET GATE: personalization replaces generic ARKit head ONLY if metrics pass (reproj, IoU, eyePen = 0)!
    const gate = evaluateAvatarSafetyNet(avatarProfile, perProbe?.maxPenetrationMm ?? 0);
    if (!gate.pass) {
      clearToGeneric(gate.reason, true);
      return;
    }

    avatarDebugStore.setQualityMetrics({
      reprojectionL1: avatarProfile.reprojectionL1 ?? 0,
      reprojectionSsim: avatarProfile.reprojectionSsim ?? 1,
      silhouetteIoU: avatarProfile.shape.silhouetteIoU ?? 0,
      silhouetteIoUFrontal: avatarProfile.shape.silhouetteIoUFrontal ?? 0,
      silhouetteIoUYaw30: avatarProfile.shape.silhouetteIoUYaw30 ?? 0,
      eyePenetrationMm: perProbe?.maxPenetrationMm ?? 0,
      qualityScore: avatarProfile.avatarQuality ?? 0,
      safetyNetFallback: false,
      safetyNetReason: '',
      atlasWarning: Boolean(avatarProfile.atlasWarning),
    });

    asset.teethMat.color.set(avatarProfile.colors.teethHex || '#e4dcd0');
    asset.eyebrowCards.setColor(avatarProfile.colors.browSrgb);
    asset.eyebrowCards.group.visible = toggles.hair;
    asset.hairRig.setPreset(toggles.hair ? (hairPresetOverride ?? avatarProfile.hair.preset) : 'bald');
    asset.hairRig.setColor(hairColorOverride ?? avatarProfile.hair.colorHex);

    let cancelled = false;
    if (avatarProfile.atlasPng && toggles.atlas) {
      const img = new Image();
      img.onload = () => {
        if (cancelled) return;
        const tex = new THREE.Texture(img);
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.flipY = false; // glTF standard UV orientation (v=0 top!)
        tex.anisotropy = 4;
        tex.minFilter = THREE.LinearMipmapLinearFilter;
        tex.magFilter = THREE.LinearFilter;
        tex.generateMipmaps = true;
        tex.needsUpdate = true;
        const crossfadeSec = hadPersonalAtlasRef.current ? 1.0 : 0.0;
        hadPersonalAtlasRef.current = true;
        asset.setPersonalAtlasTexture(tex, crossfadeSec);
      };
      img.src = avatarProfile.atlasPng;
    } else {
      asset.setPersonalAtlasTexture(null);
    }

    // Bind real visual-hull hair atlas & carved offsets when available (Part A5)
    if (avatarProfile.hair.hairAtlasPng && toggles.hair) {
      const hImg = new Image();
      hImg.onload = () => {
        if (cancelled) return;
        const hTex = new THREE.Texture(hImg);
        hTex.colorSpace = THREE.SRGBColorSpace;
        hTex.flipY = false;
        hTex.anisotropy = 4;
        hTex.generateMipmaps = true;
        hTex.needsUpdate = true;
        asset.hairRig.setRealHairVisualHull(avatarProfile.hair.hullOffsetsMm ?? null, hTex);
      };
      hImg.src = avatarProfile.hair.hairAtlasPng;
    } else {
      asset.hairRig.setRealHairVisualHull(avatarProfile.hair.hullOffsetsMm ?? null, null);
    }
    return () => { cancelled = true; };
  }, [arkitReady, avatarProfile, hairColorOverride, hairPresetOverride, layerToggleKey]);

  useEffect(() => {
    tracker.reset();
    arkitDriver.reset();
    if (!result) {
      textureModule.reset();
    }
  }, [arkitDriver, result, textureModule, tracker]);

  // Wire "Tiklash" button to immediately clear & re-bake uCleanFaceTex and reset ARKit pose/skin filters
  useEffect(() => {
    if (textureResetSignal > 0) {
      textureModule.reset();
      tracker.reset();
      arkitDriver.reset();
    }
  }, [arkitDriver, textureResetSignal, textureModule, tracker]);

  // Load frozen post-scan 512x512 sRGB snapshot into uCleanFaceTex (strictly NoColorSpace -> single sRGB decode!)
  const frozenSkinUrl =
    frozenSnapshot?.skinImageDataUrl || (result ? capturedFaceTexture?.imageBase64 || null : null);

  useEffect(() => {
    let cancelled = false;
    const clearFrozenSkin = () => {
      if (frozenSkinTexRef.current) {
        frozenSkinTexRef.current.dispose();
        frozenSkinTexRef.current = null;
      }
    };

    if (!frozenSkinUrl) {
      clearFrozenSkin();
      return;
    }

    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      if (cancelled) return;
      const tex = new THREE.Texture(img);
      // Pure raw sRGB bytes — fragment shader decodes sRGB -> Linear ONCE (zero double-gamma!)
      tex.colorSpace = THREE.NoColorSpace;
      tex.flipY = true;
      tex.wrapS = THREE.ClampToEdgeWrapping;
      tex.wrapT = THREE.ClampToEdgeWrapping;
      tex.minFilter = THREE.LinearFilter;
      tex.magFilter = THREE.LinearFilter;
      tex.generateMipmaps = false;
      tex.needsUpdate = true;
      frozenSkinTexRef.current?.dispose();
      frozenSkinTexRef.current = tex;
    };
    img.onerror = () => {
      if (!cancelled) clearFrozenSkin();
    };
    img.src = frozenSkinUrl;

    return () => {
      cancelled = true;
    };
  }, [frozenSkinUrl]);

  // Load explicit prop DepthV2 + Normal maps (e.g. post-scan frozen report)
  const propDepthRelief = frozenSnapshot?.depthRelief || depthRelief || null;
  useEffect(() => {
    if (!propDepthRelief?.depthMapBase64 || !propDepthRelief?.normalMapBase64) {
      if (result) {
        depthTexRef.current?.dispose();
        normalTexRef.current?.dispose();
        depthTexRef.current = null;
        normalTexRef.current = null;
        activeDepthBoundsRef.current = null;
        faceShaderMat.uniforms.uDepthMap.value = placeholders.depthTex;
        faceShaderMat.uniforms.uNormalMap.value = placeholders.normalTex;
        faceShaderMat.uniforms.uHasDepthMap.value = 0.0;
        faceShaderMat.uniforms.uHasNormalMap.value = 0.0;
      }
      return;
    }

    let cancelled = false;
    const loadTex = (src: string, isDepth: boolean): Promise<THREE.Texture | null> =>
      new Promise((resolve) => {
        const img = new Image();
        img.onload = () => {
          if (isDepth) textureModule.ingestDepthImage(img);
          const tex = new THREE.Texture(img);
          tex.colorSpace = THREE.NoColorSpace;
          tex.flipY = true;
          tex.wrapS = THREE.ClampToEdgeWrapping;
          tex.wrapT = THREE.ClampToEdgeWrapping;
          tex.minFilter = THREE.LinearFilter;
          tex.magFilter = THREE.LinearFilter;
          tex.generateMipmaps = false;
          tex.needsUpdate = true;
          resolve(tex);
        };
        img.onerror = () => resolve(null);
        img.src = src;
      });

    void Promise.all([
      loadTex(propDepthRelief.depthMapBase64, true),
      loadTex(propDepthRelief.normalMapBase64, false),
    ]).then(([dTex, nTex]) => {
      if (cancelled) {
        dTex?.dispose();
        nTex?.dispose();
        return;
      }
      depthTexRef.current?.dispose();
      normalTexRef.current?.dispose();
      depthTexRef.current = dTex;
      normalTexRef.current = nTex;
      activeDepthBoundsRef.current = propDepthRelief.faceCropBounds ?? null;
      if (dTex) {
        faceShaderMat.uniforms.uDepthMap.value = dTex;
        faceShaderMat.uniforms.uHasDepthMap.value = 1.0;
      }
      if (nTex) {
        faceShaderMat.uniforms.uNormalMap.value = nTex;
        faceShaderMat.uniforms.uHasNormalMap.value = 1.0;
      }
    });

    return () => {
      cancelled = true;
    };
  }, [
    faceShaderMat,
    placeholders,
    propDepthRelief?.depthMapBase64,
    propDepthRelief?.faceCropBounds,
    propDepthRelief?.normalMapBase64,
    result,
    textureModule,
  ]);

  // Exact post-scan freeze capture
  useEffect(() => {
    frozenCaptureFnRef.current = (): FrozenFace3DSnapshot | null => {
      let nonZero = false;
      for (let i = 0; i < 60; i++) {
        if (Math.abs(buffers.basePos[i]) > 1e-4) {
          nonZero = true;
          break;
        }
      }
      if (!nonZero) return null;

      let skinDataUrl = textureModule.exportToDataUrl(gl);
      const vid = liveVideoElementRef?.current;
      const savedSubUVs = new Float32Array(
        skinDataUrl ? buffers.subCleanUV : buffers.subLiveUV
      );

      if (!skinDataUrl && vid && vid.readyState >= 2 && vid.videoWidth >= 64 && typeof document !== 'undefined') {
        try {
          const cap = document.createElement('canvas');
          const scale = Math.min(1, 512 / Math.max(vid.videoWidth, vid.videoHeight));
          cap.width = Math.max(64, Math.round(vid.videoWidth * scale));
          cap.height = Math.max(64, Math.round(vid.videoHeight * scale));
          const c2d = cap.getContext('2d');
          if (c2d) {
            c2d.drawImage(vid, 0, 0, cap.width, cap.height);
            skinDataUrl = cap.toDataURL('image/jpeg', 0.92);
          }
        } catch {}
      }

      const b = tracker.bsFilter.values;
      const rgb = skinToneRgbRef.current;
      const curDepth = propDepthRelief || liveDepthMapsRef.current;
      const liveAspectNow =
        vid && vid.videoWidth > 0 && vid.videoHeight > 0
          ? vid.videoWidth / vid.videoHeight
          : liveVideoAspectRef?.current || 16 / 9;

      return {
        basePositions: new Float32Array(buffers.basePos),
        subPositions: new Float32Array(buffers.subPos),
        subDepthUVs: new Float32Array(buffers.subDepthUV),
        subVideoUVs: savedSubUVs,
        skinImageDataUrl: skinDataUrl,
        skinToneRgb: [rgb[0], rgb[1], rgb[2]],
        depthRelief: curDepth ? { ...curDepth } : null,
        blendshapes: {
          cheekPuff: b[BS_IDX.cheekPuff] ?? 0,
          cheekSquintL: b[BS_IDX.cheekSquintLeft] ?? 0,
          cheekSquintR: b[BS_IDX.cheekSquintRight] ?? 0,
          mouthPucker: b[BS_IDX.mouthPucker] ?? 0,
          jawOpen: b[BS_IDX.jawOpen] ?? 0,
        },
        allBlendshapes: tracker.bsFilter.toRecord(),
        videoAspect: liveAspectNow,
      };
    };
    return () => {
      frozenCaptureFnRef.current = null;
    };
  }, [
    buffers,
    frozenCaptureFnRef,
    gl,
    liveDepthMapsRef,
    liveVideoAspectRef,
    liveVideoElementRef,
    propDepthRelief,
    textureModule,
    tracker,
  ]);

  const canonicalResultLandmarks = useMemo(() => {
    if (!result || result.meshLandmarks.length < BASE_FACE_VERTICES) return null;
    const aspect = result.videoAspect || 16 / 9;
    const rawPts = result.meshLandmarks;
    const bridge = rawPts[168];
    const rEye = rawPts[33];
    const lEye = rawPts[263];
    const alreadyCentered =
      Boolean(result.faceAnatomy3D?.lateralCalibrated) ||
      (bridge &&
        rEye &&
        lEye &&
        Math.abs(bridge.x - 0.5) < 0.035 &&
        Math.abs(bridge.y - 0.42) < 0.035 &&
        Math.abs(lEye.y - rEye.y) < 0.02);
    const aligned = alreadyCentered ? rawPts : canonicalize3DFaceLandmarks(rawPts, aspect);
    return ensureVolumetricFaceDepth(aligned, aspect);
  }, [result]);

  const canonicalStageKeyframes = useMemo(() => {
    if (!result?.stageKeyframes3D || result.stageKeyframes3D.length === 0) return [];
    const aspect = result.videoAspect || 16 / 9;
    return result.stageKeyframes3D
      .filter((kf) => kf.landmarks && kf.landmarks.length >= BASE_FACE_VERTICES)
      .map((kf) => ({
        stageKey: kf.stageKey,
        landmarks: ensureVolumetricFaceDepth(canonicalize3DFaceLandmarks(kf.landmarks, aspect), aspect),
        blendshapes: kf.blendshapes || {},
      }));
  }, [result]);

  const layerVisuals = useMemo(
    () =>
      result
        ? buildSingleLayer3DVisuals(result, activeLayer, lang)
        : {
            highlightedVertices: {} as Record<number, number>,
            showSymmetryAxis: false,
            showJawOverlay: false,
            annotations3D: [] as Annotation3D[],
          },
    [activeLayer, lang, result]
  );

  const pluginVisuals = useMemo(
    () => buildPluginOverlayVisuals(result, pluginOverlay ?? null, lang),
    [lang, pluginOverlay, result]
  );

  const calloutMarkers = useMemo(() => {
    const anns: Annotation3D[] = pluginVisuals ? pluginVisuals.annotations : layerVisuals.annotations3D;
    if (!result || anns.length === 0) return [];
    return anns.map((ann, idx) => {
      const dotHex =
        ann.severity === 'critical' ? '#DC2626' : ann.severity === 'warning' ? '#D97706' : '#0284C7';
      const lpGeom = new THREE.BufferGeometry();
      lpGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
      const lpObj = new THREE.Line(
        lpGeom,
        new THREE.LineBasicMaterial({ color: dotHex, transparent: true, opacity: 0.92, depthTest: false })
      );
      lpObj.renderOrder = 25;
      return {
        id: ann.id,
        title: ann.title,
        detail: ann.detail,
        severity: ann.severity,
        landmarkIndex: ann.landmarkIndex,
        dotHex,
        anchor: [0, 0, 0] as [number, number, number],
        elbow: [idx % 2 === 0 ? 0.12 : -0.12, 0.04, 0.04] as [number, number, number],
        leaderPinGeom: lpGeom,
        leaderPinObj: lpObj,
      };
    });
  }, [layerVisuals.annotations3D, pluginVisuals, result]);

  const pluginVectorLines = useMemo(() => {
    if (!pluginVisuals || !pluginVisuals.vectors.length) return [];
    return pluginVisuals.vectors.map((vec) => {
      const vecGeom = new THREE.BufferGeometry();
      vecGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
      const line = new THREE.Line(
        vecGeom,
        new THREE.LineBasicMaterial({ color: vec.color, transparent: true, opacity: 0.95, depthTest: false })
      );
      line.renderOrder = 27;
      return {
        id: vec.id,
        landmarkIndex: vec.landmarkIndex,
        dx: vec.dx,
        dy: vec.dy,
        dz: vec.dz,
        color: vec.color,
        tip: [0, 0, 0] as [number, number, number],
        vecGeom,
        lineObj: line,
      };
    });
  }, [pluginVisuals]);

  const isScanning = scanPhase === 'scanning' || scanPhase === 'analyzing';

  // === MAIN 60 FPS MODULAR RENDER PIPELINE ===
  useFrame((_, rawDelta) => {
    const delta = Math.min(Math.max(rawDelta, 1 / 240), 0.12);
    timeRef.current += delta;
    frameIndexRef.current += 1;
    const nowMs = performance.now();

    // Automatic Quality Scaling (true 2-second wall-clock moving average FPS — never fooled by clamped rawDelta!):
    // <24 FPS for 2s -> step down (Q3_ULTRA -> Q2_HIGH -> Q1_MED -> Q0_LOW); >40 FPS for 5s -> step up 1 tier.
    const wallDeltaSec = prevWallMsRef.current > 0 ? clamp((nowMs - prevWallMsRef.current) / 1000, 0.001, 0.5) : delta;
    prevWallMsRef.current = nowMs;
    const tsArr = frameTimestampsRef.current;
    tsArr.push(nowMs);
    const cutoff = nowMs - FPS_MOVING_WINDOW_MS;
    while (tsArr.length > 2 && tsArr[0] < cutoff) {
      tsArr.shift();
    }
    if (tsArr.length >= 4) {
      const spanSec = Math.max(0.2, (tsArr[tsArr.length - 1] - tsArr[0]) / 1000);
      movingAvgFpsRef.current = (tsArr.length - 1) / spanSec;
    }
    const avgFps = movingAvgFpsRef.current;
    if (tsArr.length >= 6 && nowMs - tsArr[0] >= 1200) {
      if (avgFps < QUALITY_DOWNGRADE_FPS) {
        lowFpsAccumSecRef.current += wallDeltaSec;
        highFpsAccumSecRef.current = 0;
        if (
          lowFpsAccumSecRef.current >= QUALITY_DOWNGRADE_HOLD_SEC &&
          qualityTierIdxRef.current < QUALITY_TIER_ORDER.length - 1
        ) {
          qualityTierIdxRef.current += 1;
          lowFpsAccumSecRef.current = 0;
        }
      } else if (avgFps > QUALITY_UPGRADE_FPS) {
        highFpsAccumSecRef.current += wallDeltaSec;
        lowFpsAccumSecRef.current = 0;
        if (
          highFpsAccumSecRef.current >= QUALITY_UPGRADE_HOLD_SEC &&
          qualityTierIdxRef.current > 0
        ) {
          qualityTierIdxRef.current -= 1;
          highFpsAccumSecRef.current = 0;
        }
      } else {
        lowFpsAccumSecRef.current = Math.max(0, lowFpsAccumSecRef.current - wallDeltaSec * 0.4);
        highFpsAccumSecRef.current = Math.max(0, highFpsAccumSecRef.current - wallDeltaSec * 0.4);
      }
    }

    const curTierIdx = qualityTierIdxRef.current;
    const curTier = QUALITY_TIER_ORDER[curTierIdx];
    // Auto Quality Scaling drop order: dynamic wrinkles (Q2) -> IBL + hair detail (Q1) -> DPR + hair off (Q0)
    const disableWrinklesNow = curTierIdx >= 1;
    const hairDetailNow: 'high' | 'low' | 'off' = curTierIdx <= 1 ? 'high' : curTierIdx === 2 ? 'low' : 'off';
    const useBaseMeshOnly = curTierIdx >= 2;

    if (lastAppliedTierIdxRef.current !== curTierIdx) {
      lastAppliedTierIdxRef.current = curTierIdx;
      perfProfiler.setQualityTier(curTier);
      telemetryRef.current.qualityTier = curTier;
      const dpr = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1;
      const dprCap =
        curTierIdx === 0
          ? MAX_THREE_PIXEL_RATIO
          : curTierIdx === 1
          ? HIGH_QUALITY_PIXEL_RATIO
          : curTierIdx === 2
          ? MED_QUALITY_PIXEL_RATIO
          : LOW_QUALITY_PIXEL_RATIO;
      gl.setPixelRatio(Math.min(dpr, dprCap));
      scene.environment = curTierIdx <= 1 ? envTexRef.current : null;
      surfaceGeom.setIndex(useBaseMeshOnly ? baseIndexAttr : subIndexAttr);
      if (depthStreamRef.current) {
        if (curTierIdx === 0) {
          depthStreamRef.current.setEnabled(true);
          depthStreamRef.current.setMinIntervalMs(450);
        } else if (curTierIdx === 1) {
          depthStreamRef.current.setEnabled(true);
          depthStreamRef.current.setMinIntervalMs(1500);
        } else {
          depthStreamRef.current.setEnabled(false);
        }
      }
    }

    // 0. Exact live webcam aspect ratio & optical vertical FOV
    const liveVidEl = liveVideoElementRef?.current ?? null;
    const liveVidReady = Boolean(
      liveVidEl && liveVidEl.readyState >= 2 && liveVidEl.videoWidth >= 64 && liveVidEl.videoHeight >= 64
    );
    let activeAspect = result?.videoAspect || liveVideoAspectRef?.current || 16 / 9;
    if (!result && liveVidReady && liveVidEl) {
      const trueAspect = liveVidEl.videoWidth / liveVidEl.videoHeight;
      if (trueAspect > 0.3 && trueAspect < 4) {
        activeAspect = trueAspect;
        if (liveVideoAspectRef) liveVideoAspectRef.current = trueAspect;
      }
    }

    if ((camera as THREE.PerspectiveCamera).isPerspectiveCamera) {
      const pCam = camera as THREE.PerspectiveCamera;
      const targetFov = computeWebcamVerticalFovDeg(activeAspect);
      if (Math.abs(targetFov - lastFovDegRef.current) > 0.35) {
        pCam.fov = targetFov;
        pCam.updateProjectionMatrix();
        lastFovDegRef.current = targetFov;
      }
    }

    // 1. Sync bottom-left 3D XYZ Axis Gizmo
    const gRefs = gizmoRefs.current;
    if (gRefs.lineX && gRefs.lineY && gRefs.lineZ) {
      gizmoInvQuat.copy(camera.quaternion).invert();
      gizmoVecX.set(1, 0, 0).applyQuaternion(gizmoInvQuat);
      gizmoVecY.set(0, 1, 0).applyQuaternion(gizmoInvQuat);
      gizmoVecZ.set(0, 0, 1).applyQuaternion(gizmoInvQuat);
      const setAxis = (line: SVGLineElement, label: SVGTextElement | null, v: THREE.Vector3) => {
        line.setAttribute('x2', (28 + v.x * 19).toFixed(1));
        line.setAttribute('y2', (28 - v.y * 19).toFixed(1));
        if (label) {
          label.setAttribute('x', (28 + v.x * 26).toFixed(1));
          label.setAttribute('y', (31 - v.y * 26).toFixed(1));
        }
      };
      setAxis(gRefs.lineX, gRefs.labelX, gizmoVecX);
      setAxis(gRefs.lineY, gRefs.labelY, gizmoVecY);
      setAxis(gRefs.lineZ, gRefs.labelZ, gizmoVecZ);
    }

    const liveRawPts =
      liveLandmarksRef.current && liveLandmarksRef.current.length >= BASE_FACE_VERTICES
        ? liveLandmarksRef.current
        : null;

    // 2. Hybrid 0°–90° Profile Handoff
    const hybridState = hybridTrackerRef.current
      ? hybridTrackerRef.current.step({
          nowMs,
          deltaSec: delta,
          isLockedReport: Boolean(canonicalResultLandmarks || frozenSnapshot),
          mediaPipeLandmarks: liveRawPts,
          videoElement: liveVidEl,
          videoAspect: activeAspect,
          unifiedPoseRef: liveUnifiedPoseRef,
        })
      : null;

    if (hybridState) {
      telemetryRef.current.hybridMode = hybridState.mode;
      telemetryRef.current.wsConnected = hybridState.wsConnected;
      telemetryRef.current.headYawDeg = hybridState.yawDeg;
    }

    const arkitAssetFast = !USE_LEGACY_MESH && arkitReady ? arkitAssetRef.current : null;
    const dbgToggles = avatarDebugStore.state.layerToggles;
    const texSourceMode = avatarDebugStore.state.textureSourceMode;

    // Async DepthV2 stream: ONLY run on legacy mesh path when backendDepth toggle is ON (saves CPU/GPU in ARKit mode!)
    if (!arkitAssetFast && dbgToggles.backendDepth) {
      const tDepth0 = performance.now();
      depthStreamRef.current?.maybeSendFrame(
        nowMs,
        liveVidEl,
        liveRawPts,
        Math.abs(hybridState?.yawDeg ?? 0),
        Boolean(result)
      );
      avatarDebugStore.recordTiming({ backendDepthMs: performance.now() - tDepth0 });
    }

    if (
      !propDepthRelief &&
      !result &&
      liveDepthVersionRef.current !== appliedLiveDepthVerRef.current &&
      liveDepthVersionRef.current !== loadingLiveDepthVerRef.current &&
      liveDepthMapsRef.current?.depthMapBase64 &&
      liveDepthMapsRef.current?.normalMapBase64
    ) {
      const ver = liveDepthVersionRef.current;
      const incoming = liveDepthMapsRef.current;
      loadingLiveDepthVerRef.current = ver;
      const loadImgTex = (src: string, isDepth: boolean): Promise<THREE.Texture | null> =>
        new Promise((resolve) => {
          const img = new Image();
          img.onload = () => {
            if (isDepth) {
              textureModule.ingestDepthImage(img);
              // Part B2 (~5 Hz, zero render-loop work): sample C++ Depth cheek patches vs mid-face reference
              try {
                if (!depthCheekCanvasRef.current) {
                  depthCheekCanvasRef.current = document.createElement('canvas');
                  depthCheekCanvasRef.current.width = 32;
                  depthCheekCanvasRef.current.height = 32;
                }
                const ctx = depthCheekCanvasRef.current.getContext('2d', { willReadFrequently: true });
                if (ctx) {
                  ctx.drawImage(img, 0, 0, 32, 32);
                  const px = ctx.getImageData(0, 0, 32, 32).data;
                  const patchMean = (x0: number, y0: number) => {
                    let s = 0, c = 0;
                    for (let y = y0; y < y0 + 5; y++) for (let x = x0; x < x0 + 5; x++) { s += px[(y * 32 + x) * 4]; c++; }
                    return s / (c * 255);
                  };
                  // Raw unmirrored face crop: right cheek ~ x=8, left cheek ~ x=20, bridge/center ~ x=14
                  const refD = patchMean(13, 12);
                  const dL = patchMean(20, 17) - refD;
                  const dR = patchMean(7, 17) - refD;
                  if (!depthCheekBaselineRef.current) {
                    depthCheekBaselineRef.current = [dL, dR];
                  } else {
                    const base = depthCheekBaselineRef.current;
                    backendCheekReliefRef.current = [
                      clamp((dL - base[0]) * 6.5, -1, 1),
                      clamp((dR - base[1]) * 6.5, -1, 1),
                    ];
                  }
                }
              } catch {}
            }
            const tex = new THREE.Texture(img);
            tex.colorSpace = THREE.NoColorSpace;
            tex.flipY = true;
            tex.wrapS = THREE.ClampToEdgeWrapping;
            tex.wrapT = THREE.ClampToEdgeWrapping;
            tex.minFilter = THREE.LinearFilter;
            tex.magFilter = THREE.LinearFilter;
            tex.generateMipmaps = false;
            tex.needsUpdate = true;
            resolve(tex);
          };
          img.onerror = () => resolve(null);
          img.src = src;
        });

      void Promise.all([
        loadImgTex(incoming.depthMapBase64, true),
        loadImgTex(incoming.normalMapBase64, false),
      ]).then(([dTex, nTex]) => {
        if (ver < appliedLiveDepthVerRef.current) {
          dTex?.dispose();
          nTex?.dispose();
          return;
        }
        appliedLiveDepthVerRef.current = ver;
        if (dTex) {
          depthTexRef.current?.dispose();
          depthTexRef.current = dTex;
          faceShaderMat.uniforms.uDepthMap.value = dTex;
          faceShaderMat.uniforms.uHasDepthMap.value = 1.0;
        }
        if (nTex) {
          normalTexRef.current?.dispose();
          normalTexRef.current = nTex;
          faceShaderMat.uniforms.uNormalMap.value = nTex;
          faceShaderMat.uniforms.uHasNormalMap.value = 1.0;
        }
        if (incoming.faceCropBounds && incoming.faceCropBounds.length === 4) {
          activeDepthBoundsRef.current = incoming.faceCropBounds;
        }
      });
    }

    // Keep a live VideoTexture when either legacy mesh OR ARKit "Jonli"/"Aralash" texture mode needs it
    const needsLiveVideoTex = !result && liveVidReady && Boolean(liveVidEl) && (!arkitAssetFast || texSourceMode !== 'atlas');

    if (!arkitAssetFast) {
      const legacySkinSrgb = arkitDriver.updateSkinTone({
        nowMs,
        deltaSec: delta,
        video: liveVidReady ? liveVidEl : null,
        landmarks: liveRawPts,
        backendSkinRgb255: liveBackendSkinRgbRef.current,
        absYawDeg: Math.abs(hybridState?.yawDeg ?? 0),
        isLockedReport: Boolean(result),
      });
      skinToneRgbRef.current[0] = legacySkinSrgb[0];
      skinToneRgbRef.current[1] = legacySkinSrgb[1];
      skinToneRgbRef.current[2] = legacySkinSrgb[2];
    }

    if (needsLiveVideoTex && liveVidEl) {
      if (liveVideoTexElRef.current !== liveVidEl || !liveVideoTexRef.current) {
        liveVideoTexRef.current?.dispose();
        const vt = new THREE.VideoTexture(liveVidEl);
        vt.colorSpace = THREE.NoColorSpace;
        vt.flipY = true;
        vt.wrapS = THREE.ClampToEdgeWrapping;
        vt.wrapT = THREE.ClampToEdgeWrapping;
        vt.minFilter = THREE.LinearFilter;
        vt.magFilter = THREE.LinearFilter;
        vt.generateMipmaps = false;
        liveVideoTexRef.current = vt;
        liveVideoTexElRef.current = liveVidEl;
      }

      if (
        !arkitAssetFast &&
        !liveBackendSkinRgbRef.current &&
        liveRawPts &&
        (!hybridState || Math.abs(hybridState.yawDeg) < 22) &&
        nowMs - lastOfflineToneMsRef.current >= 1600 &&
        typeof document !== 'undefined'
      ) {
        lastOfflineToneMsRef.current = nowMs;
        if (!tinySkinCanvasRef.current) {
          tinySkinCanvasRef.current = document.createElement('canvas');
          tinySkinCanvasRef.current.width = 64;
          tinySkinCanvasRef.current.height = 48;
        }
        updateLiveSkinCanvasAndSampleTone(liveVidEl, liveRawPts, tinySkinCanvasRef.current, skinToneRgbRef.current);
      }
    }

    const usingExactFrozenLock = Boolean(
      result &&
        frozenSnapshot &&
        !replayExpressions &&
        frozenSnapshot.subPositions.length === buffers.subPos.length
    );

    let sourceLandmarks: Point3D[] | null = null;
    let replayNextLandmarks: Point3D[] | null = null;
    let replayLerp = 0;
    let usingFrozenProfileShape = false;

    if (canonicalResultLandmarks && canonicalResultLandmarks.length >= BASE_FACE_VERTICES) {
      if (replayExpressions && canonicalStageKeyframes.length >= 2) {
        const cyclePos = (timeRef.current * 0.65) % canonicalStageKeyframes.length;
        const idxA = Math.floor(cyclePos);
        const idxB = (idxA + 1) % canonicalStageKeyframes.length;
        const rawT = cyclePos - idxA;
        replayLerp = rawT * rawT * (3 - 2 * rawT);
        sourceLandmarks = canonicalStageKeyframes[idxA].landmarks;
        replayNextLandmarks = canonicalStageKeyframes[idxB].landmarks;
      } else {
        sourceLandmarks = canonicalResultLandmarks;
      }
    } else if (hybridState?.freezeMeshShape && frozenCanonicalLandmarksRef.current) {
      sourceLandmarks = frozenCanonicalLandmarksRef.current;
      usingFrozenProfileShape = true;
    } else if (liveRawPts) {
      sourceLandmarks = liveRawPts;
    } else if (frozenCanonicalLandmarksRef.current) {
      sourceLandmarks = frozenCanonicalLandmarksRef.current;
      usingFrozenProfileShape = true;
    }

    if (!usingExactFrozenLock && (!sourceLandmarks || sourceLandmarks.length < BASE_FACE_VERTICES)) {
      // Part B3: Keep ARKit head gently alive (auto-blink, micro-saccades, breathing, micro-sway) during tracking loss!
      if (arkitAssetFast && arkitReady) {
        const idleSignals = idleController.step(delta, false, 0);
        neutralBsScratch.fill(0);
        arkitDriver.applyFrame({
          asset: arkitAssetFast,
          blendshapeValues: neutralBsScratch,
          landmarks: null,
          videoAspect: activeAspect,
          ambientLuminance: liveLightingLumRef?.current ?? 110,
          absYawDeg: 0,
          irisColorHex: avatarProfile?.colors.irisHex || DEFAULT_IRIS_COLOR_HEX,
          facialMatrix: null,
          fallbackYawDeg: 0,
          fallbackPitchDeg: 0,
          fallbackRollDeg: 0,
          useBackendProfileQuat: false,
          backendProfileQuat: skullBasis.headBasisQuat,
          deltaSec: delta,
          isLockedReport: false,
          surfaceMode,
          showContours: showVectors,
          zDepthGain,
          isDarkTheme: theme === 'dark',
          hairDetailLevel: hairDetailNow,
          hasPersonalAvatar: Boolean(avatarProfile && !avatarDebugStore.state.metrics.safetyNetFallback),
          neutralBlendshapes: avatarProfile?.neutralBlendshapes ?? null,
          neutralPoseOffset: avatarProfile?.neutralPoseOffset ?? null,
          textureSourceMode: texSourceMode,
          debugViewMode: avatarDebugStore.state.debugViewMode,
          extraShadersEnabled: dbgToggles.extraShaders,
          liveVideoTex: null,
          atlasEnabled: dbgToggles.atlas,
          hairEnabled: dbgToggles.hair,
          solvedWeightsOverride: neutralBsScratch,
          idleSignals,
        });
      }
      return;
    }

    // 3. Calibrated Texture Occlusion Check (legacy path only — skipped in ARKit primary mode for >= 30 FPS!)
    const isLiveFrontal = !result && !usingFrozenProfileShape && Boolean(liveRawPts);
    const absYawNow = Math.abs(hybridState?.yawDeg ?? 0);
    const absPitchNow = Math.abs(hybridState?.pitchDeg ?? 0);
    const occRes = !arkitAssetFast && isLiveFrontal
      ? textureModule.evaluateOcclusion(nowMs, liveVidEl, liveRawPts!, absYawNow, absPitchNow, delta)
      : null;
    const heavyOcclusion = Boolean(occRes && occRes.occludedFraction > 0.35);

    // Filter 52 ARKit Blendshapes via OneEuroBlendshapeBank
    let bsVals: Float32Array;
    if (usingExactFrozenLock && frozenSnapshot) {
      if (frozenSnapshot.allBlendshapes) {
        bsVals = tracker.bsFilter.update(frozenSnapshot.allBlendshapes, delta, false);
      } else {
        replayBsScratch.cheekPuff = frozenSnapshot.blendshapes.cheekPuff;
        replayBsScratch.cheekSquintLeft = frozenSnapshot.blendshapes.cheekSquintL;
        replayBsScratch.cheekSquintRight = frozenSnapshot.blendshapes.cheekSquintR;
        replayBsScratch.mouthPucker = frozenSnapshot.blendshapes.mouthPucker;
        replayBsScratch.jawOpen = frozenSnapshot.blendshapes.jawOpen;
        bsVals = tracker.bsFilter.update(replayBsScratch, delta, false);
      }
    } else if (result && replayExpressions && canonicalStageKeyframes.length >= 2) {
      const cyclePos = (timeRef.current * 0.65) % canonicalStageKeyframes.length;
      const idxA = Math.floor(cyclePos);
      const idxB = (idxA + 1) % canonicalStageKeyframes.length;
      const bsA = canonicalStageKeyframes[idxA].blendshapes;
      const bsB = canonicalStageKeyframes[idxB].blendshapes;
      for (let i = 0; i < ARKIT_52_NAMES.length; i++) {
        const k = ARKIT_52_NAMES[i];
        replayBsScratch[k] = (bsA[k] ?? 0) + ((bsB[k] ?? 0) - (bsA[k] ?? 0)) * replayLerp;
      }
      bsVals = tracker.bsFilter.update(replayBsScratch, delta, false);
    } else if (result?.capturedBlendshapes) {
      bsVals = tracker.bsFilter.update(result.capturedBlendshapes, delta, false);
    } else {
      bsVals = tracker.bsFilter.update(liveBlendshapesRef?.current ?? null, delta, heavyOcclusion);
    }

    const cheekPuffVal = clamp((bsVals[BS_IDX.cheekPuff] ?? 0) * 1.45, 0, 1.25);
    const cheekSquintL = bsVals[BS_IDX.cheekSquintLeft] ?? 0;
    const cheekSquintR = bsVals[BS_IDX.cheekSquintRight] ?? 0;
    const mouthPucker = bsVals[BS_IDX.mouthPucker] ?? 0;
    const mouthFunnel = bsVals[BS_IDX.mouthFunnel] ?? 0;
    const mouthSmile = 0.5 * ((bsVals[BS_IDX.mouthSmileLeft] ?? 0) + (bsVals[BS_IDX.mouthSmileRight] ?? 0));
    const mouthFrown = 0.5 * ((bsVals[BS_IDX.mouthFrownLeft] ?? 0) + (bsVals[BS_IDX.mouthFrownRight] ?? 0));
    const mouthRollUpper = bsVals[BS_IDX.mouthRollUpper] ?? 0;
    const mouthRollLower = bsVals[BS_IDX.mouthRollLower] ?? 0;
    const mouthStretch = 0.5 * ((bsVals[BS_IDX.mouthStretchLeft] ?? 0) + (bsVals[BS_IDX.mouthStretchRight] ?? 0));
    const browInnerUp = bsVals[BS_IDX.browInnerUp] ?? 0;
    const browDownL = bsVals[BS_IDX.browDownLeft] ?? 0;
    const browDownR = bsVals[BS_IDX.browDownRight] ?? 0;
    const browOuterUpL = bsVals[BS_IDX.browOuterUpLeft] ?? 0;
    const browOuterUpR = bsVals[BS_IDX.browOuterUpRight] ?? 0;
    const noseSneerL = bsVals[BS_IDX.noseSneerLeft] ?? 0;
    const noseSneerR = bsVals[BS_IDX.noseSneerRight] ?? 0;
    const jawOpen = bsVals[BS_IDX.jawOpen] ?? 0;
    const jawShift = (bsVals[BS_IDX.jawLeft] ?? 0) - (bsVals[BS_IDX.jawRight] ?? 0);
    const jawForward = bsVals[BS_IDX.jawForward] ?? 0;
    const mouthClose = bsVals[BS_IDX.mouthClose] ?? 0;
    const mouthUpperUp =
      0.5 * ((bsVals[BS_IDX.mouthUpperUpLeft] ?? 0) + (bsVals[BS_IDX.mouthUpperUpRight] ?? 0));
    const mouthLowerDown =
      0.5 * ((bsVals[BS_IDX.mouthLowerDownLeft] ?? 0) + (bsVals[BS_IDX.mouthLowerDownRight] ?? 0));
    const tongueOut = bsVals[BS_IDX.tongueOut] ?? 0;
    const eyeBlinkL = bsVals[BS_IDX.eyeBlinkLeft] ?? 0;
    const eyeBlinkR = bsVals[BS_IDX.eyeBlinkRight] ?? 0;
    const eyeSquintL = bsVals[BS_IDX.eyeSquintLeft] ?? 0;
    const eyeSquintR = bsVals[BS_IDX.eyeSquintRight] ?? 0;
    const eyeWideL = bsVals[BS_IDX.eyeWideLeft] ?? 0;
    const eyeWideR = bsVals[BS_IDX.eyeWideRight] ?? 0;
    const eyeLookH =
      0.5 *
      (((bsVals[BS_IDX.eyeLookOutRight] ?? 0) - (bsVals[BS_IDX.eyeLookInRight] ?? 0)) +
        ((bsVals[BS_IDX.eyeLookInLeft] ?? 0) - (bsVals[BS_IDX.eyeLookOutLeft] ?? 0)));
    const eyeLookV =
      0.5 *
      (((bsVals[BS_IDX.eyeLookUpLeft] ?? 0) + (bsVals[BS_IDX.eyeLookUpRight] ?? 0)) -
        ((bsVals[BS_IDX.eyeLookDownLeft] ?? 0) + (bsVals[BS_IDX.eyeLookDownRight] ?? 0)));

    const laserX = Math.sin(timeRef.current * 2.2) * 0.92;
    if (laserGroupRef.current) {
      laserGroupRef.current.position.x = laserX;
      laserGroupRef.current.visible = isScanning;
    }

    // === STEP 2 PRIMARY PATH: ARKit-52 Rigged Head GLB (with CIELAB 2s EMA skin tinting) ===
    const arkitAsset = !USE_LEGACY_MESH ? arkitAssetRef.current : null;
    const useArkitPrimary = Boolean(arkitAsset && arkitReady);
    if (arkitMountRef.current) {
      arkitMountRef.current.visible = useArkitPrimary;
    }
    if (headGroupRef.current) {
      headGroupRef.current.visible = !useArkitPrimary;
    }

    if (useArkitPrimary && arkitAsset) {
      const updatedSkin = arkitDriver.updateSkinTone({
        nowMs,
        deltaSec: delta,
        video: liveVidReady ? liveVidEl : null,
        landmarks: liveRawPts,
        backendSkinRgb255: liveBackendSkinRgbRef.current,
        absYawDeg: absYawNow,
        isLockedReport: Boolean(result),
      });
      skinToneRgbRef.current[0] = updatedSkin[0];
      skinToneRgbRef.current[1] = updatedSkin[1];
      skinToneRgbRef.current[2] = updatedSkin[2];

      const dbgViewMode = avatarDebugStore.state.debugViewMode;
      arkitAsset.setDebugViewMode(dbgViewMode);

      // Part B1: Landmark-fitted blendshape solver (strict <= 1.5 ms budget, zero heap allocations)
      const yawSigned = hybridState?.yawDeg ?? liveUnifiedPoseRef?.current?.mpYaw ?? 0;
      const yawSpeed = Math.abs(yawSigned - prevYawForStillnessRef.current) / Math.max(0.01, delta);
      prevYawForStillnessRef.current = yawSigned;

      arkitDriver.computeNeutralSubtracted(
        bsVals,
        avatarProfile?.neutralBlendshapes ?? null,
        absYawNow,
        Boolean(result),
        neutralBsScratch
      );

      let solvedWeightsOverride: Float32Array | null = null;
      let rawErrMm = 0;
      let solvedErrMm = 0;
      let solverMs = 0;
      if (!result && arkitAsset.blendshapeSolver && liveRawPts && liveRawPts.length >= 468) {
        const sRes = arkitAsset.blendshapeSolver.solveLiveFrame({
          mpWeights: neutralBsScratch,
          landmarks: liveRawPts,
          videoAspect: activeAspect,
          yawDeg: yawSigned,
          deltaSec: delta,
          occluded: heavyOcclusion,
        });
        solvedWeightsOverride = sRes.weights;
        rawErrMm = sRes.rawLandmarkErrMm;
        solvedErrMm = sRes.solvedLandmarkErrMm;
        solverMs = sRes.solverMs;
      }

      // Part B2: Extra morph channels (cheekPuffL/R, cheekSuckL/R, lipRollIn, nasolabialDeepen, chinRaiseDimple, jawClench)
      const primaryHead = arkitAsset.morphMeshes[0]?.mesh ?? null;
      const activeExtraChannels = extraMorphDriver.update({
        bs: solvedWeightsOverride ?? neutralBsScratch,
        landmarks: !result ? liveRawPts : null,
        videoAspect: activeAspect,
        yawDeg: yawSigned,
        deltaSec: delta,
        calibration: avatarProfile?.calibration ?? null,
        backendCheekReliefLR: backendCheekReliefRef.current,
      });
      if (primaryHead && arkitAsset.extraMorphs) {
        extraMorphDriver.applyToMesh(primaryHead, arkitAsset.extraMorphs);
      }

      if (nowMs - lastSolverHudMsRef.current >= 160) {
        lastSolverHudMsRef.current = nowMs;
        avatarDebugStore.setSolverMetrics({
          rawLandmarkErrMm: Number(rawErrMm.toFixed(2)),
          solvedLandmarkErrMm: Number(solvedErrMm.toFixed(2)),
          solverMs: Number(solverMs.toFixed(2)),
          activeExtraChannels,
        });
      }

      // Part B3: Auto-blink on tracking loss, subtle eye micro-saccades, idle breathing & micro head sway
      const idleSignals = idleController.step(delta, Boolean(liveRawPts && !result), yawSpeed * 0.02);

      arkitDriver.applyFrame({
        asset: arkitAsset,
        blendshapeValues: bsVals,
        landmarks: liveRawPts,
        videoAspect: activeAspect,
        ambientLuminance: liveLightingLumRef?.current ?? 110,
        absYawDeg: absYawNow,
        irisColorHex: avatarProfile?.colors.irisHex || DEFAULT_IRIS_COLOR_HEX,
        facialMatrix: liveUnifiedPoseRef?.current?.facialMatrix ?? null,
        fallbackYawDeg: yawSigned,
        fallbackPitchDeg: hybridState?.pitchDeg ?? liveUnifiedPoseRef?.current?.mpPitch ?? 0,
        fallbackRollDeg: hybridState?.rollDeg ?? liveUnifiedPoseRef?.current?.mpRoll ?? 0,
        useBackendProfileQuat: Boolean(hybridState?.freezeMeshShape),
        backendProfileQuat: hybridState?.groupQuaternion ?? skullBasis.headBasisQuat,
        deltaSec: delta,
        isLockedReport: Boolean(result),
        surfaceMode,
        showContours: showVectors,
        zDepthGain,
        isDarkTheme: theme === 'dark',
        hairDetailLevel: hairDetailNow,
        hasPersonalAvatar: Boolean(avatarProfile && !avatarDebugStore.state.metrics.safetyNetFallback),
        neutralBlendshapes: avatarProfile?.neutralBlendshapes ?? null,
        neutralPoseOffset: avatarProfile?.neutralPoseOffset ?? null,
        textureSourceMode: texSourceMode,
        debugViewMode: dbgViewMode,
        extraShadersEnabled: dbgToggles.extraShaders,
        liveVideoTex: needsLiveVideoTex ? liveVideoTexRef.current : null,
        atlasEnabled: dbgToggles.atlas,
        hairEnabled: dbgToggles.hair,
        solvedWeightsOverride,
        idleSignals,
      });

      if (nowMs - lastFitComputeMsRef.current >= 220) {
        lastFitComputeMsRef.current = nowMs;
        const fitPts = sourceLandmarks || canonicalResultLandmarks;
        if (fitPts) {
          telemetryRef.current.fitConfidencePct = computeShapeFitConfidence(
            fitPts,
            activeAspect,
            result?.faceAnatomy3D || personalizedAnatomy || null
          );
        }
      }

      const frameMs = performance.now() - nowMs;
      perfProfiler.recordStage('threeRender', frameMs);
      avatarDebugStore.recordTiming({ threeTotalMs: frameMs, movingAvgFps: movingAvgFpsRef.current });
      perfProfiler.recordThreeInfo({
        calls: gl.info.render.calls,
        triangles: gl.info.render.triangles,
        geometries: gl.info.memory.geometries,
        textures: gl.info.memory.textures,
        pixelRatio: gl.getPixelRatio(),
        headMode: 'arkit_glb',
      });
      return;
    }

    const highlights = layerVisuals.highlightedVertices;
    const pulseBoost = 0.92 + 0.08 * Math.sin(timeRef.current * 4.0);
    const fillOverlayColors = (refLandmarks: Point3D[] | null) => {
      const baseRgba = buffers.baseOverlayRGBA;
      for (let i = 0; i < BASE_FACE_VERTICES; i++) {
        const idx4 = i * 4;
        const vx = buffers.basePos[i * 3];
        if (isScanning) {
          const distLaser = Math.abs(vx - laserX);
          const beamGlow = distLaser < 0.11 ? Math.exp(-(distLaser * distLaser) / 0.0032) : 0;
          baseRgba[idx4] = laserSweepColor.r;
          baseRgba[idx4 + 1] = laserSweepColor.g;
          baseRgba[idx4 + 2] = laserSweepColor.b;
          baseRgba[idx4 + 3] = beamGlow * 0.78;
        } else if (result && pluginVisuals && pluginVisuals.regionTints.length > 0 && refLandmarks) {
          const pA = refLandmarks[i];
          let accR = 0;
          let accG = 0;
          let accB = 0;
          let maxTintW = 0;
          if (pA) {
            for (let tIdx = 0; tIdx < pluginVisuals.regionTints.length; tIdx++) {
              const tint = pluginVisuals.regionTints[tIdx];
              const anchorPt = refLandmarks[tint.anchorLandmark];
              if (!anchorPt) continue;
              const dist = Math.hypot((pA.x - anchorPt.x) * activeAspect, pA.y - anchorPt.y);
              if (dist < tint.radius) {
                const w = (1 - dist / tint.radius) * tint.intensity * pulseBoost;
                if (w > 0.04) {
                  pluginColorObj.setRGB(
                    tint.colorRgb[0] / 255,
                    tint.colorRgb[1] / 255,
                    tint.colorRgb[2] / 255
                  );
                  if (w > maxTintW) {
                    maxTintW = w;
                    accR = pluginColorObj.r;
                    accG = pluginColorObj.g;
                    accB = pluginColorObj.b;
                  }
                }
              }
            }
          }
          baseRgba[idx4] = accR;
          baseRgba[idx4 + 1] = accG;
          baseRgba[idx4 + 2] = accB;
          baseRgba[idx4 + 3] = clamp(maxTintW * 0.78, 0, 0.78);
        } else if (result) {
          const hWeight = clamp((highlights[i] ?? 0) * pulseBoost, 0, 1);
          baseRgba[idx4] = crimsonHotspotColor.r;
          baseRgba[idx4 + 1] = crimsonHotspotColor.g;
          baseRgba[idx4 + 2] = crimsonHotspotColor.b;
          baseRgba[idx4 + 3] = hWeight > 0.05 ? clamp(hWeight * 0.72, 0, 0.72) : 0.0;
        } else {
          baseRgba[idx4] = 0;
          baseRgba[idx4 + 1] = 0;
          baseRgba[idx4 + 2] = 0;
          baseRgba[idx4 + 3] = 0;
        }
      }
    };

    const count = usingExactFrozenLock ? TOTAL_MEDIAPIPE_VERTICES : Math.min(TOTAL_MEDIAPIPE_VERTICES, sourceLandmarks!.length);
    let depthAligned = 0.0;

    // 4. Module 1 & 2: Project 1:1 landmarks with rigid cranial anchor + compute exact live smooth normals!
    if (usingExactFrozenLock && frozenSnapshot) {
      buffers.basePos.set(frozenSnapshot.basePositions.subarray(0, buffers.basePos.length));
      buffers.subPos.set(frozenSnapshot.subPositions);
      buffers.subDepthUV.set(frozenSnapshot.subDepthUVs.subarray(0, buffers.subDepthUV.length));
      buffers.subCleanUV.set(frozenSnapshot.subVideoUVs.subarray(0, buffers.subCleanUV.length));
      buffers.subLiveUV.set(frozenSnapshot.subVideoUVs.subarray(0, buffers.subLiveUV.length));
      tracker.computeRigidSkullBasis(buffers.basePos, skullBasis);
      computeLiveSmoothNormals(buffers.basePos, topo, skullBasis.wAxis, buffers.baseNormals, buffers.subNormals);
      fillOverlayColors(canonicalResultLandmarks);
      buffers.subOverlayRGBA.set(buffers.baseOverlayRGBA.subarray(0, BASE_FACE_VERTICES * 4), 0);
      const parents = topo.midpointParents;
      for (let m = 0; m < topo.subMidpointCount; m++) {
        const a4 = parents[m * 2] * 4;
        const b4 = parents[m * 2 + 1] * 4;
        const d4 = (BASE_FACE_VERTICES + m) * 4;
        buffers.subOverlayRGBA[d4] = 0.5 * (buffers.baseOverlayRGBA[a4] + buffers.baseOverlayRGBA[b4]);
        buffers.subOverlayRGBA[d4 + 1] = 0.5 * (buffers.baseOverlayRGBA[a4 + 1] + buffers.baseOverlayRGBA[b4 + 1]);
        buffers.subOverlayRGBA[d4 + 2] = 0.5 * (buffers.baseOverlayRGBA[a4 + 2] + buffers.baseOverlayRGBA[b4 + 2]);
        buffers.subOverlayRGBA[d4 + 3] = 0.5 * (buffers.baseOverlayRGBA[a4 + 3] + buffers.baseOverlayRGBA[b4 + 3]);
      }
      lastOverlayNonZeroRef.current = true;
      depthAligned = Boolean(depthTexRef.current) ? 1.0 : 0.0;
    } else {
      const guarded = tracker.guardWholeFrame(sourceLandmarks!, delta, isLiveFrontal);
      const ptsSrc = guarded.landmarks;

      // Refresh canonical personal shape for >35° profile mode ONLY when clean & frontal
      if (
        !canonicalResultLandmarks &&
        !frozenSnapshot &&
        liveRawPts &&
        absYawNow < 15 &&
        (!occRes || !occRes.anyOccluded) &&
        !guarded.held &&
        nowMs - lastCanonicalFreezeMsRef.current >= 260
      ) {
        lastCanonicalFreezeMsRef.current = nowMs;
        frozenCanonicalLandmarksRef.current = canonicalize3DFaceLandmarks(liveRawPts, activeAspect);
      }

      const tf = tracker.computeRigidMetricTransform(
        ptsSrc,
        activeAspect,
        zDepthGain,
        hybridState?.yawDeg ?? 0,
        delta,
        Boolean(result)
      );

      const capturedTexPts =
        result && capturedFaceTexture?.landmarks && capturedFaceTexture.landmarks.length >= BASE_FACE_VERTICES
          ? capturedFaceTexture.landmarks
          : null;

      // Compute DepthV2 crop alignment (gates subtle depth micro-relief so 5 Hz lag NEVER ripples the face!)
      let rawMinX = 1.0;
      let rawMaxX = 0.0;
      let rawMinY = 1.0;
      let rawMaxY = 0.0;
      for (let i = 0; i < BASE_FACE_VERTICES && i < count; i++) {
        const uRaw = capturedTexPts ? capturedTexPts[i].x : ptsSrc[i].x;
        const yRaw = capturedTexPts ? capturedTexPts[i].y : ptsSrc[i].y;
        if (uRaw < rawMinX) rawMinX = uRaw;
        if (uRaw > rawMaxX) rawMaxX = uRaw;
        if (yRaw < rawMinY) rawMinY = yRaw;
        if (yRaw > rawMaxY) rawMaxY = yRaw;
      }
      const rawBw = Math.max(0.12, rawMaxX - rawMinX);
      const rawBh = Math.max(0.16, rawMaxY - rawMinY);
      let cropU0 = Math.max(0.0, rawMinX - rawBw * 0.14);
      let cropU1 = Math.min(1.0, rawMaxX + rawBw * 0.14);
      let cropV0 = Math.max(0.0, rawMinY - rawBh * 0.12);
      let cropV1 = Math.min(1.0, rawMaxY + rawBh * 0.10);

      const beBounds = activeDepthBoundsRef.current;
      if (beBounds && beBounds.length === 4) {
        const [bU0, bV0, bU1, bV1] = beBounds;
        const bSpanU = bU1 - bU0;
        const bSpanV = bV1 - bV0;
        if (bSpanU > 0.08 && bSpanV > 0.08) {
          const faceCx = 0.5 * (rawMinX + rawMaxX);
          const faceCy = 0.5 * (rawMinY + rawMaxY);
          const beCx = 0.5 * (bU0 + bU1);
          const beCy = 0.5 * (bV0 + bV1);
          const offU = Math.abs(faceCx - beCx) / bSpanU;
          const offV = Math.abs(faceCy - beCy) / bSpanV;
          if (result || (offU < 0.08 && offV < 0.08 && absYawNow < 20)) {
            cropU0 = bU0;
            cropV0 = bV0;
            cropU1 = bU1;
            cropV1 = bV1;
            depthAligned = result ? 1.0 : clamp(1.0 - Math.max(offU, offV) / 0.08, 0.0, 1.0);
          }
        }
      }

      tracker.projectAndFilterLandmarks({
        sourceLandmarks: ptsSrc,
        replayNextLandmarks,
        replayLerp,
        capturedTexPts,
        tf,
        cropU0,
        cropV0,
        cropSpanU: Math.max(0.05, cropU1 - cropU0),
        cropSpanV: Math.max(0.05, cropV1 - cropV0),
        deltaSec: delta,
        immediate: Boolean(result),
        outBasePos: buffers.basePos,
        outLiveUV: buffers.baseLiveUV,
        outDepthUV: buffers.baseDepthUV,
      });

      // Compute rigid upper-skull basis & smooth outward normals every 3rd frame (NORMAL_RECOMPUTE_STRIDE = 3)
      tracker.computeRigidSkullBasis(buffers.basePos, skullBasis);
      const shouldRecomputeNormals =
        frameIndexRef.current <= 2 ||
        Boolean(result) ||
        frameIndexRef.current % NORMAL_RECOMPUTE_STRIDE === 0;
      if (shouldRecomputeNormals) {
        computeLiveSmoothNormals(buffers.basePos, topo, skullBasis.wAxis, buffers.baseNormals, buffers.subNormals);
      }

      // Module 3: Progressively bake pure-sRGB 512x512 Clean UV Atlas in background (0ms hand fallback shield!)
      if (isLiveFrontal && liveVidReady && liveVideoTexRef.current && !guarded.held) {
        textureModule.maybeBakeFrame({
          gl,
          nowMs,
          landmarks: liveRawPts!,
          videoAspect: activeAspect,
          liveVideoTex: liveVideoTexRef.current,
          depthTex: depthTexRef.current ?? placeholders.depthTex,
          hasDepthMap: Boolean(depthTexRef.current) && depthAligned > 0.3,
          liveVideoUVs: buffers.baseLiveUV,
          liveDepthUVs: buffers.baseDepthUV,
          skinBaseRgb: skinToneRgbRef.current,
          absYawDeg: absYawNow,
          absPitchDeg: absPitchNow,
          occludedFraction: occRes?.occludedFraction ?? 0,
          forceInitial: !textureModule.hasCleanBaseline,
        });
      }

      if (capturedTexPts) {
        buffers.baseCleanUV.set(buffers.baseLiveUV);
      } else if (textureModule.canonicalReady) {
        buffers.baseCleanUV.set(textureModule.canonicalUVs);
      } else {
        buffers.baseCleanUV.set(buffers.baseLiveUV);
      }

      const needsOverlay = isScanning || Boolean(result);
      if (needsOverlay) {
        fillOverlayColors(ptsSrc);
        lastOverlayNonZeroRef.current = true;
      } else if (lastOverlayNonZeroRef.current) {
        buffers.baseOverlayRGBA.fill(0);
        buffers.subOverlayRGBA.fill(0);
        surfaceGeom.attributes.aOverlayColor.needsUpdate = true;
        lastOverlayNonZeroRef.current = false;
      }

      // Module 1: Update subdivided (Q3/Q2: 3,408 tris) OR base 468-vert (Q1/Q0: 852 tris) buffers in place!
      if (useBaseMeshOnly) {
        buffers.subPos.set(buffers.basePos.subarray(0, BASE_FACE_VERTICES * 3), 0);
        buffers.subLiveUV.set(buffers.baseLiveUV.subarray(0, BASE_FACE_VERTICES * 2), 0);
        buffers.subCleanUV.set(buffers.baseCleanUV.subarray(0, BASE_FACE_VERTICES * 2), 0);
        buffers.subDepthUV.set(buffers.baseDepthUV.subarray(0, BASE_FACE_VERTICES * 2), 0);
        if (needsOverlay) {
          buffers.subOverlayRGBA.set(buffers.baseOverlayRGBA.subarray(0, BASE_FACE_VERTICES * 4), 0);
        }
      } else {
        updateSubdividedFaceBuffers({
          topo,
          basePos: buffers.basePos,
          baseNormals: buffers.baseNormals,
          baseLiveUV: buffers.baseLiveUV,
          baseCleanUV: buffers.baseCleanUV,
          baseDepthUV: buffers.baseDepthUV,
          baseOverlayRGBA: buffers.baseOverlayRGBA,
          subPos: buffers.subPos,
          subLiveUV: buffers.subLiveUV,
          subCleanUV: buffers.subCleanUV,
          subDepthUV: buffers.subDepthUV,
          subOverlayRGBA: buffers.subOverlayRGBA,
          updateOverlay: needsOverlay,
          phongStrength: 0.14,
        });
      }
    }

    // Upload updated geometry buffers to GPU (normals only when recomputed every 3rd frame!)
    surfaceGeom.attributes.position.needsUpdate = true;
    if (
      usingExactFrozenLock ||
      frameIndexRef.current <= 2 ||
      Boolean(result) ||
      frameIndexRef.current % NORMAL_RECOMPUTE_STRIDE === 0
    ) {
      surfaceGeom.attributes.normal.needsUpdate = true;
    }
    surfaceGeom.attributes.uv.needsUpdate = true;
    surfaceGeom.attributes.aCleanUv.needsUpdate = true;
    surfaceGeom.attributes.aDepthUv.needsUpdate = true;
    if (isScanning || result) {
      surfaceGeom.attributes.aOverlayColor.needsUpdate = true;
    }

    // Keep headGroup pinned cleanly at world (0,0,0) — ZERO Box3.getCenter() bounce!
    if (headGroupRef.current) {
      headGroupRef.current.position.set(0, 0, 0);
      if (hybridState) {
        headGroupRef.current.quaternion.copy(hybridState.groupQuaternion);
      } else {
        headGroupRef.current.quaternion.identity();
      }
      headGroupRef.current.updateMatrixWorld();
    }

    // 5. Module 5: Update Solid Cranium, Neck, Attached Ears, Eyeballs, Sealed Mouth Cavity, Teeth, Tongue & Overlays
    const showSurface = surfaceMode !== 'wireframe';
    updateFacialAnatomyMeshes({
      refs: {
        craniumShell: craniumMeshRef.current,
        craniumGeom,
        neckMesh: neckMeshRef.current,
        neckGeom,
        rightEar: rightEarMeshRef.current,
        leftEar: leftEarMeshRef.current,
        mouthCavity: mouthCavityMeshRef.current,
        mouthCavityGeom,
        upperTeeth: upperTeethRef.current,
        lowerTeeth: lowerTeethRef.current,
        tongue: tongueRef.current,
        rightEyeball: rightEyeballRef.current,
        leftEyeball: leftEyeballRef.current,
      },
      basePos: buffers.basePos,
      landmarkCount: count,
      basis: skullBasis,
      expr: {
        jawOpen,
        jawShift,
        jawForward,
        mouthClose,
        mouthUpperUp,
        mouthLowerDown,
        mouthSmile,
        mouthPucker,
        mouthFunnel,
        tongueOut,
        eyeBlinkL,
        eyeBlinkR,
        eyeSquintL,
        eyeSquintR,
        eyeWideL,
        eyeWideR,
        eyeLookH,
        eyeLookV,
      },
      showSurface,
      usingExactFrozenLock,
      earHeightRatio: result?.earAnalysis?.earHeightRatio ?? 0.34,
    });

    updateClinicalOverlayGeometries({
      geoms: {
        cranialHaloGeom,
        mandibleArchGeom,
        symmetryAxisGeom,
        occlusalPlaneGeom,
        jawMidlineRefGeom,
        sagittalProfileGeom,
        sagittalChinDepthVecGeom,
        rightCondyle: rightCondyleRef.current,
        leftCondyle: leftCondyleRef.current,
        chinMarker: chinMarkerRef.current,
      },
      basePos: buffers.basePos,
      baseNormals: buffers.baseNormals,
      basis: skullBasis,
      showVectors,
      activeLayer,
      showSymmetryAxis: layerVisuals.showSymmetryAxis,
      result,
      timeSec: timeRef.current,
    });

    // Project callout pins & BioFace3D vectors
    const projectedList: ProjectedCallout2D[] = [];
    const toWorldUV = (lx: number, ly: number, lz: number): [number, number] => {
      projVec.set(lx, ly, lz);
      if (headGroupRef.current) headGroupRef.current.localToWorld(projVec);
      projVec.project(camera);
      return [(projVec.x + 1) * 0.5, (1 - projVec.y) * 0.5];
    };

    for (let cIdx = 0; cIdx < calloutMarkers.length; cIdx++) {
      const c = calloutMarkers[cIdx];
      const lmIdx = c.landmarkIndex < count ? c.landmarkIndex : 168;
      const src = lmIdx * 3;
      const nx = buffers.baseNormals[src];
      const ny = buffers.baseNormals[src + 1];
      const nz = buffers.baseNormals[src + 2];
      const ax = buffers.basePos[src] + nx * 0.018;
      const ay = buffers.basePos[src + 1] + ny * 0.018;
      const az = buffers.basePos[src + 2] + nz * 0.018;
      const sideSign = ax >= -0.02 ? 1 : -1;
      const tx = ax + skullBasis.uAxis.x * sideSign * 0.11 + nx * 0.04;
      const ty = ay + (cIdx % 2 === 0 ? 0.045 : -0.045) + ny * 0.04;
      const tz = az + skullBasis.uAxis.z * sideSign * 0.11 + nz * 0.04;

      calloutDotRefs.current[cIdx]?.position.set(ax, ay, az);
      calloutHaloRefs.current[cIdx]?.position.set(ax, ay, az);
      calloutTipRefs.current[cIdx]?.position.set(tx, ty, tz);

      const lpAttr = c.leaderPinGeom.attributes.position as THREE.BufferAttribute;
      const lpArr = lpAttr.array as Float32Array;
      lpArr[0] = ax;
      lpArr[1] = ay;
      lpArr[2] = az;
      lpArr[3] = tx;
      lpArr[4] = ty;
      lpArr[5] = tz;
      lpAttr.needsUpdate = true;

      if (gl?.domElement) {
        const aUV = toWorldUV(ax, ay, az);
        const tUV = toWorldUV(tx, ty, tz);
        projectedList.push({
          id: c.id,
          title: c.title,
          detail: c.detail,
          severity: c.severity,
          anchorUV: aUV,
          elbowUV: tUV,
          labelUV: tUV,
          side: sideSign > 0 ? 'right' : 'left',
        });
      }
    }
    if (gl?.domElement) {
      (gl.domElement as any).__neuropainCallouts = projectedList;
    }

    for (let vIdx = 0; vIdx < pluginVectorLines.length; vIdx++) {
      const pv = pluginVectorLines[vIdx];
      const lmIdx = pv.landmarkIndex < count ? pv.landmarkIndex : 168;
      const src = lmIdx * 3;
      const sx = buffers.basePos[src] + buffers.baseNormals[src] * 0.018;
      const sy = buffers.basePos[src + 1] + buffers.baseNormals[src + 1] * 0.018;
      const sz = buffers.basePos[src + 2] + buffers.baseNormals[src + 2] * 0.018;
      const ex = sx + pv.dx * 1.85;
      const ey = sy + pv.dy * 1.85;
      const ez = sz + pv.dz * 1.85;
      const vAttr = pv.vecGeom.attributes.position as THREE.BufferAttribute;
      const vArr = vAttr.array as Float32Array;
      vArr[0] = sx;
      vArr[1] = sy;
      vArr[2] = sz;
      vArr[3] = ex;
      vArr[4] = ey;
      vArr[5] = ez;
      vAttr.needsUpdate = true;
      pluginTipRefs.current[vIdx]?.position.set(ex, ey, ez);
    }

    // 6. Module 4: Update Dual-Source Photorealistic Face + Ear + Eyeball + Tongue Uniforms
    const isWireOnly = surfaceMode === 'wireframe';
    const modeFloat = isWireOnly ? 2.0 : 0.0;
    const isDarkF = theme === 'dark' ? 1.0 : 0.0;
    const activeRgb =
      usingExactFrozenLock && frozenSnapshot ? frozenSnapshot.skinToneRgb : skinToneRgbRef.current;

    const fu = faceShaderMat.uniforms;
    const useLiveVideoNow = !result && !usingFrozenProfileShape && liveVidReady && Boolean(liveVideoTexRef.current);
    fu.uUseLiveVideo.value = useLiveVideoNow ? 1.0 : 0.0;
    fu.uLiveVideoTex.value = useLiveVideoNow && liveVideoTexRef.current ? liveVideoTexRef.current : placeholders.skinTex;

    if (frozenSkinTexRef.current) {
      fu.uCleanFaceTex.value = frozenSkinTexRef.current;
      fu.uHasCleanFaceTex.value = 1.0;
    } else if (textureModule.hasCleanBaseline) {
      fu.uCleanFaceTex.value = textureModule.texture;
      fu.uHasCleanFaceTex.value = 1.0;
    } else {
      fu.uCleanFaceTex.value = placeholders.skinTex;
      fu.uHasCleanFaceTex.value = 0.0;
    }

    const profileBlend = usingFrozenProfileShape ? 1.0 : clamp((absYawNow - 22) / 14, 0, 1);
    const globalOcc = occRes ? clamp((occRes.occludedFraction - 0.14) / 0.28, 0, 1) : 0.0;

    fu.uHeadBasis.value.copy(skullBasis.headBasisMat3);
    fu.uDepthAligned.value = depthAligned;
    fu.uDepthStrength.value = clamp(0.022 * zDepthGain, 0.0, 0.028);
    fu.uNormalStrength.value = 0.14;
    fu.uProfileBlend.value = profileBlend;
    fu.uGlobalOcc.value = globalOcc;
    fu.uRenderMode.value = modeFloat;
    fu.uIsDarkTheme.value = isDarkF;
    fu.uDisableWrinkles.value = disableWrinklesNow ? 1.0 : 0.0;
    fu.uOpacity.value = isWireOnly ? 0.14 : 0.99;
    fu.uCheekPuff.value = cheekPuffVal;
    fu.uCheekSquintL.value = cheekSquintL;
    fu.uCheekSquintR.value = cheekSquintR;
    fu.uMouthPucker.value = mouthPucker;
    fu.uMouthFunnel.value = mouthFunnel;
    fu.uMouthSmile.value = mouthSmile;
    fu.uMouthFrown.value = mouthFrown;
    fu.uMouthRollUpper.value = mouthRollUpper;
    fu.uMouthRollLower.value = mouthRollLower;
    fu.uMouthStretch.value = mouthStretch;
    fu.uBrowInnerUp.value = browInnerUp;
    fu.uBrowDownL.value = browDownL;
    fu.uBrowDownR.value = browDownR;
    fu.uBrowOuterUpL.value = browOuterUpL;
    fu.uBrowOuterUpR.value = browOuterUpR;
    fu.uNoseSneerL.value = noseSneerL;
    fu.uNoseSneerR.value = noseSneerR;
    fu.uEyeSquintL.value = eyeSquintL;
    fu.uEyeSquintR.value = eyeSquintR;
    fu.uEyeBlinkL.value = eyeBlinkL;
    fu.uEyeBlinkR.value = eyeBlinkR;
    fu.uSkinBaseColor.value.setRGB(activeRgb[0], activeRgb[1], activeRgb[2], THREE.SRGBColorSpace);
    faceShaderMat.depthWrite = !isWireOnly;
    faceShaderMat.side = isWireOnly ? THREE.DoubleSide : THREE.FrontSide;

    const cu = craniumShaderMat.uniforms;
    cu.uRenderMode.value = modeFloat;
    cu.uIsDarkTheme.value = isDarkF;
    cu.uOpacity.value = isWireOnly ? 0.14 : 0.995;
    cu.uSkinBaseColor.value.copy(fu.uSkinBaseColor.value);
    craniumShaderMat.depthWrite = !isWireOnly;

    const eu = earShaderMat.uniforms;
    eu.uRenderMode.value = modeFloat;
    eu.uIsDarkTheme.value = isDarkF;
    eu.uOpacity.value = isWireOnly ? 0.22 : 0.99;
    eu.uSkinBaseColor.value.copy(fu.uSkinBaseColor.value);
    earShaderMat.depthWrite = !isWireOnly;

    const ambLum = liveLightingLumRef?.current ?? 110;
    const legacyPupilRadius =
      PUPIL_RADIUS_DIM + (PUPIL_RADIUS_BRIGHT - PUPIL_RADIUS_DIM) * clamp((ambLum - 42) / 130, 0, 1);

    const reyu = rightEyeballShaderMat.uniforms;
    reyu.uRenderMode.value = modeFloat;
    reyu.uOpacity.value = isWireOnly ? 0.0 : 1.0;
    reyu.uEyeBlink.value = eyeBlinkR;
    reyu.uEyeSquint.value = eyeSquintR;
    reyu.uPupilRadius.value = legacyPupilRadius;
    rightEyeballShaderMat.depthWrite = !isWireOnly;

    const leyu = leftEyeballShaderMat.uniforms;
    leyu.uRenderMode.value = modeFloat;
    leyu.uOpacity.value = isWireOnly ? 0.0 : 1.0;
    leyu.uEyeBlink.value = eyeBlinkL;
    leyu.uEyeSquint.value = eyeSquintL;
    leyu.uPupilRadius.value = legacyPupilRadius;
    leftEyeballShaderMat.depthWrite = !isWireOnly;

    const tu = tongueShaderMat.uniforms;
    tu.uTongueOut.value = tongueOut;
    tu.uJawOpen.value = jawOpen;
    tu.uMouthSmile.value = mouthSmile;
    tu.uMouthPucker.value = mouthPucker;
    tu.uMouthFunnel.value = mouthFunnel;
    tu.uRenderMode.value = modeFloat;
    tu.uOpacity.value = isWireOnly ? 0.0 : 0.99;
    tongueShaderMat.depthWrite = !isWireOnly;

    if (wireMatRef.current) {
      wireMatRef.current.color.copy(holoWireColorObj);
      // Zero stray debug mesh wireframes in solid Teri mode (show cleanly in To'r wireframe & active scan)
      wireMatRef.current.opacity = isWireOnly ? 0.46 : isScanning ? 0.22 : 0.0;
    }

    if (showVectors || isWireOnly || isScanning || result) {
      for (let i = 0; i < BASE_FACE_VERTICES && i < count; i++) {
        const idx3 = i * 3;
        buffers.contPos[idx3] = buffers.basePos[idx3] + buffers.baseNormals[idx3] * 0.0028;
        buffers.contPos[idx3 + 1] = buffers.basePos[idx3 + 1] + buffers.baseNormals[idx3 + 1] * 0.0028;
        buffers.contPos[idx3 + 2] = buffers.basePos[idx3 + 2] + buffers.baseNormals[idx3 + 2] * 0.0028;
      }
      wireGeom.attributes.position.needsUpdate = true;
      contourGeom.attributes.position.needsUpdate = true;
      eyeContourGeom.attributes.position.needsUpdate = true;
    }

    if (nowMs - lastFitComputeMsRef.current >= 165) {
      lastFitComputeMsRef.current = nowMs;
      const fitPts = sourceLandmarks || canonicalResultLandmarks;
      if (fitPts) {
        telemetryRef.current.fitConfidencePct = computeShapeFitConfidence(
          fitPts,
          activeAspect,
          result?.faceAnatomy3D || personalizedAnatomy || null
        );
      }
    }

    perfProfiler.recordStage('threeRender', performance.now() - nowMs);
    perfProfiler.recordThreeInfo({
      calls: gl.info.render.calls,
      triangles: gl.info.render.triangles,
      geometries: gl.info.memory.geometries,
      textures: gl.info.memory.textures,
      pixelRatio: gl.getPixelRatio(),
      headMode: 'legacy_mesh',
    });
  });

  const contourColor = theme === 'dark' ? '#67e8f9' : '#0F4C81';
  const eyeContourColor = theme === 'dark' ? '#a5f3fc' : '#0369A1';
  const wireColor = theme === 'dark' ? '#38bdf8' : '#0284C7';
  const haloColor = theme === 'dark' ? '#e2e8f0' : '#64748b';
  const jawIssue = Boolean(result?.jawTMJ?.jawIssueDetected);
  const affectedJaw = result?.jawTMJ?.affectedJawSide || 'none';
  const showSurface = surfaceMode !== 'wireframe';

  const useArkitPrimaryNow = !USE_LEGACY_MESH && arkitReady;

  return (
    <>
      {/* STEP 2 PRIMARY PATH: ARKit-52 Rigged Head GLB (with CIELAB skin tint + studio PBR + Teri/To'r/Konturlar) */}
      <group ref={arkitMountRef} name="ArkitHeadPrimaryGroup" visible={useArkitPrimaryNow} />

      {/* 7-Step Scan Laser Plane (shared across ARKit GLB and Legacy Mesh) */}
      <group ref={laserGroupRef} visible={isScanning}>
        <mesh position={[0, 0, 0.72]}>
          <planeGeometry args={[0.022, 2.35]} />
          <meshBasicMaterial
            color={theme === 'dark' ? '#22d3ee' : '#0284C7'}
            transparent
            opacity={0.88}
            side={THREE.DoubleSide}
          />
        </mesh>
        <mesh position={[0, 0, 0.64]}>
          <planeGeometry args={[0.16, 2.35]} />
          <meshBasicMaterial
            color={theme === 'dark' ? '#06b6d4' : '#0284C7'}
            transparent
            opacity={0.14}
            side={THREE.DoubleSide}
          />
        </mesh>
      </group>

      {/* LEGACY PATH (behind USE_LEGACY_MESH or automatic GLB load fallback) */}
      <group ref={headGroupRef} name="PhotorealisticFaceTwin" visible={!useArkitPrimaryNow}>
      {/* 1. Recessed Anatomical Interior: Mouth Cavity, Teeth, Tongue & 3D Eyeballs */}
      <mesh
        ref={mouthCavityMeshRef}
        geometry={mouthCavityGeom}
        material={mouthCavityMat}
        visible={false}
        renderOrder={1}
      />
      <mesh
        ref={upperTeethRef}
        geometry={upperTeethGeom}
        material={teethMat}
        visible={false}
        renderOrder={1}
      />
      <mesh
        ref={lowerTeethRef}
        geometry={lowerTeethGeom}
        material={teethMat}
        visible={false}
        renderOrder={1}
      />
      <mesh
        ref={tongueRef}
        geometry={tongueGeom}
        material={tongueShaderMat}
        visible={false}
        renderOrder={1}
      />
      <mesh
        ref={rightEyeballRef}
        geometry={eyeballGeom}
        material={rightEyeballShaderMat}
        visible={showSurface}
        renderOrder={4}
      />
      <mesh
        ref={leftEyeballRef}
        geometry={eyeballGeom}
        material={leftEyeballShaderMat}
        visible={showSurface}
        renderOrder={4}
      />

      {/* 2. Closed Solid 3D Cranium, Back-of-Head & Upper Neck Bust (CIELAB skin matched) */}
      <mesh ref={craniumMeshRef} geometry={craniumGeom} material={craniumShaderMat} renderOrder={2} />
      <mesh ref={neckMeshRef} geometry={neckGeom} material={craniumShaderMat} renderOrder={2} />

      {/* 3. Legacy Face Mesh (feathered perimeter alpha blends over cranium at renderOrder=3) */}
      <mesh geometry={surfaceGeom} material={faceShaderMat} renderOrder={3} />

      {/* 4. Sculpted Anatomical 3D Human Ears fused onto temporal cranium walls */}
      <mesh ref={rightEarMeshRef} geometry={rightEarGeom} material={earShaderMat} renderOrder={3} />
      <mesh ref={leftEarMeshRef} geometry={leftEarGeom} material={earShaderMat} renderOrder={3} />

      {/* 5. Precision Topological Wireframe & 478-NQ + TMJ YOYI Contours */}
      <lineSegments geometry={wireGeom} renderOrder={5}>
        <lineBasicMaterial
          ref={wireMatRef}
          color={wireColor}
          transparent
          opacity={showSurface ? 0.0 : 0.46}
          depthWrite={false}
        />
      </lineSegments>

      {(showVectors || activeLayer === 'jaw') && <primitive object={mandibleArchObj} />}

      {(showVectors || !showSurface) && (
        <lineSegments geometry={eyeContourGeom} renderOrder={9}>
          <lineBasicMaterial
            color={eyeContourColor}
            transparent
            opacity={showSurface ? 0.22 : 0.84}
            depthWrite={false}
          />
        </lineSegments>
      )}

      {showVectors && (
        <lineSegments geometry={contourGeom} renderOrder={8}>
          <lineBasicMaterial
            color={contourColor}
            transparent
            opacity={showSurface ? (theme === 'dark' ? 0.24 : 0.30) : 0.76}
            depthWrite={false}
          />
        </lineSegments>
      )}

      {/* Hide floating wireframe cranial hoops in Teri (Skin) mode; show cleanly in To'r wireframe mode */}
      {showVectors && !showSurface && (
        <lineSegments geometry={cranialHaloGeom} renderOrder={3}>
          <lineBasicMaterial
            color={haloColor}
            transparent
            opacity={theme === 'dark' ? 0.30 : 0.34}
          />
        </lineSegments>
      )}

      {/* Legacy laser placeholder removed from inside headGroupRef (rendered at root for both paths) */}

      {result && layerVisuals.showSymmetryAxis && <primitive object={symmetryLineObj} />}

      {activeLayer === 'jaw' && (
        <group>
          <primitive object={jawMidlineObj} />
          <primitive object={occlusalPlaneObj} />
          <primitive object={sagittalProfileObj} />
          <primitive object={sagittalDepthVecObj} />

          <mesh ref={rightCondyleRef} renderOrder={25}>
            <sphereGeometry args={[0.042, 16, 16]} />
            <meshBasicMaterial
              color={
                jawIssue && (affectedJaw === 'right' || affectedJaw === 'bilateral')
                  ? '#DC2626'
                  : '#10b981'
              }
              transparent
              opacity={0.88}
              depthTest={false}
            />
          </mesh>

          <mesh ref={leftCondyleRef} renderOrder={25}>
            <sphereGeometry args={[0.042, 16, 16]} />
            <meshBasicMaterial
              color={
                jawIssue && (affectedJaw === 'left' || affectedJaw === 'bilateral')
                  ? '#DC2626'
                  : '#10b981'
              }
              transparent
              opacity={0.88}
              depthTest={false}
            />
          </mesh>

          <mesh ref={chinMarkerRef} renderOrder={26}>
            <sphereGeometry args={[0.034, 14, 14]} />
            <meshBasicMaterial color={jawIssue ? '#f59e0b' : '#22d3ee'} depthTest={false} />
          </mesh>
        </group>
      )}

      {calloutMarkers.map((c, idx) => (
        <group key={c.id}>
          <mesh
            ref={(el) => {
              calloutDotRefs.current[idx] = el;
            }}
            position={c.anchor}
            renderOrder={26}
          >
            <sphereGeometry args={[0.024, 14, 14]} />
            <meshBasicMaterial color={c.dotHex} depthTest={false} />
          </mesh>
          <mesh
            ref={(el) => {
              calloutHaloRefs.current[idx] = el;
            }}
            position={c.anchor}
            renderOrder={25}
          >
            <sphereGeometry args={[0.044, 14, 14]} />
            <meshBasicMaterial color={c.dotHex} transparent opacity={0.26} depthTest={false} />
          </mesh>
          <primitive object={c.leaderPinObj} />
          <mesh
            ref={(el) => {
              calloutTipRefs.current[idx] = el;
            }}
            position={c.elbow}
            renderOrder={26}
          >
            <sphereGeometry args={[0.012, 10, 10]} />
            <meshBasicMaterial color={c.dotHex} depthTest={false} />
          </mesh>
        </group>
      ))}

      {pluginVectorLines.map((v, idx) => (
        <group key={v.id}>
          <primitive object={v.lineObj} />
          <mesh
            ref={(el) => {
              pluginTipRefs.current[idx] = el;
            }}
            position={v.tip}
            renderOrder={28}
          >
            <sphereGeometry args={[0.022, 12, 12]} />
            <meshBasicMaterial color={v.color} depthTest={false} />
          </mesh>
        </group>
      ))}
      </group>
    </>
  );
}
