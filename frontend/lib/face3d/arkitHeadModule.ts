'use client';

import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';
import { KTX2Loader } from 'three/examples/jsm/loaders/KTX2Loader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import { ARKIT_52_NAMES, OneEuroFilter } from '@/lib/OneEuroFilter';
import { rgbToCielab } from '@/lib/biomarkerAnalyzer';
import { SHARED_FACE_REGIONS } from '@/lib/faceRegionsGenerated';
import { clamp } from '@/lib/facialMath';
import {
  buildArkitOralCavityGeometry,
  buildEyeballGeometry,
  buildTeethArchGeometry,
  buildTongueGeometry,
  createEyeballShaderMaterial,
  createTongueShaderMaterial,
} from '@/lib/faceAnatomyMeshes';
import { BS_IDX } from '@/lib/face3d/faceTrackingModule';
import { createPersonalHairRig, type PersonalHairRig } from '@/lib/avatar/hair';
import { createEyebrowStrandCards } from '@/lib/avatar/avatarUtils';
import {
  avatarDebugStore,
  createUvCheckerboardTexture,
  type AvatarDebugViewMode,
  type AvatarTextureSourceMode,
  type EyeSocketProbeSnapshot,
} from '@/lib/avatar/avatarDebug';
import {
  MIRROR_PREVIEW,
  computeBlendshapeEyeGazeInViewer,
  computeSubjectEyeGazeInViewer,
  expectedViewerSideSignForSubjectChannel,
  parseMediaPipeFacialMatrix,
  shouldSwapMorphLeftRight,
  subjectPoseToViewerEuler,
  subjectTranslationToViewer,
  swapArkitLeftRightName,
} from '@/lib/avatar/coords';
import {
  buildEyeSocketRigData,
  enforceEyeSocketWrapConstraint,
  seatEyeballsFromLidMargins,
  type EyeSocketRigData,
} from '@/lib/avatar/eyeSockets';
import { LandmarkBlendshapeSolver } from '@/lib/avatar/solver';
import { installExtraMorphTargets, type InstalledExtraMorphs } from '@/lib/avatar/extraMorphs';
import type { Point3D } from '@/types/diagnostic';

/**
 * Primary ARKit-rigged 3D head model path (swappable config constant).
 * Default uses the Three.js reference `facecap.glb` (52 ARKit morph targets, eyes, teeth, neck).
 *
 * TODO (Model Swap): To use a different ARKit-52 compatible head GLB (e.g. Ready Player Me,
 * Blender/MetaHuman export with 52 ARKit blendshapes, eyes, teeth, tongue & neck), place the
 * `.glb` under `frontend/public/models/` and update `ARKIT_HEAD_MODEL_URL` below.
 * If the GLB file is missing or fails to decode, the loader automatically falls back to the
 * legacy landmark-reconstructed mesh path (`USE_LEGACY_MESH`).
 */
export const ARKIT_HEAD_MODEL_URL = '/models/facecap.glb';

/**
 * Feature flag for the legacy MediaPipe-reconstructed head path.
 * Default `false` = STEP 2 ARKit-rigged GLB primary path.
 * Set to `true` to force the legacy landmark mesh (with Step 5 seam/cap clean-up).
 */
export const USE_LEGACY_MESH = false;

/** Slow exponential moving average time constant (seconds) for CIELAB skin tinting (no flicker). */
export const SKIN_TONE_EMA_TAU_SEC = 2.0;

/** Blend strength toward measured CIELAB->sRGB skin color while preserving GLB crease AO detail. */
export const SKIN_TINT_STRENGTH = 0.84;

/** Normalized visual head height in Three.js world units (fits camera at z=3.35, fov=38°). */
export const ARKIT_HEAD_TARGET_HEIGHT = 1.92;

/** Subtle clamped head translation multiplier from MediaPipe facialTransformationMatrix (cm -> world). */
export const ARKIT_TRANSLATION_SCALE = 0.012;

/** Default iris color (natural warm brown, configurable). */
export const DEFAULT_IRIS_COLOR_HEX = '#5b3a24';

/** Pupil diameter bounds responding gently to ambient scene luminance. */
export const PUPIL_RADIUS_BRIGHT = 0.125;
export const PUPIL_RADIUS_DIM = 0.212;
export const EYE_MAX_YAW_RAD = 0.46; // ~26.4° natural human horizontal gaze
export const EYE_MAX_PITCH_RAD = 0.34; // ~19.5° natural human vertical gaze

/** Mouth-openness visibility thresholds (strictly hide teeth when lips are closed). */
export const TEETH_OPEN_THRESHOLD = 0.095;
export const TONGUE_OPEN_THRESHOLD = 0.135;
export const TEETH_WIDTH_SCALE_MIN = 0.80;
export const TEETH_WIDTH_SCALE_MAX = 1.24;
export const TEETH_HEIGHT_SCALE_MIN = 0.86;
export const TEETH_HEIGHT_SCALE_MAX = 1.18;

export interface CielabSample {
  l: number;
  a: number;
  b: number;
  srgb01: [number, number, number];
  pixelCount: number;
}

export interface EyeSocketAnchor {
  /** Center position inside `normalizedRoot` local coordinates */
  center: THREE.Vector3;
  /** Eyeball radius inside `normalizedRoot` local coordinates */
  radius: number;
  /** Original GLB eye node/mesh if present */
  glbMesh: THREE.Mesh | null;
  glbParent: THREE.Object3D | null;
}

export interface MouthCavityAnchor {
  center: THREE.Vector3;
  width: number;
  height: number;
  depth: number;
  glbTeethMeshes: THREE.Mesh[];
}

export interface LoadedArkitHeadAsset {
  /** Normalized root group centered at origin, facing +Z, scaled to ARKIT_HEAD_TARGET_HEIGHT */
  normalizedRoot: THREE.Group;
  /** Raw GLTF scene inside normalizedRoot */
  gltfScene: THREE.Group;
  /** Base uniform scale applied to gltfScene inside normalizedRoot */
  baseScale: number;
  /** All meshes carrying ARKit morph targets */
  morphMeshes: Array<{
    mesh: THREE.Mesh;
    /** Maps index in ARKIT_52_NAMES -> morphTargetInfluences index (or -1 if absent) */
    arkitToMorphIdx: Int16Array;
  }>;
  /** Skin materials (head + neck + ears) tinted by CIELAB skin color (fast MeshStandardMaterial for MX130) */
  skinMaterials: THREE.MeshStandardMaterial[];
  /** Original GLB maps preserved so deleting a personal avatar restores generic head cleanly */
  origSkinMaps: Array<THREE.Texture | null>;
  /** Custom shader uniform references for live skin tinting, 1s atlas crossfade, and Atlas/Jonli/Aralash mode */
  skinTintUniforms: Array<{
    uSkinTintRgb: { value: THREE.Color };
    uSkinTintStrength: { value: number };
    uHasPersonalAtlas: { value: number };
    uPrevAtlasTex: { value: THREE.Texture };
    uAtlasCrossfade: { value: number };
    uLiveVideoTex: { value: THREE.Texture };
    uTexSourceMode: { value: number };
    uLiveBlendWeight: { value: number };
    uLiveFaceRect: { value: THREE.Vector4 };
    uHeadCenter: { value: THREE.Vector3 };
    uHeadSize: { value: THREE.Vector3 };
    uDebugViewMode: { value: number };
    uExtraShadersOn: { value: number };
    uLeftEyeCenter: { value: THREE.Vector3 };
    uRightEyeCenter: { value: THREE.Vector3 };
  }>;
  /** Milestone 1 personal hair shell/cards rig + procedural eyebrow strand cards */
  hairRig: PersonalHairRig;
  eyebrowCards: {
    group: THREE.Group;
    setColor: (srgb: [number, number, number]) => void;
    setWireframe: (w: boolean) => void;
    dispose: () => void;
  };
  /** Precomputed eye-socket wrap rig (Part A4) */
  eyeSocketRig: EyeSocketRigData | null;
  /** Part B1 landmark-fitted blendshape solver (<= 1.5 ms budget) */
  blendshapeSolver: LandmarkBlendshapeSolver | null;
  /** Part B2 installed procedural extra morph channels (cheekPuffL/R, cheekSuckL/R, lipRollIn, etc.) */
  extraMorphs: InstalledExtraMorphs | null;
  /** Re-seat eyeballs from current lid margins & enforce 0.00 mm wrap clearance */
  reseatEyesAndWrapLids: (eyeScale: number, protrusionDeltaMm: number, applyWrap: boolean) => EyeSocketProbeSnapshot | null;
  /** True when headMesh geometry/morphs were X-reflected with swapped winding for MIRROR_PREVIEW */
  geometryMirroredForPreview: boolean;
  /** True when GLB morph targets were authored in Subject Anatomical Space (+X = subject left) */
  morphsAreSubjectAnatomical: boolean;
  /** Bind or clear a baked personal 1024/512 albedo atlas texture (optional smooth crossfade in seconds) */
  setPersonalAtlasTexture: (tex: THREE.Texture | null, crossfadeSec?: number) => void;
  /** Advance smooth atlas crossfade animation (call once per render frame) */
  stepAtlasCrossfade: (deltaSec: number) => void;
  /** Step A0 diagnostic view mode switcher (key V cycles) */
  setDebugViewMode: (mode: AvatarDebugViewMode) => void;
  /** Step A diagnostic UV checkerboard toggle */
  setUvCheckerEnabled: (enabled: boolean) => void;
  /** Contour overlay meshes sharing exact morph geometry/influences for the "Konturlar" button */
  contourMeshes: THREE.Mesh[];
  contourMaterial: THREE.MeshBasicMaterial;
  /** True when GLB eyeLeft is at -X (viewer-left, e.g. facecap.glb); false when anatomical (+X) */
  glbIsMirrorSpace: boolean;
  /** Detected eye socket anchors in normalizedRoot space (viewer-left = subject left in mirror) */
  leftEye: EyeSocketAnchor;
  rightEye: EyeSocketAnchor;
  /** Step 3 procedural iris/pupil/sclera spherical eyeball meshes mounted in normalizedRoot */
  procLeftEyeMesh: THREE.Mesh;
  procRightEyeMesh: THREE.Mesh;
  procLeftEyeMat: THREE.ShaderMaterial;
  procRightEyeMat: THREE.ShaderMaterial;
  procEyeGeom: THREE.BufferGeometry;
  /** Detected mouth/teeth anchor in normalizedRoot space */
  mouth: MouthCavityAnchor;
  /** Step 4 articulated oral cavity, skull-fixed upper teeth, jaw-driven lower teeth, and pink specular tongue */
  oralCavityMesh: THREE.Mesh;
  upperTeethMesh: THREE.Mesh;
  lowerTeethMesh: THREE.Mesh;
  tongueMesh: THREE.Mesh;
  oralCavityMat: THREE.MeshBasicMaterial;
  teethMat: THREE.MeshStandardMaterial;
  tongueMat: THREE.ShaderMaterial;
  oralCavityGeom: THREE.BufferGeometry;
  upperTeethGeom: THREE.BufferGeometry;
  lowerTeethGeom: THREE.BufferGeometry;
  tongueGeom: THREE.BufferGeometry;
  /** Clean GPU resource disposal */
  dispose: () => void;
}

/**
 * Exact CIE Lab (D65) -> Linear sRGB [0..1] -> sRGB [0..1] conversion.
 */
export function cielabD65ToSrgb01(lStar: number, aStar: number, bStar: number): [number, number, number] {
  const fy = (lStar + 16.0) / 116.0;
  const fx = aStar / 500.0 + fy;
  const fz = fy - bStar / 200.0;

  const invLabF = (t: number): number => {
    const t3 = t * t * t;
    return t3 > 0.008856 ? t3 : (t - 16.0 / 116.0) / 7.787;
  };

  const X = 0.95047 * invLabF(fx);
  const Y = 1.0 * invLabF(fy);
  const Z = 1.08883 * invLabF(fz);

  // XYZ (D65) -> Linear sRGB
  const rLin = clamp(3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z, 0, 1);
  const gLin = clamp(-0.969266 * X + 1.8760108 * Y + 0.041556 * Z, 0, 1);
  const bLin = clamp(0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z, 0, 1);

  const linToSrgb = (c: number): number =>
    c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1.0 / 2.4) - 0.055;

  return [
    clamp(linToSrgb(rLin), 0.06, 0.96),
    clamp(linToSrgb(gLin), 0.04, 0.92),
    clamp(linToSrgb(bLin), 0.03, 0.88),
  ];
}

const SKIN_PATCH_REGION_IDS = new Set(['left_cheek', 'right_cheek', 'forehead']);

/**
 * Sample average skin color in CIELAB (D65) from landmark-defined cheek + forehead patches,
 * strictly excluding eyebrows, orbital/glasses area, dark shadows, and specular highlights.
 * Reuses `rgbToCielab` from `@/lib/biomarkerAnalyzer` and `SHARED_FACE_REGIONS`.
 */
export function sampleFaceSkinCielabFromVideo(
  video: HTMLVideoElement | null,
  landmarks: Point3D[] | null,
  scratchCanvas: HTMLCanvasElement
): CielabSample | null {
  if (!video || !landmarks || landmarks.length < 468 || video.readyState < 2 || video.videoWidth < 64) {
    return null;
  }

  const W = 96;
  const H = 72;
  if (scratchCanvas.width !== W || scratchCanvas.height !== H) {
    scratchCanvas.width = W;
    scratchCanvas.height = H;
  }
  const ctx = scratchCanvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;

  try {
    ctx.drawImage(video, 0, 0, W, H);
  } catch {
    return null;
  }
  const data = ctx.getImageData(0, 0, W, H).data;

  // Build exclusion boxes for eyebrows & orbital/glasses area (prevents frames/hair/brows from biasing skin!)
  const browMinY = Math.min(landmarks[70]?.y ?? 0.35, landmarks[105]?.y ?? 0.35, landmarks[334]?.y ?? 0.35, landmarks[300]?.y ?? 0.35);
  const browMaxY = Math.max(landmarks[55]?.y ?? 0.40, landmarks[285]?.y ?? 0.40, landmarks[46]?.y ?? 0.40, landmarks[276]?.y ?? 0.40);
  const eyeBottomY = Math.max(landmarks[145]?.y ?? 0.46, landmarks[374]?.y ?? 0.46, landmarks[111]?.y ?? 0.47, landmarks[340]?.y ?? 0.47);
  const eyeTopY = Math.min(landmarks[159]?.y ?? 0.41, landmarks[386]?.y ?? 0.41);
  const eyeSpanH = Math.max(0.03, eyeBottomY - eyeTopY);
  // Expanded glasses + brow vertical exclusion band
  const exclTopY = Math.max(0, browMinY - eyeSpanH * 0.45);
  const exclBotY = Math.min(1, eyeBottomY + eyeSpanH * 0.65);

  let sumL = 0;
  let sumA = 0;
  let sumB = 0;
  let validPx = 0;

  for (const spec of SHARED_FACE_REGIONS) {
    if (!SKIN_PATCH_REGION_IDS.has(spec.id)) continue;

    let minX = 1;
    let maxX = 0;
    let minY = 1;
    let maxY = 0;
    for (const idx of spec.landmarks) {
      const p = landmarks[idx];
      if (!p) continue;
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }

    // Shrink forehead lower edge strictly above eyebrows; shrink cheeks strictly below glasses rims
    if (spec.id === 'forehead') {
      maxY = Math.min(maxY, exclTopY);
    } else {
      minY = Math.max(minY, exclBotY);
    }
    if (maxY <= minY + 0.008 || maxX <= minX + 0.008) continue;

    const x0 = Math.max(0, Math.floor(minX * W));
    const x1 = Math.min(W - 1, Math.ceil(maxX * W));
    const y0 = Math.max(0, Math.floor(minY * H));
    const y1 = Math.min(H - 1, Math.ceil(maxY * H));

    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const o = (y * W + x) * 4;
        const r = data[o];
        const g = data[o + 1];
        const b = data[o + 2];

        const mx = Math.max(r, g, b);
        const mn = Math.min(r, g, b);
        const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;

        // Exclude specular glare highlights & deep shadows / hair / glasses rims
        if (mx >= 242 && mx - mn < 30) continue;
        if (luma < 26 || luma > 245) continue;
        // Mild skin plausibility filter (human skin has R >= B * 0.92 across Fitzpatrick I-VI)
        if (r < b * 0.9) continue;

        // Pass neutral whiteRefL=88 so rgbToCielab preserves true Fitzpatrick skin lightness without over-brightening
        const lab = rgbToCielab(r, g, b, 88);
        sumL += lab.l;
        sumA += lab.a;
        sumB += lab.b;
        validPx++;
      }
    }
  }

  if (validPx < 10) return null;
  const meanL = sumL / validPx;
  const meanA = sumA / validPx;
  const meanB = sumB / validPx;
  return {
    l: meanL,
    a: meanA,
    b: meanB,
    srgb01: cielabD65ToSrgb01(meanL, meanA, meanB),
    pixelCount: validPx,
  };
}

/**
 * Convert raw backend [r, g, b] (0..255) skin sample via CIELAB D65 for unified color space.
 */
export function backendRgbToSkinSrgb01(rgb255: [number, number, number]): [number, number, number] {
  const lab = rgbToCielab(rgb255[0], rgb255[1], rgb255[2], 88);
  return cielabD65ToSrgb01(lab.l, lab.a, lab.b);
}

/**
 * Resolve MediaPipe ARKit blendshape name against GLB morph target dictionary
 * (supports both camelCase `eyeBlinkLeft` and underscore `eyeBlink_L`, plus mirror swap).
 */
function resolveMorphTargetIndex(
  dict: Record<string, number>,
  arkitName: string,
  swapLeftRight: boolean
): number {
  const effectiveName = swapLeftRight ? swapArkitLeftRightName(arkitName) : arkitName;

  if (typeof dict[effectiveName] === 'number') return dict[effectiveName];

  let underscoreVariant = effectiveName;
  if (effectiveName.endsWith('Left')) {
    underscoreVariant = effectiveName.slice(0, -4) + '_L';
  } else if (effectiveName.endsWith('Right')) {
    underscoreVariant = effectiveName.slice(0, -5) + '_R';
  }
  if (typeof dict[underscoreVariant] === 'number') return dict[underscoreVariant];

  const normTarget = effectiveName.toLowerCase().replace(/[^a-z0-9]/g, '');
  const normUnder = underscoreVariant.toLowerCase().replace(/[^a-z0-9]/g, '');
  for (const [k, idx] of Object.entries(dict)) {
    const nk = k.toLowerCase().replace(/[^a-z0-9]/g, '');
    if (nk === normTarget || nk === normUnder) return idx;
  }
  return -1;
}

function getAncestryNameLower(obj: THREE.Object3D): string {
  let cur: THREE.Object3D | null = obj;
  const parts: string[] = [];
  while (cur) {
    if (cur.name) parts.push(cur.name.toLowerCase());
    cur = cur.parent;
  }
  return parts.join('/');
}

/**
 * Create a lightweight PBR skin material (MeshStandardMaterial for >=30 FPS on MX130) preserving
 * GLB crease AO while supporting CIELAB tinting, 1s atlas crossfade, and Atlas / Jonli / Aralash modes.
 */
function createTintedSkinMaterial(
  sourceMat: THREE.Material | null,
  initialSkinSrgb: [number, number, number],
  whiteTex: THREE.DataTexture,
  headCenter: THREE.Vector3,
  headSize: THREE.Vector3,
  leftEyeCtr: THREE.Vector3,
  rightEyeCtr: THREE.Vector3
): {
  material: THREE.MeshStandardMaterial;
  uniforms: LoadedArkitHeadAsset['skinTintUniforms'][number];
} {
  const std = sourceMat as THREE.MeshStandardMaterial | null;
  const uSkinTintRgb = {
    value: new THREE.Color().setRGB(
      initialSkinSrgb[0],
      initialSkinSrgb[1],
      initialSkinSrgb[2],
      THREE.SRGBColorSpace
    ),
  };
  const uSkinTintStrength = { value: SKIN_TINT_STRENGTH };
  const uHasPersonalAtlas = { value: 0.0 };
  const uPrevAtlasTex = { value: whiteTex as THREE.Texture };
  const uAtlasCrossfade = { value: 1.0 };
  const uLiveVideoTex = { value: whiteTex as THREE.Texture };
  const uTexSourceMode = { value: 0.0 };
  const uLiveBlendWeight = { value: 0.0 };
  const uLiveFaceRect = { value: new THREE.Vector4(0.5, 0.5, 0.42, 0.52) };
  const uHeadCenter = { value: headCenter.clone() };
  const uHeadSize = { value: headSize.clone() };
  const uDebugViewMode = { value: 0.0 };
  const uExtraShadersOn = { value: 1.0 };
  const uLeftEyeCenter = { value: leftEyeCtr.clone() };
  const uRightEyeCenter = { value: rightEyeCtr.clone() };

  // Part A6 audited skin material: roughness 0.54 (0.45-0.60), matte low-metalness, zero BioFace3D base bleed!
  const mat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#ffffff'),
    map: std?.map ?? whiteTex,
    normalMap: std?.normalMap ?? null,
    roughnessMap: std?.roughnessMap ?? null,
    aoMap: std?.aoMap ?? null,
    roughness: 0.54,
    metalness: 0.01,
    envMapIntensity: 0.42,
    side: THREE.FrontSide,
  });

  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uSkinTintRgb = uSkinTintRgb;
    shader.uniforms.uSkinTintStrength = uSkinTintStrength;
    shader.uniforms.uHasPersonalAtlas = uHasPersonalAtlas;
    shader.uniforms.uPrevAtlasTex = uPrevAtlasTex;
    shader.uniforms.uAtlasCrossfade = uAtlasCrossfade;
    shader.uniforms.uLiveVideoTex = uLiveVideoTex;
    shader.uniforms.uTexSourceMode = uTexSourceMode;
    shader.uniforms.uLiveBlendWeight = uLiveBlendWeight;
    shader.uniforms.uLiveFaceRect = uLiveFaceRect;
    shader.uniforms.uHeadCenter = uHeadCenter;
    shader.uniforms.uHeadSize = uHeadSize;
    shader.uniforms.uDebugViewMode = uDebugViewMode;
    shader.uniforms.uExtraShadersOn = uExtraShadersOn;
    shader.uniforms.uLeftEyeCenter = uLeftEyeCenter;
    shader.uniforms.uRightEyeCenter = uRightEyeCenter;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute float aEyePenMm;
        varying vec3 vHeadLocalPos;
        varying vec3 vHeadLocalNrm;
        varying float vEyePenMm;
        varying float vViewDepth;`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vHeadLocalPos = transformed;
        vHeadLocalNrm = objectNormal;
        vEyePenMm = aEyePenMm;`
      )
      .replace(
        '#include <project_vertex>',
        `#include <project_vertex>
        vViewDepth = -mvPosition.z;`
      );

    shader.fragmentShader =
      `uniform vec3 uSkinTintRgb;\nuniform float uSkinTintStrength;\nuniform float uHasPersonalAtlas;\n` +
      `uniform sampler2D uPrevAtlasTex;\nuniform float uAtlasCrossfade;\nuniform sampler2D uLiveVideoTex;\n` +
      `uniform float uTexSourceMode;\nuniform float uLiveBlendWeight;\nuniform vec4 uLiveFaceRect;\n` +
      `uniform vec3 uHeadCenter;\nuniform vec3 uHeadSize;\nuniform float uDebugViewMode;\n` +
      `uniform float uExtraShadersOn;\nuniform vec3 uLeftEyeCenter;\nuniform vec3 uRightEyeCenter;\n` +
      `varying vec3 vHeadLocalPos;\nvarying vec3 vHeadLocalNrm;\nvarying float vEyePenMm;\nvarying float vViewDepth;\n` +
      shader.fragmentShader;

    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <map_fragment>',
      `
      #include <map_fragment>
      vec3 dbgAlbedoLinear = uSkinTintRgb;
      #ifdef USE_MAP
        if (uHasPersonalAtlas > 1.5) {
          dbgAlbedoLinear = diffuseColor.rgb;
        } else {
          vec3 atlasCol;
          if (uHasPersonalAtlas > 0.5) {
            vec3 curAtlas = diffuseColor.rgb;
            if (uAtlasCrossfade < 0.999) {
              vec3 prevAtlas = texture2D(uPrevAtlasTex, vMapUv).rgb;
              curAtlas = mix(prevAtlas, curAtlas, clamp(uAtlasCrossfade, 0.0, 1.0));
            }
            atlasCol = curAtlas * mix(vec3(1.0), uSkinTintRgb * 1.10, 0.06);
          } else {
            float glbLuma = dot(diffuseColor.rgb, vec3(0.2126, 0.7152, 0.0722));
            float detailAo = clamp(glbLuma / 0.64, 0.56, 1.18);
            vec3 measuredAlbedo = uSkinTintRgb * detailAo;
            atlasCol = mix(diffuseColor.rgb * uSkinTintRgb, measuredAlbedo, uSkinTintStrength);
          }
          // Subtle analytical eye-socket and nostril AO (Part A6, toggled via extraShaders)
          if (uExtraShadersOn > 0.5) {
            float dEyeL = length((vHeadLocalPos - uLeftEyeCenter) * vec3(1.0, 1.35, 0.85));
            float dEyeR = length((vHeadLocalPos - uRightEyeCenter) * vec3(1.0, 1.35, 0.85));
            float socketAo = mix(0.84, 1.0, smoothstep(0.08, 0.19, min(dEyeL, dEyeR)));
            vec3 nostrilPt = vec3(uHeadCenter.x, uHeadCenter.y - uHeadSize.y * 0.11, uHeadCenter.z + uHeadSize.z * 0.34);
            float dNos = length((vHeadLocalPos - nostrilPt) * vec3(1.6, 2.2, 1.2));
            float nosAo = mix(0.86, 1.0, smoothstep(0.04, 0.14, dNos));
            atlasCol *= socketAo * nosAo;
          }
          // Live/Mixed projection in TRUE metric (+X right, +Y up, +Z forward) space!
          if (uExtraShadersOn > 0.5 && uTexSourceMode > 0.5 && uLiveBlendWeight > 0.01) {
            vec3 nPos = (vHeadLocalPos - uHeadCenter) / max(uHeadSize, vec3(0.01));
            float frontN = smoothstep(0.24, 0.64, normalize(vHeadLocalNrm).z);
            float frontZ = smoothstep(-0.02, 0.22, nPos.z);
            float ovalDist = length(vec2(nPos.x / 0.36, (nPos.y - 0.02) / 0.33));
            float centerMask = (1.0 - smoothstep(0.56, 0.98, ovalDist)) * frontN * frontZ;
            // Mirrored viewer +X is subject RIGHT (raw u < cx); viewer -X is subject LEFT (raw u > cx)
            float liveU = clamp(uLiveFaceRect.x - nPos.x * uLiveFaceRect.z * 1.04, 0.02, 0.98);
            float liveV = clamp(1.0 - (uLiveFaceRect.y - nPos.y * uLiveFaceRect.w * 1.10), 0.02, 0.98);
            vec3 liveSrgb = texture2D(uLiveVideoTex, vec2(liveU, liveV)).rgb;
            vec3 liveLin = pow(max(liveSrgb, vec3(0.0001)), vec3(2.2));
            float blendFactor = uTexSourceMode < 1.5 ? 1.0 : 0.78;
            float liveW = clamp(centerMask * uLiveBlendWeight * blendFactor, 0.0, uTexSourceMode < 1.5 ? 0.96 : 0.80);
            diffuseColor.rgb = mix(atlasCol, liveLin, liveW);
          } else {
            diffuseColor.rgb = atlasCol;
          }
          dbgAlbedoLinear = diffuseColor.rgb;
        }
      #else
        diffuseColor.rgb = uSkinTintRgb;
      #endif
      `
    );

    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <dithering_fragment>',
      `
      #include <dithering_fragment>
      // Part A0 Debug View Modes (key V cycles): 1=albedo, 2=normals, 4=depth, 5=eye_penetration, 6=silhouette
      if (uDebugViewMode > 0.5 && uDebugViewMode < 1.5) {
        gl_FragColor = vec4(pow(max(dbgAlbedoLinear, vec3(0.0)), vec3(1.0 / 2.2)), 1.0);
      } else if (uDebugViewMode >= 1.5 && uDebugViewMode < 2.5) {
        gl_FragColor = vec4(normalize(vHeadLocalNrm) * 0.5 + 0.5, 1.0);
      } else if (uDebugViewMode >= 3.5 && uDebugViewMode < 4.5) {
        float dNorm = clamp(1.0 - (vViewDepth - 2.2) / 2.4, 0.0, 1.0);
        gl_FragColor = vec4(vec3(dNorm), 1.0);
      } else if (uDebugViewMode >= 4.5 && uDebugViewMode < 5.5) {
        vec3 heat = vEyePenMm > 0.02 ? mix(vec3(0.95, 0.65, 0.1), vec3(0.95, 0.1, 0.1), clamp(vEyePenMm / 2.5, 0.0, 1.0)) : vec3(0.10, 0.78, 0.34);
        gl_FragColor = vec4(heat, 1.0);
      } else if (uDebugViewMode >= 5.5) {
        float rim = 1.0 - abs(normalize(vHeadLocalNrm).z);
        gl_FragColor = vec4(mix(vec3(0.04, 0.12, 0.22), vec3(0.15, 0.95, 0.85), smoothstep(0.35, 0.85, rim)), 0.72);
      }
      `
    );
  };
  mat.customProgramCacheKey = () => 'neuropain-arkit-cielab-skin-v4';

  return {
    material: mat,
    uniforms: {
      uSkinTintRgb,
      uSkinTintStrength,
      uHasPersonalAtlas,
      uPrevAtlasTex,
      uAtlasCrossfade,
      uLiveVideoTex,
      uTexSourceMode,
      uLiveBlendWeight,
      uLiveFaceRect,
      uHeadCenter,
      uHeadSize,
      uDebugViewMode,
      uExtraShadersOn,
      uLeftEyeCenter,
      uRightEyeCenter,
    },
  };
}

/**
 * Load an ARKit-52 rigged head GLB asynchronously using GLTFLoader + Meshopt + KTX2 + DRACO.
 * Normalizes scale/center and extracts eye/mouth anchors so Step 2, 3, and 4 work with
 * both `facecap.glb` and any user-swapped ARKit-compatible GLB.
 */
export async function loadArkitHeadModel(
  gl: THREE.WebGLRenderer,
  url = ARKIT_HEAD_MODEL_URL
): Promise<LoadedArkitHeadAsset> {
  const loader = new GLTFLoader();
  loader.setMeshoptDecoder(MeshoptDecoder);

  const dracoLoader = new DRACOLoader();
  dracoLoader.setDecoderPath('/draco/');
  loader.setDRACOLoader(dracoLoader);

  const ktx2Loader = new KTX2Loader();
  ktx2Loader.setTranscoderPath('/basis/');
  ktx2Loader.detectSupport(gl);
  loader.setKTX2Loader(ktx2Loader);

  const gltf = await new Promise<any>((resolve, reject) => {
    loader.load(url, resolve, undefined, reject);
  });

  dracoLoader.dispose();
  ktx2Loader.dispose();

  const gltfScene: THREE.Group = gltf.scene;
  gltfScene.updateMatrixWorld(true);

  // Normalize whole GLB into a predictable centered frame (height = ARKIT_HEAD_TARGET_HEIGHT)
  const rawBox = new THREE.Box3().setFromObject(gltfScene);
  const rawSize = new THREE.Vector3();
  const rawCenter = new THREE.Vector3();
  rawBox.getSize(rawSize);
  rawBox.getCenter(rawCenter);

  const maxDim = Math.max(0.01, rawSize.y || rawSize.x || 1);
  const baseScale = ARKIT_HEAD_TARGET_HEIGHT / maxDim;

  const normalizedRoot = new THREE.Group();
  normalizedRoot.name = 'ArkitRiggedHeadRoot';
  gltfScene.scale.multiplyScalar(baseScale);
  gltfScene.position.set(
    -rawCenter.x * baseScale,
    -rawCenter.y * baseScale - 0.04,
    -rawCenter.z * baseScale
  );
  normalizedRoot.add(gltfScene);
  normalizedRoot.updateMatrixWorld(true);

  // First pass: identify eye meshes, teeth meshes, and morphable head/skin meshes
  const foundEyes: { left: THREE.Mesh | null; right: THREE.Mesh | null } = { left: null, right: null };
  const teethMeshes: THREE.Mesh[] = [];
  const headSkinMeshes: THREE.Mesh[] = [];
  const morphCandidates: THREE.Mesh[] = [];

  normalizedRoot.traverse((obj) => {
    if (!(obj as THREE.Mesh).isMesh) return;
    const mesh = obj as THREE.Mesh;
    const pathName = getAncestryNameLower(mesh);
    mesh.frustumCulled = false;

    const hasMorphs = Boolean(mesh.morphTargetDictionary && mesh.morphTargetInfluences);
    if (hasMorphs) {
      morphCandidates.push(mesh);
    }

    if (pathName.includes('eyeleft') || pathName.includes('eye_l') || pathName.includes('lefteye')) {
      foundEyes.left = mesh;
    } else if (pathName.includes('eyeright') || pathName.includes('eye_r') || pathName.includes('righteye')) {
      foundEyes.right = mesh;
    } else if (pathName.includes('teeth') || pathName.includes('tooth') || pathName.includes('tongue')) {
      teethMeshes.push(mesh);
    } else {
      headSkinMeshes.push(mesh);
    }
  });

  // Compute exact world-space centers of left & right eyes inside normalizedRoot
  const boxOf = (obj: THREE.Object3D): { center: THREE.Vector3; size: THREE.Vector3 } => {
    const b = new THREE.Box3().setFromObject(obj);
    const center = new THREE.Vector3();
    const size = new THREE.Vector3();
    b.getCenter(center);
    b.getSize(size);
    return { center, size };
  };

  let leftEyeAnchor: EyeSocketAnchor;
  let rightEyeAnchor: EyeSocketAnchor;
  let glbIsMirrorSpace = true;

  const leftEyeMesh = foundEyes.left;
  const rightEyeMesh = foundEyes.right;

  if (leftEyeMesh && rightEyeMesh) {
    const lBox = boxOf(leftEyeMesh);
    const rBox = boxOf(rightEyeMesh);
    // In facecap.glb, eyeLeft is at -X (viewer's left) and eyeRight is at +X (viewer's right)
    glbIsMirrorSpace = lBox.center.x < rBox.center.x;
    const viewerLeftMesh = glbIsMirrorSpace ? leftEyeMesh : rightEyeMesh;
    const viewerRightMesh = glbIsMirrorSpace ? rightEyeMesh : leftEyeMesh;
    const vlBox = glbIsMirrorSpace ? lBox : rBox;
    const vrBox = glbIsMirrorSpace ? rBox : lBox;

    leftEyeAnchor = {
      center: vlBox.center,
      radius: Math.max(0.06, Math.max(vlBox.size.x, vlBox.size.y, vlBox.size.z) * 0.5),
      glbMesh: viewerLeftMesh,
      glbParent: viewerLeftMesh.parent,
    };
    rightEyeAnchor = {
      center: vrBox.center,
      radius: Math.max(0.06, Math.max(vrBox.size.x, vrBox.size.y, vrBox.size.z) * 0.5),
      glbMesh: viewerRightMesh,
      glbParent: viewerRightMesh.parent,
    };
  } else {
    // Fallback proportional sockets if a swapped GLB omits separate eye meshes
    leftEyeAnchor = {
      center: new THREE.Vector3(-0.27, 0.21, 0.24),
      radius: 0.145,
      glbMesh: null,
      glbParent: null,
    };
    rightEyeAnchor = {
      center: new THREE.Vector3(0.27, 0.21, 0.24),
      radius: 0.145,
      glbMesh: null,
      glbParent: null,
    };
  }

  // Compute exact mouth / teeth bounding box inside normalizedRoot
  let mouthAnchor: MouthCavityAnchor;
  if (teethMeshes.length > 0) {
    const mBox = new THREE.Box3();
    for (const tm of teethMeshes) {
      mBox.expandByObject(tm);
    }
    const mCenter = new THREE.Vector3();
    const mSize = new THREE.Vector3();
    mBox.getCenter(mCenter);
    mBox.getSize(mSize);
    mouthAnchor = {
      center: mCenter,
      width: Math.max(0.28, mSize.x),
      height: Math.max(0.10, mSize.y),
      depth: Math.max(0.18, mSize.z),
      glbTeethMeshes: teethMeshes,
    };
  } else {
    mouthAnchor = {
      center: new THREE.Vector3(0, -0.34, 0.36),
      width: 0.44,
      height: 0.14,
      depth: 0.34,
      glbTeethMeshes: [],
    };
  }

  // Upgrade skin materials (head + neck + ears) & normalize quantized KHR_texture_transform UVs into [0..1]
  const defaultSrgb: [number, number, number] = [0.80, 0.63, 0.53];
  const skinMaterials: THREE.MeshStandardMaterial[] = [];
  const origSkinMaps: Array<THREE.Texture | null> = [];
  const skinTintUniforms: LoadedArkitHeadAsset['skinTintUniforms'] = [];
  const whiteFallbackTex = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
  whiteFallbackTex.colorSpace = THREE.SRGBColorSpace;
  whiteFallbackTex.needsUpdate = true;

  const contourMaterial = new THREE.MeshBasicMaterial({
    color: new THREE.Color('#38bdf8'),
    wireframe: true,
    transparent: true,
    opacity: 0.17,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
  });
  const contourMeshes: THREE.Mesh[] = [];
  const invRootMat = new THREE.Matrix4().copy(normalizedRoot.matrixWorld).invert();
  const geometryMirroredForPreview = MIRROR_PREVIEW;
  let morphsAreSubjectAnatomical = true;

  for (const mesh of headSkinMeshes) {
    const origMat = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
    const origMap = (origMat as THREE.MeshStandardMaterial | null)?.map ?? null;

    // 1. Normalize quantized uint16 UVs (facecap.glb KHR_texture_transform) once into clean [0..1] Float32 UVs
    const uvAttr = mesh.geometry.attributes.uv as THREE.BufferAttribute | undefined;
    if (uvAttr && origMap && (Math.abs(origMap.repeat.x - 1) > 0.01 || Math.abs(origMap.repeat.y - 1) > 0.01)) {
      const rx = origMap.repeat.x, ry = origMap.repeat.y;
      const ox = origMap.offset.x, oy = origMap.offset.y;
      const normUvs = new Float32Array(uvAttr.count * 2);
      for (let i = 0; i < uvAttr.count; i++) {
        normUvs[i * 2] = clamp(uvAttr.getX(i) * rx + ox, 0, 1);
        normUvs[i * 2 + 1] = clamp(uvAttr.getY(i) * ry + oy, 0, 1);
      }
      mesh.geometry.setAttribute('uv', new THREE.BufferAttribute(normUvs, 2));
      origMap.offset.set(0, 0);
      origMap.repeat.set(1, 1);
      origMap.needsUpdate = true;
    }

    // 2. BAKE localToRoot directly into Float32 positions & all 52 morph targets so metric (+X right, +Y up, +Z forward)
    //    holds everywhere (fixes facecap.glb's hidden +90° X parent rotation that broke D2/D3/D4/D6!).
    mesh.updateWorldMatrix(true, false);
    const localToRoot = new THREE.Matrix4().multiplyMatrices(invRootMat, mesh.matrixWorld);
    const linearMat = new THREE.Matrix4().copy(localToRoot);
    linearMat.elements[12] = 0; linearMat.elements[13] = 0; linearMat.elements[14] = 0;

    const srcPos = mesh.geometry.attributes.position as THREE.BufferAttribute;
    const bakedPos = new Float32Array(srcPos.count * 3);
    const tv = new THREE.Vector3();
    for (let i = 0; i < srcPos.count; i++) {
      tv.fromBufferAttribute(srcPos, i).applyMatrix4(localToRoot);
      bakedPos[i * 3] = tv.x; bakedPos[i * 3 + 1] = tv.y; bakedPos[i * 3 + 2] = tv.z;
    }

    const morphPosList = mesh.geometry.morphAttributes.position as THREE.BufferAttribute[] | undefined;
    const bakedMorphs: Float32Array[] = [];
    if (morphPosList) {
      for (let m = 0; m < morphPosList.length; m++) {
        const mp = morphPosList[m];
        const out = new Float32Array(mp.count * 3);
        for (let i = 0; i < mp.count; i++) {
          tv.fromBufferAttribute(mp, i).applyMatrix4(linearMat);
          out[i * 3] = tv.x; out[i * 3 + 1] = tv.y; out[i * 3 + 2] = tv.z;
        }
        bakedMorphs.push(out);
      }
    }

    // Detect true morph target handedness from ACTUAL vertex centroid X of eyeBlink_L / mouthSmile_L (never eye node names!)
    const dict = mesh.morphTargetDictionary as Record<string, number> | undefined;
    if (dict && bakedMorphs.length > 0) {
      const probeKey = dict.eyeBlink_L !== undefined ? 'eyeBlink_L' : dict.eyeBlinkLeft !== undefined ? 'eyeBlinkLeft' : dict.mouthSmile_L !== undefined ? 'mouthSmile_L' : '';
      if (probeKey) {
        const bm = bakedMorphs[dict[probeKey]];
        let sx = 0, w = 0;
        for (let i = 0; i < srcPos.count; i++) {
          const mag = Math.hypot(bm[i * 3], bm[i * 3 + 1], bm[i * 3 + 2]);
          if (mag > 0.01) { sx += bakedPos[i * 3] * mag; w += mag; }
        }
        if (w > 0) morphsAreSubjectAnatomical = sx / w > 0; // +X = subject anatomical LEFT!
      }
    }

    // 3. When MIRROR_PREVIEW=true, reflect X -> -X ONCE so textures, morphs, asymmetry, and eyes all act
    //    as a true 1:1 mirror. Then ALWAYS verify geometric triangle winding is strictly CCW outward!
    //    (facecap.glb ships with CW winding + DoubleSide; X-mirroring flips CW->CCW, whereas an unconditional
    //    index swap would invert all front normals inward and backface-cull FrontSide skin!)
    if (geometryMirroredForPreview) {
      for (let i = 0; i < bakedPos.length; i += 3) bakedPos[i] = -bakedPos[i];
      for (const bm of bakedMorphs) {
        for (let i = 0; i < bm.length; i += 3) bm[i] = -bm[i];
      }
    }

    mesh.geometry.setAttribute('position', new THREE.BufferAttribute(bakedPos, 3));
    if (morphPosList) {
      mesh.geometry.morphAttributes.position = bakedMorphs.map((arr) => new THREE.BufferAttribute(arr, 3));
    }
    const idxAttr = mesh.geometry.index;
    if (idxAttr) {
      const arr = idxAttr.array as Uint16Array | Uint32Array;
      let cx = 0, cy = 0, cz = 0;
      const vCount = srcPos.count || 1;
      for (let i = 0; i < bakedPos.length; i += 3) {
        cx += bakedPos[i]; cy += bakedPos[i + 1]; cz += bakedPos[i + 2];
      }
      cx /= vCount; cy /= vCount; cz /= vCount;
      let signedFlux = 0;
      for (let t = 0; t + 2 < arr.length; t += 3) {
        const a = arr[t] * 3, b = arr[t + 1] * 3, c = arr[t + 2] * 3;
        const e1x = bakedPos[b] - bakedPos[a], e1y = bakedPos[b + 1] - bakedPos[a + 1], e1z = bakedPos[b + 2] - bakedPos[a + 2];
        const e2x = bakedPos[c] - bakedPos[a], e2y = bakedPos[c + 1] - bakedPos[a + 1], e2z = bakedPos[c + 2] - bakedPos[a + 2];
        const nx = e1y * e2z - e1z * e2y;
        const ny = e1z * e2x - e1x * e2z;
        const nz = e1x * e2y - e1y * e2x;
        const mx = (bakedPos[a] + bakedPos[b] + bakedPos[c]) / 3 - cx;
        const my = (bakedPos[a + 1] + bakedPos[b + 1] + bakedPos[c + 1]) / 3 - cy;
        const mz = (bakedPos[a + 2] + bakedPos[b + 2] + bakedPos[c + 2]) / 3 - cz;
        signedFlux += nx * mx + ny * my + nz * mz;
      }
      if (signedFlux < 0) {
        for (let t = 0; t + 2 < arr.length; t += 3) {
          const tmpI = arr[t + 1]; arr[t + 1] = arr[t + 2]; arr[t + 2] = tmpI;
        }
        idxAttr.needsUpdate = true;
      }
    }
    // Initialize zero eye penetration attribute before material compiles
    mesh.geometry.setAttribute('aEyePenMm', new THREE.BufferAttribute(new Float32Array(srcPos.count), 1));
    // CRITICAL: facecap.glb ships with Meshopt-quantized Int8Array(normalized=true) normals;
    // Three.js computeVertexNormals() truncates floats into Int8 -> (0,0,0)! Delete first to allocate Float32 normals!
    mesh.geometry.deleteAttribute('normal');
    mesh.geometry.computeVertexNormals();
    mesh.geometry.computeBoundingBox();
    mesh.geometry.computeBoundingSphere();

    // Reparent directly under normalizedRoot with clean identity transform (ONE head group!)
    mesh.parent?.remove(mesh);
    mesh.position.set(0, 0, 0);
    mesh.quaternion.identity();
    mesh.scale.set(1, 1, 1);
    normalizedRoot.add(mesh);

    const mBox = mesh.geometry.boundingBox ?? new THREE.Box3(new THREE.Vector3(-0.7, -1, -0.8), new THREE.Vector3(0.7, 0.9, 0.8));
    const mCtr = new THREE.Vector3(), mSz = new THREE.Vector3();
    mBox.getCenter(mCtr); mBox.getSize(mSz);

    const { material, uniforms } = createTintedSkinMaterial(
      origMat, defaultSrgb, whiteFallbackTex, mCtr, mSz, leftEyeAnchor.center, rightEyeAnchor.center
    );
    mesh.material = material;
    mesh.renderOrder = 2;
    skinMaterials.push(material);
    origSkinMaps.push(origMap);
    skinTintUniforms.push(uniforms);

    // Clone contour wireframe mesh sharing exact metric geometry & morphTargetInfluences
    const contourOverlay = new THREE.Mesh(mesh.geometry, contourMaterial);
    contourOverlay.name = `${mesh.name || 'head'}_contourOverlay`;
    contourOverlay.morphTargetDictionary = mesh.morphTargetDictionary;
    contourOverlay.morphTargetInfluences = mesh.morphTargetInfluences;
    contourOverlay.renderOrder = 6;
    contourOverlay.visible = false;
    contourOverlay.frustumCulled = false;
    normalizedRoot.add(contourOverlay);
    contourMeshes.push(contourOverlay);
  }
  // Hide original empty/nested gltfScene container so only clean normalizedRoot children render
  gltfScene.visible = false;

  // Build O(1) ARKit-52 morph index map strictly through lib/avatar/coords.ts!
  const swapLR = shouldSwapMorphLeftRight({
    morphsAreSubjectAnatomical,
    geometryMirroredForPreview,
    mirrorPreview: MIRROR_PREVIEW,
  });
  const morphMeshes = morphCandidates.map((mesh) => {
    const dict = mesh.morphTargetDictionary as Record<string, number>;
    const mapArr = new Int16Array(ARKIT_52_NAMES.length);
    for (let i = 0; i < ARKIT_52_NAMES.length; i++) {
      mapArr[i] = resolveMorphTargetIndex(dict, ARKIT_52_NAMES[i], swapLR);
    }
    return { mesh, arkitToMorphIdx: mapArr };
  });

  // Step 3: Mount dedicated procedural iris/pupil/sclera spherical eyeballs at exact GLB eye socket anchors
  // Hide original shared-material GLB eye spheres so iris/catchlights/polygonOffset render with zero occlusion!
  if (leftEyeAnchor.glbMesh) leftEyeAnchor.glbMesh.visible = false;
  if (rightEyeAnchor.glbMesh) rightEyeAnchor.glbMesh.visible = false;

  const procEyeGeom = buildEyeballGeometry();
  const procLeftEyeMat = createEyeballShaderMaterial(DEFAULT_IRIS_COLOR_HEX);
  const procRightEyeMat = createEyeballShaderMaterial(DEFAULT_IRIS_COLOR_HEX);
  procLeftEyeMat.polygonOffset = true;
  procLeftEyeMat.polygonOffsetFactor = -1;
  procLeftEyeMat.polygonOffsetUnits = -1;
  procRightEyeMat.polygonOffset = true;
  procRightEyeMat.polygonOffsetFactor = -1;
  procRightEyeMat.polygonOffsetUnits = -1;

  const procLeftEyeMesh = new THREE.Mesh(procEyeGeom, procLeftEyeMat);
  procLeftEyeMesh.name = 'ArkitProceduralLeftEye'; // viewer SCREEN-LEFT (-X) eye
  procLeftEyeMesh.position.copy(leftEyeAnchor.center);
  procLeftEyeMesh.scale.setScalar(leftEyeAnchor.radius * 0.72);
  procLeftEyeMesh.renderOrder = 3;
  procLeftEyeMesh.frustumCulled = false;
  normalizedRoot.add(procLeftEyeMesh);

  const procRightEyeMesh = new THREE.Mesh(procEyeGeom, procRightEyeMat);
  procRightEyeMesh.name = 'ArkitProceduralRightEye'; // viewer SCREEN-RIGHT (+X) eye
  procRightEyeMesh.position.copy(rightEyeAnchor.center);
  procRightEyeMesh.scale.setScalar(rightEyeAnchor.radius * 0.72);
  procRightEyeMesh.renderOrder = 3;
  procRightEyeMesh.frustumCulled = false;
  normalizedRoot.add(procRightEyeMesh);

  // Part A4: Build precomputed eye-socket wrap rig, seat eyeballs 1.5mm forward of lid margins & wrap eyelids (penetration = 0!)
  const primaryHeadMesh = morphMeshes[0]?.mesh ?? headSkinMeshes[0] ?? null;
  const eyeSocketRig = primaryHeadMesh
    ? buildEyeSocketRigData(primaryHeadMesh, leftEyeAnchor, rightEyeAnchor)
    : null;

  const reseatEyesAndWrapLids = (
    eyeScale: number,
    protrusionDeltaMm: number,
    applyWrap: boolean
  ): EyeSocketProbeSnapshot | null => {
    if (!primaryHeadMesh || !eyeSocketRig) return null;
    seatEyeballsFromLidMargins({
      headMesh: primaryHeadMesh,
      rig: eyeSocketRig,
      leftScreenEyeMesh: procLeftEyeMesh,
      rightScreenEyeMesh: procRightEyeMesh,
      eyeScale,
      protrusionDeltaMm,
    });
    for (const u of skinTintUniforms) {
      u.uLeftEyeCenter.value.copy(eyeSocketRig.leftScreenCenter);
      u.uRightEyeCenter.value.copy(eyeSocketRig.rightScreenCenter);
    }
    return enforceEyeSocketWrapConstraint({
      headMesh: primaryHeadMesh,
      rig: eyeSocketRig,
      eyeScale,
      applyPushOut: applyWrap,
    });
  };
  const genericEyeProbe = reseatEyesAndWrapLids(1.0, 0, true);
  if (genericEyeProbe) {
    avatarDebugStore.setEyeProbes(genericEyeProbe, null);
  }

  // Part B1 & B2: Precompute landmark-fitted blendshape solver & install 9 extra procedural morph channels
  const eyeCenterYForExtra = 0.5 * (leftEyeAnchor.center.y + rightEyeAnchor.center.y);
  const extraMorphs = primaryHeadMesh
    ? installExtraMorphTargets(
        primaryHeadMesh,
        {
          eyeCenterY: eyeCenterYForExtra,
          mouthCenter: mouthAnchor.center,
          mouthWidth: mouthAnchor.width,
          mmPerUnit: eyeSocketRig?.mmPerUnit ?? 166.1,
        },
        geometryMirroredForPreview
      )
    : null;
  const primaryMorphEntry = morphMeshes[0] ?? null;
  const blendshapeSolver =
    primaryHeadMesh && primaryMorphEntry
      ? new LandmarkBlendshapeSolver(
          primaryHeadMesh,
          primaryMorphEntry.arkitToMorphIdx,
          eyeSocketRig?.mmPerUnit ?? 166.1,
          MIRROR_PREVIEW
        )
      : null;

  // Step 4: Replace static single-piece GLB teeth with skull-fixed upper teeth + jaw-driven lower teeth + dark oral cavity + pink tongue
  for (const tm of mouthAnchor.glbTeethMeshes) {
    tm.visible = false;
  }

  const oralCavityGeom = buildArkitOralCavityGeometry();
  const upperTeethGeom = buildTeethArchGeometry('upper');
  const lowerTeethGeom = buildTeethArchGeometry('lower');
  const tongueGeom = buildTongueGeometry();

  const oralCavityMat = new THREE.MeshBasicMaterial({
    vertexColors: true,
    side: THREE.BackSide,
    depthWrite: true,
  });
  const teethMat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.30,
    metalness: 0.02,
    envMapIntensity: 0.55,
    side: THREE.FrontSide,
  });
  const tongueMat = createTongueShaderMaterial();

  const oralCavityMesh = new THREE.Mesh(oralCavityGeom, oralCavityMat);
  oralCavityMesh.name = 'ArkitOralCavity';
  oralCavityMesh.visible = false;
  oralCavityMesh.renderOrder = 1;
  oralCavityMesh.frustumCulled = false;
  normalizedRoot.add(oralCavityMesh);

  const upperTeethMesh = new THREE.Mesh(upperTeethGeom, teethMat);
  upperTeethMesh.name = 'ArkitUpperTeeth';
  upperTeethMesh.visible = false;
  upperTeethMesh.renderOrder = 2;
  upperTeethMesh.frustumCulled = false;
  normalizedRoot.add(upperTeethMesh);

  const lowerTeethMesh = new THREE.Mesh(lowerTeethGeom, teethMat);
  lowerTeethMesh.name = 'ArkitLowerTeeth';
  lowerTeethMesh.visible = false;
  lowerTeethMesh.renderOrder = 2;
  lowerTeethMesh.frustumCulled = false;
  normalizedRoot.add(lowerTeethMesh);

  const tongueMesh = new THREE.Mesh(tongueGeom, tongueMat);
  tongueMesh.name = 'ArkitTongue';
  tongueMesh.visible = false;
  tongueMesh.renderOrder = 2;
  tongueMesh.frustumCulled = false;
  normalizedRoot.add(tongueMesh);

  // Part A5: Skull-hugging Visual-Hull Hair Rig strictly inside ONE head group (normalizedRoot) + Eyebrow Cards
  const headNormBox = primaryHeadMesh
    ? new THREE.Box3().setFromBufferAttribute(primaryHeadMesh.geometry.attributes.position as THREE.BufferAttribute)
    : new THREE.Box3().setFromObject(normalizedRoot);
  const eyeCenterY = 0.5 * (leftEyeAnchor.center.y + rightEyeAnchor.center.y);
  const hairRig = createPersonalHairRig(headNormBox, primaryHeadMesh, eyeCenterY, eyeSocketRig?.mmPerUnit ?? 166.0);
  hairRig.setPreset('bald');
  normalizedRoot.add(hairRig.group);

  const eyebrowCards = createEyebrowStrandCards(
    { leftEye: leftEyeAnchor, rightEye: rightEyeAnchor } as LoadedArkitHeadAsset,
    [0.24, 0.18, 0.15]
  );
  eyebrowCards.group.visible = false;
  normalizedRoot.add(eyebrowCards.group);

  let activePersonalAtlasTex: THREE.Texture | null = null;
  let prevPersonalAtlasTex: THREE.Texture | null = null;
  let crossfadeT = 1.0;
  let crossfadeDur = 1.0;
  let uvCheckerTex: THREE.CanvasTexture | null = null;
  let uvCheckerOn = false;
  let activeDebugViewMode: AvatarDebugViewMode = 'final';
  const DEBUG_MODE_CODE: Record<AvatarDebugViewMode, number> = {
    final: 0, albedo: 1, normals: 2, uv_checker: 3, depth: 4, eye_penetration: 5, silhouette: 6,
  };
  const syncActiveMap = () => {
    const modeCode = DEBUG_MODE_CODE[activeDebugViewMode] ?? 0;
    const isChecker = uvCheckerOn || activeDebugViewMode === 'uv_checker';
    for (let i = 0; i < skinMaterials.length; i++) {
      const prevHadMap = Boolean(skinMaterials[i].map);
      skinTintUniforms[i].uDebugViewMode.value = modeCode;
      let nextMap: THREE.Texture | null;
      if (isChecker) {
        if (!uvCheckerTex) uvCheckerTex = createUvCheckerboardTexture();
        nextMap = uvCheckerTex;
        skinTintUniforms[i].uHasPersonalAtlas.value = 2.0;
      } else {
        nextMap = activePersonalAtlasTex ?? origSkinMaps[i] ?? whiteFallbackTex;
        skinTintUniforms[i].uHasPersonalAtlas.value = activePersonalAtlasTex ? 1.0 : 0.0;
        skinTintUniforms[i].uPrevAtlasTex.value = prevPersonalAtlasTex ?? whiteFallbackTex;
        skinTintUniforms[i].uAtlasCrossfade.value = prevPersonalAtlasTex ? crossfadeT : 1.0;
      }
      if (skinMaterials[i].map !== nextMap) {
        skinMaterials[i].map = nextMap;
        // Only trigger shader recompile if USE_MAP define toggled (never when swapping Texture instances!)
        if (prevHadMap !== Boolean(nextMap)) {
          skinMaterials[i].needsUpdate = true;
        }
      }
    }
  };
  const setPersonalAtlasTexture = (tex: THREE.Texture | null, crossfadeSec = 0) => {
    if (!tex && !activePersonalAtlasTex && !prevPersonalAtlasTex) return;
    if (tex && activePersonalAtlasTex && activePersonalAtlasTex !== tex && crossfadeSec > 0.05) {
      if (prevPersonalAtlasTex && prevPersonalAtlasTex !== activePersonalAtlasTex) {
        prevPersonalAtlasTex.dispose();
      }
      prevPersonalAtlasTex = activePersonalAtlasTex;
      activePersonalAtlasTex = tex;
      crossfadeT = 0.0;
      crossfadeDur = crossfadeSec;
    } else {
      if (prevPersonalAtlasTex) { prevPersonalAtlasTex.dispose(); prevPersonalAtlasTex = null; }
      if (activePersonalAtlasTex && activePersonalAtlasTex !== tex) {
        activePersonalAtlasTex.dispose();
      }
      activePersonalAtlasTex = tex;
      crossfadeT = 1.0;
    }
    syncActiveMap();
  };
  const stepAtlasCrossfade = (deltaSec: number) => {
    if (!prevPersonalAtlasTex || crossfadeT >= 1.0) return;
    crossfadeT = Math.min(1.0, crossfadeT + deltaSec / Math.max(0.1, crossfadeDur));
    for (let i = 0; i < skinTintUniforms.length; i++) {
      skinTintUniforms[i].uAtlasCrossfade.value = crossfadeT;
    }
    if (crossfadeT >= 1.0) {
      prevPersonalAtlasTex.dispose();
      prevPersonalAtlasTex = null;
      for (let i = 0; i < skinTintUniforms.length; i++) {
        skinTintUniforms[i].uPrevAtlasTex.value = whiteFallbackTex;
        skinTintUniforms[i].uAtlasCrossfade.value = 1.0;
      }
    }
  };
  const setDebugViewMode = (mode: AvatarDebugViewMode) => {
    if (activeDebugViewMode === mode) return;
    activeDebugViewMode = mode;
    uvCheckerOn = mode === 'uv_checker';
    syncActiveMap();
  };
  const setUvCheckerEnabled = (enabled: boolean) => {
    if (uvCheckerOn === enabled) return;
    uvCheckerOn = enabled;
    if (enabled) activeDebugViewMode = 'uv_checker';
    else if (activeDebugViewMode === 'uv_checker') activeDebugViewMode = 'final';
    syncActiveMap();
  };

  const dispose = () => {
    uvCheckerOn = false;
    setPersonalAtlasTexture(null);
    uvCheckerTex?.dispose();
    uvCheckerTex = null;
    whiteFallbackTex.dispose();
    hairRig.group.parent?.remove(hairRig.group);
    hairRig.dispose();
    eyebrowCards.group.parent?.remove(eyebrowCards.group);
    eyebrowCards.dispose();
    procLeftEyeMesh.parent?.remove(procLeftEyeMesh);
    procRightEyeMesh.parent?.remove(procRightEyeMesh);
    procEyeGeom.dispose();
    procLeftEyeMat.dispose();
    procRightEyeMat.dispose();
    oralCavityMesh.parent?.remove(oralCavityMesh);
    upperTeethMesh.parent?.remove(upperTeethMesh);
    lowerTeethMesh.parent?.remove(lowerTeethMesh);
    tongueMesh.parent?.remove(tongueMesh);
    oralCavityGeom.dispose();
    upperTeethGeom.dispose();
    lowerTeethGeom.dispose();
    tongueGeom.dispose();
    oralCavityMat.dispose();
    teethMat.dispose();
    tongueMat.dispose();
    for (const cm of contourMeshes) {
      cm.parent?.remove(cm);
    }
    contourMaterial.dispose();
    for (const sm of skinMaterials) {
      sm.dispose();
    }
    normalizedRoot.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const m = obj as THREE.Mesh;
        m.geometry?.dispose();
        if (Array.isArray(m.material)) {
          m.material.forEach((mat) => mat?.dispose?.());
        } else {
          m.material?.dispose?.();
        }
      }
    });
  };

  return {
    normalizedRoot,
    gltfScene,
    baseScale,
    morphMeshes,
    skinMaterials,
    origSkinMaps,
    skinTintUniforms,
    hairRig,
    eyebrowCards,
    eyeSocketRig,
    blendshapeSolver,
    extraMorphs,
    reseatEyesAndWrapLids,
    geometryMirroredForPreview,
    morphsAreSubjectAnatomical,
    setPersonalAtlasTexture,
    stepAtlasCrossfade,
    setDebugViewMode,
    setUvCheckerEnabled,
    contourMeshes,
    contourMaterial,
    glbIsMirrorSpace,
    leftEye: leftEyeAnchor,
    rightEye: rightEyeAnchor,
    procLeftEyeMesh,
    procRightEyeMesh,
    procLeftEyeMat,
    procRightEyeMat,
    procEyeGeom,
    mouth: mouthAnchor,
    oralCavityMesh,
    upperTeethMesh,
    lowerTeethMesh,
    tongueMesh,
    oralCavityMat,
    teethMat,
    tongueMat,
    oralCavityGeom,
    upperTeethGeom,
    lowerTeethGeom,
    tongueGeom,
    dispose,
  };
}

/**
 * Compute per-eye mirrored gaze normalized vector [-1, +1] directly from MediaPipe iris landmarks (468-477)
 * relative to eye corners (33/133 for viewer-right eye, 263/362 for viewer-left eye).
 * Positive gazeX = looking toward viewer's right (+X in mirror); positive gazeY = looking up (+Y).
 */
export function computeIrisGazeNormalized(
  landmarks: Point3D[] | null | undefined,
  videoAspect: number,
  side: 'left' | 'right'
): { gazeX: number; gazeY: number } | null {
  return computeSubjectEyeGazeInViewer(landmarks, videoAspect, side, MIRROR_PREVIEW);
}

/**
 * Per-frame ARKit Rigged Head Driver:
 * - Drives all 52 ARKit morph targets from smoothed MediaPipe blendshapes.
 * - Drives mirrored head rotation & subtle translation from MediaPipe `facialTransformationMatrix`
 *   (or smooth backend 6DRepNet/3DDFA quaternion in profile mode |yaw| >= 35°).
 * - Smooths CIELAB skin color with a ~2.0 s EMA so skin tone never flickers.
 * - Drives procedural spherical eyeballs from iris landmarks (468-477) + eyeLook blendshape fallback + ambient pupil dilation.
 * - Keeps Teri / To'r / Konturlar / Z-depth / Tiklash controls 100% functional.
 */
export class ArkitHeadDriver {
  private readonly rxFilter = new OneEuroFilter(2.2, 0.08, 1.0);
  private readonly ryFilter = new OneEuroFilter(2.2, 0.08, 1.0);
  private readonly rzFilter = new OneEuroFilter(2.2, 0.08, 1.0);
  private readonly txFilter = new OneEuroFilter(1.6, 0.04, 1.0);
  private readonly tyFilter = new OneEuroFilter(1.6, 0.04, 1.0);
  private readonly tzFilter = new OneEuroFilter(1.6, 0.04, 1.0);
  private readonly leftEyeYawFilter = new OneEuroFilter(3.2, 0.16, 1.0);
  private readonly leftEyePitchFilter = new OneEuroFilter(3.2, 0.16, 1.0);
  private readonly rightEyeYawFilter = new OneEuroFilter(3.2, 0.16, 1.0);
  private readonly rightEyePitchFilter = new OneEuroFilter(3.2, 0.16, 1.0);

  private readonly tmpMat4 = new THREE.Matrix4();
  private readonly tmpEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  private readonly eyeEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  private readonly targetQuat = new THREE.Quaternion();
  private readonly smoothedQuat = new THREE.Quaternion();
  private readonly identityQuat = new THREE.Quaternion();

  private readonly skinSrgbEma: [number, number, number] = [0.80, 0.63, 0.53];
  private skinEmaInitialized = false;
  private pupilRadiusEma = 0.165;
  private mouthWidthScaleEma = 1.0;
  private mouthHeightScaleEma = 1.0;
  private readonly jawEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  private lastSkinSampleMs = 0;
  private skinSampleCanvas: HTMLCanvasElement | null = null;
  private readonly tmpColor = new THREE.Color();
  /** Gentle automatic resting baseline for browDown/frown when no saved profile exists yet */
  private readonly autoNeutralBs = new Float32Array(ARKIT_52_NAMES.length);
  private autoNeutralSamples = 0;
  private readonly adjustedBs = new Float32Array(ARKIT_52_NAMES.length);

  public reset(): void {
    this.rxFilter.reset();
    this.ryFilter.reset();
    this.rzFilter.reset();
    this.txFilter.reset();
    this.tyFilter.reset();
    this.tzFilter.reset();
    this.leftEyeYawFilter.reset();
    this.leftEyePitchFilter.reset();
    this.rightEyeYawFilter.reset();
    this.rightEyePitchFilter.reset();
    this.smoothedQuat.identity();
    this.skinEmaInitialized = false;
    this.pupilRadiusEma = 0.165;
    this.mouthWidthScaleEma = 1.0;
    this.mouthHeightScaleEma = 1.0;
    this.lastSkinSampleMs = 0;
    this.autoNeutralBs.fill(0);
    this.autoNeutralSamples = 0;
  }

  public getSmoothedSkinSrgb(): [number, number, number] {
    return this.skinSrgbEma;
  }

  /**
   * Update CIELAB skin color EMA (~2.0 s time constant) from webcam patches and/or backend biometrics.
   */
  public updateSkinTone(params: {
    nowMs: number;
    deltaSec: number;
    video: HTMLVideoElement | null;
    landmarks: Point3D[] | null;
    backendSkinRgb255: [number, number, number] | null;
    absYawDeg: number;
    isLockedReport: boolean;
  }): [number, number, number] {
    const { nowMs, deltaSec, video, landmarks, backendSkinRgb255, absYawDeg, isLockedReport } = params;

    let measured: [number, number, number] | null = null;

    // Sample video patches at ~5 Hz (200 ms) when frontal, combining with C++ biometrics CIELAB when connected
    if (!isLockedReport && absYawDeg < 28 && nowMs - this.lastSkinSampleMs >= 200) {
      this.lastSkinSampleMs = nowMs;
      if (typeof document !== 'undefined' && video && landmarks) {
        if (!this.skinSampleCanvas) {
          this.skinSampleCanvas = document.createElement('canvas');
        }
        const patch = sampleFaceSkinCielabFromVideo(video, landmarks, this.skinSampleCanvas);
        if (patch) {
          measured = patch.srgb01;
        }
      }
      if (backendSkinRgb255) {
        const beSrgb = backendRgbToSkinSrgb01(backendSkinRgb255);
        if (measured) {
          // Blend 55% live patch CIELAB + 45% C++ uncompressed V4L2 biometrics CIELAB
          measured = [
            measured[0] * 0.55 + beSrgb[0] * 0.45,
            measured[1] * 0.55 + beSrgb[1] * 0.45,
            measured[2] * 0.55 + beSrgb[2] * 0.45,
          ];
        } else {
          measured = beSrgb;
        }
      }
    }

    if (measured) {
      if (!this.skinEmaInitialized) {
        this.skinSrgbEma[0] = measured[0];
        this.skinSrgbEma[1] = measured[1];
        this.skinSrgbEma[2] = measured[2];
        this.skinEmaInitialized = true;
      } else {
        // Slow ~2.0 s EMA so skin color adapts naturally without any flicker!
        const alpha = clamp(1.0 - Math.exp(-Math.max(0.05, deltaSec * 6.0) / SKIN_TONE_EMA_TAU_SEC), 0.04, 0.22);
        this.skinSrgbEma[0] += (measured[0] - this.skinSrgbEma[0]) * alpha;
        this.skinSrgbEma[1] += (measured[1] - this.skinSrgbEma[1]) * alpha;
        this.skinSrgbEma[2] += (measured[2] - this.skinSrgbEma[2]) * alpha;
      }
    }

    return this.skinSrgbEma;
  }

  /**
   * Apply smoothed 52 ARKit blendshapes, mirrored head pose (rotation + translation),
   * CIELAB skin tinting, and Teri/To'r/Konturlar/Z-depth modes to the loaded ARKit head asset.
   */
  /** Subtract saved personal neutral baseline or auto-learned calm-frontal brow/frown offset into `out`. */
  public computeNeutralSubtracted(
    blendshapeValues: Float32Array,
    neutralBlendshapes: number[] | null | undefined,
    absYawDeg: number,
    isLockedReport: boolean,
    out: Float32Array
  ): Float32Array {
    const hasSavedNeutral = Boolean(neutralBlendshapes && neutralBlendshapes.length === ARKIT_52_NAMES.length);
    if (!hasSavedNeutral && !isLockedReport && absYawDeg < 15) {
      const jawNow = blendshapeValues[BS_IDX.jawOpen] ?? 0;
      const smileNow = 0.5 * ((blendshapeValues[BS_IDX.mouthSmileLeft] ?? 0) + (blendshapeValues[BS_IDX.mouthSmileRight] ?? 0));
      if (jawNow < 0.08 && smileNow < 0.14) {
        this.autoNeutralSamples = Math.min(240, this.autoNeutralSamples + 1);
        const a = this.autoNeutralSamples < 25 ? 0.12 : 0.015;
        for (let i = 0; i < ARKIT_52_NAMES.length; i++) {
          const nm = ARKIT_52_NAMES[i];
          if (nm.startsWith('browDown') || nm.startsWith('mouthFrown') || nm.startsWith('eyeSquint')) {
            const cap = nm.startsWith('browDown') ? 0.45 : 0.22;
            const v = clamp(blendshapeValues[i] ?? 0, 0, cap);
            this.autoNeutralBs[i] += (v - this.autoNeutralBs[i]) * a;
          }
        }
      }
    }
    for (let i = 0; i < ARKIT_52_NAMES.length; i++) {
      const rawV = clamp(blendshapeValues[i] ?? 0, 0, 1);
      const baseV = hasSavedNeutral ? clamp(neutralBlendshapes![i] ?? 0, 0, 0.48) : this.autoNeutralBs[i];
      out[i] = baseV > 0.004 ? clamp(Math.max(0, rawV - baseV) / Math.max(0.45, 1.0 - baseV), 0, 1) : rawV;
    }
    return out;
  }

  public applyFrame(params: {
    asset: LoadedArkitHeadAsset;
    blendshapeValues: Float32Array;
    landmarks?: Point3D[] | null;
    videoAspect?: number;
    ambientLuminance?: number;
    absYawDeg?: number;
    irisColorHex?: string;
    facialMatrix: Float32Array | null | undefined;
    fallbackYawDeg: number;
    fallbackPitchDeg: number;
    fallbackRollDeg: number;
    useBackendProfileQuat: boolean;
    backendProfileQuat: THREE.Quaternion;
    deltaSec: number;
    isLockedReport: boolean;
    surfaceMode: 'skin' | 'wireframe';
    showContours: boolean;
    zDepthGain: number;
    isDarkTheme: boolean;
    hairDetailLevel?: 'high' | 'low' | 'off';
    hasPersonalAvatar?: boolean;
    neutralBlendshapes?: number[] | null;
    neutralPoseOffset?: [number, number, number] | null;
    textureSourceMode?: AvatarTextureSourceMode;
    debugViewMode?: AvatarDebugViewMode;
    extraShadersEnabled?: boolean;
    liveVideoTex?: THREE.Texture | null;
    atlasEnabled?: boolean;
    hairEnabled?: boolean;
    /** Optional Part B1 refined 52-ARKit weights (already neutral-adjusted) */
    solvedWeightsOverride?: Float32Array | null;
    /** Optional Part B3 idle animation signals (auto-blink, micro-saccade, breathing/sway) */
    idleSignals?: { blinkAdd: number; saccadeX: number; saccadeY: number; swayX: number; swayY: number; breathY: number } | null;
  }): void {
    const {
      asset,
      blendshapeValues,
      landmarks = null,
      videoAspect = 16 / 9,
      ambientLuminance = 110,
      absYawDeg = 0,
      irisColorHex = DEFAULT_IRIS_COLOR_HEX,
      facialMatrix,
      fallbackYawDeg,
      fallbackPitchDeg,
      fallbackRollDeg,
      useBackendProfileQuat,
      backendProfileQuat,
      deltaSec,
      isLockedReport,
      surfaceMode,
      showContours,
      zDepthGain,
      isDarkTheme,
      hairDetailLevel = 'high',
      hasPersonalAvatar = false,
      neutralBlendshapes = null,
      neutralPoseOffset = null,
      textureSourceMode = 'atlas',
      debugViewMode = 'final',
      extraShadersEnabled = true,
      liveVideoTex = null,
      atlasEnabled = true,
      hairEnabled = true,
      solvedWeightsOverride = null,
      idleSignals = null,
    } = params;

    asset.stepAtlasCrossfade(deltaSec);
    asset.setDebugViewMode(debugViewMode);

    // 1. Subtract personal neutral blendshape baseline (or auto calm-frontal brow offset) to eliminate stern brows!
    if (solvedWeightsOverride && solvedWeightsOverride.length === ARKIT_52_NAMES.length) {
      for (let i = 0; i < ARKIT_52_NAMES.length; i++) {
        this.adjustedBs[i] = clamp(solvedWeightsOverride[i], 0, 1);
      }
    } else {
      this.computeNeutralSubtracted(blendshapeValues, neutralBlendshapes, absYawDeg, isLockedReport, this.adjustedBs);
    }

    // Apply optional Part B3 auto-blink during tracking loss
    if (idleSignals && idleSignals.blinkAdd > 0.01) {
      this.adjustedBs[BS_IDX.eyeBlinkLeft] = clamp(Math.max(this.adjustedBs[BS_IDX.eyeBlinkLeft], idleSignals.blinkAdd), 0, 1);
      this.adjustedBs[BS_IDX.eyeBlinkRight] = clamp(Math.max(this.adjustedBs[BS_IDX.eyeBlinkRight], idleSignals.blinkAdd), 0, 1);
    }

    for (let m = 0; m < asset.morphMeshes.length; m++) {
      const entry = asset.morphMeshes[m];
      const influences = entry.mesh.morphTargetInfluences;
      if (!influences) continue;
      const idxMap = entry.arkitToMorphIdx;
      for (let i = 0; i < ARKIT_52_NAMES.length; i++) {
        const targetIdx = idxMap[i];
        if (targetIdx >= 0 && targetIdx < influences.length) {
          influences[targetIdx] = this.adjustedBs[i];
        }
      }
    }

    // 2. Drive head rotation + subtle translation STRICTLY through lib/avatar/coords.ts (one source of truth!)
    let targetTx = 0;
    let targetTy = idleSignals ? idleSignals.breathY : 0;
    let targetTz = 0;
    const pOffPitchDeg = THREE.MathUtils.radToDeg(neutralPoseOffset?.[0] ?? 0);
    const pOffYawDeg = THREE.MathUtils.radToDeg(neutralPoseOffset?.[1] ?? 0);
    const pOffRollDeg = THREE.MathUtils.radToDeg(neutralPoseOffset?.[2] ?? 0);

    if (isLockedReport) {
      this.targetQuat.copy(this.identityQuat);
    } else if (useBackendProfileQuat) {
      this.targetQuat.copy(backendProfileQuat);
    } else if (facialMatrix && facialMatrix.length >= 16) {
      const subjPose = parseMediaPipeFacialMatrix(facialMatrix, landmarks);
      const viewerEuler = subjectPoseToViewerEuler(
        {
          yawDeg: clamp(subjPose.yawDeg - pOffYawDeg, -80, 80),
          pitchDeg: clamp(subjPose.pitchDeg - pOffPitchDeg, -45, 45),
          rollDeg: clamp(subjPose.rollDeg - pOffRollDeg, -40, 40),
        },
        MIRROR_PREVIEW
      );
      const rx = this.rxFilter.filter(clamp(viewerEuler.rx + (idleSignals?.swayX ?? 0), -0.78, 0.78), deltaSec);
      const ry = this.ryFilter.filter(clamp(viewerEuler.ry + (idleSignals?.swayY ?? 0), -1.35, 1.35), deltaSec);
      const rz = this.rzFilter.filter(clamp(viewerEuler.rz, -0.65, 0.65), deltaSec);
      this.tmpEuler.set(rx, ry, rz, 'YXZ');
      this.targetQuat.setFromEuler(this.tmpEuler);

      const vt = subjectTranslationToViewer(
        subjPose.txCm, subjPose.tyCm, subjPose.tzCm, ARKIT_TRANSLATION_SCALE, MIRROR_PREVIEW
      );
      targetTx = this.txFilter.filter(clamp(vt.tx, -0.22, 0.22), deltaSec);
      targetTy = this.tyFilter.filter(clamp(vt.ty, -0.18, 0.18), deltaSec) + (idleSignals?.breathY ?? 0);
      targetTz = this.tzFilter.filter(clamp(vt.tz, -0.16, 0.16), deltaSec);
    } else {
      const viewerEuler = subjectPoseToViewerEuler(
        {
          yawDeg: clamp(fallbackYawDeg - pOffYawDeg, -85, 85),
          pitchDeg: clamp(fallbackPitchDeg - pOffPitchDeg, -45, 45),
          rollDeg: clamp(fallbackRollDeg - pOffRollDeg, -40, 40),
        },
        MIRROR_PREVIEW
      );
      const rx = this.rxFilter.filter(viewerEuler.rx + (idleSignals?.swayX ?? 0), deltaSec);
      const ry = this.ryFilter.filter(viewerEuler.ry + (idleSignals?.swayY ?? 0), deltaSec);
      const rz = this.rzFilter.filter(viewerEuler.rz, deltaSec);
      this.tmpEuler.set(rx, ry, rz, 'YXZ');
      this.targetQuat.setFromEuler(this.tmpEuler);
    }

    const slerpAlpha = clamp(1 - Math.exp(-16 * Math.min(deltaSec, 0.05)), 0.08, 1.0);
    this.smoothedQuat.slerp(this.targetQuat, slerpAlpha);
    asset.normalizedRoot.quaternion.copy(this.smoothedQuat);
    asset.normalizedRoot.position.set(
      isLockedReport ? 0 : targetTx,
      isLockedReport ? 0 : targetTy,
      isLockedReport ? 0 : targetTz
    );

    // Z-depth slider calibration (keeps Z-depth UI button active!)
    asset.normalizedRoot.scale.set(1.0, 1.0, clamp(zDepthGain, 0.82, 1.38));

    // 3. Apply CIELAB skin color tint, Atlas / Jonli / Aralash mode & Teri / To'r / Konturlar modes
    const isWire = surfaceMode === 'wireframe';
    this.tmpColor.setRGB(
      this.skinSrgbEma[0],
      this.skinSrgbEma[1],
      this.skinSrgbEma[2],
      THREE.SRGBColorSpace
    );
    const wireHex = isDarkTheme ? '#38bdf8' : '#0284C7';
    const texModeFloat =
      isWire || isLockedReport || !liveVideoTex || textureSourceMode === 'atlas'
        ? 0.0
        : textureSourceMode === 'live'
        ? 1.0
        : 2.0;
    const liveWeight = texModeFloat > 0.5 ? clamp(1.0 - (absYawDeg - 14) / 22, 0, 1) : 0.0;

    let faceCx = 0.5, faceCy = 0.48, faceW = 0.40, faceH = 0.52;
    if (landmarks && landmarks.length >= 468) {
      const p168 = landmarks[168], p10 = landmarks[10], p152 = landmarks[152], p234 = landmarks[234], p454 = landmarks[454];
      if (p168 && p10 && p152 && p234 && p454) {
        faceCx = clamp(p168.x, 0.15, 0.85);
        faceCy = clamp(0.5 * (p10.y + p152.y), 0.15, 0.85);
        faceW = clamp(Math.abs(p454.x - p234.x), 0.10, 0.85);
        faceH = clamp(Math.abs(p152.y - p10.y), 0.14, 0.90);
      }
    }

    for (let i = 0; i < asset.skinMaterials.length; i++) {
      const mat = asset.skinMaterials[i];
      const uni = asset.skinTintUniforms[i];
      mat.wireframe = isWire;
      uni.uExtraShadersOn.value = extraShadersEnabled ? 1.0 : 0.0;
      uni.uTexSourceMode.value = texModeFloat;
      uni.uLiveBlendWeight.value = liveWeight;
      if (liveVideoTex && texModeFloat > 0.5) {
        uni.uLiveVideoTex.value = liveVideoTex;
        uni.uLiveFaceRect.value.set(faceCx, faceCy, faceW, faceH);
      }
      if (!atlasEnabled && uni.uHasPersonalAtlas.value === 1.0) {
        uni.uHasPersonalAtlas.value = 0.0;
      }
      if (isWire || debugViewMode === 'silhouette') {
        uni.uSkinTintRgb.value.set(wireHex);
        uni.uSkinTintStrength.value = 1.0;
        mat.transparent = true;
        mat.opacity = 0.72;
      } else {
        uni.uSkinTintRgb.value.copy(this.tmpColor);
        uni.uSkinTintStrength.value = SKIN_TINT_STRENGTH;
        mat.transparent = false;
        mat.opacity = 1.0;
      }
    }

    // Konturlar edge overlay (NEVER visible in plain Teri mode unless Konturlar is toggled ON)
    asset.contourMaterial.color.set(isDarkTheme ? '#67e8f9' : '#0284C7');
    asset.contourMaterial.opacity = isDarkTheme ? 0.16 : 0.20;
    const showContourMeshes = showContours && !isWire;
    for (let i = 0; i < asset.contourMeshes.length; i++) {
      asset.contourMeshes[i].visible = showContourMeshes;
    }

    // Part A5: Hair is strictly rigid child of normalizedRoot (ZERO detached pivot/spring offset!)
    asset.hairRig.setDetailLevel(hairEnabled ? hairDetailLevel : 'off');
    asset.hairRig.setWireframe(isWire);
    asset.eyebrowCards.group.visible = hasPersonalAvatar && !isWire && hairEnabled && hairDetailLevel !== 'off';

    // 4. STEP A4 — Iris-Driven Procedural Eyeballs STRICTLY via lib/avatar/coords.ts
    // procLeftEyeMesh sits on SCREEN LEFT (-X) = subject LEFT when MIRROR_PREVIEW=true, subject RIGHT when false
    const screenLeftSubjEye: 'left' | 'right' = MIRROR_PREVIEW ? 'left' : 'right';
    const screenRightSubjEye: 'left' | 'right' = MIRROR_PREVIEW ? 'right' : 'left';
    const blinkScreenL = clamp(this.adjustedBs[screenLeftSubjEye === 'left' ? BS_IDX.eyeBlinkLeft : BS_IDX.eyeBlinkRight] ?? 0, 0, 1);
    const blinkScreenR = clamp(this.adjustedBs[screenRightSubjEye === 'left' ? BS_IDX.eyeBlinkLeft : BS_IDX.eyeBlinkRight] ?? 0, 0, 1);
    const squintScreenL = clamp(this.adjustedBs[screenLeftSubjEye === 'left' ? BS_IDX.eyeSquintLeft : BS_IDX.eyeSquintRight] ?? 0, 0, 1);
    const squintScreenR = clamp(this.adjustedBs[screenRightSubjEye === 'left' ? BS_IDX.eyeSquintLeft : BS_IDX.eyeSquintRight] ?? 0, 0, 1);

    const bsRec: Record<string, number> = {
      eyeLookInLeft: this.adjustedBs[BS_IDX.eyeLookInLeft] ?? 0,
      eyeLookOutLeft: this.adjustedBs[BS_IDX.eyeLookOutLeft] ?? 0,
      eyeLookUpLeft: this.adjustedBs[BS_IDX.eyeLookUpLeft] ?? 0,
      eyeLookDownLeft: this.adjustedBs[BS_IDX.eyeLookDownLeft] ?? 0,
      eyeLookInRight: this.adjustedBs[BS_IDX.eyeLookInRight] ?? 0,
      eyeLookOutRight: this.adjustedBs[BS_IDX.eyeLookOutRight] ?? 0,
      eyeLookUpRight: this.adjustedBs[BS_IDX.eyeLookUpRight] ?? 0,
      eyeLookDownRight: this.adjustedBs[BS_IDX.eyeLookDownRight] ?? 0,
    };
    const bsGazeSL = computeBlendshapeEyeGazeInViewer(bsRec, screenLeftSubjEye, MIRROR_PREVIEW);
    const bsGazeSR = computeBlendshapeEyeGazeInViewer(bsRec, screenRightSubjEye, MIRROR_PREVIEW);

    const canUseIris = !isLockedReport && absYawDeg < 34 && Boolean(landmarks && landmarks.length >= 478);
    const irisSL = canUseIris && blinkScreenL < 0.65 ? computeSubjectEyeGazeInViewer(landmarks, videoAspect, screenLeftSubjEye, MIRROR_PREVIEW) : null;
    const irisSR = canUseIris && blinkScreenR < 0.65 ? computeSubjectEyeGazeInViewer(landmarks, videoAspect, screenRightSubjEye, MIRROR_PREVIEW) : null;

    const sacX = idleSignals?.saccadeX ?? 0;
    const sacY = idleSignals?.saccadeY ?? 0;
    const rawGazeXL = (irisSL ? irisSL.gazeX * 0.78 + bsGazeSL.gazeX * 0.22 : bsGazeSL.gazeX) + sacX;
    const rawGazeYL = (irisSL ? irisSL.gazeY * 0.72 + bsGazeSL.gazeY * 0.28 : bsGazeSL.gazeY) + sacY;
    const rawGazeXR = (irisSR ? irisSR.gazeX * 0.78 + bsGazeSR.gazeX * 0.22 : bsGazeSR.gazeX) + sacX;
    const rawGazeYR = (irisSR ? irisSR.gazeY * 0.72 + bsGazeSR.gazeY * 0.28 : bsGazeSR.gazeY) + sacY;

    const yawL = this.leftEyeYawFilter.filter(clamp(rawGazeXL * EYE_MAX_YAW_RAD, -EYE_MAX_YAW_RAD, EYE_MAX_YAW_RAD), deltaSec);
    const pitchL = this.leftEyePitchFilter.filter(clamp(-rawGazeYL * EYE_MAX_PITCH_RAD, -EYE_MAX_PITCH_RAD, EYE_MAX_PITCH_RAD), deltaSec);
    const yawR = this.rightEyeYawFilter.filter(clamp(rawGazeXR * EYE_MAX_YAW_RAD, -EYE_MAX_YAW_RAD, EYE_MAX_YAW_RAD), deltaSec);
    const pitchR = this.rightEyePitchFilter.filter(clamp(-rawGazeYR * EYE_MAX_PITCH_RAD, -EYE_MAX_PITCH_RAD, EYE_MAX_PITCH_RAD), deltaSec);

    asset.procLeftEyeMesh.visible = !isWire && debugViewMode !== 'silhouette';
    asset.procRightEyeMesh.visible = !isWire && debugViewMode !== 'silhouette';
    this.eyeEuler.set(pitchL, yawL, 0, 'YXZ');
    asset.procLeftEyeMesh.quaternion.setFromEuler(this.eyeEuler);
    this.eyeEuler.set(pitchR, yawR, 0, 'YXZ');
    asset.procRightEyeMesh.quaternion.setFromEuler(this.eyeEuler);

    const lumNorm = clamp((ambientLuminance - 42) / 130, 0, 1);
    const targetPupil = PUPIL_RADIUS_DIM + (PUPIL_RADIUS_BRIGHT - PUPIL_RADIUS_DIM) * lumNorm;
    const pupilAlpha = clamp(1 - Math.exp(-deltaSec * 3.0), 0.03, 0.25);
    this.pupilRadiusEma += (targetPupil - this.pupilRadiusEma) * pupilAlpha;

    const lu = asset.procLeftEyeMat.uniforms;
    lu.uEyeBlink.value = blinkScreenL;
    lu.uEyeSquint.value = squintScreenL;
    lu.uPupilRadius.value = this.pupilRadiusEma;
    lu.uIrisColor.value.set(irisColorHex);
    lu.uRenderMode.value = isWire ? 2.0 : 0.0;

    const ru = asset.procRightEyeMat.uniforms;
    ru.uEyeBlink.value = blinkScreenR;
    ru.uEyeSquint.value = squintScreenR;
    ru.uPupilRadius.value = this.pupilRadiusEma;
    ru.uIrisColor.value.set(irisColorHex);
    ru.uRenderMode.value = isWire ? 2.0 : 0.0;

    // 5. STEP 4 / PART B3 — Mouth-Gated Upper (Skull) & Lower (Jaw) Teeth + Dark Red/Brown Oral Cavity + Pink Tongue
    const jawOpen = clamp(this.adjustedBs[BS_IDX.jawOpen] ?? 0, 0, 1);
    const mouthClose = clamp(this.adjustedBs[BS_IDX.mouthClose] ?? 0, 0, 1);
    const jawLeft = clamp(this.adjustedBs[BS_IDX.jawLeft] ?? 0, 0, 1);
    const jawRight = clamp(this.adjustedBs[BS_IDX.jawRight] ?? 0, 0, 1);
    const jawForward = clamp(this.adjustedBs[BS_IDX.jawForward] ?? 0, 0, 1);
    const mouthUpperUp = clamp(0.5 * ((this.adjustedBs[BS_IDX.mouthUpperUpLeft] ?? 0) + (this.adjustedBs[BS_IDX.mouthUpperUpRight] ?? 0)), 0, 1);
    const mouthLowerDown = clamp(0.5 * ((this.adjustedBs[BS_IDX.mouthLowerDownLeft] ?? 0) + (this.adjustedBs[BS_IDX.mouthLowerDownRight] ?? 0)), 0, 1);
    const mouthSmile = clamp(0.5 * ((this.adjustedBs[BS_IDX.mouthSmileLeft] ?? 0) + (this.adjustedBs[BS_IDX.mouthSmileRight] ?? 0)), 0, 1);
    const mouthPucker = clamp(this.adjustedBs[BS_IDX.mouthPucker] ?? 0, 0, 1);
    const mouthFunnel = clamp(this.adjustedBs[BS_IDX.mouthFunnel] ?? 0, 0, 1);
    const tongueOut = clamp(this.adjustedBs[BS_IDX.tongueOut] ?? 0, 0, 1);

    // Measure real mouth width/height from MediaPipe landmarks (61, 291, 13, 14) normalized to rigid outer eye span (33, 263)
    let landmarkLipOpenRatio = 0;
    if (landmarks && landmarks.length >= 468 && absYawDeg < 34) {
      const p61 = landmarks[61];
      const p291 = landmarks[291];
      const p13 = landmarks[13];
      const p14 = landmarks[14];
      const p33 = landmarks[33];
      const p263 = landmarks[263];
      if (p61 && p291 && p13 && p14 && p33 && p263) {
        const aspect = videoAspect > 0.3 && videoAspect < 4 ? videoAspect : 16 / 9;
        const eyeOuterW = Math.max(0.05, Math.hypot((p263.x - p33.x) * aspect, p263.y - p33.y));
        const mouthW = Math.hypot((p291.x - p61.x) * aspect, p291.y - p61.y);
        const mouthH = Math.max(0, p14.y - p13.y);
        const widthRatio = mouthW / eyeOuterW; // ~0.56 average resting ratio
        landmarkLipOpenRatio = mouthH / Math.max(0.02, mouthW);

        const targetWScale = clamp(widthRatio / 0.56, TEETH_WIDTH_SCALE_MIN, TEETH_WIDTH_SCALE_MAX);
        const targetHScale = clamp(
          0.94 + clamp(landmarkLipOpenRatio, 0, 0.55) * 0.34,
          TEETH_HEIGHT_SCALE_MIN,
          TEETH_HEIGHT_SCALE_MAX
        );
        const mAlpha = clamp(1 - Math.exp(-deltaSec * 8.0), 0.08, 0.35);
        this.mouthWidthScaleEma += (targetWScale - this.mouthWidthScaleEma) * mAlpha;
        this.mouthHeightScaleEma += (targetHScale - this.mouthHeightScaleEma) * mAlpha;
      }
    }

    // Strict visibility gating: upper teeth hidden when covered by upper lip; teeth NEVER poke through closed/rolled lips!
    const mouthRollUpper = clamp(this.adjustedBs[BS_IDX.mouthRollUpper] ?? 0, 0, 1);
    const mouthRollLower = clamp(this.adjustedBs[BS_IDX.mouthRollLower] ?? 0, 0, 1);
    const mouthPress = clamp(0.5 * ((this.adjustedBs[BS_IDX.mouthPressLeft] ?? 0) + (this.adjustedBs[BS_IDX.mouthPressRight] ?? 0)), 0, 1);
    const lipSealed = mouthClose > 0.38 || mouthPress > 0.42 || (mouthRollUpper > 0.40 && mouthRollLower > 0.40);
    const netJawOpen = lipSealed ? 0 : Math.max(0, jawOpen - mouthClose * 0.90);
    const upperCoveredByLip = mouthRollUpper > 0.32 || mouthClose > 0.36 || mouthPress > 0.38;
    const effectiveUpperExposure = upperCoveredByLip ? 0 : netJawOpen + mouthUpperUp * 0.52 + mouthSmile * 0.14 * (1 - mouthClose);
    const effectiveLowerExposure = mouthRollLower > 0.36 || lipSealed ? 0 : netJawOpen + mouthLowerDown * 0.55;
    const lipPartedByLm = !lipSealed && landmarkLipOpenRatio > 0.068 && mouthClose < 0.32;

    const showUpperTeeth =
      !isWire &&
      !upperCoveredByLip &&
      (effectiveUpperExposure > TEETH_OPEN_THRESHOLD ||
        mouthUpperUp > 0.20 ||
        lipPartedByLm ||
        tongueOut > 0.08);
    const showLowerTeeth =
      !isWire &&
      !lipSealed &&
      mouthRollLower < 0.36 &&
      (effectiveLowerExposure > TEETH_OPEN_THRESHOLD ||
        mouthLowerDown > 0.20 ||
        (landmarkLipOpenRatio > 0.095 && mouthClose < 0.28) ||
        tongueOut > 0.08);
    const showTongue =
      !isWire &&
      !lipSealed &&
      (tongueOut > 0.07 ||
        netJawOpen > TONGUE_OPEN_THRESHOLD ||
        (landmarkLipOpenRatio > 0.12 && mouthClose < 0.25));
    const showOralCavity = !isWire && (showUpperTeeth || showLowerTeeth || showTongue);

    const mc = asset.mouth.center;
    const mw = asset.mouth.width;
    const mh = asset.mouth.height;
    const baseTeethScale = mw * 0.78;
    const teethSX = baseTeethScale * this.mouthWidthScaleEma;
    const teethSY = baseTeethScale * this.mouthHeightScaleEma;
    const teethSZ = baseTeethScale * 0.92;
    const frontTeethZ = mc.z + asset.mouth.depth * 0.28;
    const jawLatSign = expectedViewerSideSignForSubjectChannel('jawLeft', MIRROR_PREVIEW);

    // Dark red/brown oral cavity tucked cleanly behind lip plane
    asset.oralCavityMesh.visible = showOralCavity;
    if (showOralCavity) {
      asset.oralCavityMesh.position.set(mc.x, mc.y - netJawOpen * mh * 0.25, mc.z - asset.mouth.depth * 0.06);
      asset.oralCavityMesh.scale.set(
        mw * 0.96 * this.mouthWidthScaleEma,
        mh * (0.85 + netJawOpen * 1.15),
        Math.max(0.22, asset.mouth.depth * 1.05)
      );
    }

    // Upper teeth remain strictly attached to the skull (zero jaw drift) and recess cleanly on lip roll/pucker
    asset.upperTeethMesh.visible = showUpperTeeth;
    if (showUpperTeeth) {
      const upperIncisalY = mc.y + mh * 0.06;
      const upperRecessZ = frontTeethZ - mouthPucker * 0.028 - mouthFunnel * 0.018 - mouthRollUpper * 0.032;
      asset.upperTeethMesh.position.set(mc.x, upperIncisalY, upperRecessZ);
      asset.upperTeethMesh.quaternion.identity();
      asset.upperTeethMesh.scale.set(teethSX, teethSY, teethSZ);
    }

    // Lower teeth follow jawOpen, jawLeft/Right (via coords.ts!), and jawForward (strictly contained inside mandible!)
    asset.lowerTeethMesh.visible = showLowerTeeth;
    if (showLowerTeeth) {
      const jawLatX = (jawLeft - jawRight) * jawLatSign * mw * 0.14;
      const jawDropY = clamp(netJawOpen * mh * 1.55 + mouthLowerDown * mh * 0.22, 0, mh * 1.75);
      const jawArcBackZ = netJawOpen * 0.032;
      const jawFwdZ = jawForward * 0.024;
      const lowerIncisalY = mc.y - mh * 0.05 - jawDropY;
      const lowerRecessZ = frontTeethZ - 0.020 - jawArcBackZ + jawFwdZ - mouthPucker * 0.026 - mouthRollLower * 0.030;

      asset.lowerTeethMesh.position.set(mc.x + jawLatX, lowerIncisalY, lowerRecessZ);
      this.jawEuler.set(clamp(netJawOpen * 0.26, 0, 0.32), 0, 0, 'YXZ');
      asset.lowerTeethMesh.quaternion.setFromEuler(this.jawEuler);
      asset.lowerTeethMesh.scale.set(teethSX * 0.92, teethSY * 0.92, teethSZ * 0.92);
    }

    // Pink specular tongue moves with jawOpen & clamped tongueOut without piercing chin or closed lips
    asset.tongueMesh.visible = showTongue;
    if (showTongue) {
      const clampedTongueOut = clamp(tongueOut * clamp(netJawOpen * 3.5 + 0.25, 0, 1), 0, 0.85);
      const jawLatX = (jawLeft - jawRight) * jawLatSign * mw * 0.10;
      const tongueY = mc.y - mh * 0.14 - clamp(netJawOpen * mh * 1.02, 0, mh * 1.15) + clampedTongueOut * 0.016;
      const tongueZ = mc.z + asset.mouth.depth * 0.04 + clampedTongueOut * 0.042 - netJawOpen * 0.016;
      asset.tongueMesh.position.set(mc.x + jawLatX, tongueY, tongueZ);
      this.jawEuler.set(clamp(netJawOpen * 0.16 + clampedTongueOut * 0.06, 0, 0.22), 0, 0, 'YXZ');
      asset.tongueMesh.quaternion.setFromEuler(this.jawEuler);
      const tScale = mw * 0.68;
      asset.tongueMesh.scale.set(tScale * this.mouthWidthScaleEma, tScale, tScale);

      const tu = asset.tongueMat.uniforms;
      tu.uTongueOut.value = clampedTongueOut;
      tu.uJawOpen.value = netJawOpen;
      tu.uMouthSmile.value = mouthSmile;
      tu.uMouthPucker.value = mouthPucker;
      tu.uMouthFunnel.value = mouthFunnel;
      tu.uRenderMode.value = isWire ? 2.0 : 0.0;
      tu.uOpacity.value = isWire ? 0.0 : 0.99;
    }
  }
}

/**
 * Part B3: Lightweight zero-allocation idle motion controller:
 * auto-blink during tracking loss (3.2-4.8s), subtle eye micro-saccades,
 * gentle breathing lift & tiny head sway when still.
 */
export class IdleAnimationController {
  private elapsed = 0;
  private nextBlinkAt = 3.4;
  private blinkPhase = -1;
  private nextSaccadeAt = 2.1;
  private targetSacX = 0;
  private targetSacY = 0;
  private curSacX = 0;
  private curSacY = 0;
  public readonly signals = { blinkAdd: 0, saccadeX: 0, saccadeY: 0, breathY: 0, swayX: 0, swayY: 0 };

  public step(deltaSec: number, hasLiveTracking: boolean, headMotionSpeed = 0): typeof this.signals {
    const dt = clamp(deltaSec, 1 / 240, 0.08);
    this.elapsed += dt;

    // 1. Auto-blink strictly during tracking loss (never fights user's real blinks!)
    let blinkAdd = 0;
    if (!hasLiveTracking) {
      if (this.blinkPhase < 0 && this.elapsed >= this.nextBlinkAt) {
        this.blinkPhase = 0;
        this.nextBlinkAt = this.elapsed + 3.2 + ((Math.sin(this.elapsed * 12.9898) * 43758.5453) % 1 + 1) * 0.8;
      }
      if (this.blinkPhase >= 0) {
        this.blinkPhase += dt / 0.16;
        if (this.blinkPhase >= 1) { this.blinkPhase = -1; blinkAdd = 0; }
        else blinkAdd = Math.sin(this.blinkPhase * Math.PI);
      }
    } else {
      this.blinkPhase = -1;
    }

    // 2. Subtle eye micro-saccades when steady (gentle ±0.032 normalized gaze micro-shifts)
    const stillness = clamp(1 - headMotionSpeed * 4.5, 0, 1);
    if (this.elapsed >= this.nextSaccadeAt) {
      this.nextSaccadeAt = this.elapsed + 1.9 + Math.abs(Math.sin(this.elapsed * 7.31)) * 1.7;
      const amp = hasLiveTracking ? 0.024 * stillness : 0.048;
      this.targetSacX = Math.sin(this.elapsed * 19.7) * amp;
      this.targetSacY = Math.cos(this.elapsed * 13.3) * amp * 0.65;
    }
    const sacA = clamp(1 - Math.exp(-dt * 18), 0.1, 0.6);
    this.curSacX += (this.targetSacX - this.curSacX) * sacA;
    this.curSacY += (this.targetSacY - this.curSacY) * sacA;

    // 3. Gentle breathing (~0.22 Hz) + micro head sway damped smoothly when moving
    const breathW = hasLiveTracking ? stillness * 0.55 : 1.0;
    this.signals.blinkAdd = blinkAdd;
    this.signals.saccadeX = this.curSacX;
    this.signals.saccadeY = this.curSacY;
    this.signals.breathY = Math.sin(this.elapsed * 1.38) * 0.0045 * breathW;
    this.signals.swayX = Math.sin(this.elapsed * 0.55) * 0.0055 * breathW;
    this.signals.swayY = Math.cos(this.elapsed * 0.41) * 0.0075 * breathW;
    return this.signals;
  }
}
