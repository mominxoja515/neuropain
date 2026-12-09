'use client';

import * as THREE from 'three';
import type { Point3D } from '@/types/diagnostic';

export type FaceRenderMode = 'skin' | 'hologram' | 'wireframe';

export interface FaceShaderPlaceholders {
  depthTex: THREE.DataTexture;
  normalTex: THREE.DataTexture;
  skinTex: THREE.DataTexture;
  wrinkleNormalTex: THREE.DataTexture;
}

/**
 * Synthesize a compact 128x128 tileable skin micro-pore & fine dermal crease normal map once on CPU (<2 ms)
 * so close-up skin pores and dynamic expression wrinkles look organic and never waxy/plastic.
 */
function buildProceduralSkinWrinkleNormalMap(): THREE.DataTexture {
  const sz = 128;
  const h = new Float32Array(sz * sz);
  const hash2 = (x: number, y: number) => {
    const n = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
    return n - Math.floor(n);
  };
  for (let y = 0; y < sz; y++) {
    for (let x = 0; x < sz; x++) {
      // Multi-octave tileable micro-pores + fine dermal cross-grain
      const u = (x / sz) * Math.PI * 2;
      const v = (y / sz) * Math.PI * 2;
      const fine = hash2(x % 64, y % 64) * 0.52 + hash2((x >> 1) % 32, (y >> 1) % 32) * 0.30;
      const grain =
        Math.sin(u * 6.0 + Math.sin(v * 3.0) * 0.8) * 0.12 +
        Math.cos(v * 8.0 + Math.cos(u * 4.0) * 0.6) * 0.10;
      h[y * sz + x] = fine + grain;
    }
  }
  const rgba = new Uint8Array(sz * sz * 4);
  for (let y = 0; y < sz; y++) {
    const ym = (y - 1 + sz) % sz;
    const yp = (y + 1) % sz;
    for (let x = 0; x < sz; x++) {
      const xm = (x - 1 + sz) % sz;
      const xp = (x + 1) % sz;
      const gx = (h[y * sz + xp] - h[y * sz + xm]) * 0.65;
      const gy = (h[yp * sz + x] - h[ym * sz + x]) * 0.65;
      const len = Math.hypot(gx, gy, 1.0) || 1.0;
      const o = (y * sz + x) * 4;
      rgba[o] = Math.max(0, Math.min(255, Math.round(((-gx / len) * 0.5 + 0.5) * 255)));
      rgba[o + 1] = Math.max(0, Math.min(255, Math.round(((-gy / len) * 0.5 + 0.5) * 255)));
      rgba[o + 2] = Math.max(0, Math.min(255, Math.round(((1.0 / len) * 0.5 + 0.5) * 255)));
      rgba[o + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(rgba, sz, sz, THREE.RGBAFormat);
  tex.colorSpace = THREE.NoColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

export function createShaderPlaceholders(): FaceShaderPlaceholders {
  const depthTex = new THREE.DataTexture(new Uint8Array([128, 128, 128, 255]), 1, 1, THREE.RGBAFormat);
  depthTex.colorSpace = THREE.NoColorSpace;
  depthTex.needsUpdate = true;

  const normalTex = new THREE.DataTexture(new Uint8Array([128, 128, 255, 255]), 1, 1, THREE.RGBAFormat);
  normalTex.colorSpace = THREE.NoColorSpace;
  normalTex.needsUpdate = true;

  const skinTex = new THREE.DataTexture(new Uint8Array([214, 174, 150, 255]), 1, 1, THREE.RGBAFormat);
  skinTex.colorSpace = THREE.SRGBColorSpace;
  skinTex.needsUpdate = true;

  const wrinkleNormalTex = buildProceduralSkinWrinkleNormalMap();

  return { depthTex, normalTex, skinTex, wrinkleNormalTex };
}

const FACE_SKIN_VERTEX_SHADER = /* glsl */ `
  attribute vec3 aCanonNormal;
  attribute vec2 aCleanUv;
  attribute vec4 aOverlayColor;
  attribute float aRoiMask;
  attribute float aCheekWeight;
  attribute float aSideSign;
  attribute float aLipWeight;
  attribute float aOrbitMask;
  attribute float aNoseMouthMask;
  attribute float aEdgeAlpha;
  attribute vec4 aLipNosePack; // x: lipVolume, y: innerLipTuck, z: nostrilMask, w: upperLipSign
  attribute vec4 aExprMasks;   // x: foreheadMask, y: glabellaMask, z: noseWingMask, w: eyelidCrowMask
  attribute float aNasolabialMask;

  uniform mat3 uHeadBasis;
  uniform float uHasCanonNormal;
  uniform sampler2D uDepthMap;
  uniform float uHasDepthMap;
  uniform float uDepthStrength;
  uniform float uCheekPuff;
  uniform float uCheekSquintL;
  uniform float uCheekSquintR;
  uniform float uMouthPucker;
  uniform float uMouthFunnel;
  uniform float uMouthSmile;
  uniform float uMouthFrown;
  uniform float uMouthRollUpper;
  uniform float uMouthRollLower;
  uniform float uMouthStretch;
  uniform float uNoseSneerL;
  uniform float uNoseSneerR;
  uniform float uEyeSquintL;
  uniform float uEyeSquintR;
  uniform float uJawOpen;

  varying vec2 vDepthUv;
  varying vec2 vCleanUv;
  varying vec4 vOverlayColor;
  varying vec3 vWorldNormal;
  varying vec3 vViewPos;
  varying float vDepthSample;
  varying float vRoiMask;
  varying float vCheekInflate;
  varying float vOrbitMask;
  varying float vNostrilMask;
  varying float vLipVolume;
  varying float vEdgeAlpha;
  varying vec4 vExprMasks;
  varying float vNasolabialMask;

  void main() {
    float lipVolume = aLipNosePack.x;
    float innerLipTuck = aLipNosePack.y;
    float nostrilMask = aLipNosePack.z;
    float upperLipSign = aLipNosePack.w;
    float noseWingMask = aExprMasks.z;
    float eyelidMask = aExprMasks.w;

    vDepthUv = uv;
    vCleanUv = aCleanUv;
    vOverlayColor = aOverlayColor;
    vRoiMask = aRoiMask;
    vOrbitMask = aOrbitMask;
    vNostrilMask = nostrilMask;
    vLipVolume = lipVolume;
    vEdgeAlpha = aEdgeAlpha;
    vExprMasks = aExprMasks;
    vNasolabialMask = aNasolabialMask;

    // 5-tap micro-filtered Depth Anything V2 sample (smooth concave/convex vertex relief on GPU, zero spikes)
    float dC = texture2D(uDepthMap, uv).r;
    float dL = texture2D(uDepthMap, clamp(uv + vec2(-0.008, 0.0), 0.01, 0.99)).r;
    float dR = texture2D(uDepthMap, clamp(uv + vec2(0.008, 0.0), 0.01, 0.99)).r;
    float dU = texture2D(uDepthMap, clamp(uv + vec2(0.0, 0.008), 0.01, 0.99)).r;
    float dD = texture2D(uDepthMap, clamp(uv + vec2(0.0, -0.008), 0.01, 0.99)).r;
    float depthVal = (dC * 0.44 + (dL + dR + dU + dD) * 0.14);
    vDepthSample = mix(0.5, depthVal, uHasDepthMap);

    // GPU-rotated canonical anatomical normal (zero per-frame CPU computeVertexNormals overhead!)
    vec3 headFwd = normalize(uHeadBasis[2]);
    vec3 canonWorldN = uHeadBasis * aCanonNormal;
    float canonLen = length(canonWorldN);
    vec3 nObj = (uHasCanonNormal > 0.5 && canonLen > 0.01) ? (canonWorldN / canonLen) : headFwd;

    // 1. Depth Anything V2 GPU normal displacement:
    //    - Strictly clamped <= 0.16 (prevents nose Z-ballooning!)
    //    - Attenuated by 50% over nose & mouth ROI so nose and lips keep natural human proportions!
    float clampedDepthStr = clamp(uDepthStrength, 0.0, 0.16);
    float noseMouthAtten = mix(1.0, 0.50, clamp(max(aNoseMouthMask, aLipWeight), 0.0, 1.0));
    float depthDisp = (depthVal - 0.50) * clampedDepthStr * aRoiMask * noseMouthAtten * uHasDepthMap;

    // 2. Full 52-Blendshape GPU Vertex Articulation (ZERO double jaw stretching on outer face mesh!)
    float cheekSquint = aSideSign >= 0.0 ? uCheekSquintR : uCheekSquintL;
    float cheekInflate = clamp(uCheekPuff, 0.0, 1.25) * 0.185 * aCheekWeight;
    float cheekRetract = clamp(cheekSquint, 0.0, 1.0) * -0.028 * aCheekWeight;

    // Volumetric lip cushion responding to pucker, funnel, smile/frown, stretch & upper/lower lip roll
    float lipRoll = upperLipSign > 0.5 ? uMouthRollUpper : (upperLipSign < -0.5 ? uMouthRollLower : 0.0);
    float lipTaut = clamp(uMouthStretch * 0.48 + uMouthSmile * 0.28 + uMouthFrown * 0.24, 0.0, 1.0);
    float lipVolScale = clamp(1.0 - lipTaut * 0.30 - lipRoll * 0.62, 0.25, 1.15);
    float lipThicknessDisp = lipVolume * 0.015 * lipVolScale - innerLipTuck * (0.014 + clamp(lipRoll, 0.0, 1.0) * 0.010);
    float puckerProj = (clamp(uMouthPucker, 0.0, 1.0) * 0.032 + clamp(uMouthFunnel, 0.0, 1.0) * 0.018) * aLipWeight;

    // Orbital concavity + subtle eyelid squint tension (keeps closed eyelids cleanly over eyeballs)
    float eyeSquint = aSideSign >= 0.0 ? uEyeSquintR : uEyeSquintL;
    float orbitConcave = -0.014 * aOrbitMask * (1.0 - 0.35 * uHasDepthMap) + clamp(eyeSquint, 0.0, 1.0) * 0.004 * eyelidMask;

    // Subtle anatomical nostril floor recess + lateral alar flare on noseSneer (zero nose-tip Z-ballooning!)
    float nostrilRecess = -0.022 * nostrilMask;
    float noseSneer = clamp(aSideSign >= 0.0 ? uNoseSneerR : uNoseSneerL, 0.0, 1.0);
    vec3 noseFlare = (uHeadBasis * vec3(aSideSign * 0.017, 0.011, 0.003)) * noseSneer * noseWingMask;

    // Suppress unused uniform warning while guaranteeing zero double jaw stretching on outer face mesh
    float jawNoStretchGuard = uJawOpen * 0.0;
    vCheekInflate = cheekInflate;

    // Head-basis-aligned lateral bulge keeps puffed cheeks anatomically outward at any yaw/pitch/roll
    vec3 lateralBulge = (uHeadBasis * vec3(aSideSign * 0.36, -0.04, 0.20)) * cheekInflate;
    float totalNormalDisp = depthDisp + cheekInflate + cheekRetract + puckerProj + orbitConcave + lipThicknessDisp + nostrilRecess + jawNoStretchGuard;
    vec3 displacedPos = position + nObj * totalNormalDisp + lateralBulge + noseFlare;

    // Subtle smooth dome normal tilt when cheeks inflate
    vec3 tiltedNormal = normalize(nObj + (uHeadBasis * vec3(aSideSign * 0.26, 0.06, 0.14)) * (cheekInflate * 2.4));

    vec4 mvPosition = modelViewMatrix * vec4(displacedPos, 1.0);
    vViewPos = -mvPosition.xyz;
    vWorldNormal = normalize(normalMatrix * tiltedNormal);

    gl_Position = projectionMatrix * mvPosition;
  }
`;

const FACE_SKIN_FRAGMENT_SHADER = /* glsl */ `
  uniform sampler2D uCleanFaceTex;
  uniform float uHasCleanFaceTex;
  uniform sampler2D uNormalMap;
  uniform float uHasNormalMap;
  uniform sampler2D uWrinkleNormalMap;
  uniform float uNormalStrength;
  uniform float uBrowInnerUp;
  uniform float uBrowDownL;
  uniform float uBrowDownR;
  uniform float uBrowOuterUpL;
  uniform float uBrowOuterUpR;
  uniform float uNoseSneerL;
  uniform float uNoseSneerR;
  uniform float uEyeSquintL;
  uniform float uEyeSquintR;
  uniform float uEyeBlinkL;
  uniform float uEyeBlinkR;
  uniform float uMouthSmile;
  uniform float uCheekSquintL;
  uniform float uCheekSquintR;
  uniform vec3 uSkinBaseColor;
  uniform vec3 uSssTintColor;
  uniform vec3 uHoloColor;
  uniform float uRenderMode; // 0.0 = Clean Baked RGB Skin, 1.0 = Blue Hologram, 2.0 = Translucent Wireframe
  uniform float uOpacity;
  uniform float uIsDarkTheme;
  uniform vec3 uLightDir1;
  uniform vec3 uLightDir2;
  uniform vec3 uLightDir3;

  varying vec2 vDepthUv;
  varying vec2 vCleanUv;
  varying vec4 vOverlayColor;
  varying vec3 vWorldNormal;
  varying vec3 vViewPos;
  varying float vDepthSample;
  varying float vRoiMask;
  varying float vCheekInflate;
  varying float vOrbitMask;
  varying float vNostrilMask;
  varying float vLipVolume;
  varying float vEdgeAlpha;
  varying vec4 vExprMasks;
  varying float vNasolabialMask;

  // Screen-space cotangent frame for artifact-free Sobel normal mapping & dynamic expression wrinkles
  mat3 cotangentFrame(vec3 N, vec3 p, vec2 uv) {
    vec3 dp1 = dFdx(p);
    vec3 dp2 = dFdy(p);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);
    vec3 dp2perp = cross(dp2, N);
    vec3 dp1perp = cross(N, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float invMax = inversesqrt(max(dot(T, T), dot(B, B)) + 1e-6);
    return mat3(T * invMax, B * invMax, N);
  }

  void main() {
    vec3 V = normalize(vViewPos);
    vec3 geomN = normalize(vWorldNormal);
    if (!gl_FrontFacing) geomN = -geomN;

    // Dynamic ARKit Micro-Wrinkle & Crease Normal Intensity:
    // Forehead horizontal lines, Glabella "11" frown lines, Crow's feet + Eyelid creases, Nasolabial folds & Bunny lines!
    float browRaise = clamp(uBrowInnerUp * 0.92 + 0.5 * (uBrowOuterUpL + uBrowOuterUpR) * 0.55, 0.0, 1.2);
    float browFrown = clamp(0.5 * (uBrowDownL + uBrowDownR), 0.0, 1.2);
    float sneerAmt = clamp(max(uNoseSneerL, uNoseSneerR), 0.0, 1.2);
    float squintAmt = clamp(max(uEyeSquintL, uEyeSquintR), 0.0, 1.0);
    float blinkAmt = clamp(max(uEyeBlinkL, uEyeBlinkR), 0.0, 1.0);
    float smileFoldAmt = clamp(uMouthSmile * 0.78 + 0.5 * (uCheekSquintL + uCheekSquintR) * 0.55, 0.0, 1.2);

    float foreheadW = vExprMasks.x;
    float glabellaW = vExprMasks.y;
    float noseWingW = vExprMasks.z;
    float eyelidCrowW = vExprMasks.w;
    float nasoW = vNasolabialMask;

    float wrinkleBoost = clamp(
      foreheadW * browRaise +
      glabellaW * browFrown +
      noseWingW * sneerAmt +
      eyelidCrowW * max(squintAmt, blinkAmt * 0.75) +
      nasoW * smileFoldAmt,
      0.0,
      1.35
    );

    // Sample procedural skin micro-pore / dermal normal map (adds subtle organic pore grain + wrinkle grit)
    vec3 microN = texture2D(uWrinkleNormalMap, vCleanUv * 9.5).rgb * 2.0 - 1.0;

    // Blend DepthV2 uNormalMap + dynamic procedural expression wrinkles + micro-pores into surface normal N
    vec3 N = geomN;
    vec2 dynPerturb = microN.xy * (0.075 + wrinkleBoost * 0.14) * vRoiMask;
    float furrowAo = 1.0;

    if (wrinkleBoost > 0.015) {
      // 1. Horizontal forehead expression furrows driven by browInnerUp / browOuterUp
      float fPhase = vCleanUv.y * 116.0 + sin((vCleanUv.x - 0.5) * 9.0) * 0.85;
      float fAmt = foreheadW * browRaise;
      dynPerturb.y += cos(fPhase) * 0.36 * fAmt;
      float fTrough = (0.5 - 0.5 * sin(fPhase)) * fAmt;

      // 2. Vertical glabella frown ("11") lines driven by browDownLeft/Right
      float gPhase = (vCleanUv.x - 0.5) * 142.0;
      float gAmt = glabellaW * browFrown;
      dynPerturb.x += cos(gPhase) * 0.40 * gAmt;
      float gTrough = (0.5 - 0.5 * sin(gPhase)) * gAmt;

      // 3. Diagonal nasal-bridge "bunny lines" driven by noseSneerLeft/Right
      float nPhase = (abs(vCleanUv.x - 0.5) * 0.85 + vCleanUv.y * 1.15) * 124.0;
      float nAmt = noseWingW * sneerAmt;
      dynPerturb += vec2(sign(vCleanUv.x - 0.5) * 0.24, 0.22) * cos(nPhase) * nAmt;
      float nTrough = (0.5 - 0.5 * sin(nPhase)) * nAmt;

      // 4. Crow's feet (lateral eye corners) & eyelid creases driven by eyeSquint / eyeBlink
      float cPhase = (abs(vCleanUv.x - 0.5) * 1.1 + (vCleanUv.y - 0.62) * 1.4) * 136.0;
      float lidCreasePhase = (vCleanUv.y - 0.63) * 150.0;
      float cAmt = eyelidCrowW * squintAmt;
      float bAmt = eyelidCrowW * blinkAmt;
      dynPerturb += vec2(sign(vCleanUv.x - 0.5) * 0.20, 0.26) * cos(cPhase) * cAmt;
      dynPerturb.y += cos(lidCreasePhase) * 0.28 * bAmt;
      float cTrough = (0.5 - 0.5 * sin(cPhase)) * cAmt + (0.5 - 0.5 * sin(lidCreasePhase)) * bAmt * 0.6;

      // 5. Curved nasolabial smile folds driven by mouthSmile & cheekSquint
      float nlPhase = (abs(vCleanUv.x - 0.5) * 1.35 + vCleanUv.y * 0.82) * 92.0;
      float nlAmt = nasoW * smileFoldAmt;
      dynPerturb += vec2(sign(vCleanUv.x - 0.5) * 0.30, 0.16) * cos(nlPhase) * nlAmt;
      float nlTrough = (0.5 - 0.5 * sin(nlPhase)) * nlAmt;

      furrowAo = 1.0 - clamp(
        fTrough * 0.14 + gTrough * 0.18 + nTrough * 0.11 + cTrough * 0.10 + nlTrough * 0.13,
        0.0,
        0.26
      );
    }

    vec3 mapN = uHasNormalMap > 0.5 ? (texture2D(uNormalMap, vDepthUv).rgb * 2.0 - 1.0) : vec3(0.0, 0.0, 1.0);
    float dynamicNormalStr = uNormalStrength * (1.0 + wrinkleBoost * 0.34) * mix(0.20, 1.0, vRoiMask);
    mapN.xy = mapN.xy * dynamicNormalStr + dynPerturb;
    mat3 tbn = cotangentFrame(geomN, -vViewPos, uHasNormalMap > 0.5 ? vDepthUv : vCleanUv);
    N = normalize(tbn * mapN);

    vec3 L1 = normalize(uLightDir1);
    vec3 L2 = normalize(uLightDir2);
    vec3 L3 = normalize(uLightDir3);

    float ndotl1 = dot(N, L1);
    float ndotl2 = dot(N, L2);
    float ndotv = clamp(dot(N, V), 0.0, 1.0);

    // Concave Ambient Occlusion: Depth Anything V2 + orbital cavities + realistic dark nostril recesses + dynamic furrows!
    float depthAo = mix(0.84, 1.02, smoothstep(0.16, 0.72, vDepthSample));
    float orbitAo = 1.0 - vOrbitMask * 0.09;
    float nostrilAo = mix(1.0, 0.24, clamp(vNostrilMask * 0.92, 0.0, 0.92));
    float ao = clamp(depthAo * orbitAo * nostrilAo * furrowAo, 0.18, 1.03);

    vec3 finalRgb;
    float outAlpha = uOpacity * vEdgeAlpha;

    if (uRenderMode < 0.5) {
      // === MODE 0 (DEFAULT): PERSISTENT CLEAN BAKED 512x512 UV FACE TEXTURE (ZERO HAND OCCLUSION!) ===
      vec2 cUv = clamp(vCleanUv, 0.002, 0.998);
      vec3 cleanC = texture2D(uCleanFaceTex, cUv).rgb;

      // Subtle 4-tap unsharp micro-detail keeps baked eyebrows, eyelashes, skin pores & lips crisp
      vec2 texStep = vec2(0.0019, 0.0019);
      vec3 cleanBlur = 0.25 * (
        texture2D(uCleanFaceTex, clamp(cUv + vec2(texStep.x, 0.0), 0.002, 0.998)).rgb +
        texture2D(uCleanFaceTex, clamp(cUv - vec2(texStep.x, 0.0), 0.002, 0.998)).rgb +
        texture2D(uCleanFaceTex, clamp(cUv + vec2(0.0, texStep.y), 0.002, 0.998)).rgb +
        texture2D(uCleanFaceTex, clamp(cUv - vec2(0.0, texStep.y), 0.002, 0.998)).rgb
      );
      vec3 cleanSharp = clamp(cleanC + (cleanC - cleanBlur) * (0.28 * vRoiMask), 0.0, 1.0);

      // Keep 96%+ of the face showing crisp clean baked skin; softly feather outer hairline/jawline border
      float innerEdge = smoothstep(0.01, 0.14, vRoiMask);
      vec3 albedo = mix(uSkinBaseColor, cleanSharp, uHasCleanFaceTex * innerEdge);

      // Subtle warm cavity tint inside recessed nostrils
      albedo = mix(albedo, albedo * vec3(0.55, 0.36, 0.34), vNostrilMask * 0.72);

      // Gate SSS and specular by luminance so dark eyebrows, lashes & nostrils NEVER wash out!
      float texLuma = dot(albedo, vec3(0.2126, 0.7152, 0.0722));
      float skinFeatureMask = smoothstep(0.05, 0.26, texLuma) * (1.0 - vNostrilMask * 0.85);

      // Subtle warm flush when actively puffing cheeks
      albedo = mix(albedo, albedo * vec3(1.03, 0.985, 0.975), clamp(vCheekInflate * 2.8, 0.0, 0.22) * skinFeatureMask);

      // Sculptural lighting with uNormalMap + subtle Subsurface Scattering
      float wrapDiff1 = clamp((ndotl1 + 0.45) / 1.45, 0.0, 1.0);
      float wrapDiff2 = clamp((ndotl2 + 0.40) / 1.40, 0.0, 1.0);
      float liveReliefShade = mix(0.75, 1.09, clamp(wrapDiff1 * 0.78 + wrapDiff2 * 0.22, 0.0, 1.0));
      float fallbackShade = mix(0.36, 0.30, uIsDarkTheme) + wrapDiff1 * 0.62 + wrapDiff2 * 0.18;
      float activeShade = mix(fallbackShade, liveReliefShade, uHasCleanFaceTex * innerEdge);

      float sssBand = pow(clamp(1.0 - abs(ndotl1 + 0.06), 0.0, 1.0), 2.5) * smoothstep(-0.40, 0.35, ndotl1);
      vec3 sssGlow = uSssTintColor * (sssBand * 0.08 + clamp(vCheekInflate * 0.20, 0.0, 0.04)) * skinFeatureMask;

      // Satin skin specular + subtle hydrated sheen on vermilion lip volume
      vec3 H1 = normalize(L1 + V);
      float ndoth1 = clamp(dot(N, H1), 0.0, 1.0);
      float specBroad = pow(ndoth1, 18.0) * 0.055;
      float lipSheen = pow(ndoth1, 42.0) * 0.11 * vLipVolume;
      float specTight = pow(ndoth1, 64.0) * (0.075 + clamp(vCheekInflate * 0.25, 0.0, 0.08));

      // Delicate studio rim light for crisp 0°-90° profile silhouette
      float fresnel = pow(1.0 - ndotv, 3.4);
      float rimMask = clamp(dot(N, L3) * 0.5 + 0.5, 0.0, 1.0);
      vec3 rimLight = mix(vec3(0.95, 0.88, 0.84), vec3(0.72, 0.88, 0.98), uIsDarkTheme * 0.30) * fresnel * rimMask * 0.11 * skinFeatureMask;

      vec3 litSkin = albedo * activeShade * ao
                   + sssGlow * ao
                   + vec3(1.0, 0.97, 0.94) * (specBroad + specTight + lipSheen) * skinFeatureMask * ao
                   + rimLight;

      finalRgb = litSkin;
    } else {
      // === MODE 1 / 2: OPTIONAL HOLOGRAPHIC MEDICAL BLUE / WIREFRAME GUIDE ===
      float wrapDiff1 = clamp((ndotl1 + 0.35) / 1.35, 0.0, 1.0);
      float wrapDiff2 = clamp((ndotl2 + 0.35) / 1.35, 0.0, 1.0);
      vec3 H1 = normalize(L1 + V);
      float spec = pow(clamp(dot(N, H1), 0.0, 1.0), 32.0) * 0.24;
      float fresnel = pow(1.0 - ndotv, 2.6);

      vec3 holoBase = mix(vec3(0.89, 0.93, 0.97), uHoloColor, uIsDarkTheme);
      vec3 holoRim = mix(vec3(0.08, 0.52, 0.78), vec3(0.22, 0.78, 0.98), uIsDarkTheme);
      finalRgb = holoBase * (0.34 + wrapDiff1 * 0.64 + wrapDiff2 * 0.24) * ao
               + holoRim * fresnel * 0.32
               + vec3(0.85, 0.95, 1.0) * spec;
      if (uRenderMode > 1.5) {
        outAlpha = 0.14 * vEdgeAlpha;
      }
    }

    // Preserve 100% of clinical BioFace3D overlays, hotspots & laser sweep cleanly over skin or hologram!
    if (vOverlayColor.a > 0.01) {
      float ovW = clamp(vOverlayColor.a, 0.0, 0.82);
      float shadeFactor = 0.62 + 0.38 * clamp(ndotl1 * 0.5 + 0.5, 0.0, 1.0);
      vec3 litOverlay = vOverlayColor.rgb * shadeFactor;
      finalRgb = mix(finalRgb, litOverlay, ovW);
    }

    // Highlight-only soft shoulder (preserves crisp eyebrows, nostrils, and natural skin contrast)
    finalRgb = finalRgb / (vec3(1.0) + max(finalRgb - vec3(0.80), vec3(0.0)) * 0.85);
    gl_FragColor = vec4(clamp(finalRgb, 0.0, 1.0), clamp(outAlpha, 0.0, 1.0));
    #include <colorspace_fragment>
  }
`;

const EAR_SKIN_VERTEX_SHADER = /* glsl */ `
  attribute float aEarAo;
  attribute float aEarThinness;

  varying vec3 vWorldNormal;
  varying vec3 vViewPos;
  varying float vEarAo;
  varying float vEarThinness;

  void main() {
    vEarAo = aEarAo;
    vEarThinness = aEarThinness;
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    vViewPos = -mvPos.xyz;
    vWorldNormal = normalize(normalMatrix * normal);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const EAR_SKIN_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uSkinBaseColor;
  uniform vec3 uSssTintColor;
  uniform vec3 uHoloColor;
  uniform float uRenderMode;
  uniform float uOpacity;
  uniform float uIsDarkTheme;
  uniform vec3 uLightDir1;
  uniform vec3 uLightDir2;
  uniform vec3 uLightDir3;

  varying vec3 vWorldNormal;
  varying vec3 vViewPos;
  varying float vEarAo;
  varying float vEarThinness;

  void main() {
    vec3 N = normalize(vWorldNormal);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(vViewPos);

    vec3 L1 = normalize(uLightDir1);
    vec3 L2 = normalize(uLightDir2);
    vec3 L3 = normalize(uLightDir3);

    float ndotl1 = dot(N, L1);
    float ndotl2 = dot(N, L2);
    float ndotv = clamp(dot(N, V), 0.0, 1.0);
    float ao = clamp(vEarAo, 0.42, 1.04);

    vec3 finalRgb;
    float outAlpha = uOpacity;

    if (uRenderMode < 0.5) {
      // Natural skin-matched pinna & slightly rosy cartilage/earlobe tint matching live webcam face skin!
      vec3 earAlbedo = mix(uSkinBaseColor * vec3(0.98, 0.95, 0.93), uSkinBaseColor * vec3(1.03, 0.94, 0.91), vEarThinness);

      float wrapDiff1 = clamp((ndotl1 + 0.46) / 1.46, 0.0, 1.0);
      float wrapDiff2 = clamp((ndotl2 + 0.42) / 1.42, 0.0, 1.0);

      // Subtle translucent reddish SSS along thin helix rim & earlobe
      float backLight = clamp(dot(-L1, V) * 0.5 + 0.5, 0.0, 1.0);
      float sssTerm = pow(clamp(1.0 - abs(ndotl1), 0.0, 1.0), 2.3) * 0.12
                    + vEarThinness * (0.07 + backLight * 0.07);
      vec3 sssGlow = uSssTintColor * sssTerm;

      vec3 H1 = normalize(L1 + V);
      float spec = pow(clamp(dot(N, H1), 0.0, 1.0), 24.0) * 0.09;
      float fresnel = pow(1.0 - ndotv, 3.0);
      vec3 rim = vec3(0.95, 0.87, 0.82) * fresnel * 0.10;

      // Match face shader brightness curve seamlessly so ear-to-cheek seam is invisible!
      float earShade = mix(0.62, 1.06, clamp(wrapDiff1 * 0.74 + wrapDiff2 * 0.26, 0.0, 1.0));
      finalRgb = earAlbedo * earShade * ao
               + sssGlow * ao
               + vec3(1.0, 0.96, 0.92) * spec * ao
               + rim;
    } else {
      float wrapDiff1 = clamp((ndotl1 + 0.35) / 1.35, 0.0, 1.0);
      float wrapDiff2 = clamp((ndotl2 + 0.35) / 1.35, 0.0, 1.0);
      vec3 H1 = normalize(L1 + V);
      float spec = pow(clamp(dot(N, H1), 0.0, 1.0), 28.0) * 0.22;
      float fresnel = pow(1.0 - ndotv, 2.5);
      vec3 holoBase = mix(vec3(0.86, 0.90, 0.95), uHoloColor * 1.08, uIsDarkTheme);
      vec3 holoRim = mix(vec3(0.08, 0.52, 0.78), vec3(0.22, 0.78, 0.98), uIsDarkTheme);
      finalRgb = holoBase * (0.34 + wrapDiff1 * 0.62 + wrapDiff2 * 0.22) * ao
               + holoRim * fresnel * 0.30
               + vec3(0.85, 0.95, 1.0) * spec;
      if (uRenderMode > 1.5) outAlpha = 0.22;
    }

    // Highlight-only soft shoulder matching FACE_SKIN_FRAGMENT_SHADER
    finalRgb = finalRgb / (vec3(1.0) + max(finalRgb - vec3(0.80), vec3(0.0)) * 0.85);
    gl_FragColor = vec4(clamp(finalRgb, 0.0, 1.0), clamp(outAlpha, 0.0, 1.0));
    #include <colorspace_fragment>
  }
`;

export function createFaceSkinShaderMaterial(
  placeholders: FaceShaderPlaceholders,
  isDark: boolean
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    vertexShader: FACE_SKIN_VERTEX_SHADER,
    fragmentShader: FACE_SKIN_FRAGMENT_SHADER,
    side: THREE.DoubleSide,
    transparent: true,
    depthWrite: true,
    uniforms: {
      uHeadBasis: { value: new THREE.Matrix3().identity() },
      uHasCanonNormal: { value: 0.0 },
      uCleanFaceTex: { value: placeholders.skinTex },
      uHasCleanFaceTex: { value: 0.0 },
      uDepthMap: { value: placeholders.depthTex },
      uHasDepthMap: { value: 0.0 },
      uNormalMap: { value: placeholders.normalTex },
      uHasNormalMap: { value: 0.0 },
      uWrinkleNormalMap: { value: placeholders.wrinkleNormalTex },
      uDepthStrength: { value: 0.16 },
      uNormalStrength: { value: 0.68 },
      uCheekPuff: { value: 0.0 },
      uCheekSquintL: { value: 0.0 },
      uCheekSquintR: { value: 0.0 },
      uMouthPucker: { value: 0.0 },
      uMouthFunnel: { value: 0.0 },
      uMouthSmile: { value: 0.0 },
      uMouthFrown: { value: 0.0 },
      uMouthRollUpper: { value: 0.0 },
      uMouthRollLower: { value: 0.0 },
      uMouthStretch: { value: 0.0 },
      uBrowInnerUp: { value: 0.0 },
      uBrowDownL: { value: 0.0 },
      uBrowDownR: { value: 0.0 },
      uBrowOuterUpL: { value: 0.0 },
      uBrowOuterUpR: { value: 0.0 },
      uNoseSneerL: { value: 0.0 },
      uNoseSneerR: { value: 0.0 },
      uEyeSquintL: { value: 0.0 },
      uEyeSquintR: { value: 0.0 },
      uEyeBlinkL: { value: 0.0 },
      uEyeBlinkR: { value: 0.0 },
      uJawOpen: { value: 0.0 },
      uSkinBaseColor: { value: new THREE.Color(0.82, 0.65, 0.55) },
      uSssTintColor: { value: new THREE.Color(0.86, 0.28, 0.18) },
      uHoloColor: { value: new THREE.Color('#0f5476') },
      uRenderMode: { value: 0.0 }, // 0 = Real RGB Skin (Live Webcam UV Projection) + Depth Relief
      uOpacity: { value: 0.98 },
      uIsDarkTheme: { value: isDark ? 1.0 : 0.0 },
      uLightDir1: { value: new THREE.Vector3(0.42, 0.54, 0.85).normalize() },
      uLightDir2: { value: new THREE.Vector3(-0.62, -0.18, 0.68).normalize() },
      uLightDir3: { value: new THREE.Vector3(0.0, 0.45, -0.88).normalize() },
    },
  });
}

export function createEarSkinShaderMaterial(isDark: boolean): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    vertexShader: EAR_SKIN_VERTEX_SHADER,
    fragmentShader: EAR_SKIN_FRAGMENT_SHADER,
    side: THREE.DoubleSide,
    transparent: true,
    depthWrite: true,
    uniforms: {
      uSkinBaseColor: { value: new THREE.Color(0.82, 0.65, 0.55) },
      uSssTintColor: { value: new THREE.Color(0.88, 0.26, 0.18) },
      uHoloColor: { value: new THREE.Color('#135f84') },
      uRenderMode: { value: 0.0 },
      uOpacity: { value: 0.98 },
      uIsDarkTheme: { value: isDark ? 1.0 : 0.0 },
      uLightDir1: { value: new THREE.Vector3(0.42, 0.54, 0.85).normalize() },
      uLightDir2: { value: new THREE.Vector3(-0.62, -0.18, 0.68).normalize() },
      uLightDir3: { value: new THREE.Vector3(0.0, 0.45, -0.88).normalize() },
    },
  });
}

// Anatomical skin-zone landmarks (forehead, malar cheeks, nasal bridge) for true user skin RGB tone
const SKIN_SAMPLE_LANDMARKS = [151, 9, 50, 101, 118, 205, 280, 330, 347, 425, 4, 195];

/**
 * Draw current frontal webcam frame into a reusable 512x512 skin canvas AND extract the user's
 * real median RGB skin color [r, g, b] in [0..1] for seamless face-edge feathering & ear shading.
 */
export function updateLiveSkinCanvasAndSampleTone(
  video: HTMLVideoElement,
  landmarks: Point3D[],
  skinCanvas: HTMLCanvasElement,
  outSkinRgb: [number, number, number]
): boolean {
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  if (vw < 64 || vh < 64 || video.readyState < 2 || landmarks.length < 468) return false;

  const cw = skinCanvas.width;
  const ch = skinCanvas.height;
  const ctx = skinCanvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return false;

  ctx.drawImage(video, 0, 0, cw, ch);

  // Sample 12 facial skin anchors (forehead, cheeks, nose bridge) to compute median RGB skin color
  const rs: number[] = [];
  const gs: number[] = [];
  const bs: number[] = [];

  for (let i = 0; i < SKIN_SAMPLE_LANDMARKS.length; i++) {
    const pt = landmarks[SKIN_SAMPLE_LANDMARKS[i]];
    if (!pt) continue;
    const px = Math.max(2, Math.min(cw - 3, Math.round(pt.x * cw)));
    const py = Math.max(2, Math.min(ch - 3, Math.round(pt.y * ch)));
    try {
      const data = ctx.getImageData(px - 1, py - 1, 3, 3).data;
      let rSum = 0;
      let gSum = 0;
      let bSum = 0;
      for (let k = 0; k < 36; k += 4) {
        rSum += data[k];
        gSum += data[k + 1];
        bSum += data[k + 2];
      }
      const rAvg = rSum / 9;
      const gAvg = gSum / 9;
      const bAvg = bSum / 9;
      // Ignore extreme dark shadows or specular blowouts
      const lum = 0.299 * rAvg + 0.587 * gAvg + 0.114 * bAvg;
      if (lum >= 38 && lum <= 242) {
        rs.push(rAvg / 255);
        gs.push(gAvg / 255);
        bs.push(bAvg / 255);
      }
    } catch {
      return false;
    }
  }

  if (rs.length >= 3) {
    rs.sort((a, b) => a - b);
    gs.sort((a, b) => a - b);
    bs.sort((a, b) => a - b);
    const mid = Math.floor(rs.length / 2);
    // Gentle temporal EMA so skin tone doesn't flicker with webcam auto-exposure
    outSkinRgb[0] = outSkinRgb[0] * 0.78 + rs[mid] * 0.22;
    outSkinRgb[1] = outSkinRgb[1] * 0.78 + gs[mid] * 0.22;
    outSkinRgb[2] = outSkinRgb[2] * 0.78 + bs[mid] * 0.22;
  }

  return true;
}
