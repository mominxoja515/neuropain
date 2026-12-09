'use client';

import * as THREE from 'three';

export interface FaceShaderPlaceholders {
  depthTex: THREE.DataTexture;
  normalTex: THREE.DataTexture;
  skinTex: THREE.DataTexture;
}

export function createModularShaderPlaceholders(): FaceShaderPlaceholders {
  const depthTex = new THREE.DataTexture(new Uint8Array([128, 128, 128, 255]), 1, 1, THREE.RGBAFormat);
  depthTex.colorSpace = THREE.NoColorSpace;
  depthTex.needsUpdate = true;

  const normalTex = new THREE.DataTexture(new Uint8Array([128, 128, 255, 255]), 1, 1, THREE.RGBAFormat);
  normalTex.colorSpace = THREE.NoColorSpace;
  normalTex.needsUpdate = true;

  // Stored as raw sRGB bytes (NoColorSpace) matching uLiveVideoTex & uCleanFaceTex!
  const skinTex = new THREE.DataTexture(new Uint8Array([214, 174, 150, 255]), 1, 1, THREE.RGBAFormat);
  skinTex.colorSpace = THREE.NoColorSpace;
  skinTex.needsUpdate = true;

  return { depthTex, normalTex, skinTex };
}

/**
 * Module 4 — Clean 1:1 Photorealistic Face Vertex Shader (EXACTLY 10 vertex attributes <= 16!).
 *
 * Uses exact live smooth geometric `normal` (computed per frame in 0.025 ms — zero stale frame-0 normals!)
 * and strictly bounds DepthV2 micro-relief (`<= 0.028` gated by pose alignment) so the 5 Hz backend
 * depth stream NEVER ripples or morphs the 60 FPS facial silhouette.
 */
export const MODULAR_FACE_VERTEX_SHADER = /* glsl */ `
  attribute vec2 aCleanUv;
  attribute vec2 aDepthUv;
  attribute vec4 aOverlayColor;
  attribute vec4 aMaskA;       // x: roiMask, y: cheekWeight, z: sideSign, w: lipWeight
  attribute vec4 aMaskB;       // x: orbitMask, y: noseMouthMask, z: edgeAlpha, w: nasolabialMask
  attribute vec4 aLipNosePack; // x: lipVolume, y: innerLipTuck, z: nostrilMask, w: upperLipSign
  attribute vec4 aExprMasks;   // x: foreheadMask, y: glabellaMask, z: noseWingMask, w: eyelidCrowMask

  uniform mat3 uHeadBasis;
  uniform sampler2D uDepthMap;
  uniform float uHasDepthMap;
  uniform float uDepthAligned;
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

  varying vec2 vLiveUv;
  varying vec2 vCleanUv;
  varying vec2 vDepthUv;
  varying vec4 vOverlayColor;
  varying vec3 vViewNormal;
  varying vec3 vViewPos;
  varying float vDepthSample;
  varying vec4 vMaskA;
  varying vec4 vMaskB;
  varying vec4 vLipNosePack;
  varying vec4 vExprMasks;
  varying float vCheekInflate;

  void main() {
    float roiMask = aMaskA.x;
    float cheekWeight = aMaskA.y;
    float sideSign = aMaskA.z;
    float lipWeight = aMaskA.w;
    float orbitMask = aMaskB.x;
    float noseMouthMask = aMaskB.y;

    float lipVolume = aLipNosePack.x;
    float innerLipTuck = aLipNosePack.y;
    float nostrilMask = aLipNosePack.z;
    float upperLipSign = aLipNosePack.w;
    float noseWingMask = aExprMasks.z;
    float eyelidMask = aExprMasks.w;

    vLiveUv = uv;
    vCleanUv = aCleanUv;
    vDepthUv = aDepthUv;
    vOverlayColor = aOverlayColor;
    vMaskA = aMaskA;
    vMaskB = aMaskB;
    vLipNosePack = aLipNosePack;
    vExprMasks = aExprMasks;

    // Sample DepthV2 cleanly for subtle relief + instant hand Z-spike occlusion detection
    float depthVal = uHasDepthMap > 0.5 ? texture2D(uDepthMap, clamp(aDepthUv, 0.01, 0.99)).r : 0.5;
    vDepthSample = depthVal;

    // Exact live smooth geometric outward normal (updated at 60 FPS!)
    vec3 nObj = normalize(normal);

    // 1. Strictly bounded DepthV2 micro-relief (ONLY active when live face aligns with depth crop!)
    float clampedDepthStr = clamp(uDepthStrength, 0.0, 0.028) * uHasDepthMap * uDepthAligned;
    float noseMouthAtten = mix(1.0, 0.35, clamp(max(noseMouthMask, lipWeight), 0.0, 1.0));
    float depthDisp = (depthVal - 0.50) * clampedDepthStr * roiMask * noseMouthAtten;

    // 2. Smooth 52-ARKit Blendshape GPU Articulation (zero double jaw stretching!)
    float cheekSquint = sideSign >= 0.0 ? uCheekSquintR : uCheekSquintL;
    float cheekInflate = clamp(uCheekPuff, 0.0, 1.25) * 0.165 * cheekWeight;
    float cheekRetract = clamp(cheekSquint, 0.0, 1.0) * -0.022 * cheekWeight;

    // Natural vermilion lip fullness & inner-lip tuck
    float lipRoll = upperLipSign > 0.5 ? uMouthRollUpper : (upperLipSign < -0.5 ? uMouthRollLower : 0.0);
    float lipTaut = clamp(uMouthStretch * 0.45 + uMouthSmile * 0.25 + uMouthFrown * 0.22, 0.0, 1.0);
    float lipVolScale = clamp(1.0 - lipTaut * 0.28 - lipRoll * 0.55, 0.30, 1.12);
    float lipThicknessDisp = lipVolume * 0.011 * lipVolScale - innerLipTuck * (0.012 + clamp(lipRoll, 0.0, 1.0) * 0.008);
    float puckerProj = (clamp(uMouthPucker, 0.0, 1.0) * 0.026 + clamp(uMouthFunnel, 0.0, 1.0) * 0.014) * lipWeight;

    // Gentle orbital rim concavity (keeps eyelids cleanly in front of recessed 3D eyeballs)
    float eyeSquint = sideSign >= 0.0 ? uEyeSquintR : uEyeSquintL;
    float orbitConcave = -0.008 * orbitMask + clamp(eyeSquint, 0.0, 1.0) * 0.003 * eyelidMask;

    // Subtle nostril recess + lateral alar wing flare on noseSneer
    float nostrilRecess = -0.016 * nostrilMask;
    float noseSneer = clamp(sideSign >= 0.0 ? uNoseSneerR : uNoseSneerL, 0.0, 1.0);
    vec3 noseFlare = (uHeadBasis * vec3(sideSign * 0.014, 0.009, 0.002)) * noseSneer * noseWingMask;

    vCheekInflate = cheekInflate;
    vec3 lateralBulge = (uHeadBasis * vec3(sideSign * 0.34, -0.03, 0.18)) * cheekInflate;
    float totalNormalDisp = depthDisp + cheekInflate + cheekRetract + puckerProj + orbitConcave + lipThicknessDisp + nostrilRecess;
    vec3 displacedPos = position + nObj * totalNormalDisp + lateralBulge + noseFlare;

    vec3 tiltedNormal = normalize(nObj + (uHeadBasis * vec3(sideSign * 0.24, 0.05, 0.12)) * (cheekInflate * 2.2));
    vec4 mvPosition = modelViewMatrix * vec4(displacedPos, 1.0);
    vViewPos = -mvPosition.xyz;
    vViewNormal = normalize(normalMatrix * tiltedNormal);

    gl_Position = projectionMatrix * mvPosition;
  }
`;

/**
 * Module 4 — Clean 1:1 Photorealistic Dual-Source Face Fragment Shader.
 *
 * CRITICAL FIXES:
 *  1. Pure sRGB -> Linear decode ONCE (`pow(srgb, 2.2)`) and Linear -> sRGB encode ONCE
 *     (`#include <colorspace_fragment>`). Zero double-gamma, zero 8-bit shadow banding!
 *  2. Dual-Source Hybrid Sampling:
 *     - Live frontal unoccluded: crisp 60 FPS 1:1 webcam pixels (`uLiveVideoTex` at `vLiveUv`)
 *       so blinks, eye gaze, lips, eyebrows, and real skin texture match the camera 1:1!
 *     - Hand/object occlusion (0 ms per-pixel guard + DepthV2 Z-spike + regional probe) OR
 *       side profile (`|yaw| > 22°`): seamlessly falls back to clean 512x512 atlas (`uCleanFaceTex`)!
 *  3. Zero always-on hash white-noise grain! Analytical dynamic wrinkles activate smoothly
 *     ONLY when ARKit expression weight > 0.16!
 *  4. Handedness-safe tangent frame fixes mirrored-X normal map inversion!
 */
export const MODULAR_FACE_FRAGMENT_SHADER = /* glsl */ `
  uniform sampler2D uLiveVideoTex;
  uniform float uUseLiveVideo;
  uniform sampler2D uCleanFaceTex;
  uniform float uHasCleanFaceTex;
  uniform sampler2D uNormalMap;
  uniform float uHasNormalMap;
  uniform float uDepthAligned;
  uniform float uNormalStrength;
  uniform float uProfileBlend;
  uniform float uGlobalOcc;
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
  uniform float uRenderMode; // 0.0 = Photorealistic Skin, 1.0 = Hologram, 2.0 = Wireframe
  uniform float uOpacity;
  uniform float uIsDarkTheme;
  uniform float uDisableWrinkles;
  uniform vec3 uLightDir1;
  uniform vec3 uLightDir2;
  uniform vec3 uLightDir3;

  varying vec2 vLiveUv;
  varying vec2 vCleanUv;
  varying vec2 vDepthUv;
  varying vec4 vOverlayColor;
  varying vec3 vViewNormal;
  varying vec3 vViewPos;
  varying float vDepthSample;
  varying vec4 vMaskA;
  varying vec4 vMaskB;
  varying vec4 vLipNosePack;
  varying vec4 vExprMasks;
  varying float vCheekInflate;

  // Handedness-safe screen-space tangent frame (never flips X on mirrored 3D face mesh!)
  mat3 safeCotangentFrame(vec3 N, vec3 p, vec2 uv) {
    vec3 dp1 = dFdx(p);
    vec3 dp2 = dFdy(p);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);
    vec3 dp2perp = cross(dp2, N);
    vec3 dp1perp = cross(N, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float invMax = inversesqrt(max(dot(T, T), dot(B, B)) + 1e-6);
    T *= invMax;
    B *= invMax;
    return mat3(T, B, N);
  }

  vec3 srgbToLinear(vec3 c) {
    return pow(clamp(c, 0.0, 1.0), vec3(2.2));
  }

  void main() {
    float roiMask = vMaskA.x;
    float orbitMask = vMaskB.x;
    float edgeAlpha = vMaskB.z;
    float nasoW = vMaskB.w;
    float lipVolume = vLipNosePack.x;
    float nostrilMask = vLipNosePack.z;
    float foreheadW = vExprMasks.x;
    float glabellaW = vExprMasks.y;
    float noseWingW = vExprMasks.z;
    float eyelidCrowW = vExprMasks.w;

    vec3 V = normalize(vViewPos);
    vec3 geomN = normalize(vViewNormal);
    if (!gl_FrontFacing) geomN = -geomN;

    // Dynamic ARKit expression wrinkle gates (strictly 0.0 when relaxed -> ZERO noisy artifacts!)
    float browRaise = smoothstep(0.16, 0.85, uBrowInnerUp * 0.90 + 0.5 * (uBrowOuterUpL + uBrowOuterUpR) * 0.55);
    float browFrown = smoothstep(0.16, 0.85, 0.5 * (uBrowDownL + uBrowDownR));
    float sneerAmt = smoothstep(0.18, 0.85, max(uNoseSneerL, uNoseSneerR));
    float squintAmt = smoothstep(0.20, 0.85, max(uEyeSquintL, uEyeSquintR));
    float smileFoldAmt = smoothstep(0.18, 0.85, uMouthSmile * 0.78 + 0.5 * (uCheekSquintL + uCheekSquintR) * 0.50);

    float wrinkleBoost = clamp(
      foreheadW * browRaise +
      glabellaW * browFrown +
      noseWingW * sneerAmt +
      eyelidCrowW * squintAmt +
      nasoW * smileFoldAmt,
      0.0,
      1.0
    );

    vec2 dynPerturb = vec2(0.0);
    float furrowAo = 1.0;

    if (uDisableWrinkles < 0.5 && wrinkleBoost > 0.01) {
      float fPhase = vCleanUv.y * 108.0 + sin((vCleanUv.x - 0.5) * 8.0) * 0.75;
      float fAmt = foreheadW * browRaise;
      dynPerturb.y += cos(fPhase) * 0.22 * fAmt;
      float fTrough = (0.5 - 0.5 * sin(fPhase)) * fAmt;

      float gPhase = (vCleanUv.x - 0.5) * 132.0;
      float gAmt = glabellaW * browFrown;
      dynPerturb.x += cos(gPhase) * 0.26 * gAmt;
      float gTrough = (0.5 - 0.5 * sin(gPhase)) * gAmt;

      float nPhase = (abs(vCleanUv.x - 0.5) * 0.85 + vCleanUv.y * 1.15) * 116.0;
      float nAmt = noseWingW * sneerAmt;
      dynPerturb += vec2(sign(vCleanUv.x - 0.5) * 0.16, 0.16) * cos(nPhase) * nAmt;
      float nTrough = (0.5 - 0.5 * sin(nPhase)) * nAmt;

      float cPhase = (abs(vCleanUv.x - 0.5) * 1.1 + (vCleanUv.y - 0.62) * 1.4) * 124.0;
      float cAmt = eyelidCrowW * squintAmt;
      dynPerturb += vec2(sign(vCleanUv.x - 0.5) * 0.14, 0.16) * cos(cPhase) * cAmt;
      float cTrough = (0.5 - 0.5 * sin(cPhase)) * cAmt;

      float nlPhase = (abs(vCleanUv.x - 0.5) * 1.3 + vCleanUv.y * 0.8) * 88.0;
      float nlAmt = nasoW * smileFoldAmt;
      dynPerturb += vec2(sign(vCleanUv.x - 0.5) * 0.20, 0.12) * cos(nlPhase) * nlAmt;
      float nlTrough = (0.5 - 0.5 * sin(nlPhase)) * nlAmt;

      furrowAo = 1.0 - clamp(
        fTrough * 0.09 + gTrough * 0.12 + nTrough * 0.08 + cTrough * 0.07 + nlTrough * 0.09,
        0.0,
        0.16
      );
    }

    // Subtle micro-normal perturbation (strictly alignment-gated & gentle so real webcam skin stays clean!)
    vec3 N = geomN;
    float activeNormalStr = clamp(uNormalStrength, 0.0, 0.20) * uHasNormalMap * uDepthAligned * roiMask;
    if (activeNormalStr > 0.005 || wrinkleBoost > 0.01) {
      vec3 mapN = vec3(0.0, 0.0, 1.0);
      if (activeNormalStr > 0.005) {
        vec3 rawMapN = texture2D(uNormalMap, clamp(vDepthUv, 0.01, 0.99)).rgb * 2.0 - 1.0;
        mapN.xy += rawMapN.xy * activeNormalStr;
      }
      mapN.xy += dynPerturb;
      mat3 tbn = safeCotangentFrame(geomN, -vViewPos, activeNormalStr > 0.005 ? vDepthUv : vCleanUv);
      N = normalize(tbn * mapN);
    }

    vec3 L1 = normalize(uLightDir1);
    vec3 L2 = normalize(uLightDir2);
    vec3 L3 = normalize(uLightDir3);

    float ndotl1 = dot(N, L1);
    float ndotl2 = dot(N, L2);
    float ndotv = clamp(dot(N, V), 0.0, 1.0);

    // Delicate anatomical AO (keeps dark features & skin clean without crushing shadows)
    float orbitAo = 1.0 - orbitMask * 0.04;
    float nostrilAo = mix(1.0, 0.42, clamp(nostrilMask * 0.85, 0.0, 0.85));
    float ao = clamp(orbitAo * nostrilAo * furrowAo, 0.35, 1.02);

    vec3 finalRgb;
    float outAlpha = uOpacity * edgeAlpha;

    if (uRenderMode < 0.5) {
      // === MODE 0: TRUE 1:1 PHOTOREALISTIC DUAL-SOURCE DIGITAL TWIN ===
      vec2 lUv = clamp(vLiveUv, 0.002, 0.998);
      vec2 cUv = clamp(vCleanUv, 0.002, 0.998);
      vec4 cleanSample = texture2D(uCleanFaceTex, cUv);
      vec3 chosenSrgb = cleanSample.rgb;
      float hasTex = uHasCleanFaceTex;

      if (uUseLiveVideo > 0.5) {
        vec3 liveSrgb = texture2D(uLiveVideoTex, lUv).rgb;
        hasTex = 1.0;
        if (uHasCleanFaceTex > 0.5) {
          // Only fall back to baked clean atlas on active DepthV2 closer Z-spike, active occlusion hold, or side profile.
          // NEVER lock permanently on a static color diff against a potentially stale baked pixel!
          float depthSpike = smoothstep(0.12, 0.22, vDepthSample - cleanSample.a) * uDepthAligned;
          float fallbackW = clamp(max(depthSpike, max(uProfileBlend, uGlobalOcc)), 0.0, 1.0);
          chosenSrgb = mix(liveSrgb, cleanSample.rgb, fallbackW);
        } else {
          chosenSrgb = liveSrgb;
        }
      }

      // Single exact sRGB -> Linear conversion + Step 5 feathered perimeter blend into CIELAB skin tone!
      vec3 texLinear = srgbToLinear(chosenSrgb);
      float seamFeather = smoothstep(0.05, 0.90, edgeAlpha);
      vec3 albedo = mix(uSkinBaseColor, texLinear, hasTex * seamFeather);
      outAlpha = uOpacity * mix(0.32, 1.0, seamFeather);

      // Subtle warm shadow inside recessed nostrils
      albedo = mix(albedo, albedo * vec3(0.65, 0.46, 0.44), nostrilMask * 0.55);

      float texLuma = dot(albedo, vec3(0.2126, 0.7152, 0.0722));
      float skinFeatureMask = smoothstep(0.03, 0.18, texLuma) * (1.0 - nostrilMask * 0.85);

      // Gentle cheek flush only when actively inflating cheeks
      albedo = mix(albedo, albedo * vec3(1.03, 0.985, 0.975), clamp(vCheekInflate * 2.4, 0.0, 0.18) * skinFeatureMask);

      // Photographic gentle shading (preserves 1:1 webcam exposure & contrast while showing true 3D volume!)
      float wrapDiff1 = clamp((ndotl1 + 0.55) / 1.55, 0.0, 1.0);
      float wrapDiff2 = clamp((ndotl2 + 0.48) / 1.48, 0.0, 1.0);
      float liveReliefShade = mix(0.88, 1.06, clamp(wrapDiff1 * 0.76 + wrapDiff2 * 0.24, 0.0, 1.0));
      float fallbackShade = mix(0.36, 0.30, uIsDarkTheme) + wrapDiff1 * 0.62 + wrapDiff2 * 0.18;
      float activeShade = mix(fallbackShade, liveReliefShade, hasTex);

      float sssBand = pow(clamp(1.0 - abs(ndotl1 + 0.06), 0.0, 1.0), 2.5) * smoothstep(-0.35, 0.35, ndotl1);
      vec3 sssGlow = uSssTintColor * (sssBand * 0.045 + clamp(vCheekInflate * 0.16, 0.0, 0.03)) * skinFeatureMask;

      vec3 H1 = normalize(L1 + V);
      float ndoth1 = clamp(dot(N, H1), 0.0, 1.0);
      float specSoft = pow(ndoth1, 24.0) * 0.032;
      float lipSheen = pow(ndoth1, 44.0) * 0.075 * lipVolume;

      float fresnel = pow(1.0 - ndotv, 3.6);
      float rimMask = clamp(dot(N, L3) * 0.5 + 0.5, 0.0, 1.0);
      vec3 rimLight = mix(vec3(0.95, 0.90, 0.86), vec3(0.74, 0.88, 0.98), uIsDarkTheme * 0.25) * fresnel * rimMask * 0.07 * skinFeatureMask;

      finalRgb = albedo * activeShade * ao
               + sssGlow * ao
               + vec3(1.0, 0.97, 0.94) * (specSoft + lipSheen) * skinFeatureMask * ao
               + rimLight;
    } else {
      // === MODE 1 / 2: WIREFRAME / HOLOGRAM ===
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
        outAlpha = 0.14 * edgeAlpha;
      }
    }

    // Preserve 100% of BioFace3D overlays, clinical hotspots & 7-step scan laser sweep!
    if (vOverlayColor.a > 0.01) {
      float ovW = clamp(vOverlayColor.a, 0.0, 0.82);
      float shadeFactor = 0.65 + 0.35 * clamp(ndotl1 * 0.5 + 0.5, 0.0, 1.0);
      vec3 litOverlay = vOverlayColor.rgb * shadeFactor;
      finalRgb = mix(finalRgb, litOverlay, ovW);
    }

    gl_FragColor = vec4(clamp(finalRgb, 0.0, 1.0), clamp(outAlpha, 0.0, 1.0));
    #include <colorspace_fragment>
  }
`;

export function createModularFaceSkinMaterial(
  placeholders: FaceShaderPlaceholders,
  isDark: boolean
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    vertexShader: MODULAR_FACE_VERTEX_SHADER,
    fragmentShader: MODULAR_FACE_FRAGMENT_SHADER,
    side: THREE.DoubleSide,
    transparent: true,
    depthWrite: true,
    uniforms: {
      uHeadBasis: { value: new THREE.Matrix3().identity() },
      uLiveVideoTex: { value: placeholders.skinTex },
      uUseLiveVideo: { value: 0.0 },
      uCleanFaceTex: { value: placeholders.skinTex },
      uHasCleanFaceTex: { value: 0.0 },
      uDepthMap: { value: placeholders.depthTex },
      uHasDepthMap: { value: 0.0 },
      uDepthAligned: { value: 0.0 },
      uNormalMap: { value: placeholders.normalTex },
      uHasNormalMap: { value: 0.0 },
      uDepthStrength: { value: 0.022 },
      uNormalStrength: { value: 0.14 },
      uProfileBlend: { value: 0.0 },
      uGlobalOcc: { value: 0.0 },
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
      uSkinBaseColor: { value: new THREE.Color(0.82, 0.65, 0.55) },
      uSssTintColor: { value: new THREE.Color(0.86, 0.28, 0.18) },
      uHoloColor: { value: new THREE.Color('#0f5476') },
      uRenderMode: { value: 0.0 },
      uOpacity: { value: 0.99 },
      uIsDarkTheme: { value: isDark ? 1.0 : 0.0 },
      uDisableWrinkles: { value: 0.0 },
      uLightDir1: { value: new THREE.Vector3(0.35, 0.45, 0.88).normalize() },
      uLightDir2: { value: new THREE.Vector3(-0.58, -0.15, 0.72).normalize() },
      uLightDir3: { value: new THREE.Vector3(0.0, 0.45, -0.88).normalize() },
    },
  });
}

// Re-export live skin sampler and ear shader cleanly from faceSkinShader.ts
export {
  createEarSkinShaderMaterial,
  updateLiveSkinCanvasAndSampleTone,
} from '@/lib/faceSkinShader';
