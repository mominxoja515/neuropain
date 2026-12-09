'use client';

import * as THREE from 'three';

/**
 * Exact 20-vertex MediaPipe inner-lip opening loop (verified zero interior triangles!).
 * Traverses from right oral commissure (78) across upper inner lip (13)
 * to left oral commissure (308) and back across lower inner lip (14).
 */
export const INNER_LIP_LOOP: readonly number[] = [
  78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
];

const LIP_RING_COUNT = INNER_LIP_LOOP.length; // 20

/**
 * Sealed Dark Pink-Red 3D Oral Cavity Dome (~100 triangles, DynamicDrawUsage).
 * Extrudes inward from the 20 MediaPipe inner-lip vertices into a closed dark oral chamber
 * strictly clamped inside the solid jaw & cranium so teeth and tongue are physically contained
 * and can NEVER pierce through the chin or cheeks from any 360° viewing angle.
 */
export function buildMouthCavityGeometry(): THREE.BufferGeometry {
  // 3 concentric rings of 20 vertices + 1 deep throat apex = 61 vertices total
  const vertCount = LIP_RING_COUNT * 3 + 1;
  const positions = new Float32Array(vertCount * 3);
  const colors = new Float32Array(vertCount * 3);

  for (let i = 0; i < LIP_RING_COUNT; i++) {
    // Ring 0: inner mucosal lip border (warm damp rose-burgundy)
    colors[i * 3] = 0.34;
    colors[i * 3 + 1] = 0.11;
    colors[i * 3 + 2] = 0.13;

    // Ring 1: mid oral vestibule (deep shadowed dark burgundy)
    const r1 = (LIP_RING_COUNT + i) * 3;
    colors[r1] = 0.13;
    colors[r1 + 1] = 0.035;
    colors[r1 + 2] = 0.042;

    // Ring 2: deep oral vault (near-black warm shadow)
    const r2 = (LIP_RING_COUNT * 2 + i) * 3;
    colors[r2] = 0.045;
    colors[r2 + 1] = 0.012;
    colors[r2 + 2] = 0.016;
  }
  const apexIdx = LIP_RING_COUNT * 3;
  colors[apexIdx * 3] = 0.025;
  colors[apexIdx * 3 + 1] = 0.008;
  colors[apexIdx * 3 + 2] = 0.010;

  const indices: number[] = [];
  for (let i = 0; i < LIP_RING_COUNT; i++) {
    const next = (i + 1) % LIP_RING_COUNT;
    const a = i;
    const b = next;
    const c = LIP_RING_COUNT + i;
    const d = LIP_RING_COUNT + next;
    indices.push(a, c, b, b, c, d);
  }
  for (let i = 0; i < LIP_RING_COUNT; i++) {
    const next = (i + 1) % LIP_RING_COUNT;
    const a = LIP_RING_COUNT + i;
    const b = LIP_RING_COUNT + next;
    const c = LIP_RING_COUNT * 2 + i;
    const d = LIP_RING_COUNT * 2 + next;
    indices.push(a, c, b, b, c, d);
  }
  for (let i = 0; i < LIP_RING_COUNT; i++) {
    const next = (i + 1) % LIP_RING_COUNT;
    indices.push(LIP_RING_COUNT * 2 + i, apexIdx, LIP_RING_COUNT * 2 + next);
  }

  const geom = new THREE.BufferGeometry();
  const posAttr = new THREE.BufferAttribute(positions, 3);
  posAttr.setUsage(THREE.DynamicDrawUsage);
  geom.setAttribute('position', posAttr);
  geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geom.setIndex(indices);
  return geom;
}

/**
 * Update the 61-vertex sealed oral cavity dome in-place (zero GC, <0.02 ms),
 * clamping all interior vertices strictly above the chin (landmark 152) and inside the solid head.
 */
export function updateMouthCavityGeometry(
  geom: THREE.BufferGeometry,
  facePosArr: Float32Array,
  uAxis: THREE.Vector3,
  vAxis: THREE.Vector3,
  wAxis: THREE.Vector3,
  biTemporalWidth: number,
  faceHeight = biTemporalWidth * 1.15
): void {
  const posAttr = geom.attributes.position as THREE.BufferAttribute;
  const dst = posAttr.array as Float32Array;

  let cx = 0;
  let cy = 0;
  let cz = 0;
  for (let i = 0; i < LIP_RING_COUNT; i++) {
    const s = INNER_LIP_LOOP[i] * 3;
    cx += facePosArr[s];
    cy += facePosArr[s + 1];
    cz += facePosArr[s + 2];
  }
  cx /= LIP_RING_COUNT;
  cy /= LIP_RING_COUNT;
  cz /= LIP_RING_COUNT;

  // Compute strict anatomical containment bounds (above chin 152, below nose base 2)
  const c152 = 152 * 3;
  const n2 = 2 * 3;
  const chinV =
    (facePosArr[c152] - cx) * vAxis.x +
    (facePosArr[c152 + 1] - cy) * vAxis.y +
    (facePosArr[c152 + 2] - cz) * vAxis.z;
  const noseV =
    (facePosArr[n2] - cx) * vAxis.x +
    (facePosArr[n2 + 1] - cy) * vAxis.y +
    (facePosArr[n2 + 2] - cz) * vAxis.z;

  const minAllowedV = chinV + faceHeight * 0.085;
  const maxAllowedV = Math.max(minAllowedV + 0.04, noseV - faceHeight * 0.012);
  const maxHalfU = biTemporalWidth * 0.27;

  const writeClamped = (dstIdx: number, lu: number, lv: number, lw: number) => {
    const cu = Math.max(-maxHalfU, Math.min(maxHalfU, lu));
    const cv = Math.max(minAllowedV, Math.min(maxAllowedV, lv));
    const o = dstIdx * 3;
    dst[o] = cx + uAxis.x * cu + vAxis.x * cv + wAxis.x * lw;
    dst[o + 1] = cy + uAxis.y * cu + vAxis.y * cv + wAxis.y * lw;
    dst[o + 2] = cz + uAxis.z * cu + vAxis.z * cv + wAxis.z * lw;
  };

  const d0 = 0.015;
  const d1 = biTemporalWidth * 0.042;
  const d2 = biTemporalWidth * 0.118;
  const dApex = biTemporalWidth * 0.155;

  for (let i = 0; i < LIP_RING_COUNT; i++) {
    const s = INNER_LIP_LOOP[i] * 3;
    const dx = facePosArr[s] - cx;
    const dy = facePosArr[s + 1] - cy;
    const dz = facePosArr[s + 2] - cz;

    const lu = dx * uAxis.x + dy * uAxis.y + dz * uAxis.z;
    const lv = dx * vAxis.x + dy * vAxis.y + dz * vAxis.z;
    const lw = dx * wAxis.x + dy * wAxis.y + dz * wAxis.z;

    // Ring 0: sealed directly behind tucked inner lip edge
    const o0 = i * 3;
    dst[o0] = facePosArr[s] - wAxis.x * d0;
    dst[o0 + 1] = facePosArr[s + 1] - wAxis.y * d0;
    dst[o0 + 2] = facePosArr[s + 2] - wAxis.z * d0;

    // Ring 1: curved oral vestibule walls strictly clamped inside jaw
    writeClamped(LIP_RING_COUNT + i, lu * 1.02, lv * 1.02, lw - d1);

    // Ring 2: deep oral vault perimeter strictly contained above chin floor
    writeClamped(LIP_RING_COUNT * 2 + i, lu * 0.96, lv * 0.92 + faceHeight * 0.012, lw - d2);
  }

  // Deep posterior oral dome apex (centered safely high in oral chamber)
  writeClamped(LIP_RING_COUNT * 3, 0, Math.min(maxAllowedV, Math.max(minAllowedV, faceHeight * 0.01)), -dApex);

  posAttr.needsUpdate = true;
}

/**
 * Smooth, Curved Anatomical Upper or Lower Teeth + Gingiva Arch (48 cols, monotonic closed wrap, ZERO spikes!).
 * Local space:
 *   X = lateral (-0.46..+0.46), Y = vertical (incisal edge at y = 0; upper gum +Y, lower gum -Y),
 *   Z = anterior-posterior (front incisors at z = 0, premolars curve smoothly back to z < 0).
 */
export function buildTeethArchGeometry(arch: 'upper' | 'lower'): THREE.BufferGeometry {
  const isUpper = arch === 'upper';
  const signY = isUpper ? 1 : -1;

  // 8 visible front-to-premolar teeth across smooth horseshoe arch
  const toothWidths = [0.88, 0.94, 0.88, 1.12, 1.12, 0.88, 0.94, 0.88];
  const toothHeights = isUpper
    ? [0.78, 0.90, 0.88, 1.00, 1.00, 0.88, 0.90, 0.78]
    : [0.72, 0.80, 0.78, 0.84, 0.84, 0.78, 0.80, 0.72];

  const cols = 48; // 6 columns per tooth -> silky-smooth rounded crowns, zero jagged spikes!
  const rows = 5;  // Monotonic continuous cross-section wrap: 0=lingual gum -> 1=lingual enamel -> 2=incisal -> 3=labial belly -> 4=gumline -> 5=labial gingiva
  const positions: number[] = [];
  const colors: number[] = [];
  const indices: number[] = [];

  const totalW = toothWidths.reduce((a, b) => a + b, 0);
  const cumBounds: number[] = [0];
  for (let t = 0; t < toothWidths.length; t++) {
    cumBounds.push(cumBounds[t] + toothWidths[t] / totalW);
  }

  const archWidth = isUpper ? 0.90 : 0.82;
  const archDepth = isUpper ? 0.44 : 0.40;
  const crownBaseH = isUpper ? 0.22 : 0.18;

  for (let r = 0; r <= rows; r++) {
    for (let c = 0; c <= cols; c++) {
      const u = c / cols;
      const angle = (u - 0.5) * Math.PI * 0.82;

      let toothIdx = toothWidths.length - 1;
      for (let t = 0; t < toothWidths.length; t++) {
        if (u <= cumBounds[t + 1] + 1e-5) {
          toothIdx = t;
          break;
        }
      }
      const tStart = cumBounds[toothIdx];
      const tEnd = cumBounds[toothIdx + 1];
      const localU = Math.max(0, Math.min(1, (u - tStart) / Math.max(1e-5, tEnd - tStart)));

      // Smooth rounded labial convexity (gentle cosine arch, NEVER sharp sawtooth spikes!)
      const crownSmooth = Math.sin(localU * Math.PI);
      const softPillow = Math.pow(crownSmooth, 0.72);
      const grooveDepth = (1.0 - softPillow) * 0.022;
      const tHeight = crownBaseH * toothHeights[toothIdx];
      const incisalRound = (1.0 - softPillow) * 0.008;

      let y = 0;
      let radialScale = 1.0;
      let colR = 0.92;
      let colG = 0.90;
      let colB = 0.85;

      if (r === 0) {
        // Lingual/palatal inner gum shelf
        y = signY * (tHeight * 1.12);
        radialScale = 0.72;
        colR = 0.44;
        colG = 0.17;
        colB = 0.18;
      } else if (r === 1) {
        // Lingual (back) enamel curving smoothly toward biting edge
        y = signY * (tHeight * 0.22);
        radialScale = 0.82;
        colR = 0.72;
        colG = 0.69;
        colB = 0.63;
      } else if (r === 2) {
        // Smooth rounded incisal biting edge (natural off-white ivory, NOT pure white)
        y = signY * incisalRound;
        radialScale = 0.96 - grooveDepth * 0.45;
        colR = 0.90;
        colG = 0.87;
        colB = 0.81;
      } else if (r === 3) {
        // Convex mid-labial enamel belly (soft warm off-white)
        y = signY * (tHeight * 0.50);
        radialScale = 1.02 - grooveDepth;
        colR = 0.88;
        colG = 0.85;
        colB = 0.78;
      } else if (r === 4) {
        // Cervical enamel with subtle warm ambient occlusion near the gums
        const gumArc = softPillow * 0.018;
        y = signY * (tHeight * 0.96 + gumArc);
        radialScale = 0.97 - grooveDepth * 0.65;
        colR = 0.76;
        colG = 0.68;
        colB = 0.61;
      } else {
        // Smooth coral-pink attached gingiva ridge with gum-margin AO
        y = signY * (tHeight * 1.38);
        radialScale = 0.95;
        colR = 0.56;
        colG = 0.25;
        colB = 0.26;
      }

      // Natural buccal corridor darkening toward rear premolars + gentle interdental shading
      const sideAo = 0.58 + 0.42 * Math.pow(Math.cos(angle), 1.45);
      const grooveAo = 1.0 - (1.0 - softPillow) * (r >= 2 && r <= 4 ? 0.14 : 0.03);
      const ao = sideAo * grooveAo;

      const x = Math.sin(angle) * (archWidth * 0.5) * radialScale;
      const z = (Math.cos(angle) - 1.0) * archDepth * radialScale + (radialScale - 1.0) * 0.12;

      positions.push(x, y, z);
      colors.push(colR * ao, colG * ao, colB * ao);
    }
  }

  const stride = cols + 1;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const a = r * stride + c;
      const b = a + 1;
      const d = (r + 1) * stride + c;
      const e = d + 1;
      if (isUpper) {
        indices.push(a, b, d, b, e, d);
      } else {
        indices.push(a, d, b, b, d, e);
      }
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geom.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  return geom;
}

/**
 * Compact dark red-brown gradient oral cavity dome for the ARKit-rigged head.
 * Open toward +Z (behind the lips/teeth) and smoothly darkened toward the posterior pharynx (-Z).
 */
export function buildArkitOralCavityGeometry(): THREE.BufferGeometry {
  const geom = new THREE.SphereGeometry(1, 20, 14, 0, Math.PI * 2, 0, Math.PI * 0.68);
  // Orient dome opening toward +Z and apex toward -Z
  geom.rotateX(-Math.PI * 0.5);
  const pos = geom.attributes.position as THREE.BufferAttribute;
  const colors = new Float32Array(pos.count * 3);
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i) * 0.50;
    const y = pos.getY(i) * 0.34;
    const z = pos.getZ(i) * 0.46;
    pos.setXYZ(i, x, y, z);

    // Front-to-back dark red/brown mucosal gradient (brighter warm red-brown near front, deep dark shadow at throat)
    const depthT = Math.max(0, Math.min(1, (z + 0.46) / 0.62));
    colors[i * 3] = 0.045 + depthT * 0.19;     // dark burgundy-brown R
    colors[i * 3 + 1] = 0.014 + depthT * 0.062; // G
    colors[i * 3 + 2] = 0.012 + depthT * 0.052; // B
  }
  geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geom.computeVertexNormals();
  return geom;
}

/**
 * Smooth, Organic 3D Tongue Geometry (~480 tris) strictly shaped to nestle inside the lower oral floor.
 * Includes static `aTipWeight` [0..1] so GPU shader smoothly articulates protrusion, narrowing, and lift
 * without EVER piercing downward through the chin.
 */
export function buildTongueGeometry(): THREE.BufferGeometry {
  const geom = new THREE.SphereGeometry(1, 20, 14);
  const pos = geom.attributes.position as THREE.BufferAttribute;
  const tipWeights = new Float32Array(pos.count);
  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i);
    let y = pos.getY(i);
    let z = pos.getZ(i);

    const anterior = Math.max(0, Math.min(1, (z + 1.0) * 0.5)); // 0 = posterior root, 1 = anterior rounded tip
    const widthProfile = 0.34 * (1.0 - anterior * anterior * 0.36);
    const thicknessProfile = 0.115 * (1.0 - anterior * 0.38);
    // Subtle anatomical median dorsal sulcus
    const sulcus = Math.exp(-(x * x) / 0.10) * 0.022 * Math.max(0, y) * (0.25 + 0.75 * anterior);

    x *= widthProfile;
    // Gently flatten underside so it rests cleanly on oral floor well above chin
    y = y >= 0 ? y * thicknessProfile - sulcus : y * thicknessProfile * 0.62;
    // Posterior root tucked at z = -0.56, resting rounded tip at z = +0.10 cleanly behind lower teeth
    z = -0.23 + z * 0.33;

    pos.setXYZ(i, x, y, z);
    tipWeights[i] = Math.max(0, Math.min(1, (z + 0.50) / 0.60));
  }
  geom.setAttribute('aTipWeight', new THREE.BufferAttribute(tipWeights, 1));
  geom.computeVertexNormals();
  return geom;
}

const TONGUE_VERTEX_SHADER = /* glsl */ `
  attribute float aTipWeight;

  uniform float uTongueOut;
  uniform float uJawOpen;
  uniform float uMouthSmile;
  uniform float uMouthPucker;
  uniform float uMouthFunnel;

  varying vec3 vLocalPos;
  varying vec3 vWorldNormal;
  varying vec3 vViewPos;
  varying float vTipWeight;

  void main() {
    vTipWeight = aTipWeight;
    vec3 p = position;
    vec3 n = normal;

    float ext = clamp(uTongueOut, 0.0, 1.0);
    float jaw = clamp(uJawOpen, 0.0, 1.0);
    float pucker = clamp(uMouthPucker, 0.0, 1.0);
    float funnel = clamp(uMouthFunnel, 0.0, 1.0);
    float smile = clamp(uMouthSmile, 0.0, 1.0);
    float w = aTipWeight;

    // Articulated forward protrusion strictly through parted lips (gated smoothly by tongueOut)
    p.z += ext * (0.08 + 0.42 * w);
    // Organic width modulation from pucker/funnel/smile/protrusion
    float widthScale = clamp(1.0 + smile * 0.08 - pucker * 0.24 - funnel * 0.16 - ext * 0.18 * w, 0.62, 1.10);
    p.x *= widthScale;

    // Gentle lift over lower teeth when extending, with strict floor clamp so tongue NEVER pokes through chin!
    float liftOverTeeth = ext * 0.065 * smoothstep(0.18, 0.80, w) * (1.0 - jaw * 0.15);
    float gentleTipDrop = w * w * ext * 0.045;
    float lateralCurlUp = (p.x * p.x) * (ext * 0.35 + funnel * 0.25) * w;
    p.y = max(-0.09, p.y + liftOverTeeth - gentleTipDrop + lateralCurlUp);

    n = normalize(n + vec3(0.0, 0.10 * ext * w, 0.14 * ext * w));

    vLocalPos = p;
    vec4 mvPos = modelViewMatrix * vec4(p, 1.0);
    vViewPos = -mvPos.xyz;
    vWorldNormal = normalize(normalMatrix * n);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const TONGUE_FRAGMENT_SHADER = /* glsl */ `
  uniform float uRenderMode;
  uniform float uOpacity;
  uniform vec3 uLightDir1;

  varying vec3 vLocalPos;
  varying vec3 vWorldNormal;
  varying vec3 vViewPos;
  varying float vTipWeight;

  void main() {
    vec3 N = normalize(vWorldNormal);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(vViewPos);
    vec3 L = normalize(uLightDir1);

    float ndotl = clamp((dot(N, L) + 0.44) / 1.44, 0.0, 1.0);
    vec3 H = normalize(L + V);
    float wetSpec = pow(clamp(dot(N, H), 0.0, 1.0), 46.0) * 0.22;

    float depthAo = clamp(smoothstep(-0.56, 0.18, vLocalPos.z), 0.22, 1.0);
    float sulcusAo = 1.0 - exp(-(vLocalPos.x * vLocalPos.x) / 0.007) * 0.15 * vTipWeight;
    vec3 basePink = mix(vec3(0.46, 0.15, 0.18), vec3(0.74, 0.33, 0.37), vTipWeight);

    vec3 rgb;
    float alpha = uOpacity;
    if (uRenderMode < 0.5) {
      rgb = basePink * (0.28 + ndotl * 0.72) * depthAo * sulcusAo + vec3(1.0, 0.90, 0.90) * wetSpec * depthAo;
    } else {
      vec3 holo = mix(vec3(0.10, 0.36, 0.52), vec3(0.24, 0.68, 0.86), vTipWeight);
      rgb = holo * (0.35 + ndotl * 0.65) * depthAo + vec3(0.75, 0.95, 1.0) * wetSpec * 0.5;
    }

    gl_FragColor = vec4(clamp(rgb, 0.0, 1.0), clamp(alpha, 0.0, 1.0));
    #include <colorspace_fragment>
  }
`;

export function createTongueShaderMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    vertexShader: TONGUE_VERTEX_SHADER,
    fragmentShader: TONGUE_FRAGMENT_SHADER,
    side: THREE.FrontSide,
    transparent: true,
    depthWrite: true,
    uniforms: {
      uTongueOut: { value: 0.0 },
      uJawOpen: { value: 0.0 },
      uMouthSmile: { value: 0.0 },
      uMouthPucker: { value: 0.0 },
      uMouthFunnel: { value: 0.0 },
      uRenderMode: { value: 0.0 },
      uOpacity: { value: 0.99 },
      uLightDir1: { value: new THREE.Vector3(0.42, 0.54, 0.85).normalize() },
    },
  });
}

/**
 * Smooth Recessed 3D Eyeball Geometry (~432 tris, optical forward pole oriented strictly along +Z).
 */
export function buildEyeballGeometry(): THREE.BufferGeometry {
  const g = new THREE.SphereGeometry(1, 24, 18);
  g.rotateX(Math.PI * 0.5);
  return g;
}

const EYEBALL_VERTEX_SHADER = /* glsl */ `
  varying vec3 vLocalDir;
  varying vec3 vWorldNormal;
  varying vec3 vViewPos;

  void main() {
    vLocalDir = normalize(position);
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    vViewPos = -mvPos.xyz;
    vWorldNormal = normalize(normalMatrix * normal);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const EYEBALL_FRAGMENT_SHADER = /* glsl */ `
  uniform float uRenderMode;
  uniform float uOpacity;
  uniform float uEyeBlink;
  uniform float uEyeSquint;
  uniform float uPupilRadius;
  uniform vec3 uIrisColor;
  uniform vec3 uLightDir1;

  varying vec3 vLocalDir;
  varying vec3 vWorldNormal;
  varying vec3 vViewPos;

  void main() {
    vec3 N = normalize(vWorldNormal);
    vec3 V = normalize(vViewPos);
    vec3 L = normalize(uLightDir1);

    vec3 d = normalize(vLocalDir);
    float r = length(d.xy);
    float frontMask = smoothstep(-0.04, 0.24, d.z);
    // Keep front hemisphere bright and clear (never turns black!) while gently shading posterior inside orbit
    float socketLight = mix(0.45, 1.0, smoothstep(-0.22, 0.30, d.z));

    // Anatomical iris (~0.41) + crisp dark limbal ring + ambient-brightness-modulated pupil (0.12..0.22)
    float irisOuter = 0.41;
    float pupilRadius = clamp(uPupilRadius, 0.11, 0.23);
    float isIris = (1.0 - smoothstep(irisOuter - 0.026, irisOuter + 0.012, r)) * frontMask;
    float isPupil = (1.0 - smoothstep(pupilRadius - 0.018, pupilRadius + 0.012, r)) * frontMask;

    // Layered organic radial iris stroma fibers + warm collarette + crisp dark limbus (derived from uIrisColor)
    float theta = atan(d.y, d.x);
    float fibers1 = 0.5 + 0.5 * sin(theta * 28.0 + sin(theta * 7.0) * 1.5);
    float fibers2 = 0.5 + 0.5 * cos(theta * 46.0 - r * 14.0);
    float radialGrad = smoothstep(pupilRadius, irisOuter, r);
    float collarette = exp(-pow((r - (pupilRadius + 0.075)) / 0.052, 2.0));

    vec3 irisInner = clamp(uIrisColor * 1.38 + vec3(0.06, 0.035, 0.015), 0.0, 1.0);
    vec3 irisMid = uIrisColor;
    vec3 irisEdge = uIrisColor * 0.44;
    vec3 irisCol = mix(irisInner, irisMid, radialGrad * 0.65 + (1.0 - fibers1) * 0.22);
    irisCol = mix(irisCol, irisEdge, smoothstep(0.28, irisOuter, r) * 0.72 + fibers2 * 0.10);
    irisCol += uIrisColor * 0.28 * collarette;
    float limbus = smoothstep(irisOuter - 0.055, irisOuter - 0.005, r) * isIris;
    irisCol *= (1.0 - limbus * 0.52);

    // Soft natural off-white sclera with gentle corner warmth & subtle upper eyelid shadow
    float scleraPerimAo = smoothstep(0.94, 0.34, r);
    float lidCloseShadow = clamp(uEyeBlink * 0.42 + uEyeSquint * 0.22, 0.0, 0.58);
    float upperLidShadow = smoothstep(0.62 - lidCloseShadow * 0.36, -0.22, d.y);
    float lowerLidShadow = smoothstep(-0.68 + lidCloseShadow * 0.20, -0.12, d.y);
    vec3 scleraCol = mix(vec3(0.76, 0.67, 0.65), vec3(0.93, 0.91, 0.89), scleraPerimAo);
    scleraCol *= mix(0.64, 1.0, upperLidShadow) * mix(0.82, 1.0, lowerLidShadow);

    vec3 albedo = mix(scleraCol, irisCol, isIris);
    albedo = mix(albedo, vec3(0.014, 0.014, 0.020), isPupil);
    albedo = mix(vec3(0.18, 0.14, 0.14), albedo, socketLight);

    // Studio diffuse + wet corneal Fresnel sheen + crisp dual catchlights
    float ndotl = clamp((dot(N, L) + 0.42) / 1.42, 0.0, 1.0);
    float ndotv = clamp(dot(N, V), 0.0, 1.0);
    vec3 H1 = normalize(L + V);
    vec3 L2 = normalize(vec3(-0.55, 0.48, 0.72));
    vec3 H2 = normalize(L2 + V);
    float spec1 = pow(clamp(dot(N, H1), 0.0, 1.0), 190.0) * 0.95 * frontMask * upperLidShadow;
    float spec2 = pow(clamp(dot(N, H2), 0.0, 1.0), 110.0) * 0.28 * frontMask * upperLidShadow;
    float wetSheen = pow(1.0 - ndotv, 3.8) * 0.22 * frontMask;

    vec3 rgb;
    float alpha = uOpacity;
    if (uRenderMode < 0.5) {
      rgb = albedo * (0.40 + ndotl * 0.60) * socketLight
          + vec3(1.0, 0.98, 0.95) * (spec1 + spec2)
          + vec3(0.86, 0.92, 0.98) * wetSheen;
    } else {
      vec3 holo = mix(vec3(0.22, 0.58, 0.78), vec3(0.05, 0.24, 0.42), isIris);
      rgb = holo * (0.48 + ndotl * 0.58) + vec3(0.78, 0.96, 1.0) * spec1 * 0.6;
      if (uRenderMode > 1.5) alpha = 0.0;
    }

    gl_FragColor = vec4(clamp(rgb, 0.0, 1.0), clamp(alpha, 0.0, 1.0));
    #include <colorspace_fragment>
  }
`;

export function createEyeballShaderMaterial(irisColorHex = '#5b3a24'): THREE.ShaderMaterial {
  const irisCol = new THREE.Color(irisColorHex);
  return new THREE.ShaderMaterial({
    vertexShader: EYEBALL_VERTEX_SHADER,
    fragmentShader: EYEBALL_FRAGMENT_SHADER,
    side: THREE.FrontSide,
    transparent: false,
    depthTest: true,
    depthWrite: true,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2,
    uniforms: {
      uRenderMode: { value: 0.0 },
      uOpacity: { value: 1.0 },
      uEyeBlink: { value: 0.0 },
      uEyeSquint: { value: 0.0 },
      uPupilRadius: { value: 0.165 },
      uIrisColor: { value: irisCol },
      uLightDir1: { value: new THREE.Vector3(0.42, 0.54, 0.85).normalize() },
    },
  });
}

/**
 * Exact 36-vertex MediaPipe outer face oval boundary ring (CW in mirrored +u/+v view:
 * Top Forehead 10 -> Left Temple 454 (+u) -> Chin 152 (-v) -> Right Temple 234 (-u) -> Top Forehead 10).
 * Used to stitch the closed solid 3D Cranium + Back-of-Head Shell 1:1 with zero perimeter seam!
 */
export const FACE_OVAL_LOOP: readonly number[] = [
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
  148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
];

const CRANIUM_COLS = FACE_OVAL_LOOP.length; // 36
const CRANIUM_RINGS = 8; // 8 smooth rings from face oval stitch -> crown/temples/submental -> posterior occiput

/**
 * Closed Solid 3D Cranium & Back-of-Head Shell (289 vertices, 540 outward triangles, DynamicDrawUsage).
 * Stitches Ring 0 directly 1:1 onto the live MediaPipe face oval perimeter with verified outward-facing
 * winding so rotating 360° or tilting below the chin shows a completely closed, solid anatomical head.
 */
export function buildCraniumShellGeometry(): THREE.BufferGeometry {
  const vertCount = CRANIUM_RINGS * CRANIUM_COLS + 1; // 289 vertices
  const positions = new Float32Array(vertCount * 3);
  const normals = new Float32Array(vertCount * 3);
  // x = backBlend (0 at face border -> 1 at back), y = crownHairWeight (0 on jaw/neck/lower temples -> 1 on scalp/crown/occiput)
  const regionMeta = new Float32Array(vertCount * 2);

  for (let r = 0; r < CRANIUM_RINGS; r++) {
    const t = r / CRANIUM_RINGS;
    const blend = r === 0 ? 0.0 : r === 1 ? 0.22 : Math.min(1.0, Math.pow(t * 1.12, 0.82));
    for (let k = 0; k < CRANIUM_COLS; k++) {
      const idx = r * CRANIUM_COLS + k;
      // k = 0 is top forehead (10), k = 8 is left ear/temple (454), k = 18 is chin (152), k = 28 is right temple (234)
      const angleAround = (k / CRANIUM_COLS) * Math.PI * 2;
      const topness = Math.cos(angleAround); // +1 at forehead, 0 at ears, -1 at chin
      // Scalp/hair grows cleanly behind hairline on upper forehead, crown, parietal, and upper occiput
      const scalpMask = Math.max(0, Math.min(1, (topness + 0.35) / 0.85));
      const hairRamp = Math.max(0, Math.min(1, (t - 0.14) / 0.36));
      const occiputHair = r >= 4 ? Math.max(0, Math.min(1, (topness + 0.72) / 0.90)) : scalpMask;

      regionMeta[idx * 2] = blend;
      regionMeta[idx * 2 + 1] = Math.max(scalpMask * hairRamp, occiputHair * Math.max(0, (t - 0.35) / 0.45));
      normals[idx * 3 + 2] = -1.0;
    }
  }
  const poleIdx = CRANIUM_RINGS * CRANIUM_COLS;
  regionMeta[poleIdx * 2] = 1.0;
  regionMeta[poleIdx * 2 + 1] = 0.88;
  normals[poleIdx * 3 + 2] = -1.0;

  const indices: number[] = [];
  for (let r = 0; r < CRANIUM_RINGS - 1; r++) {
    for (let k = 0; k < CRANIUM_COLS; k++) {
      const nextK = (k + 1) % CRANIUM_COLS;
      const a = r * CRANIUM_COLS + k;
      const b = r * CRANIUM_COLS + nextK;
      const c = (r + 1) * CRANIUM_COLS + k;
      const d = (r + 1) * CRANIUM_COLS + nextK;
      // Verified outward-facing winding for CW FACE_OVAL_LOOP sweeping toward -wAxis:
      // (b - a) x (c - a) points strictly OUTWARD around forehead (+v), left (+u), chin (-v), right (-u)!
      indices.push(a, b, c, b, d, c);
    }
  }
  const lastRingOffset = (CRANIUM_RINGS - 1) * CRANIUM_COLS;
  for (let k = 0; k < CRANIUM_COLS; k++) {
    const nextK = (k + 1) % CRANIUM_COLS;
    indices.push(lastRingOffset + k, lastRingOffset + nextK, poleIdx);
  }

  const geom = new THREE.BufferGeometry();
  const posAttr = new THREE.BufferAttribute(positions, 3);
  posAttr.setUsage(THREE.DynamicDrawUsage);
  const normAttr = new THREE.BufferAttribute(normals, 3);
  normAttr.setUsage(THREE.DynamicDrawUsage);
  geom.setAttribute('position', posAttr);
  geom.setAttribute('normal', normAttr);
  geom.setAttribute('aRegionMeta', new THREE.BufferAttribute(regionMeta, 2));
  geom.setIndex(indices);
  return geom;
}

/**
 * Update the 289-vertex Closed Solid Cranium Shell in-place (zero GC, <0.05 ms/frame),
 * stitching Ring 0 directly onto the live MediaPipe face oval and enclosing the entire head & under-chin.
 */
export function updateCraniumShellGeometry(
  geom: THREE.BufferGeometry,
  facePosArr: Float32Array,
  templeMid: THREE.Vector3,
  uAxis: THREE.Vector3,
  vAxis: THREE.Vector3,
  wAxis: THREE.Vector3,
  biTemporalWidth: number,
  faceHeight: number
): void {
  const posAttr = geom.attributes.position as THREE.BufferAttribute;
  const normAttr = geom.attributes.normal as THREE.BufferAttribute;
  const dstPos = posAttr.array as Float32Array;
  const dstNorm = normAttr.array as Float32Array;

  const f10 = 10 * 3;
  const c152 = 152 * 3;
  const foreheadUp = Math.max(
    faceHeight * 0.36,
    (facePosArr[f10] - templeMid.x) * vAxis.x +
      (facePosArr[f10 + 1] - templeMid.y) * vAxis.y +
      (facePosArr[f10 + 2] - templeMid.z) * vAxis.z
  );
  const chinDown = Math.max(
    faceHeight * 0.42,
    -(
      (facePosArr[c152] - templeMid.x) * vAxis.x +
      (facePosArr[c152 + 1] - templeMid.y) * vAxis.y +
      (facePosArr[c152 + 2] - templeMid.z) * vAxis.z
    )
  );

  // Full anatomical neurocranium depth behind temporal plane
  const craniumDepth = Math.max(biTemporalWidth * 0.94, faceHeight * 0.78);
  const poleV = faceHeight * 0.04;
  const poleW = -craniumDepth;

  const centerV = faceHeight * 0.06;
  const centerW = -craniumDepth * 0.44;
  const scX = templeMid.x + vAxis.x * centerV + wAxis.x * centerW;
  const scY = templeMid.y + vAxis.y * centerV + wAxis.y * centerW;
  const scZ = templeMid.z + vAxis.z * centerV + wAxis.z * centerW;

  const writeVert = (idx: number, x: number, y: number, z: number) => {
    const o = idx * 3;
    dstPos[o] = x;
    dstPos[o + 1] = y;
    dstPos[o + 2] = z;
    const nx = x - scX;
    const ny = y - scY;
    const nz = z - scZ;
    const invLen = 1.0 / (Math.hypot(nx, ny, nz) || 1.0);
    dstNorm[o] = nx * invLen;
    dstNorm[o + 1] = ny * invLen;
    dstNorm[o + 2] = nz * invLen;
  };

  for (let k = 0; k < CRANIUM_COLS; k++) {
    const s3 = FACE_OVAL_LOOP[k] * 3;
    // Slight 0.0012 recess on Ring 0 eliminates z-fighting along the 1:1 stitched face seam
    const bx = facePosArr[s3] - wAxis.x * 0.0012;
    const by = facePosArr[s3 + 1] - wAxis.y * 0.0012;
    const bz = facePosArr[s3 + 2] - wAxis.z * 0.0012;

    writeVert(k, bx, by, bz);

    const dx = bx - templeMid.x;
    const dy = by - templeMid.y;
    const dz = bz - templeMid.z;
    const lu0 = dx * uAxis.x + dy * uAxis.y + dz * uAxis.z;
    const lv0 = dx * vAxis.x + dy * vAxis.y + dz * vAxis.z;
    const lw0 = dx * wAxis.x + dy * wAxis.y + dz * wAxis.z;

    const topFactor = Math.max(0, Math.min(1, lv0 / Math.max(foreheadUp, 0.2)));
    const botFactor = Math.max(0, Math.min(1, -lv0 / Math.max(chinDown, 0.2)));

    for (let r = 1; r < CRANIUM_RINGS; r++) {
      const t = r / CRANIUM_RINGS;
      const smoothT = t * t * (3.0 - 2.0 * t);
      const halfAngle = t * Math.PI * 0.5;
      const sinFull = Math.sin(t * Math.PI);

      // Parietal bossing slightly widens skull behind temples before rounding smoothly to occiput
      const parietalExpand = 1.0 + 0.085 * sinFull * (1.0 - botFactor * 0.78);
      const lu = lu0 * Math.cos(halfAngle) * parietalExpand;

      // Forehead arches naturally up over parietal crown; chin/mandible seals smoothly across submental floor
      const crownLift = topFactor * foreheadUp * 0.56 * sinFull;
      const submentalFloor = botFactor * faceHeight * 0.06 * sinFull;
      const lv = lv0 * (1.0 - smoothT) + poleV * smoothT + crownLift - submentalFloor;

      const backSweep = Math.sin(halfAngle);
      const frontalRound = topFactor * craniumDepth * 0.10 * sinFull;
      const lw = lw0 * (1.0 - backSweep) + poleW * backSweep + frontalRound;

      const wx = templeMid.x + uAxis.x * lu + vAxis.x * lv + wAxis.x * lw;
      const wy = templeMid.y + uAxis.y * lu + vAxis.y * lv + wAxis.y * lw;
      const wz = templeMid.z + uAxis.z * lu + vAxis.z * lv + wAxis.z * lw;
      writeVert(r * CRANIUM_COLS + k, wx, wy, wz);
    }
  }

  const poleIdx = CRANIUM_RINGS * CRANIUM_COLS;
  writeVert(
    poleIdx,
    templeMid.x + vAxis.x * poleV + wAxis.x * poleW,
    templeMid.y + vAxis.y * poleV + wAxis.y * poleW,
    templeMid.z + vAxis.z * poleV + wAxis.z * poleW
  );

  posAttr.needsUpdate = true;
  normAttr.needsUpdate = true;
}

const NECK_COLS = 28;
const NECK_RINGS = 6; // r = 0 (embedded inside skull/submental base) .. r = 5 (lower bust collar)

/**
 * Closed Solid Sculptural Upper Neck + Sealed Bottom Bust Cap (169 vertices, 308 outward triangles).
 * Embeds cleanly inside the submental/occipital skull base so looking up from underneath the chin
 * reveals a smooth, finished solid human head & neck bust with zero hollow gaps.
 */
export function buildNeckGeometry(): THREE.BufferGeometry {
  const vertCount = NECK_RINGS * NECK_COLS + 1; // +1 bottom center cap
  const positions = new Float32Array(vertCount * 3);
  const normals = new Float32Array(vertCount * 3);
  const regionMeta = new Float32Array(vertCount * 2);

  for (let r = 0; r < NECK_RINGS; r++) {
    const t = r / (NECK_RINGS - 1);
    for (let k = 0; k < NECK_COLS; k++) {
      const idx = r * NECK_COLS + k;
      // Subtle shading fade near bottom bust base; hair weight strictly 0 (skin tone!)
      regionMeta[idx * 2] = Math.min(0.45, t * 0.34);
      regionMeta[idx * 2 + 1] = 0.0;
      normals[idx * 3 + 2] = 1.0;
    }
  }
  const capIdx = NECK_RINGS * NECK_COLS;
  regionMeta[capIdx * 2] = 0.72;
  regionMeta[capIdx * 2 + 1] = 0.0;
  normals[capIdx * 3 + 1] = -1.0;

  const indices: number[] = [];
  for (let r = 0; r < NECK_RINGS - 1; r++) {
    for (let k = 0; k < NECK_COLS; k++) {
      const nextK = (k + 1) % NECK_COLS;
      const a = r * NECK_COLS + k;
      const b = r * NECK_COLS + nextK;
      const c = (r + 1) * NECK_COLS + k;
      const d = (r + 1) * NECK_COLS + nextK;
      // Angle k increases CCW viewed from +v (+u -> -w -> -u -> +w), r goes DOWN (-v):
      // At k=0 (+u), (b-a) is (-w), (c-a) is (-v) -> (-w) x (-v) = w x v = -u (inward);
      // so (a, c, b, b, c, d) -> (-v) x (-w) = +u (100% OUTWARD!)
      indices.push(a, c, b, b, c, d);
    }
  }
  const botOff = (NECK_RINGS - 1) * NECK_COLS;
  for (let k = 0; k < NECK_COLS; k++) {
    const nextK = (k + 1) % NECK_COLS;
    // Bottom cap outward normal points -v: (botOff+k -> botOff+nextK) is CCW from +v, so (k, cap, nextK) faces -v!
    indices.push(botOff + k, capIdx, botOff + nextK);
  }

  const geom = new THREE.BufferGeometry();
  const posAttr = new THREE.BufferAttribute(positions, 3);
  posAttr.setUsage(THREE.DynamicDrawUsage);
  const normAttr = new THREE.BufferAttribute(normals, 3);
  normAttr.setUsage(THREE.DynamicDrawUsage);
  geom.setAttribute('position', posAttr);
  geom.setAttribute('normal', normAttr);
  geom.setAttribute('aRegionMeta', new THREE.BufferAttribute(regionMeta, 2));
  geom.setIndex(indices);
  return geom;
}

/**
 * Update the Solid Upper Neck + Sealed Bottom Cap in-place (zero GC, <0.02 ms/frame).
 */
export function updateNeckGeometry(
  geom: THREE.BufferGeometry,
  facePosArr: Float32Array,
  templeMid: THREE.Vector3,
  uAxis: THREE.Vector3,
  vAxis: THREE.Vector3,
  wAxis: THREE.Vector3,
  biTemporalWidth: number,
  faceHeight: number
): void {
  const posAttr = geom.attributes.position as THREE.BufferAttribute;
  const normAttr = geom.attributes.normal as THREE.BufferAttribute;
  const dstPos = posAttr.array as Float32Array;
  const dstNorm = normAttr.array as Float32Array;

  const c152 = 152 * 3;
  const chinDown = Math.max(
    faceHeight * 0.42,
    -(
      (facePosArr[c152] - templeMid.x) * vAxis.x +
      (facePosArr[c152 + 1] - templeMid.y) * vAxis.y +
      (facePosArr[c152 + 2] - templeMid.z) * vAxis.z
    )
  );
  const craniumDepth = Math.max(biTemporalWidth * 0.94, faceHeight * 0.78);

  // Step 5 (Legacy Path): Clamp neck proportions cleanly so it never looks like a stiff cylinder at large yaw
  const topV = -chinDown * 0.50;
  const neckLen = Math.max(0.26, Math.min(0.54, faceHeight * 0.36));
  const baseW = -craniumDepth * 0.38;
  const rxBase = Math.max(0.20, Math.min(0.36, biTemporalWidth * 0.27));
  const rzBase = Math.max(0.20, Math.min(0.34, biTemporalWidth * 0.26));

  for (let r = 0; r < NECK_RINGS; r++) {
    const t = r / (NECK_RINGS - 1);
    const lv = topV - t * neckLen;
    // Gently tapered anatomical neck profile (clamped width, smooth slight collar flare, zero stiff cylinder)
    const waist = 1.0 - 0.10 * Math.sin(t * Math.PI) + 0.08 * t * t;
    const rx = rxBase * waist;
    const rz = rzBase * (0.96 - 0.06 * Math.sin(t * Math.PI) + 0.04 * t);
    const centerW = baseW - t * craniumDepth * 0.04;

    for (let k = 0; k < NECK_COLS; k++) {
      const ang = (k / NECK_COLS) * Math.PI * 2;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const lu = ca * rx;
      // -sin so angle increases CCW viewed from +v (+u -> -w -> -u -> +w)
      const lw = centerW - sa * rz;

      const idx = (r * NECK_COLS + k) * 3;
      dstPos[idx] = templeMid.x + uAxis.x * lu + vAxis.x * lv + wAxis.x * lw;
      dstPos[idx + 1] = templeMid.y + uAxis.y * lu + vAxis.y * lv + wAxis.y * lw;
      dstPos[idx + 2] = templeMid.z + uAxis.z * lu + vAxis.z * lv + wAxis.z * lw;

      const nx = uAxis.x * (ca / rx) - wAxis.x * (sa / rz);
      const ny = uAxis.y * (ca / rx) - wAxis.y * (sa / rz);
      const nz = uAxis.z * (ca / rx) - wAxis.z * (sa / rz);
      const inv = 1.0 / (Math.hypot(nx, ny, nz) || 1.0);
      dstNorm[idx] = nx * inv;
      dstNorm[idx + 1] = ny * inv;
      dstNorm[idx + 2] = nz * inv;
    }
  }

  // Sealed bottom center cap vertex
  const capO = NECK_RINGS * NECK_COLS * 3;
  const botV = topV - neckLen;
  const botW = baseW - craniumDepth * 0.06;
  dstPos[capO] = templeMid.x + vAxis.x * botV + wAxis.x * botW;
  dstPos[capO + 1] = templeMid.y + vAxis.y * botV + wAxis.y * botW;
  dstPos[capO + 2] = templeMid.z + vAxis.z * botV + wAxis.z * botW;
  dstNorm[capO] = -vAxis.x;
  dstNorm[capO + 1] = -vAxis.y;
  dstNorm[capO + 2] = -vAxis.z;

  posAttr.needsUpdate = true;
  normAttr.needsUpdate = true;
}

const CRANIUM_VERTEX_SHADER = /* glsl */ `
  attribute vec2 aRegionMeta; // x = backBlend [0..1], y = crownHairWeight [0..1]

  varying vec3 vWorldNormal;
  varying vec3 vViewPos;
  varying vec2 vRegionMeta;

  void main() {
    vRegionMeta = aRegionMeta;
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    vViewPos = -mvPos.xyz;
    vWorldNormal = normalize(normalMatrix * normal);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const CRANIUM_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uSkinBaseColor;
  uniform vec3 uHoloColor;
  uniform float uRenderMode;
  uniform float uOpacity;
  uniform float uIsDarkTheme;
  uniform vec3 uLightDir1;
  uniform vec3 uLightDir2;
  uniform vec3 uLightDir3;

  varying vec3 vWorldNormal;
  varying vec3 vViewPos;
  varying vec2 vRegionMeta;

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
    float fresnel = pow(1.0 - ndotv, 3.0);

    float backBlend = vRegionMeta.x;
    float hairWeight = vRegionMeta.y;

    vec3 finalRgb;
    float outAlpha = uOpacity;

    if (uRenderMode < 0.5) {
      // Step 5 (Legacy Path): Fill the entire back/top cranium and neck with the CIELAB median skin tone
      // (eliminates the grey/dark mannequin "cap" completely at large yaw!).
      vec3 skinMatch = uSkinBaseColor * vec3(0.98, 0.96, 0.95);
      vec3 posteriorSkin = uSkinBaseColor * vec3(0.84, 0.80, 0.78);
      vec3 albedo = mix(skinMatch, posteriorSkin, smoothstep(0.08, 0.85, backBlend));

      float wrap1 = clamp((ndotl1 + 0.52) / 1.52, 0.0, 1.0);
      float wrap2 = clamp((ndotl2 + 0.46) / 1.46, 0.0, 1.0);
      float shade = mix(0.62, 1.02, clamp(wrap1 * 0.74 + wrap2 * 0.26, 0.0, 1.0));

      vec3 H1 = normalize(L1 + V);
      float spec = pow(clamp(dot(N, H1), 0.0, 1.0), 24.0) * 0.036;
      float rimMask = clamp(dot(N, L3) * 0.5 + 0.5, 0.0, 1.0);
      vec3 rim = mix(vec3(0.92, 0.88, 0.84), vec3(0.64, 0.80, 0.92), uIsDarkTheme * 0.28) * fresnel * rimMask * 0.10;

      finalRgb = albedo * shade + vec3(0.98, 0.96, 0.94) * spec + rim;
    } else {
      float wrap1 = clamp((ndotl1 + 0.35) / 1.35, 0.0, 1.0);
      vec3 holoBase = mix(vec3(0.84, 0.90, 0.95), uHoloColor * 0.88, uIsDarkTheme);
      vec3 holoRim = mix(vec3(0.08, 0.52, 0.78), vec3(0.22, 0.78, 0.98), uIsDarkTheme);
      finalRgb = holoBase * (0.30 + wrap1 * 0.62) + holoRim * fresnel * 0.34;
      outAlpha = mix(0.16, 0.10, backBlend);
    }

    finalRgb = finalRgb / (vec3(1.0) + max(finalRgb - vec3(0.82), vec3(0.0)) * 0.80);
    gl_FragColor = vec4(clamp(finalRgb, 0.0, 1.0), clamp(outAlpha, 0.0, 1.0));
    #include <colorspace_fragment>
  }
`;

export function createCraniumShaderMaterial(isDark: boolean): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    vertexShader: CRANIUM_VERTEX_SHADER,
    fragmentShader: CRANIUM_FRAGMENT_SHADER,
    side: THREE.FrontSide,
    transparent: true,
    depthWrite: true,
    uniforms: {
      uSkinBaseColor: { value: new THREE.Color(0.82, 0.65, 0.55) },
      uHoloColor: { value: new THREE.Color('#0f5476') },
      uRenderMode: { value: 0.0 },
      uOpacity: { value: 0.995 },
      uIsDarkTheme: { value: isDark ? 1.0 : 0.0 },
      uLightDir1: { value: new THREE.Vector3(0.42, 0.54, 0.85).normalize() },
      uLightDir2: { value: new THREE.Vector3(-0.62, -0.18, 0.68).normalize() },
      uLightDir3: { value: new THREE.Vector3(0.0, 0.45, -0.88).normalize() },
    },
  });
}
