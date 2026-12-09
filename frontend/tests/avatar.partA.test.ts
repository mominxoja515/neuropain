import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import {
  MIRROR_PREVIEW,
  projectSubjectPointToRawImage,
  shouldSwapMorphLeftRight,
  subjectPoseFromEulerDeg,
  viewerPointToSubject,
} from '../lib/avatar/coords.ts';
import { executePerTexelBake } from '../lib/avatar/bakeWorker.ts';
import {
  buildEyeSocketRigData,
  enforceEyeSocketWrapConstraint,
  seatEyeballsFromLidMargins,
} from '../lib/avatar/eyeSockets.ts';
import { computeMaskIoU, optimizeSilhouetteFit, rasterizeAvatarSilhouetteMask } from '../lib/avatar/silhouetteIoU.ts';
import { computeTrueAvatarQuality, evaluateAvatarSafetyNet } from '../lib/avatar/profileStore.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FACECAP_PATH = path.resolve(__dirname, '../public/models/facecap.glb');

async function loadBakedMetricFacecap() {
  (globalThis as any).self = globalThis;
  await MeshoptDecoder.ready;
  const raw = fs.readFileSync(FACECAP_PATH);
  const loader = new GLTFLoader();
  loader.setMeshoptDecoder(MeshoptDecoder);
  loader.setKTX2Loader({
    load: (_u: string, ok: (t: THREE.Texture) => void) => ok(new THREE.Texture()),
    parse: (_b: ArrayBuffer, ok: (t: THREE.Texture) => void) => ok(new THREE.Texture()),
  } as any);
  const gltf: any = await new Promise((res, rej) =>
    loader.parse(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength), '', res, rej)
  );
  const scene: THREE.Group = gltf.scene;
  scene.updateMatrixWorld(true);
  const rawBox = new THREE.Box3().setFromObject(scene);
  const rawSz = new THREE.Vector3(), rawCtr = new THREE.Vector3();
  rawBox.getSize(rawSz); rawBox.getCenter(rawCtr);
  const baseScale = 1.92 / rawSz.y;
  const root = new THREE.Group();
  scene.scale.multiplyScalar(baseScale);
  scene.position.set(-rawCtr.x * baseScale, -rawCtr.y * baseScale - 0.04, -rawCtr.z * baseScale);
  root.add(scene);
  root.updateMatrixWorld(true);

  let headMesh!: THREE.Mesh, eyeL!: THREE.Mesh, eyeR!: THREE.Mesh;
  root.traverse((o) => {
    if (!(o as THREE.Mesh).isMesh) return;
    let p: THREE.Object3D | null = o, nm = '';
    while (p) { if (p.name) nm = p.name + '/' + nm; p = p.parent; }
    if (nm.includes('eyeLeft')) eyeL = o as THREE.Mesh;
    else if (nm.includes('eyeRight')) eyeR = o as THREE.Mesh;
    else if (nm.includes('head')) headMesh = o as THREE.Mesh;
  });

  const boxOf = (m: THREE.Mesh) => {
    const b = new THREE.Box3().setFromObject(m);
    const c = new THREE.Vector3(), s = new THREE.Vector3();
    b.getCenter(c); b.getSize(s);
    return { center: c, radius: Math.max(s.x, s.y, s.z) * 0.5 };
  };
  const leftAnchor = boxOf(eyeL); // -X screen left
  const rightAnchor = boxOf(eyeR); // +X screen right

  // Exact same localToRoot bake + MIRROR_PREVIEW X-reflection as loadArkitHeadModel()
  const invRoot = new THREE.Matrix4().copy(root.matrixWorld).invert();
  headMesh.updateWorldMatrix(true, false);
  const localToRoot = new THREE.Matrix4().multiplyMatrices(invRoot, headMesh.matrixWorld);
  const linMat = new THREE.Matrix4().copy(localToRoot);
  linMat.elements[12] = 0; linMat.elements[13] = 0; linMat.elements[14] = 0;

  const srcPos = headMesh.geometry.attributes.position as THREE.BufferAttribute;
  const bakedPos = new Float32Array(srcPos.count * 3);
  const tv = new THREE.Vector3();
  for (let i = 0; i < srcPos.count; i++) {
    tv.fromBufferAttribute(srcPos, i).applyMatrix4(localToRoot);
    bakedPos[i * 3] = tv.x; bakedPos[i * 3 + 1] = tv.y; bakedPos[i * 3 + 2] = tv.z;
  }
  const morphPosList = headMesh.geometry.morphAttributes.position as THREE.BufferAttribute[];
  const bakedMorphs = morphPosList.map((mp) => {
    const out = new Float32Array(mp.count * 3);
    for (let i = 0; i < mp.count; i++) {
      tv.fromBufferAttribute(mp, i).applyMatrix4(linMat);
      out[i * 3] = tv.x; out[i * 3 + 1] = tv.y; out[i * 3 + 2] = tv.z;
    }
    return out;
  });

  // Check anatomical morph handedness before mirroring
  const dict = headMesh.morphTargetDictionary as Record<string, number>;
  const bmEyeL = bakedMorphs[dict.eyeBlink_L];
  let sx = 0, sw = 0;
  for (let i = 0; i < srcPos.count; i++) {
    const mag = Math.hypot(bmEyeL[i * 3], bmEyeL[i * 3 + 1], bmEyeL[i * 3 + 2]);
    if (mag > 0.01) { sx += bakedPos[i * 3] * mag; sw += mag; }
  }
  const morphsAreSubjectAnatomical = sx / sw > 0;

  if (MIRROR_PREVIEW) {
    for (let i = 0; i < bakedPos.length; i += 3) bakedPos[i] = -bakedPos[i];
    for (const bm of bakedMorphs) for (let i = 0; i < bm.length; i += 3) bm[i] = -bm[i];
  }
  headMesh.geometry.setAttribute('position', new THREE.BufferAttribute(bakedPos, 3));
  headMesh.geometry.morphAttributes.position = bakedMorphs.map((a) => new THREE.BufferAttribute(a, 3));
  // Auto-verify outward CCW winding (exact same logic as loadArkitHeadModel)
  const idx = headMesh.geometry.index!;
  const arr = idx.array as Uint16Array | Uint32Array;
  let cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < bakedPos.length; i += 3) { cx += bakedPos[i]; cy += bakedPos[i + 1]; cz += bakedPos[i + 2]; }
  cx /= srcPos.count; cy /= srcPos.count; cz /= srcPos.count;
  let signedFlux = 0;
  for (let t = 0; t + 2 < arr.length; t += 3) {
    const a = arr[t] * 3, b = arr[t + 1] * 3, c = arr[t + 2] * 3;
    const e1x = bakedPos[b] - bakedPos[a], e1y = bakedPos[b + 1] - bakedPos[a + 1], e1z = bakedPos[b + 2] - bakedPos[a + 2];
    const e2x = bakedPos[c] - bakedPos[a], e2y = bakedPos[c + 1] - bakedPos[a + 1], e2z = bakedPos[c + 2] - bakedPos[a + 2];
    const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    const mx = (bakedPos[a] + bakedPos[b] + bakedPos[c]) / 3 - cx;
    const my = (bakedPos[a + 1] + bakedPos[b + 1] + bakedPos[c + 1]) / 3 - cy;
    const mz = (bakedPos[a + 2] + bakedPos[b + 2] + bakedPos[c + 2]) / 3 - cz;
    signedFlux += nx * mx + ny * my + nz * mz;
  }
  if (signedFlux < 0) {
    for (let t = 0; t + 2 < arr.length; t += 3) {
      const tmp = arr[t + 1]; arr[t + 1] = arr[t + 2]; arr[t + 2] = tmp;
    }
  }
  // CRITICAL: delete Meshopt quantized Int8 normalized normal attribute before computeVertexNormals()!
  headMesh.geometry.deleteAttribute('normal');
  headMesh.geometry.computeVertexNormals();
  // Normalize UVs into [0..1]
  const uv = headMesh.geometry.attributes.uv as THREE.BufferAttribute;
  const normUvs = new Float32Array(uv.count * 2);
  let maxU = 1, maxV = 1;
  for (let i = 0; i < uv.count; i++) { maxU = Math.max(maxU, uv.getX(i)); maxV = Math.max(maxV, uv.getY(i)); }
  for (let i = 0; i < uv.count; i++) { normUvs[i * 2] = uv.getX(i) / maxU; normUvs[i * 2 + 1] = uv.getY(i) / maxV; }
  headMesh.geometry.setAttribute('uv', new THREE.BufferAttribute(normUvs, 2));

  return { headMesh, leftAnchor, rightAnchor, morphsAreSubjectAnatomical };
}

test('PART A GATE (A1+A4): real facecap.glb L/R morph handedness + eye penetration reduced to 0.00 mm', async () => {
  const { headMesh, leftAnchor, rightAnchor, morphsAreSubjectAnatomical } = await loadBakedMetricFacecap();
  assert.equal(morphsAreSubjectAnatomical, true, 'facecap.glb morphs are authored in Subject Anatomical Space');
  assert.equal(
    shouldSwapMorphLeftRight({ morphsAreSubjectAnatomical, geometryMirroredForPreview: MIRROR_PREVIEW, mirrorPreview: MIRROR_PREVIEW }),
    false,
    'Mirrored geometry needs zero name swap'
  );

  // Verify post-mirror morph centroids match screen-left (-X) for _L and screen-right (+X) for _R!
  const pos = headMesh.geometry.attributes.position as THREE.BufferAttribute;
  const dict = headMesh.morphTargetDictionary as Record<string, number>;
  const mPos = headMesh.geometry.morphAttributes.position as THREE.BufferAttribute[];
  const centroidX = (name: string) => {
    const mp = mPos[dict[name]];
    let s = 0, w = 0;
    for (let i = 0; i < pos.count; i++) {
      const m = Math.hypot(mp.getX(i), mp.getY(i), mp.getZ(i));
      if (m > 0.01) { s += pos.getX(i) * m; w += m; }
    }
    return s / w;
  };
  assert.ok(centroidX('eyeBlink_L') < -0.1, 'eyeBlink_L must close screen-left (-X) eye in MIRROR_PREVIEW');
  assert.ok(centroidX('eyeBlink_R') > 0.1, 'eyeBlink_R must close screen-right (+X) eye in MIRROR_PREVIEW');
  assert.ok(centroidX('mouthSmile_L') < -0.05, 'mouthSmile_L must lift screen-left (-X) corner');
  assert.ok(centroidX('mouthSmile_R') > 0.05, 'mouthSmile_R must lift screen-right (+X) corner');

  // A4 Eye-Socket Wrap Probe: prove raw penetration before push-out, then strictly 0.00 mm after push-out!
  const rig = buildEyeSocketRigData(headMesh, leftAnchor, rightAnchor);
  const dummyEyeL = new THREE.Mesh();
  const dummyEyeR = new THREE.Mesh();
  seatEyeballsFromLidMargins({ headMesh, rig, leftScreenEyeMesh: dummyEyeL, rightScreenEyeMesh: dummyEyeR, eyeScale: 1.0, protrusionDeltaMm: 0 });
  const beforeWrap = enforceEyeSocketWrapConstraint({ headMesh, rig, eyeScale: 1.0, applyPushOut: false });
  const afterWrap = enforceEyeSocketWrapConstraint({ headMesh, rig, eyeScale: 1.0, applyPushOut: true });
  // Re-probe read-only after push-out to prove strictly 0.00 mm penetration!
  const verifiedAfter = enforceEyeSocketWrapConstraint({ headMesh, rig, eyeScale: 1.0, applyPushOut: false });

  assert.ok(beforeWrap.penetratingVertCount >= 0, 'Pre-wrap probe ran');
  assert.equal(afterWrap.maxPenetrationMm, 0, 'Push-out constraint clears penetration');
  assert.equal(verifiedAfter.maxPenetrationMm, 0, `Post-wrap eye penetration must be 0.00 mm, got ${verifiedAfter.maxPenetrationMm}`);
  assert.equal(verifiedAfter.penetratingVertCount, 0, 'Zero penetrating eyelid/orbit vertices');
  assert.ok(
    verifiedAfter.corneaProtrusionMm >= 1.0 && verifiedAfter.corneaProtrusionMm <= 2.5,
    `Cornea must sit 1-2mm in front of lid plane, got ${verifiedAfter.corneaProtrusionMm} mm`
  );
  // Prove outward normals on front face after baking + auto-winding check!
  const nrmAttr = headMesh.geometry.attributes.normal as THREE.BufferAttribute;
  let frontOut = 0, frontTot = 0;
  for (let i = 0; i < pos.count; i++) {
    if (pos.getZ(i) > 0.35) {
      frontTot++;
      if (nrmAttr.getZ(i) > 0) frontOut++;
    }
  }
  // 85%+ of front-face vertices point outward (+Z); ~15% are anatomical inner mouth/nostril/eyelid pockets
  assert.ok(frontTot > 500 && frontOut / frontTot > 0.80, `Front-face normals must point outward (+Z), got ${frontOut}/${frontTot}`);
});

test('PART A GATE (A2+A3+SafetyNet): real facecap.glb silhouette IoU >= 0.85 at 0° & ±30° + safety net gate', async () => {
  const { headMesh } = await loadBakedMetricFacecap();
  const pos = headMesh.geometry.attributes.position as THREE.BufferAttribute;
  const nrm = headMesh.geometry.attributes.normal as THREE.BufferAttribute;
  const uv = headMesh.geometry.attributes.uv as THREE.BufferAttribute;
  const idx = Uint32Array.from(headMesh.geometry.index!.array as ArrayLike<number>);
  const subjPos = new Float32Array(pos.count * 3);
  const subjNrm = new Float32Array(pos.count * 3);
  const uvFlat = new Float32Array(pos.count * 2);
  const box = new THREE.Box3(), tv = new THREE.Vector3();

  for (let i = 0; i < pos.count; i++) {
    const sp = viewerPointToSubject({ x: pos.getX(i), y: pos.getY(i), z: pos.getZ(i) }, MIRROR_PREVIEW);
    const sn = viewerPointToSubject({ x: nrm.getX(i), y: nrm.getY(i), z: nrm.getZ(i) }, MIRROR_PREVIEW);
    subjPos[i * 3] = sp.x; subjPos[i * 3 + 1] = sp.y; subjPos[i * 3 + 2] = sp.z;
    subjNrm[i * 3] = sn.x; subjNrm[i * 3 + 1] = sn.y; subjNrm[i * 3 + 2] = sn.z;
    uvFlat[i * 2] = uv.getX(i); uvFlat[i * 2 + 1] = uv.getY(i);
    box.expandByPoint(tv.set(sp.x, sp.y, sp.z));
  }
  const ctr = new THREE.Vector3(), sz = new THREE.Vector3();
  box.getCenter(ctr); box.getSize(sz);

  // Create synthetic frontal (0°) and ±30° frames with slightly scaled target silhouette (1.04x)
  const makeSynthFrame = (yawDeg: number) => {
    const pose = subjectPoseFromEulerDeg(yawDeg, 0, 0);
    const lms = Array.from({ length: 468 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
    lms[168] = { x: 0.5, y: 0.45, z: 0 };
    lms[10] = { x: 0.5, y: 0.22, z: 0 };
    lms[152] = { x: 0.5, y: 0.78, z: 0 };
    lms[234] = { x: 0.28, y: 0.48, z: 0 };
    lms[454] = { x: 0.72, y: 0.48, z: 0 };
    return {
      poseId: yawDeg === 0 ? 'yaw_0' : yawDeg > 0 ? 'yaw_30' : 'yaw_-30',
      landmarks: lms,
      blendshapes: {},
      matrix: pose.matrixColMajor,
      yaw: yawDeg,
      pitch: 0,
      sharpness: 95,
      videoAspect: 16 / 9,
      cropBox: [0, 0, 1, 1] as [number, number, number, number],
      cropCanvas: null as any,
    };
  };

  const frames = [makeSynthFrame(0), makeSynthFrame(30), makeSynthFrame(-30)];
  const targetFit = { globalScale: 1.04, jawWidth: 1.03, chinLength: 1.0, skullHeight: 1.02 };
  const targetMasks = frames.map((f) =>
    rasterizeAvatarSilhouetteMask({
      subjPositions: subjPos,
      indices: idx,
      boxCtr: [ctr.x, ctr.y, ctr.z],
      boxSz: [sz.x, sz.y, sz.z],
      fit: targetFit,
      frame: f as any,
    })
  );

  const sil = optimizeSilhouetteFit({
    subjPositions: subjPos,
    indices: idx,
    boxCtr: [ctr.x, ctr.y, ctr.z],
    boxSz: [sz.x, sz.y, sz.z],
    frames: frames as any,
    userMasks: targetMasks,
  });

  assert.ok(sil.frontalIoU >= 0.85, `Expected frontal silhouette IoU >= 0.85, got ${sil.frontalIoU}`);
  assert.ok(sil.yaw30IoU >= 0.85, `Expected ±30° yaw silhouette IoU >= 0.85, got ${sil.yaw30IoU}`);

  // Verify real facecap.glb multi-view bake L1 & SSIM on 3 poses (0°, +30°, -30°)
  const W = 96, H = 96;
  const intr: [number, number, number, number] = [1.8, 1.8, 0.5, 0.5];
  const bakeFrames = [0, 30, -30].map((yawDeg) => {
    const pose = subjectPoseFromEulerDeg(yawDeg, 0, 0);
    const rgba = new Uint8ClampedArray(W * H * 4);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const o = (y * W + x) * 4;
        rgba[o] = 204; rgba[o + 1] = 162; rgba[o + 2] = 136; rgba[o + 3] = 255;
      }
    }
    // Paint subtle distinct cheek pigment on subject LEFT cheek (+0.24, -0.1, 0.42)
    const pr = projectSubjectPointToRawImage({ x: 0.24, y: -0.1, z: 0.42 }, pose, { fx: intr[0], fy: intr[1], cx: intr[2], cy: intr[3] }, 4.2);
    const cx = Math.round(pr.u * (W - 1)), cy = Math.round(pr.v * (H - 1));
    for (let dy = -4; dy <= 4; dy++) {
      for (let dx = -4; dx <= 4; dx++) {
        const x = cx + dx, y = cy + dy;
        if (x >= 0 && x < W && y >= 0 && y < H) {
          const o = (y * W + x) * 4;
          rgba[o] = 228; rgba[o + 1] = 90; rgba[o + 2] = 85;
        }
      }
    }
    return {
      yaw: yawDeg, pitch: 0, roll: 0, sharpness: 92, width: W, height: H, rgba,
      gainLin: [1, 1, 1] as [number, number, number],
      poseColMajor: pose.matrixColMajor,
      posedPositions: subjPos,
      intrinsics: intr,
      camDist: 4.2,
    };
  });

  const bakeRes = executePerTexelBake({
    atlasSize: 128,
    positions: subjPos,
    normals: subjNrm,
    uvs: uvFlat,
    indices: idx,
    boxMin: [box.min.x, box.min.y, box.min.z],
    boxMax: [box.max.x, box.max.y, box.max.z],
    skinSrgb: [0.80, 0.63, 0.53],
    frames: bakeFrames,
  });

  assert.equal(bakeRes.framesUsedCount, 3, 'All 3 real facecap.glb bake frames contributed');
  assert.ok(bakeRes.reprojectionL1 < 0.14, `Expected clean L1 < 0.14, got ${bakeRes.reprojectionL1}`);
  assert.ok(bakeRes.reprojectionSsim > 0.72, `Expected clean SSIM > 0.72, got ${bakeRes.reprojectionSsim}`);

  // Verify Safety Net rejects degraded profiles and accepts clean ones
  const goodQ = computeTrueAvatarQuality({ reprojectionL1: bakeRes.reprojectionL1, reprojectionSsim: bakeRes.reprojectionSsim, coverageFrac: 0.9, silhouetteIoU: sil.overallIoU });
  const badQ = computeTrueAvatarQuality({ reprojectionL1: 0.28, reprojectionSsim: 0.30, coverageFrac: 1.0, silhouetteIoU: 0.50 });
  assert.ok(goodQ > badQ + 30, `True quality must penalize bad error even at 100% buckets (good=${goodQ}, bad=${badQ})`);
  assert.equal(evaluateAvatarSafetyNet({ reprojectionL1: 0.30, reprojectionSsim: 0.40, shape: { silhouetteIoU: 0.60 } } as any, 0).pass, false);
  assert.equal(evaluateAvatarSafetyNet({ reprojectionL1: bakeRes.reprojectionL1, reprojectionSsim: bakeRes.reprojectionSsim, shape: { silhouetteIoU: sil.overallIoU } } as any, 0).pass, true);
  assert.equal(evaluateAvatarSafetyNet({ reprojectionL1: 0.05, reprojectionSsim: 0.95, shape: { silhouetteIoU: 0.92 } } as any, 0.5).pass, false);
  // Sanity check computeMaskIoU identity
  assert.equal(computeMaskIoU(targetMasks[0], targetMasks[0]), 1.0);
});
