import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import { ARKIT_52_NAMES } from '../lib/OneEuroFilter.ts';
import {
  MIRROR_PREVIEW,
  expectedViewerSideSignForSubjectChannel,
  shouldSwapMorphLeftRight,
} from '../lib/avatar/coords.ts';
import {
  buildEyeSocketRigData,
  enforceEyeSocketWrapConstraint,
  seatEyeballsFromLidMargins,
} from '../lib/avatar/eyeSockets.ts';
import { LandmarkBlendshapeSolver, SOLVER_BUDGET_MS } from '../lib/avatar/solver.ts';
import {
  EXTRA_MORPH_NAMES,
  EXTRA_MORPH_TAGS,
  ExtraMorphDriver,
  installExtraMorphTargets,
} from '../lib/avatar/extraMorphs.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FACECAP_PATH = path.resolve(__dirname, '../public/models/facecap.glb');

function resolveMorphIdx(dict: Record<string, number>, name: string): number {
  if (typeof dict[name] === 'number') return dict[name];
  const under = name.endsWith('Left') ? name.slice(0, -4) + '_L' : name.endsWith('Right') ? name.slice(0, -5) + '_R' : name;
  if (typeof dict[under] === 'number') return dict[under];
  return -1;
}

async function loadMetricFacecapForPartB() {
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

  let headMesh!: THREE.Mesh, eyeL!: THREE.Mesh, eyeR!: THREE.Mesh, teethMesh: THREE.Mesh | null = null;
  root.traverse((o) => {
    if (!(o as THREE.Mesh).isMesh) return;
    let p: THREE.Object3D | null = o, nm = '';
    while (p) { if (p.name) nm = p.name + '/' + nm; p = p.parent; }
    if (nm.includes('eyeLeft')) eyeL = o as THREE.Mesh;
    else if (nm.includes('eyeRight')) eyeR = o as THREE.Mesh;
    else if (nm.includes('teeth')) teethMesh = o as THREE.Mesh;
    else if (nm.includes('head')) headMesh = o as THREE.Mesh;
  });

  const boxOf = (m: THREE.Mesh) => {
    const b = new THREE.Box3().setFromObject(m);
    const c = new THREE.Vector3(), s = new THREE.Vector3();
    b.getCenter(c); b.getSize(s);
    return { center: c, radius: Math.max(s.x, s.y, s.z) * 0.5, size: s };
  };
  const leftAnchor = boxOf(eyeL);
  const rightAnchor = boxOf(eyeR);
  const mouthAnchor = teethMesh ? boxOf(teethMesh) : { center: new THREE.Vector3(0, -0.34, 0.36), size: new THREE.Vector3(0.44, 0.14, 0.34) };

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
    bakedPos[i * 3] = MIRROR_PREVIEW ? -tv.x : tv.x;
    bakedPos[i * 3 + 1] = tv.y;
    bakedPos[i * 3 + 2] = tv.z;
  }
  const morphPosList = headMesh.geometry.morphAttributes.position as THREE.BufferAttribute[];
  const bakedMorphs = morphPosList.map((mp) => {
    const out = new Float32Array(mp.count * 3);
    for (let i = 0; i < mp.count; i++) {
      tv.fromBufferAttribute(mp, i).applyMatrix4(linMat);
      out[i * 3] = MIRROR_PREVIEW ? -tv.x : tv.x;
      out[i * 3 + 1] = tv.y;
      out[i * 3 + 2] = tv.z;
    }
    return out;
  });

  headMesh.geometry.setAttribute('position', new THREE.BufferAttribute(bakedPos, 3));
  headMesh.geometry.morphAttributes.position = bakedMorphs.map((a) => new THREE.BufferAttribute(a, 3));
  // Ensure outward CCW winding + Float32 normals
  const idx = headMesh.geometry.index!;
  const arr = idx.array as Uint16Array | Uint32Array;
  let cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < bakedPos.length; i += 3) { cx += bakedPos[i]; cy += bakedPos[i + 1]; cz += bakedPos[i + 2]; }
  cx /= srcPos.count; cy /= srcPos.count; cz /= srcPos.count;
  let flux = 0;
  for (let t = 0; t + 2 < arr.length; t += 3) {
    const a = arr[t] * 3, b = arr[t + 1] * 3, c = arr[t + 2] * 3;
    const e1x = bakedPos[b] - bakedPos[a], e1y = bakedPos[b + 1] - bakedPos[a + 1], e1z = bakedPos[b + 2] - bakedPos[a + 2];
    const e2x = bakedPos[c] - bakedPos[a], e2y = bakedPos[c + 1] - bakedPos[a + 1], e2z = bakedPos[c + 2] - bakedPos[a + 2];
    flux += (e1y * e2z - e1z * e2y) * ((bakedPos[a] + bakedPos[b] + bakedPos[c]) / 3 - cx)
          + (e1z * e2x - e1x * e2z) * ((bakedPos[a + 1] + bakedPos[b + 1] + bakedPos[c + 1]) / 3 - cy)
          + (e1x * e2y - e1y * e2x) * ((bakedPos[a + 2] + bakedPos[b + 2] + bakedPos[c + 2]) / 3 - cz);
  }
  if (flux < 0) {
    for (let t = 0; t + 2 < arr.length; t += 3) { const tmp = arr[t + 1]; arr[t + 1] = arr[t + 2]; arr[t + 2] = tmp; }
  }
  headMesh.geometry.deleteAttribute('normal');
  headMesh.geometry.computeVertexNormals();

  const dict = headMesh.morphTargetDictionary as Record<string, number>;
  const arkitToMorphIdx = new Int16Array(ARKIT_52_NAMES.length);
  assert.equal(shouldSwapMorphLeftRight({ morphsAreSubjectAnatomical: true, geometryMirroredForPreview: MIRROR_PREVIEW, mirrorPreview: MIRROR_PREVIEW }), false);
  for (let i = 0; i < ARKIT_52_NAMES.length; i++) {
    arkitToMorphIdx[i] = resolveMorphIdx(dict, ARKIT_52_NAMES[i]);
  }
  const rig = buildEyeSocketRigData(headMesh, leftAnchor, rightAnchor);
  seatEyeballsFromLidMargins({ headMesh, rig, leftScreenEyeMesh: new THREE.Mesh(), rightScreenEyeMesh: new THREE.Mesh(), eyeScale: 1, protrusionDeltaMm: 0 });
  enforceEyeSocketWrapConstraint({ headMesh, rig, eyeScale: 1, applyPushOut: true });

  return { headMesh, arkitToMorphIdx, rig, leftAnchor, rightAnchor, mouthAnchor };
}

test('PART B1: landmark-fitted solver strictly lowers landmark error below raw MediaPipe within <= 1.5 ms budget', async () => {
  const { headMesh, arkitToMorphIdx, rig } = await loadMetricFacecapForPartB();
  const solver = new LandmarkBlendshapeSolver(headMesh, arkitToMorphIdx, rig.mmPerUnit, MIRROR_PREVIEW);

  // Build synthetic ground-truth target landmark displacements from a rich multi-region expression
  const trueW = new Float32Array(ARKIT_52_NAMES.length);
  trueW[ARKIT_52_NAMES.indexOf('mouthSmileLeft')] = 0.85;
  trueW[ARKIT_52_NAMES.indexOf('mouthSmileRight')] = 0.80;
  trueW[ARKIT_52_NAMES.indexOf('jawOpen')] = 0.65;
  trueW[ARKIT_52_NAMES.indexOf('browOuterUpLeft')] = 0.72;
  trueW[ARKIT_52_NAMES.indexOf('browOuterUpRight')] = 0.68;
  trueW[ARKIT_52_NAMES.indexOf('eyeSquintLeft')] = 0.50;
  trueW[ARKIT_52_NAMES.indexOf('mouthPucker')] = 0.25;

  const K = solver.boundVertIndices.length;
  const morphPos = headMesh.geometry.morphAttributes.position as THREE.BufferAttribute[];
  const tDx = new Float32Array(K), tDy = new Float32Array(K), tDz = new Float32Array(K), conf = new Float32Array(K);
  let boundCount = 0;
  for (let k = 0; k < K; k++) {
    const vi = solver.boundVertIndices[k];
    if (vi < 0) continue;
    boundCount++;
    conf[k] = 1.0;
    for (let m = 0; m < ARKIT_52_NAMES.length; m++) {
      if (trueW[m] <= 0) continue;
      const mi = arkitToMorphIdx[m];
      if (mi < 0) continue;
      tDx[k] += trueW[m] * morphPos[mi].getX(vi);
      tDy[k] += trueW[m] * morphPos[mi].getY(vi);
      tDz[k] += trueW[m] * morphPos[mi].getZ(vi);
    }
  }
  assert.ok(boundCount >= 20, `Expected >=20 bound facial landmarks, got ${boundCount}`);

  // Simulate under-predicted raw MediaPipe weights (35% of true amplitude + small bias)
  const rawMp = new Float32Array(ARKIT_52_NAMES.length);
  for (let m = 0; m < ARKIT_52_NAMES.length; m++) rawMp[m] = Math.min(1, trueW[m] * 0.35 + (m % 7 === 0 ? 0.08 : 0));

  // Warm up V8 JIT (matching steady-state 60 FPS render loop), then measure median across 15 frames
  for (let w = 0; w < 25; w++) solver.solveFromTargetDeltas(rawMp, tDx, tDy, tDz, conf, 1 / 60, false);
  const timings: number[] = [];
  let res = solver.solveFromTargetDeltas(rawMp, tDx, tDy, tDz, conf, 1 / 60, false);
  for (let s = 0; s < 15; s++) {
    res = solver.solveFromTargetDeltas(rawMp, tDx, tDy, tDz, conf, 1 / 60, false);
    timings.push(res.solverMs);
  }
  timings.sort((a, b) => a - b);
  const medianSolverMs = timings[Math.floor(timings.length / 2)];

  assert.ok(res.rawLandmarkErrMm > 1.5, `Raw MediaPipe error should be substantial, got ${res.rawLandmarkErrMm.toFixed(2)} mm`);
  assert.ok(
    res.solvedLandmarkErrMm < res.rawLandmarkErrMm * 0.45,
    `Solver must sharply reduce landmark error (raw=${res.rawLandmarkErrMm.toFixed(2)}mm -> solved=${res.solvedLandmarkErrMm.toFixed(2)}mm)`
  );
  assert.ok(
    medianSolverMs <= SOLVER_BUDGET_MS,
    `Solver median must stay within ${SOLVER_BUDGET_MS} ms frame budget, got ${medianSolverMs.toFixed(3)} ms`
  );
  for (let m = 0; m < ARKIT_52_NAMES.length; m++) {
    assert.ok(Number.isFinite(res.weights[m]) && res.weights[m] >= 0 && res.weights[m] <= 1, `Weight ${m} bounded [0,1]`);
  }
});

test('PART B2+B3+B4: extra morph channels (puff/suck/roll/smile/clench) match coords.ts L/R & keep eye penetration = 0.00 mm', async () => {
  const { headMesh, arkitToMorphIdx, rig, leftAnchor, rightAnchor, mouthAnchor } = await loadMetricFacecapForPartB();
  const eyeY = 0.5 * (leftAnchor.center.y + rightAnchor.center.y);
  const installed = installExtraMorphTargets(
    headMesh,
    { eyeCenterY: eyeY, mouthCenter: mouthAnchor.center, mouthWidth: mouthAnchor.size.x, mmPerUnit: rig.mmPerUnit },
    MIRROR_PREVIEW
  );

  // Verify ALL 9 extra channels installed without corrupting any of the 52 ARKit morph targets
  const pos = headMesh.geometry.attributes.position as THREE.BufferAttribute;
  const morphPos = headMesh.geometry.morphAttributes.position as THREE.BufferAttribute[];
  assert.ok(morphPos.length >= 52 + EXTRA_MORPH_NAMES.length, 'Extra morphs appended cleanly');
  for (const ch of ['mouthSmileLeft', 'mouthSmileRight', 'mouthPucker', 'jawOpen', 'browOuterUpLeft', 'eyeSquintLeft'] as const) {
    const mi = arkitToMorphIdx[ARKIT_52_NAMES.indexOf(ch)];
    assert.ok(mi >= 0 && morphPos[mi], `ARKit channel ${ch} intact`);
  }

  // Verify puff L/R & suck L/R side signs strictly obey coords.ts AND move outward vs inward!
  const inspectMorph = (name: (typeof EXTRA_MORPH_NAMES)[number]) => {
    const mp = morphPos[installed.indices[name]];
    let maxMm = 0, sx = 0, sw = 0, szDelta = 0;
    for (let i = 0; i < pos.count; i++) {
      const dx = mp.getX(i), dy = mp.getY(i), dz = mp.getZ(i);
      const mag = Math.hypot(dx, dy, dz);
      if (mag > 0.004) {
        maxMm = Math.max(maxMm, mag * rig.mmPerUnit);
        sx += pos.getX(i) * mag;
        szDelta += dz * mag;
        sw += mag;
      }
    }
    return { maxMm, centroidX: sw > 0 ? sx / sw : 0, meanDz: sw > 0 ? szDelta / sw : 0 };
  };

  const pL = inspectMorph('cheekPuffLeft'), pR = inspectMorph('cheekPuffRight');
  const sL = inspectMorph('cheekSuckLeft'), sR = inspectMorph('cheekSuckRight');
  assert.ok(pL.maxMm >= 4.0 && pR.maxMm >= 4.0, `Cheek puff visibly deforms (>=4mm), got L=${pL.maxMm.toFixed(1)}, R=${pR.maxMm.toFixed(1)}`);
  assert.ok(sL.maxMm >= 3.5 && sR.maxMm >= 3.5, `Cheek suck visibly deforms (>=3.5mm), got L=${sL.maxMm.toFixed(1)}, R=${sR.maxMm.toFixed(1)}`);
  assert.equal(Math.sign(pL.centroidX), expectedViewerSideSignForSubjectChannel('cheekPuffLeft', MIRROR_PREVIEW), 'cheekPuffLeft side matches coords.ts');
  assert.equal(Math.sign(pR.centroidX), expectedViewerSideSignForSubjectChannel('cheekPuffRight', MIRROR_PREVIEW), 'cheekPuffRight side matches coords.ts');
  assert.equal(Math.sign(sL.centroidX), expectedViewerSideSignForSubjectChannel('cheekSuckLeft', MIRROR_PREVIEW), 'cheekSuckLeft side matches coords.ts');
  assert.equal(Math.sign(sR.centroidX), expectedViewerSideSignForSubjectChannel('cheekSuckRight', MIRROR_PREVIEW), 'cheekSuckRight side matches coords.ts');
  assert.ok(pL.meanDz > 0 && pR.meanDz > 0, 'Cheek puff inflates outward (+Z)');
  assert.ok(sL.meanDz < 0 && sR.meanDz < 0, 'Cheek suck hollows inward (-Z)');

  // Verify lipRollInUpper/Lower, nasolabialDeepen, chinRaiseDimple, jawClench all visibly deform!
  for (const ch of ['lipRollInUpper', 'lipRollInLower', 'nasolabialDeepen', 'chinRaiseDimple', 'jawClench'] as const) {
    const info = inspectMorph(ch);
    assert.ok(info.maxMm >= 2.0, `Extra channel ${ch} must visibly deform (>=2mm), got ${info.maxMm.toFixed(2)}mm`);
  }

  // Verify ExtraMorphDriver deadband, hysteresis, approx tagging, and unilateral cheek puff response!
  const driver = new ExtraMorphDriver();
  const zeroBs = new Float32Array(ARKIT_52_NAMES.length);
  const makeLms = (wScale: number, leftCheekZOff: number, rightCheekZOff: number) => {
    const lms = Array.from({ length: 468 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
    lms[33] = { x: 0.40, y: 0.44, z: 0 }; lms[263] = { x: 0.60, y: 0.44, z: 0 };
    lms[168] = { x: 0.50, y: 0.44, z: 0 }; lms[152] = { x: 0.50, y: 0.72, z: 0 };
    lms[234] = { x: 0.50 - 0.14 * wScale, y: 0.54, z: 0 };
    lms[454] = { x: 0.50 + 0.14 * wScale, y: 0.54, z: 0 };
    lms[205] = { x: 0.42, y: 0.56, z: rightCheekZOff }; // Subject RIGHT
    lms[425] = { x: 0.58, y: 0.56, z: leftCheekZOff };  // Subject LEFT
    return lms;
  };
  // Calibrate neutral over 10 resting frames -> zero active channels (deadband holds!)
  const restLms = makeLms(1.0, 0, 0);
  for (let f = 0; f < 10; f++) {
    const act = driver.update({ bs: zeroBs, landmarks: restLms, videoAspect: 16 / 9, yawDeg: 0, deltaSec: 1 / 30 });
    assert.equal(act.length, 0, 'Zero flicker during neutral rest');
  }
  // Puff subject LEFT cheek (negative MediaPipe Z forward + wider contour)
  const puffLeftBs = new Float32Array(ARKIT_52_NAMES.length);
  puffLeftBs[ARKIT_52_NAMES.indexOf('cheekPuff')] = 0.55;
  const puffLeftLms = makeLms(1.12, -0.028, 0.0);
  let activeAfter: ReturnType<ExtraMorphDriver['update']> = [];
  for (let f = 0; f < 8; f++) {
    activeAfter = driver.update({ bs: puffLeftBs, landmarks: puffLeftLms, videoAspect: 16 / 9, yawDeg: 0, deltaSec: 1 / 30 });
  }
  assert.ok(driver.values[0] > driver.values[1] + 0.12, `Left cheek puff (${driver.values[0].toFixed(2)}) > right (${driver.values[1].toFixed(2)})`);
  const leftEntry = activeAfter.find((c) => c.name === 'cheekPuffLeft');
  assert.ok(leftEntry && leftEntry.tag === 'approx' && EXTRA_MORPH_TAGS.cheekPuffLeft === 'approx', 'Derived cheek puff tagged "approx"');

  // Suck cheeks (narrow contour + positive MediaPipe Z recessed + pucker)
  const suckBs = new Float32Array(ARKIT_52_NAMES.length);
  suckBs[ARKIT_52_NAMES.indexOf('mouthPucker')] = 0.70;
  const suckLms = makeLms(0.86, 0.025, 0.025);
  for (let f = 0; f < 10; f++) {
    driver.update({ bs: suckBs, landmarks: suckLms, videoAspect: 16 / 9, yawDeg: 0, deltaSec: 1 / 30 });
  }
  assert.ok(driver.values[2] > 0.35 && driver.values[3] > 0.35, `Cheek suck activates cleanly (L=${driver.values[2].toFixed(2)}, R=${driver.values[3].toFixed(2)})`);

  // Part A Non-Regression: apply ALL extra morphs at full 1.0 onto positions and verify eye penetration stays STRICTLY 0.00 mm!
  const bakedBase = new Float32Array((pos.array as Float32Array).length);
  bakedBase.set(pos.array as Float32Array);
  for (const nm of EXTRA_MORPH_NAMES) {
    const mp = morphPos[installed.indices[nm]];
    for (let i = 0; i < pos.count; i++) {
      pos.setXYZ(i, pos.getX(i) + mp.getX(i), pos.getY(i) + mp.getY(i), pos.getZ(i) + mp.getZ(i));
    }
  }
  const probeUnderExtraMorphs = enforceEyeSocketWrapConstraint({ headMesh, rig, eyeScale: 1, applyPushOut: false });
  assert.equal(probeUnderExtraMorphs.maxPenetrationMm, 0, `Eye penetration must remain 0.00 mm under full extra morphs, got ${probeUnderExtraMorphs.maxPenetrationMm}`);
  assert.equal(probeUnderExtraMorphs.penetratingVertCount, 0, 'Zero penetrating orbital vertices under full extra morphs');
  // Restore
  (pos.array as Float32Array).set(bakedBase);
});
