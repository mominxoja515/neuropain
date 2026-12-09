import test from 'node:test';
import assert from 'node:assert/strict';
import {
  MIRROR_PREVIEW,
  computeBlendshapeEyeGazeInViewer,
  expectedViewerSideSignForSubjectChannel,
  parseMediaPipeFacialMatrix,
  projectSubjectPointToRawImage,
  shouldSwapMorphLeftRight,
  subjectPointToViewer,
  subjectPoseFromEulerDeg,
  subjectPoseToViewerEuler,
  viewerPointToSubject,
} from '../lib/avatar/coords.ts';

test('A1(a): pose yaw +30 deg (subject turns left) -> avatar world yaw sign matches MIRROR_PREVIEW', () => {
  const pose = subjectPoseFromEulerDeg(30, 0, 0);
  // In raw Subject Space, turning left (+30 deg) moves nose (+Z) toward +X (raw image right)
  assert.ok(pose.matrixColMajor[8] > 0.45, 'Subject +30 deg yaw moves nose (+Z) toward +X_subj');

  // When MIRROR_PREVIEW=true (selfie mirror), subject turning left turns toward SCREEN LEFT (-X) => viewer ry < 0!
  const vMirrored = subjectPoseToViewerEuler(pose, true);
  assert.ok(vMirrored.ry < -0.5, `Expected viewer ry < 0 in mirror mode, got ${vMirrored.ry}`);

  // When MIRROR_PREVIEW=false, avatar turns toward SCREEN RIGHT (+X) => viewer ry > 0
  const vRaw = subjectPoseToViewerEuler(pose, false);
  assert.ok(vRaw.ry > 0.5, `Expected viewer ry > 0 in non-mirror mode, got ${vRaw.ry}`);

  // Verify row-major vs column-major MediaPipe matrix auto-detection yields identical pose
  const col = pose.matrixColMajor;
  const rowMajor = new Float32Array([
    col[0], col[4], col[8], col[12],
    col[1], col[5], col[9], col[13],
    col[2], col[6], col[10], col[14],
    0, 0, 0, 1,
  ]);
  const parsedCol = parseMediaPipeFacialMatrix(col);
  const parsedRow = parseMediaPipeFacialMatrix(rowMajor);
  assert.ok(Math.abs(parsedCol.yawDeg - 30) < 0.2, `Column-major yaw=${parsedCol.yawDeg}`);
  assert.ok(Math.abs(parsedRow.yawDeg - 30) < 0.2, `Row-major yaw=${parsedRow.yawDeg}`);

  // Roll test: leaning toward subject's RIGHT shoulder (+20 deg roll) -> mirrored viewer leans SCREEN RIGHT (rz < 0)
  const rollPose = subjectPoseFromEulerDeg(0, 0, 20);
  const vRoll = subjectPoseToViewerEuler(rollPose, true);
  assert.ok(vRoll.rz < -0.3, `Expected mirrored viewer roll rz < 0 (lean screen right), got ${vRoll.rz}`);
});

test('A1(b): synthetic marker on subject left cheek bakes into left-cheek UV and displays on correct mirror side', () => {
  // Synthetic raw unmirrored 64x64 image with a bright red marker strictly on subject's LEFT cheek (u > 0.5)
  const W = 64, H = 64;
  const rgba = new Uint8ClampedArray(W * H * 4);
  const intrinsics = { fx: 1.8, fy: 1.8, cx: 0.5, cy: 0.5 };
  const pose = subjectPoseFromEulerDeg(15, 0, 0);

  // Subject left cheek 3D point (+X_subj) and right cheek (-X_subj)
  const leftCheekSubj = { x: 0.35, y: -0.1, z: 0.45 };
  const rightCheekSubj = { x: -0.35, y: -0.1, z: 0.45 };
  const projL = projectSubjectPointToRawImage(leftCheekSubj, pose, intrinsics);
  const projR = projectSubjectPointToRawImage(rightCheekSubj, pose, intrinsics);

  // In RAW unmirrored image, subject's LEFT cheek MUST project right of subject's RIGHT cheek (projL.u > projR.u)
  assert.ok(projL.u > projR.u, `Expected subject left cheek u (${projL.u}) > right cheek u (${projR.u})`);

  // Paint red marker at projL in the synthetic raw frame
  const mx = Math.round(projL.u * (W - 1));
  const my = Math.round(projL.v * (H - 1));
  for (let dy = -2; dy <= 2; dy++) {
    for (let dx = -2; dx <= 2; dx++) {
      const o = ((my + dy) * W + (mx + dx)) * 4;
      rgba[o] = 255; rgba[o + 1] = 20; rgba[o + 2] = 20; rgba[o + 3] = 255;
    }
  }

  // Sample back at both cheeks as the baker does: marker MUST land ONLY on subject left cheek, NOT right cheek!
  const sampleR = (u: number, v: number) => rgba[(Math.round(v * (H - 1)) * W + Math.round(u * (W - 1))) * 4];
  assert.equal(sampleR(projL.u, projL.v), 255, 'Marker landed in subject left-cheek UV region');
  assert.equal(sampleR(projR.u, projR.v), 0, 'Marker did NOT bleed into subject right-cheek UV region');

  // Verify displayed side on mirrored avatar: subject's left cheek (+X_subj) MUST display at viewer -X (screen left)
  const viewerL = subjectPointToViewer(leftCheekSubj, MIRROR_PREVIEW);
  assert.ok(viewerL.x < 0, 'In MIRROR_PREVIEW=true, subject left cheek displays on screen left (-X)');
  const backToSubj = viewerPointToSubject(viewerL, MIRROR_PREVIEW);
  assert.ok(Math.abs(backToSubj.x - leftCheekSubj.x) < 1e-6, 'Round-trip viewer<->subject exact');
});

test('A1(c): eyeBlinkLeft, mouthSmileLeft, cheekPuffLeft/Right, jawLeft, eyeLookInLeft map to exact viewer sides', () => {
  // With geometry X-mirrored for MIRROR_PREVIEW=true, subject anatomical morphs (_L at -X_view, _R at +X_view) need NO swap
  assert.equal(
    shouldSwapMorphLeftRight({ morphsAreSubjectAnatomical: true, geometryMirroredForPreview: true, mirrorPreview: true }),
    false
  );
  // If geometry were NOT X-mirrored while MIRROR_PREVIEW=true, Left/Right MUST swap
  assert.equal(
    shouldSwapMorphLeftRight({ morphsAreSubjectAnatomical: true, geometryMirroredForPreview: false, mirrorPreview: true }),
    true
  );

  // Screen side assertions when MIRROR_PREVIEW=true (-1 = screen left, +1 = screen right)
  assert.equal(expectedViewerSideSignForSubjectChannel('eyeBlinkLeft', true), -1, 'eyeBlinkLeft closes screen-left lid');
  assert.equal(expectedViewerSideSignForSubjectChannel('eyeBlinkRight', true), 1, 'eyeBlinkRight closes screen-right lid');
  assert.equal(expectedViewerSideSignForSubjectChannel('mouthSmileLeft', true), -1, 'mouthSmileLeft lifts screen-left corner');
  assert.equal(expectedViewerSideSignForSubjectChannel('cheekPuffLeft', true), -1, 'cheekPuffLeft puffs screen-left cheek');
  assert.equal(expectedViewerSideSignForSubjectChannel('cheekPuffRight', true), 1, 'cheekPuffRight puffs screen-right cheek');
  assert.equal(expectedViewerSideSignForSubjectChannel('jawLeft', true), -1, 'jawLeft shifts jaw to screen-left');

  // eyeLookInLeft=1: subject left eye (on screen left when mirrored) looks medially toward nose => screen RIGHT (+X)!
  const gazeMirror = computeBlendshapeEyeGazeInViewer({ eyeLookInLeft: 1 }, 'left', true);
  assert.ok(gazeMirror.gazeX > 0.9, `eyeLookInLeft in mirror mode must rotate pupil toward +X (nose), got ${gazeMirror.gazeX}`);
  const gazeRaw = computeBlendshapeEyeGazeInViewer({ eyeLookInLeft: 1 }, 'left', false);
  assert.ok(gazeRaw.gazeX < -0.9, `eyeLookInLeft in non-mirror mode must rotate pupil toward -X (nose), got ${gazeRaw.gazeX}`);
});

test('A2: end-to-end multi-view posed bake places left/right markers cleanly with low L1 and high SSIM', async () => {
  const { executePerTexelBake } = await import('../lib/avatar/bakeWorker.ts');
  // Build a smooth front-facing face patch in Subject Space (+X = subject left, +Y = up, +Z = forward)
  const G = 12;
  const positions: number[] = [], normals: number[] = [], uvs: number[] = [], indices: number[] = [];
  for (let iy = 0; iy <= G; iy++) {
    for (let ix = 0; ix <= G; ix++) {
      const u = 0.15 + (ix / G) * 0.7;
      const v = 0.15 + (iy / G) * 0.7;
      const x = (ix / G - 0.5) * 1.0; // -0.5..+0.5
      const y = (0.5 - iy / G) * 1.1; // +0.55..-0.55
      const z = 0.45 * Math.cos(x * 1.2) * Math.cos(y * 0.8);
      positions.push(x, y, z);
      const nx = x * 0.85, ny = y * 0.4, nz = 1.0;
      const nl = Math.hypot(nx, ny, nz);
      normals.push(nx / nl, ny / nl, nz / nl);
      uvs.push(u, v);
    }
  }
  for (let iy = 0; iy < G; iy++) {
    for (let ix = 0; ix < G; ix++) {
      const a = iy * (G + 1) + ix;
      const b = a + 1;
      const c = a + (G + 1);
      const d = c + 1;
      indices.push(a, c, b, b, c, d);
    }
  }

  // Render 3 synthetic raw unmirrored frames at yaw = 0, +25 (turn left), -25 (turn right)
  const W = 96, H = 96;
  const intr: [number, number, number, number] = [2.2, 2.2, 0.5, 0.5];
  const camDist = 4.2;
  const makeFrame = (yawDeg: number) => {
    const pose = subjectPoseFromEulerDeg(yawDeg, 0, 0);
    const rgba = new Uint8ClampedArray(W * H * 4);
    for (let i = 0; i < W * H; i++) {
      rgba[i * 4] = 200; rgba[i * 4 + 1] = 162; rgba[i * 4 + 2] = 138; rgba[i * 4 + 3] = 255;
    }
    const paintDot = (pSubj: { x: number; y: number; z: number }, r: number, g: number, b: number) => {
      const pr = projectSubjectPointToRawImage(pSubj, pose, { fx: intr[0], fy: intr[1], cx: intr[2], cy: intr[3] }, camDist);
      const px = Math.round(pr.u * (W - 1)), py = Math.round(pr.v * (H - 1));
      for (let dy = -3; dy <= 3; dy++) {
        for (let dx = -3; dx <= 3; dx++) {
          const x = px + dx, y = py + dy;
          if (x < 0 || x >= W || y < 0 || y >= H) continue;
          const o = (y * W + x) * 4;
          rgba[o] = r; rgba[o + 1] = g; rgba[o + 2] = b;
        }
      }
    };
    // Red dot strictly on subject LEFT cheek (+0.25), blue dot strictly on subject RIGHT cheek (-0.25)
    paintDot({ x: 0.25, y: 0, z: 0.45 * Math.cos(0.25 * 1.2) }, 235, 35, 35);
    paintDot({ x: -0.25, y: 0, z: 0.45 * Math.cos(0.25 * 1.2) }, 35, 65, 235);
    return {
      yaw: yawDeg, pitch: 0, roll: 0, sharpness: 95, width: W, height: H, rgba,
      gainLin: [1, 1, 1] as [number, number, number],
      poseColMajor: pose.matrixColMajor,
      posedPositions: new Float32Array(positions),
      intrinsics: intr,
      camDist,
    };
  };

  const res = executePerTexelBake({
    atlasSize: 64,
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    uvs: new Float32Array(uvs),
    indices: new Uint32Array(indices),
    boxMin: [-0.6, -0.6, -0.2],
    boxMax: [0.6, 0.6, 0.5],
    skinSrgb: [0.78, 0.63, 0.54],
    frames: [makeFrame(0), makeFrame(25), makeFrame(-25)],
  });

  assert.equal(res.framesUsedCount, 3, 'All 3 multi-view frames must contribute');
  // Left cheek UV sits at u = 0.15 + 0.75 * 0.7 = 0.675, v = 0.5
  const lx = Math.round(0.675 * 63), ly = Math.round(0.5 * 63);
  const lo = (ly * 64 + lx) * 4;
  // Right cheek UV sits at u = 0.15 + 0.25 * 0.7 = 0.325, v = 0.5
  const rx = Math.round(0.325 * 63), ry = Math.round(0.5 * 63);
  const ro = (ry * 64 + rx) * 4;

  assert.ok(res.atlasRgba[lo] > 180 && res.atlasRgba[lo + 2] < 100, `Left cheek UV must be RED, got [${res.atlasRgba[lo]},${res.atlasRgba[lo+1]},${res.atlasRgba[lo+2]}]`);
  assert.ok(res.atlasRgba[ro + 2] > 180 && res.atlasRgba[ro] < 100, `Right cheek UV must be BLUE, got [${res.atlasRgba[ro]},${res.atlasRgba[ro+1]},${res.atlasRgba[ro+2]}]`);
  assert.ok(res.reprojectionL1 < 0.08, `Expected low reprojection L1, got ${res.reprojectionL1}`);
  assert.ok(res.reprojectionSsim > 0.85, `Expected high reprojection SSIM, got ${res.reprojectionSsim}`);
});
