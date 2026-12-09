import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ENABLE_ROI_CROP,
  computeInternalFaceRoi,
  evaluateFaceInStaticGuide,
  mapRoiLandmarksToFullFrame,
  type Point3DLike,
} from '../lib/cameraRoi.ts';

function makeSyntheticFace(cx: number, cy: number, halfW = 0.09, halfH = 0.14): Point3DLike[] {
  // Build a deterministic 24-point synthetic face mesh (eyes, nose, cheeks, chin, forehead, mouth)
  const offsets: Array<[number, number, number]> = [
    [0.0, 0.0, -0.025], // nose tip
    [0.0, -0.95, 0.0], // forehead
    [0.0, 0.98, 0.01], // chin
    [-0.95, 0.0, 0.02], // left cheek contour
    [0.95, 0.0, 0.02], // right cheek contour
    [-0.45, -0.32, -0.01], // eye 1
    [0.45, -0.32, -0.01], // eye 2
    [-0.36, 0.42, -0.015], // mouth corner L
    [0.36, 0.42, -0.015], // mouth corner R
    [0.0, 0.35, -0.02], // upper lip
    [0.0, 0.50, -0.018], // lower lip
    [-0.65, -0.55, 0.005],
    [0.65, -0.55, 0.005],
    [-0.62, 0.45, 0.012],
    [0.62, 0.45, 0.012],
    [-0.22, -0.35, -0.012],
    [0.22, -0.35, -0.012],
    [-0.78, -0.22, 0.016],
    [0.78, -0.22, 0.016],
    [-0.74, 0.24, 0.014],
    [0.74, 0.24, 0.014],
    [0.0, -0.42, -0.015],
    [-0.30, 0.72, 0.008],
    [0.30, 0.72, 0.008],
  ];
  return offsets.map(([ox, oy, oz]) => ({
    x: cx + ox * halfW,
    y: cy + oy * halfH,
    z: oz,
  }));
}

test('camera ROI: ENABLE_ROI_CROP defaults to false so full frame is used unless enabled', () => {
  assert.equal(ENABLE_ROI_CROP, false);
});

test('camera ROI: synthetic face moving left and right maps internal ROI landmarks back to exact full-frame coords', () => {
  const trajectoryCx = [0.50, 0.42, 0.32, 0.24, 0.18, 0.26, 0.40, 0.58, 0.72, 0.82];
  let prevFull = makeSyntheticFace(trajectoryCx[0], 0.50);

  for (let step = 1; step < trajectoryCx.length; step++) {
    const cx = trajectoryCx[step];
    const cy = 0.50 + Math.sin(step * 0.6) * 0.06;
    const trueFull = makeSyntheticFace(cx, cy);

    // Compute internal ROI from previous frame (exactly as live tracking does)
    const roi = computeInternalFaceRoi(prevFull, 1.9);
    assert.ok(roi !== null, `Step ${step}: internal ROI box computed`);
    assert.ok(roi!.x >= 0 && roi!.y >= 0 && roi!.x + roi!.w <= 1.0001 && roi!.y + roi!.h <= 1.0001, 'ROI stays inside [0..1]');

    // Simulate MediaPipe detecting the moved face inside the cropped ROI sub-image:
    // roiLm.x = (full.x - roi.x) / roi.w, roiLm.y = (full.y - roi.y) / roi.h, roiLm.z = full.z / roi.w
    const detectedInRoi: Point3DLike[] = trueFull.map((lm) => ({
      x: (lm.x - roi!.x) / roi!.w,
      y: (lm.y - roi!.y) / roi!.h,
      z: lm.z / roi!.w,
    }));

    const mappedBack = mapRoiLandmarksToFullFrame(detectedInRoi, roi);
    assert.equal(mappedBack.length, trueFull.length);
    for (let i = 0; i < trueFull.length; i++) {
      assert.ok(Math.abs(mappedBack[i].x - trueFull[i].x) < 1e-6, `Step ${step} lm ${i} X exact`);
      assert.ok(Math.abs(mappedBack[i].y - trueFull[i].y) < 1e-6, `Step ${step} lm ${i} Y exact`);
      assert.ok(Math.abs(mappedBack[i].z - trueFull[i].z) < 1e-6, `Step ${step} lm ${i} Z exact`);
    }
    prevFull = mappedBack;
  }
});

test('camera static guide: reports Joylashuv/Masofa hints when face leaves guide circle without moving image', () => {
  assert.deepEqual(evaluateFaceInStaticGuide(0.50, 0.50, 0.44), {
    inCenter: true,
    inDistance: true,
    hintKind: 'ok',
  });
  assert.equal(evaluateFaceInStaticGuide(0.20, 0.50, 0.44).hintKind, 'center');
  assert.equal(evaluateFaceInStaticGuide(0.82, 0.50, 0.44).hintKind, 'center');
  assert.equal(evaluateFaceInStaticGuide(0.50, 0.50, 0.78).hintKind, 'too_close');
  assert.equal(evaluateFaceInStaticGuide(0.50, 0.50, 0.18).hintKind, 'too_far');
});
