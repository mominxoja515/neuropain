/**
 * SINGLE SOURCE OF TRUTH for coordinate spaces, mirroring, and left/right handedness.
 *
 * COORDINATE CONVENTIONS:
 * 1. IMAGE SPACE (raw unmirrored camera pixels):
 *    - u in [0, 1] left -> right (u < 0.5 = subject's RIGHT side, u > 0.5 = subject's LEFT side)
 *    - v in [0, 1] top -> bottom (v = 0 top of head, v = 1 chin)
 *    - MediaPipe landmarks (x, y, z) live directly in IMAGE SPACE.
 *    - Texture baking ALWAYS uses RAW unmirrored frames + RAW unmirrored landmarks (never CSS-mirrored).
 *
 * 2. SUBJECT SPACE (right-handed anatomical frame of the user facing the camera):
 *    - +X = subject's anatomical LEFT (maps to raw image u > 0.5)
 *    - +Y = up (maps to raw image v < 0.5)
 *    - +Z = forward out of face toward camera
 *    - Euler signs: +yawDeg = subject turns LEFT (+Z -> +X), +pitchDeg = chin UP (+Z -> +Y),
 *                   +rollDeg = head leans toward subject's RIGHT shoulder (+Y -> -X).
 *    - ARKit blendshape names (eyeBlinkLeft, mouthSmileLeft, jawLeft, cheekPuffLeft, eyeLookInLeft)
 *      ALWAYS refer to SUBJECT SPACE (subject's anatomical left/right).
 *
 * 3. THREE.JS VIEWER SPACE (+X = screen right, +Y = screen up, +Z = out of screen toward viewer):
 *    - When MIRROR_PREVIEW is true (camera preview has CSS scaleX(-1) selfie mirror):
 *      subject's LEFT (+X_subj) appears on SCREEN LEFT (-X_view);
 *      subject's RIGHT (-X_subj) appears on SCREEN RIGHT (+X_view).
 *    - Viewer Euler signs when MIRROR_PREVIEW=true:
 *      viewerYaw = -subjectYaw, viewerPitch = -subjectPitch, viewerRoll = -subjectRoll.
 */

export const MIRROR_PREVIEW = true;

export const DEG2RAD = Math.PI / 180;
export const RAD2DEG = 180 / Math.PI;

export interface Vec3Like {
  x: number;
  y: number;
  z: number;
}

export interface SubjectHeadPose {
  yawDeg: number;
  pitchDeg: number;
  rollDeg: number;
  txCm: number;
  tyCm: number;
  tzCm: number;
  /** Column-major 4x4 rotation+translation matrix in Subject Space */
  matrixColMajor: Float32Array;
}

export interface CameraIntrinsicsNorm {
  /** Normalized focal lengths in image [0..1] units (fx = fy / aspect) */
  fx: number;
  fy: number;
  cx: number;
  cy: number;
}

const clampVal = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);

/**
 * Build a clean Subject-Space rotation matrix R = R_y(yaw) * R_x(-pitch) * R_z(roll) (column-major).
 * +yawDeg turns nose (+Z) toward +X (subject's left / raw image right).
 * +pitchDeg tilts nose (+Z) toward +Y (up / raw image top).
 * +rollDeg leans top of head (+Y) toward -X (subject's right shoulder / raw image left).
 */
export function subjectPoseFromEulerDeg(
  yawDeg: number,
  pitchDeg: number,
  rollDeg: number,
  txCm = 0,
  tyCm = 0,
  tzCm = -45
): SubjectHeadPose {
  const ry = yawDeg * DEG2RAD;
  const rx = -pitchDeg * DEG2RAD;
  const rz = rollDeg * DEG2RAD;
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cz = Math.cos(rz), sz = Math.sin(rz);

  // R = Ry(ry) * Rx(rx) * Rz(rz)
  const r00 = cy * cz + sy * sx * sz;
  const r01 = -cy * sz + sy * sx * cz;
  const r02 = sy * cx;
  const r10 = cx * sz;
  const r11 = cx * cz;
  const r12 = -sx;
  const r20 = -sy * cz + cy * sx * sz;
  const r21 = sy * sz + cy * sx * cz;
  const r22 = cy * cx;

  const m = new Float32Array(16);
  m[0] = r00; m[1] = r10; m[2] = r20; m[3] = 0;
  m[4] = r01; m[5] = r11; m[6] = r21; m[7] = 0;
  m[8] = r02; m[9] = r12; m[10] = r22; m[11] = 0;
  m[12] = txCm; m[13] = tyCm; m[14] = tzCm; m[15] = 1;

  return { yawDeg, pitchDeg, rollDeg, txCm, tyCm, tzCm, matrixColMajor: m };
}

/**
 * Parse MediaPipe `facialTransformationMatrixes[0].data` into Subject Space with automatic
 * row-major vs column-major detection and optional landmark-handedness sign guard.
 */
export function parseMediaPipeFacialMatrix(
  rawData: ArrayLike<number> | null | undefined,
  landmarks?: ArrayLike<Vec3Like> | null
): SubjectHeadPose {
  if (!rawData || rawData.length < 16) {
    return estimateSubjectPoseFromLandmarks(landmarks);
  }

  // Auto-detect layout: row-major puts tz at index 11; column-major puts tz at index 14.
  const absRowT = Math.abs(rawData[3]) + Math.abs(rawData[7]) + Math.abs(rawData[11]);
  const absColT = Math.abs(rawData[12]) + Math.abs(rawData[13]) + Math.abs(rawData[14]);
  const isRowMajor = absRowT > absColT + 0.05;

  let r00: number, r01: number, r02: number;
  let r10: number, r11: number, r12: number;
  let r20: number, r21: number, r22: number;
  let txCm: number, tyCm: number, tzCm: number;

  if (isRowMajor) {
    r00 = rawData[0]; r01 = rawData[1]; r02 = rawData[2]; txCm = rawData[3];
    r10 = rawData[4]; r11 = rawData[5]; r12 = rawData[6]; tyCm = rawData[7];
    r20 = rawData[8]; r21 = rawData[9]; r22 = rawData[10]; tzCm = rawData[11];
  } else {
    r00 = rawData[0]; r01 = rawData[4]; r02 = rawData[8]; txCm = rawData[12];
    r10 = rawData[1]; r11 = rawData[5]; r12 = rawData[9]; tyCm = rawData[13];
    r20 = rawData[2]; r21 = rawData[6]; r22 = rawData[10]; tzCm = rawData[14];
  }

  // Landmark handedness cross-check: if nose clearly shifted right in raw image (+yaw), ensure r02 agrees!
  if (landmarks && landmarks.length >= 468) {
    const lmPose = estimateSubjectPoseFromLandmarks(landmarks);
    const matYawDeg = Math.atan2(r02, r22) * RAD2DEG;
    if (Math.abs(lmPose.yawDeg) > 10 && Math.abs(matYawDeg) > 8 && Math.sign(lmPose.yawDeg) !== Math.sign(matYawDeg)) {
      // Matrix was stored transposed relative to expected layout -> transpose R cleanly!
      const t01 = r01; r01 = r10; r10 = t01;
      const t02 = r02; r02 = r20; r20 = t02;
      const t12 = r12; r12 = r21; r21 = t12;
    }
  }

  // Extract YXZ Euler consistent with R = Ry(yaw) * Rx(-pitch) * Rz(roll)
  const rx = Math.asin(clampVal(-r12, -1, 1));
  const ry = Math.atan2(r02, r22);
  const rz = Math.atan2(r10, r11);

  const m = new Float32Array(16);
  m[0] = r00; m[1] = r10; m[2] = r20; m[3] = 0;
  m[4] = r01; m[5] = r11; m[6] = r21; m[7] = 0;
  m[8] = r02; m[9] = r12; m[10] = r22; m[11] = 0;
  m[12] = txCm; m[13] = tyCm; m[14] = tzCm; m[15] = 1;

  return {
    yawDeg: Number((ry * RAD2DEG).toFixed(2)),
    pitchDeg: Number((-rx * RAD2DEG).toFixed(2)),
    rollDeg: Number((rz * RAD2DEG).toFixed(2)),
    txCm,
    tyCm,
    tzCm,
    matrixColMajor: m,
  };
}

/** Fallback Subject-Space pose directly from raw unmirrored MediaPipe landmarks. */
export function estimateSubjectPoseFromLandmarks(
  landmarks?: ArrayLike<Vec3Like> | null
): SubjectHeadPose {
  if (!landmarks || landmarks.length < 468) {
    return subjectPoseFromEulerDeg(0, 0, 0);
  }
  const rightEye = landmarks[33]; // subject's right eye (raw u < 0.5)
  const leftEye = landmarks[263]; // subject's left eye (raw u > 0.5)
  const nose = landmarks[1];
  const forehead = landmarks[10];
  const chin = landmarks[152];
  const dx = leftEye.x - rightEye.x;
  const dy = leftEye.y - rightEye.y;
  const interOcular = Math.hypot(dx, dy) || 0.1;
  // Raw image: nose right of eye-midpoint -> subject turned LEFT -> +yawDeg
  const yawDeg = clampVal(((nose.x - 0.5 * (leftEye.x + rightEye.x)) / interOcular) * 65, -80, 80);
  // Raw image: forehead higher -> smaller v; looking up raises nose toward forehead -> +pitchDeg
  const faceH = Math.abs(chin.y - forehead.y) || 0.2;
  const pitchDeg = clampVal((0.55 - (nose.y - forehead.y) / faceH) * 110, -60, 60);
  // Raw image: leaning toward subject's right shoulder drops right eye (larger y) -> dy = left.y - right.y < 0 -> +rollDeg
  const rollDeg = clampVal(-Math.atan2(dy, dx) * RAD2DEG, -60, 60);
  return subjectPoseFromEulerDeg(yawDeg, pitchDeg, rollDeg);
}

/** Convert Subject-Space head pose -> Three.js Viewer Euler (YXZ order) respecting MIRROR_PREVIEW. */
export function subjectPoseToViewerEuler(
  pose: { yawDeg: number; pitchDeg: number; rollDeg: number },
  mirrorPreview = MIRROR_PREVIEW
): { rx: number; ry: number; rz: number } {
  const s = mirrorPreview ? -1 : 1;
  return {
    rx: -pose.pitchDeg * DEG2RAD,
    ry: s * pose.yawDeg * DEG2RAD,
    rz: s * pose.rollDeg * DEG2RAD,
  };
}

/** Convert Subject-Space translation (cm) -> Three.js Viewer offset respecting MIRROR_PREVIEW. */
export function subjectTranslationToViewer(
  txCm: number,
  tyCm: number,
  tzCm: number,
  scale: number,
  mirrorPreview = MIRROR_PREVIEW
): { tx: number; ty: number; tz: number } {
  return {
    tx: (mirrorPreview ? -txCm : txCm) * scale,
    ty: tyCm * scale,
    tz: (tzCm + 45.0) * scale * 0.35,
  };
}

export function subjectPointToViewer(p: Vec3Like, mirrorPreview = MIRROR_PREVIEW): Vec3Like {
  return { x: mirrorPreview ? -p.x : p.x, y: p.y, z: p.z };
}

export function viewerPointToSubject(p: Vec3Like, mirrorPreview = MIRROR_PREVIEW): Vec3Like {
  return { x: mirrorPreview ? -p.x : p.x, y: p.y, z: p.z };
}

/**
 * Expected X sign on screen (-1 = screen left, +1 = screen right, 0 = midline) for a Subject-Space ARKit channel.
 * Subject Left (+X_subj) appears on screen LEFT (-1) when MIRROR_PREVIEW=true, screen RIGHT (+1) when false.
 */
export function expectedViewerSideSignForSubjectChannel(
  arkitName: string,
  mirrorPreview = MIRROR_PREVIEW
): -1 | 1 | 0 {
  if (arkitName.endsWith('Left') || arkitName.endsWith('_L')) {
    return mirrorPreview ? -1 : 1;
  }
  if (arkitName.endsWith('Right') || arkitName.endsWith('_R')) {
    return mirrorPreview ? 1 : -1;
  }
  return 0;
}

/** Swap Left/Right suffix on an ARKit blendshape name. */
export function swapArkitLeftRightName(arkitName: string): string {
  if (arkitName.endsWith('Left')) return arkitName.slice(0, -4) + 'Right';
  if (arkitName.endsWith('Right')) return arkitName.slice(0, -5) + 'Left';
  if (arkitName.endsWith('_L')) return arkitName.slice(0, -2) + '_R';
  if (arkitName.endsWith('_R')) return arkitName.slice(0, -2) + '_L';
  return arkitName;
}

/**
 * Decide whether morph target Left/Right names must be swapped when binding ARKit Subject-Space
 * scores onto a Three.js head mesh.
 * - If the loaded head geometry is anatomical (+X = subject left) AND has ALREADY been X-mirrored
 *   when MIRROR_PREVIEW=true, then `_L` already sits on screen-left (-X) -> NO name swap needed!
 * - If the loaded head geometry is anatomical and NOT X-mirrored while MIRROR_PREVIEW=true -> swap!
 */
export function shouldSwapMorphLeftRight(params: {
  morphsAreSubjectAnatomical: boolean;
  geometryMirroredForPreview: boolean;
  mirrorPreview?: boolean;
}): boolean {
  const mirror = params.mirrorPreview ?? MIRROR_PREVIEW;
  const effectiveMorphInMirrorSpace = params.morphsAreSubjectAnatomical
    ? params.geometryMirroredForPreview
    : !params.geometryMirroredForPreview;
  return mirror !== effectiveMorphInMirrorSpace;
}

/**
 * Compute Viewer-Space normalized gaze (gazeX in [-1, 1], +1 = screen right; gazeY in [-1, 1], +1 = screen up)
 * for a given subject anatomical eye ('left' or 'right') from raw unmirrored iris landmarks (468-477).
 */
export function computeSubjectEyeGazeInViewer(
  landmarks: ArrayLike<Vec3Like> | null | undefined,
  videoAspect: number,
  subjectEye: 'left' | 'right',
  mirrorPreview = MIRROR_PREVIEW
): { gazeX: number; gazeY: number } | null {
  if (!landmarks || landmarks.length < 478) return null;
  const aspect = videoAspect > 0.3 && videoAspect < 4 ? videoAspect : 16 / 9;
  // MediaPipe raw landmarks: subject RIGHT eye = 33(outer), 133(inner), 159(up), 145(lo), iris 468..472
  //                          subject LEFT  eye = 263(outer), 362(inner), 386(up), 374(lo), iris 473..477
  const outer = landmarks[subjectEye === 'right' ? 33 : 263];
  const inner = landmarks[subjectEye === 'right' ? 133 : 362];
  const upper = landmarks[subjectEye === 'right' ? 159 : 386];
  const lower = landmarks[subjectEye === 'right' ? 145 : 374];
  const irisStart = subjectEye === 'right' ? 468 : 473;
  if (!outer || !inner || !upper || !lower || !landmarks[irisStart]) return null;

  let irX = 0, irY = 0;
  for (let k = 0; k < 5; k++) {
    irX += landmarks[irisStart + k].x;
    irY += landmarks[irisStart + k].y;
  }
  irX *= 0.2; irY *= 0.2;

  const midX = (outer.x + inner.x) * 0.5;
  const midY = (outer.y + inner.y) * 0.35 + (upper.y + lower.y) * 0.15;
  const eyeW = Math.max(0.012, Math.hypot((inner.x - outer.x) * aspect, inner.y - outer.y));
  const eyeH = Math.max(eyeW * 0.32, Math.hypot((upper.x - lower.x) * aspect, upper.y - lower.y));

  // Raw image: +dx moves toward subject's LEFT (screen right if unmirrored, screen left if mirrored)
  const rawDx = (irX - midX) * aspect;
  const rawDy = -(irY - midY);
  const viewerDx = mirrorPreview ? -rawDx : rawDx;
  return {
    gazeX: clampVal(viewerDx / (eyeW * 0.28), -1, 1),
    gazeY: clampVal(rawDy / (eyeH * 0.42), -1, 1),
  };
}

/**
 * Compute Viewer-Space normalized gaze from Subject-Space ARKit eyeLook blendshapes.
 * Subject's LEFT eye: eyeLookInLeft moves pupil medially toward subject's RIGHT (-X_subj -> +X_view when mirrored!).
 * Subject's RIGHT eye: eyeLookOutRight moves pupil laterally toward subject's RIGHT (-X_subj -> +X_view when mirrored!).
 */
export function computeBlendshapeEyeGazeInViewer(
  bs: Record<string, number>,
  subjectEye: 'left' | 'right',
  mirrorPreview = MIRROR_PREVIEW
): { gazeX: number; gazeY: number } {
  const s = mirrorPreview ? -1 : 1;
  // Subject-space +X gaze = looking toward subject's LEFT
  const subjGazeX =
    subjectEye === 'left'
      ? (bs.eyeLookOutLeft ?? 0) - (bs.eyeLookInLeft ?? 0)
      : (bs.eyeLookInRight ?? 0) - (bs.eyeLookOutRight ?? 0);
  const subjGazeY =
    subjectEye === 'left'
      ? (bs.eyeLookUpLeft ?? 0) - (bs.eyeLookDownLeft ?? 0)
      : (bs.eyeLookUpRight ?? 0) - (bs.eyeLookDownRight ?? 0);
  return {
    gazeX: clampVal(s * subjGazeX, -1, 1),
    gazeY: clampVal(subjGazeY, -1, 1),
  };
}

/**
 * Perspective-project a 3D point in SUBJECT SPACE onto RAW UNMIRRORED IMAGE UV [0..1]
 * using the frame's own Subject-Space pose and pinhole camera intrinsics.
 */
export function projectSubjectPointToRawImage(
  pSubj: Vec3Like,
  pose: SubjectHeadPose,
  intrinsics: CameraIntrinsicsNorm,
  camDistUnits = 4.2
): { u: number; v: number; depth: number; camX: number; camY: number; camZ: number } {
  const m = pose.matrixColMajor;
  const rx = m[0] * pSubj.x + m[4] * pSubj.y + m[8] * pSubj.z;
  const ry = m[1] * pSubj.x + m[5] * pSubj.y + m[9] * pSubj.z;
  const rz = m[2] * pSubj.x + m[6] * pSubj.y + m[10] * pSubj.z;
  const depth = Math.max(0.25, camDistUnits - rz);
  const u = intrinsics.cx + (rx / depth) * intrinsics.fx;
  const v = intrinsics.cy - (ry / depth) * intrinsics.fy;
  return { u, v, depth, camX: rx, camY: ry, camZ: rz };
}
