'use client';

export type HairPreset = 'bald' | 'short' | 'medium' | 'long' | 'tied_back';

export interface AvatarColors {
  skinLab: [number, number, number];
  skinSrgb: [number, number, number];
  lipSrgb: [number, number, number];
  browSrgb: [number, number, number];
  irisHex: string;
  teethHex: string;
  hairHex: string;
}

export interface AvatarHairProfile {
  preset: HairPreset;
  colorHex: string;
  hairlineY: number;
  lengthRatio: number;
  volumeRatio: number;
  /** Baked real hair pixel atlas (sRGB PNG data URL, flipY=false) */
  hairAtlasPng?: string;
  /** Per-vertex carved visual-hull outward offsets in mm (clamped 0..55 mm) */
  hullOffsetsMm?: number[];
}

export interface PoseCalibrationEntry {
  cheekWidthRatio: number;
  leftCheekZ: number;
  rightCheekZ: number;
  mouthWidthRatio: number;
  jawOpen: number;
  cheekPuff: number;
}

export interface AvatarCalibrationData {
  neutral?: PoseCalibrationEntry;
  smile_teeth?: PoseCalibrationEntry;
  brows_up?: PoseCalibrationEntry;
  frown?: PoseCalibrationEntry;
  eyes_squeezed?: PoseCalibrationEntry;
  mouth_open?: PoseCalibrationEntry;
  pucker?: PoseCalibrationEntry;
  puff_both?: PoseCalibrationEntry;
  suck_both?: PoseCalibrationEntry;
  puff_left?: PoseCalibrationEntry;
  puff_right?: PoseCalibrationEntry;
}

export interface AvatarShapeSpec {
  neutralDeltaI16: number[];
  eyeScale: number;
  eyeSpacingScale: number;
  teethWidthScale: number;
  headWidthScale: number;
  headHeightScale: number;
  jawWidthScale: number;
  neckScale: number;
  eyeProtrusionDeltaMm?: number;
  silhouetteIoU?: number;
  silhouetteIoUFrontal?: number;
  silhouetteIoUYaw30?: number;
}

export interface AvatarProfile {
  version: number;
  name: string;
  createdAt: number;
  updatedAt?: number;
  glassesWarningSkipped?: boolean;
  wearingGlasses?: boolean;
  avatarQuality?: number;
  reprojectionL1?: number;
  reprojectionSsim?: number;
  atlasWarning?: boolean;
  safetyNetFallback?: boolean;
  /** Compact local face descriptor (128-D from face-api or geometric fallback) stored in IndexedDB only */
  descriptor?: number[];
  /** Neutral median 52-ARKit blendshape baseline subtracted at runtime (fixes low stern brows) */
  neutralBlendshapes?: number[];
  /** Neutral resting head pose Euler [rx, ry, rz] subtracted at runtime */
  neutralPoseOffset?: [number, number, number];
  shape: AvatarShapeSpec;
  atlasPng: string;
  atlasSize: number;
  colors: AvatarColors;
  hair: AvatarHairProfile;
  calibration: AvatarCalibrationData;
}

export const AVATAR_PROFILE_VERSION = 3;
export const SAFETY_NET_MAX_REPROJ_L1 = 0.22;
export const SAFETY_NET_MIN_REPROJ_SSIM = 0.55;
export const SAFETY_NET_MIN_SILHOUETTE_IOU = 0.72;
export const SAFETY_NET_MAX_EYE_PEN_MM = 0.05;

/** Compute true Avatar Quality (0..100) from reprojection error, coverage, and silhouette IoU (Part A2). */
export function computeTrueAvatarQuality(params: {
  reprojectionL1: number;
  reprojectionSsim: number;
  coverageFrac: number;
  silhouetteIoU: number;
}): number {
  const l1Score = Math.max(0, Math.min(1, 1 - params.reprojectionL1 / 0.28));
  const ssimScore = Math.max(0, Math.min(1, params.reprojectionSsim));
  const texScore = l1Score * 0.55 + ssimScore * 0.45;
  const covScore = Math.max(0, Math.min(1, params.coverageFrac));
  const shapeScore = params.silhouetteIoU > 0 ? Math.max(0, Math.min(1, params.silhouetteIoU / 0.92)) : 0.72;
  return Math.round(100 * (0.45 * texScore + 0.30 * covScore + 0.25 * shapeScore));
}

/** Safety net gate: personalization replaces generic ARKit head ONLY if it passes quality metrics. */
export function evaluateAvatarSafetyNet(
  profile: AvatarProfile | null,
  eyePenetrationMm = 0
): { pass: boolean; reason: string } {
  if (!profile) return { pass: false, reason: 'Profil mavjud emas' };
  if (eyePenetrationMm > SAFETY_NET_MAX_EYE_PEN_MM) {
    return { pass: false, reason: `Ko'z kesishishi (${eyePenetrationMm.toFixed(2)}mm > 0)` };
  }
  const l1 = profile.reprojectionL1;
  const ssim = profile.reprojectionSsim;
  if (typeof l1 === 'number' && l1 > SAFETY_NET_MAX_REPROJ_L1) {
    return { pass: false, reason: `Reproyeksiya xatosi yuqori (L1=${l1.toFixed(2)})` };
  }
  if (typeof ssim === 'number' && ssim < SAFETY_NET_MIN_REPROJ_SSIM) {
    return { pass: false, reason: `SSIM past (${ssim.toFixed(2)})` };
  }
  const iou = profile.shape?.silhouetteIoU;
  if (typeof iou === 'number' && iou > 0 && iou < SAFETY_NET_MIN_SILHOUETTE_IOU) {
    return { pass: false, reason: `Siluet IoU past (${(iou * 100).toFixed(0)}%)` };
  }
  return { pass: true, reason: '' };
}
const IDB_NAME = 'neuropain_avatars_v1';
const IDB_STORE = 'profiles';
const CONSENT_STORAGE_KEY = 'neuropain_avatar_local_consent_v1';

export function normalizeAvatarKey(name: string): string {
  return name.trim().toLowerCase().replace(/\s+/g, ' ');
}

export function getSavedAvatarConsent(): 'granted' | 'declined' | null {
  if (typeof window === 'undefined') return null;
  try {
    const v = window.localStorage.getItem(CONSENT_STORAGE_KEY);
    return v === 'granted' || v === 'declined' ? v : null;
  } catch {
    return null;
  }
}

export function setSavedAvatarConsent(value: 'granted' | 'declined'): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(CONSENT_STORAGE_KEY, value);
  } catch {}
}

function openAvatarDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  return new Promise((resolve) => {
    try {
      const req = indexedDB.open(IDB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(IDB_STORE)) {
          db.createObjectStore(IDB_STORE, { keyPath: 'key' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

export async function saveAvatarProfile(profile: AvatarProfile): Promise<boolean> {
  const key = normalizeAvatarKey(profile.name);
  if (!key) return false;
  const db = await openAvatarDb();
  if (!db) return false;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(IDB_STORE, 'readwrite');
      tx.objectStore(IDB_STORE).put({ key, profile: { ...profile, updatedAt: Date.now() } });
      tx.oncomplete = () => { db.close(); resolve(true); };
      tx.onerror = () => { db.close(); resolve(false); };
    } catch {
      db.close(); resolve(false);
    }
  });
}

export async function loadAvatarProfile(name: string): Promise<AvatarProfile | null> {
  const key = normalizeAvatarKey(name);
  if (!key) return null;
  const db = await openAvatarDb();
  if (!db) return null;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(IDB_STORE, 'readonly');
      const req = tx.objectStore(IDB_STORE).get(key);
      req.onsuccess = () => {
        db.close();
        const rec = req.result as { key: string; profile?: AvatarProfile } | undefined;
        resolve(rec?.profile && rec.profile.version >= 1 ? rec.profile : null);
      };
      req.onerror = () => { db.close(); resolve(null); };
    } catch {
      db.close(); resolve(null);
    }
  });
}

export async function loadAllAvatarProfiles(): Promise<AvatarProfile[]> {
  const db = await openAvatarDb();
  if (!db) return [];
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(IDB_STORE, 'readonly');
      const req = tx.objectStore(IDB_STORE).getAll();
      req.onsuccess = () => {
        db.close();
        const rows = (req.result as Array<{ key: string; profile?: AvatarProfile }>) || [];
        resolve(rows.map((r) => r.profile).filter((p): p is AvatarProfile => Boolean(p && p.version >= 1)));
      };
      req.onerror = () => { db.close(); resolve([]); };
    } catch {
      db.close(); resolve([]);
    }
  });
}

export async function deleteAvatarProfile(name: string): Promise<boolean> {
  const key = normalizeAvatarKey(name);
  if (!key) return false;
  const db = await openAvatarDb();
  if (!db) return false;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(IDB_STORE, 'readwrite');
      tx.objectStore(IDB_STORE).delete(key);
      tx.oncomplete = () => { db.close(); resolve(true); };
      tx.onerror = () => { db.close(); resolve(false); };
    } catch {
      db.close(); resolve(false);
    }
  });
}

export function exportAvatarProfileJson(profile: AvatarProfile): void {
  if (typeof document === 'undefined' || typeof URL === 'undefined') return;
  const blob = new Blob([JSON.stringify(profile, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  const safeName = normalizeAvatarKey(profile.name).replace(/[^a-z0-9_-]/g, '_') || 'avatar';
  a.href = url;
  a.download = `neuropain_avatar_${safeName}.json`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
