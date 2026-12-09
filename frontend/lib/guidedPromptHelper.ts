'use client';

import type { Language, Point3D, StageKey } from '@/types/diagnostic';
import type { AvatarFramePoseId } from '@/lib/avatar/enrollment';

export const GUIDED_MIN_ONSCREEN_SEC = 2.5;
export const GUIDED_POSE_HOLD_SEC = 1.0;
export const GUIDED_SUCCESS_FLASH_MS = 550;

export interface LiveCheckChip {
  id: 'lighting' | 'centered' | 'distance' | 'still';
  label: string;
  ok: boolean;
  reason?: string;
}

export function prefersReducedMotion(): boolean {
  if (typeof window === 'undefined' || !window.matchMedia) return false;
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

/** Speak instruction ONLY when user explicitly toggled voice ON AND a matching uz/ru/en voice exists. */
export function speakGuidedPrompt(text: string, lang: Language, enabled: boolean): void {
  if (!enabled || typeof window === 'undefined' || !('speechSynthesis' in window)) return;
  try {
    const voices = window.speechSynthesis.getVoices();
    if (!voices || voices.length === 0) return;
    const prefix = lang === 'ru' ? 'ru' : lang === 'uz' ? 'uz' : 'en';
    const match = voices.find((v) => v.lang.toLowerCase().startsWith(prefix));
    if (!match) return; // Strict rule: speak only when a real Uzbek/Russian (or English) voice exists!
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.voice = match;
    utter.lang = match.lang;
    utter.rate = 0.98;
    window.speechSynthesis.speak(utter);
  } catch {}
}

export function stopGuidedSpeech(): void {
  if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
  try {
    window.speechSynthesis.cancel();
  } catch {}
}

/** Evaluate 4 WCAG-AA live check chips: lighting, face centered, distance, and stillness. */
export function evaluateLiveCheckChips(params: {
  faceDetected: boolean;
  landmarks: Point3D[];
  lightingOk: boolean;
  meanLuminance: number;
  isStill: boolean;
  allowHeadTurn?: boolean;
}): LiveCheckChip[] {
  const { faceDetected, landmarks, lightingOk, meanLuminance, isStill, allowHeadTurn = false } = params;
  if (!faceDetected || landmarks.length < 468) {
    return [
      { id: 'lighting', label: "yorug'lik yetarli", ok: false, reason: "Yuz topilmadi — kameraga qarang" },
      { id: 'centered', label: 'yuz markazda', ok: false, reason: "Yuzingizni oval ichiga joylashtiring" },
      { id: 'distance', label: "masofa to'g'ri", ok: false, reason: "Kameradan 45–60 sm masofada o'tiring" },
      { id: 'still', label: 'harakatsiz', ok: false, reason: "Boshni qimirlatmay turing" },
    ];
  }

  let minX = 1, maxX = 0, minY = 1, maxY = 0;
  for (let i = 0; i < 468; i++) {
    const p = landmarks[i];
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const faceH = maxY - minY;

  const lightOk = lightingOk && meanLuminance >= 50 && meanLuminance <= 238;
  const lightReason =
    meanLuminance < 50
      ? "Yorug'lik kam — yuzingizga yorug'lik tushiring"
      : meanLuminance > 238
      ? "Juda yorqin — chiroqdan sal chetroq o'tiring"
      : "Yorug'lik notekis — oldingizdan yoriting";

  const centeredOk = cx >= 0.30 && cx <= 0.70 && cy >= 0.24 && cy <= 0.76;
  const centerReason =
    cx < 0.30 ? "Biroz chapga suriling" : cx > 0.70 ? "Biroz o'ngga suriling" : "Yuzingizni oval markaziga oling";

  const distOk = faceH >= 0.24 && faceH <= 0.70;
  const distReason = faceH < 0.24 ? "Kameraga biroz yaqinroq keling" : "Kameradan biroz uzoqroq o'tiring";

  const stillChipOk = allowHeadTurn ? true : isStill;
  return [
    { id: 'lighting', label: "yorug'lik yetarli", ok: lightOk, reason: lightOk ? undefined : lightReason },
    { id: 'centered', label: 'yuz markazda', ok: centeredOk, reason: centeredOk ? undefined : centerReason },
    { id: 'distance', label: "masofa to'g'ri", ok: distOk, reason: distOk ? undefined : distReason },
    { id: 'still', label: 'harakatsiz', ok: stillChipOk, reason: stillChipOk ? undefined : "Boshni bir lahza qimirlatmang" },
  ];
}

/** Condition detector for guided personal-avatar enrollment poses (advances only when held 1.0 s). */
export function isEnrollmentPoseSatisfied(
  poseId: AvatarFramePoseId,
  yaw: number,
  pitch: number,
  bs: Record<string, number>,
  stillOk: boolean
): boolean {
  const smile = 0.5 * ((bs.mouthSmileLeft ?? 0) + (bs.mouthSmileRight ?? 0));
  const browUp = (bs.browInnerUp ?? 0) + 0.5 * ((bs.browOuterUpLeft ?? 0) + (bs.browOuterUpRight ?? 0));
  const frown = 0.5 * ((bs.browDownLeft ?? 0) + (bs.browDownRight ?? 0));
  const squint = 0.5 * ((bs.eyeSquintLeft ?? 0) + (bs.eyeSquintRight ?? 0)) + 0.35 * ((bs.eyeBlinkLeft ?? 0) + (bs.eyeBlinkRight ?? 0));
  const jawOpen = bs.jawOpen ?? 0;
  const pucker = Math.max(bs.mouthPucker ?? 0, bs.mouthFunnel ?? 0);
  const cheekPuff = bs.cheekPuff ?? 0;
  const suck = 0.5 * ((bs.mouthRollUpper ?? 0) + (bs.mouthRollLower ?? 0)) + (bs.mouthPucker ?? 0) * 0.4;

  switch (poseId) {
    case 'neutral':
    case 'yaw_0':
      return Math.abs(yaw) <= 13 && Math.abs(pitch) <= 13 && jawOpen < 0.14 && smile < 0.25 && stillOk;
    case 'turn_left':
      return yaw >= 14; // +yawDeg = subject turns LEFT (per coords.ts)
    case 'turn_right':
      return yaw <= -14; // -yawDeg = subject turns RIGHT (per coords.ts)
    case 'turn_up':
      return pitch >= 8;
    case 'turn_down':
      return pitch <= -8;
    case 'smile_teeth':
      return smile >= 0.35;
    case 'brows_up':
      return browUp >= 0.38;
    case 'frown':
      return frown >= 0.30;
    case 'eyes_squeezed':
      return squint >= 0.38;
    case 'mouth_open':
      return jawOpen >= 0.30;
    case 'pucker':
      return pucker >= 0.32;
    case 'puff_both':
    case 'puff_left':
    case 'puff_right':
      return cheekPuff >= 0.24 || pucker >= 0.26;
    case 'suck_both':
      return suck >= 0.22;
    default:
      return stillOk;
  }
}

/** Condition detector for the 7-stage clinical health scan (never advances on timer alone!). */
export function isHealthScanStageSatisfied(params: {
  stageKey: StageKey;
  yaw: number;
  pitch: number;
  bs: Record<string, number>;
  handLocked: boolean;
  irisGazeAbsX: number;
  stillOk: boolean;
}): boolean {
  const { stageKey, yaw, pitch, bs, handLocked, irisGazeAbsX, stillOk } = params;
  const smile = 0.5 * ((bs.mouthSmileLeft ?? 0) + (bs.mouthSmileRight ?? 0));
  const browUp = (bs.browInnerUp ?? 0) + 0.5 * ((bs.browOuterUpLeft ?? 0) + (bs.browOuterUpRight ?? 0));
  const jawOpen = bs.jawOpen ?? 0;
  const mouthPress = 0.5 * ((bs.mouthPressLeft ?? 0) + (bs.mouthPressRight ?? 0));
  const eyeLookX = Math.max(
    bs.eyeLookOutLeft ?? 0,
    bs.eyeLookOutRight ?? 0,
    bs.eyeLookInLeft ?? 0,
    bs.eyeLookInRight ?? 0
  );

  switch (stageKey) {
    case 'stage1_resting':
      return Math.abs(yaw) <= 16 && Math.abs(pitch) <= 16 && stillOk;
    case 'stage2_vocal':
      return jawOpen >= 0.08 || stillOk;
    case 'stage3_smile':
      return smile >= 0.34;
    case 'stage4_brow':
      return browUp >= 0.34;
    case 'stage5_ocular':
      return irisGazeAbsX >= 0.18 || eyeLookX >= 0.24;
    case 'stage6_jaw_neck':
      return jawOpen >= 0.22 || mouthPress >= 0.18 || Math.abs(yaw) >= 14;
    case 'stage7_hands':
      return handLocked;
    case 'stage8_legs':
      return stillOk && Math.abs(yaw) <= 22;
  }
}

/** Single short, calm, readable sentence for each health scan stage. */
export function getShortScanPrompt(stageKey: StageKey, lang: Language): string {
  const uz: Record<StageKey, string> = {
    stage1_resting: "To'g'riga qarab, tinch va harakatsiz o'tiring.",
    stage2_vocal: "Tinch ovozda \"Aaa...\" deb ayting.",
    stage3_smile: "Keng tabassum qiling va 1 soniya ushlab turing.",
    stage4_brow: "Qoshlaringizni yuqoriga ko'taring.",
    stage5_ocular: "Boshni burmay, ko'zingiz bilan chap va o'ngga qarang.",
    stage6_jaw_neck: "Og'zingizni ochib yoping yoki boshingizni sekin buring.",
    stage7_hands: "Ochiq kaftingizni kamera oldida tutib turing.",
    stage8_legs: "O'tirgan holda tizzangizni ko'taring, yuzingiz kamerada qolsin.",
  };
  const ru: Record<StageKey, string> = {
    stage1_resting: 'Смотрите прямо, сидите спокойно и неподвижно.',
    stage2_vocal: 'Спокойно произнесите «Ааа...».',
    stage3_smile: 'Широко улыбнитесь и удержите 1 секунду.',
    stage4_brow: 'Поднимите брови вверх.',
    stage5_ocular: 'Не поворачивая головы, посмотрите влево и вправо.',
    stage6_jaw_neck: 'Откройте рот или медленно поверните голову.',
    stage7_hands: 'Держите открытую ладонь перед камерой.',
    stage8_legs: 'Поднимите колено, оставляя лицо в кадре.',
  };
  const en: Record<StageKey, string> = {
    stage1_resting: 'Look straight ahead and sit calmly.',
    stage2_vocal: 'Say "Aaa..." in a steady voice.',
    stage3_smile: 'Smile broadly and hold for 1 second.',
    stage4_brow: 'Raise your eyebrows up.',
    stage5_ocular: 'Look left and right with your eyes only.',
    stage6_jaw_neck: 'Open your mouth or slowly turn your head.',
    stage7_hands: 'Hold your open palm steady in front of the camera.',
    stage8_legs: 'Lift one knee gently while keeping your face in view.',
  };
  return lang === 'ru' ? ru[stageKey] : lang === 'en' ? en[stageKey] : uz[stageKey];
}
