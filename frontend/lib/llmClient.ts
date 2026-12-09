import { DiagnosticResult, Language, LLMProvider, LLMSettings } from '@/types/diagnostic';
import {
  generateCombinatorialClinicalReport,
  getPlainDomainSummaries,
} from './clinicalTemplates';

export const STORAGE_LLM_KEY = 'neuropain_llm_settings_v1';
const BACKEND_URL = process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:8000';

export const DEFAULT_MODELS: Record<string, string> = {
  auto: 'auto',
  gemini: 'gemini-2.5-flash',
  vertex_express: 'gemini-2.5-flash',
  openai: 'gpt-4o-mini',
  anthropic: 'claude-3-5-haiku-latest',
  groq: 'llama-3.3-70b-versatile',
  openrouter: 'google/gemini-2.0-flash-exp:free',
  deepseek: 'deepseek-chat',
  mistral: 'mistral-small-latest',
};

const LANG_NAME: Record<Language, string> = {
  uz: 'Uzbek (Oʻzbek tili, sodda va tushunarli xalqona tilda)',
  ru: 'Russian (Русский язык, простыми и тёплыми человеческими словами)',
  en: 'English (warm, simple, everyday plain language)',
};

export function previewKeyProviderLabel(rawKey: string): string | null {
  const k = rawKey.trim();
  if (!k) return null;
  if (k.startsWith('sk-ant-')) return 'Anthropic Claude';
  if (k.startsWith('gsk_')) return 'Groq Cloud';
  if (k.startsWith('sk-or-')) return 'OpenRouter';
  if (k.startsWith('xai-')) return 'xAI Grok';
  if (k.startsWith('csk-')) return 'Cerebras';
  if (k.startsWith('AIza')) return 'Google Gemini';
  if (k.startsWith('AQ.') || k.startsWith('AQ')) return 'Google Gemini / Vertex';
  if (k.startsWith('sk-')) return 'OpenAI / DeepSeek';
  return 'Auto-Discovery AI';
}

function persistSettingsToLocalStorage(settings: LLMSettings) {
  if (typeof window === 'undefined') return;
  try {
    localStorage.setItem(STORAGE_LLM_KEY, JSON.stringify(settings));
  } catch {}
}

export async function autoConnectApiKey(rawKey: string): Promise<{
  ok: boolean;
  provider?: LLMProvider;
  providerLabel?: string;
  modelUsed?: string;
  discoveredCount?: number;
  latencyMs: number;
  errorReason?: string;
}> {
  const apiKey = rawKey.trim();
  const t0 = performance.now();

  if (!apiKey) {
    return { ok: false, latencyMs: 0, errorReason: 'API key is empty.' };
  }

  try {
    const res = await fetch(`${BACKEND_URL}/api/ai-diagnosis`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        mode: 'verify',
        apiKey,
      }),
    });

    const data = await res.json();
    if (res.ok && data?.ok && data?.modelUsed) {
      const verified: LLMSettings = {
        provider: data.provider || 'auto',
        providerLabel: data.providerLabel || previewKeyProviderLabel(apiKey) || 'AI',
        apiKey,
        model: data.modelUsed,
      };
      persistSettingsToLocalStorage(verified);
      return {
        ok: true,
        provider: verified.provider,
        providerLabel: verified.providerLabel,
        modelUsed: data.modelUsed,
        discoveredCount: data.discoveredCount,
        latencyMs: data.latencyMs ?? Math.round(performance.now() - t0),
      };
    }

    return {
      ok: false,
      latencyMs: Math.round(performance.now() - t0),
      errorReason: data?.errorReason || 'API key verification failed.',
    };
  } catch (err: any) {
    return {
      ok: false,
      latencyMs: Math.round(performance.now() - t0),
      errorReason: err?.message || 'Unable to reach AI verification service.',
    };
  }
}

export function buildHumanFriendlyPrompts(
  result: DiagnosticResult,
  lang: Language
): { systemPrompt: string; userPrompt: string } {
  const plain = getPlainDomainSummaries(result, lang);

  const headingsByLang: Record<Language, [string, string, string, string]> = {
    uz: [
      '### 1. Umumiy holatingiz qanday?',
      '### 2. Organizmda nimalar kuzatildi?',
      '### 3. Bugun o‘zingizga qanday yordam berishingiz mumkin?',
      '### 4. Qaysi shifokorga ko‘rinish foydali?',
    ],
    ru: [
      '### 1. Как ваше общее состояние?',
      '### 2. Что наблюдалось в организме?',
      '### 3. Как вы можете помочь себе уже сегодня?',
      '### 4. К какому врачу полезно обратиться?',
    ],
    en: [
      '### 1. How is your overall health today?',
      '### 2. What did we notice in your body?',
      '### 3. How can you help yourself feel better today?',
      '### 4. Which doctor would be helpful to see?',
    ],
  };

  const h = headingsByLang[lang];

  const exec = result.executedModules;
  const plainFindings: Record<string, string> = {
    overall: plain.overallHeadline,
  };
  if (plain.bioAgeText) plainFindings.biologicalAgeAndVitality = plain.bioAgeText;
  if (exec.jawTmj && plain.jawText) plainFindings.jawAndChinAlignment = plain.jawText;
  if (exec.faceSymmetry && plain.neuroText) plainFindings.faceSymmetry = plain.neuroText;
  if ((exec.jawTmj || exec.lowerLimbPain) && plain.painText) {
    plainFindings.painAndMovementComfort = plain.painText;
  }
  if (exec.handTremor && plain.handText) plainFindings.handAndFingerNerves = plain.handText;
  if (exec.vitalsStress && plain.mentalText) plainFindings.stressAndEnergy = plain.mentalText;
  if (exec.vitalsStress && plain.cardioText) plainFindings.heartAndOxygenation = plain.cardioText;
  if (exec.eyesPupils && plain.ocularText) plainFindings.eyesAndScreenFatigue = plain.ocularText;
  if (plain.thermalText) plainFindings.thermalAndPerfusion = plain.thermalText;
  if (plain.lipText) plainFindings.lipAndOralCondition = plain.lipText;
  if (plain.eyelidText) plainFindings.eyelidDynamics = plain.eyelidText;
  if (plain.edemaText) plainFindings.facialEdema = plain.edemaText;
  if (plain.tremorText) plainFindings.tremorAndBalance = plain.tremorText;
  if (plain.microSignalText) {
    plainFindings.microMovementAndReflexAnalysis = plain.microSignalText;
  }
  const triggeredAlerts = (result.physiology?.crossBiomarkers ?? [])
    .filter((cb) => cb.triggered)
    .map((cb) => `${cb.userTitle}: ${cb.userSummary}`);
  if (triggeredAlerts.length) {
    plainFindings.crossBiomarkerInsights = triggeredAlerts.join(' | ');
  }

  const systemPrompt = `You are a warm, caring, experienced Family, Dental-TMJ & Preventive Health Doctor explaining visual biometric scan results to an everyday person with NO medical background.
Respond ENTIRELY in ${LANG_NAME[lang]}.
STRICT RULES:
1. NEVER write confusing medical codes or raw engineering terms in your text (FORBIDDEN words: PSPI, ΔPSPI, AU04, AU06, AU24, FACS, RMSSD, Hz, Anisocoria, Zygomaticus, Frontalis, rPPG, Vibra).
2. STRICT MODULE ISOLATION: ONLY discuss the modules that are ` + "`true`" + ` in ` + "`executedModules`" + ` and present in ` + "`plainPreTranslatedFindings`" + `. NEVER mention, invent, or guess results for untested modules (for example, if ` + "`executedModules.handTremor`" + ` is false, NEVER mention hands, fingers, or tremor; if ` + "`executedModules.lowerLimbPain`" + ` is false, NEVER mention legs, knees, or lower back; if ` + "`executedModules.vitalsStress`" + ` is false, NEVER mention heart rate or pulse; if ` + "`executedModules.eyesPupils`" + ` is false, NEVER mention eye strain).
3. Do NOT wrap your output in code fences or JSON. Use ONLY the exact 4 Markdown headings provided.`;

  const contextPayload = {
    patientName: result.patientName,
    protocolId: result.protocolId,
    executedModules: exec,
    wellnessScoreOutOf100: result.wellnessScore,
    ageRangeYears: result.bioAge.ageRangeLabel || `${result.bioAge.ageLow}–${result.bioAge.ageHigh}`,
    vitalityRestedPct: result.bioAge.vitalityScore,
    plainPreTranslatedFindings: plainFindings,
  };

  const userPrompt = `Write a clear, warm, everyday-language health summary using ONLY these 4 exact headings in ${LANG_NAME[lang]}:

${h[0]}
(2–3 simple, reassuring sentences summarizing overall state for the tested modules only)

${h[1]}
(Simple bullet points covering ONLY the tested modules in plainPreTranslatedFindings — NEVER include untested body parts!)

${h[2]}
(2–4 practical, easy-to-follow home steps strictly tailored to the tested modules only)

${h[3]}
(Name the helpful doctor or dentist specialty in plain words if needed, plus a brief emergency warning)

SCAN CONTEXT:
${JSON.stringify(contextPayload, null, 2)}`;

  return { systemPrompt, userPrompt };
}

export function generateLocalClinicalSynthesis(result: DiagnosticResult, lang: Language): string {
  return generateCombinatorialClinicalReport(result, lang);
}

export async function requestLLMClinicalReport(
  result: DiagnosticResult,
  settings: LLMSettings,
  lang: Language,
  onModelFallback?: (newModel: string, detectedProvider: LLMProvider, providerLabel?: string) => void
): Promise<string> {
  const apiKey = settings.apiKey.trim();
  if (!apiKey) {
    return generateCombinatorialClinicalReport(result, lang);
  }

  const { systemPrompt, userPrompt } = buildHumanFriendlyPrompts(result, lang);

  const res = await fetch(`${BACKEND_URL}/api/ai-diagnosis`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      mode: 'diagnose',
      apiKey,
      preferredProvider: settings.provider || undefined,
      preferredModel: settings.model || undefined,
      lang,
      prompt: userPrompt,
      systemPrompt,
    }),
  });

  const data = await res.json();
  if (!res.ok || !data?.ok || !data?.text) {
    throw new Error(data?.errorReason || 'AI model unavailable');
  }

  const resolvedModel: string = data.modelUsed || settings.model;
  const resolvedProvider: LLMProvider = data.provider || settings.provider || 'auto';
  const resolvedLabel: string | undefined = data.providerLabel || settings.providerLabel;

  if (resolvedModel !== settings.model || resolvedProvider !== settings.provider) {
    persistSettingsToLocalStorage({
      provider: resolvedProvider,
      providerLabel: resolvedLabel,
      apiKey,
      model: resolvedModel,
    });
    onModelFallback?.(resolvedModel, resolvedProvider, resolvedLabel);
  }

  return String(data.text).trim();
}
