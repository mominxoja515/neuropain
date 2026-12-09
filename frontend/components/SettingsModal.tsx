'use client';

import React, { useEffect, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  KeyRound,
  Loader2,
  PlugZap,
  ShieldCheck,
  Unplug,
  X,
} from 'lucide-react';
import { Language, LLMSettings, ThemeMode } from '@/types/diagnostic';
import { TRANSLATIONS } from '@/lib/translations';
import { autoConnectApiKey, previewKeyProviderLabel } from '@/lib/llmClient';

interface SettingsModalProps {
  isOpen: boolean;
  lang: Language;
  theme: ThemeMode;
  settings: LLMSettings;
  onSave: (next: LLMSettings, showConnectedToast?: boolean) => void;
  onDisconnect: () => void;
  onClose: () => void;
}

export default function SettingsModal({
  isOpen,
  lang,
  theme,
  settings,
  onSave,
  onDisconnect,
  onClose,
}: SettingsModalProps) {
  const t = TRANSLATIONS[lang];
  const isDark = theme === 'dark';

  const [apiKey, setApiKey] = useState<string>(settings.apiKey || '');
  const [connecting, setConnecting] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    if (!isOpen) return;
    setApiKey(settings.apiKey || '');
    setErrorMsg(null);
    setConnecting(false);
  }, [isOpen, settings.apiKey]);

  if (!isOpen) return null;

  const detectedBadge = previewKeyProviderLabel(apiKey);

  const handleConnectAndSave = async () => {
    const cleanKey = apiKey.trim();
    if (!cleanKey) {
      setErrorMsg(t.settings.enterKeyFirst);
      return;
    }

    setConnecting(true);
    setErrorMsg(null);

    const res = await autoConnectApiKey(cleanKey);
    setConnecting(false);

    if (res.ok && res.modelUsed) {
      onSave(
        {
          provider: res.provider || 'auto',
          providerLabel: res.providerLabel || detectedBadge || 'AI',
          apiKey: cleanKey,
          model: res.modelUsed,
        },
        true
      );
      onClose();
    } else {
      setErrorMsg(res.errorReason || t.settings.testFailed);
    }
  };

  const handleDisconnect = () => {
    setApiKey('');
    setErrorMsg(null);
    onDisconnect();
    onClose();
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/65 p-4 backdrop-blur-sm">
      <div
        className={`w-full max-w-md rounded-2xl border p-6 transition-colors ${
          isDark
            ? 'border-cyan-500/30 bg-slate-900 text-slate-100 shadow-2xl'
            : 'border-[#CBD5E1] bg-[#FFFFFF] text-[#0F172A] shadow-2xl'
        }`}
      >
        {/* Header */}
        <div className="flex items-start justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <div
              className={`flex h-9 w-9 items-center justify-center rounded-xl ${
                isDark ? 'bg-cyan-500/15 text-cyan-400' : 'bg-[#E0F2FE] text-[#0284C7]'
              }`}
            >
              <KeyRound className="h-4 w-4" />
            </div>
            <div>
              <h3 className="text-base font-extrabold">{t.settings.title}</h3>
              {settings.apiKey && (
                <span
                  className={`inline-flex items-center gap-1 text-[11px] font-bold ${
                    isDark ? 'text-emerald-400' : 'text-[#16A34A]'
                  }`}
                >
                  <CheckCircle2 className="h-3 w-3" />
                  {t.settings.connectedBadge}: {settings.model}
                </span>
              )}
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            className={`rounded-lg p-1.5 transition ${
              isDark
                ? 'text-slate-400 hover:bg-slate-800 hover:text-white'
                : 'text-[#334155] hover:bg-slate-100 hover:text-[#0F172A]'
            }`}
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <p
          className={`mt-2.5 text-xs leading-relaxed ${
            isDark ? 'text-slate-300' : 'text-[#334155]'
          }`}
        >
          {t.settings.subtitle}
        </p>

        {/* Single Universal API Key Input (Zero Manual Provider or Model Selection) */}
        <div className="mt-4 space-y-3">
          <div>
            <div className="mb-1.5 flex items-center justify-between gap-2">
              <label className="text-xs font-extrabold">{t.settings.apiKeyLabel}</label>
              {detectedBadge && (
                <span
                  className={`rounded-full px-2.5 py-0.5 font-mono text-[10px] font-bold ${
                    isDark
                      ? 'border border-cyan-500/40 bg-cyan-500/15 text-cyan-300'
                      : 'border border-[#0284C7]/40 bg-[#E0F2FE] text-[#0369A1]'
                  }`}
                >
                  {detectedBadge}
                </span>
              )}
            </div>

            <input
              type="password"
              value={apiKey}
              onChange={(e) => {
                setApiKey(e.target.value);
                setErrorMsg(null);
              }}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !connecting) {
                  handleConnectAndSave();
                }
              }}
              placeholder={t.settings.apiKeyPlaceholder}
              className={`w-full rounded-xl border px-3.5 py-2.5 font-mono text-xs outline-none transition ${
                isDark
                  ? 'border-slate-700 bg-slate-950 text-white focus:border-cyan-500'
                  : 'border-[#CBD5E1] bg-[#F8FAFC] text-[#0F172A] focus:border-[#0284C7] focus:bg-[#FFFFFF]'
              }`}
            />
            <p
              className={`mt-1.5 text-[11px] font-medium leading-snug ${
                isDark ? 'text-slate-400' : 'text-[#334155]'
              }`}
            >
              {t.settings.autoDetectHint}
            </p>
          </div>

          {errorMsg && (
            <div
              className={`flex items-start gap-2 rounded-xl border p-3 text-xs font-semibold ${
                isDark
                  ? 'border-rose-500/50 bg-rose-500/15 text-rose-300'
                  : 'border-[#DC2626]/40 bg-[#FEE2E2] text-[#991B1B]'
              }`}
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span className="break-words">{errorMsg}</span>
            </div>
          )}

          {/* Privacy Guarantee */}
          <div
            className={`flex items-start gap-2 rounded-xl border p-3 text-[11px] font-medium ${
              isDark
                ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                : 'border-[#16A34A]/35 bg-[#DCFCE7]/70 text-[#15803D]'
            }`}
          >
            <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{t.settings.privacyNote}</span>
          </div>
        </div>

        {/* Footer Actions: ONLY Disconnect ("Uzish") & Save & Connect ("Ulash va Saqlash") */}
        <div className="mt-5 flex items-center justify-between gap-2.5">
          {settings.apiKey ? (
            <button
              type="button"
              disabled={connecting}
              onClick={handleDisconnect}
              className={`flex items-center gap-1.5 rounded-xl border px-3.5 py-2.5 text-xs font-bold transition ${
                isDark
                  ? 'border-rose-500/45 bg-rose-500/10 text-rose-400 hover:bg-rose-500/20'
                  : 'border-[#DC2626]/45 bg-[#FEE2E2] text-[#B91C1C] hover:bg-[#FECACA]'
              }`}
            >
              <Unplug className="h-3.5 w-3.5" />
              <span>{t.settings.disconnect}</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={onClose}
              className={`rounded-xl border px-3.5 py-2.5 text-xs font-bold transition ${
                isDark
                  ? 'border-slate-700 text-slate-300 hover:bg-slate-800'
                  : 'border-[#CBD5E1] bg-[#F8FAFC] text-[#334155] hover:bg-slate-200'
              }`}
            >
              {t.settings.close}
            </button>
          )}

          <button
            type="button"
            disabled={connecting}
            onClick={handleConnectAndSave}
            className="flex flex-1 items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-[#0284C7] to-[#0D9488] px-5 py-2.5 text-xs font-extrabold text-white shadow-lg transition hover:brightness-110 disabled:opacity-60"
          >
            {connecting ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                <span>{t.settings.connecting}</span>
              </>
            ) : (
              <>
                <PlugZap className="h-4 w-4" />
                <span>{t.settings.connectAndSave}</span>
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  );
}
