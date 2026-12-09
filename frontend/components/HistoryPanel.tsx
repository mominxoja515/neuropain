'use client';

import React, { useMemo, useState } from 'react';
import {
  Download,
  Eye,
  FileSpreadsheet,
  History,
  Loader2,
  Search,
  Trash2,
} from 'lucide-react';
import { DiagnosticResult, Language, ThemeMode } from '@/types/diagnostic';
import { TRANSLATIONS } from '@/lib/translations';
import { exportDiagnosticToCSV, exportHistoryRecordToPDF } from './ReportPanel';

interface HistoryPanelProps {
  records: DiagnosticResult[];
  lang: Language;
  theme: ThemeMode;
  onSelectRecord: (rec: DiagnosticResult) => void;
  onDeleteRecord: (id: string) => void;
  onClearHistory: () => void;
}

export default function HistoryPanel({
  records,
  lang,
  theme,
  onSelectRecord,
  onDeleteRecord,
  onClearHistory,
}: HistoryPanelProps) {
  const t = TRANSLATIONS[lang];
  const isDark = theme === 'dark';
  const [query, setQuery] = useState('');
  const [downloadingId, setDownloadingId] = useState<string | null>(null);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return records;
    return records.filter(
      (r) =>
        r.patientName.toLowerCase().includes(q) ||
        r.id.toLowerCase().includes(q) ||
        r.triageLevel.toLowerCase().includes(q)
    );
  }, [records, query]);

  const handleDownloadPdf = async (rec: DiagnosticResult) => {
    setDownloadingId(rec.id);
    try {
      await exportHistoryRecordToPDF(rec, lang, theme);
    } finally {
      setDownloadingId(null);
    }
  };

  return (
    <div
      className={`rounded-2xl border p-5 transition-colors ${
        isDark
          ? 'border-medtech-border bg-medtech-panel/90 text-slate-100 shadow-xl'
          : 'border-[#CBD5E1] bg-[#FFFFFF] text-[#0F172A] shadow-hospital'
      }`}
    >
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <History className={`h-5 w-5 ${isDark ? 'text-cyan-400' : 'text-[#0284C7]'}`} />
            <h2 className="text-lg font-extrabold">{t.history.title}</h2>
          </div>
          <p
            className={`mt-0.5 text-xs font-medium ${
              isDark ? 'text-slate-400' : 'text-[#334155]'
            }`}
          >
            {t.history.subtitle}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search
              className={`pointer-events-none absolute left-3 top-2.5 h-3.5 w-3.5 ${
                isDark ? 'text-slate-400' : 'text-[#334155]'
              }`}
            />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={t.history.searchPlaceholder}
              className={`rounded-xl border py-1.5 pl-8 pr-3 text-xs font-medium outline-none transition ${
                isDark
                  ? 'border-slate-700 bg-slate-950 text-white focus:border-cyan-500'
                  : 'border-[#CBD5E1] bg-[#F8FAFC] text-[#0F172A] focus:border-[#0284C7] focus:bg-[#FFFFFF]'
              }`}
            />
          </div>

          {records.length > 0 && (
            <>
              <button
                type="button"
                onClick={() => exportDiagnosticToCSV(filtered, 'NeuroPainAI_Patient_History.csv')}
                className={`flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-bold transition ${
                  isDark
                    ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-400 hover:bg-emerald-500/20'
                    : 'border-[#16A34A]/45 bg-[#DCFCE7] text-[#15803D] hover:bg-[#BBF7D0]'
                }`}
              >
                <FileSpreadsheet className="h-3.5 w-3.5" />
                <span>{t.history.exportAllCsv}</span>
              </button>

              <button
                type="button"
                onClick={onClearHistory}
                className={`flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-bold transition ${
                  isDark
                    ? 'border-rose-500/40 bg-rose-500/10 text-rose-400 hover:bg-rose-500/20'
                    : 'border-[#DC2626]/45 bg-[#FEE2E2] text-[#B91C1C] hover:bg-[#FECACA]'
                }`}
              >
                <Trash2 className="h-3.5 w-3.5" />
                <span>{t.history.clearAll}</span>
              </button>
            </>
          )}
        </div>
      </div>

      {filtered.length === 0 ? (
        <div
          className={`rounded-xl border border-dashed py-14 text-center text-sm font-medium ${
            isDark
              ? 'border-slate-700/50 text-slate-400'
              : 'border-[#CBD5E1] bg-[#F8FAFC] text-[#334155]'
          }`}
        >
          {t.history.empty}
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr
                className={`border-b text-[11px] font-extrabold uppercase tracking-wider ${
                  isDark
                    ? 'border-slate-700/40 text-slate-400'
                    : 'border-[#CBD5E1] text-[#334155]'
                }`}
              >
                <th className="py-2.5 pr-3">{t.history.columns.date}</th>
                <th className="px-3 py-2.5">{t.history.columns.patient}</th>
                <th className="px-3 py-2.5">{t.history.columns.triage}</th>
                <th className="px-3 py-2.5">{t.history.columns.primaryMetric}</th>
                <th className="px-3 py-2.5">{t.history.columns.engine}</th>
                <th className="py-2.5 pl-3 text-right">{t.history.columns.actions}</th>
              </tr>
            </thead>
            <tbody
              className={`divide-y ${
                isDark ? 'divide-slate-800' : 'divide-[#E2E8F0]'
              }`}
            >
              {filtered.map((rec) => {
                const badgeCls =
                  rec.triageLevel === 'urgent'
                    ? isDark
                      ? 'bg-rose-500/20 text-rose-300'
                      : 'border border-[#FCA5A5] bg-[#FEE2E2] text-[#991B1B]'
                    : rec.triageLevel === 'attention'
                    ? isDark
                      ? 'bg-amber-500/20 text-amber-300'
                      : 'border border-[#FCD34D] bg-[#FEF3C7] text-[#92400E]'
                    : rec.triageLevel === 'stable'
                    ? isDark
                      ? 'bg-cyan-500/15 text-cyan-300'
                      : 'border border-[#BAE6FD] bg-[#E0F2FE] text-[#0369A1]'
                    : isDark
                    ? 'bg-emerald-500/15 text-emerald-300'
                    : 'border border-[#86EFAC] bg-[#DCFCE7] text-[#15803D]';

                const isBusyPdf = downloadingId === rec.id;

                return (
                  <tr
                    key={rec.id}
                    className={
                      isDark ? 'hover:bg-slate-800/40' : 'hover:bg-[#F8FAFC]'
                    }
                  >
                    <td
                      className={`py-3 pr-3 font-mono text-[11px] font-medium ${
                        isDark ? 'text-slate-300' : 'text-[#334155]'
                      }`}
                    >
                      {new Date(rec.timestamp).toLocaleString()}
                    </td>
                    <td className="px-3 py-3 font-extrabold">{rec.patientName}</td>
                    <td className="px-3 py-3">
                      <span
                        className={`inline-block rounded-full px-2.5 py-0.5 text-[10px] font-extrabold uppercase ${badgeCls}`}
                      >
                        {t.triage.levels[rec.triageLevel]} ({rec.wellnessScore} / 100)
                      </span>
                    </td>
                    <td className="px-3 py-3 font-mono text-[11px] font-bold">
                      {[
                        `${rec.bioAge?.ageRangeLabel || `${rec.bioAge?.ageLow ?? 17}–${rec.bioAge?.ageHigh ?? 19}`}y (${rec.bioAge?.vitalityScore ?? 90}%)`,
                        rec.executedModules?.jawTmj && rec.jawTMJ
                          ? `Jaw ${rec.jawTMJ.chinDeviationPct.toFixed(1)}%`
                          : null,
                        rec.executedModules?.handTremor && rec.handTremor
                          ? `Hand ${rec.handTremor.stabilityScore}/100`
                          : null,
                        rec.executedModules?.faceSymmetry && rec.asymmetry
                          ? `Sym Δ${rec.asymmetry.overallAsymmetryPct.toFixed(1)}%`
                          : null,
                        rec.executedModules?.vitalsStress && rec.cardioSkin
                          ? `${rec.cardioSkin.heartRateBpm} BPM`
                          : null,
                        rec.executedModules?.eyesPupils && rec.ocular
                          ? `Gaze ${rec.ocular.gazeStabilityPct}%`
                          : null,
                      ]
                        .filter(Boolean)
                        .slice(0, 4)
                        .join(' • ')}
                    </td>
                    <td
                      className={`px-3 py-3 font-mono text-[11px] font-semibold ${
                        isDark ? 'text-slate-400' : 'text-[#334155]'
                      }`}
                    >
                      {rec.engineSource === 'py-feat-hybrid' ? 'Py-Feat Hybrid' : 'MediaPipe'}
                    </td>
                    <td className="py-3 pl-3 text-right">
                      <div className="inline-flex flex-wrap items-center justify-end gap-1.5">
                        {/* 1. Open Report */}
                        <button
                          type="button"
                          onClick={() => onSelectRecord(rec)}
                          className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-xs font-bold transition ${
                            isDark
                              ? 'border-cyan-500/40 bg-cyan-500/15 text-cyan-300 hover:bg-cyan-500/25'
                              : 'border-[#0284C7] bg-[#E0F2FE] text-[#0369A1] hover:bg-[#BAE6FD]'
                          }`}
                        >
                          <Eye className="h-3.5 w-3.5" />
                          <span>{t.history.openReport}</span>
                        </button>

                        {/* 2. Download PDF */}
                        <button
                          type="button"
                          disabled={isBusyPdf}
                          onClick={() => handleDownloadPdf(rec)}
                          className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-xs font-bold transition disabled:opacity-50 ${
                            isDark
                              ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300 hover:bg-emerald-500/25'
                              : 'border-[#0D9488] bg-[#CCFBF1] text-[#0F766E] hover:bg-[#99F6E4]'
                          }`}
                        >
                          {isBusyPdf ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          ) : (
                            <Download className="h-3.5 w-3.5" />
                          )}
                          <span>{t.history.downloadPdf}</span>
                        </button>

                        {/* 3. Delete Single Record */}
                        <button
                          type="button"
                          title={t.history.deleteRecord}
                          onClick={() => onDeleteRecord(rec.id)}
                          className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-xs font-bold transition ${
                            isDark
                              ? 'border-rose-500/40 bg-rose-500/10 text-rose-400 hover:bg-rose-500/25'
                              : 'border-[#FCA5A5] bg-[#FEE2E2] text-[#B91C1C] hover:bg-[#FECACA]'
                          }`}
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                          <span className="hidden xl:inline">{t.history.deleteRecord}</span>
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
