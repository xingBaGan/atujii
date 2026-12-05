import React, { useState } from 'react';
import { Activity, DatabaseZap, RefreshCw, Upload } from 'lucide-react';
import { TauriBridge } from '../api/bridge';
import type { AtujiiApiClient } from '../api/client';
import type { TranslationDict } from '../i18n/translations';
import type { JobRecord, LegacyMigrationReport } from '../types';

interface JobsAndMigratePanelProps {
  api: AtujiiApiClient;
  jobs: JobRecord[];
  t: TranslationDict;
  onRefresh: () => void;
  onNotify: (msg: string) => void;
}

function statusPill(status: JobRecord['status']): string {
  switch (status) {
    case 'succeeded':
      return 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40';
    case 'running':
      return 'bg-cyan-500/20 text-cyan-300 border-cyan-500/40';
    case 'failed':
      return 'bg-rose-500/20 text-rose-300 border-rose-500/40';
    case 'cancelled':
      return 'bg-slate-700/40 text-slate-400 border-slate-600/40';
    default:
      return 'bg-amber-500/20 text-amber-300 border-amber-500/40';
  }
}

export const JobsAndMigratePanel: React.FC<JobsAndMigratePanelProps> = ({
  api,
  jobs,
  t,
  onRefresh,
  onNotify,
}) => {
  const [rawJson, setRawJson] = useState('');
  const [jsonLabel, setJsonLabel] = useState('');
  const [mediaRoot, setMediaRoot] = useState('');
  const [migrating, setMigrating] = useState(false);
  const [report, setReport] = useState<LegacyMigrationReport | null>(null);

  const handlePickViaTauri = async () => {
    const picked = await TauriBridge.pickLegacyJson();
    if (picked) {
      setJsonLabel(picked.path);
      setRawJson(picked.content);
    }
  };

  const handleBrowserUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setJsonLabel(file.name);
    setRawJson(await file.text());
  };

  const handleRunMigration = async () => {
    if (!rawJson.trim()) {
      onNotify('Please pick or load a legacy images.json file first');
      return;
    }
    setMigrating(true);
    try {
      const res = await api.migrateLegacyJson(rawJson, mediaRoot);
      setReport(res);
      onRefresh();
      onNotify(`Migrated ${res.imported} imported, ${res.updated} updated`);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    } finally {
      setMigrating(false);
    }
  };

  return (
    <div className="h-full overflow-y-auto p-6">
      <div className="mx-auto max-w-4xl space-y-6">
        {/* Legacy images.json Migrator */}
        <section className="rounded-2xl border border-studio-border bg-studio-panel p-5">
          <div className="mb-2 flex items-center gap-2">
            <DatabaseZap className="h-5 w-5 text-amber-400" />
            <h2 className="text-sm font-semibold text-slate-100">{t.legacyMigrateTitle}</h2>
          </div>
          <p className="mb-4 text-xs leading-relaxed text-studio-muted">{t.legacyMigrateDesc}</p>

          <div className="grid grid-cols-12 gap-2">
            <div className="col-span-5 flex items-center gap-2">
              {TauriBridge.isDesktop() ? (
                <button
                  type="button"
                  onClick={() => void handlePickViaTauri()}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-studio-border bg-studio-elevated px-3 py-2 text-xs text-slate-200 hover:border-amber-400"
                >
                  <Upload className="h-3.5 w-3.5" />
                  {t.pickJson}
                </button>
              ) : (
                <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-studio-border bg-studio-elevated px-3 py-2 text-xs text-slate-200 hover:border-amber-400">
                  <Upload className="h-3.5 w-3.5" />
                  {t.pickJson}
                  <input
                    type="file"
                    accept=".json,application/json"
                    onChange={(e) => void handleBrowserUpload(e)}
                    className="hidden"
                  />
                </label>
              )}
              <span className="truncate font-mono text-[11px] text-slate-400">
                {jsonLabel || 'images.json'}
              </span>
            </div>

            <input
              value={mediaRoot}
              onChange={(e) => setMediaRoot(e.target.value)}
              placeholder="Optional media root (e.g. D:/Media)"
              className="col-span-5 rounded-lg border border-studio-border bg-studio-bg px-3 py-2 font-mono text-xs text-slate-100 placeholder:text-slate-500"
            />

            <button
              type="button"
              disabled={migrating || !rawJson}
              onClick={() => void handleRunMigration()}
              className="col-span-2 rounded-lg bg-amber-500 px-3 py-2 text-xs font-semibold text-slate-950 hover:bg-amber-400 disabled:opacity-40"
            >
              {migrating ? '...' : t.runMigration}
            </button>
          </div>

          {report && (
            <div className="mt-4 grid grid-cols-4 gap-2 rounded-xl border border-emerald-500/30 bg-emerald-950/20 p-3 font-mono text-xs">
              <div>
                <div className="text-[10px] text-studio-muted">TOTAL</div>
                <div className="text-slate-100">{report.total}</div>
              </div>
              <div>
                <div className="text-[10px] text-studio-muted">IMPORTED</div>
                <div className="text-emerald-300">{report.imported}</div>
              </div>
              <div>
                <div className="text-[10px] text-studio-muted">UPDATED</div>
                <div className="text-cyan-300">{report.updated}</div>
              </div>
              <div>
                <div className="text-[10px] text-studio-muted">ERRORS</div>
                <div className={report.errors.length ? 'text-rose-300' : 'text-slate-300'}>
                  {report.errors.length}
                </div>
              </div>
            </div>
          )}
        </section>

        {/* Persistent Job Queue Monitor */}
        <section className="rounded-2xl border border-studio-border bg-studio-panel p-5">
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Activity className="h-5 w-5 text-cyan-400" />
              <h2 className="text-sm font-semibold text-slate-100">
                {t.jobsTitle} ({jobs.length})
              </h2>
            </div>
            <button
              type="button"
              onClick={onRefresh}
              className="inline-flex items-center gap-1 rounded-lg border border-studio-border bg-studio-elevated px-2.5 py-1 text-xs text-slate-200 hover:border-cyan-400"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Refresh
            </button>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left font-mono text-xs">
              <thead className="border-b border-studio-border text-[10px] uppercase text-studio-muted">
                <tr>
                  <th className="py-2 pr-3">Type</th>
                  <th className="py-2 pr-3">Status</th>
                  <th className="py-2 pr-3">Priority</th>
                  <th className="py-2 pr-3">Attempts</th>
                  <th className="py-2">Error / Asset</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-studio-border/60">
                {jobs.map((job) => (
                  <tr key={job.id} className="text-slate-200">
                    <td className="py-2 pr-3">{job.job_type}</td>
                    <td className="py-2 pr-3">
                      <span
                        className={`inline-block rounded border px-1.5 py-0.5 text-[10px] ${statusPill(job.status)}`}
                      >
                        {job.status}
                      </span>
                    </td>
                    <td className="py-2 pr-3">{job.priority}</td>
                    <td className="py-2 pr-3">
                      {job.attempts}/{job.max_attempts}
                    </td>
                    <td className="max-w-xs truncate py-2 text-[11px] text-studio-muted">
                      {job.error_msg ?? job.asset_id ?? '-'}
                    </td>
                  </tr>
                ))}
                {jobs.length === 0 && (
                  <tr>
                    <td colSpan={5} className="py-6 text-center text-studio-muted">
                      Queue is empty.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  );
};
