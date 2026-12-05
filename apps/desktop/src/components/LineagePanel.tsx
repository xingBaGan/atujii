import React from 'react';
import { ArrowRight, GitBranch } from 'lucide-react';
import { type TranslationDict, formatTimecode } from '../i18n/translations';
import type { AssetLineage } from '../types';

interface LineagePanelProps {
  lineage: AssetLineage[];
  t: TranslationDict;
  onSelectAssetId: (id: string) => void;
}

export const LineagePanel: React.FC<LineagePanelProps> = ({
  lineage,
  t,
  onSelectAssetId,
}) => {
  return (
    <div className="h-full overflow-y-auto p-6">
      <div className="mx-auto max-w-4xl space-y-4">
        <div className="flex items-center gap-2">
          <GitBranch className="h-5 w-5 text-fuchsia-400" />
          <h2 className="text-sm font-semibold text-slate-100">{t.lineageTitle}</h2>
        </div>

        {lineage.length === 0 ? (
          <div className="rounded-2xl border border-studio-border bg-studio-panel p-8 text-center text-xs text-studio-muted">
            {t.lineageEmpty}
          </div>
        ) : (
          <div className="space-y-2.5">
            {lineage.map((edge) => (
              <div
                key={edge.id}
                className="rounded-xl border border-studio-border bg-studio-panel p-4"
              >
                <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
                  <button
                    type="button"
                    onClick={() => onSelectAssetId(edge.source_asset_id)}
                    className="rounded-md border border-cyan-500/40 bg-cyan-500/15 px-2 py-1 text-cyan-200 hover:bg-cyan-500/25"
                  >
                    src:{edge.source_asset_id.slice(0, 13)}…
                    {edge.source_timestamp_ms != null && (
                      <span className="ml-1 text-amber-300">
                        @{formatTimecode(edge.source_timestamp_ms)}
                      </span>
                    )}
                  </button>

                  <span className="inline-flex items-center gap-1 rounded bg-fuchsia-500/20 px-2 py-0.5 text-[11px] text-fuchsia-200">
                    {edge.role}
                    <ArrowRight className="h-3 w-3" />
                  </span>

                  <button
                    type="button"
                    onClick={() => onSelectAssetId(edge.output_asset_id)}
                    className="rounded-md border border-emerald-500/40 bg-emerald-500/15 px-2 py-1 text-emerald-200 hover:bg-emerald-500/25"
                  >
                    out:{edge.output_asset_id.slice(0, 13)}…
                  </button>

                  <span className="ml-auto text-[10px] text-studio-muted">
                    {new Date(edge.created_at).toLocaleString()}
                  </span>
                </div>

                {edge.prompt && (
                  <p className="mt-2 rounded-lg bg-studio-bg/80 p-2 font-mono text-[11px] text-slate-300">
                    {edge.prompt}
                  </p>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
