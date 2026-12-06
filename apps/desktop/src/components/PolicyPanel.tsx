import React, { useEffect, useState } from 'react';
import { FolderPlus, HardDrive, Plus, Save, ShieldCheck, Trash2, Users } from 'lucide-react';
import { TauriBridge } from '../api/bridge';
import type { AtujiiApiClient } from '../api/client';
import type { TranslationDict } from '../i18n/translations';
import type {
  License,
  NodeInfo,
  PathMapping,
  RootPathRule,
  Space,
  SpaceAccessMode,
  Visibility,
} from '../types';

interface PolicyPanelProps {
  api: AtujiiApiClient;
  node: NodeInfo | null;
  spaces: Space[];
  t: TranslationDict;
  onUpdated: () => void;
  onNotify: (msg: string) => void;
}

export const PolicyPanel: React.FC<PolicyPanelProps> = ({
  api,
  node,
  spaces,
  t,
  onUpdated,
  onNotify,
}) => {
  const [roots, setRoots] = useState<RootPathRule[]>([]);
  const [mappings, setMappings] = useState<PathMapping[]>([]);
  const [newRootPath, setNewRootPath] = useState('');
  const [newSpaceId, setNewSpaceId] = useState('');
  const [newSpaceName, setNewSpaceName] = useState('');
  const [newSpaceMode, setNewSpaceMode] = useState<SpaceAccessMode>('invite_only');
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    setRoots(node?.root_paths ?? []);
    setMappings(node?.path_mappings ?? []);
  }, [node]);

  const sanitizePathInput = (rawPath: string): string => {
    const trimmed = rawPath.trim();
    if (
      (trimmed.startsWith('"') && trimmed.endsWith('"')) ||
      (trimmed.startsWith("'") && trimmed.endsWith("'"))
    ) {
      return trimmed.slice(1, -1).trim();
    }
    return trimmed;
  };

  const appendRootPath = (rawPath: string, current: RootPathRule[]): RootPathRule[] | null => {
    const clean = sanitizePathInput(rawPath);
    if (!clean) return null;
    if (current.some((r) => r.path.toLowerCase() === clean.toLowerCase())) {
      return null;
    }
    return [
      ...current,
      {
        path: clean,
        default_space_id: 'personal',
        default_visibility: 'private',
        default_license: 'private',
      },
    ];
  };

  const handlePickFolder = async () => {
    const picked = await TauriBridge.pickDirectory();
    if (!picked) return;
    const next = appendRootPath(picked, roots);
    if (next) {
      setRoots(next);
      setNewRootPath('');
      onNotify(`Added folder: ${picked} (click Save Policy to scan)`);
    } else {
      onNotify('Directory already configured');
    }
  };

  const handleAddRoot = () => {
    const clean = sanitizePathInput(newRootPath);
    if (!clean) return;
    const next = appendRootPath(clean, roots);
    if (!next) {
      onNotify('Directory already configured');
      return;
    }
    setRoots(next);
    setNewRootPath('');
  };

  const handleSaveNodePolicy = async () => {
    setSaving(true);
    try {
      const pending = appendRootPath(newRootPath, roots);
      const nextRoots = pending ?? roots;
      if (pending) {
        setRoots(nextRoots);
        setNewRootPath('');
      }
      const { prunedAssets } = await api.updateNodeRoots(nextRoots, mappings);
      if (nextRoots.length > 0) {
        const reports = await api.triggerScan();
        const added = reports.reduce((acc, r) => acc + r.added, 0);
        const updated = reports.reduce((acc, r) => acc + r.updated, 0);
        const allErrors = reports.flatMap((r) => r.errors);
        onUpdated();
        const pruneNote = prunedAssets > 0 ? ` · 已清理 ${prunedAssets} 条移除目录索引` : '';
        if (allErrors.length > 0) {
          onNotify(`Scanned (+${added}, ${updated} upd)${pruneNote} · Error: ${allErrors[0]}`);
        } else {
          onNotify(`Saved & scanned: +${added} added, ${updated} updated${pruneNote}`);
        }
      } else {
        onUpdated();
        onNotify(
          prunedAssets > 0
            ? `已保存并清理 ${prunedAssets} 条移除目录索引（硬盘原文件未动）`
            : 'Saved node watch roots & SMB path mappings',
        );
      }
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  const handleCreateSpace = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newSpaceId.trim() || !newSpaceName.trim()) return;
    try {
      await api.createSpace(newSpaceId.trim(), newSpaceName.trim(), newSpaceMode);
      setNewSpaceId('');
      setNewSpaceName('');
      onUpdated();
      onNotify('Space created');
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className="h-full overflow-y-auto p-6">
      <div className="mx-auto max-w-4xl space-y-6">
        {/* Watch Roots & Per-Directory Privacy/Copyright Policy */}
        <section className="rounded-2xl border border-studio-border bg-studio-panel p-5">
          <div className="mb-4 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <ShieldCheck className="h-5 w-5 text-cyan-400" />
              <h2 className="text-sm font-semibold text-slate-100">{t.watchRoots}</h2>
            </div>
            <button
              type="button"
              disabled={saving}
              onClick={handleSaveNodePolicy}
              className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
            >
              <Save className="h-3.5 w-3.5" />
              {t.savePolicy}
            </button>
          </div>

          <div className="mb-4 flex gap-2">
            <input
              value={newRootPath}
              onChange={(e) => setNewRootPath(e.target.value)}
              placeholder="D:/MediaAssets/Footage or /Volumes/NAS/Clips"
              className="min-w-0 flex-1 rounded-lg border border-studio-border bg-studio-bg px-3 py-2 font-mono text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
            />
            {TauriBridge.isDesktop() && (
              <button
                type="button"
                onClick={() => void handlePickFolder()}
                className="inline-flex items-center gap-1.5 rounded-lg border border-studio-border bg-studio-elevated px-3 py-2 text-xs text-slate-200 hover:border-cyan-400"
              >
                <FolderPlus className="h-3.5 w-3.5" />
                Browse
              </button>
            )}
            <button
              type="button"
              onClick={handleAddRoot}
              className="inline-flex items-center gap-1 rounded-lg border border-cyan-500/40 bg-cyan-500/20 px-3 py-2 text-xs font-medium text-cyan-200 hover:bg-cyan-500/30"
            >
              <Plus className="h-3.5 w-3.5" />
              {t.addRoot}
            </button>
          </div>

          <div className="space-y-2">
            {roots.map((rule, idx) => (
              <div
                key={`${rule.path}-${idx}`}
                className="grid grid-cols-12 items-center gap-2 rounded-xl border border-studio-border bg-studio-bg/70 p-3"
              >
                <span className="col-span-5 truncate font-mono text-xs text-slate-200" title={rule.path}>
                  {rule.path}
                </span>
                <select
                  value={rule.default_space_id}
                  onChange={(e) => {
                    const copy = [...roots];
                    copy[idx] = { ...rule, default_space_id: e.target.value };
                    setRoots(copy);
                  }}
                  className="col-span-2 rounded-lg border border-studio-border bg-studio-panel px-2 py-1 text-xs text-slate-200"
                >
                  {spaces.map((sp) => (
                    <option key={sp.id} value={sp.id}>
                      {sp.name}
                    </option>
                  ))}
                </select>
                <select
                  value={rule.default_visibility}
                  onChange={(e) => {
                    const copy = [...roots];
                    copy[idx] = { ...rule, default_visibility: e.target.value as Visibility };
                    setRoots(copy);
                  }}
                  className="col-span-2 rounded-lg border border-studio-border bg-studio-panel px-2 py-1 text-xs text-slate-200"
                >
                  <option value="private">Private</option>
                  <option value="space">Space</option>
                  <option value="public">Public</option>
                </select>
                <select
                  value={rule.default_license}
                  onChange={(e) => {
                    const copy = [...roots];
                    copy[idx] = { ...rule, default_license: e.target.value as License };
                    setRoots(copy);
                  }}
                  className="col-span-2 rounded-lg border border-studio-border bg-studio-panel px-2 py-1 text-xs text-slate-200"
                >
                  <option value="private">Private</option>
                  <option value="cc0">CC0</option>
                  <option value="cc_by">CC-BY</option>
                  <option value="commercial_ok">Commercial</option>
                </select>
                <button
                  type="button"
                  onClick={() => setRoots(roots.filter((_, i) => i !== idx))}
                  className="col-span-1 flex justify-center text-slate-500 hover:text-rose-400"
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>
            ))}
            {roots.length === 0 && (
              <p className="text-xs text-studio-muted">No watch roots configured yet.</p>
            )}
          </div>
        </section>

        {/* Spaces */}
        <section className="rounded-2xl border border-studio-border bg-studio-panel p-5">
          <div className="mb-4 flex items-center gap-2">
            <Users className="h-5 w-5 text-sky-400" />
            <h2 className="text-sm font-semibold text-slate-100">{t.spacesTitle}</h2>
          </div>

          <div className="mb-4 flex flex-wrap gap-2">
            {spaces.map((sp) => (
              <div
                key={sp.id}
                className="flex items-center gap-2 rounded-lg border border-studio-border bg-studio-bg px-3 py-1.5 text-xs"
              >
                <span className="font-semibold text-slate-100">{sp.name}</span>
                <span className="font-mono text-[10px] text-studio-muted">({sp.id})</span>
                <span className="rounded bg-sky-500/20 px-1.5 py-0.5 font-mono text-[10px] text-sky-300">
                  {sp.access_mode}
                </span>
              </div>
            ))}
          </div>

          <form onSubmit={handleCreateSpace} className="grid grid-cols-12 gap-2">
            <input
              value={newSpaceId}
              onChange={(e) => setNewSpaceId(e.target.value)}
              placeholder="team_studio"
              className="col-span-3 rounded-lg border border-studio-border bg-studio-bg px-3 py-1.5 font-mono text-xs text-slate-100"
            />
            <input
              value={newSpaceName}
              onChange={(e) => setNewSpaceName(e.target.value)}
              placeholder="Studio Team Pool"
              className="col-span-4 rounded-lg border border-studio-border bg-studio-bg px-3 py-1.5 text-xs text-slate-100"
            />
            <select
              value={newSpaceMode}
              onChange={(e) => setNewSpaceMode(e.target.value as SpaceAccessMode)}
              className="col-span-3 rounded-lg border border-studio-border bg-studio-bg px-2 py-1.5 text-xs text-slate-200"
            >
              <option value="private">private</option>
              <option value="invite_only">invite_only</option>
              <option value="public">public</option>
            </select>
            <button
              type="submit"
              className="col-span-2 rounded-lg border border-sky-500/40 bg-sky-500/20 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/30"
            >
              {t.createSpace}
            </button>
          </form>
        </section>

        {/* Multi-Device SMB Path Mappings */}
        <section className="rounded-2xl border border-studio-border bg-studio-panel p-5">
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <HardDrive className="h-5 w-5 text-emerald-400" />
              <h2 className="text-sm font-semibold text-slate-100">{t.smbMappingsTitle}</h2>
            </div>
            <button
              type="button"
              onClick={() =>
                setMappings([
                  ...mappings,
                  { client_id: 'macbook-air', os: 'macos', mount_prefix: '/Volumes/NAS_Media' },
                ])
              }
              className="inline-flex items-center gap-1 rounded-lg border border-studio-border bg-studio-elevated px-2.5 py-1 text-xs text-slate-200 hover:border-emerald-400"
            >
              <Plus className="h-3.5 w-3.5" />
              Add Mapping
            </button>
          </div>

          <div className="space-y-2">
            {mappings.map((m, idx) => (
              <div key={idx} className="grid grid-cols-12 items-center gap-2">
                <input
                  value={m.client_id}
                  onChange={(e) => {
                    const copy = [...mappings];
                    copy[idx] = { ...m, client_id: e.target.value };
                    setMappings(copy);
                  }}
                  placeholder="client_id"
                  className="col-span-3 rounded-lg border border-studio-border bg-studio-bg px-2.5 py-1.5 font-mono text-xs text-slate-100"
                />
                <select
                  value={m.os}
                  onChange={(e) => {
                    const copy = [...mappings];
                    copy[idx] = { ...m, os: e.target.value };
                    setMappings(copy);
                  }}
                  className="col-span-2 rounded-lg border border-studio-border bg-studio-bg px-2 py-1.5 text-xs text-slate-200"
                >
                  <option value="windows">windows</option>
                  <option value="macos">macos</option>
                  <option value="linux">linux</option>
                </select>
                <input
                  value={m.mount_prefix}
                  onChange={(e) => {
                    const copy = [...mappings];
                    copy[idx] = { ...m, mount_prefix: e.target.value };
                    setMappings(copy);
                  }}
                  placeholder="Z:\NAS or /Volumes/NAS"
                  className="col-span-6 rounded-lg border border-studio-border bg-studio-bg px-2.5 py-1.5 font-mono text-xs text-slate-100"
                />
                <button
                  type="button"
                  onClick={() => setMappings(mappings.filter((_, i) => i !== idx))}
                  className="col-span-1 flex justify-center text-slate-500 hover:text-rose-400"
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
};
