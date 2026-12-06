import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Cloud,
  Cpu,
  Folder,
  FolderCog,
  FolderPlus,
  GitBranch,
  HardDrive,
  Languages,
  LayoutGrid,
  RefreshCw,
  Search,
  Server,
  Star,
  Trash2,
  Wifi,
  WifiOff,
} from 'lucide-react';
import { TauriBridge, detectClientOs } from './api/bridge';
import { AtujiiApiClient } from './api/client';
import { AssetInspector } from './components/AssetInspector';
import { JobsAndMigratePanel } from './components/JobsAndMigratePanel';
import { LineagePanel } from './components/LineagePanel';
import { PolicyPanel } from './components/PolicyPanel';
import { VirtualGallery } from './components/VirtualGallery';
import { useHotkeys } from './hooks/useHotkeys';
import { type Locale, TRANSLATIONS } from './i18n/translations';
import type {
  Asset,
  AssetLineage,
  ConnectionMode,
  ConnectionProfile,
  HealthResponse,
  JobRecord,
  License,
  Modality,
  NodeInfo,
  RootFolderSummary,
  Space,
  Visibility,
} from './types';

type NavTab = 'gallery' | 'policy' | 'lineage' | 'jobs';

const PRESET_SWATCHES = [
  '#EF4444',
  '#F97316',
  '#F59E0B',
  '#10B981',
  '#06B6D4',
  '#3B82F6',
  '#8B5CF6',
  '#EC4899',
  '#F8FAFC',
  '#0F172A',
];

const STORAGE_KEY = 'atujii.studio.profile.v1';

function loadInitialProfile(): ConnectionProfile {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) return JSON.parse(raw) as ConnectionProfile;
  } catch {
    // ignore storage errors
  }
  return {
    mode: TauriBridge.isDesktop() ? 'embedded' : 'nas',
    label: TauriBridge.isDesktop() ? 'Embedded Local' : 'Local Daemon',
    baseUrl: 'http://127.0.0.1:8787',
    bearerToken: '',
    clientId: `${detectClientOs()}-studio`,
  };
}

export const App: React.FC = () => {
  const [locale, setLocale] = useState<Locale>('zh');
  const t = TRANSLATIONS[locale];

  const [profile, setProfile] = useState<ConnectionProfile>(loadInitialProfile);
  const [connOpen, setConnOpen] = useState(false);
  const [draftUrl, setDraftUrl] = useState(profile.baseUrl);
  const [draftToken, setDraftToken] = useState(profile.bearerToken);
  const [draftClientId, setDraftClientId] = useState(profile.clientId);

  const [activeTab, setActiveTab] = useState<NavTab>('gallery');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [node, setNode] = useState<NodeInfo | null>(null);
  const [rootSummaries, setRootSummaries] = useState<RootFolderSummary[]>([]);
  const [spaces, setSpaces] = useState<Space[]>([]);
  const [assets, setAssets] = useState<Asset[]>([]);
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [lineage, setLineage] = useState<AssetLineage[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [scanning, setScanning] = useState(false);
  const [dropActive, setDropActive] = useState(false);
  const [pendingRemoveFolder, setPendingRemoveFolder] = useState<RootFolderSummary | null>(null);
  const [removingFolder, setRemovingFolder] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [extractTriggerSeq, setExtractTriggerSeq] = useState(0);
  const isDraggingOutRef = useRef(false);

  // Filters
  const [searchQuery, setSearchQuery] = useState('');
  const [rootFilter, setRootFilter] = useState<string | null>(null);
  const [modalityFilter, setModalityFilter] = useState<Modality | 'all'>('all');
  const [visibilityFilter, setVisibilityFilter] = useState<Visibility | 'all'>('all');
  const [licenseFilter, setLicenseFilter] = useState<License | 'all'>('all');
  const [tagFilter, setTagFilter] = useState<string | null>(null);
  const [colorFilter, setColorFilter] = useState<string | null>(null);
  const [minRating, setMinRating] = useState(0);

  const searchInputRef = useRef<HTMLInputElement | null>(null);

  const notify = useCallback((msg: string) => {
    setToast(msg);
  }, []);

  useEffect(() => {
    if (!toast) return;
    const timer = window.setTimeout(() => setToast(null), 3200);
    return () => window.clearTimeout(timer);
  }, [toast]);

  // Discover embedded `atujii-node` automatically when launching inside Tauri v2 desktop shell
  useEffect(() => {
    if (!TauriBridge.isDesktop()) return;
    void TauriBridge.getEmbeddedNodeInfo().then((info) => {
      if (info && profile.mode === 'embedded') {
        const next: ConnectionProfile = {
          ...profile,
          baseUrl: info.base_url,
          bearerToken: info.bearer_token ?? '',
        };
        setProfile(next);
        setDraftUrl(next.baseUrl);
        setDraftToken(next.bearerToken);
      }
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const api = useMemo(
    () => new AtujiiApiClient(profile.baseUrl, profile.bearerToken),
    [profile.baseUrl, profile.bearerToken],
  );

  const refreshMetadata = useCallback(async () => {
    try {
      const [h, n, sp, rs] = await Promise.all([
        api.health(),
        api.getNode(),
        api.listSpaces(),
        api.listRootSummaries().catch(() => [] as RootFolderSummary[]),
      ]);
      setHealth(h);
      setNode(n);
      setSpaces(sp);
      setRootSummaries(rs);
      setRootFilter((prev) => {
        if (!prev) return null;
        const stillExists = rs.some((r) => r.path.toLowerCase() === prev.toLowerCase());
        return stillExists ? prev : null;
      });
    } catch {
      setHealth(null);
    }
  }, [api]);

  const refreshAssets = useCallback(async () => {
    try {
      const q = searchQuery.trim();
      if (q.length > 0) {
        const res = await api.searchHybrid({
          query: q,
          modalities: modalityFilter === 'all' ? [] : [modalityFilter],
          licenses: licenseFilter === 'all' ? [] : [licenseFilter],
          limit: 50,
        });
        // Hydrate full Asset records for matched hits preserving RRF rank order
        const full = await api.listAssets({
          modality: modalityFilter === 'all' ? undefined : modalityFilter,
          visibility: visibilityFilter === 'all' ? undefined : visibilityFilter,
          license: licenseFilter === 'all' ? undefined : licenseFilter,
          root_path: rootFilter ?? undefined,
          tag: tagFilter ?? undefined,
          color: colorFilter ?? undefined,
          min_rating: minRating || undefined,
          limit: 500,
        });
        const byId = new Map(full.map((a) => [a.id, a]));
        const ranked: Asset[] = [];
        for (const hit of res.hits) {
          const matched = byId.get(hit.asset_id);
          if (matched) ranked.push(matched);
        }
        setAssets(ranked);
      } else {
        const list = await api.listAssets({
          modality: modalityFilter === 'all' ? undefined : modalityFilter,
          visibility: visibilityFilter === 'all' ? undefined : visibilityFilter,
          license: licenseFilter === 'all' ? undefined : licenseFilter,
          root_path: rootFilter ?? undefined,
          tag: tagFilter ?? undefined,
          color: colorFilter ?? undefined,
          min_rating: minRating || undefined,
          limit: 400,
        });
        setAssets(list);
      }
    } catch {
      // Keep UI responsive when disconnected
    }
  }, [
    api,
    searchQuery,
    rootFilter,
    modalityFilter,
    visibilityFilter,
    licenseFilter,
    tagFilter,
    colorFilter,
    minRating,
  ]);

  const refreshSecondary = useCallback(async () => {
    try {
      const [j, l] = await Promise.all([api.listJobs(100), api.listLineage(60)]);
      setJobs(j);
      setLineage(l);
    } catch {
      // ignore when offline
    }
  }, [api]);

  useEffect(() => {
    void refreshMetadata();
    void refreshSecondary();
  }, [refreshMetadata, refreshSecondary]);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void refreshAssets();
    }, 140);
    return () => window.clearTimeout(timer);
  }, [refreshAssets]);

  // Top tag frequencies derived from currently loaded assets
  const topTags = useMemo(() => {
    const counts = new Map<string, number>();
    for (const a of assets) {
      for (const tg of a.tags) {
        counts.set(tg, (counts.get(tg) ?? 0) + 1);
      }
    }
    return [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 18);
  }, [assets]);

  const switchMode = async (mode: ConnectionMode) => {
    if (mode === 'embedded' && TauriBridge.isDesktop()) {
      const info = await TauriBridge.getEmbeddedNodeInfo();
      if (info) {
        const next: ConnectionProfile = {
          mode: 'embedded',
          label: t.modeEmbedded,
          baseUrl: info.base_url,
          bearerToken: info.bearer_token ?? '',
          clientId: profile.clientId,
        };
        setProfile(next);
        setDraftUrl(next.baseUrl);
        setDraftToken(next.bearerToken);
        localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
        notify(`Switched to embedded node (${info.base_url})`);
        return;
      }
    }
    const next: ConnectionProfile = {
      mode,
      label: mode === 'nas' ? t.modeNas : mode === 'registry' ? t.modeRegistry : t.modeEmbedded,
      baseUrl: draftUrl.trim() || 'http://127.0.0.1:8787',
      bearerToken: draftToken.trim(),
      clientId: draftClientId.trim() || `${detectClientOs()}-studio`,
    };
    setProfile(next);
    localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    setConnOpen(false);
    notify(`Connected profile: ${next.baseUrl}`);
  };

  const handleScan = async (targetRoot?: string) => {
    setScanning(true);
    try {
      const reports = await api.triggerScan(targetRoot);
      const added = reports.reduce((acc, r) => acc + r.added, 0);
      const updated = reports.reduce((acc, r) => acc + r.updated, 0);
      const allErrors = reports.flatMap((r) => r.errors);
      if (allErrors.length > 0) {
        notify(`Scan (+${added}, ${updated} upd) · Error: ${allErrors[0]}`);
      } else {
        notify(`Scan finished: +${added} added, ${updated} updated`);
      }
      await Promise.all([refreshMetadata(), refreshAssets(), refreshSecondary()]);
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err));
    } finally {
      setScanning(false);
    }
  };

  const handleAddFolderQuick = async () => {
    if (!TauriBridge.isDesktop()) {
      setActiveTab('policy');
      return;
    }
    const picked = await TauriBridge.pickDirectory();
    if (!picked) return;
    setScanning(true);
    try {
      const currentNode = await api.getNode();
      const existing = currentNode.root_paths ?? [];
      const dup = existing.some((r) => r.path.toLowerCase() === picked.toLowerCase());
      if (!dup) {
        await api.updateNodeRoots(
          [
            ...existing,
            {
              path: picked,
              default_space_id: 'personal',
              default_visibility: 'private',
              default_license: 'private',
            },
          ],
          currentNode.path_mappings,
        );
      }
      const reports = await api.triggerScan(picked);
      const added = reports.reduce((acc, r) => acc + r.added, 0);
      const updated = reports.reduce((acc, r) => acc + r.updated, 0);
      await Promise.all([refreshMetadata(), refreshAssets(), refreshSecondary()]);
      setRootFilter(picked);
      setActiveTab('gallery');
      notify(
        locale === 'zh'
          ? `已接入目录（零拷贝）：+${added} 新增，${updated} 更新`
          : `Added folder (zero copy): +${added} added, ${updated} updated`,
      );
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err));
    } finally {
      setScanning(false);
    }
  };

  const handleConfirmRemoveFolder = async () => {
    if (!pendingRemoveFolder) return;
    const target = pendingRemoveFolder;
    setRemovingFolder(true);
    try {
      const currentNode = await api.getNode();
      const remaining = (currentNode.root_paths ?? []).filter(
        (r) => r.path.toLowerCase() !== target.path.toLowerCase(),
      );
      const { prunedAssets } = await api.updateNodeRoots(remaining, currentNode.path_mappings);
      setPendingRemoveFolder(null);
      if (rootFilter && rootFilter.toLowerCase() === target.path.toLowerCase()) {
        setRootFilter(null);
      }
      setSelectedId(null);
      await Promise.all([refreshMetadata(), refreshAssets(), refreshSecondary()]);
      notify(
        locale === 'zh'
          ? `已移除目录「${target.name}」并清理 ${prunedAssets} 条索引（硬盘原文件未动）`
          : `Removed "${target.name}" and pruned ${prunedAssets} indexed asset(s) (original files untouched)`,
      );
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err));
    } finally {
      setRemovingFolder(false);
    }
  };

  // Zero-copy native drag-and-drop of local folders directly onto the Tauri window
  useEffect(() => {
    if (!TauriBridge.isDesktop()) return;
    let active = true;
    let unlistenFn: (() => void) | null = null;

    void TauriBridge.onDragDropEvent((payload) => {
      if (!active || isDraggingOutRef.current) return;
      if (payload.type === 'enter' || payload.type === 'over') {
        setDropActive(true);
      } else if (payload.type === 'leave') {
        setDropActive(false);
      } else if (payload.type === 'drop') {
        setDropActive(false);
        const rawPaths = payload.paths;
        if (!rawPaths || rawPaths.length === 0) return;
        void (async () => {
          setScanning(true);
          try {
            const dirs = await TauriBridge.resolveDroppedDirectories(rawPaths);
            if (dirs.length === 0) {
              notify(
                locale === 'zh'
                  ? '未识别到有效的本地目录路径'
                  : 'No valid local directories detected in drop',
              );
              return;
            }
            const currentNode = await api.getNode();
            const existing = currentNode.root_paths ?? [];
            const merged = [...existing];
            let newlyAdded = 0;
            for (const dir of dirs) {
              const dup = merged.some((r) => r.path.toLowerCase() === dir.toLowerCase());
              if (!dup) {
                merged.push({
                  path: dir,
                  default_space_id: 'personal',
                  default_visibility: 'private',
                  default_license: 'private',
                });
                newlyAdded += 1;
              }
            }
            if (newlyAdded > 0) {
              await api.updateNodeRoots(merged, currentNode.path_mappings);
            }
            const reports = await api.triggerScan();
            const added = reports.reduce((acc, r) => acc + r.added, 0);
            const updated = reports.reduce((acc, r) => acc + r.updated, 0);
            const allErrors = reports.flatMap((r) => r.errors);
            await Promise.all([refreshMetadata(), refreshAssets(), refreshSecondary()]);
            setActiveTab('gallery');
            if (allErrors.length > 0) {
              notify(
                locale === 'zh'
                  ? `原地扫描完成（+${added} 新增，${updated} 更新）· 错误：${allErrors[0]}`
                  : `In-place scan (+${added}, ${updated} upd) · Error: ${allErrors[0]}`,
              );
            } else {
              notify(
                locale === 'zh'
                  ? `已原地接入 ${newlyAdded > 0 ? `${newlyAdded} 个新目录` : `${dirs.length} 个目录`}（零拷贝）：+${added} 新增，${updated} 更新`
                  : `Indexed ${newlyAdded > 0 ? `${newlyAdded} new folder(s)` : `${dirs.length} folder(s)`} in-place (zero copy): +${added} added, ${updated} updated`,
              );
            }
          } catch (err) {
            notify(err instanceof Error ? err.message : String(err));
          } finally {
            setScanning(false);
          }
        })();
      }
    }).then((fn) => {
      if (!active) {
        fn();
      } else {
        unlistenFn = fn;
      }
    });

    return () => {
      active = false;
      if (unlistenFn) unlistenFn();
    };
  }, [api, locale, notify, refreshAssets, refreshMetadata, refreshSecondary]);

  const handleCardDragOut = useCallback(
    async (asset: Asset) => {
      isDraggingOutRef.current = true;
      try {
        const resolved = await api
          .resolvePaths(asset.id, profile.clientId, detectClientOs())
          .catch(() => null);
        const source = resolved?.mapped_local_path ?? api.streamUrl(asset.id);
        const filename = asset.rel_path.split('/').pop() ?? `${asset.id}.${asset.ext}`;
        const res = await TauriBridge.startNativeDrag({
          sourcePathOrUrl: source,
          filenameHint: filename,
          bearerToken: api.bearerToken,
        });
        if (!res.ok) {
          await navigator.clipboard?.writeText(source).catch(() => {});
          notify(res.message ?? 'Copied asset path');
        }
      } catch (err) {
        notify(err instanceof Error ? err.message : String(err));
      } finally {
        window.setTimeout(() => {
          isDraggingOutRef.current = false;
        }, 300);
      }
    },
    [api, profile.clientId, notify],
  );

  // Keyboard shortcuts
  const selectedIndex = useMemo(
    () => assets.findIndex((a) => a.id === selectedId),
    [assets, selectedId],
  );

  useHotkeys(
    useMemo(
      () => ({
        onFocusSearch: () => searchInputRef.current?.focus(),
        onPrevAsset: () => {
          if (assets.length === 0) return;
          const nextIdx = selectedIndex <= 0 ? assets.length - 1 : selectedIndex - 1;
          setSelectedId(assets[nextIdx].id);
        },
        onNextAsset: () => {
          if (assets.length === 0) return;
          const nextIdx = selectedIndex < 0 || selectedIndex >= assets.length - 1 ? 0 : selectedIndex + 1;
          setSelectedId(assets[nextIdx].id);
        },
        onRate: (stars: number) => {
          if (!selectedId) return;
          void api
            .patchAsset(selectedId, { rating: stars })
            .then((u) => {
              setAssets((prev) => prev.map((a) => (a.id === u.id ? u : a)));
              notify(`Rated ${stars}★`);
            })
            .catch(() => {});
        },
        onExtractFrame: () => setExtractTriggerSeq((s) => s + 1),
        onEscape: () => {
          setConnOpen(false);
          setPendingRemoveFolder(null);
          setSelectedId(null);
        },
      }),
      [assets, selectedIndex, selectedId, api, notify],
    ),
  );

  const hasActiveFilters =
    rootFilter !== null ||
    modalityFilter !== 'all' ||
    visibilityFilter !== 'all' ||
    licenseFilter !== 'all' ||
    tagFilter !== null ||
    colorFilter !== null ||
    minRating > 0 ||
    searchQuery.trim().length > 0;

  const totalIndexedAssets = useMemo(
    () => rootSummaries.reduce((sum, r) => sum + r.asset_count, 0),
    [rootSummaries],
  );

  return (
    <div className="flex h-screen w-screen flex-col bg-studio-bg text-slate-100">
      {/* Top Command Bar */}
      <header className="relative z-20 flex h-14 shrink-0 items-center justify-between gap-3 border-b border-studio-border bg-studio-panel px-4">
        {/* Brand + Connection Mode Switcher */}
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2">
            <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-gradient-to-br from-cyan-400 to-violet-500 font-mono text-xs font-black text-slate-950">
              A2
            </div>
            <div>
              <div className="text-sm font-bold leading-tight tracking-tight">{t.appTitle}</div>
              <div className="text-[10px] text-studio-muted">{t.subtitle}</div>
            </div>
          </div>

          <button
            type="button"
            onClick={() => setConnOpen((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium transition ${
              health
                ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300 hover:bg-emerald-500/20'
                : 'border-rose-500/40 bg-rose-500/10 text-rose-300 hover:bg-rose-500/20'
            }`}
          >
            {health ? <Wifi className="h-3.5 w-3.5" /> : <WifiOff className="h-3.5 w-3.5" />}
            <span>
              {profile.mode === 'embedded'
                ? t.modeEmbedded
                : profile.mode === 'nas'
                  ? t.modeNas
                  : t.modeRegistry}
            </span>
            <span className="font-mono text-[10px] opacity-80">
              ({health ? t.connected : t.disconnected})
            </span>
          </button>
        </div>

        {/* Hybrid Search Bar */}
        <div className="relative max-w-xl flex-1">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <input
            ref={searchInputRef}
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder={t.searchPlaceholder}
            className="w-full rounded-xl border border-studio-border bg-studio-bg py-1.5 pl-9 pr-3 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
          />
        </div>

        {/* Right Controls */}
        <div className="flex items-center gap-2">
          {health && (
            <div className="hidden items-center gap-1.5 rounded-lg border border-studio-border bg-studio-bg px-2.5 py-1 font-mono text-[10px] text-slate-400 xl:flex">
              <Cpu className="h-3 w-3 text-cyan-400" />
              <span>vec {health.sqlite_vec_version}</span>
              <span>·</span>
              <span className={health.embedder_ready ? 'text-emerald-300' : 'text-amber-300'}>
                {health.embedder_ready ? 'SigLIP2 ON' : 'FTS5 Mode'}
              </span>
            </div>
          )}

          <button
            type="button"
            disabled={scanning || !health}
            onClick={() => void handleScan()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-xs font-medium text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-40"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${scanning ? 'animate-spin' : ''}`} />
            {scanning ? t.scanning : t.scanNow}
          </button>

          <button
            type="button"
            onClick={() => setLocale((l) => (l === 'zh' ? 'en' : 'zh'))}
            className="inline-flex items-center gap-1 rounded-lg border border-studio-border bg-studio-elevated px-2.5 py-1.5 text-xs text-slate-300 hover:border-slate-500"
          >
            <Languages className="h-3.5 w-3.5" />
            {locale.toUpperCase()}
          </button>
        </div>

        {/* Connection Mode Switcher Popover */}
        {connOpen && (
          <div className="absolute left-4 top-14 w-[420px] rounded-2xl border border-studio-border bg-studio-panel p-4 shadow-2xl">
            <div className="mb-3 grid grid-cols-3 gap-1.5">
              {(
                [
                  ['embedded', t.modeEmbedded, HardDrive],
                  ['nas', t.modeNas, Server],
                  ['registry', t.modeRegistry, Cloud],
                ] as const
              ).map(([mode, label, Icon]) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => void switchMode(mode)}
                  className={`flex flex-col items-center gap-1 rounded-xl border p-2.5 text-xs transition ${
                    profile.mode === mode
                      ? 'border-cyan-400 bg-cyan-500/15 text-cyan-200'
                      : 'border-studio-border bg-studio-bg text-slate-300 hover:border-slate-500'
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  <span>{label}</span>
                </button>
              ))}
            </div>

            <div className="space-y-2">
              <label className="block space-y-1">
                <span className="text-[10px] uppercase text-studio-muted">Node / Registry URL</span>
                <input
                  value={draftUrl}
                  onChange={(e) => setDraftUrl(e.target.value)}
                  className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-1.5 font-mono text-xs text-slate-100"
                />
              </label>
              <label className="block space-y-1">
                <span className="text-[10px] uppercase text-studio-muted">Bearer Token (optional)</span>
                <input
                  type="password"
                  value={draftToken}
                  onChange={(e) => setDraftToken(e.target.value)}
                  placeholder="Leave blank if unprotected"
                  className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-1.5 font-mono text-xs text-slate-100"
                />
              </label>
              <label className="block space-y-1">
                <span className="text-[10px] uppercase text-studio-muted">
                  Client ID (for SMB Zero-Copy Mapping)
                </span>
                <input
                  value={draftClientId}
                  onChange={(e) => setDraftClientId(e.target.value)}
                  className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-1.5 font-mono text-xs text-slate-100"
                />
              </label>
              <div className="flex justify-end gap-2 pt-2">
                <button
                  type="button"
                  onClick={() => setConnOpen(false)}
                  className="rounded-lg border border-studio-border px-3 py-1.5 text-xs text-slate-300"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  onClick={() => void switchMode(profile.mode === 'embedded' ? 'nas' : profile.mode)}
                  className="rounded-lg bg-cyan-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400"
                >
                  {t.connect}
                </button>
              </div>
            </div>
          </div>
        )}
      </header>

      {/* Main Studio Body */}
      <div className="flex min-h-0 flex-1">
        {/* Left Navigation & Filters Sidebar */}
        <nav className="flex w-60 shrink-0 flex-col border-r border-studio-border bg-studio-panel p-3">
          {/* Primary Tabs */}
          <div className="space-y-1">
            {(
              [
                ['gallery', t.navGallery, LayoutGrid],
                ['policy', t.navPolicy, FolderCog],
                ['lineage', t.navLineage, GitBranch],
                ['jobs', t.navJobs, Activity],
              ] as const
            ).map(([tab, label, Icon]) => (
              <button
                key={tab}
                type="button"
                onClick={() => setActiveTab(tab)}
                className={`flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-xs font-medium transition ${
                  activeTab === tab
                    ? 'bg-cyan-500/15 text-cyan-200 ring-1 ring-cyan-500/30'
                    : 'text-slate-300 hover:bg-studio-elevated'
                }`}
              >
                <Icon className="h-4 w-4" />
                <span>{label}</span>
              </button>
            ))}
          </div>

          <div className="my-3 border-t border-studio-border" />

          {/* Gallery Filters */}
          <div className="flex-1 space-y-4 overflow-y-auto pr-1">
            {/* Folders / Watch Roots Quick Switcher */}
            <div>
              <div className="mb-1.5 flex items-center justify-between">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-studio-muted">
                  {t.foldersTitle}
                </span>
                <button
                  type="button"
                  onClick={() => void handleAddFolderQuick()}
                  title={t.addRoot}
                  className="inline-flex items-center gap-0.5 rounded px-1 py-0.5 text-[10px] text-cyan-400 hover:bg-cyan-500/15"
                >
                  <FolderPlus className="h-3 w-3" />
                </button>
              </div>
              <div className="space-y-1">
                <button
                  type="button"
                  onClick={() => {
                    setActiveTab('gallery');
                    setRootFilter(null);
                  }}
                  className={`flex w-full items-center justify-between rounded-md border px-2 py-1 text-[11px] transition ${
                    rootFilter === null && activeTab === 'gallery'
                      ? 'border-cyan-400/70 bg-cyan-500/15 text-cyan-200'
                      : 'border-studio-border bg-studio-bg text-slate-300 hover:border-slate-600'
                  }`}
                >
                  <span className="flex items-center gap-1.5 truncate">
                    <Folder className="h-3 w-3 shrink-0 opacity-80" />
                    <span className="truncate">{t.allFolders}</span>
                  </span>
                  <span className="font-mono text-[10px] opacity-70">{totalIndexedAssets}</span>
                </button>
                {rootSummaries.map((folder) => {
                  const isSelected =
                    rootFilter !== null && rootFilter.toLowerCase() === folder.path.toLowerCase();
                  return (
                    <div
                      key={folder.path}
                      title={folder.path}
                      className={`group flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] transition ${
                        isSelected
                          ? 'border-cyan-400/70 bg-cyan-500/15 text-cyan-200'
                          : 'border-studio-border bg-studio-bg text-slate-300 hover:border-slate-600'
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => {
                          setActiveTab('gallery');
                          setRootFilter(folder.path);
                        }}
                        className="flex min-w-0 flex-1 items-center gap-1.5 text-left"
                      >
                        <Folder className="h-3 w-3 shrink-0 text-cyan-400/80" />
                        <span className="truncate">{folder.name}</span>
                      </button>
                      <span className="font-mono text-[10px] opacity-60 group-hover:hidden">
                        {folder.asset_count}
                      </span>
                      <div className="hidden items-center gap-0.5 group-hover:flex">
                        <button
                          type="button"
                          disabled={scanning}
                          title={t.rescanFolder}
                          onClick={(e) => {
                            e.stopPropagation();
                            void handleScan(folder.path);
                          }}
                          className="rounded p-0.5 text-slate-400 hover:bg-slate-700 hover:text-cyan-300 disabled:opacity-40"
                        >
                          <RefreshCw className={`h-3 w-3 ${scanning ? 'animate-spin' : ''}`} />
                        </button>
                        <button
                          type="button"
                          title={t.removeFolder}
                          onClick={(e) => {
                            e.stopPropagation();
                            setPendingRemoveFolder(folder);
                          }}
                          className="rounded p-0.5 text-slate-400 hover:bg-rose-500/20 hover:text-rose-400"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </div>
                    </div>
                  );
                })}
                {rootSummaries.length === 0 && (
                  <p className="px-1 text-[10px] text-studio-muted">{t.noFoldersHint}</p>
                )}
              </div>
            </div>

            {/* Modality Filter */}
            <div>
              <div className="mb-1.5 flex items-center justify-between">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-studio-muted">
                  Modality
                </span>
                {hasActiveFilters && (
                  <button
                    type="button"
                    onClick={() => {
                      setSearchQuery('');
                      setRootFilter(null);
                      setModalityFilter('all');
                      setVisibilityFilter('all');
                      setLicenseFilter('all');
                      setTagFilter(null);
                      setColorFilter(null);
                      setMinRating(0);
                    }}
                    className="text-[10px] text-cyan-400 hover:underline"
                  >
                    {t.clearFilters}
                  </button>
                )}
              </div>
              <div className="grid grid-cols-2 gap-1">
                {(
                  [
                    ['all', t.allModalities],
                    ['image', t.image],
                    ['video', t.video],
                    ['model_3d', t.model3d],
                    ['audio', t.audio],
                  ] as const
                ).map(([m, label]) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => {
                      setActiveTab('gallery');
                      setModalityFilter(m);
                    }}
                    className={`rounded-md border px-2 py-1 text-left text-[11px] transition ${
                      modalityFilter === m
                        ? 'border-cyan-400/70 bg-cyan-500/15 text-cyan-200'
                        : 'border-studio-border bg-studio-bg text-slate-300 hover:border-slate-600'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            {/* Dominant Color Swatches */}
            <div>
              <span className="mb-1.5 block text-[10px] font-semibold uppercase tracking-wider text-studio-muted">
                {t.colorFilter}
              </span>
              <div className="grid grid-cols-5 gap-1.5">
                {PRESET_SWATCHES.map((hex) => (
                  <button
                    key={hex}
                    type="button"
                    title={hex}
                    onClick={() => {
                      setActiveTab('gallery');
                      setColorFilter((prev) => (prev === hex ? null : hex));
                    }}
                    style={{ backgroundColor: hex }}
                    className={`h-6 rounded-md border transition ${
                      colorFilter === hex
                        ? 'scale-110 border-white ring-2 ring-cyan-400'
                        : 'border-slate-700 hover:scale-105'
                    }`}
                  />
                ))}
              </div>
            </div>

            {/* Visibility & License */}
            <div className="space-y-2">
              <label className="block space-y-1">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-studio-muted">
                  {t.visibilityFilter}
                </span>
                <select
                  value={visibilityFilter}
                  onChange={(e) => setVisibilityFilter(e.target.value as Visibility | 'all')}
                  className="w-full rounded-lg border border-studio-border bg-studio-bg px-2 py-1.5 text-xs text-slate-200"
                >
                  <option value="all">All</option>
                  <option value="private">Private</option>
                  <option value="space">Space</option>
                  <option value="public">Public</option>
                </select>
              </label>

              <label className="block space-y-1">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-studio-muted">
                  {t.licenseFilter}
                </span>
                <select
                  value={licenseFilter}
                  onChange={(e) => setLicenseFilter(e.target.value as License | 'all')}
                  className="w-full rounded-lg border border-studio-border bg-studio-bg px-2 py-1.5 text-xs text-slate-200"
                >
                  <option value="all">All</option>
                  <option value="private">Private</option>
                  <option value="cc0">CC0</option>
                  <option value="cc_by">CC-BY</option>
                  <option value="commercial_ok">Commercial OK</option>
                </select>
              </label>
            </div>

            {/* Rating Filter */}
            <div>
              <span className="mb-1 block text-[10px] font-semibold uppercase tracking-wider text-studio-muted">
                {t.ratingFilter}
              </span>
              <div className="flex items-center gap-1">
                {[1, 2, 3, 4, 5].map((star) => (
                  <button
                    key={star}
                    type="button"
                    onClick={() => setMinRating((prev) => (prev === star ? 0 : star))}
                    className="rounded p-1 hover:bg-studio-elevated"
                  >
                    <Star
                      className={`h-3.5 w-3.5 ${
                        star <= minRating ? 'fill-amber-400 text-amber-400' : 'text-slate-600'
                      }`}
                    />
                  </button>
                ))}
              </div>
            </div>

            {/* Top Tags */}
            {topTags.length > 0 && (
              <div>
                <span className="mb-1.5 block text-[10px] font-semibold uppercase tracking-wider text-studio-muted">
                  {t.tagsFilter}
                </span>
                <div className="flex flex-wrap gap-1">
                  {topTags.map(([tag, count]) => (
                    <button
                      key={tag}
                      type="button"
                      onClick={() => {
                        setActiveTab('gallery');
                        setTagFilter((prev) => (prev === tag ? null : tag));
                      }}
                      className={`rounded-md border px-1.5 py-0.5 text-[10px] transition ${
                        tagFilter === tag
                          ? 'border-cyan-400 bg-cyan-500/20 text-cyan-200'
                          : 'border-studio-border bg-studio-bg text-slate-300 hover:border-slate-500'
                      }`}
                    >
                      #{tag} <span className="text-slate-500">{count}</span>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        </nav>

        {/* Center Main View */}
        <main className="min-w-0 flex-1 overflow-hidden">
          {activeTab === 'gallery' && (
            <VirtualGallery
              assets={assets}
              selectedId={selectedId}
              api={api}
              emptyText={t.emptyGallery}
              onSelect={(a) => setSelectedId(a.id)}
              onDragOut={(a) => void handleCardDragOut(a)}
            />
          )}
          {activeTab === 'policy' && (
            <PolicyPanel
              api={api}
              node={node}
              spaces={spaces}
              t={t}
              onUpdated={() => {
                void refreshMetadata();
                void refreshAssets();
                void refreshSecondary();
              }}
              onNotify={notify}
            />
          )}
          {activeTab === 'lineage' && (
            <LineagePanel
              lineage={lineage}
              t={t}
              onSelectAssetId={(id) => {
                setSelectedId(id);
                setActiveTab('gallery');
              }}
            />
          )}
          {activeTab === 'jobs' && (
            <JobsAndMigratePanel
              api={api}
              jobs={jobs}
              t={t}
              onRefresh={() => {
                void refreshSecondary();
                void refreshAssets();
              }}
              onNotify={notify}
            />
          )}
        </main>

        {/* Right Studio Inspector (shown in Gallery tab) */}
        {activeTab === 'gallery' && (
          <AssetInspector
            assetId={selectedId}
            api={api}
            clientId={profile.clientId}
            spaces={spaces}
            t={t}
            extractTriggerSeq={extractTriggerSeq}
            onAssetUpdated={(updated) => {
              setAssets((prev) => prev.map((a) => (a.id === updated.id ? updated : a)));
            }}
            onClose={() => setSelectedId(null)}
            onNotify={notify}
          />
        )}
      </div>

      {/* Bottom Studio Status & Shortcuts Bar */}
      <footer className="flex h-7 shrink-0 items-center justify-between border-t border-studio-border bg-studio-panel px-4 font-mono text-[10px] text-studio-muted">
        <div className="flex items-center gap-3">
          <span>{assets.length} assets</span>
          {node && <span>node: {node.id}</span>}
          <span>{TauriBridge.isDesktop() ? 'Tauri v2 Native' : 'Web Preview Mode'}</span>
        </div>
        <div className="truncate">{t.shortcutsHint}</div>
      </footer>

      {/* Remove Folder & Prune Index Confirmation Modal */}
      {pendingRemoveFolder && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/75 p-4 backdrop-blur-sm">
          <div className="w-full max-w-md rounded-2xl border border-studio-border bg-studio-panel p-5 shadow-2xl">
            <h3 className="text-sm font-semibold text-slate-100">
              {locale === 'zh'
                ? `移除目录「${pendingRemoveFolder.name}」及索引？`
                : `Remove folder "${pendingRemoveFolder.name}" & index?`}
            </h3>
            <p className="mt-2 break-all font-mono text-[11px] text-slate-400">
              {pendingRemoveFolder.path}
            </p>
            <p className="mt-3 text-xs leading-relaxed text-slate-300">
              {locale === 'zh'
                ? `将从素材库移除该目录对应的 ${pendingRemoveFolder.asset_count} 条索引、向量与预览缓存。硬盘上的原素材文件不会被删除，随时可以重新拖入导入。`
                : `This will remove ${pendingRemoveFolder.asset_count} indexed asset record(s), vectors, and proxy caches from the library. Original files on disk are NEVER deleted.`}
            </p>
            <div className="mt-5 flex justify-end gap-2">
              <button
                type="button"
                disabled={removingFolder}
                onClick={() => setPendingRemoveFolder(null)}
                className="rounded-lg border border-studio-border px-3 py-1.5 text-xs text-slate-300 hover:bg-studio-elevated disabled:opacity-50"
              >
                {locale === 'zh' ? '取消' : 'Cancel'}
              </button>
              <button
                type="button"
                disabled={removingFolder}
                onClick={() => void handleConfirmRemoveFolder()}
                className="rounded-lg bg-rose-500 px-3 py-1.5 text-xs font-semibold text-white hover:bg-rose-400 disabled:opacity-50"
              >
                {removingFolder
                  ? locale === 'zh'
                    ? '清理中...'
                    : 'Removing...'
                  : locale === 'zh'
                    ? '确认移除索引'
                    : 'Remove & Prune Index'}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Native Zero-Copy Folder Drop Overlay */}
      {dropActive && (
        <div className="pointer-events-none fixed inset-0 z-50 flex items-center justify-center bg-slate-950/75 backdrop-blur-sm">
          <div className="flex flex-col items-center gap-3 rounded-3xl border-2 border-dashed border-cyan-400 bg-studio-panel/95 px-12 py-10 text-center shadow-2xl">
            <FolderCog className="h-12 w-12 text-cyan-400" />
            <div className="text-base font-semibold text-slate-100">
              {locale === 'zh'
                ? '松手即可原地索引文件夹（零拷贝）'
                : 'Drop folders here to index in-place (Zero Copy)'}
            </div>
            <div className="text-xs text-slate-400">
              {locale === 'zh'
                ? '不复制原素材，自动加入监听目录并扫描入库、排队 AI 向量 / 镜头 / 3D 分析'
                : 'Original files stay untouched on disk; automatically adds watch roots and queues AI analysis'}
            </div>
          </div>
        </div>
      )}

      {/* Toast Notification */}
      {toast && (
        <div className="fixed bottom-10 right-6 z-50 rounded-xl border border-cyan-500/40 bg-slate-900/95 px-4 py-2 text-xs text-cyan-100 shadow-2xl backdrop-blur-md">
          {toast}
        </div>
      )}
    </div>
  );
};

export default App;
