import React, { useEffect, useRef, useState } from 'react';
import {
  Box,
  Camera,
  Copy,
  Film,
  FolderOpen,
  GripVertical,
  Grid,
  Layers,
  Plus,
  Shield,
  Sparkles,
  Star,
  X,
} from 'lucide-react';
import { TauriBridge, detectClientOs } from '../api/bridge';
import type { AtujiiApiClient, PatchAssetInput } from '../api/client';
import {
  type TranslationDict,
  formatFileSize,
  formatTimecode,
} from '../i18n/translations';
import type {
  Asset,
  AssetDetail,
  ExtractFrameResponse,
  Inspect3dViewsResponse,
  InspectVideoFramesResponse,
  License,
  Render3dPassResponse,
  RenderPass,
  ResolvedAssetPaths,
  Space,
  Visibility,
} from '../types';

interface AssetInspectorProps {
  assetId: string | null;
  api: AtujiiApiClient;
  clientId: string;
  spaces: Space[];
  t: TranslationDict;
  extractTriggerSeq: number;
  onAssetUpdated: (updated: Asset) => void;
  onClose: () => void;
  onNotify: (msg: string) => void;
}

export const AssetInspector: React.FC<AssetInspectorProps> = ({
  assetId,
  api,
  clientId,
  spaces,
  t,
  extractTriggerSeq,
  onAssetUpdated,
  onClose,
  onNotify,
}) => {
  const [detail, setDetail] = useState<AssetDetail | null>(null);
  const [paths, setPaths] = useState<ResolvedAssetPaths | null>(null);
  const [loading, setLoading] = useState(false);

  // Video studio states
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [playheadMs, setPlayheadMs] = useState(0);
  const [contactSheet, setContactSheet] = useState<InspectVideoFramesResponse | null>(null);
  const [extractedFrame, setExtractedFrame] = useState<ExtractFrameResponse | null>(null);
  const [busyAction, setBusyAction] = useState<string | null>(null);

  // 3D studio states
  const [views3d, setViews3d] = useState<Inspect3dViewsResponse | null>(null);
  const [renderAngle, setRenderAngle] = useState('iso');
  const [renderPass, setRenderPass] = useState<RenderPass>('depth');
  const [rendered3d, setRendered3d] = useState<Render3dPassResponse | null>(null);

  // Tag input
  const [newTag, setNewTag] = useState('');

  useEffect(() => {
    if (!assetId) {
      setDetail(null);
      setPaths(null);
      setContactSheet(null);
      setExtractedFrame(null);
      setViews3d(null);
      setRendered3d(null);
      return;
    }

    let cancelled = false;
    setLoading(true);
    setContactSheet(null);
    setExtractedFrame(null);
    setViews3d(null);
    setRendered3d(null);
    setPlayheadMs(0);

    Promise.all([
      api.getAssetDetail(assetId),
      api.resolvePaths(assetId, clientId, detectClientOs()).catch(() => null),
    ])
      .then(([d, p]) => {
        if (cancelled) return;
        setDetail(d.detail);
        setPaths(p);
      })
      .catch((err: unknown) => {
        if (!cancelled) onNotify(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [assetId, api, clientId, onNotify]);

  // Trigger frame extraction when user presses `E` hotkey on a selected video
  useEffect(() => {
    if (extractTriggerSeq === 0 || !detail || detail.asset.modality !== 'video') return;
    void handleExtractFrame();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [extractTriggerSeq]);

  const applyPatch = async (patch: PatchAssetInput) => {
    if (!detail) return;
    try {
      const updated = await api.patchAsset(detail.asset.id, patch);
      setDetail((prev) => (prev ? { ...prev, asset: updated } : prev));
      onAssetUpdated(updated);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    }
  };

  const handleGenerateContactSheet = async () => {
    if (!detail) return;
    const duration = detail.asset.duration_ms ?? 10_000;
    const safeMaxEnd = Math.max(0, duration - 50);
    const startMs = Math.max(0, Math.min(playheadMs, Math.max(0, safeMaxEnd - 1000)));
    const endMs = Math.min(safeMaxEnd, startMs + Math.min(duration, 12_000));
    setBusyAction('sheet');
    try {
      const res = await api.generateContactSheet(
        detail.asset.id,
        startMs,
        Math.max(endMs, startMs),
        '4x3',
      );
      setContactSheet(res);
      onNotify(`Rendered 4×3 Contact Sheet (${res.frame_timestamps_ms.length} frames)`);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleExtractFrame = async () => {
    if (!detail) return;
    setBusyAction('frame');
    try {
      const res = await api.extractFrame(detail.asset.id, playheadMs, 'png');
      setExtractedFrame(res);
      onNotify(`Extracted lossless PNG @ ${formatTimecode(res.timestamp_ms)}`);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleInspect3dViews = async () => {
    if (!detail) return;
    setBusyAction('views3d');
    try {
      const res = await api.inspect3dViews(detail.asset.id);
      setViews3d(res);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleRender3dPass = async () => {
    if (!detail) return;
    setBusyAction('render3d');
    try {
      const res = await api.render3dPass(detail.asset.id, renderAngle, renderPass, 1024, 1024);
      setRendered3d(res);
      onNotify(`Rendered 3D ${renderPass.toUpperCase()} pass (${renderAngle})`);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleNativeDrag = async (source: string, hint: string) => {
    try {
      const res = await TauriBridge.startNativeDrag({
        sourcePathOrUrl: source,
        filenameHint: hint,
        bearerToken: api.bearerToken,
      });
      if (res.ok) {
        onNotify(`Dragged out: ${hint}`);
      } else {
        await navigator.clipboard?.writeText(source).catch(() => {});
        onNotify(res.message ?? 'Copied path/URL to clipboard');
      }
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    }
  };

  if (!assetId) {
    return (
      <aside className="flex w-[400px] shrink-0 flex-col items-center justify-center border-l border-studio-border bg-studio-panel p-6 text-center">
        <Sparkles className="mb-2 h-8 w-8 text-slate-600" />
        <p className="text-xs leading-relaxed text-studio-muted">{t.inspectorEmpty}</p>
      </aside>
    );
  }

  if (loading || !detail) {
    return (
      <aside className="flex w-[400px] shrink-0 items-center justify-center border-l border-studio-border bg-studio-panel text-xs text-studio-muted">
        Loading…
      </aside>
    );
  }

  const { asset, video_shots: shots, model_views: views } = detail;
  const filename = asset.rel_path.split('/').pop() ?? asset.rel_path;
  const totalDur = Math.max(asset.duration_ms ?? 1, 1);

  const promptText =
    asset.extra_meta && typeof asset.extra_meta.prompt_text === 'string'
      ? asset.extra_meta.prompt_text
      : null;

  return (
    <aside className="flex w-[420px] shrink-0 flex-col border-l border-studio-border bg-studio-panel">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-studio-border px-4 py-3">
        <div className="min-w-0">
          <h2 className="truncate text-sm font-semibold text-slate-100" title={asset.rel_path}>
            {filename}
          </h2>
          <p className="truncate font-mono text-[11px] text-studio-muted">
            {asset.modality} · {formatFileSize(asset.file_size)}
            {asset.width && asset.height ? ` · ${asset.width}×${asset.height}` : ''}
            {asset.fps ? ` · ${asset.fps.toFixed(1)}fps` : ''}
          </p>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="rounded-lg p-1.5 text-slate-400 hover:bg-studio-elevated hover:text-slate-100"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Scrollable Inspector Body */}
      <div className="flex-1 space-y-5 overflow-y-auto p-4">
        {/* Media Preview */}
        {asset.modality === 'video' && (
          <div className="space-y-3">
            <div className="overflow-hidden rounded-xl border border-studio-border bg-black">
              <video
                ref={videoRef}
                src={api.streamUrl(asset.id)}
                controls
                onTimeUpdate={(e) => setPlayheadMs(Math.round(e.currentTarget.currentTime * 1000))}
                className="aspect-video w-full"
              />
            </div>

            <div className="flex items-center justify-between gap-2">
              <span className="font-mono text-xs text-amber-300">
                @ {formatTimecode(playheadMs)}
              </span>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  disabled={busyAction !== null}
                  onClick={handleGenerateContactSheet}
                  className="inline-flex items-center gap-1 rounded-lg border border-studio-border bg-studio-elevated px-2.5 py-1.5 text-[11px] font-medium text-slate-200 hover:border-amber-400/60 hover:text-amber-200 disabled:opacity-50"
                >
                  <Grid className="h-3.5 w-3.5" />
                  {busyAction === 'sheet' ? '...' : t.generateContactSheet}
                </button>
                <button
                  type="button"
                  disabled={busyAction !== null}
                  onClick={handleExtractFrame}
                  className="inline-flex items-center gap-1 rounded-lg bg-cyan-500/20 px-2.5 py-1.5 text-[11px] font-semibold text-cyan-200 ring-1 ring-cyan-500/40 hover:bg-cyan-500/30 disabled:opacity-50"
                >
                  <Camera className="h-3.5 w-3.5" />
                  {busyAction === 'frame' ? '...' : t.extractFrame}
                </button>
              </div>
            </div>

            {/* Extracted Frame Output + Drag-Out */}
            {extractedFrame?.download_url && (
              <div className="rounded-xl border border-cyan-500/40 bg-cyan-950/20 p-2.5">
                <div className="mb-2 flex items-center justify-between">
                  <span className="font-mono text-[11px] text-cyan-300">
                    PNG @ {formatTimecode(extractedFrame.timestamp_ms)}
                  </span>
                  <button
                    type="button"
                    onClick={() =>
                      handleNativeDrag(
                        extractedFrame.local_path ?? api.withMediaAuth(extractedFrame.download_url!),
                        `${asset.id}_${extractedFrame.timestamp_ms}ms.png`,
                      )
                    }
                    className="inline-flex items-center gap-1 rounded-md bg-cyan-500 px-2 py-1 text-[11px] font-semibold text-slate-950 hover:bg-cyan-400"
                  >
                    <GripVertical className="h-3 w-3" />
                    {t.dragToNle}
                  </button>
                </div>
                <img
                  src={api.withMediaAuth(extractedFrame.download_url)}
                  alt="Extracted frame"
                  className="w-full rounded-lg border border-studio-border"
                />
              </div>
            )}

            {/* Contact Sheet Preview */}
            {contactSheet?.contact_sheet_url && (
              <div className="rounded-xl border border-amber-500/40 bg-amber-950/15 p-2.5">
                <div className="mb-1.5 flex items-center justify-between text-[11px] text-amber-200">
                  <span>Contact Sheet ({contactSheet.frame_timestamps_ms.length} frames)</span>
                  <span className="font-mono">
                    {formatTimecode(contactSheet.frame_timestamps_ms[0])} –{' '}
                    {formatTimecode(
                      contactSheet.frame_timestamps_ms[contactSheet.frame_timestamps_ms.length - 1],
                    )}
                  </span>
                </div>
                <img
                  src={api.withMediaAuth(contactSheet.contact_sheet_url)}
                  alt="Contact sheet"
                  className="w-full rounded-lg border border-studio-border"
                />
              </div>
            )}

            {/* Interactive Shot Timeline */}
            <div className="space-y-2 rounded-xl border border-studio-border bg-studio-bg/60 p-3">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-200">
                  <Film className="h-3.5 w-3.5 text-amber-400" />
                  {t.videoTimeline} ({shots.length})
                </span>
              </div>

              {shots.length > 0 ? (
                <>
                  {/* Proportional Shot Bar */}
                  <div className="flex h-3 w-full overflow-hidden rounded-md bg-slate-900">
                    {shots.map((s, idx) => {
                      const pct = Math.max(((s.end_ms - s.start_ms) / totalDur) * 100, 3);
                      const active = playheadMs >= s.start_ms && playheadMs <= s.end_ms;
                      return (
                        <button
                          key={s.id}
                          type="button"
                          title={`Shot #${s.shot_index + 1}: ${formatTimecode(s.start_ms)} - ${formatTimecode(s.end_ms)}`}
                          onClick={() => {
                            if (videoRef.current) {
                              videoRef.current.currentTime = s.keyframe_ms / 1000;
                            }
                            setPlayheadMs(s.keyframe_ms);
                          }}
                          style={{ width: `${pct}%` }}
                          className={`h-full border-r border-slate-950 transition ${
                            active
                              ? 'bg-amber-400'
                              : idx % 2 === 0
                                ? 'bg-amber-600/50 hover:bg-amber-500/70'
                                : 'bg-cyan-600/50 hover:bg-cyan-500/70'
                          }`}
                        />
                      );
                    })}
                  </div>

                  {/* Shot List */}
                  <div className="max-h-52 space-y-1.5 overflow-y-auto pr-1">
                    {shots.map((s) => (
                      <button
                        key={s.id}
                        type="button"
                        onClick={() => {
                          if (videoRef.current) {
                            videoRef.current.currentTime = s.keyframe_ms / 1000;
                          }
                          setPlayheadMs(s.keyframe_ms);
                        }}
                        className="w-full rounded-lg border border-studio-border bg-studio-panel p-2 text-left transition hover:border-amber-400/60"
                      >
                        <div className="flex items-center justify-between font-mono text-[10px] text-amber-300">
                          <span>
                            #{s.shot_index + 1} · {formatTimecode(s.start_ms)} –{' '}
                            {formatTimecode(s.end_ms)}
                          </span>
                          {s.camera_motion && (
                            <span className="rounded bg-slate-800 px-1.5 py-0.5 text-slate-300">
                              {s.camera_motion}
                            </span>
                          )}
                        </div>
                        {s.caption && (
                          <p className="mt-1 text-[11px] text-slate-200">{s.caption}</p>
                        )}
                        {s.transcript && (
                          <p className="mt-0.5 text-[11px] italic text-cyan-300/90">
                            “{s.transcript}”
                          </p>
                        )}
                      </button>
                    ))}
                  </div>
                </>
              ) : (
                <p className="text-[11px] text-studio-muted">
                  No video shots indexed yet (wait for background `video_shots` job).
                </p>
              )}
            </div>
          </div>
        )}

        {asset.modality === 'image' && (
          <div className="space-y-2">
            <img
              src={api.thumbUrl(asset.id)}
              alt={filename}
              className="max-h-64 w-full rounded-xl border border-studio-border bg-black object-contain"
            />
            {promptText && (
              <div className="rounded-xl border border-studio-border bg-studio-bg/70 p-3">
                <p className="mb-1 text-[11px] font-semibold text-cyan-300">{t.comfyPrompt}</p>
                <p className="break-words font-mono text-[11px] leading-relaxed text-slate-300">
                  {promptText}
                </p>
              </div>
            )}
          </div>
        )}

        {asset.modality === 'model_3d' && (
          <div className="space-y-3 rounded-xl border border-studio-border bg-studio-bg/60 p-3">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-violet-300">
                <Box className="h-3.5 w-3.5" />
                {t.views3d}
              </span>
              <button
                type="button"
                disabled={busyAction !== null}
                onClick={handleInspect3dViews}
                className="rounded-md border border-violet-500/40 bg-violet-500/20 px-2 py-1 text-[11px] font-medium text-violet-200 hover:bg-violet-500/30"
              >
                {busyAction === 'views3d' ? '...' : '4-View'}
              </button>
            </div>

            {/* 4-View Grid */}
            {(views3d?.views.length || views.length > 0) && (
              <div className="grid grid-cols-2 gap-2">
                {(views3d
                  ? views3d.views.map(([angle, url]) => ({
                      angle,
                      url: url.startsWith('http') ? api.withMediaAuth(url) : api.cacheFileUrl(url),
                    }))
                  : views.map((v) => ({
                      angle: v.view_angle,
                      url: api.cacheFileUrl(v.proxy_path),
                    }))
                ).map((item) => (
                  <div
                    key={item.angle}
                    className="relative overflow-hidden rounded-lg border border-studio-border bg-slate-950"
                  >
                    <img src={item.url} alt={item.angle} className="aspect-square w-full object-cover" />
                    <span className="absolute left-1.5 top-1.5 rounded bg-black/75 px-1.5 py-0.5 font-mono text-[10px] uppercase text-violet-200">
                      {item.angle}
                    </span>
                  </div>
                ))}
              </div>
            )}

            {/* Geometry / Rig Summary */}
            {asset.extra_meta && (
              <div className="grid grid-cols-3 gap-2 font-mono text-[11px]">
                <div className="rounded-lg bg-studio-panel p-2">
                  <div className="text-[10px] text-studio-muted">TRIS</div>
                  <div className="text-slate-100">
                    {String(asset.extra_meta.triangle_count ?? '-')}
                  </div>
                </div>
                <div className="rounded-lg bg-studio-panel p-2">
                  <div className="text-[10px] text-studio-muted">RIGGED</div>
                  <div className="text-slate-100">
                    {asset.extra_meta.has_rig ? 'YES' : 'NO'}
                  </div>
                </div>
                <div className="rounded-lg bg-studio-panel p-2">
                  <div className="text-[10px] text-studio-muted">ANIMS</div>
                  <div className="text-slate-100">
                    {Array.isArray(asset.extra_meta.animations)
                      ? asset.extra_meta.animations.length
                      : 0}
                  </div>
                </div>
              </div>
            )}

            {/* On-Demand Control Pass Renderer */}
            <div className="flex flex-wrap items-center gap-2 pt-1">
              <select
                value={renderAngle}
                onChange={(e) => setRenderAngle(e.target.value)}
                className="rounded-lg border border-studio-border bg-studio-panel px-2 py-1.5 text-xs text-slate-200"
              >
                <option value="iso">ISO</option>
                <option value="front">FRONT</option>
                <option value="side">SIDE</option>
                <option value="back">BACK</option>
              </select>
              <select
                value={renderPass}
                onChange={(e) => setRenderPass(e.target.value as RenderPass)}
                className="rounded-lg border border-studio-border bg-studio-panel px-2 py-1.5 text-xs text-slate-200"
              >
                <option value="depth">Depth Map</option>
                <option value="rgb">RGB PBR</option>
                <option value="wireframe">Wireframe</option>
                <option value="normal">Normal Map</option>
              </select>
              <button
                type="button"
                disabled={busyAction !== null}
                onClick={handleRender3dPass}
                className="inline-flex flex-1 items-center justify-center gap-1 rounded-lg bg-violet-500/25 px-3 py-1.5 text-xs font-semibold text-violet-200 ring-1 ring-violet-500/40 hover:bg-violet-500/35 disabled:opacity-50"
              >
                <Layers className="h-3.5 w-3.5" />
                {busyAction === 'render3d' ? '...' : t.renderPass}
              </button>
            </div>

            {rendered3d?.download_url && (
              <div className="rounded-lg border border-violet-500/40 bg-violet-950/20 p-2">
                <div className="mb-1.5 flex items-center justify-between">
                  <span className="font-mono text-[10px] uppercase text-violet-200">
                    {rendered3d.pass} pass
                  </span>
                  <button
                    type="button"
                    onClick={() =>
                      handleNativeDrag(
                        rendered3d.local_path ?? api.withMediaAuth(rendered3d.download_url!),
                        `${asset.id}_${renderAngle}_${rendered3d.pass}.png`,
                      )
                    }
                    className="inline-flex items-center gap-1 rounded bg-violet-500 px-2 py-0.5 text-[10px] font-semibold text-white"
                  >
                    <GripVertical className="h-3 w-3" />
                    {t.dragToNle}
                  </button>
                </div>
                <img
                  src={api.withMediaAuth(rendered3d.download_url)}
                  alt="Rendered 3D pass"
                  className="w-full rounded border border-studio-border"
                />
              </div>
            )}
          </div>
        )}

        {/* Native Drag-Out + Zero-Copy SMB Path */}
        <div className="space-y-2 rounded-xl border border-studio-border bg-studio-bg/60 p-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-slate-200">{t.smbZeroCopy}</span>
            <button
              type="button"
              onClick={() =>
                handleNativeDrag(
                  paths?.mapped_local_path ?? api.streamUrl(asset.id),
                  filename,
                )
              }
              className="inline-flex items-center gap-1 rounded-lg bg-cyan-500 px-2.5 py-1 text-[11px] font-semibold text-slate-950 hover:bg-cyan-400"
            >
              <GripVertical className="h-3.5 w-3.5" />
              {t.dragToNle}
            </button>
          </div>
          <div className="flex items-center gap-1.5 rounded-lg border border-studio-border bg-studio-panel px-2.5 py-1.5 font-mono text-[11px] text-slate-300">
            <span className="min-w-0 flex-1 truncate" title={paths?.mapped_local_path ?? asset.rel_path}>
              {paths?.mapped_local_path ?? asset.rel_path}
            </span>
            <button
              type="button"
              title={t.copyPath}
              onClick={() => {
                void navigator.clipboard?.writeText(paths?.mapped_local_path ?? asset.rel_path);
                onNotify('Path copied');
              }}
              className="text-slate-400 hover:text-cyan-300"
            >
              <Copy className="h-3.5 w-3.5" />
            </button>
            {paths?.mapped_local_path && TauriBridge.isDesktop() && (
              <button
                type="button"
                onClick={() => void TauriBridge.revealInFileManager(paths.mapped_local_path!)}
                className="text-slate-400 hover:text-cyan-300"
              >
                <FolderOpen className="h-3.5 w-3.5" />
              </button>
            )}
          </div>
        </div>

        {/* Curation & Multi-Tenant Sharing Controls */}
        <div className="space-y-3 rounded-xl border border-studio-border bg-studio-bg/60 p-3">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
            <Shield className="h-3.5 w-3.5 text-emerald-400" />
            {t.curationPrivacy}
          </div>

          {/* Star Rating */}
          <div className="flex items-center justify-between">
            <span className="text-xs text-studio-muted">Rating (keys 1–5)</span>
            <div className="flex items-center gap-1">
              {[1, 2, 3, 4, 5].map((star) => (
                <button
                  key={star}
                  type="button"
                  onClick={() => void applyPatch({ rating: asset.rating === star ? 0 : star })}
                  className="p-0.5"
                >
                  <Star
                    className={`h-4 w-4 ${
                      star <= asset.rating
                        ? 'fill-amber-400 text-amber-400'
                        : 'text-slate-600 hover:text-amber-300'
                    }`}
                  />
                </button>
              ))}
            </div>
          </div>

          {/* Space / Visibility / License */}
          <div className="grid grid-cols-3 gap-2">
            <label className="space-y-1">
              <span className="block text-[10px] uppercase text-studio-muted">Space</span>
              <select
                value={asset.space_id}
                onChange={(e) => void applyPatch({ space_id: e.target.value })}
                className="w-full rounded-lg border border-studio-border bg-studio-panel px-2 py-1.5 text-xs text-slate-200"
              >
                {spaces.map((sp) => (
                  <option key={sp.id} value={sp.id}>
                    {sp.name}
                  </option>
                ))}
              </select>
            </label>

            <label className="space-y-1">
              <span className="block text-[10px] uppercase text-studio-muted">Visibility</span>
              <select
                value={asset.visibility}
                onChange={(e) => void applyPatch({ visibility: e.target.value as Visibility })}
                className="w-full rounded-lg border border-studio-border bg-studio-panel px-2 py-1.5 text-xs text-slate-200"
              >
                <option value="private">Private</option>
                <option value="space">Space</option>
                <option value="public">Public</option>
              </select>
            </label>

            <label className="space-y-1">
              <span className="block text-[10px] uppercase text-studio-muted">License</span>
              <select
                value={asset.license}
                onChange={(e) => void applyPatch({ license: e.target.value as License })}
                className="w-full rounded-lg border border-studio-border bg-studio-panel px-2 py-1.5 text-xs text-slate-200"
              >
                <option value="private">Private</option>
                <option value="cc0">CC0</option>
                <option value="cc_by">CC-BY</option>
                <option value="commercial_ok">Commercial</option>
              </select>
            </label>
          </div>

          {/* Tags editor */}
          <div className="space-y-2">
            <div className="flex flex-wrap gap-1.5">
              {asset.tags.map((tag) => (
                <span
                  key={tag}
                  className="inline-flex items-center gap-1 rounded-md border border-studio-border bg-studio-panel px-2 py-0.5 text-[11px] text-slate-200"
                >
                  #{tag}
                  <button
                    type="button"
                    onClick={() =>
                      void applyPatch({ tags: asset.tags.filter((existing) => existing !== tag) })
                    }
                    className="text-slate-500 hover:text-rose-400"
                  >
                    ×
                  </button>
                </span>
              ))}
            </div>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                const clean = newTag.trim();
                if (!clean) return;
                if (!asset.tags.includes(clean)) {
                  void applyPatch({ tags: [...asset.tags, clean] });
                }
                setNewTag('');
              }}
              className="flex gap-1.5"
            >
              <input
                value={newTag}
                onChange={(e) => setNewTag(e.target.value)}
                placeholder="Add tag…"
                className="min-w-0 flex-1 rounded-lg border border-studio-border bg-studio-panel px-2.5 py-1 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
              />
              <button
                type="submit"
                className="inline-flex items-center gap-1 rounded-lg border border-studio-border bg-studio-elevated px-2.5 py-1 text-xs text-slate-200 hover:border-cyan-400"
              >
                <Plus className="h-3.5 w-3.5" />
              </button>
            </form>
          </div>
        </div>
      </div>
    </aside>
  );
};
