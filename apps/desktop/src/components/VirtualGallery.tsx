import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Box,
  Film,
  GripVertical,
  Image as ImageIcon,
  Lock,
  Music,
  Star,
  Users,
  Globe,
} from 'lucide-react';
import type { AtujiiApiClient } from '../api/client';
import { formatTimecode } from '../i18n/translations';
import type { Asset, Modality, Visibility } from '../types';

interface VirtualGalleryProps {
  assets: Asset[];
  selectedId: string | null;
  api: AtujiiApiClient;
  emptyText: string;
  onSelect: (asset: Asset) => void;
  onDragOut: (asset: Asset) => void;
}

const CARD_HEIGHT = 248;
const GAP = 14;
const ROW_STRIDE = CARD_HEIGHT + GAP;

function modalityStyle(m: Modality): { label: string; cls: string; icon: React.ReactNode } {
  switch (m) {
    case 'image':
      return {
        label: 'IMG',
        cls: 'bg-cyan-500/20 text-cyan-300 border-cyan-500/40',
        icon: <ImageIcon className="h-3 w-3" />,
      };
    case 'video':
      return {
        label: 'VID',
        cls: 'bg-amber-500/20 text-amber-300 border-amber-500/40',
        icon: <Film className="h-3 w-3" />,
      };
    case 'model_3d':
      return {
        label: '3D',
        cls: 'bg-violet-500/20 text-violet-300 border-violet-500/40',
        icon: <Box className="h-3 w-3" />,
      };
    case 'audio':
      return {
        label: 'AUD',
        cls: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40',
        icon: <Music className="h-3 w-3" />,
      };
  }
}

function visibilityIcon(v: Visibility): React.ReactNode {
  if (v === 'public') return <Globe className="h-3 w-3 text-emerald-400" />;
  if (v === 'space') return <Users className="h-3 w-3 text-sky-400" />;
  return <Lock className="h-3 w-3 text-slate-400" />;
}

interface GalleryCardProps {
  asset: Asset;
  selected: boolean;
  api: AtujiiApiClient;
  onSelect: (asset: Asset) => void;
  onDragOut: (asset: Asset) => void;
}

const GalleryCard: React.FC<GalleryCardProps> = React.memo(
  ({ asset, selected, api, onSelect, onDragOut }) => {
    const [imgFailed, setImgFailed] = useState(false);
    const [scrubRatio, setScrubRatio] = useState<number | null>(null);

    const badge = modalityStyle(asset.modality);
    const filename = asset.rel_path.split('/').pop() ?? asset.rel_path;
    const hasRig = Boolean(
      asset.modality === 'model_3d' &&
        asset.extra_meta &&
        (asset.extra_meta as { has_rig?: boolean }).has_rig,
    );

    const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
      if (asset.modality !== 'video' || !asset.duration_ms) return;
      const rect = e.currentTarget.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(rect.width, 1)));
      setScrubRatio(ratio);
    };

    const scrubMs =
      scrubRatio != null && asset.duration_ms ? Math.round(scrubRatio * asset.duration_ms) : null;

    return (
      <div
        onClick={() => onSelect(asset)}
        className={`group relative flex h-[248px] cursor-pointer flex-col overflow-hidden rounded-xl border transition-all ${
          selected
            ? 'border-cyan-400 bg-studio-elevated shadow-[0_0_0_1px_rgba(34,211,238,0.45)]'
            : 'border-studio-border bg-studio-panel hover:border-slate-500/80 hover:bg-studio-elevated/70'
        }`}
      >
        {/* Visual Preview Area */}
        <div
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setScrubRatio(null)}
          className="relative h-[164px] w-full overflow-hidden bg-slate-950/90"
        >
          {!imgFailed && asset.modality !== 'audio' ? (
            <img
              src={api.thumbUrl(asset.id)}
              alt={filename}
              loading="lazy"
              onError={() => setImgFailed(true)}
              className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-[1.03]"
            />
          ) : (
            <div className="flex h-full w-full flex-col items-center justify-center gap-1.5 text-slate-500">
              <div className="rounded-lg border border-studio-border bg-studio-panel p-3">
                {badge.icon}
              </div>
              <span className="font-mono text-[11px] uppercase tracking-wider">.{asset.ext}</span>
            </div>
          )}

          {/* Top-left Modality + Rig badges */}
          <div className="absolute left-2 top-2 flex items-center gap-1">
            <span
              className={`inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 font-mono text-[10px] font-semibold backdrop-blur-md ${badge.cls}`}
            >
              {badge.icon}
              {badge.label}
            </span>
            {hasRig && (
              <span className="rounded-md border border-fuchsia-500/40 bg-fuchsia-500/20 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-fuchsia-200 backdrop-blur-md">
                RIG
              </span>
            )}
          </div>

          {/* Top-right Quick Native Drag-Out Handle */}
          <button
            type="button"
            title="Drag out to CapCut / PR / Blender"
            onClick={(e) => {
              e.stopPropagation();
              onDragOut(asset);
            }}
            className="absolute right-2 top-2 inline-flex items-center gap-1 rounded-md border border-slate-700/80 bg-slate-900/80 px-1.5 py-1 text-[10px] text-slate-300 opacity-0 backdrop-blur-md transition hover:border-cyan-400 hover:text-cyan-300 group-hover:opacity-100"
          >
            <GripVertical className="h-3 w-3" />
          </button>

          {/* Bottom-right Duration / Resolution pill */}
          <div className="absolute bottom-2 right-2 flex items-center gap-1">
            {asset.duration_ms != null && (
              <span className="rounded bg-black/75 px-1.5 py-0.5 font-mono text-[10px] text-amber-200 backdrop-blur-sm">
                {scrubMs != null ? formatTimecode(scrubMs) : formatTimecode(asset.duration_ms)}
              </span>
            )}
            {asset.width && asset.height && (
              <span className="rounded bg-black/70 px-1.5 py-0.5 font-mono text-[10px] text-slate-300 backdrop-blur-sm">
                {asset.width}×{asset.height}
              </span>
            )}
          </div>

          {/* Video Hover Scrub Timeline Indicator */}
          {scrubRatio != null && (
            <div className="absolute bottom-0 left-0 right-0 h-1 bg-slate-900/90">
              <div
                className="h-full bg-amber-400 transition-[width] duration-75"
                style={{ width: `${Math.round(scrubRatio * 100)}%` }}
              />
            </div>
          )}
        </div>

        {/* Dominant Color Strip */}
        {asset.dominant_colors.length > 0 && (
          <div className="flex h-1 w-full">
            {asset.dominant_colors.slice(0, 5).map((hex, i) => (
              <div key={`${hex}-${i}`} className="flex-1" style={{ backgroundColor: hex }} />
            ))}
          </div>
        )}

        {/* Metadata Footer */}
        <div className="flex flex-1 flex-col justify-between px-2.5 py-2">
          <div className="flex items-center justify-between gap-2">
            <p className="truncate text-xs font-medium text-slate-100" title={asset.rel_path}>
              {filename}
            </p>
            <span title={`${asset.visibility} / ${asset.license}`}>
              {visibilityIcon(asset.visibility)}
            </span>
          </div>

          <div className="flex items-center justify-between gap-2">
            <div className="flex min-w-0 flex-1 items-center gap-1 overflow-hidden">
              {asset.tags.slice(0, 2).map((tag) => (
                <span
                  key={tag}
                  className="truncate rounded bg-slate-800/90 px-1.5 py-0.5 text-[10px] text-slate-300"
                >
                  #{tag}
                </span>
              ))}
              {asset.tags.length === 0 && (
                <span className="truncate text-[10px] text-slate-500">{asset.space_id}</span>
              )}
            </div>

            {asset.rating > 0 && (
              <span className="inline-flex items-center gap-0.5 font-mono text-[10px] text-amber-400">
                <Star className="h-2.5 w-2.5 fill-amber-400" />
                {asset.rating}
              </span>
            )}
          </div>
        </div>
      </div>
    );
  },
);

GalleryCard.displayName = 'GalleryCard';

/**
 * Windowed virtualized gallery rendering only visible rows + 2 overscan rows
 * so libraries with 10,000+ multimodal assets scroll at a locked 60fps.
 */
export const VirtualGallery: React.FC<VirtualGalleryProps> = ({
  assets,
  selectedId,
  api,
  emptyText,
  onSelect,
  onDragOut,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [viewport, setViewport] = useState({ width: 960, height: 640 });
  const [scrollTop, setScrollTop] = useState(0);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const obs = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (rect) {
        setViewport({ width: rect.width, height: rect.height });
      }
    });
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  const columns = useMemo(() => {
    const usable = Math.max(viewport.width - 32, 240);
    return Math.max(1, Math.min(6, Math.floor((usable + GAP) / (230 + GAP))));
  }, [viewport.width]);

  const totalRows = Math.ceil(assets.length / columns);
  const totalHeight = Math.max(totalRows * ROW_STRIDE + 24, viewport.height);

  const startRow = Math.max(0, Math.floor(scrollTop / ROW_STRIDE) - 2);
  const endRow = Math.min(
    totalRows,
    Math.ceil((scrollTop + viewport.height) / ROW_STRIDE) + 2,
  );

  if (assets.length === 0) {
    return (
      <div className="studio-grid-bg flex h-full flex-col items-center justify-center p-10 text-center">
        <div className="max-w-md rounded-2xl border border-studio-border bg-studio-panel/90 p-6">
          <ImageIcon className="mx-auto mb-3 h-10 w-10 text-slate-500" />
          <p className="text-sm leading-relaxed text-slate-300">{emptyText}</p>
        </div>
      </div>
    );
  }

  const visibleRows: number[] = [];
  for (let r = startRow; r < endRow; r++) {
    visibleRows.push(r);
  }

  return (
    <div
      ref={containerRef}
      onScroll={(e) => setScrollTop(e.currentTarget.scrollTop)}
      className="studio-grid-bg h-full overflow-y-auto px-4 py-4"
    >
      <div className="relative w-full" style={{ height: `${totalHeight}px` }}>
        {visibleRows.map((rowIdx) => {
          const rowStart = rowIdx * columns;
          const rowItems = assets.slice(rowStart, rowStart + columns);
          return (
            <div
              key={rowIdx}
              className="absolute left-0 right-0 grid"
              style={{
                top: `${rowIdx * ROW_STRIDE}px`,
                gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))`,
                gap: `${GAP}px`,
              }}
            >
              {rowItems.map((asset) => (
                <GalleryCard
                  key={asset.id}
                  asset={asset}
                  selected={asset.id === selectedId}
                  api={api}
                  onSelect={onSelect}
                  onDragOut={onDragOut}
                />
              ))}
            </div>
          );
        })}
      </div>
    </div>
  );
};
