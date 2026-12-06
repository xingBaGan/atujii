import { invoke } from '@tauri-apps/api/core';
import { getCurrentWebview, type DragDropEvent } from '@tauri-apps/api/webview';
import type { EmbeddedNodeInfo } from '../types';

declare global {
  interface Window {
    __TAURI_INTERNALS__?: unknown;
  }
}

/** 1x1 transparent PNG fallback icon used by `tauri-plugin-drag` when dragging non-image files. */
const FALLBACK_DRAG_ICON =
  'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=';

export function isTauriRuntime(): boolean {
  return typeof window !== 'undefined' && Boolean(window.__TAURI_INTERNALS__);
}

export function detectClientOs(): string {
  if (typeof navigator === 'undefined') return 'linux';
  const ua = navigator.userAgent.toLowerCase();
  if (ua.includes('win')) return 'windows';
  if (ua.includes('mac')) return 'macos';
  return 'linux';
}

/**
 * Bridge between the React studio UI and native Tauri v2 desktop capabilities:
 *  - Embedded `atujii-node` discovery
 *  - Native OS drag-out (`tauri-plugin-drag`) into Jianying / Premiere Pro / Blender / ComfyUI
 *  - Native folder & JSON file pickers (`tauri-plugin-dialog`)
 *  - File manager reveal (Finder / Explorer)
 *
 * Gracefully degrades in pure Web browser preview (`npm run dev`).
 */
export const TauriBridge = {
  isDesktop: isTauriRuntime,

  async getEmbeddedNodeInfo(): Promise<EmbeddedNodeInfo | null> {
    if (!isTauriRuntime()) return null;
    try {
      return await invoke<EmbeddedNodeInfo>('get_embedded_node_info');
    } catch {
      return null;
    }
  },

  async pickDirectory(): Promise<string | null> {
    if (!isTauriRuntime()) return null;
    return await invoke<string | null>('pick_directory');
  },

  async resolveDroppedDirectories(paths: string[]): Promise<string[]> {
    if (!isTauriRuntime()) return [];
    return await invoke<string[]>('resolve_dropped_directories', { paths });
  },

  async onDragDropEvent(handler: (payload: DragDropEvent) => void): Promise<() => void> {
    if (!isTauriRuntime()) return () => {};
    return await getCurrentWebview().onDragDropEvent((event) => {
      handler(event.payload);
    });
  },

  async pickLegacyJson(): Promise<{ path: string; content: string } | null> {
    if (!isTauriRuntime()) return null;
    const res = await invoke<[string, string] | null>('pick_json_file');
    if (!res) return null;
    return { path: res[0], content: res[1] };
  },

  async revealInFileManager(path: string): Promise<void> {
    if (!isTauriRuntime()) return;
    await invoke('reveal_in_file_manager', { path });
  },

  /**
   * Starts a native OS file drag-out operation (copy mode) so users can drop frames,
   * clips, or 3D Depth/Normal maps directly onto Jianying, Premiere Pro, Blender, or ComfyUI.
   */
  async startNativeDrag(params: {
    sourcePathOrUrl: string;
    filenameHint?: string;
    bearerToken?: string;
  }): Promise<{ ok: boolean; path?: string; message?: string }> {
    if (!isTauriRuntime()) {
      return {
        ok: false,
        message: 'Native drag-out requires Tauri v2 desktop runtime (copying URL/path instead).',
      };
    }

    const materializedPath = await invoke<string>('prepare_drag_file', {
      sourcePathOrUrl: params.sourcePathOrUrl,
      filenameHint: params.filenameHint ?? null,
      bearerToken: params.bearerToken || null,
    });

    await invoke('plugin:drag|start_drag', {
      item: [materializedPath],
      image: FALLBACK_DRAG_ICON,
      mode: 'copy',
    });

    return { ok: true, path: materializedPath };
  },
};
