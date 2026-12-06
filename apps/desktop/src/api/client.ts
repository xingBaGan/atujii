import type {
  Asset,
  AssetDetailResponse,
  AssetLineage,
  ExtractFrameResponse,
  HealthResponse,
  Inspect3dViewsResponse,
  InspectVideoFramesResponse,
  JobRecord,
  LegacyMigrationReport,
  License,
  Modality,
  NodeInfo,
  PathMapping,
  Render3dPassResponse,
  RenderPass,
  ResolvedAssetPaths,
  RootFolderSummary,
  RootPathRule,
  ScanReport,
  SearchAssetsResponse,
  Space,
  SpaceAccessMode,
  Visibility,
} from '../types';

export interface ListAssetsQuery {
  modality?: Modality;
  space_id?: string;
  visibility?: Visibility;
  license?: License;
  root_path?: string;
  tag?: string;
  color?: string;
  color_precision?: number;
  min_rating?: number;
  limit?: number;
  offset?: number;
}

export interface PatchAssetInput {
  visibility?: Visibility;
  license?: License;
  space_id?: string;
  tags?: string[];
  rating?: number;
  ai_summary?: string;
}

/**
 * Transport-agnostic HTTP client connecting identically to:
 *  - Embedded local `atujii-node` inside Tauri v2
 *  - Personal LAN / Tailscale NAS `atujii-node`
 *  - Phase 4 central `atujii-registry`
 */
export class AtujiiApiClient {
  readonly baseUrl: string;
  readonly bearerToken: string;

  constructor(baseUrl: string, bearerToken = '') {
    this.baseUrl = baseUrl.trim().replace(/\/+$/, '');
    this.bearerToken = bearerToken.trim();
  }

  private headers(json = false): HeadersInit {
    const h: Record<string, string> = {};
    if (json) h['Content-Type'] = 'application/json';
    if (this.bearerToken) h['Authorization'] = `Bearer ${this.bearerToken}`;
    return h;
  }

  private async request<T>(path: string, init?: RequestInit): Promise<T> {
    const res = await fetch(`${this.baseUrl}${path}`, {
      ...init,
      headers: {
        ...this.headers(Boolean(init?.body)),
        ...(init?.headers ?? {}),
      },
    });
    if (!res.ok) {
      const text = await res.text().catch(() => res.statusText);
      throw new Error(`HTTP ${res.status}: ${text || res.statusText}`);
    }
    return (await res.json()) as T;
  }

  /** Appends `?token=` when Bearer auth is active so HTML `<img>`/`<video>` tags authenticate cleanly. */
  withMediaAuth(url: string): string {
    if (!this.bearerToken) return url;
    const sep = url.includes('?') ? '&' : '?';
    return `${url}${sep}token=${encodeURIComponent(this.bearerToken)}`;
  }

  thumbUrl(assetId: string): string {
    return this.withMediaAuth(`${this.baseUrl}/api/v1/assets/${encodeURIComponent(assetId)}/thumb`);
  }

  streamUrl(assetId: string): string {
    return this.withMediaAuth(`${this.baseUrl}/api/v1/assets/${encodeURIComponent(assetId)}/stream`);
  }

  cacheFileUrl(relPath: string): string {
    const clean = relPath.replace(/^\/+/, '');
    return this.withMediaAuth(`${this.baseUrl}/files/cache/${clean}`);
  }

  health(): Promise<HealthResponse> {
    return this.request<HealthResponse>('/health');
  }

  getNode(): Promise<NodeInfo> {
    return this.request<NodeInfo>('/api/v1/node');
  }

  listRootSummaries(): Promise<RootFolderSummary[]> {
    return this.request<RootFolderSummary[]>('/api/v1/node/roots/summary');
  }

  async updateNodeRoots(
    rootPaths: RootPathRule[],
    pathMappings?: PathMapping[],
  ): Promise<{ node: NodeInfo; prunedAssets: number }> {
    const res = await fetch(`${this.baseUrl}/api/v1/node/roots`, {
      method: 'PUT',
      headers: this.headers(true),
      body: JSON.stringify({
        root_paths: rootPaths,
        path_mappings: pathMappings,
      }),
    });
    if (!res.ok) {
      const text = await res.text().catch(() => res.statusText);
      throw new Error(`HTTP ${res.status}: ${text || res.statusText}`);
    }
    const prunedRaw = res.headers.get('x-atujii-pruned-assets');
    const prunedAssets = prunedRaw ? Number.parseInt(prunedRaw, 10) || 0 : 0;
    const node = (await res.json()) as NodeInfo;
    return { node, prunedAssets };
  }

  listSpaces(): Promise<Space[]> {
    return this.request<Space[]>('/api/v1/spaces');
  }

  createSpace(id: string, name: string, accessMode: SpaceAccessMode): Promise<Space> {
    return this.request<Space>('/api/v1/spaces', {
      method: 'POST',
      body: JSON.stringify({ id, name, access_mode: accessMode }),
    });
  }

  listAssets(query: ListAssetsQuery = {}): Promise<Asset[]> {
    const sp = new URLSearchParams();
    if (query.modality) sp.set('modality', query.modality);
    if (query.space_id) sp.set('space_id', query.space_id);
    if (query.visibility) sp.set('visibility', query.visibility);
    if (query.license) sp.set('license', query.license);
    if (query.root_path) sp.set('root_path', query.root_path);
    if (query.tag) sp.set('tag', query.tag);
    if (query.color) sp.set('color', query.color);
    if (query.color_precision !== undefined) {
      sp.set('color_precision', String(query.color_precision));
    }
    if (query.min_rating && query.min_rating > 0) sp.set('min_rating', String(query.min_rating));
    if (query.limit) sp.set('limit', String(query.limit));
    if (query.offset) sp.set('offset', String(query.offset));
    const qs = sp.toString();
    return this.request<Asset[]>(`/api/v1/assets${qs ? `?${qs}` : ''}`);
  }

  searchHybrid(params: {
    query: string;
    modalities?: Modality[];
    licenses?: License[];
    limit?: number;
  }): Promise<SearchAssetsResponse> {
    return this.request<SearchAssetsResponse>('/api/v1/assets/search/hybrid', {
      method: 'POST',
      body: JSON.stringify({
        query: params.query,
        modalities: params.modalities ?? [],
        scope: 'all_accessible',
        licenses: params.licenses ?? [],
        online_only: false,
        limit: params.limit ?? 50,
      }),
    });
  }

  getAssetDetail(assetId: string): Promise<AssetDetailResponse> {
    return this.request<AssetDetailResponse>(`/api/v1/assets/${encodeURIComponent(assetId)}`);
  }

  patchAsset(assetId: string, patch: PatchAssetInput): Promise<Asset> {
    return this.request<Asset>(`/api/v1/assets/${encodeURIComponent(assetId)}`, {
      method: 'PATCH',
      body: JSON.stringify(patch),
    });
  }

  resolvePaths(assetId: string, clientId?: string, clientOs?: string): Promise<ResolvedAssetPaths> {
    const sp = new URLSearchParams();
    if (clientId) sp.set('client_id', clientId);
    if (clientOs) sp.set('client_os', clientOs);
    const qs = sp.toString();
    return this.request<ResolvedAssetPaths>(
      `/api/v1/assets/${encodeURIComponent(assetId)}/paths${qs ? `?${qs}` : ''}`,
    );
  }

  generateContactSheet(
    assetId: string,
    startMs: number,
    endMs: number,
    grid = '4x3',
  ): Promise<InspectVideoFramesResponse> {
    return this.request<InspectVideoFramesResponse>(
      `/api/v1/assets/${encodeURIComponent(assetId)}/contact-sheet`,
      {
        method: 'POST',
        body: JSON.stringify({ start_ms: startMs, end_ms: endMs, grid }),
      },
    );
  }

  extractFrame(
    assetId: string,
    timestampMs: number,
    format: 'png' | 'webp' = 'png',
  ): Promise<ExtractFrameResponse> {
    return this.request<ExtractFrameResponse>(
      `/api/v1/assets/${encodeURIComponent(assetId)}/extract-frame`,
      {
        method: 'POST',
        body: JSON.stringify({ timestamp_ms: timestampMs, format }),
      },
    );
  }

  inspect3dViews(assetId: string): Promise<Inspect3dViewsResponse> {
    return this.request<Inspect3dViewsResponse>(
      `/api/v1/assets/${encodeURIComponent(assetId)}/3d-views`,
    );
  }

  render3dPass(
    assetId: string,
    cameraAngle: string,
    pass: RenderPass,
    width = 1024,
    height = 1024,
  ): Promise<Render3dPassResponse> {
    return this.request<Render3dPassResponse>(
      `/api/v1/assets/${encodeURIComponent(assetId)}/render-3d`,
      {
        method: 'POST',
        body: JSON.stringify({ camera_angle: cameraAngle, pass, width, height }),
      },
    );
  }

  listLineage(limit = 50): Promise<AssetLineage[]> {
    return this.request<AssetLineage[]>(`/api/v1/lineage?limit=${limit}`);
  }

  listJobs(limit = 100): Promise<JobRecord[]> {
    return this.request<JobRecord[]>(`/api/v1/jobs?limit=${limit}`);
  }

  triggerScan(rootPath?: string): Promise<ScanReport[]> {
    return this.request<ScanReport[]>('/api/v1/scan', {
      method: 'POST',
      body: rootPath ? JSON.stringify({ root_path: rootPath }) : undefined,
    });
  }

  migrateLegacyJson(rawJson: string, mediaRoot?: string): Promise<LegacyMigrationReport> {
    return this.request<LegacyMigrationReport>('/api/v1/migrate/legacy-json', {
      method: 'POST',
      body: JSON.stringify({
        raw_json: rawJson,
        media_root: mediaRoot?.trim() || null,
      }),
    });
  }
}
