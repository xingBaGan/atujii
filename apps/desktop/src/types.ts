export type Modality = 'image' | 'video' | 'model_3d' | 'audio';
export type Visibility = 'private' | 'space' | 'public';
export type License = 'private' | 'cc0' | 'cc_by' | 'commercial_ok';
export type NodeStatus = 'online' | 'offline' | 'degraded';
export type NodeKind = 'local' | 'nas' | 'edge_peer';
export type SpaceAccessMode = 'private' | 'invite_only' | 'public';
export type ModelViewAngle = 'front' | 'side' | 'back' | 'iso' | 'wireframe';
export type RenderPass = 'rgb' | 'depth' | 'wireframe' | 'normal';
export type JobStatus = 'pending' | 'running' | 'succeeded' | 'failed' | 'cancelled';

export interface NodeCapabilities {
  ffmpeg: boolean;
  ffprobe: boolean;
  f3d: boolean;
  blender: boolean;
  gpu: boolean;
  gpu_backend: string | null;
  embedding_models: string[];
}

export interface RootPathRule {
  path: string;
  default_space_id: string;
  default_visibility: Visibility;
  default_license: License;
}

export interface RootFolderSummary {
  path: string;
  name: string;
  asset_count: number;
}

export interface PathMapping {
  client_id: string;
  os: string;
  mount_prefix: string;
}

export interface NodeInfo {
  id: string;
  owner_id: string;
  name: string;
  kind: NodeKind;
  base_url: string | null;
  root_paths: RootPathRule[];
  path_mappings: PathMapping[];
  capabilities: NodeCapabilities;
  status: NodeStatus;
  last_seen_at: number | null;
}

export interface Space {
  id: string;
  name: string;
  access_mode: SpaceAccessMode;
  created_at: number;
}

export interface Asset {
  id: string;
  owner_id: string;
  node_id: string;
  space_id: string;
  visibility: Visibility;
  license: License;
  rel_path: string;
  content_hash: string;
  modality: Modality;
  ext: string;
  file_size: number;
  width: number | null;
  height: number | null;
  aspect_ratio: number | null;
  duration_ms: number | null;
  fps: number | null;
  dominant_colors: string[];
  extra_meta: Record<string, unknown> | null;
  ai_summary: string | null;
  tags: string[];
  rating: number;
  sync_rev: number;
  created_at: number;
  indexed_at: number | null;
}

export interface VideoShot {
  id: string;
  asset_id: string;
  shot_index: number;
  start_ms: number;
  end_ms: number;
  keyframe_ms: number;
  keyframe_proxy_path: string | null;
  caption: string | null;
  camera_motion: string | null;
  shot_type: string | null;
  transcript: string | null;
}

export interface ModelView {
  id: string;
  asset_id: string;
  view_angle: ModelViewAngle;
  proxy_path: string;
}

export interface AssetLineage {
  id: string;
  output_asset_id: string;
  source_asset_id: string;
  source_timestamp_ms: number | null;
  role: string;
  prompt: string | null;
  workflow_json: Record<string, unknown> | null;
  created_at: number;
}

export interface AssetDetail {
  asset: Asset;
  video_shots: VideoShot[];
  model_views: ModelView[];
  upstream_lineage: AssetLineage[];
  downstream_lineage: AssetLineage[];
}

export interface AssetDetailResponse {
  detail: AssetDetail;
  node_status: NodeStatus;
}

export interface AssetSearchHit {
  asset_id: string;
  node_id: string;
  owner_id: string;
  space_id: string;
  visibility: Visibility;
  license: License;
  node_status: NodeStatus;
  modality: Modality;
  rel_path: string;
  score: number;
  matched_shot_id: string | null;
  start_ms: number | null;
  end_ms: number | null;
  timestamp_ms: number | null;
  view_angle: ModelViewAngle | null;
  summary: string | null;
  snippet: string | null;
  width: number | null;
  height: number | null;
  duration_ms: number | null;
}

export interface SearchAssetsResponse {
  total: number;
  hits: AssetSearchHit[];
}

export interface HealthResponse {
  status: string;
  protocol_version: string;
  node_id: string;
  owner_id: string;
  embedding_model_id: string;
  embedder_ready: boolean;
  gemini_fallback_enabled: boolean;
  sqlite_vec_version: string;
}

export interface ResolvedAssetPaths {
  asset_id: string;
  node_id: string;
  rel_path: string;
  node_status: NodeStatus;
  mapped_local_path: string | null;
  stream_url: string | null;
}

export interface InspectVideoFramesResponse {
  asset_id: string;
  contact_sheet_path: string | null;
  contact_sheet_url: string | null;
  frame_timestamps_ms: number[];
}

export interface ExtractFrameResponse {
  asset_id: string;
  timestamp_ms: number;
  local_path: string | null;
  download_url: string | null;
}

export interface Render3dPassResponse {
  asset_id: string;
  pass: RenderPass;
  local_path: string | null;
  download_url: string | null;
}

export interface Inspect3dViewsResponse {
  asset_id: string;
  views: [ModelViewAngle, string][];
  metadata: Record<string, unknown> | null;
}

export interface JobRecord {
  id: string;
  asset_id: string | null;
  job_type: string;
  status: JobStatus;
  priority: number;
  attempts: number;
  max_attempts: number;
  error_msg: string | null;
  created_at: number;
  updated_at: number;
}

export interface ScanReport {
  root_path: string;
  scanned_files: number;
  added: number;
  updated: number;
  skipped_unchanged: number;
  queued_jobs: number;
  errors: string[];
}

export interface LegacyMigrationReport {
  total: number;
  imported: number;
  updated: number;
  skipped: number;
  errors: string[];
}

export type ConnectionMode = 'embedded' | 'nas' | 'registry';

export interface ConnectionProfile {
  mode: ConnectionMode;
  label: string;
  baseUrl: string;
  bearerToken: string;
  clientId: string;
}

export interface EmbeddedNodeInfo {
  base_url: string;
  bearer_token: string | null;
  node_id: string;
  db_path: string;
  cache_dir: string;
  host_os: string;
}
