pub mod bitmap_font;
pub mod blender;
pub mod chroma_key;
pub mod image_meta;
pub mod model3d;
pub mod pipeline;
pub mod scanner;
pub mod tools;
pub mod video;
pub mod watcher;

pub use blender::{BlenderWorker, HybridModel3dPipeline, parse_blender_inspect_stdout};
pub use chroma_key::{
    ChromaFrameAnalysis, ChromaKeyKind, NormalizedBBox, VideoChromaSummary, analyze_frame_chroma,
    analyze_video_shots_chroma, prepare_chroma_embedding_bytes, prepare_chroma_embedding_image,
};
pub use image_meta::{
    ImageMetadata, compute_dhash, extract_image_metadata, generate_thumbnail, hamming_distance,
};
pub use model3d::{
    F3dModelPipeline, Model3dMetadata, build_f3d_args, compose_4view_sheet,
    inspect_model3d_metadata,
};
pub use pipeline::{IndexerError, Model3dPipeline, VideoPipeline, VideoProbeInfo};
pub use scanner::{
    IncrementalScanner, ScanReport, SingleFileOutcome, classify_modality, hash_file_blake3,
    resolve_asset_local_path, root_namespace_prefix,
};
pub use tools::{DiscoveredTools, discover_tools};
pub use video::{FfmpegVideoPipeline, parse_grid_spec, parse_showinfo_pts_ms};
pub use watcher::run_root_watcher;
