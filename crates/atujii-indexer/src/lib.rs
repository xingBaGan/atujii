pub mod bitmap_font;
pub mod image_meta;
pub mod model3d;
pub mod pipeline;
pub mod scanner;
pub mod tools;
pub mod video;

pub use image_meta::{
    ImageMetadata, compute_dhash, extract_image_metadata, generate_thumbnail, hamming_distance,
};
pub use model3d::{
    F3dModelPipeline, Model3dMetadata, build_f3d_args, compose_4view_sheet,
    inspect_model3d_metadata,
};
pub use pipeline::{IndexerError, Model3dPipeline, VideoPipeline, VideoProbeInfo};
pub use scanner::{
    IncrementalScanner, ScanReport, classify_modality, hash_file_blake3, resolve_asset_local_path,
};
pub use tools::{DiscoveredTools, discover_tools};
pub use video::{FfmpegVideoPipeline, parse_grid_spec, parse_showinfo_pts_ms};
