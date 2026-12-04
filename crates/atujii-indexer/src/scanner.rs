use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

use atujii_proto::Modality;

/// Classifies a file extension (case-insensitive, with or without leading dot) into an Atujii `Modality`.
pub fn classify_modality(ext: &str) -> Option<Modality> {
    let normalized = ext.trim().trim_start_matches('.').to_ascii_lowercase();
    match normalized.as_str() {
        "png" | "jpg" | "jpeg" | "webp" | "avif" | "bmp" | "tif" | "tiff" | "exr" | "hdr" => {
            Some(Modality::Image)
        }
        "mp4" | "mov" | "mkv" | "webm" | "avi" | "mxf" | "m4v" | "ts" => Some(Modality::Video),
        "glb" | "gltf" | "fbx" | "obj" | "usd" | "usda" | "usdc" | "usdz" | "stl" | "ply"
        | "blend" => Some(Modality::Model3d),
        "wav" | "mp3" | "flac" | "ogg" | "aac" | "m4a" => Some(Modality::Audio),
        _ => None,
    }
}

/// Computes a streaming BLAKE3 hex digest for a file without loading it fully into memory.
pub fn hash_file_blake3(path: &Path) -> io::Result<String> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0u8; 64 * 1024];

    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }

    Ok(hasher.finalize().to_hex().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn classifies_supported_modalities() {
        assert_eq!(classify_modality(".MP4"), Some(Modality::Video));
        assert_eq!(classify_modality("glb"), Some(Modality::Model3d));
        assert_eq!(classify_modality("webp"), Some(Modality::Image));
        assert_eq!(classify_modality("wav"), Some(Modality::Audio));
        assert_eq!(classify_modality("txt"), None);
    }

    #[test]
    fn hashes_file_with_blake3() {
        let mut f = NamedTempFile::new().unwrap();
        f.write_all(b"atujii-multimodal-engine").unwrap();
        f.flush().unwrap();

        let digest = hash_file_blake3(f.path()).unwrap();
        assert_eq!(digest.len(), 64);
        assert_eq!(
            digest,
            blake3::hash(b"atujii-multimodal-engine").to_hex().as_str()
        );
    }
}
