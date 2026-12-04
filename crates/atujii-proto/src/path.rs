use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum PathNormError {
    #[error("relative path must not be empty")]
    Empty,
    #[error("path must be relative, not absolute or drive-qualified: {0}")]
    AbsolutePath(String),
    #[error("relative path must not escape root via '..': {0}")]
    ParentTraversal(String),
    #[error("relative path contains NUL byte")]
    NullByte,
}

/// Normalizes an arbitrary OS relative path (Windows `\` or POSIX `/`) into canonical POSIX `/` form
/// suitable for cross-platform database storage and multi-node deduplication.
///
/// Examples:
/// - `footage\2026\clip_01.mp4` -> `footage/2026/clip_01.mp4`
/// - `./models//mech/hero.glb` -> `models/mech/hero.glb`
/// - `C:\footage\a.mp4` -> `Err(AbsolutePath)`
/// - `../secret.png` -> `Err(ParentTraversal)`
pub fn normalize_rel_path(input: &str) -> Result<String, PathNormError> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(PathNormError::Empty);
    }
    if trimmed.contains('\0') {
        return Err(PathNormError::NullByte);
    }

    // Reject Windows drive-letter paths (e.g. "C:\foo" or "D:/bar") and UNC paths ("\\server\share")
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(PathNormError::AbsolutePath(input.to_string()));
    }
    if trimmed.starts_with("\\\\") || trimmed.starts_with("//") {
        return Err(PathNormError::AbsolutePath(input.to_string()));
    }

    let replaced = trimmed.replace('\\', "/");
    if replaced.starts_with('/') {
        return Err(PathNormError::AbsolutePath(input.to_string()));
    }

    let mut segments: Vec<&str> = Vec::new();
    for seg in replaced.split('/') {
        match seg {
            "" | "." => continue,
            ".." => return Err(PathNormError::ParentTraversal(input.to_string())),
            normal => segments.push(normal),
        }
    }

    if segments.is_empty() {
        return Err(PathNormError::Empty);
    }

    Ok(segments.join("/"))
}

/// Joins a local root directory with a canonical POSIX relative path, returning an OS-native `PathBuf`.
pub fn join_posix_to_os(root: &Path, posix_rel_path: &str) -> Result<PathBuf, PathNormError> {
    let canonical = normalize_rel_path(posix_rel_path)?;
    let mut out = root.to_path_buf();
    for seg in canonical.split('/') {
        out.push(seg);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_windows_and_posix_paths() {
        assert_eq!(
            normalize_rel_path(r"footage\2026\rain_scene.mp4").unwrap(),
            "footage/2026/rain_scene.mp4"
        );
        assert_eq!(
            normalize_rel_path("./models//mecha/./unit01.glb").unwrap(),
            "models/mecha/unit01.glb"
        );
        assert_eq!(
            normalize_rel_path("概念图\\赛博朋克\\雨夜.png").unwrap(),
            "概念图/赛博朋克/雨夜.png"
        );
    }

    #[test]
    fn rejects_absolute_and_traversal_paths() {
        assert!(matches!(
            normalize_rel_path(r"D:\Assets\clip.mp4"),
            Err(PathNormError::AbsolutePath(_))
        ));
        assert!(matches!(
            normalize_rel_path("/Volumes/NAS/clip.mp4"),
            Err(PathNormError::AbsolutePath(_))
        ));
        assert!(matches!(
            normalize_rel_path(r"\\nas\share\clip.mp4"),
            Err(PathNormError::AbsolutePath(_))
        ));
        assert!(matches!(
            normalize_rel_path("footage/../../etc/passwd"),
            Err(PathNormError::ParentTraversal(_))
        ));
        assert!(matches!(normalize_rel_path("   "), Err(PathNormError::Empty)));
    }

    #[test]
    fn joins_posix_to_native_path() {
        let joined = join_posix_to_os(Path::new("/data/root"), "a/b/c.png").unwrap();
        assert_eq!(joined, PathBuf::from("/data/root").join("a").join("b").join("c.png"));
    }
}
