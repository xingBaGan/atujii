use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use atujii_proto::RootPathRule;
use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use crate::pipeline::IndexerError;
use crate::scanner::IncrementalScanner;

fn find_matching_rule<'a>(roots: &'a [RootPathRule], path: &Path) -> Option<&'a RootPathRule> {
    // Match the longest root prefix first (handles nested roots cleanly)
    let mut best: Option<(&RootPathRule, usize)> = None;
    for rule in roots {
        let root_path = Path::new(&rule.path);
        let matches = path.starts_with(root_path)
            || root_path
                .canonicalize()
                .ok()
                .is_some_and(|canon| path.starts_with(&canon));
        if matches {
            let depth = rule.path.len();
            if best.is_none_or(|(_, prev)| depth > prev) {
                best = Some((rule, depth));
            }
        }
    }
    best.map(|(r, _)| r)
}

/// Runs a 7x24 cross-platform filesystem watcher (`notify`) over all configured `watch_roots`,
/// debouncing file writes/renames/deletes and applying single-file incremental ingest or deletion.
pub async fn run_root_watcher(
    roots: Vec<RootPathRule>,
    scanner: Arc<IncrementalScanner>,
    debounce_ms: u64,
    shutdown: CancellationToken,
) -> Result<(), IndexerError> {
    if roots.is_empty() {
        debug!("no watch_roots configured; filesystem watcher idle");
        return Ok(());
    }

    let (tx, mut rx) = mpsc::channel::<PathBuf>(512);
    let mut watcher: RecommendedWatcher = notify::recommended_watcher(move |res: notify::Result<Event>| {
        let Ok(event) = res else {
            return;
        };
        let relevant = matches!(
            event.kind,
            EventKind::Create(_) | EventKind::Modify(_) | EventKind::Remove(_)
        );
        if !relevant {
            return;
        }
        for path in event.paths {
            let _ = tx.try_send(path);
        }
    })
    .map_err(|e| IndexerError::InvalidInput(format!("failed to initialize fs watcher: {e}")))?;

    let mut watched_count = 0usize;
    let mut canonical_roots = Vec::with_capacity(roots.len());
    for rule in roots {
        let root_path = Path::new(&rule.path);
        if !root_path.is_dir() {
            warn!(root = %rule.path, "watch root directory does not exist; skipping watcher registration");
            continue;
        }
        if let Err(err) = watcher.watch(root_path, RecursiveMode::Recursive) {
            warn!(root = %rule.path, error = %err, "failed to watch directory");
            continue;
        }
        info!(root = %rule.path, "watching root directory for 7x24 auto-ingest");
        watched_count += 1;
        canonical_roots.push(rule);
    }

    if watched_count == 0 {
        return Ok(());
    }

    let debounce = Duration::from_millis(debounce_ms.clamp(100, 10_000));
    let mut pending: HashMap<PathBuf, Instant> = HashMap::new();
    let mut tick = tokio::time::interval(Duration::from_millis(150));

    loop {
        tokio::select! {
            _ = shutdown.cancelled() => {
                info!("filesystem watcher shutting down");
                break;
            }
            maybe_path = rx.recv() => {
                let Some(path) = maybe_path else {
                    break;
                };
                pending.insert(path, Instant::now());
            }
            _ = tick.tick() => {
                if pending.is_empty() {
                    continue;
                }
                let now = Instant::now();
                let ready: Vec<PathBuf> = pending
                    .iter()
                    .filter(|(_, ts)| now.duration_since(**ts) >= debounce)
                    .map(|(p, _)| p.clone())
                    .collect();

                for path in ready {
                    pending.remove(&path);
                    let Some(rule) = find_matching_rule(&canonical_roots, &path) else {
                        continue;
                    };

                    if path.is_file() {
                        match scanner.ingest_single_file(rule, &path).await {
                            Ok(outcome) => debug!(path = %path.display(), ?outcome, "watcher processed file"),
                            Err(err) => warn!(path = %path.display(), error = %err, "watcher ingest failed"),
                        }
                    } else if !path.exists() {
                        match scanner.remove_missing_file(rule, &path).await {
                            Ok(true) => info!(path = %path.display(), "watcher removed deleted asset from index"),
                            Ok(false) => {}
                            Err(err) => warn!(path = %path.display(), error = %err, "watcher delete failed"),
                        }
                    }
                }
            }
        }
    }

    drop(watcher);
    Ok(())
}
