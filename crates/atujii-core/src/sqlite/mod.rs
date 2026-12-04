pub mod jobs;
pub mod metadata_store;
pub mod vector_store;

use std::path::Path;
use std::sync::Once;
use std::time::Duration;

use sqlx::SqlitePool;
use sqlx::sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions, SqliteSynchronous};

use crate::error::CoreResult;
pub use vector_store::SqliteVecStore;

static SQLITE_VEC_INIT: Once = Once::new();

/// Registers the statically-linked `sqlite-vec` extension globally for all SQLite connections
/// opened in this process (both file-backed and in-memory).
pub fn register_sqlite_vec_extension() {
    SQLITE_VEC_INIT.call_once(|| {
        // SAFETY: `sqlite_vec::sqlite3_vec_init` is the standard SQLite loadable extension
        // entrypoint compiled with SQLITE_CORE and matches SQLite's auto-extension signature.
        unsafe {
            type AutoExtFn = unsafe extern "C" fn(
                *mut libsqlite3_sys::sqlite3,
                *mut *mut std::ffi::c_char,
                *const libsqlite3_sys::sqlite3_api_routines,
            ) -> std::ffi::c_int;

            let init_fn: AutoExtFn = std::mem::transmute(sqlite_vec::sqlite3_vec_init as *const ());
            libsqlite3_sys::sqlite3_auto_extension(Some(init_fn));
        }
    });
}

/// Local SQLite (WAL + FTS5 + sqlite-vec) database handle implementing `MetadataStore` and `JobQueue`.
#[derive(Debug, Clone)]
pub struct SqliteDatabase {
    pool: SqlitePool,
}

impl SqliteDatabase {
    /// Connects to a file-backed SQLite database, creating parent directories if needed,
    /// enabling WAL + foreign keys + `sqlite-vec`, and running embedded schema migrations.
    pub async fn connect_file(path: impl AsRef<Path>) -> CoreResult<Self> {
        register_sqlite_vec_extension();

        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| {
                crate::CoreError::InvalidInput(format!(
                    "failed to create database parent directory '{}': {e}",
                    parent.display()
                ))
            })?;
        }

        let options = SqliteConnectOptions::new()
            .filename(path)
            .create_if_missing(true)
            .journal_mode(SqliteJournalMode::Wal)
            .synchronous(SqliteSynchronous::Normal)
            .foreign_keys(true)
            .pragma("recursive_triggers", "ON")
            .busy_timeout(Duration::from_secs(5));

        let pool = SqlitePoolOptions::new()
            .max_connections(8)
            .connect_with(options)
            .await?;

        let db = Self { pool };
        db.run_migrations().await?;
        Ok(db)
    }

    /// Connects to an isolated in-memory SQLite database (single connection so state persists
    /// across queries), with foreign keys, recursive triggers, `sqlite-vec`, and migrations applied.
    pub async fn connect_in_memory() -> CoreResult<Self> {
        register_sqlite_vec_extension();

        let options = SqliteConnectOptions::new()
            .in_memory(true)
            .foreign_keys(true)
            .pragma("recursive_triggers", "ON")
            .busy_timeout(Duration::from_secs(5));

        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect_with(options)
            .await?;

        let db = Self { pool };
        db.run_migrations().await?;
        Ok(db)
    }

    /// Runs all embedded SQL migrations under `crates/atujii-core/migrations`.
    pub async fn run_migrations(&self) -> CoreResult<()> {
        sqlx::migrate!("./migrations").run(&self.pool).await?;
        Ok(())
    }

    /// Returns the loaded `sqlite-vec` extension version string (e.g. `v0.1.6`).
    pub async fn sqlite_vec_version(&self) -> CoreResult<String> {
        let version: String = sqlx::query_scalar("SELECT vec_version()")
            .fetch_one(&self.pool)
            .await?;
        Ok(version)
    }

    /// Returns the active SQLite `journal_mode` pragma (e.g. `wal` for file DBs, `memory` for `:memory:`).
    pub async fn journal_mode(&self) -> CoreResult<String> {
        let mode: String = sqlx::query_scalar("PRAGMA journal_mode")
            .fetch_one(&self.pool)
            .await?;
        Ok(mode)
    }

    /// Returns the underlying `SqlitePool`.
    pub fn pool(&self) -> &SqlitePool {
        &self.pool
    }

    /// Builds a `SqliteVecStore` sharing this database pool.
    pub fn vector_store(&self) -> SqliteVecStore {
        SqliteVecStore::new(self.pool.clone())
    }
}
