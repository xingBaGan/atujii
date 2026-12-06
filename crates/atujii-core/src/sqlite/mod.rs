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
    ///
    /// Automatically reconciles cross-platform CRLF (`\r\n`) vs LF (`\n`) checksum differences
    /// in `_sqlx_migrations` (for databases initialized on Windows before `.gitattributes` enforced LF)
    /// while still rejecting genuinely modified migration SQL.
    pub async fn run_migrations(&self) -> CoreResult<()> {
        static MIGRATOR: sqlx::migrate::Migrator = sqlx::migrate!("./migrations");
        self.reconcile_eol_migration_checksums(&MIGRATOR).await?;
        MIGRATOR.run(&self.pool).await?;
        Ok(())
    }

    async fn reconcile_eol_migration_checksums(
        &self,
        migrator: &sqlx::migrate::Migrator,
    ) -> CoreResult<()> {
        let has_table: Option<String> = sqlx::query_scalar(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = '_sqlx_migrations'",
        )
        .fetch_optional(&self.pool)
        .await?;

        if has_table.is_none() {
            return Ok(());
        }

        let applied: Vec<(i64, Vec<u8>)> =
            sqlx::query_as("SELECT version, checksum FROM _sqlx_migrations")
                .fetch_all(&self.pool)
                .await?;

        for (version, stored_checksum) in applied {
            let Some(m) = migrator.iter().find(|m| m.version == version) else {
                continue;
            };
            if stored_checksum.as_slice() == m.checksum.as_ref() {
                continue;
            }

            let lf_sql = m.sql.replace("\r\n", "\n");
            let crlf_sql = lf_sql.replace('\n', "\r\n");
            let lf_checksum = sqlx::migrate::Migration::new(
                m.version,
                m.description.clone(),
                m.migration_type,
                lf_sql.into(),
                m.no_tx,
            )
            .checksum;
            let crlf_checksum = sqlx::migrate::Migration::new(
                m.version,
                m.description.clone(),
                m.migration_type,
                crlf_sql.into(),
                m.no_tx,
            )
            .checksum;

            if stored_checksum.as_slice() == lf_checksum.as_ref()
                || stored_checksum.as_slice() == crlf_checksum.as_ref()
            {
                tracing::info!(
                    version,
                    "reconciling cross-platform CRLF/LF checksum for applied SQLx migration"
                );
                sqlx::query("UPDATE _sqlx_migrations SET checksum = ?1 WHERE version = ?2")
                    .bind(m.checksum.as_ref())
                    .bind(version)
                    .execute(&self.pool)
                    .await?;
            }
        }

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

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn reconciles_crlf_migration_checksum_and_rejects_tampered() {
        let db = SqliteDatabase::connect_in_memory().await.unwrap();
        let migrator = sqlx::migrate!("./migrations");
        let first = migrator.iter().next().unwrap();

        // Simulate a database originally initialized on Windows with CRLF line endings
        let crlf_sql = first.sql.replace("\r\n", "\n").replace('\n', "\r\n");
        let crlf_checksum = sqlx::migrate::Migration::new(
            first.version,
            first.description.clone(),
            first.migration_type,
            crlf_sql.into(),
            first.no_tx,
        )
        .checksum;

        sqlx::query("UPDATE _sqlx_migrations SET checksum = ?1 WHERE version = ?2")
            .bind(crlf_checksum.as_ref())
            .bind(first.version)
            .execute(db.pool())
            .await
            .unwrap();

        // Should reconcile CRLF -> LF transparently
        db.run_migrations().await.unwrap();

        // Genuine tampering must still fail
        sqlx::query("UPDATE _sqlx_migrations SET checksum = ?1 WHERE version = ?2")
            .bind(&[0xde_u8, 0xad, 0xbe, 0xef][..])
            .bind(first.version)
            .execute(db.pool())
            .await
            .unwrap();

        assert!(db.run_migrations().await.is_err());
    }
}
