pub mod error;
pub mod fts;
pub mod search;
pub mod sqlite;
pub mod traits;

pub use error::{CoreError, CoreResult};
pub use fts::{build_fts_match_query, prepare_fts_document};
pub use search::{FusedHit, rrf_fuse};
pub use sqlite::{SqliteDatabase, SqliteVecStore};
pub use traits::{
    AssetListFilter, FtsSearchHit, FtsSearchQuery, JobQueue, MetadataStore, VectorStore,
};
