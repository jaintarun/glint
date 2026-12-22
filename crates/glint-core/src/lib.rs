pub mod bench_m0;
pub mod engine;
pub mod fold;
pub mod fsevents;
pub mod overlay;
pub mod parser;
pub mod platform;
pub mod snapshot;
pub mod walk;

pub use engine::{HighlightSpan, ResultRow, SearchEngine, SearchHandle, SortDir, SortKey, SortSpec};
pub use fsevents::{FsEventWatcher, canonicalize_event_path, current_event_id, volume_uuid_for_path};
pub use overlay::{FsEventBatch, IndexView, LiveIndex, LiveMetrics, ReconcileReport};
pub use parser::{QueryError, QueryOptions};
pub use platform::{ProcessStats, current_process_stats, release_unused_memory};
pub use snapshot::{
    Snapshot, SnapshotBuildMeta, build_snapshot_bytes, try_build_snapshot_bytes,
    write_snapshot_atomic, write_walk_to_snapshot_atomic,
};
