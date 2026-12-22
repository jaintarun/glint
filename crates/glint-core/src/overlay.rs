//! Live mutable delta overlay + atomic compaction over immutable `GLT1` snapshots.
//!
//! Architecture (Council Gate 2 hardened):
//! - Single-writer immutable view (`Arc<IndexView>` swapped atomically); every `SearchHandle`
//!   pins its originating `Arc<IndexView>` (stable across concurrent updates & compaction).
//! - Total-order Two-Way Merge paging:
//!   - Base hits stay on `SearchEngine`'s fast paths (`DenseBitset::page_asc/desc`, CSR `Name`
//!     streaming, and parallel Top-K `Size`/`Mtime`/`Crtime` with `meta_overrides` awareness).
//!   - Delta hits are sorted once using an exact total-order key matching `GLT1` DFS block order
//!     (`path_anchor_slot` + DFS component comparator), then two-way merged with base!
//! - Pre-compiled `CompiledDeltaExpr` compiles all regex/glob/ext/canonical-path matchers ONCE
//!   per query (never per delta entry!) with trailing-`**` and symlink-alias parity.
//! - Exact filesystem identity in reconcile: raw names (case-only renames!), object kind
//!   (`FILE`/`DIR`/`SYMLINK`), and directory inodes (atomic directory replacement!).
//! - Honest FSEvents watermark: `last_fsevent_id` advances ONLY when `!needs_full_rescan`,
//!   no listing was incomplete/failed, and `pending_dirty_dirs` is empty.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::ffi::CString;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use regex::{Regex, RegexBuilder};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::engine::{
    DenseBitset, EntryMask, HighlightNeedle, ResultRow, SearchEngine, SearchHandle, SortDir,
    SortKey, SortSpec, compute_highlights, extract_highlight_needles, fill_bit_range,
    glob_to_regex, mask_tail_bits,
};
use crate::fold::{fold_bytes, nfc_preserve_case};
use crate::parser::{Expr, Leaf, PathSegment, QueryError, QueryOptions, RangeFilter, parse_query};
use crate::snapshot::{
    DIR_FLAG_INCOMPLETE, Snapshot, SnapshotBuildMeta, write_walk_to_snapshot_atomic,
};
use crate::walk::{
    DirListing, FLAG_ATTRS_UNKNOWN, FLAG_DATALESS, FLAG_FIRMLINK, FLAG_HIDDEN, FLAG_SIZE_VALID,
    KIND_DIR, KIND_FILE, KIND_LINK, KIND_OTHER, NONE, RawEntry, WalkResult, WalkStats,
    list_single_dir, scan_root,
};

const DELTA_TOTAL_COMPACT_THRESHOLD: usize = 64_000;
const META_OVERRIDES_COMPACT_THRESHOLD: usize = 32_768;
const DETACHED_DIRS_COMPACT_THRESHOLD: usize = 256;
const LIVE_TOP_K_INITIAL: usize = 4_096;

/// Exponential backoff bounds for permission-denied directories (`EPERM` TCC / `EACCES` POSIX).
const EPERM_INITIAL_COOLDOWN: Duration = Duration::from_secs(300); // 5 min
const EPERM_MAX_COOLDOWN: Duration = Duration::from_secs(1800);    // 30 min
const EACCES_INITIAL_COOLDOWN: Duration = Duration::from_secs(60); // 1 min
const EACCES_MAX_COOLDOWN: Duration = Duration::from_secs(600);    // 10 min
/// Rate-limit `lstat(2)` existence/mode probes on TCC-denied directories (0 TCC cost).
const EPERM_STAT_CHECK_INTERVAL: Duration = Duration::from_secs(15);
/// Maximum number of expired permission-denied entries re-probed per FSEvents batch.
const MAX_DENIED_PROBES_PER_BATCH: usize = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DirPermFingerprint {
    mode: u32,
    uid: u32,
    gid: u32,
    ino: u64,
}

#[derive(Clone, Debug)]
struct DeniedDirRecord {
    errno: i32,
    recursive: bool,
    next_probe_at: Instant,
    next_stat_check_at: Instant,
    cooldown: Duration,
    last_stat: Option<DirPermFingerprint>,
}

/// Runtime permission-denied cache owned by `LiveIndex` behind `writer_lock`.
///
/// Prevents macOS TCC (`EPERM`) and POSIX (`EACCES`) permission-check storms:
/// - Tracks denied directories with exponential backoff (`5m -> 30m` for `EPERM`).
/// - Suppresses descendant paths under `EPERM`-denied ancestor directories in O(depth).
/// - Uses `lstat(2)` permission fingerprinting (`mode, uid, gid, ino` — zero `tccd` IPC)
///   so `chmod` / `chown` / replacement / deletion immediately invalidates the cache.
#[derive(Default)]
struct DeniedDirCache {
    entries: FxHashMap<String, DeniedDirRecord>,
}

impl DeniedDirCache {
    fn record_denied(
        &mut self,
        logical: &str,
        disk_path: &str,
        errno: i32,
        recursive: bool,
        now: Instant,
    ) -> Option<DirPermFingerprint> {
        let stat_fp = lstat_perm_fingerprint(disk_path).ok().flatten();
        let max_cd = if errno == libc::EPERM {
            EPERM_MAX_COOLDOWN
        } else {
            EACCES_MAX_COOLDOWN
        };
        let init_cd = if errno == libc::EPERM {
            EPERM_INITIAL_COOLDOWN
        } else {
            EACCES_INITIAL_COOLDOWN
        };
        if let Some(rec) = self.entries.get_mut(logical) {
            rec.errno = errno;
            rec.recursive |= recursive;
            rec.last_stat = stat_fp;
            rec.cooldown = (rec.cooldown * 2).min(max_cd);
            rec.next_probe_at = now + rec.cooldown;
            rec.next_stat_check_at = now + EPERM_STAT_CHECK_INTERVAL;
        } else {
            self.entries.insert(
                logical.to_string(),
                DeniedDirRecord {
                    errno,
                    recursive,
                    next_probe_at: now + init_cd,
                    next_stat_check_at: now + EPERM_STAT_CHECK_INTERVAL,
                    cooldown: init_cd,
                    last_stat: stat_fp,
                },
            );
        }
        stat_fp
    }

    fn invalidate(&mut self, logical: &str) {
        self.entries.remove(logical);
    }

    fn invalidate_subtree(&mut self, logical: &str) {
        if self.entries.is_empty() {
            return;
        }
        let prefix = if logical == "/" {
            "/".to_string()
        } else {
            format!("{logical}/")
        };
        self.entries
            .retain(|k, _| k != logical && !k.starts_with(&prefix));
    }

    fn clear(&mut self) {
        self.entries.clear();
    }

    /// Returns `true` if `logical` should be skipped right now without calling `open(2)`/`list_single_dir`.
    fn should_skip(
        &mut self,
        logical: &str,
        disk_path: &str,
        now: Instant,
        probe_budget: &mut usize,
    ) -> bool {
        if let Some(rec) = self.entries.get_mut(logical) {
            if rec.errno == libc::EACCES {
                // Cheap `lstat(2)` (zero TCC cost) detects chmod / chown / replacement / deletion immediately.
                match lstat_perm_fingerprint(disk_path) {
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {
                        self.entries.remove(logical);
                        return false;
                    }
                    Ok(Some(fp)) if Some(fp) != rec.last_stat => {
                        self.entries.remove(logical);
                        return false;
                    }
                    _ => {}
                }
                if now >= rec.next_probe_at && *probe_budget > 0 {
                    *probe_budget -= 1;
                    return false;
                }
                return true;
            } else {
                // `EPERM` (macOS TCC / SIP denial): rate-limit even `lstat` checks, and suppress `open`
                // until backoff expires or mode/owner/inode changes.
                if now >= rec.next_stat_check_at {
                    rec.next_stat_check_at = now + EPERM_STAT_CHECK_INTERVAL;
                    match lstat_perm_fingerprint(disk_path) {
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {
                            self.entries.remove(logical);
                            return false;
                        }
                        Ok(Some(fp)) if Some(fp) != rec.last_stat => {
                            self.entries.remove(logical);
                            return false;
                        }
                        _ => {}
                    }
                }
                if now >= rec.next_probe_at && *probe_budget > 0 {
                    *probe_budget -= 1;
                    return false;
                }
                return true;
            }
        }

        // Ancestor `EPERM` suppression: if an enclosing container/directory is currently TCC-denied,
        // avoid opening its descendant paths and hammering `tccd`.
        let mut cur = logical;
        while let Some(slash) = cur.rfind('/') {
            let anc = if slash == 0 { "/" } else { &cur[..slash] };
            if let Some(rec) = self.entries.get(anc) {
                if rec.errno == libc::EPERM && now < rec.next_probe_at {
                    return true;
                }
            }
            if slash == 0 {
                break;
            }
            cur = anc;
        }

        false
    }
}

/// Diagnostic counters exposed by `LiveIndex::metrics()` for performance verification & tests.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LiveMetrics {
    pub batches_applied: u64,
    pub dirs_enumerated: u64,
    pub files_stat_updated: u64,
    pub large_dir_debounced: u64,
    pub permission_denials: u64,
    pub denied_cache_hits: u64,
    pub denied_dirs_cached: usize,
    pub pending_dirty_dirs: usize,
}

const LARGE_DIR_ENTRY_THRESHOLD: usize = 4_000;
const HUGE_DIR_ENTRY_THRESHOLD: usize = 25_000;
const LARGE_DIR_RELIST_COOLDOWN: Duration = Duration::from_secs(60);
const HUGE_DIR_RELIST_COOLDOWN: Duration = Duration::from_secs(300);

#[derive(Default)]
struct WriterState {
    denied_cache: DeniedDirCache,
    /// Per-directory cooldown for massive high-churn directories (e.g., 170k-entry Chrome Cache_Data)
    /// where `dirty_files` already handles individual file updates via O(1) `lstat(2)`.
    large_dir_next_relist: FxHashMap<String, Instant>,
    metrics: LiveMetrics,
}

#[inline]
fn permission_denied_errno(err: &io::Error) -> Option<i32> {
    match err.raw_os_error() {
        Some(libc::EPERM) => Some(libc::EPERM),
        Some(libc::EACCES) => Some(libc::EACCES),
        _ => None,
    }
}

fn lstat_perm_fingerprint(disk_path: &str) -> io::Result<Option<DirPermFingerprint>> {
    let cpath = CString::new(disk_path)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL in path"))?;
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::lstat(cpath.as_ptr(), &mut st) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(Some(DirPermFingerprint {
        mode: st.st_mode as u32,
        uid: st.st_uid,
        gid: st.st_gid,
        ino: st.st_ino,
    }))
}

#[inline]
fn is_user_owned_eacces(errno: i32, stat_fp: Option<DirPermFingerprint>) -> bool {
    if errno != libc::EACCES {
        return false;
    }
    let euid = unsafe { libc::geteuid() };
    stat_fp.is_some_and(|fp| fp.uid == euid)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EntryMetaOverride {
    pub flags: u8,
    pub size: u64,
    pub mtime: i64,
    pub crtime: i64,
}

#[derive(Clone, Debug)]
pub struct DeltaEntry {
    pub alive: bool,
    pub incomplete: bool,
    pub raw_name: String,
    pub folded_name: String,
    pub nfc_name: String,
    pub dir_path: String,
    pub folded_dir_path: String,
    pub raw_full_path: String,
    pub folded_full_path: String,
    pub raw_comps: Vec<String>,
    pub folded_comps: Vec<String>,
    pub nfc_comps: Vec<String>,
    pub is_dir: bool,
    pub flags: u8,
    pub size: u64,
    pub mtime: i64,
    pub crtime: i64,
    pub inode: u64,
    /// Exact insertion slot `0..=base.num_entries()` in `base`'s DFS directory-block order!
    /// Base entries `< path_anchor_slot` sort BEFORE this delta entry; `>= path_anchor_slot` sort AFTER.
    pub path_anchor_slot: u32,
}

impl DeltaEntry {
    #[allow(clippy::too_many_arguments)]
    fn new(
        base: &Snapshot,
        dir_path: &str,
        raw_name: &str,
        flags: u8,
        size: u64,
        mtime: i64,
        crtime: i64,
        inode: u64,
        incomplete: bool,
    ) -> Self {
        let folded_name = String::from_utf8_lossy(&fold_bytes(raw_name.as_bytes())).into_owned();
        let nfc_name = String::from_utf8_lossy(&nfc_preserve_case(raw_name.as_bytes())).into_owned();
        let norm_dir = normalize_dir_path(dir_path);
        let folded_dir_path = String::from_utf8_lossy(&fold_bytes(norm_dir.as_bytes())).into_owned();
        let raw_full_path = join_path(&norm_dir, raw_name);
        let folded_full_path = String::from_utf8_lossy(&fold_bytes(raw_full_path.as_bytes())).into_owned();

        let mut raw_comps: Vec<String> = norm_dir
            .split('/')
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect();
        raw_comps.push(raw_name.to_string());

        let folded_comps: Vec<String> = raw_comps
            .iter()
            .map(|c| String::from_utf8_lossy(&fold_bytes(c.as_bytes())).into_owned())
            .collect();
        let nfc_comps: Vec<String> = raw_comps
            .iter()
            .map(|c| String::from_utf8_lossy(&nfc_preserve_case(c.as_bytes())).into_owned())
            .collect();

        let path_anchor_slot = compute_base_path_anchor(base, &folded_comps, &raw_comps);

        Self {
            alive: true,
            incomplete,
            raw_name: raw_name.to_string(),
            folded_name,
            nfc_name,
            dir_path: norm_dir,
            folded_dir_path,
            raw_full_path,
            folded_full_path,
            raw_comps,
            folded_comps,
            nfc_comps,
            is_dir: (flags & 0b11) == KIND_DIR,
            flags,
            size,
            mtime,
            crtime,
            inode,
            path_anchor_slot,
        }
    }
}

/// Compute the exact base entry index `0..=base.num_entries()` immediately BEFORE which a delta
/// entry with `(folded_comps, raw_comps)` belongs in `GLT1`'s DFS directory-block order.
fn compute_base_path_anchor(base: &Snapshot, folded_comps: &[String], raw_comps: &[String]) -> u32 {
    if folded_comps.is_empty() || base.num_entries() == 0 {
        return 0;
    }
    let names = base.entry_name_id();
    let flags = base.entry_flags();
    let ds = base.dir_start();
    let de = base.dir_end();

    let mut cur_dir = 0usize;
    let last_idx = folded_comps.len() - 1;

    for level in 0..=last_idx {
        let f_want = folded_comps[level].as_bytes();
        let r_want = raw_comps[level].as_bytes();
        let start = ds[cur_dir] as usize;
        let end = ds[cur_dir + 1] as usize;

        // Binary search `cur_dir`'s sorted block by `(folded_name, raw_name)`
        let mut lo = start;
        let mut hi = end;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let nid = names[mid] as usize;
            let ord = base
                .folded_name(nid)
                .cmp(f_want)
                .then_with(|| base.raw_name(nid).cmp(r_want));
            if ord == Ordering::Less {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }

        if level == last_idx {
            // Direct child of an existing base directory -> exact insertion slot inside its block!
            return lo as u32;
        }

        // Intermediate directory component: check if exact matching child dir exists in `base`
        let mut matched_dir = None;
        let mut scan = lo;
        while scan < end && base.folded_name(names[scan] as usize) == f_want {
            if (flags[scan] & 0b11) == KIND_DIR && base.raw_name(names[scan] as usize) == r_want {
                if let Some(cd) = base.dir_id_for_entry(scan as u32) {
                    matched_dir = Some(cd as usize);
                    break;
                }
            }
            scan += 1;
        }

        if let Some(cd) = matched_dir {
            cur_dir = cd;
            continue;
        }

        // Intermediate dir does not exist in `base`: its entire subtree sits right after the last
        // existing base child directory in `cur_dir` whose entry index < `lo` (or right after `cur_dir`'s own block)!
        let mut anchor = end as u32;
        for i in (start..lo).rev() {
            if (flags[i] & 0b11) == KIND_DIR {
                if let Some(prev_cd) = base.dir_id_for_entry(i as u32) {
                    anchor = de[prev_cd as usize];
                    break;
                }
            }
        }
        return anchor;
    }

    base.num_entries() as u32
}

/// Exact total-order DFS directory-block comparator for two paths represented by
/// `(folded_comps, raw_comps)`. Matches `GLT1` directory-block emission order 100%!
fn cmp_dfs_path(
    a_fold: &[String],
    a_raw: &[String],
    b_fold: &[String],
    b_raw: &[String],
) -> Ordering {
    let min_len = a_fold.len().min(b_fold.len());
    for k in 0..min_len {
        let ord = a_fold[k].cmp(&b_fold[k]).then_with(|| a_raw[k].cmp(&b_raw[k]));
        if ord != Ordering::Equal {
            let a_is_direct = k + 1 == a_fold.len();
            let b_is_direct = k + 1 == b_fold.len();
            return match (a_is_direct, b_is_direct) {
                (true, true) | (false, false) => ord,
                // Direct children of a directory ALWAYS precede descendants of its subdirectories!
                (true, false) => Ordering::Less,
                (false, true) => Ordering::Greater,
            };
        }
    }
    a_fold.len().cmp(&b_fold.len())
}

#[derive(Clone)]
pub struct OverlayState {
    /// Total entries in the base snapshot (used to lazily allocate `effective_tombstones`).
    pub base_num_entries: usize,
    /// Copy-on-write tombstones for `base` entries (lazily allocated on first deletion so a clean
    /// overlay allocates 0 bytes instead of 1.35+ MiB of zeroes).
    pub effective_tombstones: Arc<Vec<u64>>,
    pub tombstoned_count: usize,
    pub detached_dirs: FxHashSet<u32>,
    pub meta_overrides: FxHashMap<u32, EntryMetaOverride>,
    /// Copy-on-write delta entries (`Arc<DeltaEntry>` avoids deep-cloning Strings on every overlay publish).
    pub delta_entries: Vec<Arc<DeltaEntry>>,
    pub alive_delta_count: usize,
    /// Exact raw full path -> delta index (supports case-only renames cleanly!).
    pub raw_path_to_delta: FxHashMap<String, usize>,
    /// Exact raw parent directory path -> delta indices of direct children.
    pub dir_to_delta_children: FxHashMap<String, Vec<usize>>,
    /// Durable FSEvents watermark (ONLY advanced when no pending work / full rescan needed!).
    pub last_fsevent_id: u64,
    /// True if FSEvents reported history wrap / root change / UUID mismatch.
    pub needs_full_rescan: bool,
    /// Directories whose relist/subtree walk failed transiently or had user-owned `EACCES`: `logical_path -> recursive`.
    pub pending_dirty_dirs: FxHashMap<String, bool>,
}

impl OverlayState {
    pub fn empty_for(base: &Snapshot) -> Self {
        Self {
            base_num_entries: base.num_entries(),
            effective_tombstones: Arc::new(Vec::new()),
            tombstoned_count: 0,
            detached_dirs: FxHashSet::default(),
            meta_overrides: FxHashMap::default(),
            delta_entries: Vec::new(),
            alive_delta_count: 0,
            raw_path_to_delta: FxHashMap::default(),
            dir_to_delta_children: FxHashMap::default(),
            last_fsevent_id: base.header.fsevent_id,
            needs_full_rescan: false,
            pending_dirty_dirs: FxHashMap::default(),
        }
    }

    fn ensure_tombstones_mut(&mut self) -> &mut Vec<u64> {
        let needed = self.base_num_entries.div_ceil(64);
        let vec = Arc::make_mut(&mut self.effective_tombstones);
        if vec.len() < needed {
            vec.resize(needed, 0);
        }
        vec
    }

    fn mark_pending(&mut self, logical_dir: String, recursive: bool) {
        self.pending_dirty_dirs
            .entry(logical_dir)
            .and_modify(|r| *r |= recursive)
            .or_insert(recursive);
    }

    #[inline]
    pub fn is_base_tombstoned(&self, idx: usize) -> bool {
        let w = idx >> 6;
        w < self.effective_tombstones.len()
            && (self.effective_tombstones[w] & (1u64 << (idx & 63))) != 0
    }

    fn tombstone_base_entry(&mut self, idx: usize) {
        if idx < self.base_num_entries {
            let w = idx >> 6;
            let bit = 1u64 << (idx & 63);
            if !self.is_base_tombstoned(idx) {
                self.ensure_tombstones_mut()[w] |= bit;
                self.tombstoned_count += 1;
            }
        }
        self.meta_overrides.remove(&(idx as u32));
    }

    /// Detach a base directory subtree AND purge any alive delta descendants under it (ZERO ghosts!).
    fn detach_base_dir(&mut self, base: &Snapshot, dir_id: u32) {
        let d = dir_id as usize;
        let dir_path_raw = base.dir_path(dir_id);
        let dir_path_fold = String::from_utf8_lossy(&fold_bytes(dir_path_raw.as_bytes())).into_owned();
        // Always purge any delta descendants under this base directory too!
        self.remove_delta_descendants(&dir_path_fold);

        if !self.detached_dirs.insert(dir_id) {
            return;
        }
        let self_e = base.dir_self_entry()[d];
        if self_e != NONE {
            self.tombstone_base_entry(self_e as usize);
        }
        let s = base.dir_start()[d] as usize;
        let e = base.dir_end()[d] as usize;
        if s < e {
            let before = if self.effective_tombstones.is_empty() {
                0
            } else {
                count_ones_range(&self.effective_tombstones, s, e)
            };
            let slice = self.ensure_tombstones_mut().as_mut_slice();
            fill_bit_range(slice, s, e);
            self.tombstoned_count += (e - s) - before;
            if !self.meta_overrides.is_empty() {
                self.meta_overrides
                    .retain(|&idx, _| (idx as usize) < s || (idx as usize) >= e);
            }
        }
    }

    fn upsert_delta(&mut self, entry: DeltaEntry) -> usize {
        if let Some(&old_idx) = self.raw_path_to_delta.get(&entry.raw_full_path) {
            if self.delta_entries[old_idx].alive {
                self.delta_entries[old_idx] = Arc::new(entry);
                return old_idx;
            }
        }
        let idx = self.delta_entries.len();
        let rpath = entry.raw_full_path.clone();
        let rdir = entry.dir_path.clone();
        self.delta_entries.push(Arc::new(entry));
        self.alive_delta_count += 1;
        self.raw_path_to_delta.insert(rpath, idx);
        self.dir_to_delta_children.entry(rdir).or_default().push(idx);
        idx
    }

    /// Remove delta entry at `folded_path` AND all of its delta descendants.
    fn remove_delta_subtree(&mut self, folded_path: &str) {
        let prefix = if folded_path == "/" {
            "/".to_string()
        } else {
            format!("{folded_path}/")
        };
        for de in &mut self.delta_entries {
            if !de.alive {
                continue;
            }
            if de.folded_full_path == folded_path || de.folded_full_path.starts_with(&prefix) {
                Arc::make_mut(de).alive = false;
                self.alive_delta_count = self.alive_delta_count.saturating_sub(1);
            }
        }
    }

    /// Remove ONLY strict delta descendants strictly inside `folded_path/` (preserves an entry at `folded_path` itself).
    fn remove_delta_descendants(&mut self, folded_path: &str) {
        let prefix = if folded_path == "/" {
            "/".to_string()
        } else {
            format!("{folded_path}/")
        };
        for de in &mut self.delta_entries {
            if !de.alive {
                continue;
            }
            if de.folded_full_path.starts_with(&prefix) {
                Arc::make_mut(de).alive = false;
                self.alive_delta_count = self.alive_delta_count.saturating_sub(1);
            }
        }
    }
}

/// Immutable coherent view of `(base snapshot + overlay + version)` pinned by every search handle.
pub struct IndexView {
    pub base: Arc<Snapshot>,
    pub base_engine: Arc<SearchEngine>,
    pub overlay: Arc<OverlayState>,
    pub version: u64,
}

#[derive(Clone, Debug, Default)]
pub struct ReconcileReport {
    pub added: usize,
    pub removed: usize,
    pub modified: usize,
    pub skipped_incomplete: bool,
    pub full_rescan_flagged: bool,
}

/// Coalesced filesystem event batch produced by `fsevents.rs` (or tests).
#[derive(Clone, Debug, Default)]
pub struct FsEventBatch {
    /// Non-directory file paths that can be reconciled incrementally via `lstat(2)` without
    /// enumerating the entire parent directory (critical for 100k+ entry cache/temp directories).
    pub dirty_files: Vec<String>,
    pub dirty_dirs: Vec<String>,
    pub must_rescan_roots: Vec<String>,
    pub full_rescan_needed: bool,
    pub max_event_id: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LiveHit {
    Base(u32),
    Delta(u32),
}

struct LiveBasePrefix {
    ids: Vec<u32>,
    complete: bool,
}

struct LiveStoredSearch {
    view: Arc<IndexView>,
    base_bits: Option<DenseBitset>,
    base_sparse: Option<Vec<u32>>,
    /// Matching delta indices, lazily sorted in active `sort` order.
    delta_hits: Vec<u32>,
    delta_sorted: bool,
    /// Cached sorted prefix of base hits for non-Path / non-Dense-Name sorts.
    base_sorted_prefix: Option<LiveBasePrefix>,
    sort: SortSpec,
    highlight_terms: Vec<HighlightNeedle>,
}

impl LiveStoredSearch {
    fn base_total(&self) -> usize {
        match (&self.base_sparse, &self.base_bits) {
            (Some(v), _) => v.len(),
            (None, Some(d)) => d.total(),
            (None, None) => 0,
        }
    }

    fn total(&self) -> usize {
        self.base_total() + self.delta_hits.len()
    }
}

/// Live searchable index combining an immutable `GLT1` mmap base with a single-writer delta overlay
/// and atomic compaction.
pub struct LiveIndex {
    index_root: String,
    current: RwLock<Arc<IndexView>>,
    writer_state: Mutex<WriterState>,
    last_fsevent_id: AtomicU64,
    next_handle: AtomicU64,
    handles: Mutex<HashMap<SearchHandle, Arc<Mutex<LiveStoredSearch>>>>,
}

impl LiveIndex {
    pub fn new(base: Arc<Snapshot>) -> Self {
        Self::new_for_root(base, "/")
    }

    pub fn new_for_root(base: Arc<Snapshot>, root: &str) -> Self {
        let index_root = normalize_dir_path(root);
        let init_ev = base.header.fsevent_id;
        let base_engine = Arc::new(SearchEngine::new(Arc::clone(&base)));
        let overlay = Arc::new(OverlayState::empty_for(&base));
        let view = Arc::new(IndexView {
            base,
            base_engine,
            overlay,
            version: 1,
        });
        Self {
            index_root,
            current: RwLock::new(view),
            writer_state: Mutex::new(WriterState::default()),
            last_fsevent_id: AtomicU64::new(init_ev),
            next_handle: AtomicU64::new(1),
            handles: Mutex::new(HashMap::new()),
        }
    }

    pub fn view(&self) -> Arc<IndexView> {
        Arc::clone(&self.current.read().unwrap())
    }

    pub fn version(&self) -> u64 {
        self.current.read().unwrap().version
    }

    pub fn last_fsevent_id(&self) -> u64 {
        self.last_fsevent_id.load(AtomicOrdering::Acquire)
    }

    pub fn needs_full_rescan(&self) -> bool {
        self.current.read().unwrap().overlay.needs_full_rescan
    }

    /// Return a snapshot of live FSEvents & permission-denied cache counters.
    pub fn metrics(&self) -> LiveMetrics {
        let ws = self.writer_state.lock().unwrap();
        let mut m = ws.metrics.clone();
        m.denied_dirs_cached = ws.denied_cache.entries.len();
        m.pending_dirty_dirs = self.current.read().unwrap().overlay.pending_dirty_dirs.len();
        m
    }

    /// Clear the permission-denied directory cache (e.g. after user grants permissions or triggers Reindex).
    pub fn clear_denied_cache(&self) {
        self.writer_state.lock().unwrap().denied_cache.clear();
    }

    /// Release transient search caches (up to 64 MiB `TermCache`) and shrink idle structures
    /// when the UI is hidden in the menu bar.
    pub fn trim_idle_caches(&self) {
        let view = self.view();
        view.base_engine.clear_term_cache();
        let mut handles = self.handles.lock().unwrap();
        if handles.is_empty() {
            handles.shrink_to_fit();
        }
    }

    /// True if overlay size (including dead entries!), metadata overrides, tombstones, detached dirs,
    /// or a flagged full rescan warrants compaction/rebuild.
    pub fn needs_compaction(&self) -> bool {
        let v = self.view();
        let base_n = v.base.num_entries().max(1);
        v.overlay.needs_full_rescan
            || v.overlay.delta_entries.len() > DELTA_TOTAL_COMPACT_THRESHOLD
            || v.overlay.meta_overrides.len() > META_OVERRIDES_COMPACT_THRESHOLD
            || v.overlay.tombstoned_count * 20 > base_n
            || v.overlay.detached_dirs.len() > DETACHED_DIRS_COMPACT_THRESHOLD
    }

    fn disk_to_logical(&self, abs_disk_path: &str) -> Option<String> {
        let norm = normalize_dir_path(abs_disk_path);
        if self.index_root == "/" {
            return Some(norm);
        }
        if norm == self.index_root {
            return Some("/".to_string());
        }
        let pref = format!("{}/", self.index_root);
        norm.strip_prefix(&pref).map(|rest| format!("/{rest}"))
    }

    /// Relist ONE directory from disk via `getattrlistbulk(2)` and diff it against the live view.
    pub fn reconcile_dir_from_disk(&self, abs_dir_path: &str) -> io::Result<ReconcileReport> {
        let mut ws = self.writer_state.lock().unwrap();
        let Some(logical_dir) = self.disk_to_logical(abs_dir_path) else {
            return Ok(ReconcileReport::default());
        };
        if self.index_root == "/" && is_excluded_root_path(&logical_dir) {
            return Ok(ReconcileReport::default());
        }
        let now = Instant::now();
        let mut probe_budget = MAX_DENIED_PROBES_PER_BATCH;
        let disk_dir = logical_to_disk(&self.index_root, &logical_dir);
        if ws
            .denied_cache
            .should_skip(&logical_dir, &disk_dir, now, &mut probe_budget)
        {
            ws.metrics.denied_cache_hits += 1;
            return Ok(ReconcileReport::default());
        }

        let view = self.view();
        let mut next_overlay = (*view.overlay).clone();
        let report = reconcile_single_dir_into(
            &view.base,
            &mut next_overlay,
            &self.index_root,
            &logical_dir,
            false,
            &mut ws,
            now,
            &mut probe_budget,
        )?;
        if report.skipped_incomplete {
            next_overlay.mark_pending(logical_dir, false);
        } else {
            next_overlay.pending_dirty_dirs.remove(&logical_dir);
        }
        if report.added > 0 || report.removed > 0 || report.modified > 0 || report.skipped_incomplete {
            self.publish_overlay_locked(&view, next_overlay);
        }
        Ok(report)
    }

    /// Apply a coalesced batch of FSEvents atomically as one view update.
    ///
    /// Gate 2 P0 watermark rule: `last_fsevent_id` advances ONLY when `!needs_full_rescan`,
    /// no directory/subtree walk failed transiently or had user-owned `EACCES`, and
    /// `pending_dirty_dirs` is empty! Persistent macOS TCC (`EPERM`) and root-owned `EACCES`
    /// directories are cached in `DeniedDirCache` with exponential backoff + `lstat` change
    /// detection so they never cause permission-check storms or wedge the watermark.
    pub fn apply_fsevent_batch(&self, batch: &FsEventBatch) -> io::Result<ReconcileReport> {
        let mut ws = self.writer_state.lock().unwrap();
        ws.metrics.batches_applied += 1;

        let view = self.view();
        let cur_ev = self.last_fsevent_id.load(AtomicOrdering::Acquire);
        let mut total = ReconcileReport::default();

        let has_work = batch.full_rescan_needed
            || !batch.dirty_files.is_empty()
            || !batch.dirty_dirs.is_empty()
            || !batch.must_rescan_roots.is_empty()
            || !view.overlay.pending_dirty_dirs.is_empty();
        if !has_work && batch.max_event_id <= cur_ev {
            return Ok(total);
        }

        let now = Instant::now();
        let mut probe_budget = MAX_DENIED_PROBES_PER_BATCH;

        // Pre-filter worklist BEFORE cloning OverlayState so pure-cached/no-op batches allocate nothing!
        let mut seen: FxHashMap<String, bool> = FxHashMap::default();
        let mut pending_to_run: Vec<(String, bool)> = Vec::new();
        for (logical, &was_recursive) in &view.overlay.pending_dirty_dirs {
            let disk_dir = logical_to_disk(&self.index_root, logical);
            if ws
                .denied_cache
                .should_skip(logical, &disk_dir, now, &mut probe_budget)
            {
                ws.metrics.denied_cache_hits += 1;
                total.skipped_incomplete = true;
                seen.insert(logical.clone(), was_recursive);
            } else {
                seen.insert(logical.clone(), was_recursive);
                pending_to_run.push((logical.clone(), was_recursive));
            }
        }

        let mut dirty_logical: Vec<String> = batch
            .dirty_dirs
            .iter()
            .filter_map(|d| self.disk_to_logical(d))
            .filter(|l| !(self.index_root == "/" && is_excluded_root_path(l)))
            .collect();
        dirty_logical.sort_by_key(|p| p.matches('/').count());
        let mut dirty_to_run: Vec<String> = Vec::new();
        for logical in dirty_logical {
            if seen.contains_key(&logical) {
                continue;
            }
            seen.insert(logical.clone(), false);
            let disk_dir = logical_to_disk(&self.index_root, &logical);
            if ws
                .denied_cache
                .should_skip(&logical, &disk_dir, now, &mut probe_budget)
            {
                ws.metrics.denied_cache_hits += 1;
                continue;
            }
            // Adaptive debounce for massive high-churn directories (e.g. 170k-entry Chrome Cache_Data
            // or 10k-entry /var/folders/.../T) — individual file events still update in ~2µs via `dirty_files`!
            if let Some(&next_allowed) = ws.large_dir_next_relist.get(&logical) {
                if now < next_allowed {
                    ws.metrics.large_dir_debounced += 1;
                    continue;
                }
            } else if let Some(bid) = lookup_base_dir_exact_raw(&view.base, &logical) {
                let direct_count = (view.base.dir_start()[bid as usize + 1] as usize)
                    .saturating_sub(view.base.dir_start()[bid as usize] as usize);
                if direct_count >= HUGE_DIR_ENTRY_THRESHOLD {
                    ws.large_dir_next_relist
                        .insert(logical.clone(), now + HUGE_DIR_RELIST_COOLDOWN);
                    if !batch.dirty_files.is_empty() {
                        ws.metrics.large_dir_debounced += 1;
                        continue;
                    }
                } else if direct_count >= LARGE_DIR_ENTRY_THRESHOLD {
                    ws.large_dir_next_relist
                        .insert(logical.clone(), now + LARGE_DIR_RELIST_COOLDOWN);
                }
            }
            dirty_to_run.push(logical);
        }

        // Deduplicate & pre-filter single-file incremental updates (skip files whose parent is
        // already scheduled for full dir reconcile or currently suppressed by `denied_cache`).
        let mut files_to_run: Vec<String> = Vec::new();
        let mut files_seen: FxHashSet<String> = FxHashSet::default();
        for raw_f in &batch.dirty_files {
            let Some(logical_f) = self.disk_to_logical(raw_f) else {
                continue;
            };
            if logical_f == "/" || (self.index_root == "/" && is_excluded_root_path(&logical_f)) {
                continue;
            }
            if !files_seen.insert(logical_f.clone()) {
                continue;
            }
            let parent_logical = Path::new(&logical_f)
                .parent()
                .and_then(|p| p.to_str())
                .map(normalize_dir_path)
                .unwrap_or_else(|| "/".to_string());
            // If parent dir is already going to be fully listed in this batch, skip redundant lstat!
            if dirty_to_run.iter().any(|d| d == &parent_logical)
                || pending_to_run.iter().any(|(d, _)| d == &parent_logical)
            {
                continue;
            }
            let parent_disk = logical_to_disk(&self.index_root, &parent_logical);
            if ws
                .denied_cache
                .should_skip(&parent_logical, &parent_disk, now, &mut probe_budget)
            {
                ws.metrics.denied_cache_hits += 1;
                continue;
            }
            files_to_run.push(logical_f);
        }

        let mut rescan_to_run: Vec<String> = Vec::new();
        let mut rescan_seen: FxHashSet<String> = FxHashSet::default();
        let mut promoted_full_rescan = batch.full_rescan_needed;
        for root in &batch.must_rescan_roots {
            let Some(logical) = self.disk_to_logical(root) else {
                continue;
            };
            if self.index_root == "/" && is_excluded_root_path(&logical) {
                continue;
            }
            // Promoting massive subtrees (>50k base entries, e.g. `/` or `/Users` on MustScanSubDirs)
            // to parallel `needs_full_rescan` avoids minutes-long single-threaded recursive diffs.
            if view.base.num_entries() > 50_000 {
                let subtree_too_large = if logical == "/" {
                    true
                } else if let Some(bid) = lookup_base_dir_exact_raw(&view.base, &logical) {
                    let s = view.base.dir_start()[bid as usize] as usize;
                    let e = view.base.dir_end()[bid as usize] as usize;
                    e.saturating_sub(s) > 50_000
                } else {
                    false
                };
                if subtree_too_large {
                    promoted_full_rescan = true;
                    continue;
                }
            }
            if !rescan_seen.insert(logical.clone()) {
                continue;
            }
            let disk_dir = logical_to_disk(&self.index_root, &logical);
            if ws
                .denied_cache
                .should_skip(&logical, &disk_dir, now, &mut probe_budget)
            {
                ws.metrics.denied_cache_hits += 1;
                continue;
            }
            rescan_to_run.push(logical);
        }

        // Fast path: nothing to enumerate and no full-rescan flag -> bump atomic watermark only (0 clones!)
        if !promoted_full_rescan
            && pending_to_run.is_empty()
            && dirty_to_run.is_empty()
            && files_to_run.is_empty()
            && rescan_to_run.is_empty()
        {
            if !view.overlay.needs_full_rescan
                && !total.skipped_incomplete
                && view.overlay.pending_dirty_dirs.is_empty()
                && batch.max_event_id > cur_ev
            {
                self.last_fsevent_id
                    .store(batch.max_event_id, AtomicOrdering::Release);
            }
            return Ok(total);
        }

        let mut next_overlay = (*view.overlay).clone();
        let mut state_changed = false;

        if promoted_full_rescan {
            next_overlay.needs_full_rescan = true;
            total.full_rescan_flagged = true;
            state_changed = true;
        }

        // Fast O(1) incremental single-file reconciliation (`lstat` + binary search, 0 dir enumerations!)
        let mut fallback_dirs: Vec<String> = Vec::new();
        for logical_file in files_to_run {
            match reconcile_single_file_into(
                &view.base,
                &mut next_overlay,
                &self.index_root,
                &logical_file,
                &mut ws,
            ) {
                Ok(Some(r)) => {
                    total.added += r.added;
                    total.removed += r.removed;
                    total.modified += r.modified;
                    state_changed |= r.added > 0 || r.removed > 0 || r.modified > 0;
                }
                Ok(None) => {
                    // Fallback to parent directory reconcile (e.g., became a dir or parent not live yet)
                    let parent = Path::new(&logical_file)
                        .parent()
                        .and_then(|p| p.to_str())
                        .map(normalize_dir_path)
                        .unwrap_or_else(|| "/".to_string());
                    if !seen.contains_key(&parent) {
                        seen.insert(parent.clone(), false);
                        fallback_dirs.push(parent);
                    }
                }
                Err(_) => {}
            }
        }
        for parent in fallback_dirs {
            let disk_dir = logical_to_disk(&self.index_root, &parent);
            if ws
                .denied_cache
                .should_skip(&parent, &disk_dir, now, &mut probe_budget)
            {
                ws.metrics.denied_cache_hits += 1;
                continue;
            }
            dirty_to_run.push(parent);
        }

        for (logical, was_recursive) in pending_to_run {
            match reconcile_single_dir_into(
                &view.base,
                &mut next_overlay,
                &self.index_root,
                &logical,
                was_recursive,
                &mut ws,
                now,
                &mut probe_budget,
            ) {
                Ok(r) => {
                    total.added += r.added;
                    total.removed += r.removed;
                    total.modified += r.modified;
                    if r.skipped_incomplete {
                        total.skipped_incomplete = true;
                    } else {
                        next_overlay.pending_dirty_dirs.remove(&logical);
                    }
                    state_changed |=
                        r.added > 0 || r.removed > 0 || r.modified > 0 || !r.skipped_incomplete;
                }
                Err(_) => {
                    total.skipped_incomplete = true;
                }
            }
        }

        for logical in dirty_to_run {
            match reconcile_single_dir_into(
                &view.base,
                &mut next_overlay,
                &self.index_root,
                &logical,
                false,
                &mut ws,
                now,
                &mut probe_budget,
            ) {
                Ok(r) => {
                    total.added += r.added;
                    total.removed += r.removed;
                    total.modified += r.modified;
                    if r.skipped_incomplete {
                        total.skipped_incomplete = true;
                        next_overlay.mark_pending(logical, false);
                        state_changed = true;
                    } else {
                        state_changed |= r.added > 0 || r.removed > 0 || r.modified > 0;
                    }
                }
                Err(_) => {
                    total.skipped_incomplete = true;
                    next_overlay.mark_pending(logical, false);
                    state_changed = true;
                }
            }
        }

        for logical in rescan_to_run {
            match reconcile_single_dir_into(
                &view.base,
                &mut next_overlay,
                &self.index_root,
                &logical,
                true,
                &mut ws,
                now,
                &mut probe_budget,
            ) {
                Ok(r) => {
                    total.added += r.added;
                    total.removed += r.removed;
                    total.modified += r.modified;
                    if r.skipped_incomplete {
                        total.skipped_incomplete = true;
                        next_overlay.mark_pending(logical, true);
                        state_changed = true;
                    } else {
                        state_changed |= r.added > 0 || r.removed > 0 || r.modified > 0;
                    }
                }
                Err(_) => {
                    total.skipped_incomplete = true;
                    next_overlay.mark_pending(logical, true);
                    state_changed = true;
                }
            }
        }

        // ONLY advance the durable FSEvents watermark when the entire batch is coherent & complete!
        if !next_overlay.needs_full_rescan
            && !total.skipped_incomplete
            && next_overlay.pending_dirty_dirs.is_empty()
            && batch.max_event_id > cur_ev
        {
            self.last_fsevent_id
                .store(batch.max_event_id, AtomicOrdering::Release);
            if state_changed {
                next_overlay.last_fsevent_id = batch.max_event_id;
            }
        }

        if state_changed {
            self.publish_overlay_locked(&view, next_overlay);
        }
        Ok(total)
    }

    /// Compact the logical live view into a fresh `GLT1` v2 snapshot on disk (`0600` atomic publish),
    /// mmap it, and swap the live view atomically with `generation + 1` and an empty overlay.
    pub fn compact_to_disk(&self, path: &Path) -> io::Result<Arc<Snapshot>> {
        let _ws = self.writer_state.lock().unwrap();
        let view = self.view();
        let walk = materialize_logical_walk(&view.base, &view.overlay);
        let cur_ev = self.last_fsevent_id.load(AtomicOrdering::Acquire);
        let meta = SnapshotBuildMeta {
            fsevent_id: cur_ev,
            generation: view.base.header.generation.saturating_add(1),
            volume_uuid: view.base.header.volume_uuid,
        };
        write_walk_to_snapshot_atomic(path, &walk, meta)?;
        drop(walk);
        let new_snap = Arc::new(Snapshot::open_mmap(path)?);
        let new_engine = Arc::new(SearchEngine::new(Arc::clone(&new_snap)));
        let mut new_overlay = OverlayState::empty_for(&new_snap);
        new_overlay.last_fsevent_id = cur_ev;
        // Preserve any unresolved rescan/pending state across compaction!
        new_overlay.needs_full_rescan = view.overlay.needs_full_rescan;
        new_overlay.pending_dirty_dirs = view.overlay.pending_dirty_dirs.clone();
        let new_view = Arc::new(IndexView {
            base: Arc::clone(&new_snap),
            base_engine: new_engine,
            overlay: Arc::new(new_overlay),
            version: view.version + 1,
        });
        *self.current.write().unwrap() = new_view;
        drop(view);
        crate::platform::release_unused_memory();
        Ok(new_snap)
    }

    /// Atomically install a freshly rescanned base snapshot and replay any buffered `FSEventBatch`es
    /// captured during the rescan so zero events are lost!
    pub fn swap_base_and_replay(
        &self,
        new_snap: Arc<Snapshot>,
        buffered_batches: &[FsEventBatch],
    ) -> io::Result<()> {
        let mut ws = self.writer_state.lock().unwrap();
        ws.denied_cache.clear();
        ws.large_dir_next_relist.clear();
        let old_ver = self.view().version;
        let new_ev = new_snap.header.fsevent_id;
        let new_engine = Arc::new(SearchEngine::new(Arc::clone(&new_snap)));
        let new_overlay = OverlayState::empty_for(&new_snap);
        let new_view = Arc::new(IndexView {
            base: Arc::clone(&new_snap),
            base_engine: new_engine,
            overlay: Arc::new(new_overlay),
            version: old_ver + 1,
        });
        self.last_fsevent_id.store(new_ev, AtomicOrdering::Release);
        *self.current.write().unwrap() = new_view;
        drop(ws);

        for b in buffered_batches {
            let _ = self.apply_fsevent_batch(b)?;
        }
        Ok(())
    }

    fn publish_overlay_locked(&self, prev: &Arc<IndexView>, next_overlay: OverlayState) {
        let new_view = Arc::new(IndexView {
            base: Arc::clone(&prev.base),
            base_engine: Arc::clone(&prev.base_engine),
            overlay: Arc::new(next_overlay),
            version: prev.version + 1,
        });
        *self.current.write().unwrap() = new_view;
    }

    // --- Live Query Execution API (base fast paths + two-way merge with delta!) ---

    pub fn search(
        &self,
        query: &str,
        opts: QueryOptions,
        sort: SortSpec,
    ) -> Result<SearchHandle, QueryError> {
        self.search_cancellable(query, opts, sort, None)
    }

    pub fn search_cancellable(
        &self,
        query: &str,
        opts: QueryOptions,
        sort: SortSpec,
        cancel: Option<&AtomicBool>,
    ) -> Result<SearchHandle, QueryError> {
        let expr = parse_query(query, opts)?;
        let highlight_terms = extract_highlight_needles(&expr);
        let view = self.view();
        let snap = &view.base;
        let overlay = &view.overlay;

        // Pre-compile delta AST ONCE per query (regex/glob/ext/canonical-path compiled once!)
        let compiled_delta = if overlay.alive_delta_count > 0
            || (!overlay.meta_overrides.is_empty() && expr_uses_metadata(&expr))
        {
            Some(CompiledDeltaExpr::compile(&expr, &self.index_root)?)
        } else {
            None
        };

        // 1. Evaluate immutable base via Leaf-Bitmap + CSR engine
        let base_mask = view.base_engine.eval_expr_mask(snap, &expr, false, cancel)?;
        let num_entries = snap.num_entries();

        let (base_bits, base_sparse) = match base_mask {
            EntryMask::Empty => {
                if overlay.meta_overrides.is_empty() || !expr_uses_metadata(&expr) {
                    (None, Some(Vec::new()))
                } else {
                    let mut bits = vec![0u64; num_entries.div_ceil(64)];
                    patch_meta_overrides(snap, overlay, compiled_delta.as_ref().unwrap(), &mut bits);
                    finalize_base_mask(bits, num_entries)
                }
            }
            EntryMask::All => {
                let mut bits = vec![!0u64; num_entries.div_ceil(64)];
                mask_tail_bits(&mut bits, num_entries);
                apply_tombstones(&mut bits, &overlay.effective_tombstones);
                if let Some(cd) = compiled_delta.as_ref() {
                    if expr_uses_metadata(&expr) {
                        patch_meta_overrides(snap, overlay, cd, &mut bits);
                    }
                }
                finalize_base_mask(bits, num_entries)
            }
            EntryMask::Bits(mut bits) => {
                apply_tombstones(&mut bits, &overlay.effective_tombstones);
                if let Some(cd) = compiled_delta.as_ref() {
                    if expr_uses_metadata(&expr) {
                        patch_meta_overrides(snap, overlay, cd, &mut bits);
                    }
                }
                finalize_base_mask(bits, num_entries)
            }
        };

        // 2. Evaluate alive delta entries with pre-compiled matchers + cancellation checks
        let mut delta_hits: Vec<u32> = Vec::new();
        if overlay.alive_delta_count > 0 {
            let cd = compiled_delta.as_ref().unwrap();
            for (di, de) in overlay.delta_entries.iter().enumerate() {
                if (di & 1023) == 0 && cancel.is_some_and(|c| c.load(AtomicOrdering::Relaxed)) {
                    return Err(QueryError::new("search cancelled"));
                }
                if de.alive && cd.eval(de) {
                    delta_hits.push(di as u32);
                }
            }
        }

        let stored = LiveStoredSearch {
            view,
            base_bits,
            base_sparse,
            delta_hits,
            delta_sorted: false,
            base_sorted_prefix: None,
            sort,
            highlight_terms,
        };

        let handle = SearchHandle(self.next_handle.fetch_add(1, AtomicOrdering::Relaxed));
        self.handles
            .lock()
            .unwrap()
            .insert(handle, Arc::new(Mutex::new(stored)));
        Ok(handle)
    }

    pub fn count(&self, handle: SearchHandle) -> usize {
        let Some(cell) = self.get_handle(handle) else {
            return 0;
        };
        cell.lock().unwrap().total()
    }

    pub fn sort(&self, handle: SearchHandle, sort: SortSpec) {
        let Some(cell) = self.get_handle(handle) else {
            return;
        };
        let mut stored = cell.lock().unwrap();
        if stored.sort != sort {
            stored.sort = sort;
            stored.delta_sorted = false;
            stored.base_sorted_prefix = None;
        }
    }

    pub fn close(&self, handle: SearchHandle) {
        self.handles.lock().unwrap().remove(&handle);
    }

    pub fn rows(&self, handle: SearchHandle, offset: usize, limit: usize) -> Vec<ResultRow> {
        if limit == 0 {
            return Vec::new();
        }
        let Some(cell) = self.get_handle(handle) else {
            return Vec::new();
        };
        let (view, hits, needles) = {
            let mut stored = cell.lock().unwrap();
            let hits = collect_live_page_two_way_merge(&mut stored, offset, limit);
            (Arc::clone(&stored.view), hits, stored.highlight_terms.clone())
        };

        let snap = &view.base;
        let overlay = &view.overlay;
        let base_n = snap.num_entries() as u32;
        let flags = snap.entry_flags();

        hits.into_iter()
            .map(|h| match h {
                LiveHit::Base(id) => {
                    let idx = id as usize;
                    let (dir_path, filename) = snap.entry_path_parts(idx);
                    let (fl, size, mtime, crtime) =
                        if let Some(ov) = overlay.meta_overrides.get(&id) {
                            (ov.flags, ov.size, ov.mtime, ov.crtime)
                        } else {
                            (
                                flags[idx],
                                snap.entry_size(idx),
                                snap.entry_mtime(idx),
                                snap.entry_crtime(idx),
                            )
                        };
                    ResultRow {
                        entry_id: id,
                        filename_highlights: compute_highlights(&filename, &needles),
                        dir_path_highlights: compute_highlights(&dir_path, &needles),
                        filename,
                        dir_path,
                        is_dir: (fl & 0b11) == KIND_DIR,
                        is_hidden: (fl & FLAG_HIDDEN) != 0,
                        is_dataless: (fl & FLAG_DATALESS) != 0,
                        size,
                        mtime,
                        crtime,
                    }
                }
                LiveHit::Delta(di) => {
                    let de = &overlay.delta_entries[di as usize];
                    ResultRow {
                        entry_id: base_n.saturating_add(di),
                        filename_highlights: compute_highlights(&de.raw_name, &needles),
                        dir_path_highlights: compute_highlights(&de.dir_path, &needles),
                        filename: de.raw_name.clone(),
                        dir_path: de.dir_path.clone(),
                        is_dir: de.is_dir,
                        is_hidden: (de.flags & FLAG_HIDDEN) != 0,
                        is_dataless: (de.flags & FLAG_DATALESS) != 0,
                        size: de.size,
                        mtime: de.mtime,
                        crtime: de.crtime,
                    }
                }
            })
            .collect()
    }

    pub fn all_paths(&self, handle: SearchHandle) -> Vec<String> {
        let total = self.count(handle);
        self.rows(handle, 0, total)
            .into_iter()
            .map(|r| join_path(&r.dir_path, &r.filename))
            .collect()
    }

    fn get_handle(&self, handle: SearchHandle) -> Option<Arc<Mutex<LiveStoredSearch>>> {
        self.handles.lock().unwrap().get(&handle).cloned()
    }
}

fn finalize_base_mask(bits: Vec<u64>, num_entries: usize) -> (Option<DenseBitset>, Option<Vec<u32>>) {
    let dense = DenseBitset::from_words(bits, num_entries);
    if dense.total() <= 65_536 {
        (None, Some(dense.page_asc(0, dense.total())))
    } else {
        (Some(dense), None)
    }
}

// --- Total-Order Two-Way Merge Paging (ZERO 13.6M materialization!) ---

fn collect_live_page_two_way_merge(
    stored: &mut LiveStoredSearch,
    offset: usize,
    limit: usize,
) -> Vec<LiveHit> {
    let total = stored.total();
    if offset >= total || limit == 0 {
        return Vec::new();
    }
    let need = offset.saturating_add(limit).min(total);
    let sort = stored.sort;

    // Fast path 1: ZERO delta hits -> delegate directly to base fast paging / parallel Top-K!
    if stored.delta_hits.is_empty() {
        let base_ids = base_sorted_slice(stored, offset, limit);
        return base_ids.into_iter().map(LiveHit::Base).collect();
    }

    // Ensure tiny `delta_hits` slice is sorted once under the EXACT total-order key
    if !stored.delta_sorted {
        let overlay = &stored.view.overlay;
        let desc = sort.dir == SortDir::Desc;
        stored.delta_hits.sort_unstable_by(|&a, &b| {
            let da = &overlay.delta_entries[a as usize];
            let db = &overlay.delta_entries[b as usize];
            let ord = match sort.key {
                SortKey::Path => da
                    .path_anchor_slot
                    .cmp(&db.path_anchor_slot)
                    .then_with(|| {
                        cmp_dfs_path(
                            &da.folded_comps,
                            &da.raw_comps,
                            &db.folded_comps,
                            &db.raw_comps,
                        )
                    })
                    .then_with(|| a.cmp(&b)),
                SortKey::Name => da
                    .folded_name
                    .cmp(&db.folded_name)
                    .then_with(|| da.raw_name.cmp(&db.raw_name))
                    .then_with(|| a.cmp(&b)),
                SortKey::Size => da.size.cmp(&db.size).then_with(|| a.cmp(&b)),
                SortKey::Mtime => da.mtime.cmp(&db.mtime).then_with(|| a.cmp(&b)),
                SortKey::Crtime => da.crtime.cmp(&db.crtime).then_with(|| a.cmp(&b)),
            };
            if desc { ord.reverse() } else { ord }
        });
        stored.delta_sorted = true;
    }

    // Fast path 2: ZERO base hits -> slice delta directly!
    if stored.base_total() == 0 {
        let end = need.min(stored.delta_hits.len());
        return stored.delta_hits[offset..end]
            .iter()
            .map(|&di| LiveHit::Delta(di))
            .collect();
    }

    // Two-way merge of `base[0..need]` (via fast CSR/bitset/Top-K) and `delta[0..need]`!
    let base_need = need.min(stored.base_total());
    let base_prefix = base_sorted_slice(stored, 0, base_need);
    let delta_slice = &stored.delta_hits;
    let snap = &stored.view.base;
    let overlay = &stored.view.overlay;
    let desc = sort.dir == SortDir::Desc;

    let mut bi = 0usize;
    let mut di = 0usize;
    let mut merged_idx = 0usize;
    let mut out = Vec::with_capacity(need - offset);

    while merged_idx < need && (bi < base_prefix.len() || di < delta_slice.len()) {
        let pick_base = if bi >= base_prefix.len() {
            false
        } else if di >= delta_slice.len() {
            true
        } else {
            let b_id = base_prefix[bi];
            let d_id = delta_slice[di];
            let ord = cmp_base_vs_delta(snap, overlay, sort.key, b_id, d_id);
            let ord = if desc { ord.reverse() } else { ord };
            ord != Ordering::Greater
        };

        let hit = if pick_base {
            let id = base_prefix[bi];
            bi += 1;
            LiveHit::Base(id)
        } else {
            let id = delta_slice[di];
            di += 1;
            LiveHit::Delta(id)
        };

        if merged_idx >= offset {
            out.push(hit);
        }
        merged_idx += 1;
    }

    out
}

/// Exact total-order comparison between one Base entry and one Delta entry.
/// Consistent with both base ordering and delta ordering (strictly transitive!).
#[inline]
fn cmp_base_vs_delta(
    snap: &Snapshot,
    ov: &OverlayState,
    key: SortKey,
    b_id: u32,
    d_id: u32,
) -> Ordering {
    let de = &ov.delta_entries[d_id as usize];
    match key {
        SortKey::Path => {
            // Base entries `< path_anchor_slot` come BEFORE `de`; `>= path_anchor_slot` come AFTER `de`!
            if b_id < de.path_anchor_slot {
                Ordering::Less
            } else {
                Ordering::Greater
            }
        }
        SortKey::Name => {
            let nid = snap.entry_name_id()[b_id as usize] as usize;
            snap.folded_name(nid)
                .cmp(de.folded_name.as_bytes())
                .then_with(|| snap.raw_name(nid).cmp(de.raw_name.as_bytes()))
                .then(Ordering::Less)
        }
        SortKey::Size => {
            let bs = ov
                .meta_overrides
                .get(&b_id)
                .map_or_else(|| snap.entry_size(b_id as usize), |m| m.size);
            bs.cmp(&de.size).then(Ordering::Less)
        }
        SortKey::Mtime => {
            let bm = ov
                .meta_overrides
                .get(&b_id)
                .map_or_else(|| snap.entry_mtime(b_id as usize), |m| m.mtime);
            bm.cmp(&de.mtime).then(Ordering::Less)
        }
        SortKey::Crtime => {
            let bc = ov
                .meta_overrides
                .get(&b_id)
                .map_or_else(|| snap.entry_crtime(b_id as usize), |m| m.crtime);
            bc.cmp(&de.crtime).then(Ordering::Less)
        }
    }
}

/// Fetch `[offset..offset+limit]` of the base hits in `stored.sort` order, reusing `SearchEngine`'s
/// O(1) bitset paging, CSR Name streaming, and Parallel Top-K selection!
fn base_sorted_slice(stored: &mut LiveStoredSearch, offset: usize, limit: usize) -> Vec<u32> {
    let base_total = stored.base_total();
    if offset >= base_total || limit == 0 {
        return Vec::new();
    }
    let sort = stored.sort;

    // 1. Path sort: direct O(1) slice / bitset rank paging!
    if sort.key == SortKey::Path {
        return match (&stored.base_sparse, &stored.base_bits, sort.dir) {
            (Some(v), _, SortDir::Asc) => {
                let end = offset.saturating_add(limit).min(v.len());
                v[offset..end].to_vec()
            }
            (Some(v), _, SortDir::Desc) => {
                let end = v.len() - offset;
                let start = end.saturating_sub(limit);
                let mut p = v[start..end].to_vec();
                p.reverse();
                p
            }
            (None, Some(d), SortDir::Asc) => d.page_asc(offset, limit),
            (None, Some(d), SortDir::Desc) => d.page_desc(offset, limit),
            _ => Vec::new(),
        };
    }

    // 2. Dense + Name sort: stream directly from CSR postings (0 allocation!)
    if sort.key == SortKey::Name {
        if let Some(d) = &stored.base_bits {
            return stored.view.base_engine.page_name_from_postings(
                &stored.view.base,
                d,
                sort.dir,
                offset,
                limit,
            );
        }
    }

    // 3. Size / Mtime / Crtime (or Sparse Name): Parallel Top-K with geometric prefix cache!
    let need = offset.saturating_add(limit).min(base_total);
    let cache_ready = stored
        .base_sorted_prefix
        .as_ref()
        .is_some_and(|p| p.complete || p.ids.len() >= need);

    if !cache_ready {
        let snap = &stored.view.base;
        let ov_opt = (!stored.view.overlay.meta_overrides.is_empty())
            .then_some(&stored.view.overlay.meta_overrides);
        let k = need.next_power_of_two().max(LIVE_TOP_K_INITIAL).min(base_total);
        let use_top_k = base_total > 65_536 && k * 8 < base_total;

        let prefix = if use_top_k {
            if let Some(d) = &stored.base_bits {
                let ids = stored
                    .view
                    .base_engine
                    .parallel_top_k_dense(snap, d, sort, k, ov_opt);
                LiveBasePrefix {
                    complete: ids.len() >= base_total,
                    ids,
                }
            } else {
                let raw = stored.base_sparse.clone().unwrap_or_default();
                let ids = stored
                    .view
                    .base_engine
                    .full_packed_sort_ids(snap, raw, sort, ov_opt);
                LiveBasePrefix {
                    ids,
                    complete: true,
                }
            }
        } else {
            let raw = match (&stored.base_sparse, &stored.base_bits) {
                (Some(v), _) => v.clone(),
                (None, Some(d)) => d.page_asc(0, d.total()),
                _ => Vec::new(),
            };
            let ids = stored
                .view
                .base_engine
                .full_packed_sort_ids(snap, raw, sort, ov_opt);
            LiveBasePrefix {
                ids,
                complete: true,
            }
        };
        stored.base_sorted_prefix = Some(prefix);
    }

    let pref = stored.base_sorted_prefix.as_ref().unwrap();
    let end = need.min(pref.ids.len());
    pref.ids[offset..end].to_vec()
}

// --- Single-Directory Reconcile & Diff (Raw Name + Kind + Inode Identity!) ---

fn is_excluded_root_path(logical_dir: &str) -> bool {
    logical_dir == "/System/Volumes"
        || logical_dir.starts_with("/System/Volumes/")
        || logical_dir == "/dev"
        || logical_dir.starts_with("/dev/")
        || logical_dir == "/Volumes"
        || logical_dir.starts_with("/Volumes/")
}

fn logical_to_disk(index_root: &str, logical_dir: &str) -> String {
    if index_root == "/" {
        logical_dir.to_string()
    } else if logical_dir == "/" {
        index_root.to_string()
    } else {
        format!("{index_root}{logical_dir}")
    }
}

fn lstat_exists_non_dir(disk_path: &str) -> bool {
    let Ok(cpath) = CString::new(disk_path) else {
        return false;
    };
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::lstat(cpath.as_ptr(), &mut st) } != 0 {
        return false;
    }
    (st.st_mode & libc::S_IFMT) != libc::S_IFDIR
}

/// Look up a base directory by EXACT raw path (for reconcile identity, never conflating case!).
fn lookup_base_dir_exact_raw(base: &Snapshot, logical_dir: &str) -> Option<u32> {
    let trimmed = logical_dir.trim_matches('/');
    if trimmed.is_empty() {
        return Some(0);
    }
    let mut cur_dir = 0u32;
    let mut seg_fold = Vec::new();
    let ds = base.dir_start();
    let names = base.entry_name_id();
    let flags = base.entry_flags();

    for seg in trimmed.split('/') {
        if seg.is_empty() {
            continue;
        }
        crate::fold::fold_into(seg.as_bytes(), &mut seg_fold);
        let start = ds[cur_dir as usize] as usize;
        let end = ds[cur_dir as usize + 1] as usize;
        let mut lo = start;
        let mut hi = end;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if base.folded_name(names[mid] as usize) < seg_fold.as_slice() {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let mut found = None;
        let mut i = lo;
        while i < end && base.folded_name(names[i] as usize) == seg_fold.as_slice() {
            if (flags[i] & 0b11) == KIND_DIR && base.raw_name(names[i] as usize) == seg.as_bytes() {
                if let Some(cd) = base.dir_id_for_entry(i as u32) {
                    found = Some(cd);
                    break;
                }
            }
            i += 1;
        }
        cur_dir = found?;
    }
    Some(cur_dir)
}

/// True if `norm_dir` exists in the current live view under that EXACT raw path
/// (either root `"/"`, a non-detached base dir, or an alive delta dir).
fn lookup_base_child_exact_raw(base: &Snapshot, base_dir_id: u32, raw_name: &str) -> Option<u32> {
    let seg_fold = fold_bytes(raw_name.as_bytes());
    let ds = base.dir_start();
    let names = base.entry_name_id();
    let start = ds[base_dir_id as usize] as usize;
    let end = ds[base_dir_id as usize + 1] as usize;
    let mut lo = start;
    let mut hi = end;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if base.folded_name(names[mid] as usize) < seg_fold.as_slice() {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let mut i = lo;
    while i < end && base.folded_name(names[i] as usize) == seg_fold.as_slice() {
        if base.raw_name(names[i] as usize) == raw_name.as_bytes() {
            return Some(i as u32);
        }
        i += 1;
    }
    None
}

/// Fast O(1) incremental single-file update via `lstat(2)` + O(log M) binary search in `base`.
/// Returns `Ok(Some(report))` when handled incrementally without enumerating the parent directory,
/// or `Ok(None)` when the caller should fall back to `reconcile_single_dir_into(parent)`.
fn reconcile_single_file_into(
    base: &Snapshot,
    overlay: &mut OverlayState,
    index_root: &str,
    logical_file: &str,
    ws: &mut WriterState,
) -> io::Result<Option<ReconcileReport>> {
    let mut report = ReconcileReport::default();
    let norm_file = normalize_dir_path(logical_file);
    if norm_file == "/" {
        return Ok(None);
    }
    let Some(slash) = norm_file.rfind('/') else {
        return Ok(None);
    };
    let norm_dir = if slash == 0 {
        "/"
    } else {
        &norm_file[..slash]
    };
    let raw_name = &norm_file[slash + 1..];
    if raw_name.is_empty() {
        return Ok(None);
    }

    // If parent directory isn't live yet, fall back to parent dir reconcile.
    if norm_dir != "/" && !is_dir_live_exact_raw(base, overlay, norm_dir) {
        return Ok(None);
    }

    let disk_file = logical_to_disk(index_root, &norm_file);
    let Ok(cpath) = CString::new(disk_file.as_bytes()) else {
        return Ok(None);
    };
    ws.metrics.files_stat_updated += 1;
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    let lstat_rc = unsafe { libc::lstat(cpath.as_ptr(), &mut st) };

    let live_base_e = lookup_base_dir_exact_raw(base, norm_dir).and_then(|bd| {
        if overlay.detached_dirs.contains(&bd) {
            return None;
        }
        lookup_base_child_exact_raw(base, bd, raw_name)
            .filter(|&e| !overlay.is_base_tombstoned(e as usize))
    });
    let live_delta_di = overlay
        .raw_path_to_delta
        .get(&norm_file)
        .copied()
        .filter(|&di| overlay.delta_entries[di].alive);

    if lstat_rc != 0 {
        let err = io::Error::last_os_error();
        if err.kind() != io::ErrorKind::NotFound {
            // Permission / transient lstat error -> fall back cleanly
            return Ok(None);
        }
        // File removed!
        if let Some(base_e) = live_base_e {
            let fl = base.entry_flags()[base_e as usize];
            if (fl & 0b11) == KIND_DIR {
                if let Some(child_d) = base.dir_id_for_entry(base_e) {
                    overlay.detach_base_dir(base, child_d);
                } else {
                    overlay.tombstone_base_entry(base_e as usize);
                }
            } else {
                overlay.tombstone_base_entry(base_e as usize);
            }
            report.removed += 1;
        }
        if let Some(di) = live_delta_di {
            let fpath = overlay.delta_entries[di].folded_full_path.clone();
            if overlay.delta_entries[di].is_dir {
                overlay.remove_delta_subtree(&fpath);
            } else {
                Arc::make_mut(&mut overlay.delta_entries[di]).alive = false;
                overlay.alive_delta_count = overlay.alive_delta_count.saturating_sub(1);
            }
            report.removed += 1;
        }
        return Ok(Some(report));
    }

    let file_type = st.st_mode & libc::S_IFMT;
    if file_type == libc::S_IFDIR {
        // Entry is actually a directory -> fall back to directory reconcile.
        return Ok(None);
    }

    let kind = match file_type {
        libc::S_IFREG => KIND_FILE,
        libc::S_IFLNK => KIND_LINK,
        _ => KIND_OTHER,
    };
    let mut kind_flags = kind;
    if kind == KIND_FILE {
        kind_flags |= FLAG_SIZE_VALID;
    }
    #[cfg(target_os = "macos")]
    {
        if (st.st_flags & libc::UF_HIDDEN) != 0 {
            kind_flags |= FLAG_HIDDEN;
        }
        if (st.st_flags & 0x4000_0000) != 0 {
            kind_flags |= FLAG_DATALESS;
        }
    }
    let size = if kind == KIND_FILE {
        st.st_size.max(0) as u64
    } else {
        0
    };
    let mtime = st.st_mtime as i64;
    #[cfg(target_os = "macos")]
    let crtime = st.st_birthtime as i64;
    #[cfg(not(target_os = "macos"))]
    let crtime = st.st_ctime as i64;
    let inode = st.st_ino;

    if let Some(base_e) = live_base_e {
        let base_idx = base_e as usize;
        let cur = overlay
            .meta_overrides
            .get(&base_e)
            .copied()
            .unwrap_or(EntryMetaOverride {
                flags: base.entry_flags()[base_idx],
                size: base.entry_size(base_idx),
                mtime: base.entry_mtime(base_idx),
                crtime: base.entry_crtime(base_idx),
            });
        if (cur.flags & 0b11) != kind {
            // Object kind changed (e.g. dir -> file or file -> symlink) -> fall back to parent dir reconcile
            return Ok(None);
        }
        if cur.size != size || cur.mtime != mtime || cur.crtime != crtime || cur.flags != kind_flags {
            overlay.meta_overrides.insert(
                base_e,
                EntryMetaOverride {
                    flags: kind_flags,
                    size,
                    mtime,
                    crtime,
                },
            );
            report.modified += 1;
        }
        return Ok(Some(report));
    }

    if let Some(di) = live_delta_di {
        let cur_kind = overlay.delta_entries[di].flags & 0b11;
        if cur_kind != kind {
            return Ok(None);
        }
        let de_ref = &overlay.delta_entries[di];
        if de_ref.size != size
            || de_ref.mtime != mtime
            || de_ref.crtime != crtime
            || de_ref.flags != kind_flags
        {
            let de = Arc::make_mut(&mut overlay.delta_entries[di]);
            de.size = size;
            de.mtime = mtime;
            de.crtime = crtime;
            de.flags = kind_flags;
            report.modified += 1;
        }
        return Ok(Some(report));
    }

    // Brand-new file!
    overlay.upsert_delta(DeltaEntry::new(
        base,
        norm_dir,
        raw_name,
        kind_flags,
        size,
        mtime,
        crtime,
        inode,
        false,
    ));
    report.added += 1;
    Ok(Some(report))
}

fn is_dir_live_exact_raw(base: &Snapshot, overlay: &OverlayState, norm_dir: &str) -> bool {
    if norm_dir == "/" {
        return true;
    }
    if let Some(d) = lookup_base_dir_exact_raw(base, norm_dir) {
        if !overlay.detached_dirs.contains(&d) {
            let se = base.dir_self_entry()[d as usize];
            if se == NONE || !overlay.is_base_tombstoned(se as usize) {
                return true;
            }
        }
    }
    if let Some(&di) = overlay.raw_path_to_delta.get(norm_dir) {
        let de = &overlay.delta_entries[di];
        if de.alive && de.is_dir {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn reconcile_single_dir_into(
    base: &Snapshot,
    overlay: &mut OverlayState,
    index_root: &str,
    logical_dir_path: &str,
    recursive: bool,
    ws: &mut WriterState,
    now: Instant,
    probe_budget: &mut usize,
) -> io::Result<ReconcileReport> {
    let mut report = ReconcileReport::default();
    let norm_dir = normalize_dir_path(logical_dir_path);
    let disk_dir = logical_to_disk(index_root, &norm_dir);
    let folded_dir = String::from_utf8_lossy(&fold_bytes(norm_dir.as_bytes())).into_owned();

    // Gate 2 P0-2 fix (case-only dir rename on case-insensitive APFS):
    // Only reconcile `norm_dir` if it actually exists in the live view under that EXACT raw path!
    // Otherwise (e.g. stale `/photos` after rename to `/Photos`, which still opens on APFS),
    // leave it to the parent directory's reconcile so zero ghost children are created.
    if norm_dir != "/" && !is_dir_live_exact_raw(base, overlay, &norm_dir) {
        return Ok(report);
    }

    ws.metrics.dirs_enumerated += 1;
    let listing = match list_single_dir(disk_dir.as_bytes()) {
        Ok(l) => {
            ws.denied_cache.invalidate(&norm_dir);
            // Record adaptive relist debounce for massive high-churn directories
            if l.entries.len() >= HUGE_DIR_ENTRY_THRESHOLD {
                ws.large_dir_next_relist
                    .insert(norm_dir.clone(), now + HUGE_DIR_RELIST_COOLDOWN);
            } else if l.entries.len() >= LARGE_DIR_ENTRY_THRESHOLD {
                ws.large_dir_next_relist
                    .insert(norm_dir.clone(), now + LARGE_DIR_RELIST_COOLDOWN);
            }
            l
        }
        Err(e) if e.raw_os_error() == Some(libc::ENOTDIR) => {
            ws.denied_cache.invalidate_subtree(&norm_dir);
            // Gate 2 P0 fix: a directory was replaced by a same-named file/symlink!
            // Detach old base dir & delta descendants, then reconcile the parent dir so the new file is indexed!
            if let Some(base_dir_id) = lookup_base_dir_exact_raw(base, &norm_dir) {
                if base_dir_id > 0 {
                    overlay.detach_base_dir(base, base_dir_id);
                    report.removed += 1;
                }
            }
            if lstat_exists_non_dir(&disk_dir) {
                overlay.remove_delta_descendants(&folded_dir);
                if norm_dir != "/" {
                    let parent = Path::new(&norm_dir)
                        .parent()
                        .and_then(|p| p.to_str())
                        .unwrap_or("/");
                    let pr = reconcile_single_dir_into(
                        base,
                        overlay,
                        index_root,
                        parent,
                        false,
                        ws,
                        now,
                        probe_budget,
                    )?;
                    report.added += pr.added;
                    report.removed += pr.removed;
                    report.modified += pr.modified;
                    report.skipped_incomplete |= pr.skipped_incomplete;
                }
            } else {
                let before = overlay.alive_delta_count;
                overlay.remove_delta_subtree(&folded_dir);
                report.removed += before.saturating_sub(overlay.alive_delta_count);
            }
            return Ok(report);
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            ws.denied_cache.invalidate_subtree(&norm_dir);
            if let Some(base_dir_id) = lookup_base_dir_exact_raw(base, &norm_dir) {
                if base_dir_id > 0 && !overlay.detached_dirs.contains(&base_dir_id) {
                    overlay.detach_base_dir(base, base_dir_id);
                    report.removed += 1;
                }
            }
            let before = overlay.alive_delta_count;
            overlay.remove_delta_subtree(&folded_dir);
            report.removed += before.saturating_sub(overlay.alive_delta_count);
            return Ok(report);
        }
        Err(e) => {
            // Permission denied (`EPERM` macOS TCC / `EACCES` POSIX) vs transient error:
            // NEVER infer deletions! Cache denied paths so we don't cause a TCC permission storm.
            if let Some(errno) = permission_denied_errno(&e) {
                ws.metrics.permission_denials += 1;
                let fp = ws
                    .denied_cache
                    .record_denied(&norm_dir, &disk_dir, errno, recursive, now);
                // Hold the watermark & keep in `pending_dirty_dirs` ONLY for user-owned `EACCES`
                // (e.g. temporarily `chmod 000` directory); persistent macOS TCC (`EPERM`) and
                // root-owned system dirs (`EACCES`, uid != euid) stay in `denied_cache` with
                // exponential backoff + `lstat` change detection without wedging the watermark.
                if is_user_owned_eacces(errno, fp) {
                    report.skipped_incomplete = true;
                }
            } else {
                report.skipped_incomplete = true;
            }
            return Ok(report);
        }
    };

    if listing.incomplete {
        report.skipped_incomplete = true;
    }

    let is_large_reconcile = listing.entries.len() >= LARGE_DIR_ENTRY_THRESHOLD;

    // Build map of disk children keyed by EXACT raw `&[u8]` (borrows directly from `listing.names`
    // with ZERO per-entry heap `String` allocations, even for 170k-entry cache directories!).
    let mut disk_children: FxHashMap<&[u8], &RawEntry> =
        FxHashMap::with_capacity_and_hasher(listing.entries.len(), Default::default());
    for e in &listing.entries {
        disk_children.insert(listing.name_bytes(e), e);
    }

    // Collect currently-live base children of `norm_dir` keyed by EXACT raw `&[u8]` (0 heap allocs!)
    let mut live_base_children: FxHashMap<&[u8], u32> = FxHashMap::default();
    if let Some(base_dir_id) = lookup_base_dir_exact_raw(base, &norm_dir) {
        if !overlay.detached_dirs.contains(&base_dir_id) {
            let s = base.dir_start()[base_dir_id as usize] as usize;
            let e = base.dir_start()[base_dir_id as usize + 1] as usize;
            live_base_children.reserve(e.saturating_sub(s));
            let names = base.entry_name_id();
            for i in s..e {
                if !overlay.is_base_tombstoned(i) {
                    live_base_children.insert(base.raw_name(names[i] as usize), i as u32);
                }
            }
        }
    }

    let mut live_delta_children: FxHashMap<Vec<u8>, usize> = FxHashMap::default();
    if let Some(idxs) = overlay.dir_to_delta_children.get(&norm_dir) {
        live_delta_children.reserve(idxs.len());
        for &di in idxs {
            if overlay.delta_entries[di].alive {
                live_delta_children.insert(overlay.delta_entries[di].raw_name.as_bytes().to_vec(), di);
            }
        }
    }

    // 1. Deletions (ONLY when listing was complete!)
    if !listing.incomplete {
        for (&rname_bytes, &base_e) in &live_base_children {
            if !disk_children.contains_key(rname_bytes) {
                let fl = base.entry_flags()[base_e as usize];
                if (fl & 0b11) == KIND_DIR {
                    let rname = String::from_utf8_lossy(rname_bytes);
                    ws.denied_cache.invalidate_subtree(&join_path(&norm_dir, &rname));
                    if let Some(child_d) = base.dir_id_for_entry(base_e) {
                        overlay.detach_base_dir(base, child_d);
                    } else {
                        overlay.tombstone_base_entry(base_e as usize);
                    }
                } else {
                    overlay.tombstone_base_entry(base_e as usize);
                }
                report.removed += 1;
            }
        }
        for (rname_bytes, &di) in &live_delta_children {
            if !disk_children.contains_key(rname_bytes.as_slice()) {
                let fpath = overlay.delta_entries[di].folded_full_path.clone();
                if overlay.delta_entries[di].is_dir {
                    let rname = String::from_utf8_lossy(rname_bytes);
                    ws.denied_cache.invalidate_subtree(&join_path(&norm_dir, &rname));
                    overlay.remove_delta_subtree(&fpath);
                } else {
                    Arc::make_mut(&mut overlay.delta_entries[di]).alive = false;
                    overlay.alive_delta_count = overlay.alive_delta_count.saturating_sub(1);
                }
                report.removed += 1;
            }
        }
    }

    // 2. Additions, kind changes, atomic directory inode swaps, and metadata patches
    let mut subdirs_to_walk: Vec<String> = Vec::new();
    let mut existing_dirs_to_recurse: Vec<String> = Vec::new();

    for (&raw_name_bytes, &re) in &disk_children {
        let child_kind = re.kind_flags & 0b11;
        let child_is_dir = child_kind == KIND_DIR;

        if let Some(&base_e) = live_base_children.get(raw_name_bytes) {
            let base_idx = base_e as usize;
            let cur = overlay
                .meta_overrides
                .get(&base_e)
                .copied()
                .unwrap_or(EntryMetaOverride {
                    flags: base.entry_flags()[base_idx],
                    size: base.entry_size(base_idx),
                    mtime: base.entry_mtime(base_idx),
                    crtime: base.entry_crtime(base_idx),
                });
            let cur_kind = cur.flags & 0b11;

            // Check for atomic directory replacement (same name, DIFFERENT inode!).
            // Gate 2 P0-1 fix: skip inode comparison on firmlinks (`FLAG_FIRMLINK`), because
            // the parent's bulk listing returns the System-volume stub inode while `base.dir_inode`
            // stores the `fstat()` Data-volume inode!
            let is_firmlink = (re.kind_flags & FLAG_FIRMLINK) != 0;
            let dir_inode_replaced = !is_firmlink
                && child_is_dir
                && cur_kind == KIND_DIR
                && re.inode != 0
                && base
                    .dir_id_for_entry(base_e)
                    .is_some_and(|cd| base.dir_inode()[cd as usize] != 0 && base.dir_inode()[cd as usize] != re.inode);

            if cur_kind != child_kind || dir_inode_replaced {
                let raw_name = String::from_utf8_lossy(raw_name_bytes);
                if cur_kind == KIND_DIR {
                    if let Some(cd) = base.dir_id_for_entry(base_e) {
                        overlay.detach_base_dir(base, cd);
                    }
                }
                overlay.tombstone_base_entry(base_idx);
                overlay.upsert_delta(DeltaEntry::new(
                    base,
                    &norm_dir,
                    &raw_name,
                    re.kind_flags,
                    re.size,
                    re.mtime,
                    re.crtime,
                    re.inode,
                    false,
                ));
                report.modified += 1;
                if child_is_dir {
                    subdirs_to_walk.push(join_path(&norm_dir, &raw_name));
                }
            } else {
                if cur.size != re.size
                    || cur.mtime != re.mtime
                    || cur.crtime != re.crtime
                    || cur.flags != re.kind_flags
                {
                    overlay.meta_overrides.insert(
                        base_e,
                        EntryMetaOverride {
                            flags: re.kind_flags,
                            size: re.size,
                            mtime: re.mtime,
                            crtime: re.crtime,
                        },
                    );
                    report.modified += 1;
                }
                if recursive && child_is_dir {
                    let raw_name = String::from_utf8_lossy(raw_name_bytes);
                    existing_dirs_to_recurse.push(join_path(&norm_dir, &raw_name));
                }
            }
        } else if let Some(&di) = live_delta_children.get(raw_name_bytes) {
            let cur_kind = overlay.delta_entries[di].flags & 0b11;
            let cur_ino = overlay.delta_entries[di].inode;
            let dir_inode_replaced =
                child_is_dir && cur_kind == KIND_DIR && re.inode != 0 && cur_ino != 0 && cur_ino != re.inode;

            if cur_kind != child_kind || dir_inode_replaced {
                let raw_name = String::from_utf8_lossy(raw_name_bytes);
                let fpath = overlay.delta_entries[di].folded_full_path.clone();
                if cur_kind == KIND_DIR {
                    overlay.remove_delta_subtree(&fpath);
                } else {
                    Arc::make_mut(&mut overlay.delta_entries[di]).alive = false;
                    overlay.alive_delta_count = overlay.alive_delta_count.saturating_sub(1);
                }
                overlay.upsert_delta(DeltaEntry::new(
                    base,
                    &norm_dir,
                    &raw_name,
                    re.kind_flags,
                    re.size,
                    re.mtime,
                    re.crtime,
                    re.inode,
                    false,
                ));
                report.modified += 1;
                if child_is_dir {
                    subdirs_to_walk.push(join_path(&norm_dir, &raw_name));
                }
            } else {
                let de_ref = &overlay.delta_entries[di];
                if de_ref.size != re.size
                    || de_ref.mtime != re.mtime
                    || de_ref.crtime != re.crtime
                    || de_ref.flags != re.kind_flags
                {
                    let de = Arc::make_mut(&mut overlay.delta_entries[di]);
                    de.size = re.size;
                    de.mtime = re.mtime;
                    de.crtime = re.crtime;
                    de.flags = re.kind_flags;
                    de.is_dir = child_is_dir;
                    report.modified += 1;
                }
                if recursive && child_is_dir {
                    let raw_name = String::from_utf8_lossy(raw_name_bytes);
                    existing_dirs_to_recurse.push(join_path(&norm_dir, &raw_name));
                }
            }
        } else {
            // Brand new entry (or renamed/moved directory!)
            let raw_name = String::from_utf8_lossy(raw_name_bytes);
            let child_logical = join_path(&norm_dir, &raw_name);
            if index_root == "/" && is_excluded_root_path(&child_logical) {
                continue;
            }
            overlay.upsert_delta(DeltaEntry::new(
                base,
                &norm_dir,
                &raw_name,
                re.kind_flags,
                re.size,
                re.mtime,
                re.crtime,
                re.inode,
                false,
            ));
            report.added += 1;
            if child_is_dir && !re.maybe_empty {
                subdirs_to_walk.push(child_logical);
            }
        }
    }

    // Release large temporary diff maps & `listing` before recursing / returning so freed arenas
    // can be handed back to macOS immediately!
    drop(disk_children);
    drop(live_base_children);
    drop(live_delta_children);
    drop(listing);
    if is_large_reconcile {
        crate::platform::release_unused_memory();
    }

    // 3. Populate newly discovered / atomically replaced directory subtrees into DeltaArena.
    // Gate 2 P0 fix: NEVER swallow failed or incomplete `scan_root` walks — mark pending recursive!
    for sub in subdirs_to_walk {
        let sub_disk = logical_to_disk(index_root, &sub);
        if ws
            .denied_cache
            .should_skip(&sub, &sub_disk, now, probe_budget)
        {
            ws.metrics.denied_cache_hits += 1;
            continue;
        }
        ws.metrics.dirs_enumerated += 1;
        match scan_root(sub_disk.as_bytes(), 4) {
            Ok(sub_walk) => {
                ws.denied_cache.invalidate(&sub);
                let added = ingest_walk_into_delta(base, overlay, &sub, &sub_walk);
                report.added += added;
                if sub_walk.stats.incomplete_listings > 0
                    || sub_walk.stats.emfile_dirs > 0
                    || sub_walk.stats.other_err_dirs > 0
                {
                    report.skipped_incomplete = true;
                    overlay.mark_pending(sub, true);
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                // Transiently deleted before we walked it; next parent event cleans it up.
            }
            Err(e) => {
                if let Some(errno) = permission_denied_errno(&e) {
                    ws.metrics.permission_denials += 1;
                    let fp = ws
                        .denied_cache
                        .record_denied(&sub, &sub_disk, errno, true, now);
                    if is_user_owned_eacces(errno, fp) {
                        report.skipped_incomplete = true;
                        overlay.mark_pending(sub, true);
                    }
                } else {
                    report.skipped_incomplete = true;
                    overlay.mark_pending(sub, true);
                }
            }
        }
    }

    // 4. Recursive reconcile on MustScanSubDirs
    if recursive {
        for sub in existing_dirs_to_recurse {
            let sub_disk = logical_to_disk(index_root, &sub);
            if ws
                .denied_cache
                .should_skip(&sub, &sub_disk, now, probe_budget)
            {
                ws.metrics.denied_cache_hits += 1;
                continue;
            }
            match reconcile_single_dir_into(
                base,
                overlay,
                index_root,
                &sub,
                true,
                ws,
                now,
                probe_budget,
            ) {
                Ok(sr) => {
                    report.added += sr.added;
                    report.removed += sr.removed;
                    report.modified += sr.modified;
                    if sr.skipped_incomplete {
                        report.skipped_incomplete = true;
                        overlay.mark_pending(sub, true);
                    }
                }
                Err(_) => {
                    report.skipped_incomplete = true;
                    overlay.mark_pending(sub, true);
                }
            }
        }
    }

    Ok(report)
}

fn ingest_walk_into_delta(
    base: &Snapshot,
    overlay: &mut OverlayState,
    root_path: &str,
    walk: &WalkResult,
) -> usize {
    if walk.listings.is_empty() {
        return 0;
    }
    let mut added = 0usize;
    let mut stack: Vec<(u32, String)> = vec![(0, normalize_dir_path(root_path))];
    while let Some((lid, dir_path)) = stack.pop() {
        let l = &walk.listings[lid as usize];
        for e in &l.entries {
            let raw_name = String::from_utf8_lossy(l.name_bytes(e)).into_owned();
            let child_inc = e.child_dir != NONE && walk.listings[e.child_dir as usize].incomplete;
            overlay.upsert_delta(DeltaEntry::new(
                base,
                &dir_path,
                &raw_name,
                e.kind_flags,
                e.size,
                e.mtime,
                e.crtime,
                e.inode,
                child_inc,
            ));
            added += 1;
            if e.child_dir != NONE {
                stack.push((e.child_dir, join_path(&dir_path, &raw_name)));
            }
        }
    }
    added
}

// --- Logical Compaction View -> Clean WalkResult ---

fn materialize_logical_walk(base: &Snapshot, overlay: &OverlayState) -> WalkResult {
    let mut path_to_lid: FxHashMap<String, u32> = FxHashMap::default();
    let mut listings: Vec<DirListing> = Vec::with_capacity(base.num_dirs() + 64);

    let d_inodes = base.dir_inode();
    let d_flags = base.dir_flags();

    listings.push(DirListing {
        id: 0,
        dir_inode: d_inodes[0],
        incomplete: (d_flags[0] & DIR_FLAG_INCOMPLETE) != 0,
        names: Vec::new(),
        entries: Vec::new(),
    });
    path_to_lid.insert("/".to_string(), 0);

    let num_dirs = base.num_dirs();
    let ds = base.dir_start();
    let flags = base.entry_flags();
    let name_ids = base.entry_name_id();

    let mut base_dir_to_lid: Vec<u32> = vec![NONE; num_dirs];
    base_dir_to_lid[0] = 0;

    for d in 1..num_dirs {
        if overlay.detached_dirs.contains(&(d as u32)) {
            continue;
        }
        let p = base.dir_parent()[d] as usize;
        if base_dir_to_lid[p] == NONE {
            continue;
        }
        let lid = listings.len() as u32;
        base_dir_to_lid[d] = lid;
        let dp = base.dir_path(d as u32);
        path_to_lid.insert(dp, lid);
        listings.push(DirListing {
            id: lid,
            dir_inode: d_inodes[d],
            incomplete: (d_flags[d] & DIR_FLAG_INCOMPLETE) != 0,
            names: Vec::new(),
            entries: Vec::new(),
        });
    }

    for d in 0..num_dirs {
        let lid = base_dir_to_lid[d];
        if lid == NONE {
            continue;
        }
        let s = ds[d] as usize;
        let e = ds[d + 1] as usize;
        for i in s..e {
            if overlay.is_base_tombstoned(i) {
                continue;
            }
            let raw = base.raw_name(name_ids[i] as usize);
            let (fl, size, mtime, crtime) = if let Some(ov) = overlay.meta_overrides.get(&(i as u32)) {
                (ov.flags, ov.size, ov.mtime, ov.crtime)
            } else {
                (flags[i], base.entry_size(i), base.entry_mtime(i), base.entry_crtime(i))
            };
            let child_dir = if (fl & 0b11) == KIND_DIR {
                base.dir_id_for_entry(i as u32)
                    .map(|cd| base_dir_to_lid[cd as usize])
                    .unwrap_or(NONE)
            } else {
                NONE
            };
            let l = &mut listings[lid as usize];
            let name_off = l.names.len() as u32;
            l.names.extend_from_slice(raw);
            l.entries.push(RawEntry {
                name_off,
                name_len: raw.len() as u16,
                kind_flags: fl,
                maybe_empty: false,
                size,
                mtime,
                crtime,
                inode: 0,
                child_dir,
            });
        }
    }

    let mut alive_deltas: Vec<&DeltaEntry> = overlay
        .delta_entries
        .iter()
        .map(|d| d.as_ref())
        .filter(|d| d.alive)
        .collect();
    alive_deltas.sort_by_key(|d| d.raw_comps.len());

    for de in &alive_deltas {
        if de.is_dir && !path_to_lid.contains_key(&de.raw_full_path) {
            let lid = listings.len() as u32;
            path_to_lid.insert(de.raw_full_path.clone(), lid);
            listings.push(DirListing {
                id: lid,
                dir_inode: de.inode,
                incomplete: de.incomplete,
                names: Vec::new(),
                entries: Vec::new(),
            });
        }
    }

    for de in &alive_deltas {
        let Some(&parent_lid) = path_to_lid.get(&de.dir_path) else {
            continue;
        };
        let child_dir = if de.is_dir {
            path_to_lid.get(&de.raw_full_path).copied().unwrap_or(NONE)
        } else {
            NONE
        };
        let l = &mut listings[parent_lid as usize];
        let name_off = l.names.len() as u32;
        l.names.extend_from_slice(de.raw_name.as_bytes());
        l.entries.push(RawEntry {
            name_off,
            name_len: de.raw_name.len() as u16,
            kind_flags: de.flags,
            maybe_empty: false,
            size: de.size,
            mtime: de.mtime,
            crtime: de.crtime,
            inode: de.inode,
            child_dir,
        });
    }

    WalkResult {
        listings,
        stats: WalkStats::default(),
    }
}

// --- Pre-Compiled Delta AST (Regex / Globs / Aliases compiled ONCE per query!) ---

enum CompiledDeltaSeg {
    Star,
    GlobStar,
    Substr(String),
    Prefix(String),
    Suffix(String),
    Exact(String),
    Glob(Regex),
}

enum CompiledDeltaLeaf {
    FileOnly,
    FolderOnly,
    Size(RangeFilter<u64>),
    DateModified(RangeFilter<i64>),
    DateCreated(RangeFilter<i64>),
    Ext(Vec<Vec<u8>>),
    /// Accepts original folded path + canonicalized symlink alias (e.g. `/tmp` -> `/private/tmp`).
    InFolder(Vec<String>),
    Parent(Vec<String>),
    WildcardBasename { re: Regex, case_sensitive: bool },
    Regex { re: Regex, match_path: bool },
    PathTerm {
        segs: Vec<CompiledDeltaSeg>,
        match_path: bool,
        case_sensitive: bool,
    },
}

enum CompiledDeltaExpr {
    Empty,
    Never,
    Not(Box<CompiledDeltaExpr>),
    And(Vec<CompiledDeltaExpr>),
    Or(Vec<CompiledDeltaExpr>),
    Leaf(CompiledDeltaLeaf),
}

impl CompiledDeltaExpr {
    fn compile(expr: &Expr, index_root: &str) -> Result<Self, QueryError> {
        match expr {
            Expr::Empty => Ok(Self::Empty),
            Expr::Never => Ok(Self::Never),
            Expr::Not(i) => Ok(Self::Not(Box::new(Self::compile(i, index_root)?))),
            Expr::And(parts) => {
                let mut out = Vec::with_capacity(parts.len());
                for p in parts {
                    out.push(Self::compile(p, index_root)?);
                }
                Ok(Self::And(out))
            }
            Expr::Or(parts) => {
                let mut out = Vec::with_capacity(parts.len());
                for p in parts {
                    out.push(Self::compile(p, index_root)?);
                }
                Ok(Self::Or(out))
            }
            Expr::Leaf(leaf) => Ok(Self::Leaf(compile_delta_leaf(leaf, index_root)?)),
        }
    }

    fn eval(&self, de: &DeltaEntry) -> bool {
        match self {
            Self::Empty => true,
            Self::Never => false,
            Self::Not(i) => !i.eval(de),
            Self::And(parts) => parts.iter().all(|p| p.eval(de)),
            Self::Or(parts) => parts.iter().any(|p| p.eval(de)),
            Self::Leaf(l) => eval_compiled_delta_leaf(l, de),
        }
    }
}

fn scope_path_variants(raw_path: &str, index_root: &str) -> Vec<String> {
    let mut out = Vec::with_capacity(2);
    let norm = normalize_dir_path(raw_path);
    out.push(String::from_utf8_lossy(&fold_bytes(norm.as_bytes())).into_owned());
    if let Ok(canon) = std::fs::canonicalize(&norm) {
        if let Some(cs) = canon.to_str() {
            let mut logical = normalize_dir_path(cs);
            if index_root != "/" {
                let pref = format!("{index_root}/");
                if logical == index_root {
                    logical = "/".to_string();
                } else if let Some(rest) = logical.strip_prefix(&pref) {
                    logical = format!("/{rest}");
                }
            }
            let fc = String::from_utf8_lossy(&fold_bytes(logical.as_bytes())).into_owned();
            if !out.contains(&fc) {
                out.push(fc);
            }
        }
    }
    out
}

fn compile_delta_leaf(leaf: &Leaf, index_root: &str) -> Result<CompiledDeltaLeaf, QueryError> {
    match leaf {
        Leaf::FileOnly => Ok(CompiledDeltaLeaf::FileOnly),
        Leaf::FolderOnly => Ok(CompiledDeltaLeaf::FolderOnly),
        Leaf::Size(r) => Ok(CompiledDeltaLeaf::Size(*r)),
        Leaf::DateModified(r) => Ok(CompiledDeltaLeaf::DateModified(*r)),
        Leaf::DateCreated(r) => Ok(CompiledDeltaLeaf::DateCreated(*r)),
        Leaf::Ext(exts) => Ok(CompiledDeltaLeaf::Ext(
            exts.iter().map(|e| fold_bytes(e.as_bytes())).collect(),
        )),
        Leaf::InFolder(p) => Ok(CompiledDeltaLeaf::InFolder(scope_path_variants(p, index_root))),
        Leaf::Parent(p) => Ok(CompiledDeltaLeaf::Parent(scope_path_variants(p, index_root))),
        Leaf::WildcardBasename {
            pattern,
            case_sensitive,
        } => {
            let pat = if *case_sensitive {
                String::from_utf8_lossy(&nfc_preserve_case(pattern.as_bytes())).into_owned()
            } else {
                String::from_utf8_lossy(&fold_bytes(pattern.as_bytes())).into_owned()
            };
            let re = RegexBuilder::new(&glob_to_regex(&pat))
                .dot_matches_new_line(true)
                .build()
                .map_err(|e| QueryError::new(format!("invalid wildcard: {e}")))?;
            Ok(CompiledDeltaLeaf::WildcardBasename {
                re,
                case_sensitive: *case_sensitive,
            })
        }
        Leaf::Regex { pattern, mods } => {
            let re = RegexBuilder::new(pattern)
                .case_insensitive(!mods.case_sensitive)
                .dot_matches_new_line(true)
                .build()
                .map_err(|e| QueryError::new(format!("invalid regex: {e}")))?;
            Ok(CompiledDeltaLeaf::Regex {
                re,
                match_path: mods.match_path,
            })
        }
        Leaf::PathTerm { segments, mods, .. } => {
            let norm = |s: &str| -> String {
                if mods.case_sensitive {
                    String::from_utf8_lossy(&nfc_preserve_case(s.as_bytes())).into_owned()
                } else {
                    String::from_utf8_lossy(&fold_bytes(s.as_bytes())).into_owned()
                }
            };
            let mut segs = Vec::with_capacity(segments.len());
            for seg in segments {
                match seg {
                    PathSegment::Star => segs.push(CompiledDeltaSeg::Star),
                    PathSegment::GlobStar => segs.push(CompiledDeltaSeg::GlobStar),
                    PathSegment::Substr(s) => segs.push(CompiledDeltaSeg::Substr(norm(s))),
                    PathSegment::Prefix(s) => segs.push(CompiledDeltaSeg::Prefix(norm(s))),
                    PathSegment::Suffix(s) => segs.push(CompiledDeltaSeg::Suffix(norm(s))),
                    PathSegment::Exact(s) => segs.push(CompiledDeltaSeg::Exact(norm(s))),
                    PathSegment::Glob(g) => {
                        let re = RegexBuilder::new(&glob_to_regex(&norm(g)))
                            .dot_matches_new_line(true)
                            .build()
                            .map_err(|e| QueryError::new(format!("invalid glob: {e}")))?;
                        segs.push(CompiledDeltaSeg::Glob(re));
                    }
                }
            }
            Ok(CompiledDeltaLeaf::PathTerm {
                segs,
                match_path: mods.match_path,
                case_sensitive: mods.case_sensitive,
            })
        }
    }
}

fn eval_compiled_delta_leaf(leaf: &CompiledDeltaLeaf, de: &DeltaEntry) -> bool {
    match leaf {
        CompiledDeltaLeaf::FileOnly => !de.is_dir,
        CompiledDeltaLeaf::FolderOnly => de.is_dir,
        CompiledDeltaLeaf::Size(r) => {
            (de.flags & 0b11) == KIND_FILE
                && (de.flags & FLAG_SIZE_VALID) != 0
                && (de.flags & FLAG_ATTRS_UNKNOWN) == 0
                && r.matches_u64(de.size)
        }
        CompiledDeltaLeaf::DateModified(r) => {
            (de.flags & FLAG_ATTRS_UNKNOWN) == 0 && r.matches_i64(de.mtime)
        }
        CompiledDeltaLeaf::DateCreated(r) => {
            (de.flags & FLAG_ATTRS_UNKNOWN) == 0 && r.matches_i64(de.crtime)
        }
        CompiledDeltaLeaf::Ext(exts) => {
            if (de.flags & 0b11) != KIND_FILE {
                return false;
            }
            crate::snapshot::extract_ext(de.folded_name.as_bytes())
                .is_some_and(|e| exts.iter().any(|w| w.as_slice() == e))
        }
        CompiledDeltaLeaf::InFolder(paths) => paths.iter().any(|fp| {
            if fp == "/" {
                true
            } else {
                de.folded_full_path.starts_with(fp)
                    && de.folded_full_path.as_bytes().get(fp.len()) == Some(&b'/')
            }
        }),
        CompiledDeltaLeaf::Parent(paths) => paths.iter().any(|fp| de.folded_dir_path == *fp),
        CompiledDeltaLeaf::WildcardBasename { re, case_sensitive } => {
            let hay = if *case_sensitive {
                &de.nfc_name
            } else {
                &de.folded_name
            };
            re.is_match(hay)
        }
        CompiledDeltaLeaf::Regex { re, match_path } => {
            if *match_path {
                re.is_match(&de.raw_full_path)
            } else {
                re.is_match(&de.nfc_name)
            }
        }
        CompiledDeltaLeaf::PathTerm {
            segs,
            match_path,
            case_sensitive,
        } => {
            let comps = if *case_sensitive {
                &de.nfc_comps
            } else {
                &de.folded_comps
            };
            eval_compiled_segs(comps, segs, *match_path)
        }
    }
}

/// Evaluate compiled path segments with EXACT parity against `engine.rs`'s `ChainNfa`,
/// including trailing `**` requiring at least one strict descendant (`a/**` does NOT match `a` itself!).
fn eval_compiled_segs(comps: &[String], segs: &[CompiledDeltaSeg], match_path: bool) -> bool {
    let n = comps.len();
    if segs.is_empty() {
        return true;
    }
    if segs.iter().all(|s| matches!(s, CompiledDeltaSeg::GlobStar)) {
        return true;
    }
    let trailing_globstar = matches!(segs.last(), Some(CompiledDeltaSeg::GlobStar));

    fn seg_matches(seg: &CompiledDeltaSeg, comp: &str) -> bool {
        match seg {
            CompiledDeltaSeg::Star | CompiledDeltaSeg::GlobStar => true,
            CompiledDeltaSeg::Substr(s) => comp.contains(s.as_str()),
            CompiledDeltaSeg::Prefix(s) => comp.starts_with(s.as_str()),
            CompiledDeltaSeg::Suffix(s) => comp.ends_with(s.as_str()),
            CompiledDeltaSeg::Exact(s) => comp == s.as_str(),
            CompiledDeltaSeg::Glob(re) => re.is_match(comp),
        }
    }

    fn dp(
        comps: &[String],
        segs: &[CompiledDeltaSeg],
        ci: usize,
        si: usize,
        match_path: bool,
        trailing_globstar: bool,
    ) -> bool {
        if si == segs.len() {
            return match_path || ci == comps.len();
        }
        if matches!(segs[si], CompiledDeltaSeg::GlobStar) {
            let is_last = si + 1 == segs.len();
            if is_last && trailing_globstar {
                // `a/**`: requires at least one strict descendant (`ci < comps.len()`)!
                return ci < comps.len();
            }
            for skip in ci..=comps.len() {
                if dp(comps, segs, skip, si + 1, match_path, trailing_globstar) {
                    return true;
                }
            }
            return false;
        }
        if ci >= comps.len() {
            return false;
        }
        seg_matches(&segs[si], &comps[ci])
            && dp(comps, segs, ci + 1, si + 1, match_path, trailing_globstar)
    }

    for start in 0..n {
        if dp(comps, segs, start, 0, match_path, trailing_globstar) {
            return true;
        }
    }
    false
}

fn apply_tombstones(bits: &mut [u64], tombstones: &[u64]) {
    for (a, &t) in bits.iter_mut().zip(tombstones.iter()) {
        *a &= !t;
    }
}

fn expr_uses_metadata(expr: &Expr) -> bool {
    match expr {
        Expr::Empty | Expr::Never => false,
        Expr::Not(i) => expr_uses_metadata(i),
        Expr::And(p) | Expr::Or(p) => p.iter().any(expr_uses_metadata),
        Expr::Leaf(l) => matches!(
            l,
            Leaf::Size(_)
                | Leaf::DateModified(_)
                | Leaf::DateCreated(_)
                | Leaf::FileOnly
                | Leaf::FolderOnly
        ),
    }
}

fn patch_meta_overrides(
    snap: &Snapshot,
    overlay: &OverlayState,
    compiled: &CompiledDeltaExpr,
    bits: &mut [u64],
) {
    if overlay.meta_overrides.is_empty() {
        return;
    }
    for (&base_id, &ov) in &overlay.meta_overrides {
        let idx = base_id as usize;
        if overlay.is_base_tombstoned(idx) {
            continue;
        }
        let (dir_path, filename) = snap.entry_path_parts(idx);
        let synthetic = DeltaEntry::new(
            snap,
            &dir_path,
            &filename,
            ov.flags,
            ov.size,
            ov.mtime,
            ov.crtime,
            0,
            false,
        );
        let matched = compiled.eval(&synthetic);
        let w = idx >> 6;
        let bit = 1u64 << (idx & 63);
        if matched {
            bits[w] |= bit;
        } else {
            bits[w] &= !bit;
        }
    }
}

fn count_ones_range(bits: &[u64], start: usize, end: usize) -> usize {
    let mut cnt = 0usize;
    for i in start..end {
        if (bits[i >> 6] & (1u64 << (i & 63))) != 0 {
            cnt += 1;
        }
    }
    cnt
}

fn normalize_dir_path(p: &str) -> String {
    let trimmed = p.trim_end_matches('/');
    if trimmed.is_empty() {
        "/".to_string()
    } else if trimmed.starts_with('/') {
        trimmed.to_string()
    } else {
        format!("/{trimmed}")
    }
}

fn join_path(dir: &str, name: &str) -> String {
    if dir == "/" {
        format!("/{name}")
    } else {
        format!("{dir}/{name}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn denied_cache_eperm_ancestor_pruning_backoff_and_budget() {
        let tmp = std::env::temp_dir().join(format!("glint_dc_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let container = tmp.join("Containers/com.example.App/Data");
        let deep = container.join("Library/Caches/WebKit");
        std::fs::create_dir_all(&deep).unwrap();
        let c_str = container.to_string_lossy().into_owned();
        let d_str = deep.to_string_lossy().into_owned();

        let mut cache = DeniedDirCache::default();
        let t0 = Instant::now();
        cache.record_denied(&c_str, &c_str, libc::EPERM, false, t0);

        // Immediately after EPERM: exact path AND deep descendant are suppressed!
        let mut budget = MAX_DENIED_PROBES_PER_BATCH;
        assert!(cache.should_skip(&c_str, &c_str, t0 + Duration::from_secs(1), &mut budget));
        assert!(cache.should_skip(&d_str, &d_str, t0 + Duration::from_secs(1), &mut budget));
        assert_eq!(budget, MAX_DENIED_PROBES_PER_BATCH);

        // Still suppressed at 4m59s (before 5m initial EPERM cooldown)
        assert!(cache.should_skip(&c_str, &c_str, t0 + Duration::from_secs(299), &mut budget));

        // At 5m01s: 1 probe is allowed (budget consumed), and a second denied dir is still held
        let t1 = t0 + Duration::from_secs(301);
        assert!(!cache.should_skip(&c_str, &c_str, t1, &mut budget));
        assert_eq!(budget, 0);

        // Re-recording EPERM doubles cooldown (5m -> 10m -> 20m -> 30m cap)
        cache.record_denied(&c_str, &c_str, libc::EPERM, false, t1);
        let mut b2 = 1;
        assert!(cache.should_skip(&c_str, &c_str, t1 + Duration::from_secs(599), &mut b2));
        let t2 = t1 + Duration::from_secs(601);
        assert!(!cache.should_skip(&c_str, &c_str, t2, &mut b2));

        // Deleting the directory invalidates once stat check interval elapses
        std::fs::remove_dir_all(&container).unwrap();
        let mut b3 = 1;
        assert!(!cache.should_skip(
            &c_str,
            &c_str,
            t2 + EPERM_STAT_CHECK_INTERVAL + Duration::from_secs(1),
            &mut b3
        ));
        assert!(!cache.entries.contains_key(&c_str));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn lazy_tombstones_and_idle_cache_trim() {
        let tmp = std::fs::canonicalize(std::env::temp_dir())
            .unwrap()
            .join(format!("glint_lazy_tomb_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("sub")).unwrap();
        std::fs::write(tmp.join("alpha.txt"), b"hello").unwrap();
        std::fs::write(tmp.join("sub/beta.txt"), b"world").unwrap();

        let walk = scan_root(tmp.as_os_str().as_encoded_bytes(), 2).unwrap();
        let bytes = crate::snapshot::build_snapshot_bytes(&walk, SnapshotBuildMeta::default());
        let snap = Arc::new(Snapshot::from_bytes(bytes).unwrap());
        let live = LiveIndex::new_for_root(snap, tmp.to_str().unwrap());

        // Clean overlay starts with 0-byte lazy tombstone bitset!
        assert!(live.view().overlay.effective_tombstones.is_empty());

        // Search populates TermCache and returns both files cleanly
        let h1 = live
            .search("txt", QueryOptions::default(), SortSpec::default())
            .unwrap();
        assert_eq!(live.count(h1), 2);
        live.close(h1);

        // Trimming idle caches keeps results 100% intact on subsequent searches
        live.trim_idle_caches();
        let h2 = live
            .search("beta", QueryOptions::default(), SortSpec::default())
            .unwrap();
        assert_eq!(live.count(h2), 1);
        live.close(h2);

        // Deleting a file lazily allocates effective_tombstones and hides it from search
        std::fs::remove_file(tmp.join("alpha.txt")).unwrap();
        let rep = live.reconcile_dir_from_disk(tmp.to_str().unwrap()).unwrap();
        assert_eq!(rep.removed, 1);
        assert!(!live.view().overlay.effective_tombstones.is_empty());
        assert_eq!(live.view().overlay.tombstoned_count, 1);

        let h3 = live
            .search("txt", QueryOptions::default(), SortSpec::default())
            .unwrap();
        assert_eq!(live.count(h3), 1);
        assert_eq!(live.all_paths(h3), vec!["/sub/beta.txt".to_string()]);
        live.close(h3);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
