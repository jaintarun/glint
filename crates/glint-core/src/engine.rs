//! High-performance Everything-compatible search engine over `GLT1` snapshots.
//!
//! Architecture (Council Gate 1 converged):
//! - Opaque `SearchHandle` API pinning its originating `Arc<Snapshot>` with per-handle locks
//!   (no global lock held during sorting or paging) and cooperative cancellation tokens.
//! - Name dictionary matching:
//!   - `O(log U)` binary search on sorted folded dictionary for `/prefix` & `/exact/`
//!   - Zero-verify bit-plane copy for single ASCII char queries (`e`)
//!   - 64-plane bit-sliced intersection (rarest plane first) + adaptive SIMD `memmem` fallback
//!   - Byte-budgeted incremental `TermCache` (64 MiB cap; narrowing gated at `prev_hits <= 32,768`)
//!   - NFC-preserving-case for `case:` queries (so APFS NFD `Cafe\u{0301}` matches NFC `Café`)
//! - Leaf-Bitmap Algebra + Direct CSR-to-Bitset Executor:
//!   - Selective positive literals scatter CSR postings + `fill_bit_range` directory subtrees directly
//!     into a 1.7 MiB entry bitset (zero 1.58M dir scan! `Library` ~0.5 ms, `scan` ~0.3 ms)
//!   - Two-segment concrete slash chains (`Contents/Resources`) drive from terminal-segment CSR postings
//!     + parent check + subtree range-fill (~0.8 ms vs 21 ms!)
//!   - Broad terms & complex `**` chains use single-leaf DFS / bit-parallel Shift-And NFA
//!   - Arbitrary Boolean ASTs (`AND`, `OR`, `NOT`, 1..256 leaves) combine word-wise in parallel (~0.04 ms)
//! - Packed-Key Parallel Top-K Sorting:
//!   - `Size` / `Mtime` / `Crtime` select top-K (`>= 4096`) in parallel chunks (~2–4 ms on 3.5M hits!)
//!     with exact tie-breaking; full sort only runs if scrolling past the cached prefix.

use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};

use memchr::memmem;
use rayon::prelude::*;
use regex::{Regex, RegexBuilder};
use rustc_hash::FxHashMap;

use crate::fold::{
    fold_bytes, fold_with_span_map, nfc_preserve_case, nfc_with_span_map, utf8_byte_to_utf16_offset,
};
use crate::parser::{Expr, Leaf, PathSegment, QueryError, QueryOptions, RangeFilter, parse_query};
use crate::platform::set_user_interactive_qos;
use crate::snapshot::{
    EXT_LONG_FALLBACK, MAX_INTERNED_EXT_LEN, Snapshot, char_plane, extract_ext,
    is_exact_single_char_plane, required_planes,
};
use crate::walk::{FLAG_ATTRS_UNKNOWN, FLAG_DATALESS, FLAG_HIDDEN, FLAG_SIZE_VALID, KIND_DIR, KIND_FILE};

const TERM_CACHE_NARROW_MAX: usize = 32_768;
const TERM_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024; // 64 MiB hard cap (safe at 30M+ names)
const CSR_DIRECT_POSTINGS_CAP: usize = 500_000;
const DENSE_RESULT_THRESHOLD: usize = 65_536;
const TOP_K_INITIAL_PREFIX: usize = 4_096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SearchHandle(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SortKey {
    Path,
    Name,
    Size,
    Mtime,
    Crtime,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SortDir {
    Asc,
    Desc,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SortSpec {
    pub key: SortKey,
    pub dir: SortDir,
}

impl Default for SortSpec {
    fn default() -> Self {
        Self {
            key: SortKey::Path,
            dir: SortDir::Asc,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HighlightSpan {
    pub start_utf16: u32,
    pub end_utf16: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResultRow {
    pub entry_id: u32,
    pub filename: String,
    pub dir_path: String,
    pub is_dir: bool,
    pub is_hidden: bool,
    pub is_dataless: bool,
    pub size: u64,
    pub mtime: i64,
    pub crtime: i64,
    pub filename_highlights: Vec<HighlightSpan>,
    pub dir_path_highlights: Vec<HighlightSpan>,
}

// --- Name Match Set & Byte-Budgeted Incremental Term Cache ---

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum NameMatchKind {
    Substr,
    Prefix,
    Suffix,
    Exact,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct TermCacheKey {
    folded_needle: Vec<u8>,
    /// NFC case-preserving needle when `case:` is active.
    nfc_raw_needle: Option<Vec<u8>>,
    kind: NameMatchKind,
    generation: u64,
}

#[derive(Clone)]
pub(crate) enum NameSet {
    Empty,
    All(usize),
    Range(Range<usize>),
    /// Small set (<= 16 ids): linear scan, zero bitset allocation.
    Sparse(Vec<u32>),
    /// Medium set (17..=32,768 ids): `ids` gives O(count) CSR/narrowing, `bits` gives O(1) `contains`.
    Hybrid { ids: Vec<u32>, bits: Vec<u64> },
    Bitset { bits: Vec<u64>, count: usize },
}

impl NameSet {
    #[inline]
    pub(crate) fn count(&self) -> usize {
        match self {
            NameSet::Empty => 0,
            NameSet::All(n) => *n,
            NameSet::Range(r) => r.len(),
            NameSet::Sparse(v) => v.len(),
            NameSet::Hybrid { ids, .. } => ids.len(),
            NameSet::Bitset { count, .. } => *count,
        }
    }

    #[inline]
    pub(crate) fn approx_bytes(&self) -> usize {
        match self {
            NameSet::Empty | NameSet::All(_) | NameSet::Range(_) => 64,
            NameSet::Sparse(v) => 64 + v.len() * 4,
            NameSet::Hybrid { ids, bits } => 64 + ids.len() * 4 + bits.len() * 8,
            NameSet::Bitset { bits, .. } => 64 + bits.len() * 8,
        }
    }

    #[inline]
    pub(crate) fn contains(&self, nid: usize) -> bool {
        match self {
            NameSet::Empty => false,
            NameSet::All(n) => nid < *n,
            NameSet::Range(r) => r.contains(&nid),
            NameSet::Sparse(v) => {
                let target = nid as u32;
                if v.len() <= 16 {
                    v.contains(&target)
                } else {
                    v.binary_search(&target).is_ok()
                }
            }
            NameSet::Hybrid { bits, .. } | NameSet::Bitset { bits, .. } => {
                let w = nid >> 6;
                w < bits.len() && (bits[w] & (1u64 << (nid & 63))) != 0
            }
        }
    }

    fn for_each_id(&self, mut f: impl FnMut(u32)) {
        match self {
            NameSet::Empty => {}
            NameSet::All(n) => {
                for i in 0..*n as u32 {
                    f(i);
                }
            }
            NameSet::Range(r) => {
                for i in r.clone() {
                    f(i as u32);
                }
            }
            NameSet::Sparse(v) | NameSet::Hybrid { ids: v, .. } => {
                for &id in v {
                    f(id);
                }
            }
            NameSet::Bitset { bits, .. } => {
                for (w, &word) in bits.iter().enumerate() {
                    let mut rem = word;
                    while rem != 0 {
                        let tz = rem.trailing_zeros() as usize;
                        rem &= rem - 1;
                        f(((w << 6) + tz) as u32);
                    }
                }
            }
        }
    }
}

#[derive(Default)]
struct TermCache {
    map: FxHashMap<TermCacheKey, (Arc<NameSet>, usize)>,
    order: VecDeque<TermCacheKey>,
    total_bytes: usize,
}

impl TermCache {
    fn get(&self, key: &TermCacheKey) -> Option<Arc<NameSet>> {
        self.map.get(key).map(|(ns, _)| Arc::clone(ns))
    }

    fn find_narrowable(&self, key: &TermCacheKey) -> Option<Arc<NameSet>> {
        if key.kind != NameMatchKind::Substr && key.kind != NameMatchKind::Prefix {
            return None;
        }
        if key.nfc_raw_needle.is_some() || key.folded_needle.len() < 2 {
            return None;
        }
        let mut best: Option<Arc<NameSet>> = None;
        for cut in (1..key.folded_needle.len()).rev() {
            let probe = TermCacheKey {
                folded_needle: key.folded_needle[..cut].to_vec(),
                nfc_raw_needle: None,
                kind: key.kind,
                generation: key.generation,
            };
            if let Some((ns, _)) = self.map.get(&probe) {
                let c = ns.count();
                if c <= TERM_CACHE_NARROW_MAX {
                    if best.as_ref().is_none_or(|b| c < b.count()) {
                        best = Some(Arc::clone(ns));
                    }
                    break;
                }
            }
        }
        best
    }

    fn clear(&mut self) {
        self.map.clear();
        self.map.shrink_to_fit();
        self.order.clear();
        self.order.shrink_to_fit();
        self.total_bytes = 0;
    }

    fn insert(&mut self, key: TermCacheKey, val: Arc<NameSet>) {
        if self.map.contains_key(&key) {
            return;
        }
        let bytes = val.approx_bytes() + key.folded_needle.len() + 64;
        if bytes > TERM_CACHE_MAX_BYTES {
            return;
        }
        while self.total_bytes + bytes > TERM_CACHE_MAX_BYTES {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some((_, b)) = self.map.remove(&oldest) {
                self.total_bytes = self.total_bytes.saturating_sub(b);
            }
        }
        self.total_bytes += bytes;
        self.order.push_back(key.clone());
        self.map.insert(key, (val, bytes));
    }
}

// --- Dense Entry Bitset with Popcount Rank Block Summary ---

pub(crate) struct DenseBitset {
    bits: Vec<u64>,
    block_prefix: Vec<u32>,
    total: usize,
    num_entries: usize,
}

impl DenseBitset {
    pub(crate) fn from_words(mut bits: Vec<u64>, num_entries: usize) -> Self {
        // Mask trailing unused bits above `num_entries` so popcounts & NOTs are always exact.
        mask_tail_bits(&mut bits, num_entries);
        let num_blocks = bits.len().div_ceil(64);
        let mut block_prefix = Vec::with_capacity(num_blocks + 1);
        let mut acc = 0u32;
        for chunk in bits.chunks(64) {
            block_prefix.push(acc);
            let mut sum = 0u32;
            for &w in chunk {
                sum += w.count_ones();
            }
            acc += sum;
        }
        block_prefix.push(acc);
        Self {
            bits,
            block_prefix,
            total: acc as usize,
            num_entries,
        }
    }

    #[inline]
    pub(crate) fn get(&self, idx: usize) -> bool {
        let w = idx >> 6;
        w < self.bits.len() && (self.bits[w] & (1u64 << (idx & 63))) != 0
    }

    pub(crate) fn total(&self) -> usize {
        self.total
    }

    pub(crate) fn page_asc(&self, offset: usize, limit: usize) -> Vec<u32> {
        if offset >= self.total || limit == 0 {
            return Vec::new();
        }
        let take = limit.min(self.total - offset);
        let mut out = Vec::with_capacity(take);
        let block = self
            .block_prefix
            .partition_point(|&c| (c as usize) <= offset)
            .saturating_sub(1);
        let mut skip = offset - self.block_prefix[block] as usize;
        let start_w = block * 64;

        for (w_off, &word) in self.bits[start_w..].iter().enumerate() {
            let ones = word.count_ones() as usize;
            if skip >= ones {
                skip -= ones;
                continue;
            }
            let mut rem = word;
            while skip > 0 {
                rem &= rem - 1;
                skip -= 1;
            }
            let base = (start_w + w_off) << 6;
            while rem != 0 && out.len() < take {
                let tz = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let idx = base + tz;
                if idx < self.num_entries {
                    out.push(idx as u32);
                }
            }
            if out.len() >= take {
                break;
            }
        }
        out
    }

    pub(crate) fn page_desc(&self, offset: usize, limit: usize) -> Vec<u32> {
        if offset >= self.total || limit == 0 {
            return Vec::new();
        }
        let end_rank = self.total - offset;
        let start_rank = end_rank.saturating_sub(limit);
        let mut page = self.page_asc(start_rank, end_rank - start_rank);
        page.reverse();
        page
    }
}

/// Logical bitmask result during AST leaf-bitmap algebra.
pub(crate) enum EntryMask {
    Empty,
    All,
    Bits(Vec<u64>),
}

enum ResultStore {
    Sparse(Vec<u32>),
    Dense(DenseBitset),
}

impl ResultStore {
    #[inline]
    fn total(&self) -> usize {
        match self {
            ResultStore::Sparse(v) => v.len(),
            ResultStore::Dense(d) => d.total,
        }
    }
}

struct SortedPrefix {
    /// Sorted entry IDs for ranks `0..ids.len()`.
    ids: Vec<u32>,
    /// True if `ids.len() == total` (complete sort), false if partial top-K prefix.
    complete: bool,
}

struct StoredSearch {
    snapshot: Arc<Snapshot>,
    store: ResultStore,
    sort: SortSpec,
    sorted_prefix: Option<SortedPrefix>,
    highlight_terms: Vec<HighlightNeedle>,
}

#[derive(Clone, Debug)]
pub struct HighlightNeedle {
    folded: String,
    case_sensitive: bool,
    nfc_raw: String,
}

// --- Bit-Parallel Shift-And Slash-Chain NFA ---

struct ChainNfa {
    seg_sets: Vec<Arc<NameSet>>,
    sticky_after_mask: u64,
    trailing_globstar: bool,
    match_path: bool,
    accept_bit: u64,
}

impl ChainNfa {
    #[inline]
    fn is_two_segment_concrete(&self) -> bool {
        self.seg_sets.len() == 2 && self.sticky_after_mask == 0 && !self.trailing_globstar
    }

    #[inline]
    fn step(&self, prev_state: u64, name_id: usize) -> (u64, bool) {
        if self.seg_sets.is_empty() {
            return (1, true);
        }
        let already_accepted = self.match_path && (prev_state & self.accept_bit) != 0;

        let mut match_mask = 0u64;
        for (j, ns) in self.seg_sets.iter().enumerate() {
            if ns.contains(name_id) {
                match_mask |= 1u64 << j;
            }
        }

        let shifted = (prev_state << 1) | 1;
        let mut next = (shifted & match_mask) | (prev_state & self.sticky_after_mask);

        let accepted = if self.trailing_globstar {
            (prev_state & self.accept_bit) != 0
        } else {
            already_accepted || (next & self.accept_bit) != 0
        };

        if self.match_path && accepted {
            next |= self.accept_bit;
        } else if self.trailing_globstar && (prev_state & self.accept_bit) != 0 {
            next |= self.accept_bit;
        }

        (next, accepted)
    }
}

enum CompiledLeaf {
    SingleName {
        names: Arc<NameSet>,
        match_path: bool,
    },
    SlashChain(ChainNfa),
    WildcardBasename(Arc<NameSet>),
    RegexBasename(Arc<NameSet>),
    RegexFullPath(Regex),
    FileOnly,
    FolderOnly,
    ExtNames(Arc<NameSet>),
    Size(RangeFilter<u64>),
    DateModified(RangeFilter<i64>),
    DateCreated(RangeFilter<i64>),
    InFolder(Option<(u32, u32)>),
    Parent(Option<(u32, u32)>),
}

// --- Main Search Engine ---

pub struct SearchEngine {
    snapshot: Arc<Snapshot>,
    pool: rayon::ThreadPool,
    term_cache: Mutex<TermCache>,
    next_handle: AtomicU64,
    /// Per-handle `Arc<Mutex<StoredSearch>>` so sorting/paging NEVER blocks other handles or searches!
    handles: Mutex<HashMap<SearchHandle, Arc<Mutex<StoredSearch>>>>,
}

impl SearchEngine {
    pub fn new(snapshot: Arc<Snapshot>) -> Self {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 4))
            .unwrap_or(4);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .start_handler(|_| {
                let _ = set_user_interactive_qos();
            })
            .build()
            .expect("build search worker pool");

        Self {
            snapshot,
            pool,
            term_cache: Mutex::new(TermCache::default()),
            next_handle: AtomicU64::new(1),
            handles: Mutex::new(HashMap::new()),
        }
    }

    /// Drop cached name-match sets (up to 64 MiB) to minimize idle memory footprint.
    pub fn clear_term_cache(&self) {
        self.term_cache.lock().unwrap().clear();
    }

    pub fn snapshot(&self) -> &Snapshot {
        &self.snapshot
    }

    /// Execute a query and return an opaque handle owning the result set in Rust.
    pub fn search(
        &self,
        query: &str,
        opts: QueryOptions,
        sort: SortSpec,
    ) -> Result<SearchHandle, QueryError> {
        self.search_internal(query, opts, sort, false, None)
    }

    /// Execute a query with a cooperative cancellation flag (for live type-ahead UI).
    pub fn search_cancellable(
        &self,
        query: &str,
        opts: QueryOptions,
        sort: SortSpec,
        cancel: Arc<AtomicBool>,
    ) -> Result<SearchHandle, QueryError> {
        self.search_internal(query, opts, sort, false, Some(&cancel))
    }

    /// Force tree-sweep evaluation (bypassing CSR shortcuts) for differential testing.
    #[doc(hidden)]
    pub fn search_force_sweep(
        &self,
        query: &str,
        opts: QueryOptions,
        sort: SortSpec,
    ) -> Result<SearchHandle, QueryError> {
        self.search_internal(query, opts, sort, true, None)
    }

    fn search_internal(
        &self,
        query: &str,
        opts: QueryOptions,
        sort: SortSpec,
        force_sweep: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<SearchHandle, QueryError> {
        let expr = parse_query(query, opts)?;
        let highlight_terms = extract_highlight_needles(&expr);
        let snap = Arc::clone(&self.snapshot);

        let store = self.eval_expr_to_store(&snap, &expr, force_sweep, cancel)?;

        let mut stored = StoredSearch {
            snapshot: snap,
            store,
            sort,
            sorted_prefix: None,
            highlight_terms,
        };
        if sort.key != SortKey::Path {
            self.ensure_sort_prefix(&mut stored, TOP_K_INITIAL_PREFIX);
        }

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
        let s = cell.lock().unwrap();
        s.store.total()
    }

    pub fn sort(&self, handle: SearchHandle, sort: SortSpec) {
        let Some(cell) = self.get_handle(handle) else {
            return;
        };
        let mut stored = cell.lock().unwrap();
        if stored.sort == sort {
            return;
        }
        stored.sort = sort;
        stored.sorted_prefix = None;
        if sort.key != SortKey::Path {
            self.ensure_sort_prefix(&mut stored, TOP_K_INITIAL_PREFIX);
        }
    }

    pub fn close(&self, handle: SearchHandle) {
        self.handles.lock().unwrap().remove(&handle);
    }

    /// Materialize ONLY the requested viewport slice `[offset..offset+limit]` with paths & UTF-16 highlights.
    pub fn rows(&self, handle: SearchHandle, offset: usize, limit: usize) -> Vec<ResultRow> {
        if limit == 0 {
            return Vec::new();
        }
        let Some(cell) = self.get_handle(handle) else {
            return Vec::new();
        };
        let (snap, ids, needles) = {
            let mut stored = cell.lock().unwrap();
            let need = offset.saturating_add(limit);
            if stored.sort.key != SortKey::Path {
                self.ensure_sort_prefix(&mut stored, need);
            }
            let ids = self.page_entry_ids(&stored, offset, limit);
            (Arc::clone(&stored.snapshot), ids, stored.highlight_terms.clone())
        };

        let flags = snap.entry_flags();
        ids.into_iter()
            .map(|entry_id| {
                let idx = entry_id as usize;
                let (dir_path, filename) = snap.entry_path_parts(idx);
                let fl = flags[idx];
                let filename_highlights = compute_highlights(&filename, &needles);
                let dir_path_highlights = compute_highlights(&dir_path, &needles);
                ResultRow {
                    entry_id,
                    filename,
                    dir_path,
                    is_dir: (fl & 0b11) == KIND_DIR,
                    is_hidden: (fl & FLAG_HIDDEN) != 0,
                    is_dataless: (fl & FLAG_DATALESS) != 0,
                    size: snap.entry_size(idx),
                    mtime: snap.entry_mtime(idx),
                    crtime: snap.entry_crtime(idx),
                    filename_highlights,
                    dir_path_highlights,
                }
            })
            .collect()
    }

    /// Return all matching entry IDs in active sort order (for differential oracle & CLI export).
    pub fn all_entry_ids(&self, handle: SearchHandle) -> Vec<u32> {
        let Some(cell) = self.get_handle(handle) else {
            return Vec::new();
        };
        let mut stored = cell.lock().unwrap();
        let total = stored.store.total();
        if stored.sort.key != SortKey::Path {
            self.ensure_sort_prefix(&mut stored, total);
        }
        self.page_entry_ids(&stored, 0, total)
    }

    fn get_handle(&self, handle: SearchHandle) -> Option<Arc<Mutex<StoredSearch>>> {
        self.handles.lock().unwrap().get(&handle).cloned()
    }

    fn page_entry_ids(&self, s: &StoredSearch, offset: usize, limit: usize) -> Vec<u32> {
        if limit == 0 {
            return Vec::new();
        }
        if let Some(pref) = &s.sorted_prefix {
            if offset >= pref.ids.len() {
                return Vec::new();
            }
            let end = offset.saturating_add(limit).min(pref.ids.len());
            return pref.ids[offset..end].to_vec();
        }
        match (&s.store, s.sort) {
            (ResultStore::Sparse(v), SortSpec { key: SortKey::Path, dir: SortDir::Asc }) => {
                if offset >= v.len() {
                    return Vec::new();
                }
                let end = offset.saturating_add(limit).min(v.len());
                v[offset..end].to_vec()
            }
            (ResultStore::Sparse(v), SortSpec { key: SortKey::Path, dir: SortDir::Desc }) => {
                if offset >= v.len() {
                    return Vec::new();
                }
                let end = v.len() - offset;
                let start = end.saturating_sub(limit);
                let mut page = v[start..end].to_vec();
                page.reverse();
                page
            }
            (ResultStore::Dense(d), SortSpec { key: SortKey::Path, dir: SortDir::Asc }) => {
                d.page_asc(offset, limit)
            }
            (ResultStore::Dense(d), SortSpec { key: SortKey::Path, dir: SortDir::Desc }) => {
                d.page_desc(offset, limit)
            }
            (ResultStore::Dense(d), SortSpec { key: SortKey::Name, dir }) => {
                self.page_name_from_postings(&s.snapshot, d, dir, offset, limit)
            }
            _ => Vec::new(),
        }
    }

    pub(crate) fn page_name_from_postings(
        &self,
        snap: &Snapshot,
        d: &DenseBitset,
        dir: SortDir,
        offset: usize,
        limit: usize,
    ) -> Vec<u32> {
        if offset >= d.total || limit == 0 {
            return Vec::new();
        }
        let postings = snap.postings();
        let take = limit.min(d.total - offset);
        let mut out = Vec::with_capacity(take);
        let mut skipped = 0usize;
        match dir {
            SortDir::Asc => {
                for &e in postings {
                    if d.get(e as usize) {
                        if skipped < offset {
                            skipped += 1;
                        } else {
                            out.push(e);
                            if out.len() >= take {
                                break;
                            }
                        }
                    }
                }
            }
            SortDir::Desc => {
                for &e in postings.iter().rev() {
                    if d.get(e as usize) {
                        if skipped < offset {
                            skipped += 1;
                        } else {
                            out.push(e);
                            if out.len() >= take {
                                break;
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Ensure at least `need` sorted entry IDs are cached for non-Path sorts.
    /// Uses packed-key parallel Top-K selection for huge dense sets (~2–4 ms on 3.5M hits!),
    /// falling back to a full packed-key parallel sort only when `need` approaches `total`.
    fn ensure_sort_prefix(&self, stored: &mut StoredSearch, need: usize) {
        let sort = stored.sort;
        if sort.key == SortKey::Path {
            stored.sorted_prefix = None;
            return;
        }
        // Dense + Name streams directly from CSR postings on demand (0 allocation!)
        if matches!(stored.store, ResultStore::Dense(_)) && sort.key == SortKey::Name {
            stored.sorted_prefix = None;
            return;
        }
        let total = stored.store.total();
        if total == 0 {
            stored.sorted_prefix = Some(SortedPrefix {
                ids: Vec::new(),
                complete: true,
            });
            return;
        }
        let clamped_need = need.min(total);
        if let Some(pref) = &stored.sorted_prefix {
            if pref.complete || pref.ids.len() >= clamped_need {
                return;
            }
        }

        let snap = &stored.snapshot;

        // Geometric growth (`next_power_of_two`) avoids re-selecting on every page past 4096!
        let k = clamped_need
            .next_power_of_two()
            .max(TOP_K_INITIAL_PREFIX)
            .min(total);
        let use_top_k = total > 65_536 && k * 8 < total;

        if use_top_k {
            if let ResultStore::Dense(d) = &stored.store {
                let ids = self.parallel_top_k_dense(snap, d, sort, k, None);
                stored.sorted_prefix = Some(SortedPrefix {
                    complete: ids.len() >= total,
                    ids,
                });
                return;
            }
        }

        // Full packed-key parallel sort (key stored adjacent to id -> 0 random lookups in comparator!)
        let ids = self.full_packed_sort(snap, &stored.store, sort);
        stored.sorted_prefix = Some(SortedPrefix {
            ids,
            complete: true,
        });
    }

    pub(crate) fn parallel_top_k_dense(
        &self,
        snap: &Snapshot,
        d: &DenseBitset,
        sort: SortSpec,
        k: usize,
        meta_overrides: Option<&FxHashMap<u32, crate::overlay::EntryMetaOverride>>,
    ) -> Vec<u32> {
        let num_entries = snap.num_entries();
        let words = &d.bits;
        let chunk_w = (words.len() / 24).max(512);
        let desc = sort.dir == SortDir::Desc;
        let has_ov = meta_overrides.is_some_and(|m| !m.is_empty());

        let cmp_key = |a: &(i128, u32), b: &(i128, u32)| -> std::cmp::Ordering {
            let ord = a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1));
            if desc { ord.reverse() } else { ord }
        };

        let mut merged: Vec<(i128, u32)> = self.pool.install(|| {
            words
                .par_chunks(chunk_w)
                .enumerate()
                .map(|(ci, ch)| {
                    let base_w = ci * chunk_w;
                    let mut buf: Vec<(i128, u32)> = Vec::with_capacity((k * 2).min(16_384));
                    let flush_cap = (k * 2).max(2048);

                    for (lw, &word) in ch.iter().enumerate() {
                        let mut rem = word;
                        if rem == 0 {
                            continue;
                        }
                        let base_e = (base_w + lw) << 6;
                        while rem != 0 {
                            let tz = rem.trailing_zeros() as usize;
                            rem &= rem - 1;
                            let idx = base_e + tz;
                            if idx >= num_entries {
                                break;
                            }
                            let key = if has_ov {
                                if let Some(ov) = meta_overrides.unwrap().get(&(idx as u32)) {
                                    match sort.key {
                                        SortKey::Size => ov.size as i128,
                                        SortKey::Mtime => ov.mtime as i128,
                                        SortKey::Crtime => ov.crtime as i128,
                                        _ => sort_key_i128(snap, sort.key, idx),
                                    }
                                } else {
                                    sort_key_i128(snap, sort.key, idx)
                                }
                            } else {
                                sort_key_i128(snap, sort.key, idx)
                            };
                            buf.push((key, idx as u32));
                            if buf.len() >= flush_cap {
                                buf.select_nth_unstable_by(k, cmp_key);
                                buf.truncate(k);
                            }
                        }
                    }
                    if buf.len() > k {
                        buf.select_nth_unstable_by(k, cmp_key);
                        buf.truncate(k);
                    }
                    buf
                })
                .reduce(Vec::new, |mut a, mut b| {
                    a.append(&mut b);
                    if a.len() > k * 2 {
                        a.select_nth_unstable_by(k, cmp_key);
                        a.truncate(k);
                    }
                    a
                })
        });

        if merged.len() > k {
            merged.select_nth_unstable_by(k, cmp_key);
            merged.truncate(k);
        }
        merged.sort_unstable_by(cmp_key);
        merged.into_iter().map(|(_, id)| id).collect()
    }

    pub(crate) fn full_packed_sort_ids(
        &self,
        snap: &Snapshot,
        raw_ids: Vec<u32>,
        sort: SortSpec,
        meta_overrides: Option<&FxHashMap<u32, crate::overlay::EntryMetaOverride>>,
    ) -> Vec<u32> {
        let desc = sort.dir == SortDir::Desc;
        let has_ov = meta_overrides.is_some_and(|m| !m.is_empty());
        let mut keyed: Vec<(i128, u32)> = self.pool.install(|| {
            raw_ids
                .into_par_iter()
                .map(|id| {
                    let idx = id as usize;
                    let key = if has_ov {
                        if let Some(ov) = meta_overrides.unwrap().get(&id) {
                            match sort.key {
                                SortKey::Size => ov.size as i128,
                                SortKey::Mtime => ov.mtime as i128,
                                SortKey::Crtime => ov.crtime as i128,
                                _ => sort_key_i128(snap, sort.key, idx),
                            }
                        } else {
                            sort_key_i128(snap, sort.key, idx)
                        }
                    } else {
                        sort_key_i128(snap, sort.key, idx)
                    };
                    (key, id)
                })
                .collect()
        });
        self.pool.install(|| {
            keyed.par_sort_unstable_by(|a, b| {
                let ord = a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1));
                if desc { ord.reverse() } else { ord }
            });
        });
        keyed.into_iter().map(|(_, id)| id).collect()
    }

    fn full_packed_sort(&self, snap: &Snapshot, store: &ResultStore, sort: SortSpec) -> Vec<u32> {
        let raw_ids: Vec<u32> = match store {
            ResultStore::Sparse(v) => v.clone(),
            ResultStore::Dense(d) => d.page_asc(0, d.total),
        };
        self.full_packed_sort_ids(snap, raw_ids, sort, None)
    }

    // --- Leaf-Bitmap Algebra Executor ---

    fn eval_expr_to_store(
        &self,
        snap: &Snapshot,
        expr: &Expr,
        force_sweep: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<ResultStore, QueryError> {
        let num_entries = snap.num_entries();
        if num_entries == 0 {
            return Ok(ResultStore::Sparse(Vec::new()));
        }

        let mask = self.eval_expr_mask(snap, expr, force_sweep, cancel)?;
        match mask {
            EntryMask::Empty => Ok(ResultStore::Sparse(Vec::new())),
            EntryMask::All => {
                let mut bits = vec![!0u64; num_entries.div_ceil(64)];
                mask_tail_bits(&mut bits, num_entries);
                Ok(ResultStore::Dense(DenseBitset::from_words(bits, num_entries)))
            }
            EntryMask::Bits(bits) => {
                let dense = DenseBitset::from_words(bits, num_entries);
                if dense.total <= DENSE_RESULT_THRESHOLD {
                    Ok(ResultStore::Sparse(dense.page_asc(0, dense.total)))
                } else {
                    Ok(ResultStore::Dense(dense))
                }
            }
        }
    }

    pub(crate) fn eval_expr_mask(
        &self,
        snap: &Snapshot,
        expr: &Expr,
        force_sweep: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<EntryMask, QueryError> {
        if cancel.is_some_and(|c| c.load(AtomicOrdering::Relaxed)) {
            return Err(QueryError::new("search cancelled"));
        }
        let num_entries = snap.num_entries();
        let entry_words = num_entries.div_ceil(64);

        match expr {
            Expr::Empty => Ok(EntryMask::All),
            Expr::Never => Ok(EntryMask::Empty),
            Expr::Leaf(leaf) => {
                let compiled = self.compile_leaf(snap, leaf)?;
                Ok(self.eval_leaf_mask(snap, &compiled, force_sweep, cancel)?)
            }
            Expr::Not(inner) => {
                let sub = self.eval_expr_mask(snap, inner, force_sweep, cancel)?;
                Ok(match sub {
                    EntryMask::Empty => EntryMask::All,
                    EntryMask::All => EntryMask::Empty,
                    EntryMask::Bits(mut bits) => {
                        self.pool.install(|| {
                            bits.par_chunks_mut(4096).for_each(|ch| {
                                for w in ch {
                                    *w = !*w;
                                }
                            });
                        });
                        mask_tail_bits(&mut bits, num_entries);
                        EntryMask::Bits(bits)
                    }
                })
            }
            Expr::And(parts) => {
                let mut acc: Option<Vec<u64>> = None;
                for p in parts {
                    let m = self.eval_expr_mask(snap, p, force_sweep, cancel)?;
                    match m {
                        EntryMask::Empty => return Ok(EntryMask::Empty),
                        EntryMask::All => {}
                        EntryMask::Bits(rhs) => match &mut acc {
                            None => acc = Some(rhs),
                            Some(lhs) => {
                                let any_left: bool = self.pool.install(|| {
                                    lhs.par_chunks_mut(4096)
                                        .zip(rhs.par_chunks(4096))
                                        .map(|(lc, rc)| {
                                            let mut nz = 0u64;
                                            for (a, &b) in lc.iter_mut().zip(rc.iter()) {
                                                *a &= b;
                                                nz |= *a;
                                            }
                                            nz != 0
                                        })
                                        .reduce(|| false, |a, b| a | b)
                                });
                                if !any_left {
                                    return Ok(EntryMask::Empty);
                                }
                            }
                        },
                    }
                }
                Ok(match acc {
                    None => EntryMask::All,
                    Some(bits) => EntryMask::Bits(bits),
                })
            }
            Expr::Or(parts) => {
                let mut acc: Option<Vec<u64>> = None;
                for p in parts {
                    let m = self.eval_expr_mask(snap, p, force_sweep, cancel)?;
                    match m {
                        EntryMask::All => return Ok(EntryMask::All),
                        EntryMask::Empty => {}
                        EntryMask::Bits(rhs) => match &mut acc {
                            None => acc = Some(rhs),
                            Some(lhs) => {
                                self.pool.install(|| {
                                    lhs.par_chunks_mut(4096)
                                        .zip(rhs.par_chunks(4096))
                                        .for_each(|(lc, rc)| {
                                            for (a, &b) in lc.iter_mut().zip(rc.iter()) {
                                                *a |= b;
                                            }
                                        });
                                });
                            }
                        },
                    }
                }
                Ok(match acc {
                    None => {
                        let _ = entry_words;
                        EntryMask::Empty
                    }
                    Some(bits) => EntryMask::Bits(bits),
                })
            }
        }
    }

    fn eval_leaf_mask(
        &self,
        snap: &Snapshot,
        leaf: &CompiledLeaf,
        force_sweep: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<EntryMask, QueryError> {
        if cancel.is_some_and(|c| c.load(AtomicOrdering::Relaxed)) {
            return Err(QueryError::new("search cancelled"));
        }
        let num_entries = snap.num_entries();
        let entry_words = num_entries.div_ceil(64);

        match leaf {
            CompiledLeaf::SingleName { names, match_path } => {
                match names.as_ref() {
                    NameSet::Empty => return Ok(EntryMask::Empty),
                    NameSet::All(_) => return Ok(EntryMask::All),
                    _ => {}
                }
                if !force_sweep {
                    if let Some(bits) = self.try_csr_single_name_bitset(snap, names, *match_path) {
                        return Ok(EntryMask::Bits(bits));
                    }
                }
                if *match_path {
                    Ok(EntryMask::Bits(self.sweep_single_name_match_path(snap, names)))
                } else {
                    Ok(EntryMask::Bits(self.scan_entry_name_set(snap, names, false)))
                }
            }
            CompiledLeaf::SlashChain(nfa) => {
                if nfa.seg_sets.is_empty() {
                    return Ok(EntryMask::All);
                }
                if nfa.seg_sets.iter().any(|s| matches!(s.as_ref(), NameSet::Empty)) {
                    return Ok(EntryMask::Empty);
                }
                // Gate 1 Breakthrough: 2-segment concrete chains (`Contents/Resources`) drive from
                // terminal-segment CSR postings + immediate parent check + subtree range-fill!
                if !force_sweep && nfa.is_two_segment_concrete() {
                    if let Some(bits) = self.try_csr_two_seg_chain(snap, nfa) {
                        return Ok(EntryMask::Bits(bits));
                    }
                }
                Ok(EntryMask::Bits(self.sweep_slash_chain_nfa(snap, nfa)))
            }
            CompiledLeaf::WildcardBasename(names) | CompiledLeaf::RegexBasename(names) => {
                match names.as_ref() {
                    NameSet::Empty => Ok(EntryMask::Empty),
                    NameSet::All(_) => Ok(EntryMask::All),
                    _ => {
                        if !force_sweep {
                            if let Some(bits) = self.try_csr_single_name_bitset(snap, names, false) {
                                return Ok(EntryMask::Bits(bits));
                            }
                        }
                        Ok(EntryMask::Bits(self.scan_entry_name_set(snap, names, false)))
                    }
                }
            }
            CompiledLeaf::ExtNames(names) => match names.as_ref() {
                NameSet::Empty => Ok(EntryMask::Empty),
                _ => {
                    if !force_sweep {
                        if let Some(bits) = self.try_csr_ext_bitset(snap, names) {
                            return Ok(EntryMask::Bits(bits));
                        }
                    }
                    Ok(EntryMask::Bits(self.scan_entry_name_set(snap, names, true)))
                }
            },
            CompiledLeaf::InFolder(range) | CompiledLeaf::Parent(range) => match *range {
                None => Ok(EntryMask::Empty),
                Some((s, e)) if s >= e => Ok(EntryMask::Empty),
                Some((s, e)) => {
                    let mut bits = vec![0u64; entry_words];
                    fill_bit_range(&mut bits, s as usize, e as usize);
                    Ok(EntryMask::Bits(bits))
                }
            },
            CompiledLeaf::FileOnly => Ok(EntryMask::Bits(self.parallel_entry_pred(snap, |i| {
                (snap.entry_flags()[i] & 0b11) != KIND_DIR
            }))),
            CompiledLeaf::FolderOnly => Ok(EntryMask::Bits(self.parallel_entry_pred(snap, |i| {
                (snap.entry_flags()[i] & 0b11) == KIND_DIR
            }))),
            CompiledLeaf::Size(r) => Ok(EntryMask::Bits(self.parallel_entry_pred(snap, |i| {
                let fl = snap.entry_flags()[i];
                (fl & 0b11) == KIND_FILE
                    && (fl & FLAG_SIZE_VALID) != 0
                    && (fl & FLAG_ATTRS_UNKNOWN) == 0
                    && r.matches_u64(snap.entry_size(i))
            }))),
            CompiledLeaf::DateModified(r) => Ok(EntryMask::Bits(self.parallel_entry_pred(snap, |i| {
                (snap.entry_flags()[i] & FLAG_ATTRS_UNKNOWN) == 0 && r.matches_i64(snap.entry_mtime(i))
            }))),
            CompiledLeaf::DateCreated(r) => Ok(EntryMask::Bits(self.parallel_entry_pred(snap, |i| {
                (snap.entry_flags()[i] & FLAG_ATTRS_UNKNOWN) == 0 && r.matches_i64(snap.entry_crtime(i))
            }))),
            CompiledLeaf::RegexFullPath(re) => {
                let mut bits = vec![0u64; entry_words];
                let chunk_w = (entry_words / 24).max(256);
                let cancelled = AtomicBool::new(false);
                self.pool.install(|| {
                    bits.par_chunks_mut(chunk_w).enumerate().for_each(|(ci, out_ch)| {
                        let base_w = ci * chunk_w;
                        for (lw, slot) in out_ch.iter_mut().enumerate() {
                            if cancel.is_some_and(|c| c.load(AtomicOrdering::Relaxed)) {
                                cancelled.store(true, AtomicOrdering::Relaxed);
                                return;
                            }
                            let base_e = (base_w + lw) << 6;
                            let lim = (base_e + 64).min(num_entries);
                            let mut acc = 0u64;
                            for i in base_e..lim {
                                let (dir, name) = snap.entry_path_parts(i);
                                let full = if dir == "/" {
                                    format!("/{name}")
                                } else {
                                    format!("{dir}/{name}")
                                };
                                if re.is_match(&full) {
                                    acc |= 1u64 << (i - base_e);
                                }
                            }
                            *slot = acc;
                        }
                    });
                });
                if cancelled.load(AtomicOrdering::Relaxed) {
                    return Err(QueryError::new("search cancelled"));
                }
                Ok(EntryMask::Bits(bits))
            }
        }
    }

    /// Direct CSR-to-bitset scatter + subtree `fill_bit_range` (zero 1.58M dir sweep!).
    /// Returns `None` if direct postings exceed `CSR_DIRECT_POSTINGS_CAP`.
    fn try_csr_single_name_bitset(
        &self,
        snap: &Snapshot,
        names: &NameSet,
        match_path: bool,
    ) -> Option<Vec<u64>> {
        if names.count() > 150_000 {
            return None;
        }
        let po = snap.postings_off();
        let mut total_posts = 0usize;
        let mut aborted = false;
        names.for_each_id(|nid| {
            if aborted {
                return;
            }
            let c = (po[nid as usize + 1] - po[nid as usize]) as usize;
            total_posts += c;
            if total_posts > CSR_DIRECT_POSTINGS_CAP {
                aborted = true;
            }
        });
        if aborted {
            return None;
        }

        let num_entries = snap.num_entries();
        let mut bits = vec![0u64; num_entries.div_ceil(64)];
        let flags = snap.entry_flags();
        let ds = snap.dir_start();
        let de = snap.dir_end();

        names.for_each_id(|nid| {
            for &e in snap.name_postings(nid as usize) {
                let ei = e as usize;
                bits[ei >> 6] |= 1u64 << (ei & 63);
                if match_path && (flags[ei] & 0b11 == KIND_DIR) {
                    if let Some(d) = snap.dir_id_for_entry(e) {
                        fill_bit_range(&mut bits, ds[d as usize] as usize, de[d as usize] as usize);
                    }
                }
            }
        });
        Some(bits)
    }

    fn try_csr_ext_bitset(&self, snap: &Snapshot, names: &NameSet) -> Option<Vec<u64>> {
        if names.count() > 150_000 {
            return None;
        }
        let po = snap.postings_off();
        let mut total_posts = 0usize;
        let mut aborted = false;
        names.for_each_id(|nid| {
            if aborted {
                return;
            }
            total_posts += (po[nid as usize + 1] - po[nid as usize]) as usize;
            if total_posts > CSR_DIRECT_POSTINGS_CAP {
                aborted = true;
            }
        });
        if aborted {
            return None;
        }

        let num_entries = snap.num_entries();
        let mut bits = vec![0u64; num_entries.div_ceil(64)];
        let flags = snap.entry_flags();
        names.for_each_id(|nid| {
            for &e in snap.name_postings(nid as usize) {
                let ei = e as usize;
                if (flags[ei] & 0b11) == KIND_FILE {
                    bits[ei >> 6] |= 1u64 << (ei & 63);
                }
            }
        });
        Some(bits)
    }

    /// Gate 1 Breakthrough: 2-segment concrete slash chain (`Contents/Resources`, `localized/Auto`)
    /// driven from terminal-segment CSR postings + immediate parent check + subtree range-fill!
    fn try_csr_two_seg_chain(&self, snap: &Snapshot, nfa: &ChainNfa) -> Option<Vec<u64>> {
        let seg0 = &nfa.seg_sets[0];
        let seg1 = &nfa.seg_sets[1];
        if seg1.count() > 150_000 {
            return None;
        }
        let po = snap.postings_off();
        let mut total_posts = 0usize;
        let mut aborted = false;
        seg1.for_each_id(|nid| {
            if aborted {
                return;
            }
            total_posts += (po[nid as usize + 1] - po[nid as usize]) as usize;
            if total_posts > CSR_DIRECT_POSTINGS_CAP {
                aborted = true;
            }
        });
        if aborted {
            return None;
        }

        let num_entries = snap.num_entries();
        let mut bits = vec![0u64; num_entries.div_ceil(64)];
        let flags = snap.entry_flags();
        let ds = snap.dir_start();
        let de = snap.dir_end();
        let dn = snap.dir_name_id();

        seg1.for_each_id(|nid| {
            for &e in snap.name_postings(nid as usize) {
                let pdir = snap.parent_dir_of_entry(e as usize) as usize;
                if pdir > 0 && seg0.contains(dn[pdir] as usize) {
                    let ei = e as usize;
                    bits[ei >> 6] |= 1u64 << (ei & 63);
                    if nfa.match_path && (flags[ei] & 0b11 == KIND_DIR) {
                        if let Some(d) = snap.dir_id_for_entry(e) {
                            fill_bit_range(&mut bits, ds[d as usize] as usize, de[d as usize] as usize);
                        }
                    }
                }
            }
        });
        Some(bits)
    }

    /// Single-leaf Match Path DFS sweep for universal terms (`e`, `s`, `users`) + forced sweep testing.
    fn sweep_single_name_match_path(&self, snap: &Snapshot, names: &NameSet) -> Vec<u64> {
        let num_dirs = snap.num_dirs();
        let num_entries = snap.num_entries();
        let entry_words = num_entries.div_ceil(64);
        let mut bits = vec![0u64; entry_words];

        let dir_name_id = snap.dir_name_id();
        let dir_start = snap.dir_start();
        let dir_end = snap.dir_end();
        let dir_sub_end = snap.dir_subtree_dir_end();
        let entry_name_id = snap.entry_name_id();

        let mut dir_filled = vec![false; num_dirs];
        let mut d = 1usize; // root dir 0 has empty name ""
        while d < num_dirs {
            if names.contains(dir_name_id[d] as usize) {
                let jump = dir_sub_end[d] as usize;
                fill_bit_range(&mut bits, dir_start[d] as usize, dir_end[d] as usize);
                for sd in d..jump {
                    dir_filled[sd] = true;
                }
                d = jump;
            } else {
                d += 1;
            }
        }

        let chunk_w = (entry_words / 24).max(512);
        self.pool.install(|| {
            bits.par_chunks_mut(chunk_w).enumerate().for_each(|(ci, out_ch)| {
                let e_start = (ci * chunk_w) << 6;
                let e_end = ((ci * chunk_w + out_ch.len()) << 6).min(num_entries);
                if e_start >= e_end {
                    return;
                }
                let mut cur_d = dir_start
                    .partition_point(|&s| (s as usize) <= e_start)
                    .saturating_sub(1);
                while cur_d < num_dirs && (dir_start[cur_d] as usize) < e_end {
                    if !dir_filled[cur_d] {
                        let bs = (dir_start[cur_d] as usize).max(e_start);
                        let be = (dir_start[cur_d + 1] as usize).min(e_end);
                        for i in bs..be {
                            if names.contains(entry_name_id[i] as usize) {
                                let rel = i - e_start;
                                out_ch[rel >> 6] |= 1u64 << (rel & 63);
                            }
                        }
                    }
                    cur_d += 1;
                }
            });
        });
        bits
    }

    /// Flat single-leaf Shift-And NFA sweep (handles `a/a/b`, `a/**/b`, `**`, `nopath:a/b`).
    fn sweep_slash_chain_nfa(&self, snap: &Snapshot, nfa: &ChainNfa) -> Vec<u64> {
        let num_dirs = snap.num_dirs();
        let num_entries = snap.num_entries();
        let entry_words = num_entries.div_ceil(64);
        let mut bits = vec![0u64; entry_words];

        let dir_parent = snap.dir_parent();
        let dir_name_id = snap.dir_name_id();
        let dir_start = snap.dir_start();
        let dir_end = snap.dir_end();
        let dir_sub_end = snap.dir_subtree_dir_end();
        let entry_name_id = snap.entry_name_id();

        let mut dir_state = vec![0u64; num_dirs];
        let mut dir_filled = vec![false; num_dirs];

        let mut d = 1usize;
        while d < num_dirs {
            let p_state = dir_state[dir_parent[d] as usize];
            let (nst, acc) = nfa.step(p_state, dir_name_id[d] as usize);
            dir_state[d] = nst;
            if nfa.match_path && acc {
                let jump = dir_sub_end[d] as usize;
                fill_bit_range(&mut bits, dir_start[d] as usize, dir_end[d] as usize);
                for sd in d..jump {
                    dir_filled[sd] = true;
                }
                d = jump;
            } else {
                d += 1;
            }
        }

        let chunk_w = (entry_words / 24).max(512);
        self.pool.install(|| {
            bits.par_chunks_mut(chunk_w).enumerate().for_each(|(ci, out_ch)| {
                let e_start = (ci * chunk_w) << 6;
                let e_end = ((ci * chunk_w + out_ch.len()) << 6).min(num_entries);
                if e_start >= e_end {
                    return;
                }
                let mut cur_d = dir_start
                    .partition_point(|&s| (s as usize) <= e_start)
                    .saturating_sub(1);
                while cur_d < num_dirs && (dir_start[cur_d] as usize) < e_end {
                    if !dir_filled[cur_d] {
                        let st = dir_state[cur_d];
                        let bs = (dir_start[cur_d] as usize).max(e_start);
                        let be = (dir_start[cur_d + 1] as usize).min(e_end);
                        for i in bs..be {
                            let (_, acc) = nfa.step(st, entry_name_id[i] as usize);
                            if acc {
                                let rel = i - e_start;
                                out_ch[rel >> 6] |= 1u64 << (rel & 63);
                            }
                        }
                    }
                    cur_d += 1;
                }
            });
        });
        bits
    }

    fn scan_entry_name_set(&self, snap: &Snapshot, names: &NameSet, files_only: bool) -> Vec<u64> {
        let entry_name_id = snap.entry_name_id();
        let flags = snap.entry_flags();
        self.parallel_entry_pred(snap, |i| {
            (!files_only || (flags[i] & 0b11) == KIND_FILE) && names.contains(entry_name_id[i] as usize)
        })
    }

    fn parallel_entry_pred<F: Fn(usize) -> bool + Sync>(&self, snap: &Snapshot, pred: F) -> Vec<u64> {
        let num_entries = snap.num_entries();
        let entry_words = num_entries.div_ceil(64);
        let mut bits = vec![0u64; entry_words];
        let chunk_w = (entry_words / 24).max(512);
        self.pool.install(|| {
            bits.par_chunks_mut(chunk_w).enumerate().for_each(|(ci, out_ch)| {
                let base_w = ci * chunk_w;
                for (lw, slot) in out_ch.iter_mut().enumerate() {
                    let base_e = (base_w + lw) << 6;
                    let lim = (base_e + 64).min(num_entries);
                    let mut acc = 0u64;
                    for i in base_e..lim {
                        if pred(i) {
                            acc |= 1u64 << (i - base_e);
                        }
                    }
                    *slot = acc;
                }
            });
        });
        bits
    }

    // --- Leaf Compilation ---

    fn compile_leaf(&self, snap: &Snapshot, leaf: &Leaf) -> Result<CompiledLeaf, QueryError> {
        match leaf {
            Leaf::PathTerm { segments, mods, .. } => {
                if segments.len() == 1 {
                    match &segments[0] {
                        PathSegment::GlobStar | PathSegment::Star => Ok(CompiledLeaf::SingleName {
                            names: Arc::new(NameSet::All(snap.num_names())),
                            match_path: mods.match_path,
                        }),
                        seg => {
                            let names = self.match_segment(snap, seg, mods.case_sensitive)?;
                            Ok(CompiledLeaf::SingleName {
                                names,
                                match_path: mods.match_path,
                            })
                        }
                    }
                } else {
                    let mut seg_sets: Vec<Arc<NameSet>> = Vec::new();
                    let mut sticky_after_mask = 0u64;
                    let mut trailing_globstar = false;
                    for seg in segments {
                        match seg {
                            PathSegment::GlobStar => {
                                if !seg_sets.is_empty() {
                                    sticky_after_mask |= 1u64 << (seg_sets.len() - 1);
                                }
                                trailing_globstar = true;
                            }
                            other => {
                                trailing_globstar = false;
                                if seg_sets.len() >= 64 {
                                    return Err(QueryError::new("path chain exceeds 64 segments"));
                                }
                                let ns = match other {
                                    PathSegment::Star => Arc::new(NameSet::All(snap.num_names())),
                                    s => self.match_segment(snap, s, mods.case_sensitive)?,
                                };
                                seg_sets.push(ns);
                            }
                        }
                    }
                    let accept_bit = if seg_sets.is_empty() {
                        0
                    } else {
                        1u64 << (seg_sets.len() - 1)
                    };
                    Ok(CompiledLeaf::SlashChain(ChainNfa {
                        seg_sets,
                        sticky_after_mask,
                        trailing_globstar,
                        match_path: mods.match_path,
                        accept_bit,
                    }))
                }
            }
            Leaf::WildcardBasename {
                pattern,
                case_sensitive,
            } => {
                let ns = self.match_glob_names(snap, pattern, *case_sensitive)?;
                Ok(CompiledLeaf::WildcardBasename(ns))
            }
            Leaf::Regex { pattern, mods } => {
                let re = RegexBuilder::new(pattern)
                    .case_insensitive(!mods.case_sensitive)
                    .dot_matches_new_line(true)
                    .build()
                    .map_err(|e| QueryError::new(format!("invalid regex: {e}")))?;
                if mods.match_path {
                    Ok(CompiledLeaf::RegexFullPath(re))
                } else {
                    let ns = self.match_regex_names(snap, &re);
                    Ok(CompiledLeaf::RegexBasename(ns))
                }
            }
            Leaf::FileOnly => Ok(CompiledLeaf::FileOnly),
            Leaf::FolderOnly => Ok(CompiledLeaf::FolderOnly),
            Leaf::Ext(exts) => {
                let mut ids = Vec::new();
                let mut fallback_suffixes = Vec::new();
                for ext in exts {
                    let folded = fold_bytes(ext.as_bytes());
                    if folded.len() <= MAX_INTERNED_EXT_LEN {
                        if let Some(id) = snap.lookup_ext_id(&folded) {
                            ids.push(id);
                        } else if snap.header.ext_table_truncated {
                            // Gate 1 P0 fix: truncated short extensions route to suffix fallback!
                            fallback_suffixes.push(folded);
                        }
                    } else {
                        fallback_suffixes.push(folded);
                    }
                }
                let ns = self.match_ext_names(snap, &ids, &fallback_suffixes);
                Ok(CompiledLeaf::ExtNames(ns))
            }
            Leaf::Size(r) => Ok(CompiledLeaf::Size(*r)),
            Leaf::DateModified(r) => Ok(CompiledLeaf::DateModified(*r)),
            Leaf::DateCreated(r) => Ok(CompiledLeaf::DateCreated(*r)),
            Leaf::InFolder(path) => {
                let range = snap.lookup_dir_by_path(path).map(|d| {
                    (snap.dir_start()[d as usize], snap.dir_end()[d as usize])
                });
                Ok(CompiledLeaf::InFolder(range))
            }
            Leaf::Parent(path) => {
                let range = snap.lookup_dir_by_path(path).map(|d| {
                    (snap.dir_start()[d as usize], snap.dir_start()[d as usize + 1])
                });
                Ok(CompiledLeaf::Parent(range))
            }
        }
    }

    // --- Name Dictionary Matching ---

    fn match_segment(
        &self,
        snap: &Snapshot,
        seg: &PathSegment,
        case_sensitive: bool,
    ) -> Result<Arc<NameSet>, QueryError> {
        match seg {
            PathSegment::Glob(pat) => self.match_glob_names(snap, pat, case_sensitive),
            PathSegment::Star | PathSegment::GlobStar => Ok(Arc::new(NameSet::All(snap.num_names()))),
            PathSegment::Substr(s) => self.match_literal_names(snap, s, NameMatchKind::Substr, case_sensitive),
            PathSegment::Prefix(s) => self.match_literal_names(snap, s, NameMatchKind::Prefix, case_sensitive),
            PathSegment::Suffix(s) => self.match_literal_names(snap, s, NameMatchKind::Suffix, case_sensitive),
            PathSegment::Exact(s) => self.match_literal_names(snap, s, NameMatchKind::Exact, case_sensitive),
        }
    }

    fn match_literal_names(
        &self,
        snap: &Snapshot,
        raw_str: &str,
        kind: NameMatchKind,
        case_sensitive: bool,
    ) -> Result<Arc<NameSet>, QueryError> {
        if raw_str.is_empty() {
            return Ok(Arc::new(NameSet::All(snap.num_names())));
        }
        let folded = fold_bytes(raw_str.as_bytes());
        let nfc_raw_opt = case_sensitive.then(|| nfc_preserve_case(raw_str.as_bytes()).into_owned());
        let key = TermCacheKey {
            folded_needle: folded.clone(),
            nfc_raw_needle: nfc_raw_opt.clone(),
            kind,
            generation: snap.header.generation,
        };

        // 1. Exact term-cache hit
        let cached_hit = self.term_cache.lock().unwrap().get(&key);
        if let Some(hit) = cached_hit {
            return Ok(hit);
        }

        // 2. O(log U) binary search on sorted folded dictionary for Exact / Prefix!
        if matches!(kind, NameMatchKind::Exact | NameMatchKind::Prefix) {
            let range = if kind == NameMatchKind::Exact {
                snap.exact_folded_range(&folded)
            } else {
                snap.prefix_folded_range(&folded)
            };
            let ns = if !case_sensitive {
                if range.is_empty() {
                    Arc::new(NameSet::Empty)
                } else {
                    Arc::new(NameSet::Range(range))
                }
            } else {
                let nfc_needle = nfc_raw_opt.as_ref().unwrap();
                let mut ids = Vec::new();
                for nid in range.clone() {
                    let rn = nfc_preserve_case(snap.raw_name(nid));
                    let ok = if kind == NameMatchKind::Exact {
                        rn.as_ref() == nfc_needle.as_slice()
                    } else {
                        rn.starts_with(nfc_needle.as_slice())
                    };
                    if ok {
                        ids.push(nid as u32);
                    }
                }
                // Check Plane 40 (~509 non-ASCII names) for NFC-vs-folded edge cases (e.g. `J\u{030C}` -> `ǰ`)
                let p40 = snap.plane_slice(40);
                let num_names = snap.num_names();
                for (w, &word) in p40.iter().enumerate() {
                    let mut rem = word;
                    while rem != 0 {
                        let tz = rem.trailing_zeros() as usize;
                        rem &= rem - 1;
                        let nid = (w << 6) + tz;
                        if nid >= num_names || range.contains(&nid) {
                            continue;
                        }
                        let rn = nfc_preserve_case(snap.raw_name(nid));
                        let ok = if kind == NameMatchKind::Exact {
                            rn.as_ref() == nfc_needle.as_slice()
                        } else {
                            rn.starts_with(nfc_needle.as_slice())
                        };
                        if ok {
                            ids.push(nid as u32);
                        }
                    }
                }
                ids.sort_unstable();
                ids_to_name_set(ids, snap.plane_words)
            };
            self.term_cache.lock().unwrap().insert(key, Arc::clone(&ns));
            return Ok(ns);
        }

        // 3. Single-char exact ASCII plane -> ZERO verification!
        if !case_sensitive
            && kind == NameMatchKind::Substr
            && folded.len() == 1
            && is_exact_single_char_plane(folded[0])
        {
            if let Some(p) = char_plane(folded[0]) {
                let bits = snap.plane_slice(p).to_vec();
                let count = snap.plane_popcounts[p] as usize;
                let ns = Arc::new(NameSet::Bitset { bits, count });
                self.term_cache.lock().unwrap().insert(key, Arc::clone(&ns));
                return Ok(ns);
            }
        }

        // 4. Thresholded incremental narrowing from cached sparse parent term (<= 32,768)
        let narrow_superset = self.term_cache.lock().unwrap().find_narrowable(&key);
        if let Some(superset) = narrow_superset {
            let needle = nfc_raw_opt.as_deref().unwrap_or(&folded);
            let finder = memmem::Finder::new(needle);
            let mut matched = Vec::new();
            superset.for_each_id(|nid| {
                let hit = if case_sensitive {
                    let rn = nfc_preserve_case(snap.raw_name(nid as usize));
                    match_haystack(rn.as_ref(), &finder, kind, needle)
                } else {
                    match_haystack(snap.folded_name(nid as usize), &finder, kind, needle)
                };
                if hit {
                    matched.push(nid);
                }
            });
            let ns = ids_to_name_set(matched, snap.plane_words);
            self.term_cache.lock().unwrap().insert(key, Arc::clone(&ns));
            return Ok(ns);
        }

        // 5. 64-plane bit-sliced intersection (rarest planes first) + adaptive SIMD memmem fallback
        let mut planes = required_planes(&folded);
        planes.sort_unstable_by_key(|&p| snap.plane_popcounts[p]);

        let ns = if !planes.is_empty() {
            self.search_names_bit_sliced(snap, &planes, &folded, nfc_raw_opt.as_deref(), kind)
        } else {
            self.search_names_continuous_memmem(snap, &folded, nfc_raw_opt.as_deref(), kind)
        };

        self.term_cache.lock().unwrap().insert(key, Arc::clone(&ns));
        Ok(ns)
    }

    fn search_names_bit_sliced(
        &self,
        snap: &Snapshot,
        planes: &[usize],
        folded: &[u8],
        nfc_cs: Option<&[u8]>,
        kind: NameMatchKind,
    ) -> Arc<NameSet> {
        let words = snap.plane_words;
        let num_names = snap.num_names();
        let include_non_ascii = nfc_cs.is_some();

        let mut cand_bits = vec![0u64; words];
        let cand_count: usize = self.pool.install(|| {
            let chunk_w = (words / 24).max(256);
            cand_bits
                .par_chunks_mut(chunk_w)
                .enumerate()
                .map(|(ci, out_ch)| {
                    let base_w = ci * chunk_w;
                    let p0 = snap.plane_slice(planes[0]);
                    let p40 = snap.plane_slice(40);
                    let mut cnt = 0usize;
                    for (lw, slot) in out_ch.iter_mut().enumerate() {
                        let w = base_w + lw;
                        let mut bits = p0[w];
                        for &p in &planes[1..] {
                            bits &= snap.plane_slice(p)[w];
                            if bits == 0 {
                                break;
                            }
                        }
                        if include_non_ascii {
                            bits |= p40[w];
                        }
                        *slot = bits;
                        cnt += bits.count_ones() as usize;
                    }
                    cnt
                })
                .sum()
        });

        if cand_count == 0 {
            return Arc::new(NameSet::Empty);
        }

        if nfc_cs.is_none() && kind == NameMatchKind::Substr && cand_count > num_names / 6 {
            return self.search_names_continuous_memmem(snap, folded, None, kind);
        }

        let needle = nfc_cs.unwrap_or(folded);
        let finder = memmem::Finder::new(needle);
        let mut out_bits = vec![0u64; words];

        let matched: usize = self.pool.install(|| {
            let chunk_w = (words / 24).max(256);
            out_bits
                .par_chunks_mut(chunk_w)
                .enumerate()
                .map(|(ci, out_ch)| {
                    let base_w = ci * chunk_w;
                    let mut local_hits = 0usize;
                    for (lw, out_w) in out_ch.iter_mut().enumerate() {
                        let w = base_w + lw;
                        let mut rem = cand_bits[w];
                        if rem == 0 {
                            continue;
                        }
                        let mut acc = 0u64;
                        while rem != 0 {
                            let tz = rem.trailing_zeros() as usize;
                            rem &= rem - 1;
                            let nid = (w << 6) + tz;
                            if nid >= num_names {
                                break;
                            }
                            let hit = if nfc_cs.is_some() {
                                let rn = nfc_preserve_case(snap.raw_name(nid));
                                match_haystack(rn.as_ref(), &finder, kind, needle)
                            } else {
                                match_haystack(snap.folded_name(nid), &finder, kind, needle)
                            };
                            if hit {
                                acc |= 1u64 << tz;
                                local_hits += 1;
                            }
                        }
                        *out_w = acc;
                    }
                    local_hits
                })
                .sum()
        });

        finalize_name_bitset(out_bits, matched, num_names)
    }

    fn search_names_continuous_memmem(
        &self,
        snap: &Snapshot,
        folded: &[u8],
        nfc_cs: Option<&[u8]>,
        kind: NameMatchKind,
    ) -> Arc<NameSet> {
        let num_names = snap.num_names();
        let words = snap.plane_words;
        let mut out_bits = vec![0u64; words];
        let arena = snap.folded_arena();
        let offs = snap.folded_offs();
        let finder = memmem::Finder::new(folded);
        let cs_finder = nfc_cs.map(memmem::Finder::new);

        let matched: usize = self.pool.install(|| {
            let chunk_w = (words / 24).max(64);
            out_bits
                .par_chunks_mut(chunk_w)
                .enumerate()
                .map(|(ci, out_ch)| {
                    let w_start = ci * chunk_w;
                    let n_start = w_start << 6;
                    if n_start >= num_names {
                        return 0usize;
                    }
                    let n_end = ((w_start + out_ch.len()) << 6).min(num_names);
                    let byte_start = offs[n_start] as usize;
                    let byte_end = offs[n_end] as usize;

                    let mut pos = byte_start;
                    let mut cur_nid = n_start;
                    let mut local_hits = 0usize;

                    while pos < byte_end {
                        let Some(rel) = finder.find(&arena[pos..byte_end]) else {
                            break;
                        };
                        let abs_hit = pos + rel;
                        if (offs[cur_nid + 1] as usize) <= abs_hit {
                            let mut step = 1usize;
                            while cur_nid + step < n_end && (offs[cur_nid + step] as usize) <= abs_hit {
                                cur_nid += step;
                                step <<= 1;
                            }
                            let hi = (cur_nid + step).min(n_end);
                            let sub = &offs[cur_nid..=hi];
                            let idx = sub.partition_point(|&o| (o as usize) <= abs_hit);
                            cur_nid += idx.saturating_sub(1);
                        }

                        let name_end = offs[cur_nid + 1] as usize;
                        let ok = if let (Some(rf), Some(rb)) = (&cs_finder, nfc_cs) {
                            let rn = nfc_preserve_case(snap.raw_name(cur_nid));
                            match_haystack(rn.as_ref(), rf, kind, rb)
                        } else {
                            let fn_bytes = snap.folded_name(cur_nid);
                            match kind {
                                NameMatchKind::Substr => true,
                                NameMatchKind::Prefix => fn_bytes.starts_with(folded),
                                NameMatchKind::Suffix => fn_bytes.ends_with(folded),
                                NameMatchKind::Exact => fn_bytes == folded,
                            }
                        };
                        if ok {
                            let local_w = (cur_nid >> 6) - w_start;
                            out_ch[local_w] |= 1u64 << (cur_nid & 63);
                            local_hits += 1;
                        }
                        pos = name_end;
                        cur_nid += 1;
                    }
                    local_hits
                })
                .sum()
        });

        let mut total_matched = matched;
        if let (Some(rf), Some(rb)) = (&cs_finder, nfc_cs) {
            let p40 = snap.plane_slice(40);
            for (w, &word) in p40.iter().enumerate() {
                let mut rem = word & !out_bits[w];
                while rem != 0 {
                    let tz = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    let nid = (w << 6) + tz;
                    if nid >= num_names {
                        break;
                    }
                    let rn = nfc_preserve_case(snap.raw_name(nid));
                    if match_haystack(rn.as_ref(), rf, kind, rb) {
                        out_bits[w] |= 1u64 << tz;
                        total_matched += 1;
                    }
                }
            }
        }

        finalize_name_bitset(out_bits, total_matched, num_names)
    }

    fn match_glob_names(
        &self,
        snap: &Snapshot,
        pattern: &str,
        case_sensitive: bool,
    ) -> Result<Arc<NameSet>, QueryError> {
        let pat_str = if case_sensitive {
            String::from_utf8_lossy(&nfc_preserve_case(pattern.as_bytes())).into_owned()
        } else {
            String::from_utf8_lossy(&fold_bytes(pattern.as_bytes())).into_owned()
        };
        let re_str = glob_to_regex(&pat_str);
        let re = RegexBuilder::new(&re_str)
            .case_insensitive(false)
            .dot_matches_new_line(true) // Gate 1 fix: `*` matches filenames containing `\n`!
            .build()
            .map_err(|e| QueryError::new(format!("invalid wildcard: {e}")))?;

        let mut planes_mask = 0u64;
        for lit in pat_str.split(['*', '?']) {
            if !lit.is_empty() {
                for p in required_planes(&fold_bytes(lit.as_bytes())) {
                    planes_mask |= 1u64 << p;
                }
            }
        }
        let mut planes = Vec::new();
        while planes_mask != 0 {
            let p = planes_mask.trailing_zeros() as usize;
            planes.push(p);
            planes_mask &= planes_mask - 1;
        }
        planes.sort_unstable_by_key(|&p| snap.plane_popcounts[p]);

        let num_names = snap.num_names();
        let words = snap.plane_words;
        let mut out_bits = vec![0u64; words];

        let matched: usize = self.pool.install(|| {
            let chunk_w = (words / 24).max(256);
            out_bits
                .par_chunks_mut(chunk_w)
                .enumerate()
                .map(|(ci, out_ch)| {
                    let base_w = ci * chunk_w;
                    let mut local_hits = 0usize;
                    for (lw, out_w) in out_ch.iter_mut().enumerate() {
                        let w = base_w + lw;
                        let mut rem = if planes.is_empty() {
                            !0u64
                        } else {
                            let mut b = snap.plane_slice(planes[0])[w];
                            for &p in &planes[1..] {
                                b &= snap.plane_slice(p)[w];
                                if b == 0 {
                                    break;
                                }
                            }
                            if case_sensitive {
                                b |= snap.plane_slice(40)[w];
                            }
                            b
                        };
                        if rem == 0 {
                            continue;
                        }
                        let mut acc = 0u64;
                        while rem != 0 {
                            let tz = rem.trailing_zeros() as usize;
                            rem &= rem - 1;
                            let nid = (w << 6) + tz;
                            if nid >= num_names {
                                break;
                            }
                            let hit = if case_sensitive {
                                let rn = nfc_preserve_case(snap.raw_name(nid));
                                std::str::from_utf8(rn.as_ref()).is_ok_and(|s| re.is_match(s))
                            } else {
                                std::str::from_utf8(snap.folded_name(nid)).is_ok_and(|s| re.is_match(s))
                            };
                            if hit {
                                acc |= 1u64 << tz;
                                local_hits += 1;
                            }
                        }
                        *out_w = acc;
                    }
                    local_hits
                })
                .sum()
        });

        Ok(finalize_name_bitset(out_bits, matched, num_names))
    }

    /// Match regex against NFC raw names (so both `regex:Straße` and `case:regex:^README` work accurately!).
    fn match_regex_names(&self, snap: &Snapshot, re: &Regex) -> Arc<NameSet> {
        let num_names = snap.num_names();
        let words = snap.plane_words;
        let mut out_bits = vec![0u64; words];

        let matched: usize = self.pool.install(|| {
            let chunk_w = (words / 24).max(256);
            out_bits
                .par_chunks_mut(chunk_w)
                .enumerate()
                .map(|(ci, out_ch)| {
                    let base_w = ci * chunk_w;
                    let mut local_hits = 0usize;
                    for (lw, out_w) in out_ch.iter_mut().enumerate() {
                        let w = base_w + lw;
                        let mut acc = 0u64;
                        let base_nid = w << 6;
                        let lim = (base_nid + 64).min(num_names);
                        for nid in base_nid..lim {
                            let rn = nfc_preserve_case(snap.raw_name(nid));
                            if let Ok(s) = std::str::from_utf8(rn.as_ref()) {
                                if re.is_match(s) {
                                    acc |= 1u64 << (nid - base_nid);
                                    local_hits += 1;
                                }
                            }
                        }
                        *out_w = acc;
                    }
                    local_hits
                })
                .sum()
        });

        finalize_name_bitset(out_bits, matched, num_names)
    }

    fn match_ext_names(
        &self,
        snap: &Snapshot,
        ids: &[u16],
        fallback_suffixes: &[Vec<u8>],
    ) -> Arc<NameSet> {
        if ids.is_empty() && fallback_suffixes.is_empty() {
            return Arc::new(NameSet::Empty);
        }
        let ext_ids = snap.name_ext_ids();
        let num_names = snap.num_names();
        let words = snap.plane_words;
        let mut out_bits = vec![0u64; words];
        let has_fallback = !fallback_suffixes.is_empty();

        let matched: usize = self.pool.install(|| {
            let chunk_w = (words / 24).max(256);
            out_bits
                .par_chunks_mut(chunk_w)
                .enumerate()
                .map(|(ci, out_ch)| {
                    let base_w = ci * chunk_w;
                    let mut local_hits = 0usize;
                    for (lw, out_w) in out_ch.iter_mut().enumerate() {
                        let w = base_w + lw;
                        let base_nid = w << 6;
                        let lim = (base_nid + 64).min(num_names);
                        let mut acc = 0u64;
                        for nid in base_nid..lim {
                            let eid = ext_ids[nid];
                            if eid == 0 {
                                continue;
                            }
                            let hit = if eid != EXT_LONG_FALLBACK {
                                ids.contains(&eid)
                            } else if has_fallback {
                                extract_ext(snap.folded_name(nid))
                                    .is_some_and(|e| fallback_suffixes.iter().any(|s| s.as_slice() == e))
                            } else {
                                false
                            };
                            if hit {
                                acc |= 1u64 << (nid - base_nid);
                                local_hits += 1;
                            }
                        }
                        *out_w = acc;
                    }
                    local_hits
                })
                .sum()
        });

        finalize_name_bitset(out_bits, matched, num_names)
    }
}

// --- Helper Functions ---

#[inline]
fn sort_key_i128(snap: &Snapshot, key: SortKey, idx: usize) -> i128 {
    match key {
        SortKey::Path => idx as i128,
        SortKey::Name => snap.entry_name_id()[idx] as i128,
        SortKey::Size => snap.entry_size(idx) as i128,
        SortKey::Mtime => snap.entry_mtime(idx) as i128,
        SortKey::Crtime => snap.entry_crtime(idx) as i128,
    }
}

#[inline]
pub(crate) fn mask_tail_bits(bits: &mut [u64], num_entries: usize) {
    let rem = num_entries & 63;
    if rem != 0 {
        if let Some(last) = bits.last_mut() {
            *last &= (1u64 << rem) - 1;
        }
    }
}

#[inline]
pub(crate) fn fill_bit_range(bits: &mut [u64], start: usize, end: usize) {
    if start >= end {
        return;
    }
    let sw = start >> 6;
    let ew = (end - 1) >> 6;
    let s_off = start & 63;
    let e_off = (end - 1) & 63;
    if sw == ew {
        let mask = (!0u64 << s_off) & (!0u64 >> (63 - e_off));
        bits[sw] |= mask;
    } else {
        bits[sw] |= !0u64 << s_off;
        for w in (sw + 1)..ew {
            bits[w] = !0u64;
        }
        bits[ew] |= !0u64 >> (63 - e_off);
    }
}

#[inline]
fn match_haystack(hay: &[u8], finder: &memmem::Finder<'_>, kind: NameMatchKind, needle: &[u8]) -> bool {
    match kind {
        NameMatchKind::Substr => finder.find(hay).is_some(),
        NameMatchKind::Prefix => hay.starts_with(needle),
        NameMatchKind::Suffix => hay.ends_with(needle),
        NameMatchKind::Exact => hay == needle,
    }
}

fn finalize_name_bitset(bits: Vec<u64>, matched: usize, num_names: usize) -> Arc<NameSet> {
    if matched == 0 {
        return Arc::new(NameSet::Empty);
    }
    if matched <= TERM_CACHE_NARROW_MAX {
        let mut ids = Vec::with_capacity(matched);
        for (w, &word) in bits.iter().enumerate() {
            let mut rem = word;
            while rem != 0 {
                let tz = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let nid = (w << 6) + tz;
                if nid < num_names {
                    ids.push(nid as u32);
                }
            }
        }
        if ids.len() <= 16 {
            Arc::new(NameSet::Sparse(ids))
        } else {
            Arc::new(NameSet::Hybrid { ids, bits })
        }
    } else {
        Arc::new(NameSet::Bitset { bits, count: matched })
    }
}

fn ids_to_name_set(ids: Vec<u32>, plane_words: usize) -> Arc<NameSet> {
    if ids.is_empty() {
        return Arc::new(NameSet::Empty);
    }
    if ids.len() <= 16 {
        return Arc::new(NameSet::Sparse(ids));
    }
    let mut bits = vec![0u64; plane_words];
    for &id in &ids {
        let idx = id as usize;
        bits[idx >> 6] |= 1u64 << (idx & 63);
    }
    Arc::new(NameSet::Hybrid { ids, bits })
}

pub(crate) fn glob_to_regex(pat: &str) -> String {
    let mut out = String::with_capacity(pat.len() * 2 + 2);
    out.push('^');
    for ch in pat.chars() {
        match ch {
            '*' => out.push_str(".*"),
            '?' => out.push('.'),
            _ => {
                let mut buf = [0u8; 4];
                out.push_str(&regex::escape(ch.encode_utf8(&mut buf)));
            }
        }
    }
    out.push('$');
    out
}

// --- Viewport Highlight Span Extraction (UTF-16 offsets for Name + Path) ---

pub(crate) fn extract_highlight_needles(expr: &Expr) -> Vec<HighlightNeedle> {
    let mut out = Vec::new();
    collect_positive_needles(expr, &mut out);
    out
}

fn collect_positive_needles(expr: &Expr, out: &mut Vec<HighlightNeedle>) {
    match expr {
        Expr::Empty | Expr::Never | Expr::Not(_) => {}
        Expr::And(parts) | Expr::Or(parts) => {
            for p in parts {
                collect_positive_needles(p, out);
            }
        }
        Expr::Leaf(leaf) => match leaf {
            Leaf::PathTerm { segments, mods, .. } => {
                for seg in segments {
                    match seg {
                        PathSegment::Substr(s)
                        | PathSegment::Prefix(s)
                        | PathSegment::Suffix(s)
                        | PathSegment::Exact(s) => {
                            if !s.is_empty() {
                                out.push(HighlightNeedle {
                                    folded: String::from_utf8_lossy(&fold_bytes(s.as_bytes())).into_owned(),
                                    case_sensitive: mods.case_sensitive,
                                    nfc_raw: String::from_utf8_lossy(&nfc_preserve_case(s.as_bytes()))
                                        .into_owned(),
                                });
                            }
                        }
                        PathSegment::Glob(g) => {
                            for lit in g.split(['*', '?']).filter(|x| !x.is_empty()) {
                                out.push(HighlightNeedle {
                                    folded: String::from_utf8_lossy(&fold_bytes(lit.as_bytes())).into_owned(),
                                    case_sensitive: mods.case_sensitive,
                                    nfc_raw: String::from_utf8_lossy(&nfc_preserve_case(lit.as_bytes()))
                                        .into_owned(),
                                });
                            }
                        }
                        PathSegment::Star | PathSegment::GlobStar => {}
                    }
                }
            }
            Leaf::WildcardBasename {
                pattern,
                case_sensitive,
            } => {
                for lit in pattern.split(['*', '?']).filter(|x| !x.is_empty()) {
                    out.push(HighlightNeedle {
                        folded: String::from_utf8_lossy(&fold_bytes(lit.as_bytes())).into_owned(),
                        case_sensitive: *case_sensitive,
                        nfc_raw: String::from_utf8_lossy(&nfc_preserve_case(lit.as_bytes())).into_owned(),
                    });
                }
            }
            _ => {}
        },
    }
}

/// Compute merged UTF-16 highlight spans for `text` against `needles`,
/// using per-byte `(raw_start, raw_end)` spans so expansions (`stras` in `Straße` -> `Straß`),
/// dotted `İ`, decomposed Hangul (`가`), and Arabic combining marks highlight accurately.
pub fn compute_highlights(text: &str, needles: &[HighlightNeedle]) -> Vec<HighlightSpan> {
    if text.is_empty() || needles.is_empty() {
        return Vec::new();
    }
    let has_ci = needles.iter().any(|n| !n.case_sensitive && !n.folded.is_empty());
    let has_cs = needles.iter().any(|n| n.case_sensitive && !n.nfc_raw.is_empty());

    let ci_data = has_ci.then(|| fold_with_span_map(text));
    let cs_data = has_cs.then(|| nfc_with_span_map(text));
    let mut byte_spans: Vec<(usize, usize)> = Vec::new();

    for n in needles {
        if n.case_sensitive {
            if n.nfc_raw.is_empty() {
                continue;
            }
            if let Some((ref nfc_text, ref spans)) = cs_data {
                let mut from = 0;
                while let Some(rel) = nfc_text[from..].find(&n.nfc_raw) {
                    let s = from + rel;
                    let e = s + n.nfc_raw.len();
                    let rs = spans[s].0;
                    let re = spans[e - 1].1;
                    if rs < re {
                        byte_spans.push((rs, re));
                    }
                    from = e;
                }
            }
        } else {
            if n.folded.is_empty() {
                continue;
            }
            if let Some((ref folded, ref spans)) = ci_data {
                let mut from = 0;
                while let Some(rel) = folded[from..].find(&n.folded) {
                    let fs = from + rel;
                    let fe = fs + n.folded.len();
                    let rs = spans[fs].0;
                    let re = spans[fe - 1].1;
                    if rs < re {
                        byte_spans.push((rs, re));
                    }
                    from = fe;
                }
            }
        }
    }

    if byte_spans.is_empty() {
        return Vec::new();
    }
    byte_spans.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(byte_spans.len());
    for (s, e) in byte_spans {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }

    merged
        .into_iter()
        .map(|(s, e)| HighlightSpan {
            start_utf16: utf8_byte_to_utf16_offset(text, s),
            end_utf16: utf8_byte_to_utf16_offset(text, e),
        })
        .collect()
}
