//! Milestone 0: Real-corpus measurement & SIMD / Match-Path microbenchmark harness.

use std::time::Instant;

use memchr::memmem;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::fold::fold_into;
use crate::platform::set_user_interactive_qos;
use crate::walk::{self, KIND_DIR, KIND_FILE, KIND_LINK, NONE, WalkResult};

/// Compact DFS-ordered corpus built in memory for Milestone 0 benchmarking.
pub struct M0Corpus {
    pub total_entries: usize,
    pub total_files: usize,
    pub total_dirs: usize,
    pub total_links: usize,
    pub total_hidden: usize,
    pub total_dataless: usize,
    pub unique_raw_names: usize,
    pub unique_folded_names: usize,
    pub raw_in_folded_count: usize,
    pub non_ascii_names: usize,
    pub max_depth: usize,

    /// NUL-separated contiguous folded names (lowercase + NFC).
    pub folded_arena: Vec<u8>,
    /// Start byte offset in `folded_arena` for each folded `NameId` (len = unique_folded_names + 1).
    pub folded_offs: Vec<u64>,
    /// Raw bytes for names that differ from folded.
    pub raw_arena_bytes: usize,

    /// Per-entry folded NameId (in DFS block order).
    pub entry_name_id: Vec<u32>,
    /// Per-entry parent directory ID (in DFS order).
    pub entry_parent_dir: Vec<u32>,
    /// Per-entry kind_flags.
    pub entry_flags: Vec<u8>,

    /// Per-directory folded NameId (dir 0 = root "/").
    pub dir_name_id: Vec<u32>,
    /// Per-directory parent dir ID (dir 0 -> 0).
    pub dir_parent: Vec<u32>,
    /// Start entry index of directory's direct children.
    pub dir_start: Vec<u32>,
    /// Number of direct children.
    pub dir_len: Vec<u32>,
    /// Exclusive end entry index of directory's entire subtree.
    pub dir_end: Vec<u32>,
}

impl M0Corpus {
    pub fn from_walk(walk: &WalkResult) -> Self {
        let mut total_entries = 0usize;
        let mut total_files = 0usize;
        let mut total_dirs = 0usize;
        let mut total_links = 0usize;
        let mut total_hidden = 0usize;
        let mut total_dataless = 0usize;

        for l in &walk.listings {
            total_entries += l.entries.len();
            for e in &l.entries {
                match e.kind() {
                    KIND_FILE => total_files += 1,
                    KIND_DIR => total_dirs += 1,
                    KIND_LINK => total_links += 1,
                    _ => {}
                }
                if e.is_hidden() {
                    total_hidden += 1;
                }
                if e.is_dataless() {
                    total_dataless += 1;
                }
            }
        }

        // Intern names (folded + raw dedup stats)
        let mut folded_map: FxHashMap<Vec<u8>, u32> = FxHashMap::default();
        let mut raw_seen: FxHashMap<Vec<u8>, ()> = FxHashMap::default();
        let mut folded_arena: Vec<u8> = Vec::with_capacity(total_entries * 6);
        let mut folded_offs: Vec<u64> = Vec::with_capacity(total_entries / 3);
        let mut raw_arena_bytes = 0usize;
        let mut raw_in_folded_count = 0usize;
        let mut non_ascii_names = 0usize;

        // Reserve NameId 0 for root ""
        folded_offs.push(0);
        folded_arena.push(0);
        folded_map.insert(Vec::new(), 0);
        let mut fold_buf = Vec::with_capacity(256);

        let mut intern = |raw: &[u8]| -> u32 {
            if !raw_seen.contains_key(raw) {
                raw_seen.insert(raw.to_vec(), ());
                let identical = fold_into(raw, &mut fold_buf);
                if identical {
                    raw_in_folded_count += 1;
                } else {
                    raw_arena_bytes += raw.len() + 1;
                }
                if !raw.is_ascii() {
                    non_ascii_names += 1;
                }
                if let Some(&id) = folded_map.get(&fold_buf) {
                    id
                } else {
                    let id = folded_offs.len() as u32;
                    folded_offs.push(folded_arena.len() as u64);
                    folded_arena.extend_from_slice(&fold_buf);
                    folded_arena.push(0); // NUL sentinel
                    folded_map.insert(fold_buf.clone(), id);
                    id
                }
            } else {
                fold_into(raw, &mut fold_buf);
                *folded_map.get(&fold_buf).unwrap()
            }
        };

        // Emit entries in DFS directory-block order (root = listing 0)
        let mut entry_name_id = Vec::with_capacity(total_entries);
        let mut entry_parent_dir = Vec::with_capacity(total_entries);
        let mut entry_flags = Vec::with_capacity(total_entries);

        let num_listings = walk.listings.len().max(1);
        let mut dir_name_id = Vec::with_capacity(num_listings);
        let mut dir_parent = Vec::with_capacity(num_listings);
        let mut dir_start = Vec::with_capacity(num_listings);
        let mut dir_len = Vec::with_capacity(num_listings);
        let mut dir_end = Vec::with_capacity(num_listings);

        let mut max_depth = 0usize;

        // Iterative DFS to avoid stack overflow on pathological deep directories
        struct Frame {
            dir_id: u32,
            depth: usize,
            child_cursor: usize,
            child_pairs: Vec<(u32, u32)>, // (child_listing_id, child_name_id)
        }

        // Push root dir (dir_id = 0)
        dir_name_id.push(0);
        dir_parent.push(0);
        dir_start.push(0);
        dir_len.push(0);
        dir_end.push(0);

        let mut stack: Vec<Frame> = Vec::with_capacity(1024);

        // Emit a listing's direct children block and return its Frame
        let emit_listing = |listing_id: u32,
                            dir_id: u32,
                            depth: usize,
                            entry_name_id: &mut Vec<u32>,
                            entry_parent_dir: &mut Vec<u32>,
                            entry_flags: &mut Vec<u8>,
                            dir_start: &mut [u32],
                            dir_len: &mut [u32],
                            intern: &mut dyn FnMut(&[u8]) -> u32|
         -> Frame {
            let start = entry_name_id.len() as u32;
            let l = &walk.listings[listing_id as usize];
            let mut child_pairs = Vec::new();
            for e in &l.entries {
                let name = l.name_bytes(e);
                let nid = intern(name);
                entry_name_id.push(nid);
                entry_parent_dir.push(dir_id);
                entry_flags.push(e.kind_flags);
                if e.child_dir != NONE {
                    child_pairs.push((e.child_dir, nid));
                }
            }
            dir_start[dir_id as usize] = start;
            dir_len[dir_id as usize] = l.entries.len() as u32;
            Frame {
                dir_id,
                depth,
                child_cursor: 0,
                child_pairs,
            }
        };

        if !walk.listings.is_empty() {
            let root_frame = emit_listing(
                0,
                0,
                0,
                &mut entry_name_id,
                &mut entry_parent_dir,
                &mut entry_flags,
                &mut dir_start,
                &mut dir_len,
                &mut intern,
            );
            stack.push(root_frame);
        }

        while let Some(top) = stack.last_mut() {
            if top.depth > max_depth {
                max_depth = top.depth;
            }
            if top.child_cursor < top.child_pairs.len() {
                let (child_listing_id, child_nid) = top.child_pairs[top.child_cursor];
                top.child_cursor += 1;
                let parent_dir_id = top.dir_id;
                let child_depth = top.depth + 1;

                let child_dir_id = dir_name_id.len() as u32;
                dir_name_id.push(child_nid);
                dir_parent.push(parent_dir_id);
                dir_start.push(0);
                dir_len.push(0);
                dir_end.push(0);

                let frame = emit_listing(
                    child_listing_id,
                    child_dir_id,
                    child_depth,
                    &mut entry_name_id,
                    &mut entry_parent_dir,
                    &mut entry_flags,
                    &mut dir_start,
                    &mut dir_len,
                    &mut intern,
                );
                stack.push(frame);
            } else {
                let done_dir = top.dir_id as usize;
                dir_end[done_dir] = entry_name_id.len() as u32;
                stack.pop();
            }
        }

        let unique_folded_names = folded_offs.len();
        folded_offs.push(folded_arena.len() as u64);

        M0Corpus {
            total_entries: entry_name_id.len(),
            total_files,
            total_dirs,
            total_links,
            total_hidden,
            total_dataless,
            unique_raw_names: raw_seen.len(),
            unique_folded_names,
            raw_in_folded_count,
            non_ascii_names,
            max_depth,
            folded_arena,
            folded_offs,
            raw_arena_bytes,
            entry_name_id,
            entry_parent_dir,
            entry_flags,
            dir_name_id,
            dir_parent,
            dir_start,
            dir_len,
            dir_end,
        }
    }

    #[inline]
    pub fn name_slice(&self, name_id: usize) -> &[u8] {
        let s = self.folded_offs[name_id] as usize;
        let e = self.folded_offs[name_id + 1] as usize;
        &self.folded_arena[s..e - 1]
    }
}

/// 64-plane bit-sliced transposed filter over unique folded names:
/// - planes 0..26:  ASCII 'a'..='z'
/// - planes 26..36: ASCII '0'..='9'
/// - planes 36..40: '.', '_', '-', ' '
/// - planes 40..64: 24 hashed adjacent ASCII alnum 2-gram buckets
pub struct BitSlicedFilter {
    pub num_names: usize,
    pub words: usize,
    /// `planes[plane * words + word_idx]`
    pub planes: Vec<u64>,
}

#[inline]
fn char_plane(b: u8) -> Option<usize> {
    match b {
        b'a'..=b'z' => Some((b - b'a') as usize),
        b'0'..=b'9' => Some(26 + (b - b'0') as usize),
        b'.' => Some(36),
        b'_' => Some(37),
        b'-' => Some(38),
        b' ' => Some(39),
        _ => None,
    }
}

#[inline]
fn bigram_plane(a: u8, b: u8) -> Option<usize> {
    if (a.is_ascii_lowercase() || a.is_ascii_digit()) && (b.is_ascii_lowercase() || b.is_ascii_digit()) {
        let h = ((a as usize).wrapping_mul(37) ^ (b as usize).wrapping_mul(17)) % 24;
        Some(40 + h)
    } else {
        None
    }
}

impl BitSlicedFilter {
    pub fn build(corpus: &M0Corpus) -> Self {
        let num_names = corpus.unique_folded_names;
        let words = num_names.div_ceil(64);
        let mut planes = vec![0u64; 64 * words];

        for nid in 0..num_names {
            let bytes = corpus.name_slice(nid);
            let w = nid >> 6;
            let bit = 1u64 << (nid & 63);
            let mut prev = 0u8;
            for (i, &b) in bytes.iter().enumerate() {
                if let Some(p) = char_plane(b) {
                    planes[p * words + w] |= bit;
                }
                if i > 0 {
                    if let Some(bp) = bigram_plane(prev, b) {
                        planes[bp * words + w] |= bit;
                    }
                }
                prev = b;
            }
        }
        Self {
            num_names,
            words,
            planes,
        }
    }

    pub fn required_planes(needle: &[u8]) -> Vec<usize> {
        let mut mask = 0u64;
        for (i, &b) in needle.iter().enumerate() {
            if let Some(p) = char_plane(b) {
                mask |= 1u64 << p;
            }
            if i > 0 {
                if let Some(bp) = bigram_plane(needle[i - 1], b) {
                    mask |= 1u64 << bp;
                }
            }
        }
        let mut out = Vec::new();
        while mask != 0 {
            let p = mask.trailing_zeros() as usize;
            out.push(p);
            mask &= mask - 1;
        }
        out
    }

    /// Parallel bit-sliced intersection + `memmem` verification on surviving names.
    pub fn search_names(
        &self,
        corpus: &M0Corpus,
        needle: &[u8],
        prefix_only: bool,
        pool: &rayon::ThreadPool,
    ) -> (Vec<u64>, usize, usize) {
        let req = Self::required_planes(needle);
        let finder = memmem::Finder::new(needle);
        let words = self.words;
        let mut out_bits = vec![0u64; words];

        let (candidates, matched): (usize, usize) = pool.install(|| {
            let chunk_words = (words / 32).max(256);
            out_bits
                .par_chunks_mut(chunk_words)
                .enumerate()
                .map(|(ci, out_chunk)| {
                    let base_w = ci * chunk_words;
                    let mut local_cand = 0usize;
                    let mut local_match = 0usize;
                    for (lw, out_w) in out_chunk.iter_mut().enumerate() {
                        let w = base_w + lw;
                        let mut bits = !0u64;
                        for &p in &req {
                            bits &= self.planes[p * words + w];
                            if bits == 0 {
                                break;
                            }
                        }
                        if bits == 0 {
                            continue;
                        }
                        let mut m = 0u64;
                        let mut rem = bits;
                        while rem != 0 {
                            let tz = rem.trailing_zeros() as usize;
                            rem &= rem - 1;
                            let nid = (w << 6) + tz;
                            if nid >= corpus.unique_folded_names {
                                break;
                            }
                            local_cand += 1;
                            let name = corpus.name_slice(nid);
                            let hit = if prefix_only {
                                name.starts_with(needle)
                            } else {
                                finder.find(name).is_some()
                            };
                            if hit {
                                m |= 1u64 << tz;
                                local_match += 1;
                            }
                        }
                        *out_w = m;
                    }
                    (local_cand, local_match)
                })
                .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
        });

        (out_bits, candidates, matched)
    }
}

/// Precomputed NUL-aligned chunk boundaries over `folded_arena` for parallel continuous SIMD `memmem`.
pub struct ArenaChunks {
    /// `(start_name_id, end_name_id)` ranges.
    pub ranges: Vec<(usize, usize)>,
}

impl ArenaChunks {
    pub fn build(corpus: &M0Corpus, num_chunks: usize) -> Self {
        let total = corpus.unique_folded_names;
        let num_chunks = num_chunks.max(1);
        let per = total.div_ceil(num_chunks);
        let mut ranges = Vec::with_capacity(num_chunks);
        let mut s = 0;
        while s < total {
            let e = (s + per).min(total);
            ranges.push((s, e));
            s = e;
        }
        Self { ranges }
    }

    /// Parallel continuous NEON-SIMD `memmem` over NUL-separated `folded_arena`,
    /// mapping hits back to `NameId` via forward pointer walk and jumping past each matched name.
    pub fn search_names_memmem(
        &self,
        corpus: &M0Corpus,
        needle: &[u8],
        prefix_only: bool,
        pool: &rayon::ThreadPool,
    ) -> (Vec<u64>, usize) {
        let words = corpus.unique_folded_names.div_ceil(64);
        let mut out_bits = vec![0u64; words];
        if needle.is_empty() {
            return (out_bits, 0);
        }

        // Partition `out_bits` at 64-name word boundaries so chunks never race on the same u64 word.
        let total_words = words;
        let chunk_words = (total_words / self.ranges.len().max(1)).max(64);

        let matched: usize = pool.install(|| {
            let finder = memmem::Finder::new(needle);
            let arena = &corpus.folded_arena;
            let offs = &corpus.folded_offs;
            let u_names = corpus.unique_folded_names;

            out_bits
                .par_chunks_mut(chunk_words)
                .enumerate()
                .map(|(ci, out_chunk)| {
                    let w_start = ci * chunk_words;
                    let n_start = w_start << 6;
                    if n_start >= u_names {
                        return 0usize;
                    }
                    let n_end = ((w_start + out_chunk.len()) << 6).min(u_names);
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

                        // Galloping / binary advance `cur_nid` so `offs[cur_nid] <= abs_hit < offs[cur_nid + 1]`.
                        if offs[cur_nid + 1] as usize <= abs_hit {
                            // Exponential gallop then binary search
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

                        let name_start = offs[cur_nid] as usize;
                        let name_end = offs[cur_nid + 1] as usize;

                        if !prefix_only || abs_hit == name_start {
                            let local_w = (cur_nid >> 6) - w_start;
                            out_chunk[local_w] |= 1u64 << (cur_nid & 63);
                            local_hits += 1;
                        }

                        // Jump straight past this name's NUL terminator!
                        pos = name_end;
                        cur_nid += 1;
                    }
                    local_hits
                })
                .sum()
        });

        (out_bits, matched)
    }
}

/// Top-down directory-tree `k`-bit mask propagation + entry bitset popcount
/// (measures end-to-end Match Path evaluation across all 14M entries).
pub fn eval_match_path_and(
    corpus: &M0Corpus,
    term_name_bitsets: &[Vec<u64>],
    negated_mask: u32,
    pool: &rayon::ThreadPool,
) -> (Vec<u64>, usize) {
    let k = term_name_bitsets.len();
    assert!(k <= 32);
    let pos_mask = ((1u32 << k) - 1) & !negated_mask;
    let num_dirs = corpus.dir_name_id.len();
    let num_entries = corpus.total_entries;

    // 1. Build compact per-name k-bit mask (u8 for <=8 terms, here u32)
    let u_names = corpus.unique_folded_names;
    let mut name_masks = vec![0u32; u_names];
    for (ti, bits) in term_name_bitsets.iter().enumerate() {
        let tbit = 1u32 << ti;
        for (w, &word) in bits.iter().enumerate() {
            let mut rem = word;
            while rem != 0 {
                let tz = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let nid = (w << 6) + tz;
                if nid < u_names {
                    name_masks[nid] |= tbit;
                }
            }
        }
    }

    // 2. Single linear top-down pass over DFS-ordered directories (parent < child always!)
    let mut dir_inherited = vec![0u32; num_dirs];
    for d in 1..num_dirs {
        let p = corpus.dir_parent[d] as usize;
        let nid = corpus.dir_name_id[d] as usize;
        dir_inherited[d] = dir_inherited[p] | name_masks[nid];
    }

    // 3. Parallel entry evaluation into packed bitset (14M bits = 1.75 MB!)
    let entry_words = num_entries.div_ceil(64);
    let mut result_bits = vec![0u64; entry_words];

    let total_hits: usize = pool.install(|| {
        let chunk_words = (entry_words / 32).max(512);
        result_bits
            .par_chunks_mut(chunk_words)
            .enumerate()
            .map(|(ci, out_chunk)| {
                let w_start = ci * chunk_words;
                let mut hits = 0usize;
                for (lw, out_w) in out_chunk.iter_mut().enumerate() {
                    let e_base = (w_start + lw) << 6;
                    let e_lim = (e_base + 64).min(num_entries);
                    let mut acc = 0u64;
                    for i in e_base..e_lim {
                        let pdir = corpus.entry_parent_dir[i] as usize;
                        let nid = corpus.entry_name_id[i] as usize;
                        let m = dir_inherited[pdir] | name_masks[nid];
                        if (m & pos_mask) == pos_mask && (m & negated_mask) == 0 {
                            acc |= 1u64 << (i - e_base);
                        }
                    }
                    *out_w = acc;
                    hits += acc.count_ones() as usize;
                }
                hits
            })
            .sum()
    });

    (result_bits, total_hits)
}

pub fn run_milestone_0(root: &str) {
    println!("============================================================");
    println!("GLINT MILESTONE 0 — REAL CORPUS & SIMD MICROBENCHMARK");
    println!("Root: {root}");
    println!("============================================================");

    // 1. Parallel getattrlistbulk(2) scan
    let t0 = Instant::now();
    let walk = walk::scan_root(root.as_bytes(), 8).expect("scan_root failed");
    let walk_elapsed = t0.elapsed();

    let t1 = Instant::now();
    let corpus = M0Corpus::from_walk(&walk);
    let build_elapsed = t1.elapsed();
    let skipped_dirs = walk.stats.eperm_dirs + walk.stats.emfile_dirs + walk.stats.other_err_dirs;
    let dataless_dirs_skipped = walk.stats.dataless_dirs_skipped;
    let empty_dirs_fast_skipped = walk.stats.empty_dirs_fast_skipped;
    drop(walk);

    let entries_per_sec = corpus.total_entries as f64 / walk_elapsed.as_secs_f64();
    println!("\n[1] SCAN & CORPUS STATS");
    println!(
        "  getattrlistbulk walk : {:.2} s  ({:.0} entries/sec)",
        walk_elapsed.as_secs_f64(),
        entries_per_sec
    );
    println!("  DFS + intern build   : {:.2} s", build_elapsed.as_secs_f64());
    println!("  Total entries        : {}", corpus.total_entries);
    println!(
        "    Files / Dirs / Lnk : {} / {} / {}",
        corpus.total_files, corpus.total_dirs, corpus.total_links
    );
    println!(
        "    Hidden / Dataless  : {} / {}",
        corpus.total_hidden, corpus.total_dataless
    );
    println!(
        "    Skipped / DL-dirs / Fast-empty : {} / {} / {}",
        skipped_dirs, dataless_dirs_skipped, empty_dirs_fast_skipped
    );
    println!("  Max tree depth       : {}", corpus.max_depth);
    println!(
        "  Unique raw names     : {} ({:.1}% of entries)",
        corpus.unique_raw_names,
        100.0 * corpus.unique_raw_names as f64 / corpus.total_entries.max(1) as f64
    );
    println!(
        "  Unique folded names  : {} ({:.1}% of entries)",
        corpus.unique_folded_names,
        100.0 * corpus.unique_folded_names as f64 / corpus.total_entries.max(1) as f64
    );
    println!(
        "  RAW_IN_FOLDED share  : {:.1}% ({} names need no raw copy)",
        100.0 * corpus.raw_in_folded_count as f64 / corpus.unique_raw_names.max(1) as f64,
        corpus.raw_in_folded_count
    );
    println!(
        "  Non-ASCII names      : {} ({:.2}%)",
        corpus.non_ascii_names,
        100.0 * corpus.non_ascii_names as f64 / corpus.unique_raw_names.max(1) as f64
    );
    let folded_mb = corpus.folded_arena.len() as f64 / (1024.0 * 1024.0);
    let raw_mb = corpus.raw_arena_bytes as f64 / (1024.0 * 1024.0);
    let est_entry_cols_mb = (corpus.total_entries as f64 * 25.0) / (1024.0 * 1024.0); // name_id(4)+parent(4)+size(8)+mtime(4)+crtime(4)+flags(1)
    let est_dir_cols_mb = (corpus.dir_name_id.len() as f64 * 20.0) / (1024.0 * 1024.0);
    let est_total_mmap_mb = folded_mb + raw_mb + est_entry_cols_mb + est_dir_cols_mb;
    println!("  Folded arena         : {:.2} MiB", folded_mb);
    println!("  Raw-diff arena       : {:.2} MiB", raw_mb);
    println!(
        "  Est. mmap snapshot   : {:.1} MiB ({:.1} B/entry)  |  2x scale (~{}M): {:.1} MiB",
        est_total_mmap_mb,
        (est_total_mmap_mb * 1024.0 * 1024.0) / corpus.total_entries.max(1) as f64,
        (corpus.total_entries * 2) / 1_000_000,
        est_total_mmap_mb * 2.0
    );

    // 2. Build 64-plane bit-sliced filter
    let t_bs = Instant::now();
    let bit_sliced = BitSlicedFilter::build(&corpus);
    let bs_mb = (bit_sliced.planes.len() * 8) as f64 / (1024.0 * 1024.0);
    println!(
        "  64-plane bit-sliced  : {:.2} MiB (built in {:.2} s)",
        bs_mb,
        t_bs.elapsed().as_secs_f64()
    );

    // 3. Thread scaling benchmark for continuous SIMD memmem on real folded arena
    println!("\n[2] THREAD SCALING — CONTINUOUS SIMD memmem ON REAL FOLDED ARENA (needle=\"scansnap\")");
    for &threads in &[1usize, 4, 6, 8, 12, 18] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .start_handler(|_| {
                let _ = set_user_interactive_qos();
            })
            .build()
            .unwrap();
        let chunks = ArenaChunks::build(&corpus, threads * 4);
        // Warmup
        let _ = chunks.search_names_memmem(&corpus, b"scansnap", false, &pool);
        let mut times = Vec::new();
        let mut hits = 0;
        for _ in 0..9 {
            let t = Instant::now();
            let (_, h) = chunks.search_names_memmem(&corpus, b"scansnap", false, &pool);
            times.push(t.elapsed().as_secs_f64() * 1000.0);
            hits = h;
        }
        times.sort_by(|a, b| a.total_cmp(b));
        println!(
            "  {:2} threads : p50 = {:6.2} ms  min = {:6.2} ms  (matched names: {}, {:.1} GB/s)",
            threads,
            times[times.len() / 2],
            times[0],
            hits,
            (corpus.folded_arena.len() as f64 / 1e9) / (times[times.len() / 2] / 1000.0)
        );
    }

    // Use 6 P-core pool (or 8) for head-to-head comparison
    let best_threads = 6;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(best_threads)
        .start_handler(|_| {
            let _ = set_user_interactive_qos();
        })
        .build()
        .unwrap();
    let chunks = ArenaChunks::build(&corpus, best_threads * 4);

    // 4. Head-to-head: Continuous SIMD memmem vs 64-plane Bit-Sliced Prefilter
    println!("\n[3] HEAD-TO-HEAD: CONTINUOUS SIMD memmem vs 64-PLANE BIT-SLICED ({best_threads} P-core threads)");
    println!(
        "  {:<22} | {:>9} | {:>9} | {:>10} | {:>10}",
        "Needle", "memmem ms", "bitslc ms", "BS cands", "Name hits"
    );
    let needles: &[(&str, bool)] = &[
        ("scansnap", false),
        ("scansnap", true), // prefix (/ScanSnap)
        ("readme", false),
        (".nib", false),
        ("e", false),
        ("developer", false),
        ("library", false),
        ("italian", false),
        ("contents", false),
        ("resources", false),
        ("scansnap online", false),
    ];

    for &(needle, prefix) in needles {
        let nb = needle.as_bytes();
        // memmem
        let _ = chunks.search_names_memmem(&corpus, nb, prefix, &pool);
        let mut mm_t = Vec::new();
        let mut mm_hits = 0;
        for _ in 0..7 {
            let t = Instant::now();
            let (_, h) = chunks.search_names_memmem(&corpus, nb, prefix, &pool);
            mm_t.push(t.elapsed().as_secs_f64() * 1000.0);
            mm_hits = h;
        }
        mm_t.sort_by(|a, b| a.total_cmp(b));

        // bit-sliced
        let _ = bit_sliced.search_names(&corpus, nb, prefix, &pool);
        let mut bs_t = Vec::new();
        let mut bs_cands = 0;
        let mut bs_hits = 0;
        for _ in 0..7 {
            let t = Instant::now();
            let (_, c, h) = bit_sliced.search_names(&corpus, nb, prefix, &pool);
            bs_t.push(t.elapsed().as_secs_f64() * 1000.0);
            bs_cands = c;
            bs_hits = h;
        }
        bs_t.sort_by(|a, b| a.total_cmp(b));
        assert_eq!(mm_hits, bs_hits, "mismatch for {needle} (prefix={prefix})");

        let label = if prefix {
            format!("/{needle}")
        } else {
            needle.to_string()
        };
        println!(
            "  {:<22} | {:>9.2} | {:>9.2} | {:>10} | {:>10}",
            label,
            mm_t[3],
            bs_t[3],
            bs_cands,
            mm_hits
        );
    }

    // 5. Incremental Term Cache benchmark (`s` -> `scansnap`)
    println!("\n[4] INCREMENTAL TERM CACHE TYPING SEQUENCE (s -> scansnap)");
    let seq = ["s", "sc", "sca", "scan", "scans", "scansn", "scansna", "scansnap"];
    let mut prev_bits: Option<Vec<u64>> = None;
    for s in seq {
        let nb = s.as_bytes();
        let t = Instant::now();
        let (bits, hits) = if let Some(prev) = &prev_bits {
            let finder = memmem::Finder::new(nb);
            let mut next = vec![0u64; prev.len()];
            let mut h = 0usize;
            for (w, &word) in prev.iter().enumerate() {
                let mut rem = word;
                let mut acc = 0u64;
                while rem != 0 {
                    let tz = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    let nid = (w << 6) + tz;
                    if nid < corpus.unique_folded_names && finder.find(corpus.name_slice(nid)).is_some() {
                        acc |= 1u64 << tz;
                        h += 1;
                    }
                }
                next[w] = acc;
            }
            (next, h)
        } else {
            chunks.search_names_memmem(&corpus, nb, false, &pool)
        };
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        println!("  typed {:<10} -> {:6.3} ms  ({} unique names)", s, ms, hits);
        prev_bits = Some(bits);
    }

    // 6. End-to-End Match Path (Name scan + Dir-tree mask propagation + Entry bitset across ALL entries)
    println!("\n[5] END-TO-END MATCH PATH (ALL {} ENTRIES, top-down dir-mask + entry bitset)", corpus.total_entries);
    println!(
        "  {:<26} | {:>9} | {:>9} | {:>9} | {:>10}",
        "Query", "Names ms", "Tree ms", "Total ms", "Entry hits"
    );
    let queries: &[(&str, &[(&str, bool)], u32)] = &[
        ("ScanSnap README", &[("scansnap", false), ("readme", false)], 0),
        ("/ScanSnap README", &[("scansnap", true), ("readme", false)], 0),
        (".nib", &[(".nib", false)], 0),
        ("ScanSnap README .nib", &[("scansnap", false), ("readme", false), (".nib", false)], 0),
        ("!Italian .nib", &[("italian", false), (".nib", false)], 0b01),
        ("\"ScanSnap Online\"", &[("scansnap online", false)], 0),
        ("developer", &[("developer", false)], 0),
        ("Library", &[("library", false)], 0),
        ("e", &[("e", false)], 0),
    ];

    for &(qlabel, terms, neg_mask) in queries {
        let mut name_ms_runs = Vec::new();
        let mut tree_ms_runs = Vec::new();
        let mut entry_hits = 0;

        for _ in 0..5 {
            let t_n = Instant::now();
            let mut bitsets = Vec::with_capacity(terms.len());
            for &(term, prefix) in terms {
                let (b, _, _) = bit_sliced.search_names(&corpus, term.as_bytes(), prefix, &pool);
                bitsets.push(b);
            }
            let n_ms = t_n.elapsed().as_secs_f64() * 1000.0;

            let t_tr = Instant::now();
            let (_ebits, eh) = eval_match_path_and(&corpus, &bitsets, neg_mask, &pool);
            let tr_ms = t_tr.elapsed().as_secs_f64() * 1000.0;

            name_ms_runs.push(n_ms);
            tree_ms_runs.push(tr_ms);
            entry_hits = eh;
        }
        name_ms_runs.sort_by(|a, b| a.total_cmp(b));
        tree_ms_runs.sort_by(|a, b| a.total_cmp(b));
        let n_p50 = name_ms_runs[2];
        let tr_p50 = tree_ms_runs[2];
        println!(
            "  {:<26} | {:>9.2} | {:>9.2} | {:>9.2} | {:>10}",
            qlabel,
            n_p50,
            tr_p50,
            n_p50 + tr_p50,
            entry_hits
        );
    }

    // 7. Simulated 2x Scale (~28-30M entries) check!
    println!("\n[6] 2x SCALE PROJECTION (~{}M entries, doubled folded arena)", (corpus.total_entries * 2) / 1_000_000);
    let mut doubled_arena = Vec::with_capacity(corpus.folded_arena.len() * 2);
    doubled_arena.extend_from_slice(&corpus.folded_arena);
    doubled_arena.extend_from_slice(&corpus.folded_arena);
    let t_2x = Instant::now();
    let finder = memmem::Finder::new(b"scansnap");
    let chunk_sz = doubled_arena.len().div_ceil(best_threads * 4);
    let hits_2x: usize = pool.install(|| {
        doubled_arena
            .par_chunks(chunk_sz)
            .map(|ch| finder.find_iter(ch).count())
            .sum()
    });
    println!(
        "  2x folded arena ({:.1} MiB) parallel SIMD memmem: {:.2} ms ({} hits)",
        doubled_arena.len() as f64 / (1024.0 * 1024.0),
        t_2x.elapsed().as_secs_f64() * 1000.0,
        hits_2x
    );
}
