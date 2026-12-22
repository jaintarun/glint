//! `GLT1` immutable, 16 KiB-aligned, zero-copy `mmap` columnar snapshot format.
//!
//! Layout highlights (Gate 0 hardened for 14M -> 30M+ entries):
//! - Unified unique-name dictionary deduped by raw bytes and sorted by `(folded, raw)`.
//!   - `NameId` is directly the case-insensitive Name sort rank.
//!   - Prefix / exact queries binary-search `folded_arena` in `O(log U)`.
//!   - `RAW_IN_FOLDED` flag avoids duplicating raw bytes when `raw == folded`.
//! - 64-plane bit-sliced transposed filter:
//!   - 0..26:  'a'..='z'
//!   - 26..36: '0'..='9'
//!   - 36..40: '.', '_', '-', ' '
//!   - 40:     has non-ASCII byte (>= 0x80)
//!   - 41:     has other ASCII punctuation
//!   - 42..64: 22 hashed adjacent ASCII alnum 2-gram buckets
//! - CSR postings (`name_id -> sorted entry indices`): drives both sub-ms selective queries
//!   AND zero-sort precomputed Name ordering across millions of hits.
//! - DFS-ordered directory blocks sorted component-wise by `(folded, raw)`:
//!   - Every folder's direct children are `dir_start[d]..dir_start[d+1]`.
//!   - Every folder's entire subtree is `dir_start[d]..dir_end[d]`.
//!   - Default entry order IS component-wise Path sort.
//! - Compact `u32` + sorted overflow columns for `size`, `mtime`, `crtime` (no 2038 cliff).

use std::cmp::Ordering;
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use memmap2::Mmap;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::fold::{FOLD_VERSION, fold_into};
use crate::walk::{KIND_DIR, NONE, WalkResult};

pub const MAGIC: &[u8; 4] = b"GLT1";
pub const FORMAT_VERSION: u32 = 2;
pub const PAGE_ALIGN: usize = 16 * 1024; // Apple Silicon 16 KiB native page size
pub const NUM_PLANES: usize = 64;
pub const RAW_IN_FOLDED_BIT: u32 = 1 << 31;
pub const EXT_LONG_FALLBACK: u16 = u16::MAX;
pub const MAX_INTERNED_EXT_LEN: usize = 8;

/// Directory listing coverage flags persisted in `Sec::DirFlags`.
pub const DIR_FLAG_INCOMPLETE: u8 = 1 << 0;
pub const DIR_FLAG_EPERM: u8 = 1 << 1;

const HEADER_SIZE: usize = 384; // 128-byte core header + 256-byte plane_popcounts ([u32; 64])
const NUM_SECTIONS: usize = 28;
const TOC_ENTRY_SIZE: usize = 16; // offset: u64, len: u64
const FOOTER_MAGIC: &[u8; 4] = b"GL1E";

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug)]
#[repr(usize)]
enum Sec {
    FoldedArena = 0,
    FoldedOffs = 1,
    RawArena = 2,
    RawRefs = 3,
    BitPlanes = 4,
    NameExtId = 5,
    ExtArena = 6,
    ExtOffs = 7,
    PostingsOff = 8,
    Postings = 9,
    DirParent = 10,
    DirNameId = 11,
    DirSelfEntry = 12,
    DirStart = 13,
    DirEnd = 14,
    DirSubtreeDirEnd = 15,
    DirInode = 16,
    SelfToDir = 17,
    EntryNameId = 18,
    EntryFlags = 19,
    EntrySizeLo = 20,
    EntrySizeOvf = 21,
    EntryMtimeLo = 22,
    EntryMtimeOvf = 23,
    EntryCrtimeLo = 24,
    EntryCrtimeOvf = 25,
    DirFlags = 26,
    InodeToDir = 27,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SnapshotHeader {
    pub version: u32,
    pub num_entries: u32,
    pub num_dirs: u32,
    pub num_names: u32,
    pub num_planes: u32,
    pub num_exts: u32,
    pub fold_version: u16,
    pub ext_table_truncated: bool,
    pub fsevent_id: u64,
    pub generation: u64,
    pub volume_uuid: [u8; 16],
}

#[derive(Clone, Copy, Debug, Default)]
struct SectionSpan {
    offset: usize,
    len: usize,
}

enum Backing {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl Backing {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Backing::Mmap(m) => m.as_ref(),
            Backing::Owned(v) => v.as_slice(),
        }
    }
}

/// Zero-copy read-only view over a `GLT1` snapshot (either `mmap`'d from disk or owned in RAM).
pub struct Snapshot {
    backing: Backing,
    pub header: SnapshotHeader,
    sections: [SectionSpan; NUM_SECTIONS],
    pub plane_words: usize,
    /// Per-plane population count (computed once on open for rarest-plane-first intersection).
    pub plane_popcounts: [u32; NUM_PLANES],
}

// Helper for POD aligned slice casts with full bounds & alignment verification at open time.
#[inline]
fn validate_slice<T: Copy>(buf: &[u8], span: SectionSpan, expected_elems: Option<usize>) -> io::Result<()> {
    let end = span
        .offset
        .checked_add(span.len)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "section offset overflow"))?;
    if end > buf.len() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "section out of bounds"));
    }
    let sz = std::mem::size_of::<T>();
    let align = std::mem::align_of::<T>();
    if span.len % sz != 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "section length not multiple of elem size"));
    }
    if (buf.as_ptr() as usize + span.offset) % align != 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "section misaligned"));
    }
    if let Some(exp) = expected_elems {
        if span.len / sz != exp {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("section elem count mismatch: expected {exp}, got {}", span.len / sz),
            ));
        }
    }
    Ok(())
}

#[inline]
unsafe fn slice_pod<T: Copy>(buf: &[u8], span: SectionSpan) -> &[T] {
    let count = span.len / std::mem::size_of::<T>();
    if count == 0 {
        return &[];
    }
    let ptr = unsafe { buf.as_ptr().add(span.offset) as *const T };
    unsafe { std::slice::from_raw_parts(ptr, count) }
}

impl Snapshot {
    /// Load and strictly validate a `GLT1` snapshot file via read-only `mmap`.
    /// Runs full structural verification so malformed files are always rejected without panics.
    pub fn open_mmap(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let snap = Self::from_backing(Backing::Mmap(mmap), true)?;
        snap.advise_hot_sections();
        Ok(snap)
    }

    /// Fast open for already-verified, atomically-published private snapshots:
    /// validates header/TOC/bounds/alignment and hints hot sections with `MADV_WILLNEED`
    /// without re-scanning all 13.6M entry payloads.
    pub fn open_mmap_trusted(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let snap = Self::from_backing(Backing::Mmap(mmap), false)?;
        snap.advise_hot_sections();
        Ok(snap)
    }

    /// Parse and strictly validate a `GLT1` snapshot from an in-memory byte buffer.
    pub fn from_bytes(bytes: Vec<u8>) -> io::Result<Self> {
        Self::from_backing(Backing::Owned(bytes), true)
    }

    fn advise_hot_sections(&self) {
        if let Backing::Mmap(ref m) = self.backing {
            for sec in [
                Sec::BitPlanes,
                Sec::DirStart,
                Sec::DirEnd,
                Sec::DirParent,
                Sec::DirNameId,
            ] {
                let sp = self.sections[sec as usize];
                if sp.len > 0 {
                    let _ = m.advise_range(memmap2::Advice::WillNeed, sp.offset, sp.len);
                }
            }
        }
    }

    fn from_backing(backing: Backing, deep_validate: bool) -> io::Result<Self> {
        let buf = backing.as_bytes();
        let toc_end = HEADER_SIZE + NUM_SECTIONS * TOC_ENTRY_SIZE;
        let min_hdr = toc_end + 8;
        if buf.len() < min_hdr {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "snapshot too small"));
        }
        if &buf[0..4] != MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad GLT1 magic"));
        }
        let footer_off = buf.len() - 8;
        if &buf[footer_off..footer_off + 4] != FOOTER_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad GLT1 footer magic"));
        }
        let stored_len_lo = u32::from_le_bytes(buf[footer_off + 4..footer_off + 8].try_into().unwrap());
        if stored_len_lo != (buf.len() as u32) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "footer length mismatch"));
        }

        let r16 = |o: usize| u16::from_le_bytes(buf[o..o + 2].try_into().unwrap());
        let r32 = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
        let r64 = |o: usize| u64::from_le_bytes(buf[o..o + 8].try_into().unwrap());

        let version = r32(4);
        if version != FORMAT_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported GLT1 version {version} (expected {FORMAT_VERSION})"),
            ));
        }

        let mut volume_uuid = [0u8; 16];
        volume_uuid.copy_from_slice(&buf[48..64]);

        let header = SnapshotHeader {
            version,
            num_entries: r32(8),
            num_dirs: r32(12),
            num_names: r32(16),
            num_planes: r32(20),
            num_exts: r32(24),
            fold_version: r16(28),
            ext_table_truncated: buf[30] != 0,
            fsevent_id: r64(32),
            generation: r64(40),
            volume_uuid,
        };

        if header.num_planes as usize != NUM_PLANES {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "unexpected plane count"));
        }
        if header.fold_version != FOLD_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported fold_version {} (expected {FOLD_VERSION})",
                    header.fold_version
                ),
            ));
        }
        if header.num_dirs == 0 || header.num_names == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "empty dirs or names table"));
        }

        let mut plane_popcounts = [0u32; NUM_PLANES];
        for p in 0..NUM_PLANES {
            plane_popcounts[p] = r32(128 + p * 4);
        }

        let mut sections = [SectionSpan::default(); NUM_SECTIONS];
        for i in 0..NUM_SECTIONS {
            let to = HEADER_SIZE + i * TOC_ENTRY_SIZE;
            let off_u64 = r64(to);
            let len_u64 = r64(to + 8);
            let offset = usize::try_from(off_u64)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "section offset overflow"))?;
            let len = usize::try_from(len_u64)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "section len overflow"))?;
            let end = offset
                .checked_add(len)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "section span overflow"))?;
            if len > 0 && (offset < toc_end || end > footer_off) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "section overlaps header/TOC or footer",
                ));
            }
            sections[i] = SectionSpan { offset, len };
        }

        // Verify non-overlapping sections
        let mut non_empty: Vec<(usize, usize)> = sections
            .iter()
            .filter(|s| s.len > 0)
            .map(|s| (s.offset, s.offset + s.len))
            .collect();
        non_empty.sort_unstable();
        for w in non_empty.windows(2) {
            if w[0].1 > w[1].0 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "overlapping GLT1 sections"));
            }
        }

        let n_entries = header.num_entries as usize;
        let n_dirs = header.num_dirs as usize;
        let n_names = header.num_names as usize;
        let n_exts = header.num_exts as usize;
        let plane_words = n_names.div_ceil(64);

        validate_slice::<u8>(buf, sections[Sec::FoldedArena as usize], None)?;
        validate_slice::<u32>(buf, sections[Sec::FoldedOffs as usize], Some(n_names + 1))?;
        validate_slice::<u8>(buf, sections[Sec::RawArena as usize], None)?;
        validate_slice::<u32>(buf, sections[Sec::RawRefs as usize], Some(n_names))?;
        validate_slice::<u64>(buf, sections[Sec::BitPlanes as usize], Some(NUM_PLANES * plane_words))?;
        validate_slice::<u16>(buf, sections[Sec::NameExtId as usize], Some(n_names))?;
        validate_slice::<u8>(buf, sections[Sec::ExtArena as usize], None)?;
        validate_slice::<u32>(buf, sections[Sec::ExtOffs as usize], Some(n_exts + 1))?;
        validate_slice::<u32>(buf, sections[Sec::PostingsOff as usize], Some(n_names + 1))?;
        validate_slice::<u32>(buf, sections[Sec::Postings as usize], Some(n_entries))?;
        validate_slice::<u32>(buf, sections[Sec::DirParent as usize], Some(n_dirs))?;
        validate_slice::<u32>(buf, sections[Sec::DirNameId as usize], Some(n_dirs))?;
        validate_slice::<u32>(buf, sections[Sec::DirSelfEntry as usize], Some(n_dirs))?;
        validate_slice::<u32>(buf, sections[Sec::DirStart as usize], Some(n_dirs + 1))?;
        validate_slice::<u32>(buf, sections[Sec::DirEnd as usize], Some(n_dirs))?;
        validate_slice::<u32>(buf, sections[Sec::DirSubtreeDirEnd as usize], Some(n_dirs))?;
        validate_slice::<u64>(buf, sections[Sec::DirInode as usize], Some(n_dirs))?;
        validate_slice::<[u32; 2]>(buf, sections[Sec::SelfToDir as usize], None)?;
        validate_slice::<u32>(buf, sections[Sec::EntryNameId as usize], Some(n_entries))?;
        validate_slice::<u8>(buf, sections[Sec::EntryFlags as usize], Some(n_entries))?;
        validate_slice::<u32>(buf, sections[Sec::EntrySizeLo as usize], Some(n_entries))?;
        validate_slice::<[u64; 2]>(buf, sections[Sec::EntrySizeOvf as usize], None)?;
        validate_slice::<u32>(buf, sections[Sec::EntryMtimeLo as usize], Some(n_entries))?;
        validate_slice::<[i64; 2]>(buf, sections[Sec::EntryMtimeOvf as usize], None)?;
        validate_slice::<u32>(buf, sections[Sec::EntryCrtimeLo as usize], Some(n_entries))?;
        validate_slice::<[i64; 2]>(buf, sections[Sec::EntryCrtimeOvf as usize], None)?;
        validate_slice::<u8>(buf, sections[Sec::DirFlags as usize], Some(n_dirs))?;
        validate_slice::<[u64; 2]>(buf, sections[Sec::InodeToDir as usize], None)?;

        let snap = Self {
            backing,
            header,
            sections,
            plane_words,
            plane_popcounts,
        };

        // Always verify cheap endpoint invariants
        let fa_len = snap.folded_arena().len();
        let fo = snap.folded_offs();
        if fo[0] != 0 || fo[n_names] as usize > fa_len {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "folded_offs OOB"));
        }
        let po = snap.postings_off();
        if po[0] != 0 || po[n_names] as usize != n_entries {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "postings_off mismatch"));
        }
        let ds = snap.dir_start();
        if ds[0] != 0 || ds[n_dirs] as usize != n_entries {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "dir_start endpoints invalid"));
        }

        if deep_validate {
            snap.validate_deep()?;
        }
        Ok(snap)
    }

    /// Deep structural verification of every GLT1 invariant (prevents panics, infinite loops,
    /// or corrupted query results on damaged/untrusted snapshot files).
    pub fn validate_deep(&self) -> io::Result<()> {
        let inv = |msg: &'static str| io::Error::new(io::ErrorKind::InvalidData, msg);
        let n_entries = self.num_entries();
        let n_dirs = self.num_dirs();
        let n_names = self.num_names();
        let n_exts = self.header.num_exts as usize;

        // 1. Folded dictionary offsets: strictly increasing + NUL terminated
        let fa = self.folded_arena();
        let fo = self.folded_offs();
        if fo[0] != 0 || fo[n_names] as usize > fa.len() {
            return Err(inv("folded_offs endpoint OOB"));
        }
        let fo_bad = (0..n_names).into_par_iter().any(|i| {
            let s = fo[i] as usize;
            let e = fo[i + 1] as usize;
            e <= s || e > fa.len() || fa[e - 1] != 0
        });
        if fo_bad {
            return Err(inv("folded_offs not strictly increasing or missing NUL"));
        }

        // 2. Raw name references bounded inside raw_arena
        let ra = self.raw_arena();
        let rr = self.raw_refs();
        let rr_bad = rr.par_iter().any(|&r| {
            if r & RAW_IN_FOLDED_BIT != 0 {
                false
            } else {
                let off = r as usize;
                if off + 2 > ra.len() {
                    return true;
                }
                let rlen = u16::from_le_bytes([ra[off], ra[off + 1]]) as usize;
                off + 2 + rlen > ra.len()
            }
        });
        if rr_bad {
            return Err(inv("raw_refs out of raw_arena bounds"));
        }

        // 3. Bit-plane padding bits above n_names must be zero
        if self.plane_words > 0 {
            let rem = n_names & 63;
            let pad_mask = if rem == 0 { 0u64 } else { !((1u64 << rem) - 1) };
            if pad_mask != 0 {
                for p in 0..NUM_PLANES {
                    let sl = self.plane_slice(p);
                    if sl[self.plane_words - 1] & pad_mask != 0 {
                        return Err(inv("bit-plane has dirty padding bits"));
                    }
                }
            }
        }

        // 4. Extensions & name_ext_id
        let ea = self.ext_arena();
        let eo = self.ext_offs();
        if eo[0] != 0 || eo[n_exts] as usize > ea.len() {
            return Err(inv("ext_offs endpoint OOB"));
        }
        for i in 0..n_exts {
            if eo[i] > eo[i + 1] || eo[i + 1] as usize > ea.len() {
                return Err(inv("ext_offs non-monotonic"));
            }
        }
        let ne_bad = self
            .name_ext_ids()
            .par_iter()
            .any(|&eid| eid != EXT_LONG_FALLBACK && (eid as usize) >= n_exts);
        if ne_bad {
            return Err(inv("name_ext_id out of range"));
        }

        // 5. CSR postings monotonic + bounded entry IDs
        let po = self.postings_off();
        if po[0] != 0 || po[n_names] as usize != n_entries {
            return Err(inv("postings_off endpoints invalid"));
        }
        let po_bad = (0..n_names).into_par_iter().any(|i| po[i] > po[i + 1]);
        if po_bad {
            return Err(inv("postings_off non-monotonic"));
        }
        let p_bad = self
            .postings()
            .par_iter()
            .any(|&e| (e as usize) >= n_entries);
        if p_bad {
            return Err(inv("posting entry_id OOB"));
        }

        // 6. Directories: acyclic parent[d] < d, valid name_id, monotonic dir_start, forward subtree jumps
        let dp = self.dir_parent();
        let dn = self.dir_name_id();
        let dse = self.dir_self_entry();
        let ds = self.dir_start();
        let de = self.dir_end();
        let dsub = self.dir_subtree_dir_end();
        if dp[0] != 0 {
            return Err(inv("root dir_parent != 0"));
        }
        if ds[0] != 0 || ds[n_dirs] as usize != n_entries {
            return Err(inv("dir_start endpoints invalid"));
        }
        let dir_bad = (0..n_dirs).into_par_iter().any(|d| {
            let parent_bad = if d == 0 { dp[0] != 0 } else { (dp[d] as usize) >= d };
            if parent_bad {
                return true;
            }
            let name_bad = (dn[d] as usize) >= n_names;
            let self_bad = dse[d] != NONE && (dse[d] as usize) >= n_entries;
            let s = ds[d] as usize;
            let next_s = ds[d + 1] as usize;
            let e = de[d] as usize;
            let sub = dsub[d] as usize;
            let range_bad = s > next_s || next_s > e || e > n_entries;
            let sub_bad = sub <= d || sub > n_dirs;
            let parent_sub_bad = if d > 0 {
                let p = dp[d] as usize;
                e > (de[p] as usize) || sub > (dsub[p] as usize)
            } else {
                false
            };
            name_bad || self_bad || range_bad || sub_bad || parent_sub_bad
        });
        if dir_bad {
            return Err(inv("corrupt directory hierarchy or subtree intervals"));
        }

        // 7. self_to_dir & inode_to_dir sorted & bounded
        let s2d = self.self_to_dir();
        for (i, &[se, d]) in s2d.iter().enumerate() {
            if (se as usize) >= n_entries || (d as usize) >= n_dirs {
                return Err(inv("self_to_dir OOB"));
            }
            if i > 0 && s2d[i - 1][0] >= se {
                return Err(inv("self_to_dir not strictly sorted"));
            }
        }
        let i2d = self.inode_to_dir();
        for (i, &[ino, d]) in i2d.iter().enumerate() {
            if (d as usize) >= n_dirs {
                return Err(inv("inode_to_dir dir_id OOB"));
            }
            if i > 0 && i2d[i - 1][0] > ino {
                return Err(inv("inode_to_dir not sorted"));
            }
        }

        // 8. Entry name IDs bounded
        let en_bad = self
            .entry_name_id()
            .par_iter()
            .any(|&nid| (nid as usize) >= n_names);
        if en_bad {
            return Err(inv("entry_name_id OOB"));
        }

        // 9. Overflow tables strictly sorted & bounded
        let buf = self.backing.as_bytes();
        let sz_ovf: &[[u64; 2]] = unsafe { slice_pod(buf, self.sections[Sec::EntrySizeOvf as usize]) };
        for (i, &[idx, _]) in sz_ovf.iter().enumerate() {
            if (idx as usize) >= n_entries || (i > 0 && sz_ovf[i - 1][0] >= idx) {
                return Err(inv("size overflow table invalid"));
            }
        }
        let mt_ovf: &[[i64; 2]] = unsafe { slice_pod(buf, self.sections[Sec::EntryMtimeOvf as usize]) };
        for (i, &[idx, _]) in mt_ovf.iter().enumerate() {
            if idx < 0 || (idx as usize) >= n_entries || (i > 0 && mt_ovf[i - 1][0] >= idx) {
                return Err(inv("mtime overflow table invalid"));
            }
        }
        let ct_ovf: &[[i64; 2]] = unsafe { slice_pod(buf, self.sections[Sec::EntryCrtimeOvf as usize]) };
        for (i, &[idx, _]) in ct_ovf.iter().enumerate() {
            if idx < 0 || (idx as usize) >= n_entries || (i > 0 && ct_ovf[i - 1][0] >= idx) {
                return Err(inv("crtime overflow table invalid"));
            }
        }

        Ok(())
    }

    // --- Typed Zero-Copy Column Accessors ---

    #[inline]
    pub fn num_entries(&self) -> usize {
        self.header.num_entries as usize
    }

    #[inline]
    pub fn num_dirs(&self) -> usize {
        self.header.num_dirs as usize
    }

    #[inline]
    pub fn num_names(&self) -> usize {
        self.header.num_names as usize
    }

    #[inline]
    pub fn folded_arena(&self) -> &[u8] {
        let s = self.sections[Sec::FoldedArena as usize];
        &self.backing.as_bytes()[s.offset..s.offset + s.len]
    }

    #[inline]
    pub fn folded_offs(&self) -> &[u32] {
        unsafe { slice_pod::<u32>(self.backing.as_bytes(), self.sections[Sec::FoldedOffs as usize]) }
    }

    #[inline]
    pub fn raw_arena(&self) -> &[u8] {
        let s = self.sections[Sec::RawArena as usize];
        &self.backing.as_bytes()[s.offset..s.offset + s.len]
    }

    #[inline]
    pub fn raw_refs(&self) -> &[u32] {
        unsafe { slice_pod::<u32>(self.backing.as_bytes(), self.sections[Sec::RawRefs as usize]) }
    }

    #[inline]
    pub fn bit_planes(&self) -> &[u64] {
        unsafe { slice_pod::<u64>(self.backing.as_bytes(), self.sections[Sec::BitPlanes as usize]) }
    }

    #[inline]
    pub fn plane_slice(&self, plane: usize) -> &[u64] {
        let base = plane * self.plane_words;
        &self.bit_planes()[base..base + self.plane_words]
    }

    #[inline]
    pub fn name_ext_ids(&self) -> &[u16] {
        unsafe { slice_pod::<u16>(self.backing.as_bytes(), self.sections[Sec::NameExtId as usize]) }
    }

    #[inline]
    pub fn ext_arena(&self) -> &[u8] {
        let s = self.sections[Sec::ExtArena as usize];
        &self.backing.as_bytes()[s.offset..s.offset + s.len]
    }

    #[inline]
    pub fn ext_offs(&self) -> &[u32] {
        unsafe { slice_pod::<u32>(self.backing.as_bytes(), self.sections[Sec::ExtOffs as usize]) }
    }

    #[inline]
    pub fn postings_off(&self) -> &[u32] {
        unsafe { slice_pod::<u32>(self.backing.as_bytes(), self.sections[Sec::PostingsOff as usize]) }
    }

    #[inline]
    pub fn postings(&self) -> &[u32] {
        unsafe { slice_pod::<u32>(self.backing.as_bytes(), self.sections[Sec::Postings as usize]) }
    }

    #[inline]
    pub fn name_postings(&self, name_id: usize) -> &[u32] {
        let po = self.postings_off();
        &self.postings()[po[name_id] as usize..po[name_id + 1] as usize]
    }

    #[inline]
    pub fn dir_parent(&self) -> &[u32] {
        unsafe { slice_pod::<u32>(self.backing.as_bytes(), self.sections[Sec::DirParent as usize]) }
    }

    #[inline]
    pub fn dir_name_id(&self) -> &[u32] {
        unsafe { slice_pod::<u32>(self.backing.as_bytes(), self.sections[Sec::DirNameId as usize]) }
    }

    #[inline]
    pub fn dir_self_entry(&self) -> &[u32] {
        unsafe { slice_pod::<u32>(self.backing.as_bytes(), self.sections[Sec::DirSelfEntry as usize]) }
    }

    #[inline]
    pub fn dir_start(&self) -> &[u32] {
        unsafe { slice_pod::<u32>(self.backing.as_bytes(), self.sections[Sec::DirStart as usize]) }
    }

    #[inline]
    pub fn dir_end(&self) -> &[u32] {
        unsafe { slice_pod::<u32>(self.backing.as_bytes(), self.sections[Sec::DirEnd as usize]) }
    }

    #[inline]
    pub fn dir_subtree_dir_end(&self) -> &[u32] {
        unsafe { slice_pod::<u32>(self.backing.as_bytes(), self.sections[Sec::DirSubtreeDirEnd as usize]) }
    }

    #[inline]
    pub fn dir_inode(&self) -> &[u64] {
        unsafe { slice_pod::<u64>(self.backing.as_bytes(), self.sections[Sec::DirInode as usize]) }
    }

    #[inline]
    pub fn self_to_dir(&self) -> &[[u32; 2]] {
        unsafe { slice_pod::<[u32; 2]>(self.backing.as_bytes(), self.sections[Sec::SelfToDir as usize]) }
    }

    #[inline]
    pub fn entry_name_id(&self) -> &[u32] {
        unsafe { slice_pod::<u32>(self.backing.as_bytes(), self.sections[Sec::EntryNameId as usize]) }
    }

    #[inline]
    pub fn entry_flags(&self) -> &[u8] {
        let s = self.sections[Sec::EntryFlags as usize];
        &self.backing.as_bytes()[s.offset..s.offset + s.len]
    }

    #[inline]
    pub fn entry_size(&self, entry_idx: usize) -> u64 {
        let lo = unsafe { slice_pod::<u32>(self.backing.as_bytes(), self.sections[Sec::EntrySizeLo as usize]) };
        let v = lo[entry_idx];
        if v != u32::MAX {
            return v as u64;
        }
        let ovf = unsafe { slice_pod::<[u64; 2]>(self.backing.as_bytes(), self.sections[Sec::EntrySizeOvf as usize]) };
        if let Ok(pos) = ovf.binary_search_by_key(&(entry_idx as u64), |pair| pair[0]) {
            ovf[pos][1]
        } else {
            u32::MAX as u64
        }
    }

    #[inline]
    pub fn entry_mtime(&self, entry_idx: usize) -> i64 {
        let lo = unsafe { slice_pod::<u32>(self.backing.as_bytes(), self.sections[Sec::EntryMtimeLo as usize]) };
        let v = lo[entry_idx];
        if v != u32::MAX {
            return v as i64;
        }
        let ovf = unsafe { slice_pod::<[i64; 2]>(self.backing.as_bytes(), self.sections[Sec::EntryMtimeOvf as usize]) };
        if let Ok(pos) = ovf.binary_search_by_key(&(entry_idx as i64), |pair| pair[0]) {
            ovf[pos][1]
        } else {
            0
        }
    }

    #[inline]
    pub fn entry_crtime(&self, entry_idx: usize) -> i64 {
        let lo = unsafe { slice_pod::<u32>(self.backing.as_bytes(), self.sections[Sec::EntryCrtimeLo as usize]) };
        let v = lo[entry_idx];
        if v != u32::MAX {
            return v as i64;
        }
        let ovf = unsafe { slice_pod::<[i64; 2]>(self.backing.as_bytes(), self.sections[Sec::EntryCrtimeOvf as usize]) };
        if let Ok(pos) = ovf.binary_search_by_key(&(entry_idx as i64), |pair| pair[0]) {
            ovf[pos][1]
        } else {
            0
        }
    }

    /// Folded UTF-8 bytes of `name_id` (excludes trailing NUL).
    #[inline]
    pub fn folded_name(&self, name_id: usize) -> &[u8] {
        let offs = self.folded_offs();
        let s = offs[name_id] as usize;
        let e = offs[name_id + 1] as usize;
        &self.folded_arena()[s..e - 1]
    }

    /// Raw original-case bytes of `name_id`.
    #[inline]
    pub fn raw_name(&self, name_id: usize) -> &[u8] {
        let r = self.raw_refs()[name_id];
        if r & RAW_IN_FOLDED_BIT != 0 {
            return self.folded_name(name_id);
        }
        let off = r as usize;
        let ra = self.raw_arena();
        let len = u16::from_le_bytes([ra[off], ra[off + 1]]) as usize;
        &ra[off + 2..off + 2 + len]
    }

    /// Look up interned extension ID for a lowercase extension (without leading dot).
    pub fn lookup_ext_id(&self, ext_lower: &[u8]) -> Option<u16> {
        if ext_lower.is_empty() || ext_lower.len() > MAX_INTERNED_EXT_LEN {
            return None;
        }
        let arena = self.ext_arena();
        let offs = self.ext_offs();
        let n = self.header.num_exts as usize;
        // ext_table is sorted lexicographically (index 0 = "")
        let mut lo = 1usize;
        let mut hi = n;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let s = &arena[offs[mid] as usize..offs[mid + 1] as usize];
            match s.cmp(ext_lower) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return Some(mid as u16),
            }
        }
        None
    }

    /// Find the `dir_id` that owns direct child `entry_idx` via `O(log D)` binary search on `dir_start`.
    #[inline]
    pub fn parent_dir_of_entry(&self, entry_idx: usize) -> u32 {
        let ds = self.dir_start();
        let idx = ds.partition_point(|&s| (s as usize) <= entry_idx);
        idx.saturating_sub(1) as u32
    }

    /// If `entry_idx` is an expanded directory, return its `dir_id` via `O(log D)` binary search.
    #[inline]
    pub fn dir_id_for_entry(&self, entry_idx: u32) -> Option<u32> {
        let map = self.self_to_dir();
        map.binary_search_by_key(&entry_idx, |pair| pair[0])
            .ok()
            .map(|pos| map[pos][1])
    }

    /// Binary-search the sorted folded dictionary for exact range of `name_id`s whose folded name == `needle`.
    pub fn exact_folded_range(&self, needle: &[u8]) -> std::ops::Range<usize> {
        let n = self.num_names();
        let start = partition_point_names(self, n, |name| name < needle);
        let end = partition_point_names(self, n, |name| name <= needle);
        start..end
    }

    /// Binary-search the sorted folded dictionary for exact range of `name_id`s whose folded name starts with `prefix`.
    pub fn prefix_folded_range(&self, prefix: &[u8]) -> std::ops::Range<usize> {
        let n = self.num_names();
        if prefix.is_empty() {
            return 0..n;
        }
        let start = partition_point_names(self, n, |name| name < prefix);
        let end = partition_point_names(self, n, |name| name < prefix || name.starts_with(prefix));
        start..end
    }

    /// Reconstruct the full display path of `entry_idx` (e.g. `/Applications/.../AOUReadmeWnd.nib`)
    /// plus the split `(directory_path, filename)`.
    pub fn entry_path_parts(&self, entry_idx: usize) -> (String, String) {
        let filename = String::from_utf8_lossy(self.raw_name(self.entry_name_id()[entry_idx] as usize)).into_owned();
        let parent_dir = self.parent_dir_of_entry(entry_idx);
        let dir_path = self.dir_path(parent_dir);
        (dir_path, filename)
    }

    /// Reconstruct the display path of `dir_id` (e.g. `/` or `/Applications/ScanSnap...`).
    pub fn dir_path(&self, dir_id: u32) -> String {
        if dir_id == 0 {
            return "/".to_string();
        }
        let dp = self.dir_parent();
        let dn = self.dir_name_id();
        let mut segs: Vec<&[u8]> = Vec::with_capacity(16);
        let mut cur = dir_id as usize;
        while cur != 0 {
            segs.push(self.raw_name(dn[cur] as usize));
            cur = dp[cur] as usize;
        }
        segs.reverse();
        let total_len: usize = segs.iter().map(|s| s.len() + 1).sum();
        let mut out = Vec::with_capacity(total_len);
        for s in segs {
            out.push(b'/');
            out.extend_from_slice(s);
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    /// Resolve an absolute path to its `dir_id`: prefers exact raw match over folded match,
    /// and falls back to `std::fs::canonicalize` for macOS symlinks like `/tmp`, `/var`, `/etc`.
    pub fn lookup_dir_by_path(&self, abs_path: &str) -> Option<u32> {
        if let Some(d) = self.lookup_dir_exact_or_folded(abs_path) {
            return Some(d);
        }
        if let Ok(canon) = std::fs::canonicalize(abs_path) {
            if let Some(s) = canon.to_str() {
                if s != abs_path {
                    return self.lookup_dir_exact_or_folded(s);
                }
            }
        }
        None
    }

    fn lookup_dir_exact_or_folded(&self, abs_path: &str) -> Option<u32> {
        let trimmed = abs_path.trim_matches('/');
        if trimmed.is_empty() {
            return Some(0);
        }
        let mut cur_dir = 0u32;
        let mut seg_fold = Vec::new();
        for seg in trimmed.split('/') {
            if seg.is_empty() {
                continue;
            }
            fold_into(seg.as_bytes(), &mut seg_fold);
            let start = self.dir_start()[cur_dir as usize] as usize;
            let end = self.dir_start()[cur_dir as usize + 1] as usize;
            let names = self.entry_name_id();
            let flags = self.entry_flags();
            let mut lo = start;
            let mut hi = end;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let fname = self.folded_name(names[mid] as usize);
                if fname < seg_fold.as_slice() {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            let mut exact_match = None;
            let mut folded_match = None;
            let mut i = lo;
            while i < end && self.folded_name(names[i] as usize) == seg_fold.as_slice() {
                if flags[i] & 0b11 == KIND_DIR {
                    if let Some(child_d) = self.dir_id_for_entry(i as u32) {
                        if self.raw_name(names[i] as usize) == seg.as_bytes() {
                            exact_match = Some(child_d);
                            break;
                        }
                        if folded_match.is_none() {
                            folded_match = Some(child_d);
                        }
                    }
                }
                i += 1;
            }
            cur_dir = exact_match.or(folded_match)?;
        }
        Some(cur_dir)
    }

    #[inline]
    pub fn dir_flags(&self) -> &[u8] {
        unsafe { slice_pod(self.backing.as_bytes(), self.sections[Sec::DirFlags as usize]) }
    }

    #[inline]
    pub fn inode_to_dir(&self) -> &[[u64; 2]] {
        unsafe { slice_pod(self.backing.as_bytes(), self.sections[Sec::InodeToDir as usize]) }
    }

    /// O(log D) lookup of base `dir_id` by Data-volume inode (for FSEvents rename tracking).
    #[inline]
    pub fn lookup_dir_by_inode(&self, inode: u64) -> Option<u32> {
        let table = self.inode_to_dir();
        let idx = table.partition_point(|pair| pair[0] < inode);
        if idx < table.len() && table[idx][0] == inode {
            Some(table[idx][1] as u32)
        } else {
            None
        }
    }

    pub fn byte_len(&self) -> usize {
        self.backing.as_bytes().len()
    }
}

#[inline]
fn partition_point_names<F: Fn(&[u8]) -> bool>(snap: &Snapshot, n: usize, pred: F) -> usize {
    let mut lo = 0usize;
    let mut hi = n;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if pred(snap.folded_name(mid)) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

// --- 64-Plane Bit-Sliced Classification (Gate 0 Upgraded) ---
// Planes 0..26  : ASCII 'a'..='z'
// Planes 26..36 : ASCII '0'..='9'
// Planes 36..40 : '.', '_', '-', ' '
// Plane  40     : has non-ASCII byte (>= 0x80)
// Plane  41     : has other ASCII punctuation
// Planes 42..64 : 22 hashed adjacent ASCII alnum 2-gram buckets

#[inline]
pub fn char_plane(b: u8) -> Option<usize> {
    match b {
        b'a'..=b'z' => Some((b - b'a') as usize),
        b'0'..=b'9' => Some(26 + (b - b'0') as usize),
        b'.' => Some(36),
        b'_' => Some(37),
        b'-' => Some(38),
        b' ' => Some(39),
        0x80..=0xFF => Some(40),
        0x21..=0x7E => Some(41), // other printable ASCII punctuation
        _ => None,
    }
}

#[inline]
pub fn is_exact_single_char_plane(b: u8) -> bool {
    matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'.' | b'_' | b'-' | b' ')
}

#[inline]
pub fn bigram_plane(a: u8, b: u8) -> Option<usize> {
    if (a.is_ascii_lowercase() || a.is_ascii_digit()) && (b.is_ascii_lowercase() || b.is_ascii_digit()) {
        let h = ((a as usize).wrapping_mul(37) ^ (b as usize).wrapping_mul(17)) % 22;
        Some(42 + h)
    } else {
        None
    }
}

pub fn required_planes(folded_needle: &[u8]) -> Vec<usize> {
    let mut mask = 0u64;
    for (i, &b) in folded_needle.iter().enumerate() {
        if let Some(p) = char_plane(b) {
            mask |= 1u64 << p;
        }
        if i > 0 {
            if let Some(bp) = bigram_plane(folded_needle[i - 1], b) {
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

/// Extract lowercase extension bytes (without dot) if <= MAX_INTERNED_EXT_LEN.
#[inline]
pub fn extract_ext(folded_name: &[u8]) -> Option<&[u8]> {
    let dot = memchr::memrchr(b'.', folded_name)?;
    if dot == 0 || dot + 1 >= folded_name.len() {
        return None;
    }
    Some(&folded_name[dot + 1..])
}

// --- Snapshot Builder ---

pub struct SnapshotBuildMeta {
    pub fsevent_id: u64,
    pub generation: u64,
    pub volume_uuid: [u8; 16],
}

impl Default for SnapshotBuildMeta {
    fn default() -> Self {
        Self {
            fsevent_id: 0,
            generation: 1,
            volume_uuid: [0u8; 16],
        }
    }
}

struct BuiltColumns {
    num_entries: u32,
    num_dirs: u32,
    num_names: u32,
    num_exts: u32,
    ext_table_truncated: bool,
    plane_popcounts: [u32; NUM_PLANES],
    meta: SnapshotBuildMeta,
    folded_arena: Vec<u8>,
    folded_offs: Vec<u32>,
    raw_arena: Vec<u8>,
    raw_refs: Vec<u32>,
    bit_planes: Vec<u64>,
    name_ext_id: Vec<u16>,
    ext_arena: Vec<u8>,
    ext_offs: Vec<u32>,
    postings_off: Vec<u32>,
    postings: Vec<u32>,
    dir_parent: Vec<u32>,
    dir_name_id: Vec<u32>,
    dir_self_entry: Vec<u32>,
    dir_start: Vec<u32>,
    dir_end: Vec<u32>,
    dir_subtree_dir_end: Vec<u32>,
    dir_inode: Vec<u64>,
    self_to_dir: Vec<[u32; 2]>,
    entry_name_id: Vec<u32>,
    entry_flags: Vec<u8>,
    entry_size_lo: Vec<u32>,
    entry_size_ovf: Vec<[u64; 2]>,
    entry_mtime_lo: Vec<u32>,
    entry_mtime_ovf: Vec<[i64; 2]>,
    entry_crtime_lo: Vec<u32>,
    entry_crtime_ovf: Vec<[i64; 2]>,
    dir_flags: Vec<u8>,
    inode_to_dir: Vec<[u64; 2]>,
}

impl BuiltColumns {
    fn raw_sections(&self) -> [&[u8]; NUM_SECTIONS] {
        [
            &self.folded_arena,
            as_bytes(&self.folded_offs),
            &self.raw_arena,
            as_bytes(&self.raw_refs),
            as_bytes(&self.bit_planes),
            as_bytes(&self.name_ext_id),
            &self.ext_arena,
            as_bytes(&self.ext_offs),
            as_bytes(&self.postings_off),
            as_bytes(&self.postings),
            as_bytes(&self.dir_parent),
            as_bytes(&self.dir_name_id),
            as_bytes(&self.dir_self_entry),
            as_bytes(&self.dir_start),
            as_bytes(&self.dir_end),
            as_bytes(&self.dir_subtree_dir_end),
            as_bytes(&self.dir_inode),
            as_bytes(&self.self_to_dir),
            as_bytes(&self.entry_name_id),
            &self.entry_flags,
            as_bytes(&self.entry_size_lo),
            as_bytes(&self.entry_size_ovf),
            as_bytes(&self.entry_mtime_lo),
            as_bytes(&self.entry_mtime_ovf),
            as_bytes(&self.entry_crtime_lo),
            as_bytes(&self.entry_crtime_ovf),
            &self.dir_flags,
            as_bytes(&self.inode_to_dir),
        ]
    }

    fn write_to<W: Write>(&self, mut w: W) -> io::Result<usize> {
        let raw_sections = self.raw_sections();
        let hdr_toc_len = HEADER_SIZE + NUM_SECTIONS * TOC_ENTRY_SIZE;
        let mut cursor = align_up(hdr_toc_len, PAGE_ALIGN);
        let mut spans = [SectionSpan::default(); NUM_SECTIONS];
        for i in 0..NUM_SECTIONS {
            let len = raw_sections[i].len();
            spans[i] = SectionSpan { offset: cursor, len };
            cursor = align_up(cursor + len, PAGE_ALIGN);
        }
        let total_size = cursor + 8;

        // 1. Write 384-byte header + TOC + padding up to first 16 KiB page
        let mut hdr_buf = vec![0u8; align_up(hdr_toc_len, PAGE_ALIGN)];
        hdr_buf[0..4].copy_from_slice(MAGIC);
        hdr_buf[4..8].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        hdr_buf[8..12].copy_from_slice(&self.num_entries.to_le_bytes());
        hdr_buf[12..16].copy_from_slice(&self.num_dirs.to_le_bytes());
        hdr_buf[16..20].copy_from_slice(&self.num_names.to_le_bytes());
        hdr_buf[20..24].copy_from_slice(&(NUM_PLANES as u32).to_le_bytes());
        hdr_buf[24..28].copy_from_slice(&self.num_exts.to_le_bytes());
        hdr_buf[28..30].copy_from_slice(&FOLD_VERSION.to_le_bytes());
        hdr_buf[30] = u8::from(self.ext_table_truncated);
        hdr_buf[32..40].copy_from_slice(&self.meta.fsevent_id.to_le_bytes());
        hdr_buf[40..48].copy_from_slice(&self.meta.generation.to_le_bytes());
        hdr_buf[48..64].copy_from_slice(&self.meta.volume_uuid);
        for p in 0..NUM_PLANES {
            let off = 128 + p * 4;
            hdr_buf[off..off + 4].copy_from_slice(&self.plane_popcounts[p].to_le_bytes());
        }
        for i in 0..NUM_SECTIONS {
            let to = HEADER_SIZE + i * TOC_ENTRY_SIZE;
            hdr_buf[to..to + 8].copy_from_slice(&(spans[i].offset as u64).to_le_bytes());
            hdr_buf[to + 8..to + 16].copy_from_slice(&(spans[i].len as u64).to_le_bytes());
        }
        w.write_all(&hdr_buf)?;

        // 2. Stream each 16 KiB-aligned section directly (zero duplicate giant buffer!)
        let zeros = [0u8; PAGE_ALIGN];
        for i in 0..NUM_SECTIONS {
            let data = raw_sections[i];
            if !data.is_empty() {
                w.write_all(data)?;
            }
            let pad = align_up(data.len(), PAGE_ALIGN) - data.len();
            if pad > 0 {
                w.write_all(&zeros[..pad])?;
            }
        }

        // 3. Write 8-byte footer
        let mut footer = [0u8; 8];
        footer[0..4].copy_from_slice(FOOTER_MAGIC);
        footer[4..8].copy_from_slice(&(total_size as u32).to_le_bytes());
        w.write_all(&footer)?;
        Ok(total_size)
    }
}

fn build_columns(walk: &WalkResult, meta: SnapshotBuildMeta) -> io::Result<BuiltColumns> {
    // 1. Collect all unique raw names (plus empty root name ""), borrowing `&[u8]` directly from
    // `walk.listings` and packing temporary folded bytes into ONE contiguous arena.
    // This eliminates ~15–20M tiny `Vec<u8>` heap allocations on 10M+ file volumes, slashing
    // peak footprint and preventing `DefaultMallocZone` fragmentation!
    let mut raw_to_temp: FxHashMap<&[u8], u32> = FxHashMap::default();
    let mut temp_raws: Vec<&[u8]> = Vec::new();
    let mut temp_folded_buf: Vec<u8> = Vec::new();
    let mut temp_folded_offs: Vec<u32> = Vec::new();
    let mut fold_buf = Vec::with_capacity(256);

    // Reserve temp ID 0 for root ""
    raw_to_temp.insert(&[], 0);
    temp_raws.push(&[]);
    temp_folded_offs.push(0);

    let mut total_entries = 0usize;
    for l in &walk.listings {
        total_entries += l.entries.len();
        for e in &l.entries {
            let raw = l.name_bytes(e);
            if !raw_to_temp.contains_key(raw) {
                let id = u32::try_from(temp_raws.len())
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "unique names exceed u32"))?;
                fold_into(raw, &mut fold_buf);
                raw_to_temp.insert(raw, id);
                temp_raws.push(raw);
                let off = u32::try_from(temp_folded_buf.len())
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "temp folded arena exceeds 4 GiB"))?;
                temp_folded_offs.push(off);
                temp_folded_buf.extend_from_slice(&fold_buf);
            }
        }
    }
    let temp_folded_end = u32::try_from(temp_folded_buf.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "temp folded arena exceeds 4 GiB"))?;
    temp_folded_offs.push(temp_folded_end);
    if total_entries > u32::MAX as usize {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "entries exceed u32"));
    }

    // 2. Sort unique names by `(folded, raw)` so final `NameId` is exact lexical rank!
    let num_names = temp_raws.len();
    let temp_folded_slice = |id: u32| -> &[u8] {
        let i = id as usize;
        &temp_folded_buf[temp_folded_offs[i] as usize..temp_folded_offs[i + 1] as usize]
    };
    let mut sorted_temp_ids: Vec<u32> = (0..num_names as u32).collect();
    sorted_temp_ids.sort_unstable_by(|&a, &b| {
        temp_folded_slice(a)
            .cmp(temp_folded_slice(b))
            .then_with(|| temp_raws[a as usize].cmp(temp_raws[b as usize]))
    });

    let mut temp_to_final = vec![0u32; num_names];
    for (final_id, &temp_id) in sorted_temp_ids.iter().enumerate() {
        temp_to_final[temp_id as usize] = final_id as u32;
    }

    // 3. Build folded_arena, folded_offs, raw_arena, raw_refs, bit_planes
    let mut folded_arena: Vec<u8> = Vec::with_capacity(temp_folded_buf.len() + num_names);
    let mut folded_offs: Vec<u32> = Vec::with_capacity(num_names + 1);
    let mut raw_arena: Vec<u8> = Vec::with_capacity(num_names * 10);
    let mut raw_refs: Vec<u32> = Vec::with_capacity(num_names);

    let plane_words = num_names.div_ceil(64);
    let mut bit_planes = vec![0u64; NUM_PLANES * plane_words];

    for (final_id, &temp_id) in sorted_temp_ids.iter().enumerate() {
        let folded = temp_folded_slice(temp_id);
        let raw = temp_raws[temp_id as usize];

        let f_off = u32::try_from(folded_arena.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "folded_arena exceeds 4 GiB"))?;
        folded_offs.push(f_off);
        folded_arena.extend_from_slice(folded);
        folded_arena.push(0);

        if raw == folded {
            raw_refs.push(RAW_IN_FOLDED_BIT);
        } else {
            let off = u32::try_from(raw_arena.len())
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "raw_arena exceeds 4 GiB"))?;
            if off & RAW_IN_FOLDED_BIT != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "raw_arena exceeded 2 GiB limit",
                ));
            }
            let rlen = u16::try_from(raw.len())
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "raw filename exceeds 64 KiB"))?;
            raw_refs.push(off);
            raw_arena.extend_from_slice(&rlen.to_le_bytes());
            raw_arena.extend_from_slice(raw);
        }

        // Populate 64-plane bit-sliced filter
        let w = final_id >> 6;
        let bit = 1u64 << (final_id & 63);
        let mut prev = 0u8;
        for (i, &b) in folded.iter().enumerate() {
            if let Some(p) = char_plane(b) {
                bit_planes[p * plane_words + w] |= bit;
            }
            if i > 0 {
                if let Some(bp) = bigram_plane(prev, b) {
                    bit_planes[bp * plane_words + w] |= bit;
                }
            }
            prev = b;
        }
    }
    let f_end = u32::try_from(folded_arena.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "folded_arena exceeds 4 GiB"))?;
    folded_offs.push(f_end);

    // Drop large temporary name buffers IMMEDIATELY to slash peak RSS!
    drop(temp_raws);
    drop(temp_folded_buf);
    drop(temp_folded_offs);
    drop(sorted_temp_ids);

    // Precompute plane popcounts for header storage (instant cold open!)
    let mut plane_popcounts = [0u32; NUM_PLANES];
    for p in 0..NUM_PLANES {
        let base = p * plane_words;
        let mut sum = 0u32;
        for &w in &bit_planes[base..base + plane_words] {
            sum += w.count_ones();
        }
        plane_popcounts[p] = sum;
    }

    // Build sorted extension table borrowing `&[u8]` directly from `folded_arena` (0 per-name heap allocs!)
    let mut ext_counts: FxHashMap<&[u8], u32> = FxHashMap::default();
    for nid in 0..num_names {
        let s = folded_offs[nid] as usize;
        let e = (folded_offs[nid + 1] as usize).saturating_sub(1);
        let folded = &folded_arena[s..e];
        if let Some(ext) = extract_ext(folded) {
            if ext.len() <= MAX_INTERNED_EXT_LEN {
                *ext_counts.entry(ext).or_insert(0) += 1;
            }
        }
    }

    let max_interned = (u16::MAX as usize) - 2;
    let mut ext_entries: Vec<(&[u8], u32)> = ext_counts.into_iter().collect();
    let ext_table_truncated = ext_entries.len() > max_interned;
    if ext_table_truncated {
        ext_entries.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ext_entries.truncate(max_interned);
    }
    let mut ext_list: Vec<&[u8]> = ext_entries.into_iter().map(|(k, _)| k).collect();
    ext_list.sort_unstable();

    let mut ext_map: FxHashMap<&[u8], u16> =
        FxHashMap::with_capacity_and_hasher(ext_list.len(), Default::default());
    let mut ext_arena: Vec<u8> = Vec::new();
    let mut ext_offs: Vec<u32> = Vec::with_capacity(ext_list.len() + 2);
    ext_offs.push(0); // id 0 = ""
    for (idx, &ext) in ext_list.iter().enumerate() {
        let eid = (idx + 1) as u16;
        ext_offs.push(ext_arena.len() as u32);
        ext_arena.extend_from_slice(ext);
        ext_map.insert(ext, eid);
    }
    ext_offs.push(ext_arena.len() as u32);
    let num_exts = ext_list.len() + 1;

    let mut name_ext_id: Vec<u16> = Vec::with_capacity(num_names);
    for nid in 0..num_names {
        let s = folded_offs[nid] as usize;
        let e = (folded_offs[nid + 1] as usize).saturating_sub(1);
        let folded = &folded_arena[s..e];
        match extract_ext(folded) {
            None => name_ext_id.push(0),
            Some(ext) if ext.len() > MAX_INTERNED_EXT_LEN => name_ext_id.push(EXT_LONG_FALLBACK),
            Some(ext) => name_ext_id.push(*ext_map.get(ext).unwrap_or(&EXT_LONG_FALLBACK)),
        }
    }
    drop(ext_map);
    drop(ext_list);

    // 4. Emit DFS directory blocks with entries sorted by `name_id` (= component-wise folded+raw Path sort!)
    let num_listings = walk.listings.len().max(1);
    let mut dir_parent: Vec<u32> = Vec::with_capacity(num_listings);
    let mut dir_name_id: Vec<u32> = Vec::with_capacity(num_listings);
    let mut dir_self_entry: Vec<u32> = Vec::with_capacity(num_listings);
    let mut dir_start: Vec<u32> = Vec::with_capacity(num_listings + 1);
    let mut dir_end: Vec<u32> = Vec::with_capacity(num_listings);
    let mut dir_subtree_dir_end: Vec<u32> = Vec::with_capacity(num_listings);
    let mut dir_inode: Vec<u64> = Vec::with_capacity(num_listings);
    let mut dir_flags: Vec<u8> = Vec::with_capacity(num_listings);

    let mut entry_name_id: Vec<u32> = Vec::with_capacity(total_entries);
    let mut entry_flags: Vec<u8> = Vec::with_capacity(total_entries);
    let mut entry_size_lo: Vec<u32> = Vec::with_capacity(total_entries);
    let mut entry_size_ovf: Vec<[u64; 2]> = Vec::new();
    let mut entry_mtime_lo: Vec<u32> = Vec::with_capacity(total_entries);
    let mut entry_mtime_ovf: Vec<[i64; 2]> = Vec::new();
    let mut entry_crtime_lo: Vec<u32> = Vec::with_capacity(total_entries);
    let mut entry_crtime_ovf: Vec<[i64; 2]> = Vec::new();

    let mut posting_counts = vec![0u32; num_names];

    struct Frame {
        dir_id: u32,
        child_cursor: usize,
        children: Vec<(u32, u32, u32)>,
    }

    let root_name_id = temp_to_final[0];
    let root_inode = walk.listings.first().map_or(0, |l| l.dir_inode);
    let root_dflags = walk
        .listings
        .first()
        .map_or(0, |l| if l.incomplete { DIR_FLAG_INCOMPLETE } else { 0 });
    dir_parent.push(0);
    dir_name_id.push(root_name_id);
    dir_self_entry.push(NONE);
    dir_start.push(0);
    dir_end.push(0);
    dir_subtree_dir_end.push(0);
    dir_inode.push(root_inode);
    dir_flags.push(root_dflags);

    let emit_block = |listing_id: u32,
                      dir_id: u32,
                      entry_name_id: &mut Vec<u32>,
                      entry_flags: &mut Vec<u8>,
                      entry_size_lo: &mut Vec<u32>,
                      entry_size_ovf: &mut Vec<[u64; 2]>,
                      entry_mtime_lo: &mut Vec<u32>,
                      entry_mtime_ovf: &mut Vec<[i64; 2]>,
                      entry_crtime_lo: &mut Vec<u32>,
                      entry_crtime_ovf: &mut Vec<[i64; 2]>,
                      posting_counts: &mut [u32]|
     -> Frame {
        let l = &walk.listings[listing_id as usize];
        let mut sorted: Vec<(u32, usize)> = l
            .entries
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let raw = l.name_bytes(e);
                let tid = raw_to_temp[raw];
                let fid = temp_to_final[tid as usize];
                (fid, i)
            })
            .collect();
        sorted.sort_unstable_by_key(|&(fid, _)| fid);

        let mut children = Vec::new();
        for (fid, orig_i) in sorted {
            let e = &l.entries[orig_i];
            let entry_idx = entry_name_id.len() as u32;
            entry_name_id.push(fid);
            entry_flags.push(e.kind_flags);
            posting_counts[fid as usize] += 1;

            if e.size < u32::MAX as u64 {
                entry_size_lo.push(e.size as u32);
            } else {
                entry_size_lo.push(u32::MAX);
                entry_size_ovf.push([entry_idx as u64, e.size]);
            }

            if e.mtime >= 0 && e.mtime < u32::MAX as i64 {
                entry_mtime_lo.push(e.mtime as u32);
            } else {
                entry_mtime_lo.push(u32::MAX);
                entry_mtime_ovf.push([entry_idx as i64, e.mtime]);
            }

            if e.crtime >= 0 && e.crtime < u32::MAX as i64 {
                entry_crtime_lo.push(e.crtime as u32);
            } else {
                entry_crtime_lo.push(u32::MAX);
                entry_crtime_ovf.push([entry_idx as i64, e.crtime]);
            }

            if e.child_dir != NONE {
                children.push((e.child_dir, fid, entry_idx));
            }
        }
        Frame {
            dir_id,
            child_cursor: 0,
            children,
        }
    };

    let mut stack: Vec<Frame> = Vec::with_capacity(256);
    if !walk.listings.is_empty() {
        let f = emit_block(
            0,
            0,
            &mut entry_name_id,
            &mut entry_flags,
            &mut entry_size_lo,
            &mut entry_size_ovf,
            &mut entry_mtime_lo,
            &mut entry_mtime_ovf,
            &mut entry_crtime_lo,
            &mut entry_crtime_ovf,
            &mut posting_counts,
        );
        stack.push(f);
    }

    while let Some(top) = stack.last_mut() {
        if top.child_cursor < top.children.len() {
            let (child_listing_id, child_nid, self_entry_idx) = top.children[top.child_cursor];
            top.child_cursor += 1;
            let parent_dir = top.dir_id;
            let child_dir_id = dir_parent.len() as u32;
            let child_start = entry_name_id.len() as u32;
            let cl = &walk.listings[child_listing_id as usize];

            dir_parent.push(parent_dir);
            dir_name_id.push(child_nid);
            dir_self_entry.push(self_entry_idx);
            dir_start.push(child_start);
            dir_end.push(0);
            dir_subtree_dir_end.push(0);
            dir_inode.push(cl.dir_inode);
            dir_flags.push(if cl.incomplete { DIR_FLAG_INCOMPLETE } else { 0 });

            let frame = emit_block(
                child_listing_id,
                child_dir_id,
                &mut entry_name_id,
                &mut entry_flags,
                &mut entry_size_lo,
                &mut entry_size_ovf,
                &mut entry_mtime_lo,
                &mut entry_mtime_ovf,
                &mut entry_crtime_lo,
                &mut entry_crtime_ovf,
                &mut posting_counts,
            );
            stack.push(frame);
        } else {
            let done_dir = top.dir_id as usize;
            dir_end[done_dir] = entry_name_id.len() as u32;
            dir_subtree_dir_end[done_dir] = dir_parent.len() as u32;
            stack.pop();
        }
    }
    dir_start.push(entry_name_id.len() as u32);
    // Ensure root dir_end & dir_subtree_dir_end are valid even on an empty walk!
    if walk.listings.is_empty() {
        dir_end[0] = 0;
        dir_subtree_dir_end[0] = 1;
    }

    drop(raw_to_temp);
    drop(temp_to_final);

    let num_dirs = dir_parent.len();
    let num_entries = entry_name_id.len();

    // Build sorted `self_to_dir` table (`entry_idx -> dir_id`) & `inode_to_dir` (`inode -> dir_id`)
    let mut self_to_dir: Vec<[u32; 2]> = Vec::with_capacity(num_dirs);
    let mut inode_to_dir: Vec<[u64; 2]> = Vec::with_capacity(num_dirs);
    for d in 0..num_dirs {
        if d > 0 {
            let se = dir_self_entry[d];
            if se != NONE {
                self_to_dir.push([se, d as u32]);
            }
        }
        let ino = dir_inode[d];
        if ino != 0 {
            inode_to_dir.push([ino, d as u64]);
        }
    }
    self_to_dir.sort_unstable_by_key(|pair| pair[0]);
    inode_to_dir.sort_unstable_by_key(|pair| pair[0]);

    // 5. Build CSR postings (`name_id -> entry indices`, sorted by entry_idx within each name!)
    let mut postings_off: Vec<u32> = Vec::with_capacity(num_names + 1);
    let mut acc = 0u32;
    for &c in &posting_counts {
        postings_off.push(acc);
        acc += c;
    }
    postings_off.push(acc);
    drop(posting_counts);

    let mut postings = vec![0u32; num_entries];
    let mut write_cur = postings_off[..num_names].to_vec();
    for (entry_idx, &nid) in entry_name_id.iter().enumerate() {
        let slot = write_cur[nid as usize] as usize;
        postings[slot] = entry_idx as u32;
        write_cur[nid as usize] += 1;
    }

    Ok(BuiltColumns {
        num_entries: num_entries as u32,
        num_dirs: num_dirs as u32,
        num_names: num_names as u32,
        num_exts: num_exts as u32,
        ext_table_truncated,
        plane_popcounts,
        meta,
        folded_arena,
        folded_offs,
        raw_arena,
        raw_refs,
        bit_planes,
        name_ext_id,
        ext_arena,
        ext_offs,
        postings_off,
        postings,
        dir_parent,
        dir_name_id,
        dir_self_entry,
        dir_start,
        dir_end,
        dir_subtree_dir_end,
        dir_inode,
        self_to_dir,
        entry_name_id,
        entry_flags,
        entry_size_lo,
        entry_size_ovf,
        entry_mtime_lo,
        entry_mtime_ovf,
        entry_crtime_lo,
        entry_crtime_ovf,
        dir_flags,
        inode_to_dir,
    })
}

/// Checked builder returning `io::Result<Vec<u8>>` for in-memory snapshots (tests & small indexes).
pub fn try_build_snapshot_bytes(walk: &WalkResult, meta: SnapshotBuildMeta) -> io::Result<Vec<u8>> {
    let cols = build_columns(walk, meta)?;
    let mut out = Vec::new();
    cols.write_to(&mut out)?;
    Ok(out)
}

/// Build a complete `GLT1` binary buffer from a `WalkResult` (convenience wrapper).
pub fn build_snapshot_bytes(walk: &WalkResult, meta: SnapshotBuildMeta) -> Vec<u8> {
    try_build_snapshot_bytes(walk, meta).expect("GLT1 snapshot build failed")
}

/// Stream a `WalkResult` directly into a private (`0600`), exclusive temporary file, `sync_all`,
/// atomically rename to `path`, and `fsync` the parent directory.
/// Avoids holding a duplicate 658 MiB–1.5 GiB serialized byte buffer in RAM!
pub fn write_walk_to_snapshot_atomic(
    path: &Path,
    walk: &WalkResult,
    meta: SnapshotBuildMeta,
) -> io::Result<usize> {
    let cols = build_columns(walk, meta)?;
    write_with_atomic_publish(path, |w| cols.write_to(w))
}

/// Atomically write prebuilt `GLT1` bytes to disk via an exclusive `0600` temp file + `fsync` dir.
pub fn write_snapshot_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    write_with_atomic_publish(path, |w| {
        w.write_all(bytes)?;
        Ok(bytes.len())
    })?;
    Ok(())
}

fn write_with_atomic_publish<F>(path: &Path, writer_fn: F) -> io::Result<usize>
where
    F: FnOnce(&mut BufWriter<&File>) -> io::Result<usize>,
{
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let seq = TMP_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("index.glt");
    let tmp = parent.join(format!(".{fname}.tmp.{}.{seq}", std::process::id()));

    let written = {
        let f = OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(&tmp)?;
        let res = {
            let mut bw = BufWriter::with_capacity(256 * 1024, &f);
            let n = writer_fn(&mut bw)?;
            bw.flush()?;
            Ok::<usize, io::Error>(n)
        };
        match res {
            Ok(n) => {
                if let Err(e) = f.sync_all() {
                    let _ = std::fs::remove_file(&tmp);
                    return Err(e);
                }
                n
            }
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                return Err(e);
            }
        }
    };

    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Ok(dir_f) = File::open(parent) {
        let _ = dir_f.sync_all();
    }
    Ok(written)
}

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

#[inline]
fn as_bytes<T: Copy>(slice: &[T]) -> &[u8] {
    if slice.is_empty() {
        return &[];
    }
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice)) }
}
