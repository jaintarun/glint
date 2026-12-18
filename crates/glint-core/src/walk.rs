//! Parallel whole-disk macOS scanner using `getattrlistbulk(2)`.
//!
//! Fetches name, object type, creation time (`ATTR_CMN_CRTIME`), modification time
//! (`ATTR_CMN_MODTIME`), flags (`UF_HIDDEN`, `SF_FIRMLINK`, `SF_DATALESS`), inode
//! (`ATTR_CMN_FILEID`), directory entry count, mount status, and file data length
//! in batched syscalls with zero per-file `stat()`.
//!
//! Gate 0 hardened:
//! - Explicit `Result` on root-open failure
//! - Retries `EINTR` and records `getattrlistbulk` errors separately from EOF
//! - Bounds-checks bulk buffer offsets in both sizing and parsing passes
//! - Retains entries with per-entry `ATTR_CMN_ERROR` (marking `FLAG_ATTRS_UNKNOWN`)
//! - Preserves `FLAG_FIRMLINK` and `fstat`s opened firmlink directory FDs so `dir_inode`
//!   matches the real Data-volume inode for FSEvents rename tracking
//! - Tracks `openat` errno breakdown (EPERM vs EMFILE vs other)

use std::cell::RefCell;
use std::ffi::CString;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use rayon::Scope;

use crate::platform::{no_materialize, raise_fd_limit};

pub const NONE: u32 = u32::MAX;

pub const KIND_FILE: u8 = 0;
pub const KIND_DIR: u8 = 1;
pub const KIND_LINK: u8 = 2;
pub const KIND_OTHER: u8 = 3;

pub const FLAG_HIDDEN: u8 = 1 << 2;
pub const FLAG_MOUNT: u8 = 1 << 3;
pub const FLAG_DATALESS: u8 = 1 << 4;
pub const FLAG_SIZE_VALID: u8 = 1 << 5;
pub const FLAG_ATTRS_UNKNOWN: u8 = 1 << 6;
pub const FLAG_FIRMLINK: u8 = 1 << 7;

const ATTR_CMN_ERROR: u32 = 0x2000_0000;
const DIR_MNTSTATUS_TRIGGER: u32 = 0x2;
const SF_FIRMLINK: u32 = 0x0080_0000;
const SF_DATALESS: u32 = 0x4000_0000;

#[cfg(target_arch = "aarch64")]
const NOFOLLOW: libc::c_int = libc::O_NOFOLLOW_ANY;
#[cfg(not(target_arch = "aarch64"))]
const NOFOLLOW: libc::c_int = libc::O_NOFOLLOW;

const OPEN_DIR: libc::c_int = libc::O_RDONLY | libc::O_DIRECTORY | NOFOLLOW | libc::O_CLOEXEC;

#[derive(Clone, Copy, Debug)]
pub struct RawEntry {
    pub name_off: u32,
    pub name_len: u16,
    /// Low 2 bits = KIND_*, higher bits = FLAG_*.
    pub kind_flags: u8,
    /// Transient during parsing: directory reported empty by parent listing.
    pub maybe_empty: bool,
    pub size: u64,
    pub mtime: i64,
    pub crtime: i64,
    pub inode: u64,
    /// Directory listing ID if this entry is a descended directory, else `NONE`.
    pub child_dir: u32,
}

impl RawEntry {
    #[inline]
    pub fn kind(&self) -> u8 {
        self.kind_flags & 0b11
    }

    #[inline]
    pub fn is_dir(&self) -> bool {
        self.kind() == KIND_DIR
    }

    #[inline]
    pub fn is_dataless(&self) -> bool {
        self.kind_flags & FLAG_DATALESS != 0
    }

    #[inline]
    pub fn is_hidden(&self) -> bool {
        self.kind_flags & FLAG_HIDDEN != 0
    }

    #[inline]
    pub fn is_firmlink(&self) -> bool {
        self.kind_flags & FLAG_FIRMLINK != 0
    }
}

#[derive(Default)]
pub struct DirListing {
    pub id: u32,
    /// Real inode of this directory (from `fstat` for root/firmlinks, or parent's `ATTR_CMN_FILEID`).
    pub dir_inode: u64,
    /// True if `getattrlistbulk` returned an error before EOF.
    pub incomplete: bool,
    pub names: Vec<u8>,
    pub entries: Vec<RawEntry>,
}

impl DirListing {
    #[inline]
    pub fn name_bytes(&self, e: &RawEntry) -> &[u8] {
        let start = e.name_off as usize;
        &self.names[start..start + e.name_len as usize]
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct WalkStats {
    pub eperm_dirs: usize,
    pub emfile_dirs: usize,
    pub other_err_dirs: usize,
    pub incomplete_listings: usize,
    pub dataless_dirs_skipped: usize,
    pub empty_dirs_fast_skipped: usize,
}

struct WalkCtx {
    next_id: AtomicU32,
    out: Vec<Mutex<Vec<DirListing>>>,
    eperm_dirs: AtomicUsize,
    emfile_dirs: AtomicUsize,
    other_err_dirs: AtomicUsize,
    incomplete_listings: AtomicUsize,
    dataless_dirs_skipped: AtomicUsize,
    empty_dirs_fast_skipped: AtomicUsize,
}

struct OwnedFd(libc::c_int);
impl Drop for OwnedFd {
    fn drop(&mut self) {
        if self.0 >= 0 {
            unsafe {
                libc::close(self.0);
            }
        }
    }
}

thread_local! {
    static BULK_BUF: RefCell<Vec<u8>> = RefCell::new(vec![0u8; 256 * 1024]);
}

pub struct WalkResult {
    /// Indexed by `listing.id` (`listings[0]` is `root`).
    pub listings: Vec<DirListing>,
    pub stats: WalkStats,
}

fn fstat_inode(fd: libc::c_int) -> u64 {
    unsafe {
        let mut st: libc::stat = std::mem::zeroed();
        if libc::fstat(fd, &mut st) == 0 {
            st.st_ino
        } else {
            0
        }
    }
}

/// Recursively scan `root` (e.g. `b"/"`) using parallel `getattrlistbulk(2)`.
pub fn scan_root(root: &[u8], threads: usize) -> Result<WalkResult, std::io::Error> {
    let _ = raise_fd_limit();
    let _ = no_materialize();

    let croot = CString::new(root)
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "NUL byte in root path"))?;
    let fd = unsafe { libc::open(croot.as_ptr(), OPEN_DIR) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }

    let root_inode = fstat_inode(fd);
    let mut root_listing = DirListing {
        id: 0,
        dir_inode: root_inode,
        incomplete: false,
        names: Vec::new(),
        entries: Vec::new(),
    };
    list_fd(fd, &mut root_listing);

    let is_slash_root = root == b"/";
    let threads = threads.max(1);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .start_handler(|_| {
            let _ = no_materialize();
        })
        .build()
        .map_err(|e| std::io::Error::other(e.to_string()))?;

    let ctx = WalkCtx {
        next_id: AtomicU32::new(1),
        out: (0..=threads).map(|_| Mutex::new(Vec::new())).collect(),
        eperm_dirs: AtomicUsize::new(0),
        emfile_dirs: AtomicUsize::new(0),
        other_err_dirs: AtomicUsize::new(0),
        incomplete_listings: AtomicUsize::new(usize::from(root_listing.incomplete)),
        dataless_dirs_skipped: AtomicUsize::new(0),
        empty_dirs_fast_skipped: AtomicUsize::new(0),
    };

    pool.scope(|s| descend(s, fd, root_listing, is_slash_root, false, &ctx));

    let total_dirs = ctx.next_id.load(Ordering::Relaxed) as usize;
    let mut ordered: Vec<DirListing> = (0..total_dirs).map(|_| DirListing::default()).collect();
    for bucket in ctx.out {
        for l in bucket.into_inner().unwrap() {
            let id = l.id as usize;
            if id < ordered.len() {
                ordered[id] = l;
            }
        }
    }

    Ok(WalkResult {
        listings: ordered,
        stats: WalkStats {
            eperm_dirs: ctx.eperm_dirs.load(Ordering::Relaxed),
            emfile_dirs: ctx.emfile_dirs.load(Ordering::Relaxed),
            other_err_dirs: ctx.other_err_dirs.load(Ordering::Relaxed),
            incomplete_listings: ctx.incomplete_listings.load(Ordering::Relaxed),
            dataless_dirs_skipped: ctx.dataless_dirs_skipped.load(Ordering::Relaxed),
            empty_dirs_fast_skipped: ctx.empty_dirs_fast_skipped.load(Ordering::Relaxed),
        },
    })
}

/// List a single directory (non-recursively) using `getattrlistbulk(2)` — used by FSEvents relist-and-diff.
pub fn list_single_dir(path: &[u8]) -> Result<DirListing, std::io::Error> {
    let _ = no_materialize();
    let cpath = CString::new(path)
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "NUL byte in path"))?;
    let fd = unsafe { libc::open(cpath.as_ptr(), OPEN_DIR) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    let _guard = OwnedFd(fd);
    let mut l = DirListing {
        id: 0,
        dir_inode: fstat_inode(fd),
        incomplete: false,
        names: Vec::new(),
        entries: Vec::new(),
    };
    list_fd(fd, &mut l);
    Ok(l)
}

fn push_listing(l: DirListing, ctx: &WalkCtx) {
    let slot = rayon::current_thread_index().unwrap_or(ctx.out.len() - 1);
    ctx.out[slot].lock().unwrap().push(l);
}

fn finish_dir<'s>(
    s: &Scope<'s>,
    fd: libc::c_int,
    open_errno: i32,
    id: u32,
    initial_inode: u64,
    is_firmlink: bool,
    in_system_dir: bool,
    ctx: &'s WalkCtx,
) {
    if fd < 0 {
        match open_errno {
            libc::EPERM | libc::EACCES => {
                ctx.eperm_dirs.fetch_add(1, Ordering::Relaxed);
            }
            libc::EMFILE | libc::ENFILE => {
                ctx.emfile_dirs.fetch_add(1, Ordering::Relaxed);
            }
            _ => {
                ctx.other_err_dirs.fetch_add(1, Ordering::Relaxed);
            }
        }
        push_listing(
            DirListing {
                id,
                dir_inode: initial_inode,
                incomplete: true,
                names: Vec::new(),
                entries: Vec::new(),
            },
            ctx,
        );
        return;
    }

    // For firmlinks (e.g. /Users, /Applications), bulk FILEID gives the System-volume stub inode,
    // whereas fstat() on the opened FD gives the real Data-volume inode seen by FSEvents!
    let dir_inode = if is_firmlink || initial_inode == 0 {
        fstat_inode(fd)
    } else {
        initial_inode
    };

    let mut l = DirListing {
        id,
        dir_inode,
        incomplete: false,
        names: Vec::new(),
        entries: Vec::new(),
    };
    list_fd(fd, &mut l);
    if l.incomplete {
        ctx.incomplete_listings.fetch_add(1, Ordering::Relaxed);
    }
    descend(s, fd, l, false, in_system_dir, ctx);
}

fn descend<'s>(
    s: &Scope<'s>,
    fd: libc::c_int,
    mut l: DirListing,
    is_slash_root: bool,
    in_system_dir: bool,
    ctx: &'s WalkCtx,
) {
    let parent_fd = Arc::new(OwnedFd(fd));
    let mut kids: Vec<(CString, u32, u64, bool, bool)> = Vec::new();
    let mut empty_dirs: Vec<(u32, u64)> = Vec::new();

    for e in &mut l.entries {
        if e.kind() != KIND_DIR {
            continue;
        }
        if e.kind_flags & FLAG_MOUNT != 0 {
            continue;
        }
        if e.kind_flags & FLAG_DATALESS != 0 {
            ctx.dataless_dirs_skipped.fetch_add(1, Ordering::Relaxed);
            continue;
        }

        let name_bytes = &l.names[e.name_off as usize..e.name_off as usize + e.name_len as usize];

        // Skip `/System/Volumes` (prevents duplicate `/System/Volumes/Data`), `/dev`, `/Volumes`.
        if is_slash_root && (name_bytes == b"dev" || name_bytes == b"Volumes") {
            continue;
        }
        if in_system_dir && name_bytes == b"Volumes" {
            continue;
        }

        let child_is_system = is_slash_root && name_bytes == b"System";
        let Ok(cname) = CString::new(name_bytes) else {
            continue;
        };

        let cid = ctx.next_id.fetch_add(1, Ordering::Relaxed);
        e.child_dir = cid;
        let is_firm = e.is_firmlink();

        if e.maybe_empty && !is_firm && !child_is_system && verify_entry_count(parent_fd.0, &cname) == Some(0) {
            ctx.empty_dirs_fast_skipped.fetch_add(1, Ordering::Relaxed);
            empty_dirs.push((cid, e.inode));
        } else {
            kids.push((cname, cid, e.inode, is_firm, child_is_system));
        }
    }

    push_listing(l, ctx);
    for (cid, inode) in empty_dirs {
        push_listing(
            DirListing {
                id: cid,
                dir_inode: inode,
                incomplete: false,
                names: Vec::new(),
                entries: Vec::new(),
            },
            ctx,
        );
    }

    for (cname, cid, inode, is_firm, child_is_system) in kids {
        let pfd = Arc::clone(&parent_fd);
        s.spawn(move |s| {
            let child_fd = unsafe { libc::openat(pfd.0, cname.as_ptr(), OPEN_DIR) };
            let err = if child_fd < 0 {
                std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
            } else {
                0
            };
            drop(pfd);
            finish_dir(s, child_fd, err, cid, inode, is_firm, child_is_system, ctx);
        });
    }
}

fn verify_entry_count(dir_fd: libc::c_int, name: &CString) -> Option<u32> {
    let mut al: libc::attrlist = unsafe { std::mem::zeroed() };
    al.bitmapcount = libc::ATTR_BIT_MAP_COUNT;
    al.dirattr = libc::ATTR_DIR_ENTRYCOUNT;
    let mut out = [0u32; 2];
    let rc = unsafe {
        libc::getattrlistat(
            dir_fd,
            name.as_ptr(),
            (&raw mut al).cast(),
            out.as_mut_ptr().cast(),
            std::mem::size_of_val(&out),
            libc::FSOPT_NOFOLLOW as u64,
        )
    };
    (rc == 0).then_some(out[1])
}

#[inline]
fn rd32(b: &[u8], at: usize) -> Option<u32> {
    let slice = b.get(at..at + 4)?;
    Some(u32::from_ne_bytes(slice.try_into().unwrap()))
}

#[inline]
fn rd64(b: &[u8], at: usize) -> Option<u64> {
    let slice = b.get(at..at + 8)?;
    Some(u64::from_ne_bytes(slice.try_into().unwrap()))
}

fn list_fd(fd: libc::c_int, l: &mut DirListing) {
    let mut al: libc::attrlist = unsafe { std::mem::zeroed() };
    al.bitmapcount = libc::ATTR_BIT_MAP_COUNT;
    al.commonattr = libc::ATTR_CMN_RETURNED_ATTRS
        | libc::ATTR_CMN_NAME
        | ATTR_CMN_ERROR
        | libc::ATTR_CMN_OBJTYPE
        | libc::ATTR_CMN_CRTIME
        | libc::ATTR_CMN_MODTIME
        | libc::ATTR_CMN_FLAGS
        | libc::ATTR_CMN_FILEID;
    al.dirattr = libc::ATTR_DIR_ENTRYCOUNT | libc::ATTR_DIR_MOUNTSTATUS;
    al.fileattr = libc::ATTR_FILE_DATALENGTH;

    BULK_BUF.with_borrow_mut(|buf| loop {
        let n = unsafe {
            libc::getattrlistbulk(
                fd,
                (&raw mut al).cast(),
                buf.as_mut_ptr().cast(),
                buf.len(),
                0,
            )
        };
        if n == 0 {
            break;
        }
        if n < 0 {
            let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            if err == libc::EINTR {
                continue;
            }
            l.incomplete = true;
            break;
        }

        // Pass 1: bounds-checked sizing to avoid Vec slack across 14M+ entries.
        let mut p = 0usize;
        let mut name_bytes = 0usize;
        let mut valid_count = 0usize;
        for _ in 0..n {
            let Some(entry_len) = rd32(buf, p).map(|v| v as usize) else {
                l.incomplete = true;
                break;
            };
            if entry_len < 24 || p + entry_len > buf.len() {
                l.incomplete = true;
                break;
            }
            if let Some(common) = rd32(buf, p + 4) {
                if common & libc::ATTR_CMN_NAME != 0 {
                    let f = if common & ATTR_CMN_ERROR != 0 { 28 } else { 24 };
                    if let Some(nlen) = rd32(buf, p + f + 4) {
                        name_bytes += (nlen as usize).saturating_sub(1);
                    }
                }
            }
            p += entry_len;
            valid_count += 1;
        }
        l.entries.reserve_exact(valid_count);
        l.names.reserve_exact(name_bytes);

        // Pass 2: parse each validated record.
        let mut p = 0usize;
        for _ in 0..valid_count {
            let entry_len = rd32(buf, p).unwrap() as usize;
            parse_bulk_entry(&buf[p..p + entry_len], l);
            p += entry_len;
        }
    });
}

fn parse_bulk_entry(b: &[u8], l: &mut DirListing) {
    let (Some(common), Some(dirattr), Some(fileattr)) = (rd32(b, 4), rd32(b, 12), rd32(b, 16)) else {
        return;
    };

    let mut f = 24usize;
    let mut entry_had_error = false;
    if common & ATTR_CMN_ERROR != 0 {
        let Some(err) = rd32(b, f) else { return };
        f += 4;
        if err != 0 {
            entry_had_error = true;
        }
    }
    if common & libc::ATTR_CMN_NAME == 0 {
        return;
    }

    let (Some(off_raw), Some(name_len_raw)) = (rd32(b, f), rd32(b, f + 4)) else {
        return;
    };
    let name_rel_off = off_raw as i32 as isize;
    let name_len = name_len_raw as usize;
    let Some(name_start) = f.checked_add_signed(name_rel_off) else {
        return;
    };
    let str_len = name_len.saturating_sub(1);
    let Some(raw_name) = b.get(name_start..name_start + str_len) else {
        return;
    };
    if raw_name.is_empty() || raw_name.len() > u16::MAX as usize {
        return;
    }
    f += 8;

    let mut kind_flags = KIND_OTHER;
    if entry_had_error {
        kind_flags |= FLAG_ATTRS_UNKNOWN;
    }

    if common & libc::ATTR_CMN_OBJTYPE != 0 {
        if let Some(ot) = rd32(b, f) {
            kind_flags = (kind_flags & !0b11)
                | match ot {
                    1 => KIND_FILE,
                    2 => KIND_DIR,
                    5 => KIND_LINK,
                    _ => KIND_OTHER,
                };
        }
        f += 4;
    }

    let mut crtime = 0i64;
    if common & libc::ATTR_CMN_CRTIME != 0 {
        if let Some(sec) = rd64(b, f) {
            crtime = sec as i64;
        }
        f += 16;
    }

    let mut mtime = 0i64;
    if common & libc::ATTR_CMN_MODTIME != 0 {
        if let Some(sec) = rd64(b, f) {
            mtime = sec as i64;
        }
        f += 16;
    }

    let mut raw_flags = 0u32;
    if common & libc::ATTR_CMN_FLAGS != 0 {
        if let Some(fl) = rd32(b, f) {
            raw_flags = fl;
            if raw_flags & libc::UF_HIDDEN != 0 {
                kind_flags |= FLAG_HIDDEN;
            }
            if raw_flags & SF_DATALESS != 0 {
                kind_flags |= FLAG_DATALESS;
            }
            if raw_flags & SF_FIRMLINK != 0 {
                kind_flags |= FLAG_FIRMLINK;
            }
        }
        f += 4;
    }

    let mut inode = 0u64;
    if common & libc::ATTR_CMN_FILEID != 0 {
        if let Some(ino) = rd64(b, f) {
            inode = ino;
        }
        f += 8;
    }

    let mut maybe_empty = false;
    if dirattr & libc::ATTR_DIR_ENTRYCOUNT != 0 {
        if let Some(ec) = rd32(b, f) {
            if ec == 0 && (raw_flags & SF_FIRMLINK == 0) {
                maybe_empty = true;
            }
        }
        f += 4;
    }

    if dirattr & libc::ATTR_DIR_MOUNTSTATUS != 0 {
        if let Some(ms) = rd32(b, f) {
            if ms & (libc::DIR_MNTSTATUS_MNTPOINT | DIR_MNTSTATUS_TRIGGER) != 0 {
                kind_flags |= FLAG_MOUNT;
            }
        }
        f += 4;
    }

    let mut size = 0u64;
    if fileattr & libc::ATTR_FILE_DATALENGTH != 0 {
        if let Some(sz) = rd64(b, f) {
            size = sz;
            kind_flags |= FLAG_SIZE_VALID;
        }
    }

    l.entries.push(RawEntry {
        name_off: l.names.len() as u32,
        name_len: raw_name.len() as u16,
        kind_flags,
        maybe_empty,
        size,
        mtime,
        crtime,
        inode,
        child_dir: NONE,
    });
    l.names.extend_from_slice(raw_name);
}
