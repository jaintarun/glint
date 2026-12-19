//! Native macOS CoreServices `FSEventStream` watcher with zero external crate dependencies.
//!
//! Lifetime & Shutdown Safety (Gate 2 hardened):
//! - Callback state is reference-counted via `Arc<CallbackState>` with CoreServices
//!   `retain`/`release` callbacks in `FSEventStreamContext`, so Apple's FSEvents framework
//!   never holds a dangling pointer.
//! - `Drop` stops and invalidates the stream, then issues a `dispatch_sync_f` barrier on
//!   the serial dispatch queue to guarantee any in-flight callback has completely exited
//!   before releasing resources.

use std::ffi::{CStr, CString, c_void};
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};

use rustc_hash::FxHashSet;

use crate::overlay::FsEventBatch;

#[cfg(target_os = "macos")]
mod mac {
    use super::*;

    pub type CFAllocatorRef = *const c_void;
    pub type CFStringRef = *const c_void;
    pub type CFArrayRef = *const c_void;
    pub type CFUUIDRef = *const c_void;
    pub type FSEventStreamRef = *mut c_void;
    pub type ConstFSEventStreamRef = *const c_void;
    pub type DispatchQueueRef = *mut c_void;
    pub type FSEventStreamEventId = u64;
    pub type FSEventStreamEventFlags = u32;
    pub type FSEventStreamCreateFlags = u32;

    pub const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
    pub const K_FS_EVENT_STREAM_EVENT_ID_SINCE_NOW: u64 = 0xFFFF_FFFF_FFFF_FFFF;

    pub const K_CREATE_FLAG_WATCH_ROOT: FSEventStreamCreateFlags = 0x0000_0004;
    pub const K_CREATE_FLAG_IGNORE_SELF: FSEventStreamCreateFlags = 0x0000_0008;
    pub const K_CREATE_FLAG_FILE_EVENTS: FSEventStreamCreateFlags = 0x0000_0010;

    pub const K_EVENT_FLAG_MUST_SCAN_SUB_DIRS: FSEventStreamEventFlags = 0x0000_0001;
    pub const K_EVENT_FLAG_USER_DROPPED: FSEventStreamEventFlags = 0x0000_0002;
    pub const K_EVENT_FLAG_KERNEL_DROPPED: FSEventStreamEventFlags = 0x0000_0004;
    pub const K_EVENT_FLAG_IDS_WRAPPED: FSEventStreamEventFlags = 0x0000_0008;
    pub const K_EVENT_FLAG_ROOT_CHANGED: FSEventStreamEventFlags = 0x0000_0020;
    pub const K_EVENT_FLAG_ITEM_RENAMED: FSEventStreamEventFlags = 0x0000_0800;
    pub const K_EVENT_FLAG_ITEM_IS_FILE: FSEventStreamEventFlags = 0x0001_0000;
    pub const K_EVENT_FLAG_ITEM_IS_DIR: FSEventStreamEventFlags = 0x0002_0000;
    pub const K_EVENT_FLAG_ITEM_IS_SYMLINK: FSEventStreamEventFlags = 0x0004_0000;

    #[repr(C)]
    pub struct CFUUIDBytes {
        pub bytes: [u8; 16],
    }

    #[repr(C)]
    pub struct FSEventStreamContext {
        pub version: isize,
        pub info: *mut c_void,
        pub retain: Option<extern "C" fn(*const c_void) -> *const c_void>,
        pub release: Option<extern "C" fn(*const c_void)>,
        pub copy_description: Option<extern "C" fn(*const c_void) -> CFStringRef>,
    }

    pub type FSEventStreamCallback = extern "C" fn(
        stream_ref: ConstFSEventStreamRef,
        client_callback_info: *mut c_void,
        num_events: usize,
        event_paths: *mut c_void,
        event_flags: *const FSEventStreamEventFlags,
        event_ids: *const FSEventStreamEventId,
    );

    #[link(name = "CoreServices", kind = "framework")]
    unsafe extern "C" {
        pub fn FSEventsGetCurrentEventId() -> FSEventStreamEventId;
        pub fn FSEventsCopyUUIDForDevice(dev: libc::dev_t) -> CFUUIDRef;
        pub fn FSEventStreamCreate(
            allocator: CFAllocatorRef,
            callback: FSEventStreamCallback,
            context: *mut FSEventStreamContext,
            paths_to_watch: CFArrayRef,
            since_when: FSEventStreamEventId,
            latency: f64,
            flags: FSEventStreamCreateFlags,
        ) -> FSEventStreamRef;
        pub fn FSEventStreamSetDispatchQueue(stream: FSEventStreamRef, q: DispatchQueueRef);
        pub fn FSEventStreamStart(stream: FSEventStreamRef) -> bool;
        pub fn FSEventStreamStop(stream: FSEventStreamRef);
        pub fn FSEventStreamInvalidate(stream: FSEventStreamRef);
        pub fn FSEventStreamRelease(stream: FSEventStreamRef);
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        pub static kCFTypeArrayCallBacks: c_void;
        pub fn CFStringCreateWithBytes(
            alloc: CFAllocatorRef,
            bytes: *const u8,
            num_bytes: isize,
            encoding: u32,
            is_external_representation: u8,
        ) -> CFStringRef;
        pub fn CFArrayCreate(
            allocator: CFAllocatorRef,
            values: *const *const c_void,
            num_values: isize,
            callbacks: *const c_void,
        ) -> CFArrayRef;
        pub fn CFUUIDGetUUIDBytes(uuid: CFUUIDRef) -> CFUUIDBytes;
        pub fn CFRelease(cf: *const c_void);
    }

    unsafe extern "C" {
        pub fn dispatch_queue_create(label: *const libc::c_char, attr: *const c_void) -> DispatchQueueRef;
        pub fn dispatch_sync_f(
            queue: DispatchQueueRef,
            context: *mut c_void,
            work: extern "C" fn(*mut c_void),
        );
        pub fn dispatch_release(obj: *mut c_void);
    }
}

/// Canonicalize a macOS FSEvents path: strips `/System/Volumes/Data` prefix when present.
pub fn canonicalize_event_path(raw: &str) -> String {
    if raw == "/System/Volumes/Data" || raw == "/System/Volumes/Data/" {
        return "/".to_string();
    }
    if let Some(rest) = raw.strip_prefix("/System/Volumes/Data/") {
        return format!("/{rest}");
    }
    let trimmed = raw.trim_end_matches('/');
    if trimmed.is_empty() {
        "/".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Return the current system-wide FSEvents event ID watermark (capture BEFORE walking!).
#[cfg(target_os = "macos")]
pub fn current_event_id() -> u64 {
    unsafe { mac::FSEventsGetCurrentEventId() }
}

#[cfg(not(target_os = "macos"))]
pub fn current_event_id() -> u64 {
    0
}

/// Return the 16-byte FSEvents stream UUID for the volume hosting `path`.
#[cfg(target_os = "macos")]
pub fn volume_uuid_for_path(path: &Path) -> io::Result<[u8; 16]> {
    let target = if path == Path::new("/") && Path::new("/System/Volumes/Data").exists() {
        Path::new("/System/Volumes/Data")
    } else {
        path
    };
    let cpath = CString::new(target.as_os_str().as_encoded_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL"))?;
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::stat(cpath.as_ptr(), &mut st) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let uuid_ref = unsafe { mac::FSEventsCopyUUIDForDevice(st.st_dev) };
    if uuid_ref.is_null() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "FSEventsCopyUUIDForDevice returned null",
        ));
    }
    let bytes = unsafe { mac::CFUUIDGetUUIDBytes(uuid_ref) }.bytes;
    unsafe { mac::CFRelease(uuid_ref) };
    Ok(bytes)
}

#[cfg(not(target_os = "macos"))]
pub fn volume_uuid_for_path(_path: &Path) -> io::Result<[u8; 16]> {
    Ok([0u8; 16])
}

struct CallbackState {
    tx: Sender<FsEventBatch>,
    root_prefix: String,
}

#[cfg(target_os = "macos")]
extern "C" fn context_retain(info: *const c_void) -> *const c_void {
    if !info.is_null() {
        unsafe {
            Arc::increment_strong_count(info as *const CallbackState);
        }
    }
    info
}

#[cfg(target_os = "macos")]
extern "C" fn context_release(info: *const c_void) {
    if !info.is_null() {
        unsafe {
            Arc::decrement_strong_count(info as *const CallbackState);
        }
    }
}

#[cfg(target_os = "macos")]
extern "C" fn drain_noop(_ctx: *mut c_void) {}

#[cfg(target_os = "macos")]
extern "C" fn fsevents_callback(
    _stream_ref: mac::ConstFSEventStreamRef,
    client_callback_info: *mut c_void,
    num_events: usize,
    event_paths: *mut c_void,
    event_flags: *const mac::FSEventStreamEventFlags,
    event_ids: *const mac::FSEventStreamEventId,
) {
    if client_callback_info.is_null() || num_events == 0 {
        return;
    }
    let state = unsafe { &*(client_callback_info as *const CallbackState) };
    let paths_ptr = event_paths as *const *const libc::c_char;
    let flags_slice = unsafe { std::slice::from_raw_parts(event_flags, num_events) };
    let ids_slice = unsafe { std::slice::from_raw_parts(event_ids, num_events) };

    let mut batch = FsEventBatch::default();
    let mut seen_dirty_dirs: FxHashSet<String> = FxHashSet::default();
    let mut seen_dirty_files: FxHashSet<String> = FxHashSet::default();
    let mut seen_rescan: FxHashSet<String> = FxHashSet::default();

    for i in 0..num_events {
        let ev_id = ids_slice[i];
        if ev_id > batch.max_event_id {
            batch.max_event_id = ev_id;
        }
        let fl = flags_slice[i];
        let raw_c = unsafe { *paths_ptr.add(i) };
        if raw_c.is_null() {
            continue;
        }
        let raw_s = unsafe { CStr::from_ptr(raw_c) }.to_string_lossy();
        let canon = canonicalize_event_path(&raw_s);

        if fl
            & (mac::K_EVENT_FLAG_IDS_WRAPPED
                | mac::K_EVENT_FLAG_ROOT_CHANGED
                | mac::K_EVENT_FLAG_USER_DROPPED
                | mac::K_EVENT_FLAG_KERNEL_DROPPED)
            != 0
        {
            batch.full_rescan_needed = true;
            continue;
        }
        if fl & mac::K_EVENT_FLAG_MUST_SCAN_SUB_DIRS != 0 {
            if canon == state.root_prefix {
                batch.full_rescan_needed = true;
            } else if seen_rescan.insert(canon.clone()) {
                batch.must_rescan_roots.push(canon);
            }
            continue;
        }

        let is_dir = (fl & mac::K_EVENT_FLAG_ITEM_IS_DIR) != 0;
        let is_file_or_link =
            (fl & (mac::K_EVENT_FLAG_ITEM_IS_FILE | mac::K_EVENT_FLAG_ITEM_IS_SYMLINK)) != 0;
        let is_renamed = (fl & mac::K_EVENT_FLAG_ITEM_RENAMED) != 0;

        if !is_dir && is_file_or_link {
            // Fast incremental single-file path (`lstat` + binary search — avoids full `getattrlistbulk`
            // on 100k+ entry directories like browser caches or `/var/folders/.../T`!).
            if (state.root_prefix == "/" || canon.starts_with(&state.root_prefix))
                && seen_dirty_files.insert(canon.clone())
            {
                batch.dirty_files.push(canon.clone());
            }
            // For renamed files, also queue the parent dir so case-only APFS renames reconcile cleanly
            // (huge dirs are adaptively debounced inside `LiveIndex` while `dirty_files` updates instantly).
            if is_renamed {
                if let Some(parent) = Path::new(&canon).parent().and_then(|p| p.to_str()) {
                    let p_str = if parent.is_empty() { "/" } else { parent };
                    if (state.root_prefix == "/" || p_str.starts_with(&state.root_prefix))
                        && !seen_dirty_dirs.contains(p_str)
                    {
                        let owned = p_str.to_string();
                        seen_dirty_dirs.insert(owned.clone());
                        batch.dirty_dirs.push(owned);
                    }
                }
            }
            continue;
        }

        if let Some(parent) = Path::new(&canon).parent().and_then(|p| p.to_str()) {
            let p_str = if parent.is_empty() { "/" } else { parent };
            if (state.root_prefix == "/" || p_str.starts_with(&state.root_prefix))
                && !seen_dirty_dirs.contains(p_str)
            {
                let owned = p_str.to_string();
                seen_dirty_dirs.insert(owned.clone());
                batch.dirty_dirs.push(owned);
            }
        }
        if is_dir
            && (state.root_prefix == "/" || canon.starts_with(&state.root_prefix))
            && seen_dirty_dirs.insert(canon.clone())
        {
            batch.dirty_dirs.push(canon);
        }
    }

    if !batch.dirty_files.is_empty()
        || !batch.dirty_dirs.is_empty()
        || !batch.must_rescan_roots.is_empty()
        || batch.full_rescan_needed
    {
        let _ = state.tx.send(batch);
    }
}

/// Active native macOS FSEvents stream handle. Stops, invalidates, drains the serial
/// GCD queue, and releases all CoreServices resources cleanly on `Drop`.
pub struct FsEventWatcher {
    #[cfg(target_os = "macos")]
    stream: mac::FSEventStreamRef,
    #[cfg(target_os = "macos")]
    queue: mac::DispatchQueueRef,
    rx: Receiver<FsEventBatch>,
}

unsafe impl Send for FsEventWatcher {}

impl FsEventWatcher {
    /// Start watching `watch_root` starting at `since_event_id` (or `None` for "since now")
    /// with coalescing `latency_secs` (recommended `0.1`–`0.25`s).
    #[cfg(target_os = "macos")]
    pub fn start(
        watch_root: &Path,
        since_event_id: Option<u64>,
        latency_secs: f64,
        ignore_self: bool,
    ) -> io::Result<Self> {
        let resolved = std::fs::canonicalize(watch_root).unwrap_or_else(|_| watch_root.to_path_buf());
        let root_str = resolved
            .to_str()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "non-UTF8 watch root"))?;
        let canon_root = canonicalize_event_path(root_str);

        let (tx, rx) = mpsc::channel();
        let state_arc = Arc::new(CallbackState {
            tx,
            root_prefix: canon_root.clone(),
        });
        let raw_info = Arc::into_raw(state_arc) as *mut c_void;

        unsafe {
            let cf_path = mac::CFStringCreateWithBytes(
                std::ptr::null(),
                canon_root.as_bytes().as_ptr(),
                canon_root.len() as isize,
                mac::K_CF_STRING_ENCODING_UTF8,
                0,
            );
            if cf_path.is_null() {
                drop(Arc::from_raw(raw_info as *const CallbackState));
                return Err(io::Error::new(io::ErrorKind::Other, "CFStringCreateWithBytes failed"));
            }
            let values = [cf_path];
            let cf_arr = mac::CFArrayCreate(
                std::ptr::null(),
                values.as_ptr(),
                1,
                &raw const mac::kCFTypeArrayCallBacks,
            );
            mac::CFRelease(cf_path);
            if cf_arr.is_null() {
                drop(Arc::from_raw(raw_info as *const CallbackState));
                return Err(io::Error::new(io::ErrorKind::Other, "CFArrayCreate failed"));
            }

            // CoreServices retains via `context_retain` and releases via `context_release`!
            let mut context = mac::FSEventStreamContext {
                version: 0,
                info: raw_info,
                retain: Some(context_retain),
                release: Some(context_release),
                copy_description: None,
            };

            // Omit `K_CREATE_FLAG_NO_DEFER` so CoreServices actually coalesces bursts
            // over `latency_secs` instead of firing immediately on the leading edge.
            let mut flags = mac::K_CREATE_FLAG_FILE_EVENTS | mac::K_CREATE_FLAG_WATCH_ROOT;
            if ignore_self {
                flags |= mac::K_CREATE_FLAG_IGNORE_SELF;
            }
            let since = since_event_id.unwrap_or(mac::K_FS_EVENT_STREAM_EVENT_ID_SINCE_NOW);

            let stream = mac::FSEventStreamCreate(
                std::ptr::null(),
                fsevents_callback,
                &mut context,
                cf_arr,
                since,
                latency_secs.max(0.01),
                flags,
            );
            mac::CFRelease(cf_arr);
            // Release our initial Arc ownership; if FSEventStreamCreate succeeded it retained its own!
            drop(Arc::from_raw(raw_info as *const CallbackState));

            if stream.is_null() {
                return Err(io::Error::new(io::ErrorKind::Other, "FSEventStreamCreate failed"));
            }

            let label = CString::new("dev.glint.fsevents").unwrap();
            let queue = mac::dispatch_queue_create(label.as_ptr(), std::ptr::null());
            if queue.is_null() {
                mac::FSEventStreamRelease(stream);
                return Err(io::Error::new(io::ErrorKind::Other, "dispatch_queue_create failed"));
            }

            mac::FSEventStreamSetDispatchQueue(stream, queue);
            if !mac::FSEventStreamStart(stream) {
                mac::FSEventStreamInvalidate(stream);
                mac::dispatch_sync_f(queue, std::ptr::null_mut(), drain_noop);
                mac::FSEventStreamRelease(stream);
                mac::dispatch_release(queue);
                return Err(io::Error::new(io::ErrorKind::Other, "FSEventStreamStart failed"));
            }

            Ok(Self { stream, queue, rx })
        }
    }

    #[cfg(not(target_os = "macos"))]
    pub fn start(
        _watch_root: &Path,
        _since_event_id: Option<u64>,
        _latency_secs: f64,
        _ignore_self: bool,
    ) -> io::Result<Self> {
        let (_tx, rx) = mpsc::channel();
        Ok(Self { rx })
    }

    pub fn receiver(&self) -> &Receiver<FsEventBatch> {
        &self.rx
    }
}

impl Drop for FsEventWatcher {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        unsafe {
            if !self.stream.is_null() {
                mac::FSEventStreamStop(self.stream);
                mac::FSEventStreamInvalidate(self.stream);
                // Drain serial GCD queue so any in-flight callback has completely exited
                // before releasing the stream and queue!
                if !self.queue.is_null() {
                    mac::dispatch_sync_f(self.queue, std::ptr::null_mut(), drain_noop);
                }
                mac::FSEventStreamRelease(self.stream);
                self.stream = std::ptr::null_mut();
            }
            if !self.queue.is_null() {
                mac::dispatch_release(self.queue);
                self.queue = std::ptr::null_mut();
            }
        }
    }
}
