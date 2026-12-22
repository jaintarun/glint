//! macOS platform helpers: dataless file materialization guard, thread QoS, and FD limits.

/// Prevent the calling thread from triggering iCloud / FileProvider downloads
/// when stating or opening dataless placeholders.
/// Returns `Ok(())` on success or the OS error code on failure.
#[cfg(target_os = "macos")]
pub fn no_materialize() -> Result<(), i32> {
    unsafe extern "C" {
        fn setiopolicy_np(iotype: libc::c_int, scope: libc::c_int, policy: libc::c_int) -> libc::c_int;
    }
    // IOPOL_TYPE_VFS_MATERIALIZE_DATALESS_FILES = 3, IOPOL_SCOPE_THREAD = 1,
    // IOPOL_VFS_MATERIALIZE_DATALESS_FILES_OFF = 1
    let rc = unsafe { setiopolicy_np(3, 1, 1) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(rc))
    }
}

#[cfg(not(target_os = "macos"))]
pub fn no_materialize() -> Result<(), i32> {
    Ok(())
}

/// Pin search worker threads to Apple Silicon performance cores (QOS_CLASS_USER_INTERACTIVE).
#[cfg(target_os = "macos")]
pub fn set_user_interactive_qos() -> Result<(), i32> {
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: libc::c_int) -> libc::c_int;
    }
    // QOS_CLASS_USER_INTERACTIVE = 0x21
    let rc = unsafe { pthread_set_qos_class_self_np(0x21, 0) };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

#[cfg(not(target_os = "macos"))]
pub fn set_user_interactive_qos() -> Result<(), i32> {
    Ok(())
}

#[cfg(target_os = "macos")]
fn max_files_per_proc() -> Option<u64> {
    let name = b"kern.maxfilesperproc\0";
    let mut val: libc::c_int = 0;
    let mut size = std::mem::size_of::<libc::c_int>();
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr() as *const libc::c_char,
            (&mut val as *mut libc::c_int).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && val > 0 {
        Some(val as u64)
    } else {
        None
    }
}

/// Raise RLIMIT_NOFILE soft limit (clamped to `kern.maxfilesperproc` on macOS)
/// so deep parallel `openat()` directory walks never hit EMFILE.
pub fn raise_fd_limit() -> Result<u64, i32> {
    unsafe {
        let mut r: libc::rlimit = std::mem::zeroed();
        if libc::getrlimit(libc::RLIMIT_NOFILE, &mut r) != 0 {
            return Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(-1));
        }
        let mut target = r.rlim_max.min(65536);
        #[cfg(target_os = "macos")]
        if let Some(sys_max) = max_files_per_proc() {
            target = target.min(sys_max);
        }
        if r.rlim_cur < target {
            r.rlim_cur = target;
            if libc::setrlimit(libc::RLIMIT_NOFILE, &r) != 0 {
                return Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(-1));
            }
        }
        Ok(r.rlim_cur)
    }
}

/// Return the current local timezone offset from UTC in seconds (e.g. `-18000` for EST).
pub fn local_utc_offset_secs(unix_ts: i64) -> i64 {
    unsafe {
        let t = unix_ts as libc::time_t;
        let mut tm: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&t, &mut tm).is_null() {
            return 0;
        }
        tm.tm_gmtoff as i64
    }
}

/// Ask the OS allocator to purge freed dirty pages back to the kernel immediately.
///
/// On macOS, `xzone_malloc` / `libmalloc` retains freed arenas after bursts (indexing,
/// compaction, large directory diffs, or preview decoding) which inflates `phys_footprint`.
/// Calling `malloc_zone_pressure_relief(NULL, 0)` releases empty/reclaimable pages across
/// all default zones with minimal CPU cost.
#[cfg(target_os = "macos")]
pub fn release_unused_memory() {
    unsafe extern "C" {
        fn malloc_zone_pressure_relief(zone: *mut libc::c_void, goal: libc::size_t) -> libc::size_t;
    }
    unsafe {
        let _ = malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
    }
}

#[cfg(not(target_os = "macos"))]
pub fn release_unused_memory() {}

/// Lightweight self-process resource telemetry (single `proc_pid_rusage` syscall on macOS).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcessStats {
    pub phys_footprint_bytes: u64,
    pub resident_bytes: u64,
    pub cpu_user_ms: u64,
    pub cpu_sys_ms: u64,
    pub idle_wakeups: u64,
}

#[cfg(target_os = "macos")]
pub fn current_process_stats() -> Option<ProcessStats> {
    // RUSAGE_INFO_V4 = 4 (macOS 10.13+)
    let mut info: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V4,
            (&mut info as *mut libc::rusage_info_v4).cast(),
        )
    };
    if rc != 0 {
        return None;
    }
    // Convert Mach absolute time ticks (ri_user_time / ri_system_time) to milliseconds.
    #[repr(C)]
    struct MachTimebaseInfo {
        numer: u32,
        denom: u32,
    }
    unsafe extern "C" {
        fn mach_timebase_info(info: *mut MachTimebaseInfo) -> libc::c_int;
    }
    let mut tb = MachTimebaseInfo { numer: 1, denom: 1 };
    unsafe {
        mach_timebase_info(&mut tb);
    }
    let to_ms = |ticks: u64| -> u64 {
        ((ticks as u128 * tb.numer as u128) / (tb.denom as u128 * 1_000_000)) as u64
    };
    Some(ProcessStats {
        phys_footprint_bytes: info.ri_phys_footprint,
        resident_bytes: info.ri_resident_size,
        cpu_user_ms: to_ms(info.ri_user_time),
        cpu_sys_ms: to_ms(info.ri_system_time),
        idle_wakeups: info.ri_pkg_idle_wkups,
    })
}

#[cfg(not(target_os = "macos"))]
pub fn current_process_stats() -> Option<ProcessStats> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_stats_and_pressure_relief_work() {
        release_unused_memory();
        #[cfg(target_os = "macos")]
        {
            let st = current_process_stats().expect("proc_pid_rusage should succeed on macOS");
            assert!(st.phys_footprint_bytes > 0);
            assert!(st.resident_bytes > 0);
        }
    }
}
