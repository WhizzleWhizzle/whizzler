//! Host physical RAM detection shared by `whizzlerd-v2` worker RSS limits and purge delays.

#[cfg(windows)]
use super::win_mem;

/// Returns total physical host RAM in bytes when cheaply queryable from the OS.
pub(super) fn total_host_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let mut memsize: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: `hw.memsize` writes a 64-bit unsigned byte count into `memsize`.
        let rc = unsafe {
            libc::sysctlbyname(
                b"hw.memsize\0".as_ptr().cast::<libc::c_char>(),
                (&mut memsize as *mut u64).cast::<libc::c_void>(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && len == std::mem::size_of::<u64>() && memsize > 0 {
            Some(memsize)
        } else {
            None
        }
    }

    #[cfg(target_os = "linux")]
    {
        // SAFETY: `sysconf` with `_SC_PHYS_PAGES` and `_SC_PAGESIZE` has no preconditions.
        let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if pages > 0 && page_size > 0 {
            (pages as u64).checked_mul(page_size as u64)
        } else {
            None
        }
    }

    #[cfg(windows)]
    {
        win_mem::total_host_ram_bytes()
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
    {
        None
    }
}
