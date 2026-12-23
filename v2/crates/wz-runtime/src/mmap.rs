//! Safe read-only shared file mapping for immutable snapshots and metadata.
//!
//! On Unix platforms, this maps the file read-only via `libc::mmap(..., PROT_READ, MAP_SHARED)`
//! and releases it via `libc::munmap` in `Drop`. On Windows, this creates a read-only section
//! via `CreateFileMappingW(PAGE_READONLY)` + `MapViewOfFile(FILE_MAP_READ)`, closes the mapping
//! handle immediately (the view holds an OS reference), and releases the view via `UnmapViewOfFile`
//! in `Drop`. On other platforms, it falls back safely to reading the file bytes into an owned
//! heap buffer.

use std::fs::File;
use std::io;
#[cfg(not(any(unix, windows)))]
use std::io::Read;
use std::ops::Deref;
#[cfg(unix)]
use std::os::fd::AsRawFd;
#[cfg(windows)]
use std::os::windows::io::AsRawHandle;
#[cfg(any(unix, windows))]
use std::ptr::NonNull;

#[cfg(windows)]
mod win {
    use std::ffi::c_void;

    pub(super) const PAGE_READONLY: u32 = 0x02;
    pub(super) const FILE_MAP_READ: u32 = 0x04;
    pub(super) type Handle = *mut c_void;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub(super) fn CreateFileMappingW(
            file: Handle,
            security_attributes: *const c_void,
            protect: u32,
            max_size_high: u32,
            max_size_low: u32,
            name: *const u16,
        ) -> Handle;
        pub(super) fn MapViewOfFile(
            file_mapping_object: Handle,
            desired_access: u32,
            file_offset_high: u32,
            file_offset_low: u32,
            number_of_bytes_to_map: usize,
        ) -> *mut c_void;
        pub(super) fn UnmapViewOfFile(base_address: *const c_void) -> i32;
        pub(super) fn CloseHandle(object: Handle) -> i32;
    }
}

/// Immutable read-only memory region backed by shared OS file mapping on Unix/Windows (or an
/// owned buffer on other targets).
pub(crate) struct MappedFile {
    #[cfg(any(unix, windows))]
    ptr: NonNull<u8>,
    #[cfg(any(unix, windows))]
    len: usize,
    #[cfg(not(any(unix, windows)))]
    bytes: Box<[u8]>,
}

// SAFETY: The mapped region is strictly read-only (`PROT_READ` / `PAGE_READONLY` + `FILE_MAP_READ`)
// and immutable for the lifetime of `MappedFile`. Unmapping occurs only in `Drop` when no `&[u8]`
// borrows exist.
#[cfg(any(unix, windows))]
unsafe impl Send for MappedFile {}
#[cfg(any(unix, windows))]
unsafe impl Sync for MappedFile {}

impl MappedFile {
    /// Maps an already-opened regular file with exact byte length `len`.
    ///
    /// Callers must verify `len` against any application-level ceiling before calling this.
    #[cfg(unix)]
    pub(crate) fn map_file(file: &File, len: usize) -> io::Result<Self> {
        if len == 0 {
            return Ok(Self {
                ptr: NonNull::dangling(),
                len: 0,
            });
        }

        // SAFETY: `file` is a valid open descriptor; `len > 0`; `PROT_READ | MAP_SHARED`
        // creates an immutable shared mapping owned by this `MappedFile`.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let ptr = NonNull::new(raw.cast::<u8>()).ok_or_else(|| {
            // SAFETY: non-MAP_FAILED null should not happen on POSIX, but clean up defensively.
            unsafe {
                libc::munmap(raw, len);
            }
            io::Error::other("mmap returned null pointer")
        })?;
        Ok(Self { ptr, len })
    }

    /// Maps an already-opened regular file read-only via Win32 `CreateFileMappingW` and
    /// `MapViewOfFile`.
    ///
    /// Zero-byte files return an empty dangling slice without calling Win32 mapping APIs
    /// (since `CreateFileMappingW` rejects zero-length files).
    #[cfg(windows)]
    pub(crate) fn map_file(file: &File, len: usize) -> io::Result<Self> {
        if len == 0 {
            return Ok(Self {
                ptr: NonNull::dangling(),
                len: 0,
            });
        }

        let len_u64 = len as u64;
        let max_size_high = (len_u64 >> 32) as u32;
        let max_size_low = len_u64 as u32;

        // SAFETY: `file` is a valid open file handle; `len > 0`; `PAGE_READONLY` creates a
        // read-only anonymous file mapping object with no inheritable security descriptor.
        let mapping = unsafe {
            win::CreateFileMappingW(
                file.as_raw_handle().cast(),
                std::ptr::null(),
                win::PAGE_READONLY,
                max_size_high,
                max_size_low,
                std::ptr::null(),
            )
        };
        if mapping.is_null() {
            return Err(io::Error::last_os_error());
        }

        // SAFETY: `mapping` is a valid non-null `PAGE_READONLY` file mapping handle and `len > 0`.
        let view = unsafe { win::MapViewOfFile(mapping, win::FILE_MAP_READ, 0, 0, len) };
        let map_err = if view.is_null() {
            Some(io::Error::last_os_error())
        } else {
            None
        };

        // SAFETY: Closing the section handle immediately is valid on Windows because a mapped
        // view holds an internal kernel reference until `UnmapViewOfFile` is called.
        unsafe {
            let _ = win::CloseHandle(mapping);
        }

        if let Some(err) = map_err {
            return Err(err);
        }
        let ptr = NonNull::new(view.cast::<u8>())
            .ok_or_else(|| io::Error::other("MapViewOfFile returned null pointer"))?;
        Ok(Self { ptr, len })
    }

    #[cfg(not(any(unix, windows)))]
    pub(crate) fn map_file(file: &File, len: usize) -> io::Result<Self> {
        let mut buf = vec![0u8; len];
        let mut reader = file;
        reader.read_exact(&mut buf)?;
        Ok(Self {
            bytes: buf.into_boxed_slice(),
        })
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        #[cfg(any(unix, windows))]
        {
            if self.len == 0 {
                return &[];
            }
            // SAFETY: `self.ptr` was returned by `mmap` / `MapViewOfFile` for `self.len` readable
            // bytes and remains valid until `Drop`.
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
        #[cfg(not(any(unix, windows)))]
        {
            &self.bytes
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        #[cfg(any(unix, windows))]
        {
            self.len
        }
        #[cfg(not(any(unix, windows)))]
        {
            self.bytes.len()
        }
    }
}

impl Deref for MappedFile {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

#[cfg(unix)]
impl Drop for MappedFile {
    fn drop(&mut self) {
        if self.len > 0 {
            // SAFETY: `self.ptr` and `self.len` came directly from a successful `libc::mmap`.
            unsafe {
                let _ = libc::munmap(self.ptr.as_ptr().cast::<libc::c_void>(), self.len);
            }
        }
    }
}

#[cfg(windows)]
impl Drop for MappedFile {
    fn drop(&mut self) {
        if self.len > 0 {
            // SAFETY: `self.ptr` came directly from a successful `MapViewOfFile`.
            unsafe {
                let _ = win::UnmapViewOfFile(self.ptr.as_ptr().cast());
            }
        }
    }
}

impl std::fmt::Debug for MappedFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MappedFile")
            .field("len", &self.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::Write;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn test_path(name: &str) -> std::path::PathBuf {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "wz-runtime-mmap-{name}-{}-{seq}.bin",
            std::process::id()
        ))
    }

    #[test]
    fn maps_zero_byte_file_without_os_error() {
        let path = test_path("empty");
        let file = File::create(&path).unwrap();
        drop(file);

        let file = File::open(&path).unwrap();
        let mapped = MappedFile::map_file(&file, 0).unwrap();
        assert_eq!(mapped.len(), 0);
        assert!(mapped.as_slice().is_empty());
        drop(mapped);
        drop(file);
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn maps_read_only_shared_across_threads_and_releases_on_drop() {
        let path = test_path("shared");
        let mut payload = Vec::with_capacity(64 * 1024 + 13);
        for i in 0usize..(64 * 1024 + 13) {
            payload.push((i.wrapping_mul(37).wrapping_add(11) & 0xFF) as u8);
        }
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&payload).unwrap();
            f.sync_all().unwrap();
        }

        let file1 = File::open(&path).unwrap();
        let map1 = Arc::new(MappedFile::map_file(&file1, payload.len()).unwrap());
        drop(file1); // Mapping remains valid after File handle is closed.

        let file2 = File::open(&path).unwrap();
        let map2 = MappedFile::map_file(&file2, payload.len()).unwrap();
        drop(file2);

        assert_eq!(map1.as_slice(), payload.as_slice());
        assert_eq!(map2.as_slice(), payload.as_slice());

        // Verify Send + Sync sharing across worker threads.
        let handles: Vec<_> = (0..4)
            .map(|tid| {
                let m = Arc::clone(&map1);
                let expected = payload.clone();
                std::thread::spawn(move || {
                    assert_eq!(m.len(), expected.len());
                    assert_eq!(m[tid], expected[tid]);
                    assert_eq!(m.as_slice(), expected.as_slice());
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }

        drop(map2);
        drop(map1);
        // After dropping all views, the backing file must be removable on Windows too.
        fs::remove_file(&path).unwrap();
    }
}
