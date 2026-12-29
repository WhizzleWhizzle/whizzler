//! Range-safe executable slab allocator (`MAP_JIT` on macOS ARM64, `mmap` RW->RX
//! on Linux), per-slab GOT / `DW.ref` pools, absolute branch veneers, icache
//! invalidation, and DWARF `.eh_frame` registration (`__register_frame`).

use std::ffi::{c_int, c_void};
use std::ptr;

use rustc_hash::FxHashMap;
use wz_target::Arch;

#[cfg(target_os = "macos")]
const PROT_READ: c_int = 0x1;
#[cfg(target_os = "macos")]
const PROT_WRITE: c_int = 0x2;
#[cfg(target_os = "macos")]
const PROT_EXEC: c_int = 0x4;
#[cfg(target_os = "macos")]
const MAP_PRIVATE: c_int = 0x0002;
#[cfg(target_os = "macos")]
const MAP_ANON: c_int = 0x1000;
#[cfg(target_os = "macos")]
const MAP_JIT: c_int = 0x0800;

#[cfg(target_os = "linux")]
const PROT_READ: c_int = 0x1;
#[cfg(target_os = "linux")]
const PROT_WRITE: c_int = 0x2;
#[cfg(target_os = "linux")]
const PROT_EXEC: c_int = 0x4;
#[cfg(target_os = "linux")]
const MAP_PRIVATE: c_int = 0x02;
#[cfg(target_os = "linux")]
const MAP_ANON: c_int = 0x20;

const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    #[cfg(not(target_os = "macos"))]
    fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn sysconf(name: c_int) -> isize;
    fn __register_frame(begin: *const c_void);
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn pthread_jit_write_protect_np(enabled: c_int);
    fn sys_icache_invalidate(start: *mut c_void, len: usize);
}

#[cfg(target_os = "macos")]
const SC_PAGESIZE: c_int = 29;
#[cfg(target_os = "linux")]
const SC_PAGESIZE: c_int = 30;

/// Returns the host OS page size (at least 4096).
pub fn page_size() -> usize {
    // SAFETY: `sysconf(_SC_PAGESIZE)` is a pure read-only query.
    let ps = unsafe { sysconf(SC_PAGESIZE) };
    if ps > 0 {
        (ps as usize).max(4096)
    } else {
        16384
    }
}

pub fn align_up(v: usize, align: usize) -> usize {
    let a = align.max(1);
    let rem = v % a;
    if rem == 0 { v } else { v + (a - rem) }
}

/// One contiguous per-generation memory slab holding code + veneers + data + GOT + `.eh_frame`.
///
/// While staging, `published` is `false` so dropping the slab on any error cleanly
/// unmaps it. Once published into live dispatch slots, `mark_published()` sets
/// `published = true` and the slab is retained for process lifetime so in-flight
/// frames and unwind metadata remain valid indefinitely.
pub struct MappedSlab {
    base: *mut u8,
    total_len: usize,
    code_len: usize,
    #[allow(dead_code)]
    uses_map_jit: bool,
    published: bool,
    unwind_registered: bool,
}

// SAFETY: Once finalized (`PROT_READ | PROT_EXEC` for code, read-only/shared for data),
// slab memory is immutable and safe to share across all threads in the process.
unsafe impl Send for MappedSlab {}
unsafe impl Sync for MappedSlab {}

impl MappedSlab {
    /// Allocates a writable staging slab with `code_len` bytes for executable code/veneers
    /// (page-aligned) followed by `data_len` bytes for rodata/data/GOT/`.eh_frame`.
    pub fn allocate(code_len: usize, data_len: usize) -> Result<Self, String> {
        let ps = page_size();
        let aligned_code = align_up(code_len.max(1), ps);
        let aligned_data = align_up(data_len.max(1), ps);
        let total_len = aligned_code
            .checked_add(aligned_data)
            .ok_or_else(|| "live slab size overflow".to_owned())?;

        #[cfg(target_os = "macos")]
        let (ptr, uses_map_jit) = {
            // SAFETY: anonymous MAP_JIT allocation on macOS ARM64.
            let p = unsafe {
                mmap(
                    ptr::null_mut(),
                    total_len,
                    PROT_READ | PROT_WRITE | PROT_EXEC,
                    MAP_PRIVATE | MAP_ANON | MAP_JIT,
                    -1,
                    0,
                )
            };
            if p == MAP_FAILED || p.is_null() {
                return Err(format!(
                    "mmap(MAP_JIT, {total_len}) failed: {}",
                    std::io::Error::last_os_error()
                ));
            }
            (p, true)
        };

        #[cfg(target_os = "linux")]
        let (ptr, uses_map_jit) = {
            // SAFETY: anonymous RW allocation; code region transitions to RX in `finalize_executable`.
            let p = unsafe {
                mmap(
                    ptr::null_mut(),
                    total_len,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANON,
                    -1,
                    0,
                )
            };
            if p == MAP_FAILED || p.is_null() {
                return Err(format!(
                    "mmap(RW, {total_len}) failed: {}",
                    std::io::Error::last_os_error()
                ));
            }
            (p, false)
        };

        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        let (ptr, uses_map_jit): (*mut c_void, bool) = {
            return Err("in-process live slab allocation is only supported on macOS and Linux".into());
        };

        Ok(Self {
            base: ptr.cast::<u8>(),
            total_len,
            code_len: aligned_code,
            uses_map_jit,
            published: false,
            unwind_registered: false,
        })
    }

    #[inline]
    pub fn base_addr(&self) -> usize {
        self.base as usize
    }

    #[inline]
    pub fn code_len(&self) -> usize {
        self.code_len
    }

    #[inline]
    pub fn total_len(&self) -> usize {
        self.total_len
    }

    /// Grants temporary write access to the slab (handling Apple Silicon `MAP_JIT` W^X
    /// toggle) and executes `f` with a mutable view of the entire slab.
    pub fn write_with<R>(&mut self, f: impl FnOnce(&mut [u8]) -> R) -> R {
        #[cfg(target_os = "macos")]
        if self.uses_map_jit {
            // SAFETY: toggles W^X write-enable on the calling thread for MAP_JIT pages.
            unsafe { pthread_jit_write_protect_np(0) };
        }
        // SAFETY: `self.base` is uniquely owned during staging and valid for `self.total_len`.
        let slice = unsafe { std::slice::from_raw_parts_mut(self.base, self.total_len) };
        let out = f(slice);
        #[cfg(target_os = "macos")]
        if self.uses_map_jit {
            // SAFETY: restores execute protection on the calling thread immediately after writing.
            unsafe { pthread_jit_write_protect_np(1) };
        }
        out
    }

    /// Flushes instruction cache and switches the code region to executable (`RX`).
    pub fn finalize_executable(&mut self) -> Result<(), String> {
        #[cfg(target_os = "macos")]
        {
            if self.uses_map_jit {
                // SAFETY: restore execute mode and flush ARM64 instruction cache for code pages.
                unsafe {
                    pthread_jit_write_protect_np(1);
                    sys_icache_invalidate(self.base.cast::<c_void>(), self.code_len);
                }
            }
            Ok(())
        }

        #[cfg(target_os = "linux")]
        {
            // SAFETY: transitions the page-aligned code prefix from RW to strict RX (W^X).
            let rc = unsafe { mprotect(self.base.cast::<c_void>(), self.code_len, PROT_READ | PROT_EXEC) };
            if rc != 0 {
                return Err(format!(
                    "mprotect(RX, {}) failed: {}",
                    self.code_len,
                    std::io::Error::last_os_error()
                ));
            }
            #[cfg(target_arch = "aarch64")]
            {
                // Flush data/instruction caches on Linux AArch64.
                let start = self.base as usize;
                let end = start + self.code_len;
                let mut p = start & !63;
                while p < end {
                    // SAFETY: cache maintenance instructions on readable/executable VA range.
                    unsafe {
                        std::arch::asm!("dc cvau, {0}", in(reg) p, options(nostack, preserves_flags));
                    }
                    p += 64;
                }
                unsafe {
                    std::arch::asm!("dsb ish", options(nostack, preserves_flags));
                }
                let mut p = start & !63;
                while p < end {
                    unsafe {
                        std::arch::asm!("ic ivau, {0}", in(reg) p, options(nostack, preserves_flags));
                    }
                    p += 64;
                }
                unsafe {
                    std::arch::asm!("dsb ish", "isb", options(nostack, preserves_flags));
                }
            }
            Ok(())
        }

        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        Ok(())
    }

    /// Registers a relocated DWARF `.eh_frame` region inside this slab with the OS
    /// unwinder (`__register_frame`).
    ///
    /// LLVM `libunwind` (macOS, Linux `musl`, and `libunwind`-linked Linux binaries)
    /// expects `__register_frame` to be called once per FDE record (skipping CIEs),
    /// whereas GNU `libgcc` expects a single call on the zero-terminated `.eh_frame`
    /// section start. The region must include a final four-byte zero terminator.
    pub fn register_eh_frame(&mut self, eh_offset: usize, eh_len: usize) -> Result<usize, String> {
        if eh_len < 4 || eh_len > self.total_len.saturating_sub(eh_offset) {
            return Err("invalid .eh_frame slice inside slab".into());
        }
        // SAFETY: `self.base` is readable and valid for `self.total_len`.
        let eh_bytes = unsafe { std::slice::from_raw_parts(self.base.add(eh_offset), eh_len) };

        #[cfg(any(target_os = "macos", target_os = "linux"))]
        let registered = register_frames(eh_bytes, uses_per_fde_register_frame(), |offset| {
            // SAFETY: The whole section has been checked. Each offset points
            // into the slab, which is retained after successful registration.
            unsafe { __register_frame(eh_bytes[offset..].as_ptr().cast()) };
        })?;

        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        let registered = {
            let _ = eh_bytes;
            0usize
        };

        self.unwind_registered |= registered != 0;
        Ok(registered)
    }

    /// Marks this slab published so Drop will not unmap code/unwind tables while in-flight frames exist.
    pub fn mark_published(&mut self) {
        self.published = true;
    }
}

impl Drop for MappedSlab {
    fn drop(&mut self) {
        if !self.published && !self.unwind_registered && !self.base.is_null() {
            // SAFETY: unpublished staging slab with no registered unwind entries or live callers.
            unsafe {
                munmap(self.base.cast::<c_void>(), self.total_len);
            }
        }
    }
}

// Registration gives the process unwinder a pointer into the slab. Finish
// all fallible validation before handing out the first such pointer.
fn register_frames(
    bytes: &[u8],
    per_fde: bool,
    mut register: impl FnMut(usize),
) -> Result<usize, String> {
    let records = bytes
        .strip_suffix(&[0; 4])
        .ok_or("missing .eh_frame terminator")?;
    let frames = crate::eh_frame::parse_eh_frame(records)?;
    // The shared parser stops at the first terminator. Only zero padding
    // may follow it. The live unwinders use 32-bit record lengths.
    let end = frames
        .cies
        .last()
        .map_or(0, |cie| cie.end)
        .max(frames.fdes.last().map_or(0, |fde| fde.end));
    if records[end..].iter().any(|&b| b != 0) {
        return Err("data after .eh_frame terminator".into());
    }
    if frames
        .cies
        .iter()
        .any(|cie| cie.bytes.starts_with(&[0xff; 4]))
        || frames.fdes.iter().any(|fde| fde.is_dwarf64)
    {
        return Err("unsupported extended length in live .eh_frame".into());
    }

    if frames.fdes.is_empty() {
        return Ok(0);
    }
    if per_fde {
        for fde in &frames.fdes {
            register(fde.start);
        }
        Ok(frames.fdes.len())
    } else {
        register(0);
        Ok(1)
    }
}

/// Per-slab pool for 8-byte GOT and `DW.ref` pointer entries.
pub struct GotPool {
    cursor: usize,
    end: usize,
    entries: FxHashMap<usize, usize>,
}

impl GotPool {
    pub fn new(base_offset: usize, capacity_entries: usize) -> Self {
        Self {
            cursor: base_offset,
            end: base_offset + capacity_entries * 8,
            entries: FxHashMap::default(),
        }
    }

    /// Allocates (or reuses) an 8-byte pointer slot holding `target_addr` and returns its
    /// runtime virtual address inside the slab.
    pub fn get_or_insert(
        &mut self,
        slab_base: usize,
        slab_mem: &mut [u8],
        target_addr: usize,
    ) -> Result<usize, String> {
        if let Some(&slot_va) = self.entries.get(&target_addr) {
            return Ok(slot_va);
        }
        if self.cursor + 8 > self.end {
            return Err("per-slab GOT/DW.ref pool exhausted".into());
        }
        let off = self.cursor;
        self.cursor += 8;
        slab_mem[off..off + 8].copy_from_slice(&(target_addr as u64).to_le_bytes());
        let slot_va = slab_base + off;
        self.entries.insert(target_addr, slot_va);
        Ok(slot_va)
    }

    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }
}

/// Per-slab pool for range-safe absolute branch veneers reaching any 64-bit target address.
pub struct VeneerPool {
    arch: Arch,
    cursor: usize,
    end: usize,
    entries: FxHashMap<usize, usize>,
}

impl VeneerPool {
    pub const fn entry_size(arch: Arch) -> usize {
        match arch {
            Arch::AArch64 => 16, // ldr x16, #8; br x16; .quad target
            Arch::X86_64 => 16,  // jmp qword ptr [rip + 0]; .quad target (14 bytes, 16-byte aligned)
            Arch::Wasm32 => 0,
        }
    }

    pub fn new(arch: Arch, base_offset: usize, capacity_entries: usize) -> Self {
        let sz = Self::entry_size(arch);
        Self {
            arch,
            cursor: base_offset,
            end: base_offset + capacity_entries * sz,
            entries: FxHashMap::default(),
        }
    }

    /// Allocates (or reuses) an absolute branch veneer inside the slab's code region
    /// jumping to `target_addr` and returns the veneer's runtime virtual address.
    pub fn get_or_insert(
        &mut self,
        slab_base: usize,
        slab_mem: &mut [u8],
        target_addr: usize,
    ) -> Result<usize, String> {
        if let Some(&va) = self.entries.get(&target_addr) {
            return Ok(va);
        }
        let sz = Self::entry_size(self.arch);
        if sz == 0 || self.cursor + sz > self.end {
            return Err("per-slab branch veneer pool exhausted".into());
        }
        let off = self.cursor;
        self.cursor += sz;
        match self.arch {
            Arch::AArch64 => {
                // ldr x16, #8   (0x5800_0050)
                // br  x16       (0xD61F_0200)
                // .quad target_addr
                slab_mem[off..off + 4].copy_from_slice(&0x5800_0050u32.to_le_bytes());
                slab_mem[off + 4..off + 8].copy_from_slice(&0xD61F_0200u32.to_le_bytes());
                slab_mem[off + 8..off + 16].copy_from_slice(&(target_addr as u64).to_le_bytes());
            }
            Arch::X86_64 => {
                // jmp qword ptr [rip + 0] (FF 25 00 00 00 00) + .quad target_addr + 2x nop
                slab_mem[off..off + 6].copy_from_slice(&[0xFF, 0x25, 0, 0, 0, 0]);
                slab_mem[off + 6..off + 14].copy_from_slice(&(target_addr as u64).to_le_bytes());
                slab_mem[off + 14..off + 16].copy_from_slice(&[0x90, 0x90]);
            }
            Arch::Wasm32 => return Err("wasm32 unsupported for native veneers".into()),
        }
        let va = slab_base + off;
        self.entries.insert(target_addr, va);
        Ok(va)
    }

    pub fn veneer_count(&self) -> usize {
        self.entries.len()
    }
}

#[test]
fn unwind_registration_validates_every_record_before_the_first_call() {
    use crate::eh_frame::{DW_EH_PE_PCREL, DW_EH_PE_SDATA4, build_minimal_eh_frame_cie_fde};

    let (one, pc_begin) = build_minimal_eh_frame_cie_fde(DW_EH_PE_PCREL | DW_EH_PE_SDATA4, 0, 8);
    let pair_len = one.len() - 4; // Exclude the terminator between CIE/FDE pairs.
    let fde = pc_begin - 8; // Length and CIE pointer precede pc_begin.
    let mut valid = one[..pair_len].to_vec();
    valid.extend_from_slice(&one);
    let mut truncated = valid[..valid.len() - 12].to_vec();
    truncated.extend_from_slice(&[0; 4]);
    let mut short = valid.clone();
    short.remove(valid.len() - 5); // The final FDE must not borrow a terminator byte.
    let mut hidden = one.clone();
    hidden.extend_from_slice(&one);

    for (per_fde, expected) in [(true, vec![fde, pair_len + fde]), (false, vec![0])] {
        let mut calls = Vec::new();
        for bad in [&truncated, &short, &hidden] {
            assert!(register_frames(bad, per_fde, |off| calls.push(off)).is_err());
            assert!(calls.is_empty());
        }
        let count = register_frames(&valid, per_fde, |off| calls.push(off)).unwrap();
        assert_eq!(calls, expected);
        assert_eq!(count, calls.len());
    }
}

/// Returns `true` when the active process unwinder expects per-FDE `__register_frame`
/// calls (LLVM `libunwind`: macOS, Linux `musl`, or any Linux process exporting
/// `__unw_add_dynamic_fde`), and `false` for GNU `libgcc` (whole zero-terminated section).
#[cfg(any(target_os = "macos", target_os = "linux"))]
fn uses_per_fde_register_frame() -> bool {
    #[cfg(any(target_os = "macos", target_env = "musl"))]
    {
        true
    }
    #[cfg(all(target_os = "linux", not(target_env = "musl")))]
    {
        use std::ffi::c_char;
        unsafe extern "C" {
            fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        }
        // SAFETY: `RTLD_DEFAULT` is NULL on Linux glibc; queries whether LLVM libunwind is loaded.
        unsafe { !dlsym(ptr::null_mut(), c"__unw_add_dynamic_fde".as_ptr()).is_null() }
    }
}
