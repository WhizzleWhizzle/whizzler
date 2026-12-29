//! ASLR-aware base executable symbol resolver for Phase 1 in-process hot reload.
//!
//! Indexes both exported and private symbols from the running executable using
//! the OS image slide (`_dyld_get_image_vmaddr_slide(0)` on macOS,
//! `dl_iterate_phdr` load bias on Linux), falls back to `dlsym(RTLD_DEFAULT, …)`
//! for shared libraries, and fails closed on ambiguous local definitions.

#[cfg(target_os = "linux")]
use std::ffi::c_int;
use std::ffi::{CString, c_char, c_void};

use object::{BinaryFormat, Object as _, ObjectSymbol as _, SymbolKind};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::live_verify::{normalize_symbol, normalized_name};

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn _dyld_get_image_vmaddr_slide(image_index: u32) -> isize;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct DlPhdrInfo {
    dlpi_addr: usize,
    dlpi_name: *const c_char,
    dlpi_phdr: *const c_void,
    dlpi_phnum: u16,
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn dl_iterate_phdr(
        callback: unsafe extern "C" fn(*mut DlPhdrInfo, usize, *mut c_void) -> c_int,
        data: *mut c_void,
    ) -> c_int;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[cfg(target_os = "macos")]
const RTLD_DEFAULT: *mut c_void = (-2isize) as *mut c_void;
#[cfg(target_os = "linux")]
const RTLD_DEFAULT: *mut c_void = std::ptr::null_mut();

/// Resolution outcome for an external symbol referenced by a live delta object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SymbolLookup {
    Found(usize),
    Missing(String),
    Ambiguous(String),
}

/// Resolves runtime virtual addresses of symbols in the current process.
#[derive(Clone, Debug, Default)]
pub struct BaseSymbolResolver {
    format: Option<BinaryFormat>,
    /// Unambiguously resolved base-executable symbols (normalized name -> runtime VA).
    defined: FxHashMap<String, usize>,
    /// Duplicate locals or conflicting exports without a unique definition.
    ambiguous: FxHashSet<String>,
    /// Explicit runtime overrides (used by tests and linked runtime helpers).
    overrides: FxHashMap<String, usize>,
}

impl BaseSymbolResolver {
    /// Creates an empty resolver with only `dlsym` fallback and explicit overrides.
    pub fn empty() -> Self {
        Self::default()
    }

    /// Indexes the current process's executable on disk with its live ASLR slide.
    pub fn from_current_process() -> Result<Self, String> {
        // A rebuild can replace the path after HELLO. Open the running inode.
        #[cfg(target_os = "linux")]
        let exe_path = std::path::PathBuf::from("/proc/self/exe");
        #[cfg(not(target_os = "linux"))]
        let exe_path = std::env::current_exe()
            .map_err(|e| format!("failed to locate current executable: {e}"))?;
        let bytes = std::fs::read(&exe_path)
            .map_err(|e| format!("failed to read {}: {e}", exe_path.display()))?;
        let slide = current_executable_slide();
        Self::from_binary_bytes_with_slide(&bytes, slide)
    }

    /// Parses a Mach-O 64 or ELF64 executable with a known runtime ASLR `slide`.
    pub fn from_binary_bytes_with_slide(bytes: &[u8], slide: isize) -> Result<Self, String> {
        let file = object::File::parse(bytes)
            .map_err(|e| format!("failed to parse base executable symbols: {e}"))?;
        let fmt = file.format();
        let mut resolver = Self {
            format: Some(fmt),
            ..Self::default()
        };

        // The executable bytes outlive this temporary duplicate check.
        let mut local_seen = FxHashSet::default();
        for sym in file.symbols() {
            if sym.is_undefined()
                || sym.kind() == SymbolKind::Section
                || sym.kind() == SymbolKind::File
            {
                continue;
            }
            let Ok(raw) = sym.name() else { continue };
            if raw.is_empty() {
                continue;
            }
            let addr = sym.address();
            if addr == 0 {
                continue;
            }
            let runtime_addr = (addr as i128 + slide as i128) as usize;
            let norm = normalized_name(raw, fmt);
            // A regular global supersedes locals, even multiple locals. Never
            // let another global at a different address clear a conflict.
            let conflict = if sym.is_global() {
                if local_seen.remove(norm) {
                    resolver.ambiguous.remove(norm);
                    false
                } else {
                    resolver.defined.get(norm).is_some_and(|&old| old != runtime_addr)
                }
            } else if local_seen.contains(norm) {
                true
            } else if resolver.defined.contains_key(norm) || resolver.ambiguous.contains(norm) {
                continue;
            } else {
                local_seen.insert(norm);
                false
            };
            if conflict {
                resolver.ambiguous.insert(norm.to_owned());
                resolver.defined.remove(norm);
            } else if !resolver.ambiguous.contains(norm) {
                resolver.defined.insert(norm.to_owned(), runtime_addr);
            }
        }
        // BaseCodeSymbols also accepts ELF functions present only in .dynsym.
        // Bind those to this image, never to an unrelated RTLD_DEFAULT hit.
        if matches!(file, object::File::Elf64(_)) {
            use object::{ObjectSection as _, SectionKind, SymbolFlags, elf};
            for sym in file.dynamic_symbols() {
                if sym.is_undefined() || !sym.is_global() {
                    continue;
                }
                let Ok(name) = sym.name() else { continue };
                let addr = sym.address();
                if name.is_empty()
                    || addr == 0
                    || !matches!(sym.flags(), SymbolFlags::Elf { st_info, .. }
                        if st_info & 0xf == elf::STT_FUNC)
                {
                    continue;
                }
                let Some(section) = sym.section_index().and_then(|i| file.section_by_index(i).ok())
                else {
                    continue;
                };
                if section.kind() != SectionKind::Text
                    || section.name().is_ok_and(|n| n == ".plt" || n.starts_with(".plt."))
                    || addr < section.address()
                    || section.address().checked_add(section.size()).is_none_or(|end| addr >= end)
                {
                    continue;
                }
                let runtime = (addr as i128 + slide as i128) as usize;
                if local_seen.contains(name)
                    || resolver.defined.get(name).is_some_and(|&old| old != runtime)
                {
                    resolver.defined.remove(name);
                    resolver.ambiguous.insert(name.to_owned());
                } else if !resolver.ambiguous.contains(name) {
                    resolver.defined.insert(name.to_owned(), runtime);
                }
            }
        }
        Ok(resolver)
    }

    /// Registers an explicit symbol address override (useful for tests and runtime shims).
    pub fn insert_override(&mut self, name: impl Into<String>, addr: usize) {
        let raw = name.into();
        let norm = self
            .format
            .map(|f| normalize_symbol(&raw, f))
            .unwrap_or_else(|| raw.strip_prefix('_').unwrap_or(&raw).to_owned());
        self.overrides.insert(raw, addr);
        self.overrides.insert(norm, addr);
    }

    /// Marks a symbol name as ambiguous (for fail-closed testing).
    pub fn mark_ambiguous(&mut self, name: impl Into<String>) {
        let raw = name.into();
        let norm = raw.strip_prefix('_').unwrap_or(&raw).to_owned();
        self.ambiguous.insert(norm.clone());
        self.defined.remove(&norm);
        self.overrides.remove(&norm);
        self.overrides.remove(&raw);
    }

    /// Resolves `raw_name` against explicit overrides, the base executable's symbol table,
    /// and finally `dlsym(RTLD_DEFAULT, …)`.
    pub fn resolve(&self, raw_name: &str, obj_format: BinaryFormat) -> SymbolLookup {
        let norm = normalize_symbol(raw_name, obj_format);
        if let Some(&addr) = self.overrides.get(raw_name).or_else(|| self.overrides.get(&norm)) {
            return SymbolLookup::Found(addr);
        }
        if self.ambiguous.contains(&norm) && !self.defined.contains_key(&norm) {
            return SymbolLookup::Ambiguous(norm);
        }
        if let Some(&addr) = self.defined.get(&norm) {
            return SymbolLookup::Found(addr);
        }
        if let Some(addr) = dlsym_lookup(&norm) {
            return SymbolLookup::Found(addr);
        }
        SymbolLookup::Missing(norm)
    }
}

#[cfg(target_os = "macos")]
fn current_executable_slide() -> isize {
    // SAFETY: image index 0 is always the main executable on Darwin.
    unsafe { _dyld_get_image_vmaddr_slide(0) }
}

#[cfg(target_os = "linux")]
pub(super) fn linux_current_load_bias() -> usize {
    current_executable_slide() as usize
}

#[cfg(target_os = "linux")]
fn current_executable_slide() -> isize {
    unsafe extern "C" fn cb(info: *mut DlPhdrInfo, _size: usize, data: *mut c_void) -> c_int {
        // SAFETY: `info` and `data` are valid pointers supplied by `dl_iterate_phdr`.
        unsafe {
            *(data as *mut usize) = (*info).dlpi_addr;
        }
        1 // Stop after image 0 (main executable).
    }
    let mut base: usize = 0;
    // SAFETY: standard glibc/musl `dl_iterate_phdr` query for the main executable load bias.
    unsafe {
        dl_iterate_phdr(cb, (&mut base as *mut usize).cast::<c_void>());
    }
    base as isize
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn current_executable_slide() -> isize {
    0
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn dlsym_lookup(name: &str) -> Option<usize> {
    let c = CString::new(name).ok()?;
    // SAFETY: `c` is NUL-terminated; `RTLD_DEFAULT` searches loaded dynamic libraries.
    let ptr = unsafe { dlsym(RTLD_DEFAULT, c.as_ptr()) };
    if !ptr.is_null() {
        return Some(ptr as usize);
    }
    if let Some(stripped) = name.strip_prefix('_') {
        let c2 = CString::new(stripped).ok()?;
        let ptr2 = unsafe { dlsym(RTLD_DEFAULT, c2.as_ptr()) };
        if !ptr2.is_null() {
            return Some(ptr2 as usize);
        }
    }
    None
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn dlsym_lookup(_name: &str) -> Option<usize> {
    None
}
