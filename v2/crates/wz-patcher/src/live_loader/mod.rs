//! Range-safe in-process live patch loader for Phase 1 compiler-assisted hot reload.
//!
//! Maps verified in-memory Mach-O 64 (ARM64) and ELF64 (`x86_64` / `aarch64`) delta
//! objects into contiguous per-generation slabs (`MAP_JIT` on macOS ARM64, RW->RX on
//! Linux), resolves private and external symbols with ASLR awareness, emits per-slab
//! GOT/`DW.ref` and absolute branch veneers for arbitrary virtual-address distances,
//! registers DWARF `.eh_frame` unwind tables, atomically flips writable dispatch slots,
//! and retains all published slabs for process lifetime.

pub mod agent;
pub mod reloc;
pub mod slab;
pub mod symbols;

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicPtr, Ordering};

use object::{
    Architecture, Object as _, ObjectSection as _, ObjectSymbol as _, SectionIndex,
    SectionKind, SymbolIndex, SymbolKind,
};
use rustc_hash::FxHashMap;
use wz_target::Arch;

use crate::live_verify::{normalize_symbol, verify_live_patch_object};
use reloc::{RelocCtx, apply_section_relocations};
use slab::{GotPool, MappedSlab, VeneerPool, align_up, page_size};
use symbols::BaseSymbolResolver;

/// Fixed 24-byte metadata entry emitted in `__DATA,__wz_jtm` (Mach-O) or
/// `wz_jt_meta` (ELF) by `wz-core::emit::live_dispatch`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WzDispatchMeta {
    pub slot: *mut *const c_void,
    pub name: *const u8,
    pub name_len: usize,
}

/// Registry mapping normalized symbol names to writable 8-byte dispatch slot addresses.
#[derive(Default)]
pub struct LiveSlotRegistry {
    slots: FxHashMap<String, Vec<*mut *const c_void>>,
}

// SAFETY: Slot pointers reference static writable `__DATA,__wz_jt` / `wz_jt` words
// updated exclusively via atomic pointer stores (`AtomicPtr::store(..., Ordering::Release)`).
unsafe impl Send for LiveSlotRegistry {}
unsafe impl Sync for LiveSlotRegistry {}

impl LiveSlotRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Discovers all dispatch table slots linked into the running executable.
    pub fn discover_from_current_process() -> Self {
        let mut reg = Self::new();
        for meta in read_process_dispatch_meta() {
            if meta.slot.is_null() || meta.name.is_null() || meta.name_len == 0 {
                continue;
            }
            // SAFETY: `meta.name` points to a static NUL-terminated C string in RodataCString.
            let bytes = unsafe { std::slice::from_raw_parts(meta.name, meta.name_len) };
            if let Ok(name) = std::str::from_utf8(bytes) {
                reg.register_slot(name, meta.slot);
            }
        }
        reg
    }

    /// Registers a writable dispatch slot for `symbol_name`.
    pub fn register_slot(&mut self, symbol_name: &str, slot: *mut *const c_void) {
        let key = symbol_name.strip_prefix('_').unwrap_or(symbol_name).to_owned();
        let list = self.slots.entry(key).or_default();
        if !list.contains(&slot) {
            list.push(slot);
        }
    }

    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    pub fn get_slots(&self, normalized_name: &str) -> Option<&[*mut *const c_void]> {
        self.slots.get(normalized_name).map(Vec::as_slice)
    }
}

/// Summary of a published live-patch generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppliedPatch {
    pub generation: u64,
    pub patched_symbols: Vec<String>,
    pub slab_base: usize,
    pub slab_len: usize,
    pub got_entries: usize,
    pub veneers: usize,
    pub unwind_fdes: usize,
}

struct LoaderState {
    generation: u64,
    retained_slabs: Vec<MappedSlab>,
    /// Last published symbol -> code address map (useful for rollback/inspection).
    active_targets: FxHashMap<String, usize>,
}

/// Thread-safe in-process live patcher coordinating verification, slab staging,
/// unwind registration, and atomic dispatch-slot publication.
pub struct LiveLoader {
    registry: LiveSlotRegistry,
    resolver: BaseSymbolResolver,
    state: Mutex<LoaderState>,
}

impl LiveLoader {
    pub fn new(registry: LiveSlotRegistry, resolver: BaseSymbolResolver) -> Self {
        Self {
            registry,
            resolver,
            state: Mutex::new(LoaderState {
                generation: 0,
                retained_slabs: Vec::new(),
                active_targets: FxHashMap::default(),
            }),
        }
    }

    /// Creates a loader bound to the current process's dispatch table and ASLR symbol map.
    pub fn for_current_process() -> Result<Self, String> {
        let registry = LiveSlotRegistry::discover_from_current_process();
        let resolver = BaseSymbolResolver::from_current_process()?;
        Ok(Self::new(registry, resolver))
    }

    pub fn current_generation(&self) -> u64 {
        self.state.lock().unwrap().generation
    }

    pub fn slot_count(&self) -> usize {
        self.registry.slot_count()
    }

    /// Verifies, maps, relocates, registers unwind metadata for, and atomically publishes
    /// `obj_bytes` into matching dispatch slots.
    ///
    /// If `expected_generation` is `Some(g)` and does not match the loader's current
    /// generation, the stale patch is rejected before allocating any memory.
    /// On any error, no dispatch slot is modified and any staging slab is unmapped.
    pub fn apply_object(
        &self,
        obj_bytes: &[u8],
        expected_generation: Option<u64>,
    ) -> Result<AppliedPatch, String> {
        // 1. Pre-flight verification (format, arch, relocation whitelist, TLS, Darwin DWARF).
        let _report = verify_live_patch_object(obj_bytes, None, false)
            .map_err(|e| e.to_string())?;

        // Serialize generation check + publication cleanly.
        let mut guard = self
            .state
            .lock()
            .map_err(|_| "live loader state lock poisoned".to_owned())?;
        if let Some(expected) = expected_generation
            && guard.generation != expected
        {
            return Err(format!(
                "stale live patch: expected generation {expected}, active is {}",
                guard.generation
            ));
        }

        let file = object::File::parse(obj_bytes)
            .map_err(|e| format!("failed to parse live patch object: {e}"))?;
        let format = file.format();
        let arch = file.architecture();
        let wz_arch = match arch {
            Architecture::Aarch64 => Arch::AArch64,
            Architecture::X86_64 => Arch::X86_64,
            other => return Err(format!("unsupported live loader arch {other:?}")),
        };

        // 2. Partition allocatable sections into code vs data/unwind and size pools.
        let mut code_secs: Vec<(SectionIndex, usize, usize, Vec<u8>)> = Vec::new();
        let mut data_secs: Vec<(SectionIndex, usize, usize, Vec<u8>, bool)> = Vec::new();
        let mut total_relocs = 0usize;

        for sec in file.sections() {
            let name = sec.name().unwrap_or("");
            let is_eh = name == "__eh_frame" || name == ".eh_frame";
            let is_lsda = name == "__gcc_except_table" || name == ".gcc_except_table";
            let is_code = sec.kind() == SectionKind::Text;
            let is_data = matches!(
                sec.kind(),
                SectionKind::Data
                    | SectionKind::ReadOnlyData
                    | SectionKind::ReadOnlyDataWithRel
                    | SectionKind::ReadOnlyString
                    | SectionKind::UninitializedData
            ) || is_eh
                || is_lsda;
            if !is_code && !is_data {
                continue;
            }
            let align = (sec.align() as usize).clamp(1, 4096);
            let mut bytes = if sec.kind() == SectionKind::UninitializedData {
                vec![0u8; sec.size() as usize]
            } else {
                sec.data()
                    .map_err(|e| format!("failed reading section `{name}`: {e}"))?
                    .to_vec()
            };
            if is_eh {
                // Ensure a trailing 4-byte zero terminator for libunwind / libgcc.
                bytes.resize(align_up(bytes.len(), 4) + 4, 0);
            }
            total_relocs += sec.relocations().count();
            if is_code {
                code_secs.push((sec.index(), align, bytes.len(), bytes));
            } else {
                data_secs.push((sec.index(), align, bytes.len(), bytes, is_eh));
            }
        }

        // Layout code region: text sections + absolute branch veneers.
        let mut code_cursor = 0usize;
        let mut section_offsets: FxHashMap<SectionIndex, usize> = FxHashMap::default();
        for &(sec_idx, align, len, _) in &code_secs {
            code_cursor = align_up(code_cursor, align);
            section_offsets.insert(sec_idx, code_cursor);
            code_cursor += len;
        }
        let veneer_cap = total_relocs.max(8);
        let veneer_off = align_up(code_cursor, 16);
        let total_code = veneer_off + veneer_cap * VeneerPool::entry_size(wz_arch);

        // Layout data region (page-aligned right after code region): data + .eh_frame + GOT/DW.ref.
        let ps = page_size();
        let data_base = align_up(total_code.max(1), ps);
        let mut data_cursor = data_base;
        let mut eh_region: Option<(usize, usize)> = None;
        for &(sec_idx, align, len, _, is_eh) in &data_secs {
            data_cursor = align_up(data_cursor, align);
            section_offsets.insert(sec_idx, data_cursor);
            if is_eh {
                eh_region = Some((data_cursor, len));
            }
            data_cursor += len;
        }
        let got_cap = total_relocs.max(8);
        let got_off = align_up(data_cursor, 8);
        let total_data = (got_off + got_cap * 8) - data_base;

        // 3. Allocate staging slab and resolve all intra-slab symbol addresses.
        let mut slab = MappedSlab::allocate(total_code, total_data)?;
        let slab_base = slab.base_addr();

        let mut local_sym_addrs: FxHashMap<SymbolIndex, usize> = FxHashMap::default();
        let mut publish_targets: Vec<(String, usize)> = Vec::new();
        for sym in file.symbols() {
            if sym.is_undefined() || sym.kind() == SymbolKind::File {
                continue;
            }
            let Some(sec_idx) = sym.section_index() else {
                continue;
            };
            let Some(&sec_off) = section_offsets.get(&sec_idx) else {
                continue;
            };
            // Mach-O object symbols report addresses relative to the object virtual base
            // rather than the containing section's start; subtract `sec.address()` (0 on ELF).
            let sec_vaddr = file
                .section_by_index(sec_idx)
                .map(|s| s.address() as usize)
                .unwrap_or(0);
            let sym_rel = (sym.address() as usize).saturating_sub(sec_vaddr);
            let sym_va = slab_base + sec_off + sym_rel;
            local_sym_addrs.insert(sym.index(), sym_va);

            let is_text = sym.kind() == SymbolKind::Text
                || file
                    .section_by_index(sec_idx)
                    .is_ok_and(|s| s.kind() == SectionKind::Text);
            if is_text
                && let Ok(raw) = sym.name()
                && !raw.is_empty()
            {
                let norm = normalize_symbol(raw, format);
                if self.registry.get_slots(&norm).is_some() {
                    publish_targets.push((norm, sym_va));
                }
            }
        }

        if publish_targets.is_empty() {
            return Err("live patch defines no symbols matching any registered dispatch slot".into());
        }

        // 4. Copy section payloads and apply all relocations under W^X staging access.
        let mut got = GotPool::new(got_off, got_cap);
        let mut veneers = VeneerPool::new(wz_arch, veneer_off, veneer_cap);
        let reloc_ctx = RelocCtx {
            file: &file,
            format,
            arch,
            slab_base,
            section_offsets: &section_offsets,
            local_sym_addrs: &local_sym_addrs,
            resolver: &self.resolver,
        };

        let reloc_result: Result<(), String> = slab.write_with(|mem| {
            for (sec_idx, _, _, bytes) in &code_secs {
                let off = section_offsets[sec_idx];
                mem[off..off + bytes.len()].copy_from_slice(bytes);
            }
            for (sec_idx, _, _, bytes, _) in &data_secs {
                let off = section_offsets[sec_idx];
                mem[off..off + bytes.len()].copy_from_slice(bytes);
            }
            for &(sec_idx, _, _, _) in &code_secs {
                apply_section_relocations(
                    &reloc_ctx,
                    sec_idx,
                    section_offsets[&sec_idx],
                    mem,
                    &mut got,
                    &mut veneers,
                )?;
            }
            for &(sec_idx, _, _, _, _) in &data_secs {
                apply_section_relocations(
                    &reloc_ctx,
                    sec_idx,
                    section_offsets[&sec_idx],
                    mem,
                    &mut got,
                    &mut veneers,
                )?;
            }
            Ok(())
        });
        reloc_result?;

        // 5. Finalize executable protections (W^X / icache flush) and register unwind FDEs.
        slab.finalize_executable()?;
        let unwind_fdes = if let Some((eh_off, eh_len)) = eh_region {
            slab.register_eh_frame(eh_off, eh_len)?
        } else {
            0
        };

        // 6. Atomically publish every patched function pointer into its dispatch slot(s).
        let mut patched_symbols = Vec::with_capacity(publish_targets.len());
        for (name, new_va) in &publish_targets {
            if let Some(slots) = self.registry.get_slots(name) {
                for &slot_ptr in slots {
                    // SAFETY: `slot_ptr` points to an 8-byte aligned writable word in
                    // `__DATA,__wz_jt` / `wz_jt` (or a test AtomicPtr slot).
                    let atomic = unsafe { &*(slot_ptr as *const AtomicPtr<c_void>) };
                    atomic.store((*new_va) as *mut c_void, Ordering::Release);
                }
                guard.active_targets.insert(name.clone(), *new_va);
                patched_symbols.push(name.clone());
            }
        }

        let slab_len = slab.total_len();
        slab.mark_published();
        guard.retained_slabs.push(slab);
        guard.generation += 1;

        Ok(AppliedPatch {
            generation: guard.generation,
            patched_symbols,
            slab_base,
            slab_len,
            got_entries: got.entry_count(),
            veneers: veneers.veneer_count(),
            unwind_fdes,
        })
    }
}

#[cfg(target_os = "macos")]
fn read_process_dispatch_meta() -> &'static [WzDispatchMeta] {
    unsafe extern "C" {
        fn _dyld_get_image_header(image_index: u32) -> *const c_void;
        fn getsectiondata(
            mhp: *const c_void,
            segname: *const std::ffi::c_char,
            sectname: *const std::ffi::c_char,
            size: *mut usize,
        ) -> *const u8;
    }
    let mut size: usize = 0;
    // SAFETY: queries `__DATA,__wz_jtm` inside main executable image 0 on macOS.
    let ptr = unsafe {
        let mh = _dyld_get_image_header(0);
        if mh.is_null() {
            return &[];
        }
        getsectiondata(
            mh,
            c"__DATA".as_ptr(),
            c"__wz_jtm".as_ptr(),
            &mut size,
        )
    };
    if ptr.is_null() || size < std::mem::size_of::<WzDispatchMeta>() {
        return &[];
    }
    let count = size / std::mem::size_of::<WzDispatchMeta>();
    // SAFETY: `__DATA,__wz_jtm` contains contiguous 8-byte aligned `WzDispatchMeta` records.
    unsafe { std::slice::from_raw_parts(ptr.cast::<WzDispatchMeta>(), count) }
}

#[cfg(target_os = "linux")]
fn read_process_dispatch_meta() -> &'static [WzDispatchMeta] {
    // Locate `wz_jt_meta` via the current executable's ELF section table plus its
    // live PIE load bias from `dl_iterate_phdr`, working with or without `-rdynamic`.
    let Ok(exe) = std::env::current_exe() else {
        return &[];
    };
    let Ok(bytes) = std::fs::read(&exe) else {
        return &[];
    };
    let Ok(file) = object::File::parse(&*bytes) else {
        return &[];
    };
    let Some(sec) = file.sections().find(|s| s.name() == Ok("wz_jt_meta")) else {
        return &[];
    };
    let size = sec.size() as usize;
    if size < std::mem::size_of::<WzDispatchMeta>() {
        return &[];
    }
    let load_bias = symbols::linux_current_load_bias();
    let start = (sec.address() as usize).wrapping_add(load_bias);
    let count = size / std::mem::size_of::<WzDispatchMeta>();
    // SAFETY: `wz_jt_meta` is an allocatable SHF_ALLOC section mapped at `sh_addr + dlpi_addr`.
    unsafe { std::slice::from_raw_parts(start as *const WzDispatchMeta, count) }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn read_process_dispatch_meta() -> &'static [WzDispatchMeta] {
    &[]
}
