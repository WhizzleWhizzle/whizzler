//! Range-safe in-process live patch loader for compiler-assisted hot reload.
//!
//! Maps verified in-memory Mach-O 64 (ARM64) and ELF64 (`x86_64` / `aarch64`) delta
//! objects into contiguous per-generation slabs (`MAP_JIT` on macOS ARM64, RW->RX on
//! Linux), resolves private and external symbols with ASLR awareness, emits per-slab
//! GOT/`DW.ref` and absolute branch veneers for arbitrary virtual-address distances,
//! registers DWARF `.eh_frame` unwind tables, atomically updates each dispatch slot,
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

use crate::live_verify::{
    MAX_PATCH_BOUNDARIES, normalize_symbol, verify_live_patch_boundaries, verify_live_patch_object,
};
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
    // Count distinct compiler names, including those absent from a given patch.
    names_per_slot: FxHashMap<*mut *const c_void, usize>,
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
                // Metadata stores linker names. Only Mach-O adds a leading '_'.
                #[cfg(target_os = "macos")]
                let name = name.strip_prefix('_').unwrap_or(name);
                reg.register_slot(name, meta.slot);
            }
        }
        reg
    }

    /// Registers a slot by its compiler name, without platform decoration.
    pub fn register_slot(&mut self, symbol_name: &str, slot: *mut *const c_void) {
        let list = self.slots.entry(symbol_name.to_owned()).or_default();
        if !list.contains(&slot) {
            list.push(slot);
            *self.names_per_slot.entry(slot).or_default() += 1;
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

    /// Verifies, maps, relocates and registers unwind metadata for `obj_bytes`.
    /// Each slot is published atomically. Independent calls can see different generations.
    ///
    /// If `expected_generation` is `Some(g)` and does not match the loader's current
    /// generation, the stale patch is rejected before allocating any memory.
    /// On any error, no dispatch slot is modified and any staging slab is unmapped.
    pub fn apply_object(
        &self,
        obj_bytes: &[u8],
        expected_generation: Option<u64>,
    ) -> Result<AppliedPatch, String> {
        self.apply(obj_bytes, expected_generation, None)
    }

    /// WZP2 requires every boundary to resolve before any slot is updated.
    pub fn apply_boundary_object(
        &self,
        obj_bytes: &[u8],
        expected_generation: u64,
        boundaries: &[String],
    ) -> Result<AppliedPatch, String> {
        self.apply(obj_bytes, Some(expected_generation), Some(boundaries))
    }

    fn apply(
        &self,
        obj_bytes: &[u8],
        expected_generation: Option<u64>,
        boundaries: Option<&[String]>,
    ) -> Result<AppliedPatch, String> {
        let report = match boundaries {
            Some(names) => verify_live_patch_boundaries(obj_bytes, None, false, names),
            None => verify_live_patch_object(obj_bytes, None, false),
        }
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
        let next_generation = guard.generation.checked_add(1).ok_or("generation exhausted")?;
        // WZP2 verifies the exact set of global functions. Legacy patches may
        // also define globals with no slot. Neither may update a shared word.
        let mut slot_count = 0;
        for name in &report.defined_functions {
            let Some(slots) = self.registry.get_slots(name) else {
                if boundaries.is_some() {
                    return Err(format!("missing WZP2 dispatch slot for `{name}`"));
                }
                continue;
            };
            // One monomorphization may have a slot in several codegen units.
            slot_count += slots.len();
            if boundaries.is_some() && slot_count > MAX_PATCH_BOUNDARIES {
                return Err("too many WZP2 dispatch slots".into());
            }
            for slot in slots {
                if self.registry.names_per_slot.get(slot) != Some(&1) {
                    return Err(format!("aliased dispatch slot for `{name}`"));
                }
                if slot.is_null() || !slot.is_aligned() {
                    return Err(format!("invalid dispatch slot for `{name}`"));
                }
            }
        }

        let file = object::File::parse(obj_bytes)
            .map_err(|e| format!("failed to parse live patch object: {e}"))?;
        let format = file.format();
        let arch = file.architecture();
        let wz_arch = match (format, arch) {
            (object::BinaryFormat::MachO, Architecture::Aarch64)
                if cfg!(all(target_os = "macos", target_arch = "aarch64")) => Arch::AArch64,
            (object::BinaryFormat::Elf, Architecture::Aarch64)
                if cfg!(all(target_os = "linux", target_arch = "aarch64")) => Arch::AArch64,
            (object::BinaryFormat::Elf, Architecture::X86_64)
                if cfg!(all(target_os = "linux", target_arch = "x86_64")) => Arch::X86_64,
            _ => return Err("live patch target does not match the running process".into()),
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
                if is_code {
                    return Err("unexpected executable .eh_frame section".into());
                }
                // Reserve a terminator without padding a truncated final record.
                bytes.extend_from_slice(&[0; 4]);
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
            if is_eh && eh_region.replace((data_cursor, len)).is_some() {
                return Err("multiple live .eh_frame sections".into());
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
        let mut publish_targets = Vec::new();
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
            let section = file.section_by_index(sec_idx).map_err(|e| e.to_string())?;
            let sym_rel = sym.address().checked_sub(section.address())
                .filter(|&off| off <= section.size())
                .ok_or_else(|| format!("out-of-section symbol {:?}", sym.index()))?;
            let sym_va = slab_base + sec_off + sym_rel as usize;
            local_sym_addrs.insert(sym.index(), sym_va);

            // Keep private functions and data in local_sym_addrs for relocations,
            // even if their names also have dispatch slots in the base image.
            if sym.is_global()
                && section.kind() == SectionKind::Text
                && crate::live_verify::is_function_kind(format, sym.kind())
            {
                let norm = normalize_symbol(sym.name().map_err(|e| e.to_string())?, format);
                if let Some(slots) = self.registry.get_slots(&norm) {
                    publish_targets.push((norm, sym_va, slots));
                }
            }
        }

        if publish_targets.is_empty() {
            return Err("live patch defines no symbols matching any registered dispatch slot".into());
        }
        if boundaries.is_some() && publish_targets.len() != report.defined_functions.len() {
            return Err("incomplete WZP2 publication set".into());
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

        // 6. Retain code and finish bookkeeping before the first release
        // store. Readers may enter different boundaries at different times.
        let mut patched_symbols = Vec::with_capacity(publish_targets.len());
        for (name, addr, _) in &publish_targets {
            guard.active_targets.insert(name.clone(), *addr);
            patched_symbols.push(name.clone());
        }
        let slab_len = slab.total_len();
        slab.mark_published();
        guard.retained_slabs.push(slab);
        for (_, addr, slots) in publish_targets {
            for &slot in slots {
                // SAFETY: registered slots are aligned, writable dispatch words.
                let atomic = unsafe { &*slot.cast::<AtomicPtr<c_void>>() };
                atomic.store(addr as *mut c_void, Ordering::Release);
            }
        }
        guard.generation = next_generation;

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
