//! Dev-only frameless entry stubs and writable dispatch tables for Phase 1
//! compiler-assisted in-process hot reload (`WHIZZLER_LIVE_DISPATCH=1`).
//!
//! Only active at `OptLevel::None` (`-O0` development builds) on macOS ARM64
//! (`aarch64-apple-darwin`) and Linux ELF64 (`x86_64` / `aarch64`). Release
//! builds (`OptLevel != None`) bypass this transform completely and emit
//! byte-identical code.
//!
//! For each eligible defined function `<sym>`:
//! - `<sym>` becomes a tiny frameless entry stub that indirectly branches through
//!   an 8-byte writable slot `<sym>.__wz_slot`:
//!   - ARM64 (16 bytes, clobbers only intra-procedure scratch `x16`):
//!     `adrp x16, slot@PAGE; add x16, x16, slot@PAGEOFF; ldar x16, [x16]; br x16`
//!   - x86-64 (6 bytes, clobbers zero registers):
//!     `jmp qword ptr [rip + slot@DISP32]`
//! - The original compiled body (with full unwind/debug metadata intact) moves to
//!   a local symbol `<sym>.__wz_body`.
//! - `<sym>.__wz_slot` lives in `__DATA,__wz_jt` (Mach-O) or `wz_jt` (ELF) and is
//!   statically initialized to `<sym>.__wz_body` via a normal `Abs64` relocation.
//! - A 24-byte retained metadata entry (`{ slot_addr, name_ptr, name_len }`) is
//!   emitted in `__DATA,__wz_jtm` (Mach-O) or `wz_jt_meta` (ELF) so the linked
//!   live loader discovers every dispatch slot at startup with zero symbol guessing.

use std::cell::Cell;

use rustc_hash::FxHashSet;
use wz_obj::{
    DataObject as ObjDataObject, DefinedFunction as ObjDefinedFunction, Linkage as ObjLinkage,
    ObjSymbolId, ObjectModule, RelocKind, Relocation as ObjRelocation, SectionKind, SymbolDecl,
    SymbolKind, Visibility as ObjVisibility,
};
use wz_target::{Arch, ObjectFormat, OptLevel};

thread_local! {
    static LIVE_DISPATCH_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static FORCE_DWARF_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Runs `f` with thread-local overrides for `live_dispatch` and `force_dwarf_unwind`
/// so concurrent `whizzlerd-v2` requests never race on process environment variables.
pub fn with_live_emit_overrides<R>(
    live_dispatch: Option<bool>,
    force_dwarf_unwind: Option<bool>,
    f: impl FnOnce() -> R,
) -> R {
    struct Guard {
        prev_dispatch: Option<bool>,
        prev_dwarf: Option<bool>,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            LIVE_DISPATCH_OVERRIDE.with(|c| c.set(self.prev_dispatch));
            FORCE_DWARF_OVERRIDE.with(|c| c.set(self.prev_dwarf));
        }
    }
    let prev_dispatch = LIVE_DISPATCH_OVERRIDE.with(|c| c.replace(live_dispatch));
    let prev_dwarf = FORCE_DWARF_OVERRIDE.with(|c| c.replace(force_dwarf_unwind));
    let _guard = Guard {
        prev_dispatch,
        prev_dwarf,
    };
    f()
}

/// Environment variable enabling dev-only dispatch stubs during `-O0` builds.
pub const LIVE_DISPATCH_ENV: &str = "WHIZZLER_LIVE_DISPATCH";

/// Environment variable forcing DWARF `.eh_frame` emission on Darwin ARM64 so
/// dynamically mapped `MAP_JIT` delta code can register unwind frames via `__register_frame`.
pub const FORCE_DWARF_UNWIND_ENV: &str = "WHIZZLER_FORCE_DWARF_UNWIND";

/// Mach-O section holding writable 8-byte function pointer dispatch slots.
pub const MACHO_JT_SECTION: &str = "__DATA,__wz_jt";
/// Mach-O section holding 24-byte `WzDispatchMeta` records.
pub const MACHO_JTM_SECTION: &str = "__DATA,__wz_jtm";
/// ELF section holding writable 8-byte function pointer dispatch slots (C-ident for `__start_`/`__stop_`).
pub const ELF_JT_SECTION: &str = "wz_jt";
/// ELF section holding 24-byte `WzDispatchMeta` records (C-ident for `__start_`/`__stop_`).
pub const ELF_JTM_SECTION: &str = "wz_jt_meta";

/// Returns `true` when dev-only live dispatch stubs should be emitted for `opt_level`.
pub fn live_dispatch_enabled(opt_level: OptLevel, explicit: bool) -> bool {
    if opt_level != OptLevel::None {
        return false;
    }
    if let Some(ov) = LIVE_DISPATCH_OVERRIDE.with(Cell::get) {
        return ov;
    }
    explicit
        || std::env::var_os(LIVE_DISPATCH_ENV)
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// Returns `true` when Darwin ARM64 should force DWARF `.eh_frame` unwind tables.
pub fn force_dwarf_unwind_enabled(explicit: bool) -> bool {
    if let Some(ov) = FORCE_DWARF_OVERRIDE.with(Cell::get) {
        return ov;
    }
    explicit
        || std::env::var_os(FORCE_DWARF_UNWIND_ENV)
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// Returns `true` if `target` supports live dispatch stubs in Phase 1.
pub fn target_supports_live_dispatch(format: ObjectFormat, arch: Arch) -> bool {
    matches!(
        (format, arch),
        (ObjectFormat::MachO, Arch::AArch64) | (ObjectFormat::Elf, Arch::X86_64 | Arch::AArch64)
    )
}

/// Rewrites eligible defined functions in `obj` into frameless entry stubs backed by
/// writable dispatch slots and retained metadata entries. Returns the number of
/// functions wrapped.
pub fn apply_live_dispatch_stubs(obj: &mut ObjectModule) -> Result<usize, String> {
    let format = obj.target.object_format();
    let arch = obj.target.arch;
    if !target_supports_live_dispatch(format, arch) {
        return Ok(0);
    }

    let mut next_id = next_free_symbol_id(obj);
    let mut alloc_id = || -> ObjSymbolId {
        let id = ObjSymbolId(next_id);
        next_id = next_id
            .checked_add(1)
            .expect("wz-core live_dispatch symbol id overflow");
        id
    };

    let mut used_names = collect_existing_names(obj);
    let (jt_sec, jtm_sec) = match format {
        ObjectFormat::MachO => (
            SectionKind::Custom(MACHO_JT_SECTION.to_owned()),
            SectionKind::Custom(MACHO_JTM_SECTION.to_owned()),
        ),
        ObjectFormat::Elf => (
            SectionKind::Custom(ELF_JT_SECTION.to_owned()),
            SectionKind::Custom(ELF_JTM_SECTION.to_owned()),
        ),
        _ => return Ok(0),
    };

    let mut new_bodies: Vec<ObjDefinedFunction> = Vec::new();
    let mut new_data: Vec<ObjDataObject> = Vec::new();
    let mut new_retained: Vec<ObjSymbolId> = Vec::new();
    let mut wrapped = 0usize;

    for func in &mut obj.functions {
        if !is_eligible_for_dispatch_stub(func) {
            continue;
        }
        let orig_sym = func.symbol.clone();
        let linker_name = orig_sym.linker_name(format);
        let (raw_name, _) = orig_sym.raw_name_and_verbatim();

        let body_id = alloc_id();
        let slot_id = alloc_id();
        let name_id = alloc_id();
        let meta_id = alloc_id();

        let body_name = unique_local_name(&mut used_names, raw_name, "__wz_body", body_id.0);
        let slot_name = unique_local_name(&mut used_names, raw_name, "__wz_slot", slot_id.0);
        let cstr_name = unique_local_name(&mut used_names, raw_name, "__wz_name", name_id.0);
        let meta_name = unique_local_name(&mut used_names, raw_name, "__wz_jtm", meta_id.0);

        let body_sym = SymbolDecl {
            id: body_id,
            name: body_name,
            linkage: ObjLinkage::Local,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Function,
            weak_import: false,
            verbatim_name: false,
        };

        // Move the compiled body and its unwind/debug info to `body_sym`.
        let mut body_relocs = std::mem::take(&mut func.relocs);
        for rel in &mut body_relocs {
            // Preserve self-relative subtractors (e.g. jump-table base offsets) against
            // the body's real start address, while leaving calls/branches/address-of
            // pointing to `orig_sym.id` (the stub) so recursion picks up hot patches.
            if rel.kind == RelocKind::Subtractor64 && rel.symbol == orig_sym.id {
                rel.symbol = body_id;
            }
        }
        let body_func = ObjDefinedFunction {
            symbol: body_sym,
            bytes: std::mem::take(&mut func.bytes),
            align: func.align,
            relocs: body_relocs,
            unwind: func.unwind.take(),
            cold: func.cold,
            address_significant: true,
            comdat: None,
            section_override: None,
            line_entries: std::mem::take(&mut func.line_entries),
            local_vars: std::mem::take(&mut func.local_vars),
        };

        // Replace `func` in place with the frameless entry stub under `orig_sym`.
        let (stub_bytes, stub_align, stub_relocs) = encode_frameless_stub(arch, slot_id);
        func.bytes = stub_bytes;
        func.align = stub_align;
        func.relocs = stub_relocs;
        func.unwind = None;
        func.cold = false;
        func.address_significant = true;

        // Writable 8-byte pointer slot initialized to `body_id`.
        let slot_obj = ObjDataObject {
            symbol: SymbolDecl {
                id: slot_id,
                name: slot_name,
                linkage: ObjLinkage::Local,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Data,
                weak_import: false,
                verbatim_name: false,
            },
            section: jt_sec.clone(),
            bytes: vec![0u8; 8],
            zero_fill_len: 0,
            align: 8,
            relocs: vec![ObjRelocation {
                offset: 0,
                symbol: body_id,
                kind: RelocKind::Abs64,
                addend: 0,
            }],
            address_significant: true,
            comdat: None,
            section_override: None,
        };

        // NUL-terminated linker symbol name string.
        let mut name_bytes = linker_name.as_bytes().to_vec();
        name_bytes.push(0);
        let name_obj = ObjDataObject {
            symbol: SymbolDecl {
                id: name_id,
                name: cstr_name,
                linkage: ObjLinkage::Local,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Data,
                weak_import: false,
                verbatim_name: false,
            },
            section: SectionKind::RodataCString,
            bytes: name_bytes,
            zero_fill_len: 0,
            align: 1,
            relocs: Vec::new(),
            address_significant: true,
            comdat: None,
            section_override: None,
        };

        // 24-byte `WzDispatchMeta { slot: *mut *const c_void, name: *const u8, name_len: u64 }`.
        let mut meta_bytes = vec![0u8; 24];
        meta_bytes[16..24].copy_from_slice(&(linker_name.len() as u64).to_le_bytes());
        let meta_obj = ObjDataObject {
            symbol: SymbolDecl {
                id: meta_id,
                name: meta_name,
                linkage: ObjLinkage::Local,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Data,
                weak_import: false,
                verbatim_name: false,
            },
            section: jtm_sec.clone(),
            bytes: meta_bytes,
            zero_fill_len: 0,
            align: 8,
            relocs: vec![
                ObjRelocation {
                    offset: 0,
                    symbol: slot_id,
                    kind: RelocKind::Abs64,
                    addend: 0,
                },
                ObjRelocation {
                    offset: 8,
                    symbol: name_id,
                    kind: RelocKind::Abs64,
                    addend: 0,
                },
            ],
            address_significant: true,
            comdat: None,
            section_override: None,
        };

        new_bodies.push(body_func);
        new_data.push(slot_obj);
        new_data.push(name_obj);
        new_data.push(meta_obj);
        new_retained.push(meta_id);
        wrapped += 1;
    }

    obj.functions.extend(new_bodies);
    obj.data.extend(new_data);
    obj.retained_symbols.extend(new_retained);
    Ok(wrapped)
}

fn encode_frameless_stub(arch: Arch, slot_sym: ObjSymbolId) -> (Vec<u8>, u32, Vec<ObjRelocation>) {
    match arch {
        Arch::AArch64 => {
            // Pair the loader's release store with an acquire load. LDAR has no
            // immediate offset, so materialize the full slot address in x16.
            let mut bytes = Vec::with_capacity(16);
            bytes.extend_from_slice(&0x9000_0010u32.to_le_bytes()); // adrp x16, slot@PAGE
            bytes.extend_from_slice(&0x9100_0210u32.to_le_bytes()); // add x16, x16, slot@PAGEOFF
            bytes.extend_from_slice(&0xC8DF_FE10u32.to_le_bytes()); // ldar x16, [x16]
            bytes.extend_from_slice(&0xD61F_0200u32.to_le_bytes());
            let relocs = vec![
                ObjRelocation {
                    offset: 0,
                    symbol: slot_sym,
                    kind: RelocKind::Arm64Page21,
                    addend: 0,
                },
                ObjRelocation {
                    offset: 4,
                    symbol: slot_sym,
                    kind: RelocKind::Arm64PageOff12,
                    addend: 0,
                },
            ];
            (bytes, 4, relocs)
        }
        Arch::X86_64 => {
            // jmp qword ptr [rip + slot@DISP32] (FF 25 00 00 00 00)
            let bytes = vec![0xFF, 0x25, 0x00, 0x00, 0x00, 0x00];
            let relocs = vec![ObjRelocation {
                offset: 2,
                symbol: slot_sym,
                kind: RelocKind::PcRel32,
                addend: -4,
            }];
            (bytes, 16, relocs)
        }
        Arch::Wasm32 => unreachable!("wasm32 filtered out by target_supports_live_dispatch"),
    }
}

fn is_eligible_for_dispatch_stub(func: &ObjDefinedFunction) -> bool {
    if func.bytes.is_empty() || func.section_override.is_some() || func.comdat.is_some() {
        return false;
    }
    if !matches!(
        func.symbol.linkage,
        ObjLinkage::Global | ObjLinkage::Local | ObjLinkage::Weak
    ) {
        return false;
    }
    let (raw, _) = func.symbol.raw_name_and_verbatim();
    let stripped = raw.trim_start_matches('_');
    if stripped.is_empty() || wz_patcher::live_verify::is_generation_private(raw) {
        return false;
    }
    // Never redirect runtime entry points, allocators, panic/unwind hooks, or live agent internals.
    if matches!(
        stripped,
        "main"
            | "start"
            | "rust_eh_personality"
            | "rust_begin_unwind"
            | "rust_panic"
            | "rust_oom"
            | "rust_alloc"
            | "rust_dealloc"
            | "rust_realloc"
            | "rust_alloc_zeroed"
            | "rust_alloc_error_handler"
            | "rust_no_alloc_shim_is_unstable"
            | "rust_no_alloc_shim_is_unstable_v2"
    ) {
        return false;
    }
    if raw.starts_with("__wz_")
        || raw.starts_with("_wz_")
        || raw.starts_with("wz_live_")
        || raw.starts_with("whizzler_live_")
        || raw.starts_with(".L")
        || raw.starts_with("anon.")
        || raw.contains(".__wz_")
    {
        return false;
    }
    true
}

fn next_free_symbol_id(obj: &ObjectModule) -> u32 {
    let mut max_id = 0u32;
    let mut observe = |id: ObjSymbolId| {
        max_id = max_id.max(id.0.saturating_add(1));
    };
    for f in &obj.functions {
        observe(f.symbol.id);
    }
    for a in &obj.function_aliases {
        observe(a.symbol.id);
    }
    for d in &obj.data {
        observe(d.symbol.id);
    }
    for a in &obj.data_aliases {
        observe(a.symbol.id);
    }
    for e in &obj.extern_symbols {
        observe(e.id);
    }
    max_id
}

fn collect_existing_names(obj: &ObjectModule) -> FxHashSet<String> {
    let mut names = FxHashSet::default();
    for f in &obj.functions {
        names.insert(f.symbol.name.clone());
    }
    for a in &obj.function_aliases {
        names.insert(a.symbol.name.clone());
    }
    for d in &obj.data {
        names.insert(d.symbol.name.clone());
    }
    for a in &obj.data_aliases {
        names.insert(a.symbol.name.clone());
    }
    for e in &obj.extern_symbols {
        names.insert(e.name.clone());
    }
    names
}

fn unique_local_name(
    used: &mut FxHashSet<String>,
    base: &str,
    suffix: &str,
    id: u32,
) -> String {
    let clean: String = base
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '$' || c == '.' { c } else { '_' })
        .collect();
    let cand = format!("{clean}.{suffix}");
    if used.insert(cand.clone()) {
        return cand;
    }
    let fallback = format!("{clean}.{suffix}.{id}");
    used.insert(fallback.clone());
    fallback
}

#[cfg(test)]
mod tests {
    use super::*;
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
    use wz_obj::write_object;
    use wz_target::TargetSpec;

    fn make_sample_module(triple: &str) -> ObjectModule {
        let target = TargetSpec::parse(triple).unwrap();
        let mut obj = ObjectModule::new(target);
        let ret_bytes = match target.arch {
            Arch::AArch64 => 0xD65F_03C0u32.to_le_bytes().to_vec(), // ret
            Arch::X86_64 => vec![0xC3],                              // ret
            Arch::Wasm32 => vec![0x0B],
        };
        obj.functions.push(ObjDefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(0),
                name: "my_crate::compute".into(),
                linkage: ObjLinkage::Global,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            bytes: ret_bytes.clone(),
            align: 4,
            relocs: Vec::new(),
            unwind: None,
            cold: false,
            address_significant: true,
            comdat: None,
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });
        obj.functions.push(ObjDefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(1),
                name: "main".into(),
                linkage: ObjLinkage::Global,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            bytes: ret_bytes,
            align: 4,
            relocs: Vec::new(),
            unwind: None,
            cold: false,
            address_significant: true,
            comdat: None,
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });
        obj
    }

    #[test]
    fn release_opt_levels_never_enable_live_dispatch() {
        assert!(!live_dispatch_enabled(OptLevel::Default, true));
        assert!(!live_dispatch_enabled(OptLevel::Aggressive, true));
        assert!(!live_dispatch_enabled(OptLevel::Less, true));
        assert!(live_dispatch_enabled(OptLevel::None, true));
    }

    #[test]
    fn live_dispatch_keeps_poll_and_drop_code_in_its_generation() {
        for triple in ["aarch64-apple-darwin", "x86_64-unknown-linux-gnu"] {
            let mut obj = make_sample_module(triple);
            for name in [
                "_RINvNtCs123_4core3ptr13drop_in_placeNtC3app5StateE",
                "_RNCNvCs123_3app6handle0B3_",
                "_RINCNvCs123_3app6handle0lEB3_",
                "_ZN3app6handle28_$u7b$$u7b$closure$u7d$$u7d$17h0123456789abcdefE",
                "app::handle::{coroutine#0}",
                "<State as Future>::poll",
            ] {
                obj.functions[0].symbol.name = name.into();
                assert_eq!(apply_live_dispatch_stubs(&mut obj).unwrap(), 0, "{name}");
                assert!(obj.data.is_empty());
            }
            obj.functions[0].symbol.name = "app::Service::call".into();
            assert_eq!(apply_live_dispatch_stubs(&mut obj).unwrap(), 1);
        }
    }

    #[test]
    fn arm64_macho_emits_valid_frameless_stub_slot_and_metadata() {
        let mut obj = make_sample_module("aarch64-apple-darwin");
        let wrapped = apply_live_dispatch_stubs(&mut obj).unwrap();
        assert_eq!(wrapped, 1, "only compute should be wrapped; main skipped");

        let bytes = write_object(&obj.target, &obj, &obj.options).unwrap();
        let parsed = object::File::parse(&*bytes).unwrap();

        let jt = parsed
            .sections()
            .find(|s| s.name() == Ok("__wz_jt") && s.segment_name() == Ok(Some("__DATA")))
            .expect("Mach-O __DATA,__wz_jt section missing");
        assert_eq!(jt.size(), 8);

        let jtm = parsed
            .sections()
            .find(|s| s.name() == Ok("__wz_jtm") && s.segment_name() == Ok(Some("__DATA")))
            .expect("Mach-O __DATA,__wz_jtm section missing");
        assert_eq!(jtm.size(), 24);

        // Verify the acquire load is immediately before the tail branch.
        let compute_fn = obj
            .functions
            .iter()
            .find(|f| f.symbol.name == "my_crate::compute")
            .unwrap();
        assert_eq!(compute_fn.bytes.len(), 16);
        assert_eq!(&compute_fn.bytes[8..12], &0xC8DF_FE10u32.to_le_bytes());
        assert_eq!(compute_fn.relocs.len(), 2);
        assert_eq!(compute_fn.relocs[0].kind, RelocKind::Arm64Page21);
        assert_eq!(compute_fn.relocs[1].kind, RelocKind::Arm64PageOff12);
    }

    #[test]
    fn x86_64_elf_emits_valid_6byte_stub_slot_and_metadata() {
        let mut obj = make_sample_module("x86_64-unknown-linux-gnu");
        let wrapped = apply_live_dispatch_stubs(&mut obj).unwrap();
        assert_eq!(wrapped, 1);

        let bytes = write_object(&obj.target, &obj, &obj.options).unwrap();
        let parsed = object::File::parse(&*bytes).unwrap();

        let jt = parsed
            .sections()
            .find(|s| s.name() == Ok(ELF_JT_SECTION))
            .expect("ELF wz_jt section missing");
        assert_eq!(jt.size(), 8);

        let jtm = parsed
            .sections()
            .find(|s| s.name() == Ok(ELF_JTM_SECTION))
            .expect("ELF wz_jt_meta section missing");
        assert_eq!(jtm.size(), 24);

        assert!(
            parsed
                .symbols()
                .any(|s| s.name() == Ok("my_crate::compute") && s.is_global()),
            "global stub symbol must remain exported"
        );
        let compute_fn = obj
            .functions
            .iter()
            .find(|f| f.symbol.name == "my_crate::compute")
            .unwrap();
        assert_eq!(compute_fn.bytes, vec![0xFF, 0x25, 0, 0, 0, 0]);
        assert_eq!(compute_fn.relocs.len(), 1);
        assert_eq!(compute_fn.relocs[0].kind, RelocKind::PcRel32);
        assert_eq!(compute_fn.relocs[0].addend, -4);
    }
}
