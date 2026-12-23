//! Clean-room PE/COFF 64-bit relocatable object backend (`x86_64` & `aarch64`)
//! built on `object::write::Object`.
//!
//! Includes Windows x64 / ARM64 `.pdata` & `.xdata`, MSVC `__CxxFrameHandler3`
//! SEH `FuncInfo` / `UnwindMap` / `TryBlockMap` / `HandlerType` / `IPtoStateMap`
//! tables, Microsoft CodeView (`.debug$S` / `.debug$T`), and optional DWARF.

use std::cmp::Reverse;
use std::collections::BTreeMap;

use object::endian::Endianness;
use object::pe as coff;
use object::write::{
    Comdat, Object, Relocation as ObjReloc, SectionId, StandardSection, Symbol, SymbolId,
    SymbolSection,
};
use object::{
    Architecture, BinaryFormat, ComdatKind, RelocationFlags, SectionFlags,
    SectionKind as ObjSectionKind, SymbolFlags, SymbolKind as ObjSymbolKind, SymbolScope,
};
use rustc_hash::{FxHashMap, FxHashSet};
use wz_target::{Abi, Arch, ObjectFormat, TargetSpec};

use crate::codeview::{CvRelocKind, build_codeview};
use crate::dwarf::{DwarfRelocTarget, DwarfSectionKind, build_dwarf};
use crate::fold::PreparedModule;
use crate::model::{
    DebugFormat, DefinedFunction, Linkage, MsvcSehFuncInfo, ObjSymbolId, ObjectError,
    ObjectOptions, RelocKind, SectionKind, SymbolDecl, SymbolKind, UnwindRecord, Win64UnwindCode,
    WinArm64UnwindData,
};
use crate::validate::MAX_COFF_TLS_BSS_BYTES;

/// Target cap for emitted PE/COFF sections so `object 0.37.3` (non-bigobj writer)
/// never wraps `sections.len() as u16` modulo 65,536, leaving headroom for
/// fallback, unwind, debug, and `.drectve` sections.
const MAX_COFF_SECTIONS: usize = 60_000;
/// Hard non-bigobj PE/COFF section count limit (`0xFEFF`).
const HARD_COFF_SECTION_LIMIT: usize = 0xfeff;
/// Safety margin reserved above estimated fixed/debug/fallback sections.
const COFF_BUDGET_HEADROOM: usize = 64;

// Windows x64 UNWIND_INFO flags.
/// Windows x64 `UNWIND_INFO` exception-dispatch handler flag (`0x01`).
pub const UNW_FLAG_EHANDLER: u8 = 0x01;
/// Windows x64 `UNWIND_INFO` unwind/termination handler flag (`0x02`).
pub const UNW_FLAG_UHANDLER: u8 = 0x02;
/// Windows x64 `UNWIND_INFO` chained runtime-function flag (`0x04`).
pub const UNW_FLAG_CHAININFO: u8 = 0x04;

// Windows x64 UNWIND_CODE opcodes.
const UWOP_PUSH_NONVOL: u8 = 0;
const UWOP_ALLOC_LARGE: u8 = 1;
const UWOP_ALLOC_SMALL: u8 = 2;
const UWOP_SET_FPREG: u8 = 3;
const UWOP_SAVE_NONVOL: u8 = 4;
const UWOP_SAVE_NONVOL_FAR: u8 = 5;
const UWOP_SAVE_XMM128: u8 = 8;
const UWOP_SAVE_XMM128_FAR: u8 = 9;
const UWOP_PUSH_MACHFRAME: u8 = 10;

// Windows ARM64 `.xdata` end opcode used for 4-byte padding.
const ARM64_UNWIND_END: u8 = 0xe4;

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
enum ComdatGroupKey {
    Explicit(String),
    Func(ObjSymbolId),
    Data(ObjSymbolId),
}

struct ComdatEntry {
    kind: ComdatKind,
    leader_sym: SymbolId,
    sections: Vec<SectionId>,
}

struct CoffComdatPlan {
    func_groups: Vec<Option<(ComdatGroupKey, ComdatKind)>>,
    data_groups: Vec<Option<(ComdatGroupKey, ComdatKind)>>,
    func_emit_order: Vec<usize>,
    chained_parent_targets: FxHashSet<ObjSymbolId>,
}

fn is_frameless_win64_leaf(unwind: Option<&UnwindRecord>) -> bool {
    matches!(
        unwind,
        Some(UnwindRecord::Win64Unwind {
            prolog_size: 0,
            frame_reg: 0,
            frame_offset: 0,
            codes,
            handler: None,
            eh_handler: false,
            unwind_handler: false,
            seh_func_info: None,
            chained_parent: None,
        }) if codes.is_empty()
    )
}

fn func_needs_pdata(
    arch: Arch,
    unwind: Option<&UnwindRecord>,
    is_chained_parent: bool,
) -> bool {
    match (arch, unwind) {
        (Arch::X86_64, Some(UnwindRecord::Win64Unwind { .. })) => {
            is_chained_parent || !is_frameless_win64_leaf(unwind)
        }
        (Arch::AArch64, Some(UnwindRecord::WinArm64Unwind { .. })) => true,
        _ => false,
    }
}

fn func_needs_per_comdat_xdata(
    arch: Arch,
    unwind: Option<&UnwindRecord>,
    is_chained_parent: bool,
    module_personality: Option<ObjSymbolId>,
) -> bool {
    match (arch, unwind) {
        (
            Arch::X86_64,
            Some(UnwindRecord::Win64Unwind {
                handler,
                seh_func_info,
                chained_parent,
                ..
            }),
        ) => {
            is_chained_parent
                || handler.is_some()
                || seh_func_info.is_some()
                || chained_parent.is_some()
        }
        (
            Arch::AArch64,
            Some(UnwindRecord::WinArm64Unwind {
                handler,
                seh_func_info,
                ..
            }),
        ) => {
            let eff = if seh_func_info.is_some() {
                (*handler).or(module_personality)
            } else {
                *handler
            };
            eff.is_some() || seh_func_info.is_some()
        }
        _ => false,
    }
}

fn build_retained_sets(module: &PreparedModule<'_>) -> (FxHashSet<ObjSymbolId>, FxHashSet<ObjSymbolId>) {
    let raw_retained: FxHashSet<ObjSymbolId> = module.retained_symbols.iter().copied().collect();
    let mut retained_funcs = raw_retained.clone();
    let mut retained_data = raw_retained.clone();
    for alias in module.function_aliases.iter() {
        if raw_retained.contains(&alias.symbol.id) {
            retained_funcs.insert(alias.target);
        }
    }
    for alias in module.data_aliases.iter() {
        if raw_retained.contains(&alias.symbol.id) {
            retained_data.insert(alias.target);
        }
    }
    (retained_funcs, retained_data)
}

/// Discovers unique funclet/child -> root parent relationships from both
/// Win64 `UNW_FLAG_CHAININFO` (`chained_parent`) and MSVC SEH `FuncInfo` tables
/// (`unwind_map[*].action` and `try_blocks[*].handlers[*].catch_handler`).
/// Ambiguous multi-parent claims are discarded rather than guessing.
fn build_func_parent_map(
    functions: &[DefinedFunction],
) -> (FxHashMap<ObjSymbolId, ObjSymbolId>, FxHashSet<ObjSymbolId>) {
    let defined: FxHashSet<ObjSymbolId> = functions.iter().map(|f| f.symbol.id).collect();
    let mut claims: FxHashMap<ObjSymbolId, Option<ObjSymbolId>> = FxHashMap::default();
    let mut chained_parent_targets: FxHashSet<ObjSymbolId> = FxHashSet::default();

    let mut claim = |child: ObjSymbolId, parent: ObjSymbolId| {
        if child == parent || !defined.contains(&child) || !defined.contains(&parent) {
            return;
        }
        match claims.get_mut(&child) {
            None => {
                claims.insert(child, Some(parent));
            }
            Some(Some(existing)) if *existing == parent => {}
            Some(slot) => {
                *slot = None;
            }
        }
    };

    for func in functions {
        let self_id = func.symbol.id;
        match func.unwind.as_ref() {
            Some(UnwindRecord::Win64Unwind {
                chained_parent,
                seh_func_info,
                ..
            }) => {
                if let Some(parent_id) = *chained_parent {
                    if defined.contains(&parent_id) {
                        chained_parent_targets.insert(parent_id);
                    }
                    claim(self_id, parent_id);
                }
                if let Some(seh) = seh_func_info {
                    record_seh_funclet_claims(self_id, seh, &mut claim);
                }
            }
            Some(UnwindRecord::WinArm64Unwind {
                seh_func_info: Some(seh),
                ..
            }) => {
                record_seh_funclet_claims(self_id, seh, &mut claim);
            }
            _ => {}
        }
    }

    let direct: FxHashMap<ObjSymbolId, ObjSymbolId> = claims
        .into_iter()
        .filter_map(|(child, parent)| parent.map(|p| (child, p)))
        .collect();

    // Flatten chains to root parent with cycle detection.
    let mut resolved: FxHashMap<ObjSymbolId, ObjSymbolId> = FxHashMap::default();
    for (&child, &parent) in &direct {
        let mut cur = parent;
        let mut seen = FxHashSet::default();
        seen.insert(child);
        let mut valid = true;
        while let Some(&next) = direct.get(&cur) {
            if !seen.insert(cur) {
                valid = false;
                break;
            }
            cur = next;
        }
        if valid {
            resolved.insert(child, cur);
        }
    }

    (resolved, chained_parent_targets)
}

fn record_seh_funclet_claims(
    parent_id: ObjSymbolId,
    seh: &MsvcSehFuncInfo,
    claim: &mut impl FnMut(ObjSymbolId, ObjSymbolId),
) {
    for entry in &seh.unwind_map {
        if let Some(action_id) = entry.action {
            claim(action_id, parent_id);
        }
    }
    for tb in &seh.try_blocks {
        for h in &tb.handlers {
            claim(h.catch_handler, parent_id);
        }
    }
}

fn plan_coff_comdats(
    target: &TargetSpec,
    module: &PreparedModule<'_>,
    options: &ObjectOptions,
    section_budget_cap: usize,
) -> CoffComdatPlan {
    let (mut retained_funcs, retained_data) = build_retained_sets(module);
    let (child_to_parent, chained_parent_targets) = build_func_parent_map(&module.functions);

    let func_idx_by_sym: FxHashMap<ObjSymbolId, usize> = module
        .functions
        .iter()
        .enumerate()
        .map(|(i, f)| (f.symbol.id, i))
        .collect();

    // If a funclet/child is retained, keep its parent non-discardable too.
    for (&child_id, &parent_id) in &child_to_parent {
        if retained_funcs.contains(&child_id) {
            retained_funcs.insert(parent_id);
        }
    }

    let mut func_groups: Vec<Option<(ComdatGroupKey, ComdatKind)>> =
        vec![None; module.functions.len()];
    let mut data_groups: Vec<Option<(ComdatGroupKey, ComdatKind)>> = vec![None; module.data.len()];

    // Priority 1: Mandatory explicit COMDATs (`Linkage::Weak` or caller-specified `comdat`).
    let mut explicit_func_members: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, func) in module.functions.iter().enumerate() {
        if let Some(ref group_name) = func.comdat {
            func_groups[idx] = Some((
                ComdatGroupKey::Explicit(group_name.clone()),
                ComdatKind::Any,
            ));
            explicit_func_members
                .entry(group_name.clone())
                .or_default()
                .push(idx);
        }
    }
    // Attach ungrouped SEH funclets/chained children to their parent's explicit COMDAT group
    // so an explicit COMDAT discard can never leave a dangling chained unwind reference.
    for (idx, func) in module.functions.iter().enumerate() {
        if func_groups[idx].is_some() {
            continue;
        }
        if let Some(&root_sym) = child_to_parent.get(&func.symbol.id)
            && let Some(&root_idx) = func_idx_by_sym.get(&root_sym)
            && let Some(ref group_name) = module.functions[root_idx].comdat
        {
            func_groups[idx] = Some((
                ComdatGroupKey::Explicit(group_name.clone()),
                ComdatKind::Any,
            ));
            explicit_func_members
                .entry(group_name.clone())
                .or_default()
                .push(idx);
        }
    }
    // Elect the leader for every explicit group: prefer a non-child parent over a funclet
    // (avoiding alphabetical `'?' < '_'` leader inversion), then prefer external linkage.
    let mut group_leaders: BTreeMap<ComdatGroupKey, usize> = BTreeMap::new();
    for (group_name, members) in &explicit_func_members {
        let leader_idx = members
            .iter()
            .copied()
            .min_by_key(|&idx| {
                let f = &module.functions[idx];
                let is_child = child_to_parent
                    .get(&f.symbol.id)
                    .and_then(|root| func_idx_by_sym.get(root))
                    .is_some_and(|&ridx| {
                        matches!(
                            func_groups[ridx].as_ref(),
                            Some((ComdatGroupKey::Explicit(g), _)) if g == group_name
                        )
                    });
                let is_local = f.symbol.linkage == Linkage::Local;
                (is_child, is_local, idx)
            })
            .expect("explicit COMDAT group is non-empty");
        group_leaders.insert(ComdatGroupKey::Explicit(group_name.clone()), leader_idx);
    }

    let mut priority1_sections: usize = 0;
    for members in explicit_func_members.values() {
        let mut needs_xdata = false;
        for &idx in members {
            let f = &module.functions[idx];
            priority1_sections += 1; // text section
            if options.unwind_info {
                let is_cp = chained_parent_targets.contains(&f.symbol.id);
                if func_needs_pdata(target.arch, f.unwind.as_ref(), is_cp) {
                    priority1_sections += 1;
                }
                if func_needs_per_comdat_xdata(
                    target.arch,
                    f.unwind.as_ref(),
                    is_cp,
                    module.personality,
                ) {
                    needs_xdata = true;
                }
            }
        }
        if needs_xdata {
            priority1_sections += 1;
        }
    }

    for (idx, data) in module.data.iter().enumerate() {
        if data.symbol.linkage != Linkage::Common
            && let Some(ref group_name) = data.comdat
        {
            data_groups[idx] = Some((
                ComdatGroupKey::Explicit(group_name.clone()),
                ComdatKind::Any,
            ));
            priority1_sections += 1;
        }
    }

    // Reserve sections for standard/fallback/unwind/`.drectve`/custom/debug sections.
    let mut reserved: usize = 12 + COFF_BUDGET_HEADROOM;
    if module.embedded_wzir.as_ref().is_some_and(|b| !b.is_empty()) {
        reserved += 1;
    }
    let mut custom_fn_overrides: FxHashSet<&str> = FxHashSet::default();
    let mut custom_data_secs: FxHashSet<&str> = FxHashSet::default();
    for (idx, f) in module.functions.iter().enumerate() {
        if func_groups[idx].is_none()
            && let Some(ref ov) = f.section_override
        {
            custom_fn_overrides.insert(ov.as_str());
        }
    }
    for (idx, d) in module.data.iter().enumerate() {
        if data_groups[idx].is_none() {
            if let Some(ref ov) = d.section_override {
                custom_data_secs.insert(ov.as_str());
            } else if let SectionKind::Custom(ref name) = d.section {
                custom_data_secs.insert(name.as_str());
            }
        }
    }
    reserved += custom_fn_overrides.len() * 2 + custom_data_secs.len();
    if module.debug_info.is_some() {
        let use_codeview = match options.debug_format {
            DebugFormat::None => false,
            DebugFormat::CodeView => true,
            DebugFormat::Dwarf => false,
            DebugFormat::Auto => {
                target.abi == Abi::Msvc
                    || module
                        .debug_info
                        .as_ref()
                        .is_some_and(|d| d.emit_codeview)
            }
        };
        let use_dwarf = match options.debug_format {
            DebugFormat::None => false,
            DebugFormat::Dwarf => true,
            DebugFormat::CodeView => false,
            DebugFormat::Auto => !use_codeview,
        };
        if use_codeview {
            reserved += 2;
        }
        if use_dwarf {
            reserved += 16;
        }
    }

    let mut remaining_budget =
        section_budget_cap.saturating_sub(reserved.saturating_add(priority1_sections));

    if options.emit_per_symbol_comdats {
        // Priority 2: Non-weak function COMDAT groups (parent + attached funclets atomically).
        let mut children_by_root: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for (idx, func) in module.functions.iter().enumerate() {
            if func_groups[idx].is_some() || retained_funcs.contains(&func.symbol.id) {
                continue;
            }
            if let Some(&root_sym) = child_to_parent.get(&func.symbol.id)
                && let Some(&root_idx) = func_idx_by_sym.get(&root_sym)
                && func_groups[root_idx].is_none()
            {
                children_by_root.entry(root_idx).or_default().push(idx);
            }
        }

        struct FuncCandidate {
            root_idx: usize,
            members: Vec<usize>,
            cost: usize,
            total_bytes: u64,
        }
        let mut fn_candidates: Vec<FuncCandidate> = Vec::new();
        for (idx, func) in module.functions.iter().enumerate() {
            if func_groups[idx].is_some()
                || func.section_override.is_some()
                || retained_funcs.contains(&func.symbol.id)
                || child_to_parent.contains_key(&func.symbol.id)
            {
                continue;
            }
            let mut members = vec![idx];
            if let Some(kids) = children_by_root.get(&idx) {
                members.extend_from_slice(kids);
            }
            let mut cost = 0usize;
            let mut total_bytes = 0u64;
            let mut needs_xdata = false;
            for &m_idx in &members {
                let mf = &module.functions[m_idx];
                cost += 1;
                total_bytes = total_bytes.saturating_add(mf.bytes.len() as u64);
                if options.unwind_info {
                    let is_cp = chained_parent_targets.contains(&mf.symbol.id);
                    if func_needs_pdata(target.arch, mf.unwind.as_ref(), is_cp) {
                        cost += 1;
                    }
                    if func_needs_per_comdat_xdata(
                        target.arch,
                        mf.unwind.as_ref(),
                        is_cp,
                        module.personality,
                    ) {
                        needs_xdata = true;
                    }
                }
            }
            if needs_xdata {
                cost += 1;
            }
            fn_candidates.push(FuncCandidate {
                root_idx: idx,
                members,
                cost,
                total_bytes,
            });
        }
        fn_candidates.sort_by_key(|c| (Reverse(c.total_bytes), c.root_idx));

        for cand in fn_candidates {
            if cand.cost <= remaining_budget {
                let root_sym = module.functions[cand.root_idx].symbol.id;
                let key = ComdatGroupKey::Func(root_sym);
                for m_idx in cand.members {
                    func_groups[m_idx] = Some((key.clone(), ComdatKind::NoDuplicates));
                }
                group_leaders.insert(key, cand.root_idx);
                remaining_budget -= cand.cost;
            }
        }

        // Priority 3: Eligible data objects ordered by payload size descending.
        let mut data_candidates: Vec<(u64, usize)> = Vec::new();
        for (idx, data) in module.data.iter().enumerate() {
            if data_groups[idx].is_some()
                || data.symbol.linkage == Linkage::Common
                || data.section_override.is_some()
                || retained_data.contains(&data.symbol.id)
            {
                continue;
            }
            if !matches!(
                data.section,
                SectionKind::Rodata
                    | SectionKind::RodataCString
                    | SectionKind::Literal4
                    | SectionKind::Literal8
                    | SectionKind::Literal16
                    | SectionKind::DataRelRo
                    | SectionKind::Data
                    | SectionKind::Bss
                    | SectionKind::TlsData
                    | SectionKind::TlsBss
            ) {
                continue;
            }
            let size = if data.section.is_bss() {
                data.zero_fill_len
            } else {
                data.bytes.len() as u64
            };
            data_candidates.push((size, idx));
        }
        data_candidates.sort_by_key(|&(size, idx)| (Reverse(size), idx));
        for (_, idx) in data_candidates {
            if remaining_budget == 0 {
                break;
            }
            data_groups[idx] = Some((
                ComdatGroupKey::Data(module.data[idx].symbol.id),
                ComdatKind::NoDuplicates,
            ));
            remaining_budget -= 1;
        }
    }

    // Build emission order so each COMDAT group's elected leader (parent) is emitted first,
    // immediately followed by its associative members (funclets), while keeping non-COMDAT
    // functions in canonical order.
    let mut deferred_children: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    let mut is_deferred = vec![false; module.functions.len()];
    for (idx, group_opt) in func_groups.iter().enumerate() {
        if let Some((ref key, _)) = *group_opt
            && let Some(&leader_idx) = group_leaders.get(key)
            && idx != leader_idx
        {
            deferred_children.entry(leader_idx).or_default().push(idx);
            is_deferred[idx] = true;
        }
    }
    let mut func_emit_order = Vec::with_capacity(module.functions.len());
    for (idx, &deferred) in is_deferred.iter().enumerate() {
        if deferred {
            continue;
        }
        func_emit_order.push(idx);
        if let Some(children) = deferred_children.get(&idx) {
            func_emit_order.extend_from_slice(children);
        }
    }
    debug_assert_eq!(func_emit_order.len(), module.functions.len());

    CoffComdatPlan {
        func_groups,
        data_groups,
        func_emit_order,
        chained_parent_targets,
    }
}

/// Emits a complete PE/COFF 64-bit relocatable object file for `target`.
pub(crate) fn emit_coff(
    target: &TargetSpec,
    module: &PreparedModule<'_>,
    options: &ObjectOptions,
) -> Result<Vec<u8>, ObjectError> {
    let arch = target.arch;
    let obj_arch = match arch {
        Arch::X86_64 => Architecture::X86_64,
        Arch::AArch64 => Architecture::Aarch64,
    };

    let plan = plan_coff_comdats(target, module, options, MAX_COFF_SECTIONS);
    let mut obj = Object::new(BinaryFormat::Coff, obj_arch, Endianness::Little);
    let mut section_ids: FxHashSet<SectionId> = FxHashSet::default();

    let mut sym_map: FxHashMap<ObjSymbolId, SymbolId> = FxHashMap::default();
    let mut custom_sections: FxHashMap<Vec<u8>, SectionId> = FxHashMap::default();
    let mut comdat_groups: BTreeMap<ComdatGroupKey, ComdatEntry> = BTreeMap::new();

    let mut cold_text_sec: Option<SectionId> = None;
    let mut crt_init_sec: Option<SectionId> = None;
    let mut crt_fini_sec: Option<SectionId> = None;

    // 1. Emit defined functions in leader-first order for COMDAT groups.
    let mut func_placements: FxHashMap<ObjSymbolId, (SectionId, u64, u64)> = FxHashMap::default();
    let mut func_text_sections: FxHashMap<ObjSymbolId, Vec<u8>> = FxHashMap::default();
    let mut func_comdat_keys: FxHashMap<ObjSymbolId, ComdatGroupKey> = FxHashMap::default();
    for &idx in &plan.func_emit_order {
        let func = &module.functions[idx];
        let comdat_info = plan.func_groups[idx].as_ref();
        let in_comdat = comdat_info.is_some();

        let (sec_id, text_sec_name) = if in_comdat {
            let sec_name = func.section_override.clone().unwrap_or_else(|| {
                if options.cold_section_split && func.cold {
                    ".text$unlikely".to_owned()
                } else {
                    ".text$mn".to_owned()
                }
            });
            let name_bytes = sec_name.into_bytes();
            let id = obj.add_section(Vec::new(), name_bytes.clone(), ObjSectionKind::Text);
            section_ids.insert(id);
            obj.section_symbol(id);
            (id, name_bytes)
        } else if let Some(ref ov) = func.section_override {
            let name_bytes = ov.as_bytes().to_vec();
            let id = get_or_create_coff_section(
                &mut obj,
                &mut custom_sections,
                &mut section_ids,
                &name_bytes,
                ObjSectionKind::Text,
            );
            (id, name_bytes)
        } else if options.cold_section_split && func.cold {
            let id = *cold_text_sec.get_or_insert_with(|| {
                let s = obj.add_section(
                    Vec::new(),
                    b".text$unlikely".to_vec(),
                    ObjSectionKind::Text,
                );
                section_ids.insert(s);
                s
            });
            (id, b".text$unlikely".to_vec())
        } else {
            let id = obj.section_id(StandardSection::Text);
            section_ids.insert(id);
            (id, b".text".to_vec())
        };

        let sym_id = add_coff_symbol(&mut obj, &func.symbol, false, in_comdat);
        let offset = obj.add_symbol_data(sym_id, sec_id, &func.bytes, u64::from(func.align));
        let size = func.bytes.len() as u64;
        sym_map.insert(func.symbol.id, sym_id);
        func_placements.insert(func.symbol.id, (sec_id, offset, size));
        func_text_sections.insert(func.symbol.id, text_sec_name);

        if let Some((group_key, group_kind)) = comdat_info {
            func_comdat_keys.insert(func.symbol.id, group_key.clone());
            comdat_groups
                .entry(group_key.clone())
                .or_insert_with(|| ComdatEntry {
                    kind: *group_kind,
                    leader_sym: sym_id,
                    sections: Vec::new(),
                })
                .sections
                .push(sec_id);
        }
    }

    // Emit function aliases from safe ICF.
    for alias in module.function_aliases.iter() {
        let &(sec_id, offset, size) = func_placements.get(&alias.target).ok_or_else(|| {
            ObjectError::EmitError(format!(
                "missing target placement for COFF function alias {:?}",
                alias.target
            ))
        })?;
        let sym_id = add_coff_symbol(&mut obj, &alias.symbol, false, false);
        obj.set_symbol_data(sym_id, sec_id, offset, size);
        sym_map.insert(alias.symbol.id, sym_id);
    }

    // 2. Emit defined data objects.
    let mut data_placements: FxHashMap<ObjSymbolId, (SectionId, u64, u64)> = FxHashMap::default();
    let mut bss_sizes: FxHashMap<SectionId, u64> = FxHashMap::default();
    let mut total_tls_bss_bytes: u64 = 0;
    for (idx, data) in module.data.iter().enumerate() {
        if data.symbol.linkage == Linkage::Common {
            let sym_id = obj.add_common_symbol(
                Symbol {
                    name: data.symbol.linker_name(ObjectFormat::Coff).into_bytes(),
                    value: 0,
                    size: 0,
                    kind: ObjSymbolKind::Data,
                    scope: SymbolScope::Dynamic,
                    weak: false,
                    section: SymbolSection::Undefined,
                    flags: SymbolFlags::None,
                },
                data.zero_fill_len,
                u64::from(data.align),
            );
            sym_map.insert(data.symbol.id, sym_id);
            continue;
        }

        let comdat_info = plan.data_groups[idx].as_ref();
        let in_comdat = comdat_info.is_some();

        let sec_id = if in_comdat {
            let (base, kind) = coff_data_section_base(&data.section);
            let sec_name = data.section_override.clone().unwrap_or_else(|| {
                if matches!(data.section, SectionKind::TlsData | SectionKind::TlsBss) {
                    // PE/COFF TLS sections must sort strictly between `.tls` and `.tls$ZZZ`
                    // (MSVC's `tlssup` sentinels); a `$<symbol>` suffix starting with `_`
                    // (`0x5F > 'Z'`) would sort past `.tls$ZZZ`. Multiple COMDAT sections
                    // may share the exact `.tls$` name.
                    ".tls$".to_owned()
                } else {
                    format!("{base}$r")
                }
            });
            let id = obj.add_section(Vec::new(), sec_name.into_bytes(), kind);
            section_ids.insert(id);
            if obj.section_flags(obj.section(id)) == SectionFlags::None {
                obj.section_mut(id).flags = SectionFlags::Coff {
                    characteristics: coff::IMAGE_SCN_CNT_INITIALIZED_DATA
                        | coff::IMAGE_SCN_MEM_READ
                        | coff::IMAGE_SCN_MEM_WRITE,
                };
            }
            obj.section_symbol(id);
            id
        } else if let Some(ref ov) = data.section_override {
            let (_, kind) = coff_data_section_base(&data.section);
            get_or_create_coff_section(
                &mut obj,
                &mut custom_sections,
                &mut section_ids,
                ov.as_bytes(),
                kind,
            )
        } else {
            let id = match &data.section {
                SectionKind::Rodata
                | SectionKind::RodataCString
                | SectionKind::Literal4
                | SectionKind::Literal8
                | SectionKind::Literal16
                | SectionKind::DataRelRo => obj.section_id(StandardSection::ReadOnlyData),
                SectionKind::Data => obj.section_id(StandardSection::Data),
                SectionKind::Bss => obj.section_id(StandardSection::UninitializedData),
                SectionKind::TlsData | SectionKind::TlsBss => obj.section_id(StandardSection::Tls),
                SectionKind::InitArray => *crt_init_sec.get_or_insert_with(|| {
                    obj.add_section(
                        Vec::new(),
                        b".CRT$XCU".to_vec(),
                        ObjSectionKind::ReadOnlyData,
                    )
                }),
                SectionKind::FiniArray => *crt_fini_sec.get_or_insert_with(|| {
                    obj.add_section(
                        Vec::new(),
                        b".CRT$XTA".to_vec(),
                        ObjSectionKind::ReadOnlyData,
                    )
                }),
                SectionKind::Custom(name) => get_or_create_coff_section(
                    &mut obj,
                    &mut custom_sections,
                    &mut section_ids,
                    name.as_bytes(),
                    ObjSectionKind::Data,
                ),
                SectionKind::Text | SectionKind::TextCold => obj.section_id(StandardSection::Text),
            };
            section_ids.insert(id);
            id
        };

        let sym_id = add_coff_symbol(&mut obj, &data.symbol, false, in_comdat);
        let (offset, size) = if data.section == SectionKind::Bss {
            let align_u64 = u64::from(data.align);
            let cur = bss_sizes.entry(sec_id).or_insert(0);
            let mask = align_u64 - 1;
            let aligned = if (*cur & mask) != 0 {
                cur.checked_add(mask)
                    .ok_or_else(|| ObjectError::EmitError("COFF BSS alignment overflow".into()))?
                    & !mask
            } else {
                *cur
            };
            let new_size = aligned
                .checked_add(data.zero_fill_len)
                .ok_or_else(|| ObjectError::EmitError("COFF BSS section size overflow".into()))?;
            if new_size > u64::from(u32::MAX) {
                return Err(ObjectError::EmitError(format!(
                    "COFF BSS section size {new_size} exceeds u32::MAX"
                )));
            }
            *cur = new_size;
            let off = obj.add_symbol_bss(sym_id, sec_id, data.zero_fill_len, align_u64);
            (off, data.zero_fill_len)
        } else if data.section == SectionKind::TlsBss {
            // PE/COFF stores zero-initialized TLS in `.tls$` as zero bytes.
            total_tls_bss_bytes = total_tls_bss_bytes
                .checked_add(data.zero_fill_len)
                .ok_or_else(|| ObjectError::EmitError("COFF TlsBss total size overflow".into()))?;
            if data.zero_fill_len > MAX_COFF_TLS_BSS_BYTES
                || total_tls_bss_bytes > MAX_COFF_TLS_BSS_BYTES
            {
                return Err(ObjectError::EmitError(format!(
                    "COFF TlsBss zero-fill allocation ({}) exceeds {MAX_COFF_TLS_BSS_BYTES}-byte cap",
                    data.zero_fill_len
                )));
            }
            let zero_len = usize::try_from(data.zero_fill_len).map_err(|_| {
                ObjectError::EmitError(format!(
                    "COFF TlsBss zero_fill_len {} overflows usize",
                    data.zero_fill_len
                ))
            })?;
            let zeros = vec![0u8; zero_len];
            let off = obj.add_symbol_data(sym_id, sec_id, &zeros, u64::from(data.align));
            (off, data.zero_fill_len)
        } else {
            let off = obj.add_symbol_data(sym_id, sec_id, &data.bytes, u64::from(data.align));
            (off, data.bytes.len() as u64)
        };
        sym_map.insert(data.symbol.id, sym_id);
        data_placements.insert(data.symbol.id, (sec_id, offset, size));

        if let Some((group_key, group_kind)) = comdat_info {
            comdat_groups
                .entry(group_key.clone())
                .or_insert_with(|| ComdatEntry {
                    kind: *group_kind,
                    leader_sym: sym_id,
                    sections: Vec::new(),
                })
                .sections
                .push(sec_id);
        }
    }

    // Emit data aliases from fold_rodata.
    for alias in module.data_aliases.iter() {
        let &(sec_id, offset, size) = data_placements.get(&alias.target).ok_or_else(|| {
            ObjectError::EmitError(format!(
                "missing target placement for COFF data alias {:?}",
                alias.target
            ))
        })?;
        let sym_id = add_coff_symbol(&mut obj, &alias.symbol, false, false);
        obj.set_symbol_data(sym_id, sec_id, offset, size);
        sym_map.insert(alias.symbol.id, sym_id);
    }

    // 3. Emit external symbol declarations.
    for ext in module.extern_symbols.iter() {
        let sym_id = add_coff_symbol(&mut obj, ext, true, false);
        sym_map.insert(ext.id, sym_id);
    }

    // 4. Attach relocations for functions and data.
    for func in module.functions.iter() {
        let &(sec_id, base_off, _) = func_placements.get(&func.symbol.id).ok_or_else(|| {
            ObjectError::EmitError(format!("missing function placement {:?}", func.symbol.id))
        })?;
        for reloc in &func.relocs {
            let target_sym = resolve_sym(&sym_map, reloc.symbol)?;
            let (typ, adj_addend) =
                map_coff_reloc(func.symbol.id, arch, reloc.kind, reloc.addend)?;
            let abs_off = base_off.checked_add(u64::from(reloc.offset)).ok_or_else(|| {
                ObjectError::EmitError("COFF function relocation offset overflow".into())
            })?;
            obj.add_relocation(
                sec_id,
                ObjReloc {
                    offset: abs_off,
                    symbol: target_sym,
                    addend: adj_addend,
                    flags: RelocationFlags::Coff { typ },
                },
            )
            .map_err(|e| ObjectError::EmitError(e.to_string()))?;
        }
    }

    for data in module.data.iter() {
        if data.relocs.is_empty() {
            continue;
        }
        let &(sec_id, base_off, _) = data_placements.get(&data.symbol.id).ok_or_else(|| {
            ObjectError::EmitError(format!("missing data placement {:?}", data.symbol.id))
        })?;
        for reloc in &data.relocs {
            let target_sym = resolve_sym(&sym_map, reloc.symbol)?;
            let (typ, adj_addend) =
                map_coff_reloc(data.symbol.id, arch, reloc.kind, reloc.addend)?;
            let abs_off = base_off.checked_add(u64::from(reloc.offset)).ok_or_else(|| {
                ObjectError::EmitError("COFF data relocation offset overflow".into())
            })?;
            obj.add_relocation(
                sec_id,
                ObjReloc {
                    offset: abs_off,
                    symbol: target_sym,
                    addend: adj_addend,
                    flags: RelocationFlags::Coff { typ },
                },
            )
            .map_err(|e| ObjectError::EmitError(e.to_string()))?;
        }
    }

    // 5. Emit Windows `.pdata` / `.xdata` (+ MSVC `__CxxFrameHandler3` SEH tables),
    //    attaching per-COMDAT `.pdata`/`.xdata` sections to their parent COMDAT group
    //    before finalizing COFF COMDAT registrations.
    if options.unwind_info {
        match arch {
            Arch::X86_64 => emit_win64_unwind(
                module,
                &plan.func_emit_order,
                &func_comdat_keys,
                &plan.chained_parent_targets,
                &mut obj,
                &sym_map,
                &func_text_sections,
                &mut comdat_groups,
                &mut section_ids,
            )?,
            Arch::AArch64 => {
                emit_win_arm64_unwind(
                    module,
                    &plan.func_emit_order,
                    &func_comdat_keys,
                    &mut obj,
                    &sym_map,
                    &func_text_sections,
                    &mut comdat_groups,
                    &mut section_ids,
                )?;
            }
        }
    }

    // Register COFF COMDAT groups deterministically (including associative `.pdata`/`.xdata`
    // and outlined SEH funclet sections attached during unwind emission).
    for entry in comdat_groups.into_values() {
        obj.add_comdat(Comdat {
            kind: entry.kind,
            symbol: entry.leader_sym,
            sections: entry.sections,
        });
    }

    // 5b. Emit `.drectve` `/INCLUDE:` directives for retained (`#[used]`) non-local symbols.
    emit_coff_retained_directives(module, &mut obj, &mut section_ids)?;

    // 6. Emit debug sections (CodeView `.debug$T`/`.debug$S` or DWARF `.debug_*`).
    if let Some(debug_info) = module.debug_info {
        let use_codeview = match options.debug_format {
            DebugFormat::None => false,
            DebugFormat::CodeView => true,
            DebugFormat::Dwarf => false,
            DebugFormat::Auto => target.abi == Abi::Msvc || debug_info.emit_codeview,
        };
        let use_dwarf = match options.debug_format {
            DebugFormat::None => false,
            DebugFormat::Dwarf => true,
            DebugFormat::CodeView => false,
            DebugFormat::Auto => !use_codeview,
        };

        if use_codeview {
            emit_coff_codeview(arch, debug_info, module, &mut obj, &sym_map, &mut section_ids)?;
        }
        if use_dwarf {
            emit_coff_dwarf(arch, debug_info, module, &mut obj, &sym_map, &mut section_ids)?;
        }
    }

    // 6b. Emit non-alloc `.wzir` section (`IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_LNK_REMOVE`)
    //     so MSVC `link.exe` / `lld-link` silently discard it from final PE outputs.
    if let Some(wzir) = module.embedded_wzir
        && !wzir.is_empty()
    {
        let sec_id = obj.add_section(Vec::new(), b".wzir".to_vec(), ObjSectionKind::Other);
        section_ids.insert(sec_id);
        obj.section_mut(sec_id).flags = SectionFlags::Coff {
            characteristics: coff::IMAGE_SCN_CNT_INITIALIZED_DATA | coff::IMAGE_SCN_LNK_REMOVE,
        };
        obj.append_section_data(sec_id, wzir, 1);
    }

    if section_ids.len() > HARD_COFF_SECTION_LIMIT {
        return Err(ObjectError::EmitError(format!(
            "COFF section count {} exceeds non-bigobj limit {HARD_COFF_SECTION_LIMIT}",
            section_ids.len()
        )));
    }

    obj.write()
        .map_err(|e| ObjectError::EmitError(e.to_string()))
}

fn emit_coff_retained_directives(
    module: &PreparedModule<'_>,
    obj: &mut Object<'_>,
    section_ids: &mut FxHashSet<SectionId>,
) -> Result<(), ObjectError> {
    if module.retained_symbols.is_empty() {
        return Ok(());
    }
    let retained: FxHashSet<ObjSymbolId> = module.retained_symbols.iter().copied().collect();
    let mut names: Vec<String> = Vec::new();
    let mut push_if_retained = |decl: &SymbolDecl| {
        if retained.contains(&decl.id) && decl.linkage != Linkage::Local {
            names.push(decl.linker_name(ObjectFormat::Coff));
        }
    };
    for f in module.functions.iter() {
        push_if_retained(&f.symbol);
    }
    for a in module.function_aliases.iter() {
        push_if_retained(&a.symbol);
    }
    for d in module.data.iter() {
        push_if_retained(&d.symbol);
    }
    for a in module.data_aliases.iter() {
        push_if_retained(&a.symbol);
    }
    if names.is_empty() {
        return Ok(());
    }
    names.sort();
    names.dedup();

    let mut directives = Vec::new();
    for name in names {
        if name.bytes().any(|b| matches!(b, b'\r' | b'\n' | 0)) {
            return Err(ObjectError::EmitError(format!(
                "COFF retained symbol `{name}` contains control characters forbidden in `.drectve`"
            )));
        }
        directives.extend_from_slice(b" /INCLUDE:");
        append_coff_directive_arg(&mut directives, &name);
    }
    let sec_id = obj.add_section(Vec::new(), b".drectve".to_vec(), ObjSectionKind::Linker);
    section_ids.insert(sec_id);
    obj.append_section_data(sec_id, &directives, 1);
    Ok(())
}

/// Appends `arg` to a COFF `.drectve` command line using Win32 quoting rules so spaces,
/// quotes, and trailing backslashes cannot break or inject linker directives.
fn append_coff_directive_arg(out: &mut Vec<u8>, arg: &str) {
    if !arg.bytes().any(|b| b.is_ascii_whitespace() || b == b'"') {
        out.extend_from_slice(arg.as_bytes());
        return;
    }
    out.push(b'"');
    let mut backslashes = 0usize;
    for b in arg.bytes() {
        match b {
            b'\\' => backslashes += 1,
            b'"' => {
                for _ in 0..(backslashes * 2 + 1) {
                    out.push(b'\\');
                }
                out.push(b'"');
                backslashes = 0;
            }
            other => {
                for _ in 0..backslashes {
                    out.push(b'\\');
                }
                backslashes = 0;
                out.push(other);
            }
        }
    }
    for _ in 0..(backslashes * 2) {
        out.push(b'\\');
    }
    out.push(b'"');
}

/// Derives the `.pdata` section name matching a COFF text section's `$`-suffix
/// (e.g. `.text` -> `.pdata`, `.text$unlikely` -> `.pdata$unlikely`, `.text$foo` -> `.pdata$foo`)
/// so MSVC `link.exe` merges `.pdata` subsections in the exact same alphabetical order as
/// `.text` subsections, keeping PE `.pdata` strictly RVA-monotonic across multi-CGU links.
fn pdata_section_name_for_text(text_sec_name: &[u8]) -> Vec<u8> {
    if let Some(pos) = text_sec_name.iter().position(|&b| b == b'$') {
        let mut name = Vec::with_capacity(6 + text_sec_name.len() - pos);
        name.extend_from_slice(b".pdata");
        name.extend_from_slice(&text_sec_name[pos..]);
        name
    } else {
        b".pdata".to_vec()
    }
}

fn get_or_create_pdata_section(
    obj: &mut Object<'_>,
    pdata_secs: &mut FxHashMap<Vec<u8>, SectionId>,
    section_ids: &mut FxHashSet<SectionId>,
    text_sec_name: &[u8],
) -> SectionId {
    let pdata_name = pdata_section_name_for_text(text_sec_name);
    if let Some(&id) = pdata_secs.get(&pdata_name) {
        return id;
    }
    let id = obj.add_section(Vec::new(), pdata_name.clone(), ObjSectionKind::ReadOnlyData);
    section_ids.insert(id);
    pdata_secs.insert(pdata_name, id);
    id
}

#[allow(clippy::too_many_arguments)]
fn emit_win64_unwind(
    module: &PreparedModule<'_>,
    func_emit_order: &[usize],
    func_comdat_keys: &FxHashMap<ObjSymbolId, ComdatGroupKey>,
    chained_parent_targets: &FxHashSet<ObjSymbolId>,
    obj: &mut Object<'_>,
    sym_map: &FxHashMap<ObjSymbolId, SymbolId>,
    func_text_sections: &FxHashMap<ObjSymbolId, Vec<u8>>,
    comdat_groups: &mut BTreeMap<ComdatGroupKey, ComdatEntry>,
    section_ids: &mut FxHashSet<SectionId>,
) -> Result<(), ObjectError> {
    let has_any = module.functions.iter().any(|f| {
        matches!(f.unwind, Some(UnwindRecord::Win64Unwind { .. }))
            && (chained_parent_targets.contains(&f.symbol.id)
                || !is_frameless_win64_leaf(f.unwind.as_ref()))
    });
    if !has_any {
        return Ok(());
    }

    let mut pdata_secs: FxHashMap<Vec<u8>, SectionId> = FxHashMap::default();
    let mut shared_xdata: Option<(SectionId, SymbolId)> = None;
    let mut shared_xdata_dedup: FxHashMap<Vec<u8>, u64> = FxHashMap::default();
    let mut comdat_xdata: FxHashMap<ComdatGroupKey, (SectionId, SymbolId)> = FxHashMap::default();
    let addr32nb = coff::IMAGE_REL_AMD64_ADDR32NB;

    let mut get_xdata_sec = |obj: &mut Object<'_>,
                             comdat: Option<&ComdatGroupKey>,
                             comdat_groups: &mut BTreeMap<ComdatGroupKey, ComdatEntry>,
                             section_ids: &mut FxHashSet<SectionId>|
     -> (SectionId, SymbolId) {
        if let Some(group) = comdat {
            if let Some(&pair) = comdat_xdata.get(group) {
                return pair;
            }
            let sec = obj.add_section(
                Vec::new(),
                b".xdata".to_vec(),
                ObjSectionKind::ReadOnlyData,
            );
            section_ids.insert(sec);
            let sym = obj.section_symbol(sec);
            if let Some(entry) = comdat_groups.get_mut(group) {
                entry.sections.push(sec);
            }
            comdat_xdata.insert(group.clone(), (sec, sym));
            (sec, sym)
        } else {
            *shared_xdata.get_or_insert_with(|| {
                let sec = obj.add_section(
                    Vec::new(),
                    b".xdata".to_vec(),
                    ObjSectionKind::ReadOnlyData,
                );
                section_ids.insert(sec);
                let sym = obj.section_symbol(sec);
                (sec, sym)
            })
        }
    };

    let mut xdata_locs: FxHashMap<ObjSymbolId, (SymbolId, u64)> = FxHashMap::default();
    let mut func_lengths: FxHashMap<ObjSymbolId, u64> = FxHashMap::default();
    for f in module.functions.iter() {
        func_lengths.insert(f.symbol.id, f.bytes.len() as u64);
    }

    // Pass 1: emit non-chained `.xdata` UNWIND_INFO records (plus any MSVC SEH FuncInfo).
    // Frameless Win64 leaf functions omit `.pdata`/`.xdata` unless targeted by `chained_parent`.
    // Plain non-leaf `UNWIND_INFO` records (no handler, no SEH, not a chained_parent target)
    // are deduplicated into a single shared `.xdata` section.
    for &idx in func_emit_order {
        let func = &module.functions[idx];
        let Some(UnwindRecord::Win64Unwind {
            prolog_size,
            frame_reg,
            frame_offset,
            codes,
            handler,
            eh_handler,
            unwind_handler,
            seh_func_info,
            chained_parent: None,
        }) = func.unwind.as_ref()
        else {
            continue;
        };

        let is_cp = chained_parent_targets.contains(&func.symbol.id);
        if !is_cp && is_frameless_win64_leaf(func.unwind.as_ref()) {
            continue;
        }

        let effective_handler = if seh_func_info.is_some() {
            (*handler).or(module.personality)
        } else {
            *handler
        };

        let flags = if let Some(seh) = seh_func_info {
            if effective_handler.is_none() {
                return Err(ObjectError::EmitError(format!(
                    "Win64 MSVC SEH FuncInfo in {:?} has no handler or module.personality",
                    func.symbol.name
                )));
            }
            if *eh_handler || *unwind_handler {
                (if *eh_handler { UNW_FLAG_EHANDLER } else { 0 })
                    | (if *unwind_handler { UNW_FLAG_UHANDLER } else { 0 })
            } else {
                let mut derived = 0u8;
                if !seh.try_blocks.is_empty() {
                    derived |= UNW_FLAG_EHANDLER;
                }
                if !seh.unwind_map.is_empty() {
                    derived |= UNW_FLAG_UHANDLER;
                }
                if derived == 0 {
                    UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER
                } else {
                    derived
                }
            }
        } else if effective_handler.is_some() {
            let derived = (if *eh_handler { UNW_FLAG_EHANDLER } else { 0 })
                | (if *unwind_handler { UNW_FLAG_UHANDLER } else { 0 });
            if derived == 0 {
                return Err(ObjectError::EmitError(format!(
                    "Win64 handler in {:?} requires eh_handler and/or unwind_handler flag",
                    func.symbol.name
                )));
            }
            derived
        } else {
            0
        };

        let bytes = encode_win64_unwind_header(*prolog_size, *frame_reg, *frame_offset, flags, codes);

        if effective_handler.is_none() && seh_func_info.is_none() && !is_cp {
            let (xdata_sec, xdata_sym) = get_xdata_sec(obj, None, comdat_groups, section_ids);
            let xdata_off = if let Some(&existing_off) = shared_xdata_dedup.get(&bytes) {
                existing_off
            } else {
                let off = obj.append_section_data(xdata_sec, &bytes, 4);
                shared_xdata_dedup.insert(bytes, off);
                off
            };
            xdata_locs.insert(func.symbol.id, (xdata_sym, xdata_off));
            continue;
        }

        let comdat_key = func_comdat_keys.get(&func.symbol.id);
        let (xdata_sec, xdata_sym) = get_xdata_sec(obj, comdat_key, comdat_groups, section_ids);
        let func_sym = resolve_sym(sym_map, func.symbol.id)?;
        let func_info_off = if let Some(seh) = seh_func_info {
            Some(emit_msvc_seh_func_info(
                obj,
                xdata_sec,
                xdata_sym,
                func_sym,
                addr32nb,
                seh,
                sym_map,
            )?)
        } else {
            None
        };

        let xdata_off = obj.append_section_data(xdata_sec, &bytes, 4);
        xdata_locs.insert(func.symbol.id, (xdata_sym, xdata_off));

        if let Some(h_id) = effective_handler {
            let h_sym = resolve_sym(sym_map, h_id)?;
            let h_off = obj.append_section_data(xdata_sec, &0u32.to_le_bytes(), 4);
            add_coff_reloc(obj, xdata_sec, h_off, h_sym, addr32nb, 0)?;

            if let Some(fi_off) = func_info_off {
                let fi_ref_off = obj.append_section_data(xdata_sec, &0u32.to_le_bytes(), 4);
                add_coff_reloc(obj, xdata_sec, fi_ref_off, xdata_sym, addr32nb, fi_off as i64)?;
            }
        }
    }

    // Pass 2: emit chained `.xdata` UNWIND_INFO records (`UNW_FLAG_CHAININFO`).
    for &idx in func_emit_order {
        let func = &module.functions[idx];
        let Some(UnwindRecord::Win64Unwind {
            prolog_size,
            frame_reg,
            frame_offset,
            codes,
            chained_parent: Some(parent_id),
            ..
        }) = func.unwind.as_ref()
        else {
            continue;
        };

        let parent_sym = resolve_sym(sym_map, *parent_id)?;
        let parent_len = func_lengths.get(parent_id).copied().ok_or_else(|| {
            ObjectError::EmitError(format!(
                "missing Win64 chained_parent function length for {:?}",
                parent_id
            ))
        })?;
        let (parent_xdata_sym, parent_xdata_off) =
            xdata_locs.get(parent_id).copied().ok_or_else(|| {
                ObjectError::EmitError(format!(
                    "missing Win64 chained_parent .xdata offset for {:?}",
                    parent_id
                ))
            })?;

        let comdat_key = func_comdat_keys.get(&func.symbol.id);
        let (xdata_sec, xdata_sym) = get_xdata_sec(obj, comdat_key, comdat_groups, section_ids);
        let bytes = encode_win64_unwind_header(
            *prolog_size,
            *frame_reg,
            *frame_offset,
            UNW_FLAG_CHAININFO,
            codes,
        );
        let xdata_off = obj.append_section_data(xdata_sec, &bytes, 4);
        xdata_locs.insert(func.symbol.id, (xdata_sym, xdata_off));

        // Chained RUNTIME_FUNCTION (12 bytes): BeginAddress, EndAddress, UnwindInfoAddress.
        let chain_off = obj.append_section_data(xdata_sec, &[0u8; 12], 4);
        add_coff_reloc(obj, xdata_sec, chain_off, parent_sym, addr32nb, 0)?;
        add_coff_reloc(
            obj,
            xdata_sec,
            chain_off + 4,
            parent_sym,
            addr32nb,
            parent_len as i64,
        )?;
        add_coff_reloc(
            obj,
            xdata_sec,
            chain_off + 8,
            parent_xdata_sym,
            addr32nb,
            parent_xdata_off as i64,
        )?;
    }

    // Pass 3: emit 12-byte `.pdata` (or `.pdata$<suffix>`) `RUNTIME_FUNCTION` records
    // in the same leader-first emission order as `.text`.
    for &idx in func_emit_order {
        let func = &module.functions[idx];
        if !matches!(func.unwind, Some(UnwindRecord::Win64Unwind { .. })) {
            continue;
        }
        let Some(&(xdata_sym, xdata_off)) = xdata_locs.get(&func.symbol.id) else {
            continue;
        };
        let func_sym = resolve_sym(sym_map, func.symbol.id)?;
        let text_name = func_text_sections
            .get(&func.symbol.id)
            .map(Vec::as_slice)
            .unwrap_or(b".text");
        let pdata_sec = if let Some(group) = func_comdat_keys.get(&func.symbol.id) {
            let pdata_name = pdata_section_name_for_text(text_name);
            let sec = obj.add_section(Vec::new(), pdata_name, ObjSectionKind::ReadOnlyData);
            section_ids.insert(sec);
            obj.section_symbol(sec);
            if let Some(entry) = comdat_groups.get_mut(group) {
                entry.sections.push(sec);
            }
            sec
        } else {
            get_or_create_pdata_section(obj, &mut pdata_secs, section_ids, text_name)
        };
        let entry_off = obj.append_section_data(pdata_sec, &[0u8; 12], 4);
        add_coff_reloc(obj, pdata_sec, entry_off, func_sym, addr32nb, 0)?;
        add_coff_reloc(
            obj,
            pdata_sec,
            entry_off + 4,
            func_sym,
            addr32nb,
            func.bytes.len() as i64,
        )?;
        add_coff_reloc(
            obj,
            pdata_sec,
            entry_off + 8,
            xdata_sym,
            addr32nb,
            xdata_off as i64,
        )?;
    }

    Ok(())
}

fn encode_win64_unwind_header(
    prolog_size: u8,
    frame_reg: u8,
    frame_offset: u8,
    flags: u8,
    codes: &[Win64UnwindCode],
) -> Vec<u8> {
    // Microsoft x64 ABI requires UNWIND_CODE entries sorted in descending prolog_offset order.
    let mut indexed: Vec<(usize, &Win64UnwindCode)> = codes.iter().enumerate().collect();
    indexed.sort_by_key(|(idx, c)| (Reverse(c.prolog_offset()), *idx));

    let mut slots: Vec<u16> = Vec::new();
    for (_, code) in indexed {
        match *code {
            Win64UnwindCode::PushNonVol { prolog_offset, reg } => {
                slots.push(pack_uwop(prolog_offset, UWOP_PUSH_NONVOL, reg));
            }
            Win64UnwindCode::AllocSmall {
                prolog_offset,
                size,
            } => {
                let info = ((size / 8) - 1) as u8;
                slots.push(pack_uwop(prolog_offset, UWOP_ALLOC_SMALL, info));
            }
            Win64UnwindCode::AllocLarge {
                prolog_offset,
                size,
            } => {
                if size <= 512 * 1024 - 8 {
                    slots.push(pack_uwop(prolog_offset, UWOP_ALLOC_LARGE, 0));
                    slots.push((size / 8) as u16);
                } else {
                    slots.push(pack_uwop(prolog_offset, UWOP_ALLOC_LARGE, 1));
                    slots.push((size & 0xffff) as u16);
                    slots.push((size >> 16) as u16);
                }
            }
            Win64UnwindCode::SetFpReg { prolog_offset } => {
                slots.push(pack_uwop(prolog_offset, UWOP_SET_FPREG, 0));
            }
            Win64UnwindCode::SaveNonVol {
                prolog_offset,
                reg,
                stack_offset,
            } => {
                slots.push(pack_uwop(prolog_offset, UWOP_SAVE_NONVOL, reg));
                slots.push((stack_offset / 8) as u16);
            }
            Win64UnwindCode::SaveNonVolFar {
                prolog_offset,
                reg,
                stack_offset,
            } => {
                slots.push(pack_uwop(prolog_offset, UWOP_SAVE_NONVOL_FAR, reg));
                slots.push((stack_offset & 0xffff) as u16);
                slots.push((stack_offset >> 16) as u16);
            }
            Win64UnwindCode::SaveXmm128 {
                prolog_offset,
                reg,
                stack_offset,
            } => {
                slots.push(pack_uwop(prolog_offset, UWOP_SAVE_XMM128, reg));
                slots.push((stack_offset / 16) as u16);
            }
            Win64UnwindCode::SaveXmm128Far {
                prolog_offset,
                reg,
                stack_offset,
            } => {
                slots.push(pack_uwop(prolog_offset, UWOP_SAVE_XMM128_FAR, reg));
                slots.push((stack_offset & 0xffff) as u16);
                slots.push((stack_offset >> 16) as u16);
            }
            Win64UnwindCode::PushMachFrame {
                prolog_offset,
                error_code,
            } => {
                slots.push(pack_uwop(
                    prolog_offset,
                    UWOP_PUSH_MACHFRAME,
                    u8::from(error_code),
                ));
            }
        }
    }

    let count_of_codes = slots.len() as u8;
    let mut out = Vec::with_capacity(4 + slots.len() * 2 + 2);
    out.push(1 | ((flags & 0x1f) << 3)); // Version = 1 | Flags
    out.push(prolog_size);
    out.push(count_of_codes);
    out.push((frame_reg & 0x0f) | ((frame_offset & 0x0f) << 4));
    for slot in &slots {
        out.extend_from_slice(&slot.to_le_bytes());
    }
    if !slots.len().is_multiple_of(2) {
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out
}

fn pack_uwop(prolog_offset: u8, op: u8, info: u8) -> u16 {
    u16::from(prolog_offset) | (u16::from((op & 0x0f) | ((info & 0x0f) << 4)) << 8)
}

#[allow(clippy::too_many_arguments)]
fn emit_win_arm64_unwind(
    module: &PreparedModule<'_>,
    func_emit_order: &[usize],
    func_comdat_keys: &FxHashMap<ObjSymbolId, ComdatGroupKey>,
    obj: &mut Object<'_>,
    sym_map: &FxHashMap<ObjSymbolId, SymbolId>,
    func_text_sections: &FxHashMap<ObjSymbolId, Vec<u8>>,
    comdat_groups: &mut BTreeMap<ComdatGroupKey, ComdatEntry>,
    section_ids: &mut FxHashSet<SectionId>,
) -> Result<(), ObjectError> {
    let has_any = module
        .functions
        .iter()
        .any(|f| matches!(f.unwind, Some(UnwindRecord::WinArm64Unwind { .. })));
    if !has_any {
        return Ok(());
    }

    let mut pdata_secs: FxHashMap<Vec<u8>, SectionId> = FxHashMap::default();
    let mut xdata_sec_and_sym: Option<(SectionId, SymbolId)> = None;
    let mut shared_xdata_dedup: FxHashMap<Vec<u8>, u64> = FxHashMap::default();
    let mut comdat_xdata: FxHashMap<ComdatGroupKey, (SectionId, SymbolId)> = FxHashMap::default();
    let addr32nb = coff::IMAGE_REL_ARM64_ADDR32NB;

    for &idx in func_emit_order {
        let func = &module.functions[idx];
        let Some(UnwindRecord::WinArm64Unwind {
            packed_or_xdata,
            handler,
            seh_func_info,
        }) = func.unwind.as_ref()
        else {
            continue;
        };

        let comdat_key = func_comdat_keys.get(&func.symbol.id);
        let text_name = func_text_sections
            .get(&func.symbol.id)
            .map(Vec::as_slice)
            .unwrap_or(b".text");
        let pdata_sec = if let Some(group) = comdat_key {
            let pdata_name = pdata_section_name_for_text(text_name);
            let sec = obj.add_section(Vec::new(), pdata_name, ObjSectionKind::ReadOnlyData);
            section_ids.insert(sec);
            obj.section_symbol(sec);
            if let Some(entry) = comdat_groups.get_mut(group) {
                entry.sections.push(sec);
            }
            sec
        } else {
            get_or_create_pdata_section(obj, &mut pdata_secs, section_ids, text_name)
        };

        let effective_handler = if seh_func_info.is_some() {
            (*handler).or(module.personality)
        } else {
            *handler
        };
        let func_sym = resolve_sym(sym_map, func.symbol.id)?;

        match packed_or_xdata {
            WinArm64UnwindData::Packed(word) if effective_handler.is_none() && seh_func_info.is_none() => {
                // 8-byte packed ARM64 `.pdata` record: [BeginAddress RVA, packed_word].
                let mut entry = [0u8; 8];
                entry[4..8].copy_from_slice(&word.to_le_bytes());
                let entry_off = obj.append_section_data(pdata_sec, &entry, 4);
                add_coff_reloc(obj, pdata_sec, entry_off, func_sym, addr32nb, 0)?;
            }
            _ => {
                let is_plain = effective_handler.is_none() && seh_func_info.is_none();
                let (xdata_sec, xdata_sym) = if !is_plain {
                    if let Some(group) = comdat_key {
                        if let Some(&pair) = comdat_xdata.get(group) {
                            pair
                        } else {
                            let sec = obj.add_section(
                                Vec::new(),
                                b".xdata".to_vec(),
                                ObjSectionKind::ReadOnlyData,
                            );
                            section_ids.insert(sec);
                            let sym = obj.section_symbol(sec);
                            if let Some(entry) = comdat_groups.get_mut(group) {
                                entry.sections.push(sec);
                            }
                            comdat_xdata.insert(group.clone(), (sec, sym));
                            (sec, sym)
                        }
                    } else {
                        *xdata_sec_and_sym.get_or_insert_with(|| {
                            let sec = obj.add_section(
                                Vec::new(),
                                b".xdata".to_vec(),
                                ObjSectionKind::ReadOnlyData,
                            );
                            section_ids.insert(sec);
                            let sym = obj.section_symbol(sec);
                            (sec, sym)
                        })
                    }
                } else {
                    *xdata_sec_and_sym.get_or_insert_with(|| {
                        let sec = obj.add_section(
                            Vec::new(),
                            b".xdata".to_vec(),
                            ObjSectionKind::ReadOnlyData,
                        );
                        section_ids.insert(sec);
                        let sym = obj.section_symbol(sec);
                        (sec, sym)
                    })
                };

                let func_info_off = if let Some(seh) = seh_func_info {
                    Some(emit_msvc_seh_func_info(
                        obj,
                        xdata_sec,
                        xdata_sym,
                        func_sym,
                        addr32nb,
                        seh,
                        sym_map,
                    )?)
                } else {
                    None
                };

                let (epilog_in_header, epilog_scopes, raw_codes) = match packed_or_xdata {
                    WinArm64UnwindData::Extended {
                        epilog_in_header,
                        epilog_scopes,
                        unwind_codes,
                    } => (*epilog_in_header, epilog_scopes.as_slice(), unwind_codes.as_slice()),
                    WinArm64UnwindData::Packed(_) => (true, &[][..], &[ARM64_UNWIND_END][..]),
                };

                let mut padded_codes = raw_codes.to_vec();
                if padded_codes.is_empty() {
                    padded_codes.push(ARM64_UNWIND_END);
                }
                while !padded_codes.len().is_multiple_of(4) {
                    padded_codes.push(ARM64_UNWIND_END);
                }
                let code_words = u32::try_from(padded_codes.len() / 4).map_err(|_| {
                    ObjectError::EmitError("WinArm64 unwind code_words overflow".into())
                })?;
                if code_words > 0xff {
                    return Err(ObjectError::EmitError(format!(
                        "WinArm64 unwind code_words {code_words} exceeds 8-bit maximum 255"
                    )));
                }
                if !func.bytes.len().is_multiple_of(4) || func.bytes.len() > 0x3_ffff * 4 {
                    return Err(ObjectError::EmitError(format!(
                        "WinArm64 function length {} violates 4-byte alignment or 18-bit word limit",
                        func.bytes.len()
                    )));
                }
                let func_words = (func.bytes.len() / 4) as u32;
                let x_bit = u32::from(effective_handler.is_some());
                let e_bit = u32::from(epilog_in_header);
                let epilog_count_or_idx = if epilog_in_header {
                    epilog_scopes.first().map(|s| u32::from(s.start_index)).unwrap_or(0)
                } else {
                    u32::try_from(epilog_scopes.len()).map_err(|_| {
                        ObjectError::EmitError("WinArm64 epilog_scopes count overflow".into())
                    })?
                };
                if epilog_count_or_idx > 0xffff {
                    return Err(ObjectError::EmitError(format!(
                        "WinArm64 epilog count/index {epilog_count_or_idx} exceeds 16-bit maximum 65535"
                    )));
                }

                let mut record = Vec::new();
                if epilog_count_or_idx <= 31 && code_words <= 31 {
                    let hdr = (func_words & 0x3_ffff)
                        | (x_bit << 20)
                        | (e_bit << 21)
                        | ((epilog_count_or_idx & 0x1f) << 22)
                        | ((code_words & 0x1f) << 27);
                    record.extend_from_slice(&hdr.to_le_bytes());
                } else {
                    let hdr = (func_words & 0x3_ffff) | (x_bit << 20) | (e_bit << 21);
                    let ext_hdr = (epilog_count_or_idx & 0xffff) | ((code_words & 0xff) << 16);
                    record.extend_from_slice(&hdr.to_le_bytes());
                    record.extend_from_slice(&ext_hdr.to_le_bytes());
                }

                if !epilog_in_header {
                    for scope in epilog_scopes {
                        let w = ((scope.start_offset / 4) & 0x3_ffff)
                            | ((u32::from(scope.start_index) & 0x3ff) << 22);
                        record.extend_from_slice(&w.to_le_bytes());
                    }
                }
                record.extend_from_slice(&padded_codes);

                let xdata_off = if is_plain {
                    if let Some(&existing_off) = shared_xdata_dedup.get(&record) {
                        existing_off
                    } else {
                        let off = obj.append_section_data(xdata_sec, &record, 4);
                        shared_xdata_dedup.insert(record, off);
                        off
                    }
                } else {
                    obj.append_section_data(xdata_sec, &record, 4)
                };

                if let Some(h_id) = effective_handler {
                    let h_sym = resolve_sym(sym_map, h_id)?;
                    let h_off = obj.append_section_data(xdata_sec, &0u32.to_le_bytes(), 4);
                    add_coff_reloc(obj, xdata_sec, h_off, h_sym, addr32nb, 0)?;

                    if let Some(fi_off) = func_info_off {
                        let fi_ref_off = obj.append_section_data(xdata_sec, &0u32.to_le_bytes(), 4);
                        add_coff_reloc(
                            obj,
                            xdata_sec,
                            fi_ref_off,
                            xdata_sym,
                            addr32nb,
                            fi_off as i64,
                        )?;
                    }
                }

                // 8-byte `.pdata` record pointing to `.xdata`.
                let entry_off = obj.append_section_data(pdata_sec, &[0u8; 8], 4);
                add_coff_reloc(obj, pdata_sec, entry_off, func_sym, addr32nb, 0)?;
                add_coff_reloc(
                    obj,
                    pdata_sec,
                    entry_off + 4,
                    xdata_sym,
                    addr32nb,
                    xdata_off as i64,
                )?;
            }
        }
    }

    Ok(())
}

/// Emits an MSVC `__CxxFrameHandler3` `FuncInfo` table and its sub-tables
/// (`UnwindMapEntry`, `TryBlockMapEntry`, `HandlerType`, `IPtoStateMapEntry`)
/// into `.xdata`, returning the `.xdata` offset of the 40-byte `FuncInfo` header.
fn emit_msvc_seh_func_info(
    obj: &mut Object<'_>,
    xdata_sec: SectionId,
    xdata_sym: SymbolId,
    func_sym: SymbolId,
    addr32nb: u16,
    seh: &MsvcSehFuncInfo,
    sym_map: &FxHashMap<ObjSymbolId, SymbolId>,
) -> Result<u64, ObjectError> {
    // 1. Emit UnwindMapEntry array (8 bytes each).
    let unwind_map_off = if !seh.unwind_map.is_empty() {
        let mut first_off = None;
        for entry in &seh.unwind_map {
            let mut raw = [0u8; 8];
            raw[0..4].copy_from_slice(&entry.to_state.to_le_bytes());
            let off = obj.append_section_data(xdata_sec, &raw, 4);
            if first_off.is_none() {
                first_off = Some(off);
            }
            if let Some(action_id) = entry.action {
                let action_sym = resolve_sym(sym_map, action_id)?;
                add_coff_reloc(obj, xdata_sec, off + 4, action_sym, addr32nb, 0)?;
            }
        }
        first_off
    } else {
        None
    };

    // 2. Emit HandlerType arrays for each TryBlock (20 bytes each).
    let mut handler_array_offs: Vec<Option<u64>> = Vec::with_capacity(seh.try_blocks.len());
    for tb in &seh.try_blocks {
        if tb.handlers.is_empty() {
            handler_array_offs.push(None);
            continue;
        }
        let mut first_off = None;
        for h in &tb.handlers {
            let mut raw = [0u8; 20];
            raw[0..4].copy_from_slice(&h.adjectives.to_le_bytes());
            // 4..8: dispType (reloc if type_desc is Some)
            raw[8..12].copy_from_slice(&h.catch_obj_disp.to_le_bytes());
            // 12..16: dispOfHandler (reloc to catch_handler)
            raw[16..20].copy_from_slice(&h.disp_frame.to_le_bytes());
            let off = obj.append_section_data(xdata_sec, &raw, 4);
            if first_off.is_none() {
                first_off = Some(off);
            }
            if let Some(td_id) = h.type_desc {
                let td_sym = resolve_sym(sym_map, td_id)?;
                add_coff_reloc(obj, xdata_sec, off + 4, td_sym, addr32nb, 0)?;
            }
            let handler_sym = resolve_sym(sym_map, h.catch_handler)?;
            add_coff_reloc(obj, xdata_sec, off + 12, handler_sym, addr32nb, 0)?;
        }
        handler_array_offs.push(first_off);
    }

    // 3. Emit TryBlockMapEntry array (20 bytes each).
    let try_block_map_off = if !seh.try_blocks.is_empty() {
        let mut first_off = None;
        for (tb, &h_off) in seh.try_blocks.iter().zip(handler_array_offs.iter()) {
            let mut raw = [0u8; 20];
            raw[0..4].copy_from_slice(&tb.try_low.to_le_bytes());
            raw[4..8].copy_from_slice(&tb.try_high.to_le_bytes());
            raw[8..12].copy_from_slice(&tb.catch_high.to_le_bytes());
            raw[12..16].copy_from_slice(&(tb.handlers.len() as i32).to_le_bytes());
            let off = obj.append_section_data(xdata_sec, &raw, 4);
            if first_off.is_none() {
                first_off = Some(off);
            }
            if let Some(array_off) = h_off {
                add_coff_reloc(obj, xdata_sec, off + 16, xdata_sym, addr32nb, array_off as i64)?;
            }
        }
        first_off
    } else {
        None
    };

    // 4. Emit IPtoStateMapEntry array (8 bytes each).
    let ip_to_state_off = if !seh.ip_to_state.is_empty() {
        let mut first_off = None;
        for entry in &seh.ip_to_state {
            let mut raw = [0u8; 8];
            raw[4..8].copy_from_slice(&entry.state.to_le_bytes());
            let off = obj.append_section_data(xdata_sec, &raw, 4);
            if first_off.is_none() {
                first_off = Some(off);
            }
            add_coff_reloc(
                obj,
                xdata_sec,
                off,
                func_sym,
                addr32nb,
                i64::from(entry.ip_offset),
            )?;
        }
        first_off
    } else {
        None
    };

    // 5. Emit 40-byte FuncInfo header.
    let mut fi = [0u8; 40];
    fi[0..4].copy_from_slice(&seh.magic_number.to_le_bytes());
    fi[4..8].copy_from_slice(&seh.max_state.to_le_bytes());
    // 8..12: dispUnwindMap
    fi[12..16].copy_from_slice(&(seh.try_blocks.len() as u32).to_le_bytes());
    // 16..20: dispTryBlockMap
    fi[20..24].copy_from_slice(&(seh.ip_to_state.len() as u32).to_le_bytes());
    // 24..28: dispIPtoStateMap
    fi[28..32].copy_from_slice(&seh.disp_unwind_help.to_le_bytes());
    // 32..36: dispESTypeList = 0
    fi[36..40].copy_from_slice(&seh.eh_flags.to_le_bytes());

    let fi_off = obj.append_section_data(xdata_sec, &fi, 4);
    if let Some(um_off) = unwind_map_off {
        add_coff_reloc(obj, xdata_sec, fi_off + 8, xdata_sym, addr32nb, um_off as i64)?;
    }
    if let Some(tb_off) = try_block_map_off {
        add_coff_reloc(obj, xdata_sec, fi_off + 16, xdata_sym, addr32nb, tb_off as i64)?;
    }
    if let Some(ip_off) = ip_to_state_off {
        add_coff_reloc(obj, xdata_sec, fi_off + 24, xdata_sym, addr32nb, ip_off as i64)?;
    }

    Ok(fi_off)
}

fn emit_coff_codeview(
    arch: Arch,
    debug_info: &crate::model::DebugInfo,
    module: &PreparedModule<'_>,
    obj: &mut Object<'_>,
    sym_map: &FxHashMap<ObjSymbolId, SymbolId>,
    section_ids: &mut FxHashSet<SectionId>,
) -> Result<(), ObjectError> {
    let cv = build_codeview(arch, debug_info, &module.functions)?;

    let debug_t = obj.add_section(Vec::new(), b".debug$T".to_vec(), ObjSectionKind::Debug);
    section_ids.insert(debug_t);
    obj.append_section_data(debug_t, &cv.debug_t, 4);

    let debug_s = obj.add_section(Vec::new(), b".debug$S".to_vec(), ObjSectionKind::Debug);
    section_ids.insert(debug_s);
    obj.append_section_data(debug_s, &cv.debug_s, 4);

    let (secrel_typ, section_typ) = match arch {
        Arch::X86_64 => (coff::IMAGE_REL_AMD64_SECREL, coff::IMAGE_REL_AMD64_SECTION),
        Arch::AArch64 => (coff::IMAGE_REL_ARM64_SECREL, coff::IMAGE_REL_ARM64_SECTION),
    };

    for r in cv.debug_s_relocs {
        let target_sym = resolve_sym(sym_map, r.symbol)?;
        let (typ, addend) = match r.kind {
            CvRelocKind::SecRel => (secrel_typ, r.addend),
            CvRelocKind::Section => (section_typ, 0),
        };
        add_coff_reloc(obj, debug_s, u64::from(r.offset), target_sym, typ, addend)?;
    }

    Ok(())
}

fn emit_coff_dwarf(
    arch: Arch,
    debug_info: &crate::model::DebugInfo,
    module: &PreparedModule<'_>,
    obj: &mut Object<'_>,
    sym_map: &FxHashMap<ObjSymbolId, SymbolId>,
    section_ids: &mut FxHashSet<SectionId>,
) -> Result<(), ObjectError> {
    let built_dwarf = build_dwarf(arch, ObjectFormat::Coff, debug_info, &module.functions, None);
    let mut dwarf_sec_syms: FxHashMap<DwarfSectionKind, SymbolId> = FxHashMap::default();
    let mut dwarf_sec_ids: Vec<SectionId> = Vec::with_capacity(built_dwarf.sections.len());

    for dsec in &built_dwarf.sections {
        let sec_id = obj.add_section(
            Vec::new(),
            dsec.kind.elf_coff_name().to_vec(),
            ObjSectionKind::Debug,
        );
        section_ids.insert(sec_id);
        obj.append_section_data(sec_id, &dsec.bytes, 1);
        let sec_sym = obj.section_symbol(sec_id);
        dwarf_sec_syms.insert(dsec.kind, sec_sym);
        dwarf_sec_ids.push(sec_id);
    }

    let (addr64_typ, secrel_typ) = match arch {
        Arch::X86_64 => (coff::IMAGE_REL_AMD64_ADDR64, coff::IMAGE_REL_AMD64_SECREL),
        Arch::AArch64 => (coff::IMAGE_REL_ARM64_ADDR64, coff::IMAGE_REL_ARM64_SECREL),
    };

    for (dsec, sec_id) in built_dwarf.sections.into_iter().zip(dwarf_sec_ids) {
        for r in dsec.relocs {
            match r.target {
                DwarfRelocTarget::CodeAddress { symbol, addend } => {
                    let target_sym = resolve_sym(sym_map, symbol)?;
                    add_coff_reloc(obj, sec_id, u64::from(r.offset), target_sym, addr64_typ, addend)?;
                }
                DwarfRelocTarget::DebugOffset { section, offset } => {
                    let target_sym = *dwarf_sec_syms.get(&section).ok_or_else(|| {
                        ObjectError::EmitError(format!(
                            "missing COFF DWARF section symbol for {section:?}"
                        ))
                    })?;
                    add_coff_reloc(
                        obj,
                        sec_id,
                        u64::from(r.offset),
                        target_sym,
                        secrel_typ,
                        i64::from(offset),
                    )?;
                }
            }
        }
    }

    Ok(())
}

fn add_coff_symbol(
    obj: &mut Object<'_>,
    decl: &SymbolDecl,
    is_extern: bool,
    in_comdat: bool,
) -> SymbolId {
    let kind = match decl.kind {
        SymbolKind::Function => ObjSymbolKind::Text,
        SymbolKind::Data => ObjSymbolKind::Data,
        SymbolKind::Tls => ObjSymbolKind::Tls,
    };
    let scope = if is_extern {
        SymbolScope::Dynamic
    } else if decl.linkage == Linkage::Local {
        SymbolScope::Compilation
    } else {
        SymbolScope::Dynamic
    };
    // In PE/COFF, COMDAT `SELECT_ANY` deduplicates weak/inline definitions using a
    // non-weak section symbol; non-COMDAT weak declarations use `IMAGE_SYM_CLASS_WEAK_EXTERNAL`.
    let weak = if in_comdat {
        false
    } else {
        matches!(decl.linkage, Linkage::Weak | Linkage::ExternalWeak) || decl.weak_import
    };
    obj.add_symbol(Symbol {
        name: decl.linker_name(ObjectFormat::Coff).into_bytes(),
        value: 0,
        size: 0,
        kind,
        scope,
        weak,
        section: SymbolSection::Undefined,
        flags: SymbolFlags::None,
    })
}

fn get_or_create_coff_section(
    obj: &mut Object<'_>,
    map: &mut FxHashMap<Vec<u8>, SectionId>,
    section_ids: &mut FxHashSet<SectionId>,
    name: &[u8],
    kind: ObjSectionKind,
) -> SectionId {
    if let Some(&id) = map.get(name) {
        return id;
    }
    let id = obj.add_section(Vec::new(), name.to_vec(), kind);
    section_ids.insert(id);
    // Ensure COFF has explicit characteristics for any custom section kind.
    if obj.section_flags(obj.section(id)) == SectionFlags::None {
        obj.section_mut(id).flags = SectionFlags::Coff {
            characteristics: coff::IMAGE_SCN_CNT_INITIALIZED_DATA
                | coff::IMAGE_SCN_MEM_READ
                | coff::IMAGE_SCN_MEM_WRITE,
        };
    }
    map.insert(name.to_vec(), id);
    id
}

fn coff_data_section_base(section: &SectionKind) -> (&'static str, ObjSectionKind) {
    match section {
        SectionKind::Rodata
        | SectionKind::RodataCString
        | SectionKind::Literal4
        | SectionKind::Literal8
        | SectionKind::Literal16
        | SectionKind::DataRelRo => (".rdata", ObjSectionKind::ReadOnlyData),
        SectionKind::Bss => (".bss", ObjSectionKind::UninitializedData),
        SectionKind::TlsData | SectionKind::TlsBss => (".tls$", ObjSectionKind::Tls),
        _ => (".data", ObjSectionKind::Data),
    }
}

fn add_coff_reloc(
    obj: &mut Object<'_>,
    sec_id: SectionId,
    offset: u64,
    symbol: SymbolId,
    typ: u16,
    addend: i64,
) -> Result<(), ObjectError> {
    obj.add_relocation(
        sec_id,
        ObjReloc {
            offset,
            symbol,
            addend,
            flags: RelocationFlags::Coff { typ },
        },
    )
    .map_err(|e| ObjectError::EmitError(e.to_string()))
}

fn resolve_sym(
    map: &FxHashMap<ObjSymbolId, SymbolId>,
    id: ObjSymbolId,
) -> Result<SymbolId, ObjectError> {
    map.get(&id).copied().ok_or_else(|| {
        ObjectError::UnresolvedSymbol {
            symbol: id,
            context: "COFF relocation emission".into(),
        }
    })
}

fn map_coff_reloc(
    owner: ObjSymbolId,
    arch: Arch,
    kind: RelocKind,
    addend: i64,
) -> Result<(u16, i64), ObjectError> {
    let sub_bias = |bias: i64| -> Result<i64, ObjectError> {
        addend.checked_sub(bias).ok_or_else(|| {
            ObjectError::InvalidRelocationAddend {
                symbol: owner,
                kind,
                addend,
                reason: format!("addend underflows when subtracting COFF PC-relative bias {bias}"),
            }
        })
    };

    // Note: `object::write::coff_adjust_addend` adds +4 for REL32, +5..+9 for REL32_1..5,
    // and 0 for ADDR64/ADDR32/ADDR32NB/SECREL/SECTION/ARM64 branch/page relocs.
    let pair = match (arch, kind) {
        (Arch::X86_64, RelocKind::Abs64 | RelocKind::CoffAddr64) => {
            (coff::IMAGE_REL_AMD64_ADDR64, addend)
        }
        (Arch::X86_64, RelocKind::Abs32) => (coff::IMAGE_REL_AMD64_ADDR32, addend),
        (Arch::X86_64, RelocKind::CoffAddr32Nb) => (coff::IMAGE_REL_AMD64_ADDR32NB, addend),
        (Arch::X86_64, RelocKind::CoffSecRel) => (coff::IMAGE_REL_AMD64_SECREL, addend),
        (Arch::X86_64, RelocKind::CoffSection) => (coff::IMAGE_REL_AMD64_SECTION, 0),
        (Arch::X86_64, RelocKind::PcRel32) => (coff::IMAGE_REL_AMD64_REL32, addend),
        (Arch::X86_64, RelocKind::CallRel32 | RelocKind::CoffRel32) => {
            (coff::IMAGE_REL_AMD64_REL32, sub_bias(4)?)
        }
        (Arch::X86_64, RelocKind::PcRel32Off1 | RelocKind::CoffRel32Off1) => {
            (coff::IMAGE_REL_AMD64_REL32_1, sub_bias(5)?)
        }
        (Arch::X86_64, RelocKind::PcRel32Off2 | RelocKind::CoffRel32Off2) => {
            (coff::IMAGE_REL_AMD64_REL32_2, sub_bias(6)?)
        }
        (Arch::X86_64, RelocKind::PcRel32Off3 | RelocKind::CoffRel32Off3) => {
            (coff::IMAGE_REL_AMD64_REL32_3, sub_bias(7)?)
        }
        (Arch::X86_64, RelocKind::PcRel32Off4 | RelocKind::CoffRel32Off4) => {
            (coff::IMAGE_REL_AMD64_REL32_4, sub_bias(8)?)
        }
        (Arch::X86_64, RelocKind::PcRel32Off5 | RelocKind::CoffRel32Off5) => {
            (coff::IMAGE_REL_AMD64_REL32_5, sub_bias(9)?)
        }

        (Arch::AArch64, RelocKind::Abs64 | RelocKind::CoffAddr64) => {
            (coff::IMAGE_REL_ARM64_ADDR64, addend)
        }
        (Arch::AArch64, RelocKind::Abs32) => (coff::IMAGE_REL_ARM64_ADDR32, addend),
        (Arch::AArch64, RelocKind::CoffAddr32Nb) => (coff::IMAGE_REL_ARM64_ADDR32NB, addend),
        (Arch::AArch64, RelocKind::CoffSecRel) => (coff::IMAGE_REL_ARM64_SECREL, addend),
        (Arch::AArch64, RelocKind::CoffSection) => (coff::IMAGE_REL_ARM64_SECTION, 0),
        (Arch::AArch64, RelocKind::PcRel32) => (coff::IMAGE_REL_ARM64_REL32, addend),
        (Arch::AArch64, RelocKind::CoffRel32) => (coff::IMAGE_REL_ARM64_REL32, sub_bias(4)?),
        (
            Arch::AArch64,
            RelocKind::Arm64Branch26 | RelocKind::Arm64Call26 | RelocKind::CoffArm64Branch26,
        ) => (coff::IMAGE_REL_ARM64_BRANCH26, 0),
        (Arch::AArch64, RelocKind::Arm64Page21 | RelocKind::CoffArm64PageBaseRel21) => {
            (coff::IMAGE_REL_ARM64_PAGEBASE_REL21, 0)
        }
        (Arch::AArch64, RelocKind::Arm64PageOff12 | RelocKind::CoffArm64PageOffset12A) => {
            (coff::IMAGE_REL_ARM64_PAGEOFFSET_12A, 0)
        }
        (
            Arch::AArch64,
            RelocKind::Arm64PageOff12LdSt1
            | RelocKind::Arm64PageOff12LdSt2
            | RelocKind::Arm64PageOff12LdSt4
            | RelocKind::Arm64PageOff12LdSt8
            | RelocKind::Arm64PageOff12LdSt16
            | RelocKind::CoffArm64PageOffset12L,
        ) => (coff::IMAGE_REL_ARM64_PAGEOFFSET_12L, 0),

        _ => {
            return Err(ObjectError::EmitError(format!(
                "unsupported COFF relocation {kind:?} on {arch}"
            )));
        }
    };
    Ok(pair)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        DataObject, MsvcHandlerType, MsvcTryBlockMapEntry, MsvcUnwindMapEntry, Visibility,
    };

    fn test_sym(id: u32, name: &str, linkage: Linkage, kind: SymbolKind) -> SymbolDecl {
        SymbolDecl {
            id: ObjSymbolId(id),
            name: name.to_owned(),
            linkage,
            visibility: Visibility::Default,
            kind,
            weak_import: false,
            verbatim_name: false,
        }
    }

    fn non_leaf_unwind(seh: Option<MsvcSehFuncInfo>) -> UnwindRecord {
        UnwindRecord::Win64Unwind {
            prolog_size: 4,
            frame_reg: 0,
            frame_offset: 0,
            codes: vec![Win64UnwindCode::AllocSmall {
                prolog_offset: 4,
                size: 32,
            }],
            handler: seh.as_ref().map(|_| ObjSymbolId(900)),
            eh_handler: seh.is_some(),
            unwind_handler: seh.is_some(),
            seh_func_info: seh,
            chained_parent: None,
        }
    }

    #[test]
    fn plan_coff_comdats_enforces_priority_budget_and_atomic_seh_groups() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let make_fn = |id, name, linkage, len, comdat: Option<&str>, unwind| DefinedFunction {
            symbol: test_sym(id, name, linkage, SymbolKind::Function),
            bytes: vec![0xc3; len],
            align: 16,
            relocs: Vec::new(),
            unwind,
            cold: false,
            address_significant: false,
            comdat: comdat.map(str::to_owned),
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        };

        let seh = MsvcSehFuncInfo {
            magic_number: crate::model::MSVC_EH_MAGIC_NUMBER,
            max_state: 1,
            unwind_map: vec![MsvcUnwindMapEntry {
                to_state: -1,
                action: Some(ObjSymbolId(1)),
            }],
            try_blocks: vec![MsvcTryBlockMapEntry {
                try_low: 0,
                try_high: 0,
                catch_high: 0,
                handlers: vec![MsvcHandlerType {
                    adjectives: 0,
                    type_desc: None,
                    catch_obj_disp: 0,
                    catch_handler: ObjSymbolId(2),
                    disp_frame: 0,
                }],
            }],
            ip_to_state: Vec::new(),
            disp_unwind_help: 0,
            eh_flags: 1,
        };

        // Alphabetical order places `?catch$`/`?dtor$` BEFORE `_RNv_parent`.
        let module = PreparedModule {
            functions: std::borrow::Cow::Owned(vec![
                make_fn(1, "?dtor$0@0@_RNv_parent", Linkage::Local, 8, None, Some(non_leaf_unwind(None))),
                make_fn(2, "?catch$1@0@_RNv_parent", Linkage::Local, 8, None, Some(non_leaf_unwind(None))),
                make_fn(3, "_RNv_parent", Linkage::Global, 128, None, Some(non_leaf_unwind(Some(seh)))),
                make_fn(4, "small_leaf", Linkage::Global, 4, None, Some(UnwindRecord::Win64Unwind {
                    prolog_size: 0,
                    frame_reg: 0,
                    frame_offset: 0,
                    codes: Vec::new(),
                    handler: None,
                    eh_handler: false,
                    unwind_handler: false,
                    seh_func_info: None,
                    chained_parent: None,
                })),
                make_fn(5, "weak_fn", Linkage::Weak, 8, Some("weak_fn"), Some(non_leaf_unwind(None))),
            ]),
            function_aliases: std::borrow::Cow::Borrowed(&[]),
            data: std::borrow::Cow::Owned(vec![
                DataObject {
                    symbol: test_sym(10, "big_ro", Linkage::Global, SymbolKind::Data),
                    section: SectionKind::Rodata,
                    bytes: vec![1u8; 256],
                    zero_fill_len: 0,
                    align: 1,
                    relocs: Vec::new(),
                    address_significant: false,
                    comdat: None,
                    section_override: None,
                },
                DataObject {
                    symbol: test_sym(11, "tiny_ro", Linkage::Global, SymbolKind::Data),
                    section: SectionKind::Rodata,
                    bytes: vec![2u8; 4],
                    zero_fill_len: 0,
                    align: 1,
                    relocs: Vec::new(),
                    address_significant: false,
                    comdat: None,
                    section_override: None,
                },
            ]),
            data_aliases: std::borrow::Cow::Borrowed(&[]),
            extern_symbols: std::borrow::Cow::Owned(vec![test_sym(900, "__CxxFrameHandler3", Linkage::External, SymbolKind::Function)]),
            debug_info: None,
            personality: None,
            retained_symbols: &[],
            embedded_wzir: None,
        };

        let opts = ObjectOptions {
            emit_per_symbol_comdats: true,
            ..ObjectOptions::default()
        };

        // Fixed reserved = 12 + 64 = 76; Priority 1 (`weak_fn`: .text + .pdata, plain .xdata shared) = 2.
        // SEH parent group cost = 3 text + 3 pdata + 1 xdata = 7. `small_leaf` cost = 1 (no .pdata).
        // Cap = 86 (budget 8): Priority 2 takes SEH (7) + `small_leaf` (1); Priority 3 data spills.
        let plan86 = plan_coff_comdats(&target, &module, &opts, 86);
        assert_eq!(
            plan86.func_groups[4].as_ref().map(|(_, k)| *k),
            Some(ComdatKind::Any),
            "weak_fn must stay Priority 1 ComdatKind::Any"
        );
        let parent_key = ComdatGroupKey::Func(ObjSymbolId(3));
        assert_eq!(plan86.func_groups[0], Some((parent_key.clone(), ComdatKind::NoDuplicates)));
        assert_eq!(plan86.func_groups[1], Some((parent_key.clone(), ComdatKind::NoDuplicates)));
        assert_eq!(plan86.func_groups[2], Some((parent_key.clone(), ComdatKind::NoDuplicates)));
        assert!(plan86.func_groups[3].is_some(), "small_leaf (cost 1) fits in remaining Priority 2 budget");
        assert!(plan86.data_groups[0].is_none(), "big_ro must spill when Priority 2 consumes budget");
        assert!(plan86.data_groups[1].is_none(), "tiny_ro must spill");
        // Leader `_RNv_parent` (index 2) must be emitted BEFORE its funclets (indices 0, 1).
        let pos_parent = plan86.func_emit_order.iter().position(|&i| i == 2).unwrap();
        let pos_dtor = plan86.func_emit_order.iter().position(|&i| i == 0).unwrap();
        let pos_catch = plan86.func_emit_order.iter().position(|&i| i == 1).unwrap();
        assert!(pos_parent < pos_dtor && pos_parent < pos_catch);

        // Cap = 87 (budget 9): Priority 2 takes SEH (7) + `small_leaf` (1); Priority 3 gives
        // the last slot to `big_ro` (256B) over `tiny_ro` (4B).
        let plan87 = plan_coff_comdats(&target, &module, &opts, 87);
        assert_eq!(plan87.func_groups[2], Some((parent_key, ComdatKind::NoDuplicates)));
        assert!(plan87.func_groups[3].is_some());
        assert!(plan87.data_groups[0].is_some(), "big_ro must win Priority 3 slot over tiny_ro");
        assert!(plan87.data_groups[1].is_none(), "tiny_ro must spill");

        // Tighter cap (76 + 2 + 5 = 83) cannot fit the 7-section SEH group atomically:
        // entire parent+funclet group must spill together while `small_leaf` (1) + `big_ro` (1) + `tiny_ro` (1) fit.
        let tight = plan_coff_comdats(&target, &module, &opts, 83);
        assert!(tight.func_groups[0].is_none());
        assert!(tight.func_groups[1].is_none());
        assert!(tight.func_groups[2].is_none());
        assert!(tight.func_groups[3].is_some());
        assert!(tight.data_groups[0].is_some());
        assert!(tight.data_groups[1].is_some());
    }

    #[test]
    fn coff_directive_arg_quotes_spaces_embedded_quotes_and_trailing_backslashes() {
        let mut plain = Vec::new();
        append_coff_directive_arg(&mut plain, "_RNvCs_plain");
        assert_eq!(plain, b"_RNvCs_plain");

        let mut quoted = Vec::new();
        append_coff_directive_arg(&mut quoted, r#"foo "bar" baz\"#);
        assert_eq!(quoted, br#""foo \"bar\" baz\\""#);

        let mut bs_before_quote = Vec::new();
        append_coff_directive_arg(&mut bs_before_quote, r#"a\\"b"#);
        assert_eq!(bs_before_quote, br#""a\\\\\"b""#);

        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let bad = PreparedModule {
            functions: std::borrow::Cow::Owned(vec![DefinedFunction {
                symbol: test_sym(1, "bad\nsym", Linkage::Global, SymbolKind::Function),
                bytes: vec![0xC3],
                align: 16,
                relocs: Vec::new(),
                unwind: None,
                cold: false,
                address_significant: true,
                comdat: None,
                section_override: None,
                line_entries: Vec::new(),
                local_vars: Vec::new(),
            }]),
            function_aliases: std::borrow::Cow::Borrowed(&[]),
            data: std::borrow::Cow::Borrowed(&[]),
            data_aliases: std::borrow::Cow::Borrowed(&[]),
            extern_symbols: std::borrow::Cow::Borrowed(&[]),
            debug_info: None,
            personality: None,
            retained_symbols: &[ObjSymbolId(1)],
            embedded_wzir: None,
        };
        let err = emit_coff(&target, &bad, &ObjectOptions::default()).unwrap_err();
        assert!(err.to_string().contains("control characters"));
    }
}
