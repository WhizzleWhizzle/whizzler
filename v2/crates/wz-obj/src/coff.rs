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
use object::write::{Object, StandardSection};
use object::{Architecture, BinaryFormat, ComdatKind, SectionKind as ObjSectionKind};
use rustc_hash::{FxHashMap, FxHashSet};
use wz_target::{Arch, ObjectFormat, TargetSpec};

#[path = "coff_bigobj.rs"]
mod coff_bigobj;
#[path = "coff_dll.rs"]
mod coff_dll;
#[path = "coff_ext.rs"]
mod coff_ext;

use coff_bigobj::{BigObjWriter, CoffBackend, StdCoffBackend};
#[cfg(test)]
use coff_dll::append_coff_directive_arg;
use coff_dll::emit_coff_directives;
use coff_ext::{
    coff_custom_section_for_data, collect_non_bss_custom_sections, collect_referenced_local_funcs,
    emit_coff_addrsig, emit_coff_codeview, emit_coff_dwarf, emit_coff_feat00,
    emit_coff_gcc_seh_lsda, emit_msvc_seh_func_info, map_coff_reloc, resolve_coff_debug_modes,
};

use crate::fold::PreparedModule;
#[cfg(test)]
use crate::model::{SymbolDecl, SymbolKind};
use crate::model::{
    CoffGccUnwindBase, DefinedFunction, Linkage, MsvcSehFuncInfo, ObjSymbolId, ObjectError,
    ObjectOptions, SectionKind, UnwindRecord, Win64UnwindCode, WinArm64UnwindData,
};
use crate::validate::MAX_COFF_TLS_BSS_BYTES;

/// Hard non-bigobj PE/COFF section count limit (`0xFEFF`); modules exceeding this
/// automatically emit `ANON_OBJECT_HEADER_BIGOBJ` via [`coff_bigobj::BigObjWriter`].
const HARD_COFF_SECTION_LIMIT: usize = 0xfeff;
/// Safety margin reserved above estimated fixed/debug/fallback sections in budgeted plans.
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

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
enum ComdatGroupKey {
    Explicit(String),
    Func(ObjSymbolId),
    Data(ObjSymbolId),
}

struct ComdatEntry<SecId, SymId> {
    kind: ComdatKind,
    leader_sym: SymId,
    sections: Vec<SecId>,
}

struct CoffComdatPlan {
    func_groups: Vec<Option<(ComdatGroupKey, ComdatKind)>>,
    data_groups: Vec<Option<(ComdatGroupKey, ComdatKind)>>,
    func_emit_order: Vec<usize>,
    chained_parent_targets: FxHashSet<ObjSymbolId>,
    estimated_sections: usize,
}

fn is_frameless_win64_leaf(unwind: Option<&UnwindRecord>) -> bool {
    matches!(
        unwind,
        Some(UnwindRecord::Win64Unwind {
            begin_offset: 0,
            prolog_size: 0,
            frame_reg: 0,
            frame_offset: 0,
            codes,
            handler: None,
            eh_handler: false,
            unwind_handler: false,
            seh_func_info: None,
            chained_parent: None,
        }) | Some(UnwindRecord::CoffGccSeh {
            base: CoffGccUnwindBase::Win64 {
                prolog_size: 0,
                frame_reg: 0,
                frame_offset: 0,
                codes,
            },
            handler: None,
            lsda: None,
        }) if codes.is_empty()
    )
}

fn func_needs_pdata(
    arch: Arch,
    unwind: Option<&UnwindRecord>,
    is_chained_parent: bool,
) -> bool {
    match (arch, unwind) {
        (
            Arch::X86_64,
            Some(
                UnwindRecord::Win64Unwind { .. }
                | UnwindRecord::CoffGccSeh {
                    base: CoffGccUnwindBase::Win64 { .. },
                    ..
                },
            ),
        ) => is_chained_parent || !is_frameless_win64_leaf(unwind),
        (
            Arch::AArch64,
            Some(
                UnwindRecord::WinArm64Unwind { .. }
                | UnwindRecord::CoffGccSeh {
                    base: CoffGccUnwindBase::WinArm64(_),
                    ..
                },
            ),
        ) => true,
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
        (
            Arch::X86_64,
            Some(UnwindRecord::CoffGccSeh {
                base: CoffGccUnwindBase::Win64 { .. },
                handler,
                lsda,
            }),
        )
        | (
            Arch::AArch64,
            Some(UnwindRecord::CoffGccSeh {
                base: CoffGccUnwindBase::WinArm64(_),
                handler,
                lsda,
            }),
        ) => {
            let eff = if lsda.is_some() { (*handler).or(module_personality) } else { *handler };
            is_chained_parent || eff.is_some() || lsda.is_some()
        }
        _ => false,
    }
}

fn build_retained_sets(module: &PreparedModule<'_>) -> (FxHashSet<ObjSymbolId>, FxHashSet<ObjSymbolId>) {
    let raw_retained: FxHashSet<ObjSymbolId> = module
        .retained_symbols
        .iter()
        .chain(module.dllexport_symbols.iter())
        .copied()
        .collect();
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

    // Priority 1: Mandatory COMDATs (`Linkage::Weak` or caller-specified `comdat`).
    let mut p1_func_members: BTreeMap<ComdatGroupKey, Vec<usize>> = BTreeMap::new();
    for (idx, func) in module.functions.iter().enumerate() {
        let key = if let Some(ref group_name) = func.comdat {
            Some(ComdatGroupKey::Explicit(group_name.clone()))
        } else if func.symbol.linkage == Linkage::Weak
            && !child_to_parent
                .get(&func.symbol.id)
                .and_then(|root| func_idx_by_sym.get(root))
                .is_some_and(|&ridx| {
                    let rf = &module.functions[ridx];
                    rf.comdat.is_some() || rf.symbol.linkage == Linkage::Weak
                })
        {
            Some(ComdatGroupKey::Func(func.symbol.id))
        } else {
            None
        };
        if let Some(key) = key {
            func_groups[idx] = Some((key.clone(), ComdatKind::Any));
            p1_func_members.entry(key).or_default().push(idx);
        }
    }
    // Attach ungrouped SEH funclets/chained children to their parent's Priority 1 COMDAT
    // so a COMDAT discard can never leave a dangling chained unwind reference.
    for (idx, func) in module.functions.iter().enumerate() {
        if func_groups[idx].is_none()
            && let Some(&root_sym) = child_to_parent.get(&func.symbol.id)
            && let Some(&root_idx) = func_idx_by_sym.get(&root_sym)
            && let Some((key, kind)) = func_groups[root_idx].clone()
        {
            func_groups[idx] = Some((key.clone(), kind));
            p1_func_members.entry(key).or_default().push(idx);
        }
    }
    // Elect the leader for every Priority 1 group: prefer a non-child parent over a funclet
    // (avoiding alphabetical `'?' < '_'` leader inversion), then prefer external linkage.
    let mut group_leaders: BTreeMap<ComdatGroupKey, usize> = BTreeMap::new();
    for (group_key, members) in &p1_func_members {
        let leader_idx = members
            .iter()
            .copied()
            .min_by_key(|&idx| {
                let f = &module.functions[idx];
                let is_child = child_to_parent
                    .get(&f.symbol.id)
                    .and_then(|root| func_idx_by_sym.get(root))
                    .is_some_and(|&ridx| {
                        func_groups[ridx].as_ref().is_some_and(|(g, _)| g == group_key)
                    });
                (is_child, f.symbol.linkage == Linkage::Local, idx)
            })
            .expect("Priority 1 COMDAT group is non-empty");
        group_leaders.insert(group_key.clone(), leader_idx);
    }

    let (use_codeview, use_dwarf) = resolve_coff_debug_modes(target, module, options);
    let mut priority1_sections: usize = 0;
    for members in p1_func_members.values() {
        let mut needs_xdata = false;
        for &idx in members {
            let f = &module.functions[idx];
            priority1_sections += 1; // text section
            if options.unwind_info {
                let is_cp = chained_parent_targets.contains(&f.symbol.id);
                if func_needs_pdata(target.arch, f.unwind.as_ref(), is_cp) {
                    priority1_sections += 1;
                }
                if func_needs_per_comdat_xdata(target.arch, f.unwind.as_ref(), is_cp, module.personality) {
                    needs_xdata = true;
                }
            }
        }
        if needs_xdata {
            priority1_sections += 1;
        }
        if use_codeview {
            priority1_sections += 1; // associative `.debug$S`
        }
    }

    for (idx, data) in module.data.iter().enumerate() {
        if data.symbol.linkage == Linkage::Common {
            continue;
        }
        let key = if let Some(ref group_name) = data.comdat {
            Some(ComdatGroupKey::Explicit(group_name.clone()))
        } else if data.symbol.linkage == Linkage::Weak {
            Some(ComdatGroupKey::Data(data.symbol.id))
        } else {
            None
        };
        if let Some(key) = key {
            data_groups[idx] = Some((key, ComdatKind::Any));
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
    if use_codeview {
        reserved += 2;
    }
    if use_dwarf {
        reserved += 16;
    }

    let mut remaining_budget =
        section_budget_cap.saturating_sub(reserved.saturating_add(priority1_sections));
    let mut p2_sections: usize = 0;
    let mut p3_sections: usize = 0;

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
            if use_codeview {
                cost += 1; // associative `.debug$S`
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
                p2_sections = p2_sections.saturating_add(cand.cost);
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
            p3_sections = p3_sections.saturating_add(1);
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

    let estimated_sections = reserved
        .saturating_sub(COFF_BUDGET_HEADROOM)
        .saturating_add(priority1_sections)
        .saturating_add(p2_sections)
        .saturating_add(p3_sections);

    CoffComdatPlan {
        func_groups,
        data_groups,
        func_emit_order,
        chained_parent_targets,
        estimated_sections,
    }
}

/// Emits a complete PE/COFF 64-bit relocatable object file for `target`, automatically
/// switching to `ANON_OBJECT_HEADER_BIGOBJ` whenever the section count exceeds `0xFEFF`.
pub(crate) fn emit_coff(
    target: &TargetSpec,
    module: &PreparedModule<'_>,
    options: &ObjectOptions,
) -> Result<Vec<u8>, ObjectError> {
    let plan = plan_coff_comdats(target, module, options, usize::MAX);
    if plan.estimated_sections > HARD_COFF_SECTION_LIMIT {
        return emit_coff_bigobj_with_plan(target, module, options, &plan);
    }
    match build_coff_object(target, module, options, &plan)? {
        Some(obj) => obj.write().map_err(|e| ObjectError::EmitError(e.to_string())),
        None => emit_coff_bigobj_with_plan(target, module, options, &plan),
    }
}

pub(crate) fn emit_coff_to<W: std::io::Write + std::io::Seek>(
    target: &TargetSpec,
    module: &PreparedModule<'_>,
    options: &ObjectOptions,
    mut sink: W,
) -> Result<(), ObjectError> {
    let plan = plan_coff_comdats(target, module, options, usize::MAX);
    if plan.estimated_sections > HARD_COFF_SECTION_LIMIT {
        let bytes = emit_coff_bigobj_with_plan(target, module, options, &plan)?;
        return sink
            .write_all(&bytes)
            .map_err(|e| ObjectError::EmitError(format!("COFF bigobj stream write failed: {e}")));
    }
    match build_coff_object(target, module, options, &plan)? {
        Some(obj) => {
            let mut sb = object::write::StreamingBuffer::new(sink);
            obj.emit(&mut sb)
                .map_err(|e| ObjectError::EmitError(e.to_string()))?;
            sb.result()
                .map_err(|e| ObjectError::EmitError(format!("COFF stream write failed: {e}")))
        }
        None => {
            let bytes = emit_coff_bigobj_with_plan(target, module, options, &plan)?;
            sink.write_all(&bytes)
                .map_err(|e| ObjectError::EmitError(format!("COFF bigobj stream write failed: {e}")))
        }
    }
}

fn emit_coff_bigobj_with_plan(
    target: &TargetSpec,
    module: &PreparedModule<'_>,
    options: &ObjectOptions,
    plan: &CoffComdatPlan,
) -> Result<Vec<u8>, ObjectError> {
    let mut writer = BigObjWriter::new(target.arch)?;
    populate_coff_backend(target, module, options, plan, &mut writer)?;
    writer.write()
}

fn build_coff_object(
    target: &TargetSpec,
    module: &PreparedModule<'_>,
    options: &ObjectOptions,
    plan: &CoffComdatPlan,
) -> Result<Option<Object<'static>>, ObjectError> {
    let obj_arch = match target.arch {
        Arch::X86_64 => Architecture::X86_64,
        Arch::AArch64 => Architecture::Aarch64,
        Arch::Wasm32 => {
            return Err(ObjectError::EmitError(
                "PE/COFF emission is unsupported for wasm32".into(),
            ));
        }
    };
    let obj = Object::new(BinaryFormat::Coff, obj_arch, Endianness::Little);
    let mut backend = StdCoffBackend::new(obj);
    let sec_count = populate_coff_backend(target, module, options, plan, &mut backend)?;
    if sec_count > HARD_COFF_SECTION_LIMIT {
        return Ok(None);
    }
    Ok(Some(backend.into_inner()))
}

fn populate_coff_backend<B: CoffBackend>(
    target: &TargetSpec,
    module: &PreparedModule<'_>,
    options: &ObjectOptions,
    plan: &CoffComdatPlan,
    obj: &mut B,
) -> Result<usize, ObjectError> {
    let arch = target.arch;
    let mut section_ids: FxHashSet<B::SecId> = FxHashSet::default();

    let mut sym_map: FxHashMap<ObjSymbolId, B::SymId> = FxHashMap::default();
    let mut custom_sections: FxHashMap<Vec<u8>, B::SecId> = FxHashMap::default();
    let mut comdat_groups: BTreeMap<ComdatGroupKey, ComdatEntry<B::SecId, B::SymId>> =
        BTreeMap::new();

    let mut cold_text_sec: Option<B::SecId> = None;
    let mut crt_init_sec: Option<B::SecId> = None;
    let mut crt_fini_sec: Option<B::SecId> = None;

    let (use_codeview, use_dwarf) = resolve_coff_debug_modes(target, module, options);
    let emit_debug = use_codeview || use_dwarf;
    let keep_local_funcs = if options.strip_local_symbols && !emit_debug {
        Some(collect_referenced_local_funcs(module, plan, arch, options))
    } else {
        None
    };

    // 1. Emit defined functions in leader-first order for COMDAT groups.
    let mut func_placements: FxHashMap<ObjSymbolId, (B::SecId, u64, u64)> = FxHashMap::default();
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
            let id = obj.add_section(name_bytes.clone(), ObjSectionKind::Text);
            section_ids.insert(id);
            obj.section_symbol(id);
            (id, name_bytes)
        } else if let Some(ref ov) = func.section_override {
            let name_bytes = ov.as_bytes().to_vec();
            let id = get_or_create_coff_section(
                obj,
                &mut custom_sections,
                &mut section_ids,
                &name_bytes,
                ObjSectionKind::Text,
            );
            (id, name_bytes)
        } else if options.cold_section_split && func.cold {
            let id = *cold_text_sec.get_or_insert_with(|| {
                let s = obj.add_section(b".text$unlikely".to_vec(), ObjSectionKind::Text);
                section_ids.insert(s);
                s
            });
            (id, b".text$unlikely".to_vec())
        } else {
            let id = obj.standard_section(StandardSection::Text);
            section_ids.insert(id);
            (id, b".text".to_vec())
        };

        let size = func.bytes.len() as u64;
        let strip_this_local = keep_local_funcs
            .as_ref()
            .is_some_and(|keep| func.symbol.linkage == Linkage::Local && !keep.contains(&func.symbol.id));
        if strip_this_local {
            let offset = obj.append_section_data(sec_id, &func.bytes, u64::from(func.align));
            func_placements.insert(func.symbol.id, (sec_id, offset, size));
            func_text_sections.insert(func.symbol.id, text_sec_name);
            continue;
        }

        let sym_id = obj.add_symbol(&func.symbol, false, in_comdat);
        let offset = obj.add_symbol_data(sym_id, sec_id, &func.bytes, u64::from(func.align));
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
        let sym_id = obj.add_symbol(&alias.symbol, false, false);
        obj.set_symbol_data(sym_id, sec_id, offset + alias.offset, size.saturating_sub(alias.offset));
        sym_map.insert(alias.symbol.id, sym_id);
    }

    // 2. Emit defined data objects.
    let non_bss_custom_secs = collect_non_bss_custom_sections(&module.data);
    let mut data_placements: FxHashMap<ObjSymbolId, (B::SecId, u64, u64)> = FxHashMap::default();
    let mut bss_sizes: FxHashMap<B::SecId, u64> = FxHashMap::default();
    let mut total_tls_bss_bytes: u64 = 0;
    for (idx, data) in module.data.iter().enumerate() {
        if data.symbol.linkage == Linkage::Common {
            let sym_id = obj.add_common_symbol(
                data.symbol.linker_name(ObjectFormat::Coff).into_bytes(),
                data.zero_fill_len,
                u64::from(data.align),
            );
            sym_map.insert(data.symbol.id, sym_id);
            continue;
        }

        let comdat_info = plan.data_groups[idx].as_ref();
        let in_comdat = comdat_info.is_some();
        let mut custom_bss = false;

        let sec_id = if in_comdat {
            if let SectionKind::Custom(ref name) = data.section {
                let sec_name = data.section_override.as_deref().unwrap_or(name.as_str());
                let (kind, chars, is_bss) =
                    coff_custom_section_for_data(sec_name, data, &non_bss_custom_secs);
                custom_bss = is_bss;
                let id = obj.add_section(sec_name.as_bytes().to_vec(), kind);
                section_ids.insert(id);
                obj.set_section_characteristics(id, chars);
                obj.section_symbol(id);
                id
            } else {
                let (base, kind) = coff_data_section_base(&data.section);
                let sec_name = data.section_override.clone().unwrap_or_else(|| match &data.section {
                    // PE/COFF TLS sections must sort strictly between `.tls` and `.tls$ZZZ`
                    // (MSVC's `tlssup` sentinels); a `$<symbol>` suffix starting with `_`
                    // (`0x5F > 'Z'`) would sort past `.tls$ZZZ`. Multiple COMDAT sections
                    // may share the exact `.tls$` name.
                    SectionKind::TlsData | SectionKind::TlsBss => ".tls$".to_owned(),
                    SectionKind::InitArray => ".CRT$XCU".to_owned(),
                    SectionKind::FiniArray => ".CRT$XTA".to_owned(),
                    _ => format!("{base}$r"),
                });
                let id = obj.add_section(sec_name.into_bytes(), kind);
                section_ids.insert(id);
                obj.ensure_custom_data_flags(id);
                obj.section_symbol(id);
                id
            }
        } else if let Some(ref ov) = data.section_override {
            if let SectionKind::Custom(_) = data.section {
                let (kind, chars, is_bss) =
                    coff_custom_section_for_data(ov, data, &non_bss_custom_secs);
                custom_bss = is_bss;
                get_or_create_coff_custom_section(
                    obj,
                    &mut custom_sections,
                    &mut section_ids,
                    ov.as_bytes(),
                    kind,
                    chars,
                )
            } else {
                let (_, kind) = coff_data_section_base(&data.section);
                get_or_create_coff_section(
                    obj,
                    &mut custom_sections,
                    &mut section_ids,
                    ov.as_bytes(),
                    kind,
                )
            }
        } else {
            let id = match &data.section {
                SectionKind::Rodata
                | SectionKind::RodataCString
                | SectionKind::Literal4
                | SectionKind::Literal8
                | SectionKind::Literal16
                | SectionKind::DataRelRo => obj.standard_section(StandardSection::ReadOnlyData),
                SectionKind::Data => obj.standard_section(StandardSection::Data),
                SectionKind::Bss => obj.standard_section(StandardSection::UninitializedData),
                SectionKind::TlsData | SectionKind::TlsBss => obj.standard_section(StandardSection::Tls),
                SectionKind::InitArray => *crt_init_sec.get_or_insert_with(|| {
                    obj.add_section(b".CRT$XCU".to_vec(), ObjSectionKind::ReadOnlyData)
                }),
                SectionKind::FiniArray => *crt_fini_sec.get_or_insert_with(|| {
                    obj.add_section(b".CRT$XTA".to_vec(), ObjSectionKind::ReadOnlyData)
                }),
                SectionKind::Custom(name) => {
                    let (kind, chars, is_bss) =
                        coff_custom_section_for_data(name, data, &non_bss_custom_secs);
                    custom_bss = is_bss;
                    get_or_create_coff_custom_section(
                        obj,
                        &mut custom_sections,
                        &mut section_ids,
                        name.as_bytes(),
                        kind,
                        chars,
                    )
                }
                SectionKind::Text | SectionKind::TextCold => obj.standard_section(StandardSection::Text),
            };
            section_ids.insert(id);
            id
        };

        let sym_id = obj.add_symbol(&data.symbol, false, in_comdat);
        let (offset, size) = if data.section == SectionKind::Bss || custom_bss {
            let bss_len = if data.section == SectionKind::Bss || data.zero_fill_len > 0 {
                data.zero_fill_len
            } else {
                data.bytes.len() as u64
            };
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
                .checked_add(bss_len)
                .ok_or_else(|| ObjectError::EmitError("COFF BSS section size overflow".into()))?;
            if new_size > u64::from(u32::MAX) {
                return Err(ObjectError::EmitError(format!(
                    "COFF BSS section size {new_size} exceeds u32::MAX"
                )));
            }
            *cur = new_size;
            let off = obj.add_symbol_bss(sym_id, sec_id, bss_len, align_u64);
            (off, bss_len)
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
        let sym_id = obj.add_symbol(&alias.symbol, false, false);
        obj.set_symbol_data(sym_id, sec_id, offset + alias.offset, size.saturating_sub(alias.offset));
        sym_map.insert(alias.symbol.id, sym_id);
    }

    // 3. Emit external symbol declarations.
    for ext in module.extern_symbols.iter() {
        let sym_id = obj.add_symbol(ext, true, false);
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
            if arch == Arch::AArch64 && reloc.kind.requires_arm64_align4() && reloc.addend != 0 {
                let off_usize = usize::try_from(abs_off).map_err(|_| {
                    ObjectError::EmitError("COFF ARM64 relocation offset overflows usize".into())
                })?;
                crate::coff_arm64_unwind::encode_coff_arm64_reloc_addend(
                    obj.section_data_mut(sec_id),
                    off_usize,
                    func.symbol.id,
                    reloc.kind,
                    reloc.addend,
                )?;
            }
            obj.add_relocation(sec_id, abs_off, target_sym, typ, adj_addend)?;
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
            if arch == Arch::AArch64 && reloc.kind.requires_arm64_align4() && reloc.addend != 0 {
                let off_usize = usize::try_from(abs_off).map_err(|_| {
                    ObjectError::EmitError("COFF ARM64 data relocation offset overflows usize".into())
                })?;
                crate::coff_arm64_unwind::encode_coff_arm64_reloc_addend(
                    obj.section_data_mut(sec_id),
                    off_usize,
                    data.symbol.id,
                    reloc.kind,
                    reloc.addend,
                )?;
            }
            obj.add_relocation(sec_id, abs_off, target_sym, typ, adj_addend)?;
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
                obj,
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
                    obj,
                    &sym_map,
                    &func_text_sections,
                    &mut comdat_groups,
                    &mut section_ids,
                )?;
            }
            Arch::Wasm32 => {
                return Err(ObjectError::EmitError(
                    "COFF unwind emission is unsupported for wasm32".into(),
                ));
            }
        }
    }

    // 6a. Emit CodeView BEFORE finalizing COMDATs so associative per-COMDAT `.debug$S`
    //     sections join their parent COMDAT group cleanly.
    if use_codeview && let Some(debug_info) = module.debug_info {
        emit_coff_codeview(
            arch,
            debug_info,
            module,
            &func_comdat_keys,
            obj,
            &sym_map,
            &mut comdat_groups,
            &mut section_ids,
        )?;
    }

    // Register COFF COMDAT groups deterministically (including associative `.pdata`/`.xdata`/`.debug$S`
    // and outlined SEH funclet sections attached during unwind & debug emission).
    for entry in comdat_groups.into_values() {
        obj.add_comdat(entry.kind, entry.leader_sym, entry.sections);
    }

    // 5b. Emit `.drectve` `/INCLUDE:` (including local `#[used]` anchors) & `/EXPORT:` directives.
    emit_coff_directives(module, obj, &sym_map, &mut section_ids)?;

    // 6b. Emit optional DWARF `.debug_*` sections (GNU/DWARF mode).
    if use_dwarf && let Some(debug_info) = module.debug_info {
        emit_coff_dwarf(
            arch,
            debug_info,
            module,
            &func_placements,
            &func_comdat_keys,
            &func_text_sections,
            obj,
            &sym_map,
            &mut section_ids,
        )?;
    }

    // 6c. Emit non-alloc `.wzir` section (`IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_LNK_REMOVE`)
    //     so MSVC `link.exe` / `lld-link` silently discard it from final PE outputs.
    if let Some(wzir) = module.embedded_wzir
        && !wzir.is_empty()
    {
        let sec_id = obj.add_section(b".wzir".to_vec(), ObjSectionKind::Other);
        section_ids.insert(sec_id);
        obj.set_section_characteristics(
            sec_id,
            coff::IMAGE_SCN_CNT_INITIALIZED_DATA | coff::IMAGE_SCN_LNK_REMOVE,
        );
        obj.append_section_data(sec_id, wzir, 1);
    }

    // 7. Emit standard `@feat.00` absolute static symbol and optional `.llvm_addrsig`.
    emit_coff_feat00(module, obj);
    emit_coff_addrsig(module, options, obj, &sym_map, &mut section_ids)?;

    Ok(section_ids.len())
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

fn get_or_create_pdata_section<B: CoffBackend>(
    obj: &mut B,
    pdata_secs: &mut FxHashMap<Vec<u8>, B::SecId>,
    section_ids: &mut FxHashSet<B::SecId>,
    text_sec_name: &[u8],
) -> B::SecId {
    let pdata_name = pdata_section_name_for_text(text_sec_name);
    if let Some(&id) = pdata_secs.get(&pdata_name) {
        return id;
    }
    let id = obj.add_section(pdata_name.clone(), ObjSectionKind::ReadOnlyData);
    section_ids.insert(id);
    pdata_secs.insert(pdata_name, id);
    id
}

#[allow(clippy::too_many_arguments)]
fn emit_win64_unwind<B: CoffBackend>(
    module: &PreparedModule<'_>,
    func_emit_order: &[usize],
    func_comdat_keys: &FxHashMap<ObjSymbolId, ComdatGroupKey>,
    chained_parent_targets: &FxHashSet<ObjSymbolId>,
    obj: &mut B,
    sym_map: &FxHashMap<ObjSymbolId, B::SymId>,
    func_text_sections: &FxHashMap<ObjSymbolId, Vec<u8>>,
    comdat_groups: &mut BTreeMap<ComdatGroupKey, ComdatEntry<B::SecId, B::SymId>>,
    section_ids: &mut FxHashSet<B::SecId>,
) -> Result<(), ObjectError> {
    let has_any = module.functions.iter().any(|f| {
        func_needs_pdata(
            Arch::X86_64,
            f.unwind.as_ref(),
            chained_parent_targets.contains(&f.symbol.id),
        )
    });
    if !has_any {
        return Ok(());
    }

    let mut pdata_secs: FxHashMap<Vec<u8>, B::SecId> = FxHashMap::default();
    let mut shared_xdata: Option<(B::SecId, B::SymId)> = None;
    let mut shared_xdata_dedup: FxHashMap<Vec<u8>, u64> = FxHashMap::default();
    let mut comdat_xdata: FxHashMap<ComdatGroupKey, (B::SecId, B::SymId)> = FxHashMap::default();
    let addr32nb = coff::IMAGE_REL_AMD64_ADDR32NB;

    let mut get_xdata_sec = |obj: &mut B,
                             comdat: Option<&ComdatGroupKey>,
                             comdat_groups: &mut BTreeMap<
                                 ComdatGroupKey,
                                 ComdatEntry<B::SecId, B::SymId>,
                             >,
                             section_ids: &mut FxHashSet<B::SecId>|
     -> (B::SecId, B::SymId) {
        if let Some(group) = comdat {
            if let Some(&pair) = comdat_xdata.get(group) {
                return pair;
            }
            let sec = obj.add_section(b".xdata".to_vec(), ObjSectionKind::ReadOnlyData);
            section_ids.insert(sec);
            let sym = obj.section_symbol(sec);
            if let Some(entry) = comdat_groups.get_mut(group) {
                entry.sections.push(sec);
            }
            comdat_xdata.insert(group.clone(), (sec, sym));
            (sec, sym)
        } else {
            *shared_xdata.get_or_insert_with(|| {
                let sec = obj.add_section(b".xdata".to_vec(), ObjSectionKind::ReadOnlyData);
                section_ids.insert(sec);
                let sym = obj.section_symbol(sec);
                (sec, sym)
            })
        }
    };

    let mut xdata_locs: FxHashMap<ObjSymbolId, (B::SymId, u64)> = FxHashMap::default();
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
        let (prolog_size, frame_reg, frame_offset, codes, handler, eh_handler, unwind_handler, seh_func_info, gcc_lsda) =
            match func.unwind.as_ref() {
                Some(UnwindRecord::Win64Unwind {
                    begin_offset: _,
                    prolog_size,
                    frame_reg,
                    frame_offset,
                    codes,
                    handler,
                    eh_handler,
                    unwind_handler,
                    seh_func_info,
                    chained_parent: None,
                }) => (
                    *prolog_size,
                    *frame_reg,
                    *frame_offset,
                    codes.as_slice(),
                    *handler,
                    *eh_handler,
                    *unwind_handler,
                    seh_func_info.as_ref(),
                    None,
                ),
                Some(UnwindRecord::CoffGccSeh {
                    base: CoffGccUnwindBase::Win64 { prolog_size, frame_reg, frame_offset, codes },
                    handler,
                    lsda,
                }) => (
                    *prolog_size,
                    *frame_reg,
                    *frame_offset,
                    codes.as_slice(),
                    *handler,
                    true,
                    true,
                    None,
                    lsda.as_ref(),
                ),
                _ => continue,
            };

        let is_cp = chained_parent_targets.contains(&func.symbol.id);
        if !is_cp && is_frameless_win64_leaf(func.unwind.as_ref()) {
            continue;
        }

        let effective_handler = if seh_func_info.is_some() || gcc_lsda.is_some() {
            handler.or(module.personality)
        } else {
            handler
        };

        let flags = if let Some(seh) = seh_func_info {
            if effective_handler.is_none() {
                return Err(ObjectError::EmitError(format!(
                    "Win64 MSVC SEH FuncInfo in {:?} has no handler or module.personality",
                    func.symbol.name
                )));
            }
            if eh_handler || unwind_handler {
                (if eh_handler { UNW_FLAG_EHANDLER } else { 0 })
                    | (if unwind_handler { UNW_FLAG_UHANDLER } else { 0 })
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
        } else if gcc_lsda.is_some() {
            if effective_handler.is_none() {
                return Err(ObjectError::EmitError(format!(
                    "Win64 GCC SEH LSDA in {:?} has no handler or module.personality",
                    func.symbol.name
                )));
            }
            UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER
        } else if effective_handler.is_some() {
            let derived = (if eh_handler { UNW_FLAG_EHANDLER } else { 0 })
                | (if unwind_handler { UNW_FLAG_UHANDLER } else { 0 });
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

        let bytes = encode_win64_unwind_header(prolog_size, frame_reg, frame_offset, flags, codes);

        if effective_handler.is_none() && seh_func_info.is_none() && gcc_lsda.is_none() && !is_cp {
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
            obj.add_relocation(xdata_sec, h_off, h_sym, addr32nb, 0)?;

            if let Some(fi_off) = func_info_off {
                let fi_ref_off = obj.append_section_data(xdata_sec, &0u32.to_le_bytes(), 4);
                obj.add_relocation(xdata_sec, fi_ref_off, xdata_sym, addr32nb, fi_off as i64)?;
            } else if let Some(lsda) = gcc_lsda {
                emit_coff_gcc_seh_lsda(Arch::X86_64, obj, xdata_sec, lsda, sym_map)?;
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
        obj.add_relocation(xdata_sec, chain_off, parent_sym, addr32nb, 0)?;
        obj.add_relocation(xdata_sec, chain_off + 4, parent_sym, addr32nb, parent_len as i64)?;
        obj.add_relocation(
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
            let sec = obj.add_section(pdata_name, ObjSectionKind::ReadOnlyData);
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
        let begin_off = match func.unwind.as_ref() {
            Some(UnwindRecord::Win64Unwind { begin_offset, .. }) => *begin_offset,
            _ => 0,
        };
        obj.add_relocation(pdata_sec, entry_off, func_sym, addr32nb, i64::from(begin_off))?;
        obj.add_relocation(pdata_sec, entry_off + 4, func_sym, addr32nb, func.bytes.len() as i64)?;
        obj.add_relocation(pdata_sec, entry_off + 8, xdata_sym, addr32nb, xdata_off as i64)?;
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
fn emit_win_arm64_unwind<B: CoffBackend>(
    module: &PreparedModule<'_>,
    func_emit_order: &[usize],
    func_comdat_keys: &FxHashMap<ObjSymbolId, ComdatGroupKey>,
    obj: &mut B,
    sym_map: &FxHashMap<ObjSymbolId, B::SymId>,
    func_text_sections: &FxHashMap<ObjSymbolId, Vec<u8>>,
    comdat_groups: &mut BTreeMap<ComdatGroupKey, ComdatEntry<B::SecId, B::SymId>>,
    section_ids: &mut FxHashSet<B::SecId>,
) -> Result<(), ObjectError> {
    let has_any = module
        .functions
        .iter()
        .any(|f| func_needs_pdata(Arch::AArch64, f.unwind.as_ref(), false));
    if !has_any {
        return Ok(());
    }

    let mut pdata_secs: FxHashMap<Vec<u8>, B::SecId> = FxHashMap::default();
    let mut xdata_sec_and_sym: Option<(B::SecId, B::SymId)> = None;
    let mut shared_xdata_dedup: FxHashMap<Vec<u8>, u64> = FxHashMap::default();
    let mut comdat_xdata: FxHashMap<ComdatGroupKey, (B::SecId, B::SymId)> = FxHashMap::default();
    let addr32nb = coff::IMAGE_REL_ARM64_ADDR32NB;

    for &idx in func_emit_order {
        let func = &module.functions[idx];
        let (packed_or_xdata, handler, seh_func_info, gcc_lsda) = match func.unwind.as_ref() {
            Some(UnwindRecord::WinArm64Unwind { packed_or_xdata, handler, seh_func_info }) => {
                (packed_or_xdata, *handler, seh_func_info.as_ref(), None)
            }
            Some(UnwindRecord::CoffGccSeh {
                base: CoffGccUnwindBase::WinArm64(packed_or_xdata),
                handler,
                lsda,
            }) => (packed_or_xdata, *handler, None, lsda.as_ref()),
            _ => continue,
        };

        let comdat_key = func_comdat_keys.get(&func.symbol.id);
        let text_name = func_text_sections
            .get(&func.symbol.id)
            .map(Vec::as_slice)
            .unwrap_or(b".text");
        let pdata_sec = if let Some(group) = comdat_key {
            let pdata_name = pdata_section_name_for_text(text_name);
            let sec = obj.add_section(pdata_name, ObjSectionKind::ReadOnlyData);
            section_ids.insert(sec);
            obj.section_symbol(sec);
            if let Some(entry) = comdat_groups.get_mut(group) {
                entry.sections.push(sec);
            }
            sec
        } else {
            get_or_create_pdata_section(obj, &mut pdata_secs, section_ids, text_name)
        };

        let has_eh_data = seh_func_info.is_some() || gcc_lsda.is_some();
        let effective_handler = if has_eh_data {
            handler.or(module.personality)
        } else {
            handler
        };
        if has_eh_data && effective_handler.is_none() {
            return Err(ObjectError::EmitError(format!(
                "WinArm64 EH data in {:?} has no handler or module.personality",
                func.symbol.name
            )));
        }
        let func_sym = resolve_sym(sym_map, func.symbol.id)?;

        match packed_or_xdata {
            WinArm64UnwindData::Packed(word) if effective_handler.is_none() && !has_eh_data => {
                // 8-byte packed ARM64 `.pdata` record: [BeginAddress RVA, packed_word].
                let mut entry = [0u8; 8];
                entry[4..8].copy_from_slice(&word.to_le_bytes());
                let entry_off = obj.append_section_data(pdata_sec, &entry, 4);
                obj.add_relocation(pdata_sec, entry_off, func_sym, addr32nb, 0)?;
            }
            _ => {
                let is_plain = effective_handler.is_none() && !has_eh_data;
                let (xdata_sec, xdata_sym) = if !is_plain {
                    if let Some(group) = comdat_key {
                        if let Some(&pair) = comdat_xdata.get(group) {
                            pair
                        } else {
                            let sec =
                                obj.add_section(b".xdata".to_vec(), ObjSectionKind::ReadOnlyData);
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
                            let sec =
                                obj.add_section(b".xdata".to_vec(), ObjSectionKind::ReadOnlyData);
                            section_ids.insert(sec);
                            let sym = obj.section_symbol(sec);
                            (sec, sym)
                        })
                    }
                } else {
                    *xdata_sec_and_sym.get_or_insert_with(|| {
                        let sec = obj.add_section(b".xdata".to_vec(), ObjSectionKind::ReadOnlyData);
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

                let fragments = crate::coff_arm64_unwind::build_win_arm64_xdata_fragments(
                    func.bytes.len(),
                    packed_or_xdata,
                    effective_handler.is_some(),
                )?;
                for frag in fragments {
                    let xdata_off = if is_plain {
                        if let Some(&existing_off) = shared_xdata_dedup.get(&frag.record) {
                            existing_off
                        } else {
                            let off = obj.append_section_data(xdata_sec, &frag.record, 4);
                            shared_xdata_dedup.insert(frag.record, off);
                            off
                        }
                    } else {
                        obj.append_section_data(xdata_sec, &frag.record, 4)
                    };

                    if let Some(h_id) = effective_handler {
                        let h_sym = resolve_sym(sym_map, h_id)?;
                        let h_off = obj.append_section_data(xdata_sec, &0u32.to_le_bytes(), 4);
                        obj.add_relocation(xdata_sec, h_off, h_sym, addr32nb, 0)?;

                        if let Some(fi_off) = func_info_off {
                            let fi_ref_off =
                                obj.append_section_data(xdata_sec, &0u32.to_le_bytes(), 4);
                            obj.add_relocation(
                                xdata_sec,
                                fi_ref_off,
                                xdata_sym,
                                addr32nb,
                                fi_off as i64,
                            )?;
                        } else if let Some(lsda) = gcc_lsda {
                            emit_coff_gcc_seh_lsda(Arch::AArch64, obj, xdata_sec, lsda, sym_map)?;
                        }
                    }

                    // 8-byte `.pdata` record pointing to fragment start and `.xdata`.
                    let entry_off = obj.append_section_data(pdata_sec, &[0u8; 8], 4);
                    obj.add_relocation(
                        pdata_sec,
                        entry_off,
                        func_sym,
                        addr32nb,
                        i64::from(frag.start_offset),
                    )?;
                    obj.add_relocation(
                        pdata_sec,
                        entry_off + 4,
                        xdata_sym,
                        addr32nb,
                        xdata_off as i64,
                    )?;
                }
            }
        }
    }

    Ok(())
}

fn get_or_create_coff_section<B: CoffBackend>(
    obj: &mut B,
    map: &mut FxHashMap<Vec<u8>, B::SecId>,
    section_ids: &mut FxHashSet<B::SecId>,
    name: &[u8],
    kind: ObjSectionKind,
) -> B::SecId {
    if let Some(&id) = map.get(name) {
        return id;
    }
    let id = obj.add_section(name.to_vec(), kind);
    section_ids.insert(id);
    obj.ensure_custom_data_flags(id);
    map.insert(name.to_vec(), id);
    id
}

fn get_or_create_coff_custom_section<B: CoffBackend>(
    obj: &mut B,
    map: &mut FxHashMap<Vec<u8>, B::SecId>,
    section_ids: &mut FxHashSet<B::SecId>,
    name: &[u8],
    kind: ObjSectionKind,
    characteristics: u32,
) -> B::SecId {
    if let Some(&id) = map.get(name) {
        return id;
    }
    let id = obj.add_section(name.to_vec(), kind);
    section_ids.insert(id);
    obj.set_section_characteristics(id, characteristics);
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
        | SectionKind::DataRelRo
        | SectionKind::InitArray
        | SectionKind::FiniArray => (".rdata", ObjSectionKind::ReadOnlyData),
        SectionKind::Bss => (".bss", ObjSectionKind::UninitializedData),
        SectionKind::TlsData | SectionKind::TlsBss => (".tls$", ObjSectionKind::Tls),
        _ => (".data", ObjSectionKind::Data),
    }
}

fn resolve_sym<SymId: Copy>(
    map: &FxHashMap<ObjSymbolId, SymId>,
    id: ObjSymbolId,
) -> Result<SymId, ObjectError> {
    map.get(&id).copied().ok_or_else(|| {
        ObjectError::UnresolvedSymbol {
            symbol: id,
            context: "COFF relocation emission".into(),
        }
    })
}

#[cfg(test)]
#[path = "coff_tests.rs"]
mod tests;
