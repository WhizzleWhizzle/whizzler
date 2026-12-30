#[allow(unused_imports)]
use std::collections::{HashSet, VecDeque};
#[allow(unused_imports)]
use std::fs;
#[allow(unused_imports)]
use std::path::{Path, PathBuf};
#[allow(unused_imports)]
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
#[allow(unused_imports)]
use std::sync::{Arc, Mutex, OnceLock, RwLock};

#[allow(unused_imports)]
use rustc_hash::{FxHashMap, FxHashSet};
#[allow(unused_imports)]
use wz_ir::{
    AsmOperandKind, BlockId, CallTarget, DataId, DataObject as IrDataObject,
    DataReloc as IrDataReloc, DataRelocKind as IrDataRelocKind, DataSection as IrDataSection,
    EhAux, EhClause, FuncEntry, FuncId, Function as IrFunction, FunctionMeta as IrFunctionMeta,
    GlobalRef, InstFlags, Linkage as IrLinkage, Module as IrModule, Opcode,
    Signature as IrSignature, Visibility as IrVisibility, encode_module, print_module,
    verify_module,
};
#[allow(unused_imports)]
use wz_obj::{
    DataObject as ObjDataObject, DebugFile, DebugFormat, DebugInfo as ObjDebugInfo, DebugVariable,
    DefinedFunction as ObjDefinedFunction, DwarfVersion, LineEntry, Linkage as ObjLinkage,
    ObjSymbolId, ObjectModule, ObjectOptions, RelocKind, Relocation as ObjRelocation, SectionKind,
    SymbolAlias as ObjSymbolAlias, SymbolDecl, SymbolKind, Visibility as ObjVisibility,
};
#[allow(unused_imports)]
use wz_opt::passes::mono_cache::{
    self, CachedCfiOp, CachedFunclet, CachedItaniumAction, CachedItaniumCallSite,
    CachedItaniumLsda, CachedMachineBody, CachedMsvcHandlerType, CachedMsvcIpToStateEntry,
    CachedMsvcSehFuncInfo, CachedMsvcTryBlockMapEntry, CachedMsvcUnwindMapEntry, CachedUnwind,
    CachedWin64UnwindCode, CachedWin64UnwindOp, ConcreteSymbolKind, DebugInfoMode,
    MonoCacheContext, RelocTarget, RelocTemplate, WFC6_NS_MONO_BODY, WireRelocKind,
};
#[allow(unused_imports)]
use wz_runtime::content_cache::{ContentCache, DEFAULT_RAM_LRU_BYTES, MAX_SNAPSHOT_BYTES};
#[allow(unused_imports)]
use wz_target::{Abi, Arch, ObjectFormat, OptLevel, Os, TargetSpec};

#[allow(unused_imports)]
use crate::module::{CoreDebugUnitInfo as DebugUnitInfo, CoreModule as WzModule, DebugInstLoc};
#[allow(unused_imports)]
use crate::lto::gc_unreachable_thin_clones;
#[allow(unused_imports)]
use super::*;


/// Demotes `AvailableExternally` function definitions and aliases (kept alive through
/// `wz-opt` solely for cross-CGU inlining) into external declarations in place and GCs
/// any unreachable ThinLTO helper clones, while keeping `AvailableExternally` `.rodata`
/// `DataObject` bytes intact so late passes (`ScanUnrollPass`, `InstCombinePass`,
/// `ByteReductionsPass`, `GvnPass`) can optimize against them before backend emission.
///
/// `FuncId` indices in `module.func_index` are preserved in place so no IR operands
/// or data relocations need to be rewritten.
pub(crate) fn demote_available_externally_funcs_in_place(module: &mut IrModule) {
    let _ = demote_available_externally_funcs_with_remap(module);
}

fn demote_available_externally_funcs_with_remap(module: &mut IrModule) -> Option<Vec<FuncId>> {
    let has_avail_fn = module
        .functions
        .iter()
        .any(|f| f.meta.linkage == IrLinkage::AvailableExternally);
    let has_avail_alias = module
        .aliases
        .iter()
        .any(|a| a.linkage == IrLinkage::AvailableExternally);
    let has_thin_clones = module
        .functions
        .iter()
        .any(|f| f.name.starts_with(crate::lto::THIN_CLONED_FN_PREFIX));
    if !has_avail_fn && !has_avail_alias && !has_thin_clones {
        return None;
    }

    if has_avail_fn || has_avail_alias {
        let old_funcs = std::mem::take(&mut module.functions);
        let mut new_funcs = Vec::with_capacity(old_funcs.len());
        let mut fi_map: Vec<Option<u32>> = vec![None; old_funcs.len()];

        for (old_fi, func) in old_funcs.into_iter().enumerate() {
            if func.meta.linkage == IrLinkage::AvailableExternally {
                let ext_idx = module.extern_funcs.len() as u32;
                let fid = func.id;
                module.extern_funcs.push(wz_ir::ExternFunc {
                    id: fid,
                    name: func.name,
                    sig: func.sig,
                    linkage: IrLinkage::External,
                    visibility: func.meta.visibility,
                    import_module: None,
                });
                module.func_index[fid.index()] = FuncEntry::Extern(ext_idx);
            } else {
                let new_fi = new_funcs.len() as u32;
                fi_map[old_fi] = Some(new_fi);
                new_funcs.push(func);
            }
        }
        for entry in &mut module.func_index {
            if let FuncEntry::Defined(old_fi) = *entry
                && let Some(new_fi) = fi_map[old_fi as usize]
            {
                *entry = FuncEntry::Defined(new_fi);
            }
        }
        module.functions = new_funcs;
        module
            .aliases
            .retain(|a| a.linkage != IrLinkage::AvailableExternally);
    }
    if has_thin_clones {
        crate::lto::gc_unreachable_thin_clones_with_remap(module)
    } else {
        None
    }
}

fn remap_func_meta_tables(
    f_map: &[FuncId],
    fn_link_sections: &mut FxHashMap<FuncId, String>,
    fn_aligns: &mut FxHashMap<FuncId, u32>,
    dllimport_funcs: &mut FxHashSet<FuncId>,
    dllexport_funcs: &mut FxHashSet<FuncId>,
) {
    let map_fid = |fid: FuncId| -> Option<FuncId> {
        f_map.get(fid.index()).copied().filter(|nf| nf.is_valid())
    };
    if !fn_link_sections.is_empty() {
        let old = std::mem::take(fn_link_sections);
        for (fid, sec) in old {
            if let Some(nf) = map_fid(fid) {
                fn_link_sections.insert(nf, sec);
            }
        }
    }
    if !fn_aligns.is_empty() {
        let old = std::mem::take(fn_aligns);
        for (fid, align) in old {
            if let Some(nf) = map_fid(fid) {
                fn_aligns.insert(nf, align);
            }
        }
    }
    if !dllimport_funcs.is_empty() {
        let old = std::mem::take(dllimport_funcs);
        for fid in old {
            if let Some(nf) = map_fid(fid) {
                dllimport_funcs.insert(nf);
            }
        }
    }
    if !dllexport_funcs.is_empty() {
        let old = std::mem::take(dllexport_funcs);
        for fid in old {
            if let Some(nf) = map_fid(fid) {
                dllexport_funcs.insert(nf);
            }
        }
    }
}

pub(crate) fn demote_available_externally_funcs_for_module(module: &mut WzModule) {
    if let Some(f_map) = demote_available_externally_funcs_with_remap(&mut module.ir) {
        remap_func_meta_tables(
            &f_map,
            &mut module.fn_link_sections,
            &mut module.fn_aligns,
            &mut module.dllimport_funcs,
            &mut module.dllexport_funcs,
        );
    }
}

pub(crate) fn demote_available_externally_for_module(module: &mut WzModule) {
    demote_available_externally_funcs_for_module(module);
    demote_available_externally_data_in_place(&mut module.ir);
}

pub(crate) fn demote_available_externally_for_ir_meta(
    ir: &mut IrModule,
    meta: &mut crate::pre_lto::WzModuleMeta,
) {
    if let Some(f_map) = demote_available_externally_funcs_with_remap(ir) {
        remap_func_meta_tables(
            &f_map,
            &mut meta.fn_link_sections,
            &mut meta.fn_aligns,
            &mut meta.dllimport_funcs,
            &mut meta.dllexport_funcs,
        );
    }
    demote_available_externally_data_in_place(ir);
}

fn demote_available_externally_data_in_place(module: &mut IrModule) {
    for d in &mut module.data_objects {
        if d.linkage == IrLinkage::AvailableExternally
            && !matches!(
                d.section,
                IrDataSection::InitArray | IrDataSection::PgoCnt | IrDataSection::PgoMeta
            )
        {
            d.bytes.clear();
            d.relocs.clear();
            d.linkage = IrLinkage::External;
        }
    }
}

/// Demotes all `AvailableExternally` functions, aliases, and `.rodata` `DataObject`s
/// into external declarations in place and GCs any unreachable ThinLTO helper clones
/// so zero duplicate definitions are ever emitted into the output object file.
pub(crate) fn demote_available_externally_in_place(module: &mut IrModule) {
    demote_available_externally_funcs_in_place(module);
    demote_available_externally_data_in_place(module);
}

/// Read-only check matching `crate::lto::gc_unreachable_thin_clones` so
/// `demote_available_externally(&IrModule)` avoids cloning `module` when all
/// remaining ThinLTO helper clones are reachable.
pub(crate) fn has_unreachable_thin_clones(module: &IrModule) -> bool {
    let prefix = crate::lto::THIN_CLONED_FN_PREFIX;
    let mut reachable: FxHashSet<wz_ir::FuncId> = FxHashSet::default();
    let mut work: std::collections::VecDeque<wz_ir::FuncId> = std::collections::VecDeque::new();
    let enqueue = |fid: wz_ir::FuncId,
                   reachable: &mut FxHashSet<wz_ir::FuncId>,
                   work: &mut std::collections::VecDeque<wz_ir::FuncId>| {
        if reachable.insert(fid) {
            work.push_back(fid);
        }
    };

    for f in &module.functions {
        if !f.name.starts_with(prefix) {
            enqueue(f.id, &mut reachable, &mut work);
        }
    }
    for d in &module.data_objects {
        for r in &d.relocs {
            if let GlobalRef::Func(fid) = r.target {
                enqueue(fid, &mut reachable, &mut work);
            }
        }
    }
    for a in &module.aliases {
        enqueue(a.target, &mut reachable, &mut work);
    }

    while let Some(fid) = work.pop_front() {
        let Some(FuncEntry::Defined(fi)) = module.func_index.get(fid.index()).copied() else {
            continue;
        };
        let f = &module.functions[fi as usize];
        if let Some(pers) = f.meta.personality {
            enqueue(pers, &mut reachable, &mut work);
        }
        for eh in &f.aux_eh {
            if let wz_ir::EhAux::LandingPad {
                personality,
                clauses,
                ..
            } = eh
            {
                enqueue(*personality, &mut reachable, &mut work);
                for clause in clauses {
                    match *clause {
                        wz_ir::EhClause::Catch(GlobalRef::Func(tfid)) => {
                            enqueue(tfid, &mut reachable, &mut work);
                        }
                        wz_ir::EhClause::Filter(ref gs) => {
                            for &g in gs {
                                if let GlobalRef::Func(tfid) = g {
                                    enqueue(tfid, &mut reachable, &mut work);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        for asm in &f.aux_asm {
            for op in &asm.operands {
                if let wz_ir::AsmOperandKind::Sym(GlobalRef::Func(tfid)) = *op {
                    enqueue(tfid, &mut reachable, &mut work);
                }
            }
        }
        for bi in 0..f.blocks.len() {
            for iid in f.block_insts(wz_ir::BlockId::from_usize(bi)) {
                let inst = f.insts[iid.index()];
                if inst.op == wz_ir::Opcode::AddrOfGlobal
                    && inst.ops_len == 1
                    && inst.flags.contains(wz_ir::InstFlags::GLOBAL_IS_FUNC)
                {
                    let raw = f.operand_pool[inst.ops_start as usize];
                    enqueue(wz_ir::FuncId::new(raw), &mut reachable, &mut work);
                }
            }
        }
        for call in &f.aux_calls {
            if let wz_ir::CallTarget::Direct(tfid) = call.target {
                enqueue(tfid, &mut reachable, &mut work);
            }
        }
    }

    module
        .functions
        .iter()
        .any(|f| f.name.starts_with(prefix) && !reachable.contains(&f.id))
}

pub(crate) fn demote_available_externally<'a>(module: &'a IrModule) -> std::borrow::Cow<'a, IrModule> {
    let has_avail_fn = module
        .functions
        .iter()
        .any(|f| f.meta.linkage == IrLinkage::AvailableExternally);
    let has_avail_alias = module
        .aliases
        .iter()
        .any(|a| a.linkage == IrLinkage::AvailableExternally);
    let has_avail_data = module
        .data_objects
        .iter()
        .any(|d| d.linkage == IrLinkage::AvailableExternally);
    let has_thin_clones = module
        .functions
        .iter()
        .any(|f| f.name.starts_with(crate::lto::THIN_CLONED_FN_PREFIX));
    if !has_avail_fn
        && !has_avail_alias
        && !has_avail_data
        && (!has_thin_clones || !has_unreachable_thin_clones(module))
    {
        return std::borrow::Cow::Borrowed(module);
    }

    let mut cloned = module.clone();
    demote_available_externally_in_place(&mut cloned);
    std::borrow::Cow::Owned(cloned)
}

/// Object symbol ids assigned to a module's functions and data objects, handed to a
/// machine backend so its relocations name the same symbols as the object module.
#[derive(Clone, Debug)]
pub struct ObjectSymbolMap {
    /// Object symbol id of each `FuncId` (by index).
    pub func_syms: Vec<u32>,
    /// Object symbol id of each `DataId` (by index).
    pub data_syms: Vec<u32>,
    /// `true` for data objects declared as undefined imports (`extern static`).
    pub extern_data: Vec<bool>,
    /// COFF `__imp_<name>` IAT symbol id for each `dllimport` external function.
    pub dllimport_imp_func_syms: FxHashMap<FuncId, u32>,
    /// COFF `__imp_<name>` IAT symbol id for each `dllimport` external data global.
    pub dllimport_imp_data_syms: FxHashMap<DataId, u32>,
    /// First unused symbol id (backend helper symbols are allocated from here).
    pub first_free_sym: u32,
}

/// Machine code of one defined function.
#[derive(Clone, Debug, Default)]
pub struct MachineFunctionCode {
    pub bytes: Vec<u8>,
    pub align: u32,
    pub relocs: Vec<ObjRelocation>,
    pub unwind: Option<wz_obj::UnwindRecord>,
    pub line_entries: Vec<LineEntry>,
    pub local_vars: Vec<DebugVariable>,
    pub section_override: Option<String>,
    pub comdat: Option<String>,
}

/// Machine code for a whole module.
#[derive(Clone, Debug, Default)]
pub struct MachineModuleCode {
    /// Indexed by `FuncId` index; `Some` for every defined function.
    pub functions: Vec<Option<MachineFunctionCode>>,
    /// Additional undefined symbols referenced by the code (runtime helpers).
    pub extra_externs: Vec<SymbolDecl>,
    /// Outlined machine-level functions emitted directly into the object module
    /// (e.g. Windows MSVC SEH `?catch$N`/`?dtor$N` funclets and outlined cold tails).
    pub extra_functions: Vec<ObjDefinedFunction>,
    /// Functions assembled from module-level `global_asm!` blocks. Entries whose
    /// `symbol.id` matches an existing `obj.extern_symbols` entry promote that
    /// declaration in-place so intra-object calls resolve directly to the defined body.
    pub global_asm_functions: Vec<ObjDefinedFunction>,
    /// Static data objects and zero-byte section anchors assembled from `global_asm!` blocks.
    pub global_asm_data: Vec<ObjDataObject>,
    /// Symbol IDs from `global_asm!` that must be added to `obj.retained_symbols`
    /// (`no_dead_strip` on Mach-O, `SHF_GNU_RETAIN` on ELF).
    pub global_asm_retained: Vec<ObjSymbolId>,
    /// Existing IR extern symbol IDs marked `.weak`/`.weak_reference` by `global_asm!`.
    pub global_asm_weak_externs: Vec<ObjSymbolId>,
}

/// Callback producing machine code once object symbol ids are assigned.
pub type MachineCodeGen<'a> = &'a dyn Fn(&ObjectSymbolMap) -> Result<MachineModuleCode, String>;

/// Shared object-module construction for every emitter using default [`EmitOptions`]:
/// symbol ids (functions `0..n`, then data objects), unique linker names, extern
/// function/data declarations, data sections/relocations, and any outlined
/// [`MachineModuleCode::extra_functions`]. Defined function bodies come from `code`
/// (a machine backend) or are trap stubs when `code` is `None`.
pub fn build_object_module_with_code(
    module: &IrModule,
    extern_data: &FxHashSet<DataId>,
    target: &TargetSpec,
    code: Option<MachineCodeGen<'_>>,
) -> Result<ObjectModule, String> {
    build_object_module_with_options(
        module,
        extern_data,
        target,
        &EmitOptions::default(),
        code,
    )
}

/// Optional `#[link_section]`, `#[align]`, static alias, `#[used]`, and DLL storage-class
/// metadata forwarded from [`WzModule`].
pub(crate) struct WzLinkMeta<'a> {
    fn_link_sections: &'a rustc_hash::FxHashMap<wz_ir::FuncId, String>,
    data_link_sections: &'a rustc_hash::FxHashMap<DataId, String>,
    fn_aligns: &'a rustc_hash::FxHashMap<wz_ir::FuncId, u32>,
    pub(crate) data_aliases: &'a [(DataId, DataId, IrLinkage, IrVisibility)],
    used_symbols: &'a [String],
    pub(crate) dllimport_funcs: &'a FxHashSet<FuncId>,
    pub(crate) dllimport_data: &'a FxHashSet<DataId>,
    pub(crate) dllexport_funcs: &'a FxHashSet<FuncId>,
    pub(crate) dllexport_data: &'a FxHashSet<DataId>,
    pub(crate) dllexport_func_aliases: &'a FxHashSet<String>,
}

impl<'a> WzLinkMeta<'a> {
    pub(crate) fn from_module(module: &'a WzModule) -> Self {
        Self {
            fn_link_sections: &module.fn_link_sections,
            data_link_sections: &module.data_link_sections,
            fn_aligns: &module.fn_aligns,
            data_aliases: &module.data_aliases,
            used_symbols: &module.used_symbols,
            dllimport_funcs: &module.dllimport_funcs,
            dllimport_data: &module.dllimport_data,
            dllexport_funcs: &module.dllexport_funcs,
            dllexport_data: &module.dllexport_data,
            dllexport_func_aliases: &module.dllexport_func_aliases,
        }
    }
}

/// Shared object-module construction honoring [`EmitOptions::object_options`].
pub fn build_object_module_with_options(
    module: &IrModule,
    extern_data: &FxHashSet<DataId>,
    target: &TargetSpec,
    opts: &EmitOptions,
    code: Option<MachineCodeGen<'_>>,
) -> Result<ObjectModule, String> {
    build_object_module_with_meta(module, extern_data, target, opts, code, None)
}

pub(crate) fn is_c_string_rodata(
    section: IrDataSection,
    writable: bool,
    has_relocs: bool,
    align: u32,
    bytes: &[u8],
    is_anon_rodata: bool,
    has_section_override: bool,
) -> bool {
    section == IrDataSection::Rodata
        && !writable
        && !has_relocs
        && is_anon_rodata
        && align <= 1
        && !has_section_override
        && !bytes.is_empty()
        && bytes.last() == Some(&0)
        && !bytes[..bytes.len() - 1].contains(&0)
}

pub(crate) fn is_safe_anon_rodata_name(name: &str) -> bool {
    name.starts_with("__wz_str_")
        || name.starts_with("__wz_rodata_")
        || name.starts_with("__wz_lut_")
        || name.starts_with("__wz_typeid_")
        || name.starts_with("__wz_vtable_")
        || name.starts_with("__wz_thin_ro_")
        || name.starts_with("__wz_sro_")
        || name.starts_with("__wz_shrod_")
        || name.starts_with("anon.")
        || name.starts_with(".L")
}

/// Canonical linker-symbol lookup key normalizing leading underscores and Mach-O's
/// implicit `_` prefix so non-colliding lookups/inserts borrow `&str` with zero heap
/// allocations.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct LinkerNameKey<'a> {
    leading_underscores: usize,
    rest: std::borrow::Cow<'a, str>,
}

impl<'a> LinkerNameKey<'a> {
    #[inline]
    fn from_raw(raw: &'a str, format: ObjectFormat) -> Self {
        let (stripped, verbatim) = match raw.strip_prefix('\x01') {
            Some(r) => (r, true),
            None => (raw, false),
        };
        let prefix = usize::from(format == ObjectFormat::MachO && !verbatim);
        let leading = stripped.bytes().take_while(|&b| b == b'_').count();
        Self {
            leading_underscores: prefix + leading,
            rest: std::borrow::Cow::Borrowed(&stripped[leading..]),
        }
    }

    #[inline]
    fn from_owned(raw: String, format: ObjectFormat) -> Self {
        let (verbatim, strip_len) = match raw.as_bytes().first() {
            Some(b'\x01') => (true, 1usize),
            _ => (false, 0usize),
        };
        let prefix = usize::from(format == ObjectFormat::MachO && !verbatim);
        let leading = raw.as_bytes()[strip_len..]
            .iter()
            .take_while(|&&b| b == b'_')
            .count();
        let mut rest = raw;
        let drain_len = strip_len + leading;
        if drain_len > 0 {
            rest.drain(..drain_len);
        }
        Self {
            leading_underscores: prefix + leading,
            rest: std::borrow::Cow::Owned(rest),
        }
    }

    #[inline]
    fn from_linker_name(lname: String) -> Self {
        let leading = lname.bytes().take_while(|&b| b == b'_').count();
        let mut rest = lname;
        if leading > 0 {
            rest.drain(..leading);
        }
        Self {
            leading_underscores: leading,
            rest: std::borrow::Cow::Owned(rest),
        }
    }
}

/// Whether a foreign symbol with this linkage may be missing.
fn is_weak_linkage(linkage: IrLinkage) -> bool {
    matches!(
        linkage,
        IrLinkage::WeakAny | IrLinkage::WeakOdr | IrLinkage::LinkOnceAny | IrLinkage::LinkOnceOdr
    )
}

pub(crate) fn make_unique_linker_name<'a>(
    raw: &'a str,
    seen: &mut FxHashSet<LinkerNameKey<'a>>,
    format: ObjectFormat,
    fallback_prefix: &str,
    id: u32,
) -> String {
    if !raw.is_empty() && !raw.as_bytes().contains(&0) {
        let key = LinkerNameKey::from_raw(raw, format);
        if seen.insert(key) {
            return raw.to_owned();
        }
        let mut n = 1u32;
        loop {
            let cand = format!("{raw}__wzdup{n}");
            if seen.insert(LinkerNameKey::from_owned(cand.clone(), format)) {
                return cand;
            }
            n += 1;
        }
    }
    let base = if raw.is_empty() {
        format!("{fallback_prefix}_{id}")
    } else {
        raw.replace('\0', "_")
    };
    if seen.insert(LinkerNameKey::from_owned(base.clone(), format)) {
        return base;
    }
    let mut n = 1u32;
    loop {
        let cand = format!("{base}__wzdup{n}");
        if seen.insert(LinkerNameKey::from_owned(cand.clone(), format)) {
            return cand;
        }
        n += 1;
    }
}

pub(crate) fn build_object_module_with_meta(
    module: &IrModule,
    extern_data: &FxHashSet<DataId>,
    target: &TargetSpec,
    opts: &EmitOptions,
    code: Option<MachineCodeGen<'_>>,
    wz_meta: Option<&WzLinkMeta<'_>>,
) -> Result<ObjectModule, String> {
    let used_set: FxHashSet<&str> = wz_meta
        .map(|m| m.used_symbols.iter().map(String::as_str).collect())
        .unwrap_or_default();
    let mut obj = ObjectModule::new(*target);
    obj.options = opts.object_options;

    let obj_fmt = target.object_format();
    let mut next_sym_id: u32 = 0;
    let mut alloc_id = || -> ObjSymbolId {
        let id = ObjSymbolId(next_sym_id);
        next_sym_id += 1;
        id
    };

    let mut seen_linker_names: FxHashSet<LinkerNameKey<'_>> = FxHashSet::with_capacity_and_hasher(
        module.func_index.len() + module.data_objects.len(),
        Default::default(),
    );
    let mut func_sym_ids: Vec<ObjSymbolId> = vec![ObjSymbolId(0); module.func_index.len()];
    let mut data_sym_ids: Vec<ObjSymbolId> = vec![ObjSymbolId(0); module.data_objects.len()];

    let make_unique_name = make_unique_linker_name;

    // 1. Assign ObjSymbolIds for all functions (defined & external).
    for (idx, entry) in module.func_index.iter().enumerate() {
        let id = alloc_id();
        func_sym_ids[idx] = id;
        if let FuncEntry::Extern(ei) = *entry {
            let ext = &module.extern_funcs[ei as usize];
            let name = make_unique_name(
                &ext.name,
                &mut seen_linker_names,
                obj_fmt,
                "__wz_extfn",
                id.0,
            );
            let is_weak = matches!(ext.linkage, IrLinkage::WeakOdr | IrLinkage::LinkOnceOdr);
            let linkage = if is_weak {
                ObjLinkage::ExternalWeak
            } else {
                ObjLinkage::External
            };
            obj.extern_symbols.push(SymbolDecl {
                id,
                name,
                linkage,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Function,
                weak_import: is_weak,
                verbatim_name: false,
            });
        }
    }

    // 2. Assign ObjSymbolIds for all data objects and function aliases.
    for (idx, _d) in module.data_objects.iter().enumerate() {
        data_sym_ids[idx] = alloc_id();
    }
    let alias_sym_ids: Vec<ObjSymbolId> = (0..module.aliases.len()).map(|_| alloc_id()).collect();

    let is_extern_data = |idx: usize| -> bool {
        let did = DataId::from_usize(idx);
        extern_data.contains(&did)
            || module.data_objects[idx].linkage == IrLinkage::AvailableExternally
    };
    let data_alias_map: FxHashMap<DataId, (DataId, IrLinkage, IrVisibility)> = wz_meta
        .map(|m| {
            m.data_aliases
                .iter()
                .map(|&(alias_did, target_did, link, vis)| (alias_did, (target_did, link, vis)))
                .collect()
        })
        .unwrap_or_default();

    // 2a. A foreign static may name a function of the module, which then shares its symbol. A weak
    //     static makes the symbol of a foreign function weak too.
    let own_data_syms = data_sym_ids.first().copied().zip(data_sym_ids.last().copied());
    let mut names_function = vec![false; module.data_objects.len()];
    let mut foreign_statics: FxHashMap<LinkerNameKey<'_>, Vec<usize>> = FxHashMap::default();
    for (idx, d) in module.data_objects.iter().enumerate() {
        let is_alias = data_alias_map.get(&DataId(idx as u32)).is_some_and(|&(target_did, _, _)| {
            target_did.index() < module.data_objects.len() && !is_extern_data(target_did.index())
        });
        if is_extern_data(idx) && !is_alias && d.section != IrDataSection::Tls && !d.name.is_empty() {
            foreign_statics.entry(LinkerNameKey::from_raw(&d.name, obj_fmt)).or_default().push(idx);
        }
    }
    if !foreign_statics.is_empty() {
        let functions = module.func_index.iter().zip(&func_sym_ids).map(|(entry, &id)| match *entry {
            FuncEntry::Defined(fi) => (module.functions[fi as usize].name.as_str(), id),
            FuncEntry::Extern(ei) => (module.extern_funcs[ei as usize].name.as_str(), id),
        });
        let aliases = module.aliases.iter().zip(&alias_sym_ids).map(|(alias, &id)| (alias.name.as_str(), id));
        for (name, id) in functions.chain(aliases) {
            let Some(statics) = foreign_statics.remove(&LinkerNameKey::from_raw(name, obj_fmt)) else {
                continue;
            };
            for idx in statics {
                names_function[idx] = true;
                data_sym_ids[idx] = id;
                if is_weak_linkage(module.data_objects[idx].linkage)
                    && let Some(function) = obj.extern_symbols.iter_mut().find(|symbol| symbol.id == id)
                {
                    function.linkage = ObjLinkage::ExternalWeak;
                    function.weak_import = true;
                }
            }
        }
    }

    // 2b. On PE/COFF, synthesize paired `__imp_<linker_name>` IAT extern symbols (`SymbolKind::Data`)
    //     for `dllimport` functions and external data globals so machine codegen indirects through
    //     the IAT while keeping the original bare symbol IDs intact when referenced (e.g. by static
    //     relocations) and pruning unreferenced bare imports before COFF emission.
    let mut dllimport_imp_func_syms: FxHashMap<FuncId, u32> = FxHashMap::default();
    let mut dllimport_imp_data_syms: FxHashMap<DataId, u32> = FxHashMap::default();
    let mut bare_dllimport_ids: FxHashSet<ObjSymbolId> = FxHashSet::default();
    if obj_fmt == ObjectFormat::Coff
        && let Some(meta) = wz_meta
        && (!meta.dllimport_funcs.is_empty() || !meta.dllimport_data.is_empty())
    {
        let is_defined_data_alias = |idx: usize| -> bool {
            data_alias_map
                .get(&DataId(idx as u32))
                .is_some_and(|&(target_did, _, _)| {
                    target_did.index() < module.data_objects.len()
                        && !is_extern_data(target_did.index())
                })
        };
        let find_existing_imp_sym = |imp_name: &str, externs: &[SymbolDecl]| -> Option<ObjSymbolId> {
            if let Some(id) = externs
                .iter()
                .find(|ext| ext.linker_name(ObjectFormat::Coff) == imp_name)
                .map(|ext| ext.id)
            {
                return Some(id);
            }
            (0..module.data_objects.len())
                .find(|&j| {
                    is_extern_data(j)
                        && !is_defined_data_alias(j)
                        && module.data_objects[j]
                            .name
                            .strip_prefix('\x01')
                            .unwrap_or(&module.data_objects[j].name)
                            == imp_name
                })
                .map(|j| data_sym_ids[j])
        };

        for (idx, entry) in module.func_index.iter().enumerate() {
            let FuncEntry::Extern(_) = *entry else {
                continue;
            };
            let fid = FuncId(idx as u32);
            if !meta.dllimport_funcs.contains(&fid) {
                continue;
            }
            let bare_id = func_sym_ids[idx];
            let Some((raw_name, linkage, weak_import)) = obj
                .extern_symbols
                .iter()
                .find(|ext| ext.id == bare_id)
                .map(|ext| {
                    (
                        ext.raw_name_and_verbatim().0.to_owned(),
                        ext.linkage,
                        ext.weak_import,
                    )
                })
            else {
                continue;
            };
            if raw_name.starts_with("__imp_") {
                dllimport_imp_func_syms.insert(fid, bare_id.0);
                continue;
            }
            let imp_name = format!("__imp_{raw_name}");
            let imp_id = if let Some(existing) = find_existing_imp_sym(&imp_name, &obj.extern_symbols)
            {
                existing
            } else {
                let id = alloc_id();
                seen_linker_names.insert(LinkerNameKey::from_linker_name(imp_name.clone()));
                obj.extern_symbols.push(SymbolDecl {
                    id,
                    name: imp_name,
                    linkage,
                    visibility: ObjVisibility::Default,
                    kind: SymbolKind::Data,
                    weak_import,
                    verbatim_name: true,
                });
                id
            };
            dllimport_imp_func_syms.insert(fid, imp_id.0);
            bare_dllimport_ids.insert(bare_id);
        }

        for (idx, d) in module.data_objects.iter().enumerate() {
            let did = DataId(idx as u32);
            if !meta.dllimport_data.contains(&did)
                || !is_extern_data(idx)
                || is_defined_data_alias(idx)
                || d.section == IrDataSection::Tls
            {
                continue;
            }
            let raw_name = d.name.strip_prefix('\x01').unwrap_or(&d.name);
            if raw_name.is_empty() || raw_name.as_bytes().contains(&0) {
                continue;
            }
            let bare_id = data_sym_ids[idx];
            if raw_name.starts_with("__imp_") {
                dllimport_imp_data_syms.insert(did, bare_id.0);
                continue;
            }
            let imp_name = format!("__imp_{raw_name}");
            let imp_id = if let Some(existing) = find_existing_imp_sym(&imp_name, &obj.extern_symbols)
            {
                existing
            } else {
                let is_weak = matches!(
                    d.linkage,
                    IrLinkage::WeakAny
                        | IrLinkage::WeakOdr
                        | IrLinkage::LinkOnceAny
                        | IrLinkage::LinkOnceOdr
                );
                let linkage = if is_weak {
                    ObjLinkage::ExternalWeak
                } else {
                    ObjLinkage::External
                };
                let id = alloc_id();
                seen_linker_names.insert(LinkerNameKey::from_linker_name(imp_name.clone()));
                obj.extern_symbols.push(SymbolDecl {
                    id,
                    name: imp_name,
                    linkage,
                    visibility: ObjVisibility::Default,
                    kind: SymbolKind::Data,
                    weak_import: is_weak,
                    verbatim_name: true,
                });
                id
            };
            dllimport_imp_data_syms.insert(did, imp_id.0);
            bare_dllimport_ids.insert(bare_id);
        }
    }

    // 3a. Machine code (when a machine backend supplies it) keyed by the symbol ids
    //     assigned above. Extra backend symbols (`extra_externs`, `extra_functions`)
    //     are validated and appended after steps 3–4 so they can never collide with
    //     or silently mangle defined IR symbol names.
    let first_free_sym = next_sym_id;
    let mut machine = match code {
        Some(gen_code) => {
            let map = ObjectSymbolMap {
                func_syms: func_sym_ids.iter().map(|s| s.0).collect(),
                data_syms: data_sym_ids.iter().map(|s| s.0).collect(),
                extern_data: (0..module.data_objects.len()).map(is_extern_data).collect(),
                dllimport_imp_func_syms,
                dllimport_imp_data_syms,
                first_free_sym,
            };
            Some(gen_code(&map)?)
        }
        None => None,
    };

    // 3. Emit defined function symbols. Without machine code each body is a single
    //    trapping instruction (IR-only skeleton: executing it must never appear to
    //    succeed).
    let stub_bytes: Vec<u8> = match target.arch {
        Arch::AArch64 => 0xD43E_0000u32.to_le_bytes().to_vec(), // `brk #0xf000`
        Arch::X86_64 => vec![0x0F, 0x0B],                       // `ud2`
        Arch::Wasm32 => vec![0x00],                             // `unreachable`
    };
    let fn_align = match target.arch {
        Arch::AArch64 => 4,
        Arch::X86_64 => 16,
        Arch::Wasm32 => 1,
    };

    for (idx, entry) in module.func_index.iter().enumerate() {
        let FuncEntry::Defined(fi) = *entry else {
            continue;
        };
        let func = &module.functions[fi as usize];
        let id = func_sym_ids[idx];
        let name =
            make_unique_name(&func.name, &mut seen_linker_names, obj_fmt, "__wz_fn", id.0);
        let (linkage, visibility) =
            map_defined_linkage_visibility(func.meta.linkage, func.meta.visibility);
        let body = machine
            .as_mut()
            .and_then(|mc| mc.functions.get_mut(idx).and_then(Option::take));
        if machine.is_some() && body.is_none() {
            return Err(format!(
                "wz-mir: machine backend produced no code for defined function `{}`",
                func.name
            ));
        }
        let mc_fn = match body {
            Some(b) => b,
            None => MachineFunctionCode {
                bytes: stub_bytes.clone(),
                align: fn_align,
                ..MachineFunctionCode::default()
            },
        };
        let comdat = mc_fn.comdat.or_else(|| {
            if obj_fmt == ObjectFormat::Coff && linkage == ObjLinkage::Weak {
                // PE/COFF lacks weak defined symbols; COMDAT `SELECT_ANY` is required
                // so `link.exe` deduplicates weak/linkonce functions across CGUs.
                Some(name.clone())
            } else {
                None
            }
        });
        let section_override = mc_fn.section_override.or_else(|| {
            wz_meta.and_then(|m| m.fn_link_sections.get(&wz_ir::FuncId(idx as u32)).cloned())
        });
        let explicit_align = wz_meta
            .and_then(|m| m.fn_aligns.get(&wz_ir::FuncId(idx as u32)).copied())
            .unwrap_or(1)
            .next_power_of_two()
            .min(4096);
        let align = mc_fn.align.max(explicit_align);
        if used_set.contains(func.name.as_str()) {
            obj.retained_symbols.push(id);
        }
        if wz_meta.is_some_and(|m| m.dllexport_funcs.contains(&FuncId(idx as u32))) {
            obj.dllexport_symbols.push(id);
        }
        obj.functions.push(ObjDefinedFunction {
            symbol: SymbolDecl {
                id,
                name,
                linkage,
                visibility,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            bytes: mc_fn.bytes,
            align,
            relocs: mc_fn.relocs,
            unwind: mc_fn.unwind,
            cold: func.meta.cold,
            address_significant: func.meta.address_significant,
            comdat,
            section_override,
            line_entries: mc_fn.line_entries,
            local_vars: mc_fn.local_vars,
        });
    }

    // 3b. Emit zero-byte function symbol aliases (e.g., from pre-late bisimulation ICF).
    for (idx, alias) in module.aliases.iter().enumerate() {
        let id = alias_sym_ids[idx];
        let target_sym = func_sym_ids[alias.target.index()];
        let name = make_unique_name(
            &alias.name,
            &mut seen_linker_names,
            obj_fmt,
            "__wz_alias",
            id.0,
        );
        let (linkage, visibility) =
            map_defined_linkage_visibility(alias.linkage, alias.visibility);
        if used_set.contains(alias.name.as_str()) {
            obj.retained_symbols.push(id);
        }
        if wz_meta.is_some_and(|m| m.dllexport_func_aliases.contains(&alias.name)) {
            obj.dllexport_symbols.push(id);
        }
        obj.function_aliases.push(ObjSymbolAlias {
            symbol: SymbolDecl {
                id,
                name,
                linkage,
                visibility,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            target: target_sym,
        });
    }

    // (extra_functions and extra_externs are validated & appended after step 4)

    // 4. Emit defined data objects & their pointer relocations (plus zero-byte EII data aliases).
    let abs64_reloc = match obj_fmt {
        ObjectFormat::Coff => RelocKind::CoffAddr64,
        ObjectFormat::Elf | ObjectFormat::MachO => RelocKind::Abs64,
        ObjectFormat::Wasm => {
            return Err(
                "wz-mir: ObjectFormat::Wasm must be emitted via WasmEmitter (`wz-wasm`), not wz-obj"
                    .to_owned(),
            );
        }
    };

    // Disqualify data objects targeted by `data_aliases` or non-zero-addend relocations
    // (e.g., const sub-slices, `as_ptr_range().end`, or wrapping pointer offsets) from
    // `SectionKind::RodataCString`: Mach-O `S_CSTRING_LITERALS` splits atoms at `\0` and
    // forbids non-local alias symbols or out-of-atom addends.
    let mut disallow_cstring = vec![false; module.data_objects.len()];
    for &(target_did, _, _) in data_alias_map.values() {
        if target_did.index() < disallow_cstring.len() {
            disallow_cstring[target_did.index()] = true;
        }
    }
    for d in &module.data_objects {
        for r in &d.relocs {
            if r.addend != 0
                && let GlobalRef::Data(did) = r.target
                && did.index() < disallow_cstring.len()
            {
                disallow_cstring[did.index()] = true;
            }
        }
    }
    if let Some((first_data_sym, last_data_sym)) = own_data_syms {
        let mark_fn_relocs = |relocs: &[ObjRelocation], disallow: &mut [bool]| {
            for r in relocs {
                if r.addend != 0
                    && r.symbol.0 >= first_data_sym.0
                    && r.symbol.0 <= last_data_sym.0
                {
                    let off = (r.symbol.0 - first_data_sym.0) as usize;
                    if data_sym_ids.get(off).copied() == Some(r.symbol) {
                        disallow[off] = true;
                    }
                }
            }
        };
        for f in &obj.functions {
            mark_fn_relocs(&f.relocs, &mut disallow_cstring);
        }
        if let Some(ref mc) = machine {
            for f in &mc.extra_functions {
                mark_fn_relocs(&f.relocs, &mut disallow_cstring);
            }
            for f in &mc.global_asm_functions {
                mark_fn_relocs(&f.relocs, &mut disallow_cstring);
            }
            for d in &mc.global_asm_data {
                mark_fn_relocs(&d.relocs, &mut disallow_cstring);
            }
        }
    }

    for (idx, d) in module.data_objects.iter().enumerate() {
        let id = data_sym_ids[idx];
        if let Some(&(target_did, alias_link, alias_vis)) = data_alias_map.get(&DataId(idx as u32))
            && target_did.index() < module.data_objects.len()
            && !is_extern_data(target_did.index())
        {
            let name = make_unique_name(
                &d.name,
                &mut seen_linker_names,
                obj_fmt,
                "__wz_data_alias",
                id.0,
            );
            let (linkage, visibility) = map_defined_linkage_visibility(alias_link, alias_vis);
            let sym_kind = if module.data_objects[target_did.index()].section == IrDataSection::Tls
            {
                SymbolKind::Tls
            } else {
                SymbolKind::Data
            };
            if wz_meta.is_some_and(|m| m.dllexport_data.contains(&DataId(idx as u32))) {
                obj.dllexport_symbols.push(id);
            }
            obj.data_aliases.push(ObjSymbolAlias {
                symbol: SymbolDecl {
                    id,
                    name,
                    linkage,
                    visibility,
                    kind: sym_kind,
                    weak_import: false,
                    verbatim_name: false,
                },
                target: data_sym_ids[target_did.index()],
            });
            continue;
        }
        if is_extern_data(idx) {
            if names_function[idx] {
                continue;
            }
            let name = make_unique_name(
                &d.name,
                &mut seen_linker_names,
                obj_fmt,
                "__wz_extdata",
                id.0,
            );
            let is_weak = matches!(
                d.linkage,
                IrLinkage::WeakAny
                    | IrLinkage::WeakOdr
                    | IrLinkage::LinkOnceAny
                    | IrLinkage::LinkOnceOdr
            );
            let linkage = if is_weak {
                ObjLinkage::ExternalWeak
            } else {
                ObjLinkage::External
            };
            let sym_kind = if d.section == IrDataSection::Tls {
                SymbolKind::Tls
            } else {
                SymbolKind::Data
            };
            obj.extern_symbols.push(SymbolDecl {
                id,
                name,
                linkage,
                visibility: ObjVisibility::Default,
                kind: sym_kind,
                weak_import: is_weak,
                verbatim_name: false,
            });
            continue;
        }
        let name =
            make_unique_name(&d.name, &mut seen_linker_names, obj_fmt, "__wz_data", id.0);
        let (linkage, visibility) = map_defined_linkage_visibility(d.linkage, d.visibility);
        let mut align = d.align.max(1).next_power_of_two().min(4096);

        let mut relocs = Vec::with_capacity(d.relocs.len());
        for r in &d.relocs {
            let (width, kind) = match r.kind {
                IrDataRelocKind::AbsPtr => (8usize, abs64_reloc),
                IrDataRelocKind::ImgRel32 => {
                    if obj_fmt != ObjectFormat::Coff {
                        return Err(format!(
                            "wz-mir: data object `{}` has an ImgRel32 relocation at offset {} \
                             which is only supported on PE/COFF targets (got {obj_fmt})",
                            d.name, r.offset
                        ));
                    }
                    (4usize, RelocKind::CoffAddr32Nb)
                }
                IrDataRelocKind::PcRel32 => (4usize, RelocKind::PcRel32),
            };
            if (r.offset as usize).saturating_add(width) > d.bytes.len() {
                return Err(format!(
                    "wz-mir: data object `{}` has a {width}-byte relocation at offset {} \
                     that does not fit in its {} bytes",
                    d.name,
                    r.offset,
                    d.bytes.len()
                ));
            }
            let sym = match r.target {
                GlobalRef::Func(fid) => func_sym_ids[fid.index()],
                GlobalRef::Data(did) => data_sym_ids[did.index()],
            };
            relocs.push(ObjRelocation {
                offset: r.offset,
                symbol: sym,
                kind,
                addend: r.addend,
            });
        }

        let section_override =
            wz_meta.and_then(|m| m.data_link_sections.get(&DataId(idx as u32)).cloned());
        let is_anon_rodata = linkage == ObjLinkage::Local
            && section_override.is_none()
            && !used_set.contains(d.name.as_str())
            && is_safe_anon_rodata_name(&d.name);
        let is_all_zero = d.bytes.iter().all(|&b| b == 0);
        let (section, sym_kind, bytes, zero_fill_len) = match d.section {
            IrDataSection::Tls => {
                if is_all_zero && relocs.is_empty() && !d.bytes.is_empty() && section_override.is_none() {
                    (
                        SectionKind::TlsBss,
                        SymbolKind::Tls,
                        Vec::new(),
                        d.bytes.len() as u64,
                    )
                } else {
                    let b = if d.bytes.is_empty() {
                        vec![0u8]
                    } else {
                        d.bytes.clone()
                    };
                    (SectionKind::TlsData, SymbolKind::Tls, b, 0)
                }
            }
            IrDataSection::Bss
                if is_all_zero
                    && relocs.is_empty()
                    && !d.bytes.is_empty()
                    && section_override.is_none() =>
            {
                (
                    SectionKind::Bss,
                    SymbolKind::Data,
                    Vec::new(),
                    d.bytes.len() as u64,
                )
            }
            IrDataSection::Rodata if relocs.is_empty() => {
                if !disallow_cstring[idx]
                    && is_c_string_rodata(
                        d.section,
                        d.writable,
                        !relocs.is_empty(),
                        d.align,
                        &d.bytes,
                        is_anon_rodata,
                        section_override.is_some(),
                    )
                {
                    (
                        SectionKind::RodataCString,
                        SymbolKind::Data,
                        d.bytes.clone(),
                        0,
                    )
                } else if !disallow_cstring[idx] && !d.writable && is_anon_rodata {
                    match (d.bytes.len(), align) {
                        (4, a) if a <= 4 => {
                            align = 4;
                            (SectionKind::Literal4, SymbolKind::Data, d.bytes.clone(), 0)
                        }
                        (8, a) if a <= 8 => {
                            align = 8;
                            (SectionKind::Literal8, SymbolKind::Data, d.bytes.clone(), 0)
                        }
                        (16, a) if a <= 16 => {
                            align = 16;
                            (SectionKind::Literal16, SymbolKind::Data, d.bytes.clone(), 0)
                        }
                        _ => {
                            let b = if d.bytes.is_empty() {
                                vec![0u8]
                            } else {
                                d.bytes.clone()
                            };
                            (SectionKind::Rodata, SymbolKind::Data, b, 0)
                        }
                    }
                } else {
                    let b = if d.bytes.is_empty() {
                        vec![0u8]
                    } else {
                        d.bytes.clone()
                    };
                    (SectionKind::Rodata, SymbolKind::Data, b, 0)
                }
            }
            IrDataSection::Rodata => {
                // Link-time-resolved relative relocations (`PcRel32` / `ImgRel32`) require
                // zero dynamic load-time relocations and stay in immutable `.rodata`!
                let needs_dyn_reloc = d
                    .relocs
                    .iter()
                    .any(|r| r.kind == IrDataRelocKind::AbsPtr);
                let sec = if needs_dyn_reloc {
                    SectionKind::DataRelRo
                } else {
                    SectionKind::Rodata
                };
                (sec, SymbolKind::Data, d.bytes.clone(), 0)
            }
            IrDataSection::Data | IrDataSection::Bss => {
                let b = if d.bytes.is_empty() {
                    vec![0u8]
                } else {
                    d.bytes.clone()
                };
                (SectionKind::Data, SymbolKind::Data, b, 0)
            }
            IrDataSection::InitArray => {
                let b = if d.bytes.is_empty() {
                    vec![0u8; 8]
                } else {
                    d.bytes.clone()
                };
                (SectionKind::InitArray, SymbolKind::Data, b, 0)
            }
            IrDataSection::PgoCnt => {
                let b = if d.bytes.is_empty() {
                    vec![0u8]
                } else {
                    d.bytes.clone()
                };
                (
                    SectionKind::Custom(".wz_pgo_cnt".to_owned()),
                    SymbolKind::Data,
                    b,
                    0,
                )
            }
            IrDataSection::PgoMeta => {
                let b = if d.bytes.is_empty() {
                    vec![0u8]
                } else {
                    d.bytes.clone()
                };
                (
                    SectionKind::Custom(".wz_pgo_meta".to_owned()),
                    SymbolKind::Data,
                    b,
                    0,
                )
            }
        };

        let comdat = if obj_fmt == ObjectFormat::Coff && linkage == ObjLinkage::Weak {
            // PE/COFF deduplicates weak/linkonce static definitions via COMDAT `SELECT_ANY`.
            Some(name.clone())
        } else {
            None
        };
        let is_safe_anon_rodata = matches!(
            section,
            SectionKind::Rodata
                | SectionKind::RodataCString
                | SectionKind::Literal4
                | SectionKind::Literal8
                | SectionKind::Literal16
                | SectionKind::DataRelRo
        ) && is_anon_rodata;
        if used_set.contains(d.name.as_str())
            || matches!(
                d.section,
                IrDataSection::InitArray | IrDataSection::PgoCnt | IrDataSection::PgoMeta
            )
        {
            obj.retained_symbols.push(id);
        }
        if wz_meta.is_some_and(|m| m.dllexport_data.contains(&DataId(idx as u32))) {
            obj.dllexport_symbols.push(id);
        }
        obj.data.push(ObjDataObject {
            symbol: SymbolDecl {
                id,
                name,
                linkage,
                visibility,
                kind: sym_kind,
                weak_import: false,
                verbatim_name: false,
            },
            section,
            bytes,
            zero_fill_len,
            align,
            relocs,
            address_significant: !is_safe_anon_rodata,
            comdat,
            section_override,
        });
    }

    // 5. Validate and append backend-synthesized extra symbols (`extra_externs` and
    //    `extra_functions`, e.g. runtime helpers and outlined MSVC SEH funclets).
    //    IDs must be `>= first_free_sym` and unique; linker names must not collide
    //    with any IR symbol or another extra symbol.
    if let Some(mut mc) = machine {
        let mut seen_extra_ids: FxHashSet<ObjSymbolId> = FxHashSet::default();
        for decl in &mc.extra_externs {
            if decl.id.0 < first_free_sym {
                return Err(format!(
                    "wz-mir: extra_extern `{}` uses reserved symbol id {} (< first_free_sym {})",
                    decl.name, decl.id.0, first_free_sym
                ));
            }
            if !seen_extra_ids.insert(decl.id) {
                return Err(format!(
                    "wz-mir: duplicate extra symbol id {} on extra_extern `{}`",
                    decl.id.0, decl.name
                ));
            }
            let lname = decl.linker_name(obj_fmt);
            if !seen_linker_names.insert(LinkerNameKey::from_linker_name(lname.clone())) {
                return Err(format!(
                    "wz-mir: extra_extern `{}` collides with existing linker symbol `{lname}`",
                    decl.name
                ));
            }
        }
        for extra_fn in &mc.extra_functions {
            let decl = &extra_fn.symbol;
            if decl.id.0 < first_free_sym {
                return Err(format!(
                    "wz-mir: extra_function `{}` uses reserved symbol id {} (< first_free_sym {})",
                    decl.name, decl.id.0, first_free_sym
                ));
            }
            if !seen_extra_ids.insert(decl.id) {
                return Err(format!(
                    "wz-mir: duplicate extra symbol id {} on extra_function `{}`",
                    decl.id.0, decl.name
                ));
            }
            let lname = decl.linker_name(obj_fmt);
            if !seen_linker_names.insert(LinkerNameKey::from_linker_name(lname.clone())) {
                return Err(format!(
                    "wz-mir: extra_function `{}` collides with existing linker symbol `{lname}`",
                    decl.name
                ));
            }
        }
        // Associate outlined Windows SEH funclets with their parent function's COMDAT
        // group so `link.exe` discards the parent, its funclets, and their `.pdata`/`.xdata`
        // atomically when deduplicating weak/linkonce functions across CGUs.
        // Match both `chained_parent` and parent `MsvcSehFuncInfo` references (`unwind_map`
        // cleanup actions and `try_blocks` catch handlers).
        if obj_fmt == ObjectFormat::Coff {
            let parent_comdats: FxHashMap<ObjSymbolId, String> = obj
                .functions
                .iter()
                .filter_map(|f| f.comdat.as_ref().map(|g| (f.symbol.id, g.clone())))
                .collect();
            if !parent_comdats.is_empty() {
                let mut seh_claims: FxHashMap<ObjSymbolId, Option<ObjSymbolId>> =
                    FxHashMap::default();
                let mut claim_parent = |funclet_id: ObjSymbolId, parent_id: ObjSymbolId| {
                    match seh_claims.get_mut(&funclet_id) {
                        None => {
                            seh_claims.insert(funclet_id, Some(parent_id));
                        }
                        Some(Some(existing)) if *existing == parent_id => {}
                        Some(slot) => {
                            *slot = None;
                        }
                    }
                };
                for func in &obj.functions {
                    let seh = match func.unwind.as_ref() {
                        Some(wz_obj::UnwindRecord::Win64Unwind {
                            seh_func_info: Some(seh),
                            ..
                        })
                        | Some(wz_obj::UnwindRecord::WinArm64Unwind {
                            seh_func_info: Some(seh),
                            ..
                        }) => seh,
                        _ => continue,
                    };
                    for entry in &seh.unwind_map {
                        if let Some(action_id) = entry.action {
                            claim_parent(action_id, func.symbol.id);
                        }
                    }
                    for tb in &seh.try_blocks {
                        for h in &tb.handlers {
                            claim_parent(h.catch_handler, func.symbol.id);
                        }
                    }
                }
                for extra_fn in &mut mc.extra_functions {
                    if extra_fn.comdat.is_some() {
                        continue;
                    }
                    let chained = match extra_fn.unwind {
                        Some(wz_obj::UnwindRecord::Win64Unwind {
                            chained_parent: Some(parent_id),
                            ..
                        }) => Some(parent_id),
                        _ => None,
                    };
                    let parent_id = match (chained, seh_claims.get(&extra_fn.symbol.id)) {
                        (Some(c), Some(Some(s))) if c != *s => None,
                        (Some(c), Some(None)) => {
                            let _ = c;
                            None
                        }
                        (Some(c), _) => Some(c),
                        (None, Some(Some(s))) => Some(*s),
                        _ => None,
                    };
                    if let Some(pid) = parent_id
                        && let Some(group) = parent_comdats.get(&pid)
                    {
                        extra_fn.comdat = Some(group.clone());
                    }
                }
            }
        }
        for gfn in &mc.global_asm_functions {
            let decl = &gfn.symbol;
            let lname = decl.linker_name(obj_fmt);
            if decl.id.0 < first_free_sym {
                let Some(pos) = obj
                    .extern_symbols
                    .iter()
                    .position(|ext| ext.id == decl.id && ext.linker_name(obj_fmt) == lname)
                else {
                    return Err(format!(
                        "wz-mir: global_asm function `{}` (id {}) does not match an extern symbol",
                        decl.name, decl.id.0
                    ));
                };
                obj.extern_symbols.swap_remove(pos);
            } else {
                if !seen_extra_ids.insert(decl.id) {
                    return Err(format!(
                        "wz-mir: duplicate extra symbol id {} on global_asm function `{}`",
                        decl.id.0, decl.name
                    ));
                }
                if !seen_linker_names.insert(LinkerNameKey::from_linker_name(lname.clone())) {
                    return Err(format!(
                        "wz-mir: global_asm function `{}` collides with existing linker symbol `{lname}`",
                        decl.name
                    ));
                }
            }
        }
        for gd in &mc.global_asm_data {
            let decl = &gd.symbol;
            let lname = decl.linker_name(obj_fmt);
            if decl.id.0 < first_free_sym {
                let Some(pos) = obj
                    .extern_symbols
                    .iter()
                    .position(|ext| ext.id == decl.id && ext.linker_name(obj_fmt) == lname)
                else {
                    return Err(format!(
                        "wz-mir: global_asm data `{}` (id {}) does not match an extern symbol",
                        decl.name, decl.id.0
                    ));
                };
                obj.extern_symbols.swap_remove(pos);
            } else {
                if !seen_extra_ids.insert(decl.id) {
                    return Err(format!(
                        "wz-mir: duplicate extra symbol id {} on global_asm data `{}`",
                        decl.id.0, decl.name
                    ));
                }
                if !seen_linker_names.insert(LinkerNameKey::from_linker_name(lname.clone())) {
                    return Err(format!(
                        "wz-mir: global_asm data `{}` collides with existing linker symbol `{lname}`",
                        decl.name
                    ));
                }
            }
        }
        if !mc.global_asm_weak_externs.is_empty() {
            let weak_set: FxHashSet<ObjSymbolId> =
                mc.global_asm_weak_externs.iter().copied().collect();
            for ext in &mut obj.extern_symbols {
                if weak_set.contains(&ext.id) {
                    ext.weak_import = true;
                }
            }
        }
        obj.extern_symbols.append(&mut mc.extra_externs);
        obj.functions.append(&mut mc.extra_functions);
        obj.functions.append(&mut mc.global_asm_functions);
        obj.data.append(&mut mc.global_asm_data);
        obj.retained_symbols.append(&mut mc.global_asm_retained);
    }

    if !bare_dllimport_ids.is_empty() {
        prune_unreferenced_bare_dllimport_externs(&mut obj, &bare_dllimport_ids);
    }

    obj_checks::prune_or_reject_llvm_extern_symbols(&mut obj)?;

    Ok(obj)
}

fn prune_unreferenced_bare_dllimport_externs(
    obj: &mut ObjectModule,
    bare_ids: &FxHashSet<ObjSymbolId>,
) {
    let mut referenced: FxHashSet<ObjSymbolId> = FxHashSet::default();
    if let Some(p) = obj.personality {
        referenced.insert(p);
    }
    for &id in &obj.retained_symbols {
        referenced.insert(id);
    }
    for &id in &obj.dllexport_symbols {
        referenced.insert(id);
    }
    for alias in &obj.function_aliases {
        referenced.insert(alias.target);
    }
    for alias in &obj.data_aliases {
        referenced.insert(alias.target);
    }
    for data in &obj.data {
        for r in &data.relocs {
            referenced.insert(r.symbol);
        }
    }
    for func in &obj.functions {
        for r in &func.relocs {
            referenced.insert(r.symbol);
        }
        if let Some(ref unwind) = func.unwind {
            let record_lsda = |lsda: &wz_obj::ItaniumLsda, refs: &mut FxHashSet<ObjSymbolId>| {
                for sym in lsda.type_table.iter().flatten() {
                    refs.insert(*sym);
                }
            };
            let record_seh =
                |seh: &wz_obj::MsvcSehFuncInfo, refs: &mut FxHashSet<ObjSymbolId>| {
                    for u in &seh.unwind_map {
                        if let Some(a) = u.action {
                            refs.insert(a);
                        }
                    }
                    for tb in &seh.try_blocks {
                        for h in &tb.handlers {
                            if let Some(td) = h.type_desc {
                                refs.insert(td);
                            }
                            refs.insert(h.catch_handler);
                        }
                    }
                };
            match unwind {
                wz_obj::UnwindRecord::DwarfCfi {
                    lsda, personality, ..
                }
                | wz_obj::UnwindRecord::MachoCompact {
                    lsda, personality, ..
                }
                | wz_obj::UnwindRecord::CoffGccSeh {
                    lsda,
                    handler: personality,
                    ..
                } => {
                    if let Some(p) = personality {
                        referenced.insert(*p);
                    }
                    if let Some(l) = lsda {
                        record_lsda(l, &mut referenced);
                    }
                }
                wz_obj::UnwindRecord::Win64Unwind {
                    handler,
                    seh_func_info,
                    chained_parent,
                    ..
                } => {
                    if let Some(h) = handler {
                        referenced.insert(*h);
                    }
                    if let Some(p) = chained_parent {
                        referenced.insert(*p);
                    }
                    if let Some(seh) = seh_func_info {
                        record_seh(seh, &mut referenced);
                    }
                }
                wz_obj::UnwindRecord::WinArm64Unwind {
                    handler,
                    seh_func_info,
                    ..
                } => {
                    if let Some(h) = handler {
                        referenced.insert(*h);
                    }
                    if let Some(seh) = seh_func_info {
                        record_seh(seh, &mut referenced);
                    }
                }
            }
        }
    }
    obj.extern_symbols
        .retain(|ext| !bare_ids.contains(&ext.id) || referenced.contains(&ext.id));
}

pub(crate) fn map_defined_linkage_visibility(
    linkage: IrLinkage,
    visibility: IrVisibility,
) -> (ObjLinkage, ObjVisibility) {
    let obj_linkage = match linkage {
        IrLinkage::Internal | IrLinkage::Private => ObjLinkage::Local,
        IrLinkage::External => ObjLinkage::Global,
        IrLinkage::WeakAny
        | IrLinkage::WeakOdr
        | IrLinkage::LinkOnceAny
        | IrLinkage::LinkOnceOdr
        | IrLinkage::AvailableExternally => ObjLinkage::Weak,
        IrLinkage::Common => ObjLinkage::Common,
    };
    let obj_vis = if obj_linkage == ObjLinkage::Local {
        ObjVisibility::Default
    } else {
        match visibility {
            IrVisibility::Default => ObjVisibility::Default,
            IrVisibility::Hidden => ObjVisibility::Hidden,
            IrVisibility::Protected => ObjVisibility::Protected,
        }
    };
    (obj_linkage, obj_vis)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{CallingConv, ModuleBuilder, TypeId};

    #[test]
    fn coff_dllimport_and_dllexport_wiring_in_obj_builder_and_x86_64() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let imp_fn = mb.declare_extern(
            "dll_add",
            IrSignature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], CallingConv::C),
        );
        let imp_data = mb.add_data("dll_magic", 8, IrDataSection::Data, Vec::new());
        let exp_data = mb.add_data(
            "exported_val",
            8,
            IrDataSection::Data,
            0x1234_5678u64.to_le_bytes().to_vec(),
        );
        let exp_fn = mb.declare_function(
            "exported_caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(exp_fn);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.param(0);
            let p = fb.addr_of_data(imp_data);
            let b = fb.load(p, TypeId::I64, 8);
            let res = fb.call(imp_fn, &[a, b], TypeId::I64, None, None).unwrap();
            fb.ret(&[res]);
            fb.finish();
        }

        let mut cm = WzModule::from_ir("dll_wiring".to_owned(), mb.finish());
        cm.extern_data.insert(imp_data);
        cm.dllimport_funcs.insert(imp_fn);
        cm.dllimport_data.insert(imp_data);
        cm.dllexport_funcs.insert(exp_fn);
        cm.dllexport_data.insert(exp_data);

        // 1. Inspect `ObjectModule` built directly via `X86_64Emitter` + `build_object_module_with_meta`.
        let meta = WzLinkMeta::from_module(&cm);
        let gen_code = |map: &ObjectSymbolMap| -> Result<MachineModuleCode, String> {
            assert!(map.dllimport_imp_func_syms.contains_key(&imp_fn));
            assert!(map.dllimport_imp_data_syms.contains_key(&imp_data));
            let func_syms: Vec<wz_x86_64::SymRef> =
                map.func_syms.iter().map(|&s| wz_x86_64::SymRef(s)).collect();
            let data_syms: Vec<wz_x86_64::SymRef> =
                map.data_syms.iter().map(|&s| wz_x86_64::SymRef(s)).collect();
            let func_imp_syms: FxHashMap<FuncId, wz_x86_64::SymRef> = map
                .dllimport_imp_func_syms
                .iter()
                .map(|(&k, &v)| (k, wz_x86_64::SymRef(v)))
                .collect();
            let data_imp_syms: FxHashMap<DataId, wz_x86_64::SymRef> = map
                .dllimport_imp_data_syms
                .iter()
                .map(|(&k, &v)| (k, wz_x86_64::SymRef(v)))
                .collect();
            let ctx = wz_x86_64::ModuleCtx {
                func_syms: &func_syms,
                data_syms: &data_syms,
                extern_data: &map.extern_data,
                first_free_sym: map.first_free_sym,
                pic: true,
                emit_debug: false,
                verify_regalloc: true,
                patchable_min_prefix: 0,
            };
            let compiled = wz_x86_64::compile_module_with_mono_cache_threads_and_dllimport(
                &cm.ir,
                &ctx,
                None,
                1,
                Some(wz_x86_64::DllImportMap {
                    func_imp_syms: &func_imp_syms,
                    data_imp_syms: &data_imp_syms,
                }),
            )
            .map_err(|e| e.to_string())?;
            let mut functions = vec![None; cm.ir.func_index.len()];
            for cf in compiled.functions {
                functions[cf.func.index()] = Some(MachineFunctionCode {
                    bytes: cf.bytes,
                    align: cf.align,
                    relocs: cf.relocs,
                    unwind: Some(cf.unwind),
                    ..MachineFunctionCode::default()
                });
            }
            Ok(MachineModuleCode {
                functions,
                ..MachineModuleCode::default()
            })
        };
        let obj = build_object_module_with_meta(
            &cm.ir,
            &cm.extern_data,
            &target,
            &EmitOptions::default(),
            Some(&gen_code),
            Some(&meta),
        )
        .expect("build_object_module_with_meta");

        let ext_names: Vec<&str> = obj.extern_symbols.iter().map(|s| s.name.as_str()).collect();
        assert!(ext_names.contains(&"__imp_dll_add"), "ext_names={ext_names:?}");
        assert!(ext_names.contains(&"__imp_dll_magic"), "ext_names={ext_names:?}");
        assert!(
            !ext_names.contains(&"dll_add") && !ext_names.contains(&"dll_magic"),
            "unreferenced bare dllimport externs should be pruned, got {ext_names:?}"
        );
        assert_eq!(obj.dllexport_symbols.len(), 2);

        // 2. End-to-end COFF emission via `X86_64Emitter::emit_wz_object` emits `.drectve` exports
        //    and `__imp_` symbol table entries.
        let coff_bytes = X86_64Emitter
            .emit_wz_object(&cm, &target, &EmitOptions::default())
            .expect("X86_64Emitter::emit_wz_object");
        assert!(coff_bytes.windows(b"/EXPORT:exported_caller".len()).any(|w| w == b"/EXPORT:exported_caller"));
        assert!(coff_bytes.windows(b"/EXPORT:exported_val,DATA".len()).any(|w| w == b"/EXPORT:exported_val,DATA"));
        assert!(coff_bytes.windows(b"__imp_dll_add".len()).any(|w| w == b"__imp_dll_add"));
        assert!(coff_bytes.windows(b"__imp_dll_magic".len()).any(|w| w == b"__imp_dll_magic"));
    }

    const NAME: &str = "hook";

    #[derive(Clone, Copy, PartialEq)]
    enum Function {
        Defined,
        Foreign,
    }

    /// Emits a module whose code and data refer to `hook` as a static, next to the function `hook`.
    /// Returns the object and the symbol that code uses for the static.
    fn static_that_names(function: Function, linkage: IrLinkage) -> (ObjectModule, ObjSymbolId) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let holder = mb.add_data("holder", 8, IrDataSection::Data, vec![0; 8]);
        let named = mb.add_data(NAME, 1, IrDataSection::Data, Vec::new());
        match function {
            Function::Foreign => {
                mb.declare_extern(NAME, IrSignature::new(vec![], vec![], CallingConv::C));
            }
            Function::Defined => {
                let hook = mb.declare_function(NAME, vec![], vec![], CallingConv::C);
                let mut fb = mb.build_function(hook);
                let entry = fb.create_block();
                fb.switch_to_block(entry);
                fb.ret(&[]);
                fb.finish();
            }
        }
        let mut module = mb.finish();
        module.data_objects[named.index()].linkage = linkage;
        module.data_objects[holder.index()].relocs =
            vec![wz_ir::DataReloc::abs_ptr(0, GlobalRef::Data(named), 0)];
        let in_code = std::cell::Cell::new(ObjSymbolId(u32::MAX));
        let gen_code = |map: &ObjectSymbolMap| -> Result<MachineModuleCode, String> {
            in_code.set(ObjSymbolId(map.data_syms[named.index()]));
            let functions = module.func_index.iter().map(|_| Some(MachineFunctionCode::default())).collect();
            Ok(MachineModuleCode { functions, ..MachineModuleCode::default() })
        };
        let extern_data = [named].into_iter().collect();
        let options = EmitOptions::default();
        let obj =
            build_object_module_with_meta(&module, &extern_data, &target, &options, Some(&gen_code), None);
        (obj.unwrap(), in_code.get())
    }

    fn assert_shares_a_symbol(function: Function) {
        for linkage in [IrLinkage::External, IrLinkage::WeakAny] {
            let (obj, in_code) = static_that_names(function, linkage);
            let defined = obj.functions.iter().map(|f| &f.symbol);
            let known: Vec<_> = defined.chain(&obj.extern_symbols).collect();
            assert_eq!(known.len(), 1, "{known:?}");
            assert_eq!((known[0].name.as_str(), known[0].id), (NAME, in_code));
            assert_eq!(obj.data[0].relocs[0].symbol, in_code);
        }
    }

    #[test]
    fn code_and_data_use_the_symbol_that_a_foreign_static_shares_with_a_function() {
        assert_shares_a_symbol(Function::Foreign);
    }

    #[test]
    fn a_foreign_static_shares_the_symbol_of_a_defined_function() {
        assert_shares_a_symbol(Function::Defined);
    }

    #[test]
    fn a_weak_static_makes_the_foreign_function_with_its_name_weak() {
        for (linkage, is_weak) in [(IrLinkage::External, false), (IrLinkage::WeakAny, true)] {
            let (obj, _) = static_that_names(Function::Foreign, linkage);
            let symbol = &obj.extern_symbols[0];
            assert_eq!((symbol.linkage == ObjLinkage::ExternalWeak, symbol.weak_import), (is_weak, is_weak));
        }
    }
}
