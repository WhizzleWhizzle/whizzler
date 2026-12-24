//! Pre-LTO serialization (`WZIR` v2 + `WZLT` v1) and in-memory zero-copy
//! `WzModuleBuffer` implementing `rustc_codegen_ssa::traits::ModuleBufferMethods`.

use std::sync::{Arc, OnceLock};

use rustc_codegen_ssa::traits::ModuleBufferMethods;
use rustc_hash::{FxHashMap, FxHashSet};

use wz_ir::{
    AsmOperandKind, BlockId, CallTarget, DataId, EhAux, EhClause, FuncEntry, FuncId, Function,
    GlobalRef, InstFlags, Linkage, Module, Opcode, Visibility, decode_module, encode_module,
};
use wz_runtime::lto_envelope::{LtoEnvelopeBuilder, LtoEnvelopeRef, RecordKind};

use crate::cx::WzModule;
use crate::lto::is_root_link_section;

/// Complete side-table metadata preserved alongside `wz_ir::Module` inside `WZLT` v1 bundles.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WzModuleMeta {
    pub module_name: String,
    pub extern_data: FxHashSet<DataId>,
    pub fn_link_sections: FxHashMap<FuncId, String>,
    pub data_link_sections: FxHashMap<DataId, String>,
    pub fn_aligns: FxHashMap<FuncId, u32>,
    pub data_aliases: Vec<(DataId, DataId, Linkage, Visibility)>,
    pub used_symbols: Vec<String>,
    /// `true` when `optimize_pre_lto_with_threads` has already run on this module
    /// (encoded as [`WZLT_FLAG_PRE_LTO_DONE`] in the `WZLT` v1 header flags).
    /// Distinct from `WzModule::pre_lto_only`, which is also `true` on deferred
    /// lazy-stub modules that skipped pre-LTO optimization.
    pub pre_lto_optimized: bool,
}

impl WzModuleMeta {
    /// Captures all serializable side-table metadata from `module`.
    pub fn from_module(module: &WzModule) -> Self {
        let is_deferred_lazy = module.ir.global_asm.is_empty()
            && module
                .target_machine
                .as_ref()
                .is_some_and(|tm| tm.lazy_rlib || tm.defer_local_codegen);
        let mut out = Self::new_from_tables(
            &module.name,
            &module.extern_data,
            &module.fn_link_sections,
            &module.data_link_sections,
            &module.fn_aligns,
            &module.data_aliases,
            &module.used_symbols,
        );
        out.pre_lto_optimized = module.pre_lto_only && !is_deferred_lazy;
        out
    }

    /// Moves all side-table metadata out of `module` in place without cloning its
    /// hash tables or vectors (pair with [`Self::apply_to`] after in-place passes
    /// such as `gc_dead_module_items`).
    pub fn take_from_module(module: &mut WzModule) -> Self {
        let is_deferred_lazy = module.ir.global_asm.is_empty()
            && module
                .target_machine
                .as_ref()
                .is_some_and(|tm| tm.lazy_rlib || tm.defer_local_codegen);
        Self {
            module_name: module.name.clone(),
            extern_data: std::mem::take(&mut module.extern_data),
            fn_link_sections: std::mem::take(&mut module.fn_link_sections),
            data_link_sections: std::mem::take(&mut module.data_link_sections),
            fn_aligns: std::mem::take(&mut module.fn_aligns),
            data_aliases: std::mem::take(&mut module.data_aliases),
            used_symbols: std::mem::take(&mut module.used_symbols),
            pre_lto_optimized: module.pre_lto_only && !is_deferred_lazy,
        }
    }

    fn new_from_tables(
        name: &str,
        extern_data: &FxHashSet<DataId>,
        fn_link_sections: &FxHashMap<FuncId, String>,
        data_link_sections: &FxHashMap<DataId, String>,
        fn_aligns: &FxHashMap<FuncId, u32>,
        data_aliases: &[(DataId, DataId, Linkage, Visibility)],
        used_symbols: &[String],
    ) -> Self {
        let mut out = Self::with_extern_data(name, extern_data.clone());
        out.fn_link_sections.extend(
            fn_link_sections
                .iter()
                .map(|(&fid, sec)| (fid, sec.clone())),
        );
        out.data_link_sections.extend(
            data_link_sections
                .iter()
                .map(|(&did, sec)| (did, sec.clone())),
        );
        out.fn_aligns.extend(fn_aligns.iter().map(|(&f, &a)| (f, a)));
        out.data_aliases.extend_from_slice(data_aliases);
        out.used_symbols.extend(used_symbols.iter().cloned());
        out
    }

    /// Constructs metadata holding only a module name and `extern_data` declarations.
    pub fn with_extern_data(module_name: impl Into<String>, extern_data: FxHashSet<DataId>) -> Self {
        Self {
            module_name: module_name.into(),
            extern_data,
            ..Self::default()
        }
    }

    /// Applies this metadata onto a `WzModule`.
    pub fn apply_to(self, module: &mut WzModule) {
        module.extern_data = self.extern_data;
        module.fn_link_sections = self.fn_link_sections;
        module.data_link_sections = self.data_link_sections;
        module.fn_aligns = self.fn_aligns;
        module.data_aliases = self.data_aliases;
        module.used_symbols = self.used_symbols;
    }
}

/// Envelope header flag indicating a ThinLTO module payload (versus FatLTO).
pub const WZLT_FLAG_THIN_LTO: u16 = 1 << 0;
/// Envelope header flag indicating `optimize_pre_lto_with_threads` already ran.
pub const WZLT_FLAG_PRE_LTO_DONE: u16 = 1 << 1;

const WZRS_MAGIC: [u8; 4] = *b"WZRS";
const WZRS_VERSION_1: u16 = 1;
const WZRS_FLAG_HAS_GLOBAL_ASM: u16 = 1 << 0;
const WZRS_HEADER_SIZE: usize = 12;

/// Serialized module buffer returned by `WriteBackendMethods::serialize_module`.
///
/// Retains both an optional live `Arc<WzModule>` for zero-copy same-process LTO
/// and lazily encoded canonical `WZLT` v1 wire bytes so `ModuleBufferMethods::data()`
/// works seamlessly for incremental caching / cross-process LTO while skipping
/// wire encoding entirely when `ThinLocal` consumes the live module in memory.
pub struct WzModuleBuffer {
    wire: OnceLock<Vec<u8>>,
    live: Option<Arc<WzModule>>,
    is_thin: bool,
}

impl WzModuleBuffer {
    /// Wraps `module` for in-process LTO, encoding the verified `WZLT` v1 envelope
    /// lazily on the first call to [`ModuleBufferMethods::data`].
    pub fn from_module(module: WzModule, is_thin: bool) -> Self {
        Self {
            wire: OnceLock::new(),
            live: Some(Arc::new(module)),
            is_thin,
        }
    }

    /// Constructs a buffer directly from pre-encoded `WZLT` v1 bytes.
    pub fn from_bytes(wire: Vec<u8>) -> Self {
        let cell = OnceLock::new();
        let _ = cell.set(wire);
        Self {
            wire: cell,
            live: None,
            is_thin: false,
        }
    }

    /// Returns the live in-memory `WzModule` if this buffer originated in-process.
    pub fn live_module(&self) -> Option<&Arc<WzModule>> {
        self.live.as_ref()
    }

    /// Decodes the `wz_ir::Module` (preferring the live in-memory clone if present,
    /// otherwise strictly verifying and decoding the `WZLT` v1 + `WZIR` v2 wire bytes).
    pub fn to_ir_module(&self) -> Result<Module, String> {
        if let Some(live) = &self.live {
            return Ok(live.ir.clone());
        }
        decode_wzlt_module(self.data())
    }

    /// Decodes both the `wz_ir::Module` and its `extern_data` declaration set.
    pub fn to_ir_and_extern_data(&self) -> Result<(Module, FxHashSet<DataId>), String> {
        self.to_ir_and_meta().map(|(ir, meta)| (ir, meta.extern_data))
    }

    /// Decodes both the `wz_ir::Module` and its complete [`WzModuleMeta`] side tables.
    pub fn to_ir_and_meta(&self) -> Result<(Module, WzModuleMeta), String> {
        if let Some(live) = &self.live {
            return Ok((live.ir.clone(), WzModuleMeta::from_module(live)));
        }
        decode_wzlt_bundle_full(self.data())
    }
}

impl ModuleBufferMethods for WzModuleBuffer {
    fn data(&self) -> &[u8] {
        self.wire.get_or_init(|| {
            let live = self
                .live
                .as_ref()
                .expect("WzModuleBuffer without wire bytes must hold a live module");
            encode_wzlt_bundle_full(live, self.is_thin)
                .expect("WZIR/WZLT serialization of verified module should never fail")
        })
    }
}

/// Symbol summary stored in `RecordKind::ModuleSummary` for ThinLTO and cross-crate indexing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleSymbolSummary {
    pub module_name: String,
    pub defined_funcs: Vec<String>,
    pub extern_funcs: Vec<String>,
    pub defined_data: Vec<String>,
    pub used_symbols: Vec<String>,
    /// Globally linkable, non-interposable defined function symbols proven `nounwind`
    /// by local interprocedural effect analysis and interposable-unwind taint analysis.
    pub nounwind_funcs: Vec<String>,
}

/// Computes the sorted, deduplicated list of non-local, non-interposable defined function
/// symbols in `ir` that are provably `nounwind` given an optional cross-partition
/// `extern_nounwind` set.
pub fn compute_module_nounwind_funcs_with_extern(
    ir: &Module,
    extern_nounwind: Option<&FxHashSet<String>>,
) -> Vec<String> {
    if ir.functions.is_empty() {
        return Vec::new();
    }
    let cg = wz_opt::analysis::CallGraph::compute(ir);
    let effects =
        wz_opt::analysis::alias::compute_module_effects_with_extern_nounwind(
            ir,
            &cg,
            extern_nounwind,
        );
    let tainted = wz_opt::passes::invoke_to_call::compute_interposable_unwind_taint(ir);
    let mut cand: FxHashSet<&str> = FxHashSet::default();
    let mut non_nw: FxHashSet<&str> = FxHashSet::default();
    for func in &ir.functions {
        let is_nw = matches!(
            func.meta.linkage,
            Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr
        ) && !func.blocks.is_empty()
            && !tainted.contains(&func.id)
            && effects.get(&func.id).is_some_and(|s| s.nounwind);
        if is_nw {
            cand.insert(func.name.as_str());
        } else {
            non_nw.insert(func.name.as_str());
        }
    }
    for alias in &ir.aliases {
        non_nw.insert(alias.name.as_str());
    }
    let mut out: Vec<String> = cand
        .into_iter()
        .filter(|name| !non_nw.contains(name))
        .map(str::to_owned)
        .collect();
    out.sort();
    out
}

impl ModuleSymbolSummary {
    pub fn from_ir(module_name: &str, ir: &Module) -> Self {
        Self::from_ir_with_used(module_name, ir, &[])
    }

    pub fn from_ir_with_used(module_name: &str, ir: &Module, used_symbols: &[String]) -> Self {
        let mut defined_funcs = Vec::with_capacity(ir.functions.len() + ir.aliases.len());
        let mut extern_funcs = Vec::with_capacity(ir.extern_funcs.len());
        for entry in &ir.func_index {
            match *entry {
                FuncEntry::Defined(fi) => {
                    let f = &ir.functions[fi as usize];
                    if f.meta.linkage != Linkage::AvailableExternally {
                        defined_funcs.push(f.name.clone());
                    }
                }
                FuncEntry::Extern(ei) => {
                    extern_funcs.push(ir.extern_funcs[ei as usize].name.clone());
                }
            }
        }
        // Record globally visible function aliases in `defined_funcs` so cross-module
        // `nounwind` aggregation rejects any conflicting alias definition.
        for alias in &ir.aliases {
            if !is_local_linkage(alias.linkage) && alias.linkage != Linkage::AvailableExternally {
                defined_funcs.push(alias.name.clone());
            }
        }
        let defined_data = ir.data_objects.iter().map(|d| d.name.clone()).collect();
        let nounwind_funcs = compute_module_nounwind_funcs_with_extern(ir, None);
        Self {
            module_name: module_name.to_string(),
            defined_funcs,
            extern_funcs,
            defined_data,
            used_symbols: used_symbols.to_vec(),
            nounwind_funcs,
        }
    }

    pub fn to_json_bytes(&self) -> Vec<u8> {
        serde_json::json!({
            "module_name": self.module_name,
            "defined_funcs": self.defined_funcs,
            "extern_funcs": self.extern_funcs,
            "defined_data": self.defined_data,
            "used_symbols": self.used_symbols,
            "nounwind_funcs": self.nounwind_funcs,
        })
        .to_string()
        .into_bytes()
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        let val: serde_json::Value = serde_json::from_slice(bytes)
            .map_err(|e| format!("invalid WZLT ModuleSummary JSON: {e}"))?;
        let module_name = val["module_name"].as_str().unwrap_or_default().to_string();
        let read_str_array = |field: &str| -> Vec<String> {
            val[field]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default()
        };
        Ok(Self {
            module_name,
            defined_funcs: read_str_array("defined_funcs"),
            extern_funcs: read_str_array("extern_funcs"),
            defined_data: read_str_array("defined_data"),
            used_symbols: read_str_array("used_symbols"),
            nounwind_funcs: read_str_array("nounwind_funcs"),
        })
    }
}

/// Compact binary reachability summary (`WZRS` v1) stored in `RecordKind::ReachSummary`
/// inside every `WZLT` v1 bundle so cross-crate LTO can prune dead `.rlib` CGUs without
/// hashing or decoding full `wz_ir::Module` payloads.
///
/// Module-local (`Internal`/`Private`) items are kept in `local_nodes` indexed by dense
/// `u32` IDs rather than global symbol names, avoiding false collisions across sibling
/// modules and keeping encoding strictly `O(V + E)` with minimal wire size.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WzSymbolSummary {
    pub defined_funcs: Vec<String>,
    pub defined_data: Vec<String>,
    pub aliases: Vec<(String, String)>,
    pub used_symbols: Vec<String>,
    pub root_link_section_syms: Vec<String>,
    pub has_global_asm: bool,
    /// Direct global symbol references keyed by defined global func/alias/data name.
    pub def_refs: Vec<(String, Vec<String>)>,
    /// Direct module-local node references keyed by defined global func/alias/data name.
    pub def_local_refs: Vec<(String, Vec<u32>)>,
    /// Module-local (`Internal`/`Private`) nodes: `(global_ref_names, local_ref_ids)`.
    pub local_nodes: Vec<(Vec<String>, Vec<u32>)>,
    /// Module-local nodes rooted by `used_symbols` or a custom/init linker section.
    pub root_local_nodes: Vec<u32>,
}

#[inline]
fn is_local_linkage(linkage: Linkage) -> bool {
    matches!(linkage, Linkage::Internal | Linkage::Private)
}

struct RefCollector<'a> {
    ir: &'a Module,
    func_local_ids: &'a [Option<u32>],
    data_local_ids: &'a [Option<u32>],
    is_data_extern: &'a [bool],
    global_refs: Vec<String>,
    local_refs: Vec<u32>,
    seen_g: FxHashSet<String>,
    seen_l: FxHashSet<u32>,
}

impl<'a> RefCollector<'a> {
    fn new(
        ir: &'a Module,
        func_local_ids: &'a [Option<u32>],
        data_local_ids: &'a [Option<u32>],
        is_data_extern: &'a [bool],
    ) -> Self {
        Self {
            ir,
            func_local_ids,
            data_local_ids,
            is_data_extern,
            global_refs: Vec::new(),
            local_refs: Vec::new(),
            seen_g: FxHashSet::default(),
            seen_l: FxHashSet::default(),
        }
    }

    fn push_func(&mut self, fid: FuncId) {
        match self.ir.func_index.get(fid.index()).copied() {
            Some(FuncEntry::Defined(rfi)) => {
                let rfi_u = rfi as usize;
                if let Some(&Some(lid)) = self.func_local_ids.get(rfi_u) {
                    if self.seen_l.insert(lid) {
                        self.local_refs.push(lid);
                    }
                } else if let Some(rf) = self.ir.functions.get(rfi_u)
                    && self.seen_g.insert(rf.name.clone())
                {
                    self.global_refs.push(rf.name.clone());
                }
            }
            Some(FuncEntry::Extern(rei)) => {
                if let Some(ext) = self.ir.extern_funcs.get(rei as usize)
                    && self.seen_g.insert(ext.name.clone())
                {
                    self.global_refs.push(ext.name.clone());
                }
            }
            None => {}
        }
    }

    fn push_data(&mut self, did: DataId) {
        let di = did.index();
        let Some(d) = self.ir.data_objects.get(di) else {
            return;
        };
        if self.is_data_extern[di] {
            if self.seen_g.insert(d.name.clone()) {
                self.global_refs.push(d.name.clone());
            }
        } else if let Some(lid) = self.data_local_ids[di] {
            if self.seen_l.insert(lid) {
                self.local_refs.push(lid);
            }
        } else if self.seen_g.insert(d.name.clone()) {
            self.global_refs.push(d.name.clone());
        }
    }

    fn finish(self) -> (Vec<String>, Vec<u32>) {
        (self.global_refs, self.local_refs)
    }
}

fn collect_func_refs(
    ir: &Module,
    func: &Function,
    func_local_ids: &[Option<u32>],
    data_local_ids: &[Option<u32>],
    is_data_extern: &[bool],
) -> (Vec<String>, Vec<u32>) {
    let mut rc = RefCollector::new(ir, func_local_ids, data_local_ids, is_data_extern);
    if let Some(pers) = func.meta.personality {
        rc.push_func(pers);
    }
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::AddrOfGlobal if inst.ops_len == 1 => {
                    let raw = func.operand_pool[inst.ops_start as usize];
                    if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                        rc.push_func(FuncId::new(raw));
                    } else {
                        rc.push_data(DataId::new(raw));
                    }
                }
                Opcode::Call | Opcode::IndirectCall | Opcode::TailCall | Opcode::Invoke => {
                    if let Some(call) = func.aux_calls.get(inst.aux as usize)
                        && let CallTarget::Direct(fid) = call.target
                    {
                        rc.push_func(fid);
                    }
                }
                Opcode::LandingPad | Opcode::CatchSwitch => {
                    if let Some(EhAux::LandingPad {
                        personality,
                        clauses,
                        ..
                    }) = func.aux_eh.get(inst.aux as usize)
                    {
                        rc.push_func(*personality);
                        for clause in clauses {
                            match *clause {
                                EhClause::Catch(GlobalRef::Func(fid)) => rc.push_func(fid),
                                EhClause::Catch(GlobalRef::Data(did)) => rc.push_data(did),
                                EhClause::CatchAll => {}
                                EhClause::Filter(ref gs) => {
                                    for &g in gs {
                                        match g {
                                            GlobalRef::Func(fid) => rc.push_func(fid),
                                            GlobalRef::Data(did) => rc.push_data(did),
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Opcode::InlineAsm => {
                    if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                        for op in &asm.operands {
                            if let AsmOperandKind::Sym(g) = *op {
                                match g {
                                    GlobalRef::Func(fid) => rc.push_func(fid),
                                    GlobalRef::Data(did) => rc.push_data(did),
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    rc.finish()
}

impl WzSymbolSummary {
    /// Extracts a compact [`WzSymbolSummary`] from `ir` and `meta` in `O(V + E)` time.
    pub fn from_ir_and_meta(ir: &Module, meta: &WzModuleMeta) -> Self {
        let mut alias_targets: FxHashMap<DataId, DataId> = FxHashMap::default();
        let mut alias_links: FxHashMap<DataId, Linkage> = FxHashMap::default();
        for &(aid, tid, l, _) in &meta.data_aliases {
            if aid.index() < ir.data_objects.len() && tid.index() < ir.data_objects.len() {
                alias_targets.insert(aid, tid);
                alias_links.insert(aid, l);
            }
        }

        let mut is_data_extern = vec![false; ir.data_objects.len()];
        let mut func_local_ids = vec![None; ir.functions.len()];
        let mut fn_alias_local_ids = vec![None; ir.aliases.len()];
        let mut data_local_ids = vec![None; ir.data_objects.len()];
        let mut local_count = 0u32;

        for (fi, f) in ir.functions.iter().enumerate() {
            if f.meta.linkage != Linkage::AvailableExternally && is_local_linkage(f.meta.linkage) {
                func_local_ids[fi] = Some(local_count);
                local_count += 1;
            }
        }
        for (ai, a) in ir.aliases.iter().enumerate() {
            if a.linkage != Linkage::AvailableExternally && is_local_linkage(a.linkage) {
                fn_alias_local_ids[ai] = Some(local_count);
                local_count += 1;
            }
        }
        for (di, d) in ir.data_objects.iter().enumerate() {
            let did = DataId::from_usize(di);
            let is_alias = alias_links.contains_key(&did);
            if (meta.extern_data.contains(&did) && !is_alias)
                || d.linkage == Linkage::AvailableExternally
            {
                is_data_extern[di] = true;
                continue;
            }
            let eff_link = alias_links.get(&did).copied().unwrap_or(d.linkage);
            if is_local_linkage(eff_link) {
                data_local_ids[di] = Some(local_count);
                local_count += 1;
            }
        }

        let mut summary = Self {
            has_global_asm: !ir.global_asm.is_empty(),
            local_nodes: vec![(Vec::new(), Vec::new()); local_count as usize],
            ..Self::default()
        };
        let used_set: FxHashSet<&str> = meta.used_symbols.iter().map(String::as_str).collect();
        let mut seen_used: FxHashSet<String> = FxHashSet::default();
        let mut seen_root_sec: FxHashSet<String> = FxHashSet::default();
        let mut seen_root_local: FxHashSet<u32> = FxHashSet::default();

        let mut record_global_refs = |name: &str, grefs: Vec<String>, lrefs: Vec<u32>| {
            if !grefs.is_empty() {
                summary.def_refs.push((name.to_owned(), grefs));
            }
            if !lrefs.is_empty() {
                summary.def_local_refs.push((name.to_owned(), lrefs));
            }
        };

        for (fi, f) in ir.functions.iter().enumerate() {
            if f.meta.linkage == Linkage::AvailableExternally {
                continue;
            }
            let (grefs, lrefs) =
                collect_func_refs(ir, f, &func_local_ids, &data_local_ids, &is_data_extern);
            let in_used = used_set.contains(f.name.as_str());
            let sec_root = meta
                .fn_link_sections
                .get(&f.id)
                .is_some_and(|s| is_root_link_section(s));
            if let Some(lid) = func_local_ids[fi] {
                summary.local_nodes[lid as usize] = (grefs, lrefs);
                if (in_used || sec_root) && seen_root_local.insert(lid) {
                    summary.root_local_nodes.push(lid);
                }
            } else {
                summary.defined_funcs.push(f.name.clone());
                record_global_refs(&f.name, grefs, lrefs);
                if in_used && seen_used.insert(f.name.clone()) {
                    summary.used_symbols.push(f.name.clone());
                }
                if sec_root && seen_root_sec.insert(f.name.clone()) {
                    summary.root_link_section_syms.push(f.name.clone());
                }
            }
        }

        for (ai, a) in ir.aliases.iter().enumerate() {
            if a.linkage == Linkage::AvailableExternally {
                continue;
            }
            let mut grefs = Vec::new();
            let mut lrefs = Vec::new();
            let mut global_target: Option<String> = None;
            match ir.func_index.get(a.target.index()).copied() {
                Some(FuncEntry::Defined(tfi)) => {
                    let tfi_u = tfi as usize;
                    if let Some(&Some(tlid)) = func_local_ids.get(tfi_u) {
                        lrefs.push(tlid);
                    } else if let Some(tf) = ir.functions.get(tfi_u) {
                        grefs.push(tf.name.clone());
                        global_target = Some(tf.name.clone());
                    }
                }
                Some(FuncEntry::Extern(tei)) => {
                    if let Some(ext) = ir.extern_funcs.get(tei as usize) {
                        grefs.push(ext.name.clone());
                        global_target = Some(ext.name.clone());
                    }
                }
                None => {}
            }
            let in_used = used_set.contains(a.name.as_str());
            if let Some(lid) = fn_alias_local_ids[ai] {
                summary.local_nodes[lid as usize] = (grefs, lrefs);
                if in_used && seen_root_local.insert(lid) {
                    summary.root_local_nodes.push(lid);
                }
            } else {
                summary.defined_funcs.push(a.name.clone());
                if let Some(tgt) = global_target {
                    summary.aliases.push((a.name.clone(), tgt));
                }
                record_global_refs(&a.name, grefs, lrefs);
                if in_used && seen_used.insert(a.name.clone()) {
                    summary.used_symbols.push(a.name.clone());
                }
            }
        }

        for (di, d) in ir.data_objects.iter().enumerate() {
            if is_data_extern[di] {
                continue;
            }
            let did = DataId::from_usize(di);
            let mut rc = RefCollector::new(ir, &func_local_ids, &data_local_ids, &is_data_extern);

            let mut global_alias_target: Option<String> = None;
            if let Some(&tdid) = alias_targets.get(&did) {
                let tdi = tdid.index();
                if let Some(td) = ir.data_objects.get(tdi)
                    && !is_data_extern[tdi]
                    && data_local_ids[tdi].is_none()
                {
                    global_alias_target = Some(td.name.clone());
                }
                rc.push_data(tdid);
            }
            for r in &d.relocs {
                match r.target {
                    GlobalRef::Data(tdid) => rc.push_data(tdid),
                    GlobalRef::Func(fid) => rc.push_func(fid),
                }
            }
            let (grefs, lrefs) = rc.finish();

            let in_used = used_set.contains(d.name.as_str());
            let sec_root = meta
                .data_link_sections
                .get(&did)
                .is_some_and(|s| is_root_link_section(s));
            if let Some(lid) = data_local_ids[di] {
                summary.local_nodes[lid as usize] = (grefs, lrefs);
                if (in_used || sec_root) && seen_root_local.insert(lid) {
                    summary.root_local_nodes.push(lid);
                }
            } else {
                summary.defined_data.push(d.name.clone());
                if let Some(tgt) = global_alias_target {
                    summary.aliases.push((d.name.clone(), tgt));
                }
                record_global_refs(&d.name, grefs, lrefs);
                if in_used && seen_used.insert(d.name.clone()) {
                    summary.used_symbols.push(d.name.clone());
                }
                if sec_root && seen_root_sec.insert(d.name.clone()) {
                    summary.root_link_section_syms.push(d.name.clone());
                }
            }
        }

        summary
    }

    /// Encodes this summary into the compact deduplicated binary `WZRS` v1 wire format.
    pub fn to_binary_bytes(&self) -> Vec<u8> {
        fn intern<'a>(
            strings: &mut Vec<&'a str>,
            intern_map: &mut FxHashMap<&'a str, u32>,
            s: &'a str,
        ) -> u32 {
            if let Some(&id) = intern_map.get(s) {
                return id;
            }
            let id = u32::try_from(strings.len()).expect("WZRS string table overflow");
            strings.push(s);
            intern_map.insert(s, id);
            id
        }

        let mut strings: Vec<&str> = Vec::new();
        let mut intern_map: FxHashMap<&str, u32> = FxHashMap::default();

        let def_funcs: Vec<u32> = self
            .defined_funcs
            .iter()
            .map(|s| intern(&mut strings, &mut intern_map, s))
            .collect();
        let def_data: Vec<u32> = self
            .defined_data
            .iter()
            .map(|s| intern(&mut strings, &mut intern_map, s))
            .collect();
        let aliases: Vec<(u32, u32)> = self
            .aliases
            .iter()
            .map(|(a, t)| {
                (
                    intern(&mut strings, &mut intern_map, a),
                    intern(&mut strings, &mut intern_map, t),
                )
            })
            .collect();
        let used: Vec<u32> = self
            .used_symbols
            .iter()
            .map(|s| intern(&mut strings, &mut intern_map, s))
            .collect();
        let root_secs: Vec<u32> = self
            .root_link_section_syms
            .iter()
            .map(|s| intern(&mut strings, &mut intern_map, s))
            .collect();
        let def_refs: Vec<(u32, Vec<u32>)> = self
            .def_refs
            .iter()
            .map(|(k, vs)| {
                (
                    intern(&mut strings, &mut intern_map, k),
                    vs.iter()
                        .map(|v| intern(&mut strings, &mut intern_map, v))
                        .collect(),
                )
            })
            .collect();
        let def_local_refs: Vec<(u32, &[u32])> = self
            .def_local_refs
            .iter()
            .map(|(k, vs)| (intern(&mut strings, &mut intern_map, k), vs.as_slice()))
            .collect();
        let local_nodes: Vec<(Vec<u32>, &[u32])> = self
            .local_nodes
            .iter()
            .map(|(gs, ls)| {
                (
                    gs.iter()
                        .map(|g| intern(&mut strings, &mut intern_map, g))
                        .collect(),
                    ls.as_slice(),
                )
            })
            .collect();

        let flags = if self.has_global_asm {
            WZRS_FLAG_HAS_GLOBAL_ASM
        } else {
            0
        };
        let mut out = Vec::with_capacity(
            WZRS_HEADER_SIZE
                + strings.iter().map(|s| 4 + s.len()).sum::<usize>()
                + (def_funcs.len()
                    + def_data.len()
                    + aliases.len() * 2
                    + used.len()
                    + root_secs.len()
                    + self.root_local_nodes.len()
                    + 16)
                    * 4,
        );
        out.extend_from_slice(&WZRS_MAGIC);
        out.extend_from_slice(&WZRS_VERSION_1.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&(strings.len() as u32).to_le_bytes());

        for s in &strings {
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }

        let write_u32_list = |buf: &mut Vec<u8>, items: &[u32]| {
            buf.extend_from_slice(&(items.len() as u32).to_le_bytes());
            for &x in items {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        };

        write_u32_list(&mut out, &def_funcs);
        write_u32_list(&mut out, &def_data);
        out.extend_from_slice(&(aliases.len() as u32).to_le_bytes());
        for &(a, t) in &aliases {
            out.extend_from_slice(&a.to_le_bytes());
            out.extend_from_slice(&t.to_le_bytes());
        }
        write_u32_list(&mut out, &used);
        write_u32_list(&mut out, &root_secs);
        out.extend_from_slice(&(def_refs.len() as u32).to_le_bytes());
        for (k, vs) in &def_refs {
            out.extend_from_slice(&k.to_le_bytes());
            write_u32_list(&mut out, vs);
        }
        out.extend_from_slice(&(def_local_refs.len() as u32).to_le_bytes());
        for (k, vs) in &def_local_refs {
            out.extend_from_slice(&k.to_le_bytes());
            write_u32_list(&mut out, vs);
        }
        out.extend_from_slice(&(local_nodes.len() as u32).to_le_bytes());
        for (gs, ls) in &local_nodes {
            write_u32_list(&mut out, gs);
            write_u32_list(&mut out, ls);
        }
        write_u32_list(&mut out, &self.root_local_nodes);
        out
    }

    /// Strictly bounds-checked decoder for `WZRS` v1 binary summaries.
    pub fn from_binary_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < WZRS_HEADER_SIZE {
            return Err(format!(
                "WZRS summary too short: {} bytes (minimum {WZRS_HEADER_SIZE})",
                bytes.len()
            ));
        }
        if bytes[0..4] != WZRS_MAGIC {
            return Err("invalid WZRS magic bytes".to_owned());
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != WZRS_VERSION_1 {
            return Err(format!("unsupported WZRS version {version}"));
        }
        let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
        let str_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let mut cursor = WZRS_HEADER_SIZE;

        let read_u32 = |cur: &mut usize| -> Result<u32, String> {
            let end = cur
                .checked_add(4)
                .filter(|&e| e <= bytes.len())
                .ok_or_else(|| "truncated WZRS u32".to_owned())?;
            let val = u32::from_le_bytes([
                bytes[*cur],
                bytes[*cur + 1],
                bytes[*cur + 2],
                bytes[*cur + 3],
            ]);
            *cur = end;
            Ok(val)
        };

        let max_strings = bytes.len().saturating_sub(cursor) / 4;
        if str_count > max_strings {
            return Err("WZRS string count exceeds remaining payload".to_owned());
        }
        let mut strings: Vec<&str> = Vec::with_capacity(str_count);
        for _ in 0..str_count {
            let len = read_u32(&mut cursor)? as usize;
            let end = cursor
                .checked_add(len)
                .filter(|&e| e <= bytes.len())
                .ok_or_else(|| "truncated WZRS string bytes".to_owned())?;
            let s = std::str::from_utf8(&bytes[cursor..end])
                .map_err(|_| "invalid UTF-8 in WZRS string table".to_owned())?;
            strings.push(s);
            cursor = end;
        }

        let get_str = |idx: u32| -> Result<String, String> {
            strings
                .get(idx as usize)
                .map(|s| (*s).to_owned())
                .ok_or_else(|| format!("WZRS string index {idx} out of bounds"))
        };
        let read_count = |cur: &mut usize, elem_bytes: usize| -> Result<usize, String> {
            let count = read_u32(cur)? as usize;
            let max_possible = bytes.len().saturating_sub(*cur) / elem_bytes;
            if count > max_possible {
                return Err("WZRS section count exceeds remaining payload".to_owned());
            }
            Ok(count)
        };
        let read_str_list = |cur: &mut usize| -> Result<Vec<String>, String> {
            let count = read_count(cur, 4)?;
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                out.push(get_str(read_u32(cur)?)?);
            }
            Ok(out)
        };
        let read_u32_list = |cur: &mut usize| -> Result<Vec<u32>, String> {
            let count = read_count(cur, 4)?;
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                out.push(read_u32(cur)?);
            }
            Ok(out)
        };

        let defined_funcs = read_str_list(&mut cursor)?;
        let defined_data = read_str_list(&mut cursor)?;
        let alias_count = read_count(&mut cursor, 8)?;
        let mut aliases = Vec::with_capacity(alias_count);
        for _ in 0..alias_count {
            let a = get_str(read_u32(&mut cursor)?)?;
            let t = get_str(read_u32(&mut cursor)?)?;
            aliases.push((a, t));
        }
        let used_symbols = read_str_list(&mut cursor)?;
        let root_link_section_syms = read_str_list(&mut cursor)?;
        let def_refs_count = read_count(&mut cursor, 8)?;
        let mut def_refs = Vec::with_capacity(def_refs_count);
        for _ in 0..def_refs_count {
            let k = get_str(read_u32(&mut cursor)?)?;
            let vs = read_str_list(&mut cursor)?;
            def_refs.push((k, vs));
        }
        let def_local_count = read_count(&mut cursor, 8)?;
        let mut def_local_refs = Vec::with_capacity(def_local_count);
        for _ in 0..def_local_count {
            let k = get_str(read_u32(&mut cursor)?)?;
            let ls = read_u32_list(&mut cursor)?;
            def_local_refs.push((k, ls));
        }
        let local_count = read_count(&mut cursor, 8)?;
        let mut local_nodes = Vec::with_capacity(local_count);
        for _ in 0..local_count {
            let gs = read_str_list(&mut cursor)?;
            let ls = read_u32_list(&mut cursor)?;
            local_nodes.push((gs, ls));
        }
        let root_local_nodes = read_u32_list(&mut cursor)?;

        if cursor != bytes.len() {
            return Err(format!(
                "WZRS trailing bytes: consumed {cursor} of {}",
                bytes.len()
            ));
        }

        // Validate every local node index up front so callers never need bounds fallbacks.
        let n_locals = local_nodes.len() as u32;
        for (_, ls) in &def_local_refs {
            if ls.iter().any(|&id| id >= n_locals) {
                return Err("WZRS def_local_refs index out of bounds".to_owned());
            }
        }
        for (_, ls) in &local_nodes {
            if ls.iter().any(|&id| id >= n_locals) {
                return Err("WZRS local_nodes edge index out of bounds".to_owned());
            }
        }
        if root_local_nodes.iter().any(|&id| id >= n_locals) {
            return Err("WZRS root_local_nodes index out of bounds".to_owned());
        }

        Ok(Self {
            defined_funcs,
            defined_data,
            aliases,
            used_symbols,
            root_link_section_syms,
            has_global_asm: (flags & WZRS_FLAG_HAS_GLOBAL_ASM) != 0,
            def_refs,
            def_local_refs,
            local_nodes,
            root_local_nodes,
        })
    }
}

fn linkage_to_tag(linkage: Linkage) -> u8 {
    match linkage {
        Linkage::External => 0,
        Linkage::Internal => 1,
        Linkage::Private => 2,
        Linkage::WeakOdr => 3,
        Linkage::LinkOnceOdr => 4,
        Linkage::WeakAny => 5,
        Linkage::LinkOnceAny => 6,
        Linkage::AvailableExternally => 7,
        Linkage::Common => 8,
    }
}

fn linkage_from_tag(tag: u64) -> Option<Linkage> {
    match tag {
        0 => Some(Linkage::External),
        1 => Some(Linkage::Internal),
        2 => Some(Linkage::Private),
        3 => Some(Linkage::WeakOdr),
        4 => Some(Linkage::LinkOnceOdr),
        5 => Some(Linkage::WeakAny),
        6 => Some(Linkage::LinkOnceAny),
        7 => Some(Linkage::AvailableExternally),
        8 => Some(Linkage::Common),
        _ => None,
    }
}

fn visibility_to_tag(vis: Visibility) -> u8 {
    match vis {
        Visibility::Default => 0,
        Visibility::Hidden => 1,
        Visibility::Protected => 2,
    }
}

fn visibility_from_tag(tag: u64) -> Option<Visibility> {
    match tag {
        0 => Some(Visibility::Default),
        1 => Some(Visibility::Hidden),
        2 => Some(Visibility::Protected),
        _ => None,
    }
}

/// Encodes a full [`WzModule`] (SSA IR plus all side-table metadata) into a
/// BLAKE3-verified `WZLT` v1 envelope.
pub fn encode_wzlt_bundle_full(module: &WzModule, is_thin: bool) -> Result<Vec<u8>, String> {
    let meta = WzModuleMeta::from_module(module);
    encode_wzlt_bundle_with_meta(&module.ir, &meta, is_thin)
}

/// Encodes a `wz_ir::Module` into a BLAKE3-verified `WZLT` v1 envelope.
pub fn encode_wzlt_bundle(
    module_name: &str,
    ir: &Module,
    is_thin: bool,
) -> Result<Vec<u8>, String> {
    encode_wzlt_bundle_with_externs(module_name, ir, &FxHashSet::default(), is_thin)
}

/// Encodes a `wz_ir::Module` and its `extern_data` declaration set into a
/// BLAKE3-verified `WZLT` v1 envelope.
pub fn encode_wzlt_bundle_with_externs(
    module_name: &str,
    ir: &Module,
    extern_data: &FxHashSet<DataId>,
    is_thin: bool,
) -> Result<Vec<u8>, String> {
    let meta = WzModuleMeta::with_extern_data(module_name, extern_data.clone());
    encode_wzlt_bundle_with_meta(ir, &meta, is_thin)
}

const TARGET_META_BIN_VERSION: u8 = 0x01;

fn write_uleb128(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7f) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

fn read_uleb128(bytes: &[u8], cursor: &mut usize) -> Result<u64, String> {
    let mut result = 0u64;
    let mut shift = 0u32;
    loop {
        let &byte = bytes
            .get(*cursor)
            .ok_or_else(|| "truncated TargetMeta varint".to_owned())?;
        *cursor += 1;
        if shift == 63 && byte > 1 {
            return Err("TargetMeta varint overflow".to_owned());
        }
        result |= u64::from(byte & 0x7f) << shift;
        if (byte & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
        if shift > 63 {
            return Err("TargetMeta varint overflow".to_owned());
        }
    }
}

fn read_meta_u32(bytes: &[u8], cursor: &mut usize) -> Result<u32, String> {
    let v = read_uleb128(bytes, cursor)?;
    u32::try_from(v).map_err(|_| "TargetMeta u32 out of range".to_owned())
}

fn read_meta_count(bytes: &[u8], cursor: &mut usize, min_entry_bytes: usize) -> Result<usize, String> {
    let raw = read_uleb128(bytes, cursor)?;
    let count = usize::try_from(raw).map_err(|_| "TargetMeta count overflow".to_owned())?;
    let rem = bytes.len().saturating_sub(*cursor);
    if min_entry_bytes > 0 && count > rem / min_entry_bytes {
        return Err("TargetMeta count exceeds remaining bytes".to_owned());
    }
    Ok(count)
}

fn write_meta_str(out: &mut Vec<u8>, s: &str) {
    write_uleb128(out, s.len() as u64);
    out.extend_from_slice(s.as_bytes());
}

fn read_meta_str<'a>(bytes: &'a [u8], cursor: &mut usize) -> Result<&'a str, String> {
    let len_u64 = read_uleb128(bytes, cursor)?;
    let len = usize::try_from(len_u64).map_err(|_| "TargetMeta string length overflow".to_owned())?;
    let end = cursor
        .checked_add(len)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| "truncated TargetMeta string".to_owned())?;
    let s = std::str::from_utf8(&bytes[*cursor..end])
        .map_err(|_| "invalid UTF-8 in TargetMeta string".to_owned())?;
    *cursor = end;
    Ok(s)
}

fn encode_target_meta_binary(
    meta: &WzModuleMeta,
    is_thin: bool,
    extern_ids: &[u32],
    fn_sections: &[(u32, &str)],
    data_sections: &[(u32, &str)],
    fn_aligns: &[(u32, u32)],
    data_aliases: &[(u32, u32, u8, u8)],
) -> Vec<u8> {
    let est = 16
        + meta.module_name.len()
        + extern_ids.len() * 2
        + fn_sections.len() * 8
        + data_sections.len() * 8
        + fn_aligns.len() * 3
        + data_aliases.len() * 6
        + meta.used_symbols.len() * 16;
    let mut out = Vec::with_capacity(est);
    out.push(TARGET_META_BIN_VERSION);
    out.push(u8::from(is_thin));
    write_meta_str(&mut out, &meta.module_name);

    write_uleb128(&mut out, extern_ids.len() as u64);
    for &id in extern_ids {
        write_uleb128(&mut out, u64::from(id));
    }

    write_uleb128(&mut out, fn_sections.len() as u64);
    for &(id, sec) in fn_sections {
        write_uleb128(&mut out, u64::from(id));
        write_meta_str(&mut out, sec);
    }

    write_uleb128(&mut out, data_sections.len() as u64);
    for &(id, sec) in data_sections {
        write_uleb128(&mut out, u64::from(id));
        write_meta_str(&mut out, sec);
    }

    write_uleb128(&mut out, fn_aligns.len() as u64);
    for &(id, align) in fn_aligns {
        write_uleb128(&mut out, u64::from(id));
        write_uleb128(&mut out, u64::from(align));
    }

    write_uleb128(&mut out, data_aliases.len() as u64);
    for &(a, t, l, v) in data_aliases {
        write_uleb128(&mut out, u64::from(a));
        write_uleb128(&mut out, u64::from(t));
        out.push(l);
        out.push(v);
    }

    write_uleb128(&mut out, meta.used_symbols.len() as u64);
    for sym in &meta.used_symbols {
        write_meta_str(&mut out, sym);
    }
    out
}

fn decode_target_meta_binary(
    payload: &[u8],
    ir: &Module,
    meta: &mut WzModuleMeta,
) -> Result<(), String> {
    let mut cursor = 0usize;
    let ver = *payload
        .get(cursor)
        .ok_or_else(|| "empty binary TargetMeta".to_owned())?;
    cursor += 1;
    if ver != TARGET_META_BIN_VERSION {
        return Err(format!("unsupported binary TargetMeta version {ver}"));
    }
    let _flags = *payload
        .get(cursor)
        .ok_or_else(|| "truncated binary TargetMeta flags".to_owned())?;
    cursor += 1;

    meta.module_name = read_meta_str(payload, &mut cursor)?.to_owned();

    let ext_count = read_meta_count(payload, &mut cursor, 1)?;
    for _ in 0..ext_count {
        let raw = read_meta_u32(payload, &mut cursor)?;
        let did = DataId::new(raw);
        if did.index() < ir.data_objects.len() {
            meta.extern_data.insert(did);
        }
    }

    let fn_sec_count = read_meta_count(payload, &mut cursor, 2)?;
    for _ in 0..fn_sec_count {
        let raw = read_meta_u32(payload, &mut cursor)?;
        let sec = read_meta_str(payload, &mut cursor)?;
        let fid = FuncId::new(raw);
        if fid.index() < ir.func_index.len() {
            meta.fn_link_sections.insert(fid, sec.to_owned());
        }
    }

    let data_sec_count = read_meta_count(payload, &mut cursor, 2)?;
    for _ in 0..data_sec_count {
        let raw = read_meta_u32(payload, &mut cursor)?;
        let sec = read_meta_str(payload, &mut cursor)?;
        let did = DataId::new(raw);
        if did.index() < ir.data_objects.len() {
            meta.data_link_sections.insert(did, sec.to_owned());
        }
    }

    let fn_align_count = read_meta_count(payload, &mut cursor, 2)?;
    for _ in 0..fn_align_count {
        let raw = read_meta_u32(payload, &mut cursor)?;
        let align = read_meta_u32(payload, &mut cursor)?;
        let fid = FuncId::new(raw);
        if fid.index() < ir.func_index.len() {
            meta.fn_aligns.insert(fid, align);
        }
    }

    let alias_count = read_meta_count(payload, &mut cursor, 4)?;
    for _ in 0..alias_count {
        let a = read_meta_u32(payload, &mut cursor)?;
        let t = read_meta_u32(payload, &mut cursor)?;
        let l_tag = *payload
            .get(cursor)
            .ok_or_else(|| "truncated TargetMeta data_alias linkage".to_owned())?;
        cursor += 1;
        let v_tag = *payload
            .get(cursor)
            .ok_or_else(|| "truncated TargetMeta data_alias visibility".to_owned())?;
        cursor += 1;
        let (Some(l), Some(v)) = (
            linkage_from_tag(u64::from(l_tag)),
            visibility_from_tag(u64::from(v_tag)),
        ) else {
            continue;
        };
        let ad = DataId::new(a);
        let td = DataId::new(t);
        if ad.index() < ir.data_objects.len() && td.index() < ir.data_objects.len() {
            meta.data_aliases.push((ad, td, l, v));
        }
    }

    let used_count = read_meta_count(payload, &mut cursor, 1)?;
    meta.used_symbols.reserve(used_count);
    for _ in 0..used_count {
        meta.used_symbols
            .push(read_meta_str(payload, &mut cursor)?.to_owned());
    }

    if cursor != payload.len() {
        return Err(format!(
            "TargetMeta trailing bytes: consumed {cursor} of {}",
            payload.len()
        ));
    }
    Ok(())
}

/// Encodes a `wz_ir::Module` together with all [`WzModuleMeta`] side tables into a
/// deterministic BLAKE3-verified `WZLT` v1 envelope.
pub fn encode_wzlt_bundle_with_meta(
    ir: &Module,
    meta: &WzModuleMeta,
    is_thin: bool,
) -> Result<Vec<u8>, String> {
    let wzir_bytes = encode_module(ir);

    let mut extern_ids: Vec<u32> = meta.extern_data.iter().map(|d| d.raw()).collect();
    extern_ids.sort_unstable();

    let mut fn_sections: Vec<(u32, &str)> = meta
        .fn_link_sections
        .iter()
        .map(|(f, s)| (f.raw(), s.as_str()))
        .collect();
    fn_sections.sort_unstable();

    let mut data_sections: Vec<(u32, &str)> = meta
        .data_link_sections
        .iter()
        .map(|(d, s)| (d.raw(), s.as_str()))
        .collect();
    data_sections.sort_unstable();

    let mut fn_aligns: Vec<(u32, u32)> = meta
        .fn_aligns
        .iter()
        .map(|(f, a)| (f.raw(), *a))
        .collect();
    fn_aligns.sort_unstable();

    let data_aliases: Vec<(u32, u32, u8, u8)> = meta
        .data_aliases
        .iter()
        .map(|&(a, t, l, v)| (a.raw(), t.raw(), linkage_to_tag(l), visibility_to_tag(v)))
        .collect();

    let target_meta = encode_target_meta_binary(
        meta,
        is_thin,
        &extern_ids,
        &fn_sections,
        &data_sections,
        &fn_aligns,
        &data_aliases,
    );
    let mut flags = if is_thin { WZLT_FLAG_THIN_LTO } else { 0 };
    if meta.pre_lto_optimized {
        flags |= WZLT_FLAG_PRE_LTO_DONE;
    }
    let reach_summary = WzSymbolSummary::from_ir_and_meta(ir, meta).to_binary_bytes();
    let mut builder = LtoEnvelopeBuilder::with_flags(flags);
    builder
        .add_record(RecordKind::WzirBitcode, 0, wzir_bytes)
        .add_record(RecordKind::TargetMeta, 0, target_meta)
        .add_record(RecordKind::ReachSummary, 0, reach_summary);
    // Only emit JSON `ModuleSummary` for ThinLocal/ThinLTO bitcode where `prepare_thin`
    // indexes summaries without decoding IR. Lazy `.rlib` bundles (`!is_thin`) are read
    // via `decode_wzlt_bundle_full` directly, and `decode_wzlt_summary` already falls back
    // to decoding IR if ever invoked on a non-thin bundle.
    if is_thin {
        let sym_summary =
            ModuleSymbolSummary::from_ir_with_used(&meta.module_name, ir, &meta.used_symbols)
                .to_json_bytes();
        builder.add_record(RecordKind::ModuleSummary, 0, sym_summary);
    }
    builder
        .encode()
        .map_err(|e| format!("failed to encode WZLT v1 envelope: {e}"))
}

/// Strictly validates and decodes a `WZLT` v1 envelope (or raw `WZIR` v2 bytes)
/// back into a `wz_ir::Module`.
pub fn decode_wzlt_module(bytes: &[u8]) -> Result<Module, String> {
    decode_wzlt_bundle_full(bytes).map(|(m, _)| m)
}

/// Strictly validates and decodes a `WZLT` v1 envelope (or raw `WZIR` v2 bytes)
/// back into a `(wz_ir::Module, extern_data)` pair.
pub fn decode_wzlt_module_with_externs(bytes: &[u8]) -> Result<(Module, FxHashSet<DataId>), String> {
    decode_wzlt_bundle_full(bytes).map(|(m, meta)| (m, meta.extern_data))
}

/// Strictly validates and decodes a `WZLT` v1 envelope (or raw `WZIR` v2 bytes)
/// back into a `(wz_ir::Module, WzModuleMeta)` pair preserving every side table.
pub fn decode_wzlt_bundle_full(bytes: &[u8]) -> Result<(Module, WzModuleMeta), String> {
    if bytes.starts_with(b"WZLT") {
        let env =
            LtoEnvelopeRef::decode(bytes).map_err(|e| format!("invalid WZLT v1 envelope: {e}"))?;
        let rec = env
            .first_of_kind(RecordKind::WzirBitcode)
            .ok_or_else(|| "WZLT v1 envelope missing WzirBitcode record".to_string())?;
        let ir = decode_module(rec.payload)
            .map_err(|e| format!("invalid WZIR v2 payload inside WZLT: {e}"))?;
        let mut meta = WzModuleMeta {
            pre_lto_optimized: (env.flags() & WZLT_FLAG_PRE_LTO_DONE) != 0,
            ..WzModuleMeta::default()
        };
        if let Some(meta_rec) = env.first_of_kind(RecordKind::TargetMeta) {
            if meta_rec.payload.first().is_some_and(|&v| v < 0x20) {
                decode_target_meta_binary(meta_rec.payload, &ir, &mut meta)
                    .map_err(|e| format!("invalid binary TargetMeta in WZLT: {e}"))?;
            } else if meta_rec.payload.first() == Some(&b'{')
                && let Ok(val) = serde_json::from_slice::<serde_json::Value>(meta_rec.payload)
            {
                if let Some(name) = val.get("module_name").and_then(|v| v.as_str()) {
                    meta.module_name = name.to_owned();
                }
                if let Some(arr) = val.get("extern_data").and_then(|v| v.as_array()) {
                    for item in arr {
                        if let Some(raw) = item.as_u64()
                            && let Ok(raw_u32) = u32::try_from(raw)
                        {
                            let did = DataId::new(raw_u32);
                            if did.index() < ir.data_objects.len() {
                                meta.extern_data.insert(did);
                            }
                        }
                    }
                }
                if let Some(arr) = val.get("fn_link_sections").and_then(|v| v.as_array()) {
                    for entry in arr {
                        if let Some(pair) = entry.as_array()
                            && pair.len() == 2
                            && let Some(raw) = pair[0].as_u64().and_then(|n| u32::try_from(n).ok())
                            && let Some(sec) = pair[1].as_str()
                        {
                            let fid = FuncId::new(raw);
                            if fid.index() < ir.func_index.len() {
                                meta.fn_link_sections.insert(fid, sec.to_owned());
                            }
                        }
                    }
                }
                if let Some(arr) = val.get("data_link_sections").and_then(|v| v.as_array()) {
                    for entry in arr {
                        if let Some(pair) = entry.as_array()
                            && pair.len() == 2
                            && let Some(raw) = pair[0].as_u64().and_then(|n| u32::try_from(n).ok())
                            && let Some(sec) = pair[1].as_str()
                        {
                            let did = DataId::new(raw);
                            if did.index() < ir.data_objects.len() {
                                meta.data_link_sections.insert(did, sec.to_owned());
                            }
                        }
                    }
                }
                if let Some(arr) = val.get("fn_aligns").and_then(|v| v.as_array()) {
                    for entry in arr {
                        if let Some(pair) = entry.as_array()
                            && pair.len() == 2
                            && let Some(raw) = pair[0].as_u64().and_then(|n| u32::try_from(n).ok())
                            && let Some(align) = pair[1].as_u64().and_then(|n| u32::try_from(n).ok())
                        {
                            let fid = FuncId::new(raw);
                            if fid.index() < ir.func_index.len() {
                                meta.fn_aligns.insert(fid, align);
                            }
                        }
                    }
                }
                if let Some(arr) = val.get("data_aliases").and_then(|v| v.as_array()) {
                    for entry in arr {
                        if let Some(quad) = entry.as_array()
                            && quad.len() == 4
                            && let Some(a) = quad[0].as_u64().and_then(|n| u32::try_from(n).ok())
                            && let Some(t) = quad[1].as_u64().and_then(|n| u32::try_from(n).ok())
                            && let Some(l) = quad[2].as_u64().and_then(linkage_from_tag)
                            && let Some(v) = quad[3].as_u64().and_then(visibility_from_tag)
                        {
                            let ad = DataId::new(a);
                            let td = DataId::new(t);
                            if ad.index() < ir.data_objects.len() && td.index() < ir.data_objects.len() {
                                meta.data_aliases.push((ad, td, l, v));
                            }
                        }
                    }
                }
                if let Some(arr) = val.get("used_symbols").and_then(|v| v.as_array()) {
                    for item in arr {
                        if let Some(s) = item.as_str() {
                            meta.used_symbols.push(s.to_owned());
                        }
                    }
                }
            }
        }
        Ok((ir, meta))
    } else if bytes.starts_with(b"WZIR") {
        let ir =
            decode_module(bytes).map_err(|e| format!("invalid WZIR v2 payload: {e}"))?;
        Ok((ir, WzModuleMeta::default()))
    } else {
        Err(format!(
            "unrecognized pre-LTO bitcode magic ({} bytes; expected WZLT or WZIR)",
            bytes.len()
        ))
    }
}

/// Extracts the `ModuleSymbolSummary` from a `WZLT` v1 envelope without decoding
/// the full SSA IR bodies (fast path for ThinLTO indexing).
pub fn decode_wzlt_summary(bytes: &[u8]) -> Result<ModuleSymbolSummary, String> {
    let env =
        LtoEnvelopeRef::decode(bytes).map_err(|e| format!("invalid WZLT v1 envelope: {e}"))?;
    if let Some(rec) = env.first_of_kind(RecordKind::ModuleSummary) {
        return ModuleSymbolSummary::from_json_bytes(rec.payload);
    }
    let (ir, meta) = decode_wzlt_bundle_full(bytes)?;
    Ok(ModuleSymbolSummary::from_ir_with_used(
        &meta.module_name,
        &ir,
        &meta.used_symbols,
    ))
}

/// Extracts only the compact binary [`WzSymbolSummary`] (`RecordKind::ReachSummary`)
/// and envelope flags using header-only record lookup — skipping BLAKE3 hashing and
/// `WZIR` deserialization. Returns `None` for legacy bundles without `ReachSummary`
/// or raw `WZIR` payloads so callers conservatively fall back to full decoding.
pub fn decode_wzlt_reach_summary_and_flags(bytes: &[u8]) -> Option<(u16, WzSymbolSummary)> {
    let (flags, rec) =
        LtoEnvelopeRef::find_record_header_only(bytes, RecordKind::ReachSummary)
            .ok()
            .flatten()?;
    let summary = WzSymbolSummary::from_binary_bytes(rec.payload).ok()?;
    Some((flags, summary))
}

/// Extracts only the compact binary [`WzSymbolSummary`] (`RecordKind::ReachSummary`)
/// without hashing or decoding `WzirBitcode`.
pub fn decode_wzlt_reach_summary(bytes: &[u8]) -> Option<WzSymbolSummary> {
    decode_wzlt_reach_summary_and_flags(bytes).map(|(_, s)| s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{CallingConv, DataSection, ModuleBuilder, Signature, TypeId};
    use wz_target::TargetSpec;

    fn sample_target() -> TargetSpec {
        TargetSpec::parse("aarch64-apple-darwin").expect("parse target")
    }

    #[test]
    fn wzlt_flag_pre_lto_done_roundtrips_both_states() {
        let ir = Module::new(sample_target());
        for done in [false, true] {
            let meta = WzModuleMeta {
                module_name: "cgu.0".to_owned(),
                pre_lto_optimized: done,
                ..WzModuleMeta::default()
            };
            let encoded = encode_wzlt_bundle_with_meta(&ir, &meta, false).expect("encode");
            let env = LtoEnvelopeRef::decode(&encoded).expect("decode env");
            assert_eq!((env.flags() & WZLT_FLAG_PRE_LTO_DONE) != 0, done);
            assert_eq!(env.flags() & WZLT_FLAG_THIN_LTO, 0);

            let (_decoded_ir, decoded_meta) = decode_wzlt_bundle_full(&encoded).expect("decode");
            assert_eq!(decoded_meta.pre_lto_optimized, done);
            assert_eq!(decoded_meta.module_name, "cgu.0");
        }
    }

    #[test]
    fn wz_symbol_summary_roundtrips_and_tracks_local_and_global_edges() {
        let target = sample_target();
        let mut mb = ModuleBuilder::new(target);
        let sig_v = Signature::new(vec![], vec![], CallingConv::C);
        let ext_callee = mb.declare_extern("ext_callee", sig_v.clone());
        let helper = mb.declare_function_sig("priv_helper", sig_v.clone());
        let entry = mb.declare_function_sig("pub_entry", sig_v);
        mb.module_mut()
            .defined_func_mut(helper)
            .unwrap()
            .meta
            .linkage = Linkage::Internal;
        {
            let mut b = mb.build_function(helper);
            let bb = b.create_block();
            b.switch_to_block(bb);
            b.call(ext_callee, &[], TypeId::VOID, None, None);
            b.ret(&[]);
            b.finish();
        }
        let ro_data = mb.add_data("priv_ro", 8, DataSection::Rodata, vec![1, 2, 3, 4]);
        mb.module_mut().data_objects[ro_data.index()].linkage = Linkage::Internal;
        let global_data = mb.add_data("GLOBAL_SYM", 8, DataSection::Data, vec![0; 8]);
        mb.add_data_reloc(ro_data, 0, GlobalRef::Data(global_data), 0);
        {
            let mut b = mb.build_function(entry);
            let bb = b.create_block();
            b.switch_to_block(bb);
            b.call(helper, &[], TypeId::VOID, None, None);
            let _ = b.addr_of_data(ro_data);
            b.ret(&[]);
            b.finish();
        }
        mb.add_alias("pub_alias", entry, Linkage::External, Visibility::Default);
        mb.add_global_asm(".nop");
        let ir = mb.finish();

        let mut meta = WzModuleMeta {
            module_name: "mod_a".to_owned(),
            used_symbols: vec!["pub_entry".to_owned()],
            pre_lto_optimized: true,
            ..WzModuleMeta::default()
        };
        meta.fn_link_sections
            .insert(entry, "__DATA,__mod_init_func".to_owned());
        meta.fn_link_sections
            .insert(helper, ".init_array".to_owned());

        let encoded = encode_wzlt_bundle_with_meta(&ir, &meta, false).expect("encode");
        let (flags, summary) =
            decode_wzlt_reach_summary_and_flags(&encoded).expect("header-only summary");
        assert_ne!(flags & WZLT_FLAG_PRE_LTO_DONE, 0);
        assert!(summary.has_global_asm);
        assert!(summary.defined_funcs.contains(&"pub_entry".to_owned()));
        assert!(summary.defined_funcs.contains(&"pub_alias".to_owned()));
        assert!(!summary.defined_funcs.contains(&"priv_helper".to_owned()));
        assert!(summary.defined_data.contains(&"GLOBAL_SYM".to_owned()));
        assert!(
            summary
                .aliases
                .contains(&("pub_alias".to_owned(), "pub_entry".to_owned()))
        );
        assert!(summary.used_symbols.contains(&"pub_entry".to_owned()));
        assert!(
            summary
                .root_link_section_syms
                .contains(&"pub_entry".to_owned())
        );
        assert_eq!(summary.root_local_nodes.len(), 1);
        assert_eq!(summary.local_nodes.len(), 2);

        // Local helper references ext_callee; local rodata references GLOBAL_SYM.
        let flat_local_globals: FxHashSet<&str> = summary
            .local_nodes
            .iter()
            .flat_map(|(gs, _)| gs.iter().map(String::as_str))
            .collect();
        assert!(flat_local_globals.contains("ext_callee"));
        assert!(flat_local_globals.contains("GLOBAL_SYM"));

        // Exact binary round-trip.
        let raw = summary.to_binary_bytes();
        assert_eq!(WzSymbolSummary::from_binary_bytes(&raw).unwrap(), summary);

        // Legacy envelope without ReachSummary returns None cleanly.
        let legacy = LtoEnvelopeBuilder::new()
            .add_record(RecordKind::WzirBitcode, 0, encode_module(&ir))
            .encode()
            .unwrap();
        assert_eq!(decode_wzlt_reach_summary(&legacy), None);

        // Corrupted/truncated WZRS bytes fail cleanly without panicking.
        assert!(WzSymbolSummary::from_binary_bytes(&raw[..raw.len() - 1]).is_err());
        let mut bad = raw.clone();
        bad[0] = b'X';
        assert!(WzSymbolSummary::from_binary_bytes(&bad).is_err());
    }

    #[test]
    fn module_symbol_summary_roundtrips_nounwind_funcs_and_excludes_interposable_and_tainted() {
        let target = sample_target();
        let mut mb = ModuleBuilder::new(target);
        let sig_v = Signature::new(vec![], vec![], CallingConv::C);
        let pers = mb.declare_extern(
            "rust_eh_personality",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let ext_unknown = mb.declare_extern("ext_unknown", sig_v.clone());

        let nw_leaf = mb.declare_function_sig("nw_leaf", sig_v.clone());
        let odr_leaf = mb.declare_function_sig("odr_leaf", sig_v.clone());
        let weak_leaf = mb.declare_function_sig("weak_leaf", sig_v.clone());
        let calls_weak = mb.declare_function_sig("calls_weak", sig_v.clone());
        let local_leaf = mb.declare_function_sig("local_leaf", sig_v.clone());
        let calls_ext = mb.declare_function_sig("calls_ext", sig_v.clone());
        let unwinding = mb.declare_function_sig("unwinding_fn", sig_v);

        mb.module_mut()
            .defined_func_mut(odr_leaf)
            .unwrap()
            .meta
            .linkage = Linkage::LinkOnceOdr;
        mb.module_mut()
            .defined_func_mut(weak_leaf)
            .unwrap()
            .meta
            .linkage = Linkage::WeakAny;
        mb.module_mut()
            .defined_func_mut(local_leaf)
            .unwrap()
            .meta
            .linkage = Linkage::Internal;
        mb.module_mut()
            .defined_func_mut(unwinding)
            .unwrap()
            .meta
            .personality = Some(pers);

        for fid in [nw_leaf, odr_leaf, weak_leaf, local_leaf] {
            let mut b = mb.build_function(fid);
            let bb = b.create_block();
            b.switch_to_block(bb);
            b.ret(&[]);
            b.finish();
        }
        {
            let mut b = mb.build_function(calls_weak);
            let bb = b.create_block();
            b.switch_to_block(bb);
            b.call(weak_leaf, &[], TypeId::VOID, None, None);
            b.ret(&[]);
            b.finish();
        }
        {
            let mut b = mb.build_function(calls_ext);
            let bb = b.create_block();
            b.switch_to_block(bb);
            b.call(ext_unknown, &[], TypeId::VOID, None, None);
            b.ret(&[]);
            b.finish();
        }
        {
            let mut b = mb.build_function(unwinding);
            let entry = b.create_block();
            let normal = b.create_block();
            let unwind = b.create_block();
            b.switch_to_block(entry);
            b.invoke(ext_unknown, &[], TypeId::VOID, normal, unwind, None, None);
            b.switch_to_block(normal);
            b.ret(&[]);
            b.switch_to_block(unwind);
            let (_, lp) = b.landingpad(TypeId::PTR, pers, true, Vec::new());
            b.resume(lp);
            b.finish();
        }

        mb.add_alias("alias_to_nw", nw_leaf, Linkage::External, Visibility::Default);
        let ir = mb.finish();

        let summary = ModuleSymbolSummary::from_ir_with_used("mod_nw", &ir, &[]);
        assert_eq!(
            summary.nounwind_funcs,
            vec!["nw_leaf".to_owned(), "odr_leaf".to_owned()]
        );
        assert!(summary.defined_funcs.contains(&"alias_to_nw".to_owned()));

        // JSON round-trip preserves `nounwind_funcs`.
        let json = summary.to_json_bytes();
        assert_eq!(ModuleSymbolSummary::from_json_bytes(&json).unwrap(), summary);

        // Legacy JSON missing `nounwind_funcs` decodes cleanly with an empty list.
        let legacy_json = br#"{"module_name":"old","defined_funcs":["f"],"extern_funcs":[],"defined_data":[],"used_symbols":[]}"#;
        let legacy = ModuleSymbolSummary::from_json_bytes(legacy_json).unwrap();
        assert!(legacy.nounwind_funcs.is_empty());

        // WZLT thin bundle round-trips `nounwind_funcs` via `decode_wzlt_summary`.
        let meta = WzModuleMeta {
            module_name: "mod_nw".to_owned(),
            pre_lto_optimized: true,
            ..WzModuleMeta::default()
        };
        let wzlt = encode_wzlt_bundle_with_meta(&ir, &meta, true).expect("encode thin WZLT");
        let decoded = decode_wzlt_summary(&wzlt).expect("decode WZLT summary");
        assert_eq!(decoded.nounwind_funcs, summary.nounwind_funcs);
    }

    #[test]
    fn target_meta_compact_binary_roundtrips_and_decodes_legacy_json() {
        let target = sample_target();
        let mut mb = ModuleBuilder::new(target);
        let sig_v = Signature::new(vec![], vec![], CallingConv::C);
        let fid = mb.declare_function_sig("meta_fn", sig_v);
        {
            let mut b = mb.build_function(fid);
            let bb = b.create_block();
            b.switch_to_block(bb);
            b.ret(&[]);
            b.finish();
        }
        let ext_did = mb.add_data("ext_d", 8, DataSection::Rodata, Vec::new());
        let alias_did = mb.add_data("alias_d", 8, DataSection::Rodata, Vec::new());
        let target_did = mb.add_data("target_d", 8, DataSection::Rodata, vec![1, 2, 3, 4]);
        let ir = mb.finish();

        let mut meta = WzModuleMeta {
            module_name: "meta_mod".to_owned(),
            used_symbols: vec!["meta_fn".to_owned(), "target_d".to_owned()],
            pre_lto_optimized: true,
            ..WzModuleMeta::default()
        };
        meta.extern_data.insert(ext_did);
        meta.fn_link_sections
            .insert(fid, "__TEXT,__custom".to_owned());
        meta.data_link_sections
            .insert(target_did, "__DATA,__const".to_owned());
        meta.fn_aligns.insert(fid, 64);
        meta.data_aliases
            .push((alias_did, target_did, Linkage::External, Visibility::Hidden));

        let encoded = encode_wzlt_bundle_with_meta(&ir, &meta, false).expect("encode");
        let env = LtoEnvelopeRef::decode(&encoded).expect("decode env");
        let tm_rec = env.first_of_kind(RecordKind::TargetMeta).expect("TargetMeta");
        assert_eq!(tm_rec.payload.first(), Some(&TARGET_META_BIN_VERSION));
        assert!(
            env.first_of_kind(RecordKind::ModuleSummary).is_none(),
            "non-thin WZLT must omit redundant JSON ModuleSummary"
        );

        let (_decoded_ir, decoded_meta) = decode_wzlt_bundle_full(&encoded).expect("decode full");
        assert_eq!(decoded_meta.module_name, meta.module_name);
        assert_eq!(decoded_meta.extern_data, meta.extern_data);
        assert_eq!(decoded_meta.fn_link_sections, meta.fn_link_sections);
        assert_eq!(decoded_meta.data_link_sections, meta.data_link_sections);
        assert_eq!(decoded_meta.fn_aligns, meta.fn_aligns);
        assert_eq!(decoded_meta.data_aliases, meta.data_aliases);
        assert_eq!(decoded_meta.used_symbols, meta.used_symbols);
        assert!(decoded_meta.pre_lto_optimized);

        // Truncated binary TargetMeta fails cleanly.
        let mut trunc_meta = WzModuleMeta::default();
        assert!(decode_target_meta_binary(&tm_rec.payload[..tm_rec.payload.len() - 1], &ir, &mut trunc_meta).is_err());

        // Legacy JSON TargetMeta starting with `{` still decodes cleanly.
        let legacy_json = serde_json::json!({
            "module_name": "legacy_mod",
            "extern_data": [ext_did.raw()],
            "fn_link_sections": [[fid.raw(), ".text.legacy"]],
            "data_link_sections": [[target_did.raw(), ".rodata.legacy"]],
            "fn_aligns": [[fid.raw(), 32]],
            "data_aliases": [[alias_did.raw(), target_did.raw(), linkage_to_tag(Linkage::Internal), visibility_to_tag(Visibility::Default)]],
            "used_symbols": ["legacy_sym"],
        })
        .to_string()
        .into_bytes();
        let legacy_env = LtoEnvelopeBuilder::new()
            .add_record(RecordKind::WzirBitcode, 0, encode_module(&ir))
            .add_record(RecordKind::TargetMeta, 0, legacy_json)
            .encode()
            .expect("encode legacy json env");
        let (_leg_ir, leg_meta) = decode_wzlt_bundle_full(&legacy_env).expect("decode legacy");
        assert_eq!(leg_meta.module_name, "legacy_mod");
        assert!(leg_meta.extern_data.contains(&ext_did));
        assert_eq!(leg_meta.fn_link_sections.get(&fid).map(String::as_str), Some(".text.legacy"));
        assert_eq!(leg_meta.data_link_sections.get(&target_did).map(String::as_str), Some(".rodata.legacy"));
        assert_eq!(leg_meta.fn_aligns.get(&fid).copied(), Some(32));
        assert_eq!(
            leg_meta.data_aliases,
            vec![(alias_did, target_did, Linkage::Internal, Visibility::Default)]
        );
        assert_eq!(leg_meta.used_symbols, vec!["legacy_sym".to_owned()]);
    }
}
