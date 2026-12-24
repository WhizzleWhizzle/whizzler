//! Pre-LTO serialization (`WZIR` v2 + `WZLT` v1) and in-memory zero-copy
//! `WzModuleBuffer` implementing `rustc_codegen_ssa::traits::ModuleBufferMethods`.

use std::sync::{Arc, OnceLock};

use rustc_codegen_ssa::traits::ModuleBufferMethods;
use rustc_hash::{FxHashMap, FxHashSet};

use wz_ir::{
    AsmOperandKind, BlockId, CallTarget, DataId, EhAux, EhClause, FuncEntry, FuncId, Function,
    GlobalRef, InstFlags, Linkage, Module, Opcode, Signature, TypeId, Visibility, decode_module,
    encode_module,
};
use wz_runtime::lto_envelope::{
    LtoEnvelopeRef, RecordKind, WZLT_HEADER_SIZE, WZLT_MAGIC, WZLT_RECORD_HEADER_SIZE,
    WZLT_VERSION_1,
};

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
            && module.target_machine.as_ref().is_some_and(|tm| tm.lazy_rlib || tm.defer_local_codegen);
        Self {
            module_name: module.name.clone(),
            extern_data: module.extern_data.clone(),
            fn_link_sections: module.fn_link_sections.clone(),
            data_link_sections: module.data_link_sections.clone(),
            fn_aligns: module.fn_aligns.clone(),
            data_aliases: module.data_aliases.clone(),
            used_symbols: module.used_symbols.clone(),
            pre_lto_optimized: module.pre_lto_only && !is_deferred_lazy,
        }
    }

    /// Moves all side-table metadata out of `module` in place without cloning its
    /// hash tables or vectors (pair with [`Self::apply_to`] after in-place passes
    /// such as `gc_dead_module_items`).
    pub fn take_from_module(module: &mut WzModule) -> Self {
        let is_deferred_lazy = module.ir.global_asm.is_empty()
            && module.target_machine.as_ref().is_some_and(|tm| tm.lazy_rlib || tm.defer_local_codegen);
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

    /// Constructs metadata holding only a module name and `extern_data` declarations.
    pub fn with_extern_data(module_name: impl Into<String>, extern_data: FxHashSet<DataId>) -> Self {
        Self { module_name: module_name.into(), extern_data, ..Self::default() }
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

const WZTM_MAGIC: [u8; 4] = *b"WZTM";
const WZTM_VERSION_1: u16 = 1;
const WZTM_FLAG_THIN_LTO: u16 = 1 << 0;
const WZTM_HEADER_SIZE: usize = 8;

const WZMS_MAGIC: [u8; 4] = *b"WZMS";
const WZMS_VERSION_1: u16 = 1;
const WZMS_HEADER_SIZE: usize = 8;

/// Zero-copy borrowed view of [`WzModuleMeta`] fields used by WZLT encoders so
/// `encode_wzlt_bundle_full` never clones side tables before serialization.
struct WzModuleMetaRef<'a> {
    module_name: &'a str,
    extern_data: &'a FxHashSet<DataId>,
    fn_link_sections: &'a FxHashMap<FuncId, String>,
    data_link_sections: &'a FxHashMap<DataId, String>,
    fn_aligns: &'a FxHashMap<FuncId, u32>,
    data_aliases: &'a [(DataId, DataId, Linkage, Visibility)],
    used_symbols: &'a [String],
    pre_lto_optimized: bool,
}

impl<'a> WzModuleMetaRef<'a> {
    fn from_module(module: &'a WzModule) -> Self {
        let is_deferred_lazy = module.ir.global_asm.is_empty()
            && module
                .target_machine
                .as_ref()
                .is_some_and(|tm| tm.lazy_rlib || tm.defer_local_codegen);
        Self {
            module_name: &module.name,
            extern_data: &module.extern_data,
            fn_link_sections: &module.fn_link_sections,
            data_link_sections: &module.data_link_sections,
            fn_aligns: &module.fn_aligns,
            data_aliases: &module.data_aliases,
            used_symbols: &module.used_symbols,
            pre_lto_optimized: module.pre_lto_only && !is_deferred_lazy,
        }
    }

    fn from_meta(meta: &'a WzModuleMeta) -> Self {
        Self {
            module_name: &meta.module_name,
            extern_data: &meta.extern_data,
            fn_link_sections: &meta.fn_link_sections,
            data_link_sections: &meta.data_link_sections,
            fn_aligns: &meta.fn_aligns,
            data_aliases: &meta.data_aliases,
            used_symbols: &meta.used_symbols,
            pre_lto_optimized: meta.pre_lto_optimized,
        }
    }
}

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

/// Matches `wz_opt::analysis::alias::classify_readonly_c_libcall` for `nounwind` externs.
#[inline]
fn is_readonly_c_libcall_nounwind(name: &str, sig: &Signature) -> bool {
    if sig.variadic {
        return false;
    }
    let canon = name.strip_prefix('_').unwrap_or(name);
    let is_int = |ty: TypeId| ty.int_bits().is_some();
    let p = sig.params.as_slice();
    let r = sig.returns.as_slice();
    match canon {
        "memcmp" | "bcmp" | "strncmp" => {
            p.len() == 3 && p[0] == TypeId::PTR && p[1] == TypeId::PTR && is_int(p[2])
                && r.len() == 1 && is_int(r[0])
        }
        "memchr" | "memrchr" => {
            p.len() == 3 && p[0] == TypeId::PTR && is_int(p[1]) && is_int(p[2])
                && r == [TypeId::PTR]
        }
        "strlen" => p == [TypeId::PTR] && r.len() == 1 && is_int(r[0]),
        "strnlen" => p.len() == 2 && p[0] == TypeId::PTR && is_int(p[1]) && r.len() == 1 && is_int(r[0]),
        "strcmp" => p == [TypeId::PTR, TypeId::PTR] && r.len() == 1 && is_int(r[0]),
        _ => false,
    }
}

/// Computes the sorted, deduplicated list of borrowed non-local, non-interposable defined
/// function symbol names in `ir` that are provably `nounwind` given an optional
/// cross-partition `extern_nounwind` set.
///
/// Exact greatest-fixed-point equivalence to `CallGraph` +
/// `compute_module_effects_with_extern_nounwind` (`s.nounwind`) +
/// `!compute_interposable_unwind_taint`, computed in `O(V + E)` via dense `Vec<bool>`
/// backward BFS with zero alias/capture/param-flow/SCC overhead.
fn compute_module_nounwind_strs_with_extern<'a>(
    ir: &'a Module,
    extern_nounwind: Option<&FxHashSet<String>>,
) -> Vec<&'a str> {
    if ir.functions.is_empty() {
        return Vec::new();
    }
    let n_funcs = ir.func_index.len();
    let mut may_unwind = vec![true; n_funcs];
    let mut any_interposable = false;

    for ext in &ir.extern_funcs {
        if wz_opt::passes::invoke_to_call::is_interposable_linkage(ext.linkage) {
            any_interposable = true;
            continue;
        }
        let is_nw = wz_opt::analysis::alias::classify_callee_allocator(ir, ext.id).is_some()
            || is_readonly_c_libcall_nounwind(ext.name.as_str(), &ext.sig)
            || extern_nounwind.is_some_and(|set| set.contains(ext.name.as_str()));
        if is_nw && ext.id.index() < n_funcs {
            may_unwind[ext.id.index()] = false;
        }
    }
    for func in &ir.functions {
        if wz_opt::passes::invoke_to_call::is_interposable_linkage(func.meta.linkage) {
            any_interposable = true;
        } else if !func.blocks.is_empty() && func.id.index() < n_funcs {
            may_unwind[func.id.index()] = false;
        }
    }

    let mut worklist: Vec<u32> = Vec::new();
    let mut edges: Vec<(u32, u32)> = Vec::new();
    let mut callee_seen_epoch = vec![0u32; n_funcs];
    let mut callee_epoch = 0u32;
    let mut pending_callees: Vec<u32> = Vec::new();
    let mut bb_visited_epoch: Vec<u32> = Vec::new();
    let mut bb_visit_epoch = 0u32;
    let mut bb_queue: Vec<BlockId> = Vec::new();
    let mut any_unreachable = false;

    for func in &ir.functions {
        let fid = func.id.index();
        if fid >= n_funcs || may_unwind[fid] {
            continue;
        }
        callee_epoch = callee_epoch.wrapping_add(1);
        if callee_epoch == 0 {
            callee_seen_epoch.fill(0);
            callee_epoch = 1;
        }
        pending_callees.clear();
        bb_queue.clear();
        let n_blocks = func.blocks.len();
        if n_blocks == 1 {
            bb_queue.push(BlockId::new(0));
        } else {
            if bb_visited_epoch.len() < n_blocks {
                bb_visited_epoch.resize(n_blocks, 0);
            }
            bb_visit_epoch = bb_visit_epoch.wrapping_add(1);
            if bb_visit_epoch == 0 {
                bb_visited_epoch.fill(0);
                bb_visit_epoch = 1;
            }
            bb_visited_epoch[0] = bb_visit_epoch;
            bb_queue.push(BlockId::new(0));
            let mut head = 0usize;
            while head < bb_queue.len() {
                let bb = bb_queue[head];
                head += 1;
                let blk = &func.blocks[bb.index()];
                if !blk.last_inst.is_invalid()
                    && let Some(term) = func.insts.get(blk.last_inst.index())
                {
                    func.for_each_terminator_succ(term, |succ| {
                        let si = succ.index();
                        if !succ.is_invalid() && si < n_blocks && bb_visited_epoch[si] != bb_visit_epoch {
                            bb_visited_epoch[si] = bb_visit_epoch;
                            bb_queue.push(succ);
                        }
                    });
                }
            }
            if bb_queue.len() < n_blocks {
                any_unreachable = true;
            }
        }

        let mut unwinds = false;
        'scan: for &bb in &bb_queue {
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                match inst.op {
                    Opcode::Resume => { unwinds = true; break 'scan; }
                    Opcode::CleanupRet if !inst.flags.contains(InstFlags::HAS_UNWIND_DEST) => {
                        unwinds = true; break 'scan;
                    }
                    Opcode::CatchSwitch
                        if !matches!(
                            func.aux_eh.get(inst.aux as usize),
                            Some(EhAux::CatchSwitch { unwind_dest: Some(_), .. })
                        ) => { unwinds = true; break 'scan; }
                    Opcode::InlineAsm
                        if func.aux_asm.get(inst.aux as usize).is_none_or(|a| a.options.may_unwind) => {
                            unwinds = true; break 'scan;
                        }
                    Opcode::Call | Opcode::TailCall | Opcode::IndirectCall => {
                        match func.aux_calls.get(inst.aux as usize).map(|c| &c.target) {
                            Some(CallTarget::Direct(callee)) => {
                                let ci = callee.index();
                                if ci >= n_funcs || may_unwind[ci] {
                                    unwinds = true; break 'scan;
                                }
                                if ci != fid && callee_seen_epoch[ci] != callee_epoch {
                                    callee_seen_epoch[ci] = callee_epoch;
                                    pending_callees.push(ci as u32);
                                }
                            }
                            _ => { unwinds = true; break 'scan; }
                        }
                    }
                    _ => {}
                }
            }
        }
        if unwinds {
            may_unwind[fid] = true;
            worklist.push(fid as u32);
        } else {
            edges.extend(pending_callees.iter().map(|&ci| (ci, fid as u32)));
        }
    }

    if !worklist.is_empty() && !edges.is_empty() {
        let mut offsets = vec![0u32; n_funcs + 1];
        for &(callee, _) in &edges { offsets[callee as usize + 1] += 1; }
        for i in 0..n_funcs { offsets[i + 1] += offsets[i]; }
        let mut write_pos = offsets[..n_funcs].to_vec();
        let mut callers = vec![0u32; edges.len()];
        for &(callee, caller) in &edges {
            let slot = write_pos[callee as usize] as usize;
            callers[slot] = caller;
            write_pos[callee as usize] += 1;
        }
        while let Some(u) = worklist.pop() {
            let (start, end) = (offsets[u as usize] as usize, offsets[u as usize + 1] as usize);
            for &caller in &callers[start..end] {
                if !may_unwind[caller as usize] {
                    may_unwind[caller as usize] = true;
                    worklist.push(caller);
                }
            }
        }
    }

    // Preserve exact equivalence with `compute_interposable_unwind_taint` if an unreachable
    // block calls an interposable symbol via plain `Call`/`TailCall`.
    if any_interposable && any_unreachable {
        for fid in wz_opt::passes::invoke_to_call::compute_interposable_unwind_taint(ir) {
            if fid.index() < n_funcs { may_unwind[fid.index()] = true; }
        }
    }

    let mut cand: Vec<&'a str> = Vec::new();
    let mut non_nw: FxHashSet<&'a str> = FxHashSet::default();
    for func in &ir.functions {
        let is_nw = matches!(func.meta.linkage, Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr)
            && !func.blocks.is_empty()
            && func.id.index() < n_funcs
            && !may_unwind[func.id.index()];
        if is_nw { cand.push(func.name.as_str()); } else { non_nw.insert(func.name.as_str()); }
    }
    for alias in &ir.aliases { non_nw.insert(alias.name.as_str()); }
    if !non_nw.is_empty() { cand.retain(|name| !non_nw.contains(name)); }
    cand.sort_unstable();
    cand.dedup();
    cand
}

/// Computes the sorted, deduplicated list of non-local, non-interposable defined function
/// symbols in `ir` that are provably `nounwind` given an optional cross-partition
/// `extern_nounwind` set.
pub fn compute_module_nounwind_funcs_with_extern(
    ir: &Module,
    extern_nounwind: Option<&FxHashSet<String>>,
) -> Vec<String> {
    compute_module_nounwind_strs_with_extern(ir, extern_nounwind)
        .into_iter()
        .map(str::to_owned)
        .collect()
}

#[inline]
fn write_json_str(out: &mut Vec<u8>, s: &str) {
    if s.bytes().all(|b| b >= 0x20 && b != b'"' && b != b'\\') {
        out.push(b'"');
        out.extend_from_slice(s.as_bytes());
        out.push(b'"');
    } else {
        let _ = serde_json::to_writer(&mut *out, s);
    }
}

fn write_json_str_array(out: &mut Vec<u8>, items: &[String]) {
    out.push(b'[');
    for (i, s) in items.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_json_str(out, s);
    }
    out.push(b']');
}

struct BinReader<'a> {
    bytes: &'a [u8],
    cursor: usize,
    tag: &'static str,
}

impl<'a> BinReader<'a> {
    fn new(bytes: &'a [u8], cursor: usize, tag: &'static str) -> Self {
        Self { bytes, cursor, tag }
    }
    #[inline]
    fn read_u8(&mut self) -> Result<u8, String> {
        let b = *self.bytes.get(self.cursor).ok_or_else(|| format!("truncated {} u8", self.tag))?;
        self.cursor += 1;
        Ok(b)
    }
    #[inline]
    fn read_u32(&mut self) -> Result<u32, String> {
        let end = self.cursor.checked_add(4).filter(|&e| e <= self.bytes.len())
            .ok_or_else(|| format!("truncated {} u32", self.tag))?;
        let val = u32::from_le_bytes([
            self.bytes[self.cursor], self.bytes[self.cursor + 1],
            self.bytes[self.cursor + 2], self.bytes[self.cursor + 3],
        ]);
        self.cursor = end;
        Ok(val)
    }
    #[inline]
    fn read_count(&mut self, elem_bytes: usize) -> Result<usize, String> {
        let count = self.read_u32()? as usize;
        if count > self.bytes.len().saturating_sub(self.cursor) / elem_bytes {
            return Err(format!("{} count exceeds remaining payload", self.tag));
        }
        Ok(count)
    }
    #[inline]
    fn read_str(&mut self) -> Result<&'a str, String> {
        let len = self.read_u32()? as usize;
        let end = self.cursor.checked_add(len).filter(|&e| e <= self.bytes.len())
            .ok_or_else(|| format!("truncated {} string bytes", self.tag))?;
        let s = std::str::from_utf8(&self.bytes[self.cursor..end])
            .map_err(|_| format!("invalid UTF-8 in {} string", self.tag))?;
        self.cursor = end;
        Ok(s)
    }
    fn read_str_list(&mut self) -> Result<Vec<String>, String> {
        let count = self.read_count(4)?;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.read_str()?.to_owned());
        }
        Ok(out)
    }
    fn read_u32_list(&mut self) -> Result<Vec<u32>, String> {
        let count = self.read_count(4)?;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.read_u32()?);
        }
        Ok(out)
    }
    fn finish(&self) -> Result<(), String> {
        if self.cursor != self.bytes.len() {
            return Err(format!("{} trailing bytes: consumed {} of {}", self.tag, self.cursor, self.bytes.len()));
        }
        Ok(())
    }
}

#[inline]
fn write_u32_list(buf: &mut Vec<u8>, items: &[u32]) {
    buf.extend_from_slice(&(items.len() as u32).to_le_bytes());
    for &x in items {
        buf.extend_from_slice(&x.to_le_bytes());
    }
}

#[inline]
fn write_bin_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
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
        let est = 112
            + self.module_name.len()
            + self
                .defined_funcs
                .iter()
                .chain(&self.extern_funcs)
                .chain(&self.defined_data)
                .chain(&self.used_symbols)
                .chain(&self.nounwind_funcs)
                .map(|s| s.len() + 3)
                .sum::<usize>();
        let mut out = Vec::with_capacity(est);
        out.extend_from_slice(b"{\"defined_data\":");
        write_json_str_array(&mut out, &self.defined_data);
        out.extend_from_slice(b",\"defined_funcs\":");
        write_json_str_array(&mut out, &self.defined_funcs);
        out.extend_from_slice(b",\"extern_funcs\":");
        write_json_str_array(&mut out, &self.extern_funcs);
        out.extend_from_slice(b",\"module_name\":");
        write_json_str(&mut out, &self.module_name);
        out.extend_from_slice(b",\"nounwind_funcs\":");
        write_json_str_array(&mut out, &self.nounwind_funcs);
        out.extend_from_slice(b",\"used_symbols\":");
        write_json_str_array(&mut out, &self.used_symbols);
        out.push(b'}');
        out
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

    /// Strictly bounds-checked decoder for compact binary `WZMS` v1 `ModuleSummary` records.
    pub fn from_binary_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < WZMS_HEADER_SIZE {
            return Err(format!(
                "WZMS summary too short: {} bytes (minimum {WZMS_HEADER_SIZE})",
                bytes.len()
            ));
        }
        if bytes[0..4] != WZMS_MAGIC {
            return Err("invalid WZMS magic bytes".to_owned());
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != WZMS_VERSION_1 {
            return Err(format!("unsupported WZMS version {version}"));
        }
        let mut r = BinReader::new(bytes, WZMS_HEADER_SIZE, "WZMS");
        let module_name = r.read_str()?.to_owned();
        let defined_funcs = r.read_str_list()?;
        let extern_funcs = r.read_str_list()?;
        let defined_data = r.read_str_list()?;
        let used_symbols = r.read_str_list()?;
        let nounwind_funcs = r.read_str_list()?;
        r.finish()?;
        Ok(Self {
            module_name,
            defined_funcs,
            extern_funcs,
            defined_data,
            used_symbols,
            nounwind_funcs,
        })
    }
}

/// Streams a compact binary `WZMS` v1 `ModuleSummary` directly from `(ir, meta)` into `out`
/// with zero intermediate `String` clones or `serde_json` allocations.
fn encode_wzms_direct(ir: &Module, meta: &WzModuleMetaRef<'_>, out: &mut Vec<u8>) {
    let nounwind_funcs = compute_module_nounwind_strs_with_extern(ir, None);

    out.extend_from_slice(&WZMS_MAGIC);
    out.extend_from_slice(&WZMS_VERSION_1.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    write_bin_str(out, meta.module_name);

    // defined_funcs: defined functions (excluding AvailableExternally) + non-local aliases.
    let def_count_pos = out.len();
    out.extend_from_slice(&0u32.to_le_bytes());
    let mut def_count = 0u32;
    for entry in &ir.func_index {
        if let FuncEntry::Defined(fi) = *entry {
            let f = &ir.functions[fi as usize];
            if f.meta.linkage != Linkage::AvailableExternally {
                write_bin_str(out, &f.name);
                def_count += 1;
            }
        }
    }
    for alias in &ir.aliases {
        if !is_local_linkage(alias.linkage) && alias.linkage != Linkage::AvailableExternally {
            write_bin_str(out, &alias.name);
            def_count += 1;
        }
    }
    out[def_count_pos..def_count_pos + 4].copy_from_slice(&def_count.to_le_bytes());

    // extern_funcs in canonical `ir.func_index` order.
    let ext_count_pos = out.len();
    out.extend_from_slice(&0u32.to_le_bytes());
    let mut ext_count = 0u32;
    for entry in &ir.func_index {
        if let FuncEntry::Extern(ei) = *entry {
            write_bin_str(out, &ir.extern_funcs[ei as usize].name);
            ext_count += 1;
        }
    }
    out[ext_count_pos..ext_count_pos + 4].copy_from_slice(&ext_count.to_le_bytes());

    // defined_data
    out.extend_from_slice(&(ir.data_objects.len() as u32).to_le_bytes());
    for d in &ir.data_objects {
        write_bin_str(out, &d.name);
    }

    // used_symbols
    out.extend_from_slice(&(meta.used_symbols.len() as u32).to_le_bytes());
    for s in meta.used_symbols {
        write_bin_str(out, s);
    }

    // nounwind_funcs
    out.extend_from_slice(&(nounwind_funcs.len() as u32).to_le_bytes());
    for s in &nounwind_funcs {
        write_bin_str(out, s);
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

/// Visits every function and data symbol directly referenced by `func`'s personality or body.
#[inline]
fn for_each_func_ref(func: &Function, mut on_ref: impl FnMut(GlobalRef)) {
    if let Some(pers) = func.meta.personality {
        on_ref(GlobalRef::Func(pers));
    }
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::AddrOfGlobal if inst.ops_len == 1 => {
                    let raw = func.operand_pool[inst.ops_start as usize];
                    if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                        on_ref(GlobalRef::Func(FuncId::new(raw)));
                    } else {
                        on_ref(GlobalRef::Data(DataId::new(raw)));
                    }
                }
                Opcode::Call | Opcode::IndirectCall | Opcode::TailCall | Opcode::Invoke => {
                    if let Some(call) = func.aux_calls.get(inst.aux as usize)
                        && let CallTarget::Direct(fid) = call.target
                    {
                        on_ref(GlobalRef::Func(fid));
                    }
                }
                Opcode::LandingPad | Opcode::CatchSwitch => {
                    if let Some(EhAux::LandingPad {
                        personality,
                        clauses,
                        ..
                    }) = func.aux_eh.get(inst.aux as usize)
                    {
                        on_ref(GlobalRef::Func(*personality));
                        for clause in clauses {
                            match *clause {
                                EhClause::Catch(g) => on_ref(g),
                                EhClause::CatchAll => {}
                                EhClause::Filter(ref gs) => {
                                    for &g in gs {
                                        on_ref(g);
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
                                on_ref(g);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

/// Flat-pooled, string-interned representation of a `WZRS` v1 reachability summary.
///
/// Built in a single `O(V + E)` pass with cached `FuncId`/`DataId` string-table IDs and
/// generation-stamped deduplication (zero `String` clones or per-function `HashSet`/`Vec`
/// allocations), then either streamed directly into a `WZLT` buffer or materialized as
/// an owned [`WzSymbolSummary`].
struct IndexedWzrs<'a> {
    strings: Vec<&'a str>,
    has_global_asm: bool,
    def_funcs: Vec<u32>,
    def_data: Vec<u32>,
    aliases: Vec<(u32, u32)>,
    used: Vec<u32>,
    root_secs: Vec<u32>,
    def_refs: Vec<(u32, u32, u32)>,
    def_local_refs: Vec<(u32, u32, u32)>,
    local_nodes: Vec<(u32, u32, u32, u32)>,
    root_local_nodes: Vec<u32>,
    gref_pool: Vec<u32>,
    lref_pool: Vec<u32>,
}

impl<'a> IndexedWzrs<'a> {
    fn build(ir: &'a Module, meta: &WzModuleMetaRef<'_>) -> Self {
        let mut alias_targets: FxHashMap<DataId, DataId> = FxHashMap::default();
        let mut alias_links: FxHashMap<DataId, Linkage> = FxHashMap::default();
        if !meta.data_aliases.is_empty() {
            alias_targets.reserve(meta.data_aliases.len());
            alias_links.reserve(meta.data_aliases.len());
            for &(aid, tid, l, _) in meta.data_aliases {
                if aid.index() < ir.data_objects.len() && tid.index() < ir.data_objects.len() {
                    alias_targets.insert(aid, tid);
                    alias_links.insert(aid, l);
                }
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
        let has_externs = !meta.extern_data.is_empty();
        let has_data_aliases = !alias_links.is_empty();
        for (di, d) in ir.data_objects.iter().enumerate() {
            let did = DataId::from_usize(di);
            let is_alias = has_data_aliases && alias_links.contains_key(&did);
            if ((has_externs && meta.extern_data.contains(&did)) && !is_alias)
                || d.linkage == Linkage::AvailableExternally
            {
                is_data_extern[di] = true;
                continue;
            }
            let eff_link = if is_alias { alias_links[&did] } else { d.linkage };
            if is_local_linkage(eff_link) {
                data_local_ids[di] = Some(local_count);
                local_count += 1;
            }
        }

        struct Tab<'a, 'b> {
            ir: &'a Module,
            func_local_ids: &'b [Option<u32>],
            data_local_ids: &'b [Option<u32>],
            is_data_extern: &'b [bool],
            strings: Vec<&'a str>,
            map: FxHashMap<&'a str, u32>,
            func_ids: Vec<u32>,
            data_ids: Vec<u32>,
            str_epoch: Vec<u32>,
            local_epoch: Vec<u32>,
            epoch: u32,
            gref_pool: Vec<u32>,
            lref_pool: Vec<u32>,
        }
        impl<'a, 'b> Tab<'a, 'b> {
            #[inline]
            fn intern(&mut self, s: &'a str) -> u32 {
                if let Some(&id) = self.map.get(s) {
                    return id;
                }
                let id = u32::try_from(self.strings.len()).expect("WZRS string table overflow");
                self.strings.push(s);
                self.map.insert(s, id);
                self.str_epoch.push(0);
                id
            }
            #[inline]
            fn next_epoch(&mut self) {
                self.epoch = self.epoch.wrapping_add(1);
                if self.epoch == 0 {
                    self.str_epoch.fill(0);
                    self.local_epoch.fill(0);
                    self.epoch = 1;
                }
            }
            #[inline]
            fn intern_func(&mut self, fid: FuncId, name: &'a str) -> u32 {
                let fi = fid.index();
                let cached = self.func_ids[fi];
                if cached != u32::MAX {
                    return cached;
                }
                let sid = self.intern(name);
                self.func_ids[fi] = sid;
                sid
            }
            #[inline]
            fn intern_data(&mut self, di: usize, name: &'a str) -> u32 {
                let cached = self.data_ids[di];
                if cached != u32::MAX {
                    return cached;
                }
                let sid = self.intern(name);
                self.data_ids[di] = sid;
                sid
            }
            #[inline]
            fn push_ref(&mut self, g: GlobalRef) {
                match g {
                    GlobalRef::Func(fid) => match self.ir.func_index.get(fid.index()).copied() {
                        Some(FuncEntry::Defined(rfi)) => {
                            let rfi_u = rfi as usize;
                            if let Some(&Some(lid)) = self.func_local_ids.get(rfi_u) {
                                if self.local_epoch[lid as usize] != self.epoch {
                                    self.local_epoch[lid as usize] = self.epoch;
                                    self.lref_pool.push(lid);
                                }
                            } else if let Some(rf) = self.ir.functions.get(rfi_u) {
                                let sid = self.intern_func(fid, rf.name.as_str());
                                if self.str_epoch[sid as usize] != self.epoch {
                                    self.str_epoch[sid as usize] = self.epoch;
                                    self.gref_pool.push(sid);
                                }
                            }
                        }
                        Some(FuncEntry::Extern(rei)) => {
                            if let Some(ext) = self.ir.extern_funcs.get(rei as usize) {
                                let sid = self.intern_func(fid, ext.name.as_str());
                                if self.str_epoch[sid as usize] != self.epoch {
                                    self.str_epoch[sid as usize] = self.epoch;
                                    self.gref_pool.push(sid);
                                }
                            }
                        }
                        None => {}
                    },
                    GlobalRef::Data(did) => {
                        let di = did.index();
                        let Some(d) = self.ir.data_objects.get(di) else { return };
                        if !self.is_data_extern[di] && let Some(lid) = self.data_local_ids[di] {
                            if self.local_epoch[lid as usize] != self.epoch {
                                self.local_epoch[lid as usize] = self.epoch;
                                self.lref_pool.push(lid);
                            }
                        } else {
                            let sid = self.intern_data(di, d.name.as_str());
                            if self.str_epoch[sid as usize] != self.epoch {
                                self.str_epoch[sid as usize] = self.epoch;
                                self.gref_pool.push(sid);
                            }
                        }
                    }
                }
            }
        }

        let est_syms = ir.func_index.len() + ir.data_objects.len() + ir.aliases.len();
        let mut tab = Tab {
            ir,
            func_local_ids: &func_local_ids,
            data_local_ids: &data_local_ids,
            is_data_extern: &is_data_extern,
            strings: Vec::with_capacity(est_syms),
            map: FxHashMap::with_capacity_and_hasher(est_syms, Default::default()),
            func_ids: vec![u32::MAX; ir.func_index.len()],
            data_ids: vec![u32::MAX; ir.data_objects.len()],
            str_epoch: Vec::with_capacity(est_syms),
            local_epoch: vec![0; local_count as usize],
            epoch: 0,
            gref_pool: Vec::with_capacity(est_syms * 2),
            lref_pool: Vec::with_capacity(local_count as usize * 2),
        };

        let mut def_funcs: Vec<u32> = Vec::with_capacity(ir.functions.len() + ir.aliases.len());
        let mut def_data: Vec<u32> = Vec::with_capacity(ir.data_objects.len());
        let mut aliases: Vec<(u32, u32)> = Vec::new();
        let mut used: Vec<u32> = Vec::new();
        let mut root_secs: Vec<u32> = Vec::new();
        let mut def_refs: Vec<(u32, u32, u32)> = Vec::new();
        let mut def_local_refs: Vec<(u32, u32, u32)> = Vec::new();
        let mut local_nodes: Vec<(u32, u32, u32, u32)> = vec![(0, 0, 0, 0); local_count as usize];
        let mut root_local_nodes: Vec<u32> = Vec::new();

        let has_used = !meta.used_symbols.is_empty();
        let used_set: FxHashSet<&str> = if has_used {
            meta.used_symbols.iter().map(String::as_str).collect()
        } else {
            FxHashSet::default()
        };
        let has_fn_secs = !meta.fn_link_sections.is_empty();
        let has_data_secs = !meta.data_link_sections.is_empty();
        let mut seen_used: FxHashSet<u32> = FxHashSet::default();
        let mut seen_root_sec: FxHashSet<u32> = FxHashSet::default();
        let mut seen_root_local: FxHashSet<u32> = FxHashSet::default();

        for (fi, f) in ir.functions.iter().enumerate() {
            if f.meta.linkage == Linkage::AvailableExternally {
                continue;
            }
            tab.next_epoch();
            let (g_start, l_start) = (tab.gref_pool.len() as u32, tab.lref_pool.len() as u32);
            for_each_func_ref(f, |g| tab.push_ref(g));
            let (g_len, l_len) = (tab.gref_pool.len() as u32 - g_start, tab.lref_pool.len() as u32 - l_start);
            let in_used = has_used && used_set.contains(f.name.as_str());
            let sec_root = has_fn_secs
                && meta.fn_link_sections.get(&f.id).is_some_and(|s| is_root_link_section(s));
            if let Some(lid) = func_local_ids[fi] {
                local_nodes[lid as usize] = (g_start, g_len, l_start, l_len);
                if (in_used || sec_root) && seen_root_local.insert(lid) {
                    root_local_nodes.push(lid);
                }
            } else {
                let sid = tab.intern_func(f.id, f.name.as_str());
                def_funcs.push(sid);
                if g_len > 0 { def_refs.push((sid, g_start, g_len)); }
                if l_len > 0 { def_local_refs.push((sid, l_start, l_len)); }
                if in_used && seen_used.insert(sid) { used.push(sid); }
                if sec_root && seen_root_sec.insert(sid) { root_secs.push(sid); }
            }
        }

        for (ai, a) in ir.aliases.iter().enumerate() {
            if a.linkage == Linkage::AvailableExternally {
                continue;
            }
            let (g_start, l_start) = (tab.gref_pool.len() as u32, tab.lref_pool.len() as u32);
            let mut global_target: Option<u32> = None;
            match ir.func_index.get(a.target.index()).copied() {
                Some(FuncEntry::Defined(tfi)) => {
                    let tfi_u = tfi as usize;
                    if let Some(&Some(tlid)) = func_local_ids.get(tfi_u) {
                        tab.lref_pool.push(tlid);
                    } else if let Some(tf) = ir.functions.get(tfi_u) {
                        let tsid = tab.intern_func(a.target, tf.name.as_str());
                        tab.gref_pool.push(tsid);
                        global_target = Some(tsid);
                    }
                }
                Some(FuncEntry::Extern(tei)) => {
                    if let Some(ext) = ir.extern_funcs.get(tei as usize) {
                        let tsid = tab.intern_func(a.target, ext.name.as_str());
                        tab.gref_pool.push(tsid);
                        global_target = Some(tsid);
                    }
                }
                None => {}
            }
            let (g_len, l_len) = (tab.gref_pool.len() as u32 - g_start, tab.lref_pool.len() as u32 - l_start);
            let in_used = has_used && used_set.contains(a.name.as_str());
            if let Some(lid) = fn_alias_local_ids[ai] {
                local_nodes[lid as usize] = (g_start, g_len, l_start, l_len);
                if in_used && seen_root_local.insert(lid) { root_local_nodes.push(lid); }
            } else {
                let sid = tab.intern(a.name.as_str());
                def_funcs.push(sid);
                if let Some(tsid) = global_target { aliases.push((sid, tsid)); }
                if g_len > 0 { def_refs.push((sid, g_start, g_len)); }
                if l_len > 0 { def_local_refs.push((sid, l_start, l_len)); }
                if in_used && seen_used.insert(sid) { used.push(sid); }
            }
        }

        for (di, d) in ir.data_objects.iter().enumerate() {
            if is_data_extern[di] {
                continue;
            }
            let did = DataId::from_usize(di);
            tab.next_epoch();
            let (g_start, l_start) = (tab.gref_pool.len() as u32, tab.lref_pool.len() as u32);
            let mut global_alias_target: Option<u32> = None;
            if has_data_aliases && let Some(&tdid) = alias_targets.get(&did) {
                let tdi = tdid.index();
                if let Some(td) = ir.data_objects.get(tdi)
                    && !is_data_extern[tdi]
                    && data_local_ids[tdi].is_none()
                {
                    global_alias_target = Some(tab.intern_data(tdi, td.name.as_str()));
                }
                tab.push_ref(GlobalRef::Data(tdid));
            }
            for r in &d.relocs {
                tab.push_ref(r.target);
            }
            let (g_len, l_len) = (tab.gref_pool.len() as u32 - g_start, tab.lref_pool.len() as u32 - l_start);
            let in_used = has_used && used_set.contains(d.name.as_str());
            let sec_root = has_data_secs
                && meta.data_link_sections.get(&did).is_some_and(|s| is_root_link_section(s));
            if let Some(lid) = data_local_ids[di] {
                local_nodes[lid as usize] = (g_start, g_len, l_start, l_len);
                if (in_used || sec_root) && seen_root_local.insert(lid) {
                    root_local_nodes.push(lid);
                }
            } else {
                let sid = tab.intern_data(di, d.name.as_str());
                def_data.push(sid);
                if let Some(tsid) = global_alias_target { aliases.push((sid, tsid)); }
                if g_len > 0 { def_refs.push((sid, g_start, g_len)); }
                if l_len > 0 { def_local_refs.push((sid, l_start, l_len)); }
                if in_used && seen_used.insert(sid) { used.push(sid); }
                if sec_root && seen_root_sec.insert(sid) { root_secs.push(sid); }
            }
        }

        Self {
            strings: tab.strings,
            has_global_asm: !ir.global_asm.is_empty(),
            def_funcs,
            def_data,
            aliases,
            used,
            root_secs,
            def_refs,
            def_local_refs,
            local_nodes,
            root_local_nodes,
            gref_pool: tab.gref_pool,
            lref_pool: tab.lref_pool,
        }
    }

    fn write_wzrs(&self, out: &mut Vec<u8>) {
        // Assign canonical string-table IDs in fixed field order matching
        // `WzSymbolSummary::to_binary_bytes` (`defined_funcs` -> `defined_data` -> `aliases`
        // -> `used_symbols` -> `root_link_section_syms` -> `def_refs` -> `def_local_refs`
        // -> `local_nodes`) so direct streaming emits bit-identical `WZRS` v1 bytes.
        let mut remap = vec![u32::MAX; self.strings.len()];
        let mut ordered: Vec<&str> = Vec::with_capacity(self.strings.len());
        let mut assign = |old_id: u32| {
            let idx = old_id as usize;
            if remap[idx] == u32::MAX {
                remap[idx] = ordered.len() as u32;
                ordered.push(self.strings[idx]);
            }
        };
        for &id in &self.def_funcs { assign(id); }
        for &id in &self.def_data { assign(id); }
        for &(a, t) in &self.aliases { assign(a); assign(t); }
        for &id in &self.used { assign(id); }
        for &id in &self.root_secs { assign(id); }
        for &(k, st, ln) in &self.def_refs {
            assign(k);
            for &v in &self.gref_pool[st as usize..(st + ln) as usize] { assign(v); }
        }
        for &(k, _, _) in &self.def_local_refs { assign(k); }
        for &(gs, gl, _, _) in &self.local_nodes {
            for &g in &self.gref_pool[gs as usize..(gs + gl) as usize] { assign(g); }
        }

        let flags = if self.has_global_asm { WZRS_FLAG_HAS_GLOBAL_ASM } else { 0 };
        let str_bytes: usize = ordered.iter().map(|s| 4 + s.len()).sum();
        let u32_words = self.def_funcs.len()
            + self.def_data.len()
            + self.aliases.len() * 2
            + self.used.len()
            + self.root_secs.len()
            + self.def_refs.len() * 2
            + self.def_local_refs.len() * 2
            + self.local_nodes.len() * 2
            + self.gref_pool.len()
            + self.lref_pool.len()
            + self.root_local_nodes.len()
            + 12;
        out.reserve(WZRS_HEADER_SIZE + str_bytes + u32_words * 4);

        out.extend_from_slice(&WZRS_MAGIC);
        out.extend_from_slice(&WZRS_VERSION_1.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&(ordered.len() as u32).to_le_bytes());
        for s in &ordered {
            write_bin_str(out, s);
        }

        let write_mapped = |buf: &mut Vec<u8>, items: &[u32]| {
            buf.extend_from_slice(&(items.len() as u32).to_le_bytes());
            for &x in items {
                buf.extend_from_slice(&remap[x as usize].to_le_bytes());
            }
        };

        write_mapped(out, &self.def_funcs);
        write_mapped(out, &self.def_data);
        out.extend_from_slice(&(self.aliases.len() as u32).to_le_bytes());
        for &(a, t) in &self.aliases {
            out.extend_from_slice(&remap[a as usize].to_le_bytes());
            out.extend_from_slice(&remap[t as usize].to_le_bytes());
        }
        write_mapped(out, &self.used);
        write_mapped(out, &self.root_secs);
        out.extend_from_slice(&(self.def_refs.len() as u32).to_le_bytes());
        for &(k, start, len) in &self.def_refs {
            out.extend_from_slice(&remap[k as usize].to_le_bytes());
            write_mapped(out, &self.gref_pool[start as usize..(start + len) as usize]);
        }
        out.extend_from_slice(&(self.def_local_refs.len() as u32).to_le_bytes());
        for &(k, start, len) in &self.def_local_refs {
            out.extend_from_slice(&remap[k as usize].to_le_bytes());
            write_u32_list(out, &self.lref_pool[start as usize..(start + len) as usize]);
        }
        out.extend_from_slice(&(self.local_nodes.len() as u32).to_le_bytes());
        for &(gs, gl, ls, ll) in &self.local_nodes {
            write_mapped(out, &self.gref_pool[gs as usize..(gs + gl) as usize]);
            write_u32_list(out, &self.lref_pool[ls as usize..(ls + ll) as usize]);
        }
        write_u32_list(out, &self.root_local_nodes);
    }

    fn into_owned(self) -> WzSymbolSummary {
        let s = |id: u32| self.strings[id as usize].to_owned();
        let grefs = |start: u32, len: u32| -> Vec<String> {
            self.gref_pool[start as usize..(start + len) as usize]
                .iter()
                .map(|&id| s(id))
                .collect()
        };
        let lrefs = |start: u32, len: u32| -> Vec<u32> {
            self.lref_pool[start as usize..(start + len) as usize].to_vec()
        };
        WzSymbolSummary {
            defined_funcs: self.def_funcs.iter().map(|&id| s(id)).collect(),
            defined_data: self.def_data.iter().map(|&id| s(id)).collect(),
            aliases: self.aliases.iter().map(|&(a, t)| (s(a), s(t))).collect(),
            used_symbols: self.used.iter().map(|&id| s(id)).collect(),
            root_link_section_syms: self.root_secs.iter().map(|&id| s(id)).collect(),
            has_global_asm: self.has_global_asm,
            def_refs: self
                .def_refs
                .iter()
                .map(|&(k, st, ln)| (s(k), grefs(st, ln)))
                .collect(),
            def_local_refs: self
                .def_local_refs
                .iter()
                .map(|&(k, st, ln)| (s(k), lrefs(st, ln)))
                .collect(),
            local_nodes: self
                .local_nodes
                .iter()
                .map(|&(gs, gl, ls, ll)| (grefs(gs, gl), lrefs(ls, ll)))
                .collect(),
            root_local_nodes: self.root_local_nodes,
        }
    }
}

fn encode_wzrs_direct(ir: &Module, meta: &WzModuleMetaRef<'_>, out: &mut Vec<u8>) {
    IndexedWzrs::build(ir, meta).write_wzrs(out);
}

impl WzSymbolSummary {
    /// Extracts a compact [`WzSymbolSummary`] from `ir` and `meta` in `O(V + E)` time.
    pub fn from_ir_and_meta(ir: &Module, meta: &WzModuleMeta) -> Self {
        IndexedWzrs::build(ir, &WzModuleMetaRef::from_meta(meta)).into_owned()
    }

    /// Encodes this summary into the compact deduplicated binary `WZRS` v1 wire format.
    pub fn to_binary_bytes(&self) -> Vec<u8> {
        fn intern_str<'a>(strings: &mut Vec<&'a str>, map: &mut FxHashMap<&'a str, u32>, s: &'a str) -> u32 {
            if let Some(&id) = map.get(s) { return id; }
            let id = u32::try_from(strings.len()).expect("WZRS string table overflow");
            strings.push(s);
            map.insert(s, id);
            id
        }
        let (mut strings, mut map) = (Vec::new(), FxHashMap::default());
        let def_funcs = self.defined_funcs.iter().map(|s| intern_str(&mut strings, &mut map, s)).collect();
        let def_data = self.defined_data.iter().map(|s| intern_str(&mut strings, &mut map, s)).collect();
        let aliases = self.aliases.iter()
            .map(|(a, t)| (intern_str(&mut strings, &mut map, a), intern_str(&mut strings, &mut map, t)))
            .collect();
        let used = self.used_symbols.iter().map(|s| intern_str(&mut strings, &mut map, s)).collect();
        let root_secs = self.root_link_section_syms.iter().map(|s| intern_str(&mut strings, &mut map, s)).collect();
        let (mut gref_pool, mut lref_pool) = (Vec::new(), Vec::new());
        let def_refs = self.def_refs.iter().map(|(k, vs)| {
            let ks = intern_str(&mut strings, &mut map, k);
            let st = gref_pool.len() as u32;
            gref_pool.extend(vs.iter().map(|v| intern_str(&mut strings, &mut map, v)));
            (ks, st, vs.len() as u32)
        }).collect();
        let def_local_refs = self.def_local_refs.iter().map(|(k, vs)| {
            let ks = intern_str(&mut strings, &mut map, k);
            let st = lref_pool.len() as u32;
            lref_pool.extend_from_slice(vs);
            (ks, st, vs.len() as u32)
        }).collect();
        let local_nodes = self.local_nodes.iter().map(|(gs, ls)| {
            let gs_st = gref_pool.len() as u32;
            gref_pool.extend(gs.iter().map(|g| intern_str(&mut strings, &mut map, g)));
            let ls_st = lref_pool.len() as u32;
            lref_pool.extend_from_slice(ls);
            (gs_st, gs.len() as u32, ls_st, ls.len() as u32)
        }).collect();
        let mut out = Vec::new();
        IndexedWzrs {
            strings, has_global_asm: self.has_global_asm, def_funcs, def_data, aliases,
            used, root_secs, def_refs, def_local_refs, local_nodes,
            root_local_nodes: self.root_local_nodes.clone(), gref_pool, lref_pool,
        }.write_wzrs(&mut out);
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
        let mut r = BinReader::new(bytes, WZRS_HEADER_SIZE, "WZRS");

        let max_strings = bytes.len().saturating_sub(r.cursor) / 4;
        if str_count > max_strings {
            return Err("WZRS string count exceeds remaining payload".to_owned());
        }
        let mut strings: Vec<&str> = Vec::with_capacity(str_count);
        for _ in 0..str_count {
            strings.push(r.read_str()?);
        }

        let get_str = |idx: u32| -> Result<String, String> {
            strings
                .get(idx as usize)
                .map(|s| (*s).to_owned())
                .ok_or_else(|| format!("WZRS string index {idx} out of bounds"))
        };
        let read_str_list = |rd: &mut BinReader<'_>| -> Result<Vec<String>, String> {
            let count = rd.read_count(4)?;
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                out.push(get_str(rd.read_u32()?)?);
            }
            Ok(out)
        };

        let defined_funcs = read_str_list(&mut r)?;
        let defined_data = read_str_list(&mut r)?;
        let alias_count = r.read_count(8)?;
        let mut aliases = Vec::with_capacity(alias_count);
        for _ in 0..alias_count {
            let a = get_str(r.read_u32()?)?;
            let t = get_str(r.read_u32()?)?;
            aliases.push((a, t));
        }
        let used_symbols = read_str_list(&mut r)?;
        let root_link_section_syms = read_str_list(&mut r)?;
        let def_refs_count = r.read_count(8)?;
        let mut def_refs = Vec::with_capacity(def_refs_count);
        for _ in 0..def_refs_count {
            let k = get_str(r.read_u32()?)?;
            let vs = read_str_list(&mut r)?;
            def_refs.push((k, vs));
        }
        let def_local_count = r.read_count(8)?;
        let mut def_local_refs = Vec::with_capacity(def_local_count);
        for _ in 0..def_local_count {
            let k = get_str(r.read_u32()?)?;
            let ls = r.read_u32_list()?;
            def_local_refs.push((k, ls));
        }
        let local_count = r.read_count(8)?;
        let mut local_nodes = Vec::with_capacity(local_count);
        for _ in 0..local_count {
            let gs = read_str_list(&mut r)?;
            let ls = r.read_u32_list()?;
            local_nodes.push((gs, ls));
        }
        let root_local_nodes = r.read_u32_list()?;
        r.finish()?;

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

fn write_sorted_u32_str_pairs<'a>(
    out: &mut Vec<u8>,
    len: usize,
    iter: impl Iterator<Item = (u32, &'a str)>,
) {
    match len {
        0 => out.extend_from_slice(&0u32.to_le_bytes()),
        1 => {
            let mut it = iter;
            if let Some((k, s)) = it.next() {
                out.extend_from_slice(&1u32.to_le_bytes());
                out.extend_from_slice(&k.to_le_bytes());
                write_bin_str(out, s);
            }
        }
        n => {
            let mut pairs: Vec<(u32, &str)> = Vec::with_capacity(n);
            pairs.extend(iter);
            pairs.sort_unstable();
            out.extend_from_slice(&(pairs.len() as u32).to_le_bytes());
            for (k, s) in pairs {
                out.extend_from_slice(&k.to_le_bytes());
                write_bin_str(out, s);
            }
        }
    }
}

/// Streams compact deterministic binary `WZTM` v1 `TargetMeta` directly into `out`.
fn encode_target_meta_binary(meta: &WzModuleMetaRef<'_>, is_thin: bool, out: &mut Vec<u8>) {
    let flags = if is_thin { WZTM_FLAG_THIN_LTO } else { 0 };
    out.extend_from_slice(&WZTM_MAGIC);
    out.extend_from_slice(&WZTM_VERSION_1.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    write_bin_str(out, meta.module_name);

    match meta.extern_data.len() {
        0 => out.extend_from_slice(&0u32.to_le_bytes()),
        1 => {
            let id = meta.extern_data.iter().next().unwrap().raw();
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&id.to_le_bytes());
        }
        n => {
            let mut ids: Vec<u32> = Vec::with_capacity(n);
            ids.extend(meta.extern_data.iter().map(|d| d.raw()));
            ids.sort_unstable();
            write_u32_list(out, &ids);
        }
    }
    write_sorted_u32_str_pairs(
        out,
        meta.fn_link_sections.len(),
        meta.fn_link_sections.iter().map(|(f, s)| (f.raw(), s.as_str())),
    );
    write_sorted_u32_str_pairs(
        out,
        meta.data_link_sections.len(),
        meta.data_link_sections.iter().map(|(d, s)| (d.raw(), s.as_str())),
    );
    match meta.fn_aligns.len() {
        0 => out.extend_from_slice(&0u32.to_le_bytes()),
        1 => {
            let (f, a) = meta.fn_aligns.iter().next().unwrap();
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&f.raw().to_le_bytes());
            out.extend_from_slice(&a.to_le_bytes());
        }
        n => {
            let mut aligns: Vec<(u32, u32)> = Vec::with_capacity(n);
            aligns.extend(meta.fn_aligns.iter().map(|(f, &a)| (f.raw(), a)));
            aligns.sort_unstable();
            out.extend_from_slice(&(aligns.len() as u32).to_le_bytes());
            for (raw, a) in aligns {
                out.extend_from_slice(&raw.to_le_bytes());
                out.extend_from_slice(&a.to_le_bytes());
            }
        }
    }
    out.extend_from_slice(&(meta.data_aliases.len() as u32).to_le_bytes());
    for &(a, t, l, v) in meta.data_aliases {
        out.extend_from_slice(&a.raw().to_le_bytes());
        out.extend_from_slice(&t.raw().to_le_bytes());
        out.push(linkage_to_tag(l));
        out.push(visibility_to_tag(v));
    }
    out.extend_from_slice(&(meta.used_symbols.len() as u32).to_le_bytes());
    for s in meta.used_symbols {
        write_bin_str(out, s);
    }
}

/// Strictly bounds-checked decoder for binary `WZTM` v1 `TargetMeta` records.
fn decode_target_meta_binary(bytes: &[u8], ir: &Module, meta: &mut WzModuleMeta) -> Result<(), String> {
    if bytes.len() < WZTM_HEADER_SIZE || bytes[0..4] != WZTM_MAGIC {
        return Err("invalid WZTM header".to_owned());
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != WZTM_VERSION_1 {
        return Err(format!("unsupported WZTM version {version}"));
    }
    let mut r = BinReader::new(bytes, WZTM_HEADER_SIZE, "WZTM");
    meta.module_name = r.read_str()?.to_owned();
    let n_ext = r.read_count(4)?;
    meta.extern_data.reserve(n_ext);
    for _ in 0..n_ext {
        let did = DataId::new(r.read_u32()?);
        if did.index() < ir.data_objects.len() { meta.extern_data.insert(did); }
    }
    let n_fn_sec = r.read_count(8)?;
    meta.fn_link_sections.reserve(n_fn_sec);
    for _ in 0..n_fn_sec {
        let (fid, sec) = (FuncId::new(r.read_u32()?), r.read_str()?);
        if fid.index() < ir.func_index.len() { meta.fn_link_sections.insert(fid, sec.to_owned()); }
    }
    let n_data_sec = r.read_count(8)?;
    meta.data_link_sections.reserve(n_data_sec);
    for _ in 0..n_data_sec {
        let (did, sec) = (DataId::new(r.read_u32()?), r.read_str()?);
        if did.index() < ir.data_objects.len() { meta.data_link_sections.insert(did, sec.to_owned()); }
    }
    let n_align = r.read_count(8)?;
    meta.fn_aligns.reserve(n_align);
    for _ in 0..n_align {
        let (fid, align) = (FuncId::new(r.read_u32()?), r.read_u32()?);
        if fid.index() < ir.func_index.len() { meta.fn_aligns.insert(fid, align); }
    }
    let n_alias = r.read_count(10)?;
    meta.data_aliases.reserve(n_alias);
    for _ in 0..n_alias {
        let (ad, td) = (DataId::new(r.read_u32()?), DataId::new(r.read_u32()?));
        let l = linkage_from_tag(u64::from(r.read_u8()?));
        let v = visibility_from_tag(u64::from(r.read_u8()?));
        if let (Some(l), Some(v)) = (l, v)
            && ad.index() < ir.data_objects.len()
            && td.index() < ir.data_objects.len()
        {
            meta.data_aliases.push((ad, td, l, v));
        }
    }
    meta.used_symbols = r.read_str_list()?;
    r.finish()
}

/// Legacy JSON `TargetMeta` decoder retained for backward compatibility with cached bundles.
fn decode_target_meta_json(payload: &[u8], ir: &Module, meta: &mut WzModuleMeta) {
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(payload) else { return };
    if let Some(name) = val.get("module_name").and_then(|v| v.as_str()) {
        meta.module_name = name.to_owned();
    }
    if let Some(arr) = val.get("extern_data").and_then(|v| v.as_array()) {
        for raw in arr.iter().filter_map(|v| v.as_u64().and_then(|n| u32::try_from(n).ok())) {
            let did = DataId::new(raw);
            if did.index() < ir.data_objects.len() { meta.extern_data.insert(did); }
        }
    }
    if let Some(arr) = val.get("fn_link_sections").and_then(|v| v.as_array()) {
        for pair in arr.iter().filter_map(|e| e.as_array()).filter(|p| p.len() == 2) {
            if let (Some(raw), Some(sec)) = (pair[0].as_u64().and_then(|n| u32::try_from(n).ok()), pair[1].as_str()) {
                let fid = FuncId::new(raw);
                if fid.index() < ir.func_index.len() { meta.fn_link_sections.insert(fid, sec.to_owned()); }
            }
        }
    }
    if let Some(arr) = val.get("data_link_sections").and_then(|v| v.as_array()) {
        for pair in arr.iter().filter_map(|e| e.as_array()).filter(|p| p.len() == 2) {
            if let (Some(raw), Some(sec)) = (pair[0].as_u64().and_then(|n| u32::try_from(n).ok()), pair[1].as_str()) {
                let did = DataId::new(raw);
                if did.index() < ir.data_objects.len() { meta.data_link_sections.insert(did, sec.to_owned()); }
            }
        }
    }
    if let Some(arr) = val.get("fn_aligns").and_then(|v| v.as_array()) {
        for pair in arr.iter().filter_map(|e| e.as_array()).filter(|p| p.len() == 2) {
            if let (Some(raw), Some(align)) = (
                pair[0].as_u64().and_then(|n| u32::try_from(n).ok()),
                pair[1].as_u64().and_then(|n| u32::try_from(n).ok()),
            ) {
                let fid = FuncId::new(raw);
                if fid.index() < ir.func_index.len() { meta.fn_aligns.insert(fid, align); }
            }
        }
    }
    if let Some(arr) = val.get("data_aliases").and_then(|v| v.as_array()) {
        for q in arr.iter().filter_map(|e| e.as_array()).filter(|q| q.len() == 4) {
            if let (Some(a), Some(t), Some(l), Some(v)) = (
                q[0].as_u64().and_then(|n| u32::try_from(n).ok()),
                q[1].as_u64().and_then(|n| u32::try_from(n).ok()),
                q[2].as_u64().and_then(linkage_from_tag),
                q[3].as_u64().and_then(visibility_from_tag),
            ) {
                let (ad, td) = (DataId::new(a), DataId::new(t));
                if ad.index() < ir.data_objects.len() && td.index() < ir.data_objects.len() {
                    meta.data_aliases.push((ad, td, l, v));
                }
            }
        }
    }
    if let Some(arr) = val.get("used_symbols").and_then(|v| v.as_array()) {
        meta.used_symbols.extend(arr.iter().filter_map(|v| v.as_str().map(str::to_owned)));
    }
}

#[inline]
fn write_wzlt_record(
    out: &mut Vec<u8>,
    kind: RecordKind,
    flags: u32,
    write_payload: impl FnOnce(&mut Vec<u8>),
) {
    out.extend_from_slice(&(kind as u32).to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    let len_pos = out.len();
    out.extend_from_slice(&0u64.to_le_bytes());
    let payload_start = out.len();
    write_payload(out);
    let payload_len = (out.len() - payload_start) as u64;
    out[len_pos..len_pos + 8].copy_from_slice(&payload_len.to_le_bytes());
}

/// Streams a complete deterministic BLAKE3-verified `WZLT` v1 envelope into a single
/// pre-sized buffer with zero metadata cloning and zero intermediate record `Vec`s.
fn encode_wzlt_bundle_with_meta_ref(
    ir: &Module,
    meta: &WzModuleMetaRef<'_>,
    is_thin: bool,
) -> Result<Vec<u8>, String> {
    let wzir_bytes = encode_module(ir);

    let mut flags = if is_thin { WZLT_FLAG_THIN_LTO } else { 0 };
    if meta.pre_lto_optimized {
        flags |= WZLT_FLAG_PRE_LTO_DONE;
    }
    let record_count: u32 = if is_thin { 4 } else { 3 };
    let est_meta = 64 + meta.module_name.len() + meta.extern_data.len() * 4;
    let est_cap = WZLT_HEADER_SIZE
        + WZLT_RECORD_HEADER_SIZE * (record_count as usize)
        + wzir_bytes.len()
        + est_meta
        + 1024;
    let mut out = Vec::with_capacity(est_cap);
    out.resize(WZLT_HEADER_SIZE, 0);

    write_wzlt_record(&mut out, RecordKind::WzirBitcode, 0, |buf| {
        buf.extend_from_slice(&wzir_bytes);
    });
    drop(wzir_bytes);

    write_wzlt_record(&mut out, RecordKind::TargetMeta, 0, |buf| {
        encode_target_meta_binary(meta, is_thin, buf);
    });

    write_wzlt_record(&mut out, RecordKind::ReachSummary, 0, |buf| {
        encode_wzrs_direct(ir, meta, buf);
    });

    // Only emit `ModuleSummary` for ThinLocal/ThinLTO bitcode where `prepare_thin`
    // indexes summaries without decoding IR. Lazy `.rlib` bundles (`!is_thin`) are read
    // via `decode_wzlt_bundle_full` directly, and `decode_wzlt_summary` already falls back
    // to decoding IR if ever invoked on a non-thin bundle.
    if is_thin {
        write_wzlt_record(&mut out, RecordKind::ModuleSummary, 0, |buf| {
            encode_wzms_direct(ir, meta, buf);
        });
    }

    let payload_len = (out.len() - WZLT_HEADER_SIZE) as u64;
    out[0..4].copy_from_slice(&WZLT_MAGIC);
    out[4..6].copy_from_slice(&WZLT_VERSION_1.to_le_bytes());
    out[6..8].copy_from_slice(&flags.to_le_bytes());
    out[8..12].copy_from_slice(&record_count.to_le_bytes());
    out[12..20].copy_from_slice(&payload_len.to_le_bytes());
    let digest = wz_runtime::hash::blake3_bytes(&out[WZLT_HEADER_SIZE..]);
    out[20..52].copy_from_slice(&digest);
    Ok(out)
}

/// Encodes a full [`WzModule`] (SSA IR plus all side-table metadata) into a
/// BLAKE3-verified `WZLT` v1 envelope.
pub fn encode_wzlt_bundle_full(module: &WzModule, is_thin: bool) -> Result<Vec<u8>, String> {
    let meta = WzModuleMetaRef::from_module(module);
    encode_wzlt_bundle_with_meta_ref(&module.ir, &meta, is_thin)
}

/// Encodes a `wz_ir::Module` into a BLAKE3-verified `WZLT` v1 envelope.
pub fn encode_wzlt_bundle(
    module_name: &str,
    ir: &Module,
    is_thin: bool,
) -> Result<Vec<u8>, String> {
    let empty_externs = FxHashSet::default();
    encode_wzlt_bundle_with_externs(module_name, ir, &empty_externs, is_thin)
}

/// Encodes a `wz_ir::Module` and its `extern_data` declaration set into a
/// BLAKE3-verified `WZLT` v1 envelope.
pub fn encode_wzlt_bundle_with_externs(
    module_name: &str,
    ir: &Module,
    extern_data: &FxHashSet<DataId>,
    is_thin: bool,
) -> Result<Vec<u8>, String> {
    let empty_fn_secs = FxHashMap::default();
    let empty_data_secs = FxHashMap::default();
    let empty_aligns = FxHashMap::default();
    let meta = WzModuleMetaRef {
        module_name,
        extern_data,
        fn_link_sections: &empty_fn_secs,
        data_link_sections: &empty_data_secs,
        fn_aligns: &empty_aligns,
        data_aliases: &[],
        used_symbols: &[],
        pre_lto_optimized: false,
    };
    encode_wzlt_bundle_with_meta_ref(ir, &meta, is_thin)
}

/// Encodes a `wz_ir::Module` together with all [`WzModuleMeta`] side tables into a
/// deterministic BLAKE3-verified `WZLT` v1 envelope.
pub fn encode_wzlt_bundle_with_meta(
    ir: &Module,
    meta: &WzModuleMeta,
    is_thin: bool,
) -> Result<Vec<u8>, String> {
    let meta_ref = WzModuleMetaRef::from_meta(meta);
    encode_wzlt_bundle_with_meta_ref(ir, &meta_ref, is_thin)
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
            if meta_rec.payload.starts_with(&WZTM_MAGIC) {
                decode_target_meta_binary(meta_rec.payload, &ir, &mut meta)
                    .map_err(|e| format!("invalid WZTM TargetMeta inside WZLT: {e}"))?;
            } else {
                decode_target_meta_json(meta_rec.payload, &ir, &mut meta);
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
        if rec.payload.starts_with(&WZMS_MAGIC) {
            return ModuleSymbolSummary::from_binary_bytes(rec.payload);
        }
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
#[path = "pre_lto_tests.rs"]
mod tests;
