//! Debug information (`DebugInfoCodegenMethods`, `DebugInfoBuilderMethods`) and
//! coverage instrumentation (`CoverageInfoBuilderMethods`) for `wz-mir`.
//!
//! `wz-ir` instructions carry no source-location field, and `wz-obj`'s DWARF /
//! CodeView writers consume line entries keyed by *machine-code offsets*, which only
//! a machine backend can produce. `wz-mir` therefore records a per-CGU **side table**
//! ([`DebugUnitInfo`], carried in [`crate::cx::WzModule::debug`]) holding:
//!
//! - deduplicated source files and lexical scopes,
//! - one [`DebugInstLoc`] per emitted IR instruction (`FuncId`, `InstId` -> source loc),
//! - every debug variable (name, type name, size/align, declaring scope/line), and
//! - every variable binding ([`DebugVarBinding`]: memory home or SSA value, anchored
//!   at the IR position where it takes effect).
//!
//! The table is handed unchanged to [`crate::driver::CodegenEmitter::emit_wz_object`];
//! a machine backend maps `InstId`s to its emitted offsets to build `line_entries` /
//! `local_vars`. `wz-mir` never fabricates DWARF itself.
//!
//! `-C instrument-coverage` is NOT implemented yet and is rejected with a hard error
//! (spec 04 §1.3.3 fail-closed) rather than silently producing uninstrumented code.

use std::ops::Range;

use rustc_abi::Size;
use rustc_codegen_ssa::mir::debuginfo::VariableKind;
use rustc_codegen_ssa::traits::{
    CoverageInfoBuilderMethods, DebugInfoBuilderMethods, DebugInfoCodegenMethods,
};
use rustc_hash::FxHashMap;
use rustc_middle::mir::coverage::CoverageKind;
use rustc_middle::ty::layout::LayoutOf;
use rustc_middle::ty::{ExistentialTraitRef, Instance, Ty};
use rustc_span::{BytePos, RemapPathScopeComponents, SourceFile, Span, StableSourceFileId, Symbol};
use rustc_target::callconv::FnAbi;
use wz_ir::{BlockId, FuncId, InstId, SlotId, ValueId};

use crate::builder::WzBuilder;
use crate::cx::WzCodegenCx;
use crate::repr::{WzDebugLoc, WzDebugScope, WzDebugVar, WzValue};

/// Deduplicated source file record for DWARF/CodeView emission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DebugFileRecord {
    pub id: u32,
    pub path: String,
}

/// Recorded source location (`file_id`, 1-based `line`, 1-based `col`, `scope`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DebugSourceLoc {
    pub file_id: u32,
    pub line: u32,
    pub col: u32,
    pub scope: WzDebugScope,
    pub inlined_at: Option<WzDebugLoc>,
    pub discriminator: u32,
}

/// Lexical or function debug scope metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DebugScopeRecord {
    pub id: WzDebugScope,
    pub parent: Option<WzDebugScope>,
    pub func: Option<FuncId>,
    pub name: String,
    pub file_id: u32,
    pub line: u32,
}

/// Local variable or argument debug declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DebugVarRecord {
    pub id: WzDebugVar,
    pub name: String,
    /// Fully qualified Rust type name (`with_no_trimmed_paths`).
    pub type_name: String,
    /// Layout size of the variable's type in bytes.
    pub type_size: u64,
    /// ABI alignment of the variable's type in bytes.
    pub type_align: u64,
    pub scope: WzDebugScope,
    pub is_arg: bool,
    pub arg_index: u32,
    pub file_id: u32,
    pub line: u32,
    /// Stack slot of the most recent memory-home binding (convenience mirror of
    /// [`DebugVarBinding`] entries with [`DebugVarLocation::Slot`]).
    pub slot: Option<SlotId>,
}

/// Source location attached to one emitted `wz-ir` instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DebugInstLoc {
    pub func: FuncId,
    pub inst: InstId,
    pub loc: WzDebugLoc,
}

/// Where a debug variable's value can be found from its binding point onward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DebugVarLocation {
    /// Memory home in a function stack slot (`llvm.dbg.declare`-style).
    Slot(SlotId),
    /// Memory home addressed by an SSA pointer value.
    Address(ValueId),
    /// Value held directly in an SSA register (`llvm.dbg.value`-style).
    Value(ValueId),
    /// Value (or address) is a compile-time constant (`ConstId` index in the CGU).
    Const(u32),
    /// The value has no trackable IR representation (aggregate / ZST); a backend
    /// must report it as optimized-out rather than invent a location.
    Unavailable,
}

/// One debug-variable binding event recorded while lowering a function body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DebugVarBinding {
    pub var: WzDebugVar,
    pub func: FuncId,
    /// Source location of the binding (`DILocation`).
    pub loc: WzDebugLoc,
    /// Block that was current when the binding was emitted.
    pub block: BlockId,
    /// Last instruction of `block` at binding time (`None` = binding precedes every
    /// instruction in `block`). The binding is live immediately after this anchor.
    pub after_inst: Option<InstId>,
    pub location: DebugVarLocation,
    /// `true` for `dbg_var_addr` (memory) bindings, `false` for `dbg_var_value`.
    pub is_address: bool,
    pub direct_offset: u64,
    pub indirect_offsets: Vec<u64>,
    /// Optional `(start, end)` byte fragment of the variable described by this binding.
    pub fragment: Option<(u64, u64)>,
}

/// Coverage counter instrumentation record (reserved for the future coverage
/// implementation; never populated while coverage is rejected).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CoverageCounterEntry {
    pub func_name: String,
    pub counter_id: u32,
}

/// Module-level debuginfo side table carried inside [`crate::cx::WzModule`].
#[derive(Clone, Debug, Default)]
pub struct DebugUnitInfo {
    pub files: Vec<DebugFileRecord>,
    pub scopes: Vec<DebugScopeRecord>,
    pub locs: Vec<DebugSourceLoc>,
    pub vars: Vec<DebugVarRecord>,
    pub vtable_debug_names: Vec<String>,
    /// Per-instruction source locations, in emission order.
    pub inst_locs: Vec<DebugInstLoc>,
    /// Per-function dense `InstId -> WzDebugLoc` table (indexed by `FuncId::index()`
    /// then `InstId::index()`, with `WzDebugLoc(0)` meaning unanchored) so recording
    /// during lowering avoids per-instruction `FxHashMap` hashing and line-table
    /// emission looks up each `InstId` in O(1) without binary search.
    inst_locs_by_func: Vec<Vec<WzDebugLoc>>,
    /// When `true`, only line-table data (`files`, `locs`, `inst_locs` / `inst_locs_by_func`)
    /// is collected; variable declarations, bindings, scopes, and vtable debug names are skipped.
    pub line_tables_only: bool,
    /// O(1) lookup table for [`Self::intern_file`].
    file_index: FxHashMap<String, u32>,
    /// O(1) memoization of [`SourceFile::stable_id`] -> [`DebugFileRecord::id`] so
    /// repeated debuginfo calls avoid re-formatting remapped paths.
    source_file_cache: FxHashMap<StableSourceFileId, u32>,
    /// O(1) memoization of `(scope, inlined_at, span.lo().0)` -> [`WzDebugLoc`].
    loc_cache: FxHashMap<(WzDebugScope, Option<WzDebugLoc>, u32), WzDebugLoc>,
    /// Fast line-table-only memoization of `span.lo().0` -> [`WzDebugLoc`].
    line_loc_cache: FxHashMap<u32, WzDebugLoc>,
    /// Variable binding events, in emission order.
    pub var_bindings: Vec<DebugVarBinding>,
    /// Set when an IR transformation that does not preserve `InstId`/`ValueId`
    /// numbering ran after lowering; `inst_locs` / `var_bindings` were dropped
    /// (declarations, scopes and files remain valid).
    pub ir_anchors_invalidated: bool,
}

impl DebugUnitInfo {
    /// Creates an empty [`DebugUnitInfo`] configured for line-tables-only collection
    /// (skipping variable declarations, bindings, scopes, and vtable debug names).
    pub fn new_line_tables_only() -> Self {
        Self {
            line_tables_only: true,
            ..Self::default()
        }
    }

    /// Returns `true` if no per-instruction or variable information was recorded.
    pub fn is_empty(&self) -> bool {
        self.inst_locs.is_empty()
            && self.inst_locs_by_func.is_empty()
            && self.vars.is_empty()
            && self.var_bindings.is_empty()
    }

    /// Resolves a [`WzDebugLoc`] handle to its recorded source location.
    pub fn loc(&self, loc: WzDebugLoc) -> Option<&DebugSourceLoc> {
        self.locs.get(loc.0.checked_sub(1)? as usize)
    }

    /// Resolves a [`WzDebugVar`] handle to its declaration record.
    pub fn var(&self, var: WzDebugVar) -> Option<&DebugVarRecord> {
        self.vars.get(var.0.checked_sub(1)? as usize)
    }

    /// Records the source location of one emitted IR instruction.
    #[inline]
    pub fn record_inst_loc(&mut self, func: FuncId, inst: InstId, loc: WzDebugLoc) {
        self.inst_locs.push(DebugInstLoc { func, inst, loc });
        self.record_inst_loc_indexed(func, inst, loc);
    }

    /// Records the source location of one emitted IR instruction into the dense
    /// per-function table only (skipping the redundant flat `inst_locs` mirror for
    /// line-table emitters).
    #[inline]
    pub(crate) fn record_inst_loc_indexed(&mut self, func: FuncId, inst: InstId, loc: WzDebugLoc) {
        if loc.0 == 0 {
            if let Some(entries) = self.inst_locs_by_func.get_mut(func.index())
                && let Some(slot) = entries.get_mut(inst.index())
            {
                *slot = WzDebugLoc::default();
            }
            return;
        }
        let fidx = func.index();
        if fidx >= self.inst_locs_by_func.len() {
            self.inst_locs_by_func.resize_with(fidx + 1, Vec::new);
        }
        let entries = &mut self.inst_locs_by_func[fidx];
        let iidx = inst.index();
        if iidx == entries.len() {
            entries.push(loc);
        } else if iidx < entries.len() {
            entries[iidx] = loc;
        } else {
            entries.resize(iidx, WzDebugLoc::default());
            entries.push(loc);
        }
    }

    /// Replaces the dense per-function `InstId -> WzDebugLoc` table in bulk (used by `core_ffi` decode).
    #[inline]
    pub(crate) fn set_inst_locs_by_func(&mut self, rows: Vec<Vec<WzDebugLoc>>) {
        self.inst_locs_by_func = rows;
    }

    /// Returns the dense per-function `InstId -> WzDebugLoc` slice when indexed
    /// (empty sentinel `WzDebugLoc(0)` means no location recorded for that `InstId`).
    #[inline]
    pub fn inst_locs_for(&self, func: FuncId) -> Option<&[WzDebugLoc]> {
        self.inst_locs_by_func
            .get(func.index())
            .filter(|v| !v.is_empty())
            .map(Vec::as_slice)
    }

    /// Exposes the dense per-function table for content-addressed debug cache hashing.
    #[inline]
    pub(crate) fn inst_locs_by_func(&self) -> &[Vec<WzDebugLoc>] {
        &self.inst_locs_by_func
    }

    /// Returns `(InstId, source location)` pairs recorded for `func`, in `InstId` order
    /// (the input a machine backend needs to build its line table).
    pub fn line_table_for(&self, func: FuncId) -> Vec<(InstId, DebugSourceLoc)> {
        if !self.inst_locs_by_func.is_empty() {
            return self
                .inst_locs_by_func
                .get(func.index())
                .map(|entries| {
                    entries
                        .iter()
                        .enumerate()
                        .filter_map(|(idx, &loc)| {
                            self.loc(loc).map(|l| (InstId::from_usize(idx), *l))
                        })
                        .collect()
                })
                .unwrap_or_default();
        }
        self.inst_locs
            .iter()
            .filter(|e| e.func == func)
            .filter_map(|e| self.loc(e.loc).map(|l| (e.inst, *l)))
            .collect()
    }

    /// Returns every variable binding recorded for `func`.
    pub fn bindings_for(&self, func: FuncId) -> impl Iterator<Item = &DebugVarBinding> {
        self.var_bindings.iter().filter(move |b| b.func == func)
    }

    /// Drops all IR-anchored records after a renumbering IR transformation.
    pub fn invalidate_ir_anchors(&mut self) {
        if !self.inst_locs.is_empty()
            || !self.inst_locs_by_func.is_empty()
            || !self.var_bindings.is_empty()
        {
            self.inst_locs.clear();
            self.inst_locs_by_func.clear();
            self.var_bindings.clear();
            for v in &mut self.vars {
                v.slot = None;
            }
            self.ir_anchors_invalidated = true;
        }
    }

    pub fn intern_file(&mut self, path: &str) -> u32 {
        if let Some(&id) = self.file_index.get(path) {
            return id;
        }
        if self.file_index.len() < self.files.len() {
            for f in &self.files {
                self.file_index.entry(f.path.clone()).or_insert(f.id);
            }
            if let Some(&id) = self.file_index.get(path) {
                return id;
            }
        }
        let id = self.files.len() as u32;
        let owned = path.to_owned();
        self.file_index.insert(owned.clone(), id);
        self.files.push(DebugFileRecord { id, path: owned });
        id
    }

    /// Interns `file`'s debuginfo-remapped path (respecting `--remap-path-prefix`
    /// under [`RemapPathScopeComponents::DEBUGINFO`]), memoized by
    /// `file.stable_id` so repeated debuginfo queries don't re-format or allocate.
    pub fn intern_source_file(&mut self, file: &SourceFile) -> u32 {
        if let Some(&id) = self.source_file_cache.get(&file.stable_id) {
            return id;
        }
        let path = file
            .name
            .display(RemapPathScopeComponents::DEBUGINFO)
            .to_string_lossy();
        let id = self.intern_file(&path);
        self.source_file_cache.insert(file.stable_id, id);
        id
    }

    pub fn add_scope(&mut self, mut rec: DebugScopeRecord) -> WzDebugScope {
        let id = WzDebugScope(self.scopes.len() as u32 + 1);
        rec.id = id;
        self.scopes.push(rec);
        id
    }

    pub fn add_loc(&mut self, loc: DebugSourceLoc) -> WzDebugLoc {
        let id = WzDebugLoc(self.locs.len() as u32 + 1);
        self.locs.push(loc);
        id
    }

    pub fn add_var(&mut self, mut rec: DebugVarRecord) -> WzDebugVar {
        let id = WzDebugVar(self.vars.len() as u32 + 1);
        rec.id = id;
        self.vars.push(rec);
        id
    }
}

impl<'tcx> DebugInfoCodegenMethods<'tcx> for WzCodegenCx<'tcx> {
    fn create_vtable_debuginfo(
        &self,
        ty: Ty<'tcx>,
        trait_ref: Option<ExistentialTraitRef<'tcx>>,
        _vtable: Self::Value,
    ) {
        if self.debug_line_tables_only() {
            return;
        }
        let desc = rustc_middle::ty::print::with_no_trimmed_paths!(match trait_ref {
            Some(tr) => format!("vtable<{ty} as {tr}>"),
            None => format!("vtable<{ty}>"),
        });
        self.state.borrow_mut().debug.vtable_debug_names.push(desc);
    }
}

impl<'a, 'tcx> WzBuilder<'a, 'tcx> {
    fn intern_source_file(&mut self, sf: &SourceFile) -> u32 {
        if let Some(&id) = self.cx.dbg_file_id_cache.borrow().get(&sf.stable_id) {
            return id;
        }
        let id = self.cx.state.borrow_mut().debug.intern_source_file(sf);
        self.cx.dbg_file_id_cache.borrow_mut().insert(sf.stable_id, id);
        id
    }
}

impl<'a, 'tcx> DebugInfoBuilderMethods<'tcx> for WzBuilder<'a, 'tcx> {
    fn dbg_scope_fn(
        &mut self,
        instance: Instance<'tcx>,
        _fn_abi: &FnAbi<'tcx, Ty<'tcx>>,
        maybe_definition_llfn: Option<Self::Function>,
    ) -> Self::DIScope {
        if self.cx.debug_line_tables_only() {
            return WzDebugScope::default();
        }
        let span = self.cx.tcx.def_span(instance.def_id());
        let loc = self.cx.tcx.sess.source_map().lookup_char_pos(span.lo());
        let name = self.cx.tcx.symbol_name(instance).name.to_owned();
        let mut st = self.cx.state.borrow_mut();
        let file_id = st.debug.intern_source_file(&loc.file);
        st.debug.add_scope(DebugScopeRecord {
            id: WzDebugScope::default(),
            parent: None,
            func: maybe_definition_llfn,
            name,
            file_id,
            line: loc.line as u32,
        })
    }

    fn dbg_create_lexical_block(
        &mut self,
        pos: BytePos,
        parent_scope: Self::DIScope,
    ) -> Self::DIScope {
        if self.cx.debug_line_tables_only() {
            return parent_scope;
        }
        let loc = self.cx.tcx.sess.source_map().lookup_char_pos(pos);
        let mut st = self.cx.state.borrow_mut();
        let file_id = st.debug.intern_source_file(&loc.file);
        st.debug.add_scope(DebugScopeRecord {
            id: WzDebugScope::default(),
            parent: Some(parent_scope),
            func: Some(self.func),
            name: String::new(),
            file_id,
            line: loc.line as u32,
        })
    }

    fn dbg_location_clone_with_discriminator(
        &mut self,
        loc: Self::DILocation,
        discriminator: u32,
    ) -> Option<Self::DILocation> {
        if !self.cx.record_ir_dbg_anchors {
            return Some(WzDebugLoc::default());
        }
        if self.cx.debug_line_tables_only() {
            return Some(loc);
        }
        let mut st = self.cx.state.borrow_mut();
        let idx = loc.0.checked_sub(1)? as usize;
        let mut cloned = *st.debug.locs.get(idx)?;
        cloned.discriminator = discriminator;
        Some(st.debug.add_loc(cloned))
    }

    fn dbg_loc(
        &mut self,
        scope: Self::DIScope,
        inlined_at: Option<Self::DILocation>,
        span: Span,
    ) -> Self::DILocation {
        if !self.cx.record_ir_dbg_anchors {
            return WzDebugLoc::default();
        }
        if self.cx.debug_line_tables_only() {
            let pos = span.lo();
            if self.last_line_loc.1.0 != 0 && self.last_line_loc.0 == pos.0 {
                return self.last_line_loc.1;
            }
            if let Some(&cached) = self.cx.state.borrow().debug.line_loc_cache.get(&pos.0) {
                self.last_line_loc = (pos.0, cached);
                return cached;
            }
            let (file_id, line) = match self.cx.tcx.sess.source_map().lookup_line(pos) {
                Ok(fl) => (self.intern_source_file(&fl.sf), fl.line as u32 + 1),
                Err(sf) => (self.intern_source_file(&sf), 1),
            };
            let mut st = self.cx.state.borrow_mut();
            let id = st.debug.add_loc(DebugSourceLoc {
                file_id,
                line,
                col: 0,
                scope: WzDebugScope::default(),
                inlined_at: None,
                discriminator: 0,
            });
            st.debug.line_loc_cache.insert(pos.0, id);
            self.last_line_loc = (pos.0, id);
            return id;
        }
        let key = (scope, inlined_at, span.lo().0);
        if let Some(&cached) = self.cx.state.borrow().debug.loc_cache.get(&key) {
            return cached;
        }
        let loc = self.cx.tcx.sess.source_map().lookup_char_pos(span.lo());
        let mut st = self.cx.state.borrow_mut();
        let file_id = st.debug.intern_source_file(&loc.file);
        let id = st.debug.add_loc(DebugSourceLoc {
            file_id,
            line: loc.line as u32,
            col: loc.col_display as u32 + 1,
            scope,
            inlined_at,
            discriminator: 0,
        });
        st.debug.loc_cache.insert(key, id);
        id
    }

    fn extend_scope_to_file(
        &mut self,
        scope_metadata: Self::DIScope,
        file: &SourceFile,
    ) -> Self::DIScope {
        if self.cx.debug_line_tables_only() {
            return scope_metadata;
        }
        let mut st = self.cx.state.borrow_mut();
        let file_id = st.debug.intern_source_file(file);
        st.debug.add_scope(DebugScopeRecord {
            id: WzDebugScope::default(),
            parent: Some(scope_metadata),
            func: Some(self.func),
            name: String::new(),
            file_id,
            line: 1,
        })
    }

    fn create_dbg_var(
        &mut self,
        variable_name: Symbol,
        variable_type: Ty<'tcx>,
        scope_metadata: Self::DIScope,
        variable_kind: VariableKind,
        span: Span,
    ) -> Self::DIVariable {
        if self.cx.debug_line_tables_only() {
            return WzDebugVar::default();
        }
        let loc = self.cx.tcx.sess.source_map().lookup_char_pos(span.lo());
        let (is_arg, arg_index) = match variable_kind {
            VariableKind::ArgumentVariable(idx) => (true, idx as u32),
            VariableKind::LocalVariable => (false, 0),
        };
        let type_name = if let Some(cached) = self.cx.dbg_type_name_cache.borrow().get(&variable_type)
        {
            cached.clone()
        } else {
            let s = rustc_middle::ty::print::with_no_trimmed_paths!(variable_type.to_string());
            self.cx
                .dbg_type_name_cache
                .borrow_mut()
                .insert(variable_type, s.clone());
            s
        };
        let layout = self.cx.spanned_layout_of(variable_type, span);
        let (type_size, type_align) = (layout.size.bytes(), layout.align.bytes());
        let mut st = self.cx.state.borrow_mut();
        let file_id = st.debug.intern_source_file(&loc.file);
        st.debug.add_var(DebugVarRecord {
            id: WzDebugVar::default(),
            name: variable_name.as_str().to_owned(),
            type_name,
            type_size,
            type_align,
            scope: scope_metadata,
            is_arg,
            arg_index,
            file_id,
            line: loc.line as u32,
            slot: None,
        })
    }

    fn dbg_var_addr(
        &mut self,
        dbg_var: Self::DIVariable,
        dbg_loc: Self::DILocation,
        variable_alloca: Self::Value,
        direct_offset: Size,
        indirect_offsets: &[Size],
        fragment: &Option<Range<Size>>,
    ) {
        if self.cx.debug_line_tables_only() {
            return;
        }
        let location = match variable_alloca {
            WzValue::SlotAddr { slot, .. } => DebugVarLocation::Slot(slot),
            WzValue::Ssa { val, .. } => DebugVarLocation::Address(val),
            WzValue::Const(cid) => DebugVarLocation::Const(cid.0),
            WzValue::Zst | WzValue::Agg(_) => DebugVarLocation::Unavailable,
        };
        if let DebugVarLocation::Slot(slot) = location {
            let mut st = self.cx.state.borrow_mut();
            if let Some(idx) = dbg_var.0.checked_sub(1)
                && let Some(rec) = st.debug.vars.get_mut(idx as usize)
            {
                rec.slot = Some(slot);
            }
        }
        self.record_var_binding(
            dbg_var,
            dbg_loc,
            location,
            true,
            direct_offset,
            indirect_offsets,
            fragment,
        );
    }

    fn dbg_var_value(
        &mut self,
        dbg_var: Self::DIVariable,
        dbg_loc: Self::DILocation,
        value: Self::Value,
        direct_offset: Size,
        indirect_offsets: &[Size],
        fragment: &Option<Range<Size>>,
    ) {
        if self.cx.debug_line_tables_only() {
            return;
        }
        // Never materialize IR for debuginfo: only reference what already exists.
        let location = match value {
            WzValue::Ssa { val, .. } => DebugVarLocation::Value(val),
            WzValue::Const(cid) => DebugVarLocation::Const(cid.0),
            WzValue::SlotAddr { slot, .. } => DebugVarLocation::Slot(slot),
            WzValue::Zst | WzValue::Agg(_) => DebugVarLocation::Unavailable,
        };
        self.record_var_binding(
            dbg_var,
            dbg_loc,
            location,
            false,
            direct_offset,
            indirect_offsets,
            fragment,
        );
    }

    fn set_dbg_loc(&mut self, dbg_loc: Self::DILocation) {
        if self.cx.record_ir_dbg_anchors {
            self.cur_dbg_loc = Some(dbg_loc);
        }
    }

    fn clear_dbg_loc(&mut self) {
        self.cur_dbg_loc = None;
    }

    fn insert_reference_to_gdb_debug_scripts_section_global(&mut self) {}

    fn set_var_name(&mut self, value: Self::Value, name: &str) {
        if self.cx.debug_line_tables_only() {
            return;
        }
        if let WzValue::SlotAddr { func, slot, .. } = value {
            let mut st = self.cx.state.borrow_mut();
            if let Some(f) = st.module.defined_func_mut(func)
                && let Some(s) = f.slots.get_mut(slot.index())
            {
                s.name = Some(name.to_owned());
            }
        }
    }
}

impl<'a, 'tcx> WzBuilder<'a, 'tcx> {
    #[allow(clippy::too_many_arguments)]
    fn record_var_binding(
        &mut self,
        var: WzDebugVar,
        loc: WzDebugLoc,
        location: DebugVarLocation,
        is_address: bool,
        direct_offset: Size,
        indirect_offsets: &[Size],
        fragment: &Option<Range<Size>>,
    ) {
        if !self.cx.record_ir_dbg_anchors || self.cx.debug_line_tables_only() {
            return;
        }
        let mut st = self.cx.state.borrow_mut();
        let after_inst = st
            .module
            .defined_func(self.func)
            .and_then(|f| f.blocks.get(self.block.index()))
            .map(|b| b.last_inst)
            .filter(|i| i.is_valid());
        st.debug.var_bindings.push(DebugVarBinding {
            var,
            func: self.func,
            loc,
            block: self.block,
            after_inst,
            location,
            is_address,
            direct_offset: direct_offset.bytes(),
            indirect_offsets: indirect_offsets.iter().map(|o| o.bytes()).collect(),
            fragment: fragment.as_ref().map(|r| (r.start.bytes(), r.end.bytes())),
        });
    }
}

/// Diagnostic emitted when `-C instrument-coverage` reaches `wz-mir`.
pub const COVERAGE_UNSUPPORTED_MSG: &str = "wz-mir: `-C instrument-coverage` is not implemented by the whizzler_v2 \
     codegen backend (no `__llvm_covmap`/`__llvm_covfun` emission yet); refusing to \
     produce uninstrumented code. Rebuild without `-C instrument-coverage`.";

impl<'a, 'tcx> CoverageInfoBuilderMethods<'tcx> for WzBuilder<'a, 'tcx> {
    fn add_coverage(&mut self, _instance: Instance<'tcx>, _kind: &CoverageKind) {
        // `WzCodegenBackend::init` already rejects coverage sessions; this is the
        // belt-and-braces guard for embedders that bypass `init`.
        self.cx.tcx.dcx().fatal(COVERAGE_UNSUPPORTED_MSG)
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use rustc_span::source_map::{FilePathMapping, SourceMap};
    use rustc_span::{FileName, RemapPathScopeComponents, create_default_session_globals_then};

    use super::DebugUnitInfo;

    #[test]
    fn intern_source_file_uses_debuginfo_remap_and_caches_by_stable_id() {
        create_default_session_globals_then(|| {
            let mapping = FilePathMapping::new(
                vec![(
                    PathBuf::from("/workspace/seed"),
                    PathBuf::from("/whizzler-workspace"),
                )],
                RemapPathScopeComponents::DEBUGINFO,
            );
            let sm = SourceMap::new(mapping);
            let sf = sm.new_source_file(
                FileName::Real(sm.path_mapping().to_real_filename(
                    sm.working_dir(),
                    PathBuf::from("/workspace/seed/src/lib.rs"),
                )),
                "pub fn f() {}\n".to_owned(),
            );
            assert_eq!(
                sf.name.prefer_local_unconditionally().to_string(),
                "/workspace/seed/src/lib.rs",
            );

            let mut dbg = DebugUnitInfo::default();
            let id1 = dbg.intern_source_file(&sf);
            let id2 = dbg.intern_source_file(&sf);
            assert_eq!(id1, id2);
            assert_eq!(dbg.files.len(), 1);
            assert_eq!(
                Path::new(&dbg.files[0].path),
                Path::new("/whizzler-workspace/src/lib.rs"),
            );
            assert!(dbg.files[0].path.starts_with("/whizzler-workspace"));
            assert!(!dbg.files[0].path.contains("/workspace/seed"));
            assert_eq!(dbg.source_file_cache.get(&sf.stable_id), Some(&id1));
        });
    }

    #[test]
    fn dense_inst_locs_preserves_exact_anchors_and_unanchored_gaps() {
        use super::{DebugSourceLoc, WzDebugLoc};
        use crate::repr::WzDebugScope;
        use wz_ir::{FuncId, InstId};

        let mut dbg = DebugUnitInfo::default();
        let f0 = dbg.intern_file("src/lib.rs");
        let loc_a = dbg.add_loc(DebugSourceLoc {
            file_id: f0,
            line: 10,
            col: 1,
            scope: WzDebugScope::default(),
            inlined_at: None,
            discriminator: 0,
        });
        let loc_b = dbg.add_loc(DebugSourceLoc {
            file_id: f0,
            line: 20,
            col: 2,
            scope: WzDebugScope::default(),
            inlined_at: None,
            discriminator: 0,
        });
        let fn0 = FuncId::from_usize(0);
        let fn1 = FuncId::from_usize(1);

        // Record inst 0 and inst 3 with an unanchored gap at insts 1..3 (e.g. hoisted const /
        // LifetimeStart / clear_dbg_loc) and an overwrite on inst 3.
        dbg.record_inst_loc_indexed(fn0, InstId::from_usize(0), loc_a);
        dbg.record_inst_loc_indexed(fn0, InstId::from_usize(3), loc_a);
        dbg.record_inst_loc_indexed(fn0, InstId::from_usize(3), loc_b);

        let slice = dbg.inst_locs_for(fn0).expect("fn0 indexed");
        assert_eq!(slice.len(), 4);
        assert_eq!(slice[0], loc_a);
        assert_eq!(slice[1], WzDebugLoc::default());
        assert_eq!(slice[2], WzDebugLoc::default());
        assert_eq!(slice[3], loc_b);
        assert!(dbg.inst_locs_for(fn1).is_none());

        let table = dbg.line_table_for(fn0);
        assert_eq!(table.len(), 2);
        assert_eq!((table[0].0, table[0].1.line), (InstId::from_usize(0), 10));
        assert_eq!((table[1].0, table[1].1.line), (InstId::from_usize(3), 20));
        assert!(dbg.line_table_for(fn1).is_empty());
    }
}
