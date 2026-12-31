//! Pure, toolchain-independent module representation (`CoreModule`) and debuginfo
//! side tables (`CoreDebugUnitInfo`) with compact binary wire encoding for crossing
//! the `libwhizzler_core` C ABI boundary at minimal cost.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, DataId, FuncId, InstId, Linkage, Module as IrModule, SlotId, ValueId, Visibility,
    decode_module,
};
use wz_ir::codec::encode_module_into;

/// Debug scope handle.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct WzDebugScope(pub u32);

/// Debug source location handle.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct WzDebugLoc(pub u32);

/// Debug variable handle.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct WzDebugVar(pub u32);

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
    pub type_name: String,
    pub type_size: u64,
    pub type_align: u64,
    pub scope: WzDebugScope,
    pub is_arg: bool,
    pub arg_index: u32,
    pub file_id: u32,
    pub line: u32,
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
    Slot(SlotId),
    Address(ValueId),
    Value(ValueId),
    Const(u32),
    Unavailable,
}

/// One debug-variable binding event recorded while lowering a function body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DebugVarBinding {
    pub var: WzDebugVar,
    pub func: FuncId,
    pub loc: WzDebugLoc,
    pub block: BlockId,
    pub after_inst: Option<InstId>,
    pub location: DebugVarLocation,
    pub is_address: bool,
    pub direct_offset: u64,
    pub indirect_offsets: Vec<u64>,
    pub fragment: Option<(u64, u64)>,
}

/// Coverage counter instrumentation record.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CoverageCounterEntry {
    pub func_name: String,
    pub counter_id: u32,
}

/// Toolchain-independent debuginfo side table carried inside [`CoreModule`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CoreDebugUnitInfo {
    pub files: Vec<DebugFileRecord>,
    pub scopes: Vec<DebugScopeRecord>,
    pub locs: Vec<DebugSourceLoc>,
    pub vars: Vec<DebugVarRecord>,
    pub vtable_debug_names: Vec<String>,
    pub inst_locs: Vec<DebugInstLoc>,
    pub inst_locs_by_func: Vec<Vec<WzDebugLoc>>,
    pub line_tables_only: bool,
    pub var_bindings: Vec<DebugVarBinding>,
    pub ir_anchors_invalidated: bool,
}

impl CoreDebugUnitInfo {
    pub fn is_empty(&self) -> bool {
        self.inst_locs.is_empty()
            && self.inst_locs_by_func.is_empty()
            && self.vars.is_empty()
            && self.var_bindings.is_empty()
            && self.files.is_empty()
            && self.scopes.is_empty()
            && self.locs.is_empty()
    }

    pub fn loc(&self, loc: WzDebugLoc) -> Option<&DebugSourceLoc> {
        self.locs.get(loc.0.checked_sub(1)? as usize)
    }

    pub fn var(&self, var: WzDebugVar) -> Option<&DebugVarRecord> {
        self.vars.get(var.0.checked_sub(1)? as usize)
    }

    #[inline]
    pub fn inst_locs_for(&self, func: FuncId) -> Option<&[WzDebugLoc]> {
        self.inst_locs_by_func
            .get(func.index())
            .filter(|v| !v.is_empty())
            .map(Vec::as_slice)
    }

    #[inline]
    pub fn inst_locs_by_func(&self) -> &[Vec<WzDebugLoc>] {
        &self.inst_locs_by_func
    }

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
}

/// Pure, toolchain-independent per-CGU module handed to `wz-core` optimizer/LTO/emitters.
#[derive(Clone, Debug)]
pub struct CoreModule {
    pub name: String,
    pub ir: IrModule,
    pub debug: CoreDebugUnitInfo,
    pub coverage_counters: Vec<CoverageCounterEntry>,
    pub extern_data: FxHashSet<DataId>,
    pub data_link_sections: FxHashMap<DataId, String>,
    pub fn_link_sections: FxHashMap<FuncId, String>,
    pub fn_aligns: FxHashMap<FuncId, u32>,
    pub data_aliases: Vec<(DataId, DataId, Linkage, Visibility)>,
    pub used_symbols: Vec<String>,
    pub dllimport_funcs: FxHashSet<FuncId>,
    pub dllimport_data: FxHashSet<DataId>,
    pub dllexport_funcs: FxHashSet<FuncId>,
    pub dllexport_data: FxHashSet<DataId>,
    /// Zero-byte ICF `FuncAlias` symbol names that retain COFF `/EXPORT:` directives.
    pub dllexport_func_aliases: FxHashSet<String>,
    pub pre_lto_only: bool,
    /// `true` when this module represents a deferred lazy-stub rlib or local module.
    pub is_deferred_lazy: bool,
}

impl CoreModule {
    pub fn from_ir(name: String, ir: IrModule) -> Self {
        Self {
            name,
            ir,
            debug: CoreDebugUnitInfo::default(),
            coverage_counters: Vec::new(),
            extern_data: FxHashSet::default(),
            data_link_sections: FxHashMap::default(),
            fn_link_sections: FxHashMap::default(),
            fn_aligns: FxHashMap::default(),
            data_aliases: Vec::new(),
            used_symbols: Vec::new(),
            dllimport_funcs: FxHashSet::default(),
            dllimport_data: FxHashSet::default(),
            dllexport_funcs: FxHashSet::default(),
            dllexport_data: FxHashSet::default(),
            dllexport_func_aliases: FxHashSet::default(),
            pre_lto_only: false,
            is_deferred_lazy: false,
        }
    }
}

// ---------------------------------------------------------------------------
// Compact binary wire format (`WZCM` v1/v2) for zero-overhead FFI crossing
// ---------------------------------------------------------------------------

const WZCM_MAGIC: [u8; 4] = *b"WZCM";
const WZCM_VERSION: u16 = 1;
const WZCM_VERSION_V2: u16 = 2;
const WZCM_FLAG_PRE_LTO_ONLY: u16 = 1 << 0;
const WZCM_FLAG_DEFERRED_LAZY: u16 = 1 << 1;
const WZCM_FLAG_HAS_DEBUG: u16 = 1 << 2;
const WZCM_FLAG_HAS_DLL_STORAGE: u16 = 1 << 3;
const WZCM_FLAG_HAS_DLLEXPORT_ALIASES: u16 = 1 << 4;

fn put_u8(out: &mut Vec<u8>, v: u8) {
    out.push(v);
}

fn put_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    put_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

fn put_sorted_raw_ids(out: &mut Vec<u8>, mut ids: Vec<u32>) {
    ids.sort_unstable();
    put_u32(out, ids.len() as u32);
    for raw in ids {
        put_u32(out, raw);
    }
}

fn linkage_to_u8(l: Linkage) -> u8 {
    match l {
        Linkage::External => 0,
        Linkage::Internal => 1,
        Linkage::AvailableExternally => 2,
        Linkage::LinkOnceAny => 3,
        Linkage::LinkOnceOdr => 4,
        Linkage::WeakAny => 5,
        Linkage::WeakOdr => 6,
        Linkage::Private => 7,
        Linkage::Common => 8,
    }
}

fn u8_to_linkage(b: u8) -> Result<Linkage, String> {
    match b {
        0 => Ok(Linkage::External),
        1 => Ok(Linkage::Internal),
        2 => Ok(Linkage::AvailableExternally),
        3 => Ok(Linkage::LinkOnceAny),
        4 => Ok(Linkage::LinkOnceOdr),
        5 => Ok(Linkage::WeakAny),
        6 => Ok(Linkage::WeakOdr),
        7 => Ok(Linkage::Private),
        8 => Ok(Linkage::Common),
        _ => Err(format!("invalid WZCM linkage tag {b}")),
    }
}

fn visibility_to_u8(v: Visibility) -> u8 {
    match v {
        Visibility::Default => 0,
        Visibility::Hidden => 1,
        Visibility::Protected => 2,
    }
}

fn u8_to_visibility(b: u8) -> Result<Visibility, String> {
    match b {
        0 => Ok(Visibility::Default),
        1 => Ok(Visibility::Hidden),
        2 => Ok(Visibility::Protected),
        _ => Err(format!("invalid WZCM visibility tag {b}")),
    }
}

/// Encodes a [`CoreModule`] into compact binary `WZCM` bytes (backward-compatible v1 header
/// with optional trailing DLL storage-class section gated by `flags & (1 << 3)`).
pub fn encode_core_module(m: &CoreModule) -> Result<Vec<u8>, String> {
    encode_core_module_with_opts(m, false)
}

/// Enable compact debug records only for a peer that negotiated them.
pub fn encode_core_module_with_opts(m: &CoreModule, compact_debug: bool) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(wire_capacity(&m.ir, Some(&m.debug)));
    out.extend_from_slice(&WZCM_MAGIC);
    put_u16(&mut out, WZCM_VERSION);
    let mut flags = 0u16;
    if m.pre_lto_only {
        flags |= WZCM_FLAG_PRE_LTO_ONLY;
    }
    if m.is_deferred_lazy {
        flags |= WZCM_FLAG_DEFERRED_LAZY;
    }
    if !m.debug.is_empty() {
        flags |= WZCM_FLAG_HAS_DEBUG;
    }
    let has_dll_storage = !m.dllimport_funcs.is_empty()
        || !m.dllimport_data.is_empty()
        || !m.dllexport_funcs.is_empty()
        || !m.dllexport_data.is_empty();
    if has_dll_storage {
        flags |= WZCM_FLAG_HAS_DLL_STORAGE;
    }
    if !m.dllexport_func_aliases.is_empty() {
        flags |= WZCM_FLAG_HAS_DLLEXPORT_ALIASES;
    }
    put_u16(&mut out, flags);
    put_str(&mut out, &m.name);

    // 1. WZIR v2 payload prefixed by u32 length.
    let len_pos = out.len();
    put_u32(&mut out, 0);
    let ir_start = out.len();
    encode_module_into(&m.ir, &mut out);
    let ir_len = u32::try_from(out.len() - ir_start).map_err(|_| "WZIR payload exceeds 4 GiB")?;
    out[len_pos..len_pos + 4].copy_from_slice(&ir_len.to_le_bytes());

    // 2. Side tables.
    put_u32(&mut out, m.extern_data.len() as u32);
    for &id in &m.extern_data {
        put_u32(&mut out, id.raw());
    }
    put_u32(&mut out, m.data_link_sections.len() as u32);
    for (&id, sec) in &m.data_link_sections {
        put_u32(&mut out, id.raw());
        put_str(&mut out, sec);
    }
    put_u32(&mut out, m.fn_link_sections.len() as u32);
    for (&id, sec) in &m.fn_link_sections {
        put_u32(&mut out, id.raw());
        put_str(&mut out, sec);
    }
    put_u32(&mut out, m.fn_aligns.len() as u32);
    for (&id, &align) in &m.fn_aligns {
        put_u32(&mut out, id.raw());
        put_u32(&mut out, align);
    }
    put_u32(&mut out, m.data_aliases.len() as u32);
    for &(alias, target, linkage, vis) in &m.data_aliases {
        put_u32(&mut out, alias.raw());
        put_u32(&mut out, target.raw());
        put_u8(&mut out, linkage_to_u8(linkage));
        put_u8(&mut out, visibility_to_u8(vis));
    }
    put_u32(&mut out, m.used_symbols.len() as u32);
    for sym in &m.used_symbols {
        put_str(&mut out, sym);
    }

    // 3. Optional debug side table (omitted completely when empty).
    if (flags & WZCM_FLAG_HAS_DEBUG) != 0 {
        encode_debug_unit_info(&m.debug, &mut out, compact_debug);
    }

    // 4. Optional DLL import/export storage-class side table (omitted when all sets are empty).
    if (flags & WZCM_FLAG_HAS_DLL_STORAGE) != 0 {
        put_sorted_raw_ids(
            &mut out,
            m.dllimport_funcs.iter().map(|id| id.raw()).collect(),
        );
        put_sorted_raw_ids(
            &mut out,
            m.dllimport_data.iter().map(|id| id.raw()).collect(),
        );
        put_sorted_raw_ids(
            &mut out,
            m.dllexport_funcs.iter().map(|id| id.raw()).collect(),
        );
        put_sorted_raw_ids(
            &mut out,
            m.dllexport_data.iter().map(|id| id.raw()).collect(),
        );
    }
    if (flags & WZCM_FLAG_HAS_DLLEXPORT_ALIASES) != 0 {
        let mut names: Vec<&str> = m.dllexport_func_aliases.iter().map(String::as_str).collect();
        names.sort_unstable();
        put_u32(&mut out, names.len() as u32);
        for name in names {
            put_str(&mut out, name);
        }
    }
    Ok(out)
}

const DFLAG_COMPACT_LOCS: u8 = 1 << 2;
const DFLAG_RLE_INST_LOCS_BY_FUNC: u8 = 1 << 3;
const DFLAG_OMIT_FLAT_INST_LOCS: u8 = 1 << 4;

fn wire_capacity(ir: &IrModule, debug: Option<&CoreDebugUnitInfo>) -> usize {
    let data = ir.data_objects.iter().map(|d| d.bytes.len()).sum::<usize>();
    let code = ir.functions.iter().map(|f| 96 + 24 * f.insts.len()).sum::<usize>();
    let side = debug.map_or(0, |d| {
        24 * d.locs.len() + 12 * d.inst_locs.len()
            + d.inst_locs_by_func().iter().map(|v| 4 + v.len() * 4).sum::<usize>()
    });
    4096 + data + code + side
}

fn encode_debug_unit_info(dbg: &CoreDebugUnitInfo, out: &mut Vec<u8>, compact: bool) {
    let mut dflags = 0u8;
    if dbg.line_tables_only {
        dflags |= 1 << 0;
    }
    if dbg.ir_anchors_invalidated {
        dflags |= 1 << 1;
    }
    let by_func = dbg.inst_locs_by_func();
    if compact && !by_func.is_empty() {
        dflags |= DFLAG_RLE_INST_LOCS_BY_FUNC | DFLAG_OMIT_FLAT_INST_LOCS;
    }
    if compact && dbg.line_tables_only && dbg.locs.iter().all(|l| {
        l.col == 0 && l.scope.0 == 0 && l.inlined_at.is_none() && l.discriminator == 0
    }) {
        dflags |= DFLAG_COMPACT_LOCS;
    }
    put_u8(out, dflags);

    put_u32(out, dbg.files.len() as u32);
    for f in &dbg.files {
        put_u32(out, f.id);
        put_str(out, &f.path);
    }
    put_u32(out, dbg.scopes.len() as u32);
    for s in &dbg.scopes {
        put_u32(out, s.id.0);
        put_u32(out, s.parent.map_or(u32::MAX, |p| p.0));
        put_u32(out, s.func.map_or(u32::MAX, |f| f.raw()));
        put_str(out, &s.name);
        put_u32(out, s.file_id);
        put_u32(out, s.line);
    }
    put_u32(out, dbg.locs.len() as u32);
    for l in &dbg.locs {
        put_u32(out, l.file_id);
        put_u32(out, l.line);
        if dflags & DFLAG_COMPACT_LOCS != 0 {
            continue;
        }
        put_u32(out, l.col);
        put_u32(out, l.scope.0);
        put_u32(out, l.inlined_at.map_or(u32::MAX, |i| i.0));
        put_u32(out, l.discriminator);
    }
    put_u32(out, dbg.vars.len() as u32);
    for v in &dbg.vars {
        put_u32(out, v.id.0);
        put_str(out, &v.name);
        put_str(out, &v.type_name);
        put_u64(out, v.type_size);
        put_u64(out, v.type_align);
        put_u32(out, v.scope.0);
        put_u8(out, u8::from(v.is_arg));
        put_u32(out, v.arg_index);
        put_u32(out, v.file_id);
        put_u32(out, v.line);
        put_u32(out, v.slot.map_or(u32::MAX, |s| s.raw()));
    }
    put_u32(out, dbg.vtable_debug_names.len() as u32);
    for name in &dbg.vtable_debug_names {
        put_str(out, name);
    }
    if dflags & DFLAG_OMIT_FLAT_INST_LOCS == 0 {
        put_u32(out, dbg.inst_locs.len() as u32);
        for il in &dbg.inst_locs {
            put_u32(out, il.func.raw());
            put_u32(out, il.inst.raw());
            put_u32(out, il.loc.0);
        }
    }
    put_u32(out, by_func.len() as u32);
    for row in by_func {
        if dflags & DFLAG_RLE_INST_LOCS_BY_FUNC == 0 {
            put_u32(out, row.len() as u32);
            for loc in row {
                put_u32(out, loc.0);
            }
        } else {
            let pos = out.len();
            put_u32(out, 0);
            for run in row.chunk_by(|a, b| a == b) {
                put_u32(out, run[0].0);
                put_u32(out, run.len() as u32);
            }
            let runs = ((out.len() - pos - 4) / 8) as u32;
            out[pos..pos + 4].copy_from_slice(&runs.to_le_bytes());
        }
    }
    put_u32(out, dbg.var_bindings.len() as u32);
    for b in &dbg.var_bindings {
        put_u32(out, b.var.0);
        put_u32(out, b.func.raw());
        put_u32(out, b.loc.0);
        put_u32(out, b.block.raw());
        put_u32(out, b.after_inst.map_or(u32::MAX, |i| i.raw()));
        match b.location {
            DebugVarLocation::Slot(s) => {
                put_u8(out, 0);
                put_u32(out, s.raw());
            }
            DebugVarLocation::Address(v) => {
                put_u8(out, 1);
                put_u32(out, v.raw());
            }
            DebugVarLocation::Value(v) => {
                put_u8(out, 2);
                put_u32(out, v.raw());
            }
            DebugVarLocation::Const(c) => {
                put_u8(out, 3);
                put_u32(out, c);
            }
            DebugVarLocation::Unavailable => {
                put_u8(out, 4);
                put_u32(out, 0);
            }
        }
        put_u8(out, u8::from(b.is_address));
        put_u64(out, b.direct_offset);
        put_u32(out, b.indirect_offsets.len() as u32);
        for &off in &b.indirect_offsets {
            put_u64(out, off);
        }
        match b.fragment {
            Some((s, e)) => {
                put_u8(out, 1);
                put_u64(out, s);
                put_u64(out, e);
            }
            None => put_u8(out, 0),
        }
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn count(&mut self, width: usize) -> Result<usize, String> {
        let n = self.u32()? as usize;
        if n > (self.buf.len() - self.pos) / width {
            return Err("truncated WZCM table".to_owned());
        }
        Ok(n)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "WZCM read offset overflow".to_owned())?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| "truncated WZCM payload".to_owned())?;
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn string(&mut self) -> Result<String, String> {
        let len = self.u32()? as usize;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|e| format!("invalid UTF-8 in WZCM: {e}"))
    }
}

/// Decodes a [`CoreModule`] from compact binary `WZCM` v1/v2 bytes.
pub fn decode_core_module(bytes: &[u8]) -> Result<CoreModule, String> {
    decode_core_module_with_raw_wzir(bytes).map(|(m, _)| m)
}

/// Decodes a [`CoreModule`] from compact binary `WZCM` v1 bytes and also returns the
/// borrowed raw `WZIR` v2 slice embedded inside `bytes` so callers assembling a `WZLT`
/// envelope can stream it directly without re-encoding `CoreModule::ir`.
pub fn decode_core_module_with_raw_wzir(bytes: &[u8]) -> Result<(CoreModule, &[u8]), String> {
    decode_wire(bytes, None)
}

/// For direct in-process emission only. Rebuild the CFG for optimization and LTO.
pub fn decode_core_module_with_raw_wzir_trusted(
    bytes: &[u8],
    recompute_cfg: bool,
) -> Result<(CoreModule, &[u8]), String> {
    decode_wire(bytes, Some(recompute_cfg))
}

fn decode_wire(bytes: &[u8], trusted: Option<bool>) -> Result<(CoreModule, &[u8]), String> {
    let mut r = Reader::new(bytes);
    let magic = r.take(4)?;
    if magic != WZCM_MAGIC {
        return Err("invalid WZCM magic".to_owned());
    }
    let version = r.u16()?;
    if version != WZCM_VERSION && version != WZCM_VERSION_V2 {
        return Err(format!("unsupported WZCM version {version}"));
    }
    let flags = r.u16()?;
    let name = r.string()?;
    let ir_len = r.u32()? as usize;
    let ir_bytes = r.take(ir_len)?;
    let ir = match trusted {
        Some(cfg) => wz_ir::codec::decode_module_inproc_trusted(ir_bytes, cfg),
        None => decode_module(ir_bytes),
    }
    .map_err(|e| format!("WZIR decode failed: {e}"))?;

    let n_ext = r.count(4)?;
    let mut extern_data = FxHashSet::with_capacity_and_hasher(n_ext, Default::default());
    for _ in 0..n_ext {
        extern_data.insert(DataId::new(r.u32()?));
    }
    let n_dsec = r.count(8)?;
    let mut data_link_sections = FxHashMap::with_capacity_and_hasher(n_dsec, Default::default());
    for _ in 0..n_dsec {
        let id = DataId::new(r.u32()?);
        let sec = r.string()?;
        data_link_sections.insert(id, sec);
    }
    let n_fsec = r.count(8)?;
    let mut fn_link_sections = FxHashMap::with_capacity_and_hasher(n_fsec, Default::default());
    for _ in 0..n_fsec {
        let id = FuncId::new(r.u32()?);
        let sec = r.string()?;
        fn_link_sections.insert(id, sec);
    }
    let n_align = r.count(8)?;
    let mut fn_aligns = FxHashMap::with_capacity_and_hasher(n_align, Default::default());
    for _ in 0..n_align {
        let id = FuncId::new(r.u32()?);
        let align = r.u32()?;
        fn_aligns.insert(id, align);
    }
    let n_alias = r.count(10)?;
    let mut data_aliases = Vec::with_capacity(n_alias);
    for _ in 0..n_alias {
        let a = DataId::new(r.u32()?);
        let t = DataId::new(r.u32()?);
        let l = u8_to_linkage(r.u8()?)?;
        let v = u8_to_visibility(r.u8()?)?;
        data_aliases.push((a, t, l, v));
    }
    let n_used = r.count(4)?;
    let mut used_symbols = Vec::with_capacity(n_used);
    for _ in 0..n_used {
        used_symbols.push(r.string()?);
    }

    let debug = if (flags & WZCM_FLAG_HAS_DEBUG) != 0 {
        decode_debug_unit_info(&mut r, ir_len)?
    } else {
        CoreDebugUnitInfo::default()
    };

    let (dllimport_funcs, dllimport_data, dllexport_funcs, dllexport_data) =
        if (flags & WZCM_FLAG_HAS_DLL_STORAGE) != 0
            || (version >= WZCM_VERSION_V2 && r.pos < r.buf.len())
        {
            let read_func_set = |r: &mut Reader<'_>| -> Result<FxHashSet<FuncId>, String> {
                let n = r.u32()? as usize;
                let cap = n.min((r.buf.len() - r.pos) / 4);
                let mut set = FxHashSet::with_capacity_and_hasher(cap, Default::default());
                for _ in 0..n {
                    set.insert(FuncId::new(r.u32()?));
                }
                Ok(set)
            };
            let read_data_set = |r: &mut Reader<'_>| -> Result<FxHashSet<DataId>, String> {
                let n = r.u32()? as usize;
                let cap = n.min((r.buf.len() - r.pos) / 4);
                let mut set = FxHashSet::with_capacity_and_hasher(cap, Default::default());
                for _ in 0..n {
                    set.insert(DataId::new(r.u32()?));
                }
                Ok(set)
            };
            (
                read_func_set(&mut r)?,
                read_data_set(&mut r)?,
                read_func_set(&mut r)?,
                read_data_set(&mut r)?,
            )
        } else {
            (
                FxHashSet::default(),
                FxHashSet::default(),
                FxHashSet::default(),
                FxHashSet::default(),
            )
        };

    let dllexport_func_aliases = if (flags & WZCM_FLAG_HAS_DLLEXPORT_ALIASES) != 0 {
        let n = r.u32()? as usize;
        let cap = n.min((r.buf.len() - r.pos) / 4);
        let mut set = FxHashSet::with_capacity_and_hasher(cap, Default::default());
        for _ in 0..n {
            set.insert(r.string()?);
        }
        set
    } else {
        FxHashSet::default()
    };

    Ok((
        CoreModule {
            name,
            ir,
            debug,
            coverage_counters: Vec::new(),
            extern_data,
            data_link_sections,
            fn_link_sections,
            fn_aligns,
            data_aliases,
            used_symbols,
            dllimport_funcs,
            dllimport_data,
            dllexport_funcs,
            dllexport_data,
            dllexport_func_aliases,
            pre_lto_only: (flags & WZCM_FLAG_PRE_LTO_ONLY) != 0,
            is_deferred_lazy: (flags & WZCM_FLAG_DEFERRED_LAZY) != 0,
        },
        ir_bytes,
    ))
}

fn decode_debug_unit_info(r: &mut Reader<'_>, ir_len: usize) -> Result<CoreDebugUnitInfo, String> {
    let dflags = r.u8()?;
    let n_files = r.count(8)?;
    let mut files = Vec::with_capacity(n_files);
    for _ in 0..n_files {
        files.push(DebugFileRecord {
            id: r.u32()?,
            path: r.string()?,
        });
    }
    let n_scopes = r.count(24)?;
    let mut scopes = Vec::with_capacity(n_scopes);
    for _ in 0..n_scopes {
        let id = WzDebugScope(r.u32()?);
        let parent_raw = r.u32()?;
        let func_raw = r.u32()?;
        scopes.push(DebugScopeRecord {
            id,
            parent: (parent_raw != u32::MAX).then_some(WzDebugScope(parent_raw)),
            func: (func_raw != u32::MAX).then_some(FuncId::new(func_raw)),
            name: r.string()?,
            file_id: r.u32()?,
            line: r.u32()?,
        });
    }
    let n_locs = r.count(8)?;
    let mut locs = Vec::with_capacity(n_locs);
    for _ in 0..n_locs {
        let file_id = r.u32()?;
        let line = r.u32()?;
        let (col, scope, inl_raw, discriminator) = if dflags & DFLAG_COMPACT_LOCS != 0 {
            (0, WzDebugScope(0), u32::MAX, 0)
        } else {
            (r.u32()?, WzDebugScope(r.u32()?), r.u32()?, r.u32()?)
        };
        locs.push(DebugSourceLoc {
            file_id,
            line,
            col,
            scope,
            inlined_at: (inl_raw != u32::MAX).then_some(WzDebugLoc(inl_raw)),
            discriminator,
        });
    }
    let n_vars = r.count(49)?;
    let mut vars = Vec::with_capacity(n_vars);
    for _ in 0..n_vars {
        let id = WzDebugVar(r.u32()?);
        let name = r.string()?;
        let type_name = r.string()?;
        let type_size = r.u64()?;
        let type_align = r.u64()?;
        let scope = WzDebugScope(r.u32()?);
        let is_arg = r.u8()? != 0;
        let arg_index = r.u32()?;
        let file_id = r.u32()?;
        let line = r.u32()?;
        let slot_raw = r.u32()?;
        vars.push(DebugVarRecord {
            id,
            name,
            type_name,
            type_size,
            type_align,
            scope,
            is_arg,
            arg_index,
            file_id,
            line,
            slot: (slot_raw != u32::MAX).then_some(SlotId::new(slot_raw)),
        });
    }
    let n_vt = r.count(4)?;
    let mut vtable_debug_names = Vec::with_capacity(n_vt);
    for _ in 0..n_vt {
        vtable_debug_names.push(r.string()?);
    }
    let n_il = if dflags & DFLAG_OMIT_FLAT_INST_LOCS == 0 { r.count(12)? } else { 0 };
    let mut inst_locs = Vec::with_capacity(n_il);
    for _ in 0..n_il {
        inst_locs.push(DebugInstLoc {
            func: FuncId::new(r.u32()?),
            inst: InstId::new(r.u32()?),
            loc: WzDebugLoc(r.u32()?),
        });
    }
    let n_ilbf = r.count(4)?;
    let rle = dflags & DFLAG_RLE_INST_LOCS_BY_FUNC != 0;
    // Each indexed instruction has a WZIR record. Bound expansion across all rows.
    let mut budget = ir_len;
    let mut inst_locs_by_func = Vec::with_capacity(n_ilbf);
    for _ in 0..n_ilbf {
        let n = r.count(if rle { 8 } else { 4 })?;
        let mut row = Vec::with_capacity(n);
        for _ in 0..n {
            let loc = WzDebugLoc(r.u32()?);
            if rle {
                let len = r.u32()? as usize;
                if len == 0 || len > budget {
                    return Err("invalid WZCM location run".to_owned());
                }
                budget -= len;
                row.resize(row.len() + len, loc);
            } else {
                row.push(loc);
            }
        }
        inst_locs_by_func.push(row);
    }
    let n_vb = r.count(39)?;
    let mut var_bindings = Vec::with_capacity(n_vb);
    for _ in 0..n_vb {
        let var = WzDebugVar(r.u32()?);
        let func = FuncId::new(r.u32()?);
        let loc = WzDebugLoc(r.u32()?);
        let block = BlockId::new(r.u32()?);
        let after_raw = r.u32()?;
        let tag = r.u8()?;
        let val = r.u32()?;
        let location = match tag {
            0 => DebugVarLocation::Slot(SlotId::new(val)),
            1 => DebugVarLocation::Address(ValueId::new(val)),
            2 => DebugVarLocation::Value(ValueId::new(val)),
            3 => DebugVarLocation::Const(val),
            4 => DebugVarLocation::Unavailable,
            _ => return Err(format!("invalid DebugVarLocation tag {tag}")),
        };
        let is_address = r.u8()? != 0;
        let direct_offset = r.u64()?;
        let n_ind = r.count(8)?;
        let mut indirect_offsets = Vec::with_capacity(n_ind);
        for _ in 0..n_ind {
            indirect_offsets.push(r.u64()?);
        }
        let has_frag = r.u8()? != 0;
        let fragment = if has_frag {
            Some((r.u64()?, r.u64()?))
        } else {
            None
        };
        var_bindings.push(DebugVarBinding {
            var,
            func,
            loc,
            block,
            after_inst: (after_raw != u32::MAX).then_some(InstId::new(after_raw)),
            location,
            is_address,
            direct_offset,
            indirect_offsets,
            fragment,
        });
    }
    Ok(CoreDebugUnitInfo {
        files,
        scopes,
        locs,
        vars,
        vtable_debug_names,
        inst_locs,
        inst_locs_by_func,
        line_tables_only: (dflags & (1 << 0)) != 0,
        var_bindings,
        ir_anchors_invalidated: (dflags & (1 << 1)) != 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{CallingConv, DataSection, ModuleBuilder, Signature, TypeId};
    use wz_target::TargetSpec;

    #[test]
    fn compact_debug_roundtrip_and_legacy_layout() {
        let mut dbg = CoreDebugUnitInfo { line_tables_only: true, ..Default::default() };
        dbg.locs.push(DebugSourceLoc {
            file_id: 2,
            line: 7,
            col: 0,
            scope: WzDebugScope(0),
            inlined_at: None,
            discriminator: 0,
        });
        dbg.inst_locs_by_func.push(vec![WzDebugLoc(1), WzDebugLoc(1), WzDebugLoc(0), WzDebugLoc(1)]);
        let mut compact = Vec::new();
        let mut legacy = Vec::new();
        encode_debug_unit_info(&dbg, &mut compact, true);
        encode_debug_unit_info(&dbg, &mut legacy, false);
        assert_eq!(legacy[0], 1);
        assert_eq!(compact[0], 0b11101);
        let old = decode_debug_unit_info(&mut Reader::new(&legacy), 128).unwrap();
        let new = decode_debug_unit_info(&mut Reader::new(&compact), 128).unwrap();
        assert_eq!(new, old);
        assert_eq!(new, dbg);
        // Last run length precedes the empty bindings table.
        let end = compact.len() - 4;
        assert!(decode_debug_unit_info(&mut Reader::new(&compact[..end - 1]), 128).is_err());
        compact[end - 4..end].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode_debug_unit_info(&mut Reader::new(&compact), 128).is_err());

        dbg.locs[0].discriminator = 9;
        compact.clear();
        encode_debug_unit_info(&dbg, &mut compact, true);
        assert_eq!(compact[0] & DFLAG_COMPACT_LOCS, 0);
        assert_eq!(decode_debug_unit_info(&mut Reader::new(&compact), 128).unwrap(), dbg);
    }

    #[test]
    fn wzcm_roundtrip_dll_storage_sets_and_v1_v2_compatibility() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let imp_fn = mb.declare_extern(
            "imp_fn",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
        );
        let exp_fn = mb.declare_function(
            "exp_fn",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(exp_fn);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let x = fb.param(0);
            fb.ret(&[x]);
            fb.finish();
        }
        let imp_data = mb.add_data("imp_data", 8, DataSection::Data, Vec::new());
        let exp_data = mb.add_data("exp_data", 8, DataSection::Data, 42u64.to_le_bytes().to_vec());
        let ir = mb.finish();

        // Empty DLL sets keep flag bit 3 clear and decode to empty sets.
        let base = CoreModule::from_ir("empty_dll".to_owned(), ir.clone());
        let base_bytes = encode_core_module(&base).expect("encode empty");
        assert_eq!(u16::from_le_bytes([base_bytes[4], base_bytes[5]]), 1);
        assert_eq!(
            u16::from_le_bytes([base_bytes[6], base_bytes[7]]) & WZCM_FLAG_HAS_DLL_STORAGE,
            0
        );
        let decoded_base = decode_core_module(&base_bytes).expect("decode empty");
        assert!(decoded_base.dllimport_funcs.is_empty());
        assert!(decoded_base.dllimport_data.is_empty());
        assert!(decoded_base.dllexport_funcs.is_empty());
        assert!(decoded_base.dllexport_data.is_empty());

        // Populated DLL sets round-trip cleanly and deterministically.
        let mut full = CoreModule::from_ir("with_dll".to_owned(), ir);
        full.extern_data.insert(imp_data);
        full.dllimport_funcs.insert(imp_fn);
        full.dllimport_data.insert(imp_data);
        full.dllexport_funcs.insert(exp_fn);
        full.dllexport_data.insert(exp_data);

        let full_bytes = encode_core_module(&full).expect("encode full");
        let flags = u16::from_le_bytes([full_bytes[6], full_bytes[7]]);
        assert_ne!(flags & WZCM_FLAG_HAS_DLL_STORAGE, 0);
        let decoded = decode_core_module(&full_bytes).expect("decode full");
        assert_eq!(decoded.dllimport_funcs, full.dllimport_funcs);
        assert_eq!(decoded.dllimport_data, full.dllimport_data);
        assert_eq!(decoded.dllexport_funcs, full.dllexport_funcs);
        assert_eq!(decoded.dllexport_data, full.dllexport_data);

        // WZCM v2 header is also accepted cleanly (both with and without flag bit 3).
        let mut v2_bytes = full_bytes.clone();
        v2_bytes[4..6].copy_from_slice(&2u16.to_le_bytes());
        let decoded_v2 = decode_core_module(&v2_bytes).expect("decode v2");
        assert_eq!(decoded_v2.dllimport_funcs, full.dllimport_funcs);
        assert_eq!(decoded_v2.dllexport_data, full.dllexport_data);

        let mut v2_no_flag = v2_bytes;
        let cleared = flags & !WZCM_FLAG_HAS_DLL_STORAGE;
        v2_no_flag[6..8].copy_from_slice(&cleared.to_le_bytes());
        let decoded_v2_nf = decode_core_module(&v2_no_flag).expect("decode v2 trailing");
        assert_eq!(decoded_v2_nf.dllimport_data, full.dllimport_data);
        assert_eq!(decoded_v2_nf.dllexport_funcs, full.dllexport_funcs);
    }
}
