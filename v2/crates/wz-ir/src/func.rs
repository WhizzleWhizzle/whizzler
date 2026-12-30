//! Flat value-graph arenas for [`Function`], [`Block`], [`StackSlot`],
//! [`Region`], and [`FunctionMeta`].

use core::fmt;

use wz_target::{CallingConv, CpuFeatures, OptLevel};

use crate::ids::{BlockId, FuncId, InstId, RegionId, SlotId, ValueId};
use crate::inst::{
    AsmData, CallData, ConstData, EhAux, Inst, InstFlags, InstLink, Opcode, ShuffleMask, Signature,
    SwitchData, ValueFlags, ValueMeta,
};
use crate::sve::SveData;
use crate::types::TypeId;

/// Symbol linkage for functions and static data objects.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum Linkage {
    /// Externally visible strong definition or declaration.
    #[default]
    External = 0,
    /// Module-internal symbol (not exported to the linker).
    Internal = 1,
    /// Private local symbol omitted from the symbol table when possible.
    Private = 2,
    /// Weak symbol (non-ODR).
    WeakAny = 3,
    /// Weak ODR symbol (coalesced across translation units).
    WeakOdr = 4,
    /// LinkOnce symbol (may be discarded if unused).
    LinkOnceAny = 5,
    /// LinkOnce ODR symbol.
    LinkOnceOdr = 6,
    /// Tentative common symbol.
    Common = 7,
    /// Imported body available for inlining but defined elsewhere (ThinLTO).
    AvailableExternally = 8,
}

impl Linkage {
    /// Decodes a `Linkage` from its `u8` wire tag.
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::External),
            1 => Some(Self::Internal),
            2 => Some(Self::Private),
            3 => Some(Self::WeakAny),
            4 => Some(Self::WeakOdr),
            5 => Some(Self::LinkOnceAny),
            6 => Some(Self::LinkOnceOdr),
            7 => Some(Self::Common),
            8 => Some(Self::AvailableExternally),
            _ => None,
        }
    }

    /// Returns the canonical lowercase textual name.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::External => "external",
            Self::Internal => "internal",
            Self::Private => "private",
            Self::WeakAny => "weak_any",
            Self::WeakOdr => "weak_odr",
            Self::LinkOnceAny => "linkonce_any",
            Self::LinkOnceOdr => "linkonce_odr",
            Self::Common => "common",
            Self::AvailableExternally => "available_externally",
        }
    }

    /// Parses a `Linkage` from its textual name.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "external" => Some(Self::External),
            "internal" => Some(Self::Internal),
            "private" => Some(Self::Private),
            "weak_any" => Some(Self::WeakAny),
            "weak_odr" => Some(Self::WeakOdr),
            "linkonce_any" => Some(Self::LinkOnceAny),
            "linkonce_odr" => Some(Self::LinkOnceOdr),
            "common" => Some(Self::Common),
            "available_externally" => Some(Self::AvailableExternally),
            _ => None,
        }
    }
}

impl fmt::Display for Linkage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Dynamic symbol visibility for functions and static data objects.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum Visibility {
    /// Default ELF/Mach-O/COFF symbol visibility.
    #[default]
    Default = 0,
    /// Hidden from dynamic symbol table outside the DSO.
    Hidden = 1,
    /// Protected visibility (non-interposable within DSO).
    Protected = 2,
}

impl Visibility {
    /// Decodes a `Visibility` from its `u8` wire tag.
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Default),
            1 => Some(Self::Hidden),
            2 => Some(Self::Protected),
            _ => None,
        }
    }

    /// Returns the canonical lowercase textual name.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Hidden => "hidden",
            Self::Protected => "protected",
        }
    }

    /// Parses a `Visibility` from its textual name.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "default" => Some(Self::Default),
            "hidden" => Some(Self::Hidden),
            "protected" => Some(Self::Protected),
            _ => None,
        }
    }
}

impl fmt::Display for Visibility {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Per-function optimization, ABI, target-feature, linkage, and EH metadata.
///
/// Uses the single authoritative [`wz_target::OptLevel`], [`wz_target::CallingConv`],
/// and [`wz_target::CpuFeatures`] definitions directly with zero duplicate enums.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FunctionMeta {
    /// Per-function optimization level.
    pub opt_level: OptLevel,
    /// Function ABI calling convention.
    pub calling_conv: CallingConv,
    /// Architecture-typed CPU features required/enabled for this function.
    pub target_features: CpuFeatures,
    /// Marks function as cold (emitted to unlikely/cold text section).
    pub cold: bool,
    /// `#[inline]` hint.
    pub inline_hint: bool,
    /// `#[inline(never)]` constraint.
    pub no_inline: bool,
    /// `#[inline(always)]` directive.
    pub always_inline: bool,
    /// Optional exception-handling personality function (`FuncId`).
    pub personality: Option<FuncId>,
    /// Symbol linkage.
    pub linkage: Linkage,
    /// Symbol visibility.
    pub visibility: Visibility,
    /// Whether this function's exact runtime address is observable (governs ICF alias vs thunk).
    pub address_significant: bool,
    /// Transient optimization hint preventing ICF from deleting/merging functions with
    /// side-table metadata (`#[used]`, `#[link_section]`, or explicit `#[align]`).
    pub pin_identity: bool,
}

impl FunctionMeta {
    /// Constructs default metadata for a function compiled with `target_features`.
    pub fn new(target_features: CpuFeatures) -> Self {
        Self {
            opt_level: OptLevel::Default,
            calling_conv: CallingConv::Rust,
            target_features,
            cold: false,
            inline_hint: false,
            no_inline: false,
            always_inline: false,
            personality: None,
            linkage: Linkage::External,
            visibility: Visibility::Default,
            address_significant: true,
            pin_identity: false,
        }
    }
}

/// Basic block arena entry within a [`Function`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Block {
    /// First instruction in the intrusive doubly-linked list, or [`InstId::INVALID`].
    pub first_inst: InstId,
    /// Last instruction in the intrusive doubly-linked list, or [`InstId::INVALID`].
    pub last_inst: InstId,
    /// Start index into `Function::cfg_edges` for cached CFG predecessors.
    pub pred_start: u32,
    /// Number of cached CFG predecessors.
    pub pred_len: u16,
    /// Number of cached CFG successors.
    pub succ_len: u16,
    /// Start index into `Function::cfg_edges` for cached CFG successors.
    pub succ_start: u32,
    /// Optional enclosing structural [`RegionId`] (`RegionId::INVALID` if top-level).
    pub region: RegionId,
    /// Whether this block is marked cold (unlikely / panic / unwind path).
    pub cold: bool,
}

impl Default for Block {
    #[inline]
    fn default() -> Self {
        Self {
            first_inst: InstId::INVALID,
            last_inst: InstId::INVALID,
            pred_start: 0,
            pred_len: 0,
            succ_len: 0,
            succ_start: 0,
            region: RegionId::INVALID,
            cold: false,
        }
    }
}

/// Stack allocation slot descriptor scaling cleanly past 8,192+ slots per function.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct StackSlot {
    /// Byte size of the slot (`0` permitted for zero-sized slots; minimum base bytes when `scalable`).
    pub size: u32,
    /// Non-zero power-of-two byte alignment.
    pub align: u32,
    /// True if [`Opcode::AddrOfSlot`] escapes beyond direct slot loads/stores.
    pub addr_taken: bool,
    /// Optional human-readable slot name for diagnostics and textual IR.
    pub name: Option<String>,
    /// True if this slot's runtime byte size scales with target `vscale` (AArch64 SVE).
    pub scalable: bool,
}

impl StackSlot {
    /// Constructs a fixed-size stack slot with the given byte size and power-of-two alignment.
    pub fn new(size: u32, align: u32) -> Self {
        Self {
            size,
            align,
            addr_taken: false,
            name: None,
            scalable: false,
        }
    }
}

/// Optional structural region kind layered cleanly over the CFG.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum RegionKind {
    /// Natural loop region with header, latch blocks, and 1-based nesting depth.
    Loop {
        /// Loop header block.
        header: BlockId,
        /// Latch blocks with backedges targeting `header`.
        latches: Vec<BlockId>,
        /// Nesting depth (`1` for outermost loops).
        depth: u16,
    },
    /// Cold / unlikely control-flow region.
    Cold,
    /// Structured exception-handling scope or MSVC SEH funclet.
    EhScope {
        /// Entry pad instruction (`LandingPad`, `CatchPad`, `CleanupPad`, or `CatchSwitch`).
        pad_inst: InstId,
        /// `true` for Windows MSVC SEH outlined funclets; `false` for Itanium EH scopes.
        is_funclet: bool,
    },
}

/// Optional region hierarchy entry stored in `Function::regions`.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct Region {
    /// Dense region handle (`RegionId(index)`).
    pub id: RegionId,
    /// Enclosing parent region, or [`RegionId::INVALID`] for top-level regions.
    pub parent: RegionId,
    /// Region classification and structural links.
    pub kind: RegionKind,
}

/// Inclusive unsigned integer value range `[lo, hi]` attached to an SSA integer value
/// (`06-wz-opt.md` §3.2 SCCP & §5.6B known-bits / disjoint-OR-to-add).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct ValueRange {
    /// Inclusive lower bound (masked to the value's scalar integer width).
    pub lo: u128,
    /// Inclusive upper bound (`lo <= hi <= (1 << width) - 1`).
    pub hi: u128,
}

impl ValueRange {
    /// Constructs an inclusive unsigned integer range `[lo, hi]`.
    #[inline]
    pub const fn new(lo: u128, hi: u128) -> Self {
        Self { lo, hi }
    }
}

/// Sparse scoped-`noalias` metadata populated when inlining callees with `NO_ALIAS`
/// pointer parameters (zero heap allocation when `Function::alias_scopes` is `None`).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct AliasScopeTable {
    /// Entry basic block for each scope bit `0..64` (`BlockId::INVALID` if invalidated).
    pub entries: Vec<BlockId>,
    /// Sorted `(InstId, scope_mask, noalias_mask)` entries for scoped memory instructions.
    pub insts: Vec<(InstId, u64, u64)>,
}

/// Flat-arena SSA function representation.
///
/// All instructions, values, blocks, operand words, stack slots, regions, and
/// auxiliary payloads reside in contiguous `Vec` arenas indexed by dense handles.
#[derive(Clone, Debug)]
pub struct Function {
    /// Module-assigned function handle.
    pub id: FuncId,
    /// Symbol name.
    pub name: String,
    /// Function ABI signature (`params`, `returns`, `calling_conv`, `variadic`).
    pub sig: Signature,
    /// Optimization, ABI, target-feature, linkage, and EH metadata.
    pub meta: FunctionMeta,
    /// SSA parameter [`ValueId`]s (indices `0..sig.params.len()`).
    pub params: Vec<ValueId>,
    /// Basic blocks (`bb0` is the function entry block).
    pub blocks: Vec<Block>,
    /// Fixed 16-byte instruction records.
    pub insts: Vec<Inst>,
    /// Parallel doubly-linked list nodes (`inst_links.len() == insts.len()`).
    pub inst_links: Vec<InstLink>,
    /// Fixed 8-byte SSA value metadata records.
    pub values: Vec<ValueMeta>,
    /// Flat contiguous `u32` operand word pool shared by all instructions.
    pub operand_pool: Vec<u32>,
    /// Cached flat CFG predecessor/successor adjacency lists.
    pub cfg_edges: Vec<BlockId>,
    /// Stack allocation slot table (scales to `>= 8,192` slots via `SlotId(u32)`).
    pub slots: Vec<StackSlot>,
    /// Optional layered loop / cold / EH region metadata table.
    pub regions: Vec<Region>,
    /// Side pool for 64/128-bit integer, float, and vector constants.
    pub aux_consts: Vec<ConstData>,
    /// Side pool for call/invoke/tail-call descriptors.
    pub aux_calls: Vec<CallData>,
    /// Side pool for multi-way switch case tables.
    pub aux_switches: Vec<SwitchData>,
    /// Side pool for Itanium `LandingPad` and MSVC SEH `CatchSwitch` metadata.
    pub aux_eh: Vec<EhAux>,
    /// Side pool for compile-time SIMD lane shuffle masks.
    pub aux_shuffles: Vec<ShuffleMask>,
    /// Side pool for inline assembly templates, operands, clobbers, and options.
    pub aux_asm: Vec<AsmData>,
    /// Side pool for AArch64 SVE operation descriptors ([`Opcode::SveOp`]).
    pub aux_sve: Vec<SveData>,
    /// Optional conditional branch weights `(block, true_weight, false_weight)` (`06-wz-opt.md` §3.9).
    pub branch_weights: Vec<(BlockId, u32, u32)>,
    /// Optional known unsigned integer value ranges `(value, ValueRange)` (`06-wz-opt.md` §3.2 / §5.6B).
    pub value_ranges: Vec<(ValueId, ValueRange)>,
    /// Optional parameter dereferenceability metadata `(param_idx, deref_bytes, deref_align)`.
    pub param_deref: Vec<(u32, u32, u32)>,
    /// Optional PGO function entry execution count (`None` = unprofiled, `Some(0)` = profiled-zero).
    pub pgo_entry_count: Option<u64>,
    /// Sorted/deduped PGO basic-block counts `(block, count)` (retains explicit `0` counts).
    pub pgo_block_counts: Vec<(BlockId, u64)>,
    /// Sorted/deduped PGO CFG edge counts `(src, dst, count)` (retains explicit `0` counts).
    pub pgo_edge_counts: Vec<(BlockId, BlockId, u64)>,
    /// Structural PGO CFG hash associated with the attached profile (`0` if unprofiled).
    pub pgo_cfg_hash: u64,
    /// Optional sorted/deduped per-block source line locations `(block, source_line)` for Auto-FDO.
    pub locs: Vec<(BlockId, u32)>,
    /// Optional sparse scoped-`noalias` table populated across inlining (`None` when unused).
    pub alias_scopes: Option<Box<AliasScopeTable>>,
}

impl Function {
    /// Creates an empty defined function with pre-allocated parameter SSA values.
    pub fn new(
        id: FuncId,
        name: impl Into<String>,
        mut sig: Signature,
        mut meta: FunctionMeta,
    ) -> Self {
        // A naked definition still has a source-level ABI (e.g. extern "C").
        // Both MIR paths mark its body in metadata. Preserve that override so
        // neither inlining nor frame lowering treats it as an ordinary function.
        if meta.calling_conv == CallingConv::Naked {
            sig.calling_conv = CallingConv::Naked;
        }
        meta.calling_conv = sig.calling_conv;
        let mut params = Vec::with_capacity(sig.params.len());
        let mut values = Vec::with_capacity(sig.params.len());
        for (idx, &ty) in sig.params.iter().enumerate() {
            let vid = ValueId::from_usize(idx);
            params.push(vid);
            values.push(ValueMeta {
                def: idx as u32,
                ty,
                flags: ValueFlags::IS_PARAM,
            });
        }
        Self {
            id,
            name: name.into(),
            sig,
            meta,
            params,
            blocks: Vec::new(),
            insts: Vec::new(),
            inst_links: Vec::new(),
            values,
            operand_pool: Vec::new(),
            cfg_edges: Vec::new(),
            slots: Vec::new(),
            regions: Vec::new(),
            aux_consts: Vec::new(),
            aux_calls: Vec::new(),
            aux_switches: Vec::new(),
            aux_eh: Vec::new(),
            aux_shuffles: Vec::new(),
            aux_asm: Vec::new(),
            aux_sve: Vec::new(),
            branch_weights: Vec::new(),
            value_ranges: Vec::new(),
            param_deref: Vec::new(),
            pgo_entry_count: None,
            pgo_block_counts: Vec::new(),
            pgo_edge_counts: Vec::new(),
            pgo_cfg_hash: 0,
            locs: Vec::new(),
            alias_scopes: None,
        }
    }

    /// Allocates a new empty basic block and returns its [`BlockId`].
    pub fn create_block(&mut self) -> BlockId {
        let id = BlockId::from_usize(self.blocks.len());
        self.blocks.push(Block::default());
        id
    }

    /// Allocates a new [`StackSlot`] and returns its [`SlotId`].
    pub fn create_slot(&mut self, slot: StackSlot) -> SlotId {
        let id = SlotId::from_usize(self.slots.len());
        self.slots.push(slot);
        id
    }

    /// Adds a structural [`Region`] and returns its [`RegionId`].
    pub fn create_region(&mut self, parent: RegionId, kind: RegionKind) -> RegionId {
        let id = RegionId::from_usize(self.regions.len());
        self.regions.push(Region { id, parent, kind });
        id
    }

    /// Allocates a fresh SSA [`ValueId`] bound to `def` with `ty` and `flags`.
    pub fn alloc_value(&mut self, def: u32, ty: TypeId, flags: ValueFlags) -> ValueId {
        let vid = ValueId::from_usize(self.values.len());
        self.values.push(ValueMeta { def, ty, flags });
        vid
    }

    /// Appends raw `u32` operand words into `operand_pool` and returns `(ops_start, ops_len)`.
    ///
    /// If `words.len() >= u16::MAX as usize`, stores the exact `u32` count at `ops_start`
    /// followed by `words`, and returns `ops_len = u16::MAX`.
    pub fn push_operands(&mut self, words: &[u32]) -> (u32, u16) {
        if words.is_empty() {
            return (0, 0);
        }
        let start = self.operand_pool.len() as u32;
        if words.len() < u16::MAX as usize {
            self.operand_pool.extend_from_slice(words);
            (start, words.len() as u16)
        } else {
            self.operand_pool.push(words.len() as u32);
            self.operand_pool.extend_from_slice(words);
            (start, u16::MAX)
        }
    }

    /// Returns the raw `u32` operand slice for `inst` without panicking even on malformed indices.
    #[inline]
    pub fn inst_raw_operands(&self, inst: &Inst) -> &[u32] {
        if inst.ops_len == 0 {
            return &[];
        }
        let start = inst.ops_start as usize;
        if inst.ops_len == u16::MAX {
            let Some(&count) = self.operand_pool.get(start) else {
                return &[];
            };
            let begin = start.saturating_add(1);
            let end = begin
                .saturating_add(count as usize)
                .min(self.operand_pool.len());
            if begin <= end {
                &self.operand_pool[begin..end]
            } else {
                &[]
            }
        } else {
            let end = start
                .saturating_add(inst.ops_len as usize)
                .min(self.operand_pool.len());
            if start <= end {
                &self.operand_pool[start..end]
            } else {
                &[]
            }
        }
    }

    /// Returns the `ValueMeta` for `vid` if in bounds.
    #[inline]
    pub fn value_meta(&self, vid: ValueId) -> Option<&ValueMeta> {
        if vid.is_invalid() {
            return None;
        }
        self.values.get(vid.index())
    }

    /// Returns the [`TypeId`] of `vid` if in bounds.
    #[inline]
    pub fn value_type(&self, vid: ValueId) -> Option<TypeId> {
        self.value_meta(vid).map(|m| m.ty)
    }

    /// Appends `inst` to the end of `bb` and links it into the intrusive block list.
    pub fn append_inst(&mut self, bb: BlockId, inst: Inst) -> InstId {
        let id = InstId::from_usize(self.insts.len());
        self.insts.push(inst);
        let prev = self.blocks[bb.index()].last_inst;
        self.inst_links.push(InstLink {
            prev,
            next: InstId::INVALID,
            block: bb,
        });
        if prev.is_valid() {
            self.inst_links[prev.index()].next = id;
        } else {
            self.blocks[bb.index()].first_inst = id;
        }
        self.blocks[bb.index()].last_inst = id;
        id
    }

    /// Inserts `inst` immediately before `before` in `before`'s containing block.
    pub fn insert_inst_before(&mut self, before: InstId, inst: Inst) -> InstId {
        let bb = self.inst_links[before.index()].block;
        let prev = self.inst_links[before.index()].prev;
        let id = InstId::from_usize(self.insts.len());
        self.insts.push(inst);
        self.inst_links.push(InstLink {
            prev,
            next: before,
            block: bb,
        });
        self.inst_links[before.index()].prev = id;
        if prev.is_valid() {
            self.inst_links[prev.index()].next = id;
        } else {
            self.blocks[bb.index()].first_inst = id;
        }
        id
    }

    /// Unlinks `id` from its containing block in O(1).
    pub fn unlink_inst(&mut self, id: InstId) {
        let link = self.inst_links[id.index()];
        if link.block.is_invalid() {
            return;
        }
        let bb = link.block.index();
        if link.prev.is_valid() {
            self.inst_links[link.prev.index()].next = link.next;
        } else {
            self.blocks[bb].first_inst = link.next;
        }
        if link.next.is_valid() {
            self.inst_links[link.next.index()].prev = link.prev;
        } else {
            self.blocks[bb].last_inst = link.prev;
        }
        self.inst_links[id.index()] = InstLink::default();
    }

    /// Scrubs dead unlinked (`inst_links[i].block.is_invalid()`) instructions
    /// matching `pred` into zero-operand `ConstUndef` (when `result.is_valid()`)
    /// or `Unreachable` (otherwise), so WZIR binary encode/decode validation over
    /// `self.insts` never observes stale arena IDs after compaction.
    pub fn scrub_unlinked_insts(&mut self, mut pred: impl FnMut(Opcode) -> bool) {
        for (idx, link) in self.inst_links.iter().enumerate() {
            if link.block.is_invalid() {
                let inst = &mut self.insts[idx];
                if pred(inst.op) {
                    inst.op = if inst.result.is_valid() {
                        Opcode::ConstUndef
                    } else {
                        Opcode::Unreachable
                    };
                    inst.flags = InstFlags::NONE;
                    inst.ops_start = 0;
                    inst.ops_len = 0;
                    inst.aux = 0;
                }
            }
        }
    }

    /// Prunes unreferenced entries from `aux_calls`, `aux_eh`, `aux_asm`, and `aux_sve` (such as
    /// calls eliminated by inlining or dead-code removal), scrubs dead unlinked slots so
    /// `wz-ir` codec validation remains valid, and rewrites live `inst.aux` indices in place.
    pub fn compact_aux_tables(&mut self) {
        let n_calls = self.aux_calls.len();
        let n_eh = self.aux_eh.len();
        let n_asm = self.aux_asm.len();
        let n_sve = self.aux_sve.len();
        if n_calls == 0 && n_eh == 0 && n_asm == 0 && n_sve == 0 {
            return;
        }
        let mut call_used = vec![false; n_calls];
        let mut eh_used = vec![false; n_eh];
        let mut asm_used = vec![false; n_asm];
        let mut sve_used = vec![false; n_sve];
        let (mut live_calls, mut live_eh, mut live_asm, mut live_sve) = (0, 0, 0, 0);

        for bi in 0..self.blocks.len() {
            for iid in self.block_insts(BlockId::from_usize(bi)) {
                let inst = self.insts[iid.index()];
                let aux = inst.aux as usize;
                match inst.op {
                    Opcode::Call | Opcode::IndirectCall | Opcode::TailCall | Opcode::Invoke
                        if aux < n_calls && !call_used[aux] =>
                    {
                        call_used[aux] = true;
                        live_calls += 1;
                    }
                    Opcode::LandingPad | Opcode::CatchSwitch if aux < n_eh && !eh_used[aux] => {
                        eh_used[aux] = true;
                        live_eh += 1;
                    }
                    Opcode::InlineAsm | Opcode::InlineAsmBr if aux < n_asm && !asm_used[aux] => {
                        asm_used[aux] = true;
                        live_asm += 1;
                    }
                    Opcode::SveOp if aux < n_sve && !sve_used[aux] => {
                        sve_used[aux] = true;
                        live_sve += 1;
                    }
                    _ => {}
                }
            }
        }

        if live_calls == n_calls && live_eh == n_eh && live_asm == n_asm && live_sve == n_sve {
            return;
        }

        // Scrub unlinked slots referencing compacted aux tables or globals so codec
        // validation over `self.insts` never observes out-of-bounds aux indices.
        self.scrub_unlinked_insts(|op| {
            matches!(
                op,
                Opcode::Call
                    | Opcode::IndirectCall
                    | Opcode::TailCall
                    | Opcode::Invoke
                    | Opcode::LandingPad
                    | Opcode::CatchSwitch
                    | Opcode::InlineAsm
                    | Opcode::InlineAsmBr
                    | Opcode::SveOp
                    | Opcode::AddrOfGlobal
            )
        });

        fn compact_pool<T>(pool: &mut Vec<T>, used: &[bool]) -> Vec<u16> {
            let mut map = vec![0u16; pool.len()];
            let mut dst = 0usize;
            for (src, &is_used) in used.iter().enumerate() {
                if is_used {
                    map[src] = dst as u16;
                    if dst != src {
                        pool.swap(dst, src);
                    }
                    dst += 1;
                }
            }
            pool.truncate(dst);
            map
        }

        let call_map = if live_calls < n_calls {
            compact_pool(&mut self.aux_calls, &call_used)
        } else {
            Vec::new()
        };
        let eh_map = if live_eh < n_eh {
            compact_pool(&mut self.aux_eh, &eh_used)
        } else {
            Vec::new()
        };
        let asm_map = if live_asm < n_asm {
            compact_pool(&mut self.aux_asm, &asm_used)
        } else {
            Vec::new()
        };
        let sve_map = if live_sve < n_sve {
            compact_pool(&mut self.aux_sve, &sve_used)
        } else {
            Vec::new()
        };

        for bi in 0..self.blocks.len() {
            let mut cur = self.blocks[bi].first_inst;
            let mut remaining = self.insts.len();
            while cur.is_valid() && remaining > 0 {
                remaining -= 1;
                let idx = cur.index();
                let next = self.inst_links[idx].next;
                let inst = &mut self.insts[idx];
                match inst.op {
                    Opcode::Call | Opcode::IndirectCall | Opcode::TailCall | Opcode::Invoke
                        if live_calls < n_calls =>
                    {
                        inst.aux = call_map[inst.aux as usize];
                    }
                    Opcode::LandingPad | Opcode::CatchSwitch if live_eh < n_eh => {
                        inst.aux = eh_map[inst.aux as usize];
                    }
                    Opcode::InlineAsm | Opcode::InlineAsmBr if live_asm < n_asm => {
                        inst.aux = asm_map[inst.aux as usize];
                    }
                    Opcode::SveOp if live_sve < n_sve => {
                        inst.aux = sve_map[inst.aux as usize];
                    }
                    _ => {}
                }
                cur = next;
            }
        }
    }

    /// Iterates over instructions in `bb` from `first_inst` to `last_inst`.
    ///
    /// Bounded by `self.insts.len()` so corrupted cyclic links never loop infinitely.
    pub fn block_insts(&self, bb: BlockId) -> BlockInstIter<'_> {
        let first = self
            .blocks
            .get(bb.index())
            .map_or(InstId::INVALID, |b| b.first_inst);
        BlockInstIter {
            func: self,
            cur: first,
            remaining: self.insts.len(),
        }
    }

    /// Returns cached CFG predecessor slice for `bb`.
    #[inline]
    pub fn block_preds(&self, bb: BlockId) -> &[BlockId] {
        let Some(blk) = self.blocks.get(bb.index()) else {
            return &[];
        };
        let start = blk.pred_start as usize;
        let end = start
            .saturating_add(blk.pred_len as usize)
            .min(self.cfg_edges.len());
        if start <= end {
            &self.cfg_edges[start..end]
        } else {
            &[]
        }
    }

    /// Returns cached CFG successor slice for `bb`.
    #[inline]
    pub fn block_succs(&self, bb: BlockId) -> &[BlockId] {
        let Some(blk) = self.blocks.get(bb.index()) else {
            return &[];
        };
        let start = blk.succ_start as usize;
        let end = start
            .saturating_add(blk.succ_len as usize)
            .min(self.cfg_edges.len());
        if start <= end {
            &self.cfg_edges[start..end]
        } else {
            &[]
        }
    }

    /// Invokes `f` for each direct CFG successor target of a terminator instruction
    /// without allocating.
    #[inline]
    pub fn for_each_terminator_succ(&self, inst: &Inst, f: impl FnMut(BlockId)) {
        for_each_terminator_succ_raw(
            &self.operand_pool,
            &self.aux_switches,
            &self.aux_eh,
            inst,
            f,
        );
    }

    /// Extracts the direct CFG successor targets of a terminator instruction.
    pub fn terminator_succs(&self, inst: &Inst) -> Vec<BlockId> {
        let mut out = Vec::new();
        self.for_each_terminator_succ(inst, |b| out.push(b));
        out
    }

    /// Recomputes cached predecessor and successor lists in `cfg_edges` deterministically.
    pub fn recompute_cfg(&mut self) {
        let n = self.blocks.len();
        self.cfg_edges.clear();
        if n == 0 {
            return;
        }

        // Reuse a stack buffer for typical functions (<= 64 blocks) to avoid heap
        // allocations completely once `self.cfg_edges` has capacity.
        let mut stack_counts = [0u32; 64];
        let mut heap_counts = Vec::new();
        let pred_counts: &mut [u32] = if n <= stack_counts.len() {
            &mut stack_counts[..n]
        } else {
            heap_counts.resize(n, 0);
            &mut heap_counts[..]
        };

        let mut total_preds: usize = 0;

        // Reusable timestamp array for O(1) successor deduplication per block
        // (avoiding O(K^2) linear `Vec::contains` on large `Switch` terminators).
        let mut stack_seen = [0usize; 64];
        let mut heap_seen = Vec::new();
        let seen_succ: &mut [usize] = if n <= stack_seen.len() {
            &mut stack_seen[..n]
        } else {
            heap_seen.resize(n, 0);
            &mut heap_seen[..]
        };

        // Pass 1: write deduplicated successors directly into `self.cfg_edges` and count
        // predecessors for each valid in-bounds target (preserving exact appearance order
        // and `u16::MAX` clamp semantics).
        for bb_idx in 0..n {
            let last = self.blocks[bb_idx].last_inst;
            let succ_start = self.cfg_edges.len();
            self.blocks[bb_idx].succ_start = succ_start as u32;
            if last.is_invalid() || last.index() >= self.insts.len() {
                self.blocks[bb_idx].succ_len = 0;
                continue;
            }
            let inst = self.insts[last.index()];
            let stamp = bb_idx + 1;
            let mut stored_succs = 0usize;
            for_each_terminator_succ_raw(
                &self.operand_pool,
                &self.aux_switches,
                &self.aux_eh,
                &inst,
                |target| {
                    if stored_succs >= u16::MAX as usize {
                        return;
                    }
                    let is_new = if target.is_valid() && target.index() < n {
                        let slot = &mut seen_succ[target.index()];
                        if *slot == stamp {
                            false
                        } else {
                            *slot = stamp;
                            true
                        }
                    } else {
                        !self.cfg_edges[succ_start..].contains(&target)
                    };
                    if is_new {
                        self.cfg_edges.push(target);
                        stored_succs += 1;
                        if target.is_valid() && target.index() < n {
                            let cnt = &mut pred_counts[target.index()];
                            if *cnt < u32::from(u16::MAX) {
                                *cnt += 1;
                                total_preds += 1;
                            }
                        }
                    }
                },
            );
            self.blocks[bb_idx].succ_len = stored_succs as u16;
        }

        // Pass 2: reserve space for all predecessors, compute prefix-sum write cursors in
        // place, and scatter predecessors in deterministic ascending `bb_idx` order.
        let pred_base = self.cfg_edges.len();
        self.cfg_edges
            .resize(pred_base + total_preds, BlockId::INVALID);

        let mut cursor = pred_base;
        for (block, pred_count) in self.blocks[..n].iter_mut().zip(pred_counts[..n].iter_mut()) {
            let count = *pred_count as usize;
            block.pred_start = cursor as u32;
            block.pred_len = count as u16;
            *pred_count = cursor as u32;
            cursor += count;
        }

        for bb_idx in 0..n {
            let s_start = self.blocks[bb_idx].succ_start as usize;
            let s_len = self.blocks[bb_idx].succ_len as usize;
            let src = BlockId::from_usize(bb_idx);
            for idx in s_start..s_start + s_len {
                let target = self.cfg_edges[idx];
                if target.is_valid() && target.index() < n {
                    let ti = target.index();
                    let end = self.blocks[ti].pred_start as usize
                        + self.blocks[ti].pred_len as usize;
                    let pos = pred_counts[ti] as usize;
                    if pos < end {
                        self.cfg_edges[pos] = src;
                        pred_counts[ti] = (pos + 1) as u32;
                    }
                }
            }
        }
    }

    /// Invokes `f` for each incoming `(BlockId, ValueId)` pair of a `Phi` instruction
    /// without allocating.
    #[inline]
    pub fn for_each_phi_incoming(&self, inst: &Inst, mut f: impl FnMut(BlockId, ValueId)) {
        if inst.op != Opcode::Phi {
            return;
        }
        let ops = self.inst_raw_operands(inst);
        let mut i = 0;
        while i + 1 < ops.len() {
            f(BlockId::new(ops[i]), ValueId::new(ops[i + 1]));
            i += 2;
        }
    }

    /// Returns incoming `(BlockId, ValueId)` pairs for a `Phi` instruction.
    pub fn phi_incomings(&self, inst: &Inst) -> Vec<(BlockId, ValueId)> {
        if inst.op != Opcode::Phi {
            return Vec::new();
        }
        let ops = self.inst_raw_operands(inst);
        let mut out = Vec::with_capacity(ops.len() / 2);
        self.for_each_phi_incoming(inst, |b, v| out.push((b, v)));
        out
    }

    /// Computes `(BlockId, index_in_block)` for an instruction if linked into a block.
    pub fn inst_position(&self, id: InstId) -> Option<(BlockId, usize)> {
        if id.is_invalid() || id.index() >= self.inst_links.len() {
            return None;
        }
        let bb = self.inst_links[id.index()].block;
        if bb.is_invalid() || bb.index() >= self.blocks.len() {
            return None;
        }
        for (pos, cur) in self.block_insts(bb).enumerate() {
            if cur == id {
                return Some((bb, pos));
            }
        }
        None
    }

    /// Attaches or updates conditional branch weights `(true_weight, false_weight)` for `bb`.
    pub fn set_branch_weight(&mut self, bb: BlockId, true_weight: u32, false_weight: u32) {
        if let Some(entry) = self.branch_weights.iter_mut().find(|(b, _, _)| *b == bb) {
            entry.1 = true_weight;
            entry.2 = false_weight;
        } else {
            self.branch_weights.push((bb, true_weight, false_weight));
        }
    }

    /// Returns the conditional branch weights `(true_weight, false_weight)` for `bb`, if set.
    #[inline]
    pub fn branch_weight(&self, bb: BlockId) -> Option<(u32, u32)> {
        self.branch_weights
            .iter()
            .find(|(b, _, _)| *b == bb)
            .map(|&(_, tw, fw)| (tw, fw))
    }

    /// Attaches or updates the known unsigned [`ValueRange`] for `val`.
    pub fn set_value_range(&mut self, val: ValueId, range: ValueRange) {
        if let Some(entry) = self.value_ranges.iter_mut().find(|(v, _)| *v == val) {
            entry.1 = range;
        } else {
            self.value_ranges.push((val, range));
        }
    }

    /// Returns the known unsigned [`ValueRange`] for `val`, if set.
    #[inline]
    pub fn value_range(&self, val: ValueId) -> Option<ValueRange> {
        self.value_ranges
            .iter()
            .find(|(v, _)| *v == val)
            .map(|&(_, r)| r)
    }

    /// Attaches or updates dereferenceability metadata `(bytes, align)` for parameter
    /// `param_idx`. If `bytes == 0`, removes any existing entry; otherwise clamps
    /// `align = align.max(1)`.
    pub fn set_param_deref(&mut self, param_idx: u32, bytes: u32, align: u32) {
        if bytes == 0 {
            self.param_deref.retain(|&(idx, _, _)| idx != param_idx);
            return;
        }
        let align = align.max(1);
        if let Some(entry) = self
            .param_deref
            .iter_mut()
            .find(|(idx, _, _)| *idx == param_idx)
        {
            entry.1 = bytes;
            entry.2 = align;
        } else {
            self.param_deref.push((param_idx, bytes, align));
        }
    }

    /// Returns `(deref_bytes, deref_align)` for parameter `param_idx`, if known.
    #[inline]
    pub fn param_dereferenceable(&self, param_idx: u32) -> Option<(u32, u32)> {
        self.param_deref
            .iter()
            .find(|&&(idx, _, _)| idx == param_idx)
            .map(|&(_, bytes, align)| (bytes, align))
    }

    /// Returns `true` if any scoped-`noalias` metadata is attached to this function.
    #[inline]
    pub fn has_alias_scopes(&self) -> bool {
        self.alias_scopes
            .as_ref()
            .is_some_and(|t| !t.insts.is_empty())
    }

    /// Returns `(scope_mask, noalias_mask)` for `iid`, or `(0, 0)` when unscoped.
    #[inline]
    pub fn inst_alias_scope(&self, iid: InstId) -> (u64, u64) {
        let Some(tbl) = self.alias_scopes.as_deref() else {
            return (0, 0);
        };
        match tbl.insts.binary_search_by_key(&iid.raw(), |&(id, _, _)| id.raw()) {
            Ok(idx) => {
                let (_, s, n) = tbl.insts[idx];
                (s, n)
            }
            Err(_) => (0, 0),
        }
    }

    /// Attaches or updates `(scope_mask, noalias_mask)` for `iid` (maintaining sorted order).
    pub fn set_inst_alias_scope(&mut self, iid: InstId, scope: u64, noalias: u64) {
        if scope == 0 && noalias == 0 {
            self.clear_inst_alias_scope(iid);
            return;
        }
        let tbl = self
            .alias_scopes
            .get_or_insert_with(|| Box::new(AliasScopeTable::default()));
        if tbl.insts.last().is_none_or(|&(last, _, _)| last.raw() < iid.raw()) {
            tbl.insts.push((iid, scope, noalias));
            return;
        }
        match tbl.insts.binary_search_by_key(&iid.raw(), |&(id, _, _)| id.raw()) {
            Ok(idx) => tbl.insts[idx] = (iid, scope, noalias),
            Err(idx) => tbl.insts.insert(idx, (iid, scope, noalias)),
        }
    }

    /// Removes any scoped-`noalias` entry attached to `iid` (e.g. upon hoisting or deletion).
    #[inline]
    pub fn clear_inst_alias_scope(&mut self, iid: InstId) {
        let Some(tbl) = self.alias_scopes.as_deref_mut() else {
            return;
        };
        if let Ok(idx) = tbl.insts.binary_search_by_key(&iid.raw(), |&(id, _, _)| id.raw()) {
            tbl.insts.remove(idx);
            if tbl.insts.is_empty() && tbl.entries.is_empty() {
                self.alias_scopes = None;
            }
        }
    }

    /// Renames the entry block of every alias scope after blocks were renumbered. The scope of
    /// a removed block (`INVALID` in `remap`) no longer encloses any loop.
    pub fn remap_alias_scope_entries(&mut self, remap: &[BlockId]) {
        let Some(tbl) = self.alias_scopes.as_deref_mut() else {
            return;
        };
        for entry in &mut tbl.entries {
            *entry = remap.get(entry.index()).copied().unwrap_or(BlockId::INVALID);
        }
    }

    /// Returns `true` if any PGO profile metadata is attached to this function.
    #[inline]
    pub fn has_pgo_profile(&self) -> bool {
        self.pgo_entry_count.is_some()
            || !self.pgo_block_counts.is_empty()
            || !self.pgo_edge_counts.is_empty()
            || self.pgo_cfg_hash != 0
    }

    /// Inserts or updates the PGO execution count for `bb`, keeping `pgo_block_counts` sorted
    /// and deduplicated and explicitly retaining `0` counts.
    pub fn set_pgo_block_count(&mut self, bb: BlockId, count: u64) {
        match self
            .pgo_block_counts
            .binary_search_by_key(&bb, |&(id, _)| id)
        {
            Ok(idx) => self.pgo_block_counts[idx].1 = count,
            Err(idx) => self.pgo_block_counts.insert(idx, (bb, count)),
        }
    }

    /// Returns the PGO execution count for `bb`, if attached (including explicit `Some(0)`).
    #[inline]
    pub fn pgo_block_count(&self, bb: BlockId) -> Option<u64> {
        self.pgo_block_counts
            .binary_search_by_key(&bb, |&(id, _)| id)
            .ok()
            .map(|idx| self.pgo_block_counts[idx].1)
            .or_else(|| {
                self.pgo_block_counts
                    .iter()
                    .find(|&&(id, _)| id == bb)
                    .map(|&(_, c)| c)
            })
    }

    /// Inserts or updates the PGO edge count for `(src, dst)`, keeping `pgo_edge_counts` sorted
    /// and deduplicated and explicitly retaining `0` counts.
    pub fn set_pgo_edge_count(&mut self, src: BlockId, dst: BlockId, count: u64) {
        match self
            .pgo_edge_counts
            .binary_search_by_key(&(src, dst), |&(s, d, _)| (s, d))
        {
            Ok(idx) => self.pgo_edge_counts[idx].2 = count,
            Err(idx) => self.pgo_edge_counts.insert(idx, (src, dst, count)),
        }
    }

    /// Returns the PGO execution count for edge `(src, dst)`, if attached (including `Some(0)`).
    #[inline]
    pub fn pgo_edge_count(&self, src: BlockId, dst: BlockId) -> Option<u64> {
        self.pgo_edge_counts
            .binary_search_by_key(&(src, dst), |&(s, d, _)| (s, d))
            .ok()
            .map(|idx| self.pgo_edge_counts[idx].2)
            .or_else(|| {
                self.pgo_edge_counts
                    .iter()
                    .find(|&&(s, d, _)| s == src && d == dst)
                    .map(|&(_, _, c)| c)
            })
    }

    /// Attaches or updates the source line location for `bb` (`line == 0` removes any entry).
    pub fn set_block_loc(&mut self, bb: BlockId, line: u32) {
        if line == 0 {
            self.locs.retain(|&(id, _)| id != bb);
            return;
        }
        match self.locs.binary_search_by_key(&bb, |&(id, _)| id) {
            Ok(idx) => self.locs[idx].1 = line,
            Err(idx) => self.locs.insert(idx, (bb, line)),
        }
    }

    /// Returns the source line location for `bb`, if attached.
    #[inline]
    pub fn block_loc(&self, bb: BlockId) -> Option<u32> {
        self.locs
            .binary_search_by_key(&bb, |&(id, _)| id)
            .ok()
            .map(|idx| self.locs[idx].1)
            .or_else(|| self.locs.iter().find(|&&(id, _)| id == bb).map(|&(_, l)| l))
    }
}

/// Iterator over [`InstId`]s in a basic block.
pub struct BlockInstIter<'a> {
    func: &'a Function,
    cur: InstId,
    remaining: usize,
}

impl Iterator for BlockInstIter<'_> {
    type Item = InstId;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.cur.is_invalid() || self.remaining == 0 {
            return None;
        }
        let idx = self.cur.index();
        if idx >= self.func.inst_links.len() {
            self.cur = InstId::INVALID;
            return None;
        }
        let out = self.cur;
        self.cur = self.func.inst_links[idx].next;
        self.remaining -= 1;
        Some(out)
    }
}

impl PartialEq for Function {
    fn eq(&self, other: &Self) -> bool {
        if self.id != other.id
            || self.name != other.name
            || self.sig != other.sig
            || self.meta != other.meta
            || self.params != other.params
            || self.slots != other.slots
            || self.blocks.len() != other.blocks.len()
            || self.regions.len() != other.regions.len()
            || self.branch_weights != other.branch_weights
            || self.value_ranges != other.value_ranges
            || self.param_deref != other.param_deref
            || self.pgo_entry_count != other.pgo_entry_count
            || self.pgo_block_counts != other.pgo_block_counts
            || self.pgo_edge_counts != other.pgo_edge_counts
            || self.pgo_cfg_hash != other.pgo_cfg_hash
            || self.locs != other.locs
            || self.alias_scopes != other.alias_scopes
        {
            return false;
        }

        // Compare parameter ValueMeta flags/types
        for &p in &self.params {
            if self.value_meta(p) != other.value_meta(p) {
                return false;
            }
        }

        // Compare regions (resolving EhScope::pad_inst by block position)
        for (ra, rb) in self.regions.iter().zip(other.regions.iter()) {
            if ra.id != rb.id || ra.parent != rb.parent {
                return false;
            }
            match (&ra.kind, &rb.kind) {
                (
                    RegionKind::Loop {
                        header: h1,
                        latches: l1,
                        depth: d1,
                    },
                    RegionKind::Loop {
                        header: h2,
                        latches: l2,
                        depth: d2,
                    },
                ) => {
                    if h1 != h2 || l1 != l2 || d1 != d2 {
                        return false;
                    }
                }
                (RegionKind::Cold, RegionKind::Cold) => {}
                (
                    RegionKind::EhScope {
                        pad_inst: p1,
                        is_funclet: f1,
                    },
                    RegionKind::EhScope {
                        pad_inst: p2,
                        is_funclet: f2,
                    },
                ) => {
                    if f1 != f2 {
                        return false;
                    }
                    let pos1 = self.inst_position(*p1);
                    let pos2 = other.inst_position(*p2);
                    match (pos1, pos2) {
                        (Some(a), Some(b)) => {
                            if a != b {
                                return false;
                            }
                        }
                        (None, None) => {
                            if p1 != p2 {
                                return false;
                            }
                        }
                        _ => return false,
                    }
                }
                _ => return false,
            }
        }

        // Compare every block's metadata and instruction sequence
        for bb_idx in 0..self.blocks.len() {
            let bb = BlockId::from_usize(bb_idx);
            let ba = &self.blocks[bb_idx];
            let bb_other = &other.blocks[bb_idx];
            if ba.region != bb_other.region || ba.cold != bb_other.cold {
                return false;
            }
            let mut it_a = self.block_insts(bb);
            let mut it_b = other.block_insts(bb);
            loop {
                match (it_a.next(), it_b.next()) {
                    (None, None) => break,
                    (Some(ia), Some(ib)) => {
                        let a = self.insts[ia.index()];
                        let b = other.insts[ib.index()];
                        if !insts_semantically_eq(self, &a, other, &b) {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
        }

        true
    }
}

impl Eq for Function {}

fn insts_semantically_eq(fa: &Function, a: &Inst, fb: &Function, b: &Inst) -> bool {
    if a.op != b.op || a.flags != b.flags || a.result != b.result {
        return false;
    }
    if a.result.is_valid() {
        let ma = fa.value_meta(a.result);
        let mb = fb.value_meta(b.result);
        match (ma, mb) {
            (Some(va), Some(vb)) => {
                if va.ty != vb.ty || va.flags != vb.flags {
                    return false;
                }
            }
            (None, None) => {}
            _ => return false,
        }
    }
    if fa.inst_raw_operands(a) != fb.inst_raw_operands(b) {
        return false;
    }
    match a.op {
        Opcode::ConstInt | Opcode::ConstFloat | Opcode::ConstVec => {
            fa.aux_consts.get(a.ops_start as usize) == fb.aux_consts.get(b.ops_start as usize)
        }
        Opcode::Call | Opcode::IndirectCall | Opcode::TailCall | Opcode::Invoke => {
            fa.aux_calls.get(a.aux as usize) == fb.aux_calls.get(b.aux as usize)
        }
        Opcode::Switch => {
            fa.aux_switches.get(a.aux as usize) == fb.aux_switches.get(b.aux as usize)
        }
        Opcode::LandingPad | Opcode::CatchSwitch => {
            fa.aux_eh.get(a.aux as usize) == fb.aux_eh.get(b.aux as usize)
        }
        Opcode::VecShuffle => {
            fa.aux_shuffles.get(a.aux as usize) == fb.aux_shuffles.get(b.aux as usize)
        }
        Opcode::InlineAsm | Opcode::InlineAsmBr => {
            fa.aux_asm.get(a.aux as usize) == fb.aux_asm.get(b.aux as usize)
        }
        Opcode::SveOp => fa.aux_sve.get(a.aux as usize) == fb.aux_sve.get(b.aux as usize),
        _ => a.aux == b.aux,
    }
}

#[inline]
fn inst_raw_operands_slice<'a>(operand_pool: &'a [u32], inst: &Inst) -> &'a [u32] {
    if inst.ops_len == 0 {
        return &[];
    }
    let start = inst.ops_start as usize;
    if inst.ops_len == u16::MAX {
        let Some(&count) = operand_pool.get(start) else {
            return &[];
        };
        let begin = start.saturating_add(1);
        let end = begin
            .saturating_add(count as usize)
            .min(operand_pool.len());
        if begin <= end {
            &operand_pool[begin..end]
        } else {
            &[]
        }
    } else {
        let end = start
            .saturating_add(inst.ops_len as usize)
            .min(operand_pool.len());
        if start <= end {
            &operand_pool[start..end]
        } else {
            &[]
        }
    }
}

#[inline]
fn for_each_terminator_succ_raw(
    operand_pool: &[u32],
    aux_switches: &[SwitchData],
    aux_eh: &[EhAux],
    inst: &Inst,
    mut f: impl FnMut(BlockId),
) {
    let ops = inst_raw_operands_slice(operand_pool, inst);
    match inst.op {
        Opcode::Jump => {
            if let Some(&t) = ops.first() {
                f(BlockId::new(t));
            }
        }
        Opcode::Branch => {
            if let Some(&t) = ops.get(1) {
                f(BlockId::new(t));
            }
            if let Some(&e) = ops.get(2) {
                f(BlockId::new(e));
            }
        }
        Opcode::Switch => {
            if let Some(&def) = ops.get(1) {
                f(BlockId::new(def));
            }
            if let Some(sw) = aux_switches.get(inst.aux as usize) {
                for &(_, target) in &sw.cases {
                    f(target);
                }
            }
        }
        Opcode::Invoke => {
            if let Some(&normal) = ops.first() {
                f(BlockId::new(normal));
            }
            if let Some(&unwind) = ops.get(1) {
                f(BlockId::new(unwind));
            }
        }
        Opcode::CatchSwitch => {
            if let Some(EhAux::CatchSwitch {
                handlers,
                unwind_dest,
                ..
            }) = aux_eh.get(inst.aux as usize)
            {
                for &h in handlers {
                    f(h);
                }
                if let Some(u) = *unwind_dest {
                    f(u);
                }
            }
        }
        Opcode::CatchRet => {
            if let Some(&t) = ops.get(1) {
                f(BlockId::new(t));
            }
        }
        Opcode::CleanupRet => {
            if inst.flags.contains(InstFlags::HAS_UNWIND_DEST)
                && let Some(&t) = ops.get(1)
            {
                f(BlockId::new(t));
            }
        }
        Opcode::InlineAsmBr => {
            if let Some((&ft, labels)) = ops.split_first() {
                let ft_bb = BlockId::new(ft);
                if ft_bb.is_valid() {
                    f(ft_bb);
                }
                for &lbl in labels {
                    f(BlockId::new(lbl));
                }
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        CallingConv, CodecError, ModuleBuilder, TargetSpec, TypeId, VerifyErrorKind,
        decode_module, encode_module, parse_module, print_module, verify_module,
    };

    #[test]
    fn param_deref_roundtrips_and_verifies() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "deref_fn",
            vec![TypeId::PTR, TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p0 = fb.param(0);
            let n = fb.param(1);
            let _p2 = fb.param(2);
            fb.set_param_deref(0, 16, 8);
            fb.set_param_deref(0, 32, 0); // updates existing entry, clamping align to 1
            fb.set_param_deref(2, 8, 4);
            fb.set_param_deref(2, 0, 4); // removes entry when bytes == 0
            let v = fb.load(p0, TypeId::I64, 8);
            let sum = fb.add(v, n);
            fb.ret(&[sum]);
            fb.finish();
        }
        let m = mb.finish();
        assert_eq!(m.functions[0].param_dereferenceable(0), Some((32, 1)));
        assert_eq!(m.functions[0].param_dereferenceable(1), None);
        assert_eq!(m.functions[0].param_dereferenceable(2), None);
        verify_module(&m).expect("param_deref module must verify");

        // Textual print/parse lossless round-trip
        let text = print_module(&m);
        assert!(text.contains("param_deref 0: 32, 1"), "{text}");
        let parsed = parse_module(&text).expect("param_deref IR must parse");
        assert_eq!(parsed, m);
        assert_eq!(print_module(&parsed), text);
        verify_module(&parsed).expect("parsed param_deref module must verify");

        // WZIR v2 binary codec round-trip (deterministic)
        let bin1 = encode_module(&m);
        let bin2 = encode_module(&m);
        assert_eq!(bin1, bin2);
        let decoded = decode_module(&bin1).expect("param_deref WZIR decode");
        assert_eq!(decoded, m);
        verify_module(&decoded).expect("decoded param_deref module must verify");

        // Empty param_deref omits textual line and trailing extension byte
        let mut plain_mb = ModuleBuilder::new(TargetSpec::host());
        let pf = plain_mb.declare_function("plain_fn", vec![TypeId::PTR], vec![], CallingConv::Rust);
        {
            let mut fb = plain_mb.build_function(pf);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.ret(&[]);
            fb.finish();
        }
        let plain = plain_mb.finish();
        assert!(!print_module(&plain).contains("param_deref "));
        let plain_decoded = decode_module(&encode_module(&plain)).expect("plain WZIR decode");
        assert_eq!(plain_decoded, plain);

        // Reject invalid param_deref entries in verifier (and OOB in codec)
        {
            let mut bad = m.clone();
            bad.functions[0].param_deref = vec![(9, 8, 8)];
            let errs = verify_module(&bad).unwrap_err();
            assert!(errs.iter().any(|e| e.kind == VerifyErrorKind::OutOfBounds));
            assert!(matches!(
                decode_module(&encode_module(&bad)),
                Err(CodecError::InvalidRecord(_))
            ));
        }
        {
            let mut bad = m.clone();
            bad.functions[0].param_deref = vec![(1, 8, 8)]; // I64, not PTR
            let errs = verify_module(&bad).unwrap_err();
            assert!(errs.iter().any(|e| e.kind == VerifyErrorKind::TypeMismatch));
        }
        {
            let mut bad = m.clone();
            bad.functions[0].param_deref = vec![(0, 0, 8)]; // bytes == 0
            let errs = verify_module(&bad).unwrap_err();
            assert!(errs.iter().any(|e| e.kind == VerifyErrorKind::Structure));
        }
        {
            let mut bad = m.clone();
            bad.functions[0].param_deref = vec![(0, 8, 3)]; // non-pow2 align
            let errs = verify_module(&bad).unwrap_err();
            assert!(errs.iter().any(|e| e.kind == VerifyErrorKind::InvalidAlignment));
        }
        {
            let mut bad = m.clone();
            bad.functions[0].param_deref = vec![(0, 8, 8), (0, 16, 8)]; // duplicate
            let errs = verify_module(&bad).unwrap_err();
            assert!(errs.iter().any(|e| e.kind == VerifyErrorKind::Structure));
        }
    }

    #[test]
    fn recompute_cfg_dedups_large_switch_deterministically() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "large_switch_cfg",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (bb_entry, bb_def, targets);
        {
            let mut fb = mb.build_function(fid);
            let key = fb.param(0);
            bb_entry = fb.create_block();
            bb_def = fb.create_block();
            // > 64 blocks to exercise the heap timestamp path as well as heavy duplication.
            let mut t = Vec::with_capacity(80);
            for _ in 0..80 {
                t.push(fb.create_block());
            }
            targets = t;

            fb.switch_to_block(bb_entry);
            let mut cases = Vec::with_capacity(2000);
            for i in 0..2000u128 {
                // Deliberately repeat targets in a non-trivial order, including `bb_def`.
                let tgt = if i % 17 == 0 {
                    bb_def
                } else {
                    targets[(i as usize) % targets.len()]
                };
                cases.push((i, tgt));
            }
            fb.switch(key, bb_def, cases);

            fb.switch_to_block(bb_def);
            let z = fb.const_int(TypeId::I64, 0);
            fb.ret(&[z]);

            for (idx, &bb) in targets.iter().enumerate() {
                fb.switch_to_block(bb);
                let c = fb.const_int(TypeId::I64, idx as u128 + 1);
                fb.ret(&[c]);
            }
            fb.finish();
        }
        let mut module = mb.finish();
        let func = module.defined_func_mut(fid).unwrap();
        func.recompute_cfg();

        // Exact appearance order: `bb_def` first (from Switch default), then each unique
        // case target in order of first occurrence (i=68 hits i%17==0 so `targets[68]` is last).
        let succs = func.block_succs(bb_entry);
        assert_eq!(succs.len(), 1 + targets.len());
        assert_eq!(succs[0], bb_def);
        assert_eq!(succs[1], targets[1]);
        assert_eq!(*succs.last().unwrap(), targets[68]);

        for &bb in std::iter::once(&bb_def).chain(targets.iter()) {
            assert_eq!(func.block_preds(bb), &[bb_entry]);
        }
        verify_module(&module).expect("module must verify after recompute_cfg");
    }

    #[test]
    fn pgo_metadata_roundtrips_and_validates() {
        use crate::{BlockId, decode_module, encode_module, parse_module, print_module};

        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "pgo_switch",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (bb0, bb1, bb2, bb3);
        {
            let mut fb = mb.build_function(fid);
            let k = fb.param(0);
            bb0 = fb.create_block();
            bb1 = fb.create_block();
            bb2 = fb.create_block();
            bb3 = fb.create_block();
            fb.switch_to_block(bb0);
            fb.switch(k, bb3, vec![(1, bb1), (2, bb2)]);
            for (bb, v) in [(bb1, 10u128), (bb2, 20), (bb3, 30)] {
                fb.switch_to_block(bb);
                let c = fb.const_int(TypeId::I64, v);
                fb.ret(&[c]);
            }
            fb.set_pgo_entry_count(Some(0));
            fb.set_pgo_cfg_hash(0x1122_3344_5566_7788);
            fb.set_pgo_block_count(bb0, 0);
            fb.set_pgo_block_count(bb1, 0);
            fb.set_pgo_block_count(bb2, 42);
            fb.set_pgo_block_count(bb3, 0);
            fb.set_pgo_edge_count(bb0, bb1, 0);
            fb.set_pgo_edge_count(bb0, bb2, 42);
            fb.set_pgo_edge_count(bb0, bb3, 0);
            fb.finish();
        }
        let module = mb.finish();
        assert!(module.functions[0].has_pgo_profile());
        assert_eq!(module.functions[0].pgo_entry_count, Some(0));
        assert_eq!(module.functions[0].pgo_block_count(bb1), Some(0));
        assert_eq!(module.functions[0].pgo_edge_count(bb0, bb1), Some(0));
        assert_eq!(module.functions[0].pgo_edge_count(bb0, bb2), Some(42));
        verify_module(&module).expect("valid PGO module must verify");

        // Text print/parse roundtrip preserves Some(0) and explicit 0 counts.
        let text = print_module(&module);
        assert!(text.contains("pgo_entry 0"), "{text}");
        assert!(text.contains("pgo_edge bb0 -> bb1: 0"), "{text}");
        let parsed = parse_module(&text).expect("PGO text must parse");
        assert_eq!(parsed, module);
        verify_module(&parsed).expect("parsed PGO module must verify");

        // Binary WZIR v2 codec roundtrip preserves exact metadata.
        let bin = encode_module(&module);
        let decoded = decode_module(&bin).expect("PGO WZIR decode");
        assert_eq!(decoded, module);
        verify_module(&decoded).expect("decoded PGO module must verify");

        // Empty PGO emits zero extra bytes and omits pgo_* text lines.
        let mut plain = module.clone();
        plain.functions[0].pgo_entry_count = None;
        plain.functions[0].pgo_block_counts.clear();
        plain.functions[0].pgo_edge_counts.clear();
        plain.functions[0].pgo_cfg_hash = 0;
        assert!(!plain.functions[0].has_pgo_profile());
        let plain_text = print_module(&plain);
        assert!(!plain_text.contains("pgo_entry"));
        assert!(!plain_text.contains("pgo_cfg_hash"));
        assert!(!plain_text.contains("pgo_block"));
        assert!(!plain_text.contains("pgo_edge"));
        let plain_bin = encode_module(&plain);
        assert!(plain_bin.len() < bin.len());
        assert_eq!(decode_module(&plain_bin).unwrap(), plain);

        // OOB BlockId and duplicate keys rejected by verifier AND codec.
        {
            let mut bad = module.clone();
            bad.functions[0].pgo_block_counts.push((BlockId::new(99), 1));
            assert!(verify_module(&bad).is_err());
            assert!(decode_module(&encode_module(&bad)).is_err());
        }
        {
            let mut bad = module.clone();
            bad.functions[0].pgo_block_counts.push((bb1, 5));
            assert!(verify_module(&bad).is_err());
            assert!(decode_module(&encode_module(&bad)).is_err());
        }
        {
            let mut bad = module.clone();
            bad.functions[0]
                .pgo_edge_counts
                .push((bb0, BlockId::new(88), 1));
            assert!(verify_module(&bad).is_err());
            assert!(decode_module(&encode_module(&bad)).is_err());
        }
        {
            let mut bad = module.clone();
            bad.functions[0].pgo_edge_counts.push((bb0, bb1, 9));
            assert!(verify_module(&bad).is_err());
            assert!(decode_module(&encode_module(&bad)).is_err());
        }
    }
}
