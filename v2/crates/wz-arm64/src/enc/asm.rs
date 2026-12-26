//! Per-function assembler: labels, branch relaxation, literal pools, jump
//! tables and external relocations.
//!
//! Instructions are recorded as items and laid out in [`Assembler::finish`],
//! which runs an iterative fixed-point relaxation (spec 05 §8.2):
//!
//! - `tbz/tbnz` (`±32 KiB`) relax to `tbnz/tbz rt, #bit, .+8; b target`,
//! - `cbz/cbnz` and `b.cond` (`±1 MiB`) relax to the inverted branch over a
//!   `b target`,
//! - relaxation only grows offsets, so the iteration converges.
//!
//! Literal pools hold 4/8/16-byte constants loaded with PC-relative
//! `ldr (literal)`. Pending literals are flushed into an island after an
//! unconditional control transfer once they have been pending for
//! [`POOL_SOFT_DISTANCE`] bytes, or forcibly (behind a `b` over the island)
//! at [`POOL_HARD_DISTANCE`]; whatever is left is placed at the end of the
//! function. The thresholds keep every literal load within `±1 MiB` even if
//! every intervening branch is later relaxed (at most doubling code size).
//!
//! Output is fully deterministic for a given sequence of calls.

use std::fmt;

use crate::FxHashMap;
use super::encode::{encode, try_encode};
use super::inst::{A64Inst, AddSubOp, AddrMode, LdStOp, LitOp, RegExtend};
use super::regs::{Cond, FpMemSize, Gpr, Size, VArr, VReg};
use super::reloc::{ExtReloc, RelocKind, SymRef};

/// Pending literals are flushed after the next unconditional branch once the
/// oldest reference is this many (nominal) bytes behind.
pub const POOL_SOFT_DISTANCE: u32 = 128 * 1024;
/// Pending literals are flushed behind a `b` over the island once the oldest
/// reference is this many (nominal) bytes behind.
pub const POOL_HARD_DISTANCE: u32 = 256 * 1024;

/// A code label within one function.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct Label(u32);

impl Label {
    /// The label's index (dense, in creation order).
    pub const fn index(self) -> u32 {
        self.0
    }
}

/// Assembly failure detected at layout time.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum AsmError {
    /// A referenced label was never bound.
    UnboundLabel(Label),
    /// A PC-relative reference cannot reach its target even after relaxation.
    OutOfRange {
        what: &'static str,
        offset: u32,
        displacement: i64,
    },
}

impl fmt::Display for AsmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AsmError::UnboundLabel(l) => write!(f, "label {} referenced but never bound", l.0),
            AsmError::OutOfRange {
                what,
                offset,
                displacement,
            } => write!(f, "{what} at offset {offset:#x} cannot reach displacement {displacement}"),
        }
    }
}

impl std::error::Error for AsmError {}

/// Destination of a literal-pool load.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PoolDst {
    /// `ldr wt, =imm32`.
    W(Gpr),
    /// `ldr xt, =imm64`.
    X(Gpr),
    /// `ldr st, =bits32`.
    S(VReg),
    /// `ldr dt, =bits64`.
    D(VReg),
    /// `ldr qt, =bits128`.
    Q(VReg),
}

impl PoolDst {
    const fn len(self) -> u8 {
        match self {
            PoolDst::W(_) | PoolDst::S(_) => 4,
            PoolDst::X(_) | PoolDst::D(_) => 8,
            PoolDst::Q(_) => 16,
        }
    }

    fn inst(self, offset: i32) -> A64Inst {
        match self {
            PoolDst::W(rt) => A64Inst::LoadLiteral { op: LitOp::W, rt, offset },
            PoolDst::X(rt) => A64Inst::LoadLiteral { op: LitOp::X, rt, offset },
            PoolDst::S(rt) => A64Inst::LoadLiteralFp {
                size: FpMemSize::S,
                rt,
                offset,
            },
            PoolDst::D(rt) => A64Inst::LoadLiteralFp {
                size: FpMemSize::D,
                rt,
                offset,
            },
            PoolDst::Q(rt) => A64Inst::LoadLiteralFp {
                size: FpMemSize::Q,
                rt,
                offset,
            },
        }
    }
}

/// How [`Assembler::sym_addr`] materializes a symbol address.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SymAccess {
    /// `adrp + add` (`PAGE21` + `PAGEOFF12`).
    Direct,
    /// `adrp + ldr` through the GOT (`GOT_LOAD_PAGE21` + `GOT_LOAD_PAGEOFF12`).
    Got,
}

#[derive(Clone, Copy, Debug)]
enum BranchKind {
    B,
    Bl,
    BCond(Cond),
    Cbz { nonzero: bool, size: Size, rt: Gpr },
    Tbz { nonzero: bool, rt: Gpr, bit: u8 },
}

impl BranchKind {
    fn inst(self, offset: i32) -> A64Inst {
        match self {
            BranchKind::B => A64Inst::B { offset },
            BranchKind::Bl => A64Inst::Bl { offset },
            BranchKind::BCond(cond) => A64Inst::BCond { cond, offset },
            BranchKind::Cbz { nonzero, size, rt } => A64Inst::Cbz {
                nonzero,
                size,
                rt,
                offset,
            },
            BranchKind::Tbz { nonzero, rt, bit } => A64Inst::Tbz {
                nonzero,
                rt,
                bit,
                offset,
            },
        }
    }

    /// The inverted short branch used to skip the relaxed `b`.
    fn inverted(self) -> Option<BranchKind> {
        match self {
            BranchKind::B | BranchKind::Bl => None,
            BranchKind::BCond(c) => Some(BranchKind::BCond(c.invert())),
            BranchKind::Cbz { nonzero, size, rt } => Some(BranchKind::Cbz {
                nonzero: !nonzero,
                size,
                rt,
            }),
            BranchKind::Tbz { nonzero, rt, bit } => Some(BranchKind::Tbz {
                nonzero: !nonzero,
                rt,
                bit,
            }),
        }
    }

    fn range_bits(self) -> u32 {
        match self {
            BranchKind::B | BranchKind::Bl => 26,
            BranchKind::BCond(_) | BranchKind::Cbz { .. } => 19,
            BranchKind::Tbz { .. } => 14,
        }
    }
}

fn in_range(disp: i64, bits: u32) -> bool {
    let lim = 1i64 << (bits + 1);
    disp & 3 == 0 && disp >= -lim && disp < lim
}

#[derive(Clone, Debug)]
enum Item {
    Word(u32),
    /// Non-fusible instruction word (volatile loads/stores, inline asm): emits identically
    /// to `Word`, but is never combined by `peephole_pair_ldst`.
    PinnedWord(u32),
    Bind(Label),
    Branch { kind: BranchKind, target: Label },
    Adr { rd: Gpr, target: Label },
    PoolLoad { dst: PoolDst, entry: u32 },
    Reloc { word: u32, kind: RelocKind, sym: SymRef, addend: i64 },
    Abs64 { sym: SymRef, addend: i64 },
    Bytes(Vec<u8>),
    Align { align: u32 },
    JumpTable { base: Label, targets: Vec<Label> },
    Pool { entries: Vec<u32>, align: u32 },
}

#[derive(Clone, Copy, Debug)]
struct PoolEntry {
    bytes: [u8; 16],
    len: u8,
}

/// Result of [`Assembler::finish`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsmOutput {
    /// Machine code (and in-function data: literal pools, jump tables).
    pub code: Vec<u8>,
    /// External relocations, sorted by offset.
    pub relocs: Vec<ExtReloc>,
    /// Required alignment of the function start (`>= 4`; raised to 8/16 when
    /// literal pools or explicit alignment require it).
    pub align: u32,
    /// Number of branches that needed relaxation.
    pub relaxed_branches: usize,
    /// Number of literal-pool islands placed (including the final pool).
    pub pool_islands: usize,
    /// Resolved `(ir_raw, byte_offset)` pairs recorded via [`Assembler::mark_debug_inst`].
    pub debug_offsets: Vec<(u32, u32)>,
    /// Byte ranges `[start, end)` of in-function non-code data (`JumpTable`, `Pool`, `Bytes`, `Abs64`).
    pub non_code_ranges: Vec<(u32, u32)>,
    /// Resolved byte offsets of intra-function PC-relative label targets (`JumpTable` targets, `Adr`).
    pub pc_rel_targets: Vec<u32>,
    labels: Vec<Option<u32>>,
    item_offs: Vec<u32>,
}

impl AsmOutput {
    /// Final byte offset of a bound label.
    pub fn label_offset(&self, label: Label) -> Option<u32> {
        self.labels.get(label.0 as usize).copied().flatten()
    }

    /// Final byte offset at the start of item index `idx` (recorded via
    /// [`Assembler::current_item_index`]), or `code.len()` if `idx` is at/past the end.
    #[inline]
    pub fn item_offset(&self, idx: usize) -> u32 {
        self.item_offs
            .get(idx)
            .copied()
            .unwrap_or(self.code.len() as u32)
    }

    /// Relocations converted to `wz_obj` form.
    pub fn obj_relocs(&self) -> Vec<wz_obj::Relocation> {
        self.relocs.iter().map(ExtReloc::to_obj).collect()
    }

    /// Relocations converted to `wz_obj` form for the given object `format`.
    pub fn obj_relocs_for(&self, format: wz_target::ObjectFormat) -> Vec<wz_obj::Relocation> {
        self.relocs.iter().map(|r| r.to_obj_for(format)).collect()
    }
}

/// Reusable per-worker scratch buffers for [`Assembler`] and [`Assembler::finish_with_scratch`].
#[derive(Clone, Debug)]
pub struct AsmScratch {
    pub(crate) asm: Assembler,
    relaxed: Vec<bool>,
    label_offs: Vec<Option<u32>>,
    entry_offs: Vec<u32>,
    item_offs: Vec<u32>,
}

impl Default for AsmScratch {
    fn default() -> Self {
        Self {
            asm: Assembler::new(),
            relaxed: Vec::new(),
            label_offs: Vec::new(),
            entry_offs: Vec::new(),
            item_offs: Vec::new(),
        }
    }
}

impl AsmScratch {
    /// Creates an empty reusable assembler scratch buffer set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Recycles `AsmOutput`'s internal `labels` and `item_offs` buffers back into `self`
    /// once all label/item offsets have been resolved.
    pub fn recycle_output(&mut self, out: &mut AsmOutput) {
        out.labels.clear();
        self.label_offs = core::mem::take(&mut out.labels);
        out.item_offs.clear();
        self.item_offs = core::mem::take(&mut out.item_offs);
    }
}

/// Per-function AArch64 assembler.
#[derive(Clone, Debug, Default)]
pub struct Assembler {
    items: Vec<Item>,
    labels: u32,
    bound: Vec<bool>,
    entries: Vec<PoolEntry>,
    pending: Vec<u32>,
    pending_map: FxHashMap<(u8, [u8; 16]), u32>,
    pending_since: u32,
    pending_bytes: u32,
    nominal: u32,
    align: u32,
    pool_islands: usize,
    debug_anchors: Vec<(u32, u32)>,
    pin_emits: bool,
}

impl Assembler {
    /// Creates an empty assembler.
    pub fn new() -> Assembler {
        Assembler {
            align: 4,
            ..Assembler::default()
        }
    }

    /// Resets the assembler for reuse on another function while keeping heap capacities.
    pub fn reset(&mut self) {
        self.items.clear();
        self.labels = 0;
        self.bound.clear();
        self.entries.clear();
        self.pending.clear();
        self.pending_map.clear();
        self.pending_since = 0;
        self.pending_bytes = 0;
        self.nominal = 0;
        self.align = 4;
        self.pool_islands = 0;
        self.debug_anchors.clear();
        self.pin_emits = false;
    }

    /// Creates a new, unbound label.
    pub fn new_label(&mut self) -> Label {
        let l = Label(self.labels);
        self.labels += 1;
        self.bound.push(false);
        l
    }

    /// Returns the index of the next item to be appended (resolved after [`Self::finish`]
    /// via [`AsmOutput::item_offset`], avoiding `Item::Bind` allocations for debug anchors).
    #[inline]
    pub fn current_item_index(&self) -> usize {
        self.items.len()
    }

    /// Binds `label` to the current position.
    ///
    /// # Panics
    /// Panics if the label was already bound.
    pub fn bind(&mut self, label: Label) {
        let slot = &mut self.bound[label.0 as usize];
        assert!(!*slot, "label {} bound twice", label.0);
        *slot = true;
        self.items.push(Item::Bind(label));
    }

    /// Records a debug instruction anchor `(item_idx, ir_raw)` at the current position
    /// without allocating a [`Label`] or pushing an `Item::Bind` into the relaxation
    /// stream. Resolved in O(1) amortized time during [`Assembler::finish`].
    pub fn mark_debug_inst(&mut self, ir_raw: u32) {
        let idx = self.items.len() as u32;
        if let Some(last) = self.debug_anchors.last_mut()
            && last.0 == idx
        {
            last.1 = ir_raw;
        } else {
            self.debug_anchors.push((idx, ir_raw));
        }
    }

    /// Approximate current offset (before relaxation / pool padding).
    pub fn nominal_offset(&self) -> u32 {
        self.nominal
    }

    fn push(&mut self, item: Item, nominal: u32) {
        self.items.push(item);
        self.nominal += nominal;
    }

    /// Controls whether subsequent `emit`/`emit_word` calls emit `Item::PinnedWord`
    /// (preventing `peephole_pair_ldst` from fusing volatile or inline-asm instructions).
    pub fn set_pin_emits(&mut self, pinned: bool) {
        self.pin_emits = pinned;
    }

    /// Returns whether subsequent `emit`/`emit_word` calls emit `Item::PinnedWord`.
    pub fn is_pinned(&self) -> bool {
        self.pin_emits
    }

    /// Emits a fully-resolved instruction.
    pub fn emit(&mut self, inst: A64Inst) {
        let w = encode(&inst);
        let item = if self.pin_emits {
            Item::PinnedWord(w)
        } else {
            Item::Word(w)
        };
        self.push(item, 4);
        if inst.is_unconditional_terminator() {
            self.after_terminator();
        } else {
            self.check_pool_hard();
        }
    }

    /// Emits a fully-resolved instruction as a non-fusible `Item::PinnedWord`.
    pub fn emit_pinned(&mut self, inst: A64Inst) {
        self.push(Item::PinnedWord(encode(&inst)), 4);
        if inst.is_unconditional_terminator() {
            self.after_terminator();
        } else {
            self.check_pool_hard();
        }
    }

    /// Emits a sequence of instructions.
    pub fn emit_all(&mut self, insts: &[A64Inst]) {
        for &i in insts {
            self.emit(i);
        }
    }

    /// Emits a raw instruction word.
    pub fn emit_word(&mut self, word: u32) {
        let item = if self.pin_emits {
            Item::PinnedWord(word)
        } else {
            Item::Word(word)
        };
        self.push(item, 4);
        self.check_pool_hard();
    }

    fn branch(&mut self, kind: BranchKind, target: Label) {
        self.push(Item::Branch { kind, target }, 4);
        if matches!(kind, BranchKind::B) {
            self.after_terminator();
        } else {
            self.check_pool_hard();
        }
    }

    /// `b label`.
    pub fn b(&mut self, target: Label) {
        self.branch(BranchKind::B, target);
    }

    /// `bl label` (intra-function call, e.g. to an outlined block).
    pub fn bl(&mut self, target: Label) {
        self.branch(BranchKind::Bl, target);
    }

    /// `b.cond label` (relaxed if out of range). `Al` emits a plain `b`.
    pub fn b_cond(&mut self, cond: Cond, target: Label) {
        match cond {
            Cond::Al | Cond::Nv => self.branch(BranchKind::B, target),
            _ => self.branch(BranchKind::BCond(cond), target),
        }
    }

    /// `cbz rt, label`.
    pub fn cbz(&mut self, size: Size, rt: Gpr, target: Label) {
        self.branch(BranchKind::Cbz { nonzero: false, size, rt }, target);
    }

    /// `cbnz rt, label`.
    pub fn cbnz(&mut self, size: Size, rt: Gpr, target: Label) {
        self.branch(BranchKind::Cbz { nonzero: true, size, rt }, target);
    }

    /// `tbz rt, #bit, label`.
    pub fn tbz(&mut self, rt: Gpr, bit: u8, target: Label) {
        self.branch(BranchKind::Tbz { nonzero: false, rt, bit }, target);
    }

    /// `tbnz rt, #bit, label`.
    pub fn tbnz(&mut self, rt: Gpr, bit: u8, target: Label) {
        self.branch(BranchKind::Tbz { nonzero: true, rt, bit }, target);
    }

    /// `adr rd, label` (`±1 MiB`, not relaxed).
    pub fn adr(&mut self, rd: Gpr, target: Label) {
        self.push(Item::Adr { rd, target }, 4);
        self.check_pool_hard();
    }

    /// Loads a constant from the function's literal pool:
    /// `ldr <dst>, =value`. Only the low `4/8/16` bytes of `value` are used
    /// according to `dst`. Identical pending constants are shared.
    pub fn load_literal(&mut self, dst: PoolDst, value: u128) {
        let len = dst.len();
        let mut bytes = [0u8; 16];
        bytes[..len as usize].copy_from_slice(&value.to_le_bytes()[..len as usize]);
        let entry = match self.pending_map.get(&(len, bytes)) {
            Some(&e) => e,
            None => {
                let e = self.entries.len() as u32;
                self.entries.push(PoolEntry { bytes, len });
                if self.pending.is_empty() {
                    self.pending_since = self.nominal;
                }
                self.pending.push(e);
                self.pending_map.insert((len, bytes), e);
                self.pending_bytes += u32::from(len);
                e
            }
        };
        self.push(Item::PoolLoad { dst, entry }, 4);
        self.check_pool_hard();
    }

    /// Places all pending literals here. The caller guarantees this point is
    /// unreachable by fall-through (e.g. right after `ret`/`b`).
    pub fn emit_literal_pool(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let mut entries = core::mem::take(&mut self.pending);
        // Largest first: naturally aligned without per-entry padding.
        entries.sort_by_key(|&e| (core::cmp::Reverse(self.entries[e as usize].len), e));
        let align = u32::from(self.entries[entries[0] as usize].len).max(4);
        self.align = self.align.max(align);
        let nominal = self.pending_bytes + (align - 4);
        self.pending_map.clear();
        self.pending_bytes = 0;
        self.pool_islands += 1;
        self.push(Item::Pool { entries, align }, nominal);
    }

    fn pending_distance(&self) -> u32 {
        if self.pending.is_empty() {
            0
        } else {
            self.nominal - self.pending_since + self.pending_bytes
        }
    }

    fn after_terminator(&mut self) {
        if self.pending_distance() >= POOL_SOFT_DISTANCE {
            self.emit_literal_pool();
        }
    }

    fn check_pool_hard(&mut self) {
        if self.pending_distance() >= POOL_HARD_DISTANCE {
            let skip = self.new_label();
            self.push(Item::Branch {
                kind: BranchKind::B,
                target: skip,
            }, 4);
            self.emit_literal_pool();
            self.bind(skip);
        }
    }

    /// Aligns the next item to `align` bytes (power of two, `>= 4`), padding
    /// with `nop`s; raises the function alignment accordingly.
    pub fn align(&mut self, align: u32) {
        assert!(align.is_power_of_two() && align >= 4, "alignment must be a power of two >= 4");
        self.align = self.align.max(align);
        self.push(Item::Align { align }, align - 4);
    }

    /// Emits raw data bytes into the instruction stream (caller ensures it is
    /// not executed and that following instructions stay 4-byte aligned).
    pub fn emit_bytes(&mut self, bytes: &[u8]) {
        self.push(Item::Bytes(bytes.to_vec()), bytes.len() as u32);
    }

    /// Emits an 8-byte absolute pointer to `sym + addend` (`Abs64`).
    pub fn emit_abs64(&mut self, sym: SymRef, addend: i64) {
        self.push(Item::Abs64 { sym, addend }, 8);
    }

    /// Emits `inst` (whose relocated immediate field should be zero) with an
    /// external relocation at its offset.
    pub fn emit_reloc(&mut self, inst: A64Inst, kind: RelocKind, sym: SymRef, addend: i64) {
        self.push(
            Item::Reloc {
                word: encode(&inst),
                kind,
                sym,
                addend,
            },
            4,
        );
        if inst.is_unconditional_terminator() {
            self.after_terminator();
        } else {
            self.check_pool_hard();
        }
    }

    /// `bl sym` (`Call26`).
    pub fn bl_sym(&mut self, sym: SymRef, addend: i64) {
        self.emit_reloc(A64Inst::Bl { offset: 0 }, RelocKind::Call26, sym, addend);
    }

    /// `bl sym` bounded by exact `(start, end)` labels covering only the 4-byte call instruction
    /// (preventing any literal-pool island from being inserted between `start` and `end`).
    pub fn bl_sym_span(&mut self, sym: SymRef, addend: i64) -> (Label, Label) {
        let start = self.new_label();
        let end = self.new_label();
        self.bind(start);
        self.push(
            Item::Reloc {
                word: encode(&A64Inst::Bl { offset: 0 }),
                kind: RelocKind::Call26,
                sym,
                addend,
            },
            4,
        );
        self.bind(end);
        self.check_pool_hard();
        (start, end)
    }

    /// Emits `inst` bounded by exact `(start, end)` labels covering only its 4 bytes.
    pub fn emit_span(&mut self, inst: A64Inst) -> (Label, Label) {
        let start = self.new_label();
        let end = self.new_label();
        self.bind(start);
        self.push(Item::Word(encode(&inst)), 4);
        self.bind(end);
        if inst.is_unconditional_terminator() {
            self.after_terminator();
        } else {
            self.check_pool_hard();
        }
        (start, end)
    }

    /// `b sym` — tail call (`Branch26`).
    pub fn b_sym(&mut self, sym: SymRef, addend: i64) {
        self.emit_reloc(A64Inst::B { offset: 0 }, RelocKind::Branch26, sym, addend);
    }

    /// `adrp rd, sym@PAGE`.
    pub fn adrp_sym(&mut self, rd: Gpr, sym: SymRef, addend: i64) {
        self.emit_reloc(A64Inst::Adrp { rd, pages: 0 }, RelocKind::Page21, sym, addend);
    }

    /// `add rd, rn, sym@PAGEOFF`.
    pub fn add_pageoff(&mut self, rd: Gpr, rn: Gpr, sym: SymRef, addend: i64) {
        self.emit_reloc(A64Inst::add_imm(AddSubOp::Add, Size::X, rd, rn, 0), RelocKind::PageOff12, sym, addend);
    }

    /// Integer load/store `[rn, sym@PAGEOFF]` with the size-matched
    /// `PageOff12LdSt*` relocation.
    pub fn ldst_pageoff(&mut self, op: LdStOp, rt: Gpr, rn: Gpr, sym: SymRef, addend: i64) {
        self.emit_reloc(
            A64Inst::LoadStore {
                op,
                rt,
                rn,
                mode: AddrMode::Scaled(0),
            },
            RelocKind::pageoff_ldst(op.log2()),
            sym,
            addend,
        );
    }

    /// SIMD&FP load/store `[rn, sym@PAGEOFF]`.
    pub fn ldst_fp_pageoff(&mut self, load: bool, size: FpMemSize, rt: VReg, rn: Gpr, sym: SymRef, addend: i64) {
        self.emit_reloc(
            A64Inst::LoadStoreFp {
                load,
                size,
                rt,
                rn,
                mode: AddrMode::Scaled(0),
            },
            RelocKind::pageoff_ldst(size.log2()),
            sym,
            addend,
        );
    }

    /// Materializes the address of `sym + addend` into `rd`.
    pub fn sym_addr(&mut self, rd: Gpr, sym: SymRef, addend: i64, access: SymAccess) {
        match access {
            SymAccess::Direct => {
                self.adrp_sym(rd, sym, addend);
                self.add_pageoff(rd, rd, sym, addend);
            }
            SymAccess::Got => {
                debug_assert_eq!(addend, 0, "GOT loads take no addend; add it afterwards");
                self.emit_reloc(A64Inst::Adrp { rd, pages: 0 }, RelocKind::GotLoadPage21, sym, 0);
                self.emit_reloc(
                    A64Inst::LoadStore {
                        op: LdStOp::LdrX,
                        rt: rd,
                        rn: rd,
                        mode: AddrMode::Scaled(0),
                    },
                    RelocKind::GotLoadPageOff12,
                    sym,
                    0,
                );
            }
        }
    }

    /// Darwin thread-local variable access: leaves the address of `sym` in
    /// `x0` (`adrp x0, sym@TLVPPAGE; ldr x0, [x0, sym@TLVPPAGEOFF];
    /// ldr x8, [x0]; blr x8`). Clobbers `x0`, `x8`, `x16`, `x17`, `x30`, NZCV.
    pub fn tlv_addr(&mut self, sym: SymRef) {
        let x0 = Gpr::new(0);
        let x8 = Gpr::new(8);
        self.emit_reloc(A64Inst::Adrp { rd: x0, pages: 0 }, RelocKind::TlvpLoadPage21, sym, 0);
        self.emit_reloc(
            A64Inst::LoadStore {
                op: LdStOp::LdrX,
                rt: x0,
                rn: x0,
                mode: AddrMode::Scaled(0),
            },
            RelocKind::TlvpLoadPageOff12,
            sym,
            0,
        );
        self.emit(A64Inst::LoadStore {
            op: LdStOp::LdrX,
            rt: x8,
            rn: x0,
            mode: AddrMode::Scaled(0),
        });
        self.emit(A64Inst::Blr { rn: x8 });
    }

    /// Linux ELF64 Local-Exec TLS access:
    /// `mrs rd, tpidr_el0; add rd, rd, :tprel_hi12:sym, lsl #12; add rd, rd, :tprel_lo12_nc:sym`.
    pub fn tls_elf_le(&mut self, rd: Gpr, sym: SymRef) {
        self.emit(A64Inst::Mrs {
            rt: rd,
            reg: super::inst::SysReg::TpidrEl0,
        });
        self.emit_reloc(
            A64Inst::AddSubImm {
                op: AddSubOp::Add,
                size: Size::X,
                rd,
                rn: rd,
                imm12: 0,
                lsl12: true,
            },
            RelocKind::TlsLeHi12,
            sym,
            0,
        );
        self.emit_reloc(
            A64Inst::add_imm(AddSubOp::Add, Size::X, rd, rd, 0),
            RelocKind::TlsLeLo12,
            sym,
            0,
        );
    }

    /// Linux ELF64 Initial-Exec TLS access:
    /// `mrs rd, tpidr_el0; adrp tmp, :gottprel:sym; ldr tmp, [tmp, :gottprel_lo12:sym]; add rd, rd, tmp`.
    pub fn tls_elf_ie(&mut self, rd: Gpr, tmp: Gpr, sym: SymRef) {
        self.emit(A64Inst::Mrs {
            rt: rd,
            reg: super::inst::SysReg::TpidrEl0,
        });
        self.emit_reloc(A64Inst::Adrp { rd: tmp, pages: 0 }, RelocKind::TlsIePage21, sym, 0);
        self.emit_reloc(
            A64Inst::LoadStore {
                op: LdStOp::LdrX,
                rt: tmp,
                rn: tmp,
                mode: AddrMode::Scaled(0),
            },
            RelocKind::TlsIePageOff12,
            sym,
            0,
        );
        self.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, rd, rd, tmp));
    }

    /// Emits a jump-table dispatch on the 64-bit `index` (already
    /// bounds-checked by the caller) followed by the table itself:
    ///
    /// ```text
    ///     adr   t1, table
    ///     ldrsw t2, [t1, index, lsl #2]
    ///     add   t1, t1, t2
    ///     br    t1
    /// table:
    ///     .word target_i - table   (for each target)
    /// ```
    ///
    /// Entries are resolved at layout time (no relocations). `t1`/`t2` are
    /// scratch registers (typically `x16`/`x17`) distinct from `index`.
    pub fn jump_table(&mut self, index: Gpr, t1: Gpr, t2: Gpr, targets: &[Label]) {
        let table = self.new_label();
        self.adr(t1, table);
        self.emit(A64Inst::LoadStore {
            op: LdStOp::Ldrsw,
            rt: t2,
            rn: t1,
            mode: AddrMode::Reg {
                rm: index,
                extend: RegExtend::Lsl,
                shifted: true,
            },
        });
        self.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, t1, t1, t2));
        self.push(Item::Word(encode(&A64Inst::Br { rn: t1 })), 4);
        self.bind(table);
        self.push(
            Item::JumpTable {
                base: table,
                targets: targets.to_vec(),
            },
            4 * targets.len() as u32,
        );
        self.after_terminator();
    }

    /// Computes item offsets for the current relaxation state.
    fn layout(&self, relaxed: &[bool], label_offs: &mut [Option<u32>], entry_offs: &mut [u32], item_offs: &mut Vec<u32>) -> u32 {
        item_offs.clear();
        let mut off = 0u32;
        for (i, item) in self.items.iter().enumerate() {
            item_offs.push(off);
            off += match item {
                Item::Word(_)
                | Item::PinnedWord(_)
                | Item::Adr { .. }
                | Item::PoolLoad { .. }
                | Item::Reloc { .. } => 4,
                Item::Branch { .. } => {
                    if !relaxed.is_empty() && relaxed[i] {
                        8
                    } else {
                        4
                    }
                }
                Item::Bind(l) => {
                    label_offs[l.0 as usize] = Some(off);
                    0
                }
                Item::Abs64 { .. } => 8,
                Item::Bytes(b) => b.len() as u32,
                Item::Align { align } => (align - off % align) % align,
                Item::JumpTable { targets, .. } => 4 * targets.len() as u32,
                Item::Pool { entries, align } => {
                    let pad = (align - off % align) % align;
                    let mut p = off + pad;
                    for &e in entries {
                        entry_offs[e as usize] = p;
                        p += u32::from(self.entries[e as usize].len);
                    }
                    p - off
                }
            };
        }
        off
    }

    /// Lays out, relaxes and encodes the function.
    pub fn finish(mut self) -> Result<AsmOutput, AsmError> {
        let mut scratch = AsmScratch::default();
        self.finish_with_scratch(&mut scratch)
    }

    /// Lays out, relaxes and encodes the function using reusable scratch buffers.
    pub fn finish_with_scratch(&mut self, scratch: &mut AsmScratch) -> Result<AsmOutput, AsmError> {
        // Remaining literals go at the end.
        self.emit_literal_pool();

        let n = self.items.len();
        scratch.relaxed.clear();
        scratch.label_offs.clear();
        scratch.label_offs.resize(self.labels as usize, None);
        scratch.entry_offs.clear();
        scratch.entry_offs.resize(self.entries.len(), 0);
        scratch.item_offs.clear();
        if scratch.item_offs.capacity() < n {
            scratch.item_offs.reserve(n - scratch.item_offs.len());
        }

        // Unbound-label check.
        for item in &self.items {
            let check = |l: &Label| -> Result<(), AsmError> {
                if self.bound[l.0 as usize] { Ok(()) } else { Err(AsmError::UnboundLabel(*l)) }
            };
            match item {
                Item::Branch { target, .. } | Item::Adr { target, .. } => check(target)?,
                Item::JumpTable { base, targets } => {
                    check(base)?;
                    for t in targets {
                        check(t)?;
                    }
                }
                _ => {}
            }
        }

        // Iterative fixed-point relaxation (monotone: only ever relaxes).
        // When `total < 32 KiB`, even the shortest branch (`Tbz`, ±32 KiB) is guaranteed
        // in-range, so the first layout pass is already the fixed point (skip allocating/zeroing `relaxed`).
        let mut total;
        loop {
            total = self.layout(
                &scratch.relaxed,
                &mut scratch.label_offs,
                &mut scratch.entry_offs,
                &mut scratch.item_offs,
            );
            if total < 32 * 1024 {
                break;
            }
            if scratch.relaxed.is_empty() {
                scratch.relaxed.resize(n, false);
            }
            let mut changed = false;
            for (i, item) in self.items.iter().enumerate() {
                if let Item::Branch { kind, target } = item
                    && !scratch.relaxed[i]
                    && kind.inverted().is_some()
                {
                    let disp = i64::from(scratch.label_offs[target.0 as usize].unwrap())
                        - i64::from(scratch.item_offs[i]);
                    if !in_range(disp, kind.range_bits()) {
                        scratch.relaxed[i] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let relaxed = &scratch.relaxed;
        let label_offs = &scratch.label_offs;
        let entry_offs = &scratch.entry_offs;
        let item_offs = &scratch.item_offs;

        let mut code = Vec::with_capacity(total as usize);
        let mut relocs = Vec::new();
        let mut non_code_ranges = Vec::new();
        let mut pc_rel_targets = Vec::new();
        let mut debug_offsets: Vec<(u32, u32)> = Vec::with_capacity(self.debug_anchors.len());
        let mut da_idx = 0usize;
        let put = |code: &mut Vec<u8>, w: u32| code.extend_from_slice(&w.to_le_bytes());
        for (i, item) in self.items.iter().enumerate() {
            let off = item_offs[i];
            while da_idx < self.debug_anchors.len() && self.debug_anchors[da_idx].0 == i as u32 {
                let ir_raw = self.debug_anchors[da_idx].1;
                if let Some(last) = debug_offsets.last_mut()
                    && last.1 == off
                {
                    last.0 = ir_raw;
                } else {
                    debug_offsets.push((ir_raw, off));
                }
                da_idx += 1;
            }
            debug_assert_eq!(code.len() as u32, off);
            match item {
                Item::Word(w) | Item::PinnedWord(w) => put(&mut code, *w),
                Item::Bind(_) => {}
                Item::Branch { kind, target } => {
                    let t = i64::from(label_offs[target.0 as usize].unwrap());
                    let is_relaxed = !relaxed.is_empty() && relaxed[i];
                    let (first, b_at) = if is_relaxed {
                        let inv = kind.inverted().unwrap();
                        put(&mut code, encode(&inv.inst(8)));
                        (false, off + 4)
                    } else {
                        (true, off)
                    };
                    let disp = t - i64::from(b_at);
                    let k = if first { *kind } else { BranchKind::B };
                    let what = if first { "branch" } else { "relaxed branch" };
                    let word = try_encode(&k.inst(disp as i32))
                        .ok()
                        .filter(|_| i32::try_from(disp).is_ok())
                        .ok_or(AsmError::OutOfRange {
                            what,
                            offset: b_at,
                            displacement: disp,
                        })?;
                    put(&mut code, word);
                }
                Item::Adr { rd, target } => {
                    let t_off = label_offs[target.0 as usize].unwrap();
                    pc_rel_targets.push(t_off);
                    let disp = i64::from(t_off) - i64::from(off);
                    let word = try_encode(&A64Inst::Adr {
                        rd: *rd,
                        offset: disp as i32,
                    })
                    .map_err(|_| AsmError::OutOfRange {
                        what: "adr",
                        offset: off,
                        displacement: disp,
                    })?;
                    put(&mut code, word);
                }
                Item::PoolLoad { dst, entry } => {
                    let disp = i64::from(entry_offs[*entry as usize]) - i64::from(off);
                    let word = try_encode(&dst.inst(disp as i32)).map_err(|_| AsmError::OutOfRange {
                        what: "literal load",
                        offset: off,
                        displacement: disp,
                    })?;
                    put(&mut code, word);
                }
                Item::Reloc { word, kind, sym, addend } => {
                    relocs.push(ExtReloc {
                        offset: off,
                        kind: *kind,
                        symbol: *sym,
                        addend: *addend,
                    });
                    put(&mut code, *word);
                }
                Item::Abs64 { sym, addend } => {
                    relocs.push(ExtReloc {
                        offset: off,
                        kind: RelocKind::Abs64,
                        symbol: *sym,
                        addend: *addend,
                    });
                    non_code_ranges.push((off, off + 8));
                    code.extend_from_slice(&[0; 8]);
                }
                Item::Bytes(b) => {
                    if !b.is_empty() {
                        non_code_ranges.push((off, off + b.len() as u32));
                    }
                    code.extend_from_slice(b);
                }
                Item::Align { align } => {
                    let pad = (align - off % align) % align;
                    let nop = encode(&A64Inst::Nop);
                    let mut p = 0;
                    while p + 4 <= pad && off.is_multiple_of(4) {
                        put(&mut code, nop);
                        p += 4;
                    }
                    code.resize(code.len() + (pad - p) as usize, 0);
                }
                Item::JumpTable { base, targets } => {
                    let b = i64::from(label_offs[base.0 as usize].unwrap());
                    if !targets.is_empty() {
                        non_code_ranges.push((off, off + 4 * targets.len() as u32));
                    }
                    for t in targets {
                        let t_off = label_offs[t.0 as usize].unwrap();
                        pc_rel_targets.push(t_off);
                        let d = i64::from(t_off) - b;
                        put(&mut code, d as i32 as u32);
                    }
                }
                Item::Pool { entries, align } => {
                    let pad = (align - off % align) % align;
                    code.resize(code.len() + pad as usize, 0);
                    let mut end_pool = off + pad;
                    for &e in entries {
                        let pe = &self.entries[e as usize];
                        code.extend_from_slice(&pe.bytes[..pe.len as usize]);
                        end_pool += u32::from(pe.len);
                    }
                    if end_pool > off {
                        non_code_ranges.push((off, end_pool));
                    }
                }
            }
        }
        let end_off = code.len() as u32;
        while da_idx < self.debug_anchors.len() {
            let ir_raw = self.debug_anchors[da_idx].1;
            if let Some(last) = debug_offsets.last_mut()
                && last.1 == end_off
            {
                last.0 = ir_raw;
            } else {
                debug_offsets.push((ir_raw, end_off));
            }
            da_idx += 1;
        }
        debug_assert_eq!(code.len() as u32, total);
        if relocs.len() > 1
            && !relocs
                .windows(2)
                .all(|w| (w[0].offset, w[0].kind) <= (w[1].offset, w[1].kind))
        {
            relocs.sort_by_key(|r| (r.offset, r.kind));
        }
        if pc_rel_targets.len() > 1 {
            pc_rel_targets.sort_unstable();
            pc_rel_targets.dedup();
        }
        let relaxed_branches = if scratch.relaxed.is_empty() {
            0
        } else {
            scratch.relaxed.iter().filter(|&&r| r).count()
        };
        Ok(AsmOutput {
            code,
            relocs,
            align: self.align,
            relaxed_branches,
            pool_islands: self.pool_islands,
            debug_offsets,
            non_code_ranges,
            pc_rel_targets,
            labels: core::mem::take(&mut scratch.label_offs),
            item_offs: core::mem::take(&mut scratch.item_offs),
        })
    }

    /// Post-regalloc peephole pass that fuses strictly adjacent 64-bit/32-bit GPR or
    /// 32/64/128-bit FP/SIMD (`s`/`d`/`q`) `ldr`/`str`/`ldur`/`stur` instructions sharing
    /// the same base register and consecutive aligned offsets into a single `ldp`/`stp`.
    ///
    /// Soundness invariants:
    /// - Never fuses across labels (`Item::Bind`), branches, relocations, `PinnedWord`, or any other instruction.
    /// - For `ldp`: rejects `rt1 == rt2` (architecturally UNPREDICTABLE on AArch64).
    /// - For GPR `ldp`: rejects `rt1 == rn` (when `rn != SP`) in forward order, and `rt1 == rn || rt2 == rn`
    ///   in reversed order, so the base register is never clobbered before the second load.
    /// - Enforces signed 7-bit scaled offset bounds (`[-256, 252]` for 32-bit, `[-512, 504]` for 64-bit,
    ///   `[-1024, 1008]` for 128-bit).
    /// - Never fuses any instruction starting at byte offset `< min_byte_offset`.
    /// - Zero heap allocations (compacts `self.items` and `self.debug_anchors` in place).
    pub fn peephole_pair_ldst(&mut self, min_byte_offset: usize) {
        let n = self.items.len();
        if n < 2 {
            return;
        }
        // Zero-allocation fast pre-scan: return immediately if no eligible pair exists.
        let mut byte_off = 0usize;
        let mut first_fuse: Option<(usize, u32)> = None;
        for i in 0..n {
            if byte_off >= min_byte_offset
                && i + 1 < n
                && let (Item::Word(w1), Item::Word(w2)) = (&self.items[i], &self.items[i + 1])
                && let Some(fused) = try_pair_ldst(*w1, *w2)
            {
                first_fuse = Some((i, fused));
                break;
            }
            byte_off += item_byte_len(byte_off, &self.items[i], &self.entries);
        }
        let Some((first_i, first_word)) = first_fuse else {
            return;
        };

        let mut da_read = self.debug_anchors.partition_point(|a| (a.0 as usize) < first_i);
        let mut da_write = da_read;
        let mut write_idx = first_i;
        let mut read_idx = first_i;

        // First fused pair at `first_i`, `first_i + 1`.
        drain_anchors_to(
            &mut self.debug_anchors,
            &mut da_read,
            &mut da_write,
            (first_i + 1) as u32,
            write_idx as u32,
        );
        self.items[write_idx] = Item::Word(first_word);
        write_idx += 1;
        read_idx += 2;

        while read_idx < n {
            let fused_opt = if read_idx + 1 < n
                && let (Item::Word(w1), Item::Word(w2)) =
                    (&self.items[read_idx], &self.items[read_idx + 1])
            {
                try_pair_ldst(*w1, *w2)
            } else {
                None
            };
            if let Some(fused) = fused_opt {
                drain_anchors_to(
                    &mut self.debug_anchors,
                    &mut da_read,
                    &mut da_write,
                    (read_idx + 1) as u32,
                    write_idx as u32,
                );
                self.items[write_idx] = Item::Word(fused);
                write_idx += 1;
                read_idx += 2;
            } else {
                drain_anchors_to(
                    &mut self.debug_anchors,
                    &mut da_read,
                    &mut da_write,
                    read_idx as u32,
                    write_idx as u32,
                );
                if write_idx != read_idx {
                    self.items.swap(write_idx, read_idx);
                }
                write_idx += 1;
                read_idx += 1;
            }
        }
        drain_anchors_to(
            &mut self.debug_anchors,
            &mut da_read,
            &mut da_write,
            u32::MAX,
            write_idx as u32,
        );
        self.debug_anchors.truncate(da_write);
        self.items.truncate(write_idx);
    }

    /// Post-regalloc peephole pass fusing adjacent `Item::Word`
    /// `ushr vT.{8h|4s|2d}, vN, #s` + `xtn vD.{8b|4h|2s}, vT` into 1-instruction
    /// `shrn vD.{8b|4h|2s}, vN, #s`.
    ///
    /// Soundness invariants:
    /// - Both items must be `Item::Word` (never crosses labels, relocations, or `PinnedWord`).
    /// - `q_ushr == 1 && q_xtn == 0`, with matching halving element width (`8h->8b`, `4s->4h`, `2d->2s`).
    /// - `rd_ushr == rn_xtn && rd_xtn == rd_ushr` (intermediate `vT` is overwritten and dead).
    /// - `1 <= shift <= out_bits` (`1..=8` for `8b`, `1..=16` for `4h`, `1..=32` for `2s`).
    /// - Remaps `debug_anchors` identically to [`Self::peephole_pair_ldst`].
    pub fn peephole_ushr_xtn_to_shrn(&mut self) {
        if self.items.len() < 2 {
            return;
        }
        #[inline]
        fn decode_ushr_q1(w: u32) -> Option<(u8, u8, u8, u32, VArr, u32)> {
            // `ushr` (vector shift by immediate): `0 Q=1 U=1 011110 immh:immb 00000 1 Rn Rd`
            if (w & 0xFF80_FC00) != 0x6F00_0400 {
                return None;
            }
            let immhb = (w >> 16) & 0x7f;
            let rn = ((w >> 5) & 0x1f) as u8;
            let rd = (w & 0x1f) as u8;
            let (src_size, shift, dst_arr, out_bits) = if (immhb & 0x40) != 0 {
                (3u8, 128 - immhb, VArr::S2, 32u32)
            } else if (immhb & 0x20) != 0 {
                (2u8, 64 - immhb, VArr::H4, 16u32)
            } else if (immhb & 0x10) != 0 {
                (1u8, 32 - immhb, VArr::B8, 8u32)
            } else {
                return None;
            };
            if shift == 0 || shift > out_bits {
                return None;
            }
            Some((rd, rn, src_size, shift, dst_arr, out_bits))
        }
        #[inline]
        fn decode_xtn_q0(w: u32) -> Option<(u8, u8, u8)> {
            // `xtn` (two-reg misc, Q=0, U=0, opcode=0b10010): `0 0 0 01110 size 100001 0010 10 Rn Rd`
            if (w & 0xFF3F_FC00) != 0x0E21_2800 {
                return None;
            }
            let dst_size = ((w >> 22) & 0x3) as u8;
            if dst_size >= 3 {
                return None;
            }
            let rn = ((w >> 5) & 0x1f) as u8;
            let rd = (w & 0x1f) as u8;
            Some((rd, rn, dst_size))
        }

        let n = self.items.len();
        let mut new_items: Vec<Item> = Vec::with_capacity(n);
        let has_anchors = !self.debug_anchors.is_empty();
        let mut idx_map: Vec<u32> = if has_anchors { vec![0; n + 1] } else { Vec::new() };
        let mut i = 0usize;
        let mut fused_any = false;

        while i < n {
            if has_anchors {
                idx_map[i] = new_items.len() as u32;
            }
            if i + 1 < n
                && let (Item::Word(w1), Item::Word(w2)) = (&self.items[i], &self.items[i + 1])
                && let Some((rd_ushr, rn_ushr, src_size, shift, dst_arr, out_bits)) =
                    decode_ushr_q1(*w1)
                && let Some((rd_xtn, rn_xtn, dst_size)) = decode_xtn_q0(*w2)
                && src_size == dst_size + 1
                && rd_ushr == rn_xtn
                && rd_xtn == rd_ushr
                && (1..=out_bits).contains(&shift)
            {
                if has_anchors {
                    idx_map[i + 1] = new_items.len() as u32;
                }
                let shrn = A64Inst::VecShiftImm {
                    op: crate::enc::inst::VecShiftOp::Shrn,
                    arr: dst_arr,
                    rd: VReg::new(rd_xtn),
                    rn: VReg::new(rn_ushr),
                    shift: shift as u8,
                };
                new_items.push(Item::Word(encode(&shrn)));
                fused_any = true;
                i += 2;
                continue;
            }
            new_items.push(self.items[i].clone());
            i += 1;
        }
        if !fused_any {
            return;
        }
        if has_anchors {
            idx_map[n] = new_items.len() as u32;
            let mut remapped: Vec<(u32, u32)> = Vec::with_capacity(self.debug_anchors.len());
            for &(old_idx, ir_raw) in &self.debug_anchors {
                let new_idx = idx_map[(old_idx as usize).min(n)];
                if let Some(last) = remapped.last_mut()
                    && last.0 == new_idx
                {
                    last.1 = ir_raw;
                } else {
                    remapped.push((new_idx, ir_raw));
                }
            }
            self.debug_anchors = remapped;
        }
        self.items = new_items;
    }

    /// Eliminates redundant `tst`/`ands`/`and x, #0x8888_8888_8888_8888` when `xN` came from
    /// `fmov xN, dT` of `shrn vT.8b, vM.8h, #4` narrowing a known `0x00`/`0xFF` vector
    /// comparison mask (every nibble is guaranteed `0x0` or `0xF`).
    ///
    /// - `tst xN, #0x8888...; b.eq/b.ne target` -> `cbz/cbnz xN, target` whenever NZCV flags
    ///   are dead on fallthrough (either immediately at a block boundary / `b` or before any
    ///   flag reader prior to a flag writer / call / return).
    /// - `ands xD, xN, #0x8888...; b.eq/b.ne target` -> `cbz/cbnz xN, target` when flags are
    ///   dead on fallthrough, `xD` is dead (or equals `xN`) on the zero path, and `xD` is
    ///   either dead or consumed solely by `rbit xM, xD; clz xK, xM; lsr xK, xK, #2` on the
    ///   non-zero path (since `(ctz(x) >> 2) == (ctz(x & 0x8888...) >> 2)` for `0x0`/`0xF`
    ///   nibbles).
    /// - Standalone `and`/`ands xD, xN, #0x8888...` immediately followed by
    ///   `rbit xM, xD; clz xK, xM; lsr xK, xK, #2` (with flags dead for `ands` and `xD`
    ///   overwritten/dead after `rbit`/`clz`/`lsr`) drops the mask and reads `xN` directly.
    pub fn peephole_elide_shrn_tst_0x8888(&mut self) {
        self.peephole_elide_shrn_tst_0x8888_with_cfg(true);
    }

    pub fn peephole_elide_shrn_tst_0x8888_with_cfg(&mut self, allow_cross_bind: bool) {
        use super::inst::{DataProc1Op, LogicImmOp, LogicOp, VecShiftOp};
        use super::regs::FpSize;
        if self.items.len() < 3 {
            return;
        }
        let shrn_base = encode(&A64Inst::VecShiftImm {
            op: VecShiftOp::Shrn,
            arr: VArr::B8,
            rd: VReg::new(0),
            rn: VReg::new(0),
            shift: 4,
        });
        let fmov_d_x_base = encode(&A64Inst::FmovToGpr {
            size: FpSize::D,
            int_size: Size::X,
            rd: Gpr::new(0),
            rn: VReg::new(0),
        });
        let tst_8888_base = encode(
            &A64Inst::logic_imm(
                LogicImmOp::Ands,
                Size::X,
                Gpr::ZR,
                Gpr::new(0),
                0x8888_8888_8888_8888,
            )
            .expect("0x8888_8888_8888_8888 is a valid bitmask"),
        );
        let ands_8888_base = tst_8888_base & !0x1F;
        let and_8888_base = encode(
            &A64Inst::logic_imm(
                LogicImmOp::And,
                Size::X,
                Gpr::new(0),
                Gpr::new(0),
                0x8888_8888_8888_8888,
            )
            .expect("0x8888_8888_8888_8888 is a valid bitmask"),
        );
        let rbit_x_base = encode(&A64Inst::DataProc1 {
            op: DataProc1Op::Rbit,
            size: Size::X,
            rd: Gpr::new(0),
            rn: Gpr::new(0),
        });
        let clz_x_base = encode(&A64Inst::DataProc1 {
            op: DataProc1Op::Clz,
            size: Size::X,
            rd: Gpr::new(0),
            rn: Gpr::new(0),
        });
        let lsr_x_2_base = encode(&A64Inst::lsr_imm(Size::X, Gpr::new(0), Gpr::new(0), 2));
        let lsr_w_2_base = encode(&A64Inst::lsr_imm(Size::W, Gpr::new(0), Gpr::new(0), 2));
        let and_x_base = encode(&A64Inst::logic(
            LogicOp::And,
            Size::X,
            Gpr::new(0),
            Gpr::new(0),
            Gpr::new(0),
        ));
        let orr_x_base = encode(&A64Inst::logic(
            LogicOp::Orr,
            Size::X,
            Gpr::new(0),
            Gpr::new(0),
            Gpr::new(0),
        ));
        let eor_x_base = encode(&A64Inst::logic(
            LogicOp::Eor,
            Size::X,
            Gpr::new(0),
            Gpr::new(0),
            Gpr::new(0),
        ));

        let clear_dst_word = |w: u32, pure_v: &mut u32, nib_v: &mut u32, nib_g: &mut u32| {
            let rd = w & 0x1F;
            let rt2 = (w >> 10) & 0x1F;
            // Whitelist only non-atomic scalar/vector load/store forms:
            // 1. Unsigned-offset load/store.
            if (w & 0x3B00_0000) == 0x3900_0000 {
                let is_vec = (w & 0x0400_0000) != 0;
                if is_vec {
                    *pure_v &= !(1u32 << rd);
                    *nib_v &= !(1u32 << rd);
                } else if rd < 31 {
                    *nib_g &= !(1u32 << rd);
                }
                return;
            }
            // 2. Unscaled / pre-index / post-index / unprivileged / reg-offset single load/store
            //    (excluding LSE atomics and PAC LDRAA/LDRAB).
            if (w & 0x3B00_0000) == 0x3800_0000
                && ((w & 0x0020_0000) == 0 || (w & 0x0000_0C00) == 0x0000_0800)
            {
                let is_vec = (w & 0x0400_0000) != 0;
                if is_vec {
                    *pure_v &= !(1u32 << rd);
                    *nib_v &= !(1u32 << rd);
                } else if rd < 31 {
                    *nib_g &= !(1u32 << rd);
                }
                // Pre-index / post-index writeback updates base register `Rn`.
                if (w & 0x0020_0400) == 0x0000_0400 {
                    let rn = (w >> 5) & 0x1F;
                    if rn < 31 {
                        *nib_g &= !(1u32 << rn);
                    }
                }
                return;
            }
            // 3. Load/store pair (offset, pre-index, post-index, non-temporal).
            if (w & 0x3A00_0000) == 0x2800_0000 {
                let is_vec = (w & 0x0400_0000) != 0;
                if is_vec {
                    *pure_v &= !(1u32 << rd);
                    *nib_v &= !(1u32 << rd);
                    *pure_v &= !(1u32 << rt2);
                    *nib_v &= !(1u32 << rt2);
                } else {
                    if rd < 31 {
                        *nib_g &= !(1u32 << rd);
                    }
                    if rt2 < 31 {
                        *nib_g &= !(1u32 << rt2);
                    }
                }
                // Post-index (0b001) / pre-index (0b011) writeback updates base register `Rn`.
                if matches!((w >> 23) & 0x7, 0b001 | 0b011) {
                    let rn = (w >> 5) & 0x1F;
                    if rn < 31 {
                        *nib_g &= !(1u32 << rn);
                    }
                }
                return;
            }
            if (w & 0x1C00_0000) == 0x1000_0000 || (w & 0x0E00_0000) == 0x0A00_0000 {
                // Scalar integer data processing: clear destination GPR only.
                if rd < 31 {
                    *nib_g &= !(1u32 << rd);
                }
                return;
            }
            // Fail closed on all other instructions (LD1/ST1, exclusives, LSE atomics, etc.).
            *pure_v = 0;
            *nib_v = 0;
            *nib_g = 0;
        };

        let update_state = |w: u32, pure_v: &mut u32, nib_v: &mut u32, nib_g: &mut u32| {
            let rd = (w & 0x1F) as usize;
            let rn = ((w >> 5) & 0x1F) as usize;
            let rm = ((w >> 16) & 0x1F) as usize;
            if (w & 0xFFFF_FC00) == shrn_base {
                let src_pure = ((*pure_v >> rn) & 1) != 0;
                *pure_v &= !(1u32 << rd);
                if src_pure {
                    *nib_v |= 1u32 << rd;
                } else {
                    *nib_v &= !(1u32 << rd);
                }
                return;
            }
            if (w & 0xFFFF_FC00) == fmov_d_x_base {
                if rd < 31 {
                    if ((*nib_v >> rn) & 1) != 0 {
                        *nib_g |= 1u32 << rd;
                    } else {
                        *nib_g &= !(1u32 << rd);
                    }
                }
                return;
            }
            if (w & 0x9F20_0400) == 0x0E20_0400 {
                let q = (w >> 30) & 1;
                let u = (w >> 29) & 1;
                let size = (w >> 22) & 3;
                let opcode = (w >> 11) & 0x1F;
                *nib_v &= !(1u32 << rd);
                if q == 1 {
                    let is_cmp = matches!(
                        (u, opcode),
                        (1, 0b10001) // cmeq
                            | (0, 0b10001) // cmtst
                            | (0, 0b00110) // cmgt
                            | (1, 0b00110) // cmhi
                            | (0, 0b00111) // cmge
                            | (1, 0b00111) // cmhs
                            | (1, 0b11100) // fcmge / fcmgt
                    ) || (u == 0 && opcode == 0b11100 && size < 2); // fcmeq (exclude fmulx)
                    if is_cmp {
                        *pure_v |= 1u32 << rd;
                        return;
                    }
                    let is_logic_closed = opcode == 0b00011
                        && matches!((u, size), (0, 0) | (0, 1) | (0, 2) | (0, 3) | (1, 0));
                    if is_logic_closed {
                        if ((*pure_v >> rn) & 1) != 0 && ((*pure_v >> rm) & 1) != 0 {
                            *pure_v |= 1u32 << rd;
                        } else {
                            *pure_v &= !(1u32 << rd);
                        }
                        return;
                    }
                }
                *pure_v &= !(1u32 << rd);
                return;
            }
            if (w & 0x9F3E_0C00) == 0x0E20_0800 {
                let q = (w >> 30) & 1;
                let u = (w >> 29) & 1;
                let size = (w >> 22) & 3;
                let opcode = (w >> 12) & 0x1F;
                *nib_v &= !(1u32 << rd);
                if q == 1 {
                    let is_cmp_zero = matches!(
                        (u, opcode),
                        (0, 0b01001) // cmeq #0
                            | (1, 0b01000) // cmge #0
                            | (0, 0b01000) // cmgt #0
                            | (1, 0b01001) // cmle #0
                            | (0, 0b01010) // cmlt #0
                    );
                    if is_cmp_zero {
                        *pure_v |= 1u32 << rd;
                        return;
                    }
                    if u == 1 && size == 0 && opcode == 0b00101 {
                        // `not.16b`
                        if ((*pure_v >> rn) & 1) != 0 {
                            *pure_v |= 1u32 << rd;
                        } else {
                            *pure_v &= !(1u32 << rd);
                        }
                        return;
                    }
                }
                *pure_v &= !(1u32 << rd);
                return;
            }
            let base_masked = w & 0xFFE0_FC00;
            if (base_masked == and_x_base || base_masked == orr_x_base || base_masked == eor_x_base)
                && rd < 31
            {
                if rn < 31
                    && rm < 31
                    && ((*nib_g >> rn) & 1) != 0
                    && ((*nib_g >> rm) & 1) != 0
                {
                    *nib_g |= 1u32 << rd;
                } else {
                    *nib_g &= !(1u32 << rd);
                }
                return;
            }
            clear_dst_word(w, pure_v, nib_v, nib_g);
        };

        // Precompute label target indices and reference counts only if we actually see a
        // candidate `#0x8888...` mask instruction (zero overhead in the common case).
        let has_cand = self.items.iter().any(|it| match *it {
            Item::Word(w) => {
                (w & 0xFFFF_FC1F) == tst_8888_base
                    || (w & 0xFFFF_FC00) == ands_8888_base
                    || (w & 0xFFFF_FC00) == and_8888_base
            }
            _ => false,
        });
        if !has_cand {
            return;
        }
        let lbl_idx = build_label_target_idx(&self.items, self.labels as usize);
        let lbl_refs = build_label_ref_counts(&self.items, self.labels as usize);

        // Checks whether `start` reaches only dead uses of `rd` OR a `rbit xM, xD; clz xK, xM;
        // lsr xK, xK, #2` sequence (optionally after up to 4 unrelated instructions).
        // Returns `Ok(Some(rbit_item_idx))` when `rd != rn` needs `rbit` patched to read `rn`,
        // `Ok(None)` when no rewrite is needed, or `Err(())` when unsafe.
        let check_nonzero_consumer = |items: &[Item],
                                      start: usize,
                                      rd: usize,
                                      rn: usize,
                                      can_patch: bool|
         -> Result<Option<usize>, ()> {
            let mut k = start;
            let mut steps = 0usize;
            while k < items.len() && steps < 4 {
                if let Some((m, k_reg)) =
                    match_rbit_clz_lsr2(
                        items,
                        k,
                        rd,
                        rbit_x_base,
                        clz_x_base,
                        lsr_x_2_base,
                        lsr_w_2_base,
                    )
                {
                    let m_dead_after = m == k_reg || reg_dead_at(items, k + 3, m, 12);
                    let rd_dead_after =
                        rd == k_reg || rd == m || reg_dead_at(items, k + 3, rd, 12);
                    if !(m_dead_after && rd_dead_after) {
                        return Err(());
                    }
                    if rd == rn {
                        return Ok(None);
                    }
                    if can_patch {
                        return Ok(Some(k));
                    }
                    return Err(());
                }
                match items[k] {
                    Item::Word(w) => {
                        match word_gpr_effect(w, rd) {
                            RegEffect::Kill => return Ok(None),
                            RegEffect::None => {}
                            RegEffect::Read | RegEffect::Unknown => return Err(()),
                        }
                        if rd != rn && !matches!(word_gpr_effect(w, rn), RegEffect::None) {
                            return Err(());
                        }
                        k += 1;
                        steps += 1;
                    }
                    _ => return Err(()),
                }
            }
            if reg_dead_at(items, k, rd, 12) {
                Ok(None)
            } else {
                Err(())
            }
        };

        let n = self.items.len();
        let mut rbit_patches: Vec<(usize, u32)> = Vec::new();
        let mut drop_mask = vec![false; n];
        let mut replace_item: Vec<Option<Item>> = vec![None; n];
        let mut branch_in_state: Vec<Option<(u32, u32, u32)>> = vec![None; self.labels as usize];
        let mut prev_was_terminator = false;
        let mut pure_v = 0u32;
        let mut nib_v = 0u32;
        let mut nib_g = 0u32;
        let mut i = 0usize;
        let mut changed = false;

        while i < n {
            if i + 1 < n
                && let Item::Word(w_tst) = self.items[i]
                && (w_tst & 0xFFFF_FC1F) == tst_8888_base
                && let Item::Branch {
                    kind: BranchKind::BCond(cond @ (Cond::Eq | Cond::Ne)),
                    target,
                } = self.items[i + 1]
                && flags_dead_at(&self.items, i + 2, 16)
            {
                let rn = ((w_tst >> 5) & 0x1F) as usize;
                if rn < 31 && ((nib_g >> rn) & 1) != 0 {
                    if let Some(slot) = branch_in_state.get_mut(target.0 as usize)
                        && slot.is_none()
                    {
                        *slot = Some((pure_v, nib_v, nib_g));
                    }
                    prev_was_terminator = false;
                    replace_item[i] = Some(Item::Branch {
                        kind: BranchKind::Cbz {
                            nonzero: cond == Cond::Ne,
                            size: Size::X,
                            rt: Gpr::new(rn as u8),
                        },
                        target,
                    });
                    drop_mask[i + 1] = true;
                    changed = true;
                    i += 2;
                    continue;
                }
            }
            if i + 1 < n
                && let Item::Word(w_ands) = self.items[i]
                && (w_ands & 0xFFFF_FC00) == ands_8888_base
                && let Item::Branch {
                    kind: BranchKind::BCond(cond @ (Cond::Eq | Cond::Ne)),
                    target,
                } = self.items[i + 1]
                && flags_dead_at(&self.items, i + 2, 16)
            {
                let rd = (w_ands & 0x1F) as usize;
                let rn = ((w_ands >> 5) & 0x1F) as usize;
                if rd < 31 && rn < 31 && ((nib_g >> rn) & 1) != 0 {
                    let target_idx = lbl_idx.get(target.0 as usize).copied().flatten();
                    let target_single_entry = target_idx.is_some_and(|tidx| {
                        let mut bind_start = tidx;
                        let mut total_refs = 0u32;
                        while bind_start > 0
                            && let Item::Bind(lbl) = self.items[bind_start - 1]
                        {
                            total_refs = total_refs
                                .saturating_add(lbl_refs.get(lbl.0 as usize).copied().unwrap_or(0));
                            bind_start -= 1;
                        }
                        if total_refs != 1 || bind_start == 0 {
                            return false;
                        }
                        matches!(
                            self.items[bind_start - 1],
                            Item::Branch {
                                kind: BranchKind::B,
                                ..
                            } | Item::Reloc {
                                kind: RelocKind::Branch26,
                                ..
                            }
                        ) || matches!(
                            self.items[bind_start - 1],
                            Item::Word(w)
                                if w == RET_WORD
                                    || is_brk_word(w)
                                    || is_udf_word(w)
                                    || (w & 0xFFFF_FC1F) == 0xD61F_0000
                        )
                    });
                    let ft_single_entry = !matches!(self.items.get(i + 2), Some(Item::Bind(_)));
                    let (zero_ok, nz_res) = if cond == Cond::Ne {
                        let z_ok = rd == rn || reg_dead_at(&self.items, i + 2, rd, 12);
                        let nz = match target_idx {
                            Some(tidx) => check_nonzero_consumer(
                                &self.items,
                                tidx,
                                rd,
                                rn,
                                target_single_entry,
                            ),
                            None => Err(()),
                        };
                        (z_ok, nz)
                    } else {
                        let z_ok = rd == rn
                            || target_idx.is_some_and(|tidx| reg_dead_at(&self.items, tidx, rd, 12));
                        let nz = check_nonzero_consumer(&self.items, i + 2, rd, rn, ft_single_entry);
                        (z_ok, nz)
                    };
                    if zero_ok
                        && let Ok(patch_opt) = nz_res
                    {
                        if let Some(pidx) = patch_opt {
                            let new_rbit = rbit_x_base | ((rn as u32) << 5) | match self.items[pidx] {
                                Item::Word(w) => w & 0x1F,
                                _ => unreachable!(),
                            };
                            rbit_patches.push((pidx, new_rbit));
                        }
                        if let Some(slot) = branch_in_state.get_mut(target.0 as usize)
                            && slot.is_none()
                        {
                            *slot = Some((pure_v, nib_v, nib_g));
                        }
                        prev_was_terminator = false;
                        replace_item[i] = Some(Item::Branch {
                            kind: BranchKind::Cbz {
                                nonzero: cond == Cond::Ne,
                                size: Size::X,
                                rt: Gpr::new(rn as u8),
                            },
                            target,
                        });
                        drop_mask[i + 1] = true;
                        changed = true;
                        i += 2;
                        continue;
                    }
                }
            }
            if i + 3 < n
                && let Item::Word(w_and) = self.items[i]
                && ((w_and & 0xFFFF_FC00) == and_8888_base
                    || ((w_and & 0xFFFF_FC00) == ands_8888_base
                        && flags_dead_at(&self.items, i + 4, 16)))
            {
                let rd = (w_and & 0x1F) as usize;
                let rn = ((w_and >> 5) & 0x1F) as usize;
                if rd < 31
                    && rn < 31
                    && ((nib_g >> rn) & 1) != 0
                    && let Some((m, k_reg)) = match_rbit_clz_lsr2(
                        &self.items,
                        i + 1,
                        rd,
                        rbit_x_base,
                        clz_x_base,
                        lsr_x_2_base,
                        lsr_w_2_base,
                    )
                    && (m == k_reg || reg_dead_at(&self.items, i + 4, m, 12))
                    && (rd == k_reg || rd == m || reg_dead_at(&self.items, i + 4, rd, 12))
                {
                    let new_rbit = rbit_x_base | ((rn as u32) << 5) | (m as u32);
                    rbit_patches.push((i + 1, new_rbit));
                    drop_mask[i] = true;
                    changed = true;
                    i += 1;
                    continue;
                }
            }
            match &self.items[i] {
                Item::Word(w) => {
                    update_state(*w, &mut pure_v, &mut nib_v, &mut nib_g);
                    prev_was_terminator = *w == RET_WORD
                        || is_brk_word(*w)
                        || is_udf_word(*w)
                        || (*w & 0xFFFF_FC1F) == 0xD61F_0000;
                    if prev_was_terminator {
                        pure_v = 0;
                        nib_v = 0;
                        nib_g = 0;
                    }
                }
                Item::Bind(lbl) => {
                    let refs = lbl_refs.get(lbl.0 as usize).copied().unwrap_or(0);
                    if allow_cross_bind && refs == 0 && !prev_was_terminator {
                        // Pure fallthrough label: preserve `(pure_v, nib_v, nib_g)`.
                    } else if allow_cross_bind
                        && refs == 1
                        && prev_was_terminator
                        && let Some(Some(st)) = branch_in_state.get(lbl.0 as usize)
                    {
                        // Single-predecessor forward branch target: propagate incoming state.
                        (pure_v, nib_v, nib_g) = *st;
                        prev_was_terminator = false;
                    } else {
                        pure_v = 0;
                        nib_v = 0;
                        nib_g = 0;
                        prev_was_terminator = false;
                    }
                }
                Item::Branch { kind, target } => match *kind {
                    BranchKind::B => {
                        if let Some(slot) = branch_in_state.get_mut(target.0 as usize)
                            && slot.is_none()
                        {
                            *slot = Some((pure_v, nib_v, nib_g));
                        }
                        pure_v = 0;
                        nib_v = 0;
                        nib_g = 0;
                        prev_was_terminator = true;
                    }
                    BranchKind::BCond(_) | BranchKind::Cbz { .. } | BranchKind::Tbz { .. } => {
                        if let Some(slot) = branch_in_state.get_mut(target.0 as usize)
                            && slot.is_none()
                        {
                            *slot = Some((pure_v, nib_v, nib_g));
                        }
                        prev_was_terminator = false;
                    }
                    BranchKind::Bl => {
                        pure_v = 0;
                        nib_v = 0;
                        nib_g = 0;
                        prev_was_terminator = false;
                    }
                },
                Item::PinnedWord(_) => {
                    pure_v = 0;
                    nib_v = 0;
                    nib_g = 0;
                    prev_was_terminator = false;
                }
                Item::PoolLoad { dst, .. } => {
                    match *dst {
                        PoolDst::W(g) | PoolDst::X(g) => {
                            if g.index() < 31 {
                                nib_g &= !(1u32 << g.index());
                            }
                        }
                        PoolDst::S(v) | PoolDst::D(v) | PoolDst::Q(v) => {
                            pure_v &= !(1u32 << v.hw());
                            nib_v &= !(1u32 << v.hw());
                        }
                    }
                    prev_was_terminator = false;
                }
                Item::Reloc { kind, .. } => {
                    pure_v = 0;
                    nib_v = 0;
                    nib_g = 0;
                    prev_was_terminator = matches!(*kind, RelocKind::Branch26);
                }
                _ => {
                    pure_v = 0;
                    nib_v = 0;
                    nib_g = 0;
                    prev_was_terminator = false;
                }
            }
            i += 1;
        }
        if !changed {
            return;
        }
        for (pidx, new_word) in rbit_patches {
            self.items[pidx] = Item::Word(new_word);
        }
        let has_anchors = !self.debug_anchors.is_empty();
        let mut idx_map: Vec<u32> = if has_anchors { vec![0; n + 1] } else { Vec::new() };
        let mut new_items: Vec<Item> = Vec::with_capacity(n);
        let mut prev_replaced = false;
        for (idx, item) in self.items.iter().enumerate() {
            if has_anchors {
                idx_map[idx] = if drop_mask[idx] && prev_replaced {
                    new_items.len().saturating_sub(1) as u32
                } else {
                    new_items.len() as u32
                };
            }
            if drop_mask[idx] {
                prev_replaced = false;
                continue;
            }
            if let Some(repl) = replace_item[idx].take() {
                new_items.push(repl);
                prev_replaced = true;
            } else {
                new_items.push(item.clone());
                prev_replaced = false;
            }
        }
        if has_anchors {
            idx_map[n] = new_items.len() as u32;
            let mut remapped: Vec<(u32, u32)> = Vec::with_capacity(self.debug_anchors.len());
            for &(old_idx, ir_raw) in &self.debug_anchors {
                let new_idx = idx_map[(old_idx as usize).min(n)];
                if let Some(last) = remapped.last_mut()
                    && last.0 == new_idx
                {
                    last.1 = ir_raw;
                } else {
                    remapped.push((new_idx, ir_raw));
                }
            }
            self.debug_anchors = remapped;
        }
        self.items = new_items;
    }

    /// Eliminates cross-domain GPR<->SIMD round-trips around repeating-byte masks
    /// (such as `shrn.8b; fmov x, d; and x, x, #0x8888_8888_8888_8888; fmov d, x; cnt.8b`
    /// in `grep_searcher::lines::count`):
    /// - `fmov xN, dS; and xT, xN, #repeating_byte_mask; fmov dU, xT` (with `xN`/`xT` dead)
    ///   -> `movi vU.8b, #b; and vU.8b, vS.8b, vU.8b` (when `vU != vS`), or when `vU == vS`
    ///   and immediately followed by `cnt vC.8b, vS.8b`, uses `vC` (or allocator scratch `v31`
    ///   when no `PinnedWord` references register 31) as the mask temporary.
    /// - `fmov xN, dS; fmov dU, xN` (with `xN` dead) -> `fmov dU, dS`.
    ///
    /// All rewrites are bit-for-bit identical across all 128 bits of every affected vector reg.
    pub fn peephole_neon_popcnt_mask(&mut self) {
        use super::bitmask::decode_bitmask;
        use super::inst::{FpUnaryOp, VecBinOp, VecUnOp};
        use super::regs::FpSize;
        let n = self.items.len();
        if n < 2 {
            return;
        }
        let has_fmov_x_d = self
            .items
            .iter()
            .any(|it| matches!(*it, Item::Word(w) if (w & 0xFFFF_FC00) == 0x9E66_0000));
        if !has_fmov_x_d {
            return;
        }
        let v31_safe = !self
            .items
            .iter()
            .any(|it| matches!(*it, Item::PinnedWord(pw) if (pw & 0x0400_0000) != 0));
        let decode_repeating_and_imm = |w: u32| -> Option<(usize, usize, u8)> {
            if (w & 0xFF80_0000) != 0x9200_0000 {
                return None;
            }
            let rt = (w & 0x1F) as usize;
            let rn = ((w >> 5) & 0x1F) as usize;
            if rt >= 31 || rn >= 31 {
                return None;
            }
            let n_bit = ((w >> 22) & 1) as u8;
            let immr = ((w >> 16) & 0x3F) as u8;
            let imms = ((w >> 10) & 0x3F) as u8;
            let mask = decode_bitmask(n_bit, immr, imms, Size::X)?;
            let b = (mask & 0xff) as u8;
            if b == 0 || b == 0xff || mask != u64::from(b) * 0x0101_0101_0101_0101 {
                return None;
            }
            Some((rt, rn, b))
        };

        let has_anchors = !self.debug_anchors.is_empty();
        let mut idx_map: Vec<u32> = if has_anchors { vec![0; n + 1] } else { Vec::new() };
        let mut new_items: Vec<Item> = Vec::with_capacity(n);
        let mut i = 0usize;
        let mut changed = false;

        while i < n {
            if has_anchors {
                idx_map[i] = new_items.len() as u32;
            }
            if let Item::Word(w0) = self.items[i]
                && (w0 & 0xFFFF_FC00) == 0x9E66_0000
            {
                let xn = (w0 & 0x1F) as usize;
                let ds = ((w0 >> 5) & 0x1F) as usize;
                // 1. `fmov xN, dS; and xT, xN, #rep_byte; fmov dU, xT [; cnt vC.8b, vS.8b]`
                if xn < 31
                    && i + 2 < n
                    && let Item::Word(w1) = self.items[i + 1]
                    && let Some((xt, and_rn, b)) = decode_repeating_and_imm(w1)
                    && and_rn == xn
                    && let Item::Word(w2) = self.items[i + 2]
                    && (w2 & 0xFFFF_FC00) == 0x9E67_0000
                    && ((w2 >> 5) & 0x1F) as usize == xt
                    && reg_dead_at(&self.items, i + 3, xt, 12)
                    && (xt == xn || reg_dead_at(&self.items, i + 3, xn, 12))
                {
                    let du = (w2 & 0x1F) as usize;
                    let v_s = VReg::new(ds as u8);
                    let v_u = VReg::new(du as u8);
                    if du != ds {
                        if has_anchors {
                            idx_map[i + 1] = new_items.len() as u32;
                            idx_map[i + 2] = (new_items.len() + 1) as u32;
                        }
                        new_items.push(Item::Word(encode(&A64Inst::VecMovi {
                            arr: VArr::B8,
                            rd: v_u,
                            imm8: b,
                            shift: 0,
                            invert: false,
                        })));
                        new_items.push(Item::Word(encode(&A64Inst::vec(
                            VecBinOp::And,
                            VArr::B8,
                            v_u,
                            v_s,
                            v_u,
                        ))));
                        changed = true;
                        i += 3;
                        continue;
                    }
                    if i + 3 < n
                        && let Item::Word(w3) = self.items[i + 3]
                        && (w3 & 0xFFFF_FC00) == 0x0E20_5800
                        && ((w3 >> 5) & 0x1F) as usize == ds
                    {
                        let vc = (w3 & 0x1F) as usize;
                        let tmp = if vc != ds {
                            Some(VReg::new(vc as u8))
                        } else if v31_safe && ds != 31 {
                            Some(VReg::new(31))
                        } else {
                            None
                        };
                        if let Some(v_tmp) = tmp {
                            let v_c = VReg::new(vc as u8);
                            if has_anchors {
                                idx_map[i + 1] = new_items.len() as u32;
                                idx_map[i + 2] = (new_items.len() + 1) as u32;
                                idx_map[i + 3] = (new_items.len() + 2) as u32;
                            }
                            new_items.push(Item::Word(encode(&A64Inst::VecMovi {
                                arr: VArr::B8,
                                rd: v_tmp,
                                imm8: b,
                                shift: 0,
                                invert: false,
                            })));
                            new_items.push(Item::Word(encode(&A64Inst::vec(
                                VecBinOp::And,
                                VArr::B8,
                                v_u,
                                v_s,
                                v_tmp,
                            ))));
                            new_items.push(Item::Word(encode(&A64Inst::vec_un(
                                VecUnOp::Cnt,
                                VArr::B8,
                                v_c,
                                v_u,
                            ))));
                            changed = true;
                            i += 4;
                            continue;
                        }
                    }
                }
                // 2. `fmov xN, dS; fmov dU, xN` (with `xN` dead) -> `fmov dU, dS`.
                if xn < 31
                    && i + 1 < n
                    && let Item::Word(w1) = self.items[i + 1]
                    && (w1 & 0xFFFF_FC00) == 0x9E67_0000
                    && ((w1 >> 5) & 0x1F) as usize == xn
                    && reg_dead_at(&self.items, i + 2, xn, 12)
                {
                    let du = (w1 & 0x1F) as usize;
                    if has_anchors {
                        idx_map[i + 1] = new_items.len() as u32;
                    }
                    new_items.push(Item::Word(encode(&A64Inst::FpUnary {
                        op: FpUnaryOp::Fmov,
                        size: FpSize::D,
                        rd: VReg::new(du as u8),
                        rn: VReg::new(ds as u8),
                    })));
                    changed = true;
                    i += 2;
                    continue;
                }
            }
            new_items.push(self.items[i].clone());
            i += 1;
        }
        if !changed {
            return;
        }
        if has_anchors {
            idx_map[n] = new_items.len() as u32;
            let mut remapped: Vec<(u32, u32)> = Vec::with_capacity(self.debug_anchors.len());
            for &(old_idx, ir_raw) in &self.debug_anchors {
                let new_idx = idx_map[(old_idx as usize).min(n)];
                if let Some(last) = remapped.last_mut()
                    && last.0 == new_idx
                {
                    last.1 = ir_raw;
                } else {
                    remapped.push((new_idx, ir_raw));
                }
            }
            self.debug_anchors = remapped;
        }
        self.items = new_items;
    }

    /// Post-regalloc branch folding:
    /// - Threads `b L1` through chains of `b L2` (up to 16 hops, cycle-safe).
    /// - Threads `b.cond`/`cbz`/`cbnz`/`tbz`/`tbnz L1` to `L2` when `L1` starts with `b L2`
    ///   and `L2` stays conservatively within the conditional branch's displacement range.
    /// - Replaces `b L` where `L` starts with `Item::Word(brk #imm)` directly with `brk #imm`
    ///   (eliminating dead `b -> brk` hops and exposing `bl panic; brk` for cold outlining).
    /// - When `allow_b_to_ret` is true, replaces `b L` where `L` starts with `Item::Word(ret)`
    ///   directly with `ret`.
    /// - Drops redundant `b L_next` when only `Item::Bind(_)` items intervene before `L_next`.
    pub fn peephole_branch_folding(&mut self, allow_b_to_ret: bool) {
        self.peephole_branch_folding_with_noreturn::<std::collections::hash_map::RandomState>(
            allow_b_to_ret,
            false,
            None,
        );
    }

    pub fn peephole_branch_folding_with_noreturn<S: std::hash::BuildHasher>(
        &mut self,
        allow_b_to_ret: bool,
        allow_elide_noreturn_brk: bool,
        noreturn_syms: Option<&std::collections::HashSet<u32, S>>,
    ) {
        let n = self.items.len();
        if n < 2 {
            return;
        }
        let has_branch = self.items.iter().any(|it| {
            matches!(
                it,
                Item::Branch {
                    kind: BranchKind::B
                        | BranchKind::BCond(_)
                        | BranchKind::Cbz { .. }
                        | BranchKind::Tbz { .. },
                    ..
                }
            )
        });
        if !has_branch {
            return;
        }
        let lbl_idx = build_label_target_idx(&self.items, self.labels as usize);
        let resolve_b_chain = |items: &[Item], mut tgt: Label| -> Label {
            for _ in 0..16 {
                let Some(idx) = lbl_idx.get(tgt.0 as usize).copied().flatten() else {
                    break;
                };
                if let Some(Item::Branch {
                    kind: BranchKind::B,
                    target: next,
                }) = items.get(idx)
                    && *next != tgt
                {
                    tgt = *next;
                } else {
                    break;
                }
            }
            tgt
        };
        let nom_offs = build_nominal_offsets(&self.items, &self.entries);
        let falls_through_to = |items: &[Item], start: usize, tgt: Label| -> bool {
            let mut j = start;
            while j < items.len() {
                match items[j] {
                    Item::Bind(lbl) => {
                        if lbl == tgt {
                            return true;
                        }
                        j += 1;
                    }
                    _ => return false,
                }
            }
            false
        };
        let is_flag_only_cmp_tst = |w: u32| -> bool {
            (w & 0x1F) == 31
                && ((w & 0x3F80_0000) == 0x3100_0000
                    || (w & 0x3F20_0000) == 0x2B00_0000
                    || (w & 0x3F20_0000) == 0x2B20_0000
                    || (w & 0x7F80_0000) == 0x7200_0000
                    || (w & 0x7F00_0000) == 0x6A00_0000)
        };
        let nzcv_dead_after_binds = |items: &[Item], mut j: usize| -> bool {
            while matches!(items.get(j), Some(Item::Bind(_))) {
                j += 1;
            }
            for _ in 0..8 {
                let Some(it) = items.get(j) else {
                    return true;
                };
                match *it {
                    Item::Word(w) => {
                        if word_reads_nzcv(w) {
                            return false;
                        }
                        if word_writes_nzcv(w)
                            || w == RET_WORD
                            || is_brk_word(w)
                            || is_udf_word(w)
                        {
                            return true;
                        }
                    }
                    Item::Branch {
                        kind: BranchKind::Bl,
                        ..
                    }
                    | Item::Reloc {
                        kind: RelocKind::Call26 | RelocKind::Branch26,
                        ..
                    } => return true,
                    Item::Reloc { .. } | Item::PoolLoad { .. } | Item::Adr { .. } => {}
                    _ => return false,
                }
                j += 1;
            }
            false
        };
        let last_anchor_inst = self.items.iter().rposition(|it| match *it {
            Item::PinnedWord(_)
            | Item::Reloc { .. }
            | Item::PoolLoad { .. }
            | Item::Adr { .. }
            | Item::Branch {
                kind: BranchKind::Bl,
                ..
            } => true,
            Item::Word(w) => !is_flag_only_cmp_tst(w),
            _ => false,
        });
        let mut changed = false;
        let mut drop_flags = vec![false; n];
        for i in 0..n {
            if drop_flags[i] {
                continue;
            }
            let Item::Branch { kind, target } = self.items[i] else {
                continue;
            };
            match kind {
                BranchKind::Bl => continue,
                BranchKind::B => {
                    let final_tgt = resolve_b_chain(&self.items, target);
                    // Drop fallthrough `b L_next` first when only `Bind` items intervene before
                    // `L_next`, so a fallthrough branch to `ret`/`brk` is deleted instead of
                    // emitting a duplicate 4-byte `ret`/`brk`.
                    if falls_through_to(&self.items, i + 1, final_tgt) {
                        drop_flags[i] = true;
                        changed = true;
                        continue;
                    }
                    if let Some(tidx) = lbl_idx.get(final_tgt.0 as usize).copied().flatten()
                        && tidx != i
                        && let Item::Word(tw) = self.items[tidx]
                        && (is_brk_word(tw) || (allow_b_to_ret && tw == RET_WORD))
                    {
                        let after_noreturn_bl = allow_elide_noreturn_brk
                            && is_brk_word(tw)
                            && i > 0
                            && !drop_flags[i - 1]
                            && matches!(
                                self.items[i - 1],
                                Item::Reloc {
                                    kind: RelocKind::Call26,
                                    sym,
                                    ..
                                } if noreturn_syms.is_some_and(|set| set.contains(&sym.0))
                            );
                        if after_noreturn_bl && last_anchor_inst.is_some_and(|end_i| i < end_i) {
                            drop_flags[i] = true;
                            changed = true;
                            continue;
                        }
                        self.items[i] = Item::Word(tw);
                        changed = true;
                        continue;
                    }
                    if final_tgt != target {
                        self.items[i] = Item::Branch {
                            kind: BranchKind::B,
                            target: final_tgt,
                        };
                        changed = true;
                    }
                }
                BranchKind::BCond(_) | BranchKind::Cbz { .. } | BranchKind::Tbz { .. } => {
                    let final_tgt = resolve_b_chain(&self.items, target);
                    // 1. Drop fallthrough conditional branch (crossing only `Bind` items).
                    if falls_through_to(&self.items, i + 1, target)
                        || (final_tgt != target && falls_through_to(&self.items, i + 1, final_tgt))
                    {
                        drop_flags[i] = true;
                        if matches!(kind, BranchKind::BCond(_))
                            && i > 0
                            && !drop_flags[i - 1]
                            && let Item::Word(pw) = self.items[i - 1]
                            && is_flag_only_cmp_tst(pw)
                            && nzcv_dead_after_binds(&self.items, i + 1)
                        {
                            drop_flags[i - 1] = true;
                        }
                        changed = true;
                        continue;
                    }
                    // 2. Invert `b.cc/cbz/tbz L_next; b L_target; L_next:` -> `b.!cc/cbnz/tbnz L_target`.
                    if let Some(inv) = kind.inverted()
                        && i + 1 < n
                        && !drop_flags[i + 1]
                        && let Item::Branch {
                            kind: BranchKind::B,
                            target: b_target,
                        } = self.items[i + 1]
                        && falls_through_to(&self.items, i + 2, target)
                    {
                        if falls_through_to(&self.items, i + 2, b_target) {
                            drop_flags[i] = true;
                            drop_flags[i + 1] = true;
                            if matches!(kind, BranchKind::BCond(_))
                                && i > 0
                                && !drop_flags[i - 1]
                                && let Item::Word(pw) = self.items[i - 1]
                                && is_flag_only_cmp_tst(pw)
                                && nzcv_dead_after_binds(&self.items, i + 2)
                            {
                                drop_flags[i - 1] = true;
                            }
                            changed = true;
                            continue;
                        }
                        let final_b_tgt = resolve_b_chain(&self.items, b_target);
                        // Conservative margin avoids pushing a 4B branch into an 8B relaxed pair.
                        let max_disp = match inv {
                            BranchKind::Tbz { .. } => 28 * 1024,
                            _ => 512 * 1024,
                        };
                        let chosen = [final_b_tgt, b_target].into_iter().find(|&cand| {
                            lbl_idx
                                .get(cand.0 as usize)
                                .copied()
                                .flatten()
                                .is_some_and(|tidx| {
                                    (nom_offs[tidx] as i64 - nom_offs[i] as i64).abs() <= max_disp
                                })
                        });
                        if let Some(tgt) = chosen {
                            self.items[i] = Item::Branch {
                                kind: inv,
                                target: tgt,
                            };
                            drop_flags[i + 1] = true;
                            changed = true;
                            continue;
                        }
                    }
                    if final_tgt != target
                        && let Some(tidx) = lbl_idx.get(final_tgt.0 as usize).copied().flatten()
                    {
                        let disp = (nom_offs[tidx] as i64 - nom_offs[i] as i64).abs();
                        // Conservative margin avoids pushing a 4B branch into an 8B relaxed pair.
                        let max_disp = match kind {
                            BranchKind::Tbz { .. } => 28 * 1024,
                            _ => 512 * 1024,
                        };
                        if disp <= max_disp {
                            self.items[i] = Item::Branch {
                                kind,
                                target: final_tgt,
                            };
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed || !drop_flags.iter().any(|&d| d) {
            return;
        }
        let has_anchors = !self.debug_anchors.is_empty();
        let mut idx_map: Vec<u32> = if has_anchors { vec![0; n + 1] } else { Vec::new() };
        let mut new_items: Vec<Item> = Vec::with_capacity(n);
        for (i, item) in self.items.iter().enumerate() {
            if has_anchors {
                idx_map[i] = new_items.len() as u32;
            }
            if !drop_flags[i] {
                new_items.push(item.clone());
            }
        }
        if has_anchors {
            idx_map[n] = new_items.len() as u32;
            let mut remapped: Vec<(u32, u32)> = Vec::with_capacity(self.debug_anchors.len());
            for &(old_idx, ir_raw) in &self.debug_anchors {
                let new_idx = idx_map[(old_idx as usize).min(n)];
                if let Some(last) = remapped.last_mut()
                    && last.0 == new_idx
                {
                    last.1 = ir_raw;
                } else {
                    remapped.push((new_idx, ir_raw));
                }
            }
            self.debug_anchors = remapped;
        }
        self.items = new_items;
    }

    /// Post-regalloc miscellaneous code-size and latency peepholes:
    /// - `cmp r, #0; b.eq/b.ne L` -> `cbz/cbnz r, L` (when `r != sp` and flags dead after branch).
    /// - `cset wD/xD, cond; tbz/tbnz wD, #0, L` or `cbz/cbnz wD, L` -> `b.!cond/b.cond L`
    ///   (and 3-inst `cset; cmp #0|tst #1; b.eq/b.ne L`) when `wD` is dead on both paths.
    /// - Dead `mov r, #0` immediately before `str zr, [...]` / `stp zr, zr, [...]`.
    /// - Adjacent same-slot stack `[sp, #off]` store-reload folding:
    ///   `str xR, [sp, #off]; ldr xR, [sp, #off]` -> drop `ldr` (and `str qR; ldr qR`),
    ///   `str xR1, [sp, #off]; ldr xR2, [sp, #off]` -> `mov xR2, xR1`,
    ///   `str xzr/wzr, [sp, #off]; ldr r, [sp, #off]` -> `mov r, zr`.
    pub fn peephole_misc_cleanup(&mut self) {
        use super::inst::LogicImmOp;
        let n = self.items.len();
        if n < 2 {
            return;
        }
        let tst_1_w = encode(
            &A64Inst::logic_imm(LogicImmOp::Ands, Size::W, Gpr::ZR, Gpr::new(0), 1).unwrap(),
        );
        let tst_1_x = encode(
            &A64Inst::logic_imm(LogicImmOp::Ands, Size::X, Gpr::ZR, Gpr::new(0), 1).unwrap(),
        );
        let is_cmp_zero = |w: u32| -> Option<(Size, usize)> {
            if (w & 0xFFFF_FC1F) == 0x7100_001F {
                let rn = ((w >> 5) & 0x1F) as usize;
                (rn < 31).then_some((Size::W, rn))
            } else if (w & 0xFFFF_FC1F) == 0xF100_001F {
                let rn = ((w >> 5) & 0x1F) as usize;
                (rn < 31).then_some((Size::X, rn))
            } else {
                None
            }
        };
        let is_tst_one = |w: u32| -> Option<usize> {
            if (w & 0xFFFF_FC1F) == tst_1_w || (w & 0xFFFF_FC1F) == tst_1_x {
                let rn = ((w >> 5) & 0x1F) as usize;
                (rn < 31).then_some(rn)
            } else {
                None
            }
        };
        let decode_cset = |w: u32| -> Option<(usize, Cond)> {
            // `csinc wD/xD, zr, zr, cond.invert()`
            if (w & 0x7FFF_0FE0) != 0x1A9F_07E0 {
                return None;
            }
            let rd = (w & 0x1F) as usize;
            let inv = ((w >> 12) & 0xF) as u8;
            if rd < 31 && inv < 14 {
                Some((rd, Cond::from_bits(inv ^ 1)))
            } else {
                None
            }
        };
        let is_mov_zero = |w: u32| -> Option<usize> {
            if (w & 0x7FFF_FFE0) == 0x5280_0000 || (w & 0x7FFF_FFE0) == 0x2A1F_03E0 {
                let rd = (w & 0x1F) as usize;
                (rd < 31).then_some(rd)
            } else {
                None
            }
        };
        let is_mov_imm12 = |w: u32| -> Option<(usize, u32)> {
            // `movz {w,x} rD, #imm12` (`hw == 0`, `1 <= imm12 <= 4095`).
            if (w & 0x7FE0_0000) == 0x5280_0000 {
                let rd = (w & 0x1F) as usize;
                let imm16 = (w >> 5) & 0xFFFF;
                if rd < 31 && (1..=4095).contains(&imm16) {
                    return Some((rd, imm16));
                }
            }
            None
        };
        let is_store_zr_no_use = |w: u32, r: usize| -> bool {
            let rn = ((w >> 5) & 0x1F) as usize;
            if rn == r {
                return false;
            }
            // Unsigned-offset int store `str{b,h,w,x} zr, [rn, #imm]`
            if (w & 0x3FC0_0000) == 0x3900_0000 && (w & 0x1F) == 31 {
                return true;
            }
            // Unscaled int store `stur{b,h,w,x} zr, [rn, #simm9]`
            if (w & 0x3FE0_0C00) == 0x3800_0000 && (w & 0x1F) == 31 {
                return true;
            }
            // Offset `stp {w,x} zr, zr, [rn, #imm]`
            if (w & 0x7FC0_0000) == 0x2900_0000 && (w & 0x1F) == 31 && ((w >> 10) & 0x1F) == 31 {
                return true;
            }
            false
        };
        let try_rewrite_zero_use = |w: u32, r: usize| -> Option<u32> {
            let rd = (w & 0x1F) as usize;
            let rn = ((w >> 5) & 0x1F) as usize;
            // Unsigned-offset int store `str{b,h,w,x} r, [rn, #imm]`
            if (w & 0x3FC0_0000) == 0x3900_0000 && rd == r && rn != r {
                return Some((w & !0x1F) | 31);
            }
            // Unscaled / pre-index / post-index int store `st{u}r{b,h,w,x} r, [rn, #simm9]`
            if (w & 0x3FE0_0000) == 0x3800_0000
                && matches!((w >> 10) & 3, 0 | 1 | 3)
                && rd == r
                && rn != r
            {
                return Some((w & !0x1F) | 31);
            }
            // Offset / pre-index / post-index `stp {w,x} rt, rt2, [rn, #imm]`
            if matches!(w & 0x7FC0_0000, 0x2900_0000 | 0x2880_0000 | 0x2980_0000) && rn != r {
                let rt2 = ((w >> 10) & 0x1F) as usize;
                if rd == r || rt2 == r {
                    let mut out = w;
                    if rd == r {
                        out = (out & !0x1F) | 31;
                    }
                    if rt2 == r {
                        out = (out & !(0x1F << 10)) | (31 << 10);
                    }
                    return Some(out);
                }
            }
            // Shifted-reg `cmp {w,x} rN, r` (LSL #0) -> `cmp {w,x} rN, #0`.
            if (w & 0x7FE0_FC1F) == 0x6B00_001F
                && rn < 31
                && rn != r
                && ((w >> 16) & 0x1F) as usize == r
            {
                return Some((w & 0x8000_0000) | 0x7100_001F | ((rn as u32) << 5));
            }
            // Conditional select `csel/csinc/csinv/csneg {w,x} rD, rN, rM, cond`.
            if (w & 0x3FE0_0800) == 0x1A80_0000 {
                let rm = ((w >> 16) & 0x1F) as usize;
                if rn == r || rm == r {
                    let mut out = w;
                    if rn == r {
                        out = (out & !(0x1F << 5)) | (31 << 5);
                    }
                    if rm == r {
                        out = (out & !(0x1F << 16)) | (31 << 16);
                    }
                    return Some(out);
                }
            }
            // `mov {w,x} rD, r` -> `mov {w,x} rD, zr`.
            if (w & 0x7FE0_FFE0) == 0x2A00_03E0
                && rd < 31
                && ((w >> 16) & 0x1F) as usize == r
            {
                return Some((w & 0x8000_0000) | 0x2A1F_03E0 | (rd as u32));
            }
            // Non-flag `add/sub {w,x} rD, rN, r` (LSL #0) -> `add/sub {w,x} rD, rN, #0`.
            if (w & 0x3FE0_FC00) == 0x0B00_0000 && rd < 31 {
                let rm = ((w >> 16) & 0x1F) as usize;
                if rm == r && rn < 31 && rn != r {
                    return Some((w & 0xC000_0000) | 0x1100_0000 | ((rn as u32) << 5) | (rd as u32));
                }
                if (w & 0x4000_0000) == 0 && rn == r && rm < 31 && rm != r {
                    return Some((w & 0x8000_0000) | 0x1100_0000 | ((rm as u32) << 5) | (rd as u32));
                }
            }
            None
        };
        let try_rewrite_imm12_use = |w: u32, r: usize, imm12: u32| -> Option<u32> {
            let rd = (w & 0x1F) as usize;
            let rn = ((w >> 5) & 0x1F) as usize;
            let rm = ((w >> 16) & 0x1F) as usize;
            // Shifted-reg LSL #0 `add/adds/sub/subs/cmp/cmn`.
            if (w & 0x1FE0_FC00) == 0x0B00_0000 {
                let is_flag = (w & 0x2000_0000) != 0;
                if rd < 31 || is_flag {
                    if rm == r && rn < 31 && rn != r {
                        return Some(
                            (w & 0xE000_0000)
                                | 0x1100_0000
                                | (imm12 << 10)
                                | ((rn as u32) << 5)
                                | (rd as u32),
                        );
                    }
                    if (w & 0x4000_0000) == 0 && rn == r && rm < 31 && rm != r {
                        return Some(
                            (w & 0xE000_0000)
                                | 0x1100_0000
                                | (imm12 << 10)
                                | ((rm as u32) << 5)
                                | (rd as u32),
                        );
                    }
                }
            }
            // `mov {w,x} rD, r` -> `movz {w,x} rD, #imm12`.
            if (w & 0x7FE0_FFE0) == 0x2A00_03E0 && rd < 31 && rm == r {
                return Some((w & 0x8000_0000) | 0x5280_0000 | (imm12 << 5) | (rd as u32));
            }
            None
        };

        // Zero-overhead fast pre-scan.
        let mut maybe_edit = false;
        for i in 0..(n - 1) {
            if let Item::Word(w) = self.items[i]
                && (decode_cset(w).is_some()
                    || is_mov_zero(w).is_some()
                    || is_mov_imm12(w).is_some()
                    || (is_cmp_zero(w).is_some()
                        && matches!(
                            self.items[i + 1],
                            Item::Branch {
                                kind: BranchKind::BCond(Cond::Eq | Cond::Ne),
                                ..
                            }
                        ))
                    || (matches!(self.items[i + 1], Item::Word(_))
                        && decode_ldst(w).is_some_and(|(k, _, rn, _)| {
                            rn == 31
                                && matches!(
                                    k,
                                    LdStKind::StrX
                                        | LdStKind::StrW
                                        | LdStKind::StrB
                                        | LdStKind::StrQ
                                )
                        })))
            {
                maybe_edit = true;
                break;
            }
        }
        if !maybe_edit {
            return;
        }
        let lbl_idx = build_label_target_idx(&self.items, self.labels as usize);
        let has_anchors = !self.debug_anchors.is_empty();
        let mut idx_map: Vec<u32> = if has_anchors { vec![0; n + 1] } else { Vec::new() };
        let mut new_items: Vec<Item> = Vec::with_capacity(n);
        let mut i = 0usize;
        let mut changed = false;

        let is_cset_skip_word = |w: u32, rd: usize| -> bool {
            w != RET_WORD
                && !is_brk_word(w)
                && !is_udf_word(w)
                && (w & 0xFFDF_FC1F) != 0xD61F_0000
                && !word_reads_nzcv(w)
                && !word_writes_nzcv(w)
                && matches!(word_gpr_effect(w, rd), RegEffect::None)
        };

        while i < n {
            if has_anchors {
                idx_map[i] = new_items.len() as u32;
            }
            // 1. `cset rD, cond; [0..=2 unrelated words]; cmp rD, #0 | tst rD, #1; b.eq/b.ne L`
            //    -> `[unrelated words]; b.!cond/b.cond L`.
            if let Item::Word(w_cset) = self.items[i]
                && let Some((rd, cond)) = decode_cset(w_cset)
            {
                let mut folded = false;
                for gap in 0..=6usize {
                    let cmp_idx = i + 1 + gap;
                    let br_idx = cmp_idx + 1;
                    if br_idx >= n {
                        break;
                    }
                    if gap > 0 {
                        let Item::Word(w_mid) = self.items[i + gap] else {
                            break;
                        };
                        if !is_cset_skip_word(w_mid, rd) {
                            break;
                        }
                    }
                    if let Item::Word(w_cmp) = self.items[cmp_idx]
                        && (is_cmp_zero(w_cmp).is_some_and(|(_, r)| r == rd)
                            || is_tst_one(w_cmp).is_some_and(|r| r == rd))
                        && let Item::Branch {
                            kind: BranchKind::BCond(bcond @ (Cond::Eq | Cond::Ne)),
                            target,
                        } = self.items[br_idx]
                        && flags_dead_at(&self.items, br_idx + 1, 16)
                        && reg_dead_at(&self.items, br_idx + 1, rd, 12)
                        && lbl_idx
                            .get(target.0 as usize)
                            .copied()
                            .flatten()
                            .is_some_and(|tidx| reg_dead_at(&self.items, tidx, rd, 12))
                    {
                        for g in 0..gap {
                            if has_anchors {
                                idx_map[i + 1 + g] = new_items.len() as u32;
                            }
                            new_items.push(self.items[i + 1 + g].clone());
                        }
                        if has_anchors {
                            idx_map[cmp_idx] = new_items.len() as u32;
                            idx_map[br_idx] = new_items.len() as u32;
                        }
                        new_items.push(Item::Branch {
                            kind: BranchKind::BCond(if bcond == Cond::Ne {
                                cond
                            } else {
                                cond.invert()
                            }),
                            target,
                        });
                        changed = true;
                        i = br_idx + 1;
                        folded = true;
                        break;
                    }
                }
                if folded {
                    continue;
                }
                // 2. `cset rD, cond; [0..=2 unrelated words]; tbz/tbnz rD, #0, L | cbz/cbnz rD, L`
                //    -> `[unrelated words]; b.!cond/b.cond L`.
                for gap in 0..=6usize {
                    let br_idx = i + 1 + gap;
                    if br_idx >= n {
                        break;
                    }
                    if gap > 0 {
                        let Item::Word(w_mid) = self.items[i + gap] else {
                            break;
                        };
                        if !is_cset_skip_word(w_mid, rd) {
                            break;
                        }
                    }
                    if let Item::Branch { kind, target } = self.items[br_idx]
                        && let Some(nonzero) = match kind {
                            BranchKind::Tbz {
                                nonzero,
                                rt,
                                bit: 0,
                            } if rt.index() as usize == rd => Some(nonzero),
                            BranchKind::Cbz { nonzero, rt, .. } if rt.index() as usize == rd => {
                                Some(nonzero)
                            }
                            _ => None,
                        }
                        && reg_dead_at(&self.items, br_idx + 1, rd, 12)
                        && lbl_idx
                            .get(target.0 as usize)
                            .copied()
                            .flatten()
                            .is_some_and(|tidx| reg_dead_at(&self.items, tidx, rd, 12))
                    {
                        for g in 0..gap {
                            if has_anchors {
                                idx_map[i + 1 + g] = new_items.len() as u32;
                            }
                            new_items.push(self.items[i + 1 + g].clone());
                        }
                        if has_anchors {
                            idx_map[br_idx] = new_items.len() as u32;
                        }
                        new_items.push(Item::Branch {
                            kind: BranchKind::BCond(if nonzero { cond } else { cond.invert() }),
                            target,
                        });
                        changed = true;
                        i = br_idx + 1;
                        folded = true;
                        break;
                    }
                }
                if folded {
                    continue;
                }
            }
            // 3. `cmp r, #0; b.eq/b.ne L` -> `cbz/cbnz r, L`.
            if i + 1 < n
                && let Item::Word(w_cmp) = self.items[i]
                && let Some((size, rn)) = is_cmp_zero(w_cmp)
                && let Item::Branch {
                    kind: BranchKind::BCond(bcond @ (Cond::Eq | Cond::Ne)),
                    target,
                } = self.items[i + 1]
                && flags_dead_at(&self.items, i + 2, 16)
            {
                if has_anchors {
                    idx_map[i + 1] = new_items.len() as u32;
                }
                new_items.push(Item::Branch {
                    kind: BranchKind::Cbz {
                        nonzero: bcond == Cond::Ne,
                        size,
                        rt: Gpr::new(rn as u8),
                    },
                    target,
                });
                changed = true;
                i += 2;
                continue;
            }
            // 4. `mov r, #0` followed (within 0..=4 words) by zero-replaceable uses
            //    (`str`/`stur`/`stp`/`cmp`/`csel`) or dead before `str zr` / `stp zr, zr`.
            if let Item::Word(w_mov) = self.items[i]
                && let Some(rd) = is_mov_zero(w_mov)
            {
                if i + 1 < n
                    && let Item::Word(w_str) = self.items[i + 1]
                    && is_store_zr_no_use(w_str, rd)
                    && reg_dead_at(&self.items, i + 2, rd, 12)
                {
                    changed = true;
                    i += 1;
                    continue;
                }
                let mut k = i + 1;
                let limit = (i + 9).min(n);
                let mut rewrote_any = false;
                let mut last_rw = i;
                let mut dead_after = false;
                while k < limit {
                    let Item::Word(wk) = self.items[k] else {
                        break;
                    };
                    if let Some(new_wk) = try_rewrite_zero_use(wk, rd) {
                        if matches!(word_gpr_effect(new_wk, rd), RegEffect::Read) {
                            break;
                        }
                        self.items[k] = Item::Word(new_wk);
                        rewrote_any = true;
                        last_rw = k;
                        changed = true;
                        if matches!(word_gpr_effect(new_wk, rd), RegEffect::Kill) {
                            dead_after = true;
                            break;
                        }
                        k += 1;
                        continue;
                    }
                    match word_gpr_effect(wk, rd) {
                        RegEffect::None => k += 1,
                        RegEffect::Kill => {
                            dead_after = true;
                            break;
                        }
                        RegEffect::Read | RegEffect::Unknown => break,
                    }
                }
                if rewrote_any && (dead_after || reg_dead_at(&self.items, last_rw + 1, rd, 16)) {
                    i += 1;
                    continue;
                }
            }
            // 4b. `movz rS, #imm12` (`1..=4095`) followed (within 0..=8 words) by
            //     `add/adds/sub/subs/cmp/cmn` or `mov` using `rS`.
            if let Item::Word(w_mov) = self.items[i]
                && let Some((rd, imm12)) = is_mov_imm12(w_mov)
            {
                let mut k = i + 1;
                let limit = (i + 9).min(n);
                let mut rewrote_any = false;
                let mut last_rw = i;
                let mut dead_after = false;
                while k < limit {
                    let Item::Word(wk) = self.items[k] else {
                        break;
                    };
                    if let Some(new_wk) = try_rewrite_imm12_use(wk, rd, imm12) {
                        if matches!(word_gpr_effect(new_wk, rd), RegEffect::Read) {
                            break;
                        }
                        self.items[k] = Item::Word(new_wk);
                        rewrote_any = true;
                        last_rw = k;
                        changed = true;
                        if matches!(word_gpr_effect(new_wk, rd), RegEffect::Kill) {
                            dead_after = true;
                            break;
                        }
                        k += 1;
                        continue;
                    }
                    match word_gpr_effect(wk, rd) {
                        RegEffect::None => k += 1,
                        RegEffect::Kill => {
                            dead_after = true;
                            break;
                        }
                        RegEffect::Read | RegEffect::Unknown => break,
                    }
                }
                if rewrote_any && (dead_after || reg_dead_at(&self.items, last_rw + 1, rd, 16)) {
                    i += 1;
                    continue;
                }
            }
            // 5. Same-slot `[sp, #off]` store immediately followed by load.
            if i + 1 < n
                && let (&Item::Word(w1), &Item::Word(w2)) = (&self.items[i], &self.items[i + 1])
                && let Some((k1, rt1, rn1, off1)) = decode_ldst(w1)
                && let Some((k2, rt2, rn2, off2)) = decode_ldst(w2)
                && rn1 == 31
                && rn2 == 31
                && off1 == off2
            {
                match (k1, k2) {
                    (LdStKind::StrX, LdStKind::LdrX) if rt1 == rt2 && rt1 < 31 => {
                        new_items.push(Item::Word(w1));
                        if has_anchors {
                            idx_map[i + 1] = new_items.len() as u32;
                        }
                        changed = true;
                        i += 2;
                        continue;
                    }
                    (LdStKind::StrX, LdStKind::LdrX) if rt1 == 31 && rt2 < 31 => {
                        new_items.push(Item::Word(w1));
                        if has_anchors {
                            idx_map[i + 1] = new_items.len() as u32;
                        }
                        new_items.push(Item::Word(encode(&A64Inst::mov(
                            Size::X,
                            Gpr::new(rt2),
                            Gpr::ZR,
                        ))));
                        changed = true;
                        i += 2;
                        continue;
                    }
                    (LdStKind::StrX, LdStKind::LdrX) if rt1 < 31 && rt2 < 31 => {
                        new_items.push(Item::Word(w1));
                        if has_anchors {
                            idx_map[i + 1] = new_items.len() as u32;
                        }
                        new_items.push(Item::Word(encode(&A64Inst::mov(
                            Size::X,
                            Gpr::new(rt2),
                            Gpr::new(rt1),
                        ))));
                        changed = true;
                        i += 2;
                        continue;
                    }
                    (LdStKind::StrX | LdStKind::StrW, LdStKind::LdrW)
                        if rt1 == 31 && rt2 < 31 =>
                    {
                        new_items.push(Item::Word(w1));
                        if has_anchors {
                            idx_map[i + 1] = new_items.len() as u32;
                        }
                        new_items.push(Item::Word(encode(&A64Inst::mov(
                            Size::W,
                            Gpr::new(rt2),
                            Gpr::ZR,
                        ))));
                        changed = true;
                        i += 2;
                        continue;
                    }
                    (LdStKind::StrW, LdStKind::LdrW) if rt1 == rt2 && rt1 < 31 => {
                        let already_zext = new_items
                            .last()
                            .is_some_and(|it| matches!(*it, Item::Word(pw) if writes_zero_ext_32(pw, rt1)));
                        new_items.push(Item::Word(w1));
                        if has_anchors {
                            idx_map[i + 1] = new_items.len() as u32;
                        }
                        if !already_zext {
                            new_items.push(Item::Word(encode(&A64Inst::mov(
                                Size::W,
                                Gpr::new(rt1),
                                Gpr::new(rt1),
                            ))));
                        }
                        changed = true;
                        i += 2;
                        continue;
                    }
                    (LdStKind::StrX | LdStKind::StrW, LdStKind::LdrW)
                        if rt1 < 31 && rt2 < 31 =>
                    {
                        new_items.push(Item::Word(w1));
                        if has_anchors {
                            idx_map[i + 1] = new_items.len() as u32;
                        }
                        new_items.push(Item::Word(encode(&A64Inst::mov(
                            Size::W,
                            Gpr::new(rt2),
                            Gpr::new(rt1),
                        ))));
                        changed = true;
                        i += 2;
                        continue;
                    }
                    (LdStKind::StrX | LdStKind::StrW | LdStKind::StrB, LdStKind::LdrB)
                        if rt1 == 31 && rt2 < 31 =>
                    {
                        new_items.push(Item::Word(w1));
                        if has_anchors {
                            idx_map[i + 1] = new_items.len() as u32;
                        }
                        new_items.push(Item::Word(encode(&A64Inst::mov(
                            Size::W,
                            Gpr::new(rt2),
                            Gpr::ZR,
                        ))));
                        changed = true;
                        i += 2;
                        continue;
                    }
                    (LdStKind::StrB, LdStKind::LdrB) if rt1 < 31 && rt2 < 31 => {
                        new_items.push(Item::Word(w1));
                        if has_anchors {
                            idx_map[i + 1] = new_items.len() as u32;
                        }
                        new_items.push(Item::Word(encode(
                            &A64Inst::logic_imm(
                                LogicImmOp::And,
                                Size::W,
                                Gpr::new(rt2),
                                Gpr::new(rt1),
                                0xff,
                            )
                            .expect("0xff mask"),
                        )));
                        changed = true;
                        i += 2;
                        continue;
                    }
                    (LdStKind::StrQ, LdStKind::LdrQ) if rt1 == rt2 => {
                        new_items.push(Item::Word(w1));
                        if has_anchors {
                            idx_map[i + 1] = new_items.len() as u32;
                        }
                        changed = true;
                        i += 2;
                        continue;
                    }
                    _ => {}
                }
            }
            new_items.push(self.items[i].clone());
            i += 1;
        }
        if !changed {
            return;
        }
        if has_anchors {
            idx_map[n] = new_items.len() as u32;
            let mut remapped: Vec<(u32, u32)> = Vec::with_capacity(self.debug_anchors.len());
            for &(old_idx, ir_raw) in &self.debug_anchors {
                let new_idx = idx_map[(old_idx as usize).min(n)];
                if let Some(last) = remapped.last_mut()
                    && last.0 == new_idx
                {
                    last.1 = ir_raw;
                } else {
                    remapped.push((new_idx, ir_raw));
                }
            }
            self.debug_anchors = remapped;
        }
        self.items = new_items;
    }

    /// Post-regalloc binary-size, sign-extension, redundant-bool-mask, and multi-instruction
    /// redundant `mov wD, wD` cleanup:
    /// - `sxtb/sxth rD, rN; cmp rD, #0; b.lt/b.ge L` -> `tbnz/tbz rN, #7/#15, L` (when flags
    ///   and `rD` are dead on both paths).
    /// - `sxtb/sxth rD, rN; tbnz/tbz rD, #31/#63, L` -> `tbnz/tbz rN, #7/#15, L` (when `rD`
    ///   is dead on both paths).
    /// - `ldrb + sxtb -> ldrsb{w,x}` and `ldrh + sxth -> ldrsh{w,x}` (including `PageOff12LdSt1/2`
    ///   relocated loads, respecting writeback `rd != rn` and `rt_ldr` liveness).
    /// - Eliminates redundant `and wD/xD, rN, #1` when `rD == rN` and `rN` is provably `0|1`
    ///   within the current basic block (`movz #0|#1`, `mov r, zr`, `cset`, `and #1`,
    ///   `lsr w, #31`, `lsr x, #63`, `mov` copy, or `and`/`orr`/`eor` preserving bit-0-only).
    /// - Eliminates redundant `mov wD, wD` within the current basic block when `wD` already
    ///   has zeroed upper 32 bits across intervening unrelated instructions.
    pub fn peephole_size_and_bool_cleanup(&mut self) {
        use super::inst::LogicImmOp;
        let n = self.items.len();
        if n < 2 {
            return;
        }
        let and_1_w_base = encode(
            &A64Inst::logic_imm(LogicImmOp::And, Size::W, Gpr::new(0), Gpr::new(0), 1).unwrap(),
        );
        let and_1_x_base = encode(
            &A64Inst::logic_imm(LogicImmOp::And, Size::X, Gpr::new(0), Gpr::new(0), 1).unwrap(),
        );
        let and_ff_w_base = encode(
            &A64Inst::logic_imm(LogicImmOp::And, Size::W, Gpr::new(0), Gpr::new(0), 0xff).unwrap(),
        );
        let and_ff_x_base = encode(
            &A64Inst::logic_imm(LogicImmOp::And, Size::X, Gpr::new(0), Gpr::new(0), 0xff).unwrap(),
        );
        let tst_1_w_base = encode(
            &A64Inst::logic_imm(LogicImmOp::Ands, Size::W, Gpr::ZR, Gpr::new(0), 1).unwrap(),
        );
        let tst_1_x_base = encode(
            &A64Inst::logic_imm(LogicImmOp::Ands, Size::X, Gpr::ZR, Gpr::new(0), 1).unwrap(),
        );
        let decode_sxt_b_h = |w: u32| -> Option<(u8, bool, usize, usize)> {
            let rd = (w & 0x1F) as usize;
            let rn = ((w >> 5) & 0x1F) as usize;
            if rd >= 31 || rn >= 31 {
                return None;
            }
            match w & 0xFFFF_FC00 {
                0x1300_1C00 => Some((7, false, rd, rn)),  // sxtb wD, wN
                0x9340_1C00 => Some((7, true, rd, rn)),   // sxtb xD, xN
                0x1300_3C00 => Some((15, false, rd, rn)), // sxth wD, wN
                0x9340_3C00 => Some((15, true, rd, rn)),  // sxth xD, xN
                _ => None,
            }
        };
        let decode_ldrb_ldrh = |w: u32| -> Option<(bool, usize, usize, bool)> {
            let size = w >> 30;
            if size >= 2 {
                return None;
            }
            let rt = (w & 0x1F) as usize;
            let rn = ((w >> 5) & 0x1F) as usize;
            let is_unsigned = (w & 0x3BC0_0000) == 0x3940_0000;
            let is_other = (w & 0x3BC0_0000) == 0x3840_0000
                && ((w & 0x0020_0000) == 0 || (w & 0x0000_0C00) == 0x0000_0800);
            if !is_unsigned && !is_other {
                return None;
            }
            let is_writeback = is_other
                && (w & 0x0020_0000) == 0
                && matches!((w >> 10) & 3, 1 | 3);
            Some((size == 1, rt, rn, is_writeback))
        };
        let is_cmp_zero_any = |w: u32| -> Option<(bool, usize)> {
            if (w & 0x7FFF_FC1F) == 0x7100_001F {
                let rn = ((w >> 5) & 0x1F) as usize;
                (rn < 31).then_some(((w >> 31) != 0, rn))
            } else {
                None
            }
        };
        let is_and_1 = |w: u32| -> Option<(usize, usize)> {
            let m = w & 0xFFFF_FC00;
            if m == and_1_w_base || m == and_1_x_base {
                let rd = (w & 0x1F) as usize;
                let rn = ((w >> 5) & 0x1F) as usize;
                if rd < 31 && rn < 31 {
                    return Some((rd, rn));
                }
            }
            None
        };
        let is_and_ff = |w: u32| -> Option<(usize, usize)> {
            let m = w & 0xFFFF_FC00;
            if m == and_ff_w_base || m == and_ff_x_base {
                let rd = (w & 0x1F) as usize;
                let rn = ((w >> 5) & 0x1F) as usize;
                if rd < 31 && rn < 31 {
                    return Some((rd, rn));
                }
            }
            None
        };
        let is_tst_1 = |w: u32| -> Option<(Size, usize)> {
            let m = w & 0xFFFF_FC1F;
            if m == tst_1_w_base {
                let rn = ((w >> 5) & 0x1F) as usize;
                return (rn < 31).then_some((Size::W, rn));
            }
            if m == tst_1_x_base {
                let rn = ((w >> 5) & 0x1F) as usize;
                return (rn < 31).then_some((Size::X, rn));
            }
            None
        };
        let is_fmov_self = |w: u32| -> Option<(bool, usize)> {
            let m = w & 0xFFFF_FC00;
            if m != 0x1E20_4000 && m != 0x1E60_4000 {
                return None;
            }
            let rd = (w & 0x1F) as usize;
            let rn = ((w >> 5) & 0x1F) as usize;
            (rd == rn).then_some((m == 0x1E60_4000, rd))
        };
        let is_cmp_word = |w: u32| -> bool {
            // `cmp`/`cmn` immediate, shifted register, or extended register (`rd == 31`).
            (w & 0x7F80_001F) == 0x7100_001F
                || (w & 0x7F80_001F) == 0x3100_001F
                || (w & 0x7F20_001F) == 0x6B00_001F
                || (w & 0x7FE0_001F) == 0x6B20_001F
                || (w & 0x7F20_001F) == 0x2B00_001F
                || (w & 0x7FE0_001F) == 0x2B20_001F
        };
        // Fast pre-scan: exit immediately when nothing can match.
        let has_cand = self.items.iter().any(|it| match *it {
            Item::Word(w) => {
                decode_sxt_b_h(w).is_some()
                    || is_and_1(w).is_some()
                    || is_and_ff(w).is_some()
                    || is_tst_1(w).is_some()
                    || is_mov_w_self(w).is_some()
                    || is_mov_x_self(w)
                    || is_fmov_self(w).is_some()
                    || is_cmp_word(w)
            }
            _ => false,
        });
        if !has_cand {
            return;
        }
        let lbl_idx = build_label_target_idx(&self.items, self.labels as usize);
        let has_anchors = !self.debug_anchors.is_empty();
        let mut idx_map: Vec<u32> = if has_anchors { vec![0; n + 1] } else { Vec::new() };
        let mut new_items: Vec<Item> = Vec::with_capacity(n);
        let mut bool_mask = 0u32;
        let mut byte_mask = 0u32;
        let mut zext32_mask = 0u32;
        let mut zext_fp_s_mask = 0u32;
        let mut zext_fp_d_mask = 0u32;
        let mut last_word_src: Option<usize> = None;
        let mut last_cmp_word: Option<u32> = None;
        let mut i = 0usize;
        let mut changed = false;

        let update_fp_zext_masks = |w: u32, zext_s: &mut u32, zext_d: &mut u32| {
            let rd = (w & 0x1F) as usize;
            let scalar_dst_is_d: Option<bool> = if (w & 0xFF20_7C00) == 0x1E20_4000 {
                let src_ftype = (w >> 22) & 3;
                let opc = (w >> 15) & 0x3F;
                if (0b000100..=0b000111).contains(&opc) {
                    match opc & 3 {
                        0 => Some(false),
                        1 => Some(true),
                        _ => None,
                    }
                } else {
                    match src_ftype {
                        0 => Some(false),
                        1 => Some(true),
                        _ => None,
                    }
                }
            } else if (w & 0xFF20_0C00) == 0x1E20_0800
                || (w & 0xFF20_0C00) == 0x1E20_0C00
                || (w & 0xFF20_1FE0) == 0x1E20_1000
                || (w & 0xFF00_0000) == 0x1F00_0000
            {
                match (w >> 22) & 3 {
                    0 => Some(false),
                    1 => Some(true),
                    _ => None,
                }
            } else if (w & 0x7F20_FC00) == 0x1E20_0000 {
                let opc = (w >> 16) & 7;
                let rmode = (w >> 19) & 3;
                if matches!(opc, 0b010 | 0b011) || (opc == 0b111 && rmode == 0) {
                    match (w >> 22) & 3 {
                        0 => Some(false),
                        1 => Some(true),
                        _ => None,
                    }
                } else if opc == 0b111 {
                    // `fmov vD.d[1], xN` writes upper 64 bits of `vD`.
                    *zext_s &= !(1u32 << rd);
                    *zext_d &= !(1u32 << rd);
                    return;
                } else if matches!(opc, 0b000 | 0b001 | 0b110) {
                    // `fcvtzs`/`fcvtzu`/`fmov` to GPR: leaves FP regs intact.
                    return;
                } else {
                    *zext_s = 0;
                    *zext_d = 0;
                    return;
                }
            } else if (w & 0xFF20_FC07) == 0x1E20_2000 {
                return;
            } else if (w & 0x3F00_0000) == 0x3D00_0000
                || ((w & 0x3F20_0000) == 0x3C00_0000 && matches!((w >> 10) & 3, 0 | 1 | 3))
                || (w & 0x3F20_0C00) == 0x3C20_0800
            {
                let size = w >> 30;
                let opc = (w >> 22) & 3;
                match opc {
                    0 => return, // str b/h/s/d leaves FP regs intact
                    2 if size == 0 => return, // str q leaves FP regs intact
                    1 => Some(size == 3), // ldr b/h/s (false) or ldr d (true)
                    3 if size == 0 => {
                        // ldr q clobbers all 128 bits of rd
                        *zext_s &= !(1u32 << rd);
                        *zext_d &= !(1u32 << rd);
                        return;
                    }
                    _ => None,
                }
            } else if (w & 0x3C00_0000) == 0x2C00_0000 && matches!((w >> 23) & 7, 1..=3) {
                let is_load = ((w >> 22) & 1) != 0;
                if !is_load {
                    return; // stp s/d/q leaves FP regs intact
                }
                let rt2 = ((w >> 10) & 0x1F) as usize;
                match w >> 30 {
                    0 => {
                        *zext_s |= (1u32 << rd) | (1u32 << rt2);
                        *zext_d |= (1u32 << rd) | (1u32 << rt2);
                    }
                    1 => {
                        *zext_s &= !((1u32 << rd) | (1u32 << rt2));
                        *zext_d |= (1u32 << rd) | (1u32 << rt2);
                    }
                    2 => {
                        *zext_s &= !((1u32 << rd) | (1u32 << rt2));
                        *zext_d &= !((1u32 << rd) | (1u32 << rt2));
                    }
                    _ => {
                        *zext_s = 0;
                        *zext_d = 0;
                    }
                }
                return;
            } else if (w & 0xFFF8_FC00) == 0x2F00_E400
                || (w & 0xFFF8_FC00) == 0x0F00_E400
                || (w & 0xFF80_FC00) == 0x0F00_8400
                || (w & 0xFFFF_FC00) == 0x0E20_5800
                || (w & 0xFFE0_FC00) == 0x0E20_1C00
            {
                // 64-bit (`Q == 0`) `movi d/8b`, `shrn.{8b,4h,2s}`, `cnt.8b`, `and.8b`
                // all zero bits `127..64` of `vD`.
                Some(true)
            } else {
                let is_pure_int = w == 0xD503_201F
                    || ((w & 0x0400_0000) == 0 && written_gpr_mask_for_cse(w) != u32::MAX);
                if !is_pure_int {
                    *zext_s = 0;
                    *zext_d = 0;
                }
                return;
            };
            match scalar_dst_is_d {
                Some(false) => {
                    *zext_s |= 1u32 << rd;
                    *zext_d |= 1u32 << rd;
                }
                Some(true) => {
                    *zext_s &= !(1u32 << rd);
                    *zext_d |= 1u32 << rd;
                }
                None => {
                    *zext_s = 0;
                    *zext_d = 0;
                }
            }
        };

        let update_masks = |w: u32, bool_mask: &mut u32, byte_mask: &mut u32, zext32_mask: &mut u32| {
            let rd = (w & 0x1F) as usize;
            let rn = ((w >> 5) & 0x1F) as usize;
            let rm = ((w >> 16) & 0x1F) as usize;
            // Clear overwritten GPRs fail-closed before recording new properties.
            let wmask = written_gpr_mask_for_cse(w);
            if wmask == u32::MAX {
                *bool_mask = 0;
                *byte_mask = 0;
                *zext32_mask = 0;
                return;
            }
            *bool_mask &= !wmask;
            *byte_mask &= !wmask;
            *zext32_mask &= !wmask;

            // Track 32-bit zero-extension (`writes_zero_ext_32`).
            if (w & 0xFE40_0000) == 0x2840_0000 {
                let rt2 = ((w >> 10) & 0x1F) as usize;
                let mode_bits = (w >> 23) & 7;
                let wb_rn = if matches!(mode_bits, 0b001 | 0b011) { rn } else { 31 };
                if rd < 31 && rd != wb_rn {
                    *zext32_mask |= 1u32 << rd;
                }
                if rt2 < 31 && rt2 != wb_rn {
                    *zext32_mask |= 1u32 << rt2;
                }
            } else if rd < 31 && writes_zero_ext_32(w, rd as u8) {
                *zext32_mask |= 1u32 << rd;
            }

            // Track provably `0 | 1` GPRs (bits `63..1` all zero) and `0..=0xff` GPRs (bits `63..8` all zero).
            if rd >= 31 {
                return;
            }
            let is_ubfx_1bit = ((w & 0xFFC0_0000) == 0x5300_0000
                && ((w >> 16) & 0x3F) == ((w >> 10) & 0x3F)
                && ((w >> 16) & 0x3F) < 32)
                || ((w & 0xFFC0_0000) == 0xD340_0000
                    && ((w >> 16) & 0x3F) == ((w >> 10) & 0x3F));
            let produces_bool = (w & 0x7FFF_FFC0) == 0x5280_0000 // movz w/x, #0|#1
                || (w & 0x7FFF_FFE0) == 0x2A1F_03E0              // mov w/x, zr
                || ((w & 0x7FFF_0FE0) == 0x1A9F_07E0 && ((w >> 12) & 0xF) < 14) // cset/csinc w/x, zr, zr
                || (w & 0xFFFF_FC00) == and_1_w_base             // and w, _, #1
                || (w & 0xFFFF_FC00) == and_1_x_base             // and x, _, #1
                || is_ubfx_1bit;                                 // ubfx w/x, _, #lsb, #1 (incl. lsr #31/#63)
            if produces_bool {
                *bool_mask |= 1u32 << rd;
                *byte_mask |= 1u32 << rd;
                return;
            }
            let is_ldrb = (w & 0xFFC0_0000) == 0x3940_0000
                || ((w & 0xFFE0_0000) == 0x3840_0000
                    && match (w >> 10) & 3 {
                        0 => true,
                        1 | 3 => rd != rn,
                        _ => false,
                    })
                || (w & 0xFFE0_0C00) == 0x3860_0800;
            let immr = (w >> 16) & 0x3F;
            let imms = (w >> 10) & 0x3F;
            let is_ubfx_byte = ((w & 0xFFC0_0000) == 0x5300_0000
                && imms >= immr
                && imms - immr < 8
                && imms < 32)
                || ((w & 0xFFC0_0000) == 0xD340_0000 && imms >= immr && imms - immr < 8);
            let is_umov_b = (w & 0xFFE0_FC00) == 0x0E00_3C00 && ((w >> 16) & 1) == 1;
            let produces_byte = (w & 0x7FFF_E000) == 0x5280_0000 // movz w/x, #0..=255
                || (w & 0xFFFF_FC00) == and_ff_w_base            // and w, _, #0xff
                || (w & 0xFFFF_FC00) == and_ff_x_base            // and x, _, #0xff
                || is_ldrb
                || is_ubfx_byte
                || is_umov_b;
            if produces_byte {
                *byte_mask |= 1u32 << rd;
                return;
            }
            // `mov wD/xD, rM` (`orr rD, zr, rM`) propagates boolness & byteness.
            if (w & 0x7FE0_FFE0) == 0x2A00_03E0 {
                if rm == 31 || ((*bool_mask >> rm) & 1) != 0 {
                    *bool_mask |= 1u32 << rd;
                }
                if rm == 31 || ((*byte_mask >> rm) & 1) != 0 {
                    *byte_mask |= 1u32 << rd;
                }
                return;
            }
            let rn_bool = rn == 31 || ((*bool_mask >> rn) & 1) != 0;
            let rm_bool = rm == 31 || ((*bool_mask >> rm) & 1) != 0;
            let rn_byte = rn == 31 || ((*byte_mask >> rn) & 1) != 0;
            let rm_byte = rm == 31 || ((*byte_mask >> rm) & 1) != 0;
            // `and` preserves `0|1` / `0..=0xff` if either operand does; `orr`/`eor` need both.
            if ((w & 0x7FE0_FC00) == 0x0A00_0000 && (rn_bool || rm_bool))
                || (matches!(w & 0x7FE0_FC00, 0x2A00_0000 | 0x4A00_0000) && rn_bool && rm_bool)
            {
                *bool_mask |= 1u32 << rd;
            }
            if ((w & 0x7FE0_FC00) == 0x0A00_0000 && (rn_byte || rm_byte))
                || (matches!(w & 0x7FE0_FC00, 0x2A00_0000 | 0x4A00_0000) && rn_byte && rm_byte)
            {
                *byte_mask |= 1u32 << rd;
            }
            // `csel rD, rN, rM, cond` preserves `{0,1}` / `{0..=0xff}` when both arms do;
            // `csinc rD, rN, zr, cond` preserves `{0,1}` when `rN` is `{0,1}` (since `zr + 1 == 1`).
            if (w & 0x7FE0_0C00) == 0x1A80_0000 {
                if rn_bool && rm_bool {
                    *bool_mask |= 1u32 << rd;
                }
                if rn_byte && rm_byte {
                    *byte_mask |= 1u32 << rd;
                }
            } else if (w & 0x7FFF_0C00) == 0x1A9F_0400 && rn_bool {
                *bool_mask |= 1u32 << rd;
                *byte_mask |= 1u32 << rd;
            }
        };

        while i < n {
            if has_anchors {
                idx_map[i] = new_items.len() as u32;
            }
            // 1. `sxtb/sxth rD, rN; cmp rD, #0; b.lt/b.ge L` -> `tbnz/tbz rN, #7/#15, L`.
            // Guard: a 32-bit `sxtb wD`/`sxth wD` zero-extends bits 63..32, so a 64-bit `cmp xD, #0`
            // sees a non-negative `i64` even when bit 7/15 is set; require `!cmp_is_64 || is_64`.
            if i + 2 < n
                && let Item::Word(w_sxt) = self.items[i]
                && let Some((sign_bit, is_64, rd_sxt, rn_sxt)) = decode_sxt_b_h(w_sxt)
                && let Item::Word(w_cmp) = self.items[i + 1]
                && let Some((cmp_is_64, cmp_rn)) = is_cmp_zero_any(w_cmp)
                && cmp_rn == rd_sxt
                && (!cmp_is_64 || is_64)
                && let Item::Branch {
                    kind: BranchKind::BCond(bcond @ (Cond::Lt | Cond::Ge)),
                    target,
                } = self.items[i + 2]
                && flags_dead_at(&self.items, i + 3, 16)
                && reg_dead_at(&self.items, i + 3, rd_sxt, 12)
                && lbl_idx
                    .get(target.0 as usize)
                    .copied()
                    .flatten()
                    .is_some_and(|tidx| reg_dead_at(&self.items, tidx, rd_sxt, 12))
            {
                if has_anchors {
                    idx_map[i + 1] = new_items.len() as u32;
                    idx_map[i + 2] = new_items.len() as u32;
                }
                new_items.push(Item::Branch {
                    kind: BranchKind::Tbz {
                        nonzero: bcond == Cond::Lt,
                        rt: Gpr::new(rn_sxt as u8),
                        bit: sign_bit,
                    },
                    target,
                });
                bool_mask = 0;
                byte_mask = 0;
                zext32_mask = 0;
                zext_fp_s_mask = 0;
                zext_fp_d_mask = 0;
                last_word_src = None;
                last_cmp_word = None;
                changed = true;
                i += 3;
                continue;
            }
            // 2. `sxtb/sxth rD, rN; tbz/tbnz rD, #31/#63, L` -> `tbz/tbnz rN, #7/#15, L`.
            if i + 1 < n
                && let Item::Word(w_sxt) = self.items[i]
                && let Some((sign_bit, is_64, rd_sxt, rn_sxt)) = decode_sxt_b_h(w_sxt)
                && let Item::Branch {
                    kind: BranchKind::Tbz { nonzero, rt, bit },
                    target,
                } = self.items[i + 1]
                && rt.index() as usize == rd_sxt
                && (bit == 31 || (is_64 && bit == 63))
                && reg_dead_at(&self.items, i + 2, rd_sxt, 12)
                && lbl_idx
                    .get(target.0 as usize)
                    .copied()
                    .flatten()
                    .is_some_and(|tidx| reg_dead_at(&self.items, tidx, rd_sxt, 12))
            {
                if has_anchors {
                    idx_map[i + 1] = new_items.len() as u32;
                }
                new_items.push(Item::Branch {
                    kind: BranchKind::Tbz {
                        nonzero,
                        rt: Gpr::new(rn_sxt as u8),
                        bit: sign_bit,
                    },
                    target,
                });
                bool_mask = 0;
                byte_mask = 0;
                zext32_mask = 0;
                zext_fp_s_mask = 0;
                zext_fp_d_mask = 0;
                last_word_src = None;
                last_cmp_word = None;
                changed = true;
                i += 2;
                continue;
            }
            // 3. `ldrb + sxtb -> ldrsb{w,x}` and `ldrh + sxth -> ldrsh{w,x}`.
            if i + 1 < n
                && let Item::Word(w_sxt) = self.items[i + 1]
                && let Some((sign_bit, is_64, rd_sxt, rn_sxt)) = decode_sxt_b_h(w_sxt)
            {
                let wanted_half = sign_bit == 15;
                match &self.items[i] {
                    Item::Word(w_ldr) => {
                        if let Some((is_half, rt_ldr, rn_ldr, is_wb)) = decode_ldrb_ldrh(*w_ldr)
                            && is_half == wanted_half
                            && rt_ldr == rn_sxt
                            && (!is_wb || rd_sxt != rn_ldr)
                            && (rd_sxt == rt_ldr || reg_dead_at(&self.items, i + 2, rt_ldr, 12))
                        {
                            let new_opc = if is_64 { 2u32 } else { 3u32 };
                            let fused = (*w_ldr & !((3u32 << 22) | 0x1F))
                                | (new_opc << 22)
                                | (rd_sxt as u32);
                            if has_anchors {
                                idx_map[i + 1] = new_items.len() as u32;
                            }
                            new_items.push(Item::Word(fused));
                            update_masks(fused, &mut bool_mask, &mut byte_mask, &mut zext32_mask);
                            update_fp_zext_masks(fused, &mut zext_fp_s_mask, &mut zext_fp_d_mask);
                            last_word_src = None;
                            last_cmp_word = None;
                            changed = true;
                            i += 2;
                            continue;
                        }
                    }
                    Item::Reloc {
                        word: w_ldr,
                        kind,
                        sym,
                        addend,
                    } if matches!(
                        (wanted_half, *kind),
                        (false, RelocKind::PageOff12LdSt1) | (true, RelocKind::PageOff12LdSt2)
                    ) => {
                        if let Some((is_half, rt_ldr, _rn_ldr, is_wb)) = decode_ldrb_ldrh(*w_ldr)
                            && is_half == wanted_half
                            && !is_wb
                            && rt_ldr == rn_sxt
                            && (rd_sxt == rt_ldr || reg_dead_at(&self.items, i + 2, rt_ldr, 12))
                        {
                            let new_opc = if is_64 { 2u32 } else { 3u32 };
                            let fused = (*w_ldr & !((3u32 << 22) | 0x1F))
                                | (new_opc << 22)
                                | (rd_sxt as u32);
                            if has_anchors {
                                idx_map[i + 1] = new_items.len() as u32;
                            }
                            new_items.push(Item::Reloc {
                                word: fused,
                                kind: *kind,
                                sym: *sym,
                                addend: *addend,
                            });
                            bool_mask = 0;
                            byte_mask = 0;
                            zext32_mask = 0;
                            zext_fp_s_mask = 0;
                            zext_fp_d_mask = 0;
                            last_word_src = None;
                            last_cmp_word = None;
                            changed = true;
                            i += 2;
                            continue;
                        }
                    }
                    _ => {}
                }
            }
            // 4. `tst rN, #1; b.eq/b.ne L` on known `{0,1}` reg -> `cbz/cbnz rN, L`.
            if i + 1 < n
                && let Item::Word(w_tst) = self.items[i]
                && let Some((size, rn)) = is_tst_1(w_tst)
                && ((bool_mask >> rn) & 1) != 0
                && let Item::Branch {
                    kind: BranchKind::BCond(bcond @ (Cond::Eq | Cond::Ne)),
                    target,
                } = self.items[i + 1]
                && flags_dead_at(&self.items, i + 2, 16)
                && lbl_idx
                    .get(target.0 as usize)
                    .copied()
                    .flatten()
                    .is_some_and(|tidx| flags_dead_at(&self.items, tidx, 16))
            {
                if has_anchors {
                    idx_map[i + 1] = new_items.len() as u32;
                }
                new_items.push(Item::Branch {
                    kind: BranchKind::Cbz {
                        nonzero: bcond == Cond::Ne,
                        size,
                        rt: Gpr::new(rn as u8),
                    },
                    target,
                });
                bool_mask = 0;
                byte_mask = 0;
                zext32_mask = 0;
                zext_fp_s_mask = 0;
                zext_fp_d_mask = 0;
                last_word_src = None;
                last_cmp_word = None;
                changed = true;
                i += 2;
                continue;
            }
            // 4b. Fold `and {w,x}D, {w,x}N, #1; tst {w,x}D, #1`:
            //     emit `tst {w,x}N, #1` if `D` is dead, else `ands {w,x}D, {w,x}N, #1`.
            if i + 1 < n
                && let Item::Word(w_and) = self.items[i]
                && let Some((rd, rn)) = is_and_1(w_and)
                && let Item::Word(w_tst) = self.items[i + 1]
                && let Some((_tst_sz, tst_rn)) = is_tst_1(w_tst)
                && tst_rn == rd
            {
                let and_sz = if (w_and >> 31) != 0 { Size::X } else { Size::W };
                let dst = if reg_dead_at(&self.items, i + 2, rd, 12) {
                    Gpr::ZR
                } else {
                    Gpr::new(rd as u8)
                };
                let fused = encode(
                    &A64Inst::logic_imm(LogicImmOp::Ands, and_sz, dst, Gpr::new(rn as u8), 1)
                        .expect("1 is a bitmask"),
                );
                if has_anchors {
                    idx_map[i + 1] = new_items.len() as u32;
                }
                new_items.push(Item::Word(fused));
                update_masks(fused, &mut bool_mask, &mut byte_mask, &mut zext32_mask);
                if !dst.is_zr() {
                    bool_mask |= 1u32 << rd;
                    byte_mask |= 1u32 << rd;
                }
                update_fp_zext_masks(fused, &mut zext_fp_s_mask, &mut zext_fp_d_mask);
                last_word_src = None;
                last_cmp_word = None;
                changed = true;
                i += 2;
                continue;
            }
            // 5. Redundant `and wD/xD, rN, #1` when `rN` is already `{0,1}` (drop if `rd == rn`,
            //    retarget `cset rN, cc` / `movz rN, #0|#1` to `rD` if immediately adjacent
            //    without an intervening `Item::Bind` and `rN` is dead, else `mov wD, wN`).
            if let Item::Word(w) = self.items[i] {
                if let Some((rd, rn)) = is_and_1(w)
                    && ((bool_mask >> rn) & 1) != 0
                {
                    if rd == rn {
                        last_word_src = None;
                        last_cmp_word = None;
                        changed = true;
                        i += 1;
                        continue;
                    }
                    if i > 0
                        && last_word_src == Some(i - 1)
                        && let Some(&Item::Word(pw)) = new_items.last()
                        && (((pw & 0x7FFF_0FE0) == 0x1A9F_07E0 && ((pw >> 12) & 0xF) < 14)
                            || (pw & 0x7FFF_FFC0) == 0x5280_0000)
                        && (pw & 0x1F) as usize == rn
                        && reg_dead_at(&self.items, i + 1, rn, 12)
                    {
                        let new_def = (pw & !0x1F) | (rd as u32);
                        *new_items.last_mut().unwrap() = Item::Word(new_def);
                        if has_anchors {
                            idx_map[i] = new_items.len().saturating_sub(1) as u32;
                        }
                        bool_mask &= !(1u32 << rn);
                        byte_mask &= !(1u32 << rn);
                        zext32_mask &= !(1u32 << rn);
                        update_masks(new_def, &mut bool_mask, &mut byte_mask, &mut zext32_mask);
                        last_word_src = None;
                        last_cmp_word = None;
                        changed = true;
                        i += 1;
                        continue;
                    }
                    let mov_w = encode(&A64Inst::mov(
                        Size::W,
                        Gpr::new(rd as u8),
                        Gpr::new(rn as u8),
                    ));
                    update_masks(mov_w, &mut bool_mask, &mut byte_mask, &mut zext32_mask);
                    new_items.push(Item::Word(mov_w));
                    last_word_src = None;
                    last_cmp_word = None;
                    changed = true;
                    i += 1;
                    continue;
                }
                // 5b. Redundant `and wD/xD, rN, #0xff` when `rN` is already `0..=0xff`
                //     (e.g. from `ldrb`, `movz #0..=255`, `ubfx #<=8`, `umov.b`, `and #0xff`).
                if let Some((rd, rn)) = is_and_ff(w)
                    && ((byte_mask >> rn) & 1) != 0
                {
                    if rd == rn {
                        last_word_src = None;
                        last_cmp_word = None;
                        changed = true;
                        i += 1;
                        continue;
                    }
                    if i > 0
                        && last_word_src == Some(i - 1)
                        && let Some(&Item::Word(pw)) = new_items.last()
                        && (pw & 0x7FFF_E000) == 0x5280_0000
                        && (pw & 0x1F) as usize == rn
                        && reg_dead_at(&self.items, i + 1, rn, 12)
                    {
                        let new_def = (pw & !0x1F) | (rd as u32);
                        *new_items.last_mut().unwrap() = Item::Word(new_def);
                        if has_anchors {
                            idx_map[i] = new_items.len().saturating_sub(1) as u32;
                        }
                        bool_mask &= !(1u32 << rn);
                        byte_mask &= !(1u32 << rn);
                        zext32_mask &= !(1u32 << rn);
                        update_masks(new_def, &mut bool_mask, &mut byte_mask, &mut zext32_mask);
                        last_word_src = None;
                        last_cmp_word = None;
                        changed = true;
                        i += 1;
                        continue;
                    }
                    let mov_w = encode(&A64Inst::mov(
                        Size::W,
                        Gpr::new(rd as u8),
                        Gpr::new(rn as u8),
                    ));
                    update_masks(mov_w, &mut bool_mask, &mut byte_mask, &mut zext32_mask);
                    new_items.push(Item::Word(mov_w));
                    last_word_src = None;
                    last_cmp_word = None;
                    changed = true;
                    i += 1;
                    continue;
                }
                // 6. Drop stray `mov xD, xD`.
                if is_mov_x_self(w) {
                    last_word_src = None;
                    last_cmp_word = None;
                    changed = true;
                    i += 1;
                    continue;
                }
                // 7. Redundant `mov wD, wD` when upper 32 bits of `xD` are already zeroed.
                if let Some(target) = is_mov_w_self(w) {
                    if ((zext32_mask >> target) & 1) != 0 {
                        last_word_src = None;
                        last_cmp_word = None;
                        changed = true;
                        i += 1;
                        continue;
                    }
                    zext32_mask |= 1u32 << target;
                    new_items.push(Item::Word(w));
                    last_word_src = Some(i);
                    last_cmp_word = None;
                    i += 1;
                    continue;
                }
                // 8. Elide no-op `fmov sN, sN` / `fmov dN, dN` when upper vector bits are already zero.
                if let Some((is_d, rd)) = is_fmov_self(w) {
                    let mask = if is_d { zext_fp_d_mask } else { zext_fp_s_mask };
                    if ((mask >> rd) & 1) != 0 {
                        last_word_src = None;
                        last_cmp_word = None;
                        changed = true;
                        i += 1;
                        continue;
                    }
                    if is_d {
                        zext_fp_s_mask &= !(1u32 << rd);
                        zext_fp_d_mask |= 1u32 << rd;
                    } else {
                        zext_fp_s_mask |= 1u32 << rd;
                        zext_fp_d_mask |= 1u32 << rd;
                    }
                    new_items.push(Item::Word(w));
                    last_word_src = Some(i);
                    last_cmp_word = None;
                    i += 1;
                    continue;
                }
                // 9. Drop identical consecutive `cmp`/`cmn` separated only by `b.cond`.
                if is_cmp_word(w) {
                    if last_cmp_word == Some(w) {
                        last_word_src = None;
                        changed = true;
                        i += 1;
                        continue;
                    }
                    update_masks(w, &mut bool_mask, &mut byte_mask, &mut zext32_mask);
                    update_fp_zext_masks(w, &mut zext_fp_s_mask, &mut zext_fp_d_mask);
                    new_items.push(Item::Word(w));
                    last_word_src = Some(i);
                    last_cmp_word = Some(w);
                    i += 1;
                    continue;
                }
                update_masks(w, &mut bool_mask, &mut byte_mask, &mut zext32_mask);
                update_fp_zext_masks(w, &mut zext_fp_s_mask, &mut zext_fp_d_mask);
                new_items.push(Item::Word(w));
                last_word_src = Some(i);
                last_cmp_word = None;
                i += 1;
                continue;
            }
            if let Item::PoolLoad { dst, .. } = self.items[i] {
                match dst {
                    PoolDst::W(g) => {
                        if g.index() < 31 {
                            bool_mask &= !(1u32 << g.index());
                            byte_mask &= !(1u32 << g.index());
                            zext32_mask |= 1u32 << g.index();
                        }
                    }
                    PoolDst::X(g) => {
                        if g.index() < 31 {
                            bool_mask &= !(1u32 << g.index());
                            byte_mask &= !(1u32 << g.index());
                            zext32_mask &= !(1u32 << g.index());
                        }
                    }
                    PoolDst::S(v) => {
                        zext_fp_s_mask |= 1u32 << v.hw();
                        zext_fp_d_mask |= 1u32 << v.hw();
                    }
                    PoolDst::D(v) => {
                        zext_fp_s_mask &= !(1u32 << v.hw());
                        zext_fp_d_mask |= 1u32 << v.hw();
                    }
                    PoolDst::Q(v) => {
                        zext_fp_s_mask &= !(1u32 << v.hw());
                        zext_fp_d_mask &= !(1u32 << v.hw());
                    }
                }
                last_cmp_word = None;
            } else {
                bool_mask = 0;
                byte_mask = 0;
                zext32_mask = 0;
                zext_fp_s_mask = 0;
                zext_fp_d_mask = 0;
                if !matches!(
                    self.items[i],
                    Item::Branch {
                        kind: BranchKind::BCond(_),
                        ..
                    }
                ) {
                    last_cmp_word = None;
                }
            }
            last_word_src = None;
            new_items.push(self.items[i].clone());
            i += 1;
        }
        if !changed {
            return;
        }
        if has_anchors {
            idx_map[n] = new_items.len() as u32;
            let mut remapped: Vec<(u32, u32)> = Vec::with_capacity(self.debug_anchors.len());
            for &(old_idx, ir_raw) in &self.debug_anchors {
                let new_idx = idx_map[(old_idx as usize).min(n)];
                if let Some(last) = remapped.last_mut()
                    && last.0 == new_idx
                {
                    last.1 = ir_raw;
                } else {
                    remapped.push((new_idx, ir_raw));
                }
            }
            self.debug_anchors = remapped;
        }
        self.items = new_items;
    }

    /// Fuses `adrp xN, sym+add@PAGE; add xN, xN, sym+add@PAGEOFF; ldr/str Rt, [xN, #0]`
    /// into `adrp xN, sym+add@PAGE; ldr/str Rt, [xN, sym+add@PAGEOFF]` whenever `sym+add`
    /// is provably aligned to at least `access_size` (`1` always safe; `2/4/8/16` require
    /// `sym_aligns[sym] >= access_size && addend % access_size == 0` so Mach-O
    /// `ARM64_RELOC_PAGEOFF12` always links cleanly), `xN` is overwritten by the load or
    /// dead afterwards, and `Rt != xN` for stores.
    ///
    /// Also performs intra-block full-address CSE on repeated
    /// `adrp xB, sym+add@PAGE; add xB, xB, sym+add@PAGEOFF` pairs (reusing an earlier live
    /// register holding the exact same `sym + addend` via `mov xB, xA`, or dropping both
    /// instructions when `xB == xA`).
    pub fn peephole_adrp_add_ldst_and_cse<S: std::hash::BuildHasher>(
        &mut self,
        sym_aligns: &std::collections::HashMap<u32, u32, S>,
    ) {
        let n = self.items.len();
        if n < 3 {
            return;
        }
        let has_page21 = self.items.iter().any(|it| {
            matches!(
                *it,
                Item::Reloc {
                    kind: RelocKind::Page21,
                    ..
                }
            )
        });
        if !has_page21 {
            return;
        }

        // --- Sub-pass A: Fuse `adrp + add + ldr/str [xN, #0]` -> `adrp + ldr/str [xN, @PAGEOFF]` ---
        let mut drop_mask = vec![false; n];
        let mut replace_item: Vec<Option<Item>> = vec![None; n];
        let mut fused_any = false;
        for i in 0..n {
            if let Item::Reloc {
                word: w_adrp,
                kind: RelocKind::Page21,
                sym,
                addend,
            } = self.items[i]
                && (w_adrp & 0x9F00_0000) == 0x9000_0000
            {
                let xn = (w_adrp & 0x1F) as usize;
                if xn < 31 {
                    // Find matching `add xN, xN, sym+add@PAGEOFF` within up to 4 unrelated words.
                    let mut add_idx = None;
                    for gap in 0..=4usize {
                        let j = i + 1 + gap;
                        if j >= n {
                            break;
                        }
                        if gap > 0 {
                            let Item::Word(wm) = self.items[j - 1] else {
                                break;
                            };
                            if !matches!(word_gpr_effect(wm, xn), RegEffect::None) {
                                break;
                            }
                        }
                        if let Item::Reloc {
                            word: w_add,
                            kind: RelocKind::PageOff12,
                            sym: sym2,
                            addend: addend2,
                        } = self.items[j]
                            && sym2 == sym
                            && addend2 == addend
                            && (w_add & 0xFFFF_FC00) == 0x9100_0000
                            && (w_add & 0x1F) as usize == xn
                            && ((w_add >> 5) & 0x1F) as usize == xn
                        {
                            add_idx = Some(j);
                            break;
                        }
                    }
                    if let Some(j) = add_idx {
                        // Find zero-offset unsigned-offset `ldr/str Rt, [xN, #0]` within up to 4 unrelated words.
                        for gap in 0..=4usize {
                            let k = j + 1 + gap;
                            if k >= n {
                                break;
                            }
                            if gap > 0 {
                                let Item::Word(wm) = self.items[k - 1] else {
                                    break;
                                };
                                if !matches!(word_gpr_effect(wm, xn), RegEffect::None) {
                                    break;
                                }
                            }
                            if let Item::Word(w_ls) = self.items[k]
                                && let Some((reloc_kind, is_load, is_vec, rt, rn, access_size)) =
                                    decode_ldst_zero_off(w_ls)
                                && rn == xn
                            {
                                let align_ok = access_size == 1
                                    || sym_aligns.get(&sym.0).copied().is_some_and(|sa| {
                                        sa >= access_size
                                            && addend % i64::from(access_size) == 0
                                    });
                                let store_self = !is_vec && !is_load && rt == xn;
                                let overwrites_xn = !is_vec && is_load && rt == xn;
                                if align_ok
                                    && !store_self
                                    && (overwrites_xn || reg_dead_at(&self.items, k + 1, xn, 24))
                                {
                                    drop_mask[j] = true;
                                    replace_item[k] = Some(Item::Reloc {
                                        word: w_ls,
                                        kind: reloc_kind,
                                        sym,
                                        addend,
                                    });
                                    fused_any = true;
                                }
                                break;
                            }
                        }
                    }
                }
            }
        }
        if fused_any {
            let has_anchors = !self.debug_anchors.is_empty();
            let mut idx_map: Vec<u32> = if has_anchors { vec![0; n + 1] } else { Vec::new() };
            let mut new_items = Vec::with_capacity(n);
            for (idx, item) in self.items.iter().enumerate() {
                if has_anchors {
                    idx_map[idx] = new_items.len() as u32;
                }
                if drop_mask[idx] {
                    continue;
                }
                if let Some(repl) = replace_item[idx].take() {
                    new_items.push(repl);
                } else {
                    new_items.push(item.clone());
                }
            }
            if has_anchors {
                idx_map[n] = new_items.len() as u32;
                let mut remapped: Vec<(u32, u32)> = Vec::with_capacity(self.debug_anchors.len());
                for &(old_idx, ir_raw) in &self.debug_anchors {
                    let new_idx = idx_map[(old_idx as usize).min(n)];
                    if let Some(last) = remapped.last_mut()
                        && last.0 == new_idx
                    {
                        last.1 = ir_raw;
                    } else {
                        remapped.push((new_idx, ir_raw));
                    }
                }
                self.debug_anchors = remapped;
            }
            self.items = new_items;
        }

        // --- Sub-pass B: Intra-block full-address `adrp + add` CSE ---
        let n = self.items.len();
        if n < 2 {
            return;
        }
        let has_anchors = !self.debug_anchors.is_empty();
        let mut idx_map: Vec<u32> = if has_anchors { vec![0; n + 1] } else { Vec::new() };
        let mut new_items: Vec<Item> = Vec::with_capacity(n);
        let mut known_addr: [Option<(SymRef, i64)>; 31] = [None; 31];
        let mut cse_any = false;
        let mut i = 0usize;
        while i < n {
            if has_anchors {
                idx_map[i] = new_items.len() as u32;
            }
            if i + 1 < n
                && let Item::Reloc {
                    word: w_adrp,
                    kind: RelocKind::Page21,
                    sym,
                    addend,
                } = self.items[i]
                && (w_adrp & 0x9F00_0000) == 0x9000_0000
                && let Item::Reloc {
                    word: w_add,
                    kind: RelocKind::PageOff12,
                    sym: sym2,
                    addend: addend2,
                } = self.items[i + 1]
                && sym2 == sym
                && addend2 == addend
                && (w_add & 0xFFFF_FC00) == 0x9100_0000
            {
                let xb = (w_adrp & 0x1F) as usize;
                if xb < 31 && (w_add & 0x1F) as usize == xb && ((w_add >> 5) & 0x1F) as usize == xb
                {
                    if let Some(xa) = known_addr.iter().position(|&e| e == Some((sym, addend))) {
                        if has_anchors {
                            idx_map[i + 1] = new_items.len() as u32;
                        }
                        if xa != xb {
                            new_items.push(Item::Word(encode(&A64Inst::mov(
                                Size::X,
                                Gpr::new(xb as u8),
                                Gpr::new(xa as u8),
                            ))));
                            known_addr[xb] = Some((sym, addend));
                        }
                        cse_any = true;
                        i += 2;
                        continue;
                    }
                    known_addr[xb] = Some((sym, addend));
                    new_items.push(self.items[i].clone());
                    if has_anchors {
                        idx_map[i + 1] = new_items.len() as u32;
                    }
                    new_items.push(self.items[i + 1].clone());
                    i += 2;
                    continue;
                }
            }
            match &self.items[i] {
                Item::Word(w) => {
                    let mask = written_gpr_mask_for_cse(*w);
                    if mask == u32::MAX {
                        known_addr = [None; 31];
                    } else {
                        let mut m = mask;
                        while m != 0 {
                            let r = m.trailing_zeros() as usize;
                            if r < 31 {
                                known_addr[r] = None;
                            }
                            m &= m - 1;
                        }
                    }
                }
                Item::PoolLoad { dst, .. } => match *dst {
                    PoolDst::W(g) | PoolDst::X(g) => {
                        if g.index() < 31 {
                            known_addr[g.index() as usize] = None;
                        }
                    }
                    PoolDst::S(_) | PoolDst::D(_) | PoolDst::Q(_) => {}
                },
                Item::Reloc { word, kind, .. } => match *kind {
                    RelocKind::Page21
                    | RelocKind::PageOff12
                    | RelocKind::GotLoadPage21
                    | RelocKind::GotLoadPageOff12
                    | RelocKind::TlsIePage21
                    | RelocKind::TlsIePageOff12
                    | RelocKind::TlsLeHi12
                    | RelocKind::TlsLeLo12 => {
                        let rd = (word & 0x1F) as usize;
                        if rd < 31 {
                            known_addr[rd] = None;
                        }
                    }
                    RelocKind::PageOff12LdSt1
                    | RelocKind::PageOff12LdSt2
                    | RelocKind::PageOff12LdSt4
                    | RelocKind::PageOff12LdSt8
                    | RelocKind::PageOff12LdSt16 => {
                        let is_vec = (word & 0x0400_0000) != 0;
                        let is_load = ((word >> 22) & 3) != 0;
                        let rt = (word & 0x1F) as usize;
                        if !is_vec && is_load && rt < 31 {
                            known_addr[rt] = None;
                        }
                    }
                    _ => known_addr = [None; 31],
                },
                _ => known_addr = [None; 31],
            }
            new_items.push(self.items[i].clone());
            i += 1;
        }
        if !cse_any {
            return;
        }
        if has_anchors {
            idx_map[n] = new_items.len() as u32;
            let mut remapped: Vec<(u32, u32)> = Vec::with_capacity(self.debug_anchors.len());
            for &(old_idx, ir_raw) in &self.debug_anchors {
                let new_idx = idx_map[(old_idx as usize).min(n)];
                if let Some(last) = remapped.last_mut()
                    && last.0 == new_idx
                {
                    last.1 = ir_raw;
                } else {
                    remapped.push((new_idx, ir_raw));
                }
            }
            self.debug_anchors = remapped;
        }
        self.items = new_items;
    }

    /// Post-regalloc peephole pass that removes redundant `mov wR, wR` (`orr wR, wzr, wR`)
    /// immediately following an `Item::Word` instruction that already guarantees bits `63..32`
    /// of `xR` are zero (any 32-bit GPR write such as `umov w`, `fmov w`, `ldrb`/`ldrh`/`ldr w`,
    /// `ldp w`, 32-bit ALU/bitfield/csel/data-proc, or 64-bit `clz`/`cls xR, xN`), and removes
    /// unpinned 64-bit self-moves (`orr xR, xzr, xR` / `orr xR, xR, xzr`).
    /// Never crosses labels, branches, relocations, or `PinnedWord` items.
    /// Never drops any instruction starting at byte offset `< min_byte_offset`.
    /// Zero heap allocations (compacts `self.items` and `self.debug_anchors` in place).
    pub fn peephole_redundant_zext_w(&mut self, min_byte_offset: usize) {
        let n = self.items.len();
        if n < 2 {
            return;
        }
        // Zero-allocation fast pre-scan: return immediately if nothing can be dropped.
        let mut byte_off = 0usize;
        let mut prev_word: Option<u32> = None;
        let mut first_drop: Option<(usize, Option<u32>)> = None;
        for (i, item) in self.items.iter().enumerate() {
            if let Item::Word(w) = *item {
                if byte_off >= min_byte_offset
                    && (is_mov_x_self(w)
                        || is_mov_w_self(w)
                            .is_some_and(|t| prev_word.is_some_and(|p| writes_zero_ext_32(p, t))))
                {
                    first_drop = Some((i, prev_word));
                    break;
                }
                prev_word = Some(w);
            } else {
                prev_word = None;
            }
            byte_off += item_byte_len(byte_off, item, &self.entries);
        }
        let Some((first_i, mut prev_word)) = first_drop else {
            return;
        };

        let mut da_read = self.debug_anchors.partition_point(|a| (a.0 as usize) < first_i);
        let mut da_write = da_read;
        let mut write_idx = first_i;

        for read_idx in first_i..n {
            drain_anchors_to(
                &mut self.debug_anchors,
                &mut da_read,
                &mut da_write,
                read_idx as u32,
                write_idx as u32,
            );
            if let Item::Word(w) = self.items[read_idx] {
                if is_mov_x_self(w) {
                    // Keep `prev_word` unchanged; a 64-bit self-move is a pure no-op.
                    continue;
                }
                if let Some(target) = is_mov_w_self(w)
                    && let Some(prev) = prev_word
                    && writes_zero_ext_32(prev, target)
                {
                    // Keep `prev_word` unchanged so back-to-back redundant `mov wR, wR` also drop.
                    continue;
                }
                prev_word = Some(w);
            } else {
                prev_word = None;
            }
            if write_idx != read_idx {
                self.items.swap(write_idx, read_idx);
            }
            write_idx += 1;
        }

        drain_anchors_to(
            &mut self.debug_anchors,
            &mut da_read,
            &mut da_write,
            u32::MAX,
            write_idx as u32,
        );
        self.debug_anchors.truncate(da_write);
        self.items.truncate(write_idx);
    }

    /// Fused single-pass in-place compaction combining [`Self::peephole_redundant_zext_w`]
    /// and [`Self::peephole_pair_ldst`] with zero heap allocations (even when edits occur).
    /// Matches running `peephole_redundant_zext_w`, `peephole_pair_ldst`, and a trailing
    /// `peephole_redundant_zext_w` (strictly stronger than `zext -> pair` because newly
    /// paired `ldp w` instructions also zero-extend a following redundant `mov w, w`).
    pub fn peephole_zext_and_pair_ldst(&mut self, min_byte_offset: usize) {
        let n = self.items.len();
        if n < 2 {
            return;
        }
        // Zero-allocation fast pre-scan: exit immediately when no edit is possible.
        let mut byte_off = 0usize;
        let mut prev_byte_off = 0usize;
        let mut prev_word: Option<u32> = None;
        let mut first_edit: Option<usize> = None;
        for (i, item) in self.items.iter().enumerate() {
            if let Item::Word(w) = *item {
                let drop = byte_off >= min_byte_offset
                    && (is_mov_x_self(w)
                        || is_mov_w_self(w)
                            .is_some_and(|t| prev_word.is_some_and(|p| writes_zero_ext_32(p, t))));
                let fuse = !drop
                    && prev_byte_off >= min_byte_offset
                    && prev_word.is_some_and(|p| try_pair_ldst(p, w).is_some());
                if drop || fuse {
                    first_edit = Some(i);
                    break;
                }
                prev_byte_off = byte_off;
                prev_word = Some(w);
            } else {
                prev_word = None;
            }
            byte_off += item_byte_len(byte_off, item, &self.entries);
        }
        let Some(first_i) = first_edit else {
            return;
        };

        let mut da_read = self.debug_anchors.partition_point(|a| (a.0 as usize) < first_i);
        let mut da_write = da_read;
        let mut write_idx = first_i;
        let mut out_byte_off = byte_off;

        for read_idx in first_i..n {
            if let Item::Word(w) = self.items[read_idx] {
                if out_byte_off >= min_byte_offset
                    && (is_mov_x_self(w)
                        || is_mov_w_self(w)
                            .is_some_and(|t| prev_word.is_some_and(|p| writes_zero_ext_32(p, t))))
                {
                    drain_anchors_to(
                        &mut self.debug_anchors,
                        &mut da_read,
                        &mut da_write,
                        read_idx as u32,
                        write_idx as u32,
                    );
                    continue;
                }
                if prev_byte_off >= min_byte_offset
                    && let Some(p) = prev_word
                    && let Some(fused) = try_pair_ldst(p, w)
                {
                    let target_idx = (write_idx - 1) as u32;
                    // Clamp any anchor previously mapped to `write_idx` (from dropped item(s)
                    // strictly between `write_idx - 1` and `read_idx`) down onto `target_idx`.
                    let mut clamped_ir: Option<u32> = None;
                    while da_write > 0 && self.debug_anchors[da_write - 1].0 > target_idx {
                        clamped_ir = clamped_ir.or(Some(self.debug_anchors[da_write - 1].1));
                        da_write -= 1;
                    }
                    if let Some(ir_raw) = clamped_ir {
                        if da_write > 0 && self.debug_anchors[da_write - 1].0 == target_idx {
                            self.debug_anchors[da_write - 1].1 = ir_raw;
                        } else {
                            self.debug_anchors[da_write] = (target_idx, ir_raw);
                            da_write += 1;
                        }
                    }
                    drain_anchors_to(
                        &mut self.debug_anchors,
                        &mut da_read,
                        &mut da_write,
                        read_idx as u32,
                        target_idx,
                    );
                    self.items[write_idx - 1] = Item::Word(fused);
                    prev_word = Some(fused);
                    continue;
                }
            }
            drain_anchors_to(
                &mut self.debug_anchors,
                &mut da_read,
                &mut da_write,
                read_idx as u32,
                write_idx as u32,
            );
            if write_idx != read_idx {
                self.items.swap(write_idx, read_idx);
            }
            let item_len = item_byte_len(out_byte_off, &self.items[write_idx], &self.entries);
            prev_byte_off = out_byte_off;
            out_byte_off += item_len;
            prev_word = match self.items[write_idx] {
                Item::Word(w) => Some(w),
                _ => None,
            };
            write_idx += 1;
        }
        drain_anchors_to(
            &mut self.debug_anchors,
            &mut da_read,
            &mut da_write,
            u32::MAX,
            write_idx as u32,
        );
        self.debug_anchors.truncate(da_write);
        self.items.truncate(write_idx);
    }

    /// Post-regalloc peephole for frameless, zero-local functions (no shrink-wrap, no invokes,
    /// non-COFF): when a block ends with `mov x0, xN; b L_ret` and `L_ret` is bound immediately
    /// before `ret` (`0xD65F_03C0`) which is immediately preceded by the identical `mov x0, xN`
    /// `Item::Word`, retarget the branch to a label placed right before that shared `mov x0, xN`
    /// (or drop both `mov x0, xN; b L_ret` on direct fallthrough), saving 4-8 bytes.
    /// Runs in `O(N)` time with zero heap allocations when no candidate matches.
    pub fn peephole_tail_merge_mov_ret(&mut self) {
        const RET_WORD: u32 = 0xD65F_03C0;
        #[inline]
        fn is_mov_x0_from_gpr(w: u32) -> bool {
            // `orr x0, xzr, xN` (shift=LSL, amount=0, rn=31, rd=0, rm!=31)
            (w & 0xFFE0_FFFF) == 0xAA00_03E0 && ((w >> 16) & 0x1F) != 31
        }
        let n = self.items.len();
        if n < 4 {
            return;
        }
        // Zero-allocation linear pre-scan.
        let mut has_mov_ret = false;
        let mut has_mov_b = false;
        for i in 0..n {
            if matches!(self.items[i], Item::Word(RET_WORD)) {
                let mut bwd = i;
                while bwd > 0 && matches!(self.items[bwd - 1], Item::Bind(_)) {
                    bwd -= 1;
                }
                if bwd < i
                    && bwd > 0
                    && let Item::Word(mov_w) = self.items[bwd - 1]
                    && is_mov_x0_from_gpr(mov_w)
                {
                    has_mov_ret = true;
                }
            } else if i + 1 < n
                && let (
                    Item::Word(mov_w),
                    Item::Branch {
                        kind: BranchKind::B,
                        ..
                    },
                ) = (&self.items[i], &self.items[i + 1])
                && is_mov_x0_from_gpr(*mov_w)
            {
                has_mov_b = true;
            }
            if has_mov_ret && has_mov_b {
                break;
            }
        }
        if !has_mov_ret || !has_mov_b {
            return;
        }
        // Map every `Bind(lbl)` immediately before a `ret` preceded by `mov x0, xN` -> `(mov_idx, mov_w)`.
        let mut ret_map: FxHashMap<Label, (usize, u32)> = FxHashMap::default();
        for i in 0..n {
            if !matches!(self.items[i], Item::Word(RET_WORD)) {
                continue;
            }
            let mut bwd = i;
            while bwd > 0 && matches!(self.items[bwd - 1], Item::Bind(_)) {
                bwd -= 1;
            }
            if bwd == i || bwd == 0 {
                continue;
            }
            if let Item::Word(mov_w) = self.items[bwd - 1]
                && is_mov_x0_from_gpr(mov_w)
            {
                for item in &self.items[bwd..i] {
                    if let Item::Bind(lbl) = *item {
                        ret_map.insert(lbl, (bwd - 1, mov_w));
                    }
                }
            }
        }
        if ret_map.is_empty() {
            return;
        }
        // Check if any `mov x0, xN; b L_ret` actually matches a `ret_map` entry before allocating plans.
        let mut any_redirect = false;
        for j in 0..(n - 1) {
            if let (
                Item::Word(mov_w),
                Item::Branch {
                    kind: BranchKind::B,
                    target,
                },
            ) = (&self.items[j], &self.items[j + 1])
                && is_mov_x0_from_gpr(*mov_w)
                && let Some(&(mov_idx, ret_mov_w)) = ret_map.get(target)
                && ret_mov_w == *mov_w
                && mov_idx != j
            {
                any_redirect = true;
                break;
            }
        }
        if !any_redirect {
            return;
        }
        let mut bind_before: Vec<Option<Label>> = vec![None; n];
        let mut redirects: Vec<Option<(Label, bool)>> = vec![None; n];
        for (j, redirect) in redirects.iter_mut().enumerate().take(n - 1) {
            let Some((mov_w, target)) = (match (&self.items[j], &self.items[j + 1]) {
                (
                    Item::Word(w),
                    Item::Branch {
                        kind: BranchKind::B,
                        target,
                    },
                ) if is_mov_x0_from_gpr(*w) => Some((*w, *target)),
                _ => None,
            }) else {
                continue;
            };
            let Some(&(mov_idx, ret_mov_w)) = ret_map.get(&target) else {
                continue;
            };
            if ret_mov_w != mov_w || mov_idx == j {
                continue;
            }
            let mut between = j + 2;
            while between < mov_idx && matches!(self.items[between], Item::Bind(_)) {
                between += 1;
            }
            let fallthrough = between == mov_idx;
            let lbl = if fallthrough {
                target
            } else if mov_idx > 0
                && let Item::Bind(existing) = self.items[mov_idx - 1]
            {
                existing
            } else if let Some(lbl) = bind_before[mov_idx] {
                lbl
            } else {
                let lbl = self.new_label();
                self.bound[lbl.0 as usize] = true;
                bind_before[mov_idx] = Some(lbl);
                lbl
            };
            *redirect = Some((lbl, fallthrough));
        }
        let has_anchors = !self.debug_anchors.is_empty();
        let mut idx_map: Vec<u32> = if has_anchors { vec![0; n + 1] } else { Vec::new() };
        let mut new_items: Vec<Item> = Vec::with_capacity(n);
        let mut k = 0usize;
        while k < n {
            if let Some(lbl) = bind_before[k] {
                new_items.push(Item::Bind(lbl));
            }
            if has_anchors {
                idx_map[k] = new_items.len() as u32;
            }
            if let Some((lbl, fallthrough)) = redirects[k] {
                if has_anchors {
                    idx_map[k + 1] = new_items.len() as u32;
                }
                if !fallthrough {
                    new_items.push(Item::Branch {
                        kind: BranchKind::B,
                        target: lbl,
                    });
                }
                k += 2;
                continue;
            }
            new_items.push(self.items[k].clone());
            k += 1;
        }
        if has_anchors {
            idx_map[n] = new_items.len() as u32;
            let mut remapped: Vec<(u32, u32)> = Vec::with_capacity(self.debug_anchors.len());
            for &(old_idx, ir_raw) in &self.debug_anchors {
                let new_idx = idx_map[(old_idx as usize).min(n)];
                if let Some(last) = remapped.last_mut()
                    && last.0 == new_idx
                {
                    last.1 = ir_raw;
                } else {
                    remapped.push((new_idx, ir_raw));
                }
            }
            self.debug_anchors = remapped;
        }
        self.items = new_items;
    }
}

const RET_WORD: u32 = 0xD65F_03C0;

#[inline]
fn is_brk_word(w: u32) -> bool {
    (w & 0xFFE0_001F) == 0xD420_0000
}

#[inline]
fn is_udf_word(w: u32) -> bool {
    (w & 0xFFFF_0000) == 0
}

#[inline]
fn word_reads_nzcv(w: u32) -> bool {
    // b.cond
    (w & 0xFF00_0010) == 0x5400_0000
        // csel / csinc / csinv / csneg
        || (w & 0x3FE0_0800) == 0x1A80_0000
        // ccmp / ccmn
        || (w & 0x3FE0_0410) == 0x3A40_0000
        // adc / adcs / sbc / sbcs
        || (w & 0x1FE0_FC00) == 0x1A00_0000
        // fcsel
        || (w & 0xFF20_0C00) == 0x1E20_0C00
        // mrs rt, nzcv
        || (w & 0xFFFF_FFE0) == 0xD53B_4200
}

#[inline]
fn word_writes_nzcv(w: u32) -> bool {
    // adds/subs imm
    (w & 0x3F80_0000) == 0x3100_0000
        // adds/subs shifted
        || (w & 0x3F20_0000) == 0x2B00_0000
        // adds/subs extended
        || (w & 0x3F20_0000) == 0x2B20_0000
        // ands imm
        || (w & 0x7F80_0000) == 0x7200_0000
        // ands/bics shifted
        || (w & 0x7F00_0000) == 0x6A00_0000
        // adcs/sbcs
        || (w & 0x3FE0_FC00) == 0x3A00_0000
        // ccmp/ccmn
        || (w & 0x3FE0_0410) == 0x3A40_0000
        // fcmp/fcmpe
        || (w & 0xFF20_FC07) == 0x1E20_2000
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RegEffect {
    None,
    Read,
    Kill,
    Unknown,
}

fn word_gpr_effect(w: u32, r: usize) -> RegEffect {
    if w == 0xD503_201F {
        return RegEffect::None;
    }
    if is_brk_word(w) || is_udf_word(w) {
        return RegEffect::Kill;
    }
    if w == RET_WORD {
        return if r <= 7 {
            RegEffect::Read
        } else if (9..=17).contains(&r) {
            RegEffect::Kill
        } else {
            RegEffect::Unknown
        };
    }
    let rd = (w & 0x1F) as usize;
    let rn = ((w >> 5) & 0x1F) as usize;
    let ra = ((w >> 10) & 0x1F) as usize;
    let rm = ((w >> 16) & 0x1F) as usize;
    // Move wide immediate (movn / movz / movk).
    if (w & 0x1F80_0000) == 0x1280_0000 {
        let opc = (w >> 29) & 3;
        return if rd != r {
            RegEffect::None
        } else if opc == 3 {
            RegEffect::Read
        } else {
            RegEffect::Kill
        };
    }
    // Add/Sub immediate.
    if (w & 0x1F80_0000) == 0x1100_0000 {
        return if rn == r {
            RegEffect::Read
        } else if rd == r {
            RegEffect::Kill
        } else {
            RegEffect::None
        };
    }
    // Logical immediate.
    if (w & 0x1F80_0000) == 0x1200_0000 {
        return if rn == r {
            RegEffect::Read
        } else if rd == r {
            RegEffect::Kill
        } else {
            RegEffect::None
        };
    }
    // Bitfield (sbfm / bfm / ubfm).
    if (w & 0x1F80_0000) == 0x1300_0000 {
        let opc = (w >> 29) & 3;
        return if rn == r || (opc == 1 && rd == r) {
            RegEffect::Read
        } else if rd == r {
            RegEffect::Kill
        } else {
            RegEffect::None
        };
    }
    // Extract.
    if (w & 0x1F80_0000) == 0x1380_0000 {
        return if rn == r || rm == r {
            RegEffect::Read
        } else if rd == r {
            RegEffect::Kill
        } else {
            RegEffect::None
        };
    }
    // Conditional compare.
    if (w & 0x3FE0_0410) == 0x3A40_0000 {
        let is_imm = ((w >> 11) & 1) != 0;
        return if rn == r || (!is_imm && rm == r) {
            RegEffect::Read
        } else {
            RegEffect::None
        };
    }
    // Add/Sub shifted/extended, Logical shifted, Add/Sub carry, CondSelect, DP 2-source.
    if (w & 0x1F00_0000) == 0x0A00_0000
        || (w & 0x1F20_0000) == 0x0B00_0000
        || (w & 0x1F20_0000) == 0x0B20_0000
        || (w & 0x1FE0_FC00) == 0x1A00_0000
        || (w & 0x3FE0_0800) == 0x1A80_0000
        || (w & 0x5FE0_0000) == 0x1AC0_0000
    {
        return if rn == r || rm == r {
            RegEffect::Read
        } else if rd == r {
            RegEffect::Kill
        } else {
            RegEffect::None
        };
    }
    // DP 3-source (madd/msub/...).
    if (w & 0x1F00_0000) == 0x1B00_0000 {
        return if rn == r || rm == r || ra == r {
            RegEffect::Read
        } else if rd == r {
            RegEffect::Kill
        } else {
            RegEffect::None
        };
    }
    // DP 1-source (rbit/rev/clz/cls).
    if (w & 0x5FE0_0000) == 0x5AC0_0000 {
        return if rn == r {
            RegEffect::Read
        } else if rd == r {
            RegEffect::Kill
        } else {
            RegEffect::None
        };
    }
    // Unsigned-offset or unscaled single load/store.
    if (w & 0x3B00_0000) == 0x3900_0000 || (w & 0x3B20_0C00) == 0x3800_0000 {
        let is_vec = (w & 0x0400_0000) != 0;
        let opc = (w >> 22) & 3;
        let size = (w >> 30) & 3;
        if !is_vec && size == 3 && opc == 2 {
            return if rn == r {
                RegEffect::Read
            } else {
                RegEffect::None
            };
        }
        let is_store = opc == 0;
        return if rn == r || (!is_vec && is_store && rd == r) {
            RegEffect::Read
        } else if !is_vec && !is_store && rd == r {
            RegEffect::Kill
        } else {
            RegEffect::None
        };
    }
    // Register-offset single load/store.
    if (w & 0x3B20_0C00) == 0x3820_0800 {
        let is_vec = (w & 0x0400_0000) != 0;
        let opc = (w >> 22) & 3;
        let size = (w >> 30) & 3;
        if !is_vec && size == 3 && opc == 2 {
            return if rn == r || rm == r {
                RegEffect::Read
            } else {
                RegEffect::None
            };
        }
        let is_store = opc == 0;
        return if rn == r || rm == r || (!is_vec && is_store && rd == r) {
            RegEffect::Read
        } else if !is_vec && !is_store && rd == r {
            RegEffect::Kill
        } else {
            RegEffect::None
        };
    }
    // Offset load/store pair.
    if (w & 0x3B80_0000) == 0x2900_0000 {
        let is_vec = (w & 0x0400_0000) != 0;
        let is_load = ((w >> 22) & 1) != 0;
        return if rn == r || (!is_vec && !is_load && (rd == r || ra == r)) {
            RegEffect::Read
        } else if !is_vec && is_load && (rd == r || ra == r) {
            RegEffect::Kill
        } else {
            RegEffect::None
        };
    }
    // FP <-> GPR conversions & moves (`fp_int`).
    if (w & 0x5F20_FC00) == 0x1E20_0000 {
        let opcode = (w >> 16) & 7;
        return match opcode {
            0b111 | 0b010 | 0b011 => {
                if rn == r {
                    RegEffect::Read
                } else {
                    RegEffect::None
                }
            }
            0b110 | 0b000 | 0b001 => {
                if rd == r {
                    RegEffect::Kill
                } else {
                    RegEffect::None
                }
            }
            _ => RegEffect::Unknown,
        };
    }
    // Pure scalar FP arithmetic / compare / select / ternary (`fmadd` etc.).
    if ((w & 0x1F20_0000) == 0x1E20_0000 && (w & 0x0000_FC00) != 0)
        || (w & 0x1F00_0000) == 0x1F00_0000
    {
        return RegEffect::None;
    }
    // Pure NEON vector ops (no GPR reads/writes): `cnt`, `addv`, three-same, `movi`/shift-imm.
    if (w & 0xBFFF_FC00) == 0x0E20_5800
        || (w & 0xBF3F_FC00) == 0x0E31_B800
        || (w & 0x9F20_0400) == 0x0E20_0400
        || (w & 0x9F80_0400) == 0x0F00_0400
    {
        return RegEffect::None;
    }
    // `umov wD/xD, vN.<b|h|s|d>[idx]` writes GPR `rd` without reading any GPR.
    if (w & 0xBFE0_FC00) == 0x0E00_3C00 {
        return if rd == r {
            RegEffect::Kill
        } else {
            RegEffect::None
        };
    }
    RegEffect::Unknown
}

fn flags_dead_at(items: &[Item], start: usize, max_steps: usize) -> bool {
    let mut i = start;
    let mut steps = 0usize;
    while i < items.len() && steps < max_steps {
        match items[i] {
            Item::Bind(_) => return true,
            Item::Branch {
                kind: BranchKind::B | BranchKind::Bl,
                ..
            } => return true,
            Item::Branch {
                kind: BranchKind::BCond(_),
                ..
            } => return false,
            Item::Branch {
                kind: BranchKind::Cbz { .. } | BranchKind::Tbz { .. },
                ..
            } => {}
            Item::Word(w) => {
                if word_reads_nzcv(w) {
                    return false;
                }
                if word_writes_nzcv(w) || w == RET_WORD || is_brk_word(w) || is_udf_word(w) {
                    return true;
                }
            }
            Item::Reloc {
                kind: RelocKind::Call26 | RelocKind::Branch26,
                ..
            } => return true,
            Item::Reloc { .. } | Item::PoolLoad { .. } | Item::Adr { .. } => {}
            _ => return false,
        }
        i += 1;
        steps += 1;
    }
    i >= items.len()
}

fn reg_dead_at(items: &[Item], start: usize, r: usize, max_steps: usize) -> bool {
    let mut i = start;
    let mut steps = 0usize;
    while i < items.len() && steps < max_steps {
        match items[i] {
            Item::Bind(_) => {
                i += 1;
                continue;
            }
            Item::Word(w) => match word_gpr_effect(w, r) {
                RegEffect::Kill => return true,
                RegEffect::None => {}
                RegEffect::Read | RegEffect::Unknown => return false,
            },
            Item::Reloc {
                kind: RelocKind::Call26,
                ..
            } if (9..=17).contains(&r) => return true,
            Item::Reloc {
                word,
                kind: RelocKind::Page21 | RelocKind::GotLoadPage21 | RelocKind::TlsIePage21,
                ..
            } => {
                if (word & 0x1F) as usize == r {
                    return true;
                }
            }
            Item::Reloc {
                word,
                kind: RelocKind::PageOff12 | RelocKind::TlsLeHi12 | RelocKind::TlsLeLo12,
                ..
            } => {
                if ((word >> 5) & 0x1F) as usize == r {
                    return false;
                }
                if (word & 0x1F) as usize == r {
                    return true;
                }
            }
            Item::Reloc {
                word,
                kind:
                    RelocKind::GotLoadPageOff12
                    | RelocKind::TlsIePageOff12
                    | RelocKind::PageOff12LdSt1
                    | RelocKind::PageOff12LdSt2
                    | RelocKind::PageOff12LdSt4
                    | RelocKind::PageOff12LdSt8
                    | RelocKind::PageOff12LdSt16,
                ..
            } => {
                let is_vec = (word & 0x0400_0000) != 0;
                let size = (word >> 30) & 3;
                let opc = (word >> 22) & 3;
                let is_prfm = !is_vec && size == 3 && opc == 2;
                let is_store = !is_vec && opc == 0;
                let rt = (word & 0x1F) as usize;
                let rn = ((word >> 5) & 0x1F) as usize;
                if rn == r || (is_store && rt == r) {
                    return false;
                }
                if !is_vec && !is_store && !is_prfm && rt == r {
                    return true;
                }
            }
            Item::PoolLoad {
                dst: PoolDst::W(g) | PoolDst::X(g),
                ..
            } if g.index() as usize == r => return true,
            Item::PoolLoad { .. } => {}
            _ => return false,
        }
        i += 1;
        steps += 1;
    }
    false
}

fn build_label_target_idx(items: &[Item], num_labels: usize) -> Vec<Option<usize>> {
    let mut out = vec![None; num_labels];
    for (i, item) in items.iter().enumerate() {
        if let Item::Bind(lbl) = *item {
            let mut j = i + 1;
            while j < items.len() && matches!(items[j], Item::Bind(_)) {
                j += 1;
            }
            if j < items.len() {
                out[lbl.0 as usize] = Some(j);
            }
        }
    }
    out
}

fn build_label_ref_counts(items: &[Item], num_labels: usize) -> Vec<u32> {
    let mut refs = vec![0u32; num_labels];
    for item in items {
        match item {
            Item::Branch { target, .. } | Item::Adr { target, .. } => {
                if let Some(slot) = refs.get_mut(target.0 as usize) {
                    *slot = slot.saturating_add(1);
                }
            }
            Item::JumpTable { base, targets } => {
                if let Some(slot) = refs.get_mut(base.0 as usize) {
                    *slot = slot.saturating_add(1);
                }
                for t in targets {
                    if let Some(slot) = refs.get_mut(t.0 as usize) {
                        *slot = slot.saturating_add(1);
                    }
                }
            }
            _ => {}
        }
    }
    refs
}

fn build_nominal_offsets(items: &[Item], entries: &[PoolEntry]) -> Vec<u32> {
    let mut offs = Vec::with_capacity(items.len());
    let mut cur = 0usize;
    for item in items {
        offs.push(cur as u32);
        cur += item_byte_len(cur, item, entries);
    }
    offs
}

fn match_rbit_clz_lsr2(
    items: &[Item],
    start: usize,
    src_reg: usize,
    rbit_base: u32,
    clz_base: u32,
    lsr_x_2_base: u32,
    lsr_w_2_base: u32,
) -> Option<(usize, usize)> {
    if start + 2 >= items.len() {
        return None;
    }
    let (&Item::Word(w0), &Item::Word(w1), &Item::Word(w2)) =
        (&items[start], &items[start + 1], &items[start + 2])
    else {
        return None;
    };
    if (w0 & 0xFFFF_FC00) != rbit_base || ((w0 >> 5) & 0x1F) as usize != src_reg {
        return None;
    }
    let m = (w0 & 0x1F) as usize;
    if m >= 31 || (w1 & 0xFFFF_FC00) != clz_base || ((w1 >> 5) & 0x1F) as usize != m {
        return None;
    }
    let k_reg = (w1 & 0x1F) as usize;
    if k_reg >= 31
        || ((w2 & 0xFFFF_FC00) != lsr_x_2_base && (w2 & 0xFFFF_FC00) != lsr_w_2_base)
        || ((w2 >> 5) & 0x1F) as usize != k_reg
        || (w2 & 0x1F) as usize != k_reg
    {
        return None;
    }
    Some((m, k_reg))
}

/// Decodes an unsigned-offset zero-immediate load or store (`[xN, #0]`) for
/// `adrp + add + ldr/str` fusion.
/// Returns `(reloc_kind, is_load, is_vec, rt, rn, access_size)`.
fn decode_ldst_zero_off(w: u32) -> Option<(RelocKind, bool, bool, usize, usize, u32)> {
    if (w & 0x3B00_0000) != 0x3900_0000 || ((w >> 10) & 0xFFF) != 0 {
        return None;
    }
    let is_vec = (w & 0x0400_0000) != 0;
    let size = (w >> 30) & 3;
    let opc = (w >> 22) & 3;
    let rt = (w & 0x1F) as usize;
    let rn = ((w >> 5) & 0x1F) as usize;
    let (log2, is_load) = if !is_vec {
        if size == 3 && opc >= 2 || size == 2 && opc == 3 {
            return None; // prfm / unallocated
        }
        (size, opc != 0)
    } else if opc == 0 || opc == 1 {
        (size, opc == 1)
    } else if size == 0 && (opc == 2 || opc == 3) {
        (4, opc == 3)
    } else {
        return None;
    };
    Some((
        RelocKind::pageoff_ldst(log2),
        is_load,
        is_vec,
        rt,
        rn,
        1u32 << log2,
    ))
}

/// Conservative bitmask of GPRs (`0..31`) that `w` may overwrite, or `u32::MAX`
/// (fail-closed) for unrecognized, branch, call, or system instructions.
fn written_gpr_mask_for_cse(w: u32) -> u32 {
    if w == 0xD503_201F || is_brk_word(w) || is_udf_word(w) {
        return 0;
    }
    let rd = w & 0x1F;
    let rn = (w >> 5) & 0x1F;
    let rt2 = (w >> 10) & 0x1F;
    let bit = |r: u32| if r < 31 { 1u32 << r } else { 0 };
    if (w & 0x1C00_0000) == 0x1000_0000 || (w & 0x0E00_0000) == 0x0A00_0000 {
        return bit(rd);
    }
    if (w & 0x0A00_0000) == 0x0800_0000 {
        if (w & 0x3B00_0000) == 0x3900_0000 {
            let is_vec = (w & 0x0400_0000) != 0;
            let is_store = (w & 0x00C0_0000) == 0;
            return if is_vec || is_store { 0 } else { bit(rd) };
        }
        if (w & 0x3B00_0000) == 0x3800_0000 {
            let is_vec = (w & 0x0400_0000) != 0;
            if (w & 0x0020_0000) != 0 && (w & 0x0000_0C00) != 0x0000_0800 {
                return if !is_vec && (w & 0x0000_0C00) == 0 {
                    bit(rd)
                } else {
                    u32::MAX
                };
            }
            let is_store = (w & 0x00C0_0000) == 0;
            let mut m = if is_vec || is_store { 0 } else { bit(rd) };
            if (w & 0x0020_0400) == 0x0000_0400 {
                m |= bit(rn);
            }
            return m;
        }
        if (w & 0x3A00_0000) == 0x2800_0000 {
            let is_vec = (w & 0x0400_0000) != 0;
            let is_load = (w & 0x0040_0000) != 0;
            let mut m = if !is_vec && is_load {
                bit(rd) | bit(rt2)
            } else {
                0
            };
            if matches!((w >> 23) & 7, 0b001 | 0b011) {
                m |= bit(rn);
            }
            return m;
        }
        return u32::MAX;
    }
    if (w & 0x0E00_0000) == 0x0E00_0000 {
        if (w & 0x5F20_0000) == 0x1E20_0000 || (w & 0xBF20_8400) == 0x0E00_0400 {
            return bit(rd);
        }
        return 0;
    }
    u32::MAX
}

#[inline]
fn drain_anchors_to(
    anchors: &mut [(u32, u32)],
    da_read: &mut usize,
    da_write: &mut usize,
    max_old_idx: u32,
    new_idx: u32,
) {
    while *da_read < anchors.len() && anchors[*da_read].0 <= max_old_idx {
        let ir_raw = anchors[*da_read].1;
        *da_read += 1;
        if *da_write > 0 && anchors[*da_write - 1].0 == new_idx {
            anchors[*da_write - 1].1 = ir_raw;
        } else {
            anchors[*da_write] = (new_idx, ir_raw);
            *da_write += 1;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LdStKind {
    LdrB,
    StrB,
    LdrX,
    StrX,
    LdrW,
    StrW,
    LdrS,
    StrS,
    LdrD,
    StrD,
    LdrQ,
    StrQ,
}

#[inline]
fn decode_ldst(w: u32) -> Option<(LdStKind, u8, u8, i32)> {
    let rt = (w & 0x1f) as u8;
    let rn = ((w >> 5) & 0x1f) as u8;
    // Unsigned-offset LDR/STR (GPR and SIMD/FP): bits [31:22]
    match w & 0xffc0_0000 {
        0x3940_0000 => {
            let off = ((w >> 10) & 0xfff) as i32;
            return Some((LdStKind::LdrB, rt, rn, off));
        }
        0x3900_0000 => {
            let off = ((w >> 10) & 0xfff) as i32;
            return Some((LdStKind::StrB, rt, rn, off));
        }
        0xf940_0000 => {
            let off = (((w >> 10) & 0xfff) as i32) * 8;
            return Some((LdStKind::LdrX, rt, rn, off));
        }
        0xf900_0000 => {
            let off = (((w >> 10) & 0xfff) as i32) * 8;
            return Some((LdStKind::StrX, rt, rn, off));
        }
        0xb940_0000 => {
            let off = (((w >> 10) & 0xfff) as i32) * 4;
            return Some((LdStKind::LdrW, rt, rn, off));
        }
        0xb900_0000 => {
            let off = (((w >> 10) & 0xfff) as i32) * 4;
            return Some((LdStKind::StrW, rt, rn, off));
        }
        0xbd40_0000 => {
            let off = (((w >> 10) & 0xfff) as i32) * 4;
            return Some((LdStKind::LdrS, rt, rn, off));
        }
        0xbd00_0000 => {
            let off = (((w >> 10) & 0xfff) as i32) * 4;
            return Some((LdStKind::StrS, rt, rn, off));
        }
        0xfd40_0000 => {
            let off = (((w >> 10) & 0xfff) as i32) * 8;
            return Some((LdStKind::LdrD, rt, rn, off));
        }
        0xfd00_0000 => {
            let off = (((w >> 10) & 0xfff) as i32) * 8;
            return Some((LdStKind::StrD, rt, rn, off));
        }
        0x3dc0_0000 => {
            let off = (((w >> 10) & 0xfff) as i32) * 16;
            return Some((LdStKind::LdrQ, rt, rn, off));
        }
        0x3d80_0000 => {
            let off = (((w >> 10) & 0xfff) as i32) * 16;
            return Some((LdStKind::StrQ, rt, rn, off));
        }
        _ => {}
    }
    // Unscaled LDUR/STUR (GPR and SIMD/FP): bits [31:21] and [11:10] == 0b00
    let imm9 = ((((w >> 12) & 0x1ff) as i32) << 23) >> 23;
    match w & 0xffe0_0c00 {
        0x3840_0000 => Some((LdStKind::LdrB, rt, rn, imm9)),
        0x3800_0000 => Some((LdStKind::StrB, rt, rn, imm9)),
        0xf840_0000 => Some((LdStKind::LdrX, rt, rn, imm9)),
        0xf800_0000 => Some((LdStKind::StrX, rt, rn, imm9)),
        0xb840_0000 => Some((LdStKind::LdrW, rt, rn, imm9)),
        0xb800_0000 => Some((LdStKind::StrW, rt, rn, imm9)),
        0xbc40_0000 => Some((LdStKind::LdrS, rt, rn, imm9)),
        0xbc00_0000 => Some((LdStKind::StrS, rt, rn, imm9)),
        0xfc40_0000 => Some((LdStKind::LdrD, rt, rn, imm9)),
        0xfc00_0000 => Some((LdStKind::StrD, rt, rn, imm9)),
        0x3cc0_0000 => Some((LdStKind::LdrQ, rt, rn, imm9)),
        0x3c80_0000 => Some((LdStKind::StrQ, rt, rn, imm9)),
        _ => None,
    }
}

#[inline]
fn try_pair_ldst(w1: u32, w2: u32) -> Option<u32> {
    let (k1, rt1, rn1, off1) = decode_ldst(w1)?;
    let (k2, rt2, rn2, off2) = decode_ldst(w2)?;
    if k1 != k2 || rn1 != rn2 {
        return None;
    }
    let (step, min_off, max_off, is_load, is_fp) = match k1 {
        LdStKind::LdrB | LdStKind::StrB => return None,
        LdStKind::LdrX => (8, -512, 504, true, false),
        LdStKind::StrX => (8, -512, 504, false, false),
        LdStKind::LdrW => (4, -256, 252, true, false),
        LdStKind::StrW => (4, -256, 252, false, false),
        LdStKind::LdrS => (4, -256, 252, true, true),
        LdStKind::StrS => (4, -256, 252, false, true),
        LdStKind::LdrD => (8, -512, 504, true, true),
        LdStKind::StrD => (8, -512, 504, false, true),
        LdStKind::LdrQ => (16, -1024, 1008, true, true),
        LdStKind::StrQ => (16, -1024, 1008, false, true),
    };
    let pair = if off2 == off1 + step {
        let safe = !is_load || (rt1 != rt2 && (is_fp || rn1 == 31 || rt1 != rn1));
        safe.then_some((rt1, rt2, off1))
    } else if off1 == off2 + step {
        let safe = !is_load || (rt1 != rt2 && (is_fp || rn1 == 31 || (rt1 != rn1 && rt2 != rn1)));
        safe.then_some((rt2, rt1, off2))
    } else {
        None
    };
    let (pa, pb, base_off) = pair?;
    if base_off % step != 0 || base_off < min_off || base_off > max_off {
        return None;
    }
    let gpr_rn = |r: u8| if r == 31 { Gpr::SP } else { Gpr::new(r) };
    let inst = if is_fp {
        let size = match k1 {
            LdStKind::LdrS | LdStKind::StrS => FpMemSize::S,
            LdStKind::LdrD | LdStKind::StrD => FpMemSize::D,
            LdStKind::LdrQ | LdStKind::StrQ => FpMemSize::Q,
            _ => unreachable!(),
        };
        A64Inst::LoadStorePairFp {
            load: is_load,
            size,
            rt: VReg::new(pa),
            rt2: VReg::new(pb),
            rn: gpr_rn(rn1),
            mode: crate::enc::inst::PairMode::Offset,
            offset: base_off as i16,
        }
    } else {
        let pair_op = match k1 {
            LdStKind::LdrX => crate::enc::inst::PairOp::LdpX,
            LdStKind::StrX => crate::enc::inst::PairOp::StpX,
            LdStKind::LdrW => crate::enc::inst::PairOp::LdpW,
            LdStKind::StrW => crate::enc::inst::PairOp::StpW,
            _ => unreachable!(),
        };
        let gpr_rt = |r: u8| if r == 31 { Gpr::ZR } else { Gpr::new(r) };
        A64Inst::LoadStorePair {
            op: pair_op,
            rt: gpr_rt(pa),
            rt2: gpr_rt(pb),
            rn: gpr_rn(rn1),
            mode: crate::enc::inst::PairMode::Offset,
            offset: base_off as i16,
        }
    };
    Some(encode(&inst))
}

#[inline]
fn is_mov_w_self(w: u32) -> Option<u8> {
    // `orr wR, wzr, wR` (shift=LSL, amount=0, rn=31, rd==rm!=31)
    if (w & 0xFFE0_FFE0) != 0x2A00_03E0 {
        return None;
    }
    let rd = (w & 0x1F) as u8;
    let rm = ((w >> 16) & 0x1F) as u8;
    (rd == rm && rd != 31).then_some(rd)
}

#[inline]
fn is_mov_x_self(w: u32) -> bool {
    // `orr xR, xzr, xR` (shift=LSL, amount=0, rn=31, rd==rm!=31)
    if (w & 0xFFE0_FFE0) == 0xAA00_03E0 {
        let rd = (w & 0x1F) as u8;
        let rm = ((w >> 16) & 0x1F) as u8;
        return rd == rm && rd != 31;
    }
    // `orr xR, xR, xzr` (shift=LSL, amount=0, rm=31, rd==rn!=31)
    if (w & 0xFFFF_FC00) == 0xAA1F_0000 {
        let rd = (w & 0x1F) as u8;
        let rn = ((w >> 5) & 0x1F) as u8;
        return rd == rn && rd != 31;
    }
    false
}

#[inline]
fn writes_zero_ext_32(w: u32, target: u8) -> bool {
    let rd = (w & 0x1F) as u8;
    // `ldp wD1, wD2, ...` (offset/pre/post) writes both rt and rt2 zero-extended.
    if (w & 0xFE40_0000) == 0x2840_0000 {
        let rt2 = ((w >> 10) & 0x1F) as u8;
        return rd == target || rt2 == target;
    }
    if rd != target {
        return false;
    }
    // 32-bit `AddSubImm` (add/adds/sub/subs wD, wN, #imm12{, lsl #12})
    (w & 0x9F80_0000) == 0x1100_0000
        // 32-bit `AddSubShifted`
        || (w & 0x9F20_0000) == 0x0B00_0000
        // 32-bit `LogicalShifted`
        || (w & 0x9F00_0000) == 0x0A00_0000
        // 32-bit `LogicalImm`
        || (w & 0x9F80_0000) == 0x1200_0000
        // 32-bit `MovWide` (movz/movn/movk wD)
        || (w & 0x9F80_0000) == 0x1280_0000
        // 32-bit `Bitfield` (sbfm/bfm/ubfm wD)
        || (w & 0x9FC0_0000) == 0x1300_0000
        // 32-bit `Extr`
        || (w & 0x9FC0_0000) == 0x1380_0000
        // 32-bit `CondSelect` (csel/csinc/csinv/csneg wD, incl. cset/cinc)
        || (w & 0xBFE0_0800) == 0x1A80_0000
        // 32-bit `DataProc3` (madd/msub wD)
        || (w & 0xFFE0_0000) == 0x1B00_0000
        // 32-bit `DataProc2` (udiv/sdiv/lslv/lsrv/asrv/rorv/crc32{b,h,w} wD)
        || (w & 0xFFE0_0000) == 0x1AC0_0000
        // 32-bit `DataProc1` (rbit/rev16/rev/clz/cls wD)
        || (w & 0xFFE0_0000) == 0x5AC0_0000
        // 64-bit `clz xD, xN` / `cls xD, xN` (result in 0..=64 -> upper 32 bits are 0)
        || (w & 0xFFFF_FC00) == 0xDAC0_1000
        || (w & 0xFFFF_FC00) == 0xDAC0_1400
        // `ldrb` / `ldrh` / `ldr wD` (scaled, unscaled, pre/post, reg-offset)
        || ((w & 0x3EC0_0000) == 0x3840_0000 && (w >> 30) != 3)
        // `umov wD, vN.<b|h|s>[idx]` (Q == 0)
        || (w & 0xFFE0_FC00) == 0x0E00_3C00
        // `fmov wD, sN` / `fmov wD, hN`
        || (w & 0xFFFF_FC00) == 0x1E26_0000
        || (w & 0xFFFF_FC00) == 0x1EE6_0000
}

fn item_byte_len(off: usize, item: &Item, entries: &[PoolEntry]) -> usize {
    match item {
        Item::Word(_)
        | Item::PinnedWord(_)
        | Item::Branch { .. }
        | Item::Adr { .. }
        | Item::PoolLoad { .. }
        | Item::Reloc { .. } => 4,
        Item::Bind(_) => 0,
        Item::Abs64 { .. } => 8,
        Item::Bytes(b) => b.len(),
        Item::Align { align } => {
            let a = *align as usize;
            if a == 0 { 0 } else { (a - off % a) % a }
        }
        Item::JumpTable { targets, .. } => 4 * targets.len(),
        Item::Pool { entries: pe, align } => {
            let a = *align as usize;
            let pad = if a == 0 { 0 } else { (a - off % a) % a };
            let mut len = pad;
            for &e in pe {
                len += usize::from(entries[e as usize].len);
            }
            len
        }
    }
}

#[cfg(test)]
mod peephole_ldst_tests {
    use super::*;
    use crate::enc::inst::{A64Inst, AddrMode, LdStOp, PairMode, PairOp};
    use crate::enc::regs::Gpr;

    #[test]
    fn pairs_adjacent_ldr_and_str_64_and_32() {
        let mut a = Assembler::new();
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(0), Gpr::SP, AddrMode::Scaled(16)));
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(1), Gpr::SP, AddrMode::Scaled(24)));
        a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::ZR, Gpr::new(2), AddrMode::Scaled(8)));
        a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::ZR, Gpr::new(2), AddrMode::Scaled(0)));
        a.emit(A64Inst::ldst(LdStOp::LdrW, Gpr::new(3), Gpr::new(4), AddrMode::Scaled(4)));
        a.emit(A64Inst::ldst(LdStOp::LdrW, Gpr::new(5), Gpr::new(4), AddrMode::Scaled(8)));
        a.peephole_pair_ldst(0);
        let out = a.finish().expect("assemble");
        assert_eq!(out.code.len(), 12, "6 ldsts must fuse into 3 pairs (12 bytes)");
        let w0 = u32::from_le_bytes(out.code[0..4].try_into().unwrap());
        let w1 = u32::from_le_bytes(out.code[4..8].try_into().unwrap());
        let w2 = u32::from_le_bytes(out.code[8..12].try_into().unwrap());
        assert_eq!(
            w0,
            encode(&A64Inst::LoadStorePair {
                op: PairOp::LdpX,
                rt: Gpr::new(0),
                rt2: Gpr::new(1),
                rn: Gpr::SP,
                mode: PairMode::Offset,
                offset: 16,
            })
        );
        assert_eq!(
            w1,
            encode(&A64Inst::LoadStorePair {
                op: PairOp::StpX,
                rt: Gpr::ZR,
                rt2: Gpr::ZR,
                rn: Gpr::new(2),
                mode: PairMode::Offset,
                offset: 0,
            })
        );
        assert_eq!(
            w2,
            encode(&A64Inst::LoadStorePair {
                op: PairOp::LdpW,
                rt: Gpr::new(3),
                rt2: Gpr::new(5),
                rn: Gpr::new(4),
                mode: PairMode::Offset,
                offset: 4,
            })
        );
    }

    #[test]
    fn rejects_ldp_base_clobber_same_dst_and_label_hazards() {
        let mut a = Assembler::new();
        // Hazard 1: dst1 == base (x0 overwritten before [x0, #8])
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(0), Gpr::new(0), AddrMode::Scaled(0)));
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(1), Gpr::new(0), AddrMode::Scaled(8)));
        // Hazard 2: dst1 == dst2 (unpredictable on AArch64)
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(2), Gpr::SP, AddrMode::Scaled(0)));
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(2), Gpr::SP, AddrMode::Scaled(8)));
        // Hazard 3: intervening label
        let lbl = a.new_label();
        a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(3), Gpr::SP, AddrMode::Scaled(16)));
        a.bind(lbl);
        a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(4), Gpr::SP, AddrMode::Scaled(24)));
        // Hazard 4: offset out of 7-bit scaled range (> 504)
        a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(3), Gpr::SP, AddrMode::Scaled(512)));
        a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(4), Gpr::SP, AddrMode::Scaled(520)));
        a.peephole_pair_ldst(0);
        let out = a.finish().expect("assemble");
        assert_eq!(out.code.len(), 32, "none of the 8 hazardous ldsts may be fused");
    }

    #[test]
    fn does_not_fuse_pinned_volatile_or_inline_asm_ldst_pairs() {
        let mut a = Assembler::new();
        // Volatile / pinned pair via `set_pin_emits(true)`:
        a.set_pin_emits(true);
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(0), Gpr::new(2), AddrMode::Scaled(0)));
        a.emit(A64Inst::ldst(LdStOp::LdrX, Gpr::new(1), Gpr::new(2), AddrMode::Scaled(8)));
        a.set_pin_emits(false);
        // InlineAsm RawWord pair via `emit_pinned`:
        a.emit_pinned(A64Inst::ldst(LdStOp::StrX, Gpr::new(0), Gpr::new(3), AddrMode::Scaled(0)));
        a.emit_pinned(A64Inst::ldst(LdStOp::StrX, Gpr::new(1), Gpr::new(3), AddrMode::Scaled(8)));
        a.peephole_pair_ldst(0);
        let out = a.finish().expect("assemble");
        assert_eq!(
            out.code.len(),
            16,
            "pinned volatile / inline-asm ldst pairs must never be fused into ldp/stp"
        );
    }

    #[test]
    fn pairs_adjacent_fp_simd_s_d_q_ldst_and_rejects_same_dst() {
        let mut a = Assembler::new();
        // D pair (8B)
        a.emit(A64Inst::LoadStoreFp {
            load: true,
            size: FpMemSize::D,
            rt: VReg::new(0),
            rn: Gpr::SP,
            mode: AddrMode::Scaled(16),
        });
        a.emit(A64Inst::LoadStoreFp {
            load: true,
            size: FpMemSize::D,
            rt: VReg::new(1),
            rn: Gpr::SP,
            mode: AddrMode::Scaled(24),
        });
        // Q pair (16B) reversed store
        a.emit(A64Inst::LoadStoreFp {
            load: false,
            size: FpMemSize::Q,
            rt: VReg::new(2),
            rn: Gpr::new(0),
            mode: AddrMode::Scaled(16),
        });
        a.emit(A64Inst::LoadStoreFp {
            load: false,
            size: FpMemSize::Q,
            rt: VReg::new(3),
            rn: Gpr::new(0),
            mode: AddrMode::Scaled(0),
        });
        // S pair (4B) unscaled negative offset
        a.emit(A64Inst::LoadStoreFp {
            load: true,
            size: FpMemSize::S,
            rt: VReg::new(4),
            rn: Gpr::FP,
            mode: AddrMode::Unscaled(-16),
        });
        a.emit(A64Inst::LoadStoreFp {
            load: true,
            size: FpMemSize::S,
            rt: VReg::new(5),
            rn: Gpr::FP,
            mode: AddrMode::Unscaled(-12),
        });
        // Hazard: same destination VReg on load -> must NOT fuse
        a.emit(A64Inst::LoadStoreFp {
            load: true,
            size: FpMemSize::Q,
            rt: VReg::new(6),
            rn: Gpr::SP,
            mode: AddrMode::Scaled(0),
        });
        a.emit(A64Inst::LoadStoreFp {
            load: true,
            size: FpMemSize::Q,
            rt: VReg::new(6),
            rn: Gpr::SP,
            mode: AddrMode::Scaled(16),
        });
        a.peephole_pair_ldst(0);
        let out = a.finish().expect("assemble");
        // 3 fused pairs (12B) + 2 unfused loads (8B) = 20B
        assert_eq!(out.code.len(), 20);
        let w0 = u32::from_le_bytes(out.code[0..4].try_into().unwrap());
        let w1 = u32::from_le_bytes(out.code[4..8].try_into().unwrap());
        let w2 = u32::from_le_bytes(out.code[8..12].try_into().unwrap());
        assert_eq!(
            w0,
            encode(&A64Inst::LoadStorePairFp {
                load: true,
                size: FpMemSize::D,
                rt: VReg::new(0),
                rt2: VReg::new(1),
                rn: Gpr::SP,
                mode: PairMode::Offset,
                offset: 16,
            })
        );
        assert_eq!(
            w1,
            encode(&A64Inst::LoadStorePairFp {
                load: false,
                size: FpMemSize::Q,
                rt: VReg::new(3),
                rt2: VReg::new(2),
                rn: Gpr::new(0),
                mode: PairMode::Offset,
                offset: 0,
            })
        );
        assert_eq!(
            w2,
            encode(&A64Inst::LoadStorePairFp {
                load: true,
                size: FpMemSize::S,
                rt: VReg::new(4),
                rt2: VReg::new(5),
                rn: Gpr::FP,
                mode: PairMode::Offset,
                offset: -16,
            })
        );
    }
}

#[cfg(test)]
mod debug_anchor_tests {
    use super::*;
    use crate::enc::inst::{A64Inst, AddSubOp};
    use crate::enc::regs::{Cond, Gpr, Size};

    #[test]
    fn debug_anchors_resolve_without_labels_and_track_branch_relaxation() {
        let mut a = Assembler::new();
        let target = a.new_label();

        // Anchor before first instruction.
        a.mark_debug_inst(10);
        // Back-to-back anchor with 0 bytes in between deduplicates to the latest ir_raw.
        a.mark_debug_inst(11);
        a.b_cond(Cond::Eq, target);

        // Emit enough NOPs (> 1 MiB) so `b.eq` MUST relax from 4 bytes to 8 bytes!
        a.mark_debug_inst(20);
        for _ in 0..((1 << 18) + 8) {
            a.emit(A64Inst::Nop);
        }

        a.bind(target);
        a.mark_debug_inst(30);
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, Gpr::new(0), Gpr::new(0), 1));
        a.emit(A64Inst::Ret { rn: Gpr::LR });

        // Only the single branch target label was ever allocated.
        assert_eq!(a.labels, 1);

        let out = a.finish().expect("assemble");
        assert_eq!(out.relaxed_branches, 1, "b.eq must have relaxed");
        let target_off = out.label_offset(target).expect("target bound");
        assert_eq!(
            out.debug_offsets,
            vec![(11, 0), (20, 8), (30, target_off)],
            "debug anchors must track post-relaxation byte offsets"
        );
    }

    #[test]
    fn peephole_elides_redundant_mov_w_self_only_when_upper_bits_zeroed() {
        use crate::enc::inst::DataProc1Op;
        use crate::enc::regs::{ElemSize, FpSize, VReg};

        let mut a = Assembler::new();
        let r9 = Gpr::new(9);
        // 1. `clz x9, x9; mov w9, w9` -> elided (result in 0..=64)
        a.emit(A64Inst::DataProc1 {
            op: DataProc1Op::Clz,
            size: Size::X,
            rd: r9,
            rn: r9,
        });
        a.emit(A64Inst::mov(Size::W, r9, r9));
        // 2. `umov w9, v16.b[0]; mov w9, w9` -> elided
        a.emit(A64Inst::VecUmov {
            elem: ElemSize::B,
            rd: r9,
            rn: VReg::new(16),
            index: 0,
        });
        a.emit(A64Inst::mov(Size::W, r9, r9));
        // 3. `fmov w9, s0; mov w9, w9` -> elided
        a.emit(A64Inst::FmovToGpr {
            size: FpSize::S,
            int_size: Size::W,
            rd: r9,
            rn: VReg::new(0),
        });
        a.emit(A64Inst::mov(Size::W, r9, r9));
        // 4. `ldr x9, [x0]; mov w9, w9` -> MUST KEEP (64-bit load may have nonzero upper bits)
        a.emit(A64Inst::ldst(LdStOp::LdrX, r9, Gpr::new(0), AddrMode::Scaled(0)));
        a.emit(A64Inst::mov(Size::W, r9, r9));
        // 5. `add x9, x0, #1; mov w9, w9` -> MUST KEEP (64-bit add)
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, r9, Gpr::new(0), 1));
        a.emit(A64Inst::mov(Size::W, r9, r9));
        // 6. `umov w9, v16.b[0]; label:; mov w9, w9` -> MUST KEEP across label
        let lbl = a.new_label();
        a.emit(A64Inst::VecUmov {
            elem: ElemSize::B,
            rd: r9,
            rn: VReg::new(16),
            index: 0,
        });
        a.bind(lbl);
        a.emit(A64Inst::mov(Size::W, r9, r9));

        a.peephole_redundant_zext_w(0);
        let out = a.finish().expect("assemble");
        // Kept: 3 elided pairs (3 insts) + 3 kept pairs (6 insts) = 9 insts (36 bytes)
        assert_eq!(out.code.len(), 36, "expected exactly 3 redundant mov w9, w9 elided");
    }

    #[test]
    fn peephole_fuses_ushr_xtn_to_shrn_with_soundness_guards() {
        use crate::enc::inst::{VecShiftOp, VecUnOp};
        use crate::enc::regs::{VArr, VReg};

        let mut a = Assembler::new();
        let (v0, v1, v2, v3) = (VReg::new(0), VReg::new(1), VReg::new(2), VReg::new(3));

        // 1. `ushr v0.8h, v1.8h, #8; xtn v0.8b, v0.8h` -> `shrn v0.8b, v1.8h, #8`
        a.mark_debug_inst(1);
        a.emit(A64Inst::VecShiftImm { op: VecShiftOp::Ushr, arr: VArr::H8, rd: v0, rn: v1, shift: 8 });
        a.mark_debug_inst(2);
        a.emit(A64Inst::vec_un(VecUnOp::Xtn, VArr::B8, v0, v0));

        // 2. `ushr v2.4s, v3.4s, #1; xtn v2.4h, v2.4s` -> `shrn v2.4h, v3.4s, #1`
        a.emit(A64Inst::VecShiftImm { op: VecShiftOp::Ushr, arr: VArr::S4, rd: v2, rn: v3, shift: 1 });
        a.emit(A64Inst::vec_un(VecUnOp::Xtn, VArr::H4, v2, v2));

        // 3. `ushr v1.2d, v1.2d, #32; xtn v1.2s, v1.2d` -> `shrn v1.2s, v1.2d, #32` (in-place)
        a.emit(A64Inst::VecShiftImm { op: VecShiftOp::Ushr, arr: VArr::D2, rd: v1, rn: v1, shift: 32 });
        a.emit(A64Inst::vec_un(VecUnOp::Xtn, VArr::S2, v1, v1));

        // 4. Reject out-of-range shift (`ushr.8h #9` > out_bits 8)
        a.emit(A64Inst::VecShiftImm { op: VecShiftOp::Ushr, arr: VArr::H8, rd: v0, rn: v1, shift: 9 });
        a.emit(A64Inst::vec_un(VecUnOp::Xtn, VArr::B8, v0, v0));

        // 5. Reject `rd_xtn != rd_ushr` (intermediate `v0` could remain live)
        a.emit(A64Inst::VecShiftImm { op: VecShiftOp::Ushr, arr: VArr::H8, rd: v0, rn: v1, shift: 4 });
        a.emit(A64Inst::vec_un(VecUnOp::Xtn, VArr::B8, v2, v0));

        // 6. Reject label barrier between `ushr` and `xtn`
        let lbl = a.new_label();
        a.emit(A64Inst::VecShiftImm { op: VecShiftOp::Ushr, arr: VArr::H8, rd: v0, rn: v1, shift: 4 });
        a.bind(lbl);
        a.emit(A64Inst::vec_un(VecUnOp::Xtn, VArr::B8, v0, v0));

        // 7. Reject mismatched element width (`4s` shift followed by `8b` xtn)
        a.emit(A64Inst::VecShiftImm { op: VecShiftOp::Ushr, arr: VArr::S4, rd: v0, rn: v1, shift: 4 });
        a.emit(A64Inst::vec_un(VecUnOp::Xtn, VArr::B8, v0, v0));

        // 8. Reject `q_ushr == 0` (`ushr.4h` cannot fuse with `xtn.8b`)
        a.emit(A64Inst::VecShiftImm { op: VecShiftOp::Ushr, arr: VArr::H4, rd: v0, rn: v1, shift: 4 });
        a.emit(A64Inst::vec_un(VecUnOp::Xtn, VArr::B8, v0, v0));

        a.mark_debug_inst(99);
        a.peephole_ushr_xtn_to_shrn();
        let out = a.finish().expect("assemble");
        // 3 fused pairs (12B) + 5 unfused pairs (40B) = 52B
        assert_eq!(out.code.len(), 52);
        let word = |idx: usize| u32::from_le_bytes(out.code[idx * 4..(idx + 1) * 4].try_into().unwrap());
        assert_eq!(
            word(0),
            encode(&A64Inst::VecShiftImm { op: VecShiftOp::Shrn, arr: VArr::B8, rd: v0, rn: v1, shift: 8 })
        );
        assert_eq!(
            word(1),
            encode(&A64Inst::VecShiftImm { op: VecShiftOp::Shrn, arr: VArr::H4, rd: v2, rn: v3, shift: 1 })
        );
        assert_eq!(
            word(2),
            encode(&A64Inst::VecShiftImm { op: VecShiftOp::Shrn, arr: VArr::S2, rd: v1, rn: v1, shift: 32 })
        );
        // Debug anchors 1 and 2 collapse onto offset 0 (keeping latest ir_raw=2); anchor 99 tracks offset 52.
        assert_eq!(out.debug_offsets, vec![(2, 0), (99, 52)]);
    }

    #[test]
    fn peephole_elides_tst_0x8888_after_shrn_of_vec_cmp_mask() {
        use crate::enc::inst::{LogicImmOp, VecBinOp, VecShiftOp};
        use crate::enc::regs::FpSize;

        let mut a = Assembler::new();
        let target = a.new_label();
        let v0 = VReg::new(0);
        let v1 = VReg::new(1);
        let v2 = VReg::new(2);
        let x9 = Gpr::new(9);
        a.emit(A64Inst::vec(VecBinOp::Cmeq, VArr::B16, v2, v0, v1));
        a.emit(A64Inst::VecShiftImm {
            op: VecShiftOp::Shrn,
            arr: VArr::B8,
            rd: v2,
            rn: v2,
            shift: 4,
        });
        a.emit(A64Inst::FmovToGpr {
            size: FpSize::D,
            int_size: Size::X,
            rd: x9,
            rn: v2,
        });
        a.emit(
            A64Inst::logic_imm(LogicImmOp::Ands, Size::X, Gpr::ZR, x9, 0x8888_8888_8888_8888)
                .unwrap(),
        );
        a.b_cond(Cond::Ne, target);
        a.bind(target);
        a.emit(A64Inst::ret());
        a.peephole_elide_shrn_tst_0x8888();
        let out = a.finish().unwrap();
        let ws: Vec<u32> = out
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(ws.len(), 5, "tst #0x8888... + b.ne must fold to cbnz: {ws:#x?}");
        assert_eq!(
            ws[3],
            encode(&A64Inst::Cbz {
                nonzero: true,
                size: Size::X,
                rt: x9,
                offset: 4,
            })
        );
    }

    #[test]
    fn peephole_elides_unpinned_mov_x_self_and_preserves_pinned_and_mov_w_self() {
        let mut a = Assembler::new();
        let x9 = Gpr::new(9);
        let x10 = Gpr::new(10);
        // 1. Unpinned `orr x9, xzr, x9` -> elided
        a.emit(A64Inst::mov(Size::X, x9, x9));
        // 2. Unpinned `orr x9, x9, xzr` -> elided
        a.emit(A64Inst::logic(crate::enc::inst::LogicOp::Orr, Size::X, x9, x9, Gpr::ZR));
        // 3. Pinned `mov x9, x9` -> preserved
        a.set_pin_emits(true);
        a.emit(A64Inst::mov(Size::X, x9, x9));
        a.set_pin_emits(false);
        // 4. `mov w9, w9` after 64-bit write -> preserved (zeroes upper 32 bits)
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x9, x10, 1));
        a.emit(A64Inst::mov(Size::W, x9, x9));
        // 5. Real `mov x9, x10` -> preserved
        a.emit(A64Inst::mov(Size::X, x9, x10));

        a.peephole_redundant_zext_w(0);
        let out = a.finish().expect("assemble");
        // Kept: pinned mov x9,x9 + add x9 + mov w9,w9 + mov x9,x10 = 4 insts (16 bytes)
        assert_eq!(out.code.len(), 16);
    }

    #[test]
    fn peepholes_respect_min_byte_offset_4() {
        // 1. `peephole_pair_ldst(4)` must leave `[0, 4)` untouched and still fuse at offset 4.
        let mut a = Assembler::new();
        a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(0), Gpr::SP, AddrMode::Scaled(0)));
        a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(1), Gpr::SP, AddrMode::Scaled(8)));
        a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(2), Gpr::SP, AddrMode::Scaled(16)));
        a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::new(3), Gpr::SP, AddrMode::Scaled(24)));
        a.peephole_pair_ldst(4);
        let out = a.finish().expect("assemble");
        assert_eq!(out.code.len(), 12, "offset 0 kept, (4,8) fused, trailing kept");
        let w0 = u32::from_le_bytes(out.code[0..4].try_into().unwrap());
        let w1 = u32::from_le_bytes(out.code[4..8].try_into().unwrap());
        assert_eq!(
            w0,
            encode(&A64Inst::ldst(LdStOp::StrX, Gpr::new(0), Gpr::SP, AddrMode::Scaled(0)))
        );
        assert_eq!(
            w1,
            encode(&A64Inst::LoadStorePair {
                op: crate::enc::inst::PairOp::StpX,
                rt: Gpr::new(1),
                rt2: Gpr::new(2),
                rn: Gpr::SP,
                mode: crate::enc::inst::PairMode::Offset,
                offset: 8,
            })
        );

        // 2. `peephole_redundant_zext_w(4)` keeps a self-move at offset 0 and drops one at offset 4+.
        let mut b = Assembler::new();
        let x9 = Gpr::new(9);
        b.emit(A64Inst::mov(Size::X, x9, x9)); // offset 0 -> preserved
        b.emit(A64Inst::add_imm(AddSubOp::Add, Size::W, x9, x9, 1)); // offset 4 -> zero-exts x9
        b.emit(A64Inst::mov(Size::W, x9, x9)); // offset 8 -> dropped
        b.peephole_redundant_zext_w(4);
        let out_b = b.finish().expect("assemble");
        assert_eq!(out_b.code.len(), 8);
        assert_eq!(
            u32::from_le_bytes(out_b.code[0..4].try_into().unwrap()),
            encode(&A64Inst::mov(Size::X, x9, x9))
        );
    }

    #[test]
    fn peephole_tail_merge_mov_ret_merges_and_drops_fallthrough() {
        let mut a = Assembler::new();
        let l_ret = a.new_label();
        let x0 = Gpr::new(0);
        let x1 = Gpr::new(1);
        let x2 = Gpr::new(2);
        // Block 0: matching `mov x0, x1; b l_ret` -> redirects to shared `mov x0, x1; ret`
        a.mark_debug_inst(1);
        a.emit(A64Inst::mov(Size::X, x0, x1));
        a.mark_debug_inst(2);
        a.b(l_ret);
        // Block 1: non-matching `mov x0, x2; b l_ret` -> untouched
        a.emit(A64Inst::mov(Size::X, x0, x2));
        a.b(l_ret);
        // Block 2: fallthrough matching `mov x0, x1; b l_ret` -> dropped completely
        a.emit(A64Inst::mov(Size::X, x0, x1));
        a.b(l_ret);
        // Block 3: shared `mov x0, x1; l_ret: ret`
        a.mark_debug_inst(3);
        a.emit(A64Inst::mov(Size::X, x0, x1));
        a.bind(l_ret);
        a.emit(A64Inst::ret());

        a.peephole_tail_merge_mov_ret();
        let out = a.finish().expect("assemble");
        // Kept: `b l_mov_ret` (4) + `mov x0, x2; b l_ret` (8) + `mov x0, x1; ret` (8) = 20B (down from 32B)
        assert_eq!(out.code.len(), 20);
        assert!(
            out.debug_offsets.windows(2).all(|w| w[0].1 < w[1].1),
            "debug offsets must remain strictly increasing: {:?}",
            out.debug_offsets
        );
    }

    #[test]
    fn peephole_zext_and_pair_ldst_matches_two_pass_in_place() {
        let build = || {
            let mut a = Assembler::new();
            let x0 = Gpr::new(0);
            let x1 = Gpr::new(1);
            let x2 = Gpr::new(2);
            let x9 = Gpr::new(9);
            // Case 1: `ldr w1; mov w1, w1 (drop); ldr w2` -> `ldp w1, w2` with monotonic anchors.
            a.mark_debug_inst(10);
            a.emit(A64Inst::ldst(LdStOp::LdrW, x1, x0, AddrMode::Scaled(0)));
            a.mark_debug_inst(11);
            a.emit(A64Inst::mov(Size::W, x1, x1));
            a.mark_debug_inst(12);
            a.emit(A64Inst::ldst(LdStOp::LdrW, x2, x0, AddrMode::Scaled(4)));
            // Case 2: `ldr w1; ldr w2` (pair to ldp w1,w2) then `mov w1, w1` (drop).
            a.mark_debug_inst(13);
            a.emit(A64Inst::ldst(LdStOp::LdrW, x1, x0, AddrMode::Scaled(8)));
            a.emit(A64Inst::ldst(LdStOp::LdrW, x2, x0, AddrMode::Scaled(12)));
            a.mark_debug_inst(14);
            a.emit(A64Inst::mov(Size::W, x1, x1));
            // Case 3: `str x0; mov x9, x9 (drop); str x1` with anchor ONLY on dropped `mov`.
            a.emit(A64Inst::ldst(LdStOp::StrX, x0, Gpr::SP, AddrMode::Scaled(0)));
            a.mark_debug_inst(15);
            a.emit(A64Inst::mov(Size::X, x9, x9));
            a.emit(A64Inst::ldst(LdStOp::StrX, x1, Gpr::SP, AddrMode::Scaled(8)));
            a.mark_debug_inst(16);
            a.emit(A64Inst::ret());
            a
        };

        for min_off in [0usize, 4usize] {
            let mut multi_pass = build();
            multi_pass.peephole_redundant_zext_w(min_off);
            multi_pass.peephole_pair_ldst(min_off);
            multi_pass.peephole_redundant_zext_w(min_off);
            let out_multi = multi_pass.finish().expect("multi-pass finish");

            let mut fused = build();
            fused.peephole_zext_and_pair_ldst(min_off);
            let out_fused = fused.finish().expect("fused finish");

            assert_eq!(out_fused.code, out_multi.code, "min_off={min_off}");
            assert_eq!(
                out_fused.debug_offsets, out_multi.debug_offsets,
                "min_off={min_off}"
            );
            assert!(
                out_fused.debug_offsets.windows(2).all(|w| w[0].1 < w[1].1),
                "debug offsets must be strictly increasing for min_off={min_off}: {:?}",
                out_fused.debug_offsets
            );
        }
    }

    #[test]
    fn peephole_elide_shrn_tst_0x8888_extended_ands_and_standalone_and() {
        use crate::enc::inst::{DataProc1Op, LogicImmOp, VecBinOp, VecShiftOp};
        use crate::enc::regs::FpSize;

        let (v0, v1, v2) = (VReg::new(0), VReg::new(1), VReg::new(2));
        let (x9, x10) = (Gpr::new(9), Gpr::new(10));

        // 1. `tst x9, #0x8888...; b.ne target; add x10, x10, #1; cmp x10, #0; target: ret`
        //    (fallthrough is NOT a Bind/B, flags are overwritten before any flag read).
        let mut a = Assembler::new();
        let target = a.new_label();
        a.emit(A64Inst::vec(VecBinOp::Cmeq, VArr::B16, v2, v0, v1));
        a.emit(A64Inst::VecShiftImm { op: VecShiftOp::Shrn, arr: VArr::B8, rd: v2, rn: v2, shift: 4 });
        a.emit(A64Inst::FmovToGpr { size: FpSize::D, int_size: Size::X, rd: x9, rn: v2 });
        a.emit(A64Inst::logic_imm(LogicImmOp::Ands, Size::X, Gpr::ZR, x9, 0x8888_8888_8888_8888).unwrap());
        a.b_cond(Cond::Ne, target);
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x10, x10, 1));
        a.emit(A64Inst::cmp_imm(Size::X, x10, 0));
        a.bind(target);
        a.emit(A64Inst::ret());
        a.peephole_elide_shrn_tst_0x8888();
        let ws_a: Vec<u32> = a
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(ws_a.len(), 7, "tst #0x8888 with dead fallthrough flags must fold to cbnz");
        assert_eq!(
            ws_a[3],
            encode(&A64Inst::Cbz { nonzero: true, size: Size::X, rt: x9, offset: 12 })
        );

        // 2. `ands x10, x9, #0x8888...; b.ne found; mov x10, #0; ret; found: rbit x10, x10; clz x10, x10; lsr x10, x10, #2; mov x0, x10; ret`
        let mut b = Assembler::new();
        let found = b.new_label();
        b.emit(A64Inst::vec(VecBinOp::Cmeq, VArr::B16, v2, v0, v1));
        b.emit(A64Inst::VecShiftImm { op: VecShiftOp::Shrn, arr: VArr::B8, rd: v2, rn: v2, shift: 4 });
        b.emit(A64Inst::FmovToGpr { size: FpSize::D, int_size: Size::X, rd: x9, rn: v2 });
        b.emit(A64Inst::logic_imm(LogicImmOp::Ands, Size::X, x10, x9, 0x8888_8888_8888_8888).unwrap());
        b.b_cond(Cond::Ne, found);
        b.emit(A64Inst::MovWide { op: crate::enc::MovWideOp::Movz, size: Size::X, rd: x10, imm16: 0, shift: 0 });
        b.emit(A64Inst::ret());
        b.bind(found);
        b.emit(A64Inst::DataProc1 { op: DataProc1Op::Rbit, size: Size::X, rd: x10, rn: x10 });
        b.emit(A64Inst::DataProc1 { op: DataProc1Op::Clz, size: Size::X, rd: x10, rn: x10 });
        b.emit(A64Inst::lsr_imm(Size::X, x10, x10, 2));
        b.emit(A64Inst::mov(Size::X, Gpr::new(0), x10));
        b.emit(A64Inst::ret());
        b.peephole_elide_shrn_tst_0x8888();
        let ws_b: Vec<u32> = b
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(ws_b.len(), 11, "ands #0x8888 + b.ne + rbit/clz/lsr#2 must fold to cbnz x9");
        assert_eq!(
            ws_b[3],
            encode(&A64Inst::Cbz { nonzero: true, size: Size::X, rt: x9, offset: 12 })
        );
        assert_eq!(
            ws_b[6],
            encode(&A64Inst::DataProc1 { op: DataProc1Op::Rbit, size: Size::X, rd: x10, rn: x9 })
        );

        // 3. Standalone `and x10, x9, #0x8888...; rbit x10, x10; clz x10, x10; lsr x10, x10, #2`
        let mut c = Assembler::new();
        c.emit(A64Inst::vec(VecBinOp::Cmeq, VArr::B16, v2, v0, v1));
        c.emit(A64Inst::VecShiftImm { op: VecShiftOp::Shrn, arr: VArr::B8, rd: v2, rn: v2, shift: 4 });
        c.emit(A64Inst::FmovToGpr { size: FpSize::D, int_size: Size::X, rd: x9, rn: v2 });
        c.emit(A64Inst::logic_imm(LogicImmOp::And, Size::X, x10, x9, 0x8888_8888_8888_8888).unwrap());
        c.emit(A64Inst::DataProc1 { op: DataProc1Op::Rbit, size: Size::X, rd: x10, rn: x10 });
        c.emit(A64Inst::DataProc1 { op: DataProc1Op::Clz, size: Size::X, rd: x10, rn: x10 });
        c.emit(A64Inst::lsr_imm(Size::X, x10, x10, 2));
        c.peephole_elide_shrn_tst_0x8888();
        let ws_c: Vec<u32> = c
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(ws_c.len(), 6, "standalone and #0x8888 before rbit/clz/lsr#2 must drop");
        assert_eq!(
            ws_c[3],
            encode(&A64Inst::DataProc1 { op: DataProc1Op::Rbit, size: Size::X, rd: x10, rn: x9 })
        );

        // 4. Negative guard: live NZCV consumer (`cset`) on fallthrough must prevent `tst -> cbnz`.
        let mut d = Assembler::new();
        let l = d.new_label();
        d.emit(A64Inst::vec(VecBinOp::Cmeq, VArr::B16, v2, v0, v1));
        d.emit(A64Inst::VecShiftImm { op: VecShiftOp::Shrn, arr: VArr::B8, rd: v2, rn: v2, shift: 4 });
        d.emit(A64Inst::FmovToGpr { size: FpSize::D, int_size: Size::X, rd: x9, rn: v2 });
        d.emit(A64Inst::logic_imm(LogicImmOp::Ands, Size::X, Gpr::ZR, x9, 0x8888_8888_8888_8888).unwrap());
        d.b_cond(Cond::Ne, l);
        d.emit(A64Inst::cset(Size::W, Gpr::new(0), Cond::Eq));
        d.bind(l);
        d.emit(A64Inst::ret());
        d.peephole_elide_shrn_tst_0x8888();
        assert_eq!(d.finish().unwrap().code.len(), 28, "live cset must block tst -> cbnz");
    }

    #[test]
    fn peephole_branch_folding_threads_branches_and_folds_b_to_brk_and_ret() {
        let mut a = Assembler::new();
        let l_chain = a.new_label();
        let l_brk = a.new_label();
        let l_ret = a.new_label();
        let l_fall = a.new_label();
        let x9 = Gpr::new(9);

        a.b_cond(Cond::Eq, l_chain);
        a.b(l_brk);
        a.b(l_ret);
        a.b(l_fall);
        a.bind(l_fall);
        a.emit(A64Inst::ret());
        a.bind(l_chain);
        a.b(l_ret);
        a.bind(l_brk);
        a.emit(A64Inst::Brk { imm: 1 });
        a.bind(l_ret);
        a.emit(A64Inst::ret());

        a.peephole_branch_folding(true);
        let out = a.finish().unwrap();
        let ws: Vec<u32> = out
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        // Kept: b.eq l_ret (0), brk #1 (4), ret (8), ret (12), b l_ret (16), brk #1 (20), ret (24)
        assert_eq!(ws.len(), 7, "fallthrough b must be dropped: {ws:#x?}");
        assert_eq!(ws[0], encode(&A64Inst::BCond { cond: Cond::Eq, offset: 24 }));
        assert_eq!(ws[1], encode(&A64Inst::Brk { imm: 1 }));
        assert_eq!(ws[2], RET_WORD);

        // `allow_b_to_ret = false` leaves `b l_ret` untouched (still folds `b -> brk`).
        let mut b = Assembler::new();
        let lb = b.new_label();
        let lr = b.new_label();
        b.b(lb);
        b.b(lr);
        b.bind(lb);
        b.emit(A64Inst::Brk { imm: 7 });
        b.bind(lr);
        b.emit(A64Inst::ret());
        b.peephole_branch_folding(false);
        let ws_b: Vec<u32> = b
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(ws_b[0], encode(&A64Inst::Brk { imm: 7 }));
        assert_eq!(ws_b[1], encode(&A64Inst::B { offset: 8 }));
        let _ = x9;
    }

    #[test]
    fn peephole_branch_folding_drops_fallthrough_cond_and_inverts_over_b() {
        let x9 = Gpr::new(9);
        let x10 = Gpr::new(10);

        // (A1) Fallthrough `b.ls L_next` with dead preceding `cmp` drops both instructions.
        let mut a = Assembler::new();
        let l_next = a.new_label();
        let l_end = a.new_label();
        a.emit(A64Inst::cmp_imm(Size::W, x9, 0x39));
        a.b_cond(Cond::Ls, l_next);
        a.bind(l_next);
        a.emit(A64Inst::cmp_imm(Size::W, x10, 0));
        a.b_cond(Cond::Eq, l_end);
        a.emit(A64Inst::cset(Size::W, x10, Cond::Eq));
        a.bind(l_end);
        a.emit(A64Inst::ret());
        a.peephole_branch_folding(true);
        let ws_a: Vec<u32> = a
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(ws_a.len(), 4, "dead cmp + fallthrough b.ls must drop: {ws_a:#x?}");
        assert_eq!(ws_a[0], encode(&A64Inst::cmp_imm(Size::W, x10, 0)));

        // (A2) Fallthrough `b.ls L_next` before live NZCV reader `csel` drops only `b.ls`.
        let mut b = Assembler::new();
        let l_csel = b.new_label();
        b.emit(A64Inst::cmp_imm(Size::W, x9, 0x39));
        b.b_cond(Cond::Ls, l_csel);
        b.bind(l_csel);
        b.emit(A64Inst::cset(Size::W, x10, Cond::Ls));
        b.emit(A64Inst::ret());
        b.peephole_branch_folding(true);
        let ws_b: Vec<u32> = b
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(ws_b.len(), 3, "live cset must keep cmp while dropping fallthrough b.ls: {ws_b:#x?}");
        assert_eq!(ws_b[0], encode(&A64Inst::cmp_imm(Size::W, x9, 0x39)));
        assert_eq!(ws_b[1], encode(&A64Inst::cset(Size::W, x10, Cond::Ls)));

        // (B) Invert `b.cc/cbz/tbz L_next; b L_target; L_next:`.
        let mut c = Assembler::new();
        let (l_n1, l_n2, l_n3, l_mid, l_n4, l_tgt) = (
            c.new_label(),
            c.new_label(),
            c.new_label(),
            c.new_label(),
            c.new_label(),
            c.new_label(),
        );
        c.b_cond(Cond::Eq, l_n1);
        c.b(l_tgt);
        c.bind(l_n1);
        c.cbz(Size::X, x9, l_n2);
        c.b(l_tgt);
        c.bind(l_n2);
        c.tbz(x10, 3, l_n3);
        c.b(l_tgt);
        c.bind(l_n3);
        // Negative guard: intervening `Bind(l_mid)` prevents inversion.
        c.b_cond(Cond::Ne, l_n4);
        c.bind(l_mid);
        c.b(l_tgt);
        c.bind(l_n4);
        c.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x9, x9, 1));
        c.bind(l_tgt);
        c.emit(A64Inst::ret());
        c.peephole_branch_folding(false);
        let ws_c: Vec<u32> = c
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        // Kept: b.ne l_tgt (0), cbnz l_tgt (1), tbnz l_tgt (2), b.ne l_n4 (3), b l_tgt (4), add (5), ret (6).
        assert_eq!(ws_c.len(), 7, "expected 3 inversions and 1 guarded pair: {ws_c:#x?}");
        assert_eq!(ws_c[0], encode(&A64Inst::BCond { cond: Cond::Ne, offset: 24 }));
        assert_eq!(ws_c[1], encode(&A64Inst::Cbz { nonzero: true, size: Size::X, rt: x9, offset: 20 }));
        assert_eq!(ws_c[2], encode(&A64Inst::Tbz { nonzero: true, rt: x10, bit: 3, offset: 16 }));
        assert_eq!(ws_c[3], encode(&A64Inst::BCond { cond: Cond::Ne, offset: 8 }));
        assert_eq!(ws_c[4], encode(&A64Inst::B { offset: 8 }));
    }

    #[test]
    fn peephole_misc_cleanup_folds_cmp_zero_cset_tbz_mov_zero_and_sp_reload() {
        let mut a = Assembler::new();
        let l_done = a.new_label();
        let (x9, x10, x11, x0) = (Gpr::new(9), Gpr::new(10), Gpr::new(11), Gpr::new(0));
        // 1. `cmp x9, #0; b.eq l_done` -> `cbz x9, l_done` (flags killed by following `cmp x9, #5`)
        a.emit(A64Inst::cmp_imm(Size::X, x9, 0));
        a.b_cond(Cond::Eq, l_done);
        // 2. `cmp x9, #5; cset w10, lt; tbz w10, #0, l_done` -> `cmp x9, #5; b.ge l_done`
        a.emit(A64Inst::cmp_imm(Size::X, x9, 5));
        a.emit(A64Inst::cset(Size::W, x10, Cond::Lt));
        a.tbz(x10, 0, l_done);
        // 3. Dead `mov x11, #0` before `str xzr, [sp, #16]`
        a.emit(A64Inst::MovWide { op: crate::enc::MovWideOp::Movz, size: Size::X, rd: x11, imm16: 0, shift: 0 });
        a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::ZR, Gpr::SP, AddrMode::Scaled(16)));
        // 4. `str x9, [sp, #24]; ldr x9, [sp, #24]` -> drop `ldr`
        a.emit(A64Inst::ldst(LdStOp::StrX, x9, Gpr::SP, AddrMode::Scaled(24)));
        a.emit(A64Inst::ldst(LdStOp::LdrX, x9, Gpr::SP, AddrMode::Scaled(24)));
        // 5. `str xzr, [sp, #32]; ldr x11, [sp, #32]` -> `mov x11, xzr`
        a.emit(A64Inst::ldst(LdStOp::StrX, Gpr::ZR, Gpr::SP, AddrMode::Scaled(32)));
        a.emit(A64Inst::ldst(LdStOp::LdrX, x11, Gpr::SP, AddrMode::Scaled(32)));
        // 6. `str x9, [sp, #40]; ldr x0, [sp, #40]` -> `mov x0, x9`
        a.emit(A64Inst::ldst(LdStOp::StrX, x9, Gpr::SP, AddrMode::Scaled(40)));
        a.emit(A64Inst::ldst(LdStOp::LdrX, x0, Gpr::SP, AddrMode::Scaled(40)));
        a.bind(l_done);
        a.emit(A64Inst::MovWide { op: crate::enc::MovWideOp::Movz, size: Size::X, rd: x10, imm16: 1, shift: 0 });
        a.emit(A64Inst::MovWide { op: crate::enc::MovWideOp::Movz, size: Size::X, rd: x11, imm16: 2, shift: 0 });
        a.emit(A64Inst::ret());

        a.peephole_misc_cleanup();
        let ws: Vec<u32> = a
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        // 1+2+1+1+2+2+3 = 12 insns (down from 16 insns)
        assert_eq!(ws.len(), 12, "unexpected insn count after misc cleanup: {ws:#x?}");
        assert_eq!(ws[0], encode(&A64Inst::Cbz { nonzero: false, size: Size::X, rt: x9, offset: 36 }));
        assert_eq!(ws[1], encode(&A64Inst::cmp_imm(Size::X, x9, 5)));
        assert_eq!(ws[2], encode(&A64Inst::BCond { cond: Cond::Ge, offset: 28 }));
        assert_eq!(ws[3], encode(&A64Inst::ldst(LdStOp::StrX, Gpr::ZR, Gpr::SP, AddrMode::Scaled(16))));
        assert_eq!(ws[4], encode(&A64Inst::ldst(LdStOp::StrX, x9, Gpr::SP, AddrMode::Scaled(24))));
        assert_eq!(ws[6], encode(&A64Inst::mov(Size::X, x11, Gpr::ZR)));
        assert_eq!(ws[8], encode(&A64Inst::mov(Size::X, x0, x9)));
    }

    #[test]
    fn peephole_elide_shrn_tst_0x8888_matches_lsr_w_and_propagates_single_pred_bind() {
        use crate::enc::inst::{DataProc1Op, LogicImmOp, VecBinOp, VecShiftOp};
        use crate::enc::regs::FpSize;

        let (v0, v1, v2) = (VReg::new(0), VReg::new(1), VReg::new(2));
        let (x9, x10) = (Gpr::new(9), Gpr::new(10));

        // 1. Standalone `and x10, x9, #0x8888...; rbit x10, x10; clz x10, x10; lsr w10, w10, #2`.
        let mut a = Assembler::new();
        a.emit(A64Inst::vec(VecBinOp::Cmeq, VArr::B16, v2, v0, v1));
        a.emit(A64Inst::VecShiftImm { op: VecShiftOp::Shrn, arr: VArr::B8, rd: v2, rn: v2, shift: 4 });
        a.emit(A64Inst::FmovToGpr { size: FpSize::D, int_size: Size::X, rd: x9, rn: v2 });
        a.emit(A64Inst::logic_imm(LogicImmOp::And, Size::X, x10, x9, 0x8888_8888_8888_8888).unwrap());
        a.emit(A64Inst::DataProc1 { op: DataProc1Op::Rbit, size: Size::X, rd: x10, rn: x10 });
        a.emit(A64Inst::DataProc1 { op: DataProc1Op::Clz, size: Size::X, rd: x10, rn: x10 });
        a.emit(A64Inst::lsr_imm(Size::W, x10, x10, 2));
        a.peephole_elide_shrn_tst_0x8888();
        let ws_a: Vec<u32> = a
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(ws_a.len(), 6, "lsr wK, wK, #2 must allow eliding and #0x8888");
        assert_eq!(
            ws_a[3],
            encode(&A64Inst::DataProc1 { op: DataProc1Op::Rbit, size: Size::X, rd: x10, rn: x9 })
        );

        // 2. Single-predecessor forward branch target propagates `pure_v` across `Item::Bind`.
        let mut b = Assembler::new();
        let l_single = b.new_label();
        let l_end = b.new_label();
        b.emit(A64Inst::vec(VecBinOp::Cmeq, VArr::B16, v2, v0, v1));
        b.b(l_single);
        b.bind(l_single);
        b.emit(A64Inst::VecShiftImm { op: VecShiftOp::Shrn, arr: VArr::B8, rd: v2, rn: v2, shift: 4 });
        b.emit(A64Inst::FmovToGpr { size: FpSize::D, int_size: Size::X, rd: x9, rn: v2 });
        b.emit(A64Inst::logic_imm(LogicImmOp::Ands, Size::X, Gpr::ZR, x9, 0x8888_8888_8888_8888).unwrap());
        b.b_cond(Cond::Ne, l_end);
        b.bind(l_end);
        b.emit(A64Inst::ret());
        b.peephole_elide_shrn_tst_0x8888();
        let ws_b: Vec<u32> = b
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(ws_b.len(), 6, "single-pred Bind must propagate pure_v and fold tst; b.ne");
        assert_eq!(
            ws_b[4],
            encode(&A64Inst::Cbz { nonzero: true, size: Size::X, rt: x9, offset: 4 })
        );

        // 3. Negative guard: multi-predecessor label resets `pure_v`.
        let mut c = Assembler::new();
        let l_merge = c.new_label();
        let l_end_c = c.new_label();
        c.b_cond(Cond::Eq, l_merge);
        c.emit(A64Inst::vec(VecBinOp::Cmeq, VArr::B16, v2, v0, v1));
        c.b(l_merge);
        c.bind(l_merge);
        c.emit(A64Inst::VecShiftImm { op: VecShiftOp::Shrn, arr: VArr::B8, rd: v2, rn: v2, shift: 4 });
        c.emit(A64Inst::FmovToGpr { size: FpSize::D, int_size: Size::X, rd: x9, rn: v2 });
        c.emit(A64Inst::logic_imm(LogicImmOp::Ands, Size::X, Gpr::ZR, x9, 0x8888_8888_8888_8888).unwrap());
        c.b_cond(Cond::Ne, l_end_c);
        c.bind(l_end_c);
        c.emit(A64Inst::ret());
        c.peephole_elide_shrn_tst_0x8888();
        assert_eq!(c.finish().unwrap().code.len(), 32, "multi-pred Bind must reset pure_v");
    }

    #[test]
    fn peephole_misc_cleanup_widened_cset_gaps_and_strw_strb_reloads() {
        use crate::enc::inst::LogicImmOp;

        let mut a = Assembler::new();
        let l_done = a.new_label();
        let (x9, x10, x11, x0) = (Gpr::new(9), Gpr::new(10), Gpr::new(11), Gpr::new(0));
        // 1. `cset w10, lt; add x11, x11, #1; tbz w10, #0, l_done` -> `add; b.ge`.
        a.emit(A64Inst::cmp_imm(Size::X, x9, 5));
        a.emit(A64Inst::cset(Size::W, x10, Cond::Lt));
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x11, x11, 1));
        a.tbz(x10, 0, l_done);
        // 2. `cset w10, eq; add x11, x11, #2; cmp w10, #0; b.ne l_done` -> `add; b.eq`.
        a.emit(A64Inst::cmp_imm(Size::X, x9, 7));
        a.emit(A64Inst::cset(Size::W, x10, Cond::Eq));
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x11, x11, 2));
        a.emit(A64Inst::cmp_imm(Size::W, x10, 0));
        a.b_cond(Cond::Ne, l_done);
        // 3. Negative: flag-writing intervening `adds` blocks folding.
        a.emit(A64Inst::cmp_imm(Size::X, x9, 9));
        a.emit(A64Inst::cset(Size::W, x10, Cond::Gt));
        a.emit(A64Inst::add_imm(AddSubOp::Adds, Size::X, x11, x11, 1));
        a.tbz(x10, 0, l_done);
        // 4. `str w9, [sp, #16]; ldr w9, [sp, #16]` after 64-bit write -> `str w9; mov w9, w9`.
        a.emit(A64Inst::ldst(LdStOp::StrW, x9, Gpr::SP, AddrMode::Scaled(16)));
        a.emit(A64Inst::ldst(LdStOp::LdrW, x9, Gpr::SP, AddrMode::Scaled(16)));
        // 5. `strb wzr, [sp, #8]; ldrb w0, [sp, #8]` -> `strb wzr; mov w0, wzr`.
        a.emit(A64Inst::ldst(LdStOp::Strb, Gpr::ZR, Gpr::SP, AddrMode::Scaled(8)));
        a.emit(A64Inst::ldst(LdStOp::Ldrb, x0, Gpr::SP, AddrMode::Scaled(8)));
        // 6. `strb w9, [sp, #9]; ldrb w0, [sp, #9]` -> `strb w9; and w0, w9, #0xff`.
        a.emit(A64Inst::ldst(LdStOp::Strb, x9, Gpr::SP, AddrMode::Scaled(9)));
        a.emit(A64Inst::ldst(LdStOp::Ldrb, x0, Gpr::SP, AddrMode::Scaled(9)));
        a.bind(l_done);
        a.emit(A64Inst::MovWide { op: crate::enc::MovWideOp::Movz, size: Size::X, rd: x10, imm16: 1, shift: 0 });
        a.emit(A64Inst::ret());

        a.peephole_misc_cleanup();
        let ws: Vec<u32> = a
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        // 3 + 3 + 4 + 2 + 2 + 2 + 2 = 18 (down from 21)
        assert_eq!(ws.len(), 18, "unexpected insn count: {ws:#x?}");
        assert_eq!(ws[1], encode(&A64Inst::add_imm(AddSubOp::Add, Size::X, x11, x11, 1)));
        assert_eq!(ws[2], encode(&A64Inst::BCond { cond: Cond::Ge, offset: 56 }));
        assert_eq!(ws[4], encode(&A64Inst::add_imm(AddSubOp::Add, Size::X, x11, x11, 2)));
        assert_eq!(ws[5], encode(&A64Inst::BCond { cond: Cond::Eq, offset: 44 }));
        assert_eq!(ws[11], encode(&A64Inst::mov(Size::W, x9, x9)));
        assert_eq!(ws[13], encode(&A64Inst::mov(Size::W, x0, Gpr::ZR)));
        assert_eq!(
            ws[15],
            encode(&A64Inst::logic_imm(LogicImmOp::And, Size::W, x0, x9, 0xff).unwrap())
        );
    }

    #[test]
    fn peephole_size_and_bool_cleanup_folds_sxt_loads_branches_bool_and_zext() {
        use crate::enc::inst::LogicImmOp;

        let mut a = Assembler::new();
        let l_neg = a.new_label();
        let (x0, x9, x10) = (Gpr::new(0), Gpr::new(9), Gpr::new(10));
        // 1. `ldrb w9, [x0, #4]; sxtb x9, w9` -> `ldrsb x9, [x0, #4]`.
        a.emit(A64Inst::ldst(LdStOp::Ldrb, x9, x0, AddrMode::Scaled(4)));
        a.emit(A64Inst::sext(Size::X, x9, x9, 8));
        // 2. `ldrh w9, [x0, #6]; sxth w10, w9` (w9 dead) -> `ldrsh w10, [x0, #6]`.
        a.emit(A64Inst::ldst(LdStOp::Ldrh, x9, x0, AddrMode::Scaled(6)));
        a.emit(A64Inst::sext(Size::W, x10, x9, 16));
        a.emit(A64Inst::MovWide { op: crate::enc::MovWideOp::Movz, size: Size::X, rd: x9, imm16: 0, shift: 0 });
        // 3. `sxtb x9, w0; cmp x9, #0; b.lt l_neg` (x9 dead) -> `tbnz w0, #7, l_neg`.
        a.emit(A64Inst::sext(Size::X, x9, x0, 8));
        a.emit(A64Inst::cmp_imm(Size::X, x9, 0));
        a.b_cond(Cond::Lt, l_neg);
        // 4. `sxth w9, w0; cmp w9, #0; b.ge l_neg` (w9 dead) -> `tbz w0, #15, l_neg`.
        a.emit(A64Inst::sext(Size::W, x9, x0, 16));
        a.emit(A64Inst::cmp_imm(Size::W, x9, 0));
        a.b_cond(Cond::Ge, l_neg);
        // 5. Redundant `and #1` after `movz #1` + unrelated insn, `cset`, and `and #1`.
        a.emit(A64Inst::MovWide { op: crate::enc::MovWideOp::Movz, size: Size::W, rd: x9, imm16: 1, shift: 0 });
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x10, x10, 1));
        a.emit(A64Inst::logic_imm(LogicImmOp::And, Size::W, x9, x9, 1).unwrap());
        a.emit(A64Inst::cmp_imm(Size::X, x0, 0));
        a.emit(A64Inst::cset(Size::W, x9, Cond::Eq));
        a.emit(A64Inst::logic_imm(LogicImmOp::And, Size::W, x9, x9, 1).unwrap());
        a.emit(A64Inst::logic_imm(LogicImmOp::And, Size::W, x9, x0, 1).unwrap());
        a.emit(A64Inst::logic_imm(LogicImmOp::And, Size::W, x9, x9, 1).unwrap());
        // 6. Multi-inst gap redundant `mov w9, w9` dropped; after 64-bit write kept.
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::W, x9, x0, 1));
        a.emit(A64Inst::ldst(LdStOp::StrX, x10, x0, AddrMode::Scaled(0)));
        a.emit(A64Inst::mov(Size::W, x9, x9));
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x9, x0, 1));
        a.emit(A64Inst::ldst(LdStOp::StrX, x10, x0, AddrMode::Scaled(8)));
        a.emit(A64Inst::mov(Size::W, x9, x9));
        a.bind(l_neg);
        a.emit(A64Inst::MovWide { op: crate::enc::MovWideOp::Movz, size: Size::X, rd: x9, imm16: 2, shift: 0 });
        a.emit(A64Inst::ret());

        a.peephole_size_and_bool_cleanup();
        let ws: Vec<u32> = a
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        // 1+1+1+1+1+5+5+2 = 17 insns (down from 27)
        assert_eq!(ws.len(), 17, "unexpected insn count: {ws:#x?}");
        assert_eq!(ws[0], encode(&A64Inst::ldst(LdStOp::LdrsbX, x9, x0, AddrMode::Scaled(4))));
        assert_eq!(ws[1], encode(&A64Inst::ldst(LdStOp::LdrshW, x10, x0, AddrMode::Scaled(6))));
        assert_eq!(ws[3], encode(&A64Inst::Tbz { nonzero: true, rt: x0, bit: 7, offset: 48 }));
        assert_eq!(ws[4], encode(&A64Inst::Tbz { nonzero: false, rt: x0, bit: 15, offset: 44 }));
        assert_eq!(ws[14], encode(&A64Inst::mov(Size::W, x9, x9)));
    }

    #[test]
    fn peephole_size_and_bool_cleanup_retargets_cset_and_propagates_csel() {
        use crate::enc::inst::LogicImmOp;

        let mut a = Assembler::new();
        let l_mid = a.new_label();
        let (x0, x9, x10, x11) = (Gpr::new(0), Gpr::new(9), Gpr::new(10), Gpr::new(11));
        // 1. `cset w9, eq; and w10, w9, #1` with `w9` dead -> `cset w10, eq`.
        a.emit(A64Inst::cset(Size::W, x9, Cond::Eq));
        a.emit(A64Inst::logic_imm(LogicImmOp::And, Size::W, x10, x9, 1).unwrap());
        a.emit(A64Inst::MovWide { op: crate::enc::MovWideOp::Movz, size: Size::W, rd: x9, imm16: 0, shift: 0 });
        // 2. `cset w9, ne; and w11, w9, #1` with `w9` live -> `cset w9, ne; mov w11, w9`.
        a.emit(A64Inst::cset(Size::W, x9, Cond::Ne));
        a.emit(A64Inst::logic_imm(LogicImmOp::And, Size::W, x11, x9, 1).unwrap());
        a.emit(A64Inst::add_reg(AddSubOp::Add, Size::W, x0, x0, x9));
        // 3. `csel w9, w10, w11, eq; and w9, w9, #1` (both bool) -> drop `and #1`.
        a.emit(A64Inst::CondSelect {
            op: crate::enc::CondSelOp::Csel,
            size: Size::W,
            rd: x9,
            rn: x10,
            rm: x11,
            cond: Cond::Eq,
        });
        a.emit(A64Inst::logic_imm(LogicImmOp::And, Size::W, x9, x9, 1).unwrap());
        // 4. Negative guard: never cross an `Item::Bind`.
        a.emit(A64Inst::cset(Size::W, x9, Cond::Gt));
        a.bind(l_mid);
        a.emit(A64Inst::logic_imm(LogicImmOp::And, Size::W, x10, x9, 1).unwrap());
        a.emit(A64Inst::ret());

        a.peephole_size_and_bool_cleanup();
        let ws: Vec<u32> = a
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        // 1 + 1 + 2 + 1 + 1 + 1 + 1 + 1 = 9 insns (down from 11)
        assert_eq!(ws.len(), 9, "unexpected insn count: {ws:#x?}");
        assert_eq!(ws[0], encode(&A64Inst::cset(Size::W, x10, Cond::Eq)));
        assert_eq!(ws[2], encode(&A64Inst::cset(Size::W, x9, Cond::Ne)));
        assert_eq!(ws[3], encode(&A64Inst::mov(Size::W, x11, x9)));
        assert_eq!(ws[7], encode(&A64Inst::logic_imm(LogicImmOp::And, Size::W, x10, x9, 1).unwrap()));
    }

    #[test]
    fn peephole_adrp_add_ldst_and_cse_enforces_alignment_and_cse() {
        let mut aligns = FxHashMap::default();
        aligns.insert(1u32, 8u32); // 8-byte aligned
        aligns.insert(2u32, 4u32); // 4-byte aligned (must NOT fuse 8B ldr)
        let (x0, x9, x10) = (Gpr::new(0), Gpr::new(9), Gpr::new(10));

        // 1. Aligned 8B symbol -> fused to `adrp x9; ldr x0, [x9, @PAGEOFF]`.
        let mut a = Assembler::new();
        a.sym_addr(x9, SymRef(1), 0, SymAccess::Direct);
        a.emit(A64Inst::ldst(LdStOp::LdrX, x0, x9, AddrMode::Scaled(0)));
        a.emit(A64Inst::ret());
        a.peephole_adrp_add_ldst_and_cse(&aligns);
        let out_a = a.finish().unwrap();
        assert_eq!(out_a.code.len(), 12);
        assert_eq!(out_a.relocs[1].kind, RelocKind::PageOff12LdSt8);

        // 2. Misaligned 4B symbol with 8B ldr -> MUST NOT fuse.
        let mut b = Assembler::new();
        b.sym_addr(x9, SymRef(2), 0, SymAccess::Direct);
        b.emit(A64Inst::ldst(LdStOp::LdrX, x0, x9, AddrMode::Scaled(0)));
        b.emit(A64Inst::ret());
        b.peephole_adrp_add_ldst_and_cse(&aligns);
        let out_b = b.finish().unwrap();
        assert_eq!(out_b.code.len(), 16, "misaligned 8B load must NOT fuse");
        assert_eq!(out_b.relocs[1].kind, RelocKind::PageOff12);

        // 3. Unknown/external symbol: 4B ldr MUST NOT fuse; 1B ldrb MUST fuse.
        let mut c = Assembler::new();
        c.sym_addr(x9, SymRef(99), 0, SymAccess::Direct);
        c.emit(A64Inst::ldst(LdStOp::LdrW, x0, x9, AddrMode::Scaled(0)));
        c.sym_addr(x9, SymRef(99), 0, SymAccess::Direct);
        c.emit(A64Inst::ldst(LdStOp::Ldrb, x0, x9, AddrMode::Scaled(0)));
        c.emit(A64Inst::ret());
        c.peephole_adrp_add_ldst_and_cse(&aligns);
        let out_c = c.finish().unwrap();
        assert_eq!(out_c.code.len(), 24, "extern 4B kept (3), extern 1B fused (2), ret (1)");
        assert_eq!(out_c.relocs[1].kind, RelocKind::PageOff12);
        assert_eq!(out_c.relocs[3].kind, RelocKind::PageOff12LdSt1);

        // 4. Intra-block CSE: repeated `adrp+add` -> `mov x10, x9`, same-reg dropped.
        let mut d = Assembler::new();
        d.sym_addr(x9, SymRef(1), 0, SymAccess::Direct);
        d.sym_addr(x10, SymRef(1), 0, SymAccess::Direct);
        d.sym_addr(x9, SymRef(1), 0, SymAccess::Direct);
        d.emit(A64Inst::ret());
        d.peephole_adrp_add_ldst_and_cse(&aligns);
        let out_d = d.finish().unwrap();
        assert_eq!(out_d.code.len(), 16, "adrp; add; mov x10, x9; ret");
        let w2 = u32::from_le_bytes(out_d.code[8..12].try_into().unwrap());
        assert_eq!(w2, encode(&A64Inst::mov(Size::X, x10, x9)));
    }

    #[test]
    fn peephole_zero_rewrite_and_extended_bool_cleanup() {
        use crate::enc::inst::{BitfieldOp, CondSelOp, LogicImmOp, PairMode, PairOp};

        let (x0, x9, x10, x11) = (Gpr::new(0), Gpr::new(9), Gpr::new(10), Gpr::new(11));

        // 1. `movz r, #0` rewritten to `zr` across `str`, `stur`, `stp`, `cmp` (-> `cbz`), `csel`.
        let mut a = Assembler::new();
        let l_eq = a.new_label();
        a.emit(A64Inst::MovWide { op: crate::enc::MovWideOp::Movz, size: Size::X, rd: x9, imm16: 0, shift: 0 });
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x11, x11, 1));
        a.emit(A64Inst::ldst(LdStOp::StrX, x9, Gpr::SP, AddrMode::Scaled(16)));
        a.emit(A64Inst::ldst(LdStOp::StrX, x9, Gpr::SP, AddrMode::Unscaled(-8)));
        a.emit(A64Inst::LoadStorePair { op: PairOp::StpX, rt: x9, rt2: x10, rn: Gpr::SP, mode: PairMode::Offset, offset: 32 });
        a.emit(A64Inst::CondSelect { op: CondSelOp::Csel, size: Size::X, rd: x10, rn: x0, rm: x9, cond: Cond::Eq });
        a.emit(A64Inst::MovWide { op: crate::enc::MovWideOp::Movz, size: Size::X, rd: x9, imm16: 0, shift: 0 });
        a.emit(A64Inst::cmp(Size::X, x0, x9));
        a.b_cond(Cond::Eq, l_eq);
        // Negative guard: `x9` used as base register `[x9, #0]` must NOT become `[xzr, #0]`.
        a.emit(A64Inst::MovWide { op: crate::enc::MovWideOp::Movz, size: Size::X, rd: x9, imm16: 0, shift: 0 });
        a.emit(A64Inst::ldst(LdStOp::StrX, x10, x9, AddrMode::Scaled(0)));
        a.bind(l_eq);
        a.emit(A64Inst::ret());
        a.peephole_misc_cleanup();
        let ws_a: Vec<u32> = a
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        // First `movz x9, #0` deleted; `str`, `stur`, `stp`, `csel` rewritten to `xzr`.
        assert_eq!(ws_a[1], encode(&A64Inst::ldst(LdStOp::StrX, Gpr::ZR, Gpr::SP, AddrMode::Scaled(16))));
        assert_eq!(ws_a[2], encode(&A64Inst::ldst(LdStOp::StrX, Gpr::ZR, Gpr::SP, AddrMode::Unscaled(-8))));
        assert_eq!(
            ws_a[3],
            encode(&A64Inst::LoadStorePair { op: PairOp::StpX, rt: Gpr::ZR, rt2: x10, rn: Gpr::SP, mode: PairMode::Offset, offset: 32 })
        );
        assert_eq!(
            ws_a[4],
            encode(&A64Inst::CondSelect { op: CondSelOp::Csel, size: Size::X, rd: x10, rn: x0, rm: Gpr::ZR, cond: Cond::Eq })
        );
        // `cmp x0, x9` -> `cmp x0, #0` -> `cbz x0, l_eq`!
        assert_eq!(ws_a[6], encode(&A64Inst::Cbz { nonzero: false, size: Size::X, rt: x0, offset: 12 }));
        // Negative guard preserved verbatim.
        assert_eq!(ws_a[8], encode(&A64Inst::ldst(LdStOp::StrX, x10, x9, AddrMode::Scaled(0))));

        // 2. Extended bool cleanup: `ubfx #1`, `rd != rn` `and #1 -> mov w`, `tst #1; b.cond -> cbz/cbnz`, `mov x, x`.
        let mut b = Assembler::new();
        let l_hit = b.new_label();
        // ubfx w9, w0, #5, #1; and w9, w9, #1 -> drop `and`
        b.emit(A64Inst::Bitfield { op: BitfieldOp::Ubfm, size: Size::W, rd: x9, rn: x0, immr: 5, imms: 5 });
        b.emit(A64Inst::logic_imm(LogicImmOp::And, Size::W, x9, x9, 1).unwrap());
        // and w10, w9, #1 (rd != rn) -> mov w10, w9
        b.emit(A64Inst::logic_imm(LogicImmOp::And, Size::W, x10, x9, 1).unwrap());
        // mov x10, x10 -> dropped
        b.emit(A64Inst::mov(Size::X, x10, x10));
        // tst w10, #1; b.ne l_hit -> cbnz w10, l_hit (flags killed by cmp below)
        b.emit(A64Inst::logic_imm(LogicImmOp::Ands, Size::W, Gpr::ZR, x10, 1).unwrap());
        b.b_cond(Cond::Ne, l_hit);
        // Negative guard: unknown `w0` `tst w0, #1; b.eq l_hit` must NOT become `cbz`.
        b.emit(A64Inst::cmp_imm(Size::X, x0, 0));
        b.emit(A64Inst::logic_imm(LogicImmOp::Ands, Size::W, Gpr::ZR, x0, 1).unwrap());
        b.b_cond(Cond::Eq, l_hit);
        b.bind(l_hit);
        b.emit(A64Inst::ret());
        b.peephole_size_and_bool_cleanup();
        let ws_b: Vec<u32> = b
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        // Kept: ubfx (0), mov w10, w9 (1), cbnz w10 (2), cmp (3), tst w0, #1 (4), b.eq (5), ret (6) = 7 insns.
        assert_eq!(ws_b.len(), 7, "unexpected insn count in extended bool cleanup: {ws_b:#x?}");
        assert_eq!(ws_b[1], encode(&A64Inst::mov(Size::W, x10, x9)));
        assert_eq!(ws_b[2], encode(&A64Inst::Cbz { nonzero: true, size: Size::W, rt: x10, offset: 16 }));
        assert_eq!(ws_b[4], encode(&A64Inst::logic_imm(LogicImmOp::Ands, Size::W, Gpr::ZR, x0, 1).unwrap()));
        assert_eq!(ws_b[5], encode(&A64Inst::BCond { cond: Cond::Eq, offset: 4 }));

        // 3. Negative guard: `movz x9, #0; cmp x9, x9` must NOT delete `movz x9, #0`.
        let mut a2 = Assembler::new();
        let movz_x9_0 = encode(&A64Inst::MovWide {
            op: crate::enc::MovWideOp::Movz,
            size: Size::X,
            rd: x9,
            imm16: 0,
            shift: 0,
        });
        let cmp_x9_x9 = encode(&A64Inst::cmp(Size::X, x9, x9));
        a2.emit(A64Inst::MovWide {
            op: crate::enc::MovWideOp::Movz,
            size: Size::X,
            rd: x9,
            imm16: 0,
            shift: 0,
        });
        a2.emit(A64Inst::cmp(Size::X, x9, x9));
        a2.emit(A64Inst::ret());
        a2.peephole_misc_cleanup();
        let ws_a2: Vec<u32> = a2
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(ws_a2.len(), 3, "movz x9, #0; cmp x9, x9 must not delete movz: {ws_a2:#x?}");
        assert_eq!(ws_a2[0], movz_x9_0);
        assert_eq!(ws_a2[1], cmp_x9_x9);

        // 4. Negative guard: `tst w9, #1; b.eq L` must NOT fold when `L:` reads NZCV via `csel`.
        let mut b2 = Assembler::new();
        let l_csel = b2.new_label();
        b2.emit(A64Inst::cset(Size::W, x9, Cond::Eq));
        b2.emit(A64Inst::logic_imm(LogicImmOp::Ands, Size::W, Gpr::ZR, x9, 1).unwrap());
        b2.b_cond(Cond::Eq, l_csel);
        b2.emit(A64Inst::cmp_imm(Size::X, x0, 0));
        b2.bind(l_csel);
        b2.emit(A64Inst::CondSelect {
            op: CondSelOp::Csel,
            size: Size::X,
            rd: x10,
            rn: x0,
            rm: x11,
            cond: Cond::Eq,
        });
        b2.emit(A64Inst::ret());
        b2.peephole_size_and_bool_cleanup();
        let ws_b2: Vec<u32> = b2
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(ws_b2.len(), 6, "tst #1; b.eq L must not fold when L reads NZCV via csel: {ws_b2:#x?}");
        assert_eq!(
            ws_b2[1],
            encode(&A64Inst::logic_imm(LogicImmOp::Ands, Size::W, Gpr::ZR, x9, 1).unwrap())
        );
        assert_eq!(ws_b2[2], encode(&A64Inst::BCond { cond: Cond::Eq, offset: 8 }));
    }

    #[test]
    fn peephole_elides_fmov_self_folds_and_tst_and_drops_dup_cmp() {
        use crate::enc::inst::{FpUnaryOp, LogicImmOp};
        use crate::enc::{FpSize, VReg};

        let (x0, x1, x9) = (Gpr::new(0), Gpr::new(1), Gpr::new(9));
        let (v0, v2, v3, v4) = (VReg::new(0), VReg::new(2), VReg::new(3), VReg::new(4));

        // 1. `fmov dN, dN` / `fmov sN, sN`: elide after scalar producer, preserve for param & high insert.
        let mut a = Assembler::new();
        a.emit(A64Inst::FpUnary { op: FpUnaryOp::Fmov, size: FpSize::D, rd: v0, rn: v0 }); // keep (param)
        a.emit(A64Inst::FmovFromGpr { size: FpSize::D, int_size: Size::X, rd: v2, rn: x0 });
        a.emit(A64Inst::FpUnary { op: FpUnaryOp::Fmov, size: FpSize::D, rd: v2, rn: v2 }); // drop
        a.emit(A64Inst::FmovFromGpr { size: FpSize::S, int_size: Size::W, rd: v3, rn: x0 });
        a.emit(A64Inst::FpUnary { op: FpUnaryOp::Fmov, size: FpSize::S, rd: v3, rn: v3 }); // drop
        a.emit(A64Inst::FmovFromGprHigh { rd: v4, rn: x0 });
        a.emit(A64Inst::FpUnary { op: FpUnaryOp::Fmov, size: FpSize::D, rd: v4, rn: v4 }); // keep
        a.emit(A64Inst::ret());
        a.peephole_size_and_bool_cleanup();
        let ws_a: Vec<u32> = a
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(ws_a.len(), 6, "expected 2 redundant fmov self-copies dropped: {ws_a:#x?}");
        assert_eq!(ws_a[0], encode(&A64Inst::FpUnary { op: FpUnaryOp::Fmov, size: FpSize::D, rd: v0, rn: v0 }));
        assert_eq!(ws_a[4], encode(&A64Inst::FpUnary { op: FpUnaryOp::Fmov, size: FpSize::D, rd: v4, rn: v4 }));

        // 2. `and w9, w0, #1; tst w9, #1`: `tst w0, #1` when dead, `ands w9, w0, #1` when live.
        let mut b = Assembler::new();
        b.emit(A64Inst::logic_imm(LogicImmOp::And, Size::W, x9, x0, 1).unwrap());
        b.emit(A64Inst::logic_imm(LogicImmOp::Ands, Size::W, Gpr::ZR, x9, 1).unwrap());
        b.emit(A64Inst::MovWide { op: crate::enc::MovWideOp::Movz, size: Size::W, rd: x9, imm16: 0, shift: 0 });
        b.emit(A64Inst::logic_imm(LogicImmOp::And, Size::W, x9, x0, 1).unwrap());
        b.emit(A64Inst::logic_imm(LogicImmOp::Ands, Size::W, Gpr::ZR, x9, 1).unwrap());
        b.emit(A64Inst::add_reg(AddSubOp::Add, Size::W, x1, x1, x9));
        b.emit(A64Inst::ret());
        b.peephole_size_and_bool_cleanup();
        let ws_b: Vec<u32> = b
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(ws_b.len(), 5, "expected both and+tst pairs folded: {ws_b:#x?}");
        assert_eq!(ws_b[0], encode(&A64Inst::logic_imm(LogicImmOp::Ands, Size::W, Gpr::ZR, x0, 1).unwrap()));
        assert_eq!(ws_b[2], encode(&A64Inst::logic_imm(LogicImmOp::Ands, Size::W, x9, x0, 1).unwrap()));

        // 3. Duplicate consecutive `cmp` across `b.cond`: drop second; keep across `Bind` or write.
        let mut c = Assembler::new();
        let l_out = c.new_label();
        let l_mid = c.new_label();
        c.emit(A64Inst::cmp(Size::X, x0, x1));
        c.b_cond(Cond::Lo, l_out);
        c.emit(A64Inst::cmp(Size::X, x0, x1)); // drop
        c.b_cond(Cond::Hi, l_out);
        c.bind(l_mid);
        c.emit(A64Inst::cmp(Size::X, x0, x1)); // keep (after Bind)
        c.b_cond(Cond::Eq, l_out);
        c.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, x0, x0, 1));
        c.emit(A64Inst::cmp(Size::X, x0, x1)); // keep (after write to x0)
        c.bind(l_out);
        c.emit(A64Inst::ret());
        c.peephole_size_and_bool_cleanup();
        let ws_c: Vec<u32> = c
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let cmp_w = encode(&A64Inst::cmp(Size::X, x0, x1));
        assert_eq!(ws_c.len(), 8, "expected exactly 1 duplicate cmp dropped: {ws_c:#x?}");
        assert_eq!(ws_c.iter().filter(|&&w| w == cmp_w).count(), 3);
    }

    #[test]
    fn peephole_branch_folding_elides_b_to_brk_after_noreturn_bl_and_keeps_trailing() {
        let mut noreturn = std::collections::HashSet::new();
        noreturn.insert(7u32);

        // 1. Mid-function `bl <noreturn>; b L_brk` deletes `b L_brk`; `bl <other>; b L_brk`
        //    rewrites to `brk #1`; trailing `L_brk: brk #1` stays.
        let mut a = Assembler::new();
        let l_brk = a.new_label();
        a.bl_sym(SymRef(7), 0);
        a.b(l_brk);
        a.bl_sym(SymRef(9), 0);
        a.b(l_brk);
        a.emit(A64Inst::Ret { rn: Gpr::LR });
        a.bind(l_brk);
        a.emit(A64Inst::Brk { imm: 1 });
        a.peephole_branch_folding_with_noreturn(false, true, Some(&noreturn));
        let ws_a: Vec<u32> = a
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let brk1 = encode(&A64Inst::Brk { imm: 1 });
        assert_eq!(ws_a.len(), 5, "expected mid-fn noreturn b L_brk deleted: {ws_a:#x?}");
        assert_eq!(ws_a.iter().filter(|&&w| w == brk1).count(), 2);
        assert_eq!(ws_a[2], brk1);
        assert_eq!(ws_a[4], brk1);

        // 2. When `allow_elide_noreturn_brk = false` (shrink-wrap), keep `brk #1`.
        let mut b = Assembler::new();
        let lb = b.new_label();
        b.bl_sym(SymRef(7), 0);
        b.b(lb);
        b.emit(A64Inst::Ret { rn: Gpr::LR });
        b.bind(lb);
        b.emit(A64Inst::Brk { imm: 1 });
        b.peephole_branch_folding_with_noreturn(false, false, Some(&noreturn));
        let ws_b: Vec<u32> = b
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(ws_b.len(), 4);
        assert_eq!(ws_b[1], brk1);
        assert_eq!(ws_b[3], brk1);

        // 3. When `bl <noreturn>; b L_brk` sits at the very end with nothing after it,
        //    keep the trailing `brk #1` so LR stays strictly `< code_end`.
        let mut c = Assembler::new();
        let lc = c.new_label();
        c.bind(lc);
        c.emit(A64Inst::Brk { imm: 1 });
        c.bl_sym(SymRef(7), 0);
        c.b(lc);
        c.peephole_branch_folding_with_noreturn(false, true, Some(&noreturn));
        let ws_c: Vec<u32> = c
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(ws_c.len(), 3, "trailing bl <noreturn>; b L_brk must keep brk #1: {ws_c:#x?}");
        assert_eq!(ws_c[2], brk1);
    }

    #[test]
    fn peephole_neon_popcnt_mask_eliminates_fmov_roundtrips() {
        use crate::enc::inst::{FpUnaryOp, LogicImmOp, VecBinOp, VecUnOp};
        use crate::enc::{FpSize, VReg};

        let (x9, x10) = (Gpr::new(9), Gpr::new(10));
        let (v0, v1, v2, v31) = (VReg::new(0), VReg::new(1), VReg::new(2), VReg::new(31));
        let fmov_x_d = |w: u32| (w & 0xFFFF_FC00) == 0x9E66_0000;
        let fmov_d_x = |w: u32| (w & 0xFFFF_FC00) == 0x9E67_0000;

        // 1. `du != ds`: 3 insns -> 2 insns (`movi v1.8b, #0x88; and v1.8b, v0.8b, v1.8b`).
        let mut a = Assembler::new();
        a.emit(A64Inst::FmovToGpr { size: FpSize::D, int_size: Size::X, rd: x9, rn: v0 });
        a.emit(A64Inst::logic_imm(LogicImmOp::And, Size::X, x9, x9, 0x8888_8888_8888_8888).unwrap());
        a.emit(A64Inst::FmovFromGpr { size: FpSize::D, int_size: Size::X, rd: v1, rn: x9 });
        a.emit(A64Inst::vec_un(VecUnOp::Cnt, VArr::B8, v2, v1));
        a.emit(A64Inst::ret());
        a.peephole_neon_popcnt_mask();
        let ws_a: Vec<u32> = a
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(ws_a.len(), 4, "expected 3->2 rewrite for du!=ds: {ws_a:#x?}");
        assert_eq!(ws_a[0], encode(&A64Inst::VecMovi { arr: VArr::B8, rd: v1, imm8: 0x88, shift: 0, invert: false }));
        assert_eq!(ws_a[1], encode(&A64Inst::vec(VecBinOp::And, VArr::B8, v1, v0, v1)));
        assert_eq!(ws_a[2], encode(&A64Inst::vec_un(VecUnOp::Cnt, VArr::B8, v2, v1)));
        assert!(!ws_a.iter().any(|&w| fmov_x_d(w) || fmov_d_x(w)));

        // 2. `du == ds && vc != ds`: uses `v_c` as mask temp.
        let mut b = Assembler::new();
        b.emit(A64Inst::FmovToGpr { size: FpSize::D, int_size: Size::X, rd: x9, rn: v0 });
        b.emit(A64Inst::logic_imm(LogicImmOp::And, Size::X, x10, x9, 0x8888_8888_8888_8888).unwrap());
        b.emit(A64Inst::FmovFromGpr { size: FpSize::D, int_size: Size::X, rd: v0, rn: x10 });
        b.emit(A64Inst::vec_un(VecUnOp::Cnt, VArr::B8, v2, v0));
        b.emit(A64Inst::ret());
        b.peephole_neon_popcnt_mask();
        let ws_b: Vec<u32> = b
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(ws_b.len(), 4, "expected 4->3 rewrite for du==ds, vc!=ds: {ws_b:#x?}");
        assert_eq!(ws_b[0], encode(&A64Inst::VecMovi { arr: VArr::B8, rd: v2, imm8: 0x88, shift: 0, invert: false }));
        assert_eq!(ws_b[1], encode(&A64Inst::vec(VecBinOp::And, VArr::B8, v0, v0, v2)));
        assert_eq!(ws_b[2], encode(&A64Inst::vec_un(VecUnOp::Cnt, VArr::B8, v2, v0)));

        // 3. `du == ds && vc == ds`: uses `v31` scratch when no PinnedWord touches reg 31.
        let mut c = Assembler::new();
        c.emit(A64Inst::FmovToGpr { size: FpSize::D, int_size: Size::X, rd: x9, rn: v0 });
        c.emit(A64Inst::logic_imm(LogicImmOp::And, Size::X, x9, x9, 0x8888_8888_8888_8888).unwrap());
        c.emit(A64Inst::FmovFromGpr { size: FpSize::D, int_size: Size::X, rd: v0, rn: x9 });
        c.emit(A64Inst::vec_un(VecUnOp::Cnt, VArr::B8, v0, v0));
        c.emit(A64Inst::ret());
        c.peephole_neon_popcnt_mask();
        let ws_c: Vec<u32> = c
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(ws_c.len(), 4);
        assert_eq!(ws_c[0], encode(&A64Inst::VecMovi { arr: VArr::B8, rd: v31, imm8: 0x88, shift: 0, invert: false }));
        assert_eq!(ws_c[1], encode(&A64Inst::vec(VecBinOp::And, VArr::B8, v0, v0, v31)));
        assert_eq!(ws_c[2], encode(&A64Inst::vec_un(VecUnOp::Cnt, VArr::B8, v0, v0)));

        // 4. Negative: live `x9` after `fmov d1, x9` must NOT rewrite.
        let mut d = Assembler::new();
        d.emit(A64Inst::FmovToGpr { size: FpSize::D, int_size: Size::X, rd: x9, rn: v0 });
        d.emit(A64Inst::logic_imm(LogicImmOp::And, Size::X, x9, x9, 0x8888_8888_8888_8888).unwrap());
        d.emit(A64Inst::FmovFromGpr { size: FpSize::D, int_size: Size::X, rd: v1, rn: x9 });
        d.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, Gpr::new(0), x9, 1));
        d.emit(A64Inst::ret());
        d.peephole_neon_popcnt_mask();
        let ws_d: Vec<u32> = d
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(ws_d.len(), 5, "live x9 must block neon_popcnt_mask rewrite");

        // 5. Unmasked `fmov x9, d0; fmov d1, x9` -> `fmov d1, d0`.
        let mut e = Assembler::new();
        e.emit(A64Inst::FmovToGpr { size: FpSize::D, int_size: Size::X, rd: x9, rn: v0 });
        e.emit(A64Inst::FmovFromGpr { size: FpSize::D, int_size: Size::X, rd: v1, rn: x9 });
        e.emit(A64Inst::ret());
        e.peephole_neon_popcnt_mask();
        let ws_e: Vec<u32> = e
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(ws_e.len(), 2);
        assert_eq!(ws_e[0], encode(&A64Inst::FpUnary { op: FpUnaryOp::Fmov, size: FpSize::D, rd: v1, rn: v0 }));
    }

    #[test]
    fn peephole_misc_and_size_new_rules_mov_imm12_and_ff_fmov_and_cset_page_reloc() {
        use crate::enc::inst::{BitfieldOp, FpUnaryOp, LogicImmOp, MovWideOp, PairMode, VecShiftOp};
        use crate::enc::{FpSize, VReg};

        let (x0, x1, x9, x10) = (Gpr::new(0), Gpr::new(1), Gpr::new(9), Gpr::new(10));
        let (v0, v1, v2) = (VReg::new(0), VReg::new(1), VReg::new(2));

        // 1. `movz x9, #0; mov x0, x9`, `movz x9, #17; add/sub/cmp/mov`, and `cset; cbz L`
        //    where `L:` begins with `adrp x0, sym; bl fn`.
        let mut a = Assembler::new();
        let l_panic = a.new_label();
        a.emit(A64Inst::MovWide { op: MovWideOp::Movz, size: Size::X, rd: x9, imm16: 0, shift: 0 });
        a.emit(A64Inst::mov(Size::X, x0, x9));
        a.emit(A64Inst::MovWide { op: MovWideOp::Movz, size: Size::W, rd: x9, imm16: 17, shift: 0 });
        a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, x1, x1, x9));
        a.emit(A64Inst::MovWide { op: MovWideOp::Movz, size: Size::X, rd: x9, imm16: 5, shift: 0 });
        a.emit(A64Inst::cmp(Size::X, x0, x9));
        a.emit(A64Inst::cset(Size::W, x9, Cond::Eq));
        a.cbz(Size::W, x9, l_panic);
        a.emit(A64Inst::MovWide { op: MovWideOp::Movz, size: Size::W, rd: x9, imm16: 1, shift: 0 });
        a.emit(A64Inst::ret());
        a.bind(l_panic);
        a.sym_addr(x0, SymRef(3), 0, SymAccess::Direct);
        a.bl_sym(SymRef(4), 0);
        a.peephole_misc_cleanup();
        let ws_a: Vec<u32> = a
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        // Dropped: movz x9,#0 (0), movz w9,#17 (2), movz x9,#5 (4), cset w9,eq (6) -> 9 insns left
        // (`sym_addr` emits both `adrp` and `add` at `l_panic`).
        assert_eq!(ws_a.len(), 9, "unexpected misc cleanup count: {ws_a:#x?}");
        assert_eq!(ws_a[0], encode(&A64Inst::mov(Size::X, x0, Gpr::ZR)));
        assert_eq!(ws_a[1], encode(&A64Inst::add_imm(AddSubOp::Add, Size::X, x1, x1, 17)));
        assert_eq!(ws_a[2], encode(&A64Inst::cmp_imm(Size::X, x0, 5)));
        assert_eq!(ws_a[3], encode(&A64Inst::BCond { cond: Cond::Ne, offset: 12 }));

        // 2. Negative: `movz x9, #5; sub x0, x9, x1` must NOT fold (sub not commutative!).
        let mut a2 = Assembler::new();
        a2.emit(A64Inst::MovWide { op: MovWideOp::Movz, size: Size::X, rd: x9, imm16: 5, shift: 0 });
        a2.emit(A64Inst::add_reg(AddSubOp::Sub, Size::X, x0, x9, x1));
        a2.emit(A64Inst::ret());
        a2.peephole_misc_cleanup();
        assert_eq!(a2.finish().unwrap().code.len(), 12);

        // 3. `and #0xff` elimination (`ldrb`, `movz #42`, `ubfx #4`), `movz` retargeting,
        //    and `fmov d, d` elision after `str q`, `ldp d`, and `shrn.8b`.
        let mut b = Assembler::new();
        b.emit(A64Inst::ldst(LdStOp::Ldrb, x9, x0, AddrMode::Scaled(0)));
        b.emit(A64Inst::logic_imm(LogicImmOp::And, Size::W, x9, x9, 0xff).unwrap()); // drop
        b.emit(A64Inst::MovWide { op: MovWideOp::Movz, size: Size::W, rd: x9, imm16: 42, shift: 0 });
        b.emit(A64Inst::logic_imm(LogicImmOp::And, Size::W, x10, x9, 0xff).unwrap()); // retarget movz -> w10
        b.emit(A64Inst::Bitfield { op: BitfieldOp::Ubfm, size: Size::W, rd: x9, rn: x0, immr: 4, imms: 7 });
        b.emit(A64Inst::logic_imm(LogicImmOp::And, Size::W, x9, x9, 0xff).unwrap()); // drop
        b.emit(A64Inst::LoadStorePairFp { load: true, size: FpMemSize::D, rt: v0, rt2: v1, rn: x0, mode: PairMode::Offset, offset: 0 });
        b.emit(A64Inst::LoadStoreFp { load: false, size: FpMemSize::Q, rt: v2, rn: x0, mode: AddrMode::Scaled(16) });
        b.emit(A64Inst::FpUnary { op: FpUnaryOp::Fmov, size: FpSize::D, rd: v0, rn: v0 }); // drop
        b.emit(A64Inst::VecShiftImm { op: VecShiftOp::Shrn, arr: VArr::B8, rd: v1, rn: v2, shift: 4 });
        b.emit(A64Inst::FpUnary { op: FpUnaryOp::Fmov, size: FpSize::D, rd: v1, rn: v1 }); // drop
        // Negative: `ldrb` does NOT guarantee `{0,1}` -> keep `and #1`.
        b.emit(A64Inst::ldst(LdStOp::Ldrb, x9, x0, AddrMode::Scaled(1)));
        b.emit(A64Inst::logic_imm(LogicImmOp::And, Size::W, x9, x9, 1).unwrap()); // keep
        b.emit(A64Inst::ret());
        b.peephole_size_and_bool_cleanup();
        let ws_b: Vec<u32> = b
            .finish()
            .unwrap()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        // Dropped 5 insns out of 14 -> 9 insns remain.
        assert_eq!(ws_b.len(), 9, "unexpected size/bool cleanup count: {ws_b:#x?}");
        assert_eq!(
            ws_b[1],
            encode(&A64Inst::MovWide { op: MovWideOp::Movz, size: Size::W, rd: x10, imm16: 42, shift: 0 })
        );
        assert_eq!(
            ws_b[7],
            encode(&A64Inst::logic_imm(LogicImmOp::And, Size::W, x9, x9, 1).unwrap())
        );
    }
}
