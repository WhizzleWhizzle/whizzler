//! 2-lane `F64` horizontal pair reduction SLP (`V128_F64`) and linear scaled-index
//! pointer decomposition for [`SlpVectorizePass`](super::SlpVectorizePass).
//!
//! Vectorizes bit-exact IEEE-754 2-lane `F64` pair `FAdd` roots such as 2D squared
//! distances `(a[j] - ax)^2 + (a[j+1] - ay)^2` and 2D dot products `a[j]*b[j] + a[j+1]*b[j+1]`
//! into contiguous `V128_F64` loads, packed vector arithmetic (`vsubpd`/`vmulpd`), and
//! order-preserving horizontal addition (`extract(0) + extract(1)`), hoisting loop-invariant
//! scalar pairs `(ax, ay)` into their common dominating block.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, ConstData, Function, Inst, InstFlags, InstId, Module, Opcode, TypeId, ValueFlags,
    ValueId,
};
use wz_target::{Arch, TargetSpec};

use crate::analysis::{AliasResult, DomTree, EffectKind, LoopForest, alias_with_module, classify_inst_effect};
use crate::passes::util::{
    batch_replace_uses, batch_unlink_insts_clean, const_int_of, for_each_inst_value_use,
    value_use_counts,
};
use crate::pipeline::FunctionAnalysisCache;

#[path = "slp_fp_phi_pair.rs"]
mod phi_pair;

/// Canonical pointer base key shared by [`super::slp_vec`] and this module.
///
/// Exact in modular 64-bit pointer arithmetic: `ptr_offset(base, (idx + c) << s)`
/// equals `ptr_offset(base, idx << s) + (c << s)` for every 64-bit `idx` and `c`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum BaseKey {
    Slot(u32),
    Ptr(ValueId),
    Indexed {
        base: ValueId,
        idx: ValueId,
        scale: i64,
    },
}

impl BaseKey {
    #[inline]
    pub(super) fn definitely_disjoint(self, other: Self) -> bool {
        matches!((self, other), (Self::Slot(a), Self::Slot(b)) if a != b)
    }

    #[inline]
    pub(super) fn root_ptr_val(self) -> Option<ValueId> {
        match self {
            Self::Ptr(p) | Self::Indexed { base: p, .. } => Some(p),
            Self::Slot(_) => None,
        }
    }
}

/// Returns `true` if `a` and `b` are provably non-aliasing bases (distinct stack slots,
/// or `AliasAnalysis::NoAlias` between distinct heap/cache/param/global base pointers).
pub(super) fn bases_disjoint(
    func: &Function,
    module: Option<&Module>,
    a: BaseKey,
    b: BaseKey,
) -> bool {
    if a.definitely_disjoint(b) {
        return true;
    }
    if let (Some(pa), Some(pb)) = (a.root_ptr_val(), b.root_ptr_val()) {
        return pa != pb
            && alias_with_module(func, module, &[], pa, 0, pb, 0) == AliasResult::NoAlias;
    }
    false
}

fn defining_inst(func: &Function, v: ValueId) -> Option<InstId> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let id = InstId::new(meta.def);
    if id.index() < func.insts.len() && func.inst_links[id.index()].block.is_valid() {
        Some(id)
    } else {
        None
    }
}

fn const_offset_i64(func: &Function, v: ValueId) -> Option<i64> {
    let (raw, _) = const_int_of(func, v)?;
    let ty = func.value_type(v)?;
    match ty {
        TypeId::I32 => Some(raw as u32 as i32 as i64),
        TypeId::I64 => Some(raw as u64 as i64),
        _ => None,
    }
}

/// Lower bound on the number of guaranteed trailing zero bits of an `i64` SSA value
/// (used strictly to prove disjoint-bit `Or(x, c) == Add(x, c)` in pointer decomposition).
fn known_trailing_zeros_i64(func: &Function, v: ValueId, depth: u8) -> u32 {
    if let Some(c) = const_offset_i64(func, v) {
        return if c == 0 { 64 } else { (c as u64).trailing_zeros() };
    }
    if depth >= 3 {
        return 0;
    }
    let Some(iid) = defining_inst(func, v) else {
        return 0;
    };
    let inst = func.insts[iid.index()];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Shl if ops.len() >= 2 => const_offset_i64(func, ValueId::new(ops[1]))
            .filter(|&sh| (1..64).contains(&sh))
            .map_or(0, |sh| sh as u32),
        Opcode::Mul if ops.len() >= 2 => const_offset_i64(func, ValueId::new(ops[1]))
            .or_else(|| const_offset_i64(func, ValueId::new(ops[0])))
            .map_or(0, |k| if k == 0 { 64 } else { (k as u64).trailing_zeros() }),
        Opcode::And if ops.len() >= 2 => const_offset_i64(func, ValueId::new(ops[1]))
            .or_else(|| const_offset_i64(func, ValueId::new(ops[0])))
            .map_or(0, |m| if m == 0 { 64 } else { (m as u64).trailing_zeros() }),
        Opcode::Add | Opcode::Sub if ops.len() >= 2 => {
            known_trailing_zeros_i64(func, ValueId::new(ops[0]), depth + 1)
                .min(known_trailing_zeros_i64(func, ValueId::new(ops[1]), depth + 1))
        }
        Opcode::Phi => {
            let inc = func.phi_incomings(&inst);
            if inc.is_empty() {
                return 0;
            }
            let mut min_tz = 64u32;
            for &(_, iv) in &inc {
                if iv == v {
                    continue;
                }
                if let Some(c) = const_offset_i64(func, iv) {
                    let tz = if c == 0 { 64 } else { (c as u64).trailing_zeros() };
                    min_tz = min_tz.min(tz);
                } else if let Some(siid) = defining_inst(func, iv) {
                    let sinst = func.insts[siid.index()];
                    let sops = func.inst_raw_operands(&sinst);
                    if matches!(sinst.op, Opcode::Add | Opcode::Sub) && sops.len() >= 2 {
                        let (sa, sb) = (ValueId::new(sops[0]), ValueId::new(sops[1]));
                        let step = if sa == v {
                            const_offset_i64(func, sb)
                        } else if sinst.op == Opcode::Add && sb == v {
                            const_offset_i64(func, sa)
                        } else {
                            None
                        };
                        if let Some(st) = step {
                            let tz = if st == 0 { 64 } else { (st as u64).trailing_zeros() };
                            min_tz = min_tz.min(tz);
                            continue;
                        }
                    }
                    return 0;
                } else {
                    return 0;
                }
            }
            if min_tz == 64 { 0 } else { min_tz }
        }
        _ => 0,
    }
}

/// Decomposes an `i64` byte-offset expression into `(Option<(idx, scale)>, const_off)`
/// using exact 64-bit ring distributivity (`(a ± c) * k == a * k ± c * k (mod 2^64)`).
fn decompose_linear_byte_off(
    func: &Function,
    v: ValueId,
    depth: u8,
) -> Option<(Option<(ValueId, i64)>, i64)> {
    if let Some(c) = const_offset_i64(func, v) {
        return Some((None, c));
    }
    if func.value_type(v) != Some(TypeId::I64) {
        return None;
    }
    if depth >= 4 {
        return Some((Some((v, 1)), 0));
    }
    let Some(iid) = defining_inst(func, v) else {
        return Some((Some((v, 1)), 0));
    };
    let inst = func.insts[iid.index()];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Add if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if let Some(c) = const_offset_i64(func, b) {
                let (lin, off0) = decompose_linear_byte_off(func, a, depth + 1)?;
                return Some((lin, off0.wrapping_add(c)));
            }
            if let Some(c) = const_offset_i64(func, a) {
                let (lin, off0) = decompose_linear_byte_off(func, b, depth + 1)?;
                return Some((lin, off0.wrapping_add(c)));
            }
        }
        Opcode::Or if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let (var, c) = if let Some(c) = const_offset_i64(func, b) {
                (a, c)
            } else if let Some(c) = const_offset_i64(func, a) {
                (b, c)
            } else {
                return Some((Some((v, 1)), 0));
            };
            let tz = known_trailing_zeros_i64(func, var, 0);
            if c >= 0 && tz > 0 && tz < 63 && (c as u64) < (1u64 << tz) {
                let (lin, off0) = decompose_linear_byte_off(func, var, depth + 1)?;
                return Some((lin, off0.wrapping_add(c)));
            }
        }
        Opcode::Sub if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if let Some(c) = const_offset_i64(func, b) {
                let (lin, off0) = decompose_linear_byte_off(func, a, depth + 1)?;
                return Some((lin, off0.wrapping_sub(c)));
            }
        }
        Opcode::Shl if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if let Some(sh) = const_offset_i64(func, b)
                && (0..=6).contains(&sh)
            {
                let m = 1i64 << sh;
                let (lin, off0) = decompose_linear_byte_off(func, a, depth + 1)?;
                let next_lin = match lin {
                    Some((idx, sc)) => Some((idx, sc.checked_mul(m)?)),
                    None => None,
                };
                return Some((next_lin, off0.wrapping_mul(m)));
            }
        }
        Opcode::Mul if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let (var, k) = if let Some(c) = const_offset_i64(func, b) {
                (a, c)
            } else if let Some(c) = const_offset_i64(func, a) {
                (b, c)
            } else {
                return Some((Some((v, 1)), 0));
            };
            if k != 0 && k.unsigned_abs() <= 64 {
                let (lin, off0) = decompose_linear_byte_off(func, var, depth + 1)?;
                let next_lin = match lin {
                    Some((idx, sc)) => Some((idx, sc.checked_mul(k)?)),
                    None => None,
                };
                return Some((next_lin, off0.wrapping_mul(k)));
            }
        }
        _ => {}
    }
    Some((Some((v, 1)), 0))
}

/// Decomposes a pointer value into `(BaseKey, byte_offset)`, recognizing both
/// constant `PtrOffset` chains and scaled linear index offsets `base + (idx ± c) * scale`.
pub(super) fn decompose_ptr(func: &Function, mut ptr: ValueId) -> (BaseKey, i64) {
    let mut off: i64 = 0;
    for _ in 0..4 {
        let Some(iid) = defining_inst(func, ptr) else {
            break;
        };
        let inst = func.insts[iid.index()];
        match inst.op {
            Opcode::AddrOfSlot => {
                let slot = func.inst_raw_operands(&inst)[0];
                return (BaseKey::Slot(slot), off);
            }
            Opcode::PtrOffset => {
                let ops = func.inst_raw_operands(&inst);
                if ops.len() < 2 {
                    break;
                }
                let base_v = ValueId::new(ops[0]);
                let idx_v = ValueId::new(ops[1]);
                if let Some(c) = const_offset_i64(func, idx_v) {
                    let Some(next_off) = off.checked_add(c) else {
                        break;
                    };
                    off = next_off;
                    ptr = base_v;
                } else if let Some((Some((lin_idx, scale)), lin_off)) =
                    decompose_linear_byte_off(func, idx_v, 0)
                    && let Some(total_off) = off.checked_add(lin_off)
                {
                    return (
                        BaseKey::Indexed {
                            base: base_v,
                            idx: lin_idx,
                            scale,
                        },
                        total_off,
                    );
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    (BaseKey::Ptr(ptr), off)
}

fn insert_inst_before_with_val(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    flags: InstFlags,
    ty: TypeId,
    ops: &[u32],
    aux: u16,
) -> ValueId {
    let (ops_start, ops_len) = func.push_operands(ops);
    let next_iid = func.insts.len() as u32;
    let vid = func.alloc_value(next_iid, ty, ValueFlags::NONE);
    let actual = func.insert_inst_before(
        before,
        Inst {
            op,
            flags,
            result: vid,
            ops_start,
            ops_len,
            aux,
        },
    );
    func.values[vid.index()].def = actual.raw();
    vid
}

fn insert_const_vec_before(
    func: &mut Function,
    before: InstId,
    vty: TypeId,
    bytes: [u8; 64],
    len: u8,
) -> ValueId {
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Vec { bytes, len });
    let next_iid = func.insts.len() as u32;
    let vid = func.alloc_value(next_iid, vty, ValueFlags::CONST);
    let actual = func.insert_inst_before(
        before,
        Inst {
            op: Opcode::ConstVec,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[vid.index()].def = actual.raw();
    vid
}

fn const_f64_bits(func: &Function, v: ValueId) -> Option<u64> {
    let iid = defining_inst(func, v)?;
    let inst = func.insts[iid.index()];
    match inst.op {
        Opcode::ConstZero => Some(0),
        Opcode::ConstFloat => match func.aux_consts.get(inst.ops_start as usize)? {
            ConstData::Float(raw) => Some(*raw as u64),
            _ => None,
        },
        _ => None,
    }
}

enum PairKind {
    AdjLoad {
        ptr_lo: ValueId,
        align: u32,
        load0_iid: InstId,
        load1_iid: InstId,
        load0_pos: usize,
        load1_pos: usize,
    },
    BinOp {
        op: Opcode,
        flags: InstFlags,
        iid0: InstId,
        iid1: InstId,
        lhs: usize,
        rhs: usize,
    },
    Splat(ValueId),
    Pack {
        v0: ValueId,
        v1: ValueId,
        hoist_pt: Option<InstId>,
    },
}

struct PairNode {
    v0: ValueId,
    v1: ValueId,
    kind: PairKind,
}

struct PairBuilder<'a> {
    func: &'a Function,
    dom: &'a DomTree,
    loops: &'a LoopForest,
    bb: BlockId,
    val_pos: &'a FxHashMap<ValueId, usize>,
    claimed: &'a [bool],
    nodes: Vec<PairNode>,
    memo: FxHashMap<(ValueId, ValueId), usize>,
    adj_loads: usize,
    binops: usize,
    in_block_packs: usize,
}

impl<'a> PairBuilder<'a> {
    fn hoist_pack_point(&self, a: ValueId, b: ValueId) -> Option<InstId> {
        let bb_depth = self.loops.loop_depth(self.bb);
        if const_f64_bits(self.func, a).is_some() && const_f64_bits(self.func, b).is_some() {
            return if bb_depth > 0 && self.bb != BlockId::new(0) && self.func.blocks[0].last_inst.is_valid() {
                Some(self.func.blocks[0].last_inst)
            } else {
                None
            };
        }
        let def_block_outside = |v: ValueId| -> Option<BlockId> {
            let meta = self.func.values.get(v.index())?;
            if meta.def == u32::MAX {
                return (self.bb != BlockId::new(0)).then_some(BlockId::new(0));
            }
            let iid = InstId::new(meta.def);
            let b = self.func.inst_links[iid.index()].block;
            if !b.is_valid() || b == self.bb || self.func.blocks[b.index()].last_inst == iid {
                return None;
            }
            Some(b)
        };
        let ba = def_block_outside(a)?;
        let bb_b = def_block_outside(b)?;
        let tb = if ba == bb_b || self.dom.dominates(ba, bb_b) {
            bb_b
        } else if self.dom.dominates(bb_b, ba) {
            ba
        } else {
            return None;
        };
        let tb_depth = self.loops.loop_depth(tb);
        // Only hoist into strictly shallower loops (never sink into a deeper loop, and
        // never hoist across a conditional guard at the same depth).
        let last = self.func.blocks[tb.index()].last_inst;
        if !last.is_valid() {
            return None;
        }
        (tb_depth < bb_depth
            || (tb_depth == 0
                && bb_depth == 0
                && self.func.insts[last.index()].op == Opcode::Jump))
            .then_some(last)
    }

    fn base_root_ptr(bk: BaseKey) -> Option<ValueId> {
        match bk {
            BaseKey::Ptr(p) | BaseKey::Indexed { base: p, .. } => Some(p),
            BaseKey::Slot(_) => None,
        }
    }

    /// Guard against x86-64 Store-to-Load Forwarding (STLF) stalls (~15 cycles): if the
    /// enclosing loop performs unpaired scalar 8-byte stores to the same underlying base
    /// pointer (which store-SLP cannot widen to 16-byte vector stores), skip widening two
    /// 8-byte loads into a 16-byte `V128_F64` load.
    fn loop_has_unpaired_8b_store_to(&self, bk: BaseKey) -> bool {
        let Some(root) = Self::base_root_ptr(bk) else {
            return false;
        };
        let Some(lid) = self.loops.loop_of(self.bb) else {
            return false;
        };
        for &lb in &self.loops.get(lid).blocks {
            let mut stores: Vec<(BaseKey, i64)> = Vec::new();
            for iid in self.func.block_insts(lb) {
                let inst = self.func.insts[iid.index()];
                if inst.op != Opcode::Store || inst.flags.contains(InstFlags::VOLATILE) {
                    continue;
                }
                let ops = self.func.inst_raw_operands(&inst);
                if ops.len() < 2 {
                    continue;
                }
                let val_ty = self.func.value_type(ValueId::new(ops[1]));
                if !matches!(val_ty, Some(TypeId::F64 | TypeId::I64)) {
                    continue;
                }
                let (sb, soff) = decompose_ptr(self.func, ValueId::new(ops[0]));
                if Self::base_root_ptr(sb) == Some(root) {
                    stores.push((sb, soff));
                }
            }
            for &(sb, soff) in &stores {
                let has_partner = stores.iter().any(|&(ob, ooff)| {
                    ob == sb && (ooff == soff.wrapping_add(8) || ooff == soff.wrapping_sub(8))
                });
                if !has_partner {
                    return true;
                }
            }
        }
        false
    }

    fn build(&mut self, a: ValueId, b: ValueId, depth: u8) -> usize {
        if let Some(&idx) = self.memo.get(&(a, b)) {
            return idx;
        }
        if a == b {
            let idx = self.nodes.len();
            self.nodes.push(PairNode {
                v0: a,
                v1: b,
                kind: PairKind::Splat(a),
            });
            self.memo.insert((a, b), idx);
            return idx;
        }
        if depth < 4
            && let (Some(&p0), Some(&p1)) = (self.val_pos.get(&a), self.val_pos.get(&b))
            && !self.claimed[p0]
            && !self.claimed[p1]
            && let (Some(i0), Some(i1)) = (defining_inst(self.func, a), defining_inst(self.func, b))
        {
            let inst0 = self.func.insts[i0.index()];
            let inst1 = self.func.insts[i1.index()];
            if inst0.op == Opcode::Load
                && inst1.op == Opcode::Load
                && !inst0.flags.contains(InstFlags::VOLATILE)
                && !inst1.flags.contains(InstFlags::VOLATILE)
                && self.func.value_type(a) == Some(TypeId::F64)
                && self.func.value_type(b) == Some(TypeId::F64)
            {
                let ops0 = self.func.inst_raw_operands(&inst0);
                let ops1 = self.func.inst_raw_operands(&inst1);
                if !ops0.is_empty() && !ops1.is_empty() {
                    let ptr0 = ValueId::new(ops0[0]);
                    let ptr1 = ValueId::new(ops1[0]);
                    let (bk0, off0) = decompose_ptr(self.func, ptr0);
                    let (bk1, off1) = decompose_ptr(self.func, ptr1);
                    if bk0 == bk1
                        && off1 == off0.wrapping_add(8)
                        && !self.loop_has_unpaired_8b_store_to(bk0)
                    {
                        let align0 = ops0.get(1).copied().unwrap_or(1).max(1);
                        let idx = self.nodes.len();
                        self.nodes.push(PairNode {
                            v0: a,
                            v1: b,
                            kind: PairKind::AdjLoad {
                                ptr_lo: ptr0,
                                align: align0,
                                load0_iid: i0,
                                load1_iid: i1,
                                load0_pos: p0,
                                load1_pos: p1,
                            },
                        });
                        self.adj_loads += 1;
                        self.memo.insert((a, b), idx);
                        return idx;
                    }
                }
            }
            if inst0.op == inst1.op
                && inst0.flags == inst1.flags
                && matches!(
                    inst0.op,
                    Opcode::FAdd
                        | Opcode::FSub
                        | Opcode::FMul
                        | Opcode::FDiv
                        | Opcode::FMin
                        | Opcode::FMax
                )
            {
                let ops0 = self.func.inst_raw_operands(&inst0);
                let ops1 = self.func.inst_raw_operands(&inst1);
                if ops0.len() >= 2 && ops1.len() >= 2 {
                    let lhs = self.build(ValueId::new(ops0[0]), ValueId::new(ops1[0]), depth + 1);
                    let rhs = self.build(ValueId::new(ops0[1]), ValueId::new(ops1[1]), depth + 1);
                    let idx = self.nodes.len();
                    self.nodes.push(PairNode {
                        v0: a,
                        v1: b,
                        kind: PairKind::BinOp {
                            op: inst0.op,
                            flags: inst0.flags,
                            iid0: i0,
                            iid1: i1,
                            lhs,
                            rhs,
                        },
                    });
                    self.binops += 1;
                    self.memo.insert((a, b), idx);
                    return idx;
                }
            }
        }
        let hoist_pt = self.hoist_pack_point(a, b);
        if hoist_pt.is_none() {
            self.in_block_packs += 1;
        }
        let idx = self.nodes.len();
        self.nodes.push(PairNode {
            v0: a,
            v1: b,
            kind: PairKind::Pack {
                v0: a,
                v1: b,
                hoist_pt,
            },
        });
        self.memo.insert((a, b), idx);
        idx
    }
}

fn emit_pack_or_splat_v128_f64(
    func: &mut Function,
    loops: &LoopForest,
    bb: BlockId,
    anchor: InstId,
    v0: ValueId,
    v1: ValueId,
    hoist_pt: Option<InstId>,
) -> ValueId {
    if let (Some(b0), Some(b1)) = (const_f64_bits(func, v0), const_f64_bits(func, v1)) {
        let mut bytes = [0u8; 64];
        bytes[0..8].copy_from_slice(&b0.to_le_bytes());
        bytes[8..16].copy_from_slice(&b1.to_le_bytes());
        let pt = hoist_pt.unwrap_or(anchor);
        return insert_const_vec_before(func, pt, TypeId::V128_F64, bytes, 16);
    }
    if v0 == v1 {
        let mut pt = anchor;
        let bb_depth = loops.loop_depth(bb);
        if let Some(meta) = func.values.get(v0.index()) {
            if meta.def == u32::MAX {
                if bb_depth > 0 && bb != BlockId::new(0) && func.blocks[0].last_inst.is_valid() {
                    pt = func.blocks[0].last_inst;
                }
            } else {
                let def_iid = InstId::new(meta.def);
                let def_bb = func.inst_links[def_iid.index()].block;
                if def_bb.is_valid() && def_bb != bb && loops.loop_depth(def_bb) < bb_depth {
                    let def_last = func.blocks[def_bb.index()].last_inst;
                    if def_last.is_valid() && def_iid != def_last {
                        pt = def_last;
                    }
                }
            }
        }
        return insert_inst_before_with_val(
            func,
            pt,
            Opcode::VecSplat,
            InstFlags::NONE,
            TypeId::V128_F64,
            &[v0.raw()],
            0,
        );
    }
    let pt = hoist_pt.unwrap_or(anchor);
    let splat = insert_inst_before_with_val(
        func,
        pt,
        Opcode::VecSplat,
        InstFlags::NONE,
        TypeId::V128_F64,
        &[v0.raw()],
        0,
    );
    insert_inst_before_with_val(
        func,
        pt,
        Opcode::VecInsertLane,
        InstFlags::NONE,
        TypeId::V128_F64,
        &[splat.raw(), v1.raw()],
        1,
    )
}

/// Vectorizes profitable 2-lane `F64` horizontal `FAdd` pair reductions across all
/// non-cold blocks of `func`.
pub(super) fn vectorize_fp_pair_reductions(
    func: &mut Function,
    analyses: &mut FunctionAnalysisCache,
    target: TargetSpec,
) -> bool {
    if !matches!(target.arch, Arch::X86_64 | Arch::AArch64) {
        return false;
    }

    let mut changed = false;
    let mut use_counts_cache: Option<Vec<u32>> = None;
    let mut dom_cache: Option<DomTree> = None;
    let mut loops_cache: Option<LoopForest> = None;

    for bi in 0..func.blocks.len() {
        if func.blocks[bi].cold {
            continue;
        }
        let bb = BlockId::from_usize(bi);
        let mut f64_loads = 0usize;
        let mut f64_fadds = 0usize;
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() || func.value_type(inst.result) != Some(TypeId::F64) {
                continue;
            }
            match inst.op {
                Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) => f64_loads += 1,
                Opcode::FAdd => f64_fadds += 1,
                _ => {}
            }
        }
        if f64_loads < 2 || f64_fadds == 0 {
            continue;
        }

        let bb_insts: Vec<InstId> = func.block_insts(bb).collect();
        let mut val_pos: FxHashMap<ValueId, usize> = FxHashMap::default();
        let mut has_mem_write: Vec<bool> = Vec::with_capacity(bb_insts.len());
        for (pos, &iid) in bb_insts.iter().enumerate() {
            let inst = func.insts[iid.index()];
            if inst.result.is_valid() {
                val_pos.insert(inst.result, pos);
            }
            let eff = classify_inst_effect(func, &inst, None);
            has_mem_write.push(!matches!(eff, EffectKind::Pure | EffectKind::ReadOnly));
        }

        let mut claimed = vec![false; bb_insts.len()];
        let mut repl_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        let mut dead: Vec<InstId> = Vec::new();
        let mut bb_changed = false;

        for (root_pos, &root_iid) in bb_insts.iter().enumerate() {
            if claimed[root_pos] {
                continue;
            }
            let root = func.insts[root_iid.index()];
            if root.op != Opcode::FAdd
                || !root.result.is_valid()
                || func.value_type(root.result) != Some(TypeId::F64)
            {
                continue;
            }
            let rops = func.inst_raw_operands(&root);
            if rops.len() < 2 {
                continue;
            }
            let (lhs_v, rhs_v) = (ValueId::new(rops[0]), ValueId::new(rops[1]));
            if lhs_v == rhs_v {
                continue;
            }

            let dom = dom_cache.get_or_insert_with(|| analyses.dom_tree(func).clone());
            let loops = loops_cache.get_or_insert_with(|| analyses.loop_forest(func).clone());
            let mut bld = PairBuilder {
                func,
                dom,
                loops,
                bb,
                val_pos: &val_pos,
                claimed: &claimed,
                nodes: Vec::new(),
                memo: FxHashMap::default(),
                adj_loads: 0,
                binops: 0,
                in_block_packs: 0,
            };
            let top = bld.build(lhs_v, rhs_v, 0);
            if bld.adj_loads == 0 || bld.binops == 0 {
                continue;
            }
            if bld.binops == 1 && bld.adj_loads == 1 && bld.in_block_packs > 0 {
                continue;
            }

            // Collect every replaced scalar instruction in the tree and check memory/SSA safety.
            let mut tree_iids: FxHashSet<InstId> = FxHashSet::default();
            let mut tree_vals: FxHashSet<ValueId> = FxHashSet::default();
            let mut min_load_pos = usize::MAX;
            tree_iids.insert(root_iid);
            for node in &bld.nodes {
                match node.kind {
                    PairKind::AdjLoad {
                        load0_iid,
                        load1_iid,
                        load0_pos,
                        load1_pos,
                        ..
                    } => {
                        tree_iids.insert(load0_iid);
                        tree_iids.insert(load1_iid);
                        tree_vals.insert(node.v0);
                        tree_vals.insert(node.v1);
                        min_load_pos = min_load_pos.min(load0_pos).min(load1_pos);
                    }
                    PairKind::BinOp { iid0, iid1, .. } => {
                        tree_iids.insert(iid0);
                        tree_iids.insert(iid1);
                        tree_vals.insert(node.v0);
                        tree_vals.insert(node.v1);
                    }
                    PairKind::Splat(_) | PairKind::Pack { .. } => {}
                }
            }
            // A lane packed from a scalar needs that scalar, so the tree must not replace it.
            let packs_replaced_value = bld.nodes.iter().any(|node| {
                matches!(node.kind, PairKind::Splat(_) | PairKind::Pack { .. })
                    && (tree_vals.contains(&node.v0) || tree_vals.contains(&node.v1))
            });
            if packs_replaced_value {
                continue;
            }
            if min_load_pos < root_pos
                && has_mem_write[min_load_pos..root_pos].iter().any(|&w| w)
            {
                continue;
            }

            // Ensure no same-block instruction outside the tree uses any replaced tree value at/before `root_pos`.
            let mut in_tree_uses: FxHashMap<ValueId, u32> = FxHashMap::default();
            let mut dom_ok = true;
            for &iid in bb_insts.iter().take(root_pos + 1) {
                let in_tree = tree_iids.contains(&iid);
                let inst = func.insts[iid.index()];
                for_each_inst_value_use(func, &inst, |u| {
                    if tree_vals.contains(&u) {
                        if in_tree {
                            *in_tree_uses.entry(u).or_insert(0) += 1;
                        } else {
                            dom_ok = false;
                        }
                    }
                });
                if !dom_ok {
                    break;
                }
            }
            if !dom_ok {
                continue;
            }

            let uc = use_counts_cache.get_or_insert_with(|| value_use_counts(func));

            // Mark all replaced instructions as claimed so subsequent roots in `bb` never collide.
            let nodes = bld.nodes;
            claimed[root_pos] = true;
            for node in &nodes {
                match node.kind {
                    PairKind::AdjLoad {
                        load0_pos,
                        load1_pos,
                        ..
                    } => {
                        claimed[load0_pos] = true;
                        claimed[load1_pos] = true;
                    }
                    PairKind::BinOp { .. } => {
                        if let Some(&p) = val_pos.get(&node.v0) {
                            claimed[p] = true;
                        }
                        if let Some(&p) = val_pos.get(&node.v1) {
                            claimed[p] = true;
                        }
                    }
                    PairKind::Splat(_) | PairKind::Pack { .. } => {}
                }
            }

            let mut vec_vals: Vec<ValueId> = vec![ValueId::INVALID; nodes.len()];
            for (ni, node) in nodes.iter().enumerate() {
                let vv = match node.kind {
                    PairKind::AdjLoad {
                        ptr_lo,
                        align,
                        load0_iid,
                        load1_iid,
                        ..
                    } => {
                        dead.push(load0_iid);
                        dead.push(load1_iid);
                        insert_inst_before_with_val(
                            func,
                            root_iid,
                            Opcode::Load,
                            InstFlags::NONE,
                            TypeId::V128_F64,
                            &[ptr_lo.raw(), align],
                            0,
                        )
                    }
                    PairKind::BinOp {
                        op,
                        flags,
                        iid0,
                        iid1,
                        lhs,
                        rhs,
                    } => {
                        dead.push(iid0);
                        dead.push(iid1);
                        insert_inst_before_with_val(
                            func,
                            root_iid,
                            op,
                            flags,
                            TypeId::V128_F64,
                            &[vec_vals[lhs].raw(), vec_vals[rhs].raw()],
                            0,
                        )
                    }
                    PairKind::Splat(v) => {
                        emit_pack_or_splat_v128_f64(func, loops, bb, root_iid, v, v, None)
                    }
                    PairKind::Pack { v0, v1, hoist_pt } => {
                        emit_pack_or_splat_v128_f64(func, loops, bb, root_iid, v0, v1, hoist_pt)
                    }
                };
                vec_vals[ni] = vv;
                if matches!(node.kind, PairKind::AdjLoad { .. } | PairKind::BinOp { .. }) {
                    // Emit lane 1 before lane 0 so lane 0's coalescible Copy sees the last use
                    // of `vv` when only lanes 0/1 consume it, and sink single-block external uses
                    // (e.g. cold `if r < R` hit body) out of `bb`.
                    let bb_depth = loops.loop_depth(bb);
                    for (lane_idx, sv) in [(1u16, node.v1), (0u16, node.v0)] {
                        let total = uc.get(sv.index()).copied().unwrap_or(0);
                        let internal = in_tree_uses.get(&sv).copied().unwrap_or(0);
                        if total > internal {
                            let mut sink_pt = root_iid;
                            let mut single_ext_bb: Option<BlockId> = None;
                            let mut can_sink = true;
                            for ubi in 0..func.blocks.len() {
                                let ubb = BlockId::from_usize(ubi);
                                for uiid in func.block_insts(ubb) {
                                    if tree_iids.contains(&uiid) {
                                        continue;
                                    }
                                    let uinst = func.insts[uiid.index()];
                                    let mut uses_sv = false;
                                    for_each_inst_value_use(func, &uinst, |u| {
                                        if u == sv {
                                            uses_sv = true;
                                        }
                                    });
                                    if !uses_sv {
                                        continue;
                                    }
                                    if ubb == bb
                                        || uinst.op == Opcode::Phi
                                        || loops.loop_depth(ubb) > bb_depth
                                    {
                                        can_sink = false;
                                        break;
                                    }
                                    match single_ext_bb {
                                        None => single_ext_bb = Some(ubb),
                                        Some(prev) if prev == ubb => {}
                                        Some(_) => {
                                            can_sink = false;
                                            break;
                                        }
                                    }
                                }
                                if !can_sink {
                                    break;
                                }
                            }
                            if can_sink
                                && let Some(ext_bb) = single_ext_bb
                                && let Some(first_non_phi) = func
                                    .block_insts(ext_bb)
                                    .find(|&id| func.insts[id.index()].op != Opcode::Phi)
                            {
                                sink_pt = first_non_phi;
                            }
                            let ext = insert_inst_before_with_val(
                                func,
                                sink_pt,
                                Opcode::VecExtractLane,
                                InstFlags::NONE,
                                TypeId::F64,
                                &[vv.raw()],
                                lane_idx,
                            );
                            repl_map.insert(sv, ext);
                        }
                    }
                }
            }

            // Emit lane 1 before lane 0 so lane 0 (`Copy`) is the final use of `top_v` and
            // coalesces to zero instructions while preserving exact IEEE-754 `lane0 + lane1` order.
            let top_v = vec_vals[top];
            let l1 = insert_inst_before_with_val(
                func,
                root_iid,
                Opcode::VecExtractLane,
                InstFlags::NONE,
                TypeId::F64,
                &[top_v.raw()],
                1,
            );
            let l0 = insert_inst_before_with_val(
                func,
                root_iid,
                Opcode::VecExtractLane,
                InstFlags::NONE,
                TypeId::F64,
                &[top_v.raw()],
                0,
            );
            let sum = insert_inst_before_with_val(
                func,
                root_iid,
                Opcode::FAdd,
                root.flags,
                TypeId::F64,
                &[l0.raw(), l1.raw()],
                0,
            );
            repl_map.insert(root.result, sum);
            dead.push(root_iid);
            bb_changed = true;
        }

        if bb_changed {
            batch_replace_uses(func, &repl_map);
            batch_unlink_insts_clean(func, &dead);
            use_counts_cache = None;
            changed = true;
        }
    }

    if phi_pair::vectorize_fp_phi_pairs(func, analyses, target) {
        changed = true;
    }

    changed
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, InstFlags, ModuleBuilder, Opcode, OptLevel, TypeId, verify_module};
    use wz_target::TargetSpec;

    use crate::passes::SlpVectorizePass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn vectorizes_2d_distance_f64_pair_and_hoists_invariant_pair() {
        let mut target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        target.features = wz_target::CpuFeatures::X86_64(wz_target::X86_64Features::x86_64_v3());
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "dist2d",
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![TypeId::F64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let (base, i, j) = (b.param(0), b.param(1), b.param(2));
            let b0 = b.create_block();
            let b1 = b.create_block();
            b.switch_to_block(b0);
            let c1 = b.const_int(TypeId::I64, 1);
            let c3 = b.const_int(TypeId::I64, 3);
            let i_shl = b.binop(Opcode::Shl, InstFlags::NONE, i, c3);
            let pi0 = b.ptr_offset(base, i_shl);
            let i_p1 = b.add(i, c1);
            let i_p1_shl = b.binop(Opcode::Shl, InstFlags::NONE, i_p1, c3);
            let pi1 = b.ptr_offset(base, i_p1_shl);
            let ax = b.load(pi0, TypeId::F64, 8);
            let ay = b.load(pi1, TypeId::F64, 8);
            b.jump(b1);

            b.switch_to_block(b1);
            let j_shl = b.binop(Opcode::Shl, InstFlags::NONE, j, c3);
            let pj0 = b.ptr_offset(base, j_shl);
            let j_p1 = b.add(j, c1);
            let j_p1_shl = b.binop(Opcode::Shl, InstFlags::NONE, j_p1, c3);
            let pj1 = b.ptr_offset(base, j_p1_shl);
            let bx = b.load(pj0, TypeId::F64, 8);
            let by = b.load(pj1, TypeId::F64, 8);
            let dx = b.binop(Opcode::FSub, InstFlags::NONE, bx, ax);
            let dy = b.binop(Opcode::FSub, InstFlags::NONE, by, ay);
            let dx2 = b.binop(Opcode::FMul, InstFlags::NONE, dx, dx);
            let dy2 = b.binop(Opcode::FMul, InstFlags::NONE, dy, dy);
            let r = b.binop(Opcode::FAdd, InstFlags::NONE, dx2, dy2);
            b.ret(&[r]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SlpVectorizePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        let b1 = wz_ir::BlockId::new(1);
        assert!(
            f.block_insts(b1).any(|id| {
                let inst = f.insts[id.index()];
                inst.op == Opcode::Load && f.value_type(inst.result) == Some(TypeId::V128_F64)
            }),
            "expected V128_F64 contiguous load in inner block"
        );
        assert!(
            f.block_insts(b1).any(|id| {
                let inst = f.insts[id.index()];
                inst.op == Opcode::FMul && f.value_type(inst.result) == Some(TypeId::V128_F64)
            }),
            "expected V128_F64 vector squaring"
        );
        assert!(
            f.block_insts(wz_ir::BlockId::new(0))
                .any(|id| f.insts[id.index()].op == Opcode::VecInsertLane),
            "expected loop-invariant (ax, ay) pack hoisted into bb0"
        );
    }

    #[test]
    fn vectorizes_dual_disjoint_array_hoisted_load_slp_v256() {
        // Models `matrix_factor`: interleaved 4-lane updates of two disjoint `f64` arrays `u` & `v`
        // where `v`'s update reads the pre-store values of `u[0..4]` (requiring load hoisting + reuse).
        let mut target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        target.features = wz_target::CpuFeatures::X86_64(wz_target::X86_64Features::x86_64_v3());
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "mf_update",
            vec![TypeId::F64],
            vec![TypeId::F64],
            CallingConv::C,
        );
        {
            let mut b = mb.build_function(fid);
            let err = b.param(0);
            let entry = b.create_block();
            let body = b.create_block();
            b.switch_to_block(entry);
            let su = b.create_slot(32, 8);
            let sv = b.create_slot(32, 8);
            let pu = b.addr_of_slot(su);
            let pv = b.addr_of_slot(sv);
            let step = b.const_f64(0.018);
            let reg = b.const_f64(0.01);
            for k in 0..4u128 {
                let off = b.const_int(TypeId::I64, k * 8);
                let u_ptr = b.ptr_offset(pu, off);
                let v_ptr = b.ptr_offset(pv, off);
                let u0 = b.const_f64(1.0 + k as f64 * 0.25);
                let v0 = b.const_f64(0.5 - k as f64 * 0.1);
                b.store(u_ptr, u0, 8);
                b.store(v_ptr, v0, 8);
            }
            b.jump(body);
            b.switch_to_block(body);
            let mut u_ptrs = Vec::new();
            let mut v_ptrs = Vec::new();
            for k in 0..4u128 {
                let off = b.const_int(TypeId::I64, k * 8);
                let up = b.ptr_offset(pu, off);
                let vp = b.ptr_offset(pv, off);
                u_ptrs.push(up);
                v_ptrs.push(vp);
                let x = b.load(up, TypeId::F64, 8);
                let y = b.load(vp, TypeId::F64, 8);
                let ey = b.binop(Opcode::FMul, InstFlags::NONE, err, y);
                let rx = b.binop(Opcode::FMul, InstFlags::NONE, reg, x);
                let du = b.binop(Opcode::FSub, InstFlags::NONE, ey, rx);
                let sdu = b.binop(Opcode::FMul, InstFlags::NONE, step, du);
                let nu = b.binop(Opcode::FAdd, InstFlags::NONE, x, sdu);
                b.store(up, nu, 8);

                let ex = b.binop(Opcode::FMul, InstFlags::NONE, err, x);
                let ry = b.binop(Opcode::FMul, InstFlags::NONE, reg, y);
                let dv = b.binop(Opcode::FSub, InstFlags::NONE, ex, ry);
                let sdv = b.binop(Opcode::FMul, InstFlags::NONE, step, dv);
                let nv = b.binop(Opcode::FAdd, InstFlags::NONE, y, sdv);
                b.store(vp, nv, 8);
            }
            let mut sum = b.const_f64(0.0);
            for k in 0..4 {
                let lu = b.load(u_ptrs[k], TypeId::F64, 8);
                let lv = b.load(v_ptrs[k], TypeId::F64, 8);
                let s1 = b.binop(Opcode::FAdd, InstFlags::NONE, sum, lu);
                sum = b.binop(Opcode::FAdd, InstFlags::NONE, s1, lv);
            }
            b.ret(&[sum]);
            b.finish();
        }
        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SlpVectorizePass);
        pipe.run_module(&mut after, None).unwrap();
        verify_module(&after).unwrap();

        let f = after.defined_func(fid).unwrap();
        let vec_stores = f
            .block_insts(wz_ir::BlockId::new(1))
            .filter(|&id| {
                let inst = f.insts[id.index()];
                inst.op == Opcode::Store
                    && f.inst_raw_operands(&inst)
                        .get(1)
                        .and_then(|&v| f.value_type(wz_ir::ValueId::new(v)))
                        == Some(TypeId::V256_F64)
            })
            .count();
        assert_eq!(
            vec_stores, 2,
            "both u[0..4] and v[0..4] stores should vectorize to V256_F64"
        );
        for err in [-1.5, 0.0, 0.37, 2.25] {
            crate::fuzz::diff_check_module(
                &before,
                &after,
                fid,
                &[wz_ir::InterpValue::f64(err)],
                wz_ir::InterpConfig::default(),
            )
            .unwrap();
        }
    }

    /// `a[0]` is a lane of the loaded pair and is also packed with `a[2]`, so replacing it would
    /// leave that pack without a value.
    #[test]
    fn keeps_a_scalar_that_another_lane_is_packed_from() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let text = r#"target = "aarch64-apple-darwin"
func @overlap(%base: ptr [nonnull]) -> f64 {
bb0:
  %eight: i64 = const.i64 8
  %sixteen: i64 = const.i64 16
  %a0: f64 = load %base, align 8
  %p1: ptr = ptr_offset %base, %eight
  %a1: f64 = load %p1, align 8
  %p2: ptr = ptr_offset %base, %sixteen
  %a2: f64 = load %p2, align 8
  %s0: f64 = fadd %a0, %a0
  %s1: f64 = fadd %a1, %a2
  %d0: f64 = fsub %s0, %a0
  %d1: f64 = fsub %s1, %a1
  %r: f64 = fadd %d0, %d1
  ret %r
}
"#;
        let mut m = wz_ir::parse_module(text).unwrap();
        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SlpVectorizePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
    }
}
