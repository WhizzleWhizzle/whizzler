//! 2-lane `V128_F64` loop-carried `Phi` accumulator SLP for [`SlpVectorizePass`](super::SlpVectorizePass).
//!
//! Packs pairs of loop-carried `F64` `Phi` accumulators `(dx, dy)` inside a natural loop
//! (including conditional diamond hit bodies such as 2D force/velocity accumulations) into a
//! single `V128_F64` `Phi`, turning paired scalar `FAdd`/`FSub`/`FMul`/`FDiv` updates and
//! contiguous `(p, p+8)` `Load`s into packed `V128_F64` arithmetic and reusing existing
//! `V128_F64` lane-extraction pairs (`VecExtractLane(v, 0)` + `VecExtractLane(v, 1)`) directly.
//! Strictly IEEE-754 bit-exact lane-by-lane.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, ConstData, Function, Inst, InstFlags, InstId, Opcode, TypeId, ValueFlags, ValueId,
};
use wz_target::{Arch, TargetSpec};

use crate::analysis::{CfgInfo, DomTree, LoopInfo};
use crate::passes::util::{
    batch_replace_uses, batch_unlink_insts_clean, for_each_inst_value_use,
};
use crate::pipeline::FunctionAnalysisCache;

use super::{BaseKey, decompose_ptr};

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

fn emit_pack_v128_f64(func: &mut Function, anchor: InstId, v0: ValueId, v1: ValueId) -> ValueId {
    if let (Some(b0), Some(b1)) = (const_f64_bits(func, v0), const_f64_bits(func, v1)) {
        let mut bytes = [0u8; 64];
        bytes[0..8].copy_from_slice(&b0.to_le_bytes());
        bytes[8..16].copy_from_slice(&b1.to_le_bytes());
        return insert_const_vec_before(func, anchor, TypeId::V128_F64, bytes, 16);
    }
    if v0 == v1 {
        return insert_inst_before_with_val(
            func,
            anchor,
            Opcode::VecSplat,
            InstFlags::NONE,
            TypeId::V128_F64,
            &[v0.raw()],
            0,
        );
    }
    let splat = insert_inst_before_with_val(
        func,
        anchor,
        Opcode::VecSplat,
        InstFlags::NONE,
        TypeId::V128_F64,
        &[v0.raw()],
        0,
    );
    insert_inst_before_with_val(
        func,
        anchor,
        Opcode::VecInsertLane,
        InstFlags::NONE,
        TypeId::V128_F64,
        &[splat.raw(), v1.raw()],
        1,
    )
}

enum PhiPairNodeKind {
    RootPhi {
        iid0: InstId,
        iid1: InstId,
        init0: ValueId,
        init1: ValueId,
    },
    MergePhi {
        bb: BlockId,
        iid0: InstId,
        iid1: InstId,
        incomings: Vec<(BlockId, usize)>,
    },
    BinOp {
        bb: BlockId,
        op: Opcode,
        flags: InstFlags,
        iid0: InstId,
        iid1: InstId,
        lhs: usize,
        rhs: usize,
    },
    AdjLoad {
        bb: BlockId,
        ptr_lo: ValueId,
        align: u32,
        iid0: InstId,
        iid1: InstId,
    },
    ReuseVec {
        bb: BlockId,
        vec_v: ValueId,
    },
    Splat {
        bb: BlockId,
        scalar: ValueId,
    },
    InvPack {
        v0: ValueId,
        v1: ValueId,
    },
}

struct PhiPairNode {
    v0: ValueId,
    v1: ValueId,
    kind: PhiPairNodeKind,
}

struct PhiPairMatcher<'a> {
    func: &'a Function,
    lp_blocks: &'a FxHashSet<BlockId>,
    written_roots: &'a FxHashSet<ValueId>,
    written_slots: &'a FxHashSet<u32>,
    has_unknown_store: bool,
    hdr: BlockId,
    nodes: Vec<PhiPairNode>,
    memo: FxHashMap<(ValueId, ValueId), usize>,
    binops: usize,
    adj_loads: usize,
    reuse_vecs: usize,
    failed: bool,
}

impl<'a> PhiPairMatcher<'a> {
    fn is_loop_invariant(&self, v: ValueId) -> bool {
        let Some(meta) = self.func.value_meta(v) else {
            return false;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return true;
        }
        let bb = self.func.inst_links[meta.def as usize].block;
        bb.is_valid() && !self.lp_blocks.contains(&bb)
    }

    fn base_written_in_loop(&self, bk: BaseKey) -> bool {
        if self.has_unknown_store {
            return true;
        }
        match bk {
            BaseKey::Slot(s) => self.written_slots.contains(&s),
            BaseKey::Ptr(p) | BaseKey::Indexed { base: p, .. } => self.written_roots.contains(&p),
        }
    }

    fn match_pair(&mut self, a: ValueId, b: ValueId, use_bb: BlockId, depth: u8) -> Option<usize> {
        if let Some(&idx) = self.memo.get(&(a, b)) {
            return Some(idx);
        }
        if depth > 12 {
            self.failed = true;
            return None;
        }
        if a == b {
            let idx = self.nodes.len();
            self.nodes.push(PhiPairNode {
                v0: a,
                v1: b,
                kind: PhiPairNodeKind::Splat {
                    bb: use_bb,
                    scalar: a,
                },
            });
            self.memo.insert((a, b), idx);
            return Some(idx);
        }
        if self.is_loop_invariant(a) && self.is_loop_invariant(b) {
            let idx = self.nodes.len();
            self.nodes.push(PhiPairNode {
                v0: a,
                v1: b,
                kind: PhiPairNodeKind::InvPack { v0: a, v1: b },
            });
            self.memo.insert((a, b), idx);
            return Some(idx);
        }
        let (Some(i0), Some(i1)) = (defining_inst(self.func, a), defining_inst(self.func, b))
        else {
            self.failed = true;
            return None;
        };
        let bb0 = self.func.inst_links[i0.index()].block;
        let bb1 = self.func.inst_links[i1.index()].block;
        if bb0 != bb1 || !self.lp_blocks.contains(&bb0) {
            self.failed = true;
            return None;
        }
        let inst0 = self.func.insts[i0.index()];
        let inst1 = self.func.insts[i1.index()];

        // 1. Existing `VecExtractLane(v, 0)` + `VecExtractLane(v, 1)` on the same `V128_F64`!
        if inst0.op == Opcode::VecExtractLane
            && inst1.op == Opcode::VecExtractLane
            && inst0.aux == 0
            && inst1.aux == 1
        {
            let ops0 = self.func.inst_raw_operands(&inst0);
            let ops1 = self.func.inst_raw_operands(&inst1);
            if !ops0.is_empty() && ops0 == ops1 {
                let sv = ValueId::new(ops0[0]);
                if self.func.value_type(sv) == Some(TypeId::V128_F64) {
                    let idx = self.nodes.len();
                    self.nodes.push(PhiPairNode {
                        v0: a,
                        v1: b,
                        kind: PhiPairNodeKind::ReuseVec { bb: bb0, vec_v: sv },
                    });
                    self.reuse_vecs += 1;
                    self.memo.insert((a, b), idx);
                    return Some(idx);
                }
            }
        }

        // 2. Contiguous non-volatile `F64` load pair `(base + off, base + off + 8)`.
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
                if bk0 == bk1 && off1 == off0.wrapping_add(8) && !self.base_written_in_loop(bk0) {
                    let align0 = ops0.get(1).copied().unwrap_or(1).max(1);
                    let idx = self.nodes.len();
                    self.nodes.push(PhiPairNode {
                        v0: a,
                        v1: b,
                        kind: PhiPairNodeKind::AdjLoad {
                            bb: bb0,
                            ptr_lo: ptr0,
                            align: align0,
                            iid0: i0,
                            iid1: i1,
                        },
                    });
                    self.adj_loads += 1;
                    self.memo.insert((a, b), idx);
                    return Some(idx);
                }
            }
        }

        // 3. Same-block in-loop merge `Phi` pair (e.g. conditional diamond latch merge).
        if inst0.op == Opcode::Phi && inst1.op == Opcode::Phi && bb0 != self.hdr {
            let inc0 = self.func.phi_incomings(&inst0);
            let inc1 = self.func.phi_incomings(&inst1);
            if inc0.len() == inc1.len() && inc0.len() >= 2 {
                // Reserve slot before recursing to avoid infinite cycles.
                let idx = self.nodes.len();
                self.nodes.push(PhiPairNode {
                    v0: a,
                    v1: b,
                    kind: PhiPairNodeKind::MergePhi {
                        bb: bb0,
                        iid0: i0,
                        iid1: i1,
                        incomings: Vec::new(),
                    },
                });
                self.memo.insert((a, b), idx);
                let mut matched_incomings = Vec::with_capacity(inc0.len());
                for &(pred, va) in &inc0 {
                    let Some(&(_, vb)) = inc1.iter().find(|&&(p, _)| p == pred) else {
                        self.failed = true;
                        return None;
                    };
                    let child = self.match_pair(va, vb, pred, depth + 1)?;
                    matched_incomings.push((pred, child));
                }
                if let PhiPairNodeKind::MergePhi { incomings, .. } = &mut self.nodes[idx].kind {
                    *incomings = matched_incomings;
                }
                return Some(idx);
            }
        }

        // 4. Same-block paired `F64` arithmetic binary op.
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
            && self.func.value_type(a) == Some(TypeId::F64)
            && self.func.value_type(b) == Some(TypeId::F64)
        {
            let ops0 = self.func.inst_raw_operands(&inst0);
            let ops1 = self.func.inst_raw_operands(&inst1);
            if ops0.len() >= 2 && ops1.len() >= 2 {
                let lhs = self.match_pair(
                    ValueId::new(ops0[0]),
                    ValueId::new(ops1[0]),
                    bb0,
                    depth + 1,
                )?;
                let rhs = self.match_pair(
                    ValueId::new(ops0[1]),
                    ValueId::new(ops1[1]),
                    bb0,
                    depth + 1,
                )?;
                let idx = self.nodes.len();
                self.nodes.push(PhiPairNode {
                    v0: a,
                    v1: b,
                    kind: PhiPairNodeKind::BinOp {
                        bb: bb0,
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
                return Some(idx);
            }
        }

        self.failed = true;
        None
    }
}

fn try_vectorize_loop_phi_pairs(
    func: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
) -> bool {
    if !lp.children.is_empty() || lp.blocks.len() > 8 {
        return false;
    }
    let Some(pre) = lp.preheader else {
        return false;
    };
    let latches: &[BlockId] = lp.latches.as_slice();
    if latches.is_empty() || latches.len() > 4 {
        return false;
    }
    let hdr = lp.header;
    if func.blocks[hdr.index()].cold
        || func.blocks[hdr.index()].region.is_valid()
        || func.blocks[pre.index()].region.is_valid()
        || cfg.preds(hdr).len() != 1 + latches.len()
    {
        return false;
    }
    let pre_term = func.blocks[pre.index()].last_inst;
    if !pre_term.is_valid() || func.insts[pre_term.index()].op != Opcode::Jump {
        return false;
    }

    // Collect `F64` header Phis with clean `(pre, latch_0..latch_k)` incoming edges.
    type HeaderF64Phi = (InstId, ValueId, ValueId, Vec<(BlockId, ValueId)>);
    let mut f64_phis: Vec<HeaderF64Phi> = Vec::new();
    for iid in func.block_insts(hdr) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        if func.value_type(inst.result) != Some(TypeId::F64)
            || inst.ops_len as usize != 2 * (1 + latches.len())
        {
            continue;
        }
        let inc = func.phi_incomings(&inst);
        let Some(iv) = inc.iter().find(|&&(p, _)| p == pre).map(|&(_, v)| v) else {
            continue;
        };
        let mut backs = Vec::with_capacity(latches.len());
        let mut any_changed = false;
        let mut ok = true;
        for &lt in latches {
            if let Some(&(_, bv)) = inc.iter().find(|&&(p, _)| p == lt) {
                if bv != inst.result {
                    any_changed = true;
                }
                backs.push((lt, bv));
            } else {
                ok = false;
                break;
            }
        }
        if ok && any_changed {
            f64_phis.push((iid, inst.result, iv, backs));
        }
    }
    if f64_phis.len() < 2 {
        return false;
    }

    let lp_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    // Collect any stores inside the loop so we only widen `AdjLoad`s from unwritten bases.
    let mut written_roots: FxHashSet<ValueId> = FxHashSet::default();
    let mut written_slots: FxHashSet<u32> = FxHashSet::default();
    let mut has_unknown_store = false;
    for &bb in &lp.blocks {
        if func.blocks[bb.index()].region.is_valid() {
            return false;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::Store => {
                    let ops = func.inst_raw_operands(&inst);
                    if let Some(&raw_p) = ops.first() {
                        let (bk, _) = decompose_ptr(func, ValueId::new(raw_p));
                        match bk {
                            BaseKey::Slot(s) => {
                                written_slots.insert(s);
                            }
                            BaseKey::Ptr(p) | BaseKey::Indexed { base: p, .. } => {
                                written_roots.insert(p);
                            }
                        }
                    } else {
                        has_unknown_store = true;
                    }
                }
                Opcode::Call
                | Opcode::Invoke
                | Opcode::IndirectCall
                | Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::AtomicStore
                | Opcode::AtomicRmw
                | Opcode::AtomicCmpXchg
                | Opcode::InlineAsm
                | Opcode::InlineAsmBr => {
                    has_unknown_store = true;
                }
                _ => {}
            }
        }
    }

    let mut changed = false;
    let mut used_phis: FxHashSet<ValueId> = FxHashSet::default();

    for a_idx in 0..f64_phis.len() {
        if used_phis.contains(&f64_phis[a_idx].1) {
            continue;
        }
        'pair_b: for b_idx in (a_idx + 1)..f64_phis.len() {
            if used_phis.contains(&f64_phis[b_idx].1) {
                continue;
            }
            for &(i0, i1) in &[(a_idx, b_idx), (b_idx, a_idx)] {
                let (iid0, p0, init0, ref backs0) = f64_phis[i0];
                let (iid1, p1, init1, ref backs1) = f64_phis[i1];
                let mut m = PhiPairMatcher {
                    func,
                    lp_blocks: &lp_blocks,
                    written_roots: &written_roots,
                    written_slots: &written_slots,
                    has_unknown_store,
                    hdr,
                    nodes: Vec::new(),
                    memo: FxHashMap::default(),
                    binops: 0,
                    adj_loads: 0,
                    reuse_vecs: 0,
                    failed: false,
                };
                m.nodes.push(PhiPairNode {
                    v0: p0,
                    v1: p1,
                    kind: PhiPairNodeKind::RootPhi {
                        iid0,
                        iid1,
                        init0,
                        init1,
                    },
                });
                m.memo.insert((p0, p1), 0);
                let mut back_nodes: Vec<(BlockId, usize)> = Vec::with_capacity(backs0.len());
                let mut all_matched = true;
                for (&(lt, b0), &(_, b1)) in backs0.iter().zip(backs1.iter()) {
                    if let Some(bn) = m.match_pair(b0, b1, lt, 0) {
                        back_nodes.push((lt, bn));
                    } else {
                        all_matched = false;
                        break;
                    }
                }
                if !all_matched
                    || m.failed
                    || m.binops == 0
                    || (m.adj_loads == 0 && m.reuse_vecs == 0 && m.binops < 2)
                {
                    continue;
                }

            // Collect every replaced instruction and value inside `lp_blocks`.
            let mut tree_iids: FxHashSet<InstId> = FxHashSet::default();
            let mut tree_vals: FxHashMap<ValueId, (usize, u16)> = FxHashMap::default();
            let mut collision = false;
            for (ni, node) in m.nodes.iter().enumerate() {
                match node.kind {
                    PhiPairNodeKind::RootPhi { iid0, iid1, .. }
                    | PhiPairNodeKind::MergePhi { iid0, iid1, .. }
                    | PhiPairNodeKind::BinOp { iid0, iid1, .. }
                    | PhiPairNodeKind::AdjLoad { iid0, iid1, .. } => {
                        if !tree_iids.insert(iid0) || !tree_iids.insert(iid1) {
                            collision = true;
                            break;
                        }
                        if tree_vals.insert(node.v0, (ni, 0)).is_some()
                            || tree_vals.insert(node.v1, (ni, 1)).is_some()
                        {
                            collision = true;
                            break;
                        }
                    }
                    PhiPairNodeKind::ReuseVec { .. }
                    | PhiPairNodeKind::Splat { .. }
                    | PhiPairNodeKind::InvPack { .. } => {}
                }
            }
            if collision {
                continue;
            }

            // Verify ZERO in-loop escapes for Phi/BinOp nodes; allow in-loop scalar uses of
            // `AdjLoad` nodes (materializing `VecExtractLane` right after the widened `V128_F64`
            // load placed at `min(iid0, iid1)` when `ptr_lo` is available and no trapping op
            // sits between `iid0` and `iid1`).
            let mut in_loop_escape = false;
            let mut adj_in_loop_uses: FxHashSet<ValueId> = FxHashSet::default();
            let mut ext_use_bbs: FxHashMap<ValueId, Vec<BlockId>> = FxHashMap::default();
            for bi in 0..func.blocks.len() {
                let ubb = BlockId::from_usize(bi);
                let in_lp = lp_blocks.contains(&ubb);
                for uiid in func.block_insts(ubb) {
                    if tree_iids.contains(&uiid) {
                        continue;
                    }
                    let uinst = func.insts[uiid.index()];
                    for_each_inst_value_use(func, &uinst, |u| {
                        if let Some(&(ni, _)) = tree_vals.get(&u) {
                            if in_lp {
                                if matches!(m.nodes[ni].kind, PhiPairNodeKind::AdjLoad { .. }) {
                                    adj_in_loop_uses.insert(u);
                                } else {
                                    in_loop_escape = true;
                                }
                            } else {
                                ext_use_bbs.entry(u).or_default().push(ubb);
                            }
                        }
                    });
                    if in_loop_escape {
                        break;
                    }
                }
                if in_loop_escape {
                    break;
                }
            }
            if in_loop_escape {
                continue;
            }

            // Compute instruction positions inside loop blocks.
            let mut block_inst_pos: FxHashMap<InstId, usize> = FxHashMap::default();
            for &bb in &lp.blocks {
                for (pos, iid) in func.block_insts(bb).enumerate() {
                    block_inst_pos.insert(iid, pos);
                }
            }
            let anchor_of = |i0: InstId, i1: InstId| -> InstId {
                let p0 = block_inst_pos.get(&i0).copied().unwrap_or(0);
                let p1 = block_inst_pos.get(&i1).copied().unwrap_or(0);
                if p0 >= p1 { i0 } else { i1 }
            };
            let earliest_of = |i0: InstId, i1: InstId| -> InstId {
                let p0 = block_inst_pos.get(&i0).copied().unwrap_or(0);
                let p1 = block_inst_pos.get(&i1).copied().unwrap_or(0);
                if p0 <= p1 { i0 } else { i1 }
            };

            // Verify every `AdjLoad` with in-loop scalar uses can safely widen at `min(iid0, iid1)`.
            for node in &m.nodes {
                if let PhiPairNodeKind::AdjLoad {
                    bb,
                    ptr_lo,
                    iid0,
                    iid1,
                    ..
                } = node.kind
                    && (adj_in_loop_uses.contains(&node.v0) || adj_in_loop_uses.contains(&node.v1))
                {
                    let early = earliest_of(iid0, iid1);
                    let late = anchor_of(iid0, iid1);
                    let p_early = block_inst_pos.get(&early).copied().unwrap_or(0);
                    let p_late = block_inst_pos.get(&late).copied().unwrap_or(0);
                    let ptr_ok = match defining_inst(func, ptr_lo) {
                        Some(piid) if func.inst_links[piid.index()].block == bb => {
                            block_inst_pos.get(&piid).copied().unwrap_or(usize::MAX) < p_early
                        }
                        _ => true,
                    };
                    let no_trap_between = !func.block_insts(bb).enumerate().any(|(p, id)| {
                        p > p_early
                            && p < p_late
                            && matches!(
                                func.insts[id.index()].op,
                                Opcode::Trap
                                    | Opcode::Unreachable
                                    | Opcode::Call
                                    | Opcode::Invoke
                                    | Opcode::IndirectCall
                                    | Opcode::InlineAsm
                                    | Opcode::InlineAsmBr
                                    | Opcode::UDiv
                                    | Opcode::SDiv
                                    | Opcode::URem
                                    | Opcode::SRem
                                    | Opcode::AtomicLoad
                                    | Opcode::AtomicStore
                                    | Opcode::AtomicRmw
                                    | Opcode::AtomicCmpXchg
                            )
                    });
                    if !ptr_ok || !no_trap_between {
                        in_loop_escape = true;
                        break;
                    }
                }
            }
            if in_loop_escape {
                continue;
            }

            // Emit the vectorized `V128_F64` nodes!
            let nodes = m.nodes;
            let pre_anchor = func.blocks[pre.index()].last_inst;
            let mut vec_vals: Vec<ValueId> = vec![ValueId::INVALID; nodes.len()];
            let mut node_bbs: Vec<BlockId> = vec![hdr; nodes.len()];
            let mut dead: Vec<InstId> = Vec::with_capacity(tree_iids.len());
            let mut repl: FxHashMap<ValueId, ValueId> = FxHashMap::default();

            // Pass 1: allocate `RootPhi` and `MergePhi` placeholders first so cycles resolve cleanly.
            let mut phi_insts: Vec<(usize, InstId)> = Vec::new();
            for (ni, node) in nodes.iter().enumerate() {
                match &node.kind {
                    PhiPairNodeKind::RootPhi {
                        iid0,
                        iid1,
                        init0,
                        init1,
                    } => {
                        let init_v = emit_pack_v128_f64(func, pre_anchor, *init0, *init1);
                        let first = func.blocks[hdr.index()].first_inst;
                        let pv = insert_inst_before_with_val(
                            func,
                            first,
                            Opcode::Phi,
                            InstFlags::NONE,
                            TypeId::V128_F64,
                            &[pre.raw(), init_v.raw()],
                            0,
                        );
                        let piid = InstId::new(func.values[pv.index()].def);
                        vec_vals[ni] = pv;
                        node_bbs[ni] = hdr;
                        phi_insts.push((ni, piid));
                        dead.push(*iid0);
                        dead.push(*iid1);
                    }
                    PhiPairNodeKind::MergePhi { bb, iid0, iid1, .. } => {
                        let first = func.blocks[bb.index()].first_inst;
                        let pv = insert_inst_before_with_val(
                            func,
                            first,
                            Opcode::Phi,
                            InstFlags::NONE,
                            TypeId::V128_F64,
                            &[],
                            0,
                        );
                        let piid = InstId::new(func.values[pv.index()].def);
                        vec_vals[ni] = pv;
                        node_bbs[ni] = *bb;
                        phi_insts.push((ni, piid));
                        dead.push(*iid0);
                        dead.push(*iid1);
                    }
                    _ => {}
                }
            }

            // Pass 2: emit non-Phi nodes in bottom-up topological order (since `match_pair` pushes
            // children before parents for `BinOp`, iterating `0..nodes.len()` emits every operand
            // before its consumer!).
            for (ni, node) in nodes.iter().enumerate() {
                match node.kind {
                    PhiPairNodeKind::RootPhi { .. } | PhiPairNodeKind::MergePhi { .. } => {}
                    PhiPairNodeKind::InvPack { v0, v1 } => {
                        vec_vals[ni] = emit_pack_v128_f64(func, pre_anchor, v0, v1);
                        node_bbs[ni] = pre;
                    }
                    PhiPairNodeKind::ReuseVec { bb, vec_v } => {
                        vec_vals[ni] = vec_v;
                        node_bbs[ni] = bb;
                    }
                    PhiPairNodeKind::Splat { bb, scalar } => {
                        let (pt, splat_bb) = if let Some(siid) = defining_inst(func, scalar)
                            && lp_blocks.contains(&func.inst_links[siid.index()].block)
                        {
                            let sbb = func.inst_links[siid.index()].block;
                            let nxt = func.inst_links[siid.index()].next;
                            let p = if nxt.is_valid() {
                                nxt
                            } else {
                                func.blocks[sbb.index()].last_inst
                            };
                            (p, sbb)
                        } else {
                            let _ = bb;
                            (pre_anchor, pre)
                        };
                        vec_vals[ni] = insert_inst_before_with_val(
                            func,
                            pt,
                            Opcode::VecSplat,
                            InstFlags::NONE,
                            TypeId::V128_F64,
                            &[scalar.raw()],
                            0,
                        );
                        node_bbs[ni] = splat_bb;
                    }
                    PhiPairNodeKind::AdjLoad {
                        bb,
                        ptr_lo,
                        align,
                        iid0,
                        iid1,
                    } => {
                        let has_in_loop = adj_in_loop_uses.contains(&node.v0)
                            || adj_in_loop_uses.contains(&node.v1);
                        let anchor = if has_in_loop {
                            earliest_of(iid0, iid1)
                        } else {
                            anchor_of(iid0, iid1)
                        };
                        let vload = insert_inst_before_with_val(
                            func,
                            anchor,
                            Opcode::Load,
                            InstFlags::NONE,
                            TypeId::V128_F64,
                            &[ptr_lo.raw(), align],
                            0,
                        );
                        vec_vals[ni] = vload;
                        node_bbs[ni] = bb;
                        for (sv, lane) in [(node.v0, 0u16), (node.v1, 1u16)] {
                            if adj_in_loop_uses.contains(&sv) {
                                let ext = insert_inst_before_with_val(
                                    func,
                                    anchor,
                                    Opcode::VecExtractLane,
                                    InstFlags::NONE,
                                    TypeId::F64,
                                    &[vload.raw()],
                                    lane,
                                );
                                repl.insert(sv, ext);
                                ext_use_bbs.remove(&sv);
                            }
                        }
                        dead.push(iid0);
                        dead.push(iid1);
                    }
                    PhiPairNodeKind::BinOp {
                        bb,
                        op,
                        flags,
                        iid0,
                        iid1,
                        lhs,
                        rhs,
                    } => {
                        let anchor = anchor_of(iid0, iid1);
                        vec_vals[ni] = insert_inst_before_with_val(
                            func,
                            anchor,
                            op,
                            flags,
                            TypeId::V128_F64,
                            &[vec_vals[lhs].raw(), vec_vals[rhs].raw()],
                            0,
                        );
                        node_bbs[ni] = bb;
                        dead.push(iid0);
                        dead.push(iid1);
                    }
                }
            }

            // Pass 3: populate incoming edges on `RootPhi` and `MergePhi` nodes.
            for (ni, piid) in phi_insts {
                match &nodes[ni].kind {
                    PhiPairNodeKind::RootPhi { .. } => {
                        let existing = func.inst_raw_operands(&func.insts[piid.index()]).to_vec();
                        let mut full = existing;
                        for &(lt, bn) in &back_nodes {
                            full.push(lt.raw());
                            full.push(vec_vals[bn].raw());
                        }
                        let (s, l) = func.push_operands(&full);
                        func.insts[piid.index()].ops_start = s;
                        func.insts[piid.index()].ops_len = l;
                    }
                    PhiPairNodeKind::MergePhi { incomings, .. } => {
                        let mut raw = Vec::with_capacity(incomings.len() * 2);
                        for &(pred, child_ni) in incomings {
                            raw.push(pred.raw());
                            raw.push(vec_vals[child_ni].raw());
                        }
                        let (s, l) = func.push_operands(&raw);
                        func.insts[piid.index()].ops_start = s;
                        func.insts[piid.index()].ops_len = l;
                    }
                    _ => {}
                }
            }

            // Pass 4: materialize `VecExtractLane` once per externally-used scalar value outside `lp`.
            let mut ext_entries: Vec<(ValueId, Vec<BlockId>)> = ext_use_bbs.into_iter().collect();
            ext_entries.sort_by_key(|(v, _)| v.raw());
            for (sv, ubbs) in ext_entries {
                let (ni, lane) = tree_vals[&sv];
                let vv = vec_vals[ni];
                let def_bb = node_bbs[ni];
                // Sink extract to the unique post-loop use block if all uses are in one non-Phi block
                // dominated by `def_bb` (keeps extracts completely outside the hot loop!).
                let single_bb = ubbs.first().copied().filter(|&first| {
                    ubbs.iter().all(|&b| b == first)
                        && dom.dominates(def_bb, first)
                        && !func.block_insts(first).any(|id| {
                            let i = func.insts[id.index()];
                            i.op == Opcode::Phi
                                && func.phi_incomings(&i).iter().any(|&(_, iv)| iv == sv)
                        })
                });
                let pt = if let Some(ebb) = single_bb
                    && let Some(first_non_phi) = func
                        .block_insts(ebb)
                        .find(|&id| func.insts[id.index()].op != Opcode::Phi)
                {
                    first_non_phi
                } else {
                    func.blocks[def_bb.index()].last_inst
                };
                let ext = insert_inst_before_with_val(
                    func,
                    pt,
                    Opcode::VecExtractLane,
                    InstFlags::NONE,
                    TypeId::F64,
                    &[vv.raw()],
                    lane,
                );
                repl.insert(sv, ext);
            }

                batch_replace_uses(func, &repl);
                batch_unlink_insts_clean(func, &dead);
                used_phis.insert(p0);
                used_phis.insert(p1);
                changed = true;
                break 'pair_b;
            }
        }
    }

    changed
}

/// Vectorizes paired `F64` loop-carried `Phi` accumulators across all hot/non-cold
/// innermost natural loops of `func`.
pub(super) fn vectorize_fp_phi_pairs(
    func: &mut Function,
    analyses: &mut FunctionAnalysisCache,
    target: TargetSpec,
) -> bool {
    if !matches!(target.arch, Arch::X86_64 | Arch::AArch64) {
        return false;
    }
    let has_f64_phi = (0..func.blocks.len()).any(|bi| {
        let bb = BlockId::from_usize(bi);
        if func.blocks[bi].cold {
            return false;
        }
        func.block_insts(bb)
            .take_while(|&id| func.insts[id.index()].op == Opcode::Phi)
            .filter(|&id| func.value_type(func.insts[id.index()].result) == Some(TypeId::F64))
            .nth(1)
            .is_some()
    });
    if !has_f64_phi {
        return false;
    }
    let (cfg, dom, loops) = {
        let (c, d, l) = analyses.cfg_dom_loops(func);
        (c.clone(), d.clone(), l.clone())
    };
    let mut changed = false;
    for lp in &loops.loops {
        if try_vectorize_loop_phi_pairs(func, &cfg, &dom, lp) {
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, FCmpPred, ICmpPred, InstFlags, InterpConfig, InterpValue, ModuleBuilder,
        Opcode, OptLevel, TypeId, verify_module,
    };
    use wz_target::TargetSpec;

    use crate::fuzz::diff_check_module;
    use crate::passes::SlpVectorizePass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn packs_conditional_boids_phi_pair_into_v128_f64_bit_exact() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "boids_phi_pair",
            vec![TypeId::F64, TypeId::F64],
            vec![TypeId::F64],
            CallingConv::C,
        );
        {
            let mut b = mb.build_function(fid);
            let (ax, ay) = (b.param(0), b.param(1));
            let [entry, hdr, hit, latch, exit] = std::array::from_fn(|_| b.create_block());

            b.switch_to_block(entry);
            let slot = b.create_slot(16 * 4 * 8, 8);
            let base = b.addr_of_slot(slot);
            for k in 0..16u64 {
                for f in 0..4u64 {
                    let off = b.const_int(TypeId::I64, u128::from((k * 4 + f) * 8));
                    let p = b.ptr_offset(base, off);
                    let val = b.const_f64(((k * 4 + f) as f64) * 0.03 - 0.25);
                    b.store(p, val, 8);
                }
            }
            let c0 = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let c2 = b.const_int(TypeId::I64, 2);
            let c3 = b.const_int(TypeId::I64, 3);
            let c4 = b.const_int(TypeId::I64, 4);
            let c64 = b.const_int(TypeId::I64, 64);
            let z0 = b.const_f64(0.0);
            let lim = b.const_f64(0.2);
            let w_lo = b.const_f64(-12.0);
            let w_hi = b.const_f64(1.0);
            let thresh = b.const_f64(0.05);
            b.jump(hdr);

            b.switch_to_block(hdr);
            let (j_phi, j) = b.phi(TypeId::I64, &[(entry, c0)]);
            let (dx_phi, dx) = b.phi(TypeId::F64, &[(entry, z0)]);
            let (dy_phi, dy) = b.phi(TypeId::F64, &[(entry, z0)]);
            let j_off = b.binop(Opcode::Shl, InstFlags::NONE, j, c3);
            let pj0 = b.ptr_offset(base, j_off);
            let jp1 = b.add(j, c1);
            let jp1_off = b.binop(Opcode::Shl, InstFlags::NONE, jp1, c3);
            let pj1 = b.ptr_offset(base, jp1_off);
            let v0 = b.load(pj0, TypeId::F64, 8);
            let x = b.binop(Opcode::FSub, InstFlags::NONE, v0, ax);
            let v1 = b.load(pj1, TypeId::F64, 8);
            let y = b.binop(Opcode::FSub, InstFlags::NONE, v1, ay);
            let x2 = b.binop(Opcode::FMul, InstFlags::NONE, x, x);
            let y2 = b.binop(Opcode::FMul, InstFlags::NONE, y, y);
            let r = b.binop(Opcode::FAdd, InstFlags::NONE, x2, y2);
            let near = b.fcmp(FCmpPred::Olt, r, lim);
            b.branch(near, hit, latch);

            b.switch_to_block(hit);
            let close = b.fcmp(FCmpPred::Olt, r, thresh);
            let w = b.select(close, w_lo, w_hi);
            let wx = b.binop(Opcode::FMul, InstFlags::NONE, w, x);
            let dx1 = b.binop(Opcode::FAdd, InstFlags::NONE, dx, wx);
            let wy = b.binop(Opcode::FMul, InstFlags::NONE, w, y);
            let dy1 = b.binop(Opcode::FAdd, InstFlags::NONE, dy, wy);
            let jp2 = b.add(j, c2);
            let jp2_off = b.binop(Opcode::Shl, InstFlags::NONE, jp2, c3);
            let pj2 = b.ptr_offset(base, jp2_off);
            let jp3 = b.add(j, c3);
            let jp3_off = b.binop(Opcode::Shl, InstFlags::NONE, jp3, c3);
            let pj3 = b.ptr_offset(base, jp3_off);
            let lv2 = b.load(pj2, TypeId::F64, 8);
            let dx2 = b.binop(Opcode::FAdd, InstFlags::NONE, dx1, lv2);
            let lv3 = b.load(pj3, TypeId::F64, 8);
            let dy2 = b.binop(Opcode::FAdd, InstFlags::NONE, dy1, lv3);
            b.jump(latch);

            b.switch_to_block(latch);
            let (_, dx_n) = b.phi(TypeId::F64, &[(hdr, dx), (hit, dx2)]);
            let (_, dy_n) = b.phi(TypeId::F64, &[(hdr, dy), (hit, dy2)]);
            let j_n = b.add(j, c4);
            b.add_phi_incoming(j_phi, latch, j_n);
            b.add_phi_incoming(dx_phi, latch, dx_n);
            b.add_phi_incoming(dy_phi, latch, dy_n);
            let more = b.icmp(ICmpPred::Slt, j_n, c64);
            b.branch(more, hdr, exit);

            b.switch_to_block(exit);
            let out = b.binop(Opcode::FAdd, InstFlags::NONE, dx_n, dy_n);
            b.ret(&[out]);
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
        assert!(
            f.block_insts(wz_ir::BlockId::new(1)).any(|id| {
                let i = f.insts[id.index()];
                i.op == Opcode::Phi && f.value_type(i.result) == Some(TypeId::V128_F64)
            }),
            "expected V128_F64 header Phi for (dx, dy)"
        );
        assert!(
            f.block_insts(wz_ir::BlockId::new(2)).any(|id| {
                let i = f.insts[id.index()];
                i.op == Opcode::FAdd && f.value_type(i.result) == Some(TypeId::V128_F64)
            }),
            "expected V128_F64 vector FAdd inside hit block"
        );
        for (ax, ay) in [(0.0, 0.0), (0.1, -0.05), (-0.3, 0.4), (0.5, 0.5)] {
            let args = [InterpValue::f64(ax), InterpValue::f64(ay)];
            diff_check_module(&before, &after, fid, &args, InterpConfig::default()).unwrap();
        }
    }

    #[test]
    fn packs_phi_pair_with_shared_in_loop_adj_load_bit_exact() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "ridge_shared_load",
            vec![TypeId::F64, TypeId::F64],
            vec![TypeId::F64],
            CallingConv::C,
        );
        {
            let mut b = mb.build_function(fid);
            let (w0, w1) = (b.param(0), b.param(1));
            let [entry, hdr, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let slot = b.create_slot(8 * 2 * 8, 8);
            let base = b.addr_of_slot(slot);
            for k in 0..16u64 {
                let off = b.const_int(TypeId::I64, u128::from(k * 8));
                let p = b.ptr_offset(base, off);
                let val = b.const_f64((k as f64) * 0.125 - 0.5);
                b.store(p, val, 8);
            }
            let c0 = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let c2 = b.const_int(TypeId::I64, 2);
            let c3 = b.const_int(TypeId::I64, 3);
            let c16 = b.const_int(TypeId::I64, 16);
            let z0 = b.const_f64(0.0);
            b.jump(hdr);

            b.switch_to_block(hdr);
            let (i_phi, i) = b.phi(TypeId::I64, &[(entry, c0)]);
            let (g0_phi, g0) = b.phi(TypeId::F64, &[(entry, z0)]);
            let (g1_phi, g1) = b.phi(TypeId::F64, &[(entry, z0)]);
            let off0 = b.binop(Opcode::Shl, InstFlags::NONE, i, c3);
            let p0 = b.ptr_offset(base, off0);
            let ip1 = b.add(i, c1);
            let off1 = b.binop(Opcode::Shl, InstFlags::NONE, ip1, c3);
            let p1 = b.ptr_offset(base, off1);
            let x0 = b.load(p0, TypeId::F64, 8);
            // Shared in-loop scalar use of `x0` BEFORE `x1` is loaded!
            let t0 = b.binop(Opcode::FMul, InstFlags::NONE, w0, x0);
            let x1 = b.load(p1, TypeId::F64, 8);
            let t1 = b.binop(Opcode::FMul, InstFlags::NONE, w1, x1);
            let err = b.binop(Opcode::FAdd, InstFlags::NONE, t0, t1);
            let ex0 = b.binop(Opcode::FMul, InstFlags::NONE, err, x0);
            let g0_n = b.binop(Opcode::FAdd, InstFlags::NONE, g0, ex0);
            let ex1 = b.binop(Opcode::FMul, InstFlags::NONE, err, x1);
            let g1_n = b.binop(Opcode::FAdd, InstFlags::NONE, g1, ex1);
            let i_n = b.add(i, c2);
            b.add_phi_incoming(i_phi, hdr, i_n);
            b.add_phi_incoming(g0_phi, hdr, g0_n);
            b.add_phi_incoming(g1_phi, hdr, g1_n);
            let more = b.icmp(ICmpPred::Slt, i_n, c16);
            b.branch(more, hdr, exit);

            b.switch_to_block(exit);
            let out = b.binop(Opcode::FAdd, InstFlags::NONE, g0_n, g1_n);
            b.ret(&[out]);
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
        assert!(
            f.block_insts(wz_ir::BlockId::new(1)).any(|id| {
                let i = f.insts[id.index()];
                i.op == Opcode::Phi && f.value_type(i.result) == Some(TypeId::V128_F64)
            }),
            "expected V128_F64 header Phi for (g0, g1) despite shared in-loop uses of (x0, x1)"
        );
        for (w0, w1) in [(0.5, -0.25), (1.25, 0.75), (-0.1, 0.3)] {
            let args = [InterpValue::f64(w0), InterpValue::f64(w1)];
            diff_check_module(&before, &after, fid, &args, InterpConfig::default()).unwrap();
        }
    }
}
