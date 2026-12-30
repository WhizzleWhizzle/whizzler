//! 2-lane `V128_F64` DAG-memoized SLP vectorizer for [`SlpVectorizePass`](super::SlpVectorizePass).
//!
//! Vectorizes isomorphic 2-lane `f64` straight-line DAGs (with DAG memoization so shared
//! operands across `Select(FCmp, ...)` clamps or repeated expressions are never duplicated)
//! from two general seed classes:
//! 1. Existing 2-lane pack roots `VecInsertLane(VecSplat(v0), 1, v1)` (e.g. range-reduction
//!    and trigonometric preprocessing feeding vectorized Taylor series).
//! 2. Scalar `FCmp(v0, v1)` roots comparing two deep isomorphic `f64` chains (e.g. 2-class
//!    log/probability product chains with shared `Select(same_cond, t, f)` decisions).
//!
//! Hoists loop-invariant packed pairs and splats to the outermost dominating preheader, and
//! emits in-block vector operations immediately after their latest dependency so condition
//! masks stay short-lived instead of spilling across long straight-line blocks.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, ConstData, FCmpPred, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode,
    TypeId, ValueFlags, ValueId,
};
use wz_target::TargetSpec;

use crate::analysis::{DomTree, LoopForest, Tier};
use crate::passes::util::{
    batch_unlink_insts_clean, const_int_of, first_non_phi_inst, for_each_inst_value_use,
    replace_use_in_inst, value_use_counts,
};
use crate::pipeline::FunctionAnalysisCache;

const MAX_NODES: usize = 96;
const MAX_DEPTH: usize = 40;

#[derive(Clone, Debug)]
enum DagNode {
    Splat(ValueId),
    ConstVec([u8; 16]),
    ReuseVec(ValueId),
    Pack(ValueId, ValueId),
    UnOp(Opcode, usize),
    BinOp(Opcode, usize, usize),
    SelectSameCond {
        cond: ValueId,
        tv: usize,
        fv: usize,
    },
    SelectFCmp {
        pred: FCmpPred,
        ca: usize,
        cb: usize,
        tv: usize,
        fv: usize,
    },
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SeedKind {
    PackInsert { insert_id: InstId, insert_val: ValueId },
    FCmpRoot { cmp_id: InstId },
}

pub(super) fn pack_fp_dags(
    func: &mut Function,
    module: Option<&Module>,
    analyses: &mut FunctionAnalysisCache,
    target: TargetSpec,
) -> bool {
    if target.max_simd_width().bytes() < 16 {
        return false;
    }
    let mut cand_blocks: Vec<BlockId> = Vec::new();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if func.blocks[bi].cold || func.blocks[bi].region.is_valid() {
            continue;
        }
        let mut has_seed = false;
        for id in func.block_insts(bb) {
            let inst = func.insts[id.index()];
            if (inst.op == Opcode::VecInsertLane
                && inst.aux == 1
                && func.value_type(inst.result) == Some(TypeId::V128_F64))
                || (inst.op == Opcode::FCmp
                    && func.inst_raw_operands(&inst).len() >= 2
                    && func.value_type(ValueId::new(func.inst_raw_operands(&inst)[0]))
                        == Some(TypeId::F64))
            {
                has_seed = true;
                break;
            }
        }
        if has_seed {
            cand_blocks.push(bb);
        }
    }
    if cand_blocks.is_empty() {
        return false;
    }

    let dom = analyses.dom_tree(func).clone();
    let loops = analyses.loop_forest(func).clone();
    let tiers = analyses.cold_tiers(func, module).clone();

    let mut changed = false;
    for bb in cand_blocks {
        if tiers.tier(bb) == Tier::Cold {
            continue;
        }
        if vectorize_block_dags(func, bb, &dom, &loops) {
            changed = true;
        }
    }
    changed
}

fn def_inst_in_block(func: &Function, bb: BlockId, v: ValueId) -> Option<(InstId, Inst)> {
    let m = func.value_meta(v)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let id = InstId::new(m.def);
    if id.index() < func.insts.len() && func.inst_links[id.index()].block == bb {
        Some((id, func.insts[id.index()]))
    } else {
        None
    }
}

fn def_block(func: &Function, v: ValueId) -> Option<BlockId> {
    let m = func.value_meta(v)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return Some(BlockId::new(0));
    }
    let id = InstId::new(m.def);
    if id.index() < func.insts.len() && func.inst_links[id.index()].block.is_valid() {
        Some(func.inst_links[id.index()].block)
    } else {
        None
    }
}

fn f64_const_bytes(func: &Function, v: ValueId) -> Option<[u8; 8]> {
    let m = func.value_meta(v)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(m.def as usize)?;
    match inst.op {
        Opcode::ConstZero => Some([0u8; 8]),
        Opcode::ConstFloat => match func.aux_consts.get(inst.ops_start as usize) {
            Some(ConstData::Float(bits)) => Some((*bits as u64).to_le_bytes()),
            _ => None,
        },
        _ => None,
    }
}

fn match_pack_insert(func: &Function, bb: BlockId, inst: Inst) -> Option<(ValueId, ValueId)> {
    if inst.op != Opcode::VecInsertLane
        || inst.aux != 1
        || inst.flags != InstFlags::NONE
        || func.value_type(inst.result) != Some(TypeId::V128_F64)
    {
        return None;
    }
    let &[vec_raw, v1_raw] = func.inst_raw_operands(&inst) else {
        return None;
    };
    let (_, splat) = def_inst_in_block(func, bb, ValueId::new(vec_raw))?;
    if splat.op != Opcode::VecSplat || splat.flags != InstFlags::NONE {
        return None;
    }
    let &[v0_raw] = func.inst_raw_operands(&splat) else {
        return None;
    };
    let (v0, v1) = (ValueId::new(v0_raw), ValueId::new(v1_raw));
    (func.value_type(v0) == Some(TypeId::F64) && func.value_type(v1) == Some(TypeId::F64))
        .then_some((v0, v1))
}

/// Finds the outermost enclosing loop preheader where all values in `deps` dominate it.
fn hoist_block_for_invariant(
    func: &Function,
    bb: BlockId,
    deps: &[ValueId],
    dom: &DomTree,
    loops: &LoopForest,
) -> Option<BlockId> {
    if deps.iter().any(|&v| def_block(func, v) == Some(bb)) {
        return None;
    }
    let mut cur_lp = loops.loop_of(bb)?;
    let mut best: Option<BlockId> = None;
    loop {
        let lp = &loops.loops[cur_lp.index()];
        let h = lp.header;
        let preds: Vec<BlockId> = func
            .block_preds(h)
            .iter()
            .copied()
            .filter(|p| !lp.blocks.contains(p))
            .collect();
        if preds.len() == 1 {
            let pre = preds[0];
            let pre_b = &func.blocks[pre.index()];
            let term_ok = pre_b.last_inst.is_valid()
                && matches!(
                    func.insts[pre_b.last_inst.index()].op,
                    Opcode::Jump | Opcode::Branch
                );
            if term_ok
                && !pre_b.cold
                && !pre_b.region.is_valid()
                && dom.dominates(pre, bb)
                && deps
                    .iter()
                    .all(|&v| def_block(func, v).is_some_and(|db| dom.dominates(db, pre)))
            {
                best = Some(pre);
            }
        }
        let Some(parent) = lp.parent else { break };
        cur_lp = parent;
    }
    best
}

struct DagBuilder<'a> {
    func: &'a Function,
    bb: BlockId,
    seed_pos: usize,
    seed_val: ValueId,
    inst_pos: &'a FxHashMap<InstId, usize>,
    existing_packs: &'a FxHashMap<(ValueId, ValueId), (ValueId, usize)>,
    nodes: Vec<DagNode>,
    node_vals: Vec<(ValueId, ValueId)>,
    memo: FxHashMap<(ValueId, ValueId), usize>,
    aborted: bool,
}

impl<'a> DagBuilder<'a> {
    fn pos_of(&self, v: ValueId) -> Option<usize> {
        let (id, _) = def_inst_in_block(self.func, self.bb, v)?;
        self.inst_pos.get(&id).copied()
    }

    fn build(&mut self, v0: ValueId, v1: ValueId, depth: usize) -> Option<usize> {
        if self.aborted || depth > MAX_DEPTH || self.nodes.len() >= MAX_NODES {
            self.aborted = true;
            return None;
        }
        if let Some(&idx) = self.memo.get(&(v0, v1)) {
            return Some(idx);
        }
        if self.func.value_type(v0) != Some(TypeId::F64)
            || self.func.value_type(v1) != Some(TypeId::F64)
        {
            return None;
        }
        let node = if v0 == v1 {
            DagNode::Splat(v0)
        } else if let (Some(b0), Some(b1)) =
            (f64_const_bytes(self.func, v0), f64_const_bytes(self.func, v1))
        {
            let mut bytes = [0u8; 16];
            bytes[..8].copy_from_slice(&b0);
            bytes[8..].copy_from_slice(&b1);
            DagNode::ConstVec(bytes)
        } else if let Some(&(vec_v, p)) = self.existing_packs.get(&(v0, v1))
            && p < self.seed_pos
            && vec_v != self.seed_val
        {
            DagNode::ReuseVec(vec_v)
        } else if let Some(vec_v) = self.match_extract_pair(v0, v1) {
            DagNode::ReuseVec(vec_v)
        } else if let Some(n) = self.try_match_op(v0, v1, depth) {
            n
        } else {
            if self.pos_of(v0).is_some_and(|p| p >= self.seed_pos)
                || self.pos_of(v1).is_some_and(|p| p >= self.seed_pos)
            {
                return None;
            }
            DagNode::Pack(v0, v1)
        };
        if self.nodes.len() >= MAX_NODES {
            self.aborted = true;
            return None;
        }
        let idx = self.nodes.len();
        self.nodes.push(node);
        self.node_vals.push((v0, v1));
        self.memo.insert((v0, v1), idx);
        Some(idx)
    }

    fn match_extract_pair(&self, v0: ValueId, v1: ValueId) -> Option<ValueId> {
        let (_, i0) = def_inst_in_block(self.func, self.bb, v0)?;
        let (_, i1) = def_inst_in_block(self.func, self.bb, v1)?;
        if i0.op == Opcode::VecExtractLane
            && i1.op == Opcode::VecExtractLane
            && i0.aux == 0
            && i1.aux == 1
        {
            let &[s0] = self.func.inst_raw_operands(&i0) else {
                return None;
            };
            let &[s1] = self.func.inst_raw_operands(&i1) else {
                return None;
            };
            let sv = ValueId::new(s0);
            if s0 == s1
                && self.func.value_type(sv) == Some(TypeId::V128_F64)
                && self.pos_of(sv).is_none_or(|p| p < self.seed_pos)
                && sv != self.seed_val
            {
                return Some(sv);
            }
        }
        None
    }

    fn try_match_op(&mut self, v0: ValueId, v1: ValueId, depth: usize) -> Option<DagNode> {
        let (id0, i0) = def_inst_in_block(self.func, self.bb, v0)?;
        let (id1, i1) = def_inst_in_block(self.func, self.bb, v1)?;
        if self.inst_pos.get(&id0).copied().unwrap_or(usize::MAX) >= self.seed_pos
            || self.inst_pos.get(&id1).copied().unwrap_or(usize::MAX) >= self.seed_pos
            || i0.op != i1.op
            || i0.flags != InstFlags::NONE
            || i1.flags != InstFlags::NONE
        {
            return None;
        }
        let ops0 = self.func.inst_raw_operands(&i0);
        let ops1 = self.func.inst_raw_operands(&i1);
        match i0.op {
            Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::FDiv
                if ops0.len() >= 2 && ops1.len() >= 2 =>
            {
                let lhs = self.build(ValueId::new(ops0[0]), ValueId::new(ops1[0]), depth + 1)?;
                let rhs = self.build(ValueId::new(ops0[1]), ValueId::new(ops1[1]), depth + 1)?;
                Some(DagNode::BinOp(i0.op, lhs, rhs))
            }
            Opcode::FNeg | Opcode::FAbs | Opcode::FSqrt
                if !ops0.is_empty() && !ops1.is_empty() =>
            {
                let src = self.build(ValueId::new(ops0[0]), ValueId::new(ops1[0]), depth + 1)?;
                Some(DagNode::UnOp(i0.op, src))
            }
            Opcode::Select if ops0.len() >= 3 && ops1.len() >= 3 => {
                let c0 = ValueId::new(ops0[0]);
                let c1 = ValueId::new(ops1[0]);
                if c0 == c1 {
                    if self.pos_of(c0).is_some_and(|p| p >= self.seed_pos) {
                        return None;
                    }
                    let tv = self.build(ValueId::new(ops0[1]), ValueId::new(ops1[1]), depth + 1)?;
                    let fv = self.build(ValueId::new(ops0[2]), ValueId::new(ops1[2]), depth + 1)?;
                    return Some(DagNode::SelectSameCond { cond: c0, tv, fv });
                }
                let (cid0, ci0) = def_inst_in_block(self.func, self.bb, c0)?;
                let (cid1, ci1) = def_inst_in_block(self.func, self.bb, c1)?;
                if ci0.op == Opcode::FCmp
                    && ci1.op == Opcode::FCmp
                    && ci0.aux == ci1.aux
                    && ci0.flags == InstFlags::NONE
                    && ci1.flags == InstFlags::NONE
                    && self.inst_pos.get(&cid0).copied().unwrap_or(usize::MAX) < self.seed_pos
                    && self.inst_pos.get(&cid1).copied().unwrap_or(usize::MAX) < self.seed_pos
                {
                    let pred = FCmpPred::from_u16(ci0.aux)?;
                    let co0 = self.func.inst_raw_operands(&ci0);
                    let co1 = self.func.inst_raw_operands(&ci1);
                    if co0.len() >= 2
                        && co1.len() >= 2
                        && self.func.value_type(ValueId::new(co0[0])) == Some(TypeId::F64)
                        && self.func.value_type(ValueId::new(co1[0])) == Some(TypeId::F64)
                    {
                        let ca =
                            self.build(ValueId::new(co0[0]), ValueId::new(co1[0]), depth + 1)?;
                        let cb =
                            self.build(ValueId::new(co0[1]), ValueId::new(co1[1]), depth + 1)?;
                        let tv =
                            self.build(ValueId::new(ops0[1]), ValueId::new(ops1[1]), depth + 1)?;
                        let fv =
                            self.build(ValueId::new(ops0[2]), ValueId::new(ops1[2]), depth + 1)?;
                        return Some(DagNode::SelectFCmp {
                            pred,
                            ca,
                            cb,
                            tv,
                            fv,
                        });
                    }
                }
                None
            }
            _ => None,
        }
    }
}

/// If `cond` is `ICmp(Eq, bit01, 1)` or `ICmp(Ne, bit01, 0)` where `bit01 = And(_, 1)` (`i64`),
/// returns `Some(bit01)` so `Sub(0, bit01)` produces the all-1s/all-0s `i64` mask directly.
fn direct_zero_one_bit_i64(func: &Function, bb: BlockId, cond: ValueId) -> Option<ValueId> {
    let (_, ci) = def_inst_in_block(func, bb, cond)?;
    if ci.op != Opcode::ICmp || ci.flags != InstFlags::NONE {
        return None;
    }
    let pred = ICmpPred::from_u16(ci.aux)?;
    let &[a_raw, b_raw] = func.inst_raw_operands(&ci) else {
        return None;
    };
    let (a, b) = (ValueId::new(a_raw), ValueId::new(b_raw));
    let (bit_v, rhs) = if const_int_of(func, b).is_some() {
        (a, b)
    } else if const_int_of(func, a).is_some() {
        (b, a)
    } else {
        return None;
    };
    let want = match pred {
        ICmpPred::Eq => 1u128,
        ICmpPred::Ne => 0u128,
        _ => return None,
    };
    if const_int_of(func, rhs) != Some((want, 64)) || func.value_type(bit_v) != Some(TypeId::I64) {
        return None;
    }
    let (_, ai) = def_inst_in_block(func, bb, bit_v)?;
    if ai.op != Opcode::And || ai.flags != InstFlags::NONE {
        return None;
    }
    let &[aa, ab] = func.inst_raw_operands(&ai) else {
        return None;
    };
    (const_int_of(func, ValueId::new(ab)) == Some((1, 64))
        || const_int_of(func, ValueId::new(aa)) == Some((1, 64)))
    .then_some(bit_v)
}

fn push_before(
    func: &mut Function,
    pos: InstId,
    op: Opcode,
    ty: TypeId,
    args: &[u32],
    aux: u16,
) -> (InstId, ValueId) {
    let (ops_start, ops_len) = func.push_operands(args);
    let result = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::NONE);
    let id = func.insert_inst_before(
        pos,
        Inst {
            op,
            flags: InstFlags::NONE,
            aux,
            result,
            ops_start,
            ops_len,
        },
    );
    (id, result)
}

fn push_const_vec_before(func: &mut Function, pos: InstId, bytes: [u8; 16]) -> (InstId, ValueId) {
    let idx = func.aux_consts.len() as u32;
    let mut storage = [0u8; 64];
    storage[..16].copy_from_slice(&bytes);
    func.aux_consts.push(ConstData::Vec {
        bytes: storage,
        len: 16,
    });
    let result = func.alloc_value(func.insts.len() as u32, TypeId::V128_F64, ValueFlags::CONST);
    let id = func.insert_inst_before(
        pos,
        Inst {
            op: Opcode::ConstVec,
            flags: InstFlags::NONE,
            aux: 0,
            result,
            ops_start: idx,
            ops_len: 0,
        },
    );
    (id, result)
}

fn vectorize_block_dags(
    func: &mut Function,
    bb: BlockId,
    dom: &DomTree,
    loops: &LoopForest,
) -> bool {
    let mut changed = false;
    let mut handled_seeds: FxHashSet<InstId> = FxHashSet::default();

    // Repeat up to 6 times in case a block has multiple disjoint or chained DAGs.
    for _ in 0..6 {
        let use_counts = value_use_counts(func);
        let block_insts: Vec<InstId> = func.block_insts(bb).collect();
        let mut inst_pos: FxHashMap<InstId, usize> = FxHashMap::default();
        let mut existing_packs: FxHashMap<(ValueId, ValueId), (ValueId, usize)> =
            FxHashMap::default();
        let mut seeds: Vec<(usize, SeedKind, ValueId, ValueId)> = Vec::new();

        for (pos, &id) in block_insts.iter().enumerate() {
            inst_pos.insert(id, pos);
            let inst = func.insts[id.index()];
            if let Some((v0, v1)) = match_pack_insert(func, bb, inst) {
                existing_packs.entry((v0, v1)).or_insert((inst.result, pos));
                if !handled_seeds.contains(&id) {
                    seeds.push((
                        pos,
                        SeedKind::PackInsert {
                            insert_id: id,
                            insert_val: inst.result,
                        },
                        v0,
                        v1,
                    ));
                }
            } else if inst.op == Opcode::FCmp
                && inst.flags == InstFlags::NONE
                && !handled_seeds.contains(&id)
            {
                let ops = func.inst_raw_operands(&inst);
                if ops.len() >= 2 {
                    let (v0, v1) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                    if v0 != v1
                        && func.value_type(v0) == Some(TypeId::F64)
                        && func.value_type(v1) == Some(TypeId::F64)
                        && def_inst_in_block(func, bb, v0).is_some()
                        && def_inst_in_block(func, bb, v1).is_some()
                    {
                        seeds.push((pos, SeedKind::FCmpRoot { cmp_id: id }, v0, v1));
                    }
                }
            }
        }

        // Process bottom-up so super-DAGs (e.g. `(-y0*y0, -y1*y1)`) absorb earlier sub-packs `(y0, y1)`.
        let mut did_one = false;
        for (seed_pos, kind, v0, v1) in seeds.into_iter().rev() {
            let seed_id = match kind {
                SeedKind::PackInsert { insert_id, .. } => insert_id,
                SeedKind::FCmpRoot { cmp_id } => cmp_id,
            };
            if handled_seeds.contains(&seed_id) {
                continue;
            }
            let seed_val = match kind {
                SeedKind::PackInsert { insert_val, .. } => insert_val,
                SeedKind::FCmpRoot { .. } => ValueId::INVALID,
            };

            let mut builder = DagBuilder {
                func,
                bb,
                seed_pos,
                seed_val,
                inst_pos: &inst_pos,
                existing_packs: &existing_packs,
                nodes: Vec::new(),
                node_vals: Vec::new(),
                memo: FxHashMap::default(),
                aborted: false,
            };
            let Some(root_idx) = builder.build(v0, v1, 0) else {
                continue;
            };
            let DagBuilder {
                nodes,
                node_vals,
                memo,
                aborted,
                ..
            } = builder;
            if aborted {
                continue;
            }
            // Verify zero external-use duplication: every scalar pair vectorized by an interior
            // node must become dead once the root seed switches to the vector result.
            let mut dag_insts: FxHashSet<InstId> = FxHashSet::default();
            let mut interior_vals: Vec<ValueId> = Vec::new();
            let mut vec_ops = 0usize;
            let mut in_block_packs = 0usize;
            for (i, node) in nodes.iter().enumerate() {
                match node {
                    DagNode::BinOp(..)
                    | DagNode::UnOp(..)
                    | DagNode::SelectSameCond { .. }
                    | DagNode::SelectFCmp { .. } => {
                        vec_ops += 1;
                        let (s0, s1) = node_vals[i];
                        interior_vals.push(s0);
                        interior_vals.push(s1);
                        if let Some((id0, i0)) = def_inst_in_block(func, bb, s0) {
                            dag_insts.insert(id0);
                            if matches!(node, DagNode::SelectFCmp { .. })
                                && let Some(&c0) = func.inst_raw_operands(&i0).first()
                                && let Some((cid0, _)) = def_inst_in_block(func, bb, ValueId::new(c0))
                            {
                                dag_insts.insert(cid0);
                            }
                        }
                        if let Some((id1, i1)) = def_inst_in_block(func, bb, s1) {
                            dag_insts.insert(id1);
                            if matches!(node, DagNode::SelectFCmp { .. })
                                && let Some(&c1) = func.inst_raw_operands(&i1).first()
                                && let Some((cid1, _)) = def_inst_in_block(func, bb, ValueId::new(c1))
                            {
                                dag_insts.insert(cid1);
                            }
                        }
                    }
                    DagNode::Pack(a, b) => {
                        if def_block(func, *a) == Some(bb) || def_block(func, *b) == Some(bb) {
                            in_block_packs += 1;
                        }
                    }
                    DagNode::Splat(_) | DagNode::ConstVec(_) | DagNode::ReuseVec(_) => {}
                }
            }
            let mut internal_uses: FxHashMap<ValueId, u32> = FxHashMap::default();
            for &id in &dag_insts {
                for_each_inst_value_use(func, &func.insts[id.index()], |u| {
                    *internal_uses.entry(u).or_insert(0) += 1;
                });
            }
            match kind {
                SeedKind::PackInsert { insert_id, .. } => {
                    let ins = func.insts[insert_id.index()];
                    let ops = func.inst_raw_operands(&ins);
                    if let Some((sp_id, _)) = def_inst_in_block(func, bb, ValueId::new(ops[0])) {
                        *internal_uses.entry(v0).or_insert(0) += 1;
                        let _ = sp_id;
                    }
                    *internal_uses.entry(v1).or_insert(0) += 1;
                }
                SeedKind::FCmpRoot { .. } => {
                    *internal_uses.entry(v0).or_insert(0) += 1;
                    *internal_uses.entry(v1).or_insert(0) += 1;
                }
            }
            let all_interior_dead = interior_vals.iter().all(|&v| {
                let total = use_counts.get(v.index()).copied().unwrap_or(0);
                let internal = internal_uses.get(&v).copied().unwrap_or(0);
                total <= internal
            });
            let profitable = all_interior_dead
                && match kind {
                    SeedKind::PackInsert { .. } => {
                        (vec_ops >= 3 && vec_ops > in_block_packs * 2)
                            || (vec_ops >= 2 && in_block_packs == 0)
                    }
                    SeedKind::FCmpRoot { .. } => vec_ops >= 6 && vec_ops > in_block_packs * 2 + 2,
                };
            if !profitable {
                continue;
            }

            // Compute earliest legal insertion anchor in `bb` for every in-block node:
            // `node_anchor[i]` = `None` (hoisted/outside `bb`) or `Some(pos)` (must emit after `block_insts[pos]`).
            let mut node_anchor: Vec<Option<usize>> = vec![None; nodes.len()];
            let dep_pos = |v: ValueId| -> Option<usize> {
                def_inst_in_block(func, bb, v).and_then(|(id, _)| inst_pos.get(&id).copied())
            };
            let merge_anc = |a: Option<usize>, b: Option<usize>| match (a, b) {
                (Some(x), Some(y)) => Some(x.max(y)),
                (Some(x), None) | (None, Some(x)) => Some(x),
                (None, None) => None,
            };
            for (i, node) in nodes.iter().enumerate() {
                node_anchor[i] = match *node {
                    DagNode::Splat(v) => dep_pos(v),
                    DagNode::ConstVec(_) => None,
                    DagNode::ReuseVec(v) => dep_pos(v),
                    DagNode::Pack(a, b) => merge_anc(dep_pos(a), dep_pos(b)),
                    DagNode::UnOp(_, s) => node_anchor[s],
                    DagNode::BinOp(_, l, r) => merge_anc(node_anchor[l], node_anchor[r]),
                    DagNode::SelectSameCond { cond, tv, fv } => {
                        let c_pos = direct_zero_one_bit_i64(func, bb, cond)
                            .and_then(dep_pos)
                            .or_else(|| dep_pos(cond));
                        merge_anc(c_pos, merge_anc(node_anchor[tv], node_anchor[fv]))
                    }
                    DagNode::SelectFCmp { ca, cb, tv, fv, .. } => merge_anc(
                        merge_anc(node_anchor[ca], node_anchor[cb]),
                        merge_anc(node_anchor[tv], node_anchor[fv]),
                    ),
                };
            }

            // Emit nodes in topological order (`0..nodes.len()` is already post-order!).
            // Leaves (`ConstVec`/`Splat`/`Pack`) with all-invariant deps hoist to their outermost
            // valid loop preheader; in-block operations always emit inside `bb` after all Phis and
            // immediately after their latest in-block dependency (`block_insts[p + 1]`).
            let first_non_phi = first_non_phi_inst(func, bb).unwrap_or(block_insts[seed_pos]);
            let first_non_phi_pos = block_insts
                .iter()
                .position(|&id| id == first_non_phi)
                .unwrap_or(0);
            let in_bb_pos = |anc: Option<usize>| -> InstId {
                match anc {
                    Some(p) if p + 1 > first_non_phi_pos => block_insts[p + 1],
                    _ => first_non_phi,
                }
            };
            let mut emitted: Vec<ValueId> = vec![ValueId::INVALID; nodes.len()];
            let mut mask_cache: FxHashMap<ValueId, ValueId> = FxHashMap::default();

            for (i, node) in nodes.iter().enumerate() {
                let leaf_pos = |f: &Function, anc: Option<usize>, deps: &[ValueId]| -> InstId {
                    if anc.is_some() {
                        in_bb_pos(anc)
                    } else if let Some(pre) = hoist_block_for_invariant(f, bb, deps, dom, loops) {
                        f.blocks[pre.index()].last_inst
                    } else {
                        first_non_phi
                    }
                };
                let val = match *node {
                    DagNode::ReuseVec(v) => v,
                    DagNode::ConstVec(bytes) => {
                        let pos = leaf_pos(func, None, &[]);
                        push_const_vec_before(func, pos, bytes).1
                    }
                    DagNode::Splat(v) => {
                        let pos = leaf_pos(func, node_anchor[i], &[v]);
                        push_before(func, pos, Opcode::VecSplat, TypeId::V128_F64, &[v.raw()], 0).1
                    }
                    DagNode::Pack(a, b) => {
                        let pos = leaf_pos(func, node_anchor[i], &[a, b]);
                        let (_, sp) = push_before(
                            func,
                            pos,
                            Opcode::VecSplat,
                            TypeId::V128_F64,
                            &[a.raw()],
                            0,
                        );
                        push_before(
                            func,
                            pos,
                            Opcode::VecInsertLane,
                            TypeId::V128_F64,
                            &[sp.raw(), b.raw()],
                            1,
                        )
                        .1
                    }
                    DagNode::UnOp(op, s) => {
                        let pos = in_bb_pos(node_anchor[i]);
                        push_before(func, pos, op, TypeId::V128_F64, &[emitted[s].raw()], 0).1
                    }
                    DagNode::BinOp(op, l, r) => {
                        let pos = in_bb_pos(node_anchor[i]);
                        push_before(
                            func,
                            pos,
                            op,
                            TypeId::V128_F64,
                            &[emitted[l].raw(), emitted[r].raw()],
                            0,
                        )
                        .1
                    }
                    DagNode::SelectSameCond { cond, tv, fv } => {
                        let pos = in_bb_pos(node_anchor[i]);
                        let mask_v = if let Some(&cached) = mask_cache.get(&cond) {
                            cached
                        } else {
                            let bit_i64 = if let Some(b01) = direct_zero_one_bit_i64(func, bb, cond)
                            {
                                b01
                            } else {
                                push_before(func, pos, Opcode::ZExt, TypeId::I64, &[cond.raw()], 0)
                                    .1
                            };
                            let (_, neg) = push_before(
                                func,
                                pos,
                                Opcode::Neg,
                                TypeId::I64,
                                &[bit_i64.raw()],
                                0,
                            );
                            let (_, mv) = push_before(
                                func,
                                pos,
                                Opcode::VecSplat,
                                TypeId::V128_I64,
                                &[neg.raw()],
                                0,
                            );
                            mask_cache.insert(cond, mv);
                            mv
                        };
                        push_before(
                            func,
                            pos,
                            Opcode::VecSelect,
                            TypeId::V128_F64,
                            &[mask_v.raw(), emitted[tv].raw(), emitted[fv].raw()],
                            0,
                        )
                        .1
                    }
                    DagNode::SelectFCmp {
                        pred,
                        ca,
                        cb,
                        tv,
                        fv,
                    } => {
                        let pos = in_bb_pos(node_anchor[i]);
                        let (_, mask_v) = push_before(
                            func,
                            pos,
                            Opcode::FCmp,
                            TypeId::V128_I64,
                            &[emitted[ca].raw(), emitted[cb].raw()],
                            pred as u16,
                        );
                        push_before(
                            func,
                            pos,
                            Opcode::VecSelect,
                            TypeId::V128_F64,
                            &[mask_v.raw(), emitted[tv].raw(), emitted[fv].raw()],
                            0,
                        )
                        .1
                    }
                };
                emitted[i] = val;
            }

            let root_vec = emitted[root_idx];
            match kind {
                SeedKind::PackInsert {
                    insert_id,
                    insert_val,
                } => {
                    let mut repl: FxHashMap<ValueId, ValueId> = FxHashMap::default();
                    repl.insert(insert_val, root_vec);
                    handled_seeds.insert(insert_id);
                    // Also absorb any other `VecInsertLane(VecSplat(a), 1, b)` in `bb` whose
                    // `(a, b)` pair is already computed in `memo` before that insert!
                    for (pos, &id) in block_insts.iter().enumerate() {
                        if id == insert_id {
                            continue;
                        }
                        let inst = func.insts[id.index()];
                        if let Some((pa, pb)) = match_pack_insert(func, bb, inst)
                            && let Some(&nidx) = memo.get(&(pa, pb))
                            && node_anchor[nidx].is_none_or(|ap| ap < pos)
                        {
                            repl.insert(inst.result, emitted[nidx]);
                            handled_seeds.insert(id);
                        }
                    }
                    crate::passes::util::batch_replace_uses(func, &repl);
                    // Unlink the replaced pack insert + its dead splat + dead interior scalar ops
                    // immediately so earlier chained pack seeds in `bb` see exact remaining uses.
                    let mut dead: Vec<InstId> = dag_insts.into_iter().collect();
                    let sp_val = ValueId::new(func.inst_raw_operands(&func.insts[insert_id.index()])[0]);
                    dead.push(insert_id);
                    if let Some((sp_id, _)) = def_inst_in_block(func, bb, sp_val)
                        && use_counts.get(sp_val.index()).copied().unwrap_or(2) <= 1
                    {
                        dead.push(sp_id);
                    }
                    batch_unlink_insts_clean(func, &dead);
                }
                SeedKind::FCmpRoot { cmp_id } => {
                    let (_, ex0) = push_before(
                        func,
                        cmp_id,
                        Opcode::VecExtractLane,
                        TypeId::F64,
                        &[root_vec.raw()],
                        0,
                    );
                    let (_, ex1) = push_before(
                        func,
                        cmp_id,
                        Opcode::VecExtractLane,
                        TypeId::F64,
                        &[root_vec.raw()],
                        1,
                    );
                    replace_use_in_inst(func, cmp_id, v0, ex0);
                    replace_use_in_inst(func, cmp_id, v1, ex1);
                    handled_seeds.insert(cmp_id);
                    let dead: Vec<InstId> = dag_insts.into_iter().collect();
                    batch_unlink_insts_clean(func, &dead);
                }
            }
            changed = true;
            did_one = true;
            break;
        }
        if !did_one {
            break;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::DseAdcePass;
    use crate::pipeline::{FunctionPass, OptPipelineConfig};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::OptLevel;

    #[test]
    fn packs_shared_select_fcmp_dag_and_absorbs_intermediate_pack() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "clamp_pair",
            vec![TypeId::F64, TypeId::F64, TypeId::F64],
            vec![TypeId::F64],
            CallingConv::C,
        );
        {
            let mut b = mb.build_function(fid);
            let entry = b.create_block();
            b.switch_to_block(entry);
            let (x0, x1, lim) = (b.param(0), b.param(1), b.param(2));
            let c2 = b.const_float_bits(TypeId::F64, u128::from(2.0f64.to_bits()));
            let mut lanes = [x0, x1];
            for v in &mut lanes {
                let s = b.binop(Opcode::FMul, InstFlags::NONE, *v, c2);
                let gt = b.fcmp(FCmpPred::Ogt, s, lim);
                let sub = b.binop(Opcode::FSub, InstFlags::NONE, s, lim);
                let c = b.select(gt, sub, s);
                let lt = b.fcmp(FCmpPred::Olt, c, lim);
                let add = b.binop(Opcode::FAdd, InstFlags::NONE, c, lim);
                *v = b.select(lt, add, c);
            }
            let n0 = b.unop(Opcode::FNeg, InstFlags::NONE, lanes[0]);
            let sq0 = b.binop(Opcode::FMul, InstFlags::NONE, n0, lanes[0]);
            let n1 = b.unop(Opcode::FNeg, InstFlags::NONE, lanes[1]);
            let sq1 = b.binop(Opcode::FMul, InstFlags::NONE, n1, lanes[1]);
            let sp_y = b.vec_splat(lanes[0], TypeId::V128_F64);
            let py = b.vec_insert_lane(sp_y, 1, lanes[1]);
            let sp_s = b.vec_splat(sq0, TypeId::V128_F64);
            let ps = b.vec_insert_lane(sp_s, 1, sq1);
            let sum_v = b.binop(Opcode::FAdd, InstFlags::NONE, py, ps);
            let e0 = b.vec_extract_lane(sum_v, 0);
            let e1 = b.vec_extract_lane(sum_v, 1);
            let out = b.binop(Opcode::FAdd, InstFlags::NONE, e0, e1);
            b.ret(&[out]);
            b.finish();
        }
        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        let mut ac = FunctionAnalysisCache::new();
        assert!(pack_fp_dags(
            after.defined_func_mut(fid).unwrap(),
            None,
            &mut ac,
            target
        ));
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        DseAdcePass
            .run(after.defined_func_mut(fid).unwrap(), None, &cfg, &mut ac)
            .unwrap();
        verify_module(&after).unwrap();
        let f = after.defined_func(fid).unwrap();
        assert!(
            f.insts
                .iter()
                .any(|i| i.op == Opcode::VecSelect && f.value_type(i.result) == Some(TypeId::V128_F64)),
            "expected V128_F64 VecSelect from clamp DAG"
        );
        for (a, b_v, l) in [(1.5, -0.7, 2.0), (4.0, 0.25, 1.0), (f64::NAN, 1.0, 0.5)] {
            let args = [
                InterpValue::f64(a),
                InterpValue::f64(b_v),
                InterpValue::f64(l),
            ];
            crate::fuzz::diff_check_module(&before, &after, fid, &args, InterpConfig::default())
                .unwrap();
        }
    }

    #[test]
    fn packs_isomorphic_fcmp_same_cond_select_chain() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "nb_pair",
            vec![TypeId::I64, TypeId::F64, TypeId::F64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        {
            let mut b = mb.build_function(fid);
            let entry = b.create_block();
            b.switch_to_block(entry);
            let (bits, mut p0, mut p1) = (b.param(0), b.param(1), b.param(2));
            let c1 = b.const_int(TypeId::I64, 1);
            for k in 0..4u64 {
                let sh = b.const_int(TypeId::I64, u128::from(k));
                let s = b.binop(Opcode::AShr, InstFlags::NONE, bits, sh);
                let bit = b.binop(Opcode::And, InstFlags::NONE, s, c1);
                let cond = b.icmp(ICmpPred::Eq, bit, c1);
                let t0 = b.const_float_bits(TypeId::F64, u128::from((0.7 + k as f64 * 0.03).to_bits()));
                let f0 = b.const_float_bits(TypeId::F64, u128::from((0.3 - k as f64 * 0.03).to_bits()));
                let t1 = b.const_float_bits(TypeId::F64, u128::from((0.4 + k as f64 * 0.02).to_bits()));
                let f1 = b.const_float_bits(TypeId::F64, u128::from((0.6 - k as f64 * 0.02).to_bits()));
                let w0 = b.select(cond, t0, f0);
                p0 = b.binop(Opcode::FMul, InstFlags::NONE, p0, w0);
                let w1 = b.select(cond, t1, f1);
                p1 = b.binop(Opcode::FMul, InstFlags::NONE, p1, w1);
            }
            let gt = b.fcmp(FCmpPred::Ogt, p1, p0);
            let res = b.cast(Opcode::ZExt, gt, TypeId::I64);
            b.ret(&[res]);
            b.finish();
        }
        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        let mut ac = FunctionAnalysisCache::new();
        assert!(pack_fp_dags(
            after.defined_func_mut(fid).unwrap(),
            None,
            &mut ac,
            target
        ));
        verify_module(&after).unwrap();
        for bits in 0..16i64 {
            let args = [
                InterpValue::i64(bits),
                InterpValue::f64(0.5),
                InterpValue::f64(0.5),
            ];
            crate::fuzz::diff_check_module(&before, &after, fid, &args, InterpConfig::default())
                .unwrap();
        }
    }
}
