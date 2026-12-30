//! Machine CFG construction: reachability, critical-edge splitting, reverse
//! post-order numbering and a dominator-based loop-depth estimate that tolerates
//! irreducible control flow (retreating edges whose target does not dominate the
//! source simply do not form a loop).

use wz_ir::{BlockId, ConstData, Function, ICmpPred, Opcode, TypeId, ValueFlags, ValueId};
use wz_target::OptLevel;

use crate::{CodegenError, FxHashMap, detours};

mod cold_layout;
mod dispatch;

// In a nested traversal, prefer the off-diagonal path when the inner
// induction variable is compared to an outer phi. Require one outer
// element per step, including strides folded into the IV by strength reduction.
fn counter_edge_weights(f: &Function, bb: BlockId, cond: u32) -> Option<(u32, u32)> {
    use wz_ir::{ConstData, ICmpPred, ValueFlags, ValueId};
    let definition = |v| {
        let m = f.value_meta(v)?;
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        Some((f.insts[m.def as usize], f.inst_links[m.def as usize].block))
    };
    let (cmp, _) = definition(ValueId::new(cond))?;
    if cmp.op != Opcode::ICmp {
        return None;
    }
    let weights = match ICmpPred::from_u16(cmp.aux)? {
        ICmpPred::Eq => (1, 16),
        ICmpPred::Ne => (16, 1),
        _ => return None,
    };
    let &[lhs, rhs] = f.inst_raw_operands(&cmp) else {
        return None;
    };
    // Arrays of records often compare element offsets after applying
    // the same constant stride to each counter. Look through that scale
    // for layout only. Never change the comparison itself.
    let scaled = |raw| {
        let (op, block) = definition(ValueId::new(raw))?;
        if op.op != Opcode::Shl {
            return Some((op, block, 0));
        }
        let &[v, k] = f.inst_raw_operands(&op) else {
            return None;
        };
        let (amount, _) = definition(ValueId::new(k))?;
        if amount.op != Opcode::ConstInt {
            return None;
        }
        let ConstData::Int(n @ 1..=8) = *f.aux_consts.get(amount.ops_start as usize)? else {
            return None;
        };
        let (phi, block) = definition(ValueId::new(v))?;
        Some((phi, block, n))
    };
    let (a, x, ax) = scaled(lhs)?;
    let (b, y, by) = scaled(rhs)?;
    if x == y || (x != bb && y != bb) || a.op != Opcode::Phi || b.op != Opcode::Phi {
        return None;
    }
    let (iv, inner, outer) = if x == bb { (a, ax, by) } else { (b, by, ax) };
    // A remaining left shift scales the increment as well as the index.
    let step = 1u128 << outer.checked_sub(inner)?;
    let mut inc = false;
    let mut init = false;
    if f.inst_raw_operands(&iv).len() != 4 {
        return None;
    }
    for (_, v) in f.phi_incomings(&iv) {
        let (op, _) = definition(v)?;
        match op.op {
            Opcode::ConstInt | Opcode::ConstZero => init = true,
            Opcode::Add => {
                let &[i, k] = f.inst_raw_operands(&op) else { return None };
                let (delta, _) = definition(ValueId::new(k))?;
                inc = i == iv.result.raw()
                    && delta.op == Opcode::ConstInt
                    && matches!(f.aux_consts.get(delta.ops_start as usize), Some(ConstData::Int(n)) if *n == step);
            }
            _ => return None,
        }
    }
    (init && inc).then_some(weights)
}

/// Static branch-weight fallback for unweighted non-loop diamond branches comparing
/// a wide integer (`I64`) against `0` (`x != 0` likely) or an unsigned upper bound
/// `>= 0x7ff` (`x < bound` likely, e.g. IEEE-754 finite-exponent guards).
fn static_icmp_branch_weight(f: &Function, cond_raw: u32) -> Option<(u32, u32)> {
    let cond = ValueId::new(cond_raw);
    let meta = f.value_meta(cond)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = f.insts.get(meta.def as usize)?;
    if inst.op != Opcode::ICmp {
        return None;
    }
    let ops = f.inst_raw_operands(inst);
    if ops.len() < 2 {
        return None;
    }
    let pred = ICmpPred::from_u16(inst.aux)?;
    let const_u64 = |v: ValueId| -> Option<(u64, u8)> {
        let vm = f.value_meta(v)?;
        if vm.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let bits = vm.ty.int_bits()?;
        let di = f.insts.get(vm.def as usize)?;
        match di.op {
            Opcode::ConstZero => Some((0, bits)),
            Opcode::ConstInt => match f.aux_consts.get(di.ops_start as usize) {
                Some(&ConstData::Int(c)) => u64::try_from(c).ok().map(|v| (v, bits)),
                _ => None,
            },
            _ => None,
        }
    };
    let lhs = ValueId::new(ops[0]);
    let rhs = ValueId::new(ops[1]);
    let (p, c, bits) = if let Some((c, b)) = const_u64(rhs) {
        (pred, c, b)
    } else if let Some((c, b)) = const_u64(lhs) {
        let swapped = match pred {
            ICmpPred::Eq => ICmpPred::Eq,
            ICmpPred::Ne => ICmpPred::Ne,
            ICmpPred::Ult => ICmpPred::Ugt,
            ICmpPred::Ule => ICmpPred::Uge,
            ICmpPred::Ugt => ICmpPred::Ult,
            ICmpPred::Uge => ICmpPred::Ule,
            _ => return None,
        };
        (swapped, c, b)
    } else {
        return None;
    };
    match (p, c, bits) {
        (ICmpPred::Eq, 0, 64) => Some((37, 63)),
        (ICmpPred::Ne, 0, 64) => Some((63, 37)),
        (ICmpPred::Ult, 0x7ff..=u64::MAX, 32 | 64) => Some((63, 37)),
        (ICmpPred::Uge, 0x7ff..=u64::MAX, 32 | 64) => Some((37, 63)),
        _ => None,
    }
}

/// A pointer that is compared with null usually points somewhere.
fn pointer_branch_weight(f: &Function, cond_raw: u32) -> Option<(u32, u32)> {
    let definition = |v: ValueId| {
        let meta = f.value_meta(v)?;
        (!meta.flags.contains(ValueFlags::IS_PARAM)).then(|| f.insts[meta.def as usize])
    };
    let test = definition(ValueId::new(cond_raw))?;
    if test.op != Opcode::ICmp {
        return None;
    }
    let &[pointer, null] = f.inst_raw_operands(&test) else {
        return None;
    };
    if f.value_type(ValueId::new(pointer)) != Some(TypeId::PTR)
        || definition(ValueId::new(null))?.op != Opcode::ConstZero
    {
        return None;
    }
    match ICmpPred::from_u16(test.aux)? {
        ICmpPred::Eq => Some((24, 40)),
        ICmpPred::Ne => Some((40, 24)),
        _ => None,
    }
}

/// One machine block of the CFG.
#[derive(Clone, Debug)]
pub struct MBlockInfo {
    /// The IR block lowered here (`None` for an edge-split block).
    pub ir: Option<BlockId>,
    pub succs: Vec<u32>,
    pub preds: Vec<u32>,
    pub loop_depth: u32,
    /// `true` if the source IR block (or either endpoint of a split edge) is cold.
    pub cold: bool,
}

/// The machine CFG in reverse post-order (block 0 is the entry).
#[derive(Clone, Debug, Default)]
pub struct MachCfg {
    pub blocks: Vec<MBlockInfo>,
    /// IR block -> machine block (`None` if unreachable).
    pub ir_to_m: Vec<Option<u32>>,
    /// Edge `(ir_from, ir_to)` -> machine block that the branch in `ir_from` targets.
    pub(crate) edge_target: FxHashMap<(u32, u32), u32>,
    /// Reachable IR predecessors of each IR block.
    pub ir_preds: Vec<Vec<BlockId>>,
    /// Immediate dominator of each machine block (empty at `-O0`/`-O1`).
    pub idom: Vec<u32>,
}

/// Reusable per-worker scratch buffers for [`build_with_opt_and_scratch`].
#[derive(Clone, Debug, Default)]
pub struct CfgScratch {
    succs: Vec<Vec<BlockId>>,
    reach: Vec<bool>,
    stack: Vec<BlockId>,
    node_ir: Vec<Option<BlockId>>,
    node_cold: Vec<bool>,
    node_succs: Vec<Vec<usize>>,
    edge_node: FxHashMap<(u32, u32), usize>,
    visited: Vec<bool>,
    post: Vec<usize>,
    dfs_stack: Vec<(usize, usize)>,
    order: Vec<u32>,
    bw_by_ir: FxHashMap<u32, (u32, u32)>,
    edge_weights: FxHashMap<(u32, u32), u32>,
    keep_early: Vec<bool>,
    placed: Vec<bool>,
    new_order: Vec<usize>,
    remap: Vec<u32>,
    block_pool: Vec<MBlockInfo>,
    ir_preds_pool: Vec<Vec<BlockId>>,
}

impl MachCfg {
    /// Returns `true` if machine block `a` dominates machine block `b`.
    pub fn dominates(&self, a: u32, mut b: u32) -> bool {
        if self.idom.is_empty() {
            return a == 0 || a == b;
        }
        loop {
            if a == b {
                return true;
            }
            if b == 0 {
                return false;
            }
            b = self.idom[b as usize];
        }
    }

    /// Returns the deepest common dominator of machine blocks `a` and `b`
    /// (requires valid RPO ordering where `idom[x] < x` for all `x > 0`).
    pub fn common_dominator(&self, mut a: u32, mut b: u32) -> u32 {
        if self.idom.is_empty() {
            return 0;
        }
        while a != b {
            while a > b {
                a = self.idom[a as usize];
            }
            while b > a {
                b = self.idom[b as usize];
            }
        }
        a
    }
}

/// Populates `out` with unique IR successors of `bb` in terminator order (zero allocs when `out` has capacity).
pub fn ir_succs_into(
    f: &Function,
    bb: BlockId,
    out: &mut Vec<BlockId>,
) -> Result<(), CodegenError> {
    out.clear();
    let last = f.blocks[bb.index()].last_inst;
    if last.is_invalid() {
        return Err(CodegenError::new(format!("block {bb:?} has no terminator")));
    }
    let inst = &f.insts[last.index()];
    match inst.op {
        Opcode::Jump | Opcode::Branch | Opcode::Switch | Opcode::InlineAsmBr => {
            f.for_each_terminator_succ(inst, |t| {
                if !out.contains(&t) {
                    out.push(t);
                }
            });
        }
        Opcode::Invoke => {
            f.for_each_terminator_succ(inst, |t| out.push(t));
            if out.len() != 2 || out[0] == out[1] {
                return Err(CodegenError::new(format!(
                    "wz-arm64: invoke in {bb:?} must have distinct normal and unwind destinations"
                )));
            }
        }
        Opcode::Return | Opcode::Unreachable | Opcode::Trap | Opcode::TailCall | Opcode::Resume => {}
        other => {
            return Err(CodegenError::unsupported(other.as_str()));
        }
    }
    Ok(())
}

/// Unique IR successors of `bb` in terminator order.
pub fn ir_succs(f: &Function, bb: BlockId) -> Result<Vec<BlockId>, CodegenError> {
    let mut out = Vec::new();
    ir_succs_into(f, bb, &mut out)?;
    Ok(out)
}

pub fn build(f: &Function) -> Result<MachCfg, CodegenError> {
    build_with_opt(f, OptLevel::Default)
}

pub fn build_with_opts(f: &Function, fast_o0: bool) -> Result<MachCfg, CodegenError> {
    build_with_opt(
        f,
        if fast_o0 {
            OptLevel::None
        } else {
            OptLevel::Default
        },
    )
}

pub fn build_with_opt(f: &Function, opt_level: OptLevel) -> Result<MachCfg, CodegenError> {
    let mut out = MachCfg::default();
    let mut scratch = CfgScratch::default();
    build_with_opt_and_scratch(f, opt_level, &mut out, &mut scratch)?;
    Ok(out)
}

pub fn build_with_opt_and_scratch(
    f: &Function,
    opt_level: OptLevel,
    out: &mut MachCfg,
    scratch: &mut CfgScratch,
) -> Result<(), CodegenError> {
    let fast_o0 = opt_level == OptLevel::None;
    let n = f.blocks.len();
    if n == 0 {
        return Err(CodegenError::new("function has no blocks".into()));
    }

    // Recycle previous `out` inner Vecs back into scratch pools.
    scratch.block_pool.append(&mut out.blocks);
    out.ir_to_m.clear();
    out.edge_target.clear();
    out.idom.clear();

    if scratch.succs.len() < n {
        scratch.succs.resize_with(n, Vec::new);
    }
    scratch.reach.clear();
    scratch.reach.resize(n, false);
    scratch.stack.clear();
    scratch.stack.push(BlockId::new(0));
    scratch.reach[0] = true;
    while let Some(b) = scratch.stack.pop() {
        let bi = b.index();
        ir_succs_into(f, b, &mut scratch.succs[bi])?;
        for &t in &scratch.succs[bi] {
            if t.index() >= n {
                return Err(CodegenError::new(format!("branch to invalid block {t:?}")));
            }
            if !scratch.reach[t.index()] {
                scratch.reach[t.index()] = true;
                scratch.stack.push(t);
            }
        }
    }

    if out.ir_preds.len() < n {
        let need = n - out.ir_preds.len();
        for _ in 0..need {
            out.ir_preds
                .push(scratch.ir_preds_pool.pop().unwrap_or_default());
        }
    } else if out.ir_preds.len() > n {
        scratch.ir_preds_pool.extend(out.ir_preds.drain(n..));
    }
    for preds in &mut out.ir_preds {
        preds.clear();
    }
    for b in 0..n {
        if !scratch.reach[b] {
            continue;
        }
        for &t in &scratch.succs[b] {
            out.ir_preds[t.index()].push(BlockId::from_usize(b));
        }
    }
    if !out.ir_preds[0].is_empty() {
        return Err(CodegenError::new("entry block has predecessors".into()));
    }

    // Graph nodes: IR blocks (0..n) plus split blocks (n..).
    scratch.node_ir.clear();
    scratch.node_ir.reserve(n);
    scratch.node_cold.clear();
    scratch.node_cold.reserve(n);
    for b in 0..n {
        scratch.node_ir.push(Some(BlockId::from_usize(b)));
        let cold = if b == 0 {
            false
        } else if f.blocks[b].cold {
            true
        } else {
            let last = f.blocks[b].last_inst;
            last.is_valid()
                && matches!(
                    f.insts[last.index()].op,
                    Opcode::Unreachable | Opcode::Trap | Opcode::Resume
                )
        };
        scratch.node_cold.push(cold);
    }

    // Index `branch_weights` by IR block id when present so both coldness propagation
    // and hot fallthrough layout can consult them in O(1). Skip completely at `-O0`/`-O1`.
    if !fast_o0 {
        scratch.bw_by_ir.clear();
        for &(bb, tw, fw) in &f.branch_weights {
            scratch.bw_by_ir.insert(bb.raw(), (tw, fw));
        }

        // Propagate coldness across reachable IR blocks (matching wz-x86_64):
        // - Forward: a non-entry block whose every incoming edge is from a cold block, an
        //   `Invoke` unwind edge, or a conditional branch edge with < 1% weight is cold.
        // - Backward: a non-entry block whose every successor is cold always terminates cold.
        let bw_by_ir = &scratch.bw_by_ir;
        let is_cold_branch_edge = |pi: usize, target: usize| -> bool {
            let Some(&(tw, fw)) = bw_by_ir.get(&(pi as u32)) else {
                return false;
            };
            let total = u64::from(tw) + u64::from(fw);
            if total == 0 {
                return false;
            }
            let last = f.blocks[pi].last_inst;
            if !last.is_valid() {
                return false;
            }
            let inst = &f.insts[last.index()];
            if inst.op != Opcode::Branch {
                return false;
            }
            let ops = f.inst_raw_operands(inst);
            if ops.len() < 3 {
                return false;
            }
            let then_idx = BlockId::new(ops[1]).index();
            let else_idx = BlockId::new(ops[2]).index();
            if then_idx == else_idx {
                return false;
            }
            let edge_w = if target == then_idx {
                u64::from(tw)
            } else if target == else_idx {
                u64::from(fw)
            } else {
                return false;
            };
            edge_w.saturating_mul(100) < total
        };

        let mut cold_changed = true;
        while cold_changed {
            cold_changed = false;
            for b in 1..n {
                if !scratch.reach[b] || scratch.node_cold[b] {
                    continue;
                }
                let all_succs_cold = !scratch.succs[b].is_empty()
                    && scratch.succs[b].iter().all(|&s| scratch.node_cold[s.index()]);
                let all_preds_cold = !out.ir_preds[b].is_empty()
                    && out.ir_preds[b].iter().all(|&p| {
                        let pi = p.index();
                        if scratch.node_cold[pi] {
                            return true;
                        }
                        let last = f.blocks[pi].last_inst;
                        if last.is_valid()
                            && f.insts[last.index()].op == Opcode::Invoke
                            && scratch.succs[pi].len() == 2
                            && scratch.succs[pi][1].index() == b
                        {
                            return true;
                        }
                        is_cold_branch_edge(pi, b)
                    });
                if all_succs_cold || all_preds_cold {
                    scratch.node_cold[b] = true;
                    cold_changed = true;
                }
            }
        }
    }

    if scratch.node_succs.len() < n {
        scratch.node_succs.resize_with(n, Vec::new);
    }
    for ns in scratch.node_succs.iter_mut().take(n) {
        ns.clear();
    }
    scratch.edge_node.clear();
    for b in 0..n {
        if !scratch.reach[b] {
            continue;
        }
        let is_asm_br = f.blocks[b].last_inst.is_valid()
            && f.insts[f.blocks[b].last_inst.index()].op == Opcode::InlineAsmBr;
        let multi = scratch.succs[b].len() > 1 || is_asm_br;
        for si in 0..scratch.succs[b].len() {
            let t = scratch.succs[b][si];
            let tgt = if multi && out.ir_preds[t.index()].len() > 1 {
                let id = scratch.node_ir.len();
                scratch.node_ir.push(None);
                let is_cold = scratch.node_cold[b] || scratch.node_cold[t.index()];
                scratch.node_cold.push(is_cold);
                if id < scratch.node_succs.len() {
                    scratch.node_succs[id].clear();
                    scratch.node_succs[id].push(t.index());
                } else {
                    scratch.node_succs.push(vec![t.index()]);
                }
                id
            } else {
                t.index()
            };
            scratch.node_succs[b].push(tgt);
            scratch.edge_node.insert((b as u32, t.raw()), tgt);
        }
    }

    // Reverse post-order by iterative DFS from the entry.
    let total = scratch.node_ir.len();
    scratch.visited.clear();
    scratch.visited.resize(total, false);
    scratch.post.clear();
    if scratch.post.capacity() < total {
        scratch.post.reserve(total - scratch.post.len());
    }
    scratch.dfs_stack.clear();
    scratch.dfs_stack.push((0, 0));
    scratch.visited[0] = true;
    while let Some(&mut (node, ref mut idx)) = scratch.dfs_stack.last_mut() {
        if *idx < scratch.node_succs[node].len() {
            let s = scratch.node_succs[node][*idx];
            *idx += 1;
            if !scratch.visited[s] {
                scratch.visited[s] = true;
                scratch.dfs_stack.push((s, 0));
            }
        } else {
            scratch.post.push(node);
            scratch.dfs_stack.pop();
        }
    }
    scratch.post.reverse();
    scratch.order.clear();
    scratch.order.resize(total, u32::MAX);
    for (i, &node) in scratch.post.iter().enumerate() {
        scratch.order[node] = i as u32;
    }

    out.blocks.reserve(scratch.post.len());
    for &node in &scratch.post {
        let mut blk = scratch.block_pool.pop().unwrap_or_else(|| MBlockInfo {
            ir: None,
            succs: Vec::new(),
            preds: Vec::new(),
            loop_depth: 0,
            cold: false,
        });
        blk.ir = scratch.node_ir[node];
        blk.succs.clear();
        blk.succs
            .extend(scratch.node_succs[node].iter().map(|&s| scratch.order[s]));
        blk.preds.clear();
        blk.loop_depth = 0;
        blk.cold = scratch.node_cold[node];
        out.blocks.push(blk);
    }
    for i in 0..out.blocks.len() {
        for si in 0..out.blocks[i].succs.len() {
            let s = out.blocks[i].succs[si];
            out.blocks[s as usize].preds.push(i as u32);
        }
    }
    if fast_o0 {
        out.ir_to_m.resize(n, None);
        for b in 0..n {
            if scratch.reach[b] {
                out.ir_to_m[b] = Some(scratch.order[b]);
            }
        }
        for (&k, &v) in &scratch.edge_node {
            out.edge_target.insert(k, scratch.order[v]);
        }
        return Ok(());
    }

    let mut idom = dominators(&out.blocks);
    compute_loop_depth_with_idom(&mut out.blocks, &idom);

    let mcount = out.blocks.len();
    scratch.remap.clear();
    scratch.remap.extend(0..mcount as u32);

    // Sink cold blocks that do not dominate any hot block to the end of the function,
    // while keeping any cold predecessor needed to preserve valid RPO (every non-entry block
    // retains at least one strictly earlier predecessor, and every dominator precedes all
    // blocks it dominates).
    scratch.keep_early.clear();
    scratch.keep_early.resize(mcount, false);
    scratch.keep_early[0] = true;
    let mark_dom_chain = |mut cur: usize, keep: &mut [bool], idom: &[u32]| {
        while !keep[cur] {
            keep[cur] = true;
            if cur == 0 {
                break;
            }
            cur = idom[cur] as usize;
        }
    };
    for (b, blk) in out.blocks.iter().enumerate().take(mcount) {
        if !blk.cold {
            mark_dom_chain(b, &mut scratch.keep_early, &idom);
        }
    }
    for b in (1..mcount).rev() {
        if scratch.keep_early[b] {
            let has_earlier = out.blocks[b]
                .preds
                .iter()
                .any(|&p| (p as usize) < b && scratch.keep_early[p as usize]);
            if !has_earlier
                && let Some(p_min) = out.blocks[b]
                    .preds
                    .iter()
                    .copied()
                    .filter(|&p| (p as usize) < b)
                    .min()
            {
                mark_dom_chain(p_min as usize, &mut scratch.keep_early, &idom);
            }
        }
    }

    let detours = detours::find(f, &out.blocks, |block| {
        block
            .ir
            .is_some_and(|ir| !scratch.bw_by_ir.contains_key(&ir.raw()))
    });

    // Collect explicit directed edge weights from IR `branch_weights` and `invoke` edges.
    scratch.edge_weights.clear();
    let dispatch_paths = dispatch::DispatchPaths::find(f, &out.blocks);
    if let Some(paths) = &dispatch_paths {
        for from in 0..mcount {
            if let Some((to, weight)) = paths.jump_weight(&out.blocks, from) {
                scratch.edge_weights.insert((from as u32, to), weight);
            }
        }
    }
    for b in 0..n {
        if !scratch.reach[b] {
            continue;
        }
        let bb = BlockId::from_usize(b);
        let last = f.blocks[b].last_inst;
        if last.is_invalid() {
            continue;
        }
        let inst = &f.insts[last.index()];
        let ops = f.inst_raw_operands(inst);
        let u = scratch.order[b];
        match inst.op {
            Opcode::Branch if ops.len() >= 3 => {
                let tm = scratch.order[scratch.edge_node[&(b as u32, ops[1])]];
                let em = scratch.order[scratch.edge_node[&(b as u32, ops[2])]];
                if tm != em {
                    if let Some((tw, fw)) = scratch.bw_by_ir.get(&bb.raw()).copied().or_else(|| {
                        match out.blocks[u as usize].loop_depth {
                            0 => dispatch_paths.as_ref().and_then(|paths| {
                                pointer_branch_weight(f, ops[0])
                                    .or_else(|| paths.branch_weights(&out.blocks, tm, em))
                            }),
                            1 => None,
                            _ => counter_edge_weights(f, bb, ops[0]),
                        }
                    }) {
                        scratch.edge_weights.insert((u, tm), tw);
                        scratch.edge_weights.insert((u, em), fw);
                    } else if out.blocks[u as usize].loop_depth == 0
                        && !detours.decides(u)
                        && !out.blocks[tm as usize].succs.contains(&em)
                        && !out.blocks[em as usize].succs.contains(&tm)
                        && let Some((tw, fw)) = static_icmp_branch_weight(f, ops[0])
                    {
                        scratch.edge_weights.insert((u, tm), tw);
                        scratch.edge_weights.insert((u, em), fw);
                    }
                }
            }
            Opcode::Invoke if ops.len() >= 2 => {
                let nm = scratch.order[scratch.edge_node[&(b as u32, ops[0])]];
                let um = scratch.order[scratch.edge_node[&(b as u32, ops[1])]];
                if nm != um {
                    scratch.edge_weights.insert((u, nm), 1_000_000);
                    scratch.edge_weights.insert((u, um), 1);
                }
            }
            _ => {}
        }
    }

    // Weight- and cold-aware greedy hot-trace layout over `keep_early` blocks, followed
    // by all sinkable cold blocks in RPO order at the tail.
    //
    // Every placed block satisfies:
    //   (1) `placed[idom[b]]` (dominator strictly precedes dominated), and
    //   (2) at least one predecessor `p` of `b` is already placed (valid RPO).
    // Because `keep_early` is closed under `idom` and every non-entry `keep_early` block
    // has a strictly earlier `keep_early` predecessor in the initial RPO, the smallest
    // unplaced `keep_early` block is always ready — so the loop can never deadlock.
    let blocks_ref = &out.blocks;
    let keep_early = &scratch.keep_early;
    let edge_weights = &scratch.edge_weights;
    let early_count = keep_early.iter().filter(|&&k| k).count();
    let has_loops = blocks_ref.iter().any(|b| b.loop_depth > 0);
    let mut is_loop_header = vec![false; mcount];
    for (u, blk) in blocks_ref.iter().enumerate() {
        for &s in &blk.succs {
            if dominates(&idom, s, u as u32) {
                is_loop_header[s as usize] = true;
            }
        }
    }
    let enters_deeper_loop: Vec<bool> = (0..mcount)
        .map(|b| {
            let d = blocks_ref[b].loop_depth;
            blocks_ref[b].succs.iter().any(|&t| {
                let ti = t as usize;
                blocks_ref[ti].loop_depth > d
                    || (blocks_ref[ti].ir.is_none()
                        && blocks_ref[ti].succs.len() == 1
                        && blocks_ref[blocks_ref[ti].succs[0] as usize].loop_depth > d)
            })
        })
        .collect();
    let ir_has_call: Vec<bool> = (0..mcount)
        .map(|b| {
            blocks_ref[b].ir.is_some_and(|ir| {
                f.block_insts(ir).any(|iid| {
                    matches!(
                        f.insts[iid.index()].op,
                        Opcode::Call | Opcode::IndirectCall | Opcode::Invoke
                    )
                })
            })
        })
        .collect();
    let ir_is_small: Vec<bool> = (0..mcount)
        .map(|b| {
            blocks_ref[b]
                .ir
                .is_none_or(|ir| f.block_insts(ir).take(9).count() <= 8)
        })
        .collect();
    let is_split_to_same_depth_backedge = |u: usize, d: u32| -> bool {
        blocks_ref[u].ir.is_none()
            && blocks_ref[u].succs.len() == 1
            && blocks_ref[u].loop_depth == d
            && dominates(&idom, blocks_ref[u].succs[0], u as u32)
            && blocks_ref[blocks_ref[u].succs[0] as usize].loop_depth == d
    };
    let has_same_depth_backedge = |u: usize, d: u32| -> bool {
        blocks_ref[u].succs.iter().any(|&t| {
            let ti = t as usize;
            (dominates(&idom, t, u as u32) && blocks_ref[ti].loop_depth == d)
                || is_split_to_same_depth_backedge(ti, d)
        })
    };
    let is_direct_backedge_or_latch: Vec<bool> = (0..mcount)
        .map(|b| {
            let d = blocks_ref[b].loop_depth;
            if d == 0 || blocks_ref[b].cold || ir_has_call[b] || enters_deeper_loop[b] {
                return false;
            }
            if has_same_depth_backedge(b, d) {
                return true;
            }
            if blocks_ref[b].succs.len() == 1 && ir_is_small[b] {
                let sole = blocks_ref[b].succs[0] as usize;
                return blocks_ref[sole].loop_depth == d
                    && !blocks_ref[sole].cold
                    && !ir_has_call[sole]
                    && !enters_deeper_loop[sole]
                    && has_same_depth_backedge(sole, d);
            }
            false
        })
        .collect();
    let raw_exit_or_call: Vec<bool> = (0..mcount)
        .map(|b| {
            let d = blocks_ref[b].loop_depth;
            if d == 0 {
                return false;
            }
            ir_has_call[b]
                || enters_deeper_loop[b]
                || blocks_ref[b].succs.iter().any(|&t| {
                    let ti = t as usize;
                    blocks_ref[ti].cold
                        || (!is_direct_backedge_or_latch[b] && blocks_ref[ti].loop_depth < d)
                })
        })
        .collect();
    let mut has_loop_exit_or_call: Vec<bool> = (0..mcount)
        .map(|b| {
            let d = blocks_ref[b].loop_depth;
            if d == 0 {
                return false;
            }
            raw_exit_or_call[b]
                || (blocks_ref[b].ir.is_none()
                    && blocks_ref[b].succs.len() == 1
                    && raw_exit_or_call[blocks_ref[b].succs[0] as usize])
        })
        .collect();
    // Propagate exit/call detour status backward through non-header, non-latch blocks
    // at the same or deeper loop depth in O(B + E) time so multi-block candidate-verify
    // detours (like `memchr::searcher_kind_neon`) lose to direct fast latches at the header.
    let mut detour_wl: Vec<usize> = (0..mcount)
        .filter(|&b| {
            blocks_ref[b].loop_depth > 0
                && has_loop_exit_or_call[b]
                && !is_loop_header[b]
                && !is_direct_backedge_or_latch[b]
        })
        .collect();
    while let Some(ti) = detour_wl.pop() {
        let td = blocks_ref[ti].loop_depth;
        for &p in &blocks_ref[ti].preds {
            let pi = p as usize;
            let pd = blocks_ref[pi].loop_depth;
            if pd > 0
                && td >= pd
                && !has_loop_exit_or_call[pi]
                && !is_loop_header[pi]
                && !is_direct_backedge_or_latch[pi]
            {
                has_loop_exit_or_call[pi] = true;
                detour_wl.push(pi);
            }
        }
    }
    let max_in_weight = |b: usize| -> u32 {
        blocks_ref[b]
            .preds
            .iter()
            .filter_map(|&p| edge_weights.get(&(p, b as u32)).copied())
            .max()
            .unwrap_or(0)
    };
    let is_leaf_exit =
        |b: usize| has_loops && blocks_ref[b].loop_depth == 0 && blocks_ref[b].succs.is_empty();
    let is_ret_exit = |b: usize| -> bool {
        blocks_ref[b].loop_depth == 0
            && blocks_ref[b].succs.is_empty()
            && !blocks_ref[b].cold
            && blocks_ref[b].ir.is_some_and(|ir| {
                let last = f.blocks[ir.index()].last_inst;
                last.is_valid() && f.insts[last.index()].op == Opcode::Return
            })
    };
    let is_deferred_merge = |s: usize, cur_b: usize, placed: &[bool]| -> bool {
        let d = blocks_ref[s].loop_depth;
        if blocks_ref[s].cold
            || is_loop_header[s]
            || enters_deeper_loop[s]
            || d > blocks_ref[cur_b].loop_depth
        {
            return false;
        }
        // Keep inner-loop exit fallthrough intact when leaving a deeper loop via a split edge.
        if blocks_ref[cur_b].ir.is_none()
            && blocks_ref[cur_b].preds.len() == 1
            && blocks_ref[blocks_ref[cur_b].preds[0] as usize].loop_depth > d
        {
            return false;
        }
        // Do not defer a direct loop latch behind unplaced call/exit/nested-loop detours,
        // otherwise a split fast-edge stays inline while the latch gets pushed after the detour.
        if d > 0
            && is_direct_backedge_or_latch[s]
            && blocks_ref[s].preds.iter().all(|&p| {
                let pi = p as usize;
                pi == cur_b
                    || placed[pi]
                    || has_loop_exit_or_call[pi]
                    || blocks_ref[pi].loop_depth > d
                    || (blocks_ref[pi].ir.is_none()
                        && blocks_ref[pi].preds.len() == 1
                        && (has_loop_exit_or_call[blocks_ref[pi].preds[0] as usize]
                            || blocks_ref[blocks_ref[pi].preds[0] as usize].loop_depth > d))
            })
        {
            return false;
        }
        // Keep a compact direct fast latch adjacent to its branching in-loop block
        // (including across a critical-edge split block `pred -> S_fast -> fast_latch`)
        // when every sibling successor is an unweighted non-triangle detour (requiring
        // exit/call detour status when `br` is not itself the loop header).
        let branch_for_cur =
            if blocks_ref[cur_b].loop_depth == d && blocks_ref[cur_b].succs.len() >= 2 {
                Some(cur_b)
            } else if blocks_ref[cur_b].ir.is_none() && blocks_ref[cur_b].preds.len() == 1 {
                let p = blocks_ref[cur_b].preds[0] as usize;
                (blocks_ref[p].loop_depth == d && blocks_ref[p].succs.len() >= 2).then_some(p)
            } else {
                None
            };
        if d > 0
            && is_direct_backedge_or_latch[s]
            && ir_is_small[s]
            && let Some(br) = branch_for_cur
            && blocks_ref[br].succs.iter().all(|&alt| {
                let ai = alt as usize;
                ai == cur_b
                    || ai == s
                    || (edge_weights.get(&(br as u32, alt)).copied().unwrap_or(0) == 0
                        && (is_loop_header[br] || has_loop_exit_or_call[ai])
                        && !(is_direct_backedge_or_latch[ai]
                            || (blocks_ref[ai].preds.len() == 1
                                && blocks_ref[ai].succs.len() == 1
                                && blocks_ref[ai].succs[0] == s as u32
                                && ir_is_small[ai]
                                && !has_loop_exit_or_call[ai])))
            })
        {
            return false;
        }
        let cur_in_w = if cur_b == s { 0 } else { max_in_weight(cur_b) };
        let mut warm_preds_at_depth = 0usize;
        let mut has_unplaced = false;
        for &p in &blocks_ref[s].preds {
            let pi = p as usize;
            if pi == s
                || !keep_early[pi]
                || blocks_ref[pi].cold
                || (detours.blocks[pi] && !detours.blocks[s])
                || blocks_ref[pi].loop_depth != d
            {
                continue;
            }
            warm_preds_at_depth += 1;
            if !placed[pi] && (cur_in_w == 0 || max_in_weight(pi) >= cur_in_w) {
                has_unplaced = true;
            }
        }
        warm_preds_at_depth > 1 && has_unplaced
    };
    scratch.placed.clear();
    scratch.placed.resize(mcount, false);
    scratch.new_order.clear();
    if scratch.new_order.capacity() < mcount {
        scratch.new_order.reserve(mcount - scratch.new_order.len());
    }
    scratch.placed[0] = true;
    scratch.new_order.push(0);
    let mut cur = 0usize;

    while scratch.new_order.len() < early_count {
        let cur_depth = blocks_ref[cur].loop_depth;
        let keep_early = &scratch.keep_early;
        let is_ready = |b: usize, placed: &[bool]| -> bool {
            keep_early[b]
                && !placed[b]
                && placed[idom[b] as usize]
                && blocks_ref[b].preds.iter().any(|&p| placed[p as usize])
        };

        let has_ready_in_cur_loop = cur_depth > 0
            && (1..mcount)
                .any(|b| blocks_ref[b].loop_depth >= cur_depth && is_ready(b, &scratch.placed));
        let has_ready_warm_non_exit = (1..mcount).any(|b| {
            is_ready(b, &scratch.placed)
                && !blocks_ref[b].cold
                && !detours.blocks[b]
                && !is_ret_exit(b)
        });

        // 1. Try to extend the current hot trace through a ready successor of `cur`,
        //    deferring non-loop `ret` exit blocks while warm non-exit work remains and
        //    deferring unweighted non-loop-header merge blocks until sibling warm arms
        //    at the same loop depth are placed so arms jump forward into the merge.
        let next_on_trace = blocks_ref[cur]
            .succs
            .iter()
            .map(|&s| s as usize)
            .filter(|&s| is_ready(s, &scratch.placed))
            .filter(|&s| !(has_ready_in_cur_loop && blocks_ref[s].loop_depth < cur_depth))
            .max_by_key(|&s| {
                let w = edge_weights.get(&(cur as u32, s as u32)).copied().unwrap_or(0);
                let in_loop = cur_depth > 0 && blocks_ref[s].loop_depth >= cur_depth;
                let defer_merge = w == 0 && is_deferred_merge(s, cur, &scratch.placed);
                let defer_ret = w == 0 && has_ready_warm_non_exit && is_ret_exit(s);
                // For an unweighted triangle `cur -> {arm, merge}` where `arm` is a
                // single-predecessor block jumping straight to `merge`, place `arm`
                // inline before `merge` so the `arm` path executes with 0 taken branches
                // and eliminates `arm`'s trailing unconditional `b merge`.
                let is_triangle_arm = blocks_ref[s].preds.len() == 1
                    && blocks_ref[s].succs.len() == 1
                    && blocks_ref[s].succs[0] != cur as u32
                    && blocks_ref[cur].succs.contains(&blocks_ref[s].succs[0]);
                let waits_for_merge = w == 0
                    && cur_depth == 0
                    && blocks_ref[s].ir.is_none()
                    && blocks_ref[s].succs.iter().any(|&t| {
                        scratch.placed[t as usize]
                            || is_deferred_merge(t as usize, s, &scratch.placed)
                    });
                // For unweighted in-loop branches, keep the direct latch inline ahead of
                // nested-loop, call, or loop-exit detours so the hot path stays 1 taken branch.
                let in_loop_unweighted = w == 0 && in_loop;
                let exits_past_cur = blocks_ref[s].loop_depth > cur_depth
                    && blocks_ref[s]
                        .succs
                        .iter()
                        .any(|&t| blocks_ref[t as usize].loop_depth < cur_depth);
                let loop_detour =
                    in_loop_unweighted && (has_loop_exit_or_call[s] || exits_past_cur);
                let loop_latch = in_loop_unweighted
                    && blocks_ref[s].loop_depth == cur_depth
                    && is_direct_backedge_or_latch[s];
                (
                    !blocks_ref[s].cold,
                    w,
                    in_loop,
                    !defer_ret,
                    !defer_merge,
                    !is_leaf_exit(s),
                    !loop_detour,
                    blocks_ref[s].loop_depth,
                    loop_latch,
                    (
                        !detours.avoids(cur as u32, s as u32),
                        !waits_for_merge,
                        is_triangle_arm,
                        std::cmp::Reverse(s),
                    ),
                )
            })
            .filter(|&s| {
                let w = edge_weights.get(&(cur as u32, s as u32)).copied().unwrap_or(0);
                w > 0
                    || !(is_deferred_merge(s, cur, &scratch.placed)
                        || (has_ready_warm_non_exit && is_ret_exit(s)))
            });

        let chosen = if let Some(s) = next_on_trace {
            s
        } else {
            // If the trace ended at a loop backedge split block `S_backedge` (`ir == None`,
            // sole pred `latch`, sole succ already placed), prefer `latch`'s ready non-cold
            // exit successor ahead of unrelated earlier-RPO blocks. When `S_backedge` has
            // no phi copies, `emit.rs` then sees the exit as `next_emitted[latch]` and folds
            // `b.eq exit; b header` into a single `b.ne header` fallthrough.
            let latch_pred = if cur_depth > 0
                && blocks_ref[cur].ir.is_none()
                && blocks_ref[cur].preds.len() == 1
                && blocks_ref[cur].succs.len() == 1
                && scratch.placed[blocks_ref[cur].succs[0] as usize]
            {
                Some(blocks_ref[cur].preds[0] as usize)
            } else if cur_depth > 0
                && blocks_ref[cur].succs.iter().any(|&s| {
                    scratch.placed[s as usize] && blocks_ref[s as usize].loop_depth >= cur_depth
                })
                && blocks_ref[cur]
                    .succs
                    .iter()
                    .any(|&s| !scratch.placed[s as usize] && !blocks_ref[s as usize].cold)
            {
                Some(cur)
            } else {
                None
            };
            // 2. Trace ended: pick the highest-priority ready seed in `keep_early`,
            //    staying within the current loop nesting depth while work remains,
            //    placing sibling arms before deferred merges, and placing non-exit
            //    work before non-loop `ret` exits.
            (1..mcount)
                .filter(|&b| is_ready(b, &scratch.placed))
                .max_by_key(|&b| {
                    let stay_in_loop = cur_depth > 0 && blocks_ref[b].loop_depth >= cur_depth;
                    let is_latch_exit = latch_pred
                        .is_some_and(|lp| blocks_ref[lp].succs.contains(&(b as u32)));
                    let max_in_w = blocks_ref[b]
                        .preds
                        .iter()
                        .filter(|&&p| scratch.placed[p as usize])
                        .filter_map(|&p| scratch.edge_weights.get(&(p, b as u32)).copied())
                        .max()
                        .unwrap_or(0);
                    let defer_merge = max_in_w == 0 && is_deferred_merge(b, b, &scratch.placed);
                    let defer_ret = max_in_w == 0 && is_ret_exit(b);
                    (
                        stay_in_loop,
                        !blocks_ref[b].cold,
                        is_latch_exit,
                        max_in_w,
                        !defer_ret,
                        !defer_merge,
                        !is_leaf_exit(b),
                        blocks_ref[b].loop_depth,
                        !detours.blocks[b],
                        std::cmp::Reverse(b),
                    )
                })
                .expect("keep_early always has a ready unplaced block")
        };

        scratch.placed[chosen] = true;
        scratch.new_order.push(chosen);
        cur = chosen;
    }

    cold_layout::append_cold_traces(blocks_ref, &idom, &mut scratch.placed, &mut scratch.new_order);

    let order_changed = scratch.new_order.iter().enumerate().any(|(i, &old)| i != old);
    if order_changed {
        let mut moved: Vec<Option<MBlockInfo>> = out.blocks.drain(..).map(Some).collect();
        for (new_idx, &old_b) in scratch.new_order.iter().enumerate() {
            scratch.remap[old_b] = new_idx as u32;
            out.blocks.push(moved[old_b].take().unwrap());
        }
        for blk in &mut out.blocks {
            for s in &mut blk.succs {
                *s = scratch.remap[*s as usize];
            }
            blk.preds.clear();
        }
        for i in 0..out.blocks.len() {
            for si in 0..out.blocks[i].succs.len() {
                let s = out.blocks[i].succs[si];
                out.blocks[s as usize].preds.push(i as u32);
            }
        }
        debug_assert!(
            (1..out.blocks.len())
                .all(|b| out.blocks[b].preds.iter().any(|&p| (p as usize) < b)),
            "hot-trace CFG layout must preserve valid RPO"
        );
        let mut new_idom = vec![0u32; mcount];
        for (old_b, &parent) in idom.iter().enumerate() {
            new_idom[scratch.remap[old_b] as usize] = scratch.remap[parent as usize];
        }
        idom = new_idom;
    }
    debug_assert!(
        (1..out.blocks.len()).all(|b| idom[b] < b as u32),
        "idom must strictly precede dominated blocks in RPO"
    );

    out.ir_to_m.resize(n, None);
    for b in 0..n {
        if scratch.reach[b] {
            out.ir_to_m[b] = Some(scratch.remap[scratch.order[b] as usize]);
        }
    }
    for (&k, &v) in &scratch.edge_node {
        out.edge_target
            .insert(k, scratch.remap[scratch.order[v] as usize]);
    }
    out.idom = idom;
    Ok(())
}

/// Iterative dominators (Cooper–Harvey–Kennedy) over RPO-numbered blocks.
fn dominators(blocks: &[MBlockInfo]) -> Vec<u32> {
    let n = blocks.len();
    let mut idom = vec![u32::MAX; n];
    idom[0] = 0;
    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..n {
            let mut new = u32::MAX;
            for &p in &blocks[b].preds {
                if idom[p as usize] == u32::MAX {
                    continue;
                }
                new = if new == u32::MAX {
                    p
                } else {
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while x > y {
                            x = idom[x as usize];
                        }
                        while y > x {
                            y = idom[y as usize];
                        }
                    }
                    x
                };
            }
            if new != idom[b] {
                idom[b] = new;
                changed = true;
            }
        }
    }
    idom
}

fn dominates(idom: &[u32], a: u32, mut b: u32) -> bool {
    loop {
        if a == b {
            return true;
        }
        if b == 0 {
            return false;
        }
        b = idom[b as usize];
    }
}

fn compute_loop_depth_with_idom(blocks: &mut [MBlockInfo], idom: &[u32]) {
    let n = blocks.len();
    // Collect backedges grouped by natural loop header `h`, then walk each header's
    // loop body once using a flat generation stamp array (O(1) allocations total).
    let mut backedges: Vec<(u32, u32)> = Vec::new();
    for u in 0..n as u32 {
        for &h in &blocks[u as usize].succs {
            if dominates(idom, h, u) {
                backedges.push((h, u));
            }
        }
    }
    if backedges.is_empty() {
        return;
    }
    backedges.sort_unstable_by_key(|&(h, _)| h);
    let mut seen = vec![0u32; n];
    let mut work: Vec<u32> = Vec::new();
    let mut stamp = 0u32;
    let mut idx = 0;
    while idx < backedges.len() {
        let h = backedges[idx].0;
        stamp += 1;
        seen[h as usize] = stamp;
        blocks[h as usize].loop_depth += 1;
        work.clear();
        while idx < backedges.len() && backedges[idx].0 == h {
            let u = backedges[idx].1;
            if seen[u as usize] != stamp {
                seen[u as usize] = stamp;
                blocks[u as usize].loop_depth += 1;
                work.push(u);
            }
            idx += 1;
        }
        while let Some(x) = work.pop() {
            for &p in &blocks[x as usize].preds {
                if seen[p as usize] != stamp {
                    seen[p as usize] = stamp;
                    blocks[p as usize].loop_depth += 1;
                    work.push(p);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{ICmpPred, ModuleBuilder, TypeId};
    use wz_target::{CallingConv, TargetSpec};

    #[test]
    fn nested_counter_layout_respects_explicit_weights() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (scaled, stride) in [(false, 1), (true, 1), (true, 8), (true, 4)] {
            for explicit in [true, false] {
                let mut mb = ModuleBuilder::new(target);
                let fid = mb.declare_function("nested", vec![], vec![TypeId::I64], CallingConv::C);
                let mut fb = mb.build_function(fid);
                let [entry, outer, inner, work, skip, latch, advance, exit] =
                    std::array::from_fn(|_| fb.create_block());
                fb.switch_to_block(entry);
                let zero = fb.const_int(TypeId::I64, 0);
                let one = fb.const_int(TypeId::I64, 1);
                let end = fb.const_int(TypeId::I64, 32);
                fb.jump(outer);
                fb.switch_to_block(outer);
                let (oi, i) = fb.phi(TypeId::I64, &[(entry, zero)]);
                fb.jump(inner);
                fb.switch_to_block(inner);
                let (ii, j) = fb.phi(TypeId::I64, &[(outer, zero)]);
                let step = fb.const_int(TypeId::I64, stride);
                let next = fb.add(j, step);
                let (lhs, rhs) = if scaled {
                    let shift = fb.const_int(TypeId::I64, 3);
                    (
                        fb.binop(Opcode::Shl, wz_ir::InstFlags::NONE, i, shift),
                        if stride == 1 {
                            fb.binop(Opcode::Shl, wz_ir::InstFlags::NONE, j, shift)
                        } else {
                            j
                        },
                    )
                } else {
                    (i, j)
                };
                let eq = fb.icmp(ICmpPred::Eq, lhs, rhs);
                fb.branch(eq, skip, work);
                fb.switch_to_block(work);
                fb.jump(latch);
                fb.switch_to_block(skip);
                fb.jump(latch);
                fb.switch_to_block(latch);
                let more = fb.icmp(ICmpPred::Ult, next, end);
                fb.branch(more, inner, advance);
                fb.add_phi_incoming(ii, latch, next);
                fb.switch_to_block(advance);
                let inc = fb.add(i, one);
                let rows = fb.icmp(ICmpPred::Ult, inc, end);
                fb.branch(rows, outer, exit);
                fb.add_phi_incoming(oi, advance, inc);
                fb.switch_to_block(exit);
                fb.ret(&[inc]);
                fb.finish();
                let mut module = mb.finish();
                let f = module.defined_func_mut(fid).unwrap();
                assert_eq!(
                    counter_edge_weights(f, inner, eq.raw()).is_some(),
                    stride != 4
                );
                if stride == 4 {
                    continue;
                }
                if explicit {
                    f.branch_weights.push((inner, 16, 1));
                }
                let cfg = build_with_opt(f, OptLevel::Aggressive).unwrap();
                let pos = |bb: BlockId| cfg.ir_to_m[bb.index()].unwrap();
                assert_eq!(pos(work) < pos(skip), !explicit);
            }
        }
    }

    #[test]
    fn propagates_coldness_and_orders_likely_branch_fallthrough() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("bw_layout", vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
        let (entry, unlikely_bb, likely_bb);
        {
            let mut fb = mb.build_function(fid);
            entry = fb.create_block();
            unlikely_bb = fb.create_block();
            likely_bb = fb.create_block();
            let x = fb.param(0);

            fb.switch_to_block(entry);
            let z = fb.const_int(TypeId::I64, 0);
            let cmp = fb.icmp(ICmpPred::Eq, x, z);
            // Put unlikely_bb as `then` and likely_bb as `else`, with weights (1, 2000).
            fb.branch(cmp, unlikely_bb, likely_bb);

            fb.switch_to_block(unlikely_bb);
            let c1 = fb.const_int(TypeId::I64, 1);
            fb.ret(&[c1]);

            fb.switch_to_block(likely_bb);
            let c2 = fb.const_int(TypeId::I64, 2);
            fb.ret(&[c2]);
            fb.finish();
        }
        let mut module = mb.finish();
        module
            .defined_func_mut(fid)
            .unwrap()
            .set_branch_weight(entry, 1, 2000);
        let f = module.defined_func(fid).unwrap();
        let cfg = build(f).expect("build cfg");

        let m_likely = cfg.ir_to_m[likely_bb.index()].unwrap();
        let m_unlikely = cfg.ir_to_m[unlikely_bb.index()].unwrap();
        assert_eq!(m_likely, 1, "likely branch target must be immediate fallthrough (block 1)");
        assert!(cfg.blocks[m_unlikely as usize].cold, "< 1% branch target must be inferred cold");
        assert!(m_unlikely > m_likely, "cold block must be sunk after hot block");
    }

    #[test]
    fn hot_trace_places_heavier_branch_arm_and_merge_first() {
        use wz_ir::{FunctionBuilder, InstFlags, Module, Signature};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::I1, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        let fid = m.define_function("weighted_diamond", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let entry = f.create_block();
        let unlikely_then = f.create_block();
        let hot_else = f.create_block();
        let merge = f.create_block();
        let [cond, x] = [f.params[0], f.params[1]];
        {
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            fb.branch(cond, unlikely_then, hot_else);

            fb.switch_to_block(unlikely_then);
            let c1 = fb.const_int(TypeId::I64, 1);
            let y1 = fb.binop(Opcode::Add, InstFlags::NONE, x, c1);
            fb.jump(merge);

            fb.switch_to_block(hot_else);
            let c2 = fb.const_int(TypeId::I64, 2);
            let y2 = fb.binop(Opcode::Add, InstFlags::NONE, x, c2);
            fb.jump(merge);

            fb.switch_to_block(merge);
            let (_, res) = fb.phi(TypeId::I64, &[(unlikely_then, y1), (hot_else, y2)]);
            fb.ret(&[res]);
        }
        // Else arm is 100x hotter than then arm.
        f.set_branch_weight(entry, 1, 100);

        let cfg = build_with_opt(f, OptLevel::Default).expect("build cfg");
        let m_entry = cfg.ir_to_m[entry.index()].unwrap();
        let m_hot = cfg.ir_to_m[hot_else.index()].unwrap();
        let m_merge = cfg.ir_to_m[merge.index()].unwrap();
        let m_cold_arm = cfg.ir_to_m[unlikely_then.index()].unwrap();
        assert_eq!(m_entry, 0);
        assert_eq!(m_hot, 1, "hot else arm must immediately follow entry");
        assert_eq!(m_merge, 2, "merge must immediately follow hot arm");
        assert_eq!(m_cold_arm, 3, "unlikely arm must be placed out of line");
        for (b, blk) in cfg.blocks.iter().enumerate().skip(1) {
            assert!(
                blk.preds.iter().any(|&p| (p as usize) < b),
                "block {b} must retain an earlier predecessor"
            );
        }
    }

    #[test]
    fn hot_trace_keeps_loop_contiguous_and_sinks_cold_block_to_tail() {
        use wz_ir::{FunctionBuilder, InstFlags, Module, Signature};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Aapcs64);
        let fid = m.define_function("hot_loop_cold_err", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let entry = f.create_block();
        let hdr = f.create_block();
        let cold_err = f.create_block();
        let body = f.create_block();
        let exit = f.create_block();
        f.blocks[cold_err.index()].cold = true;
        let n = f.params[0];
        {
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (phi_inst, i) = fb.phi(TypeId::I64, &[(entry, zero)]);
            let bad = fb.icmp(ICmpPred::Slt, i, zero);
            fb.branch(bad, cold_err, body);

            fb.switch_to_block(cold_err);
            fb.unreachable();

            fb.switch_to_block(body);
            let one = fb.const_int(TypeId::I64, 1);
            let next_i = fb.binop(Opcode::Add, InstFlags::NONE, i, one);
            let done = fb.icmp(ICmpPred::Sge, next_i, n);
            fb.branch(done, exit, hdr);

            fb.switch_to_block(exit);
            fb.ret(&[next_i]);
            fb.add_phi_incoming(phi_inst, body, next_i);
        }
        let cfg = build_with_opt(f, OptLevel::Default).expect("build cfg");
        let m_hdr = cfg.ir_to_m[hdr.index()].unwrap();
        let m_body = cfg.ir_to_m[body.index()].unwrap();
        let m_exit = cfg.ir_to_m[exit.index()].unwrap();
        let m_cold = cfg.ir_to_m[cold_err.index()].unwrap();
        assert_eq!(m_hdr, 1, "loop header must follow entry");
        assert_eq!(m_body, 2, "hot loop body must immediately follow header");
        assert!(m_exit < m_cold, "cold trap must sink strictly after all hot blocks");
        assert_eq!(
            m_cold as usize,
            cfg.blocks.len() - 1,
            "cold block must be at tail"
        );
    }

    #[test]
    fn loop_layout_defers_early_leaf_ret_exit_after_loop() {
        use wz_ir::{FunctionBuilder, InstFlags, Module, Signature};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Aapcs64);
        let fid = m.define_function("early_ret_before_loop", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let entry = f.create_block();
        let early_ret = f.create_block();
        let pre = f.create_block();
        let hdr = f.create_block();
        let exit = f.create_block();
        let n = f.params[0];
        {
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            let is_zero = fb.icmp(ICmpPred::Eq, n, zero);
            // Place `early_ret` as the `then` successor so it precedes `pre` in RPO.
            fb.branch(is_zero, early_ret, pre);

            fb.switch_to_block(early_ret);
            fb.ret(&[zero]);

            fb.switch_to_block(pre);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (phi_inst, i) = fb.phi(TypeId::I64, &[(pre, zero)]);
            let next = fb.binop(Opcode::Add, InstFlags::NONE, i, one);
            let done = fb.icmp(ICmpPred::Sge, next, n);
            fb.branch(done, exit, hdr);
            fb.add_phi_incoming(phi_inst, hdr, next);

            fb.switch_to_block(exit);
            fb.ret(&[next]);
        }
        let cfg = build_with_opt(f, OptLevel::Default).expect("build cfg");
        let m_pre = cfg.ir_to_m[pre.index()].unwrap();
        let m_hdr = cfg.ir_to_m[hdr.index()].unwrap();
        let m_early = cfg.ir_to_m[early_ret.index()].unwrap();
        let m_exit = cfg.ir_to_m[exit.index()].unwrap();
        assert_eq!(m_pre, 1, "loop preheader should immediately follow entry");
        assert_eq!(m_hdr, 2, "loop header should immediately follow preheader");
        assert!(m_early > m_hdr, "early leaf ret must be placed after loop: early={m_early}, hdr={m_hdr}");
        assert!(m_exit > m_hdr, "loop exit ret must be placed after loop: exit={m_exit}, hdr={m_hdr}");
    }

    #[test]
    fn inner_loop_backedge_split_falls_through_to_exit_before_outer_sibling_arm() {
        use wz_ir::{FunctionBuilder, InstFlags, Module, Signature};

        // Reproduces nested outer loop with an if/else before a rotated single-block inner
        // loop (e.g. `Picker::next`): the inner loop's critical backedge split must yield
        // immediately to the inner loop's exit block before returning to the unplaced outer
        // `else` arm so `emit.rs` folds `b.eq exit; b inner` into a single `b.ne inner`.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        let fid = m.define_function("nested_latch_exit_fallthrough", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let entry = f.create_block();
        let outer_hdr = f.create_block();
        let arm_a = f.create_block();
        let arm_b = f.create_block();
        let merge = f.create_block();
        let inner = f.create_block();
        let inner_exit = f.create_block();
        let ret_bb = f.create_block();
        let [n, flag] = [f.params[0], f.params[1]];
        {
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(outer_hdr);

            fb.switch_to_block(outer_hdr);
            let (outer_phi, oi) = fb.phi(TypeId::I64, &[(entry, zero)]);
            let is_zero = fb.icmp(ICmpPred::Eq, flag, zero);
            fb.branch(is_zero, arm_a, arm_b);

            fb.switch_to_block(arm_a);
            let va = fb.binop(Opcode::Add, InstFlags::NONE, oi, one);
            fb.jump(merge);

            fb.switch_to_block(arm_b);
            let vb = fb.binop(Opcode::Add, InstFlags::NONE, oi, n);
            fb.jump(merge);

            fb.switch_to_block(merge);
            let (_, init_v) = fb.phi(TypeId::I64, &[(arm_a, va), (arm_b, vb)]);
            let skip = fb.icmp(ICmpPred::Eq, init_v, n);
            fb.branch(skip, inner_exit, inner);

            fb.switch_to_block(inner);
            let (inner_phi, iv) = fb.phi(TypeId::I64, &[(merge, init_v)]);
            let next_iv = fb.binop(Opcode::Add, InstFlags::NONE, iv, one);
            let done_inner = fb.icmp(ICmpPred::Eq, next_iv, n);
            fb.branch(done_inner, inner_exit, inner);
            fb.add_phi_incoming(inner_phi, inner, next_iv);

            fb.switch_to_block(inner_exit);
            let (_, out_v) = fb.phi(TypeId::I64, &[(merge, init_v), (inner, next_iv)]);
            let next_oi = fb.binop(Opcode::Add, InstFlags::NONE, oi, one);
            let done_outer = fb.icmp(ICmpPred::Sge, next_oi, n);
            fb.branch(done_outer, ret_bb, outer_hdr);
            fb.add_phi_incoming(outer_phi, inner_exit, next_oi);

            fb.switch_to_block(ret_bb);
            fb.ret(&[out_v]);
        }

        let cfg = build_with_opt(f, OptLevel::Aggressive).expect("build cfg");
        let m_inner = cfg.ir_to_m[inner.index()].unwrap();
        let m_inner_exit = cfg.ir_to_m[inner_exit.index()].unwrap();
        let m_arm_a = cfg.ir_to_m[arm_a.index()].unwrap();
        let m_arm_b = cfg.ir_to_m[arm_b.index()].unwrap();
        let deferred_arm = m_arm_a.max(m_arm_b);
        assert!(
            m_inner_exit < deferred_arm,
            "inner loop exit ({m_inner_exit}) must precede deferred outer sibling arm ({deferred_arm}) right after inner ({m_inner})"
        );
        // Every block strictly between `m_inner` and `m_inner_exit` must be a split block (`ir.is_none()`).
        #[allow(clippy::needless_range_loop)]
        for b in (m_inner as usize + 1)..(m_inner_exit as usize) {
            assert!(
                cfg.blocks[b].ir.is_none(),
                "unexpected real IR block {b} placed between inner loop ({m_inner}) and its exit ({m_inner_exit})"
            );
        }
    }

    #[test]
    fn diamond_defers_merge_until_all_warm_arms_placed() {
        use wz_ir::{FunctionBuilder, InstFlags, Module, Signature};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::I1, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        let fid = m.define_function("unweighted_diamond", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let entry = f.create_block();
        let arm_a = f.create_block();
        let arm_b = f.create_block();
        let arm_b2 = f.create_block();
        let merge = f.create_block();
        let [cond, x] = [f.params[0], f.params[1]];
        {
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            fb.branch(cond, arm_a, arm_b);

            fb.switch_to_block(arm_a);
            let c1 = fb.const_int(TypeId::I64, 1);
            let ya = fb.binop(Opcode::Add, InstFlags::NONE, x, c1);
            fb.jump(merge);

            fb.switch_to_block(arm_b);
            let c2 = fb.const_int(TypeId::I64, 2);
            let t = fb.binop(Opcode::Add, InstFlags::NONE, x, c2);
            fb.jump(arm_b2);

            fb.switch_to_block(arm_b2);
            let c3 = fb.const_int(TypeId::I64, 3);
            let yb = fb.binop(Opcode::Add, InstFlags::NONE, t, c3);
            fb.jump(merge);

            fb.switch_to_block(merge);
            let (_, res) = fb.phi(TypeId::I64, &[(arm_a, ya), (arm_b2, yb)]);
            fb.ret(&[res]);
        }

        let cfg = build_with_opt(f, OptLevel::Default).expect("build cfg");
        let m_arm_a = cfg.ir_to_m[arm_a.index()].unwrap();
        let m_arm_b = cfg.ir_to_m[arm_b.index()].unwrap();
        let m_arm_b2 = cfg.ir_to_m[arm_b2.index()].unwrap();
        let m_merge = cfg.ir_to_m[merge.index()].unwrap();
        assert!(m_arm_a < m_merge, "arm_a ({m_arm_a}) must precede merge ({m_merge})");
        assert!(m_arm_b < m_merge, "arm_b ({m_arm_b}) must precede merge ({m_merge})");
        assert!(m_arm_b2 < m_merge, "arm_b2 ({m_arm_b2}) must precede merge ({m_merge})");
    }

    #[test]
    fn acyclic_layout_defers_early_ret_until_after_work() {
        use wz_ir::{FunctionBuilder, InstFlags, Module, Signature};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::I1, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        let fid = m.define_function("acyclic_early_ret", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let entry = f.create_block();
        let early_ret = f.create_block();
        let work = f.create_block();
        let work2 = f.create_block();
        let [cond, x] = [f.params[0], f.params[1]];
        {
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            fb.branch(cond, early_ret, work);

            fb.switch_to_block(early_ret);
            let z = fb.const_int(TypeId::I64, 0);
            fb.ret(&[z]);

            fb.switch_to_block(work);
            let one = fb.const_int(TypeId::I64, 1);
            let y = fb.binop(Opcode::Add, InstFlags::NONE, x, one);
            fb.jump(work2);

            fb.switch_to_block(work2);
            let two = fb.const_int(TypeId::I64, 2);
            let res = fb.binop(Opcode::Add, InstFlags::NONE, y, two);
            fb.ret(&[res]);
        }

        let cfg = build_with_opt(f, OptLevel::Default).expect("build cfg");
        let m_early = cfg.ir_to_m[early_ret.index()].unwrap();
        let m_work = cfg.ir_to_m[work.index()].unwrap();
        let m_work2 = cfg.ir_to_m[work2.index()].unwrap();
        assert_eq!(m_work, 1, "work block must follow entry ahead of early return");
        assert_eq!(m_work2, 2, "work2 must follow work ahead of early return");
        assert!(m_early > m_work2, "early return ({m_early}) must be placed after work2 ({m_work2})");
    }

    #[test]
    fn loop_layout_prefers_fast_latch_over_nested_verify_detour() {
        use wz_ir::{FunctionBuilder, InstFlags, Module, Signature};

        // Reproduces `memchr::searcher_kind_neon`: `hdr` checks mask!=0 with the nested
        // verify loop detour as `then` (smaller RPO) and `fast_latch` as `else`.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        let fid = m.define_function("memchr_neon_layout", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let entry = f.create_block();
        let hdr = f.create_block();
        let verify_pre = f.create_block();
        let verify_hdr = f.create_block();
        let fast_latch = f.create_block();
        let exit = f.create_block();
        let [n, mask] = [f.params[0], f.params[1]];
        {
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, zero)]);
            let hit = fb.icmp(ICmpPred::Ne, mask, zero);
            fb.branch(hit, verify_pre, fast_latch);

            fb.switch_to_block(verify_pre);
            fb.jump(verify_hdr);

            fb.switch_to_block(verify_hdr);
            let (v_phi, v) = fb.phi(TypeId::I64, &[(verify_pre, zero)]);
            let v_next = fb.binop(Opcode::Add, InstFlags::NONE, v, one);
            let v_more = fb.icmp(ICmpPred::Slt, v_next, n);
            fb.branch(v_more, verify_hdr, fast_latch);
            fb.add_phi_incoming(v_phi, verify_hdr, v_next);

            fb.switch_to_block(fast_latch);
            let next_i = fb.binop(Opcode::Add, InstFlags::NONE, i, one);
            let done = fb.icmp(ICmpPred::Sge, next_i, n);
            fb.branch(done, exit, hdr);
            fb.add_phi_incoming(i_phi, fast_latch, next_i);

            fb.switch_to_block(exit);
            fb.ret(&[next_i]);
        }

        let cfg = build_with_opt(f, OptLevel::Default).expect("build cfg");
        let m_hdr = cfg.ir_to_m[hdr.index()].unwrap();
        let m_latch = cfg.ir_to_m[fast_latch.index()].unwrap();
        let m_verify_pre = cfg.ir_to_m[verify_pre.index()].unwrap();
        let m_verify_hdr = cfg.ir_to_m[verify_hdr.index()].unwrap();
        assert!(
            m_latch < m_verify_pre && m_latch < m_verify_hdr,
            "fast_latch ({m_latch}) must precede verify detour ({m_verify_pre}, {m_verify_hdr})"
        );
        #[allow(clippy::needless_range_loop)]
        for b in (m_hdr as usize + 1)..(m_latch as usize) {
            assert!(
                cfg.blocks[b].ir.is_none(),
                "unexpected real IR block {b} placed between hdr ({m_hdr}) and fast_latch ({m_latch})"
            );
        }
    }

    #[test]
    fn loop_layout_prefers_fast_latch_over_overflow_exit_detour() {
        use wz_ir::{FunctionBuilder, InstFlags, Module, Signature};

        // Reproduces `Deserializer::parse_integer`: `hdr` branches to `overflow_check`
        // (smaller RPO, 2 succs: `call_long_exit` and `fast_latch`) vs `fast_latch`.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let ext_sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Aapcs64);
        let ext_fid = m.declare_extern_func("parse_long_integer", ext_sig);
        let sig = Signature::new(
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        let fid = m.define_function("parse_int_layout", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let entry = f.create_block();
        let hdr = f.create_block();
        let overflow_check = f.create_block();
        let call_long_exit = f.create_block();
        let fast_latch = f.create_block();
        let exit = f.create_block();
        let [n, lim] = [f.params[0], f.params[1]];
        {
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, zero)]);
            let maybe_ov = fb.icmp(ICmpPred::Sge, i, lim);
            fb.branch(maybe_ov, overflow_check, fast_latch);

            fb.switch_to_block(overflow_check);
            let really_ov = fb.icmp(ICmpPred::Sgt, i, lim);
            fb.branch(really_ov, call_long_exit, fast_latch);

            fb.switch_to_block(call_long_exit);
            let long_res = fb
                .call(ext_fid, &[i], TypeId::I64, None, None)
                .expect("call returns i64");
            fb.ret(&[long_res]);

            fb.switch_to_block(fast_latch);
            let next_i = fb.binop(Opcode::Add, InstFlags::NONE, i, one);
            let done = fb.icmp(ICmpPred::Sge, next_i, n);
            fb.branch(done, exit, hdr);
            fb.add_phi_incoming(i_phi, fast_latch, next_i);

            fb.switch_to_block(exit);
            fb.ret(&[next_i]);
        }

        let cfg = build_with_opt(f, OptLevel::Default).expect("build cfg");
        let m_hdr = cfg.ir_to_m[hdr.index()].unwrap();
        let m_latch = cfg.ir_to_m[fast_latch.index()].unwrap();
        let m_ov = cfg.ir_to_m[overflow_check.index()].unwrap();
        assert!(
            m_latch < m_ov,
            "fast_latch ({m_latch}) must precede overflow_check ({m_ov})"
        );
        #[allow(clippy::needless_range_loop)]
        for b in (m_hdr as usize + 1)..(m_latch as usize) {
            assert!(
                cfg.blocks[b].ir.is_none(),
                "unexpected real IR block {b} placed between hdr ({m_hdr}) and fast_latch ({m_latch})"
            );
        }
    }

    #[test]
    fn searcher_kind_neon_multi_block_verify_places_fast_latch_adjacent_to_header() {
        use wz_ir::{FunctionBuilder, InstFlags, Module, Signature};

        // Reproduces `memchr::memmem::searcher::searcher_kind_neon`:
        // `hdr` branches to `verify_pre` (which jumps to `verify_check` -> `{match_ret,
        // verify_mismatch -> fast_latch}`) vs `fast_latch` (via split edge).
        // `verify_mismatch` does not itself exit or call, yet `fast_latch` must still be
        // laid out immediately adjacent to `hdr` so the hot no-hit loop stays in 1 cache line.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        let fid = m.define_function("searcher_kind_neon_layout", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let entry = f.create_block();
        let hdr = f.create_block();
        let verify_pre = f.create_block();
        let verify_check = f.create_block();
        let verify_mismatch = f.create_block();
        let match_ret = f.create_block();
        let fast_latch = f.create_block();
        let exit = f.create_block();
        let [n, mask] = [f.params[0], f.params[1]];
        {
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let sixteen = fb.const_int(TypeId::I64, 16);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, zero)]);
            let hit = fb.icmp(ICmpPred::Ne, mask, zero);
            fb.branch(hit, verify_pre, fast_latch);

            fb.switch_to_block(verify_pre);
            let v1 = fb.binop(Opcode::Add, InstFlags::NONE, i, one);
            fb.jump(verify_check);

            fb.switch_to_block(verify_check);
            let found = fb.icmp(ICmpPred::Eq, v1, n);
            fb.branch(found, match_ret, verify_mismatch);

            fb.switch_to_block(match_ret);
            fb.ret(&[v1]);

            fb.switch_to_block(verify_mismatch);
            let _v2 = fb.binop(Opcode::Add, InstFlags::NONE, v1, one);
            fb.jump(fast_latch);

            fb.switch_to_block(fast_latch);
            let next_i = fb.binop(Opcode::Add, InstFlags::NONE, i, sixteen);
            let done = fb.icmp(ICmpPred::Sge, next_i, n);
            fb.branch(done, exit, hdr);
            fb.add_phi_incoming(i_phi, fast_latch, next_i);

            fb.switch_to_block(exit);
            fb.ret(&[zero]);
        }

        let cfg = build_with_opt(f, OptLevel::Default).expect("build cfg");
        let m_hdr = cfg.ir_to_m[hdr.index()].unwrap();
        let m_latch = cfg.ir_to_m[fast_latch.index()].unwrap();
        let m_vp = cfg.ir_to_m[verify_pre.index()].unwrap();
        let m_vc = cfg.ir_to_m[verify_check.index()].unwrap();
        let m_vm = cfg.ir_to_m[verify_mismatch.index()].unwrap();
        assert!(
            m_latch < m_vp && m_latch < m_vc && m_latch < m_vm,
            "fast_latch ({m_latch}) must precede verify detour ({m_vp}, {m_vc}, {m_vm})"
        );
        #[allow(clippy::needless_range_loop)]
        for b in (m_hdr as usize + 1)..(m_latch as usize) {
            assert!(
                cfg.blocks[b].ir.is_none(),
                "unexpected real IR block {b} placed between hdr ({m_hdr}) and fast_latch ({m_latch})"
            );
        }
    }

    #[test]
    fn in_loop_non_header_fast_latch_precedes_match_detour() {
        use wz_ir::{FunctionBuilder, InstFlags, Module, Signature};

        // Mirrors `regex_automata::meta::stopat::hybrid_try_search_half_fwd`:
        // `hdr` -> `check` (non-header) branches between `detour` (can exit or continue to
        // `fast_latch`) and direct `fast_latch -> hdr`. `fast_latch` must follow `check`.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], CallingConv::Aapcs64);
        let fid = m.define_function("hybrid_dfa_layout", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let (entry, hdr, slow, check, detour, match_exit, match_cont, fast_latch, exit) = (
            f.create_block(), f.create_block(), f.create_block(), f.create_block(),
            f.create_block(), f.create_block(), f.create_block(), f.create_block(), f.create_block(),
        );
        let [n, tag] = [f.params[0], f.params[1]];
        {
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            let (z, one) = (fb.const_int(TypeId::I64, 0), fb.const_int(TypeId::I64, 1));
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, z)]);
            let is_unk = fb.icmp(ICmpPred::Eq, i, n);
            fb.branch(is_unk, slow, check);
            fb.switch_to_block(slow);
            let s1 = fb.binop(Opcode::Add, InstFlags::NONE, i, one);
            fb.jump(check);
            fb.switch_to_block(check);
            let (_, cur_i) = fb.phi(TypeId::I64, &[(hdr, i), (slow, s1)]);
            let tagged = fb.icmp(ICmpPred::Ne, tag, z);
            fb.branch(tagged, detour, fast_latch);
            fb.switch_to_block(detour);
            let quit = fb.icmp(ICmpPred::Eq, cur_i, tag);
            fb.branch(quit, match_exit, match_cont);
            fb.switch_to_block(match_exit);
            fb.ret(&[cur_i]);
            fb.switch_to_block(match_cont);
            let _m1 = fb.binop(Opcode::Add, InstFlags::NONE, cur_i, one);
            fb.jump(fast_latch);
            fb.switch_to_block(fast_latch);
            let next_i = fb.binop(Opcode::Add, InstFlags::NONE, cur_i, one);
            let done = fb.icmp(ICmpPred::Sge, next_i, n);
            fb.branch(done, exit, hdr);
            fb.add_phi_incoming(i_phi, fast_latch, next_i);
            fb.switch_to_block(exit);
            fb.ret(&[z]);
        }
        let cfg = build_with_opt(f, OptLevel::Default).expect("build cfg");
        let (m_check, m_latch, m_detour) = (
            cfg.ir_to_m[check.index()].unwrap(),
            cfg.ir_to_m[fast_latch.index()].unwrap(),
            cfg.ir_to_m[detour.index()].unwrap(),
        );
        assert!(m_check < m_latch && m_latch < m_detour, "expected check ({m_check}) < fast_latch ({m_latch}) < detour ({m_detour})");
    }
}
