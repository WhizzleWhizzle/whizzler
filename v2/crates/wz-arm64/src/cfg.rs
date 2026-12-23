//! Machine CFG construction: reachability, critical-edge splitting, reverse
//! post-order numbering and a dominator-based loop-depth estimate that tolerates
//! irreducible control flow (retreating edges whose target does not dominate the
//! source simply do not form a loop).

use std::collections::HashMap;

use wz_ir::{BlockId, Function, Opcode};

use crate::CodegenError;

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
#[derive(Clone, Debug)]
pub struct MachCfg {
    pub blocks: Vec<MBlockInfo>,
    /// IR block -> machine block (`None` if unreachable).
    pub ir_to_m: Vec<Option<u32>>,
    /// Edge `(ir_from, ir_to)` -> machine block that the branch in `ir_from` targets.
    pub edge_target: HashMap<(u32, u32), u32>,
    /// Reachable IR predecessors of each IR block.
    pub ir_preds: Vec<Vec<BlockId>>,
}

/// Unique IR successors of `bb` in terminator order.
pub fn ir_succs(f: &Function, bb: BlockId) -> Result<Vec<BlockId>, CodegenError> {
    let last = f.blocks[bb.index()].last_inst;
    if last.is_invalid() {
        return Err(CodegenError::new(format!("block {bb:?} has no terminator")));
    }
    let inst = &f.insts[last.index()];
    let mut out: Vec<BlockId> = Vec::new();
    match inst.op {
        Opcode::Jump | Opcode::Branch | Opcode::Switch => {
            for t in f.terminator_succs(inst) {
                if !out.contains(&t) {
                    out.push(t);
                }
            }
        }
        Opcode::Invoke => {
            let t = f.terminator_succs(inst);
            if t.len() != 2 || t[0] == t[1] {
                return Err(CodegenError::new(format!(
                    "wz-arm64: invoke in {bb:?} must have distinct normal and unwind destinations"
                )));
            }
            out = t;
        }
        Opcode::Return | Opcode::Unreachable | Opcode::Trap | Opcode::TailCall | Opcode::Resume => {}
        other => {
            return Err(CodegenError::unsupported(other.as_str()));
        }
    }
    Ok(out)
}

pub fn build(f: &Function) -> Result<MachCfg, CodegenError> {
    build_with_opts(f, false)
}

pub fn build_with_opts(f: &Function, fast_o0: bool) -> Result<MachCfg, CodegenError> {
    let n = f.blocks.len();
    if n == 0 {
        return Err(CodegenError::new("function has no blocks".into()));
    }
    let mut succs: Vec<Vec<BlockId>> = vec![Vec::new(); n];
    let mut reach = vec![false; n];
    let mut stack = vec![BlockId::new(0)];
    reach[0] = true;
    while let Some(b) = stack.pop() {
        let s = ir_succs(f, b)?;
        for &t in &s {
            if t.index() >= n {
                return Err(CodegenError::new(format!("branch to invalid block {t:?}")));
            }
            if !reach[t.index()] {
                reach[t.index()] = true;
                stack.push(t);
            }
        }
        succs[b.index()] = s;
    }
    let mut ir_preds: Vec<Vec<BlockId>> = vec![Vec::new(); n];
    for b in 0..n {
        if !reach[b] {
            continue;
        }
        for &t in &succs[b] {
            ir_preds[t.index()].push(BlockId::from_usize(b));
        }
    }
    if !ir_preds[0].is_empty() {
        return Err(CodegenError::new("entry block has predecessors".into()));
    }

    // Graph nodes: IR blocks (0..n) plus split blocks (n..).
    let mut node_ir: Vec<Option<BlockId>> = (0..n).map(|b| Some(BlockId::from_usize(b))).collect();
    let mut node_cold: Vec<bool> = (0..n)
        .map(|b| {
            if b == 0 {
                return false;
            }
            if f.blocks[b].cold {
                return true;
            }
            let last = f.blocks[b].last_inst;
            last.is_valid()
                && matches!(
                    f.insts[last.index()].op,
                    Opcode::Unreachable | Opcode::Trap | Opcode::Resume
                )
        })
        .collect();

    // Index `branch_weights` by IR block id when present so both coldness propagation
    // and hot fallthrough layout can consult them in O(1).
    let bw_by_ir: HashMap<u32, (u32, u32)> = f
        .branch_weights
        .iter()
        .map(|&(bb, tw, fw)| (bb.raw(), (tw, fw)))
        .collect();

    // Propagate coldness across reachable IR blocks (matching wz-x86_64):
    // - Forward: a non-entry block whose every incoming edge is from a cold block, an
    //   `Invoke` unwind edge, or a conditional branch edge with < 1% weight is cold.
    // - Backward: a non-entry block whose every successor is cold always terminates cold.
    if !fast_o0 {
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
                if !reach[b] || node_cold[b] {
                    continue;
                }
                let all_succs_cold =
                    !succs[b].is_empty() && succs[b].iter().all(|&s| node_cold[s.index()]);
                let all_preds_cold = !ir_preds[b].is_empty()
                    && ir_preds[b].iter().all(|&p| {
                        let pi = p.index();
                        if node_cold[pi] {
                            return true;
                        }
                        let last = f.blocks[pi].last_inst;
                        if last.is_valid()
                            && f.insts[last.index()].op == Opcode::Invoke
                            && succs[pi].len() == 2
                            && succs[pi][1].index() == b
                        {
                            return true;
                        }
                        is_cold_branch_edge(pi, b)
                    });
                if all_succs_cold || all_preds_cold {
                    node_cold[b] = true;
                    cold_changed = true;
                }
            }
        }
    }
    let mut node_succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut edge_node: HashMap<(u32, u32), usize> = HashMap::new();
    for b in 0..n {
        if !reach[b] {
            continue;
        }
        let multi = succs[b].len() > 1;
        for &t in &succs[b] {
            let tgt = if multi && ir_preds[t.index()].len() > 1 {
                let id = node_ir.len();
                node_ir.push(None);
                node_cold.push(node_cold[b] || node_cold[t.index()]);
                node_succs.push(vec![t.index()]);
                id
            } else {
                t.index()
            };
            node_succs[b].push(tgt);
            edge_node.insert((b as u32, t.raw()), tgt);
        }
    }

    // Reverse post-order by iterative DFS from the entry.
    let total = node_ir.len();
    let mut visited = vec![false; total];
    let mut post: Vec<usize> = Vec::with_capacity(total);
    let mut st: Vec<(usize, usize)> = vec![(0, 0)];
    visited[0] = true;
    while let Some(&mut (node, ref mut idx)) = st.last_mut() {
        if *idx < node_succs[node].len() {
            let s = node_succs[node][*idx];
            *idx += 1;
            if !visited[s] {
                visited[s] = true;
                st.push((s, 0));
            }
        } else {
            post.push(node);
            st.pop();
        }
    }
    post.reverse();
    let mut order = vec![u32::MAX; total];
    for (i, &node) in post.iter().enumerate() {
        order[node] = i as u32;
    }
    let mut blocks: Vec<MBlockInfo> = post
        .iter()
        .map(|&node| MBlockInfo {
            ir: node_ir[node],
            succs: node_succs[node].iter().map(|&s| order[s]).collect(),
            preds: Vec::new(),
            loop_depth: 0,
            cold: node_cold[node],
        })
        .collect();
    for i in 0..blocks.len() {
        let ss = blocks[i].succs.clone();
        for s in ss {
            blocks[s as usize].preds.push(i as u32);
        }
    }
    if fast_o0 {
        let mut ir_to_m = vec![None; n];
        for b in 0..n {
            if reach[b] {
                ir_to_m[b] = Some(order[b]);
            }
        }
        let edge_target = edge_node
            .into_iter()
            .map(|(k, v)| (k, order[v]))
            .collect();
        return Ok(MachCfg {
            blocks,
            ir_to_m,
            edge_target,
            ir_preds,
        });
    }
    let mut idom = dominators(&blocks);
    compute_loop_depth_with_idom(&mut blocks, &idom);

    let mcount = blocks.len();
    let mut remap: Vec<u32> = (0..mcount as u32).collect();

    // Loop-contiguous RPO + branch-weight hot fallthrough ordering:
    // Visit cold, lower-loop-depth (loop-exit), and lower-weight (unlikely) successors
    // first in DFS so post-order reversal places same-loop bodies contiguously right
    // after their header and places likely branch targets immediately after the branch.
    if mcount > 2 {
        // Precompute `(then_mblock, else_mblock, tw, fw)` for machine blocks with branch weights.
        let mut mblock_bw: HashMap<usize, (usize, usize, u32, u32)> = HashMap::new();
        if !bw_by_ir.is_empty() {
            for (mb, blk) in blocks.iter().enumerate() {
                if let Some(ir_b) = blk.ir
                    && let Some(&(tw, fw)) = bw_by_ir.get(&ir_b.raw())
                {
                    let last = f.blocks[ir_b.index()].last_inst;
                    if last.is_valid() {
                        let inst = &f.insts[last.index()];
                        if inst.op == Opcode::Branch {
                            let ops = f.inst_raw_operands(inst);
                            if ops.len() >= 3 {
                                let t_raw = ops[1];
                                let e_raw = ops[2];
                                if let (Some(&tn), Some(&en)) = (
                                    edge_node.get(&(ir_b.raw(), t_raw)),
                                    edge_node.get(&(ir_b.raw(), e_raw)),
                                ) {
                                    let tm = order[tn] as usize;
                                    let em = order[en] as usize;
                                    if tm != em {
                                        mblock_bw.insert(mb, (tm, em, tw, fw));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut lvis = vec![false; mcount];
        let mut lpost: Vec<usize> = Vec::with_capacity(mcount);
        let mut lst: Vec<(usize, Vec<usize>, usize)> = Vec::with_capacity(mcount);
        let sorted_succs = |b: usize, blks: &[MBlockInfo]| -> Vec<usize> {
            let mut ss: Vec<usize> = blks[b].succs.iter().map(|&s| s as usize).collect();
            let bw = mblock_bw.get(&b).copied();
            ss.sort_by_key(|&s| {
                let w = match bw {
                    Some((tm, em, tw, fw)) => {
                        if s == tm {
                            tw
                        } else if s == em {
                            fw
                        } else {
                            0
                        }
                    }
                    None => 0,
                };
                (!blks[s].cold, blks[s].loop_depth, w)
            });
            ss
        };
        lvis[0] = true;
        lst.push((0, sorted_succs(0, &blocks), 0));
        while let Some(&mut (b, ref ss, ref mut idx)) = lst.last_mut() {
            if *idx < ss.len() {
                let s = ss[*idx];
                *idx += 1;
                if !lvis[s] {
                    lvis[s] = true;
                    lst.push((s, sorted_succs(s, &blocks), 0));
                }
            } else {
                lpost.push(b);
                lst.pop();
            }
        }
        lpost.reverse();
        if lpost.len() == mcount {
            let mut lremap = vec![0u32; mcount];
            for (new_idx, &old_idx) in lpost.iter().enumerate() {
                lremap[old_idx] = new_idx as u32;
            }
            let mut new_blocks: Vec<MBlockInfo> = lpost
                .iter()
                .map(|&old_idx| {
                    let mut blk = blocks[old_idx].clone();
                    for s in &mut blk.succs {
                        *s = lremap[*s as usize];
                    }
                    blk.preds.clear();
                    blk.loop_depth = 0;
                    blk
                })
                .collect();
            for i in 0..mcount {
                let ss = new_blocks[i].succs.clone();
                for s in ss {
                    new_blocks[s as usize].preds.push(i as u32);
                }
            }
            for r in &mut remap {
                *r = lremap[*r as usize];
            }
            blocks = new_blocks;
            idom = dominators(&blocks);
            compute_loop_depth_with_idom(&mut blocks, &idom);
        }
    }

    // Sink cold blocks that do not dominate any hot block to the end of the function,
    // while keeping any cold predecessor needed to preserve valid RPO (every non-entry block
    // retains at least one strictly earlier predecessor, and every dominator precedes all
    // blocks it dominates).
    let mut keep_early = vec![false; mcount];
    keep_early[0] = true;
    let mark_dom_chain = |mut cur: usize, keep: &mut [bool], idom: &[u32]| {
        while !keep[cur] {
            keep[cur] = true;
            if cur == 0 {
                break;
            }
            cur = idom[cur] as usize;
        }
    };
    for (b, blk) in blocks.iter().enumerate().take(mcount) {
        if !blk.cold {
            mark_dom_chain(b, &mut keep_early, &idom);
        }
    }
    for b in (1..mcount).rev() {
        if keep_early[b] {
            let has_earlier = blocks[b]
                .preds
                .iter()
                .any(|&p| (p as usize) < b && keep_early[p as usize]);
            if !has_earlier
                && let Some(p_min) = blocks[b]
                    .preds
                    .iter()
                    .copied()
                    .filter(|&p| (p as usize) < b)
                    .min()
            {
                mark_dom_chain(p_min as usize, &mut keep_early, &idom);
            }
        }
    }
    let any_sinkable = (1..mcount).any(|b| !keep_early[b]);
    if any_sinkable {
        let mut sink_remap = vec![0u32; mcount];
        let mut new_blocks = Vec::with_capacity(mcount);
        for b in 0..mcount {
            if keep_early[b] {
                sink_remap[b] = new_blocks.len() as u32;
                new_blocks.push(blocks[b].clone());
            }
        }
        for b in 1..mcount {
            if !keep_early[b] {
                sink_remap[b] = new_blocks.len() as u32;
                new_blocks.push(blocks[b].clone());
            }
        }
        for blk in &mut new_blocks {
            for s in &mut blk.succs {
                *s = sink_remap[*s as usize];
            }
            blk.preds.clear();
        }
        for i in 0..new_blocks.len() {
            let ss = new_blocks[i].succs.clone();
            for s in ss {
                new_blocks[s as usize].preds.push(i as u32);
            }
        }
        for r in &mut remap {
            *r = sink_remap[*r as usize];
        }
        blocks = new_blocks;
    }

    let mut ir_to_m = vec![None; n];
    for b in 0..n {
        if reach[b] {
            ir_to_m[b] = Some(remap[order[b] as usize]);
        }
    }
    let edge_target = edge_node
        .into_iter()
        .map(|(k, v)| (k, remap[order[v] as usize]))
        .collect();
    Ok(MachCfg {
        blocks,
        ir_to_m,
        edge_target,
        ir_preds,
    })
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
    // Natural loops keyed by header; nested loops increase depth.
    let mut bodies: HashMap<u32, Vec<bool>> = HashMap::new();
    for u in 0..n as u32 {
        for &h in &blocks[u as usize].succs.clone() {
            if dominates(idom, h, u) {
                let body = bodies.entry(h).or_insert_with(|| vec![false; n]);
                body[h as usize] = true;
                let mut work = vec![u];
                while let Some(x) = work.pop() {
                    if body[x as usize] {
                        continue;
                    }
                    body[x as usize] = true;
                    for &p in &blocks[x as usize].preds {
                        work.push(p);
                    }
                }
            }
        }
    }
    for body in bodies.values() {
        for (i, &inb) in body.iter().enumerate() {
            if inb {
                blocks[i].loop_depth += 1;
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
}
