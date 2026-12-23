//! Machine CFG construction for `wz-x86_64`: reachability pruning, critical-edge
//! splitting (required by `wz-regalloc` SSA phi lowering), reverse post-order
//! numbering, IR-to-machine block mapping, and dominator-based loop-depth
//! estimation (tolerating irreducible control flow).

use core::fmt;
use std::collections::HashMap;

use wz_ir::{BlockId, Function, Opcode};

/// Machine basic block index (numbered densely in RPO; `0` is function entry).
pub type MachineBlock = u32;

/// Error returned when a `wz-ir` function CFG cannot be lowered into a valid machine CFG.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CfgError {
    pub message: String,
}

impl CfgError {
    #[inline]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for CfgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CfgError {}

/// Metadata for one machine basic block in reverse post-order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MBlockInfo {
    /// Source `wz-ir` block lowered here (`None` for a synthesized critical-edge split block).
    pub ir: Option<BlockId>,
    /// Successor machine blocks (in terminator order).
    pub succs: Vec<MachineBlock>,
    /// Predecessor machine blocks.
    pub preds: Vec<MachineBlock>,
    /// Estimated natural-loop nesting depth (`0` outside loops).
    pub loop_depth: u32,
    /// `true` if the source IR block (or either endpoint of a split edge) is cold.
    pub cold: bool,
}

/// Reachable machine CFG in reverse post-order with all critical edges split.
#[derive(Clone, Debug)]
pub struct MachCfg {
    /// Machine blocks indexed by `MachineBlock` (`0..blocks.len()`), in RPO.
    pub blocks: Vec<MBlockInfo>,
    /// Maps IR `BlockId::index()` -> `Some(MachineBlock)` if reachable, else `None`.
    pub ir_to_m: Vec<Option<MachineBlock>>,
    /// Maps IR edge `(ir_from.raw(), ir_to.raw())` -> target machine block (either
    /// `ir_to`'s machine block directly or the synthesized split block).
    pub edge_target: HashMap<(u32, u32), MachineBlock>,
    /// Reachable IR predecessors of each IR block.
    pub ir_preds: Vec<Vec<BlockId>>,
}

impl MachCfg {
    /// Constructs a validated, RPO-ordered, critical-edge-split machine CFG from `f`.
    pub fn build(f: &Function) -> Result<Self, CfgError> {
        build(f)
    }

    /// Returns the number of reachable machine blocks (including edge-split blocks).
    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Looks up the machine block lowered for `ir_bb` (`None` if unreachable).
    #[inline]
    pub fn map_block(&self, ir_bb: BlockId) -> Option<MachineBlock> {
        self.ir_to_m.get(ir_bb.index()).copied().flatten()
    }

    /// Returns the machine target block for the IR edge `ir_from -> ir_to`.
    #[inline]
    pub fn target_for_edge(&self, ir_from: BlockId, ir_to: BlockId) -> Option<MachineBlock> {
        self.edge_target.get(&(ir_from.raw(), ir_to.raw())).copied()
    }
}

/// Extracts unique IR successors of `bb` in terminator order.
pub fn ir_succs(f: &Function, bb: BlockId) -> Result<Vec<BlockId>, CfgError> {
    let last = f.blocks[bb.index()].last_inst;
    if last.is_invalid() {
        return Err(CfgError::new(format!(
            "wz-x86_64: block {bb:?} has no terminator"
        )));
    }
    let inst = &f.insts[last.index()];
    let mut out: Vec<BlockId> = Vec::new();
    match inst.op {
        Opcode::Jump
        | Opcode::Branch
        | Opcode::Switch
        | Opcode::CatchSwitch
        | Opcode::CatchRet
        | Opcode::CleanupRet => {
            for t in f.terminator_succs(inst) {
                if !out.contains(&t) {
                    out.push(t);
                }
            }
        }
        Opcode::Invoke => {
            let t = f.terminator_succs(inst);
            if t.len() != 2 || t[0] == t[1] {
                return Err(CfgError::new(format!(
                    "wz-x86_64: invoke in {bb:?} must have distinct normal and unwind destinations"
                )));
            }
            out = t;
        }
        Opcode::Return | Opcode::Unreachable | Opcode::Trap | Opcode::TailCall | Opcode::Resume => {
        }
        other => {
            return Err(CfgError::new(format!(
                "wz-x86_64: unsupported terminator opcode {}",
                other.as_str()
            )));
        }
    }
    Ok(out)
}

/// Builds the reachable, critical-edge-split, RPO-numbered [`MachCfg`] for `f`.
pub fn build(f: &Function) -> Result<MachCfg, CfgError> {
    let n = f.blocks.len();
    if n == 0 {
        return Err(CfgError::new("wz-x86_64: function has no blocks"));
    }

    // 1. Reachability DFS from IR entry block 0.
    let mut succs: Vec<Vec<BlockId>> = vec![Vec::new(); n];
    let mut reach = vec![false; n];
    let mut stack = vec![BlockId::new(0)];
    reach[0] = true;
    while let Some(b) = stack.pop() {
        let s = ir_succs(f, b)?;
        for &t in &s {
            if t.index() >= n {
                return Err(CfgError::new(format!(
                    "wz-x86_64: branch to out-of-range block {t:?}"
                )));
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
        return Err(CfgError::new("wz-x86_64: entry block has predecessors"));
    }

    // 2. Synthesize critical-edge split blocks: whenever a block with >1 successor
    //    targets a block with >1 reachable predecessor, interpose an empty edge block.
    let has_seh = f.blocks.iter().enumerate().any(|(b, _)| {
        reach[b]
            && f.block_insts(BlockId::from_usize(b)).any(|iid| {
                matches!(
                    f.insts[iid.index()].op,
                    Opcode::CatchSwitch
                        | Opcode::CatchPad
                        | Opcode::CleanupPad
                        | Opcode::CatchRet
                        | Opcode::CleanupRet
                )
            })
    });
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
    // Propagate coldness across reachable IR blocks:
    // - Forward: a non-entry block whose every incoming edge is from a cold block or an `Invoke`
    //   unwind edge can only be entered on a cold/unwinding path.
    // - Backward: a non-entry block whose every successor is cold always terminates in a cold path.
    let mut cold_changed = true;
    while cold_changed {
        cold_changed = false;
        for b in 1..n {
            if !reach[b] || node_cold[b] {
                continue;
            }
            let all_succs_cold =
                !succs[b].is_empty() && succs[b].iter().all(|&s| node_cold[s.index()]);
            let all_preds_cold_or_unwind = !ir_preds[b].is_empty()
                && ir_preds[b].iter().all(|&p| {
                    let pi = p.index();
                    if node_cold[pi] {
                        return true;
                    }
                    let last = f.blocks[pi].last_inst;
                    last.is_valid()
                        && f.insts[last.index()].op == Opcode::Invoke
                        && succs[pi].len() == 2
                        && succs[pi][1].index() == b
                });
            if all_succs_cold || all_preds_cold_or_unwind {
                node_cold[b] = true;
                cold_changed = true;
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

    // 3. Iterative DFS reverse post-order from entry node 0.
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

    let mut idom = dominators(&blocks);
    compute_loop_depth(&mut blocks);

    // 3b. Reorder blocks into a loop-contiguous RPO (for non-SEH functions): visit cold and
    //     lower-loop-depth (loop-exit) successors first in DFS so post-order reversal places
    //     same-loop bodies contiguously right after their header and before any loop exit.
    let mcount = blocks.len();
    let mut remap: Vec<u32> = (0..mcount as u32).collect();
    if !has_seh && mcount > 2 {
        let mut lvis = vec![false; mcount];
        let mut lpost: Vec<usize> = Vec::with_capacity(mcount);
        let mut lst: Vec<(usize, Vec<usize>, usize)> = Vec::with_capacity(mcount);
        let sorted_succs = |b: usize, blks: &[MBlockInfo]| -> Vec<usize> {
            let mut ss: Vec<usize> = blks[b].succs.iter().map(|&s| s as usize).collect();
            ss.sort_by_key(|&s| (!blks[s].cold, blks[s].loop_depth));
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
            compute_loop_depth(&mut blocks);
        }
    }

    // Sink non-dominating cold blocks to the end of non-SEH functions while preserving valid RPO
    // (every non-entry block keeps at least one earlier predecessor, and every dominator precedes
    // all blocks it dominates).
    if !has_seh {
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
        if (1..mcount).any(|b| !keep_early[b]) {
            let mut new_blocks = Vec::with_capacity(mcount);
            let mut cold_remap = vec![0u32; mcount];
            for b in 0..mcount {
                if keep_early[b] {
                    cold_remap[b] = new_blocks.len() as u32;
                    new_blocks.push(blocks[b].clone());
                }
            }
            for b in 1..mcount {
                if !keep_early[b] {
                    cold_remap[b] = new_blocks.len() as u32;
                    new_blocks.push(blocks[b].clone());
                }
            }
            for blk in &mut new_blocks {
                for s in &mut blk.succs {
                    *s = cold_remap[*s as usize];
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
                *r = cold_remap[*r as usize];
            }
            blocks = new_blocks;
        }
    }

    let mut ir_to_m = vec![None; n];
    for (b, slot) in ir_to_m.iter_mut().enumerate() {
        if reach[b] {
            *slot = Some(remap[order[b] as usize]);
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
        for (b, blk) in blocks.iter().enumerate().skip(1) {
            let mut new_idom = u32::MAX;
            for &p in &blk.preds {
                if idom[p as usize] == u32::MAX {
                    continue;
                }
                new_idom = if new_idom == u32::MAX {
                    p
                } else {
                    let (mut x, mut y) = (p, new_idom);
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
            if new_idom != idom[b] {
                idom[b] = new_idom;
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

/// Computes natural loop nesting depth for each block via backedges `(u -> h)` where `h dom u`.
fn compute_loop_depth(blocks: &mut [MBlockInfo]) {
    let idom = dominators(blocks);
    let n = blocks.len();
    let mut bodies: HashMap<u32, Vec<bool>> = HashMap::new();
    for u in 0..n as u32 {
        for &h in &blocks[u as usize].succs {
            if dominates(&idom, h, u) {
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
        for (blk, &in_loop) in blocks.iter_mut().zip(body.iter()) {
            if in_loop {
                blk.loop_depth += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{ModuleBuilder, TypeId};
    use wz_target::{CallingConv, TargetSpec};

    #[test]
    fn splits_critical_edges_and_prunes_unreachable() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("crit", vec![TypeId::I1], vec![], CallingConv::SysV64);
        let (bb0, bb_then, bb_merge, bb_dead) = {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb_then = fb.create_block();
            let bb_merge = fb.create_block();
            let bb_dead = fb.create_block();
            let cond = fb.param(0);

            // bb0 -> (bb_then, bb_merge): edge bb0 -> bb_merge is CRITICAL because bb_merge has 2 preds!
            fb.switch_to_block(bb0);
            fb.branch(cond, bb_then, bb_merge);

            fb.switch_to_block(bb_then);
            fb.jump(bb_merge);

            fb.switch_to_block(bb_merge);
            fb.ret(&[]);

            fb.switch_to_block(bb_dead);
            fb.ret(&[]);

            fb.finish();
            (bb0, bb_then, bb_merge, bb_dead)
        };

        let func = mb.module().defined_func(fid).unwrap();
        let cfg = MachCfg::build(func).unwrap();

        // bb_dead is unreachable and pruned.
        assert_eq!(cfg.map_block(bb_dead), None);
        assert_eq!(cfg.map_block(bb0), Some(0));
        // 3 reachable IR blocks + 1 synthesized split block = 4 machine blocks.
        assert_eq!(cfg.num_blocks(), 4);

        // Critical edge bb0 -> bb_merge must route through a split block (`ir == None`).
        let split_m = cfg.target_for_edge(bb0, bb_merge).unwrap();
        assert_eq!(cfg.blocks[split_m as usize].ir, None);
        assert_eq!(
            cfg.blocks[split_m as usize].succs,
            vec![cfg.map_block(bb_merge).unwrap()]
        );

        // Verify `wz-regalloc` invariant: no critical edges remain and RPO holds.
        for (bi, blk) in cfg.blocks.iter().enumerate() {
            if bi == 0 {
                assert!(blk.preds.is_empty());
            } else {
                assert!(blk.preds.iter().any(|&p| (p as usize) < bi));
            }
            if blk.succs.len() > 1 {
                for &s in &blk.succs {
                    assert_eq!(cfg.blocks[s as usize].preds.len(), 1);
                }
            }
        }
        assert!(cfg.map_block(bb_then).is_some());
    }

    #[test]
    fn computes_nested_loop_depth() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "nested",
            vec![TypeId::I1, TypeId::I1],
            vec![],
            CallingConv::SysV64,
        );
        let (bb_entry, bb_outer, bb_inner, bb_exit) = {
            let mut fb = mb.build_function(fid);
            let bb_entry = fb.create_block();
            let bb_outer = fb.create_block();
            let bb_inner = fb.create_block();
            let bb_exit = fb.create_block();
            let c0 = fb.param(0);
            let c1 = fb.param(1);

            fb.switch_to_block(bb_entry);
            fb.jump(bb_outer);

            fb.switch_to_block(bb_outer);
            fb.branch(c0, bb_inner, bb_exit);

            fb.switch_to_block(bb_inner);
            fb.branch(c1, bb_inner, bb_outer);

            fb.switch_to_block(bb_exit);
            fb.ret(&[]);

            fb.finish();
            (bb_entry, bb_outer, bb_inner, bb_exit)
        };

        let func = mb.module().defined_func(fid).unwrap();
        let cfg = MachCfg::build(func).unwrap();

        assert_eq!(cfg.blocks[cfg.map_block(bb_entry).unwrap() as usize].loop_depth, 0);
        assert_eq!(cfg.blocks[cfg.map_block(bb_outer).unwrap() as usize].loop_depth, 1);
        assert_eq!(cfg.blocks[cfg.map_block(bb_inner).unwrap() as usize].loop_depth, 2);
        assert_eq!(cfg.blocks[cfg.map_block(bb_exit).unwrap() as usize].loop_depth, 0);
    }

    #[test]
    fn loop_contiguous_rpo_keeps_loop_body_contiguous_and_sinks_cold() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "loop_layout",
            vec![TypeId::I1, TypeId::I1],
            vec![],
            CallingConv::SysV64,
        );
        let (bb_entry, bb_hdr, bb_body, bb_cold, bb_exit) = {
            let mut fb = mb.build_function(fid);
            let bb_entry = fb.create_block();
            let bb_hdr = fb.create_block();
            let bb_body = fb.create_block();
            let bb_cold = fb.create_block();
            let bb_exit = fb.create_block();
            let c0 = fb.param(0);
            let c1 = fb.param(1);

            fb.switch_to_block(bb_entry);
            fb.jump(bb_hdr);

            fb.switch_to_block(bb_hdr);
            // Put exit before body in branch order to ensure RPO still places body first.
            fb.branch(c0, bb_exit, bb_body);

            fb.switch_to_block(bb_body);
            fb.branch(c1, bb_cold, bb_hdr);

            fb.switch_to_block(bb_cold);
            fb.trap(wz_ir::TrapCode::Unreachable);

            fb.switch_to_block(bb_exit);
            fb.ret(&[]);

            fb.finish();
            (bb_entry, bb_hdr, bb_body, bb_cold, bb_exit)
        };

        let func = mb.module().defined_func(fid).unwrap();
        let cfg = MachCfg::build(func).unwrap();
        let m_entry = cfg.map_block(bb_entry).unwrap();
        let m_hdr = cfg.map_block(bb_hdr).unwrap();
        let m_body = cfg.map_block(bb_body).unwrap();
        let m_cold = cfg.map_block(bb_cold).unwrap();
        let m_exit = cfg.map_block(bb_exit).unwrap();

        assert_eq!(m_entry, 0);
        assert!(m_hdr < m_body && m_body < m_exit, "loop body must precede exit: hdr={m_hdr} body={m_body} exit={m_exit}");
        assert!(m_exit < m_cold, "cold trap block must be sunk after normal exit: exit={m_exit} cold={m_cold}");
        assert!(cfg.blocks[m_cold as usize].cold);
        assert_eq!(cfg.blocks[m_hdr as usize].loop_depth, 1);
        assert_eq!(cfg.blocks[m_body as usize].loop_depth, 1);
        assert_eq!(cfg.blocks[m_exit as usize].loop_depth, 0);
    }
}
