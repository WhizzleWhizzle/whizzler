//! Natural loop discovery and nested [`LoopForest`] analysis (`06-wz-opt.md` §2.2).

use wz_ir::{BlockId, Function, Opcode};

use crate::analysis::cfg::CfgInfo;
use crate::analysis::dom::DomTree;

/// Dense handle referencing a natural loop in a [`LoopForest`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LoopId(pub u32);

impl LoopId {
    /// Returns the `usize` slice index of this loop handle.
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Metadata describing a single natural loop in a [`Function`].
#[derive(Clone, Debug)]
pub struct LoopInfo {
    /// Dense loop identifier (`LoopForest::loops[id.0 as usize]`).
    pub id: LoopId,
    /// Loop header block (dominates every block in `blocks`).
    pub header: BlockId,
    /// Immediately enclosing parent loop, or `None` for top-level loops.
    pub parent: Option<LoopId>,
    /// Directly nested child loops.
    pub children: Vec<LoopId>,
    /// All blocks belonging to this loop (including nested sub-loops), in RPO order
    /// with `header` at index `0`.
    pub blocks: Vec<BlockId>,
    /// Latch blocks inside the loop having a backedge targeting `header`.
    pub latches: Vec<BlockId>,
    /// Dedicated preheader block if a unique outside predecessor jumps exclusively
    /// into `header` via a non-EH terminator.
    pub preheader: Option<BlockId>,
    /// Blocks inside the loop with at least one successor outside the loop.
    pub exiting_blocks: Vec<BlockId>,
    /// Deduplicated blocks outside the loop targeted by edges from inside the loop.
    pub exit_blocks: Vec<BlockId>,
    /// 1-based nesting depth (`1` for outermost loops).
    pub depth: u16,
}

/// Forest of all natural loops within a [`Function`].
#[derive(Clone, Debug)]
pub struct LoopForest {
    /// Natural loops ordered outer-before-inner by header RPO index.
    pub loops: Vec<LoopInfo>,
    /// Innermost enclosing loop for each block (`None` if outside all loops).
    pub block_loop: Vec<Option<LoopId>>,
    /// Loop nesting depth for each block (`0` if outside all loops).
    pub loop_depth: Vec<u16>,
}

impl LoopForest {
    /// Discovers all natural loops (backedges `latch -> header` where `header` dominates
    /// `latch`) and builds the nested loop forest, preheaders, exiting blocks, and exit blocks.
    pub fn compute(func: &Function, cfg: &CfgInfo, dom: &DomTree) -> Self {
        let n = func.blocks.len();
        if n == 0 || cfg.rpo.is_empty() {
            return Self {
                loops: Vec::new(),
                block_loop: vec![None; n],
                loop_depth: vec![0; n],
            };
        }

        // Step 1: Group all reachable backedge latches by their dominating header.
        let mut header_latches: Vec<Vec<BlockId>> = vec![Vec::new(); n];
        for &latch in &cfg.rpo {
            for &succ in cfg.succs(latch) {
                if dom.dominates(succ, latch) {
                    header_latches[succ.index()].push(latch);
                }
            }
        }

        // Step 2: Process headers in RPO order so every outer loop is created strictly
        // before any inner loop it encloses (strict dominance implies smaller RPO index).
        let mut loops: Vec<LoopInfo> = Vec::new();
        let mut block_loop: Vec<Option<LoopId>> = vec![None; n];
        let mut loop_depth: Vec<u16> = vec![0; n];

        // Reusable stamp arrays for O(|L| + |E(L)|) membership & exit deduplication.
        let mut in_loop_stamp: Vec<u32> = vec![0; n];
        let mut exit_stamp: Vec<u32> = vec![0; n];
        let mut worklist: Vec<BlockId> = Vec::new();
        let mut cur_stamp = 0u32;

        for &header in &cfg.rpo {
            let latches = std::mem::take(&mut header_latches[header.index()]);
            if latches.is_empty() {
                continue;
            }

            cur_stamp += 1;
            let lid = LoopId(loops.len() as u32);

            // Collect all blocks in the natural loop via reverse walk from latches to header.
            let mut blocks: Vec<BlockId> = Vec::new();
            in_loop_stamp[header.index()] = cur_stamp;
            blocks.push(header);
            worklist.clear();

            for &latch in &latches {
                if in_loop_stamp[latch.index()] != cur_stamp {
                    in_loop_stamp[latch.index()] = cur_stamp;
                    blocks.push(latch);
                    worklist.push(latch);
                }
            }

            while let Some(cur) = worklist.pop() {
                for &pred in cfg.preds(cur) {
                    if !cfg.is_reachable(pred) {
                        continue;
                    }
                    let pi = pred.index();
                    if in_loop_stamp[pi] != cur_stamp {
                        in_loop_stamp[pi] = cur_stamp;
                        blocks.push(pred);
                        worklist.push(pred);
                    }
                }
            }

            // Sort loop blocks deterministically in RPO order (`header` is always first).
            blocks.sort_by_key(|&b| cfg.rpo_index[b.index()].unwrap_or(usize::MAX));

            // Determine parent loop & depth before updating `block_loop` to this inner loop.
            let parent = block_loop[header.index()];
            let depth = match parent {
                Some(pid) => loops[pid.index()].depth.saturating_add(1),
                None => 1,
            };
            if let Some(pid) = parent {
                loops[pid.index()].children.push(lid);
            }

            for &b in &blocks {
                block_loop[b.index()] = Some(lid);
                loop_depth[b.index()] = depth;
            }

            // Detect dedicated preheader: unique reachable outside predecessor of `header`
            // (with `header != bb0`) whose sole successor is `header` via a normal terminator.
            let preheader = detect_preheader(func, cfg, dom, header, &in_loop_stamp, cur_stamp);

            // Compute exiting blocks (inside loop with outside succ) and exit blocks (outside targets).
            let mut exiting_blocks = Vec::new();
            let mut exit_blocks = Vec::new();
            for &b in &blocks {
                let mut is_exiting = false;
                for &s in cfg.succs(b) {
                    let si = s.index();
                    if in_loop_stamp[si] != cur_stamp {
                        is_exiting = true;
                        if exit_stamp[si] != cur_stamp {
                            exit_stamp[si] = cur_stamp;
                            exit_blocks.push(s);
                        }
                    }
                }
                if is_exiting {
                    exiting_blocks.push(b);
                }
            }

            loops.push(LoopInfo {
                id: lid,
                header,
                parent,
                children: Vec::new(),
                blocks,
                latches,
                preheader,
                exiting_blocks,
                exit_blocks,
                depth,
            });
        }

        Self {
            loops,
            block_loop,
            loop_depth,
        }
    }

    /// Returns the loop nesting depth of `bb` (`0` if `bb` is not inside any natural loop).
    #[inline]
    pub fn loop_depth(&self, bb: BlockId) -> u16 {
        if bb.is_invalid() {
            return 0;
        }
        self.loop_depth.get(bb.index()).copied().unwrap_or(0)
    }

    /// Returns the innermost natural loop containing `bb`, if any.
    #[inline]
    pub fn loop_of(&self, bb: BlockId) -> Option<LoopId> {
        if bb.is_invalid() {
            return None;
        }
        self.block_loop.get(bb.index()).copied().flatten()
    }

    /// Returns `true` if `bb` belongs to loop `id` (including any nested child loops of `id`).
    #[inline]
    pub fn contains(&self, id: LoopId, bb: BlockId) -> bool {
        if bb.is_invalid() || bb.index() >= self.block_loop.len() {
            return false;
        }
        let mut cur = self.block_loop[bb.index()];
        while let Some(lid) = cur {
            if lid == id {
                return true;
            }
            cur = self.loops[lid.index()].parent;
        }
        false
    }

    /// Returns the [`LoopInfo`] metadata for `id`.
    #[inline]
    pub fn get(&self, id: LoopId) -> &LoopInfo {
        &self.loops[id.index()]
    }

    /// Returns `true` if `bb` is the header of a natural loop.
    #[inline]
    pub fn is_header(&self, bb: BlockId) -> bool {
        if bb.is_invalid() || bb.index() >= self.block_loop.len() {
            return false;
        }
        self.block_loop[bb.index()].is_some_and(|lid| self.loops[lid.index()].header == bb)
    }
}

fn detect_preheader(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    header: BlockId,
    in_loop_stamp: &[u32],
    cur_stamp: u32,
) -> Option<BlockId> {
    // Function entry block has an implicit external entry edge, so it cannot have a preheader.
    if header == BlockId::new(0) {
        return None;
    }

    let mut outside_pred: Option<BlockId> = None;
    for &p in cfg.preds(header) {
        if !cfg.is_reachable(p) || in_loop_stamp[p.index()] == cur_stamp {
            continue;
        }
        if outside_pred.is_some() {
            // Multiple outside predecessors -> no single dedicated preheader.
            return None;
        }
        outside_pred = Some(p);
    }

    let pre = outside_pred?;
    if !dom.dominates(pre, header) {
        return None;
    }
    let pre_succs = cfg.succs(pre);
    if pre_succs.len() != 1 || pre_succs[0] != header {
        return None;
    }

    // Disallow EH terminators (e.g. Invoke / CatchSwitch) where hoisting instructions
    // before the terminator would not be semantically equivalent to a plain preheader jump.
    let last = func.blocks[pre.index()].last_inst;
    if last.is_invalid() || last.index() >= func.insts.len() {
        return None;
    }
    let op = func.insts[last.index()].op;
    if !matches!(op, Opcode::Jump | Opcode::Branch | Opcode::Switch) {
        return None;
    }

    Some(pre)
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, ModuleBuilder, TargetSpec, TypeId};

    use super::*;

    #[test]
    fn nested_loops_preheader_latches_and_exits() {
        // entry (bb0) -> outer_hdr (bb1) -> inner_pre (bb2) -> inner_hdr (bb3)
        //   inner_hdr -> {inner_body (bb4), outer_latch (bb5)}
        //   inner_body -> inner_hdr
        //   outer_latch -> {outer_hdr, exit (bb6)}
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function("nested", vec![TypeId::I1], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb1 = fb.create_block();
            let bb2 = fb.create_block();
            let bb3 = fb.create_block();
            let bb4 = fb.create_block();
            let bb5 = fb.create_block();
            let bb6 = fb.create_block();
            let cond = fb.param(0);

            fb.switch_to_block(bb0);
            fb.jump(bb1);

            fb.switch_to_block(bb1);
            fb.jump(bb2);

            fb.switch_to_block(bb2);
            fb.jump(bb3);

            fb.switch_to_block(bb3);
            fb.branch(cond, bb4, bb5);

            fb.switch_to_block(bb4);
            fb.jump(bb3);

            fb.switch_to_block(bb5);
            fb.branch(cond, bb1, bb6);

            fb.switch_to_block(bb6);
            fb.ret(&[]);
            fb.finish();
        }
        let module = mb.finish();
        let func = module.defined_func(fid).unwrap();
        let cfg = CfgInfo::compute(func);
        let dom = DomTree::compute(func, &cfg);
        let forest = LoopForest::compute(func, &cfg, &dom);

        assert_eq!(forest.loops.len(), 2);

        let outer = forest.get(LoopId(0));
        let inner = forest.get(LoopId(1));

        assert_eq!(outer.header, BlockId::new(1));
        assert_eq!(outer.parent, None);
        assert_eq!(outer.children, vec![LoopId(1)]);
        assert_eq!(outer.depth, 1);
        assert_eq!(outer.preheader, Some(BlockId::new(0)));
        assert_eq!(outer.latches, vec![BlockId::new(5)]);
        assert_eq!(outer.exiting_blocks, vec![BlockId::new(5)]);
        assert_eq!(outer.exit_blocks, vec![BlockId::new(6)]);
        assert_eq!(outer.blocks.len(), 5);

        assert_eq!(inner.header, BlockId::new(3));
        assert_eq!(inner.parent, Some(LoopId(0)));
        assert!(inner.children.is_empty());
        assert_eq!(inner.depth, 2);
        assert_eq!(inner.preheader, Some(BlockId::new(2)));
        assert_eq!(inner.latches, vec![BlockId::new(4)]);
        assert_eq!(inner.exiting_blocks, vec![BlockId::new(3)]);
        assert_eq!(inner.exit_blocks, vec![BlockId::new(5)]);
        assert_eq!(inner.blocks, vec![BlockId::new(3), BlockId::new(4)]);

        assert_eq!(forest.loop_depth(BlockId::new(0)), 0);
        assert_eq!(forest.loop_depth(BlockId::new(1)), 1);
        assert_eq!(forest.loop_depth(BlockId::new(3)), 2);
        assert_eq!(forest.loop_depth(BlockId::new(4)), 2);
        assert_eq!(forest.loop_depth(BlockId::new(6)), 0);

        assert!(forest.is_header(BlockId::new(1)));
        assert!(forest.is_header(BlockId::new(3)));
        assert!(!forest.is_header(BlockId::new(4)));

        assert!(forest.contains(LoopId(0), BlockId::new(4)));
        assert!(forest.contains(LoopId(1), BlockId::new(4)));
        assert!(!forest.contains(LoopId(1), BlockId::new(2)));
        assert_eq!(forest.loop_of(BlockId::new(4)), Some(LoopId(1)));
        assert_eq!(forest.loop_of(BlockId::new(2)), Some(LoopId(0)));
        assert_eq!(forest.loop_of(BlockId::new(6)), None);
    }

    #[test]
    fn loop_without_preheader_when_conditional_entry() {
        // bb0 branches to header (bb1) or exit (bb3); bb1 -> bb2 -> {bb1, bb3}
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function("no_pre", vec![TypeId::I1], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb1 = fb.create_block();
            let bb2 = fb.create_block();
            let bb3 = fb.create_block();
            let cond = fb.param(0);

            fb.switch_to_block(bb0);
            fb.branch(cond, bb1, bb3);

            fb.switch_to_block(bb1);
            fb.jump(bb2);

            fb.switch_to_block(bb2);
            fb.branch(cond, bb1, bb3);

            fb.switch_to_block(bb3);
            fb.ret(&[]);
            fb.finish();
        }
        let module = mb.finish();
        let func = module.defined_func(fid).unwrap();
        let cfg = CfgInfo::compute(func);
        let dom = DomTree::compute(func, &cfg);
        let forest = LoopForest::compute(func, &cfg, &dom);

        assert_eq!(forest.loops.len(), 1);
        assert_eq!(forest.get(LoopId(0)).preheader, None);
    }

    #[test]
    fn self_loop_multi_latch_and_unreachable_pred() {
        // bb0 -> bb1 (self-loop + second latch bb2) -> bb3 (ret); dead bb4 -> bb1
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function("multi", vec![TypeId::I1], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb1 = fb.create_block();
            let bb2 = fb.create_block();
            let bb3 = fb.create_block();
            let dead = fb.create_block();
            let cond = fb.param(0);

            fb.switch_to_block(bb0);
            fb.jump(bb1);

            fb.switch_to_block(bb1);
            fb.branch(cond, bb1, bb2);

            fb.switch_to_block(bb2);
            fb.branch(cond, bb1, bb3);

            fb.switch_to_block(bb3);
            fb.ret(&[]);

            fb.switch_to_block(dead);
            fb.jump(bb1);

            fb.finish();
        }
        let module = mb.finish();
        let func = module.defined_func(fid).unwrap();
        let cfg = CfgInfo::compute(func);
        let dom = DomTree::compute(func, &cfg);
        let forest = LoopForest::compute(func, &cfg, &dom);

        assert_eq!(forest.loops.len(), 1);
        let lp = forest.get(LoopId(0));
        assert_eq!(lp.header, BlockId::new(1));
        assert_eq!(lp.latches, vec![BlockId::new(1), BlockId::new(2)]);
        assert_eq!(lp.blocks, vec![BlockId::new(1), BlockId::new(2)]);
        // Dead unreachable block bb4 must NOT prevent bb0 from being recognized as preheader.
        assert_eq!(lp.preheader, Some(BlockId::new(0)));
        assert_eq!(lp.exiting_blocks, vec![BlockId::new(2)]);
        assert_eq!(lp.exit_blocks, vec![BlockId::new(3)]);
        assert_eq!(forest.loop_depth(BlockId::new(4)), 0);
    }
}
