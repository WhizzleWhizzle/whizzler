//! Control-flow graph (CFG) predecessor/successor adjacency, reachability,
//! postorder, and reverse-postorder (RPO) analysis (`06-wz-opt.md` §2).

use wz_ir::{BlockId, Function};

/// Precomputed CFG adjacency, reachability, postorder, and reverse-postorder
/// for a [`Function`].
#[derive(Clone, Debug)]
pub struct CfgInfo {
    /// Deduplicated predecessor lists indexed by `BlockId::index()`.
    pub preds: Vec<Vec<BlockId>>,
    /// Deduplicated successor lists indexed by `BlockId::index()`.
    pub succs: Vec<Vec<BlockId>>,
    /// Reachable blocks in reverse-postorder starting from entry (`bb0`).
    pub rpo: Vec<BlockId>,
    /// Reachable blocks in DFS postorder starting from entry (`bb0`).
    pub postorder: Vec<BlockId>,
    /// Reverse-postorder index per block (`None` for unreachable blocks).
    pub rpo_index: Vec<Option<usize>>,
    /// Reachability bitmap indexed by `BlockId::index()`.
    pub reachable: Vec<bool>,
}

impl CfgInfo {
    /// Computes full CFG adjacency, reachability, postorder, and RPO for `func`.
    ///
    /// Uses an explicit iterative DFS stack from `bb0` so deep CFGs (1,000+ blocks)
    /// never overflow the call stack, and deduplicates multi-edges cleanly in `O(V + E)`.
    pub fn compute(func: &Function) -> Self {
        let n = func.blocks.len();
        if n == 0 {
            return Self {
                preds: Vec::new(),
                succs: Vec::new(),
                rpo: Vec::new(),
                postorder: Vec::new(),
                rpo_index: Vec::new(),
                reachable: Vec::new(),
            };
        }

        let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); n];
        let mut succs: Vec<Vec<BlockId>> = vec![Vec::new(); n];
        // Per-block stamp array for O(1) edge deduplication even on huge switches.
        let mut seen_succ: Vec<usize> = vec![0; n];

        for (bb_idx, blk) in func.blocks.iter().enumerate() {
            let last = blk.last_inst;
            if last.is_invalid() || last.index() >= func.insts.len() {
                continue;
            }
            let inst = &func.insts[last.index()];
            let stamp = bb_idx + 1;
            let src = BlockId::from_usize(bb_idx);
            func.for_each_terminator_succ(inst, |target| {
                if target.is_invalid() {
                    return;
                }
                let ti = target.index();
                if ti >= n {
                    return;
                }
                if seen_succ[ti] != stamp {
                    seen_succ[ti] = stamp;
                    succs[bb_idx].push(target);
                    preds[ti].push(src);
                }
            });
        }

        // Iterative DFS from entry block `bb0` for postorder & reachability.
        let mut reachable = vec![false; n];
        let mut postorder = Vec::with_capacity(n);
        let mut stack: Vec<(BlockId, usize)> = Vec::new();

        let entry = BlockId::new(0);
        reachable[0] = true;
        stack.push((entry, 0));

        while let Some((bb, cursor)) = stack.last_mut() {
            let b = *bb;
            let s_list = &succs[b.index()];
            if *cursor < s_list.len() {
                let next = s_list[*cursor];
                *cursor += 1;
                if !reachable[next.index()] {
                    reachable[next.index()] = true;
                    stack.push((next, 0));
                }
            } else {
                stack.pop();
                postorder.push(b);
            }
        }

        let mut rpo = postorder.clone();
        rpo.reverse();

        let mut rpo_index = vec![None; n];
        for (idx, &bb) in rpo.iter().enumerate() {
            rpo_index[bb.index()] = Some(idx);
        }

        Self {
            preds,
            succs,
            rpo,
            postorder,
            rpo_index,
            reachable,
        }
    }

    /// Returns `true` if `bb` is reachable from the function entry block (`bb0`).
    #[inline]
    pub fn is_reachable(&self, bb: BlockId) -> bool {
        if bb.is_invalid() {
            return false;
        }
        self.reachable.get(bb.index()).copied().unwrap_or(false)
    }

    /// Returns the deduplicated predecessor slice of `bb`.
    #[inline]
    pub fn preds(&self, bb: BlockId) -> &[BlockId] {
        if bb.is_invalid() {
            return &[];
        }
        self.preds.get(bb.index()).map_or(&[], Vec::as_slice)
    }

    /// Returns the deduplicated successor slice of `bb`.
    #[inline]
    pub fn succs(&self, bb: BlockId) -> &[BlockId] {
        if bb.is_invalid() {
            return &[];
        }
        self.succs.get(bb.index()).map_or(&[], Vec::as_slice)
    }

    /// Returns reachable blocks in reverse-postorder starting with `bb0`.
    #[inline]
    pub fn rpo(&self) -> &[BlockId] {
        &self.rpo
    }

    /// Returns reachable blocks in DFS postorder ending with `bb0`.
    #[inline]
    pub fn postorder(&self) -> &[BlockId] {
        &self.postorder
    }

    /// Returns the reverse-postorder index of `bb`, or `None` if unreachable.
    #[inline]
    pub fn rpo_index(&self, bb: BlockId) -> Option<usize> {
        if bb.is_invalid() {
            return None;
        }
        self.rpo_index.get(bb.index()).copied().flatten()
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, ModuleBuilder, TargetSpec, TypeId};

    use super::*;

    #[test]
    fn cfg_diamond_unreachable_and_multi_edge_dedup() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function("f", vec![TypeId::I1], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb1 = fb.create_block();
            let bb2 = fb.create_block();
            let bb3 = fb.create_block();
            let dead = fb.create_block();
            let cond = fb.param(0);

            fb.switch_to_block(bb0);
            fb.branch(cond, bb1, bb2);

            // Multi-edge: branch with both targets equal to bb3.
            fb.switch_to_block(bb1);
            fb.branch(cond, bb3, bb3);

            fb.switch_to_block(bb2);
            fb.jump(bb3);

            fb.switch_to_block(bb3);
            fb.ret(&[]);

            fb.switch_to_block(dead);
            fb.jump(bb3);

            fb.finish();
        }
        let module = mb.finish();
        let func = module.defined_func(fid).unwrap();
        let cfg = CfgInfo::compute(func);

        assert_eq!(cfg.rpo().len(), 4);
        assert_eq!(cfg.rpo()[0], BlockId::new(0));
        assert_eq!(cfg.postorder().last().copied(), Some(BlockId::new(0)));
        assert!(cfg.is_reachable(BlockId::new(0)));
        assert!(cfg.is_reachable(BlockId::new(3)));
        assert!(!cfg.is_reachable(BlockId::new(4)));
        assert_eq!(cfg.rpo_index(BlockId::new(4)), None);

        // Multi-edge bb1 -> bb3 deduplicated to a single edge.
        assert_eq!(cfg.succs(BlockId::new(1)), &[BlockId::new(3)]);
        assert_eq!(
            cfg.preds(BlockId::new(3)),
            &[BlockId::new(1), BlockId::new(2), BlockId::new(4)]
        );
    }

    #[test]
    fn cfg_deep_chain_no_stack_overflow() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function("deep", vec![], vec![], CallingConv::Rust);
        let depth = 2_000usize;
        {
            let mut fb = mb.build_function(fid);
            let blocks: Vec<BlockId> = (0..depth).map(|_| fb.create_block()).collect();
            for i in 0..depth - 1 {
                fb.switch_to_block(blocks[i]);
                fb.jump(blocks[i + 1]);
            }
            fb.switch_to_block(blocks[depth - 1]);
            fb.ret(&[]);
            fb.finish();
        }
        let module = mb.finish();
        let func = module.defined_func(fid).unwrap();
        let cfg = CfgInfo::compute(func);

        assert_eq!(cfg.rpo().len(), depth);
        for i in 0..depth {
            assert_eq!(cfg.rpo()[i], BlockId::from_usize(i));
            assert_eq!(cfg.rpo_index(BlockId::from_usize(i)), Some(i));
        }
    }
}
