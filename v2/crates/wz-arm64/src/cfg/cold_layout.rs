use super::MBlockInfo;

pub(super) fn append_cold_traces(
    blocks: &[MBlockInfo],
    idom: &[u32],
    placed: &mut [bool],
    order: &mut Vec<usize>,
) {
    let mut remaining_preds: Vec<usize> = blocks
        .iter()
        .map(|b| b.preds.iter().filter(|&&p| !placed[p as usize]).count())
        .collect();
    for seed in 1..blocks.len() {
        let mut next = (!placed[seed]).then_some(seed);
        while let Some(cur) = next {
            placed[cur] = true;
            order.push(cur);
            for &s in &blocks[cur].succs {
                let rem = &mut remaining_preds[s as usize];
                *rem = rem.saturating_sub(1);
            }
            next = blocks[cur]
                .succs
                .iter()
                .map(|&s| s as usize)
                .filter(|&s| !placed[s] && placed[idom[s] as usize])
                .min_by_key(|&s| (remaining_preds[s], s));
        }
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{BlockId, ICmpPred, ModuleBuilder, TypeId};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    use super::*;

    fn graph(edges: &[&[u32]]) -> Vec<MBlockInfo> {
        let mut blocks: Vec<MBlockInfo> = edges
            .iter()
            .map(|succs| MBlockInfo {
                ir: None,
                succs: succs.to_vec(),
                preds: Vec::new(),
                loop_depth: 0,
                cold: true,
            })
            .collect();
        for (b, succs) in edges.iter().enumerate() {
            for &s in *succs {
                blocks[s as usize].preds.push(b as u32);
            }
        }
        blocks
    }

    fn placed_order(edges: &[&[u32]], hot: usize) -> Vec<usize> {
        let blocks = graph(edges);
        let idom = super::super::dominators(&blocks);
        let mut placed: Vec<bool> = (0..blocks.len()).map(|b| b < hot).collect();
        let mut order: Vec<usize> = (0..hot).collect();
        append_cold_traces(&blocks, &idom, &mut placed, &mut order);
        let mut seen = vec![false; blocks.len()];
        for &b in &order {
            assert!(!seen[b]);
            assert!(b == 0 || seen[idom[b] as usize]);
            assert!(b == 0 || blocks[b].preds.iter().any(|&p| seen[p as usize]));
            seen[b] = true;
        }
        assert_eq!(order.len(), blocks.len());
        order
    }

    #[test]
    fn interleaved_cold_paths_become_fallthrough_chains() {
        let order = placed_order(&[&[1, 2], &[3, 4], &[], &[5], &[6], &[7], &[7], &[]], 3);
        assert_eq!(order, [0, 1, 2, 3, 5, 7, 4, 6]);
    }

    #[test]
    fn a_block_is_not_placed_before_its_dominator() {
        placed_order(
            &[&[1, 2], &[], &[3, 5], &[4], &[6], &[4, 6], &[2, 7], &[]],
            2,
        );
    }

    #[test]
    fn a_cold_arm_that_only_jumps_falls_into_its_join() {
        for leaves_first in [false, true] {
            let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
            let params = vec![TypeId::PTR, TypeId::I64];
            let func = mb.declare_function("cold_join", params, vec![], CallingConv::C);
            let mut fb = mb.build_function(func);
            let [entry, warm, exit, straight, forking, join, leave] =
                std::array::from_fn(|_| fb.create_block());
            for block in [straight, forking, join, leave] {
                fb.set_block_cold(block, true);
            }
            let (out, word) = (fb.param(0), fb.param(1));
            let (then, other) = if leaves_first {
                (leave, join)
            } else {
                (join, leave)
            };
            for (block, limit, then, other) in [
                (entry, 1, warm, straight),
                (warm, 2, forking, exit),
                (forking, 3, then, other),
            ] {
                fb.switch_to_block(block);
                let limit = fb.const_int(TypeId::I64, limit);
                let equal = fb.icmp(ICmpPred::Eq, word, limit);
                fb.branch(equal, then, other);
            }
            fb.switch_to_block(straight);
            fb.store(out, word, 8);
            fb.jump(join);
            for block in [exit, join, leave] {
                fb.switch_to_block(block);
                fb.ret(&[]);
            }
            fb.finish();
            let module = mb.finish();
            let function = module.defined_func(func).unwrap();
            let cfg = super::super::build_with_opt(function, OptLevel::Aggressive).unwrap();
            let position = |block: BlockId| cfg.ir_to_m[block.index()].unwrap();
            assert_eq!(position(join), position(straight) + 1);
        }
    }
}
