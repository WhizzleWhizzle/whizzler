//! Splits a global address that two conditional blocks share into one address for each.

use rustc_hash::FxHashMap;
use wz_ir::{BlockId, Function, InstId, Opcode, ValueId};

use super::{
    clone_pure_inst_before, conditional_sink_hops, find_insert_point, for_each_safe_inst_use,
    is_non_eh_block,
};
use crate::analysis::{CfgInfo, DomTree, LoopForest};
use crate::passes::util::{batch_unlink_insts_clean, operand_pool_span};

/// Blocks that may each get a copy. A path meets both at worst, so with even branches the copies
/// run no more often than the shared address did.
const MAX_USE_BLOCKS: usize = 2;

/// The instructions that read an address, or `None` after a use that keeps it where it is.
type Readers = Option<Vec<InstId>>;

fn global_address_readers(func: &Function, cfg: &CfgInfo) -> Vec<(InstId, Vec<InstId>)> {
    let mut readers: FxHashMap<ValueId, Readers> = FxHashMap::default();
    let mut addresses = Vec::new();
    for &bb in cfg.rpo() {
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if inst.op == Opcode::AddrOfGlobal && cfg.succs(bb).len() >= 2 {
                addresses.push(iid);
                readers.insert(inst.result, Some(Vec::new()));
            }
        }
    }
    if addresses.is_empty() {
        return Vec::new();
    }
    for &bb in cfg.rpo() {
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            for_each_safe_inst_use(func, inst, |value| {
                let Some(entry) = readers.get_mut(&value) else {
                    return;
                };
                let reads_base = matches!(inst.op, Opcode::PtrOffset | Opcode::Load)
                    && func.inst_raw_operands(inst).iter().filter(|&&op| op == value.raw()).count()
                        == 1
                    && func.inst_raw_operands(inst)[0] == value.raw();
                match entry {
                    Some(list) if reads_base => list.push(iid),
                    _ => *entry = None,
                }
            });
        }
    }
    addresses
        .into_iter()
        .filter_map(|iid| {
            let list = readers.remove(&func.insts[iid.index()].result)??;
            Some((iid, list))
        })
        .collect()
}

fn use_blocks(func: &Function, readers: &[InstId]) -> Vec<BlockId> {
    let mut blocks = Vec::new();
    for reader in readers {
        let bb = func.inst_links[reader.index()].block;
        if !blocks.contains(&bb) {
            blocks.push(bb);
        }
    }
    blocks
}

/// Copies the address of a global from a branching block into the two blocks that read it when
/// each of them runs only for some outcomes of the branches in between, neither of them always
/// runs after the other, and neither is in a deeper loop.
pub(super) fn split_global_addresses(
    func: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
) -> bool {
    let no_calls = vec![false; func.blocks.len()];
    let mut dead = Vec::new();
    for (address, readers) in global_address_readers(func, cfg) {
        let def_bb = func.inst_links[address.index()].block;
        let blocks = use_blocks(func, &readers);
        if blocks.len() != MAX_USE_BLOCKS
            || dom.dominates(blocks[0], blocks[1])
            || dom.dominates(blocks[1], blocks[0])
        {
            continue;
        }
        let depth = loops.loop_depth(def_bb);
        let is_conditional = |bb: BlockId| {
            bb != def_bb
                && dom.dominates(def_bb, bb)
                && loops.loop_depth(bb) <= depth
                && is_non_eh_block(func, bb)
                && conditional_sink_hops(func, def_bb, bb, cfg, dom, &no_calls).is_some()
        };
        if !blocks.iter().all(|&bb| is_conditional(bb)) {
            continue;
        }
        let inst = func.insts[address.index()];
        let sites: Option<Vec<InstId>> =
            blocks.iter().map(|&bb| find_insert_point(func, bb, inst.result)).collect();
        let Some(sites) = sites else {
            continue;
        };
        for (&bb, before) in blocks.iter().zip(sites) {
            let copy = clone_pure_inst_before(func, inst, before);
            for &reader in &readers {
                if func.inst_links[reader.index()].block == bb {
                    let reader = func.insts[reader.index()];
                    let (start, _) = operand_pool_span(func, &reader);
                    func.operand_pool[start] = copy.raw();
                }
            }
        }
        dead.push(address);
    }
    batch_unlink_insts_clean(func, &dead);
    !dead.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_pipeline;
    use crate::passes::SinkColdDefsPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{DataSection, InterpConfig, InterpValue, ModuleBuilder, TypeId};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    /// Which of the two reads of the table depend on a condition.
    #[derive(Clone, Copy, PartialEq)]
    enum Reads {
        BothConditional,
        SecondAlways,
    }

    /// Reads a table in one or two conditional blocks and returns the address computations left
    /// in the entry block and in the whole function.
    fn addresses_left(reads: Reads) -> (usize, usize) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let table = mb.add_data("TABLE", 8, DataSection::Rodata, (0..16).collect());
        let params = vec![TypeId::I1, TypeId::I1];
        let fid = mb.declare_function("reads", params, vec![TypeId::I64], CallingConv::Rust);
        let mut fb = mb.build_function(fid);
        let (first, second) = (fb.param(0), fb.param(1));
        let [entry, read_a, between, read_b, end] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        let base = fb.addr_of_data(table);
        let zero = fb.const_int(TypeId::I64, 0);
        let eight = fb.const_int(TypeId::I64, 8);
        fb.branch(first, read_a, between);
        fb.switch_to_block(read_a);
        let field = fb.ptr_offset(base, eight);
        let a = fb.load(field, TypeId::I64, 8);
        fb.jump(between);
        fb.switch_to_block(between);
        let (_, sum) = fb.phi(TypeId::I64, &[(entry, zero), (read_a, a)]);
        if reads == Reads::SecondAlways {
            fb.jump(read_b);
        } else {
            fb.branch(second, read_b, end);
        }
        fb.switch_to_block(read_b);
        let b = fb.load(base, TypeId::I64, 8);
        let total = fb.add(sum, b);
        fb.ret(&[total]);
        fb.switch_to_block(end);
        fb.ret(&[sum]);
        fb.finish();
        let module = mb.finish();
        let config = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(config);
        pipe.add_function_pass(SinkColdDefsPass);
        let mut left = (0, 0);
        for flags in 0..4u128 {
            let args = [InterpValue::int(flags & 1, 1), InterpValue::int(flags >> 1, 1)];
            let limits = InterpConfig::default();
            let after = diff_check_pipeline(&module, &pipe, fid, &args, limits).unwrap();
            let func = after.defined_func(fid).unwrap();
            let count = |bb: BlockId| {
                func.block_insts(bb)
                    .filter(|iid| func.insts[iid.index()].op == Opcode::AddrOfGlobal)
                    .count()
            };
            let all = (0..func.blocks.len()).map(|bb| count(BlockId::from_usize(bb))).sum();
            left = (count(entry), all);
        }
        left
    }

    #[test]
    fn two_conditional_readers_each_compute_the_address() {
        assert_eq!(addresses_left(Reads::BothConditional), (0, 2));
    }

    #[test]
    fn an_address_that_is_always_read_stays_shared() {
        assert_eq!(addresses_left(Reads::SecondAlways), (1, 1));
    }
}
