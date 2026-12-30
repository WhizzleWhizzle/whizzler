//! Sinks a load past the branches that do not need its value.

use wz_ir::{BlockId, Function, Inst, InstFlags, InstId, Opcode, ValueFlags, ValueId};

use super::{
    conditional_sink_hops, dom_lca, find_insert_point, for_each_safe_inst_use, is_non_eh_block,
    is_sinkable_pure_alu, move_inst_before,
};
use crate::analysis::{CfgInfo, DomTree, LoopForest};

/// Longest chain of single-use address arithmetic that moves along with its load.
const MAX_ADDRESS_STEPS: usize = 4;

/// Whether a load may move past `inst`. Only instructions known to write no memory, end no
/// allocation and order no other access qualify.
fn leaves_memory_alone(inst: &Inst) -> bool {
    match inst.op {
        Opcode::Load => !inst.flags.contains(InstFlags::VOLATILE),
        Opcode::ConstInt
        | Opcode::ConstFloat
        | Opcode::ConstZero
        | Opcode::ConstUndef
        | Opcode::ConstPoison
        | Opcode::ConstVec
        | Opcode::Phi
        | Opcode::Neg
        | Opcode::Not
        | Opcode::PtrOffset
        | Opcode::PtrToInt
        | Opcode::IntToPtr
        | Opcode::AddrOfGlobal
        | Opcode::AddrOfSlot
        | Opcode::FAdd
        | Opcode::FSub
        | Opcode::FMul
        | Opcode::FDiv
        | Opcode::FNeg
        | Opcode::FAbs
        | Opcode::FCmp
        | Opcode::SIToFP
        | Opcode::UIToFP
        | Opcode::SDiv
        | Opcode::UDiv
        | Opcode::SRem
        | Opcode::URem
        | Opcode::Jump
        | Opcode::Branch
        | Opcode::Switch => true,
        op => is_sinkable_pure_alu(op),
    }
}

/// Loads at the end of branching blocks that nothing after them in the block can change.
fn movable_loads(func: &Function, cfg: &CfgInfo) -> Vec<InstId> {
    let mut loads = Vec::new();
    for &bb in cfg.rpo() {
        if cfg.succs(bb).len() < 2 {
            continue;
        }
        let mut iid = func.blocks[bb.index()].last_inst;
        while iid.is_valid() {
            let inst = &func.insts[iid.index()];
            if !leaves_memory_alone(inst) {
                break;
            }
            if inst.op == Opcode::Load && inst.result.is_valid() {
                loads.push(iid);
            }
            iid = func.inst_links[iid.index()].prev;
        }
    }
    loads
}

/// The blocks that need each value, with a phi's operand counted at the block above the phi.
struct Uses(Vec<Vec<BlockId>>);

impl Uses {
    fn new(func: &Function, cfg: &CfgInfo, dom: &DomTree) -> Self {
        let mut blocks = vec![Vec::new(); func.values.len()];
        for &bb in cfg.rpo() {
            for iid in func.block_insts(bb) {
                let inst = &func.insts[iid.index()];
                let is_placed_above = inst.op == Opcode::Phi || inst.op.is_eh_pad();
                let user = if is_placed_above { dom.idom(bb).unwrap_or(bb) } else { bb };
                for_each_safe_inst_use(func, inst, |value| blocks[value.index()].push(user));
            }
        }
        Self(blocks)
    }

    /// The lowest block that dominates every use of `value`.
    fn dominator(&self, dom: &DomTree, value: ValueId) -> Option<BlockId> {
        self.0[value.index()].iter().copied().reduce(|a, b| dom_lca(dom, a, b))
    }

    fn is_needed_below(&self, dom: &DomTree, value: ValueId, bb: BlockId) -> bool {
        self.0[value.index()].iter().any(|&user| dom.dominates(bb, user))
    }
}

/// Whether every path from the end of `from` to the start of `to` is one chain of blocks that
/// leave memory alone.
fn is_quiet_chain(func: &Function, cfg: &CfgInfo, from: BlockId, to: BlockId) -> bool {
    let mut cur = to;
    for _ in 0..func.blocks.len() {
        let &[pred] = cfg.preds(cur) else {
            return false;
        };
        if pred == from {
            return true;
        }
        if !func.block_insts(pred).all(|iid| leaves_memory_alone(&func.insts[iid.index()])) {
            return false;
        }
        cur = pred;
    }
    false
}

/// The place in `bb` for a load of `value`: before its first use and before any write.
fn load_site(func: &Function, bb: BlockId, value: ValueId) -> Option<InstId> {
    let site = find_insert_point(func, bb, value)?;
    func.block_insts(bb).find(|&iid| {
        let inst = &func.insts[iid.index()];
        iid == site || !leaves_memory_alone(inst)
    })
}

fn is_address_step(op: Opcode) -> bool {
    matches!(op, Opcode::PtrOffset | Opcode::AddrOfSlot | Opcode::AddrOfGlobal)
        || is_sinkable_pure_alu(op)
}

/// The arithmetic in the block of `load` that only its address needs, from the load upwards, or
/// `None` when moving all of it to `target` would keep some input alive for longer.
fn address_steps(
    func: &Function,
    dom: &DomTree,
    uses: &Uses,
    load: InstId,
    target: BlockId,
) -> Option<Vec<InstId>> {
    let def_bb = func.inst_links[load.index()].block;
    let mut steps = Vec::new();
    let mut pending = vec![load];
    while let Some(user) = pending.pop() {
        let mut inputs = Vec::new();
        for_each_safe_inst_use(func, &func.insts[user.index()], |value| inputs.push(value));
        for value in inputs {
            let meta = func.value_meta(value)?;
            if meta.flags.contains(ValueFlags::CONST)
                || uses.is_needed_below(dom, value, target)
            {
                continue;
            }
            let def = InstId::new(meta.def);
            let moves = !meta.flags.contains(ValueFlags::IS_PARAM)
                && uses.0[value.index()].len() == 1
                && func.inst_links[def.index()].block == def_bb
                && steps.len() < MAX_ADDRESS_STEPS
                && is_address_step(func.insts[def.index()].op);
            if !moves {
                return None;
            }
            steps.push(def);
            pending.push(def);
        }
    }
    Some(steps)
}

/// Moves loads out of branching blocks into the arm that reads them. The path to the arm holds
/// nothing that could change the memory, the arm is in no deeper loop, and what the address is
/// computed from is needed in the arm anyway.
pub(super) fn sink_conditional_loads(
    func: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
) -> bool {
    let loads = movable_loads(func, cfg);
    if loads.is_empty() {
        return false;
    }
    let uses = Uses::new(func, cfg, dom);
    let no_calls = vec![false; func.blocks.len()];
    let mut changed = false;
    for load in loads {
        let value = func.insts[load.index()].result;
        let def_bb = func.inst_links[load.index()].block;
        let Some(target) = uses.dominator(dom, value) else {
            continue;
        };
        if target.is_invalid()
            || target == def_bb
            || !dom.dominates(def_bb, target)
            || loops.loop_depth(target) > loops.loop_depth(def_bb)
            || !is_non_eh_block(func, target)
            || conditional_sink_hops(func, def_bb, target, cfg, dom, &no_calls).is_none()
            || !is_quiet_chain(func, cfg, def_bb, target)
        {
            continue;
        }
        let Some(site) = load_site(func, target, value) else {
            continue;
        };
        let Some(steps) = address_steps(func, dom, &uses, load, target) else {
            continue;
        };
        move_inst_before(func, load, site);
        let mut below = load;
        for step in steps {
            move_inst_before(func, step, below);
            below = step;
        }
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_pipeline;
    use crate::passes::SinkColdDefsPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{FunctionBuilder, InterpConfig, InterpValue, ModuleBuilder, SlotId, TypeId};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    /// What stands between a load and the arm of a branch that reads it.
    #[derive(Clone, Copy, PartialEq)]
    enum Between {
        Nothing,
        StoreBeforeBranch,
        StoreInArm,
        StoreInMiddleBlock,
        ReadByBothArms,
    }

    fn store(fb: &mut FunctionBuilder<'_>, slot: SlotId, value: ValueId) {
        let address = fb.addr_of_slot(slot);
        fb.store(address, value, 8);
    }

    /// Loads from a slot before a branch and returns whether the load is still there after the
    /// pass, and whether it is above the first store of its new block.
    fn placement(between: Between) -> (bool, bool) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let params = vec![TypeId::I64, TypeId::I1];
        let fid = mb.declare_function("pick", params, vec![TypeId::I64], CallingConv::Rust);
        let mut fb = mb.build_function(fid);
        let slot = fb.create_slot(8, 8);
        let (x, flag) = (fb.param(0), fb.param(1));
        let [entry, middle, arm, other] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        let seven = fb.const_int(TypeId::I64, 7);
        store(&mut fb, slot, x);
        let address = fb.addr_of_slot(slot);
        let loaded = fb.load(address, TypeId::I64, 8);
        if between == Between::StoreBeforeBranch {
            store(&mut fb, slot, seven);
        }
        fb.branch(flag, middle, other);
        fb.switch_to_block(middle);
        if between == Between::StoreInMiddleBlock {
            store(&mut fb, slot, seven);
        }
        fb.jump(arm);
        fb.switch_to_block(arm);
        if between == Between::StoreInArm {
            store(&mut fb, slot, seven);
        }
        let sum = fb.add(loaded, seven);
        fb.ret(&[sum]);
        fb.switch_to_block(other);
        fb.ret(&[if between == Between::ReadByBothArms { loaded } else { x }]);
        fb.finish();
        let module = mb.finish();
        let config = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(config);
        pipe.add_function_pass(SinkColdDefsPass);
        let mut place = (false, false);
        for flag in [0, 1] {
            let args = [InterpValue::i64(35), InterpValue::int(flag, 1)];
            let limits = InterpConfig::default();
            let after = diff_check_pipeline(&module, &pipe, fid, &args, limits).unwrap();
            let func = after.defined_func(fid).unwrap();
            let ops = |bb: BlockId| {
                let insts = func.block_insts(bb).map(|iid| func.insts[iid.index()].op);
                insts
                    .filter(|op| matches!(op, Opcode::Load | Opcode::Store))
                    .collect::<Vec<_>>()
            };
            place = (ops(entry).contains(&Opcode::Load), ops(arm).first() == Some(&Opcode::Load));
        }
        place
    }

    #[test]
    fn a_load_that_one_arm_reads_moves_there() {
        assert_eq!(placement(Between::Nothing), (false, true));
    }

    #[test]
    fn a_load_stays_above_the_writes_of_its_arm() {
        assert_eq!(placement(Between::StoreInArm), (false, true));
    }

    #[test]
    fn a_load_stays_before_a_write_on_the_way() {
        assert_eq!(placement(Between::StoreBeforeBranch), (true, false));
        assert_eq!(placement(Between::StoreInMiddleBlock), (true, false));
    }

    #[test]
    fn a_load_that_both_arms_read_stays() {
        assert_eq!(placement(Between::ReadByBothArms), (true, false));
    }
}
