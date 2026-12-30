//! Shares pure expressions between a block that one side of a branch passes through and the
//! block where the paths meet.
//!
//! Neither block dominates the other, so scoped value numbering keeps both computations. The
//! meeting block runs on every path, which makes it free to compute its copy before the branch.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{BlockId, Function, InstId, InstLink, Opcode, ValueFlags, ValueId};

use crate::analysis::CfgInfo;
use crate::passes::util::const_int_of;

use super::gvn_promises::forget_wrap_promises;

/// Instructions of each block that are compared.
const MAX_SCANNED: usize = 48;

/// Moves expressions that `branch -> side -> meet` computes twice before the branch, where value
/// numbering finds the copy in `side`.
pub(super) fn hoist_shared(func: &mut Function, cfg: &CfgInfo) -> bool {
    let mut changed = false;
    for bi in 0..func.blocks.len() {
        let side = BlockId::from_usize(bi);
        let Some((branch, meet)) = surroundings(func, cfg, side) else {
            continue;
        };
        for (moved, copy) in shared_expressions(func, side, meet) {
            forget_promises(func, moved, copy);
            move_before(func, moved, func.blocks[branch.index()].last_inst);
            changed = true;
        }
    }
    changed
}

/// The branch before `side` and the block after it, when every path from that branch leads to
/// that block, directly or through one block.
fn surroundings(func: &Function, cfg: &CfgInfo, side: BlockId) -> Option<(BlockId, BlockId)> {
    let through = |block: BlockId| match (cfg.preds(block), cfg.succs(block)) {
        (&[before], &[after]) => Some((before, after)),
        _ => None,
    };
    let (branch, meet) = through(side)?;
    let paths = cfg.succs(branch);
    let all_meet = branch != meet
        && meet != side
        && cfg.preds(meet).len() >= 2
        && !func.blocks[side.index()].cold
        && func.insts[func.blocks[branch.index()].last_inst.index()].op == Opcode::Branch
        && paths.iter().all(|&s| s == meet || through(s) == Some((branch, meet)))
        && cfg.preds(meet).iter().all(|&p| p == branch || paths.contains(&p));
    all_meet.then_some((branch, meet))
}

/// Instructions of `meet` that only need values from before the branch, each with its copy in
/// `side`, in an order that keeps definitions ahead of uses.
fn shared_expressions(func: &Function, side: BlockId, meet: BlockId) -> Vec<(InstId, InstId)> {
    let candidates: Vec<InstId> = func
        .block_insts(side)
        .take(MAX_SCANNED)
        .filter(|iid| is_shareable(func.insts[iid.index()].op))
        .collect();
    if candidates.is_empty() {
        return Vec::new();
    }
    let mut same: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut unavailable: FxHashSet<ValueId> = FxHashSet::default();
    let mut shared = Vec::new();
    for iid in func.block_insts(meet).take(MAX_SCANNED) {
        let inst = func.insts[iid.index()];
        let movable = is_shareable(inst.op)
            && func
                .inst_raw_operands(&inst)
                .iter()
                .all(|&v| !unavailable.contains(&ValueId::new(v)));
        let copy = movable
            .then(|| candidates.iter().find(|&&c| computes_same(func, c, iid, &same)))
            .flatten();
        if let Some(&copy) = copy {
            same.insert(func.insts[copy.index()].result, inst.result);
            shared.push((iid, copy));
        } else {
            unavailable.insert(inst.result);
        }
    }
    let saves_nothing = shared.iter().all(|&(iid, _)| folds_into_uses(func, iid));
    if saves_nothing { Vec::new() } else { shared }
}

/// Constants and constant offsets from a pointer, which their users take as immediates.
fn folds_into_uses(func: &Function, iid: InstId) -> bool {
    let inst = &func.insts[iid.index()];
    match inst.op {
        Opcode::ConstInt => true,
        Opcode::PtrOffset => {
            let offset = func.inst_raw_operands(inst).get(1);
            offset.is_some_and(|&offset| const_int_of(func, ValueId::new(offset)).is_some())
        }
        _ => false,
    }
}

const fn is_shareable(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::ConstInt
            | Opcode::PtrOffset
            | Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::AShr
            | Opcode::ZExt
            | Opcode::SExt
            | Opcode::Trunc
    )
}

fn computes_same(
    func: &Function,
    copy: InstId,
    original: InstId,
    same: &FxHashMap<ValueId, ValueId>,
) -> bool {
    let (a, b) = (func.insts[copy.index()], func.insts[original.index()]);
    if a.op != b.op || func.value_type(a.result) != func.value_type(b.result) {
        return false;
    }
    if a.op == Opcode::ConstInt {
        return const_int_of(func, a.result) == const_int_of(func, b.result);
    }
    let (a_ops, b_ops) = (func.inst_raw_operands(&a), func.inst_raw_operands(&b));
    a.flags == b.flags
        && a.aux == b.aux
        && a_ops.len() == b_ops.len()
        && a_ops.iter().zip(b_ops).all(|(&x, &y)| {
            let (x, y) = (ValueId::new(x), ValueId::new(y));
            same.get(&x).copied().unwrap_or(x) == y
        })
}

/// Drops what either place promised about the value: a call in one of the blocks between may never
/// return, so neither place is certain to be reached from the branch.
fn forget_promises(func: &mut Function, moved: InstId, copy: InstId) {
    for iid in [moved, copy] {
        forget_wrap_promises(func, iid);
        forget_all_facts(func, func.insts[iid.index()].result);
    }
}

/// Drops what is known about `value` from the place it was computed at.
pub(super) fn forget_all_facts(func: &mut Function, value: ValueId) {
    func.values[value.index()].flags = ValueFlags::NONE;
    func.value_ranges.retain(|&(v, _)| v != value);
}

pub(super) fn move_before(func: &mut Function, iid: InstId, before: InstId) {
    func.unlink_inst(iid);
    let InstLink { prev, block, .. } = func.inst_links[before.index()];
    func.inst_links[iid.index()] = InstLink { prev, next: before, block };
    func.inst_links[before.index()].prev = iid;
    if prev.is_valid() {
        func.inst_links[prev.index()].next = iid;
    } else {
        func.blocks[block.index()].first_inst = iid;
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        BlockId, CallingConv, FunctionBuilder, ICmpPred, InstFlags, InterpConfig, InterpValue,
        ModuleBuilder, Opcode, TargetSpec, TypeId, ValueId,
    };
    use wz_target::OptLevel;

    use crate::fuzz::diff_check_pass;
    use crate::passes::GvnPass;
    use crate::pipeline::OptPipelineConfig;

    #[derive(Clone, Copy, PartialEq)]
    enum Shape {
        Direct,
        EmptyOtherSide,
        ColdSide,
        SecondEntry,
        BothTargets,
    }

    /// Computes `side(x)` on one path and `meet(x)` where the paths join again, and returns how
    /// many multiplications remain.
    fn multiplications(
        shape: Shape,
        side: impl Fn(&mut FunctionBuilder<'_>, ValueId) -> ValueId,
        meet: impl Fn(&mut FunctionBuilder<'_>, ValueId, ValueId) -> ValueId,
    ) -> usize {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let params = vec![TypeId::I64, TypeId::I64];
        let fid = mb.declare_function("f", params, vec![TypeId::I64], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let (x, y) = (b.param(0), b.param(1));
        let slot = b.create_slot(8, 8);
        let entry = b.create_block();
        let side_block = b.create_block();
        let meet_block = b.create_block();
        let other_side = b.create_block();
        let start = b.create_block();
        b.switch_to_block(entry);
        let zero = b.const_int(TypeId::I64, 0);
        let address = b.addr_of_slot(slot);
        b.store_with_flags(address, y, 8, InstFlags::VOLATILE);
        if shape == Shape::SecondEntry {
            let one = b.const_int(TypeId::I64, 1);
            let early = b.icmp(ICmpPred::Eq, y, one);
            b.branch(early, meet_block, start);
        } else {
            b.jump(start);
        }
        b.switch_to_block(start);
        let skip = b.icmp(ICmpPred::Eq, y, zero);
        let other = match shape {
            Shape::EmptyOtherSide => other_side,
            Shape::BothTargets => side_block,
            _ => meet_block,
        };
        b.branch(skip, other, side_block);
        b.switch_to_block(other_side);
        if shape == Shape::EmptyOtherSide {
            b.jump(meet_block);
        } else {
            b.ret(&[zero]);
        }
        b.switch_to_block(side_block);
        let stored = side(&mut b, x);
        b.store_with_flags(address, stored, 8, InstFlags::VOLATILE);
        b.jump(meet_block);
        b.switch_to_block(meet_block);
        let last = b.load_with_flags(address, TypeId::I64, 8, InstFlags::VOLATILE);
        let result = meet(&mut b, x, last);
        let sum = b.add(result, last);
        b.ret(&[sum]);
        b.finish();
        let mut module = mb.finish();
        module.defined_func_mut(fid).unwrap().blocks[1].cold = shape == Shape::ColdSide;
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, TargetSpec::host());
        let mut remaining = 0;
        for y in [0, 1, u64::MAX] {
            let args = [9, y].map(|v| InterpValue::Int { bits: u128::from(v), width: 64 });
            let config = InterpConfig::default();
            let after = diff_check_pass(&module, &GvnPass, fid, &args, cfg.clone(), config);
            let after = after.unwrap();
            let func = after.defined_func(fid).unwrap();
            remaining = (0..func.blocks.len())
                .flat_map(|bi| func.block_insts(BlockId::from_usize(bi)))
                .filter(|iid| func.insts[iid.index()].op == Opcode::Mul)
                .count();
        }
        remaining
    }

    fn scaled(b: &mut FunctionBuilder<'_>, x: ValueId, minus: u128) -> ValueId {
        let minus = b.const_int(TypeId::I64, minus);
        let less = b.sub(x, minus);
        let size = b.const_int(TypeId::I64, 48);
        b.mul(less, size)
    }

    #[test]
    fn an_expression_of_both_blocks_is_computed_once() {
        let count = multiplications(Shape::Direct, |b, x| scaled(b, x, 1), |b, x, _| scaled(b, x, 1));
        assert_eq!(count, 1);
    }

    #[test]
    fn an_empty_block_on_the_other_side_does_not_matter() {
        let scaled = |b: &mut FunctionBuilder<'_>, x| scaled(b, x, 1);
        assert_eq!(multiplications(Shape::EmptyOtherSide, scaled, |b, x, _| scaled(b, x)), 1);
    }

    #[test]
    fn a_meeting_block_with_another_entry_keeps_its_copy() {
        let scaled = |b: &mut FunctionBuilder<'_>, x| scaled(b, x, 1);
        assert_eq!(multiplications(Shape::SecondEntry, scaled, |b, x, _| scaled(b, x)), 2);
    }

    #[test]
    fn different_expressions_stay_apart() {
        let count = multiplications(Shape::Direct, |b, x| scaled(b, x, 1), |b, x, _| scaled(b, x, 2));
        assert_eq!(count, 2);
    }

    #[test]
    fn an_expression_of_a_value_from_the_meeting_block_stays_there() {
        let count =
            multiplications(Shape::Direct, |b, x| scaled(b, x, 1), |b, _, last| scaled(b, last, 1));
        assert_eq!(count, 2);
    }

    #[test]
    fn a_cold_side_block_does_not_move_work() {
        let count = multiplications(Shape::ColdSide, |b, x| scaled(b, x, 1), |b, x, _| scaled(b, x, 1));
        assert_eq!(count, 2);
    }

    #[test]
    fn a_block_both_targets_lead_to_is_not_a_side() {
        let scaled = |b: &mut FunctionBuilder<'_>, x| scaled(b, x, 1);
        assert_eq!(multiplications(Shape::BothTargets, scaled, |b, x, _| scaled(b, x)), 1);
    }

    /// The other side may end the program, so the hoisted copy must not promise that `x - 1` does
    /// not wrap.
    #[test]
    fn a_hoisted_expression_promises_nothing() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function("f", vec![TypeId::I64; 2], vec![TypeId::I64], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let (x, y) = (b.param(0), b.param(1));
        let slot = b.create_slot(8, 8);
        let (entry, side, meet) = (b.create_block(), b.create_block(), b.create_block());
        let shared = |b: &mut FunctionBuilder<'_>| {
            let one = b.const_int(TypeId::I64, 1);
            let less = b.binop(Opcode::Sub, InstFlags::NUW, x, one);
            let size = b.const_int(TypeId::I64, 48);
            b.binop(Opcode::Mul, InstFlags::NUW, less, size)
        };
        b.switch_to_block(entry);
        let zero = b.const_int(TypeId::I64, 0);
        let address = b.addr_of_slot(slot);
        let skip = b.icmp(ICmpPred::Eq, y, zero);
        b.branch(skip, meet, side);
        b.switch_to_block(side);
        let value = shared(&mut b);
        b.store_with_flags(address, value, 8, InstFlags::VOLATILE);
        b.jump(meet);
        b.switch_to_block(meet);
        let value = shared(&mut b);
        b.ret(&[value]);
        b.finish();
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, TargetSpec::host());
        let args = [9, 1].map(|bits| InterpValue::Int { bits, width: 64 });
        let after =
            diff_check_pass(&module, &GvnPass, fid, &args, cfg, InterpConfig::default()).unwrap();
        let func = after.defined_func(fid).unwrap();
        let hoisted: Vec<_> = func
            .block_insts(BlockId::from_usize(0))
            .map(|iid| func.insts[iid.index()])
            .filter(|inst| matches!(inst.op, Opcode::Sub | Opcode::Mul))
            .collect();
        assert_eq!(hoisted.len(), 2);
        assert!(hoisted.iter().all(|inst| !inst.flags.contains(InstFlags::NUW)));
    }
}
