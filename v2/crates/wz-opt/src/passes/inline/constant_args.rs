//! Calls that build a value in a local slot from constants.

use wz_ir::{BlockId, Function, Inst, Opcode, ValueId};

use super::{call_arg_operands, const_int_of};
use crate::analysis::{CfgInfo, ptr_base_slot};
use crate::passes::util::for_each_inst_value_use;

const MAX_INSTS: usize = 200;
const MAX_SITES: usize = 4;
const FOLDED_THRESHOLD: u32 = 600;
const MAX_SHARED_INSTS: usize = 90;
const MIN_SHARED_DECISIONS: usize = 2;

/// The least inline threshold for a call that builds a value in a local slot, when inlining it
/// folds branches of the callee and exposes the fields it writes to scalar replacement.
///
/// With only constant arguments, a constructor marked `#[inline]` folds as a whole. Otherwise the
/// constants must decide several branches of a small callee without loops.
pub(super) fn constructor_threshold(
    caller: &Function,
    call: &Inst,
    callee: &Function,
    callee_insts: usize,
    sites: usize,
) -> Option<u32> {
    if callee.sig.sret_index() != Some(0) || callee_insts > MAX_INSTS {
        return None;
    }
    let (&dst, args) = call_arg_operands(caller, call).split_first()?;
    ptr_base_slot(caller, ValueId::new(dst))?;
    let is_const: Vec<bool> =
        args.iter().map(|&arg| const_int_of(caller, ValueId::new(arg)).is_some()).collect();
    let consts = is_const.iter().filter(|&&known| known).count();
    if consts < 2 {
        return None;
    }
    if consts == args.len() && callee.meta.inline_hint && sites <= MAX_SITES {
        return Some(FOLDED_THRESHOLD);
    }
    let folds = callee_insts <= MAX_SHARED_INSTS
        && decided_branches(callee, &is_const).is_some_and(|n| n >= MIN_SHARED_DECISIONS);
    folds.then_some(u32::MAX)
}

/// How many branches of `callee` depend only on the parameters after the first that `is_const`
/// marks. `None` when the callee has a loop.
fn decided_branches(callee: &Function, is_const: &[bool]) -> Option<usize> {
    let cfg = CfgInfo::compute(callee);
    let mut known = vec![false; callee.values.len()];
    for (&param, &constant) in callee.params.iter().skip(1).zip(is_const) {
        known[param.index()] = constant;
    }
    let mut seen = vec![false; callee.blocks.len()];
    let mut decided = 0;
    for &bb in cfg.rpo() {
        seen[bb.index()] = true;
        if cfg.succs(bb).iter().any(|succ: &BlockId| seen[succ.index()]) {
            return None;
        }
        for id in callee.block_insts(bb) {
            let inst = callee.insts[id.index()];
            let is_known = |raw: u32| known.get(raw as usize).copied().unwrap_or(false);
            if matches!(inst.op, Opcode::Branch | Opcode::Switch) {
                decided += usize::from(is_known(callee.inst_raw_operands(&inst)[0]));
            } else if inst.result.is_valid() && folds_on_constants(inst.op) {
                let mut all_known = true;
                for_each_inst_value_use(callee, &inst, |v| {
                    all_known &= is_known(v.raw());
                });
                known[inst.result.index()] = all_known;
            }
        }
    }
    Some(decided)
}

fn folds_on_constants(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::ConstInt
            | Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Not
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::AShr
            | Opcode::ICmp
            | Opcode::Select
            | Opcode::Trunc
            | Opcode::ZExt
            | Opcode::SExt
    )
}

#[cfg(test)]
#[path = "constant_args_tests.rs"]
mod tests;
