use super::*;

/// Returns `true` when `pred` enters `target` because a value is not all ones.
///
/// All ones is a marker that ordinary values never hold (a dangling `rc::Weak`, "not found"),
/// so the arm for every other value is the usual path.
pub(super) fn is_not_all_ones_edge(func: &Function, pred: BlockId, target: BlockId) -> bool {
    let term = func.insts[func.blocks[pred.index()].last_inst.index()];
    if term.op != Opcode::Branch {
        return false;
    }
    let ops = func.inst_raw_operands(&term);
    let (then_bb, else_bb) = (BlockId::new(ops[1]), BlockId::new(ops[2]));
    if then_bb == else_bb {
        return false;
    }
    let Some(cmp) = func
        .value_meta(ValueId::new(ops[0]))
        .filter(|meta| !meta.flags.contains(ValueFlags::IS_PARAM))
        .and_then(|meta| func.insts.get(meta.def as usize))
    else {
        return false;
    };
    let usual = match (cmp.op, ICmpPred::from_u16(cmp.aux)) {
        (Opcode::ICmp, Some(ICmpPred::Ne)) => then_bb,
        (Opcode::ICmp, Some(ICmpPred::Eq)) => else_bb,
        _ => return false,
    };
    usual == target
        && func.inst_raw_operands(cmp).iter().take(2).any(|&operand| {
            const_int_of(func, ValueId::new(operand))
                .is_some_and(|(value, bits)| bits == 64 && value as u64 == u64::MAX)
        })
}

/// Returns `Some((edge_weight, other_weight))` if `pred` terminates in a non-degenerate
/// `Branch` with `branch_weights` attached and `target` is one of its two successors.
pub(super) fn branch_weight_for_edge(func: &Function, pred: BlockId, target: BlockId) -> Option<(u64, u64)> {
    let (tw, fw) = func.branch_weight(pred)?;
    let last = func.blocks[pred.index()].last_inst;
    if last.is_invalid() {
        return None;
    }
    let term = func.insts[last.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let ops = func.inst_raw_operands(&term);
    if ops.len() < 3 {
        return None;
    }
    let then_bb = BlockId::new(ops[1]);
    let else_bb = BlockId::new(ops[2]);
    if then_bb == else_bb {
        return None;
    }
    if then_bb == target {
        Some((u64::from(tw), u64::from(fw)))
    } else if else_bb == target {
        Some((u64::from(fw), u64::from(tw)))
    } else {
        None
    }
}
