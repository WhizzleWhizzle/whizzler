use super::*;

/// Recognizes integer `Select(ICmp(pred, a, b), a, b)` (and swapped arm order).
pub(super) fn match_int_minmax(
    func: &Function,
    sel_iid: InstId,
) -> Option<(MinMaxOp, InstId, ValueId, ValueId)> {
    let sel = func.insts[sel_iid.index()];
    if sel.op != Opcode::Select || !sel.result.is_valid() {
        return None;
    }
    let ty = func.value_type(sel.result)?;
    ty.int_bits()?;
    let sops = func.inst_raw_operands(&sel);
    if sops.len() < 3 {
        return None;
    }
    let (cond, tv, fv) = (
        ValueId::new(sops[0]),
        ValueId::new(sops[1]),
        ValueId::new(sops[2]),
    );
    let (cmp_iid, cmp) = def_inst_id(func, cond)?;
    if cmp.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(cmp.aux)?;
    let cops = func.inst_raw_operands(&cmp);
    if cops.len() < 2 {
        return None;
    }
    let (ca, cb) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
    let norm_pred = if (ca, cb) == (tv, fv) {
        pred
    } else if (ca, cb) == (fv, tv) {
        invert_pred(pred)
    } else {
        return None;
    };
    let kind = match norm_pred {
        ICmpPred::Sgt | ICmpPred::Sge => MinMaxOp::SMax,
        ICmpPred::Slt | ICmpPred::Sle => MinMaxOp::SMin,
        ICmpPred::Ugt | ICmpPred::Uge => MinMaxOp::UMax,
        ICmpPred::Ult | ICmpPred::Ule => MinMaxOp::UMin,
        _ => return None,
    };
    Some((kind, cmp_iid, tv, fv))
}

pub(super) fn depends_on_val_in_block(
    func: &Function,
    bb: BlockId,
    start: ValueId,
    target: ValueId,
    depth: u8,
) -> bool {
    if start == target {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let Some((iid, inst)) = def_inst_id(func, start) else {
        return false;
    };
    if func.inst_links[iid.index()].block != bb || inst.op == Opcode::Phi {
        return false;
    }
    let mut found = false;
    for_each_inst_value_use(func, &inst, |u| {
        if !found && depends_on_val_in_block(func, bb, u, target, depth - 1) {
            found = true;
        }
    });
    found
}
