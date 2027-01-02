use wz_ir::{BlockId, ConstData, Function, ICmpPred, Opcode, TypeId, ValueFlags, ValueId};

// In a nested traversal, prefer the off-diagonal path when the inner
// induction variable is compared to an outer phi. Require one outer
// element per step, including strides folded into the IV by strength reduction.
pub(super) fn counter_edge_weights(f: &Function, bb: BlockId, cond: u32) -> Option<(u32, u32)> {
    let definition = |v| {
        let m = f.value_meta(v)?;
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        Some((f.insts[m.def as usize], f.inst_links[m.def as usize].block))
    };
    let (cmp, _) = definition(ValueId::new(cond))?;
    if cmp.op != Opcode::ICmp {
        return None;
    }
    let weights = match ICmpPred::from_u16(cmp.aux)? {
        ICmpPred::Eq => (1, 16),
        ICmpPred::Ne => (16, 1),
        _ => return None,
    };
    let &[lhs, rhs] = f.inst_raw_operands(&cmp) else {
        return None;
    };
    // Arrays of records often compare element offsets after applying
    // the same constant stride to each counter. Look through that scale
    // for layout only. Never change the comparison itself.
    let scaled = |raw| {
        let (op, block) = definition(ValueId::new(raw))?;
        if op.op != Opcode::Shl {
            return Some((op, block, 0));
        }
        let &[v, k] = f.inst_raw_operands(&op) else {
            return None;
        };
        let (amount, _) = definition(ValueId::new(k))?;
        if amount.op != Opcode::ConstInt {
            return None;
        }
        let ConstData::Int(n @ 1..=8) = *f.aux_consts.get(amount.ops_start as usize)? else {
            return None;
        };
        let (phi, block) = definition(ValueId::new(v))?;
        Some((phi, block, n))
    };
    let (a, x, ax) = scaled(lhs)?;
    let (b, y, by) = scaled(rhs)?;
    if x == y || (x != bb && y != bb) || a.op != Opcode::Phi || b.op != Opcode::Phi {
        return None;
    }
    let (iv, inner, outer) = if x == bb { (a, ax, by) } else { (b, by, ax) };
    // A remaining left shift scales the increment as well as the index.
    let step = 1u128 << outer.checked_sub(inner)?;
    let mut inc = false;
    let mut init = false;
    if f.inst_raw_operands(&iv).len() != 4 {
        return None;
    }
    for (_, v) in f.phi_incomings(&iv) {
        let (op, _) = definition(v)?;
        match op.op {
            Opcode::ConstInt | Opcode::ConstZero => init = true,
            Opcode::Add => {
                let &[i, k] = f.inst_raw_operands(&op) else {
                    return None;
                };
                let (delta, _) = definition(ValueId::new(k))?;
                inc = i == iv.result.raw()
                    && delta.op == Opcode::ConstInt
                    && matches!(f.aux_consts.get(delta.ops_start as usize), Some(ConstData::Int(n)) if *n == step);
            }
            _ => return None,
        }
    }
    (init && inc).then_some(weights)
}

/// Static branch-weight fallback for unweighted non-loop diamond branches comparing
/// a wide integer (`I64`) against `0` (`x != 0` likely) or an unsigned upper bound
/// `>= 0x7ff` (`x < bound` likely, e.g. IEEE-754 finite-exponent guards).
pub(super) fn static_icmp_branch_weight(f: &Function, cond_raw: u32) -> Option<(u32, u32)> {
    let cond = ValueId::new(cond_raw);
    let meta = f.value_meta(cond)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = f.insts.get(meta.def as usize)?;
    if inst.op != Opcode::ICmp {
        return None;
    }
    let ops = f.inst_raw_operands(inst);
    if ops.len() < 2 {
        return None;
    }
    let pred = ICmpPred::from_u16(inst.aux)?;
    let const_u64 = |v: ValueId| -> Option<(u64, u8)> {
        let vm = f.value_meta(v)?;
        if vm.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let bits = vm.ty.int_bits()?;
        let di = f.insts.get(vm.def as usize)?;
        match di.op {
            Opcode::ConstZero => Some((0, bits)),
            Opcode::ConstInt => match f.aux_consts.get(di.ops_start as usize) {
                Some(&ConstData::Int(c)) => u64::try_from(c).ok().map(|v| (v, bits)),
                _ => None,
            },
            _ => None,
        }
    };
    let lhs = ValueId::new(ops[0]);
    let rhs = ValueId::new(ops[1]);
    let (p, c, bits) = if let Some((c, b)) = const_u64(rhs) {
        (pred, c, b)
    } else if let Some((c, b)) = const_u64(lhs) {
        let swapped = match pred {
            ICmpPred::Eq => ICmpPred::Eq,
            ICmpPred::Ne => ICmpPred::Ne,
            ICmpPred::Ult => ICmpPred::Ugt,
            ICmpPred::Ule => ICmpPred::Uge,
            ICmpPred::Ugt => ICmpPred::Ult,
            ICmpPred::Uge => ICmpPred::Ule,
            _ => return None,
        };
        (swapped, c, b)
    } else {
        return None;
    };
    match (p, c, bits) {
        (ICmpPred::Eq, 0, 64) => Some((37, 63)),
        (ICmpPred::Ne, 0, 64) => Some((63, 37)),
        (ICmpPred::Ult, 0x7ff..=u64::MAX, 32 | 64) => Some((63, 37)),
        (ICmpPred::Uge, 0x7ff..=u64::MAX, 32 | 64) => Some((37, 63)),
        _ => None,
    }
}

/// A pointer that is compared with null usually points somewhere.
pub(super) fn pointer_branch_weight(f: &Function, cond_raw: u32) -> Option<(u32, u32)> {
    let definition = |v: ValueId| {
        let meta = f.value_meta(v)?;
        (!meta.flags.contains(ValueFlags::IS_PARAM)).then(|| f.insts[meta.def as usize])
    };
    let test = definition(ValueId::new(cond_raw))?;
    if test.op != Opcode::ICmp {
        return None;
    }
    let &[pointer, null] = f.inst_raw_operands(&test) else {
        return None;
    };
    if f.value_type(ValueId::new(pointer)) != Some(TypeId::PTR)
        || definition(ValueId::new(null))?.op != Opcode::ConstZero
    {
        return None;
    }
    match ICmpPred::from_u16(test.aux)? {
        ICmpPred::Eq => Some((24, 40)),
        ICmpPred::Ne => Some((40, 24)),
        _ => None,
    }
}

/// Infers branch weights when an unweighted branch condition is a `Phi` (or `ICmp(Eq|Ne, Phi, C)`)
/// that receives at least one cold incoming edge and every non-cold incoming edge evaluates to
/// the same constant boolean outcome (e.g. `Mutex::unlock`'s `guard.panicking` fast path).
pub(super) fn phi_cold_branch_weight(
    f: &Function,
    ir_cold: &[bool],
    cond_raw: u32,
) -> Option<(u32, u32)> {
    let const_u128 = |v: ValueId| -> Option<u128> {
        let m = f.value_meta(v)?;
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let d = f.insts.get(m.def as usize)?;
        match d.op {
            Opcode::ConstZero => Some(0),
            Opcode::ConstInt => match f.aux_consts.get(d.ops_start as usize) {
                Some(&ConstData::Int(c)) => Some(c),
                _ => None,
            },
            _ => None,
        }
    };
    let def_inst = |v: ValueId| {
        let m = f.value_meta(v)?;
        (!m.flags.contains(ValueFlags::IS_PARAM)).then(|| f.insts.get(m.def as usize).copied())?
    };

    let cond = ValueId::new(cond_raw);
    let cinst = def_inst(cond)?;
    let (phi_inst, cmp_const): (wz_ir::Inst, Option<(ICmpPred, u128, u8)>) = match cinst.op {
        Opcode::Phi if f.value_type(cond) == Some(TypeId::I1) => (cinst, None),
        Opcode::ICmp => {
            let pred = ICmpPred::from_u16(cinst.aux)?;
            if !matches!(pred, ICmpPred::Eq | ICmpPred::Ne) {
                return None;
            }
            let &[lhs, rhs] = f.inst_raw_operands(&cinst) else {
                return None;
            };
            let (lv, rv) = (ValueId::new(lhs), ValueId::new(rhs));
            let bits = f.value_type(lv)?.int_bits()?;
            if let Some(k) = const_u128(rv)
                && let Some(p) = def_inst(lv)
                && p.op == Opcode::Phi
            {
                (p, Some((pred, k, bits)))
            } else if let Some(k) = const_u128(lv)
                && let Some(p) = def_inst(rv)
                && p.op == Opcode::Phi
            {
                (p, Some((pred, k, bits)))
            } else {
                return None;
            }
        }
        _ => return None,
    };

    let mut has_cold = false;
    let mut hot_outcome: Option<bool> = None;
    for (pred_bb, val) in f.phi_incomings(&phi_inst) {
        let is_cold = ir_cold.get(pred_bb.index()).copied().unwrap_or(false);
        if is_cold {
            has_cold = true;
            continue;
        }
        let c = const_u128(val)?;
        let out = match cmp_const {
            None => (c & 1) != 0,
            Some((pred, k, bits)) => {
                let mask = if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 };
                let eq = (c & mask) == (k & mask);
                if pred == ICmpPred::Eq { eq } else { !eq }
            }
        };
        match hot_outcome {
            None => hot_outcome = Some(out),
            Some(prev) if prev == out => {}
            Some(_) => return None,
        }
    }
    if !has_cold {
        return None;
    }
    Some(if hot_outcome? { (64, 1) } else { (1, 64) })
}
