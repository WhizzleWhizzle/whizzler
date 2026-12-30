use super::*;

// Unit-stride row, optionally rebased by a small constant, or a fixed check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Row {
    base: ValueId,
    len: ValueId,
    bias: Option<u128>,
}

pub(super) fn has_fp(f: &Function, blocks: &[BlockId]) -> bool {
    blocks.iter().any(|&bb| {
        f.block_insts(bb).any(|id| {
            matches!(
                f.insts[id.index()].op,
                Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::FDiv | Opcode::FSqrt
            )
        })
    })
}

pub(super) fn analyze(
    f: &Function,
    defs: &FxHashSet<ValueId>,
    iv: ValueId,
    idx: ValueId,
    len: ValueId,
) -> Option<BoundCheckKind> {
    if defs.contains(&len) || f.value_type(len)? != TypeId::I64 || const_int_of(f, len)?.0 < 64 {
        return None;
    }
    let make = |base, bias| Some(BoundCheckKind::Row(Row { base, len, bias }));
    let expr = |v| {
        let m = f.value_meta(v)?;
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let ins = f.insts[m.def as usize];
        if !matches!(ins.op, Opcode::Add | Opcode::Sub) {
            return None;
        }
        let &[a, b] = f.inst_raw_operands(&ins) else {
            return None;
        };
        Some((ins.op, ValueId::new(a), ValueId::new(b)))
    };
    if !defs.contains(&idx) {
        let m = f.value_meta(idx)?;
        if m.flags.contains(ValueFlags::IS_PARAM) || f.insts[m.def as usize].op == Opcode::Load {
            return make(idx, None);
        }
        return None;
    }
    let (mut op, mut a, mut b) = expr(idx)?;
    let mut bias = 0;
    if let Some((k, 64)) = const_int_of(f, b) {
        bias = match op {
            Opcode::Add => k,
            Opcode::Sub => (0u64.wrapping_sub(k as u64)) as u128,
            _ => return None,
        };
        (op, a, b) = expr(a)?;
    }
    if op != Opcode::Add {
        return None;
    }
    let base = if a == iv {
        b
    } else if b == iv {
        a
    } else {
        return None;
    };
    if defs.contains(&base) || !concrete(f, base, 4) {
        return None;
    }
    make(base, Some(bias))
}

pub(super) fn concrete(f: &Function, v: ValueId, depth: usize) -> bool {
    let Some(m) = f.value_meta(v) else {
        return false;
    };
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let inst = f.insts[m.def as usize];
    match inst.op {
        Opcode::Load | Opcode::ConstInt | Opcode::ConstZero => true,
        Opcode::Phi => {
            // A dominating branch already consumed the outer induction variable.
            let bb = f.inst_links[m.def as usize].block;
            let term = &f.insts[f.blocks[bb.index()].last_inst.index()];
            if term.op != Opcode::Branch {
                return false;
            }
            let c = ValueId::new(f.inst_raw_operands(term)[0]);
            let Some(meta) = f.value_meta(c) else {
                return false;
            };
            if meta.flags.contains(ValueFlags::IS_PARAM) {
                return false;
            }
            let cmp = &f.insts[meta.def as usize];
            cmp.op == Opcode::ICmp && f.inst_raw_operands(cmp).contains(&v.raw())
        }
        Opcode::Shl
        | Opcode::LShr
        | Opcode::AShr
        | Opcode::Mul
        | Opcode::Add
        | Opcode::Sub
        | Opcode::SDiv
            if depth > 0 && inst.flags == InstFlags::NONE =>
        {
            let [x, y] = [0, 1].map(|i| ValueId::new(f.inst_raw_operands(&inst)[i]));
            concrete(f, x, depth - 1)
                && match inst.op {
                    Opcode::Shl | Opcode::LShr | Opcode::AShr => {
                        const_int_of(f, y).is_some_and(|(n, _)| n < 64)
                    }
                    Opcode::SDiv => const_int_of(f, y) == Some((2, 64)),
                    _ => concrete(f, y, depth - 1),
                }
        }
        _ => false,
    }
}

pub(super) fn guard(
    f: &mut Function,
    bb: BlockId,
    p: &VersionPlan,
    row: Row,
    ok: ValueId,
) -> ValueId {
    let mut b = wz_ir::FunctionBuilder::new(f);
    b.switch_to_block(bb);
    let pass = if let Some(bias) = row.bias {
        let c = b.const_int(TypeId::I64, bias);
        let offset = b.add(row.base, c);
        let lo = b.add(offset, p.iv_start);
        let end = b.add(offset, p.iv_end);
        let one = b.const_int(TypeId::I64, 1);
        let hi = b.sub(end, one);
        // The signed and unsigned entry tests force a positive trip count.
        // The translated closed interval must not wrap through zero.
        let ordered = b.icmp(ICmpPred::Ule, lo, hi);
        let fits = b.icmp(ICmpPred::Ult, hi, row.len);
        b.binop(Opcode::And, InstFlags::NONE, ordered, fits)
    } else {
        b.icmp(ICmpPred::Ult, row.base, row.len)
    };
    b.binop(Opcode::And, InstFlags::NONE, ok, pass)
}
