//! Removes `AShr(Shl(x, n), n)` when the range of `x` shows that sign extension from the low
//! bits gives `x` back. Checks whether a result fits a narrower field compare the two.

use super::*;

const DEPTH: u8 = 4;

struct RoundTrip {
    block: BlockId,
    shift_right: InstId,
    result: ValueId,
    source: ValueId,
    width: u8,
    amount: u32,
}

pub(super) fn fold(func: &mut Function) -> bool {
    let trips = collect(func);
    if trips.is_empty() {
        return false;
    }
    let cfg = CfgInfo::compute(func);
    let dom = DomTree::compute(func, &cfg);
    let mut replacements = FxHashMap::default();
    let mut dead = Vec::new();
    for trip in trips {
        let mut bounds = FxHashMap::default();
        collect_dominating_signed_bounds(func, &cfg, &dom, trip.block, trip.width, &mut bounds);
        let kept_bits = u32::from(trip.width) - trip.amount;
        let limit = 1i128 << (kept_bits - 1);
        let fits = eval_signed_interval(func, trip.source, trip.width, &bounds, DEPTH)
            .is_some_and(|(lo, hi)| -limit <= lo && hi < limit);
        if fits {
            replacements.insert(trip.result, trip.source);
            dead.push(trip.shift_right);
        }
    }
    if replacements.is_empty() {
        return false;
    }
    answer_equality_checks(func, &mut replacements, &mut dead);
    batch_replace_uses(func, &replacements);
    batch_unlink_insts_clean(func, &dead);
    true
}

/// Decides compares of a removed round trip with its own source, so the branches on them fold in
/// the same round.
fn answer_equality_checks(
    func: &mut Function,
    replacements: &mut FxHashMap<ValueId, ValueId>,
    dead: &mut Vec<InstId>,
) {
    let mut answered = Vec::new();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            let answer = match ICmpPred::from_u16(inst.aux) {
                Some(ICmpPred::Eq) if inst.op == Opcode::ICmp => 1,
                Some(ICmpPred::Ne) if inst.op == Opcode::ICmp => 0,
                _ => continue,
            };
            let &[a, b] = func.inst_raw_operands(&inst) else {
                continue;
            };
            let (a, b) = (ValueId::new(a), ValueId::new(b));
            if replacements.get(&a) == Some(&b) || replacements.get(&b) == Some(&a) {
                answered.push((iid, inst.result, answer));
            }
        }
    }
    for (iid, result, answer) in answered {
        let known = insert_const_int_before(func, iid, TypeId::I1, answer);
        replacements.insert(result, known);
        dead.push(iid);
    }
}

fn collect(func: &Function) -> Vec<RoundTrip> {
    let mut trips = Vec::new();
    for bi in 0..func.blocks.len() {
        let block = BlockId::from_usize(bi);
        for shift_right in func.block_insts(block) {
            let inst = func.insts[shift_right.index()];
            if inst.op != Opcode::AShr {
                continue;
            }
            let Some(width) = func.value_type(inst.result).and_then(|ty| ty.int_bits()) else {
                continue;
            };
            let Some((shifted, amount)) = shift_by_const(func, &inst, width) else {
                continue;
            };
            let Some((_, shift_left)) = def_inst_id(func, shifted) else {
                continue;
            };
            if shift_left.op != Opcode::Shl
                || shift_by_const(func, &shift_left, width).map(|(_, n)| n) != Some(amount)
            {
                continue;
            }
            let source = ValueId::new(func.inst_raw_operands(&shift_left)[0]);
            let has_range = def_inst_id(func, source).is_some_and(|(_, def)| {
                matches!(def.op, Opcode::Select | Opcode::SRem | Opcode::AShr)
            });
            if has_range {
                trips.push(RoundTrip {
                    block,
                    shift_right,
                    result: inst.result,
                    source,
                    width,
                    amount,
                });
            }
        }
    }
    trips
}

fn shift_by_const(func: &Function, inst: &wz_ir::Inst, width: u8) -> Option<(ValueId, u32)> {
    let &[value, amount] = func.inst_raw_operands(inst) else {
        return None;
    };
    let (amount, _) = const_int_of(func, ValueId::new(amount))?;
    let in_range = (8..=64).contains(&width) && amount > 0 && amount < u128::from(width);
    in_range.then_some((ValueId::new(value), amount as u32))
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        BlockId, CallingConv, ICmpPred, InstFlags, InterpConfig, InterpValue, Module,
        ModuleBuilder, Opcode, OptLevel, TypeId,
    };
    use wz_target::TargetSpec;

    use crate::fuzz::diff_check_pass;
    use crate::passes::InstCombinePass;
    use crate::pipeline::OptPipelineConfig;

    #[derive(Clone, Copy, PartialEq)]
    enum Guard {
        Positive,
        NotZero,
    }

    /// `rem_euclid`-style remainder of two 48-bit payloads, checked to fit 48 bits again.
    fn floored_remainder(guard: Guard, field_bits: u128) -> Module {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let params = vec![TypeId::I64, TypeId::I64];
        let fid = mb.declare_function("rem", params, vec![TypeId::I64], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let (x, y) = (b.param(0), b.param(1));
        let entry = b.create_block();
        let body = b.create_block();
        let fits = b.create_block();
        let other = b.create_block();
        b.switch_to_block(entry);
        let zero = b.const_int(TypeId::I64, 0);
        let shift = b.const_int(TypeId::I64, 64 - field_bits);
        let sixteen = b.const_int(TypeId::I64, 16);
        let high = b.binop(Opcode::Shl, InstFlags::NONE, y, sixteen);
        let divisor = b.binop(Opcode::AShr, InstFlags::NONE, high, sixteen);
        let pred = if guard == Guard::Positive { ICmpPred::Sgt } else { ICmpPred::Ne };
        let usable = b.icmp(pred, divisor, zero);
        b.branch(usable, body, other);
        b.switch_to_block(body);
        let rem = b.binop(Opcode::SRem, InstFlags::NONE, x, divisor);
        let negative = b.icmp(ICmpPred::Slt, rem, zero);
        let moved = b.add(rem, divisor);
        let result = b.select(negative, moved, rem);
        let left = b.binop(Opcode::Shl, InstFlags::NONE, result, shift);
        let back = b.binop(Opcode::AShr, InstFlags::NONE, left, shift);
        let same = b.icmp(ICmpPred::Eq, result, back);
        b.branch(same, fits, other);
        b.switch_to_block(fits);
        b.ret(&[result]);
        b.switch_to_block(other);
        let sentinel = b.const_int(TypeId::I64, 77);
        b.ret(&[sentinel]);
        b.finish();
        mb.finish()
    }

    fn still_checks(module: &Module) -> bool {
        let fid = module.functions[0].id;
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, module.target);
        let edge = 1u64 << 47;
        let values = [0, 1, 7, edge - 1, edge, edge + 1, !0, !6, !(edge - 1), 1 << 63];
        let mut last = None;
        for x in values {
            for y in values {
                let args = [x, y].map(|v| InterpValue::Int { bits: u128::from(v), width: 64 });
                let after = diff_check_pass(
                    module,
                    &InstCombinePass,
                    fid,
                    &args,
                    cfg.clone(),
                    InterpConfig::default(),
                );
                last = Some(after.unwrap());
            }
        }
        let after = last.unwrap();
        let func = after.defined_func(fid).unwrap();
        func.block_insts(BlockId::new(1))
            .any(|iid| func.insts[iid.index()].op == Opcode::AShr)
    }

    #[test]
    fn floored_remainder_of_a_positive_divisor_always_fits() {
        assert!(!still_checks(&floored_remainder(Guard::Positive, 48)));
    }

    #[test]
    fn a_negative_divisor_keeps_the_check() {
        assert!(still_checks(&floored_remainder(Guard::NotZero, 48)));
    }

    #[test]
    fn a_narrower_field_keeps_the_check() {
        assert!(still_checks(&floored_remainder(Guard::Positive, 47)));
    }
}
