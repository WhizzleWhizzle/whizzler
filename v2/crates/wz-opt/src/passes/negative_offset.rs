//! Replaces the choice between a negative number and its sum with an offset (AArch64 `-O3`).
//!
//! `if x < 0 { x + y } else { x }`, the last step of every Euclidean remainder, takes a
//! comparison, an addition and a select. `x + (y & (x >> 63))` takes one instruction less, as the
//! shift is part of the `and`. The pass runs late: the select is what the value range analyses
//! understand.

use wz_ir::{BlockId, Function, ICmpPred, InstFlags, InstId, Module, Opcode, TypeId, ValueId};
use wz_target::{Arch, OptLevel};

use super::sign_constants::spread_sign;
use crate::passes::heap_opt::insert_binop_before;
use crate::passes::util::{
    const_int_of, insert_const_int_before, unlink_inst_clean, value_use_counts,
};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

pub(crate) struct NegativeOffsetPass;

impl FunctionPass for NegativeOffsetPass {
    fn name(&self) -> &'static str {
        "negative-offset"
    }

    fn run(
        &self,
        func: &mut Function,
        _: Option<&Module>,
        cfg: &OptPipelineConfig,
        _: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        let is_wanted =
            cfg.level == OptLevel::Aggressive && cfg.target.target.arch == Arch::AArch64;
        if is_wanted && mask_offsets(func) {
            Ok(PreservedAnalyses::CFG)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

/// `select(x < 0, x + offset, x)` and the addition in it.
struct NegativeOffset {
    x: ValueId,
    offset: ValueId,
    sum: InstId,
}

fn mask_offsets(func: &mut Function) -> bool {
    let mut uses = Vec::new();
    let mut changed = false;
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        let selects: Vec<InstId> = func
            .block_insts(bb)
            .filter(|iid| func.insts[iid.index()].op == Opcode::Select)
            .collect();
        for select in selects {
            if uses.is_empty() {
                uses = value_use_counts(func);
            }
            if let Some(found) = matched(func, &uses, select) {
                rewrite(func, select, &found);
                changed = true;
            } else {
                changed |= spread_sign(func, &uses, select);
            }
        }
    }
    changed
}

fn def_with(func: &Function, value: ValueId, op: Opcode) -> Option<InstId> {
    let iid = InstId::new(func.value_meta(value)?.def);
    let inst = func.insts.get(iid.index())?;
    (inst.result == value && inst.op == op).then_some(iid)
}

/// The value that `condition` compares with zero, and whether it holds for negative values.
pub(super) fn sign_test(func: &Function, condition: ValueId, bits: u8) -> Option<(ValueId, bool)> {
    let test = func.insts[def_with(func, condition, Opcode::ICmp)?.index()];
    let &[x, limit] = func.inst_raw_operands(&test) else {
        return None;
    };
    let (limit, _) = const_int_of(func, ValueId::new(limit))?;
    let is_minus_one = limit == u128::MAX >> (128 - u32::from(bits));
    let holds_when_negative = match ICmpPred::from_u16(test.aux)? {
        ICmpPred::Slt if limit == 0 => true,
        ICmpPred::Sge if limit == 0 => false,
        ICmpPred::Sle if is_minus_one => true,
        ICmpPred::Sgt if is_minus_one => false,
        _ => return None,
    };
    Some((ValueId::new(x), holds_when_negative))
}

fn matched(func: &Function, uses: &[u32], select: InstId) -> Option<NegativeOffset> {
    let inst = func.insts[select.index()];
    let ty = func.value_type(inst.result)?;
    if !matches!(ty, TypeId::I32 | TypeId::I64) {
        return None;
    }
    let &[condition, on_true, on_false] = func.inst_raw_operands(&inst) else {
        return None;
    };
    let condition = ValueId::new(condition);
    let (x, holds_when_negative) = sign_test(func, condition, ty.int_bits()?)?;
    let (negative, other) =
        if holds_when_negative { (on_true, on_false) } else { (on_false, on_true) };
    let negative = ValueId::new(negative);
    if ValueId::new(other) != x || uses[condition.index()] != 1 || uses[negative.index()] != 1 {
        return None;
    }
    let sum = def_with(func, negative, Opcode::Add)?;
    if func.inst_links[sum.index()].block != func.inst_links[select.index()].block {
        return None;
    }
    let &[a, b] = func.inst_raw_operands(&func.insts[sum.index()]) else {
        return None;
    };
    let offset = match (ValueId::new(a) == x, ValueId::new(b) == x) {
        (true, false) => ValueId::new(b),
        (false, true) => ValueId::new(a),
        _ => return None,
    };
    const_int_of(func, offset).is_none().then_some(NegativeOffset { x, offset, sum })
}

fn rewrite(func: &mut Function, select: InstId, found: &NegativeOffset) {
    let ty = func.value_type(found.x).unwrap();
    let top_bit = u128::from(ty.int_bits().unwrap()) - 1;
    let amount = insert_const_int_before(func, select, ty, top_bit);
    let sign = insert_binop_before(func, select, Opcode::AShr, ty, found.x, amount);
    let masked = insert_binop_before(func, select, Opcode::And, ty, found.offset, sign);
    let (ops_start, ops_len) = func.push_operands(&[found.x.raw(), masked.raw()]);
    let inst = &mut func.insts[select.index()];
    inst.op = Opcode::Add;
    inst.flags = InstFlags::NONE;
    inst.aux = 0;
    inst.ops_start = ops_start;
    inst.ops_len = ops_len;
    unlink_inst_clean(func, found.sum);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_pipeline;
    use crate::pipeline::OptPipeline;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder};
    use wz_target::TargetSpec;

    /// The parts of `select(x pred limit, ..)` that the cases below vary.
    #[derive(Clone, Copy)]
    struct Choice {
        pred: ICmpPred,
        limit: i64,
        sum_when_true: bool,
        sum_is_shared: bool,
    }

    const NEGATIVE: Choice =
        Choice { pred: ICmpPred::Slt, limit: 0, sum_when_true: true, sum_is_shared: false };

    /// Whether the select is gone after the pass, for a function whose results stay the same.
    fn is_masked(choice: Choice) -> bool {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let params = vec![TypeId::I64; 2];
        let returns = vec![TypeId::I64; 2];
        let fid = mb.declare_function("wrap", params, returns, CallingConv::Rust);
        let mut fb = mb.build_function(fid);
        let (x, y) = (fb.param(0), fb.param(1));
        let block = fb.create_block();
        fb.switch_to_block(block);
        let limit = fb.const_int(TypeId::I64, choice.limit as u64 as u128);
        let test = fb.icmp(choice.pred, x, limit);
        let sum = fb.add(x, y);
        let (on_true, on_false) = if choice.sum_when_true { (sum, x) } else { (x, sum) };
        let picked = fb.select(test, on_true, on_false);
        fb.ret(&[picked, if choice.sum_is_shared { sum } else { y }]);
        fb.finish();
        let module = mb.finish();
        let config = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(config);
        pipe.add_function_pass(NegativeOffsetPass);
        let mut selects = 0;
        for args in [[-3, 7], [3, 7], [0, 7], [-1, 1], [1, -1], [i64::MIN, -1], [i64::MAX, 9]] {
            let args = args.map(InterpValue::i64);
            let limits = InterpConfig::default();
            let after = diff_check_pipeline(&module, &pipe, fid, &args, limits).unwrap();
            let func = after.defined_func(fid).unwrap();
            selects = func
                .block_insts(BlockId::new(0))
                .filter(|iid| func.insts[iid.index()].op == Opcode::Select)
                .count();
        }
        selects == 0
    }

    #[test]
    fn an_offset_for_negative_numbers_is_masked_by_the_sign() {
        assert!(is_masked(NEGATIVE));
        assert!(is_masked(Choice { pred: ICmpPred::Sge, sum_when_true: false, ..NEGATIVE }));
        assert!(is_masked(Choice { pred: ICmpPred::Sle, limit: -1, ..NEGATIVE }));
    }

    #[test]
    fn an_offset_for_other_numbers_stays_a_select() {
        assert!(!is_masked(Choice { sum_when_true: false, ..NEGATIVE }));
        assert!(!is_masked(Choice { limit: 1, ..NEGATIVE }));
        assert!(!is_masked(Choice { pred: ICmpPred::Ult, limit: 5, ..NEGATIVE }));
        assert!(!is_masked(Choice { pred: ICmpPred::Sle, ..NEGATIVE }));
    }

    #[test]
    fn a_sum_with_another_use_stays_a_select() {
        assert!(!is_masked(Choice { sum_is_shared: true, ..NEGATIVE }));
    }
}
