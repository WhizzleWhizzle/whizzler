//! Replaces the choice between a constant and its complement by the sign of a number.
//!
//! `if x < 0 { i64::MAX } else { i64::MIN }`, the last step of every saturating addition, takes two
//! constants, a comparison and a select. `(x >> 63) ^ i64::MIN` takes two instructions, and leaves
//! the flags of the addition to whoever asks for its overflow.

use wz_ir::{Function, InstFlags, InstId, Opcode, ValueId};

use super::negative_offset::sign_test;
use crate::passes::heap_opt::insert_binop_before;
use crate::passes::util::{const_int_of, insert_const_int_before};

/// Rewrites `select`, and says whether it did.
pub(super) fn spread_sign(func: &mut Function, uses: &[u32], select: InstId) -> bool {
    let Some((x, otherwise)) = matched(func, uses, select) else {
        return false;
    };
    let ty = func.value_type(x).unwrap();
    let top_bit = u128::from(ty.int_bits().unwrap()) - 1;
    let amount = insert_const_int_before(func, select, ty, top_bit);
    let sign = insert_binop_before(func, select, Opcode::AShr, ty, x, amount);
    let (ops_start, ops_len) = func.push_operands(&[sign.raw(), otherwise.raw()]);
    let inst = &mut func.insts[select.index()];
    inst.op = Opcode::Xor;
    inst.flags = InstFlags::NONE;
    inst.aux = 0;
    inst.ops_start = ops_start;
    inst.ops_len = ops_len;
    true
}

/// The number whose sign decides, and the constant that is chosen when it is not negative.
fn matched(func: &Function, uses: &[u32], select: InstId) -> Option<(ValueId, ValueId)> {
    let inst = func.insts[select.index()];
    let ty = func.value_type(inst.result)?;
    let bits = ty.int_bits().filter(|bits| matches!(bits, 32 | 64))?;
    let &[condition, on_true, on_false] = func.inst_raw_operands(&inst) else {
        return None;
    };
    let condition = ValueId::new(condition);
    let (x, holds_when_negative) = sign_test(func, condition, bits)?;
    let (negative, otherwise) = if holds_when_negative { (on_true, on_false) } else { (on_false, on_true) };
    let mask = u128::MAX >> (128 - u32::from(bits));
    let constant = |value| const_int_of(func, ValueId::new(value)).map(|(value, _)| value & mask);
    let are_complements = constant(negative)? ^ constant(otherwise)? == mask;
    (are_complements && uses[condition.index()] == 1 && func.value_type(x) == Some(ty))
        .then_some((x, ValueId::new(otherwise)))
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, ICmpPred, InterpConfig, InterpValue, ModuleBuilder, Opcode, TypeId};
    use wz_target::{OptLevel, TargetSpec};

    use crate::fuzz::diff_check_pipeline;
    use crate::passes::negative_offset::NegativeOffsetPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    /// Whether `select(x pred 0, on_true, on_false)` is gone after the pass, with the same results.
    fn is_spread(pred: ICmpPred, on_true: i64, on_false: i64) -> bool {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("limit", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        let mut fb = mb.build_function(fid);
        let x = fb.param(0);
        let block = fb.create_block();
        fb.switch_to_block(block);
        let [zero, on_true, on_false] =
            [0, on_true, on_false].map(|value| fb.const_int(TypeId::I64, value as u64 as u128));
        let test = fb.icmp(pred, x, zero);
        let picked = fb.select(test, on_true, on_false);
        fb.ret(&[picked]);
        fb.finish();
        let module = mb.finish();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(NegativeOffsetPass);
        [i64::MIN, -1, 0, 1, i64::MAX].iter().all(|&x| {
            let args = [InterpValue::i64(x)];
            let after = diff_check_pipeline(&module, &pipe, fid, &args, InterpConfig::default()).unwrap();
            after.defined_func(fid).unwrap().insts.iter().all(|inst| inst.op != Opcode::Select)
        })
    }

    #[test]
    fn the_limits_of_a_number_follow_its_sign() {
        assert!(is_spread(ICmpPred::Slt, i64::MAX, i64::MIN));
        assert!(is_spread(ICmpPred::Sge, i64::MIN, i64::MAX));
        assert!(is_spread(ICmpPred::Slt, -8, 7));
    }

    #[test]
    fn other_choices_stay_a_select() {
        assert!(!is_spread(ICmpPred::Slt, 7, 8));
        assert!(!is_spread(ICmpPred::Sgt, i64::MAX, i64::MIN));
    }
}
