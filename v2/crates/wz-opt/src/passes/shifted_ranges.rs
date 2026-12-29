//! Tests the top bits of a value for a range without shifting them down (AArch64 `-O3`).
//!
//! `(x >> s) - low < count` shifts, subtracts and compares. The shift drops bits that do not
//! matter when the range ends where the numbers do: with `(low + count) << s` at the top of the
//! signed or unsigned numbers it is `x >= low << s`, one comparison with a constant.

use wz_ir::{BlockId, Function, ICmpPred, InstId, Module, Opcode, TypeId, ValueId};
use wz_target::{Arch, OptLevel};

use crate::passes::util::{const_int_of, insert_const_int_before, value_use_counts};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

pub(crate) struct ShiftedRangesPass;

impl FunctionPass for ShiftedRangesPass {
    fn name(&self) -> &'static str {
        "shifted-ranges"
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
        if is_wanted && compare_in_place(func) {
            Ok(PreservedAnalyses::CFG)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

/// `x pred bound`, the replacement of a range test.
struct Comparison {
    x: ValueId,
    ty: TypeId,
    pred: ICmpPred,
    bound: u128,
}

fn compare_in_place(func: &mut Function) -> bool {
    let mut tests = Vec::new();
    for bi in 0..func.blocks.len() {
        let insts = func.block_insts(BlockId::from_usize(bi));
        tests.extend(insts.filter(|iid| func.insts[iid.index()].op == Opcode::ICmp));
    }
    if tests.is_empty() {
        return false;
    }
    let uses = value_use_counts(func);
    let mut changed = false;
    for test in tests {
        let Some(found) = matched(func, &uses, test) else {
            continue;
        };
        let bound = insert_const_int_before(func, test, found.ty, found.bound);
        let (ops_start, ops_len) = func.push_operands(&[found.x.raw(), bound.raw()]);
        let inst = &mut func.insts[test.index()];
        inst.aux = found.pred as u16;
        inst.ops_start = ops_start;
        inst.ops_len = ops_len;
        changed = true;
    }
    changed
}

/// The value and the constant of `value = op(value, constant)` when nothing else uses the result.
fn step(func: &Function, uses: &[u32], value: ValueId, op: Opcode) -> Option<(ValueId, u128)> {
    let inst = func.insts.get(func.value_meta(value)?.def as usize)?;
    if inst.result != value || inst.op != op || uses[value.index()] != 1 {
        return None;
    }
    let &[input, constant] = func.inst_raw_operands(inst) else {
        return None;
    };
    Some((ValueId::new(input), const_int_of(func, ValueId::new(constant))?.0))
}

/// Whether one `movz` makes the constant.
fn is_one_halfword(constant: u128) -> bool {
    (0..4).any(|index| constant & !(0xffff << (16 * index)) == 0)
}

fn matched(func: &Function, uses: &[u32], test: InstId) -> Option<Comparison> {
    let inst = func.insts[test.index()];
    let &[distance, limit] = func.inst_raw_operands(&inst) else {
        return None;
    };
    let (limit, _) = const_int_of(func, ValueId::new(limit))?;
    let (count, is_inside) = match ICmpPred::from_u16(inst.aux)? {
        ICmpPred::Ult => (limit, true),
        ICmpPred::Ule => (limit + 1, true),
        ICmpPred::Uge => (limit, false),
        ICmpPred::Ugt => (limit + 1, false),
        _ => return None,
    };
    let (shifted, low) = step(func, uses, ValueId::new(distance), Opcode::Sub)?;
    let (x, shift) = step(func, uses, shifted, Opcode::LShr)?;
    let ty = func.value_type(x)?;
    if !matches!(ty, TypeId::I32 | TypeId::I64) || count == 0 {
        return None;
    }
    let bits = u32::from(ty.int_bits()?);
    let shift = u32::try_from(shift).ok().filter(|shift| (1..bits).contains(shift))?;
    let top = 1u128 << (bits - shift);
    let end = low.checked_add(count).filter(|&end| low < top && end <= top)?;
    let pred = match (end == top, end == top / 2, is_inside) {
        (true, _, true) => ICmpPred::Uge,
        (true, _, false) => ICmpPred::Ult,
        (_, true, true) => ICmpPred::Sge,
        (_, true, false) => ICmpPred::Slt,
        _ => return None,
    };
    let bound = low << shift;
    is_one_halfword(bound).then_some(Comparison { x, ty, pred, bound })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_pipeline;
    use crate::passes::DseAdcePass;
    use crate::pipeline::OptPipeline;
    use wz_ir::{CallingConv, InstFlags, InterpConfig, InterpValue, ModuleBuilder};
    use wz_target::TargetSpec;

    /// `(x >> shift) - low pred count`.
    #[derive(Clone, Copy)]
    struct Range {
        shift: u128,
        low: u128,
        count: u128,
        pred: ICmpPred,
        returns_top_bits: bool,
    }

    const TAGS: Range = Range {
        shift: 48,
        low: 0x7ff9,
        count: 7,
        pred: ICmpPred::Uge,
        returns_top_bits: false,
    };

    /// The predicate after the pass, or `None` when the shift is still there. The results for
    /// both sides of each end of the range stay the same.
    fn direct_test(range: Range) -> Option<ICmpPred> {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let returns = vec![TypeId::I1, TypeId::I64];
        let fid = mb.declare_function("range", vec![TypeId::I64], returns, CallingConv::Rust);
        let mut fb = mb.build_function(fid);
        let x = fb.param(0);
        let block = fb.create_block();
        fb.switch_to_block(block);
        let shift = fb.const_int(TypeId::I64, range.shift);
        let low = fb.const_int(TypeId::I64, range.low);
        let count = fb.const_int(TypeId::I64, range.count);
        let top_bits = fb.binop(Opcode::LShr, InstFlags::NONE, x, shift);
        let distance = fb.sub(top_bits, low);
        let test = fb.icmp(range.pred, distance, count);
        fb.ret(&[test, if range.returns_top_bits { top_bits } else { x }]);
        fb.finish();
        let module = mb.finish();
        let config = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(config);
        pipe.add_function_pass(ShiftedRangesPass);
        pipe.add_function_pass(DseAdcePass);
        let ends = [range.low, range.low + range.count, range.low + range.count + 1];
        let near = ends.iter().flat_map(|end| {
            let start = (*end as u64) << range.shift;
            [start.wrapping_sub(1), start, start | 1]
        });
        let mut result = None;
        for x in near.chain([0, u64::MAX, 1 << 63, (1 << 63) - 1]) {
            let args = [InterpValue::i64(x as i64)];
            let limits = InterpConfig::default();
            let after = diff_check_pipeline(&module, &pipe, fid, &args, limits).unwrap();
            let func = after.defined_func(fid).unwrap();
            let insts = || {
                let ids = func.block_insts(BlockId::new(0));
                ids.map(|iid| func.insts[iid.index()])
            };
            let has_shift = insts().any(|inst| inst.op == Opcode::LShr);
            let test = insts().find(|inst| inst.op == Opcode::ICmp).unwrap();
            result = ICmpPred::from_u16(test.aux).filter(|_| !has_shift);
        }
        result
    }

    #[test]
    fn a_range_up_to_the_sign_bit_is_a_signed_comparison() {
        assert_eq!(direct_test(TAGS), Some(ICmpPred::Slt));
        assert_eq!(direct_test(Range { pred: ICmpPred::Ult, ..TAGS }), Some(ICmpPred::Sge));
        let inclusive = Range { pred: ICmpPred::Ule, count: 6, ..TAGS };
        assert_eq!(direct_test(inclusive), Some(ICmpPred::Sge));
        assert_eq!(direct_test(Range { pred: ICmpPred::Ugt, ..inclusive }), Some(ICmpPred::Slt));
    }

    #[test]
    fn a_range_up_to_the_last_number_is_an_unsigned_comparison() {
        let last = Range { low: 0xfffc, count: 4, ..TAGS };
        assert_eq!(direct_test(last), Some(ICmpPred::Ult));
        assert_eq!(direct_test(Range { pred: ICmpPred::Ult, ..last }), Some(ICmpPred::Uge));
    }

    #[test]
    fn other_ranges_keep_their_shift() {
        assert_eq!(direct_test(Range { count: 6, ..TAGS }), None);
        assert_eq!(direct_test(Range { count: 8, ..TAGS }), None);
        assert_eq!(direct_test(Range { low: 0xfffc, count: 5, ..TAGS }), None);
        assert_eq!(direct_test(Range { pred: ICmpPred::Slt, ..TAGS }), None);
        assert_eq!(direct_test(Range { pred: ICmpPred::Eq, ..TAGS }), None);
    }

    #[test]
    fn a_bound_that_needs_two_instructions_keeps_the_shift() {
        assert_eq!(direct_test(Range { shift: 40, low: 0x7f_1234, count: 0xedcc, ..TAGS }), None);
    }

    #[test]
    fn top_bits_with_another_use_stay_shifted() {
        assert_eq!(direct_test(Range { returns_top_bits: true, ..TAGS }), None);
    }
}
