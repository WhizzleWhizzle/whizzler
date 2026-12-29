use wz_ir::{
    BlockId, FuncId, FunctionBuilder, ICmpPred, InstFlags, InterpConfig, InterpStatus, InterpValue,
    Interpreter, Module, ModuleBuilder, Opcode, TypeId, ValueId, verify_module,
};
use wz_target::{CallingConv, OptLevel, TargetSpec};

use super::TagDecodePass;
use crate::analysis::CfgInfo;
use crate::passes::cfg_simplify::CfgSimplifyPass;
use crate::passes::dce_dse::DseAdcePass;
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};

const FLOAT: u64 = 1000;
const NO_MATCH: u64 = 1001;

/// Which checks come before the number is assembled.
#[derive(Clone, Copy)]
struct Checks {
    excludes_all_ones: bool,
    needs_boxed_range: bool,
}

const BOTH: Checks = Checks { excludes_all_ones: true, needs_boxed_range: true };

fn constant(fb: &mut FunctionBuilder<'_>, value: u128) -> ValueId {
    fb.const_int(TypeId::I64, value)
}

fn op(fb: &mut FunctionBuilder<'_>, op: Opcode, left: ValueId, right: u128) -> ValueId {
    let right = constant(fb, right);
    fb.binop(op, InstFlags::NONE, left, right)
}

/// `(tag & 7) | ((tag >> 12) & 8)`
fn number_of(fb: &mut FunctionBuilder<'_>, tag: ValueId) -> ValueId {
    let low = op(fb, Opcode::And, tag, 7);
    let shifted = op(fb, Opcode::LShr, tag, 12);
    let high = op(fb, Opcode::And, shifted, 8);
    fb.binop(Opcode::Or, InstFlags::NONE, low, high)
}

/// Builds `boxed(raw)`, which rejects tags with `checks` and hands the rest to `finish` along
/// with the block that rejected tags go to.
fn boxed(
    checks: Checks,
    finish: impl Fn(&mut FunctionBuilder<'_>, ValueId, BlockId),
) -> (Module, FuncId) {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid =
        mb.declare_function("boxed", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(fid);
        let raw = fb.param(0);
        let entry = fb.create_block();
        let rejected = fb.create_block();
        fb.switch_to_block(entry);
        let tag = op(&mut fb, Opcode::LShr, raw, 48);
        if checks.excludes_all_ones {
            let next = fb.create_block();
            let all_ones = constant(&mut fb, 0xffff);
            let is_all_ones = fb.icmp(ICmpPred::Eq, tag, all_ones);
            fb.branch(is_all_ones, rejected, next);
            fb.switch_to_block(next);
        }
        if checks.needs_boxed_range {
            let next = fb.create_block();
            let magnitude = op(&mut fb, Opcode::And, tag, 0x7fff);
            let first = constant(&mut fb, 0x7ff9);
            let is_float = fb.icmp(ICmpPred::Ult, magnitude, first);
            fb.branch(is_float, rejected, next);
            fb.switch_to_block(next);
        }
        finish(&mut fb, tag, rejected);
        fb.switch_to_block(rejected);
        let float = constant(&mut fb, u128::from(FLOAT));
        fb.ret(&[float]);
    }
    let module = mb.finish();
    verify_module(&module).unwrap();
    (module, fid)
}

/// Ends the function with `number == wanted`, sending a mismatch to `otherwise`.
fn return_if_equal(
    fb: &mut FunctionBuilder<'_>,
    number: ValueId,
    wanted: u128,
    otherwise: BlockId,
) {
    let matched = fb.create_block();
    let expected = constant(fb, wanted);
    let is_match = fb.icmp(ICmpPred::Eq, number, expected);
    fb.branch(is_match, matched, otherwise);
    fb.switch_to_block(matched);
    let result = constant(fb, wanted);
    fb.ret(&[result]);
}

fn no_match_block(fb: &mut FunctionBuilder<'_>) -> BlockId {
    let from = fb.current_block();
    let block = fb.create_block();
    fb.switch_to_block(block);
    let result = constant(fb, u128::from(NO_MATCH));
    fb.ret(&[result]);
    fb.switch_to_block(from);
    block
}

fn run_pass(module: &mut Module, fid: FuncId, level: OptLevel) -> bool {
    let cfg = OptPipelineConfig::for_level(level, module.target);
    let func = module.defined_func_mut(fid).unwrap();
    let preserved =
        TagDecodePass.run(func, None, &cfg, &mut FunctionAnalysisCache::default()).unwrap();
    let changed = preserved != crate::pipeline::PreservedAnalyses::ALL;
    verify_module(module).unwrap();
    if changed {
        for _ in 0..2 {
            let func = module.defined_func_mut(fid).unwrap();
            let mut cache = FunctionAnalysisCache::default();
            CfgSimplifyPass.run(func, None, &cfg, &mut cache).unwrap();
            DseAdcePass.run(func, None, &cfg, &mut FunctionAnalysisCache::default()).unwrap();
        }
        verify_module(module).unwrap();
    }
    changed
}

fn run(module: &Module, fid: FuncId, raw: u64) -> u64 {
    let args = [InterpValue::int(u128::from(raw), 64)];
    let outcome = Interpreter::new(module, InterpConfig::default()).run(fid, &args).unwrap();
    match outcome.status {
        InterpStatus::Returned(values) => match values.as_slice() {
            [InterpValue::Int { bits, .. }] => *bits as u64,
            other => panic!("unexpected result {other:?}"),
        },
        other => panic!("unexpected status {other:?}"),
    }
}

/// Runs both modules on every tag, with a payload that must not matter.
fn assert_same_answers(before: &Module, after: &Module, fid: FuncId) {
    for tag in 0..=0xffffu64 {
        let raw = tag << 48 | 0x1234_5678_9abc;
        assert_eq!(run(before, fid, raw), run(after, fid, raw), "tag {tag:#x}");
    }
}

fn count_ops(module: &Module, fid: FuncId, wanted: &[Opcode]) -> usize {
    let func = module.defined_func(fid).unwrap();
    CfgInfo::compute(func)
        .rpo()
        .iter()
        .flat_map(|&block| func.block_insts(block))
        .map(|iid| func.insts[iid.index()])
        .filter(|inst| {
            wanted.contains(&inst.op)
                && (inst.op == Opcode::ICmp || func.value_type(inst.result) != Some(TypeId::I1))
        })
        .count()
}

#[test]
fn a_number_that_only_one_tag_decodes_to_becomes_one_compare_of_the_tag() {
    let (mut module, fid) = boxed(BOTH, |fb, tag, rejected| {
        let number = number_of(fb, tag);
        return_if_equal(fb, number, 3, rejected);
    });
    let before = module.clone();
    assert!(run_pass(&mut module, fid, OptLevel::Aggressive));
    assert_eq!(count_ops(&module, fid, &[Opcode::Or, Opcode::And]), 0);
    assert_eq!(count_ops(&module, fid, &[Opcode::ICmp]), 1, "both checks are implied");
    assert_same_answers(&before, &module, fid);
}

#[test]
fn checks_stay_when_rejected_tags_go_somewhere_else() {
    let (mut module, fid) = boxed(BOTH, |fb, tag, _| {
        let number = number_of(fb, tag);
        let otherwise = no_match_block(fb);
        return_if_equal(fb, number, 3, otherwise);
    });
    let before = module.clone();
    assert!(run_pass(&mut module, fid, OptLevel::Aggressive));
    assert_eq!(count_ops(&module, fid, &[Opcode::Or]), 0);
    assert_eq!(count_ops(&module, fid, &[Opcode::ICmp]), 3);
    assert_same_answers(&before, &module, fid);
}

#[test]
fn a_switch_looks_for_tags_and_forgets_the_cases_that_lead_to_its_default() {
    let (mut module, fid) = boxed(BOTH, |fb, tag, rejected| {
        let number = number_of(fb, tag);
        let arms: Vec<_> = (0..2).map(|_| fb.create_block()).collect();
        let cases = (1..8u128)
            .map(|case| (case, *arms.get(case as usize - 1).unwrap_or(&rejected)))
            .collect();
        fb.switch(number, rejected, cases);
        for (index, arm) in arms.into_iter().enumerate() {
            fb.switch_to_block(arm);
            let result = constant(fb, index as u128);
            fb.ret(&[result]);
        }
    });
    let before = module.clone();
    assert!(run_pass(&mut module, fid, OptLevel::Aggressive));
    assert_eq!(count_ops(&module, fid, &[Opcode::Or]), 0);
    assert_same_answers(&before, &module, fid);
}

#[test]
fn a_number_that_several_tags_decode_to_stays() {
    for (checks, wanted) in [
        (Checks { excludes_all_ones: true, needs_boxed_range: false }, 3),
        (Checks { excludes_all_ones: false, needs_boxed_range: false }, 3),
    ] {
        let (mut module, fid) = boxed(checks, |fb, tag, rejected| {
            let number = number_of(fb, tag);
            return_if_equal(fb, number, wanted, rejected);
        });
        assert!(!run_pass(&mut module, fid, OptLevel::Aggressive));
    }
}

#[test]
fn a_number_that_no_tag_decodes_to_stays() {
    for wanted in [0, 8, 15, 16] {
        let (mut module, fid) = boxed(BOTH, |fb, tag, rejected| {
            let number = number_of(fb, tag);
            return_if_equal(fb, number, wanted, rejected);
        });
        assert!(!run_pass(&mut module, fid, OptLevel::Aggressive), "number {wanted}");
    }
}

#[test]
fn a_number_built_from_two_values_stays() {
    let (mut module, fid) = boxed(BOTH, |fb, tag, rejected| {
        let raw = fb.param(0);
        let low = op(fb, Opcode::And, raw, 7);
        let shifted = op(fb, Opcode::LShr, tag, 12);
        let mixed = op(fb, Opcode::Mul, shifted, 8);
        let number = fb.binop(Opcode::Or, InstFlags::NONE, low, mixed);
        return_if_equal(fb, number, 3, rejected);
    });
    assert!(!run_pass(&mut module, fid, OptLevel::Aggressive));
}

#[test]
fn a_check_with_a_side_effect_behind_it_stays() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "stores",
        vec![TypeId::I64, TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let (raw, place) = (fb.param(0), fb.param(1));
        let blocks: Vec<_> = (0..4).map(|_| fb.create_block()).collect();
        let [entry, boxed, matched, rejected] = blocks[..] else { unreachable!() };
        fb.switch_to_block(entry);
        let tag = op(&mut fb, Opcode::LShr, raw, 48);
        let first = constant(&mut fb, 0xfff9);
        let is_float = fb.icmp(ICmpPred::Ult, tag, first);
        fb.branch(is_float, rejected, boxed);
        fb.switch_to_block(boxed);
        fb.store(place, raw, 8);
        let number = number_of(&mut fb, tag);
        let wanted = constant(&mut fb, 11);
        let is_match = fb.icmp(ICmpPred::Eq, number, wanted);
        fb.branch(is_match, matched, rejected);
        for (block, result) in [(matched, 1), (rejected, 0)] {
            fb.switch_to_block(block);
            let result = constant(&mut fb, result);
            fb.ret(&[result]);
        }
    }
    let mut module = mb.finish();
    verify_module(&module).unwrap();
    assert!(run_pass(&mut module, fid, OptLevel::Aggressive));
    assert_eq!(count_ops(&module, fid, &[Opcode::Or]), 0);
    assert_eq!(count_ops(&module, fid, &[Opcode::ICmp]), 2, "the store must stay guarded");
}

#[test]
fn small_builds_keep_the_decoding() {
    for level in [OptLevel::None, OptLevel::Less, OptLevel::Size, OptLevel::MinSize] {
        let (mut module, fid) = boxed(BOTH, |fb, tag, rejected| {
            let number = number_of(fb, tag);
            return_if_equal(fb, number, 3, rejected);
        });
        assert!(!run_pass(&mut module, fid, level));
    }
}
