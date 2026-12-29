use super::*;
use crate::fuzz::{diff_check_module, diff_check_pass};
use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
use wz_target::{OptLevel, TargetSpec};

const F: TypeId = TypeId::F64;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Shape {
    Paired,
    Independent,
    UnequalEnd,
    UnequalStart,
    DependentSeed,
    DependentDivisor,
    InterveningStore,
}

fn exercise(count: usize, shape: Shape) {
    exercise_len(count, shape, 8);
}

fn exercise_len(count: usize, shape: Shape, trips: u128) {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("independent_series", vec![I], vec![I], CallingConv::Rust);
    let mut b = mb.build_function(fid);
    let arg = b.param(0);
    let entry = b.create_block();
    let slot = b.create_slot(8, 8);
    b.switch_to_block(entry);
    let ptr = b.addr_of_slot(slot);
    let x = b.cast(Opcode::Bitcast, arg, F);
    let one = b.const_int(I, 1);
    let mut pre = entry;
    let mut heads = Vec::new();
    let mut results = Vec::new();
    for j in 0..count {
        let head = b.create_block();
        let exit = b.create_block();
        heads.push(head);
        let start = b.const_int(I, 1 + u128::from(j > 0 && shape == Shape::UnequalStart));
        let limit = b.const_int(
            I,
            trips + 1 + u128::from(j > 0 && shape == Shape::UnequalEnd),
        );
        let scale = b.const_float_bits(F, ((j as f64 + 0.25) * 0.2).to_bits() as u128);
        let mut seed = b.binop(Opcode::FSub, InstFlags::NONE, x, scale);
        if shape == Shape::Paired {
            seed = b.const_f64(j as f64 * 0.007 - 0.2);
        }
        let mut divisor = scale;
        if j > 0 {
            // A use in the bridge is legal when its result stays there.
            let delayed = b.binop(Opcode::FAdd, InstFlags::NONE, results[0], seed);
            results.push(delayed);
            match shape {
                Shape::DependentSeed => seed = delayed,
                Shape::DependentDivisor => divisor = results[0],
                Shape::InterveningStore => {
                    b.store(ptr, delayed, 8);
                }
                _ => {}
            }
        }
        b.jump(head);
        b.switch_to_block(head);
        let (iv, i) = b.phi(I, &[(pre, start)]);
        let (term_phi, term) = b.phi(F, &[(pre, seed)]);
        let (sum_phi, sum) = b.phi(F, &[(pre, if shape == Shape::Paired { seed } else { x })]);
        let d = b.cast(Opcode::SIToFP, i, F);
        let ratio = b.binop(Opcode::FDiv, InstFlags::NONE, divisor, d);
        let next = b.binop(Opcode::FMul, InstFlags::NONE, term, ratio);
        let total = b.binop(Opcode::FAdd, InstFlags::NONE, sum, next);
        let inc = b.add(i, one);
        let more = b.icmp(ICmpPred::Slt, inc, limit);
        b.add_phi_incoming(iv, head, inc);
        b.add_phi_incoming(term_phi, head, next);
        b.add_phi_incoming(sum_phi, head, total);
        b.branch(more, head, exit);
        b.switch_to_block(exit);
        results.push(total);
        if shape != Shape::Paired {
            results.extend([sum, next]);
        }
        pre = exit;
    }
    let mut checksum = b.const_int(I, 0);
    let factor = b.const_int(I, 37);
    for value in results {
        let bits = b.cast(Opcode::Bitcast, value, I);
        let product = b.mul(checksum, factor);
        checksum = b.add(product, bits);
    }
    b.ret(&[checksum]);
    b.finish();
    let m = mb.finish();
    verify_module(&m).unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let args = |x: f64| [InterpValue::i64(x.to_bits() as i64)];
    let after =
        diff_check_pass(&m, &FpLoops, fid, &args(1.2), cfg, InterpConfig::default()).unwrap();
    verify_module(&after).unwrap();
    let f = after.defined_func(fid).unwrap();
    let divisions = f
        .block_insts(heads[0])
        .filter(|id| f.insts[id.index()].op == Opcode::FDiv)
        .count();
    let branches = heads
        .iter()
        .filter(|bb| f.insts[f.blocks[bb.index()].last_inst.index()].op == Opcode::Branch)
        .count();
    if shape == Shape::Paired {
        let groups = count.div_ceil(2);
        assert_eq!(
            (divisions, branches),
            if trips <= 12 {
                (groups * trips as usize, 0)
            } else {
                (groups, 1)
            }
        );
        assert!(f.block_insts(heads[0]).any(|id| {
            let i = f.insts[id.index()];
            i.op == Opcode::FDiv
                && f.value_type(i.result) == Some(if count == 1 { F } else { TypeId::V128_F64 })
        }));
    } else if shape == Shape::Independent {
        assert_eq!((divisions, branches), (count, 1));
    } else {
        assert_eq!((divisions, branches), (1, count), "{shape:?}");
    }
    for x in [0., -0., -0.5, std::f64::consts::PI, f64::MIN_POSITIVE, 1e60] {
        diff_check_module(&m, &after, fid, &args(x), InterpConfig::default()).unwrap();
    }
}

#[test]
fn fuses_independent_recurrences_and_preserves_final_values() {
    for count in 2..=4 {
        exercise(count, Shape::Independent);
    }
}

#[test]
fn leaves_mismatched_dependent_or_effectful_loops_separate() {
    for shape in [
        Shape::UnequalEnd,
        Shape::UnequalStart,
        Shape::DependentSeed,
        Shape::DependentDivisor,
        Shape::InterveningStore,
    ] {
        exercise(2, shape);
    }
}

#[test]
fn paired_series_only_extract_the_finished_sums() {
    exercise(2, Shape::Paired);
    exercise_len(2, Shape::Paired, 13);
    exercise(4, Shape::Paired);
    exercise_len(4, Shape::Paired, 13);
}

#[test]
fn short_single_series_exposes_independent_divisions() {
    exercise_len(1, Shape::Paired, 10);
    exercise_len(1, Shape::Paired, 13);
}
