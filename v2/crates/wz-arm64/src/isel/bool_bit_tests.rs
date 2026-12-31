use wz_ir::{
    FunctionBuilder, FunctionMeta, ICmpPred, InstFlags, Module, Opcode, Signature, TypeId, ValueId,
    verify_module,
};
use wz_target::{CallingConv, OptLevel, TargetSpec};

use crate::ModuleCtx;
use crate::enc::{A64Inst, AddSubOp, LogicImmOp, LogicOp, Shift, SymRef};
use crate::isel::{Lowered, ModuleInfo, lower_function_with_opt};
use crate::vcode::MKind;

/// Lowers `if decide(x, y, word) { 1 } else { 2 }`.
fn lower_branch_on(
    opt: OptLevel,
    decide: impl Fn(&mut FunctionBuilder<'_>, ValueId, ValueId, ValueId) -> ValueId,
) -> Lowered {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = Module::new(target);
    let params = vec![TypeId::I64, TypeId::I64, TypeId::I32];
    let sig = Signature::new(params, vec![TypeId::I64], CallingConv::Aapcs64);
    let fid = m.define_function("branch_on", sig, Some(FunctionMeta::new(target.features)));
    {
        let f = m.defined_func_mut(fid).unwrap();
        let [entry, taken, other] = [f.create_block(), f.create_block(), f.create_block()];
        let (x, y, word) = (f.params[0], f.params[1], f.params[2]);
        let mut fb = FunctionBuilder::new(f);
        fb.switch_to_block(entry);
        let decision = decide(&mut fb, x, y, word);
        fb.branch(decision, taken, other);
        for (block, result) in [(taken, 1), (other, 2)] {
            fb.switch_to_block(block);
            let result = fb.const_int(TypeId::I64, result);
            fb.ret(&[result]);
        }
    }
    verify_module(&m).expect("test IR must verify");
    let func_syms = [SymRef(0)];
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 1,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    lower_function_with_opt(&ModuleInfo::new(&m, &ctx), &m.functions[0], opt).expect("lower")
}

fn bit_of(fb: &mut FunctionBuilder<'_>, word: ValueId, bit: u128, pred: ICmpPred) -> ValueId {
    let [amount, one, zero] = [bit, 1, 0].map(|value| fb.const_int(TypeId::I32, value));
    let shifted = fb.binop(Opcode::LShr, InstFlags::NONE, word, amount);
    let masked = fb.binop(Opcode::And, InstFlags::NONE, shifted, one);
    fb.icmp(pred, masked, zero)
}

/// The shift amount of the only `eor flag, word, lsr #n`, when there is one.
fn eor_shift(l: &Lowered) -> Option<u8> {
    l.vcode.insts.iter().find_map(|vi| match vi.kind {
        MKind::Real(A64Inst::LogicalShifted {
            op: LogicOp::Eor,
            shift: Shift::Lsr,
            amount,
            ..
        }) => Some(amount),
        _ => None,
    })
}

fn branch_bit(l: &Lowered) -> Option<(u8, bool)> {
    l.vcode.insts.iter().find_map(|vi| match vi.kind {
        MKind::BrBit { bit, nonzero, .. } => Some((bit, nonzero)),
        _ => None,
    })
}

/// `(csets, tests, compares, field extracts)`.
fn flag_work(l: &Lowered) -> (usize, usize, usize, usize) {
    let mut found = (0, 0, 0, 0);
    for vi in &l.vcode.insts {
        match vi.kind {
            MKind::Real(A64Inst::CondSelect { .. }) => found.0 += 1,
            MKind::Real(A64Inst::LogicalImm { op: LogicImmOp::Ands, .. }) => found.1 += 1,
            MKind::Real(
                A64Inst::AddSubImm { op: AddSubOp::Subs, .. }
                | A64Inst::AddSubShifted { op: AddSubOp::Subs, .. },
            ) => found.2 += 1,
            MKind::Real(A64Inst::Bitfield { .. }) => found.3 += 1,
            _ => {}
        }
    }
    found
}

#[test]
fn a_boolean_against_one_bit_is_an_eor_and_a_bit_branch() {
    let cases = [
        (ICmpPred::Ne, ICmpPred::Ne, true),
        (ICmpPred::Eq, ICmpPred::Ne, false),
        (ICmpPred::Ne, ICmpPred::Eq, false),
        (ICmpPred::Eq, ICmpPred::Eq, true),
    ];
    for (outer, inner, nonzero) in cases {
        for is_swapped in [false, true] {
            let l = lower_branch_on(OptLevel::Default, |fb, x, y, word| {
                let less = fb.icmp(ICmpPred::Slt, x, y);
                let bit = bit_of(fb, word, 15, inner);
                let (a, b) = if is_swapped { (bit, less) } else { (less, bit) };
                fb.icmp(outer, a, b)
            });
            assert_eq!(eor_shift(&l), Some(15), "{outer:?} {inner:?}");
            assert_eq!(branch_bit(&l), Some((0, nonzero)), "{outer:?} {inner:?}");
            assert_eq!(flag_work(&l), (1, 0, 1, 0), "only `cmp` and `cset` of the order remain");
        }
    }
}

#[test]
fn an_exclusive_or_with_one_bit_branches_the_same_way() {
    let l = lower_branch_on(OptLevel::Default, |fb, x, y, word| {
        let less = fb.icmp(ICmpPred::Slt, x, y);
        let bit = bit_of(fb, word, 15, ICmpPred::Ne);
        fb.binop(Opcode::Xor, InstFlags::NONE, less, bit)
    });
    assert_eq!(eor_shift(&l), Some(15));
    assert_eq!(branch_bit(&l), Some((0, true)));
    assert_eq!(flag_work(&l), (1, 0, 1, 0));
}

#[test]
fn a_mask_of_two_bits_is_not_a_bit() {
    let l = lower_branch_on(OptLevel::Default, |fb, x, y, word| {
        let less = fb.icmp(ICmpPred::Slt, x, y);
        let mask = fb.const_int(TypeId::I32, 0x18000);
        let zero = fb.const_int(TypeId::I32, 0);
        let masked = fb.binop(Opcode::And, InstFlags::NONE, word, mask);
        let any = fb.icmp(ICmpPred::Ne, masked, zero);
        fb.icmp(ICmpPred::Ne, less, any)
    });
    assert_eq!(eor_shift(&l), None);
    assert_eq!(flag_work(&l), (2, 1, 2, 0));
}

#[test]
fn a_bit_that_is_needed_twice_keeps_its_own_test() {
    let l = lower_branch_on(OptLevel::Default, |fb, x, y, word| {
        let less = fb.icmp(ICmpPred::Slt, x, y);
        let bit = bit_of(fb, word, 15, ICmpPred::Ne);
        let differs = fb.icmp(ICmpPred::Ne, less, bit);
        let either = fb.binop(Opcode::Or, InstFlags::NONE, differs, bit);
        fb.binop(Opcode::Xor, InstFlags::NONE, either, less)
    });
    assert_eq!(eor_shift(&l), None);
}

#[test]
fn a_boolean_against_a_constant_or_an_ordering_is_left_alone() {
    let constant = lower_branch_on(OptLevel::Default, |fb, _, _, word| {
        let bit = bit_of(fb, word, 15, ICmpPred::Ne);
        let yes = fb.const_int(TypeId::I1, 1);
        fb.icmp(ICmpPred::Eq, bit, yes)
    });
    assert_eq!(eor_shift(&constant), None);
    let ordering = lower_branch_on(OptLevel::Default, |fb, x, y, word| {
        let less = fb.icmp(ICmpPred::Slt, x, y);
        let bit = bit_of(fb, word, 15, ICmpPred::Ne);
        fb.icmp(ICmpPred::Ult, less, bit)
    });
    assert_eq!(eor_shift(&ordering), None);
}

#[test]
fn constant_conditions_jump_without_a_bit_test() {
    let targets = [0, 1].map(|bit| {
        let l = lower_branch_on(OptLevel::Default, |fb, _, _, _| fb.const_int(TypeId::I1, bit));
        assert_eq!(branch_bit(&l), None);
        let entry = &l.vcode.blocks[0];
        match l.vcode.insts[entry.end as usize - 1].kind {
            MKind::Jump { target } => target,
            _ => panic!("expected a jump"),
        }
    });
    assert_ne!(targets[0], targets[1]);
}

#[test]
fn unoptimised_code_is_left_alone() {
    let l = lower_branch_on(OptLevel::None, |fb, x, y, word| {
        let less = fb.icmp(ICmpPred::Slt, x, y);
        let bit = bit_of(fb, word, 15, ICmpPred::Ne);
        fb.icmp(ICmpPred::Ne, less, bit)
    });
    assert_eq!(eor_shift(&l), None);
}
