use wz_ir::{InstFlags, ModuleBuilder, Opcode, TypeId};
use wz_target::{CallingConv, TargetSpec};

use crate::SymRef;
use crate::isel::{ModuleInfo, lower_function};
use crate::vcode::{MKind, ScalarFpOp};

#[test]
fn fmul_by_two_lowers_to_fadd_self_for_f32_and_f64() {
    for (ty, double, two_bits) in [
        (TypeId::F32, false, u128::from(2.0f32.to_bits())),
        (TypeId::F64, true, u128::from(2.0f64.to_bits())),
    ] {
        for const_lhs in [false, true] {
            let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function("dbl", vec![ty], vec![ty], CallingConv::Win64);
            {
                let mut fb = mb.build_function(fid);
                let entry = fb.create_block();
                fb.switch_to_block(entry);
                let x = fb.param(0);
                let two = fb.const_float_bits(ty, two_bits);
                let res = if const_lhs {
                    fb.binop(Opcode::FMul, InstFlags::NONE, two, x)
                } else {
                    fb.binop(Opcode::FMul, InstFlags::NONE, x, two)
                };
                fb.ret(&[res]);
                fb.finish();
            }
            let module = mb.finish();
            let mi = ModuleInfo::new(&module, vec![SymRef(0)], Vec::new(), Vec::new(), 1)
                .with_pic(true);
            let vc = lower_function(&mi, &module.functions[0]).unwrap().vcode;
            assert!(
                vc.insts.iter().any(|i| matches!(
                    i.kind,
                    MKind::ScalarFp { op: ScalarFpOp::Add, double: d } if d == double
                )),
                "FMul by 2.0 must lower to ScalarFp::Add"
            );
            assert!(
                !vc.insts
                    .iter()
                    .any(|i| matches!(i.kind, MKind::ScalarFpImm { op: ScalarFpOp::Mul, .. })),
                "FMul by 2.0 must not emit constant-pool multiply"
            );
        }
    }
}

#[test]
fn abs_branchless_select_lowers_to_hw_max_without_blend() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("absf", vec![TypeId::F64], vec![TypeId::F64], CallingConv::Win64);
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let z = fb.const_zero(TypeId::F64);
        let nx = fb.unop(Opcode::FNeg, InstFlags::NONE, x);
        let lt = fb.fcmp(wz_ir::FCmpPred::Olt, x, z);
        let res = fb.select(lt, nx, x);
        fb.ret(&[res]);
        fb.finish();
    }
    let module = mb.finish();
    let mi = ModuleInfo::new(&module, vec![SymRef(0)], Vec::new(), Vec::new(), 1).with_pic(true);
    let vc = lower_function(&mi, &module.functions[0]).unwrap().vcode;
    assert!(
        vc.insts.iter().any(|i| matches!(
            i.kind,
            MKind::ScalarFp { op: ScalarFpOp::HwMax, double: true }
        )),
        "expected select(x < 0.0, -x, x) to lower to HwMax(-x, x)"
    );
    assert!(
        !vc.insts
            .iter()
            .any(|i| matches!(i.kind, MKind::ScalarFpBlend { .. })),
        "select(x < 0.0, -x, x) must not emit ScalarFpBlend"
    );
}

#[test]
fn bit_test_sign_flip_select_lowers_to_shl_and_xor() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "flip_bit",
        vec![TypeId::I64, TypeId::F64],
        vec![TypeId::F64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let h = fb.param(0);
        let x = fb.param(1);
        let c2 = fb.const_int(TypeId::I64, 2);
        let c0 = fb.const_int(TypeId::I64, 0);
        let masked = fb.binop(Opcode::And, InstFlags::NONE, h, c2);
        let is_zero = fb.icmp(wz_ir::ICmpPred::Eq, masked, c0);
        let nx = fb.unop(Opcode::FNeg, InstFlags::NONE, x);
        let res = fb.select(is_zero, x, nx);
        fb.ret(&[res]);
        fb.finish();
    }
    let module = mb.finish();
    let mi = ModuleInfo::new(&module, vec![SymRef(0)], Vec::new(), Vec::new(), 1).with_pic(true);
    let vc = lower_function(&mi, &module.functions[0]).unwrap().vcode;
    assert!(
        vc.insts.iter().any(|i| matches!(
            i.kind,
            MKind::AluRI { op: super::AluOp::Shl, size: super::GprSize::B64, imm: 62 }
        )),
        "expected direct shl 62 for (h & 2) == 0 ? x : -x: {:?}",
        vc.insts.iter().map(|i| &i.kind).collect::<Vec<_>>()
    );
    assert!(
        vc.insts.iter().any(|i| matches!(
            i.kind,
            MKind::VecArith {
                op: super::VecArithOp::Xor,
                width: super::VecWidth::V128,
                lane: wz_ir::LaneType::F64
            }
        )),
        "expected V128 Xor sign-flip"
    );
    assert!(
        !vc.insts.iter().any(|i| matches!(i.kind, MKind::ScalarFpBlend { .. })),
        "sign-flip select must not emit ScalarFpBlend"
    );
}

#[test]
fn bt_peels_redundant_mod64_and_mask() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "bt_mod64",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I1],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let (word, idx) = (fb.param(0), fb.param(1));
        let k63 = fb.const_int(TypeId::I64, 63);
        let k1 = fb.const_int(TypeId::I64, 1);
        let k0 = fb.const_int(TypeId::I64, 0);
        let sh = fb.binop(Opcode::And, InstFlags::NONE, idx, k63);
        let shr = fb.binop(Opcode::LShr, InstFlags::NONE, word, sh);
        let bit = fb.binop(Opcode::And, InstFlags::NONE, shr, k1);
        let res = fb.icmp(wz_ir::ICmpPred::Ne, bit, k0);
        fb.ret(&[res]);
        fb.finish();
    }
    let module = mb.finish();
    let mi = ModuleInfo::new(&module, vec![SymRef(0)], Vec::new(), Vec::new(), 1).with_pic(true);
    let vc = lower_function(&mi, &module.functions[0]).unwrap().vcode;
    assert!(
        vc.insts
            .iter()
            .any(|i| matches!(i.kind, MKind::Bt { size: super::GprSize::B64, imm: None })),
        "expected register-register Bt"
    );
    assert!(
        !vc.insts.iter().any(|i| matches!(
            i.kind,
            MKind::AluRI { op: super::AluOp::And, imm: 63, .. }
        )),
        "redundant `and idx, 63` must be peeled before `bt` and DCEd"
    );
}

#[test]
fn bt_fuses_and_with_shl_one_and_peels_mod32_mask() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "bt_shl1_i32",
        vec![TypeId::I32, TypeId::I32],
        vec![TypeId::I1],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let (word, idx) = (fb.param(0), fb.param(1));
        let k31 = fb.const_int(TypeId::I32, 31);
        let k1 = fb.const_int(TypeId::I32, 1);
        let k0 = fb.const_int(TypeId::I32, 0);
        let sh = fb.binop(Opcode::And, InstFlags::NONE, idx, k31);
        let mask = fb.binop(Opcode::Shl, InstFlags::NONE, k1, sh);
        let bit = fb.binop(Opcode::And, InstFlags::NONE, word, mask);
        let res = fb.icmp(wz_ir::ICmpPred::Ne, bit, k0);
        fb.ret(&[res]);
        fb.finish();
    }
    let module = mb.finish();
    let mi = ModuleInfo::new(&module, vec![SymRef(0)], Vec::new(), Vec::new(), 1).with_pic(true);
    let vc = lower_function(&mi, &module.functions[0]).unwrap().vcode;
    assert!(
        vc.insts
            .iter()
            .any(|i| matches!(i.kind, MKind::Bt { size: super::GprSize::B32, imm: None })),
        "expected 32-bit register-register Bt for (word & (1 << (idx & 31))) != 0"
    );
    assert!(
        !vc.insts.iter().any(|i| matches!(
            i.kind,
            MKind::AluRR { op: super::AluOp::Shl, .. } | MKind::AluRI { op: super::AluOp::Shl, .. }
        )),
        "Shl(1, sh) must be eliminated by Bt fusion"
    );
}
