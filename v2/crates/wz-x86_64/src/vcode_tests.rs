use super::*;
use crate::regs::{
    call_clobbers, preg_gpr, preg_xmm, preg_ymm, preg_zmm, sysv64_env, vec_reg_of, win64_env,
};
use wz_target::X86_64Features;

/// Builds a diamond CFG with conditional branch, call + clobbers, 2-address tied
/// ALU op, SSA phi merge, and `FixedUses` + `Ret`, parameterized by ABI argument regs.
fn build_branch_phi_call_vcode(
    arg0: PReg,
    arg1: PReg,
    cc: CallingConv,
    features: X86_64Features,
) -> VCode {
    let mut vc = VCode::new();
    let v_a = vc.new_vreg(RegClass::Gpr64);
    let v_b = vc.new_vreg(RegClass::Gpr64);
    let v_call_res = vc.new_vreg(RegClass::Gpr64);
    let v_else_res = vc.new_vreg(RegClass::Gpr64);
    let v_phi = vc.new_vreg(RegClass::Gpr64);
    let v_sum = vc.new_vreg(RegClass::Gpr64);

    let b0 = vc.begin_block(0);
    vc.push_inst(
        MKind::FixedDefs,
        &[def_fixed(v_a, arg0), def_fixed(v_b, arg1)],
    );
    vc.push_inst(
        MKind::Cmp {
            size: GprSize::B64,
            imm: None,
        },
        &[use_any(v_a), use_any(v_b)],
    );
    vc.push_inst(
        MKind::Jcc {
            cc: Cc::G,
            taken: 1,
            not_taken: 2,
        },
        &[],
    );
    vc.end_block(b0, &[1, 2]);

    // B1: calls helper(v_a) while v_b remains live across the call.
    let b1 = vc.begin_block(0);
    vc.push_inst(
        MKind::CallDirect {
            sym: SymRef(0),
            cc,
        },
        &[
            use_fixed(v_a, arg0),
            def_fixed(v_call_res, preg_gpr(Gpr::Rax)),
            Operand::CallClobberSet(call_clobbers(cc, features)),
        ],
    );
    vc.push_inst(MKind::Jmp { target: 3 }, &[]);
    vc.end_block(b1, &[3]);

    // B2: 2-address tied add `v_else_res = v_a + 42`.
    let b2 = vc.begin_block(0);
    vc.push_inst(
        MKind::AluRI {
            op: AluOp::Add,
            size: GprSize::B64,
            imm: 42,
        },
        &[use_any(v_a), def_tied(v_else_res, 0)],
    );
    vc.push_inst(MKind::Jmp { target: 3 }, &[]);
    vc.end_block(b2, &[3]);

    // B3: phi(v_call_res, v_else_res) + v_b -> return in rax.
    let b3 = vc.begin_block(0);
    vc.set_phis(b3, vec![v_phi], vec![vec![v_call_res], vec![v_else_res]]);
    vc.push_inst(
        MKind::AluRR {
            op: AluOp::Add,
            size: GprSize::B64,
        },
        &[use_any(v_phi), use_any(v_b), def_tied(v_sum, 0)],
    );
    vc.push_inst(MKind::FixedUses, &[use_fixed(v_sum, preg_gpr(Gpr::Rax))]);
    vc.push_inst(MKind::Ret, &[]);
    vc.end_block(b3, &[]);

    vc.finalize_preds();
    vc
}

#[test]
fn regalloc_verify_branch_phi_and_call_sysv64() {
    let features = X86_64Features::x86_64_v3();
    let env = sysv64_env(features, true);
    let vc = build_branch_phi_call_vcode(
        preg_gpr(Gpr::Rdi),
        preg_gpr(Gpr::Rsi),
        CallingConv::SysV64,
        features,
    );

    let out = wz_regalloc::allocate(&vc, &env).expect("sysv64 regalloc failed");
    wz_regalloc::verify(&vc, &env, &out).expect("sysv64 regalloc verify failed");
}

#[test]
fn regalloc_verify_branch_phi_and_call_win64() {
    let features = X86_64Features::baseline();
    let env = win64_env(features, true);
    let vc = build_branch_phi_call_vcode(
        preg_gpr(Gpr::Rcx),
        preg_gpr(Gpr::Rdx),
        CallingConv::Win64,
        features,
    );

    let out = wz_regalloc::allocate(&vc, &env).expect("win64 regalloc failed");
    wz_regalloc::verify(&vc, &env, &out).expect("win64 regalloc verify failed");
}

#[test]
fn regalloc_verify_wide_simd_aliasing_and_predicates() {
    let features = X86_64Features::x86_64_v4();
    let env = sysv64_env(features, true);

    let mut vc = VCode::new();
    let vx = vc.new_vreg(RegClass::Vec128);
    let vy = vc.new_vreg(RegClass::Vec256);
    let vz = vc.new_vreg(RegClass::Vec512);
    let vk = vc.new_vreg(RegClass::Predicate);
    let vz2 = vc.new_vreg(RegClass::Vec512);
    let vy2 = vc.new_vreg(RegClass::Vec256);
    let vx2 = vc.new_vreg(RegClass::Vec128);

    let b0 = vc.begin_block(0);
    let i_def = vc.push_inst(
        MKind::FixedDefs,
        &[
            def_fixed(vx, preg_xmm(0)),
            def_fixed(vy, preg_ymm(1)),
            def_fixed(vz, preg_zmm(2)),
        ],
    );
    vc.push_inst(
        MKind::VecCmp {
            width: VecWidth::V512,
            lane: LaneType::I32,
            pred: VecCmpPred::Int(ICmpPred::Eq),
        },
        &[use_any(vz), use_any(vz), def_any(vk)],
    );
    let i_sel = vc.push_inst(
        MKind::VecSelect {
            width: VecWidth::V512,
            lane: LaneType::I32,
            msb_select: false,
        },
        &[use_any(vk), use_any(vz), def_any(vz2)],
    );
    let i_y = vc.push_inst(
        MKind::VecArith {
            op: VecArithOp::Add,
            width: VecWidth::V256,
            lane: LaneType::F32,
        },
        &[use_any(vy), use_any(vy), def_any(vy2)],
    );
    let i_x = vc.push_inst(
        MKind::VecArith {
            op: VecArithOp::Add,
            width: VecWidth::V128,
            lane: LaneType::F32,
        },
        &[use_any(vx), use_any(vx), def_any(vx2)],
    );
    vc.push_inst(
        MKind::FixedUses,
        &[
            use_fixed(vx2, preg_xmm(0)),
            use_fixed(vy2, preg_ymm(1)),
            use_fixed(vz2, preg_zmm(2)),
        ],
    );
    vc.push_inst(MKind::Ret, &[]);
    vc.end_block(b0, &[]);
    vc.finalize_preds();

    assert!(vc.uses_wide_avx);
    let out = wz_regalloc::allocate(&vc, &env).expect("avx512 regalloc failed");
    wz_regalloc::verify(&vc, &env, &out).expect("avx512 regalloc verify failed");

    // All three simultaneously live entry vectors must occupy distinct banks.
    let def_allocs = out.inst_allocs(i_def);
    let bank_x = vec_reg_of(def_allocs[0]).unwrap().0;
    let bank_y = vec_reg_of(def_allocs[1]).unwrap().0;
    let bank_z = vec_reg_of(def_allocs[2]).unwrap().0;
    assert_ne!(bank_x, bank_y);
    assert_ne!(bank_y, bank_z);
    assert_ne!(bank_x, bank_z);
    assert!(vec_reg_of(out.inst_allocs(i_sel)[2]).is_some());
    assert!(vec_reg_of(out.inst_allocs(i_y)[2]).is_some());
    assert!(vec_reg_of(out.inst_allocs(i_x)[2]).is_some());
}
