use wz_ir::{FunctionBuilder, FunctionMeta, InstFlags, Module, Opcode, Signature, TypeId, ValueId, verify_module};
use wz_target::{CallingConv, OptLevel, TargetSpec};

use crate::ModuleCtx;
use crate::enc::{A64Inst, BitfieldOp, Size, SymRef};
use crate::isel::{Lowered, ModuleInfo, lower_function_with_opt};
use crate::vcode::MKind;

fn lower_fn(
    name: &str,
    params: Vec<TypeId>,
    ret: TypeId,
    body: impl FnOnce(&mut FunctionBuilder<'_>, &[ValueId]),
) -> Lowered {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = Module::new(target);
    let sig = Signature::new(params, vec![ret], CallingConv::Aapcs64);
    let fid = m.define_function(name, sig, Some(FunctionMeta::new(target.features)));
    {
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let ps = f.params.clone();
        let mut fb = FunctionBuilder::new(f);
        fb.switch_to_block(bb);
        body(&mut fb, &ps);
    }
    verify_module(&m).expect("test IR must verify");
    let func_syms: Vec<SymRef> = (0..m.func_index.len() as u32).map(SymRef).collect();
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: func_syms.len() as u32,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let mi = ModuleInfo::new(&m, &ctx);
    lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default).expect("lower")
}

fn has_bfxil(l: &Lowered, size: Size, lsb: u8, width: u8) -> bool {
    let immr = lsb;
    let imms = lsb + width - 1;
    l.vcode.insts.iter().any(|vi| {
        matches!(
            vi.kind,
            MKind::Real(A64Inst::Bitfield {
                op: BitfieldOp::Bfm,
                size: s,
                immr: r,
                imms: m,
                ..
            }) if s == size && r == immr && m == imms
        )
    })
}

#[test]
fn bfxil_matches_masked_commuted_and_top_aligned_and_rejects_overflow() {
    // Positive: `(dst & ~0xff) | ((src >> 8) & 0xff)` on i64.
    let l64 = lower_fn("bfxil_i64", vec![TypeId::I64, TypeId::I64], TypeId::I64, |fb, ps| {
        let low = fb.const_int(TypeId::I64, 0xff);
        let inv = fb.const_int(TypeId::I64, !0xffu64 as u128);
        let sh = fb.const_int(TypeId::I64, 8);
        let d = fb.binop(Opcode::And, InstFlags::NONE, ps[0], inv);
        let s = fb.binop(Opcode::LShr, InstFlags::NONE, ps[1], sh);
        let sm = fb.binop(Opcode::And, InstFlags::NONE, s, low);
        let out = fb.binop(Opcode::Or, InstFlags::NONE, d, sm);
        fb.ret(&[out]);
    });
    assert!(has_bfxil(&l64, Size::X, 8, 8), "expected bfxil xD, xN, #8, #8");

    // Positive: commuted `((src >> 8) & 0xff) | (dst & ~0xff)` on i32.
    let l32 = lower_fn("bfxil_i32_comm", vec![TypeId::I32, TypeId::I32], TypeId::I32, |fb, ps| {
        let low = fb.const_int(TypeId::I32, 0xff);
        let inv = fb.const_int(TypeId::I32, (!0xffu32) as u128);
        let sh = fb.const_int(TypeId::I32, 8);
        let d = fb.binop(Opcode::And, InstFlags::NONE, inv, ps[0]);
        let s = fb.binop(Opcode::LShr, InstFlags::NONE, ps[1], sh);
        let sm = fb.binop(Opcode::And, InstFlags::NONE, low, s);
        let out = fb.binop(Opcode::Or, InstFlags::NONE, sm, d);
        fb.ret(&[out]);
    });
    assert!(has_bfxil(&l32, Size::W, 8, 8), "expected bfxil wD, wN, #8, #8");

    // Positive: top-aligned `(dst & ~0xffff) | (src >> 48)` on i64.
    let l_top = lower_fn("bfxil_top", vec![TypeId::I64, TypeId::I64], TypeId::I64, |fb, ps| {
        let inv = fb.const_int(TypeId::I64, !0xffffu64 as u128);
        let sh = fb.const_int(TypeId::I64, 48);
        let d = fb.binop(Opcode::And, InstFlags::NONE, ps[0], inv);
        let s = fb.binop(Opcode::LShr, InstFlags::NONE, ps[1], sh);
        let out = fb.binop(Opcode::Or, InstFlags::NONE, d, s);
        fb.ret(&[out]);
    });
    assert!(has_bfxil(&l_top, Size::X, 48, 16), "expected bfxil xD, xN, #48, #16");

    // Negative: `lsb + width > bits` (`28 + 8 = 36 > 32`) must NOT emit bfxil.
    let l_oob = lower_fn("bfxil_oob", vec![TypeId::I32, TypeId::I32], TypeId::I32, |fb, ps| {
        let low = fb.const_int(TypeId::I32, 0xff);
        let inv = fb.const_int(TypeId::I32, (!0xffu32) as u128);
        let sh = fb.const_int(TypeId::I32, 28);
        let d = fb.binop(Opcode::And, InstFlags::NONE, ps[0], inv);
        let s = fb.binop(Opcode::LShr, InstFlags::NONE, ps[1], sh);
        let sm = fb.binop(Opcode::And, InstFlags::NONE, s, low);
        let out = fb.binop(Opcode::Or, InstFlags::NONE, d, sm);
        fb.ret(&[out]);
    });
    assert!(!has_bfxil(&l_oob, Size::W, 28, 8), "lsb + width > bits must not emit bfxil");
}

fn find_tst_imm(l: &Lowered, size: Size) -> Option<u64> {
    l.vcode.insts.iter().find_map(|vi| match vi.kind {
        MKind::Real(A64Inst::LogicalImm {
            op: crate::enc::LogicImmOp::Ands,
            size: s,
            rd: crate::enc::Gpr::ZR,
            imm,
            ..
        }) if s == size => Some(imm.value(s)),
        _ => None,
    })
}

fn find_cset_cond(l: &Lowered) -> Option<crate::enc::Cond> {
    l.vcode.insts.iter().find_map(|vi| match vi.kind {
        MKind::Real(A64Inst::CondSelect {
            op: crate::enc::CondSelOp::Csinc,
            size: Size::W,
            rn: crate::enc::Gpr::ZR,
            rm: crate::enc::Gpr::ZR,
            cond,
            ..
        }) => Some(cond.invert()),
        _ => None,
    })
}

#[test]
fn unsigned_pow2_bound_icmp_lowers_to_single_tst_imm() {
    use wz_ir::ICmpPred;
    use crate::enc::Cond;

    let cases = [
        (ICmpPred::Ugt, 0x7ff_ffffu64, Cond::Ne),
        (ICmpPred::Ule, 0x7ff_ffffu64, Cond::Eq),
        (ICmpPred::Ult, 0x800_0000u64, Cond::Eq),
        (ICmpPred::Uge, 0x800_0000u64, Cond::Ne),
    ];

    for &(pred, bound, exp_cond) in &cases {
        let l32 = lower_fn("tst_bound_i32", vec![TypeId::I32], TypeId::I1, |fb, ps| {
            let c = fb.const_int(TypeId::I32, u128::from(bound));
            let cmp = fb.icmp(pred, ps[0], c);
            fb.ret(&[cmp]);
        });
        assert_eq!(
            find_tst_imm(&l32, Size::W),
            Some(0xf800_0000),
            "i32 {pred:?} {bound:#x} must emit ANDS wzr, wN, #0xf800_0000"
        );
        assert_eq!(find_cset_cond(&l32), Some(exp_cond), "i32 {pred:?} cond");

        let l64 = lower_fn("tst_bound_i64", vec![TypeId::I64], TypeId::I1, |fb, ps| {
            let c = fb.const_int(TypeId::I64, u128::from(bound));
            let cmp = fb.icmp(pred, ps[0], c);
            fb.ret(&[cmp]);
        });
        assert_eq!(
            find_tst_imm(&l64, Size::X),
            Some(0xffff_ffff_f800_0000),
            "i64 {pred:?} {bound:#x} must emit ANDS xzr, xN, #0xffff_ffff_f800_0000"
        );
        assert_eq!(find_cset_cond(&l64), Some(exp_cond), "i64 {pred:?} cond");

        // Semantic boundary verification on i32 and i64.
        for &x in &[
            0u32,
            1,
            0x7ff_fffe,
            0x7ff_ffff,
            0x800_0000,
            0x800_0001,
            0x7fff_ffff,
            0x8000_0000,
            u32::MAX,
        ] {
            let mask_hit = (x & 0xf800_0000) != 0;
            let got = if exp_cond == Cond::Ne { mask_hit } else { !mask_hit };
            let expected = match pred {
                ICmpPred::Ugt => x > bound as u32,
                ICmpPred::Ule => x <= bound as u32,
                ICmpPred::Ult => x < bound as u32,
                ICmpPred::Uge => x >= bound as u32,
                _ => unreachable!(),
            };
            assert_eq!(got, expected, "i32 boundary mismatch for {pred:?} x={x:#x}");
        }
        for &x in &[
            0u64,
            0x7ff_fffe,
            0x7ff_ffff,
            0x800_0000,
            0x800_0001,
            0xffff_ffff,
            1u64 << 32,
            u64::MAX,
        ] {
            let mask_hit = (x & 0xffff_ffff_f800_0000) != 0;
            let got = if exp_cond == Cond::Ne { mask_hit } else { !mask_hit };
            let expected = match pred {
                ICmpPred::Ugt => x > bound,
                ICmpPred::Ule => x <= bound,
                ICmpPred::Ult => x < bound,
                ICmpPred::Uge => x >= bound,
                _ => unreachable!(),
            };
            assert_eq!(got, expected, "i64 boundary mismatch for {pred:?} x={x:#x}");
        }
    }

    // Top-bit boundaries (`k == bits - 1`).
    let l32_msb = lower_fn("tst_msb_i32", vec![TypeId::I32], TypeId::I1, |fb, ps| {
        let c = fb.const_int(TypeId::I32, 0x8000_0000);
        let cmp = fb.icmp(ICmpPred::Uge, ps[0], c);
        fb.ret(&[cmp]);
    });
    assert_eq!(find_tst_imm(&l32_msb, Size::W), Some(0x8000_0000));
    assert_eq!(find_cset_cond(&l32_msb), Some(Cond::Ne));

    let l64_msb = lower_fn("tst_msb_i64", vec![TypeId::I64], TypeId::I1, |fb, ps| {
        let c = fb.const_int(TypeId::I64, 0x7fff_ffff_ffff_ffff);
        let cmp = fb.icmp(ICmpPred::Ugt, ps[0], c);
        fb.ret(&[cmp]);
    });
    assert_eq!(find_tst_imm(&l64_msb, Size::X), Some(0x8000_0000_0000_0000));
    assert_eq!(find_cset_cond(&l64_msb), Some(Cond::Ne));

    // Negative cases: k == bits (all-zero mask) and non-power-of-two bounds.
    let l32_max = lower_fn("tst_max_i32", vec![TypeId::I32], TypeId::I1, |fb, ps| {
        let c = fb.const_int(TypeId::I32, u128::from(u32::MAX));
        let cmp = fb.icmp(ICmpPred::Ugt, ps[0], c);
        fb.ret(&[cmp]);
    });
    assert_eq!(find_tst_imm(&l32_max, Size::W), None);

    let l64_max = lower_fn("tst_max_i64", vec![TypeId::I64], TypeId::I1, |fb, ps| {
        let c = fb.const_int(TypeId::I64, u128::from(u64::MAX));
        let cmp = fb.icmp(ICmpPred::Ule, ps[0], c);
        fb.ret(&[cmp]);
    });
    assert_eq!(find_tst_imm(&l64_max, Size::X), None);

    let l32_non = lower_fn("tst_non_pow2_i32", vec![TypeId::I32], TypeId::I1, |fb, ps| {
        let c = fb.const_int(TypeId::I32, 0x7ff_fffe);
        let cmp = fb.icmp(ICmpPred::Ugt, ps[0], c);
        fb.ret(&[cmp]);
    });
    assert_eq!(find_tst_imm(&l32_non, Size::W), None);

    let l32_non2 = lower_fn("tst_non_pow2b_i32", vec![TypeId::I32], TypeId::I1, |fb, ps| {
        let c = fb.const_int(TypeId::I32, 0x800_0001);
        let cmp = fb.icmp(ICmpPred::Ult, ps[0], c);
        fb.ret(&[cmp]);
    });
    assert_eq!(find_tst_imm(&l32_non2, Size::W), None);
}

fn count_madd(l: &Lowered) -> usize {
    l.vcode
        .insts
        .iter()
        .filter(|vi| {
            matches!(
                vi.kind,
                MKind::Real(A64Inst::DataProc3 {
                    op: crate::enc::DataProc3Op::Madd,
                    ra,
                    ..
                }) if ra != crate::enc::Gpr::ZR
            )
        })
        .count()
}

#[test]
fn i128_hi_is_zero_elides_madd_for_and_lshr_select_and_phi() {
    // 1. Both operands masked/shifted -> 0 `madd`s.
    let l_and_lshr = lower_fn(
        "mul128_and_lshr",
        vec![TypeId::I128, TypeId::I128],
        TypeId::I128,
        |fb, ps| {
            let mask = fb.const_int(TypeId::I128, 0xffff_ffff_ffff_ffff);
            let sh64 = fb.const_int(TypeId::I128, 64);
            let a = fb.binop(Opcode::And, InstFlags::NONE, ps[0], mask);
            let b = fb.binop(Opcode::LShr, InstFlags::NONE, ps[1], sh64);
            let prod = fb.binop(Opcode::Mul, InstFlags::NONE, a, b);
            fb.ret(&[prod]);
        },
    );
    assert_eq!(count_madd(&l_and_lshr), 0, "And(lo64) * LShr(>=64) must emit 0 madds");

    // 2. Select of two hi-zero values * LShr(<64) -> 1 `madd` (only wide rhs needs madd).
    let l_sel = lower_fn(
        "mul128_select",
        vec![TypeId::I1, TypeId::I128, TypeId::I128],
        TypeId::I128,
        |fb, ps| {
            let mask = fb.const_int(TypeId::I128, 0xffff);
            let sh63 = fb.const_int(TypeId::I128, 63);
            let a1 = fb.binop(Opcode::And, InstFlags::NONE, ps[1], mask);
            let sh80 = fb.const_int(TypeId::I128, 80);
            let a2 = fb.binop(Opcode::LShr, InstFlags::NONE, ps[2], sh80);
            let sel = fb.select(ps[0], a1, a2);
            let wide = fb.binop(Opcode::LShr, InstFlags::NONE, ps[2], sh63);
            let prod = fb.binop(Opcode::Mul, InstFlags::NONE, sel, wide);
            fb.ret(&[prod]);
        },
    );
    assert_eq!(count_madd(&l_sel), 1, "Select(hi0, hi0) * LShr(63) must emit 1 madd");

    // 3. Select with one wide arm -> 2 `madd`s.
    let l_sel_wide = lower_fn(
        "mul128_select_wide",
        vec![TypeId::I1, TypeId::I128, TypeId::I128],
        TypeId::I128,
        |fb, ps| {
            let zero = fb.const_int(TypeId::I128, 0);
            let sel = fb.select(ps[0], zero, ps[1]);
            let prod = fb.binop(Opcode::Mul, InstFlags::NONE, sel, ps[2]);
            fb.ret(&[prod]);
        },
    );
    assert_eq!(count_madd(&l_sel_wide), 2, "Select(0, wide) * wide must emit 2 madds");

    // 4. Shallow Phi of two hi-zero values -> 1 `madd`.
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = Module::new(target);
    let sig = Signature::new(
        vec![TypeId::I1, TypeId::I128, TypeId::I128],
        vec![TypeId::I128],
        CallingConv::Aapcs64,
    );
    let fid = m.define_function("mul128_phi", sig, Some(FunctionMeta::new(target.features)));
    {
        let f = m.defined_func_mut(fid).unwrap();
        let entry = f.create_block();
        let b1 = f.create_block();
        let b2 = f.create_block();
        let merge = f.create_block();
        let ps = f.params.clone();
        let mut fb = FunctionBuilder::new(f);
        fb.switch_to_block(entry);
        fb.branch(ps[0], b1, b2);
        fb.switch_to_block(b1);
        let m64 = fb.const_int(TypeId::I128, 0xffff_ffff_ffff_ffff);
        let v1 = fb.binop(Opcode::And, InstFlags::NONE, ps[1], m64);
        fb.jump(merge);
        fb.switch_to_block(b2);
        let sh64 = fb.const_int(TypeId::I128, 64);
        let v2 = fb.binop(Opcode::LShr, InstFlags::NONE, ps[2], sh64);
        fb.jump(merge);
        fb.switch_to_block(merge);
        let (_, pval) = fb.phi(TypeId::I128, &[(b1, v1), (b2, v2)]);
        let prod = fb.binop(Opcode::Mul, InstFlags::NONE, pval, ps[2]);
        fb.ret(&[prod]);
    }
    verify_module(&m).expect("phi test IR must verify");
    let func_syms: Vec<SymRef> = vec![SymRef(0)];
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
    let mi = ModuleInfo::new(&m, &ctx);
    let l_phi = lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default).expect("lower");
    assert_eq!(count_madd(&l_phi), 1, "Phi(hi0, hi0) * wide must emit 1 madd");
}

#[test]
fn select_bitmask_dag_fuses_to_lsr_and_cmp_ccmp() {
    use crate::ModuleCtx;
    use crate::enc::{AddSubOp, Cond, CondCmpOp, DataProc2Op, LogicImmOp};
    use crate::isel::{ModuleInfo, lower_function_with_opt};
    use wz_ir::{FunctionMeta, ICmpPred, InstFlags, ModuleBuilder, TypeId};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "sel_bittest",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        let t_bb = fb.create_block();
        let e_bb = fb.create_block();
        let (x, mask) = (fb.param(0), fb.param(1));
        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c64 = fb.const_int(TypeId::I64, 64);
        let in_rng = fb.icmp(ICmpPred::Ult, x, c64);
        let safe_sh = fb.select(in_rng, x, c0);
        let shr = fb.binop(Opcode::LShr, InstFlags::NONE, mask, safe_sh);
        let bit = fb.binop(Opcode::And, InstFlags::NONE, shr, c1);
        let bit_set = fb.icmp(ICmpPred::Ne, bit, c0);
        let cond = fb.binop(Opcode::And, InstFlags::NONE, in_rng, bit_set);
        fb.branch(cond, t_bb, e_bb);
        fb.switch_to_block(t_bb);
        fb.ret(&[c1]);
        fb.switch_to_block(e_bb);
        fb.ret(&[c0]);
        fb.finish();
    }
    let mut m = mb.finish();
    m.defined_func_mut(fid).unwrap().meta = FunctionMeta::new(target.features);
    let ctx = ModuleCtx {
        func_syms: &[crate::enc::SymRef(0)],
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 1,
        pic: true,
        emit_debug: false,
        verify_regalloc: false,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let mi = ModuleInfo::new(&m, &ctx);
    let lowered = lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default)
        .expect("lower select bitmask");
    let entry_blk = &lowered.vcode.blocks[0];
    let entry_insts = &lowered.vcode.insts[entry_blk.start as usize..entry_blk.end as usize];
    let real_ops: Vec<&A64Inst> = entry_insts
        .iter()
        .filter_map(|vi| match &vi.kind {
            MKind::Real(inst) => Some(inst),
            _ => None,
        })
        .collect();
    assert!(
        real_ops.iter().any(|i| matches!(i, A64Inst::DataProc2 { op: DataProc2Op::Lsrv, size: Size::X, .. })),
        "expected lsrv x: {real_ops:?}"
    );
    assert!(
        real_ops.iter().any(|i| matches!(i, A64Inst::LogicalImm { op: LogicImmOp::And, size: Size::W, .. })),
        "expected and w, #1: {real_ops:?}"
    );
    assert!(
        real_ops.iter().any(|i| matches!(i, A64Inst::AddSubImm { op: AddSubOp::Subs, imm12: 64, .. })),
        "expected cmp x, #64: {real_ops:?}"
    );
    assert!(
        real_ops.iter().any(|i| matches!(i, A64Inst::CondCompare { op: CondCmpOp::Ccmp, cond: Cond::Lo, nzcv: 0b0100, .. })),
        "expected ccmp lo, #4: {real_ops:?}"
    );
    assert!(
        !real_ops.iter().any(|i| matches!(i, A64Inst::CondSelect { .. })),
        "select must be fused away: {real_ops:?}"
    );
}

#[test]
fn folds_imm12_in_addsub_and_overflow_and_small_icmp128_eq() {
    use crate::ModuleCtx;
    use crate::enc::{AddSubOp, CcmpRhs, Cond, CondCmpOp, LogicOp};
    use crate::isel::{ModuleInfo, lower_function_with_opt};
    use wz_ir::{FunctionMeta, ICmpPred, InstFlags, ModuleBuilder, TypeId};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "fold_imm_and_i128_eq",
        vec![TypeId::I64, TypeId::I128],
        vec![TypeId::I64],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        let (x, w) = (fb.param(0), fb.param(1));
        fb.switch_to_block(entry);
        // 1. Negative add imm12 -> `sub x, x, #1`
        let neg1 = fb.const_int(TypeId::I64, u64::MAX as u128);
        let dec = fb.binop(Opcode::Add, InstFlags::NONE, x, neg1);
        // 2. Overflow add with small constant 1 -> `adds x, x, #1`
        let c1 = fb.const_int(TypeId::I64, 1);
        let ov = fb.int_overflow(Opcode::AddOverflow, false, dec, c1);
        let sum = fb.extract_result(ov, 0);
        // 3. i128 eq small const (lo=42, hi=0) -> `cmp lo, #42; ccmp hi, #0, #0, eq`
        let k128 = fb.const_int(TypeId::I128, 42);
        let eq = fb.icmp(ICmpPred::Eq, w, k128);
        let eq64 = fb.cast(Opcode::ZExt, eq, TypeId::I64);
        let out = fb.add(sum, eq64);
        fb.ret(&[out]);
        fb.finish();
    }
    let mut m = mb.finish();
    m.defined_func_mut(fid).unwrap().meta = FunctionMeta::new(target.features);
    let ctx = ModuleCtx {
        func_syms: &[crate::enc::SymRef(0)],
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 1,
        pic: true,
        emit_debug: false,
        verify_regalloc: false,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let mi = ModuleInfo::new(&m, &ctx);
    let lowered = lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default)
        .expect("lower fold_imm_and_i128_eq");
    let real_ops: Vec<&A64Inst> = lowered
        .vcode
        .insts
        .iter()
        .filter_map(|vi| match &vi.kind {
            MKind::Real(inst) => Some(inst),
            _ => None,
        })
        .collect();
    assert!(
        real_ops.iter().any(|i| matches!(
            i,
            A64Inst::AddSubImm { op: AddSubOp::Sub, size: Size::X, imm12: 1, lsl12: false, .. }
        )),
        "expected add #-1 to fold to sub #1: {real_ops:?}"
    );
    assert!(
        real_ops.iter().any(|i| matches!(
            i,
            A64Inst::AddSubImm { op: AddSubOp::Adds, size: Size::X, imm12: 1, lsl12: false, .. }
        )),
        "expected AddOverflow #1 to fold to adds #1: {real_ops:?}"
    );
    assert!(
        real_ops.iter().any(|i| matches!(
            i,
            A64Inst::AddSubImm { op: AddSubOp::Subs, size: Size::X, rd, imm12: 42, lsl12: false, .. } if rd.is_zr()
        )),
        "expected i128 eq lo=42 to fold to cmp #42: {real_ops:?}"
    );
    assert!(
        real_ops.iter().any(|i| matches!(
            i,
            A64Inst::CondCompare { op: CondCmpOp::Ccmp, size: Size::X, rhs: CcmpRhs::Imm(0), nzcv: 0, cond: Cond::Eq, .. }
        )),
        "expected i128 eq hi=0 to fold to ccmp #0, #0, eq: {real_ops:?}"
    );
    assert!(
        !real_ops.iter().any(|i| matches!(i, A64Inst::LogicalShifted { op: LogicOp::Eor, .. })),
        "i128 eq must not emit eor+eor: {real_ops:?}"
    );
}

#[test]
fn popcnt_of_masked_v64_stays_in_neon_without_fmov_roundtrip() {
    let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = wz_ir::Module::new(target);
    let fid = m.define_function(
        "popcnt_shrn_mask",
        wz_ir::Signature::new(
            vec![TypeId::V128_I64],
            vec![TypeId::I64],
            wz_target::CallingConv::C,
        ),
        None,
    );
    {
        let f = m.defined_func_mut(fid).unwrap();
        let mut fb = wz_ir::FunctionBuilder::new(f);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let v = fb.param(0);
        let lane = fb.vec_extract_lane(v, 0);
        let mask = fb.const_int(TypeId::I64, 0x8888_8888_8888_8888);
        let masked = fb.binop(Opcode::And, wz_ir::InstFlags::NONE, lane, mask);
        let cnt = fb.unop(Opcode::Popcnt, wz_ir::InstFlags::NONE, masked);
        fb.ret(&[cnt]);
    }
    let func_syms: Vec<crate::enc::SymRef> =
        (0..m.func_index.len() as u32).map(crate::enc::SymRef).collect();
    let ctx = crate::ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: func_syms.len() as u32,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let compiled =
        crate::compile_module_with_opt(&m, &ctx, wz_target::OptLevel::Default).unwrap();
    let ws: Vec<u32> = compiled.functions[0]
        .bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let fmov_x_d = |w: u32| (w & 0xFFFF_FC00) == 0x9E66_0000;
    let fmov_d_x = |w: u32| (w & 0xFFFF_FC00) == 0x9E67_0000;
    let and_8b = |w: u32| (w & 0xFFE0_FC00) == 0x0E20_1C00;
    let cnt_8b = |w: u32| (w & 0xFFFF_FC00) == 0x0E20_5800;
    let movi_88 = |w: u32| (w & 0xBFE0_FC00) == 0x0F00_E400;
    assert!(
        !ws.iter().any(|&w| fmov_x_d(w)) && !ws.iter().any(|&w| fmov_d_x(w)),
        "must not emit cross-domain fmov x,d / fmov d,x: {ws:#x?}"
    );
    assert!(ws.iter().any(|&w| movi_88(w)), "expected movi #0x88: {ws:#x?}");
    assert!(ws.iter().any(|&w| and_8b(w)), "expected and.8b: {ws:#x?}");
    assert!(ws.iter().any(|&w| cnt_8b(w)), "expected cnt.8b: {ws:#x?}");
}

#[test]
fn shift128_one_shl_semantics_and_compact_lowering() {
    for n in [0u32, 1, 31, 63, 64, 65, 95, 127] {
        let bit = 1u64 << (n & 63);
        let (rlo, rhi) = if (n & 64) != 0 { (0u64, bit) } else { (bit, 0u64) };
        let got = (u128::from(rhi) << 64) | u128::from(rlo);
        assert_eq!(got, 1u128 << n, "1u128 << {n}");
    }

    let l = lower_fn("one_shl_128", vec![TypeId::I128], TypeId::I128, |fb, ps| {
        let one = fb.const_int(TypeId::I128, 1);
        let res = fb.binop(Opcode::Shl, InstFlags::NONE, one, ps[0]);
        fb.ret(&[res]);
    });
    let has_mvn = l.vcode.insts.iter().any(|vi| {
        matches!(
            vi.kind,
            MKind::Real(A64Inst::LogicalShifted { op: crate::enc::LogicOp::Orn, .. })
        )
    });
    assert!(!has_mvn, "1u128 << n must not emit generic mvn/lsr cross-lane shift");
}

fn adds_masked_constant(ty: TypeId, mask: u64, addend: u64) -> bool {
    let lowered = lower_fn("masked_add", vec![ty], ty, |fb, ps| {
        let mask = fb.const_int(ty, u128::from(mask));
        let addend = fb.const_int(ty, u128::from(addend));
        let kept = fb.binop(Opcode::And, InstFlags::NONE, ps[0], mask);
        let sum = fb.binop(Opcode::Add, InstFlags::NONE, kept, addend);
        fb.ret(&[sum]);
    });
    !lowered.vcode.insts.iter().any(|vi| {
        matches!(vi.kind, MKind::Real(A64Inst::LogicalImm { op: crate::enc::LogicImmOp::Orr, .. }))
    })
}

#[test]
fn adding_a_constant_the_mask_leaves_clear_is_an_or() {
    assert!(!adds_masked_constant(TypeId::I64, 1 << 63, 0x7ff8 << 48));
    assert!(!adds_masked_constant(TypeId::I32, 0xff, 0x00ff_ff00));
}

#[test]
fn adding_a_constant_that_can_carry_stays_an_add() {
    assert!(adds_masked_constant(TypeId::I64, 1 << 62, 0x7ff8 << 48));
    assert!(adds_masked_constant(TypeId::I64, 1 << 63, 0x7ff8_0001 << 32));
    assert!(adds_masked_constant(TypeId::I64, 0xff0, 1));
}

#[test]
fn negating_a_boolean_flips_only_the_low_bit() {
    use crate::enc::LogicImmOp;
    let lowered = lower_fn("invert", vec![TypeId::I1], TypeId::I1, |fb, args| {
        let result = fb.unop(Opcode::Not, InstFlags::NONE, args[0]);
        fb.ret(&[result]);
    });
    assert!(lowered.vcode.insts.iter().any(|i| matches!(
        i.kind,
        MKind::Real(A64Inst::LogicalImm { op: LogicImmOp::Eor, size: Size::W, .. })
    )));
}
