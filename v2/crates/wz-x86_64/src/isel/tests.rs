use super::*;
use crate::{ModuleCtx, compile_module};
use wz_ir::{
    AtomicOrder, FCmpPred, FunctionBuilder, FunctionMeta, ICmpPred, InstFlags, Module,
    verify_module,
};
use wz_target::{CallingConv, TargetSpec};

fn lower_and_compile(m: &Module) -> LoweredFunc {
    verify_module(m).expect("test IR must verify");
    let n_funcs = m.func_index.len();
    let n_data = m.data_objects.len();
    let func_syms: Vec<SymRef> = (0..n_funcs as u32).map(SymRef).collect();
    let data_syms: Vec<SymRef> = ((n_funcs as u32)..((n_funcs + n_data) as u32))
        .map(SymRef)
        .collect();
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &data_syms,
        extern_data: &[],
        first_free_sym: (n_funcs + n_data) as u32,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    let mi = ModuleInfo::new(
        m,
        func_syms.clone(),
        data_syms.clone(),
        Vec::new(),
        ctx.first_free_sym,
    )
    .with_pic(true);
    let lowered = lower_function(&mi, &m.functions[0]).expect("lower_function");
    let _compiled = compile_module(m, &ctx).expect("compile_module");
    lowered
}

#[test]
fn unoptimized_scaled_index_in_sibling_blocks() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut m = Module::new(target);
    let sig = Signature::new(
        vec![TypeId::PTR, TypeId::I64, TypeId::I1],
        vec![TypeId::I64],
        CallingConv::SysV64,
    );
    let mut meta = FunctionMeta::new(target.features);
    meta.opt_level = wz_target::OptLevel::None;
    let fid = m.define_function("scaled_siblings", sig, Some(meta));
    let f = m.defined_func_mut(fid).unwrap();
    let (entry, left, right) = (f.create_block(), f.create_block(), f.create_block());
    let (base, idx, cond) = (f.params[0], f.params[1], f.params[2]);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(entry);
    b.branch(cond, left, right);

    // Both arms need idx * 3 for [base + (idx * 3) * 8 + disp].
    // Neither arm dominates the other, so each needs its own LEA.
    for (bb, disp) in [(left, 8), (right, 16)] {
        b.switch_to_block(bb);
        let stride = b.const_int(TypeId::I64, 24);
        let off = b.binop(Opcode::Mul, InstFlags::NONE, idx, stride);
        let ptr = b.ptr_offset(base, off);
        let disp = b.const_int(TypeId::I64, disp);
        let field = b.ptr_offset(ptr, disp);
        let val = b.load(field, TypeId::I64, 8);
        b.ret(&[val]);
    }
    let lowered = lower_and_compile(&m);
    let scaled = lowered.vcode.insts.iter().filter(|mi| {
        matches!(
            mi.kind,
            MKind::LeaMem {
                addr: VAddr::BaseIndexDisp {
                    scale: Scale::S2,
                    ..
                }
            }
        )
    });
    assert_eq!(scaled.count(), 2);
}

#[test]
fn dce_eliminates_dead_folded_lea_and_scaled_shift() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut m = Module::new(target);
    let sig = Signature::new(
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::SysV64,
    );
    let fid = m.define_function("folded_mem", sig, Some(FunctionMeta::new(target.features)));
    let f = m.defined_func_mut(fid).unwrap();
    let bb = f.create_block();
    let (p_base, p_idx) = (f.params[0], f.params[1]);
    {
        let mut b = FunctionBuilder::new(f);
        let slot = b.create_slot(32, 8);
        b.switch_to_block(bb);
        let s_off = {
            let base_slot = b.addr_of_slot(slot);
            let disp = b.const_int(TypeId::I64, 16);
            b.ptr_offset(base_slot, disp)
        };
        let shift3 = b.const_int(TypeId::I64, 3);
        let scaled = b.binop(Opcode::Shl, InstFlags::NONE, p_idx, shift3);
        let elem_ptr = b.ptr_offset(p_base, scaled);
        let v = b.load(elem_ptr, TypeId::I64, 8);
        b.store(s_off, v, 8);
        let loaded = b.load(s_off, TypeId::I64, 8);
        b.ret(&[loaded]);
    }

    let lowered = lower_and_compile(&m);
    assert!(
        !lowered.vcode.insts.iter().any(|mi| matches!(
            mi.kind,
            MKind::LeaSlot { .. }
                | MKind::LeaMem { .. }
                | MKind::AluRI {
                    op: AluOp::Shl,
                    ..
                }
        )),
        "dead folded LeaSlot/LeaMem/Shl must be eliminated: {:?}",
        lowered.vcode.insts
    );
}

#[test]
fn dce_preserves_flag_producing_overflow_add_and_atomic_addr() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    // Unused sum from AddOverflow: only overflow flag is returned!
    {
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I1],
            CallingConv::SysV64,
        );
        let fid = m.define_function("ovf_only", sig, Some(FunctionMeta::new(target.features)));
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let (a, b_v) = (f.params[0], f.params[1]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let pair = b.int_overflow(Opcode::AddOverflow, true, a, b_v);
        let ovf = b.extract_result(pair, 1);
        b.ret(&[ovf]);

        let lowered = lower_and_compile(&m);
        assert!(
            lowered.vcode.insts.iter().any(|mi| matches!(
                mi.kind,
                MKind::AluRR {
                    op: AluOp::Add,
                    ..
                }
            )),
            "flag-producing Add before SetCc must not be DCE'd: {:?}",
            lowered.vcode.insts
        );
    }
    // AtomicLoad preserves LeaSlot / LeaMem if needed
    {
        let mut m = Module::new(target);
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::SysV64);
        let fid = m.define_function("atomic_slot", sig, Some(FunctionMeta::new(target.features)));
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let p0 = f.params[0];
        {
            let mut b = FunctionBuilder::new(f);
            let slot = b.create_slot(16, 8);
            b.switch_to_block(bb);
            let s_addr = b.addr_of_slot(slot);
            let c8 = b.const_int(TypeId::I64, 8);
            let p = b.ptr_offset(s_addr, c8);
            b.store(p, p0, 8);
            let v = b.atomic_load(p, TypeId::I64, 8, AtomicOrder::Acquire);
            b.ret(&[v]);
        }
        let _ = lower_and_compile(&m);
    }
}

#[test]
fn fused_icmp_select_with_intervening_sub_emits_cmp_cmov_only() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut m = Module::new(target);
    let sig = Signature::new(
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::SysV64,
    );
    let fid = m.define_function("wrap_idx", sig, Some(FunctionMeta::new(target.features)));
    let f = m.defined_func_mut(fid).unwrap();
    let bb = f.create_block();
    let x = f.params[0];
    let cap = f.params[1];
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(bb);
    let cmp = b.icmp(ICmpPred::Uge, x, cap);
    let wrapped = b.sub(x, cap);
    let res = b.select(cmp, wrapped, x);
    b.ret(&[res]);

    let lowered = lower_and_compile(&m);
    assert!(
        lowered.vcode.insts.iter().any(|mi| matches!(
            mi.kind,
            MKind::CmovCc {
                cc: Cc::Ae,
                size: GprSize::B64
            }
        )),
        "expected fused CmovCc(Ae): {:?}",
        lowered.vcode.insts
    );
    assert!(
        !lowered
            .vcode
            .insts
            .iter()
            .any(|mi| matches!(mi.kind, MKind::SetCc { .. } | MKind::Test { .. })),
        "must not emit SetCc or Test for fused Select: {:?}",
        lowered.vcode.insts
    );
}

#[test]
fn fused_select_i128_and_f64_verify_and_elide_setcc_test() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    // i128 select with fused ICmp
    {
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::I64, TypeId::I64, TypeId::I128, TypeId::I128],
            vec![TypeId::I128],
            CallingConv::SysV64,
        );
        let fid = m.define_function("sel_i128", sig, Some(FunctionMeta::new(target.features)));
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let (a, b_v, t, fv) = (f.params[0], f.params[1], f.params[2], f.params[3]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let cmp = b.icmp(ICmpPred::Slt, a, b_v);
        let res = b.select(cmp, t, fv);
        b.ret(&[res]);

        let lowered = lower_and_compile(&m);
        let cmov_count = lowered
            .vcode
            .insts
            .iter()
            .filter(|mi| matches!(mi.kind, MKind::CmovCc { cc: Cc::L, .. }))
            .count();
        assert_eq!(cmov_count, 2, "expected 2 fused CmovCc(L) for i128");
        assert!(
            !lowered
                .vcode
                .insts
                .iter()
                .any(|mi| matches!(mi.kind, MKind::SetCc { .. } | MKind::Test { .. })),
            "must not emit SetCc or Test for fused i128 Select"
        );
    }
    // f64 select with fused FCmp
    {
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::F64, TypeId::F64, TypeId::F64, TypeId::F64],
            vec![TypeId::F64],
            CallingConv::SysV64,
        );
        let fid = m.define_function("sel_f64", sig, Some(FunctionMeta::new(target.features)));
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let (a, b_v, t, fv) = (f.params[0], f.params[1], f.params[2], f.params[3]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let cmp = b.fcmp(FCmpPred::Ogt, a, b_v);
        let res = b.select(cmp, t, fv);
        b.ret(&[res]);

        let lowered = lower_and_compile(&m);
        assert!(
            lowered
                .vcode
                .insts
                .iter()
                .any(|mi| matches!(mi.kind, MKind::ScalarFpCmpMask { imm: 1, double: true, .. })),
            "expected pure-XMM ScalarFpCmpMask(1) for f64 select(Ogt): {:?}",
            lowered.vcode.insts
        );
        assert!(
            lowered
                .vcode
                .insts
                .iter()
                .any(|mi| matches!(mi.kind, MKind::ScalarFpBlend { double: true, zero_arm: 0 })),
            "expected pure-XMM ScalarFpBlend for f64 select: {:?}",
            lowered.vcode.insts
        );
        assert!(
            !lowered.vcode.insts.iter().any(|mi| matches!(
                mi.kind,
                MKind::SetCc { .. } | MKind::Test { .. } | MKind::CmovCc { .. }
            )),
            "must not emit SetCc, Test, or GPR CmovCc for pure-XMM f64 Select"
        );
    }
}

#[test]
fn single_use_constant_store_needs_no_value_register() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut m = Module::new(target);
    let sig = Signature::new(vec![TypeId::PTR], vec![], CallingConv::SysV64);
    let mut meta = FunctionMeta::new(target.features);
    meta.opt_level = wz_target::OptLevel::Aggressive;
    let id = m.define_function("store_zero", sig, Some(meta));
    let f = m.defined_func_mut(id).unwrap();
    let dst = f.params[0];
    let bb = f.create_block();
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(bb);
    let zero = b.const_zero(TypeId::I64);
    b.store(dst, zero, 8);
    b.ret(&[]);
    let lowered = lower_and_compile(&m);
    assert!(lowered.vcode.insts.iter().any(|mi| matches!(
        mi.kind,
        MKind::StoreImm { size: GprSize::B64, imm: 0, .. }
    )));
    assert!(!lowered.vcode.insts.iter().any(|mi| matches!(
        mi.kind,
        MKind::Store { .. } | MKind::MovImm { .. }
    )));
}

#[test]
fn single_use_constant_store_checks_width_and_sharing() {
    use wz_target::OptLevel::{Aggressive, Default, Size, MinSize};
    let lower = |ty, raw, level, flags, shared| {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::SysV64);
        let mut meta = FunctionMeta::new(target.features);
        meta.opt_level = level;
        let id = m.define_function("store", sig, Some(meta));
        let f = m.defined_func_mut(id).unwrap();
        let (base, index) = (f.params[0], f.params[1]);
        let block = f.create_block();
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(block);
        let ptr = b.ptr_offset(base, index);
        let value = b.const_int(ty, raw);
        b.store_with_flags(ptr, value, 1, flags);
        if shared {
            b.store(base, value, 1);
        }
        b.ret(&[]);
        let lowered = lower_and_compile(&m);
        let mut stores = lowered.vcode.insts.iter().filter_map(|mi| match mi.kind {
            MKind::StoreImm { size, imm, .. } => Some(Some((size, imm))),
            MKind::Store { .. } => Some(None),
            _ => None,
        });
        let first = stores.next().expect("missing store");
        assert_eq!(stores.next(), shared.then_some(None));
        assert_eq!(stores.next(), None);
        first
    };

    let plain = InstFlags::NONE;
    for (ty, raw, expected) in [
        (TypeId::I1, 1, Some((GprSize::B8, 1))),
        (TypeId::I8, 255, Some((GprSize::B8, -1))),
        (TypeId::I16, 0x8000, Some((GprSize::B16, -32768))),
        (TypeId::I32, 0xffff_ffff, Some((GprSize::B32, -1))),
        (TypeId::I64, 0xffff_ffff_8000_0000, Some((GprSize::B64, i32::MIN))),
        (TypeId::I64, 0x7fff_ffff, Some((GprSize::B64, i32::MAX))),
        (TypeId::I64, 0x8000_0000, None),
        (TypeId::I64, 0xffff_ffff, None),
    ] {
        assert_eq!(lower(ty, raw, Aggressive, plain, false), expected, "{ty} {raw:#x}");
    }
    for level in [Default, Size, MinSize] {
        assert_eq!(lower(TypeId::I64, 1, level, plain, false), None);
    }
    assert_eq!(lower(TypeId::I64, 1, Aggressive, plain, true), None);
    assert_eq!(lower(TypeId::I64, 1, Aggressive, InstFlags::VOLATILE, false), None);
}

#[test]
fn folds_only_single_use_increments_at_the_same_address() {
    for (same_addr, return_sum) in [(true, false), (false, false), (true, true)] {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::SysV64,
        );
        let fid = m.define_function("inc", sig, Some(FunctionMeta::new(target.features)));
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let src = f.params[0];
        let dst = if same_addr { src } else { f.params[1] };
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let old = b.load(src, TypeId::I64, 8);
        let one = b.const_int(TypeId::I64, 1);
        let sum = b.add(old, one);
        b.store(dst, sum, 8);
        b.ret(&[if return_sum { sum } else { one }]);
        let lowered = lower_and_compile(&m);
        let folded = lowered.vcode.insts.iter().any(|mi| {
            matches!(
                mi.kind,
                MKind::IncMem {
                    size: GprSize::B64,
                    ..
                }
            )
        });
        assert_eq!(folded, same_addr && !return_sum);
    }
}

#[test]
fn folds_const_interleaved_cmp_mem_imm_sext_load_and_trunc_store() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    // 1. Load(i32) -> ConstInt(-1) -> ICmp(eq) folds into CmpMemImm(B32, -1).
    // 2. Trunc(i64 -> i32) -> Store(i32) folds directly into Store(B32) with no MovExtend copy.
    // 3. Load(i32) -> SExt(i64) folds into Load(B32, signed: true).
    let mut m = Module::new(target);
    let sig = Signature::new(
        vec![TypeId::PTR, TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::SysV64,
    );
    let fid = m.define_function("folded_i32_ops", sig, Some(FunctionMeta::new(target.features)));
    let f = m.defined_func_mut(fid).unwrap();
    let bb0 = f.create_block();
    let bb_t = f.create_block();
    let bb_f = f.create_block();
    let (base, idx, val64) = (f.params[0], f.params[1], f.params[2]);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(bb0);
    let c4 = b.const_int(TypeId::I64, 4);
    let off = b.binop(Opcode::Mul, InstFlags::NONE, idx, c4);
    let ptr = b.ptr_offset(base, off);
    let ld = b.load(ptr, TypeId::I32, 4);
    let neg1 = b.const_int(TypeId::I32, u32::MAX as u128);
    let eq = b.icmp(ICmpPred::Eq, ld, neg1);
    b.branch(eq, bb_t, bb_f);
    b.switch_to_block(bb_t);
    let tr = b.cast(Opcode::Trunc, val64, TypeId::I32);
    b.store(ptr, tr, 4);
    b.ret(&[val64]);
    b.switch_to_block(bb_f);
    let ld2 = b.load(ptr, TypeId::I32, 4);
    let sx = b.cast(Opcode::SExt, ld2, TypeId::I64);
    b.ret(&[sx]);

    let lowered = lower_and_compile(&m);
    assert!(
        lowered.vcode.insts.iter().any(|mi| matches!(
            mi.kind,
            MKind::CmpMemImm {
                size: GprSize::B32,
                imm: -1,
                ..
            }
        )),
        "expected CmpMemImm(B32, -1) across intervening ConstInt: {:?}",
        lowered.vcode.insts
    );
    assert!(
        lowered.vcode.insts.iter().any(|mi| matches!(
            mi.kind,
            MKind::Load {
                size: GprSize::B32,
                signed: true,
                ..
            }
        )),
        "expected signed Load(B32) for SExt(Load): {:?}",
        lowered.vcode.insts
    );
    assert!(
        !lowered
            .vcode
            .insts
            .iter()
            .any(|mi| matches!(mi.kind, MKind::MovExtend { .. })),
        "expected Trunc+Store and Load+SExt to elide MovExtend: {:?}",
        lowered.vcode.insts
    );
}

#[test]
fn memcpy_dispatches_only_for_dynamic_lengths() {
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
        let target = TargetSpec::parse(triple).unwrap();
        let lower = |size: Option<u128>| {
            let mut m = Module::new(target);
            let sig = Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![],
                target.default_c_call_conv(),
            );
            let mut meta = FunctionMeta::new(target.features);
            meta.opt_level = wz_ir::OptLevel::Default;
            let fid = m.define_function("copy", sig, Some(meta));
            let f = m.defined_func_mut(fid).unwrap();
            let entry = f.create_block();
            let (dst, src, n) = (f.params[0], f.params[1], f.params[2]);
            let mut b = FunctionBuilder::new(f);
            b.switch_to_block(entry);
            let len = size.map_or(n, |s| b.const_int(TypeId::I64, s));
            b.memcpy(dst, src, len, 1, false);
            b.ret(&[]);
            lower_and_compile(&m).vcode.insts
        };

        let small = lower(Some(128));
        assert!(
            small
                .iter()
                .any(|i| matches!(i.kind, MKind::InlineCopy { len: 128, .. }))
        );
        let dynamic = lower(None);
        assert!(
            dynamic
                .iter()
                .any(|i| matches!(i.kind, MKind::InlineCopyDyn { .. }))
        );
        let large = lower(Some(129));
        assert!(
            large
                .iter()
                .any(|i| matches!(i.kind, MKind::CallDirect { .. }))
        );
        assert!(
            !large
                .iter()
                .any(|i| matches!(i.kind, MKind::InlineCopyDyn { .. }))
        );
    }
}

#[test]
fn cmp_mem_imm_inline_fill_and_early_load_hoist_verify() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    // 1. Load + ICmp(load, -1) folds into CmpMemImm.
    {
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::SysV64,
        );
        let fid = m.define_function("cmp_mem", sig, Some(FunctionMeta::new(target.features)));
        let f = m.defined_func_mut(fid).unwrap();
        let bb0 = f.create_block();
        let bb_t = f.create_block();
        let bb_f = f.create_block();
        let (base, idx) = (f.params[0], f.params[1]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb0);
        let c8 = b.const_int(TypeId::I64, 8);
        let neg1 = b.const_int(TypeId::I64, u64::MAX as u128);
        let off = b.binop(Opcode::Mul, InstFlags::NONE, idx, c8);
        let ptr = b.ptr_offset(base, off);
        let val = b.load(ptr, TypeId::I64, 8);
        let eq = b.icmp(ICmpPred::Eq, val, neg1);
        b.branch(eq, bb_t, bb_f);
        b.switch_to_block(bb_t);
        let one = b.const_int(TypeId::I64, 1);
        b.ret(&[one]);
        b.switch_to_block(bb_f);
        let zero = b.const_int(TypeId::I64, 0);
        b.ret(&[zero]);

        let lowered = lower_and_compile(&m);
        assert!(
            lowered
                .vcode
                .insts
                .iter()
                .any(|mi| matches!(mi.kind, MKind::CmpMemImm { imm: -1, .. })),
            "expected CmpMemImm(-1): {:?}",
            lowered.vcode.insts
        );
    }

    // 2. Dynamic Memset lowers to InlineFillDyn and compiles cleanly.
    {
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::SysV64,
        );
        let fid = m.define_function("fill_dyn", sig, Some(FunctionMeta::new(target.features)));
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let (dst, len) = (f.params[0], f.params[1]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let byte = b.const_int(TypeId::I8, 0xff);
        b.memset(dst, byte, len, 8, false);
        b.ret(&[]);

        let lowered = lower_and_compile(&m);
        assert!(
            lowered
                .vcode
                .insts
                .iter()
                .any(|mi| matches!(mi.kind, MKind::InlineFillDyn { byte: Some(0xff) })),
            "expected InlineFillDyn(Some(0xff)): {:?}",
            lowered.vcode.insts
        );
    }

    // 3. Early pure-load hoisting moves load(buf[head]) ahead of wrap_add(head, 1).
    {
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::SysV64,
        );
        let fid = m.define_function("pop_hoist", sig, Some(FunctionMeta::new(target.features)));
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let [buf, head, cap] = [f.params[0], f.params[1], f.params[2]];
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let h1 = {
            let one = b.const_int(TypeId::I64, 1);
            b.add(head, one)
        };
        let wrapped = {
            let diff = b.sub(h1, cap);
            let ge = b.icmp(ICmpPred::Uge, h1, cap);
            b.select(ge, diff, h1)
        };
        let loaded = {
            let stride = b.const_int(TypeId::I64, 8);
            let off = b.binop(Opcode::Mul, InstFlags::NONE, head, stride);
            let elem = b.ptr_offset(buf, off);
            b.load(elem, TypeId::I64, 8)
        };
        let total = b.add(loaded, wrapped);
        b.ret(&[total]);

        let lowered = lower_and_compile(&m);
        let load_pos = lowered
            .vcode
            .insts
            .iter()
            .position(|mi| matches!(mi.kind, MKind::Load { .. }))
            .expect("expected Load");
        let cmov_pos = lowered
            .vcode
            .insts
            .iter()
            .position(|mi| matches!(mi.kind, MKind::CmovCc { .. }))
            .expect("expected CmovCc");
        assert!(
            load_pos < cmov_pos,
            "pure Load should be hoisted before wrap_add CmovCc: load={load_pos}, cmov={cmov_pos}"
        );
    }
}

#[test]
fn r10_allocatable_switch_clobber_and_hot_latch_diamond_verify() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    // Verify R10 is allocatable in SysV64 and Win64 environments.
    let feats = wz_target::X86_64Features::default();
    let sysv = crate::regs::sysv64_env(feats, false);
    let win64 = crate::regs::win64_env(feats, false);
    assert!(
        !sysv.reserved.contains(preg_gpr(Gpr::R10)),
        "R10 must be allocatable on SysV64"
    );
    assert!(
        !win64.reserved.contains(preg_gpr(Gpr::R10)),
        "R10 must be allocatable on Win64"
    );

    // Dense switch jump table with live values across the switch verifies under regalloc.
    {
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::SysV64,
        );
        let fid = m.define_function("sw_r10", sig, Some(FunctionMeta::new(target.features)));
        let f = m.defined_func_mut(fid).unwrap();
        let bb0 = f.create_block();
        let bbs: Vec<_> = (0..5).map(|_| f.create_block()).collect();
        let bb_def = f.create_block();
        let (disc, x, y, z) = (f.params[0], f.params[1], f.params[2], f.params[3]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb0);
        let cases: Vec<(u128, wz_ir::BlockId)> = bbs
            .iter()
            .enumerate()
            .map(|(i, &bb)| (i as u128, bb))
            .collect();
        b.switch(disc, bb_def, cases);
        for (i, &bb) in bbs.iter().enumerate() {
            b.switch_to_block(bb);
            let c = b.const_int(TypeId::I64, i as u128);
            let t0 = b.add(x, y);
            let t1 = b.add(t0, z);
            let t2 = b.add(t1, c);
            b.ret(&[t2]);
        }
        b.switch_to_block(bb_def);
        let t0 = b.sub(x, y);
        let t1 = b.add(t0, z);
        b.ret(&[t1]);

        let _ = lower_and_compile(&m);
    }

    // Loop with diamond (B -> T1 -> cold_grow -> T2 -> L -> hdr) compiles cleanly
    // through hot-latch promotion and loop rotation.
    {
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::SysV64,
        );
        let fid = m.define_function("hot_latch", sig, Some(FunctionMeta::new(target.features)));
        let f = m.defined_func_mut(fid).unwrap();
        let [bb_entry, bb_hdr, bb_body, bb_t1, bb_cold, bb_t2, bb_latch, bb_exit] =
            std::array::from_fn(|_| f.create_block());
        let [arr, n, out] = [f.params[0], f.params[1], f.params[2]];
        let mut b = FunctionBuilder::new(f);

        b.switch_to_block(bb_entry);
        let init_zero = b.const_int(TypeId::I64, 0);
        let step = b.const_int(TypeId::I64, 1);
        b.jump(bb_hdr);

        b.switch_to_block(bb_hdr);
        let (idx_phi, idx) = b.phi(TypeId::I64, &[(bb_entry, init_zero)]);
        let (acc_phi, acc) = b.phi(TypeId::I64, &[(bb_entry, init_zero)]);
        let done = b.icmp(ICmpPred::Eq, idx, n);
        b.branch(done, bb_exit, bb_body);

        b.switch_to_block(bb_body);
        let elem_ptr = {
            let stride = b.const_int(TypeId::I64, 8);
            let byte_off = b.binop(Opcode::Mul, InstFlags::NONE, idx, stride);
            b.ptr_offset(arr, byte_off)
        };
        let is_unvis = {
            let cur = b.load(elem_ptr, TypeId::I64, 8);
            let sentinel = b.const_int(TypeId::I64, u64::MAX as u128);
            b.icmp(ICmpPred::Eq, cur, sentinel)
        };
        b.branch(is_unvis, bb_t1, bb_latch);

        b.switch_to_block(bb_t1);
        b.store(elem_ptr, acc, 8);
        let limit = b.const_int(TypeId::I64, 100);
        let at_cap = b.icmp(ICmpPred::Eq, acc, limit);
        b.branch(at_cap, bb_cold, bb_t2);

        b.switch_to_block(bb_cold);
        b.store(out, acc, 8);
        b.jump(bb_t2);

        b.switch_to_block(bb_t2);
        let bumped = b.add(acc, step);
        b.jump(bb_latch);

        b.switch_to_block(bb_latch);
        let (_, merged_acc) = b.phi(TypeId::I64, &[(bb_body, acc), (bb_t2, bumped)]);
        let next_idx = b.add(idx, step);
        b.jump(bb_hdr);

        b.add_phi_incoming(idx_phi, bb_latch, next_idx);
        b.add_phi_incoming(acc_phi, bb_latch, merged_acc);

        b.switch_to_block(bb_exit);
        b.ret(&[acc]);

        let _ = lower_and_compile(&m);
    }
}

#[test]
fn signed_pow2_div_rem_avoids_idiv_and_shares_bias() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut m = Module::new(target);
    let sig = Signature::new(
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::SysV64,
    );
    let fid = m.define_function("div_rem_128", sig, Some(FunctionMeta::new(target.features)));
    let f = m.defined_func_mut(fid).unwrap();
    let bb = f.create_block();
    let x = f.params[0];
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(bb);
    let c128 = b.const_int(TypeId::I64, 128);
    let q = b.binop(Opcode::SDiv, InstFlags::NONE, x, c128);
    let r = b.binop(Opcode::SRem, InstFlags::NONE, x, c128);
    let sum = b.add(q, r);
    let c2 = b.const_int(TypeId::I64, 2);
    let q2 = b.binop(Opcode::SDiv, InstFlags::NONE, sum, c2);
    let cbig = b.const_int(TypeId::I64, 1u128 << 40);
    let rbig = b.binop(Opcode::SRem, InstFlags::NONE, q2, cbig);
    let cneg4 = b.const_int(TypeId::I64, (-4i64) as u64 as u128);
    let qneg = b.binop(Opcode::SDiv, InstFlags::NONE, rbig, cneg4);
    b.ret(&[qneg]);

    let lowered = lower_and_compile(&m);
    assert!(
        !lowered
            .vcode
            .insts
            .iter()
            .any(|mi| matches!(mi.kind, MKind::DivRem { .. })),
        "expected zero DivRem for signed power-of-two div/rem: {:?}",
        lowered.vcode.insts
    );
    // `x / 128` and `x % 128` share a single `lea + test + cmovns` adjustment.
    let cmov_ns = lowered
        .vcode
        .insts
        .iter()
        .filter(|mi| matches!(mi.kind, MKind::CmovCc { cc: Cc::Ns, .. }))
        .count();
    assert_eq!(
        cmov_ns, 2,
        "expected 1 shared cmovns for (x/128, x%128) + 1 for (x/-4): {:?}",
        lowered.vcode.insts
    );
}

#[test]
fn multi_use_icmp_and_fcmp_select_fuse_single_cmp_and_two_cmovs() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut m = Module::new(target);
    let sig = Signature::new(
        vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::SysV64,
    );
    let fid = m.define_function("argmin_pair", sig, Some(FunctionMeta::new(target.features)));
    let f = m.defined_func_mut(fid).unwrap();
    let bb = f.create_block();
    let (d, best_d, i, best_i) = (f.params[0], f.params[1], f.params[2], f.params[3]);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(bb);
    let cond = b.icmp(ICmpPred::Slt, d, best_d);
    let new_d = b.select(cond, d, best_d);
    let new_i = b.select(cond, i, best_i);
    let out = b.add(new_d, new_i);
    b.ret(&[out]);

    let lowered = lower_and_compile(&m);
    let cmps = lowered
        .vcode
        .insts
        .iter()
        .filter(|mi| matches!(mi.kind, MKind::Cmp { .. }))
        .count();
    let cmovs = lowered
        .vcode
        .insts
        .iter()
        .filter(|mi| matches!(mi.kind, MKind::CmovCc { cc: Cc::L, .. }))
        .count();
    assert_eq!(cmps, 1, "expected 1 shared Cmp: {:?}", lowered.vcode.insts);
    assert_eq!(cmovs, 2, "expected 2 fused CmovCc(L): {:?}", lowered.vcode.insts);
    assert!(
        !lowered
            .vcode
            .insts
            .iter()
            .any(|mi| matches!(mi.kind, MKind::SetCc { .. } | MKind::Test { .. })),
        "expected zero SetCc/Test: {:?}",
        lowered.vcode.insts
    );
}

#[test]
fn vec_i64_const_ashr_lowers_to_vec_shift_imm_on_sse2_and_avx2() {
    for (triple, ty, width) in [
        ("x86_64-unknown-linux-gnu", TypeId::V128_I64, VecWidth::V128),
        ("x86_64-unknown-linux-gnu", TypeId::V256_I64, VecWidth::V256),
    ] {
        let mut target = TargetSpec::parse(triple).unwrap();
        if width == VecWidth::V256 {
            target.features = wz_target::CpuFeatures::X86_64(wz_target::X86_64Features::x86_64_v3());
        }
        let mut m = Module::new(target);
        let sig = Signature::new(vec![ty], vec![ty], CallingConv::SysV64);
        let fid = m.define_function("v_ashr_i64", sig, Some(FunctionMeta::new(target.features)));
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let x = f.params[0];
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let mut cur = x;
        for k in [0u64, 1, 31, 62, 63] {
            let s = b.const_int(TypeId::I64, u128::from(k));
            let sv = b.vec_splat(s, ty);
            cur = b.binop(Opcode::AShr, InstFlags::NONE, cur, sv);
        }
        b.ret(&[cur]);

        let lowered = lower_and_compile(&m);
        let imm_shifts = lowered
            .vcode
            .insts
            .iter()
            .filter(|mi| {
                matches!(
                    mi.kind,
                    MKind::VecShiftImm {
                        op: crate::vcode::VecArithOp::AShr,
                        lane: wz_ir::LaneType::I64,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(
            imm_shifts, 5,
            "expected 5 VecShiftImm(AShr, I64) for {ty:?}: {:?}",
            lowered.vcode.insts
        );
    }
}

#[test]
fn branch_cmp_fuses_across_intervening_pure_add() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut m = Module::new(target);
    let sig = Signature::new(
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::SysV64,
    );
    let fid = m.define_function("branch_over_inc", sig, Some(FunctionMeta::new(target.features)));
    let f = m.defined_func_mut(fid).unwrap();
    let bb0 = f.create_block();
    let bb_t = f.create_block();
    let bb_f = f.create_block();
    let (ptr, i) = (f.params[0], f.params[1]);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(bb0);
    let c3 = b.const_int(TypeId::I64, 3);
    let off = b.binop(Opcode::Shl, InstFlags::NONE, i, c3);
    let p = b.ptr_offset(ptr, off);
    let v = b.load(p, TypeId::I64, 8);
    let zero = b.const_int(TypeId::I64, 0);
    let is_zero = b.icmp(ICmpPred::Eq, v, zero);
    let one = b.const_int(TypeId::I64, 1);
    let next_i = b.add(i, one);
    b.branch(is_zero, bb_t, bb_f);
    b.switch_to_block(bb_t);
    b.ret(&[next_i]);
    b.switch_to_block(bb_f);
    b.ret(&[i]);

    let lowered = lower_and_compile(&m);
    assert!(
        lowered
            .vcode
            .insts
            .iter()
            .any(|mi| matches!(mi.kind, MKind::CmpMemImm { imm: 0, .. })),
        "expected folded CmpMemImm deferred past Add(i, 1): {:?}",
        lowered.vcode.insts
    );
    assert!(
        !lowered
            .vcode
            .insts
            .iter()
            .any(|mi| matches!(mi.kind, MKind::SetCc { .. } | MKind::Test { .. })),
        "expected fused branch without SetCc/Test: {:?}",
        lowered.vcode.insts
    );
}

#[test]
fn scaled_index_add_sub_folds_into_base_index_disp() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut m = Module::new(target);
    let sig = Signature::new(
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::SysV64,
    );
    let fid = m.define_function("stencil_load", sig, Some(FunctionMeta::new(target.features)));
    let f = m.defined_func_mut(fid).unwrap();
    let bb = f.create_block();
    let (base, i) = (f.params[0], f.params[1]);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(bb);
    let c129 = b.const_int(TypeId::I64, 129);
    let c3 = b.const_int(TypeId::I64, 3);
    let idx_sub = b.sub(i, c129);
    let off_sub = b.binop(Opcode::Shl, InstFlags::NONE, idx_sub, c3);
    let p_sub = b.ptr_offset(base, off_sub);
    let a = b.load(p_sub, TypeId::I64, 8);
    let idx_add = b.add(i, c129);
    let off_add = b.binop(Opcode::Shl, InstFlags::NONE, idx_add, c3);
    let p_add = b.ptr_offset(base, off_add);
    let d = b.load(p_add, TypeId::I64, 8);
    let sum = b.add(a, d);
    b.ret(&[sum]);

    let lowered = lower_and_compile(&m);
    assert!(
        lowered.vcode.insts.iter().any(|mi| matches!(
            mi.kind,
            MKind::Load {
                addr: crate::vcode::VAddr::BaseIndexDisp {
                    scale: crate::enc::regs::Scale::S8,
                    disp: -1032,
                    ..
                },
                ..
            }
        )),
        "expected [base + i*8 - 1032]: {:?}",
        lowered.vcode.insts
    );
    assert!(
        lowered.vcode.insts.iter().any(|mi| matches!(
            mi.kind,
            MKind::Load {
                addr: crate::vcode::VAddr::BaseIndexDisp {
                    scale: crate::enc::regs::Scale::S8,
                    disp: 1032,
                    ..
                },
                ..
            }
        )),
        "expected [base + i*8 + 1032]: {:?}",
        lowered.vcode.insts
    );
}

#[test]
fn sse2_pack_uzp_shuffles_emit_compact_packssdw_and_packuswb() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut m = Module::new(target);
    let sig = Signature::new(
        vec![TypeId::V128_I16, TypeId::V128_I16, TypeId::V128_I8, TypeId::V128_I8],
        vec![TypeId::V128_I8],
        CallingConv::SysV64,
    );
    let fid = m.define_function("uzp_pack", sig, Some(FunctionMeta::new(target.features)));
    let f = m.defined_func_mut(fid).unwrap();
    let bb = f.create_block();
    let (w0, w1, b0, b1) = (f.params[0], f.params[1], f.params[2], f.params[3]);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(bb);
    let uzp16 = b.vec_shuffle(w0, w1, &[0, 2, 4, 6, 8, 10, 12, 14]);
    let uzp16_b = b.cast(Opcode::Bitcast, uzp16, TypeId::V128_I8);
    let uzp8 = b.vec_shuffle(
        b0,
        b1,
        &[0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30],
    );
    let out = b.add(uzp16_b, uzp8);
    b.ret(&[out]);

    verify_module(&m).expect("test IR must verify");
    let func_syms = vec![SymRef(0)];
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 1,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    let obj = compile_module(&m, &ctx).unwrap();
    let code_len = obj.functions[0].bytes.len();
    // With packssdw + packuswb, the entire function is ~70 bytes (vs >450 bytes with scalar pextrw/pinsrw).
    assert!(
        code_len < 160,
        "expected compact SSE2 packssdw/packuswb emission, got {code_len} bytes"
    );
}

#[test]
fn fp_select_hw_minmax_zero_arm_and_zext_mask_lower_cleanly() {
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
        let mut target = TargetSpec::parse(triple).unwrap();
        if triple.contains("windows") {
            target.features = wz_target::CpuFeatures::X86_64(wz_target::X86_64Features::x86_64_v3());
        }
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::F64, TypeId::F64, TypeId::I64],
            vec![TypeId::F64],
            if triple.contains("windows") {
                CallingConv::Win64
            } else {
                CallingConv::SysV64
            },
        );
        let fid = m.define_function("fp_sel_mix", sig, Some(FunctionMeta::new(target.features)));
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let (a, b_v, k) = (f.params[0], f.params[1], f.params[2]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        // Pattern 1: Olt(a, b) ? a : b -> 1-insn HwMin(a, b)
        let lt = b.fcmp(FCmpPred::Olt, a, b_v);
        let mn = b.select(lt, a, b_v);
        // Pattern 2: Ogt(a, 0.0) ? mn : +0.0 -> zero-arm ScalarFpBlend(zero_arm=1)
        let z0 = b.const_f64(0.0);
        let gt0 = b.fcmp(FCmpPred::Ogt, a, z0);
        let clamped = b.select(gt0, mn, z0);
        // Pattern 3: And(k, 0xFFFF_FFFF) -> MovExtend(B32 -> B64)
        let m32 = b.const_int(TypeId::I64, 0xFFFF_FFFF);
        let masked = b.binop(Opcode::And, InstFlags::NONE, k, m32);
        let c7 = b.const_int(TypeId::I64, 7);
        let nz = b.icmp(ICmpPred::Ne, masked, c7);
        let out = b.select(nz, clamped, b_v);
        b.ret(&[out]);

        let lowered = lower_and_compile(&m);
        assert!(
            lowered.vcode.insts.iter().any(|mi| matches!(
                mi.kind,
                MKind::ScalarFp {
                    op: crate::vcode::ScalarFpOp::HwMin,
                    double: true
                }
            )),
            "expected HwMin on {triple}: {:?}",
            lowered.vcode.insts
        );
        assert!(
            lowered.vcode.insts.iter().any(|mi| matches!(
                mi.kind,
                MKind::ScalarFpBlend {
                    double: true,
                    zero_arm: 1
                }
            )),
            "expected zero_arm=1 ScalarFpBlend on {triple}: {:?}",
            lowered.vcode.insts
        );
        assert!(
            lowered.vcode.insts.iter().any(|mi| matches!(
                mi.kind,
                MKind::MovExtend {
                    src_size: GprSize::B32,
                    dst_size: GprSize::B64,
                    signed: false
                }
            )),
            "expected MovExtend(B32->B64) for And(k, 0xFFFF_FFFF) on {triple}: {:?}",
            lowered.vcode.insts
        );
    }
}

#[test]
fn peels_shift_count_mask_fuses_and_test_and_folds_cross_block_scaled_index() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut m = Module::new(target);
    let sig = Signature::new(
        vec![TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::I1],
        vec![TypeId::I64],
        CallingConv::SysV64,
    );
    let fid = m.define_function("b4_opts", sig, Some(FunctionMeta::new(target.features)));
    let f = m.defined_func_mut(fid).unwrap();
    let bb0 = f.create_block();
    let bb1 = f.create_block();
    let bb2 = f.create_block();
    let (ptr, idx, mask_in, cond) = (f.params[0], f.params[1], f.params[2], f.params[3]);
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(bb0);
    // Cross-block scaled index: `off = idx << 3` in bb0, used only by PtrOffset in bb1.
    let c3 = b.const_int(TypeId::I64, 3);
    let off = b.binop(Opcode::Shl, InstFlags::NONE, idx, c3);
    // `(mask_in & 0x10) == 0` -> fused `MKind::Test { imm: Some(0x10) }` (no And emitted).
    let c16 = b.const_int(TypeId::I64, 0x10);
    let bit = b.binop(Opcode::And, InstFlags::NONE, mask_in, c16);
    let z0 = b.const_int(TypeId::I64, 0);
    let is_zero = b.icmp(ICmpPred::Eq, bit, z0);
    let br_c = b.binop(Opcode::And, InstFlags::NONE, is_zero, cond);
    b.branch(br_c, bb1, bb2);

    b.switch_to_block(bb1);
    let elem_ptr = b.ptr_offset(ptr, off);
    let loaded = b.load(elem_ptr, TypeId::I64, 8);
    // Redundant shift-count mask + trunc: `1u32 << ((loaded & 31) as u32)` -> peel And & Trunc!
    let c31 = b.const_int(TypeId::I64, 31);
    let m31 = b.binop(Opcode::And, InstFlags::NONE, loaded, c31);
    let cnt32 = b.cast(Opcode::Trunc, m31, TypeId::I32);
    let one32 = b.const_int(TypeId::I32, 1);
    let sh = b.binop(Opcode::Shl, InstFlags::NONE, one32, cnt32);
    let sh64 = b.cast(Opcode::ZExt, sh, TypeId::I64);
    b.ret(&[sh64]);

    b.switch_to_block(bb2);
    let zero_ret = b.const_int(TypeId::I64, 0);
    b.ret(&[zero_ret]);

    let lowered = lower_and_compile(&m);
    assert!(
        lowered.vcode.insts.iter().any(|mi| matches!(
            mi.kind,
            MKind::Test {
                size: GprSize::B64,
                imm: Some(0x10)
            }
        )),
        "expected Test(imm=0x10) fusion: {:?}",
        lowered.vcode.insts
    );
    assert!(
        lowered.vcode.insts.iter().any(|mi| matches!(
            mi.kind,
            MKind::Load {
                addr: crate::vcode::VAddr::BaseIndexDisp {
                    scale: crate::enc::regs::Scale::S8,
                    disp: 0,
                    ..
                },
                ..
            }
        )),
        "expected cross-block [ptr + idx*8] fold: {:?}",
        lowered.vcode.insts
    );
    assert!(
        !lowered.vcode.insts.iter().any(|mi| matches!(
            mi.kind,
            MKind::AluRI {
                op: AluOp::And,
                imm: 31,
                ..
            } | MKind::AluRI {
                op: AluOp::Shl,
                imm: 3,
                ..
            }
        )),
        "expected DCE of peeled `& 31` and folded `<< 3`: {:?}",
        lowered.vcode.insts
    );
}

#[test]
fn folds_single_use_fp_loads_into_scalar_fp_mem_and_ucomi_mem() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = wz_ir::ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "dot_cmp",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::F64],
        vec![TypeId::F64],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(fid);
        let a = fb.param(0);
        let b = fb.param(1);
        let idx = fb.param(2);
        let acc = fb.param(3);
        let entry = fb.create_block();
        let hi = fb.create_block();
        let lo = fb.create_block();
        fb.switch_to_block(entry);
        let c3 = fb.const_int(TypeId::I64, 3);
        let off = fb.binop(Opcode::Shl, InstFlags::NONE, idx, c3);
        let pa = fb.ptr_offset(a, off);
        let pb = fb.ptr_offset(b, off);
        let va = fb.load(pa, TypeId::F64, 8);
        let vb = fb.load(pb, TypeId::F64, 8);
        let prod = fb.binop(Opcode::FMul, InstFlags::NONE, va, vb);
        let sum = fb.binop(Opcode::FAdd, InstFlags::NONE, acc, prod);
        let vc = fb.load(pa, TypeId::F64, 8);
        let gt = fb.fcmp(wz_ir::FCmpPred::Ogt, sum, vc);
        fb.branch(gt, hi, lo);
        fb.switch_to_block(hi);
        fb.ret(&[sum]);
        fb.switch_to_block(lo);
        fb.ret(&[acc]);
        fb.finish();
    }
    let mut m = mb.finish();
    m.defined_func_mut(fid).unwrap().meta.opt_level = wz_target::OptLevel::Aggressive;
    let lowered = lower_and_compile(&m);
    assert!(
        lowered.vcode.insts.iter().any(|mi| matches!(
            mi.kind,
            MKind::ScalarFpMem {
                op: crate::vcode::ScalarFpOp::Mul,
                double: true,
                ..
            }
        )),
        "expected FMul(load, load) to fold RHS load into ScalarFpMem: {:?}",
        lowered.vcode.insts
    );
    assert!(
        lowered
            .vcode
            .insts
            .iter()
            .any(|mi| matches!(mi.kind, MKind::UcomiMem { double: true, .. })),
        "expected FCmp(sum, load) to fold RHS load into UcomiMem: {:?}",
        lowered.vcode.insts
    );
}

#[test]
fn vec_insert_splat_f64_avoids_gpr_roundtrip_and_lane0_extract_coalesces() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = wz_ir::ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "pack_unpack_f64",
        vec![TypeId::F64, TypeId::F64, TypeId::I64, TypeId::I64],
        vec![TypeId::F64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let (a, b, i, j) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let sp = fb.vec_splat(a, TypeId::V128_F64);
        let pair = fb.vec_insert_lane(sp, 1, b);
        let prod = fb.binop(Opcode::FMul, InstFlags::NONE, pair, pair);
        let ne = fb.icmp(ICmpPred::Ne, i, j);
        let lo = fb.vec_extract_lane(prod, 0);
        let hi = fb.vec_extract_lane(prod, 1);
        let sum = fb.binop(Opcode::FAdd, InstFlags::NONE, lo, hi);
        let sel = fb.select(ne, sum, lo);
        fb.ret(&[sel]);
        fb.finish();
    }
    let mut m = mb.finish();
    m.defined_func_mut(fid).unwrap().meta.opt_level = wz_target::OptLevel::Aggressive;
    let lowered = lower_and_compile(&m);
    assert!(
        !lowered.vcode.insts.iter().any(|mi| matches!(mi.kind, MKind::VecSplat { .. })),
        "dead VecSplat feeding VecInsertLane(1) must be eliminated by VCode DCE"
    );
    assert!(
        !lowered.vcode.insts.iter().any(|mi| matches!(
            mi.kind,
            MKind::VecExtractLane {
                lane: wz_ir::LaneType::F64,
                index: 0,
                ..
            }
        )),
        "V128 F64 lane-0 extract must lower to coalescible Copy"
    );
    // Only 1 SetCc (from `ne`), never a redundant second `test + setne` in `get_or_emit_fp_mask`.
    let setcc_cnt = lowered
        .vcode
        .insts
        .iter()
        .filter(|mi| matches!(mi.kind, MKind::SetCc { .. }))
        .count();
    assert_eq!(setcc_cnt, 1, "materialized ICmp i1 must negate directly without redundant SetCc");
}
