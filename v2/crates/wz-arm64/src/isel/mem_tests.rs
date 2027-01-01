use wz_ir::{CallingConv, ModuleBuilder, TypeId};
use wz_target::{OptLevel, TargetSpec};

use super::*;
use crate::ModuleCtx;
use crate::enc::SymRef;
use crate::isel::{ModuleInfo, lower_function_with_opt};

fn has_inline_copy_dyn(m: &wz_ir::Module, opt: OptLevel) -> bool {
    let func_syms: Vec<SymRef> = (0..m.func_index.len()).map(|i| SymRef(i as u32)).collect();
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: func_syms.len() as u32,
        pic: true,
        emit_debug: false,
        verify_regalloc: false,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let mi = ModuleInfo::new(m, &ctx);
    let lowered = lower_function_with_opt(&mi, &m.functions[0], opt).expect("lower");
    lowered
        .vcode
        .insts
        .iter()
        .any(|vi| matches!(vi.kind, MKind::InlineCopyDyn { .. }))
}

#[test]
fn pair_loads_after_copy_only_for_the_same_frame_object() {
    for same_slot in [true, false] {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = mb.declare_function(
            "copy_fields", vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Aapcs64,
        );
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let src = fb.param(0);
        // Force both candidate objects beyond the signed LDP offset range.
        let pad = fb.create_slot(512, 32);
        let a = fb.create_slot(96, 8);
        let b = fb.create_slot(96, 8);
        let pad_ptr = fb.addr_of_slot(pad);
        let a_ptr = fb.addr_of_slot(a);
        let b_ptr = fb.addr_of_slot(b);
        let n = fb.const_int(TypeId::I64, 96);
        let lo = fb.const_int(TypeId::I64, 16);
        let hi = fb.const_int(TypeId::I64, 24);
        fb.store(pad_ptr, n, 8);
        fb.memcpy(a_ptr, src, n, 8, false);
        fb.memcpy(b_ptr, src, n, 8, false);
        let base = if same_slot { b_ptr } else { a_ptr };
        let p = fb.ptr_offset(base, lo);
        let q = fb.ptr_offset(base, hi);
        let x = fb.load(p, TypeId::I64, 8);
        let y = fb.load(q, TypeId::I64, 8);
        let sum = fb.add(x, y);
        fb.ret(&[sum]);
        fb.finish();
        let mut m = mb.finish();
        m.defined_func_mut(fid).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;
        let (lowered, words, _) =
            crate::isel::tests::compile_and_lower_with_opt(&m, OptLevel::Aggressive);
        let reg_loads = lowered.vcode.insts.iter().filter(|vi| matches!(
            vi.kind, MKind::Mem { op: MemOp::Int(LdStOp::LdrX), base: MBase::Reg, .. }
        )).count();
        assert_eq!(reg_loads, if same_slot { 2 } else { 0 });
        let paired = words.iter().any(|&w| w & 0xffff_8000 == 0xa941_0000 && (w >> 5) & 31 != 31);
        assert_eq!(paired, same_slot, "{words:#x?}");
    }
}

#[test]
fn scalable_slot_keeps_scalar_accesses_on_its_base_across_copies() {
    use wz_target::{Arm64Features, CpuFeatures};

    let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap());
    let fid = mb.declare_function("copy_prefix", vec![], vec![TypeId::I64], CallingConv::Aapcs64);
    let mut fb = mb.build_function(fid);
    let bb = fb.create_block();
    fb.switch_to_block(bb);
    let fixed = fb.create_slot(96, 16);
    let s = fb.create_scalable_slot(96, 16);
    let src = fb.addr_of_slot(fixed);
    let dst = fb.addr_of_slot(s);
    let zero = fb.const_int(TypeId::I8, 0);
    let full = fb.const_int(TypeId::I64, 96);
    let prefix = fb.const_int(TypeId::I64, 64);
    let value = fb.const_int(TypeId::I64, 42);
    fb.memset(src, zero, full, 16, false);
    fb.memcpy(dst, src, full, 16, false);
    let field = fb.ptr_offset(dst, prefix);
    fb.store(field, value, 8);
    // The prefix copy leaves the field intact and can supply the next load's base.
    fb.memcpy(dst, src, prefix, 16, false);
    let result = fb.load(field, TypeId::I64, 8);
    fb.ret(&[result]);
    fb.finish();
    let mut m = mb.finish();
    let meta = &mut m.defined_func_mut(fid).unwrap().meta;
    meta.opt_level = wz_ir::OptLevel::Aggressive;
    meta.target_features = CpuFeatures::AArch64(Arm64Features {
        sve: true,
        ..Arm64Features::baseline()
    });

    let (lowered, _, _) = crate::isel::tests::compile_and_lower_with_opt(&m, OptLevel::Aggressive);
    let vc = &lowered.vcode;
    let frame = vc.insts.iter().position(|vi| matches!(
        vi.kind, MKind::FrameAddr { obj, addend: 0 } if obj == s.raw()
    )).expect("scalable slot address");
    let [Operand::Def(base, _)] = vc.inst_ops(frame) else {
        panic!("expected FrameAddr to define a base register");
    };
    for expected in [LdStOp::StrX, LdStOp::LdrX] {
        assert!(vc.insts.iter().enumerate().any(|(i, vi)| {
            matches!(vi.kind, MKind::Mem {
                op: MemOp::Int(op), base: MBase::Reg, off: 64, ..
            } if op == expected)
                && matches!(vc.inst_ops(i), [_, Operand::Use(r, _)] if r == base)
        }), "expected {expected:?} at the scalable slot base + 64");
    }
}

#[test]
fn inline_copy_dyn_skips_cold_blocks_and_keeps_hot_non_loop_copies() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();

    // 1. Large non-cold function keeps `InlineCopyDyn` (e.g. post-loop clean-string copies).
    let mut mb_large = ModuleBuilder::new(target);
    let f_large = mb_large.declare_function(
        "large_non_loop_copy",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb_large.build_function(f_large);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let (dst, src, mut acc) = (fb.param(0), fb.param(1), fb.param(2));
        let c1 = fb.const_int(TypeId::I64, 1);
        for _ in 0..150 {
            acc = fb.add(acc, c1);
        }
        fb.memcpy(dst, src, acc, 1, false);
        fb.ret(&[acc]);
        fb.finish();
    }
    let mut m_large = mb_large.finish();
    m_large.defined_func_mut(f_large).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;
    assert!(
        has_inline_copy_dyn(&m_large, OptLevel::Aggressive),
        "non-cold dynamic memcpy must keep InlineCopyDyn even in large functions"
    );

    // 2. Dynamic memcpy in a cold block emits `bl _memcpy`, not `InlineCopyDyn`.
    let mut mb_cold = ModuleBuilder::new(target);
    let f_cold = mb_cold.declare_function(
        "cold_block_copy",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::I1],
        vec![TypeId::I64],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb_cold.build_function(f_cold);
        let entry = fb.create_block();
        let cold = fb.create_block();
        let hot = fb.create_block();
        fb.set_block_cold(cold, true);
        fb.switch_to_block(entry);
        let (dst, src, n, cond) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
        fb.branch(cond, cold, hot);
        fb.switch_to_block(cold);
        fb.memcpy(dst, src, n, 1, false);
        fb.ret(&[n]);
        fb.switch_to_block(hot);
        fb.ret(&[n]);
        fb.finish();
    }
    let mut m_cold = mb_cold.finish();
    m_cold.defined_func_mut(f_cold).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;
    assert!(
        !has_inline_copy_dyn(&m_cold, OptLevel::Aggressive),
        "cold-block dynamic memcpy must emit bl memcpy"
    );
}

fn has_inline_fill_dyn(m: &wz_ir::Module, opt: OptLevel) -> bool {
    let func_syms: Vec<SymRef> = (0..m.func_index.len()).map(|i| SymRef(i as u32)).collect();
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: func_syms.len() as u32,
        pic: true,
        emit_debug: false,
        verify_regalloc: false,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let mi = ModuleInfo::new(m, &ctx);
    let lowered = lower_function_with_opt(&mi, &m.functions[0], opt).expect("lower");
    lowered
        .vcode
        .insts
        .iter()
        .any(|vi| matches!(vi.kind, MKind::InlineFillDyn { .. }))
}

#[test]
fn inline_fill_dyn_gates_on_cold_loop_and_size() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();

    // 1. Small non-loop function calls memset helper (InlineFillDyn restricted to loops).
    let mut mb_small = ModuleBuilder::new(target);
    let f_small = mb_small.declare_function(
        "small_fill",
        vec![TypeId::PTR, TypeId::I8, TypeId::I64],
        vec![],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb_small.build_function(f_small);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let (dst, val, len) = (fb.param(0), fb.param(1), fb.param(2));
        fb.memset(dst, val, len, 1, false);
        fb.ret(&[]);
        fb.finish();
    }
    let mut m_small = mb_small.finish();
    m_small.defined_func_mut(f_small).unwrap().meta.opt_level = wz_ir::OptLevel::Default;
    assert!(!has_inline_fill_dyn(&m_small, OptLevel::Default));

    // 2. Large non-loop function (> 100 insts, loop_depth == 0) calls memset helper.
    let mut mb_large = ModuleBuilder::new(target);
    let f_large = mb_large.declare_function(
        "large_fill",
        vec![TypeId::PTR, TypeId::I8, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb_large.build_function(f_large);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let (dst, val, mut acc) = (fb.param(0), fb.param(1), fb.param(2));
        let c1 = fb.const_int(TypeId::I64, 1);
        for _ in 0..110 {
            acc = fb.add(acc, c1);
        }
        fb.memset(dst, val, acc, 1, false);
        fb.ret(&[acc]);
        fb.finish();
    }
    let mut m_large = mb_large.finish();
    m_large.defined_func_mut(f_large).unwrap().meta.opt_level = wz_ir::OptLevel::Default;
    assert!(!has_inline_fill_dyn(&m_large, OptLevel::Default));

    // 3. Large function with memset inside a non-cold loop keeps InlineFillDyn.
    let mut mb_loop = ModuleBuilder::new(target);
    let f_loop = mb_loop.declare_function(
        "large_loop_fill",
        vec![TypeId::PTR, TypeId::I8, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb_loop.build_function(f_loop);
        let entry = fb.create_block();
        let loop_bb = fb.create_block();
        let exit_bb = fb.create_block();
        fb.switch_to_block(entry);
        let (dst, val, mut acc) = (fb.param(0), fb.param(1), fb.param(2));
        let c1 = fb.const_int(TypeId::I64, 1);
        for _ in 0..110 {
            acc = fb.add(acc, c1);
        }
        fb.jump(loop_bb);
        fb.switch_to_block(loop_bb);
        let (phi, cnt) = fb.phi(TypeId::I64, &[(entry, acc)]);
        fb.memset(dst, val, cnt, 1, false);
        let next = fb.sub(cnt, c1);
        fb.add_phi_incoming(phi, loop_bb, next);
        let z = fb.const_int(TypeId::I64, 0);
        let cond = fb.icmp(wz_ir::ICmpPred::Ne, next, z);
        fb.branch(cond, loop_bb, exit_bb);
        fb.switch_to_block(exit_bb);
        fb.ret(&[next]);
        fb.finish();
    }
    let mut m_loop = mb_loop.finish();
    m_loop.defined_func_mut(f_loop).unwrap().meta.opt_level = wz_ir::OptLevel::Default;
    assert!(has_inline_fill_dyn(&m_loop, OptLevel::Default));

    // 4. Cold block memset calls helper even in a small function.
    let mut mb_cold = ModuleBuilder::new(target);
    let f_cold = mb_cold.declare_function(
        "cold_fill",
        vec![TypeId::PTR, TypeId::I8, TypeId::I64, TypeId::I1],
        vec![],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb_cold.build_function(f_cold);
        let entry = fb.create_block();
        let cold = fb.create_block();
        let hot = fb.create_block();
        fb.set_block_cold(cold, true);
        fb.switch_to_block(entry);
        let (dst, val, n, cond) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
        fb.branch(cond, cold, hot);
        fb.switch_to_block(cold);
        fb.memset(dst, val, n, 1, false);
        fb.ret(&[]);
        fb.switch_to_block(hot);
        fb.ret(&[]);
        fb.finish();
    }
    let mut m_cold = mb_cold.finish();
    m_cold.defined_func_mut(f_cold).unwrap().meta.opt_level = wz_ir::OptLevel::Default;
    assert!(!has_inline_fill_dyn(&m_cold, OptLevel::Default));
}

#[test]
fn match_reg_index_unwraps_and_u32_and_clean_zext_load_i8_only() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let lower_one = |m: &wz_ir::Module| -> crate::isel::Lowered {
        let func_syms: Vec<SymRef> = (0..m.func_index.len()).map(|i| SymRef(i as u32)).collect();
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: func_syms.len() as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: false,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(m, &ctx);
        lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default).expect("lower")
    };

    // 1. `And(x, 0xffff_ffff)` unwraps to `RegExtend::Uxtw` with no `and` instruction.
    let mut mb_and = ModuleBuilder::new(target);
    let f_and = mb_and.declare_function(
        "idx_and_u32",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I32],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb_and.build_function(f_and);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let (base, x) = (fb.param(0), fb.param(1));
        let mask = fb.const_int(TypeId::I64, 0xffff_ffff);
        let masked = fb.binop(Opcode::And, wz_ir::InstFlags::NONE, x, mask);
        let ptr = fb.ptr_offset(base, masked);
        let v = fb.load(ptr, TypeId::I32, 4);
        fb.ret(&[v]);
        fb.finish();
    }
    let lowered_and = lower_one(&mb_and.finish());
    assert!(
        lowered_and.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::Real(A64Inst::LoadStore {
                op: LdStOp::LdrW,
                mode: AddrMode::Reg {
                    extend: RegExtend::Uxtw,
                    shifted: false,
                    ..
                },
                ..
            })
        )),
        "expected And(x, 0xffff_ffff) to fold into ldr w, [base, w_x, uxtw]"
    );

    // 2. `ZExt(Load(I8) -> i64)` unwraps cleanly to `RegExtend::Lsl` (no `and #0xff`).
    let mut mb_ld = ModuleBuilder::new(target);
    let f_ld = mb_ld.declare_function(
        "idx_zext_load_i8",
        vec![TypeId::PTR, TypeId::PTR],
        vec![TypeId::I32],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb_ld.build_function(f_ld);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let (tbl, byte_ptr) = (fb.param(0), fb.param(1));
        let b = fb.load(byte_ptr, TypeId::I8, 1);
        let idx = fb.cast(Opcode::ZExt, b, TypeId::I64);
        let c2 = fb.const_int(TypeId::I64, 2);
        let off = fb.binop(Opcode::Shl, wz_ir::InstFlags::NONE, idx, c2);
        let ptr = fb.ptr_offset(tbl, off);
        let v = fb.load(ptr, TypeId::I32, 4);
        fb.ret(&[v]);
        fb.finish();
    }
    let lowered_ld = lower_one(&mb_ld.finish());
    assert!(
        lowered_ld.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::Real(A64Inst::LoadStore {
                op: LdStOp::LdrW,
                mode: AddrMode::Reg {
                    extend: RegExtend::Lsl,
                    shifted: true,
                    ..
                },
                ..
            })
        )),
        "expected Shl(ZExt(Load(I8)), 2) to fold into ldr w, [base, x_b, lsl #2]"
    );
    assert!(
        !lowered_ld.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::Real(A64Inst::LogicalImm {
                op: crate::enc::LogicImmOp::And,
                ..
            })
        )),
        "ZExt(Load(I8)) index must not emit a redundant and #0xff"
    );

    // 3. `ZExt(Add(i8, i8) -> i64)` must NOT skip zero-extension (keeps `and #0xff`).
    let mut mb_add = ModuleBuilder::new(target);
    let f_add = mb_add.declare_function(
        "idx_zext_add_i8",
        vec![TypeId::PTR, TypeId::I8, TypeId::I8],
        vec![TypeId::I32],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb_add.build_function(f_add);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let (tbl, a, b) = (fb.param(0), fb.param(1), fb.param(2));
        let sum = fb.binop(Opcode::Add, wz_ir::InstFlags::NONE, a, b);
        let idx = fb.cast(Opcode::ZExt, sum, TypeId::I64);
        let ptr = fb.ptr_offset(tbl, idx);
        let v = fb.load(ptr, TypeId::I32, 4);
        fb.ret(&[v]);
        fb.finish();
    }
    let lowered_add = lower_one(&mb_add.finish());
    assert!(
        lowered_add.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::Real(A64Inst::LogicalImm {
                op: crate::enc::LogicImmOp::And,
                ..
            })
        )),
        "ZExt(Add(i8, i8)) must preserve zero-extension via and #0xff"
    );
}

#[test]
fn inline_copy_dyn_sets_inline_fast_for_small_o3_non_loop() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "small_o3_copy",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        fb.memcpy(fb.param(0), fb.param(1), fb.param(2), 1, false);
        fb.ret(&[]);
        fb.finish();
    }
    let mut m = mb.finish();
    m.defined_func_mut(fid).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;
    let func_syms = vec![SymRef(0)];
    let ctx = ModuleCtx {
        func_syms: &func_syms,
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
    let l_o3 = lower_function_with_opt(&mi, &m.functions[0], OptLevel::Aggressive).expect("o3");
    assert!(
        l_o3.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::InlineCopyDyn {
                inline_fast: true,
                ..
            }
        )),
        "small non-cold -O3 memcpy should inline_fast"
    );
    let l_o2 = lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default).expect("o2");
    assert!(
        l_o2.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::InlineCopyDyn {
                inline_fast: false,
                ..
            }
        )),
        "non-loop -O2 memcpy should keep compact helper call"
    );
}

#[test]
fn inline_copy_dyn_limits_non_loop_inline_fast_and_preserves_loops() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let ctx_syms = vec![SymRef(0)];
    fn mk_ctx<'a>(func_syms: &'a [SymRef]) -> ModuleCtx<'a> {
        ModuleCtx {
            func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: false,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        }
    }

    // 1. Two non-loop dynamic memcpys in a small -O3 function must use compact helper stub.
    let mut mb2 = ModuleBuilder::new(target);
    let f2 = mb2.declare_function(
        "two_non_loop_copies",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb2.build_function(f2);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let (dst, src, n) = (fb.param(0), fb.param(1), fb.param(2));
        fb.memcpy(dst, src, n, 1, false);
        fb.memcpy(dst, src, n, 1, false);
        fb.ret(&[]);
        fb.finish();
    }
    let mut m2 = mb2.finish();
    m2.defined_func_mut(f2).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;
    let ctx = mk_ctx(&ctx_syms);
    let mi2 = ModuleInfo::new(&m2, &ctx);
    let l2 = lower_function_with_opt(&mi2, &m2.functions[0], OptLevel::Aggressive).expect("l2");
    let flags2: Vec<bool> = l2
        .vcode
        .insts
        .iter()
        .filter_map(|vi| match vi.kind {
            MKind::InlineCopyDyn { inline_fast, .. } => Some(inline_fast),
            _ => None,
        })
        .collect();
    assert_eq!(flags2, vec![false, false]);

    // 2. Single non-loop dynamic memcpy in a medium (>120 insts) -O3 function must use stub.
    let mut mb_med = ModuleBuilder::new(target);
    let f_med = mb_med.declare_function(
        "med_non_loop_copy",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb_med.build_function(f_med);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let (dst, src, mut acc) = (fb.param(0), fb.param(1), fb.param(2));
        let c1 = fb.const_int(TypeId::I64, 1);
        for _ in 0..130 {
            acc = fb.add(acc, c1);
        }
        fb.memcpy(dst, src, acc, 1, false);
        fb.ret(&[acc]);
        fb.finish();
    }
    let mut m_med = mb_med.finish();
    m_med.defined_func_mut(f_med).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;
    let mi_med = ModuleInfo::new(&m_med, &ctx);
    let l_med =
        lower_function_with_opt(&mi_med, &m_med.functions[0], OptLevel::Aggressive).expect("med");
    assert!(
        l_med.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::InlineCopyDyn {
                inline_fast: false,
                ..
            }
        )),
        "non-loop dynamic memcpy in >120 inst function must use compact stub"
    );

    // 3. Dynamic memcpy inside a loop stays inline_fast even with 2 dynamic memcpys.
    let mut mb_loop = ModuleBuilder::new(target);
    let f_loop = mb_loop.declare_function(
        "loop_copy",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb_loop.build_function(f_loop);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let exit = fb.create_block();
        let (dst, src, n) = (fb.param(0), fb.param(1), fb.param(2));
        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        fb.memcpy(dst, src, n, 1, false);
        fb.jump(hdr);
        fb.switch_to_block(hdr);
        let (phi, i) = fb.phi(TypeId::I64, &[(entry, c0)]);
        fb.memcpy(dst, src, n, 1, false);
        let ni = fb.add(i, c1);
        let cont = fb.icmp(wz_ir::ICmpPred::Ult, ni, n);
        fb.branch(cont, hdr, exit);
        fb.add_phi_incoming(phi, hdr, ni);
        fb.switch_to_block(exit);
        fb.ret(&[]);
        fb.finish();
    }
    let mut m_loop = mb_loop.finish();
    m_loop.defined_func_mut(f_loop).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;
    let mi_loop = ModuleInfo::new(&m_loop, &ctx);
    let l_loop =
        lower_function_with_opt(&mi_loop, &m_loop.functions[0], OptLevel::Default).expect("lp");
    let loop_flags: Vec<bool> = l_loop
        .vcode
        .insts
        .iter()
        .filter_map(|vi| match vi.kind {
            MKind::InlineCopyDyn { inline_fast, .. } => Some(inline_fast),
            _ => None,
        })
        .collect();
    assert_eq!(loop_flags, vec![false, true]);
}

#[test]
fn memcpy_96b_uses_neon_q_waves_and_memset_64b_zero_uses_q_pair() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "mem_q_waves",
        vec![TypeId::PTR, TypeId::PTR],
        vec![],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let (dst, src) = (fb.param(0), fb.param(1));
        let c96 = fb.const_int(TypeId::I64, 96);
        let c64 = fb.const_int(TypeId::I64, 64);
        let c0 = fb.const_int(TypeId::I8, 0);
        fb.memcpy(dst, src, c96, 1, false);
        fb.memset(dst, c0, c64, 1, false);
        fb.ret(&[]);
        fb.finish();
    }
    let mut m = mb.finish();
    m.defined_func_mut(fid).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;
    let ctx = ModuleCtx {
        func_syms: &[SymRef(0)],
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
    let compiled = crate::compile_module_with_opt(&m, &ctx, OptLevel::Aggressive)
        .expect("compile mem_q_waves");
    let ws: Vec<u32> = compiled.functions[0]
        .bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let ldp_q = ws.iter().filter(|&&w| (w & 0xFFC0_0000) == 0xAD40_0000).count();
    let stp_q = ws.iter().filter(|&&w| (w & 0xFFC0_0000) == 0xAD00_0000).count();
    assert_eq!(ldp_q, 3, "96B memcpy should emit 3 ldp q pairs: {ws:#x?}");
    assert_eq!(stp_q, 5, "96B memcpy (3) + 64B zero memset (2) should emit 5 stp q pairs: {ws:#x?}");
    let movi_zero_2d = crate::enc::encode(&A64Inst::VecMovi {
        arr: crate::enc::VArr::D2,
        rd: crate::enc::VReg::new(0),
        imm8: 0,
        shift: 0,
        invert: false,
    });
    assert!(
        ws.iter().any(|&w| (w & 0xFFFF_FFE0) == movi_zero_2d),
        "64B zero memset should emit movi.2d v, #0: {ws:#x?}"
    );
}

#[test]
fn multi_use_same_block_ptr_offset_keeps_base_materialized_for_ldp_q() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "ptr_multi_use_ldp",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::V128_I8],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let (base, idx) = (fb.param(0), fb.param(1));
        let c16 = fb.const_int(TypeId::I64, 16);
        let c32 = fb.const_int(TypeId::I64, 32);
        let c48 = fb.const_int(TypeId::I64, 48);
        let p0 = fb.ptr_offset(base, idx);
        let p1 = fb.ptr_offset(p0, c16);
        let p2 = fb.ptr_offset(p0, c32);
        let p3 = fb.ptr_offset(p0, c48);
        let v0 = fb.load(p0, TypeId::V128_I8, 1);
        let v1 = fb.load(p1, TypeId::V128_I8, 1);
        let v2 = fb.load(p2, TypeId::V128_I8, 1);
        let v3 = fb.load(p3, TypeId::V128_I8, 1);
        let s01 = fb.add(v0, v1);
        let s23 = fb.add(v2, v3);
        let s = fb.add(s01, s23);
        fb.ret(&[s]);
        fb.finish();
    }
    let m = mb.finish();
    let ctx = ModuleCtx {
        func_syms: &[SymRef(0)],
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
    let compiled = crate::compile_module_with_opt(&m, &ctx, OptLevel::Default)
        .expect("compile ptr_multi_use_ldp");
    let ws: Vec<u32> = compiled.functions[0]
        .bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let ldp_q = ws.iter().filter(|&&w| (w & 0xFFC0_0000) == 0xAD40_0000).count();
    assert_eq!(ldp_q, 2, "expected 2 paired ldp q instructions from shared base: {ws:#x?}");
}

#[test]
fn memcpy_16b_memmove_and_small_unaligned_overlap_copies() {
    let lower_ops = |len: u64, overlap: bool| -> Vec<MKind> {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = wz_ir::Module::new(target);
        let fid = m.define_function(
            "copy_test",
            wz_ir::Signature::new(
                vec![TypeId::PTR, TypeId::PTR],
                vec![],
                wz_ir::CallingConv::Aapcs64,
            ),
            Some(wz_ir::FunctionMeta::new(target.features)),
        );
        {
            let f = m.defined_func_mut(fid).unwrap();
            let b0 = f.create_block();
            let (dst, src) = (f.params[0], f.params[1]);
            let mut fb = wz_ir::FunctionBuilder::new(f);
            fb.switch_to_block(b0);
            let n = fb.const_int(TypeId::I64, u128::from(len));
            if overlap {
                fb.memmove(dst, src, n, 1, false);
            } else {
                fb.memcpy(dst, src, n, 1, false);
            }
            fb.ret(&[]);
        }
        let ctx = ModuleCtx {
            func_syms: &[SymRef(0)],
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
        let mi = crate::isel::ModuleInfo::new(&m, &ctx);
        let lowered =
            crate::isel::lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default)
                .expect("lower copy_test");
        lowered.vcode.insts.iter().map(|vi| vi.kind.clone()).collect()
    };

    // 16-byte memmove -> 1 Q load strictly before 1 Q store (no InlineCopy).
    let mv16 = lower_ops(16, true);
    assert!(
        !mv16.iter().any(|k| matches!(k, MKind::InlineCopy { .. })),
        "16B memmove must use Q load/store: {mv16:?}"
    );
    let q_ld = mv16
        .iter()
        .position(|k| matches!(k, MKind::Mem { load: true, op: MemOp::Fp(FpMemSize::Q), off: 0, .. }))
        .unwrap();
    let q_st = mv16
        .iter()
        .position(|k| matches!(k, MKind::Mem { load: false, op: MemOp::Fp(FpMemSize::Q), off: 0, .. }))
        .unwrap();
    assert!(q_ld < q_st);

    // 15-byte memcpy -> 2 X loads (0, 7) strictly before 2 X stores (0, 7).
    let cp15 = lower_ops(15, false);
    assert!(
        !cp15.iter().any(|k| matches!(k, MKind::InlineCopy { .. })),
        "15B memcpy must use overlapping X loads/stores: {cp15:?}"
    );
    let mems15: Vec<(bool, LdStOp, i64)> = cp15
        .iter()
        .filter_map(|k| match *k {
            MKind::Mem { load, op: MemOp::Int(o), off, .. } => Some((load, o, off)),
            _ => None,
        })
        .collect();
    assert_eq!(
        mems15,
        vec![
            (true, LdStOp::LdrX, 0),
            (true, LdStOp::LdrX, 7),
            (false, LdStOp::StrX, 0),
            (false, LdStOp::StrX, 7),
        ]
    );

    // 7-byte memcpy -> 2 W loads (0, 3) strictly before 2 W stores (0, 3).
    let cp7 = lower_ops(7, false);
    let mems7: Vec<(bool, LdStOp, i64)> = cp7
        .iter()
        .filter_map(|k| match *k {
            MKind::Mem { load, op: MemOp::Int(o), off, .. } => Some((load, o, off)),
            _ => None,
        })
        .collect();
    assert_eq!(
        mems7,
        vec![
            (true, LdStOp::LdrW, 0),
            (true, LdStOp::LdrW, 3),
            (false, LdStOp::StrW, 0),
            (false, LdStOp::StrW, 3),
        ]
    );

    // Unaligned 32-byte memcpy -> 2 Q loads strictly before 2 Q stores.
    let cp32 = lower_ops(32, false);
    let mems32: Vec<(bool, i64)> = cp32
        .iter()
        .filter_map(|k| match *k {
            MKind::Mem { load, op: MemOp::Fp(FpMemSize::Q), off, .. } => Some((load, off)),
            _ => None,
        })
        .collect();
    assert_eq!(mems32, vec![(true, 0), (true, 16), (false, 0), (false, 16)]);
}

#[test]
fn neon_ldp_stp_q_for_32b_memmove_and_32b_48b_zero_memset() {
    let compile_fn = |opt: OptLevel, build: &dyn Fn(&mut wz_ir::FunctionBuilder<'_>, wz_ir::ValueId, wz_ir::ValueId)| -> Vec<u32> {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = wz_ir::Module::new(target);
        let fid = m.define_function(
            "mem_q_32",
            wz_ir::Signature::new(
                vec![TypeId::PTR, TypeId::PTR],
                vec![],
                wz_ir::CallingConv::Aapcs64,
            ),
            Some(wz_ir::FunctionMeta::new(target.features)),
        );
        {
            let f = m.defined_func_mut(fid).unwrap();
            let b0 = f.create_block();
            let (dst, src) = (f.params[0], f.params[1]);
            let mut fb = wz_ir::FunctionBuilder::new(f);
            fb.switch_to_block(b0);
            build(&mut fb, dst, src);
            fb.ret(&[]);
        }
        let ctx = ModuleCtx {
            func_syms: &[SymRef(0)],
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
        let compiled = crate::compile_module_with_opt(&m, &ctx, opt).expect("compile mem_q_32");
        compiled.functions[0]
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    };

    let movi_zero_2d = crate::enc::encode(&A64Inst::VecMovi {
        arr: crate::enc::VArr::D2,
        rd: crate::enc::VReg::new(0),
        imm8: 0,
        shift: 0,
        invert: false,
    });

    // 1. 32B `memmove` at `-Os` emits 1 `ldp q` strictly before 1 `stp q` (no call).
    let mv32_ws = compile_fn(OptLevel::Size, &|fb, dst, src| {
        let n = fb.const_int(TypeId::I64, 32);
        fb.memmove(dst, src, n, 1, false);
    });
    let ldp_pos = mv32_ws
        .iter()
        .position(|&w| (w & 0xFFC0_0000) == 0xAD40_0000)
        .expect("32B memmove must emit ldp q");
    let stp_pos = mv32_ws
        .iter()
        .position(|&w| (w & 0xFFC0_0000) == 0xAD00_0000)
        .expect("32B memmove must emit stp q");
    assert!(ldp_pos < stp_pos, "32B memmove must load before store: {mv32_ws:#x?}");

    // 2. 32B `memset(0)` emits `movi.2d v, #0; stp q, q, [dst, #0]`.
    let ms32_ws = compile_fn(OptLevel::Default, &|fb, dst, _src| {
        let z = fb.const_int(TypeId::I8, 0);
        let n = fb.const_int(TypeId::I64, 32);
        fb.memset(dst, z, n, 1, false);
    });
    assert!(
        ms32_ws.iter().any(|&w| (w & 0xFFFF_FFE0) == movi_zero_2d),
        "32B memset(0) must emit movi.2d v, #0: {ms32_ws:#x?}"
    );
    assert_eq!(
        ms32_ws.iter().filter(|&&w| (w & 0xFFC0_0000) == 0xAD00_0000).count(),
        1,
        "32B memset(0) must emit 1 stp q: {ms32_ws:#x?}"
    );

    // 3. 48B `memset(0)` emits `movi.2d v, #0; stp q, q, [dst, #0]; str q, [dst, #32]`.
    let ms48_ws = compile_fn(OptLevel::Default, &|fb, dst, _src| {
        let z = fb.const_int(TypeId::I8, 0);
        let n = fb.const_int(TypeId::I64, 48);
        fb.memset(dst, z, n, 1, false);
    });
    assert_eq!(
        ms48_ws.iter().filter(|&&w| (w & 0xFFC0_0000) == 0xAD00_0000).count(),
        1,
        "48B memset(0) must emit 1 stp q: {ms48_ws:#x?}"
    );
    assert_eq!(
        ms48_ws.iter().filter(|&&w| (w & 0xFFC0_0000) == 0x3D80_0000).count(),
        1,
        "48B memset(0) must emit 1 str q tail: {ms48_ws:#x?}"
    );
}

#[test]
fn const_rodata_small_memcpy_and_extern_call_inline_true_false_and_byval_ldp_q() {
    use wz_ir::DataSection;

    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = wz_ir::Module::new(target);
    let d_true = m.add_data_object("s_true", 1, DataSection::Rodata, b"true".to_vec());
    let d_false = m.add_data_object("s_false", 1, DataSection::Rodata, b"false".to_vec());
    let memcpy_ext = m.declare_extern_func(
        "memcpy",
        wz_ir::Signature::new(
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::PTR],
            wz_target::CallingConv::C,
        ),
    );
    let fid_true = m.define_function(
        "copy_true",
        wz_ir::Signature::new(vec![TypeId::PTR], vec![TypeId::PTR], wz_target::CallingConv::C),
        None,
    );
    {
        let f = m.defined_func_mut(fid_true).unwrap();
        let mut fb = wz_ir::FunctionBuilder::new(f);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let dst = fb.param(0);
        let src = fb.addr_of_data(d_true);
        let len = fb.const_int(TypeId::I64, 4);
        let r = fb.call(memcpy_ext, &[dst, src, len], TypeId::PTR, None, None).unwrap();
        fb.ret(&[r]);
    }
    let fid_false = m.define_function(
        "copy_false",
        wz_ir::Signature::new(vec![TypeId::PTR], vec![], wz_target::CallingConv::C),
        None,
    );
    {
        let f = m.defined_func_mut(fid_false).unwrap();
        let mut fb = wz_ir::FunctionBuilder::new(f);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let dst = fb.param(0);
        let src = fb.addr_of_data(d_false);
        let len = fb.const_int(TypeId::I64, 5);
        fb.memcpy(dst, src, len, 1, false);
        fb.ret(&[]);
    }
    for f in &mut m.functions {
        f.meta.opt_level = wz_ir::OptLevel::Default;
    }
    let func_syms: Vec<SymRef> = (0..m.func_index.len() as u32).map(SymRef).collect();
    let data_syms: Vec<SymRef> = (0..m.data_objects.len())
        .map(|i| SymRef((func_syms.len() + i) as u32))
        .collect();
    let ctx = crate::ModuleCtx {
        func_syms: &func_syms,
        data_syms: &data_syms,
        extern_data: &[false, false],
        first_free_sym: (func_syms.len() + data_syms.len()) as u32,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let compiled = crate::compile_module_with_opt(&m, &ctx, OptLevel::Default).unwrap();
    for (fid, want_strb) in [(fid_true, false), (fid_false, true)] {
        let cf = compiled.functions.iter().find(|c| c.func == fid).unwrap();
        assert!(
            !cf.relocs.iter().any(|r| r.kind == wz_obj::RelocKind::Arm64Call26),
            "const small memcpy must not call _memcpy: {:?}",
            cf.relocs
        );
        assert!(
            !cf.relocs.iter().any(|r| matches!(r.kind, wz_obj::RelocKind::Arm64Page21)),
            "immutable rodata copy must materialize immediate store without adrp: {:?}",
            cf.relocs
        );
        let ws: Vec<u32> = cf.bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        assert!(
            ws.iter().any(|&w| (w & 0xFFC0_0000) == 0xB900_0000),
            "expected str w for 4/5B copy: {ws:#x?}"
        );
        assert_eq!(
            ws.iter().any(|&w| (w & 0xFFC0_0000) == 0x3900_0000),
            want_strb,
            "unexpected strb presence for copy: {ws:#x?}"
        );
    }
}

#[test]
fn b1a_gates_cold_funcs_and_non_loop_slot_or_loop_bearing_dyn_memcpy_and_memmove() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let func_syms = vec![SymRef(0)];
    let mk_ctx = || ModuleCtx {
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

    // 1. Cold function (`f.meta.cold = true`) suppresses InlineCopySmall, InlineCopyDyn,
    //    and InlineFillDyn even inside a loop at -O3.
    let mut mb_cold = ModuleBuilder::new(target);
    let f_cold = mb_cold.declare_function(
        "cold_fn_mem_ops",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb_cold.build_function(f_cold);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let exit = fb.create_block();
        let (dst, src, n) = (fb.param(0), fb.param(1), fb.param(2));
        fb.switch_to_block(entry);
        let slot = fb.create_slot(32, 8);
        let slot_ptr = fb.addr_of_slot(slot);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let zero8 = fb.const_int(TypeId::I8, 0);
        fb.memcpy(dst, slot_ptr, n, 1, false);
        fb.memset(dst, zero8, n, 1, false);
        fb.jump(hdr);
        fb.switch_to_block(hdr);
        let (phi, i) = fb.phi(TypeId::I64, &[(entry, c0)]);
        fb.memcpy(dst, src, n, 1, false);
        fb.memmove(dst, src, n, 1, false);
        fb.memset(dst, zero8, n, 1, false);
        let ni = fb.add(i, c1);
        let cont = fb.icmp(wz_ir::ICmpPred::Ult, ni, n);
        fb.branch(cont, hdr, exit);
        fb.add_phi_incoming(phi, hdr, ni);
        fb.switch_to_block(exit);
        fb.ret(&[]);
        fb.finish();
    }
    let mut m_cold = mb_cold.finish();
    {
        let f = m_cold.defined_func_mut(f_cold).unwrap();
        f.meta.opt_level = wz_ir::OptLevel::Aggressive;
        f.meta.cold = true;
    }
    let ctx = mk_ctx();
    let mi_cold = ModuleInfo::new(&m_cold, &ctx);
    let l_cold = lower_function_with_opt(&mi_cold, &m_cold.functions[0], OptLevel::Aggressive)
        .expect("lower cold fn");
    assert!(
        !l_cold.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::InlineCopySmall { .. }
                | MKind::InlineCopyDyn { .. }
                | MKind::InlineFillDyn { .. }
        )),
        "f.meta.cold must emit plain helper calls, never InlineCopySmall/InlineCopyDyn/InlineFillDyn"
    );

    // 2. Non-loop `src_is_slot` > 64B in a >120-inst -O3 function uses compact stub (`inline_fast: false`),
    //    while a <=64B slot still lowers to leaf `InlineCopySmall`.
    let mut mb_slot = ModuleBuilder::new(target);
    let f_slot = mb_slot.declare_function(
        "non_loop_big_slot",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb_slot.build_function(f_slot);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let (dst, mut acc) = (fb.param(0), fb.param(1));
        let big_slot = fb.create_slot(128, 8);
        let big_ptr = fb.addr_of_slot(big_slot);
        let small_slot = fb.create_slot(32, 8);
        let small_ptr = fb.addr_of_slot(small_slot);
        let c1 = fb.const_int(TypeId::I64, 1);
        for _ in 0..130 {
            acc = fb.add(acc, c1);
        }
        fb.memcpy(dst, big_ptr, acc, 1, false);
        fb.memcpy(dst, small_ptr, acc, 1, false);
        fb.ret(&[acc]);
        fb.finish();
    }
    let mut m_slot = mb_slot.finish();
    m_slot.defined_func_mut(f_slot).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;
    let mi_slot = ModuleInfo::new(&m_slot, &ctx);
    let l_slot = lower_function_with_opt(&mi_slot, &m_slot.functions[0], OptLevel::Aggressive)
        .expect("lower slot");
    let slot_dyn_flags: Vec<bool> = l_slot
        .vcode
        .insts
        .iter()
        .filter_map(|vi| match vi.kind {
            MKind::InlineCopyDyn { inline_fast, .. } => Some(inline_fast),
            _ => None,
        })
        .collect();
    assert_eq!(
        slot_dyn_flags,
        vec![false],
        "non-loop >64B stack-slot copy in >120-inst -O3 fn must use compact stub (inline_fast=false)"
    );
    assert!(
        l_slot
            .vcode
            .insts
            .iter()
            .any(|vi| matches!(vi.kind, MKind::InlineCopySmall { max_len: 32 })),
        "<=64B stack-slot copy must keep leaf InlineCopySmall"
    );

    // 3. Non-loop dynamic memcpy at -O3 in a function with a loop elsewhere (`dyn_memcpy_count <= 8`)
    //    must use compact stub (`inline_fast: false`), while the loop memcpy stays `inline_fast: true`.
    let mut mb_lp = ModuleBuilder::new(target);
    let f_lp = mb_lp.declare_function(
        "o3_loop_plus_non_loop_copy",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb_lp.build_function(f_lp);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let exit = fb.create_block();
        let (dst, src, n) = (fb.param(0), fb.param(1), fb.param(2));
        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        fb.memcpy(dst, src, n, 1, false);
        fb.jump(hdr);
        fb.switch_to_block(hdr);
        let (phi, i) = fb.phi(TypeId::I64, &[(entry, c0)]);
        fb.memcpy(dst, src, n, 1, false);
        let ni = fb.add(i, c1);
        let cont = fb.icmp(wz_ir::ICmpPred::Ult, ni, n);
        fb.branch(cont, hdr, exit);
        fb.add_phi_incoming(phi, hdr, ni);
        fb.switch_to_block(exit);
        fb.memcpy(dst, src, n, 1, false);
        fb.ret(&[]);
        fb.finish();
    }
    let mut m_lp = mb_lp.finish();
    m_lp.defined_func_mut(f_lp).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;
    let mi_lp = ModuleInfo::new(&m_lp, &ctx);
    let l_lp = lower_function_with_opt(&mi_lp, &m_lp.functions[0], OptLevel::Aggressive)
        .expect("lower loop+non-loop");
    let lp_flags: Vec<bool> = l_lp
        .vcode
        .insts
        .iter()
        .filter_map(|vi| match vi.kind {
            MKind::InlineCopyDyn { inline_fast, .. } => Some(inline_fast),
            _ => None,
        })
        .collect();
    assert_eq!(
        lp_flags,
        vec![false, true, false],
        "only the loop dynamic memcpy may set inline_fast=true; pre/post-loop copies must use stub"
    );

    // 4. Large non-loop dynamic memmove at -O3 emits plain `bl memmove` (never `__wz_copy_dyn_32`),
    //    while loop dynamic memmove in a large function keeps `InlineCopyDyn { inline_fast: true }`.
    let mut mb_mv = ModuleBuilder::new(target);
    let f_mv = mb_mv.declare_function(
        "large_memmove_loop_vs_non_loop",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb_mv.build_function(f_mv);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let exit = fb.create_block();
        let (dst, src, mut acc) = (fb.param(0), fb.param(1), fb.param(2));
        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        for _ in 0..130 {
            acc = fb.add(acc, c1);
        }
        fb.memmove(dst, src, acc, 1, false);
        fb.jump(hdr);
        fb.switch_to_block(hdr);
        let (phi, i) = fb.phi(TypeId::I64, &[(entry, c0)]);
        fb.memmove(dst, src, acc, 1, false);
        let ni = fb.add(i, c1);
        let cont = fb.icmp(wz_ir::ICmpPred::Ult, ni, acc);
        fb.branch(cont, hdr, exit);
        fb.add_phi_incoming(phi, hdr, ni);
        fb.switch_to_block(exit);
        fb.ret(&[acc]);
        fb.finish();
    }
    let mut m_mv = mb_mv.finish();
    m_mv.defined_func_mut(f_mv).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;
    let mi_mv = ModuleInfo::new(&m_mv, &ctx);
    let l_mv = lower_function_with_opt(&mi_mv, &m_mv.functions[0], OptLevel::Aggressive)
        .expect("lower large memmove");
    let mv_flags: Vec<bool> = l_mv
        .vcode
        .insts
        .iter()
        .filter_map(|vi| match vi.kind {
            MKind::InlineCopyDyn { inline_fast, .. } => Some(inline_fast),
            _ => None,
        })
        .collect();
    assert_eq!(
        mv_flags,
        vec![true],
        "only loop memmove in >120-inst fn may emit InlineCopyDyn and it MUST have inline_fast=true"
    );
}

#[test]
fn scalable_slot_does_not_bound_dynamic_memcpy() {
    use wz_target::{Arm64Features, CpuFeatures};

    let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap());
    let fid = mb.declare_function(
        "copy_scalable",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::I1],
        vec![],
        CallingConv::Aapcs64,
    );
    let mut fb = mb.build_function(fid);
    let bb = fb.create_block();
    fb.switch_to_block(bb);
    let slot = fb.create_scalable_slot(16, 16);
    let src = fb.addr_of_slot(slot);
    let dst = fb.param(0);
    let other = fb.param(1);
    let len = fb.param(2);
    let cond = fb.param(3);
    fb.memcpy(dst, src, len, 1, false);
    let four = fb.const_int(TypeId::I64, 4);
    let eight = fb.const_int(TypeId::I64, 8);
    let bounded = fb.select(cond, four, eight);
    fb.memcpy(other, src, bounded, 1, false);
    fb.ret(&[]);
    fb.finish();

    let mut m = mb.finish();
    m.functions[0].meta.opt_level = wz_ir::OptLevel::Aggressive;
    m.functions[0].meta.target_features = CpuFeatures::AArch64(Arm64Features {
        sve: true,
        ..Arm64Features::baseline()
    });
    let (lowered, _, _) = crate::isel::tests::compile_and_lower_with_opt(&m, OptLevel::Aggressive);
    let insts = &lowered.vcode.insts;
    assert!(insts.iter().any(|vi| matches!(vi.kind, MKind::InlineCopyDyn { .. })));
    assert!(insts.iter().any(|vi| matches!(vi.kind, MKind::InlineCopySmall { max_len: 8 })));
}

#[test]
fn subword_phi_masks_only_for_wide_uses() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for (ty, align) in [(TypeId::I8, 1), (TypeId::I16, 2)] {
        for (atomic, wide) in [(false, false), (true, false), (true, true)] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "decrement", vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::Rust,
            );
            let mut fb = mb.build_function(fid);
            let [entry, dec, join] = std::array::from_fn(|_| fb.create_block());
            fb.switch_to_block(entry);
            let (p, flag) = (fb.param(0), fb.param(1));
            let x = fb.load(p, ty, align);
            let zero = fb.const_int(TypeId::I64, 0);
            let cond = fb.icmp(wz_ir::ICmpPred::Ne, flag, zero);
            fb.branch(cond, dec, join);
            fb.switch_to_block(dec);
            let one = fb.const_int(ty, 1);
            let y = fb.binop(Opcode::Sub, wz_ir::InstFlags::NONE, x, one);
            fb.jump(join);
            fb.switch_to_block(join);
            let (_, z) = fb.phi(ty, &[(entry, x), (dec, y)]);
            if atomic {
                fb.atomic_store(p, z, align, AtomicOrder::Relaxed);
            } else {
                fb.store(p, z, align);
            }
            let result = if wide { fb.cast(Opcode::ZExt, z, TypeId::I64) } else { zero };
            fb.ret(&[result]);
            fb.finish();
            let m = mb.finish();
            wz_ir::verify_module(&m).unwrap();
            let ctx = ModuleCtx {
                func_syms: &[SymRef(0)], data_syms: &[], extern_data: &[], first_free_sym: 1,
                pic: true, emit_debug: false, verify_regalloc: true, force_dwarf_unwind: false,
                patchable_min_prefix: 0, outline_size_opt: false,
            };
            let mi = ModuleInfo::new(&m, &ctx);
            let l = lower_function_with_opt(&mi, &m.functions[0], OptLevel::Aggressive).unwrap();
            assert_eq!(l.vcode.insts.iter().any(|i| matches!(i.kind,
                MKind::Real(A64Inst::LogicalImm { op: crate::enc::LogicImmOp::And, .. })
            )), wide);
        }
    }
}

#[test]
fn non_loop_192b_zero_memset_uses_inline_fill_and_lse_zero_uses_zr() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let ctx = ModuleCtx {
        func_syms: &[SymRef(0)],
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

    // 1. Non-loop 192B constant-zero memset at -O3 emits InlineFill (NEON stp q, q), not InlineFillDyn.
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "zero_192",
        vec![TypeId::PTR],
        vec![],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb.build_function(fid);
        let b0 = fb.create_block();
        let dst = fb.param(0);
        fb.switch_to_block(b0);
        let z = fb.const_int(TypeId::I8, 0);
        let n = fb.const_int(TypeId::I64, 192);
        fb.memset(dst, z, n, 8, false);
        fb.ret(&[]);
        fb.finish();
    }
    let mut m = mb.finish();
    m.defined_func_mut(fid).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;
    let mi = ModuleInfo::new(&m, &ctx);
    let lowered = lower_function_with_opt(&mi, &m.functions[0], OptLevel::Aggressive)
        .expect("lower 192B zero memset");
    assert!(
        lowered.vcode.insts.iter().any(|vi| matches!(vi.kind, MKind::InlineFill { len: 192, byte: Some(0) })),
        "192B non-loop zero memset at -O3 must lower to straight-line InlineFill"
    );

    // 2. LSE `swpal` / `casal` with constant 0 encodes WZR/XZR directly without `mov #0`.
    let mut mb2 = ModuleBuilder::new(target);
    let fid2 = mb2.declare_function(
        "lse_zero_atomics",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Aapcs64,
    );
    {
        let mut fb = mb2.build_function(fid2);
        let b0 = fb.create_block();
        let (p, exp) = (fb.param(0), fb.param(1));
        fb.switch_to_block(b0);
        let z = fb.const_int(TypeId::I64, 0);
        fb.atomic_store(p, z, 8, wz_ir::AtomicOrder::Relaxed);
        fb.atomic_store(p, z, 8, wz_ir::AtomicOrder::Release);
        fb.atomic_store(p, exp, 8, wz_ir::AtomicOrder::SeqCst);
        let old1 = fb.atomic_rmw(wz_ir::AtomicRmwOp::Xchg, p, z, 8, wz_ir::AtomicOrder::AcqRel);
        let cas = fb.atomic_cmpxchg(p, exp, z, 8, wz_ir::AtomicOrder::AcqRel, wz_ir::AtomicOrder::Acquire, false);
        let old2 = fb.extract_result(cas, 0);
        let sum = fb.add(old1, old2);
        fb.ret(&[sum]);
        fb.finish();
    }
    let mut m2 = mb2.finish();
    m2.defined_func_mut(fid2).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;
    let mi = ModuleInfo::new(&m2, &ctx);
    let l = lower_function_with_opt(&mi, &m2.functions[0], OptLevel::Aggressive).unwrap();
    assert!(!l.vcode.insts.iter().any(|i| matches!(i.kind,
        MKind::Real(A64Inst::AddSubShifted { op: AddSubOp::Subs, .. }
            | A64Inst::AddSubImm { op: AddSubOp::Subs, .. })
    )), "extracting only the old CAS value needs no success comparison");
    let compiled = crate::compile_module_with_opt(&m2, &ctx, OptLevel::Aggressive)
        .expect("compile lse zero atomics");
    let words: Vec<u32> = compiled.functions[0]
        .bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    assert!(words.iter().any(|&w| w & 0xFFFF_FC1F == 0xF900_001F), "str xzr: {words:#x?}");
    assert!(words.iter().any(|&w| w & 0xFFFF_FC1F == 0xC89F_FC1F), "stlr xzr: {words:#x?}");
    assert!(words.iter().any(|&w| w & 0xFFFF_FC00 == 0xC89F_FC00 && w & 31 != 31),
        "nonconstant seq-cst store requires a register: {words:#x?}");
    // SWPAL XZR, Xt, [Xn]: bits [20:16] == 31 (XZR).
    assert!(
        words.iter().any(|&w| (w & 0xFFE0_FC00) == 0xF8E0_8000 && ((w >> 16) & 0x1f) == 31),
        "swpal with const 0 must encode rs=XZR: {words:#x?}"
    );
    // CASAL Xs, XZR, [Xn]: bits [4:0] == 31 (XZR).
    assert!(
        words.iter().any(|&w| (w & 0xFFE0_FC00) == 0xC8E0_FC00 && (w & 0x1f) == 31),
        "casal with const 0 must encode rt=XZR: {words:#x?}"
    );
}

#[test]
fn cas_success_compares_encodable_expected_values_as_immediates() {
    for (ty, expected, encoding) in [
        (TypeId::I64, 204, Some((Size::X, 204, false))),
        (TypeId::I32, 4096, Some((Size::W, 1, true))),
        (TypeId::I64, 4097, None),
    ] {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let id = mb.declare_function("cas", vec![TypeId::PTR], vec![TypeId::I1], CallingConv::Aapcs64);
        let mut fb = mb.build_function(id);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let ptr = fb.param(0);
        let exp = fb.const_int(ty, expected);
        let desired = fb.const_int(ty, 0);
        let pair = fb.atomic_cmpxchg(
            ptr, exp, desired, 8, wz_ir::AtomicOrder::AcqRel, wz_ir::AtomicOrder::Acquire, false,
        );
        let ok = fb.extract_result(pair, 1);
        fb.ret(&[ok]);
        fb.finish();
        let m = mb.finish();
        let func_syms: Vec<SymRef> = (0..m.func_index.len()).map(|i| SymRef(i as u32)).collect();
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: func_syms.len() as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: false,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(&m, &ctx);
        let l = lower_function_with_opt(&mi, &m.functions[0], OptLevel::Aggressive).unwrap();
        let cmp = l.vcode.insts.iter().find_map(|i| match i.kind {
            MKind::Real(A64Inst::AddSubImm { op: AddSubOp::Subs, size, imm12, lsl12, .. }) =>
                Some((size, imm12, lsl12)),
            _ => None,
        });
        assert_eq!(cmp, encoding);
        if encoding.is_none() {
            assert!(l.vcode.insts.iter().any(|i| matches!(i.kind,
                MKind::Real(A64Inst::AddSubShifted { op: AddSubOp::Subs, .. }))));
        }
    }
}
