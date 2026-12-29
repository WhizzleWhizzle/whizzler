//! Common `llvm.*` intrinsic lowering and fail-closed diagnostics shared
//! between `intrinsics::codegen_llvm_intrinsic_call` and
//! `builder::try_lower_llvm_link_name_call`.

use rustc_abi::{Align, Size};
use rustc_codegen_ssa::mir::operand::{OperandRef, OperandValue};
use rustc_codegen_ssa::mir::place::PlaceRef;
#[cfg(wz_rustc_1_101_plus)]
use rustc_codegen_ssa::mir::place::PlaceValue;
use rustc_codegen_ssa::traits::{
    ArgAbiBuilderMethods, BaseTypeCodegenMethods, BuilderMethods, ConstCodegenMethods,
    LayoutTypeCodegenMethods,
};
use rustc_middle::ty::layout::{HasTyCtxt, HasTypingEnv};
use rustc_middle::ty::{self, Instance, Ty};
use rustc_target::callconv::{FnAbi, PassMode};

use wz_ir::{
    AsmData, AsmOperandKind, AsmOptions, AtomicOrder, ICmpPred, InstFlags, LaneType, Opcode,
    TrapCode, TypeId, ValueFlags, ValueId, VecWidth,
};

use crate::builder::WzBuilder;
use crate::intrinsics::{
    emit_copysign, emit_fp_bin_math, emit_fp_fma_math, emit_fp_libm_unary, emit_fp_pow,
    emit_fp_powi, emit_fp_unary_math, emit_ieee_min_max, fp_bitcast_int_ty,
};
use crate::repr::{WzBasicBlock, WzType, WzValue};
use crate::rustc_compat::layout_align;
use crate::simd::{emit_scalar_saturating, try_lower_vendor_simd_intrinsic};

/// Marker embedded in fatal diagnostics when the user explicitly opts into
/// crate-level LLVM fallback for unsupported `llvm.*` intrinsics via
/// `WHIZZLER_FALLBACK=llvm` (or `1`). Matched by
/// `whizzler-cargo-driver::rustcwrap::veto::backend_failure`.
pub const UNSUPPORTED_LLVM_INTRINSIC_FALLBACK_MARKER: &str =
    "[wz-fallback:unsupported-intrinsic]";

/// Pure predicate deciding whether unsupported `llvm.*` intrinsics emit the
/// opt-in crate-level LLVM fallback marker.
///
/// `WHIZZLER_STRICT` follows the conductor boolean rule: truthy when set and
/// neither `""` nor `"0"`. Strict mode always forbids fallback. Otherwise,
/// fallback is enabled only when `WHIZZLER_FALLBACK` (trimmed, case-insensitive)
/// is `"llvm"` or `"1"`.
pub(crate) fn llvm_intrinsic_fallback_enabled_from(
    fallback: Option<&str>,
    strict: Option<&str>,
) -> bool {
    let strict_on = strict.is_some_and(|v| !v.is_empty() && v != "0");
    if strict_on {
        return false;
    }
    fallback.is_some_and(|v| {
        let trimmed = v.trim();
        trimmed.eq_ignore_ascii_case("llvm") || trimmed == "1"
    })
}

fn llvm_intrinsic_fallback_enabled() -> bool {
    let fallback = std::env::var("WHIZZLER_FALLBACK").ok();
    let strict = std::env::var("WHIZZLER_STRICT").ok();
    llvm_intrinsic_fallback_enabled_from(fallback.as_deref(), strict.as_deref())
}

/// Fails closed when an `llvm.*` intrinsic has no lowering in `wz-mir` instead
/// of emitting an external C call to a literal `llvm.*` symbol that would fail
/// at link time.
pub(crate) fn fail_unsupported_llvm_intrinsic(bx: &WzBuilder<'_, '_>, sym_name: &str) -> ! {
    let tcx = bx.tcx();
    let target_arch = tcx.sess.target.arch.desc();
    if llvm_intrinsic_fallback_enabled() {
        tcx.dcx().span_fatal(
            bx.cur_span,
            format!(
                "wz-mir: unsupported LLVM intrinsic `{sym_name}` for target `{target_arch}` {UNSUPPORTED_LLVM_INTRINSIC_FALLBACK_MARKER}"
            ),
        )
    } else {
        tcx.dcx().span_fatal(
            bx.cur_span,
            format!(
                "wz-mir: unsupported LLVM intrinsic `{sym_name}` for target `{target_arch}` (set WHIZZLER_FALLBACK=llvm to retry this crate with LLVM)"
            ),
        )
    }
}

/// Result of lowering a common `llvm.*` intrinsic shared by
/// `codegen_llvm_intrinsic_call` and `builder::try_lower_llvm_link_name_call`.
pub(crate) enum CommonLlvmResult {
    /// Lowered to a non-diverging value (or `WzValue::Zst` for void intrinsics).
    Value(WzValue),
    /// Lowered to a diverging trap (`llvm.trap`, `llvm.ubsantrap`); block is terminated.
    Diverged,
}

#[inline]
pub(crate) fn matches_llvm_name(sym: &str, base: &str) -> bool {
    sym == base
        || sym
            .strip_prefix(base)
            .is_some_and(|rest| rest.starts_with('.'))
}

fn emit_x86_rdtsc(bx: &mut WzBuilder<'_, '_>) -> Option<WzValue> {
    let pair_ty = TypeId::pair(TypeId::I32, TypeId::I32)?;
    let pair = bx.emit_inline_asm(
        pair_ty,
        AsmData {
            template: "rdtsc".to_owned(),
            operands: vec![
                AsmOperandKind::Out {
                    constraint: "eax".to_owned(),
                    ty: TypeId::I32,
                },
                AsmOperandKind::Out {
                    constraint: "edx".to_owned(),
                    ty: TypeId::I32,
                },
            ],
            clobbers: Vec::new(),
            options: AsmOptions {
                nomem: true,
                nostack: true,
                preserves_flags: true,
                ..AsmOptions::default()
            },
        },
    )?;
    let lo32 = bx.emit_inst(
        Opcode::ExtractResult,
        TypeId::I32,
        &[pair.raw()],
        0,
        InstFlags::NONE,
    );
    let hi32 = bx.emit_inst(
        Opcode::ExtractResult,
        TypeId::I32,
        &[pair.raw()],
        1,
        InstFlags::NONE,
    );
    let lo64 = bx.emit_inst(Opcode::ZExt, TypeId::I64, &[lo32.raw()], 0, InstFlags::NONE);
    let hi64 = bx.emit_inst(Opcode::ZExt, TypeId::I64, &[hi32.raw()], 0, InstFlags::NONE);
    let sh32 = bx.hoist_const_int(TypeId::I64, 32);
    let hi_sh = bx.emit_inst(
        Opcode::Shl,
        TypeId::I64,
        &[hi64.raw(), sh32.raw()],
        0,
        InstFlags::NONE,
    );
    let combined = bx.emit_inst(
        Opcode::Or,
        TypeId::I64,
        &[lo64.raw(), hi_sh.raw()],
        0,
        InstFlags::NONE,
    );
    Some(bx.ssa(combined, TypeId::I64))
}

fn scalarize_vec_unary(
    bx: &mut WzBuilder<'_, '_>,
    vty: TypeId,
    elem_ty: TypeId,
    lanes: usize,
    vec_val: ValueId,
    op: Opcode,
) -> ValueId {
    let mut out = bx.hoist_const_vec_zero(vty);
    for i in 0..lanes {
        let lane = bx.emit_inst(
            Opcode::VecExtractLane,
            elem_ty,
            &[vec_val.raw()],
            i as u16,
            InstFlags::NONE,
        );
        let res = bx.emit_inst(op, elem_ty, &[lane.raw()], 0, InstFlags::NONE);
        out = bx.emit_inst(
            Opcode::VecInsertLane,
            vty,
            &[out.raw(), res.raw()],
            i as u16,
            InstFlags::NONE,
        );
    }
    out
}

/// Extracts a compile-time constant integer from an SSA value, guarding against
/// function parameters (`IS_PARAM`) and reading `aux_consts[inst.ops_start]`.
pub(crate) fn const_int_val(f: &wz_ir::Function, val: ValueId) -> Option<i64> {
    let meta = f.value_meta(val)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = f.insts.get(meta.def as usize)?;
    match inst.op {
        Opcode::ConstZero => Some(0),
        Opcode::ConstInt => match f.aux_consts.get(inst.ops_start as usize)? {
            wz_ir::ConstData::Int(v) => Some(*v as i64),
            _ => None,
        },
        _ => crate::simd::eval_ssa_const_u128(f, val, 8).map(|v| v as i64),
    }
}

/// Decodes the `Opcode::Prefetch` `aux` bitfield (`rw | (locality << 1)`) from
/// the SSA arguments of `llvm.prefetch*` or `llvm.x86.sse.prefetch`.
fn decode_prefetch_aux(f: &wz_ir::Function, sym_name: &str, ir_args: &[ValueId]) -> u16 {
    let (rw, locality) = if matches_llvm_name(sym_name, "llvm.x86.sse.prefetch")
        && ir_args.len() == 2
    {
        // 2-arg form `(ptr, sel)` where `_MM_HINT_NTA=0, _MM_HINT_T2=1, _MM_HINT_T1=2, _MM_HINT_T0=3`.
        let loc = const_int_val(f, ir_args[1]).unwrap_or(3).clamp(0, 3) as u16;
        (0u16, loc)
    } else {
        // Standard 4-arg LLVM form `(ptr, rw, locality, cache_type)`.
        let rw = ir_args
            .get(1)
            .and_then(|&v| const_int_val(f, v))
            .map_or(0u16, |v| u16::from(v != 0));
        let loc = ir_args
            .get(2)
            .and_then(|&v| const_int_val(f, v))
            .unwrap_or(3)
            .clamp(0, 3) as u16;
        (rw, loc)
    };
    rw | (locality << 1)
}

/// Lowers common `llvm.*` intrinsics shared between `codegen_llvm_intrinsic_call`
/// and `try_lower_llvm_link_name_call` (e.g. `extern "C" { #[link_name = "llvm.*"] }`).
pub(crate) fn try_lower_common_llvm_intrinsic(
    bx: &mut WzBuilder<'_, '_>,
    sym_name: &str,
    ir_args: &[ValueId],
    ret_ty: Option<TypeId>,
) -> Option<CommonLlvmResult> {
    let emit_bare_asm = |bx: &mut WzBuilder<'_, '_>, template: &str, nomem: bool| {
        let _ = bx.emit_inline_asm(
            TypeId::VOID,
            AsmData {
                template: template.to_owned(),
                operands: Vec::new(),
                clobbers: Vec::new(),
                options: AsmOptions {
                    nomem,
                    nostack: true,
                    preserves_flags: true,
                    ..AsmOptions::default()
                },
            },
        );
    };

    // ---- Traps ----
    // `Opcode::Trap` is already a block terminator in `wz-ir`.
    if sym_name == "llvm.trap" || sym_name == "llvm.ubsantrap" {
        bx.emit_void(Opcode::Trap, InstFlags::NONE, &[], TrapCode::Abort as u16);
        return Some(CommonLlvmResult::Diverged);
    }
    // `llvm.debugtrap` is non-terminating (a debugger may resume past it), so emit
    // target breakpoint inline asm rather than a terminating `Opcode::Trap`.
    if sym_name == "llvm.debugtrap" {
        let template = match bx.tcx().sess.target.arch.desc() {
            "x86" | "x86_64" => Some("int3"),
            "aarch64" => Some("brk #0xf000"),
            _ => None,
        }?;
        emit_bare_asm(bx, template, false);
        return Some(CommonLlvmResult::Value(WzValue::Zst));
    }

    // ---- Target barriers, hints, counters, and special ops ----
    if sym_name == "llvm.x86.sse2.pause" {
        emit_bare_asm(bx, "pause", true);
        return Some(CommonLlvmResult::Value(WzValue::Zst));
    }
    if matches!(
        sym_name,
        "llvm.x86.sse2.mfence"
            | "llvm.x86.sse2.lfence"
            | "llvm.x86.sse2.sfence"
            | "llvm.x86.avx.vzeroupper"
    ) {
        let mnemonic = sym_name.rsplit('.').next().unwrap_or("mfence");
        emit_bare_asm(bx, mnemonic, sym_name == "llvm.x86.avx.vzeroupper");
        return Some(CommonLlvmResult::Value(WzValue::Zst));
    }
    if sym_name == "llvm.x86.rdtsc" {
        return emit_x86_rdtsc(bx).map(CommonLlvmResult::Value);
    }
    if sym_name == "llvm.x86.xgetbv"
        && ir_args.len() == 1
        && let Some(pair_ty) = TypeId::pair(TypeId::I32, TypeId::I32)
    {
        let xcr = bx.coerce_ir_value(ir_args[0], TypeId::I32);
        if let Some(pair) = bx.emit_inline_asm(
            pair_ty,
            AsmData {
                template: "xgetbv".to_owned(),
                operands: vec![
                    AsmOperandKind::In {
                        constraint: "ecx".to_owned(),
                        value: xcr,
                    },
                    AsmOperandKind::Out {
                        constraint: "eax".to_owned(),
                        ty: TypeId::I32,
                    },
                    AsmOperandKind::Out {
                        constraint: "edx".to_owned(),
                        ty: TypeId::I32,
                    },
                ],
                clobbers: Vec::new(),
                options: AsmOptions {
                    nomem: true,
                    nostack: true,
                    preserves_flags: true,
                    ..AsmOptions::default()
                },
            },
        ) {
            let lo32 = bx.emit_inst(
                Opcode::ExtractResult,
                TypeId::I32,
                &[pair.raw()],
                0,
                InstFlags::NONE,
            );
            let hi32 = bx.emit_inst(
                Opcode::ExtractResult,
                TypeId::I32,
                &[pair.raw()],
                1,
                InstFlags::NONE,
            );
            let lo64 = bx.emit_inst(Opcode::ZExt, TypeId::I64, &[lo32.raw()], 0, InstFlags::NONE);
            let hi64 = bx.emit_inst(Opcode::ZExt, TypeId::I64, &[hi32.raw()], 0, InstFlags::NONE);
            let sh32 = bx.hoist_const_int(TypeId::I64, 32);
            let hi_sh = bx.emit_inst(
                Opcode::Shl,
                TypeId::I64,
                &[hi64.raw(), sh32.raw()],
                0,
                InstFlags::NONE,
            );
            let combined = bx.emit_inst(
                Opcode::Or,
                TypeId::I64,
                &[lo64.raw(), hi_sh.raw()],
                0,
                InstFlags::NONE,
            );
            return Some(CommonLlvmResult::Value(bx.ssa(combined, TypeId::I64)));
        }
    }
    if sym_name == "llvm.readcyclecounter" {
        match bx.tcx().sess.target.arch.desc() {
            "x86" | "x86_64" => return emit_x86_rdtsc(bx).map(CommonLlvmResult::Value),
            "aarch64" => {
                if let Some(cnt) = bx.emit_inline_asm(
                    TypeId::I64,
                    AsmData {
                        template: "mrs {0}, cntvct_el0".to_owned(),
                        operands: vec![AsmOperandKind::Out {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I64,
                        }],
                        clobbers: Vec::new(),
                        options: AsmOptions {
                            nomem: true,
                            nostack: true,
                            preserves_flags: true,
                            ..AsmOptions::default()
                        },
                    },
                ) {
                    return Some(CommonLlvmResult::Value(bx.ssa(cnt, TypeId::I64)));
                }
            }
            _ => {}
        }
    }
    if matches!(
        sym_name,
        "llvm.aarch64.dmb" | "llvm.aarch64.dsb" | "llvm.aarch64.isb"
    ) {
        bx.emit_void(
            Opcode::Fence,
            InstFlags::NONE,
            &[],
            AtomicOrder::SeqCst as u16,
        );
        return Some(CommonLlvmResult::Value(WzValue::Zst));
    }
    if sym_name == "llvm.aarch64.hint" {
        emit_bare_asm(bx, "yield", true);
        return Some(CommonLlvmResult::Value(WzValue::Zst));
    }
    if let Some((nbits, poly)) = match sym_name {
        "llvm.aarch64.crc32b" => Some((8u64, 0xEDB8_8320u64)),
        "llvm.aarch64.crc32h" => Some((16u64, 0xEDB8_8320u64)),
        "llvm.aarch64.crc32w" => Some((32u64, 0xEDB8_8320u64)),
        "llvm.aarch64.crc32x" => Some((64u64, 0xEDB8_8320u64)),
        "llvm.aarch64.crc32cb" => Some((8u64, 0x82F6_3B78u64)),
        "llvm.aarch64.crc32ch" => Some((16u64, 0x82F6_3B78u64)),
        "llvm.aarch64.crc32cw" => Some((32u64, 0x82F6_3B78u64)),
        "llvm.aarch64.crc32cx" => Some((64u64, 0x82F6_3B78u64)),
        _ => None,
    } && ir_args.len() == 2
    {
        let crc_init = bx.coerce_ir_value(ir_args[0], TypeId::I32);
        let data_ty = if nbits == 64 { TypeId::I64 } else { TypeId::I32 };
        let data_raw = bx.coerce_ir_value(ir_args[1], data_ty);
        if let Some(value) = crate::vendor_intrinsics::aarch64::native_crc32(
            bx, sym_name.strip_prefix("llvm.aarch64.")?, crc_init, data_raw, nbits == 64,
        ) {
            return Some(CommonLlvmResult::Value(value));
        }
        let data_init = if data_ty == TypeId::I64 {
            data_raw
        } else {
            bx.emit_inst(
                Opcode::ZExt,
                TypeId::I64,
                &[data_raw.raw()],
                0,
                InstFlags::NONE,
            )
        };

        let c_slot = bx.alloca(Size::from_bytes(4), crate::rustc_compat::ALIGN_4);
        let d_slot = bx.alloca(Size::from_bytes(8), Align::EIGHT);
        let i_slot = bx.alloca(Size::from_bytes(4), crate::rustc_compat::ALIGN_4);
        bx.store(bx.ssa(crc_init, TypeId::I32), c_slot, crate::rustc_compat::ALIGN_4);
        bx.store(bx.ssa(data_init, TypeId::I64), d_slot, Align::EIGHT);
        let cnt0 = bx.const_i32(nbits as i32);
        bx.store(cnt0, i_slot, crate::rustc_compat::ALIGN_4);

        let hdr_bb = bx.append_sibling_block("crc32_hdr");
        let body_bb = bx.append_sibling_block("crc32_body");
        let done_bb = bx.append_sibling_block("crc32_done");
        bx.br(hdr_bb);

        bx.switch_to_block(hdr_bb);
        let cur_i_w = bx.load(WzType::Ir(TypeId::I32), i_slot, crate::rustc_compat::ALIGN_4);
        let cur_i = bx.ensure_scalar(cur_i_w, TypeId::I32);
        let zero32 = bx.hoist_const_int(TypeId::I32, 0);
        let cont = bx.emit_inst(
            Opcode::ICmp,
            TypeId::I1,
            &[cur_i.raw(), zero32.raw()],
            ICmpPred::Ne as u16,
            InstFlags::NONE,
        );
        bx.cond_br(bx.ssa(cont, TypeId::I1), body_bb, done_bb);

        bx.switch_to_block(body_bb);
        let cur_c_w = bx.load(WzType::Ir(TypeId::I32), c_slot, crate::rustc_compat::ALIGN_4);
        let cur_c = bx.ensure_scalar(cur_c_w, TypeId::I32);
        let cur_d_w = bx.load(WzType::Ir(TypeId::I64), d_slot, Align::EIGHT);
        let cur_d = bx.ensure_scalar(cur_d_w, TypeId::I64);
        let d32 = bx.emit_inst(Opcode::Trunc, TypeId::I32, &[cur_d.raw()], 0, InstFlags::NONE);
        let one32 = bx.hoist_const_int(TypeId::I32, 1);
        let one64 = bx.hoist_const_int(TypeId::I64, 1);
        let poly32 = bx.hoist_const_int(TypeId::I32, poly);
        let x = bx.emit_inst(
            Opcode::Xor,
            TypeId::I32,
            &[cur_c.raw(), d32.raw()],
            0,
            InstFlags::NONE,
        );
        let bit = bx.emit_inst(
            Opcode::And,
            TypeId::I32,
            &[x.raw(), one32.raw()],
            0,
            InstFlags::NONE,
        );
        let mask = bx.emit_inst(
            Opcode::Sub,
            TypeId::I32,
            &[zero32.raw(), bit.raw()],
            0,
            InstFlags::NONE,
        );
        let shr_c = bx.emit_inst(
            Opcode::LShr,
            TypeId::I32,
            &[cur_c.raw(), one32.raw()],
            0,
            InstFlags::NONE,
        );
        let masked_poly = bx.emit_inst(
            Opcode::And,
            TypeId::I32,
            &[poly32.raw(), mask.raw()],
            0,
            InstFlags::NONE,
        );
        let next_c = bx.emit_inst(
            Opcode::Xor,
            TypeId::I32,
            &[shr_c.raw(), masked_poly.raw()],
            0,
            InstFlags::NONE,
        );
        let next_d = bx.emit_inst(
            Opcode::LShr,
            TypeId::I64,
            &[cur_d.raw(), one64.raw()],
            0,
            InstFlags::NONE,
        );
        let next_i = bx.emit_inst(
            Opcode::Sub,
            TypeId::I32,
            &[cur_i.raw(), one32.raw()],
            0,
            InstFlags::NONE,
        );
        bx.store(bx.ssa(next_c, TypeId::I32), c_slot, crate::rustc_compat::ALIGN_4);
        bx.store(bx.ssa(next_d, TypeId::I64), d_slot, Align::EIGHT);
        bx.store(bx.ssa(next_i, TypeId::I32), i_slot, crate::rustc_compat::ALIGN_4);
        bx.br(hdr_bb);

        bx.switch_to_block(done_bb);
        let res = bx.load(WzType::Ir(TypeId::I32), c_slot, crate::rustc_compat::ALIGN_4);
        return Some(CommonLlvmResult::Value(res));
    }
    if (sym_name == "llvm.x86.avx.ldu.dq.256" || sym_name == "llvm.x86.sse3.ldu.dq")
        && ir_args.len() == 1
        && let Some(vty) = ret_ty
        && vty.is_vec()
    {
        let ptr = bx.coerce_ir_value(ir_args[0], TypeId::PTR);
        let loaded = bx.emit_inst(Opcode::Load, vty, &[ptr.raw(), 1], 0, InstFlags::NONE);
        return Some(CommonLlvmResult::Value(bx.ssa(loaded, vty)));
    }
    if (sym_name == "llvm.x86.avx2.pmovmskb" || sym_name == "llvm.x86.sse2.pmovmskb.128")
        && ir_args.len() == 1
    {
        let vty = if sym_name.contains("avx2") {
            TypeId::vec(VecWidth::V256, LaneType::I8)
        } else {
            TypeId::vec(VecWidth::V128, LaneType::I8)
        };
        let vec_val = bx.coerce_ir_value(ir_args[0], vty);
        let mask = bx.emit_inst(
            Opcode::VecMovemask,
            TypeId::I32,
            &[vec_val.raw()],
            0,
            InstFlags::NONE,
        );
        return Some(CommonLlvmResult::Value(bx.ssa(mask, TypeId::I32)));
    }

    // ---- Hardware cache prefetch hints (`Opcode::Prefetch`) ----
    if matches_llvm_name(sym_name, "llvm.prefetch")
        || matches_llvm_name(sym_name, "llvm.x86.sse.prefetch")
    {
        if !ir_args.is_empty() {
            let ptr = bx.coerce_ir_value(ir_args[0], TypeId::PTR);
            let aux = {
                let st = bx.cx.state.borrow();
                st.module
                    .defined_func(bx.func)
                    .map_or(3u16 << 1, |f| decode_prefetch_aux(f, sym_name, ir_args))
            };
            bx.emit_void(Opcode::Prefetch, InstFlags::NONE, &[ptr.raw()], aux);
        }
        return Some(CommonLlvmResult::Value(WzValue::Zst));
    }

    // ---- Variadic list intrinsics (`llvm.va_start`, `llvm.va_copy`, `llvm.va_end`) ----
    if matches_llvm_name(sym_name, "llvm.va_start") && ir_args.len() == 1 {
        let ptr = bx.coerce_ir_value(ir_args[0], TypeId::PTR);
        bx.emit_void(Opcode::VaStart, InstFlags::NONE, &[ptr.raw()], 0);
        return Some(CommonLlvmResult::Value(WzValue::Zst));
    }
    if matches_llvm_name(sym_name, "llvm.va_copy") && ir_args.len() == 2 {
        let dst = bx.coerce_ir_value(ir_args[0], TypeId::PTR);
        let src = bx.coerce_ir_value(ir_args[1], TypeId::PTR);
        crate::va_arg::emit_va_copy(bx, bx.ssa(dst, TypeId::PTR), bx.ssa(src, TypeId::PTR));
        return Some(CommonLlvmResult::Value(WzValue::Zst));
    }
    if matches_llvm_name(sym_name, "llvm.va_end") && ir_args.len() == 1 {
        return Some(CommonLlvmResult::Value(WzValue::Zst));
    }

    // ---- No-ops, optimization hints, lifetimes, and invariant markers ----
    if matches_llvm_name(sym_name, "llvm.assume")
        || matches_llvm_name(sym_name, "llvm.donothing")
        || matches_llvm_name(sym_name, "llvm.sideeffect")
        || matches_llvm_name(sym_name, "llvm.lifetime.start")
        || matches_llvm_name(sym_name, "llvm.lifetime.end")
        || matches_llvm_name(sym_name, "llvm.invariant.end")
    {
        return Some(CommonLlvmResult::Value(WzValue::Zst));
    }
    if matches_llvm_name(sym_name, "llvm.invariant.start") {
        return Some(CommonLlvmResult::Value(match ret_ty {
            Some(t) if t.is_ptr() => {
                let null = bx.hoist_const_zero(TypeId::PTR);
                bx.ssa(null, TypeId::PTR)
            }
            _ => WzValue::Zst,
        }));
    }
    if (sym_name == "llvm.invariant.group.barrier"
        || matches_llvm_name(sym_name, "llvm.launder.invariant.group")
        || matches_llvm_name(sym_name, "llvm.strip.invariant.group"))
        && !ir_args.is_empty()
    {
        let t = ret_ty.unwrap_or(TypeId::PTR);
        let v = bx.coerce_ir_value(ir_args[0], t);
        return Some(CommonLlvmResult::Value(bx.ssa(v, t)));
    }
    if matches_llvm_name(sym_name, "llvm.expect")
        && !ir_args.is_empty()
        && let Some(t) = ret_ty
    {
        let v = bx.coerce_ir_value(ir_args[0], t);
        return Some(CommonLlvmResult::Value(bx.ssa(v, t)));
    }

    if let Some(res) =
        crate::llvm_intrinsics_ext::try_lower_pre_typed(bx, sym_name, ir_args, ret_ty)
    {
        return Some(res);
    }

    let t = ret_ty?;

    // ---- Bit manipulation (scalar >= 8-bit integer or integer vector) ----
    if t.is_int() && t.int_bits().is_some_and(|b| b >= 8) {
        if matches_llvm_name(sym_name, "llvm.bswap") && ir_args.len() == 1 {
            let v = bx.coerce_ir_value(ir_args[0], t);
            if t == TypeId::I8 {
                return Some(CommonLlvmResult::Value(bx.ssa(v, t)));
            }
            let r = bx.emit_inst(Opcode::Bswap, t, &[v.raw()], 0, InstFlags::NONE);
            return Some(CommonLlvmResult::Value(bx.ssa(r, t)));
        }
        if matches_llvm_name(sym_name, "llvm.ctpop") && ir_args.len() == 1 {
            let v = bx.coerce_ir_value(ir_args[0], t);
            let r = bx.emit_inst(Opcode::Popcnt, t, &[v.raw()], 0, InstFlags::NONE);
            return Some(CommonLlvmResult::Value(bx.ssa(r, t)));
        }
        if matches_llvm_name(sym_name, "llvm.bitreverse") && ir_args.len() == 1 {
            let v = bx.coerce_ir_value(ir_args[0], t);
            let r = bx.emit_inst(Opcode::BitRev, t, &[v.raw()], 0, InstFlags::NONE);
            return Some(CommonLlvmResult::Value(bx.ssa(r, t)));
        }
        if matches_llvm_name(sym_name, "llvm.ctlz") && matches!(ir_args.len(), 1 | 2) {
            let v = bx.coerce_ir_value(ir_args[0], t);
            let r = bx.emit_inst(Opcode::Clz, t, &[v.raw()], 0, InstFlags::NONE);
            return Some(CommonLlvmResult::Value(bx.ssa(r, t)));
        }
        if matches_llvm_name(sym_name, "llvm.cttz") && matches!(ir_args.len(), 1 | 2) {
            let v = bx.coerce_ir_value(ir_args[0], t);
            let r = bx.emit_inst(Opcode::Ctz, t, &[v.raw()], 0, InstFlags::NONE);
            return Some(CommonLlvmResult::Value(bx.ssa(r, t)));
        }
    } else if let Some((_, lane, lane_count)) = t.vec_info()
        && lane.is_int()
    {
        let elem_ty = lane.scalar_type();
        let lanes = usize::from(lane_count);
        if matches_llvm_name(sym_name, "llvm.ctpop") && ir_args.len() == 1 {
            let v = bx.coerce_ir_value(ir_args[0], t);
            let r = bx.emit_inst(Opcode::VecPopcnt, t, &[v.raw()], 0, InstFlags::NONE);
            return Some(CommonLlvmResult::Value(bx.ssa(r, t)));
        }
        if matches_llvm_name(sym_name, "llvm.bswap") && ir_args.len() == 1 {
            let v = bx.coerce_ir_value(ir_args[0], t);
            if lane == LaneType::I8 {
                return Some(CommonLlvmResult::Value(bx.ssa(v, t)));
            }
            let r = scalarize_vec_unary(bx, t, elem_ty, lanes, v, Opcode::Bswap);
            return Some(CommonLlvmResult::Value(bx.ssa(r, t)));
        }
        if matches_llvm_name(sym_name, "llvm.bitreverse") && ir_args.len() == 1 {
            let v = bx.coerce_ir_value(ir_args[0], t);
            let r = scalarize_vec_unary(bx, t, elem_ty, lanes, v, Opcode::BitRev);
            return Some(CommonLlvmResult::Value(bx.ssa(r, t)));
        }
        if matches_llvm_name(sym_name, "llvm.ctlz") && matches!(ir_args.len(), 1 | 2) {
            let v = bx.coerce_ir_value(ir_args[0], t);
            let r = scalarize_vec_unary(bx, t, elem_ty, lanes, v, Opcode::Clz);
            return Some(CommonLlvmResult::Value(bx.ssa(r, t)));
        }
        if matches_llvm_name(sym_name, "llvm.cttz") && matches!(ir_args.len(), 1 | 2) {
            let v = bx.coerce_ir_value(ir_args[0], t);
            let r = scalarize_vec_unary(bx, t, elem_ty, lanes, v, Opcode::Ctz);
            return Some(CommonLlvmResult::Value(bx.ssa(r, t)));
        }
    }

    // ---- Scalar integer min/max/abs, funnel shifts, and saturating arithmetic ----
    if t.is_int() {
        if (matches_llvm_name(sym_name, "llvm.smin")
            || matches_llvm_name(sym_name, "llvm.smax")
            || matches_llvm_name(sym_name, "llvm.umin")
            || matches_llvm_name(sym_name, "llvm.umax"))
            && ir_args.len() == 2
        {
            let a = bx.coerce_ir_value(ir_args[0], t);
            let b = bx.coerce_ir_value(ir_args[1], t);
            let pred = if matches_llvm_name(sym_name, "llvm.smin") {
                ICmpPred::Slt
            } else if matches_llvm_name(sym_name, "llvm.smax") {
                ICmpPred::Sgt
            } else if matches_llvm_name(sym_name, "llvm.umin") {
                ICmpPred::Ult
            } else {
                ICmpPred::Ugt
            };
            let c = bx.emit_inst(
                Opcode::ICmp,
                TypeId::I1,
                &[a.raw(), b.raw()],
                pred as u16,
                InstFlags::NONE,
            );
            let r = bx.emit_inst(
                Opcode::Select,
                t,
                &[c.raw(), a.raw(), b.raw()],
                0,
                InstFlags::NONE,
            );
            return Some(CommonLlvmResult::Value(bx.ssa(r, t)));
        }
        if matches_llvm_name(sym_name, "llvm.abs") && matches!(ir_args.len(), 1 | 2) {
            let x = bx.coerce_ir_value(ir_args[0], t);
            let zero = bx.hoist_const_zero(t);
            let neg = bx.emit_inst(Opcode::Neg, t, &[x.raw()], 0, InstFlags::NONE);
            let is_neg = bx.emit_inst(
                Opcode::ICmp,
                TypeId::I1,
                &[x.raw(), zero.raw()],
                ICmpPred::Slt as u16,
                InstFlags::NONE,
            );
            let r = bx.emit_inst(
                Opcode::Select,
                t,
                &[is_neg.raw(), neg.raw(), x.raw()],
                0,
                InstFlags::NONE,
            );
            return Some(CommonLlvmResult::Value(bx.ssa(r, t)));
        }
        if (matches_llvm_name(sym_name, "llvm.fshl") || matches_llvm_name(sym_name, "llvm.fshr"))
            && ir_args.len() == 3
            && let Some(bits) = t.int_bits()
            && bits >= 8
        {
            let a = bx.coerce_ir_value(ir_args[0], t);
            let b = bx.coerce_ir_value(ir_args[1], t);
            let c = bx.coerce_ir_value(ir_args[2], t);
            let is_left = matches_llvm_name(sym_name, "llvm.fshl");
            if a == b {
                let op = if is_left { Opcode::Rotl } else { Opcode::Rotr };
                let r = bx.emit_inst(op, t, &[a.raw(), c.raw()], 0, InstFlags::NONE);
                return Some(CommonLlvmResult::Value(bx.ssa(r, t)));
            }
            let mask = bx.hoist_const_int(t, u64::from(bits - 1));
            let one = bx.hoist_const_int(t, 1);
            let zero = bx.hoist_const_zero(t);
            let s = bx.emit_inst(Opcode::And, t, &[c.raw(), mask.raw()], 0, InstFlags::NONE);
            let rem = bx.emit_inst(Opcode::Sub, t, &[mask.raw(), s.raw()], 0, InstFlags::NONE);
            let is_zero = bx.emit_inst(
                Opcode::ICmp,
                TypeId::I1,
                &[s.raw(), zero.raw()],
                ICmpPred::Eq as u16,
                InstFlags::NONE,
            );
            let (combined, zero_val) = if is_left {
                let hi = bx.emit_inst(Opcode::Shl, t, &[a.raw(), s.raw()], 0, InstFlags::NONE);
                let b1 = bx.emit_inst(Opcode::LShr, t, &[b.raw(), one.raw()], 0, InstFlags::NONE);
                let lo = bx.emit_inst(Opcode::LShr, t, &[b1.raw(), rem.raw()], 0, InstFlags::NONE);
                let comb = bx.emit_inst(Opcode::Or, t, &[hi.raw(), lo.raw()], 0, InstFlags::NONE);
                (comb, a)
            } else {
                let lo = bx.emit_inst(Opcode::LShr, t, &[b.raw(), s.raw()], 0, InstFlags::NONE);
                let a1 = bx.emit_inst(Opcode::Shl, t, &[a.raw(), one.raw()], 0, InstFlags::NONE);
                let hi = bx.emit_inst(Opcode::Shl, t, &[a1.raw(), rem.raw()], 0, InstFlags::NONE);
                let comb = bx.emit_inst(Opcode::Or, t, &[hi.raw(), lo.raw()], 0, InstFlags::NONE);
                (comb, b)
            };
            let r = bx.emit_inst(
                Opcode::Select,
                t,
                &[is_zero.raw(), zero_val.raw(), combined.raw()],
                0,
                InstFlags::NONE,
            );
            return Some(CommonLlvmResult::Value(bx.ssa(r, t)));
        }
        if (matches_llvm_name(sym_name, "llvm.sadd.sat")
            || matches_llvm_name(sym_name, "llvm.uadd.sat")
            || matches_llvm_name(sym_name, "llvm.ssub.sat")
            || matches_llvm_name(sym_name, "llvm.usub.sat"))
            && ir_args.len() == 2
        {
            let is_add = matches_llvm_name(sym_name, "llvm.sadd.sat")
                || matches_llvm_name(sym_name, "llvm.uadd.sat");
            let signed = matches_llvm_name(sym_name, "llvm.sadd.sat")
                || matches_llvm_name(sym_name, "llvm.ssub.sat");
            let a = bx.coerce_ir_value(ir_args[0], t);
            let b = bx.coerce_ir_value(ir_args[1], t);
            let r = emit_scalar_saturating(bx, is_add, signed, t, a, b);
            return Some(CommonLlvmResult::Value(bx.ssa(r, t)));
        }
    }

    // ---- Scalar IEEE-754 floating-point math (`F16` / `F32` / `F64` / `F128`) ----
    if matches!(t, TypeId::F16 | TypeId::F32 | TypeId::F64 | TypeId::F128) {
        if ir_args.len() == 1 {
            let a = bx.coerce_ir_value(ir_args[0], t);
            if matches_llvm_name(sym_name, "llvm.fabs") {
                let r = bx.emit_inst(Opcode::FAbs, t, &[a.raw()], 0, InstFlags::NONE);
                return Some(CommonLlvmResult::Value(bx.ssa(r, t)));
            }
            if let Some((op, f128_sym)) = if matches_llvm_name(sym_name, "llvm.sqrt") {
                Some((Opcode::FSqrt, "sqrtf128"))
            } else if matches_llvm_name(sym_name, "llvm.floor") {
                Some((Opcode::FFloor, "floorf128"))
            } else if matches_llvm_name(sym_name, "llvm.ceil") {
                Some((Opcode::FCeil, "ceilf128"))
            } else if matches_llvm_name(sym_name, "llvm.trunc") {
                Some((Opcode::FTrunc, "truncf128"))
            } else if matches_llvm_name(sym_name, "llvm.round") {
                Some((Opcode::FRound, "roundf128"))
            } else {
                None
            } {
                return Some(CommonLlvmResult::Value(emit_fp_unary_math(
                    bx, t, a, op, f128_sym,
                )));
            }
            let libm_syms = if matches_llvm_name(sym_name, "llvm.roundeven")
                || matches_llvm_name(sym_name, "llvm.rint")
                || matches_llvm_name(sym_name, "llvm.nearbyint")
            {
                Some(("rintf", "rint", "rintf128"))
            } else if matches_llvm_name(sym_name, "llvm.sin") {
                Some(("sinf", "sin", "sinf128"))
            } else if matches_llvm_name(sym_name, "llvm.cos") {
                Some(("cosf", "cos", "cosf128"))
            } else if matches_llvm_name(sym_name, "llvm.exp") {
                Some(("expf", "exp", "expf128"))
            } else if matches_llvm_name(sym_name, "llvm.exp2") {
                Some(("exp2f", "exp2", "exp2f128"))
            } else if matches_llvm_name(sym_name, "llvm.log") {
                Some(("logf", "log", "logf128"))
            } else if matches_llvm_name(sym_name, "llvm.log10") {
                Some(("log10f", "log10", "log10f128"))
            } else if matches_llvm_name(sym_name, "llvm.log2") {
                Some(("log2f", "log2", "log2f128"))
            } else {
                None
            };
            if let Some((s32, s64, s128)) = libm_syms
                && let Some(v) = emit_fp_libm_unary(bx, t, a, s32, s64, s128)
            {
                return Some(CommonLlvmResult::Value(v));
            }
        }
        if ir_args.len() == 2 {
            if matches_llvm_name(sym_name, "llvm.copysign") {
                let a = bx.coerce_ir_value(ir_args[0], t);
                let b = bx.coerce_ir_value(ir_args[1], t);
                let r = emit_copysign(bx, a, b, t);
                return Some(CommonLlvmResult::Value(bx.ssa(r, t)));
            }
            if matches_llvm_name(sym_name, "llvm.minnum") {
                let a = bx.coerce_ir_value(ir_args[0], t);
                let b = bx.coerce_ir_value(ir_args[1], t);
                return Some(CommonLlvmResult::Value(emit_fp_bin_math(
                    bx,
                    t,
                    a,
                    b,
                    Opcode::FMin,
                )));
            }
            if matches_llvm_name(sym_name, "llvm.maxnum") {
                let a = bx.coerce_ir_value(ir_args[0], t);
                let b = bx.coerce_ir_value(ir_args[1], t);
                return Some(CommonLlvmResult::Value(emit_fp_bin_math(
                    bx,
                    t,
                    a,
                    b,
                    Opcode::FMax,
                )));
            }
            if (matches_llvm_name(sym_name, "llvm.minimum")
                || matches_llvm_name(sym_name, "llvm.maximum"))
                && let Some(ity) = fp_bitcast_int_ty(t)
            {
                let a = bx.coerce_ir_value(ir_args[0], t);
                let b = bx.coerce_ir_value(ir_args[1], t);
                let is_max = matches_llvm_name(sym_name, "llvm.maximum");
                let r = emit_ieee_min_max(bx, a, b, t, ity, is_max);
                return Some(CommonLlvmResult::Value(bx.ssa(r, t)));
            }
            if matches_llvm_name(sym_name, "llvm.pow") {
                let a = bx.coerce_ir_value(ir_args[0], t);
                let b = bx.coerce_ir_value(ir_args[1], t);
                if let Some(v) = emit_fp_pow(bx, t, a, b) {
                    return Some(CommonLlvmResult::Value(v));
                }
            }
            if matches_llvm_name(sym_name, "llvm.powi") {
                let a = bx.coerce_ir_value(ir_args[0], t);
                let exp = bx.coerce_ir_value(ir_args[1], TypeId::I32);
                if let Some(v) = emit_fp_powi(bx, t, a, exp) {
                    return Some(CommonLlvmResult::Value(v));
                }
            }
        }
        if ir_args.len() == 3
            && (matches_llvm_name(sym_name, "llvm.fma")
                || matches_llvm_name(sym_name, "llvm.fmuladd"))
        {
            let a = bx.coerce_ir_value(ir_args[0], t);
            let b = bx.coerce_ir_value(ir_args[1], t);
            let c = bx.coerce_ir_value(ir_args[2], t);
            return Some(CommonLlvmResult::Value(emit_fp_fma_math(bx, t, a, b, c)));
        }
    }

    crate::llvm_intrinsics_ext::try_lower_typed(bx, sym_name, ir_args, t)
}

fn is_llvm_target_arch_mismatch(target_arch: &str, sym_name: &str) -> bool {
    let Some(rest) = sym_name.strip_prefix("llvm.") else {
        return false;
    };
    let Some((prefix, _)) = rest.split_once('.') else {
        return false;
    };
    match prefix {
        "aarch64" => target_arch != "aarch64",
        "arm" => target_arch != "arm",
        "x86" => !matches!(target_arch, "x86" | "x86_64"),
        "s390" => target_arch != "s390x",
        "wasm" => !matches!(target_arch, "wasm32" | "wasm64"),
        "ppc" => !matches!(target_arch, "powerpc" | "powerpc64"),
        "mips" => !target_arch.starts_with("mips"),
        "riscv" => !matches!(target_arch, "riscv32" | "riscv64"),
        "loongarch" => !matches!(target_arch, "loongarch32" | "loongarch64"),
        "sparc" => !matches!(target_arch, "sparc" | "sparc64"),
        "hexagon" => target_arch != "hexagon",
        "nvvm" => !matches!(target_arch, "nvptx" | "nvptx64"),
        "amdgcn" => target_arch != "amdgpu",
        "bpf" => target_arch != "bpf",
        "avr" => target_arch != "avr",
        "ve" => target_arch != "ve",
        _ => false,
    }
}

type ReconstructedCallArgs<'tcx> = (
    Option<WzValue>,
    Vec<OperandRef<'tcx, WzValue>>,
    Vec<(WzValue, Size)>,
);

fn end_temp_allocas(bx: &mut WzBuilder<'_, '_>, temp_allocas: Vec<(WzValue, Size)>) {
    for (p, sz) in temp_allocas {
        bx.lifetime_end(p, sz);
    }
}

fn reconstruct_operands_from_fn_abi<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    abi: &FnAbi<'tcx, Ty<'tcx>>,
    return_slot: Option<WzValue>,
    args: &[WzValue],
) -> Option<ReconstructedCallArgs<'tcx>> {
    let (effective_sret, call_args) = if abi.ret.is_indirect() {
        if let Some(slot) = return_slot {
            (Some(slot), args)
        } else if let Some((&slot, rest)) = args.split_first() {
            (Some(slot), rest)
        } else {
            return None;
        }
    } else {
        (None, args)
    };

    let mut op_args = Vec::with_capacity(abi.args.len());
    let mut temp_allocas: Vec<(WzValue, Size)> = Vec::new();
    let mut pos = 0usize;

    for arg_abi in &abi.args {
        let op = match &arg_abi.mode {
            PassMode::Ignore => OperandRef::zero_sized(arg_abi.layout),
            PassMode::Direct(_) => {
                let Some(&v) = call_args.get(pos) else {
                    end_temp_allocas(bx, temp_allocas);
                    return None;
                };
                pos += 1;
                OperandRef {
                    val: OperandValue::Immediate(v),
                    layout: arg_abi.layout,
                    move_annotation: None,
                }
            }
            PassMode::Pair(_, _) => {
                let (Some(&a), Some(&b)) = (call_args.get(pos), call_args.get(pos + 1)) else {
                    end_temp_allocas(bx, temp_allocas);
                    return None;
                };
                pos += 2;
                OperandRef {
                    val: OperandValue::Pair(a, b),
                    layout: arg_abi.layout,
                    move_annotation: None,
                }
            }
            PassMode::Indirect { .. } => {
                let Some(&ptr) = call_args.get(pos) else {
                    end_temp_allocas(bx, temp_allocas);
                    return None;
                };
                pos += 1;
                let place = PlaceRef::new_sized(ptr, arg_abi.layout);
                bx.load_operand(place)
            }
            #[cfg(wz_rustc_1_101_plus)]
            PassMode::IndirectUnsized { .. } => {
                let (Some(&llval), Some(&llextra)) = (call_args.get(pos), call_args.get(pos + 1))
                else {
                    end_temp_allocas(bx, temp_allocas);
                    return None;
                };
                pos += 2;
                OperandRef {
                    val: OperandValue::Ref(PlaceValue {
                        llval,
                        llextra: Some(llextra),
                        align: layout_align(arg_abi.layout.align),
                    }),
                    layout: arg_abi.layout,
                    move_annotation: None,
                }
            }
            #[cfg(wz_rustc_1_100_plus)]
            PassMode::Cast { pad_i32_count, .. } => {
                pos += usize::from(*pad_i32_count);
                let Some(&cast_val) = call_args.get(pos) else {
                    end_temp_allocas(bx, temp_allocas);
                    return None;
                };
                pos += 1;
                let al = layout_align(arg_abi.layout.align);
                let slot = bx.alloca(arg_abi.layout.size, al);
                bx.lifetime_start(slot, arg_abi.layout.size);
                let place = PlaceRef::new_sized(slot, arg_abi.layout);
                bx.store_arg(arg_abi, cast_val, place);
                temp_allocas.push((slot, arg_abi.layout.size));
                bx.load_operand(place)
            }
            #[cfg(not(wz_rustc_1_100_plus))]
            PassMode::Cast { pad_i32, .. } => {
                pos += usize::from(*pad_i32);
                let Some(&cast_val) = call_args.get(pos) else {
                    end_temp_allocas(bx, temp_allocas);
                    return None;
                };
                pos += 1;
                let al = layout_align(arg_abi.layout.align);
                let slot = bx.alloca(arg_abi.layout.size, al);
                bx.lifetime_start(slot, arg_abi.layout.size);
                let place = PlaceRef::new_sized(slot, arg_abi.layout);
                bx.store_arg(arg_abi, cast_val, place);
                temp_allocas.push((slot, arg_abi.layout.size));
                bx.load_operand(place)
            }
        };
        op_args.push(op);
    }

    if pos != call_args.len() {
        end_temp_allocas(bx, temp_allocas);
        return None;
    }

    Some((effective_sret, op_args, temp_allocas))
}

fn adapt_return_for_fn_abi<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    abi: &FnAbi<'tcx, Ty<'tcx>>,
    effective_sret: Option<WzValue>,
    logical_ret_ty: WzType,
    val: WzValue,
) -> WzValue {
    match &abi.ret.mode {
        PassMode::Ignore => WzValue::Zst,
        PassMode::Indirect { .. } => {
            if let Some(sret_ptr) = effective_sret {
                let mem_val = bx.from_immediate(val);
                bx.store(mem_val, sret_ptr, layout_align(abi.ret.layout.align));
            }
            WzValue::Zst
        }
        PassMode::Direct(_) => val,
        PassMode::Pair(_, _) => {
            if matches!(val, WzValue::Agg(_)) {
                val
            } else {
                let al = layout_align(abi.ret.layout.align);
                let slot = bx.alloca(abi.ret.layout.size, al);
                bx.lifetime_start(slot, abi.ret.layout.size);
                let mem_val = bx.from_immediate(val);
                bx.store(mem_val, slot, al);
                let op = bx.load_operand(PlaceRef::new_sized(slot, abi.ret.layout));
                bx.lifetime_end(slot, abi.ret.layout.size);
                match op.val {
                    OperandValue::Pair(a, b) => bx
                        .cx()
                        .state
                        .borrow_mut()
                        .intern_agg_val(logical_ret_ty, vec![a, b]),
                    _ => val,
                }
            }
        }
        PassMode::Cast { cast, .. } => {
            let cast_ty = bx.cx().cast_backend_type(cast);
            let val_ty = bx.cx().val_ty(val);
            if val_ty == cast_ty {
                return val;
            }
            let ptr_bytes = bx.cx().target.pointer_bytes() as u32;
            if let (WzType::Ir(src_ir), WzType::Ir(dst_ir)) = (val_ty, cast_ty)
                && src_ir.byte_size(ptr_bytes).is_some()
                && src_ir.byte_size(ptr_bytes) == dst_ir.byte_size(ptr_bytes)
            {
                let raw = bx.ensure_scalar(val, src_ir);
                let bc = bx.emit_inst(Opcode::Bitcast, dst_ir, &[raw.raw()], 0, InstFlags::NONE);
                return bx.ssa(bc, dst_ir);
            }
            let scratch_size = abi.ret.layout.size.max(cast.size(bx));
            let scratch_align = layout_align(abi.ret.layout.align).max(cast.align(bx));
            let scratch = bx.alloca(scratch_size, scratch_align);
            bx.lifetime_start(scratch, scratch_size);
            let mem_val = bx.from_immediate(val);
            bx.store(mem_val, scratch, scratch_align);
            let reloaded = bx.load(cast_ty, scratch, scratch_align);
            bx.lifetime_end(scratch, scratch_size);
            reloaded
        }
        #[cfg(wz_rustc_1_101_plus)]
        PassMode::IndirectUnsized { .. } => val,
    }
}

fn try_lower_x86_pshufb_fallback(
    bx: &mut WzBuilder<'_, '_>,
    name: &str,
    ir_args: &[ValueId],
) -> Option<WzValue> {
    match name {
        "llvm.x86.ssse3.pshuf.b.128" if ir_args.len() == 2 => {
            let tbl = bx.coerce_ir_value(ir_args[0], TypeId::V128_I8);
            let idx = bx.coerce_ir_value(ir_args[1], TypeId::V128_I8);
            let res = bx.emit_inline_asm(
                TypeId::V128_I8,
                AsmData {
                    template: "pshufb {0}, {1}".to_owned(),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "xmm_reg".to_owned(),
                            in_value: tbl,
                            out_ty: TypeId::V128_I8,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".to_owned(),
                            value: idx,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
            )?;
            Some(bx.ssa(res, TypeId::V128_I8))
        }
        "llvm.x86.avx2.pshuf.b" if ir_args.len() == 2 => {
            let tbl = bx.coerce_ir_value(ir_args[0], TypeId::V256_I8);
            let idx = bx.coerce_ir_value(ir_args[1], TypeId::V256_I8);
            let res = bx.emit_inline_asm(
                TypeId::V256_I8,
                AsmData {
                    template: "vpshufb {0}, {1}, {2}".to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "ymm_reg".to_owned(),
                            ty: TypeId::V256_I8,
                        },
                        AsmOperandKind::In {
                            constraint: "ymm_reg".to_owned(),
                            value: tbl,
                        },
                        AsmOperandKind::In {
                            constraint: "ymm_reg".to_owned(),
                            value: idx,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
            )?;
            Some(bx.ssa(res, TypeId::V256_I8))
        }
        _ => None,
    }
}

/// Lowers a `#[link_name = "llvm.*"]` direct call/invoke/tail-call before
/// external call emission, routing through `simd::try_lower_vendor_simd_intrinsic`
/// (including `vendor_intrinsics::{x86, aarch64}`) and `try_lower_common_llvm_intrinsic`
/// so recognized LLVM intrinsics never leak to the linker.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_lower_llvm_link_name_call<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    name: &str,
    fn_abi: Option<&FnAbi<'tcx, Ty<'tcx>>>,
    callee_instance: Option<Instance<'tcx>>,
    return_slot: Option<WzValue>,
    args: &[WzValue],
    ir_args: &[ValueId],
    ret_ty: Option<TypeId>,
    logical_ret_ty: WzType,
    invoke_targets: Option<(WzBasicBlock, WzBasicBlock)>,
    is_tail: bool,
) -> Option<WzValue> {
    let target_arch = bx.tcx().sess.target.arch.desc();
    if is_llvm_target_arch_mismatch(target_arch, name) {
        return None;
    }

    let finish_val = |bx: &mut WzBuilder<'a, 'tcx>, v: WzValue| -> WzValue {
        if is_tail {
            if v == WzValue::Zst {
                bx.ret_void();
            } else {
                bx.ret(v);
            }
        } else if let Some((then_bb, _)) = invoke_targets {
            bx.br(then_bb);
        }
        v
    };

    let resolved_abi: Option<&FnAbi<'tcx, Ty<'tcx>>> = fn_abi.or_else(|| {
        let inst = callee_instance?;
        bx.tcx()
            .fn_abi_of_instance(
                bx.cx()
                    .typing_env()
                    .as_query_input((inst, ty::List::empty())),
            )
            .ok()
    });

    if let Some(abi) = resolved_abi
        && let Some((effective_sret, op_args, temp_allocas)) =
            reconstruct_operands_from_fn_abi(bx, abi, return_slot, args)
    {
        let ret_wz = bx.cx().immediate_backend_type(abi.ret.layout);
        let mut lowered = try_lower_vendor_simd_intrinsic(bx, name, &op_args, ret_wz);

        if lowered.is_none()
            && matches_llvm_name(name, "llvm.expect")
            && let Some(first) = op_args.first()
            && let OperandValue::Immediate(imm) = first.val
        {
            lowered = Some(imm);
        }

        if lowered.is_none() {
            let mut common_ir_args = Vec::with_capacity(op_args.len());
            let mut all_args_lowered = true;
            for a in &op_args {
                match a.val {
                    OperandValue::ZeroSized => {}
                    OperandValue::Immediate(imm) => {
                        if let WzType::Ir(ir_ty) = bx.cx().immediate_backend_type(a.layout)
                            && !ir_ty.is_void()
                        {
                            common_ir_args.push(bx.ensure_scalar(imm, ir_ty));
                        } else {
                            all_args_lowered = false;
                            break;
                        }
                    }
                    OperandValue::Ref(pv) => {
                        if let WzType::Ir(ir_ty) = bx.cx().immediate_backend_type(a.layout)
                            && !ir_ty.is_void()
                        {
                            let loaded = bx.load(WzType::Ir(ir_ty), pv.llval, pv.align);
                            common_ir_args.push(bx.ensure_scalar(loaded, ir_ty));
                        } else {
                            all_args_lowered = false;
                            break;
                        }
                    }
                    OperandValue::Pair(_, _) => {
                        all_args_lowered = false;
                        break;
                    }
                }
            }
            let common_ret_ir = match ret_wz {
                WzType::Ir(t) if !t.is_void() => Some(t),
                _ => None,
            };
            if all_args_lowered {
                if let Some(v) = try_lower_x86_pshufb_fallback(bx, name, &common_ir_args) {
                    lowered = Some(v);
                } else if let Some(res) =
                    try_lower_common_llvm_intrinsic(bx, name, &common_ir_args, common_ret_ir)
                {
                    match res {
                        CommonLlvmResult::Value(v) => lowered = Some(v),
                        CommonLlvmResult::Diverged => return Some(WzValue::Zst),
                    }
                }
            }
        }

        end_temp_allocas(bx, temp_allocas);

        if let Some(val) = lowered {
            let adapted = adapt_return_for_fn_abi(bx, abi, effective_sret, logical_ret_ty, val);
            return Some(finish_val(bx, adapted));
        }
        return None;
    }

    if let Some(v) = try_lower_x86_pshufb_fallback(bx, name, ir_args) {
        return Some(finish_val(bx, v));
    }
    match try_lower_common_llvm_intrinsic(bx, name, ir_args, ret_ty)? {
        CommonLlvmResult::Value(v) => Some(finish_val(bx, v)),
        CommonLlvmResult::Diverged => Some(WzValue::Zst),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llvm_intrinsic_fallback_policy_matches_env_rules() {
        // Default / opt-out values fail closed.
        assert!(!llvm_intrinsic_fallback_enabled_from(None, None));
        assert!(!llvm_intrinsic_fallback_enabled_from(Some(""), None));
        assert!(!llvm_intrinsic_fallback_enabled_from(Some("forbid"), None));
        assert!(!llvm_intrinsic_fallback_enabled_from(Some("0"), None));
        assert!(!llvm_intrinsic_fallback_enabled_from(Some("false"), None));

        // Explicit opt-in values enable fallback when not in strict mode.
        assert!(llvm_intrinsic_fallback_enabled_from(Some("llvm"), None));
        assert!(llvm_intrinsic_fallback_enabled_from(Some("LLVM"), None));
        assert!(llvm_intrinsic_fallback_enabled_from(Some("  LlVm \n"), None));
        assert!(llvm_intrinsic_fallback_enabled_from(Some("1"), None));
        assert!(llvm_intrinsic_fallback_enabled_from(Some(" 1 "), None));

        // WHIZZLER_STRICT="" and "0" are off; anything else overrides fallback.
        assert!(llvm_intrinsic_fallback_enabled_from(Some("llvm"), Some("")));
        assert!(llvm_intrinsic_fallback_enabled_from(Some("llvm"), Some("0")));
        assert!(!llvm_intrinsic_fallback_enabled_from(Some("llvm"), Some("1")));
        assert!(!llvm_intrinsic_fallback_enabled_from(Some("1"), Some("1")));
        assert!(!llvm_intrinsic_fallback_enabled_from(
            Some("llvm"),
            Some("false")
        ));
    }

    #[test]
    fn matches_llvm_name_avoids_prefix_collisions() {
        assert!(matches_llvm_name("llvm.round.f32", "llvm.round"));
        assert!(!matches_llvm_name("llvm.roundeven.f32", "llvm.round"));
        assert!(matches_llvm_name("llvm.exp.f64", "llvm.exp"));
        assert!(!matches_llvm_name("llvm.exp2.f64", "llvm.exp"));
        assert!(matches_llvm_name("llvm.expect.i1", "llvm.expect"));
        assert!(matches_llvm_name(
            "llvm.expect.with.probability.i1",
            "llvm.expect"
        ));
        assert!(matches_llvm_name("llvm.donothing", "llvm.donothing"));
    }

    #[test]
    fn const_int_val_and_prefetch_aux_read_nonzero_pool_index_and_reject_params() {
        use wz_ir::{CallingConv, ModuleBuilder};
        use wz_target::TargetSpec;

        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").expect("parse target");
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "prefetch_const_test",
            vec![TypeId::PTR, TypeId::I32, TypeId::I32],
            vec![],
            CallingConv::Rust,
        );
        let (p_ptr, p_rw, p_loc, c_dummy, c_rw_write, c_loc_t1, c_loc_t2, c_cache_data, c_zero, zext_loc);
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            p_ptr = fb.param(0);
            p_rw = fb.param(1);
            p_loc = fb.param(2);
            // Put `c_dummy` (0) at `aux_consts[0]` so reading `inst.aux` (0) instead of
            // `inst.ops_start` would return 0 for every subsequent constant.
            c_dummy = fb.const_int(TypeId::I32, 0);
            c_rw_write = fb.const_int(TypeId::I32, 1);
            c_loc_t1 = fb.const_int(TypeId::I32, 2);
            c_loc_t2 = fb.const_int(TypeId::I32, 1);
            c_cache_data = fb.const_int(TypeId::I32, 1);
            c_zero = fb.const_zero(TypeId::I32);
            zext_loc = fb.cast(Opcode::ZExt, c_loc_t1, TypeId::I64);
            fb.ret(&[]);
            fb.finish();
        }
        let m = mb.finish();
        let f = m.defined_func(fid).expect("defined func");

        // Function parameters must never be misread as `insts[param_idx]`.
        assert_eq!(const_int_val(f, p_ptr), None);
        assert_eq!(const_int_val(f, p_rw), None);
        assert_eq!(const_int_val(f, p_loc), None);

        // Non-zero `aux_consts` indices and cast wrappers decode accurately.
        assert_eq!(const_int_val(f, c_dummy), Some(0));
        assert_eq!(const_int_val(f, c_rw_write), Some(1));
        assert_eq!(const_int_val(f, c_loc_t1), Some(2));
        assert_eq!(const_int_val(f, c_loc_t2), Some(1));
        assert_eq!(const_int_val(f, c_zero), Some(0));
        assert_eq!(const_int_val(f, zext_loc), Some(2));

        // 4-arg `llvm.prefetch.p0(ptr, rw=1, locality=2, cache=1)` -> `1 | (2 << 1) = 5`.
        assert_eq!(
            decode_prefetch_aux(
                f,
                "llvm.prefetch.p0",
                &[p_ptr, c_rw_write, c_loc_t1, c_cache_data]
            ),
            1 | (2 << 1)
        );
        // 2-arg `llvm.x86.sse.prefetch(ptr, sel=1)` -> `0 | (1 << 1) = 2`.
        assert_eq!(
            decode_prefetch_aux(f, "llvm.x86.sse.prefetch", &[p_ptr, c_loc_t2]),
            1 << 1
        );
        // Non-constant parameter `rw`/`locality` safely fall back to `(rw=0, locality=3)`.
        assert_eq!(
            decode_prefetch_aux(f, "llvm.prefetch.p0", &[p_ptr, p_rw, p_loc, c_cache_data]),
            3 << 1
        );
    }

    #[test]
    fn llvm_target_arch_mismatch_gates_foreign_arch_intrinsics() {
        assert!(!is_llvm_target_arch_mismatch("x86_64", "llvm.x86.rdtsc"));
        assert!(is_llvm_target_arch_mismatch(
            "x86_64",
            "llvm.aarch64.neon.saddlv.i32.v8i16"
        ));
        assert!(!is_llvm_target_arch_mismatch(
            "aarch64",
            "llvm.aarch64.neon.saddlv.i32.v8i16"
        ));
        assert!(is_llvm_target_arch_mismatch("aarch64", "llvm.x86.rdtsc"));
        assert!(!is_llvm_target_arch_mismatch("x86_64", "llvm.sadd.sat.i32"));
        assert!(!is_llvm_target_arch_mismatch("aarch64", "llvm.roundeven.f64"));
    }
}
