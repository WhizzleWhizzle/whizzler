//! Common `llvm.*` intrinsic lowering and fail-closed diagnostics shared
//! between `intrinsics::codegen_llvm_intrinsic_call` and
//! `builder::try_lower_llvm_link_name_call`.

use rustc_abi::{Align, Size};
use rustc_codegen_ssa::traits::{BuilderMethods, ConstCodegenMethods};
use rustc_middle::ty::layout::HasTyCtxt;

use wz_ir::{
    AsmData, AsmOperandKind, AsmOptions, AtomicOrder, ICmpPred, InstFlags, LaneType, Opcode,
    TrapCode, TypeId, ValueId, VecWidth,
};

use crate::builder::WzBuilder;
use crate::intrinsics::{emit_copysign, emit_ieee_min_max, emit_libm_call};
use crate::repr::{WzType, WzValue};
use crate::simd::emit_scalar_saturating;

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

/// Lowers common `llvm.*` intrinsics shared between `codegen_llvm_intrinsic_call`
/// and `builder::try_lower_llvm_link_name_call` (e.g. `extern "C" { #[link_name = "llvm.*"] }`).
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

        let c_slot = bx.alloca(Size::from_bytes(4), Align::FOUR);
        let d_slot = bx.alloca(Size::from_bytes(8), Align::EIGHT);
        let i_slot = bx.alloca(Size::from_bytes(4), Align::FOUR);
        bx.store(bx.ssa(crc_init, TypeId::I32), c_slot, Align::FOUR);
        bx.store(bx.ssa(data_init, TypeId::I64), d_slot, Align::EIGHT);
        let cnt0 = bx.const_i32(nbits as i32);
        bx.store(cnt0, i_slot, Align::FOUR);

        let hdr_bb = bx.append_sibling_block("crc32_hdr");
        let body_bb = bx.append_sibling_block("crc32_body");
        let done_bb = bx.append_sibling_block("crc32_done");
        bx.br(hdr_bb);

        bx.switch_to_block(hdr_bb);
        let cur_i_w = bx.load(WzType::Ir(TypeId::I32), i_slot, Align::FOUR);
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
        let cur_c_w = bx.load(WzType::Ir(TypeId::I32), c_slot, Align::FOUR);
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
        bx.store(bx.ssa(next_c, TypeId::I32), c_slot, Align::FOUR);
        bx.store(bx.ssa(next_d, TypeId::I64), d_slot, Align::EIGHT);
        bx.store(bx.ssa(next_i, TypeId::I32), i_slot, Align::FOUR);
        bx.br(hdr_bb);

        bx.switch_to_block(done_bb);
        let res = bx.load(WzType::Ir(TypeId::I32), c_slot, Align::FOUR);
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

    // ---- No-ops, optimization hints, lifetimes, and invariant markers ----
    if matches_llvm_name(sym_name, "llvm.prefetch")
        || matches_llvm_name(sym_name, "llvm.x86.sse.prefetch")
        || matches_llvm_name(sym_name, "llvm.assume")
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

    // ---- Scalar IEEE-754 floating-point math (`F32` / `F64`) ----
    if matches!(t, TypeId::F32 | TypeId::F64) {
        let is_f32 = t == TypeId::F32;
        if ir_args.len() == 1 {
            let a = bx.coerce_ir_value(ir_args[0], t);
            if let Some(op) = if matches_llvm_name(sym_name, "llvm.fabs") {
                Some(Opcode::FAbs)
            } else if matches_llvm_name(sym_name, "llvm.sqrt") {
                Some(Opcode::FSqrt)
            } else if matches_llvm_name(sym_name, "llvm.floor") {
                Some(Opcode::FFloor)
            } else if matches_llvm_name(sym_name, "llvm.ceil") {
                Some(Opcode::FCeil)
            } else if matches_llvm_name(sym_name, "llvm.trunc") {
                Some(Opcode::FTrunc)
            } else if matches_llvm_name(sym_name, "llvm.round") {
                Some(Opcode::FRound)
            } else {
                None
            } {
                let r = bx.emit_inst(op, t, &[a.raw()], 0, InstFlags::NONE);
                return Some(CommonLlvmResult::Value(bx.ssa(r, t)));
            }
            let libm_sym = if matches_llvm_name(sym_name, "llvm.roundeven")
                || matches_llvm_name(sym_name, "llvm.rint")
                || matches_llvm_name(sym_name, "llvm.nearbyint")
            {
                Some(if is_f32 { "rintf" } else { "rint" })
            } else if matches_llvm_name(sym_name, "llvm.sin") {
                Some(if is_f32 { "sinf" } else { "sin" })
            } else if matches_llvm_name(sym_name, "llvm.cos") {
                Some(if is_f32 { "cosf" } else { "cos" })
            } else if matches_llvm_name(sym_name, "llvm.exp") {
                Some(if is_f32 { "expf" } else { "exp" })
            } else if matches_llvm_name(sym_name, "llvm.exp2") {
                Some(if is_f32 { "exp2f" } else { "exp2" })
            } else if matches_llvm_name(sym_name, "llvm.log") {
                Some(if is_f32 { "logf" } else { "log" })
            } else if matches_llvm_name(sym_name, "llvm.log10") {
                Some(if is_f32 { "log10f" } else { "log10" })
            } else if matches_llvm_name(sym_name, "llvm.log2") {
                Some(if is_f32 { "log2f" } else { "log2" })
            } else {
                None
            };
            if let Some(c_sym) = libm_sym {
                return Some(CommonLlvmResult::Value(emit_libm_call(
                    bx,
                    c_sym,
                    &[t],
                    t,
                    &[a],
                )));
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
                let r = bx.emit_inst(Opcode::FMin, t, &[a.raw(), b.raw()], 0, InstFlags::NONE);
                return Some(CommonLlvmResult::Value(bx.ssa(r, t)));
            }
            if matches_llvm_name(sym_name, "llvm.maxnum") {
                let a = bx.coerce_ir_value(ir_args[0], t);
                let b = bx.coerce_ir_value(ir_args[1], t);
                let r = bx.emit_inst(Opcode::FMax, t, &[a.raw(), b.raw()], 0, InstFlags::NONE);
                return Some(CommonLlvmResult::Value(bx.ssa(r, t)));
            }
            if matches_llvm_name(sym_name, "llvm.minimum")
                || matches_llvm_name(sym_name, "llvm.maximum")
            {
                let ity = if is_f32 { TypeId::I32 } else { TypeId::I64 };
                let a = bx.coerce_ir_value(ir_args[0], t);
                let b = bx.coerce_ir_value(ir_args[1], t);
                let is_max = matches_llvm_name(sym_name, "llvm.maximum");
                let r = emit_ieee_min_max(bx, a, b, t, ity, is_max);
                return Some(CommonLlvmResult::Value(bx.ssa(r, t)));
            }
            if matches_llvm_name(sym_name, "llvm.pow") {
                let a = bx.coerce_ir_value(ir_args[0], t);
                let b = bx.coerce_ir_value(ir_args[1], t);
                let c_sym = if is_f32 { "powf" } else { "pow" };
                return Some(CommonLlvmResult::Value(emit_libm_call(
                    bx,
                    c_sym,
                    &[t, t],
                    t,
                    &[a, b],
                )));
            }
            if matches_llvm_name(sym_name, "llvm.powi") {
                let a = bx.coerce_ir_value(ir_args[0], t);
                let exp = bx.coerce_ir_value(ir_args[1], TypeId::I32);
                let c_sym = if is_f32 { "__powisf2" } else { "__powidf2" };
                return Some(CommonLlvmResult::Value(emit_libm_call(
                    bx,
                    c_sym,
                    &[t, TypeId::I32],
                    t,
                    &[a, exp],
                )));
            }
        }
        if ir_args.len() == 3
            && (matches_llvm_name(sym_name, "llvm.fma")
                || matches_llvm_name(sym_name, "llvm.fmuladd"))
        {
            let a = bx.coerce_ir_value(ir_args[0], t);
            let b = bx.coerce_ir_value(ir_args[1], t);
            let c = bx.coerce_ir_value(ir_args[2], t);
            let r = bx.emit_inst(
                Opcode::Fma,
                t,
                &[a.raw(), b.raw(), c.raw()],
                0,
                InstFlags::NONE,
            );
            return Some(CommonLlvmResult::Value(bx.ssa(r, t)));
        }
    }

    None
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
}
