//! Entry point, shared helpers, and 100% non-SVE `stdarch` coverage gate for
//! table-driven lowering of `llvm.aarch64.*` intrinsics.
//!
//! SVE/SVE2 (`llvm.aarch64.sve.*`) is intentionally excluded so it fails closed
//! cleanly on non-SVE targets such as Apple Silicon.

#[path = "aarch64_f16.rs"]
pub(crate) mod f16_round;
#[path = "aarch64_neon_arith.rs"]
mod neon_arith;
#[path = "aarch64_neon_fp.rs"]
mod neon_fp;
#[path = "aarch64_neon_mem.rs"]
mod neon_mem;
#[path = "aarch64_sys.rs"]
mod sys;

use rustc_codegen_ssa::mir::operand::{OperandRef, OperandValue};
use rustc_codegen_ssa::traits::{BuilderMethods, LayoutTypeCodegenMethods};
use wz_ir::{AsmData, AsmOperandKind, AsmOptions, GlobalRef, InstFlags, Opcode, TypeId, ValueId};

use crate::builder::WzBuilder;
use crate::repr::{AggTypeDef, ConstDef, WzType, WzValue};
use crate::simd::{SimdShape, eval_ssa_const_u128, read_simd_val, wrap_vec_asm_result};

/// Parsed NEON vector shape derived from an LLVM intrinsic suffix (e.g. `v16i8`, `v4f16`).
#[derive(Clone, Copy, Debug)]
pub(super) struct NeonVecShape {
    pub arr: &'static str,
    pub asm_ty: TypeId,
    pub elem_bits: u8,
}

pub(super) fn parse_neon_vec_suffix(s: &str) -> Option<NeonVecShape> {
    let (arr, asm_ty, elem_bits) = match s {
        "v8i8" => ("8b", TypeId::I64, 8),
        "v16i8" => ("16b", TypeId::V128_I8, 8),
        "v4i16" => ("4h", TypeId::I64, 16),
        "v8i16" => ("8h", TypeId::V128_I16, 16),
        "v2i32" => ("2s", TypeId::I64, 32),
        "v4i32" => ("4s", TypeId::V128_I32, 32),
        "v1i64" => ("1d", TypeId::I64, 64),
        "v2i64" => ("2d", TypeId::V128_I64, 64),
        "v4f16" => ("4h", TypeId::I64, 16),
        // `wz-arm64` represents 128-bit FP16 registers as `V128_I16` in `InlineAsm`.
        "v8f16" => ("8h", TypeId::V128_I16, 16),
        "v2f32" => ("2s", TypeId::I64, 32),
        "v4f32" => ("4s", TypeId::V128_F32, 32),
        "v1f64" => ("1d", TypeId::I64, 64),
        "v2f64" => ("2d", TypeId::V128_F64, 64),
        _ => return None,
    };
    Some(NeonVecShape {
        arr,
        asm_ty,
        elem_bits,
    })
}

#[inline]
pub(super) fn pure_opts() -> AsmOptions {
    AsmOptions {
        pure_asm: true,
        nomem: true,
        nostack: true,
        preserves_flags: true,
        ..AsmOptions::default()
    }
}

#[inline]
pub(super) fn mem_read_opts() -> AsmOptions {
    AsmOptions {
        pure_asm: false,
        nomem: false,
        readonly: true,
        nostack: true,
        preserves_flags: true,
        ..AsmOptions::default()
    }
}

#[inline]
pub(super) fn mem_write_opts() -> AsmOptions {
    AsmOptions {
        pure_asm: false,
        nomem: false,
        readonly: false,
        nostack: true,
        preserves_flags: true,
        ..AsmOptions::default()
    }
}

/// Reads a SIMD or scalar operand into a `ValueId` whose `wz-ir` type is `target_ir`.
pub(super) fn read_asm_val<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    op: OperandRef<'tcx, WzValue>,
    target_ir: TypeId,
) -> ValueId {
    let raw = if let Some(shape) = SimdShape::from_layout(bx, op.layout) {
        read_simd_val(bx, op, shape)
    } else {
        match op.val {
            OperandValue::Immediate(v) => v,
            OperandValue::Ref(pv) => {
                let ty = bx.cx().immediate_backend_type(op.layout);
                bx.load(ty, pv.llval, pv.align)
            }
            OperandValue::ZeroSized | OperandValue::Pair(_, _) => WzValue::Zst,
        }
    };
    let val = bx.ensure_scalar(raw, target_ir);
    coerce_asm_ir(bx, val, target_ir)
}

fn coerce_asm_ir(bx: &mut WzBuilder<'_, '_>, val: ValueId, target_ir: TypeId) -> ValueId {
    let cur = bx.ir_value_type(val);
    if cur == target_ir {
        return val;
    }
    if cur.byte_size(8) == target_ir.byte_size(8)
        && (cur.is_vec() || target_ir.is_vec() || cur.is_float() != target_ir.is_float())
    {
        return bx.emit_inst(Opcode::Bitcast, target_ir, &[val.raw()], 0, InstFlags::NONE);
    }
    bx.coerce_ir_value(val, target_ir)
}

/// Wraps a single `InlineAsm` result back into `ret_ty` (handling `V128_F16`,
/// `SoftVec`, bitcast mismatches, and integer coercions).
pub(super) fn wrap_asm_ret(
    bx: &mut WzBuilder<'_, '_>,
    val: ValueId,
    asm_ty: TypeId,
    ret_ty: WzType,
) -> WzValue {
    if ret_ty == WzType::Ir(asm_ty) {
        return bx.ssa(val, asm_ty);
    }
    if let WzType::Ir(dst_ir) = ret_ty {
        let converted = coerce_asm_ir(bx, val, dst_ir);
        return bx.ssa(converted, dst_ir);
    }
    wrap_vec_asm_result(bx, val, asm_ty, ret_ty)
}

/// Packs 2–4 vector results (from `ld2`/`ld3`/`ld4`/`ld*r`/`ld*lane`) into an
/// aggregate `WzValue::Agg` whose type (`AggTypeDef::Array` or `ScalarPair`)
/// stores every register cleanly in `store_value_with_flags` and `extract_value`.
pub(super) fn pack_multi_vec_ret(
    bx: &mut WzBuilder<'_, '_>,
    vals: Vec<ValueId>,
    asm_ty: TypeId,
    ret_ty: WzType,
) -> WzValue {
    if let WzType::Ir(pair_ty) = ret_ty
        && let Some((t0, t1)) = pair_ty.pair_elements()
        && vals.len() == 2
    {
        let e0 = coerce_asm_ir(bx, vals[0], t0);
        let e1 = coerce_asm_ir(bx, vals[1], t1);
        return bx
            .cx()
            .state
            .borrow_mut()
            .intern_agg_val(ret_ty, vec![bx.ssa(e0, t0), bx.ssa(e1, t1)]);
    }
    let arr_ty = bx.cx().state.borrow_mut().intern_agg_type(AggTypeDef::Array {
        elem: WzType::Ir(asm_ty),
        count: vals.len() as u64,
    });
    let elems: Vec<WzValue> = vals.into_iter().map(|v| bx.ssa(v, asm_ty)).collect();
    bx.cx().state.borrow_mut().intern_agg_val(arr_ty, elems)
}

/// Extracts a compile-time constant integer from either a scalar immediate/SSA
/// constant OR lane 0 of a constant SIMD vector (used by `sqshlu`).
pub(super) fn extract_const_imm<'a, 'tcx>(
    bx: &WzBuilder<'a, 'tcx>,
    op: OperandRef<'tcx, WzValue>,
) -> Option<i64> {
    match op.val {
        OperandValue::Immediate(v) => extract_const_from_wz_val(bx, v),
        OperandValue::Ref(pv) => {
            if let WzValue::Const(cid) = pv.llval {
                let st = bx.cx().state.borrow();
                if let ConstDef::GlobalAddr {
                    gref: GlobalRef::Data(did),
                    offset,
                } = st.consts[cid.0 as usize]
                    && let Some(data) = st.module.data_objects.get(did.index())
                {
                    let off = usize::try_from(offset).ok()?;
                    let elem_bytes = SimdShape::from_layout(bx, op.layout)
                        .map(|s| s.elem_bytes() as usize)
                        .unwrap_or_else(|| op.layout.size.bytes() as usize)
                        .clamp(1, 8);
                    let slice = data.bytes.get(off..off + elem_bytes)?;
                    return Some(read_le_signed(slice));
                }
            }
            None
        }
        _ => None,
    }
}

fn extract_const_from_wz_val(bx: &WzBuilder<'_, '_>, v: WzValue) -> Option<i64> {
    match v {
        WzValue::Const(cid) => {
            let def = bx.cx().state.borrow().consts[cid.0 as usize].clone();
            match def {
                ConstDef::Int { bits, ty } => {
                    let w = ty.int_bits().unwrap_or(64).min(64);
                    let sh = 64 - w;
                    Some(((bits as u64) << sh) as i64 >> sh)
                }
                ConstDef::Zero(_) => Some(0),
                ConstDef::Vec { ty, payload } => {
                    let elem_bytes = ty
                        .vec_info()
                        .map(|(_, l, _)| l.bytes() as usize)
                        .unwrap_or(1)
                        .clamp(1, 8);
                    Some(read_le_signed(&payload.0[..elem_bytes]))
                }
                ConstDef::SoftVec { elems, .. } => {
                    elems.first().and_then(|&e| extract_const_from_wz_val(bx, e))
                }
                _ => None,
            }
        }
        WzValue::Agg(aid) => {
            let first = bx.cx().state.borrow().agg_vals[aid.0 as usize]
                .elems
                .first()
                .copied()?;
            extract_const_from_wz_val(bx, first)
        }
        WzValue::Ssa { func, val, .. } => {
            let st = bx.cx().state.borrow();
            let f = st.module.defined_func(func)?;
            if let Some(u) = eval_ssa_const_u128(f, val, 12) {
                return Some(u as i64);
            }
            let meta = f.value_meta(val)?;
            if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
                return None;
            }
            let inst = f.insts.get(meta.def as usize)?;
            match inst.op {
                Opcode::ConstVec => {
                    let wz_ir::ConstData::Vec { ref bytes, .. } = f.aux_consts[inst.ops_start as usize]
                    else {
                        return None;
                    };
                    let elem_bytes = meta
                        .ty
                        .vec_info()
                        .map(|(_, l, _)| l.bytes() as usize)
                        .unwrap_or(1)
                        .clamp(1, 8);
                    Some(read_le_signed(&bytes[..elem_bytes.min(bytes.len())]))
                }
                Opcode::VecSplat => {
                    let lane = ValueId::new(*f.inst_raw_operands(inst).first()?);
                    eval_ssa_const_u128(f, lane, 10).map(|u| u as i64)
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn read_le_signed(bytes: &[u8]) -> i64 {
    let mut raw = 0u64;
    for (i, &b) in bytes.iter().take(8).enumerate() {
        raw |= u64::from(b) << (i * 8);
    }
    let sh = 64 - (bytes.len().clamp(1, 8) * 8);
    ((raw << sh) as i64) >> sh
}

pub(super) fn emit_fixed_asm(
    bx: &mut WzBuilder<'_, '_>,
    template: String,
    operands: Vec<AsmOperandKind>,
    out_ty: TypeId,
    options: AsmOptions,
) -> Option<ValueId> {
    bx.emit_inline_asm(
        out_ty,
        AsmData {
            template,
            operands,
            clobbers: Vec::new(),
            options,
        },
    )
}

/// Use only target-wide permissions here. In particular, SHA2 or NEON alone
/// does not imply PMULL. Rust groups the polynomial instruction with `aes`.
pub(crate) fn native_pmull64(
    bx: &mut WzBuilder<'_, '_>,
    a: ValueId,
    b: ValueId,
) -> Option<WzValue> {
    if bx.cx.target.arch != wz_target::Arch::AArch64
        || !bx.cx.tcx.sess.internal_target_features.iter().any(|f| f.as_str() == "aes")
    {
        return None;
    }
    let ty = TypeId::V128_I64;
    let product = emit_fixed_asm(
        bx,
        "pmull v0.1q, v1.1d, v2.1d".into(),
        vec![
            AsmOperandKind::LateOut { constraint: "v0".into(), ty },
            AsmOperandKind::In { constraint: "v1".into(), value: a },
            AsmOperandKind::In { constraint: "v2".into(), value: b },
        ],
        ty,
        pure_opts(),
    )?;
    Some(wrap_asm_ret(bx, product, ty, WzType::Ir(TypeId::I128)))
}

/// `mnemonic` comes from the eight exact matches in the CRC intrinsic table.
/// Keep the input and output registers allocatable for chains of CRC updates.
pub(crate) fn native_crc32(
    bx: &mut WzBuilder<'_, '_>,
    mnemonic: &str,
    crc: ValueId,
    data: ValueId,
    wide: bool,
) -> Option<WzValue> {
    if !matches!(bx.cx.target.features, wz_target::CpuFeatures::AArch64(f) if f.crc) {
        return None;
    }
    let width = if wide { 'x' } else { 'w' };
    let result = emit_fixed_asm(
        bx,
        format!("{mnemonic} ${{0:w}}, ${{1:w}}, ${{2:{width}}}"),
        vec![
            AsmOperandKind::LateOut { constraint: "reg".into(), ty: TypeId::I32 },
            AsmOperandKind::In { constraint: "reg".into(), value: crc },
            AsmOperandKind::In { constraint: "reg".into(), value: data },
        ],
        TypeId::I32,
        pure_opts(),
    )?;
    Some(bx.ssa(result, TypeId::I32))
}

pub(super) fn emit_fixed_asm_void(
    bx: &mut WzBuilder<'_, '_>,
    template: String,
    operands: Vec<AsmOperandKind>,
    options: AsmOptions,
) {
    let _ = bx.emit_inline_asm(
        TypeId::VOID,
        AsmData {
            template,
            operands,
            clobbers: Vec::new(),
            options,
        },
    );
}

pub(super) fn emit_fixed_asm_multi(
    bx: &mut WzBuilder<'_, '_>,
    template: String,
    operands: Vec<AsmOperandKind>,
    out_tys: &[TypeId],
    options: AsmOptions,
) -> Option<Vec<ValueId>> {
    let tok = bx.emit_inline_asm(
        TypeId::TOKEN,
        AsmData {
            template,
            operands,
            clobbers: Vec::new(),
            options,
        },
    )?;
    let mut outs = Vec::with_capacity(out_tys.len());
    for (i, &ty) in out_tys.iter().enumerate() {
        let v = bx.emit_inst(
            Opcode::ExtractResult,
            ty,
            &[tok.raw()],
            i as u16,
            InstFlags::NONE,
        );
        outs.push(v);
    }
    Some(outs)
}

/// Lowers `llvm.nearbyint.{f16,v4f16,v8f16}`, `llvm.roundeven.{f16,v4f16,v8f16}`,
/// and `llvm.rint.{f16,v4f16,v8f16}` (dispatched from `vendor_intrinsics::try_lower_table_vendor_intrinsic`).
pub(super) fn try_lower_f16_round<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    llvm_name: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    f16_round::try_lower(bx, llvm_name, args, ret_ty)
}

/// Top-level router for non-SVE `llvm.aarch64.*` intrinsics.
pub(crate) fn try_lower<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    llvm_name: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    if bx.cx().target.arch != wz_target::Arch::AArch64
        || !llvm_name.starts_with("llvm.aarch64.")
        || llvm_name.starts_with("llvm.aarch64.sve.")
    {
        return None;
    }
    if let Some(v) = f16_round::try_lower(bx, llvm_name, args, ret_ty) {
        return Some(v);
    }
    if let Some(v) = neon_arith::try_lower(bx, llvm_name, args, ret_ty) {
        return Some(v);
    }
    if let Some(v) = neon_fp::try_lower(bx, llvm_name, args, ret_ty) {
        return Some(v);
    }
    if let Some(v) = neon_mem::try_lower(bx, llvm_name, args, ret_ty) {
        return Some(v);
    }
    sys::try_lower(bx, llvm_name, args, ret_ty)
}

/// Returns `true` if `llvm_name` is handled by either the base `wz-mir`
/// lowerers (`llvm_intrinsics.rs` / `simd.rs`) or the table-driven `aarch64`
/// submodules. SVE/SVE2 intrinsics always return `false`.
#[cfg(test)]
fn is_handled_aarch64_intrinsic(llvm_name: &str) -> bool {
    if !llvm_name.starts_with("llvm.aarch64.") || llvm_name.starts_with("llvm.aarch64.sve.") {
        return false;
    }
    // Base `llvm_intrinsics.rs` & `simd.rs` handlers (barriers, hints, CRC32, AES/SHA1/SHA256/SHA512)
    let handled_by_base = matches!(
        llvm_name,
        "llvm.aarch64.dmb"
            | "llvm.aarch64.dsb"
            | "llvm.aarch64.isb"
            | "llvm.aarch64.hint"
            | "llvm.aarch64.crc32b"
            | "llvm.aarch64.crc32h"
            | "llvm.aarch64.crc32w"
            | "llvm.aarch64.crc32x"
            | "llvm.aarch64.crc32cb"
            | "llvm.aarch64.crc32ch"
            | "llvm.aarch64.crc32cw"
            | "llvm.aarch64.crc32cx"
            | "llvm.aarch64.crypto.aese"
            | "llvm.aarch64.crypto.aesd"
            | "llvm.aarch64.crypto.aesmc"
            | "llvm.aarch64.crypto.aesimc"
            | "llvm.aarch64.crypto.sha1c"
            | "llvm.aarch64.crypto.sha1h"
            | "llvm.aarch64.crypto.sha1m"
            | "llvm.aarch64.crypto.sha1p"
            | "llvm.aarch64.crypto.sha1su0"
            | "llvm.aarch64.crypto.sha1su1"
            | "llvm.aarch64.crypto.sha256h"
            | "llvm.aarch64.crypto.sha256h2"
            | "llvm.aarch64.crypto.sha256su0"
            | "llvm.aarch64.crypto.sha256su1"
            | "llvm.aarch64.crypto.sha512h"
            | "llvm.aarch64.crypto.sha512h2"
            | "llvm.aarch64.crypto.sha512su0"
            | "llvm.aarch64.crypto.sha512su1"
            | "llvm.aarch64.neon.pmull64"
    );
    handled_by_base
        || f16_round::matches(llvm_name)
        || neon_arith::matches(llvm_name)
        || neon_fp::matches(llvm_name)
        || neon_mem::matches(llvm_name)
        || sys::matches(llvm_name)
}

#[cfg(test)]
mod tests {
    use super::is_handled_aarch64_intrinsic;
    use std::collections::BTreeSet;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    fn collect_stdarch_non_sve_aarch64(root: &Path, out: &mut BTreeSet<String>) {
        let Ok(entries) = std::fs::read_dir(root) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                if matches!(
                    path.file_name().and_then(|n| n.to_str()),
                    Some("sve" | "sve2")
                ) {
                    continue;
                }
                collect_stdarch_non_sve_aarch64(&path, out);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs")
                && let Ok(src) = std::fs::read_to_string(&path)
            {
                let mut rest = src.as_str();
                while let Some(pos) = rest.find("link_name") {
                    rest = &rest[pos + "link_name".len()..];
                    let trimmed = rest.trim_start();
                    let Some(after_eq) = trimmed.strip_prefix('=') else {
                        continue;
                    };
                    let after_eq = after_eq.trim_start();
                    let Some(after_q) = after_eq.strip_prefix('"') else {
                        continue;
                    };
                    let Some(end_q) = after_q.find('"') else {
                        continue;
                    };
                    let name = &after_q[..end_q];
                    if name.starts_with("llvm.aarch64.") && !name.starts_with("llvm.aarch64.sve.") {
                        out.insert(name.to_owned());
                    }
                    rest = &after_q[end_q + 1..];
                }
            }
        }
    }

    #[test]
    fn covers_100_percent_of_stdarch_non_sve_aarch64_intrinsics() {
        let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_owned());
        let out = Command::new(&rustc)
            .args(["--print", "sysroot"])
            .output()
            .expect("failed to query rustc sysroot");
        assert!(out.status.success(), "rustc --print sysroot failed");
        let sysroot = String::from_utf8(out.stdout).unwrap().trim().to_owned();
        let stdarch_base = PathBuf::from(&sysroot)
            .join("lib/rustlib/src/rust/library/stdarch/crates/core_arch/src");
        assert!(
            stdarch_base.is_dir(),
            "stdarch source tree not found at {}",
            stdarch_base.display()
        );

        let mut decls = BTreeSet::new();
        collect_stdarch_non_sve_aarch64(&stdarch_base.join("aarch64"), &mut decls);
        collect_stdarch_non_sve_aarch64(&stdarch_base.join("arm_shared"), &mut decls);
        assert!(
            decls.len() >= 900,
            "expected >= 900 non-SVE llvm.aarch64.* declarations, found {}",
            decls.len()
        );

        let uncovered: Vec<&String> = decls
            .iter()
            .filter(|name| !is_handled_aarch64_intrinsic(name))
            .collect();
        assert!(
            uncovered.is_empty(),
            "uncovered non-SVE llvm.aarch64.* intrinsics ({} of {}): {uncovered:#?}",
            uncovered.len(),
            decls.len()
        );

        // SVE / SVE2 must remain uncovered so they fail closed cleanly on Apple Silicon.
        assert!(!is_handled_aarch64_intrinsic("llvm.aarch64.sve.add.nxv4i32"));
        assert!(!is_handled_aarch64_intrinsic("llvm.aarch64.sve.ld1.nxv16i8"));
        assert!(!is_handled_aarch64_intrinsic("llvm.aarch64.sve.cntb"));
    }
}
