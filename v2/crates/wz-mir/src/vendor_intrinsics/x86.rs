//! Entry point and shared helpers for table-driven lowering of ALL non-AVX512/AMX
//! SSE–AVX2, crypto, and scalar `llvm.x86.*` intrinsics (`TS-1564`).

#[path = "x86_crypto_sys.rs"]
mod x86_crypto_sys;
#[path = "x86_sse_avx.rs"]
mod x86_sse_avx;

use rustc_codegen_ssa::mir::operand::{OperandRef, OperandValue};
use rustc_codegen_ssa::traits::BuilderMethods;
use wz_ir::{AsmData, AsmOperandKind, AsmOptions, Opcode, TypeId, ValueId, VecWidth};

use crate::builder::WzBuilder;
use crate::repr::{ConstDef, WzType, WzValue};

/// Dispatches SSE–AVX2, crypto, and scalar `llvm.x86.*` intrinsics.
///
/// AVX-512 (`llvm.x86.avx512.*`) and AMX (`llvm.x86.tile*`) intentionally return `None`
/// so they fail closed cleanly until opmask/tile register backends exist.
pub(crate) fn try_lower<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    llvm_name: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    if bx.cx().target.arch != wz_target::Arch::X86_64 {
        return None;
    }
    if llvm_name.starts_with("llvm.x86.avx512.") || llvm_name.starts_with("llvm.x86.tile") {
        return None;
    }
    if let Some(v) = x86_sse_avx::try_lower(bx, llvm_name, args, ret_ty) {
        return Some(v);
    }
    x86_crypto_sys::try_lower(bx, llvm_name, args, ret_ty)
}

/// Returns `true` if `llvm_name` is handled by this table-driven `vendor_intrinsics::x86` router.
#[cfg(test)]
pub(crate) fn is_table_covered(llvm_name: &str) -> bool {
    if llvm_name.starts_with("llvm.x86.avx512.") || llvm_name.starts_with("llvm.x86.tile") {
        return false;
    }
    x86_sse_avx::is_handled(llvm_name) || x86_crypto_sys::is_handled(llvm_name)
}

pub(super) fn reg_constraint_for_vec(ty: TypeId) -> &'static str {
    match ty.vec_info().map(|(w, _, _)| w) {
        Some(VecWidth::V256) => "ymm_reg",
        Some(VecWidth::V512) => "zmm_reg",
        _ => "xmm_reg",
    }
}

pub(super) fn pure_nomem_opts() -> AsmOptions {
    AsmOptions {
        pure_asm: true,
        nomem: true,
        nostack: true,
        preserves_flags: true,
        ..AsmOptions::default()
    }
}

pub(super) fn side_effect_opts(preserves_flags: bool) -> AsmOptions {
    AsmOptions {
        pure_asm: false,
        nomem: false,
        nostack: true,
        preserves_flags,
        ..AsmOptions::default()
    }
}

pub(super) fn read_ir_arg<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    arg: OperandRef<'tcx, WzValue>,
    ir_ty: TypeId,
) -> ValueId {
    let raw = match arg.val {
        OperandValue::Immediate(v) => v,
        OperandValue::Ref(pv) => bx.load(WzType::Ir(ir_ty), pv.llval, pv.align),
        OperandValue::Pair(a, _) => a,
        OperandValue::ZeroSized => WzValue::Zst,
    };
    bx.ensure_scalar(raw, ir_ty)
}

fn eval_const_int_ssa(f: &wz_ir::Function, val: ValueId, depth: u8) -> Option<u128> {
    if depth == 0 {
        return None;
    }
    let meta = f.value_meta(val)?;
    let inst = f.insts.get(meta.def as usize)?;
    let ops = f.inst_raw_operands(inst);
    match inst.op {
        Opcode::ConstInt => f.aux_consts.get(inst.aux as usize).and_then(|c| match *c {
            wz_ir::ConstData::Int(v) => Some(v),
            _ => None,
        }),
        Opcode::ConstZero => Some(0),
        Opcode::ZExt | Opcode::SExt | Opcode::Trunc | Opcode::Bitcast if !ops.is_empty() => {
            eval_const_int_ssa(f, ValueId::new(ops[0]), depth - 1)
        }
        _ => None,
    }
}

fn read_const_u128<'a, 'tcx>(
    bx: &WzBuilder<'a, 'tcx>,
    arg: OperandRef<'tcx, WzValue>,
) -> Option<u128> {
    match arg.val {
        OperandValue::Immediate(WzValue::Const(cid)) => {
            match bx.cx().state.borrow().consts[cid.0 as usize] {
                ConstDef::Int { bits, .. } => Some(bits),
                ConstDef::Zero(_) => Some(0),
                _ => None,
            }
        }
        OperandValue::Immediate(WzValue::Ssa { func, val, .. }) => {
            let st = bx.cx().state.borrow();
            st.module
                .defined_func(func)
                .and_then(|f| eval_const_int_ssa(f, val, 8))
        }
        _ => None,
    }
}

pub(super) fn const_imm8<'a, 'tcx>(
    bx: &WzBuilder<'a, 'tcx>,
    arg: OperandRef<'tcx, WzValue>,
) -> Option<u8> {
    read_const_u128(bx, arg).map(|v| v as u8)
}

pub(super) fn const_imm32<'a, 'tcx>(
    bx: &WzBuilder<'a, 'tcx>,
    arg: OperandRef<'tcx, WzValue>,
) -> Option<u32> {
    read_const_u128(bx, arg).map(|v| v as u32)
}

pub(super) fn emit_flag_cmp_i32<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    mnem: &str,
    setcc: &str,
    vec_constraint: &str,
    a: ValueId,
    b: ValueId,
) -> Option<WzValue> {
    let res = bx.emit_inline_asm(
        TypeId::I32,
        AsmData {
            template: format!("xor {{0:e}}, {{0:e}}; {mnem} {{1}}, {{2}}; {setcc} {{0:l}}"),
            operands: vec![
                AsmOperandKind::Out {
                    constraint: "reg".to_owned(),
                    ty: TypeId::I32,
                },
                AsmOperandKind::In {
                    constraint: vec_constraint.to_owned(),
                    value: a,
                },
                AsmOperandKind::In {
                    constraint: vec_constraint.to_owned(),
                    value: b,
                },
            ],
            clobbers: Vec::new(),
            options: AsmOptions {
                pure_asm: true,
                nomem: true,
                nostack: true,
                preserves_flags: false,
                ..AsmOptions::default()
            },
        },
    )?;
    Some(bx.ssa(res, TypeId::I32))
}

#[cfg(test)]
mod tests {
    use super::is_table_covered;
    use std::collections::BTreeSet;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    fn extract_quoted_llvm_x86_names(src: &str, out: &mut BTreeSet<String>) {
        let needle = "\"llvm.x86.";
        let mut rest = src;
        while let Some(pos) = rest.find(needle) {
            let after_quote = &rest[pos + 1..];
            if let Some(end) = after_quote.find('"') {
                out.insert(after_quote[..end].to_owned());
                rest = &after_quote[end + 1..];
            } else {
                break;
            }
        }
    }

    fn extract_stdarch_link_names(src: &str, out: &mut BTreeSet<String>) {
        let needle = "link_name = \"llvm.x86.";
        let mut rest = src;
        while let Some(pos) = rest.find(needle) {
            let after = &rest[pos + "link_name = \"".len()..];
            if let Some(end) = after.find('"') {
                out.insert(after[..end].to_owned());
                rest = &after[end + 1..];
            } else {
                break;
            }
        }
    }

    fn find_stdarch_core_arch_dir() -> PathBuf {
        let out = Command::new("rustup")
            .args(["run", "nightly-2026-11-13", "rustc", "--print", "sysroot"])
            .output()
            .expect("failed to query nightly-2026-11-13 sysroot");
        assert!(out.status.success(), "rustup sysroot query failed");
        let sysroot = String::from_utf8(out.stdout).unwrap().trim().to_owned();
        Path::new(&sysroot).join("lib/rustlib/src/rust/library/stdarch/crates/core_arch/src")
    }

    #[test]
    fn stdarch_non_avx512_amx_x86_intrinsics_100_percent_covered() {
        let core_arch = find_stdarch_core_arch_dir();
        assert!(
            core_arch.is_dir(),
            "stdarch source dir missing at {}",
            core_arch.display()
        );

        let mut required = BTreeSet::new();
        let mut excluded_avx512_amx = BTreeSet::new();
        for sub in ["x86", "x86_64"] {
            let dir = core_arch.join(sub);
            for entry in fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                if path.extension().and_then(|s| s.to_str()) != Some("rs") {
                    continue;
                }
                let fname = path.file_name().unwrap().to_str().unwrap();
                let txt = fs::read_to_string(&path).unwrap();
                let mut names = BTreeSet::new();
                extract_stdarch_link_names(&txt, &mut names);
                if fname.starts_with("avx512") || fname == "amx.rs" {
                    excluded_avx512_amx.extend(names);
                    continue;
                }
                for name in names {
                    if name.starts_with("llvm.x86.avx512.") || name.starts_with("llvm.x86.tile") {
                        excluded_avx512_amx.insert(name);
                    } else {
                        required.insert(name);
                    }
                }
            }
        }

        // Collect literal `llvm.x86.*` names already lowered in `simd.rs` and `llvm_intrinsics.rs`.
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut pre_existing = BTreeSet::new();
        for rel in ["src/simd.rs", "src/llvm_intrinsics.rs"] {
            let txt = fs::read_to_string(manifest_dir.join(rel)).unwrap();
            extract_quoted_llvm_x86_names(&txt, &mut pre_existing);
        }

        let mut uncovered = Vec::new();
        for name in &required {
            if !pre_existing.contains(name) && !is_table_covered(name) {
                uncovered.push(name.clone());
            }
        }

        assert!(
            required.len() >= 320,
            "expected >= 320 non-AVX512/AMX llvm.x86.* declarations, found {}",
            required.len()
        );
        assert!(
            uncovered.is_empty(),
            "uncovered non-AVX512/AMX llvm.x86.* intrinsics ({}/{}): {uncovered:#?}",
            uncovered.len(),
            required.len()
        );

        // Verify AVX-512 and AMX remain uncovered in the x86 vendor table (fail-closed).
        assert!(!excluded_avx512_amx.is_empty());
        for name in &excluded_avx512_amx {
            if name.starts_with("llvm.x86.avx512.") || name.starts_with("llvm.x86.tile") {
                assert!(
                    !is_table_covered(name),
                    "AVX-512/AMX intrinsic `{name}` must remain uncovered in vendor_intrinsics::x86"
                );
            }
        }
    }
}
