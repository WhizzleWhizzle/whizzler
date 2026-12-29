//! AArch64 `DataProc2` (CRC32) and `DataProc3` (multiply / multiply-add /
//! widening multiply / multiply-high) inline-assembly parsers and tests.

use crate::CodegenError;
use crate::enc::{DataProc2Op, DataProc3Op, Gpr, Size};
use crate::vcode::{AsmGpr, AsmStep};

use super::{ArgSlot, check_same_size, parse_gpr_operand};

pub(super) fn matches_dataproc(mnemonic: &str, ops: &[&str]) -> bool {
    match mnemonic {
        "crc32b" | "crc32h" | "crc32w" | "crc32x" | "crc32cb" | "crc32ch" | "crc32cw"
        | "crc32cx" | "smulh" | "umulh" => ops.len() == 3,
        "madd" | "msub" | "smaddl" | "smsubl" | "umaddl" | "umsubl" => ops.len() == 4,
        "mul" | "mneg" | "smull" | "umull" | "smnegl" | "umnegl" => {
            ops.len() == 3 && !ops[0].contains('.')
        }
        _ => false,
    }
}

pub(super) fn parse_dataproc(
    mnemonic: &str,
    ops: &[&str],
    slots: &[ArgSlot],
) -> Result<AsmStep, CodegenError> {
    match mnemonic {
        "crc32b" | "crc32h" | "crc32w" | "crc32x" | "crc32cb" | "crc32ch" | "crc32cw"
        | "crc32cx" => {
            let (rd, sz0) = parse_gpr_operand(ops[0], slots)?;
            let (rn, sz1) = parse_gpr_operand(ops[1], slots)?;
            let (rm, sz2) = parse_gpr_operand(ops[2], slots)?;
            let (op, size) = match mnemonic {
                "crc32b" => (DataProc2Op::Crc32b, Size::W),
                "crc32h" => (DataProc2Op::Crc32h, Size::W),
                "crc32w" => (DataProc2Op::Crc32w, Size::W),
                "crc32x" => (DataProc2Op::Crc32x, Size::X),
                "crc32cb" => (DataProc2Op::Crc32cb, Size::W),
                "crc32ch" => (DataProc2Op::Crc32ch, Size::W),
                "crc32cw" => (DataProc2Op::Crc32cw, Size::W),
                _ => (DataProc2Op::Crc32cx, Size::X),
            };
            if sz0 != Size::W || sz1 != Size::W || sz2 != size {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` operand width mismatch"
                )));
            }
            Ok(AsmStep::DataProc2(op, size, rd, rn, rm))
        }
        "madd" | "msub" => {
            let (rd, sz) = parse_gpr_operand(ops[0], slots)?;
            let (rn, sz1) = parse_gpr_operand(ops[1], slots)?;
            let (rm, sz2) = parse_gpr_operand(ops[2], slots)?;
            let (ra, sz3) = parse_gpr_operand(ops[3], slots)?;
            check_same_size(sz, sz1, mnemonic)?;
            check_same_size(sz, sz2, mnemonic)?;
            check_same_size(sz, sz3, mnemonic)?;
            let op = if mnemonic == "madd" {
                DataProc3Op::Madd
            } else {
                DataProc3Op::Msub
            };
            Ok(AsmStep::DataProc3(op, sz, rd, rn, rm, ra))
        }
        "mul" | "mneg" => {
            let (rd, sz) = parse_gpr_operand(ops[0], slots)?;
            let (rn, sz1) = parse_gpr_operand(ops[1], slots)?;
            let (rm, sz2) = parse_gpr_operand(ops[2], slots)?;
            check_same_size(sz, sz1, mnemonic)?;
            check_same_size(sz, sz2, mnemonic)?;
            let op = if mnemonic == "mul" {
                DataProc3Op::Madd
            } else {
                DataProc3Op::Msub
            };
            Ok(AsmStep::DataProc3(
                op,
                sz,
                rd,
                rn,
                rm,
                AsmGpr::Fixed(Gpr::ZR),
            ))
        }
        "smaddl" | "smsubl" | "umaddl" | "umsubl" => {
            let (rd, sz0) = parse_gpr_operand(ops[0], slots)?;
            let (rn, sz1) = parse_gpr_operand(ops[1], slots)?;
            let (rm, sz2) = parse_gpr_operand(ops[2], slots)?;
            let (ra, sz3) = parse_gpr_operand(ops[3], slots)?;
            if sz0 != Size::X || sz1 != Size::W || sz2 != Size::W || sz3 != Size::X {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires `Xd, Wn, Wm, Xa` operands"
                )));
            }
            let op = match mnemonic {
                "smaddl" => DataProc3Op::Smaddl,
                "smsubl" => DataProc3Op::Smsubl,
                "umaddl" => DataProc3Op::Umaddl,
                _ => DataProc3Op::Umsubl,
            };
            Ok(AsmStep::DataProc3(op, Size::X, rd, rn, rm, ra))
        }
        "smull" | "umull" | "smnegl" | "umnegl" => {
            let (rd, sz0) = parse_gpr_operand(ops[0], slots)?;
            let (rn, sz1) = parse_gpr_operand(ops[1], slots)?;
            let (rm, sz2) = parse_gpr_operand(ops[2], slots)?;
            if sz0 != Size::X || sz1 != Size::W || sz2 != Size::W {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires `Xd, Wn, Wm` operands"
                )));
            }
            let op = match mnemonic {
                "smull" => DataProc3Op::Smaddl,
                "umull" => DataProc3Op::Umaddl,
                "smnegl" => DataProc3Op::Smsubl,
                _ => DataProc3Op::Umsubl,
            };
            Ok(AsmStep::DataProc3(
                op,
                Size::X,
                rd,
                rn,
                rm,
                AsmGpr::Fixed(Gpr::ZR),
            ))
        }
        "smulh" | "umulh" => {
            let (rd, sz0) = parse_gpr_operand(ops[0], slots)?;
            let (rn, sz1) = parse_gpr_operand(ops[1], slots)?;
            let (rm, sz2) = parse_gpr_operand(ops[2], slots)?;
            if sz0 != Size::X || sz1 != Size::X || sz2 != Size::X {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires 64-bit registers"
                )));
            }
            let op = if mnemonic == "smulh" {
                DataProc3Op::Smulh
            } else {
                DataProc3Op::Umulh
            };
            Ok(AsmStep::DataProc3(
                op,
                Size::X,
                rd,
                rn,
                rm,
                AsmGpr::Fixed(Gpr::ZR),
            ))
        }
        _ => unreachable!("guarded by matches_dataproc"),
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        AsmData, AsmOperandKind, AsmOptions, CallingConv, FunctionBuilder, Module, Signature,
        TypeId, verify_module,
    };
    use wz_target::TargetSpec;

    use crate::enc::{A64Inst, encode};
    use crate::vcode::{AsmGpr, AsmStep};
    use crate::{ModuleCtx, compile_module};

    use super::super::parse_template;

    #[test]
    fn inline_asm_dataproc3_mul_madd_family_clang_verified() {
        let encode_fixed = |stmt: &str| -> u32 {
            let (steps, _) = parse_template(stmt, &[])
                .unwrap_or_else(|e| panic!("failed to parse `{stmt}`: {e}"));
            assert_eq!(steps.len(), 1, "expected 1 step for `{stmt}`");
            match steps[0] {
                AsmStep::DataProc3(
                    op,
                    size,
                    AsmGpr::Fixed(rd),
                    AsmGpr::Fixed(rn),
                    AsmGpr::Fixed(rm),
                    AsmGpr::Fixed(ra),
                ) => encode(&A64Inst::DataProc3 {
                    op,
                    size,
                    rd,
                    rn,
                    rm,
                    ra,
                }),
                ref other => panic!("unexpected step for `{stmt}`: {other:?}"),
            }
        };

        // Reference words verified with `clang -target aarch64-apple-darwin -c` + `objdump -d`.
        let cases: &[(&str, u32)] = &[
            ("madd w3, w5, w7, w9", 0x1b07_24a3),
            ("madd x3, x5, x7, x9", 0x9b07_24a3),
            ("madd x3, x5, x7, xzr", 0x9b07_7ca3),
            ("msub w3, w5, w7, w9", 0x1b07_a4a3),
            ("msub x3, x5, x7, x9", 0x9b07_a4a3),
            ("msub x3, x5, x7, xzr", 0x9b07_fca3),
            ("mul w3, w5, w7", 0x1b07_7ca3),
            ("mul x3, x5, x7", 0x9b07_7ca3),
            ("mneg w3, w5, w7", 0x1b07_fca3),
            ("mneg x3, x5, x7", 0x9b07_fca3),
            ("smaddl x3, w5, w7, x9", 0x9b27_24a3),
            ("smaddl x3, w5, w7, xzr", 0x9b27_7ca3),
            ("smsubl x3, w5, w7, x9", 0x9b27_a4a3),
            ("smsubl x3, w5, w7, xzr", 0x9b27_fca3),
            ("umaddl x3, w5, w7, x9", 0x9ba7_24a3),
            ("umaddl x3, w5, w7, xzr", 0x9ba7_7ca3),
            ("umsubl x3, w5, w7, x9", 0x9ba7_a4a3),
            ("umsubl x3, w5, w7, xzr", 0x9ba7_fca3),
            ("smull x3, w5, w7", 0x9b27_7ca3),
            ("umull x3, w5, w7", 0x9ba7_7ca3),
            ("smnegl x3, w5, w7", 0x9b27_fca3),
            ("umnegl x3, w5, w7", 0x9ba7_fca3),
            ("smulh x3, x5, x7", 0x9b47_7ca3),
            ("umulh x3, x5, x7", 0x9bc7_7ca3),
        ];
        for &(stmt, expected) in cases {
            assert_eq!(encode_fixed(stmt), expected, "encoding mismatch for `{stmt}`");
        }

        // Negative cases: SP/WSP is illegal in every DataProc3 slot, and operand widths must match.
        let invalid: &[&str] = &[
            "umaddl sp, w5, w7, x9",
            "umaddl x3, wsp, w7, x9",
            "umaddl x3, w5, wsp, x9",
            "umaddl x3, w5, w7, sp",
            "madd sp, x5, x7, x9",
            "msub w3, w5, wsp, w9",
            "mul x3, x5, sp",
            "mneg sp, x5, x7",
            "smulh x3, sp, x7",
            "umulh sp, x5, x7",
            "umaddl w3, w5, w7, x9",
            "umaddl x3, x5, w7, x9",
            "umaddl x3, w5, x7, x9",
            "umaddl x3, w5, w7, wzr",
            "smull x3, x5, w7",
            "umull w3, w5, w7",
            "smnegl x3, w5, x7",
            "umnegl w3, w5, w7",
            "smulh w3, w5, w7",
            "umulh x3, w5, x7",
            "madd x3, w5, x7, x9",
            "mneg x3, w5, x7",
            "mul x3, x5, w7",
        ];
        for &stmt in invalid {
            assert!(
                parse_template(stmt, &[]).is_err(),
                "expected `{stmt}` to fail closed"
            );
        }

        // End-to-end compile matching `twox-hash` `multiply_64_as_32_and_add` (`umaddl`) and
        // `reordering_barrier` (`/* {r:v} */`).
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::V128_I64],
            vec![TypeId::I64],
            CallingConv::AppleAapcs64,
        );
        let fid = m.define_function("twox_hash_umaddl_and_barrier", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let (lhs, rhs, acc, v) = (f.params[0], f.params[1], f.params[2], f.params[3]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let res = b
            .inline_asm(
                AsmData {
                    template: "umaddl ${3}, ${0:w}, ${1:w}, ${2}".to_owned(),
                    operands: vec![
                        AsmOperandKind::In {
                            constraint: "reg".to_owned(),
                            value: lhs,
                        },
                        AsmOperandKind::In {
                            constraint: "reg".to_owned(),
                            value: rhs,
                        },
                        AsmOperandKind::In {
                            constraint: "reg".to_owned(),
                            value: acc,
                        },
                        AsmOperandKind::Out {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I64,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::I64,
            )
            .unwrap();
        b.inline_asm(
            AsmData {
                template: "/* ${0:v} */".to_owned(),
                operands: vec![AsmOperandKind::In {
                    constraint: "vreg".to_owned(),
                    value: v,
                }],
                clobbers: Vec::new(),
                options: AsmOptions {
                    nomem: true,
                    nostack: true,
                    ..AsmOptions::default()
                },
            },
            TypeId::VOID,
        );
        b.ret(&[res]);
        verify_module(&m).expect("twox-hash umaddl/barrier module must verify");

        let ctx = ModuleCtx {
            func_syms: &[crate::enc::SymRef(0)],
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
        let compiled = compile_module(&m, &ctx)
            .expect("wz-arm64 must compile twox-hash umaddl + neon barrier inline asm");
        let ws: Vec<u32> = compiled.functions[0]
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        // `umaddl Xd, Wn, Wm, Xa` fixed bits: sf=1, 11011, op31=101, o0=0 -> mask 0xFFE0_8000 == 0x9BA0_0000.
        assert!(
            ws.iter().any(|&w| (w & 0xFFE0_8000) == 0x9BA0_0000),
            "missing emitted umaddl instruction in {ws:#x?}"
        );
    }
}

/// Numbers past any label a template writes itself.
const LOCATION_LABELS: u32 = 1 << 31;

/// Gives every branch to its own address, such as `cbz w0, .`, a label to branch to.
pub(super) fn label_location_counters(template: &str) -> String {
    let mut labels = LOCATION_LABELS..;
    let statements = template.split(['\n', ';']).map(|statement| {
        let operands = statement.trim_end().strip_suffix('.');
        match operands.filter(|operands| operands.ends_with([' ', '\t', ','])) {
            Some(operands) => {
                let label = labels.next().unwrap_or(LOCATION_LABELS);
                format!("{label}: {operands}{label}b")
            }
            None => statement.to_owned(),
        }
    });
    statements.collect::<Vec<_>>().join("\n")
}
