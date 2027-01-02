//! Inline SIMD operations and scalar bitfield extraction used with vector data.

use super::{
    ArgSlot, AsmFpr, AsmGpr, AsmStep, CodegenError, VecMod, parse_gpr_operand, parse_imm,
    parse_vec_arranged_operand, parse_vec_indexed_operand, parse_vec_operand,
};
use crate::enc::{
    A64Inst, AddrMode, ElemSize, FpMemSize, Gpr, Size, VArr, VecBinOp, VecUnOp, try_encode,
};

pub(super) fn parse(
    mnemonic: &str,
    ops: &[&str],
    slots: &[ArgSlot],
) -> Result<AsmStep, CodegenError> {
    let invalid =
        || CodegenError::unsupported(&format!("inline asm invalid operands for {mnemonic}"));
    let imm8 = |s| u8::try_from(parse_imm(s, slots)?).map_err(|_| invalid());
    // Encode with x0 for any GPR supplied by the allocator. The emitter fills
    // Rn (and, for UBFX, Rd) once the physical registers are known.
    let word = |inst| try_encode(&inst).map_err(|_| invalid());
    let zero = Gpr::new(0);
    match (mnemonic, ops) {
        ("bsl" | "zip1" | "zip2", [dst, a, b]) => {
            let (rd, arr) = parse_vec_arranged_operand(dst, slots)?;
            let (rn, an) = parse_vec_arranged_operand(a, slots)?;
            let (rm, am) = parse_vec_arranged_operand(b, slots)?;
            if arr != an || arr != am {
                return Err(invalid());
            }
            let op = match mnemonic {
                "zip1" => VecBinOp::Zip1,
                "zip2" => VecBinOp::Zip2,
                _ if matches!(arr, VArr::B8 | VArr::B16) => VecBinOp::Bsl,
                _ => return Err(invalid()),
            };
            Ok(AsmStep::VecBin(op, arr, rd, rn, rm))
        }
        ("sdot" | "udot", [dst, a, b]) => {
            let (rd, a0) = parse_vec_arranged_operand(dst, slots)?;
            let (rn, a1) = parse_vec_arranged_operand(a, slots)?;
            let (rm, a2) = parse_vec_arranged_operand(b, slots)?;
            if !matches!(
                (a0, a1, a2),
                (VArr::S2, VArr::B8, VArr::B8) | (VArr::S4, VArr::B16, VArr::B16)
            ) {
                return Err(invalid());
            }
            let op = if mnemonic == "sdot" {
                VecBinOp::Sdot
            } else {
                VecBinOp::Udot
            };
            Ok(AsmStep::VecBin(op, a0, rd, rn, rm))
        }
        ("fcmgt", [dst, src, "#0.0" | "#0"]) => {
            let (rd, arr) = parse_vec_arranged_operand(dst, slots)?;
            let (rn, other) = parse_vec_arranged_operand(src, slots)?;
            if arr != other {
                return Err(invalid());
            }
            Ok(AsmStep::VecUn(VecUnOp::FcmgtZero, arr, rd, rn))
        }
        ("movi", [dst, imm]) => {
            let (AsmFpr::Fixed(rd), arr) = parse_vec_arranged_operand(dst, slots)? else {
                return Err(invalid());
            };
            if arr == VArr::D2 {
                return Err(invalid()); // .2d expects an expanded mask, not a byte literal.
            }
            Ok(AsmStep::Raw(A64Inst::VecMovi {
                arr,
                rd,
                imm8: imm8(imm)?,
                shift: 0,
                invert: false,
            }))
        }
        ("ins", [dst, src]) => {
            let (AsmFpr::Fixed(rd), elem, index) = parse_vec_indexed_operand(dst, slots)? else {
                return Err(invalid());
            };
            let (rn, size) = parse_gpr_operand(src, slots)?;
            if (elem == ElemSize::D) != (size == Size::X) || is_sp(rn) {
                return Err(invalid());
            }
            let base_word = word(A64Inst::VecInsGpr {
                elem,
                rd,
                index,
                rn: zero,
            })?;
            Ok(AsmStep::RawGpr {
                base_word,
                rn,
                rd: None,
            })
        }
        ("ldr" | "str", [reg, mem, inc]) => {
            let (AsmFpr::Fixed(rt), view) = parse_vec_operand(reg, slots)? else {
                return Err(invalid());
            };
            let size = match view {
                VecMod::B => FpMemSize::B,
                VecMod::H => FpMemSize::H,
                VecMod::S => FpMemSize::S,
                VecMod::D => FpMemSize::D,
                VecMod::Q => FpMemSize::Q,
                VecMod::V => return Err(invalid()),
            };
            let inner = mem
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .ok_or_else(invalid)?;
            let (rn, Size::X) = parse_gpr_operand(inner, slots)? else {
                return Err(invalid());
            };
            if matches!(rn, AsmGpr::Fixed(g) if g.is_zr()) {
                return Err(invalid());
            }
            let offset = i16::try_from(parse_imm(inc, slots)?).map_err(|_| invalid())?;
            let base_word = word(A64Inst::LoadStoreFp {
                load: mnemonic == "ldr",
                size,
                rt,
                rn: zero,
                mode: AddrMode::PostIndex(offset),
            })?;
            Ok(AsmStep::RawGpr {
                base_word,
                rn,
                rd: None,
            })
        }
        ("ubfx", [dst, src, pos, len]) => {
            let (rd, size) = parse_gpr_operand(dst, slots)?;
            let (rn, other) = parse_gpr_operand(src, slots)?;
            let (lsb, width) = (imm8(pos)?, imm8(len)?);
            if size != other
                || is_sp(rd)
                || is_sp(rn)
                || width == 0
                || u32::from(lsb) + u32::from(width) > size.bits()
            {
                return Err(invalid());
            }
            let base_word = word(A64Inst::ubfx(size, zero, zero, lsb, width))?;
            Ok(AsmStep::RawGpr {
                base_word,
                rn,
                rd: Some(rd),
            })
        }
        _ => Err(invalid()),
    }
}

fn is_sp(reg: AsmGpr) -> bool {
    matches!(reg, AsmGpr::Fixed(g) if g.is_sp())
}

#[cfg(test)]
mod tests {
    use super::super::parse_template;
    use super::*;
    use crate::global_asm::assemble_global_asm_full;
    use wz_ir::Module;
    use wz_target::TargetSpec;

    #[test]
    fn structure_and_vector_words_match_apple_assembler() {
        let mut module = Module::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        module.global_asm.push(
            ".text
            .globl _kernel
            _kernel:
                ld1 {v4.8h-v7.8h}, [x13]
                st1 {v4.8h, v5.8h, v6.8h, v7.8h}, [x13], 64
                ld1 { v9.16b-v10.16b }, [x13], #32
                ld1 {v16.4s}, [sp], #16
                ld2r {v0.8h,v1.8h}, [x1], #4
                st1 {v0.s}[2], [x7], #4
                bsl v5.16b, v1.16b, v0.16b
                fcmgt v5.4s, v3.4s, #0.0
                fcmgt v5.8h, v3.8h, #0.0
                fcmgt v5.2d, v3.2d, #0.0
                ins v0.h[0], w9
                ldr h0, [x9], #2
                str s0, [x9], #4
                movi v15.16b, 15
                movi v2.8h, #0
                movi v3.4s, #0
                ubfx x3, x4, #16, #16
                zip1 v0.4h,v0.4h,v1.4h
                zip2 v1.16b,v12.16b,v0.16b
                ret"
            .to_owned(),
        );
        let out = assemble_global_asm_full(&module, &[], &[], &mut 0).unwrap();
        let words: Vec<_> = out.functions[0]
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        assert_eq!(
            words,
            [
                0x4c4025a4, 0x4c9f25a4, 0x4cdfa1a9, 0x4cdf7bf0, 0x4dffc420, 0x4d9f80e0, 0x6e601c25,
                0x4ea0c865, 0x4ef8c865, 0x4ee0c865, 0x4e021d20, 0x7c402520, 0xbc004520, 0x4f00e5ef,
                0x4f008402, 0x4f000403, 0xd3507c83, 0x0e413800, 0x4e007981, 0xd65f03c0,
            ]
        );
    }

    #[test]
    fn preserves_allocator_slots_and_constant_stride() {
        let slots = [
            ArgSlot::Gpr {
                op_idx: 9,
                default_size: Size::X,
            },
            ArgSlot::Gpr {
                op_idx: 7,
                default_size: Size::X,
            },
            ArgSlot::Const(64),
        ];
        let (steps, _) = parse_template(
            "ld1 {v4.8h-v7.8h}, [${1}]; st1 {v4.8h-v7.8h}, [${0:x}], #${2}; ubfx ${0}, ${1}, #16, #16",
            &slots,
        ).unwrap();
        assert_eq!(
            steps,
            [
                AsmStep::RawGpr {
                    base_word: 0x4c402404,
                    rn: AsmGpr::Op(7),
                    rd: None
                },
                AsmStep::RawGpr {
                    base_word: 0x4c9f2404,
                    rn: AsmGpr::Op(9),
                    rd: None
                },
                AsmStep::RawGpr {
                    base_word: 0xd3507c00,
                    rn: AsmGpr::Op(7),
                    rd: Some(AsmGpr::Op(9))
                },
            ]
        );
    }

    #[test]
    fn rejects_invalid_widths_ranges_and_writebacks() {
        for s in [
            "ld1 {v0.8h-v4.8h}, [x9]",
            "ld1 {v0.8h-v1.4s}, [x9]",
            "ld1 {v0.8h}, [w9]",
            "st1 {v0.8h}, [xzr]",
            "st1 {v0.8h}, [x9], #8",
            "ld2r {v0.8h,v1.8h}, [x1], #32",
            "st1 {v0.s}[2], [x7], #16",
            "ldr s0, [x0], #256",
            "str h0, [w0], #2",
            "ubfx x0, x1, #32, #33",
            "ubfx w0, w1, #0, #0",
            "ubfx x0, w1, #0, #8",
            "ubfx sp, x1, #0, #8",
            "ins v0.h[8], w0",
            "ins v0.h[1], x0",
            "fcmgt v5.8h, v3.8h, #1.0",
            "bsl v5.8h, v1.8h, v0.8h",
            "zip1 v0.4h, v1.8h, v2.4h",
            "movi v0.16b, #256",
            "sdot v0.4s, v1.8b, v2.8b",
            "sdot v0.2s, v1.16b, v2.16b",
            "udot v0.2d, v1.16b, v2.16b",
        ] {
            assert!(parse_template(s, &[]).is_err(), "{s}");
        }
    }

    #[test]
    fn parses_allocated_sdot_and_udot_vector_placeholders() {
        let slots = [
            ArgSlot::Vec {
                op_idx: 0,
                default_mod: VecMod::V,
            },
            ArgSlot::Vec {
                op_idx: 1,
                default_mod: VecMod::V,
            },
            ArgSlot::Vec {
                op_idx: 2,
                default_mod: VecMod::V,
            },
        ];
        let (steps, _) = parse_template(
            "sdot ${0:v}.4s, ${1:v}.16b, ${2:v}.16b\n\
             sdot ${0:v}.2s, ${1:v}.8b, ${2:v}.8b\n\
             udot ${0:v}.4s, ${1:v}.16b, ${2:v}.16b\n\
             udot ${0:v}.2s, ${1:v}.8b, ${2:v}.8b",
            &slots,
        )
        .unwrap();
        assert_eq!(
            steps,
            [
                AsmStep::VecBin(VecBinOp::Sdot, VArr::S4, AsmFpr::Op(0), AsmFpr::Op(1), AsmFpr::Op(2)),
                AsmStep::VecBin(VecBinOp::Sdot, VArr::S2, AsmFpr::Op(0), AsmFpr::Op(1), AsmFpr::Op(2)),
                AsmStep::VecBin(VecBinOp::Udot, VArr::S4, AsmFpr::Op(0), AsmFpr::Op(1), AsmFpr::Op(2)),
                AsmStep::VecBin(VecBinOp::Udot, VArr::S2, AsmFpr::Op(0), AsmFpr::Op(1), AsmFpr::Op(2)),
            ]
        );
    }

    #[test]
    fn parses_candle_core_fp16_and_bf16_neon_templates() {
        let slots = [
            ArgSlot::Vec { op_idx: 0, default_mod: VecMod::V },
            ArgSlot::Vec { op_idx: 1, default_mod: VecMod::V },
            ArgSlot::Vec { op_idx: 2, default_mod: VecMod::V },
            ArgSlot::Vec { op_idx: 3, default_mod: VecMod::V },
            ArgSlot::Gpr { op_idx: 4, default_size: Size::X },
        ];
        for tmpl in [
            "fcvtl ${2:v}.4s, ${0:v}.4h\n\
             fcvtl2 ${1:v}.4s, ${0:v}.8h\n\
             fadd ${2:v}.4s, ${2:v}.4s, ${1:v}.4s\n\
             faddp ${2:v}.4s, ${2:v}.4s, ${2:v}.4s\n\
             faddp ${2:v}.4s, ${2:v}.4s, ${2:v}.4s\n\
             mov ${3:s}, ${2:v}.s[0]",
            "movi ${0:v}.8h, #0",
            "fadd ${0:v}.8h, ${1:v}.8h, ${2:v}.8h",
            "fmla ${0:v}.8h, ${1:v}.8h, ${2:v}.8h",
            "fcvt ${1:h}, ${0:s}\nfmov ${4:w}, ${1:h}\ndup ${2:v}.8h, ${4:w}",
            "st1 { ${0:v}.8h }, [${4}]",
            "fcvtn ${0:v}.4h, ${1:v}.4s",
            "bfdot ${0:v}.4s, ${1:v}.8h, ${2:v}.8h",
            "shll ${0:v}.4s, ${1:v}.4h, #16\nshll2 ${2:v}.4s, ${1:v}.8h, #16",
            "fmlal ${0:v}.4s, ${1:v}.4h, ${2:v}.4h\nfmlal2 ${3:v}.4s, ${1:v}.4h, ${2:v}.4h",
            "dup ${0:v}.4s, ${1:v}.s[0]\nldr ${2:q}, [${4}], #16\nldp ${0:q}, ${1:q}, [${4}]\nstp ${0:q}, ${1:q}, [${4}], #32",
        ] {
            parse_template(tmpl, &slots)
                .unwrap_or_else(|e| panic!("failed to parse candle-core asm `{tmpl}`: {e:?}"));
        }
    }
}
