//! Regression tests for GitHub issue #25: ARM64 FP16 (`.4h`/`.8h`) vector unary ops,
//! including `ucvtf Vd.8h, Vn.8h` in `asm!`.

use wz_arm64::enc::{A64Inst, SymRef, VArr, VReg, VecUnOp, encode};
use wz_arm64::{ModuleCtx, compile_module};
use wz_ir::{
    AsmData, AsmOperandKind, AsmOptions, CallingConv, ModuleBuilder, TypeId, verify_module,
};
use wz_target::TargetSpec;

fn encode_word(inst: A64Inst) -> u32 {
    encode(&inst)
}

#[test]
fn fp16_vector_unary_encodings_match_arm64_spec() {
    let rd = VReg::new(3);
    let rn = VReg::new(5);
    // Verified bit-for-bit against `clang -target aarch64-apple-darwin -march=armv8.2-a+fp16`.
    let cases: &[(VecUnOp, u32, u32)] = &[
        (VecUnOp::Fabs, 0x0ef8_f8a3, 0x4ef8_f8a3),
        (VecUnOp::Fneg, 0x2ef8_f8a3, 0x6ef8_f8a3),
        (VecUnOp::Fsqrt, 0x2ef9_f8a3, 0x6ef9_f8a3),
        (VecUnOp::Frintn, 0x0e79_88a3, 0x4e79_88a3),
        (VecUnOp::Frintm, 0x0e79_98a3, 0x4e79_98a3),
        (VecUnOp::Frintp, 0x0ef9_88a3, 0x4ef9_88a3),
        (VecUnOp::Frintz, 0x0ef9_98a3, 0x4ef9_98a3),
        (VecUnOp::Frinta, 0x2e79_88a3, 0x6e79_88a3),
        (VecUnOp::Frintx, 0x2e79_98a3, 0x6e79_98a3),
        (VecUnOp::Frinti, 0x2ef9_98a3, 0x6ef9_98a3),
        (VecUnOp::Fcvtzs, 0x0ef9_b8a3, 0x4ef9_b8a3),
        (VecUnOp::Fcvtzu, 0x2ef9_b8a3, 0x6ef9_b8a3),
        (VecUnOp::Fcvtns, 0x0e79_a8a3, 0x4e79_a8a3),
        (VecUnOp::Fcvtnu, 0x2e79_a8a3, 0x6e79_a8a3),
        (VecUnOp::Fcvtas, 0x0e79_c8a3, 0x4e79_c8a3),
        (VecUnOp::Fcvtau, 0x2e79_c8a3, 0x6e79_c8a3),
        (VecUnOp::Fcvtms, 0x0e79_b8a3, 0x4e79_b8a3),
        (VecUnOp::Fcvtmu, 0x2e79_b8a3, 0x6e79_b8a3),
        (VecUnOp::Fcvtps, 0x0ef9_a8a3, 0x4ef9_a8a3),
        (VecUnOp::Fcvtpu, 0x2ef9_a8a3, 0x6ef9_a8a3),
        (VecUnOp::Scvtf, 0x0e79_d8a3, 0x4e79_d8a3),
        (VecUnOp::Ucvtf, 0x2e79_d8a3, 0x6e79_d8a3),
        (VecUnOp::Frecpe, 0x0ef9_d8a3, 0x4ef9_d8a3),
        (VecUnOp::Frsqrte, 0x2ef9_d8a3, 0x6ef9_d8a3),
    ];
    for &(op, expect_4h, expect_8h) in cases {
        assert_eq!(
            encode_word(A64Inst::vec_un(op, VArr::H4, rd, rn)),
            expect_4h,
            "{op:?} .4h encoding mismatch"
        );
        assert_eq!(
            encode_word(A64Inst::vec_un(op, VArr::H8, rd, rn)),
            expect_8h,
            "{op:?} .8h encoding mismatch"
        );
    }
}

#[test]
fn inline_asm_ucvtf_fp16_8h_and_4h_compile_and_encode() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for (template, expect_opcode_mask, expect_opcode_val) in [
        // `ucvtf vN.8h, vN.8h`: 0x6e79_d800 | (rn << 5) | rd
        ("ucvtf {0:v}.8h, {0:v}.8h", 0xffff_fc00u32, 0x6e79_d800u32),
        // `ucvtf vN.4h, vN.4h`: 0x2e79_d800 | (rn << 5) | rd
        ("ucvtf {0:v}.4h, {0:v}.4h", 0xffff_fc00u32, 0x2e79_d800u32),
        // `scvtf vN.8h, vN.8h`: 0x4e79_d800 | (rn << 5) | rd
        ("scvtf {0:v}.8h, {0:v}.8h", 0xffff_fc00u32, 0x4e79_d800u32),
        // `fcvtzu vN.8h, vN.8h`: 0x6ef9_b800 | (rn << 5) | rd
        ("fcvtzu {0:v}.8h, {0:v}.8h", 0xffff_fc00u32, 0x6ef9_b800u32),
    ] {
        let mut mb = ModuleBuilder::new(target);
        let f = mb.declare_function(
            "fp16_asm",
            vec![TypeId::V128_I16],
            vec![TypeId::V128_I16],
            CallingConv::C,
        );
        let mut fb = mb.build_function(f);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let v = fb.param(0);
        let res = fb
            .inline_asm(
                AsmData {
                    template: template.to_owned(),
                    operands: vec![AsmOperandKind::InOut {
                        constraint: "vreg".to_owned(),
                        in_value: v,
                        out_ty: TypeId::V128_I16,
                    }],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::V128_I16,
            )
            .expect("inline_asm returns result");
        fb.ret(&[res]);
        fb.finish();
        let module = mb.finish();
        verify_module(&module).expect("valid IR");
        let syms = [SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            patchable_min_prefix: 0,
            force_dwarf_unwind: false,
            outline_size_opt: false,
        };
        let compiled = compile_module(&module, &ctx).expect("FP16 inline asm must compile");
        let words: Vec<u32> = compiled.functions[0]
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        assert!(
            words
                .iter()
                .any(|&w| (w & expect_opcode_mask) == expect_opcode_val),
            "expected opcode 0x{expect_opcode_val:08x} for `{template}`, got {words:#010x?}"
        );
    }
}
