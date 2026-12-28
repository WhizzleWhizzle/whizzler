//! `cvtsi2ss` / `cvtsi2sd` keep the upper bits of their destination, so each one
//! must follow an `xorps dst, dst` or it waits for the register's previous value.

use wz_ir::{CallingConv, ModuleBuilder, Opcode, TypeId, verify_module};
use wz_target::{CpuFeatures, TargetSpec, X86_64Features};
use wz_x86_64::{ModuleCtx, SymRef, compile_module};

fn compile_cast(triple: &str, op: Opcode, from: TypeId, to: TypeId) -> Vec<u8> {
    let target = TargetSpec::parse(triple)
        .expect("parse target triple")
        .with_features(CpuFeatures::X86_64(X86_64Features::baseline()))
        .expect("attach x86-64 features");
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("cast", vec![from], vec![to], CallingConv::C);
    let mut fb = mb.build_function(fid);
    let bb = fb.create_block();
    fb.switch_to_block(bb);
    let result = fb.cast(op, fb.param(0), to);
    fb.ret(&[result]);
    fb.finish();
    let ir = mb.finish();
    verify_module(&ir).expect("wz-ir module must verify");
    let ctx = ModuleCtx {
        func_syms: &[SymRef(0)],
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 1,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    compile_module(&ir, &ctx).expect("compile cast").functions[0].bytes.to_vec()
}

/// For every `cvtsi2ss` / `cvtsi2sd xmm, gpr`: whether `xorps xmm, xmm` directly precedes it.
fn conversions_cleared(code: &[u8]) -> Vec<bool> {
    let mut found = Vec::new();
    for start in 0..code.len() {
        if !matches!(code[start], 0xF2 | 0xF3) {
            continue;
        }
        let rex = code.get(start + 1).copied().filter(|b| b & 0xF0 == 0x40);
        let opcode = start + 1 + usize::from(rex.is_some());
        let Some(&[0x0F, 0x2A, modrm]) = code.get(opcode..opcode + 3) else {
            continue;
        };
        let low = (modrm >> 3) & 7;
        let clear = [0x0F, 0x57, 0xC0 | (low << 3) | low];
        let high = rex.is_some_and(|b| b & 4 != 0);
        let before = &code[..start];
        found.push(before.ends_with(&clear) && (before[..start - 3].last() == Some(&0x45)) == high);
    }
    found
}

#[test]
fn int_to_fp_conversions_clear_their_destination_first() {
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin", "x86_64-pc-windows-msvc"] {
        for op in [Opcode::SIToFP, Opcode::UIToFP] {
            for from in [TypeId::I32, TypeId::I64] {
                for to in [TypeId::F32, TypeId::F64] {
                    let code = compile_cast(triple, op, from, to);
                    let cleared = conversions_cleared(&code);
                    assert!(
                        !cleared.is_empty() && cleared.iter().all(|&c| c),
                        "{triple} {op:?} {from} -> {to}: cleared={cleared:?} code={code:02x?}"
                    );
                }
            }
        }
    }
}
