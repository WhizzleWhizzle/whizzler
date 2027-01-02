//! Test-only, line-oriented x86-64 assembler probe for ISA conformance and audit.
//! Each stdin line is probed independently via `compile_global_asm` first, then
//! falls back to a 1-instruction `Opcode::InlineAsm` function via `compile_module`.
//! Prints one line per input: hex bytes, `ok`, `reject <error>`, or `panic`.

use std::io::{self, BufRead, Write};

use wz_ir::{AsmData, AsmOptions, Module, ModuleBuilder, TypeId};
use wz_target::{CallingConv, CpuFeatures, TargetSpec, X86_64Features};
use wz_x86_64::global_asm::compile_global_asm;
use wz_x86_64::{ModuleCtx, SymRef, compile_module};

fn all_x86_64_target() -> TargetSpec {
    let mut target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    target.features = CpuFeatures::X86_64(X86_64Features {
        sse3: true,
        ssse3: true,
        sse41: true,
        sse42: true,
        popcnt: true,
        bmi1: true,
        bmi2: true,
        lzcnt: true,
        f16c: true,
        avx: true,
        avx2: true,
        fma: true,
        avx512f: true,
        avx512bw: true,
        avx512dq: true,
        avx512vl: true,
        avx512vbmi: true,
        avx512vpopcntdq: true,
        avx_vnni: true,
        avx512_vnni: true,
        avx512_bf16: true,
        avx512_vbmi2: true,
        avx_ifma: true,
        avx512_ifma: true,
        cx16: true,
        xsave_xgetbv: true,
    });
    target
}

fn mentions_label_2f(line: &str) -> bool {
    line.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .any(|tok| tok == "2f")
}

fn probe_inline_asm(target: TargetSpec, line: &str) -> Result<(), String> {
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("probe", Vec::new(), Vec::new(), CallingConv::SysV64);
    let template = if mentions_label_2f(line) {
        format!("{line}\n2:")
    } else {
        line.to_owned()
    };
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        fb.inline_asm(
            AsmData {
                template,
                operands: Vec::new(),
                clobbers: Vec::new(),
                options: AsmOptions {
                    att_syntax: false,
                    nostack: true,
                    ..AsmOptions::default()
                },
            },
            TypeId::VOID,
        );
        fb.ret(&[]);
        fb.finish();
    }
    let module = mb.finish();
    let func_syms = [SymRef(0)];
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
    let compiled = compile_module(&module, &ctx).map_err(|e| e.to_string())?;
    match compiled.functions.as_slice() {
        [function] if function.bytes.len() > 1 => Ok(()),
        _ => Err("unexpected inline_asm output".to_owned()),
    }
}

fn main() -> io::Result<()> {
    let target = all_x86_64_target();
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            writeln!(out, "reject empty line")?;
            continue;
        }
        let label = if mentions_label_2f(trimmed) { "2:\nnop\n" } else { "" };
        let mut module = Module::new(target);
        module.global_asm.push(format!(
            ".intel_syntax noprefix\n.text\nprobe:\n{trimmed}\n{label}"
        ));
        let global_res =
            std::panic::catch_unwind(|| compile_global_asm(&module, &[], &[], &mut 0));
        match global_res {
            Ok(Ok(asm)) => match asm.functions.first() {
                Some(function) if asm.data.is_empty() && !function.bytes.is_empty() => {
                    if function.relocs.is_empty() {
                        for byte in &function.bytes {
                            write!(out, "{byte:02x}")?;
                        }
                        writeln!(out)?;
                    } else {
                        writeln!(out, "ok")?;
                    }
                }
                _ => writeln!(out, "reject unexpected global_asm output")?,
            },
            Ok(Err(global_err)) => {
                let inline_res = std::panic::catch_unwind(|| probe_inline_asm(target, trimmed));
                match inline_res {
                    Ok(Ok(())) => writeln!(out, "ok")?,
                    Ok(Err(inline_err)) => writeln!(
                        out,
                        "reject {}",
                        format!("{global_err}; {inline_err}").replace(['\r', '\n'], " ")
                    )?,
                    Err(_) => writeln!(out, "panic")?,
                }
            }
            Err(_) => writeln!(out, "panic")?,
        }
    }
    out.flush()
}
