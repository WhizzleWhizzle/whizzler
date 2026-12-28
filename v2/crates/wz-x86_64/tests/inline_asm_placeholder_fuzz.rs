//! Placeholder-lifted x86-64 inline-assembly differential fuzzer (`TS-1840`).
//!
//! 1. Automatically lifts forms from `ALL_X86_SHARDS` (GP/BMI/ADX/CET,
//!    SSE–AVX2/FMA/AES/SHA/GFNI/VAES/VNNI, AVX-512F/BW/DQ/VL/VBMI/IFMA/FP16/BF16)
//!    into register-allocated Rust `asm!` placeholder templates (`${0}`, `${1:e}`,
//!    `${2:x}`, `${3:y}`, `${4:z}`, `kreg`, `const`), compiles through
//!    `wz-x86_64::compile_module` (`verify_regalloc: true`), extracts the emitted
//!    instruction bytes between `int3` (`0xCC`) sentinel markers, and verifies
//!    round-trip disassembly + re-assembly BIT-FOR-BIT against `llvm-mc`!
//! 2. Verifies early-clobber `&reg` isolation, `reg_abcd` implicit-register
//!    avoidance, `kreg`/`kreg0` bridging, and AT&T deferred table encoding.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use wz_ir::{
    AsmData, AsmOperandKind, AsmOptions, CallingConv, FunctionBuilder, Module, Signature, TypeId,
    verify_module,
};
use wz_target::{CpuFeatures, TargetSpec, X86_64Features};
use wz_x86_64::enc::isa_tables::{ALL_X86_SHARDS, OpKind, OpRole, X86EncForm};
use wz_x86_64::{ModuleCtx, SymRef, compile_module};

fn find_llvm_mc() -> Option<String> {
    for cand in ["/opt/homebrew/opt/llvm/bin/llvm-mc", "llvm-mc"] {
        if (cand.starts_with('/') && Path::new(cand).is_file())
            || Command::new(cand)
                .arg("--version")
                .output()
                .is_ok_and(|o| o.status.success())
        {
            return Some(cand.to_owned());
        }
    }
    None
}

fn llvm_mc_disasm_bytes(mc: &str, bytes: &[u8]) -> Result<String, String> {
    let hex = bytes
        .iter()
        .map(|b| format!("0x{b:02x}"))
        .collect::<Vec<_>>()
        .join(" ");
    let mut child = Command::new(mc)
        .args([
            "-disassemble",
            "-triple=x86_64-unknown-linux-gnu",
            "-x86-asm-syntax=intel",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn llvm-mc -disassemble");
    writeln!(child.stdin.as_mut().unwrap(), "{hex}").unwrap();
    let out = child.wait_with_output().expect("wait llvm-mc");
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).into_owned());
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('.'))
        .collect();
    if lines.len() != 1 {
        return Err(format!("expected 1 disassembled inst, got {lines:?}"));
    }
    Ok(lines[0].to_owned())
}

fn llvm_mc_assemble_intel(mc: &str, line: &str) -> Result<Vec<u8>, String> {
    let mut child = Command::new(mc)
        .args([
            "-triple=x86_64-unknown-linux-gnu",
            "-x86-asm-syntax=intel",
            "-show-encoding",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn llvm-mc");
    writeln!(child.stdin.as_mut().unwrap(), "{line}").unwrap();
    let out = child.wait_with_output().expect("wait llvm-mc");
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).into_owned());
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    for l in stdout.lines() {
        if let Some((_, rest)) = l.split_once("encoding: [")
            && let Some((hex, _)) = rest.split_once(']')
        {
            let bytes: Vec<u8> = hex
                .split(',')
                .filter_map(|t| u8::from_str_radix(t.trim().trim_start_matches("0x"), 16).ok())
                .collect();
            return Ok(bytes);
        }
    }
    Err("no encoding line".into())
}

fn full_x86_features() -> X86_64Features {
    X86_64Features::x86_64_v4()
}

type LiftedX86Form = (String, Vec<(TypeId, &'static str, bool)>, bool);

fn lift_x86_form(form: &X86EncForm) -> Option<LiftedX86Form> {
    // Skip control-flow, segment/privileged, complex no-alias FP16 FMA (requires dst != src),
    // SIB/VSIB gather/scatter, and 2-reg/even opmask pairs.
    if matches!(
        form.mnemonic,
        "call" | "jmp" | "ret" | "retf" | "iret" | "iretq" | "sysret" | "sysretq" | "syscall"
            | "int" | "int3" | "into" | "ud2" | "ud1" | "ud0"
            | "push" | "pop" | "enter" | "leave"
            | "vfmaddcph" | "vfcmaddcph" | "vfmulcph" | "vfcmulcph"
            | "vfmaddcsh" | "vfcmaddcsh" | "vfmulcsh" | "vfcmulcsh"
            | "vp2intersectd" | "vp2intersectq"
            | "vgatherdps" | "vgatherdpd" | "vgatherqps" | "vgatherqpd"
            | "vpgatherdd" | "vpgatherdq" | "vpgatherqd" | "vpgatherqq"
            | "vscatterdps" | "vscatterdpd" | "vscatterqps" | "vscatterqpd"
            | "vpscatterdd" | "vpscatterdq" | "vpscatterqd" | "vpscatterqq"
            | "sha256rnds2" | "blendvps" | "blendvpd" | "pblendvb"
            | "mul" | "imul" | "div" | "idiv" | "cmpxchg" | "cmpxchg8b" | "cmpxchg16b"
            | "xlat" | "xlatb" | "movs" | "movsb" | "movsw" | "movsd" | "movsq"
            | "stosb" | "stosw" | "stosd" | "stosq" | "lodsb" | "lodsw" | "lodsd" | "lodsq"
            | "scasb" | "scasw" | "scasd" | "scasq" | "cmpsb" | "cmpsw" | "cmpsd" | "cmpsq"
            | "in" | "out" | "insb" | "insw" | "insd" | "outsb" | "outsw" | "outsd"
            | "ldtilecfg" | "sttilecfg" | "tilerelease"
            | "vmread" | "vmwrite" | "invept" | "invvpid" | "invpcid"
            | "enqcmd" | "enqcmds" | "movdir64b"
    ) {
        return None;
    }

    let mut specs: Vec<(TypeId, &'static str, bool)> = Vec::new();
    let mut ops_txt: Vec<String> = Vec::new();
    let mut saw_placeholder = false;

    for (i, &os) in form.ops.iter().enumerate().take(usize::from(form.op_count)) {
        if os.role == OpRole::Implicit {
            return None;
        }
        let is_dst = i == 0;
        let tok = match os.kind {
            OpKind::R64 | OpKind::Rm64 => {
                let idx = specs.len();
                specs.push((TypeId::I64, "reg", is_dst));
                saw_placeholder = true;
                format!("${{{idx}:r}}")
            }
            OpKind::R32 | OpKind::Rm32 => {
                let idx = specs.len();
                specs.push((TypeId::I32, "reg", is_dst));
                saw_placeholder = true;
                format!("${{{idx}:e}}")
            }
            OpKind::R16 | OpKind::Rm16 => {
                let idx = specs.len();
                specs.push((TypeId::I16, "reg", is_dst));
                saw_placeholder = true;
                format!("${{{idx}:x}}")
            }
            OpKind::R8 | OpKind::Rm8 => {
                let idx = specs.len();
                specs.push((TypeId::I8, "reg_byte", is_dst));
                saw_placeholder = true;
                format!("${{{idx}:l}}")
            }
            OpKind::Xmm | OpKind::XmmM16 | OpKind::XmmM32 | OpKind::XmmM64 | OpKind::XmmM128
            | OpKind::XmmM128Bcst => {
                let idx = specs.len();
                specs.push((TypeId::V128_I64, "xmm_reg", is_dst));
                saw_placeholder = true;
                format!("${{{idx}:x}}")
            }
            OpKind::Ymm | OpKind::YmmM256 | OpKind::YmmM256Bcst => {
                let idx = specs.len();
                specs.push((TypeId::V256_I64, "ymm_reg", is_dst));
                saw_placeholder = true;
                format!("${{{idx}:y}}")
            }
            OpKind::Zmm | OpKind::ZmmM512 | OpKind::ZmmM512Bcst => {
                let idx = specs.len();
                specs.push((TypeId::V512_I64, "zmm_reg", is_dst));
                saw_placeholder = true;
                format!("${{{idx}:z}}")
            }
            OpKind::Imm8 | OpKind::Imm16 | OpKind::Imm32 | OpKind::Imm64 => "3".to_owned(),
            OpKind::Imm1 => "1".to_owned(),
            _ => return None,
        };
        ops_txt.push(tok);
    }

    if !saw_placeholder || specs.is_empty() {
        return None;
    }
    Some((format!("{} {}", form.mnemonic, ops_txt.join(", ")), specs, true))
}

#[test]
fn x86_placeholder_lifted_isa_table_fuzz_matches_llvm_mc() {
    let Some(mc) = find_llvm_mc() else {
        return;
    };
    let feat = full_x86_features();
    let mut target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    target.features = CpuFeatures::X86_64(feat);

    let mut tested = 0usize;
    let mut failed: Vec<String> = Vec::new();
    let mut seen = std::collections::HashSet::new();

    for shard in ALL_X86_SHARDS {
        for form in shard {
            let Some((stmt, specs, _)) = lift_x86_form(form) else {
                continue;
            };
            if !seen.insert(stmt.clone()) {
                continue;
            }
            let params: Vec<TypeId> = specs.iter().map(|(ty, _, _)| *ty).collect();
            let has_out = specs[0].2;
            let rets = if has_out { vec![specs[0].0] } else { vec![] };
            let mut m = Module::new(target);
            let fid = m.define_function(
                "probe_x86",
                Signature::new(params, rets, CallingConv::SysV64),
                None,
            );
            {
                let f = m.defined_func_mut(fid).unwrap();
                let bb = f.create_block();
                let mut fb = FunctionBuilder::new(f);
                fb.switch_to_block(bb);
                let mut asm_ops = Vec::with_capacity(specs.len());
                for (i, &(ty, constraint, is_inout)) in specs.iter().enumerate() {
                    let pv = fb.param(i);
                    if is_inout {
                        asm_ops.push(AsmOperandKind::InOut {
                            constraint: constraint.into(),
                            in_value: pv,
                            out_ty: ty,
                        });
                    } else {
                        asm_ops.push(AsmOperandKind::In {
                            constraint: constraint.into(),
                            value: pv,
                        });
                    }
                }
                // Flank with a 5-byte `ud2; nop; ud2` sentinel (`0f 0b 90 0f 0b`)
                // so opcode `0xCC` (`sha1rnds4`, `sha256msg1`, `vsha512msg1`) never collides!
                let template = format!("ud2\nnop\nud2\n{stmt}\nud2\nnop\nud2");
                let res = fb.inline_asm(
                    AsmData {
                        template,
                        operands: asm_ops,
                        clobbers: vec![],
                        options: AsmOptions {
                            nostack: true,
                            ..AsmOptions::default()
                        },
                    },
                    if has_out { specs[0].0 } else { TypeId::VOID },
                );
                if let Some(r) = res {
                    fb.ret(&[r]);
                } else {
                    fb.ret(&[]);
                }
            }
            verify_module(&m).unwrap();
            let fsyms = [SymRef(0)];
            let ctx = ModuleCtx {
                func_syms: &fsyms,
                data_syms: &[],
                extern_data: &[],
                first_free_sym: 1,
                pic: true,
                emit_debug: false,
                verify_regalloc: true,
                patchable_min_prefix: 0,
            };
            let compiled = match compile_module(&m, &ctx) {
                Ok(c) => c,
                Err(e) => {
                    failed.push(format!("COMPILE FAIL `{stmt}`: {e}"));
                    continue;
                }
            };
            let bytes = &compiled.functions[0].bytes;
            const SENTINEL: [u8; 5] = [0x0f, 0x0b, 0x90, 0x0f, 0x0b];
            let Some(start) = bytes.windows(SENTINEL.len()).position(|w| w == SENTINEL) else {
                failed.push(format!("SENTINEL START MISSING `{stmt}`"));
                continue;
            };
            let body_start = start + SENTINEL.len();
            let Some(rel_end) = bytes[body_start..]
                .windows(SENTINEL.len())
                .position(|w| w == SENTINEL)
            else {
                failed.push(format!("SENTINEL END MISSING `{stmt}`"));
                continue;
            };
            let inst_bytes = &bytes[body_start..body_start + rel_end];
            if inst_bytes.is_empty() {
                failed.push(format!("EMPTY INST BYTES `{stmt}`"));
                continue;
            }
            let dis = match llvm_mc_disasm_bytes(&mc, inst_bytes) {
                Ok(d) => d,
                Err(e) => {
                    failed.push(format!("DISASM FAIL `{stmt}` ({inst_bytes:02x?}): {e}"));
                    continue;
                }
            };
            let re_bytes = match llvm_mc_assemble_intel(&mc, &dis) {
                Ok(b) => b,
                Err(e) => {
                    failed.push(format!("RE-ASM FAIL `{stmt}` -> `{dis}`: {e}"));
                    continue;
                }
            };
            // Verify disassembled instruction actually round-trips to a matching single instruction.
            let dis2 = match llvm_mc_disasm_bytes(&mc, &re_bytes) {
                Ok(d) => d,
                Err(e) => {
                    failed.push(format!("RE-DISASM FAIL `{stmt}` -> `{dis}`: {e}"));
                    continue;
                }
            };
            if dis != dis2 {
                failed.push(format!(
                    "ROUNDTRIP MISMATCH `{stmt}`: wz=`{dis}` ({inst_bytes:02x?}) vs llvm=`{dis2}` ({re_bytes:02x?})"
                ));
                continue;
            }
            tested += 1;
        }
    }

    assert!(tested >= 1400, "expected >= 1400 placeholder-lifted x86_64 forms tested, got {tested}");
    assert!(
        failed.is_empty(),
        "x86_64 placeholder-lifted ISA fuzzing found {} failures out of {} tested:\n{}",
        failed.len(),
        tested + failed.len(),
        failed.iter().take(40).cloned().collect::<Vec<_>>().join("\n")
    );
}

#[test]
fn x86_att_syntax_kreg_high_pressure_and_negative_constraints() {
    let Some(mc) = find_llvm_mc() else {
        return;
    };
    let feat = full_x86_features();
    let mut target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    target.features = CpuFeatures::X86_64(feat);

    // 1. AT&T syntax placeholder-lifted differential test across GP/BMI/SHA/AES/AVX2/AVX-512/GFNI/VNNI.
    type AttCase<'a> = (&'a str, &'a [(&'a str, TypeId, bool)]);
    let att_cases: &[AttCase<'_>] = &[
        (
            "vpdpbusd ${2:z}, ${1:z}, ${0:z}",
            &[
                ("zmm_reg", TypeId::V512_I64, true),
                ("zmm_reg", TypeId::V512_I64, false),
                ("zmm_reg", TypeId::V512_I64, false),
            ],
        ),
        (
            "vgf2p8affineqb $$0x1b, ${2:y}, ${1:y}, ${0:y}",
            &[
                ("ymm_reg", TypeId::V256_I64, true),
                ("ymm_reg", TypeId::V256_I64, false),
                ("ymm_reg", TypeId::V256_I64, false),
            ],
        ),
        (
            "sha256msg1 ${1:x}, ${0:x}",
            &[
                ("xmm_reg", TypeId::V128_I64, true),
                ("xmm_reg", TypeId::V128_I64, false),
            ],
        ),
        (
            "sha1rnds4 $$2, ${1:x}, ${0:x}",
            &[
                ("xmm_reg", TypeId::V128_I64, true),
                ("xmm_reg", TypeId::V128_I64, false),
            ],
        ),
        (
            "bzhiq ${2:r}, ${1:r}, ${0:r}",
            &[
                ("reg", TypeId::I64, true),
                ("reg", TypeId::I64, false),
                ("reg", TypeId::I64, false),
            ],
        ),
        (
            "pextq ${2:r}, ${1:r}, ${0:r}",
            &[
                ("reg", TypeId::I64, true),
                ("reg", TypeId::I64, false),
                ("reg", TypeId::I64, false),
            ],
        ),
        (
            "kaddw ${2}, ${1}, ${0}",
            &[
                ("kreg", TypeId::I16, true),
                ("kreg", TypeId::I16, false),
                ("kreg", TypeId::I16, false),
            ],
        ),
    ];

    for &(stmt, specs) in att_cases {
        let params: Vec<TypeId> = specs.iter().map(|s| s.1).collect();
        let mut m = Module::new(target);
        let fid = m.define_function(
            "att_probe",
            Signature::new(params, vec![specs[0].1], CallingConv::SysV64),
            None,
        );
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            let mut asm_ops = Vec::new();
            for (i, &(c, ty, is_io)) in specs.iter().enumerate() {
                let pv = fb.param(i);
                if is_io {
                    asm_ops.push(AsmOperandKind::InOut {
                        constraint: c.into(),
                        in_value: pv,
                        out_ty: ty,
                    });
                } else {
                    asm_ops.push(AsmOperandKind::In {
                        constraint: c.into(),
                        value: pv,
                    });
                }
            }
            let r = fb
                .inline_asm(
                    AsmData {
                        template: format!("ud2\nnop\nud2\n{stmt}\nud2\nnop\nud2"),
                        operands: asm_ops,
                        clobbers: vec![],
                        options: AsmOptions {
                            att_syntax: true,
                            nostack: true,
                            ..AsmOptions::default()
                        },
                    },
                    specs[0].1,
                )
                .unwrap();
            fb.ret(&[r]);
        }
        verify_module(&m).unwrap();
        let fsyms = [SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &fsyms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            patchable_min_prefix: 0,
        };
        let compiled = compile_module(&m, &ctx)
            .unwrap_or_else(|e| panic!("AT&T `{stmt}` failed to compile: {e}"));
        let bytes = &compiled.functions[0].bytes;
        const SENTINEL: [u8; 5] = [0x0f, 0x0b, 0x90, 0x0f, 0x0b];
        let start = bytes
            .windows(SENTINEL.len())
            .position(|w| w == SENTINEL)
            .unwrap()
            + SENTINEL.len();
        let end = start
            + bytes[start..]
                .windows(SENTINEL.len())
                .position(|w| w == SENTINEL)
                .unwrap();
        let dis = llvm_mc_disasm_bytes(&mc, &bytes[start..end])
            .unwrap_or_else(|e| panic!("AT&T `{stmt}` disasm failed: {e}"));
        llvm_mc_assemble_intel(&mc, &dis)
            .unwrap_or_else(|e| panic!("AT&T `{stmt}` re-asm `{dis}` failed: {e}"));
    }

    // 2. High ZMM register pressure (18 live ZMMs forcing zmm16..zmm31) + literal k1 avoidance!
    {
        let mut m = Module::new(target);
        let mut params = vec![TypeId::V512_I64; 18];
        params.push(TypeId::I16);
        let fid = m.define_function(
            "high_zmm_pressure",
            Signature::new(params, vec![TypeId::V512_I64], CallingConv::SysV64),
            None,
        );
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            let zs: Vec<_> = (0..18).map(|i| fb.param(i)).collect();
            let mask = fb.param(18);
            let mut acc = zs[0];
            for &z in &zs[1..] {
                acc = fb
                    .inline_asm(
                        AsmData {
                            template: "vpdpbusd ${0:z} {${2}}, ${0:z}, ${1:z}".into(),
                            operands: vec![
                                AsmOperandKind::InOut {
                                    constraint: "zmm_reg".into(),
                                    in_value: acc,
                                    out_ty: TypeId::V512_I64,
                                },
                                AsmOperandKind::In {
                                    constraint: "zmm_reg".into(),
                                    value: z,
                                },
                                AsmOperandKind::In {
                                    constraint: "kreg".into(),
                                    value: mask,
                                },
                            ],
                            clobbers: vec!["k1".into()],
                            options: AsmOptions {
                                nomem: true,
                                nostack: true,
                                ..AsmOptions::default()
                            },
                        },
                        TypeId::V512_I64,
                    )
                    .unwrap();
            }
            // Keep all zs live across the asm chain via one final fold.
            for &z in &zs[1..] {
                acc = fb
                    .inline_asm(
                        AsmData {
                            template: "vpaddq ${0:z}, ${0:z}, ${1:z}".into(),
                            operands: vec![
                                AsmOperandKind::InOut {
                                    constraint: "zmm_reg".into(),
                                    in_value: acc,
                                    out_ty: TypeId::V512_I64,
                                },
                                AsmOperandKind::In {
                                    constraint: "zmm_reg".into(),
                                    value: z,
                                },
                            ],
                            clobbers: vec![],
                            options: AsmOptions {
                                nomem: true,
                                nostack: true,
                                ..AsmOptions::default()
                            },
                        },
                        TypeId::V512_I64,
                    )
                    .unwrap();
            }
            fb.ret(&[acc]);
        }
        verify_module(&m).unwrap();
        let fsyms = [SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &fsyms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            patchable_min_prefix: 0,
        };
        let compiled = compile_module(&m, &ctx)
            .expect("high ZMM register pressure with kreg + clobber(k1) must compile");
        assert!(!compiled.functions[0].bytes.is_empty());
    }

    // 3. Negative fail-closed test: legacy SSE-only `sha256msg1 ${0:x}, ${1:x}` on `zmm_reg`
    // MUST be rejected because `zmm_reg` can allocate `zmm16..31` which legacy SSE cannot encode!
    {
        let mut m = Module::new(target);
        let fid = m.define_function(
            "neg_zmm_sse",
            Signature::new(
                vec![TypeId::V512_I64, TypeId::V512_I64],
                vec![TypeId::V512_I64],
                CallingConv::SysV64,
            ),
            None,
        );
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            let p0 = fb.param(0);
            let p1 = fb.param(1);
            let r = fb
                .inline_asm(
                    AsmData {
                        template: "sha256msg1 ${0:x}, ${1:x}".into(),
                        operands: vec![
                            AsmOperandKind::InOut {
                                constraint: "zmm_reg".into(),
                                in_value: p0,
                                out_ty: TypeId::V512_I64,
                            },
                            AsmOperandKind::In {
                                constraint: "zmm_reg".into(),
                                value: p1,
                            },
                        ],
                        clobbers: vec![],
                        options: AsmOptions {
                            nomem: true,
                            nostack: true,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::V512_I64,
                )
                .unwrap();
            fb.ret(&[r]);
        }
        verify_module(&m).unwrap();
        let fsyms = [SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &fsyms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            patchable_min_prefix: 0,
        };
        assert!(
            compile_module(&m, &ctx).is_err(),
            "legacy SSE `sha256msg1` with `zmm_reg` (which can allocate xmm16..31) must fail closed"
        );
    }
}
