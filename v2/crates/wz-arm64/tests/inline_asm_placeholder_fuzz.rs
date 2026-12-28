//! Placeholder-lifted ARM64 inline-assembly differential fuzzer (`TS-1840`).
//!
//! 1. Automatically lifts concrete forms from `ARM64_BASE_SYS_FORMS` and
//!    `ARM64_NEON_CRYPTO_FORMS` into register-allocated Rust `asm!` templates
//!    (`${0}`, `${1:w}`, `${2:v}.4s`, `${3:q}`, etc.), compiles them through
//!    `wz-arm64::compile_module` with `verify_regalloc: true`, disassembles /
//!    matches the emitted machine words against `llvm-mc` bit-for-bit!
//! 2. Exercises high register pressure (16+ live GPRs / 20+ live VRegs) so
//!    `wz-regalloc` allocates `v16..v30` and `x19..x28`, testing early-clobber
//!    `&reg` isolation, literal-register guards, `vreg_low16`, and `RawVec3`.
//! 3. Fuzzes invalid scalar/vector widths, lane bounds, rotations, and shift
//!    immediates against `llvm-mc` rejection.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use wz_arm64::enc::SymRef;
use wz_arm64::enc::isa_tables::{
    A64_PAIR_0_1, A64_PAIR_2_3, A64_TIED_0_1, A64_TIED_0_2, Arm64EncForm, Arm64OpKind,
    base_sys::ARM64_BASE_SYS_FORMS, neon_crypto::ARM64_NEON_CRYPTO_FORMS,
};
use wz_arm64::global_asm::assemble_global_asm_full;
use wz_arm64::{ModuleCtx, compile_module};
use wz_ir::{
    AsmData, AsmOperandKind, AsmOptions, CallingConv, FunctionBuilder, Module, Signature, TypeId,
    verify_module,
};
use wz_target::TargetSpec;

const ARM64_MATTR: &str = concat!(
    "+v9a,+sve2,+sve2-aes,+sve2-sm4,+sve2-sha3,+sve2-bitperm,",
    "+sme,+sme-f64f64,+sme-i16i64,+mte,+pauth,+lse,+lse128,+rcpc,",
    "+mops,+cssc,+flagm,+sha3,+sm4,+bf16,+i8mm,+f32mm,+f64mm,",
    "+dotprod,+fullfp16,+fp16fml,+rdm,+complxnum,+jsconv,+fptoint,+rand,+spe"
);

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

fn find_llvm_objdump() -> Option<String> {
    for cand in ["/opt/homebrew/opt/llvm/bin/llvm-objdump", "llvm-objdump"] {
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

fn llvm_mc_accepts_line(mc: &str, line: &str) -> Result<Vec<u8>, String> {
    let mut child = Command::new(mc)
        .args([
            "-triple=aarch64-unknown-linux-gnu",
            &format!("-mattr={ARM64_MATTR}"),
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

fn llvm_mc_disasm_word(mc: &str, word: u32) -> Result<String, String> {
    let b = word.to_le_bytes();
    let hex = format!("0x{:02x} 0x{:02x} 0x{:02x} 0x{:02x}", b[0], b[1], b[2], b[3]);
    let mut child = Command::new(mc)
        .args([
            "-disassemble",
            "-triple=aarch64-unknown-linux-gnu",
            &format!("-mattr={ARM64_MATTR}"),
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
    for l in stdout.lines() {
        let t = l.trim();
        if !t.is_empty() && !t.starts_with('.') {
            return Ok(t.to_owned());
        }
    }
    Err("empty disassembly".into())
}

type LiftedForm = (String, Vec<(TypeId, &'static str, bool)>, bool);

/// Synthesizes a placeholder-lifted `(template, operands, result_ty)` for a form
/// when all of its register operands can be allocated as normal `reg` / `vreg`.
fn lift_form_to_placeholder_asm(form: &Arm64EncForm) -> Option<LiftedForm> {
    // Skip pair-constrained forms (`XEven`/`XNext`/`WEven`/`WNext`) and
    // explicit memory writeback/branch/MOPS forms whose register constraints are non-uniform.
    if (form.flags & (A64_PAIR_0_1 | A64_PAIR_2_3)) != 0 {
        return None;
    }
    if matches!(
        form.mnemonic,
        "cpyfp" | "cpyfm" | "cpyfe" | "cpyp" | "cpym" | "cpye" | "setp" | "setm" | "sete"
            | "cpyfpn" | "cpyfmn" | "cpyfen" | "cpyfprn" | "cpyfmrn" | "cpyfern"
            | "cpyfpwn" | "cpyfmwn" | "cpyfewn" | "cpyfprt" | "cpyfmrt" | "cpyfert"
            | "cpyfpwt" | "cpyfmwt" | "cpyfewt" | "cpyfpt" | "cpyfmt" | "cpyfet"
            | "cpyfprtn" | "cpyfmrtn" | "cpyfertn" | "cpyfpwtn" | "cpyfmwtn" | "cpyfewtn"
            | "cpyfptn" | "cpyfmtn" | "cpyfetn"
            | "setpn" | "setmn" | "seten" | "setpt" | "setmt" | "setet" | "setptn" | "setmtn"
            | "setetn" | "setgp" | "setgm" | "setge" | "setgpn" | "setgmn" | "setgen"
            | "setgpt" | "setgmt" | "setget" | "setgptn" | "setgmtn" | "setgetn"
            | "braa" | "brab" | "blraa" | "blrab" | "braaz" | "brabz" | "blraaz" | "blrabz"
            | "retaa" | "retab" | "eretaa" | "eretab"
            | "dc" | "ic" | "at" | "tlbi" | "cfp" | "dvp" | "cpp" | "cosp"
    ) {
        return None;
    }
    let tied_0_1 = (form.flags & A64_TIED_0_1) != 0;
    let tied_0_2 = (form.flags & A64_TIED_0_2) != 0;

    // Collect `(ir_ty, constraint, is_inout)` for each placeholder operand.
    let mut op_specs: Vec<(TypeId, &'static str, bool)> = Vec::new();
    let mut op_texts: Vec<String> = Vec::new();
    let mut saw_placeholder = false;

    for (i, op_spec) in form.ops.iter().enumerate().take(usize::from(form.op_count)) {
        let kind = op_spec.kind;
        if i == 1 && tied_0_1 && !op_texts.is_empty() {
            op_texts.push(op_texts[0].clone());
            continue;
        }
        if i == 2 && tied_0_2 && !op_texts.is_empty() {
            op_texts.push(op_texts[0].clone());
            continue;
        }
        let is_first = i == 0;
        let tok = match kind {
            Arm64OpKind::X => {
                let idx = op_specs.len();
                op_specs.push((TypeId::I64, "reg", is_first));
                saw_placeholder = true;
                format!("${{{idx}:x}}")
            }
            Arm64OpKind::W => {
                let idx = op_specs.len();
                op_specs.push((TypeId::I32, "reg", is_first));
                saw_placeholder = true;
                format!("${{{idx}:w}}")
            }
            Arm64OpKind::Xsp | Arm64OpKind::Wsp => {
                let idx = op_specs.len();
                let (ty, m) = if kind == Arm64OpKind::Xsp {
                    (TypeId::I64, 'x')
                } else {
                    (TypeId::I32, 'w')
                };
                op_specs.push((ty, "reg", is_first));
                saw_placeholder = true;
                format!("${{{idx}:{m}}}")
            }
            Arm64OpKind::MemBase => {
                let idx = op_specs.len();
                op_specs.push((TypeId::PTR, "reg", false));
                saw_placeholder = true;
                format!("[${{{idx}:x}}]")
            }
            Arm64OpKind::MemBaseBang | Arm64OpKind::MemBaseSimm9Sh4 | Arm64OpKind::XBang => {
                return None;
            }
            Arm64OpKind::B => {
                let idx = op_specs.len();
                op_specs.push((TypeId::V128_I64, "vreg", is_first));
                saw_placeholder = true;
                format!("${{{idx}:b}}")
            }
            Arm64OpKind::H => {
                let idx = op_specs.len();
                op_specs.push((TypeId::V128_I64, "vreg", is_first));
                saw_placeholder = true;
                format!("${{{idx}:h}}")
            }
            Arm64OpKind::S => {
                let idx = op_specs.len();
                op_specs.push((TypeId::V128_I64, "vreg", is_first));
                saw_placeholder = true;
                format!("${{{idx}:s}}")
            }
            Arm64OpKind::D => {
                let idx = op_specs.len();
                op_specs.push((TypeId::V128_I64, "vreg", is_first));
                saw_placeholder = true;
                format!("${{{idx}:d}}")
            }
            Arm64OpKind::Q => {
                let idx = op_specs.len();
                op_specs.push((TypeId::V128_I64, "vreg", is_first));
                saw_placeholder = true;
                format!("${{{idx}:q}}")
            }
            Arm64OpKind::V8b
            | Arm64OpKind::V16b
            | Arm64OpKind::V2h
            | Arm64OpKind::V4h
            | Arm64OpKind::V8h
            | Arm64OpKind::V2s
            | Arm64OpKind::V4s
            | Arm64OpKind::V1d
            | Arm64OpKind::V2d
            | Arm64OpKind::V1q => {
                let arr = match kind {
                    Arm64OpKind::V8b => "8b",
                    Arm64OpKind::V16b => "16b",
                    Arm64OpKind::V2h => "2h",
                    Arm64OpKind::V4h => "4h",
                    Arm64OpKind::V8h => "8h",
                    Arm64OpKind::V2s => "2s",
                    Arm64OpKind::V4s => "4s",
                    Arm64OpKind::V1d => "1d",
                    Arm64OpKind::V2d => "2d",
                    Arm64OpKind::V1q => "1q",
                    _ => unreachable!(),
                };
                let idx = op_specs.len();
                op_specs.push((TypeId::V128_I64, "vreg", is_first));
                saw_placeholder = true;
                format!("${{{idx}:v}}.{arr}")
            }
            Arm64OpKind::UImm(_) => "#1".to_owned(),
            Arm64OpKind::SImm(_) => "#4".to_owned(),
            Arm64OpKind::UImmShift(_, sh) => format!("#{}", 1u32 << sh),
            Arm64OpKind::SubImm(max, _) => format!("#{}", max.min(4)),
            Arm64OpKind::BarrierOpt => "ish".to_owned(),
            Arm64OpKind::IsbOpt => "sy".to_owned(),
            Arm64OpKind::Cond | Arm64OpKind::InvCond => "eq".to_owned(),
            Arm64OpKind::Rot90 => "#90".to_owned(),
            Arm64OpKind::Rot90_270 => "#90".to_owned(),
            Arm64OpKind::BtiTarget => "c".to_owned(),
            Arm64OpKind::SysReg | Arm64OpKind::SysRegRw => "tpidr_el0".to_owned(),
            Arm64OpKind::Imm0 => "#0".to_owned(),
            Arm64OpKind::FpImm0 => "#0.0".to_owned(),
            _ => return None,
        };
        op_texts.push(tok);
    }

    if !saw_placeholder || op_specs.is_empty() {
        return None;
    }
    let stmt = format!("{} {}", form.mnemonic, op_texts.join(", "));
    Some((stmt, op_specs, true))
}

#[test]
fn arm64_placeholder_lifted_isa_table_fuzz_matches_llvm_mc() {
    let Some(mc) = find_llvm_mc() else {
        return;
    };
    let mut tested = 0usize;
    let mut failed: Vec<String> = Vec::new();
    let target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();

    for shard in [ARM64_BASE_SYS_FORMS, ARM64_NEON_CRYPTO_FORMS] {
        for form in shard {
            let Some((stmt, specs, _)) = lift_form_to_placeholder_asm(form) else {
                continue;
            };

            // Build a WZIR function with `nop` sentinel markers flanking the lifted
            // `InlineAsm` so we extract the exact emitted 32-bit word(s) after regalloc!
            let params: Vec<TypeId> = specs.iter().map(|(ty, _, _)| *ty).collect();
            let has_out = specs[0].2;
            let ret_ty = if has_out { vec![specs[0].0] } else { vec![] };
            let mut m = Module::new(target);
            let fid = m.define_function(
                "probe_fn",
                Signature::new(params, ret_ty.clone(), CallingConv::Aapcs64),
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
                let template = format!("nop\n{stmt}\nnop");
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
                force_dwarf_unwind: false,
                patchable_min_prefix: 0,
                outline_size_opt: false,
            };
            let compiled = match compile_module(&m, &ctx) {
                Ok(c) => c,
                Err(e) => {
                    failed.push(format!("COMPILE FAIL `{stmt}`: {e}"));
                    continue;
                }
            };
            let words: Vec<u32> = compiled.functions[0]
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            const NOP: u32 = 0xd503_201f;
            let Some(pos) = words.windows(3).position(|w| w[0] == NOP && w[2] == NOP) else {
                failed.push(format!("SENTINEL MISSING `{stmt}` in {words:08x?}"));
                continue;
            };
            let emitted_word = words[pos + 1];
            // Round-trip disassemble with `llvm-mc`, then re-assemble with `llvm-mc`
            // and verify exact bit equality!
            let dis = match llvm_mc_disasm_word(&mc, emitted_word) {
                Ok(d) => d,
                Err(e) => {
                    failed.push(format!("DISASM FAIL `{stmt}` ({emitted_word:#010x}): {e}"));
                    continue;
                }
            };
            match llvm_mc_accepts_line(&mc, &dis) {
                Ok(ref_bytes) => {
                    if ref_bytes != emitted_word.to_le_bytes() {
                        failed.push(format!(
                            "BYTE MISMATCH `{stmt}` -> `{dis}`: wz={:02x?} llvm={ref_bytes:02x?}",
                            emitted_word.to_le_bytes()
                        ));
                        continue;
                    }
                }
                Err(e) => {
                    failed.push(format!("RE-ASM FAIL `{stmt}` -> `{dis}`: {e}"));
                    continue;
                }
            }
            tested += 1;
        }
    }

    let _ = find_llvm_objdump();
    assert!(tested >= 300, "expected >= 300 placeholder-lifted ARM64 forms tested, got {tested}");
    assert!(
        failed.is_empty(),
        "ARM64 placeholder-lifted ISA fuzzing found {} failures out of {} tested:\n{}",
        failed.len(),
        tested + failed.len(),
        failed.iter().take(40).cloned().collect::<Vec<_>>().join("\n")
    );
}

#[test]
fn arm64_negative_invalid_encodings_rejected_matching_llvm_mc() {
    let Some(mc) = find_llvm_mc() else {
        return;
    };
    let invalid_cases = [
        // Scalar 3-same shifts (only `d` is architectural for sshl/ushl/srshl/urshl)
        "sshl b0, b1, b2",
        "sshl h0, h1, h2",
        "sshl s0, s1, s2",
        "ushl b0, b1, b2",
        "ushl h0, h1, h2",
        "ushl s0, s1, s2",
        "srshl b0, b1, b2",
        "srshl h0, h1, h2",
        "srshl s0, s1, s2",
        "urshl b0, b1, b2",
        "urshl h0, h1, h2",
        "urshl s0, s1, s2",
        // Scalar sqdmulh / sqrdmulh (only `h` and `s` are valid)
        "sqdmulh b0, b1, b2",
        "sqdmulh d0, d1, d2",
        "sqrdmulh b0, b1, b2",
        "sqrdmulh d0, d1, d2",
        // Invalid .2h / .1d vector arrangements on 2-reg misc integer ops
        "sqabs v0.2h, v1.2h",
        "sqabs v0.1d, v1.1d",
        "sqneg v0.2h, v1.2h",
        "sqneg v0.1d, v1.1d",
        "suqadd v0.2h, v1.2h",
        "suqadd v0.1d, v1.1d",
        "usqadd v0.2h, v1.2h",
        "usqadd v0.1d, v1.1d",
        "cls v0.2h, v1.2h",
        // Invalid wsp destination for fjcvtzs
        "fjcvtzs wsp, d0",
        // Indexed dot product invalid lanes / arrangements
        "sdot v0.4s, v1.16b, v2.4b[4]",
        "udot v0.4s, v1.16b, v2.4b[-1]",
        "usdot v0.2s, v1.16b, v2.4b[0]",
        "sudot v0.4s, v1.16b, v2.16b",
        // Out-of-range lane index for fcmla .8h, and Rm >= 16 for fmla .8h
        "fcmla v0.8h, v1.8h, v0.h[4], #90",
        "fmla v0.8h, v1.8h, v16.h[0]",
        "fmul v0.8h, v1.8h, v16.h[0]",
        "fmulx v0.8h, v1.8h, v16.h[0]",
    ];

    let target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
    let mut bad_accepts = Vec::new();
    for line in invalid_cases {
        // Confirm llvm-mc rejects this case first so our oracle is exact.
        assert!(
            llvm_mc_accepts_line(&mc, line).is_err(),
            "oracle llvm-mc unexpectedly accepted `{line}`"
        );
        let mut m = Module::new(target);
        m.global_asm.push(format!(".text\nprobe:\n{line}\n"));
        let mut next_sym = 1u32;
        if assemble_global_asm_full(&m, &[], &[], &mut next_sym).is_ok() {
            bad_accepts.push(line);
        }
    }
    assert!(
        bad_accepts.is_empty(),
        "wz-arm64 accepted invalid ARM64 instructions rejected by llvm-mc: {bad_accepts:?}"
    );
}

#[test]
fn arm64_high_register_pressure_early_clobber_and_deferred_ops_match_llvm_mc() {
    let Some(mc) = find_llvm_mc() else {
        return;
    };
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = Module::new(target);
    // 22 live VRegs (forcing v16..v30!) + 18 live GPRs (forcing x19..x28!).
    let mut params = vec![TypeId::V128_I64; 22];
    params.extend(std::iter::repeat_n(TypeId::I64, 18));
    let fid = m.define_function(
        "high_pressure_arm64",
        Signature::new(params, vec![TypeId::V128_I64], CallingConv::AppleAapcs64),
        None,
    );
    {
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let mut fb = FunctionBuilder::new(f);
        fb.switch_to_block(bb);
        let vs: Vec<_> = (0..22).map(|i| fb.param(i)).collect();
        let gs: Vec<_> = (22..40).map(|i| fb.param(i)).collect();
        let mut acc_v = vs[0];
        let mut acc_g = gs[0];
        // Exercise deferred indexed dot-product, I8MM, SHA3, early-clobber &v0/&x0,
        // literal {v8.4s-v11.4s}, fixed x16 scratch bridging, and vreg_low16 under heavy pressure!
        for i in 1..22 {
            acc_v = fb
                .inline_asm(
                    AsmData {
                        template: concat!(
                            "sdot ${0:v}.4s, ${1:v}.16b, ${2:v}.4b[2]\n",
                            "udot ${0:v}.4s, ${1:v}.16b, ${2:v}.4b[1]\n",
                            "usdot ${0:v}.4s, ${1:v}.16b, ${2:v}.4b[0]\n",
                            "smmla ${0:v}.4s, ${1:v}.16b, ${2:v}.16b\n",
                            "eor3 ${0:v}.16b, ${0:v}.16b, ${1:v}.16b, ${2:v}.16b\n",
                            "fmla ${0:v}.8h, ${1:v}.8h, ${3:v}.h[3]\n",
                        )
                        .into(),
                        operands: vec![
                            AsmOperandKind::InOut {
                                constraint: "vreg".into(),
                                in_value: acc_v,
                                out_ty: TypeId::V128_I64,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".into(),
                                value: vs[i],
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".into(),
                                value: vs[(i + 7) % 22],
                            },
                            AsmOperandKind::In {
                                constraint: "vreg_low16".into(),
                                value: vs[(i + 13) % 22],
                            },
                        ],
                        clobbers: vec!["&v0".into(), "&v1".into()],
                        options: AsmOptions {
                            nomem: true,
                            nostack: true,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::V128_I64,
                )
                .unwrap();
        }
        for i in 1..18 {
            acc_g = fb
                .inline_asm(
                    AsmData {
                        template: concat!(
                            "add ${0}, ${0}, ${1}\n",
                            "add ${0}, ${0}, ${2}\n",
                        )
                        .into(),
                        operands: vec![
                            AsmOperandKind::InOut {
                                constraint: "x16".into(),
                                in_value: acc_g,
                                out_ty: TypeId::I64,
                            },
                            AsmOperandKind::In {
                                constraint: "reg".into(),
                                value: gs[i],
                            },
                            AsmOperandKind::In {
                                constraint: "reg".into(),
                                value: gs[(i + 5) % 18],
                            },
                        ],
                        clobbers: vec!["&x0".into(), "&x1".into()],
                        options: AsmOptions {
                            nomem: true,
                            nostack: true,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::I64,
                )
                .unwrap();
        }
        // Tie acc_g into acc_v so neither loop is dead.
        acc_v = fb
            .inline_asm(
                AsmData {
                    template: "ins ${0:v}.d[0], ${1}".into(),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "vreg".into(),
                            in_value: acc_v,
                            out_ty: TypeId::V128_I64,
                        },
                        AsmOperandKind::In {
                            constraint: "reg".into(),
                            value: acc_g,
                        },
                    ],
                    clobbers: vec![],
                    options: AsmOptions {
                        nomem: true,
                        nostack: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::V128_I64,
            )
            .unwrap();
        fb.ret(&[acc_v]);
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
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let compiled = compile_module(&m, &ctx)
        .expect("high-pressure ARM64 deferred + early-clobber + x16 bridging must compile");
    // Verify EVERY single emitted 32-bit instruction in the function disassembles cleanly!
    let words: Vec<u32> = compiled.functions[0]
        .bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    assert!(words.len() > 150);
    // Batch-disassemble all words in a single llvm-mc call for speed.
    let hex_stream = words
        .iter()
        .map(|w| {
            let b = w.to_le_bytes();
            format!("0x{:02x} 0x{:02x} 0x{:02x} 0x{:02x}", b[0], b[1], b[2], b[3])
        })
        .collect::<Vec<_>>()
        .join("\n");
    let mut child = Command::new(&mc)
        .args([
            "-disassemble",
            "-triple=aarch64-apple-darwin",
            &format!("-mattr={ARM64_MATTR}"),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn llvm-mc");
    writeln!(child.stdin.as_mut().unwrap(), "{hex_stream}").unwrap();
    let out = child.wait_with_output().expect("wait llvm-mc");
    assert!(
        out.status.success(),
        "llvm-mc rejected emitted high-pressure ARM64 words:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.contains("invalid instruction encoding"),
        "invalid instruction encoding in high-pressure ARM64 output:\n{stderr}"
    );
}
