//! Milestone 3B (`wz-x86_64` Inline `asm!` Parity) verification suite:
//! 1. Numeric (`0:`..`9:` multi-def `1f`/`1b`) and named (`.Lfoo:`) local labels + control flow
//!    (`jmp`, all 30 `jcc` aliases, `call`, `ret`/`ret imm16`/`rep ret`, `has_calls` tracking).
//! 2. `AsmOperandKind::Sym` (`call {sym}`, `jmp {sym}`, `lea [rip + {sym}]`, `mov [rip + {sym} + 16]`,
//!    AT&T `{sym}(%rip)` & `{sym}@GOTPCREL(%rip)`) across ELF64 and Win64 COFF relocations.
//! 3. Full memory addressing modes: Intel & AT&T SIB (`[base + idx*scale + disp]`, `[base + idx]`,
//!    `[idx*scale + disp]`, `rsp` index fail-closed), RIP-relative local labels, and `fs:`/`gs:`
//!    segment overrides (`0x64`/`0x65` exact prefix bytes).
//! 4. High-impact x86-64 mnemonics: string ops + `rep`/`repe`/`repne`, `lock cmpxchg16b`/`8b`,
//!    `syscall`/`sysenter`, `endbr64`/`32`, `rdpid`, `rdfsbase`..`wrgsbase`, `cbw`..`cqo` (`cltd`/`cqto`),
//!    `pushfq`/`popfq`/`sahf`/`lahf`/`stc`/`clc`/`cmc`, `movbe`, `prefetch*`/`clflush*`/`clwb`/`xsave*`/`xrstor*`,
//!    `movsx`/`movsxd`/`movzx` + AT&T `movs*`/`movz*`, `movabsq`, `bt`/`bts`/`btr`/`btc`, `shld`/`shrd`,
//!    `adcx`/`adox`, `adc`/`sbb`, BMI1/BMI2 (`mulx`/`rorx`/`shlx`/`shrx`/`sarx`/`andn`/`blsi`/`blsmsk`/`blsr`/
//!    `bzhi`/`pdep`/`pext`), AVX-512 opmask ALU (`kmov*` mem, `kand*`/`kandn*`/`kor*`/`kxor*`/`kxnor*`/`kadd*`/
//!    `knot*`/`kortest*`/`ktest*`/`kshiftl*`/`kshiftr*`/`kunpck*`), and AT&T AMX `tileloadd`/`tilestored` SIB.
//! 5. Native Windows x86-64 hardware execution via `link.exe` for loops, `sym` calls/globals, SIB,
//!    `gs:[0x30]` TEB pointer, string ops, and bit/shift/extend instructions.

use wz_ir::{
    AsmData, AsmOperandKind, AsmOptions, DataSection, GlobalRef, Module, ModuleBuilder, Signature,
    TypeId, verify_module,
};
use wz_obj::RelocKind;
use wz_target::{CallingConv, CpuFeatures, TargetSpec, X86_64Features};
use wz_x86_64::isel::{ModuleInfo, lower_function};
use wz_x86_64::{CompiledFunction, CompiledModule, ModuleCtx, SymRef, compile_module};

fn compile_ir(ir: &Module, pic: bool) -> CompiledModule {
    verify_module(ir).expect("IR module must verify");
    let num_funcs = ir.func_index.len();
    let num_data = ir.data_objects.len();
    let func_syms: Vec<SymRef> = (0..num_funcs as u32).map(SymRef).collect();
    let data_syms: Vec<SymRef> = (0..num_data as u32)
        .map(|i| SymRef(num_funcs as u32 + i))
        .collect();
    let extern_data = vec![false; num_data];
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &data_syms,
        extern_data: &extern_data,
        first_free_sym: (num_funcs + num_data) as u32,
        pic,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    compile_module(ir, &ctx).expect("compile_module must succeed")
}

fn compile_asm_snippet(template: &str, att_syntax: bool, avx512: bool) -> CompiledFunction {
    let mut target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    if avx512 {
        target.features = CpuFeatures::X86_64(X86_64Features::x86_64_v4());
    } else {
        target.features = CpuFeatures::X86_64(X86_64Features::x86_64_v3());
    }
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("snippet", vec![], vec![], CallingConv::SysV64);
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let _ = fb.inline_asm(
            AsmData {
                template: template.to_owned(),
                operands: Vec::new(),
                clobbers: Vec::new(),
                options: AsmOptions {
                    nostack: true,
                    att_syntax,
                    ..AsmOptions::default()
                },
            },
            TypeId::VOID,
        );
        fb.ret(&[]);
        fb.finish();
    }
    let module = mb.finish();
    let compiled = compile_ir(&module, true);
    compiled.functions.into_iter().next().unwrap()
}

fn assert_contains_bytes(haystack: &[u8], needle: &[u8], label: &str) {
    assert!(
        haystack.windows(needle.len()).any(|w| w == needle),
        "{label}: expected bytes {needle:02X?} not found in emitted {haystack:02X?}"
    );
}

// =============================================================================
// 1. Local Labels (Numeric Multi-Def + Named) & Control Flow (`jmp`/`jcc`/`call`/`ret`)
// =============================================================================

#[test]
fn local_numeric_multidef_and_named_labels_with_relaxation() {
    // Multi-def numeric label `1:` with backward `jnz 1b` AND forward `jz 1f`.
    // Post-relaxation:
    //   0: [1:]
    //   0..4:  48 83 C0 01   add rax, 1
    //   4..7:  48 FF C9      dec rcx
    //   7..9:  75 F7         jnz 1b  (0 - 9 = -9 = 0xF7)
    //   9..11: 74 01         jz  1f  (12 - 11 = +1 = 0x01)
    //  11..12: 90            nop
    //  12: [1:]
    let cf = compile_asm_snippet("1:\nadd rax, 1\ndec rcx\njnz 1b\njz 1f\nnop\n1:", false, false);
    assert_contains_bytes(
        &cf.bytes,
        &[
            0x48, 0x83, 0xC0, 0x01, 0x48, 0xFF, 0xC9, 0x75, 0xF7, 0x74, 0x01, 0x90,
        ],
        "numeric multi-def 1b/1f loop",
    );

    // Named local labels `.Lloop:` / `.Ldone:` with forward `je` and backward `jmp`.
    //   0..3:  48 85 C9      test rcx, rcx
    //   3..5:  74 09         je .Ldone (14 - 5 = +9)
    //   5..8:  48 01 C8      add rax, rcx
    //   8..12: 48 83 E9 01   sub rcx, 1
    //  12..14: EB F2         jmp .Lloop (0 - 14 = -14 = 0xF2)
    //  14: [.Ldone:]
    let cf_named = compile_asm_snippet(
        ".Lloop:\ntest rcx, rcx\nje .Ldone\nadd rax, rcx\nsub rcx, 1\njmp .Lloop\n.Ldone:",
        false,
        false,
    );
    assert_contains_bytes(
        &cf_named.bytes,
        &[
            0x48, 0x85, 0xC9, 0x74, 0x09, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xE9, 0x01, 0xEB, 0xF2,
        ],
        "named .Lloop/.Ldone loop",
    );

    // Same-line label + AT&T syntax.
    let cf_att = compile_asm_snippet("1: decq %rcx; jnz 1b", true, false);
    assert_contains_bytes(&cf_att.bytes, &[0x48, 0xFF, 0xC9, 0x75, 0xFB], "AT&T 1: decq; jnz 1b");
}

#[test]
fn control_flow_all_jcc_aliases_indirect_jmp_call_ret_and_has_calls() {
    let jcc_cases: &[(&str, u8)] = &[
        ("jo", 0x70),
        ("jno", 0x71),
        ("jb", 0x72),
        ("jnae", 0x72),
        ("jc", 0x72),
        ("jae", 0x73),
        ("jnb", 0x73),
        ("jnc", 0x73),
        ("je", 0x74),
        ("jz", 0x74),
        ("jne", 0x75),
        ("jnz", 0x75),
        ("jbe", 0x76),
        ("jna", 0x76),
        ("ja", 0x77),
        ("jnbe", 0x77),
        ("js", 0x78),
        ("jns", 0x79),
        ("jp", 0x7A),
        ("jpe", 0x7A),
        ("jnp", 0x7B),
        ("jpo", 0x7B),
        ("jl", 0x7C),
        ("jnge", 0x7C),
        ("jge", 0x7D),
        ("jnl", 0x7D),
        ("jle", 0x7E),
        ("jng", 0x7E),
        ("jg", 0x7F),
        ("jnle", 0x7F),
    ];
    for &(mnem, expected_op) in jcc_cases {
        let tmpl = format!("{mnem} 1f\nnop\n1:");
        let cf = compile_asm_snippet(&tmpl, false, false);
        assert_contains_bytes(&cf.bytes, &[expected_op, 0x01, 0x90], mnem);
    }

    // Indirect jmp/call (reg + SIB mem) + ret/ret imm16/rep ret (Intel & AT&T).
    let cf_intel = compile_asm_snippet(
        "jmp rax; call rcx; jmp qword ptr [rdi + rcx*8 + 16]; call qword ptr [rdi + 8]; ret 16; rep ret; ret",
        false,
        false,
    );
    assert_contains_bytes(
        &cf_intel.bytes,
        &[
            0xFF, 0xE0, // jmp rax
            0xFF, 0xD1, // call rcx
            0xFF, 0x64, 0xCF, 0x10, // jmp [rdi + rcx*8 + 16]
            0xFF, 0x57, 0x08, // call [rdi + 8]
            0xC2, 0x10, 0x00, // ret 16
            0xF3, 0xC3, // rep ret
            0xC3, // ret
        ],
        "Intel indirect jmp/call/ret forms",
    );

    let cf_att = compile_asm_snippet("jmpq *%rax; callq *8(%rdi); retq", true, false);
    assert_contains_bytes(
        &cf_att.bytes,
        &[0xFF, 0xE0, 0xFF, 0x57, 0x08, 0xC3],
        "AT&T jmpq/callq/retq",
    );

    // Verify `LoweredFunc::has_calls` is `true` iff inline asm contains `call`.
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let with_call = mb.declare_function("with_call", vec![], vec![], CallingConv::SysV64);
    {
        let mut fb = mb.build_function(with_call);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let _ = fb.inline_asm(
            AsmData {
                template: "call 1f\n1:\npop rax".to_owned(),
                operands: Vec::new(),
                clobbers: Vec::new(),
                options: AsmOptions::default(),
            },
            TypeId::VOID,
        );
        fb.ret(&[]);
        fb.finish();
    }
    let no_call = mb.declare_function("no_call", vec![], vec![], CallingConv::SysV64);
    {
        let mut fb = mb.build_function(no_call);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let _ = fb.inline_asm(
            AsmData {
                template: "jmp 1f\n1:\nnop".to_owned(),
                operands: Vec::new(),
                clobbers: Vec::new(),
                options: AsmOptions {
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
    let mi = ModuleInfo::new(&module, vec![SymRef(0), SymRef(1)], vec![], vec![], 2);
    let lowered_call = lower_function(&mi, &module.functions[0]).unwrap();
    let lowered_no_call = lower_function(&mi, &module.functions[1]).unwrap();
    assert!(lowered_call.has_calls, "inline asm `call` must set has_calls");
    assert!(!lowered_no_call.has_calls, "inline asm without `call` must not set has_calls");
}

// =============================================================================
// 2. `AsmOperandKind::Sym` (Direct `call`/`jmp` + RIP-relative `lea`/`mov`/`@GOTPCREL`)
// =============================================================================

#[test]
fn sym_operand_relocations_elf_and_coff() {
    for (triple, cc, is_coff) in [
        ("x86_64-unknown-linux-gnu", CallingConv::SysV64, false),
        ("x86_64-pc-windows-msvc", CallingConv::Win64, true),
    ] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut mb = ModuleBuilder::new(target);
        let ext_fn = mb.declare_extern("ext_callee", Signature::new(vec![], vec![], cc));
        let global_data = mb.add_data(
            "global_table",
            8,
            DataSection::Rodata,
            0x0102_0304_0506_0708u64.to_le_bytes().to_vec(),
        );

        let f_call = mb.declare_function("test_call_sym", vec![], vec![], cc);
        {
            let mut fb = mb.build_function(f_call);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let _ = fb.inline_asm(
                AsmData {
                    template: "call {0}".to_owned(),
                    operands: vec![AsmOperandKind::Sym(GlobalRef::Func(ext_fn))],
                    clobbers: Vec::new(),
                    options: AsmOptions::default(),
                },
                TypeId::VOID,
            );
            fb.ret(&[]);
            fb.finish();
        }

        let f_lea = mb.declare_function("test_lea_sym", vec![], vec![TypeId::I64], cc);
        {
            let mut fb = mb.build_function(f_lea);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let out = fb
                .inline_asm(
                    AsmData {
                        template: "lea {0}, [rip + {1}]".to_owned(),
                        operands: vec![
                            AsmOperandKind::Out {
                                constraint: "rax".to_owned(),
                                ty: TypeId::I64,
                            },
                            AsmOperandKind::Sym(GlobalRef::Data(global_data)),
                        ],
                        clobbers: Vec::new(),
                        options: AsmOptions {
                            nostack: true,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::I64,
                )
                .unwrap();
            fb.ret(&[out]);
            fb.finish();
        }

        let f_mov_addend = mb.declare_function("test_mov_sym_addend", vec![], vec![TypeId::I64], cc);
        {
            let mut fb = mb.build_function(f_mov_addend);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let out = fb
                .inline_asm(
                    AsmData {
                        template: "mov {0}, qword ptr [rip + {1} + 16]".to_owned(),
                        operands: vec![
                            AsmOperandKind::Out {
                                constraint: "rax".to_owned(),
                                ty: TypeId::I64,
                            },
                            AsmOperandKind::Sym(GlobalRef::Data(global_data)),
                        ],
                        clobbers: Vec::new(),
                        options: AsmOptions {
                            nostack: true,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::I64,
                )
                .unwrap();
            fb.ret(&[out]);
            fb.finish();
        }

        let f_att = mb.declare_function("test_att_sym", vec![], vec![TypeId::I64], cc);
        {
            let mut fb = mb.build_function(f_att);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let out = fb
                .inline_asm(
                    AsmData {
                        template: "leaq {1}(%rip), {0}\nmovq {2}@GOTPCREL(%rip), %rcx".to_owned(),
                        operands: vec![
                            AsmOperandKind::Out {
                                constraint: "rax".to_owned(),
                                ty: TypeId::I64,
                            },
                            AsmOperandKind::Sym(GlobalRef::Data(global_data)),
                            AsmOperandKind::Sym(GlobalRef::Func(ext_fn)),
                        ],
                        clobbers: Vec::new(),
                        options: AsmOptions {
                            nostack: true,
                            att_syntax: true,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::I64,
                )
                .unwrap();
            fb.ret(&[out]);
            fb.finish();
        }

        let module = mb.finish();
        let compiled = compile_ir(&module, true);
        let find_fn = |id| compiled.functions.iter().find(|f| f.func == id).unwrap();

        let cf_call = find_fn(f_call);
        assert_contains_bytes(&cf_call.bytes, &[0xE8, 0, 0, 0, 0], "call {sym}");
        assert_eq!(cf_call.relocs.len(), 1);
        assert_eq!(
            cf_call.relocs[0].kind,
            if is_coff {
                RelocKind::CoffRel32
            } else {
                RelocKind::CallRel32
            }
        );

        let cf_lea = find_fn(f_lea);
        assert_contains_bytes(&cf_lea.bytes, &[0x48, 0x8D, 0x05, 0, 0, 0, 0], "lea [rip + sym]");
        assert_eq!(cf_lea.relocs.len(), 1);
        assert_eq!(
            cf_lea.relocs[0].kind,
            if is_coff {
                RelocKind::CoffRel32
            } else {
                RelocKind::PcRel32
            }
        );
        assert_eq!(cf_lea.relocs[0].addend, if is_coff { 0 } else { -4 });

        let cf_mov = find_fn(f_mov_addend);
        assert_contains_bytes(&cf_mov.bytes, &[0x48, 0x8B, 0x05, 0, 0, 0, 0], "mov [rip + sym + 16]");
        assert_eq!(cf_mov.relocs.len(), 1);
        assert_eq!(cf_mov.relocs[0].addend, if is_coff { 16 } else { 12 });

        let cf_att = find_fn(f_att);
        assert_eq!(cf_att.relocs.len(), 2);
        assert_eq!(
            cf_att.relocs[1].kind,
            if is_coff {
                RelocKind::CoffRel32
            } else {
                RelocKind::GotLoadPcRel32
            }
        );
    }
}

// =============================================================================
// 3. Full Memory Addressing Modes: SIB, RIP-Relative Label, `fs:`/`gs:` Overrides
// =============================================================================

#[test]
fn sib_rip_label_and_fs_gs_segment_override_encodings() {
    // Intel SIB forms
    let cf_sib = compile_asm_snippet(
        "mov rax, qword ptr [rdi + rsi*4 + 16]; \
         mov rax, qword ptr [rdi + rsi]; \
         mov rax, qword ptr [rsi*8 + 32]; \
         mov rax, qword ptr [rbp + rcx]; \
         mov rax, qword ptr [rsp + rcx*2 + 8]",
        false,
        false,
    );
    assert_contains_bytes(
        &cf_sib.bytes,
        &[
            0x48, 0x8B, 0x44, 0xB7, 0x10, // mov rax, [rdi + rsi*4 + 16]
            0x48, 0x8B, 0x04, 0x37, // mov rax, [rdi + rsi]
            0x48, 0x8B, 0x04, 0xF5, 0x20, 0x00, 0x00, 0x00, // mov rax, [rsi*8 + 32]
            0x48, 0x8B, 0x04, 0x29, // mov rax, [rbp + rcx] (canonical swap)
            0x48, 0x8B, 0x44, 0x4C, 0x08, // mov rax, [rsp + rcx*2 + 8]
        ],
        "Intel SIB addressing modes",
    );

    // AT&T SIB forms produce bit-identical bytes
    let cf_sib_att = compile_asm_snippet(
        "movq 16(%rdi, %rsi, 4), %rax; movq (%rdi, %rsi), %rax; movq 32(, %rsi, 8), %rax",
        true,
        false,
    );
    assert_contains_bytes(
        &cf_sib_att.bytes,
        &[
            0x48, 0x8B, 0x44, 0xB7, 0x10, 0x48, 0x8B, 0x04, 0x37, 0x48, 0x8B, 0x04, 0xF5, 0x20,
            0x00, 0x00, 0x00,
        ],
        "AT&T SIB addressing modes",
    );

    // RIP-relative local label (Intel & AT&T)
    let cf_rip_intel = compile_asm_snippet("lea rax, [rip + 1f]\nnop\n1:", false, false);
    assert_contains_bytes(
        &cf_rip_intel.bytes,
        &[0x48, 0x8D, 0x05, 0x01, 0x00, 0x00, 0x00, 0x90],
        "Intel lea [rip + 1f]",
    );
    let cf_rip_att = compile_asm_snippet("leaq 1f(%rip), %rax\nnop\n1:", true, false);
    assert_contains_bytes(
        &cf_rip_att.bytes,
        &[0x48, 0x8D, 0x05, 0x01, 0x00, 0x00, 0x00, 0x90],
        "AT&T leaq 1f(%rip)",
    );

    // Segment overrides (`fs:` = 0x64, `gs:` = 0x65): Intel & AT&T
    let cf_seg_intel = compile_asm_snippet(
        "mov rax, qword ptr gs:[0x30]; \
         mov rax, qword ptr fs:[0x28]; \
         mov rax, qword ptr gs:[rcx + 0x10]; \
         mov rax, qword ptr fs:[rcx + rdx*8 + 0x10]",
        false,
        false,
    );
    let expected_seg: &[u8] = &[
        0x65, 0x48, 0x8B, 0x04, 0x25, 0x30, 0x00, 0x00, 0x00, // gs:[0x30]
        0x64, 0x48, 0x8B, 0x04, 0x25, 0x28, 0x00, 0x00, 0x00, // fs:[0x28]
        0x65, 0x48, 0x8B, 0x41, 0x10, // gs:[rcx + 0x10]
        0x64, 0x48, 0x8B, 0x44, 0xD1, 0x10, // fs:[rcx + rdx*8 + 0x10]
    ];
    assert_contains_bytes(&cf_seg_intel.bytes, expected_seg, "Intel fs:/gs: overrides");

    let cf_seg_att = compile_asm_snippet(
        "movq %gs:0x30, %rax; movq %fs:0x28, %rax; movq %gs:0x10(%rcx), %rax; movq %fs:0x10(%rcx, %rdx, 8), %rax",
        true,
        false,
    );
    assert_contains_bytes(&cf_seg_att.bytes, expected_seg, "AT&T %fs:/%gs: overrides");

    // Fail-closed: `rsp` cannot be a scaled SIB index.
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("bad_sib", vec![], vec![], CallingConv::SysV64);
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let _ = fb.inline_asm(
            AsmData {
                template: "mov rax, qword ptr [rdi + rsp*2]".to_owned(),
                operands: Vec::new(),
                clobbers: Vec::new(),
                options: AsmOptions {
                    nostack: true,
                    ..AsmOptions::default()
                },
            },
            TypeId::VOID,
        );
        fb.ret(&[]);
        fb.finish();
    }
    let bad_mod = mb.finish();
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
    };
    assert!(
        compile_module(&bad_mod, &ctx).is_err(),
        "[rdi + rsp*2] must fail closed"
    );
}

// =============================================================================
// 4. High-Impact x86-64 Mnemonics, AVX-512 Opmask ALU, AT&T Parity & AMX AT&T SIB
// =============================================================================

#[test]
fn string_atomic_system_security_flags_movbe_cache_encodings() {
    // String ops + rep/repe/repne
    let cf_str = compile_asm_snippet(
        "rep movsb; rep movsw; rep movsd; rep movsq; \
         rep stosb; rep stosw; rep stosd; rep stosq; \
         lodsb; lodsq; repe cmpsb; repne scasb",
        false,
        false,
    );
    assert_contains_bytes(
        &cf_str.bytes,
        &[
            0xF3, 0xA4, // rep movsb
            0xF3, 0x66, 0xA5, // rep movsw
            0xF3, 0xA5, // rep movsd
            0xF3, 0x48, 0xA5, // rep movsq
            0xF3, 0xAA, // rep stosb
            0xF3, 0x66, 0xAB, // rep stosw
            0xF3, 0xAB, // rep stosd
            0xF3, 0x48, 0xAB, // rep stosq
            0xAC, // lodsb
            0x48, 0xAD, // lodsq
            0xF3, 0xA6, // repe cmpsb
            0xF2, 0xAE, // repne scasb
        ],
        "string ops + rep prefixes",
    );
    let cf_str_att = compile_asm_snippet("rep movsl; rep stosl", true, false);
    assert_contains_bytes(&cf_str_att.bytes, &[0xF3, 0xA5, 0xF3, 0xAB], "AT&T rep movsl/stosl");

    // Atomics, system, CET, RDPID, FSGSBASE, sign-ext, flags
    let cf_sys = compile_asm_snippet(
        "lock cmpxchg16b [rdi]; lock cmpxchg16b [rdi + rcx*8]; lock cmpxchg8b [rdi]; \
         syscall; sysenter; endbr64; endbr32; \
         rdpid rax; rdpid r8; \
         rdfsbase rax; rdgsbase r8; wrfsbase eax; wrgsbase rax; \
         cbw; cwde; cdqe; cwd; cdq; cqo; \
         pushfq; popfq; sahf; lahf; stc; clc; cmc",
        false,
        false,
    );
    assert_contains_bytes(
        &cf_sys.bytes,
        &[
            0xF0, 0x48, 0x0F, 0xC7, 0x0F, // lock cmpxchg16b [rdi]
            0xF0, 0x48, 0x0F, 0xC7, 0x0C, 0xCF, // lock cmpxchg16b [rdi + rcx*8]
            0xF0, 0x0F, 0xC7, 0x0F, // lock cmpxchg8b [rdi]
            0x0F, 0x05, // syscall
            0x0F, 0x34, // sysenter
            0xF3, 0x0F, 0x1E, 0xFA, // endbr64
            0xF3, 0x0F, 0x1E, 0xFB, // endbr32
            0xF3, 0x0F, 0xC7, 0xF8, // rdpid rax
            0xF3, 0x41, 0x0F, 0xC7, 0xF8, // rdpid r8
            0xF3, 0x48, 0x0F, 0xAE, 0xC0, // rdfsbase rax
            0xF3, 0x49, 0x0F, 0xAE, 0xC8, // rdgsbase r8
            0xF3, 0x0F, 0xAE, 0xD0, // wrfsbase eax
            0xF3, 0x48, 0x0F, 0xAE, 0xD8, // wrgsbase rax
            0x66, 0x98, // cbw
            0x98, // cwde
            0x48, 0x98, // cdqe
            0x66, 0x99, // cwd
            0x99, // cdq
            0x48, 0x99, // cqo
            0x9C, // pushfq
            0x9D, // popfq
            0x9E, // sahf
            0x9F, // lahf
            0xF9, // stc
            0xF8, // clc
            0xF5, // cmc
        ],
        "system/atomic/CET/FSGSBASE/flags encodings",
    );
    let cf_att_conv = compile_asm_snippet("cltd; cqto", true, false);
    assert_contains_bytes(&cf_att_conv.bytes, &[0x99, 0x48, 0x99], "AT&T cltd/cqto");

    // MOVBE, Prefetch, Cache, XSAVE/XRSTOR
    let cf_mem = compile_asm_snippet(
        "movbe rax, qword ptr [rdi + rcx*8]; movbe qword ptr [rdi], rax; \
         movbe eax, dword ptr [rdi]; movbe ax, word ptr [rdi]; \
         prefetchnta [rdi]; prefetcht0 [rdi]; prefetcht1 [rdi]; prefetcht2 [rdi]; prefetchw [rdi]; \
         clflush [rdi]; clflushopt [rdi]; clwb [rdi]; \
         xsave [rdi]; xsave64 [rdi]; xrstor [rdi]; xrstor64 [rdi]",
        false,
        false,
    );
    assert_contains_bytes(
        &cf_mem.bytes,
        &[
            0x48, 0x0F, 0x38, 0xF0, 0x04, 0xCF, // movbe rax, [rdi + rcx*8]
            0x48, 0x0F, 0x38, 0xF1, 0x07, // movbe [rdi], rax
            0x0F, 0x38, 0xF0, 0x07, // movbe eax, [rdi]
            0x66, 0x0F, 0x38, 0xF0, 0x07, // movbe ax, [rdi]
            0x0F, 0x18, 0x07, // prefetchnta [rdi]
            0x0F, 0x18, 0x0F, // prefetcht0 [rdi]
            0x0F, 0x18, 0x17, // prefetcht1 [rdi]
            0x0F, 0x18, 0x1F, // prefetcht2 [rdi]
            0x0F, 0x0D, 0x0F, // prefetchw [rdi]
            0x0F, 0xAE, 0x3F, // clflush [rdi]
            0x66, 0x0F, 0xAE, 0x3F, // clflushopt [rdi]
            0x66, 0x0F, 0xAE, 0x37, // clwb [rdi]
            0x0F, 0xAE, 0x27, // xsave [rdi]
            0x48, 0x0F, 0xAE, 0x27, // xsave64 [rdi]
            0x0F, 0xAE, 0x2F, // xrstor [rdi]
            0x48, 0x0F, 0xAE, 0x2F, // xrstor64 [rdi]
        ],
        "movbe/prefetch/clflush/clwb/xsave/xrstor",
    );
}

#[test]
fn bit_shift_extend_adx_bmi_opmask_and_amx_att_sib_encodings() {
    // Sign/zero-extend, movabsq, bt/bts/btr/btc, shld/shrd, adcx/adox, BMI1/BMI2
    let cf_intel = compile_asm_snippet(
        "movsx rax, bl; movsxd rax, ecx; movzx eax, byte ptr [rdi + rsi*2]; \
         bt rax, rcx; bt rax, 7; bt qword ptr [rdi + rsi*8], rcx; \
         bts qword ptr [rdi + rsi*8], 3; btr rax, rcx; btc rax, 5; \
         shld rax, rdx, 8; shld rax, rdx, cl; shrd rax, rdx, 4; shrd rax, rdx, cl; \
         adcx rax, rcx; adox rax, rcx; \
         mulx rax, rcx, r8; rorx rax, rcx, 7; \
         shlx rax, rcx, rdx; shrx rax, rcx, rdx; sarx rax, rcx, rdx; \
         andn rax, rcx, rdx; blsi rax, rcx; blsmsk rax, rcx; blsr rax, rcx; \
         bzhi rax, rcx, rdx; pdep rax, rcx, rdx; pext rax, rcx, rdx",
        false,
        false,
    );
    assert_contains_bytes(
        &cf_intel.bytes,
        &[
            0x48, 0x0F, 0xBE, 0xC3, // movsx rax, bl
            0x48, 0x63, 0xC1, // movsxd rax, ecx
            0x0F, 0xB6, 0x04, 0x77, // movzx eax, byte ptr [rdi + rsi*2]
            0x48, 0x0F, 0xA3, 0xC8, // bt rax, rcx
            0x48, 0x0F, 0xBA, 0xE0, 0x07, // bt rax, 7
            0x48, 0x0F, 0xA3, 0x0C, 0xF7, // bt [rdi + rsi*8], rcx
            0x48, 0x0F, 0xBA, 0x2C, 0xF7, 0x03, // bts [rdi + rsi*8], 3
            0x48, 0x0F, 0xB3, 0xC8, // btr rax, rcx
            0x48, 0x0F, 0xBA, 0xF8, 0x05, // btc rax, 5
            0x48, 0x0F, 0xA4, 0xD0, 0x08, // shld rax, rdx, 8
            0x48, 0x0F, 0xA5, 0xD0, // shld rax, rdx, cl
            0x48, 0x0F, 0xAC, 0xD0, 0x04, // shrd rax, rdx, 4
            0x48, 0x0F, 0xAD, 0xD0, // shrd rax, rdx, cl
            0x66, 0x48, 0x0F, 0x38, 0xF6, 0xC1, // adcx rax, rcx
            0xF3, 0x48, 0x0F, 0x38, 0xF6, 0xC1, // adox rax, rcx
            0xC4, 0xC2, 0xF3, 0xF6, 0xC0, // mulx rax, rcx, r8
            0xC4, 0xE3, 0xFB, 0xF0, 0xC1, 0x07, // rorx rax, rcx, 7
            0xC4, 0xE2, 0xE9, 0xF7, 0xC1, // shlx rax, rcx, rdx
            0xC4, 0xE2, 0xEB, 0xF7, 0xC1, // shrx rax, rcx, rdx
            0xC4, 0xE2, 0xEA, 0xF7, 0xC1, // sarx rax, rcx, rdx
            0xC4, 0xE2, 0xF0, 0xF2, 0xC2, // andn rax, rcx, rdx
            0xC4, 0xE2, 0xF8, 0xF3, 0xD9, // blsi rax, rcx
            0xC4, 0xE2, 0xF8, 0xF3, 0xD1, // blsmsk rax, rcx
            0xC4, 0xE2, 0xF8, 0xF3, 0xC9, // blsr rax, rcx
            0xC4, 0xE2, 0xE8, 0xF5, 0xC1, // bzhi rax, rcx, rdx
            0xC4, 0xE2, 0xF3, 0xF5, 0xC2, // pdep rax, rcx, rdx
            0xC4, 0xE2, 0xF2, 0xF5, 0xC2, // pext rax, rcx, rdx
        ],
        "bit/shift/extend/adx/bmi1/bmi2 encodings",
    );

    // AT&T explicit movs*/movz*, movabsq, shldq/shrdq
    let cf_att = compile_asm_snippet(
        "movsbl (%rdi), %eax; movsbq (%rdi), %rax; movswl (%rdi), %eax; movswq (%rdi), %rax; \
         movslq (%rdi), %rax; movzbl (%rdi), %eax; movzbq (%rdi), %rax; movzwl (%rdi), %eax; \
         movzwq (%rdi), %rax; movabsq $0x1122334455667788, %rax; \
         shldq $8, %rdx, %rax; shrdq %cl, %rdx, %rax",
        true,
        false,
    );
    assert_contains_bytes(
        &cf_att.bytes,
        &[
            0x0F, 0xBE, 0x07, // movsbl
            0x48, 0x0F, 0xBE, 0x07, // movsbq
            0x0F, 0xBF, 0x07, // movswl
            0x48, 0x0F, 0xBF, 0x07, // movswq
            0x48, 0x63, 0x07, // movslq
            0x0F, 0xB6, 0x07, // movzbl
            0x48, 0x0F, 0xB6, 0x07, // movzbq
            0x0F, 0xB7, 0x07, // movzwl
            0x48, 0x0F, 0xB7, 0x07, // movzwq
            0x48, 0xB8, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, // movabsq
            0x48, 0x0F, 0xA4, 0xD0, 0x08, // shldq
            0x48, 0x0F, 0xAD, 0xD0, // shrdq
        ],
        "AT&T movs*/movz*/movabsq/shldq/shrdq",
    );

    // AVX-512 opmask ALU + memory kmov*
    let cf_k = compile_asm_snippet(
        "kmovw k1, word ptr [rdi]; kmovq qword ptr [rdi], k2; \
         kandw k1, k2, k3; kandnq k1, k2, k3; korb k1, k2, k3; kxord k1, k2, k3; \
         kxnorw k1, k2, k3; kaddw k1, k2, k3; \
         knotw k1, k2; kortestw k1, k2; ktestq k1, k2; \
         kshiftlw k1, k2, 3; kshiftrq k1, k2, 5; kunpckbw k1, k2, k3",
        false,
        true,
    );
    assert_contains_bytes(
        &cf_k.bytes,
        &[
            0xC5, 0xF8, 0x90, 0x0F, // kmovw k1, [rdi]
            0xC4, 0xE1, 0xF8, 0x91, 0x17, // kmovq [rdi], k2
            0xC5, 0xEC, 0x41, 0xCB, // kandw k1, k2, k3
            0xC4, 0xE1, 0xEC, 0x42, 0xCB, // kandnq k1, k2, k3
            0xC5, 0xED, 0x45, 0xCB, // korb k1, k2, k3
            0xC4, 0xE1, 0xED, 0x47, 0xCB, // kxord k1, k2, k3
            0xC5, 0xEC, 0x46, 0xCB, // kxnorw k1, k2, k3
            0xC5, 0xEC, 0x4A, 0xCB, // kaddw k1, k2, k3
            0xC5, 0xF8, 0x44, 0xCA, // knotw k1, k2
            0xC5, 0xF8, 0x98, 0xCA, // kortestw k1, k2
            0xC4, 0xE1, 0xF8, 0x99, 0xCA, // ktestq k1, k2
            0xC4, 0xE3, 0xF9, 0x32, 0xCA, 0x03, // kshiftlw k1, k2, 3
            0xC4, 0xE3, 0xF9, 0x31, 0xCA, 0x05, // kshiftrq k1, k2, 5
            0xC5, 0xED, 0x4B, 0xCB, // kunpckbw k1, k2, k3
        ],
        "AVX-512 opmask ALU + kmov mem",
    );

    // AT&T AMX tileloadd / tilestored SIB syntax
    let cf_amx_att = compile_asm_snippet(
        "tileloadd (%rax, %rdx, 1), %tmm2; \
         tileloadd (%rax, %rdx, 4), %tmm2; \
         tilestored %tmm6, (%rax, %rdx, 1); \
         tilestored %tmm6, 16(%r8, %r9, 4)",
        true,
        true,
    );
    assert_contains_bytes(
        &cf_amx_att.bytes,
        &[
            0xC4, 0xE2, 0x7B, 0x4B, 0x14, 0x10, // tileloadd (%rax,%rdx,1), %tmm2
            0xC4, 0xE2, 0x7B, 0x4B, 0x14, 0x90, // tileloadd (%rax,%rdx,4), %tmm2
            0xC4, 0xE2, 0x7A, 0x4B, 0x34, 0x10, // tilestored %tmm6, (%rax,%rdx,1)
            0xC4, 0x82, 0x7A, 0x4B, 0x74, 0x88, 0x10, // tilestored %tmm6, 16(%r8,%r9,4)
        ],
        "AT&T AMX tileloadd/tilestored SIB",
    );
}

// =============================================================================
// 5. Live Native Windows x86-64 Execution (`link.exe` + Hardware Verification)
// =============================================================================

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
mod win64_live {
    use std::path::PathBuf;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    use wz_ir::{
        AsmData, AsmOperandKind, AsmOptions, DataSection, GlobalRef, ICmpPred, InstFlags, Linkage,
        Module, ModuleBuilder, Opcode, TypeId, verify_module,
    };
    use wz_obj::{
        DataObject, DefinedFunction, Linkage as ObjLinkage, ObjSymbolId, ObjectModule,
        ObjectOptions, SectionKind, SymbolDecl, SymbolKind, Visibility as ObjVisibility,
        write_object,
    };
    use wz_target::{CallingConv, TargetSpec};
    use wz_x86_64::{ModuleCtx, SymRef, compile_module};

    static UNIQUE_ID: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn make_temp_dir(tag: &str) -> TempDirGuard {
        let n = UNIQUE_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "wz_x86_64_asm_parity_{}_{}_{}",
            tag,
            std::process::id(),
            n
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        TempDirGuard(dir)
    }

    fn compile_and_run_win64(tag: &str, ir: &Module) -> i32 {
        verify_module(ir).expect("IR must verify");
        let num_funcs = ir.func_index.len();
        let num_data = ir.data_objects.len();
        let func_syms: Vec<SymRef> = (0..num_funcs as u32).map(SymRef).collect();
        let data_syms: Vec<SymRef> = (0..num_data as u32)
            .map(|i| SymRef(num_funcs as u32 + i))
            .collect();
        let extern_data = vec![false; num_data];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &data_syms,
            extern_data: &extern_data,
            first_free_sym: (num_funcs + num_data) as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            patchable_min_prefix: 0,
        };
        let compiled = compile_module(ir, &ctx).expect("compile_module");

        let mut obj = ObjectModule::new(ir.target);
        for (idx, entry) in ir.func_index.iter().enumerate() {
            let id = ObjSymbolId(func_syms[idx].0);
            if let wz_ir::FuncEntry::Defined(fi) = *entry {
                let f = &ir.functions[fi as usize];
                let cf = compiled
                    .functions
                    .iter()
                    .find(|c| c.func == f.id)
                    .expect("compiled func");
                let linkage = match f.meta.linkage {
                    Linkage::Internal | Linkage::Private => ObjLinkage::Local,
                    _ => ObjLinkage::Global,
                };
                obj.functions.push(DefinedFunction {
                    symbol: SymbolDecl {
                        id,
                        name: f.name.clone(),
                        linkage,
                        visibility: ObjVisibility::Default,
                        kind: SymbolKind::Function,
                        weak_import: false,
                        verbatim_name: false,
                    },
                    bytes: cf.bytes.clone(),
                    align: cf.align,
                    relocs: cf.relocs.clone(),
                    unwind: Some(cf.unwind.clone()),
                    cold: false,
                    address_significant: true,
                    comdat: None,
                    section_override: None,
                    line_entries: Vec::new(),
                    local_vars: Vec::new(),
                });
            }
        }
        for (idx, d) in ir.data_objects.iter().enumerate() {
            let id = ObjSymbolId(data_syms[idx].0);
            let section = match d.section {
                DataSection::Rodata => SectionKind::Rodata,
                DataSection::Data => SectionKind::Data,
                DataSection::Bss => SectionKind::Bss,
                _ => SectionKind::Data,
            };
            obj.data.push(DataObject {
                symbol: SymbolDecl {
                    id,
                    name: d.name.clone(),
                    linkage: ObjLinkage::Local,
                    visibility: ObjVisibility::Default,
                    kind: SymbolKind::Data,
                    weak_import: false,
                    verbatim_name: false,
                },
                section,
                bytes: d.bytes.clone(),
                zero_fill_len: 0,
                align: d.align.max(1),
                relocs: Vec::new(),
                address_significant: true,
                comdat: None,
                section_override: None,
            });
        }
        let coff = write_object(&ir.target, &obj, &ObjectOptions::default()).expect("write_object");

        let dir = make_temp_dir(tag);
        let obj_path = dir.0.join("test.obj");
        let exe_path = dir.0.join("test.exe");
        std::fs::write(&obj_path, &coff).expect("write test.obj");

        let link = Command::new("link.exe")
            .arg("/NOLOGO")
            .arg("/SUBSYSTEM:CONSOLE")
            .arg("/INCREMENTAL:NO")
            .arg(format!("/OUT:{}", exe_path.display()))
            .arg(&obj_path)
            .arg("libcmt.lib")
            .arg("libvcruntime.lib")
            .arg("libucrt.lib")
            .arg("kernel32.lib")
            .output()
            .expect("invoke MSVC link.exe");
        assert!(
            link.status.success(),
            "MSVC link.exe failed ({tag}):\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&link.stdout),
            String::from_utf8_lossy(&link.stderr)
        );

        let run = Command::new(&exe_path).output().expect("execute test.exe");
        run.status.code().expect("exit code")
    }

    #[test]
    fn win64_live_inline_asm_loops_sym_sib_gs_string_and_bitops() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let magic_const: u64 = 0x1234_5678_9ABC_DEF0;
        let ro_magic = mb.add_data(
            "ro_magic",
            8,
            DataSection::Rodata,
            magic_const.to_le_bytes().to_vec(),
        );

        // Helper `add_seven(x) -> x + 7` called via `AsmOperandKind::Sym` (`call {sym}`).
        let add_seven = mb.declare_function(
            "add_seven",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(add_seven);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let x = fb.param(0);
            let c7 = fb.const_int(TypeId::I64, 7);
            let res = fb.add(x, c7);
            fb.ret(&[res]);
            fb.finish();
        }

        // 1. Numeric forward/backward label loop: `sum_to_n(n) = 1 + 2 + ... + n`.
        let sum_num = mb.declare_function(
            "sum_num",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(sum_num);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let n = fb.param(0);
            let tok = fb
                .inline_asm(
                    AsmData {
                        template: "xor {0}, {0}\ntest {1}, {1}\njz 2f\n1:\nadd {0}, {1}\ndec {1}\njnz 1b\n2:".to_owned(),
                        operands: vec![
                            AsmOperandKind::Out {
                                constraint: "reg".to_owned(),
                                ty: TypeId::I64,
                            },
                            AsmOperandKind::InOut {
                                constraint: "reg".to_owned(),
                                in_value: n,
                                out_ty: TypeId::I64,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: AsmOptions {
                            nostack: true,
                            nomem: true,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::TOKEN,
                )
                .unwrap();
            let out = fb.extract_result(tok, 0);
            fb.ret(&[out]);
            fb.finish();
        }

        // 2. Named local label loop: `sum_named(n) = 1 + 2 + ... + n`.
        let sum_named = mb.declare_function(
            "sum_named",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(sum_named);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let n = fb.param(0);
            let tok = fb
                .inline_asm(
                    AsmData {
                        template: "xor {0}, {0}\n.Lloop:\ntest {1}, {1}\nje .Ldone\nadd {0}, {1}\nsub {1}, 1\njmp .Lloop\n.Ldone:".to_owned(),
                        operands: vec![
                            AsmOperandKind::Out {
                                constraint: "reg".to_owned(),
                                ty: TypeId::I64,
                            },
                            AsmOperandKind::InOut {
                                constraint: "reg".to_owned(),
                                in_value: n,
                                out_ty: TypeId::I64,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: AsmOptions {
                            nostack: true,
                            nomem: true,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::TOKEN,
                )
                .unwrap();
            let out = fb.extract_result(tok, 0);
            fb.ret(&[out]);
            fb.finish();
        }

        // 3. `AsmOperandKind::Sym`: `call {add_seven}` + `lea [rip + {ro_magic}]`.
        let call_and_load_sym = mb.declare_function(
            "call_and_load_sym",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(call_and_load_sym);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let x = fb.param(0);
            let called = fb
                .inline_asm(
                    AsmData {
                        template: "call {2}".to_owned(),
                        operands: vec![
                            AsmOperandKind::In {
                                constraint: "rcx".to_owned(),
                                value: x,
                            },
                            AsmOperandKind::LateOut {
                                constraint: "rax".to_owned(),
                                ty: TypeId::I64,
                            },
                            AsmOperandKind::Sym(GlobalRef::Func(add_seven)),
                        ],
                        clobbers: vec!["win64".to_owned()],
                        options: AsmOptions::default(),
                    },
                    TypeId::I64,
                )
                .unwrap();
            let loaded = fb
                .inline_asm(
                    AsmData {
                        template: "lea {0}, [rip + {1}]\nmov {0}, qword ptr [{0}]".to_owned(),
                        operands: vec![
                            AsmOperandKind::Out {
                                constraint: "reg".to_owned(),
                                ty: TypeId::I64,
                            },
                            AsmOperandKind::Sym(GlobalRef::Data(ro_magic)),
                        ],
                        clobbers: Vec::new(),
                        options: AsmOptions {
                            nostack: true,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::I64,
                )
                .unwrap();
            let combined = fb.add(called, loaded);
            fb.ret(&[combined]);
            fb.finish();
        }

        // 4. SIB addressing (Intel + AT&T) + `gs:[0x30]` Win64 TEB self-pointer check.
        let sib_and_gs = mb.declare_function(
            "sib_and_gs",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(sib_and_gs);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let base = fb.param(0);
            let idx = fb.param(1);
            let v_intel = fb
                .inline_asm(
                    AsmData {
                        template: "mov {0}, qword ptr [{1} + {2}*8 + 8]".to_owned(),
                        operands: vec![
                            AsmOperandKind::Out {
                                constraint: "reg".to_owned(),
                                ty: TypeId::I64,
                            },
                            AsmOperandKind::In {
                                constraint: "reg".to_owned(),
                                value: base,
                            },
                            AsmOperandKind::In {
                                constraint: "reg".to_owned(),
                                value: idx,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: AsmOptions {
                            nostack: true,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::I64,
                )
                .unwrap();
            let v_att = fb
                .inline_asm(
                    AsmData {
                        template: "movq 8({1}, {2}, 8), {0}".to_owned(),
                        operands: vec![
                            AsmOperandKind::Out {
                                constraint: "reg".to_owned(),
                                ty: TypeId::I64,
                            },
                            AsmOperandKind::In {
                                constraint: "reg".to_owned(),
                                value: base,
                            },
                            AsmOperandKind::In {
                                constraint: "reg".to_owned(),
                                value: idx,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: AsmOptions {
                            nostack: true,
                            att_syntax: true,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::I64,
                )
                .unwrap();
            let teb_intel = fb
                .inline_asm(
                    AsmData {
                        template: "mov {0}, qword ptr gs:[0x30]".to_owned(),
                        operands: vec![AsmOperandKind::Out {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I64,
                        }],
                        clobbers: Vec::new(),
                        options: AsmOptions {
                            nostack: true,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::I64,
                )
                .unwrap();
            let teb_att = fb
                .inline_asm(
                    AsmData {
                        template: "movq %gs:0x30, {0}".to_owned(),
                        operands: vec![AsmOperandKind::Out {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I64,
                        }],
                        clobbers: Vec::new(),
                        options: AsmOptions {
                            nostack: true,
                            att_syntax: true,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::I64,
                )
                .unwrap();
            // Verify `teb_intel == teb_att` AND `teb_intel != 0` (Win64 TEB self-pointer).
            let c0 = fb.const_int(TypeId::I64, 0);
            let teb_nz = fb.icmp(ICmpPred::Ne, teb_intel, c0);
            let diff = fb.binop(Opcode::Xor, InstFlags::NONE, teb_intel, teb_att);
            let sum = fb.add(v_intel, v_att);
            let combined = fb.binop(Opcode::Or, InstFlags::NONE, sum, diff);
            let out = fb.select(teb_nz, combined, c0);
            fb.ret(&[out]);
            fb.finish();
        }

        // 5. `rep stosq` + `rep movsb` + `shld` + `bt`/`bts` + `movsxd`/`cqo`.
        let str_and_bits = mb.declare_function(
            "str_and_bits",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(str_and_bits);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let buf_a = fb.param(0);
            let buf_b = fb.param(1);
            let fill = fb.const_int(TypeId::I64, 0x0000_0000_0000_00AA);
            let count2 = fb.const_int(TypeId::I64, 2);
            let count16 = fb.const_int(TypeId::I64, 16);
            // Fill 2 qwords in `buf_a` with 0xAA via `cld; rep stosq`.
            let _ = fb.inline_asm(
                AsmData {
                    template: "cld\nrep stosq".to_owned(),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "rdi".to_owned(),
                            in_value: buf_a,
                            out_ty: TypeId::PTR,
                        },
                        AsmOperandKind::In {
                            constraint: "rax".to_owned(),
                            value: fill,
                        },
                        AsmOperandKind::InOut {
                            constraint: "rcx".to_owned(),
                            in_value: count2,
                            out_ty: TypeId::I64,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        nostack: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::TOKEN,
            );
            // Copy 16 bytes from `buf_a` to `buf_b` via `rep movsb`.
            let _ = fb.inline_asm(
                AsmData {
                    template: "cld\nrep movsb".to_owned(),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "rdi".to_owned(),
                            in_value: buf_b,
                            out_ty: TypeId::PTR,
                        },
                        AsmOperandKind::InOut {
                            constraint: "rsi".to_owned(),
                            in_value: buf_a,
                            out_ty: TypeId::PTR,
                        },
                        AsmOperandKind::InOut {
                            constraint: "rcx".to_owned(),
                            in_value: count16,
                            out_ty: TypeId::I64,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        nostack: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::TOKEN,
            );
            // Test `shld`, `bts`, `stc`/`cmc`/`adc`, `movsxd`.
            let loaded = fb.load(buf_b, TypeId::I64, 8);
            let bits_res = fb
                .inline_asm(
                    AsmData {
                        template: "shld {0}, {1}, 4\nbts {0}, 0\nstc\nadc {0}, 0".to_owned(),
                        operands: vec![
                            AsmOperandKind::InOut {
                                constraint: "reg".to_owned(),
                                in_value: loaded,
                                out_ty: TypeId::I64,
                            },
                            AsmOperandKind::In {
                                constraint: "reg".to_owned(),
                                value: loaded,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: AsmOptions {
                            nostack: true,
                            nomem: true,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::I64,
                )
                .unwrap();
            // `0xAA << 4 = 0xAA0`, `bts bit 0 -> 0xAA1`, `stc; adc 0 -> 0xAA2`.
            fb.ret(&[bits_res]);
            fb.finish();
        }

        // `main() -> i32`: returns 0 iff every live hardware check passes.
        let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::Win64);
        {
            let mut fb = mb.build_function(main_id);
            let bb = fb.create_block();
            fb.switch_to_block(bb);

            let c0_64 = fb.const_int(TypeId::I64, 0);
            let c10 = fb.const_int(TypeId::I64, 10);
            let c55 = fb.const_int(TypeId::I64, 55);

            // Check 1 & 2: numeric and named label loops
            let r1a = fb.call(sum_num, &[c10], TypeId::I64, None, None).unwrap();
            let r1b = fb.call(sum_num, &[c0_64], TypeId::I64, None, None).unwrap();
            let r2 = fb.call(sum_named, &[c10], TypeId::I64, None, None).unwrap();
            let ok1a = fb.icmp(ICmpPred::Eq, r1a, c55);
            let ok1b = fb.icmp(ICmpPred::Eq, r1b, c0_64);
            let ok2 = fb.icmp(ICmpPred::Eq, r2, c55);

            // Check 3: `call {sym}` + `lea [rip + {sym}]`
            let c35 = fb.const_int(TypeId::I64, 35);
            let r3 = fb
                .call(call_and_load_sym, &[c35], TypeId::I64, None, None)
                .unwrap();
            let exp3 = fb.const_int(TypeId::I64, u128::from(magic_const.wrapping_add(42)));
            let ok3 = fb.icmp(ICmpPred::Eq, r3, exp3);

            // Check 4: SIB + `gs:[0x30]`
            let arr = fb.create_slot(32, 8);
            let arr_base = fb.addr_of_slot(arr);
            let off24 = fb.const_int(TypeId::I64, 24);
            let p24 = fb.ptr_offset(arr_base, off24);
            let elem = fb.const_int(TypeId::I64, 0x0000_0000_1111_2222);
            fb.store(p24, elem, 8);
            let idx2 = fb.const_int(TypeId::I64, 2); // 2 * 8 + 8 = 24
            let r4 = fb
                .call(sib_and_gs, &[arr_base, idx2], TypeId::I64, None, None)
                .unwrap();
            let exp4 = fb.const_int(TypeId::I64, 0x0000_0000_2222_4444);
            let ok4 = fb.icmp(ICmpPred::Eq, r4, exp4);

            // Check 5: `rep stosq` + `rep movsb` + `shld` + `bts` + `stc; adc`
            let slot_a = fb.create_slot(16, 8);
            let slot_b = fb.create_slot(16, 8);
            let pa = fb.addr_of_slot(slot_a);
            let pb = fb.addr_of_slot(slot_b);
            let r5 = fb
                .call(str_and_bits, &[pa, pb], TypeId::I64, None, None)
                .unwrap();
            let exp5 = fb.const_int(TypeId::I64, 0xAA2);
            let ok5 = fb.icmp(ICmpPred::Eq, r5, exp5);

            let all = fb.binop(Opcode::And, InstFlags::NONE, ok1a, ok1b);
            let all = fb.binop(Opcode::And, InstFlags::NONE, all, ok2);
            let all = fb.binop(Opcode::And, InstFlags::NONE, all, ok3);
            let all = fb.binop(Opcode::And, InstFlags::NONE, all, ok4);
            let all = fb.binop(Opcode::And, InstFlags::NONE, all, ok5);
            let c0 = fb.const_int(TypeId::I32, 0);
            let c1 = fb.const_int(TypeId::I32, 1);
            let rc = fb.select(all, c0, c1);
            fb.ret(&[rc]);
            fb.finish();
        }

        let module = mb.finish();
        let exit = compile_and_run_win64("milestone3b", &module);
        assert_eq!(exit, 0, "live Win64 Milestone 3B inline asm execution failed");
    }
}

/// Regression tests for GitHub issues #18 (`portable-atomic` `lock cmpxchg16b`),
/// #19 (`rustix` `syscall`), and #20 (`roaring` AVX-512 `vpermb` / `vpcompressw`).
#[test]
fn issue_18_19_20_portable_atomic_rustix_roaring_x86_64_regressions() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();

    // Issue #18: exact `portable-atomic` template `lock cmpxchg16b xmmword ptr [rsi]`
    // with `in("rsi") p, lateout("rax") _, lateout("rdx") _`.
    {
        let mut mb = ModuleBuilder::new(target);
        let f = mb.declare_function("issue18_cx16", vec![TypeId::PTR], vec![], CallingConv::C);
        let mut fb = mb.build_function(f);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let ptr = fb.param(0);
        let _ = fb.inline_asm(
            AsmData {
                template: "lock cmpxchg16b xmmword ptr [rsi]".to_owned(),
                operands: vec![
                    AsmOperandKind::In { constraint: "rsi".to_owned(), value: ptr },
                    AsmOperandKind::LateOut { constraint: "rax".to_owned(), ty: TypeId::I64 },
                    AsmOperandKind::LateOut { constraint: "rdx".to_owned(), ty: TypeId::I64 },
                ],
                clobbers: Vec::new(),
                options: AsmOptions::default(),
            },
            TypeId::TOKEN,
        );
        fb.ret(&[]);
        fb.finish();
        let module = mb.finish();
        verify_module(&module).expect("issue #18 IR valid");
        let syms = [SymRef(0)];
        let compiled = compile_module(
            &module,
            &ModuleCtx {
                func_syms: &syms,
                data_syms: &[],
                extern_data: &[],
                first_free_sym: 1,
                pic: true,
                emit_debug: false,
                verify_regalloc: true,
                patchable_min_prefix: 0,
            },
        )
        .expect("issue #18 lock cmpxchg16b compiles");
        assert_contains_bytes(
            &compiled.functions[0].bytes,
            &[0xF0, 0x48, 0x0F, 0xC7, 0x0E],
            "issue #18 lock cmpxchg16b xmmword ptr [rsi]",
        );
    }

    // Issue #19: exact `rustix` template `syscall` with
    // `inlateout("rax") 39usize => _, lateout("rcx") _, lateout("r11") _`
    // (`wz-mir` lowers discarded fixed-register outputs to `clobbers`).
    {
        let mut mb = ModuleBuilder::new(target);
        let f = mb.declare_function("issue19_syscall", vec![], vec![], CallingConv::C);
        let mut fb = mb.build_function(f);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let nr = fb.const_int(TypeId::I64, 39);
        let _ = fb.inline_asm(
            AsmData {
                template: "syscall".to_owned(),
                operands: vec![AsmOperandKind::InLateOut {
                    constraint: "rax".to_owned(),
                    in_value: nr,
                    out_ty: TypeId::I64,
                }],
                clobbers: vec!["rcx".to_owned(), "r11".to_owned()],
                options: AsmOptions::default(),
            },
            TypeId::I64,
        );
        fb.ret(&[]);
        fb.finish();
        let module = mb.finish();
        verify_module(&module).expect("issue #19 IR valid");
        let syms = [SymRef(0)];
        let compiled = compile_module(
            &module,
            &ModuleCtx {
                func_syms: &syms,
                data_syms: &[],
                extern_data: &[],
                first_free_sym: 1,
                pic: true,
                emit_debug: false,
                verify_regalloc: true,
                patchable_min_prefix: 0,
            },
        )
        .expect("issue #19 syscall compiles");
        assert_contains_bytes(
            &compiled.functions[0].bytes,
            &[0x0F, 0x05],
            "issue #19 syscall",
        );
    }

    // Issue #20: exact AVX-512 EVEX sequences lowered for `roaring`'s
    // `llvm.x86.avx512.permvar.qi.128` (`vpermb`) and
    // `llvm.x86.avx512.mask.compress.w.128` (`kmovw` + `vpcompressw`),
    // verified byte-for-byte against `clang -target x86_64-unknown-linux-gnu`.
    {
        let cf_avx512 = compile_asm_snippet(
            "{evex} vpermb xmm0, xmm1, xmm2; kmovw k1, eax; {evex} vpcompressw xmm0 {k1}, xmm1",
            false,
            false,
        );
        assert_contains_bytes(
            &cf_avx512.bytes,
            &[
                0x62, 0xF2, 0x75, 0x08, 0x8D, 0xC2, // vpermb xmm0, xmm1, xmm2
                0xC5, 0xF8, 0x92, 0xC8, // kmovw k1, eax
                0x62, 0xF2, 0xFD, 0x09, 0x63, 0xC8, // vpcompressw xmm0 {k1}, xmm1
            ],
            "issue #20 AVX-512 vpermb + vpcompressw",
        );
    }

    // `ntapi::winapi_local::um::winnt::___readfsdword` (Windows debug `bat` crate):
    // 32-bit address-size override (`0x67`) with `fs:`/`gs:` segment overrides and SIB.
    {
        let cf_addr32 = compile_asm_snippet(
            "mov eax, fs:[ecx]; mov rax, gs:[ecx + 4]; mov eax, [ecx + edx*4 + 8]; lea rax, [ecx + 1]",
            false,
            false,
        );
        assert_contains_bytes(
            &cf_addr32.bytes,
            &[
                0x64, 0x67, 0x8B, 0x01, // mov eax, dword ptr fs:[ecx]
                0x65, 0x67, 0x48, 0x8B, 0x41, 0x04, // mov rax, qword ptr gs:[ecx + 4]
                0x67, 0x8B, 0x44, 0x91, 0x08, // mov eax, dword ptr [ecx + edx*4 + 8]
                0x67, 0x48, 0x8D, 0x41, 0x01, // lea rax, [ecx + 1]
            ],
            "addr32 Intel fs:[ecx]/gs:[ecx+4]/SIB/lea",
        );
        let cf_att = compile_asm_snippet("movl %fs:(%ecx), %eax", true, false);
        assert_contains_bytes(
            &cf_att.bytes,
            &[0x64, 0x67, 0x8B, 0x01],
            "addr32 AT&T movl %fs:(%ecx), %eax",
        );

        // Placeholder form from `ntapi::___readfsdword`: `mov ${0:e}, fs:[${1:e}]`.
        let mut mb = ModuleBuilder::new(target);
        let f = mb.declare_function(
            "ntapi_readfsdword",
            vec![TypeId::I32],
            vec![TypeId::I32],
            CallingConv::Win64,
        );
        let mut fb = mb.build_function(f);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let off = fb.param(0);
        let out = fb
            .inline_asm(
                AsmData {
                    template: "mov ${0:e}, fs:[${1:e}]".to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I32,
                        },
                        AsmOperandKind::In {
                            constraint: "reg".to_owned(),
                            value: off,
                        },
                    ],
                    clobbers: vec![],
                    options: AsmOptions::default(),
                },
                TypeId::I32,
            )
            .expect("returns i32");
        fb.ret(&[out]);
        fb.finish();
        let module = mb.finish();
        verify_module(&module).expect("ntapi readfsdword IR valid");
        let syms = [SymRef(0)];
        let compiled = compile_module(
            &module,
            &ModuleCtx {
                func_syms: &syms,
                data_syms: &[],
                extern_data: &[],
                first_free_sym: 1,
                pic: true,
                emit_debug: false,
                verify_regalloc: true,
                patchable_min_prefix: 0,
            },
        )
        .expect("ntapi fs:[${1:e}] compiles");
        assert_contains_bytes(
            &compiled.functions[0].bytes,
            &[0x64, 0x67],
            "ntapi readfsdword fs: + addr32 prefix",
        );

        // Mixed 32/64-bit address registers (`[rax + ecx]`) must fail closed.
        let mut mb_bad = ModuleBuilder::new(target);
        let f_bad = mb_bad.declare_function("mixed_addr", vec![], vec![], CallingConv::C);
        let mut fb_bad = mb_bad.build_function(f_bad);
        let e_bad = fb_bad.create_block();
        fb_bad.switch_to_block(e_bad);
        let _ = fb_bad.inline_asm(
            AsmData {
                template: "mov eax, [rax + ecx]".to_owned(),
                operands: vec![],
                clobbers: vec![],
                options: AsmOptions::default(),
            },
            TypeId::VOID,
        );
        fb_bad.ret(&[]);
        fb_bad.finish();
        let mod_bad = mb_bad.finish();
        let syms_bad = [SymRef(0)];
        let err = compile_module(
            &mod_bad,
            &ModuleCtx {
                func_syms: &syms_bad,
                data_syms: &[],
                extern_data: &[],
                first_free_sym: 1,
                pic: true,
                emit_debug: false,
                verify_regalloc: true,
                patchable_min_prefix: 0,
            },
        )
        .expect_err("mixed 32/64-bit memory operand must fail closed");
        assert!(
            err.to_string().contains("mixed 32/64-bit") || err.to_string().contains("unsupported"),
            "unexpected error: {err}"
        );
    }
}
