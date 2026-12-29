use wz_asm::cfi::{CfiBuilder, parse_cfi_directive};
use wz_asm::directives::{SectionState, parse_align_directive, parse_section_spec};
use wz_asm::driver::{
    ArchAsmEmitter, AssembledFunctionBody, ExistingSymbols, FnEvent, FunctionAsmInput,
    GlobalAsmDirective, SymbolResolver, assemble_global_asm,
};
use wz_asm::expr::{ExprEnv, ExprValue, RelocModifier, eval_expr, parse_expr};
use wz_asm::lexer::{CommentStyle, TokenKind, parse_gas_string, tokenize};
use wz_asm::macros::MacroPreprocessor;
use wz_asm::seh::{SehBuilder, parse_seh_directive};
use wz_asm::{AsmError, SyntaxMode};
use wz_obj::{
    CfiOp, DefinedFunction, Linkage as ObjLinkage, ObjSymbolId, ObjectModule, ObjectOptions,
    SectionKind as ObjSectionKind, SymbolDecl, SymbolKind, UnwindRecord, Visibility as ObjVisibility,
    Win64UnwindCode, WinArm64UnwindData, write_object,
};
use wz_target::{Arch, ObjectFormat, TargetSpec};

/// Minimal mock emitter that encodes each instruction as a fixed-size NOP sequence so we
/// can verify exact PC offsets for `.cfi_*`, `.seh_*`, labels, and macros through `driver`.
struct MockEmitter {
    arch: Arch,
}

impl ArchAsmEmitter for MockEmitter {
    fn arch(&self) -> Arch {
        self.arch
    }

    fn assemble_function(
        &mut self,
        input: &FunctionAsmInput<'_>,
        _resolver: &mut dyn SymbolResolver,
    ) -> Result<AssembledFunctionBody, AsmError> {
        let mut bytes = Vec::new();
        let mut event_offsets = Vec::with_capacity(input.events.len());
        let unit = if self.arch == Arch::AArch64 { 4 } else { 1 };
        for ev in input.events {
            event_offsets.push(bytes.len() as u32);
            match ev {
                FnEvent::Instruction { mnemonic, .. } => {
                    if self.arch == Arch::AArch64 {
                        bytes.extend_from_slice(&0xd503_201fu32.to_le_bytes()); // nop
                    } else {
                        let len = match mnemonic.to_ascii_lowercase().as_str() {
                            "push" | "pop" | "ret" | "nop" => 1,
                            "mov" => 3,
                            "sub" | "add" => 4,
                            _ => unit,
                        };
                        bytes.resize(bytes.len() + len, 0x90);
                    }
                }
                FnEvent::RawBytes(b) => bytes.extend_from_slice(b),
                FnEvent::Align { align, fill } => {
                    let rem = bytes.len() % (*align as usize);
                    if rem != 0 {
                        bytes.resize(bytes.len() + (*align as usize - rem), *fill);
                    }
                }
                FnEvent::NumericLabel(_)
                | FnEvent::LocalLabel(_)
                | FnEvent::Cfi(_)
                | FnEvent::Seh(_) => {}
            }
        }
        Ok(AssembledFunctionBody {
            bytes,
            align: input.align,
            relocs: Vec::new(),
            event_offsets,
        })
    }
}

#[test]
fn lexer_numbers_strings_labels_and_comments() {
    let src = r#"
    /* block
       comment */
    1: mov %rax, 0x10 // line comment
    # hash comment
    jmp 1b; jmp 2f
    .asciz "hi\n\t\x41\102"
    "#;
    let toks = tokenize(src, CommentStyle::HashAnywhere).unwrap();
    let kinds: Vec<TokenKind> = toks
        .into_iter()
        .map(|t| t.kind)
        .filter(|k| *k != TokenKind::Newline)
        .collect();
    assert!(kinds.contains(&TokenKind::Int(1)));
    assert!(kinds.contains(&TokenKind::Register("rax".to_owned())));
    assert!(kinds.contains(&TokenKind::Int(0x10)));
    assert!(kinds.contains(&TokenKind::NumericLabelRef {
        num: 1,
        forward: false
    }));
    assert!(kinds.contains(&TokenKind::NumericLabelRef {
        num: 2,
        forward: true
    }));
    assert!(kinds.contains(&TokenKind::Semi));
    assert!(kinds.contains(&TokenKind::Str(b"hi\n\tAB".to_vec())));

    // Check binary & octal literals + escape decoding.
    let nums = tokenize("0b1010 0o77 077 42", CommentStyle::HashAnywhere).unwrap();
    let vals: Vec<u128> = nums
        .into_iter()
        .filter_map(|t| match t.kind {
            TokenKind::Int(v) => Some(v),
            _ => None,
        })
        .collect();
    assert_eq!(vals, vec![10, 63, 63, 42]);
    assert_eq!(parse_gas_string(r#""a\x00b\n""#).unwrap(), b"a\0b\n");
}

#[test]
fn expr_operators_label_diff_dot_and_modifiers() {
    assert_eq!(parse_expr("1 + 2 * 3").unwrap(), ExprValue::Abs(7));
    assert_eq!(parse_expr("(1 + 2) * 3").unwrap(), ExprValue::Abs(9));
    assert_eq!(parse_expr("-5 + ~0").unwrap(), ExprValue::Abs(-6));
    assert_eq!(parse_expr("(1 << 8) >> 2").unwrap(), ExprValue::Abs(64));
    assert_eq!(
        parse_expr("(0xff & 0x0f) | (0xa0 ^ 0x20)").unwrap(),
        ExprValue::Abs(0x8f)
    );
    assert_eq!(parse_expr("10 / 3 + 10 % 3").unwrap(), ExprValue::Abs(4));
    assert_eq!(parse_expr("3 == 3").unwrap(), ExprValue::Abs(1));
    assert_eq!(parse_expr("3 != 3").unwrap(), ExprValue::Abs(0));
    assert_eq!(parse_expr("2 < 5").unwrap(), ExprValue::Abs(1));
    assert_eq!(parse_expr("5 <= 5").unwrap(), ExprValue::Abs(1));
    assert_eq!(parse_expr("5 > 2").unwrap(), ExprValue::Abs(1));
    assert_eq!(parse_expr("2 >= 5").unwrap(), ExprValue::Abs(0));

    // Label differences `L2 - L1` and `.` current location counter.
    let mut env = ExprEnv::new();
    env.define_label("L1", 0, 16);
    env.define_label("L2", 0, 52);
    env.set_dot(0, 64);
    assert_eq!(eval_expr("L2 - L1", &env).unwrap(), ExprValue::Abs(36));
    assert_eq!(eval_expr(". - L1", &env).unwrap(), ExprValue::Abs(48));
    assert_eq!(
        eval_expr("L2 - L1 + 4", &env).unwrap(),
        ExprValue::Abs(40)
    );

    // Relocation modifiers.
    assert_eq!(
        parse_expr("foo@PLT").unwrap(),
        ExprValue::Sym {
            name: "foo".to_owned(),
            addend: 0,
            modifier: Some(RelocModifier::Plt)
        }
    );
    assert_eq!(
        parse_expr("bar@GOTPCREL + 8").unwrap(),
        ExprValue::Sym {
            name: "bar".to_owned(),
            addend: 8,
            modifier: Some(RelocModifier::GotPcRel)
        }
    );
    assert_eq!(
        parse_expr("tls_var@TPOFF").unwrap(),
        ExprValue::Sym {
            name: "tls_var".to_owned(),
            addend: 0,
            modifier: Some(RelocModifier::TpOff)
        }
    );
    assert_eq!(
        parse_expr("tls_var@TLSGD").unwrap(),
        ExprValue::Sym {
            name: "tls_var".to_owned(),
            addend: 0,
            modifier: Some(RelocModifier::TlsGd)
        }
    );
    assert_eq!(
        parse_expr(":lo12:my_sym + 16").unwrap(),
        ExprValue::Sym {
            name: "my_sym".to_owned(),
            addend: 16,
            modifier: Some(RelocModifier::Lo12)
        }
    );
}

#[test]
fn macros_rept_irp_irpc_conditionals_and_altmacro() {
    let src = r#"
    .equ ENABLED, 1
    BASE = 16
    .macro emit_fn name, val=42
    .globl \name\()_impl
    \name\()_impl:
    .Luniq_\@:
        mov rax, \val
        ret
    .endm

    .if ENABLED == 1
        emit_fn alpha
        emit_fn beta, BASE + 8
    .elseif ENABLED == 2
        emit_fn wrong
    .else
        emit_fn also_wrong
    .endif

    .ifdef ENABLED
        .rept 3
            nop
        .endr
    .endif

    .ifndef UNDEFINED_SYM
        .irp reg, rdi, rsi
            push \reg
        .endr
    .endif

    .irpc digit, 012
        .byte \digit
    .endr

    .altmacro
    .macro emit_const v
        .long \v
    .endm
    emit_const %BASE+4
    "#;

    let mut pp = MacroPreprocessor::new();
    let res = pp.preprocess(src, CommentStyle::HashAnywhere).unwrap();
    let joined = res.lines.join("\n");
    assert!(joined.contains(".globl alpha_impl"));
    assert!(joined.contains("alpha_impl:"));
    assert!(joined.contains(".Luniq_0:"));
    assert!(joined.contains("mov rax, 42"));
    assert!(joined.contains(".globl beta_impl"));
    assert!(joined.contains(".Luniq_1:"));
    assert!(joined.contains("mov rax, BASE + 8"));
    assert!(!joined.contains("wrong"));
    assert_eq!(res.lines.iter().filter(|l| l.as_str() == "nop").count(), 3);
    assert!(joined.contains("push rdi"));
    assert!(joined.contains("push rsi"));
    assert!(joined.contains(".byte 0"));
    assert!(joined.contains(".byte 1"));
    assert!(joined.contains(".byte 2"));
    assert!(joined.contains(".long 20"));
}

#[test]
fn sections_elf_macho_coff_comdat_and_align() {
    // ELF COMDAT group section.
    let elf_comdat =
        parse_section_spec(".text.foo,\"axG\",%progbits,foo_group,comdat", ObjectFormat::Elf)
            .unwrap();
    assert_eq!(
        elf_comdat,
        SectionState::Text {
            override_spec: Some(".text.foo".to_owned()),
            comdat: Some("foo_group".to_owned()),
        }
    );

    // Mach-O custom retained section.
    let macho_sec = parse_section_spec(
        "__DATA,__ctor_force,regular,no_dead_strip",
        ObjectFormat::MachO,
    )
    .unwrap();
    assert_eq!(
        macho_sec,
        SectionState::Data {
            kind: ObjSectionKind::Data,
            override_spec: Some("__DATA,__ctor_force,regular,no_dead_strip".to_owned()),
            comdat: None,
            retained: true,
            emit_empty_anchor: true,
        }
    );

    // COFF COMDAT section.
    let coff_sec = parse_section_spec(".text$mn,\"xr\",one_only,my_fn", ObjectFormat::Coff).unwrap();
    assert_eq!(
        coff_sec,
        SectionState::Text {
            override_spec: Some(".text$mn".to_owned()),
            comdat: Some("my_fn".to_owned()),
        }
    );

    // `.align` semantics: byte alignment on x86-64 ELF, log2 on ARM64 / Mach-O.
    let env = ExprEnv::new();
    assert_eq!(
        parse_align_directive(".align", "16", Arch::X86_64, ObjectFormat::Elf, &env)
            .unwrap()
            .align,
        16
    );
    assert_eq!(
        parse_align_directive(".align", "4", Arch::X86_64, ObjectFormat::MachO, &env)
            .unwrap()
            .align,
        16
    );
    assert_eq!(
        parse_align_directive(".align", "4", Arch::AArch64, ObjectFormat::Elf, &env)
            .unwrap()
            .align,
        16
    );
}

#[test]
fn cfi_directives_roundtrip_and_wz_obj_eh_frame() {
    let env = ExprEnv::new();
    let mut cfi = CfiBuilder::new(Arch::X86_64);
    cfi.apply(0, &parse_cfi_directive(".cfi_startproc", "", Arch::X86_64, &env).unwrap())
        .unwrap();
    cfi.apply(
        1,
        &parse_cfi_directive(".cfi_def_cfa_offset", "16", Arch::X86_64, &env).unwrap(),
    )
    .unwrap();
    cfi.apply(
        1,
        &parse_cfi_directive(".cfi_offset", "%rbp, -16", Arch::X86_64, &env).unwrap(),
    )
    .unwrap();
    cfi.apply(
        4,
        &parse_cfi_directive(".cfi_def_cfa_register", "%rbp", Arch::X86_64, &env).unwrap(),
    )
    .unwrap();
    cfi.apply(
        8,
        &parse_cfi_directive(".cfi_remember_state", "", Arch::X86_64, &env).unwrap(),
    )
    .unwrap();
    cfi.apply(
        10,
        &parse_cfi_directive(".cfi_restore", "%rbp", Arch::X86_64, &env).unwrap(),
    )
    .unwrap();
    cfi.apply(
        10,
        &parse_cfi_directive(".cfi_def_cfa", "%rsp, 8", Arch::X86_64, &env).unwrap(),
    )
    .unwrap();
    cfi.apply(
        12,
        &parse_cfi_directive(".cfi_restore_state", "", Arch::X86_64, &env).unwrap(),
    )
    .unwrap();
    cfi.apply(
        14,
        &parse_cfi_directive(".cfi_endproc", "", Arch::X86_64, &env).unwrap(),
    )
    .unwrap();

    let unwind = cfi.finish(&mut |_| ObjSymbolId(99)).unwrap().unwrap();
    assert_eq!(
        unwind,
        UnwindRecord::DwarfCfi {
            cfi_ops: vec![
                CfiOp::AdvanceLoc(1),
                CfiOp::DefCfaOffset(16),
                CfiOp::Offset { reg: 6, offset: -16 },
                CfiOp::AdvanceLoc(3),
                CfiOp::DefCfaRegister(6),
                CfiOp::AdvanceLoc(4),
                CfiOp::RememberState,
                CfiOp::AdvanceLoc(2),
                CfiOp::Restore(6),
                CfiOp::DefCfa { reg: 7, offset: 8 },
                CfiOp::AdvanceLoc(2),
                CfiOp::RestoreState,
            ],
            lsda: None,
            personality: None,
        }
    );

    // Roundtrip through `wz-obj` ELF `.eh_frame`.
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut obj = ObjectModule::new(target);
    obj.functions.push(DefinedFunction {
        symbol: SymbolDecl {
            id: ObjSymbolId(0),
            name: "cfi_fn".to_owned(),
            linkage: ObjLinkage::Global,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Function,
            weak_import: false,
            verbatim_name: true,
        },
        bytes: vec![0x90; 16],
        align: 16,
        relocs: Vec::new(),
        unwind: Some(unwind),
        cold: false,
        address_significant: true,
        comdat: None,
        section_override: None,
        line_entries: Vec::new(),
        local_vars: Vec::new(),
    });
    let bytes = write_object(&target, &obj, &ObjectOptions::default()).unwrap();
    let parsed = object::File::parse(&*bytes).unwrap();
    assert!(
        object::Object::sections(&parsed).any(|s| object::ObjectSection::name(&s) == Ok(".eh_frame")),
        "ELF object must contain .eh_frame for CFI function"
    );
}

#[test]
fn seh_win64_and_arm64_unwind_roundtrip_through_wz_obj() {
    let env = ExprEnv::new();

    // Win64 x86-64 SEH sequence.
    let mut seh64 = SehBuilder::new(Arch::X86_64);
    seh64
        .apply(0, &parse_seh_directive(".seh_proc", "win_fn", Arch::X86_64, &env).unwrap())
        .unwrap();
    seh64
        .apply(1, &parse_seh_directive(".seh_pushreg", "rbp", Arch::X86_64, &env).unwrap())
        .unwrap();
    seh64
        .apply(4, &parse_seh_directive(".seh_setframe", "rbp, 0", Arch::X86_64, &env).unwrap())
        .unwrap();
    seh64
        .apply(8, &parse_seh_directive(".seh_stackalloc", "48", Arch::X86_64, &env).unwrap())
        .unwrap();
    seh64
        .apply(8, &parse_seh_directive(".seh_savexmm", "xmm6, 16", Arch::X86_64, &env).unwrap())
        .unwrap();
    seh64
        .apply(8, &parse_seh_directive(".seh_endprologue", "", Arch::X86_64, &env).unwrap())
        .unwrap();
    seh64
        .apply(16, &parse_seh_directive(".seh_endproc", "", Arch::X86_64, &env).unwrap())
        .unwrap();

    let unwind = seh64.finish(&mut |_| ObjSymbolId(99)).unwrap().unwrap();
    match &unwind {
        UnwindRecord::Win64Unwind {
            prolog_size,
            frame_reg,
            frame_offset,
            codes,
            ..
        } => {
            assert_eq!(*prolog_size, 8);
            assert_eq!(*frame_reg, 5);
            assert_eq!(*frame_offset, 0);
            assert_eq!(codes.len(), 4);
            assert!(matches!(codes[0], Win64UnwindCode::AllocSmall { prolog_offset: 8, size: 48 } | Win64UnwindCode::SaveXmm128 { prolog_offset: 8, reg: 6, stack_offset: 16 }));
        }
        other => panic!("expected Win64Unwind, got {other:?}"),
    }

    // Roundtrip through `wz-obj` PE/COFF `.pdata`/`.xdata`.
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut obj = ObjectModule::new(target);
    obj.functions.push(DefinedFunction {
        symbol: SymbolDecl {
            id: ObjSymbolId(0),
            name: "win_fn".to_owned(),
            linkage: ObjLinkage::Global,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Function,
            weak_import: false,
            verbatim_name: true,
        },
        bytes: vec![0x90; 16],
        align: 16,
        relocs: Vec::new(),
        unwind: Some(unwind),
        cold: false,
        address_significant: true,
        comdat: None,
        section_override: None,
        line_entries: Vec::new(),
        local_vars: Vec::new(),
    });
    let bytes = write_object(&target, &obj, &ObjectOptions::default()).unwrap();
    let parsed = object::File::parse(&*bytes).unwrap();
    assert!(
        object::Object::sections(&parsed).any(|s| object::ObjectSection::name(&s) == Ok(".pdata")),
        "COFF object must contain .pdata"
    );
    assert!(
        object::Object::sections(&parsed).any(|s| object::ObjectSection::name(&s) == Ok(".xdata")),
        "COFF object must contain .xdata"
    );

    // Windows ARM64 SEH sequence.
    let mut seh_arm = SehBuilder::new(Arch::AArch64);
    seh_arm
        .apply(0, &parse_seh_directive(".seh_proc", "arm_win", Arch::AArch64, &env).unwrap())
        .unwrap();
    seh_arm
        .apply(4, &parse_seh_directive(".seh_save_fplr_x", "16", Arch::AArch64, &env).unwrap())
        .unwrap();
    seh_arm
        .apply(8, &parse_seh_directive(".seh_save_r19r20_x", "16", Arch::AArch64, &env).unwrap())
        .unwrap();
    seh_arm
        .apply(12, &parse_seh_directive(".seh_stackalloc", "32", Arch::AArch64, &env).unwrap())
        .unwrap();
    seh_arm
        .apply(12, &parse_seh_directive(".seh_endprologue", "", Arch::AArch64, &env).unwrap())
        .unwrap();
    seh_arm
        .apply(20, &parse_seh_directive(".seh_endproc", "", Arch::AArch64, &env).unwrap())
        .unwrap();
    let arm_unwind = seh_arm.finish(&mut |_| ObjSymbolId(99)).unwrap().unwrap();
    match arm_unwind {
        UnwindRecord::WinArm64Unwind {
            packed_or_xdata: WinArm64UnwindData::Extended { unwind_codes, .. },
            ..
        } => {
            // Reversed order: stackalloc 32 (0x02), save_r19r20_x 16 (0x22), save_fplr_x 16 (0x81), END (0xE4).
            assert_eq!(unwind_codes, vec![0x02, 0x22, 0x81, 0xE4]);
        }
        other => panic!("expected WinArm64Unwind, got {other:?}"),
    }
}

#[test]
fn driver_end_to_end_cfi_data_diff_symver_comm_and_syntax() {
    let asm = r#"
    .att_syntax
    .text
    .globl my_asm_fn
    .protected my_asm_fn
    .type my_asm_fn, @function
    my_asm_fn:
        .cfi_startproc
        push %rbp
        .cfi_def_cfa_offset 16
        .cfi_offset %rbp, -16
        mov %rsp, %rbp
        .cfi_def_cfa_register %rbp
        pop %rbp
        .cfi_def_cfa %rsp, 8
        ret
        .cfi_endproc
    .size my_asm_fn, . - my_asm_fn
    .symver my_asm_fn, my_asm_fn@@VER_1.0

    .rodata
    my_table:
    .Lstart:
        .4byte .Lend - .Lstart
        .asciz "ok"
    .Lend:

    .comm common_buf, 64, 16
    .lcomm local_buf, 32, 8
    "#;

    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut emitter = MockEmitter { arch: Arch::X86_64 };
    assert_eq!(emitter.default_syntax(), SyntaxMode::Intel);
    let mut next_sym = 0u32;
    let out = assemble_global_asm(
        &[asm.to_owned()],
        target,
        &ExistingSymbols::default(),
        &mut next_sym,
        &mut emitter,
    )
    .unwrap();

    assert_eq!(out.functions.len(), 1);
    let f = &out.functions[0];
    assert_eq!(f.name, "my_asm_fn");
    assert_eq!(f.linkage, ObjLinkage::Global);
    assert_eq!(f.visibility, ObjVisibility::Protected);
    assert!(matches!(f.unwind, Some(UnwindRecord::DwarfCfi { .. })));

    assert_eq!(
        out.directives,
        vec![GlobalAsmDirective::Symver {
            name: "my_asm_fn".to_owned(),
            version: "my_asm_fn@@VER_1.0".to_owned(),
        }]
    );

    // Data object with forward label diff `.Lend - .Lstart` == 4 + 3 = 7!
    let tbl = out
        .data_objects
        .iter()
        .find(|d| d.name == "my_table")
        .unwrap();
    assert_eq!(&tbl.bytes[0..4], &7u32.to_le_bytes());
    assert_eq!(&tbl.bytes[4..], b"ok\0");

    let comm = out
        .data_objects
        .iter()
        .find(|d| d.name == "common_buf")
        .unwrap();
    assert_eq!(comm.linkage, ObjLinkage::Common);
    assert_eq!(comm.zero_fill_len, 64);
    assert_eq!(comm.align, 16);

    let lcomm = out
        .data_objects
        .iter()
        .find(|d| d.name == "local_buf")
        .unwrap();
    assert_eq!(lcomm.linkage, ObjLinkage::Local);
    assert_eq!(lcomm.zero_fill_len, 32);
    assert_eq!(lcomm.align, 8);
}

#[test]
fn an_alternate_entry_is_a_function_of_its_own_unless_code_runs_into_it() {
    let assemble = |last: &str| {
        let source = format!(
            ".globl _first\n_first:\n.cfi_startproc\nnop\n{last}\n.alt_entry _second\n.globl _second\n_second:\nbrk #0\n.cfi_endproc\n"
        );
        let mut next_sym = 1;
        assemble_global_asm(
            &[source],
            TargetSpec::parse("aarch64-apple-darwin").unwrap(),
            &ExistingSymbols::default(),
            &mut next_sym,
            &mut MockEmitter { arch: Arch::AArch64 },
        )
    };
    let split = assemble("br x3").unwrap();
    let names: Vec<&str> = split.functions.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names.len(), 2);
    assert!(names[0].ends_with("first") && names[1].ends_with("second"));
    assert!(split.functions.iter().all(|f| f.unwind.is_some()));
    assert!(assemble("nop").is_err());
    assert!(assemble("adr lr, 0f\nbr x3\n0:").is_ok());
    assert!(assemble("cbz x0, 0f\nret\n0:").is_err());
}

#[test]
fn a_second_global_symbol_inside_one_elf_procedure_becomes_its_own_function() {
    let assemble = |last: &str| {
        let source = format!(
            ".globl first\n.type first, @function\nfirst:\n.cfi_startproc\nnop\n{last}\n.globl second\n.type second, @function\nsecond:\nbrk #0\n.cfi_endproc\n.size first, . - first\n"
        );
        let mut next_sym = 1;
        assemble_global_asm(
            &[source],
            TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap(),
            &ExistingSymbols::default(),
            &mut next_sym,
            &mut MockEmitter { arch: Arch::AArch64 },
        )
    };
    let split = assemble("br x3").unwrap();
    assert_eq!(split.functions.len(), 2);
    assert!(split.functions.iter().all(|f| f.unwind.is_some()));
    assert!(assemble("nop").is_err());
}
