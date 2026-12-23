//! Cross-platform object verification (SysV64 Linux ELF64 & Intel macOS Mach-O),
//! Itanium EH/LSDA, x86-64 TLS (LE/IE/TLV), DWARF/CodeView debug line tables,
//! SysV64 callee-saved shrink-wrapping, and native Windows `InlineAsm` execution tests.

use object::{
    Object, ObjectSection, ObjectSymbol, RelocationFlags, RelocationTarget,
};
use wz_ir::{
    AsmData, AsmOperandKind, AsmOptions, DataSection, EhClause, GlobalRef, ICmpPred, Linkage,
    Module, ModuleBuilder, Signature, TypeId, verify_module,
};
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
use wz_ir::{InstFlags, Opcode};
use wz_obj::{
    CfiOp, DataObject, DebugFile, DebugInfo, DefinedFunction, DwarfVersion, LineEntry,
    Linkage as ObjLinkage, ObjSymbolId, ObjectModule, ObjectOptions, RelocKind, Relocation,
    SectionKind, SymbolDecl, SymbolKind, UnwindRecord, Visibility as ObjVisibility, write_object,
};
use wz_target::{CallingConv, ObjectFormat, TargetSpec};
use wz_x86_64::{CompiledModule, ModuleCtx, SymRef, compile_module};

fn build_object_with_opts(
    ir: &Module,
    extern_data: &[bool],
    pic: bool,
    emit_debug: bool,
    debug_info: Option<DebugInfo>,
    line_entries_fn: impl Fn(&wz_x86_64::CompiledFunction) -> Vec<LineEntry>,
) -> (CompiledModule, Vec<u8>) {
    verify_module(ir).expect("IR module must verify");
    let num_funcs = ir.func_index.len();
    let num_data = ir.data_objects.len();
    let func_syms: Vec<SymRef> = (0..num_funcs as u32).map(SymRef).collect();
    let data_syms: Vec<SymRef> = (0..num_data as u32)
        .map(|i| SymRef(num_funcs as u32 + i))
        .collect();
    let first_free_sym = (num_funcs + num_data) as u32;

    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &data_syms,
        extern_data,
        first_free_sym,
        pic,
        emit_debug,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    let compiled = compile_module(ir, &ctx).expect("compile_module must succeed");

    let mut obj = ObjectModule::new(ir.target);
    obj.debug_info = debug_info;

    for (idx, entry) in ir.func_index.iter().enumerate() {
        let id = ObjSymbolId(func_syms[idx].0);
        match *entry {
            wz_ir::FuncEntry::Extern(ei) => {
                let ext = &ir.extern_funcs[ei as usize];
                obj.extern_symbols.push(SymbolDecl {
                    id,
                    name: ext.name.clone(),
                    linkage: ObjLinkage::External,
                    visibility: ObjVisibility::Default,
                    kind: SymbolKind::Function,
                    weak_import: false,
                    verbatim_name: false,
                });
            }
            wz_ir::FuncEntry::Defined(fi) => {
                let f = &ir.functions[fi as usize];
                let cf = compiled
                    .functions
                    .iter()
                    .find(|c| c.func == f.id)
                    .expect("compiled function");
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
                    line_entries: line_entries_fn(cf),
                    local_vars: Vec::new(),
                });
            }
        }
    }

    let abs64_reloc = match ir.target.object_format() {
        ObjectFormat::Coff => RelocKind::CoffAddr64,
        ObjectFormat::Elf | ObjectFormat::MachO => RelocKind::Abs64,
    };
    for (idx, d) in ir.data_objects.iter().enumerate() {
        let id = ObjSymbolId(data_syms[idx].0);
        let is_tls = d.section == DataSection::Tls;
        if extern_data.get(idx).copied().unwrap_or(false) {
            obj.extern_symbols.push(SymbolDecl {
                id,
                name: d.name.clone(),
                linkage: ObjLinkage::External,
                visibility: ObjVisibility::Default,
                kind: if is_tls {
                    SymbolKind::Tls
                } else {
                    SymbolKind::Data
                },
                weak_import: false,
                verbatim_name: false,
            });
            continue;
        }
        let section = match d.section {
            DataSection::Rodata => SectionKind::Rodata,
            DataSection::Data => SectionKind::Data,
            DataSection::Bss => SectionKind::Bss,
            DataSection::Tls => SectionKind::TlsData,
        };
        let relocs: Vec<Relocation> = d
            .relocs
            .iter()
            .map(|r| {
                let sym = match r.target {
                    GlobalRef::Func(fid) => ObjSymbolId(func_syms[fid.index()].0),
                    GlobalRef::Data(did) => ObjSymbolId(data_syms[did.index()].0),
                };
                Relocation {
                    offset: r.offset,
                    symbol: sym,
                    kind: abs64_reloc,
                    addend: r.addend,
                }
            })
            .collect();
        obj.data.push(DataObject {
            symbol: SymbolDecl {
                id,
                name: d.name.clone(),
                linkage: ObjLinkage::Global,
                visibility: ObjVisibility::Default,
                kind: if is_tls {
                    SymbolKind::Tls
                } else {
                    SymbolKind::Data
                },
                weak_import: false,
                verbatim_name: false,
            },
            section,
            bytes: d.bytes.clone(),
            zero_fill_len: 0,
            align: d.align.max(1),
            relocs,
            address_significant: true,
            comdat: None,
            section_override: None,
        });
    }

    for h in &compiled.helper_externs {
        obj.extern_symbols.push(SymbolDecl {
            id: ObjSymbolId(h.sym.0),
            name: h.name.clone(),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Function,
            weak_import: false,
            verbatim_name: false,
        });
    }

    let bytes =
        write_object(&ir.target, &obj, &ObjectOptions::default()).expect("write_object must succeed");
    (compiled, bytes)
}

// =============================================================================
// 1. Itanium EH / LSDA / Personality on Linux ELF64 (gnu & musl) & macOS Mach-O
// =============================================================================

#[test]
fn sysv64_itanium_eh_lsda_elf_and_macho() {
    for triple in [
        "x86_64-unknown-linux-gnu",
        "x86_64-unknown-linux-musl",
        "x86_64-apple-darwin",
    ] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut mb = ModuleBuilder::new(target);

        let personality = mb.declare_extern(
            "rust_eh_personality",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::SysV64),
        );
        let may_throw = mb.declare_extern(
            "may_throw",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::SysV64),
        );
        let cleanup_hook = mb.declare_extern(
            "cleanup_hook",
            Signature::new(vec![TypeId::I64], vec![], CallingConv::SysV64),
        );
        let typeinfo_sym = mb.add_data(
            "my_rtti_typeinfo",
            8,
            DataSection::Rodata,
            vec![0u8; 8],
        );

        let fid = mb.declare_function(
            "invoke_and_catch",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::SysV64,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb_entry = fb.create_block();
            let bb_ok = fb.create_block();
            let bb_lpad = fb.create_block();
            let bb_caught = fb.create_block();
            let bb_resume = fb.create_block();

            let arg = fb.param(0);

            fb.switch_to_block(bb_entry);
            let (_, res_opt) = fb.invoke(
                may_throw,
                &[arg],
                TypeId::I64,
                bb_ok,
                bb_lpad,
                None,
                None,
            );
            let res = res_opt.unwrap();

            fb.switch_to_block(bb_ok);
            fb.ret(&[res]);

            fb.switch_to_block(bb_lpad);
            let (_, lp) = fb.landingpad(
                TypeId::pair(TypeId::PTR, TypeId::I32).unwrap(),
                personality,
                true,
                vec![
                    EhClause::Catch(GlobalRef::Data(typeinfo_sym)),
                    EhClause::CatchAll,
                ],
            );
            let sel = fb.extract_result(lp, 1);
            let zero = fb.const_int(TypeId::I32, 0);
            let is_catch = fb.icmp(ICmpPred::Ne, sel, zero);
            fb.branch(is_catch, bb_caught, bb_resume);

            fb.switch_to_block(bb_caught);
            let caught_val = fb.const_int(TypeId::I64, 999);
            fb.ret(&[caught_val]);

            fb.switch_to_block(bb_resume);
            fb.call(cleanup_hook, &[arg], TypeId::VOID, None, None);
            fb.resume(lp);
            fb.finish();
        }

        let (compiled, obj_bytes) =
            build_object_with_opts(mb.module(), &[false], true, false, None, |_| Vec::new());

        // Verify CompiledFunction carries DwarfCfi with personality and populated LSDA.
        let cf = &compiled.functions[0];
        match &cf.unwind {
            UnwindRecord::DwarfCfi {
                personality: pers,
                lsda,
                ..
            } => {
                assert!(pers.is_some(), "{triple}: personality must be attached");
                let lsda = lsda.as_ref().expect("LSDA must be present");
                // Call-site table must cover [0..cf.bytes.len()) contiguously with landing_pad==0 gaps.
                let mut cursor = 0u32;
                for cs in &lsda.call_sites {
                    assert_eq!(cs.start, cursor, "{triple}: gap in LSDA call_sites");
                    assert!(cs.length > 0, "{triple}");
                    cursor += cs.length;
                }
                assert_eq!(cursor, cf.bytes.len() as u32, "{triple}");
                let invoke_sites: Vec<_> = lsda
                    .call_sites
                    .iter()
                    .filter(|cs| cs.landing_pad != 0)
                    .collect();
                assert_eq!(invoke_sites.len(), 1, "{triple}");
                assert!(invoke_sites[0].length > 0, "{triple}");
                assert!(invoke_sites[0].landing_pad > 0, "{triple}");
                assert_eq!(invoke_sites[0].action, 1, "{triple}");
                // 2 catch clauses + 1 trailing cleanup action = 3 actions.
                assert_eq!(lsda.actions.len(), 3, "{triple}");
                assert_eq!(lsda.actions[0].type_filter, 1);
                assert_eq!(lsda.actions[0].next_disp, 1);
                assert_eq!(lsda.actions[1].type_filter, 2);
                assert_eq!(lsda.actions[1].next_disp, 1);
                assert_eq!(lsda.actions[2].type_filter, 0);
                assert_eq!(lsda.actions[2].next_disp, 0);
                // type_table: [Some(typeinfo), None (CatchAll)]
                assert_eq!(lsda.type_table.len(), 2, "{triple}");
                assert!(lsda.type_table[0].is_some());
                assert!(lsda.type_table[1].is_none());
            }
            other => panic!("{triple}: expected DwarfCfi, got {other:?}"),
        }

        // Verify parsed container sections & `_Unwind_Resume` relocation!
        let parsed = object::File::parse(obj_bytes.as_slice()).expect("object::File::parse");
        let (eh_name, lsda_name, text_name, resume_sym_name) = match target.object_format() {
            ObjectFormat::Elf => (
                ".eh_frame",
                ".gcc_except_table.invoke_and_catch",
                ".text",
                "_Unwind_Resume",
            ),
            ObjectFormat::MachO => (
                "__eh_frame",
                "__gcc_except_tab",
                "__text",
                "__Unwind_Resume",
            ),
            ObjectFormat::Coff => unreachable!(),
        };
        let eh_sec = parsed
            .section_by_name(eh_name)
            .unwrap_or_else(|| panic!("{triple}: missing {eh_name}"));
        assert!(!eh_sec.data().unwrap().is_empty(), "{triple}: empty {eh_name}");
        let lsda_sec = parsed
            .section_by_name(lsda_name)
            .unwrap_or_else(|| panic!("{triple}: missing {lsda_name}"));
        assert!(
            !lsda_sec.data().unwrap().is_empty(),
            "{triple}: empty {lsda_name}"
        );

        let text_sec = parsed
            .section_by_name(text_name)
            .unwrap_or_else(|| panic!("{triple}: missing {text_name}"));
        let has_unwind_resume_reloc = text_sec.relocations().any(|(_, rel)| {
            if let RelocationTarget::Symbol(sid) = rel.target()
                && let Ok(sym) = parsed.symbol_by_index(sid)
                && let Ok(name) = sym.name()
            {
                return name == resume_sym_name;
            }
            false
        });
        assert!(
            has_unwind_resume_reloc,
            "{triple}: missing relocation targeting `{resume_sym_name}`"
        );
    }
}

// =============================================================================
// 2. Thread-Local Storage (`DataSection::Tls`) on ELF64 (LE & IE) & Mach-O TLV
// =============================================================================

#[test]
fn sysv64_tls_relocations_elf_le_ie_and_macho_tlv() {
    // (a) ELF64 Local-Exec (`pic = false`, locally defined TLS) -> R_X86_64_TPOFF32 + fs:[0]
    {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let tls_var = mb.add_data(
            "local_tls_counter",
            8,
            DataSection::Tls,
            42i64.to_le_bytes().to_vec(),
        );
        let fid = mb.declare_function("read_tls_le", vec![], vec![TypeId::I64], CallingConv::SysV64);
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let ptr = fb.addr_of_data(tls_var);
            let v = fb.load(ptr, TypeId::I64, 8);
            fb.ret(&[v]);
            fb.finish();
        }
        let (compiled, obj_bytes) =
            build_object_with_opts(mb.module(), &[false], false, false, None, |_| Vec::new());
        // Verify FS:[0] prefix `64` + `25 00 00 00 00` is present in function bytes.
        let code = &compiled.functions[0].bytes;
        assert!(
            code.windows(2).any(|w| w == [0x64, 0x48] || w == [0x64, 0x4C]),
            "expected FS segment prefix in ELF LE TLS code: {code:02X?}"
        );
        let parsed = object::File::parse(obj_bytes.as_slice()).unwrap();
        let text = parsed.section_by_name(".text").unwrap();
        let has_tpoff32 = text.relocations().any(|(_, rel)| {
            matches!(
                rel.flags(),
                RelocationFlags::Elf {
                    r_type: object::elf::R_X86_64_TPOFF32
                }
            )
        });
        assert!(has_tpoff32, "expected R_X86_64_TPOFF32 relocation in ELF64 Local-Exec TLS");
    }

    // (b) ELF64 Initial-Exec (`pic = true`) -> R_X86_64_GOTTPOFF
    {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let tls_var = mb.add_data(
            "pic_tls_counter",
            8,
            DataSection::Tls,
            7i64.to_le_bytes().to_vec(),
        );
        let fid = mb.declare_function("read_tls_ie", vec![], vec![TypeId::I64], CallingConv::SysV64);
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let ptr = fb.addr_of_data(tls_var);
            let v = fb.load(ptr, TypeId::I64, 8);
            fb.ret(&[v]);
            fb.finish();
        }
        let (_, obj_bytes) =
            build_object_with_opts(mb.module(), &[false], true, false, None, |_| Vec::new());
        let parsed = object::File::parse(obj_bytes.as_slice()).unwrap();
        let text = parsed.section_by_name(".text").unwrap();
        let has_gottpoff = text.relocations().any(|(_, rel)| {
            matches!(
                rel.flags(),
                RelocationFlags::Elf {
                    r_type: object::elf::R_X86_64_GOTTPOFF
                }
            )
        });
        assert!(has_gottpoff, "expected R_X86_64_GOTTPOFF relocation in ELF64 Initial-Exec TLS");
    }

    // (c) Intel macOS Mach-O (`x86_64-apple-darwin`) -> X86_64_RELOC_TLV
    {
        let target = TargetSpec::parse("x86_64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let tls_var = mb.add_data(
            "darwin_tls_counter",
            8,
            DataSection::Tls,
            99i64.to_le_bytes().to_vec(),
        );
        let fid =
            mb.declare_function("read_tls_tlv", vec![], vec![TypeId::I64], CallingConv::SysV64);
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let ptr = fb.addr_of_data(tls_var);
            let v = fb.load(ptr, TypeId::I64, 8);
            fb.ret(&[v]);
            fb.finish();
        }
        let (_, obj_bytes) =
            build_object_with_opts(mb.module(), &[false], true, false, None, |_| Vec::new());
        let parsed = object::File::parse(obj_bytes.as_slice()).unwrap();
        let text = parsed.section_by_name("__text").unwrap();
        let has_tlv = text.relocations().any(|(_, rel)| {
            matches!(
                rel.flags(),
                RelocationFlags::MachO {
                    r_type: object::macho::X86_64_RELOC_TLV,
                    r_pcrel: true,
                    r_length: 2,
                }
            )
        });
        assert!(has_tlv, "expected X86_64_RELOC_TLV relocation in Intel macOS Mach-O TLS");
    }
}

// =============================================================================
// 3. Debug Line Tables (`emit_debug: true`) on COFF, ELF64, and Mach-O
// =============================================================================

#[test]
fn debug_line_tables_emitted_on_coff_elf_and_macho() {
    for (triple, cc, emit_cv) in [
        ("x86_64-pc-windows-msvc", CallingConv::Win64, true),
        ("x86_64-unknown-linux-gnu", CallingConv::SysV64, false),
        ("x86_64-apple-darwin", CallingConv::SysV64, false),
    ] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("add_lines", vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], cc);
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.param(0);
            let b = fb.param(1);
            let sum = fb.add(a, b);
            let one = fb.const_int(TypeId::I64, 1);
            let out = fb.add(sum, one);
            fb.ret(&[out]);
            fb.finish();
        }

        let dbg_info = DebugInfo {
            producer: "whizzler-v2".to_owned(),
            comp_dir: ".".to_owned(),
            main_file: "src/lib.rs".to_owned(),
            files: vec![DebugFile {
                path: "src/lib.rs".to_owned(),
                directory: None,
                md5: None,
            }],
            dwarf_version: DwarfVersion::V4,
            emit_codeview: emit_cv,
            types: Vec::new(),
        };

        let (compiled, obj_bytes) = build_object_with_opts(
            mb.module(),
            &[],
            true,
            true,
            Some(dbg_info),
            |cf| {
                cf.inst_offsets
                    .iter()
                    .enumerate()
                    .map(|(i, &(_ir, off))| LineEntry {
                        code_offset: off,
                        file_id: 0,
                        line: (i as u32) + 10,
                        column: 1,
                        is_stmt: true,
                    })
                    .collect()
            },
        );

        assert!(
            !compiled.functions[0].inst_offsets.is_empty(),
            "{triple}: expected non-empty inst_offsets when emit_debug=true"
        );

        let parsed = object::File::parse(obj_bytes.as_slice()).unwrap();
        match target.object_format() {
            ObjectFormat::Coff => {
                let s = parsed.section_by_name(".debug$S").expect("missing .debug$S");
                let t = parsed.section_by_name(".debug$T").expect("missing .debug$T");
                assert!(!s.data().unwrap().is_empty());
                assert!(!t.data().unwrap().is_empty());
            }
            ObjectFormat::Elf => {
                let line = parsed
                    .section_by_name(".debug_line")
                    .expect("missing .debug_line");
                assert!(!line.data().unwrap().is_empty());
            }
            ObjectFormat::MachO => {
                let line = parsed
                    .section_by_name("__debug_line")
                    .expect("missing __debug_line");
                assert!(!line.data().unwrap().is_empty());
            }
        }
    }
}

// =============================================================================
// 4. SysV64 Callee-Saved Shrink-Wrapping & DWARF CFI Verification
// =============================================================================

#[test]
fn sysv64_callee_saved_shrink_wrapping_and_cfi() {
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin"] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut mb = ModuleBuilder::new(target);
        let slow_helper = mb.declare_extern(
            "slow_helper",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::SysV64),
        );
        let fid = mb.declare_function(
            "fast_or_slow",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::SysV64,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb_entry = fb.create_block();
            let bb_fast = fb.create_block();
            let bb_slow = fb.create_block();

            let x = fb.param(0);
            fb.switch_to_block(bb_entry);
            let zero = fb.const_int(TypeId::I64, 0);
            let is_zero = fb.icmp(ICmpPred::Eq, x, zero);
            fb.branch(is_zero, bb_fast, bb_slow);

            fb.switch_to_block(bb_fast);
            let c42 = fb.const_int(TypeId::I64, 42);
            fb.ret(&[c42]);

            // Slow path makes two calls and keeps `r1` live across the second call ->
            // forces a callee-saved GPR (`rbx`) + stack alignment!
            fb.switch_to_block(bb_slow);
            let r1 = fb.call(slow_helper, &[x], TypeId::I64, None, None).unwrap();
            let r2 = fb.call(slow_helper, &[r1], TypeId::I64, None, None).unwrap();
            let sum = fb.add(r1, r2);
            fb.ret(&[sum]);
            fb.finish();
        }

        let (compiled, _obj_bytes) =
            build_object_with_opts(mb.module(), &[], true, false, None, |_| Vec::new());
        let cf = &compiled.functions[0];
        let code = &cf.bytes;

        // Fast path starts at offset 0: must NOT begin with callee-saved push (`53`/`55`/`41 54..57`)
        // or `sub rsp, imm` (`48 83 EC` / `48 81 EC`)!
        assert_ne!(code[0], 0x53, "{triple}: block 0 must not push rbx: {code:02X?}");
        assert_ne!(code[0], 0x55, "{triple}: block 0 must not push rbp: {code:02X?}");
        assert!(
            !(code.len() >= 2 && code[0] == 0x41 && (0x54..=0x57).contains(&code[1])),
            "{triple}: block 0 must not push r12..r15: {code:02X?}"
        );
        assert!(
            !(code.len() >= 3 && code[0] == 0x48 && code[1] == 0x83 && code[2] == 0xEC),
            "{triple}: block 0 must not sub rsp: {code:02X?}"
        );

        // Slow path MUST save & restore a callee-saved GPR (`push rbx` = 0x53, `pop rbx` = 0x5B,
        // or `41 54..57` / `41 5C..5F`) somewhere after offset 0.
        let has_slow_push = code[1..].contains(&0x53)
            || code[1..].windows(2).any(|w| w[0] == 0x41 && (0x54..=0x57).contains(&w[1]));
        let has_slow_pop = code[1..].contains(&0x5B)
            || code[1..].windows(2).any(|w| w[0] == 0x41 && (0x5C..=0x5F).contains(&w[1]));
        assert!(has_slow_push, "{triple}: slow path must push callee-saved reg: {code:02X?}");
        assert!(has_slow_pop, "{triple}: slow path must pop callee-saved reg: {code:02X?}");

        // Verify DWARF CFI contains AdvanceLoc, DefCfaOffset, Offset, RememberState, RestoreState!
        match &cf.unwind {
            UnwindRecord::DwarfCfi { cfi_ops, .. } => {
                assert!(
                    cfi_ops.iter().any(|op| matches!(op, CfiOp::AdvanceLoc(_))),
                    "{triple}: expected AdvanceLoc in shrink-wrapped CFI: {cfi_ops:?}"
                );
                assert!(
                    cfi_ops.iter().any(|op| matches!(op, CfiOp::DefCfaOffset(_))),
                    "{triple}: expected DefCfaOffset in shrink-wrapped CFI: {cfi_ops:?}"
                );
                assert!(
                    cfi_ops.iter().any(|op| matches!(op, CfiOp::Offset { .. })),
                    "{triple}: expected Offset in shrink-wrapped CFI: {cfi_ops:?}"
                );
                assert!(
                    cfi_ops.iter().any(|op| matches!(op, CfiOp::RememberState)),
                    "{triple}: expected RememberState in shrink-wrapped CFI: {cfi_ops:?}"
                );
                assert!(
                    cfi_ops.iter().any(|op| matches!(op, CfiOp::RestoreState)),
                    "{triple}: expected RestoreState in shrink-wrapped CFI: {cfi_ops:?}"
                );
            }
            other => panic!("{triple}: expected DwarfCfi, got {other:?}"),
        }
    }
}

// =============================================================================
// 5. Inline Assembly Fail-Closed + Native Windows Hardware Execution
// =============================================================================

#[test]
fn inline_asm_fails_closed_on_unsupported_mnemonic() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("bad_asm", vec![TypeId::I64], vec![TypeId::I64], CallingConv::SysV64);
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);
        let res = fb
            .inline_asm(
                AsmData {
                    template: "totally_bogus_mnemonic ${0}, 1".to_owned(),
                    operands: vec![AsmOperandKind::InOut {
                        constraint: "reg".to_owned(),
                        in_value: x,
                        out_ty: TypeId::I64,
                    }],
                    clobbers: Vec::new(),
                    options: AsmOptions::default(),
                },
                TypeId::I64,
            )
            .unwrap();
        fb.ret(&[res]);
        fb.finish();
    }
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
    let err = compile_module(mb.module(), &ctx).expect_err("unsupported mnemonic must fail closed");
    assert!(
        err.message.contains("unsupported"),
        "expected unsupported diagnostic, got: {err}"
    );
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[test]
fn native_win64_inline_asm_exec() {
    use std::process::Command;

    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::Win64);
    {
        let mut fb = mb.build_function(main_id);
        let bb = fb.create_block();
        fb.switch_to_block(bb);

        // 1. Empty template (`black_box` compiler barrier) preserving value 10.
        let c10 = fb.const_int(TypeId::I64, 10);
        let bb_val = fb
            .inline_asm(
                AsmData {
                    template: String::new(),
                    operands: vec![AsmOperandKind::InOut {
                        constraint: "reg".to_owned(),
                        in_value: c10,
                        out_ty: TypeId::I64,
                    }],
                    clobbers: vec!["memory".to_owned()],
                    options: AsmOptions {
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::I64,
            )
            .unwrap();

        // 2. Intel syntax: `nop; pause; add ${0}, ${1}; xor ${0}, 0x5` => (10 + 25) ^ 5 = 35 ^ 5 = 38.
        let c25 = fb.const_int(TypeId::I64, 25);
        let arith_val = fb
            .inline_asm(
                AsmData {
                    template: "nop\npause\nadd ${0}, ${1}; xor ${0}, 0x5".to_owned(),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "reg".to_owned(),
                            in_value: bb_val,
                            out_ty: TypeId::I64,
                        },
                        AsmOperandKind::In {
                            constraint: "reg".to_owned(),
                            value: c25,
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

        // 3. AT&T syntax: `addq $4, ${0}` => 38 + 4 = 42.
        let att_val = fb
            .inline_asm(
                AsmData {
                    template: "addq $4, ${0}".to_owned(),
                    operands: vec![AsmOperandKind::InOut {
                        constraint: "reg".to_owned(),
                        in_value: arith_val,
                        out_ty: TypeId::I64,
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

        // 4. `rdtsc` returning `(eax, edx)` pair; verify timestamp `(edx << 32) | eax != 0`.
        let tsc_pair = fb
            .inline_asm(
                AsmData {
                    template: "rdtsc".to_owned(),
                    operands: vec![
                        AsmOperandKind::Out {
                            constraint: "eax".to_owned(),
                            ty: TypeId::I32,
                        },
                        AsmOperandKind::Out {
                            constraint: "edx".to_owned(),
                            ty: TypeId::I32,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::pair(TypeId::I32, TypeId::I32).unwrap(),
            )
            .unwrap();
        let tsc_lo = fb.extract_result(tsc_pair, 0);
        let tsc_hi = fb.extract_result(tsc_pair, 1);
        let tsc_or = fb.binop(Opcode::Or, InstFlags::NONE, tsc_lo, tsc_hi);
        let z32 = fb.const_int(TypeId::I32, 0);
        let tsc_nonzero = fb.icmp(ICmpPred::Ne, tsc_or, z32);

        let bb_ok = fb.create_block();
        let bb_fail = fb.create_block();
        fb.branch(tsc_nonzero, bb_ok, bb_fail);

        fb.switch_to_block(bb_ok);
        let ret32 = fb.cast(Opcode::Trunc, att_val, TypeId::I32);
        fb.ret(&[ret32]);

        fb.switch_to_block(bb_fail);
        let bad = fb.const_int(TypeId::I32, 1);
        fb.ret(&[bad]);
        fb.finish();
    }

    let (_, obj_bytes) =
        build_object_with_opts(mb.module(), &[], true, false, None, |_| Vec::new());

    let dir = std::env::temp_dir().join(format!("wz_x86_64_inline_asm_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let obj_path = dir.join("inline_asm.obj");
    let exe_path = dir.join("inline_asm.exe");
    std::fs::write(&obj_path, &obj_bytes).unwrap();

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
        "link.exe failed:\n{}\n{}",
        String::from_utf8_lossy(&link.stdout),
        String::from_utf8_lossy(&link.stderr)
    );

    let run = Command::new(&exe_path).output().expect("execute inline_asm.exe");
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(run.status.code(), Some(42), "inline_asm.exe must return 42");
}

#[test]
fn sysv64_shared_itanium_landing_pad_with_phi_preserves_rax_rdx_and_verifies() {
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin"] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut mb = ModuleBuilder::new(target);

        let personality = mb.declare_extern(
            "rust_eh_personality",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::SysV64),
        );
        let step1 = mb.declare_extern(
            "step1",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::SysV64),
        );
        let step2 = mb.declare_extern(
            "step2",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::SysV64),
        );
        let cleanup_hook = mb.declare_extern(
            "cleanup_hook",
            Signature::new(vec![TypeId::I64, TypeId::I32], vec![], CallingConv::SysV64),
        );

        let fid = mb.declare_function(
            "shared_lpad_fn",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::SysV64,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb_entry = fb.create_block();
            let bb_mid = fb.create_block();
            let bb_ok = fb.create_block();
            let bb_lpad = fb.create_block();

            let arg = fb.param(0);

            fb.switch_to_block(bb_entry);
            let c1 = fb.const_int(TypeId::I64, 101);
            let (_, r1_opt) = fb.invoke(step1, &[arg], TypeId::I64, bb_mid, bb_lpad, None, None);
            let r1 = r1_opt.unwrap();

            fb.switch_to_block(bb_mid);
            let c2 = fb.const_int(TypeId::I64, 202);
            let (_, r2_opt) = fb.invoke(step2, &[r1], TypeId::I64, bb_ok, bb_lpad, None, None);
            let r2 = r2_opt.unwrap();

            fb.switch_to_block(bb_ok);
            fb.ret(&[r2]);

            // Shared LandingPad with BOTH a user Phi AND LandingPad `(rax, rdx)` result!
            fb.switch_to_block(bb_lpad);
            let (_, stage) = fb.phi(TypeId::I64, &[(bb_entry, c1), (bb_mid, c2)]);
            let (_, lp) = fb.landingpad(
                TypeId::pair(TypeId::PTR, TypeId::I32).unwrap(),
                personality,
                true,
                vec![EhClause::CatchAll],
            );
            let sel = fb.extract_result(lp, 1);
            fb.call(cleanup_hook, &[stage, sel], TypeId::VOID, None, None);
            fb.resume(lp);
            fb.finish();
        }

        // `build_object_with_opts` runs `compile_module` with `verify_regalloc: true`!
        let (compiled, _obj_bytes) =
            build_object_with_opts(mb.module(), &[], true, false, None, |_| Vec::new());

        let cf = &compiled.functions[0];
        let UnwindRecord::DwarfCfi {
            lsda: Some(lsda), ..
        } = &cf.unwind
        else {
            panic!("{triple}: expected DwarfCfi with LSDA");
        };
        let invoke_sites: Vec<_> = lsda
            .call_sites
            .iter()
            .filter(|cs| cs.landing_pad != 0)
            .collect();
        assert_eq!(
            invoke_sites.len(),
            2,
            "{triple}: expected 2 invoke call sites"
        );
        // Each invoke's unwind edge is a distinct critical-edge split block.
        assert_ne!(
            invoke_sites[0].landing_pad, invoke_sites[1].landing_pad,
            "{triple}: shared LandingPad call sites must target distinct split blocks"
        );
        // Verify neither split block immediately writes to `eax`/`rax` (`B8..` / `48 C7 C0` / `48 B8`)
        // or `edx`/`rdx` (`BA..` / `48 C7 C2` / `48 BA`) as its very first instruction!
        let code = &cf.bytes;
        for (idx, cs) in invoke_sites.iter().enumerate() {
            let lp_off = cs.landing_pad as usize;
            let first = code[lp_off];
            assert_ne!(
                first, 0xB8,
                "{triple}: split block {idx} at {lp_off:#x} clobbers eax/rax with mov imm32: {:02X?}",
                &code[lp_off..code.len().min(lp_off + 16)]
            );
            assert_ne!(
                first, 0xBA,
                "{triple}: split block {idx} at {lp_off:#x} clobbers edx/rdx with mov imm32: {:02X?}",
                &code[lp_off..code.len().min(lp_off + 16)]
            );
        }
    }
}

#[test]
fn inline_asm_fails_closed_on_reg_abcd_exhaustion_32bit_mem_base_and_imm_overflow() {
    let compile_asm = |template: &str,
                       operands: Vec<AsmOperandKind>,
                       clobbers: Vec<String>,
                       att_syntax: bool,
                       ret_ty: TypeId| {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "asm_case",
            vec![TypeId::I64],
            vec![ret_ty],
            CallingConv::SysV64,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let x = fb.param(0);
            let patched_ops: Vec<AsmOperandKind> = operands
                .into_iter()
                .map(|op| match op {
                    AsmOperandKind::In { constraint, .. } => AsmOperandKind::In {
                        constraint,
                        value: x,
                    },
                    AsmOperandKind::InOut {
                        constraint, out_ty, ..
                    } => AsmOperandKind::InOut {
                        constraint,
                        in_value: x,
                        out_ty,
                    },
                    other => other,
                })
                .collect();
            let res = fb.inline_asm(
                AsmData {
                    template: template.to_owned(),
                    operands: patched_ops,
                    clobbers,
                    options: AsmOptions {
                        att_syntax,
                        ..AsmOptions::default()
                    },
                },
                ret_ty,
            );
            if let Some(v) = res {
                fb.ret(&[v]);
            } else {
                fb.ret(&[]);
            }
            fb.finish();
        }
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
        compile_module(mb.module(), &ctx)
    };

    let dummy = wz_ir::ValueId::new(0);

    // 1. >4 `reg_abcd` operands must fail closed.
    let err = compile_asm(
        "nop",
        (0..5)
            .map(|_| AsmOperandKind::In {
                constraint: "reg_abcd".to_owned(),
                value: dummy,
            })
            .collect(),
        Vec::new(),
        false,
        TypeId::VOID,
    )
    .expect_err(">4 reg_abcd must fail closed");
    assert!(err.message.contains("unsupported"), "got: {err}");

    // 2. `Out("reg_abcd")` when all 4 a/b/c/d registers are explicitly clobbered must fail closed.
    let err = compile_asm(
        "mov ${0}, 1",
        vec![AsmOperandKind::Out {
            constraint: "reg_abcd".to_owned(),
            ty: TypeId::I64,
        }],
        vec![
            "rax".to_owned(),
            "rcx".to_owned(),
            "rdx".to_owned(),
            "rbx".to_owned(),
        ],
        false,
        TypeId::I64,
    )
    .expect_err("reg_abcd output with all abcd clobbered must fail closed");
    assert!(err.message.contains("unsupported"), "got: {err}");

    // 3. Intel 32-bit memory base `[ebx + 4]` must fail closed.
    let err = compile_asm(
        "mov eax, [ebx + 4]",
        vec![AsmOperandKind::Out {
            constraint: "eax".to_owned(),
            ty: TypeId::I32,
        }],
        Vec::new(),
        false,
        TypeId::I32,
    )
    .expect_err("Intel 32-bit base reg [ebx + 4] must fail closed");
    assert!(err.message.contains("unsupported"), "got: {err}");

    // 4. AT&T 32-bit memory base `4(%ebx)` must fail closed.
    let err = compile_asm(
        "movl 4(%ebx), %eax",
        vec![AsmOperandKind::Out {
            constraint: "eax".to_owned(),
            ty: TypeId::I32,
        }],
        Vec::new(),
        true,
        TypeId::I32,
    )
    .expect_err("AT&T 32-bit base reg 4(%ebx) must fail closed");
    assert!(err.message.contains("unsupported"), "got: {err}");

    // 5. 32-bit `mov eax, 0x1_0000_0005` immediate overflow must fail closed.
    let err = compile_asm(
        "mov eax, 0x100000005",
        vec![AsmOperandKind::Out {
            constraint: "eax".to_owned(),
            ty: TypeId::I32,
        }],
        Vec::new(),
        false,
        TypeId::I32,
    )
    .expect_err("mov eax, 0x1_0000_0005 must fail closed");
    assert!(err.message.contains("unsupported"), "got: {err}");

    // 6. Shift immediate `shl rax, 257` out of u8 range must fail closed.
    let err = compile_asm(
        "shl rax, 257",
        vec![AsmOperandKind::InOut {
            constraint: "rax".to_owned(),
            in_value: dummy,
            out_ty: TypeId::I64,
        }],
        Vec::new(),
        false,
        TypeId::I64,
    )
    .expect_err("shl rax, 257 must fail closed");
    assert!(err.message.contains("unsupported"), "got: {err}");
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[test]
fn native_win64_inline_asm_inout_and_in_same_ssa_value_do_not_alias() {
    use std::process::Command;

    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);

    // Helper taking `x: i64` and running `mov ${0}, 0; add ${0}, ${1}` with BOTH `${0}` (`InOut`)
    // and `${1}` (`In`) bound to the SAME SSA value `x`. Must return `x` (NOT `0`)!
    let helper_id = mb.declare_function(
        "asm_same_ssa_inout_in",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(helper_id);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);
        let res = fb
            .inline_asm(
                AsmData {
                    template: "mov ${0}, 0; add ${0}, ${1}".to_owned(),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "reg".to_owned(),
                            in_value: x,
                            out_ty: TypeId::I64,
                        },
                        AsmOperandKind::In {
                            constraint: "reg".to_owned(),
                            value: x,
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
        fb.ret(&[res]);
        fb.finish();
    }

    let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::Win64);
    {
        let mut fb = mb.build_function(main_id);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let c57 = fb.const_int(TypeId::I64, 57);
        let out = fb.call(helper_id, &[c57], TypeId::I64, None, None).unwrap();
        let ret32 = fb.cast(Opcode::Trunc, out, TypeId::I32);
        fb.ret(&[ret32]);
        fb.finish();
    }

    let (_, obj_bytes) =
        build_object_with_opts(mb.module(), &[], true, false, None, |_| Vec::new());

    let dir = std::env::temp_dir().join(format!(
        "wz_x86_64_inline_asm_inout_alias_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let obj_path = dir.join("inout_alias.obj");
    let exe_path = dir.join("inout_alias.exe");
    std::fs::write(&obj_path, &obj_bytes).unwrap();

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
        "link.exe failed:\n{}\n{}",
        String::from_utf8_lossy(&link.stdout),
        String::from_utf8_lossy(&link.stderr)
    );

    let run = Command::new(&exe_path)
        .output()
        .expect("execute inout_alias.exe");
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(
        run.status.code(),
        Some(57),
        "InOut + In on same SSA value must not alias (expected 57, got {:?})",
        run.status.code()
    );
}
