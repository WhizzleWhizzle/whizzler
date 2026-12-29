//! Step 6 Track 6A verification suite for `wz-arm64`:
//! - Itanium EH / LSDA / Personality (`Invoke` + `LandingPad` + `Resume`) on Darwin & Linux
//! - Shared `LandingPad` with 2 `Invoke`s + `Phi` under `verify_regalloc: true`
//! - Cross-platform ARM64 targets (`aarch64-apple-darwin`, `aarch64-unknown-linux-{gnu,musl}`,
//!   `aarch64-pc-windows-msvc`), including Darwin `tlv_clobbers()`, ELF64 TLS LE/IE,
//!   Windows ARM64 `__chkstk` + `.pdata`/`.xdata` + CodeView `.debug$S`, and DWARF `.debug_line`
//! - LSE vs LL/SC atomics (8/16/32/64-bit RMW + CAS + 128-bit `casp` vs `ldaxp`/`stlxp` + `clrex`)
//!   and exact memory orderings (`Relaxed`, `Acquire`, `Release`, `AcqRel`, `SeqCst`)
//! - Zero-`unsafe` AArch64 `InlineAsm` (including `black_box`, `mrs cntvct_el0`, `InOut` + `In`
//!   aliasing prevention, and fail-closed diagnostics)

use object::{Object, ObjectSection, ObjectSymbol, RelocationFlags};
use wz_arm64::enc::{A64Inst, BarrierOpt, Gpr, MemSize, Size, SysReg, encode};
use wz_arm64::{CompiledModule, ModuleCtx, compile_module};
use wz_ir::{
    AsmData, AsmOperandKind, AsmOptions, AtomicOrder, AtomicRmwOp, DataSection, EhClause,
    FuncEntry, FunctionBuilder, FunctionMeta, GlobalRef, ICmpPred, InstFlags, Module, Opcode,
    Signature, StackSlot, TypeId, verify_module,
};
use wz_obj::{
    DataObject, DebugFile, DebugFormat, DebugInfo, DefinedFunction, DwarfVersion, LineEntry,
    Linkage as ObjLinkage, ObjSymbolId, ObjectModule, ObjectOptions, SectionKind, SymbolDecl,
    SymbolKind, UNWIND_ARM64_MODE_FRAME, UNWIND_HAS_LSDA, Visibility as ObjVisibility,
    write_object,
};
use wz_target::{Arm64Features, CallingConv, CpuFeatures, ObjectFormat, Os, TargetSpec};

fn words(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0, "AArch64 code size must be 4-byte aligned");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

/// Compiles `module` via `wz_arm64::compile_module` and serializes to an object file via `wz-obj`.
fn compile_and_link_obj(
    module: &Module,
    extern_data: &[bool],
    pic: bool,
    emit_debug: bool,
) -> (CompiledModule, Vec<u8>) {
    compile_and_link_obj_with_dwarf(module, extern_data, pic, emit_debug, false)
}

fn compile_and_link_obj_with_dwarf(
    module: &Module,
    extern_data: &[bool],
    pic: bool,
    emit_debug: bool,
    force_dwarf_unwind: bool,
) -> (CompiledModule, Vec<u8>) {
    verify_module(module).expect("test IR must verify");
    let n_funcs = module.func_index.len();
    let n_data = module.data_objects.len();
    let func_syms: Vec<wz_arm64::enc::SymRef> =
        (0..n_funcs as u32).map(wz_arm64::enc::SymRef).collect();
    let data_syms: Vec<wz_arm64::enc::SymRef> = ((n_funcs as u32)..((n_funcs + n_data) as u32))
        .map(wz_arm64::enc::SymRef)
        .collect();
    let first_free_sym = (n_funcs + n_data) as u32;

    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &data_syms,
        extern_data,
        first_free_sym,
        pic,
        emit_debug,
        verify_regalloc: true,
        force_dwarf_unwind,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let compiled = compile_module(module, &ctx).expect("wz-arm64 compilation must succeed");

    let mut obj = ObjectModule::new(module.target);
    let mut opts = ObjectOptions::default();
    if emit_debug {
        opts.debug_format = DebugFormat::Auto;
    }

    for (idx, entry) in module.func_index.iter().enumerate() {
        if let FuncEntry::Extern(ei) = *entry {
            let ext = &module.extern_funcs[ei as usize];
            obj.extern_symbols.push(SymbolDecl {
                id: ObjSymbolId(func_syms[idx].0),
                name: ext.name.clone(),
                linkage: ObjLinkage::External,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            });
        }
    }

    let mut cf_by_func: Vec<Option<&wz_arm64::CompiledFunction>> = vec![None; n_funcs];
    for cf in &compiled.functions {
        cf_by_func[cf.func.index()] = Some(cf);
    }
    for (idx, entry) in module.func_index.iter().enumerate() {
        let FuncEntry::Defined(fi) = *entry else {
            continue;
        };
        let f = &module.functions[fi as usize];
        let cf = cf_by_func[idx].expect("compiled function");
        let line_entries = if emit_debug {
            cf.inst_offsets
                .iter()
                .enumerate()
                .map(|(k, &(_ir, off))| LineEntry {
                    code_offset: off,
                    file_id: 0,
                    line: (k as u32) + 10,
                    column: 1,
                    is_stmt: true,
                })
                .collect()
        } else {
            Vec::new()
        };
        obj.functions.push(DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(func_syms[idx].0),
                name: f.name.clone(),
                linkage: ObjLinkage::Global,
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
            line_entries,
            local_vars: Vec::new(),
        });
    }
    for of in &compiled.outlined_functions {
        obj.functions.push(DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(of.sym.0),
                name: of.name.clone(),
                linkage: ObjLinkage::Local,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            bytes: of.bytes.clone(),
            align: of.align,
            relocs: of.relocs.clone(),
            unwind: Some(of.unwind.clone()),
            cold: false,
            address_significant: false,
            comdat: None,
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });
    }

    for (idx, d) in module.data_objects.iter().enumerate() {
        let is_ext = extern_data.get(idx).copied().unwrap_or(false);
        let sym_kind = if d.section == DataSection::Tls {
            SymbolKind::Tls
        } else {
            SymbolKind::Data
        };
        if is_ext {
            obj.extern_symbols.push(SymbolDecl {
                id: ObjSymbolId(data_syms[idx].0),
                name: d.name.clone(),
                linkage: ObjLinkage::External,
                visibility: ObjVisibility::Default,
                kind: sym_kind,
                weak_import: false,
                verbatim_name: false,
            });
        } else {
            let sec = match d.section {
                DataSection::Tls => SectionKind::TlsData,
                DataSection::InitArray => SectionKind::InitArray,
                DataSection::PgoCnt => SectionKind::Custom(".wz_pgo_cnt".to_owned()),
                DataSection::PgoMeta => SectionKind::Custom(".wz_pgo_meta".to_owned()),
                DataSection::Rodata => SectionKind::Rodata,
                DataSection::Data => SectionKind::Data,
                DataSection::Bss => SectionKind::Bss,
            };
            let (bytes, zero_fill) = if sec == SectionKind::Bss {
                (Vec::new(), d.bytes.len() as u64)
            } else {
                (d.bytes.clone(), 0)
            };
            obj.data.push(DataObject {
                symbol: SymbolDecl {
                    id: ObjSymbolId(data_syms[idx].0),
                    name: d.name.clone(),
                    linkage: ObjLinkage::Global,
                    visibility: ObjVisibility::Default,
                    kind: sym_kind,
                    weak_import: false,
                    verbatim_name: false,
                },
                section: sec,
                bytes,
                zero_fill_len: zero_fill,
                align: d.align.max(1),
                relocs: Vec::new(),
                address_significant: true,
                comdat: None,
                section_override: None,
            });
        }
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

    if emit_debug {
        obj.debug_info = Some(DebugInfo {
            producer: "whizzler-v2-test".to_owned(),
            comp_dir: ".".to_owned(),
            main_file: "test.rs".to_owned(),
            files: vec![DebugFile {
                path: "test.rs".to_owned(),
                directory: None,
                md5: None,
            }],
            dwarf_version: DwarfVersion::V4,
            emit_codeview: module.target.os == Os::Windows,
            types: Vec::new(),
        });
    }

    let bytes = write_object(&module.target, &obj, &opts).expect("wz-obj write_object must succeed");
    (compiled, bytes)
}

fn build_eh_module(triple: &str) -> Module {
    let target = TargetSpec::parse(triple).unwrap();
    let cc = target.default_c_call_conv();
    let mut m = Module::new(target);

    let pers = m.declare_extern_func(
        "rust_eh_personality",
        Signature::new(vec![], vec![TypeId::I32], cc),
    );
    let may_throw = m.declare_extern_func(
        "may_throw",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc),
    );
    let rtti_ty = m.add_data_object("my_rtti_typeinfo", 8, DataSection::Rodata, vec![0; 8]);

    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc);
    let mut meta = FunctionMeta::new(target.features);
    meta.personality = Some(pers);
    let fid = m.define_function("eh_catch_and_resume", sig, Some(meta));
    let f = m.defined_func_mut(fid).unwrap();
    let entry = f.create_block();
    let normal_bb = f.create_block();
    let lpad_bb = f.create_block();
    let catch_bb = f.create_block();
    let resume_bb = f.create_block();
    let p0 = f.params[0];

    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(entry);
    let (_, call_res) = b.invoke(may_throw, &[p0], TypeId::I64, normal_bb, lpad_bb, None, None);
    let call_res = call_res.unwrap();

    b.switch_to_block(normal_bb);
    let one = b.const_int(TypeId::I64, 1);
    let sum = b.add(call_res, one);
    b.ret(&[sum]);

    b.switch_to_block(lpad_bb);
    let (_, lp_pair) = b.landingpad(
        TypeId::pair(TypeId::PTR, TypeId::I32).unwrap(),
        pers,
        true,
        vec![EhClause::Catch(GlobalRef::Data(rtti_ty)), EhClause::CatchAll],
    );
    let exn_ptr = b.extract_result(lp_pair, 0);
    let sel = b.extract_result(lp_pair, 1);
    let zero32 = b.const_int(TypeId::I32, 0);
    let is_catch = b.icmp(ICmpPred::Ne, sel, zero32);
    b.branch(is_catch, catch_bb, resume_bb);

    b.switch_to_block(catch_bb);
    let caught_val = b.const_int(TypeId::I64, 99);
    b.ret(&[caught_val]);

    b.switch_to_block(resume_bb);
    b.resume(exn_ptr);

    m
}

// ---------------------------------------------------------------------------
// 1. Darwin Itanium EH + LSDA + shared LandingPad with 2 Invokes + Phi + TLV
// ---------------------------------------------------------------------------

#[test]
fn darwin_itanium_eh_emits_eh_frame_and_lsda_and_personality() {
    let m = build_eh_module("aarch64-apple-darwin");
    let (compiled, obj_bytes) = compile_and_link_obj(&m, &[false], true, false);

    assert!(
        compiled
            .helper_externs
            .iter()
            .any(|h| h.name == "_Unwind_Resume"),
        "expected _Unwind_Resume helper extern, got {:?}",
        compiled.helper_externs
    );

    let file = object::File::parse(&*obj_bytes).expect("valid Mach-O");
    let section_names: Vec<String> = file
        .sections()
        .filter_map(|s| s.name().ok().map(ToOwned::to_owned))
        .collect();
    // Standard ARM64 LSDA frames use native Mach-O compact unwind (`UNWIND_HAS_LSDA`)
    // with zero `__eh_frame` section emitted.
    assert!(
        file.section_by_name("__eh_frame").is_none(),
        "compact unwind with LSDA must not emit __eh_frame: {section_names:?}"
    );
    let cu = file
        .section_by_name("__compact_unwind")
        .expect("missing __compact_unwind");
    let cu_data = cu.data().expect("compact unwind bytes");
    assert_eq!(cu_data.len(), 32);
    let enc = u32::from_le_bytes(cu_data[12..16].try_into().unwrap());
    assert_ne!(enc & UNWIND_HAS_LSDA, 0, "expected UNWIND_HAS_LSDA in 0x{enc:08x}");
    assert_eq!(
        enc & wz_obj::UNWIND_ARM64_MODE_MASK,
        UNWIND_ARM64_MODE_FRAME,
        "expected UNWIND_ARM64_MODE_FRAME in 0x{enc:08x}"
    );
    let cu_reloc_offsets: Vec<u64> = cu.relocations().map(|(off, _)| off).collect();
    assert!(cu_reloc_offsets.contains(&0));
    assert!(cu_reloc_offsets.contains(&16));
    assert!(cu_reloc_offsets.contains(&24));

    assert!(
        section_names.iter().any(|n| n == "__gcc_except_tab"),
        "missing __gcc_except_tab in {section_names:?}"
    );
    let sym_names: Vec<String> = file
        .symbols()
        .filter_map(|s| s.name().ok().map(ToOwned::to_owned))
        .collect();
    assert!(
        sym_names.iter().any(|n| n.contains("rust_eh_personality")),
        "missing rust_eh_personality symbol in {sym_names:?}"
    );
    assert!(
        sym_names.iter().any(|n| n.contains("_Unwind_Resume")),
        "missing _Unwind_Resume symbol in {sym_names:?}"
    );

    // Companion check: `force_dwarf_unwind: true` still emits `__eh_frame` alongside LSDA.
    let (_, forced_bytes) = compile_and_link_obj_with_dwarf(&m, &[false], true, false, true);
    let forced_file = object::File::parse(&*forced_bytes).expect("valid forced-DWARF Mach-O");
    assert!(
        forced_file.section_by_name("__eh_frame").is_some(),
        "force_dwarf_unwind: true must emit __eh_frame"
    );
    assert!(
        forced_file.section_by_name("__gcc_except_tab").is_some(),
        "force_dwarf_unwind: true must emit __gcc_except_tab"
    );
}

#[test]
fn darwin_shared_landing_pad_two_invokes_with_phi_passes_regalloc_verifier() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let cc = target.default_c_call_conv();
    let mut m = Module::new(target);

    let pers = m.declare_extern_func(
        "rust_eh_personality",
        Signature::new(vec![], vec![TypeId::I32], cc),
    );
    let step_fn = m.declare_extern_func(
        "step_may_throw",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc),
    );

    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc);
    let mut meta = FunctionMeta::new(target.features);
    meta.personality = Some(pers);
    let fid = m.define_function("two_invokes_shared_lpad", sig, Some(meta));
    let f = m.defined_func_mut(fid).unwrap();
    let b0 = f.create_block();
    let b1 = f.create_block();
    let b2 = f.create_block();
    let lpad = f.create_block();
    let p0 = f.params[0];

    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(b0);
    let c1 = b.const_int(TypeId::I64, 10);
    let (_, r1) = b.invoke(step_fn, &[p0], TypeId::I64, b1, lpad, None, None);
    let r1 = r1.unwrap();

    b.switch_to_block(b1);
    let c2 = b.const_int(TypeId::I64, 20);
    let (_, r2) = b.invoke(step_fn, &[r1], TypeId::I64, b2, lpad, None, None);
    let r2 = r2.unwrap();

    b.switch_to_block(b2);
    b.ret(&[r2]);

    // Shared landing pad with Phi across both invoke edges + using (exn, sel).
    b.switch_to_block(lpad);
    let (_, state_phi) = b.phi(TypeId::I64, &[(b0, c1), (b1, c2)]);
    let (_, lp) = b.landingpad(
        TypeId::pair(TypeId::PTR, TypeId::I32).unwrap(),
        pers,
        true,
        vec![EhClause::CatchAll],
    );
    let exn = b.extract_result(lp, 0);
    let sel = b.extract_result(lp, 1);
    let exn_i = b.cast(Opcode::PtrToInt, exn, TypeId::I64);
    let sel_i = b.cast(Opcode::ZExt, sel, TypeId::I64);
    let t = b.add(state_phi, exn_i);
    let out = b.add(t, sel_i);
    b.ret(&[out]);

    let (compiled, obj_bytes) = compile_and_link_obj(&m, &[], true, false);
    match &compiled.functions[0].unwind {
        wz_obj::UnwindRecord::MachoCompact {
            lsda: Some(lsda),
            personality: Some(_),
            ..
        } => {
            let invoke_sites: Vec<_> = lsda
                .call_sites
                .iter()
                .filter(|cs| cs.landing_pad != 0)
                .collect();
            assert_eq!(invoke_sites.len(), 2, "expected 2 invoke call sites");
            assert_eq!(invoke_sites[0].length, 4);
            assert_eq!(invoke_sites[1].length, 4);
            assert_ne!(
                invoke_sites[0].landing_pad, invoke_sites[1].landing_pad,
                "each split unwind edge has its own landing-pad entry offset"
            );
            // Gap entries must contiguously cover `[0..code_len)`.
            let mut cursor = 0u32;
            for cs in &lsda.call_sites {
                assert_eq!(cs.start, cursor, "LSDA call_sites must be contiguous");
                cursor += cs.length;
            }
            assert_eq!(
                cursor as usize,
                compiled.functions[0].bytes.len(),
                "LSDA call_sites must cover full function code range"
            );
        }
        other => panic!("expected MachoCompact with LSDA, got {other:?}"),
    }
    object::File::parse(&*obj_bytes).expect("valid Mach-O with shared landing pad");
}

#[test]
fn darwin_tlv_preserves_x9_via_tlv_clobbers() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let cc = target.default_c_call_conv();
    let mut m = Module::new(target);
    let tls_var = m.add_data_object("my_darwin_tls", 8, DataSection::Tls, vec![0; 8]);

    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc);
    let fid = m.define_function("tlv_preserves_x9", sig, None);
    let f = m.defined_func_mut(fid).unwrap();
    let entry = f.create_block();
    let p0 = f.params[0];

    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(entry);

    // Pin a live value directly into x9 before the TLV access.
    let v_in_x9 = b
        .inline_asm(
            AsmData {
                template: "mov {0}, {1}".to_owned(),
                operands: vec![
                    AsmOperandKind::Out {
                        constraint: "x9".to_owned(),
                        ty: TypeId::I64,
                    },
                    AsmOperandKind::In {
                        constraint: "reg".to_owned(),
                        value: p0,
                    },
                ],
                clobbers: Vec::new(),
                options: AsmOptions::default(),
            },
            TypeId::I64,
        )
        .unwrap();

    // Access Darwin TLV (clobbers only {x0, x8}, NOT x9!).
    let tls_ptr = b.addr_of_data(tls_var);
    let tls_val = b.load(tls_ptr, TypeId::I64, 8);

    // Consume v_in_x9 still pinned in x9 after the TLV access.
    let sum = b
        .inline_asm(
            AsmData {
                template: "add {0}, {1}, {2}".to_owned(),
                operands: vec![
                    AsmOperandKind::Out {
                        constraint: "reg".to_owned(),
                        ty: TypeId::I64,
                    },
                    AsmOperandKind::In {
                        constraint: "x9".to_owned(),
                        value: v_in_x9,
                    },
                    AsmOperandKind::In {
                        constraint: "reg".to_owned(),
                        value: tls_val,
                    },
                ],
                clobbers: Vec::new(),
                options: AsmOptions::default(),
            },
            TypeId::I64,
        )
        .unwrap();
    b.ret(&[sum]);

    let (compiled, obj_bytes) = compile_and_link_obj(&m, &[false], true, false);
    let cf = &compiled.functions[0];
    assert!(
        cf.relocs
            .iter()
            .any(|r| r.kind == wz_obj::RelocKind::Arm64TlvpLoadPage21),
        "expected Arm64TlvpLoadPage21"
    );
    assert!(
        cf.relocs
            .iter()
            .any(|r| r.kind == wz_obj::RelocKind::Arm64TlvpLoadPageOff12),
        "expected Arm64TlvpLoadPageOff12"
    );
    // Verify x9 is NOT spilled across the TLV call (no str x9, [sp, ...] emitted!).
    let insns = words(&cf.bytes);
    let str_x9_sp = insns.iter().any(|&w| (w & 0xFFC0_03FF) == 0xF900_03E9);
    assert!(
        !str_x9_sp,
        "x9 should be preserved directly across Darwin TLV without spilling"
    );
    object::File::parse(&*obj_bytes).expect("valid Mach-O with TLV");
}

// ---------------------------------------------------------------------------
// 2. Linux ELF64: Itanium EH, TLS LE & IE relocs, DWARF .debug_line, musl
// ---------------------------------------------------------------------------

#[test]
fn linux_elf64_itanium_eh_and_debug_line() {
    for triple in ["aarch64-unknown-linux-gnu", "aarch64-unknown-linux-musl"] {
        let m = build_eh_module(triple);
        let (compiled, obj_bytes) = compile_and_link_obj(&m, &[false], true, true);
        assert!(
            !compiled.functions[0].inst_offsets.is_empty(),
            "expected debug inst_offsets on {triple}"
        );
        let file = object::File::parse(&*obj_bytes).expect("valid ELF64");
        let secs: Vec<String> = file
            .sections()
            .filter_map(|s| s.name().ok().map(ToOwned::to_owned))
            .collect();
        assert!(
            secs.iter().any(|s| s == ".eh_frame"),
            "missing .eh_frame on {triple}: {secs:?}"
        );
        assert!(
            secs.iter().any(|s| s.starts_with(".gcc_except_table")),
            "missing .gcc_except_table on {triple}: {secs:?}"
        );
        assert!(
            secs.iter().any(|s| s == ".debug_line"),
            "missing .debug_line on {triple}: {secs:?}"
        );
    }
}

#[test]
fn linux_elf64_tls_le_and_ie_exact_relocations() {
    let target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
    let cc = target.default_c_call_conv();

    // Case A: Local-Exec (!pic && !is_extern)
    {
        let mut m = Module::new(target);
        let tls_local = m.add_data_object("local_tls_var", 8, DataSection::Tls, vec![0; 8]);
        let sig = Signature::new(vec![], vec![TypeId::I64], cc);
        let fid = m.define_function("read_tls_le", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let entry = f.create_block();
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(entry);
        let ptr = b.addr_of_data(tls_local);
        let val = b.load(ptr, TypeId::I64, 8);
        b.ret(&[val]);

        let (compiled, obj_bytes) = compile_and_link_obj(&m, &[false], false, false);
        let relocs = &compiled.functions[0].relocs;
        assert!(
            relocs
                .iter()
                .any(|r| r.kind == wz_obj::RelocKind::Arm64TlsLeHi12),
            "expected Arm64TlsLeHi12, got {relocs:?}"
        );
        assert!(
            relocs
                .iter()
                .any(|r| r.kind == wz_obj::RelocKind::Arm64TlsLeLo12),
            "expected Arm64TlsLeLo12, got {relocs:?}"
        );

        let file = object::File::parse(&*obj_bytes).expect("valid ELF64");
        let text = file.section_by_name(".text").expect(".text section");
        let rtypes: Vec<u32> = text
            .relocations()
            .filter_map(|(_, r)| match r.flags() {
                RelocationFlags::Elf { r_type } => Some(r_type),
                _ => None,
            })
            .collect();
        assert!(
            rtypes.contains(&object::elf::R_AARCH64_TLSLE_ADD_TPREL_HI12),
            "expected R_AARCH64_TLSLE_ADD_TPREL_HI12 in {rtypes:?}"
        );
        assert!(
            rtypes.contains(&object::elf::R_AARCH64_TLSLE_ADD_TPREL_LO12_NC),
            "expected R_AARCH64_TLSLE_ADD_TPREL_LO12_NC in {rtypes:?}"
        );
    }

    // Case B: Initial-Exec (!pic && is_extern)
    {
        let mut m = Module::new(target);
        let tls_ext = m.add_data_object("extern_tls_var", 8, DataSection::Tls, vec![0; 8]);
        let sig = Signature::new(vec![], vec![TypeId::I64], cc);
        let fid = m.define_function("read_tls_ie", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let entry = f.create_block();
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(entry);
        let ptr = b.addr_of_data(tls_ext);
        let val = b.load(ptr, TypeId::I64, 8);
        b.ret(&[val]);

        let (compiled, obj_bytes) = compile_and_link_obj(&m, &[true], false, false);
        let relocs = &compiled.functions[0].relocs;
        assert!(
            relocs
                .iter()
                .any(|r| r.kind == wz_obj::RelocKind::Arm64TlsIePage21),
            "expected Arm64TlsIePage21, got {relocs:?}"
        );
        assert!(
            relocs
                .iter()
                .any(|r| r.kind == wz_obj::RelocKind::Arm64TlsIePageOff12),
            "expected Arm64TlsIePageOff12, got {relocs:?}"
        );

        let file = object::File::parse(&*obj_bytes).expect("valid ELF64");
        let text = file.section_by_name(".text").expect(".text section");
        let rtypes: Vec<u32> = text
            .relocations()
            .filter_map(|(_, r)| match r.flags() {
                RelocationFlags::Elf { r_type } => Some(r_type),
                _ => None,
            })
            .collect();
        assert!(
            rtypes.contains(&object::elf::R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21),
            "expected R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21 in {rtypes:?}"
        );
        assert!(
            rtypes.contains(&object::elf::R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC),
            "expected R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC in {rtypes:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. Windows ARM64 COFF: multi-block + large frame (`__chkstk`) + .pdata/.xdata + CodeView
// ---------------------------------------------------------------------------

#[test]
fn windows_arm64_coff_multiblock_large_frame_chkstk_pdata_xdata_and_codeview() {
    let target = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
    let cc = target.default_c_call_conv();
    let mut m = Module::new(target);

    let g_data = m.add_data_object("win_global", 8, DataSection::Data, vec![1, 2, 3, 4, 5, 6, 7, 8]);

    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc);
    let fid = m.define_function("win_large_frame", sig, None);
    let f = m.defined_func_mut(fid).unwrap();
    // 8192-byte stack buffer triggers `__chkstk` probe (`total >= 4096`).
    let big_slot = f.create_slot(StackSlot::new(8192, 16));
    let b0 = f.create_block();
    let b_pos = f.create_block();
    let b_neg = f.create_block();
    let x = f.params[0];

    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(b0);
    let zero = b.const_int(TypeId::I64, 0);
    let slot_ptr = b.addr_of_slot(big_slot);
    b.store(slot_ptr, x, 8);
    let cond = b.icmp(ICmpPred::Sgt, x, zero);
    b.branch(cond, b_pos, b_neg);

    b.switch_to_block(b_pos);
    let g_ptr = b.addr_of_data(g_data);
    let g_val = b.load(g_ptr, TypeId::I64, 8);
    let loaded = b.load(slot_ptr, TypeId::I64, 8);
    let res = b.add(loaded, g_val);
    b.ret(&[res]);

    b.switch_to_block(b_neg);
    b.ret(&[zero]);

    let (compiled, obj_bytes) = compile_and_link_obj(&m, &[false], true, true);
    assert!(
        compiled.helper_externs.iter().any(|h| h.name == "__chkstk"),
        "expected __chkstk helper on Windows ARM64, got {:?}",
        compiled.helper_externs
    );
    let expected_sub_sp_x15 = encode(&A64Inst::AddSubExtended {
        op: wz_arm64::enc::AddSubOp::Sub,
        size: Size::X,
        rd: Gpr::SP,
        rn: Gpr::SP,
        rm: Gpr::new(15),
        extend: wz_arm64::enc::Extend::Uxtx,
        amount: 4,
    });
    let insns = words(&compiled.functions[0].bytes);
    assert!(
        insns.contains(&expected_sub_sp_x15),
        "expected Windows ARM64 `sub sp, sp, x15, lsl #4` ({expected_sub_sp_x15:#010x}) in prologue"
    );

    let file = object::File::parse(&*obj_bytes).expect("valid COFF ARM64 object");
    assert_eq!(file.architecture(), object::Architecture::Aarch64);
    let secs: Vec<String> = file
        .sections()
        .filter_map(|s| s.name().ok().map(ToOwned::to_owned))
        .collect();
    assert!(secs.iter().any(|s| s == ".pdata"), "missing .pdata: {secs:?}");
    assert!(secs.iter().any(|s| s == ".xdata"), "missing .xdata: {secs:?}");
    assert!(
        secs.iter().any(|s| s == ".debug$S"),
        "missing CodeView .debug$S: {secs:?}"
    );
}

// ---------------------------------------------------------------------------
// 4. Atomics: LSE vs LL/SC (8/16/32/64-bit RMW + CAS + 128-bit casp vs ldaxp/stlxp + clrex)
// ---------------------------------------------------------------------------

fn compile_single_fn_words(m: &Module) -> Vec<u32> {
    verify_module(m).expect("IR must verify");
    let func_syms = [wz_arm64::enc::SymRef(0)];
    let ctx = ModuleCtx {
        func_syms: &func_syms,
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
    let compiled = compile_module(m, &ctx).expect("compile must succeed");
    words(&compiled.functions[0].bytes)
}

#[test]
fn atomics_lse_vs_llsc_scalar_rmw_cas_and_orderings() {
    let target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
    let cc = CallingConv::Aapcs64;

    // 1. AtomicRmw (8/16/32/64-bit) with LSE enabled vs disabled
    for (ty, expected_size_bits, align) in [
        (TypeId::I8, 0u32, 1u32),
        (TypeId::I16, 1u32, 2u32),
        (TypeId::I32, 2u32, 4u32),
        (TypeId::I64, 3u32, 8u32),
    ] {
        for (lse, order) in [
            (true, AtomicOrder::Relaxed),
            (true, AtomicOrder::Acquire),
            (true, AtomicOrder::Release),
            (true, AtomicOrder::AcqRel),
            (true, AtomicOrder::SeqCst),
            (false, AtomicOrder::Relaxed),
            (false, AtomicOrder::Acquire),
            (false, AtomicOrder::Release),
            (false, AtomicOrder::SeqCst),
        ] {
            let feats = Arm64Features {
                lse,
                ..Arm64Features::baseline()
            };
            let mut m = Module::new(target);
            let sig = Signature::new(vec![TypeId::PTR, ty], vec![ty], cc);
            let fid = m.define_function(
                "rmw_add",
                sig,
                Some(FunctionMeta::new(CpuFeatures::AArch64(feats))),
            );
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let (p, v) = (f.params[0], f.params[1]);
            let mut b = FunctionBuilder::new(f);
            b.switch_to_block(bb);
            let old = b.atomic_rmw(AtomicRmwOp::Add, p, v, align, order);
            b.ret(&[old]);

            let insns = compile_single_fn_words(&m);
            let expect_acq = matches!(
                order,
                AtomicOrder::Acquire | AtomicOrder::AcqRel | AtomicOrder::SeqCst
            );
            let expect_rel = matches!(
                order,
                AtomicOrder::Release | AtomicOrder::AcqRel | AtomicOrder::SeqCst
            );

            if lse {
                // LSE `ldadd{,a,l,al}{b,h}`: bits[31:30]=size, [29:24]=111000,
                // [23]=A, [22]=R, [21]=1, [15:12]=0000
                let has_ldadd = insns.iter().any(|&w| {
                    (w >> 30) == expected_size_bits
                        && ((w >> 24) & 0x3F) == 0b111_000
                        && ((w >> 23) & 1) == u32::from(expect_acq)
                        && ((w >> 22) & 1) == u32::from(expect_rel)
                        && ((w >> 21) & 1) == 1
                        && ((w >> 12) & 0xF) == 0b0000
                });
                assert!(
                    has_ldadd,
                    "expected LSE ldadd (size={expected_size_bits}, order={order:?}) in {insns:08x?}"
                );
            } else {
                // LL/SC: `ld{a}xr` (o2=0, L=1, o1=0, o0=acq) + `st{l}xr` (o2=0, L=0, o1=0, o0=rel)
                let has_ldxr = insns.iter().any(|&w| {
                    (w >> 30) == expected_size_bits
                        && ((w >> 21) & 0x1FF) == 0b0_0100_0010
                        && ((w >> 15) & 1) == u32::from(expect_acq)
                });
                let has_stxr = insns.iter().any(|&w| {
                    (w >> 30) == expected_size_bits
                        && ((w >> 21) & 0x1FF) == 0b0_0100_0000
                        && ((w >> 15) & 1) == u32::from(expect_rel)
                });
                assert!(
                    has_ldxr && has_stxr,
                    "expected LL/SC ld{{a}}xr+st{{l}}xr (size={expected_size_bits}, order={order:?}) in {insns:08x?}"
                );
            }
        }
    }

    // 2. AtomicLoad / AtomicStore Relaxed vs Acquire/Release + Fence Acquire vs SeqCst
    {
        let mut m = Module::new(target);
        let sig = Signature::new(vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], cc);
        let fid = m.define_function("atomic_ld_st_fence", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let (p, v) = (f.params[0], f.params[1]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let r1 = b.atomic_load(p, TypeId::I64, 8, AtomicOrder::Relaxed);
        b.fence(AtomicOrder::Acquire, false);
        let r2 = b.atomic_load(p, TypeId::I64, 8, AtomicOrder::Acquire);
        b.atomic_store(p, v, 8, AtomicOrder::Relaxed);
        b.fence(AtomicOrder::SeqCst, false);
        b.atomic_store(p, r2, 8, AtomicOrder::Release);
        let out = b.add(r1, r2);
        b.ret(&[out]);

        let insns = compile_single_fn_words(&m);
        let dmb_ishld = encode(&A64Inst::dmb(BarrierOpt::IshLd));
        let dmb_ish = encode(&A64Inst::dmb(BarrierOpt::Ish));
        assert!(insns.contains(&dmb_ishld), "expected `dmb ishld` for Acquire fence");
        assert!(insns.contains(&dmb_ish), "expected `dmb ish` for SeqCst fence");
        let has_ldar = insns.iter().any(|&w| (w & 0xFFFF_FC00) == 0xC8DF_FC00);
        let has_stlr = insns.iter().any(|&w| (w & 0xFFFF_FC00) == 0xC89F_FC00);
        assert!(has_ldar, "expected ldar for Acquire load");
        assert!(has_stlr, "expected stlr for Release store");
    }

    // 3. 64-bit AtomicCmpXchg: LSE `casal` vs LL/SC `ldaxr` + `stlxr` + `clrex`
    for lse in [true, false] {
        let feats = Arm64Features {
            lse,
            ..Arm64Features::baseline()
        };
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            cc,
        );
        let fid = m.define_function(
            "cas64",
            sig,
            Some(FunctionMeta::new(CpuFeatures::AArch64(feats))),
        );
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let (p, exp, des) = (f.params[0], f.params[1], f.params[2]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let pair = b.atomic_cmpxchg(
            p,
            exp,
            des,
            8,
            AtomicOrder::AcqRel,
            AtomicOrder::Acquire,
            false,
        );
        let old = b.extract_result(pair, 0);
        let ok = b.extract_result(pair, 1);
        let ok64 = b.cast(Opcode::ZExt, ok, TypeId::I64);
        let out = b.add(old, ok64);
        b.ret(&[out]);

        let insns = compile_single_fn_words(&m);
        let clrex = encode(&A64Inst::Clrex);
        if lse {
            let has_casal = insns
                .iter()
                .any(|&w| ((w >> 21) & 0x7FF) == 0b110_0100_0111 && ((w >> 15) & 1) == 1);
            assert!(has_casal, "expected LSE casal in {insns:08x?}");
        } else {
            assert!(insns.contains(&clrex), "expected clrex in non-LSE cmpxchg");
        }
    }
}

#[test]
fn atomics_128bit_cmpxchg_lse_casp_vs_llsc_ldaxp_stlxp_clrex() {
    let target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
    let cc = CallingConv::Aapcs64;

    for lse in [true, false] {
        let feats = Arm64Features {
            lse,
            ..Arm64Features::baseline()
        };
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::I128, TypeId::I128],
            vec![TypeId::I1],
            cc,
        );
        let fid = m.define_function(
            "cas128",
            sig,
            Some(FunctionMeta::new(CpuFeatures::AArch64(feats))),
        );
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let (p, exp, des) = (f.params[0], f.params[1], f.params[2]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let res = b.atomic_cmpxchg(
            p,
            exp,
            des,
            16,
            AtomicOrder::SeqCst,
            AtomicOrder::Acquire,
            false,
        );
        let ok = b.extract_result(res, 1);
        b.ret(&[ok]);

        let insns = compile_single_fn_words(&m);
        if lse {
            let expected_caspal = encode(&A64Inst::Casp {
                size: Size::X,
                acquire: true,
                release: true,
                rs: Gpr::new(0),
                rt: Gpr::new(2),
                rn: Gpr::new(4),
            });
            assert!(
                insns.contains(&expected_caspal),
                "expected LSE `caspal x0, x1, x2, x3, [x4]` ({expected_caspal:#010x}) in {insns:08x?}"
            );
        } else {
            let has_ldaxp = insns
                .iter()
                .any(|&w| ((w >> 21) & 0x7FF) == 0b110_0100_0011 && ((w >> 15) & 1) == 1);
            let has_stlxp = insns
                .iter()
                .any(|&w| ((w >> 21) & 0x7FF) == 0b110_0100_0001 && ((w >> 15) & 1) == 1);
            let clrex = encode(&A64Inst::Clrex);
            assert!(has_ldaxp, "expected ldaxp in 128-bit LL/SC cmpxchg");
            assert!(has_stlxp, "expected stlxp in 128-bit LL/SC cmpxchg");
            assert!(insns.contains(&clrex), "expected clrex in 128-bit LL/SC cmpxchg");
        }
    }
}

// ---------------------------------------------------------------------------
// 5. AArch64 InlineAsm
// ---------------------------------------------------------------------------

#[test]
fn inline_asm_barriers_mrs_alu_black_box_and_inout_aliasing() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let cc = CallingConv::AppleAapcs64;

    // A. black_box (empty template), nop, yield, dmb ish, mrs cntvct_el0, add/eor/mov
    {
        let mut m = Module::new(target);
        let sig = Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], cc);
        let fid = m.define_function("asm_smoke", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let (a, c) = (f.params[0], f.params[1]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);

        // black_box: empty template
        let bb_val = b
            .inline_asm(
                AsmData {
                    template: String::new(),
                    operands: vec![AsmOperandKind::InOut {
                        constraint: "reg".to_owned(),
                        in_value: a,
                        out_ty: TypeId::I64,
                    }],
                    clobbers: Vec::new(),
                    options: AsmOptions::default(),
                },
                TypeId::I64,
            )
            .unwrap();

        let out = b
            .inline_asm(
                AsmData {
                    template: "\
                        // barrier & hints\n\
                        nop; yield; dmb ish\n\
                        mrs {0}, cntvct_el0\n\
                        add {0:x}, {0:x}, {1:x}\n\
                        eor {0}, {0}, ${2}\n\
                        mov {0}, {0}"
                        .to_owned(),
                    operands: vec![
                        AsmOperandKind::Out {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I64,
                        },
                        AsmOperandKind::In {
                            constraint: "reg".to_owned(),
                            value: bb_val,
                        },
                        AsmOperandKind::In {
                            constraint: "reg".to_owned(),
                            value: c,
                        },
                    ],
                    clobbers: vec!["cc".to_owned(), "memory".to_owned()],
                    options: AsmOptions::default(),
                },
                TypeId::I64,
            )
            .unwrap();
        b.ret(&[out]);

        let insns = compile_single_fn_words(&m);
        assert!(insns.contains(&encode(&A64Inst::Nop)), "expected nop");
        assert!(
            insns.contains(&encode(&A64Inst::Hint { imm: 1 })),
            "expected yield"
        );
        assert!(
            insns.contains(&encode(&A64Inst::dmb(BarrierOpt::Ish))),
            "expected dmb ish"
        );
        let mrs_base = encode(&A64Inst::Mrs {
            rt: Gpr::new(0),
            reg: SysReg::CntvctEl0,
        }) & !0x1f;
        assert!(
            insns.iter().any(|&w| (w & !0x1f) == mrs_base),
            "expected mrs xN, cntvct_el0"
        );
    }

    // B. InOut + In on the SAME SSA value MUST receive distinct physical registers!
    {
        let mut m = Module::new(target);
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc);
        let fid = m.define_function("asm_inout_same_ssa", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let x = f.params[0];
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);

        let res = b
            .inline_asm(
                AsmData {
                    template: "add {0}, {0}, {1}".to_owned(),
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
                    options: AsmOptions::default(),
                },
                TypeId::I64,
            )
            .unwrap();
        b.ret(&[res]);

        let insns = compile_single_fn_words(&m);
        let add_word = insns
            .iter()
            .copied()
            .find(|&w| (w & 0xFFE0_FC00) == 0x8B00_0000)
            .expect("expected 64-bit `add xd, xn, xm`");
        let rd = add_word & 0x1f;
        let rn = (add_word >> 5) & 0x1f;
        let rm = (add_word >> 16) & 0x1f;
        assert_eq!(rd, rn, "InOut operand {{0}} must match rd==rn");
        assert_ne!(
            rn, rm,
            "InOut {{0}} and In {{1}} on the same SSA value must use distinct physical registers"
        );
    }

    // C. Fail-closed on unsupported mnemonic
    {
        let mut m = Module::new(target);
        let sig = Signature::new(vec![], vec![], cc);
        let fid = m.define_function("asm_bad_mnemonic", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        b.inline_asm(
            AsmData {
                template: "bogus_unsupported_mnemonic".to_owned(),
                operands: Vec::new(),
                clobbers: Vec::new(),
                options: AsmOptions::default(),
            },
            TypeId::VOID,
        );
        b.ret(&[]);

        let func_syms = [wz_arm64::enc::SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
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
        let err = compile_module(&m, &ctx).expect_err("unsupported mnemonic must fail closed");
        assert!(
            err.message.contains("unsupported"),
            "unexpected error diagnostic: {err}"
        );
    }
}

#[test]
fn non_lse_rmw_all_ops_verify_regalloc() {
    let target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
    let cc = CallingConv::Aapcs64;
    let ops = [
        AtomicRmwOp::Xchg,
        AtomicRmwOp::Add,
        AtomicRmwOp::Sub,
        AtomicRmwOp::And,
        AtomicRmwOp::Nand,
        AtomicRmwOp::Or,
        AtomicRmwOp::Xor,
        AtomicRmwOp::Max,
        AtomicRmwOp::Min,
        AtomicRmwOp::UMax,
        AtomicRmwOp::UMin,
    ];
    for op in ops {
        for (ty, align) in [
            (TypeId::I8, 1u32),
            (TypeId::I16, 2u32),
            (TypeId::I32, 4u32),
            (TypeId::I64, 8u32),
        ] {
            let mut m = Module::new(target);
            let sig = Signature::new(vec![TypeId::PTR, ty], vec![ty], cc);
            let fid = m.define_function(
                format!("llsc_{op:?}_{ty}"),
                sig,
                Some(FunctionMeta::new(CpuFeatures::AArch64(Arm64Features::baseline()))),
            );
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let (p, v) = (f.params[0], f.params[1]);
            let mut b = FunctionBuilder::new(f);
            b.switch_to_block(bb);
            let old = b.atomic_rmw(op, p, v, align, AtomicOrder::AcqRel);
            b.ret(&[old]);

            let insns = compile_single_fn_words(&m);
            assert!(
                insns.len() >= 4,
                "expected LL/SC loop for {op:?} {ty}, got {} words",
                insns.len()
            );
        }
    }
}

#[test]
fn mem_size_and_target_format_sanity() {
    assert_eq!(MemSize::B.bytes(), 1);
    assert_eq!(MemSize::H.bytes(), 2);
    assert_eq!(MemSize::W.bytes(), 4);
    assert_eq!(MemSize::X.bytes(), 8);
    assert_eq!(
        TargetSpec::parse("aarch64-pc-windows-msvc")
            .unwrap()
            .object_format(),
        ObjectFormat::Coff
    );
}

// ---------------------------------------------------------------------------
// 6. Audit Part A regression tests (BUG 1..=10)
// ---------------------------------------------------------------------------

#[test]
fn llsc_atomics_and_inline_ops_identical_vreg_operands_do_not_panic() {
    let target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
    let cc = CallingConv::Aapcs64;
    let mut m = Module::new(target);

    // 1. Non-LSE scalar cmpxchg(p, x, x) where expected == desired (same VReg).
    {
        let sig = Signature::new(vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], cc);
        let fid = m.define_function(
            "llsc_cas64_same_vreg",
            sig,
            Some(FunctionMeta::new(CpuFeatures::AArch64(Arm64Features::baseline()))),
        );
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let (p, x) = (f.params[0], f.params[1]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let pair = b.atomic_cmpxchg(p, x, x, 8, AtomicOrder::AcqRel, AtomicOrder::Acquire, false);
        let old = b.extract_result(pair, 0);
        b.ret(&[old]);
    }

    // 2. Non-LSE 128-bit cmpxchg(p, z, z) where expected == desired AND exp_lo == exp_hi.
    {
        let sig = Signature::new(vec![TypeId::PTR, TypeId::I64], vec![TypeId::I128], cc);
        let fid = m.define_function(
            "llsc_cas128_same_vreg_and_halves",
            sig,
            Some(FunctionMeta::new(CpuFeatures::AArch64(Arm64Features::baseline()))),
        );
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let (p, v) = (f.params[0], f.params[1]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let lo = b.cast(Opcode::ZExt, v, TypeId::I128);
        let sh = b.const_int(TypeId::I128, 64);
        let hi = b.binop(Opcode::Shl, InstFlags::NONE, lo, sh);
        let z = b.binop(Opcode::Or, InstFlags::NONE, hi, lo);
        let pair = b.atomic_cmpxchg(p, z, z, 16, AtomicOrder::SeqCst, AtomicOrder::Acquire, false);
        let old = b.extract_result(pair, 0);
        b.ret(&[old]);
    }

    // 3. Non-LSE atomic_rmw(Add, p, ptr_to_int(p)) where ptr and val alias the same VReg.
    {
        let sig = Signature::new(vec![TypeId::PTR], vec![TypeId::I64], cc);
        let fid = m.define_function(
            "llsc_rmw_ptr_alias",
            sig,
            Some(FunctionMeta::new(CpuFeatures::AArch64(Arm64Features::baseline()))),
        );
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let p = f.params[0];
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let p_int = b.cast(Opcode::PtrToInt, p, TypeId::I64);
        let old = b.atomic_rmw(AtomicRmwOp::Add, p, p_int, 8, AtomicOrder::SeqCst);
        b.ret(&[old]);
    }

    // 4. InlineCopy(p, p, 16) and InlineFill(p, trunc(ptr_to_int(p)), 16) with aliased VRegs.
    {
        let sig = Signature::new(vec![TypeId::PTR], vec![], cc);
        let fid = m.define_function(
            "inline_copy_fill_same_vreg",
            sig,
            Some(FunctionMeta::new(CpuFeatures::AArch64(Arm64Features::baseline()))),
        );
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let p = f.params[0];
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let len = b.const_int(TypeId::I64, 16);
        b.memcpy(p, p, len, 8, false);
        let p_int = b.cast(Opcode::PtrToInt, p, TypeId::I64);
        let byte = b.cast(Opcode::Trunc, p_int, TypeId::I8);
        b.memset(p, byte, len, 8, false);
        b.ret(&[]);
    }

    let (compiled, obj_bytes) = compile_and_link_obj(&m, &[], true, false);
    assert_eq!(compiled.functions.len(), 4);
    for cf in &compiled.functions {
        assert!(!cf.bytes.is_empty());
    }
    object::File::parse(&*obj_bytes).expect("valid ELF with aliased LL/SC and inline ops");
}

#[test]
fn itanium_lsda_emits_zero_landing_pad_gaps_for_ordinary_calls() {
    for (triple, cc) in [
        ("aarch64-apple-darwin", CallingConv::AppleAapcs64),
        ("aarch64-unknown-linux-gnu", CallingConv::Aapcs64),
    ] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut m = Module::new(target);
        let pers = m.declare_extern_func(
            "rust_eh_personality",
            Signature::new(vec![], vec![TypeId::I32], cc),
        );
        let may_throw = m.declare_extern_func(
            "may_throw_fn",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc),
        );
        let plain_call = m.declare_extern_func(
            "plain_unwinding_call",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc),
        );

        let mut meta = FunctionMeta::new(CpuFeatures::AArch64(Arm64Features::baseline()));
        meta.calling_conv = cc;
        meta.personality = Some(pers);
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc);
        let fid = m.define_function("mixed_call_and_invoke", sig, Some(meta));
        let f = m.defined_func_mut(fid).unwrap();
        let entry = f.create_block();
        let normal = f.create_block();
        let unwind = f.create_block();
        let p0 = f.params[0];

        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(entry);
        // Ordinary call BEFORE invoke: must sit in a `landing_pad == 0` gap entry.
        let pre = b.call(plain_call, &[p0], TypeId::I64, None, None).unwrap();
        let inv = b
            .invoke(may_throw, &[pre], TypeId::I64, normal, unwind, None, None)
            .1
            .unwrap();

        b.switch_to_block(normal);
        // Ordinary call AFTER invoke: must also sit in a `landing_pad == 0` gap entry.
        let post = b.call(plain_call, &[inv], TypeId::I64, None, None).unwrap();
        b.ret(&[post]);

        b.switch_to_block(unwind);
        let lp_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
        let (_, lp) = b.landingpad(lp_ty, pers, true, vec![EhClause::CatchAll]);
        let exn = b.extract_result(lp, 0);
        b.resume(exn);

        let (compiled, obj_bytes) = compile_and_link_obj(&m, &[], true, false);
        let lsda = match &compiled.functions[0].unwind {
            wz_obj::UnwindRecord::MachoCompact { lsda: Some(l), .. }
            | wz_obj::UnwindRecord::DwarfCfi { lsda: Some(l), .. } => l,
            other => panic!("expected LSDA on {triple}, got {other:?}"),
        };

        let gap_sites: Vec<_> = lsda.call_sites.iter().filter(|cs| cs.landing_pad == 0).collect();
        let invoke_sites: Vec<_> = lsda.call_sites.iter().filter(|cs| cs.landing_pad != 0).collect();
        assert_eq!(invoke_sites.len(), 1, "expected 1 invoke site on {triple}");
        assert!(
            gap_sites.len() >= 2,
            "expected leading and trailing landing_pad=0 gap entries on {triple}, got {:?}",
            lsda.call_sites
        );
        for g in &gap_sites {
            assert_eq!(g.action, 0, "gap call-site entry must have action == 0");
            assert!(g.length > 0, "gap call-site entry must be non-empty");
        }
        let mut cursor = 0u32;
        for cs in &lsda.call_sites {
            assert_eq!(cs.start, cursor, "call_sites must partition [0..code_end) contiguously");
            cursor += cs.length;
        }
        assert_eq!(
            cursor as usize,
            compiled.functions[0].bytes.len(),
            "LSDA call_sites must cover entire function on {triple}"
        );
        object::File::parse(&*obj_bytes).expect("valid object with gap-covered LSDA");
    }
}

#[test]
fn windows_arm64_realign_with_csr_emits_add_fp_in_xdata_and_valid_coff() {
    let target = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
    let cc = target.default_c_call_conv();
    let mut m = Module::new(target);

    let ext = m.declare_extern_func(
        "win_realign_helper",
        Signature::new(vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], cc),
    );

    for (name, slot_size) in [("realign_csr_small", 32u32), ("realign_csr_probe", 4096u32)] {
        let sig = Signature::new(
            vec![TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            cc,
        );
        let fid = m.define_function(
            name,
            sig,
            Some(FunctionMeta::new(CpuFeatures::AArch64(Arm64Features::baseline()))),
        );
        let f = m.defined_func_mut(fid).unwrap();
        let slot = f.create_slot(StackSlot::new(slot_size, 32));
        let bb = f.create_block();
        let (a, b_p, c) = (f.params[0], f.params[1], f.params[2]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let ptr = b.addr_of_slot(slot);
        b.store(ptr, a, 8);
        // Keep `a`, `b_p`, `c` live across a call so callee-saved GPRs are pushed (`csr_size > 0`).
        let r = b.call(ext, &[ptr, a], TypeId::I64, None, None).unwrap();
        let s1 = b.add(r, b_p);
        let s2 = b.add(s1, c);
        let s3 = b.add(s2, a);
        b.ret(&[s3]);
    }

    let (compiled, obj_bytes) = compile_and_link_obj(&m, &[], true, false);
    assert_eq!(compiled.functions.len(), 2);

    for cf in &compiled.functions {
        let wz_obj::UnwindRecord::WinArm64Unwind {
            packed_or_xdata:
                wz_obj::WinArm64UnwindData::Extended {
                    unwind_codes,
                    epilog_scopes,
                    ..
                },
            ..
        } = &cf.unwind
        else {
            panic!("expected extended WinArm64Unwind, got {:?}", cf.unwind);
        };
        assert!(!epilog_scopes.is_empty(), "expected epilog scope");
        // Prologue unwind codes end at the first `0xE4` (END).
        let prolog_end_idx = unwind_codes
            .iter()
            .position(|&b| b == 0xE4)
            .expect("prologue END opcode");
        let prolog_codes = &unwind_codes[..prolog_end_idx];
        assert!(
            prolog_codes.contains(&0xE2),
            "expected ADD_FP (0xE2) in Windows ARM64 realign+CSR prologue unwind codes: {prolog_codes:#x?}"
        );
        assert!(
            !prolog_codes.contains(&0xE1),
            "must use ADD_FP (0xE2), not SET_FP (0xE1), when realign > 0 && csr_size > 0: {prolog_codes:#x?}"
        );
        // Prologue machine code must contain `add x29, sp, #csr_size` (`0x9100_03FD | (csr << 10)`).
        let ws = words(&cf.bytes);
        assert!(
            ws.iter().any(|&w| (w & 0xFFC0_03FF) == 0x9100_03FD && ((w >> 10) & 0xfff) > 0),
            "expected `add x29, sp, #csr_size` in prologue words: {ws:#x?}"
        );
    }

    let parsed = object::File::parse(&*obj_bytes).expect("valid Windows ARM64 COFF with realign+CSR");
    assert!(parsed.section_by_name(".pdata").is_some());
    assert!(parsed.section_by_name(".xdata").is_some());
}

#[test]
fn windows_arm64_variadic_fp_and_vec_emit_coff() {
    let target = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
    let cc = target.default_c_call_conv();

    // Windows ARM64 variadic calls marshal FP/vector arguments in GPRs `x0..x7` / 8B stack slots.
    for extra_ty in [TypeId::F64, TypeId::F32, TypeId::V128_I32] {
        let mut m = Module::new(target);
        let mut vsig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc);
        vsig.variadic = true;
        let vfn = m.declare_extern_func("win_varargs", vsig);

        let sig = Signature::new(vec![TypeId::I64, extra_ty], vec![TypeId::I64], cc);
        let fid = m.define_function("caller_var_fp", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let (p0, p1) = (f.params[0], f.params[1]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let r = b.call(vfn, &[p0, p1], TypeId::I64, Some(1), None).unwrap();
        b.ret(&[r]);

        verify_module(&m).expect("IR must verify");
        let (compiled, obj_bytes) = compile_and_link_obj(&m, &[], true, false);
        assert!(!compiled.functions[0].bytes.is_empty());
        object::File::parse(&*obj_bytes)
            .unwrap_or_else(|e| panic!("valid COFF for Windows variadic {extra_ty}: {e}"));
    }

    // Variadic call with integer-only arguments must still compile cleanly on Windows ARM64.
    {
        let mut m = Module::new(target);
        let mut vsig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc);
        vsig.variadic = true;
        let vfn = m.declare_extern_func("win_varargs_int", vsig);

        let sig = Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], cc);
        let fid = m.define_function("caller_var_int", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let (p0, p1) = (f.params[0], f.params[1]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let r = b.call(vfn, &[p0, p1], TypeId::I64, Some(1), None).unwrap();
        b.ret(&[r]);

        let (_, obj_bytes) = compile_and_link_obj(&m, &[], true, false);
        object::File::parse(&*obj_bytes).expect("valid COFF for integer variadic call");
    }
}

#[test]
fn inline_asm_audit_fixes_bounds_sp_zr_vec_regclass_multi_out_and_discarded_inout() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let cc = CallingConv::AppleAapcs64;

    let compile_asm = |params: Vec<TypeId>,
                       ret_ty: Option<TypeId>,
                       build: &dyn Fn(&mut FunctionBuilder<'_>, &[wz_ir::ValueId]) -> AsmData|
     -> Result<CompiledModule, wz_arm64::CodegenError> {
        let mut m = Module::new(target);
        let rets = ret_ty.map_or_else(Vec::new, |t| vec![t]);
        let sig = Signature::new(params, rets, cc);
        let fid = m.define_function("asm_case", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let ps = f.params.clone();
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let data = build(&mut b, &ps);
        let out_ty = ret_ty.unwrap_or(TypeId::VOID);
        let res = b.inline_asm(data, out_ty);
        if ret_ty.is_some() {
            b.ret(&[res.expect("non-void inline asm result")]);
        } else {
            b.ret(&[]);
        }
        verify_module(&m).expect("test IR must verify");
        let func_syms = [wz_arm64::enc::SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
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
        compile_module(&m, &ctx)
    };

    // BUG 5: i128 immediate overflow & 32-bit `mov` overflow fail closed (no silent truncation).
    assert!(
        compile_asm(vec![TypeId::I64], Some(TypeId::I64), &|_, ps| AsmData {
            template: "add {0:x}, {1:x}, {2}".to_owned(),
            operands: vec![
                AsmOperandKind::Out { constraint: "reg".to_owned(), ty: TypeId::I64 },
                AsmOperandKind::In { constraint: "reg".to_owned(), value: ps[0] },
                AsmOperandKind::Const((1i128 << 64) + 1),
            ],
            clobbers: Vec::new(),
            options: AsmOptions::default(),
        })
        .is_err(),
        "i128 immediate > u64::MAX must fail closed"
    );
    assert!(
        compile_asm(vec![], Some(TypeId::I32), &|_, _| AsmData {
            template: "mov {0:w}, #0x100000000".to_owned(),
            operands: vec![AsmOperandKind::Out { constraint: "reg".to_owned(), ty: TypeId::I32 }],
            clobbers: Vec::new(),
            options: AsmOptions::default(),
        })
        .is_err(),
        "32-bit mov immediate > u32::MAX must fail closed"
    );

    // BUG 6: Illegal SP/ZR register-31 slots fail closed.
    for bad_tpl in [
        "add xzr, {0:x}, #1",
        "ldr {0:x}, [xzr]",
        "ldr sp, [{0:x}]",
        "mov sp, #42",
        "mov xzr, sp",
        "add sp, {0:x}, {0:x}",
    ] {
        assert!(
            compile_asm(vec![TypeId::I64], Some(TypeId::I64), &|_, ps| AsmData {
                template: bad_tpl.to_owned(),
                operands: vec![AsmOperandKind::InOut {
                    constraint: "reg".to_owned(),
                    in_value: ps[0],
                    out_ty: TypeId::I64,
                }],
                clobbers: Vec::new(),
                options: AsmOptions::default(),
            })
            .is_err(),
            "illegal SP/ZR template `{bad_tpl}` must fail closed"
        );
    }

    // BUG 7: Check the actual lane indices and vector width against LLVM MC.
    // A full-width copy would silently change the semantics of either shorter move.
    for (template, expected) in [
        ("mov v0.s[1], v1.s[2]", 0x6e0c_4420),
        ("mov v0.8b, v1.8b", 0x0ea1_1c20),
        ("mov v0.16b, v1.16b", 0x4ea1_1c20),
    ] {
        let compiled = compile_asm(vec![], None, &|_, _| AsmData {
            template: template.to_owned(),
            operands: Vec::new(),
            clobbers: Vec::new(),
            options: AsmOptions::default(),
        })
        .unwrap_or_else(|err| panic!("failed to compile `{template}`: {err}"));
        let insns = words(&compiled.functions[0].bytes);
        assert!(insns.contains(&expected), "wrong encoding for `{template}`: {insns:#x?}");
    }

    // Reject mismatched widths, out-of-range lanes and invalid register spellings.
    for bad_vec_tpl in [
        "mov v0.s[4], v1.s[2]",
        "mov v0.s[1], v1.s[4]",
        "mov v0.s[1], v1.h[2]",
        "mov v0.8b, v1.16b",
        "mov d0, d1",
        "ldr v0.16b, [{0:x}]",
        "ldr v0, [{0:x}]",
    ] {
        assert!(
            compile_asm(vec![TypeId::PTR], None, &|_, ps| AsmData {
                template: bad_vec_tpl.to_owned(),
                operands: vec![AsmOperandKind::In {
                    constraint: "reg".to_owned(),
                    value: ps[0],
                }],
                clobbers: Vec::new(),
                options: AsmOptions::default(),
            })
            .is_err(),
            "invalid vector template `{bad_vec_tpl}` must fail closed"
        );
    }
    // Valid `.16b` vector `mov` compiles cleanly.
    compile_asm(vec![TypeId::V128_I8], Some(TypeId::V128_I8), &|_, ps| AsmData {
        template: "mov {0:v}.16b, {1:v}.16b".to_owned(),
        operands: vec![
            AsmOperandKind::Out { constraint: "vreg".to_owned(), ty: TypeId::V128_I8 },
            AsmOperandKind::In { constraint: "vreg".to_owned(), value: ps[0] },
        ],
        clobbers: Vec::new(),
        options: AsmOptions::default(),
    })
    .expect("valid `mov {0:v}.16b, {1:v}.16b` must succeed");

    // BUG 8: Scalar floats (`f32`/`f64`) convert via `fmov` into `reg`, while
    // 128-bit SIMD vectors and multi-part `i128` inputs still fail closed in `reg`.
    compile_asm(vec![TypeId::F64], None, &|_, ps| AsmData {
        template: "nop".to_owned(),
        operands: vec![AsmOperandKind::In {
            constraint: "reg".to_owned(),
            value: ps[0],
        }],
        clobbers: Vec::new(),
        options: AsmOptions::default(),
    })
    .expect("`In {{ reg, f64 }}` should convert via fmov");
    compile_asm(vec![TypeId::F64], Some(TypeId::I64), &|_, ps| AsmData {
        template: "nop".to_owned(),
        operands: vec![AsmOperandKind::InOut {
            constraint: "reg".to_owned(),
            in_value: ps[0],
            out_ty: TypeId::I64,
        }],
        clobbers: Vec::new(),
        options: AsmOptions::default(),
    })
    .expect("`InOut {{ reg, f64 -> i64 }}` should convert via fmov");
    assert!(
        compile_asm(vec![TypeId::V128_I64], None, &|_, ps| AsmData {
            template: "nop".to_owned(),
            operands: vec![AsmOperandKind::In {
                constraint: "reg".to_owned(),
                value: ps[0],
            }],
            clobbers: Vec::new(),
            options: AsmOptions::default(),
        })
        .is_err(),
        "`In {{ reg, v128 }}` must fail closed"
    );
    assert!(
        compile_asm(vec![TypeId::I128], None, &|_, ps| AsmData {
            template: "nop".to_owned(),
            operands: vec![AsmOperandKind::In {
                constraint: "reg".to_owned(),
                value: ps[0],
            }],
            clobbers: Vec::new(),
            options: AsmOptions::default(),
        })
        .is_err(),
        "`In {{ reg, i128 }}` must fail closed"
    );

    // LIKELY 9: Multi-output narrow integer `InlineAsm` zero-extends EVERY narrow output (`i8` & `i16`).
    {
        let mut m = Module::new(target);
        let pair_ty = TypeId::pair(TypeId::I8, TypeId::I16).expect("pair(i8, i16)");
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc);
        let fid = m.define_function("asm_multi_out_zext", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let p0 = f.params[0];
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let pair = b
            .inline_asm(
                AsmData {
                    template: "mov {0:x}, {2:x}; mov {1:x}, {2:x}".to_owned(),
                    operands: vec![
                        AsmOperandKind::Out { constraint: "reg".to_owned(), ty: TypeId::I8 },
                        AsmOperandKind::Out { constraint: "reg".to_owned(), ty: TypeId::I16 },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: p0 },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions::default(),
                },
                pair_ty,
            )
            .expect("pair result");
        let a8 = b.extract_result(pair, 0);
        let b16 = b.extract_result(pair, 1);
        let a64 = b.cast(Opcode::ZExt, a8, TypeId::I64);
        let b64 = b.cast(Opcode::ZExt, b16, TypeId::I64);
        let sum = b.add(a64, b64);
        b.ret(&[sum]);

        let ws = compile_single_fn_words(&m);
        // `and wD, wN, #0xff`: 0x1200_1C00 (mask 0xFFFF_FC00)
        // `and wD, wN, #0xffff`: 0x1200_3C00 (mask 0xFFFF_FC00)
        assert!(
            ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x1200_1C00),
            "expected `and w, #0xff` zext for i8 multi-output: {ws:#x?}"
        );
        assert!(
            ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x1200_3C00),
            "expected `and w, #0xffff` zext for i16 multi-output: {ws:#x?}"
        );
    }

    // SMALL 10: Discarded `InOut` (`i32` => `VOID`) derives default GPR width (`Size::W`) from `in_value`.
    {
        let mut m = Module::new(target);
        let sig = Signature::new(vec![TypeId::I32], vec![], cc);
        let fid = m.define_function("asm_discarded_inout", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let p0 = f.params[0];
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let _ = b.inline_asm(
            AsmData {
                template: "add {0}, {0}, #1".to_owned(),
                operands: vec![AsmOperandKind::InOut {
                    constraint: "reg".to_owned(),
                    in_value: p0,
                    out_ty: TypeId::VOID,
                }],
                clobbers: Vec::new(),
                options: AsmOptions::default(),
            },
            TypeId::VOID,
        );
        b.ret(&[]);
        let func_syms = [wz_arm64::enc::SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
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
            .expect("discarded InOut (i32 => VOID) must compile cleanly");
        let ws = words(&compiled.functions[0].bytes);
        // 32-bit `add wD, wN, #1`: sf=0, op=0, s=0, 100010, sh=0, imm12=1 -> 0x1100_0400 (mask 0xFFFF_FC00)
        assert!(
            ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x1100_0400),
            "expected 32-bit `add wN, wN, #1` for discarded i32 InOut: {ws:#x?}"
        );
    }
}
