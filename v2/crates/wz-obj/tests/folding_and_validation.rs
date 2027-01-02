//! Verification tests for bit-for-bit determinism, safe ICF (`fold_identical`),
//! read-only data folding (`fold_rodata`), and fail-closed pre-emission validation.

use object::{File, Object, ObjectSection, ObjectSymbol};
use wz_obj::{
    CfiOp, DataObject, DebugFormat, DebugInfo, DebugLocation, DebugTypeId, DebugVariable,
    DefinedFunction, DwarfVersion, LineEntry, Linkage, MsvcSehFuncInfo, ObjSymbolId, ObjectError,
    ObjectModule, ObjectOptions, RelocKind, Relocation, SectionKind, SymbolAlias, SymbolDecl,
    SymbolKind, UnwindRecord, Visibility, Win64UnwindCode, write_object,
};
use wz_target::TargetSpec;

fn make_sym(id: u32, name: &str, linkage: Linkage, kind: SymbolKind) -> SymbolDecl {
    SymbolDecl {
        id: ObjSymbolId(id),
        name: name.to_owned(),
        linkage,
        visibility: Visibility::Default,
        kind,
        weak_import: false,
        verbatim_name: false,
    }
}

fn empty_fn(id: u32, name: &str, linkage: Linkage, bytes: Vec<u8>, addr_sig: bool) -> DefinedFunction {
    DefinedFunction {
        symbol: make_sym(id, name, linkage, SymbolKind::Function),
        bytes,
        align: 16,
        relocs: Vec::new(),
        unwind: None,
        cold: false,
        address_significant: addr_sig,
        comdat: None,
        section_override: None,
        line_entries: Vec::new(),
        local_vars: Vec::new(),
    }
}

fn ro_data(id: u32, name: &str, linkage: Linkage, section: SectionKind, bytes: Vec<u8>, addr_sig: bool) -> DataObject {
    DataObject {
        symbol: make_sym(id, name, linkage, SymbolKind::Data),
        section,
        bytes,
        zero_fill_len: 0,
        align: 8,
        relocs: Vec::new(),
        address_significant: addr_sig,
        comdat: None,
        section_override: None,
    }
}

#[test]
fn determinism_identical_blake3_across_runs_and_input_orderings() {
    let triples = [
        "aarch64-apple-darwin",
        "x86_64-apple-darwin",
        "aarch64-unknown-linux-gnu",
        "x86_64-unknown-linux-gnu",
        "x86_64-pc-windows-msvc",
        "aarch64-pc-windows-msvc",
    ];

    for triple in triples {
        let target = TargetSpec::parse(triple).unwrap();
        let build_module = |reverse_inputs: bool| -> ObjectModule {
            let mut m = ObjectModule::new(target);
            let mut funcs = vec![
                empty_fn(1, "zeta_fn", Linkage::Global, vec![0x01; 8], true),
                empty_fn(2, "alpha_fn", Linkage::Global, vec![0x02; 8], false),
                empty_fn(3, "beta_fn", Linkage::Local, vec![0x03; 8], false),
            ];
            let mut data = vec![
                ro_data(10, "const_z", Linkage::Local, SectionKind::Rodata, vec![9; 8], false),
                ro_data(11, "const_a", Linkage::Global, SectionKind::Rodata, vec![8; 8], true),
            ];
            let mut externs = vec![
                make_sym(20, "ext_z", Linkage::External, SymbolKind::Function),
                make_sym(21, "ext_a", Linkage::External, SymbolKind::Function),
            ];
            if reverse_inputs {
                funcs.reverse();
                data.reverse();
                externs.reverse();
            }
            m.functions = funcs;
            m.data = data;
            m.extern_symbols = externs;
            m
        };

        let opts = ObjectOptions {
            unwind_info: true,
            fold_identical: true,
            fold_rodata: true,
            cold_section_split: true,
            emit_addrsig: true,
            debug_format: DebugFormat::Auto,
            ..ObjectOptions::default()
        };

        let bytes_a = write_object(&target, &build_module(false), &opts).unwrap();
        let bytes_b = write_object(&target, &build_module(false), &opts).unwrap();
        let bytes_rev = write_object(&target, &build_module(true), &opts).unwrap();

        let hash_a = blake3::hash(&bytes_a);
        let hash_b = blake3::hash(&bytes_b);
        let hash_rev = blake3::hash(&bytes_rev);

        assert_eq!(hash_a, hash_b, "non-deterministic output on {triple}");
        assert_eq!(
            hash_a, hash_rev,
            "input permutation changed output on {triple}"
        );
    }
}

#[test]
fn safe_icf_folds_non_addr_sig_and_preserves_addr_sig_identity() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let body = vec![0x48, 0x89, 0xf8, 0xc3, 0x90, 0x90, 0x90, 0x90]; // 8 bytes

    let mut module = ObjectModule::new(target);
    // Two address-significant functions with identical bytes: MUST remain distinct!
    module
        .functions
        .push(empty_fn(1, "sig_a", Linkage::Global, body.clone(), true));
    module
        .functions
        .push(empty_fn(2, "sig_b", Linkage::Global, body.clone(), true));

    // One non-address-significant global identical to sig_a: folds as alias at sig_a's offset!
    module
        .functions
        .push(empty_fn(3, "non_sig_glob", Linkage::Global, body.clone(), false));

    // One non-address-significant local identical to sig_a: dropped and relocs rewritten to sig_a!
    module
        .functions
        .push(empty_fn(4, "non_sig_loc", Linkage::Local, body.clone(), false));

    // Caller calling `non_sig_loc` via CallRel32 to verify relocation rewriting.
    let mut caller = empty_fn(5, "caller", Linkage::Global, vec![0xe8, 0, 0, 0, 0, 0xc3], false);
    caller.relocs.push(Relocation {
        offset: 1,
        symbol: ObjSymbolId(4),
        kind: RelocKind::CallRel32,
        addend: 0,
    });
    module.functions.push(caller);

    // Function with identical bytes but DIFFERENT unwind record: MUST NOT fold!
    let mut diff_unwind = empty_fn(6, "diff_unwind", Linkage::Global, body, false);
    diff_unwind.unwind = Some(UnwindRecord::DwarfCfi {
        cfi_ops: vec![CfiOp::AdvanceLoc(1), CfiOp::DefCfaOffset(24)],
        lsda: None,
        personality: None,
    });
    module.functions.push(diff_unwind);

    let opts = ObjectOptions {
        unwind_info: true,
        fold_identical: true,
        fold_rodata: false,
        cold_section_split: false,
        emit_addrsig: true,
        debug_format: DebugFormat::None,
        ..ObjectOptions::default()
    };

    let bytes = write_object(&target, &module, &opts).unwrap();
    let parsed = File::parse(&*bytes).unwrap();

    let sig_a = parsed.symbol_by_name("sig_a").unwrap();
    let sig_b = parsed.symbol_by_name("sig_b").unwrap();
    let non_sig_glob = parsed.symbol_by_name("non_sig_glob").unwrap();
    let diff_unwind_sym = parsed.symbol_by_name("diff_unwind").unwrap();

    // Distinct addresses preserved for the two address-significant functions!
    assert_ne!(sig_a.address(), sig_b.address());
    // Global non-address-significant duplicate folded into zero-copy alias at sig_a!
    assert_eq!(non_sig_glob.address(), sig_a.address());
    // Local non-address-significant duplicate dropped completely!
    assert!(parsed.symbol_by_name("non_sig_loc").is_none());
    // Different unwind record prevented folding!
    assert_ne!(diff_unwind_sym.address(), sig_a.address());
    assert_ne!(diff_unwind_sym.address(), sig_b.address());

    // Caller's relocation must now target `sig_a`!
    let text = parsed.section_by_name(".text").unwrap();
    let mut found_rewritten = false;
    for (_, reloc) in text.relocations() {
        if let object::RelocationTarget::Symbol(idx) = reloc.target()
            && parsed.symbol_by_index(idx).unwrap().name().unwrap() == "sig_a"
        {
            found_rewritten = true;
        }
    }
    assert!(found_rewritten, "relocation to folded local function was not rewritten to sig_a");
}

#[test]
fn arm64_macho_icf_keeps_called_leaves_separate_from_exports() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let opts = ObjectOptions {
        fold_identical: true,
        ..ObjectOptions::default()
    };
    for (alias, sig) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut m = ObjectModule::new(target);
        let body = vec![0, 4, 0, 0x91, 0xc0, 3, 0x5f, 0xd6]; // add x0, x0, #1; ret
        let linkage = if alias { Linkage::Local } else { Linkage::Global };
        m.functions = vec![
            empty_fn(1, "export", linkage, body.clone(), sig),
            empty_fn(2, "leaf", Linkage::Local, body.clone(), sig),
            empty_fn(3, "other", Linkage::Local, body, false),
        ];
        if alias {
            m.function_aliases.push(SymbolAlias {
                symbol: make_sym(4, "public", Linkage::Global, SymbolKind::Function),
                target: ObjSymbolId(1),
                offset: 0,
                alt_entry: false,
            });
        }
        let mut caller = empty_fn(5, "caller", Linkage::Global, [0, 0, 0, 0x94].repeat(3), false);
        for id in 1..=3 {
            caller.relocs.push(Relocation {
                offset: (id - 1) * 4,
                symbol: ObjSymbolId(id),
                kind: RelocKind::Arm64Call26,
                addend: 0,
            });
        }
        m.functions.push(caller);

        let bytes = write_object(&target, &m, &opts).unwrap();
        let file = File::parse(&*bytes).unwrap();
        let export = file.symbol_by_name(if alias { "_public" } else { "_export" }).unwrap();
        let leaf = file.symbol_by_name("_leaf").unwrap();
        assert_ne!(export.address(), leaf.address());
        assert!(file.symbol_by_name("_other").is_none());
        let text = file.section_by_name("__text").unwrap();
        assert_eq!(text.relocations().count(), 3, "unexpected branch thunk");
        let local = object::RelocationTarget::Symbol(leaf.index());
        assert_eq!(text.relocations().filter(|(_, r)| r.target() == local).count(), 2);
    }
}

#[test]
fn fold_rodata_deduplicates_constants_and_cascades_into_icf() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut module = ObjectModule::new(target);

    // Two identical non-address-significant local constants in Literal8.
    let val = 0xdead_beef_cafe_babeu64.to_le_bytes().to_vec();
    module.data.push(ro_data(
        10,
        "lit_a",
        Linkage::Local,
        SectionKind::Literal8,
        val.clone(),
        false,
    ));
    module.data.push(ro_data(
        11,
        "lit_b",
        Linkage::Local,
        SectionKind::Literal8,
        val.clone(),
        false,
    ));

    // Two address-significant constants in Rodata with identical bytes: MUST stay distinct!
    module.data.push(ro_data(
        12,
        "ro_sig_1",
        Linkage::Global,
        SectionKind::Rodata,
        val.clone(),
        true,
    ));
    module.data.push(ro_data(
        13,
        "ro_sig_2",
        Linkage::Global,
        SectionKind::Rodata,
        val,
        true,
    ));

    // Two identical non-address-significant functions referencing `lit_a` and `lit_b`.
    // After `fold_rodata` folds `lit_b -> lit_a`, both functions become identical and fold!
    let code = vec![0x09, 0x00, 0x00, 0x90, 0x29, 0x01, 0x40, 0xf9, 0xc0, 0x03, 0x5f, 0xd6];
    let mut fn_a = empty_fn(1, "load_a", Linkage::Global, code.clone(), false);
    fn_a.relocs = vec![
        Relocation {
            offset: 0,
            symbol: ObjSymbolId(10),
            kind: RelocKind::Arm64Page21,
            addend: 0,
        },
        Relocation {
            offset: 4,
            symbol: ObjSymbolId(10),
            kind: RelocKind::Arm64PageOff12LdSt8,
            addend: 0,
        },
    ];
    let mut fn_b = empty_fn(2, "load_b", Linkage::Global, code, false);
    fn_b.relocs = vec![
        Relocation {
            offset: 0,
            symbol: ObjSymbolId(11),
            kind: RelocKind::Arm64Page21,
            addend: 0,
        },
        Relocation {
            offset: 4,
            symbol: ObjSymbolId(11),
            kind: RelocKind::Arm64PageOff12LdSt8,
            addend: 0,
        },
    ];
    module.functions.push(fn_a);
    module.functions.push(fn_b);

    let opts = ObjectOptions {
        unwind_info: false,
        fold_identical: true,
        fold_rodata: true,
        cold_section_split: false,
        emit_addrsig: false,
        debug_format: DebugFormat::None,
        ..ObjectOptions::default()
    };

    let bytes = write_object(&target, &module, &opts).unwrap();
    let parsed = File::parse(&*bytes).unwrap();

    // `__literal8` must have ONLY 8 bytes (lit_b folded into lit_a)!
    let lit8 = parsed.section_by_name("__literal8").unwrap();
    assert_eq!(lit8.data().unwrap().len(), 8);
    assert!(parsed.symbol_by_name("_lit_b").is_none());

    // Address-significant rodata symbols must remain distinct!
    let r1 = parsed.symbol_by_name("_ro_sig_1").unwrap();
    let r2 = parsed.symbol_by_name("_ro_sig_2").unwrap();
    assert_ne!(r1.address(), r2.address());

    // Cascading ICF: `_load_a` and `_load_b` share the exact same address and `__text` is only 12 bytes!
    let fa = parsed.symbol_by_name("_load_a").unwrap();
    let fb = parsed.symbol_by_name("_load_b").unwrap();
    assert_eq!(fa.address(), fb.address());
    let text = parsed.section_by_name("__text").unwrap();
    assert_eq!(text.data().unwrap().len(), 12);
}

#[test]
fn fail_closed_validation_rejects_all_malformed_inputs_without_panicking() {
    let elf_arm = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
    let elf_x64 = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mac_arm = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let win_x64 = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let opts = ObjectOptions::default();

    // 1. Target mismatch.
    let m = ObjectModule::new(elf_arm);
    assert!(matches!(
        write_object(&elf_x64, &m, &opts),
        Err(ObjectError::TargetMismatch { .. })
    ));

    // 2. Empty symbol name and `\x01`-only name.
    let mut m = ObjectModule::new(elf_arm);
    m.functions.push(empty_fn(1, "", Linkage::Global, vec![0; 4], false));
    assert!(matches!(
        write_object(&elf_arm, &m, &opts),
        Err(ObjectError::EmptySymbolName { .. })
    ));

    let mut m = ObjectModule::new(mac_arm);
    m.functions
        .push(empty_fn(1, "\x01", Linkage::Global, vec![0; 4], false));
    assert!(matches!(
        write_object(&mac_arm, &m, &opts),
        Err(ObjectError::EmptySymbolName { .. })
    ));

    // 3. Duplicate ObjSymbolId and duplicate defined symbol name.
    let mut m = ObjectModule::new(elf_arm);
    m.functions.push(empty_fn(1, "a", Linkage::Global, vec![0; 4], false));
    m.functions.push(empty_fn(1, "b", Linkage::Global, vec![0; 4], false));
    assert!(matches!(
        write_object(&elf_arm, &m, &opts),
        Err(ObjectError::DuplicateSymbolId { .. })
    ));

    let mut m = ObjectModule::new(elf_arm);
    m.functions.push(empty_fn(1, "dup", Linkage::Global, vec![0; 4], false));
    m.functions.push(empty_fn(2, "dup", Linkage::Global, vec![0; 4], false));
    assert!(matches!(
        write_object(&elf_arm, &m, &opts),
        Err(ObjectError::DuplicateSymbolName { .. })
    ));

    // 4. Unresolved relocation target.
    let mut m = ObjectModule::new(elf_arm);
    let mut f = empty_fn(1, "f", Linkage::Global, vec![0; 8], false);
    f.relocs.push(Relocation {
        offset: 0,
        symbol: ObjSymbolId(999),
        kind: RelocKind::Arm64Call26,
        addend: 0,
    });
    m.functions.push(f);
    assert!(matches!(
        write_object(&elf_arm, &m, &opts),
        Err(ObjectError::UnresolvedSymbol { .. })
    ));

    // 5. Relocation offset + width overflow (`u32::MAX`) and out-of-bounds.
    let mut m = ObjectModule::new(elf_x64);
    m.extern_symbols
        .push(make_sym(2, "ext", Linkage::External, SymbolKind::Function));
    let mut f = empty_fn(1, "f", Linkage::Global, vec![0; 8], false);
    f.relocs.push(Relocation {
        offset: u32::MAX,
        symbol: ObjSymbolId(2),
        kind: RelocKind::Abs64,
        addend: 0,
    });
    m.functions.push(f);
    assert!(matches!(
        write_object(&elf_x64, &m, &opts),
        Err(ObjectError::RelocationOutOfBounds { .. })
    ));

    let mut m = ObjectModule::new(elf_x64);
    m.extern_symbols
        .push(make_sym(2, "ext", Linkage::External, SymbolKind::Function));
    let mut f = empty_fn(1, "f", Linkage::Global, vec![0; 6], false);
    f.relocs.push(Relocation {
        offset: 4,
        symbol: ObjSymbolId(2),
        kind: RelocKind::CallRel32,
        addend: 0,
    });
    m.functions.push(f);
    assert!(matches!(
        write_object(&elf_x64, &m, &opts),
        Err(ObjectError::RelocationOutOfBounds { .. })
    ));

    // 6. Misaligned ARM64 instruction relocation (`offset = 2`).
    let mut m = ObjectModule::new(elf_arm);
    m.extern_symbols
        .push(make_sym(2, "ext", Linkage::External, SymbolKind::Function));
    let mut f = empty_fn(1, "f", Linkage::Global, vec![0; 8], false);
    f.relocs.push(Relocation {
        offset: 2,
        symbol: ObjSymbolId(2),
        kind: RelocKind::Arm64Call26,
        addend: 0,
    });
    m.functions.push(f);
    assert!(matches!(
        write_object(&elf_arm, &m, &opts),
        Err(ObjectError::RelocationMisaligned { .. })
    ));

    // 7. Non-power-of-two alignments (0, 3) and COFF alignment > 8192.
    for bad_align in [0u32, 3, 6] {
        let mut m = ObjectModule::new(elf_x64);
        let mut f = empty_fn(1, "f", Linkage::Global, vec![0xc3], false);
        f.align = bad_align;
        m.functions.push(f);
        assert!(matches!(
            write_object(&elf_x64, &m, &opts),
            Err(ObjectError::InvalidAlignment { .. })
        ));
    }
    let mut m = ObjectModule::new(win_x64);
    let mut f = empty_fn(1, "f", Linkage::Global, vec![0xc3], false);
    f.align = 16384;
    m.functions.push(f);
    assert!(matches!(
        write_object(&win_x64, &m, &opts),
        Err(ObjectError::InvalidAlignment { .. })
    ));

    // 8. Invalid linkage, visibility, weak_import, BSS payload, literal width, TLS section mismatch.
    let mut m = ObjectModule::new(elf_x64);
    m.functions
        .push(empty_fn(1, "bad_ext", Linkage::External, vec![0xc3], false));
    assert!(matches!(
        write_object(&elf_x64, &m, &opts),
        Err(ObjectError::InvalidLinkage { .. })
    ));

    let mut m = ObjectModule::new(elf_x64);
    let mut f = empty_fn(1, "bad_vis", Linkage::Local, vec![0xc3], false);
    f.symbol.visibility = Visibility::Protected;
    m.functions.push(f);
    assert!(matches!(
        write_object(&elf_x64, &m, &opts),
        Err(ObjectError::InvalidVisibility { .. })
    ));

    let mut m = ObjectModule::new(elf_x64);
    let mut f = empty_fn(1, "bad_wi", Linkage::Global, vec![0xc3], false);
    f.symbol.weak_import = true;
    m.functions.push(f);
    assert!(matches!(
        write_object(&elf_x64, &m, &opts),
        Err(ObjectError::InvalidWeakImport { .. })
    ));

    let mut m = ObjectModule::new(elf_x64);
    m.data.push(DataObject {
        symbol: make_sym(1, "bad_bss", Linkage::Global, SymbolKind::Data),
        section: SectionKind::Bss,
        bytes: vec![1, 2, 3],
        zero_fill_len: 3,
        align: 4,
        relocs: Vec::new(),
        address_significant: false,
        comdat: None,
        section_override: None,
    });
    assert!(matches!(
        write_object(&elf_x64, &m, &opts),
        Err(ObjectError::InvalidBssPayload { .. })
    ));

    let mut m = ObjectModule::new(elf_x64);
    m.data.push(DataObject {
        symbol: make_sym(1, "bad_tls", Linkage::Global, SymbolKind::Tls),
        section: SectionKind::Data,
        bytes: vec![0; 8],
        zero_fill_len: 0,
        align: 8,
        relocs: Vec::new(),
        address_significant: false,
        comdat: None,
        section_override: None,
    });
    assert!(matches!(
        write_object(&elf_x64, &m, &opts),
        Err(ObjectError::InvalidSectionForSymbolKind { .. })
    ));

    let mut m = ObjectModule::new(mac_arm);
    m.data.push(ro_data(
        1,
        "bad_lit8",
        Linkage::Local,
        SectionKind::Literal8,
        vec![0; 5],
        false,
    ));
    assert!(matches!(
        write_object(&mac_arm, &m, &opts),
        Err(ObjectError::InvalidLiteralSize { .. })
    ));

    // 9. Unsupported cross-format / cross-arch relocations.
    let mut m = ObjectModule::new(elf_arm);
    m.extern_symbols
        .push(make_sym(2, "ext", Linkage::External, SymbolKind::Data));
    let mut f = empty_fn(1, "f", Linkage::Global, vec![0; 8], false);
    f.relocs.push(Relocation {
        offset: 0,
        symbol: ObjSymbolId(2),
        kind: RelocKind::CoffSecRel,
        addend: 0,
    });
    m.functions.push(f);
    assert!(matches!(
        write_object(&elf_arm, &m, &opts),
        Err(ObjectError::UnsupportedRelocation { .. })
    ));

    let mut m = ObjectModule::new(elf_arm);
    m.extern_symbols
        .push(make_sym(2, "ext", Linkage::External, SymbolKind::Tls));
    let mut f = empty_fn(1, "f", Linkage::Global, vec![0; 8], false);
    f.relocs.push(Relocation {
        offset: 0,
        symbol: ObjSymbolId(2),
        kind: RelocKind::Arm64TlvpLoadPage21,
        addend: 0,
    });
    m.functions.push(f);
    assert!(matches!(
        write_object(&elf_arm, &m, &opts),
        Err(ObjectError::UnsupportedRelocation { .. })
    ));

    // 10. Unpaired Mach-O Subtractor64 and out-of-range 24-bit ARM64 Mach-O addend.
    let mut m = ObjectModule::new(mac_arm);
    m.extern_symbols
        .push(make_sym(2, "ext", Linkage::External, SymbolKind::Data));
    let mut d = ro_data(1, "bad_sub", Linkage::Global, SectionKind::Rodata, vec![0; 8], false);
    d.relocs.push(Relocation {
        offset: 0,
        symbol: ObjSymbolId(2),
        kind: RelocKind::Subtractor64,
        addend: 0,
    });
    m.data.push(d);
    assert!(matches!(
        write_object(&mac_arm, &m, &opts),
        Err(ObjectError::InvalidRelocationPairing { .. })
    ));

    let mut m = ObjectModule::new(mac_arm);
    m.extern_symbols
        .push(make_sym(2, "ext", Linkage::External, SymbolKind::Data));
    let mut f = empty_fn(1, "bad_addend", Linkage::Global, vec![0; 8], false);
    f.relocs.push(Relocation {
        offset: 0,
        symbol: ObjSymbolId(2),
        kind: RelocKind::Arm64Page21,
        addend: 1 << 25,
    });
    m.functions.push(f);
    assert!(matches!(
        write_object(&mac_arm, &m, &opts),
        Err(ObjectError::InvalidRelocationAddend { .. })
    ));

    // 11. Invalid unwind records (wrong target format, bad Win64 AllocSmall, SEH without handler).
    let mut m = ObjectModule::new(elf_x64);
    let mut f = empty_fn(1, "bad_unw", Linkage::Global, vec![0xc3; 4], false);
    f.unwind = Some(UnwindRecord::Win64Unwind {
        begin_offset: 0, prolog_size: 4,
        frame_reg: 0,
        frame_offset: 0,
        codes: Vec::new(),
        handler: None,
        eh_handler: false,
        unwind_handler: false,
        seh_func_info: None,
        chained_parent: None,
    });
    m.functions.push(f);
    assert!(matches!(
        write_object(&elf_x64, &m, &opts),
        Err(ObjectError::InvalidUnwindRecord { .. })
    ));

    let mut m = ObjectModule::new(win_x64);
    let mut f = empty_fn(1, "bad_seh", Linkage::Global, vec![0xc3; 4], false);
    f.unwind = Some(UnwindRecord::Win64Unwind {
        begin_offset: 0, prolog_size: 4,
        frame_reg: 0,
        frame_offset: 0,
        codes: vec![Win64UnwindCode::AllocSmall {
            prolog_offset: 4,
            size: 13, // not a multiple of 8
        }],
        handler: None,
        eh_handler: false,
        unwind_handler: false,
        seh_func_info: None,
        chained_parent: None,
    });
    m.functions.push(f);
    assert!(matches!(
        write_object(&win_x64, &m, &opts),
        Err(ObjectError::InvalidUnwindRecord { .. })
    ));

    let mut m = ObjectModule::new(win_x64);
    let mut f = empty_fn(1, "seh_no_handler", Linkage::Global, vec![0xc3; 4], false);
    f.unwind = Some(UnwindRecord::Win64Unwind {
        begin_offset: 0, prolog_size: 4,
        frame_reg: 0,
        frame_offset: 0,
        codes: Vec::new(),
        handler: None,
        eh_handler: false,
        unwind_handler: false,
        seh_func_info: Some(MsvcSehFuncInfo::default()),
        chained_parent: None,
    });
    m.functions.push(f);
    assert!(matches!(
        write_object(&win_x64, &m, &opts),
        Err(ObjectError::InvalidUnwindRecord { .. })
    ));

    // 12. Invalid debug info (CodeView on ELF, unresolved DebugTypeId, OOB line offset).
    let m = ObjectModule::new(elf_x64);
    let cv_opts = ObjectOptions {
        debug_format: DebugFormat::CodeView,
        ..opts
    };
    assert!(matches!(
        write_object(&elf_x64, &m, &cv_opts),
        Err(ObjectError::InvalidDebugInfo { .. })
    ));

    let mut m = ObjectModule::new(elf_x64);
    m.debug_info = Some(DebugInfo {
        producer: "wz".into(),
        comp_dir: "/".into(),
        main_file: "a.rs".into(),
        files: Vec::new(),
        dwarf_version: DwarfVersion::V5,
        emit_codeview: false,
        types: Vec::new(),
    });
    let mut f = empty_fn(1, "bad_dbg", Linkage::Global, vec![0xc3; 4], false);
    f.line_entries.push(LineEntry {
        code_offset: 100, // exceeds len 4
        file_id: 0,
        line: 1,
        column: 0,
        is_stmt: true,
    });
    m.functions.push(f);
    assert!(matches!(
        write_object(&elf_x64, &m, &opts),
        Err(ObjectError::InvalidDebugInfo { .. })
    ));

    let mut m = ObjectModule::new(elf_x64);
    m.debug_info = Some(DebugInfo {
        producer: "wz".into(),
        comp_dir: "/".into(),
        main_file: "a.rs".into(),
        files: Vec::new(),
        dwarf_version: DwarfVersion::V5,
        emit_codeview: false,
        types: Vec::new(),
    });
    let mut f = empty_fn(1, "bad_var_ty", Linkage::Global, vec![0xc3; 4], false);
    f.local_vars.push(DebugVariable {
        name: "v".into(),
        is_param: false,
        type_id: DebugTypeId(77),
        location: DebugLocation::Register(0),
        scope_start: 0,
        scope_end: 4,
    });
    m.functions.push(f);
    assert!(matches!(
        write_object(&elf_x64, &m, &opts),
        Err(ObjectError::InvalidDebugInfo { .. })
    ));
}

#[test]
fn explicit_function_aliases_emit_zero_byte_symbols_and_follow_icf() {
    let targets = [
        ("x86_64-unknown-linux-gnu", "canon", "alias_of_dup"),
        ("aarch64-apple-darwin", "_canon", "_alias_of_dup"),
        ("x86_64-pc-windows-msvc", "canon", "alias_of_dup"),
    ];

    for (triple, canon_sym_name, alias_sym_name) in targets {
        let target = TargetSpec::parse(triple).unwrap();
        let mut module = ObjectModule::new(target);
        // `canon` and `dup` have identical bytes; `dup` is non-addr-sig and folds into `canon`.
        // `alias_of_dup` initially targets `dup` and must follow `dup -> canon` cleanly.
        module
            .functions
            .push(empty_fn(1, "canon", Linkage::Global, vec![0x90, 0x90, 0x90, 0xc3], false));
        module
            .functions
            .push(empty_fn(2, "dup", Linkage::Global, vec![0x90, 0x90, 0x90, 0xc3], false));
        module.function_aliases.push(SymbolAlias {
            symbol: make_sym(3, "alias_of_dup", Linkage::Global, SymbolKind::Function),
            target: ObjSymbolId(2),
            offset: 0,
            alt_entry: false,
        });

        let opts = ObjectOptions {
            unwind_info: false,
            fold_identical: true,
            fold_rodata: false,
            cold_section_split: false,
            emit_addrsig: false,
            debug_format: DebugFormat::None,
            ..ObjectOptions::default()
        };
        let bytes = write_object(&target, &module, &opts).unwrap();
        let parsed = File::parse(&*bytes).unwrap();
        let canon = parsed.symbol_by_name(canon_sym_name).unwrap();
        let alias = parsed.symbol_by_name(alias_sym_name).unwrap();
        assert_eq!(
            canon.address(),
            alias.address(),
            "alias must share canonical address on {triple}"
        );
    }

    // Unresolved alias target must be rejected fail-closed.
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut bad = ObjectModule::new(target);
    bad.functions
        .push(empty_fn(1, "canon", Linkage::Global, vec![0xc3; 4], false));
    bad.function_aliases.push(SymbolAlias {
        symbol: make_sym(2, "dangling", Linkage::Global, SymbolKind::Function),
        target: ObjSymbolId(99),
        offset: 0,
        alt_entry: false,
    });
    assert!(matches!(
        write_object(&target, &bad, &ObjectOptions::default()),
        Err(ObjectError::UnresolvedSymbol {
            symbol: ObjSymbolId(99),
            ..
        })
    ));
}
