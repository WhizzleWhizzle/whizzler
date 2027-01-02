//! Round-trip `object::File::parse` tests covering all 6 canonical target triples,
//! complete relocation matrices, unwind formats (`.eh_frame`, `__compact_unwind`,
//! `.pdata`/`.xdata` + MSVC `__CxxFrameHandler3` SEH), DWARF v4/v5, CodeView
//! `.debug$S`/`.debug$T`, cold section splitting, literal pools, and `.llvm_addrsig`.

use object::elf;
use object::macho;
use object::pe as coff;
use object::{
    Architecture, BinaryFormat, File, Object, ObjectSection, ObjectSymbol, RelocationFlags,
    RelocationTarget, SectionFlags, SymbolFlags, SymbolScope,
};
use wz_obj::{
    CV_SIGNATURE_C13, CfiOp, DEBUG_S_FILECHKSMS, DEBUG_S_LINES, DEBUG_S_STRINGTABLE,
    DEBUG_S_SYMBOLS, DataObject, DebugBaseEncoding, DebugFile, DebugFormat, DebugInfo,
    DebugLocation, DebugMember, DebugType, DebugTypeId, DebugVariable, DefinedFunction,
    DwarfVersion, ItaniumAction, ItaniumCallSite, ItaniumLsda, LineEntry, Linkage,
    MSVC_EH_MAGIC_NUMBER, MsvcHandlerType, MsvcIpToStateEntry, MsvcSehFuncInfo,
    MsvcTryBlockMapEntry, MsvcUnwindMapEntry, ObjSymbolId, ObjectModule, ObjectOptions, RelocKind,
    Relocation, SHT_LLVM_ADDRSIG, SectionKind, SymbolDecl, SymbolKind, UNWIND_ARM64_MODE_DWARF,
    UNWIND_ARM64_MODE_FRAME, UNWIND_X86_64_MODE_DWARF, UNWIND_X86_64_MODE_RBP_FRAME, UnwindRecord,
    Visibility, Win64UnwindCode, WinArm64EpilogScope, WinArm64UnwindData, write_object,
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

fn sample_debug_info(version: DwarfVersion, emit_codeview: bool) -> DebugInfo {
    DebugInfo {
        producer: "whizzler-v2-cleanroom".to_owned(),
        comp_dir: "/workspace/src".to_owned(),
        main_file: "lib.rs".to_owned(),
        files: vec![
            DebugFile {
                path: "lib.rs".to_owned(),
                directory: Some("/workspace/src".to_owned()),
                md5: Some([0x11; 16]),
            },
            DebugFile {
                path: "util.rs".to_owned(),
                directory: Some("/workspace/src/sub".to_owned()),
                md5: None,
            },
        ],
        dwarf_version: version,
        emit_codeview,
        types: vec![
            DebugType::Primitive {
                id: DebugTypeId(1),
                name: "u64".to_owned(),
                byte_size: 8,
                encoding: DebugBaseEncoding::Unsigned,
            },
            DebugType::Primitive {
                id: DebugTypeId(2),
                name: "i32".to_owned(),
                byte_size: 4,
                encoding: DebugBaseEncoding::Signed,
            },
            DebugType::Pointer {
                id: DebugTypeId(3),
                pointee: Some(DebugTypeId(1)),
                name: Some("*const u64".to_owned()),
            },
            DebugType::Struct {
                id: DebugTypeId(4),
                name: "Pair".to_owned(),
                byte_size: 16,
                members: vec![
                    DebugMember {
                        name: "a".to_owned(),
                        type_id: DebugTypeId(1),
                        byte_offset: 0,
                    },
                    DebugMember {
                        name: "b".to_owned(),
                        type_id: DebugTypeId(2),
                        byte_offset: 8,
                    },
                ],
            },
            DebugType::Slice {
                id: DebugTypeId(5),
                name: "&[u64]".to_owned(),
                elem: DebugTypeId(1),
            },
        ],
    }
}

fn decode_uleb128_stream(mut data: &[u8]) -> Vec<u64> {
    let mut out = Vec::new();
    while !data.is_empty() {
        let mut val: u64 = 0;
        let mut shift = 0;
        loop {
            let b = data[0];
            data = &data[1..];
            val |= u64::from(b & 0x7f) << shift;
            if (b & 0x80) == 0 {
                break;
            }
            shift += 7;
        }
        out.push(val);
    }
    out
}

#[test]
fn elf64_aarch64_full_relocs_eh_addrsig_cold_and_dwarf_v4_v5() {
    let target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();

    for version in [DwarfVersion::V4, DwarfVersion::V5] {
        let mut module = ObjectModule::new(target);
        module.debug_info = Some(sample_debug_info(version, false));

        // Externals: helper, personality, tls_ext, rtti_sym, weak_ext
        module.extern_symbols.push(make_sym(
            100,
            "ext_helper",
            Linkage::External,
            SymbolKind::Function,
        ));
        module.extern_symbols.push(make_sym(
            101,
            "rust_eh_personality",
            Linkage::External,
            SymbolKind::Function,
        ));
        module.extern_symbols.push(make_sym(
            102,
            "ext_tls",
            Linkage::External,
            SymbolKind::Tls,
        ));
        module.extern_symbols.push(make_sym(
            103,
            "ext_rtti",
            Linkage::External,
            SymbolKind::Data,
        ));
        let mut weak_ext = make_sym(104, "opt_hook", Linkage::ExternalWeak, SymbolKind::Function);
        weak_ext.weak_import = true;
        module.extern_symbols.push(weak_ext);

        // Hot function exercising the complete AArch64 ELF relocation matrix.
        let arm64_relocs = vec![
            (0, 100, RelocKind::Arm64Call26, 0),
            (4, 100, RelocKind::Arm64Branch26, 0),
            (8, 200, RelocKind::Arm64Page21, 0),
            (12, 200, RelocKind::Arm64PageOff12, 0),
            (16, 200, RelocKind::Arm64PageOff12LdSt1, 0),
            (20, 200, RelocKind::Arm64PageOff12LdSt2, 0),
            (24, 200, RelocKind::Arm64PageOff12LdSt4, 0),
            (28, 200, RelocKind::Arm64PageOff12LdSt8, 0),
            (32, 200, RelocKind::Arm64PageOff12LdSt16, 0),
            (36, 100, RelocKind::Arm64GotLoadPage21, 0),
            (40, 100, RelocKind::Arm64GotLoadPageOff12, 0),
            (44, 102, RelocKind::Arm64TlsIePage21, 0),
            (48, 102, RelocKind::Arm64TlsIePageOff12, 0),
            (52, 102, RelocKind::Arm64TlsLeHi12, 0),
            (56, 102, RelocKind::Arm64TlsLeLo12, 0),
            (60, 102, RelocKind::Arm64TlsGdPage21, 0),
            (64, 102, RelocKind::Arm64TlsGdPageOff12, 0),
            (68, 102, RelocKind::Arm64TlsGdAddLo12, 0),
            (72, 102, RelocKind::Arm64TlsGdCall, 0),
        ];

        let mut hot_sym = make_sym(1, "hot_fn", Linkage::Global, SymbolKind::Function);
        hot_sym.visibility = Visibility::Protected;

        module.functions.push(DefinedFunction {
            symbol: hot_sym,
            bytes: vec![0u8; 80],
            align: 16,
            relocs: arm64_relocs
                .into_iter()
                .map(|(offset, sym, kind, addend)| Relocation {
                    offset,
                    symbol: ObjSymbolId(sym),
                    kind,
                    addend,
                })
                .collect(),
            unwind: Some(UnwindRecord::DwarfCfi {
                cfi_ops: vec![
                    CfiOp::AdvanceLoc(4),
                    CfiOp::DefCfaOffset(16),
                    CfiOp::Offset {
                        reg: 29,
                        offset: -16,
                    },
                    CfiOp::Offset {
                        reg: 30,
                        offset: -8,
                    },
                    CfiOp::NegateRaState,
                ],
                lsda: Some(ItaniumLsda {
                    call_sites: vec![ItaniumCallSite {
                        start: 0,
                        length: 40,
                        landing_pad: 60,
                        action: 1,
                    }],
                    actions: vec![ItaniumAction {
                        type_filter: 1,
                        next_disp: 0,
                    }],
                    type_table: vec![Some(ObjSymbolId(103))],
                    filter_table: Vec::new(),
                }),
                personality: Some(ObjSymbolId(101)),
            }),
            cold: false,
            address_significant: true,
            comdat: None,
            section_override: None,
            line_entries: vec![
                LineEntry {
                    code_offset: 0,
                    file_id: 0,
                    line: 10,
                    column: 4,
                    is_stmt: true,
                },
                LineEntry {
                    code_offset: 16,
                    file_id: 1,
                    line: 25,
                    column: 8,
                    is_stmt: true,
                },
            ],
            local_vars: vec![
                DebugVariable {
                    name: "arg0".to_owned(),
                    is_param: true,
                    type_id: DebugTypeId(1),
                    location: DebugLocation::Register(0),
                    scope_start: 0,
                    scope_end: 80,
                },
                DebugVariable {
                    name: "local_pair".to_owned(),
                    is_param: false,
                    type_id: DebugTypeId(4),
                    location: DebugLocation::FrameOffset(-16),
                    scope_start: 4,
                    scope_end: 76,
                },
            ],
        });

        // Cold function with non-address-significant flag.
        let mut cold_sym = make_sym(2, "panic_cold", Linkage::Global, SymbolKind::Function);
        cold_sym.visibility = Visibility::Hidden;
        module.functions.push(DefinedFunction {
            symbol: cold_sym,
            bytes: vec![0xc0, 0x03, 0x5f, 0xd6],
            align: 4,
            relocs: Vec::new(),
            unwind: Some(UnwindRecord::DwarfCfi {
                cfi_ops: Vec::new(),
                lsda: None,
                personality: None,
            }),
            cold: true,
            address_significant: false,
            comdat: None,
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });

        // Rodata with ABS64 + PREL32 relocations.
        module.data.push(DataObject {
            symbol: make_sym(200, "ro_table", Linkage::Global, SymbolKind::Data),
            section: SectionKind::Rodata,
            bytes: vec![0u8; 16],
            zero_fill_len: 0,
            align: 8,
            relocs: vec![
                Relocation {
                    offset: 0,
                    symbol: ObjSymbolId(1),
                    kind: RelocKind::Abs64,
                    addend: 8,
                },
                Relocation {
                    offset: 8,
                    symbol: ObjSymbolId(2),
                    kind: RelocKind::PcRel32,
                    addend: 0,
                },
            ],
            address_significant: true,
            comdat: None,
            section_override: None,
        });

        // TLS + BSS + Common.
        module.data.push(DataObject {
            symbol: make_sym(201, "tls_val", Linkage::Global, SymbolKind::Tls),
            section: SectionKind::TlsData,
            bytes: 42u64.to_le_bytes().to_vec(),
            zero_fill_len: 0,
            align: 8,
            relocs: Vec::new(),
            address_significant: false,
            comdat: None,
            section_override: None,
        });
        module.data.push(DataObject {
            symbol: make_sym(202, "bss_buf", Linkage::Local, SymbolKind::Data),
            section: SectionKind::Bss,
            bytes: Vec::new(),
            zero_fill_len: 64,
            align: 16,
            relocs: Vec::new(),
            address_significant: false,
            comdat: None,
            section_override: None,
        });

        let opts = ObjectOptions {
            unwind_info: true,
            fold_identical: false,
            fold_rodata: false,
            cold_section_split: true,
            emit_addrsig: true,
            debug_format: DebugFormat::Dwarf,
            ..ObjectOptions::default()
        };

        let bytes = write_object(&target, &module, &opts).expect("ELF64 AArch64 emit failed");
        let parsed = File::parse(&*bytes).expect("ELF64 AArch64 parse failed");

        assert_eq!(parsed.format(), BinaryFormat::Elf);
        assert_eq!(parsed.architecture(), Architecture::Aarch64);

        // Verify sections exist.
        let text = parsed.section_by_name(".text").expect("missing .text");
        assert!(parsed.section_by_name(".text.unlikely.panic_cold").is_some());
        assert!(parsed.section_by_name(".rodata").is_some());
        assert!(parsed.section_by_name(".tdata").is_some());
        assert!(parsed.section_by_name(".bss").is_some());
        assert!(parsed.section_by_name(".eh_frame").is_some());
        assert!(parsed.section_by_name(".gcc_except_table.hot_fn").is_some());
        assert!(parsed.section_by_name(".note.GNU-stack").is_some());
        assert!(parsed.section_by_name(".debug_info").is_some());
        assert!(parsed.section_by_name(".debug_abbrev").is_some());
        assert!(parsed.section_by_name(".debug_str").is_some());
        assert!(parsed.section_by_name(".debug_line").is_some());
        if version == DwarfVersion::V4 {
            assert!(parsed.section_by_name(".debug_ranges").is_some());
        } else {
            assert!(parsed.section_by_name(".debug_rnglists").is_some());
        }

        // Verify all 19 ARM64 ELF relocation types in `.text`.
        let r_types: Vec<u32> = text
            .relocations()
            .map(|(_, r)| match r.flags() {
                RelocationFlags::Elf { r_type } => r_type,
                other => panic!("unexpected reloc flags {other:?}"),
            })
            .collect();
        assert_eq!(
            r_types,
            vec![
                elf::R_AARCH64_CALL26,
                elf::R_AARCH64_JUMP26,
                elf::R_AARCH64_ADR_PREL_PG_HI21,
                elf::R_AARCH64_ADD_ABS_LO12_NC,
                elf::R_AARCH64_LDST8_ABS_LO12_NC,
                elf::R_AARCH64_LDST16_ABS_LO12_NC,
                elf::R_AARCH64_LDST32_ABS_LO12_NC,
                elf::R_AARCH64_LDST64_ABS_LO12_NC,
                elf::R_AARCH64_LDST128_ABS_LO12_NC,
                elf::R_AARCH64_ADR_GOT_PAGE,
                elf::R_AARCH64_LD64_GOT_LO12_NC,
                elf::R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21,
                elf::R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC,
                elf::R_AARCH64_TLSLE_ADD_TPREL_HI12,
                elf::R_AARCH64_TLSLE_ADD_TPREL_LO12_NC,
                elf::R_AARCH64_TLSDESC_ADR_PAGE21,
                elf::R_AARCH64_TLSDESC_LD64_LO12,
                elf::R_AARCH64_TLSDESC_ADD_LO12,
                elf::R_AARCH64_TLSDESC_CALL,
            ]
        );

        // Verify `.rodata` ABS64 + PREL32 relocations.
        let ro = parsed.section_by_name(".rodata").unwrap();
        let ro_relocs: Vec<(u64, u32, i64)> = ro
            .relocations()
            .map(|(off, r)| match r.flags() {
                RelocationFlags::Elf { r_type } => (off, r_type, r.addend()),
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(
            ro_relocs,
            vec![
                (0, elf::R_AARCH64_ABS64, 8),
                (8, elf::R_AARCH64_PREL32, 0),
            ]
        );

        // Verify symbol visibilities (`STV_PROTECTED`, `STV_HIDDEN`) and weak external.
        let hot = parsed.symbol_by_name("hot_fn").unwrap();
        assert!(matches!(
            hot.flags(),
            SymbolFlags::Elf { st_other, .. } if st_other == elf::STV_PROTECTED
        ));
        let cold = parsed.symbol_by_name("panic_cold").unwrap();
        assert_eq!(cold.scope(), SymbolScope::Linkage);
        let opt = parsed.symbol_by_name("opt_hook").unwrap();
        assert!(opt.is_weak() && opt.is_undefined());

        // Verify `.llvm_addrsig` type, flags, and exact symbol-table indices.
        let addrsig = parsed
            .section_by_name(".llvm_addrsig")
            .expect("missing .llvm_addrsig");
        assert!(matches!(
            addrsig.flags(),
            SectionFlags::Elf { sh_flags } if sh_flags == u64::from(elf::SHF_EXCLUDE)
        ));
        assert_eq!(addrsig.kind(), object::SectionKind::Elf(SHT_LLVM_ADDRSIG));
        let decoded_sig_indices = decode_uleb128_stream(addrsig.data().unwrap());
        assert_eq!(decoded_sig_indices.len(), 2);
        let hot_idx = hot.index().0 as u64;
        let ro_idx = parsed.symbol_by_name("ro_table").unwrap().index().0 as u64;
        assert!(decoded_sig_indices.contains(&hot_idx));
        assert!(decoded_sig_indices.contains(&ro_idx));
        assert!(!decoded_sig_indices.contains(&(cold.index().0 as u64)));

        // Verify `.debug_info` version header and `.debug_str` contains variable names.
        let dbg_info = parsed.section_by_name(".debug_info").unwrap().data().unwrap();
        let ver = u16::from_le_bytes([dbg_info[4], dbg_info[5]]);
        assert_eq!(ver, if version == DwarfVersion::V4 { 4 } else { 5 });
        let dbg_str = parsed.section_by_name(".debug_str").unwrap().data().unwrap();
        assert!(dbg_str.windows(b"local_pair".len()).any(|w| w == b"local_pair"));
        assert!(dbg_str.windows(b"arg0".len()).any(|w| w == b"arg0"));
    }
}

#[test]
fn elf64_x86_64_full_relocs_eh_and_comdat() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut module = ObjectModule::new(target);
    module.debug_info = Some(sample_debug_info(DwarfVersion::V4, false));

    module
        .extern_symbols
        .push(make_sym(10, "ext_fn", Linkage::External, SymbolKind::Function));
    module
        .extern_symbols
        .push(make_sym(11, "ext_tls", Linkage::External, SymbolKind::Tls));
    module
        .extern_symbols
        .push(make_sym(12, "ext_glob", Linkage::External, SymbolKind::Data));

    let x64_relocs = vec![
        Relocation {
            offset: 1,
            symbol: ObjSymbolId(10),
            kind: RelocKind::CallRel32,
            addend: 0,
        },
        Relocation {
            offset: 8,
            symbol: ObjSymbolId(12),
            kind: RelocKind::PcRel32,
            addend: -4,
        },
        Relocation {
            offset: 16,
            symbol: ObjSymbolId(12),
            kind: RelocKind::GotPcRel32,
            addend: 0,
        },
        Relocation {
            offset: 24,
            symbol: ObjSymbolId(12),
            kind: RelocKind::GotPcRelX32,
            addend: 0,
        },
        Relocation {
            offset: 32,
            symbol: ObjSymbolId(12),
            kind: RelocKind::GotLoadPcRel32,
            addend: 0,
        },
        Relocation {
            offset: 40,
            symbol: ObjSymbolId(11),
            kind: RelocKind::TlsLeX86,
            addend: 0,
        },
        Relocation {
            offset: 48,
            symbol: ObjSymbolId(11),
            kind: RelocKind::TlsIeX86,
            addend: 0,
        },
        Relocation {
            offset: 56,
            symbol: ObjSymbolId(11),
            kind: RelocKind::TlsGdX86,
            addend: 0,
        },
        Relocation {
            offset: 64,
            symbol: ObjSymbolId(12),
            kind: RelocKind::Abs64,
            addend: 16,
        },
        Relocation {
            offset: 72,
            symbol: ObjSymbolId(12),
            kind: RelocKind::Abs32,
            addend: 4,
        },
        Relocation {
            offset: 76,
            symbol: ObjSymbolId(12),
            kind: RelocKind::Abs32Signed,
            addend: -8,
        },
    ];

    module.functions.push(DefinedFunction {
        symbol: make_sym(1, "x64_main", Linkage::Global, SymbolKind::Function),
        bytes: vec![0x90; 84],
        align: 16,
        relocs: x64_relocs,
        unwind: Some(UnwindRecord::DwarfCfi {
            cfi_ops: vec![
                CfiOp::AdvanceLoc(1),
                CfiOp::DefCfaOffset(16),
                CfiOp::Offset {
                    reg: 6,
                    offset: -16,
                },
                CfiOp::AdvanceLoc(3),
                CfiOp::DefCfaRegister(6),
            ],
            lsda: None,
            personality: None,
        }),
        cold: false,
        address_significant: true,
        comdat: None,
        section_override: None,
        line_entries: vec![LineEntry {
            code_offset: 0,
            file_id: 0,
            line: 5,
            column: 1,
            is_stmt: true,
        }],
        local_vars: Vec::new(),
    });

    // COMDAT weak inline function.
    module.functions.push(DefinedFunction {
        symbol: make_sym(2, "inline_fn", Linkage::Weak, SymbolKind::Function),
        bytes: vec![0xc3],
        align: 16,
        relocs: Vec::new(),
        unwind: None,
        cold: false,
        address_significant: false,
        comdat: Some("inline_fn".to_owned()),
        section_override: None,
        line_entries: Vec::new(),
        local_vars: Vec::new(),
    });

    let bytes = write_object(&target, &module, &ObjectOptions::default())
        .expect("ELF64 x86-64 emit failed");
    let parsed = File::parse(&*bytes).expect("ELF64 x86-64 parse failed");

    assert_eq!(parsed.format(), BinaryFormat::Elf);
    assert_eq!(parsed.architecture(), Architecture::X86_64);

    let text = parsed.section_by_name(".text").unwrap();
    let relocs: Vec<(u32, i64)> = text
        .relocations()
        .map(|(_, r)| match r.flags() {
            RelocationFlags::Elf { r_type } => (r_type, r.addend()),
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(
        relocs,
        vec![
            (elf::R_X86_64_PLT32, -4),
            (elf::R_X86_64_PC32, -4),
            (elf::R_X86_64_GOTPCREL, -4),
            (elf::R_X86_64_GOTPCRELX, -4),
            (elf::R_X86_64_REX_GOTPCRELX, -4),
            (elf::R_X86_64_TPOFF32, 0),
            (elf::R_X86_64_GOTTPOFF, -4),
            (elf::R_X86_64_TLSGD, -4),
            (elf::R_X86_64_64, 16),
            (elf::R_X86_64_32, 4),
            (elf::R_X86_64_32S, -8),
        ]
    );
    assert!(parsed.section_by_name(".eh_frame").is_some());
    assert!(parsed.section_by_name(".text.inline_fn").is_some());
    assert!(parsed.comdats().count() == 1);
}

#[test]
fn macho64_aarch64_relocs_literals_compact_unwind_eh_fallback_and_dwarf() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut module = ObjectModule::new(target);
    module.debug_info = Some(sample_debug_info(DwarfVersion::V4, false));

    let mut ext_sym = make_sym(10, "ext_callee", Linkage::External, SymbolKind::Function);
    ext_sym.weak_import = true;
    module.extern_symbols.push(ext_sym);

    // Verbatim symbol bypassing Mach-O leading '_'.
    let mut verb_ext = make_sym(11, "objc_msgSend", Linkage::External, SymbolKind::Function);
    verb_ext.verbatim_name = true;
    module.extern_symbols.push(verb_ext);

    // `\x01` prefix suppression test.
    module.extern_symbols.push(make_sym(
        12,
        "\x01_raw_apple_sym",
        Linkage::External,
        SymbolKind::Function,
    ));

    module.extern_symbols.push(make_sym(
        13,
        "rust_eh_personality",
        Linkage::External,
        SymbolKind::Function,
    ));

    // Normal function with ARM64 Mach-O relocs + compact unwind.
    module.functions.push(DefinedFunction {
        symbol: make_sym(1, "mac_arm_fn", Linkage::Global, SymbolKind::Function),
        bytes: vec![0u8; 44],
        align: 4,
        relocs: vec![
            Relocation {
                offset: 0,
                symbol: ObjSymbolId(10),
                kind: RelocKind::Arm64Call26,
                addend: 0,
            },
            Relocation {
                offset: 4,
                symbol: ObjSymbolId(20),
                kind: RelocKind::Arm64Page21,
                addend: 8, // forces ARM64_RELOC_ADDEND!
            },
            Relocation {
                offset: 8,
                symbol: ObjSymbolId(20),
                kind: RelocKind::Arm64PageOff12LdSt8,
                addend: 8,
            },
            Relocation {
                offset: 12,
                symbol: ObjSymbolId(11),
                kind: RelocKind::Arm64GotLoadPage21,
                addend: 0,
            },
            Relocation {
                offset: 16,
                symbol: ObjSymbolId(11),
                kind: RelocKind::Arm64GotLoadPageOff12,
                addend: 0,
            },
            Relocation {
                offset: 20,
                symbol: ObjSymbolId(25),
                kind: RelocKind::Arm64TlvpLoadPage21,
                addend: 0,
            },
            Relocation {
                offset: 24,
                symbol: ObjSymbolId(25),
                kind: RelocKind::Arm64TlvpLoadPageOff12,
                addend: 0,
            },
            Relocation {
                offset: 28,
                symbol: ObjSymbolId(12),
                kind: RelocKind::Arm64PointerToGot,
                addend: 0,
            },
        ],
        unwind: Some(UnwindRecord::MachoCompact {
            encoding: UNWIND_ARM64_MODE_FRAME,
            fallback_cfi: None,
            lsda: None,
            personality: None,
        }),
        cold: false,
        address_significant: true,
        comdat: None,
        section_override: None,
        line_entries: vec![LineEntry {
            code_offset: 0,
            file_id: 0,
            line: 12,
            column: 2,
            is_stmt: true,
        }],
        local_vars: vec![DebugVariable {
            name: "x".to_owned(),
            is_param: true,
            type_id: DebugTypeId(1),
            location: DebugLocation::Register(0),
            scope_start: 0,
            scope_end: 44,
        }],
    });

    // Cold function requiring DWARF `__eh_frame` fallback + LSDA!
    module.functions.push(DefinedFunction {
        symbol: make_sym(2, "mac_cold_dwarf", Linkage::Global, SymbolKind::Function),
        bytes: vec![0xc0, 0x03, 0x5f, 0xd6, 0xc0, 0x03, 0x5f, 0xd6],
        align: 4,
        relocs: Vec::new(),
        unwind: Some(UnwindRecord::MachoCompact {
            encoding: UNWIND_ARM64_MODE_DWARF,
            fallback_cfi: Some(vec![
                CfiOp::AdvanceLoc(4),
                CfiOp::DefCfaOffset(32),
                CfiOp::Offset {
                    reg: 30,
                    offset: -8,
                },
            ]),
            lsda: Some(ItaniumLsda {
                call_sites: vec![ItaniumCallSite {
                    start: 0,
                    length: 4,
                    landing_pad: 4,
                    action: 0,
                }],
                actions: Vec::new(),
                type_table: Vec::new(),
                filter_table: Vec::new(),
            }),
            personality: Some(ObjSymbolId(13)),
        }),
        cold: true,
        address_significant: false,
        comdat: None,
        section_override: None,
        line_entries: Vec::new(),
        local_vars: Vec::new(),
    });

    // Constant pools: literal4, literal8, literal16, cstring, subtractor table, TLS.
    module.data.push(DataObject {
        symbol: make_sym(20, "lit8_c", Linkage::Local, SymbolKind::Data),
        section: SectionKind::Literal8,
        bytes: 0x0123_4567_89ab_cdefu64.to_le_bytes().to_vec(),
        zero_fill_len: 0,
        align: 8,
        relocs: Vec::new(),
        address_significant: false,
        comdat: None,
        section_override: None,
    });
    module.data.push(DataObject {
        symbol: make_sym(21, "lit4_c", Linkage::Local, SymbolKind::Data),
        section: SectionKind::Literal4,
        bytes: 1.5f32.to_le_bytes().to_vec(),
        zero_fill_len: 0,
        align: 4,
        relocs: Vec::new(),
        address_significant: false,
        comdat: None,
        section_override: None,
    });
    module.data.push(DataObject {
        symbol: make_sym(22, "lit16_c", Linkage::Local, SymbolKind::Data),
        section: SectionKind::Literal16,
        bytes: vec![0xaa; 16],
        zero_fill_len: 0,
        align: 16,
        relocs: Vec::new(),
        address_significant: false,
        comdat: None,
        section_override: None,
    });
    module.data.push(DataObject {
        symbol: make_sym(23, "cstr_hi", Linkage::Local, SymbolKind::Data),
        section: SectionKind::RodataCString,
        bytes: b"hello\0".to_vec(),
        zero_fill_len: 0,
        align: 1,
        relocs: Vec::new(),
        address_significant: false,
        comdat: None,
        section_override: None,
    });
    // Subtractor + Unsigned pair in __const.
    module.data.push(DataObject {
        symbol: make_sym(24, "diff_tbl", Linkage::Global, SymbolKind::Data),
        section: SectionKind::Rodata,
        bytes: vec![0u8; 8],
        zero_fill_len: 0,
        align: 8,
        relocs: vec![
            Relocation {
                offset: 0,
                symbol: ObjSymbolId(2),
                kind: RelocKind::Subtractor64,
                addend: 0,
            },
            Relocation {
                offset: 0,
                symbol: ObjSymbolId(1),
                kind: RelocKind::Abs64,
                addend: 0,
            },
        ],
        address_significant: false,
        comdat: None,
        section_override: None,
    });
    // Mach-O TLS variable.
    module.data.push(DataObject {
        symbol: make_sym(25, "mac_tls", Linkage::Global, SymbolKind::Tls),
        section: SectionKind::TlsData,
        bytes: 7u64.to_le_bytes().to_vec(),
        zero_fill_len: 0,
        align: 8,
        relocs: Vec::new(),
        address_significant: false,
        comdat: None,
        section_override: None,
    });

    let opts = ObjectOptions {
        unwind_info: true,
        fold_identical: false,
        fold_rodata: false,
        cold_section_split: true,
        emit_addrsig: false,
        debug_format: DebugFormat::Dwarf,
        ..ObjectOptions::default()
    };

    let bytes = write_object(&target, &module, &opts).expect("Mach-O ARM64 emit failed");
    let parsed = File::parse(&*bytes).expect("Mach-O ARM64 parse failed");

    assert_eq!(parsed.format(), BinaryFormat::MachO);
    assert_eq!(parsed.architecture(), Architecture::Aarch64);

    // Check MH_SUBSECTIONS_VIA_SYMBOLS flag in raw Mach-O header.
    let raw_flags = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
    assert_ne!(raw_flags & macho::MH_SUBSECTIONS_VIA_SYMBOLS, 0);

    // Check symbol mangling & verbatim / \x01 suppression.
    assert!(parsed.symbol_by_name("_mac_arm_fn").is_some());
    assert!(parsed.symbol_by_name("objc_msgSend").is_some());
    assert!(parsed.symbol_by_name("_raw_apple_sym").is_some());
    let ext = parsed.symbol_by_name("_ext_callee").unwrap();
    assert!(matches!(
        ext.flags(),
        SymbolFlags::MachO { n_desc } if (n_desc & macho::N_WEAK_REF) != 0
    ));

    // Check constant pools, cold text, compact unwind, eh_frame fallback, LSDA, DWARF.
    let lit4 = parsed.section_by_name("__literal4").unwrap();
    assert!(matches!(
        lit4.flags(),
        SectionFlags::MachO { flags } if flags == macho::S_4BYTE_LITERALS
    ));
    let lit8 = parsed.section_by_name("__literal8").unwrap();
    assert!(matches!(
        lit8.flags(),
        SectionFlags::MachO { flags } if flags == macho::S_8BYTE_LITERALS
    ));
    let lit16 = parsed.section_by_name("__literal16").unwrap();
    assert!(matches!(
        lit16.flags(),
        SectionFlags::MachO { flags } if flags == macho::S_16BYTE_LITERALS
    ));
    assert!(parsed.section_by_name("__cstring").is_some());
    assert!(parsed.section_by_name("__text_cold").is_some());
    assert!(parsed.section_by_name("__eh_frame").is_some());
    assert!(parsed.section_by_name("__gcc_except_tab").is_some());
    assert!(parsed.section_by_name("__debug_line").is_some());
    assert!(parsed.section_by_name("__debug_info").is_some());
    assert!(parsed.section_by_name("__debug_abbrev").is_some());
    assert!(parsed.section_by_name("__debug_str").is_some());
    assert!(parsed.section_by_name("__debug_ranges").is_some());

    // Compact unwind must contain 2 * 32 = 64 bytes and carry S_ATTR_DEBUG.
    let cu = parsed.section_by_name("__compact_unwind").unwrap();
    assert_eq!(cu.segment_name().unwrap(), Some("__LD"));
    assert_eq!(cu.data().unwrap().len(), 64);
    assert!(matches!(
        cu.flags(),
        SectionFlags::MachO { flags } if flags == macho::S_ATTR_DEBUG
    ));

    // Check SUBTRACTOR immediately precedes UNSIGNED in `__const`.
    let const_sec = parsed.section_by_name("__const").unwrap();
    let pair_types: Vec<u8> = const_sec
        .relocations()
        .map(|(_, r)| match r.flags() {
            RelocationFlags::MachO { r_type, .. } => r_type,
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(
        pair_types,
        vec![macho::ARM64_RELOC_SUBTRACTOR, macho::ARM64_RELOC_UNSIGNED]
    );

    // Verify paired ARM64_RELOC_ADDEND was parsed cleanly (addend == 8 on PAGE21 and PAGEOFF12).
    let text = parsed.section_by_name("__text").unwrap();
    let page21 = text
        .relocations()
        .find(|(off, _)| *off == 4)
        .expect("missing PAGE21 reloc");
    assert_eq!(page21.1.addend(), 8);
}

#[test]
fn macho64_x86_64_relocs_compact_unwind_and_dwarf_fallback() {
    let target = TargetSpec::parse("x86_64-apple-darwin").unwrap();
    let mut module = ObjectModule::new(target);

    module
        .extern_symbols
        .push(make_sym(10, "ext_x64", Linkage::External, SymbolKind::Function));
    module
        .extern_symbols
        .push(make_sym(11, "ext_var", Linkage::External, SymbolKind::Data));

    module.functions.push(DefinedFunction {
        symbol: make_sym(1, "mac_x64_fn", Linkage::Global, SymbolKind::Function),
        bytes: vec![0x90; 48],
        align: 16,
        relocs: vec![
            Relocation {
                offset: 0,
                symbol: ObjSymbolId(10),
                kind: RelocKind::CallRel32,
                addend: 0,
            },
            Relocation {
                offset: 8,
                symbol: ObjSymbolId(11),
                kind: RelocKind::PcRel32,
                addend: -4,
            },
            Relocation {
                offset: 16,
                symbol: ObjSymbolId(11),
                kind: RelocKind::PcRel32Off1,
                addend: 0,
            },
            Relocation {
                offset: 24,
                symbol: ObjSymbolId(11),
                kind: RelocKind::PcRel32Off2,
                addend: 0,
            },
            Relocation {
                offset: 32,
                symbol: ObjSymbolId(11),
                kind: RelocKind::PcRel32Off4,
                addend: 0,
            },
            Relocation {
                offset: 36,
                symbol: ObjSymbolId(11),
                kind: RelocKind::GotLoadPcRel32,
                addend: 0,
            },
            Relocation {
                offset: 40,
                symbol: ObjSymbolId(11),
                kind: RelocKind::GotPcRel32,
                addend: 0,
            },
            Relocation {
                offset: 44,
                symbol: ObjSymbolId(20),
                kind: RelocKind::TlsTlvX86,
                addend: 0,
            },
        ],
        unwind: Some(UnwindRecord::MachoCompact {
            encoding: UNWIND_X86_64_MODE_RBP_FRAME,
            fallback_cfi: None,
            lsda: None,
            personality: None,
        }),
        cold: false,
        address_significant: true,
        comdat: None,
        section_override: None,
        line_entries: Vec::new(),
        local_vars: Vec::new(),
    });

    // DWARF fallback function on x86-64 Mach-O.
    module.functions.push(DefinedFunction {
        symbol: make_sym(2, "mac_x64_dwarf", Linkage::Global, SymbolKind::Function),
        bytes: vec![0xc3; 8],
        align: 16,
        relocs: Vec::new(),
        unwind: Some(UnwindRecord::MachoCompact {
            encoding: UNWIND_X86_64_MODE_DWARF,
            fallback_cfi: Some(vec![CfiOp::AdvanceLoc(1), CfiOp::DefCfaOffset(16)]),
            lsda: None,
            personality: None,
        }),
        cold: false,
        address_significant: false,
        comdat: None,
        section_override: None,
        line_entries: Vec::new(),
        local_vars: Vec::new(),
    });

    module.data.push(DataObject {
        symbol: make_sym(20, "x64_tls", Linkage::Global, SymbolKind::Tls),
        section: SectionKind::TlsBss,
        bytes: Vec::new(),
        zero_fill_len: 8,
        align: 8,
        relocs: Vec::new(),
        address_significant: false,
        comdat: None,
        section_override: None,
    });

    let bytes =
        write_object(&target, &module, &ObjectOptions::default()).expect("Mach-O x64 emit failed");
    let parsed = File::parse(&*bytes).expect("Mach-O x64 parse failed");

    assert_eq!(parsed.format(), BinaryFormat::MachO);
    assert_eq!(parsed.architecture(), Architecture::X86_64);
    let cu = parsed.section_by_name("__compact_unwind").unwrap();
    assert!(matches!(
        cu.flags(),
        SectionFlags::MachO { flags } if flags == macho::S_ATTR_DEBUG
    ));
    assert!(parsed.section_by_name("__eh_frame").is_some());

    let text = parsed.section_by_name("__text").unwrap();
    let mut seen_types: Vec<u8> = text
        .relocations()
        .map(|(_, r)| match r.flags() {
            RelocationFlags::MachO { r_type, .. } => r_type,
            _ => unreachable!(),
        })
        .collect();
    seen_types.sort_unstable();
    assert_eq!(
        seen_types,
        vec![
            macho::X86_64_RELOC_SIGNED,
            macho::X86_64_RELOC_BRANCH,
            macho::X86_64_RELOC_GOT_LOAD,
            macho::X86_64_RELOC_GOT,
            macho::X86_64_RELOC_SIGNED_1,
            macho::X86_64_RELOC_SIGNED_2,
            macho::X86_64_RELOC_SIGNED_4,
            macho::X86_64_RELOC_TLV,
        ]
    );
}

#[test]
fn coff64_x86_64_relocs_pdata_xdata_cxx_frame_handler3_and_codeview() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut module = ObjectModule::new(target);
    module.debug_info = Some(sample_debug_info(DwarfVersion::V5, true));

    module.extern_symbols.push(make_sym(
        100,
        "__CxxFrameHandler3",
        Linkage::External,
        SymbolKind::Function,
    ));
    module.extern_symbols.push(make_sym(
        101,
        "ext_win_fn",
        Linkage::External,
        SymbolKind::Function,
    ));
    module.extern_symbols.push(make_sym(
        102,
        "rtti_type_desc",
        Linkage::External,
        SymbolKind::Data,
    ));

    // Main function with full Win64 UNWIND_INFO + MSVC __CxxFrameHandler3 SEH FuncInfo.
    module.functions.push(DefinedFunction {
        symbol: make_sym(1, "win_seh_fn", Linkage::Global, SymbolKind::Function),
        bytes: vec![0x90; 64],
        align: 16,
        relocs: vec![
            Relocation {
                offset: 0,
                symbol: ObjSymbolId(101),
                kind: RelocKind::CoffRel32,
                addend: 0,
            },
            Relocation {
                offset: 8,
                symbol: ObjSymbolId(101),
                kind: RelocKind::CoffRel32Off1,
                addend: 0,
            },
            Relocation {
                offset: 16,
                symbol: ObjSymbolId(101),
                kind: RelocKind::CoffRel32Off2,
                addend: 0,
            },
            Relocation {
                offset: 24,
                symbol: ObjSymbolId(101),
                kind: RelocKind::CoffRel32Off3,
                addend: 0,
            },
            Relocation {
                offset: 32,
                symbol: ObjSymbolId(101),
                kind: RelocKind::CoffRel32Off4,
                addend: 0,
            },
            Relocation {
                offset: 40,
                symbol: ObjSymbolId(101),
                kind: RelocKind::CoffRel32Off5,
                addend: 0,
            },
            Relocation {
                offset: 48,
                symbol: ObjSymbolId(102),
                kind: RelocKind::CoffAddr64,
                addend: 0,
            },
            Relocation {
                offset: 56,
                symbol: ObjSymbolId(102),
                kind: RelocKind::CoffAddr32Nb,
                addend: 0,
            },
            Relocation {
                offset: 60,
                symbol: ObjSymbolId(102),
                kind: RelocKind::CoffSecRel,
                addend: 0,
            },
        ],
        unwind: Some(UnwindRecord::Win64Unwind {
            begin_offset: 0, prolog_size: 12,
            frame_reg: 5, // RBP
            frame_offset: 0,
            codes: vec![
                Win64UnwindCode::PushNonVol {
                    prolog_offset: 2,
                    reg: 5,
                },
                Win64UnwindCode::SetFpReg { prolog_offset: 5 },
                Win64UnwindCode::AllocSmall {
                    prolog_offset: 9,
                    size: 40,
                },
            ],
            handler: Some(ObjSymbolId(100)),
            eh_handler: false,
            unwind_handler: false,
            seh_func_info: Some(MsvcSehFuncInfo {
                magic_number: MSVC_EH_MAGIC_NUMBER,
                max_state: 2,
                unwind_map: vec![
                    MsvcUnwindMapEntry {
                        to_state: -1,
                        action: Some(ObjSymbolId(2)),
                    },
                    MsvcUnwindMapEntry {
                        to_state: 0,
                        action: None,
                    },
                ],
                try_blocks: vec![MsvcTryBlockMapEntry {
                    try_low: 0,
                    try_high: 0,
                    catch_high: 1,
                    handlers: vec![MsvcHandlerType {
                        adjectives: 0,
                        type_desc: Some(ObjSymbolId(102)),
                        catch_obj_disp: 16,
                        catch_handler: ObjSymbolId(3),
                        disp_frame: 0,
                    }],
                }],
                ip_to_state: vec![
                    MsvcIpToStateEntry {
                        ip_offset: 0,
                        state: -1,
                    },
                    MsvcIpToStateEntry {
                        ip_offset: 16,
                        state: 0,
                    },
                ],
                disp_unwind_help: -2,
                eh_flags: 1,
            }),
            chained_parent: None,
        }),
        cold: false,
        address_significant: true,
        comdat: None,
        section_override: None,
        line_entries: vec![LineEntry {
            code_offset: 0,
            file_id: 0,
            line: 42,
            column: 1,
            is_stmt: true,
        }],
        local_vars: vec![
            DebugVariable {
                name: "param_a".to_owned(),
                is_param: true,
                type_id: DebugTypeId(1),
                location: DebugLocation::Register(330), // RCX
                scope_start: 0,
                scope_end: 64,
            },
            DebugVariable {
                name: "frame_var".to_owned(),
                is_param: false,
                type_id: DebugTypeId(4),
                location: DebugLocation::FrameOffset(-24),
                scope_start: 12,
                scope_end: 60,
            },
        ],
    });

    // Outlined cleanup funclet (chained to parent for coverage of UNW_FLAG_CHAININFO!).
    module.functions.push(DefinedFunction {
        symbol: make_sym(2, "cleanup_funclet", Linkage::Local, SymbolKind::Function),
        bytes: vec![0xc3; 8],
        align: 16,
        relocs: Vec::new(),
        unwind: Some(UnwindRecord::Win64Unwind {
            begin_offset: 0, prolog_size: 4,
            frame_reg: 0,
            frame_offset: 0,
            codes: vec![Win64UnwindCode::AllocSmall {
                prolog_offset: 4,
                size: 32,
            }],
            handler: None,
            eh_handler: false,
            unwind_handler: false,
            seh_func_info: None,
            chained_parent: Some(ObjSymbolId(1)),
        }),
        cold: false,
        address_significant: false,
        comdat: None,
        section_override: None,
        line_entries: Vec::new(),
        local_vars: Vec::new(),
    });

    // Outlined catch funclet in a COMDAT section.
    module.functions.push(DefinedFunction {
        symbol: make_sym(3, "catch_funclet", Linkage::Weak, SymbolKind::Function),
        bytes: vec![0xc3; 8],
        align: 16,
        relocs: Vec::new(),
        unwind: None,
        cold: false,
        address_significant: false,
        comdat: Some("catch_funclet".to_owned()),
        section_override: None,
        line_entries: Vec::new(),
        local_vars: Vec::new(),
    });

    // Data object exercising CoffSection relocation.
    module.data.push(DataObject {
        symbol: make_sym(20, "sec_idx_slot", Linkage::Global, SymbolKind::Data),
        section: SectionKind::Rodata,
        bytes: vec![0u8; 4],
        zero_fill_len: 0,
        align: 4,
        relocs: vec![Relocation {
            offset: 0,
            symbol: ObjSymbolId(1),
            kind: RelocKind::CoffSection,
            addend: 0,
        }],
        address_significant: false,
        comdat: None,
        section_override: None,
    });

    let bytes = write_object(&target, &module, &ObjectOptions::default())
        .expect("COFF x64 emit failed");
    let parsed = File::parse(&*bytes).expect("COFF x64 parse failed");

    assert_eq!(parsed.format(), BinaryFormat::Coff);
    assert_eq!(parsed.architecture(), Architecture::X86_64);

    // Check `.text` relocations.
    let text = parsed.section_by_name(".text").unwrap();
    let text_types: Vec<u16> = text
        .relocations()
        .map(|(_, r)| match r.flags() {
            RelocationFlags::Coff { typ } => typ,
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(
        text_types,
        vec![
            coff::IMAGE_REL_AMD64_REL32,
            coff::IMAGE_REL_AMD64_REL32_1,
            coff::IMAGE_REL_AMD64_REL32_2,
            coff::IMAGE_REL_AMD64_REL32_3,
            coff::IMAGE_REL_AMD64_REL32_4,
            coff::IMAGE_REL_AMD64_REL32_5,
            coff::IMAGE_REL_AMD64_ADDR64,
            coff::IMAGE_REL_AMD64_ADDR32NB,
            coff::IMAGE_REL_AMD64_SECREL,
        ]
    );

    // Check `.rdata` SECTION relocation.
    let rdata = parsed.section_by_name(".rdata").unwrap();
    let rdata_relocs: Vec<u16> = rdata
        .relocations()
        .map(|(_, r)| match r.flags() {
            RelocationFlags::Coff { typ } => typ,
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(rdata_relocs, vec![coff::IMAGE_REL_AMD64_SECTION]);

    // Check `.pdata` (2 x 12-byte RUNTIME_FUNCTION records = 24 bytes, 6 ADDR32NB relocs).
    let pdata = parsed.section_by_name(".pdata").expect("missing .pdata");
    assert_eq!(pdata.data().unwrap().len(), 24);
    assert_eq!(pdata.relocations().count(), 6);

    // Check `.xdata`: must contain FuncInfo magic `0x19930522` and a relocation to `__CxxFrameHandler3`!
    let xdata = parsed.section_by_name(".xdata").expect("missing .xdata");
    let xdata_bytes = xdata.data().unwrap();
    assert!(
        xdata_bytes
            .windows(4)
            .any(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]) == MSVC_EH_MAGIC_NUMBER),
        "missing MSVC FuncInfo magic 0x19930522 in .xdata"
    );
    let has_cxx_handler_reloc = xdata.relocations().any(|(_, r)| {
        if let RelocationTarget::Symbol(sym_idx) = r.target() {
            parsed
                .symbol_by_index(sym_idx)
                .ok()
                .and_then(|s| s.name().ok())
                == Some("__CxxFrameHandler3")
        } else {
            false
        }
    });
    assert!(has_cxx_handler_reloc, "missing __CxxFrameHandler3 reloc in .xdata");

    // Check CodeView `.debug$T` and `.debug$S`.
    let debug_t = parsed.section_by_name(".debug$T").expect("missing .debug$T");
    let dt_bytes = debug_t.data().unwrap();
    assert_eq!(
        u32::from_le_bytes([dt_bytes[0], dt_bytes[1], dt_bytes[2], dt_bytes[3]]),
        CV_SIGNATURE_C13
    );

    let debug_s = parsed.section_by_name(".debug$S").expect("missing .debug$S");
    let ds_bytes = debug_s.data().unwrap();
    assert_eq!(
        u32::from_le_bytes([ds_bytes[0], ds_bytes[1], ds_bytes[2], ds_bytes[3]]),
        CV_SIGNATURE_C13
    );

    // Walk `.debug$S` subsection headers and verify SYMBOLS, LINES, FILECHKSMS, STRINGTABLE.
    let mut pos = 4usize;
    let mut kinds = Vec::new();
    while pos + 8 <= ds_bytes.len() {
        let kind = u32::from_le_bytes(ds_bytes[pos..pos + 4].try_into().unwrap());
        let len = u32::from_le_bytes(ds_bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        kinds.push(kind);
        pos += 8 + len;
        let rem = pos & 3;
        if rem != 0 {
            pos += 4 - rem;
        }
    }
    assert_eq!(pos, ds_bytes.len());
    assert!(kinds.contains(&DEBUG_S_SYMBOLS));
    assert!(kinds.contains(&DEBUG_S_LINES));
    assert!(kinds.contains(&DEBUG_S_FILECHKSMS));
    assert!(kinds.contains(&DEBUG_S_STRINGTABLE));
    assert!(debug_s.relocations().count() >= 6);
}

#[test]
fn coff64_aarch64_relocs_pdata_xdata_seh_and_codeview() {
    let target = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
    let mut module = ObjectModule::new(target);
    module.debug_info = Some(sample_debug_info(DwarfVersion::V5, true));

    module.extern_symbols.push(make_sym(
        100,
        "__CxxFrameHandler3",
        Linkage::External,
        SymbolKind::Function,
    ));
    module.extern_symbols.push(make_sym(
        101,
        "ext_arm64_win",
        Linkage::External,
        SymbolKind::Function,
    ));

    // Function 1: Packed 8-byte ARM64 `.pdata` entry + all ARM64 COFF relocations.
    module.functions.push(DefinedFunction {
        symbol: make_sym(1, "arm64_packed", Linkage::Global, SymbolKind::Function),
        bytes: vec![0u8; 32],
        align: 4,
        relocs: vec![
            Relocation {
                offset: 0,
                symbol: ObjSymbolId(101),
                kind: RelocKind::CoffArm64Branch26,
                addend: 0,
            },
            Relocation {
                offset: 4,
                symbol: ObjSymbolId(101),
                kind: RelocKind::CoffArm64PageBaseRel21,
                addend: 0,
            },
            Relocation {
                offset: 8,
                symbol: ObjSymbolId(101),
                kind: RelocKind::CoffArm64PageOffset12A,
                addend: 0,
            },
            Relocation {
                offset: 12,
                symbol: ObjSymbolId(101),
                kind: RelocKind::CoffArm64PageOffset12L,
                addend: 0,
            },
            Relocation {
                offset: 16,
                symbol: ObjSymbolId(101),
                kind: RelocKind::CoffAddr64,
                addend: 0,
            },
            Relocation {
                offset: 24,
                symbol: ObjSymbolId(101),
                kind: RelocKind::CoffAddr32Nb,
                addend: 0,
            },
            Relocation {
                offset: 28,
                symbol: ObjSymbolId(101),
                kind: RelocKind::CoffSecRel,
                addend: 0,
            },
        ],
        unwind: Some(UnwindRecord::WinArm64Unwind {
            packed_or_xdata: WinArm64UnwindData::Packed(0x0000_0021),
            handler: None,
            seh_func_info: None,
        }),
        cold: false,
        address_significant: true,
        comdat: None,
        section_override: None,
        line_entries: Vec::new(),
        local_vars: Vec::new(),
    });

    // Function 2: Extended ARM64 `.xdata` with epilog scope + MSVC __CxxFrameHandler3 SEH.
    module.functions.push(DefinedFunction {
        symbol: make_sym(2, "arm64_seh", Linkage::Global, SymbolKind::Function),
        bytes: vec![0u8; 24],
        align: 4,
        relocs: Vec::new(),
        unwind: Some(UnwindRecord::WinArm64Unwind {
            packed_or_xdata: WinArm64UnwindData::Extended {
                epilog_in_header: false,
                epilog_scopes: vec![WinArm64EpilogScope {
                    start_offset: 16,
                    start_index: 0,
                }],
                unwind_codes: vec![0x01, 0xe4],
            },
            handler: Some(ObjSymbolId(100)),
            seh_func_info: Some(MsvcSehFuncInfo {
                magic_number: MSVC_EH_MAGIC_NUMBER,
                max_state: 1,
                unwind_map: vec![MsvcUnwindMapEntry {
                    to_state: -1,
                    action: Some(ObjSymbolId(1)),
                }],
                try_blocks: Vec::new(),
                ip_to_state: vec![MsvcIpToStateEntry {
                    ip_offset: 4,
                    state: 0,
                }],
                disp_unwind_help: 0,
                eh_flags: 1,
            }),
        }),
        cold: false,
        address_significant: false,
        comdat: None,
        section_override: None,
        line_entries: vec![LineEntry {
            code_offset: 0,
            file_id: 0,
            line: 7,
            column: 1,
            is_stmt: true,
        }],
        local_vars: Vec::new(),
    });

    let bytes = write_object(&target, &module, &ObjectOptions::default())
        .expect("COFF ARM64 emit failed");
    let parsed = File::parse(&*bytes).expect("COFF ARM64 parse failed");

    assert_eq!(parsed.format(), BinaryFormat::Coff);
    assert_eq!(parsed.architecture(), Architecture::Aarch64);

    let text = parsed.section_by_name(".text").unwrap();
    let types: Vec<u16> = text
        .relocations()
        .map(|(_, r)| match r.flags() {
            RelocationFlags::Coff { typ } => typ,
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(
        types,
        vec![
            coff::IMAGE_REL_ARM64_BRANCH26,
            coff::IMAGE_REL_ARM64_PAGEBASE_REL21,
            coff::IMAGE_REL_ARM64_PAGEOFFSET_12A,
            coff::IMAGE_REL_ARM64_PAGEOFFSET_12L,
            coff::IMAGE_REL_ARM64_ADDR64,
            coff::IMAGE_REL_ARM64_ADDR32NB,
            coff::IMAGE_REL_ARM64_SECREL,
        ]
    );

    // 2 functions x 8-byte ARM64 `.pdata` records = 16 bytes.
    let pdata = parsed.section_by_name(".pdata").unwrap();
    assert_eq!(pdata.data().unwrap().len(), 16);
    assert!(parsed.section_by_name(".xdata").is_some());
    assert!(parsed.section_by_name(".debug$S").is_some());
    assert!(parsed.section_by_name(".debug$T").is_some());
}

#[test]
fn coff64_windows_gnu_optional_dwarf() {
    let target = TargetSpec::parse("x86_64-pc-windows-gnu").unwrap();
    let mut module = ObjectModule::new(target);
    module.debug_info = Some(sample_debug_info(DwarfVersion::V4, false));

    module.functions.push(DefinedFunction {
        symbol: make_sym(1, "mingw_fn", Linkage::Global, SymbolKind::Function),
        bytes: vec![0xc3; 4],
        align: 16,
        relocs: Vec::new(),
        unwind: None,
        cold: false,
        address_significant: false,
        comdat: None,
        section_override: None,
        line_entries: vec![LineEntry {
            code_offset: 0,
            file_id: 0,
            line: 3,
            column: 1,
            is_stmt: true,
        }],
        local_vars: Vec::new(),
    });

    let bytes = write_object(&target, &module, &ObjectOptions::default())
        .expect("COFF GNU DWARF emit failed");
    let parsed = File::parse(&*bytes).expect("COFF GNU DWARF parse failed");
    assert!(parsed.section_by_name(".debug_info").is_some());
    assert!(parsed.section_by_name(".debug_line").is_some());
    assert!(parsed.section_by_name(".debug_abbrev").is_some());
    assert!(parsed.section_by_name(".debug_str").is_some());
    // Single contiguous `.text` function uses `DW_AT_low_pc`/`DW_AT_high_pc` (`single_text_range`),
    // so DWARF v4 omits `.debug_ranges`.
    assert!(parsed.section_by_name(".debug_ranges").is_none());
    assert!(parsed.section_by_name(".debug$S").is_none());
}
