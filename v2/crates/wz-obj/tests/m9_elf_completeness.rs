//! Milestone 9B tests for ELF64 completeness & DWARF/unwind parity across both
//! `x86_64-unknown-linux-gnu` and `aarch64-unknown-linux-gnu`:
//! - All 7 new ELF64 relocations (`PcRel64`, `TlsLe64X86`, `Arm64TlsLd*`)
//! - 8-byte-aligned `.note.gnu.property` emission with safe baseline properties
//! - Accurate `SectionKind::Custom` ELF types, flags, `sh_entsize`, and `SHF_GNU_RETAIN`
//! - `.eh_frame` `SHT_X86_64_UNWIND` / 8-byte alignment & `.gcc_except_table` `SHF_LINK_ORDER`
//! - DWARF `single_text_range` (`DW_AT_low_pc`/`DW_AT_high_pc` vs `.debug_ranges`/`.debug_rnglists`)
//! - `strip_local_symbols` omission of unreferenced local function symbols

use object::elf;
use object::read::elf::{ElfFile64, SectionHeader as _};
use object::{
    Endianness, File, Object, ObjectSection, ObjectSymbol, RelocationFlags, RelocationTarget,
    SectionFlags, SymbolFlags,
};
use wz_obj::{
    CfiOp, DataObject, DebugFile, DebugFormat, DebugInfo, DefinedFunction, DwarfVersion,
    ItaniumCallSite, ItaniumLsda, LineEntry, Linkage, ObjSymbolId, ObjectError, ObjectModule,
    ObjectOptions, RelocKind, Relocation, SectionKind, SymbolAlias, SymbolDecl, SymbolKind,
    UnwindRecord, Visibility, write_object, write_object_to,
};
use wz_target::TargetSpec;

const ABBREV_CU_WITH_RANGES: u8 = 1;
const ABBREV_CU_CONTIGUOUS: u8 = 20;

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

fn make_fn(
    id: u32,
    name: &str,
    linkage: Linkage,
    bytes: Vec<u8>,
    align: u32,
) -> DefinedFunction {
    DefinedFunction {
        symbol: make_sym(id, name, linkage, SymbolKind::Function),
        bytes,
        align,
        relocs: Vec::new(),
        unwind: None,
        cold: false,
        address_significant: false,
        comdat: None,
        section_override: None,
        line_entries: Vec::new(),
        local_vars: Vec::new(),
    }
}

fn make_data(
    id: u32,
    name: &str,
    linkage: Linkage,
    section: SectionKind,
    kind: SymbolKind,
    bytes: Vec<u8>,
    align: u32,
) -> DataObject {
    DataObject {
        symbol: make_sym(id, name, linkage, kind),
        section,
        bytes,
        zero_fill_len: 0,
        align,
        relocs: Vec::new(),
        address_significant: false,
        comdat: None,
        section_override: None,
    }
}

fn sample_debug_info(version: DwarfVersion) -> DebugInfo {
    DebugInfo {
        producer: "whizzler-m9b-test".to_owned(),
        comp_dir: "/work/m9b".to_owned(),
        main_file: "src/lib.rs".to_owned(),
        files: vec![DebugFile {
            path: "src/lib.rs".to_owned(),
            directory: Some("/work/m9b".to_owned()),
            md5: None,
        }],
        dwarf_version: version,
        emit_codeview: false,
        types: Vec::new(),
    }
}

fn decode_uleb128_stream(mut data: &[u8]) -> Vec<u64> {
    let mut out = Vec::new();
    while !data.is_empty() {
        let mut val = 0u64;
        let mut shift = 0u32;
        let mut consumed = 0usize;
        for &b in data {
            consumed += 1;
            val |= u64::from(b & 0x7f) << shift;
            if (b & 0x80) == 0 {
                break;
            }
            shift += 7;
        }
        out.push(val);
        data = &data[consumed..];
    }
    out
}

fn symtab_first_global(elf_file: &ElfFile64<'_, Endianness>) -> u32 {
    let endian = elf_file.endian();
    for sh in elf_file.elf_section_table().iter() {
        if sh.sh_type(endian) == elf::SHT_SYMTAB {
            return sh.sh_info(endian);
        }
    }
    panic!("missing SHT_SYMTAB section");
}

#[test]
fn elf_x86_64_new_relocations_pcrel64_and_tpoff64() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut module = ObjectModule::new(target);

    module.extern_symbols.push(make_sym(
        10,
        "ext_target",
        Linkage::External,
        SymbolKind::Function,
    ));
    module.data.push(make_data(
        11,
        "tls_slot",
        Linkage::Local,
        SectionKind::TlsData,
        SymbolKind::Tls,
        0x1122_3344_5566_7788u64.to_le_bytes().to_vec(),
        8,
    ));

    let mut f = make_fn(1, "reloc_fn", Linkage::Global, vec![0x90; 48], 16);
    f.relocs = vec![
        Relocation {
            offset: 0,
            symbol: ObjSymbolId(10),
            kind: RelocKind::PcRel64,
            addend: 0,
        },
        Relocation {
            offset: 8,
            symbol: ObjSymbolId(10),
            kind: RelocKind::PcRel64,
            addend: -16,
        },
        Relocation {
            offset: 16,
            symbol: ObjSymbolId(11),
            kind: RelocKind::TlsLe64X86,
            addend: 0,
        },
        Relocation {
            offset: 24,
            symbol: ObjSymbolId(11),
            kind: RelocKind::TlsLe64X86,
            addend: 24,
        },
    ];
    module.functions.push(f);

    let mut ro = make_data(
        12,
        "pcrel64_table",
        Linkage::Global,
        SectionKind::Rodata,
        SymbolKind::Data,
        vec![0u8; 8],
        8,
    );
    ro.relocs.push(Relocation {
        offset: 0,
        symbol: ObjSymbolId(10),
        kind: RelocKind::PcRel64,
        addend: 8,
    });
    module.data.push(ro);

    let opts = ObjectOptions {
        unwind_info: false,
        debug_format: DebugFormat::None,
        ..ObjectOptions::default()
    };
    let bytes = write_object(&target, &module, &opts).expect("x86_64 ELF emit failed");
    let parsed = File::parse(bytes.as_slice()).expect("x86_64 ELF parse failed");

    let text = parsed.section_by_name(".text").expect("missing .text");
    let text_relocs: Vec<(u64, u32, i64)> = text
        .relocations()
        .map(|(off, r)| match r.flags() {
            RelocationFlags::Elf { r_type } => (off, r_type, r.addend()),
            other => panic!("unexpected reloc flags {other:?}"),
        })
        .collect();
    assert_eq!(
        text_relocs,
        vec![
            (0, elf::R_X86_64_PC64, 0),
            (8, elf::R_X86_64_PC64, -16),
            (16, elf::R_X86_64_TPOFF64, 0),
            (24, elf::R_X86_64_TPOFF64, 24),
        ]
    );
    assert_eq!(elf::R_X86_64_PC64, 24);
    assert_eq!(elf::R_X86_64_TPOFF64, 18);

    let ro_sec = parsed.section_by_name(".rodata").expect("missing .rodata");
    let ro_relocs: Vec<(u64, u32, i64)> = ro_sec
        .relocations()
        .map(|(off, r)| match r.flags() {
            RelocationFlags::Elf { r_type } => (off, r_type, r.addend()),
            other => panic!("unexpected reloc flags {other:?}"),
        })
        .collect();
    assert_eq!(ro_relocs, vec![(0, elf::R_X86_64_PC64, 8)]);

    // `TlsLe64X86` must be rejected on non-(ELF, x86_64) targets.
    for bad_triple in [
        "aarch64-unknown-linux-gnu",
        "x86_64-apple-darwin",
        "x86_64-pc-windows-msvc",
    ] {
        let bad_target = TargetSpec::parse(bad_triple).unwrap();
        let mut m = ObjectModule::new(bad_target);
        m.extern_symbols.push(make_sym(
            2,
            "ext_tls",
            Linkage::External,
            SymbolKind::Tls,
        ));
        let mut tf = make_fn(1, "bad_fn", Linkage::Global, vec![0x90; 16], 4);
        tf.relocs.push(Relocation {
            offset: 0,
            symbol: ObjSymbolId(2),
            kind: RelocKind::TlsLe64X86,
            addend: 0,
        });
        m.functions.push(tf);
        assert!(
            matches!(
                write_object(&bad_target, &m, &opts),
                Err(ObjectError::UnsupportedRelocation { .. })
            ),
            "{bad_triple}: TlsLe64X86 must be rejected"
        );
    }
}

#[test]
fn elf_aarch64_new_relocations_prel64_and_tlsld() {
    let target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
    let mut module = ObjectModule::new(target);

    module.extern_symbols.push(make_sym(
        10,
        "ext_arm_target",
        Linkage::External,
        SymbolKind::Function,
    ));
    module.data.push(make_data(
        11,
        "arm_tls_var",
        Linkage::Local,
        SectionKind::TlsData,
        SymbolKind::Tls,
        42u64.to_le_bytes().to_vec(),
        8,
    ));

    let mut f = make_fn(1, "arm_reloc_fn", Linkage::Global, vec![0u8; 32], 4);
    f.relocs = vec![
        Relocation {
            offset: 0,
            symbol: ObjSymbolId(11),
            kind: RelocKind::Arm64TlsLdPage21,
            addend: 0,
        },
        Relocation {
            offset: 4,
            symbol: ObjSymbolId(11),
            kind: RelocKind::Arm64TlsLdPageOff12,
            addend: 0,
        },
        Relocation {
            offset: 8,
            symbol: ObjSymbolId(11),
            kind: RelocKind::Arm64TlsLdDtpoffHi12,
            addend: 4,
        },
        Relocation {
            offset: 12,
            symbol: ObjSymbolId(11),
            kind: RelocKind::Arm64TlsLdDtpoffLo12,
            addend: 8,
        },
        Relocation {
            offset: 16,
            symbol: ObjSymbolId(10),
            kind: RelocKind::PcRel64,
            addend: 16,
        },
    ];
    module.functions.push(f);

    let mut ro = make_data(
        12,
        "arm_prel64_table",
        Linkage::Global,
        SectionKind::Rodata,
        SymbolKind::Data,
        vec![0u8; 8],
        8,
    );
    ro.relocs.push(Relocation {
        offset: 0,
        symbol: ObjSymbolId(10),
        kind: RelocKind::PcRel64,
        addend: -8,
    });
    module.data.push(ro);

    let opts = ObjectOptions {
        unwind_info: false,
        debug_format: DebugFormat::None,
        ..ObjectOptions::default()
    };
    let bytes = write_object(&target, &module, &opts).expect("aarch64 ELF emit failed");
    let parsed = File::parse(bytes.as_slice()).expect("aarch64 ELF parse failed");

    let text = parsed.section_by_name(".text").expect("missing .text");
    let text_relocs: Vec<(u64, u32, i64)> = text
        .relocations()
        .map(|(off, r)| match r.flags() {
            RelocationFlags::Elf { r_type } => (off, r_type, r.addend()),
            other => panic!("unexpected reloc flags {other:?}"),
        })
        .collect();
    assert_eq!(
        text_relocs,
        vec![
            (0, elf::R_AARCH64_TLSLD_ADR_PAGE21, 0),
            (4, elf::R_AARCH64_TLSLD_ADD_LO12_NC, 0),
            (8, elf::R_AARCH64_TLSLD_ADD_DTPREL_HI12, 4),
            (12, elf::R_AARCH64_TLSLD_ADD_DTPREL_LO12_NC, 8),
            (16, elf::R_AARCH64_PREL64, 16),
        ]
    );
    assert_eq!(elf::R_AARCH64_PREL64, 260);
    assert_eq!(elf::R_AARCH64_TLSLD_ADR_PAGE21, 518);
    assert_eq!(elf::R_AARCH64_TLSLD_ADD_LO12_NC, 519);
    assert_eq!(elf::R_AARCH64_TLSLD_ADD_DTPREL_HI12, 528);
    assert_eq!(elf::R_AARCH64_TLSLD_ADD_DTPREL_LO12_NC, 530);

    let ro_sec = parsed.section_by_name(".rodata").expect("missing .rodata");
    let ro_relocs: Vec<(u64, u32, i64)> = ro_sec
        .relocations()
        .map(|(off, r)| match r.flags() {
            RelocationFlags::Elf { r_type } => (off, r_type, r.addend()),
            other => panic!("unexpected reloc flags {other:?}"),
        })
        .collect();
    assert_eq!(ro_relocs, vec![(0, elf::R_AARCH64_PREL64, -8)]);

    // Misaligned AArch64 TLS-LD instruction relocation must fail validation.
    let mut mis = ObjectModule::new(target);
    mis.extern_symbols.push(make_sym(
        2,
        "ext_tls",
        Linkage::External,
        SymbolKind::Tls,
    ));
    let mut mf = make_fn(1, "misaligned_fn", Linkage::Global, vec![0u8; 16], 4);
    mf.relocs.push(Relocation {
        offset: 2,
        symbol: ObjSymbolId(2),
        kind: RelocKind::Arm64TlsLdPage21,
        addend: 0,
    });
    mis.functions.push(mf);
    assert!(matches!(
        write_object(&target, &mis, &opts),
        Err(ObjectError::RelocationMisaligned { .. })
    ));

    // AArch64 TLS-LD relocations must be rejected on x86_64 ELF and Mach-O.
    for bad_triple in ["x86_64-unknown-linux-gnu", "aarch64-apple-darwin"] {
        let bad_target = TargetSpec::parse(bad_triple).unwrap();
        for kind in [
            RelocKind::Arm64TlsLdPage21,
            RelocKind::Arm64TlsLdPageOff12,
            RelocKind::Arm64TlsLdDtpoffHi12,
            RelocKind::Arm64TlsLdDtpoffLo12,
        ] {
            let mut m = ObjectModule::new(bad_target);
            m.extern_symbols.push(make_sym(
                2,
                "ext_tls",
                Linkage::External,
                SymbolKind::Tls,
            ));
            let mut tf = make_fn(1, "bad_arm_tls", Linkage::Global, vec![0u8; 16], 4);
            tf.relocs.push(Relocation {
                offset: 0,
                symbol: ObjSymbolId(2),
                kind,
                addend: 0,
            });
            m.functions.push(tf);
            assert!(
                matches!(
                    write_object(&bad_target, &m, &opts),
                    Err(ObjectError::UnsupportedRelocation { .. })
                ),
                "{bad_triple}: {kind:?} must be rejected"
            );
        }
    }
}

#[test]
fn elf_note_gnu_property_emitted_with_safe_baseline_properties() {
    let cases = [
        (
            "x86_64-unknown-linux-gnu",
            elf::GNU_PROPERTY_X86_ISA_1_USED,
            elf::GNU_PROPERTY_X86_ISA_1_BASELINE,
        ),
        (
            "aarch64-unknown-linux-gnu",
            elf::GNU_PROPERTY_AARCH64_FEATURE_1_AND,
            0u32,
        ),
    ];

    for (triple, expected_pr_type, expected_pr_val) in cases {
        let target = TargetSpec::parse(triple).unwrap();
        let mut module = ObjectModule::new(target);
        module.functions.push(make_fn(
            1,
            "entry",
            Linkage::Global,
            vec![0x90, 0x90, 0x90, 0xc3],
            4,
        ));
        let opts = ObjectOptions {
            unwind_info: false,
            debug_format: DebugFormat::None,
            ..ObjectOptions::default()
        };

        let bytes = write_object(&target, &module, &opts).unwrap();
        let elf_file = ElfFile64::<Endianness>::parse(bytes.as_slice()).unwrap();
        let endian = elf_file.endian();

        let prop_secs: Vec<_> = elf_file
            .sections()
            .filter(|s| s.name().ok() == Some(".note.gnu.property"))
            .collect();
        assert_eq!(
            prop_secs.len(),
            1,
            "{triple}: expected exactly one .note.gnu.property section"
        );
        let prop_sec = &prop_secs[0];
        let hdr = prop_sec.elf_section_header();
        assert_eq!(hdr.sh_type(endian), elf::SHT_NOTE, "{triple}: sh_type");
        assert_eq!(
            hdr.sh_flags(endian),
            u64::from(elf::SHF_ALLOC),
            "{triple}: sh_flags"
        );
        assert_eq!(hdr.sh_addralign(endian), 8, "{triple}: sh_addralign");
        assert_eq!(prop_sec.align(), 8, "{triple}: align");
        assert!(
            hdr.sh_offset(endian).is_multiple_of(8),
            "{triple}: sh_offset 8B aligned"
        );

        // Verify raw note payload layout: 12B Nhdr + 4B "GNU\0" + 16B padded property = 32B.
        let data = prop_sec.data().unwrap();
        assert_eq!(data.len(), 32, "{triple}: expected 32-byte .note.gnu.property");
        assert_eq!(u32::from_le_bytes(data[0..4].try_into().unwrap()), 4);
        assert_eq!(u32::from_le_bytes(data[4..8].try_into().unwrap()), 16);
        assert_eq!(
            u32::from_le_bytes(data[8..12].try_into().unwrap()),
            elf::NT_GNU_PROPERTY_TYPE_0
        );
        assert_eq!(&data[12..16], b"GNU\0");
        assert_eq!(
            u32::from_le_bytes(data[16..20].try_into().unwrap()),
            expected_pr_type
        );
        assert_eq!(u32::from_le_bytes(data[20..24].try_into().unwrap()), 4);
        assert_eq!(
            u32::from_le_bytes(data[24..28].try_into().unwrap()),
            expected_pr_val
        );
        assert_eq!(&data[28..32], &[0, 0, 0, 0]);

        // Verify `object` ELF note + GNU property iterator parses it cleanly.
        let mut notes = hdr
            .notes(endian, bytes.as_slice())
            .expect("notes parse failed")
            .expect("expected SHT_NOTE iterator");
        let note = notes
            .next()
            .expect("note read error")
            .expect("missing note entry");
        assert!(notes.next().expect("note end error").is_none());
        assert_eq!(note.n_namesz(endian), 4);
        assert_eq!(note.n_descsz(endian), 16);
        assert_eq!(note.n_type(endian), elf::NT_GNU_PROPERTY_TYPE_0);
        assert_eq!(note.name_bytes(), b"GNU\0");
        assert_eq!(note.name(), b"GNU");

        let mut props = note
            .gnu_properties(endian)
            .expect("expected GNU property iterator");
        let prop = props
            .next()
            .expect("property read error")
            .expect("missing property entry");
        assert!(props.next().expect("property end error").is_none());
        assert_eq!(prop.pr_type(), expected_pr_type);
        assert_eq!(prop.pr_data().len(), 4);
        assert_eq!(prop.data_u32(endian).unwrap(), expected_pr_val);
    }

    // Custom user-defined `.note.gnu.property` must NOT be duplicated.
    for triple in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut module = ObjectModule::new(target);
        let custom_payload = vec![0xaa; 16];
        module.data.push(make_data(
            1,
            "user_gnu_prop",
            Linkage::Local,
            SectionKind::Custom(".note.gnu.property".to_owned()),
            SymbolKind::Data,
            custom_payload.clone(),
            8,
        ));
        let opts = ObjectOptions {
            unwind_info: false,
            debug_format: DebugFormat::None,
            ..ObjectOptions::default()
        };
        let bytes = write_object(&target, &module, &opts).unwrap();
        let elf_file = ElfFile64::<Endianness>::parse(bytes.as_slice()).unwrap();
        let endian = elf_file.endian();

        let prop_secs: Vec<_> = elf_file
            .sections()
            .filter(|s| s.name().ok() == Some(".note.gnu.property"))
            .collect();
        assert_eq!(prop_secs.len(), 1, "{triple}: duplicate .note.gnu.property");
        assert_eq!(prop_secs[0].elf_section_header().sh_type(endian), elf::SHT_NOTE);
        assert_eq!(
            prop_secs[0].elf_section_header().sh_flags(endian),
            u64::from(elf::SHF_ALLOC)
        );
        assert_eq!(prop_secs[0].align(), 8);
        assert_eq!(prop_secs[0].data().unwrap(), custom_payload.as_slice());
    }
}

#[test]
fn elf_custom_section_types_flags_entsize_and_retain() {
    let alloc = u64::from(elf::SHF_ALLOC);
    let write = u64::from(elf::SHF_WRITE);
    let exec = u64::from(elf::SHF_EXECINSTR);
    let tls = u64::from(elf::SHF_TLS);
    let retain = u64::from(elf::SHF_GNU_RETAIN);

    for triple in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut module = ObjectModule::new(target);

        let items: &[(&str, SymbolKind, usize, u32, u64, u64)] = &[
            (".text.custom", SymbolKind::Data, 8, elf::SHT_PROGBITS, alloc | exec, 0),
            (".rodata.custom", SymbolKind::Data, 8, elf::SHT_PROGBITS, alloc, 0),
            (".rdata.custom", SymbolKind::Data, 8, elf::SHT_PROGBITS, alloc, 0),
            (".wz_pgo_meta", SymbolKind::Data, 16, elf::SHT_PROGBITS, alloc, 0),
            (".data.rel.ro.custom", SymbolKind::Data, 8, elf::SHT_PROGBITS, alloc | write, 0),
            (".bss.custom", SymbolKind::Data, 32, elf::SHT_NOBITS, alloc | write, 0),
            (".tdata.custom", SymbolKind::Tls, 8, elf::SHT_PROGBITS, alloc | write | tls, 0),
            (".tbss.custom", SymbolKind::Tls, 16, elf::SHT_NOBITS, alloc | write | tls, 0),
            (".init_array.100", SymbolKind::Data, 8, elf::SHT_INIT_ARRAY, alloc | write, 8),
            (".fini_array.100", SymbolKind::Data, 8, elf::SHT_FINI_ARRAY, alloc | write, 8),
            (".note.custom", SymbolKind::Data, 16, elf::SHT_NOTE, alloc, 0),
            (".debug_custom", SymbolKind::Data, 12, elf::SHT_PROGBITS, 0, 0),
            (".comment", SymbolKind::Data, 8, elf::SHT_PROGBITS, 0, 0),
            (".my_default_custom", SymbolKind::Data, 8, elf::SHT_PROGBITS, alloc | write, 0),
            (
                ".rodata.retained_custom",
                SymbolKind::Data,
                8,
                elf::SHT_PROGBITS,
                alloc | retain,
                0,
            ),
        ];

        for (idx, &(sec_name, kind, len, _, _, _)) in items.iter().enumerate() {
            let sym_id = (idx + 1) as u32;
            let payload = if sec_name.starts_with(".bss") || sec_name.starts_with(".tbss") {
                vec![0u8; len]
            } else {
                vec![0x5a; len]
            };
            module.data.push(make_data(
                sym_id,
                &format!("cust_sym_{idx}"),
                Linkage::Local,
                SectionKind::Custom(sec_name.to_owned()),
                kind,
                payload,
                8,
            ));
            if sec_name == ".rodata.retained_custom" {
                module.retained_symbols.push(ObjSymbolId(sym_id));
            }
        }

        let opts = ObjectOptions {
            unwind_info: false,
            debug_format: DebugFormat::None,
            ..ObjectOptions::default()
        };
        let bytes = write_object(&target, &module, &opts)
            .unwrap_or_else(|e| panic!("{triple}: emit failed: {e}"));
        let elf_file = ElfFile64::<Endianness>::parse(bytes.as_slice()).unwrap();
        let endian = elf_file.endian();

        assert_eq!(
            elf_file.elf_header().e_ident.os_abi,
            elf::ELFOSABI_GNU,
            "{triple}: SHF_GNU_RETAIN custom section must set ELFOSABI_GNU"
        );

        for &(sec_name, _, len, exp_type, exp_flags, exp_entsize) in items {
            let sec = elf_file
                .section_by_name(sec_name)
                .unwrap_or_else(|| panic!("{triple}: missing custom section {sec_name}"));
            let hdr = sec.elf_section_header();
            assert_eq!(
                hdr.sh_type(endian),
                exp_type,
                "{triple}: {sec_name} sh_type mismatch"
            );
            assert_eq!(
                hdr.sh_flags(endian),
                exp_flags,
                "{triple}: {sec_name} sh_flags mismatch (got {:#x}, want {:#x})",
                hdr.sh_flags(endian),
                exp_flags
            );
            assert_eq!(
                hdr.sh_entsize(endian),
                exp_entsize,
                "{triple}: {sec_name} sh_entsize mismatch"
            );
            assert_eq!(
                hdr.sh_size(endian),
                len as u64,
                "{triple}: {sec_name} sh_size mismatch"
            );
        }
    }
}

#[test]
fn elf_eh_frame_unwind_type_align8_and_lsda_link_order() {
    let cases = [
        ("x86_64-unknown-linux-gnu", elf::SHT_X86_64_UNWIND),
        ("aarch64-unknown-linux-gnu", elf::SHT_PROGBITS),
    ];

    let sample_unwind = |pers_id: ObjSymbolId| {
        Some(UnwindRecord::DwarfCfi {
            cfi_ops: vec![CfiOp::AdvanceLoc(4)],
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
            personality: Some(pers_id),
        })
    };

    for (triple, expected_eh_type) in cases {
        let target = TargetSpec::parse(triple).unwrap();

        // 1. Per-function sections (`emit_per_symbol_comdats: true`, cold split, and COMDAT):
        //    each `.gcc_except_table.<sym>` must carry `SHF_LINK_ORDER` and `sh_link == text_sec`.
        let mut module = ObjectModule::new(target);
        module.extern_symbols.push(make_sym(
            100,
            "rust_eh_personality",
            Linkage::External,
            SymbolKind::Function,
        ));

        let mut hot_fn = make_fn(1, "hot_fn", Linkage::Global, vec![0x90; 8], 16);
        hot_fn.unwind = sample_unwind(ObjSymbolId(100));

        let mut cold_fn = make_fn(2, "cold_fn", Linkage::Global, vec![0x90; 8], 16);
        cold_fn.cold = true;
        cold_fn.unwind = sample_unwind(ObjSymbolId(100));

        let mut comdat_fn = make_fn(3, "comdat_fn", Linkage::Weak, vec![0x90; 8], 16);
        comdat_fn.comdat = Some("comdat_fn".to_owned());
        comdat_fn.unwind = sample_unwind(ObjSymbolId(100));

        module.functions.extend([hot_fn, cold_fn, comdat_fn]);

        let split_opts = ObjectOptions {
            unwind_info: true,
            emit_per_symbol_comdats: true,
            debug_format: DebugFormat::None,
            ..ObjectOptions::default()
        };
        let bytes = write_object(&target, &module, &split_opts).unwrap();
        let elf_file = ElfFile64::<Endianness>::parse(bytes.as_slice()).unwrap();
        let endian = elf_file.endian();

        let eh = elf_file
            .section_by_name(".eh_frame")
            .unwrap_or_else(|| panic!("{triple}: missing .eh_frame"));
        let eh_hdr = eh.elf_section_header();
        assert_eq!(eh_hdr.sh_type(endian), expected_eh_type, "{triple}: .eh_frame sh_type");
        assert_eq!(eh_hdr.sh_addralign(endian), 8, "{triple}: .eh_frame sh_addralign");
        assert_eq!(eh.align(), 8, "{triple}: .eh_frame align");
        assert!(
            eh_hdr.sh_offset(endian).is_multiple_of(8),
            "{triple}: .eh_frame sh_offset 8B aligned"
        );

        for (text_name, lsda_name, expect_group) in [
            (".text.hot_fn", ".gcc_except_table.hot_fn", false),
            (".text.unlikely.cold_fn", ".gcc_except_table.cold_fn", false),
            (".text.comdat_fn", ".gcc_except_table.comdat_fn", true),
        ] {
            let text_sec = elf_file
                .section_by_name(text_name)
                .unwrap_or_else(|| panic!("{triple}: missing {text_name}"));
            let lsda_sec = elf_file
                .section_by_name(lsda_name)
                .unwrap_or_else(|| panic!("{triple}: missing {lsda_name}"));
            let lsda_hdr = lsda_sec.elf_section_header();
            let mut expected_flags = u64::from(elf::SHF_ALLOC | elf::SHF_LINK_ORDER);
            if expect_group {
                expected_flags |= u64::from(elf::SHF_GROUP);
            }
            assert_eq!(
                lsda_hdr.sh_flags(endian),
                expected_flags,
                "{triple}: {lsda_name} sh_flags"
            );
            assert_eq!(
                lsda_hdr.sh_link(endian),
                text_sec.index().0 as u32,
                "{triple}: {lsda_name} sh_link must point to {text_name}"
            );
        }

        // 2. Shared `.text` (`emit_per_symbol_comdats: false`, no COMDAT/cold split):
        //    `.gcc_except_table.<sym>` does not set `SHF_LINK_ORDER` (`sh_link == 0`).
        let mut shared_mod = ObjectModule::new(target);
        shared_mod.extern_symbols.push(make_sym(
            100,
            "rust_eh_personality",
            Linkage::External,
            SymbolKind::Function,
        ));
        let mut shared_fn = make_fn(1, "shared_fn", Linkage::Global, vec![0x90; 8], 16);
        shared_fn.unwind = sample_unwind(ObjSymbolId(100));
        shared_mod.functions.push(shared_fn);

        let shared_opts = ObjectOptions {
            unwind_info: true,
            emit_per_symbol_comdats: false,
            cold_section_split: false,
            debug_format: DebugFormat::None,
            ..ObjectOptions::default()
        };
        let shared_bytes = write_object(&target, &shared_mod, &shared_opts).unwrap();
        let shared_elf = ElfFile64::<Endianness>::parse(shared_bytes.as_slice()).unwrap();
        let shared_eh = shared_elf.section_by_name(".eh_frame").unwrap();
        assert_eq!(
            shared_eh.elf_section_header().sh_type(endian),
            expected_eh_type
        );
        assert_eq!(shared_eh.align(), 8);

        let shared_lsda = shared_elf
            .section_by_name(".gcc_except_table.shared_fn")
            .unwrap();
        let shared_lsda_hdr = shared_lsda.elf_section_header();
        assert_eq!(
            shared_lsda_hdr.sh_flags(endian) & u64::from(elf::SHF_LINK_ORDER),
            0,
            "{triple}: shared .text LSDA should not set SHF_LINK_ORDER"
        );
        assert_eq!(shared_lsda_hdr.sh_link(endian), 0);
    }
}

#[test]
fn elf_dwarf_single_text_range_uses_low_pc_high_pc_and_multi_section_uses_ranges() {
    let cases = [
        ("x86_64-unknown-linux-gnu", elf::R_X86_64_64),
        ("aarch64-unknown-linux-gnu", elf::R_AARCH64_ABS64),
    ];

    for (triple, expected_abs64) in cases {
        let target = TargetSpec::parse(triple).unwrap();
        for version in [DwarfVersion::V4, DwarfVersion::V5] {
            // 1. Single contiguous `.text`: two functions `aaa_fn` (0..8) and `bbb_fn` (16..28).
            let mut single_mod = ObjectModule::new(target);
            single_mod.debug_info = Some(sample_debug_info(version));

            let mut f1 = make_fn(1, "aaa_fn", Linkage::Global, vec![0x90; 8], 4);
            f1.line_entries.push(LineEntry {
                code_offset: 0,
                file_id: 0,
                line: 10,
                column: 1,
                is_stmt: true,
            });
            let mut f2 = make_fn(2, "bbb_fn", Linkage::Global, vec![0x90; 12], 16);
            f2.line_entries.push(LineEntry {
                code_offset: 0,
                file_id: 0,
                line: 20,
                column: 1,
                is_stmt: true,
            });
            single_mod.functions.extend([f1, f2]);

            let opts = ObjectOptions {
                unwind_info: false,
                cold_section_split: false,
                emit_per_symbol_comdats: false,
                debug_format: DebugFormat::Dwarf,
                ..ObjectOptions::default()
            };
            let bytes = write_object(&target, &single_mod, &opts).unwrap();
            let parsed = File::parse(bytes.as_slice()).unwrap();

            assert!(
                parsed.section_by_name(".debug_ranges").is_none(),
                "{triple} {version:?}: single .text CU must omit .debug_ranges"
            );
            assert!(
                parsed.section_by_name(".debug_rnglists").is_none(),
                "{triple} {version:?}: single .text CU must omit .debug_rnglists"
            );

            let info = parsed
                .section_by_name(".debug_info")
                .expect("missing .debug_info");
            let info_data = info.data().unwrap();
            let (abbrev_off, low_pc_off, high_pc_off) = match version {
                DwarfVersion::V4 => (11usize, 30u64, 38usize),
                DwarfVersion::V5 => (12usize, 31u64, 39usize),
            };
            assert_eq!(
                info_data[abbrev_off], ABBREV_CU_CONTIGUOUS,
                "{triple} {version:?}: CU DIE must use ABBREV_CU_CONTIGUOUS"
            );
            let high_pc_len =
                u32::from_le_bytes(info_data[high_pc_off..high_pc_off + 4].try_into().unwrap());
            assert_eq!(
                high_pc_len, 28,
                "{triple} {version:?}: DW_AT_high_pc must cover aligned .text span (16 + 12 = 28)"
            );

            let low_pc_reloc = info
                .relocations()
                .find(|(off, _)| *off == low_pc_off)
                .unwrap_or_else(|| {
                    panic!("{triple} {version:?}: missing DW_AT_low_pc reloc at {low_pc_off}")
                })
                .1;
            assert_eq!(
                low_pc_reloc.flags(),
                RelocationFlags::Elf {
                    r_type: expected_abs64
                }
            );
            assert_eq!(low_pc_reloc.addend(), 0);
            let RelocationTarget::Symbol(sym_idx) = low_pc_reloc.target() else {
                panic!("{triple} {version:?}: expected symbol target for DW_AT_low_pc");
            };
            assert_eq!(parsed.symbol_by_index(sym_idx).unwrap().name(), Ok("aaa_fn"));

            // 2. Multi-section (cold split) must still emit `.debug_ranges` / `.debug_rnglists`.
            let mut multi_mod = single_mod.clone();
            multi_mod.functions[1].cold = true;
            let multi_opts = ObjectOptions {
                cold_section_split: true,
                ..opts
            };
            let multi_bytes = write_object(&target, &multi_mod, &multi_opts).unwrap();
            let multi_parsed = File::parse(multi_bytes.as_slice()).unwrap();
            match version {
                DwarfVersion::V4 => {
                    assert!(multi_parsed.section_by_name(".debug_ranges").is_some());
                }
                DwarfVersion::V5 => {
                    assert!(multi_parsed.section_by_name(".debug_rnglists").is_some());
                }
            }
            let multi_info = multi_parsed.section_by_name(".debug_info").unwrap();
            assert_eq!(
                multi_info.data().unwrap()[abbrev_off],
                ABBREV_CU_WITH_RANGES,
                "{triple} {version:?}: multi-section CU must use ABBREV_CU_WITH_RANGES"
            );

            // 3. Per-symbol section split (`emit_per_symbol_comdats: true`) also uses ranges.
            let split_opts = ObjectOptions {
                emit_per_symbol_comdats: true,
                ..opts
            };
            let split_bytes = write_object(&target, &single_mod, &split_opts).unwrap();
            let split_parsed = File::parse(split_bytes.as_slice()).unwrap();
            let expected_ranges = match version {
                DwarfVersion::V4 => ".debug_ranges",
                DwarfVersion::V5 => ".debug_rnglists",
            };
            assert!(
                split_parsed.section_by_name(expected_ranges).is_some(),
                "{triple} {version:?}: emit_per_symbol_comdats must emit {expected_ranges}"
            );
        }
    }
}

#[test]
fn elf_strip_local_symbols_omits_unreferenced_local_funcs_and_keeps_referenced() {
    let cases = [
        ("x86_64-unknown-linux-gnu", RelocKind::CallRel32),
        ("aarch64-unknown-linux-gnu", RelocKind::Arm64Call26),
    ];

    for (triple, call_kind) in cases {
        let target = TargetSpec::parse(triple).unwrap();
        let mut module = ObjectModule::new(target);

        let mut global_caller = make_fn(1, "global_caller", Linkage::Global, vec![0u8; 8], 4);
        global_caller.relocs.push(Relocation {
            offset: 0,
            symbol: ObjSymbolId(3),
            kind: call_kind,
            addend: 0,
        });
        let local_unreferenced = make_fn(2, "local_unreferenced", Linkage::Local, vec![0u8; 4], 4);
        let local_reloc_callee = make_fn(3, "local_reloc_callee", Linkage::Local, vec![0u8; 4], 4);
        let mut local_unwind_fn = make_fn(4, "local_unwind_fn", Linkage::Local, vec![0u8; 8], 4);
        local_unwind_fn.unwind = Some(UnwindRecord::DwarfCfi {
            cfi_ops: vec![CfiOp::AdvanceLoc(4)],
            lsda: None,
            personality: None,
        });
        let local_retained_fn = make_fn(5, "local_retained_fn", Linkage::Local, vec![0u8; 4], 4);
        let mut local_addrsig_fn = make_fn(6, "local_addrsig_fn", Linkage::Local, vec![0u8; 4], 4);
        local_addrsig_fn.address_significant = true;
        let local_alias_target = make_fn(7, "local_alias_target", Linkage::Local, vec![0u8; 4], 4);

        module.functions.extend([
            global_caller,
            local_unreferenced,
            local_reloc_callee,
            local_unwind_fn,
            local_retained_fn,
            local_addrsig_fn,
            local_alias_target,
        ]);
        module.function_aliases.push(SymbolAlias {
            symbol: make_sym(8, "global_alias", Linkage::Global, SymbolKind::Function),
            target: ObjSymbolId(7),
            offset: 0,
            alt_entry: false,
        });
        module.data.push(make_data(
            9,
            "local_rodata_item",
            Linkage::Local,
            SectionKind::Rodata,
            SymbolKind::Data,
            vec![1, 2, 3, 4],
            4,
        ));
        module.retained_symbols.push(ObjSymbolId(5));

        // 1. Stripped (`strip_local_symbols: true`, no debug):
        let strip_opts = ObjectOptions {
            unwind_info: true,
            emit_addrsig: true,
            strip_local_symbols: true,
            debug_format: DebugFormat::None,
            ..ObjectOptions::default()
        };
        let bytes = write_object(&target, &module, &strip_opts).unwrap();
        let mut cursor = std::io::Cursor::new(Vec::new());
        write_object_to(&target, &module, &strip_opts, &mut cursor).unwrap();
        assert_eq!(
            cursor.into_inner(),
            bytes,
            "{triple}: write_object_to must match write_object under strip_local_symbols"
        );

        let elf_file = ElfFile64::<Endianness>::parse(bytes.as_slice()).unwrap();
        assert!(
            elf_file.symbol_by_name("local_unreferenced").is_none(),
            "{triple}: unreferenced local function must be stripped from .symtab"
        );

        for kept in [
            "global_caller",
            "global_alias",
            "local_reloc_callee",
            "local_unwind_fn",
            "local_retained_fn",
            "local_addrsig_fn",
            "local_alias_target",
            "local_rodata_item",
        ] {
            assert!(
                elf_file.symbol_by_name(kept).is_some(),
                "{triple}: expected symbol {kept} to be retained"
            );
        }

        // Verify ELF `.symtab` `sh_info` invariant (all STB_LOCAL precede non-local symbols).
        let first_global = symtab_first_global(&elf_file);
        for sym in elf_file.symbols() {
            let SymbolFlags::Elf { st_info, .. } = sym.flags() else {
                panic!("{triple}: expected ELF symbol flags");
            };
            let is_local = (st_info >> 4) == elf::STB_LOCAL;
            let idx = sym.index().0 as u32;
            if idx < first_global {
                assert!(is_local, "{triple}: symbol idx {idx} < sh_info must be STB_LOCAL");
            } else {
                assert!(!is_local, "{triple}: symbol idx {idx} >= sh_info must not be STB_LOCAL");
            }
        }

        // Verify `.text` call relocation still targets `local_reloc_callee`.
        let text = elf_file.section_by_name(".text").unwrap();
        let text_rels: Vec<_> = text.relocations().collect();
        assert_eq!(text_rels.len(), 1);
        let RelocationTarget::Symbol(callee_idx) = text_rels[0].1.target() else {
            panic!("{triple}: expected symbol target in .text reloc");
        };
        assert_eq!(
            elf_file.symbol_by_index(callee_idx).unwrap().name(),
            Ok("local_reloc_callee")
        );

        // Verify `.llvm_addrsig` points to exact `.symtab` index of `local_addrsig_fn`.
        let addrsig_sec = elf_file.section_by_name(".llvm_addrsig").unwrap();
        assert_eq!(
            addrsig_sec.flags(),
            SectionFlags::Elf {
                sh_flags: u64::from(elf::SHF_EXCLUDE),
            }
        );
        let addrsig_idx = elf_file
            .symbol_by_name("local_addrsig_fn")
            .unwrap()
            .index()
            .0 as u64;
        assert_eq!(
            decode_uleb128_stream(addrsig_sec.data().unwrap()),
            vec![addrsig_idx]
        );

        // Verify `.eh_frame` relocation still resolves validly to a section symbol.
        let eh = elf_file.section_by_name(".eh_frame").unwrap();
        let eh_rels: Vec<_> = eh.relocations().collect();
        assert_eq!(eh_rels.len(), 1);
        let RelocationTarget::Symbol(eh_sym_idx) = eh_rels[0].1.target() else {
            panic!("{triple}: expected symbol target in .eh_frame");
        };
        assert_eq!(
            elf_file.symbol_by_index(eh_sym_idx).unwrap().kind(),
            object::SymbolKind::Section
        );

        // 2. Unstripped (`strip_local_symbols: false`): `local_unreferenced` is kept.
        let keep_opts = ObjectOptions {
            strip_local_symbols: false,
            ..strip_opts
        };
        let keep_bytes = write_object(&target, &module, &keep_opts).unwrap();
        let keep_elf = ElfFile64::<Endianness>::parse(keep_bytes.as_slice()).unwrap();
        assert!(
            keep_elf.symbol_by_name("local_unreferenced").is_some(),
            "{triple}: strip_local_symbols=false must retain local_unreferenced"
        );

        // 3. Debug enabled (`strip_local_symbols: true` + DWARF): `local_unreferenced` is kept.
        let mut dbg_mod = module.clone();
        dbg_mod.debug_info = Some(sample_debug_info(DwarfVersion::V5));
        let dbg_opts = ObjectOptions {
            strip_local_symbols: true,
            debug_format: DebugFormat::Dwarf,
            ..strip_opts
        };
        let dbg_bytes = write_object(&target, &dbg_mod, &dbg_opts).unwrap();
        let dbg_elf = ElfFile64::<Endianness>::parse(dbg_bytes.as_slice()).unwrap();
        assert!(
            dbg_elf.symbol_by_name("local_unreferenced").is_some(),
            "{triple}: DWARF debug emission must preserve local_unreferenced"
        );
    }
}
