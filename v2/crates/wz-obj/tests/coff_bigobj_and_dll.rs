//! Integration tests for PE/COFF `dllexport` (`/EXPORT:`), local `#[used]` retention
//! under `/OPT:REF`, and COFF BigObj (`ANON_OBJECT_HEADER_BIGOBJ`) for `> 65,279` sections.

use std::io::Cursor;

use object::pe as coff;
use object::read::coff::{CoffFile, ImageSymbol};
use object::{
    ComdatKind, File, LittleEndian, Object, ObjectComdat, ObjectSection, ObjectSymbol,
    RelocationTarget, SymbolFlags,
};
use wz_obj::{
    DataObject, DebugFormat, DefinedFunction, Linkage, ObjSymbolId, ObjectModule, ObjectOptions,
    RelocKind, Relocation, SectionKind, SymbolAlias, SymbolDecl, SymbolKind, UnwindRecord,
    Visibility, Win64UnwindCode, write_object, write_object_to,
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

fn make_fn(
    id: u32,
    name: &str,
    linkage: Linkage,
    bytes: Vec<u8>,
    unwind: Option<UnwindRecord>,
) -> DefinedFunction {
    DefinedFunction {
        symbol: make_sym(id, name, linkage, SymbolKind::Function),
        bytes,
        align: 16,
        relocs: Vec::new(),
        unwind,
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
    bytes: Vec<u8>,
) -> DataObject {
    let kind = if matches!(section, SectionKind::TlsData | SectionKind::TlsBss) {
        SymbolKind::Tls
    } else {
        SymbolKind::Data
    };
    DataObject {
        symbol: make_sym(id, name, linkage, kind),
        section,
        bytes,
        zero_fill_len: 0,
        align: 8,
        relocs: Vec::new(),
        address_significant: false,
        comdat: None,
        section_override: None,
    }
}

fn win64_alloc_unwind() -> UnwindRecord {
    UnwindRecord::Win64Unwind {
        begin_offset: 0, prolog_size: 4,
        frame_reg: 0,
        frame_offset: 0,
        codes: vec![Win64UnwindCode::AllocSmall {
            prolog_offset: 4,
            size: 40,
        }],
        handler: None,
        eh_handler: false,
        unwind_handler: false,
        seh_func_info: None,
        chained_parent: None,
    }
}

#[test]
fn dllexport_emits_export_directives_for_functions_data_tls_and_aliases() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut module = ObjectModule::new(target);

    module.functions.extend([
        make_fn(1, "export_fn", Linkage::Global, vec![0xc3], None),
        make_fn(6, r#"quoted "fn" sym"#, Linkage::Global, vec![0xc3], None),
        make_fn(8, "non_exported_fn", Linkage::Global, vec![0xc3], None),
    ]);
    module.function_aliases.push(SymbolAlias {
        symbol: make_sym(2, "export_fn_alias", Linkage::Global, SymbolKind::Function),
        target: ObjSymbolId(1),
        offset: 0,
        alt_entry: false,
    });
    module.data.extend([
        make_data(3, "export_data", Linkage::Global, SectionKind::Rodata, vec![1, 2, 3, 4]),
        make_data(5, "export_tls", Linkage::Global, SectionKind::TlsData, vec![5, 6, 7, 8]),
        make_data(7, r#"quoted "data" sym"#, Linkage::Global, SectionKind::Data, vec![9, 10]),
    ]);
    module.data_aliases.push(SymbolAlias {
        symbol: make_sym(4, "export_data_alias", Linkage::Global, SymbolKind::Data),
        target: ObjSymbolId(3),
        offset: 0,
        alt_entry: false,
    });
    module.dllexport_symbols.extend([
        ObjSymbolId(1),
        ObjSymbolId(2),
        ObjSymbolId(3),
        ObjSymbolId(4),
        ObjSymbolId(5),
        ObjSymbolId(6),
        ObjSymbolId(7),
        ObjSymbolId(1), // duplicate should be deduplicated
    ]);

    let opts = ObjectOptions {
        unwind_info: false,
        emit_per_symbol_comdats: true,
        debug_format: DebugFormat::None,
        ..ObjectOptions::default()
    };
    let bytes = write_object(&target, &module, &opts).expect("COFF dllexport emit failed");
    let parsed: CoffFile<'_> = CoffFile::parse(bytes.as_slice()).expect("COFF parse failed");

    let drectve_secs: Vec<_> = parsed
        .sections()
        .filter(|s| s.name().ok() == Some(".drectve"))
        .collect();
    assert_eq!(drectve_secs.len(), 1, "expected exactly one .drectve section");
    let drectve = std::str::from_utf8(drectve_secs[0].data().unwrap()).unwrap();

    assert!(drectve.contains(" /EXPORT:export_fn"), "got {drectve:?}");
    assert!(!drectve.contains(" /EXPORT:export_fn,DATA"), "function must not have ,DATA: {drectve:?}");
    assert_eq!(drectve.matches("/EXPORT:export_fn ").count() + usize::from(drectve.ends_with("/EXPORT:export_fn")), 1, "duplicate export must be deduped: {drectve:?}");
    assert!(drectve.contains(" /EXPORT:export_fn_alias"), "got {drectve:?}");
    assert!(!drectve.contains(" /EXPORT:export_fn_alias,DATA"), "got {drectve:?}");
    assert!(drectve.contains(" /EXPORT:export_data,DATA"), "got {drectve:?}");
    assert!(drectve.contains(" /EXPORT:export_data_alias,DATA"), "got {drectve:?}");
    assert!(drectve.contains(" /EXPORT:export_tls,DATA"), "got {drectve:?}");
    assert!(
        drectve.contains(r#" /EXPORT:"quoted \"fn\" sym""#),
        "expected Win32-quoted function export, got {drectve:?}"
    );
    assert!(
        drectve.contains(r#" /EXPORT:"quoted \"data\" sym",DATA"#),
        "expected Win32-quoted data export with ,DATA outside quotes, got {drectve:?}"
    );
    assert!(!drectve.contains("non_exported_fn"), "got {drectve:?}");

    // Exported symbols must stay out of discardable per-symbol COMDATs, while
    // non-exported functions still receive `NoDuplicates` COMDATs.
    let find_comdat = |name: &str| {
        let sym = parsed.symbols().find(|s| s.name().ok() == Some(name)).unwrap();
        let sec = sym.section_index().unwrap();
        parsed.comdats().find(|c| c.sections().any(|s| s == sec))
    };
    assert!(find_comdat("export_fn").is_none());
    assert!(find_comdat("export_data").is_none());
    assert!(find_comdat("export_tls").is_none());
    assert_eq!(
        find_comdat("non_exported_fn").expect("non_exported_fn COMDAT").kind(),
        ComdatKind::NoDuplicates
    );

    // Control characters in dllexport symbol names must be rejected.
    for bad_name in ["bad\nexport", "bad\rexport"] {
        let mut bad_mod = ObjectModule::new(target);
        bad_mod
            .functions
            .push(make_fn(1, bad_name, Linkage::Global, vec![0xc3], None));
        bad_mod.dllexport_symbols.push(ObjSymbolId(1));
        let err = write_object(&target, &bad_mod, &opts).unwrap_err();
        assert!(
            err.to_string().contains("control characters"),
            "expected control characters error for {bad_name:?}, got {err}"
        );
    }
}

#[test]
fn local_used_retention_emits_unique_external_anchor_and_combines_drectve() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let opts = ObjectOptions {
        unwind_info: false,
        emit_per_symbol_comdats: true,
        debug_format: DebugFormat::None,
        ..ObjectOptions::default()
    };

    let build_mod = |payload: &[u8], extra_global: Option<&str>| {
        let mut m = ObjectModule::new(target);
        m.functions
            .push(make_fn(1, "used_local_fn", Linkage::Local, vec![0xc3], None));
        m.functions
            .push(make_fn(2, "exported_api", Linkage::Global, vec![0xc3], None));
        if let Some(name) = extra_global {
            m.functions
                .push(make_fn(3, name, Linkage::Global, vec![0xc3], None));
        }
        m.data.extend([
            make_data(10, "USED_GLOBAL_STATIC", Linkage::Global, SectionKind::Rodata, b"GLOB".to_vec()),
            make_data(11, "USED_LOCAL_STATIC", Linkage::Local, SectionKind::Rodata, payload.to_vec()),
        ]);
        m.retained_symbols
            .extend([ObjSymbolId(1), ObjSymbolId(10), ObjSymbolId(11)]);
        m.dllexport_symbols.push(ObjSymbolId(2));
        m
    };

    let mod_a = build_mod(b"PAYLOAD_ALPHA_01", None);
    let bytes_a1 = write_object(&target, &mod_a, &opts).expect("emit mod_a #1");
    let bytes_a2 = write_object(&target, &mod_a, &opts).expect("emit mod_a #2");
    assert_eq!(bytes_a1, bytes_a2, "local #[used] anchor emission must be deterministic");

    let parsed_a: CoffFile<'_> = CoffFile::parse(bytes_a1.as_slice()).expect("parse mod_a");
    let drectve_secs: Vec<_> = parsed_a
        .sections()
        .filter(|s| s.name().ok() == Some(".drectve"))
        .collect();
    assert_eq!(drectve_secs.len(), 1, "retained + dllexport must share one .drectve");
    let drectve_a = std::str::from_utf8(drectve_secs[0].data().unwrap()).unwrap();

    assert!(drectve_a.contains(" /INCLUDE:USED_GLOBAL_STATIC"), "got {drectve_a:?}");
    assert!(drectve_a.contains(" /EXPORT:exported_api"), "got {drectve_a:?}");
    assert!(!drectve_a.contains("USED_LOCAL_STATIC"), "raw local name must not appear: {drectve_a:?}");
    assert!(!drectve_a.contains("used_local_fn"), "raw local name must not appear: {drectve_a:?}");

    let extract_anchors = |drectve: &str| -> Vec<String> {
        drectve
            .split_ascii_whitespace()
            .filter_map(|tok| tok.strip_prefix("/INCLUDE:"))
            .filter(|name| name.starts_with("__wz_used_"))
            .map(str::to_owned)
            .collect()
    };
    let anchors_a = extract_anchors(drectve_a);
    assert_eq!(anchors_a.len(), 2, "expected 2 local #[used] anchors: {anchors_a:?}");

    let local_static = parsed_a
        .symbols()
        .find(|s| s.name().ok() == Some("USED_LOCAL_STATIC"))
        .expect("missing USED_LOCAL_STATIC");
    let local_fn = parsed_a
        .symbols()
        .find(|s| s.name().ok() == Some("used_local_fn"))
        .expect("missing used_local_fn");
    assert_eq!(local_static.coff_symbol().storage_class(), coff::IMAGE_SYM_CLASS_STATIC);
    assert_eq!(local_fn.coff_symbol().storage_class(), coff::IMAGE_SYM_CLASS_STATIC);

    let mut matched_static = false;
    let mut matched_fn = false;
    for anchor_name in &anchors_a {
        let sym = parsed_a
            .symbols()
            .find(|s| s.name().ok() == Some(anchor_name.as_str()))
            .unwrap_or_else(|| panic!("missing anchor symbol {anchor_name}"));
        assert_eq!(sym.coff_symbol().storage_class(), coff::IMAGE_SYM_CLASS_EXTERNAL);
        assert!(sym.is_global());
        assert!(sym.is_definition());
        if sym.section_index() == local_static.section_index()
            && sym.address() == local_static.address()
        {
            matched_static = true;
        }
        if sym.section_index() == local_fn.section_index() && sym.address() == local_fn.address() {
            matched_fn = true;
        }
    }
    assert!(matched_static, "no external anchor matched USED_LOCAL_STATIC placement");
    assert!(matched_fn, "no external anchor matched used_local_fn placement");

    // Different payload for the same local `#[used]` name must produce distinct anchors.
    let mod_b = build_mod(b"PAYLOAD_BETA__02", None);
    let bytes_b = write_object(&target, &mod_b, &opts).expect("emit mod_b");
    let parsed_b: CoffFile<'_> = CoffFile::parse(bytes_b.as_slice()).expect("parse mod_b");
    let drectve_b = std::str::from_utf8(parsed_b.section_by_name(".drectve").unwrap().data().unwrap()).unwrap();
    let anchors_b = extract_anchors(drectve_b);
    assert_eq!(anchors_b.len(), 2);
    for a in &anchors_a {
        assert!(
            !anchors_b.contains(a),
            "distinct CGU payloads collided on local anchor {a}: A={anchors_a:?}, B={anchors_b:?}"
        );
    }

    // Same payload with different CGU global symbols must also produce distinct anchors.
    let mod_c = build_mod(b"PAYLOAD_BETA__02", Some("cgu2_unique_global"));
    let bytes_c = write_object(&target, &mod_c, &opts).expect("emit mod_c");
    let parsed_c: CoffFile<'_> = CoffFile::parse(bytes_c.as_slice()).expect("parse mod_c");
    let drectve_c = std::str::from_utf8(parsed_c.section_by_name(".drectve").unwrap().data().unwrap()).unwrap();
    let anchors_c = extract_anchors(drectve_c);
    assert_eq!(anchors_c.len(), 2);
    for b in &anchors_b {
        assert!(
            !anchors_c.contains(b),
            "distinct CGU globals collided on local anchor {b}: B={anchors_b:?}, C={anchors_c:?}"
        );
    }
}

#[test]
fn coff_bigobj_handles_over_65279_sections_high_number_comdat_and_nreloc_ovfl() {
    const NUM_FUNCS: u32 = 65_560;
    const NUM_RELOCS: usize = 65_540; // >= 65_535 -> triggers IMAGE_SCN_LNK_NRELOC_OVFL

    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut module = ObjectModule::new(target);
    module.functions.reserve(NUM_FUNCS as usize);

    for i in 0..NUM_FUNCS {
        let name = format!("fn_{i:05}");
        let is_last = i + 1 == NUM_FUNCS;
        let bytes = if is_last {
            // sub rsp, 40; add rsp, 40; ret
            vec![0x48, 0x83, 0xec, 0x28, 0x48, 0x83, 0xc4, 0x28, 0xc3]
        } else {
            vec![0xc3]
        };
        let unwind = is_last.then(win64_alloc_unwind);
        module
            .functions
            .push(make_fn(i + 1, &name, Linkage::Global, bytes, unwind));
    }

    // Table with 65,540 Abs64 relocations (>= 65,535) referencing symbols across the BigObj,
    // including the final function living past section 65,536.
    let mut big_reloc_table = make_data(
        70_000,
        "big_reloc_table",
        Linkage::Global,
        SectionKind::Rodata,
        vec![0u8; NUM_RELOCS * 8],
    );
    big_reloc_table.relocs.reserve(NUM_RELOCS);
    for i in 0..NUM_RELOCS {
        let sym_id = if i + 1 == NUM_RELOCS {
            ObjSymbolId(NUM_FUNCS)
        } else {
            ObjSymbolId((i as u32) + 1)
        };
        big_reloc_table.relocs.push(Relocation {
            offset: (i * 8) as u32,
            symbol: sym_id,
            kind: RelocKind::Abs64,
            addend: 0,
        });
    }
    module.data.push(big_reloc_table);
    module.data.push(make_data(
        70_001,
        "BIG_USED_LOCAL",
        Linkage::Local,
        SectionKind::Rodata,
        b"BIGOBJ_LOCAL_USED".to_vec(),
    ));
    module.retained_symbols.push(ObjSymbolId(70_001));
    module.dllexport_symbols.push(ObjSymbolId(1));

    let opts = ObjectOptions {
        unwind_info: true,
        emit_per_symbol_comdats: true,
        debug_format: DebugFormat::None,
        ..ObjectOptions::default()
    };

    let bytes = write_object(&target, &module, &opts).expect("BigObj emission failed");
    let mut stream_cursor = Cursor::new(Vec::new());
    write_object_to(&target, &module, &opts, &mut stream_cursor).expect("BigObj stream failed");
    assert_eq!(
        stream_cursor.into_inner(),
        bytes,
        "write_object_to must be bit-identical to write_object for COFF BigObj"
    );

    // 1. Validate raw ANON_OBJECT_HEADER_BIGOBJ fields.
    assert!(bytes.len() >= 56);
    assert_eq!(u16::from_le_bytes([bytes[0], bytes[1]]), 0x0000); // Sig1
    assert_eq!(u16::from_le_bytes([bytes[2], bytes[3]]), 0xffff); // Sig2
    assert_eq!(u16::from_le_bytes([bytes[4], bytes[5]]), 2); // Version
    assert_eq!(
        u16::from_le_bytes([bytes[6], bytes[7]]),
        coff::IMAGE_FILE_MACHINE_AMD64
    );
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 0); // TimeDateStamp
    assert_eq!(
        &bytes[12..28],
        &[
            0xC7, 0xA1, 0xBA, 0xD1, 0xEE, 0xBA, 0xA9, 0x4B, 0xAF, 0x20, 0xFA, 0xF6, 0x6A, 0xA4,
            0xDC, 0xB8,
        ]
    );
    let hdr_num_sections = u32::from_le_bytes(bytes[44..48].try_into().unwrap());
    assert!(
        hdr_num_sections > 65_536,
        "expected > 65,536 sections in BigObj header, got {hdr_num_sections}"
    );

    // 2. Parse with `object::File::parse` -> must recognize `File::CoffBig`.
    let parsed = File::parse(bytes.as_slice()).expect("object::File::parse failed on BigObj");
    let File::CoffBig(ref big) = parsed else {
        panic!("expected File::CoffBig, got a different format");
    };
    assert_eq!(big.sections().count(), hdr_num_sections as usize);

    // 3. Verify final function lives past section 65,536 and its associative `.pdata$mn`
    //    records a 32-bit associative section index using `HighNumber >= 1`.
    let last_fn_name = format!("fn_{:05}", NUM_FUNCS - 1);
    let last_sym = big
        .symbols()
        .find(|s| s.name().ok() == Some(last_fn_name.as_str()))
        .expect("missing final BigObj function");
    let last_sec_idx = last_sym.section_index().expect("final function section");
    assert!(
        last_sec_idx.0 > 65_536,
        "expected final function section index > 65,536, got {}",
        last_sec_idx.0
    );

    let symtab = big.coff_symbol_table();
    let mut found_high_number_assoc = false;
    for (sym_idx, raw_sym) in symtab.iter() {
        if raw_sym.has_aux_section() {
            let aux = symtab.aux_section(sym_idx).expect("missing section aux");
            if aux.selection == coff::IMAGE_COMDAT_SELECT_ASSOCIATIVE {
                let lo = u32::from(aux.number.get(LittleEndian));
                let hi = u32::from(aux.high_number.get(LittleEndian));
                let full = lo | (hi << 16);
                if full as usize == last_sec_idx.0 {
                    assert!(hi >= 1, "expected HighNumber >= 1 for section {full}, got hi={hi}");
                    let assoc_sec_idx = raw_sym.section().expect("associative section index");
                    let assoc_name = big.section_by_index(assoc_sec_idx).unwrap().name().unwrap();
                    assert_eq!(assoc_name, ".pdata$mn");
                    let high_level_sym = big.symbol_by_index(sym_idx).unwrap();
                    assert_eq!(
                        high_level_sym.flags(),
                        SymbolFlags::CoffSection {
                            selection: coff::IMAGE_COMDAT_SELECT_ASSOCIATIVE,
                            associative_section: Some(last_sec_idx),
                        }
                    );
                    found_high_number_assoc = true;
                }
            }
        }
    }
    assert!(
        found_high_number_assoc,
        "missing associative .pdata$mn with HighNumber >= 1 targeting section {}",
        last_sec_idx.0
    );

    // 4. Verify `IMAGE_SCN_LNK_NRELOC_OVFL` on `big_reloc_table` with 65,540 relocations.
    let table_sym = big
        .symbols()
        .find(|s| s.name().ok() == Some("big_reloc_table"))
        .expect("missing big_reloc_table");
    let table_sec = big
        .section_by_index(table_sym.section_index().unwrap())
        .expect("missing big_reloc_table section");
    let raw_hdr = table_sec.coff_section();
    assert_ne!(
        raw_hdr.characteristics.get(LittleEndian) & coff::IMAGE_SCN_LNK_NRELOC_OVFL,
        0,
        "expected IMAGE_SCN_LNK_NRELOC_OVFL for >= 65535 relocations"
    );
    assert_eq!(raw_hdr.number_of_relocations.get(LittleEndian), 0xffff);
    let relocs: Vec<_> = table_sec.relocations().collect();
    assert_eq!(relocs.len(), NUM_RELOCS);
    let RelocationTarget::Symbol(first_target) = relocs[0].1.target() else {
        panic!("expected symbol target for first reloc");
    };
    assert_eq!(big.symbol_by_index(first_target).unwrap().name().unwrap(), "fn_00000");
    let RelocationTarget::Symbol(last_target) = relocs[NUM_RELOCS - 1].1.target() else {
        panic!("expected symbol target for last reloc");
    };
    assert_eq!(
        big.symbol_by_index(last_target).unwrap().name().unwrap(),
        last_fn_name
    );

    // 5. Verify `.drectve` in BigObj carries both `/EXPORT:` and local `#[used]` `/INCLUDE:`.
    let drectve = big.section_by_name(".drectve").expect("missing .drectve in BigObj");
    let drectve_str = std::str::from_utf8(drectve.data().unwrap()).unwrap();
    assert!(drectve_str.contains(" /EXPORT:fn_00000"), "got {drectve_str:?}");
    assert!(drectve_str.contains(" /INCLUDE:__wz_used_"), "got {drectve_str:?}");

    // 6. Verify AArch64 BigObj header (`IMAGE_FILE_MACHINE_ARM64`).
    let arm_target = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
    let mut arm_mod = ObjectModule::new(arm_target);
    arm_mod.functions.reserve(65_300);
    for i in 0..65_300u32 {
        let mut f = make_fn(
            i + 1,
            &format!("afn_{i:05}"),
            Linkage::Global,
            vec![0xc0, 0x03, 0x5f, 0xd6],
            None,
        );
        f.align = 4;
        arm_mod.functions.push(f);
    }
    let arm_opts = ObjectOptions {
        unwind_info: false,
        emit_per_symbol_comdats: true,
        debug_format: DebugFormat::None,
        ..ObjectOptions::default()
    };
    let arm_bytes = write_object(&arm_target, &arm_mod, &arm_opts).expect("ARM64 BigObj failed");
    assert_eq!(
        u16::from_le_bytes([arm_bytes[6], arm_bytes[7]]),
        coff::IMAGE_FILE_MACHINE_ARM64
    );
    let arm_parsed = File::parse(arm_bytes.as_slice()).expect("parse ARM64 BigObj");
    assert!(matches!(arm_parsed, File::CoffBig(_)));
    assert!(arm_parsed.sections().count() >= 65_300);
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
mod native_win64_link {
    use std::path::PathBuf;
    use std::process::Command;

    use super::*;

    struct TempDirGuard(PathBuf);

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn temp_dir_for(tag: &str) -> TempDirGuard {
        let dir = std::env::temp_dir().join(format!(
            "wz_obj_coff_m5a_{}_{}",
            std::process::id(),
            tag
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        TempDirGuard(dir)
    }

    fn find_msvc_link() -> PathBuf {
        if let Ok(out) = Command::new("link.exe").arg("/?").output() {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            if stdout.contains("Microsoft") || stderr.contains("Microsoft") {
                return PathBuf::from("link.exe");
            }
        }
        let vswhere = PathBuf::from(
            std::env::var_os("ProgramFiles(x86)")
                .unwrap_or_else(|| r"C:\Program Files (x86)".into()),
        )
        .join(r"Microsoft Visual Studio\Installer\vswhere.exe");
        if vswhere.exists()
            && let Ok(out) = Command::new(&vswhere)
                .args([
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ])
                .output()
            && out.status.success()
        {
            let install = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            let msvc_root = PathBuf::from(install).join(r"VC\Tools\MSVC");
            if let Ok(entries) = std::fs::read_dir(&msvc_root) {
                let mut candidates: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path().join(r"bin\Hostx64\x64\link.exe"))
                    .filter(|p| p.exists())
                    .collect();
                candidates.sort();
                if let Some(best) = candidates.pop() {
                    return best;
                }
            }
        }
        panic!("could not locate MSVC link.exe on PATH or via vswhere.exe");
    }

    #[test]
    fn native_msvc_link_retains_local_used_static_under_opt_ref() {
        let link = find_msvc_link();
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut module = ObjectModule::new(target);

        // Minimal entry point: `xor eax, eax; ret`.
        module.functions.push(make_fn(
            1,
            "my_entry",
            Linkage::Global,
            vec![0x31, 0xc0, 0xc3],
            None,
        ));
        // Unreferenced local `#[used]` static -> MUST survive `/OPT:REF`!
        let keep_magic = b"WZ_USED_SURVIVED";
        module.data.push(make_data(
            2,
            "LOCAL_USED_MARKER",
            Linkage::Local,
            SectionKind::Rodata,
            keep_magic.to_vec(),
        ));
        // Unreferenced non-used static in COMDAT -> MUST be stripped by `/OPT:REF`!
        let dead_magic = b"WZ_DEAD_STRIPPED";
        module.data.push(make_data(
            3,
            "DEAD_COMDAT_MARKER",
            Linkage::Global,
            SectionKind::Rodata,
            dead_magic.to_vec(),
        ));
        module.retained_symbols.push(ObjSymbolId(2));

        let opts = ObjectOptions {
            unwind_info: false,
            emit_per_symbol_comdats: true,
            debug_format: DebugFormat::None,
            ..ObjectOptions::default()
        };
        let obj_bytes = write_object(&target, &module, &opts).expect("emit COFF obj");

        let dir = temp_dir_for("local_used_opt_ref");
        let obj_path = dir.0.join("used.obj");
        let exe_path = dir.0.join("used.exe");
        std::fs::write(&obj_path, &obj_bytes).expect("write .obj");

        let out = Command::new(&link)
            .args([
                "/NOLOGO",
                "/NODEFAULTLIB",
                "/SUBSYSTEM:CONSOLE",
                "/ENTRY:my_entry",
                "/OPT:REF",
                "/INCREMENTAL:NO",
            ])
            .arg(format!("/OUT:{}", exe_path.display()))
            .arg(&obj_path)
            .output()
            .expect("invoke MSVC link.exe");
        assert!(
            out.status.success(),
            "link.exe failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );

        let exe_bytes = std::fs::read(&exe_path).expect("read linked .exe");
        assert!(
            exe_bytes.windows(keep_magic.len()).any(|w| w == keep_magic),
            "local #[used] payload was stripped by link.exe /OPT:REF!"
        );
        assert!(
            !exe_bytes.windows(dead_magic.len()).any(|w| w == dead_magic),
            "expected unreferenced COMDAT payload to be stripped by /OPT:REF"
        );
    }

    #[test]
    fn native_msvc_link_dll_exports_function_and_data() {
        let link = find_msvc_link();
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut module = ObjectModule::new(target);

        module.functions.extend([
            // `lea eax, [rcx + rdx]; ret`
            make_fn(1, "wz_export_fn", Linkage::Global, vec![0x8d, 0x04, 0x11, 0xc3], None),
            make_fn(3, "internal_only_fn", Linkage::Global, vec![0xc3], None),
        ]);
        module.data.push(make_data(
            2,
            "wz_export_data",
            Linkage::Global,
            SectionKind::Rodata,
            0xcafe_babe_u32.to_le_bytes().to_vec(),
        ));
        module
            .dllexport_symbols
            .extend([ObjSymbolId(1), ObjSymbolId(2)]);

        let opts = ObjectOptions {
            unwind_info: false,
            emit_per_symbol_comdats: true,
            debug_format: DebugFormat::None,
            ..ObjectOptions::default()
        };
        let obj_bytes = write_object(&target, &module, &opts).expect("emit DLL COFF obj");

        let dir = temp_dir_for("dll_exports");
        let obj_path = dir.0.join("exports.obj");
        let dll_path = dir.0.join("exports.dll");
        std::fs::write(&obj_path, &obj_bytes).expect("write .obj");

        let out = Command::new(&link)
            .args([
                "/NOLOGO",
                "/DLL",
                "/NOENTRY",
                "/NODEFAULTLIB",
                "/OPT:REF",
                "/INCREMENTAL:NO",
            ])
            .arg(format!("/OUT:{}", dll_path.display()))
            .arg(&obj_path)
            .output()
            .expect("invoke MSVC link.exe /DLL");
        assert!(
            out.status.success(),
            "link.exe /DLL failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );

        let dll_bytes = std::fs::read(&dll_path).expect("read linked .dll");
        let pe = File::parse(dll_bytes.as_slice()).expect("parse PE64 DLL");
        let export_names: Vec<&[u8]> = pe
            .exports()
            .expect("read PE export table")
            .into_iter()
            .map(|e| e.name())
            .collect();
        assert!(
            export_names.contains(&b"wz_export_fn".as_slice()),
            "missing wz_export_fn in PE exports: {export_names:?}"
        );
        assert!(
            export_names.contains(&b"wz_export_data".as_slice()),
            "missing wz_export_data in PE exports: {export_names:?}"
        );
        assert!(
            !export_names.contains(&b"internal_only_fn".as_slice()),
            "unexpected internal_only_fn in PE exports: {export_names:?}"
        );
    }

    #[test]
    fn native_msvc_link_accepts_real_coff_bigobj() {
        let link = find_msvc_link();
        const NUM_FUNCS: u32 = 65_550;

        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut module = ObjectModule::new(target);
        module.functions.reserve(NUM_FUNCS as usize);

        // Entry point `bigobj_entry` calls the final function `fn_65549` (past section 65,536).
        let mut entry = make_fn(
            1,
            "bigobj_entry",
            Linkage::Global,
            // sub rsp, 40; call rel32; add rsp, 40; ret
            vec![
                0x48, 0x83, 0xec, 0x28, 0xe8, 0, 0, 0, 0, 0x48, 0x83, 0xc4, 0x28, 0xc3,
            ],
            Some(win64_alloc_unwind()),
        );
        entry.relocs.push(Relocation {
            offset: 5,
            symbol: ObjSymbolId(NUM_FUNCS),
            kind: RelocKind::CallRel32,
            addend: 0,
        });
        module.functions.push(entry);

        for i in 1..(NUM_FUNCS - 1) {
            module.functions.push(make_fn(
                i + 1,
                &format!("fn_{i:05}"),
                Linkage::Global,
                vec![0xc3],
                None,
            ));
        }

        // Distinctive machine code for final function past section 65,536, with Win64 unwind
        // so its associative `.pdata$mn` uses `HighNumber >= 1`.
        let high_fn_code = vec![
            0x48, 0x83, 0xec, 0x28, 0xb8, 0x78, 0x56, 0x34, 0x12, 0x48, 0x83, 0xc4, 0x28, 0xc3,
        ];
        module.functions.push(make_fn(
            NUM_FUNCS,
            &format!("fn_{:05}", NUM_FUNCS - 1),
            Linkage::Global,
            high_fn_code.clone(),
            Some(win64_alloc_unwind()),
        ));

        let opts = ObjectOptions {
            unwind_info: true,
            emit_per_symbol_comdats: true,
            debug_format: DebugFormat::None,
            ..ObjectOptions::default()
        };
        let obj_bytes = write_object(&target, &module, &opts).expect("emit BigObj for link.exe");
        assert_eq!(&obj_bytes[0..4], &[0x00, 0x00, 0xff, 0xff]);
        assert_eq!(&obj_bytes[12..28], &coff::ANON_OBJECT_HEADER_BIGOBJ_CLASS_ID.0);

        let dir = temp_dir_for("bigobj_link");
        let obj_path = dir.0.join("bigobj.obj");
        let exe_path = dir.0.join("bigobj.exe");
        std::fs::write(&obj_path, &obj_bytes).expect("write bigobj.obj");

        let out = Command::new(&link)
            .args([
                "/NOLOGO",
                "/NODEFAULTLIB",
                "/SUBSYSTEM:CONSOLE",
                "/ENTRY:bigobj_entry",
                "/OPT:REF",
                "/INCREMENTAL:NO",
            ])
            .arg(format!("/OUT:{}", exe_path.display()))
            .arg(&obj_path)
            .output()
            .expect("invoke MSVC link.exe on BigObj");
        assert!(
            out.status.success(),
            "MSVC link.exe rejected COFF BigObj:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );

        let exe_bytes = std::fs::read(&exe_path).expect("read linked bigobj.exe");
        let pe = File::parse(exe_bytes.as_slice()).expect("parse PE64 from BigObj");
        let text = pe.section_by_name(".text").expect("missing .text in PE64");
        assert!(
            text.data()
                .unwrap()
                .windows(high_fn_code.len())
                .any(|w| w == high_fn_code.as_slice()),
            "expected high-section function code in linked PE64 .text"
        );
        let pdata = pe
            .section_by_name(".pdata")
            .expect("missing .pdata in linked PE64 from BigObj HighNumber COMDAT");
        assert!(
            pdata.data().unwrap().len() >= 24,
            "expected >= 2 RUNTIME_FUNCTION entries (entry + high-section fn), got {} bytes",
            pdata.data().unwrap().len()
        );
    }
}
