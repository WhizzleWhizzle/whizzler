//! Regression tests for PE/COFF `Linkage::Weak` COMDAT selection (`IMAGE_COMDAT_SELECT_ANY`).
//!
//! In PE/COFF, defined weak functions and globals must be emitted in COMDAT sections with
//! `IMAGE_COMDAT_SELECT_ANY` (selection = 2) rather than `IMAGE_COMDAT_SELECT_NODUPLICATES` (1)
//! or `IMAGE_SYM_CLASS_WEAK_EXTERNAL`, regardless of `emit_per_symbol_comdats` and even when
//! callers leave `comdat: None`. Strong (`Linkage::Global`) symbols under
//! `emit_per_symbol_comdats = true` must continue using `IMAGE_COMDAT_SELECT_NODUPLICATES` (1).

use object::pe as coff;
use object::read::coff::{CoffFile, ImageSymbol};
use object::{
    ComdatKind, LittleEndian, Object, ObjectComdat, ObjectSection, ObjectSymbol, SectionFlags,
    SectionIndex, SymbolFlags,
};
use wz_obj::{
    DataObject, DebugFormat, DefinedFunction, Linkage, MSVC_EH_MAGIC_NUMBER, MsvcSehFuncInfo,
    MsvcUnwindMapEntry, ObjSymbolId, ObjectModule, ObjectOptions, RelocKind, Relocation,
    SectionKind, SymbolDecl, SymbolKind, UnwindRecord, Visibility, Win64UnwindCode,
    WinArm64UnwindData, write_object,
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
    zero_fill_len: u64,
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
        zero_fill_len,
        align: 8,
        relocs: Vec::new(),
        address_significant: false,
        comdat: None,
        section_override: None,
    }
}

fn win64_plain_unwind() -> UnwindRecord {
    UnwindRecord::Win64Unwind {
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
        chained_parent: None,
    }
}

fn win64_seh_unwind(handler_id: ObjSymbolId, dtor_id: Option<ObjSymbolId>) -> UnwindRecord {
    let unwind_map = dtor_id
        .map(|id| {
            vec![MsvcUnwindMapEntry {
                to_state: -1,
                action: Some(id),
            }]
        })
        .unwrap_or_default();
    UnwindRecord::Win64Unwind {
        begin_offset: 0, prolog_size: 4,
        frame_reg: 5,
        frame_offset: 0,
        codes: vec![Win64UnwindCode::AllocSmall {
            prolog_offset: 4,
            size: 40,
        }],
        handler: Some(handler_id),
        eh_handler: true,
        unwind_handler: true,
        seh_func_info: Some(MsvcSehFuncInfo {
            magic_number: MSVC_EH_MAGIC_NUMBER,
            max_state: i32::from(!unwind_map.is_empty()),
            unwind_map,
            try_blocks: Vec::new(),
            ip_to_state: Vec::new(),
            disp_unwind_help: 0,
            eh_flags: 1,
        }),
        chained_parent: None,
    }
}

/// Extracts `(selection, associative_section_1based, check_sum)` from a section's raw
/// COFF auxiliary section definition symbol, and verifies consistency with `SymbolFlags::CoffSection`.
fn section_aux_info(parsed: &CoffFile<'_>, sec_idx: SectionIndex) -> Option<(u8, u16, u32)> {
    let symtab = parsed.coff_symbol_table();
    let raw_hit = symtab.iter().find_map(|(sym_idx, raw_sym)| {
        if raw_sym.has_aux_section() && raw_sym.section() == Some(sec_idx) {
            let aux = symtab
                .aux_section(sym_idx)
                .expect("section symbol missing ImageAuxSymbolSection");
            Some((
                aux.selection,
                aux.number.get(LittleEndian),
                aux.check_sum.get(LittleEndian),
            ))
        } else {
            None
        }
    });

    if let Some((selection, number, _)) = raw_hit {
        let high_level = parsed.symbols().find_map(|sym| {
            if sym.section_index() == Some(sec_idx) && sym.coff_symbol().has_aux_section() {
                Some(sym.flags())
            } else {
                None
            }
        });
        let expected_assoc = (number != 0).then_some(SectionIndex(usize::from(number)));
        assert_eq!(
            high_level,
            Some(SymbolFlags::CoffSection {
                selection,
                associative_section: expected_assoc,
            })
        );
    }

    raw_hit
}

fn section_characteristics(parsed: &CoffFile<'_>, sec_idx: SectionIndex) -> u32 {
    let sec = parsed.section_by_index(sec_idx).expect("missing section");
    let SectionFlags::Coff { characteristics } = sec.flags() else {
        panic!("expected COFF section flags");
    };
    characteristics
}

fn find_comdat_of<'data, 'file>(
    parsed: &'file CoffFile<'data>,
    sym_name: &str,
) -> Option<object::read::coff::CoffComdat<'data, 'file>> {
    let sym = parsed
        .symbols()
        .find(|s| s.name().ok() == Some(sym_name))
        .unwrap_or_else(|| panic!("missing symbol {sym_name}"));
    let sec_idx = sym.section_index()?;
    parsed.comdats().find(|c| c.sections().any(|s| s == sec_idx))
}

#[test]
fn weak_function_without_explicit_comdat_gets_select_any_and_associative_unwind() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();

    for emit_per_symbol_comdats in [false, true] {
        let mut module = ObjectModule::new(target);
        module.extern_symbols.extend([
            make_sym(900, "__CxxFrameHandler3", Linkage::External, SymbolKind::Function),
            make_sym(901, "ext_weak_sym", Linkage::ExternalWeak, SymbolKind::Function),
        ]);

        // Outlined SEH destructor funclet whose `?` name sorts before `weak_seh_fn`.
        let dtor = make_fn(
            1,
            "?dtor$0@0@weak_seh_fn",
            Linkage::Local,
            vec![0xc3; 8],
            Some(win64_plain_unwind()),
        );
        // Weak function with SEH unwind (triggers associative `.pdata` + `.xdata` + funclet).
        let weak_seh = make_fn(
            2,
            "weak_seh_fn",
            Linkage::Weak,
            vec![0x90; 16],
            Some(win64_seh_unwind(ObjSymbolId(900), Some(ObjSymbolId(1)))),
        );
        // Weak function with plain Win64 unwind (associative `.pdata`, shared `.xdata`).
        let weak_plain = make_fn(
            3,
            "weak_plain_fn",
            Linkage::Weak,
            vec![0xc3; 8],
            Some(win64_plain_unwind()),
        );
        // Strong global function with plain Win64 unwind (`NoDuplicates` iff per-symbol COMDATs).
        let strong_global = make_fn(
            4,
            "strong_global_fn",
            Linkage::Global,
            vec![0xc3; 8],
            Some(win64_plain_unwind()),
        );

        module
            .functions
            .extend([dtor, weak_seh, weak_plain, strong_global]);

        let opts = ObjectOptions {
            unwind_info: true,
            emit_per_symbol_comdats,
            debug_format: DebugFormat::None,
            ..ObjectOptions::default()
        };
        let bytes = write_object(&target, &module, &opts).expect("COFF emit failed");
        let parsed: CoffFile<'_> = CoffFile::parse(bytes.as_slice()).expect("COFF parse failed");

        // 1. `weak_seh_fn`: defined EXTERNAL symbol in `.text$mn` with `IMAGE_COMDAT_SELECT_ANY` (2),
        //    plus associative `.pdata$mn`, `.xdata`, and funclet `.text$mn`/`.pdata$mn` (selection = 5).
        let weak_seh_sym = parsed
            .symbols()
            .find(|s| s.name().ok() == Some("weak_seh_fn"))
            .expect("missing weak_seh_fn");
        assert_eq!(
            weak_seh_sym.coff_symbol().storage_class(),
            coff::IMAGE_SYM_CLASS_EXTERNAL,
            "emit_per_symbol_comdats={emit_per_symbol_comdats}: defined weak function must not use WEAK_EXTERNAL"
        );
        assert!(!weak_seh_sym.is_weak());
        assert!(weak_seh_sym.is_definition());
        let weak_seh_sec = weak_seh_sym.section_index().expect("weak_seh_fn section");
        assert_ne!(
            section_characteristics(&parsed, weak_seh_sec) & coff::IMAGE_SCN_LNK_COMDAT,
            0
        );
        let (sel, assoc, _) =
            section_aux_info(&parsed, weak_seh_sec).expect("weak_seh_fn section aux");
        assert_eq!(
            sel,
            coff::IMAGE_COMDAT_SELECT_ANY,
            "emit_per_symbol_comdats={emit_per_symbol_comdats}: weak_seh_fn must use IMAGE_COMDAT_SELECT_ANY (2)"
        );
        assert_eq!(assoc, 0);

        let weak_seh_comdat = find_comdat_of(&parsed, "weak_seh_fn").expect("weak_seh_fn COMDAT");
        assert_eq!(weak_seh_comdat.kind(), ComdatKind::Any);
        assert_eq!(weak_seh_comdat.name().unwrap(), "weak_seh_fn");

        let mut pdata_count = 0usize;
        let mut xdata_count = 0usize;
        let mut assoc_text_count = 0usize;
        for sec_idx in weak_seh_comdat.sections() {
            let name = parsed.section_by_index(sec_idx).unwrap().name().unwrap();
            assert_ne!(
                section_characteristics(&parsed, sec_idx) & coff::IMAGE_SCN_LNK_COMDAT,
                0
            );
            if sec_idx == weak_seh_sec {
                continue;
            }
            let (s_sel, s_assoc, _) =
                section_aux_info(&parsed, sec_idx).expect("associative section aux");
            assert_eq!(
                s_sel,
                coff::IMAGE_COMDAT_SELECT_ASSOCIATIVE,
                "emit_per_symbol_comdats={emit_per_symbol_comdats}: {name} must be IMAGE_COMDAT_SELECT_ASSOCIATIVE (5)"
            );
            assert_eq!(usize::from(s_assoc), weak_seh_sec.0);
            if name.starts_with(".pdata") {
                pdata_count += 1;
            } else if name == ".xdata" {
                xdata_count += 1;
            } else if name.starts_with(".text") {
                assoc_text_count += 1;
            }
        }
        assert_eq!(pdata_count, 2, "expected associative .pdata for weak parent and funclet");
        assert_eq!(xdata_count, 1, "expected associative .xdata for weak SEH group");
        assert_eq!(assoc_text_count, 1, "expected associative .text for SEH funclet");
        assert_eq!(
            find_comdat_of(&parsed, "?dtor$0@0@weak_seh_fn")
                .expect("funclet COMDAT")
                .name()
                .unwrap(),
            "weak_seh_fn"
        );

        // 2. `weak_plain_fn`: `IMAGE_COMDAT_SELECT_ANY` (2) + associative `.pdata$mn` (5).
        let weak_plain_sym = parsed
            .symbols()
            .find(|s| s.name().ok() == Some("weak_plain_fn"))
            .expect("missing weak_plain_fn");
        assert_eq!(
            weak_plain_sym.coff_symbol().storage_class(),
            coff::IMAGE_SYM_CLASS_EXTERNAL
        );
        let weak_plain_sec = weak_plain_sym.section_index().expect("weak_plain_fn section");
        let (plain_sel, plain_assoc, _) =
            section_aux_info(&parsed, weak_plain_sec).expect("weak_plain_fn section aux");
        assert_eq!(plain_sel, coff::IMAGE_COMDAT_SELECT_ANY);
        assert_eq!(plain_assoc, 0);

        let weak_plain_comdat =
            find_comdat_of(&parsed, "weak_plain_fn").expect("weak_plain_fn COMDAT");
        assert_eq!(weak_plain_comdat.kind(), ComdatKind::Any);
        let plain_pdata_secs: Vec<_> = weak_plain_comdat
            .sections()
            .filter(|&s| s != weak_plain_sec)
            .collect();
        assert_eq!(plain_pdata_secs.len(), 1);
        let pdata_sec = plain_pdata_secs[0];
        assert_eq!(
            parsed.section_by_index(pdata_sec).unwrap().name().unwrap(),
            ".pdata$mn"
        );
        let (pdata_sel, pdata_assoc, _) =
            section_aux_info(&parsed, pdata_sec).expect("weak_plain_fn .pdata aux");
        assert_eq!(pdata_sel, coff::IMAGE_COMDAT_SELECT_ASSOCIATIVE);
        assert_eq!(usize::from(pdata_assoc), weak_plain_sec.0);

        // 3. `strong_global_fn`: `IMAGE_COMDAT_SELECT_NODUPLICATES` (1) when
        //    `emit_per_symbol_comdats = true`, or plain non-COMDAT `.text` when `false`.
        let strong_sym = parsed
            .symbols()
            .find(|s| s.name().ok() == Some("strong_global_fn"))
            .expect("missing strong_global_fn");
        let strong_sec = strong_sym.section_index().expect("strong_global_fn section");
        if emit_per_symbol_comdats {
            let (strong_sel, _, _) =
                section_aux_info(&parsed, strong_sec).expect("strong_global_fn section aux");
            assert_eq!(strong_sel, coff::IMAGE_COMDAT_SELECT_NODUPLICATES);
            let strong_comdat =
                find_comdat_of(&parsed, "strong_global_fn").expect("strong_global_fn COMDAT");
            assert_eq!(strong_comdat.kind(), ComdatKind::NoDuplicates);
        } else {
            assert!(find_comdat_of(&parsed, "strong_global_fn").is_none());
            assert_eq!(
                section_characteristics(&parsed, strong_sec) & coff::IMAGE_SCN_LNK_COMDAT,
                0
            );
        }

        // 4. Undefined `ExternalWeak` declarations still use `IMAGE_SYM_CLASS_WEAK_EXTERNAL`.
        let ext_weak = parsed
            .symbols()
            .find(|s| s.name().ok() == Some("ext_weak_sym"))
            .expect("missing ext_weak_sym");
        assert_eq!(
            ext_weak.coff_symbol().storage_class(),
            coff::IMAGE_SYM_CLASS_WEAK_EXTERNAL
        );
        assert!(ext_weak.is_weak());
    }
}

#[test]
fn weak_data_globals_without_explicit_comdat_get_select_any() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();

    for emit_per_symbol_comdats in [false, true] {
        let mut module = ObjectModule::new(target);
        module.data.extend([
            make_data(1, "weak_ro", Linkage::Weak, SectionKind::Rodata, vec![0x11; 8], 0),
            make_data(2, "weak_rw", Linkage::Weak, SectionKind::Data, vec![0x22; 8], 0),
            make_data(3, "weak_bss", Linkage::Weak, SectionKind::Bss, Vec::new(), 32),
            make_data(4, "weak_tls", Linkage::Weak, SectionKind::TlsData, vec![0x33; 8], 0),
            make_data(
                5,
                "weak_custom",
                Linkage::Weak,
                SectionKind::Custom(".myweak".to_owned()),
                vec![0x44; 8],
                0,
            ),
            make_data(6, "strong_ro", Linkage::Global, SectionKind::Rodata, vec![0x55; 8], 0),
        ]);

        let opts = ObjectOptions {
            emit_per_symbol_comdats,
            debug_format: DebugFormat::None,
            ..ObjectOptions::default()
        };
        let bytes = write_object(&target, &module, &opts).expect("COFF emit failed");
        let parsed: CoffFile<'_> = CoffFile::parse(bytes.as_slice()).expect("COFF parse failed");

        for (name, expected_sec) in [
            ("weak_ro", ".rdata$r"),
            ("weak_rw", ".data$r"),
            ("weak_bss", ".bss$r"),
            ("weak_tls", ".tls$"),
            ("weak_custom", ".myweak"),
        ] {
            let sym = parsed
                .symbols()
                .find(|s| s.name().ok() == Some(name))
                .unwrap_or_else(|| panic!("missing symbol {name}"));
            assert_eq!(
                sym.coff_symbol().storage_class(),
                coff::IMAGE_SYM_CLASS_EXTERNAL,
                "{name} must be EXTERNAL in a COMDAT section, not WEAK_EXTERNAL"
            );
            assert!(!sym.is_weak(), "{name} must not be WEAK_EXTERNAL");
            let sec_idx = sym.section_index().expect("weak data section");
            assert_eq!(
                parsed.section_by_index(sec_idx).unwrap().name().unwrap(),
                expected_sec
            );
            assert_ne!(
                section_characteristics(&parsed, sec_idx) & coff::IMAGE_SCN_LNK_COMDAT,
                0
            );
            let (sel, assoc, _) = section_aux_info(&parsed, sec_idx).expect("weak data aux");
            assert_eq!(
                sel,
                coff::IMAGE_COMDAT_SELECT_ANY,
                "emit_per_symbol_comdats={emit_per_symbol_comdats}: {name} must use IMAGE_COMDAT_SELECT_ANY (2)"
            );
            assert_eq!(assoc, 0);
            let comdat = find_comdat_of(&parsed, name).expect("weak data COMDAT");
            assert_eq!(comdat.kind(), ComdatKind::Any);
            assert_eq!(comdat.name().unwrap(), name);
        }

        let strong_sym = parsed
            .symbols()
            .find(|s| s.name().ok() == Some("strong_ro"))
            .expect("missing strong_ro");
        let strong_sec = strong_sym.section_index().expect("strong_ro section");
        if emit_per_symbol_comdats {
            let (sel, _, _) = section_aux_info(&parsed, strong_sec).expect("strong_ro aux");
            assert_eq!(sel, coff::IMAGE_COMDAT_SELECT_NODUPLICATES);
            assert_eq!(
                find_comdat_of(&parsed, "strong_ro").unwrap().kind(),
                ComdatKind::NoDuplicates
            );
        } else {
            assert!(find_comdat_of(&parsed, "strong_ro").is_none());
        }
    }
}

#[test]
fn two_coff_objects_defining_same_weak_function_have_compatible_select_any_comdats() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let shared_body = vec![0x48, 0x83, 0xec, 0x28, 0xb8, 0x2a, 0x00, 0x00, 0x00, 0x48, 0x83, 0xc4, 0x28, 0xc3, 0x90, 0x90];
    let shared_data_bytes = 0xdead_beef_cafe_babe_u64.to_le_bytes().to_vec();

    let build_cgu = |entry_name: &str, emit_per_symbol_comdats: bool| -> Vec<u8> {
        let mut module = ObjectModule::new(target);
        module.extern_symbols.push(make_sym(
            900,
            "__CxxFrameHandler3",
            Linkage::External,
            SymbolKind::Function,
        ));

        let mut entry = make_fn(
            1,
            entry_name,
            Linkage::Global,
            vec![
                0xe8, 0, 0, 0, 0, 0x48, 0x8b, 0x05, 0, 0, 0, 0, 0xc3, 0x90, 0x90, 0x90,
            ],
            Some(win64_plain_unwind()),
        );
        entry.relocs.extend([
            Relocation {
                offset: 1,
                symbol: ObjSymbolId(2),
                kind: RelocKind::CallRel32,
                addend: 0,
            },
            Relocation {
                offset: 8,
                symbol: ObjSymbolId(10),
                kind: RelocKind::CoffRel32,
                addend: 0,
            },
        ]);

        let shared_weak_fn = make_fn(
            2,
            "shared_generic_fn",
            Linkage::Weak,
            shared_body.clone(),
            Some(win64_seh_unwind(ObjSymbolId(900), None)),
        );
        let shared_weak_data = make_data(
            10,
            "shared_weak_global",
            Linkage::Weak,
            SectionKind::Rodata,
            shared_data_bytes.clone(),
            0,
        );

        module.functions.extend([entry, shared_weak_fn]);
        module.data.push(shared_weak_data);

        let opts = ObjectOptions {
            unwind_info: true,
            emit_per_symbol_comdats,
            debug_format: DebugFormat::None,
            ..ObjectOptions::default()
        };
        write_object(&target, &module, &opts).expect("COFF CGU emit failed")
    };

    for emit_per_symbol_comdats in [false, true] {
        let obj0_bytes = build_cgu("cgu0_entry", emit_per_symbol_comdats);
        let obj1_bytes = build_cgu("cgu1_entry", emit_per_symbol_comdats);
        let obj0: CoffFile<'_> = CoffFile::parse(obj0_bytes.as_slice()).expect("parse obj0");
        let obj1: CoffFile<'_> = CoffFile::parse(obj1_bytes.as_slice()).expect("parse obj1");

        for sym_name in ["shared_generic_fn", "shared_weak_global"] {
            let s0 = obj0.symbols().find(|s| s.name().ok() == Some(sym_name)).unwrap();
            let s1 = obj1.symbols().find(|s| s.name().ok() == Some(sym_name)).unwrap();
            assert_eq!(s0.coff_symbol().storage_class(), coff::IMAGE_SYM_CLASS_EXTERNAL);
            assert_eq!(s1.coff_symbol().storage_class(), coff::IMAGE_SYM_CLASS_EXTERNAL);

            let sec0 = s0.section_index().unwrap();
            let sec1 = s1.section_index().unwrap();
            let (sel0, assoc0, csum0) = section_aux_info(&obj0, sec0).unwrap();
            let (sel1, assoc1, csum1) = section_aux_info(&obj1, sec1).unwrap();
            assert_eq!(sel0, coff::IMAGE_COMDAT_SELECT_ANY);
            assert_eq!(sel1, coff::IMAGE_COMDAT_SELECT_ANY);
            assert_eq!(assoc0, 0);
            assert_eq!(assoc1, 0);
            assert_eq!(csum0, csum1, "matching COMDAT payloads must have identical checksums");
            assert_eq!(
                section_characteristics(&obj0, sec0),
                section_characteristics(&obj1, sec1)
            );
            assert_eq!(
                obj0.section_by_index(sec0).unwrap().name().unwrap(),
                obj1.section_by_index(sec1).unwrap().name().unwrap()
            );
            assert_eq!(
                obj0.section_by_index(sec0).unwrap().data().unwrap(),
                obj1.section_by_index(sec1).unwrap().data().unwrap()
            );

            let c0 = find_comdat_of(&obj0, sym_name).unwrap();
            let c1 = find_comdat_of(&obj1, sym_name).unwrap();
            assert_eq!(c0.kind(), ComdatKind::Any);
            assert_eq!(c1.kind(), ComdatKind::Any);
            assert_eq!(c0.name().unwrap(), sym_name);
            assert_eq!(c1.name().unwrap(), sym_name);
        }

        // Verify both CGUs bind associative `.pdata$mn` and `.xdata` to their own `.text$mn`.
        for obj in [&obj0, &obj1] {
            let fn_sec = obj
                .symbols()
                .find(|s| s.name().ok() == Some("shared_generic_fn"))
                .unwrap()
                .section_index()
                .unwrap();
            let comdat = find_comdat_of(obj, "shared_generic_fn").unwrap();
            let mut assoc_names = Vec::new();
            for sec_idx in comdat.sections() {
                if sec_idx == fn_sec {
                    continue;
                }
                let (sel, assoc, _) = section_aux_info(obj, sec_idx).unwrap();
                assert_eq!(sel, coff::IMAGE_COMDAT_SELECT_ASSOCIATIVE);
                assert_eq!(usize::from(assoc), fn_sec.0);
                assoc_names.push(obj.section_by_index(sec_idx).unwrap().name().unwrap().to_owned());
            }
            assoc_names.sort();
            assert_eq!(assoc_names, vec![".pdata$mn".to_owned(), ".xdata".to_owned()]);
        }
    }
}

#[test]
fn weak_arm64_coff_function_without_explicit_comdat_gets_select_any_and_associative_unwind() {
    let target = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();

    for emit_per_symbol_comdats in [false, true] {
        let mut module = ObjectModule::new(target);
        module.extern_symbols.push(make_sym(
            900,
            "__CxxFrameHandler3",
            Linkage::External,
            SymbolKind::Function,
        ));

        let arm64_unwind = UnwindRecord::WinArm64Unwind {
            packed_or_xdata: WinArm64UnwindData::Extended {
                epilog_in_header: true,
                epilog_scopes: Vec::new(),
                unwind_codes: vec![0xe4],
            },
            handler: Some(ObjSymbolId(900)),
            seh_func_info: None,
        };
        let mut weak_fn = make_fn(
            1,
            "weak_arm64_fn",
            Linkage::Weak,
            vec![0xc0, 0x03, 0x5f, 0xd6, 0xc0, 0x03, 0x5f, 0xd6],
            Some(arm64_unwind),
        );
        weak_fn.align = 4;

        let mut strong_fn = make_fn(
            2,
            "strong_arm64_fn",
            Linkage::Global,
            vec![0xc0, 0x03, 0x5f, 0xd6],
            None,
        );
        strong_fn.align = 4;

        module.functions.extend([weak_fn, strong_fn]);

        let opts = ObjectOptions {
            unwind_info: true,
            emit_per_symbol_comdats,
            debug_format: DebugFormat::None,
            ..ObjectOptions::default()
        };
        let bytes = write_object(&target, &module, &opts).expect("ARM64 COFF emit failed");
        let parsed: CoffFile<'_> = CoffFile::parse(bytes.as_slice()).expect("ARM64 COFF parse failed");

        let weak_sec = parsed
            .symbols()
            .find(|s| s.name().ok() == Some("weak_arm64_fn"))
            .unwrap()
            .section_index()
            .unwrap();
        let (sel, assoc, _) = section_aux_info(&parsed, weak_sec).unwrap();
        assert_eq!(sel, coff::IMAGE_COMDAT_SELECT_ANY);
        assert_eq!(assoc, 0);

        let weak_comdat = find_comdat_of(&parsed, "weak_arm64_fn").unwrap();
        assert_eq!(weak_comdat.kind(), ComdatKind::Any);
        let mut assoc_names = Vec::new();
        for sec_idx in weak_comdat.sections() {
            if sec_idx == weak_sec {
                continue;
            }
            let (s_sel, s_assoc, _) = section_aux_info(&parsed, sec_idx).unwrap();
            assert_eq!(s_sel, coff::IMAGE_COMDAT_SELECT_ASSOCIATIVE);
            assert_eq!(usize::from(s_assoc), weak_sec.0);
            assoc_names.push(parsed.section_by_index(sec_idx).unwrap().name().unwrap().to_owned());
        }
        assoc_names.sort();
        assert_eq!(assoc_names, vec![".pdata$mn".to_owned(), ".xdata".to_owned()]);

        if emit_per_symbol_comdats {
            let strong_sec = parsed
                .symbols()
                .find(|s| s.name().ok() == Some("strong_arm64_fn"))
                .unwrap()
                .section_index()
                .unwrap();
            let (s_sel, _, _) = section_aux_info(&parsed, strong_sec).unwrap();
            assert_eq!(s_sel, coff::IMAGE_COMDAT_SELECT_NODUPLICATES);
        }
    }
}
