//! Regression tests covering every defect identified during Wave 1C verification
//! of `wz-obj` (Defects 1 through 13).

use object::macho;
use object::pe as coff;
use object::{
    File, Object, ObjectSection, ObjectSymbol, RelocationFlags, RelocationTarget, SectionFlags,
};
use wz_obj::{
    CfiOp, DEBUG_S_SYMBOLS, DataObject, DebugBaseEncoding, DebugEnumVariant, DebugFile,
    DebugFormat, DebugInfo, DebugLocation, DebugMember, DebugType, DebugTypeId, DebugVariable,
    DefinedFunction, DwarfVersion, ItaniumAction, ItaniumCallSite, ItaniumLsda, Linkage,
    ObjSymbolId, ObjectError, ObjectModule, ObjectOptions, RelocKind, Relocation, SectionKind,
    SymbolDecl, SymbolKind, UNWIND_ARM64_MODE_DWARF, UNWIND_X86_64_MODE_DWARF, UnwindRecord,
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

fn empty_fn(
    id: u32,
    name: &str,
    linkage: Linkage,
    bytes: Vec<u8>,
    addr_sig: bool,
) -> DefinedFunction {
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

fn decode_uleb128(data: &[u8]) -> (u64, usize) {
    let mut val: u64 = 0;
    let mut shift = 0u32;
    for (idx, &b) in data.iter().enumerate() {
        val |= u64::from(b & 0x7f) << shift;
        if (b & 0x80) == 0 {
            return (val, idx + 1);
        }
        shift += 7;
    }
    panic!("unterminated ULEB128");
}

fn lsda_with_body_before_types(target_body: usize, type_sym: ObjSymbolId) -> ItaniumLsda {
    assert!(target_body >= 2);
    let action_bytes = target_body - 2;
    let mut actions = Vec::new();
    let rem = if !action_bytes.is_multiple_of(2) {
        assert!(action_bytes >= 3);
        actions.push(ItaniumAction {
            type_filter: 64, // 2-byte SLEB128
            next_disp: 0,    // 1-byte SLEB128 -> 3 bytes total
        });
        action_bytes - 3
    } else {
        action_bytes
    };
    for _ in 0..(rem / 2) {
        actions.push(ItaniumAction {
            type_filter: 0,
            next_disp: 0,
        });
    }
    ItaniumLsda {
        call_sites: Vec::<ItaniumCallSite>::new(),
        actions,
        type_table: vec![Some(type_sym)],
        filter_table: Vec::new(),
    }
}

/// Defect 1: LSDA ULEB128 fixed-point loop must terminate immediately without oscillating at
/// `2^(7k)` boundaries (especially `body_before_types == 16377`) and emit a valid ULEB128.
#[test]
fn defect_01_lsda_uleb128_boundary_termination_and_encoding() {
    let mut boundaries: Vec<usize> = (120..=135).collect();
    boundaries.extend(16370..=16390);
    assert!(boundaries.contains(&16377));

    for triple in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin"] {
        let target = TargetSpec::parse(triple).unwrap();
        let is_macho = triple.contains("darwin");

        for &body_len in &boundaries {
            let mut module = ObjectModule::new(target);
            module.extern_symbols.push(make_sym(
                100,
                "rust_eh_personality",
                Linkage::External,
                SymbolKind::Function,
            ));
            module.extern_symbols.push(make_sym(
                101,
                "rtti_ty",
                Linkage::External,
                SymbolKind::Data,
            ));
            let mut f = empty_fn(1, "lsda_fn", Linkage::Global, vec![0xc3; 8], false);
            f.unwind = Some(UnwindRecord::DwarfCfi {
                cfi_ops: Vec::new(),
                lsda: Some(lsda_with_body_before_types(body_len, ObjSymbolId(101))),
                personality: Some(ObjSymbolId(100)),
            });
            module.functions.push(f);

            let bytes = write_object(&target, &module, &ObjectOptions::default())
                .expect("LSDA emission failed");
            let parsed = File::parse(&*bytes).unwrap();
            let lsda_sec = if is_macho {
                parsed.section_by_name("__gcc_except_tab").unwrap()
            } else {
                parsed.section_by_name(".gcc_except_table.lsda_fn").unwrap()
            };
            let data = lsda_sec.data().unwrap();
            let (ttype_offset, uleb_len) = decode_uleb128(&data[2..]);
            assert_eq!(
                2 + uleb_len + (ttype_offset as usize),
                data.len(),
                "invalid TTypeBase for body_len={body_len} on {triple}"
            );
            if body_len == 16377 {
                assert_eq!(uleb_len, 3);
                assert_eq!(ttype_offset, 16383);
                assert_eq!(&data[2..5], &[0xff, 0xff, 0x00]);
            }
        }
    }
}

/// Defect 2: Mach-O x86-64 `__eh_frame` and `__gcc_except_tab` `X86_64_RELOC_GOT` slots
/// must contain implicit addend `+4i32.to_le_bytes()`.
#[test]
fn defect_02_macho_x86_64_eh_frame_and_lsda_got_addend_plus_4() {
    let target = TargetSpec::parse("x86_64-apple-darwin").unwrap();
    let mut module = ObjectModule::new(target);

    module.extern_symbols.push(make_sym(
        100,
        "rust_eh_personality",
        Linkage::External,
        SymbolKind::Function,
    ));
    module.extern_symbols.push(make_sym(
        101,
        "rtti_type_info",
        Linkage::External,
        SymbolKind::Data,
    ));

    let mut f = empty_fn(1, "x64_eh_fn", Linkage::Global, vec![0x90; 16], true);
    f.unwind = Some(UnwindRecord::MachoCompact {
        encoding: UNWIND_X86_64_MODE_DWARF,
        fallback_cfi: Some(vec![CfiOp::AdvanceLoc(1), CfiOp::DefCfaOffset(16)]),
        lsda: Some(ItaniumLsda {
            call_sites: vec![ItaniumCallSite {
                start: 0,
                length: 8,
                landing_pad: 8,
                action: 1,
            }],
            actions: vec![ItaniumAction {
                type_filter: 1,
                next_disp: 0,
            }],
            type_table: vec![Some(ObjSymbolId(101))],
            filter_table: Vec::new(),
        }),
        personality: Some(ObjSymbolId(100)),
    });
    module.functions.push(f);

    let bytes = write_object(&target, &module, &ObjectOptions::default()).unwrap();
    let parsed = File::parse(&*bytes).unwrap();

    // Check `__eh_frame` GOT relocation slot bytes == +4i32.to_le_bytes().
    let eh = parsed.section_by_name("__eh_frame").unwrap();
    let eh_data = eh.data().unwrap();
    let mut checked_eh = false;
    for (off, reloc) in eh.relocations() {
        if let RelocationFlags::MachO { r_type, .. } = reloc.flags()
            && r_type == macho::X86_64_RELOC_GOT
        {
            let slot = &eh_data[off as usize..off as usize + 4];
            assert_eq!(
                slot,
                &4i32.to_le_bytes(),
                "__eh_frame X86_64_RELOC_GOT implicit addend must be +4"
            );
            checked_eh = true;
        }
    }
    assert!(checked_eh, "missing X86_64_RELOC_GOT in __eh_frame");

    // Check `__gcc_except_tab` GOT relocation slot bytes == +4i32.to_le_bytes().
    let lsda = parsed.section_by_name("__gcc_except_tab").unwrap();
    let lsda_data = lsda.data().unwrap();
    let mut checked_lsda = false;
    for (off, reloc) in lsda.relocations() {
        if let RelocationFlags::MachO { r_type, .. } = reloc.flags()
            && r_type == macho::X86_64_RELOC_GOT
        {
            let slot = &lsda_data[off as usize..off as usize + 4];
            assert_eq!(
                slot,
                &4i32.to_le_bytes(),
                "__gcc_except_tab X86_64_RELOC_GOT implicit addend must be +4"
            );
            checked_lsda = true;
        }
    }
    assert!(checked_lsda, "missing X86_64_RELOC_GOT in __gcc_except_tab");
}

/// Defect 3: Win64 `UNW_FLAG_CHAININFO` survives `fold_identical: true` with non-zero valid
/// `EndAddress` and `UnwindInfoAddress`, and rejects invalid / cyclic / missing-unwind parents.
#[test]
fn defect_03_win64_chained_parent_icf_and_validation() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();

    // Part A: `fold_identical: true` with non-address-significant Global parent referenced by child.
    let mut module = ObjectModule::new(target);

    // Distinct function sorted first so subsequent `.xdata` offsets are strictly > 0.
    let mut first_fn = empty_fn(1, "aaa_first", Linkage::Global, vec![0xcc; 12], false);
    first_fn.unwind = Some(UnwindRecord::Win64Unwind {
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
    });
    module.functions.push(first_fn);

    // Two identical non-address-significant Global functions; `zzz_parent` sorts AFTER `bbb_dup`
    // and is referenced as a `chained_parent`.
    let parent_body = vec![0x90; 16];
    let parent_unwind = UnwindRecord::Win64Unwind {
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
    };
    let mut dup_fn = empty_fn(2, "bbb_dup", Linkage::Global, parent_body.clone(), false);
    dup_fn.unwind = Some(parent_unwind.clone());
    module.functions.push(dup_fn);

    let mut parent_fn = empty_fn(3, "zzz_parent", Linkage::Global, parent_body, false);
    parent_fn.unwind = Some(parent_unwind);
    module.functions.push(parent_fn);

    let mut child_fn = empty_fn(4, "child_funclet", Linkage::Local, vec![0xc3; 8], false);
    child_fn.unwind = Some(UnwindRecord::Win64Unwind {
        begin_offset: 0, prolog_size: 2,
        frame_reg: 0,
        frame_offset: 0,
        codes: vec![Win64UnwindCode::PushNonVol {
            prolog_offset: 2,
            reg: 3,
        }],
        handler: None,
        eh_handler: false,
        unwind_handler: false,
        seh_func_info: None,
        chained_parent: Some(ObjSymbolId(3)),
    });
    module.functions.push(child_fn);

    let opts = ObjectOptions {
        unwind_info: true,
        fold_identical: true,
        fold_rodata: false,
        cold_section_split: false,
        emit_addrsig: false,
        debug_format: DebugFormat::None,
        ..ObjectOptions::default()
    };

    let bytes = write_object(&target, &module, &opts).unwrap();
    let parsed = File::parse(&*bytes).unwrap();
    let pdata = parsed.section_by_name(".pdata").unwrap();
    let xdata = parsed.section_by_name(".xdata").unwrap();
    let pdata_bytes = pdata.data().unwrap();
    let xdata_bytes = xdata.data().unwrap();

    // Find `zzz_parent`'s `.xdata` offset from `.pdata`.
    let mut parent_xdata_off: Option<u32> = None;
    let pdata_relocs: Vec<(u64, String, u32)> = pdata
        .relocations()
        .map(|(off, r)| {
            let sym_name = match r.target() {
                RelocationTarget::Symbol(idx) => parsed
                    .symbol_by_index(idx)
                    .unwrap()
                    .name()
                    .unwrap()
                    .to_owned(),
                _ => String::new(),
            };
            let implicit = u32::from_le_bytes(
                pdata_bytes[off as usize..off as usize + 4]
                    .try_into()
                    .unwrap(),
            );
            (off, sym_name, implicit)
        })
        .collect();
    for chunk in pdata_relocs.as_chunks::<3>().0 {
        if chunk[0].1 == "zzz_parent" {
            assert_eq!(chunk[1].2, 16, "parent EndAddress addend must be 16");
            parent_xdata_off = Some(chunk[2].2);
        }
    }
    let expected_parent_xdata = parent_xdata_off.expect("zzz_parent missing from .pdata");
    assert!(
        expected_parent_xdata > 0,
        "expected non-zero parent .xdata offset"
    );

    // Inspect the chained RUNTIME_FUNCTION relocations inside `.xdata`.
    let xdata_relocs: Vec<(u64, String, u32)> = xdata
        .relocations()
        .map(|(off, r)| {
            assert_eq!(
                r.flags(),
                RelocationFlags::Coff {
                    typ: coff::IMAGE_REL_AMD64_ADDR32NB
                }
            );
            let sym_name = match r.target() {
                RelocationTarget::Symbol(idx) => parsed
                    .symbol_by_index(idx)
                    .unwrap()
                    .name()
                    .unwrap()
                    .to_owned(),
                _ => String::new(),
            };
            let implicit = u32::from_le_bytes(
                xdata_bytes[off as usize..off as usize + 4]
                    .try_into()
                    .unwrap(),
            );
            (off, sym_name, implicit)
        })
        .collect();
    assert_eq!(xdata_relocs.len(), 3, "expected 3 chained RUNTIME_FUNCTION relocs");
    assert_eq!(xdata_relocs[0].1, "zzz_parent");
    assert_eq!(xdata_relocs[0].2, 0);
    assert_eq!(xdata_relocs[1].1, "zzz_parent");
    assert_eq!(
        xdata_relocs[1].2, 16,
        "chained EndAddress must match parent byte length 16"
    );
    assert_eq!(xdata_relocs[2].1, ".xdata");
    assert_eq!(
        xdata_relocs[2].2, expected_parent_xdata,
        "chained UnwindInfoAddress must match parent .xdata offset"
    );

    // Part B: Validation rejections for missing unwind, self-reference, cycle, and chain-to-chain.
    let base_opts = ObjectOptions::default();

    // B1. Missing unwind on parent.
    let mut m = ObjectModule::new(target);
    m.functions
        .push(empty_fn(1, "no_unw", Linkage::Global, vec![0xc3; 8], false));
    let mut c = empty_fn(2, "child", Linkage::Local, vec![0xc3; 8], false);
    c.unwind = Some(UnwindRecord::Win64Unwind {
        begin_offset: 0, prolog_size: 0,
        frame_reg: 0,
        frame_offset: 0,
        codes: Vec::new(),
        handler: None,
        eh_handler: false,
        unwind_handler: false,
        seh_func_info: None,
        chained_parent: Some(ObjSymbolId(1)),
    });
    m.functions.push(c);
    assert!(matches!(
        write_object(&target, &m, &base_opts),
        Err(ObjectError::InvalidUnwindRecord { .. })
    ));

    // B2. Self-reference.
    let mut m = ObjectModule::new(target);
    let mut s = empty_fn(1, "self_chain", Linkage::Global, vec![0xc3; 8], false);
    s.unwind = Some(UnwindRecord::Win64Unwind {
        begin_offset: 0, prolog_size: 0,
        frame_reg: 0,
        frame_offset: 0,
        codes: Vec::new(),
        handler: None,
        eh_handler: false,
        unwind_handler: false,
        seh_func_info: None,
        chained_parent: Some(ObjSymbolId(1)),
    });
    m.functions.push(s);
    assert!(matches!(
        write_object(&target, &m, &base_opts),
        Err(ObjectError::InvalidUnwindRecord { .. })
    ));

    // B3. 2-cycle (A -> B -> A).
    let mut m = ObjectModule::new(target);
    let mut fa = empty_fn(1, "cyc_a", Linkage::Global, vec![0xc3; 8], false);
    fa.unwind = Some(UnwindRecord::Win64Unwind {
        begin_offset: 0, prolog_size: 0,
        frame_reg: 0,
        frame_offset: 0,
        codes: Vec::new(),
        handler: None,
        eh_handler: false,
        unwind_handler: false,
        seh_func_info: None,
        chained_parent: Some(ObjSymbolId(2)),
    });
    let mut fb = empty_fn(2, "cyc_b", Linkage::Global, vec![0xc3; 8], false);
    fb.unwind = Some(UnwindRecord::Win64Unwind {
        begin_offset: 0, prolog_size: 0,
        frame_reg: 0,
        frame_offset: 0,
        codes: Vec::new(),
        handler: None,
        eh_handler: false,
        unwind_handler: false,
        seh_func_info: None,
        chained_parent: Some(ObjSymbolId(1)),
    });
    m.functions.push(fa);
    m.functions.push(fb);
    assert!(matches!(
        write_object(&target, &m, &base_opts),
        Err(ObjectError::InvalidUnwindRecord { .. })
    ));

    // B4. Chain-to-chain (A -> B -> C).
    let mut m = ObjectModule::new(target);
    let mut fc = empty_fn(3, "root_c", Linkage::Global, vec![0xc3; 8], false);
    fc.unwind = Some(UnwindRecord::Win64Unwind {
        begin_offset: 0, prolog_size: 0,
        frame_reg: 0,
        frame_offset: 0,
        codes: Vec::new(),
        handler: None,
        eh_handler: false,
        unwind_handler: false,
        seh_func_info: None,
        chained_parent: None,
    });
    let mut fb = empty_fn(2, "mid_b", Linkage::Global, vec![0xc3; 8], false);
    fb.unwind = Some(UnwindRecord::Win64Unwind {
        begin_offset: 0, prolog_size: 0,
        frame_reg: 0,
        frame_offset: 0,
        codes: Vec::new(),
        handler: None,
        eh_handler: false,
        unwind_handler: false,
        seh_func_info: None,
        chained_parent: Some(ObjSymbolId(3)),
    });
    let mut fa = empty_fn(1, "leaf_a", Linkage::Global, vec![0xc3; 8], false);
    fa.unwind = Some(UnwindRecord::Win64Unwind {
        begin_offset: 0, prolog_size: 0,
        frame_reg: 0,
        frame_offset: 0,
        codes: Vec::new(),
        handler: None,
        eh_handler: false,
        unwind_handler: false,
        seh_func_info: None,
        chained_parent: Some(ObjSymbolId(2)),
    });
    m.functions.push(fc);
    m.functions.push(fb);
    m.functions.push(fa);
    assert!(matches!(
        write_object(&target, &m, &base_opts),
        Err(ObjectError::InvalidUnwindRecord { .. })
    ));
}

/// Defect 4: CodeView ABI fixes (`CV_ARM64_SP == 81`, signed `Enum` numeric leaves,
/// `Array` byte size calculation & overflow detection, and checked record lengths).
#[test]
fn defect_04_codeview_arm64_sp_signed_enum_array_bytes_and_record_length_caps() {
    // Part A: `CV_ARM64_SP == 81` (`0x51`) in `S_DEFRANGE_REGISTER_REL`.
    {
        let target = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
        let mut m = ObjectModule::new(target);
        m.debug_info = Some(DebugInfo {
            producer: "wz".into(),
            comp_dir: "C:\\src".into(),
            main_file: "a.rs".into(),
            files: Vec::new(),
            dwarf_version: DwarfVersion::V5,
            emit_codeview: true,
            types: vec![DebugType::Primitive {
                id: DebugTypeId(1),
                name: "i64".into(),
                byte_size: 8,
                encoding: DebugBaseEncoding::Signed,
            }],
        });
        let mut f = empty_fn(1, "arm64_sp_fn", Linkage::Global, vec![0u8; 16], false);
        f.align = 4;
        f.local_vars.push(DebugVariable {
            name: "sp_var".into(),
            is_param: false,
            type_id: DebugTypeId(1),
            location: DebugLocation::StackOffset(24),
            scope_start: 0,
            scope_end: 16,
        });
        m.functions.push(f);

        let bytes = write_object(&target, &m, &ObjectOptions::default()).unwrap();
        let parsed = File::parse(&*bytes).unwrap();
        let ds = parsed.section_by_name(".debug$S").unwrap().data().unwrap();

        let mut pos = 4usize;
        let mut found_sp_reg = None;
        while pos + 8 <= ds.len() {
            let kind = u32::from_le_bytes(ds[pos..pos + 4].try_into().unwrap());
            let len = u32::from_le_bytes(ds[pos + 4..pos + 8].try_into().unwrap()) as usize;
            let body = &ds[pos + 8..pos + 8 + len];
            if kind == DEBUG_S_SYMBOLS {
                let mut rpos = 0usize;
                while rpos + 4 <= body.len() {
                    let rlen =
                        u16::from_le_bytes(body[rpos..rpos + 2].try_into().unwrap()) as usize;
                    let rkind = u16::from_le_bytes(body[rpos + 2..rpos + 4].try_into().unwrap());
                    if rkind == 0x1145 {
                        // S_DEFRANGE_REGISTER_REL: first field after kind is `register: u16`.
                        let reg = u16::from_le_bytes(body[rpos + 4..rpos + 6].try_into().unwrap());
                        found_sp_reg = Some(reg);
                    }
                    rpos += 2 + rlen;
                }
            }
            pos += 8 + len;
            let rem = pos & 3;
            if rem != 0 {
                pos += 4 - rem;
            }
        }
        assert_eq!(
            found_sp_reg,
            Some(81),
            "CV_ARM64_SP must be 81 (0x51), not 31"
        );
    }

    // Part B & C: Signed `Enum` (`-1`, `-300`, `-70000`, `i64::MIN`) and `Array` byte size (`4 * 8 = 32`, nested `3 * 32 = 96`).
    {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut m = ObjectModule::new(target);
        m.debug_info = Some(DebugInfo {
            producer: "wz".into(),
            comp_dir: "C:\\src".into(),
            main_file: "b.rs".into(),
            files: Vec::new(),
            dwarf_version: DwarfVersion::V5,
            emit_codeview: true,
            types: vec![
                DebugType::Primitive {
                    id: DebugTypeId(1),
                    name: "i64".into(),
                    byte_size: 8,
                    encoding: DebugBaseEncoding::Signed,
                },
                DebugType::Array {
                    id: DebugTypeId(2),
                    elem: DebugTypeId(1),
                    count: 4,
                },
                DebugType::Array {
                    id: DebugTypeId(3),
                    elem: DebugTypeId(2),
                    count: 3,
                },
                DebugType::Enum {
                    id: DebugTypeId(4),
                    name: "SignedE".into(),
                    byte_size: 8,
                    variants: vec![
                        DebugEnumVariant {
                            name: "NegOne".into(),
                            value: -1,
                        },
                        DebugEnumVariant {
                            name: "NegShort".into(),
                            value: -300,
                        },
                        DebugEnumVariant {
                            name: "NegLong".into(),
                            value: -70_000,
                        },
                        DebugEnumVariant {
                            name: "MinI64".into(),
                            value: i64::MIN,
                        },
                        DebugEnumVariant {
                            name: "PosSeven".into(),
                            value: 7,
                        },
                    ],
                },
            ],
        });
        m.functions
            .push(empty_fn(1, "cv_fn", Linkage::Global, vec![0xc3; 4], false));

        let bytes = write_object(&target, &m, &ObjectOptions::default()).unwrap();
        let parsed = File::parse(&*bytes).unwrap();
        let dt = parsed.section_by_name(".debug$T").unwrap().data().unwrap();

        let mut array_byte_lens: Vec<u16> = Vec::new();
        let mut found_lf_char_neg_one = false;
        let mut found_lf_short_neg_300 = false;
        let mut found_lf_long_neg_70000 = false;
        let mut found_lf_quad_i64_min = false;
        let mut found_pos_seven = false;

        let mut pos = 4usize;
        while pos + 4 <= dt.len() {
            let rlen = u16::from_le_bytes(dt[pos..pos + 2].try_into().unwrap()) as usize;
            let leaf = u16::from_le_bytes(dt[pos + 2..pos + 4].try_into().unwrap());
            let body = &dt[pos + 4..pos + 2 + rlen];
            if leaf == 0x1503 {
                // LF_ARRAY: elem_ti (4B) + index_ti (4B) + numeric byte_len (2B for < 0x8000).
                let byte_len = u16::from_le_bytes(body[8..10].try_into().unwrap());
                array_byte_lens.push(byte_len);
            } else if leaf == 0x1203 {
                // LF_FIELDLIST containing LF_ENUMERATE (0x1502) entries.
                let mut fpos = 0usize;
                while fpos + 4 <= body.len() {
                    if body[fpos] >= 0xf0 {
                        fpos += usize::from(body[fpos] & 0x0f);
                        continue;
                    }
                    let sub_leaf =
                        u16::from_le_bytes(body[fpos..fpos + 2].try_into().unwrap());
                    assert_eq!(sub_leaf, 0x1502); // LF_ENUMERATE
                    let val_start = fpos + 4; // skip leaf (2B) + attr (2B)
                    let tag =
                        u16::from_le_bytes(body[val_start..val_start + 2].try_into().unwrap());
                    let name_start = match tag {
                        0x8000 => {
                            // LF_CHAR
                            let v = body[val_start + 2] as i8;
                            if v == -1 {
                                found_lf_char_neg_one = true;
                            }
                            val_start + 3
                        }
                        0x8001 => {
                            // LF_SHORT
                            let v = i16::from_le_bytes(
                                body[val_start + 2..val_start + 4].try_into().unwrap(),
                            );
                            if v == -300 {
                                found_lf_short_neg_300 = true;
                            }
                            val_start + 4
                        }
                        0x8003 => {
                            // LF_LONG
                            let v = i32::from_le_bytes(
                                body[val_start + 2..val_start + 6].try_into().unwrap(),
                            );
                            if v == -70_000 {
                                found_lf_long_neg_70000 = true;
                            }
                            val_start + 6
                        }
                        0x8009 => {
                            // LF_QUADWORD
                            let v = i64::from_le_bytes(
                                body[val_start + 2..val_start + 10].try_into().unwrap(),
                            );
                            if v == i64::MIN {
                                found_lf_quad_i64_min = true;
                            }
                            val_start + 10
                        }
                        direct if direct < 0x8000 => {
                            if direct == 7 {
                                found_pos_seven = true;
                            }
                            val_start + 2
                        }
                        other => panic!("unexpected numeric tag 0x{other:04x}"),
                    };
                    let nul = body[name_start..].iter().position(|&b| b == 0).unwrap();
                    fpos = name_start + nul + 1;
                }
            }
            pos += 2 + rlen;
        }

        assert_eq!(array_byte_lens, vec![32, 96]);
        assert!(found_lf_char_neg_one, "missing LF_CHAR -1");
        assert!(found_lf_short_neg_300, "missing LF_SHORT -300");
        assert!(found_lf_long_neg_70000, "missing LF_LONG -70000");
        assert!(found_lf_quad_i64_min, "missing LF_QUADWORD i64::MIN");
        assert!(found_pos_seven, "missing direct u16 7");
    }

    // Part C2: `Array` byte size overflow returns `Err(ObjectError::EmitError(_))`.
    {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut m = ObjectModule::new(target);
        m.debug_info = Some(DebugInfo {
            producer: "wz".into(),
            comp_dir: "C:\\src".into(),
            main_file: "c.rs".into(),
            files: Vec::new(),
            dwarf_version: DwarfVersion::V5,
            emit_codeview: true,
            types: vec![
                DebugType::Primitive {
                    id: DebugTypeId(1),
                    name: "i64".into(),
                    byte_size: 8,
                    encoding: DebugBaseEncoding::Signed,
                },
                DebugType::Array {
                    id: DebugTypeId(2),
                    elem: DebugTypeId(1),
                    count: u64::MAX,
                },
            ],
        });
        assert!(matches!(
            write_object(&target, &m, &ObjectOptions::default()),
            Err(ObjectError::EmitError(_))
        ));
    }

    // Part D: Oversized CodeView type record & symbol record (> u16::MAX) return `Err`.
    {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();

        // D1. Oversized type record (`LF_STRUCTURE`).
        let mut m = ObjectModule::new(target);
        m.debug_info = Some(DebugInfo {
            producer: "wz".into(),
            comp_dir: "C:\\src".into(),
            main_file: "d.rs".into(),
            files: Vec::new(),
            dwarf_version: DwarfVersion::V5,
            emit_codeview: true,
            types: vec![DebugType::Struct {
                id: DebugTypeId(1),
                name: "S".repeat(70_000),
                byte_size: 8,
                members: Vec::new(),
            }],
        });
        assert!(matches!(
            write_object(&target, &m, &ObjectOptions::default()),
            Err(ObjectError::EmitError(_))
        ));

        // D2. Oversized symbol record (`S_COMPILE3` via `producer`).
        let mut m = ObjectModule::new(target);
        m.debug_info = Some(DebugInfo {
            producer: "P".repeat(70_000),
            comp_dir: "C:\\src".into(),
            main_file: "d.rs".into(),
            files: Vec::new(),
            dwarf_version: DwarfVersion::V5,
            emit_codeview: true,
            types: Vec::new(),
        });
        assert!(matches!(
            write_object(&target, &m, &ObjectOptions::default()),
            Err(ObjectError::EmitError(_))
        ));

        // D3. Oversized symbol record with relocs (`S_GPROC32_ID` via function name).
        let mut m = ObjectModule::new(target);
        m.debug_info = Some(DebugInfo {
            producer: "wz".into(),
            comp_dir: "C:\\src".into(),
            main_file: "d.rs".into(),
            files: Vec::new(),
            dwarf_version: DwarfVersion::V5,
            emit_codeview: true,
            types: Vec::new(),
        });
        m.functions.push(empty_fn(
            1,
            &"f".repeat(70_000),
            Linkage::Global,
            vec![0xc3; 4],
            false,
        ));
        assert!(matches!(
            write_object(&target, &m, &ObjectOptions::default()),
            Err(ObjectError::EmitError(_))
        ));
    }
}

/// Defect 5: Mach-O `__LD,__compact_unwind` must carry `S_ATTR_DEBUG` and reject
/// DWARF fallback FDE offsets exceeding 24 bits (`0x00ff_ffff`).
#[test]
fn defect_05_macho_compact_unwind_debug_attr_and_24bit_fde_overflow() {
    // Part A: `S_ATTR_DEBUG` flag on `__LD,__compact_unwind`.
    for (triple, mode) in [
        ("aarch64-apple-darwin", UNWIND_ARM64_MODE_DWARF),
        ("x86_64-apple-darwin", UNWIND_X86_64_MODE_DWARF),
    ] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut m = ObjectModule::new(target);
        let mut f = empty_fn(1, "cu_fn", Linkage::Global, vec![0u8; 8], false);
        f.align = 4;
        f.unwind = Some(UnwindRecord::MachoCompact {
            encoding: mode,
            fallback_cfi: Some(vec![CfiOp::AdvanceLoc(4)]),
            lsda: None,
            personality: None,
        });
        m.functions.push(f);

        let bytes = write_object(&target, &m, &ObjectOptions::default()).unwrap();
        let parsed = File::parse(&*bytes).unwrap();
        let cu = parsed.section_by_name("__compact_unwind").unwrap();
        assert_eq!(cu.segment_name().unwrap(), Some("__LD"));
        assert!(matches!(
            cu.flags(),
            SectionFlags::MachO { flags } if flags == macho::S_ATTR_DEBUG
        ));
    }

    // Part B: 24-bit FDE offset overflow returns clean `Err(ObjectError::EmitError(_))`.
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = ObjectModule::new(target);
    // Each `DefCfaOffset(u64::MAX)` encodes to 11 bytes (`DW_CFA_def_cfa_offset` + 10-byte ULEB128).
    // 1_530_000 ops -> ~16.83 MiB (> 0x00ff_ffff = 16_777_215), so second FDE offset overflows 24 bits.
    let mut f1 = empty_fn(1, "aaa_huge_cfi", Linkage::Global, vec![0u8; 8], false);
    f1.align = 4;
    f1.unwind = Some(UnwindRecord::MachoCompact {
        encoding: UNWIND_ARM64_MODE_DWARF,
        fallback_cfi: Some(vec![CfiOp::DefCfaOffset(u64::MAX); 1_530_000]),
        lsda: None,
        personality: None,
    });
    let mut f2 = empty_fn(2, "bbb_second", Linkage::Global, vec![0u8; 8], false);
    f2.align = 4;
    f2.unwind = Some(UnwindRecord::MachoCompact {
        encoding: UNWIND_ARM64_MODE_DWARF,
        fallback_cfi: Some(Vec::new()),
        lsda: None,
        personality: None,
    });
    m.functions.push(f1);
    m.functions.push(f2);

    assert!(matches!(
        write_object(&target, &m, &ObjectOptions::default()),
        Err(ObjectError::EmitError(_))
    ));
}

/// Defect 6: `addend: i64::MIN` (and `i64::MAX` on implicit 32-bit formats) must return
/// clean `Err` across ELF64, Mach-O 64, and PE/COFF 64 with zero panics.
#[test]
fn defect_06_addend_underflow_and_implicit_bounds_return_err_not_panic() {
    let cases: &[(&str, &[RelocKind])] = &[
        (
            "x86_64-unknown-linux-gnu",
            &[
                RelocKind::CallRel32,
                RelocKind::PcRel32Off1,
                RelocKind::PcRel32Off2,
                RelocKind::PcRel32Off3,
                RelocKind::PcRel32Off4,
                RelocKind::PcRel32Off5,
                RelocKind::GotPcRel32,
                RelocKind::GotPcRelX32,
                RelocKind::GotLoadPcRel32,
                RelocKind::TlsGdX86,
                RelocKind::TlsIeX86,
            ],
        ),
        (
            "x86_64-apple-darwin",
            &[
                RelocKind::CallRel32,
                RelocKind::PcRel32,
                RelocKind::PcRel32Off1,
                RelocKind::PcRel32Off2,
                RelocKind::PcRel32Off4,
                RelocKind::GotPcRel32,
                RelocKind::GotLoadPcRel32,
                RelocKind::TlsTlvX86,
                RelocKind::Abs32,
            ],
        ),
        (
            "aarch64-apple-darwin",
            &[
                RelocKind::Arm64Call26,
                RelocKind::Arm64Page21,
                RelocKind::Arm64PageOff12,
                RelocKind::Abs32,
            ],
        ),
        (
            "x86_64-pc-windows-msvc",
            &[
                RelocKind::CallRel32,
                RelocKind::CoffRel32,
                RelocKind::CoffRel32Off1,
                RelocKind::CoffRel32Off2,
                RelocKind::CoffRel32Off3,
                RelocKind::CoffRel32Off4,
                RelocKind::CoffRel32Off5,
                RelocKind::PcRel32,
                RelocKind::Abs32,
                RelocKind::CoffAddr32Nb,
                RelocKind::CoffSecRel,
            ],
        ),
        (
            "aarch64-pc-windows-msvc",
            &[
                RelocKind::CoffRel32,
                RelocKind::PcRel32,
                RelocKind::Abs32,
                RelocKind::CoffAddr32Nb,
                RelocKind::CoffSecRel,
            ],
        ),
    ];

    let opts = ObjectOptions::default();
    for &(triple, kinds) in cases {
        let target = TargetSpec::parse(triple).unwrap();
        for &kind in kinds {
            let mut m = ObjectModule::new(target);
            m.extern_symbols
                .push(make_sym(2, "ext_t", Linkage::External, SymbolKind::Function));
            let mut f = empty_fn(1, "f", Linkage::Global, vec![0u8; 16], false);
            f.relocs.push(Relocation {
                offset: 0,
                symbol: ObjSymbolId(2),
                kind,
                addend: i64::MIN,
            });
            m.functions.push(f);
            assert!(
                matches!(
                    write_object(&target, &m, &opts),
                    Err(ObjectError::InvalidRelocationAddend { .. })
                ),
                "expected InvalidRelocationAddend for i64::MIN on {triple} {kind:?}"
            );

            // On Mach-O and COFF, `i64::MAX` must also be rejected cleanly for all 32-bit/24-bit addends.
            if !triple.contains("linux") {
                let mut m2 = ObjectModule::new(target);
                m2.extern_symbols.push(make_sym(
                    2,
                    "ext_t",
                    Linkage::External,
                    SymbolKind::Function,
                ));
                let mut f2 = empty_fn(1, "f", Linkage::Global, vec![0u8; 16], false);
                f2.relocs.push(Relocation {
                    offset: 0,
                    symbol: ObjSymbolId(2),
                    kind,
                    addend: i64::MAX,
                });
                m2.functions.push(f2);
                assert!(
                    matches!(
                        write_object(&target, &m2, &opts),
                        Err(ObjectError::InvalidRelocationAddend { .. })
                    ),
                    "expected InvalidRelocationAddend for i64::MAX on {triple} {kind:?}"
                );
            }
        }
    }
}

/// Defect 7: Interior NUL bytes in symbol names, custom sections, `section_override`,
/// COMDAT names, and debug strings must be rejected cleanly across ELF, Mach-O, and COFF.
#[test]
fn defect_07_interior_nul_bytes_rejected_across_all_formats() {
    let triples = [
        "x86_64-unknown-linux-gnu",
        "aarch64-apple-darwin",
        "x86_64-pc-windows-msvc",
    ];
    let opts = ObjectOptions::default();

    for triple in triples {
        let target = TargetSpec::parse(triple).unwrap();

        // 1. NUL in function symbol name.
        let mut m = ObjectModule::new(target);
        m.functions
            .push(empty_fn(1, "bad\0fn", Linkage::Global, vec![0; 4], false));
        assert!(matches!(
            write_object(&target, &m, &opts),
            Err(ObjectError::InvalidSymbolName { .. })
        ));

        // 2. NUL in extern symbol name (even with leading `\x01`).
        let mut m = ObjectModule::new(target);
        m.extern_symbols.push(make_sym(
            1,
            "\x01bad\0ext",
            Linkage::External,
            SymbolKind::Function,
        ));
        assert!(matches!(
            write_object(&target, &m, &opts),
            Err(ObjectError::InvalidSymbolName { .. })
        ));

        // 3. NUL in `func.section_override`.
        let mut m = ObjectModule::new(target);
        let mut f = empty_fn(1, "f", Linkage::Global, vec![0; 4], false);
        f.section_override = Some("sec\0bad".into());
        m.functions.push(f);
        assert!(matches!(
            write_object(&target, &m, &opts),
            Err(ObjectError::InvalidSectionName { .. })
        ));

        // 4. NUL in `SectionKind::Custom`.
        let mut m = ObjectModule::new(target);
        m.data.push(make_data(
            1,
            "d",
            Linkage::Global,
            SectionKind::Custom("cust\0sec".into()),
            vec![1, 2, 3, 4],
            0,
        ));
        assert!(matches!(
            write_object(&target, &m, &opts),
            Err(ObjectError::InvalidSectionName { .. })
        ));

        // 5. NUL in `data.section_override`.
        let mut m = ObjectModule::new(target);
        let mut d = make_data(1, "d", Linkage::Global, SectionKind::Data, vec![1; 4], 0);
        d.section_override = Some("ov\0sec".into());
        m.data.push(d);
        assert!(matches!(
            write_object(&target, &m, &opts),
            Err(ObjectError::InvalidSectionName { .. })
        ));

        // 6. NUL in DebugInfo fields (producer, main_file, file path/dir, type/member/enum names, local var).
        let base_debug = DebugInfo {
            producer: "wz".into(),
            comp_dir: "/src".into(),
            main_file: "a.rs".into(),
            files: vec![DebugFile {
                path: "a.rs".into(),
                directory: Some("/src".into()),
                md5: None,
            }],
            dwarf_version: DwarfVersion::V5,
            emit_codeview: false,
            types: vec![
                DebugType::Primitive {
                    id: DebugTypeId(1),
                    name: "i32".into(),
                    byte_size: 4,
                    encoding: DebugBaseEncoding::Signed,
                },
                DebugType::Struct {
                    id: DebugTypeId(2),
                    name: "S".into(),
                    byte_size: 4,
                    members: vec![DebugMember {
                        name: "x".into(),
                        type_id: DebugTypeId(1),
                        byte_offset: 0,
                    }],
                },
                DebugType::Enum {
                    id: DebugTypeId(3),
                    name: "E".into(),
                    byte_size: 4,
                    variants: vec![DebugEnumVariant {
                        name: "V".into(),
                        value: 0,
                    }],
                },
            ],
        };

        let mut bad_variants: Vec<DebugInfo> = Vec::new();
        let mut d = base_debug.clone();
        d.producer = "wz\0bad".into();
        bad_variants.push(d);
        let mut d = base_debug.clone();
        d.comp_dir = "/src\0bad".into();
        bad_variants.push(d);
        let mut d = base_debug.clone();
        d.main_file = "a\0.rs".into();
        bad_variants.push(d);
        let mut d = base_debug.clone();
        d.files[0].path = "f\0.rs".into();
        bad_variants.push(d);
        let mut d = base_debug.clone();
        d.files[0].directory = Some("/d\0ir".into());
        bad_variants.push(d);
        let mut d = base_debug.clone();
        d.types[0] = DebugType::Primitive {
            id: DebugTypeId(1),
            name: "i\x0032".into(),
            byte_size: 4,
            encoding: DebugBaseEncoding::Signed,
        };
        bad_variants.push(d);
        let mut d = base_debug.clone();
        d.types[1] = DebugType::Struct {
            id: DebugTypeId(2),
            name: "S".into(),
            byte_size: 4,
            members: vec![DebugMember {
                name: "m\0em".into(),
                type_id: DebugTypeId(1),
                byte_offset: 0,
            }],
        };
        bad_variants.push(d);
        let mut d = base_debug.clone();
        d.types[2] = DebugType::Enum {
            id: DebugTypeId(3),
            name: "E".into(),
            byte_size: 4,
            variants: vec![DebugEnumVariant {
                name: "v\0ar".into(),
                value: 0,
            }],
        };
        bad_variants.push(d);

        for dbg in bad_variants {
            let mut m = ObjectModule::new(target);
            m.debug_info = Some(dbg);
            m.functions
                .push(empty_fn(1, "f", Linkage::Global, vec![0; 4], false));
            assert!(matches!(
                write_object(&target, &m, &opts),
                Err(ObjectError::InvalidDebugInfo { .. })
            ));
        }

        // Local variable with NUL name.
        let mut m = ObjectModule::new(target);
        m.debug_info = Some(base_debug);
        let mut f = empty_fn(1, "f", Linkage::Global, vec![0; 4], false);
        f.local_vars.push(DebugVariable {
            name: "bad\0var".into(),
            is_param: false,
            type_id: DebugTypeId(1),
            location: DebugLocation::Register(0),
            scope_start: 0,
            scope_end: 4,
        });
        m.functions.push(f);
        assert!(matches!(
            write_object(&target, &m, &opts),
            Err(ObjectError::InvalidDebugInfo { .. })
        ));
    }
}

/// Defect 8: BSS `u64::MAX` overflow on ELF/Mach-O, huge `TlsBss` on COFF, and huge
/// alignment (`1 << 31`) on ELF/Mach-O must return clean `Err` without panicking or OOM.
#[test]
fn defect_08_bss_overflow_coff_tls_bss_cap_and_alignment_caps() {
    let opts = ObjectOptions::default();

    // 1. `zero_fill_len = u64::MAX` on ELF BSS & Mach-O BSS.
    for triple in ["x86_64-unknown-linux-gnu", "aarch64-apple-darwin"] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut m = ObjectModule::new(target);
        m.data.push(make_data(
            1,
            "huge_bss",
            Linkage::Global,
            SectionKind::Bss,
            Vec::new(),
            u64::MAX,
        ));
        assert!(matches!(
            write_object(&target, &m, &opts),
            Err(ObjectError::InvalidBssSize { .. })
        ));
    }

    // 2. Cumulative ELF BSS overflow across two large BSS items.
    {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut m = ObjectModule::new(target);
        m.data.push(make_data(
            1,
            "bss_a",
            Linkage::Global,
            SectionKind::Bss,
            Vec::new(),
            (1u64 << 46) + 16,
        ));
        m.data.push(make_data(
            2,
            "bss_b",
            Linkage::Global,
            SectionKind::Bss,
            Vec::new(),
            (1u64 << 46) + 16,
        ));
        assert!(matches!(
            write_object(&target, &m, &opts),
            Err(ObjectError::InvalidBssSize { .. })
        ));
    }

    // 3. Huge `TlsBss` on COFF (both 100 MiB and `u64::MAX`) returns clean `Err` without OOM.
    {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        for bad_len in [100 * 1024 * 1024, u64::MAX] {
            let mut m = ObjectModule::new(target);
            m.data.push(make_data(
                1,
                "huge_tls_bss",
                Linkage::Global,
                SectionKind::TlsBss,
                Vec::new(),
                bad_len,
            ));
            assert!(matches!(
                write_object(&target, &m, &opts),
                Err(ObjectError::InvalidBssSize { .. })
            ));
        }
    }

    // 4. Huge alignment `1 << 31` on ELF and Mach-O rejected with `InvalidAlignment`,
    //    while `1 << 20` (1 MiB cap) is accepted.
    for triple in ["x86_64-unknown-linux-gnu", "aarch64-apple-darwin"] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut m = ObjectModule::new(target);
        let mut f = empty_fn(1, "huge_align", Linkage::Global, vec![0; 4], false);
        f.align = 1 << 31;
        m.functions.push(f);
        assert!(matches!(
            write_object(&target, &m, &opts),
            Err(ObjectError::InvalidAlignment { .. })
        ));

        let mut m_ok = ObjectModule::new(target);
        let mut f_ok = empty_fn(1, "cap_align", Linkage::Global, vec![0; 4], false);
        f_ok.align = 1 << 20;
        m_ok.functions.push(f_ok);
        assert!(write_object(&target, &m_ok, &opts).is_ok());
    }
}

/// Defect 9: Mixed BSS + initialized data and function + data sharing `section_override`
/// (or `SectionKind::Custom`) must return clean `Err` on ELF, Mach-O, and COFF.
#[test]
fn defect_09_mixed_bss_and_code_data_section_override_rejected() {
    let opts = ObjectOptions::default();

    for (triple, shared_sec) in [
        ("x86_64-unknown-linux-gnu", ".my_shared"),
        ("aarch64-apple-darwin", "__DATA,__shared"),
        ("x86_64-pc-windows-msvc", ".my_shared"),
    ] {
        let target = TargetSpec::parse(triple).unwrap();

        // 1. Mixed BSS + initialized Data sharing `section_override`.
        let mut m = ObjectModule::new(target);
        let mut d_init = make_data(1, "d_init", Linkage::Global, SectionKind::Data, vec![1; 4], 0);
        d_init.section_override = Some(shared_sec.into());
        let mut d_bss = make_data(2, "d_bss", Linkage::Global, SectionKind::Bss, Vec::new(), 16);
        d_bss.section_override = Some(shared_sec.into());
        m.data.push(d_init);
        m.data.push(d_bss);
        assert!(
            matches!(
                write_object(&target, &m, &opts),
                Err(ObjectError::InvalidSectionName { .. })
            ),
            "expected error for mixed BSS+Data on {triple}"
        );

        // 2. Mixed Function + Data sharing `section_override`.
        let mut m = ObjectModule::new(target);
        let mut f = empty_fn(1, "fn_mix", Linkage::Global, vec![0; 4], false);
        f.section_override = Some(shared_sec.into());
        let mut d = make_data(2, "data_mix", Linkage::Global, SectionKind::Data, vec![1; 4], 0);
        d.section_override = Some(shared_sec.into());
        m.functions.push(f);
        m.data.push(d);
        assert!(
            matches!(
                write_object(&target, &m, &opts),
                Err(ObjectError::InvalidSectionName { .. })
            ),
            "expected error for mixed Function+Data on {triple}"
        );

        // 3. Mixed Function (`section_override`) + Data (`SectionKind::Custom`) sharing name.
        let mut m = ObjectModule::new(target);
        let mut f = empty_fn(1, "fn_cust", Linkage::Global, vec![0; 4], false);
        f.section_override = Some(shared_sec.into());
        let d = make_data(
            2,
            "data_cust",
            Linkage::Global,
            SectionKind::Custom(shared_sec.into()),
            vec![1; 4],
            0,
        );
        m.functions.push(f);
        m.data.push(d);
        assert!(
            matches!(
                write_object(&target, &m, &opts),
                Err(ObjectError::InvalidSectionName { .. })
            ),
            "expected error for mixed Function+Custom Data on {triple}"
        );

        // 4. Mixed Bss + TlsBss sharing `section_override` (also prevents COFF BSS/data kind mismatch).
        let mut m = ObjectModule::new(target);
        let mut d1 = make_data(1, "b1", Linkage::Global, SectionKind::Bss, Vec::new(), 8);
        d1.section_override = Some(shared_sec.into());
        let mut d2 = make_data(2, "tb2", Linkage::Global, SectionKind::TlsBss, Vec::new(), 8);
        d2.section_override = Some(shared_sec.into());
        m.data.push(d1);
        m.data.push(d2);
        assert!(
            matches!(
                write_object(&target, &m, &opts),
                Err(ObjectError::InvalidSectionName { .. })
            ),
            "expected error for mixed Bss+TlsBss on {triple}"
        );
    }

    // 5. Mach-O normalized segment collision (`__DATA,__norm` vs `__norm`).
    {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = ObjectModule::new(target);
        let mut d1 = make_data(1, "d1", Linkage::Global, SectionKind::Data, vec![1; 4], 0);
        d1.section_override = Some("__DATA,__norm".into());
        let mut d2 = make_data(2, "d2", Linkage::Global, SectionKind::Bss, Vec::new(), 8);
        d2.section_override = Some("__norm".into());
        m.data.push(d1);
        m.data.push(d2);
        assert!(matches!(
            write_object(&target, &m, &opts),
            Err(ObjectError::InvalidSectionName { .. })
        ));
    }

    // 6. ELF standard section collision (`.data` BSS override + default `.data`).
    {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut m = ObjectModule::new(target);
        m.data
            .push(make_data(1, "d1", Linkage::Global, SectionKind::Data, vec![1; 4], 0));
        let mut d2 = make_data(2, "d2", Linkage::Global, SectionKind::Bss, Vec::new(), 8);
        d2.section_override = Some(".data".into());
        m.data.push(d2);
        assert!(matches!(
            write_object(&target, &m, &opts),
            Err(ObjectError::InvalidSectionName { .. })
        ));
    }
}

/// Defect 10: `CfiOp::Offset` must require `offset <= 0 && offset % 8 == 0`.
#[test]
fn defect_10_cfi_offset_alignment_and_sign_validation() {
    let opts = ObjectOptions::default();

    for bad_offset in [-4i64, -1, -12, 8, 16] {
        // ELF DwarfCfi
        let elf = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut m = ObjectModule::new(elf);
        let mut f = empty_fn(1, "f", Linkage::Global, vec![0xc3; 4], false);
        f.unwind = Some(UnwindRecord::DwarfCfi {
            cfi_ops: vec![CfiOp::Offset {
                reg: 6,
                offset: bad_offset,
            }],
            lsda: None,
            personality: None,
        });
        m.functions.push(f);
        assert!(matches!(
            write_object(&elf, &m, &opts),
            Err(ObjectError::InvalidUnwindRecord { .. })
        ));

        // Mach-O MachoCompact fallback_cfi
        let mac = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = ObjectModule::new(mac);
        let mut f = empty_fn(1, "f", Linkage::Global, vec![0; 4], false);
        f.unwind = Some(UnwindRecord::MachoCompact {
            encoding: UNWIND_ARM64_MODE_DWARF,
            fallback_cfi: Some(vec![CfiOp::Offset {
                reg: 30,
                offset: bad_offset,
            }]),
            lsda: None,
            personality: None,
        });
        m.functions.push(f);
        assert!(matches!(
            write_object(&mac, &m, &opts),
            Err(ObjectError::InvalidUnwindRecord { .. })
        ));
    }
}

/// Defect 11: LSDA without any effective personality (both `func.personality` and
/// `module.personality` are `None`) must be rejected cleanly.
#[test]
fn defect_11_lsda_without_effective_personality_rejected() {
    let opts = ObjectOptions::default();
    let sample_lsda = ItaniumLsda {
        call_sites: vec![ItaniumCallSite {
            start: 0,
            length: 4,
            landing_pad: 4,
            action: 0,
        }],
        actions: Vec::new(),
        type_table: Vec::new(),
        filter_table: Vec::new(),
    };

    // 1. ELF DwarfCfi without personality -> Err.
    let elf = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut m = ObjectModule::new(elf);
    let mut f = empty_fn(1, "f", Linkage::Global, vec![0xc3; 8], false);
    f.unwind = Some(UnwindRecord::DwarfCfi {
        cfi_ops: Vec::new(),
        lsda: Some(sample_lsda.clone()),
        personality: None,
    });
    m.functions.push(f);
    assert!(matches!(
        write_object(&elf, &m, &opts),
        Err(ObjectError::InvalidUnwindRecord { .. })
    ));

    // Providing `module.personality` makes it valid!
    m.extern_symbols.push(make_sym(
        99,
        "rust_eh_personality",
        Linkage::External,
        SymbolKind::Function,
    ));
    m.personality = Some(ObjSymbolId(99));
    assert!(write_object(&elf, &m, &opts).is_ok());

    // 2. Mach-O DwarfCfi and MachoCompact without personality -> Err.
    let mac = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for unw in [
        UnwindRecord::DwarfCfi {
            cfi_ops: Vec::new(),
            lsda: Some(sample_lsda.clone()),
            personality: None,
        },
        UnwindRecord::MachoCompact {
            encoding: UNWIND_ARM64_MODE_DWARF,
            fallback_cfi: Some(Vec::new()),
            lsda: Some(sample_lsda),
            personality: None,
        },
    ] {
        let mut m = ObjectModule::new(mac);
        let mut f = empty_fn(1, "f", Linkage::Global, vec![0; 8], false);
        f.unwind = Some(unw);
        m.functions.push(f);
        assert!(matches!(
            write_object(&mac, &m, &opts),
            Err(ObjectError::InvalidUnwindRecord { .. })
        ));
    }
}

/// Defect 12: Windows ARM64 `.xdata` / `.pdata` ABI bounds validation.
#[test]
fn defect_12_win_arm64_xdata_abi_bounds_validation() {
    let target = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
    let opts = ObjectOptions::default();

    let run = |bytes_len: usize, data: WinArm64UnwindData| {
        let mut m = ObjectModule::new(target);
        let mut f = empty_fn(1, "arm64_fn", Linkage::Global, vec![0u8; bytes_len], false);
        f.align = 4;
        f.unwind = Some(UnwindRecord::WinArm64Unwind {
            packed_or_xdata: data,
            handler: None,
            seh_func_info: None,
        });
        m.functions.push(f);
        write_object(&target, &m, &opts)
    };

    // 1. Function length not a multiple of 4.
    assert!(matches!(
        run(6, WinArm64UnwindData::Packed(0x0000_0021)),
        Err(ObjectError::InvalidUnwindRecord { .. })
    ));

    // 2. Function length exceeds `0x3_ffff * 4`.
    assert!(matches!(
        run(0x3_ffff * 4 + 4, WinArm64UnwindData::Packed(0x0000_0021)),
        Err(ObjectError::InvalidUnwindRecord { .. })
    ));

    // 3. `Packed(w)` with `(w & 0x3) == 0`.
    assert!(matches!(
        run(16, WinArm64UnwindData::Packed(0x0000_0020)),
        Err(ObjectError::InvalidUnwindRecord { .. })
    ));

    // 4. `unwind_codes.len() > 1020`.
    assert!(matches!(
        run(
            16,
            WinArm64UnwindData::Extended {
                epilog_in_header: true,
                epilog_scopes: Vec::new(),
                unwind_codes: vec![0xe4; 1021],
            }
        ),
        Err(ObjectError::InvalidUnwindRecord { .. })
    ));

    // 5. `epilog_scopes.len() > 65535`.
    assert!(matches!(
        run(
            16,
            WinArm64UnwindData::Extended {
                epilog_in_header: false,
                epilog_scopes: vec![
                    WinArm64EpilogScope {
                        start_offset: 4,
                        start_index: 0,
                    };
                    65_536
                ],
                unwind_codes: vec![0xe4],
            }
        ),
        Err(ObjectError::InvalidUnwindRecord { .. })
    ));

    // 6. `epilog_scope.start_index > 1023`.
    assert!(matches!(
        run(
            16,
            WinArm64UnwindData::Extended {
                epilog_in_header: false,
                epilog_scopes: vec![WinArm64EpilogScope {
                    start_offset: 8,
                    start_index: 1024,
                }],
                unwind_codes: vec![0xe4],
            }
        ),
        Err(ObjectError::InvalidUnwindRecord { .. })
    ));

    // 7. `epilog_scope.start_offset` misaligned or exceeding function length.
    assert!(matches!(
        run(
            16,
            WinArm64UnwindData::Extended {
                epilog_in_header: false,
                epilog_scopes: vec![WinArm64EpilogScope {
                    start_offset: 6,
                    start_index: 0,
                }],
                unwind_codes: vec![0xe4],
            }
        ),
        Err(ObjectError::InvalidUnwindRecord { .. })
    ));
    assert!(matches!(
        run(
            16,
            WinArm64UnwindData::Extended {
                epilog_in_header: false,
                epilog_scopes: vec![WinArm64EpilogScope {
                    start_offset: 20,
                    start_index: 0,
                }],
                unwind_codes: vec![0xe4],
            }
        ),
        Err(ObjectError::InvalidUnwindRecord { .. })
    ));

    // 8. Exact upper-boundary valid Extended record succeeds cleanly.
    assert!(
        run(
            16,
            WinArm64UnwindData::Extended {
                epilog_in_header: false,
                epilog_scopes: vec![WinArm64EpilogScope {
                    start_offset: 12,
                    start_index: 1023,
                }],
                unwind_codes: vec![0xe4; 1020],
            }
        )
        .is_ok()
    );
}

/// Defect 13: Safe ICF and `fold_rodata` must NEVER remap a `Linkage::Local` function or
/// rodata symbol onto a `Linkage::Weak` canonical symbol.
#[test]
fn defect_13_safe_icf_never_remaps_local_onto_weak() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let opts = ObjectOptions {
        unwind_info: false,
        fold_identical: true,
        fold_rodata: true,
        cold_section_split: false,
        emit_addrsig: false,
        debug_format: DebugFormat::None,
        ..ObjectOptions::default()
    };

    for weak_addr_sig in [false, true] {
        let mut m = ObjectModule::new(target);

        let body = vec![0x48, 0x89, 0xf8, 0xc3, 0x90, 0x90, 0x90, 0x90];
        // Weak function sorts BEFORE Local functions alphabetically!
        m.functions.push(empty_fn(
            1,
            "aaa_weak_fn",
            Linkage::Weak,
            body.clone(),
            weak_addr_sig,
        ));
        m.functions.push(empty_fn(
            2,
            "zzz_local_fn_1",
            Linkage::Local,
            body.clone(),
            false,
        ));
        m.functions.push(empty_fn(
            3,
            "zzz_local_fn_2",
            Linkage::Local,
            body,
            false,
        ));

        // Weak rodata sorts BEFORE Local rodata alphabetically!
        let ro_bytes = 0x1122_3344_5566_7788u64.to_le_bytes().to_vec();
        let mut weak_ro = make_data(
            10,
            "aaa_weak_ro",
            Linkage::Weak,
            SectionKind::Rodata,
            ro_bytes.clone(),
            0,
        );
        weak_ro.address_significant = weak_addr_sig;
        m.data.push(weak_ro);
        m.data.push(make_data(
            11,
            "zzz_local_ro",
            Linkage::Local,
            SectionKind::Rodata,
            ro_bytes,
            0,
        ));

        // Caller calls `zzz_local_fn_2` and references `zzz_local_ro`.
        let mut caller = empty_fn(4, "caller", Linkage::Global, vec![0x90; 16], false);
        caller.relocs.push(Relocation {
            offset: 1,
            symbol: ObjSymbolId(3),
            kind: RelocKind::CallRel32,
            addend: 0,
        });
        caller.relocs.push(Relocation {
            offset: 8,
            symbol: ObjSymbolId(11),
            kind: RelocKind::PcRel32,
            addend: -4,
        });
        m.functions.push(caller);

        let bytes = write_object(&target, &m, &opts).unwrap();
        let parsed = File::parse(&*bytes).unwrap();

        // `zzz_local_fn_1` and `zzz_local_ro` MUST survive (never remapped to `aaa_weak_*`)!
        assert!(parsed.symbol_by_name("aaa_weak_fn").is_some());
        assert!(parsed.symbol_by_name("zzz_local_fn_1").is_some());
        // `zzz_local_fn_2` folds into `zzz_local_fn_1` (NOT `aaa_weak_fn`)!
        assert!(parsed.symbol_by_name("zzz_local_fn_2").is_none());
        assert!(parsed.symbol_by_name("zzz_local_ro").is_some());

        let text = parsed.section_by_name(".text").unwrap();
        let reloc_targets: Vec<String> = text
            .relocations()
            .map(|(_, r)| match r.target() {
                RelocationTarget::Symbol(idx) => parsed
                    .symbol_by_index(idx)
                    .unwrap()
                    .name()
                    .unwrap()
                    .to_owned(),
                _ => String::new(),
            })
            .collect();
        assert!(
            !reloc_targets.contains(&"aaa_weak_fn".to_owned()),
            "Local function must NEVER be remapped onto Weak symbol"
        );
        assert!(
            !reloc_targets.contains(&"aaa_weak_ro".to_owned()),
            "Local rodata must NEVER be remapped onto Weak symbol"
        );
        assert!(
            reloc_targets.contains(&"zzz_local_fn_1".to_owned()),
            "expected Local duplicate to fold onto surviving Local canonical"
        );
        assert!(
            reloc_targets.contains(&"zzz_local_ro".to_owned()),
            "expected Local rodata reference to stay on zzz_local_ro"
        );
    }
}

#[test]
fn win64_unwind_flags_respect_eh_and_uhandler_and_validate_handler() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let opts = ObjectOptions::default();

    // 1. UHANDLER-only handler without SEH FuncInfo must emit flags = 0x02 (not 0x03).
    let mut m = ObjectModule::new(target);
    m.extern_symbols
        .push(make_sym(10, "__C_specific_handler", Linkage::External, SymbolKind::Function));
    let mut f = empty_fn(1, "uhandler_only", Linkage::Global, vec![0xc3; 8], false);
    f.unwind = Some(UnwindRecord::Win64Unwind {
        begin_offset: 0, prolog_size: 4,
        frame_reg: 0,
        frame_offset: 0,
        codes: vec![Win64UnwindCode::AllocSmall {
            prolog_offset: 4,
            size: 32,
        }],
        handler: Some(ObjSymbolId(10)),
        eh_handler: false,
        unwind_handler: true,
        seh_func_info: None,
        chained_parent: None,
    });
    m.functions.push(f);
    let bytes = write_object(&target, &m, &opts).unwrap();
    let parsed = File::parse(&*bytes).unwrap();
    let xdata = parsed.section_by_name(".xdata").unwrap().data().unwrap();
    let version_and_flags = xdata[0];
    assert_eq!(version_and_flags & 0x07, 1, "expected UNWIND_INFO version 1");
    assert_eq!(
        version_and_flags >> 3,
        0x02,
        "expected UNW_FLAG_UHANDLER (0x02) only, got {:#x}",
        version_and_flags >> 3
    );

    // 2. Handler without either eh_handler or unwind_handler (and no seh_func_info) must fail validation.
    let mut m2 = ObjectModule::new(target);
    m2.extern_symbols
        .push(make_sym(10, "__C_specific_handler", Linkage::External, SymbolKind::Function));
    let mut f2 = empty_fn(1, "missing_flags", Linkage::Global, vec![0xc3; 8], false);
    f2.unwind = Some(UnwindRecord::Win64Unwind {
        begin_offset: 0, prolog_size: 4,
        frame_reg: 0,
        frame_offset: 0,
        codes: Vec::new(),
        handler: Some(ObjSymbolId(10)),
        eh_handler: false,
        unwind_handler: false,
        seh_func_info: None,
        chained_parent: None,
    });
    m2.functions.push(f2);
    assert!(matches!(
        write_object(&target, &m2, &opts),
        Err(ObjectError::InvalidUnwindRecord { .. })
    ));

    // 3. Explicit flag with handler: None must fail validation.
    let mut m3 = ObjectModule::new(target);
    let mut f3 = empty_fn(1, "flag_no_handler", Linkage::Global, vec![0xc3; 8], false);
    f3.unwind = Some(UnwindRecord::Win64Unwind {
        begin_offset: 0, prolog_size: 4,
        frame_reg: 0,
        frame_offset: 0,
        codes: Vec::new(),
        handler: None,
        eh_handler: true,
        unwind_handler: false,
        seh_func_info: None,
        chained_parent: None,
    });
    m3.functions.push(f3);
    assert!(matches!(
        write_object(&target, &m3, &opts),
        Err(ObjectError::InvalidUnwindRecord { .. })
    ));

    // 4. SEH FuncInfo with handler: None falls back to module.personality cleanly.
    let mut m4 = ObjectModule::new(target);
    m4.extern_symbols.push(make_sym(
        10,
        "__CxxFrameHandler3",
        Linkage::External,
        SymbolKind::Function,
    ));
    m4.personality = Some(ObjSymbolId(10));
    let mut f4 = empty_fn(1, "seh_module_personality", Linkage::Global, vec![0xc3; 8], false);
    f4.unwind = Some(UnwindRecord::Win64Unwind {
        begin_offset: 0, prolog_size: 4,
        frame_reg: 5,
        frame_offset: 0,
        codes: vec![Win64UnwindCode::AllocSmall {
            prolog_offset: 4,
            size: 32,
        }],
        handler: None,
        eh_handler: false,
        unwind_handler: false,
        seh_func_info: Some(wz_obj::MsvcSehFuncInfo::default()),
        chained_parent: None,
    });
    m4.functions.push(f4);
    let bytes4 = write_object(&target, &m4, &opts)
        .expect("SEH FuncInfo with module.personality fallback must succeed");
    let parsed4 = File::parse(&*bytes4).unwrap();
    let pdata4 = parsed4.section_by_name(".pdata").unwrap().data().unwrap();
    let xdata_off = u32::from_le_bytes(pdata4[8..12].try_into().unwrap()) as usize;
    let xdata4 = parsed4.section_by_name(".xdata").unwrap().data().unwrap();
    assert_eq!(xdata4[xdata_off] & 0x07, 1, "expected UNWIND_INFO version 1");
    assert_eq!(
        xdata4[xdata_off] >> 3,
        0x03,
        "empty SEH FuncInfo defaults to EHANDLER|UHANDLER"
    );
}

#[test]
fn macho_build_version_honors_custom_min_os_and_sdk() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = ObjectModule::new(target);
    m.functions.push(empty_fn(
        1,
        "_custom_ver_fn",
        Linkage::Global,
        vec![0xc0, 0x03, 0x5f, 0xd6],
        false,
    ));
    let opts = ObjectOptions {
        macho_min_os: Some((11, 0, 0)),
        macho_sdk: Some((14, 5, 1)),
        ..ObjectOptions::default()
    };
    let bytes = write_object(&target, &m, &opts).unwrap();
    // LC_BUILD_VERSION = 0x32, cmdsize = 24, platform = PLATFORM_MACOS (1), minos, sdk.
    let expected_minos: u32 = 11 << 16;
    let expected_sdk: u32 = (14 << 16) | (5 << 8) | 1;
    let mut found = false;
    for win in bytes.windows(20) {
        if u32::from_le_bytes(win[0..4].try_into().unwrap()) == 0x32
            && u32::from_le_bytes(win[8..12].try_into().unwrap()) == 1
        {
            assert_eq!(u32::from_le_bytes(win[12..16].try_into().unwrap()), expected_minos);
            assert_eq!(u32::from_le_bytes(win[16..20].try_into().unwrap()), expected_sdk);
            found = true;
            break;
        }
    }
    assert!(found, "LC_BUILD_VERSION load command not found in Mach-O output");
}

#[test]
fn coff_suffixed_text_sections_emit_matching_suffixed_pdata_sections() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut m = ObjectModule::new(target);

    let unwind_rec = || {
        Some(UnwindRecord::Win64Unwind {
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
        })
    };

    let mut f_hot = empty_fn(1, "hot_fn", Linkage::Global, vec![0xc3; 8], false);
    f_hot.unwind = unwind_rec();

    let mut f_cold = empty_fn(2, "cold_fn", Linkage::Global, vec![0x90, 0xc3, 0x90, 0x90], false);
    f_cold.cold = true;
    f_cold.unwind = unwind_rec();

    let mut f_custom = empty_fn(3, "custom_fn", Linkage::Global, vec![0xc3; 12], false);
    f_custom.section_override = Some(".text$foo".to_owned());
    f_custom.unwind = unwind_rec();

    m.functions.push(f_hot);
    m.functions.push(f_cold);
    m.functions.push(f_custom);

    let opts = ObjectOptions {
        cold_section_split: true,
        ..ObjectOptions::default()
    };
    let bytes = write_object(&target, &m, &opts).expect("COFF emit failed");
    let parsed = File::parse(&*bytes).expect("COFF parse failed");

    let pdata = parsed.section_by_name(".pdata").expect("missing .pdata");
    assert_eq!(pdata.data().unwrap().len(), 12);
    let pdata_unlikely = parsed
        .section_by_name(".pdata$unlikely")
        .expect("missing .pdata$unlikely for cold function");
    assert_eq!(pdata_unlikely.data().unwrap().len(), 12);
    let pdata_foo = parsed
        .section_by_name(".pdata$foo")
        .expect("missing .pdata$foo for .text$foo section_override");
    assert_eq!(pdata_foo.data().unwrap().len(), 12);
}

#[test]
fn coff_comdat_attaches_associative_unwind_and_preserves_tls_dollar_name() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut m = ObjectModule::new(target);

    let mut f = empty_fn(1, "weak_comdat_fn", Linkage::Weak, vec![0xc3; 8], false);
    f.comdat = Some("weak_comdat_fn".to_owned());
    f.unwind = Some(UnwindRecord::Win64Unwind {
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
    });
    m.functions.push(f);

    let mut tls_obj = DataObject {
        symbol: SymbolDecl {
            id: ObjSymbolId(2),
            name: "_RNvCs_tls_comdat".to_owned(),
            linkage: Linkage::Weak,
            visibility: Visibility::Default,
            kind: SymbolKind::Tls,
            weak_import: false,
            verbatim_name: false,
        },
        section: SectionKind::TlsData,
        section_override: None,
        comdat: Some("_RNvCs_tls_comdat".to_owned()),
        align: 8,
        bytes: 0u64.to_le_bytes().to_vec(),
        zero_fill_len: 0,
        relocs: Vec::new(),
        address_significant: true,
    };
    tls_obj.bytes[0] = 7;
    m.data.push(tls_obj);

    let bytes = write_object(&target, &m, &ObjectOptions::default()).expect("COFF emit failed");
    let parsed = File::parse(&*bytes).expect("COFF parse failed");

    // COMDAT TLS section must stay named `.tls$` (never `.tls$_...` which sorts past `.tls$ZZZ`).
    assert!(
        parsed.section_by_name(".tls$").is_some(),
        "COMDAT TLS data must use `.tls$` section name"
    );
    assert!(
        parsed
            .sections()
            .all(|s| !s.name().unwrap_or("").starts_with(".tls$_")),
        "COMDAT TLS section name must never sort past MSVC `.tls$ZZZ` sentinel"
    );

    // Function COMDAT must include its `.text` and associative `.pdata` sections in the same
    // group, while plain `UNWIND_INFO` (no handler/SEH/chained_parent) is deduplicated into
    // shared `.xdata` rather than allocating a per-function `.xdata` section.
    use object::ObjectComdat;
    let mut fn_comdat_sections = Vec::new();
    for comdat in parsed.comdats() {
        let names: Vec<String> = comdat
            .sections()
            .filter_map(|sid| parsed.section_by_index(sid).ok()?.name().ok().map(str::to_owned))
            .collect();
        if names.iter().any(|n| n.starts_with(".text")) {
            fn_comdat_sections = names;
        }
    }
    assert!(
        fn_comdat_sections.iter().any(|n| n.starts_with(".pdata")),
        "COMDAT function group missing associative .pdata: {fn_comdat_sections:?}"
    );
    assert!(
        !fn_comdat_sections.iter().any(|n| n.starts_with(".xdata")),
        "plain Win64 COMDAT should share deduplicated .xdata instead of per-group .xdata: {fn_comdat_sections:?}"
    );
    assert!(
        parsed.section_by_name(".xdata").is_some(),
        "shared deduplicated .xdata section missing"
    );
}

#[test]
fn elf_retained_custom_section_sets_shf_gnu_retain_and_osabi_gnu() {
    use object::ObjectSection;
    use wz_obj::{DataObject, SectionKind};

    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut module = ObjectModule::new(target);
    module.data.push(DataObject {
        symbol: make_sym(1, "SLOT_ONE", Linkage::Local, SymbolKind::Data),
        section: SectionKind::Rodata,
        bytes: 0x1122_3344_5566_7788u64.to_le_bytes().to_vec(),
        zero_fill_len: 0,
        align: 8,
        relocs: Vec::new(),
        address_significant: true,
        comdat: None,
        section_override: Some("whz_tbl".into()),
    });
    module.retained_symbols.push(ObjSymbolId(1));

    let bytes = write_object(&target, &module, &ObjectOptions::default())
        .expect("ELF retained section emission failed");
    assert_eq!(bytes[7], object::elf::ELFOSABI_GNU, "ELFOSABI_GNU required when SHF_GNU_RETAIN is set");
    let parsed = File::parse(&*bytes).expect("ELF parse failed");
    let sec = parsed.section_by_name("whz_tbl").expect("custom section whz_tbl missing");
    let object::SectionFlags::Elf { sh_flags } = sec.flags() else {
        panic!("expected ELF section flags");
    };
    assert_ne!(sh_flags & 0x0020_0000, 0, "whz_tbl must carry SHF_GNU_RETAIN");
}

#[test]
fn macho_retained_custom_section_sets_no_dead_strip_flags() {
    use object::{ObjectSection, ObjectSymbol, SymbolFlags};
    use wz_obj::{DataObject, SectionKind};

    for triple in ["aarch64-apple-darwin", "x86_64-apple-darwin"] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut module = ObjectModule::new(target);
        module.data.push(DataObject {
            symbol: make_sym(1, "SLOT_ONE", Linkage::Local, SymbolKind::Data),
            section: SectionKind::Rodata,
            bytes: 0x1122_3344_5566_7788u64.to_le_bytes().to_vec(),
            zero_fill_len: 0,
            align: 8,
            relocs: Vec::new(),
            address_significant: true,
            comdat: None,
            section_override: Some("__DATA,__whz_tbl".into()),
        });
        module.retained_symbols.push(ObjSymbolId(1));

        let bytes = write_object(&target, &module, &ObjectOptions::default())
            .expect("Mach-O retained section emission failed");
        let parsed = File::parse(&*bytes).expect("Mach-O parse failed");
        let sec = parsed
            .section_by_name("__whz_tbl")
            .expect("custom section __whz_tbl missing");
        let SectionFlags::MachO { flags } = sec.flags() else {
            panic!("expected Mach-O section flags on {triple}");
        };
        assert_ne!(
            flags & macho::S_ATTR_NO_DEAD_STRIP,
            0,
            "__whz_tbl must carry S_ATTR_NO_DEAD_STRIP on {triple}"
        );
        let sym = parsed
            .symbols()
            .find(|s| s.name().ok() == Some("_SLOT_ONE"))
            .expect("_SLOT_ONE symbol missing");
        let SymbolFlags::MachO { n_desc } = sym.flags() else {
            panic!("expected Mach-O symbol flags on {triple}");
        };
        assert_ne!(
            n_desc & macho::N_NO_DEAD_STRIP,
            0,
            "_SLOT_ONE must carry N_NO_DEAD_STRIP on {triple}"
        );
    }
}

#[test]
fn coff_per_symbol_comdats_xdata_dedup_leaf_omission_seh_leader_and_drectve() {
    use object::read::coff::CoffFile;
    use object::{ComdatKind, ObjectComdat, ObjectSection, ObjectSymbol, SymbolScope};
    use wz_obj::{
        MSVC_EH_MAGIC_NUMBER, MsvcHandlerType, MsvcSehFuncInfo, MsvcTryBlockMapEntry,
        MsvcUnwindMapEntry,
    };

    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut module = ObjectModule::new(target);
    module.extern_symbols.push(make_sym(
        900,
        "__CxxFrameHandler3",
        Linkage::External,
        SymbolKind::Function,
    ));

    let same_plain_unwind = || {
        Some(UnwindRecord::Win64Unwind {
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
        })
    };

    // Two plain functions with identical UNWIND_INFO (should dedup to 1 record in shared .xdata).
    let mut global_hot = empty_fn(1, "global_hot", Linkage::Global, vec![0xc3; 8], false);
    global_hot.unwind = same_plain_unwind();
    let mut local_cold = empty_fn(2, "local_cold", Linkage::Local, vec![0xc3; 8], false);
    local_cold.cold = true;
    local_cold.unwind = same_plain_unwind();

    // Frameless leaf function (should omit .pdata and .xdata completely).
    let mut leaf = empty_fn(3, "frameless_leaf", Linkage::Global, vec![0xc3; 4], false);
    leaf.unwind = Some(UnwindRecord::Win64Unwind {
        begin_offset: 0, prolog_size: 0,
        frame_reg: 0,
        frame_offset: 0,
        codes: Vec::new(),
        handler: None,
        eh_handler: false,
        unwind_handler: false,
        seh_func_info: None,
        chained_parent: None,
    });

    // SEH parent + funclets whose `?` names sort alphabetically before `_RNv_parent`.
    let mut dtor = empty_fn(4, "?dtor$0@0@_RNv_parent", Linkage::Local, vec![0xc3; 8], false);
    dtor.unwind = same_plain_unwind();
    let mut catch = empty_fn(5, "?catch$1@0@_RNv_parent", Linkage::Local, vec![0xc3; 8], false);
    catch.unwind = same_plain_unwind();
    let mut parent = empty_fn(6, "_RNv_parent", Linkage::Global, vec![0x90; 16], false);
    parent.unwind = Some(UnwindRecord::Win64Unwind {
        begin_offset: 0, prolog_size: 4,
        frame_reg: 5,
        frame_offset: 0,
        codes: vec![Win64UnwindCode::AllocSmall {
            prolog_offset: 4,
            size: 40,
        }],
        handler: Some(ObjSymbolId(900)),
        eh_handler: true,
        unwind_handler: true,
        seh_func_info: Some(MsvcSehFuncInfo {
            magic_number: MSVC_EH_MAGIC_NUMBER,
            max_state: 1,
            unwind_map: vec![MsvcUnwindMapEntry {
                to_state: -1,
                action: Some(ObjSymbolId(4)),
            }],
            try_blocks: vec![MsvcTryBlockMapEntry {
                try_low: 0,
                try_high: 0,
                catch_high: 0,
                handlers: vec![MsvcHandlerType {
                    adjectives: 0,
                    type_desc: None,
                    catch_obj_disp: 0,
                    catch_handler: ObjSymbolId(5),
                    disp_frame: 0,
                }],
            }],
            ip_to_state: Vec::new(),
            disp_unwind_help: 0,
            eh_flags: 1,
        }),
        chained_parent: None,
    });

    module
        .functions
        .extend([global_hot, local_cold, leaf, dtor, catch, parent]);

    // Data: rodata, data, bss, tls, common, init_array, retained global, retained local.
    let mut common = make_data(14, "comm_sym", Linkage::Common, SectionKind::Bss, Vec::new(), 16);
    common.align = 8;
    module.data.extend([
        make_data(10, "ro_item", Linkage::Global, SectionKind::Rodata, b"abc".to_vec(), 0),
        make_data(11, "rw_item", Linkage::Local, SectionKind::Data, b"xyz".to_vec(), 0),
        make_data(12, "bss_item", Linkage::Global, SectionKind::Bss, Vec::new(), 32),
        make_data(13, "_RNv_tls_item", Linkage::Global, SectionKind::TlsData, vec![7; 8], 0),
        common,
        make_data(15, "init_slot", Linkage::Local, SectionKind::InitArray, vec![0; 8], 0),
        make_data(16, "USED_GLOBAL", Linkage::Global, SectionKind::Rodata, vec![1; 8], 0),
        make_data(17, "USED_LOCAL", Linkage::Local, SectionKind::Rodata, vec![2; 8], 0),
    ]);
    module.retained_symbols.extend([ObjSymbolId(16), ObjSymbolId(17)]);

    let opts = ObjectOptions {
        unwind_info: true,
        cold_section_split: true,
        emit_per_symbol_comdats: true,
        debug_format: DebugFormat::None,
        ..ObjectOptions::default()
    };
    let bytes = write_object(&target, &module, &opts).expect("COFF emit failed");
    let parsed: CoffFile<'_> = CoffFile::parse(bytes.as_slice()).expect("COFF parse failed");

    // Helper: find COMDAT containing a named symbol.
    let find_comdat_of = |sym_name: &str| {
        let sym = parsed
            .symbols()
            .find(|s| s.name().ok() == Some(sym_name))
            .unwrap_or_else(|| panic!("missing symbol {sym_name}"));
        let sec_idx = sym.section_index().expect("symbol must be in a section");
        parsed.comdats().find(|c| c.sections().any(|s| s == sec_idx))
    };

    // 1. Check `global_hot` -> `.text$mn`, associative `.pdata$mn`, NoDuplicates, EXTERNAL leader.
    let hot_comdat = find_comdat_of("global_hot").expect("global_hot must be COMDAT");
    assert_eq!(hot_comdat.kind(), ComdatKind::NoDuplicates);
    assert_eq!(hot_comdat.name().unwrap(), "global_hot");
    let hot_secs: Vec<_> = hot_comdat
        .sections()
        .map(|s| parsed.section_by_index(s).unwrap().name().unwrap().to_owned())
        .collect();
    assert!(hot_secs.contains(&".text$mn".to_owned()), "{hot_secs:?}");
    assert!(hot_secs.contains(&".pdata$mn".to_owned()), "{hot_secs:?}");
    assert!(!hot_secs.contains(&".xdata".to_owned()), "plain unwind must share .xdata: {hot_secs:?}");

    // 2. Check `local_cold` -> `.text$unlikely`, `.pdata$unlikely`, NoDuplicates, STATIC leader!
    let cold_sym = parsed.symbols().find(|s| s.name().ok() == Some("local_cold")).unwrap();
    assert_eq!(cold_sym.scope(), SymbolScope::Compilation, "local COMDAT leader must stay STATIC");
    assert!(!cold_sym.is_global());
    let cold_comdat = find_comdat_of("local_cold").expect("local_cold must be COMDAT");
    assert_eq!(cold_comdat.kind(), ComdatKind::NoDuplicates);
    let cold_secs: Vec<_> = cold_comdat
        .sections()
        .map(|s| parsed.section_by_index(s).unwrap().name().unwrap().to_owned())
        .collect();
    assert!(cold_secs.contains(&".text$unlikely".to_owned()), "{cold_secs:?}");
    assert!(cold_secs.contains(&".pdata$unlikely".to_owned()), "{cold_secs:?}");

    // 3. Shared `.xdata` deduplicates the 4 identical plain Win64 UNWIND_INFO records into 8 bytes!
    let shared_xdata = parsed
        .sections()
        .find(|s| {
            s.name().ok() == Some(".xdata")
                && !parsed.comdats().any(|c| c.sections().any(|cs| cs == s.index()))
        })
        .expect("missing shared non-COMDAT .xdata");
    assert_eq!(
        shared_xdata.data().unwrap().len(),
        8,
        "identical plain Win64 UNWIND_INFO records must deduplicate to a single 8-byte entry"
    );

    // 4. Frameless leaf has NO `.pdata` entry anywhere in the object.
    let leaf_comdat = find_comdat_of("frameless_leaf").expect("leaf must be COMDAT");
    let leaf_secs: Vec<_> = leaf_comdat
        .sections()
        .map(|s| parsed.section_by_index(s).unwrap().name().unwrap().to_owned())
        .collect();
    assert_eq!(leaf_secs, vec![".text$mn".to_owned()]);

    // 5. SEH parent `_RNv_parent` is the COMDAT leader (NOT `?catch$`/`?dtor$`), with both
    //    funclets, their `.pdata`, and associative `.xdata` attached directly to its group.
    let seh_comdat = find_comdat_of("_RNv_parent").expect("_RNv_parent must be COMDAT");
    assert_eq!(seh_comdat.kind(), ComdatKind::NoDuplicates);
    assert_eq!(seh_comdat.name().unwrap(), "_RNv_parent");
    assert_eq!(
        find_comdat_of("?dtor$0@0@_RNv_parent").unwrap().name().unwrap(),
        "_RNv_parent"
    );
    assert_eq!(
        find_comdat_of("?catch$1@0@_RNv_parent").unwrap().name().unwrap(),
        "_RNv_parent"
    );
    let seh_secs: Vec<_> = seh_comdat
        .sections()
        .map(|s| parsed.section_by_index(s).unwrap().name().unwrap().to_owned())
        .collect();
    assert_eq!(seh_secs.iter().filter(|n| n.as_str() == ".text$mn").count(), 3);
    assert_eq!(seh_secs.iter().filter(|n| n.as_str() == ".pdata$mn").count(), 3);
    assert_eq!(seh_secs.iter().filter(|n| n.as_str() == ".xdata").count(), 1);

    // 6. Data sections: `.rdata$r`, `.data$r`, `.bss$r`, `.tls$` in NoDuplicates COMDATs;
    //    `InitArray` and retained items stay non-COMDAT; `.drectve` includes only `USED_GLOBAL`.
    let sec_name_of = |sym_name: &str| {
        let sym = parsed.symbols().find(|s| s.name().ok() == Some(sym_name)).unwrap();
        parsed
            .section_by_index(sym.section_index().unwrap())
            .unwrap()
            .name()
            .unwrap()
            .to_owned()
    };
    assert_eq!(sec_name_of("ro_item"), ".rdata$r");
    assert_eq!(sec_name_of("rw_item"), ".data$r");
    assert_eq!(sec_name_of("bss_item"), ".bss$r");
    assert_eq!(sec_name_of("_RNv_tls_item"), ".tls$");
    assert!(find_comdat_of("ro_item").is_some());
    assert!(find_comdat_of("rw_item").is_some());
    assert!(find_comdat_of("bss_item").is_some());
    assert!(find_comdat_of("_RNv_tls_item").is_some());
    assert!(find_comdat_of("init_slot").is_none());
    assert!(find_comdat_of("USED_GLOBAL").is_none());
    assert!(find_comdat_of("USED_LOCAL").is_none());

    let drectve = parsed.section_by_name(".drectve").expect("missing .drectve");
    let drectve_str = std::str::from_utf8(drectve.data().unwrap()).unwrap();
    assert!(drectve_str.contains("/INCLUDE:USED_GLOBAL"), "got {drectve_str:?}");
    assert!(!drectve_str.contains("USED_LOCAL"), "local static must not be in /INCLUDE: {drectve_str:?}");
}
