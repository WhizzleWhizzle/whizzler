//! Milestone 9A integration tests covering CodeView (C13) debugger parity and
//! PE/COFF + Windows ARM64 completeness across standard COFF and COFF BigObj.

use object::pe as coff;
use object::read::coff::{CoffFile, ImageSymbol};
use object::{
    File, LittleEndian, Object, ObjectComdat, ObjectSection, ObjectSymbol, RelocationFlags,
    RelocationTarget, SectionFlags, SymbolSection,
};
use wz_obj::{
    CV_SIGNATURE_C13, DEBUG_S_FILECHKSMS, DEBUG_S_LINES, DEBUG_S_STRINGTABLE, DEBUG_S_SYMBOLS,
    DataObject, DebugBaseEncoding, DebugFile, DebugFormat, DebugInfo, DebugLocation, DebugMember,
    DebugType, DebugTypeId, DebugVariable, DefinedFunction, DwarfVersion, LineEntry, Linkage,
    MSVC_EH_MAGIC_NUMBER, MsvcSehFuncInfo, MsvcUnwindMapEntry, ObjSymbolId, ObjectError,
    ObjectModule, ObjectOptions, RelocKind, Relocation, SectionKind, SymbolDecl, SymbolKind,
    UnwindRecord, Visibility, Win64UnwindCode, WinArm64EpilogScope, WinArm64UnwindData,
    write_object,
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

fn decode_uleb128_stream(mut data: &[u8]) -> Vec<u64> {
    let mut out = Vec::new();
    while !data.is_empty() {
        let mut val = 0u64;
        let mut shift = 0u32;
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

/// Parses all `(subsection_kind, body_slice)` pairs from a C13 `.debug$S` payload.
fn parse_debug_s_subsections(ds: &[u8]) -> Vec<(u32, &[u8])> {
    assert!(ds.len() >= 4);
    assert_eq!(u32::from_le_bytes(ds[0..4].try_into().unwrap()), CV_SIGNATURE_C13);
    let mut out = Vec::new();
    let mut pos = 4usize;
    while pos + 8 <= ds.len() {
        let kind = u32::from_le_bytes(ds[pos..pos + 4].try_into().unwrap());
        let len = u32::from_le_bytes(ds[pos + 4..pos + 8].try_into().unwrap()) as usize;
        out.push((kind, &ds[pos + 8..pos + 8 + len]));
        pos += 8 + len;
        let rem = pos & 3;
        if rem != 0 {
            pos += 4 - rem;
        }
    }
    assert_eq!(pos, ds.len());
    out
}

/// Parses all `(offset_in_sub, rectyp, body_slice)` records from a `DEBUG_S_SYMBOLS` body.
fn parse_sym_records(body: &[u8]) -> Vec<(usize, u16, &[u8])> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 4 <= body.len() {
        let rlen = u16::from_le_bytes(body[pos..pos + 2].try_into().unwrap()) as usize;
        let rkind = u16::from_le_bytes(body[pos + 2..pos + 4].try_into().unwrap());
        out.push((pos, rkind, &body[pos + 4..pos + 2 + rlen]));
        pos += 2 + rlen;
    }
    assert_eq!(pos, body.len());
    out
}

/// Parses all `(type_index, leaf, body_slice)` records from a C13 `.debug$T` payload.
fn parse_debug_t_records(dt: &[u8]) -> Vec<(u32, u16, &[u8])> {
    assert!(dt.len() >= 4);
    assert_eq!(u32::from_le_bytes(dt[0..4].try_into().unwrap()), CV_SIGNATURE_C13);
    let mut out = Vec::new();
    let mut pos = 4usize;
    let mut ti = 0x1000u32;
    while pos + 4 <= dt.len() {
        let rlen = u16::from_le_bytes(dt[pos..pos + 2].try_into().unwrap()) as usize;
        let leaf = u16::from_le_bytes(dt[pos + 2..pos + 4].try_into().unwrap());
        out.push((ti, leaf, &dt[pos + 4..pos + 2 + rlen]));
        pos += 2 + rlen;
        ti += 1;
    }
    assert_eq!(pos, dt.len());
    out
}

fn decode_cv_numeric(buf: &[u8]) -> (i128, usize) {
    let tag = u16::from_le_bytes(buf[0..2].try_into().unwrap());
    match tag {
        v if v < 0x8000 => (i128::from(v), 2),
        0x8000 => (i128::from(buf[2] as i8), 3),
        0x8001 => (i128::from(i16::from_le_bytes(buf[2..4].try_into().unwrap())), 4),
        0x8002 => (i128::from(u16::from_le_bytes(buf[2..4].try_into().unwrap())), 4),
        0x8003 => (i128::from(i32::from_le_bytes(buf[2..6].try_into().unwrap())), 6),
        0x8004 => (i128::from(u32::from_le_bytes(buf[2..6].try_into().unwrap())), 6),
        0x8009 => (i128::from(i64::from_le_bytes(buf[2..10].try_into().unwrap())), 10),
        0x800a => (i128::from(u64::from_le_bytes(buf[2..10].try_into().unwrap())), 10),
        other => panic!("unexpected CodeView numeric leaf tag 0x{other:04x}"),
    }
}

#[test]
fn codeview_dwarf_reg_remap_x64_and_arm64() {
    // 1. x86_64 DWARF -> official Microsoft `cvconst.h` AMD64 register IDs.
    {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut m = ObjectModule::new(target);
        m.debug_info = Some(DebugInfo {
            producer: "wz".into(),
            comp_dir: "C:\\src".into(),
            main_file: "regs.rs".into(),
            files: Vec::new(),
            dwarf_version: DwarfVersion::V5,
            emit_codeview: true,
            types: vec![DebugType::Primitive {
                id: DebugTypeId(1),
                name: "u64".into(),
                byte_size: 8,
                encoding: DebugBaseEncoding::Unsigned,
            }],
        });
        let cases: &[(u16, u16)] = &[
            (0, 328),  // RAX
            (1, 331),  // RDX
            (2, 330),  // RCX
            (3, 329),  // RBX
            (4, 332),  // RSI
            (5, 333),  // RDI
            (6, 334),  // RBP
            (7, 335),  // RSP
            (8, 336),  // R8
            (15, 343), // R15
            (16, 33),  // RIP
            (17, 154), // XMM0
            (24, 161), // XMM7
            (25, 252), // XMM8
            (32, 259), // XMM15
            (330, 330), // already CV_AMD64_RCX passthrough
            (368, 368), // CV_AMD64_YMM0 passthrough
        ];
        let mut f = make_fn(1, "x64_regs", Linkage::Global, vec![0x90; 16], 16);
        for (i, &(dwarf_reg, _)) in cases.iter().enumerate() {
            f.local_vars.push(DebugVariable {
                name: format!("v_{i:02}"),
                is_param: false,
                type_id: DebugTypeId(1),
                location: DebugLocation::Register(dwarf_reg),
                scope_start: 0,
                scope_end: 16,
            });
        }
        m.functions.push(f);

        let bytes = write_object(&target, &m, &ObjectOptions::default()).unwrap();
        let parsed = File::parse(bytes.as_slice()).unwrap();
        let ds = parsed.section_by_name(".debug$S").unwrap().data().unwrap();
        let subs = parse_debug_s_subsections(ds);
        let sym_body = subs.iter().find(|(k, _)| *k == DEBUG_S_SYMBOLS).unwrap().1;
        let regs: Vec<u16> = parse_sym_records(sym_body)
            .into_iter()
            .filter(|(_, k, _)| *k == 0x1141) // S_DEFRANGE_REGISTER
            .map(|(_, _, body)| u16::from_le_bytes(body[0..2].try_into().unwrap()))
            .collect();
        let expected: Vec<u16> = cases.iter().map(|&(_, cv)| cv).collect();
        assert_eq!(regs, expected);
    }

    // 2. AArch64 DWARF -> official Microsoft `cvconst.h` ARM64 register IDs.
    {
        let target = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
        let mut m = ObjectModule::new(target);
        m.debug_info = Some(DebugInfo {
            producer: "wz".into(),
            comp_dir: "C:\\src".into(),
            main_file: "arm_regs.rs".into(),
            files: Vec::new(),
            dwarf_version: DwarfVersion::V5,
            emit_codeview: true,
            types: vec![DebugType::Primitive {
                id: DebugTypeId(1),
                name: "u64".into(),
                byte_size: 8,
                encoding: DebugBaseEncoding::Unsigned,
            }],
        });
        let cases: &[(u16, u16)] = &[
            (0, 50),   // X0
            (28, 78),  // X28
            (29, 79),  // FP
            (30, 80),  // LR
            (31, 81),  // SP
            (64, 180), // V0 -> Q0
            (95, 211), // V31 -> Q31
        ];
        let mut f = make_fn(1, "arm_regs", Linkage::Global, vec![0u8; 16], 4);
        for (i, &(dwarf_reg, _)) in cases.iter().enumerate() {
            f.local_vars.push(DebugVariable {
                name: format!("a_{i:02}"),
                is_param: false,
                type_id: DebugTypeId(1),
                location: DebugLocation::Register(dwarf_reg),
                scope_start: 0,
                scope_end: 16,
            });
        }
        m.functions.push(f);

        let bytes = write_object(&target, &m, &ObjectOptions::default()).unwrap();
        let parsed = File::parse(bytes.as_slice()).unwrap();
        let ds = parsed.section_by_name(".debug$S").unwrap().data().unwrap();
        let subs = parse_debug_s_subsections(ds);
        let sym_body = subs.iter().find(|(k, _)| *k == DEBUG_S_SYMBOLS).unwrap().1;
        let regs: Vec<u16> = parse_sym_records(sym_body)
            .into_iter()
            .filter(|(_, k, _)| *k == 0x1141)
            .map(|(_, _, body)| u16::from_le_bytes(body[0..2].try_into().unwrap()))
            .collect();
        let expected: Vec<u16> = cases.iter().map(|&(_, cv)| cv).collect();
        assert_eq!(regs, expected);
    }
}

#[test]
fn codeview_frameproc_constant_proc_links_and_column_lines() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut m = ObjectModule::new(target);
    m.extern_symbols.push(make_sym(
        100,
        "__CxxFrameHandler3",
        Linkage::External,
        SymbolKind::Function,
    ));
    m.debug_info = Some(DebugInfo {
        producer: "wz".into(),
        comp_dir: "C:\\src".into(),
        main_file: "consts.rs".into(),
        files: vec![DebugFile {
            path: "consts.rs".into(),
            directory: Some("C:\\src".into()),
            md5: None,
        }],
        dwarf_version: DwarfVersion::V5,
        emit_codeview: true,
        types: vec![DebugType::Primitive {
            id: DebugTypeId(1),
            name: "i64".into(),
            byte_size: 8,
            encoding: DebugBaseEncoding::Signed,
        }],
    });

    let mut f_global = make_fn(1, "global_with_cols", Linkage::Global, vec![0x90; 32], 16);
    f_global.unwind = Some(UnwindRecord::Win64Unwind {
        begin_offset: 0, prolog_size: 8,
        frame_reg: 5, // RBP
        frame_offset: 0,
        codes: vec![
            Win64UnwindCode::PushNonVol {
                prolog_offset: 2,
                reg: 5,
            },
            Win64UnwindCode::AllocSmall {
                prolog_offset: 6,
                size: 48,
            },
        ],
        handler: Some(ObjSymbolId(100)),
        eh_handler: false,
        unwind_handler: false,
        seh_func_info: Some(MsvcSehFuncInfo {
            magic_number: MSVC_EH_MAGIC_NUMBER,
            max_state: 1,
            unwind_map: vec![MsvcUnwindMapEntry {
                to_state: -1,
                action: None,
            }],
            ..MsvcSehFuncInfo::default()
        }),
        chained_parent: None,
    });
    let const_cases: &[(&str, i64)] = &[
        ("c_small", 42),
        ("c_ushort", 40_000),
        ("c_ulong", 100_000),
        ("c_uquad", 0x1_0000_0005),
        ("c_neg_char", -5),
        ("c_neg_short", -1000),
        ("c_neg_long", -100_000),
        ("c_neg_quad", i64::MIN),
    ];
    for &(name, val) in const_cases {
        f_global.local_vars.push(DebugVariable {
            name: name.into(),
            is_param: false,
            type_id: DebugTypeId(1),
            location: DebugLocation::ConstInt(val),
            scope_start: 0,
            scope_end: 32,
        });
    }
    f_global.line_entries.extend([
        LineEntry {
            code_offset: 0,
            file_id: 0,
            line: 10,
            column: 5,
            is_stmt: true,
        },
        LineEntry {
            code_offset: 16,
            file_id: 0,
            line: 11,
            column: 17,
            is_stmt: true,
        },
    ]);

    let mut f_local = make_fn(2, "local_no_cols", Linkage::Local, vec![0xc3; 8], 16);
    f_local.line_entries.push(LineEntry {
        code_offset: 0,
        file_id: 0,
        line: 20,
        column: 0,
        is_stmt: true,
    });
    m.functions.extend([f_global, f_local]);

    let bytes = write_object(&target, &m, &ObjectOptions::default()).unwrap();
    let parsed = File::parse(bytes.as_slice()).unwrap();
    let ds = parsed.section_by_name(".debug$S").unwrap().data().unwrap();
    let subs = parse_debug_s_subsections(ds);

    // 1. Inspect DEBUG_S_SYMBOLS: S_GPROC32_ID/S_LPROC32_ID pEnd links, S_FRAMEPROC, S_CONSTANT.
    let sym_body = subs.iter().find(|(k, _)| *k == DEBUG_S_SYMBOLS).unwrap().1;
    let recs = parse_sym_records(sym_body);

    // Verify no bogus S_DEFRANGE_REGISTER was emitted for ConstInt variables.
    assert!(
        !recs.iter().any(|(_, k, _)| *k == 0x1141),
        "ConstInt must emit S_CONSTANT (0x1107), never S_DEFRANGE_REGISTER"
    );

    let mut found_procs = 0usize;
    let mut found_constants: Vec<(String, i128)> = Vec::new();
    for (idx, &(_, rkind, body)) in recs.iter().enumerate() {
        if rkind == 0x1147 || rkind == 0x1146 {
            found_procs += 1;
            let p_parent = u32::from_le_bytes(body[0..4].try_into().unwrap());
            let p_end = u32::from_le_bytes(body[4..8].try_into().unwrap()) as usize;
            let p_next = u32::from_le_bytes(body[8..12].try_into().unwrap());
            assert_eq!(p_parent, 0);
            assert_eq!(p_next, 0);
            // pEnd must point directly at S_PROC_ID_END (reclen=2, rectyp=0x114F).
            assert_eq!(&sym_body[p_end..p_end + 4], &[0x02, 0x00, 0x4f, 0x11]);

            // Immediately following record MUST be S_FRAMEPROC (0x1012).
            let (_, next_kind, fp_body) = recs[idx + 1];
            assert_eq!(next_kind, 0x1012, "expected S_FRAMEPROC immediately after PROC32");
            let cb_frame = u32::from_le_bytes(fp_body[0..4].try_into().unwrap());
            let cb_save = u32::from_le_bytes(fp_body[12..16].try_into().unwrap());
            let fp_flags = u32::from_le_bytes(fp_body[22..26].try_into().unwrap());
            let local_base = (fp_flags >> 14) & 3;
            let param_base = (fp_flags >> 16) & 3;
            if rkind == 0x1147 {
                assert_eq!(cb_frame, 48);
                assert_eq!(cb_save, 8);
                assert_eq!(local_base, 2, "RBP-based frame must encode FramePtr (2)");
                assert_eq!(param_base, 2);
                assert_ne!(fp_flags & 0x0010, 0, "expected fHasEH");
                assert_ne!(fp_flags & 0x0040, 0, "expected fHasSEH");
            } else {
                assert_eq!(cb_frame, 0);
                assert_eq!(local_base, 1, "frameless proc must encode StackPtr (1)");
                assert_eq!(param_base, 1);
            }
        } else if rkind == 0x1107 {
            let typind = u32::from_le_bytes(body[0..4].try_into().unwrap());
            assert_eq!(typind, 0x0076); // T_INT8 (i64)
            let (val, consumed) = decode_cv_numeric(&body[4..]);
            let name_bytes = &body[4 + consumed..];
            let nul = name_bytes.iter().position(|&b| b == 0).unwrap();
            let name = std::str::from_utf8(&name_bytes[..nul]).unwrap().to_owned();
            found_constants.push((name, val));
        }
    }
    assert_eq!(found_procs, 2);
    for &(name, expected_val) in const_cases {
        assert!(
            found_constants.contains(&(name.to_owned(), i128::from(expected_val))),
            "missing S_CONSTANT ({name}, {expected_val}) in {found_constants:?}"
        );
    }

    // 2. Inspect DEBUG_S_LINES subsections: first has CV_LINES_HAVE_COLUMNS + column array, second does not.
    let line_subs: Vec<&[u8]> = subs
        .iter()
        .filter(|(k, _)| *k == DEBUG_S_LINES)
        .map(|(_, b)| *b)
        .collect();
    assert_eq!(line_subs.len(), 2);

    let flags0 = u16::from_le_bytes(line_subs[0][6..8].try_into().unwrap());
    assert_eq!(flags0, 0x0001, "expected CV_LINES_HAVE_COLUMNS");
    // Block header at byte 12: file_id(4), n_lines(4)=2, cb_block(4)=12 + 2*12 = 36.
    let n_lines0 = u32::from_le_bytes(line_subs[0][16..20].try_into().unwrap());
    let cb_block0 = u32::from_le_bytes(line_subs[0][20..24].try_into().unwrap());
    assert_eq!(n_lines0, 2);
    assert_eq!(cb_block0, 36);
    // Column entries follow the 2 x 8-byte line entries at offset 24 + 16 = 40.
    assert_eq!(u16::from_le_bytes(line_subs[0][40..42].try_into().unwrap()), 5);
    assert_eq!(u16::from_le_bytes(line_subs[0][42..44].try_into().unwrap()), 0);
    assert_eq!(u16::from_le_bytes(line_subs[0][44..46].try_into().unwrap()), 17);
    assert_eq!(u16::from_le_bytes(line_subs[0][46..48].try_into().unwrap()), 0);

    let flags1 = u16::from_le_bytes(line_subs[1][6..8].try_into().unwrap());
    assert_eq!(flags1, 0x0000);
    let cb_block1 = u32::from_le_bytes(line_subs[1][20..24].try_into().unwrap());
    assert_eq!(cb_block1, 20); // 12 + 1 * 8 (no column array)
}

#[test]
fn codeview_cyclic_struct_forward_decl_lf_index_primitives_and_proc_return() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut m = ObjectModule::new(target);

    // Build a struct with 2,500 members (> 64 KiB fieldlist) to exercise `LF_INDEX` (0x1404).
    let huge_members: Vec<DebugMember> = (0..2_500u32)
        .map(|i| DebugMember {
            name: format!("very_long_member_identifier_field_{i:04}"),
            type_id: DebugTypeId(1), // i128
            byte_offset: i * 16,
        })
        .collect();

    m.debug_info = Some(DebugInfo {
        producer: "wz".into(),
        comp_dir: "C:\\src".into(),
        main_file: "types.rs".into(),
        files: Vec::new(),
        dwarf_version: DwarfVersion::V5,
        emit_codeview: true,
        types: vec![
            DebugType::Primitive {
                id: DebugTypeId(1),
                name: "i128".into(),
                byte_size: 16,
                encoding: DebugBaseEncoding::Signed,
            },
            DebugType::Primitive {
                id: DebugTypeId(2),
                name: "u128".into(),
                byte_size: 16,
                encoding: DebugBaseEncoding::Unsigned,
            },
            DebugType::Primitive {
                id: DebugTypeId(3),
                name: "f16".into(),
                byte_size: 2,
                encoding: DebugBaseEncoding::Float,
            },
            DebugType::Primitive {
                id: DebugTypeId(4),
                name: "f128".into(),
                byte_size: 16,
                encoding: DebugBaseEncoding::Float,
            },
            DebugType::Primitive {
                id: DebugTypeId(5),
                name: "char".into(),
                byte_size: 4,
                encoding: DebugBaseEncoding::Utf,
            },
            // Cyclic struct Node { val: i128, next: *mut Node }
            DebugType::Struct {
                id: DebugTypeId(10),
                name: "Node".into(),
                byte_size: 32,
                members: vec![
                    DebugMember {
                        name: "val".into(),
                        type_id: DebugTypeId(1),
                        byte_offset: 0,
                    },
                    DebugMember {
                        name: "next".into(),
                        type_id: DebugTypeId(11),
                        byte_offset: 16,
                    },
                ],
            },
            DebugType::Pointer {
                id: DebugTypeId(11),
                pointee: Some(DebugTypeId(10)),
                name: Some("*mut Node".into()),
            },
            // Non-cyclic wrapper around cyclic Node + all new primitives
            DebugType::Struct {
                id: DebugTypeId(12),
                name: "PrimsAndNode".into(),
                byte_size: 80,
                members: vec![
                    DebugMember { name: "a".into(), type_id: DebugTypeId(1), byte_offset: 0 },
                    DebugMember { name: "b".into(), type_id: DebugTypeId(2), byte_offset: 16 },
                    DebugMember { name: "c".into(), type_id: DebugTypeId(3), byte_offset: 32 },
                    DebugMember { name: "d".into(), type_id: DebugTypeId(4), byte_offset: 48 },
                    DebugMember { name: "e".into(), type_id: DebugTypeId(5), byte_offset: 64 },
                    DebugMember { name: "n".into(), type_id: DebugTypeId(10), byte_offset: 68 },
                ],
            },
            // Function signature with explicit non-void return type (u128 -> i128)
            DebugType::Function {
                id: DebugTypeId(20),
                return_type: Some(DebugTypeId(1)),
                params: vec![DebugTypeId(2)],
            },
            // Huge > 64 KiB fieldlist struct
            DebugType::Struct {
                id: DebugTypeId(30),
                name: "HugeFields".into(),
                byte_size: 2_500 * 16,
                members: huge_members,
            },
        ],
    });

    let mut f = make_fn(1, "typed_fn", Linkage::Global, vec![0xc3; 4], 16);
    f.local_vars.push(DebugVariable {
        name: "arg_u128".into(),
        is_param: true,
        type_id: DebugTypeId(2),
        location: DebugLocation::Register(2),
        scope_start: 0,
        scope_end: 4,
    });
    m.functions.push(f);

    let bytes = write_object(&target, &m, &ObjectOptions::default()).unwrap();
    let parsed = File::parse(bytes.as_slice()).unwrap();
    let dt = parsed.section_by_name(".debug$T").unwrap().data().unwrap();
    let recs = parse_debug_t_records(dt);

    let mut node_fwd_ti = None;
    let mut node_full_ti = None;
    let mut ptr_to_node_pointee = None;
    let mut huge_fieldlist_ti = None;
    let mut prims_fieldlist_ti = None;
    let mut proc_returns = Vec::new();

    for &(ti, leaf, body) in &recs {
        assert!(body.len() + 2 <= 0xfffb, "record TI 0x{ti:x} exceeded 64 KiB cap");
        if leaf == 0x1505 {
            // LF_STRUCTURE
            let count = u16::from_le_bytes(body[0..2].try_into().unwrap());
            let prop = u16::from_le_bytes(body[2..4].try_into().unwrap());
            let field_ti = u32::from_le_bytes(body[4..8].try_into().unwrap());
            let (_, nsz) = decode_cv_numeric(&body[16..]);
            let name_bytes = &body[16 + nsz..];
            let nul = name_bytes.iter().position(|&b| b == 0).unwrap();
            let name = std::str::from_utf8(&name_bytes[..nul]).unwrap();
            if name == "Node" {
                if (prop & 0x0080) != 0 {
                    assert_eq!(count, 0);
                    assert_eq!(field_ti, 0);
                    node_fwd_ti = Some(ti);
                } else {
                    assert_eq!(count, 2);
                    assert_ne!(field_ti, 0);
                    node_full_ti = Some(ti);
                }
            } else if name == "HugeFields" {
                assert_eq!(count, 2_500);
                huge_fieldlist_ti = Some(field_ti);
            } else if name == "PrimsAndNode" {
                prims_fieldlist_ti = Some(field_ti);
            }
        } else if leaf == 0x1002 {
            // LF_POINTER
            let pointee = u32::from_le_bytes(body[0..4].try_into().unwrap());
            ptr_to_node_pointee = Some(pointee);
        } else if leaf == 0x1008 {
            // LF_PROCEDURE
            let ret_ti = u32::from_le_bytes(body[0..4].try_into().unwrap());
            proc_returns.push((ti, ret_ti));
        }
    }

    // 1. Cyclic Node forward-decl + pointer + full definition in strict topological order.
    let fwd = node_fwd_ti.expect("missing forward-decl LF_STRUCTURE for cyclic Node");
    let full = node_full_ti.expect("missing full LF_STRUCTURE for cyclic Node");
    assert!(fwd < full);
    assert_eq!(
        ptr_to_node_pointee,
        Some(fwd),
        "*mut Node must reference Node's forward-decl TI, not T_VOID or T_64PVOID"
    );

    // 2. Verify all 5 new primitives + outer struct's reference to full Node TI.
    let prims_fl_body = recs
        .iter()
        .find(|&&(ti, leaf, _)| ti == prims_fieldlist_ti.unwrap() && leaf == 0x1203)
        .unwrap()
        .2;
    let mut member_tis = Vec::new();
    let mut fpos = 0usize;
    while fpos + 4 <= prims_fl_body.len() {
        if prims_fl_body[fpos] >= 0xf0 {
            fpos += usize::from(prims_fl_body[fpos] & 0x0f);
            continue;
        }
        let sub_leaf = u16::from_le_bytes(prims_fl_body[fpos..fpos + 2].try_into().unwrap());
        assert_eq!(sub_leaf, 0x150d); // LF_MEMBER
        let m_ti = u32::from_le_bytes(prims_fl_body[fpos + 4..fpos + 8].try_into().unwrap());
        member_tis.push(m_ti);
        let (_, nsz) = decode_cv_numeric(&prims_fl_body[fpos + 8..]);
        let rest = &prims_fl_body[fpos + 8 + nsz..];
        let nul = rest.iter().position(|&b| b == 0).unwrap();
        fpos = fpos + 8 + nsz + nul + 1;
    }
    assert_eq!(
        member_tis,
        vec![0x0078, 0x0079, 0x0046, 0x0043, 0x007b, full],
        "expected T_INT16, T_UINT16, T_REAL16, T_REAL128, T_CHAR32, and full Node TI"
    );

    // 3. Verify LF_PROCEDURE return type (T_INT16 = 0x0078) is used by LF_FUNC_ID too!
    let typed_func_id = recs
        .iter()
        .find(|&&(_, leaf, body)| leaf == 0x1601 && body[8..].starts_with(b"typed_fn\0"))
        .expect("missing LF_FUNC_ID for typed_fn");
    let func_proc_ti = u32::from_le_bytes(typed_func_id.2[4..8].try_into().unwrap());
    let ret_of_func = proc_returns
        .iter()
        .find(|&&(ti, _)| ti == func_proc_ti)
        .expect("missing LF_PROCEDURE for typed_fn")
        .1;
    assert_eq!(ret_of_func, 0x0078, "LF_PROCEDURE must use real lowered return_type (T_INT16)");

    // 4. Walk LF_INDEX (0x1404) continuation chain for HugeFields and count all 2,500 members!
    let mut cur_ti = huge_fieldlist_ti.expect("missing HugeFields fieldlist TI");
    let mut chunk_count = 0usize;
    let mut total_members = 0usize;
    loop {
        chunk_count += 1;
        let body = recs
            .iter()
            .find(|&&(ti, leaf, _)| ti == cur_ti && leaf == 0x1203)
            .expect("missing LF_FIELDLIST chunk")
            .2;
        let mut next_ti = None;
        let mut p = 0usize;
        while p + 2 <= body.len() {
            if body[p] >= 0xf0 {
                p += usize::from(body[p] & 0x0f);
                continue;
            }
            let sub = u16::from_le_bytes(body[p..p + 2].try_into().unwrap());
            if sub == 0x1404 {
                // LF_INDEX: pad0 (2B) + index (4B)
                assert_eq!(u16::from_le_bytes(body[p + 2..p + 4].try_into().unwrap()), 0);
                let cont = u32::from_le_bytes(body[p + 4..p + 8].try_into().unwrap());
                assert!(cont < cur_ti, "LF_INDEX continuation TI must strictly precede referencing TI");
                next_ti = Some(cont);
                p += 8;
            } else {
                assert_eq!(sub, 0x150d); // LF_MEMBER
                total_members += 1;
                let (_, nsz) = decode_cv_numeric(&body[p + 8..]);
                let rest = &body[p + 8 + nsz..];
                let nul = rest.iter().position(|&b| b == 0).unwrap();
                p = p + 8 + nsz + nul + 1;
            }
        }
        match next_ti {
            Some(n) => cur_ti = n,
            None => break,
        }
    }
    assert!(chunk_count >= 2, "expected >= 2 LF_FIELDLIST chunks via LF_INDEX, got {chunk_count}");
    assert_eq!(total_members, 2_500);
}

#[test]
fn codeview_large_live_range_splitting() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut m = ObjectModule::new(target);
    m.debug_info = Some(DebugInfo {
        producer: "wz".into(),
        comp_dir: "C:\\src".into(),
        main_file: "big_range.rs".into(),
        files: Vec::new(),
        dwarf_version: DwarfVersion::V5,
        emit_codeview: true,
        types: vec![DebugType::Primitive {
            id: DebugTypeId(1),
            name: "u64".into(),
            byte_size: 8,
            encoding: DebugBaseEncoding::Unsigned,
        }],
    });
    let mut f = make_fn(1, "big_fn", Linkage::Global, vec![0x90; 140_000], 16);
    f.local_vars.extend([
        DebugVariable {
            name: "r_var".into(),
            is_param: false,
            type_id: DebugTypeId(1),
            location: DebugLocation::Register(0),
            scope_start: 0,
            scope_end: 140_000,
        },
        DebugVariable {
            name: "fp_var".into(),
            is_param: false,
            type_id: DebugTypeId(1),
            location: DebugLocation::FrameOffset(-16),
            scope_start: 0,
            scope_end: 140_000,
        },
        DebugVariable {
            name: "sp_var".into(),
            is_param: false,
            type_id: DebugTypeId(1),
            location: DebugLocation::StackOffset(24),
            scope_start: 0,
            scope_end: 140_000,
        },
    ]);
    m.functions.push(f);

    let bytes = write_object(&target, &m, &ObjectOptions::default()).unwrap();
    let parsed = File::parse(bytes.as_slice()).unwrap();
    let ds_sec = parsed.section_by_name(".debug$S").unwrap();
    let ds = ds_sec.data().unwrap();
    let subs = parse_debug_s_subsections(ds);
    let sym_body = subs.iter().find(|(k, _)| *k == DEBUG_S_SYMBOLS).unwrap().1;

    let mut reg_spans = Vec::new();
    let mut fp_spans = Vec::new();
    let mut sp_spans = Vec::new();
    for (_, rkind, body) in parse_sym_records(sym_body) {
        match rkind {
            0x1141 => {
                // reg(2) + flags(2) + offStart(4) + isectStart(2) + cbRange(2)
                let off = u32::from_le_bytes(body[4..8].try_into().unwrap());
                let len = u16::from_le_bytes(body[10..12].try_into().unwrap());
                reg_spans.push((off, len));
            }
            0x1142 => {
                // offset(4) + offStart(4) + isectStart(2) + cbRange(2)
                let off = u32::from_le_bytes(body[4..8].try_into().unwrap());
                let len = u16::from_le_bytes(body[10..12].try_into().unwrap());
                fp_spans.push((off, len));
            }
            0x1145 => {
                // reg(2) + flags(2) + offset(4) + offStart(4) + isectStart(2) + cbRange(2)
                let off = u32::from_le_bytes(body[8..12].try_into().unwrap());
                let len = u16::from_le_bytes(body[14..16].try_into().unwrap());
                sp_spans.push((off, len));
            }
            _ => {}
        }
    }
    let expected = vec![(0, 65_535), (65_535, 65_535), (131_070, 8_930)];
    assert_eq!(reg_spans, expected);
    assert_eq!(fp_spans, expected);
    assert_eq!(sp_spans, expected);
}

#[test]
fn codeview_associative_comdat_debug_s_standard_coff_and_bigobj() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();

    // 1. Standard COFF: non-COMDAT + Weak COMDAT + per-symbol COMDAT functions.
    {
        let mut m = ObjectModule::new(target);
        m.debug_info = Some(DebugInfo {
            producer: "wz".into(),
            comp_dir: "C:\\src".into(),
            main_file: "comdat_cv.rs".into(),
            files: vec![DebugFile {
                path: "comdat_cv.rs".into(),
                directory: None,
                md5: None,
            }],
            dwarf_version: DwarfVersion::V5,
            emit_codeview: true,
            types: Vec::new(),
        });
        let mut f_weak = make_fn(1, "weak_cv_fn", Linkage::Weak, vec![0xc3; 4], 16);
        f_weak.line_entries.push(LineEntry {
            code_offset: 0,
            file_id: 0,
            line: 5,
            column: 1,
            is_stmt: true,
        });
        let mut f_comdat = make_fn(2, "comdat_cv_fn", Linkage::Global, vec![0xc3; 4], 16);
        f_comdat.line_entries.push(LineEntry {
            code_offset: 0,
            file_id: 0,
            line: 12,
            column: 3,
            is_stmt: true,
        });
        let mut f_retained = make_fn(3, "primary_cv_fn", Linkage::Global, vec![0xc3; 4], 16);
        f_retained.line_entries.push(LineEntry {
            code_offset: 0,
            file_id: 0,
            line: 20,
            column: 0,
            is_stmt: true,
        });
        m.functions.extend([f_weak, f_comdat, f_retained]);
        m.retained_symbols.push(ObjSymbolId(3)); // keeps primary_cv_fn non-COMDAT

        let opts = ObjectOptions {
            unwind_info: false,
            emit_per_symbol_comdats: true,
            debug_format: DebugFormat::CodeView,
            ..ObjectOptions::default()
        };
        let bytes = write_object(&target, &m, &opts).unwrap();
        let cf: CoffFile<'_> = CoffFile::parse(bytes.as_slice()).unwrap();

        let debug_s_secs: Vec<_> = cf
            .sections()
            .filter(|s| s.name().ok() == Some(".debug$S"))
            .collect();
        assert_eq!(debug_s_secs.len(), 3, "expected 1 primary + 2 associative .debug$S sections");

        // Primary `.debug$S` (first) must hold FILECHKSMS + STRINGTABLE and NOT reference COMDAT fns.
        let primary_subs = parse_debug_s_subsections(debug_s_secs[0].data().unwrap());
        assert!(primary_subs.iter().any(|(k, _)| *k == DEBUG_S_FILECHKSMS));
        assert!(primary_subs.iter().any(|(k, _)| *k == DEBUG_S_STRINGTABLE));
        for (_, reloc) in debug_s_secs[0].relocations() {
            if let RelocationTarget::Symbol(sym_idx) = reloc.target() {
                let sname = cf.symbol_by_index(sym_idx).unwrap().name().unwrap();
                assert_eq!(sname, "primary_cv_fn", "primary .debug$S must not reference COMDAT {sname}");
            }
        }

        // Both COMDAT groups (`weak_cv_fn`, `comdat_cv_fn`) must each contain an associative `.debug$S`.
        for fn_name in ["weak_cv_fn", "comdat_cv_fn"] {
            let comdat = cf
                .comdats()
                .find(|c| c.name().ok() == Some(fn_name))
                .expect("missing COMDAT group");
            let assoc_ds = comdat
                .sections()
                .find(|&sec_idx| cf.section_by_index(sec_idx).unwrap().name().ok() == Some(".debug$S"))
                .expect("missing associative .debug$S in COMDAT group");
            let sec_data = cf.section_by_index(assoc_ds).unwrap().data().unwrap();
            let subs = parse_debug_s_subsections(sec_data);
            assert!(subs.iter().any(|(k, _)| *k == DEBUG_S_SYMBOLS));
            assert!(subs.iter().any(|(k, _)| *k == DEBUG_S_LINES));
        }
    }

    // 2. COFF BigObj with associative `.debug$S` past section 65,536 (`HighNumber >= 1`).
    {
        const NUM_FUNCS: u32 = 65_540; // leader `.text$mn` past section 65,536 -> HighNumber >= 1
        let mut m = ObjectModule::new(target);
        m.debug_info = Some(DebugInfo {
            producer: "wz".into(),
            comp_dir: "C:\\src".into(),
            main_file: "big_cv.rs".into(),
            files: Vec::new(),
            dwarf_version: DwarfVersion::V5,
            emit_codeview: true,
            types: Vec::new(),
        });
        m.functions.reserve(NUM_FUNCS as usize);
        for i in 0..NUM_FUNCS {
            m.functions
                .push(make_fn(i + 1, &format!("cv_{i:05}"), Linkage::Global, vec![0xc3], 1));
        }
        let opts = ObjectOptions {
            unwind_info: false,
            emit_per_symbol_comdats: true,
            emit_addrsig: false,
            debug_format: DebugFormat::CodeView,
            ..ObjectOptions::default()
        };
        let bytes = write_object(&target, &m, &opts).unwrap();
        let parsed = File::parse(bytes.as_slice()).unwrap();
        let File::CoffBig(big) = &parsed else {
            panic!("expected File::CoffBig for > 65,536 CodeView COMDAT sections");
        };
        let symtab = big.coff_symbol_table();
        let found_high_debug_s = symtab.iter().any(|(sym_idx, raw_sym)| {
            if raw_sym.has_aux_section()
                && let Ok(aux) = symtab.aux_section(sym_idx)
                && aux.selection == coff::IMAGE_COMDAT_SELECT_ASSOCIATIVE
                && aux.high_number.get(LittleEndian) >= 1
                && let Some(sec_idx) = raw_sym.section()
            {
                big.section_by_index(sec_idx).ok().and_then(|s| s.name().ok()) == Some(".debug$S")
            } else {
                false
            }
        });
        assert!(found_high_debug_s, "expected associative .debug$S with HighNumber >= 1 in BigObj");
    }
}

#[test]
fn coff_arm64_tls_relocs_and_explicit_addends_valid_and_rejected() {
    let target = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
    let opts = ObjectOptions {
        unwind_info: false,
        debug_format: DebugFormat::None,
        ..ObjectOptions::default()
    };

    // 1. Valid encoding of TLS relocs + non-zero explicit addends into real AArch64 instructions.
    let mut m = ObjectModule::new(target);
    m.extern_symbols.push(make_sym(
        10,
        "ext_tls_sym",
        Linkage::External,
        SymbolKind::Tls,
    ));
    let mut code = Vec::new();
    let insns: &[u32] = &[
        0x9400_0000, // 0x00: BL #0                         (Branch26, addend = +16 -> imm26 = +4)
        0x1400_0000, // 0x04: B  #0                         (Branch26, addend = -16 -> imm26 = -4)
        0x9000_0000, // 0x08: ADRP X0, #0                   (Page21, addend = +0x12345)
        0x9000_0001, // 0x0c: ADRP X1, #0                   (Page21, addend = -4096)
        0x9100_0020, // 0x10: ADD X0, X1, #0                (SecRelLow12A, addend = 0x345)
        0x9140_0020, // 0x14: ADD X0, X1, #0, LSL #12       (SecRelHigh12A, addend = 0x0005_2000)
        0xf940_0020, // 0x18: LDR X0, [X1] (shift=3)        (Arm64PageOff12LdSt8, addend = 24 -> imm12 = 3)
        0x3dc0_0020, // 0x1c: LDR Q0, [X1] (shift=4)        (CoffArm64SecRelLow12L, addend = 32 -> imm12 = 2)
    ];
    for &w in insns {
        code.extend_from_slice(&w.to_le_bytes());
    }
    let mut f = make_fn(1, "arm64_addends", Linkage::Global, code, 4);
    f.relocs.extend([
        Relocation { offset: 0x00, symbol: ObjSymbolId(10), kind: RelocKind::CoffArm64Branch26, addend: 16 },
        Relocation { offset: 0x04, symbol: ObjSymbolId(10), kind: RelocKind::Arm64Branch26, addend: -16 },
        Relocation { offset: 0x08, symbol: ObjSymbolId(10), kind: RelocKind::CoffArm64PageBaseRel21, addend: 0x12345 },
        Relocation { offset: 0x0c, symbol: ObjSymbolId(10), kind: RelocKind::Arm64Page21, addend: -4096 },
        Relocation { offset: 0x10, symbol: ObjSymbolId(10), kind: RelocKind::CoffArm64SecRelLow12A, addend: 0x345 },
        Relocation { offset: 0x14, symbol: ObjSymbolId(10), kind: RelocKind::CoffArm64SecRelHigh12A, addend: 0x0005_2000 },
        Relocation { offset: 0x18, symbol: ObjSymbolId(10), kind: RelocKind::Arm64PageOff12LdSt8, addend: 24 },
        Relocation { offset: 0x1c, symbol: ObjSymbolId(10), kind: RelocKind::CoffArm64SecRelLow12L, addend: 32 },
    ]);
    m.functions.push(f);

    let bytes = write_object(&target, &m, &opts).unwrap();
    let parsed = File::parse(bytes.as_slice()).unwrap();
    let text = parsed.section_by_name(".text").unwrap();
    let reloc_types: Vec<u16> = text
        .relocations()
        .map(|(_, r)| match r.flags() {
            RelocationFlags::Coff { typ } => typ,
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(
        reloc_types,
        vec![
            coff::IMAGE_REL_ARM64_BRANCH26,
            coff::IMAGE_REL_ARM64_BRANCH26,
            coff::IMAGE_REL_ARM64_PAGEBASE_REL21,
            coff::IMAGE_REL_ARM64_PAGEBASE_REL21,
            coff::IMAGE_REL_ARM64_SECREL_LOW12A,
            coff::IMAGE_REL_ARM64_SECREL_HIGH12A,
            coff::IMAGE_REL_ARM64_PAGEOFFSET_12L,
            coff::IMAGE_REL_ARM64_SECREL_LOW12L,
        ]
    );

    let data = text.data().unwrap();
    let word = |off: usize| u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
    assert_eq!(word(0x00) & 0x03ff_ffff, 4);
    assert_eq!((((word(0x04) & 0x03ff_ffff) as i32) << 6) >> 6, -4);
    let decode_adrp = |w: u32| -> i32 {
        let raw = (((w >> 5) & 0x7_ffff) << 2) | ((w >> 29) & 0x3);
        ((raw as i32) << 11) >> 11
    };
    assert_eq!(decode_adrp(word(0x08)), 0x12345);
    assert_eq!(decode_adrp(word(0x0c)), -4096);
    assert_eq!((word(0x10) >> 10) & 0xfff, 0x345);
    assert_eq!((word(0x14) >> 10) & 0xfff, 0x52);
    assert_eq!((word(0x18) >> 10) & 0xfff, 3);
    assert_eq!((word(0x1c) >> 10) & 0xfff, 2);

    // 2. Out-of-range / misaligned explicit addends MUST be rejected cleanly.
    let bad_cases: &[(u32, RelocKind, i64)] = &[
        (0x1400_0000, RelocKind::CoffArm64Branch26, 2),          // unaligned
        (0x1400_0000, RelocKind::CoffArm64Branch26, 1 << 27),    // overflow
        (0x9000_0000, RelocKind::CoffArm64PageBaseRel21, 1 << 20),
        (0x9000_0000, RelocKind::CoffArm64PageBaseRel21, -(1 << 20) - 1),
        (0x9100_0020, RelocKind::CoffArm64SecRelLow12A, -1),
        (0x9100_0020, RelocKind::CoffArm64SecRelLow12A, 4096),
        (0x9140_0020, RelocKind::CoffArm64SecRelHigh12A, 0x0100_0000),
        (0xf940_0020, RelocKind::Arm64PageOff12LdSt8, 4),        // misaligned for 8B load
        (0xf940_0020, RelocKind::Arm64PageOff12LdSt8, 4096 * 8), // overflow
        (0xf940_0020, RelocKind::CoffArm64SecRelLow12L, 4),      // misaligned for LDR X0 (shift=3)
    ];
    for &(insn, kind, bad_addend) in bad_cases {
        let mut bm = ObjectModule::new(target);
        bm.extern_symbols.push(make_sym(10, "ext_t", Linkage::External, SymbolKind::Tls));
        let mut bf = make_fn(1, "bad_fn", Linkage::Global, insn.to_le_bytes().to_vec(), 4);
        bf.relocs.push(Relocation {
            offset: 0,
            symbol: ObjSymbolId(10),
            kind,
            addend: bad_addend,
        });
        bm.functions.push(bf);
        assert!(
            matches!(write_object(&target, &bm, &opts), Err(ObjectError::InvalidRelocationAddend { .. })),
            "expected InvalidRelocationAddend for {kind:?} addend={bad_addend}"
        );
    }
}

#[test]
fn coff_arm64_large_function_over_1mib_unwind_fragment_splitting() {
    let target = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
    let opts = ObjectOptions {
        unwind_info: true,
        debug_format: DebugFormat::None,
        ..ObjectOptions::default()
    };
    const MAX_FRAG: usize = 0x3_ffff * 4; // 1,048,572 bytes

    // Part A: 3-fragment Extended unwind with explicit epilog scopes across all 3 fragments + handler.
    {
        let total_len = 2 * MAX_FRAG + 1024;
        let mut m = ObjectModule::new(target);
        m.extern_symbols.push(make_sym(
            90,
            "__CxxFrameHandler3",
            Linkage::External,
            SymbolKind::Function,
        ));
        let mut f = make_fn(1, "giant_arm64_fn", Linkage::Global, vec![0u8; total_len], 4);
        f.unwind = Some(UnwindRecord::WinArm64Unwind {
            packed_or_xdata: WinArm64UnwindData::Extended {
                epilog_in_header: false,
                epilog_scopes: vec![
                    WinArm64EpilogScope { start_offset: 0x100, start_index: 0 },
                    WinArm64EpilogScope {
                        start_offset: (MAX_FRAG + 0x200) as u32,
                        start_index: 0,
                    },
                    WinArm64EpilogScope {
                        start_offset: (2 * MAX_FRAG + 0x300) as u32,
                        start_index: 0,
                    },
                ],
                unwind_codes: vec![0x04, 0xe4],
            },
            handler: Some(ObjSymbolId(90)),
            seh_func_info: None,
        });
        m.functions.push(f);

        let bytes = write_object(&target, &m, &opts).unwrap();
        let parsed = File::parse(bytes.as_slice()).unwrap();
        let pdata = parsed.section_by_name(".pdata").unwrap();
        let pdata_bytes = pdata.data().unwrap();
        assert_eq!(pdata_bytes.len(), 3 * 8, "expected 3 ARM64 .pdata fragment entries");

        // Verify ascending fragment start offsets encoded as implicit ADDR32NB addends.
        let starts: Vec<u32> = (0..3)
            .map(|k| u32::from_le_bytes(pdata_bytes[k * 8..k * 8 + 4].try_into().unwrap()))
            .collect();
        assert_eq!(starts, vec![0, MAX_FRAG as u32, (2 * MAX_FRAG) as u32]);

        let xdata = parsed.section_by_name(".xdata").unwrap().data().unwrap();
        let xdata_offs: Vec<usize> = (0..3)
            .map(|k| u32::from_le_bytes(pdata_bytes[k * 8 + 4..k * 8 + 8].try_into().unwrap()) as usize)
            .collect();

        // Check each fragment's `.xdata` header word, X bit, rebased epilog scope, and `end_c`.
        let expected_words = [0x3_ffffu32, 0x3_ffffu32, 256u32];
        let expected_epilog_offs = [0x100u32 / 4, 0x200u32 / 4, 0x300u32 / 4];
        for (k, &off) in xdata_offs.iter().enumerate() {
            let hdr = u32::from_le_bytes(xdata[off..off + 4].try_into().unwrap());
            assert_eq!(hdr & 0x3_ffff, expected_words[k]);
            assert_ne!(hdr & (1 << 20), 0, "expected X=1 handler bit on fragment {k}");
            assert_eq!(hdr & (1 << 21), 0, "expected E=0 when explicit epilog_scopes used");
            assert_eq!((hdr >> 22) & 0x1f, 1, "expected 1 epilog scope in fragment {k}");

            let scope_w = u32::from_le_bytes(xdata[off + 4..off + 8].try_into().unwrap());
            assert_eq!(scope_w & 0x3_ffff, expected_epilog_offs[k]);
            let start_idx = (scope_w >> 22) & 0x3ff;
            if k == 0 {
                assert_eq!(start_idx, 0);
                assert_eq!(xdata[off + 8], 0x04);
            } else {
                assert_eq!(start_idx, 1, "fragment {k} scope index must shift past leading end_c");
                assert_eq!(xdata[off + 8], 0xe5, "fragment {k} must begin with end_c (0xe5)");
                assert_eq!(xdata[off + 9], 0x04);
            }
        }
    }

    // Part B: 2-fragment Extended unwind with `epilog_in_header: true` -> E=0 on frag 0, E=1 on last frag.
    {
        let mut m = ObjectModule::new(target);
        let mut f = make_fn(1, "giant_e_hdr", Linkage::Global, vec![0u8; MAX_FRAG + 256], 4);
        f.unwind = Some(UnwindRecord::WinArm64Unwind {
            packed_or_xdata: WinArm64UnwindData::Extended {
                epilog_in_header: true,
                epilog_scopes: Vec::new(),
                unwind_codes: vec![0x02, 0xe4],
            },
            handler: None,
            seh_func_info: None,
        });
        m.functions.push(f);

        let bytes = write_object(&target, &m, &opts).unwrap();
        let parsed = File::parse(bytes.as_slice()).unwrap();
        let pdata = parsed.section_by_name(".pdata").unwrap().data().unwrap();
        let xdata = parsed.section_by_name(".xdata").unwrap().data().unwrap();
        assert_eq!(pdata.len(), 16);

        let x0 = u32::from_le_bytes(pdata[4..8].try_into().unwrap()) as usize;
        let x1 = u32::from_le_bytes(pdata[12..16].try_into().unwrap()) as usize;
        let hdr0 = u32::from_le_bytes(xdata[x0..x0 + 4].try_into().unwrap());
        let hdr1 = u32::from_le_bytes(xdata[x1..x1 + 4].try_into().unwrap());
        assert_eq!(hdr0 & (1 << 21), 0, "fragment 0 must have E=0");
        assert_ne!(hdr1 & (1 << 21), 0, "final fragment must have E=1");
        assert_eq!((hdr1 >> 22) & 0x1f, 1, "final fragment E-index must point past leading end_c");
    }
}

#[test]
fn coff_custom_sections_addrsig_feat00_single_text_range_and_strip_locals() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();

    // 1. Custom section characteristics, `@feat.00`, and `.llvm_addrsig` exact COFF symbol indices.
    {
        let mut m = ObjectModule::new(target);
        m.extern_symbols.push(make_sym(
            99,
            "weak_ext_fn",
            Linkage::ExternalWeak,
            SymbolKind::Function,
        ));
        let mut f_sig = make_fn(1, "sig_fn", Linkage::Global, vec![0xc3; 4], 16);
        f_sig.address_significant = true;
        f_sig.comdat = Some("sig_fn".into()); // forces section symbol + aux slot before subsequent symbols!
        let f_nonsig = make_fn(2, "nonsig_fn", Linkage::Global, vec![0xc3; 4], 16);
        m.functions.extend([f_sig, f_nonsig]);

        let mut d_sig = make_data(10, "sig_ro", Linkage::Global, SectionKind::Custom(".rdata$cust".into()), vec![1, 2, 3, 4]);
        d_sig.address_significant = true;
        let d_text = make_data(11, "cust_code", Linkage::Global, SectionKind::Custom(".text$cust".into()), vec![0x90; 4]);
        let d_pgo = make_data(12, "pgo_meta", Linkage::Global, SectionKind::Custom(".wz_pgo_meta".into()), vec![7, 8]);
        let d_bss = make_data(13, "cust_bss", Linkage::Global, SectionKind::Custom(".bss.cust".into()), vec![0u8; 16]);
        let d_tls = make_data(14, "cust_tls", Linkage::Global, SectionKind::Custom(".tls$cust".into()), vec![9, 10]);
        let d_dbg = make_data(15, "cust_dbg", Linkage::Global, SectionKind::Custom(".debug$cust".into()), vec![11, 12]);
        let d_rw = make_data(16, "cust_rw", Linkage::Global, SectionKind::Custom(".mydata".into()), vec![13, 14]);
        m.data.extend([d_sig, d_text, d_pgo, d_bss, d_tls, d_dbg, d_rw]);

        let opts = ObjectOptions {
            unwind_info: false,
            emit_addrsig: true,
            debug_format: DebugFormat::None,
            ..ObjectOptions::default()
        };
        let bytes = write_object(&target, &m, &opts).unwrap();
        let cf: CoffFile<'_> = CoffFile::parse(bytes.as_slice()).unwrap();

        let sec_chars = |name: &str| -> u32 {
            let sec = cf
                .section_by_name(name)
                .unwrap_or_else(|| panic!("missing section {name}"));
            let SectionFlags::Coff { characteristics } = sec.flags() else {
                panic!("expected COFF section flags for {name}");
            };
            characteristics
        };

        let c_text = sec_chars(".text$cust");
        assert_ne!(c_text & coff::IMAGE_SCN_CNT_CODE, 0);
        assert_ne!(c_text & coff::IMAGE_SCN_MEM_EXECUTE, 0);
        assert_ne!(c_text & coff::IMAGE_SCN_MEM_READ, 0);
        assert_eq!(c_text & coff::IMAGE_SCN_MEM_WRITE, 0);

        for ro_name in [".rdata$cust", ".wz_pgo_meta"] {
            let c_ro = sec_chars(ro_name);
            assert_ne!(c_ro & coff::IMAGE_SCN_CNT_INITIALIZED_DATA, 0);
            assert_ne!(c_ro & coff::IMAGE_SCN_MEM_READ, 0);
            assert_eq!(c_ro & coff::IMAGE_SCN_MEM_WRITE, 0, "{ro_name} must be read-only");
        }

        let c_bss = sec_chars(".bss.cust");
        assert_ne!(c_bss & coff::IMAGE_SCN_CNT_UNINITIALIZED_DATA, 0);
        assert_ne!(c_bss & coff::IMAGE_SCN_MEM_READ, 0);
        assert_ne!(c_bss & coff::IMAGE_SCN_MEM_WRITE, 0);

        let c_tls = sec_chars(".tls$cust");
        assert_ne!(c_tls & coff::IMAGE_SCN_CNT_INITIALIZED_DATA, 0);
        assert_ne!(c_tls & coff::IMAGE_SCN_MEM_READ, 0);
        assert_ne!(c_tls & coff::IMAGE_SCN_MEM_WRITE, 0);

        let c_dbg = sec_chars(".debug$cust");
        assert_ne!(c_dbg & coff::IMAGE_SCN_MEM_DISCARDABLE, 0);
        assert_ne!(c_dbg & coff::IMAGE_SCN_MEM_READ, 0);

        let c_rw = sec_chars(".mydata");
        assert_ne!(c_rw & coff::IMAGE_SCN_CNT_INITIALIZED_DATA, 0);
        assert_ne!(c_rw & coff::IMAGE_SCN_MEM_READ, 0);
        assert_ne!(c_rw & coff::IMAGE_SCN_MEM_WRITE, 0);

        // Verify `@feat.00` absolute static symbol with value 0.
        let feat = cf
            .symbols()
            .find(|s| s.name().ok() == Some("@feat.00"))
            .expect("missing @feat.00 symbol");
        assert_eq!(feat.section(), SymbolSection::Absolute);
        assert_eq!(feat.coff_symbol().storage_class(), coff::IMAGE_SYM_CLASS_STATIC);
        assert_eq!(feat.coff_symbol().section_number(), coff::IMAGE_SYM_ABSOLUTE);
        assert_eq!(feat.coff_symbol().value(), 0);

        // Verify `.llvm_addrsig` characteristics, alignment, and exact COFF symbol indices.
        let addrsig_sec = cf.section_by_name(".llvm_addrsig").expect("missing .llvm_addrsig");
        let c_sig = sec_chars(".llvm_addrsig");
        assert_ne!(c_sig & coff::IMAGE_SCN_LNK_REMOVE, 0);
        assert_eq!(c_sig & coff::IMAGE_SCN_ALIGN_MASK, coff::IMAGE_SCN_ALIGN_1BYTES);
        let decoded = decode_uleb128_stream(addrsig_sec.data().unwrap());
        let expected_sig_fn = cf.symbols().find(|s| s.name().ok() == Some("sig_fn")).unwrap().index().0 as u64;
        let expected_sig_ro = cf.symbols().find(|s| s.name().ok() == Some("sig_ro")).unwrap().index().0 as u64;
        let mut expected = vec![expected_sig_fn, expected_sig_ro];
        expected.sort_unstable();
        assert_eq!(decoded, expected);

        // Verify `emit_addrsig: false` omits `.llvm_addrsig`.
        let bytes_no_sig = write_object(
            &target,
            &m,
            &ObjectOptions {
                emit_addrsig: false,
                ..opts
            },
        )
        .unwrap();
        let cf_no_sig = File::parse(bytes_no_sig.as_slice()).unwrap();
        assert!(cf_no_sig.section_by_name(".llvm_addrsig").is_none());
    }

    // 2. COFF DWARF `single_text_range`: omits `.debug_rnglists` when all functions share `.text`,
    //    and emits `.debug_rnglists` when `cold_section_split` splits into `.text` + `.text$unlikely`.
    {
        let gnu_target = TargetSpec::parse("x86_64-pc-windows-gnu").unwrap();
        let mut m = ObjectModule::new(gnu_target);
        m.debug_info = Some(DebugInfo {
            producer: "wz".into(),
            comp_dir: "C:\\src".into(),
            main_file: "gnu.rs".into(),
            files: Vec::new(),
            dwarf_version: DwarfVersion::V5,
            emit_codeview: false,
            types: Vec::new(),
        });
        let f1 = make_fn(1, "hot_fn", Linkage::Global, vec![0xc3; 8], 16);
        let mut f2 = make_fn(2, "cold_fn", Linkage::Global, vec![0xc3; 8], 16);
        f2.cold = true;
        m.functions.extend([f1, f2]);

        let single_opts = ObjectOptions {
            unwind_info: false,
            cold_section_split: false,
            debug_format: DebugFormat::Dwarf,
            ..ObjectOptions::default()
        };
        let bytes_single = write_object(&gnu_target, &m, &single_opts).unwrap();
        let p_single = File::parse(bytes_single.as_slice()).unwrap();
        assert!(p_single.section_by_name(".debug_info").is_some());
        assert!(
            p_single.section_by_name(".debug_rnglists").is_none(),
            "contiguous .text DWARF CU must omit .debug_rnglists via single_text_range"
        );

        let split_opts = ObjectOptions {
            cold_section_split: true,
            ..single_opts
        };
        let bytes_split = write_object(&gnu_target, &m, &split_opts).unwrap();
        let p_split = File::parse(bytes_split.as_slice()).unwrap();
        assert!(
            p_split.section_by_name(".debug_rnglists").is_some(),
            "cold-split DWARF CU must emit .debug_rnglists"
        );
    }

    // 3. COFF `strip_local_symbols`: strips unreferenced local functions when `!emit_debug`,
    //    preserves relocation-referenced local functions, and preserves all locals when debug is on.
    {
        let mut m = ObjectModule::new(target);
        m.debug_info = Some(DebugInfo {
            producer: "wz".into(),
            comp_dir: "C:\\src".into(),
            main_file: "strip.rs".into(),
            files: Vec::new(),
            dwarf_version: DwarfVersion::V5,
            emit_codeview: true,
            types: Vec::new(),
        });
        let dead_local = make_fn(1, "dead_local_fn", Linkage::Local, vec![0xc3; 4], 16);
        let called_local = make_fn(2, "called_local_fn", Linkage::Local, vec![0xc3; 4], 16);
        let mut entry = make_fn(
            3,
            "entry_fn",
            Linkage::Global,
            vec![0xe8, 0, 0, 0, 0, 0xc3],
            16,
        );
        entry.relocs.push(Relocation {
            offset: 1,
            symbol: ObjSymbolId(2),
            kind: RelocKind::CallRel32,
            addend: 0,
        });
        m.functions.extend([dead_local, called_local, entry]);

        let strip_opts = ObjectOptions {
            unwind_info: false,
            strip_local_symbols: true,
            debug_format: DebugFormat::None,
            ..ObjectOptions::default()
        };
        let bytes = write_object(&target, &m, &strip_opts).unwrap();
        let parsed = File::parse(bytes.as_slice()).unwrap();
        let names: Vec<&str> = parsed.symbols().filter_map(|s| s.name().ok()).collect();
        assert!(!names.contains(&"dead_local_fn"), "unreferenced local fn should be stripped");
        assert!(names.contains(&"called_local_fn"), "reloc-referenced local fn must be kept");
        assert!(names.contains(&"entry_fn"));

        // With debug enabled, even unreferenced locals are kept for debug records.
        let dbg_opts = ObjectOptions {
            debug_format: DebugFormat::CodeView,
            ..strip_opts
        };
        let bytes_dbg = write_object(&target, &m, &dbg_opts).unwrap();
        let parsed_dbg = File::parse(bytes_dbg.as_slice()).unwrap();
        let dbg_names: Vec<&str> = parsed_dbg.symbols().filter_map(|s| s.name().ok()).collect();
        assert!(dbg_names.contains(&"dead_local_fn"));
    }
}
