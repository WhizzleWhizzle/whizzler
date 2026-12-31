//! Clean-room DWARF v4 and v5 debug information emitter (`.debug_abbrev`,
//! `.debug_str`, `.debug_info`, `.debug_line`, `.debug_ranges`/`.debug_rnglists`).
//!
//! Consumed by ELF64, Mach-O 64 (`__DWARF` segment), and PE/COFF (GNU/DWARF mode).

use rustc_hash::FxHashMap;
use wz_target::{Arch, ObjectFormat};

use crate::leb128::{write_sleb128, write_uleb128};
use crate::model::{
    DebugBaseEncoding, DebugInfo, DebugLocation, DebugType, DebugTypeId, DefinedFunction,
    DwarfVersion, Linkage, ObjSymbolId,
};

// DWARF tags.
const DW_TAG_ARRAY_TYPE: u64 = 0x01;
const DW_TAG_ENUMERATION_TYPE: u64 = 0x04;
const DW_TAG_FORMAL_PARAMETER: u64 = 0x05;
const DW_TAG_MEMBER: u64 = 0x0d;
const DW_TAG_POINTER_TYPE: u64 = 0x0f;
const DW_TAG_REFERENCE_TYPE: u64 = 0x10;
const DW_TAG_COMPILE_UNIT: u64 = 0x11;
const DW_TAG_STRUCTURE_TYPE: u64 = 0x13;
const DW_TAG_SUBROUTINE_TYPE: u64 = 0x15;
const DW_TAG_SUBRANGE_TYPE: u64 = 0x21;
const DW_TAG_BASE_TYPE: u64 = 0x24;
const DW_TAG_ENUMERATOR: u64 = 0x28;
const DW_TAG_SUBPROGRAM: u64 = 0x2e;
const DW_TAG_VARIABLE: u64 = 0x34;

const DW_CHILDREN_NO: u8 = 0x00;
const DW_CHILDREN_YES: u8 = 0x01;

// DWARF attributes.
const DW_AT_LOCATION: u64 = 0x02;
const DW_AT_NAME: u64 = 0x03;
const DW_AT_BYTE_SIZE: u64 = 0x0b;
const DW_AT_STMT_LIST: u64 = 0x10;
const DW_AT_LOW_PC: u64 = 0x11;
const DW_AT_HIGH_PC: u64 = 0x12;
const DW_AT_LANGUAGE: u64 = 0x13;
const DW_AT_COMP_DIR: u64 = 0x1b;
const DW_AT_CONST_VALUE: u64 = 0x1c;
const DW_AT_PRODUCER: u64 = 0x25;
const DW_AT_COUNT: u64 = 0x37;
const DW_AT_DATA_MEMBER_LOCATION: u64 = 0x38;
const DW_AT_DECL_FILE: u64 = 0x3a;
const DW_AT_DECL_LINE: u64 = 0x3b;
const DW_AT_ENCODING: u64 = 0x3e;
const DW_AT_EXTERNAL: u64 = 0x3f;
const DW_AT_FRAME_BASE: u64 = 0x40;
const DW_AT_TYPE: u64 = 0x49;
const DW_AT_RANGES: u64 = 0x55;
const DW_AT_LINKAGE_NAME: u64 = 0x6e;

// DWARF forms.
const DW_FORM_ADDR: u64 = 0x01;
const DW_FORM_DATA2: u64 = 0x05;
const DW_FORM_DATA4: u64 = 0x06;
const DW_FORM_STRING: u64 = 0x08;
const DW_FORM_DATA1: u64 = 0x0b;
const DW_FORM_SDATA: u64 = 0x0d;
const DW_FORM_STRP: u64 = 0x0e;
const DW_FORM_UDATA: u64 = 0x0f;
const DW_FORM_REF4: u64 = 0x13;
const DW_FORM_SEC_OFFSET: u64 = 0x17;
const DW_FORM_EXPRLOC: u64 = 0x18;
const DW_FORM_FLAG_PRESENT: u64 = 0x19;

// DWARF unit type (v5).
const DW_UT_COMPILE: u8 = 0x01;

// DWARF language code for Rust.
const DW_LANG_RUST: u16 = 0x001c;

// DWARF base type encodings.
const DW_ATE_BOOLEAN: u8 = 0x02;
const DW_ATE_FLOAT: u8 = 0x04;
const DW_ATE_SIGNED: u8 = 0x05;
const DW_ATE_SIGNED_CHAR: u8 = 0x06;
const DW_ATE_UNSIGNED: u8 = 0x07;
const DW_ATE_UTF: u8 = 0x10;

// DWARF expression opcodes.
const DW_OP_CONSTS: u8 = 0x11;
const DW_OP_REG0: u8 = 0x50;
const DW_OP_BREG7: u8 = 0x77; // x86-64 RSP
const DW_OP_BREG31: u8 = 0x8f; // AArch64 SP
const DW_OP_REGX: u8 = 0x90;
const DW_OP_FBREG: u8 = 0x91;
const DW_OP_CALL_FRAME_CFA: u8 = 0x9c;
const DW_OP_STACK_VALUE: u8 = 0x9f;

// DWARF line program opcodes.
const DW_LNS_COPY: u8 = 0x01;
const DW_LNS_ADVANCE_PC: u8 = 0x02;
const DW_LNS_ADVANCE_LINE: u8 = 0x03;
const DW_LNS_SET_FILE: u8 = 0x04;
const DW_LNS_SET_COLUMN: u8 = 0x05;
const DW_LNS_NEGATE_STMT: u8 = 0x06;
const DW_LNS_CONST_ADD_PC: u8 = 0x08;
const DW_LNE_END_SEQUENCE: u8 = 0x01;
const DW_LNE_SET_ADDRESS: u8 = 0x02;

// DWARF v5 line content types.
const DW_LNCT_PATH: u64 = 0x01;
const DW_LNCT_DIRECTORY_INDEX: u64 = 0x02;

// DWARF v5 range list entries.
const DW_RLE_END_OF_LIST: u8 = 0x00;
const DW_RLE_START_LENGTH: u8 = 0x07;

// Abbreviation codes.
const ABBREV_CU_WITH_RANGES: u64 = 1;
const ABBREV_CU_EMPTY: u64 = 2;
const ABBREV_SUBPROGRAM_EXTERNAL: u64 = 3;
const ABBREV_SUBPROGRAM_LOCAL: u64 = 4;
const ABBREV_FORMAL_PARAM: u64 = 5;
const ABBREV_VARIABLE: u64 = 6;
const ABBREV_BASE_TYPE: u64 = 7;
const ABBREV_POINTER_TYPE: u64 = 8;
const ABBREV_VOID_POINTER_TYPE: u64 = 9;
const ABBREV_REFERENCE_TYPE: u64 = 10;
const ABBREV_STRUCT_TYPE: u64 = 11;
const ABBREV_MEMBER: u64 = 12;
const ABBREV_ENUM_TYPE: u64 = 13;
const ABBREV_ENUMERATOR: u64 = 14;
const ABBREV_ARRAY_TYPE: u64 = 15;
const ABBREV_SUBRANGE_TYPE: u64 = 16;
const ABBREV_SUBROUTINE_RET: u64 = 17;
const ABBREV_SUBROUTINE_VOID: u64 = 18;
const ABBREV_SUBROUTINE_PARAM: u64 = 19;
const ABBREV_CU_CONTIGUOUS: u64 = 20;
const ABBREV_SUBPROGRAM_EXTERNAL_NO_FB: u64 = 21;
const ABBREV_SUBPROGRAM_LOCAL_NO_FB: u64 = 22;
const ABBREV_LINES_EXTERNAL: u64 = 23;
const ABBREV_LINES_LOCAL: u64 = 24;

/// Identifies one of the emitted DWARF sections.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) enum DwarfSectionKind {
    Abbrev,
    Str,
    Info,
    Line,
    Ranges,
    Rnglists,
}

impl DwarfSectionKind {
    pub(crate) const fn elf_coff_name(self) -> &'static [u8] {
        match self {
            Self::Abbrev => b".debug_abbrev",
            Self::Str => b".debug_str",
            Self::Info => b".debug_info",
            Self::Line => b".debug_line",
            Self::Ranges => b".debug_ranges",
            Self::Rnglists => b".debug_rnglists",
        }
    }

    pub(crate) const fn macho_name(self) -> &'static [u8] {
        match self {
            Self::Abbrev => b"__debug_abbrev",
            Self::Str => b"__debug_str",
            Self::Info => b"__debug_info",
            Self::Line => b"__debug_line",
            Self::Ranges => b"__debug_ranges",
            Self::Rnglists => b"__debug_rnglists",
        }
    }
}

/// Relocation emitted inside a DWARF section.
#[derive(Clone, Debug)]
pub(crate) enum DwarfRelocTarget {
    /// 64-bit code address referencing a defined function symbol (+ addend).
    CodeAddress { symbol: ObjSymbolId, addend: i64 },
    /// 32-bit section-relative offset referencing another DWARF section (+ offset).
    DebugOffset {
        section: DwarfSectionKind,
        offset: u32,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct DwarfReloc {
    pub offset: u32,
    pub target: DwarfRelocTarget,
}

pub(crate) struct BuiltDwarfSection {
    pub kind: DwarfSectionKind,
    pub bytes: Vec<u8>,
    pub relocs: Vec<DwarfReloc>,
}

pub(crate) struct BuiltDwarf {
    pub sections: Vec<BuiltDwarfSection>,
}

/// Deterministic `.debug_str` string pool.
struct DebugStrPool<'a> {
    bytes: Vec<u8>,
    offsets: FxHashMap<&'a str, u32>,
}

impl<'a> DebugStrPool<'a> {
    fn new() -> Self {
        let mut offsets = FxHashMap::default();
        offsets.insert("", 0);
        Self {
            bytes: vec![0],
            offsets,
        }
    }

    fn intern(&mut self, s: &'a str) -> u32 {
        if let Some(&off) = self.offsets.get(s) {
            return off;
        }
        let off = self.bytes.len() as u32;
        self.bytes.extend_from_slice(s.as_bytes());
        self.bytes.push(0);
        self.offsets.insert(s, off);
        off
    }
}

/// Builds all DWARF debug sections for `debug_info` and `functions`.
///
/// When `single_text_range` is `Some((first_func_sym, total_bytes))`, all non-empty
/// functions reside in a single contiguous section so the CU uses `DW_AT_low_pc` +
/// `DW_AT_high_pc` directly and omits `.debug_ranges` / `.debug_rnglists`.
pub(crate) fn build_dwarf(
    arch: Arch,
    format: ObjectFormat,
    debug_info: &DebugInfo,
    functions: &[DefinedFunction],
    single_text_range: Option<(ObjSymbolId, u32)>,
) -> BuiltDwarf {
    let emit_section_relocs = format != ObjectFormat::MachO;
    let mut str_pool = DebugStrPool::new();
    let has_non_empty_fn = functions.iter().any(|f| !f.bytes.is_empty());

    let abbrev_bytes = build_abbrev();
    let ranges_sec = if has_non_empty_fn && single_text_range.is_none() {
        Some(build_ranges(debug_info.dwarf_version, functions))
    } else {
        None
    };
    let ranges_ref = ranges_sec.as_ref().map(|(kind, _, _, off)| (*kind, *off));
    let (line_bytes, line_relocs) = build_line(arch, debug_info, functions);
    let (info_bytes, info_relocs) = build_info(
        arch,
        emit_section_relocs,
        debug_info,
        functions,
        single_text_range,
        ranges_ref,
        &mut str_pool,
    );

    let mut sections = Vec::with_capacity(5);
    sections.push(BuiltDwarfSection {
        kind: DwarfSectionKind::Abbrev,
        bytes: abbrev_bytes,
        relocs: Vec::new(),
    });
    sections.push(BuiltDwarfSection {
        kind: DwarfSectionKind::Str,
        bytes: str_pool.bytes,
        relocs: Vec::new(),
    });
    sections.push(BuiltDwarfSection {
        kind: DwarfSectionKind::Info,
        bytes: info_bytes,
        relocs: info_relocs,
    });
    sections.push(BuiltDwarfSection {
        kind: DwarfSectionKind::Line,
        bytes: line_bytes,
        relocs: line_relocs,
    });
    if let Some((ranges_kind, ranges_bytes, ranges_relocs, _)) = ranges_sec {
        sections.push(BuiltDwarfSection {
            kind: ranges_kind,
            bytes: ranges_bytes,
            relocs: ranges_relocs,
        });
    }

    BuiltDwarf { sections }
}

fn push_abbrev(out: &mut Vec<u8>, code: u64, tag: u64, children: u8, attrs: &[(u64, u64)]) {
    write_uleb128(out, code);
    write_uleb128(out, tag);
    out.push(children);
    for &(attr, form) in attrs {
        write_uleb128(out, attr);
        write_uleb128(out, form);
    }
    out.push(0);
    out.push(0);
}

fn build_abbrev() -> Vec<u8> {
    let mut out = Vec::new();

    push_abbrev(
        &mut out,
        ABBREV_CU_WITH_RANGES,
        DW_TAG_COMPILE_UNIT,
        DW_CHILDREN_YES,
        &[
            (DW_AT_PRODUCER, DW_FORM_STRP),
            (DW_AT_LANGUAGE, DW_FORM_DATA2),
            (DW_AT_NAME, DW_FORM_STRP),
            (DW_AT_COMP_DIR, DW_FORM_STRP),
            (DW_AT_STMT_LIST, DW_FORM_SEC_OFFSET),
            (DW_AT_LOW_PC, DW_FORM_ADDR),
            (DW_AT_RANGES, DW_FORM_SEC_OFFSET),
        ],
    );
    push_abbrev(
        &mut out,
        ABBREV_CU_EMPTY,
        DW_TAG_COMPILE_UNIT,
        DW_CHILDREN_YES,
        &[
            (DW_AT_PRODUCER, DW_FORM_STRP),
            (DW_AT_LANGUAGE, DW_FORM_DATA2),
            (DW_AT_NAME, DW_FORM_STRP),
            (DW_AT_COMP_DIR, DW_FORM_STRP),
            (DW_AT_STMT_LIST, DW_FORM_SEC_OFFSET),
        ],
    );
    push_abbrev(
        &mut out,
        ABBREV_SUBPROGRAM_EXTERNAL,
        DW_TAG_SUBPROGRAM,
        DW_CHILDREN_YES,
        &[
            (DW_AT_LOW_PC, DW_FORM_ADDR),
            (DW_AT_HIGH_PC, DW_FORM_DATA4),
            (DW_AT_FRAME_BASE, DW_FORM_EXPRLOC),
            (DW_AT_NAME, DW_FORM_STRP),
            (DW_AT_LINKAGE_NAME, DW_FORM_STRP),
            (DW_AT_DECL_FILE, DW_FORM_UDATA),
            (DW_AT_DECL_LINE, DW_FORM_UDATA),
            (DW_AT_EXTERNAL, DW_FORM_FLAG_PRESENT),
        ],
    );
    push_abbrev(
        &mut out,
        ABBREV_SUBPROGRAM_LOCAL,
        DW_TAG_SUBPROGRAM,
        DW_CHILDREN_YES,
        &[
            (DW_AT_LOW_PC, DW_FORM_ADDR),
            (DW_AT_HIGH_PC, DW_FORM_DATA4),
            (DW_AT_FRAME_BASE, DW_FORM_EXPRLOC),
            (DW_AT_NAME, DW_FORM_STRP),
            (DW_AT_LINKAGE_NAME, DW_FORM_STRP),
            (DW_AT_DECL_FILE, DW_FORM_UDATA),
            (DW_AT_DECL_LINE, DW_FORM_UDATA),
        ],
    );
    push_abbrev(
        &mut out,
        ABBREV_SUBPROGRAM_EXTERNAL_NO_FB,
        DW_TAG_SUBPROGRAM,
        DW_CHILDREN_NO,
        &[
            (DW_AT_LOW_PC, DW_FORM_ADDR),
            (DW_AT_HIGH_PC, DW_FORM_DATA4),
            (DW_AT_NAME, DW_FORM_STRP),
            (DW_AT_LINKAGE_NAME, DW_FORM_STRP),
            (DW_AT_DECL_FILE, DW_FORM_UDATA),
            (DW_AT_DECL_LINE, DW_FORM_UDATA),
            (DW_AT_EXTERNAL, DW_FORM_FLAG_PRESENT),
        ],
    );
    push_abbrev(
        &mut out,
        ABBREV_SUBPROGRAM_LOCAL_NO_FB,
        DW_TAG_SUBPROGRAM,
        DW_CHILDREN_NO,
        &[
            (DW_AT_LOW_PC, DW_FORM_ADDR),
            (DW_AT_HIGH_PC, DW_FORM_DATA4),
            (DW_AT_NAME, DW_FORM_STRP),
            (DW_AT_LINKAGE_NAME, DW_FORM_STRP),
            (DW_AT_DECL_FILE, DW_FORM_UDATA),
            (DW_AT_DECL_LINE, DW_FORM_UDATA),
        ],
    );
    let line_attrs = [
        (DW_AT_LOW_PC, DW_FORM_ADDR),
        (DW_AT_HIGH_PC, DW_FORM_DATA4),
        (DW_AT_NAME, DW_FORM_STRP),
        (DW_AT_DECL_FILE, DW_FORM_UDATA),
        (DW_AT_DECL_LINE, DW_FORM_UDATA),
        (DW_AT_EXTERNAL, DW_FORM_FLAG_PRESENT),
    ];
    for (code, attrs) in [
        (ABBREV_LINES_EXTERNAL, &line_attrs[..]),
        (ABBREV_LINES_LOCAL, &line_attrs[..line_attrs.len() - 1]),
    ] {
        push_abbrev(&mut out, code, DW_TAG_SUBPROGRAM, DW_CHILDREN_NO, attrs);
    }
    push_abbrev(
        &mut out,
        ABBREV_FORMAL_PARAM,
        DW_TAG_FORMAL_PARAMETER,
        DW_CHILDREN_NO,
        &[
            (DW_AT_LOCATION, DW_FORM_EXPRLOC),
            (DW_AT_NAME, DW_FORM_STRP),
            (DW_AT_TYPE, DW_FORM_REF4),
        ],
    );
    push_abbrev(
        &mut out,
        ABBREV_VARIABLE,
        DW_TAG_VARIABLE,
        DW_CHILDREN_NO,
        &[
            (DW_AT_LOCATION, DW_FORM_EXPRLOC),
            (DW_AT_NAME, DW_FORM_STRP),
            (DW_AT_TYPE, DW_FORM_REF4),
        ],
    );
    push_abbrev(
        &mut out,
        ABBREV_BASE_TYPE,
        DW_TAG_BASE_TYPE,
        DW_CHILDREN_NO,
        &[
            (DW_AT_NAME, DW_FORM_STRP),
            (DW_AT_ENCODING, DW_FORM_DATA1),
            (DW_AT_BYTE_SIZE, DW_FORM_UDATA),
        ],
    );
    push_abbrev(
        &mut out,
        ABBREV_POINTER_TYPE,
        DW_TAG_POINTER_TYPE,
        DW_CHILDREN_NO,
        &[
            (DW_AT_TYPE, DW_FORM_REF4),
            (DW_AT_BYTE_SIZE, DW_FORM_DATA1),
        ],
    );
    push_abbrev(
        &mut out,
        ABBREV_VOID_POINTER_TYPE,
        DW_TAG_POINTER_TYPE,
        DW_CHILDREN_NO,
        &[(DW_AT_BYTE_SIZE, DW_FORM_DATA1)],
    );
    push_abbrev(
        &mut out,
        ABBREV_REFERENCE_TYPE,
        DW_TAG_REFERENCE_TYPE,
        DW_CHILDREN_NO,
        &[
            (DW_AT_TYPE, DW_FORM_REF4),
            (DW_AT_BYTE_SIZE, DW_FORM_DATA1),
        ],
    );
    push_abbrev(
        &mut out,
        ABBREV_STRUCT_TYPE,
        DW_TAG_STRUCTURE_TYPE,
        DW_CHILDREN_YES,
        &[
            (DW_AT_NAME, DW_FORM_STRP),
            (DW_AT_BYTE_SIZE, DW_FORM_UDATA),
        ],
    );
    push_abbrev(
        &mut out,
        ABBREV_MEMBER,
        DW_TAG_MEMBER,
        DW_CHILDREN_NO,
        &[
            (DW_AT_NAME, DW_FORM_STRP),
            (DW_AT_TYPE, DW_FORM_REF4),
            (DW_AT_DATA_MEMBER_LOCATION, DW_FORM_UDATA),
        ],
    );
    push_abbrev(
        &mut out,
        ABBREV_ENUM_TYPE,
        DW_TAG_ENUMERATION_TYPE,
        DW_CHILDREN_YES,
        &[
            (DW_AT_NAME, DW_FORM_STRP),
            (DW_AT_BYTE_SIZE, DW_FORM_UDATA),
        ],
    );
    push_abbrev(
        &mut out,
        ABBREV_ENUMERATOR,
        DW_TAG_ENUMERATOR,
        DW_CHILDREN_NO,
        &[
            (DW_AT_NAME, DW_FORM_STRP),
            (DW_AT_CONST_VALUE, DW_FORM_SDATA),
        ],
    );
    push_abbrev(
        &mut out,
        ABBREV_ARRAY_TYPE,
        DW_TAG_ARRAY_TYPE,
        DW_CHILDREN_YES,
        &[(DW_AT_TYPE, DW_FORM_REF4)],
    );
    push_abbrev(
        &mut out,
        ABBREV_SUBRANGE_TYPE,
        DW_TAG_SUBRANGE_TYPE,
        DW_CHILDREN_NO,
        &[(DW_AT_COUNT, DW_FORM_UDATA)],
    );
    push_abbrev(
        &mut out,
        ABBREV_SUBROUTINE_RET,
        DW_TAG_SUBROUTINE_TYPE,
        DW_CHILDREN_YES,
        &[(DW_AT_TYPE, DW_FORM_REF4)],
    );
    push_abbrev(
        &mut out,
        ABBREV_SUBROUTINE_VOID,
        DW_TAG_SUBROUTINE_TYPE,
        DW_CHILDREN_YES,
        &[],
    );
    push_abbrev(
        &mut out,
        ABBREV_SUBROUTINE_PARAM,
        DW_TAG_FORMAL_PARAMETER,
        DW_CHILDREN_NO,
        &[(DW_AT_TYPE, DW_FORM_REF4)],
    );
    push_abbrev(
        &mut out,
        ABBREV_CU_CONTIGUOUS,
        DW_TAG_COMPILE_UNIT,
        DW_CHILDREN_YES,
        &[
            (DW_AT_PRODUCER, DW_FORM_STRP),
            (DW_AT_LANGUAGE, DW_FORM_DATA2),
            (DW_AT_NAME, DW_FORM_STRP),
            (DW_AT_COMP_DIR, DW_FORM_STRP),
            (DW_AT_STMT_LIST, DW_FORM_SEC_OFFSET),
            (DW_AT_LOW_PC, DW_FORM_ADDR),
            (DW_AT_HIGH_PC, DW_FORM_DATA4),
        ],
    );

    // End of abbrev table.
    out.push(0);
    out
}

fn build_ranges(
    version: DwarfVersion,
    functions: &[DefinedFunction],
) -> (DwarfSectionKind, Vec<u8>, Vec<DwarfReloc>, u32) {
    let mut bytes = Vec::new();
    let mut relocs = Vec::new();

    match version {
        DwarfVersion::V4 => {
            for func in functions {
                if func.bytes.is_empty() {
                    continue;
                }
                let start_off = bytes.len() as u32;
                bytes.extend_from_slice(&0u64.to_le_bytes());
                relocs.push(DwarfReloc {
                    offset: start_off,
                    target: DwarfRelocTarget::CodeAddress {
                        symbol: func.symbol.id,
                        addend: 0,
                    },
                });
                let end_off = bytes.len() as u32;
                bytes.extend_from_slice(&0u64.to_le_bytes());
                relocs.push(DwarfReloc {
                    offset: end_off,
                    target: DwarfRelocTarget::CodeAddress {
                        symbol: func.symbol.id,
                        addend: func.bytes.len() as i64,
                    },
                });
            }
            // End-of-list marker (0, 0).
            bytes.extend_from_slice(&0u64.to_le_bytes());
            bytes.extend_from_slice(&0u64.to_le_bytes());
            (DwarfSectionKind::Ranges, bytes, relocs, 0)
        }
        DwarfVersion::V5 => {
            // DWARF v5 .debug_rnglists header (12 bytes):
            // unit_length (u32), version (u16=5), address_size (u8=8),
            // segment_selector_size (u8=0), offset_entry_count (u32=0).
            bytes.extend_from_slice(&0u32.to_le_bytes()); // unit_length patched below
            bytes.extend_from_slice(&5u16.to_le_bytes());
            bytes.push(8);
            bytes.push(0);
            bytes.extend_from_slice(&0u32.to_le_bytes());
            let list_start = bytes.len() as u32;

            for func in functions {
                if func.bytes.is_empty() {
                    continue;
                }
                bytes.push(DW_RLE_START_LENGTH);
                let addr_off = bytes.len() as u32;
                bytes.extend_from_slice(&0u64.to_le_bytes());
                relocs.push(DwarfReloc {
                    offset: addr_off,
                    target: DwarfRelocTarget::CodeAddress {
                        symbol: func.symbol.id,
                        addend: 0,
                    },
                });
                write_uleb128(&mut bytes, func.bytes.len() as u64);
            }
            bytes.push(DW_RLE_END_OF_LIST);

            let unit_len = (bytes.len() - 4) as u32;
            bytes[0..4].copy_from_slice(&unit_len.to_le_bytes());
            (DwarfSectionKind::Rnglists, bytes, relocs, list_start)
        }
    }
}

fn build_line(
    arch: Arch,
    debug_info: &DebugInfo,
    functions: &[DefinedFunction],
) -> (Vec<u8>, Vec<DwarfReloc>) {
    let mut bytes = Vec::new();
    let mut relocs = Vec::new();

    // Unit length placeholder.
    bytes.extend_from_slice(&0u32.to_le_bytes());

    let std_opcode_lengths: [u8; 12] = [0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1];
    const LINE_BASE: i64 = -5;
    const LINE_RANGE: i64 = 14;
    const OPCODE_BASE: u64 = 13;
    const MAX_OP_ADVANCE: u64 = (255 - OPCODE_BASE) / (LINE_RANGE as u64); // 17

    // On AArch64, every instruction is 4 bytes; use `minimum_instruction_length = 4`
    // whenever all line entries and function lengths are 4-byte aligned to quadruple
    // the PC reach of every 1-byte special opcode (up to 68 bytes per opcode).
    let min_inst_len: u32 = if arch == Arch::AArch64
        && functions
            .iter()
            .filter(|f| !f.line_entries.is_empty())
            .all(|f| {
                f.bytes.len().is_multiple_of(4)
                    && f.line_entries
                        .iter()
                        .all(|e| e.code_offset.is_multiple_of(4))
            }) {
        4
    } else {
        1
    };

    // Build deduplicated directory table deterministically.
    let mut directories: Vec<&str> = Vec::new();
    let mut dir_index: FxHashMap<&str, u64> = FxHashMap::default();
    if debug_info.dwarf_version == DwarfVersion::V5 {
        // DWARF v5 requires index 0 to be the compilation directory.
        directories.push(debug_info.comp_dir.as_str());
        dir_index.insert(debug_info.comp_dir.as_str(), 0);
    }

    let mut file_entries: Vec<(&str, u64)> = Vec::new();
    if debug_info.files.is_empty() {
        file_entries.push((debug_info.main_file.as_str(), 0));
    } else {
        file_entries.reserve(debug_info.files.len());
        for f in &debug_info.files {
            let d_idx = match f.directory.as_deref() {
                Some(d) if !d.is_empty() && d != debug_info.comp_dir => {
                    *dir_index.entry(d).or_insert_with(|| {
                        let idx = match debug_info.dwarf_version {
                            DwarfVersion::V4 => (directories.len() + 1) as u64, // v4: 0 = comp_dir, 1+ = table
                            DwarfVersion::V5 => directories.len() as u64,
                        };
                        directories.push(d);
                        idx
                    })
                }
                _ => 0,
            };
            file_entries.push((f.path.as_str(), d_idx));
        }
    }

    match debug_info.dwarf_version {
        DwarfVersion::V4 => {
            bytes.extend_from_slice(&4u16.to_le_bytes());
            let header_len_pos = bytes.len();
            bytes.extend_from_slice(&0u32.to_le_bytes());
            let header_start = bytes.len();

            bytes.push(min_inst_len as u8); // minimum_instruction_length
            bytes.push(1); // maximum_operations_per_instruction
            bytes.push(1); // default_is_stmt
            bytes.push((LINE_BASE as i8) as u8); // line_base
            bytes.push(LINE_RANGE as u8); // line_range
            bytes.push(OPCODE_BASE as u8); // opcode_base
            bytes.extend_from_slice(&std_opcode_lengths);

            // Include directories (1-based) terminated by NUL.
            for d in &directories {
                bytes.extend_from_slice(d.as_bytes());
                bytes.push(0);
            }
            bytes.push(0);

            // File names (1-based) terminated by NUL.
            for (path, d_idx) in &file_entries {
                bytes.extend_from_slice(path.as_bytes());
                bytes.push(0);
                write_uleb128(&mut bytes, *d_idx);
                write_uleb128(&mut bytes, 0); // mtime
                write_uleb128(&mut bytes, 0); // size
            }
            bytes.push(0);

            let header_len = (bytes.len() - header_start) as u32;
            bytes[header_len_pos..header_len_pos + 4].copy_from_slice(&header_len.to_le_bytes());
        }
        DwarfVersion::V5 => {
            bytes.extend_from_slice(&5u16.to_le_bytes());
            bytes.push(8); // address_size
            bytes.push(0); // segment_selector_size
            let header_len_pos = bytes.len();
            bytes.extend_from_slice(&0u32.to_le_bytes());
            let header_start = bytes.len();

            bytes.push(min_inst_len as u8); // minimum_instruction_length
            bytes.push(1); // maximum_operations_per_instruction
            bytes.push(1); // default_is_stmt
            bytes.push((LINE_BASE as i8) as u8); // line_base
            bytes.push(LINE_RANGE as u8); // line_range
            bytes.push(OPCODE_BASE as u8); // opcode_base
            bytes.extend_from_slice(&std_opcode_lengths);

            // directory_entry_format_count = 1: (DW_LNCT_path, DW_FORM_string)
            bytes.push(1);
            write_uleb128(&mut bytes, DW_LNCT_PATH);
            write_uleb128(&mut bytes, DW_FORM_STRING);
            write_uleb128(&mut bytes, directories.len() as u64);
            for d in &directories {
                bytes.extend_from_slice(d.as_bytes());
                bytes.push(0);
            }

            // file_name_entry_format_count = 2: (path, string), (directory_index, udata)
            bytes.push(2);
            write_uleb128(&mut bytes, DW_LNCT_PATH);
            write_uleb128(&mut bytes, DW_FORM_STRING);
            write_uleb128(&mut bytes, DW_LNCT_DIRECTORY_INDEX);
            write_uleb128(&mut bytes, DW_FORM_UDATA);
            write_uleb128(&mut bytes, file_entries.len() as u64);
            for (path, d_idx) in &file_entries {
                bytes.extend_from_slice(path.as_bytes());
                bytes.push(0);
                write_uleb128(&mut bytes, *d_idx);
            }

            let header_len = (bytes.len() - header_start) as u32;
            bytes[header_len_pos..header_len_pos + 4].copy_from_slice(&header_len.to_le_bytes());
        }
    }

    // Emit line number program sequences for every function with line entries.
    let file_base = match debug_info.dwarf_version {
        DwarfVersion::V4 => 1u32,
        DwarfVersion::V5 => 0u32,
    };

    for func in functions {
        if func.line_entries.is_empty() {
            continue;
        }
        // DW_LNE_set_address (len=9, op=2, 8-byte reloc).
        bytes.push(0);
        write_uleb128(&mut bytes, 9);
        bytes.push(DW_LNE_SET_ADDRESS);
        let addr_off = bytes.len() as u32;
        bytes.extend_from_slice(&0u64.to_le_bytes());
        relocs.push(DwarfReloc {
            offset: addr_off,
            target: DwarfRelocTarget::CodeAddress {
                symbol: func.symbol.id,
                addend: 0,
            },
        });

        let mut cur_pc: u32 = 0;
        let mut cur_line: i64 = 1;
        let mut cur_file: u32 = 1; // DWARF default file register starts at 1
        let mut cur_col: u32 = 0;
        let mut cur_is_stmt = true;

        for entry in &func.line_entries {
            let target_file = entry.file_id + file_base;
            if target_file != cur_file {
                bytes.push(DW_LNS_SET_FILE);
                write_uleb128(&mut bytes, u64::from(target_file));
                cur_file = target_file;
            }
            if entry.column != cur_col {
                bytes.push(DW_LNS_SET_COLUMN);
                write_uleb128(&mut bytes, u64::from(entry.column));
                cur_col = entry.column;
            }
            if entry.is_stmt != cur_is_stmt {
                bytes.push(DW_LNS_NEGATE_STMT);
                cur_is_stmt = entry.is_stmt;
            }
            let target_line = i64::from(entry.line);
            let mut line_delta = target_line - cur_line;
            let op_advance = u64::from(entry.code_offset.saturating_sub(cur_pc) / min_inst_len);
            if entry.code_offset > cur_pc {
                cur_pc = entry.code_offset;
            }
            cur_line = target_line;

            // Emit line delta out of special-opcode range upfront via DW_LNS_advance_line.
            if !(LINE_BASE..(LINE_BASE + LINE_RANGE)).contains(&line_delta) {
                bytes.push(DW_LNS_ADVANCE_LINE);
                write_sleb128(&mut bytes, line_delta);
                line_delta = 0;
            }

            let line_adj = (line_delta - LINE_BASE) as u64;
            let direct_opcode = OPCODE_BASE
                .saturating_add(line_adj)
                .saturating_add(op_advance.saturating_mul(LINE_RANGE as u64));

            if direct_opcode <= 255 {
                if op_advance == 0 && line_delta == 0 {
                    bytes.push(DW_LNS_COPY);
                } else {
                    bytes.push(direct_opcode as u8);
                }
            } else if op_advance >= MAX_OP_ADVANCE
                && OPCODE_BASE
                    .saturating_add(line_adj)
                    .saturating_add(
                        (op_advance - MAX_OP_ADVANCE).saturating_mul(LINE_RANGE as u64),
                    )
                    <= 255
            {
                let rem_op = op_advance - MAX_OP_ADVANCE;
                bytes.push(DW_LNS_CONST_ADD_PC);
                bytes.push((OPCODE_BASE + line_adj + rem_op * (LINE_RANGE as u64)) as u8);
            } else {
                bytes.push(DW_LNS_ADVANCE_PC);
                write_uleb128(&mut bytes, op_advance);
                if line_delta == 0 {
                    bytes.push(DW_LNS_COPY);
                } else {
                    bytes.push((OPCODE_BASE + line_adj) as u8);
                }
            }
        }

        let func_len = func.bytes.len() as u32;
        if func_len > cur_pc {
            let op_advance = u64::from((func_len - cur_pc) / min_inst_len);
            if op_advance == MAX_OP_ADVANCE {
                bytes.push(DW_LNS_CONST_ADD_PC);
            } else if op_advance > 0 {
                bytes.push(DW_LNS_ADVANCE_PC);
                write_uleb128(&mut bytes, op_advance);
            }
        }

        // DW_LNE_end_sequence
        bytes.push(0);
        write_uleb128(&mut bytes, 1);
        bytes.push(DW_LNE_END_SEQUENCE);
    }

    let unit_len = (bytes.len() - 4) as u32;
    bytes[0..4].copy_from_slice(&unit_len.to_le_bytes());

    (bytes, relocs)
}

#[allow(clippy::too_many_arguments)]
fn build_info<'a>(
    arch: Arch,
    emit_section_relocs: bool,
    debug_info: &'a DebugInfo,
    functions: &'a [DefinedFunction],
    single_text_range: Option<(ObjSymbolId, u32)>,
    ranges_ref: Option<(DwarfSectionKind, u32)>,
    str_pool: &mut DebugStrPool<'a>,
) -> (Vec<u8>, Vec<DwarfReloc>) {
    let mut bytes = Vec::new();
    let mut relocs = Vec::new();

    let push_debug_off = |bytes: &mut Vec<u8>,
                          relocs: &mut Vec<DwarfReloc>,
                          section: DwarfSectionKind,
                          off: u32| {
        let place = bytes.len() as u32;
        if emit_section_relocs {
            bytes.extend_from_slice(&0u32.to_le_bytes());
            relocs.push(DwarfReloc {
                offset: place,
                target: DwarfRelocTarget::DebugOffset {
                    section,
                    offset: off,
                },
            });
        } else {
            bytes.extend_from_slice(&off.to_le_bytes());
        }
    };

    // 1. CU header.
    bytes.extend_from_slice(&0u32.to_le_bytes()); // unit_length patched at end
    match debug_info.dwarf_version {
        DwarfVersion::V4 => {
            bytes.extend_from_slice(&4u16.to_le_bytes());
            push_debug_off(&mut bytes, &mut relocs, DwarfSectionKind::Abbrev, 0);
            bytes.push(8); // address_size
        }
        DwarfVersion::V5 => {
            bytes.extend_from_slice(&5u16.to_le_bytes());
            bytes.push(DW_UT_COMPILE);
            bytes.push(8); // address_size
            push_debug_off(&mut bytes, &mut relocs, DwarfSectionKind::Abbrev, 0);
        }
    }

    // 2. DW_TAG_compile_unit DIE.
    let producer_str = str_pool.intern(&debug_info.producer);
    let main_file_str = str_pool.intern(&debug_info.main_file);
    let comp_dir_str = str_pool.intern(&debug_info.comp_dir);

    if single_text_range.is_some() {
        write_uleb128(&mut bytes, ABBREV_CU_CONTIGUOUS);
    } else if ranges_ref.is_some() {
        write_uleb128(&mut bytes, ABBREV_CU_WITH_RANGES);
    } else {
        write_uleb128(&mut bytes, ABBREV_CU_EMPTY);
    }
    push_debug_off(&mut bytes, &mut relocs, DwarfSectionKind::Str, producer_str);
    bytes.extend_from_slice(&DW_LANG_RUST.to_le_bytes());
    push_debug_off(&mut bytes, &mut relocs, DwarfSectionKind::Str, main_file_str);
    push_debug_off(&mut bytes, &mut relocs, DwarfSectionKind::Str, comp_dir_str);
    push_debug_off(&mut bytes, &mut relocs, DwarfSectionKind::Line, 0);
    if let Some((first_sym, total_len)) = single_text_range {
        let low_pc_off = bytes.len() as u32;
        bytes.extend_from_slice(&0u64.to_le_bytes());
        relocs.push(DwarfReloc {
            offset: low_pc_off,
            target: DwarfRelocTarget::CodeAddress {
                symbol: first_sym,
                addend: 0,
            },
        });
        bytes.extend_from_slice(&total_len.to_le_bytes());
    } else if let Some((ranges_kind, ranges_cu_offset)) = ranges_ref {
        // DW_AT_low_pc = 0 base address for ranges.
        bytes.extend_from_slice(&0u64.to_le_bytes());
        push_debug_off(&mut bytes, &mut relocs, ranges_kind, ranges_cu_offset);
    }

    // 3. Emit type DIEs in deterministic DebugTypeId order and record backpatch slots.
    let mut sorted_types: Vec<&DebugType> = debug_info.types.iter().collect();
    sorted_types.sort_by_key(|t| t.id());

    let mut type_die_offsets: FxHashMap<DebugTypeId, u32> = FxHashMap::default();
    let mut type_ref_patches: Vec<(usize, DebugTypeId)> = Vec::new();

    // Helper synthetic base type for slice `usize` length if any Slice type exists.
    let has_slice = sorted_types
        .iter()
        .any(|t| matches!(t, DebugType::Slice { .. }));
    let synth_usize_off = if has_slice {
        let off = bytes.len() as u32;
        let name_off = str_pool.intern("usize");
        write_uleb128(&mut bytes, ABBREV_BASE_TYPE);
        push_debug_off(&mut bytes, &mut relocs, DwarfSectionKind::Str, name_off);
        bytes.push(DW_ATE_UNSIGNED);
        write_uleb128(&mut bytes, 8);
        Some(off)
    } else {
        None
    };

    for ty in &sorted_types {
        match ty {
            DebugType::Primitive {
                id,
                name,
                byte_size,
                encoding,
            } => {
                type_die_offsets.insert(*id, bytes.len() as u32);
                let name_off = str_pool.intern(name);
                write_uleb128(&mut bytes, ABBREV_BASE_TYPE);
                push_debug_off(&mut bytes, &mut relocs, DwarfSectionKind::Str, name_off);
                bytes.push(encode_base_type(*encoding));
                write_uleb128(&mut bytes, u64::from(*byte_size));
            }
            DebugType::Pointer { id, pointee, .. } => {
                type_die_offsets.insert(*id, bytes.len() as u32);
                if let Some(target) = pointee {
                    write_uleb128(&mut bytes, ABBREV_POINTER_TYPE);
                    type_ref_patches.push((bytes.len(), *target));
                    bytes.extend_from_slice(&0u32.to_le_bytes());
                    bytes.push(8);
                } else {
                    write_uleb128(&mut bytes, ABBREV_VOID_POINTER_TYPE);
                    bytes.push(8);
                }
            }
            DebugType::Reference { id, referent, .. } => {
                type_die_offsets.insert(*id, bytes.len() as u32);
                write_uleb128(&mut bytes, ABBREV_REFERENCE_TYPE);
                type_ref_patches.push((bytes.len(), *referent));
                bytes.extend_from_slice(&0u32.to_le_bytes());
                bytes.push(8);
            }
            DebugType::Slice { id, name, elem } => {
                // Emit synthetic pointer-to-elem DIE first, then 16-byte struct `{ data_ptr, length }`.
                let ptr_die_off = bytes.len() as u32;
                write_uleb128(&mut bytes, ABBREV_POINTER_TYPE);
                type_ref_patches.push((bytes.len(), *elem));
                bytes.extend_from_slice(&0u32.to_le_bytes());
                bytes.push(8);

                type_die_offsets.insert(*id, bytes.len() as u32);
                let name_off = str_pool.intern(name);
                write_uleb128(&mut bytes, ABBREV_STRUCT_TYPE);
                push_debug_off(&mut bytes, &mut relocs, DwarfSectionKind::Str, name_off);
                write_uleb128(&mut bytes, 16);

                let data_ptr_name = str_pool.intern("data_ptr");
                write_uleb128(&mut bytes, ABBREV_MEMBER);
                push_debug_off(&mut bytes, &mut relocs, DwarfSectionKind::Str, data_ptr_name);
                bytes.extend_from_slice(&ptr_die_off.to_le_bytes());
                write_uleb128(&mut bytes, 0);

                let len_name = str_pool.intern("length");
                write_uleb128(&mut bytes, ABBREV_MEMBER);
                push_debug_off(&mut bytes, &mut relocs, DwarfSectionKind::Str, len_name);
                bytes.extend_from_slice(&synth_usize_off.unwrap_or(0).to_le_bytes());
                write_uleb128(&mut bytes, 8);

                bytes.push(0); // end struct children
            }
            DebugType::Array { id, elem, count } => {
                type_die_offsets.insert(*id, bytes.len() as u32);
                write_uleb128(&mut bytes, ABBREV_ARRAY_TYPE);
                type_ref_patches.push((bytes.len(), *elem));
                bytes.extend_from_slice(&0u32.to_le_bytes());

                write_uleb128(&mut bytes, ABBREV_SUBRANGE_TYPE);
                write_uleb128(&mut bytes, *count);

                bytes.push(0); // end array children
            }
            DebugType::Struct {
                id,
                name,
                byte_size,
                members,
            } => {
                type_die_offsets.insert(*id, bytes.len() as u32);
                let name_off = str_pool.intern(name);
                write_uleb128(&mut bytes, ABBREV_STRUCT_TYPE);
                push_debug_off(&mut bytes, &mut relocs, DwarfSectionKind::Str, name_off);
                write_uleb128(&mut bytes, u64::from(*byte_size));

                for m in members {
                    let m_name = str_pool.intern(&m.name);
                    write_uleb128(&mut bytes, ABBREV_MEMBER);
                    push_debug_off(&mut bytes, &mut relocs, DwarfSectionKind::Str, m_name);
                    type_ref_patches.push((bytes.len(), m.type_id));
                    bytes.extend_from_slice(&0u32.to_le_bytes());
                    write_uleb128(&mut bytes, u64::from(m.byte_offset));
                }
                bytes.push(0);
            }
            DebugType::Enum {
                id,
                name,
                byte_size,
                variants,
            } => {
                type_die_offsets.insert(*id, bytes.len() as u32);
                let name_off = str_pool.intern(name);
                write_uleb128(&mut bytes, ABBREV_ENUM_TYPE);
                push_debug_off(&mut bytes, &mut relocs, DwarfSectionKind::Str, name_off);
                write_uleb128(&mut bytes, u64::from(*byte_size));

                for v in variants {
                    let v_name = str_pool.intern(&v.name);
                    write_uleb128(&mut bytes, ABBREV_ENUMERATOR);
                    push_debug_off(&mut bytes, &mut relocs, DwarfSectionKind::Str, v_name);
                    write_sleb128(&mut bytes, v.value);
                }
                bytes.push(0);
            }
            DebugType::Function {
                id,
                return_type,
                params,
            } => {
                type_die_offsets.insert(*id, bytes.len() as u32);
                if let Some(rt) = return_type {
                    write_uleb128(&mut bytes, ABBREV_SUBROUTINE_RET);
                    type_ref_patches.push((bytes.len(), *rt));
                    bytes.extend_from_slice(&0u32.to_le_bytes());
                } else {
                    write_uleb128(&mut bytes, ABBREV_SUBROUTINE_VOID);
                }
                for p in params {
                    write_uleb128(&mut bytes, ABBREV_SUBROUTINE_PARAM);
                    type_ref_patches.push((bytes.len(), *p));
                    bytes.extend_from_slice(&0u32.to_le_bytes());
                }
                bytes.push(0);
            }
        }
    }

    // 4. Emit DW_TAG_subprogram DIEs and local parameter / variable children.
    let file_base = match debug_info.dwarf_version {
        DwarfVersion::V4 => 1u64,
        DwarfVersion::V5 => 0u64,
    };

    for func in functions {
        let is_external = func.symbol.linkage != Linkage::Local;
        let has_local_vars = !func.local_vars.is_empty();
        let line_tables_only = !has_local_vars && debug_info.types.is_empty();
        if line_tables_only && func.line_entries.is_empty() {
            continue;
        }
        let abbrev = match (is_external, has_local_vars) {
            (true, false) if line_tables_only => ABBREV_LINES_EXTERNAL,
            (false, false) if line_tables_only => ABBREV_LINES_LOCAL,
            (true, true) => ABBREV_SUBPROGRAM_EXTERNAL,
            (false, true) => ABBREV_SUBPROGRAM_LOCAL,
            (true, false) => ABBREV_SUBPROGRAM_EXTERNAL_NO_FB,
            (false, false) => ABBREV_SUBPROGRAM_LOCAL_NO_FB,
        };
        write_uleb128(&mut bytes, abbrev);

        let low_pc_off = bytes.len() as u32;
        bytes.extend_from_slice(&0u64.to_le_bytes());
        relocs.push(DwarfReloc {
            offset: low_pc_off,
            target: DwarfRelocTarget::CodeAddress {
                symbol: func.symbol.id,
                addend: 0,
            },
        });
        bytes.extend_from_slice(&(func.bytes.len() as u32).to_le_bytes());

        if has_local_vars {
            // DW_AT_frame_base = DW_OP_call_frame_cfa (1-byte exprloc).
            write_uleb128(&mut bytes, 1);
            bytes.push(DW_OP_CALL_FRAME_CFA);
        }

        // The ABI name precedes Mach-O prefixing. Full debug info shares
        // its string offset between DW_AT_name and DW_AT_linkage_name.
        let (raw_name, _) = func.symbol.raw_name_and_verbatim();
        let name_off = str_pool.intern(if line_tables_only {
            crate::dwarf_names::short_subprogram_name(raw_name)
        } else {
            raw_name
        });
        push_debug_off(&mut bytes, &mut relocs, DwarfSectionKind::Str, name_off);
        if !line_tables_only {
            push_debug_off(&mut bytes, &mut relocs, DwarfSectionKind::Str, name_off);
        }

        let (decl_file, decl_line) = func
            .line_entries
            .first()
            .map(|e| (u64::from(e.file_id) + file_base, u64::from(e.line)))
            .unwrap_or((file_base, 1));
        write_uleb128(&mut bytes, decl_file);
        write_uleb128(&mut bytes, decl_line);

        for var in &func.local_vars {
            write_uleb128(
                &mut bytes,
                if var.is_param {
                    ABBREV_FORMAL_PARAM
                } else {
                    ABBREV_VARIABLE
                },
            );
            let loc_expr = encode_location_expr(arch, &var.location);
            write_uleb128(&mut bytes, loc_expr.len() as u64);
            bytes.extend_from_slice(&loc_expr);

            let v_name = str_pool.intern(&var.name);
            push_debug_off(&mut bytes, &mut relocs, DwarfSectionKind::Str, v_name);

            type_ref_patches.push((bytes.len(), var.type_id));
            bytes.extend_from_slice(&0u32.to_le_bytes());
        }

        if has_local_vars {
            bytes.push(0); // end subprogram children
        }
    }

    bytes.push(0); // end CU children

    // 5. Patch all DW_FORM_ref4 type references with exact CU-relative DIE offsets.
    for (patch_pos, tid) in type_ref_patches {
        if let Some(&die_off) = type_die_offsets.get(&tid) {
            bytes[patch_pos..patch_pos + 4].copy_from_slice(&die_off.to_le_bytes());
        }
    }

    let unit_len = (bytes.len() - 4) as u32;
    bytes[0..4].copy_from_slice(&unit_len.to_le_bytes());

    (bytes, relocs)
}

fn encode_base_type(enc: DebugBaseEncoding) -> u8 {
    match enc {
        DebugBaseEncoding::Signed => DW_ATE_SIGNED,
        DebugBaseEncoding::Unsigned => DW_ATE_UNSIGNED,
        DebugBaseEncoding::Float => DW_ATE_FLOAT,
        DebugBaseEncoding::Boolean => DW_ATE_BOOLEAN,
        DebugBaseEncoding::Char => DW_ATE_SIGNED_CHAR,
        DebugBaseEncoding::Utf => DW_ATE_UTF,
    }
}

fn encode_location_expr(arch: Arch, loc: &DebugLocation) -> Vec<u8> {
    let mut expr = Vec::new();
    match *loc {
        DebugLocation::Register(reg) => {
            if reg < 32 {
                expr.push(DW_OP_REG0 + reg as u8);
            } else {
                expr.push(DW_OP_REGX);
                write_uleb128(&mut expr, u64::from(reg));
            }
        }
        DebugLocation::FrameOffset(offset) => {
            expr.push(DW_OP_FBREG);
            write_sleb128(&mut expr, i64::from(offset));
        }
        DebugLocation::StackOffset(offset) => {
            expr.push(match arch {
                Arch::X86_64 => DW_OP_BREG7,
                Arch::AArch64 => DW_OP_BREG31,
                Arch::Wasm32 => unreachable!("wasm32 does not emit native DWARF in wz-obj"),
            });
            write_sleb128(&mut expr, i64::from(offset));
        }
        DebugLocation::ConstInt(value) => {
            expr.push(DW_OP_CONSTS);
            write_sleb128(&mut expr, value);
            expr.push(DW_OP_STACK_VALUE);
        }
    }
    expr
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{DebugFile, DebugVariable, LineEntry, SymbolDecl, SymbolKind, Visibility};

    fn read_uleb128(buf: &[u8], pos: &mut usize) -> u64 {
        let mut val = 0u64;
        let mut shift = 0u32;
        loop {
            let b = buf[*pos];
            *pos += 1;
            val |= u64::from(b & 0x7f) << shift;
            if (b & 0x80) == 0 {
                return val;
            }
            shift += 7;
        }
    }

    fn read_sleb128(buf: &[u8], pos: &mut usize) -> i64 {
        let mut val = 0i64;
        let mut shift = 0u32;
        loop {
            let b = buf[*pos];
            *pos += 1;
            val |= i64::from(b & 0x7f) << shift;
            shift += 7;
            if (b & 0x80) == 0 {
                if shift < 64 && (b & 0x40) != 0 {
                    val |= !0i64 << shift;
                }
                return val;
            }
        }
    }

    type DecodedLineRow = (u64, u32, i64, u32, bool);

    /// Minimal DWARF v4/v5 line number program decoder returning `(pc, file, line, col, is_stmt)`
    /// rows for each sequence, plus `(min_inst_len, special_opcode_count, const_add_pc_count)`.
    fn decode_line_program(bytes: &[u8]) -> (Vec<DecodedLineRow>, u8, usize, usize) {
        let unit_len = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
        assert_eq!(unit_len + 4, bytes.len());
        let version = u16::from_le_bytes(bytes[4..6].try_into().unwrap());
        let mut pos = 6usize;
        if version >= 5 {
            pos += 2; // address_size + segment_selector_size
        }
        let header_len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        let prog_start = pos + header_len;

        let min_inst_len = bytes[pos];
        let _max_ops = bytes[pos + 1];
        let default_is_stmt = bytes[pos + 2] != 0;
        let line_base = (bytes[pos + 3] as i8) as i64;
        let line_range = bytes[pos + 4] as u64;
        let opcode_base = bytes[pos + 5];

        pos = prog_start;
        let mut rows = Vec::new();
        let mut special_count = 0usize;
        let mut const_add_pc_count = 0usize;

        let mut pc = 0u64;
        let mut file = 1u32;
        let mut line = 1i64;
        let mut col = 0u32;
        let mut is_stmt = default_is_stmt;

        while pos < bytes.len() {
            let op = bytes[pos];
            pos += 1;
            if op == 0 {
                let len = read_uleb128(bytes, &mut pos) as usize;
                let end = pos + len;
                let sub = bytes[pos];
                pos += 1;
                match sub {
                    DW_LNE_END_SEQUENCE => {
                        pc = 0;
                        file = 1;
                        line = 1;
                        col = 0;
                        is_stmt = default_is_stmt;
                    }
                    DW_LNE_SET_ADDRESS => {
                        pc = u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap());
                    }
                    other => panic!("unexpected extended opcode {other}"),
                }
                pos = end;
            } else if op >= opcode_base {
                special_count += 1;
                let adj = u64::from(op - opcode_base);
                pc += u64::from(min_inst_len) * (adj / line_range);
                line += line_base + (adj % line_range) as i64;
                rows.push((pc, file, line, col, is_stmt));
            } else {
                match op {
                    DW_LNS_COPY => rows.push((pc, file, line, col, is_stmt)),
                    DW_LNS_ADVANCE_PC => {
                        let adv = read_uleb128(bytes, &mut pos);
                        pc += u64::from(min_inst_len) * adv;
                    }
                    DW_LNS_ADVANCE_LINE => {
                        line += read_sleb128(bytes, &mut pos);
                    }
                    DW_LNS_SET_FILE => {
                        file = read_uleb128(bytes, &mut pos) as u32;
                    }
                    DW_LNS_SET_COLUMN => {
                        col = read_uleb128(bytes, &mut pos) as u32;
                    }
                    DW_LNS_NEGATE_STMT => {
                        is_stmt = !is_stmt;
                    }
                    DW_LNS_CONST_ADD_PC => {
                        const_add_pc_count += 1;
                        let adj = u64::from(255 - opcode_base);
                        pc += u64::from(min_inst_len) * (adj / line_range);
                    }
                    other => panic!("unexpected standard opcode {other}"),
                }
            }
        }
        (rows, min_inst_len, special_count, const_add_pc_count)
    }

    #[test]
    fn build_line_uses_special_opcodes_and_roundtrips_identically() {
        let entries = vec![
            LineEntry { code_offset: 0, file_id: 0, line: 100, column: 1, is_stmt: true },
            LineEntry { code_offset: 4, file_id: 0, line: 101, column: 1, is_stmt: true },
            LineEntry { code_offset: 12, file_id: 0, line: 102, column: 5, is_stmt: true },
            LineEntry { code_offset: 16, file_id: 0, line: 100, column: 5, is_stmt: false },
            // +88 bytes = 22 instructions on ARM64 -> uses DW_LNS_CONST_ADD_PC (17) + special opcode (5)!
            LineEntry { code_offset: 104, file_id: 0, line: 103, column: 5, is_stmt: false },
            // Large jump (> 2 * max_op_advance) -> uses DW_LNS_ADVANCE_PC + special opcode.
            LineEntry { code_offset: 504, file_id: 0, line: 105, column: 5, is_stmt: true },
            // Large line jump + small PC delta.
            LineEntry { code_offset: 512, file_id: 0, line: 350, column: 5, is_stmt: true },
        ];
        let func = DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(1),
                name: "_RNvCs_test_line".to_owned(),
                linkage: Linkage::Global,
                visibility: Visibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            bytes: vec![0u8; 520],
            align: 4,
            relocs: Vec::new(),
            unwind: None,
            cold: false,
            address_significant: false,
            comdat: None,
            section_override: None,
            line_entries: entries.clone(),
            local_vars: Vec::new(),
        };

        for version in [DwarfVersion::V4, DwarfVersion::V5] {
            let file_base = if version == DwarfVersion::V4 { 1 } else { 0 };
            let debug_info = DebugInfo {
                producer: "wz-test".to_owned(),
                comp_dir: "/tmp".to_owned(),
                main_file: "main.rs".to_owned(),
                files: vec![DebugFile {
                    path: "main.rs".to_owned(),
                    directory: Some("/tmp".to_owned()),
                    md5: None,
                }],
                dwarf_version: version,
                emit_codeview: false,
                types: Vec::new(),
            };

            let (arm_bytes, _) = build_line(Arch::AArch64, &debug_info, std::slice::from_ref(&func));
            let (arm_rows, arm_min_inst, arm_special, arm_const_add) =
                decode_line_program(&arm_bytes);
            assert_eq!(arm_min_inst, 4);
            assert!(arm_special >= 6, "expected special opcodes, got {arm_special}");
            assert!(arm_const_add >= 1, "expected DW_LNS_CONST_ADD_PC, got {arm_const_add}");

            let expected: Vec<(u64, u32, i64, u32, bool)> = entries
                .iter()
                .map(|e| (u64::from(e.code_offset), e.file_id + file_base, i64::from(e.line), e.column, e.is_stmt))
                .collect();
            assert_eq!(arm_rows, expected);

            let (x86_bytes, _) = build_line(Arch::X86_64, &debug_info, std::slice::from_ref(&func));
            let (x86_rows, x86_min_inst, x86_special, _) = decode_line_program(&x86_bytes);
            assert_eq!(x86_min_inst, 1);
            assert!(x86_special >= 4);
            assert_eq!(x86_rows, expected);
            assert!(arm_bytes.len() <= x86_bytes.len());
        }
    }

    #[test]
    fn macho_debug_str_deduplicates_symbol_name_and_skips_ranges_for_single_section() {
        let debug_info = DebugInfo {
            producer: "wz-test".to_owned(),
            comp_dir: "/tmp".to_owned(),
            main_file: "lib.rs".to_owned(),
            files: vec![DebugFile {
                path: "lib.rs".to_owned(),
                directory: Some("/tmp".to_owned()),
                md5: None,
            }],
            dwarf_version: DwarfVersion::V4,
            emit_codeview: false,
            types: Vec::new(),
        };
        let sym_name = "_RNvCs12345678_8my_crate12long_fn_name";
        let func = DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(1),
                name: sym_name.to_owned(),
                linkage: Linkage::Global,
                visibility: Visibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            bytes: vec![0u8; 32],
            align: 4,
            relocs: Vec::new(),
            unwind: None,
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
        };
        let mut local = func.clone();
        local.symbol.id = ObjSymbolId(2);
        local.symbol.linkage = Linkage::Local;
        local.symbol.name = "_ZN3app12long_fn_name17h0123456789abcdefE".to_owned();
        let mut skipped = func.clone();
        skipped.symbol.id = ObjSymbolId(3);
        skipped.symbol.name = "without_lines".to_owned();
        skipped.line_entries.clear();

        let built = build_dwarf(
            Arch::AArch64,
            ObjectFormat::MachO,
            &debug_info,
            &[func, local, skipped],
            Some((ObjSymbolId(1), 96)),
        );
        // No __debug_ranges / __debug_rnglists when contiguous range is provided.
        assert!(
            built
                .sections
                .iter()
                .all(|s| !matches!(s.kind, DwarfSectionKind::Ranges | DwarfSectionKind::Rnglists))
        );
        // Different ABI names share one leaf. The line-less function needs no string.
        let str_sec = built
            .sections
            .iter()
            .find(|s| s.kind == DwarfSectionKind::Str)
            .unwrap();
        let strings: Vec<&str> = str_sec
            .bytes
            .split(|&b| b == 0)
            .filter(|s| !s.is_empty())
            .map(|s| std::str::from_utf8(s).unwrap())
            .collect();
        assert_eq!(strings, ["wz-test", "lib.rs", "/tmp", "long_fn_name"]);

        let info = built.sections.iter().find(|s| s.kind == DwarfSectionKind::Info).unwrap();
        // One CU low_pc, then just the two functions with line rows. Each
        // subprogram's single-byte abbreviation immediately precedes low_pc.
        assert_eq!(info.relocs.len(), 3);
        for (r, code) in info.relocs[1..].iter().zip([ABBREV_LINES_EXTERNAL, ABBREV_LINES_LOCAL]) {
            assert_eq!(u64::from(info.bytes[r.offset as usize - 1]), code);
        }
    }

    #[test]
    fn subprogram_omits_frame_base_when_local_vars_empty() {
        let ty_i64 = DebugTypeId(1);
        let mk_fn = |id: u32, name: &str, linkage: Linkage, local_vars: Vec<DebugVariable>| {
            DefinedFunction {
                symbol: SymbolDecl {
                    id: ObjSymbolId(id),
                    name: name.to_owned(),
                    linkage,
                    visibility: Visibility::Default,
                    kind: SymbolKind::Function,
                    weak_import: false,
                    verbatim_name: false,
                },
                bytes: vec![0u8; 16],
                align: 4,
                relocs: Vec::new(),
                unwind: None,
                cold: false,
                address_significant: false,
                comdat: None,
                section_override: None,
                line_entries: Vec::new(),
                local_vars,
            }
        };
        let param = DebugVariable {
            name: "x".to_owned(),
            is_param: true,
            type_id: ty_i64,
            location: DebugLocation::FrameOffset(-8),
            scope_start: 0,
            scope_end: 16,
        };
        let functions = vec![
            mk_fn(1, "_RNvC3app4main", Linkage::Global, vec![param.clone()]),
            mk_fn(2, "loc_with_var", Linkage::Local, vec![param]),
            mk_fn(3, "ext_no_var", Linkage::Global, Vec::new()),
            mk_fn(4, "loc_no_var", Linkage::Local, Vec::new()),
        ];

        for version in [DwarfVersion::V4, DwarfVersion::V5] {
            let debug_info = DebugInfo {
                producer: "wz-test".to_owned(),
                comp_dir: "/tmp".to_owned(),
                main_file: "lib.rs".to_owned(),
                files: vec![DebugFile {
                    path: "lib.rs".to_owned(),
                    directory: Some("/tmp".to_owned()),
                    md5: None,
                }],
                dwarf_version: version,
                emit_codeview: false,
                types: vec![DebugType::Primitive {
                    id: ty_i64,
                    name: "i64".to_owned(),
                    byte_size: 8,
                    encoding: DebugBaseEncoding::Signed,
                }],
            };

            let built = build_dwarf(
                Arch::AArch64,
                ObjectFormat::Elf,
                &debug_info,
                &functions,
                None,
            );
            let abbrev_bytes = &built
                .sections
                .iter()
                .find(|s| s.kind == DwarfSectionKind::Abbrev)
                .unwrap()
                .bytes;
            let info = built.sections.iter().find(|s| s.kind == DwarfSectionKind::Info).unwrap();
            let info_bytes = &info.bytes;
            let strings = &built.sections.iter().find(|s| s.kind == DwarfSectionKind::Str).unwrap().bytes;

            // Parse `.debug_abbrev`.
            type AbbrevEntry = (u64, bool, Vec<(u64, u64)>);
            let mut abbrevs: FxHashMap<u64, AbbrevEntry> = FxHashMap::default();
            let mut apos = 0usize;
            while apos < abbrev_bytes.len() {
                let code = read_uleb128(abbrev_bytes, &mut apos);
                if code == 0 {
                    break;
                }
                let tag = read_uleb128(abbrev_bytes, &mut apos);
                let has_children = abbrev_bytes[apos] != 0;
                apos += 1;
                let mut attrs = Vec::new();
                loop {
                    let attr = read_uleb128(abbrev_bytes, &mut apos);
                    let form = read_uleb128(abbrev_bytes, &mut apos);
                    if attr == 0 && form == 0 {
                        break;
                    }
                    attrs.push((attr, form));
                }
                abbrevs.insert(code, (tag, has_children, attrs));
            }
            for code in [ABBREV_LINES_EXTERNAL, ABBREV_LINES_LOCAL] {
                let (tag, children, attrs) = &abbrevs[&code];
                assert_eq!(*tag, DW_TAG_SUBPROGRAM);
                assert!(!*children);
                assert!(attrs.contains(&(DW_AT_NAME, DW_FORM_STRP)));
                assert!(!attrs.iter().any(|&(attr, _)| attr == DW_AT_LINKAGE_NAME));
                assert_eq!(attrs.contains(&(DW_AT_EXTERNAL, DW_FORM_FLAG_PRESENT)), code == ABBREV_LINES_EXTERNAL);
            }

            // Parse `.debug_info` and record each DW_TAG_subprogram's abbrev and DW_AT_frame_base.
            let unit_len = u32::from_le_bytes(info_bytes[0..4].try_into().unwrap()) as usize;
            assert_eq!(unit_len + 4, info_bytes.len());
            let mut pos = match version {
                DwarfVersion::V4 => 11usize,
                DwarfVersion::V5 => 12usize,
            };
            let mut depth = 0usize;
            let mut subprograms: Vec<(u64, bool, Option<Vec<u8>>)> = Vec::new();
            while pos < info_bytes.len() {
                let code = read_uleb128(info_bytes, &mut pos);
                if code == 0 {
                    depth = depth.checked_sub(1).expect("unmatched DIE terminator");
                    if depth == 0 {
                        break;
                    }
                    continue;
                }
                let &(tag, has_children, ref attrs) =
                    abbrevs.get(&code).expect("unknown abbrev code");
                let mut frame_base = None;
                for &(attr, form) in attrs {
                    if attr == DW_AT_LINKAGE_NAME {
                        let reloc = info.relocs.iter().find(|r| r.offset as usize == pos).unwrap();
                        let DwarfRelocTarget::DebugOffset { section: DwarfSectionKind::Str, offset } = reloc.target else {
                            panic!("expected linkage name relocation into .debug_str");
                        };
                        let name = strings[offset as usize..].split(|&b| b == 0).next().unwrap();
                        assert_eq!(name, functions[subprograms.len()].symbol.name.as_bytes());
                    }
                    match form {
                        DW_FORM_ADDR => pos += 8,
                        DW_FORM_DATA4 | DW_FORM_STRP | DW_FORM_REF4 | DW_FORM_SEC_OFFSET => {
                            pos += 4;
                        }
                        DW_FORM_DATA2 => pos += 2,
                        DW_FORM_DATA1 => pos += 1,
                        DW_FORM_UDATA => {
                            let _ = read_uleb128(info_bytes, &mut pos);
                        }
                        DW_FORM_SDATA => {
                            let _ = read_sleb128(info_bytes, &mut pos);
                        }
                        DW_FORM_FLAG_PRESENT => {}
                        DW_FORM_EXPRLOC => {
                            let len = read_uleb128(info_bytes, &mut pos) as usize;
                            let expr = info_bytes[pos..pos + len].to_vec();
                            pos += len;
                            if attr == DW_AT_FRAME_BASE {
                                frame_base = Some(expr);
                            }
                        }
                        other => panic!("unexpected DWARF form 0x{other:x}"),
                    }
                }
                if tag == DW_TAG_SUBPROGRAM {
                    assert!(attrs.contains(&(DW_AT_LINKAGE_NAME, DW_FORM_STRP)));
                    subprograms.push((code, has_children, frame_base));
                }
                if has_children {
                    depth += 1;
                }
            }
            assert_eq!(depth, 0);
            assert_eq!(pos, info_bytes.len());
            assert_eq!(
                subprograms,
                vec![
                    (
                        ABBREV_SUBPROGRAM_EXTERNAL,
                        true,
                        Some(vec![DW_OP_CALL_FRAME_CFA]),
                    ),
                    (
                        ABBREV_SUBPROGRAM_LOCAL,
                        true,
                        Some(vec![DW_OP_CALL_FRAME_CFA]),
                    ),
                    (ABBREV_SUBPROGRAM_EXTERNAL_NO_FB, false, None),
                    (ABBREV_SUBPROGRAM_LOCAL_NO_FB, false, None),
                ]
            );
        }
    }
}
