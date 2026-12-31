//! DWARF `.eh_frame` (CIE + FDE) and Itanium C++/Rust LSDA (`.gcc_except_table`)
//! binary encoders shared by the ELF64 and Mach-O 64 backends.

use std::collections::BTreeMap;

use wz_target::{Arch, ObjectFormat};

use crate::leb128::{pad_to_align, write_sleb128, write_uleb128};
use crate::model::{CfiOp, ItaniumLsda, ObjSymbolId};

// DWARF EH pointer encodings (LSB/DWARF Exception Header Encoding).
const DW_EH_PE_ABSPTR: u8 = 0x00;
const DW_EH_PE_ULEB128: u8 = 0x01;
const DW_EH_PE_SDATA4: u8 = 0x0b;
const DW_EH_PE_PCREL: u8 = 0x10;
const DW_EH_PE_INDIRECT: u8 = 0x80;
const DW_EH_PE_OMIT: u8 = 0xff;

// DWARF CFI opcodes.
const DW_CFA_NOP: u8 = 0x00;
const DW_CFA_ADVANCE_LOC1: u8 = 0x02;
const DW_CFA_ADVANCE_LOC2: u8 = 0x03;
const DW_CFA_ADVANCE_LOC4: u8 = 0x04;
const DW_CFA_OFFSET_EXTENDED: u8 = 0x05;
const DW_CFA_RESTORE_EXTENDED: u8 = 0x06;
const DW_CFA_UNDEFINED: u8 = 0x07;
const DW_CFA_SAME_VALUE: u8 = 0x08;
const DW_CFA_REGISTER: u8 = 0x09;
const DW_CFA_REMEMBER_STATE: u8 = 0x0a;
const DW_CFA_RESTORE_STATE: u8 = 0x0b;
const DW_CFA_DEF_CFA: u8 = 0x0c;
const DW_CFA_DEF_CFA_REGISTER: u8 = 0x0d;
const DW_CFA_DEF_CFA_OFFSET: u8 = 0x0e;
const DW_CFA_DEF_CFA_EXPRESSION: u8 = 0x0f;
const DW_CFA_EXPRESSION: u8 = 0x10;
const DW_CFA_OFFSET_EXTENDED_SF: u8 = 0x11;
const DW_CFA_VAL_EXPRESSION: u8 = 0x16;
const DW_CFA_AARCH64_NEGATE_RA_STATE: u8 = 0x2d;

/// Symbolic relocation emitted inside `.eh_frame` or an LSDA table.
#[derive(Clone, Debug)]
pub(crate) enum EhRelocTarget {
    /// Reference to a module symbol (function, personality, or RTTI type info).
    Symbol(ObjSymbolId),
    /// Reference to the LSDA table with index `usize` (offset 0 within its table/label).
    Lsda(usize),
}

/// Relocation kind required inside `.eh_frame` / `.gcc_except_table`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum EhRelocKind {
    /// 32-bit PC-relative (`R_X86_64_PC32` / `R_AARCH64_PREL32`).
    PcRel32,
    /// 32-bit PC-relative indirect pointer via hidden weak COMDAT `DW.ref.<sym>` on ELF.
    ElfIndirectPcRel32,
    /// 64-bit PC-relative via Mach-O `SUBTRACTOR(section_start) + UNSIGNED(target, -offset)`.
    MachoPcRel64Sub,
    /// 32-bit PC-relative indirect GOT pointer (`ARM64_RELOC_POINTER_TO_GOT` / `X86_64_RELOC_GOT`).
    MachoGotPcRel32,
}

#[derive(Clone, Debug)]
pub(crate) struct EhReloc {
    pub offset: u32,
    pub target: EhRelocTarget,
    pub kind: EhRelocKind,
    pub addend: i64,
}

/// One FDE emission request fed into [`build_eh_frame`].
pub(crate) struct FdeInput<'a> {
    pub func_symbol: ObjSymbolId,
    pub func_len: u32,
    pub cfi_ops: &'a [CfiOp],
    pub personality: Option<ObjSymbolId>,
    pub lsda_index: Option<usize>,
}

/// Serialized `.eh_frame` payload plus per-FDE byte offsets (needed by Mach-O
/// `__LD,__compact_unwind` DWARF fallback entries).
pub(crate) struct BuiltEhFrame {
    pub bytes: Vec<u8>,
    pub relocs: Vec<EhReloc>,
    /// Byte offset of each emitted FDE within `bytes`, matching the input slice order.
    pub fde_offsets: Vec<u32>,
}

/// Serialized Itanium LSDA payload plus relocations.
pub(crate) struct BuiltLsda {
    pub bytes: Vec<u8>,
    pub relocs: Vec<EhReloc>,
}

/// Encodes an Itanium C++/Rust LSDA table.
pub(crate) fn build_itanium_lsda(lsda: &ItaniumLsda, format: ObjectFormat) -> BuiltLsda {
    let mut bytes = Vec::new();
    let mut relocs = Vec::new();

    // 1. Build call-site table bytes first so we know exact length.
    let mut call_site_table = Vec::new();
    for cs in &lsda.call_sites {
        write_uleb128(&mut call_site_table, u64::from(cs.start));
        write_uleb128(&mut call_site_table, u64::from(cs.length));
        write_uleb128(&mut call_site_table, u64::from(cs.landing_pad));
        write_uleb128(&mut call_site_table, u64::from(cs.action));
    }

    // 2. Build action table bytes.
    let mut action_table = Vec::new();
    for act in &lsda.actions {
        write_sleb128(&mut action_table, i64::from(act.type_filter));
        write_sleb128(&mut action_table, i64::from(act.next_disp));
    }

    // 3. Emit LSDA header.
    // LPStart encoding: omitted (defaults to function start).
    bytes.push(DW_EH_PE_OMIT);

    let ttype_reloc_kind = match format {
        ObjectFormat::MachO => EhRelocKind::MachoGotPcRel32,
        ObjectFormat::Elf => EhRelocKind::ElfIndirectPcRel32,
        _ => EhRelocKind::PcRel32,
    };

    let have_tt_data = !lsda.type_table.is_empty() || !lsda.filter_table.is_empty();
    if !have_tt_data {
        bytes.push(DW_EH_PE_OMIT);
    } else {
        let ttype_enc = match format {
            ObjectFormat::MachO | ObjectFormat::Elf => {
                DW_EH_PE_INDIRECT | DW_EH_PE_PCREL | DW_EH_PE_SDATA4
            }
            _ => DW_EH_PE_PCREL | DW_EH_PE_SDATA4,
        };
        bytes.push(ttype_enc);

        // Compute call_site_encoding + call_site_table_len ULEB128 size + tables + 4-byte alignment
        // so TTypeBase points to the end of the type table.
        let mut cs_len_buf = Vec::new();
        write_uleb128(&mut cs_len_buf, call_site_table.len() as u64);
        let body_before_types = 1 + cs_len_buf.len() + call_site_table.len() + action_table.len();
        let types_bytes = lsda.type_table.len() * 4;

        // Solve exact ULEB128 size for ttype_base_offset including 4-byte alignment of type table.
        // Accept `ttype_offset_len` whenever `probe.len() <= ttype_offset_len` and write a
        // fixed-width padded ULEB128 of exact length `ttype_offset_len`. Because
        // `ttype_offset_len` strictly increases on every non-breaking iteration and is bounded
        // by 10 bytes for `u64`, this loop cannot oscillate at `2^(7k)` boundaries.
        let mut ttype_offset_len = 1usize;
        let ttype_offset_val = loop {
            let start_of_types = bytes.len() + ttype_offset_len + body_before_types;
            let aligned_start = (start_of_types + 3) & !3;
            let padding = aligned_start - start_of_types;
            let val = (body_before_types + padding + types_bytes) as u64;
            let mut probe = Vec::new();
            write_uleb128(&mut probe, val);
            if probe.len() <= ttype_offset_len {
                break val;
            }
            ttype_offset_len = probe.len();
        };
        write_uleb128_padded(&mut bytes, ttype_offset_val, ttype_offset_len);
    }

    // Call-site table encoding + length + payload.
    bytes.push(DW_EH_PE_ULEB128);
    write_uleb128(&mut bytes, call_site_table.len() as u64);
    bytes.extend_from_slice(&call_site_table);
    bytes.extend_from_slice(&action_table);

    // 4. Emit type table in reverse order (1-based negative indexing from TTypeBase),
    // followed immediately by the filter/exception-specification table starting at TTypeBase.
    if have_tt_data {
        pad_to_align(&mut bytes, 4, 0);
        for entry in lsda.type_table.iter().rev() {
            let off = bytes.len() as u32;
            bytes.extend_from_slice(&0u32.to_le_bytes());
            if let Some(sym) = entry {
                relocs.push(EhReloc {
                    offset: off,
                    target: EhRelocTarget::Symbol(*sym),
                    kind: ttype_reloc_kind,
                    addend: 0,
                });
            }
        }
        bytes.extend_from_slice(&lsda.filter_table);
    }

    BuiltLsda { bytes, relocs }
}

/// Builds a complete `.eh_frame` section (CIEs, FDEs, and 4-byte zero terminator).
pub(crate) fn build_eh_frame(
    arch: Arch,
    format: ObjectFormat,
    fdes: &[FdeInput<'_>],
) -> BuiltEhFrame {
    let mut bytes = Vec::new();
    let mut relocs = Vec::new();
    let mut fde_offsets = Vec::with_capacity(fdes.len());

    // Group CIEs deterministically by (personality, is_signal_frame).
    // None => "zR" CIE, Some(p) => "zPLR" CIE for `p`; a signal frame adds "S".
    let mut cie_offsets: BTreeMap<(Option<ObjSymbolId>, bool), u32> = BTreeMap::new();

    for fde in fdes {
        let is_signal_frame = fde.cfi_ops.contains(&CfiOp::SignalFrame);
        let cie_key = (fde.personality, is_signal_frame);
        let cie_start = if let Some(&existing) = cie_offsets.get(&cie_key) {
            existing
        } else {
            let start = bytes.len() as u32;
            emit_cie(
                arch,
                format,
                fde.personality,
                is_signal_frame,
                &mut bytes,
                &mut relocs,
            );
            cie_offsets.insert(cie_key, start);
            start
        };

        let fde_start = bytes.len() as u32;
        fde_offsets.push(fde_start);
        emit_fde(
            format,
            cie_start,
            fde.personality.is_some(),
            fde,
            &mut bytes,
            &mut relocs,
        );
    }

    // ELF `.eh_frame` terminates with a 4-byte zero length; Mach-O `ld64` parses
    // `__TEXT,__eh_frame` strictly by section length and rejects a trailing zero CIE.
    if format != ObjectFormat::MachO {
        bytes.extend_from_slice(&0u32.to_le_bytes());
    }

    BuiltEhFrame {
        bytes,
        relocs,
        fde_offsets,
    }
}

fn emit_cie(
    arch: Arch,
    format: ObjectFormat,
    personality: Option<ObjSymbolId>,
    is_signal_frame: bool,
    bytes: &mut Vec<u8>,
    relocs: &mut Vec<EhReloc>,
) {
    let length_pos = bytes.len();
    bytes.extend_from_slice(&0u32.to_le_bytes()); // patched after padding
    let body_start = bytes.len();

    // CIE_id = 0 in .eh_frame.
    bytes.extend_from_slice(&0u32.to_le_bytes());
    // CIE version = 1.
    bytes.push(1);

    // Augmentation string.
    if personality.is_some() {
        bytes.extend_from_slice(b"zPLR");
    } else {
        bytes.extend_from_slice(b"zR");
    }
    if is_signal_frame {
        bytes.push(b'S');
    }
    bytes.push(0);

    // Code alignment factor = 1 (allows exact byte offsets across both x86-64 and AArch64).
    write_uleb128(bytes, 1);
    // Data alignment factor = -8 (64-bit stack slots).
    write_sleb128(bytes, -8);

    // Return address register: RIP (16) on x86-64, X30/LR (30) on AArch64.
    let ra_reg = match arch {
        Arch::X86_64 => 16,
        Arch::AArch64 => 30,
        Arch::Wasm32 => unreachable!("wasm32 does not emit .eh_frame"),
    };
    write_uleb128(bytes, ra_reg);

    // FDE & LSDA pointer encodings.
    let (fde_enc, lsda_enc, pers_enc, pers_reloc_kind) = match format {
        ObjectFormat::MachO => (
            DW_EH_PE_PCREL | DW_EH_PE_ABSPTR,
            DW_EH_PE_PCREL | DW_EH_PE_ABSPTR,
            DW_EH_PE_INDIRECT | DW_EH_PE_PCREL | DW_EH_PE_SDATA4,
            EhRelocKind::MachoGotPcRel32,
        ),
        ObjectFormat::Elf => (
            DW_EH_PE_PCREL | DW_EH_PE_SDATA4,
            DW_EH_PE_PCREL | DW_EH_PE_SDATA4,
            DW_EH_PE_INDIRECT | DW_EH_PE_PCREL | DW_EH_PE_SDATA4,
            EhRelocKind::ElfIndirectPcRel32,
        ),
        _ => (
            DW_EH_PE_PCREL | DW_EH_PE_SDATA4,
            DW_EH_PE_PCREL | DW_EH_PE_SDATA4,
            DW_EH_PE_PCREL | DW_EH_PE_SDATA4,
            EhRelocKind::PcRel32,
        ),
    };

    if let Some(pers_sym) = personality {
        // Augmentation data: [P encoding (1B), P pointer (4B), L encoding (1B), R encoding (1B)] = 7 bytes.
        write_uleb128(bytes, 7);
        bytes.push(pers_enc);
        let pers_off = bytes.len() as u32;
        bytes.extend_from_slice(&0u32.to_le_bytes());
        relocs.push(EhReloc {
            offset: pers_off,
            target: EhRelocTarget::Symbol(pers_sym),
            kind: pers_reloc_kind,
            addend: 0,
        });
        bytes.push(lsda_enc);
        bytes.push(fde_enc);
    } else {
        // Augmentation data: [R encoding (1B)].
        write_uleb128(bytes, 1);
        bytes.push(fde_enc);
    }

    // Initial CFI instructions matching ABI entry state.
    match arch {
        Arch::X86_64 => {
            // DW_CFA_def_cfa(rsp=7, 8)
            encode_cfi_op(bytes, &CfiOp::DefCfa { reg: 7, offset: 8 });
            // DW_CFA_offset(rip=16, -8)
            encode_cfi_op(bytes, &CfiOp::Offset { reg: 16, offset: -8 });
        }
        Arch::AArch64 => {
            // DW_CFA_def_cfa(sp=31, 0)
            encode_cfi_op(bytes, &CfiOp::DefCfa { reg: 31, offset: 0 });
        }
        Arch::Wasm32 => unreachable!("wasm32 does not emit .eh_frame"),
    }

    // Pad CIE record size with DW_CFA_nop: 8B on Mach-O (`ld64`), 4B on ELF.
    let align = if format == ObjectFormat::MachO { 8 } else { 4 };
    pad_to_align(bytes, align, DW_CFA_NOP);
    let body_len = (bytes.len() - body_start) as u32;
    bytes[length_pos..length_pos + 4].copy_from_slice(&body_len.to_le_bytes());
}

fn emit_fde(
    format: ObjectFormat,
    cie_start: u32,
    cie_has_lsda: bool,
    fde: &FdeInput<'_>,
    bytes: &mut Vec<u8>,
    relocs: &mut Vec<EhReloc>,
) {
    let length_pos = bytes.len();
    bytes.extend_from_slice(&0u32.to_le_bytes());
    let body_start = bytes.len();

    // CIE pointer: relative backward offset from this field to CIE start.
    let cie_ptr = (body_start as u32) - cie_start;
    bytes.extend_from_slice(&cie_ptr.to_le_bytes());

    // PC begin + PC range.
    let pc_begin_off = bytes.len() as u32;
    match format {
        ObjectFormat::MachO => {
            bytes.extend_from_slice(&0u64.to_le_bytes());
            relocs.push(EhReloc {
                offset: pc_begin_off,
                target: EhRelocTarget::Symbol(fde.func_symbol),
                kind: EhRelocKind::MachoPcRel64Sub,
                addend: -i64::from(pc_begin_off),
            });
            bytes.extend_from_slice(&u64::from(fde.func_len).to_le_bytes());
        }
        _ => {
            bytes.extend_from_slice(&0u32.to_le_bytes());
            relocs.push(EhReloc {
                offset: pc_begin_off,
                target: EhRelocTarget::Symbol(fde.func_symbol),
                kind: EhRelocKind::PcRel32,
                addend: 0,
            });
            bytes.extend_from_slice(&fde.func_len.to_le_bytes());
        }
    }

    // Augmentation data (LSDA pointer if CIE has 'L').
    if cie_has_lsda {
        match format {
            ObjectFormat::MachO => {
                write_uleb128(bytes, 8);
                let lsda_off = bytes.len() as u32;
                bytes.extend_from_slice(&0u64.to_le_bytes());
                if let Some(lsda_idx) = fde.lsda_index {
                    relocs.push(EhReloc {
                        offset: lsda_off,
                        target: EhRelocTarget::Lsda(lsda_idx),
                        kind: EhRelocKind::MachoPcRel64Sub,
                        addend: -i64::from(lsda_off),
                    });
                }
            }
            _ => {
                write_uleb128(bytes, 4);
                let lsda_off = bytes.len() as u32;
                bytes.extend_from_slice(&0u32.to_le_bytes());
                if let Some(lsda_idx) = fde.lsda_index {
                    relocs.push(EhReloc {
                        offset: lsda_off,
                        target: EhRelocTarget::Lsda(lsda_idx),
                        kind: EhRelocKind::PcRel32,
                        addend: 0,
                    });
                }
            }
        }
    } else {
        write_uleb128(bytes, 0);
    }

    for op in fde.cfi_ops {
        encode_cfi_op(bytes, op);
    }

    let align = if format == ObjectFormat::MachO { 8 } else { 4 };
    pad_to_align(bytes, align, DW_CFA_NOP);
    let body_len = (bytes.len() - body_start) as u32;
    bytes[length_pos..length_pos + 4].copy_from_slice(&body_len.to_le_bytes());
}

fn encode_cfi_op(out: &mut Vec<u8>, op: &CfiOp) {
    match op {
        CfiOp::AdvanceLoc(0) => {}
        CfiOp::AdvanceLoc(delta) if *delta <= 0x3f => {
            out.push(0x40 | (*delta as u8));
        }
        CfiOp::AdvanceLoc(delta) if *delta <= u32::from(u8::MAX) => {
            out.push(DW_CFA_ADVANCE_LOC1);
            out.push(*delta as u8);
        }
        CfiOp::AdvanceLoc(delta) if *delta <= u32::from(u16::MAX) => {
            out.push(DW_CFA_ADVANCE_LOC2);
            out.extend_from_slice(&(*delta as u16).to_le_bytes());
        }
        CfiOp::AdvanceLoc(delta) => {
            out.push(DW_CFA_ADVANCE_LOC4);
            out.extend_from_slice(&delta.to_le_bytes());
        }
        CfiOp::DefCfa { reg, offset } => {
            out.push(DW_CFA_DEF_CFA);
            write_uleb128(out, u64::from(*reg));
            write_uleb128(out, *offset);
        }
        CfiOp::DefCfaRegister(reg) => {
            out.push(DW_CFA_DEF_CFA_REGISTER);
            write_uleb128(out, u64::from(*reg));
        }
        CfiOp::DefCfaOffset(offset) => {
            out.push(DW_CFA_DEF_CFA_OFFSET);
            write_uleb128(out, *offset);
        }
        CfiOp::Offset { reg, offset } => {
            // Data alignment factor is -8, so factored = offset / -8.
            let factored = *offset / -8;
            if factored >= 0 && *offset % 8 == 0 {
                if *reg <= 0x3f {
                    out.push(0x80 | (*reg as u8));
                } else {
                    out.push(DW_CFA_OFFSET_EXTENDED);
                    write_uleb128(out, u64::from(*reg));
                }
                write_uleb128(out, factored as u64);
            } else {
                out.push(DW_CFA_OFFSET_EXTENDED_SF);
                write_uleb128(out, u64::from(*reg));
                write_sleb128(out, factored);
            }
        }
        CfiOp::Restore(reg) => {
            if *reg <= 0x3f {
                out.push(0xc0 | (*reg as u8));
            } else {
                out.push(DW_CFA_RESTORE_EXTENDED);
                write_uleb128(out, u64::from(*reg));
            }
        }
        CfiOp::RememberState => out.push(DW_CFA_REMEMBER_STATE),
        CfiOp::RestoreState => out.push(DW_CFA_RESTORE_STATE),
        CfiOp::SameValue(reg) => {
            out.push(DW_CFA_SAME_VALUE);
            write_uleb128(out, u64::from(*reg));
        }
        CfiOp::Undefined(reg) => {
            out.push(DW_CFA_UNDEFINED);
            write_uleb128(out, u64::from(*reg));
        }
        CfiOp::Register { reg, target_reg } => {
            out.push(DW_CFA_REGISTER);
            write_uleb128(out, u64::from(*reg));
            write_uleb128(out, u64::from(*target_reg));
        }
        CfiOp::NegateRaState => out.push(DW_CFA_AARCH64_NEGATE_RA_STATE),
        CfiOp::SignalFrame => {}
        CfiOp::DefCfaExpression(expr) => {
            out.push(DW_CFA_DEF_CFA_EXPRESSION);
            write_uleb128(out, expr.len() as u64);
            out.extend_from_slice(expr);
        }
        CfiOp::Expression { reg, expr } => {
            out.push(DW_CFA_EXPRESSION);
            write_uleb128(out, u64::from(*reg));
            write_uleb128(out, expr.len() as u64);
            out.extend_from_slice(expr);
        }
        CfiOp::ValExpression { reg, expr } => {
            out.push(DW_CFA_VAL_EXPRESSION);
            write_uleb128(out, u64::from(*reg));
            write_uleb128(out, expr.len() as u64);
            out.extend_from_slice(expr);
        }
        CfiOp::Escape(raw) => out.extend_from_slice(raw),
    }
}

/// Appends `value` as a legal fixed-width ULEB128 of exact byte length `width`,
/// setting bit 7 on preceding bytes and emitting trailing `0x00` continuation byte(s)
/// when `width` exceeds the minimal ULEB128 encoding length.
fn write_uleb128_padded(out: &mut Vec<u8>, mut value: u64, width: usize) {
    debug_assert!(width >= 1);
    for i in 0..width {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        if i + 1 < width {
            byte |= 0x80;
        }
        out.push(byte);
    }
    debug_assert_eq!(value, 0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ItaniumAction, ItaniumCallSite};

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

    /// Construct an `ItaniumLsda` with `type_table.len() == 1` whose `body_before_types`
    /// equals `target_body` (for any `target_body >= 2`).
    fn lsda_with_exact_body_before_types(target_body: usize) -> ItaniumLsda {
        // With empty call_site_table:
        //   1 byte (DW_EH_PE_ULEB128) + 1 byte (call_site_table_len = 0) = 2 bytes.
        // Each ItaniumAction { type_filter: 0, next_disp: 0 } encodes as 2 bytes (0x00, 0x00).
        // If (target_body - 2) is odd, use one 3-byte action (type_filter: 64 -> 2-byte SLEB128,
        // next_disp: 0 -> 1-byte SLEB128 = 3 bytes) and the rest 2-byte actions!
        assert!(target_body >= 2);
        let action_bytes = target_body - 2;
        let mut actions = Vec::new();
        let rem = if action_bytes % 2 == 1 {
            assert!(action_bytes >= 3);
            actions.push(ItaniumAction {
                type_filter: 64,
                next_disp: 0,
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
            type_table: vec![Some(ObjSymbolId(1))],
            filter_table: Vec::new(),
        }
    }

    #[test]
    fn lsda_uleb128_never_oscillates_at_2_pow_7k_boundaries() {
        let mut cases: Vec<usize> = (120..=135).collect();
        cases.extend(16370..=16390);
        assert!(cases.contains(&16377));

        for target_body in cases {
            let lsda = lsda_with_exact_body_before_types(target_body);
            for format in [ObjectFormat::Elf, ObjectFormat::MachO] {
                let built = build_itanium_lsda(&lsda, format);
                assert_eq!(built.bytes[0], DW_EH_PE_OMIT);
                let (ttype_offset, uleb_len) = decode_uleb128(&built.bytes[2..]);
                let after_ttype_off = 2 + uleb_len;
                let ttype_base = after_ttype_off + (ttype_offset as usize);
                // TTypeBase must point to exact end of the type table, and type table must be 4-byte aligned.
                assert_eq!(
                    ttype_base,
                    built.bytes.len(),
                    "TTypeBase mismatch for body_before_types={target_body}"
                );
                assert_eq!(built.relocs.len(), 1);
                let reloc_off = built.relocs[0].offset as usize;
                assert_eq!(reloc_off % 4, 0);
                assert_eq!(reloc_off + 4, ttype_base);
                // Specifically verify the oscillating boundary case 16377 uses 3-byte padded ULEB128 for 16383.
                if target_body == 16377 {
                    assert_eq!(uleb_len, 3);
                    assert_eq!(ttype_offset, 16383);
                    assert_eq!(&built.bytes[2..5], &[0xff, 0xff, 0x00]);
                }
            }
        }
    }

    #[test]
    fn lsda_filter_table_sets_ttype_base_before_filter_bytes() {
        let lsda = ItaniumLsda {
            call_sites: vec![ItaniumCallSite {
                start: 0,
                length: 4,
                landing_pad: 4,
                action: 1,
            }],
            actions: vec![ItaniumAction {
                type_filter: -1,
                next_disp: 0,
            }],
            type_table: Vec::new(),
            filter_table: vec![0x00],
        };
        for format in [ObjectFormat::Elf, ObjectFormat::MachO] {
            let built = build_itanium_lsda(&lsda, format);
            assert_ne!(built.bytes[1], DW_EH_PE_OMIT, "TType encoding must be present for filter_table");
            let (ttype_offset, uleb_len) = decode_uleb128(&built.bytes[2..]);
            let ttype_base = 2 + uleb_len + (ttype_offset as usize);
            assert_eq!(ttype_base % 4, 0, "TTypeBase must be 4-byte aligned");
            assert_eq!(ttype_base + lsda.filter_table.len(), built.bytes.len());
            assert_eq!(&built.bytes[ttype_base..], &[0x00]);
            assert!(built.relocs.is_empty());
        }
    }

    #[test]
    fn encode_cfi_op_supports_dwarf_expressions_and_escape() {
        let mut out = Vec::new();
        // DW_OP_breg31 16, DW_OP_bregx 46 0, DW_OP_lit8, DW_OP_mul, DW_OP_plus (SVE VG-based CFA)
        let cfa_expr = vec![0x8f, 0x10, 0x92, 0x2e, 0x00, 0x38, 0x1e, 0x22];
        encode_cfi_op(&mut out, &CfiOp::DefCfaExpression(cfa_expr.clone()));
        assert_eq!(out[0], DW_CFA_DEF_CFA_EXPRESSION);
        assert_eq!(out[1], cfa_expr.len() as u8);
        assert_eq!(&out[2..], cfa_expr.as_slice());

        out.clear();
        let reg_expr = vec![0x92, 0x2e, 0x00];
        encode_cfi_op(
            &mut out,
            &CfiOp::Expression {
                reg: 96,
                expr: reg_expr.clone(),
            },
        );
        assert_eq!(out[0], DW_CFA_EXPRESSION);
        assert_eq!(out[1], 96);
        assert_eq!(out[2], reg_expr.len() as u8);
        assert_eq!(&out[3..], reg_expr.as_slice());

        out.clear();
        encode_cfi_op(
            &mut out,
            &CfiOp::ValExpression {
                reg: 128,
                expr: vec![0x31],
            },
        );
        assert_eq!(out, vec![DW_CFA_VAL_EXPRESSION, 0x80, 0x01, 0x01, 0x31]);

        out.clear();
        encode_cfi_op(&mut out, &CfiOp::Escape(vec![0xaa, 0xbb]));
        assert_eq!(out, vec![0xaa, 0xbb]);
    }
}

#[cfg(test)]
mod signal_frame_tests {
    use super::*;

    #[test]
    fn signal_frames_get_their_own_cie() {
        let plain = [CfiOp::DefCfaOffset(16)];
        let signal = [CfiOp::SignalFrame, CfiOp::DefCfaOffset(16)];
        let fde = |symbol, cfi_ops| FdeInput {
            func_symbol: ObjSymbolId(symbol),
            func_len: 16,
            cfi_ops,
            personality: None,
            lsda_index: None,
        };
        let built = build_eh_frame(
            Arch::X86_64,
            ObjectFormat::Elf,
            &[fde(1, &plain), fde(2, &signal), fde(3, &signal)],
        );
        let count = |augmentation: &[u8]| {
            built.bytes.windows(augmentation.len()).filter(|found| *found == augmentation).count()
        };

        assert_eq!(count(b"zR\0"), 1);
        assert_eq!(count(b"zRS\0"), 1);
        assert_eq!(built.fde_offsets.len(), 3);
    }
}
