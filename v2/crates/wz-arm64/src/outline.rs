//! Post-emission tail code outlining for `-Os` / `-Oz` (`05-wz-regalloc-and-arm64.md` §8.3).
//!
//! Discovers repeated trailing instruction sequences (`>= 3` 4-byte AArch64 instructions)
//! ending in either:
//! - an epilogue (`...; ret`) -> outlined into `__wz_epil_N`, or
//! - a noreturn tail (`...; bl sym; brk #imm`) -> outlined into `__wz_out_N`.
//!
//! Each qualifying tail with strictly positive net module byte savings
//! (`count * (seq_bytes - 4) > seq_bytes`) is emitted as a local private
//! [`OutlinedFunction`] with valid frameless unwind metadata, and every matching
//! function replaces its tail with a single 4-byte `b __wz_{epil,out}_N`
//! (`RelocKind::Arm64Branch26` / `RelocKind::CoffArm64Branch26`).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use wz_obj::{
    CfiOp, ItaniumLsda, ObjSymbolId, RelocKind, Relocation, UNWIND_ARM64_MODE_FRAME,
    UNWIND_ARM64_MODE_FRAMELESS, UnwindRecord, WinArm64UnwindData,
};
use wz_target::ObjectFormat;

use crate::enc::{A64Inst, Gpr, PairMode, PairOp, Size, SymRef, encode};
use crate::{CompiledFunction, OutlinedFunction};

/// Minimum tail length in 4-byte AArch64 instructions.
const MIN_TAIL_INSTS: usize = 3;

const RET_WORD: u32 = 0xD65F_03C0;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct RelocKey {
    rel_offset: u32,
    symbol: u32,
    kind_tag: u8,
    addend: i64,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct TailKey {
    is_epilogue: bool,
    framed_bl: bool,
    words: Vec<u32>,
    relocs: Vec<RelocKey>,
}

#[inline]
fn candidate_net_saved(
    framed_bl: bool,
    words_len: usize,
    sites: &[(usize, usize, usize, bool)],
) -> usize {
    if sites.len() < 2 {
        return 0;
    }
    let mut gross_saved = 0usize;
    for &(_fi, cut, end, emit_brk) in sites {
        let orig_bytes = (end - cut) * 4;
        let repl_bytes = if framed_bl && emit_brk { 8 } else { 4 };
        if orig_bytes > repl_bytes {
            gross_saved += orig_bytes - repl_bytes;
        }
    }
    let stub_overhead_bytes = if framed_bl { 8usize } else { 0usize };
    let stub_cost = words_len * 4 + stub_overhead_bytes;
    gross_saved.saturating_sub(stub_cost)
}

/// Minimum tail length for framed `bl __wz_out_N; brk #1` stubs (`min_sites = 4`
/// for 3-inst tails; the exact `gross_saved > stub_cost` check still prevents
/// break-even or code-growing outlines).
const MIN_FRAMED_BL_TAIL_INSTS: usize = 3;

/// Maximum instruction length scanned backward for each trailing tail site (keeps
/// discovery strictly `O(n)` while capturing all profitable epilogues and panic tails).
const MAX_TRAILING_TAIL_INSTS: usize = 32;

/// Maximum instruction length scanned backward for each interior `...; bl <sym>; brk/udf`
/// panic site (keeps discovery strictly `O(n)`).
const MAX_INTERIOR_PANIC_INSTS: usize = 12;

fn is_reserved_frame_gpr(r: u32) -> bool {
    matches!(r, 16 | 17 | 29 | 30)
}

/// Fail-closed check rejecting any AArch64 instruction that reads or writes `SP`,
/// `FP` (`x29`), `LR` (`x30`), or veneer/scratch registers (`x16`, `x17`) — any of
/// which would be corrupted by a framed `bl __wz_out_N` stub's prologue.
fn touches_reserved_frame_reg(w: u32) -> bool {
    if w == 0xD503_201F || is_noreturn_trap(w) {
        return false; // NOP, BRK, UDF
    }
    let rd = w & 0x1F;
    let rn = (w >> 5) & 0x1F;
    let ra = (w >> 10) & 0x1F;
    let rm = (w >> 16) & 0x1F;
    // 1. Loads and stores (op0 = x1x0): Rn[9:5] is always a GPR base (`SP` when 31).
    if (w & 0x0A00_0000) == 0x0800_0000 {
        if rn == 31 || is_reserved_frame_gpr(rn) {
            return true;
        }
        let is_vec = (w & 0x0400_0000) != 0;
        if !is_vec {
            if is_reserved_frame_gpr(rd) {
                return true;
            }
            // Load/Store pair (`Rt2` in [14:10]).
            if (w & 0x3A00_0000) == 0x2800_0000 && is_reserved_frame_gpr(ra) {
                return true;
            }
            // Load/Store exclusive & CASP (`(w & 0x3B00_0000) == 0x0800_0000`, where CASP pairs
            // `(rs, rs+1)` / `(rt, rt+1)` can implicitly touch x29): fail closed.
            if (w & 0x3B00_0000) == 0x0800_0000 {
                return true;
            }
            // LSE atomic (`Rs` in [20:16], `Rt2` in [14:10]) or
            // LoadStorePairOrdered / AtomicPair128 (`Rt2` in [20:16]).
            if (w & 0x3B20_0C00) == 0x3820_0000 {
                return is_reserved_frame_gpr(rm) || is_reserved_frame_gpr(ra);
            }
            if (w & 0x3B00_0000) == 0x1900_0000 && is_reserved_frame_gpr(rm) {
                return true;
            }
        } else if (w & 0x3F80_0000) == 0x0C80_0000 || (w & 0x3F80_0000) == 0x0D80_0000 {
            // SIMD AdvSIMD load/store multiple/single post-index by register Rm.
            if rm != 31 && is_reserved_frame_gpr(rm) {
                return true;
            }
        }
        // Register-offset load/store (both GPR and FP/SIMD use GPR `Rm`).
        if (w & 0x3B20_0C00) == 0x3820_0800 && is_reserved_frame_gpr(rm) {
            return true;
        }
        return false;
    }
    // 2. Data Processing — Immediate (op0 = 100x).
    if (w & 0x1C00_0000) == 0x1000_0000 {
        // Add/Sub (immediate): Rn=31 is SP; Rd=31 is SP unless S=1.
        if (w & 0x1F80_0000) == 0x1100_0000 {
            return rn == 31
                || (rd == 31 && (w & 0x2000_0000) == 0)
                || is_reserved_frame_gpr(rd)
                || is_reserved_frame_gpr(rn);
        }
        // Logical (immediate): Rd=31 is SP unless opc=11 (ANDS).
        if (w & 0x1F80_0000) == 0x1200_0000 {
            return (rd == 31 && (w & 0x6000_0000) != 0x6000_0000)
                || is_reserved_frame_gpr(rd)
                || is_reserved_frame_gpr(rn);
        }
        // Move wide immediate (MOVN/MOVZ/MOVK): only Rd is a register.
        if (w & 0x1F80_0000) == 0x1280_0000 {
            return is_reserved_frame_gpr(rd);
        }
        // Bitfield (SBFM/BFM/UBFM).
        if (w & 0x1F80_0000) == 0x1300_0000 {
            return is_reserved_frame_gpr(rd) || is_reserved_frame_gpr(rn);
        }
        // Extract (EXTR).
        if (w & 0x1F80_0000) == 0x1380_0000 {
            return is_reserved_frame_gpr(rd)
                || is_reserved_frame_gpr(rn)
                || is_reserved_frame_gpr(rm);
        }
        return true;
    }
    // 3. Data Processing — Register (op0 = x101).
    if (w & 0x0E00_0000) == 0x0A00_0000 {
        // Add/Sub (extended register): Rn=31 is SP; Rd=31 is SP unless S=1.
        if (w & 0x1F20_0000) == 0x0B20_0000 {
            return rn == 31
                || (rd == 31 && (w & 0x2000_0000) == 0)
                || is_reserved_frame_gpr(rd)
                || is_reserved_frame_gpr(rn)
                || is_reserved_frame_gpr(rm);
        }
        // Data processing 3-source (MADD/MSUB/SMADDL/UMADDL/...): Rd, Rn, Rm, Ra.
        if (w & 0x1F00_0000) == 0x1B00_0000 {
            return is_reserved_frame_gpr(rd)
                || is_reserved_frame_gpr(rn)
                || is_reserved_frame_gpr(rm)
                || is_reserved_frame_gpr(ra);
        }
        // Data processing 1-source (RBIT/REV/CLZ/CLS): Rd, Rn.
        if (w & 0x5FE0_0000) == 0x5AC0_0000 {
            return is_reserved_frame_gpr(rd) || is_reserved_frame_gpr(rn);
        }
        // Conditional compare immediate (CCMP/CCMN imm): Rn only.
        if (w & 0x1FE0_0800) == 0x1A40_0800 {
            return is_reserved_frame_gpr(rn);
        }
        // Logical shifted, Add/Sub shifted, Add/Sub carry, CondComp reg, CondSelect, DP 2-source.
        return is_reserved_frame_gpr(rd)
            || is_reserved_frame_gpr(rn)
            || is_reserved_frame_gpr(rm);
    }
    // 4. Data Processing — Scalar FP & Advanced SIMD (op0 = x111).
    if (w & 0x0E00_0000) == 0x0E00_0000 {
        // FP <-> integer conversion / FMOV GPR <-> FP (`Rd` or `Rn` is GPR).
        if (w & 0x5F20_0000) == 0x1E20_0000 {
            return is_reserved_frame_gpr(rd) || is_reserved_frame_gpr(rn);
        }
        // AdvSIMD copy (`DUP general` / `INS general` / `UMOV` / `SMOV`: `Rd` or `Rn` is GPR).
        if (w & 0xBF20_8400) == 0x0E00_0400 {
            return is_reserved_frame_gpr(rd) || is_reserved_frame_gpr(rn);
        }
        return false;
    }
    // Fail closed on any system/branch/unrecognized instruction.
    true
}

fn framed_stub_unwind(format: ObjectFormat) -> UnwindRecord {
    match format {
        ObjectFormat::MachO => UnwindRecord::MachoCompact {
            encoding: UNWIND_ARM64_MODE_FRAME,
            fallback_cfi: None,
            lsda: None,
            personality: None,
        },
        ObjectFormat::Elf => UnwindRecord::DwarfCfi {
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
                CfiOp::AdvanceLoc(4),
                CfiOp::DefCfaRegister(29),
            ],
            lsda: None,
            personality: None,
        },
        ObjectFormat::Coff => unreachable!("framed_bl stubs are only emitted on Mach-O/ELF"),
    }
}

fn reloc_kind_tag(k: RelocKind) -> Option<u8> {
    match k {
        RelocKind::Arm64Call26 => Some(1),
        RelocKind::CoffArm64Branch26 => Some(2),
        RelocKind::Arm64Page21 => Some(3),
        RelocKind::Arm64PageOff12 => Some(4),
        RelocKind::Arm64PageOff12LdSt1 => Some(5),
        RelocKind::Arm64PageOff12LdSt2 => Some(6),
        RelocKind::Arm64PageOff12LdSt4 => Some(7),
        RelocKind::Arm64PageOff12LdSt8 => Some(8),
        RelocKind::Arm64PageOff12LdSt16 => Some(9),
        _ => None,
    }
}

fn reloc_kind_from_tag(tag: u8) -> RelocKind {
    match tag {
        2 => RelocKind::CoffArm64Branch26,
        3 => RelocKind::Arm64Page21,
        4 => RelocKind::Arm64PageOff12,
        5 => RelocKind::Arm64PageOff12LdSt1,
        6 => RelocKind::Arm64PageOff12LdSt2,
        7 => RelocKind::Arm64PageOff12LdSt4,
        8 => RelocKind::Arm64PageOff12LdSt8,
        9 => RelocKind::Arm64PageOff12LdSt16,
        _ => RelocKind::Arm64Call26,
    }
}

fn is_pageoff_reloc_kind(k: RelocKind) -> bool {
    matches!(
        k,
        RelocKind::Arm64PageOff12
            | RelocKind::Arm64PageOff12LdSt1
            | RelocKind::Arm64PageOff12LdSt2
            | RelocKind::Arm64PageOff12LdSt4
            | RelocKind::Arm64PageOff12LdSt8
            | RelocKind::Arm64PageOff12LdSt16
    )
}

fn is_relocated_adrp(w: u32, rel: Option<&Relocation>) -> bool {
    (w & 0x9F00_0000) == 0x9000_0000
        && (w & 0x1F) != 31
        && rel.is_some_and(|r| r.kind == RelocKind::Arm64Page21)
}

fn is_relocated_pageoff(w: u32, rel: Option<&Relocation>) -> bool {
    let Some(r) = rel else {
        return false;
    };
    let rn = (w >> 5) & 0x1F;
    let rd = w & 0x1F;
    match r.kind {
        RelocKind::Arm64PageOff12 => (w & 0xFFC0_0000) == 0x9100_0000 && rn != 31 && rd != 31,
        RelocKind::Arm64PageOff12LdSt1
        | RelocKind::Arm64PageOff12LdSt2
        | RelocKind::Arm64PageOff12LdSt4
        | RelocKind::Arm64PageOff12LdSt8
        | RelocKind::Arm64PageOff12LdSt16 => (w & 0x3B00_0000) == 0x3900_0000 && rn != 31,
        _ => false,
    }
}

/// Returns a conservative bitmask of GPRs (`0..31`) that `w` may overwrite,
/// or `u32::MAX` (fail-closed) for unrecognized/branch/call instructions.
fn written_gpr_mask(w: u32) -> u32 {
    if w == 0xD503_201F || is_noreturn_trap(w) {
        return 0; // NOP, BRK, UDF
    }
    let rd = w & 0x1F;
    let rn = (w >> 5) & 0x1F;
    let rt2 = (w >> 10) & 0x1F;
    let bit = |r: u32| if r < 31 { 1u32 << r } else { 0 };
    // Data Processing — Immediate (op0 = 100x): writes only Rd.
    if (w & 0x1C00_0000) == 0x1000_0000 {
        return bit(rd);
    }
    // Data Processing — Register (op0 = x101): writes only Rd.
    if (w & 0x0E00_0000) == 0x0A00_0000 {
        return bit(rd);
    }
    // Loads and stores (op0 = x1x0).
    if (w & 0x0A00_0000) == 0x0800_0000 {
        // Unsigned-offset load/store.
        if (w & 0x3B00_0000) == 0x3900_0000 {
            let is_vec = (w & 0x0400_0000) != 0;
            let is_store = (w & 0x00C0_0000) == 0;
            return if is_vec || is_store { 0 } else { bit(rd) };
        }
        // Unscaled / pre-index / post-index / unprivileged / reg-offset single load/store,
        // LSE AtomicRmw (`bit 21 == 1, [11:10] == 00`), and PAC LDRAA/LDRAB (`bit 21 == 1, [11:10] == 01`).
        if (w & 0x3B00_0000) == 0x3800_0000 {
            let is_vec = (w & 0x0400_0000) != 0;
            if (w & 0x0020_0000) != 0 && (w & 0x0000_0C00) != 0x0000_0800 {
                // bit 21 == 1 and [11:10] != 10: LSE AtomicRmw ([11:10]==00 writes Rt) or PAC/unallocated.
                return if !is_vec && (w & 0x0000_0C00) == 0 {
                    bit(rd)
                } else {
                    u32::MAX
                };
            }
            let is_store = (w & 0x00C0_0000) == 0;
            let mut m = if is_vec || is_store { 0 } else { bit(rd) };
            if (w & 0x0020_0400) == 0x0000_0400 {
                m |= bit(rn);
            }
            return m;
        }
        // Load/Store pair (offset, pre-index, post-index, non-temporal).
        if (w & 0x3A00_0000) == 0x2800_0000 {
            let is_vec = (w & 0x0400_0000) != 0;
            let is_load = (w & 0x0040_0000) != 0;
            let mut m = if !is_vec && is_load {
                bit(rd) | bit(rt2)
            } else {
                0
            };
            let mode_bits = (w >> 23) & 0x7;
            if mode_bits == 0b001 || mode_bits == 0b011 {
                m |= bit(rn);
            }
            return m;
        }
        return u32::MAX;
    }
    // Scalar FP & SIMD (op0 = x111): only FP->int / FMOV GPR<-FP and AdvSIMD UMOV/SMOV write GPR Rd.
    if (w & 0x0E00_0000) == 0x0E00_0000 {
        if (w & 0x5F20_0000) == 0x1E20_0000 || (w & 0xBF20_8400) == 0x0E00_0400 {
            return bit(rd);
        }
        return 0;
    }
    u32::MAX
}

fn branch26_kind(format: ObjectFormat) -> RelocKind {
    match format {
        ObjectFormat::Coff => RelocKind::CoffArm64Branch26,
        ObjectFormat::MachO | ObjectFormat::Elf => RelocKind::Arm64Branch26,
    }
}

/// Per-function emission metadata used to enforce outlining safety invariants.
#[derive(Clone, Debug, Default)]
pub struct OutlineFuncMeta {
    pub code_end: u32,
    pub prolog_end: u32,
    pub has_jump_table: bool,
    pub has_shrink_wrap: bool,
    pub has_literal_pool: bool,
    pub has_out_args: bool,
    pub(crate) is_cold: bool,
    /// Byte ranges `[start, end)` of in-function non-code data (jump tables, literal pools,
    /// raw data blobs, `Abs64` slots). Candidate cuts overlapping any range are rejected.
    pub non_code_ranges: Vec<(u32, u32)>,
    /// Resolved byte offsets of intra-function PC-relative label anchors (jump-table targets
    /// and `adr` targets). Candidate cuts strictly before any target are rejected.
    pub pc_rel_targets: Vec<u32>,
}

fn is_brk(w: u32) -> bool {
    (w & 0xFFE0_001F) == 0xD420_0000
}

fn is_udf(w: u32) -> bool {
    (w & 0xFFFF_0000) == 0x0000_0000
}

fn is_noreturn_trap(w: u32) -> bool {
    is_brk(w) || is_udf(w)
}

fn is_ret(w: u32) -> bool {
    (w & 0xFFFF_FC1F) == 0xD65F_0000
}

fn is_bl(w: u32) -> bool {
    (w & 0xFC00_0000) == 0x9400_0000
}

fn is_pc_rel_or_branch(w: u32) -> bool {
    // adr / adrp
    if (w & 0x1F00_0000) == 0x1000_0000 {
        return true;
    }
    // ldr (literal), int & SIMD/FP
    if (w & 0x3B00_0000) == 0x1800_0000 {
        return true;
    }
    // b / bl
    if (w & 0x7C00_0000) == 0x1400_0000 {
        return true;
    }
    // br / blr (0xD61F_0000 / 0xD63F_0000, differ only in bit 21 and Rn[9:5])
    if (w & 0xFFDF_FC1F) == 0xD61F_0000 {
        return true;
    }
    // b.cond
    if (w & 0xFF00_0010) == 0x5400_0000 {
        return true;
    }
    // cbz / cbnz / tbz / tbnz
    if (w & 0x7C00_0000) == 0x3400_0000 {
        return true;
    }
    false
}

/// Decodes the word-index target of an intra-function PC-relative branch at word `idx`.
fn decode_internal_branch_target(w: u32, idx: usize) -> Option<isize> {
    let sign_ext = |val: u32, bits: u32| -> isize {
        let shift = 32 - bits;
        (((val << shift) as i32) >> shift) as isize
    };
    if (w & 0x7C00_0000) == 0x1400_0000 {
        // b / bl (imm26)
        Some(idx as isize + sign_ext(w & 0x03FF_FFFF, 26))
    } else if (w & 0xFF00_0010) == 0x5400_0000 || (w & 0x7E00_0000) == 0x3400_0000 {
        // b.cond / cbz / cbnz (imm19)
        Some(idx as isize + sign_ext((w >> 5) & 0x7_FFFF, 19))
    } else if (w & 0x7E00_0000) == 0x3600_0000 {
        // tbz / tbnz (imm14)
        Some(idx as isize + sign_ext((w >> 5) & 0x3FFF, 14))
    } else {
        None
    }
}

fn decode_unrelocated_pc_rel_target_end(w: u32, idx: usize, n: usize) -> Option<usize> {
    let sign_ext = |val: u32, bits: u32| -> isize {
        let shift = 32 - bits;
        (((val << shift) as i32) >> shift) as isize
    };
    if (w & 0x9F00_0000) == 0x1000_0000 {
        // `adr` (21-bit signed byte offset).
        let immhi = (w >> 5) & 0x7_FFFF;
        let immlo = (w >> 29) & 3;
        let off_bytes = sign_ext((immhi << 2) | immlo, 21);
        let tgt_byte = (idx as isize) * 4 + off_bytes;
        if tgt_byte < 0 || tgt_byte >= (n as isize) * 4 {
            return None;
        }
        return Some(((tgt_byte as usize) / 4 + 1).min(n));
    }
    if (w & 0x3B00_0000) == 0x1800_0000 {
        // `ldr (literal)` int/FP/SIMD (19-bit signed word offset; up to 16B `ldr q`).
        let off_words = sign_ext((w >> 5) & 0x7_FFFF, 19);
        let tgt_word = idx as isize + off_words;
        if tgt_word < 0 || tgt_word >= n as isize {
            return None;
        }
        let is_vec = (w & 0x0400_0000) != 0;
        let opc = (w >> 30) & 3;
        let span_words = if is_vec {
            match opc {
                0 => 1,
                1 => 2,
                2 => 4,
                _ => return None,
            }
        } else {
            match opc {
                0 | 2 => 1,
                1 => 2,
                _ => return None,
            }
        };
        let end_w = (tgt_word as usize).checked_add(span_words)?;
        if end_w > n {
            return None;
        }
        return Some(end_w);
    }
    // Unrelocated `adrp` (or anything else): fail closed.
    None
}

fn is_unrelocated_pc_rel_data_ref(w: u32) -> bool {
    // `adr` / `adrp` or `ldr (literal)` (int & FP/SIMD).
    (w & 0x1F00_0000) == 0x1000_0000 || (w & 0x3B00_0000) == 0x1800_0000
}

fn is_shift_safe_reloc_kind(k: RelocKind) -> bool {
    matches!(
        k,
        RelocKind::Arm64Call26
            | RelocKind::Arm64Branch26
            | RelocKind::Arm64Page21
            | RelocKind::Arm64PageOff12
            | RelocKind::Arm64PageOff12LdSt1
            | RelocKind::Arm64PageOff12LdSt2
            | RelocKind::Arm64PageOff12LdSt4
            | RelocKind::Arm64PageOff12LdSt8
            | RelocKind::Arm64PageOff12LdSt16
            | RelocKind::Arm64GotLoadPage21
            | RelocKind::Arm64GotLoadPageOff12
            | RelocKind::Arm64TlvpLoadPage21
            | RelocKind::Arm64TlvpLoadPageOff12
            | RelocKind::Arm64TlsIePage21
            | RelocKind::Arm64TlsIePageOff12
            | RelocKind::Arm64TlsLeHi12
            | RelocKind::Arm64TlsLeLo12
    )
}

fn reencode_internal_branch(
    w: u32,
    old_src: usize,
    new_src: usize,
    word_remap: &[usize],
) -> Option<u32> {
    let old_tgt = decode_internal_branch_target(w, old_src)?;
    if old_tgt < 0 || (old_tgt as usize) >= word_remap.len() {
        return None;
    }
    let new_disp = word_remap[old_tgt as usize] as isize - new_src as isize;
    if (w & 0x7C00_0000) == 0x1400_0000 {
        if !(-(1isize << 25)..(1isize << 25)).contains(&new_disp) {
            return None;
        }
        Some((w & 0xFC00_0000) | ((new_disp as u32) & 0x03FF_FFFF))
    } else if (w & 0xFF00_0010) == 0x5400_0000 || (w & 0x7E00_0000) == 0x3400_0000 {
        if !(-(1isize << 18)..(1isize << 18)).contains(&new_disp) {
            return None;
        }
        Some((w & !(0x7_FFFF << 5)) | (((new_disp as u32) & 0x7_FFFF) << 5))
    } else if (w & 0x7E00_0000) == 0x3600_0000 {
        if !(-(1isize << 13)..(1isize << 13)).contains(&new_disp) {
            return None;
        }
        Some((w & !(0x3FFF << 5)) | (((new_disp as u32) & 0x3FFF) << 5))
    } else {
        Some(w)
    }
}

fn lsda_is_sorted_nonoverlapping(lsda: &ItaniumLsda, code_end: u32) -> bool {
    let mut prev_end = 0u32;
    for cs in &lsda.call_sites {
        if cs.start % 4 != 0 || cs.length % 4 != 0 || cs.landing_pad % 4 != 0 {
            return false;
        }
        let Some(end) = cs.start.checked_add(cs.length) else {
            return false;
        };
        if end > code_end || cs.landing_pad > code_end || cs.start < prev_end {
            return false;
        }
        prev_end = end;
    }
    true
}

fn lsda_site_covers(
    lsda: &ItaniumLsda,
    sorted_lps: &[u32],
    cut_byte: u32,
    end_byte: u32,
) -> bool {
    let idx = lsda.call_sites.partition_point(|cs| cs.start <= cut_byte);
    if idx == 0 {
        return false;
    }
    let cs = &lsda.call_sites[idx - 1];
    let Some(cs_end) = cs.start.checked_add(cs.length) else {
        return false;
    };
    if cs_end < end_byte {
        return false;
    }
    // Reject if any landing pad entry point lies inside `[cut_byte, end_byte)`.
    let lp_pos = sorted_lps.partition_point(|&lp| lp < cut_byte);
    !sorted_lps.get(lp_pos).is_some_and(|&lp| lp < end_byte)
}

fn page_pairs_valid(words: &[u32], relocs: &[Relocation], reloc_by_word: &[Option<usize>], cut: usize, end: usize) -> bool {
    let mut page_reg: [Option<(u32, i64)>; 31] = [None; 31];
    for (idx, &w) in words[cut..end].iter().enumerate() {
        let abs_idx = cut + idx;
        if let Some(ri) = reloc_by_word[abs_idx]
            && ri != usize::MAX
        {
            let r = &relocs[ri];
            if r.kind == RelocKind::Arm64Page21 {
                let rd = (w & 0x1F) as usize;
                if rd < 31 {
                    page_reg[rd] = Some((r.symbol.0, r.addend));
                } else {
                    return false;
                }
                continue;
            } else if is_pageoff_reloc_kind(r.kind) {
                let rn = ((w >> 5) & 0x1F) as usize;
                if rn >= 31 || page_reg[rn] != Some((r.symbol.0, r.addend)) {
                    return false;
                }
            }
        }
        let mask = written_gpr_mask(w);
        if mask == u32::MAX {
            page_reg = [None; 31];
        } else {
            let mut m = mask;
            while m != 0 {
                let r = m.trailing_zeros() as usize;
                if r < 31 {
                    page_reg[r] = None;
                }
                m &= m - 1;
            }
        }
    }
    true
}

fn filter_non_overlapping_sites(sites: &mut [(usize, usize, usize, bool)]) -> usize {
    sites.sort_unstable();
    let mut kept = 0usize;
    let mut prev_fi = usize::MAX;
    let mut prev_end = 0usize;
    for idx in 0..sites.len() {
        let (fi, cut, end, emit_brk) = sites[idx];
        if fi == prev_fi && cut < prev_end {
            continue;
        }
        sites[kept] = (fi, cut, end, emit_brk);
        kept += 1;
        prev_fi = fi;
        prev_end = end;
    }
    kept
}

/// Returns the minimum byte offset at which a function with unwind metadata may be cut,
/// or `None` if its EH tables cannot be safely truncated.
///
/// For Itanium LSDA (`DwarfCfi` / `MachoCompact`), only allows cutting inside a clean trailing
/// gap entry (`landing_pad == 0 && action == 0 && start + length == code_end`) strictly after
/// every earlier call-site range and every landing pad entry point, and ONLY when
/// `allow_itanium_lsda` is true (framed `bl __wz_out_*` cold-tail mode, never `-Os`/`-Oz`
/// frameless tail jumps whose unwinding `bl` would corrupt libunwind).
fn lsda_min_cut_bytes(u: &UnwindRecord, code_end: u32, allow_itanium_lsda: bool) -> Option<usize> {
    match u {
        UnwindRecord::DwarfCfi { lsda: None, .. }
        | UnwindRecord::MachoCompact { lsda: None, .. }
        | UnwindRecord::WinArm64Unwind {
            seh_func_info: None,
            ..
        }
        | UnwindRecord::Win64Unwind {
            seh_func_info: None,
            ..
        } => Some(0),
        UnwindRecord::WinArm64Unwind {
            seh_func_info: Some(_),
            ..
        }
        | UnwindRecord::Win64Unwind {
            seh_func_info: Some(_),
            ..
        } => None,
        UnwindRecord::DwarfCfi {
            lsda: Some(lsda), ..
        }
        | UnwindRecord::MachoCompact {
            lsda: Some(lsda), ..
        } => {
            if !allow_itanium_lsda {
                return None;
            }
            let last = lsda.call_sites.last()?;
            if last.landing_pad != 0
                || last.action != 0
                || last.start.checked_add(last.length) != Some(code_end)
            {
                return None;
            }
            if lsda
                .call_sites
                .iter()
                .any(|cs| cs.landing_pad != 0 && cs.landing_pad >= last.start)
            {
                return None;
            }
            if lsda.call_sites[..lsda.call_sites.len() - 1]
                .iter()
                .any(|cs| cs.start.checked_add(cs.length).is_none_or(|e| e > last.start))
            {
                return None;
            }
            Some(last.start as usize)
        }
    }
}

fn cfi_ops_max_pc(ops: &[CfiOp]) -> u32 {
    let mut pc = 0u32;
    for op in ops {
        if let CfiOp::AdvanceLoc(delta) = *op {
            pc = pc.saturating_add(delta);
        }
    }
    pc
}

fn unwind_cfi_max_pc(u: &UnwindRecord) -> u32 {
    match u {
        UnwindRecord::DwarfCfi { cfi_ops, .. } => cfi_ops_max_pc(cfi_ops),
        UnwindRecord::MachoCompact {
            fallback_cfi: Some(ops),
            ..
        } => cfi_ops_max_pc(ops),
        _ => 0,
    }
}

fn frameless_stub_unwind(format: ObjectFormat) -> UnwindRecord {
    match format {
        ObjectFormat::MachO => UnwindRecord::MachoCompact {
            encoding: UNWIND_ARM64_MODE_FRAMELESS,
            fallback_cfi: None,
            lsda: None,
            personality: None,
        },
        ObjectFormat::Elf => UnwindRecord::DwarfCfi {
            cfi_ops: Vec::new(),
            lsda: None,
            personality: None,
        },
        ObjectFormat::Coff => UnwindRecord::WinArm64Unwind {
            packed_or_xdata: WinArm64UnwindData::Extended {
                epilog_in_header: false,
                epilog_scopes: Vec::new(),
                unwind_codes: vec![0xE4], // END
            },
            handler: None,
            seh_func_info: None,
        },
    }
}

fn words_of(bytes: &[u8]) -> Option<Vec<u32>> {
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    Some(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect(),
    )
}

/// Runs post-emission tail outlining across all compiled functions in a module.
pub fn outline_module_tails(
    functions: &mut [CompiledFunction],
    metas: &[OutlineFuncMeta],
    format: ObjectFormat,
    next_sym: &mut u32,
    patchable_min_prefix: usize,
) -> Vec<OutlinedFunction> {
    let empty = HashSet::new();
    outline_module_tails_impl(
        functions,
        metas,
        format,
        next_sym,
        patchable_min_prefix,
        false,
        &empty,
        &empty,
    )
}

/// Runs post-emission tail outlining restricted strictly to cold / noreturn
/// panic and trap tails (`...; bl sym; brk/udf`, `...; bl <noreturn_panic>`,
/// and `...; brk/udf`), plus returning epilogues (`...; ret`) strictly for
/// functions marked `is_cold`. Non-cold returning epilogues are never modified.
pub fn outline_module_cold_tails(
    functions: &mut [CompiledFunction],
    metas: &[OutlineFuncMeta],
    format: ObjectFormat,
    next_sym: &mut u32,
    patchable_min_prefix: usize,
) -> Vec<OutlinedFunction> {
    let empty = HashSet::new();
    outline_module_tails_impl(
        functions,
        metas,
        format,
        next_sym,
        patchable_min_prefix,
        true,
        &empty,
        &empty,
    )
}

#[cfg(test)]
pub(crate) fn outline_module_cold_tails_with_noreturn<S: std::hash::BuildHasher>(
    functions: &mut [CompiledFunction],
    metas: &[OutlineFuncMeta],
    format: ObjectFormat,
    next_sym: &mut u32,
    patchable_min_prefix: usize,
    noreturn_panic_syms: &HashSet<u32, S>,
) -> Vec<OutlinedFunction> {
    let empty = HashSet::new();
    outline_module_tails_impl(
        functions,
        metas,
        format,
        next_sym,
        patchable_min_prefix,
        true,
        noreturn_panic_syms,
        &empty,
    )
}

pub(crate) fn outline_module_cold_tails_with_syms<
    S1: std::hash::BuildHasher,
    S2: std::hash::BuildHasher,
>(
    functions: &mut [CompiledFunction],
    metas: &[OutlineFuncMeta],
    format: ObjectFormat,
    next_sym: &mut u32,
    patchable_min_prefix: usize,
    noreturn_panic_syms: &HashSet<u32, S1>,
    no_stack_arg_syms: &HashSet<u32, S2>,
) -> Vec<OutlinedFunction> {
    outline_module_tails_impl(
        functions,
        metas,
        format,
        next_sym,
        patchable_min_prefix,
        true,
        noreturn_panic_syms,
        no_stack_arg_syms,
    )
}

#[allow(clippy::too_many_arguments)]
fn outline_module_tails_impl<S1: std::hash::BuildHasher, S2: std::hash::BuildHasher>(
    functions: &mut [CompiledFunction],
    metas: &[OutlineFuncMeta],
    format: ObjectFormat,
    next_sym: &mut u32,
    patchable_min_prefix: usize,
    cold_tails_only: bool,
    noreturn_panic_syms: &HashSet<u32, S1>,
    no_stack_arg_syms: &HashSet<u32, S2>,
) -> Vec<OutlinedFunction> {
    let mut outlined = Vec::new();
    // Each edit: `(cut_word, end_word, sym, framed_bl, emit_brk)`.
    type OutlineEdit = (usize, usize, SymRef, bool, bool);
    let mut accepted_edits: Vec<Vec<OutlineEdit>> = vec![Vec::new(); functions.len()];
    let mut epil_counter = 0u32;
    let mut out_counter = 0u32;
    let min_keep_bytes = patchable_min_prefix.next_multiple_of(4).max(4);
    let brk_1_word = encode(&A64Inst::Brk { imm: 1 });

    // Single-pass candidate discovery over all functions: each candidate site is
    // `(fi, cut_word, end_word, emit_brk)` where `end_word == n` for trailing tails
    // and `end_word < n` for interior cold/noreturn panic sequences.
    let mut candidates: HashMap<TailKey, Vec<(usize, usize, usize, bool)>> = HashMap::new();

    for (fi, cf) in functions.iter().enumerate() {
        let meta = &metas[fi];
        // Never rewrite functions with shrink-wrapped CFI regions, non-instruction trailing data,
        // or jump tables / literal pools missing range metadata.
        if meta.code_end as usize != cf.bytes.len()
            || meta.has_shrink_wrap
            || ((meta.has_jump_table || meta.has_literal_pool) && meta.non_code_ranges.is_empty())
        {
            continue;
        }
        let Some(words) = words_of(&cf.bytes) else {
            continue;
        };
        let n = words.len();
        if n <= MIN_TAIL_INSTS {
            continue;
        }

        // Index relocations per word once in `O(n + relocs.len())` (`usize::MAX` = multi-reloc).
        let mut reloc_by_word: Vec<Option<usize>> = vec![None; n];
        let mut all_relocs_aligned_and_shiftable = true;
        for (ri, r) in cf.relocs.iter().enumerate() {
            if r.offset % 4 != 0 || (r.offset as usize / 4) >= n {
                all_relocs_aligned_and_shiftable = false;
                continue;
            }
            if !is_shift_safe_reloc_kind(r.kind) {
                all_relocs_aligned_and_shiftable = false;
            }
            let wi = r.offset as usize / 4;
            if reloc_by_word[wi].is_some() {
                reloc_by_word[wi] = Some(usize::MAX);
                all_relocs_aligned_and_shiftable = false;
            } else {
                reloc_by_word[wi] = Some(ri);
            }
        }

        let cfi_min_cut = unwind_cfi_max_pc(&cf.unwind) as usize;
        let lsda_opt = match &cf.unwind {
            UnwindRecord::DwarfCfi { lsda: Some(l), .. }
            | UnwindRecord::MachoCompact { lsda: Some(l), .. } => Some(l),
            _ => None,
        };
        let base_min_cut_bytes = (meta.prolog_end as usize).max(cfi_min_cut);

        // Collect all internal branch targets once in `O(n)`.
        let mut branches: Vec<(usize, usize)> = Vec::new();
        let mut has_incoming_branch = vec![false; n];
        let has_pc_rel_meta = !meta.non_code_ranges.is_empty() || !meta.pc_rel_targets.is_empty();
        let mut bad_unrelocated_ref = false;
        let mut last_unrelocated_pc_rel_cut = 0usize;
        let mut bad_internal_branch = false;
        for (idx, &w) in words.iter().enumerate() {
            let byte_off = (idx * 4) as u32;
            if meta
                .non_code_ranges
                .iter()
                .any(|&(rs, re)| byte_off < re && byte_off + 4 > rs)
            {
                continue;
            }
            if reloc_by_word[idx].is_some() {
                continue;
            }
            if is_unrelocated_pc_rel_data_ref(w) {
                if has_pc_rel_meta
                    && let Some(tgt_end) = decode_unrelocated_pc_rel_target_end(w, idx, n)
                {
                    last_unrelocated_pc_rel_cut =
                        last_unrelocated_pc_rel_cut.max(idx + 1).max(tgt_end);
                } else {
                    bad_unrelocated_ref = true;
                }
            }
            if let Some(tgt) = decode_internal_branch_target(w, idx) {
                if tgt >= 0 && (tgt as usize) < n {
                    let t = tgt as usize;
                    branches.push((idx, t));
                    has_incoming_branch[t] = true;
                } else {
                    bad_internal_branch = true;
                }
            }
        }

        // Precompute non-code / PC-relative floor words once in `O(non_code + pc_rel)`.
        let mut max_non_code_end_cut = 0usize;
        for &(rs, re) in &meta.non_code_ranges {
            if rs < meta.code_end {
                max_non_code_end_cut = max_non_code_end_cut.max((re as usize).div_ceil(4));
            }
        }
        let mut max_pc_rel_target_cut = 0usize;
        let mut max_pc_rel_target_after_cut = 0usize;
        for &t_off in &meta.pc_rel_targets {
            let t = t_off as usize;
            max_pc_rel_target_cut = max_pc_rel_target_cut.max(t.div_ceil(4));
            max_pc_rel_target_after_cut = max_pc_rel_target_after_cut.max(t / 4 + 1);
        }

        // --- 1. Trailing tail discovery (`end == n`) ---
        if let Some(lsda_min_cut) = lsda_min_cut_bytes(&cf.unwind, meta.code_end, cold_tails_only) {
            let is_epilogue = (!cold_tails_only || meta.is_cold) && words[n - 1] == RET_WORD;
            let ends_with_bl_trap = n >= 2 && is_noreturn_trap(words[n - 1]) && is_bl(words[n - 2]);
            let is_noreturn_bl_no_stack_args = ends_with_bl_trap
                && reloc_by_word[n - 2].is_some_and(|ri| {
                    ri != usize::MAX
                        && cf.relocs[ri].kind == RelocKind::Arm64Call26
                        && no_stack_arg_syms.contains(&cf.relocs[ri].symbol.0)
                        && cf.relocs[ri].addend == 0
                });
            let is_noreturn = !is_epilogue
                && ends_with_bl_trap
                && (!cold_tails_only
                    || (matches!(format, ObjectFormat::MachO | ObjectFormat::Elf)
                        && (!meta.has_out_args || is_noreturn_bl_no_stack_args)));
            let is_trap_tail = cold_tails_only
                && !is_noreturn
                && !ends_with_bl_trap
                && is_noreturn_trap(words[n - 1]);
            let framed_bl = cold_tails_only && is_noreturn;
            let coff_epil_blocked = format == ObjectFormat::Coff
                && is_epilogue
                && matches!(
                    &cf.unwind,
                    UnwindRecord::WinArm64Unwind {
                        packed_or_xdata: WinArm64UnwindData::Extended { epilog_scopes, .. },
                        ..
                    } if !epilog_scopes.is_empty()
                );
            let min_tail = if framed_bl {
                MIN_FRAMED_BL_TAIL_INSTS
            } else {
                MIN_TAIL_INSTS
            };
            if (is_epilogue || is_noreturn || is_trap_tail) && !coff_epil_blocked && n > min_tail {
                let min_cut_bytes = base_min_cut_bytes.max(lsda_min_cut);
                let mut safe_start = n;
                for idx in (1..n).rev() {
                    let w = words[idx];
                    let rel = match reloc_by_word[idx] {
                        None => None,
                        Some(usize::MAX) => break,
                        Some(ri) => Some(&cf.relocs[ri]),
                    };
                    let safe = if is_bl(w) {
                        is_noreturn
                            && idx == n - 2
                            && rel.is_some_and(|r| {
                                matches!(
                                    r.kind,
                                    RelocKind::Arm64Call26 | RelocKind::CoffArm64Branch26
                                )
                            })
                    } else if idx < n - 1 && (is_ret(w) || is_noreturn_trap(w)) {
                        false
                    } else if let Some(r) = rel {
                        if is_relocated_adrp(w, Some(r)) {
                            !framed_bl || !is_reserved_frame_gpr(w & 0x1F)
                        } else if is_relocated_pageoff(w, Some(r)) {
                            !framed_bl || !touches_reserved_frame_reg(w)
                        } else {
                            false
                        }
                    } else {
                        !is_pc_rel_or_branch(w) && (!framed_bl || !touches_reserved_frame_reg(w))
                    };
                    if !safe {
                        break;
                    }
                    safe_start = idx;
                }
                let mut cut_lo = safe_start
                    .max(min_keep_bytes.div_ceil(4).saturating_sub(1))
                    .max(min_cut_bytes.div_ceil(4))
                    .max(max_non_code_end_cut)
                    .max(max_pc_rel_target_cut)
                    .max(n.saturating_sub(MAX_TRAILING_TAIL_INSTS));
                if format == ObjectFormat::Coff
                    && let UnwindRecord::WinArm64Unwind {
                        packed_or_xdata:
                            WinArm64UnwindData::Extended {
                                ref epilog_scopes, ..
                            },
                        ..
                    } = cf.unwind
                {
                    for s in epilog_scopes {
                        cut_lo = cut_lo.max((s.start_offset as usize) / 4 + 1);
                    }
                }
                let cut_hi = n - min_tail;
                if cut_lo <= cut_hi {
                    // Difference array over `[cut_lo..=cut_hi]` (length <= 33) marks cuts
                    // straddled by any internal branch `src < cut < tgt < n` in `O(B)`.
                    let span = cut_hi - cut_lo + 1;
                    let mut branch_diff = [0i32; MAX_TRAILING_TAIL_INSTS + 2];
                    for &(src, tgt) in &branches {
                        if tgt < n && tgt > cut_lo && src < cut_hi {
                            let lo = (src + 1).max(cut_lo);
                            let hi = tgt.min(cut_hi + 1);
                            if lo < hi {
                                branch_diff[lo - cut_lo] += 1;
                                branch_diff[hi - cut_lo] -= 1;
                            }
                        }
                    }
                    let mut branch_blocked = [false; MAX_TRAILING_TAIL_INSTS + 1];
                    let mut active = 0i32;
                    for (diff, blocked) in
                        branch_diff[..span].iter().zip(&mut branch_blocked[..span])
                    {
                        active += *diff;
                        *blocked = active > 0;
                    }
                    // Walk backwards from `cut_hi` to `cut_lo` (`<= 32` steps total).
                    for cut in (cut_lo..=cut_hi).rev() {
                        if branch_blocked[cut - cut_lo] {
                            continue;
                        }
                        if !page_pairs_valid(&words, &cf.relocs, &reloc_by_word, cut, n) {
                            continue;
                        }
                        let cut_byte = (cut * 4) as u32;
                        let mut relocs = Vec::new();
                        let mut bad_reloc = false;
                        for &maybe_ri in &reloc_by_word[cut..n] {
                            if let Some(ri) = maybe_ri {
                                if ri == usize::MAX {
                                    bad_reloc = true;
                                    break;
                                }
                                let r = &cf.relocs[ri];
                                let Some(tag) = reloc_kind_tag(r.kind) else {
                                    bad_reloc = true;
                                    break;
                                };
                                relocs.push(RelocKey {
                                    rel_offset: r.offset - cut_byte,
                                    symbol: r.symbol.0,
                                    kind_tag: tag,
                                    addend: r.addend,
                                });
                            }
                        }
                        if bad_reloc {
                            continue;
                        }
                        relocs.sort();
                        let key = TailKey {
                            is_epilogue,
                            framed_bl,
                            words: words[cut..n].to_vec(),
                            relocs,
                        };
                        candidates
                            .entry(key)
                            .or_default()
                            .push((fi, cut, n, framed_bl));
                    }
                }
            }
        }

        // --- 2. Interior cold/noreturn panic discovery (`end < n`) ---
        // Recognizes both:
        //  (a) `...; bl sym; brk/udf` (`emit_brk = true`, replaced by `bl __wz_out_N; brk #1`),
        //  (b) `...; bl <noreturn_panic_sym>` without trailing trap (`emit_brk = false`,
        //      replaced by 4-byte `bl __wz_out_N`, stub appends `brk #1` so both forms deduplicate).
        let allow_interior = cold_tails_only
            && matches!(format, ObjectFormat::MachO | ObjectFormat::Elf)
            && !bad_unrelocated_ref
            && all_relocs_aligned_and_shiftable
            && !bad_internal_branch
            && !matches!(
                cf.unwind,
                UnwindRecord::WinArm64Unwind {
                    seh_func_info: Some(_),
                    ..
                } | UnwindRecord::Win64Unwind {
                    seh_func_info: Some(_),
                    ..
                }
            )
            && lsda_opt.is_none_or(|l| lsda_is_sorted_nonoverlapping(l, meta.code_end));
        if allow_interior {
            let sorted_lps: Vec<u32> = lsda_opt
                .map(|l| {
                    let mut lps: Vec<u32> = l
                        .call_sites
                        .iter()
                        .filter_map(|cs| (cs.landing_pad != 0).then_some(cs.landing_pad))
                        .collect();
                    lps.sort_unstable();
                    lps.dedup();
                    lps
                })
                .unwrap_or_default();
            let interior_min_cut = min_keep_bytes
                .div_ceil(4)
                .saturating_sub(1)
                .max(base_min_cut_bytes.div_ceil(4))
                .max(max_non_code_end_cut)
                .max(max_pc_rel_target_after_cut)
                .max(last_unrelocated_pc_rel_cut)
                .max(1);
            for end in (2..n).rev() {
                if end <= interior_min_cut {
                    break;
                }
                let (bl_idx, has_trailing_trap, min_len) = if end >= MIN_FRAMED_BL_TAIL_INSTS
                    && is_noreturn_trap(words[end - 1])
                    && is_bl(words[end - 2])
                    && !has_incoming_branch[end - 1]
                    && reloc_by_word[end - 1].is_none()
                {
                    (end - 2, true, MIN_FRAMED_BL_TAIL_INSTS)
                } else if is_bl(words[end - 1])
                    && !(is_noreturn_trap(words[end]) && !has_incoming_branch[end])
                {
                    let Some(bl_ri) = reloc_by_word[end - 1] else {
                        continue;
                    };
                    if bl_ri == usize::MAX
                        || cf.relocs[bl_ri].kind != RelocKind::Arm64Call26
                        || !noreturn_panic_syms.contains(&cf.relocs[bl_ri].symbol.0)
                    {
                        continue;
                    }
                    (end - 1, false, MIN_FRAMED_BL_TAIL_INSTS - 1)
                } else {
                    continue;
                };
                let Some(bl_ri) = reloc_by_word[bl_idx] else {
                    continue;
                };
                if bl_ri == usize::MAX || cf.relocs[bl_ri].kind != RelocKind::Arm64Call26 {
                    continue;
                }
                if meta.has_out_args
                    && (!no_stack_arg_syms.contains(&cf.relocs[bl_ri].symbol.0)
                        || cf.relocs[bl_ri].addend != 0)
                {
                    continue;
                }
                let earliest = end
                    .saturating_sub(MAX_INTERIOR_PANIC_INSTS)
                    .max(interior_min_cut);
                if earliest > end - min_len {
                    continue;
                }
                // Walk backward from `bl_idx` collecting safe cuts for this interior panic site.
                let mut safe_start = bl_idx;
                let mut idx = bl_idx;
                while idx > earliest {
                    let prev = idx - 1;
                    // Never pull an interior branch target strictly inside `(cut, end)`.
                    if has_incoming_branch[idx] {
                        break;
                    }
                    let w = words[prev];
                    let rel = match reloc_by_word[prev] {
                        None => None,
                        Some(usize::MAX) => break,
                        Some(ri) => Some(&cf.relocs[ri]),
                    };
                    let safe = if is_bl(w) || is_ret(w) || is_noreturn_trap(w) {
                        false
                    } else if let Some(r) = rel {
                        if is_relocated_adrp(w, Some(r)) {
                            !is_reserved_frame_gpr(w & 0x1F)
                        } else if is_relocated_pageoff(w, Some(r)) {
                            !touches_reserved_frame_reg(w)
                        } else {
                            false
                        }
                    } else {
                        !is_pc_rel_or_branch(w) && !touches_reserved_frame_reg(w)
                    };
                    if !safe {
                        break;
                    }
                    safe_start = prev;
                    idx = prev;
                }
                if safe_start > end - min_len {
                    continue;
                }
                let end_byte = (end * 4) as u32;
                for cut in safe_start..=(end - min_len) {
                    let cut_byte = (cut * 4) as u32;
                    if let Some(lsda) = lsda_opt
                        && !lsda_site_covers(lsda, &sorted_lps, cut_byte, end_byte)
                    {
                        continue;
                    }
                    if !page_pairs_valid(&words, &cf.relocs, &reloc_by_word, cut, end) {
                        continue;
                    }
                    let mut relocs = Vec::new();
                    let mut bad_reloc = false;
                    for &maybe_ri in &reloc_by_word[cut..end] {
                        if let Some(ri) = maybe_ri {
                            let r = &cf.relocs[ri];
                            let Some(tag) = reloc_kind_tag(r.kind) else {
                                bad_reloc = true;
                                break;
                            };
                            relocs.push(RelocKey {
                                rel_offset: r.offset - cut_byte,
                                symbol: r.symbol.0,
                                kind_tag: tag,
                                addend: r.addend,
                            });
                        }
                    }
                    if bad_reloc {
                        continue;
                    }
                    relocs.sort();
                    let mut site_words = words[cut..end].to_vec();
                    if !has_trailing_trap {
                        // Append `brk #1` to the shared stub so trapless and trapped sites share
                        // a single `__wz_out_N` stub and satisfy `candidate_net_saved` uniformly.
                        site_words.push(brk_1_word);
                    }
                    let key = TailKey {
                        is_epilogue: false,
                        framed_bl: true,
                        words: site_words,
                        relocs,
                    };
                    candidates
                        .entry(key)
                        .or_default()
                        .push((fi, cut, end, false));
                }
            }
        }
    }

    // Drain only profitable candidates into a sorted pool so `cid` order is isomorphic to
    // ascending `TailKey` order; tie-breaking on `(net_saved, words_len, Reverse(cid))`
    // matches ascending `BTreeMap` iteration bit-for-bit without cloning keys in the heap.
    type PoolEntry = (TailKey, Vec<(usize, usize, usize, bool)>);
    let mut pool: Vec<PoolEntry> = candidates
        .into_iter()
        .filter_map(|(key, mut sites)| {
            let kept = filter_non_overlapping_sites(&mut sites);
            sites.truncate(kept);
            (candidate_net_saved(key.framed_bl, key.words.len(), &sites) > 0)
                .then_some((key, sites))
        })
        .collect();
    pool.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    let mut heap: BinaryHeap<(usize, usize, Reverse<usize>)> = BinaryHeap::with_capacity(pool.len());
    for (cid, (key, sites)) in pool.iter().enumerate() {
        let net = candidate_net_saved(key.framed_bl, key.words.len(), sites);
        heap.push((net, key.words.len(), Reverse(cid)));
    }

    while let Some((cached_net, words_len, Reverse(cid))) = heap.pop() {
        let actual_net = {
            let (key, sites) = &mut pool[cid];
            sites.retain(|&(fi, cut, end, _)| {
                accepted_edits[fi]
                    .iter()
                    .all(|&(ac, ae, _, _, _)| end <= ac || cut >= ae)
            });
            let kept = filter_non_overlapping_sites(sites);
            sites.truncate(kept);
            candidate_net_saved(key.framed_bl, words_len, sites)
        };
        if actual_net == 0 {
            pool[cid].1.clear();
            continue;
        }
        if actual_net < cached_net {
            heap.push((actual_net, words_len, Reverse(cid)));
            continue;
        }
        let sites = std::mem::take(&mut pool[cid].1);
        let best_key = &pool[cid].0;

        let sym = SymRef(*next_sym);
        *next_sym += 1;
        let name = if best_key.is_epilogue {
            let n = epil_counter;
            epil_counter += 1;
            format!("__wz_epil_{n}")
        } else {
            let n = out_counter;
            out_counter += 1;
            format!("__wz_out_{n}")
        };

        let prolog_offset = if best_key.framed_bl { 8u32 } else { 0u32 };
        let mut stub_bytes =
            Vec::with_capacity(prolog_offset as usize + best_key.words.len() * 4);
        if best_key.framed_bl {
            let stp_fp_lr = encode(&A64Inst::LoadStorePair {
                op: PairOp::StpX,
                rt: Gpr::FP,
                rt2: Gpr::LR,
                rn: Gpr::SP,
                mode: PairMode::PreIndex,
                offset: -16,
            });
            let mov_fp_sp = encode(&A64Inst::mov(Size::X, Gpr::FP, Gpr::SP));
            stub_bytes.extend_from_slice(&stp_fp_lr.to_le_bytes());
            stub_bytes.extend_from_slice(&mov_fp_sp.to_le_bytes());
        }
        for &w in &best_key.words {
            stub_bytes.extend_from_slice(&w.to_le_bytes());
        }
        let stub_relocs: Vec<Relocation> = best_key
            .relocs
            .iter()
            .map(|rk| Relocation {
                offset: rk.rel_offset + prolog_offset,
                symbol: ObjSymbolId(rk.symbol),
                kind: reloc_kind_from_tag(rk.kind_tag),
                addend: rk.addend,
            })
            .collect();

        let stub_unwind = if best_key.framed_bl {
            framed_stub_unwind(format)
        } else {
            frameless_stub_unwind(format)
        };
        outlined.push(OutlinedFunction {
            sym,
            name,
            bytes: stub_bytes,
            relocs: stub_relocs,
            align: 4,
            unwind: stub_unwind,
        });

        for (fi, cut, end, emit_brk) in sites {
            accepted_edits[fi].push((cut, end, sym, best_key.framed_bl, emit_brk));
        }
    }

    let b_word = encode(&A64Inst::B { offset: 0 });
    let bl_word = encode(&A64Inst::Bl { offset: 0 });
    let brk_word = encode(&A64Inst::Brk { imm: 1 });
    for (fi, edits) in accepted_edits.iter_mut().enumerate() {
        if edits.is_empty() {
            continue;
        }
        edits.sort_unstable_by_key(|&(cut, end, _, _, _)| (cut, end));
        let cf = &mut functions[fi];
        let Some(words) = words_of(&cf.bytes) else {
            continue;
        };
        let n = words.len();
        // Fast path: single trailing tail edit (identical truncation behavior).
        if edits.len() == 1 && edits[0].1 == n {
            let (cut, _end, sym, framed_bl, _emit_brk) = edits[0];
            let cut_byte = (cut * 4) as u32;
            let site_reloc_kind = if framed_bl {
                RelocKind::Arm64Call26
            } else {
                branch26_kind(format)
            };
            cf.bytes.truncate(cut * 4);
            if framed_bl {
                cf.bytes.extend_from_slice(&bl_word.to_le_bytes());
                cf.bytes.extend_from_slice(&brk_word.to_le_bytes());
            } else {
                cf.bytes.extend_from_slice(&b_word.to_le_bytes());
            }
            cf.relocs.retain(|r| r.offset < cut_byte);
            cf.relocs.push(Relocation {
                offset: cut_byte,
                symbol: ObjSymbolId(sym.0),
                kind: site_reloc_kind,
                addend: 0,
            });
            let new_len = cf.bytes.len() as u32;
            match &mut cf.unwind {
                UnwindRecord::DwarfCfi {
                    lsda: Some(lsda), ..
                }
                | UnwindRecord::MachoCompact {
                    lsda: Some(lsda), ..
                } => {
                    if let Some(last) = lsda.call_sites.last_mut() {
                        debug_assert!(last.landing_pad == 0 && last.action == 0);
                        debug_assert!(new_len >= last.start);
                        last.length = new_len - last.start;
                    }
                }
                _ => {}
            }
            let reanchored = cf
                .inst_offsets
                .iter()
                .copied()
                .filter(|&(_, off)| off >= cut_byte)
                .min_by_key(|&(_, off)| off)
                .map(|(ir, _)| (ir, cut_byte));
            cf.inst_offsets.retain(|&(_, off)| off < cut_byte);
            if let Some(entry) = reanchored {
                cf.inst_offsets.push(entry);
            }
            continue;
        }

        // General compaction path for interior and/or multi-site edits.
        let mut word_remap = vec![0usize; n + 1];
        let mut orig = 0usize;
        let mut new_w = 0usize;
        for &(cut, end, _, framed_bl, emit_brk) in edits.iter() {
            for slot in &mut word_remap[orig..cut] {
                *slot = new_w;
                new_w += 1;
            }
            word_remap[cut] = new_w;
            for slot in &mut word_remap[(cut + 1)..end] {
                *slot = new_w;
            }
            new_w += if framed_bl && emit_brk { 2 } else { 1 };
            orig = end;
        }
        for slot in &mut word_remap[orig..=n] {
            *slot = new_w;
            new_w += 1;
        }
        let mut has_reloc = vec![false; n];
        for r in &cf.relocs {
            has_reloc[(r.offset as usize) / 4] = true;
        }
        let mut is_non_code = vec![false; n];
        for &(rs, re) in &metas[fi].non_code_ranges {
            let sw = (rs as usize) / 4;
            let ew = (re as usize).div_ceil(4).min(n);
            for slot in &mut is_non_code[sw.min(n)..ew] {
                *slot = true;
            }
        }
        let mut new_bytes = Vec::with_capacity(word_remap[n] * 4);
        let mut cursor = 0usize;
        for &(cut, end, _, framed_bl, emit_brk) in edits.iter() {
            for wi in cursor..cut {
                let w = words[wi];
                let out_w = if !has_reloc[wi] && !is_non_code[wi] {
                    reencode_internal_branch(w, wi, word_remap[wi], &word_remap).unwrap_or(w)
                } else {
                    w
                };
                new_bytes.extend_from_slice(&out_w.to_le_bytes());
            }
            if framed_bl {
                new_bytes.extend_from_slice(&bl_word.to_le_bytes());
                if emit_brk {
                    new_bytes.extend_from_slice(&brk_word.to_le_bytes());
                }
            } else {
                new_bytes.extend_from_slice(&b_word.to_le_bytes());
            }
            cursor = end;
        }
        for wi in cursor..n {
            let w = words[wi];
            let out_w = if !has_reloc[wi] && !is_non_code[wi] {
                reencode_internal_branch(w, wi, word_remap[wi], &word_remap).unwrap_or(w)
            } else {
                w
            };
            new_bytes.extend_from_slice(&out_w.to_le_bytes());
        }
        cf.bytes = new_bytes;

        let in_any_edit = |wi: usize| -> bool {
            edits
                .iter()
                .any(|&(cut, end, _, _, _)| wi >= cut && wi < end)
        };
        let mut new_relocs = Vec::with_capacity(cf.relocs.len() + edits.len());
        for r in &cf.relocs {
            let wi = (r.offset as usize) / 4;
            if in_any_edit(wi) {
                continue;
            }
            let mut nr = r.clone();
            nr.offset = (word_remap[wi] * 4) as u32;
            new_relocs.push(nr);
        }
        for &(cut, _end, sym, framed_bl, _emit_brk) in edits.iter() {
            new_relocs.push(Relocation {
                offset: (word_remap[cut] * 4) as u32,
                symbol: ObjSymbolId(sym.0),
                kind: if framed_bl {
                    RelocKind::Arm64Call26
                } else {
                    branch26_kind(format)
                },
                addend: 0,
            });
        }
        new_relocs.sort_by_key(|r| r.offset);
        cf.relocs = new_relocs;

        let byte_remap = |off: u32| -> u32 { (word_remap[(off as usize) / 4] * 4) as u32 };
        match &mut cf.unwind {
            UnwindRecord::DwarfCfi {
                lsda: Some(lsda), ..
            }
            | UnwindRecord::MachoCompact {
                lsda: Some(lsda), ..
            } => {
                for cs in &mut lsda.call_sites {
                    let old_end = cs.start + cs.length;
                    let new_start = byte_remap(cs.start);
                    let new_end = byte_remap(old_end);
                    cs.start = new_start;
                    cs.length = new_end - new_start;
                    if cs.landing_pad != 0 {
                        cs.landing_pad = byte_remap(cs.landing_pad);
                    }
                }
            }
            _ => {}
        }

        let mut new_inst_offsets: Vec<(u32, u32)> = Vec::with_capacity(cf.inst_offsets.len());
        for &(ir, off) in &cf.inst_offsets {
            let new_off = byte_remap(off);
            if new_inst_offsets.last().is_some_and(|&(_, lo)| lo == new_off) {
                continue;
            }
            new_inst_offsets.push((ir, new_off));
        }
        cf.inst_offsets = new_inst_offsets;
    }

    outlined
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::FuncId;

    #[test]
    fn skips_functions_with_soft_flushed_literal_pool_ending_in_ret_word() {
        // Two identical functions whose trailing 16B literal pool ends with RET_WORD (0xD65F_03C0)
        // and whose code_end equals bytes.len() (soft-flushed before code_end_lbl).
        let words: [u32; 6] = [
            0xD503_201F, // nop
            RET_WORD,    // real ret
            0x0000_0000, // literal pool data
            0x0000_0000,
            0x0000_0000,
            RET_WORD,    // literal pool bytes matching RET_WORD
        ];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let make_fn = |id: u32| CompiledFunction {
            func: FuncId::new(id),
            bytes: bytes.clone(),
            relocs: Vec::new(),
            align: 16,
            unwind: frameless_stub_unwind(ObjectFormat::MachO),
            inst_offsets: Vec::new(),
        };
        let mut funcs = vec![make_fn(0), make_fn(1)];
        let metas = vec![
            OutlineFuncMeta {
                code_end: bytes.len() as u32,
                prolog_end: 0,
                has_jump_table: false,
                has_shrink_wrap: false,
                has_literal_pool: true,
                has_out_args: false,
                is_cold: false,
                non_code_ranges: Vec::new(),
                pc_rel_targets: Vec::new(),
            };
            2
        ];
        let mut next_sym = 100u32;
        let outlined = outline_module_tails(&mut funcs, &metas, ObjectFormat::MachO, &mut next_sym, 0);
        assert!(
            outlined.is_empty(),
            "functions with has_literal_pool=true must never be tail-outlined"
        );
        assert_eq!(funcs[0].bytes, bytes);
        assert_eq!(funcs[1].bytes, bytes);
    }

    #[test]
    fn cold_tails_outlines_panic_and_trap_tails_without_touching_hot_epilogues() {
        let mov_x0_7 = encode(&A64Inst::MovWide {
            op: crate::enc::MovWideOp::Movz,
            size: crate::enc::Size::X,
            rd: crate::enc::Gpr::new(0),
            imm16: 7,
            shift: 0,
        });
        let mov_x1_9 = encode(&A64Inst::MovWide {
            op: crate::enc::MovWideOp::Movz,
            size: crate::enc::Size::X,
            rd: crate::enc::Gpr::new(1),
            imm16: 9,
            shift: 0,
        });
        let bl_word = 0x9400_0000u32;
        let brk_1 = encode(&A64Inst::Brk { imm: 1 });
        let udf_0 = encode(&A64Inst::Udf { imm: 0 });
        let nop = encode(&A64Inst::Nop);
        let mov_sp_fp = encode(&A64Inst::mov(
            crate::enc::Size::X,
            crate::enc::Gpr::SP,
            crate::enc::Gpr::FP,
        ));
        let ldp_fp_lr = encode(&A64Inst::LoadStorePair {
            op: crate::enc::PairOp::LdpX,
            rt: crate::enc::Gpr::FP,
            rt2: crate::enc::Gpr::LR,
            rn: crate::enc::Gpr::SP,
            mode: crate::enc::PairMode::PostIndex,
            offset: 16,
        });

        let panic_words = [nop, mov_x0_7, mov_x1_9, bl_word, brk_1];
        let panic_bytes: Vec<u8> = panic_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let panic_reloc = Relocation {
            offset: 12,
            symbol: ObjSymbolId(50),
            kind: RelocKind::Arm64Call26,
            addend: 0,
        };

        let trap_words = [nop, mov_x0_7, mov_x1_9, udf_0];
        let trap_bytes: Vec<u8> = trap_words.iter().flat_map(|w| w.to_le_bytes()).collect();

        let epil_words = [nop, mov_sp_fp, ldp_fp_lr, RET_WORD];
        let epil_bytes: Vec<u8> = epil_words.iter().flat_map(|w| w.to_le_bytes()).collect();

        let mk = |id: u32, bytes: &[u8], relocs: Vec<Relocation>| CompiledFunction {
            func: FuncId::new(id),
            bytes: bytes.to_vec(),
            relocs,
            align: 4,
            unwind: frameless_stub_unwind(ObjectFormat::MachO),
            inst_offsets: Vec::new(),
        };
        let mut funcs = vec![
            mk(0, &panic_bytes, vec![panic_reloc.clone()]),
            mk(1, &panic_bytes, vec![panic_reloc.clone()]),
            mk(2, &panic_bytes, vec![panic_reloc.clone()]),
            mk(3, &panic_bytes, vec![panic_reloc.clone()]),
            mk(4, &trap_bytes, Vec::new()),
            mk(5, &trap_bytes, Vec::new()),
            mk(6, &trap_bytes, Vec::new()),
            mk(7, &epil_bytes, Vec::new()),
            mk(8, &epil_bytes, Vec::new()),
            mk(9, &epil_bytes, Vec::new()),
            mk(10, &epil_bytes, Vec::new()),
        ];
        let metas: Vec<OutlineFuncMeta> = funcs
            .iter()
            .map(|cf| OutlineFuncMeta {
                code_end: cf.bytes.len() as u32,
                prolog_end: 4,
                has_jump_table: false,
                has_shrink_wrap: false,
                has_literal_pool: false,
                has_out_args: false,
                is_cold: false,
                non_code_ranges: Vec::new(),
                pc_rel_targets: Vec::new(),
            })
            .collect();

        let mut next_sym = 200u32;
        let outlined =
            outline_module_cold_tails(&mut funcs, &metas, ObjectFormat::MachO, &mut next_sym, 0);

        // Both the panic tail (`bl; brk #1`) and trap tail (`udf #0`) must be outlined.
        assert_eq!(outlined.len(), 2, "expected 2 cold stubs, got {outlined:?}");
        assert!(outlined.iter().all(|o| o.name.starts_with("__wz_out_")));
        let stp_fp_lr = encode(&A64Inst::LoadStorePair {
            op: PairOp::StpX,
            rt: Gpr::FP,
            rt2: Gpr::LR,
            rn: Gpr::SP,
            mode: PairMode::PreIndex,
            offset: -16,
        });
        let mov_fp_sp = encode(&A64Inst::mov(Size::X, Gpr::FP, Gpr::SP));
        let panic_stub = outlined
            .iter()
            .find(|o| o.relocs.len() == 1 && o.relocs[0].symbol == ObjSymbolId(50))
            .expect("expected panic stub");
        assert_eq!(panic_stub.relocs[0].offset, 16, "bl reloc must shift by +8 for frame prologue");
        assert!(matches!(
            panic_stub.unwind,
            UnwindRecord::MachoCompact { encoding: UNWIND_ARM64_MODE_FRAME, .. }
        ));
        let stub_words = words_of(&panic_stub.bytes).unwrap();
        assert_eq!(&stub_words[..2], &[stp_fp_lr, mov_fp_sp]);

        let trap_stub = outlined
            .iter()
            .find(|o| o.relocs.is_empty())
            .expect("expected trap stub");
        assert!(matches!(
            trap_stub.unwind,
            UnwindRecord::MachoCompact { encoding: UNWIND_ARM64_MODE_FRAMELESS, .. }
        ));

        // Panic callers must end in `bl __wz_out_*; brk #1` (12 bytes: `nop`, `bl`, `brk #1`).
        for cf in &funcs[..4] {
            assert_eq!(cf.bytes.len(), 12);
            let ws = words_of(&cf.bytes).unwrap();
            assert_eq!(ws[1], encode(&A64Inst::Bl { offset: 0 }));
            assert_eq!(ws[2], brk_1);
            assert!(
                cf.relocs
                    .iter()
                    .any(|r| r.offset == 4 && r.kind == RelocKind::Arm64Call26)
            );
        }
        // Trap callers remain `b __wz_out_*` (8 bytes: `nop`, `b`).
        for cf in &funcs[4..7] {
            assert_eq!(cf.bytes.len(), 8);
            assert!(
                cf.relocs
                    .iter()
                    .any(|r| r.offset == 4 && r.kind == RelocKind::Arm64Branch26)
            );
        }
        // Normal hot epilogue functions must remain completely untouched.
        for cf in &funcs[7..] {
            assert_eq!(cf.bytes, epil_bytes);
            assert!(cf.relocs.is_empty());
        }

        // ELF emits 0-CSR DWARF CFI for framed panic stubs.
        let mut elf_funcs = vec![
            mk(0, &panic_bytes, vec![panic_reloc.clone()]),
            mk(1, &panic_bytes, vec![panic_reloc.clone()]),
            mk(2, &panic_bytes, vec![panic_reloc.clone()]),
            mk(3, &panic_bytes, vec![panic_reloc.clone()]),
        ];
        let elf_metas = vec![
            OutlineFuncMeta {
                code_end: panic_bytes.len() as u32,
                prolog_end: 4,
                ..OutlineFuncMeta::default()
            };
            4
        ];
        let elf_out =
            outline_module_cold_tails(&mut elf_funcs, &elf_metas, ObjectFormat::Elf, &mut next_sym, 0);
        assert_eq!(elf_out.len(), 1);
        assert!(matches!(
            &elf_out[0].unwind,
            UnwindRecord::DwarfCfi { cfi_ops, .. } if cfi_ops == &[
                CfiOp::AdvanceLoc(4),
                CfiOp::DefCfaOffset(16),
                CfiOp::Offset { reg: 29, offset: -16 },
                CfiOp::Offset { reg: 30, offset: -8 },
                CfiOp::AdvanceLoc(4),
                CfiOp::DefCfaRegister(29),
            ]
        ));

        // COFF skips `bl; brk` panic tails under `cold_tails_only`, while still outlining trap tails.
        let mut coff_funcs = vec![
            mk(0, &panic_bytes, vec![panic_reloc.clone()]),
            mk(1, &panic_bytes, vec![panic_reloc.clone()]),
            mk(2, &panic_bytes, vec![panic_reloc.clone()]),
            mk(3, &panic_bytes, vec![panic_reloc.clone()]),
            mk(4, &trap_bytes, Vec::new()),
            mk(5, &trap_bytes, Vec::new()),
            mk(6, &trap_bytes, Vec::new()),
        ];
        let coff_metas: Vec<OutlineFuncMeta> = coff_funcs
            .iter()
            .map(|cf| OutlineFuncMeta {
                code_end: cf.bytes.len() as u32,
                prolog_end: 4,
                ..OutlineFuncMeta::default()
            })
            .collect();
        let coff_out = outline_module_cold_tails(
            &mut coff_funcs,
            &coff_metas,
            ObjectFormat::Coff,
            &mut next_sym,
            0,
        );
        assert_eq!(coff_out.len(), 1);
        assert!(coff_out[0].relocs.is_empty());
        for cf in &coff_funcs[..4] {
            assert_eq!(cf.bytes, panic_bytes);
        }

        // Reject any `sp`-touching instruction inside framed `cold_tails_only` panic tails.
        let add_sp = encode(&A64Inst::add_imm(
            crate::enc::AddSubOp::Add,
            Size::X,
            Gpr::new(0),
            Gpr::SP,
            16,
        ));
        let sp_panic_words = [nop, add_sp, mov_x0_7, mov_x1_9, bl_word, brk_1];
        let sp_panic_bytes: Vec<u8> = sp_panic_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let sp_reloc = Relocation {
            offset: 16,
            symbol: ObjSymbolId(50),
            kind: RelocKind::Arm64Call26,
            addend: 0,
        };
        let mut sp_funcs: Vec<CompiledFunction> = (0..4)
            .map(|id| mk(id, &sp_panic_bytes, vec![sp_reloc.clone()]))
            .collect();
        let sp_metas = vec![
            OutlineFuncMeta {
                code_end: sp_panic_bytes.len() as u32,
                prolog_end: 4,
                ..OutlineFuncMeta::default()
            };
            4
        ];
        // `mov_x0_7; mov_x1_9; bl; brk` after `add_sp` IS safe (4 words, doesn't touch sp),
        // while `add_sp` itself must NEVER be pulled into the stub.
        let sp_out = outline_module_cold_tails(
            &mut sp_funcs,
            &sp_metas,
            ObjectFormat::MachO,
            &mut next_sym,
            0,
        );
        assert_eq!(sp_out.len(), 1);
        assert!(
            !words_of(&sp_out[0].bytes).unwrap().contains(&add_sp),
            "framed panic stub must never contain an sp-touching instruction"
        );

        // Reject callers with `has_out_args: true` (framed stub shifts SP by -16,
        // which would corrupt outgoing stack args at `[sp, #0..]`).
        let mut outarg_funcs: Vec<CompiledFunction> = (0..4)
            .map(|id| mk(id, &panic_bytes, vec![panic_reloc.clone()]))
            .collect();
        let outarg_metas = vec![
            OutlineFuncMeta {
                code_end: panic_bytes.len() as u32,
                prolog_end: 4,
                has_out_args: true,
                ..OutlineFuncMeta::default()
            };
            4
        ];
        assert!(
            outline_module_cold_tails(
                &mut outarg_funcs,
                &outarg_metas,
                ObjectFormat::MachO,
                &mut next_sym,
                0,
            )
            .is_empty(),
            "framed panic outlining must skip functions with outgoing stack arguments"
        );

        // Allow epilogue (`...; ret`) outlining in cold-tail mode strictly when `is_cold: true`.
        let mut cold_epil_funcs: Vec<CompiledFunction> = (0..4)
            .map(|id| mk(id, &epil_bytes, Vec::new()))
            .collect();
        let cold_epil_metas: Vec<OutlineFuncMeta> = cold_epil_funcs
            .iter()
            .enumerate()
            .map(|(i, cf)| OutlineFuncMeta {
                code_end: cf.bytes.len() as u32,
                prolog_end: 4,
                is_cold: i < 2,
                ..OutlineFuncMeta::default()
            })
            .collect();
        let cold_epil_out = outline_module_cold_tails(
            &mut cold_epil_funcs,
            &cold_epil_metas,
            ObjectFormat::MachO,
            &mut next_sym,
            0,
        );
        assert_eq!(cold_epil_out.len(), 1, "expected 1 cold epilogue stub");
        assert!(cold_epil_out[0].name.starts_with("__wz_epil_"));
        assert_eq!(cold_epil_funcs[0].bytes.len(), 8);
        assert_eq!(cold_epil_funcs[1].bytes.len(), 8);
        assert_eq!(cold_epil_funcs[2].bytes, epil_bytes, "non-cold epilogue must stay untouched");
        assert_eq!(cold_epil_funcs[3].bytes, epil_bytes, "non-cold epilogue must stay untouched");

        // Reject FP (`x29`) loads (e.g. incoming stack args `[x29, #16]`) inside framed stubs.
        let ldr_fp_inarg = encode(&A64Inst::ldst(
            crate::enc::LdStOp::LdrX,
            Gpr::new(0),
            Gpr::FP,
            crate::enc::AddrMode::Scaled(16),
        ));
        let fp_panic_words = [nop, ldr_fp_inarg, mov_x1_9, bl_word, brk_1];
        let fp_panic_bytes: Vec<u8> = fp_panic_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut fp_funcs: Vec<CompiledFunction> = (0..4)
            .map(|id| mk(id, &fp_panic_bytes, vec![panic_reloc.clone()]))
            .collect();
        let fp_metas = vec![
            OutlineFuncMeta {
                code_end: fp_panic_bytes.len() as u32,
                prolog_end: 4,
                ..OutlineFuncMeta::default()
            };
            4
        ];
        assert!(
            outline_module_cold_tails(
                &mut fp_funcs,
                &fp_metas,
                ObjectFormat::MachO,
                &mut next_sym,
                0,
            )
            .is_empty(),
            "framed panic outlining must never pull FP-relative loads into a framed stub"
        );
    }

    #[test]
    fn cold_tails_outlines_adrp_pageoff_pairs_and_guards_splits_and_lsda() {
        use wz_obj::{ItaniumCallSite, ItaniumLsda};

        let nop = encode(&A64Inst::Nop);
        let adrp_x0 = encode(&A64Inst::Adrp {
            rd: Gpr::new(0),
            pages: 0,
        });
        let add_x0 = encode(&A64Inst::add_imm(
            crate::enc::AddSubOp::Add,
            Size::X,
            Gpr::new(0),
            Gpr::new(0),
            0,
        ));
        let ldr_x1 = encode(&A64Inst::ldst(
            crate::enc::LdStOp::LdrX,
            Gpr::new(1),
            Gpr::new(0),
            crate::enc::AddrMode::Scaled(0),
        ));
        let bl_word = 0x9400_0000u32;
        let brk_1 = encode(&A64Inst::Brk { imm: 1 });
        let panic_sym = ObjSymbolId(50);
        let loc_sym = ObjSymbolId(77);

        let mk_fn = |id: u32,
                     words: &[u32],
                     relocs: Vec<Relocation>,
                     unwind: UnwindRecord,
                     inst_offsets: Vec<(u32, u32)>| CompiledFunction {
            func: FuncId::new(id),
            bytes: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            relocs,
            align: 4,
            unwind,
            inst_offsets,
        };
        let meta_of = |cf: &CompiledFunction, prolog_end: u32| OutlineFuncMeta {
            code_end: cf.bytes.len() as u32,
            prolog_end,
            has_jump_table: false,
            has_shrink_wrap: false,
            has_literal_pool: false,
            has_out_args: false,
            is_cold: false,
            non_code_ranges: Vec::new(),
            pc_rel_targets: Vec::new(),
        };

        // 1. Paired `adrp + add` panic sites with debug `inst_offsets` are outlined cleanly.
        let pair_words = [nop, adrp_x0, add_x0, bl_word, brk_1];
        let pair_relocs = vec![
            Relocation {
                offset: 4,
                symbol: loc_sym,
                kind: RelocKind::Arm64Page21,
                addend: 8,
            },
            Relocation {
                offset: 8,
                symbol: loc_sym,
                kind: RelocKind::Arm64PageOff12,
                addend: 8,
            },
            Relocation {
                offset: 12,
                symbol: panic_sym,
                kind: RelocKind::Arm64Call26,
                addend: 0,
            },
        ];
        let mut funcs: Vec<CompiledFunction> = (0..4)
            .map(|id| {
                mk_fn(
                    id,
                    &pair_words,
                    pair_relocs.clone(),
                    frameless_stub_unwind(ObjectFormat::MachO),
                    vec![(10, 0), (11, 8), (12, 12), (13, 16)],
                )
            })
            .collect();
        let metas: Vec<OutlineFuncMeta> = funcs.iter().map(|cf| meta_of(cf, 4)).collect();
        let mut next_sym = 300u32;
        let out = outline_module_cold_tails(&mut funcs, &metas, ObjectFormat::MachO, &mut next_sym, 0);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].relocs.len(), 3);
        assert_eq!(out[0].relocs[0].offset, 8);
        assert_eq!(out[0].relocs[0].kind, RelocKind::Arm64Page21);
        assert_eq!(out[0].relocs[1].offset, 12);
        assert_eq!(out[0].relocs[1].kind, RelocKind::Arm64PageOff12);
        assert_eq!(out[0].relocs[2].offset, 16);
        assert_eq!(out[0].relocs[2].kind, RelocKind::Arm64Call26);
        // Debug line entry at offset 8 (>= cut_byte=4) is re-anchored to the `bl` at 4.
        for cf in &funcs {
            assert_eq!(cf.bytes.len(), 12);
            assert_eq!(cf.inst_offsets, vec![(10, 0), (11, 4)]);
            assert!(cf.inst_offsets.iter().all(|&(_, off)| (off as usize) < cf.bytes.len()));
        }

        // 2. Paired `adrp + ldr` (`Arm64PageOff12LdSt8`) is also outlined cleanly.
        let ldr_words = [nop, adrp_x0, ldr_x1, bl_word, brk_1];
        let ldr_relocs = vec![
            Relocation {
                offset: 4,
                symbol: loc_sym,
                kind: RelocKind::Arm64Page21,
                addend: 0,
            },
            Relocation {
                offset: 8,
                symbol: loc_sym,
                kind: RelocKind::Arm64PageOff12LdSt8,
                addend: 0,
            },
            Relocation {
                offset: 12,
                symbol: panic_sym,
                kind: RelocKind::Arm64Call26,
                addend: 0,
            },
        ];
        let mut ldr_funcs: Vec<CompiledFunction> = (0..4)
            .map(|id| {
                mk_fn(
                    id,
                    &ldr_words,
                    ldr_relocs.clone(),
                    frameless_stub_unwind(ObjectFormat::Elf),
                    Vec::new(),
                )
            })
            .collect();
        let ldr_metas: Vec<OutlineFuncMeta> = ldr_funcs.iter().map(|cf| meta_of(cf, 4)).collect();
        let ldr_out =
            outline_module_cold_tails(&mut ldr_funcs, &ldr_metas, ObjectFormat::Elf, &mut next_sym, 0);
        assert_eq!(ldr_out.len(), 1);
        assert_eq!(ldr_out[0].relocs[1].kind, RelocKind::Arm64PageOff12LdSt8);

        // 3. Split guard: `adrp` before `prolog_end` (cannot be included) must reject `add` consumer.
        let mut split_funcs: Vec<CompiledFunction> = (0..4)
            .map(|id| {
                mk_fn(
                    id,
                    &[nop, adrp_x0, nop, add_x0, nop, bl_word, brk_1],
                    vec![
                        Relocation {
                            offset: 4,
                            symbol: loc_sym,
                            kind: RelocKind::Arm64Page21,
                            addend: 0,
                        },
                        Relocation {
                            offset: 12,
                            symbol: loc_sym,
                            kind: RelocKind::Arm64PageOff12,
                            addend: 0,
                        },
                        Relocation {
                            offset: 20,
                            symbol: panic_sym,
                            kind: RelocKind::Arm64Call26,
                            addend: 0,
                        },
                    ],
                    frameless_stub_unwind(ObjectFormat::MachO),
                    Vec::new(),
                )
            })
            .collect();
        let split_metas: Vec<OutlineFuncMeta> =
            split_funcs.iter().map(|cf| meta_of(cf, 8)).collect();
        let split_out = outline_module_cold_tails(
            &mut split_funcs,
            &split_metas,
            ObjectFormat::MachO,
            &mut next_sym,
            0,
        );
        assert!(split_out.is_empty(), "must never split adrp from its pageoff consumer");

        // 4. Clobbered base register between `adrp` and `add` must reject the cut.
        let mov_x0_1 = encode(&A64Inst::MovWide {
            op: crate::enc::MovWideOp::Movz,
            size: Size::X,
            rd: Gpr::new(0),
            imm16: 1,
            shift: 0,
        });
        let mut clobber_funcs: Vec<CompiledFunction> = (0..4)
            .map(|id| {
                mk_fn(
                    id,
                    &[nop, adrp_x0, mov_x0_1, add_x0, bl_word, brk_1],
                    vec![
                        Relocation {
                            offset: 4,
                            symbol: loc_sym,
                            kind: RelocKind::Arm64Page21,
                            addend: 0,
                        },
                        Relocation {
                            offset: 12,
                            symbol: loc_sym,
                            kind: RelocKind::Arm64PageOff12,
                            addend: 0,
                        },
                        Relocation {
                            offset: 16,
                            symbol: panic_sym,
                            kind: RelocKind::Arm64Call26,
                            addend: 0,
                        },
                    ],
                    frameless_stub_unwind(ObjectFormat::MachO),
                    Vec::new(),
                )
            })
            .collect();
        let clobber_metas: Vec<OutlineFuncMeta> =
            clobber_funcs.iter().map(|cf| meta_of(cf, 4)).collect();
        assert!(
            outline_module_cold_tails(
                &mut clobber_funcs,
                &clobber_metas,
                ObjectFormat::MachO,
                &mut next_sym,
                0,
            )
            .is_empty(),
            "clobbered adrp register must reject pageoff tail"
        );

        // 5. Un-relocated `adrp` and reserved-register `adrp x16` must be rejected.
        let adrp_x16 = encode(&A64Inst::Adrp {
            rd: Gpr::new(16),
            pages: 0,
        });
        let add_x16 = encode(&A64Inst::add_imm(
            crate::enc::AddSubOp::Add,
            Size::X,
            Gpr::new(16),
            Gpr::new(16),
            0,
        ));
        let mut unrel_funcs: Vec<CompiledFunction> = (0..4)
            .map(|id| {
                mk_fn(
                    id,
                    &[nop, adrp_x0, nop, bl_word, brk_1],
                    vec![Relocation {
                        offset: 12,
                        symbol: panic_sym,
                        kind: RelocKind::Arm64Call26,
                        addend: 0,
                    }],
                    frameless_stub_unwind(ObjectFormat::MachO),
                    Vec::new(),
                )
            })
            .collect();
        let unrel_metas: Vec<OutlineFuncMeta> = unrel_funcs.iter().map(|cf| meta_of(cf, 4)).collect();
        assert!(
            outline_module_cold_tails(
                &mut unrel_funcs,
                &unrel_metas,
                ObjectFormat::MachO,
                &mut next_sym,
                0,
            )
            .is_empty(),
            "un-relocated adrp must never be outlined"
        );
        let mut x16_funcs: Vec<CompiledFunction> = (0..4)
            .map(|id| {
                mk_fn(
                    id,
                    &[nop, adrp_x16, add_x16, bl_word, brk_1],
                    pair_relocs.clone(),
                    frameless_stub_unwind(ObjectFormat::MachO),
                    Vec::new(),
                )
            })
            .collect();
        let x16_metas: Vec<OutlineFuncMeta> = x16_funcs.iter().map(|cf| meta_of(cf, 4)).collect();
        assert!(
            outline_module_cold_tails(
                &mut x16_funcs,
                &x16_metas,
                ObjectFormat::MachO,
                &mut next_sym,
                0,
            )
            .is_empty(),
            "framed stub must reject adrp touching reserved register x16"
        );

        // 6. LSDA with clean trailing `lp == 0 && action == 0` gap is outlined and resized.
        let lsda_words = [nop, nop, nop, adrp_x0, add_x0, bl_word, brk_1]; // len = 28
        let lsda_relocs = vec![
            Relocation {
                offset: 12,
                symbol: loc_sym,
                kind: RelocKind::Arm64Page21,
                addend: 0,
            },
            Relocation {
                offset: 16,
                symbol: loc_sym,
                kind: RelocKind::Arm64PageOff12,
                addend: 0,
            },
            Relocation {
                offset: 20,
                symbol: panic_sym,
                kind: RelocKind::Arm64Call26,
                addend: 0,
            },
        ];
        let lsda_ok = UnwindRecord::MachoCompact {
            encoding: UNWIND_ARM64_MODE_FRAME,
            fallback_cfi: None,
            lsda: Some(ItaniumLsda {
                call_sites: vec![
                    ItaniumCallSite {
                        start: 0,
                        length: 8,
                        landing_pad: 8,
                        action: 0,
                    },
                    ItaniumCallSite {
                        start: 8,
                        length: 4,
                        landing_pad: 0,
                        action: 0,
                    },
                    ItaniumCallSite {
                        start: 12,
                        length: 16,
                        landing_pad: 0,
                        action: 0,
                    },
                ],
                actions: Vec::new(),
                type_table: Vec::new(),
                filter_table: Vec::new(),
            }),
            personality: None,
        };
        let mut lsda_funcs: Vec<CompiledFunction> = (0..4)
            .map(|id| mk_fn(id, &lsda_words, lsda_relocs.clone(), lsda_ok.clone(), Vec::new()))
            .collect();
        let lsda_metas: Vec<OutlineFuncMeta> = lsda_funcs.iter().map(|cf| meta_of(cf, 4)).collect();
        let lsda_out =
            outline_module_cold_tails(&mut lsda_funcs, &lsda_metas, ObjectFormat::MachO, &mut next_sym, 0);
        assert_eq!(lsda_out.len(), 1);
        for cf in &lsda_funcs {
            // Cut at 12, replaced with 8B `bl; brk #1` -> new_len = 20, trailing gap length = 8.
            assert_eq!(cf.bytes.len(), 20);
            if let UnwindRecord::MachoCompact {
                lsda: Some(lsda), ..
            } = &cf.unwind
            {
                let last = lsda.call_sites.last().unwrap();
                assert_eq!(last.start, 12);
                assert_eq!(last.length, 8);
                assert_eq!(last.landing_pad, 0);
                assert_eq!(last.action, 0);
            } else {
                panic!("expected MachoCompact LSDA");
            }
        }

        // 7. LSDA whose landing_pad lies inside trailing gap must be rejected (fail-closed).
        let lsda_bad = UnwindRecord::MachoCompact {
            encoding: UNWIND_ARM64_MODE_FRAME,
            fallback_cfi: None,
            lsda: Some(ItaniumLsda {
                call_sites: vec![
                    ItaniumCallSite {
                        start: 0,
                        length: 12,
                        landing_pad: 12,
                        action: 0,
                    },
                    ItaniumCallSite {
                        start: 12,
                        length: 16,
                        landing_pad: 0,
                        action: 0,
                    },
                ],
                actions: Vec::new(),
                type_table: Vec::new(),
                filter_table: Vec::new(),
            }),
            personality: None,
        };
        let mut bad_lsda_funcs: Vec<CompiledFunction> = (0..4)
            .map(|id| mk_fn(id, &lsda_words, lsda_relocs.clone(), lsda_bad.clone(), Vec::new()))
            .collect();
        let bad_lsda_metas: Vec<OutlineFuncMeta> =
            bad_lsda_funcs.iter().map(|cf| meta_of(cf, 4)).collect();
        assert!(
            outline_module_cold_tails(
                &mut bad_lsda_funcs,
                &bad_lsda_metas,
                ObjectFormat::MachO,
                &mut next_sym,
                0,
            )
            .is_empty(),
            "LSDA with landing_pad >= trailing gap start must not be outlined"
        );

        // 8. 3-inst framed `bl; brk` tail requires >= 6 sites (5 skipped, 6 outlined).
        let short_words = [nop, mov_x0_1, bl_word, brk_1];
        let short_relocs = vec![Relocation {
            offset: 8,
            symbol: panic_sym,
            kind: RelocKind::Arm64Call26,
            addend: 0,
        }];
        let mut five_funcs: Vec<CompiledFunction> = (0..5)
            .map(|id| {
                mk_fn(
                    id,
                    &short_words,
                    short_relocs.clone(),
                    frameless_stub_unwind(ObjectFormat::MachO),
                    Vec::new(),
                )
            })
            .collect();
        let five_metas: Vec<OutlineFuncMeta> = five_funcs.iter().map(|cf| meta_of(cf, 4)).collect();
        assert!(
            outline_module_cold_tails(
                &mut five_funcs,
                &five_metas,
                ObjectFormat::MachO,
                &mut next_sym,
                0,
            )
            .is_empty(),
            "3-inst framed bl;brk tail with 5 sites must not be outlined"
        );
        let mut six_funcs: Vec<CompiledFunction> = (0..6)
            .map(|id| {
                mk_fn(
                    id,
                    &short_words,
                    short_relocs.clone(),
                    frameless_stub_unwind(ObjectFormat::MachO),
                    Vec::new(),
                )
            })
            .collect();
        let six_metas: Vec<OutlineFuncMeta> = six_funcs.iter().map(|cf| meta_of(cf, 4)).collect();
        let six_out = outline_module_cold_tails(
            &mut six_funcs,
            &six_metas,
            ObjectFormat::MachO,
            &mut next_sym,
            0,
        );
        assert_eq!(six_out.len(), 1, "3-inst framed bl;brk tail with 6 sites must be outlined");
        assert_eq!(six_out[0].bytes.len(), 20, "8B prologue + 12B tail = 20B stub");
        for cf in &six_funcs {
            assert_eq!(cf.bytes.len(), 12, "4B prefix + 8B bl;brk = 12B");
        }
    }

    #[test]
    fn cold_tails_outlines_after_earlier_jump_table_and_blocks_overlap_or_target() {
        let nop = encode(&A64Inst::Nop);
        let adrp_x0 = encode(&A64Inst::Adrp {
            rd: Gpr::new(0),
            pages: 0,
        });
        let add_x0 = encode(&A64Inst::add_imm(
            crate::enc::AddSubOp::Add,
            Size::X,
            Gpr::new(0),
            Gpr::new(0),
            0,
        ));
        let bl_word = 0x9400_0000u32;
        let brk_1 = encode(&A64Inst::Brk { imm: 1 });
        let panic_sym = ObjSymbolId(50);
        let loc_sym = ObjSymbolId(77);
        // Layout: [0..4) nop, [4..12) jump table data (even if bytes resemble branches),
        //         [12..28) cold panic tail `adrp x0; add x0; bl panic; brk #1`.
        let fake_b_into_tail = encode(&A64Inst::B { offset: 12 });
        let words = [nop, fake_b_into_tail, nop, adrp_x0, add_x0, bl_word, brk_1];
        let relocs = vec![
            Relocation {
                offset: 12,
                symbol: loc_sym,
                kind: RelocKind::Arm64Page21,
                addend: 0,
            },
            Relocation {
                offset: 16,
                symbol: loc_sym,
                kind: RelocKind::Arm64PageOff12,
                addend: 0,
            },
            Relocation {
                offset: 20,
                symbol: panic_sym,
                kind: RelocKind::Arm64Call26,
                addend: 0,
            },
        ];
        let mk_fn = |id: u32| CompiledFunction {
            func: FuncId::new(id),
            bytes: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            relocs: relocs.clone(),
            align: 4,
            unwind: frameless_stub_unwind(ObjectFormat::MachO),
            inst_offsets: Vec::new(),
        };

        // 1. Jump table at [4..12) with target at cut boundary (12) still outlines [12..28).
        let mut ok_funcs: Vec<CompiledFunction> = (0..4).map(mk_fn).collect();
        let ok_metas = vec![
            OutlineFuncMeta {
                code_end: 28,
                prolog_end: 4,
                has_jump_table: true,
                non_code_ranges: vec![(4, 12)],
                pc_rel_targets: vec![12],
                ..OutlineFuncMeta::default()
            };
            4
        ];
        let mut next_sym = 300u32;
        let ok_out = outline_module_cold_tails(
            &mut ok_funcs,
            &ok_metas,
            ObjectFormat::MachO,
            &mut next_sym,
            0,
        );
        assert_eq!(ok_out.len(), 1, "jump table before cold tail must allow outlining");
        for cf in &ok_funcs {
            assert_eq!(cf.bytes.len(), 20, "12B prefix/table + 8B bl;brk = 20B");
        }

        // 2. Jump table target strictly inside (12..28) blocks cutting across it.
        let mut tgt_funcs: Vec<CompiledFunction> = (0..4).map(mk_fn).collect();
        let tgt_metas = vec![
            OutlineFuncMeta {
                code_end: 28,
                prolog_end: 4,
                has_jump_table: true,
                non_code_ranges: vec![(4, 12)],
                pc_rel_targets: vec![20],
                ..OutlineFuncMeta::default()
            };
            4
        ];
        assert!(
            outline_module_cold_tails(
                &mut tgt_funcs,
                &tgt_metas,
                ObjectFormat::MachO,
                &mut next_sym,
                0,
            )
            .is_empty(),
            "jump table target strictly inside tail must block outlining"
        );

        // 3. Jump table / literal pool overlapping [12..28) blocks outlining.
        let mut ov_funcs: Vec<CompiledFunction> = (0..4).map(mk_fn).collect();
        let ov_metas = vec![
            OutlineFuncMeta {
                code_end: 28,
                prolog_end: 4,
                has_jump_table: true,
                non_code_ranges: vec![(12, 20)],
                pc_rel_targets: Vec::new(),
                ..OutlineFuncMeta::default()
            };
            4
        ];
        assert!(
            outline_module_cold_tails(
                &mut ov_funcs,
                &ov_metas,
                ObjectFormat::MachO,
                &mut next_sym,
                0,
            )
            .is_empty(),
            "non_code_ranges overlapping tail must block outlining"
        );
    }

    #[test]
    fn cold_tails_outlines_interior_panic_sites_and_remaps_branches_lsda_and_debug() {
        use wz_obj::{ItaniumCallSite, ItaniumLsda};

        let nop = encode(&A64Inst::Nop);
        let adrp_x0 = encode(&A64Inst::Adrp { rd: Gpr::new(0), pages: 0 });
        let add_x0 = encode(&A64Inst::add_imm(crate::enc::AddSubOp::Add, Size::X, Gpr::new(0), Gpr::new(0), 0));
        let bl_word = 0x9400_0000u32;
        let brk_1 = encode(&A64Inst::Brk { imm: 1 });
        let panic_sym = ObjSymbolId(50);
        let loc_sym = ObjSymbolId(77);

        // Layout (12 words = 48 bytes):
        //   0: nop (prolog)
        //   1: b.eq word 6 (+20B, skips first interior panic)
        //   2..6: interior panic #1 (`adrp x0; add x0; bl panic; brk #1`)
        //   6: b.eq word 11 (+20B, skips second interior panic)
        //   7..11: interior panic #2 (`adrp x0; add x0; bl panic; brk #1`)
        //   11: ret
        let b_eq_skip = encode(&A64Inst::BCond { cond: crate::enc::Cond::Eq, offset: 20 });
        let words = [
            nop, b_eq_skip,
            adrp_x0, add_x0, bl_word, brk_1,
            b_eq_skip,
            adrp_x0, add_x0, bl_word, brk_1,
            RET_WORD,
        ];
        let relocs = vec![
            Relocation { offset: 8, symbol: loc_sym, kind: RelocKind::Arm64Page21, addend: 0 },
            Relocation { offset: 12, symbol: loc_sym, kind: RelocKind::Arm64PageOff12, addend: 0 },
            Relocation { offset: 16, symbol: panic_sym, kind: RelocKind::Arm64Call26, addend: 0 },
            Relocation { offset: 28, symbol: loc_sym, kind: RelocKind::Arm64Page21, addend: 0 },
            Relocation { offset: 32, symbol: loc_sym, kind: RelocKind::Arm64PageOff12, addend: 0 },
            Relocation { offset: 36, symbol: panic_sym, kind: RelocKind::Arm64Call26, addend: 0 },
        ];
        let lsda = ItaniumLsda {
            call_sites: vec![
                ItaniumCallSite { start: 0, length: 8, landing_pad: 44, action: 0 },
                ItaniumCallSite { start: 8, length: 40, landing_pad: 0, action: 0 },
            ],
            actions: Vec::new(),
            type_table: Vec::new(),
            filter_table: Vec::new(),
        };
        let mk_fn = |id: u32| CompiledFunction {
            func: FuncId::new(id),
            bytes: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            relocs: relocs.clone(),
            align: 4,
            unwind: UnwindRecord::MachoCompact {
                encoding: UNWIND_ARM64_MODE_FRAME,
                fallback_cfi: None,
                lsda: Some(lsda.clone()),
                personality: None,
            },
            inst_offsets: vec![(1, 0), (2, 12), (3, 44)],
        };
        let mut funcs = vec![mk_fn(0), mk_fn(1)];
        let metas = vec![
            OutlineFuncMeta {
                code_end: 48,
                prolog_end: 4,
                ..OutlineFuncMeta::default()
            };
            2
        ];
        let mut next_sym = 500u32;
        let out = outline_module_cold_tails(&mut funcs, &metas, ObjectFormat::MachO, &mut next_sym, 0);
        // 2 funcs x 2 identical 4-inst interior sites = 4 sites -> deduplicated to 1 stub!
        assert_eq!(out.len(), 1, "expected 1 shared interior cold stub");
        assert_eq!(out[0].bytes.len(), 24, "8B frame prologue + 16B body");
        for cf in &funcs {
            // Each function shrinks from 12 words (48B) to 6 words (24B):
            // 0:nop, 1:b.eq ->3 (+8B), 2:bl stub, 3:b.eq ->5 (+8B), 4:bl stub, 5:ret
            // (trailing `brk #1` omitted at interior `bl __wz_out_*` sites while LR < code_end).
            assert_eq!(cf.bytes.len(), 24);
            let ws = words_of(&cf.bytes).unwrap();
            assert_eq!(ws[1], encode(&A64Inst::BCond { cond: crate::enc::Cond::Eq, offset: 8 }));
            assert_eq!(ws[2], encode(&A64Inst::Bl { offset: 0 }));
            assert_eq!(ws[3], encode(&A64Inst::BCond { cond: crate::enc::Cond::Eq, offset: 8 }));
            assert_eq!(ws[4], encode(&A64Inst::Bl { offset: 0 }));
            assert_eq!(ws[5], RET_WORD);
            assert_eq!(cf.relocs.len(), 2);
            assert_eq!(cf.relocs[0].offset, 8);
            assert_eq!(cf.relocs[1].offset, 16);
            assert_eq!(cf.inst_offsets, vec![(1, 0), (2, 8), (3, 20)]);
            if let UnwindRecord::MachoCompact { lsda: Some(l), .. } = &cf.unwind {
                assert_eq!(l.call_sites[0].landing_pad, 20);
                assert_eq!(l.call_sites[1].start, 8);
                assert_eq!(l.call_sites[1].length, 16);
            } else {
                panic!("expected MachoCompact LSDA");
            }
        }

        // Negative guard: landing pad strictly inside interior panic site blocks outlining.
        let bad_lsda = ItaniumLsda {
            call_sites: vec![
                ItaniumCallSite { start: 0, length: 8, landing_pad: 12, action: 0 },
                ItaniumCallSite { start: 8, length: 40, landing_pad: 0, action: 0 },
            ],
            actions: Vec::new(),
            type_table: Vec::new(),
            filter_table: Vec::new(),
        };
        let mut bad_funcs: Vec<CompiledFunction> = (0..2)
            .map(|id| {
                let mut f = mk_fn(id);
                f.unwind = UnwindRecord::MachoCompact {
                    encoding: UNWIND_ARM64_MODE_FRAME,
                    fallback_cfi: None,
                    lsda: Some(bad_lsda.clone()),
                    personality: None,
                };
                f
            })
            .collect();
        assert!(
            outline_module_cold_tails(&mut bad_funcs, &metas, ObjectFormat::MachO, &mut next_sym, 0)
                .is_empty(),
            "landing pad inside interior panic slice must block outlining"
        );

        // Negative guard: unrelocated `adr` anywhere in function blocks interior compaction.
        let mut adr_words = words;
        adr_words[0] = encode(&A64Inst::Adr { rd: Gpr::new(1), offset: 4 });
        let mut adr_funcs: Vec<CompiledFunction> = (0..2)
            .map(|id| {
                let mut f = mk_fn(id);
                f.bytes = adr_words.iter().flat_map(|w| w.to_le_bytes()).collect();
                f
            })
            .collect();
        assert!(
            outline_module_cold_tails(&mut adr_funcs, &metas, ObjectFormat::MachO, &mut next_sym, 0)
                .is_empty(),
            "unrelocated adr must block interior compaction"
        );
    }

    #[test]
    fn cold_tails_outlines_trapless_noreturn_panic_and_lp_nonzero_and_after_jump_table() {
        use wz_obj::{ItaniumCallSite, ItaniumLsda};

        let nop = encode(&A64Inst::Nop);
        let adrp_x0 = encode(&A64Inst::Adrp {
            rd: Gpr::new(0),
            pages: 0,
        });
        let add_x0 = encode(&A64Inst::add_imm(
            crate::enc::AddSubOp::Add,
            Size::X,
            Gpr::new(0),
            Gpr::new(0),
            0,
        ));
        let bl_word = 0x9400_0000u32;
        let brk_1 = encode(&A64Inst::Brk { imm: 1 });
        let panic_sym = ObjSymbolId(50);
        let unknown_sym = ObjSymbolId(51);
        let loc_sym = ObjSymbolId(77);
        let mut noreturn_syms = HashSet::new();
        noreturn_syms.insert(panic_sym.0);

        // 1. Mix of trapless `bl <noreturn>` (3 words -> 1 word) and trapped `bl <noreturn>; brk #1`
        //    (4 words -> 2 words) inside a SINGLE `lp != 0, action == 1` LSDA call-site range.
        let b_eq_3 = encode(&A64Inst::BCond {
            cond: crate::enc::Cond::Eq,
            offset: 16,
        });
        let b_eq_4 = encode(&A64Inst::BCond {
            cond: crate::enc::Cond::Eq,
            offset: 20,
        });
        let words = [
            nop, b_eq_3, adrp_x0, add_x0, bl_word, // 2..5 (trapless, 3 words)
            b_eq_4, adrp_x0, add_x0, bl_word, brk_1, // 6..10 (trapped, 4 words)
            RET_WORD, // 10 (byte 40)
        ];
        let relocs = vec![
            Relocation { offset: 8, symbol: loc_sym, kind: RelocKind::Arm64Page21, addend: 0 },
            Relocation { offset: 12, symbol: loc_sym, kind: RelocKind::Arm64PageOff12, addend: 0 },
            Relocation { offset: 16, symbol: panic_sym, kind: RelocKind::Arm64Call26, addend: 0 },
            Relocation { offset: 24, symbol: loc_sym, kind: RelocKind::Arm64Page21, addend: 0 },
            Relocation { offset: 28, symbol: loc_sym, kind: RelocKind::Arm64PageOff12, addend: 0 },
            Relocation { offset: 32, symbol: panic_sym, kind: RelocKind::Arm64Call26, addend: 0 },
        ];
        let lsda = ItaniumLsda {
            call_sites: vec![ItaniumCallSite {
                start: 0,
                length: 44,
                landing_pad: 40,
                action: 1,
            }],
            actions: Vec::new(),
            type_table: Vec::new(),
            filter_table: Vec::new(),
        };
        let mk_fn = |id: u32, ws: &[u32], rs: Vec<Relocation>, l: Option<ItaniumLsda>| CompiledFunction {
            func: FuncId::new(id),
            bytes: ws.iter().flat_map(|w| w.to_le_bytes()).collect(),
            relocs: rs,
            align: 4,
            unwind: UnwindRecord::MachoCompact {
                encoding: UNWIND_ARM64_MODE_FRAME,
                fallback_cfi: None,
                lsda: l,
                personality: None,
            },
            inst_offsets: vec![(1, 0), (2, 16), (3, 40)]
                .into_iter()
                .filter(|&(_, off)| (off as usize) <= ws.len() * 4)
                .collect(),
        };
        let mut funcs = vec![
            mk_fn(0, &words, relocs.clone(), Some(lsda.clone())),
            mk_fn(1, &words, relocs.clone(), Some(lsda.clone())),
        ];
        let metas = vec![
            OutlineFuncMeta {
                code_end: 44,
                prolog_end: 4,
                ..OutlineFuncMeta::default()
            };
            2
        ];
        let mut next_sym = 700u32;
        let out = outline_module_cold_tails_with_noreturn(
            &mut funcs,
            &metas,
            ObjectFormat::MachO,
            &mut next_sym,
            0,
            &noreturn_syms,
        );
        assert_eq!(out.len(), 1, "trapless and trapped panic sites must share 1 stub");
        assert_eq!(out[0].bytes.len(), 24, "8B frame prolog + 16B (adrp; add; bl; brk #1)");
        for cf in &funcs {
            // 0:nop, 1:b.eq->3, 2:bl stub, 3:b.eq->5, 4:bl stub, 5:ret = 6 words (24B)
            assert_eq!(cf.bytes.len(), 24);
            let ws = words_of(&cf.bytes).unwrap();
            assert_eq!(ws[2], encode(&A64Inst::Bl { offset: 0 }));
            assert_eq!(ws[4], encode(&A64Inst::Bl { offset: 0 }));
            assert_eq!(ws[5], RET_WORD);
            if let UnwindRecord::MachoCompact { lsda: Some(l), .. } = &cf.unwind {
                assert_eq!(l.call_sites[0].start, 0);
                assert_eq!(l.call_sites[0].length, 24);
                assert_eq!(l.call_sites[0].landing_pad, 20);
                assert_eq!(l.call_sites[0].action, 1);
            } else {
                panic!("expected MachoCompact LSDA");
            }
        }

        // 2. Non-noreturn `bl <unknown_sym>` without trailing `brk #1` must NOT be outlined.
        let mut unk_relocs = relocs.clone();
        unk_relocs[2].symbol = unknown_sym;
        unk_relocs[5].symbol = unknown_sym;
        let mut unk_funcs = vec![
            mk_fn(0, &words, unk_relocs.clone(), Some(lsda.clone())),
            mk_fn(1, &words, unk_relocs.clone(), Some(lsda.clone())),
        ];
        // Note: word 6..10 still has brk #1 (2 sites * 8 = 16 <= 24 stub cost -> unprofitable).
        assert!(
            outline_module_cold_tails_with_noreturn(
                &mut unk_funcs,
                &metas,
                ObjectFormat::MachO,
                &mut next_sym,
                0,
                &noreturn_syms,
            )
            .is_empty(),
            "trapless call to unknown non-noreturn symbol must not be outlined"
        );

        // 3. Function with jump table metadata: site strictly AFTER jump table & targets outlines.
        let adr_x16 = encode(&A64Inst::Adr { rd: Gpr::new(16), offset: 8 });
        let jt_words = [
            nop, adr_x16, nop, 0u32, // word 3 is jump-table data (byte 12..16)
            nop, // word 4 is pc_rel_target (byte 16)
            adrp_x0, add_x0, bl_word, brk_1, // 5..9 (after table & target)
            adrp_x0, add_x0, bl_word, brk_1, // 9..13
            RET_WORD,
        ];
        let jt_relocs = vec![
            Relocation { offset: 20, symbol: loc_sym, kind: RelocKind::Arm64Page21, addend: 0 },
            Relocation { offset: 24, symbol: loc_sym, kind: RelocKind::Arm64PageOff12, addend: 0 },
            Relocation { offset: 28, symbol: panic_sym, kind: RelocKind::Arm64Call26, addend: 0 },
            Relocation { offset: 36, symbol: loc_sym, kind: RelocKind::Arm64Page21, addend: 0 },
            Relocation { offset: 40, symbol: loc_sym, kind: RelocKind::Arm64PageOff12, addend: 0 },
            Relocation { offset: 44, symbol: panic_sym, kind: RelocKind::Arm64Call26, addend: 0 },
        ];
        let mut jt_funcs = vec![
            mk_fn(0, &jt_words, jt_relocs.clone(), None),
            mk_fn(1, &jt_words, jt_relocs.clone(), None),
        ];
        let jt_metas = vec![
            OutlineFuncMeta {
                code_end: 56,
                prolog_end: 4,
                has_jump_table: true,
                non_code_ranges: vec![(12, 16)],
                pc_rel_targets: vec![16],
                ..OutlineFuncMeta::default()
            };
            2
        ];
        let jt_out = outline_module_cold_tails_with_noreturn(
            &mut jt_funcs,
            &jt_metas,
            ObjectFormat::MachO,
            &mut next_sym,
            0,
            &noreturn_syms,
        );
        assert_eq!(jt_out.len(), 1, "interior panic strictly after jump table must outline");
        assert_eq!(jt_funcs[0].bytes.len(), 32, "5 prefix words + 2*bl + ret = 8 words");

        // 4. `has_out_args = true` allows interior outlining when callee is in `no_stack_arg_syms`
        //    and tail has no SP-relative loads/stores; also verifies 3-inst interior sites outline
        //    at `min_sites = 3` (saving 3*(12-4) - 20 = 4B).
        let mov_x0_1 = encode(&A64Inst::MovWide {
            op: crate::enc::MovWideOp::Movz,
            size: Size::X,
            rd: Gpr::new(0),
            imm16: 1,
            shift: 0,
        });
        let site3_words = [
            nop,
            mov_x0_1,
            bl_word,
            brk_1, // words 1..4 (3-inst trapped interior site)
            RET_WORD,
        ];
        let site3_relocs = vec![Relocation {
            offset: 8,
            symbol: panic_sym,
            kind: RelocKind::Arm64Call26,
            addend: 0,
        }];
        let mut no_stack_args = HashSet::new();
        no_stack_args.insert(panic_sym.0);
        let mut outarg3_funcs: Vec<CompiledFunction> = (0..3)
            .map(|id| mk_fn(id, &site3_words, site3_relocs.clone(), None))
            .collect();
        let outarg3_metas = vec![
            OutlineFuncMeta {
                code_end: 20,
                prolog_end: 4,
                has_out_args: true,
                ..OutlineFuncMeta::default()
            };
            3
        ];
        let outarg3_out = outline_module_cold_tails_with_syms(
            &mut outarg3_funcs,
            &outarg3_metas,
            ObjectFormat::MachO,
            &mut next_sym,
            0,
            &noreturn_syms,
            &no_stack_args,
        );
        assert_eq!(outarg3_out.len(), 1, "3-inst interior panic in has_out_args fn must outline at 3 sites");
        for cf in &outarg3_funcs {
            let ws = words_of(&cf.bytes).unwrap();
            assert_eq!(ws.len(), 3, "nop; bl stub; ret (no interior brk #1)");
            assert_eq!(ws[1], encode(&A64Inst::Bl { offset: 0 }));
            assert_eq!(ws[2], RET_WORD);
        }

        // Negative guard: `has_out_args = true` rejects callee NOT in `no_stack_arg_syms`.
        let mut blocked_funcs: Vec<CompiledFunction> = (0..3)
            .map(|id| mk_fn(id, &site3_words, site3_relocs.clone(), None))
            .collect();
        let empty_no_stack: HashSet<u32> = HashSet::new();
        assert!(
            outline_module_cold_tails_with_syms(
                &mut blocked_funcs,
                &outarg3_metas,
                ObjectFormat::MachO,
                &mut next_sym,
                0,
                &noreturn_syms,
                &empty_no_stack,
            )
            .is_empty(),
            "has_out_args caller must reject callee not proven stack-arg-free"
        );

        // 5. Trailing `is_noreturn` (`...; bl sym; brk #1`) aligns with interior outlining:
        //    allowed when `has_out_args = true` and callee is in `no_stack_arg_syms`, rejected otherwise.
        //    4 sites of a 4-inst tail (16B -> 8B replacement): gross 32B > stub cost (16B + 8B = 24B).
        let trailing_words = [nop, mov_x0_1, mov_x0_1, bl_word, brk_1];
        let trailing_relocs = vec![Relocation {
            offset: 12,
            symbol: panic_sym,
            kind: RelocKind::Arm64Call26,
            addend: 0,
        }];
        let mut trailing_ok: Vec<CompiledFunction> = (0..4)
            .map(|id| mk_fn(id, &trailing_words, trailing_relocs.clone(), None))
            .collect();
        let trailing_metas = vec![
            OutlineFuncMeta {
                code_end: 20,
                prolog_end: 4,
                has_out_args: true,
                ..OutlineFuncMeta::default()
            };
            4
        ];
        let trailing_out = outline_module_cold_tails_with_syms(
            &mut trailing_ok,
            &trailing_metas,
            ObjectFormat::MachO,
            &mut next_sym,
            0,
            &noreturn_syms,
            &no_stack_args,
        );
        assert_eq!(
            trailing_out.len(),
            1,
            "trailing noreturn tail in has_out_args fn must outline when callee has no stack args"
        );
        let mut trailing_blocked: Vec<CompiledFunction> = (0..4)
            .map(|id| mk_fn(id, &trailing_words, trailing_relocs.clone(), None))
            .collect();
        assert!(
            outline_module_cold_tails_with_syms(
                &mut trailing_blocked,
                &trailing_metas,
                ObjectFormat::MachO,
                &mut next_sym,
                0,
                &noreturn_syms,
                &empty_no_stack,
            )
            .is_empty(),
            "trailing noreturn tail in has_out_args fn must reject callee not proven stack-arg-free"
        );
    }
}
