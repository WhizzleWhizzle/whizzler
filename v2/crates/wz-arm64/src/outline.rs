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

#[path = "outline_compact.rs"]
mod outline_compact;

/// Returns `true` when `unwind` belongs to a framed (`stp x29, x30; mov x29, sp`)
/// outlined stub rather than a frameless tail-jump stub.
pub fn is_framed_outlined_unwind(unwind: &UnwindRecord) -> bool {
    match unwind {
        UnwindRecord::MachoCompact { encoding, .. } => *encoding == UNWIND_ARM64_MODE_FRAME,
        UnwindRecord::DwarfCfi { cfi_ops, .. } => !cfi_ops.is_empty(),
        _ => false,
    }
}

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
        ObjectFormat::Coff | ObjectFormat::Wasm => {
            unreachable!("framed_bl stubs are only emitted on Mach-O/ELF")
        }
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
pub(crate) fn written_gpr_mask(w: u32) -> u32 {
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

pub(super) fn branch26_kind(format: ObjectFormat) -> RelocKind {
    match format {
        ObjectFormat::Coff => RelocKind::CoffArm64Branch26,
        ObjectFormat::MachO | ObjectFormat::Elf | ObjectFormat::Wasm => RelocKind::Arm64Branch26,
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
    pub is_cold: bool,
    /// Byte ranges `[start, end)` of in-function non-code data (jump tables, literal pools,
    /// raw data blobs, `Abs64` slots). Candidate cuts overlapping any range are rejected.
    pub non_code_ranges: Vec<(u32, u32)>,
    /// Resolved byte offsets of intra-function PC-relative label anchors (jump-table targets
    /// and `adr` targets). Candidate cuts strictly before any target are rejected.
    pub pc_rel_targets: Vec<u32>,
    /// Shrink-wrap PC ranges (`slow_prolog_offset`, `ret_bb_range`, `slow_epilog_ranges`)
    /// when `has_shrink_wrap` is true.
    pub shrink_wrap: Option<crate::unwind::ShrinkWrapOffsets>,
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
pub(crate) fn decode_internal_branch_target(w: u32, idx: usize) -> Option<isize> {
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
            | RelocKind::Arm64TlsGdPage21
            | RelocKind::Arm64TlsGdPageOff12
            | RelocKind::Arm64TlsGdAddLo12
            | RelocKind::Arm64TlsGdCall
            | RelocKind::Arm64TlsIePage21
            | RelocKind::Arm64TlsIePageOff12
            | RelocKind::Arm64TlsLeHi12
            | RelocKind::Arm64TlsLeLo12
            | RelocKind::CoffArm64SecRelHigh12A
            | RelocKind::CoffArm64SecRelLow12A
    )
}

pub(super) fn reencode_internal_branch(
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
    sorted_lps.get(lp_pos).is_none_or(|&lp| lp >= end_byte)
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
        }
        | UnwindRecord::CoffGccSeh { lsda: None, .. } => Some(0),
        UnwindRecord::WinArm64Unwind {
            seh_func_info: Some(_),
            ..
        }
        | UnwindRecord::Win64Unwind {
            seh_func_info: Some(_),
            ..
        }
        | UnwindRecord::CoffGccSeh { lsda: Some(_), .. } => None,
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
        ObjectFormat::Wasm => unreachable!("wz-arm64 does not emit Wasm objects"),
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
        let code_end_bytes = meta.code_end as usize;
        // Never rewrite functions with invalid code_end or jump tables / literal pools
        // missing range metadata (e.g. soft-flushed pools without `non_code_ranges`).
        if code_end_bytes > cf.bytes.len()
            || !code_end_bytes.is_multiple_of(4)
            || ((meta.has_jump_table || meta.has_literal_pool) && meta.non_code_ranges.is_empty())
        {
            continue;
        }
        // Shrink-wrapped functions are eligible for unwind-safe framed `bl` cold outlining
        // on Mach-O/ELF inside `slow_bb`'s verified active frame region.
        let sw_info = if meta.has_shrink_wrap {
            if !matches!(format, ObjectFormat::MachO | ObjectFormat::Elf) {
                continue;
            }
            let Some(info) = outline_compact::analyze_shrink_wrap_cfi(
                &cf.unwind,
                meta.code_end,
                meta.shrink_wrap.as_ref(),
            ) else {
                continue;
            };
            Some(info)
        } else {
            None
        };
        let Some(words) = words_of(&cf.bytes[..code_end_bytes]) else {
            continue;
        };
        let n = words.len();
        if n <= MIN_TAIL_INSTS {
            continue;
        }
        let has_trailing_pool = code_end_bytes < cf.bytes.len();

        // Index relocations per word once in `O(n + relocs.len())` (`usize::MAX` = multi-reloc).
        let mut reloc_by_word: Vec<Option<usize>> = vec![None; n];
        let mut all_relocs_aligned_and_shiftable = true;
        let mut has_trailing_reloc = false;
        for (ri, r) in cf.relocs.iter().enumerate() {
            if (r.offset as usize) >= code_end_bytes {
                has_trailing_reloc = true;
                all_relocs_aligned_and_shiftable = false;
                continue;
            }
            if r.offset % 4 != 0 {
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
        if has_trailing_pool && has_trailing_reloc {
            continue;
        }

        let cfi_min_cut = if let Some(ref sw) = sw_info {
            sw.prolog_cfi_end as usize
        } else {
            unwind_cfi_max_pc(&cf.unwind) as usize
        };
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
                    && let Some(tgt) =
                        outline_compact::decode_pc_rel_target(w, idx, cf.bytes.len())
                {
                    if tgt.target_byte < code_end_bytes {
                        // In-code target (jump table or mid-function pool): never compact before it.
                        last_unrelocated_pc_rel_cut =
                            last_unrelocated_pc_rel_cut.max(idx + 1).max(tgt.end_byte.div_ceil(4));
                    }
                    // Trailing literal pool target (`>= code_end_bytes`): compaction shifts
                    // the pool verbatim and re-encodes this instruction accurately.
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
        // When a trailing literal pool sits after `code_end`, require clean PC-rel/branch/reloc
        // invariants so compaction can shift and re-encode trailing literal loads safely.
        let trailing_pool_compact_ok =
            !has_trailing_pool || (!bad_unrelocated_ref && !bad_internal_branch && all_relocs_aligned_and_shiftable);
        if trailing_pool_compact_ok
            && let Some(lsda_min_cut) = lsda_min_cut_bytes(&cf.unwind, meta.code_end, cold_tails_only)
        {
            let is_epilogue =
                sw_info.is_none() && (!cold_tails_only || meta.is_cold) && words[n - 1] == RET_WORD;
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
                && ((!cold_tails_only && sw_info.is_none())
                    || (matches!(format, ObjectFormat::MachO | ObjectFormat::Elf)
                        && (!meta.has_out_args || is_noreturn_bl_no_stack_args)));
            let is_trap_tail = sw_info.is_none()
                && cold_tails_only
                && !is_noreturn
                && !ends_with_bl_trap
                && is_noreturn_trap(words[n - 1]);
            let framed_bl = (cold_tails_only || sw_info.is_some()) && is_noreturn;
            let coff_epil_blocked = format == ObjectFormat::Coff
                && is_epilogue
                && matches!(
                    &cf.unwind,
                    UnwindRecord::WinArm64Unwind {
                        packed_or_xdata: WinArm64UnwindData::Extended { epilog_scopes, .. },
                        ..
                    }
                    | UnwindRecord::CoffGccSeh {
                        base: wz_obj::CoffGccUnwindBase::WinArm64(
                            WinArm64UnwindData::Extended { epilog_scopes, .. },
                        ),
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
                    }
                    | UnwindRecord::CoffGccSeh {
                        base:
                            wz_obj::CoffGccUnwindBase::WinArm64(WinArm64UnwindData::Extended {
                                ref epilog_scopes,
                                ..
                            }),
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
                        let cut_byte = (cut * 4) as u32;
                        if let Some(ref sw) = sw_info
                            && !sw.is_range_active(cut_byte, meta.code_end)
                        {
                            continue;
                        }
                        if !page_pairs_valid(&words, &cf.relocs, &reloc_by_word, cut, n) {
                            continue;
                        }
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
        let allow_interior = (cold_tails_only || sw_info.is_some())
            && matches!(format, ObjectFormat::MachO | ObjectFormat::Elf)
            && !bad_unrelocated_ref
            && all_relocs_aligned_and_shiftable
            && !bad_internal_branch
            && !matches!(
                cf.unwind,
                UnwindRecord::WinArm64Unwind {
                    seh_func_info: Some(_),
                    ..
                }
                | UnwindRecord::Win64Unwind {
                    seh_func_info: Some(_),
                    ..
                }
                | UnwindRecord::CoffGccSeh { lsda: Some(_), .. }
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
                    && (!is_noreturn_trap(words[end]) || has_incoming_branch[end])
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
                    if let Some(ref sw) = sw_info
                        && !sw.is_range_active(cut_byte, end_byte)
                    {
                        continue;
                    }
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
        let meta = &metas[fi];
        let code_end_bytes = meta.code_end as usize;
        let Some(words) = words_of(&cf.bytes[..code_end_bytes]) else {
            continue;
        };
        let n = words.len();
        // Fast path: single trailing tail edit with no trailing literal pool and no shrink-wrap CFI.
        if edits.len() == 1
            && edits[0].1 == n
            && code_end_bytes == cf.bytes.len()
            && !meta.has_shrink_wrap
        {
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

        // General compaction path for interior, multi-site, trailing-pool, or shrink-wrap edits.
        let _ = outline_compact::compact_function(
            cf, meta, &words, edits, format, bl_word, brk_word, b_word,
        );
    }

    outlined
}

#[cfg(test)]
#[path = "outline_tests.rs"]
mod tests;
