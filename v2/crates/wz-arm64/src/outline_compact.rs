//! Compaction, trailing literal-pool PC-relative re-encoding, and shrink-wrap
//! DWARF CFI analysis/remapping helpers for AArch64 post-emission outlining.

use wz_obj::{CfiOp, ObjSymbolId, RelocKind, Relocation, UnwindRecord};
use wz_target::ObjectFormat;

use crate::CompiledFunction;
use crate::enc::SymRef;
use crate::outline::{OutlineFuncMeta, branch26_kind, reencode_internal_branch};
use crate::unwind::ShrinkWrapOffsets;

const NOP_WORD: u32 = 0xD503_201F;

/// Decoded target of an unrelocated AArch64 `adr` or `ldr (literal)` instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PcRelTarget {
    pub target_byte: usize,
    pub end_byte: usize,
    pub req_align: usize,
    pub is_adr: bool,
}

#[inline]
fn sign_ext(val: u32, bits: u32) -> isize {
    let shift = 32 - bits;
    (((val << shift) as i32) >> shift) as isize
}

/// Decodes an unrelocated `adr` or `ldr (literal)` (int/FP/SIMD) instruction at
/// word `idx` against `total_len` total function bytes. Fails closed (`None`) on
/// unrelocated `adrp` or out-of-bounds targets.
pub(super) fn decode_pc_rel_target(w: u32, idx: usize, total_len: usize) -> Option<PcRelTarget> {
    if (w & 0x9F00_0000) == 0x1000_0000 {
        // `adr` (21-bit signed byte offset).
        let immhi = (w >> 5) & 0x7_FFFF;
        let immlo = (w >> 29) & 3;
        let off_bytes = sign_ext((immhi << 2) | immlo, 21);
        let tgt_byte = (idx as isize) * 4 + off_bytes;
        if tgt_byte < 0 || (tgt_byte as usize) >= total_len {
            return None;
        }
        let tb = tgt_byte as usize;
        return Some(PcRelTarget {
            target_byte: tb,
            end_byte: (tb + 1).min(total_len),
            req_align: 4,
            is_adr: true,
        });
    }
    if (w & 0x3B00_0000) == 0x1800_0000 {
        // `ldr (literal)` int/FP/SIMD (19-bit signed word offset; 4B/8B/16B).
        let off_words = sign_ext((w >> 5) & 0x7_FFFF, 19);
        let tgt_word = idx as isize + off_words;
        if tgt_word < 0 {
            return None;
        }
        let is_vec = (w & 0x0400_0000) != 0;
        let opc = (w >> 30) & 3;
        let span_bytes = if is_vec {
            match opc {
                0 => 4,
                1 => 8,
                2 => 16,
                _ => return None,
            }
        } else {
            match opc {
                0 | 2 => 4,
                1 => 8,
                _ => return None,
            }
        };
        let tgt_byte = (tgt_word as usize).checked_mul(4)?;
        let end_byte = tgt_byte.checked_add(span_bytes)?;
        if end_byte > total_len {
            return None;
        }
        return Some(PcRelTarget {
            target_byte: tgt_byte,
            end_byte,
            req_align: span_bytes,
            is_adr: false,
        });
    }
    None
}

fn reencode_trailing_pc_rel(
    w: u32,
    old_src_word: usize,
    new_src_word: usize,
    total_len: usize,
    old_code_end: usize,
    pool_shift_bytes: isize,
) -> Option<u32> {
    let tgt = decode_pc_rel_target(w, old_src_word, total_len)?;
    if tgt.target_byte < old_code_end {
        return Some(w);
    }
    let new_tgt_byte = tgt.target_byte as isize + pool_shift_bytes;
    let new_disp_bytes = new_tgt_byte - (new_src_word as isize) * 4;
    if tgt.is_adr {
        if !(-(1isize << 20)..(1isize << 20)).contains(&new_disp_bytes) {
            return None;
        }
        let imm = (new_disp_bytes as u32) & 0x1F_FFFF;
        let immlo = imm & 3;
        let immhi = (imm >> 2) & 0x7_FFFF;
        Some((w & !((0x3 << 29) | (0x7_FFFF << 5))) | (immlo << 29) | (immhi << 5))
    } else {
        if new_disp_bytes % 4 != 0 {
            return None;
        }
        let new_disp_words = new_disp_bytes / 4;
        if !(-(1isize << 18)..(1isize << 18)).contains(&new_disp_words) {
            return None;
        }
        Some((w & !(0x7_FFFF << 5)) | (((new_disp_words as u32) & 0x7_FFFF) << 5))
    }
}

/// Verified active-frame region summary for a shrink-wrapped function.
pub(super) struct ShrinkWrapActiveInfo {
    /// Byte offset where `slow_bb`'s prologue CFI completes and the frame is active.
    pub prolog_cfi_end: u32,
    /// Inactive-frame byte ranges `[start, end)` (`unframed_ranges`, `slow_epilog_ranges`,
    /// and every CFI `RememberState .. RestoreState` window).
    excluded_ranges: Vec<(u32, u32)>,
}

impl ShrinkWrapActiveInfo {
    #[inline]
    pub(super) fn is_range_active(&self, start: u32, end: u32) -> bool {
        start >= self.prolog_cfi_end
            && self
                .excluded_ranges
                .iter()
                .all(|&(es, ee)| end <= es || start >= ee)
    }
}

/// Validates a shrink-wrapped function's DWARF CFI program and extracts its active
/// `slow_bb` region (`>= prolog_cfi_end`, outside `unframed_ranges` and `slow_epilog_ranges`).
/// Fails closed (`None`) on any malformed, nested, or unexpected CFI sequence.
pub(super) fn analyze_shrink_wrap_cfi(
    unwind: &UnwindRecord,
    code_end: u32,
    meta_sw: Option<&ShrinkWrapOffsets>,
) -> Option<ShrinkWrapActiveInfo> {
    let cfi_ops = match unwind {
        UnwindRecord::DwarfCfi { cfi_ops, .. } => cfi_ops.as_slice(),
        UnwindRecord::MachoCompact {
            fallback_cfi: Some(cfi_ops),
            ..
        } => cfi_ops.as_slice(),
        _ => return None,
    };

    let mut pc = 0u32;
    let mut depth = 0u32;
    let mut win_start = 0u32;
    let mut seen_remember = false;
    let mut seen_fp_cfa = false;
    let mut prolog_cfi_end = 0u32;
    let mut excluded_ranges: Vec<(u32, u32)> = Vec::new();

    for op in cfi_ops {
        match *op {
            CfiOp::AdvanceLoc(d) => {
                if d % 4 != 0 {
                    return None;
                }
                pc = pc.checked_add(d)?;
                if pc > code_end {
                    return None;
                }
            }
            CfiOp::RememberState => {
                if depth != 0 {
                    return None;
                }
                seen_remember = true;
                depth = 1;
                win_start = pc;
            }
            CfiOp::RestoreState => {
                if depth != 1 {
                    return None;
                }
                depth = 0;
                if pc > win_start {
                    excluded_ranges.push((win_start, pc));
                }
            }
            CfiOp::DefCfa { reg: 29, .. } | CfiOp::DefCfaRegister(29) => {
                if depth == 0 {
                    if seen_remember {
                        return None;
                    }
                    seen_fp_cfa = true;
                    prolog_cfi_end = pc;
                }
            }
            _ => {
                if depth == 0 {
                    if seen_remember {
                        return None;
                    }
                    prolog_cfi_end = pc;
                }
            }
        }
    }

    if depth != 0 || !seen_fp_cfa || prolog_cfi_end == 0 {
        return None;
    }

    if let Some(sw) = meta_sw {
        if prolog_cfi_end < sw.slow_prolog_offset {
            return None;
        }
        for r in &sw.unframed_ranges {
            if r.end > r.start {
                excluded_ranges.push((r.start, r.end));
            }
        }
        for &(es, ee) in &sw.slow_epilog_ranges {
            if ee > es {
                excluded_ranges.push((es, ee));
            }
        }
    }

    Some(ShrinkWrapActiveInfo {
        prolog_cfi_end,
        excluded_ranges,
    })
}

fn remap_cfi_ops(ops: &mut Vec<CfiOp>, byte_remap: impl Fn(u32) -> u32) {
    let mut old_pc = 0u32;
    let mut new_pc = 0u32;
    let mut out = Vec::with_capacity(ops.len());
    for op in ops.drain(..) {
        if let CfiOp::AdvanceLoc(delta) = op {
            old_pc += delta;
            let target_pc = byte_remap(old_pc);
            let new_delta = target_pc.saturating_sub(new_pc);
            if new_delta > 0 {
                out.push(CfiOp::AdvanceLoc(new_delta));
                new_pc = target_pc;
            }
        } else {
            out.push(op);
        }
    }
    *ops = out;
}

/// Compacts `cf` according to sorted, non-overlapping `edits` over `words[0..n]`
/// (`n = meta.code_end / 4`), preserving any trailing literal pool verbatim with
/// exact alignment padding, re-encoding internal branches and trailing `ldr (literal)`
/// / `adr` references, and remapping relocations, LSDA, shrink-wrap CFI `AdvanceLoc`
/// deltas, and debug `inst_offsets`.
///
/// Fail-closed: if any branch or literal-pool PC-relative instruction cannot be
/// re-encoded in range, leaves `cf` untouched and returns `false`.
#[allow(clippy::too_many_arguments)]
pub(super) fn compact_function(
    cf: &mut CompiledFunction,
    meta: &OutlineFuncMeta,
    words: &[u32],
    edits: &[(usize, usize, SymRef, bool, bool)],
    format: ObjectFormat,
    bl_word: u32,
    brk_word: u32,
    b_word: u32,
) -> bool {
    let n = words.len();
    let old_code_end = n * 4;
    let total_len = cf.bytes.len();
    let has_trailing = old_code_end < total_len;

    let mut word_remap = vec![0usize; n + 1];
    let mut orig = 0usize;
    let mut new_w = 0usize;
    for &(cut, end, _, framed_bl, emit_brk) in edits {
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
    for &(rs, re) in &meta.non_code_ranges {
        if (rs as usize) < old_code_end {
            let sw = (rs as usize) / 4;
            let ew = (re as usize).div_ceil(4).min(n);
            for slot in &mut is_non_code[sw.min(n)..ew] {
                *slot = true;
            }
        }
    }

    let in_any_edit = |wi: usize| -> bool {
        edits
            .iter()
            .any(|&(cut, end, _, _, _)| wi >= cut && wi < end)
    };

    let new_code_end = word_remap[n] * 4;
    let (old_data_start, pad_bytes, pool_shift_bytes) = if has_trailing {
        let mut req_align = 4usize;
        let mut min_tgt_byte = usize::MAX;
        let mut saw_trailing_ref = false;
        for (wi, &w) in words.iter().enumerate() {
            if in_any_edit(wi) || has_reloc[wi] || is_non_code[wi] {
                continue;
            }
            if ((w & 0x1F00_0000) == 0x1000_0000 || (w & 0x3B00_0000) == 0x1800_0000)
                && let Some(tgt) = decode_pc_rel_target(w, wi, total_len)
                && tgt.target_byte >= old_code_end
            {
                saw_trailing_ref = true;
                min_tgt_byte = min_tgt_byte.min(tgt.target_byte);
                let align_need = if tgt.is_adr {
                    (cf.align as usize).clamp(4, 16)
                } else {
                    tgt.req_align
                };
                req_align = req_align.max(align_need);
            }
        }
        if !saw_trailing_ref {
            req_align = (cf.align as usize).clamp(4, 16);
        }
        // Strip redundant leading zero padding inserted by `Item::Pool` when all
        // trailing references start at an aligned offset strictly after `old_code_end`.
        let strip_leading_pad = saw_trailing_ref
            && min_tgt_byte > old_code_end
            && min_tgt_byte - old_code_end < req_align
            && min_tgt_byte.is_multiple_of(req_align)
            && cf.bytes[old_code_end..min_tgt_byte].iter().all(|&b| b == 0);
        if strip_leading_pad {
            let pad = (req_align - (new_code_end % req_align)) % req_align;
            let new_pool_start = new_code_end + pad;
            (
                min_tgt_byte,
                pad,
                new_pool_start as isize - min_tgt_byte as isize,
            )
        } else {
            let pad = ((old_code_end % req_align) + req_align - (new_code_end % req_align))
                % req_align;
            let new_pool_start = new_code_end + pad;
            (
                old_code_end,
                pad,
                new_pool_start as isize - old_code_end as isize,
            )
        }
    } else {
        (old_code_end, 0usize, 0isize)
    };

    let trailing_slice = &cf.bytes[old_data_start..];
    let mut new_bytes = Vec::with_capacity(new_code_end + pad_bytes + trailing_slice.len());
    let mut cursor = 0usize;
    let reencode_word = |wi: usize, w: u32| -> Option<u32> {
        if has_reloc[wi] || is_non_code[wi] {
            return Some(w);
        }
        if let Some(br) = reencode_internal_branch(w, wi, word_remap[wi], &word_remap) {
            return Some(br);
        }
        if has_trailing && ((w & 0x1F00_0000) == 0x1000_0000 || (w & 0x3B00_0000) == 0x1800_0000) {
            return reencode_trailing_pc_rel(
                w,
                wi,
                word_remap[wi],
                total_len,
                old_code_end,
                pool_shift_bytes,
            );
        }
        Some(w)
    };

    for &(cut, end, _, framed_bl, emit_brk) in edits {
        for (wi, &w) in words[cursor..cut].iter().enumerate().map(|(k, w)| (cursor + k, w)) {
            let Some(out_w) = reencode_word(wi, w) else {
                return false;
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
    for (wi, &w) in words[cursor..n].iter().enumerate().map(|(k, w)| (cursor + k, w)) {
        let Some(out_w) = reencode_word(wi, w) else {
            return false;
        };
        new_bytes.extend_from_slice(&out_w.to_le_bytes());
    }
    if has_trailing {
        debug_assert!(pad_bytes.is_multiple_of(4));
        for _ in 0..(pad_bytes / 4) {
            new_bytes.extend_from_slice(&NOP_WORD.to_le_bytes());
        }
        new_bytes.extend_from_slice(trailing_slice);
    }

    cf.bytes = new_bytes;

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
    for &(cut, _end, sym, framed_bl, _emit_brk) in edits {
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

    let byte_remap = |off: u32| -> u32 {
        let clamped = (off as usize).min(old_code_end);
        (word_remap[clamped / 4] * 4) as u32
    };
    match &mut cf.unwind {
        UnwindRecord::DwarfCfi {
            cfi_ops,
            lsda,
            ..
        } => {
            if let Some(lsda) = lsda {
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
            if meta.has_shrink_wrap {
                remap_cfi_ops(cfi_ops, byte_remap);
            }
        }
        UnwindRecord::MachoCompact {
            fallback_cfi,
            lsda,
            ..
        } => {
            if let Some(lsda) = lsda {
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
            if meta.has_shrink_wrap
                && let Some(cfi_ops) = fallback_cfi
            {
                remap_cfi_ops(cfi_ops, byte_remap);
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
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::{A64Inst, Gpr, PairMode, PairOp, Size, encode};
    use crate::unwind::UnframedRange;
    use crate::outline::{OutlineFuncMeta, outline_module_cold_tails, outline_module_tails};
    use wz_ir::FuncId;
    use wz_obj::{UNWIND_ARM64_MODE_DWARF, UNWIND_ARM64_MODE_FRAMELESS};

    fn words_of(bytes: &[u8]) -> Vec<u32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    }

    fn encode_ldr_x_lit(rt: u32, word_disp: i32) -> u32 {
        // `ldr Xt, <label>` (opc=01, V=0, imm19)
        0x5800_0000 | (((word_disp as u32) & 0x7_FFFF) << 5) | (rt & 0x1F)
    }

    fn encode_ldr_q_lit(qt: u32, word_disp: i32) -> u32 {
        // `ldr Qt, <label>` (opc=10, V=1, imm19)
        0x9C00_0000 | (((word_disp as u32) & 0x7_FFFF) << 5) | (qt & 0x1F)
    }

    fn encode_adr(rd: u32, byte_disp: i32) -> u32 {
        let imm = (byte_disp as u32) & 0x1F_FFFF;
        0x1000_0000 | ((imm & 3) << 29) | (((imm >> 2) & 0x7_FFFF) << 5) | (rd & 0x1F)
    }

    #[test]
    fn outlines_function_with_trailing_literal_pool_and_reencodes_ldr_literal_and_adr() {
        let mov_x0_7 = encode(&A64Inst::MovWide {
            op: crate::enc::MovWideOp::Movz,
            size: Size::X,
            rd: Gpr::new(0),
            imm16: 7,
            shift: 0,
        });
        let mov_x1_9 = encode(&A64Inst::MovWide {
            op: crate::enc::MovWideOp::Movz,
            size: Size::X,
            rd: Gpr::new(1),
            imm16: 9,
            shift: 0,
        });
        let bl_word = encode(&A64Inst::Bl { offset: 0 });
        let brk_1 = encode(&A64Inst::Brk { imm: 1 });
        let ret_word = encode(&A64Inst::Ret { rn: Gpr::LR });

        // Layout (code_end = 40 = 10 words, 8B leading zero pad at 40..48 for 16B pool):
        //   w0  (0):  nop (prolog)
        //   w1  (4):  ldr q0, [pc, #44]  -> byte 48 (16B literal)
        //   w2  (8):  ldr x2, [pc, #56]  -> byte 64 (8B literal)
        //   w3 (12):  adr x3, #52        -> byte 64 (8B literal)
        //   w4 (16):  mov x0, #7         \
        //   w5 (20):  mov x1, #9          | interior panic site (16B -> 4B bl)
        //   w6 (24):  bl panic_sym        |
        //   w7 (28):  brk #1             /
        //   w8 (32):  nop
        //   w9 (36):  ret
        //   40..48:   8 bytes leading zero pad (from Item::Pool align=16)
        //   48..64:   16B literal (0xAA..0xBF)
        //   64..72:   8B literal  (0x1122334455667788)
        let code_words: [u32; 10] = [
            NOP_WORD,
            encode_ldr_q_lit(0, (48 - 4) / 4),
            encode_ldr_x_lit(2, (64 - 8) / 4),
            encode_adr(3, 64 - 12),
            mov_x0_7,
            mov_x1_9,
            bl_word,
            brk_1,
            NOP_WORD,
            ret_word,
        ];
        let lit16: [u8; 16] = [
            0xAA, 0xAB, 0xAC, 0xAD, 0xAE, 0xAF, 0xB0, 0xB1, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7,
            0xB8, 0xB9,
        ];
        let lit8: [u8; 8] = 0x1122_3344_5566_7788u64.to_le_bytes();
        let mut bytes: Vec<u8> = code_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        bytes.extend_from_slice(&[0u8; 8]); // 40..48 alignment pad
        bytes.extend_from_slice(&lit16); // 48..64
        bytes.extend_from_slice(&lit8); // 64..72
        assert_eq!(bytes.len(), 72);

        let mk_fn = |id: u32| CompiledFunction {
            func: FuncId::new(id),
            bytes: bytes.clone(),
            relocs: vec![Relocation {
                offset: 24,
                symbol: ObjSymbolId(50),
                kind: RelocKind::Arm64Call26,
                addend: 0,
            }],
            align: 16,
            unwind: UnwindRecord::MachoCompact {
                encoding: UNWIND_ARM64_MODE_FRAMELESS,
                fallback_cfi: None,
                lsda: None,
                personality: None,
            },
            inst_offsets: Vec::new(),
        };

        let mut funcs = vec![mk_fn(0), mk_fn(1), mk_fn(2), mk_fn(3)];
        let metas = vec![
            OutlineFuncMeta {
                code_end: 40,
                prolog_end: 4,
                has_literal_pool: true,
                non_code_ranges: vec![(40, 72)],
                ..OutlineFuncMeta::default()
            };
            4
        ];

        let mut next_sym = 300u32;
        let outlined =
            outline_module_cold_tails(&mut funcs, &metas, ObjectFormat::MachO, &mut next_sym, 0);
        assert_eq!(outlined.len(), 1, "expected 1 shared stub from trailing-pool funcs");

        for cf in &funcs {
            // Code shrank from 40B to 28B (7 words); padded by 4B NOP to 32B (16B-aligned!);
            // followed by 24B literal pool -> 56B total (down from 72B!).
            assert_eq!(cf.bytes.len(), 56, "expected 28B code + 4B pad + 24B pool");
            assert_eq!(&cf.bytes[32..48], &lit16, "16B literal must remain 16B-aligned & intact");
            assert_eq!(&cf.bytes[48..56], &lit8, "8B literal must remain 8B-aligned & intact");
            let ws = words_of(&cf.bytes[..32]);
            let q_tgt = decode_pc_rel_target(ws[1], 1, cf.bytes.len()).expect("valid ldr q");
            assert_eq!(q_tgt.target_byte, 32, "ldr q must target shifted 16B literal at 32");
            let x_tgt = decode_pc_rel_target(ws[2], 2, cf.bytes.len()).expect("valid ldr x");
            assert_eq!(x_tgt.target_byte, 48, "ldr x must target shifted 8B literal at 48");
            let adr_tgt = decode_pc_rel_target(ws[3], 3, cf.bytes.len()).expect("valid adr");
            assert_eq!(adr_tgt.target_byte, 48, "adr must target shifted 8B literal at 48");
            assert_eq!(ws[7], NOP_WORD, "alignment pad before trailing pool must be NOP");
        }

        // Also test trailing-tail outlining (`outline_module_tails`) with a trailing pool
        // (no leading pad, 8B pool right at code_end = 24).
        let epil_code: [u32; 6] = [
            NOP_WORD,
            encode_ldr_x_lit(2, (24 - 4) / 4), // word 1 -> byte 24
            mov_x0_7,
            mov_x1_9,
            NOP_WORD,
            ret_word,
        ];
        let mut epil_bytes: Vec<u8> = epil_code.iter().flat_map(|w| w.to_le_bytes()).collect();
        epil_bytes.extend_from_slice(&lit8); // 24..32 (8B aligned)
        let mut epil_funcs: Vec<CompiledFunction> = (0..4)
            .map(|id| CompiledFunction {
                func: FuncId::new(id),
                bytes: epil_bytes.clone(),
                relocs: Vec::new(),
                align: 8,
                unwind: UnwindRecord::MachoCompact {
                    encoding: UNWIND_ARM64_MODE_FRAMELESS,
                    fallback_cfi: None,
                    lsda: None,
                    personality: None,
                },
                inst_offsets: Vec::new(),
            })
            .collect();
        let epil_metas = vec![
            OutlineFuncMeta {
                code_end: 24,
                prolog_end: 4,
                has_literal_pool: true,
                non_code_ranges: vec![(24, 32)],
                ..OutlineFuncMeta::default()
            };
            4
        ];
        let epil_out =
            outline_module_tails(&mut epil_funcs, &epil_metas, ObjectFormat::MachO, &mut next_sym, 0);
        assert_eq!(epil_out.len(), 1);
        for cf in &epil_funcs {
            // Code shrank from 24B to 12B (3 words: nop, ldr x2, b epil) + 4B NOP pad = 16B + 8B lit8 = 24B.
            assert_eq!(cf.bytes.len(), 24);
            assert_eq!(&cf.bytes[16..24], &lit8);
            let ws = words_of(&cf.bytes[..16]);
            let x_tgt = decode_pc_rel_target(ws[1], 1, cf.bytes.len()).expect("valid ldr x");
            assert_eq!(x_tgt.target_byte, 16, "ldr x must point at shifted 8B pool at 16");
        }
    }

    #[test]
    fn outlines_shrink_wrapped_slow_bb_and_remaps_cfi_advance_loc() {
        let stp_fp_lr = encode(&A64Inst::LoadStorePair {
            op: PairOp::StpX,
            rt: Gpr::FP,
            rt2: Gpr::LR,
            rn: Gpr::SP,
            mode: PairMode::PreIndex,
            offset: -16,
        });
        let mov_fp_sp = encode(&A64Inst::mov(Size::X, Gpr::FP, Gpr::SP));
        let stp_x19_x20 = encode(&A64Inst::LoadStorePair {
            op: PairOp::StpX,
            rt: Gpr::new(19),
            rt2: Gpr::new(20),
            rn: Gpr::SP,
            mode: PairMode::PreIndex,
            offset: -16,
        });
        let ldp_x19_x20 = encode(&A64Inst::LoadStorePair {
            op: PairOp::LdpX,
            rt: Gpr::new(19),
            rt2: Gpr::new(20),
            rn: Gpr::SP,
            mode: PairMode::PostIndex,
            offset: 16,
        });
        let ldp_fp_lr = encode(&A64Inst::LoadStorePair {
            op: PairOp::LdpX,
            rt: Gpr::FP,
            rt2: Gpr::LR,
            rn: Gpr::SP,
            mode: PairMode::PostIndex,
            offset: 16,
        });
        let mov_x0_7 = encode(&A64Inst::MovWide {
            op: crate::enc::MovWideOp::Movz,
            size: Size::X,
            rd: Gpr::new(0),
            imm16: 7,
            shift: 0,
        });
        let mov_x1_9 = encode(&A64Inst::MovWide {
            op: crate::enc::MovWideOp::Movz,
            size: Size::X,
            rd: Gpr::new(1),
            imm16: 9,
            shift: 0,
        });
        let mov_x0_0 = encode(&A64Inst::MovWide {
            op: crate::enc::MovWideOp::Movz,
            size: Size::X,
            rd: Gpr::new(0),
            imm16: 0,
            shift: 0,
        });
        let bl_word = encode(&A64Inst::Bl { offset: 0 });
        let brk_1 = encode(&A64Inst::Brk { imm: 1 });
        let ret_word = encode(&A64Inst::Ret { rn: Gpr::LR });
        // `cbz x0, #44` at byte 4 -> target byte 48 (`ret_bb`).
        let cbz_to_ret_bb = 0xB400_0000 | (((44u32 / 4) & 0x7_FFFF) << 5);

        // Layout (56 bytes = 14 words):
        //   0..8:   entry (`nop`, `cbz x0, 48`)
        //   8..20:  slow_bb prologue (`stp fp, lr`, `mov fp, sp`, `stp x19, x20`)
        //   20..36: interior panic inside slow_bb (`mov x0,#7; mov x1,#9; bl panic; brk #1`)
        //   36..48: slow_epilog (`ldp x19,x20; ldp fp,lr; ret`)
        //   48..56: ret_bb (`mov x0,#0; ret`)
        let code_words: [u32; 14] = [
            NOP_WORD,
            cbz_to_ret_bb,
            stp_fp_lr,
            mov_fp_sp,
            stp_x19_x20,
            mov_x0_7,
            mov_x1_9,
            bl_word,
            brk_1,
            ldp_x19_x20,
            ldp_fp_lr,
            ret_word,
            mov_x0_0,
            ret_word,
        ];
        let bytes: Vec<u8> = code_words.iter().flat_map(|w| w.to_le_bytes()).collect();

        let base_cfi = vec![
            CfiOp::AdvanceLoc(8),
            CfiOp::AdvanceLoc(4),
            CfiOp::DefCfaOffset(16),
            CfiOp::Offset { reg: 29, offset: -16 },
            CfiOp::Offset { reg: 30, offset: -8 },
            CfiOp::AdvanceLoc(4),
            CfiOp::DefCfaRegister(29),
            CfiOp::AdvanceLoc(4),
            CfiOp::Offset { reg: 19, offset: -24 },
            CfiOp::Offset { reg: 20, offset: -32 },
            // slow_epilog [36..48) (restore at 44)
            CfiOp::AdvanceLoc(16),
            CfiOp::RememberState,
            CfiOp::AdvanceLoc(8),
            CfiOp::DefCfa { reg: 31, offset: 0 },
            CfiOp::Restore(29),
            CfiOp::Restore(30),
            CfiOp::AdvanceLoc(4),
            CfiOp::RestoreState,
            // ret_bb [48..56)
            CfiOp::RememberState,
            CfiOp::DefCfa { reg: 31, offset: 0 },
            CfiOp::Restore(29),
            CfiOp::Restore(30),
            CfiOp::AdvanceLoc(8),
            CfiOp::RestoreState,
        ];

        for format in [ObjectFormat::MachO, ObjectFormat::Elf] {
            let unwind = match format {
                ObjectFormat::MachO => UnwindRecord::MachoCompact {
                    encoding: UNWIND_ARM64_MODE_DWARF,
                    fallback_cfi: Some(base_cfi.clone()),
                    lsda: None,
                    personality: None,
                },
                ObjectFormat::Elf => UnwindRecord::DwarfCfi {
                    cfi_ops: base_cfi.clone(),
                    lsda: None,
                    personality: None,
                },
                _ => unreachable!(),
            };
            let mut funcs: Vec<CompiledFunction> = (0..4)
                .map(|id| CompiledFunction {
                    func: FuncId::new(id),
                    bytes: bytes.clone(),
                    relocs: vec![Relocation {
                        offset: 28,
                        symbol: ObjSymbolId(77),
                        kind: RelocKind::Arm64Call26,
                        addend: 0,
                    }],
                    align: 4,
                    unwind: unwind.clone(),
                    inst_offsets: vec![(1, 0), (2, 20), (3, 36), (4, 48)],
                })
                .collect();
            let metas = vec![
                OutlineFuncMeta {
                    code_end: 56,
                    prolog_end: 0,
                    has_shrink_wrap: true,
                    shrink_wrap: Some(ShrinkWrapOffsets {
                        slow_prolog_offset: 8,
                        unframed_ranges: vec![UnframedRange::frameless(48, 56)],
                        slow_epilog_ranges: vec![(36, 48)],
                    }),
                    ..OutlineFuncMeta::default()
                };
                4
            ];

            let mut next_sym = 400u32;
            let outlined =
                outline_module_cold_tails(&mut funcs, &metas, format, &mut next_sym, 0);
            assert_eq!(outlined.len(), 1, "{format:?}: expected 1 outlined stub from slow_bb");

            for cf in &funcs {
                // 20..36 (16B) compacted to 4B `bl __wz_out_0` -> 44B total (12B saved).
                assert_eq!(cf.bytes.len(), 44, "{format:?}: shrink-wrapped body must shrink by 12B");
                let ws = words_of(&cf.bytes);
                // `cbz` at word 1 (byte 4) must now branch to byte 36 (`ret_bb`, +32B = +8 words).
                let cbz_disp = sign_ext((ws[1] >> 5) & 0x7_FFFF, 19);
                assert_eq!(1 + cbz_disp, 9, "{format:?}: cbz must target compacted ret_bb at word 9");

                // Verify CFI PCs line up exactly with compacted slow_epilog [24..36) and ret_bb [36..44).
                let ops = match &cf.unwind {
                    UnwindRecord::MachoCompact {
                        fallback_cfi: Some(ops),
                        ..
                    }
                    | UnwindRecord::DwarfCfi { cfi_ops: ops, .. } => ops,
                    other => panic!("unexpected unwind: {other:?}"),
                };
                let mut pc = 0u32;
                let mut remembers = Vec::new();
                let mut restores = Vec::new();
                for op in ops {
                    match *op {
                        CfiOp::AdvanceLoc(d) => pc += d,
                        CfiOp::RememberState => remembers.push(pc),
                        CfiOp::RestoreState => restores.push(pc),
                        _ => {}
                    }
                }
                assert_eq!(remembers, vec![24, 36], "{format:?}: RememberState PCs must shift -12B");
                assert_eq!(restores, vec![36, 44], "{format:?}: RestoreState PCs must shift -12B");
                assert_eq!(cf.inst_offsets, vec![(1, 0), (2, 20), (3, 24), (4, 36)]);
            }
        }
    }
}

