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

use std::collections::BTreeMap;

use wz_obj::{
    CfiOp, ObjSymbolId, RelocKind, Relocation, UNWIND_ARM64_MODE_FRAME,
    UNWIND_ARM64_MODE_FRAMELESS, UnwindRecord, WinArm64UnwindData,
};
use wz_target::ObjectFormat;

use crate::enc::{A64Inst, Gpr, PairMode, PairOp, Size, SymRef, encode};
use crate::{CompiledFunction, OutlinedFunction};

/// Minimum tail length in 4-byte AArch64 instructions.
const MIN_TAIL_INSTS: usize = 3;

const RET_WORD: u32 = 0xD65F_03C0;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct RelocKey {
    rel_offset: u32,
    symbol: u32,
    kind_tag: u8,
    addend: i64,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct TailKey {
    is_epilogue: bool,
    framed_bl: bool,
    words: Vec<u32>,
    relocs: Vec<RelocKey>,
}

const MIN_FRAMED_BL_TAIL_INSTS: usize = 4;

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
            // Load/Store exclusive or LSE atomic (`Rs` in [20:16], `Rt2` in [14:10]).
            if (w & 0x3B00_0000) == 0x0800_0000 || (w & 0x3B20_0C00) == 0x3820_0000 {
                return is_reserved_frame_gpr(rm) || is_reserved_frame_gpr(ra);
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
        _ => None,
    }
}

fn reloc_kind_from_tag(tag: u8) -> RelocKind {
    match tag {
        2 => RelocKind::CoffArm64Branch26,
        _ => RelocKind::Arm64Call26,
    }
}

fn branch26_kind(format: ObjectFormat) -> RelocKind {
    match format {
        ObjectFormat::Coff => RelocKind::CoffArm64Branch26,
        ObjectFormat::MachO | ObjectFormat::Elf => RelocKind::Arm64Branch26,
    }
}

/// Per-function emission metadata used to enforce outlining safety invariants.
#[derive(Clone, Copy, Debug, Default)]
pub struct OutlineFuncMeta {
    pub code_end: u32,
    pub prolog_end: u32,
    pub has_jump_table: bool,
    pub has_shrink_wrap: bool,
    pub has_literal_pool: bool,
    pub has_out_args: bool,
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

fn has_lsda(u: &UnwindRecord) -> bool {
    match u {
        UnwindRecord::DwarfCfi { lsda, .. } | UnwindRecord::MachoCompact { lsda, .. } => {
            lsda.is_some()
        }
        UnwindRecord::WinArm64Unwind { seh_func_info, .. }
        | UnwindRecord::Win64Unwind { seh_func_info, .. } => seh_func_info.is_some(),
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
    outline_module_tails_impl(functions, metas, format, next_sym, patchable_min_prefix, false)
}

/// Runs post-emission tail outlining restricted strictly to cold / noreturn
/// panic and trap tails (`...; bl sym; brk/udf` and `...; brk/udf`).
/// Normal returning epilogues (`...; ret`) are never modified.
pub fn outline_module_cold_tails(
    functions: &mut [CompiledFunction],
    metas: &[OutlineFuncMeta],
    format: ObjectFormat,
    next_sym: &mut u32,
    patchable_min_prefix: usize,
) -> Vec<OutlinedFunction> {
    outline_module_tails_impl(functions, metas, format, next_sym, patchable_min_prefix, true)
}

fn outline_module_tails_impl(
    functions: &mut [CompiledFunction],
    metas: &[OutlineFuncMeta],
    format: ObjectFormat,
    next_sym: &mut u32,
    patchable_min_prefix: usize,
    cold_tails_only: bool,
) -> Vec<OutlinedFunction> {
    let mut outlined = Vec::new();
    let mut rewritten = vec![false; functions.len()];
    let mut epil_counter = 0u32;
    let mut out_counter = 0u32;
    let min_keep_bytes = patchable_min_prefix.next_multiple_of(4).max(4);

    loop {
        // Map each valid TailKey -> list of `(func_idx, cut_word_idx)`.
        let mut candidates: BTreeMap<TailKey, Vec<(usize, usize)>> = BTreeMap::new();

        for (fi, cf) in functions.iter().enumerate() {
            if rewritten[fi] {
                continue;
            }
            let meta = metas[fi];
            // Never rewrite functions with trailing literal pools, jump tables,
            // shrink-wrapped CFI regions, LSDA EH tables, or non-instruction trailing data.
            if meta.code_end as usize != cf.bytes.len()
                || meta.has_jump_table
                || meta.has_shrink_wrap
                || meta.has_literal_pool
                || has_lsda(&cf.unwind)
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
            let is_epilogue = !cold_tails_only && words[n - 1] == RET_WORD;
            let ends_with_bl_trap = n >= 2 && is_noreturn_trap(words[n - 1]) && is_bl(words[n - 2]);
            let is_noreturn = !is_epilogue
                && ends_with_bl_trap
                && (!cold_tails_only
                    || (!meta.has_out_args
                        && matches!(format, ObjectFormat::MachO | ObjectFormat::Elf)));
            let is_trap_tail =
                cold_tails_only && !is_noreturn && !ends_with_bl_trap && is_noreturn_trap(words[n - 1]);
            let framed_bl = cold_tails_only && is_noreturn;
            if !is_epilogue && !is_noreturn && !is_trap_tail {
                continue;
            }
            let min_tail = if framed_bl {
                MIN_FRAMED_BL_TAIL_INSTS
            } else {
                MIN_TAIL_INSTS
            };
            if n <= min_tail {
                continue;
            }
            // On Windows COFF, keep epilogue `.xdata` scopes intact by only outlining
            // noreturn tails unless the function has no epilog scopes.
            if format == ObjectFormat::Coff
                && is_epilogue
                && let UnwindRecord::WinArm64Unwind {
                    packed_or_xdata:
                        WinArm64UnwindData::Extended {
                            ref epilog_scopes, ..
                        },
                    ..
                } = cf.unwind
                && !epilog_scopes.is_empty()
            {
                continue;
            }

            let cfi_min_cut = unwind_cfi_max_pc(&cf.unwind) as usize;
            let min_cut_bytes = (meta.prolog_end as usize).max(cfi_min_cut);

            // Collect relocations by byte offset for O(log R) / linear check.
            let reloc_at = |byte_off: u32| -> Option<&Relocation> {
                cf.relocs.iter().find(|r| r.offset == byte_off)
            };

            // Determine earliest index `safe_start` where every instruction in `safe_start..n`
            // is safe to outline.
            let mut safe_start = n;
            for idx in (1..n).rev() {
                let w = words[idx];
                let byte_off = (idx * 4) as u32;
                let rel = reloc_at(byte_off);
                let safe = if is_bl(w) {
                    // Only allow `bl` at `n - 2` in a noreturn tail (`...; bl sym; brk/udf`),
                    // never inside an epilogue (outlining a returning `bl` breaks unwinding).
                    is_noreturn
                        && idx == n - 2
                        && rel.is_some_and(|r| reloc_kind_tag(r.kind).is_some())
                } else if idx < n - 1 && (is_ret(w) || is_noreturn_trap(w)) {
                    // Never outline across an earlier `ret`, `brk`, or `udf`.
                    false
                } else {
                    !is_pc_rel_or_branch(w)
                        && rel.is_none()
                        && (!framed_bl || !touches_reserved_frame_reg(w))
                };
                if !safe {
                    break;
                }
                safe_start = idx;
            }
            if n.saturating_sub(safe_start) < min_tail {
                continue;
            }

            // Collect all internal branch targets `(src_word, tgt_word)`.
            let mut branches: Vec<(usize, usize)> = Vec::new();
            for (idx, &w) in words.iter().enumerate() {
                if reloc_at((idx * 4) as u32).is_some() {
                    continue;
                }
                if let Some(tgt) = decode_internal_branch_target(w, idx)
                    && tgt >= 0
                    && (tgt as usize) < n
                {
                    branches.push((idx, tgt as usize));
                }
            }

            for cut in safe_start..=(n - min_tail) {
                // Keep at least `min_keep_bytes` (the remaining prefix + 4B `b stub`).
                if (cut + 1) * 4 < min_keep_bytes {
                    continue;
                }
                // Never cut into a function's prologue or before any DWARF CFI PC advance.
                if cut * 4 < min_cut_bytes {
                    continue;
                }
                // Reject if any branch before `cut` lands strictly inside `(cut..n)`.
                if branches
                    .iter()
                    .any(|&(src, tgt)| src < cut && tgt > cut && tgt < n)
                {
                    continue;
                }
                let cut_byte = (cut * 4) as u32;
                if format == ObjectFormat::Coff
                    && let UnwindRecord::WinArm64Unwind {
                        packed_or_xdata:
                            WinArm64UnwindData::Extended {
                                ref epilog_scopes, ..
                            },
                        ..
                    } = cf.unwind
                    && epilog_scopes.iter().any(|s| s.start_offset >= cut_byte)
                {
                    continue;
                }
                let mut relocs = Vec::new();
                let mut bad_reloc = false;
                for r in &cf.relocs {
                    if r.offset >= cut_byte {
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
                candidates.entry(key).or_default().push((fi, cut));
            }
        }

        // Pick the candidate with strictly positive net byte savings:
        // `count * (seq_bytes - 4) > seq_bytes`.
        struct BestCandidate {
            net_saved: usize,
            key: TailKey,
            sites: Vec<(usize, usize)>,
        }
        let mut best: Option<BestCandidate> = None;
        for (key, sites) in candidates {
            if sites.len() < 2 {
                continue;
            }
            let seq_bytes = key.words.len() * 4;
            let (call_site_bytes, stub_overhead_bytes) = if key.framed_bl {
                (8usize, 8usize)
            } else {
                (4usize, 0usize)
            };
            if seq_bytes <= call_site_bytes {
                continue;
            }
            let gross_saved = sites.len() * (seq_bytes - call_site_bytes);
            let stub_cost = seq_bytes + stub_overhead_bytes;
            if gross_saved <= stub_cost {
                continue;
            }
            let net_saved = gross_saved - stub_cost;
            let replace = match &best {
                None => true,
                Some(b) => {
                    net_saved > b.net_saved
                        || (net_saved == b.net_saved && key.words.len() > b.key.words.len())
                }
            };
            if replace {
                best = Some(BestCandidate {
                    net_saved,
                    key,
                    sites,
                });
            }
        }

        let Some(BestCandidate {
            key: best_key,
            sites,
            ..
        }) = best
        else {
            break;
        };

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

        let b_word = encode(&A64Inst::B { offset: 0 }).to_le_bytes();
        let bl_word = encode(&A64Inst::Bl { offset: 0 }).to_le_bytes();
        let brk_word = encode(&A64Inst::Brk { imm: 1 }).to_le_bytes();
        let site_reloc_kind = if best_key.framed_bl {
            RelocKind::Arm64Call26
        } else {
            branch26_kind(format)
        };
        for (fi, cut) in sites {
            let cf = &mut functions[fi];
            let cut_byte = (cut * 4) as u32;
            cf.bytes.truncate(cut * 4);
            if best_key.framed_bl {
                cf.bytes.extend_from_slice(&bl_word);
                cf.bytes.extend_from_slice(&brk_word);
            } else {
                cf.bytes.extend_from_slice(&b_word);
            }
            cf.relocs.retain(|r| r.offset < cut_byte);
            cf.relocs.push(Relocation {
                offset: cut_byte,
                symbol: ObjSymbolId(sym.0),
                kind: site_reloc_kind,
                addend: 0,
            });
            cf.inst_offsets.retain(|&(_, off)| off <= cut_byte);
            rewritten[fi] = true;
        }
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

        // Reject callers with `has_out_args: true` (framed stub shifts SP by -16).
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
}
