//! Mach-O ARM64 (`aarch64-apple-darwin`) delta object unwind parser (`__LD,__compact_unwind`,
//! `__TEXT,__gcc_except_tab`, and optional DWARF `__TEXT,__eh_frame` fallback) plus
//! linked `__TEXT,__unwind_info` v1 record decoding.

use super::{
    ARM64_NOP, ObjFunc, TextSlot, cstr_from_fixed, read_le_u32, read_le_u64,
};
use crate::eh_frame::{
    ParsedCie, ParsedEhFrame, ParsedFde, decode_fde_pc_begin_vaddr, parse_eh_frame,
};
use object::macho;
use rustc_hash::FxHashMap;

pub(super) const IS_NOT_FUNCTION_START: u32 = 0x8000_0000;
pub(super) const HAS_LSDA: u32 = 0x4000_0000;
pub(super) const PERSONALITY_MASK: u32 = 0x3000_0000;
pub(super) const MODE_MASK: u32 = 0x0F00_0000;
pub(super) const ARM64_FRAMELESS: u32 = 0x0200_0000;
pub(super) const ARM64_DWARF: u32 = 0x0300_0000;
pub(super) const ARM64_FRAME: u32 = 0x0400_0000;
pub(super) const ARM64_FRAME_REG_MASK: u32 = 0x0000_0F1F;
pub(super) const ARM64_FRAMELESS_STACK_MASK: u32 = 0x00FF_F000;
pub(super) const ARM64_DWARF_OFFSET_MASK: u32 = 0x00FF_FFFF;

/// Plain compact ARM64 frame encoding with no personality, no LSDA, and no DWARF fallback.
pub(super) fn is_plain_compact_frame(encoding: u32) -> bool {
    if (encoding & (IS_NOT_FUNCTION_START | HAS_LSDA | PERSONALITY_MASK)) != 0 {
        return false;
    }
    match encoding & MODE_MASK {
        ARM64_FRAME => (encoding & !(MODE_MASK | ARM64_FRAME_REG_MASK)) == 0,
        ARM64_FRAMELESS => (encoding & !(MODE_MASK | ARM64_FRAMELESS_STACK_MASK)) == 0,
        _ => false,
    }
}

#[derive(Debug, Clone)]
pub(super) struct FuncUnwindRange {
    pub(super) offset_in_func: usize,
    pub(super) len: usize,
    /// Normalized ARM64 compact encoding: `PERSONALITY_MASK` cleared, `HAS_LSDA` set iff
    /// `lsda_off.is_some()` and mode != `ARM64_DWARF`.
    pub(super) encoding: u32,
    pub(super) personality: Option<String>,
    pub(super) lsda_off: Option<usize>,
    pub(super) dwarf_fde_idx: Option<usize>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub(super) enum ObjEhRelocTarget {
    Func { func_name: String, in_func_off: usize },
    Lsda { offset: usize },
    EhFrame { offset: usize },
    Symbol(String),
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub(super) struct ObjEhReloc {
    pub(super) offset: usize,
    pub(super) r_type: u8,
    pub(super) target: ObjEhRelocTarget,
    pub(super) addend: i64,
}

#[derive(Debug, Clone)]
pub(super) struct ObjMachoEhFrame {
    pub(super) section_addr: u64,
    pub(super) parsed: ParsedEhFrame,
    pub(super) relocs: Vec<ObjEhReloc>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub(super) struct ObjUnwindTable {
    pub(super) has_except_tab: bool,
    pub(super) lsda_section: Vec<u8>,
    pub(super) lsda_atom_bounds: Vec<usize>,
    pub(super) by_func: FxHashMap<String, Vec<FuncUnwindRange>>,
    pub(super) eh_frame: Option<ObjMachoEhFrame>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct LinkedEntry {
    pub(super) encoding: u32,
    pub(super) personality_index: u32,
    pub(super) lsda_off: u32,
    /// Offset of the 8-byte `(functionOffset, lsdaOffset)` descriptor inside `__TEXT,__unwind_info`.
    pub(super) lsda_entry_rel_off: Option<usize>,
    pub(super) personality_off: u32,
    pub(super) exact_start: bool,
}

pub(super) fn word(buf: &[u8], offset: usize) -> Option<u32> {
    read_le_u32(buf, offset).ok()
}

pub(super) fn half(buf: &[u8], offset: usize) -> Option<usize> {
    Some(u16::from_le_bytes(buf.get(offset..offset + 2)?.try_into().ok()?) as usize)
}

struct RawSect {
    seg: String,
    sect: String,
    addr: u64,
    size: u64,
    offset: usize,
    reloff: usize,
    nreloc: usize,
}

struct RawSym {
    name: String,
    n_type: u8,
    n_sect: u8,
    n_value: u64,
}

fn parse_raw_macho_obj(buf: &[u8]) -> Result<(Vec<RawSect>, Vec<RawSym>), String> {
    if buf.len() < 32 || read_le_u32(buf, 0)? != macho::MH_MAGIC_64 {
        return Err("not a 64-bit Mach-O object".into());
    }
    let ncmds = read_le_u32(buf, 16)?;
    let mut sections = Vec::new();
    let mut symoff = 0usize;
    let mut nsyms = 0usize;
    let mut stroff = 0usize;
    let mut strsize = 0usize;
    let mut pos = 32usize;
    for _ in 0..ncmds {
        let cmd = read_le_u32(buf, pos)?;
        let cmdsize = read_le_u32(buf, pos + 4)? as usize;
        if cmd == macho::LC_SEGMENT_64 {
            let nsects = read_le_u32(buf, pos + 64)?;
            let mut spos = pos + 72;
            for _ in 0..nsects {
                sections.push(RawSect {
                    sect: cstr_from_fixed(&buf[spos..spos + 16]).to_string(),
                    seg: cstr_from_fixed(&buf[spos + 16..spos + 32]).to_string(),
                    addr: read_le_u64(buf, spos + 32)?,
                    size: read_le_u64(buf, spos + 40)?,
                    offset: read_le_u32(buf, spos + 48)? as usize,
                    reloff: read_le_u32(buf, spos + 56)? as usize,
                    nreloc: read_le_u32(buf, spos + 60)? as usize,
                });
                spos += 80;
            }
        } else if cmd == macho::LC_SYMTAB {
            symoff = read_le_u32(buf, pos + 8)? as usize;
            nsyms = read_le_u32(buf, pos + 12)? as usize;
            stroff = read_le_u32(buf, pos + 16)? as usize;
            strsize = read_le_u32(buf, pos + 20)? as usize;
        }
        pos += cmdsize;
    }
    let mut syms = Vec::with_capacity(nsyms);
    for i in 0..nsyms {
        let off = symoff + i * 16;
        let n_strx = read_le_u32(buf, off)? as usize;
        let name = super::tls::strtab_cstr_bytes(buf, stroff, strsize, n_strx)
            .and_then(|b| std::str::from_utf8(b).ok())
            .unwrap_or("")
            .to_string();
        syms.push(RawSym {
            name,
            n_type: buf[off + 4],
            n_sect: buf[off + 5],
            n_value: read_le_u64(buf, off + 8)?,
        });
    }
    Ok((sections, syms))
}

fn resolve_sect_reloc_off(
    r_extern: bool,
    r_symbolnum: usize,
    inline_val: u64,
    target_idx: usize,
    target_addr: u64,
    syms: &[RawSym],
) -> Result<usize, String> {
    if r_extern {
        let sym = syms
            .get(r_symbolnum)
            .ok_or_else(|| format!("unwind reloc symbol index {r_symbolnum} out of bounds"))?;
        if (sym.n_type & macho::N_TYPE) != macho::N_SECT || sym.n_sect != (target_idx + 1) as u8 {
            return Err(format!(
                "unwind reloc symbol `{}` is not in expected section",
                sym.name
            ));
        }
        let rel = sym
            .n_value
            .checked_sub(target_addr)
            .and_then(|v| v.checked_add(inline_val))
            .ok_or_else(|| "unwind reloc offset overflow".to_string())?;
        usize::try_from(rel).map_err(|_| "unwind reloc offset overflows usize".to_string())
    } else {
        if r_symbolnum == 0 || r_symbolnum - 1 != target_idx {
            return Err(format!(
                "non-extern unwind reloc targets unexpected section {r_symbolnum}"
            ));
        }
        let rel = inline_val
            .checked_sub(target_addr)
            .ok_or_else(|| "non-extern unwind reloc below section base".to_string())?;
        usize::try_from(rel).map_err(|_| "non-extern unwind reloc overflows usize".to_string())
    }
}

#[allow(clippy::too_many_arguments)]
fn parse_obj_eh_frame(
    buf: &[u8],
    sections: &[RawSect],
    syms: &[RawSym],
    eh_idx: usize,
    text_idx: usize,
    tab_idx: Option<usize>,
    func_spans: &[(usize, usize, String)],
    demand_subset: bool,
) -> Result<ObjMachoEhFrame, String> {
    let eh_sec = &sections[eh_idx];
    let eh_bytes = buf
        .get(eh_sec.offset..eh_sec.offset + eh_sec.size as usize)
        .ok_or_else(|| "__TEXT,__eh_frame out of bounds".to_string())?;
    let parsed = parse_eh_frame(eh_bytes)?;
    let text_addr = sections[text_idx].addr;
    let mut relocs = Vec::with_capacity(eh_sec.nreloc);
    for i in 0..eh_sec.nreloc {
        let roff = eh_sec.reloff + i * 8;
        let r_address = read_le_u32(buf, roff)? as usize;
        let r_info = read_le_u32(buf, roff + 4)?;
        let r_symbolnum = (r_info & 0x00FF_FFFF) as usize;
        let r_length = ((r_info >> 25) & 3) as u8;
        let r_extern = ((r_info >> 27) & 1) != 0;
        let r_type = ((r_info >> 28) & 0xF) as u8;
        if !r_extern {
            return Err("__TEXT,__eh_frame non-extern relocation unsupported".into());
        }
        let sym = syms
            .get(r_symbolnum)
            .ok_or_else(|| format!("__eh_frame reloc symbol {r_symbolnum} out of bounds"))?;
        let addend = match r_length {
            2 => read_le_u32(eh_bytes, r_address)? as i32 as i64,
            3 => read_le_u64(eh_bytes, r_address)? as i64,
            _ => return Err(format!("__eh_frame unsupported reloc length {r_length}")),
        };
        let target = if (sym.n_type & macho::N_TYPE) == macho::N_SECT && sym.n_sect > 0 {
            let sidx = (sym.n_sect - 1) as usize;
            if sidx == text_idx {
                let text_off = usize::try_from(sym.n_value.saturating_sub(text_addr))
                    .map_err(|_| "__eh_frame text offset overflow".to_string())?;
                let Some((fs, _, fname)) = func_spans
                    .iter()
                    .find(|&&(s, e, _)| text_off >= s && text_off < e)
                else {
                    if demand_subset {
                        if !sym.name.is_empty() {
                            relocs.push(ObjEhReloc {
                                offset: r_address,
                                r_type,
                                target: ObjEhRelocTarget::Symbol(sym.name.clone()),
                                addend,
                            });
                        }
                        continue;
                    }
                    return Err(format!("__eh_frame text symbol `{}` matches no function", sym.name));
                };
                ObjEhRelocTarget::Func {
                    func_name: fname.clone(),
                    in_func_off: text_off - *fs,
                }
            } else if Some(sidx) == tab_idx {
                let off = usize::try_from(sym.n_value.saturating_sub(sections[sidx].addr))
                    .map_err(|_| "__eh_frame LSDA offset overflow".to_string())?;
                ObjEhRelocTarget::Lsda { offset: off }
            } else if sidx == eh_idx {
                let off = usize::try_from(sym.n_value.saturating_sub(eh_sec.addr))
                    .map_err(|_| "__eh_frame self offset overflow".to_string())?;
                ObjEhRelocTarget::EhFrame { offset: off }
            } else {
                ObjEhRelocTarget::Symbol(sym.name.clone())
            }
        } else {
            ObjEhRelocTarget::Symbol(sym.name.clone())
        };
        relocs.push(ObjEhReloc {
            offset: r_address,
            r_type,
            target,
            addend,
        });
    }
    Ok(ObjMachoEhFrame {
        section_addr: eh_sec.addr,
        parsed,
        relocs,
    })
}

fn cfi_read_uleb128(buf: &[u8], cur: &mut usize) -> Option<u64> {
    let mut out = 0u64;
    let mut shift = 0u32;
    for _ in 0..10 {
        let b = *buf.get(*cur)?;
        *cur += 1;
        let low = (b & 0x7F) as u64;
        if shift == 63 && low > 1 {
            return None;
        }
        out |= low << shift;
        if (b & 0x80) == 0 {
            return Some(out);
        }
        shift += 7;
    }
    None
}

fn cfi_read_sleb128(buf: &[u8], cur: &mut usize) -> Option<i64> {
    let mut out = 0i64;
    let mut shift = 0u32;
    for _ in 0..10 {
        let b = *buf.get(*cur)?;
        *cur += 1;
        out |= ((b & 0x7F) as i64) << shift;
        shift += 7;
        if (b & 0x80) == 0 {
            if shift < 64 && (b & 0x40) != 0 {
                out |= !0i64 << shift;
            }
            return Some(out);
        }
    }
    None
}

/// Strictly synthesize an Apple ARM64 compact unwind encoding (`ARM64_FRAME` or
/// `ARM64_FRAMELESS`) from a standard DWARF `__TEXT,__eh_frame` CIE + FDE, mirroring
/// `ld64`'s compact-unwind synthesis when LLVM emits `0x0300_0000` (`ARM64_DWARF`) in
/// `__LD,__compact_unwind`. Returns `None` (fail closed) for any non-standard frame.
fn synthesize_arm64_compact_from_fde(cie: &ParsedCie, fde: &ParsedFde) -> Option<u32> {
    if cie.ret_reg != 30 || cie.data_align >= 0 || cie.code_align == 0 {
        return None;
    }
    const MAX_PROLOGUE_PC: u64 = 48;
    const MAX_PROLOGUE_STEP_GAP: u64 = 8;
    const MAX_EPILOGUE_STEP_GAP: u64 = 16;

    #[derive(Clone, Default, PartialEq, Eq)]
    struct CfaState {
        cfa_reg: u64,
        cfa_off: i64,
        saved: Vec<(u64, i64)>,
    }
    impl CfaState {
        fn set_saved(&mut self, reg: u64, off: i64) {
            if let Some(entry) = self.saved.iter_mut().find(|(r, _)| *r == reg) {
                entry.1 = off;
            } else {
                self.saved.push((reg, off));
            }
        }
        fn restore_reg(&mut self, reg: u64) {
            self.saved.retain(|(r, _)| *r != reg);
        }
        fn is_clean_entry(&self) -> bool {
            self.cfa_reg == 31 && self.cfa_off == 0 && self.saved.is_empty()
        }
    }

    let step_insns = |insns: &[u8],
                      state: &mut CfaState,
                      capture_body: bool|
     -> Option<(Option<CfaState>, u64, u64)> {
        let mut cur = 0usize;
        let mut pc_off = 0u64;
        let mut has_frame_setup = false;
        let mut prologue_frozen = false;
        let mut last_prologue_pc: Option<u64> = None;
        let mut last_epilogue_pc: Option<u64> = None;
        let mut max_pro_gap = 0u64;
        let mut max_epi_gap = 0u64;
        let mut stack: Vec<CfaState> = Vec::new();
        let mut body_state: Option<CfaState> = None;
        let mut in_epilogue = false;

        let mut check_prologue_mutation = |has_setup: &mut bool,
                                           last_pc: &mut Option<u64>,
                                           pc: u64,
                                           frozen: bool,
                                           stack_empty: bool,
                                           in_epi: bool,
                                           has_body: bool|
         -> bool {
            if !capture_body {
                return true;
            }
            if in_epi || frozen || !stack_empty || has_body {
                return false;
            }
            if !*has_setup {
                if pc > 4 {
                    return false;
                }
                *has_setup = true;
                *last_pc = Some(pc);
                return true;
            }
            if pc > MAX_PROLOGUE_PC {
                return false;
            }
            if let Some(prev) = *last_pc {
                max_pro_gap = max_pro_gap.max(pc.saturating_sub(prev));
            }
            *last_pc = Some(pc);
            true
        };

        let mut enter_or_step_epilogue = |state: &CfaState,
                                          has_setup: bool,
                                          in_epi: &mut bool,
                                          frozen: &mut bool,
                                          last_epi_pc: &mut Option<u64>,
                                          body: &mut Option<CfaState>,
                                          pc: u64|
         -> bool {
            if !capture_body {
                return true;
            }
            if !has_setup {
                return false;
            }
            if !*in_epi {
                match body {
                    None => *body = Some(state.clone()),
                    Some(prev) if prev != state => return false,
                    Some(_) => {}
                }
                *in_epi = true;
                *frozen = true;
                *last_epi_pc = Some(pc);
                true
            } else {
                if let Some(prev) = *last_epi_pc {
                    max_epi_gap = max_epi_gap.max(pc.saturating_sub(prev));
                }
                *last_epi_pc = Some(pc);
                true
            }
        };

        while cur < insns.len() {
            let op = insns[cur];
            cur += 1;
            let hi = op & 0xC0;
            let lo = op & 0x3F;
            if hi == 0x40 {
                pc_off = pc_off.checked_add((lo as u64).checked_mul(cie.code_align)?)?;
                continue;
            } else if hi == 0x80 {
                if !check_prologue_mutation(
                    &mut has_frame_setup,
                    &mut last_prologue_pc,
                    pc_off,
                    prologue_frozen,
                    stack.is_empty(),
                    in_epilogue,
                    body_state.is_some(),
                ) {
                    return None;
                }
                let fact = i64::try_from(cfi_read_uleb128(insns, &mut cur)?).ok()?;
                let off = fact.checked_mul(cie.data_align)?;
                state.set_saved(lo as u64, off);
                continue;
            } else if hi == 0xC0 {
                if !enter_or_step_epilogue(
                    state,
                    has_frame_setup,
                    &mut in_epilogue,
                    &mut prologue_frozen,
                    &mut last_epilogue_pc,
                    &mut body_state,
                    pc_off,
                ) {
                    return None;
                }
                state.restore_reg(lo as u64);
                continue;
            }
            match op {
                0x00 => {} // DW_CFA_nop
                0x02 => {
                    let delta = *insns.get(cur)? as u64;
                    cur += 1;
                    pc_off = pc_off.checked_add(delta.checked_mul(cie.code_align)?)?;
                }
                0x03 => {
                    let b: [u8; 2] = insns.get(cur..cur + 2)?.try_into().ok()?;
                    cur += 2;
                    let delta = u16::from_le_bytes(b) as u64;
                    pc_off = pc_off.checked_add(delta.checked_mul(cie.code_align)?)?;
                }
                0x04 => {
                    let b: [u8; 4] = insns.get(cur..cur + 4)?.try_into().ok()?;
                    cur += 4;
                    let delta = u32::from_le_bytes(b) as u64;
                    pc_off = pc_off.checked_add(delta.checked_mul(cie.code_align)?)?;
                }
                0x05 => {
                    if !check_prologue_mutation(
                        &mut has_frame_setup,
                        &mut last_prologue_pc,
                        pc_off,
                        prologue_frozen,
                        stack.is_empty(),
                        in_epilogue,
                        body_state.is_some(),
                    ) {
                        return None;
                    }
                    let reg = cfi_read_uleb128(insns, &mut cur)?;
                    let fact = i64::try_from(cfi_read_uleb128(insns, &mut cur)?).ok()?;
                    state.set_saved(reg, fact.checked_mul(cie.data_align)?);
                }
                0x06 => {
                    let reg = cfi_read_uleb128(insns, &mut cur)?;
                    if !enter_or_step_epilogue(
                        state,
                        has_frame_setup,
                        &mut in_epilogue,
                        &mut prologue_frozen,
                        &mut last_epilogue_pc,
                        &mut body_state,
                        pc_off,
                    ) {
                        return None;
                    }
                    state.restore_reg(reg);
                }
                0x0A => {
                    // DW_CFA_remember_state: fail closed if emitted before frame setup or inside epilogue.
                    if capture_body {
                        if !has_frame_setup || in_epilogue {
                            return None;
                        }
                        match &body_state {
                            None => body_state = Some(state.clone()),
                            Some(prev) if prev != state => return None,
                            Some(_) => {}
                        }
                        prologue_frozen = true;
                    }
                    stack.push(state.clone());
                }
                0x0B => {
                    // DW_CFA_restore_state: returns from an epilogue back to body/landing pads.
                    if capture_body && in_epilogue && !state.is_clean_entry() {
                        return None;
                    }
                    *state = stack.pop()?;
                    in_epilogue = false;
                    last_epilogue_pc = None;
                    prologue_frozen = true;
                }
                0x0C => {
                    let reg = cfi_read_uleb128(insns, &mut cur)?;
                    let off = i64::try_from(cfi_read_uleb128(insns, &mut cur)?).ok()?;
                    let is_teardown = capture_body
                        && ((state.cfa_reg == 29 && reg == 31 && off >= 0)
                            || (state.cfa_reg == 31 && reg == 31 && off >= 0 && off < state.cfa_off));
                    if is_teardown {
                        if !enter_or_step_epilogue(
                            state,
                            has_frame_setup,
                            &mut in_epilogue,
                            &mut prologue_frozen,
                            &mut last_epilogue_pc,
                            &mut body_state,
                            pc_off,
                        ) {
                            return None;
                        }
                    } else if (capture_body || reg != 31 || off != 0)
                        && !check_prologue_mutation(
                            &mut has_frame_setup,
                            &mut last_prologue_pc,
                            pc_off,
                            prologue_frozen,
                            stack.is_empty(),
                            in_epilogue,
                            body_state.is_some(),
                        )
                    {
                        return None;
                    }
                    state.cfa_reg = reg;
                    state.cfa_off = off;
                }
                0x0D => {
                    let reg = cfi_read_uleb128(insns, &mut cur)?;
                    if capture_body && state.cfa_reg == 29 && reg == 31 {
                        if !enter_or_step_epilogue(
                            state,
                            has_frame_setup,
                            &mut in_epilogue,
                            &mut prologue_frozen,
                            &mut last_epilogue_pc,
                            &mut body_state,
                            pc_off,
                        ) {
                            return None;
                        }
                    } else if !check_prologue_mutation(
                        &mut has_frame_setup,
                        &mut last_prologue_pc,
                        pc_off,
                        prologue_frozen,
                        stack.is_empty(),
                        in_epilogue,
                        body_state.is_some(),
                    ) {
                        return None;
                    }
                    state.cfa_reg = reg;
                }
                0x0E => {
                    let off = i64::try_from(cfi_read_uleb128(insns, &mut cur)?).ok()?;
                    let is_teardown =
                        capture_body && state.cfa_reg == 31 && off >= 0 && off < state.cfa_off;
                    if is_teardown {
                        if !enter_or_step_epilogue(
                            state,
                            has_frame_setup,
                            &mut in_epilogue,
                            &mut prologue_frozen,
                            &mut last_epilogue_pc,
                            &mut body_state,
                            pc_off,
                        ) {
                            return None;
                        }
                    } else if !check_prologue_mutation(
                        &mut has_frame_setup,
                        &mut last_prologue_pc,
                        pc_off,
                        prologue_frozen,
                        stack.is_empty(),
                        in_epilogue,
                        body_state.is_some(),
                    ) {
                        return None;
                    }
                    state.cfa_off = off;
                }
                0x11 => {
                    if !check_prologue_mutation(
                        &mut has_frame_setup,
                        &mut last_prologue_pc,
                        pc_off,
                        prologue_frozen,
                        stack.is_empty(),
                        in_epilogue,
                        body_state.is_some(),
                    ) {
                        return None;
                    }
                    let reg = cfi_read_uleb128(insns, &mut cur)?;
                    let fact = cfi_read_sleb128(insns, &mut cur)?;
                    state.set_saved(reg, fact.checked_mul(cie.data_align)?);
                }
                0x12 => {
                    let reg = cfi_read_uleb128(insns, &mut cur)?;
                    let fact = cfi_read_sleb128(insns, &mut cur)?;
                    let off = fact.checked_mul(cie.data_align)?;
                    let is_teardown = capture_body
                        && ((state.cfa_reg == 29 && reg == 31 && off >= 0)
                            || (state.cfa_reg == 31 && reg == 31 && off >= 0 && off < state.cfa_off));
                    if is_teardown {
                        if !enter_or_step_epilogue(
                            state,
                            has_frame_setup,
                            &mut in_epilogue,
                            &mut prologue_frozen,
                            &mut last_epilogue_pc,
                            &mut body_state,
                            pc_off,
                        ) {
                            return None;
                        }
                    } else if !check_prologue_mutation(
                        &mut has_frame_setup,
                        &mut last_prologue_pc,
                        pc_off,
                        prologue_frozen,
                        stack.is_empty(),
                        in_epilogue,
                        body_state.is_some(),
                    ) {
                        return None;
                    }
                    state.cfa_reg = reg;
                    state.cfa_off = off;
                }
                0x13 => {
                    let fact = cfi_read_sleb128(insns, &mut cur)?;
                    let off = fact.checked_mul(cie.data_align)?;
                    let is_teardown =
                        capture_body && state.cfa_reg == 31 && off >= 0 && off < state.cfa_off;
                    if is_teardown {
                        if !enter_or_step_epilogue(
                            state,
                            has_frame_setup,
                            &mut in_epilogue,
                            &mut prologue_frozen,
                            &mut last_epilogue_pc,
                            &mut body_state,
                            pc_off,
                        ) {
                            return None;
                        }
                    } else if !check_prologue_mutation(
                        &mut has_frame_setup,
                        &mut last_prologue_pc,
                        pc_off,
                        prologue_frozen,
                        stack.is_empty(),
                        in_epilogue,
                        body_state.is_some(),
                    ) {
                        return None;
                    }
                    state.cfa_off = off;
                }
                0x2D => {
                    // DW_CFA_AARCH64_negate_ra_state (PAC — cannot synthesize plain ARM64_FRAME)
                    return None;
                }
                _ => return None,
            }
        }
        if !stack.is_empty() {
            return None;
        }
        if capture_body && in_epilogue {
            // An epilogue at the end of the FDE must finish tearing down to clean entry state.
            if !state.is_clean_entry() {
                return None;
            }
        } else if !in_epilogue && body_state.is_none() {
            body_state = Some(state.clone());
        } else if !in_epilogue
            && let Some(ref bs) = body_state
            && state != bs
        {
            return None;
        }
        Some((body_state, max_pro_gap, max_epi_gap))
    };

    let init_insns = cie.bytes.get(cie.initial_cfi_rel..)?;
    let mut state = CfaState::default();
    step_insns(init_insns, &mut state, false)?;
    if state.cfa_reg != 31 || state.cfa_off != 0 || !state.saved.is_empty() {
        return None;
    }

    let fde_insns = fde.bytes.get(fde.cfi_rel..)?;
    let (body_opt, max_pro_gap, max_epi_gap) = step_insns(fde_insns, &mut state, true)?;
    let body = body_opt?;

    if body.cfa_reg == 29 && body.cfa_off == 16 {
        // Apple ARM64_FRAME: reg30 at CFA-8, reg29 at CFA-16, optional callee-saved pairs
        // contiguously below FP (starting at CFA-24) in Apple bit order.
        let saved_pairs = (body.saved.len() / 2) as u64;
        let allowed_pro_gap = ((saved_pairs + 1) * 4).max(MAX_PROLOGUE_STEP_GAP);
        let allowed_epi_gap = ((saved_pairs + 1) * 4).max(MAX_EPILOGUE_STEP_GAP);
        if max_pro_gap > allowed_pro_gap || max_epi_gap > allowed_epi_gap {
            return None;
        }
        let mut by_reg: FxHashMap<u64, i64> = body.saved.into_iter().collect();
        if by_reg.remove(&30) != Some(-8) || by_reg.remove(&29) != Some(-16) {
            return None;
        }
        const PAIRS: [(u64, u64, u32); 9] = [
            (19, 20, 0x0000_0001),
            (21, 22, 0x0000_0002),
            (23, 24, 0x0000_0004),
            (25, 26, 0x0000_0008),
            (27, 28, 0x0000_0010),
            (72, 73, 0x0000_0100),
            (74, 75, 0x0000_0200),
            (76, 77, 0x0000_0400),
            (78, 79, 0x0000_0800),
        ];
        let mut enc = ARM64_FRAME;
        let mut next_off = -24i64;
        for (r_hi, r_lo, bit) in PAIRS {
            match (by_reg.remove(&r_hi), by_reg.remove(&r_lo)) {
                (None, None) => {}
                (Some(o_hi), Some(o_lo)) if o_hi == next_off && o_lo == next_off - 8 => {
                    enc |= bit;
                    next_off -= 16;
                }
                _ => return None,
            }
        }
        if !by_reg.is_empty() {
            return None;
        }
        return Some(enc);
    }

    if body.cfa_reg == 31 && body.saved.is_empty() && body.cfa_off >= 0 && body.cfa_off % 16 == 0 {
        if max_pro_gap > MAX_PROLOGUE_STEP_GAP || max_epi_gap > MAX_EPILOGUE_STEP_GAP {
            return None;
        }
        let units = (body.cfa_off / 16) as u64;
        if units <= 0x0FFF {
            return Some(ARM64_FRAMELESS | ((units as u32) << 12));
        }
    }

    None
}

fn match_dwarf_fde(
    eh: &ObjMachoEhFrame,
    text_addr: u64,
    fn_start: usize,
    fn_name: &str,
    offset_in_func: usize,
    hint_off: usize,
) -> Option<usize> {
    if hint_off != 0
        && let Some(idx) = eh.parsed.fdes.iter().position(|f| f.start == hint_off)
    {
        return Some(idx);
    }
    let want_va = text_addr.checked_add((fn_start + offset_in_func) as u64)?;
    for (idx, fde) in eh.parsed.fdes.iter().enumerate() {
        let mut pc_relocs = eh.relocs.iter().filter(|r| r.offset == fde.pc_begin_off);
        if let Some(first) = pc_relocs.next() {
            let second = pc_relocs.next();
            let matched = [Some(first), second].into_iter().flatten().any(|r| {
                r.r_type == macho::ARM64_RELOC_UNSIGNED
                    && matches!(&r.target, ObjEhRelocTarget::Func { func_name, in_func_off }
                        if func_name == fn_name && *in_func_off == offset_in_func)
            });
            if matched {
                return Some(idx);
            }
        } else if decode_fde_pc_begin_vaddr(fde, eh.section_addr).ok() == Some(want_va) {
            return Some(idx);
        }
    }
    None
}

fn is_arm64_padding_tail(tail: &[u8]) -> bool {
    if !tail.len().is_multiple_of(4) {
        return false;
    }
    tail.as_chunks::<4>().0.iter().all(|w| {
        let insn = u32::from_le_bytes(*w);
        insn == ARM64_NOP || insn == 0
    })
}

impl ObjUnwindTable {
    /// Parse Mach-O ARM64 unwind metadata for all functions in a delta `.o`.
    /// When `strict == true`, missing or malformed unwind metadata returns `Err`;
    /// when `strict == false`, absent or unsupported compact unwind returns `Ok(None)`.
    pub(super) fn parse(
        buf: &[u8],
        funcs: &[ObjFunc],
        func_spans: &[(usize, usize, String)],
        strict: bool,
    ) -> Result<Option<Self>, String> {
        Self::parse_with_mode(buf, funcs, func_spans, strict, false)
    }

    pub(super) fn parse_demand(
        buf: &[u8],
        funcs: &[ObjFunc],
        func_spans: &[(usize, usize, String)],
        strict: bool,
    ) -> Result<Option<Self>, String> {
        Self::parse_with_mode(buf, funcs, func_spans, strict, true)
    }

    fn parse_with_mode(
        buf: &[u8],
        funcs: &[ObjFunc],
        func_spans: &[(usize, usize, String)],
        strict: bool,
        demand_subset: bool,
    ) -> Result<Option<Self>, String> {
        if funcs.is_empty() {
            return Ok(None);
        }
        match Self::parse_inner(buf, func_spans, demand_subset) {
            Ok(Some(table)) => Ok(Some(table)),
            Ok(None) if strict => {
                Err("delta Mach-O object lacks __LD,__compact_unwind metadata".into())
            }
            Ok(None) => Ok(None),
            Err(why) if strict => Err(why),
            Err(_) => Ok(None),
        }
    }

    fn parse_inner(
        buf: &[u8],
        func_spans: &[(usize, usize, String)],
        demand_subset: bool,
    ) -> Result<Option<Self>, String> {
        let (sections, syms) = parse_raw_macho_obj(buf)?;
        let Some(text_idx) = sections
            .iter()
            .position(|s| s.seg == "__TEXT" && s.sect == "__text")
        else {
            return Ok(None);
        };
        let tab_idx = sections
            .iter()
            .position(|s| s.seg == "__TEXT" && s.sect == "__gcc_except_tab" && s.size > 0);
        let compact_idx = sections
            .iter()
            .position(|s| s.seg == "__LD" && s.sect == "__compact_unwind" && s.size > 0);
        let eh_idx = sections
            .iter()
            .position(|s| s.seg == "__TEXT" && s.sect == "__eh_frame" && s.size > 0);

        let mut lsda_section = Vec::new();
        let mut lsda_atom_bounds = Vec::new();
        if let Some(tidx) = tab_idx {
            let tsec = &sections[tidx];
            if tsec.nreloc > 0 {
                return Err("__TEXT,__gcc_except_tab has unsupported relocations".into());
            }
            lsda_section = buf
                .get(tsec.offset..tsec.offset + tsec.size as usize)
                .ok_or_else(|| "__TEXT,__gcc_except_tab out of bounds".to_string())?
                .to_vec();
            let tnum = (tidx + 1) as u8;
            for sym in &syms {
                if (sym.n_type & macho::N_STAB) == 0
                    && (sym.n_type & macho::N_TYPE) == macho::N_SECT
                    && sym.n_sect == tnum
                    && let Some(off) = sym.n_value.checked_sub(tsec.addr)
                    && (off as usize) < lsda_section.len()
                {
                    lsda_atom_bounds.push(off as usize);
                }
            }
        }
        let has_except_tab = !lsda_section.is_empty();
        let Some(cidx) = compact_idx else {
            if has_except_tab {
                return Err("__TEXT,__gcc_except_tab present without __LD,__compact_unwind".into());
            }
            return Ok(None);
        };

        let csec = &sections[cidx];
        let records = buf
            .get(csec.offset..csec.offset + csec.size as usize)
            .ok_or_else(|| "__LD,__compact_unwind out of bounds".to_string())?;
        if !records.len().is_multiple_of(32) {
            return Err("__LD,__compact_unwind size is not a multiple of 32 bytes".into());
        }

        let mut reloc_map: FxHashMap<usize, (bool, usize)> = FxHashMap::default();
        for i in 0..csec.nreloc {
            let roff = csec.reloff + i * 8;
            let r_address = read_le_u32(buf, roff)? as usize;
            let r_info = read_le_u32(buf, roff + 4)?;
            let r_symbolnum = (r_info & 0x00FF_FFFF) as usize;
            let r_pcrel = ((r_info >> 24) & 1) != 0;
            let r_length = ((r_info >> 25) & 3) as u8;
            let r_extern = ((r_info >> 27) & 1) != 0;
            let r_type = ((r_info >> 28) & 0xF) as u8;
            if r_type != macho::ARM64_RELOC_UNSIGNED
                || r_pcrel
                || r_length != 3
                || !matches!(r_address % 32, 0 | 16 | 24)
                || r_address + 8 > records.len()
                || reloc_map.insert(r_address, (r_extern, r_symbolnum)).is_some()
            {
                return Err(format!("unsupported __LD,__compact_unwind relocation at {r_address:#x}"));
            }
        }

        let text_addr = sections[text_idx].addr;
        let mut by_func: FxHashMap<String, Vec<FuncUnwindRange>> = FxHashMap::default();
        let mut dwarf_entries: Vec<(String, usize, usize, usize)> = Vec::new();

        for rec_off in (0..records.len()).step_by(32) {
            let fn_inline = read_le_u64(records, rec_off)?;
            let text_off = if let Some(&(r_ext, r_sym)) = reloc_map.get(&rec_off) {
                resolve_sect_reloc_off(r_ext, r_sym, fn_inline, text_idx, text_addr, &syms)?
            } else {
                let rel = fn_inline
                    .checked_sub(text_addr)
                    .ok_or_else(|| "compact unwind function address below __text".to_string())?;
                usize::try_from(rel)
                    .map_err(|_| "compact unwind function offset overflows usize".to_string())?
            };
            let len = read_le_u32(records, rec_off + 8)? as usize;
            let raw_enc = read_le_u32(records, rec_off + 12)?;
            if demand_subset
                && !func_spans.iter().any(|&(s, e, _)| text_off >= s && text_off < e)
            {
                continue;
            }
            if len == 0 {
                return Err("compact unwind record has zero length".into());
            }

            let pers_inline = read_le_u64(records, rec_off + 16)?;
            let personality = if let Some(&(r_ext, r_sym)) = reloc_map.get(&(rec_off + 16)) {
                if !r_ext {
                    return Err("compact unwind personality relocation must be extern".into());
                }
                let sym = syms.get(r_sym).ok_or_else(|| {
                    format!("compact unwind personality symbol {r_sym} out of bounds")
                })?;
                if sym.name.is_empty() {
                    return Err("compact unwind personality symbol has empty name".into());
                }
                Some(sym.name.clone())
            } else if pers_inline != 0 {
                return Err("compact unwind non-zero personality without relocation".into());
            } else {
                None
            };

            let lsda_inline = read_le_u64(records, rec_off + 24)?;
            let lsda_off = if let Some(&(r_ext, r_sym)) = reloc_map.get(&(rec_off + 24)) {
                let Some(tidx) = tab_idx else {
                    return Err("compact unwind LSDA relocation without __gcc_except_tab".into());
                };
                let off = resolve_sect_reloc_off(
                    r_ext,
                    r_sym,
                    lsda_inline,
                    tidx,
                    sections[tidx].addr,
                    &syms,
                )?;
                if off >= lsda_section.len() {
                    return Err("compact unwind LSDA offset out of __gcc_except_tab bounds".into());
                }
                lsda_atom_bounds.push(off);
                Some(off)
            } else if lsda_inline != 0 {
                return Err("compact unwind non-zero LSDA without relocation".into());
            } else {
                None
            };

            let Some(&(fn_start, fn_end, ref fn_name)) =
                func_spans.iter().find(|&&(s, e, _)| text_off >= s && text_off < e)
            else {
                continue;
            };
            let offset_in_func = text_off - fn_start;
            if text_off.checked_add(len).is_none_or(|end| end > fn_end) {
                return Err(format!(
                    "compact unwind range for `{fn_name}` exceeds function bounds"
                ));
            }
            let mode = raw_enc & MODE_MASK;
            let mut encoding = raw_enc & !(PERSONALITY_MASK | HAS_LSDA);
            if mode != ARM64_DWARF && lsda_off.is_some() {
                if personality.is_none() {
                    return Err(format!("compact unwind LSDA without personality for `{fn_name}`"));
                }
                encoding |= HAS_LSDA;
            }
            let entry = by_func.entry(fn_name.clone()).or_default();
            let range_idx = entry.len();
            entry.push(FuncUnwindRange {
                offset_in_func,
                len,
                encoding,
                personality,
                lsda_off,
                dwarf_fde_idx: None,
            });
            if mode == ARM64_DWARF {
                let hint = (raw_enc & ARM64_DWARF_OFFSET_MASK) as usize;
                dwarf_entries.push((fn_name.clone(), fn_start, offset_in_func, (range_idx << 24) | (hint & 0x00FF_FFFF)));
            }
        }

        lsda_atom_bounds.sort_unstable();
        lsda_atom_bounds.dedup();

        let eh_frame = if let Some(eidx) = eh_idx {
            if !dwarf_entries.is_empty() {
                Some(parse_obj_eh_frame(buf, &sections, &syms, eidx, text_idx, tab_idx, func_spans, demand_subset)?)
            } else {
                None
            }
        } else {
            None
        };
        if !dwarf_entries.is_empty() {
            let Some(ref eh) = eh_frame else {
                return Err("ARM64_DWARF compact unwind entry lacks __TEXT,__eh_frame".into());
            };
            for (fn_name, fn_start, off_in_fn, packed) in dwarf_entries {
                let range_idx = packed >> 24;
                let hint_off = packed & 0x00FF_FFFF;
                let Some(fde_idx) = match_dwarf_fde(eh, text_addr, fn_start, &fn_name, off_in_fn, hint_off) else {
                    return Err(format!("ARM64_DWARF entry for `{fn_name}`+{off_in_fn:#x} has no matching FDE"));
                };
                let fde = &eh.parsed.fdes[fde_idx];
                let cie = &eh.parsed.cies[fde.cie_idx];
                let fde_pers = cie.personality_off.and_then(|poff| {
                    eh.relocs.iter().find_map(|rel| {
                        if rel.offset == poff
                            && let ObjEhRelocTarget::Symbol(ref sym) = rel.target
                        {
                            Some(sym.clone())
                        } else {
                            None
                        }
                    })
                });
                let fde_lsda = fde.lsda_off.and_then(|loff| {
                    let sub_rel = eh.relocs.iter().find(|r| {
                        r.offset == loff && r.r_type == macho::ARM64_RELOC_SUBTRACTOR
                    });
                    eh.relocs.iter().find_map(|rel| {
                        if rel.offset == loff
                            && rel.r_type == macho::ARM64_RELOC_UNSIGNED
                            && let ObjEhRelocTarget::Lsda { offset } = rel.target
                        {
                            let base_off = i64::try_from(offset).ok()?;
                            let resolved = if let Some(sub) = sub_rel {
                                let ObjEhRelocTarget::EhFrame { offset: sub_off } = sub.target else {
                                    return None;
                                };
                                let delta = i64::try_from(loff)
                                    .ok()?
                                    .checked_sub(i64::try_from(sub_off).ok()?)?;
                                base_off.checked_add(rel.addend)?.checked_add(delta)?
                            } else {
                                base_off.checked_add(rel.addend)?
                            };
                            usize::try_from(resolved).ok()
                        } else {
                            None
                        }
                    })
                });
                // Fail closed if the CIE/FDE declares a personality or LSDA field we couldn't resolve.
                let pers_ok = cie.personality_off.is_none() || fde_pers.is_some();
                let lsda_ok = fde.lsda_off.is_none()
                    || fde_lsda.is_some_and(|off| off < lsda_section.len());
                let synthesized = if pers_ok && lsda_ok {
                    synthesize_arm64_compact_from_fde(cie, fde)
                } else {
                    None
                };
                if let Some(ranges) = by_func.get_mut(&fn_name)
                    && let Some(r) = ranges.get_mut(range_idx)
                {
                    if let Some(mut enc) = synthesized {
                        let pers = r.personality.clone().or(fde_pers);
                        let lsda = r.lsda_off.or(fde_lsda);
                        if lsda.is_some() && pers.is_none() {
                            r.dwarf_fde_idx = Some(fde_idx);
                        } else {
                            if let Some(off) = lsda {
                                enc |= HAS_LSDA;
                                lsda_atom_bounds.push(off);
                            }
                            r.encoding = enc;
                            r.personality = pers;
                            r.lsda_off = lsda;
                            r.dwarf_fde_idx = None;
                        }
                    } else {
                        r.dwarf_fde_idx = Some(fde_idx);
                    }
                }
            }
            lsda_atom_bounds.sort_unstable();
            lsda_atom_bounds.dedup();
        }

        for ranges in by_func.values_mut() {
            ranges.sort_by_key(|r| r.offset_in_func);
        }

        Ok(Some(ObjUnwindTable {
            has_except_tab,
            lsda_section,
            lsda_atom_bounds,
            by_func,
            eh_frame,
        }))
    }

    pub(super) fn covers_func(&self, func: &ObjFunc) -> Result<&[FuncUnwindRange], String> {
        let Some(ranges) = self.by_func.get(&func.name) else {
            return Err(format!("missing __LD,__compact_unwind record for `{}`", func.name));
        };
        if ranges.is_empty() {
            return Err(format!("empty __LD,__compact_unwind records for `{}`", func.name));
        }
        let mut cursor = 0usize;
        for r in ranges {
            if r.offset_in_func != cursor {
                return Err(format!(
                    "non-contiguous unwind coverage for `{}` at +{:#x} (expected +{:#x})",
                    func.name, r.offset_in_func, cursor
                ));
            }
            cursor = cursor
                .checked_add(r.len)
                .ok_or_else(|| format!("unwind length overflow for `{}`", func.name))?;
        }
        if cursor > func.code.len() {
            return Err(format!(
                "unwind coverage ({cursor}) exceeds code len ({}) for `{}`",
                func.code.len(),
                func.name
            ));
        }
        if cursor < func.code.len() && !is_arm64_padding_tail(&func.code[cursor..]) {
            return Err(format!(
                "unwind coverage ({cursor}) leaves non-padding tail in `{}` ({} bytes)",
                func.name,
                func.code.len()
            ));
        }
        Ok(ranges)
    }

    pub(super) fn personality_names(&self) -> impl Iterator<Item = &str> {
        self.by_func
            .values()
            .flat_map(|rs| rs.iter())
            .filter_map(|r| r.personality.as_deref())
    }

    pub(super) fn lsda_bytes(&self, lsda_off: usize) -> Option<&[u8]> {
        if lsda_off >= self.lsda_section.len() {
            return None;
        }
        let next_idx = self.lsda_atom_bounds.partition_point(|&b| b <= lsda_off);
        let end = self
            .lsda_atom_bounds
            .get(next_idx)
            .copied()
            .unwrap_or(self.lsda_section.len());
        self.lsda_section.get(lsda_off..end)
    }

    pub(super) fn has_valid_unwind_for_roots(buf: &[u8], roots: &[&str]) -> bool {
        let Ok((sections, syms)) = parse_raw_macho_obj(buf) else {
            return false;
        };
        let Some(text_idx) = sections.iter().position(|s| s.seg == "__TEXT" && s.sect == "__text") else {
            return false;
        };
        let tsec = &sections[text_idx];
        let tnum = (text_idx + 1) as u8;
        let mut sym_starts: Vec<(usize, String)> = syms
            .iter()
            .filter(|s| {
                (s.n_type & macho::N_STAB) == 0
                    && (s.n_type & macho::N_TYPE) == macho::N_SECT
                    && s.n_sect == tnum
                    && !s.name.is_empty()
                    && !s.name.starts_with("ltmp")
                    && !s.name.starts_with("L")
            })
            .filter_map(|s| {
                let off = usize::try_from(s.n_value.checked_sub(tsec.addr)?).ok()?;
                (off < tsec.size as usize).then(|| (off, s.name.clone()))
            })
            .collect();
        sym_starts.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        sym_starts.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
        let text_len = tsec.size as usize;
        let mut func_spans = Vec::with_capacity(sym_starts.len());
        for i in 0..sym_starts.len() {
            let start = sym_starts[i].0;
            let end = sym_starts[i + 1..]
                .iter()
                .find(|(o, _)| *o > start)
                .map_or(text_len, |(o, _)| *o);
            if end > start {
                func_spans.push((start, end, sym_starts[i].1.clone()));
            }
        }
        let Ok(Some(table)) = Self::parse_inner(buf, &func_spans, false) else {
            return false;
        };
        let non_empty: Vec<&str> = roots.iter().copied().filter(|r| !r.is_empty()).collect();
        if non_empty.is_empty() {
            return false;
        }
        non_empty.into_iter().all(|root| {
            let prefixed = format!("_{root}");
            let Some(ranges) = table
                .by_func
                .get(root)
                .or_else(|| table.by_func.get(&prefixed))
                .or_else(|| root.strip_prefix('_').and_then(|s| table.by_func.get(s)))
            else {
                return false;
            };
            !ranges.is_empty()
                && ranges[0].offset_in_func == 0
                && ranges.iter().all(|r| (r.encoding & MODE_MASK) != ARM64_DWARF)
        })
    }
}

/// Decode the linked `__TEXT,__unwind_info` v1 record for `slot` using caller-supplied
/// first-level index rows `(func_off, second_level_off, lsda_off)`.
pub(super) fn linked_entry_with_index(
    info: &[u8],
    rows: &[(u32, u32, u32)],
    slot: &TextSlot,
    base: u64,
) -> Option<LinkedEntry> {
    if word(info, 0)? != 1 || rows.len() < 2 {
        return None;
    }
    let start = u32::try_from(slot.vmaddr.checked_sub(base)?).ok()?;
    let end = start.checked_add(u32::try_from(slot.slot_size).ok()?)?;
    for i in 1..rows.len() {
        let (first, second_off, lsda_start_u32) = rows[i - 1];
        let (limit, _, lsda_end_u32) = rows[i];
        if !(first..limit).contains(&start) {
            continue;
        }
        if end > limit || second_off == 0 {
            return None;
        }
        let page = info.get(second_off as usize..)?;
        let (address, encoding) = page_encoding(info, page, first, start, end)?;
        let lsda_start = lsda_start_u32 as usize;
        let lsda_end = lsda_end_u32 as usize;
        let descriptors = info.get(lsda_start..lsda_end)?;
        let (descriptors, []) = descriptors.as_chunks::<8>() else {
            return None;
        };
        let mut matching = descriptors
            .iter()
            .enumerate()
            .filter(|(_, r)| word(*r, 0).is_some_and(|v| (address..end).contains(&v)));
        if is_plain_compact_frame(encoding) {
            return matching.next().is_none().then_some(LinkedEntry {
                encoding,
                personality_index: 0,
                lsda_off: 0,
                lsda_entry_rel_off: None,
                personality_off: 0,
                exact_start: address == start,
            });
        }
        let p = (encoding & PERSONALITY_MASK) >> 28;
        if p == 0 || p > word(info, 16)? {
            return None;
        }
        let personality_off = word(info, word(info, 12)? as usize + (p as usize - 1) * 4)?;
        let (lsda_off, lsda_entry_rel_off) = if (encoding & HAS_LSDA) != 0 {
            let (desc_idx, descriptor) = matching.next()?;
            if word(descriptor, 0)? != start || matching.next().is_some() {
                return None;
            }
            (word(descriptor, 4)?, Some(lsda_start + desc_idx * 8))
        } else {
            if matching.next().is_some() {
                return None;
            }
            (0, None)
        };
        return Some(LinkedEntry {
            encoding: encoding & !PERSONALITY_MASK,
            personality_index: p,
            lsda_off,
            lsda_entry_rel_off,
            personality_off,
            exact_start: address == start,
        });
    }
    None
}

fn page_encoding(info: &[u8], page: &[u8], first: u32, start: u32, end: u32) -> Option<(u32, u32)> {
    let kind = word(page, 0)?;
    let entries = page.get(half(page, 4)?..)?;
    let mut covering = None;
    let mut previous = None;
    for i in 0..half(page, 6)? {
        let address = match kind {
            2 => word(entries, i * 8)?,
            3 => first.checked_add(word(entries, i * 4)? & 0x00ff_ffff)?,
            _ => return None,
        };
        if previous.map_or(address != first, |prev| address <= prev) {
            return None;
        }
        previous = Some(address);
        if address <= start {
            covering = Some((address, i));
        } else if address < end {
            return None;
        }
    }
    let (address, i) = covering?;
    let encoding = if kind == 2 {
        word(entries, i * 8 + 4)?
    } else {
        let index = word(entries, i * 4)? >> 24;
        let common = word(info, 8)?;
        if index < common {
            word(info, word(info, 4)? as usize + index as usize * 4)?
        } else {
            let local = (index - common) as usize;
            if local >= half(page, 10)? {
                return None;
            }
            word(page, half(page, 8)? + local * 4)?
        }
    };
    Some((address, encoding))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_cie_and_fde(fde_cfi: &[u8]) -> (ParsedCie, ParsedFde) {
        // Initial CIE CFI: DW_CFA_def_cfa (reg=31 SP, off=0).
        let cie = ParsedCie {
            start: 0,
            end: 3,
            code_align: 4,
            data_align: -8,
            ret_reg: 30,
            fde_encoding: 0,
            lsda_encoding: 0xFF,
            personality_off: None,
            initial_cfi_rel: 0,
            has_z: true,
            bytes: vec![0x0C, 31, 0],
        };
        let fde = ParsedFde {
            start: 0,
            end: fde_cfi.len(),
            is_dwarf64: false,
            cie_idx: 0,
            cie_ptr_off: 0,
            pc_begin_off: 0,
            pc_width: 8,
            fde_encoding: 0,
            raw_pc_begin: 0,
            pc_range: 64,
            lsda_off: None,
            cfi_rel: 0,
            bytes: fde_cfi.to_vec(),
        };
        (cie, fde)
    }

    #[test]
    fn synth_rejects_shrink_wrap_cold_panic_remember_state_before_setup() {
        // Fast frameless path then DW_CFA_remember_state before any frame setup, followed by
        // cold branch setting up a 32-byte stack frame and restoring state.
        let (cie, fde) = mk_cie_and_fde(&[
            0x42, // DW_CFA_advance_loc 2 (pc_off = 8)
            0x0A, // DW_CFA_remember_state (before any frame setup -> must reject!)
            0x0E, 32, // DW_CFA_def_cfa_offset 32
            0x42, // DW_CFA_advance_loc 2
            0x0B, // DW_CFA_restore_state
        ]);
        assert_eq!(synthesize_arm64_compact_from_fde(&cie, &fde), None);
    }

    #[test]
    fn synth_rejects_delayed_prologue_advance_loc_12() {
        // Advance 3 instructions (3 * code_align=4 = 12 bytes) before first CFA mutation.
        let (cie, fde) = mk_cie_and_fde(&[
            0x43, // DW_CFA_advance_loc 3 (pc_off = 12 > 4)
            0x0E, 32, // DW_CFA_def_cfa_offset 32
        ]);
        assert_eq!(synthesize_arm64_compact_from_fde(&cie, &fde), None);
    }

    #[test]
    fn synth_accepts_frameless_def_cfa_sp_zero_epilogue() {
        // Standard frameless 32-byte stack frame whose epilogue uses DW_CFA_def_cfa(31, 0).
        let (cie, fde) = mk_cie_and_fde(&[
            0x41, // DW_CFA_advance_loc 1 (pc_off = 4)
            0x0E, 32, // DW_CFA_def_cfa_offset 32
            0x48, // DW_CFA_advance_loc 8 (body)
            0x0C, 31, 0, // DW_CFA_def_cfa(SP, 0) -> epilogue
        ]);
        assert_eq!(
            synthesize_arm64_compact_from_fde(&cie, &fde),
            Some(ARM64_FRAMELESS | ((32 / 16) << 12))
        );
    }

    #[test]
    fn synth_accepts_frameless_two_step_epilogue_32_16_0() {
        // Frameless 32-byte frame unwound in two SP steps: 32 -> 16 -> 0.
        let (cie, fde) = mk_cie_and_fde(&[
            0x41, // DW_CFA_advance_loc 1 (pc_off = 4)
            0x0E, 32, // DW_CFA_def_cfa_offset 32
            0x48, // DW_CFA_advance_loc 8 (body)
            0x0E, 16, // DW_CFA_def_cfa_offset 16 (epilogue step 1)
            0x41, // DW_CFA_advance_loc 1
            0x0E, 0, // DW_CFA_def_cfa_offset 0 (epilogue step 2)
        ]);
        assert_eq!(
            synthesize_arm64_compact_from_fde(&cie, &fde),
            Some(ARM64_FRAMELESS | ((32 / 16) << 12))
        );
    }

    #[test]
    fn synth_rejects_mid_body_sp_push_pop_and_cold_framed_post_epilogue() {
        // Case A: mid-body outgoing-arg SP push/pop in a frameless function (32 -> 48 -> 32 -> 0).
        let (cie_a, fde_a) = mk_cie_and_fde(&[
            0x41, 0x0E, 32, // pc=4:  SP+32
            0x44, 0x0E, 48, // pc=20: SP+48 (16-byte gap > 8 -> must reject)
            0x42, 0x0E, 32, // pc=28: SP+32
            0x48, 0x0E, 0,  // pc=60: SP+0
        ]);
        assert_eq!(synthesize_arm64_compact_from_fde(&cie_a, &fde_a), None);

        // Case B: early-return epilogue followed by cold framed block without RememberState.
        let (cie_b, fde_b) = mk_cie_and_fde(&[
            0x41, 0x0E, 16,             // pc=4:  SP+16
            0x42, 0x0E, 0,              // pc=12: SP+0 (epilogue)
            0x41, 0x0E, 32,             // pc=16: cold block re-grows stack!
            0x9E, 1, 0x9D, 2,           // saves x30, x29
            0x0C, 29, 16,               // switches CFA to FP+16
        ]);
        assert_eq!(synthesize_arm64_compact_from_fde(&cie_b, &fde_b), None);

        // Case C: delayed mid-function frame setup after initial SP adjust at pc=4.
        let (cie_c, fde_c) = mk_cie_and_fde(&[
            0x41, 0x0E, 16,   // pc=4:  SP+16
            0x4A,             // pc=44: 10 instructions later
            0x9E, 1, 0x9D, 2, // saves x30, x29 mid-function
            0x0C, 29, 16,     // switches CFA to FP+16
        ]);
        assert_eq!(synthesize_arm64_compact_from_fde(&cie_c, &fde_c), None);

        // Zero code_align must be rejected so pc_off cannot freeze at 0.
        let (mut cie_z, fde_z) = mk_cie_and_fde(&[0x41, 0x0E, 32, 0x48, 0x0E, 0]);
        cie_z.code_align = 0;
        assert_eq!(synthesize_arm64_compact_from_fde(&cie_z, &fde_z), None);
    }

    #[test]
    fn synth_accepts_framed_multi_pair_prologue_and_early_epilogue() {
        // Mirrors LLVM's standard ARM64 frame prologue for `std::env::Args::next`:
        // pc=4: sub sp, #80; pc=20 (gap=16 for 3 stp + add x29): fp+16 & x30/x29/x19..x22;
        // remember_state -> early epilogue (gap=16 for 3 ldp + add sp) -> restore_state.
        let (cie, fde) = mk_cie_and_fde(&[
            0x41, 0x0E, 80,           // pc=4:  CFA = SP + 80
            0x44,                     // pc=20: advance 16 bytes (3 stp + add x29)
            0x0C, 29, 16,             // CFA = FP + 16
            0x9E, 1, 0x9D, 2,         // x30 @ -8, x29 @ -16
            0x93, 3, 0x94, 4,         // x19 @ -24, x20 @ -32
            0x95, 5, 0x96, 6,         // x21 @ -40, x22 @ -48
            0x0A,                     // DW_CFA_remember_state
            0x48,                     // body
            0x0C, 31, 80,             // epilogue start: CFA = SP + 80
            0x44,                     // epilogue advance 16 bytes (3 ldp + add sp)
            0x0E, 0,                  // CFA = SP + 0
            0xDE, 0xDD, 0xD3, 0xD4, 0xD5, 0xD6, // restore x30, x29, x19..x22
            0x41, 0x0B,               // DW_CFA_restore_state for cold panic tail
        ]);
        assert_eq!(
            synthesize_arm64_compact_from_fde(&cie, &fde),
            Some(ARM64_FRAME | 0x0000_0001 | 0x0000_0002),
        );
    }
}
