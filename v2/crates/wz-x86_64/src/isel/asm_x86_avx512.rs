//! Table-driven AVX-VNNI-INT8/16 and full AVX-512 (F, BW, DQ, CD, VL, IFMA, VBMI,
//! VBMI2, VNNI, BITALG, BF16, FP16, VP2INTERSECT) inline assembly parser and encoder.
//!
//! All 322 opcode specs + opmask `kmov*` + `vmovw` are byte-verified against LLVM 22.

use wz_regalloc::PRegSet;

use crate::CodegenError;
use crate::enc::Assembler;
use crate::enc::encode::Encoder;
use crate::enc::regs::{Gpr, GprSize, KReg, VecReg, VecWidth};
use crate::regs::{preg_gpr, preg_k};
use crate::vcode::{AsmOperand, AsmRegRef, AsmVecRegRef};

use super::super::asm::{ArgSlot, parse_operand};
use super::{emit_mem_modrm, emit_vex3, parse_vsib_operand, require_low16_vec};

#[path = "asm_x86_avx512_table.rs"]
mod table;

pub use table::DispScale;
use table::{EVEX_TABLE, FL_COMPLEX_NO_ALIAS, FL_HAS_VEX, FL_NARROW_SRC, FL_SCALAR, Form};

/// Opmask register move kind (`kmovb`/`kmovw`/`kmovd`/`kmovq`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum KMovWidth {
    B,
    W,
    D,
    Q,
}

/// Rounding / SAE override encoded in EVEX `b` + `L'L`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum RoundSae {
    /// No rounding / SAE override (`EVEX.b = 0`).
    None,
    /// `{sae}` (`EVEX.b = 1, L'L = 0`).
    Sae,
    /// `{rn-sae}` (`0`), `{rd-sae}` (`1`), `{ru-sae}` (`2`), `{rz-sae}` (`3`).
    Round(u8),
}

/// One parsed AVX-512 / AVX-VNNI / opmask inline assembly instruction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Avx512AsmInst {
    /// `kmov{b,w,d,q} kN, r` / `r, kN` / `kN, kM`.
    KMov {
        width: KMovWidth,
        dst_k: Option<u8>,
        src_k: Option<u8>,
        gpr: Option<AsmRegRef>,
    },
    /// AVX-512FP16 `vmovw xmm, r32` (`from_gpr=true`) or `vmovw r32, xmm` (`from_gpr=false`).
    VMovW {
        from_gpr: bool,
        vec: AsmVecRegRef,
        gpr: AsmRegRef,
    },
    /// VEX-encoded 3-op (`vpdpbssd`..`vpdpwuuds` or `{vex} vpmadd52*` / `{vex} vpdp*`).
    Vex3 {
        mm: u8,
        pp: u8,
        w: bool,
        l: bool,
        op: u8,
        dst: AsmVecRegRef,
        src1: AsmVecRegRef,
        rm: AsmOperand,
    },
    /// General EVEX vector instruction (RM or MR, 2-op or 3-op, optional imm8, optional mask/z/rounding).
    EvexVec {
        mm: u8,
        pp: u8,
        w: bool,
        op: u8,
        vl: VecWidth,
        disp_scale: DispScale,
        /// `false` = RM (`reg=dst, rm=src`), `true` = MR (`reg=src, rm=dst`).
        is_mr: bool,
        /// Complex FP16 FMA/mul (`dst == src1 || dst == src2` is architectural `#UD`).
        no_dst_alias: bool,
        mask_k: u8,
        zeroing: bool,
        round: RoundSae,
        reg_op: AsmVecRegRef,
        vvvv: Option<AsmVecRegRef>,
        rm: AsmOperand,
        imm: Option<u8>,
    },
    /// EVEX instruction writing an opmask register (`vcmp*`, `vfpclass*`, `vpshufbitqmb`, `vp2intersect*`).
    EvexKDst {
        mm: u8,
        pp: u8,
        w: bool,
        op: u8,
        vl: VecWidth,
        disp_scale: DispScale,
        kdst: u8,
        /// `true` for `vp2intersectd`/`vp2intersectq` (writes pair `(kdst, kdst+1)`).
        writes_pair: bool,
        mask_k: u8,
        round: RoundSae,
        vvvv: Option<AsmVecRegRef>,
        rm: AsmOperand,
        imm: Option<u8>,
    },
    /// EVEX `vcvt[t]{ss,sd,sh}2[u]si gpr32/64, xmm/mem [, {rn-sae}/{sae}]`.
    EvexGprFromVec {
        mm: u8,
        pp: u8,
        w: bool,
        op: u8,
        disp_scale: DispScale,
        round: RoundSae,
        dst: AsmRegRef,
        src: AsmOperand,
    },
    /// EVEX `vcvt[u]si2{ss,sd,sh} xmm, xmm, gpr32/64 [, {rn-sae}]`.
    EvexVecFromGpr {
        mm: u8,
        pp: u8,
        w: bool,
        op: u8,
        round: RoundSae,
        dst: AsmVecRegRef,
        src1: AsmVecRegRef,
        gpr: AsmRegRef,
    },
    /// EVEX `v[u]comi{ss,sd,sh} xmm, xmm/mem [, {sae}]`.
    EvexComi {
        mm: u8,
        pp: u8,
        w: bool,
        op: u8,
        disp_scale: DispScale,
        round: RoundSae,
        a: AsmVecRegRef,
        b: AsmOperand,
    },
    /// EVEX VSIB gather or scatter (`v[p]gather*` / `v[p]scatter*`).
    EvexVsib {
        op: u8,
        w: bool,
        vl: VecWidth,
        elem_bytes: u8,
        is_gather: bool,
        mask_k: u8,
        vec: AsmVecRegRef,
        base: AsmRegRef,
        vindex: AsmVecRegRef,
        scale: u8,
        disp: i32,
    },
}

impl Avx512AsmInst {
    #[cfg(test)]
    pub(super) fn requires_low16_vec(&self) -> bool {
        matches!(self, Self::Vex3 { .. })
    }
}

fn rec_gpr(r: AsmRegRef, out_gprs: &mut PRegSet) {
    if let AsmRegRef::Fixed(g) = r {
        out_gprs.insert(preg_gpr(g));
    }
}

fn rec_vec(r: AsmVecRegRef, out_vec_banks: &mut u32) {
    if let AsmVecRegRef::Fixed(v) = r
        && v.enc() < 32
    {
        *out_vec_banks |= 1u32 << v.enc();
    }
}

fn rec_k(k: u8, out_gprs: &mut PRegSet) {
    if k > 0
        && let Some(kr) = KReg::from_enc(k)
    {
        out_gprs.insert(preg_k(kr));
    }
}

fn rec_op(
    op: &AsmOperand,
    out_gprs: &mut PRegSet,
    out_vec_banks: &mut u32,
    uses_wide_avx: &mut bool,
) {
    match *op {
        AsmOperand::Reg { reg, .. } => rec_gpr(reg, out_gprs),
        AsmOperand::MemBaseDisp { base, .. } => rec_gpr(base, out_gprs),
        AsmOperand::VecReg { reg, width } => {
            rec_vec(reg, out_vec_banks);
            if matches!(width, VecWidth::V256 | VecWidth::V512) {
                *uses_wide_avx = true;
            }
        }
        AsmOperand::Imm(_) => {}
    }
}

pub(super) fn collect_avx512_literal_fixed_regs(
    inst: &Avx512AsmInst,
    out_gprs: &mut PRegSet,
    out_vec_banks: &mut u32,
    uses_wide_avx: &mut bool,
) {
    match inst {
        Avx512AsmInst::KMov {
            dst_k, src_k, gpr, ..
        } => {
            if let Some(k) = dst_k {
                rec_k(*k, out_gprs);
            }
            if let Some(k) = src_k {
                rec_k(*k, out_gprs);
            }
            if let Some(g) = gpr {
                rec_gpr(*g, out_gprs);
            }
        }
        Avx512AsmInst::VMovW { vec, gpr, .. } => {
            rec_vec(*vec, out_vec_banks);
            rec_gpr(*gpr, out_gprs);
        }
        Avx512AsmInst::Vex3 {
            l, dst, src1, rm, ..
        } => {
            if *l {
                *uses_wide_avx = true;
            }
            rec_vec(*dst, out_vec_banks);
            rec_vec(*src1, out_vec_banks);
            rec_op(rm, out_gprs, out_vec_banks, uses_wide_avx);
        }
        Avx512AsmInst::EvexVec {
            vl,
            mask_k,
            reg_op,
            vvvv,
            rm,
            ..
        } => {
            if matches!(vl, VecWidth::V256 | VecWidth::V512) {
                *uses_wide_avx = true;
            }
            rec_k(*mask_k, out_gprs);
            rec_vec(*reg_op, out_vec_banks);
            if let Some(v) = vvvv {
                rec_vec(*v, out_vec_banks);
            }
            rec_op(rm, out_gprs, out_vec_banks, uses_wide_avx);
        }
        Avx512AsmInst::EvexKDst {
            vl,
            kdst,
            writes_pair,
            mask_k,
            vvvv,
            rm,
            ..
        } => {
            if matches!(vl, VecWidth::V256 | VecWidth::V512) {
                *uses_wide_avx = true;
            }
            rec_k(*kdst, out_gprs);
            if *writes_pair {
                rec_k(kdst + 1, out_gprs);
            }
            rec_k(*mask_k, out_gprs);
            if let Some(v) = vvvv {
                rec_vec(*v, out_vec_banks);
            }
            rec_op(rm, out_gprs, out_vec_banks, uses_wide_avx);
        }
        Avx512AsmInst::EvexGprFromVec { dst, src, .. } => {
            rec_gpr(*dst, out_gprs);
            rec_op(src, out_gprs, out_vec_banks, uses_wide_avx);
        }
        Avx512AsmInst::EvexVecFromGpr { dst, src1, gpr, .. } => {
            rec_vec(*dst, out_vec_banks);
            rec_vec(*src1, out_vec_banks);
            rec_gpr(*gpr, out_gprs);
        }
        Avx512AsmInst::EvexComi { a, b, .. } => {
            rec_vec(*a, out_vec_banks);
            rec_op(b, out_gprs, out_vec_banks, uses_wide_avx);
        }
        Avx512AsmInst::EvexVsib {
            vl,
            mask_k,
            vec,
            base,
            vindex,
            ..
        } => {
            if matches!(vl, VecWidth::V256 | VecWidth::V512) {
                *uses_wide_avx = true;
            }
            rec_k(*mask_k, out_gprs);
            rec_vec(*vec, out_vec_banks);
            rec_gpr(*base, out_gprs);
            rec_vec(*vindex, out_vec_banks);
        }
    }
}

fn parse_kreg(s: &str, slots: &[ArgSlot]) -> Option<u8> {
    let trimmed = s.trim();
    let stripped = trimmed
        .strip_prefix("%%")
        .or_else(|| trimmed.strip_prefix('%'))
        .unwrap_or(trimmed);
    if let Some((idx, None)) = super::parse_placeholder(stripped)
        && let Some(ArgSlot::FixedKReg(k)) = slots.get(idx).copied()
    {
        return Some(k.enc());
    }
    let lower = stripped.to_ascii_lowercase();
    let rest = lower.strip_prefix('k')?;
    if rest.len() == 1 {
        let d = rest.as_bytes()[0];
        if (b'0'..=b'7').contains(&d) {
            return Some(d - b'0');
        }
    }
    None
}

fn parse_round_decorator(s: &str) -> Option<RoundSae> {
    match s.trim().to_ascii_lowercase().as_str() {
        "{sae}" => Some(RoundSae::Sae),
        "{rn-sae}" => Some(RoundSae::Round(0)),
        "{rd-sae}" => Some(RoundSae::Round(1)),
        "{ru-sae}" => Some(RoundSae::Round(2)),
        "{rz-sae}" => Some(RoundSae::Round(3)),
        _ => None,
    }
}

/// Strips trailing `{kN}` / `{z}` decorators from an operand string (from the right so
/// placeholders like `{0}` at the start remain untouched).
fn strip_mask_decorators<'a>(raw: &'a str, slots: &[ArgSlot]) -> (&'a str, u8, bool) {
    let mut s = raw.trim();
    let mut mask_k = 0u8;
    let mut zeroing = false;
    loop {
        let trimmed = s.trim_end();
        if let Some(rest) = trimmed.strip_suffix("{z}").or_else(|| trimmed.strip_suffix("{Z}")) {
            zeroing = true;
            s = rest.trim_end();
            continue;
        }
        if trimmed.ends_with('}') && trimmed.len() >= 4 {
            // Find matching outer `{` accounting for nested `{${N}}` placeholders.
            let bytes = trimmed.as_bytes();
            let mut depth = 0i32;
            let mut open = None;
            for idx in (0..bytes.len()).rev() {
                if bytes[idx] == b'}' {
                    depth += 1;
                } else if bytes[idx] == b'{' {
                    depth -= 1;
                    if depth == 0 {
                        open = Some(idx);
                        break;
                    }
                }
            }
            if let Some(lbrace) = open {
                // Do not strip the leading operand placeholder itself (`${0}` / `{0}`).
                if lbrace == 0 || (lbrace == 1 && bytes[0] == b'$') {
                    break;
                }
                let inner = trimmed[lbrace + 1..trimmed.len() - 1].trim();
                if let Some(k) = parse_kreg(inner, slots) {
                    mask_k = k;
                    s = trimmed[..lbrace].trim_end();
                    continue;
                }
            }
        }
        break;
    }
    (s, mask_k, zeroing)
}

fn strip_vec_mem_ptr(raw: &str) -> (&str, Option<VecWidth>) {
    let s = raw.trim();
    let lower = s.to_ascii_lowercase();
    for (pfx, w) in [
        ("zmmword ptr", VecWidth::V512),
        ("ymmword ptr", VecWidth::V256),
        ("xmmword ptr", VecWidth::V128),
    ] {
        if lower.starts_with(pfx) {
            let after = &s[pfx.len()..];
            if after.starts_with(char::is_whitespace) || after.starts_with('[') {
                return (after.trim(), Some(w));
            }
        }
    }
    (s, None)
}

fn parse_op_ext_with_mem_width(
    raw: &str,
    att_syntax: bool,
    slots: &[ArgSlot],
) -> Result<(AsmOperand, Option<VecWidth>), CodegenError> {
    let (stripped, mem_w) = if att_syntax {
        (raw, None)
    } else {
        strip_vec_mem_ptr(raw)
    };
    Ok((parse_operand(stripped, att_syntax, slots)?, mem_w))
}

fn parse_op_ext(raw: &str, att_syntax: bool, slots: &[ArgSlot]) -> Result<AsmOperand, CodegenError> {
    parse_op_ext_with_mem_width(raw, att_syntax, slots).map(|(op, _)| op)
}

fn check_round_sae(
    m: &str,
    round: RoundSae,
    is_mem: bool,
    is_scalar: bool,
    vl: VecWidth,
) -> Result<(), CodegenError> {
    if round != RoundSae::None {
        if is_mem {
            return Err(CodegenError::unsupported(&format!(
                "`{m}` rounding/SAE cannot be used with memory operand"
            )));
        }
        if !is_scalar && vl != VecWidth::V512 {
            return Err(CodegenError::unsupported(&format!(
                "`{m}` packed rounding/SAE requires 512-bit vector width"
            )));
        }
    }
    Ok(())
}

fn parse_imm8(op: AsmOperand, mnem: &str) -> Result<u8, CodegenError> {
    let AsmOperand::Imm(v) = op else {
        return Err(CodegenError::unsupported(&format!(
            "`{mnem}` requires imm8 operand"
        )));
    };
    u8::try_from(v)
        .or_else(|_| i8::try_from(v).map(|x| x as u8))
        .map_err(|_| CodegenError::unsupported(&format!("`{mnem}` imm8 out of range")))
}

fn max_width(a: Option<VecWidth>, b: Option<VecWidth>, c: Option<VecWidth>) -> VecWidth {
    let mut best = VecWidth::V128;
    for w in [a, b, c].into_iter().flatten() {
        if (w as u8) > (best as u8) {
            best = w;
        }
    }
    best
}

/// Returns `true` when this statement explicitly requests EVEX/AVX-512/opmask/VEX-override
/// handling and must bypass the legacy SSE/VEX tables in `asm_x86_ext.rs`.
pub(super) fn is_avx512_priority(
    mnem: &str,
    raw_operands: &[&str],
    att_syntax: bool,
    slots: &[ArgSlot],
) -> bool {
    if matches!(
        mnem,
        "{evex}" | "{vex}" | "kmovb" | "kmovw" | "kmovd" | "kmovq" | "vmovw"
    ) {
        return true;
    }
    // 2-operand gather/scatter is always EVEX (AVX2 gather has 3 operands).
    if raw_operands.len() == 2
        && (mnem.starts_with("vpgather")
            || mnem.starts_with("vgather")
            || mnem.starts_with("vpscatter")
            || mnem.starts_with("vscatter"))
    {
        return true;
    }
    for op in raw_operands {
        if parse_round_decorator(op).is_some() {
            return true;
        }
        let (base, k, z) = strip_mask_decorators(op, slots);
        if k != 0 || z || parse_kreg(base, slots).is_some() {
            return true;
        }
        let lower = op.to_ascii_lowercase();
        if lower.contains("zmm") || lower.contains("{k") || lower.contains("{%k") {
            return true;
        }
        // Check if operand resolves to V512 (`zmm_reg`) or literal EVEX-only `xmm16..31`/`ymm16..31`.
        if let Ok(AsmOperand::VecReg { reg, width }) = parse_op_ext(base, att_syntax, slots)
            && (width == VecWidth::V512
                || matches!(reg, AsmVecRegRef::Fixed(v) if v.enc() >= 16))
        {
            return true;
        }
    }
    false
}

pub(super) fn try_parse_avx512_statement(
    mnem: &str,
    raw_operands: &[&str],
    att_syntax: bool,
    slots: &[ArgSlot],
    priority: bool,
    allow_evex: bool,
    allow_evex_vl: bool,
) -> Result<Option<Avx512AsmInst>, CodegenError> {
    let mut force_vex = false;
    let mut eff_mnem = mnem;
    let mut owned_ops: Vec<&str>;
    let ops: &[&str] = if (mnem == "{evex}" || mnem == "{vex}") && !raw_operands.is_empty() {
        force_vex = mnem == "{vex}";
        let first = raw_operands[0].trim();
        let split = first
            .find(char::is_whitespace)
            .ok_or_else(|| CodegenError::unsupported(&format!("missing mnemonic after `{mnem}`")))?;
        eff_mnem = &first[..split];
        owned_ops = Vec::with_capacity(raw_operands.len());
        owned_ops.push(first[split..].trim());
        owned_ops.extend_from_slice(&raw_operands[1..]);
        &owned_ops
    } else {
        raw_operands
    };
    let lower_mnem = eff_mnem.to_ascii_lowercase();
    let m = lower_mnem.as_str();

    // 1. Opmask `kmovb`/`kmovw`/`kmovd`/`kmovq`.
    if let Some(kw) = match m {
        "kmovb" => Some(KMovWidth::B),
        "kmovw" => Some(KMovWidth::W),
        "kmovd" => Some(KMovWidth::D),
        "kmovq" => Some(KMovWidth::Q),
        _ => None,
    } {
        if ops.len() != 2 {
            return Err(CodegenError::unsupported(&format!("`{m}` expects 2 operands")));
        }
        let (d_s, s_s) = if att_syntax {
            (ops[1], ops[0])
        } else {
            (ops[0], ops[1])
        };
        let dk = parse_kreg(d_s, slots);
        let sk = parse_kreg(s_s, slots);
        return match (dk, sk) {
            (Some(d), Some(s)) => Ok(Some(Avx512AsmInst::KMov {
                width: kw,
                dst_k: Some(d),
                src_k: Some(s),
                gpr: None,
            })),
            (Some(d), None) => {
                let AsmOperand::Reg { reg, size } = parse_operand(s_s, att_syntax, slots)? else {
                    return Err(CodegenError::unsupported(&format!(
                        "`{m}` source must be GPR or kreg"
                    )));
                };
                let want = if kw == KMovWidth::Q { GprSize::B64 } else { GprSize::B32 };
                if size != want {
                    return Err(CodegenError::unsupported(&format!(
                        "`{m}` requires {want:?} GPR operand"
                    )));
                }
                Ok(Some(Avx512AsmInst::KMov {
                    width: kw,
                    dst_k: Some(d),
                    src_k: None,
                    gpr: Some(reg),
                }))
            }
            (None, Some(s)) => {
                let AsmOperand::Reg { reg, size } = parse_operand(d_s, att_syntax, slots)? else {
                    return Err(CodegenError::unsupported(&format!(
                        "`{m}` dst must be GPR or kreg"
                    )));
                };
                let want = if kw == KMovWidth::Q { GprSize::B64 } else { GprSize::B32 };
                if size != want {
                    return Err(CodegenError::unsupported(&format!(
                        "`{m}` requires {want:?} GPR operand"
                    )));
                }
                Ok(Some(Avx512AsmInst::KMov {
                    width: kw,
                    dst_k: None,
                    src_k: Some(s),
                    gpr: Some(reg),
                }))
            }
            (None, None) => Err(CodegenError::unsupported(&format!(
                "`{m}` requires at least one k0..k7 operand"
            ))),
        };
    }

    // 2. AVX-512FP16 `vmovw xmm, r32` / `vmovw r32, xmm`.
    if m == "vmovw" && ops.len() == 2 {
        let (d_s, s_s) = if att_syntax {
            (ops[1], ops[0])
        } else {
            (ops[0], ops[1])
        };
        let d_op = parse_operand(d_s, att_syntax, slots)?;
        let s_op = parse_operand(s_s, att_syntax, slots)?;
        return match (d_op, s_op) {
            (
                AsmOperand::VecReg { reg: vec, width: VecWidth::V128 },
                AsmOperand::Reg { reg: gpr, size: GprSize::B32 },
            ) => Ok(Some(Avx512AsmInst::VMovW {
                from_gpr: true,
                vec,
                gpr,
            })),
            (
                AsmOperand::Reg { reg: gpr, size: GprSize::B32 },
                AsmOperand::VecReg { reg: vec, width: VecWidth::V128 },
            ) => Ok(Some(Avx512AsmInst::VMovW {
                from_gpr: false,
                vec,
                gpr,
            })),
            _ => Err(CodegenError::unsupported("`vmovw` expects xmm and r32")),
        };
    }

    let Some(spec) = EVEX_TABLE.iter().find(|s| s.mnem == m).copied() else {
        return Ok(None);
    };
    // In Step 6 (`!priority`), never steal unprefixed 128/256-bit VEX-capable mnemonics into EVEX,
    // and never emit EVEX when the target lacks the required AVX-512 feature.
    if !priority && !matches!(spec.form, Form::Vex3 | Form::Evex3AlsoVex) {
        if (spec.flags & FL_HAS_VEX) != 0 {
            return Ok(None);
        }
        let need_ok = if (spec.flags & FL_SCALAR) != 0 {
            allow_evex
        } else {
            allow_evex_vl
        };
        if !need_ok {
            return Ok(None);
        }
    }

    // Strip any `{rn-sae}`..`{sae}` operand regardless of position.
    let mut round = RoundSae::None;
    let mut clean_ops: Vec<&str> = Vec::with_capacity(ops.len());
    for &op in ops {
        if let Some(r) = parse_round_decorator(op) {
            round = r;
        } else {
            clean_ops.push(op);
        }
    }
    if att_syntax {
        clean_ops.reverse();
    }

    if clean_ops.is_empty() {
        return Err(CodegenError::unsupported(&format!("`{m}` missing operands")));
    }
    let (op0_base, mask_k, zeroing) = strip_mask_decorators(clean_ops[0], slots);
    if zeroing && mask_k == 0 {
        return Err(CodegenError::unsupported(&format!(
            "`{m}` zeroing {{z}} requires non-k0 mask"
        )));
    }

    // Handle VEX-only, `{vex}`-forced, or unprefixed Step-6 dual VEX/EVEX 3-op instructions.
    if spec.form == Form::Vex3 || (spec.form == Form::Evex3AlsoVex && (force_vex || !priority)) {
        if clean_ops.len() != 3 || mask_k != 0 || zeroing || round != RoundSae::None {
            return Err(CodegenError::unsupported(&format!(
                "VEX `{m}` requires 3 unmasked operands"
            )));
        }
        let AsmOperand::VecReg { reg: dst, width: dw } = parse_op_ext(op0_base, att_syntax, slots)?
        else {
            return Err(CodegenError::unsupported(&format!("`{m}` needs vec dst")));
        };
        let AsmOperand::VecReg { reg: src1, width: sw } =
            parse_op_ext(clean_ops[1], att_syntax, slots)?
        else {
            return Err(CodegenError::unsupported(&format!("`{m}` needs vec src1")));
        };
        let rm = parse_op_ext(clean_ops[2], att_syntax, slots)?;
        let rw = match rm {
            AsmOperand::VecReg { width, .. } => Some(width),
            AsmOperand::MemBaseDisp { .. } => None,
            _ => return Err(CodegenError::unsupported(&format!("`{m}` needs vec/mem rm"))),
        };
        if dw == VecWidth::V512 || sw == VecWidth::V512 || rw == Some(VecWidth::V512) {
            return Err(CodegenError::unsupported(&format!(
                "VEX `{m}` cannot use zmm registers"
            )));
        }
        let l = dw == VecWidth::V256 || sw == VecWidth::V256 || rw == Some(VecWidth::V256);
        return Ok(Some(Avx512AsmInst::Vex3 {
            mm: spec.mm,
            pp: spec.pp,
            w: spec.w,
            l,
            op: spec.op,
            dst,
            src1,
            rm,
        }));
    }

    match spec.form {
        Form::Vex3 => unreachable!(),
        Form::Evex3 | Form::Evex3AlsoVex | Form::Evex3Imm => {
            let expected = if spec.form == Form::Evex3Imm { 4 } else { 3 };
            if clean_ops.len() != expected {
                return Err(CodegenError::unsupported(&format!(
                    "`{m}` expects {expected} operands, got {}",
                    clean_ops.len()
                )));
            }
            let AsmOperand::VecReg { reg: dst, width: dw } =
                parse_op_ext(op0_base, att_syntax, slots)?
            else {
                return Err(CodegenError::unsupported(&format!("`{m}` needs vec dst")));
            };
            let AsmOperand::VecReg { reg: src1, width: sw } =
                parse_op_ext(clean_ops[1], att_syntax, slots)?
            else {
                return Err(CodegenError::unsupported(&format!("`{m}` needs vec src1")));
            };
            let rm = parse_op_ext(clean_ops[2], att_syntax, slots)?;
            let rw = match rm {
                AsmOperand::VecReg { width, .. } => Some(width),
                AsmOperand::MemBaseDisp { .. } => None,
                _ => return Err(CodegenError::unsupported(&format!("`{m}` needs vec/mem src2"))),
            };
            let imm = if spec.form == Form::Evex3Imm {
                Some(parse_imm8(parse_op_ext(clean_ops[3], att_syntax, slots)?, m)?)
            } else {
                None
            };
            let vl = max_width(Some(dw), Some(sw), rw);
            let is_mem = matches!(rm, AsmOperand::MemBaseDisp { .. });
            check_round_sae(m, round, is_mem, (spec.flags & FL_SCALAR) != 0, vl)?;
            let no_dst_alias = (spec.flags & FL_COMPLEX_NO_ALIAS) != 0;
            if no_dst_alias {
                if let (AsmVecRegRef::Fixed(d), AsmVecRegRef::Fixed(s1)) = (dst, src1)
                    && d == s1
                {
                    return Err(CodegenError::unsupported(&format!(
                        "`{m}` destination cannot alias src1"
                    )));
                }
                if let (AsmVecRegRef::Fixed(d), AsmOperand::VecReg { reg: AsmVecRegRef::Fixed(s2), .. }) =
                    (dst, rm)
                    && d == s2
                {
                    return Err(CodegenError::unsupported(&format!(
                        "`{m}` destination cannot alias src2"
                    )));
                }
            }
            Ok(Some(Avx512AsmInst::EvexVec {
                mm: spec.mm,
                pp: spec.pp,
                w: spec.w,
                op: spec.op,
                vl,
                disp_scale: spec.disp,
                is_mr: false,
                no_dst_alias,
                mask_k,
                zeroing,
                round,
                reg_op: dst,
                vvvv: Some(src1),
                rm,
                imm,
            }))
        }
        Form::Evex2 | Form::Evex2Imm => {
            let expected = if spec.form == Form::Evex2Imm { 3 } else { 2 };
            if clean_ops.len() != expected {
                return Err(CodegenError::unsupported(&format!(
                    "`{m}` expects {expected} operands"
                )));
            }
            let AsmOperand::VecReg { reg: dst, width: dw } =
                parse_op_ext(op0_base, att_syntax, slots)?
            else {
                return Err(CodegenError::unsupported(&format!("`{m}` needs vec dst")));
            };
            let (rm, mem_w) = parse_op_ext_with_mem_width(clean_ops[1], att_syntax, slots)?;
            let rw = match rm {
                AsmOperand::VecReg { width, .. } => Some(width),
                AsmOperand::MemBaseDisp { .. } => None,
                _ => return Err(CodegenError::unsupported(&format!("`{m}` needs vec/mem src"))),
            };
            let imm = if spec.form == Form::Evex2Imm {
                Some(parse_imm8(parse_op_ext(clean_ops[2], att_syntax, slots)?, m)?)
            } else {
                None
            };
            let is_mem = matches!(rm, AsmOperand::MemBaseDisp { .. });
            let vl = if is_mem && (spec.flags & FL_NARROW_SRC) != 0 {
                mem_w.ok_or_else(|| {
                    CodegenError::unsupported(&format!(
                        "`{m}` narrowing memory source requires xmmword/ymmword/zmmword ptr"
                    ))
                })?
            } else {
                max_width(Some(dw), rw, None)
            };
            check_round_sae(m, round, is_mem, (spec.flags & FL_SCALAR) != 0, vl)?;
            Ok(Some(Avx512AsmInst::EvexVec {
                mm: spec.mm,
                pp: spec.pp,
                w: spec.w,
                op: spec.op,
                vl,
                disp_scale: spec.disp,
                is_mr: false,
                no_dst_alias: false,
                mask_k,
                zeroing,
                round,
                reg_op: dst,
                vvvv: None,
                rm,
                imm,
            }))
        }
        Form::Evex2Mr | Form::Evex2MrImm => {
            let expected = if spec.form == Form::Evex2MrImm { 3 } else { 2 };
            if clean_ops.len() != expected {
                return Err(CodegenError::unsupported(&format!(
                    "`{m}` expects {expected} operands"
                )));
            }
            let dst = parse_op_ext(op0_base, att_syntax, slots)?;
            let dw = match dst {
                AsmOperand::VecReg { width, .. } => Some(width),
                AsmOperand::MemBaseDisp { .. } => None,
                _ => return Err(CodegenError::unsupported(&format!("`{m}` needs vec/mem dst"))),
            };
            let is_mem = matches!(dst, AsmOperand::MemBaseDisp { .. });
            if is_mem && zeroing {
                return Err(CodegenError::unsupported(&format!(
                    "`{m}` zeroing {{z}} is invalid on memory destination"
                )));
            }
            let AsmOperand::VecReg { reg: src, width: sw } =
                parse_op_ext(clean_ops[1], att_syntax, slots)?
            else {
                return Err(CodegenError::unsupported(&format!("`{m}` needs vec src")));
            };
            let imm = if spec.form == Form::Evex2MrImm {
                Some(parse_imm8(parse_op_ext(clean_ops[2], att_syntax, slots)?, m)?)
            } else {
                None
            };
            let vl = max_width(dw, Some(sw), None);
            check_round_sae(m, round, is_mem, (spec.flags & FL_SCALAR) != 0, vl)?;
            Ok(Some(Avx512AsmInst::EvexVec {
                mm: spec.mm,
                pp: spec.pp,
                w: spec.w,
                op: spec.op,
                vl,
                disp_scale: spec.disp,
                is_mr: true,
                no_dst_alias: false,
                mask_k,
                zeroing,
                round,
                reg_op: src,
                vvvv: None,
                rm: dst,
                imm,
            }))
        }
        Form::EvexK2Imm => {
            if clean_ops.len() != 3 {
                return Err(CodegenError::unsupported(&format!("`{m}` expects 3 operands")));
            }
            if zeroing || round != RoundSae::None {
                return Err(CodegenError::unsupported(&format!(
                    "`{m}` does not support {{z}} or rounding/SAE"
                )));
            }
            let kdst = parse_kreg(op0_base, slots)
                .ok_or_else(|| CodegenError::unsupported(&format!("`{m}` needs k0..7 dst")))?;
            let (rm, mem_w) = parse_op_ext_with_mem_width(clean_ops[1], att_syntax, slots)?;
            let vl = match rm {
                AsmOperand::VecReg { width, .. } => width,
                AsmOperand::MemBaseDisp { .. } => {
                    if (spec.flags & FL_SCALAR) != 0 {
                        VecWidth::V128
                    } else {
                        mem_w.ok_or_else(|| {
                            CodegenError::unsupported(&format!(
                                "`{m}` memory source requires xmmword/ymmword/zmmword ptr"
                            ))
                        })?
                    }
                }
                _ => return Err(CodegenError::unsupported(&format!("`{m}` needs vec/mem src"))),
            };
            let imm = parse_imm8(parse_op_ext(clean_ops[2], att_syntax, slots)?, m)?;
            Ok(Some(Avx512AsmInst::EvexKDst {
                mm: spec.mm,
                pp: spec.pp,
                w: spec.w,
                op: spec.op,
                vl,
                disp_scale: spec.disp,
                kdst,
                writes_pair: false,
                mask_k,
                round,
                vvvv: None,
                rm,
                imm: Some(imm),
            }))
        }
        Form::EvexK3 | Form::EvexK3Imm => {
            let expected = if spec.form == Form::EvexK3Imm { 4 } else { 3 };
            if clean_ops.len() != expected {
                return Err(CodegenError::unsupported(&format!(
                    "`{m}` expects {expected} operands"
                )));
            }
            if zeroing {
                return Err(CodegenError::unsupported(&format!(
                    "`{m}` k-destination cannot use zeroing {{z}}"
                )));
            }
            let kdst = parse_kreg(op0_base, slots)
                .ok_or_else(|| CodegenError::unsupported(&format!("`{m}` needs k0..7 dst")))?;
            let writes_pair = m.starts_with("vp2intersect");
            if writes_pair && (kdst % 2 != 0 || mask_k != 0) {
                return Err(CodegenError::unsupported(&format!(
                    "`{m}` requires even unmasked k-pair destination"
                )));
            }
            let AsmOperand::VecReg { reg: src1, width: sw } =
                parse_op_ext(clean_ops[1], att_syntax, slots)?
            else {
                return Err(CodegenError::unsupported(&format!("`{m}` needs vec src1")));
            };
            let rm = parse_op_ext(clean_ops[2], att_syntax, slots)?;
            let rw = match rm {
                AsmOperand::VecReg { width, .. } => Some(width),
                AsmOperand::MemBaseDisp { .. } => None,
                _ => return Err(CodegenError::unsupported(&format!("`{m}` needs vec/mem src2"))),
            };
            let imm = if spec.form == Form::EvexK3Imm {
                Some(parse_imm8(parse_op_ext(clean_ops[3], att_syntax, slots)?, m)?)
            } else {
                None
            };
            let vl = max_width(Some(sw), rw, None);
            if spec.form == Form::EvexK3 && round != RoundSae::None {
                return Err(CodegenError::unsupported(&format!(
                    "`{m}` does not support rounding/SAE"
                )));
            }
            check_round_sae(
                m,
                round,
                matches!(rm, AsmOperand::MemBaseDisp { .. }),
                (spec.flags & FL_SCALAR) != 0,
                vl,
            )?;
            Ok(Some(Avx512AsmInst::EvexKDst {
                mm: spec.mm,
                pp: spec.pp,
                w: spec.w,
                op: spec.op,
                vl,
                disp_scale: spec.disp,
                kdst,
                writes_pair,
                mask_k,
                round,
                vvvv: Some(src1),
                rm,
                imm,
            }))
        }
        Form::EvexGprFromVec => {
            if clean_ops.len() != 2 {
                return Err(CodegenError::unsupported(&format!("`{m}` expects 2 operands")));
            }
            if zeroing || mask_k != 0 {
                return Err(CodegenError::unsupported(&format!(
                    "`{m}` does not support opmask or {{z}}"
                )));
            }
            let AsmOperand::Reg { reg: dst, size } = parse_op_ext(op0_base, att_syntax, slots)?
            else {
                return Err(CodegenError::unsupported(&format!("`{m}` needs GPR dst")));
            };
            if !matches!(size, GprSize::B32 | GprSize::B64) {
                return Err(CodegenError::unsupported(&format!(
                    "`{m}` requires 32-bit or 64-bit GPR dst"
                )));
            }
            let src = parse_op_ext(clean_ops[1], att_syntax, slots)?;
            if !matches!(src, AsmOperand::VecReg { .. } | AsmOperand::MemBaseDisp { .. }) {
                return Err(CodegenError::unsupported(&format!("`{m}` needs xmm/mem src")));
            }
            check_round_sae(
                m,
                round,
                matches!(src, AsmOperand::MemBaseDisp { .. }),
                true,
                VecWidth::V128,
            )?;
            Ok(Some(Avx512AsmInst::EvexGprFromVec {
                mm: spec.mm,
                pp: spec.pp,
                w: size == GprSize::B64,
                op: spec.op,
                disp_scale: spec.disp,
                round,
                dst,
                src,
            }))
        }
        Form::EvexVecFromGpr => {
            if clean_ops.len() != 3 {
                return Err(CodegenError::unsupported(&format!("`{m}` expects 3 operands")));
            }
            if zeroing || mask_k != 0 {
                return Err(CodegenError::unsupported(&format!(
                    "`{m}` does not support opmask or {{z}}"
                )));
            }
            let AsmOperand::VecReg { reg: dst, .. } = parse_op_ext(op0_base, att_syntax, slots)?
            else {
                return Err(CodegenError::unsupported(&format!("`{m}` needs xmm dst")));
            };
            let AsmOperand::VecReg { reg: src1, .. } =
                parse_op_ext(clean_ops[1], att_syntax, slots)?
            else {
                return Err(CodegenError::unsupported(&format!("`{m}` needs xmm src1")));
            };
            let AsmOperand::Reg { reg: gpr, size } =
                parse_op_ext(clean_ops[2], att_syntax, slots)?
            else {
                return Err(CodegenError::unsupported(&format!("`{m}` needs GPR src2")));
            };
            if !matches!(size, GprSize::B32 | GprSize::B64) {
                return Err(CodegenError::unsupported(&format!(
                    "`{m}` requires 32-bit or 64-bit GPR src2"
                )));
            }
            Ok(Some(Avx512AsmInst::EvexVecFromGpr {
                mm: spec.mm,
                pp: spec.pp,
                w: size == GprSize::B64,
                op: spec.op,
                round,
                dst,
                src1,
                gpr,
            }))
        }
        Form::EvexComi => {
            if clean_ops.len() != 2 {
                return Err(CodegenError::unsupported(&format!("`{m}` expects 2 operands")));
            }
            if zeroing || mask_k != 0 {
                return Err(CodegenError::unsupported(&format!(
                    "`{m}` does not support opmask or {{z}}"
                )));
            }
            let AsmOperand::VecReg { reg: a, .. } = parse_op_ext(op0_base, att_syntax, slots)?
            else {
                return Err(CodegenError::unsupported(&format!("`{m}` needs xmm op0")));
            };
            let b = parse_op_ext(clean_ops[1], att_syntax, slots)?;
            if !matches!(b, AsmOperand::VecReg { .. } | AsmOperand::MemBaseDisp { .. }) {
                return Err(CodegenError::unsupported(&format!("`{m}` needs xmm/mem op1")));
            }
            check_round_sae(
                m,
                round,
                matches!(b, AsmOperand::MemBaseDisp { .. }),
                true,
                VecWidth::V128,
            )?;
            Ok(Some(Avx512AsmInst::EvexComi {
                mm: spec.mm,
                pp: spec.pp,
                w: spec.w,
                op: spec.op,
                disp_scale: spec.disp,
                round,
                a,
                b,
            }))
        }
        Form::EvexGather | Form::EvexScatter => {
            if clean_ops.len() != 2 {
                return Err(CodegenError::unsupported(&format!("`{m}` expects 2 operands")));
            }
            if zeroing || round != RoundSae::None {
                return Err(CodegenError::unsupported(&format!(
                    "`{m}` does not support {{z}} or rounding/SAE"
                )));
            }
            let is_gather = spec.form == Form::EvexGather;
            let (vec_s, mem_s) = if is_gather {
                (op0_base, clean_ops[1])
            } else {
                (clean_ops[1], op0_base)
            };
            if mask_k == 0 {
                return Err(CodegenError::unsupported(&format!(
                    "EVEX `{m}` requires non-k0 mask {{k1..k7}}"
                )));
            }
            let AsmOperand::VecReg { reg: vec, width: vw } =
                parse_op_ext(vec_s, att_syntax, slots)?
            else {
                return Err(CodegenError::unsupported(&format!("`{m}` needs vec operand")));
            };
            let (base, vindex, idx_w, scale, disp) = parse_vsib_operand(mem_s, slots)?;
            if is_gather
                && let (AsmVecRegRef::Fixed(a), AsmVecRegRef::Fixed(b)) = (vec, vindex)
                && a == b
            {
                return Err(CodegenError::unsupported(&format!(
                    "EVEX `{m}` requires distinct dst and index registers"
                )));
            }
            let vl = max_width(Some(vw), Some(idx_w), None);
            let elem_bytes = match spec.disp {
                DispScale::Elem(e) => e,
                _ => 4,
            };
            Ok(Some(Avx512AsmInst::EvexVsib {
                op: spec.op,
                w: spec.w,
                vl,
                elem_bytes,
                is_gather,
                mask_k,
                vec,
                base,
                vindex,
                scale,
                disp,
            }))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_evex4(
    enc: &mut Encoder,
    r3: bool,
    x: bool,
    b: bool,
    r4: bool,
    mm: u8,
    w: bool,
    vvvv_low4: u8,
    pp: u8,
    z: bool,
    ll: u8,
    b_flag: bool,
    v4: bool,
    aaa: u8,
) {
    let p0 = (u8::from(!r3) << 7)
        | (u8::from(!x) << 6)
        | (u8::from(!b) << 5)
        | (u8::from(!r4) << 4)
        | (mm & 0x07);
    let p1 = (u8::from(w) << 7) | (((!vvvv_low4) & 0x0F) << 3) | 0x04 | (pp & 0x03);
    let p2 = (u8::from(z) << 7)
        | ((ll & 0x03) << 5)
        | (u8::from(b_flag) << 4)
        | (u8::from(!v4) << 3)
        | (aaa & 0x07);
    enc.emit_raw(&[0x62, p0, p1, p2]);
}

fn emit_evex_mem(enc: &mut Encoder, reg_low3: u8, base: Gpr, disp: i32, scale: i32) {
    let base_low3 = base.low3();
    let needs_sib = base_low3 == 4;
    let (mod_bits, disp8, disp32) = if disp == 0 && base_low3 != 5 {
        (0u8, None, None)
    } else if scale > 0 && disp % scale == 0 && i8::try_from(disp / scale).is_ok() {
        (1u8, Some((disp / scale) as i8 as u8), None)
    } else {
        (2u8, None, Some(disp))
    };
    enc.emit_raw(&[(mod_bits << 6) | ((reg_low3 & 7) << 3) | base_low3]);
    if needs_sib {
        enc.emit_raw(&[0x24]);
    }
    if let Some(d8) = disp8 {
        enc.emit_raw(&[d8]);
    } else if let Some(d32) = disp32 {
        enc.emit_raw(&d32.to_le_bytes());
    }
}

fn ll_and_b(vl: VecWidth, round: RoundSae) -> (u8, bool) {
    match round {
        RoundSae::None => (vl.evex_ll(), false),
        RoundSae::Sae => (0, true),
        RoundSae::Round(r) => (r & 3, true),
    }
}

pub(super) fn emit_avx512_asm(
    asm: &mut Assembler,
    resolve_gpr: &mut dyn FnMut(AsmRegRef) -> Result<Gpr, CodegenError>,
    resolve_vec: &mut dyn FnMut(AsmVecRegRef) -> Result<VecReg, CodegenError>,
    inst: &Avx512AsmInst,
) -> Result<(), CodegenError> {
    match inst {
        Avx512AsmInst::KMov {
            width,
            dst_k,
            src_k,
            gpr,
        } => {
            let enc = asm.encoder_mut();
            match (*dst_k, *src_k, *gpr) {
                (Some(dk), Some(sk), None) => {
                    // `kmov{b,w,d,q} k, k` (opcode `0x90`, map 1).
                    let (pp, w) = match width {
                        KMovWidth::W => (0, false),
                        KMovWidth::B => (1, false),
                        KMovWidth::D => (1, true),
                        KMovWidth::Q => (0, true),
                    };
                    emit_vex3(enc, false, false, false, 1, w, 0, false, pp);
                    enc.emit_raw(&[0x90, 0xC0 | ((dk & 7) << 3) | (sk & 7)]);
                }
                (Some(dk), None, Some(gref)) => {
                    let g = resolve_gpr(gref)?;
                    let (pp, w) = match width {
                        KMovWidth::W => (0, false),
                        KMovWidth::B => (1, false),
                        KMovWidth::D => (3, false),
                        KMovWidth::Q => (3, true),
                    };
                    emit_vex3(enc, false, false, g.high_bit(), 1, w, 0, false, pp);
                    enc.emit_raw(&[0x92, 0xC0 | ((dk & 7) << 3) | g.low3()]);
                }
                (None, Some(sk), Some(gref)) => {
                    let g = resolve_gpr(gref)?;
                    let (pp, w) = match width {
                        KMovWidth::W => (0, false),
                        KMovWidth::B => (1, false),
                        KMovWidth::D => (3, false),
                        KMovWidth::Q => (3, true),
                    };
                    emit_vex3(enc, g.high_bit(), false, false, 1, w, 0, false, pp);
                    enc.emit_raw(&[0x93, 0xC0 | (g.low3() << 3) | (sk & 7)]);
                }
                _ => return Err(CodegenError::unsupported("invalid kmov operands")),
            }
            Ok(())
        }
        Avx512AsmInst::VMovW { from_gpr, vec, gpr } => {
            let v = resolve_vec(*vec)?;
            let g = resolve_gpr(*gpr)?;
            let enc = asm.encoder_mut();
            let op = if *from_gpr { 0x6E } else { 0x7E };
            emit_evex4(
                enc,
                v.bit3(),
                false,
                g.high_bit(),
                v.bit4(),
                5,
                false,
                0,
                1,
                false,
                0,
                false,
                false,
                0,
            );
            enc.emit_raw(&[op, 0xC0 | (v.low3() << 3) | g.low3()]);
            Ok(())
        }
        Avx512AsmInst::Vex3 {
            mm,
            pp,
            w,
            l,
            op,
            dst,
            src1,
            rm,
        } => {
            let d = resolve_vec(*dst)?;
            let s1 = resolve_vec(*src1)?;
            require_low16_vec(d, "VEX3 instruction")?;
            require_low16_vec(s1, "VEX3 instruction")?;
            let enc = asm.encoder_mut();
            match *rm {
                AsmOperand::VecReg { reg, .. } => {
                    let s2 = resolve_vec(reg)?;
                    require_low16_vec(s2, "VEX3 instruction")?;
                    emit_vex3(enc, d.bit3(), false, s2.bit3(), *mm, *w, s1.enc(), *l, *pp);
                    enc.emit_raw(&[*op, 0xC0 | (d.low3() << 3) | s2.low3()]);
                }
                AsmOperand::MemBaseDisp { base, disp, .. } => {
                    let b = resolve_gpr(base)?;
                    emit_vex3(enc, d.bit3(), false, b.high_bit(), *mm, *w, s1.enc(), *l, *pp);
                    enc.emit_raw(&[*op]);
                    emit_mem_modrm(enc, d.low3(), b, disp);
                }
                _ => return Err(CodegenError::unsupported("VEX3 rm must be vec or mem")),
            }
            Ok(())
        }
        Avx512AsmInst::EvexVec {
            mm,
            pp,
            w,
            op,
            vl,
            disp_scale,
            is_mr: _,
            no_dst_alias,
            mask_k,
            zeroing,
            round,
            reg_op,
            vvvv,
            rm,
            imm,
        } => {
            let reg_v = resolve_vec(*reg_op)?;
            let (v_low4, v_b4) = match vvvv {
                Some(vref) => {
                    let vr = resolve_vec(*vref)?;
                    if *no_dst_alias && vr == reg_v {
                        return Err(CodegenError::unsupported(
                            "EVEX complex FP16 destination cannot alias src1",
                        ));
                    }
                    (vr.enc() & 0x0F, vr.bit4())
                }
                None => (0, false),
            };
            let (ll, b_flag) = ll_and_b(*vl, *round);
            let enc = asm.encoder_mut();
            match *rm {
                AsmOperand::VecReg { reg, .. } => {
                    let s = resolve_vec(reg)?;
                    if *no_dst_alias && s == reg_v {
                        return Err(CodegenError::unsupported(
                            "EVEX complex FP16 destination cannot alias src2",
                        ));
                    }
                    emit_evex4(
                        enc,
                        reg_v.bit3(),
                        s.bit4(),
                        s.bit3(),
                        reg_v.bit4(),
                        *mm,
                        *w,
                        v_low4,
                        *pp,
                        *zeroing,
                        ll,
                        b_flag,
                        v_b4,
                        *mask_k,
                    );
                    enc.emit_raw(&[*op, 0xC0 | (reg_v.low3() << 3) | s.low3()]);
                }
                AsmOperand::MemBaseDisp { base, disp, .. } => {
                    let b = resolve_gpr(base)?;
                    emit_evex4(
                        enc,
                        reg_v.bit3(),
                        false,
                        b.high_bit(),
                        reg_v.bit4(),
                        *mm,
                        *w,
                        v_low4,
                        *pp,
                        *zeroing,
                        ll,
                        false,
                        v_b4,
                        *mask_k,
                    );
                    enc.emit_raw(&[*op]);
                    emit_evex_mem(enc, reg_v.low3(), b, disp, disp_scale.factor(*vl));
                }
                _ => return Err(CodegenError::unsupported("EVEX rm must be vec or mem")),
            }
            if let Some(i) = imm {
                enc.emit_raw(&[*i]);
            }
            Ok(())
        }
        Avx512AsmInst::EvexKDst {
            mm,
            pp,
            w,
            op,
            vl,
            disp_scale,
            kdst,
            writes_pair: _,
            mask_k,
            round,
            vvvv,
            rm,
            imm,
        } => {
            let (v_low4, v_b4) = match vvvv {
                Some(vref) => {
                    let vr = resolve_vec(*vref)?;
                    (vr.enc() & 0x0F, vr.bit4())
                }
                None => (0, false),
            };
            let (ll, b_flag) = ll_and_b(*vl, *round);
            let enc = asm.encoder_mut();
            match *rm {
                AsmOperand::VecReg { reg, .. } => {
                    let s = resolve_vec(reg)?;
                    emit_evex4(
                        enc,
                        false,
                        s.bit4(),
                        s.bit3(),
                        false,
                        *mm,
                        *w,
                        v_low4,
                        *pp,
                        false,
                        ll,
                        b_flag,
                        v_b4,
                        *mask_k,
                    );
                    enc.emit_raw(&[*op, 0xC0 | ((*kdst & 7) << 3) | s.low3()]);
                }
                AsmOperand::MemBaseDisp { base, disp, .. } => {
                    let b = resolve_gpr(base)?;
                    emit_evex4(
                        enc,
                        false,
                        false,
                        b.high_bit(),
                        false,
                        *mm,
                        *w,
                        v_low4,
                        *pp,
                        false,
                        ll,
                        false,
                        v_b4,
                        *mask_k,
                    );
                    enc.emit_raw(&[*op]);
                    emit_evex_mem(enc, *kdst & 7, b, disp, disp_scale.factor(*vl));
                }
                _ => return Err(CodegenError::unsupported("EVEX k-dst rm must be vec or mem")),
            }
            if let Some(i) = imm {
                enc.emit_raw(&[*i]);
            }
            Ok(())
        }
        Avx512AsmInst::EvexGprFromVec {
            mm,
            pp,
            w,
            op,
            disp_scale,
            round,
            dst,
            src,
        } => {
            let d = resolve_gpr(*dst)?;
            let (ll, b_flag) = ll_and_b(VecWidth::V128, *round);
            let enc = asm.encoder_mut();
            match *src {
                AsmOperand::VecReg { reg, .. } => {
                    let s = resolve_vec(reg)?;
                    emit_evex4(
                        enc,
                        d.high_bit(),
                        s.bit4(),
                        s.bit3(),
                        false,
                        *mm,
                        *w,
                        0,
                        *pp,
                        false,
                        ll,
                        b_flag,
                        false,
                        0,
                    );
                    enc.emit_raw(&[*op, 0xC0 | (d.low3() << 3) | s.low3()]);
                }
                AsmOperand::MemBaseDisp { base, disp, .. } => {
                    let b = resolve_gpr(base)?;
                    emit_evex4(
                        enc,
                        d.high_bit(),
                        false,
                        b.high_bit(),
                        false,
                        *mm,
                        *w,
                        0,
                        *pp,
                        false,
                        0,
                        false,
                        false,
                        0,
                    );
                    enc.emit_raw(&[*op]);
                    emit_evex_mem(enc, d.low3(), b, disp, disp_scale.factor(VecWidth::V128));
                }
                _ => return Err(CodegenError::unsupported("EVEX cvt2si src must be xmm/mem")),
            }
            Ok(())
        }
        Avx512AsmInst::EvexVecFromGpr {
            mm,
            pp,
            w,
            op,
            round,
            dst,
            src1,
            gpr,
        } => {
            let d = resolve_vec(*dst)?;
            let s1 = resolve_vec(*src1)?;
            let g = resolve_gpr(*gpr)?;
            let (ll, b_flag) = ll_and_b(VecWidth::V128, *round);
            let enc = asm.encoder_mut();
            emit_evex4(
                enc,
                d.bit3(),
                false,
                g.high_bit(),
                d.bit4(),
                *mm,
                *w,
                s1.enc() & 0x0F,
                *pp,
                false,
                ll,
                b_flag,
                s1.bit4(),
                0,
            );
            enc.emit_raw(&[*op, 0xC0 | (d.low3() << 3) | g.low3()]);
            Ok(())
        }
        Avx512AsmInst::EvexComi {
            mm,
            pp,
            w,
            op,
            disp_scale,
            round,
            a,
            b,
        } => {
            let va = resolve_vec(*a)?;
            let (ll, b_flag) = ll_and_b(VecWidth::V128, *round);
            let enc = asm.encoder_mut();
            match *b {
                AsmOperand::VecReg { reg, .. } => {
                    let vb = resolve_vec(reg)?;
                    emit_evex4(
                        enc,
                        va.bit3(),
                        vb.bit4(),
                        vb.bit3(),
                        va.bit4(),
                        *mm,
                        *w,
                        0,
                        *pp,
                        false,
                        ll,
                        b_flag,
                        false,
                        0,
                    );
                    enc.emit_raw(&[*op, 0xC0 | (va.low3() << 3) | vb.low3()]);
                }
                AsmOperand::MemBaseDisp { base, disp, .. } => {
                    let bg = resolve_gpr(base)?;
                    emit_evex4(
                        enc,
                        va.bit3(),
                        false,
                        bg.high_bit(),
                        va.bit4(),
                        *mm,
                        *w,
                        0,
                        *pp,
                        false,
                        0,
                        false,
                        false,
                        0,
                    );
                    enc.emit_raw(&[*op]);
                    emit_evex_mem(enc, va.low3(), bg, disp, disp_scale.factor(VecWidth::V128));
                }
                _ => return Err(CodegenError::unsupported("EVEX comi requires xmm/mem operands")),
            }
            Ok(())
        }
        Avx512AsmInst::EvexVsib {
            op,
            w,
            vl,
            elem_bytes,
            is_gather,
            mask_k,
            vec,
            base,
            vindex,
            scale,
            disp,
        } => {
            let v = resolve_vec(*vec)?;
            let b = resolve_gpr(*base)?;
            let idx = resolve_vec(*vindex)?;
            if *is_gather && v == idx {
                return Err(CodegenError::unsupported(
                    "EVEX gather destination and index registers must be distinct",
                ));
            }
            let ss = match *scale {
                1 => 0u8,
                2 => 1u8,
                4 => 2u8,
                8 => 3u8,
                _ => return Err(CodegenError::unsupported("invalid EVEX VSIB scale")),
            };
            let enc = asm.encoder_mut();
            // EVEX VSIB: ~X = !vindex[3], ~V' = !vindex[4], vvvv = 0, mm = 2 (0F38), pp = 1 (66).
            emit_evex4(
                enc,
                v.bit3(),
                idx.bit3(),
                b.high_bit(),
                v.bit4(),
                2,
                *w,
                0,
                1,
                false,
                vl.evex_ll(),
                false,
                idx.bit4(),
                *mask_k,
            );
            let base_low3 = b.low3();
            let sc = i32::from(*elem_bytes);
            let (mod_bits, disp8, disp32) = if *disp == 0 && base_low3 != 5 {
                (0u8, None, None)
            } else if *disp % sc == 0 && i8::try_from(*disp / sc).is_ok() {
                (1u8, Some((*disp / sc) as i8 as u8), None)
            } else {
                (2u8, None, Some(*disp))
            };
            let modrm = (mod_bits << 6) | (v.low3() << 3) | 4;
            let sib = (ss << 6) | (idx.low3() << 3) | base_low3;
            enc.emit_raw(&[*op, modrm, sib]);
            if let Some(d8) = disp8 {
                enc.emit_raw(&[d8]);
            } else if let Some(d32) = disp32 {
                enc.emit_raw(&d32.to_le_bytes());
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::Assembler;

    fn enc(stmt: &str) -> Vec<u8> {
        let mut split = stmt.len();
        for (i, ch) in stmt.char_indices() {
            if ch.is_whitespace() {
                split = i;
                break;
            }
        }
        let mnem = stmt[..split].to_ascii_lowercase();
        let rest = stmt[split..].trim();
        let mut ops = Vec::new();
        let mut depth = 0usize;
        let mut start = 0usize;
        for (idx, ch) in rest.char_indices() {
            match ch {
                '[' | '{' => depth += 1,
                ']' | '}' => depth = depth.saturating_sub(1),
                ',' if depth == 0 => {
                    ops.push(rest[start..idx].trim());
                    start = idx + 1;
                }
                _ => {}
            }
        }
        if !rest[start..].trim().is_empty() {
            ops.push(rest[start..].trim());
        }
        let prio = is_avx512_priority(&mnem, &ops, false, &[]);
        let inst = try_parse_avx512_statement(&mnem, &ops, false, &[], prio, true, true)
            .unwrap()
            .unwrap_or_else(|| panic!("not parsed: {stmt}"));
        let mut asm = Assembler::new();
        let mut rg = |r| match r {
            AsmRegRef::Fixed(g) => Ok(g),
            _ => unreachable!(),
        };
        let mut rv = |v| match v {
            AsmVecRegRef::Fixed(r) => Ok(r),
            _ => unreachable!(),
        };
        emit_avx512_asm(&mut asm, &mut rg, &mut rv, &inst).unwrap();
        asm.encoder().bytes().to_vec()
    }

    #[test]
    fn avx512_opmask_vsib_fp16_vnni_encodings_match_llvm22() {
        let cases: &[(&str, &[u8])] = &[
            ("kmovb k1, eax", &[0xc5, 0xf9, 0x92, 0xc8]),
            ("kmovb eax, k1", &[0xc5, 0xf9, 0x93, 0xc1]),
            ("kmovw k1, eax", &[0xc5, 0xf8, 0x92, 0xc8]),
            ("kmovw eax, k1", &[0xc5, 0xf8, 0x93, 0xc1]),
            ("kmovd k1, eax", &[0xc5, 0xfb, 0x92, 0xc8]),
            ("kmovd eax, k1", &[0xc5, 0xfb, 0x93, 0xc1]),
            ("kmovq k1, rax", &[0xc4, 0xe1, 0xfb, 0x92, 0xc8]),
            ("kmovq rax, k1", &[0xc4, 0xe1, 0xfb, 0x93, 0xc1]),
            ("kmovw k1, k2", &[0xc5, 0xf8, 0x90, 0xca]),
            ("kmovb k1, k2", &[0xc5, 0xf9, 0x90, 0xca]),
            ("kmovd k1, k2", &[0xc4, 0xe1, 0xf9, 0x90, 0xca]),
            ("kmovq k1, k2", &[0xc4, 0xe1, 0xf8, 0x90, 0xca]),
            ("vmovw xmm1, eax", &[0x62, 0xf5, 0x7d, 0x08, 0x6e, 0xc8]),
            ("vmovw xmm17, r10d", &[0x62, 0xc5, 0x7d, 0x08, 0x6e, 0xca]),
            ("vmovw eax, xmm1", &[0x62, 0xf5, 0x7d, 0x08, 0x7e, 0xc8]),
            ("vmovw r10d, xmm17", &[0x62, 0xc5, 0x7d, 0x08, 0x7e, 0xca]),
            ("vaddps zmm0 {k1}{z}, zmm1, zmm2, {rn-sae}", &[0x62, 0xf1, 0x74, 0x99, 0x58, 0xc2]),
            ("vmaxps zmm0 {k1}, zmm1, zmm2, {sae}", &[0x62, 0xf1, 0x74, 0x19, 0x5f, 0xc2]),
            ("vmaxps zmm0 {k1}, zmm1, zmm2", &[0x62, 0xf1, 0x74, 0x49, 0x5f, 0xc2]),
            ("vcomiss xmm0, xmm1, {sae}", &[0x62, 0xf1, 0x7c, 0x18, 0x2f, 0xc1]),
            ("vcomish xmm0, xmm1, {sae}", &[0x62, 0xf5, 0x7c, 0x18, 0x2f, 0xc1]),
            ("vucomish xmm0, xmm1, {sae}", &[0x62, 0xf5, 0x7c, 0x18, 0x2e, 0xc1]),
            ("vaddss xmm0 {k1}{z}, xmm1, xmm2, {rd-sae}", &[0x62, 0xf1, 0x76, 0xb9, 0x58, 0xc2]),
            ("vaddsh xmm0 {k1}{z}, xmm1, xmm2, {ru-sae}", &[0x62, 0xf5, 0x76, 0xd9, 0x58, 0xc2]),
            ("vcvtps2ph ymm0 {k1}, zmm1, 4", &[0x62, 0xf3, 0x7d, 0x49, 0x1d, 0xc8, 0x04]),
            ("vcvtps2ph ymm0 {k1}, zmm1, {sae}, 4", &[0x62, 0xf3, 0x7d, 0x19, 0x1d, 0xc8, 0x04]),
            ("vpmovdb xmm0 {k1}, zmm1", &[0x62, 0xf2, 0x7e, 0x49, 0x31, 0xc8]),
            ("vpmovdb [rax] {k1}, zmm1", &[0x62, 0xf2, 0x7e, 0x49, 0x31, 0x08]),
            ("vpmovdb [rax + 16] {k1}, zmm1", &[0x62, 0xf2, 0x7e, 0x49, 0x31, 0x48, 0x01]),
            ("vpmovdb [rax + 4] {k1}, xmm1", &[0x62, 0xf2, 0x7e, 0x09, 0x31, 0x48, 0x01]),
            ("vpcompressb [rax + 1] {k1}, zmm1", &[0x62, 0xf2, 0x7d, 0x49, 0x63, 0x48, 0x01]),
            ("vpcompressw [rax + 2] {k1}, zmm1", &[0x62, 0xf2, 0xfd, 0x49, 0x63, 0x48, 0x01]),
            ("vpcompressd [rax + 4] {k1}, zmm1", &[0x62, 0xf2, 0x7d, 0x49, 0x8b, 0x48, 0x01]),
            ("vpcompressq [rax + 8] {k1}, zmm1", &[0x62, 0xf2, 0xfd, 0x49, 0x8b, 0x48, 0x01]),
            ("vpexpandb zmm0 {k1}, [rax + 1]", &[0x62, 0xf2, 0x7d, 0x49, 0x62, 0x40, 0x01]),
            ("vpexpandw zmm0 {k1}, [rax + 2]", &[0x62, 0xf2, 0xfd, 0x49, 0x62, 0x40, 0x01]),
            ("vpexpandd zmm0 {k1}, [rax + 4]", &[0x62, 0xf2, 0x7d, 0x49, 0x89, 0x40, 0x01]),
            ("vpexpandq zmm0 {k1}, [rax + 8]", &[0x62, 0xf2, 0xfd, 0x49, 0x89, 0x40, 0x01]),
            ("vgatherdps zmm0 {k1}, [rax + zmm1*4]", &[0x62, 0xf2, 0x7d, 0x49, 0x92, 0x04, 0x88]),
            ("vgatherdps zmm17 {k1}, [r8 + zmm25*4 + 4]", &[0x62, 0x82, 0x7d, 0x41, 0x92, 0x4c, 0x88, 0x01]),
            ("vscatterdps [r8 + zmm25*4 + 4] {k1}, zmm17", &[0x62, 0x82, 0x7d, 0x41, 0xa2, 0x4c, 0x88, 0x01]),
            ("vgatherqps ymm0 {k1}, [rax + zmm1*8]", &[0x62, 0xf2, 0x7d, 0x49, 0x93, 0x04, 0xc8]),
            ("vscatterqps [rax + zmm1*8] {k1}, ymm0", &[0x62, 0xf2, 0x7d, 0x49, 0xa3, 0x04, 0xc8]),
            ("{vex} vpmadd52huq ymm0, ymm1, ymm2", &[0xc4, 0xe2, 0xf5, 0xb5, 0xc2]),
            ("{evex} vpmadd52huq ymm0, ymm1, ymm2", &[0x62, 0xf2, 0xf5, 0x28, 0xb5, 0xc2]),
            ("{vex} vpdpbusd ymm0, ymm1, ymm2", &[0xc4, 0xe2, 0x75, 0x50, 0xc2]),
            ("{evex} vpdpbusd ymm0, ymm1, ymm2", &[0x62, 0xf2, 0x75, 0x28, 0x50, 0xc2]),
            ("vpdpbssd ymm0, ymm1, ymm2", &[0xc4, 0xe2, 0x77, 0x50, 0xc2]),
            ("vpdpwsud ymm0, ymm1, ymm2", &[0xc4, 0xe2, 0x76, 0xd2, 0xc2]),
            ("vp2intersectd k2, zmm1, zmm2", &[0x62, 0xf2, 0x77, 0x48, 0x68, 0xd2]),
            ("vp2intersectq k2, zmm1, zmm2", &[0x62, 0xf2, 0xf7, 0x48, 0x68, 0xd2]),
            ("vpshufbitqmb k1, zmm2, zmm3", &[0x62, 0xf2, 0x6d, 0x48, 0x8f, 0xcb]),
            ("vcmpps k1 {k2}, zmm3, zmm4, {sae}, 0", &[0x62, 0xf1, 0x64, 0x1a, 0xc2, 0xcc, 0x00]),
            ("vcmpph k1 {k2}, zmm3, zmm4, {sae}, 0", &[0x62, 0xf3, 0x64, 0x1a, 0xc2, 0xcc, 0x00]),
            ("vfpclassph k1 {k2}, zmm3, 5", &[0x62, 0xf3, 0x7c, 0x4a, 0x66, 0xcb, 0x05]),
            ("vfpclasssh k1 {k2}, xmm3, 5", &[0x62, 0xf3, 0x7c, 0x0a, 0x67, 0xcb, 0x05]),
            ("vcvtsh2si rax, xmm1, {rn-sae}", &[0x62, 0xf5, 0xfe, 0x18, 0x2d, 0xc1]),
            ("vcvtsh2usi eax, xmm1, {rz-sae}", &[0x62, 0xf5, 0x7e, 0x78, 0x79, 0xc1]),
            ("vcvtsi2sh xmm0, xmm1, {rn-sae}, rax", &[0x62, 0xf5, 0xf6, 0x18, 0x2a, 0xc0]),
            ("vcvtusi2sh xmm0, xmm1, {rn-sae}, eax", &[0x62, 0xf5, 0x76, 0x18, 0x7b, 0xc0]),
        ];
        for (stmt, expected) in cases {
            assert_eq!(enc(stmt).as_slice(), *expected, "mismatch for `{stmt}`");
        }
    }

    fn try_parse_one(
        stmt: &str,
        att_syntax: bool,
        allow_evex: bool,
        allow_evex_vl: bool,
    ) -> Result<Option<Avx512AsmInst>, CodegenError> {
        let mut split = stmt.len();
        for (i, ch) in stmt.char_indices() {
            if ch.is_whitespace() {
                split = i;
                break;
            }
        }
        let mnem = stmt[..split].to_ascii_lowercase();
        let rest = stmt[split..].trim();
        let mut ops = Vec::new();
        let mut depth = 0usize;
        let mut start = 0usize;
        for (idx, ch) in rest.char_indices() {
            match ch {
                '[' | '{' => depth += 1,
                ']' | '}' => depth = depth.saturating_sub(1),
                ',' if depth == 0 => {
                    ops.push(rest[start..idx].trim());
                    start = idx + 1;
                }
                _ => {}
            }
        }
        if !rest[start..].trim().is_empty() {
            ops.push(rest[start..].trim());
        }
        let prio = is_avx512_priority(&mnem, &ops, att_syntax, &[]);
        try_parse_avx512_statement(&mnem, &ops, att_syntax, &[], prio, allow_evex, allow_evex_vl)
    }

    #[test]
    fn evex_disp8_compression_narrowing_mem_and_negative_vsib_match_llvm22() {
        let cases: &[(&str, &[u8])] = &[
            ("vexpandpd zmm0 {k1}, [rax + 8]", &[0x62, 0xf2, 0xfd, 0x49, 0x88, 0x40, 0x01]),
            ("vcompresspd [rax + 8] {k1}, zmm0", &[0x62, 0xf2, 0xfd, 0x49, 0x8a, 0x40, 0x01]),
            ("vaddss xmm0 {k1}, xmm1, [rax + 4]", &[0x62, 0xf1, 0x76, 0x09, 0x58, 0x40, 0x01]),
            ("vaddsd xmm0 {k1}, xmm1, [rax + 8]", &[0x62, 0xf1, 0xf7, 0x09, 0x58, 0x40, 0x01]),
            ("vaddsh xmm0 {k1}, xmm1, [rax + 2]", &[0x62, 0xf5, 0x76, 0x09, 0x58, 0x40, 0x01]),
            ("vpslld zmm0 {k1}, zmm1, [rax + 16]", &[0x62, 0xf1, 0x75, 0x49, 0xf2, 0x40, 0x01]),
            ("vcvtps2pd zmm0 {k1}, [rax + 32]", &[0x62, 0xf1, 0x7c, 0x49, 0x5a, 0x40, 0x01]),
            ("vcvtph2pd zmm0 {k1}, [rax + 16]", &[0x62, 0xf5, 0x7c, 0x49, 0x5a, 0x40, 0x01]),
            ("vcvtps2ph [rax + 32] {k1}, zmm1, 4", &[0x62, 0xf3, 0x7d, 0x49, 0x1d, 0x48, 0x01, 0x04]),
            ("vcvtpd2ps ymm0 {k1}, zmmword ptr [rax + 64]", &[0x62, 0xf1, 0xfd, 0x49, 0x5a, 0x40, 0x01]),
            ("vcvtpd2ps xmm0 {k1}, ymmword ptr [rax + 32]", &[0x62, 0xf1, 0xfd, 0x29, 0x5a, 0x40, 0x01]),
            ("vcvtpd2ph xmm0 {k1}, zmmword ptr [rax + 64]", &[0x62, 0xf5, 0xfd, 0x49, 0x5a, 0x40, 0x01]),
            ("vfpclasssd k1 {k2}, [rax + 8], 5", &[0x62, 0xf3, 0xfd, 0x0a, 0x67, 0x48, 0x01, 0x05]),
            ("vfpclasssh k1 {k2}, [rax + 2], 5", &[0x62, 0xf3, 0x7c, 0x0a, 0x67, 0x48, 0x01, 0x05]),
            ("vfpclasspd k1 {k2}, zmmword ptr [rax + 64], 5", &[0x62, 0xf3, 0xfd, 0x4a, 0x66, 0x48, 0x01, 0x05]),
            ("vcmpss k1 {k2}, xmm3, [rax + 4], 0", &[0x62, 0xf1, 0x66, 0x0a, 0xc2, 0x48, 0x01, 0x00]),
            ("{evex} vcvtsd2si rax, [rcx + 8]", &[0x62, 0xf1, 0xff, 0x08, 0x2d, 0x41, 0x01]),
            ("vcvtsd2usi rax, [rcx + 8]", &[0x62, 0xf1, 0xff, 0x08, 0x79, 0x41, 0x01]),
            ("vcomish xmm0, [rax + 2]", &[0x62, 0xf5, 0x7c, 0x08, 0x2f, 0x40, 0x01]),
            ("vgatherdps zmm0 {k1}, [rax + zmm1*4 - 8]", &[0x62, 0xf2, 0x7d, 0x49, 0x92, 0x44, 0x88, 0xfe]),
        ];
        for (stmt, expected) in cases {
            assert_eq!(enc(stmt).as_slice(), *expected, "mismatch for `{stmt}`");
        }
    }

    #[test]
    fn step6_vex_safety_and_ud_fail_closed_checks() {
        // Unprefixed VEX-capable mnemonics must NEVER be stolen into EVEX.
        assert!(try_parse_one("vaddps ymm0, ymm1, ymm2", false, true, true).unwrap().is_none());
        assert!(try_parse_one("vaddps ymm0, ymm1, ymm2", false, false, false).unwrap().is_none());
        // Unprefixed dual VEX/EVEX (`vpmadd52huq`, `vpdpbusd`) emits VEX on non-AVX-512 targets.
        let vex_ifma = try_parse_one("vpmadd52huq ymm0, ymm1, ymm2", false, false, false)
            .unwrap()
            .expect("vpmadd52huq should parse as VEX");
        assert!(matches!(vex_ifma, Avx512AsmInst::Vex3 { .. }));
        assert_eq!(enc("vpmadd52huq ymm0, ymm1, ymm2"), &[0xc4, 0xe2, 0xf5, 0xb5, 0xc2]);
        // Unprefixed EVEX-only packed 256-bit requires `allow_evex_vl`; scalar requires `allow_evex`.
        assert!(try_parse_one("vaddph ymm0, ymm1, ymm2", false, false, false).unwrap().is_none());
        assert!(try_parse_one("vaddph ymm0, ymm1, ymm2", false, true, false).unwrap().is_none());
        assert!(try_parse_one("vaddph ymm0, ymm1, ymm2", false, true, true).unwrap().is_some());
        assert!(try_parse_one("vaddsh xmm0, xmm1, xmm2", false, false, false).unwrap().is_none());
        assert!(try_parse_one("vaddsh xmm0, xmm1, xmm2", false, true, false).unwrap().is_some());
        // AT&T syntax priority recognizes `%zmm0` / `{%k1}`.
        assert!(is_avx512_priority("vaddps", &["%zmm2", "%zmm1", "%zmm0"], true, &[]));
        assert!(is_avx512_priority("vaddps", &["%ymm2", "%ymm1", "%ymm0 {%k1}"], true, &[]));

        // Architectural `#UD` forms must fail closed at parse time.
        let ud_cases = [
            "vaddps zmm0 {k1}, zmm1, [rax], {rn-sae}",
            "vaddps ymm0 {k1}, ymm1, ymm2, {rn-sae}",
            "vcmpps k1 {k2}{z}, zmm3, zmm4, 0",
            "vpcompressd [rax] {k1}{z}, zmm1",
            "vp2intersectd k1, zmm0, zmm1",
            "vp2intersectd k2 {k1}, zmm0, zmm1",
            "vgatherdps zmm1 {k1}, [rax + zmm1*4]",
            "vfmaddcph zmm0 {k1}, zmm0, zmm2",
            "vfmaddcph zmm0 {k1}, zmm1, zmm0",
            "vcvtpd2ps ymm0 {k1}, [rax]",
            "vfpclasspd k1, [rax], 5",
            "kmovq k1, eax",
            "kmovw k1, rax",
            "vmovw xmm0, rax",
        ];
        for stmt in ud_cases {
            assert!(
                try_parse_one(stmt, false, true, true).is_err(),
                "expected `#UD` fail-closed error for `{stmt}`"
            );
        }
    }
}
