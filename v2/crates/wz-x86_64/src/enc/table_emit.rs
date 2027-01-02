// Copyright 2026 Whizzler Contributors. Licensed under the Apache-2.0 License.
//! Clean-room generic x86-64 table-driven machine-code emitter (`isa_tables`).
//!
//! Zero `unsafe` code, zero `libLLVM` dependency, zero growth to `encode.rs`.
//! Supports Legacy, REX, 2-byte & 3-byte VEX, and 4-byte EVEX (including
//! `zmm16..31`, `{k1}`..`{k7}`, `{z}`, `{1toN}` broadcast, `{rn/rd/ru/rz-sae}`
//! / `{sae}`, compressed `disp8*N` scaling, `Map5`/`Map6` FP16), AMX tiles
//! (`tmm0..7`), x87 FPU (`st(0)..st(7)`), ModRM/SIB, and RIP-relative fixups.

use crate::enc::asm::Assembler;
use crate::enc::encode::{EncodeError, RelocFixup};
use crate::enc::isa_tables::{
    EVEX_ALLOW_BCST, EVEX_ALLOW_MASK, EVEX_ALLOW_ROUND, EVEX_ALLOW_SAE, EVEX_ALLOW_ZERO,
    EvexTuple, ModRmMode, OpKind, OpMap, OpRole, PrefixKind, X86EncForm, lookup_x86_forms,
};
use crate::enc::regs::{
    EvexMask, EvexRounding, Gpr, GprSize, KReg, LabelId, Mem, Scale, Segment, SymRef, SymReloc,
    VecReg, VecWidth,
};

/// Intel AMX 2D tile register (`tmm0..=tmm7`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Tmm(pub u8);

impl Tmm {
    #[inline]
    pub const fn new(enc: u8) -> Option<Self> {
        if enc < 8 { Some(Self(enc)) } else { None }
    }

    #[inline]
    pub const fn enc(self) -> u8 {
        self.0
    }
}

/// x87 floating-point stack register (`st(0)..=st(7)`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct StReg(pub u8);

impl StReg {
    #[inline]
    pub const fn new(enc: u8) -> Option<Self> {
        if enc < 8 { Some(Self(enc)) } else { None }
    }

    #[inline]
    pub const fn enc(self) -> u8 {
        self.0
    }
}

/// Concrete operand passed to [`emit_table_form`] / [`try_emit_x86_table_ops`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum TableOperand {
    Gpr(Gpr, GprSize),
    Vec(VecReg, VecWidth),
    KReg(KReg),
    Tmm(Tmm),
    St(StReg),
    Mem {
        mem: Mem,
        /// Optional explicit pointer width in bytes (`1, 2, 4, 8, 10, 16, 32, 64`).
        ptr_bytes: Option<u8>,
        /// Optional EVEX `{1toN}` broadcast lane count (`2, 4, 8, 16, 32, 64`).
        broadcast_lanes: Option<u8>,
    },
    Imm(i128),
}

/// Architectural register usage metadata recorded when emitting a table instruction
/// (used by `isel::asm_x86_sys` to guard hardcoded GPRs/vector/mask regs & `uses_wide_avx`).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TableRegUsage {
    pub gprs: Vec<Gpr>,
    /// Bitmask of vector banks (`xmm/ymm/zmm0..31`) referenced explicitly or implicitly.
    pub vec_banks: u32,
    /// `true` whenever a `ymm`/`zmm` operand or 256/512-bit VEX/EVEX form is emitted.
    pub uses_wide_avx: bool,
    /// `true` whenever any opmask register `k0..k7` or EVEX `{k1..k7}` mask is used.
    pub uses_kreg: bool,
}

impl TableRegUsage {
    fn push_gpr(&mut self, g: Gpr) {
        if !self.gprs.contains(&g) {
            self.gprs.push(g);
        }
    }
}

/// Optional explicit prefix pseudo-directive (`{evex}`, `{vex}`, `{vex2}`, `{vex3}`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub enum PrefixForce {
    #[default]
    None,
    Evex,
    Vex,
    Vex2,
    Vex3,
}

/// Optional EVEX / VEX decorators parsed from an x86-64 assembly statement.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct EvexDecorations {
    pub mask: EvexMask,
    pub broadcast: bool,
    pub rounding: Option<EvexRounding>,
    pub sae_only: bool,
    pub prefix_force: PrefixForce,
}

impl Default for EvexDecorations {
    #[inline]
    fn default() -> Self {
        Self {
            mask: EvexMask::NONE,
            broadcast: false,
            rounding: None,
            sae_only: false,
            prefix_force: PrefixForce::None,
        }
    }
}

impl EvexDecorations {
    #[inline]
    pub const fn requires_evex(self) -> bool {
        matches!(self.prefix_force, PrefixForce::Evex)
            || !matches!(self.mask.k, KReg::K0)
            || self.mask.zeroing
            || self.broadcast
            || self.rounding.is_some()
            || self.sae_only
    }

    #[inline]
    pub const fn forces_vex(self) -> bool {
        matches!(
            self.prefix_force,
            PrefixForce::Vex | PrefixForce::Vex2 | PrefixForce::Vex3
        )
    }
}

/// Callback interface for resolving assembly symbols, numeric labels, and `.equ` expressions.
pub trait AsmSymLookup {
    fn eval_imm(&self, expr: &str) -> Option<i128>;
    fn resolve_rip_mem(&mut self, sym: &str, addend: i64, got: bool) -> Option<Mem>;
}

/// Attempts to encode `mnemonic` + pre-parsed `ops` via the generated clean-room ISA tables.
///
/// Returns `Ok(Some(usage))` if matched and emitted, `Ok(None)` if no table form matched,
/// or `Err(String)` on an illegal encoding constraint or ambiguous operand size.
pub fn try_emit_x86_table_ops_with_usage(
    asm: &mut Assembler,
    mnemonic: &str,
    ops: &[TableOperand],
    dec: EvexDecorations,
    lock: bool,
) -> Result<Option<TableRegUsage>, String> {
    // Architectural aliases with multi-instruction or special short encodings.
    if !dec.requires_evex() && !dec.forces_vex() {
        if mnemonic == "fclex" && ops.is_empty() && !lock {
            asm.emit_raw(&[0x9B, 0xDB, 0xE2]);
            return Ok(Some(TableRegUsage::default()));
        }
        if mnemonic == "finit" && ops.is_empty() && !lock {
            asm.emit_raw(&[0x9B, 0xDB, 0xE3]);
            return Ok(Some(TableRegUsage::default()));
        }
        if mnemonic == "int" && !lock && matches!(ops, [TableOperand::Imm(3)]) {
            asm.emit_raw(&[0xCC]);
            return Ok(Some(TableRegUsage::default()));
        }
    }

    let need_evex = dec.requires_evex()
        || ops.iter().any(|o| match *o {
            TableOperand::Vec(v, w) => v.enc() >= 16 || w == VecWidth::V512,
            TableOperand::Mem {
                broadcast_lanes: Some(_),
                ..
            } => true,
            _ => false,
        });

    if need_evex && dec.forces_vex() {
        return Err(format!(
            "`{{vex*}}` prefix cannot be combined with EVEX operands/decorators on `{mnemonic}`"
        ));
    }

    let untyped_mem_idx = ops
        .iter()
        .position(|o| matches!(o, TableOperand::Mem { ptr_bytes: None, .. }));

    // Collect matching candidates in shard priority order (VEX/SSE before EVEX).
    let mut matched: Option<&'static X86EncForm> = None;
    let mut matched_mem_width: Option<u8> = None;
    let mut matched_is_evex = false;

    for shard in lookup_x86_forms(mnemonic) {
        for form in shard {
            if usize::from(form.op_count) != ops.len() {
                continue;
            }
            let is_evex = matches!(form.prefix, PrefixKind::Evex { .. });
            let is_vex = matches!(form.prefix, PrefixKind::Vex { .. });
            if need_evex && !is_evex {
                continue;
            }
            if dec.forces_vex() && !is_vex {
                continue;
            }
            if !form_matches_ops(form, ops, dec) {
                continue;
            }
            if let Some(first) = matched {
                // Only flag untyped-memory ambiguity within the same prefix tier (never
                // between VEX and its EVEX equivalent when `!need_evex`).
                if let Some(m_idx) = untyped_mem_idx
                    && matched_is_evex == is_evex
                {
                    let w1 = matched_mem_width;
                    let w2 = mem_kind_bytes(form.ops[m_idx].kind);
                    if w1.is_some() && w2.is_some() && w1 != w2 {
                        return Err(format!(
                            "ambiguous operand size for untyped memory operand in `{mnemonic}` (matches {} vs {})",
                            first.ops[m_idx].kind as u8, form.ops[m_idx].kind as u8
                        ));
                    }
                }
                continue;
            }
            matched = Some(form);
            matched_is_evex = is_evex;
            matched_mem_width = untyped_mem_idx.and_then(|i| mem_kind_bytes(form.ops[i].kind));
            if untyped_mem_idx.is_none() {
                break;
            }
        }
        if matched.is_some() && untyped_mem_idx.is_none() {
            break;
        }
    }

    let Some(form) = matched else {
        return Ok(None);
    };
    emit_table_form(asm, form, ops, dec, lock).map_err(|e| e.to_string())?;
    Ok(Some(collect_form_reg_usage(form, ops, dec)))
}

/// Convenience wrapper returning `Ok(true)` if matched and emitted.
pub fn try_emit_x86_table_ops(
    asm: &mut Assembler,
    mnemonic: &str,
    ops: &[TableOperand],
    dec: EvexDecorations,
    lock: bool,
) -> Result<bool, String> {
    Ok(try_emit_x86_table_ops_with_usage(asm, mnemonic, ops, dec, lock)?.is_some())
}

fn mem_kind_bytes(kind: OpKind) -> Option<u8> {
    match kind {
        OpKind::Rm8 | OpKind::M8 | OpKind::KM8 => Some(1),
        OpKind::Rm16 | OpKind::M16 | OpKind::KM16 | OpKind::XmmM16 => Some(2),
        OpKind::Rm32 | OpKind::M32 | OpKind::KM32 | OpKind::XmmM32 => Some(4),
        OpKind::Rm64 | OpKind::M64 | OpKind::KM64 | OpKind::XmmM64 => Some(8),
        OpKind::M80 => Some(10),
        OpKind::M128 | OpKind::XmmM128 | OpKind::XmmM128Bcst => Some(16),
        OpKind::M256 | OpKind::YmmM256 | OpKind::YmmM256Bcst => Some(32),
        OpKind::M512 | OpKind::ZmmM512 | OpKind::ZmmM512Bcst => Some(64),
        _ => None,
    }
}

fn collect_form_reg_usage(
    form: &X86EncForm,
    ops: &[TableOperand],
    dec: EvexDecorations,
) -> TableRegUsage {
    let mut u = TableRegUsage::default();
    if !matches!(dec.mask.k, KReg::K0) {
        u.uses_kreg = true;
    }
    match form.prefix {
        PrefixKind::Vex { l: 1, .. } | PrefixKind::Evex { ll: 1 | 2, .. } => {
            u.uses_wide_avx = true;
        }
        _ => {}
    }
    for &op in ops {
        match op {
            TableOperand::Gpr(g, _) => u.push_gpr(g),
            TableOperand::Vec(v, w) => {
                if v.enc() < 32 {
                    u.vec_banks |= 1u32 << v.enc();
                }
                if w != VecWidth::V128 {
                    u.uses_wide_avx = true;
                }
            }
            TableOperand::KReg(_) => u.uses_kreg = true,
            TableOperand::Mem { mem, .. } => match mem {
                Mem::Base { base, .. } => u.push_gpr(base),
                Mem::BaseIndex { base, index, .. } => {
                    u.push_gpr(base);
                    u.push_gpr(index);
                }
                Mem::IndexDisp { index, .. } => u.push_gpr(index),
                Mem::RipLabel { .. } | Mem::RipSym { .. } => {}
            },
            TableOperand::Tmm(_) | TableOperand::St(_) | TableOperand::Imm(_) => {}
        }
    }
    // Implicit architectural registers read/written by specific mnemonics.
    match form.mnemonic {
        "mulx" => u.push_gpr(Gpr::Rdx),
        "rdtsc" | "cdq" | "cqo" | "cwd" => {
            u.push_gpr(Gpr::Rax);
            u.push_gpr(Gpr::Rdx);
        }
        "rdtscp" | "xgetbv" | "xsetbv" => {
            u.push_gpr(Gpr::Rax);
            u.push_gpr(Gpr::Rcx);
            u.push_gpr(Gpr::Rdx);
        }
        "cpuid" | "cmpxchg8b" | "cmpxchg16b" => {
            u.push_gpr(Gpr::Rax);
            u.push_gpr(Gpr::Rbx);
            u.push_gpr(Gpr::Rcx);
            u.push_gpr(Gpr::Rdx);
        }
        "cmpxchg" | "cbw" | "cwde" | "cdqe" | "lahf" | "sahf" | "clzero" => {
            u.push_gpr(Gpr::Rax);
        }
        "xlatb" => {
            u.push_gpr(Gpr::Rax);
            u.push_gpr(Gpr::Rbx);
        }
        "syscall" => {
            u.push_gpr(Gpr::Rax);
            u.push_gpr(Gpr::Rcx);
            u.push_gpr(Gpr::R11);
        }
        "movsb" | "movsw" | "movsd" | "movsq" | "cmpsb" | "cmpsw" | "cmpsd" | "cmpsq" => {
            u.push_gpr(Gpr::Rsi);
            u.push_gpr(Gpr::Rdi);
            u.push_gpr(Gpr::Rcx);
        }
        "stosb" | "stosw" | "stosd" | "stosq" | "scasb" | "scasw" | "scasd" | "scasq" => {
            u.push_gpr(Gpr::Rax);
            u.push_gpr(Gpr::Rdi);
            u.push_gpr(Gpr::Rcx);
        }
        "lodsb" | "lodsw" | "lodsd" | "lodsq" => {
            u.push_gpr(Gpr::Rax);
            u.push_gpr(Gpr::Rsi);
            u.push_gpr(Gpr::Rcx);
        }
        "mul" | "div" | "idiv" => {
            u.push_gpr(Gpr::Rax);
            u.push_gpr(Gpr::Rdx);
        }
        "imul" if ops.len() == 1 => {
            u.push_gpr(Gpr::Rax);
            u.push_gpr(Gpr::Rdx);
        }
        "xsave" | "xsave64" | "xsavec" | "xsavec64" | "xsaveopt" | "xsaveopt64" | "xsaves"
        | "xsaves64" | "xrstor" | "xrstor64" | "xrstors" | "xrstors64" => {
            u.push_gpr(Gpr::Rax);
            u.push_gpr(Gpr::Rdx);
        }
        "sha256rnds2" | "pblendvb" | "blendvps" | "blendvpd" => {
            u.vec_banks |= 1u32 << 0;
        }
        "vzeroall" => {
            u.vec_banks = 0xFFFF;
            u.uses_wide_avx = true;
        }
        _ => {}
    }
    u
}

fn evex_broadcast_geometry(prefix: PrefixKind) -> Option<(u8, u8)> {
    let PrefixKind::Evex { ll, tuple, .. } = prefix else {
        return None;
    };
    let vl_bytes: u8 = match ll {
        0 => 16,
        1 => 32,
        2 => 64,
        _ => return None,
    };
    match tuple {
        EvexTuple::Full1 => Some((1, vl_bytes)),
        EvexTuple::Full2 => Some((2, vl_bytes / 2)),
        EvexTuple::Full4 => Some((4, vl_bytes / 4)),
        EvexTuple::Full8 => Some((8, vl_bytes / 8)),
        EvexTuple::Half2 => Some((2, (vl_bytes / 2) / 2)),
        EvexTuple::Half4 => Some((4, (vl_bytes / 2) / 4)),
        EvexTuple::Half8 => Some((8, (vl_bytes / 2) / 8)),
        _ => None,
    }
}

fn form_matches_ops(form: &X86EncForm, ops: &[TableOperand], dec: EvexDecorations) -> bool {
    // Check EVEX decorator compatibility before matching operands.
    if let PrefixKind::Evex { evex_flags, ll, .. } = form.prefix {
        if !matches!(dec.mask.k, KReg::K0) && (evex_flags & EVEX_ALLOW_MASK) == 0 {
            return false;
        }
        if dec.mask.zeroing && (evex_flags & EVEX_ALLOW_ZERO) == 0 {
            return false;
        }
        if dec.broadcast && (evex_flags & EVEX_ALLOW_BCST) == 0 {
            return false;
        }
        if dec.rounding.is_some()
            && ((evex_flags & EVEX_ALLOW_ROUND) == 0 || (ll != 2 && ll != 3))
        {
            return false;
        }
        if dec.sae_only && ((evex_flags & (EVEX_ALLOW_SAE | EVEX_ALLOW_ROUND)) == 0) {
            return false;
        }
    } else if dec.requires_evex() {
        return false;
    }

    let bcst_geom = evex_broadcast_geometry(form.prefix);
    for (idx, &op) in ops.iter().enumerate() {
        if !operand_matches(form.ops[idx].kind, op, bcst_geom) {
            return false;
        }
    }
    true
}

fn operand_matches(kind: OpKind, op: TableOperand, bcst_geom: Option<(u8, u8)>) -> bool {
    match (kind, op) {
        (OpKind::R8, TableOperand::Gpr(_, GprSize::B8)) => true,
        (OpKind::R16, TableOperand::Gpr(_, GprSize::B16)) => true,
        (OpKind::R32, TableOperand::Gpr(_, GprSize::B32)) => true,
        (OpKind::R64, TableOperand::Gpr(_, GprSize::B64)) => true,
        (OpKind::Rm8, TableOperand::Gpr(_, GprSize::B8)) => true,
        (OpKind::Rm8, TableOperand::Mem { ptr_bytes: None | Some(1), broadcast_lanes: None, .. }) => true,
        (OpKind::Rm16, TableOperand::Gpr(_, GprSize::B16)) => true,
        (OpKind::Rm16, TableOperand::Mem { ptr_bytes: None | Some(2), broadcast_lanes: None, .. }) => true,
        (OpKind::Rm32, TableOperand::Gpr(_, GprSize::B32)) => true,
        (OpKind::Rm32, TableOperand::Mem { ptr_bytes: None | Some(4), broadcast_lanes: None, .. }) => true,
        (OpKind::Rm64, TableOperand::Gpr(_, GprSize::B64)) => true,
        (OpKind::Rm64, TableOperand::Mem { ptr_bytes: None | Some(8), broadcast_lanes: None, .. }) => true,
        (OpKind::M, TableOperand::Mem { broadcast_lanes: None, .. }) => true,
        (OpKind::M8, TableOperand::Mem { ptr_bytes: None | Some(1), broadcast_lanes: None, .. }) => true,
        (OpKind::M16, TableOperand::Mem { ptr_bytes: None | Some(2), broadcast_lanes: None, .. }) => true,
        (OpKind::M32, TableOperand::Mem { ptr_bytes: None | Some(4), broadcast_lanes: None, .. }) => true,
        (OpKind::M64, TableOperand::Mem { ptr_bytes: None | Some(8), broadcast_lanes: None, .. }) => true,
        (OpKind::M80, TableOperand::Mem { ptr_bytes: Some(10), broadcast_lanes: None, .. }) => true,
        (OpKind::M128, TableOperand::Mem { ptr_bytes: None | Some(16), broadcast_lanes: None, .. }) => true,
        (OpKind::M256, TableOperand::Mem { ptr_bytes: None | Some(32), broadcast_lanes: None, .. }) => true,
        (OpKind::M512, TableOperand::Mem { ptr_bytes: None | Some(64), broadcast_lanes: None, .. }) => true,
        (OpKind::SibMem, TableOperand::Mem { mem, broadcast_lanes: None, .. }) => {
            matches!(mem, Mem::BaseIndex { .. } | Mem::IndexDisp { .. } | Mem::Base { .. })
        }
        (OpKind::Xmm, TableOperand::Vec(_, VecWidth::V128)) => true,
        (OpKind::Ymm, TableOperand::Vec(_, VecWidth::V256)) => true,
        (OpKind::Zmm, TableOperand::Vec(_, VecWidth::V512)) => true,
        (OpKind::XmmM16, TableOperand::Vec(_, VecWidth::V128)) => true,
        (OpKind::XmmM16, TableOperand::Mem { ptr_bytes: None | Some(2), broadcast_lanes: None, .. }) => true,
        (OpKind::XmmM32, TableOperand::Vec(_, VecWidth::V128)) => true,
        (OpKind::XmmM32, TableOperand::Mem { ptr_bytes: None | Some(4), broadcast_lanes: None, .. }) => true,
        (OpKind::XmmM64, TableOperand::Vec(_, VecWidth::V128)) => true,
        (OpKind::XmmM64, TableOperand::Mem { ptr_bytes: None | Some(8), broadcast_lanes: None, .. }) => true,
        (OpKind::XmmM128, TableOperand::Vec(_, VecWidth::V128)) => true,
        (OpKind::XmmM128, TableOperand::Mem { ptr_bytes: None | Some(16), broadcast_lanes: None, .. }) => true,
        (OpKind::YmmM256, TableOperand::Vec(_, VecWidth::V256)) => true,
        (OpKind::YmmM256, TableOperand::Mem { ptr_bytes: None | Some(32), broadcast_lanes: None, .. }) => true,
        (OpKind::ZmmM512, TableOperand::Vec(_, VecWidth::V512)) => true,
        (OpKind::ZmmM512, TableOperand::Mem { ptr_bytes: None | Some(64), broadcast_lanes: None, .. }) => true,
        (OpKind::XmmM128Bcst, TableOperand::Vec(_, VecWidth::V128)) => true,
        (OpKind::XmmM128Bcst, TableOperand::Mem { ptr_bytes, broadcast_lanes, .. }) => {
            match_bcst_mem(16, ptr_bytes, broadcast_lanes, bcst_geom)
        }
        (OpKind::YmmM256Bcst, TableOperand::Vec(_, VecWidth::V256)) => true,
        (OpKind::YmmM256Bcst, TableOperand::Mem { ptr_bytes, broadcast_lanes, .. }) => {
            match_bcst_mem(32, ptr_bytes, broadcast_lanes, bcst_geom)
        }
        (OpKind::ZmmM512Bcst, TableOperand::Vec(_, VecWidth::V512)) => true,
        (OpKind::ZmmM512Bcst, TableOperand::Mem { ptr_bytes, broadcast_lanes, .. }) => {
            match_bcst_mem(64, ptr_bytes, broadcast_lanes, bcst_geom)
        }
        (OpKind::K, TableOperand::KReg(_)) => true,
        (OpKind::KEven, TableOperand::KReg(k)) => (k.enc() & 1) == 0,
        (OpKind::KM8, TableOperand::KReg(_)) => true,
        (OpKind::KM8, TableOperand::Mem { ptr_bytes: None | Some(1), broadcast_lanes: None, .. }) => true,
        (OpKind::KM16, TableOperand::KReg(_)) => true,
        (OpKind::KM16, TableOperand::Mem { ptr_bytes: None | Some(2), broadcast_lanes: None, .. }) => true,
        (OpKind::KM32, TableOperand::KReg(_)) => true,
        (OpKind::KM32, TableOperand::Mem { ptr_bytes: None | Some(4), broadcast_lanes: None, .. }) => true,
        (OpKind::KM64, TableOperand::KReg(_)) => true,
        (OpKind::KM64, TableOperand::Mem { ptr_bytes: None | Some(8), broadcast_lanes: None, .. }) => true,
        (OpKind::Tmm, TableOperand::Tmm(_)) => true,
        (OpKind::St, TableOperand::St(_)) => true,
        (OpKind::St0, TableOperand::St(StReg(0))) => true,
        (OpKind::Imm8, TableOperand::Imm(v)) => (-128..=255).contains(&v),
        (OpKind::Imm16, TableOperand::Imm(v)) => (-32768..=65535).contains(&v),
        (OpKind::Imm32, TableOperand::Imm(v)) => (i128::from(i32::MIN)..=i128::from(u32::MAX)).contains(&v),
        (OpKind::Imm64, TableOperand::Imm(v)) => (i128::from(i64::MIN)..=i128::from(u64::MAX)).contains(&v),
        (OpKind::Imm1, TableOperand::Imm(1)) => true,
        (OpKind::Cl, TableOperand::Gpr(Gpr::Rcx, GprSize::B8)) => true,
        (OpKind::Al, TableOperand::Gpr(Gpr::Rax, GprSize::B8)) => true,
        (OpKind::Ax, TableOperand::Gpr(Gpr::Rax, GprSize::B16)) => true,
        (OpKind::Eax, TableOperand::Gpr(Gpr::Rax, GprSize::B32)) => true,
        (OpKind::Rax, TableOperand::Gpr(Gpr::Rax, GprSize::B64)) => true,
        (OpKind::Dx, TableOperand::Gpr(Gpr::Rdx, GprSize::B16)) => true,
        (OpKind::Xmm0, TableOperand::Vec(v, VecWidth::V128)) => v.enc() == 0,
        _ => false,
    }
}

fn match_bcst_mem(
    full_bytes: u8,
    ptr_bytes: Option<u8>,
    broadcast_lanes: Option<u8>,
    bcst_geom: Option<(u8, u8)>,
) -> bool {
    if let Some(lanes) = broadcast_lanes {
        let Some((elem_bytes, expected_lanes)) = bcst_geom else {
            return false;
        };
        lanes == expected_lanes && ptr_bytes.is_none_or(|pb| pb == elem_bytes)
    } else {
        ptr_bytes.is_none_or(|pb| pb == full_bytes)
    }
}

fn reg_index(op: TableOperand) -> Option<(u8, bool)> {
    match op {
        TableOperand::Gpr(g, sz) => Some((g.enc(), sz == GprSize::B8 && g.needs_rex_for_byte())),
        TableOperand::Vec(v, _) => Some((v.enc(), false)),
        TableOperand::KReg(k) => Some((k.enc(), false)),
        TableOperand::Tmm(t) => Some((t.enc(), false)),
        TableOperand::St(s) => Some((s.enc(), false)),
        _ => None,
    }
}

/// Emits one matched [`X86EncForm`] with exact Legacy/REX/VEX/EVEX/ModRM/SIB/disp/imm bytes.
pub fn emit_table_form(
    asm: &mut Assembler,
    form: &X86EncForm,
    ops: &[TableOperand],
    dec: EvexDecorations,
    lock: bool,
) -> Result<(), EncodeError> {
    let mut reg_val: u8 = 0;
    let mut vvvv_val: u8 = 0;
    let mut opreg_val: u8 = 0;
    let mut rm_op: Option<(TableOperand, OpKind)> = None;
    let mut imm_buf = [0u8; 8];
    let mut imm_len: usize = 0;
    let mut force_rex_byte = false;

    for (idx, &op) in ops.iter().enumerate() {
        let spec = form.ops[idx];
        match spec.role {
            OpRole::Reg => {
                let (r, br) = reg_index(op).unwrap_or((0, false));
                reg_val = r;
                force_rex_byte |= br;
            }
            OpRole::Rm => {
                if let Some((_, br)) = reg_index(op) {
                    force_rex_byte |= br;
                }
                rm_op = Some((op, spec.kind));
            }
            OpRole::Vvvv => {
                let (r, br) = reg_index(op).unwrap_or((0, false));
                vvvv_val = r;
                force_rex_byte |= br;
            }
            OpRole::OpcodeReg => {
                let (r, br) = reg_index(op).unwrap_or((0, false));
                opreg_val = r;
                force_rex_byte |= br;
            }
            OpRole::Imm8 => {
                if let TableOperand::Imm(v) = op {
                    imm_buf[imm_len] = v as u8;
                    imm_len += 1;
                }
            }
            OpRole::Imm16 => {
                if let TableOperand::Imm(v) = op {
                    let b = (v as u16).to_le_bytes();
                    imm_buf[imm_len..imm_len + 2].copy_from_slice(&b);
                    imm_len += 2;
                }
            }
            OpRole::Imm32 => {
                if let TableOperand::Imm(v) = op {
                    let b = (v as u32).to_le_bytes();
                    imm_buf[imm_len..imm_len + 4].copy_from_slice(&b);
                    imm_len += 4;
                }
            }
            OpRole::Imm64 => {
                if let TableOperand::Imm(v) = op {
                    let b = (v as u64).to_le_bytes();
                    imm_buf[imm_len..imm_len + 8].copy_from_slice(&b);
                    imm_len += 8;
                }
            }
            OpRole::Is4 => {
                let (r, _) = reg_index(op).unwrap_or((0, false));
                imm_buf[imm_len] = (r & 0xF) << 4;
                imm_len += 1;
            }
            OpRole::Implicit | OpRole::None => {}
        }
    }

    let is_mem = matches!(rm_op, Some((TableOperand::Mem { .. }, _)));
    if lock {
        let lockable = matches!(
            form.mnemonic,
            "add"
                | "adc"
                | "and"
                | "btc"
                | "btr"
                | "bts"
                | "cmpxchg"
                | "cmpxchg8b"
                | "cmpxchg16b"
                | "dec"
                | "inc"
                | "neg"
                | "not"
                | "or"
                | "sbb"
                | "sub"
                | "xadd"
                | "xchg"
                | "xor"
        );
        let mem_dst_ok = if form.mnemonic == "xchg" {
            is_mem
        } else {
            matches!(ops.first(), Some(TableOperand::Mem { .. }))
        };
        if !lockable || !mem_dst_ok {
            return Err(EncodeError::LockRequiresMemory);
        }
    }

    // Validate EVEX constraints.
    let evex_disp8_n: Option<i32> = if let PrefixKind::Evex { ll, tuple, .. } = form.prefix {
        if dec.mask.zeroing && matches!(dec.mask.k, KReg::K0) {
            return Err(EncodeError::EvexZeroingWithoutMask);
        }
        if dec.broadcast && (dec.rounding.is_some() || dec.sae_only) {
            return Err(EncodeError::EvexBroadcastWithRounding);
        }
        if dec.broadcast && !is_mem {
            return Err(EncodeError::InvalidEvexBroadcast);
        }
        if (dec.rounding.is_some() || dec.sae_only) && is_mem {
            return Err(EncodeError::InvalidEvexRounding);
        }
        let width = match ll {
            0 => VecWidth::V128,
            1 => VecWidth::V256,
            2 => VecWidth::V512,
            _ => VecWidth::V128,
        };
        Some(tuple.to_tuple_type().disp8_scale(width, dec.broadcast))
    } else {
        None
    };

    // Prepare ModRM / SIB / disp / fixup info.
    let mut seg_override: Option<Segment> = None;
    let mut rm_b: u8 = 0;
    let mut rm_x: u8 = 0;
    let mut modrm_bytes = [0u8; 6];
    let mut modrm_len: usize = 0;
    let mut rip_sym_fixup: Option<(SymRef, SymReloc, i64)> = None;
    let mut rip_label_fixup: Option<(LabelId, i32)> = None;
    let mut disp_rel_off_in_modrm: usize = 0;

    match form.modrm {
        ModRmMode::None => {}
        ModRmMode::Fixed(b) => {
            modrm_bytes[0] = b;
            modrm_len = 1;
        }
        ModRmMode::PlusReg => {
            rm_b = (opreg_val >> 3) & 1;
        }
        ModRmMode::RegFixedRm(fixed_rm) => {
            modrm_bytes[0] = 0xC0 | ((reg_val & 7) << 3) | (fixed_rm & 7);
            modrm_len = 1;
        }
        ModRmMode::Reg | ModRmMode::Ext(_) => {
            let reg_field = match form.modrm {
                ModRmMode::Ext(d) => d & 7,
                _ => reg_val & 7,
            };
            let (rm_operand, rm_kind) = rm_op.ok_or(EncodeError::InvalidOperandSize {
                op: form.mnemonic,
                size: GprSize::B64,
            })?;
            match rm_operand {
                TableOperand::Mem { mem, .. } => {
                    let force_sib = rm_kind == OpKind::SibMem;
                    encode_mem_modrm(
                        mem,
                        reg_field,
                        force_sib,
                        evex_disp8_n,
                        &mut seg_override,
                        &mut rm_b,
                        &mut rm_x,
                        &mut modrm_bytes,
                        &mut modrm_len,
                        &mut disp_rel_off_in_modrm,
                        &mut rip_sym_fixup,
                        &mut rip_label_fixup,
                    )?;
                }
                other => {
                    let (r, _) = reg_index(other).unwrap_or((0, false));
                    rm_b = (r >> 3) & 1;
                    rm_x = (r >> 4) & 1; // EVEX.X holds rm[4] for reg-reg
                    modrm_bytes[0] = 0xC0 | (reg_field << 3) | (r & 7);
                    modrm_len = 1;
                }
            }
        }
    }

    // Emit segment override and LOCK prefix first.
    if let Some(seg) = seg_override {
        asm.emit_raw(&[seg as u8]);
    }
    if lock {
        asm.emit_raw(&[0xF0]);
    }

    let op_byte = if matches!(form.modrm, ModRmMode::PlusReg) {
        form.opcode.wrapping_add(opreg_val & 7)
    } else {
        form.opcode
    };

    match form.prefix {
        PrefixKind::Legacy
        | PrefixKind::Legacy66
        | PrefixKind::LegacyF2
        | PrefixKind::LegacyF3
        | PrefixKind::RexW
        | PrefixKind::Legacy66RexW
        | PrefixKind::LegacyF2RexW
        | PrefixKind::LegacyF3RexW => {
            match form.prefix {
                PrefixKind::Legacy66 | PrefixKind::Legacy66RexW => asm.emit_raw(&[0x66]),
                PrefixKind::LegacyF2 | PrefixKind::LegacyF2RexW => asm.emit_raw(&[0xF2]),
                PrefixKind::LegacyF3 | PrefixKind::LegacyF3RexW => asm.emit_raw(&[0xF3]),
                _ => {}
            }
            let rex_w = u8::from(matches!(
                form.prefix,
                PrefixKind::RexW
                    | PrefixKind::Legacy66RexW
                    | PrefixKind::LegacyF2RexW
                    | PrefixKind::LegacyF3RexW
            ));
            let rex_r = if matches!(form.modrm, ModRmMode::Reg | ModRmMode::RegFixedRm(_)) {
                (reg_val >> 3) & 1
            } else {
                0
            };
            let rex = 0x40 | (rex_w << 3) | (rex_r << 2) | (rm_x << 1) | rm_b;
            if rex != 0x40 || force_rex_byte {
                asm.emit_raw(&[rex]);
            }
            match form.map {
                OpMap::Legacy1 => {}
                OpMap::M0F => asm.emit_raw(&[0x0F]),
                OpMap::M0F38 => asm.emit_raw(&[0x0F, 0x38]),
                OpMap::M0F3A => asm.emit_raw(&[0x0F, 0x3A]),
                OpMap::Map5 | OpMap::Map6 => {
                    return Err(EncodeError::InvalidOperandSize {
                        op: form.mnemonic,
                        size: GprSize::B64,
                    });
                }
            }
            asm.emit_raw(&[op_byte]);
        }
        PrefixKind::Vex { pp, l, w } => {
            let mm = form.map as u8;
            let r_bit = if matches!(form.modrm, ModRmMode::Reg | ModRmMode::RegFixedRm(_)) {
                (reg_val >> 3) & 1
            } else {
                0
            };
            let can_vex2 = mm == 1 && w == 0 && rm_x == 0 && rm_b == 0;
            if dec.prefix_force == PrefixForce::Vex2 && !can_vex2 {
                return Err(EncodeError::InvalidOperandSize {
                    op: form.mnemonic,
                    size: GprSize::B64,
                });
            }
            if can_vex2 && dec.prefix_force != PrefixForce::Vex3 {
                let p = ((r_bit ^ 1) << 7)
                    | (((!vvvv_val) & 0xF) << 3)
                    | ((l & 1) << 2)
                    | (pp & 3);
                asm.emit_raw(&[0xC5, p, op_byte]);
            } else {
                let p0 = ((r_bit ^ 1) << 7)
                    | ((rm_x ^ 1) << 6)
                    | ((rm_b ^ 1) << 5)
                    | (mm & 0x1F);
                let p1 = ((w & 1) << 7)
                    | (((!vvvv_val) & 0xF) << 3)
                    | ((l & 1) << 2)
                    | (pp & 3);
                asm.emit_raw(&[0xC4, p0, p1, op_byte]);
            }
        }
        PrefixKind::Evex { pp, ll, w, .. } => {
            let mm = form.map as u8;
            let (r_bit, rp_bit) = if matches!(form.modrm, ModRmMode::Reg | ModRmMode::RegFixedRm(_))
            {
                ((reg_val >> 3) & 1, (reg_val >> 4) & 1)
            } else {
                (0, 0)
            };
            let vp_bit = (vvvv_val >> 4) & 1;
            let (eff_ll, b_flag) = if let Some(rnd) = dec.rounding {
                (rnd as u8, 1u8)
            } else if dec.sae_only {
                (0u8, 1u8)
            } else if dec.broadcast {
                (if ll == 3 { 0 } else { ll & 3 }, 1u8)
            } else {
                (if ll == 3 { 0 } else { ll & 3 }, 0u8)
            };
            let p0 = ((r_bit ^ 1) << 7)
                | ((rm_x ^ 1) << 6)
                | ((rm_b ^ 1) << 5)
                | ((rp_bit ^ 1) << 4)
                | (mm & 0x7);
            let p1 = ((w & 1) << 7) | (((!vvvv_val) & 0xF) << 3) | 0x04 | (pp & 3);
            let p2 = (u8::from(dec.mask.zeroing) << 7)
                | ((eff_ll & 3) << 5)
                | (b_flag << 4)
                | ((vp_bit ^ 1) << 3)
                | (dec.mask.k.enc() & 7);
            asm.emit_raw(&[0x62, p0, p1, p2, op_byte]);
        }
    }

    let modrm_start = asm.offset();
    if modrm_len > 0 {
        asm.emit_raw(&modrm_bytes[..modrm_len]);
    }
    if imm_len > 0 {
        asm.emit_raw(&imm_buf[..imm_len]);
    }

    if let Some((sym, reloc, addend)) = rip_sym_fixup {
        asm.push_sym_reloc(RelocFixup {
            offset: modrm_start + disp_rel_off_in_modrm as u32,
            sym,
            reloc,
            addend,
            imm_bytes: imm_len as u8,
        });
    } else if let Some((label, addend)) = rip_label_fixup {
        asm.push_rip_label_fixup(
            modrm_start + disp_rel_off_in_modrm as u32,
            label,
            addend,
            imm_len as u8,
        );
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_mem_modrm(
    mem: Mem,
    reg_field: u8,
    force_sib: bool,
    evex_disp8_n: Option<i32>,
    seg_override: &mut Option<Segment>,
    rm_b: &mut u8,
    rm_x: &mut u8,
    out: &mut [u8; 6],
    out_len: &mut usize,
    disp_off: &mut usize,
    rip_sym: &mut Option<(SymRef, SymReloc, i64)>,
    rip_label: &mut Option<(LabelId, i32)>,
) -> Result<(), EncodeError> {
    let compress_disp = |disp: i32, must_have_disp: bool| -> (u8, Option<u8>, Option<i32>) {
        if disp == 0 && !must_have_disp {
            return (0, None, None);
        }
        if let Some(n) = evex_disp8_n {
            if n > 0 && disp % n == 0 {
                let q = disp / n;
                if (-128..=127).contains(&q) {
                    return (1, Some(q as i8 as u8), None);
                }
            }
            return (2, None, Some(disp));
        }
        if (-128..=127).contains(&disp) {
            (1, Some(disp as i8 as u8), None)
        } else {
            (2, None, Some(disp))
        }
    };

    match mem {
        Mem::Base { base, disp, seg } => {
            *seg_override = seg;
            *rm_b = u8::from(base.high_bit());
            let low = base.low3();
            let (mod_bits, d8, d32) = compress_disp(disp, low == 5);
            if force_sib || low == 4 {
                out[0] = (mod_bits << 6) | (reg_field << 3) | 4;
                out[1] = (4 << 3) | low; // index=none(4), base=low
                *out_len = 2;
            } else {
                out[0] = (mod_bits << 6) | (reg_field << 3) | low;
                *out_len = 1;
            }
            if let Some(b) = d8 {
                *disp_off = *out_len;
                out[*out_len] = b;
                *out_len += 1;
            } else if let Some(d) = d32 {
                *disp_off = *out_len;
                out[*out_len..*out_len + 4].copy_from_slice(&d.to_le_bytes());
                *out_len += 4;
            }
        }
        Mem::BaseIndex {
            base,
            index,
            scale,
            disp,
            seg,
        } => {
            if index == Gpr::Rsp {
                return Err(EncodeError::InvalidSibIndexRsp);
            }
            *seg_override = seg;
            *rm_b = u8::from(base.high_bit());
            *rm_x = u8::from(index.high_bit());
            let low = base.low3();
            let (mod_bits, d8, d32) = compress_disp(disp, low == 5);
            out[0] = (mod_bits << 6) | (reg_field << 3) | 4;
            out[1] = (scale.bits() << 6) | (index.low3() << 3) | low;
            *out_len = 2;
            if let Some(b) = d8 {
                *disp_off = *out_len;
                out[*out_len] = b;
                *out_len += 1;
            } else if let Some(d) = d32 {
                *disp_off = *out_len;
                out[*out_len..*out_len + 4].copy_from_slice(&d.to_le_bytes());
                *out_len += 4;
            }
        }
        Mem::IndexDisp {
            index,
            scale,
            disp,
            seg,
        } => {
            if index == Gpr::Rsp {
                return Err(EncodeError::InvalidSibIndexRsp);
            }
            *seg_override = seg;
            *rm_x = u8::from(index.high_bit());
            out[0] = (reg_field << 3) | 4;
            out[1] = (scale.bits() << 6) | (index.low3() << 3) | 5;
            out[2..6].copy_from_slice(&disp.to_le_bytes());
            *disp_off = 2;
            *out_len = 6;
        }
        Mem::RipLabel { label, addend } => {
            out[0] = (reg_field << 3) | 5;
            out[1..5].copy_from_slice(&[0, 0, 0, 0]);
            *disp_off = 1;
            *out_len = 5;
            *rip_label = Some((label, addend));
        }
        Mem::RipSym { sym, reloc, addend } => {
            out[0] = (reg_field << 3) | 5;
            out[1..5].copy_from_slice(&[0, 0, 0, 0]);
            *disp_off = 1;
            *out_len = 5;
            *rip_sym = Some((sym, reloc, addend));
        }
    }
    Ok(())
}

// =========================================================================
// Clean-room Intel & AT&T assembly statement parser for table_emit
// =========================================================================

/// Parses and emits a complete x86-64 assembly statement (Intel or AT&T) via `isa_tables`,
/// returning architectural register usage metadata when emitted.
pub fn try_emit_x86_table_asm_with_usage(
    asm: &mut Assembler,
    raw_mnem: &str,
    raw_ops: &str,
    att_syntax: bool,
    lock: bool,
    syms: &mut dyn AsmSymLookup,
) -> Result<Option<TableRegUsage>, String> {
    let mut dec = EvexDecorations::default();
    let mut mnem_s = raw_mnem.trim().to_ascii_lowercase();
    let mut ops_str = raw_ops.trim();

    // Handle leading `{evex}` / `{vex}` / `{vex2}` / `{vex3}` pseudo-prefixes.
    let forced = match mnem_s.as_str() {
        "{evex}" => Some(PrefixForce::Evex),
        "{vex}" => Some(PrefixForce::Vex),
        "{vex2}" => Some(PrefixForce::Vex2),
        "{vex3}" => Some(PrefixForce::Vex3),
        _ => None,
    };
    if let Some(pf) = forced {
        dec.prefix_force = pf;
        let mut sp = ops_str.splitn(2, |c: char| c.is_ascii_whitespace());
        mnem_s = sp.next().unwrap_or("").to_ascii_lowercase();
        ops_str = sp.next().unwrap_or("").trim();
    }

    // Split top-level comma-separated operands (respecting `[...]` and `(...)`).
    let mut raw_tokens = split_top_level_csv(ops_str);
    if att_syntax && raw_tokens.len() > 1 {
        raw_tokens.reverse();
    }

    let mut ops: Vec<TableOperand> = Vec::with_capacity(raw_tokens.len());
    for tok in raw_tokens {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        // Standalone rounding / SAE operand (e.g., `vaddps zmm0, zmm1, zmm2, {rn-sae}`).
        if let Some(parsed_rnd) = parse_rounding_or_sae(t) {
            match parsed_rnd {
                Some(r) => dec.rounding = Some(r),
                None => dec.sae_only = true,
            }
            continue;
        }
        let is_dst = ops.is_empty();
        let (clean_tok, op_bcst_lanes) = strip_operand_decorators(t, is_dst, &mut dec)?;
        let Some(mut parsed) = parse_table_operand(clean_tok, att_syntax, syms) else {
            return Ok(None);
        };
        if let Some(lanes) = op_bcst_lanes {
            if let TableOperand::Mem {
                broadcast_lanes, ..
            } = &mut parsed
            {
                *broadcast_lanes = Some(lanes);
                dec.broadcast = true;
            } else {
                return Err(format!("EVEX broadcast `{{1to{lanes}}}` requires memory operand: `{t}`"));
            }
        }
        ops.push(parsed);
    }

    // Try exact mnemonic first; for AT&T syntax also try stripping `b`/`w`/`l`/`q` size suffix.
    if let Some(usage) = try_emit_x86_table_ops_with_usage(asm, &mnem_s, &ops, dec, lock)? {
        return Ok(Some(usage));
    }
    if att_syntax && mnem_s.len() >= 3 {
        let (base, suf) = mnem_s.split_at(mnem_s.len() - 1);
        let mem_bytes = match suf {
            "b" => Some(1u8),
            "w" => Some(2u8),
            "l" => Some(4u8),
            "q" => Some(8u8),
            _ => None,
        };
        if let Some(nb) = mem_bytes {
            let mut ops_sized = ops;
            for op in &mut ops_sized {
                if let TableOperand::Mem { ptr_bytes, .. } = op
                    && ptr_bytes.is_none()
                {
                    *ptr_bytes = Some(nb);
                }
            }
            if let Some(usage) = try_emit_x86_table_ops_with_usage(asm, base, &ops_sized, dec, lock)? {
                return Ok(Some(usage));
            }
        }
    }
    Ok(None)
}

/// Convenience wrapper for `global_asm.rs` returning `Ok(true)` if matched and emitted.
pub fn try_emit_x86_table_asm(
    asm: &mut Assembler,
    raw_mnem: &str,
    raw_ops: &str,
    att_syntax: bool,
    lock: bool,
    syms: &mut dyn AsmSymLookup,
) -> Result<bool, String> {
    Ok(
        try_emit_x86_table_asm_with_usage(asm, raw_mnem, raw_ops, att_syntax, lock, syms)?
            .is_some(),
    )
}

fn split_top_level_csv(s: &str) -> Vec<&str> {
    if s.trim().is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '[' | '(' | '{' => depth += 1,
            ']' | ')' | '}' => depth -= 1,
            ',' if depth == 0 => {
                out.push(s[start..idx].trim());
                start = idx + 1;
            }
            _ => {}
        }
    }
    out.push(s[start..].trim());
    out
}

fn parse_rounding_or_sae(tok: &str) -> Option<Option<EvexRounding>> {
    match tok.to_ascii_lowercase().as_str() {
        "{rn-sae}" => Some(Some(EvexRounding::RnSae)),
        "{rd-sae}" => Some(Some(EvexRounding::RdSae)),
        "{ru-sae}" => Some(Some(EvexRounding::RuSae)),
        "{rz-sae}" => Some(Some(EvexRounding::RzSae)),
        "{sae}" => Some(None),
        _ => None,
    }
}

fn strip_operand_decorators<'a>(
    tok: &'a str,
    is_dst: bool,
    dec: &mut EvexDecorations,
) -> Result<(&'a str, Option<u8>), String> {
    let mut s = tok.trim();
    let mut bcst_lanes: Option<u8> = None;
    while let Some(open) = s.rfind('{') {
        if !s.ends_with('}') {
            break;
        }
        let inner = s[open + 1..s.len() - 1]
            .trim()
            .trim_start_matches('%')
            .to_ascii_lowercase();
        if inner == "z" {
            if !is_dst {
                return Err(format!("EVEX `{{z}}` decorator is only valid on destination operand: `{tok}`"));
            }
            dec.mask.zeroing = true;
        } else if let Some(k_num) = inner.strip_prefix('k').and_then(|r| r.parse::<u8>().ok()) {
            if !is_dst {
                return Err(format!("EVEX mask `{{{inner}}}` is only valid on destination operand: `{tok}`"));
            }
            let k = KReg::from_enc(k_num)
                .ok_or_else(|| format!("invalid EVEX mask register `{{{inner}}}`"))?;
            dec.mask.k = k;
        } else if let Some(lanes) = match inner.as_str() {
            "1to2" => Some(2u8),
            "1to4" => Some(4),
            "1to8" => Some(8),
            "1to16" => Some(16),
            "1to32" => Some(32),
            "1to64" => Some(64),
            _ => None,
        } {
            bcst_lanes = Some(lanes);
        } else if let Some(r) = parse_rounding_or_sae(&s[open..]) {
            match r {
                Some(rnd) => dec.rounding = Some(rnd),
                None => dec.sae_only = true,
            }
        } else {
            break;
        }
        s = s[..open].trim_end();
    }
    Ok((s, bcst_lanes))
}

fn parse_table_operand(
    raw: &str,
    att: bool,
    syms: &mut dyn AsmSymLookup,
) -> Option<TableOperand> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if att {
        if let Some(imm_s) = s.strip_prefix('$') {
            return syms.eval_imm(imm_s).map(TableOperand::Imm);
        }
        if let Some(reg_s) = s.strip_prefix('%') {
            return parse_register(reg_s);
        }
        if s.contains('(') || s.contains(':') {
            return parse_att_mem(s, syms);
        }
        return syms.eval_imm(s).map(TableOperand::Imm);
    }

    // Intel syntax: check registers first.
    if let Some(reg) = parse_register(s) {
        return Some(reg);
    }
    // Check memory operand (`[...]` or `<size> ptr [...]` or `fs:[...]`).
    if s.contains('[') {
        return parse_intel_mem(s, syms);
    }
    // Immediate expression.
    syms.eval_imm(s).map(TableOperand::Imm)
}

fn parse_register(tok: &str) -> Option<TableOperand> {
    let low = tok.trim().to_ascii_lowercase();
    if let Some((g, sz)) = parse_gpr_name(&low) {
        return Some(TableOperand::Gpr(g, sz));
    }
    if let Some(rest) = low.strip_prefix("xmm")
        && let Ok(n) = rest.parse::<u8>()
        && n < 32
    {
        return Some(TableOperand::Vec(VecReg::new(n), VecWidth::V128));
    }
    if let Some(rest) = low.strip_prefix("ymm")
        && let Ok(n) = rest.parse::<u8>()
        && n < 32
    {
        return Some(TableOperand::Vec(VecReg::new(n), VecWidth::V256));
    }
    if let Some(rest) = low.strip_prefix("zmm")
        && let Ok(n) = rest.parse::<u8>()
        && n < 32
    {
        return Some(TableOperand::Vec(VecReg::new(n), VecWidth::V512));
    }
    if let Some(rest) = low.strip_prefix('k')
        && let Ok(n) = rest.parse::<u8>()
        && let Some(k) = KReg::from_enc(n)
    {
        return Some(TableOperand::KReg(k));
    }
    if let Some(rest) = low.strip_prefix("tmm")
        && let Ok(n) = rest.parse::<u8>()
        && let Some(t) = Tmm::new(n)
    {
        return Some(TableOperand::Tmm(t));
    }
    if low == "st" {
        return Some(TableOperand::St(StReg(0)));
    }
    if let Some(inner) = low.strip_prefix("st(").and_then(|r| r.strip_suffix(')'))
        && let Ok(n) = inner.trim().parse::<u8>()
        && let Some(st) = StReg::new(n)
    {
        return Some(TableOperand::St(st));
    }
    None
}

fn parse_intel_mem(raw: &str, syms: &mut dyn AsmSymLookup) -> Option<TableOperand> {
    let mut s = raw.trim();
    let mut ptr_bytes: Option<u8> = None;
    let low = s.to_ascii_lowercase();
    for (kw, sz) in [
        ("byte ptr", 1u8),
        ("word ptr", 2),
        ("dword ptr", 4),
        ("qword ptr", 8),
        ("tbyte ptr", 10),
        ("xword ptr", 10),
        ("xmmword ptr", 16),
        ("oword ptr", 16),
        ("ymmword ptr", 32),
        ("zmmword ptr", 64),
    ] {
        if let Some(rest) = low.strip_prefix(kw)
            && (rest.is_empty() || rest.starts_with(char::is_whitespace) || rest.starts_with('['))
        {
            ptr_bytes = Some(sz);
            s = s[kw.len()..].trim();
            break;
        }
    }
    let mut seg: Option<Segment> = None;
    let low2 = s.to_ascii_lowercase();
    if low2.starts_with("fs:") {
        seg = Some(Segment::Fs);
        s = s[3..].trim();
    } else if low2.starts_with("gs:") {
        seg = Some(Segment::Gs);
        s = s[3..].trim();
    }

    let body = s.strip_suffix(']')?;
    let lbracket = body.find('[')?;
    let outer_disp = body[..lbracket].trim();
    let inner = body[lbracket + 1..].trim();
    let mem = parse_intel_mem_inner(outer_disp, inner, seg, syms)?;
    Some(TableOperand::Mem {
        mem,
        ptr_bytes,
        broadcast_lanes: None,
    })
}

fn split_intel_signed_terms(s: &str) -> Vec<(i8, &str)> {
    // Tokenize signed terms split by top-level `+` / `-` (folding unary signs like `[rax - -8]`).
    let mut terms: Vec<(i8, &str)> = Vec::new();
    let mut sign: i8 = 1;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        if ch == '+' || ch == '-' {
            let part = s[start..idx].trim();
            if part.is_empty() {
                if ch == '-' {
                    sign = -sign;
                }
            } else {
                terms.push((sign, part));
                sign = if ch == '+' { 1 } else { -1 };
            }
            start = idx + 1;
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        terms.push((sign, tail));
    }
    terms
}

fn parse_intel_mem_inner(
    outer_disp: &str,
    inner: &str,
    seg: Option<Segment>,
    syms: &mut dyn AsmSymLookup,
) -> Option<Mem> {
    let mut is_rip = false;
    let mut base: Option<Gpr> = None;
    let mut index: Option<(Gpr, Scale)> = None;
    let mut disp: i64 = 0;
    let mut sym_name: Option<(&str, bool)> = None;

    if !outer_disp.is_empty() {
        let outer_terms = split_intel_signed_terms(outer_disp);
        if outer_terms.is_empty() {
            return None;
        }
        for (sgn, term) in outer_terms {
            if let Some(v) = syms.eval_imm(term) {
                disp = disp.checked_add(i64::try_from(v).ok()? * i64::from(sgn))?;
            } else if sgn == 1
                && sym_name.is_none()
                && parse_gpr_name(&term.to_ascii_lowercase()).is_none()
            {
                if let Some(base_sym) = term
                    .strip_suffix("@GOTPCREL")
                    .or_else(|| term.strip_suffix("@gotpcrel"))
                {
                    sym_name = Some((base_sym, true));
                } else {
                    sym_name = Some((term, false));
                }
            } else {
                return None;
            }
        }
    }

    let terms = split_intel_signed_terms(inner);

    for (sgn, term) in terms {
        let low = term.to_ascii_lowercase();
        if low == "rip" && sgn == 1 {
            is_rip = true;
            continue;
        }
        if let Some((lhs, rhs)) = term.split_once('*') {
            if sgn < 0 {
                return None;
            }
            let (l, r) = (lhs.trim(), rhs.trim());
            let (reg_g, sc_n) = if let Some((g, GprSize::B64)) = parse_gpr_name(&l.to_ascii_lowercase()) {
                (g, syms.eval_imm(r)?)
            } else if let Some((g, GprSize::B64)) = parse_gpr_name(&r.to_ascii_lowercase()) {
                (g, syms.eval_imm(l)?)
            } else {
                return None;
            };
            let sc = Scale::from_bytes(u8::try_from(sc_n).ok()?)?;
            if index.is_some() {
                return None;
            }
            index = Some((reg_g, sc));
            continue;
        }
        if let Some((g, GprSize::B64)) = parse_gpr_name(&low) {
            if sgn < 0 {
                return None;
            }
            if base.is_none() {
                base = Some(g);
            } else if index.is_none() {
                index = Some((g, Scale::S1));
            } else {
                return None;
            }
            continue;
        }
        if let Some(v) = syms.eval_imm(term) {
            disp = disp.checked_add(i64::try_from(v).ok()? * i64::from(sgn))?;
            continue;
        }
        if sgn == 1 && sym_name.is_none() {
            if let Some(base_sym) = term.strip_suffix("@GOTPCREL").or_else(|| term.strip_suffix("@gotpcrel")) {
                sym_name = Some((base_sym, true));
            } else {
                sym_name = Some((term, false));
            }
            continue;
        }
        return None;
    }

    if is_rip {
        let (name, got) = sym_name?;
        return syms.resolve_rip_mem(name, disp, got);
    }
    if sym_name.is_some() {
        return None;
    }
    let disp32 = i32::try_from(disp).ok()?;
    match (base, index) {
        (Some(b), None) => Some(Mem::Base {
            base: b,
            disp: disp32,
            seg,
        }),
        (Some(b), Some((idx, scale))) => Some(Mem::BaseIndex {
            base: b,
            index: idx,
            scale,
            disp: disp32,
            seg,
        }),
        (None, Some((idx, scale))) => Some(Mem::IndexDisp {
            index: idx,
            scale,
            disp: disp32,
            seg,
        }),
        (None, None) => None,
    }
}

fn parse_att_mem(raw: &str, syms: &mut dyn AsmSymLookup) -> Option<TableOperand> {
    let mut s = raw.trim();
    let mut seg: Option<Segment> = None;
    let low = s.to_ascii_lowercase();
    if low.starts_with("%fs:") {
        seg = Some(Segment::Fs);
        s = s[4..].trim();
    } else if low.starts_with("%gs:") {
        seg = Some(Segment::Gs);
        s = s[4..].trim();
    }
    let open = s.find('(')?;
    let close = s.rfind(')')?;
    let disp_str = s[..open].trim();
    let inside = s[open + 1..close].trim();
    let parts: Vec<&str> = inside.split(',').map(str::trim).collect();
    if parts.len() == 1 && parts[0].eq_ignore_ascii_case("%rip") {
        let (sym, addend, got) = parse_att_rip_sym_addend(disp_str, syms)?;
        let mem = syms.resolve_rip_mem(sym, addend, got)?;
        return Some(TableOperand::Mem {
            mem,
            ptr_bytes: None,
            broadcast_lanes: None,
        });
    }
    let disp = if disp_str.is_empty() {
        0i32
    } else {
        i32::try_from(syms.eval_imm(disp_str)?).ok()?
    };
    let parse_att_gpr64 = |tok: &str| -> Option<Gpr> {
        let r = tok.strip_prefix('%')?;
        match parse_gpr_name(&r.to_ascii_lowercase())? {
            (g, GprSize::B64) => Some(g),
            _ => None,
        }
    };
    let base = if parts.first().is_some_and(|p| !p.is_empty()) {
        Some(parse_att_gpr64(parts[0])?)
    } else {
        None
    };
    let index = if parts.get(1).is_some_and(|p| !p.is_empty()) {
        let g = parse_att_gpr64(parts[1])?;
        let sc = if let Some(sc_s) = parts.get(2)
            && !sc_s.is_empty()
        {
            Scale::from_bytes(u8::try_from(syms.eval_imm(sc_s)?).ok()?)?
        } else {
            Scale::S1
        };
        Some((g, sc))
    } else {
        None
    };
    let mem = match (base, index) {
        (Some(b), None) => Mem::Base { base: b, disp, seg },
        (Some(b), Some((idx, scale))) => Mem::BaseIndex {
            base: b,
            index: idx,
            scale,
            disp,
            seg,
        },
        (None, Some((idx, scale))) => Mem::IndexDisp {
            index: idx,
            scale,
            disp,
            seg,
        },
        (None, None) => return None,
    };
    Some(TableOperand::Mem {
        mem,
        ptr_bytes: None,
        broadcast_lanes: None,
    })
}

fn parse_att_rip_sym_addend<'a>(
    raw: &'a str,
    syms: &dyn AsmSymLookup,
) -> Option<(&'a str, i64, bool)> {
    let mut s = raw.trim();
    let mut got = false;
    if let Some(b) = s
        .strip_suffix("@GOTPCREL")
        .or_else(|| s.strip_suffix("@gotpcrel"))
    {
        s = b.trim();
        got = true;
    }
    if let Some(pos) = s.rfind(['+', '-'])
        && pos > 0
    {
        let lhs = s[..pos].trim();
        let rhs = s[pos + 1..].trim();
        let sgn = if s.as_bytes()[pos] == b'-' { -1i64 } else { 1i64 };
        if let Some(val) = syms.eval_imm(rhs) {
            let addend = i64::try_from(val).ok()?.checked_mul(sgn)?;
            let sym = if let Some(b) = lhs
                .strip_suffix("@GOTPCREL")
                .or_else(|| lhs.strip_suffix("@gotpcrel"))
            {
                got = true;
                b.trim()
            } else {
                lhs
            };
            return Some((sym, addend, got));
        }
    }
    if s.is_empty() {
        None
    } else {
        Some((s, 0, got))
    }
}

fn parse_gpr_name(low: &str) -> Option<(Gpr, GprSize)> {
    match low {
        "rax" => Some((Gpr::Rax, GprSize::B64)),
        "rcx" => Some((Gpr::Rcx, GprSize::B64)),
        "rdx" => Some((Gpr::Rdx, GprSize::B64)),
        "rbx" => Some((Gpr::Rbx, GprSize::B64)),
        "rsp" => Some((Gpr::Rsp, GprSize::B64)),
        "rbp" => Some((Gpr::Rbp, GprSize::B64)),
        "rsi" => Some((Gpr::Rsi, GprSize::B64)),
        "rdi" => Some((Gpr::Rdi, GprSize::B64)),
        "r8" => Some((Gpr::R8, GprSize::B64)),
        "r9" => Some((Gpr::R9, GprSize::B64)),
        "r10" => Some((Gpr::R10, GprSize::B64)),
        "r11" => Some((Gpr::R11, GprSize::B64)),
        "r12" => Some((Gpr::R12, GprSize::B64)),
        "r13" => Some((Gpr::R13, GprSize::B64)),
        "r14" => Some((Gpr::R14, GprSize::B64)),
        "r15" => Some((Gpr::R15, GprSize::B64)),
        "eax" => Some((Gpr::Rax, GprSize::B32)),
        "ecx" => Some((Gpr::Rcx, GprSize::B32)),
        "edx" => Some((Gpr::Rdx, GprSize::B32)),
        "ebx" => Some((Gpr::Rbx, GprSize::B32)),
        "esp" => Some((Gpr::Rsp, GprSize::B32)),
        "ebp" => Some((Gpr::Rbp, GprSize::B32)),
        "esi" => Some((Gpr::Rsi, GprSize::B32)),
        "edi" => Some((Gpr::Rdi, GprSize::B32)),
        "r8d" => Some((Gpr::R8, GprSize::B32)),
        "r9d" => Some((Gpr::R9, GprSize::B32)),
        "r10d" => Some((Gpr::R10, GprSize::B32)),
        "r11d" => Some((Gpr::R11, GprSize::B32)),
        "r12d" => Some((Gpr::R12, GprSize::B32)),
        "r13d" => Some((Gpr::R13, GprSize::B32)),
        "r14d" => Some((Gpr::R14, GprSize::B32)),
        "r15d" => Some((Gpr::R15, GprSize::B32)),
        "ax" => Some((Gpr::Rax, GprSize::B16)),
        "cx" => Some((Gpr::Rcx, GprSize::B16)),
        "dx" => Some((Gpr::Rdx, GprSize::B16)),
        "bx" => Some((Gpr::Rbx, GprSize::B16)),
        "sp" => Some((Gpr::Rsp, GprSize::B16)),
        "bp" => Some((Gpr::Rbp, GprSize::B16)),
        "si" => Some((Gpr::Rsi, GprSize::B16)),
        "di" => Some((Gpr::Rdi, GprSize::B16)),
        "r8w" => Some((Gpr::R8, GprSize::B16)),
        "r9w" => Some((Gpr::R9, GprSize::B16)),
        "r10w" => Some((Gpr::R10, GprSize::B16)),
        "r11w" => Some((Gpr::R11, GprSize::B16)),
        "r12w" => Some((Gpr::R12, GprSize::B16)),
        "r13w" => Some((Gpr::R13, GprSize::B16)),
        "r14w" => Some((Gpr::R14, GprSize::B16)),
        "r15w" => Some((Gpr::R15, GprSize::B16)),
        "al" => Some((Gpr::Rax, GprSize::B8)),
        "cl" => Some((Gpr::Rcx, GprSize::B8)),
        "dl" => Some((Gpr::Rdx, GprSize::B8)),
        "bl" => Some((Gpr::Rbx, GprSize::B8)),
        "spl" => Some((Gpr::Rsp, GprSize::B8)),
        "bpl" => Some((Gpr::Rbp, GprSize::B8)),
        "sil" => Some((Gpr::Rsi, GprSize::B8)),
        "dil" => Some((Gpr::Rdi, GprSize::B8)),
        "r8b" => Some((Gpr::R8, GprSize::B8)),
        "r9b" => Some((Gpr::R9, GprSize::B8)),
        "r10b" => Some((Gpr::R10, GprSize::B8)),
        "r11b" => Some((Gpr::R11, GprSize::B8)),
        "r12b" => Some((Gpr::R12, GprSize::B8)),
        "r13b" => Some((Gpr::R13, GprSize::B8)),
        "r14b" => Some((Gpr::R14, GprSize::B8)),
        "r15b" => Some((Gpr::R15, GprSize::B8)),
        _ => None,
    }
}
