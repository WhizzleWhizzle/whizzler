//! Clean-room x86-64 machine-code encoder (`07-wz-x86_64.md` §1, §3.1–§3.2, §6 Gate G1).
//!
//! Zero `unsafe` code. Emits exact Intel SDM / AMD64 APM instruction encodings
//! covering Legacy/REX (including the uniform byte-register rule for `spl..dil`
//! and high-byte register validation for `ah..bh`), ModRM/SIB with canonical
//! `RBP`/`R13` SIB base/index swap, VEX2/VEX3 (AVX/AVX2/FMA/BMI1/BMI2), and
//! EVEX (AVX-512 with `zmm16..31`, opmasks `k0..k7`, `{z}`, `{1toN}`,
//! `{rn/rd/ru/rz-sae}`, and compressed `disp8*N` scaling).

use core::fmt;

use crate::enc::regs::{
    Cc, EvexMask, EvexRounding, Gpr, GprRm, GprSize, HighByteGpr, KReg, LabelId, Mem, Scale,
    Segment, SymRef, SymReloc, TupleType, VecReg, VecRm, VecWidth,
};

/// Errors produced during x86-64 encoding or assembly finalization.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EncodeError {
    /// `RSP` cannot be encoded as a SIB index register (`SIB.index == 0b100` means no index).
    InvalidSibIndexRsp,
    /// Legacy high-byte register (`ah..bh`) cannot be combined with any REX prefix.
    InvalidHighByteWithRex,
    /// Instruction operand width is invalid for the requested mnemonic.
    InvalidOperandSize { op: &'static str, size: GprSize },
    /// `LOCK` prefix is only legal on memory operands.
    LockRequiresMemory,
    /// Vector register index `>= 16` requires EVEX encoding.
    VecRegRequiresEvex { reg: VecReg },
    /// Vector register index `>= 32` is out of range.
    VecRegOutOfRange { reg: VecReg },
    /// 512-bit vector width requires EVEX encoding (illegal in VEX).
    WidthRequiresEvex { width: VecWidth },
    /// Instruction requires a specific vector width (e.g. 256-bit or 256/512-bit).
    InvalidVecWidth { op: &'static str, width: VecWidth },
    /// EVEX zeroing-masking `{z}` is illegal with `k0` (unmasked).
    EvexZeroingWithoutMask,
    /// EVEX zeroing-masking `{z}` is illegal on memory store instructions.
    EvexZeroingOnStore,
    /// EVEX cannot enable both memory broadcast `{1toN}` and reg-reg rounding `{sae}`.
    EvexBroadcastWithRounding,
    /// EVEX broadcast `{1toN}` requires a memory operand on a broadcast-capable instruction.
    InvalidEvexBroadcast,
    /// EVEX static rounding `{rn/rd/ru/rz-sae}` requires a 512-bit reg-reg FP instruction.
    InvalidEvexRounding,
    /// Label referenced by a branch, call, RIP-relative load, or jump table was never bound.
    UnboundLabel(LabelId),
    /// Label was bound more than once.
    DuplicateLabel(LabelId),
    /// Branch, RIP-relative, or jump-table displacement overflowed its field width.
    DisplacementOverflow { label: LabelId, disp: i64 },
    /// Relocation kind / trailing immediate width is unsupported on the target object format.
    UnsupportedRelocation {
        reloc: SymReloc,
        imm_bytes: u8,
        reason: &'static str,
    },
    /// Constant pool alignment must be a non-zero power of two.
    InvalidAlignment(u32),
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSibIndexRsp => f.write_str("RSP cannot be encoded as a SIB index register"),
            Self::InvalidHighByteWithRex => {
                f.write_str("high-byte register (ah..bh) cannot be combined with a REX prefix")
            }
            Self::InvalidOperandSize { op, size } => {
                write!(f, "invalid operand size {size:?} for instruction `{op}`")
            }
            Self::LockRequiresMemory => f.write_str("LOCK prefix requires a memory operand"),
            Self::VecRegRequiresEvex { reg } => {
                write!(f, "vector register zmm{} requires EVEX encoding", reg.enc())
            }
            Self::VecRegOutOfRange { reg } => {
                write!(f, "vector register index {} exceeds 31", reg.enc())
            }
            Self::WidthRequiresEvex { width } => {
                write!(f, "vector width {width:?} requires EVEX encoding")
            }
            Self::InvalidVecWidth { op, width } => {
                write!(f, "invalid vector width {width:?} for instruction `{op}`")
            }
            Self::EvexZeroingWithoutMask => {
                f.write_str("EVEX zeroing-masking {z} is illegal with k0")
            }
            Self::EvexZeroingOnStore => {
                f.write_str("EVEX zeroing-masking {z} is illegal on memory store instructions")
            }
            Self::EvexBroadcastWithRounding => {
                f.write_str("EVEX cannot combine memory broadcast with static rounding")
            }
            Self::InvalidEvexBroadcast => {
                f.write_str("EVEX embedded broadcast requires a broadcast-capable memory operand")
            }
            Self::InvalidEvexRounding => {
                f.write_str("EVEX static rounding requires a 512-bit reg-reg FP instruction")
            }
            Self::UnboundLabel(id) => write!(f, "label {} was never bound", id.0),
            Self::DuplicateLabel(id) => write!(f, "label {} was bound more than once", id.0),
            Self::DisplacementOverflow { label, disp } => {
                write!(f, "displacement {disp} to label {} overflowed", label.0)
            }
            Self::UnsupportedRelocation {
                reloc,
                imm_bytes,
                reason,
            } => {
                write!(
                    f,
                    "unsupported relocation {reloc:?} with {imm_bytes} trailing imm bytes: {reason}"
                )
            }
            Self::InvalidAlignment(a) => write!(f, "alignment {a} must be a non-zero power of two"),
        }
    }
}

impl std::error::Error for EncodeError {}

/// Standard x86-64 binary ALU operations (`0..=7` matching opcode/ModRM extension encoding).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum AluOp {
    Add = 0,
    Or = 1,
    Adc = 2,
    Sbb = 3,
    And = 4,
    Sub = 5,
    Xor = 6,
    Cmp = 7,
}

impl AluOp {
    #[inline]
    pub const fn ext(self) -> u8 {
        self as u8
    }
}

/// Standard x86-64 shift/rotate operations (`ModRM.reg` extension in `D0..D3` / `C0..C1`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum ShiftOp {
    Rol = 0,
    Ror = 1,
    Shl = 4,
    Shr = 5,
    Sar = 7,
}

impl ShiftOp {
    #[inline]
    pub const fn ext(self) -> u8 {
        self as u8
    }
}

/// EVEX prefix configuration for AVX-512 instructions.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct EvexConfig {
    pub width: VecWidth,
    pub mask: EvexMask,
    /// Enable embedded memory broadcast `{1toN}` (`EVEX.b = 1` on memory operand).
    pub broadcast: bool,
    /// Enable static rounding / SAE (`EVEX.b = 1`, `L'L = rounding` on 512-bit reg-reg FP).
    pub rounding: Option<EvexRounding>,
}

impl EvexConfig {
    #[inline]
    pub const fn new(width: VecWidth) -> Self {
        Self {
            width,
            mask: EvexMask::NONE,
            broadcast: false,
            rounding: None,
        }
    }

    #[inline]
    pub const fn with_mask(mut self, mask: EvexMask) -> Self {
        self.mask = mask;
        self
    }

    #[inline]
    pub const fn with_broadcast(mut self) -> Self {
        self.broadcast = true;
        self
    }

    #[inline]
    pub const fn with_rounding(mut self, rounding: EvexRounding) -> Self {
        self.rounding = Some(rounding);
        self
    }
}

/// Symbol relocation fixup recorded by [`Encoder`] for conversion into `wz_obj::Relocation`.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct RelocFixup {
    /// Byte offset of the 4-byte relocation field within the code buffer.
    pub offset: u32,
    pub sym: SymRef,
    pub reloc: SymReloc,
    pub addend: i64,
    /// Number of trailing immediate bytes following the 4-byte `disp32` field.
    pub imm_bytes: u8,
}

/// Patchable fixup recorded during machine-code emission.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum PendingFixup {
    /// Relaxable unconditional jump (`E9 rel32` initially; shrinks to `EB rel8` when in range).
    /// `offset` is the byte offset of the opcode byte (`E9`).
    LabelJmp { offset: u32, label: LabelId },
    /// Relaxable conditional jump (`0F 8x rel32` initially; shrinks to `7x rel8` when in range).
    /// `offset` is the byte offset of the `0F` byte.
    LabelJcc {
        offset: u32,
        cc: Cc,
        label: LabelId,
    },
    /// Fixed 8-bit PC-relative label displacement at `offset`.
    LabelRel8 { offset: u32, label: LabelId },
    /// Fixed 32-bit PC-relative label displacement at `offset` (e.g. `call rel32`).
    LabelRel32 { offset: u32, label: LabelId },
    /// RIP-relative 32-bit label displacement at `offset` with `imm_bytes` trailing immediate bytes.
    LabelRipRel32 {
        offset: u32,
        label: LabelId,
        addend: i32,
        imm_bytes: u8,
    },
    /// External / object symbol relocation.
    SymReloc(RelocFixup),
}

/// Internal canonicalized memory encoding descriptor computed prior to prefix emission.
struct EncodedMem {
    seg: Option<Segment>,
    x_bit: bool,
    b_bit: bool,
    mod_bits: u8,
    rm_low3: u8,
    sib: Option<u8>,
    disp: EncodedDisp,
}

enum EncodedDisp {
    None,
    Disp8(u8),
    Disp32(i32),
    RipLabel {
        label: LabelId,
        addend: i32,
        imm_bytes: u8,
    },
    RipSym {
        sym: SymRef,
        reloc: SymReloc,
        addend: i64,
        imm_bytes: u8,
    },
}

/// Internal specification for a legacy/REX GPR instruction.
#[derive(Copy, Clone)]
struct GprOp<'a> {
    hle_prefix: Option<u8>,
    lock: bool,
    mandatory_prefix: Option<u8>,
    size_prefix_66: bool,
    rex_w: bool,
    force_rex_reg: bool,
    byte_rm: bool,
    opcodes: &'a [u8],
}

impl<'a> GprOp<'a> {
    #[inline]
    const fn new(size_prefix_66: bool, rex_w: bool, opcodes: &'a [u8]) -> Self {
        Self {
            hle_prefix: None,
            lock: false,
            mandatory_prefix: None,
            size_prefix_66,
            rex_w,
            force_rex_reg: false,
            byte_rm: false,
            opcodes,
        }
    }
}

/// Internal specification for a VEX-encoded instruction.
#[derive(Copy, Clone)]
struct VexSpec {
    /// Opcode map: `1 = 0F`, `2 = 0F38`, `3 = 0F3A`.
    map: u8,
    /// Mandatory prefix: `0 = none`, `1 = 66`, `2 = F3`, `3 = F2`.
    pp: u8,
    /// Vector length bit (`false = 128/L0`, `true = 256/L1`).
    l: bool,
    /// `VEX.W` bit.
    w: bool,
    /// Opcode byte.
    opcode: u8,
}

/// Internal specification for width-parameterized VEX vector instructions.
#[derive(Copy, Clone)]
struct VexVecOp {
    map: u8,
    pp: u8,
    w: bool,
    opcode: u8,
}

/// Internal dynamic bitfields for emitting a 4-byte EVEX prefix.
#[derive(Copy, Clone)]
struct EvexPrefixBits {
    r_bit: bool,
    x_bit: bool,
    b_bit: bool,
    r_prime: bool,
    vvvv_low4: u8,
    v_prime: bool,
    mask: EvexMask,
    ll: u8,
    b_flag: bool,
}

/// Internal specification for an EVEX-encoded instruction.
#[derive(Copy, Clone)]
struct EvexSpec {
    /// Opcode map: `1 = 0F`, `2 = 0F38`, `3 = 0F3A`.
    mm: u8,
    /// Mandatory prefix: `0 = none`, `1 = 66`, `2 = F3`, `3 = F2`.
    pp: u8,
    /// `EVEX.W` bit.
    w: bool,
    /// Opcode byte.
    opcode: u8,
    /// Intel SDM Table 2-34 tuple type for `disp8*N` compression.
    tuple: TupleType,
    /// Whether embedded broadcast `{1toN}` is legal on memory operands.
    allow_broadcast: bool,
    /// Whether static rounding `{rn/rd/ru/rz-sae}` is legal on 512-bit reg-reg operands.
    allow_rounding: bool,
    /// Whether this instruction stores to memory (disallowing `{z}`).
    is_store: bool,
}

/// Canonical Intel SDM Vol. 2B Table 4-12 multi-byte NOP encodings (`1..=9` bytes).
const CANONICAL_NOPS: [&[u8]; 9] = [
    &[0x90],
    &[0x66, 0x90],
    &[0x0F, 0x1F, 0x00],
    &[0x0F, 0x1F, 0x40, 0x00],
    &[0x0F, 0x1F, 0x44, 0x00, 0x00],
    &[0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
    &[0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00],
    &[0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
    &[0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
];

/// Low-level clean-room x86-64 machine-code emitter.
#[derive(Clone, Debug, Default)]
pub struct Encoder {
    buf: Vec<u8>,
    fixups: Vec<PendingFixup>,
}

/// Alias matching the architecture specification name (`CodeEmitter`).
pub type CodeEmitter = Encoder;

impl Encoder {
    /// Creates an empty instruction encoder.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an encoder with preallocated byte capacity.
    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
            fixups: Vec::new(),
        }
    }

    /// Current byte offset in the emitted buffer.
    #[inline]
    pub fn offset(&self) -> u32 {
        self.buf.len() as u32
    }

    /// Current byte length of the emitted buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Returns `true` if no bytes have been emitted.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Borrows the raw emitted bytes.
    #[inline]
    pub fn bytes(&self) -> &[u8] {
        &self.buf
    }

    /// Borrows the recorded pending fixups.
    #[inline]
    pub fn fixups(&self) -> &[PendingFixup] {
        &self.fixups
    }

    /// Consumes the encoder, returning `(bytes, fixups)`.
    #[inline]
    pub fn into_parts(self) -> (Vec<u8>, Vec<PendingFixup>) {
        (self.buf, self.fixups)
    }

    /// Emits raw bytes directly (for tests or data emission).
    #[inline]
    pub fn emit_raw(&mut self, data: &[u8]) {
        self.buf.extend_from_slice(data);
    }

    #[inline]
    fn push_u8(&mut self, b: u8) {
        self.buf.push(b);
    }

    #[inline]
    fn push_u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn push_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn push_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn emit_seg(&mut self, seg: Option<Segment>) {
        if let Some(s) = seg {
            self.push_u8(s as u8);
        }
    }

    #[inline]
    fn emit_rex(&mut self, w: bool, r: bool, x: bool, b: bool, force: bool) {
        if w || r || x || b || force {
            let byte = 0x40
                | (u8::from(w) << 3)
                | (u8::from(r) << 2)
                | (u8::from(x) << 1)
                | u8::from(b);
            self.push_u8(byte);
        }
    }

    #[inline]
    fn emit_modrm_reg(&mut self, reg_low3: u8, rm_low3: u8) {
        self.push_u8(0xC0 | ((reg_low3 & 7) << 3) | (rm_low3 & 7));
    }

    /// Canonicalizes a memory operand per Intel SDM Vol. 2A Table 2-2/2-3 and
    /// `07-wz-x86_64.md` §1.1D & §3.2 (including canonical `RBP`/`R13` SIB swap
    /// and EVEX compressed `disp8*N` scaling).
    fn prepare_mem(
        mem: Mem,
        disp8_scale: Option<i32>,
        imm_bytes: u8,
    ) -> Result<EncodedMem, EncodeError> {
        match mem {
            Mem::Base { base, disp, seg } => {
                let b_bit = base.high_bit();
                let low = base.low3();
                let sib = if low == 4 { Some(0x24) } else { None };
                let (mod_bits, enc_disp) = encode_disp(disp, low == 5, disp8_scale);
                Ok(EncodedMem {
                    seg,
                    x_bit: false,
                    b_bit,
                    mod_bits,
                    rm_low3: low,
                    sib,
                    disp: enc_disp,
                })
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
                // Canonical RBP / R13 SIB base/index swap (`07-wz-x86_64.md` §3.2):
                // Strictly guarded against scale != S1, disp != 0, or index in {Rbp, R13, Rsp}.
                let (base, index) = if disp == 0
                    && scale == Scale::S1
                    && matches!(base, Gpr::Rbp | Gpr::R13)
                    && !matches!(index, Gpr::Rbp | Gpr::R13 | Gpr::Rsp)
                {
                    (index, base)
                } else {
                    (base, index)
                };
                let b_bit = base.high_bit();
                let x_bit = index.high_bit();
                let sib_byte = (scale.bits() << 6) | (index.low3() << 3) | base.low3();
                let (mod_bits, enc_disp) = encode_disp(disp, base.low3() == 5, disp8_scale);
                Ok(EncodedMem {
                    seg,
                    x_bit,
                    b_bit,
                    mod_bits,
                    rm_low3: 4,
                    sib: Some(sib_byte),
                    disp: enc_disp,
                })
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
                let x_bit = index.high_bit();
                let sib_byte = (scale.bits() << 6) | (index.low3() << 3) | 5;
                Ok(EncodedMem {
                    seg,
                    x_bit,
                    b_bit: false,
                    mod_bits: 0,
                    rm_low3: 4,
                    sib: Some(sib_byte),
                    disp: EncodedDisp::Disp32(disp),
                })
            }
            Mem::RipLabel { label, addend } => Ok(EncodedMem {
                seg: None,
                x_bit: false,
                b_bit: false,
                mod_bits: 0,
                rm_low3: 5,
                sib: None,
                disp: EncodedDisp::RipLabel {
                    label,
                    addend,
                    imm_bytes,
                },
            }),
            Mem::RipSym { sym, reloc, addend } => Ok(EncodedMem {
                seg: None,
                x_bit: false,
                b_bit: false,
                mod_bits: 0,
                rm_low3: 5,
                sib: None,
                disp: EncodedDisp::RipSym {
                    sym,
                    reloc,
                    addend,
                    imm_bytes,
                },
            }),
        }
    }

    fn emit_prepared_mem(&mut self, reg_low3: u8, m: EncodedMem) {
        self.push_u8((m.mod_bits << 6) | ((reg_low3 & 7) << 3) | (m.rm_low3 & 7));
        if let Some(sib) = m.sib {
            self.push_u8(sib);
        }
        match m.disp {
            EncodedDisp::None => {}
            EncodedDisp::Disp8(d) => self.push_u8(d),
            EncodedDisp::Disp32(d) => self.push_u32(d as u32),
            EncodedDisp::RipLabel {
                label,
                addend,
                imm_bytes,
            } => {
                let offset = self.offset();
                self.push_u32(0);
                self.fixups.push(PendingFixup::LabelRipRel32 {
                    offset,
                    label,
                    addend,
                    imm_bytes,
                });
            }
            EncodedDisp::RipSym {
                sym,
                reloc,
                addend,
                imm_bytes,
            } => {
                let offset = self.offset();
                self.push_u32(0);
                self.fixups.push(PendingFixup::SymReloc(RelocFixup {
                    offset,
                    sym,
                    reloc,
                    addend,
                    imm_bytes,
                }));
            }
        }
    }

    /// Emits a legacy/REX GPR instruction with an opcode slice and `GprRm` operand.
    fn emit_gpr_rm(
        &mut self,
        op: GprOp<'_>,
        reg_low3: u8,
        reg_high: bool,
        rm: GprRm,
        imm_bytes: u8,
    ) -> Result<(), EncodeError> {
        match rm {
            GprRm::Reg(r) => {
                if op.lock || op.hle_prefix.is_some() {
                    return Err(EncodeError::LockRequiresMemory);
                }
                if op.size_prefix_66 {
                    self.push_u8(0x66);
                }
                if let Some(p) = op.mandatory_prefix {
                    self.push_u8(p);
                }
                let force_rex = op.force_rex_reg || (op.byte_rm && r.needs_rex_for_byte());
                self.emit_rex(op.rex_w, reg_high, false, r.high_bit(), force_rex);
                self.emit_raw(op.opcodes);
                self.emit_modrm_reg(reg_low3, r.low3());
                Ok(())
            }
            GprRm::Mem(mem) => {
                let prepared = Self::prepare_mem(mem, None, imm_bytes)?;
                if let Some(hle) = op.hle_prefix {
                    self.push_u8(hle);
                }
                if op.lock {
                    self.push_u8(0xF0);
                }
                self.emit_seg(prepared.seg);
                if op.size_prefix_66 {
                    self.push_u8(0x66);
                }
                if let Some(p) = op.mandatory_prefix {
                    self.push_u8(p);
                }
                self.emit_rex(
                    op.rex_w,
                    reg_high,
                    prepared.x_bit,
                    prepared.b_bit,
                    op.force_rex_reg,
                );
                self.emit_raw(op.opcodes);
                self.emit_prepared_mem(reg_low3, prepared);
                Ok(())
            }
        }
    }

    /// Emits a legacy SSE/SSE2/SSSE3/SSE4 instruction (`VecReg` reg, `VecRm` rm).
    fn emit_sse_vec_rm(
        &mut self,
        prefix: Option<u8>,
        rex_w: bool,
        opcodes: &[u8],
        reg: VecReg,
        rm: VecRm,
        imm: Option<u8>,
    ) -> Result<(), EncodeError> {
        check_legacy_vec_reg(reg)?;
        let imm_bytes = u8::from(imm.is_some());
        match rm {
            VecRm::Reg(r) => {
                check_legacy_vec_reg(r)?;
                if let Some(p) = prefix {
                    self.push_u8(p);
                }
                self.emit_rex(rex_w, reg.bit3(), false, r.bit3(), false);
                self.emit_raw(opcodes);
                self.emit_modrm_reg(reg.low3(), r.low3());
            }
            VecRm::Mem(mem) => {
                let prepared = Self::prepare_mem(mem, None, imm_bytes)?;
                self.emit_seg(prepared.seg);
                if let Some(p) = prefix {
                    self.push_u8(p);
                }
                self.emit_rex(rex_w, reg.bit3(), prepared.x_bit, prepared.b_bit, false);
                self.emit_raw(opcodes);
                self.emit_prepared_mem(reg.low3(), prepared);
            }
        }
        if let Some(imm8) = imm {
            self.push_u8(imm8);
        }
        Ok(())
    }

    /// Emits a 2-byte VEX2 (`0xC5`) or 3-byte VEX3 (`0xC4`) prefix with automatic selection.
    fn emit_vex_prefix(
        &mut self,
        spec: VexSpec,
        r_bit: bool,
        x_bit: bool,
        b_bit: bool,
        vvvv: u8,
    ) {
        let vvvv_inv = (!vvvv) & 0x0F;
        if !x_bit && !b_bit && !spec.w && spec.map == 1 {
            // 2-byte VEX2 (`0xC5`): [~R | ~vvvv(4) | L | pp(2)]
            self.push_u8(0xC5);
            let p1 = (u8::from(!r_bit) << 7)
                | (vvvv_inv << 3)
                | (u8::from(spec.l) << 2)
                | (spec.pp & 0x03);
            self.push_u8(p1);
        } else {
            // 3-byte VEX3 (`0xC4`):
            // P0: [~R | ~X | ~B | mmmmm(5)]
            // P1: [W  | ~vvvv(4) | L | pp(2)]
            self.push_u8(0xC4);
            let p0 = (u8::from(!r_bit) << 7)
                | (u8::from(!x_bit) << 6)
                | (u8::from(!b_bit) << 5)
                | (spec.map & 0x1F);
            let p1 = (u8::from(spec.w) << 7)
                | (vvvv_inv << 3)
                | (u8::from(spec.l) << 2)
                | (spec.pp & 0x03);
            self.push_u8(p0);
            self.push_u8(p1);
        }
    }

    /// Emits a VEX instruction with `VecReg` reg, optional `VecReg` vvvv, and `VecRm` rm.
    fn emit_vex_vec_rm(
        &mut self,
        spec: VexSpec,
        reg: VecReg,
        vvvv: VecReg,
        rm: VecRm,
        imm: Option<u8>,
    ) -> Result<(), EncodeError> {
        check_legacy_vec_reg(reg)?;
        check_legacy_vec_reg(vvvv)?;
        let imm_bytes = u8::from(imm.is_some());
        match rm {
            VecRm::Reg(r) => {
                check_legacy_vec_reg(r)?;
                self.emit_vex_prefix(spec, reg.bit3(), false, r.bit3(), vvvv.enc());
                self.push_u8(spec.opcode);
                self.emit_modrm_reg(reg.low3(), r.low3());
            }
            VecRm::Mem(mem) => {
                let prepared = Self::prepare_mem(mem, None, imm_bytes)?;
                self.emit_seg(prepared.seg);
                self.emit_vex_prefix(spec, reg.bit3(), prepared.x_bit, prepared.b_bit, vvvv.enc());
                self.push_u8(spec.opcode);
                self.emit_prepared_mem(reg.low3(), prepared);
            }
        }
        if let Some(imm8) = imm {
            self.push_u8(imm8);
        }
        Ok(())
    }

    /// Emits a VEX instruction with GPR operands (BMI1 / BMI2).
    fn emit_vex_gpr_rm(
        &mut self,
        spec: VexSpec,
        reg_low3: u8,
        reg_high: bool,
        vvvv: u8,
        rm: GprRm,
    ) -> Result<(), EncodeError> {
        match rm {
            GprRm::Reg(r) => {
                self.emit_vex_prefix(spec, reg_high, false, r.high_bit(), vvvv);
                self.push_u8(spec.opcode);
                self.emit_modrm_reg(reg_low3, r.low3());
            }
            GprRm::Mem(mem) => {
                let prepared = Self::prepare_mem(mem, None, 0)?;
                self.emit_seg(prepared.seg);
                self.emit_vex_prefix(spec, reg_high, prepared.x_bit, prepared.b_bit, vvvv);
                self.push_u8(spec.opcode);
                self.emit_prepared_mem(reg_low3, prepared);
            }
        }
        Ok(())
    }

    /// Emits an EVEX (`0x62`) AVX-512 instruction with full `zmm0..31`, masking,
    /// embedded broadcast, static rounding, and compressed `disp8*N` scaling.
    fn emit_evex_vec_rm(
        &mut self,
        spec: EvexSpec,
        cfg: EvexConfig,
        reg: VecReg,
        vvvv: VecReg,
        rm: VecRm,
        imm: Option<u8>,
    ) -> Result<(), EncodeError> {
        check_evex_vec_reg(reg)?;
        check_evex_vec_reg(vvvv)?;

        if cfg.mask.zeroing && cfg.mask.k == KReg::K0 {
            return Err(EncodeError::EvexZeroingWithoutMask);
        }
        if cfg.mask.zeroing && spec.is_store {
            return Err(EncodeError::EvexZeroingOnStore);
        }
        if cfg.broadcast && cfg.rounding.is_some() {
            return Err(EncodeError::EvexBroadcastWithRounding);
        }

        let (evex_b, evex_ll) = if let Some(rounding) = cfg.rounding {
            if !spec.allow_rounding || cfg.width != VecWidth::V512 || matches!(rm, VecRm::Mem(_)) {
                return Err(EncodeError::InvalidEvexRounding);
            }
            (true, rounding as u8)
        } else if cfg.broadcast {
            if !spec.allow_broadcast || !matches!(rm, VecRm::Mem(_)) {
                return Err(EncodeError::InvalidEvexBroadcast);
            }
            (true, cfg.width.evex_ll())
        } else {
            (false, cfg.width.evex_ll())
        };

        let r_bit = reg.bit3();
        let r_prime = reg.bit4();
        let vvvv_low4 = vvvv.enc() & 0x0F;
        let v_prime = vvvv.bit4();
        let imm_bytes = u8::from(imm.is_some());

        match rm {
            VecRm::Reg(r) => {
                check_evex_vec_reg(r)?;
                // In EVEX reg-reg form, ~X encodes bit 4 of ModRM.rm and ~B encodes bit 3!
                self.emit_evex_prefix(
                    spec,
                    EvexPrefixBits {
                        r_bit,
                        x_bit: r.bit4(),
                        b_bit: r.bit3(),
                        r_prime,
                        vvvv_low4,
                        v_prime,
                        mask: cfg.mask,
                        ll: evex_ll,
                        b_flag: evex_b,
                    },
                );
                self.push_u8(spec.opcode);
                self.emit_modrm_reg(reg.low3(), r.low3());
            }
            VecRm::Mem(mem) => {
                let scale = spec.tuple.disp8_scale(cfg.width, cfg.broadcast);
                let prepared = Self::prepare_mem(mem, Some(scale), imm_bytes)?;
                self.emit_seg(prepared.seg);
                self.emit_evex_prefix(
                    spec,
                    EvexPrefixBits {
                        r_bit,
                        x_bit: prepared.x_bit,
                        b_bit: prepared.b_bit,
                        r_prime,
                        vvvv_low4,
                        v_prime,
                        mask: cfg.mask,
                        ll: evex_ll,
                        b_flag: evex_b,
                    },
                );
                self.push_u8(spec.opcode);
                self.emit_prepared_mem(reg.low3(), prepared);
            }
        }
        if let Some(imm8) = imm {
            self.push_u8(imm8);
        }
        Ok(())
    }

    fn emit_evex_prefix(&mut self, spec: EvexSpec, bits: EvexPrefixBits) {
        self.push_u8(0x62);
        // P0: [~R | ~X | ~B | ~R' | 0 | 0 | mm(2)]
        let p0 = (u8::from(!bits.r_bit) << 7)
            | (u8::from(!bits.x_bit) << 6)
            | (u8::from(!bits.b_bit) << 5)
            | (u8::from(!bits.r_prime) << 4)
            | (spec.mm & 0x03);
        // P1: [W | ~vvvv(4) | 1 | pp(2)]
        let p1 = (u8::from(spec.w) << 7)
            | (((!bits.vvvv_low4) & 0x0F) << 3)
            | 0x04
            | (spec.pp & 0x03);
        // P2: [z | L'L(2) | b | ~V' | aaa(3)]
        let p2 = (u8::from(bits.mask.zeroing) << 7)
            | ((bits.ll & 0x03) << 5)
            | (u8::from(bits.b_flag) << 4)
            | (u8::from(!bits.v_prime) << 3)
            | (bits.mask.k.enc() & 0x07);
        self.push_u8(p0);
        self.push_u8(p1);
        self.push_u8(p2);
    }

    // =========================================================================
    // Scalar GPR Instructions
    // =========================================================================

    /// `mov dst, src` (register to register).
    pub fn mov_rr(&mut self, size: GprSize, dst: Gpr, src: Gpr) -> Result<(), EncodeError> {
        let (p66, rex_w, op, is_byte) = match size {
            GprSize::B8 => (false, false, 0x88, true),
            GprSize::B16 => (true, false, 0x89, false),
            GprSize::B32 => (false, false, 0x89, false),
            GprSize::B64 => (false, true, 0x89, false),
        };
        let force_rex = is_byte && (src.needs_rex_for_byte() || dst.needs_rex_for_byte());
        self.emit_gpr_rm(
            GprOp {
                force_rex_reg: force_rex,
                byte_rm: is_byte,
                ..GprOp::new(p66, rex_w, &[op])
            },
            src.low3(),
            src.high_bit(),
            GprRm::Reg(dst),
            0,
        )
    }

    /// `mov ah..bh, ah..bh` — legacy high-byte register move with ZERO REX prefix.
    pub fn mov_high_rr(&mut self, dst: HighByteGpr, src: HighByteGpr) {
        self.push_u8(0x88);
        self.emit_modrm_reg(src.enc(), dst.enc());
    }

    /// `mov ah..bh, al/cl/dl/bl` — rejects any REX-requiring source (`spl..dil`, `r8b..r15b`).
    pub fn mov_high_from_low(&mut self, dst: HighByteGpr, src: Gpr) -> Result<(), EncodeError> {
        if src.high_bit() || src.needs_rex_for_byte() {
            return Err(EncodeError::InvalidHighByteWithRex);
        }
        self.push_u8(0x88);
        self.emit_modrm_reg(src.low3(), dst.enc());
        Ok(())
    }

    /// `mov al/cl/dl/bl, ah..bh` — rejects any REX-requiring destination (`spl..dil`, `r8b..r15b`).
    pub fn mov_low_from_high(&mut self, dst: Gpr, src: HighByteGpr) -> Result<(), EncodeError> {
        if dst.high_bit() || dst.needs_rex_for_byte() {
            return Err(EncodeError::InvalidHighByteWithRex);
        }
        self.push_u8(0x88);
        self.emit_modrm_reg(src.enc(), dst.low3());
        Ok(())
    }

    /// `mov dst, [mem]` (memory load into GPR).
    pub fn mov_rm(&mut self, size: GprSize, dst: Gpr, mem: Mem) -> Result<(), EncodeError> {
        let (p66, rex_w, op, is_byte) = match size {
            GprSize::B8 => (false, false, 0x8A, true),
            GprSize::B16 => (true, false, 0x8B, false),
            GprSize::B32 => (false, false, 0x8B, false),
            GprSize::B64 => (false, true, 0x8B, false),
        };
        let force_rex = is_byte && dst.needs_rex_for_byte();
        self.emit_gpr_rm(
            GprOp {
                force_rex_reg: force_rex,
                byte_rm: is_byte,
                ..GprOp::new(p66, rex_w, &[op])
            },
            dst.low3(),
            dst.high_bit(),
            GprRm::Mem(mem),
            0,
        )
    }

    /// `mov [mem], src` (GPR store to memory).
    pub fn mov_mr(&mut self, size: GprSize, mem: Mem, src: Gpr) -> Result<(), EncodeError> {
        let (p66, rex_w, op, is_byte) = match size {
            GprSize::B8 => (false, false, 0x88, true),
            GprSize::B16 => (true, false, 0x89, false),
            GprSize::B32 => (false, false, 0x89, false),
            GprSize::B64 => (false, true, 0x89, false),
        };
        let force_rex = is_byte && src.needs_rex_for_byte();
        self.emit_gpr_rm(
            GprOp {
                force_rex_reg: force_rex,
                byte_rm: is_byte,
                ..GprOp::new(p66, rex_w, &[op])
            },
            src.low3(),
            src.high_bit(),
            GprRm::Mem(mem),
            0,
        )
    }

    /// `mov dst, imm` (8/16/32-bit immediate, or sign-extended 32-bit immediate to 64-bit GPR).
    pub fn mov_ri32(&mut self, size: GprSize, dst: Gpr, imm: i32) {
        match size {
            GprSize::B8 => {
                self.emit_rex(false, false, false, dst.high_bit(), dst.needs_rex_for_byte());
                self.push_u8(0xB0 + dst.low3());
                self.push_u8(imm as u8);
            }
            GprSize::B16 => {
                self.push_u8(0x66);
                self.emit_rex(false, false, false, dst.high_bit(), false);
                self.push_u8(0xB8 + dst.low3());
                self.push_u16(imm as u16);
            }
            GprSize::B32 => {
                self.emit_rex(false, false, false, dst.high_bit(), false);
                self.push_u8(0xB8 + dst.low3());
                self.push_u32(imm as u32);
            }
            GprSize::B64 => {
                self.emit_rex(true, false, false, dst.high_bit(), false);
                self.push_u8(0xC7);
                self.emit_modrm_reg(0, dst.low3());
                self.push_u32(imm as u32);
            }
        }
    }

    /// `movabs dst, imm64` (`REX.W B8+rd io`).
    pub fn mov_ri64(&mut self, dst: Gpr, imm: u64) {
        self.emit_rex(true, false, false, dst.high_bit(), false);
        self.push_u8(0xB8 + dst.low3());
        self.push_u64(imm);
    }

    /// `mov [mem], imm` (records exact `imm_bytes` for RIP-relative fixups!).
    pub fn mov_mi(&mut self, size: GprSize, mem: Mem, imm: i32) -> Result<(), EncodeError> {
        let (p66, rex_w, op, imm_bytes) = match size {
            GprSize::B8 => (false, false, 0xC6, 1u8),
            GprSize::B16 => (true, false, 0xC7, 2u8),
            GprSize::B32 => (false, false, 0xC7, 4u8),
            GprSize::B64 => (false, true, 0xC7, 4u8),
        };
        self.emit_gpr_rm(GprOp::new(p66, rex_w, &[op]), 0, false, GprRm::Mem(mem), imm_bytes)?;
        match imm_bytes {
            1 => self.push_u8(imm as u8),
            2 => self.push_u16(imm as u16),
            4 => self.push_u32(imm as u32),
            _ => unreachable!(),
        }
        Ok(())
    }

    /// `movzx dst, src` (zero-extend `B8` or `B16` into `B16`/`B32`/`B64`).
    pub fn movzx(
        &mut self,
        dst_size: GprSize,
        dst: Gpr,
        src_size: GprSize,
        src: GprRm,
    ) -> Result<(), EncodeError> {
        let (op2, is_byte) = match src_size {
            GprSize::B8 => (0xB6, true),
            GprSize::B16 => (0xB7, false),
            _ => {
                return Err(EncodeError::InvalidOperandSize {
                    op: "movzx",
                    size: src_size,
                });
            }
        };
        if dst_size <= src_size {
            return Err(EncodeError::InvalidOperandSize {
                op: "movzx",
                size: dst_size,
            });
        }
        let p66 = dst_size == GprSize::B16;
        let rex_w = dst_size == GprSize::B64;
        self.emit_gpr_rm(
            GprOp {
                byte_rm: is_byte,
                ..GprOp::new(p66, rex_w, &[0x0F, op2])
            },
            dst.low3(),
            dst.high_bit(),
            src,
            0,
        )
    }

    /// `movsx dst, src` (sign-extend `B8`/`B16`/`B32` into wider `B16`/`B32`/`B64`).
    pub fn movsx(
        &mut self,
        dst_size: GprSize,
        dst: Gpr,
        src_size: GprSize,
        src: GprRm,
    ) -> Result<(), EncodeError> {
        if dst_size <= src_size {
            return Err(EncodeError::InvalidOperandSize {
                op: "movsx",
                size: dst_size,
            });
        }
        if src_size == GprSize::B32 && dst_size == GprSize::B64 {
            return self.movsxd(dst, src);
        }
        let (op2, is_byte) = match src_size {
            GprSize::B8 => (0xBE, true),
            GprSize::B16 => (0xBF, false),
            _ => {
                return Err(EncodeError::InvalidOperandSize {
                    op: "movsx",
                    size: src_size,
                });
            }
        };
        let p66 = dst_size == GprSize::B16;
        let rex_w = dst_size == GprSize::B64;
        self.emit_gpr_rm(
            GprOp {
                byte_rm: is_byte,
                ..GprOp::new(p66, rex_w, &[0x0F, op2])
            },
            dst.low3(),
            dst.high_bit(),
            src,
            0,
        )
    }

    /// `movsxd dst64, src32` (`REX.W 63 /r`).
    pub fn movsxd(&mut self, dst: Gpr, src: GprRm) -> Result<(), EncodeError> {
        self.emit_gpr_rm(
            GprOp::new(false, true, &[0x63]),
            dst.low3(),
            dst.high_bit(),
            src,
            0,
        )
    }

    /// `lea dst, [mem]`.
    pub fn lea(&mut self, size: GprSize, dst: Gpr, mem: Mem) -> Result<(), EncodeError> {
        let (p66, rex_w) = match size {
            GprSize::B16 => (true, false),
            GprSize::B32 => (false, false),
            GprSize::B64 => (false, true),
            GprSize::B8 => {
                return Err(EncodeError::InvalidOperandSize { op: "lea", size });
            }
        };
        self.emit_gpr_rm(
            GprOp::new(p66, rex_w, &[0x8D]),
            dst.low3(),
            dst.high_bit(),
            GprRm::Mem(mem),
            0,
        )
    }

    /// `push r64` (`[REX.B] 50+rd`).
    pub fn push(&mut self, reg: Gpr) {
        self.emit_rex(false, false, false, reg.high_bit(), false);
        self.push_u8(0x50 + reg.low3());
    }

    /// `push imm8` / `push imm32`.
    pub fn push_imm32(&mut self, imm: i32) {
        if (-128..=127).contains(&imm) {
            self.push_u8(0x6A);
            self.push_u8(imm as i8 as u8);
        } else {
            self.push_u8(0x68);
            self.push_u32(imm as u32);
        }
    }

    /// `pop r64` (`[REX.B] 58+rd`).
    pub fn pop(&mut self, reg: Gpr) {
        self.emit_rex(false, false, false, reg.high_bit(), false);
        self.push_u8(0x58 + reg.low3());
    }

    /// `xchg a, b` (register-register).
    pub fn xchg(&mut self, size: GprSize, a: Gpr, b: Gpr) -> Result<(), EncodeError> {
        self.xchg_rm(size, a, GprRm::Reg(b))
    }

    /// `xchg reg, r/m`.
    pub fn xchg_rm(&mut self, size: GprSize, reg: Gpr, rm: GprRm) -> Result<(), EncodeError> {
        self.xchg_rm_prefixed(size, reg, rm, false, None)
    }

    /// `[xacquire|xrelease] [lock] xchg reg, r/m`.
    pub fn xchg_rm_prefixed(
        &mut self,
        size: GprSize,
        reg: Gpr,
        rm: GprRm,
        lock: bool,
        hle_prefix: Option<u8>,
    ) -> Result<(), EncodeError> {
        let (p66, rex_w, op, is_byte) = match size {
            GprSize::B8 => (false, false, 0x86, true),
            GprSize::B16 => (true, false, 0x87, false),
            GprSize::B32 => (false, false, 0x87, false),
            GprSize::B64 => (false, true, 0x87, false),
        };
        let force_rex = is_byte && reg.needs_rex_for_byte();
        self.emit_gpr_rm(
            GprOp {
                hle_prefix,
                lock,
                force_rex_reg: force_rex,
                byte_rm: is_byte,
                ..GprOp::new(p66, rex_w, &[op])
            },
            reg.low3(),
            reg.high_bit(),
            rm,
            0,
        )
    }

    /// `[lock] cmpxchg dst, src` (`0F B0 /r` or `0F B1 /r`).
    pub fn cmpxchg(
        &mut self,
        size: GprSize,
        dst: GprRm,
        src: Gpr,
        lock: bool,
    ) -> Result<(), EncodeError> {
        self.cmpxchg_prefixed(size, dst, src, lock, None)
    }

    /// `[xacquire|xrelease] [lock] cmpxchg dst, src` (`0F B0 /r` or `0F B1 /r`).
    pub fn cmpxchg_prefixed(
        &mut self,
        size: GprSize,
        dst: GprRm,
        src: Gpr,
        lock: bool,
        hle_prefix: Option<u8>,
    ) -> Result<(), EncodeError> {
        let (p66, rex_w, op2, is_byte) = match size {
            GprSize::B8 => (false, false, 0xB0, true),
            GprSize::B16 => (true, false, 0xB1, false),
            GprSize::B32 => (false, false, 0xB1, false),
            GprSize::B64 => (false, true, 0xB1, false),
        };
        let force_rex = is_byte && src.needs_rex_for_byte();
        self.emit_gpr_rm(
            GprOp {
                hle_prefix,
                lock,
                force_rex_reg: force_rex,
                byte_rm: is_byte,
                ..GprOp::new(p66, rex_w, &[0x0F, op2])
            },
            src.low3(),
            src.high_bit(),
            dst,
            0,
        )
    }

    /// `[lock] cmpxchg16b [mem]` (`[F0] REX.W 0F C7 /1`).
    pub fn cmpxchg16b(&mut self, mem: Mem, lock: bool) -> Result<(), EncodeError> {
        self.emit_gpr_rm(
            GprOp {
                lock,
                ..GprOp::new(false, true, &[0x0F, 0xC7])
            },
            1,
            false,
            GprRm::Mem(mem),
            0,
        )
    }

    /// `[xacquire|xrelease] [lock] xadd dst, src` (`0F C0 /r` or `0F C1 /r`).
    pub fn xadd_prefixed(
        &mut self,
        size: GprSize,
        dst: GprRm,
        src: Gpr,
        lock: bool,
        hle_prefix: Option<u8>,
    ) -> Result<(), EncodeError> {
        let (p66, rex_w, op2, is_byte) = match size {
            GprSize::B8 => (false, false, 0xC0, true),
            GprSize::B16 => (true, false, 0xC1, false),
            GprSize::B32 => (false, false, 0xC1, false),
            GprSize::B64 => (false, true, 0xC1, false),
        };
        let force_rex = is_byte && src.needs_rex_for_byte();
        self.emit_gpr_rm(
            GprOp {
                hle_prefix,
                lock,
                force_rex_reg: force_rex,
                byte_rm: is_byte,
                ..GprOp::new(p66, rex_w, &[0x0F, op2])
            },
            src.low3(),
            src.high_bit(),
            dst,
            0,
        )
    }

    /// `lock xadd [mem], src` (`F0 0F C0 /r` or `F0 0F C1 /r`).
    pub fn lock_xadd(&mut self, size: GprSize, mem: Mem, src: Gpr) -> Result<(), EncodeError> {
        self.xadd_prefixed(size, GprRm::Mem(mem), src, true, None)
    }

    /// `mfence` (`0F AE F0`).
    pub fn mfence(&mut self) {
        self.emit_raw(&[0x0F, 0xAE, 0xF0]);
    }

    /// Binary ALU reg-reg (`add`, `or`, `adc`, `sbb`, `and`, `sub`, `xor`, `cmp`).
    pub fn alu_rr(
        &mut self,
        op: AluOp,
        size: GprSize,
        dst: Gpr,
        src: Gpr,
    ) -> Result<(), EncodeError> {
        let (p66, rex_w, opcode, is_byte) = match size {
            GprSize::B8 => (false, false, op.ext() << 3, true),
            GprSize::B16 => (true, false, (op.ext() << 3) | 1, false),
            GprSize::B32 => (false, false, (op.ext() << 3) | 1, false),
            GprSize::B64 => (false, true, (op.ext() << 3) | 1, false),
        };
        let force_rex = is_byte && (src.needs_rex_for_byte() || dst.needs_rex_for_byte());
        self.emit_gpr_rm(
            GprOp {
                force_rex_reg: force_rex,
                byte_rm: is_byte,
                ..GprOp::new(p66, rex_w, &[opcode])
            },
            src.low3(),
            src.high_bit(),
            GprRm::Reg(dst),
            0,
        )
    }

    /// Binary ALU reg, `[mem]`.
    pub fn alu_rm(
        &mut self,
        op: AluOp,
        size: GprSize,
        dst: Gpr,
        mem: Mem,
    ) -> Result<(), EncodeError> {
        let (p66, rex_w, opcode, is_byte) = match size {
            GprSize::B8 => (false, false, (op.ext() << 3) | 2, true),
            GprSize::B16 => (true, false, (op.ext() << 3) | 3, false),
            GprSize::B32 => (false, false, (op.ext() << 3) | 3, false),
            GprSize::B64 => (false, true, (op.ext() << 3) | 3, false),
        };
        let force_rex = is_byte && dst.needs_rex_for_byte();
        self.emit_gpr_rm(
            GprOp {
                force_rex_reg: force_rex,
                byte_rm: is_byte,
                ..GprOp::new(p66, rex_w, &[opcode])
            },
            dst.low3(),
            dst.high_bit(),
            GprRm::Mem(mem),
            0,
        )
    }

    /// Binary ALU `[mem]`, reg.
    pub fn alu_mr(
        &mut self,
        op: AluOp,
        size: GprSize,
        mem: Mem,
        src: Gpr,
    ) -> Result<(), EncodeError> {
        self.alu_mr_prefixed(op, size, mem, src, false, None)
    }

    /// `[xacquire|xrelease] [lock] <alu> [mem], reg`.
    pub fn alu_mr_prefixed(
        &mut self,
        op: AluOp,
        size: GprSize,
        mem: Mem,
        src: Gpr,
        lock: bool,
        hle_prefix: Option<u8>,
    ) -> Result<(), EncodeError> {
        let (p66, rex_w, opcode, is_byte) = match size {
            GprSize::B8 => (false, false, op.ext() << 3, true),
            GprSize::B16 => (true, false, (op.ext() << 3) | 1, false),
            GprSize::B32 => (false, false, (op.ext() << 3) | 1, false),
            GprSize::B64 => (false, true, (op.ext() << 3) | 1, false),
        };
        let force_rex = is_byte && src.needs_rex_for_byte();
        self.emit_gpr_rm(
            GprOp {
                hle_prefix,
                lock,
                force_rex_reg: force_rex,
                byte_rm: is_byte,
                ..GprOp::new(p66, rex_w, &[opcode])
            },
            src.low3(),
            src.high_bit(),
            GprRm::Mem(mem),
            0,
        )
    }

    /// Binary ALU `r/m, imm` (automatically selects `83 /op ib` when `imm` fits `i8`).
    pub fn alu_ri(
        &mut self,
        op: AluOp,
        size: GprSize,
        dst: GprRm,
        imm: i32,
    ) -> Result<(), EncodeError> {
        self.alu_ri_prefixed(op, size, dst, imm, false, None)
    }

    /// `[xacquire|xrelease] [lock] <alu> r/m, imm`.
    pub fn alu_ri_prefixed(
        &mut self,
        op: AluOp,
        size: GprSize,
        dst: GprRm,
        imm: i32,
        lock: bool,
        hle_prefix: Option<u8>,
    ) -> Result<(), EncodeError> {
        match size {
            GprSize::B8 => {
                self.emit_gpr_rm(
                    GprOp {
                        hle_prefix,
                        lock,
                        byte_rm: true,
                        ..GprOp::new(false, false, &[0x80])
                    },
                    op.ext(),
                    false,
                    dst,
                    1,
                )?;
                self.push_u8(imm as u8);
            }
            GprSize::B16 | GprSize::B32 | GprSize::B64 => {
                let p66 = size == GprSize::B16;
                let rex_w = size == GprSize::B64;
                if (-128..=127).contains(&imm) {
                    self.emit_gpr_rm(
                        GprOp {
                            hle_prefix,
                            lock,
                            ..GprOp::new(p66, rex_w, &[0x83])
                        },
                        op.ext(),
                        false,
                        dst,
                        1,
                    )?;
                    self.push_u8(imm as i8 as u8);
                } else {
                    let imm_bytes = if size == GprSize::B16 { 2u8 } else { 4u8 };
                    self.emit_gpr_rm(
                        GprOp {
                            hle_prefix,
                            lock,
                            ..GprOp::new(p66, rex_w, &[0x81])
                        },
                        op.ext(),
                        false,
                        dst,
                        imm_bytes,
                    )?;
                    if size == GprSize::B16 {
                        self.push_u16(imm as u16);
                    } else {
                        self.push_u32(imm as u32);
                    }
                }
            }
        }
        Ok(())
    }

    /// `test a, b` (register-register).
    pub fn test_rr(&mut self, size: GprSize, a: Gpr, b: Gpr) -> Result<(), EncodeError> {
        self.test_rm(size, GprRm::Reg(a), b)
    }

    /// `test dst, src` (`84 /r` or `85 /r`).
    pub fn test_rm(&mut self, size: GprSize, dst: GprRm, src: Gpr) -> Result<(), EncodeError> {
        let (p66, rex_w, op, is_byte) = match size {
            GprSize::B8 => (false, false, 0x84, true),
            GprSize::B16 => (true, false, 0x85, false),
            GprSize::B32 => (false, false, 0x85, false),
            GprSize::B64 => (false, true, 0x85, false),
        };
        let force_rex = is_byte && src.needs_rex_for_byte();
        self.emit_gpr_rm(
            GprOp {
                force_rex_reg: force_rex,
                byte_rm: is_byte,
                ..GprOp::new(p66, rex_w, &[op])
            },
            src.low3(),
            src.high_bit(),
            dst,
            0,
        )
    }

    /// `test r/m, imm` (`F6 /0 ib` or `F7 /0 iw/id`).
    pub fn test_ri(&mut self, size: GprSize, dst: GprRm, imm: i32) -> Result<(), EncodeError> {
        let (p66, rex_w, op, is_byte, imm_bytes) = match size {
            GprSize::B8 => (false, false, 0xF6, true, 1u8),
            GprSize::B16 => (true, false, 0xF7, false, 2u8),
            GprSize::B32 => (false, false, 0xF7, false, 4u8),
            GprSize::B64 => (false, true, 0xF7, false, 4u8),
        };
        self.emit_gpr_rm(
            GprOp {
                byte_rm: is_byte,
                ..GprOp::new(p66, rex_w, &[op])
            },
            0,
            false,
            dst,
            imm_bytes,
        )?;
        match imm_bytes {
            1 => self.push_u8(imm as u8),
            2 => self.push_u16(imm as u16),
            4 => self.push_u32(imm as u32),
            _ => unreachable!(),
        }
        Ok(())
    }

    /// Two-operand `imul dst, src` (`0F AF /r`).
    pub fn imul_rr(&mut self, size: GprSize, dst: Gpr, src: GprRm) -> Result<(), EncodeError> {
        let (p66, rex_w) = non_byte_prefixes("imul", size)?;
        self.emit_gpr_rm(
            GprOp::new(p66, rex_w, &[0x0F, 0xAF]),
            dst.low3(),
            dst.high_bit(),
            src,
            0,
        )
    }

    /// Three-operand `imul dst, src, imm` (`6B /r ib` or `69 /r iw/id`).
    pub fn imul_rri(
        &mut self,
        size: GprSize,
        dst: Gpr,
        src: GprRm,
        imm: i32,
    ) -> Result<(), EncodeError> {
        let (p66, rex_w) = non_byte_prefixes("imul", size)?;
        if (-128..=127).contains(&imm) {
            self.emit_gpr_rm(
                GprOp::new(p66, rex_w, &[0x6B]),
                dst.low3(),
                dst.high_bit(),
                src,
                1,
            )?;
            self.push_u8(imm as i8 as u8);
        } else {
            let imm_bytes = if size == GprSize::B16 { 2u8 } else { 4u8 };
            self.emit_gpr_rm(
                GprOp::new(p66, rex_w, &[0x69]),
                dst.low3(),
                dst.high_bit(),
                src,
                imm_bytes,
            )?;
            if size == GprSize::B16 {
                self.push_u16(imm as u16);
            } else {
                self.push_u32(imm as u32);
            }
        }
        Ok(())
    }

    fn emit_unary_f6_f7(
        &mut self,
        size: GprSize,
        ext: u8,
        operand: GprRm,
        lock: bool,
        hle_prefix: Option<u8>,
    ) -> Result<(), EncodeError> {
        let (p66, rex_w, op, is_byte) = match size {
            GprSize::B8 => (false, false, 0xF6, true),
            GprSize::B16 => (true, false, 0xF7, false),
            GprSize::B32 => (false, false, 0xF7, false),
            GprSize::B64 => (false, true, 0xF7, false),
        };
        self.emit_gpr_rm(
            GprOp {
                hle_prefix,
                lock,
                byte_rm: is_byte,
                ..GprOp::new(p66, rex_w, &[op])
            },
            ext,
            false,
            operand,
            0,
        )
    }

    /// One-operand signed `imul r/m` (`RDX:RAX = RAX * r/m`).
    pub fn imul_r(&mut self, size: GprSize, src: GprRm) -> Result<(), EncodeError> {
        self.emit_unary_f6_f7(size, 5, src, false, None)
    }

    /// One-operand unsigned `mul r/m` (`RDX:RAX = RAX * r/m`).
    pub fn mul_r(&mut self, size: GprSize, src: GprRm) -> Result<(), EncodeError> {
        self.emit_unary_f6_f7(size, 4, src, false, None)
    }

    /// Signed `idiv r/m`.
    pub fn idiv_r(&mut self, size: GprSize, src: GprRm) -> Result<(), EncodeError> {
        self.emit_unary_f6_f7(size, 7, src, false, None)
    }

    /// Unsigned `div r/m`.
    pub fn div_r(&mut self, size: GprSize, src: GprRm) -> Result<(), EncodeError> {
        self.emit_unary_f6_f7(size, 6, src, false, None)
    }

    /// Two's complement `neg r/m`.
    pub fn neg(&mut self, size: GprSize, dst: GprRm) -> Result<(), EncodeError> {
        self.emit_unary_f6_f7(size, 3, dst, false, None)
    }

    /// `[xacquire|xrelease] [lock] neg r/m`.
    pub fn neg_prefixed(
        &mut self,
        size: GprSize,
        dst: GprRm,
        lock: bool,
        hle_prefix: Option<u8>,
    ) -> Result<(), EncodeError> {
        self.emit_unary_f6_f7(size, 3, dst, lock, hle_prefix)
    }

    /// Bitwise `not r/m`.
    pub fn not(&mut self, size: GprSize, dst: GprRm) -> Result<(), EncodeError> {
        self.emit_unary_f6_f7(size, 2, dst, false, None)
    }

    /// `[xacquire|xrelease] [lock] not r/m`.
    pub fn not_prefixed(
        &mut self,
        size: GprSize,
        dst: GprRm,
        lock: bool,
        hle_prefix: Option<u8>,
    ) -> Result<(), EncodeError> {
        self.emit_unary_f6_f7(size, 2, dst, lock, hle_prefix)
    }

    fn emit_inc_dec_rm(
        &mut self,
        size: GprSize,
        ext: u8,
        dst: GprRm,
        lock: bool,
        hle_prefix: Option<u8>,
    ) -> Result<(), EncodeError> {
        let (p66, rex_w, op, is_byte) = match size {
            GprSize::B8 => (false, false, 0xFE, true),
            GprSize::B16 => (true, false, 0xFF, false),
            GprSize::B32 => (false, false, 0xFF, false),
            GprSize::B64 => (false, true, 0xFF, false),
        };
        self.emit_gpr_rm(
            GprOp {
                hle_prefix,
                lock,
                byte_rm: is_byte,
                ..GprOp::new(p66, rex_w, &[op])
            },
            ext,
            false,
            dst,
            0,
        )
    }

    /// Increment `inc r/m` (`FE /0` for `B8`, `FF /0` for `B16`/`B32`/`B64`).
    pub fn inc_rm(&mut self, size: GprSize, dst: GprRm) -> Result<(), EncodeError> {
        self.emit_inc_dec_rm(size, 0, dst, false, None)
    }

    /// `[xacquire|xrelease] [lock] inc r/m`.
    pub fn inc_rm_prefixed(
        &mut self,
        size: GprSize,
        dst: GprRm,
        lock: bool,
        hle_prefix: Option<u8>,
    ) -> Result<(), EncodeError> {
        self.emit_inc_dec_rm(size, 0, dst, lock, hle_prefix)
    }

    /// Decrement `dec r/m` (`FE /1` for `B8`, `FF /1` for `B16`/`B32`/`B64`).
    pub fn dec_rm(&mut self, size: GprSize, dst: GprRm) -> Result<(), EncodeError> {
        self.emit_inc_dec_rm(size, 1, dst, false, None)
    }

    /// `[xacquire|xrelease] [lock] dec r/m`.
    pub fn dec_rm_prefixed(
        &mut self,
        size: GprSize,
        dst: GprRm,
        lock: bool,
        hle_prefix: Option<u8>,
    ) -> Result<(), EncodeError> {
        self.emit_inc_dec_rm(size, 1, dst, lock, hle_prefix)
    }

    /// Variable shift/rotate by `cl` (`D2 /op` or `D3 /op`).
    pub fn shift_cl(
        &mut self,
        op: ShiftOp,
        size: GprSize,
        dst: GprRm,
    ) -> Result<(), EncodeError> {
        let (p66, rex_w, opcode, is_byte) = match size {
            GprSize::B8 => (false, false, 0xD2, true),
            GprSize::B16 => (true, false, 0xD3, false),
            GprSize::B32 => (false, false, 0xD3, false),
            GprSize::B64 => (false, true, 0xD3, false),
        };
        self.emit_gpr_rm(
            GprOp {
                byte_rm: is_byte,
                ..GprOp::new(p66, rex_w, &[opcode])
            },
            op.ext(),
            false,
            dst,
            0,
        )
    }

    /// Immediate shift/rotate (`D0/D1 /op` for `imm == 1`, `C0/C1 /op ib` otherwise).
    pub fn shift_imm(
        &mut self,
        op: ShiftOp,
        size: GprSize,
        dst: GprRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        let (p66, rex_w, op1, opn, is_byte) = match size {
            GprSize::B8 => (false, false, 0xD0, 0xC0, true),
            GprSize::B16 => (true, false, 0xD1, 0xC1, false),
            GprSize::B32 => (false, false, 0xD1, 0xC1, false),
            GprSize::B64 => (false, true, 0xD1, 0xC1, false),
        };
        if imm == 1 {
            self.emit_gpr_rm(
                GprOp {
                    byte_rm: is_byte,
                    ..GprOp::new(p66, rex_w, &[op1])
                },
                op.ext(),
                false,
                dst,
                0,
            )
        } else {
            self.emit_gpr_rm(
                GprOp {
                    byte_rm: is_byte,
                    ..GprOp::new(p66, rex_w, &[opn])
                },
                op.ext(),
                false,
                dst,
                1,
            )?;
            self.push_u8(imm);
            Ok(())
        }
    }

    /// Double-precision shift left by `cl`: `shld dst, src, cl` (`[66|REX.W] 0F A5 /r`).
    pub fn shld_cl(&mut self, size: GprSize, dst: GprRm, src: Gpr) -> Result<(), EncodeError> {
        let (p66, rex_w) = non_byte_prefixes("shld", size)?;
        self.emit_gpr_rm(
            GprOp::new(p66, rex_w, &[0x0F, 0xA5]),
            src.low3(),
            src.high_bit(),
            dst,
            0,
        )
    }

    /// Double-precision shift right by `cl`: `shrd dst, src, cl` (`[66|REX.W] 0F AD /r`).
    pub fn shrd_cl(&mut self, size: GprSize, dst: GprRm, src: Gpr) -> Result<(), EncodeError> {
        let (p66, rex_w) = non_byte_prefixes("shrd", size)?;
        self.emit_gpr_rm(
            GprOp::new(p66, rex_w, &[0x0F, 0xAD]),
            src.low3(),
            src.high_bit(),
            dst,
            0,
        )
    }

    /// Double-precision shift left by immediate: `shld dst, src, imm8` (`[66|REX.W] 0F A4 /r ib`).
    pub fn shld_imm(
        &mut self,
        size: GprSize,
        dst: GprRm,
        src: Gpr,
        imm: u8,
    ) -> Result<(), EncodeError> {
        let (p66, rex_w) = non_byte_prefixes("shld", size)?;
        self.emit_gpr_rm(
            GprOp::new(p66, rex_w, &[0x0F, 0xA4]),
            src.low3(),
            src.high_bit(),
            dst,
            1,
        )?;
        self.push_u8(imm);
        Ok(())
    }

    /// Double-precision shift right by immediate: `shrd dst, src, imm8` (`[66|REX.W] 0F AC /r ib`).
    pub fn shrd_imm(
        &mut self,
        size: GprSize,
        dst: GprRm,
        src: Gpr,
        imm: u8,
    ) -> Result<(), EncodeError> {
        let (p66, rex_w) = non_byte_prefixes("shrd", size)?;
        self.emit_gpr_rm(
            GprOp::new(p66, rex_w, &[0x0F, 0xAC]),
            src.low3(),
            src.high_bit(),
            dst,
            1,
        )?;
        self.push_u8(imm);
        Ok(())
    }

    /// Conditional move `cmovcc dst, src` (`0F 4x /r`).
    pub fn cmovcc(
        &mut self,
        cc: Cc,
        size: GprSize,
        dst: Gpr,
        src: GprRm,
    ) -> Result<(), EncodeError> {
        let (p66, rex_w) = non_byte_prefixes("cmovcc", size)?;
        self.emit_gpr_rm(
            GprOp::new(p66, rex_w, &[0x0F, 0x40 + cc.code()]),
            dst.low3(),
            dst.high_bit(),
            src,
            0,
        )
    }

    /// Conditional byte set `setcc dst8` (`0F 9x /0`).
    pub fn setcc(&mut self, cc: Cc, dst: GprRm) -> Result<(), EncodeError> {
        self.emit_gpr_rm(
            GprOp {
                byte_rm: true,
                ..GprOp::new(false, false, &[0x0F, 0x90 + cc.code()])
            },
            0,
            false,
            dst,
            0,
        )
    }

    /// `bt base, bit` (`0F A3 /r`).
    pub fn bt_rr(&mut self, size: GprSize, base: GprRm, bit: Gpr) -> Result<(), EncodeError> {
        let (p66, rex_w) = non_byte_prefixes("bt", size)?;
        self.emit_gpr_rm(
            GprOp::new(p66, rex_w, &[0x0F, 0xA3]),
            bit.low3(),
            bit.high_bit(),
            base,
            0,
        )
    }

    /// `bt base, imm8` (`0F BA /4 ib`).
    pub fn bt_ri(&mut self, size: GprSize, base: GprRm, imm: u8) -> Result<(), EncodeError> {
        let (p66, rex_w) = non_byte_prefixes("bt", size)?;
        self.emit_gpr_rm(GprOp::new(p66, rex_w, &[0x0F, 0xBA]), 4, false, base, 1)?;
        self.push_u8(imm);
        Ok(())
    }

    /// `bts base, bit` (`0F AB /r`).
    pub fn bts_rr(&mut self, size: GprSize, base: GprRm, bit: Gpr) -> Result<(), EncodeError> {
        self.bts_rr_prefixed(size, base, bit, false, None)
    }

    /// `[xacquire|xrelease] [lock] bts base, bit` (`0F AB /r`).
    pub fn bts_rr_prefixed(
        &mut self,
        size: GprSize,
        base: GprRm,
        bit: Gpr,
        lock: bool,
        hle_prefix: Option<u8>,
    ) -> Result<(), EncodeError> {
        let (p66, rex_w) = non_byte_prefixes("bts", size)?;
        self.emit_gpr_rm(
            GprOp {
                hle_prefix,
                lock,
                ..GprOp::new(p66, rex_w, &[0x0F, 0xAB])
            },
            bit.low3(),
            bit.high_bit(),
            base,
            0,
        )
    }

    /// `bts base, imm8` (`0F BA /5 ib`).
    pub fn bts_ri(&mut self, size: GprSize, base: GprRm, imm: u8) -> Result<(), EncodeError> {
        self.bts_ri_prefixed(size, base, imm, false, None)
    }

    /// `[xacquire|xrelease] [lock] bts base, imm8` (`0F BA /5 ib`).
    pub fn bts_ri_prefixed(
        &mut self,
        size: GprSize,
        base: GprRm,
        imm: u8,
        lock: bool,
        hle_prefix: Option<u8>,
    ) -> Result<(), EncodeError> {
        let (p66, rex_w) = non_byte_prefixes("bts", size)?;
        self.emit_gpr_rm(
            GprOp {
                hle_prefix,
                lock,
                ..GprOp::new(p66, rex_w, &[0x0F, 0xBA])
            },
            5,
            false,
            base,
            1,
        )?;
        self.push_u8(imm);
        Ok(())
    }

    /// `btr base, bit` (`0F B3 /r`).
    pub fn btr_rr(&mut self, size: GprSize, base: GprRm, bit: Gpr) -> Result<(), EncodeError> {
        self.btr_rr_prefixed(size, base, bit, false, None)
    }

    /// `[xacquire|xrelease] [lock] btr base, bit` (`0F B3 /r`).
    pub fn btr_rr_prefixed(
        &mut self,
        size: GprSize,
        base: GprRm,
        bit: Gpr,
        lock: bool,
        hle_prefix: Option<u8>,
    ) -> Result<(), EncodeError> {
        let (p66, rex_w) = non_byte_prefixes("btr", size)?;
        self.emit_gpr_rm(
            GprOp {
                hle_prefix,
                lock,
                ..GprOp::new(p66, rex_w, &[0x0F, 0xB3])
            },
            bit.low3(),
            bit.high_bit(),
            base,
            0,
        )
    }

    /// `btr base, imm8` (`0F BA /6 ib`).
    pub fn btr_ri(&mut self, size: GprSize, base: GprRm, imm: u8) -> Result<(), EncodeError> {
        self.btr_ri_prefixed(size, base, imm, false, None)
    }

    /// `[xacquire|xrelease] [lock] btr base, imm8` (`0F BA /6 ib`).
    pub fn btr_ri_prefixed(
        &mut self,
        size: GprSize,
        base: GprRm,
        imm: u8,
        lock: bool,
        hle_prefix: Option<u8>,
    ) -> Result<(), EncodeError> {
        let (p66, rex_w) = non_byte_prefixes("btr", size)?;
        self.emit_gpr_rm(
            GprOp {
                hle_prefix,
                lock,
                ..GprOp::new(p66, rex_w, &[0x0F, 0xBA])
            },
            6,
            false,
            base,
            1,
        )?;
        self.push_u8(imm);
        Ok(())
    }

    /// `[xacquire|xrelease] [lock] btc base, bit` (`0F BB /r`).
    pub fn btc_rr_prefixed(
        &mut self,
        size: GprSize,
        base: GprRm,
        bit: Gpr,
        lock: bool,
        hle_prefix: Option<u8>,
    ) -> Result<(), EncodeError> {
        let (p66, rex_w) = non_byte_prefixes("btc", size)?;
        self.emit_gpr_rm(
            GprOp {
                hle_prefix,
                lock,
                ..GprOp::new(p66, rex_w, &[0x0F, 0xBB])
            },
            bit.low3(),
            bit.high_bit(),
            base,
            0,
        )
    }

    /// `[xacquire|xrelease] [lock] btc base, imm8` (`0F BA /7 ib`).
    pub fn btc_ri_prefixed(
        &mut self,
        size: GprSize,
        base: GprRm,
        imm: u8,
        lock: bool,
        hle_prefix: Option<u8>,
    ) -> Result<(), EncodeError> {
        let (p66, rex_w) = non_byte_prefixes("btc", size)?;
        self.emit_gpr_rm(
            GprOp {
                hle_prefix,
                lock,
                ..GprOp::new(p66, rex_w, &[0x0F, 0xBA])
            },
            7,
            false,
            base,
            1,
        )?;
        self.push_u8(imm);
        Ok(())
    }

    /// `bsf dst, src` (`0F BC /r`).
    pub fn bsf(&mut self, size: GprSize, dst: Gpr, src: GprRm) -> Result<(), EncodeError> {
        let (p66, rex_w) = non_byte_prefixes("bsf", size)?;
        self.emit_gpr_rm(
            GprOp::new(p66, rex_w, &[0x0F, 0xBC]),
            dst.low3(),
            dst.high_bit(),
            src,
            0,
        )
    }

    /// `bsr dst, src` (`0F BD /r`).
    pub fn bsr(&mut self, size: GprSize, dst: Gpr, src: GprRm) -> Result<(), EncodeError> {
        let (p66, rex_w) = non_byte_prefixes("bsr", size)?;
        self.emit_gpr_rm(
            GprOp::new(p66, rex_w, &[0x0F, 0xBD]),
            dst.low3(),
            dst.high_bit(),
            src,
            0,
        )
    }

    /// `lzcnt dst, src` (`F3 0F BD /r`).
    pub fn lzcnt(&mut self, size: GprSize, dst: Gpr, src: GprRm) -> Result<(), EncodeError> {
        let (p66, rex_w) = non_byte_prefixes("lzcnt", size)?;
        self.emit_gpr_rm(
            GprOp {
                mandatory_prefix: Some(0xF3),
                ..GprOp::new(p66, rex_w, &[0x0F, 0xBD])
            },
            dst.low3(),
            dst.high_bit(),
            src,
            0,
        )
    }

    /// `tzcnt dst, src` (`F3 0F BC /r`).
    pub fn tzcnt(&mut self, size: GprSize, dst: Gpr, src: GprRm) -> Result<(), EncodeError> {
        let (p66, rex_w) = non_byte_prefixes("tzcnt", size)?;
        self.emit_gpr_rm(
            GprOp {
                mandatory_prefix: Some(0xF3),
                ..GprOp::new(p66, rex_w, &[0x0F, 0xBC])
            },
            dst.low3(),
            dst.high_bit(),
            src,
            0,
        )
    }

    /// `popcnt dst, src` (`F3 0F B8 /r`).
    pub fn popcnt(&mut self, size: GprSize, dst: Gpr, src: GprRm) -> Result<(), EncodeError> {
        let (p66, rex_w) = non_byte_prefixes("popcnt", size)?;
        self.emit_gpr_rm(
            GprOp {
                mandatory_prefix: Some(0xF3),
                ..GprOp::new(p66, rex_w, &[0x0F, 0xB8])
            },
            dst.low3(),
            dst.high_bit(),
            src,
            0,
        )
    }

    /// `bswap reg` (`0F C8+rd`, 32-bit or 64-bit).
    pub fn bswap(&mut self, size: GprSize, reg: Gpr) -> Result<(), EncodeError> {
        let rex_w = match size {
            GprSize::B32 => false,
            GprSize::B64 => true,
            _ => return Err(EncodeError::InvalidOperandSize { op: "bswap", size }),
        };
        self.emit_rex(rex_w, false, false, reg.high_bit(), false);
        self.push_u8(0x0F);
        self.push_u8(0xC8 + reg.low3());
        Ok(())
    }

    /// `cbw` (`66 98`).
    pub fn cbw(&mut self) {
        self.emit_raw(&[0x66, 0x98]);
    }

    /// `cwde` (`98`).
    pub fn cwde(&mut self) {
        self.push_u8(0x98);
    }

    /// `cdqe` (`48 98`).
    pub fn cdqe(&mut self) {
        self.emit_raw(&[0x48, 0x98]);
    }

    /// `cdq` (`99`).
    pub fn cdq(&mut self) {
        self.push_u8(0x99);
    }

    /// `cqo` (`48 99`).
    pub fn cqo(&mut self) {
        self.emit_raw(&[0x48, 0x99]);
    }

    // =========================================================================
    // BMI1 / BMI2 (VEX3)
    // =========================================================================

    /// BMI2 `mulx r_hi, r_lo, src` (`VEX.LZ.F2.0F38.W0/W1 F6 /r`, implicit `rdx`).
    pub fn mulx(
        &mut self,
        size: GprSize,
        r_hi: Gpr,
        r_lo: Gpr,
        src: GprRm,
    ) -> Result<(), EncodeError> {
        let w = bmi_w("mulx", size)?;
        let spec = VexSpec {
            map: 2,
            pp: 3,
            l: false,
            w,
            opcode: 0xF6,
        };
        self.emit_vex_gpr_rm(spec, r_hi.low3(), r_hi.high_bit(), r_lo.enc(), src)
    }

    /// BMI2 `shlx dst, src, cnt` (`VEX.LZ.66.0F38.W0/W1 F7 /r`).
    pub fn shlx(
        &mut self,
        size: GprSize,
        dst: Gpr,
        src: GprRm,
        cnt: Gpr,
    ) -> Result<(), EncodeError> {
        let w = bmi_w("shlx", size)?;
        let spec = VexSpec {
            map: 2,
            pp: 1,
            l: false,
            w,
            opcode: 0xF7,
        };
        self.emit_vex_gpr_rm(spec, dst.low3(), dst.high_bit(), cnt.enc(), src)
    }

    /// BMI2 `shrx dst, src, cnt` (`VEX.LZ.F2.0F38.W0/W1 F7 /r`).
    pub fn shrx(
        &mut self,
        size: GprSize,
        dst: Gpr,
        src: GprRm,
        cnt: Gpr,
    ) -> Result<(), EncodeError> {
        let w = bmi_w("shrx", size)?;
        let spec = VexSpec {
            map: 2,
            pp: 3,
            l: false,
            w,
            opcode: 0xF7,
        };
        self.emit_vex_gpr_rm(spec, dst.low3(), dst.high_bit(), cnt.enc(), src)
    }

    /// BMI2 `sarx dst, src, cnt` (`VEX.LZ.F3.0F38.W0/W1 F7 /r`).
    pub fn sarx(
        &mut self,
        size: GprSize,
        dst: Gpr,
        src: GprRm,
        cnt: Gpr,
    ) -> Result<(), EncodeError> {
        let w = bmi_w("sarx", size)?;
        let spec = VexSpec {
            map: 2,
            pp: 2,
            l: false,
            w,
            opcode: 0xF7,
        };
        self.emit_vex_gpr_rm(spec, dst.low3(), dst.high_bit(), cnt.enc(), src)
    }

    /// BMI2 `bzhi dst, src, index` (`VEX.LZ.0F38.W0/W1 F5 /r`).
    pub fn bzhi(
        &mut self,
        size: GprSize,
        dst: Gpr,
        src: GprRm,
        index: Gpr,
    ) -> Result<(), EncodeError> {
        let w = bmi_w("bzhi", size)?;
        let spec = VexSpec {
            map: 2,
            pp: 0,
            l: false,
            w,
            opcode: 0xF5,
        };
        self.emit_vex_gpr_rm(spec, dst.low3(), dst.high_bit(), index.enc(), src)
    }

    /// BMI2 `pdep dst, src, mask` (`VEX.LZ.F2.0F38.W0/W1 F5 /r`).
    pub fn pdep(
        &mut self,
        size: GprSize,
        dst: Gpr,
        src: Gpr,
        mask: GprRm,
    ) -> Result<(), EncodeError> {
        let w = bmi_w("pdep", size)?;
        let spec = VexSpec {
            map: 2,
            pp: 3,
            l: false,
            w,
            opcode: 0xF5,
        };
        self.emit_vex_gpr_rm(spec, dst.low3(), dst.high_bit(), src.enc(), mask)
    }

    /// BMI2 `pext dst, src, mask` (`VEX.LZ.F3.0F38.W0/W1 F5 /r`).
    pub fn pext(
        &mut self,
        size: GprSize,
        dst: Gpr,
        src: Gpr,
        mask: GprRm,
    ) -> Result<(), EncodeError> {
        let w = bmi_w("pext", size)?;
        let spec = VexSpec {
            map: 2,
            pp: 2,
            l: false,
            w,
            opcode: 0xF5,
        };
        self.emit_vex_gpr_rm(spec, dst.low3(), dst.high_bit(), src.enc(), mask)
    }

    /// BMI1 `andn dst, src1, src2` (`~src1 & src2`, `VEX.LZ.0F38.W0/W1 F2 /r`).
    pub fn andn(
        &mut self,
        size: GprSize,
        dst: Gpr,
        src1: Gpr,
        src2: GprRm,
    ) -> Result<(), EncodeError> {
        let w = bmi_w("andn", size)?;
        let spec = VexSpec {
            map: 2,
            pp: 0,
            l: false,
            w,
            opcode: 0xF2,
        };
        self.emit_vex_gpr_rm(spec, dst.low3(), dst.high_bit(), src1.enc(), src2)
    }

    /// BMI1 `blsi dst, src` (`src & -src`, `VEX.LZ.0F38.W0/W1 F3 /3`).
    pub fn blsi(&mut self, size: GprSize, dst: Gpr, src: GprRm) -> Result<(), EncodeError> {
        let w = bmi_w("blsi", size)?;
        let spec = VexSpec {
            map: 2,
            pp: 0,
            l: false,
            w,
            opcode: 0xF3,
        };
        self.emit_vex_gpr_rm(spec, 3, false, dst.enc(), src)
    }

    /// BMI1 `blsr dst, src` (`src & (src - 1)`, `VEX.LZ.0F38.W0/W1 F3 /1`).
    pub fn blsr(&mut self, size: GprSize, dst: Gpr, src: GprRm) -> Result<(), EncodeError> {
        let w = bmi_w("blsr", size)?;
        let spec = VexSpec {
            map: 2,
            pp: 0,
            l: false,
            w,
            opcode: 0xF3,
        };
        self.emit_vex_gpr_rm(spec, 1, false, dst.enc(), src)
    }

    /// BMI1 `blsmsk dst, src` (`src ^ (src - 1)`, `VEX.LZ.0F38.W0/W1 F3 /2`).
    pub fn blsmsk(&mut self, size: GprSize, dst: Gpr, src: GprRm) -> Result<(), EncodeError> {
        let w = bmi_w("blsmsk", size)?;
        let spec = VexSpec {
            map: 2,
            pp: 0,
            l: false,
            w,
            opcode: 0xF3,
        };
        self.emit_vex_gpr_rm(spec, 2, false, dst.enc(), src)
    }

    // =========================================================================
    // Control Flow & System Instructions
    // =========================================================================

    /// Relaxable jump to a local label (emitted as `E9 rel32`, relaxed to `EB rel8` by `Assembler`).
    pub fn jmp_label(&mut self, label: LabelId) {
        let offset = self.offset();
        self.push_u8(0xE9);
        self.push_u32(0);
        self.fixups.push(PendingFixup::LabelJmp { offset, label });
    }

    /// Explicit short jump to a local label (`EB rel8`).
    pub fn jmp_label_short(&mut self, label: LabelId) {
        self.push_u8(0xEB);
        let offset = self.offset();
        self.push_u8(0);
        self.fixups.push(PendingFixup::LabelRel8 { offset, label });
    }

    /// Indirect jump to register (`jmp r64`, `[REX.B] FF /4`).
    pub fn jmp_reg(&mut self, reg: Gpr) {
        self.emit_rex(false, false, false, reg.high_bit(), false);
        self.push_u8(0xFF);
        self.emit_modrm_reg(4, reg.low3());
    }

    /// Indirect jump through memory (`jmp qword ptr [mem]`, `FF /4`).
    pub fn jmp_mem(&mut self, mem: Mem) -> Result<(), EncodeError> {
        self.emit_gpr_rm(GprOp::new(false, false, &[0xFF]), 4, false, GprRm::Mem(mem), 0)
    }

    /// Tail-call / direct jump to an external symbol (`E9 rel32`).
    pub fn jmp_sym(&mut self, sym: SymRef) {
        self.push_u8(0xE9);
        let offset = self.offset();
        self.push_u32(0);
        self.fixups.push(PendingFixup::SymReloc(RelocFixup {
            offset,
            sym,
            reloc: SymReloc::Call,
            addend: 0,
            imm_bytes: 0,
        }));
    }

    /// Relaxable conditional jump to a local label (emitted as `0F 8x rel32`, relaxed to `7x rel8`).
    pub fn jcc_label(&mut self, cc: Cc, label: LabelId) {
        let offset = self.offset();
        self.push_u8(0x0F);
        self.push_u8(0x80 + cc.code());
        self.push_u32(0);
        self.fixups
            .push(PendingFixup::LabelJcc { offset, cc, label });
    }

    /// Explicit short conditional jump (`7x rel8`).
    pub fn jcc_label_short(&mut self, cc: Cc, label: LabelId) {
        self.push_u8(0x70 + cc.code());
        let offset = self.offset();
        self.push_u8(0);
        self.fixups.push(PendingFixup::LabelRel8 { offset, label });
    }

    /// Direct call to a local label (`E8 rel32`).
    pub fn call_label(&mut self, label: LabelId) {
        self.push_u8(0xE8);
        let offset = self.offset();
        self.push_u32(0);
        self.fixups.push(PendingFixup::LabelRel32 { offset, label });
    }

    /// Indirect call to register (`call r64`, `[REX.B] FF /2`).
    pub fn call_reg(&mut self, reg: Gpr) {
        self.emit_rex(false, false, false, reg.high_bit(), false);
        self.push_u8(0xFF);
        self.emit_modrm_reg(2, reg.low3());
    }

    /// Indirect call through memory (`call qword ptr [mem]`, `FF /2`).
    pub fn call_mem(&mut self, mem: Mem) -> Result<(), EncodeError> {
        self.emit_gpr_rm(GprOp::new(false, false, &[0xFF]), 2, false, GprRm::Mem(mem), 0)
    }

    /// Direct call to an external symbol (`E8 rel32`).
    pub fn call_sym(&mut self, sym: SymRef) {
        self.push_u8(0xE8);
        let offset = self.offset();
        self.push_u32(0);
        self.fixups.push(PendingFixup::SymReloc(RelocFixup {
            offset,
            sym,
            reloc: SymReloc::Call,
            addend: 0,
            imm_bytes: 0,
        }));
    }

    /// `ret` (`C3`).
    pub fn ret(&mut self) {
        self.push_u8(0xC3);
    }

    /// `ud2` (`0F 0B`).
    pub fn ud2(&mut self) {
        self.emit_raw(&[0x0F, 0x0B]);
    }

    /// `int3` (`CC`).
    pub fn int3(&mut self) {
        self.push_u8(0xCC);
    }

    /// `int imm8` (`CD ib`).
    pub fn int_imm(&mut self, imm: u8) {
        self.emit_raw(&[0xCD, imm]);
    }

    /// `cpuid` (`0F A2`).
    pub fn cpuid(&mut self) {
        self.emit_raw(&[0x0F, 0xA2]);
    }

    /// `xgetbv` (`0F 01 D0`).
    pub fn xgetbv(&mut self) {
        self.emit_raw(&[0x0F, 0x01, 0xD0]);
    }

    /// `vzeroupper` (`C5 F8 77`).
    pub fn vzeroupper(&mut self) {
        self.emit_raw(&[0xC5, 0xF8, 0x77]);
    }

    /// Emits `n` bytes of canonical Intel SDM 1..9-byte multi-byte NOPs.
    pub fn nop_len(&mut self, mut n: usize) {
        while n > 0 {
            let chunk = n.min(9);
            self.emit_raw(CANONICAL_NOPS[chunk - 1]);
            n -= chunk;
        }
    }

    // =========================================================================
    // SSE / SSE2 / SSSE3 / SSE4.1 / SSE4.2 Instructions
    // =========================================================================

    pub fn movss_rm(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF3), false, &[0x0F, 0x10], dst, src, None)
    }

    pub fn movss_mr(&mut self, dst: Mem, src: VecReg) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF3), false, &[0x0F, 0x11], src, VecRm::Mem(dst), None)
    }

    pub fn movsd_rm(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF2), false, &[0x0F, 0x10], dst, src, None)
    }

    pub fn movsd_mr(&mut self, dst: Mem, src: VecReg) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF2), false, &[0x0F, 0x11], src, VecRm::Mem(dst), None)
    }

    pub fn movaps_rm(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x28], dst, src, None)
    }

    pub fn movaps_mr(&mut self, dst: Mem, src: VecReg) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x29], src, VecRm::Mem(dst), None)
    }

    pub fn movups_rm(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x10], dst, src, None)
    }

    pub fn movups_mr(&mut self, dst: Mem, src: VecReg) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x11], src, VecRm::Mem(dst), None)
    }

    pub fn movdqa_rm(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x6F], dst, src, None)
    }

    pub fn movdqa_mr(&mut self, dst: Mem, src: VecReg) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x7F], src, VecRm::Mem(dst), None)
    }

    pub fn movdqu_rm(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF3), false, &[0x0F, 0x6F], dst, src, None)
    }

    pub fn movdqu_mr(&mut self, dst: Mem, src: VecReg) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF3), false, &[0x0F, 0x7F], src, VecRm::Mem(dst), None)
    }

    /// `movd xmm, r/m32` (`66 0F 6E /r`).
    pub fn movd_to_xmm(&mut self, dst: VecReg, src: GprRm) -> Result<(), EncodeError> {
        check_legacy_vec_reg(dst)?;
        self.emit_gpr_rm(
            GprOp::new(true, false, &[0x0F, 0x6E]),
            dst.low3(),
            dst.bit3(),
            src,
            0,
        )
    }

    /// `movd r/m32, xmm` (`66 0F 7E /r`).
    pub fn movd_from_xmm(&mut self, dst: GprRm, src: VecReg) -> Result<(), EncodeError> {
        check_legacy_vec_reg(src)?;
        self.emit_gpr_rm(
            GprOp::new(true, false, &[0x0F, 0x7E]),
            src.low3(),
            src.bit3(),
            dst,
            0,
        )
    }

    /// `movq xmm, r/m64` (`66 REX.W 0F 6E /r`).
    pub fn movq_to_xmm(&mut self, dst: VecReg, src: GprRm) -> Result<(), EncodeError> {
        check_legacy_vec_reg(dst)?;
        self.emit_gpr_rm(
            GprOp::new(true, true, &[0x0F, 0x6E]),
            dst.low3(),
            dst.bit3(),
            src,
            0,
        )
    }

    /// `movq r/m64, xmm` (`66 REX.W 0F 7E /r`).
    pub fn movq_from_xmm(&mut self, dst: GprRm, src: VecReg) -> Result<(), EncodeError> {
        check_legacy_vec_reg(src)?;
        self.emit_gpr_rm(
            GprOp::new(true, true, &[0x0F, 0x7E]),
            src.low3(),
            src.bit3(),
            dst,
            0,
        )
    }

    /// `movq xmm, xmm/m64` (`F3 0F 7E /r`).
    pub fn movq_xmm_rm(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF3), false, &[0x0F, 0x7E], dst, src, None)
    }

    /// `movq m64, xmm` (`66 0F D6 /r`).
    pub fn movq_xmm_mr(&mut self, dst: Mem, src: VecReg) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xD6], src, VecRm::Mem(dst), None)
    }

    // Scalar & packed FP SSE/SSE2
    pub fn addss(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF3), false, &[0x0F, 0x58], dst, src, None)
    }
    pub fn addsd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF2), false, &[0x0F, 0x58], dst, src, None)
    }
    pub fn addps(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x58], dst, src, None)
    }
    pub fn addpd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x58], dst, src, None)
    }
    pub fn subss(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF3), false, &[0x0F, 0x5C], dst, src, None)
    }
    pub fn subsd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF2), false, &[0x0F, 0x5C], dst, src, None)
    }
    pub fn subps(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x5C], dst, src, None)
    }
    pub fn subpd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x5C], dst, src, None)
    }
    pub fn mulss(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF3), false, &[0x0F, 0x59], dst, src, None)
    }
    pub fn mulsd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF2), false, &[0x0F, 0x59], dst, src, None)
    }
    pub fn mulps(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x59], dst, src, None)
    }
    pub fn mulpd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x59], dst, src, None)
    }
    pub fn divss(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF3), false, &[0x0F, 0x5E], dst, src, None)
    }
    pub fn divsd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF2), false, &[0x0F, 0x5E], dst, src, None)
    }
    pub fn divps(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x5E], dst, src, None)
    }
    pub fn divpd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x5E], dst, src, None)
    }
    pub fn sqrtss(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF3), false, &[0x0F, 0x51], dst, src, None)
    }
    pub fn sqrtsd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF2), false, &[0x0F, 0x51], dst, src, None)
    }
    pub fn sqrtps(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x51], dst, src, None)
    }
    pub fn sqrtpd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x51], dst, src, None)
    }
    pub fn minss(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF3), false, &[0x0F, 0x5D], dst, src, None)
    }
    pub fn minsd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF2), false, &[0x0F, 0x5D], dst, src, None)
    }
    pub fn minps(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x5D], dst, src, None)
    }
    pub fn vminps(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 0, w: false, opcode: 0x5D },
            dst,
            src1,
            src2,
            None,
        )
    }
    pub fn minpd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x5D], dst, src, None)
    }
    pub fn maxss(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF3), false, &[0x0F, 0x5F], dst, src, None)
    }
    pub fn maxsd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF2), false, &[0x0F, 0x5F], dst, src, None)
    }
    pub fn maxps(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x5F], dst, src, None)
    }
    pub fn vmaxps(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 0, w: false, opcode: 0x5F },
            dst,
            src1,
            src2,
            None,
        )
    }
    pub fn cvtps2dq(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x5B], dst, src, None)
    }
    pub fn vcvtps2dq(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 1, w: false, opcode: 0x5B },
            dst,
            VecReg::XMM0,
            src,
            None,
        )
    }
    pub fn phminposuw(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x38, 0x41], dst, src, None)
    }
    pub fn pmulhrsw(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x38, 0x0B], dst, src, None)
    }
    pub fn vpmulhrsw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 2, pp: 1, w: false, opcode: 0x0B },
            dst,
            src1,
            src2,
            None,
        )
    }
    pub fn maxpd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x5F], dst, src, None)
    }
    pub fn ucomiss(&mut self, lhs: VecReg, rhs: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x2E], lhs, rhs, None)
    }
    pub fn ucomisd(&mut self, lhs: VecReg, rhs: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x2E], lhs, rhs, None)
    }
    pub fn xorps(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x57], dst, src, None)
    }
    pub fn xorpd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x57], dst, src, None)
    }
    pub fn andps(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x54], dst, src, None)
    }
    pub fn andpd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x54], dst, src, None)
    }
    pub fn orps(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x56], dst, src, None)
    }
    pub fn orpd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x56], dst, src, None)
    }
    pub fn andnps(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x55], dst, src, None)
    }
    pub fn andnpd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x55], dst, src, None)
    }

    /// `cvtsi2ss xmm, r/m32|64` (`F3 [REX.W] 0F 2A /r`).
    pub fn cvtsi2ss(
        &mut self,
        src_size: GprSize,
        dst: VecReg,
        src: GprRm,
    ) -> Result<(), EncodeError> {
        check_legacy_vec_reg(dst)?;
        let rex_w = bmi_w("cvtsi2ss", src_size)?;
        self.emit_gpr_rm(
            GprOp {
                mandatory_prefix: Some(0xF3),
                ..GprOp::new(false, rex_w, &[0x0F, 0x2A])
            },
            dst.low3(),
            dst.bit3(),
            src,
            0,
        )
    }

    /// `cvtsi2sd xmm, r/m32|64` (`F2 [REX.W] 0F 2A /r`).
    pub fn cvtsi2sd(
        &mut self,
        src_size: GprSize,
        dst: VecReg,
        src: GprRm,
    ) -> Result<(), EncodeError> {
        check_legacy_vec_reg(dst)?;
        let rex_w = bmi_w("cvtsi2sd", src_size)?;
        self.emit_gpr_rm(
            GprOp {
                mandatory_prefix: Some(0xF2),
                ..GprOp::new(false, rex_w, &[0x0F, 0x2A])
            },
            dst.low3(),
            dst.bit3(),
            src,
            0,
        )
    }

    /// `cvttss2si r32|64, xmm/m32` (`F3 [REX.W] 0F 2C /r`).
    pub fn cvttss2si(
        &mut self,
        dst_size: GprSize,
        dst: Gpr,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        let rex_w = bmi_w("cvttss2si", dst_size)?;
        self.emit_sse_gpr_dst_vec_rm(0xF3, rex_w, &[0x0F, 0x2C], dst, src)
    }

    /// `cvttsd2si r32|64, xmm/m64` (`F2 [REX.W] 0F 2C /r`).
    pub fn cvttsd2si(
        &mut self,
        dst_size: GprSize,
        dst: Gpr,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        let rex_w = bmi_w("cvttsd2si", dst_size)?;
        self.emit_sse_gpr_dst_vec_rm(0xF2, rex_w, &[0x0F, 0x2C], dst, src)
    }

    fn emit_sse_gpr_dst_vec_rm(
        &mut self,
        prefix: u8,
        rex_w: bool,
        opcodes: &[u8],
        dst: Gpr,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        match src {
            VecRm::Reg(r) => {
                check_legacy_vec_reg(r)?;
                self.push_u8(prefix);
                self.emit_rex(rex_w, dst.high_bit(), false, r.bit3(), false);
                self.emit_raw(opcodes);
                self.emit_modrm_reg(dst.low3(), r.low3());
            }
            VecRm::Mem(mem) => {
                let prepared = Self::prepare_mem(mem, None, 0)?;
                self.emit_seg(prepared.seg);
                self.push_u8(prefix);
                self.emit_rex(rex_w, dst.high_bit(), prepared.x_bit, prepared.b_bit, false);
                self.emit_raw(opcodes);
                self.emit_prepared_mem(dst.low3(), prepared);
            }
        }
        Ok(())
    }

    pub fn cvtss2sd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF3), false, &[0x0F, 0x5A], dst, src, None)
    }
    pub fn cvtsd2ss(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF2), false, &[0x0F, 0x5A], dst, src, None)
    }
    pub fn roundss(&mut self, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x3A, 0x0A], dst, src, Some(imm))
    }
    pub fn roundsd(&mut self, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x3A, 0x0B], dst, src, Some(imm))
    }

    // Packed integer SSE2 / SSSE3 / SSE4.1 / SSE4.2
    pub fn paddb(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xFC], dst, src, None)
    }
    pub fn paddw(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xFD], dst, src, None)
    }
    pub fn paddd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xFE], dst, src, None)
    }
    pub fn paddq(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xD4], dst, src, None)
    }
    pub fn psubb(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xF8], dst, src, None)
    }
    pub fn psubw(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xF9], dst, src, None)
    }
    pub fn psubd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xFA], dst, src, None)
    }
    pub fn psubq(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xFB], dst, src, None)
    }
    pub fn paddsb(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xEC], dst, src, None)
    }
    pub fn paddsw(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xED], dst, src, None)
    }
    pub fn paddusb(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xDC], dst, src, None)
    }
    pub fn paddusw(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xDD], dst, src, None)
    }
    pub fn psubsb(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xE8], dst, src, None)
    }
    pub fn psubsw(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xE9], dst, src, None)
    }
    pub fn psubusb(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xD8], dst, src, None)
    }
    pub fn psubusw(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xD9], dst, src, None)
    }
    pub fn pmullw(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xD5], dst, src, None)
    }
    pub fn pmulhuw(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xE4], dst, src, None)
    }
    pub fn pmulhw(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xE5], dst, src, None)
    }
    pub fn pmaddwd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xF5], dst, src, None)
    }
    /// SSSE3 `pmaddubsw xmm1, xmm2/m128` (`66 0F 38 04 /r`).
    pub fn pmaddubsw(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x38, 0x04], dst, src, None)
    }
    /// SSE2 `packsswb xmm1, xmm2/m128` (`66 0F 63 /r`).
    pub fn packsswb(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x63], dst, src, None)
    }
    /// SSE2 `packuswb xmm1, xmm2/m128` (`66 0F 67 /r`).
    pub fn packuswb(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x67], dst, src, None)
    }
    /// SSE2 `packssdw xmm1, xmm2/m128` (`66 0F 6B /r`).
    pub fn packssdw(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x6B], dst, src, None)
    }
    /// SSE4.1 `packusdw xmm1, xmm2/m128` (`66 0F 38 2B /r`).
    pub fn packusdw(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x38, 0x2B], dst, src, None)
    }
    /// PCLMULQDQ `pclmulqdq xmm1, xmm2/m128, imm8` (`66 0F 3A 44 /r ib`).
    pub fn pclmulqdq(&mut self, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x3A, 0x44], dst, src, Some(imm))
    }
    /// SHA-NI `sha1nexte xmm1, xmm2/m128` (`NP 0F 38 C8 /r`).
    pub fn sha1nexte(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x38, 0xC8], dst, src, None)
    }
    /// SHA-NI `sha1msg1 xmm1, xmm2/m128` (`NP 0F 38 C9 /r`).
    pub fn sha1msg1(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x38, 0xC9], dst, src, None)
    }
    /// SHA-NI `sha1msg2 xmm1, xmm2/m128` (`NP 0F 38 CA /r`).
    pub fn sha1msg2(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x38, 0xCA], dst, src, None)
    }
    /// SHA-NI `sha1rnds4 xmm1, xmm2/m128, imm8` (`NP 0F 3A CC /r ib`).
    pub fn sha1rnds4(&mut self, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x3A, 0xCC], dst, src, Some(imm))
    }
    /// SHA-NI `sha256rnds2 xmm1, xmm2/m128, <xmm0>` (`NP 0F 38 CB /r`).
    pub fn sha256rnds2(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x38, 0xCB], dst, src, None)
    }
    /// SHA-NI `sha256msg1 xmm1, xmm2/m128` (`NP 0F 38 CC /r`).
    pub fn sha256msg1(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x38, 0xCC], dst, src, None)
    }
    /// SHA-NI `sha256msg2 xmm1, xmm2/m128` (`NP 0F 38 CD /r`).
    pub fn sha256msg2(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x38, 0xCD], dst, src, None)
    }
    pub fn pmulld(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x38, 0x40], dst, src, None)
    }
    pub fn pmuludq(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xF4], dst, src, None)
    }
    pub fn pand(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xDB], dst, src, None)
    }
    pub fn por(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xEB], dst, src, None)
    }
    pub fn pxor(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xEF], dst, src, None)
    }
    pub fn pandn(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xDF], dst, src, None)
    }

    // SSE2 packed shifts (reg/mem count and imm8)
    pub fn psllw(&mut self, dst: VecReg, count: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xF1], dst, count, None)
    }
    pub fn pslld(&mut self, dst: VecReg, count: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xF2], dst, count, None)
    }
    pub fn psllq(&mut self, dst: VecReg, count: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xF3], dst, count, None)
    }
    pub fn psrlw(&mut self, dst: VecReg, count: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xD1], dst, count, None)
    }
    pub fn psrld(&mut self, dst: VecReg, count: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xD2], dst, count, None)
    }
    pub fn psrlq(&mut self, dst: VecReg, count: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xD3], dst, count, None)
    }
    pub fn psraw(&mut self, dst: VecReg, count: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xE1], dst, count, None)
    }
    pub fn psrad(&mut self, dst: VecReg, count: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xE2], dst, count, None)
    }

    fn emit_sse_shift_imm(
        &mut self,
        op2: u8,
        ext: u8,
        dst: VecReg,
        imm: u8,
    ) -> Result<(), EncodeError> {
        check_legacy_vec_reg(dst)?;
        self.push_u8(0x66);
        self.emit_rex(false, false, false, dst.bit3(), false);
        self.emit_raw(&[0x0F, op2]);
        self.emit_modrm_reg(ext, dst.low3());
        self.push_u8(imm);
        Ok(())
    }

    pub fn psllw_imm(&mut self, dst: VecReg, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_shift_imm(0x71, 6, dst, imm)
    }
    pub fn pslld_imm(&mut self, dst: VecReg, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_shift_imm(0x72, 6, dst, imm)
    }
    pub fn psllq_imm(&mut self, dst: VecReg, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_shift_imm(0x73, 6, dst, imm)
    }
    pub fn psrlw_imm(&mut self, dst: VecReg, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_shift_imm(0x71, 2, dst, imm)
    }
    pub fn psrld_imm(&mut self, dst: VecReg, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_shift_imm(0x72, 2, dst, imm)
    }
    pub fn psrlq_imm(&mut self, dst: VecReg, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_shift_imm(0x73, 2, dst, imm)
    }
    pub fn psraw_imm(&mut self, dst: VecReg, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_shift_imm(0x71, 4, dst, imm)
    }
    pub fn psrad_imm(&mut self, dst: VecReg, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_shift_imm(0x72, 4, dst, imm)
    }
    pub fn psrldq_imm(&mut self, dst: VecReg, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_shift_imm(0x73, 3, dst, imm)
    }
    pub fn pslldq_imm(&mut self, dst: VecReg, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_shift_imm(0x73, 7, dst, imm)
    }

    // Compares & min/max
    pub fn pcmpeqb(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x74], dst, src, None)
    }
    pub fn pcmpeqw(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x75], dst, src, None)
    }
    pub fn pcmpeqd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x76], dst, src, None)
    }
    pub fn pcmpeqq(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x38, 0x29], dst, src, None)
    }
    pub fn pcmpgtb(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x64], dst, src, None)
    }
    pub fn pcmpgtw(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x65], dst, src, None)
    }
    pub fn pcmpgtd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x66], dst, src, None)
    }
    pub fn pcmpgtq(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x38, 0x37], dst, src, None)
    }
    pub fn pminsb(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x38, 0x38], dst, src, None)
    }
    pub fn pminsw(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xEA], dst, src, None)
    }
    pub fn pminsd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x38, 0x39], dst, src, None)
    }
    pub fn pminub(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xDA], dst, src, None)
    }
    pub fn pminuw(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x38, 0x3A], dst, src, None)
    }
    pub fn pminud(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x38, 0x3B], dst, src, None)
    }
    pub fn pmaxsb(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x38, 0x3C], dst, src, None)
    }
    pub fn pmaxsw(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xEE], dst, src, None)
    }
    pub fn pmaxsd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x38, 0x3D], dst, src, None)
    }
    pub fn pmaxub(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xDE], dst, src, None)
    }
    pub fn pmaxuw(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x38, 0x3E], dst, src, None)
    }
    pub fn pmaxud(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x38, 0x3F], dst, src, None)
    }

    // Shuffles, unpacks, blends, insert/extract
    pub fn pshufd(&mut self, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x70], dst, src, Some(imm))
    }
    pub fn pshuflw(&mut self, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF2), false, &[0x0F, 0x70], dst, src, Some(imm))
    }
    pub fn pshufhw(&mut self, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF3), false, &[0x0F, 0x70], dst, src, Some(imm))
    }
    pub fn pshufb(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x38, 0x00], dst, src, None)
    }
    pub fn punpcklbw(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x60], dst, src, None)
    }
    pub fn punpcklwd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x61], dst, src, None)
    }
    pub fn punpckldq(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x62], dst, src, None)
    }
    pub fn punpcklqdq(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x6C], dst, src, None)
    }
    pub fn punpckhbw(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x68], dst, src, None)
    }
    pub fn punpckhwd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x69], dst, src, None)
    }
    pub fn punpckhdq(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x6A], dst, src, None)
    }
    pub fn punpckhqdq(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x6D], dst, src, None)
    }
    pub fn palignr(&mut self, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x3A, 0x0F], dst, src, Some(imm))
    }
    pub fn pblendw(&mut self, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x3A, 0x0E], dst, src, Some(imm))
    }
    pub fn pblendvb(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x38, 0x10], dst, src, None)
    }
    pub fn pmovmskb(&mut self, dst: Gpr, src: VecReg) -> Result<(), EncodeError> {
        check_legacy_vec_reg(src)?;
        self.push_u8(0x66);
        self.emit_rex(false, dst.high_bit(), false, src.bit3(), false);
        self.emit_raw(&[0x0F, 0xD7]);
        self.emit_modrm_reg(dst.low3(), src.low3());
        Ok(())
    }
    pub fn movmskps(&mut self, dst: Gpr, src: VecReg) -> Result<(), EncodeError> {
        check_legacy_vec_reg(src)?;
        self.emit_rex(false, dst.high_bit(), false, src.bit3(), false);
        self.emit_raw(&[0x0F, 0x50]);
        self.emit_modrm_reg(dst.low3(), src.low3());
        Ok(())
    }
    pub fn movmskpd(&mut self, dst: Gpr, src: VecReg) -> Result<(), EncodeError> {
        check_legacy_vec_reg(src)?;
        self.push_u8(0x66);
        self.emit_rex(false, dst.high_bit(), false, src.bit3(), false);
        self.emit_raw(&[0x0F, 0x50]);
        self.emit_modrm_reg(dst.low3(), src.low3());
        Ok(())
    }
    pub fn pinsrb(&mut self, dst: VecReg, src: GprRm, imm: u8) -> Result<(), EncodeError> {
        check_legacy_vec_reg(dst)?;
        self.emit_gpr_rm(
            GprOp::new(true, false, &[0x0F, 0x3A, 0x20]),
            dst.low3(),
            dst.bit3(),
            src,
            1,
        )?;
        self.push_u8(imm);
        Ok(())
    }
    pub fn pinsrw(&mut self, dst: VecReg, src: GprRm, imm: u8) -> Result<(), EncodeError> {
        check_legacy_vec_reg(dst)?;
        self.emit_gpr_rm(
            GprOp::new(true, false, &[0x0F, 0xC4]),
            dst.low3(),
            dst.bit3(),
            src,
            1,
        )?;
        self.push_u8(imm);
        Ok(())
    }
    pub fn pinsrd(&mut self, dst: VecReg, src: GprRm, imm: u8) -> Result<(), EncodeError> {
        check_legacy_vec_reg(dst)?;
        self.emit_gpr_rm(
            GprOp::new(true, false, &[0x0F, 0x3A, 0x22]),
            dst.low3(),
            dst.bit3(),
            src,
            1,
        )?;
        self.push_u8(imm);
        Ok(())
    }
    pub fn pinsrq(&mut self, dst: VecReg, src: GprRm, imm: u8) -> Result<(), EncodeError> {
        check_legacy_vec_reg(dst)?;
        self.emit_gpr_rm(
            GprOp::new(true, true, &[0x0F, 0x3A, 0x22]),
            dst.low3(),
            dst.bit3(),
            src,
            1,
        )?;
        self.push_u8(imm);
        Ok(())
    }
    pub fn pextrb(&mut self, dst: GprRm, src: VecReg, imm: u8) -> Result<(), EncodeError> {
        check_legacy_vec_reg(src)?;
        self.emit_gpr_rm(
            GprOp::new(true, false, &[0x0F, 0x3A, 0x14]),
            src.low3(),
            src.bit3(),
            dst,
            1,
        )?;
        self.push_u8(imm);
        Ok(())
    }
    pub fn pextrw(&mut self, dst: GprRm, src: VecReg, imm: u8) -> Result<(), EncodeError> {
        check_legacy_vec_reg(src)?;
        match dst {
            GprRm::Reg(r) => {
                // Baseline SSE2 form: `66 0F C5 /r ib` (`reg = r32`, `rm = xmm`).
                self.push_u8(0x66);
                self.emit_rex(false, r.high_bit(), false, src.bit3(), false);
                self.emit_raw(&[0x0F, 0xC5]);
                self.emit_modrm_reg(r.low3(), src.low3());
                self.push_u8(imm);
                Ok(())
            }
            GprRm::Mem(mem) => {
                // SSE4.1 memory store form: `66 0F 3A 15 /r ib` (`reg = xmm`, `rm = m16`).
                self.emit_gpr_rm(
                    GprOp::new(true, false, &[0x0F, 0x3A, 0x15]),
                    src.low3(),
                    src.bit3(),
                    GprRm::Mem(mem),
                    1,
                )?;
                self.push_u8(imm);
                Ok(())
            }
        }
    }
    pub fn pextrd(&mut self, dst: GprRm, src: VecReg, imm: u8) -> Result<(), EncodeError> {
        check_legacy_vec_reg(src)?;
        self.emit_gpr_rm(
            GprOp::new(true, false, &[0x0F, 0x3A, 0x16]),
            src.low3(),
            src.bit3(),
            dst,
            1,
        )?;
        self.push_u8(imm);
        Ok(())
    }
    pub fn pextrq(&mut self, dst: GprRm, src: VecReg, imm: u8) -> Result<(), EncodeError> {
        check_legacy_vec_reg(src)?;
        self.emit_gpr_rm(
            GprOp::new(true, true, &[0x0F, 0x3A, 0x16]),
            src.low3(),
            src.bit3(),
            dst,
            1,
        )?;
        self.push_u8(imm);
        Ok(())
    }
    pub fn psadbw(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xF6], dst, src, None)
    }
    pub fn shufps(&mut self, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0xC6], dst, src, Some(imm))
    }
    pub fn shufpd(&mut self, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xC6], dst, src, Some(imm))
    }
    pub fn cmpps(&mut self, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0xC2], dst, src, Some(imm))
    }
    pub fn cmppd(&mut self, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0xC2], dst, src, Some(imm))
    }
    pub fn movddup(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF2), false, &[0x0F, 0x12], dst, src, None)
    }
    pub fn movsldup(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF3), false, &[0x0F, 0x12], dst, src, None)
    }
    pub fn movshdup(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0xF3), false, &[0x0F, 0x16], dst, src, None)
    }
    pub fn movlhps(&mut self, dst: VecReg, src: VecReg) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x16], dst, VecRm::Reg(src), None)
    }
    pub fn movhlps(&mut self, dst: VecReg, src: VecReg) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(None, false, &[0x0F, 0x12], dst, VecRm::Reg(src), None)
    }
    pub fn blendps(&mut self, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x3A, 0x0C], dst, src, Some(imm))
    }
    pub fn blendpd(&mut self, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x3A, 0x0D], dst, src, Some(imm))
    }

    // =========================================================================
    // VEX AVX / AVX2 / FMA Instructions
    // =========================================================================

    fn vex_vec_op(
        &mut self,
        width: VecWidth,
        op: VexVecOp,
        reg: VecReg,
        vvvv: VecReg,
        rm: VecRm,
        imm: Option<u8>,
    ) -> Result<(), EncodeError> {
        let l = vex_l(width)?;
        self.emit_vex_vec_rm(
            VexSpec {
                map: op.map,
                pp: op.pp,
                l,
                w: op.w,
                opcode: op.opcode,
            },
            reg,
            vvvv,
            rm,
            imm,
        )
    }

    pub fn vmovdqa_rm(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 1, w: false, opcode: 0x6F },
            dst,
            VecReg::XMM0,
            src,
            None,
        )
    }
    pub fn vmovdqa_mr(
        &mut self,
        width: VecWidth,
        dst: Mem,
        src: VecReg,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 1, w: false, opcode: 0x7F },
            src,
            VecReg::XMM0,
            VecRm::Mem(dst),
            None,
        )
    }
    pub fn vmovdqu_rm(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 2, w: false, opcode: 0x6F },
            dst,
            VecReg::XMM0,
            src,
            None,
        )
    }
    pub fn vmovdqu_mr(
        &mut self,
        width: VecWidth,
        dst: Mem,
        src: VecReg,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 2, w: false, opcode: 0x7F },
            src,
            VecReg::XMM0,
            VecRm::Mem(dst),
            None,
        )
    }
    pub fn vmovaps_rm(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 0, w: false, opcode: 0x28 },
            dst,
            VecReg::XMM0,
            src,
            None,
        )
    }
    pub fn vmovaps_mr(
        &mut self,
        width: VecWidth,
        dst: Mem,
        src: VecReg,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 0, w: false, opcode: 0x29 },
            src,
            VecReg::XMM0,
            VecRm::Mem(dst),
            None,
        )
    }
    pub fn vmovups_rm(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 0, w: false, opcode: 0x10 },
            dst,
            VecReg::XMM0,
            src,
            None,
        )
    }
    pub fn vmovups_mr(
        &mut self,
        width: VecWidth,
        dst: Mem,
        src: VecReg,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 0, w: false, opcode: 0x11 },
            src,
            VecReg::XMM0,
            VecRm::Mem(dst),
            None,
        )
    }

    pub fn vpaddb(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xFC }, dst, src1, src2, None)
    }
    pub fn vpaddw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xFD }, dst, src1, src2, None)
    }
    pub fn vpaddd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xFE }, dst, src1, src2, None)
    }
    pub fn vpaddq(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xD4 }, dst, src1, src2, None)
    }
    pub fn vpsubb(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xF8 }, dst, src1, src2, None)
    }
    pub fn vpsubw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xF9 }, dst, src1, src2, None)
    }
    pub fn vpsubd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xFA }, dst, src1, src2, None)
    }
    pub fn vpsubq(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xFB }, dst, src1, src2, None)
    }
    pub fn vpaddsb(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xEC }, dst, src1, src2, None)
    }
    pub fn vpaddsw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xED }, dst, src1, src2, None)
    }
    pub fn vpaddusb(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xDC }, dst, src1, src2, None)
    }
    pub fn vpaddusw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xDD }, dst, src1, src2, None)
    }
    pub fn vpsubsb(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xE8 }, dst, src1, src2, None)
    }
    pub fn vpsubsw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xE9 }, dst, src1, src2, None)
    }
    pub fn vpsubusb(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xD8 }, dst, src1, src2, None)
    }
    pub fn vpsubusw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xD9 }, dst, src1, src2, None)
    }
    pub fn vpmullw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xD5 }, dst, src1, src2, None)
    }
    pub fn vpmulhuw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xE4 }, dst, src1, src2, None)
    }
    pub fn vpmulhw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xE5 }, dst, src1, src2, None)
    }
    pub fn vpmulld(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x40 }, dst, src1, src2, None)
    }
    pub fn vpmuludq(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xF4 }, dst, src1, src2, None)
    }
    // AVX2 variable per-lane packed shifts
    pub fn vpsllvd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecReg,
        counts: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x47 }, dst, src, counts, None)
    }
    pub fn vpsllvq(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecReg,
        counts: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 2, pp: 1, w: true, opcode: 0x47 }, dst, src, counts, None)
    }
    pub fn vpsrlvd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecReg,
        counts: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x45 }, dst, src, counts, None)
    }
    pub fn vpsrlvq(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecReg,
        counts: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 2, pp: 1, w: true, opcode: 0x45 }, dst, src, counts, None)
    }
    pub fn vpsravd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecReg,
        counts: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x46 }, dst, src, counts, None)
    }
    // VEX uniform packed shifts (reg/mem count)
    pub fn vpsllw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecReg,
        count: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xF1 }, dst, src, count, None)
    }
    pub fn vpslld(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecReg,
        count: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xF2 }, dst, src, count, None)
    }
    pub fn vpsllq(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecReg,
        count: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xF3 }, dst, src, count, None)
    }
    pub fn vpsrlw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecReg,
        count: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xD1 }, dst, src, count, None)
    }
    pub fn vpsrld(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecReg,
        count: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xD2 }, dst, src, count, None)
    }
    pub fn vpsrlq(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecReg,
        count: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xD3 }, dst, src, count, None)
    }
    pub fn vpsraw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecReg,
        count: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xE1 }, dst, src, count, None)
    }
    pub fn vpsrad(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecReg,
        count: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xE2 }, dst, src, count, None)
    }
    // VEX immediate packed shifts (Op/En VMI: VEX.vvvv = dst, ModRM.reg = /ext, ModRM.rm = src)
    fn emit_vex_shift_imm(
        &mut self,
        width: VecWidth,
        opcode: u8,
        ext: u8,
        dst: VecReg,
        src: VecReg,
        imm: u8,
    ) -> Result<(), EncodeError> {
        let l = vex_l(width)?;
        check_legacy_vec_reg(dst)?;
        check_legacy_vec_reg(src)?;
        let spec = VexSpec {
            map: 1,
            pp: 1,
            l,
            w: false,
            opcode,
        };
        self.emit_vex_prefix(spec, false, false, src.bit3(), dst.enc());
        self.push_u8(opcode);
        self.emit_modrm_reg(ext, src.low3());
        self.push_u8(imm);
        Ok(())
    }
    pub fn vpsllw_imm(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecReg,
        imm: u8,
    ) -> Result<(), EncodeError> {
        self.emit_vex_shift_imm(width, 0x71, 6, dst, src, imm)
    }
    pub fn vpslld_imm(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecReg,
        imm: u8,
    ) -> Result<(), EncodeError> {
        self.emit_vex_shift_imm(width, 0x72, 6, dst, src, imm)
    }
    pub fn vpsllq_imm(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecReg,
        imm: u8,
    ) -> Result<(), EncodeError> {
        self.emit_vex_shift_imm(width, 0x73, 6, dst, src, imm)
    }
    pub fn vpsrlw_imm(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecReg,
        imm: u8,
    ) -> Result<(), EncodeError> {
        self.emit_vex_shift_imm(width, 0x71, 2, dst, src, imm)
    }
    pub fn vpsrld_imm(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecReg,
        imm: u8,
    ) -> Result<(), EncodeError> {
        self.emit_vex_shift_imm(width, 0x72, 2, dst, src, imm)
    }
    pub fn vpsrlq_imm(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecReg,
        imm: u8,
    ) -> Result<(), EncodeError> {
        self.emit_vex_shift_imm(width, 0x73, 2, dst, src, imm)
    }
    pub fn vpsraw_imm(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecReg,
        imm: u8,
    ) -> Result<(), EncodeError> {
        self.emit_vex_shift_imm(width, 0x71, 4, dst, src, imm)
    }
    pub fn vpsrad_imm(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecReg,
        imm: u8,
    ) -> Result<(), EncodeError> {
        self.emit_vex_shift_imm(width, 0x72, 4, dst, src, imm)
    }
    pub fn vpsrldq_imm(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecReg,
        imm: u8,
    ) -> Result<(), EncodeError> {
        self.emit_vex_shift_imm(width, 0x73, 3, dst, src, imm)
    }
    pub fn vpslldq_imm(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecReg,
        imm: u8,
    ) -> Result<(), EncodeError> {
        self.emit_vex_shift_imm(width, 0x73, 7, dst, src, imm)
    }
    // VEX integer packed min/max
    pub fn vpminsb(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x38 }, dst, src1, src2, None)
    }
    pub fn vpminsw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xEA }, dst, src1, src2, None)
    }
    pub fn vpminsd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x39 }, dst, src1, src2, None)
    }
    pub fn vpminub(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xDA }, dst, src1, src2, None)
    }
    pub fn vpminuw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x3A }, dst, src1, src2, None)
    }
    pub fn vpminud(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x3B }, dst, src1, src2, None)
    }
    pub fn vpmaxsb(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x3C }, dst, src1, src2, None)
    }
    pub fn vpmaxsw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xEE }, dst, src1, src2, None)
    }
    pub fn vpmaxsd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x3D }, dst, src1, src2, None)
    }
    pub fn vpmaxub(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xDE }, dst, src1, src2, None)
    }
    pub fn vpmaxuw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x3E }, dst, src1, src2, None)
    }
    pub fn vpmaxud(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x3F }, dst, src1, src2, None)
    }
    pub fn vpand(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xDB }, dst, src1, src2, None)
    }
    pub fn vpor(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xEB }, dst, src1, src2, None)
    }
    pub fn vpxor(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xEF }, dst, src1, src2, None)
    }
    pub fn vpandn(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xDF }, dst, src1, src2, None)
    }
    pub fn vpcmpeqb(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0x74 }, dst, src1, src2, None)
    }
    pub fn vpcmpeqw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0x75 }, dst, src1, src2, None)
    }
    pub fn vpcmpeqd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0x76 }, dst, src1, src2, None)
    }
    pub fn vpcmpeqq(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x29 }, dst, src1, src2, None)
    }
    pub fn vpcmpgtb(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0x64 }, dst, src1, src2, None)
    }
    pub fn vpcmpgtw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0x65 }, dst, src1, src2, None)
    }
    pub fn vpcmpgtd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0x66 }, dst, src1, src2, None)
    }
    pub fn vpcmpgtq(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x37 }, dst, src1, src2, None)
    }
    pub fn vpshufb(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x00 }, dst, src1, src2, None)
    }
    pub fn vpshufd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 1, w: false, opcode: 0x70 },
            dst,
            VecReg::XMM0,
            src,
            Some(imm),
        )
    }
    pub fn vpshuflw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 3, w: false, opcode: 0x70 },
            dst,
            VecReg::XMM0,
            src,
            Some(imm),
        )
    }
    pub fn vpshufhw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 2, w: false, opcode: 0x70 },
            dst,
            VecReg::XMM0,
            src,
            Some(imm),
        )
    }
    pub fn vmovddup(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 3, w: false, opcode: 0x12 },
            dst,
            VecReg::XMM0,
            src,
            None,
        )
    }
    pub fn vmovsldup(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 2, w: false, opcode: 0x12 },
            dst,
            VecReg::XMM0,
            src,
            None,
        )
    }
    pub fn vmovshdup(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 2, w: false, opcode: 0x16 },
            dst,
            VecReg::XMM0,
            src,
            None,
        )
    }
    pub fn vshufps(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 0, w: false, opcode: 0xC6 },
            dst,
            src1,
            src2,
            Some(imm),
        )
    }
    pub fn vshufpd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 1, w: false, opcode: 0xC6 },
            dst,
            src1,
            src2,
            Some(imm),
        )
    }
    pub fn vcmpps(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 0, w: false, opcode: 0xC2 },
            dst,
            src1,
            src2,
            Some(imm),
        )
    }
    pub fn vcmppd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 1, w: false, opcode: 0xC2 },
            dst,
            src1,
            src2,
            Some(imm),
        )
    }
    pub fn vpunpcklbw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 1, w: false, opcode: 0x60 },
            dst,
            src1,
            src2,
            None,
        )
    }
    pub fn vpunpcklwd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 1, w: false, opcode: 0x61 },
            dst,
            src1,
            src2,
            None,
        )
    }
    pub fn vpunpckldq(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 1, w: false, opcode: 0x62 },
            dst,
            src1,
            src2,
            None,
        )
    }
    pub fn vpunpcklqdq(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 1, w: false, opcode: 0x6C },
            dst,
            src1,
            src2,
            None,
        )
    }
    pub fn vpunpckhbw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 1, w: false, opcode: 0x68 },
            dst,
            src1,
            src2,
            None,
        )
    }
    pub fn vpunpckhwd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 1, w: false, opcode: 0x69 },
            dst,
            src1,
            src2,
            None,
        )
    }
    pub fn vpunpckhdq(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 1, w: false, opcode: 0x6A },
            dst,
            src1,
            src2,
            None,
        )
    }
    pub fn vpunpckhqdq(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 1, pp: 1, w: false, opcode: 0x6D },
            dst,
            src1,
            src2,
            None,
        )
    }
    pub fn vmovlhps(
        &mut self,
        dst: VecReg,
        src1: VecReg,
        src2: VecReg,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            VecWidth::V128,
            VexVecOp { map: 1, pp: 0, w: false, opcode: 0x16 },
            dst,
            src1,
            VecRm::Reg(src2),
            None,
        )
    }
    pub fn vmovhlps(
        &mut self,
        dst: VecReg,
        src1: VecReg,
        src2: VecReg,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            VecWidth::V128,
            VexVecOp { map: 1, pp: 0, w: false, opcode: 0x12 },
            dst,
            src1,
            VecRm::Reg(src2),
            None,
        )
    }
    pub fn vpblendw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 3, pp: 1, w: false, opcode: 0x0E },
            dst,
            src1,
            src2,
            Some(imm),
        )
    }
    pub fn vpermq(&mut self, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.vex_vec_op(
            VecWidth::V256,
            VexVecOp { map: 3, pp: 1, w: true, opcode: 0x00 },
            dst,
            VecReg::XMM0,
            src,
            Some(imm),
        )
    }
    pub fn vpermd(&mut self, dst: VecReg, idx: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.vex_vec_op(VecWidth::V256, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x36 }, dst, idx, src, None)
    }
    pub fn vpermps(&mut self, dst: VecReg, idx: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.vex_vec_op(VecWidth::V256, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x16 }, dst, idx, src, None)
    }
    pub fn vpermpd(&mut self, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.vex_vec_op(
            VecWidth::V256,
            VexVecOp { map: 3, pp: 1, w: true, opcode: 0x01 },
            dst,
            VecReg::XMM0,
            src,
            Some(imm),
        )
    }
    pub fn vperm2i128(
        &mut self,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(VecWidth::V256, VexVecOp { map: 3, pp: 1, w: false, opcode: 0x46 }, dst, src1, src2, Some(imm))
    }
    pub fn vperm2f128(
        &mut self,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(VecWidth::V256, VexVecOp { map: 3, pp: 1, w: false, opcode: 0x06 }, dst, src1, src2, Some(imm))
    }
    pub fn vpblendd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 3, pp: 1, w: false, opcode: 0x02 }, dst, src1, src2, Some(imm))
    }
    pub fn vpbroadcastb(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x78 }, dst, VecReg::XMM0, src, None)
    }
    pub fn vpbroadcastw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x79 }, dst, VecReg::XMM0, src, None)
    }
    pub fn vpbroadcastd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x58 }, dst, VecReg::XMM0, src, None)
    }
    pub fn vpbroadcastq(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x59 }, dst, VecReg::XMM0, src, None)
    }
    pub fn vbroadcastss(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x18 }, dst, VecReg::XMM0, src, None)
    }
    pub fn vbroadcastsd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.vex_vec_op(VecWidth::V256, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x19 }, dst, VecReg::XMM0, src, None)
    }
    pub fn vpmovmskb(
        &mut self,
        width: VecWidth,
        dst: Gpr,
        src: VecReg,
    ) -> Result<(), EncodeError> {
        let l = vex_l(width)?;
        check_legacy_vec_reg(src)?;
        let spec = VexSpec {
            map: 1,
            pp: 1,
            l,
            w: false,
            opcode: 0xD7,
        };
        self.emit_vex_prefix(spec, dst.high_bit(), false, src.bit3(), 0);
        self.push_u8(spec.opcode);
        self.emit_modrm_reg(dst.low3(), src.low3());
        Ok(())
    }
    pub fn vmovmskps(
        &mut self,
        width: VecWidth,
        dst: Gpr,
        src: VecReg,
    ) -> Result<(), EncodeError> {
        let l = vex_l(width)?;
        check_legacy_vec_reg(src)?;
        let spec = VexSpec {
            map: 1,
            pp: 0,
            l,
            w: false,
            opcode: 0x50,
        };
        self.emit_vex_prefix(spec, dst.high_bit(), false, src.bit3(), 0);
        self.push_u8(spec.opcode);
        self.emit_modrm_reg(dst.low3(), src.low3());
        Ok(())
    }
    pub fn vmovmskpd(
        &mut self,
        width: VecWidth,
        dst: Gpr,
        src: VecReg,
    ) -> Result<(), EncodeError> {
        let l = vex_l(width)?;
        check_legacy_vec_reg(src)?;
        let spec = VexSpec {
            map: 1,
            pp: 1,
            l,
            w: false,
            opcode: 0x50,
        };
        self.emit_vex_prefix(spec, dst.high_bit(), false, src.bit3(), 0);
        self.push_u8(spec.opcode);
        self.emit_modrm_reg(dst.low3(), src.low3());
        Ok(())
    }
    pub fn vpmaddwd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xF5 }, dst, src1, src2, None)
    }
    pub fn vpmaddubsw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x04 }, dst, src1, src2, None)
    }
    pub fn vpacksswb(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0x63 }, dst, src1, src2, None)
    }
    pub fn vpackuswb(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0x67 }, dst, src1, src2, None)
    }
    pub fn vpackssdw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0x6B }, dst, src1, src2, None)
    }
    pub fn vpackusdw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 2, pp: 1, w: false, opcode: 0x2B }, dst, src1, src2, None)
    }
    /// VEX/EVEX `vpclmulqdq {xmm,ymm,zmm}, {xmm,ymm,zmm}, {xmm,ymm,zmm}/m, imm8` (`66 0F 3A 44 /r ib`).
    pub fn vpclmulqdq(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        let needs_evex = width == VecWidth::V512
            || dst.enc() >= 16
            || src1.enc() >= 16
            || matches!(src2, VecRm::Reg(r) if r.enc() >= 16);
        if needs_evex {
            let spec = EvexSpec {
                mm: 3,
                pp: 1,
                w: false,
                opcode: 0x44,
                tuple: TupleType::FullMem,
                allow_broadcast: false,
                allow_rounding: false,
                is_store: false,
            };
            self.emit_evex_vec_rm(spec, EvexConfig::new(width), dst, src1, src2, Some(imm))
        } else {
            self.vex_vec_op(
                width,
                VexVecOp {
                    map: 3,
                    pp: 1,
                    w: false,
                    opcode: 0x44,
                },
                dst,
                src1,
                src2,
                Some(imm),
            )
        }
    }
    pub fn vpsadbw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0xF6 }, dst, src1, src2, None)
    }
    pub fn vpalignr(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 3, pp: 1, w: false, opcode: 0x0F }, dst, src1, src2, Some(imm))
    }
    pub fn vaddps(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 0, w: false, opcode: 0x58 }, dst, src1, src2, None)
    }
    pub fn vaddpd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0x58 }, dst, src1, src2, None)
    }
    pub fn vsubps(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 0, w: false, opcode: 0x5C }, dst, src1, src2, None)
    }
    pub fn vsubpd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0x5C }, dst, src1, src2, None)
    }
    pub fn vmulps(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 0, w: false, opcode: 0x59 }, dst, src1, src2, None)
    }
    pub fn vmulpd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0x59 }, dst, src1, src2, None)
    }
    pub fn vdivps(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 0, w: false, opcode: 0x5E }, dst, src1, src2, None)
    }
    pub fn vdivpd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0x5E }, dst, src1, src2, None)
    }
    pub fn vandps(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 0, w: false, opcode: 0x54 }, dst, src1, src2, None)
    }
    pub fn vandnps(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 0, w: false, opcode: 0x55 }, dst, src1, src2, None)
    }
    pub fn vorps(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 0, w: false, opcode: 0x56 }, dst, src1, src2, None)
    }
    pub fn vxorps(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 0, w: false, opcode: 0x57 }, dst, src1, src2, None)
    }
    pub fn vsqrtps(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 0, w: false, opcode: 0x51 }, dst, VecReg::XMM0, src, None)
    }
    pub fn vsqrtpd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(width, VexVecOp { map: 1, pp: 1, w: false, opcode: 0x51 }, dst, VecReg::XMM0, src, None)
    }
    /// Generic FMA3 encoder (`VEX.{128,256}.66.0F38.W{0,1} opcode /r`).
    pub fn vex_fma3(
        &mut self,
        width: VecWidth,
        opcode: u8,
        double: bool,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(
            width,
            VexVecOp { map: 2, pp: 1, w: double, opcode },
            dst,
            src1,
            src2,
            None,
        )
    }
    /// AMD FMA4 4-operand register instruction (`VEX.<width>.66.0F3A.W0 <opcode> /r /is4`).
    pub fn vex_fma4_reg(
        &mut self,
        width: VecWidth,
        opcode: u8,
        dst: VecReg,
        src1: VecReg,
        src2: VecReg,
        src3: VecReg,
    ) -> Result<(), EncodeError> {
        if src3.0 >= 16 {
            return Err(EncodeError::VecRegRequiresEvex { reg: src3 });
        }
        self.vex_vec_op(
            width,
            VexVecOp { map: 3, pp: 1, w: false, opcode },
            dst,
            src1,
            VecRm::Reg(src2),
            Some((src3.0 & 0x0F) << 4),
        )
    }
    pub fn vfmadd132ss(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(VecWidth::V128, 0x99, false, dst, src1, src2)
    }
    pub fn vfmadd213ss(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(VecWidth::V128, 0xA9, false, dst, src1, src2)
    }
    pub fn vfmadd231ss(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(VecWidth::V128, 0xB9, false, dst, src1, src2)
    }
    pub fn vfmadd132sd(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(VecWidth::V128, 0x99, true, dst, src1, src2)
    }
    pub fn vfmadd213sd(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(VecWidth::V128, 0xA9, true, dst, src1, src2)
    }
    pub fn vfmadd231sd(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(VecWidth::V128, 0xB9, true, dst, src1, src2)
    }
    pub fn vfmadd132ps(&mut self, width: VecWidth, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(width, 0x98, false, dst, src1, src2)
    }
    pub fn vfmadd213ps(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_fma3(width, 0xA8, false, dst, src1, src2)
    }
    pub fn vfmadd231ps(&mut self, width: VecWidth, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(width, 0xB8, false, dst, src1, src2)
    }
    pub fn vfmadd132pd(&mut self, width: VecWidth, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(width, 0x98, true, dst, src1, src2)
    }
    pub fn vfmadd213pd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        self.vex_fma3(width, 0xA8, true, dst, src1, src2)
    }
    pub fn vfmadd231pd(&mut self, width: VecWidth, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(width, 0xB8, true, dst, src1, src2)
    }
    pub fn vfmsub132ss(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(VecWidth::V128, 0x9B, false, dst, src1, src2)
    }
    pub fn vfmsub213ss(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(VecWidth::V128, 0xAB, false, dst, src1, src2)
    }
    pub fn vfmsub231ss(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(VecWidth::V128, 0xBB, false, dst, src1, src2)
    }
    pub fn vfmsub132sd(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(VecWidth::V128, 0x9B, true, dst, src1, src2)
    }
    pub fn vfmsub213sd(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(VecWidth::V128, 0xAB, true, dst, src1, src2)
    }
    pub fn vfmsub231sd(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(VecWidth::V128, 0xBB, true, dst, src1, src2)
    }
    pub fn vfmsub132ps(&mut self, width: VecWidth, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(width, 0x9A, false, dst, src1, src2)
    }
    pub fn vfmsub213ps(&mut self, width: VecWidth, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(width, 0xAA, false, dst, src1, src2)
    }
    pub fn vfmsub231ps(&mut self, width: VecWidth, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(width, 0xBA, false, dst, src1, src2)
    }
    pub fn vfmsub132pd(&mut self, width: VecWidth, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(width, 0x9A, true, dst, src1, src2)
    }
    pub fn vfmsub213pd(&mut self, width: VecWidth, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(width, 0xAA, true, dst, src1, src2)
    }
    pub fn vfmsub231pd(&mut self, width: VecWidth, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(width, 0xBA, true, dst, src1, src2)
    }
    pub fn vfnmadd132ss(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(VecWidth::V128, 0x9D, false, dst, src1, src2)
    }
    pub fn vfnmadd213ss(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(VecWidth::V128, 0xAD, false, dst, src1, src2)
    }
    pub fn vfnmadd231ss(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(VecWidth::V128, 0xBD, false, dst, src1, src2)
    }
    pub fn vfnmadd132sd(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(VecWidth::V128, 0x9D, true, dst, src1, src2)
    }
    pub fn vfnmadd213sd(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(VecWidth::V128, 0xAD, true, dst, src1, src2)
    }
    pub fn vfnmadd231sd(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(VecWidth::V128, 0xBD, true, dst, src1, src2)
    }
    pub fn vfnmadd132ps(&mut self, width: VecWidth, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(width, 0x9C, false, dst, src1, src2)
    }
    pub fn vfnmadd213ps(&mut self, width: VecWidth, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(width, 0xAC, false, dst, src1, src2)
    }
    pub fn vfnmadd231ps(&mut self, width: VecWidth, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(width, 0xBC, false, dst, src1, src2)
    }
    pub fn vfnmadd132pd(&mut self, width: VecWidth, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(width, 0x9C, true, dst, src1, src2)
    }
    pub fn vfnmadd213pd(&mut self, width: VecWidth, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(width, 0xAC, true, dst, src1, src2)
    }
    pub fn vfnmadd231pd(&mut self, width: VecWidth, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(width, 0xBC, true, dst, src1, src2)
    }
    pub fn vfnmsub132ss(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(VecWidth::V128, 0x9F, false, dst, src1, src2)
    }
    pub fn vfnmsub213ss(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(VecWidth::V128, 0xAF, false, dst, src1, src2)
    }
    pub fn vfnmsub231ss(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(VecWidth::V128, 0xBF, false, dst, src1, src2)
    }
    pub fn vfnmsub132sd(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(VecWidth::V128, 0x9F, true, dst, src1, src2)
    }
    pub fn vfnmsub213sd(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(VecWidth::V128, 0xAF, true, dst, src1, src2)
    }
    pub fn vfnmsub231sd(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(VecWidth::V128, 0xBF, true, dst, src1, src2)
    }
    pub fn vfnmsub132ps(&mut self, width: VecWidth, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(width, 0x9E, false, dst, src1, src2)
    }
    pub fn vfnmsub213ps(&mut self, width: VecWidth, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(width, 0xAE, false, dst, src1, src2)
    }
    pub fn vfnmsub231ps(&mut self, width: VecWidth, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(width, 0xBE, false, dst, src1, src2)
    }
    pub fn vfnmsub132pd(&mut self, width: VecWidth, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(width, 0x9E, true, dst, src1, src2)
    }
    pub fn vfnmsub213pd(&mut self, width: VecWidth, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(width, 0xAE, true, dst, src1, src2)
    }
    pub fn vfnmsub231pd(&mut self, width: VecWidth, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.vex_fma3(width, 0xBE, true, dst, src1, src2)
    }
    pub fn vextracti128(&mut self, dst: VecRm, src: VecReg, imm: u8) -> Result<(), EncodeError> {
        self.vex_vec_op(
            VecWidth::V256,
            VexVecOp { map: 3, pp: 1, w: false, opcode: 0x39 },
            src,
            VecReg::XMM0,
            dst,
            Some(imm),
        )
    }
    pub fn vinserti128(
        &mut self,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(VecWidth::V256, VexVecOp { map: 3, pp: 1, w: false, opcode: 0x38 }, dst, src1, src2, Some(imm))
    }
    pub fn vextractf128(&mut self, dst: VecRm, src: VecReg, imm: u8) -> Result<(), EncodeError> {
        self.vex_vec_op(
            VecWidth::V256,
            VexVecOp { map: 3, pp: 1, w: false, opcode: 0x19 },
            src,
            VecReg::XMM0,
            dst,
            Some(imm),
        )
    }
    pub fn vinsertf128(
        &mut self,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        self.vex_vec_op(VecWidth::V256, VexVecOp { map: 3, pp: 1, w: false, opcode: 0x18 }, dst, src1, src2, Some(imm))
    }

    // =========================================================================
    // EVEX AVX-512 Instructions & Opmask Instructions
    // =========================================================================

    /// AVX-512F `vextracti32x4 xmm/m128, zmm, imm8` (`EVEX.512.66.0F3A.W0 39 /r ib`).
    pub fn evex_vextracti32x4(
        &mut self,
        cfg: EvexConfig,
        dst: VecRm,
        src: VecReg,
        imm: u8,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 3,
            pp: 1,
            w: false,
            opcode: 0x39,
            tuple: TupleType::Tuple4 { elem_bytes: 4 },
            allow_broadcast: false,
            allow_rounding: false,
            is_store: matches!(dst, VecRm::Mem(_)),
        };
        self.emit_evex_vec_rm(spec, cfg, src, VecReg::XMM0, dst, Some(imm))
    }

    /// AVX-512F `vinserti32x4 zmm, zmm, xmm/m128, imm8` (`EVEX.512.66.0F3A.W0 38 /r ib`).
    pub fn evex_vinserti32x4(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 3,
            pp: 1,
            w: false,
            opcode: 0x38,
            tuple: TupleType::Tuple4 { elem_bytes: 4 },
            allow_broadcast: false,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, src1, src2, Some(imm))
    }

    /// `vmovdqu8 zmm/ymm/xmm {k}{z}, m` (`EVEX.{128,256,512}.F2.0F.W0 6F /r`, AVX-512BW).
    pub fn evex_vmovdqu8_rm(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 1,
            pp: 3, // F2
            w: false,
            opcode: 0x6F,
            tuple: TupleType::FullMem,
            allow_broadcast: false,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, VecReg::XMM0, src, None)
    }

    /// `vmovdqu8 m {k}, zmm/ymm/xmm` (`EVEX.{128,256,512}.F2.0F.W0 7F /r`, AVX-512BW).
    pub fn evex_vmovdqu8_mr(
        &mut self,
        cfg: EvexConfig,
        dst: Mem,
        src: VecReg,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 1,
            pp: 3, // F2
            w: false,
            opcode: 0x7F,
            tuple: TupleType::FullMem,
            allow_broadcast: false,
            allow_rounding: false,
            is_store: true,
        };
        self.emit_evex_vec_rm(spec, cfg, src, VecReg::XMM0, VecRm::Mem(dst), None)
    }

    /// `vmovdqu16 zmm/ymm/xmm {k}{z}, m` (`EVEX.{128,256,512}.F2.0F.W1 6F /r`, AVX-512BW).
    pub fn evex_vmovdqu16_rm(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 1,
            pp: 3, // F2
            w: true,
            opcode: 0x6F,
            tuple: TupleType::FullMem,
            allow_broadcast: false,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, VecReg::XMM0, src, None)
    }

    /// `vmovdqu16 m {k}, zmm/ymm/xmm` (`EVEX.{128,256,512}.F2.0F.W1 7F /r`, AVX-512BW).
    pub fn evex_vmovdqu16_mr(
        &mut self,
        cfg: EvexConfig,
        dst: Mem,
        src: VecReg,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 1,
            pp: 3, // F2
            w: true,
            opcode: 0x7F,
            tuple: TupleType::FullMem,
            allow_broadcast: false,
            allow_rounding: false,
            is_store: true,
        };
        self.emit_evex_vec_rm(spec, cfg, src, VecReg::XMM0, VecRm::Mem(dst), None)
    }

    pub fn evex_vmovdqu32_rm(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 1,
            pp: 2,
            w: false,
            opcode: 0x6F,
            tuple: TupleType::FullMem,
            allow_broadcast: false,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, VecReg::XMM0, src, None)
    }

    pub fn evex_vmovdqu32_mr(
        &mut self,
        cfg: EvexConfig,
        dst: Mem,
        src: VecReg,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 1,
            pp: 2,
            w: false,
            opcode: 0x7F,
            tuple: TupleType::FullMem,
            allow_broadcast: false,
            allow_rounding: false,
            is_store: true,
        };
        self.emit_evex_vec_rm(spec, cfg, src, VecReg::XMM0, VecRm::Mem(dst), None)
    }

    pub fn evex_vmovdqu64_rm(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 1,
            pp: 2,
            w: true,
            opcode: 0x6F,
            tuple: TupleType::FullMem,
            allow_broadcast: false,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, VecReg::XMM0, src, None)
    }

    pub fn evex_vmovdqu64_mr(
        &mut self,
        cfg: EvexConfig,
        dst: Mem,
        src: VecReg,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 1,
            pp: 2,
            w: true,
            opcode: 0x7F,
            tuple: TupleType::FullMem,
            allow_broadcast: false,
            allow_rounding: false,
            is_store: true,
        };
        self.emit_evex_vec_rm(spec, cfg, src, VecReg::XMM0, VecRm::Mem(dst), None)
    }

    pub fn evex_vmovdqa64_rm(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 1,
            pp: 1,
            w: true,
            opcode: 0x6F,
            tuple: TupleType::FullMem,
            allow_broadcast: false,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, VecReg::XMM0, src, None)
    }

    pub fn evex_vmovdqa64_mr(
        &mut self,
        cfg: EvexConfig,
        dst: Mem,
        src: VecReg,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 1,
            pp: 1,
            w: true,
            opcode: 0x7F,
            tuple: TupleType::FullMem,
            allow_broadcast: false,
            allow_rounding: false,
            is_store: true,
        };
        self.emit_evex_vec_rm(spec, cfg, src, VecReg::XMM0, VecRm::Mem(dst), None)
    }

    pub fn evex_vmovaps_rm(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 1,
            pp: 0,
            w: false,
            opcode: 0x28,
            tuple: TupleType::FullMem,
            allow_broadcast: false,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, VecReg::XMM0, src, None)
    }

    pub fn evex_vmovaps_mr(
        &mut self,
        cfg: EvexConfig,
        dst: Mem,
        src: VecReg,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 1,
            pp: 0,
            w: false,
            opcode: 0x29,
            tuple: TupleType::FullMem,
            allow_broadcast: false,
            allow_rounding: false,
            is_store: true,
        };
        self.emit_evex_vec_rm(spec, cfg, src, VecReg::XMM0, VecRm::Mem(dst), None)
    }

    pub fn evex_vpaddd(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 1,
            pp: 1,
            w: false,
            opcode: 0xFE,
            tuple: TupleType::Full { elem_bytes: 4 },
            allow_broadcast: true,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, src1, src2, None)
    }

    pub fn evex_vpaddq(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 1,
            pp: 1,
            w: true,
            opcode: 0xD4,
            tuple: TupleType::Full { elem_bytes: 8 },
            allow_broadcast: true,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, src1, src2, None)
    }

    pub fn evex_vaddps(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 1,
            pp: 0,
            w: false,
            opcode: 0x58,
            tuple: TupleType::Full { elem_bytes: 4 },
            allow_broadcast: true,
            allow_rounding: true,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, src1, src2, None)
    }

    pub fn evex_vaddpd(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 1,
            pp: 1,
            w: true,
            opcode: 0x58,
            tuple: TupleType::Full { elem_bytes: 8 },
            allow_broadcast: true,
            allow_rounding: true,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, src1, src2, None)
    }

    pub fn evex_vpopcntb(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 2,
            pp: 1,
            w: false,
            opcode: 0x54,
            tuple: TupleType::FullMem,
            allow_broadcast: false,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, VecReg::XMM0, src, None)
    }

    pub fn evex_vpopcntd(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 2,
            pp: 1,
            w: false,
            opcode: 0x55,
            tuple: TupleType::Full { elem_bytes: 4 },
            allow_broadcast: true,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, VecReg::XMM0, src, None)
    }

    pub fn evex_vpopcntq(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 2,
            pp: 1,
            w: true,
            opcode: 0x55,
            tuple: TupleType::Full { elem_bytes: 8 },
            allow_broadcast: true,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, VecReg::XMM0, src, None)
    }

    pub fn evex_vpermb(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        idx: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 2,
            pp: 1,
            w: false,
            opcode: 0x8D,
            tuple: TupleType::FullMem,
            allow_broadcast: false,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, idx, src, None)
    }

    pub fn evex_vpermw(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        idx: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 2,
            pp: 1,
            w: true,
            opcode: 0x8D,
            tuple: TupleType::FullMem,
            allow_broadcast: false,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, idx, src, None)
    }

    pub fn evex_vpermd(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        idx: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        if cfg.width == VecWidth::V128 {
            return Err(EncodeError::InvalidVecWidth {
                op: "vpermd",
                width: cfg.width,
            });
        }
        let spec = EvexSpec {
            mm: 2,
            pp: 1,
            w: false,
            opcode: 0x36,
            tuple: TupleType::Full { elem_bytes: 4 },
            allow_broadcast: true,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, idx, src, None)
    }

    pub fn evex_vpermq(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        idx: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        if cfg.width == VecWidth::V128 {
            return Err(EncodeError::InvalidVecWidth {
                op: "vpermq",
                width: cfg.width,
            });
        }
        let spec = EvexSpec {
            mm: 2,
            pp: 1,
            w: true,
            opcode: 0x36,
            tuple: TupleType::Full { elem_bytes: 8 },
            allow_broadcast: true,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, idx, src, None)
    }

    pub fn evex_vpermq_imm(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        src: VecRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        if cfg.width == VecWidth::V128 {
            return Err(EncodeError::InvalidVecWidth {
                op: "vpermq",
                width: cfg.width,
            });
        }
        let spec = EvexSpec {
            mm: 3,
            pp: 1,
            w: true,
            opcode: 0x00,
            tuple: TupleType::Full { elem_bytes: 8 },
            allow_broadcast: true,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, VecReg::XMM0, src, Some(imm))
    }

    pub fn evex_vpermi2d(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 2,
            pp: 1,
            w: false,
            opcode: 0x76,
            tuple: TupleType::Full { elem_bytes: 4 },
            allow_broadcast: true,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, src1, src2, None)
    }

    pub fn evex_vpermi2q(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 2,
            pp: 1,
            w: true,
            opcode: 0x76,
            tuple: TupleType::Full { elem_bytes: 8 },
            allow_broadcast: true,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, src1, src2, None)
    }

    pub fn evex_vpermi2w(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 2,
            pp: 1,
            w: true,
            opcode: 0x75,
            tuple: TupleType::FullMem,
            allow_broadcast: false,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, src1, src2, None)
    }

    pub fn evex_vpermi2b(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 2,
            pp: 1,
            w: false,
            opcode: 0x75,
            tuple: TupleType::FullMem,
            allow_broadcast: false,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, src1, src2, None)
    }

    pub fn evex_vpbroadcastd(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 2,
            pp: 1,
            w: false,
            opcode: 0x58,
            tuple: TupleType::Tuple1Scalar { elem_bytes: 4 },
            allow_broadcast: false,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, VecReg::XMM0, src, None)
    }

    /// EVEX `vpbroadcastd zmm/ymm/xmm {k}{z}, r32` (`EVEX.{128,256,512}.66.0F38.W0 7C /r`).
    pub fn evex_vpbroadcastd_gpr(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        src: Gpr,
    ) -> Result<(), EncodeError> {
        check_evex_vec_reg(dst)?;
        if cfg.mask.zeroing && cfg.mask.k == KReg::K0 {
            return Err(EncodeError::EvexZeroingWithoutMask);
        }
        if cfg.broadcast {
            return Err(EncodeError::InvalidEvexBroadcast);
        }
        if cfg.rounding.is_some() {
            return Err(EncodeError::InvalidEvexRounding);
        }
        let spec = EvexSpec {
            mm: 2,
            pp: 1,
            w: false,
            opcode: 0x7C,
            tuple: TupleType::Tuple1Scalar { elem_bytes: 4 },
            allow_broadcast: false,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_prefix(
            spec,
            EvexPrefixBits {
                r_bit: dst.bit3(),
                x_bit: false,
                b_bit: src.high_bit(),
                r_prime: dst.bit4(),
                vvvv_low4: 0,
                v_prime: false,
                mask: cfg.mask,
                ll: cfg.width.evex_ll(),
                b_flag: false,
            },
        );
        self.push_u8(spec.opcode);
        self.emit_modrm_reg(dst.low3(), src.low3());
        Ok(())
    }

    pub fn evex_vpternlogd(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 3,
            pp: 1,
            w: false,
            opcode: 0x25,
            tuple: TupleType::Full { elem_bytes: 4 },
            allow_broadcast: true,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, src1, src2, Some(imm))
    }

    pub fn evex_vpternlogq(
        &mut self,
        cfg: EvexConfig,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        let spec = EvexSpec {
            mm: 3,
            pp: 1,
            w: true,
            opcode: 0x25,
            tuple: TupleType::Full { elem_bytes: 8 },
            allow_broadcast: true,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_vec_rm(spec, cfg, dst, src1, src2, Some(imm))
    }

    // EVEX bitwise logical (AVX-512F)
    pub fn evex_vpandd(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: false, opcode: 0xDB, tuple: TupleType::Full { elem_bytes: 4 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpandq(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: true, opcode: 0xDB, tuple: TupleType::Full { elem_bytes: 8 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpandnd(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: false, opcode: 0xDF, tuple: TupleType::Full { elem_bytes: 4 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpandnq(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: true, opcode: 0xDF, tuple: TupleType::Full { elem_bytes: 8 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpord(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: false, opcode: 0xEB, tuple: TupleType::Full { elem_bytes: 4 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vporq(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: true, opcode: 0xEB, tuple: TupleType::Full { elem_bytes: 8 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpxord(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: false, opcode: 0xEF, tuple: TupleType::Full { elem_bytes: 4 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpxorq(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: true, opcode: 0xEF, tuple: TupleType::Full { elem_bytes: 8 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }

    // EVEX integer add/sub/mul/saturating/min/max (AVX-512F / BW / DQ)
    pub fn evex_vpaddb(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: false, opcode: 0xFC, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpaddw(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: false, opcode: 0xFD, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpsubb(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: false, opcode: 0xF8, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpsubw(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: false, opcode: 0xF9, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpsubd(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: false, opcode: 0xFA, tuple: TupleType::Full { elem_bytes: 4 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpsubq(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: true, opcode: 0xFB, tuple: TupleType::Full { elem_bytes: 8 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpaddsb(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: false, opcode: 0xEC, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpaddsw(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: false, opcode: 0xED, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpaddusb(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: false, opcode: 0xDC, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpaddusw(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: false, opcode: 0xDD, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpsubsb(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: false, opcode: 0xE8, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpsubsw(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: false, opcode: 0xE9, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpsubusb(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: false, opcode: 0xD8, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpsubusw(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: false, opcode: 0xD9, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpmullw(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: false, opcode: 0xD5, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpmulld(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: false, opcode: 0x40, tuple: TupleType::Full { elem_bytes: 4 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpmullq(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: true, opcode: 0x40, tuple: TupleType::Full { elem_bytes: 8 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpmuludq(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: true, opcode: 0xF4, tuple: TupleType::Full { elem_bytes: 8 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpminsb(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: false, opcode: 0x38, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpminsw(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: false, opcode: 0xEA, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpminsd(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: false, opcode: 0x39, tuple: TupleType::Full { elem_bytes: 4 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpminsq(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: true, opcode: 0x39, tuple: TupleType::Full { elem_bytes: 8 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpmaxsb(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: false, opcode: 0x3C, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpmaxsw(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: false, opcode: 0xEE, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpmaxsd(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: false, opcode: 0x3D, tuple: TupleType::Full { elem_bytes: 4 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpmaxsq(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: true, opcode: 0x3D, tuple: TupleType::Full { elem_bytes: 8 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpminub(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: false, opcode: 0xDA, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpminuw(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: false, opcode: 0x3A, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpminud(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: false, opcode: 0x3B, tuple: TupleType::Full { elem_bytes: 4 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpminuq(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: true, opcode: 0x3B, tuple: TupleType::Full { elem_bytes: 8 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpmaxub(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: false, opcode: 0xDE, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpmaxuw(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: false, opcode: 0x3E, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpmaxud(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: false, opcode: 0x3F, tuple: TupleType::Full { elem_bytes: 4 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vpmaxuq(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: true, opcode: 0x3F, tuple: TupleType::Full { elem_bytes: 8 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }

    // EVEX variable & immediate packed shifts (AVX-512F / BW)
    pub fn evex_vpsllvw(&mut self, cfg: EvexConfig, dst: VecReg, src: VecReg, counts: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: true, opcode: 0x12, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src, counts, None,
        )
    }
    pub fn evex_vpsrlvw(&mut self, cfg: EvexConfig, dst: VecReg, src: VecReg, counts: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: true, opcode: 0x10, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src, counts, None,
        )
    }
    pub fn evex_vpsravw(&mut self, cfg: EvexConfig, dst: VecReg, src: VecReg, counts: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: true, opcode: 0x11, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src, counts, None,
        )
    }
    pub fn evex_vpsllvd(&mut self, cfg: EvexConfig, dst: VecReg, src: VecReg, counts: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: false, opcode: 0x47, tuple: TupleType::Full { elem_bytes: 4 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src, counts, None,
        )
    }
    pub fn evex_vpsllvq(&mut self, cfg: EvexConfig, dst: VecReg, src: VecReg, counts: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: true, opcode: 0x47, tuple: TupleType::Full { elem_bytes: 8 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src, counts, None,
        )
    }
    pub fn evex_vpsrlvd(&mut self, cfg: EvexConfig, dst: VecReg, src: VecReg, counts: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: false, opcode: 0x45, tuple: TupleType::Full { elem_bytes: 4 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src, counts, None,
        )
    }
    pub fn evex_vpsrlvq(&mut self, cfg: EvexConfig, dst: VecReg, src: VecReg, counts: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: true, opcode: 0x45, tuple: TupleType::Full { elem_bytes: 8 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src, counts, None,
        )
    }
    pub fn evex_vpsravd(&mut self, cfg: EvexConfig, dst: VecReg, src: VecReg, counts: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: false, opcode: 0x46, tuple: TupleType::Full { elem_bytes: 4 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src, counts, None,
        )
    }
    pub fn evex_vpsravq(&mut self, cfg: EvexConfig, dst: VecReg, src: VecReg, counts: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: true, opcode: 0x46, tuple: TupleType::Full { elem_bytes: 8 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src, counts, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_evex_shift_imm(
        &mut self,
        cfg: EvexConfig,
        w: bool,
        opcode: u8,
        ext: u8,
        tuple: TupleType,
        allow_broadcast: bool,
        dst: VecReg,
        src: VecRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        // Op/En VMI: `EVEX.vvvv = dst`, `ModRM.reg = /ext` (bits 0..2, no R/R'), `ModRM.rm = src`.
        self.emit_evex_vec_rm(
            EvexSpec {
                mm: 1,
                pp: 1,
                w,
                opcode,
                tuple,
                allow_broadcast,
                allow_rounding: false,
                is_store: false,
            },
            cfg,
            VecReg::new(ext),
            dst,
            src,
            Some(imm),
        )
    }
    pub fn evex_vpsllw_imm(&mut self, cfg: EvexConfig, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_evex_shift_imm(cfg, false, 0x71, 6, TupleType::FullMem, false, dst, src, imm)
    }
    pub fn evex_vpsrlw_imm(&mut self, cfg: EvexConfig, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_evex_shift_imm(cfg, false, 0x71, 2, TupleType::FullMem, false, dst, src, imm)
    }
    pub fn evex_vpsraw_imm(&mut self, cfg: EvexConfig, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_evex_shift_imm(cfg, false, 0x71, 4, TupleType::FullMem, false, dst, src, imm)
    }
    pub fn evex_vpslld_imm(&mut self, cfg: EvexConfig, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_evex_shift_imm(cfg, false, 0x72, 6, TupleType::Full { elem_bytes: 4 }, true, dst, src, imm)
    }
    pub fn evex_vpsrld_imm(&mut self, cfg: EvexConfig, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_evex_shift_imm(cfg, false, 0x72, 2, TupleType::Full { elem_bytes: 4 }, true, dst, src, imm)
    }
    pub fn evex_vpsrad_imm(&mut self, cfg: EvexConfig, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_evex_shift_imm(cfg, false, 0x72, 4, TupleType::Full { elem_bytes: 4 }, true, dst, src, imm)
    }
    pub fn evex_vpsllq_imm(&mut self, cfg: EvexConfig, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_evex_shift_imm(cfg, true, 0x73, 6, TupleType::Full { elem_bytes: 8 }, true, dst, src, imm)
    }
    pub fn evex_vpsrlq_imm(&mut self, cfg: EvexConfig, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_evex_shift_imm(cfg, true, 0x73, 2, TupleType::Full { elem_bytes: 8 }, true, dst, src, imm)
    }
    pub fn evex_vpsraq_imm(&mut self, cfg: EvexConfig, dst: VecReg, src: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_evex_shift_imm(cfg, true, 0x72, 4, TupleType::Full { elem_bytes: 8 }, true, dst, src, imm)
    }

    // EVEX packed floating-point arithmetic & FMA3 (AVX-512F)
    pub fn evex_vsubps(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 0, w: false, opcode: 0x5C, tuple: TupleType::Full { elem_bytes: 4 }, allow_broadcast: true, allow_rounding: true, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vsubpd(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: true, opcode: 0x5C, tuple: TupleType::Full { elem_bytes: 8 }, allow_broadcast: true, allow_rounding: true, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vmulps(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 0, w: false, opcode: 0x59, tuple: TupleType::Full { elem_bytes: 4 }, allow_broadcast: true, allow_rounding: true, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vmulpd(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: true, opcode: 0x59, tuple: TupleType::Full { elem_bytes: 8 }, allow_broadcast: true, allow_rounding: true, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vdivps(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 0, w: false, opcode: 0x5E, tuple: TupleType::Full { elem_bytes: 4 }, allow_broadcast: true, allow_rounding: true, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vdivpd(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: true, opcode: 0x5E, tuple: TupleType::Full { elem_bytes: 8 }, allow_broadcast: true, allow_rounding: true, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vsqrtps(&mut self, cfg: EvexConfig, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 0, w: false, opcode: 0x51, tuple: TupleType::Full { elem_bytes: 4 }, allow_broadcast: true, allow_rounding: true, is_store: false },
            cfg, dst, VecReg::XMM0, src, None,
        )
    }
    pub fn evex_vsqrtpd(&mut self, cfg: EvexConfig, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 1, pp: 1, w: true, opcode: 0x51, tuple: TupleType::Full { elem_bytes: 8 }, allow_broadcast: true, allow_rounding: true, is_store: false },
            cfg, dst, VecReg::XMM0, src, None,
        )
    }
    pub fn evex_vfmadd213ps(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: false, opcode: 0xA8, tuple: TupleType::Full { elem_bytes: 4 }, allow_broadcast: true, allow_rounding: true, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }
    pub fn evex_vfmadd213pd(&mut self, cfg: EvexConfig, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: true, opcode: 0xA8, tuple: TupleType::Full { elem_bytes: 8 }, allow_broadcast: true, allow_rounding: true, is_store: false },
            cfg, dst, src1, src2, None,
        )
    }

    // EVEX broadcasts (AVX-512F / BW)
    pub fn evex_vpbroadcastq(&mut self, cfg: EvexConfig, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_evex_vec_rm(
            EvexSpec { mm: 2, pp: 1, w: true, opcode: 0x59, tuple: TupleType::Tuple1Scalar { elem_bytes: 8 }, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, VecReg::XMM0, src, None,
        )
    }

    fn emit_evex_broadcast_gpr(
        &mut self,
        cfg: EvexConfig,
        w: bool,
        opcode: u8,
        elem_bytes: u8,
        dst: VecReg,
        src: Gpr,
    ) -> Result<(), EncodeError> {
        check_evex_vec_reg(dst)?;
        if cfg.mask.zeroing && cfg.mask.k == KReg::K0 {
            return Err(EncodeError::EvexZeroingWithoutMask);
        }
        if cfg.broadcast {
            return Err(EncodeError::InvalidEvexBroadcast);
        }
        if cfg.rounding.is_some() {
            return Err(EncodeError::InvalidEvexRounding);
        }
        let spec = EvexSpec {
            mm: 2,
            pp: 1,
            w,
            opcode,
            tuple: TupleType::Tuple1Scalar { elem_bytes },
            allow_broadcast: false,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_prefix(
            spec,
            EvexPrefixBits {
                r_bit: dst.bit3(),
                x_bit: false,
                b_bit: src.high_bit(),
                r_prime: dst.bit4(),
                vvvv_low4: 0,
                v_prime: false,
                mask: cfg.mask,
                ll: cfg.width.evex_ll(),
                b_flag: false,
            },
        );
        self.push_u8(spec.opcode);
        self.emit_modrm_reg(dst.low3(), src.low3());
        Ok(())
    }
    pub fn evex_vpbroadcastb_gpr(&mut self, cfg: EvexConfig, dst: VecReg, src: Gpr) -> Result<(), EncodeError> {
        self.emit_evex_broadcast_gpr(cfg, false, 0x7A, 1, dst, src)
    }
    pub fn evex_vpbroadcastw_gpr(&mut self, cfg: EvexConfig, dst: VecReg, src: Gpr) -> Result<(), EncodeError> {
        self.emit_evex_broadcast_gpr(cfg, false, 0x7B, 2, dst, src)
    }
    pub fn evex_vpbroadcastq_gpr(&mut self, cfg: EvexConfig, dst: VecReg, src: Gpr) -> Result<(), EncodeError> {
        self.emit_evex_broadcast_gpr(cfg, true, 0x7C, 8, dst, src)
    }

    // EVEX opmask-to-vector broadcast (`vpmovm2b` / `vpmovm2w`, AVX-512BW)
    fn emit_evex_vpmovm2(
        &mut self,
        cfg: EvexConfig,
        w: bool,
        dst: VecReg,
        src: KReg,
    ) -> Result<(), EncodeError> {
        check_evex_vec_reg(dst)?;
        if cfg.mask.k != KReg::K0 || cfg.mask.zeroing {
            return Err(EncodeError::EvexZeroingWithoutMask);
        }
        if cfg.broadcast {
            return Err(EncodeError::InvalidEvexBroadcast);
        }
        if cfg.rounding.is_some() {
            return Err(EncodeError::InvalidEvexRounding);
        }
        let spec = EvexSpec {
            mm: 2, // 0F38
            pp: 2, // F3
            w,
            opcode: 0x28,
            tuple: TupleType::FullMem,
            allow_broadcast: false,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_prefix(
            spec,
            EvexPrefixBits {
                r_bit: dst.bit3(),
                x_bit: false,
                b_bit: false,
                r_prime: dst.bit4(),
                vvvv_low4: 0,
                v_prime: false,
                mask: EvexMask::NONE,
                ll: cfg.width.evex_ll(),
                b_flag: false,
            },
        );
        self.push_u8(spec.opcode);
        self.emit_modrm_reg(dst.low3(), src.enc());
        Ok(())
    }
    /// `vpmovm2b zmm/ymm/xmm, k` (`EVEX.{128,256,512}.F3.0F38.W0 28 /r`, AVX-512BW).
    pub fn evex_vpmovm2b(&mut self, cfg: EvexConfig, dst: VecReg, src: KReg) -> Result<(), EncodeError> {
        self.emit_evex_vpmovm2(cfg, false, dst, src)
    }
    /// `vpmovm2w zmm/ymm/xmm, k` (`EVEX.{128,256,512}.F3.0F38.W1 28 /r`, AVX-512BW).
    pub fn evex_vpmovm2w(&mut self, cfg: EvexConfig, dst: VecReg, src: KReg) -> Result<(), EncodeError> {
        self.emit_evex_vpmovm2(cfg, true, dst, src)
    }

    // EVEX vector-MSB-to-opmask (`vpmovb2m` / `vpmovw2m`, AVX-512BW)
    fn emit_evex_vpmov2m(
        &mut self,
        cfg: EvexConfig,
        w: bool,
        dst: KReg,
        src: VecReg,
    ) -> Result<(), EncodeError> {
        check_evex_vec_reg(src)?;
        if cfg.mask.k != KReg::K0 || cfg.mask.zeroing {
            return Err(EncodeError::EvexZeroingWithoutMask);
        }
        if cfg.broadcast {
            return Err(EncodeError::InvalidEvexBroadcast);
        }
        if cfg.rounding.is_some() {
            return Err(EncodeError::InvalidEvexRounding);
        }
        let spec = EvexSpec {
            mm: 2, // 0F38
            pp: 2, // F3
            w,
            opcode: 0x29,
            tuple: TupleType::FullMem,
            allow_broadcast: false,
            allow_rounding: false,
            is_store: false,
        };
        self.emit_evex_prefix(
            spec,
            EvexPrefixBits {
                r_bit: false,
                x_bit: src.bit4(),
                b_bit: src.bit3(),
                r_prime: false,
                vvvv_low4: 0,
                v_prime: false,
                mask: EvexMask::NONE,
                ll: cfg.width.evex_ll(),
                b_flag: false,
            },
        );
        self.push_u8(spec.opcode);
        self.emit_modrm_reg(dst.enc(), src.low3());
        Ok(())
    }
    /// `vpmovb2m k, zmm/ymm/xmm` (`EVEX.{128,256,512}.F3.0F38.W0 29 /r`, AVX-512BW).
    pub fn evex_vpmovb2m(&mut self, cfg: EvexConfig, dst: KReg, src: VecReg) -> Result<(), EncodeError> {
        self.emit_evex_vpmov2m(cfg, false, dst, src)
    }
    /// `vpmovw2m k, zmm/ymm/xmm` (`EVEX.{128,256,512}.F3.0F38.W1 29 /r`, AVX-512BW).
    pub fn evex_vpmovw2m(&mut self, cfg: EvexConfig, dst: KReg, src: VecReg) -> Result<(), EncodeError> {
        self.emit_evex_vpmov2m(cfg, true, dst, src)
    }

    // EVEX compares into opmask `k` register (AVX-512F / BW)
    fn emit_evex_cmp_to_k(
        &mut self,
        spec: EvexSpec,
        cfg: EvexConfig,
        dst_k: KReg,
        src1: VecReg,
        src2: VecRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        if cfg.mask.zeroing {
            return Err(EncodeError::EvexZeroingWithoutMask);
        }
        self.emit_evex_vec_rm(spec, cfg, VecReg::new(dst_k.enc()), src1, src2, Some(imm))
    }
    pub fn evex_vpcmpb(&mut self, cfg: EvexConfig, dst: KReg, src1: VecReg, src2: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_evex_cmp_to_k(
            EvexSpec { mm: 3, pp: 1, w: false, opcode: 0x3F, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, imm,
        )
    }
    pub fn evex_vpcmpub(&mut self, cfg: EvexConfig, dst: KReg, src1: VecReg, src2: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_evex_cmp_to_k(
            EvexSpec { mm: 3, pp: 1, w: false, opcode: 0x3E, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, imm,
        )
    }
    pub fn evex_vpcmpw(&mut self, cfg: EvexConfig, dst: KReg, src1: VecReg, src2: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_evex_cmp_to_k(
            EvexSpec { mm: 3, pp: 1, w: true, opcode: 0x3F, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, imm,
        )
    }
    pub fn evex_vpcmpuw(&mut self, cfg: EvexConfig, dst: KReg, src1: VecReg, src2: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_evex_cmp_to_k(
            EvexSpec { mm: 3, pp: 1, w: true, opcode: 0x3E, tuple: TupleType::FullMem, allow_broadcast: false, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, imm,
        )
    }
    pub fn evex_vpcmpd(&mut self, cfg: EvexConfig, dst: KReg, src1: VecReg, src2: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_evex_cmp_to_k(
            EvexSpec { mm: 3, pp: 1, w: false, opcode: 0x1F, tuple: TupleType::Full { elem_bytes: 4 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, imm,
        )
    }
    pub fn evex_vpcmpud(&mut self, cfg: EvexConfig, dst: KReg, src1: VecReg, src2: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_evex_cmp_to_k(
            EvexSpec { mm: 3, pp: 1, w: false, opcode: 0x1E, tuple: TupleType::Full { elem_bytes: 4 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, imm,
        )
    }
    pub fn evex_vpcmpq(&mut self, cfg: EvexConfig, dst: KReg, src1: VecReg, src2: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_evex_cmp_to_k(
            EvexSpec { mm: 3, pp: 1, w: true, opcode: 0x1F, tuple: TupleType::Full { elem_bytes: 8 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, imm,
        )
    }
    pub fn evex_vpcmpuq(&mut self, cfg: EvexConfig, dst: KReg, src1: VecReg, src2: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_evex_cmp_to_k(
            EvexSpec { mm: 3, pp: 1, w: true, opcode: 0x1E, tuple: TupleType::Full { elem_bytes: 8 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, imm,
        )
    }
    pub fn evex_vcmpps(&mut self, cfg: EvexConfig, dst: KReg, src1: VecReg, src2: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_evex_cmp_to_k(
            EvexSpec { mm: 1, pp: 0, w: false, opcode: 0xC2, tuple: TupleType::Full { elem_bytes: 4 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, imm,
        )
    }
    pub fn evex_vcmppd(&mut self, cfg: EvexConfig, dst: KReg, src1: VecReg, src2: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_evex_cmp_to_k(
            EvexSpec { mm: 1, pp: 1, w: true, opcode: 0xC2, tuple: TupleType::Full { elem_bytes: 8 }, allow_broadcast: true, allow_rounding: false, is_store: false },
            cfg, dst, src1, src2, imm,
        )
    }

    // Opmask instructions (VEX-encoded per Intel SDM Vol. 2)
    pub fn kmovw_kk(&mut self, dst: KReg, src: KReg) {
        let spec = VexSpec {
            map: 1,
            pp: 0,
            l: false,
            w: false,
            opcode: 0x90,
        };
        self.emit_vex_prefix(spec, false, false, false, 0);
        self.push_u8(spec.opcode);
        self.emit_modrm_reg(dst.enc(), src.enc());
    }

    pub fn kmovw_km(&mut self, dst: KReg, mem: Mem) -> Result<(), EncodeError> {
        let spec = VexSpec {
            map: 1,
            pp: 0,
            l: false,
            w: false,
            opcode: 0x90,
        };
        self.emit_vex_gpr_rm(spec, dst.enc(), false, 0, GprRm::Mem(mem))
    }

    pub fn kmovw_mk(&mut self, mem: Mem, src: KReg) -> Result<(), EncodeError> {
        let spec = VexSpec {
            map: 1,
            pp: 0,
            l: false,
            w: false,
            opcode: 0x91,
        };
        self.emit_vex_gpr_rm(spec, src.enc(), false, 0, GprRm::Mem(mem))
    }

    pub fn kmovw_kr(&mut self, dst: KReg, src: Gpr) {
        let spec = VexSpec {
            map: 1,
            pp: 0,
            l: false,
            w: false,
            opcode: 0x92,
        };
        self.emit_vex_prefix(spec, false, false, src.high_bit(), 0);
        self.push_u8(spec.opcode);
        self.emit_modrm_reg(dst.enc(), src.low3());
    }

    pub fn kmovw_rk(&mut self, dst: Gpr, src: KReg) {
        let spec = VexSpec {
            map: 1,
            pp: 0,
            l: false,
            w: false,
            opcode: 0x93,
        };
        self.emit_vex_prefix(spec, dst.high_bit(), false, false, 0);
        self.push_u8(spec.opcode);
        self.emit_modrm_reg(dst.low3(), src.enc());
    }

    pub fn kmovq_kk(&mut self, dst: KReg, src: KReg) {
        let spec = VexSpec {
            map: 1,
            pp: 0,
            l: false,
            w: true,
            opcode: 0x90,
        };
        self.emit_vex_prefix(spec, false, false, false, 0);
        self.push_u8(spec.opcode);
        self.emit_modrm_reg(dst.enc(), src.enc());
    }

    pub fn kmovq_km(&mut self, dst: KReg, mem: Mem) -> Result<(), EncodeError> {
        let spec = VexSpec {
            map: 1,
            pp: 0,
            l: false,
            w: true,
            opcode: 0x90,
        };
        self.emit_vex_gpr_rm(spec, dst.enc(), false, 0, GprRm::Mem(mem))
    }

    pub fn kmovq_mk(&mut self, mem: Mem, src: KReg) -> Result<(), EncodeError> {
        let spec = VexSpec {
            map: 1,
            pp: 0,
            l: false,
            w: true,
            opcode: 0x91,
        };
        self.emit_vex_gpr_rm(spec, src.enc(), false, 0, GprRm::Mem(mem))
    }

    pub fn kmovq_kr(&mut self, dst: KReg, src: Gpr) {
        let spec = VexSpec {
            map: 1,
            pp: 3, // F2
            l: false,
            w: true,
            opcode: 0x92,
        };
        self.emit_vex_prefix(spec, false, false, src.high_bit(), 0);
        self.push_u8(spec.opcode);
        self.emit_modrm_reg(dst.enc(), src.low3());
    }

    pub fn kmovq_rk(&mut self, dst: Gpr, src: KReg) {
        let spec = VexSpec {
            map: 1,
            pp: 3, // F2
            l: false,
            w: true,
            opcode: 0x93,
        };
        self.emit_vex_prefix(spec, dst.high_bit(), false, false, 0);
        self.push_u8(spec.opcode);
        self.emit_modrm_reg(dst.low3(), src.enc());
    }

    fn emit_k_binop(&mut self, w: bool, opcode: u8, dst: KReg, src1: KReg, src2: KReg) {
        let spec = VexSpec {
            map: 1,
            pp: 0,
            l: true, // Intel SDM: KAND/KOR/KXOR use VEX.L1!
            w,
            opcode,
        };
        self.emit_vex_prefix(spec, false, false, false, src1.enc());
        self.push_u8(spec.opcode);
        self.emit_modrm_reg(dst.enc(), src2.enc());
    }

    pub fn kandw(&mut self, dst: KReg, src1: KReg, src2: KReg) {
        self.emit_k_binop(false, 0x41, dst, src1, src2);
    }
    pub fn kandq(&mut self, dst: KReg, src1: KReg, src2: KReg) {
        self.emit_k_binop(true, 0x41, dst, src1, src2);
    }
    pub fn korw(&mut self, dst: KReg, src1: KReg, src2: KReg) {
        self.emit_k_binop(false, 0x45, dst, src1, src2);
    }
    pub fn korq(&mut self, dst: KReg, src1: KReg, src2: KReg) {
        self.emit_k_binop(true, 0x45, dst, src1, src2);
    }
    pub fn kxorw(&mut self, dst: KReg, src1: KReg, src2: KReg) {
        self.emit_k_binop(false, 0x47, dst, src1, src2);
    }
    pub fn kxorq(&mut self, dst: KReg, src1: KReg, src2: KReg) {
        self.emit_k_binop(true, 0x47, dst, src1, src2);
    }
    pub fn knotw(&mut self, dst: KReg, src: KReg) {
        let spec = VexSpec {
            map: 1,
            pp: 0,
            l: false,
            w: false,
            opcode: 0x44,
        };
        self.emit_vex_prefix(spec, false, false, false, 0);
        self.push_u8(spec.opcode);
        self.emit_modrm_reg(dst.enc(), src.enc());
    }
    pub fn knotq(&mut self, dst: KReg, src: KReg) {
        let spec = VexSpec {
            map: 1,
            pp: 0,
            l: false,
            w: true,
            opcode: 0x44,
        };
        self.emit_vex_prefix(spec, false, false, false, 0);
        self.push_u8(spec.opcode);
        self.emit_modrm_reg(dst.enc(), src.enc());
    }
}

#[inline]
fn encode_disp(disp: i32, base_is_rbp_or_r13: bool, disp8_scale: Option<i32>) -> (u8, EncodedDisp) {
    if disp == 0 {
        if base_is_rbp_or_r13 {
            (0b01, EncodedDisp::Disp8(0))
        } else {
            (0b00, EncodedDisp::None)
        }
    } else if let Some(n) = disp8_scale {
        if n > 0 && disp % n == 0 {
            let scaled = disp / n;
            if (-128..=127).contains(&scaled) {
                return (0b01, EncodedDisp::Disp8(scaled as i8 as u8));
            }
        }
        (0b10, EncodedDisp::Disp32(disp))
    } else if (-128..=127).contains(&disp) {
        (0b01, EncodedDisp::Disp8(disp as i8 as u8))
    } else {
        (0b10, EncodedDisp::Disp32(disp))
    }
}

#[inline]
fn check_legacy_vec_reg(reg: VecReg) -> Result<(), EncodeError> {
    if reg.enc() >= 16 {
        Err(EncodeError::VecRegRequiresEvex { reg })
    } else {
        Ok(())
    }
}

#[inline]
fn check_evex_vec_reg(reg: VecReg) -> Result<(), EncodeError> {
    if reg.enc() >= 32 {
        Err(EncodeError::VecRegOutOfRange { reg })
    } else {
        Ok(())
    }
}

#[inline]
fn vex_l(width: VecWidth) -> Result<bool, EncodeError> {
    match width {
        VecWidth::V128 => Ok(false),
        VecWidth::V256 => Ok(true),
        VecWidth::V512 => Err(EncodeError::WidthRequiresEvex { width }),
    }
}

#[inline]
fn non_byte_prefixes(op: &'static str, size: GprSize) -> Result<(bool, bool), EncodeError> {
    match size {
        GprSize::B16 => Ok((true, false)),
        GprSize::B32 => Ok((false, false)),
        GprSize::B64 => Ok((false, true)),
        GprSize::B8 => Err(EncodeError::InvalidOperandSize { op, size }),
    }
}

#[inline]
fn bmi_w(op: &'static str, size: GprSize) -> Result<bool, EncodeError> {
    match size {
        GprSize::B32 => Ok(false),
        GprSize::B64 => Ok(true),
        _ => Err(EncodeError::InvalidOperandSize { op, size }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_legacy_rex_and_byte_register_rule() {
        // mov dil, sil -> 40 88 F7
        let mut e = Encoder::new();
        e.mov_rr(GprSize::B8, Gpr::Rdi, Gpr::Rsi).unwrap();
        assert_eq!(e.bytes(), &[0x40, 0x88, 0xF7]);

        // mov spl, bpl -> 40 88 EC
        let mut e = Encoder::new();
        e.mov_rr(GprSize::B8, Gpr::Rsp, Gpr::Rbp).unwrap();
        assert_eq!(e.bytes(), &[0x40, 0x88, 0xEC]);

        // mov al, cl -> 88 C8 (no REX needed!)
        let mut e = Encoder::new();
        e.mov_rr(GprSize::B8, Gpr::Rax, Gpr::Rcx).unwrap();
        assert_eq!(e.bytes(), &[0x88, 0xC8]);

        // mov ah, bh -> 88 FC (ZERO REX!)
        let mut e = Encoder::new();
        e.mov_high_rr(HighByteGpr::Ah, HighByteGpr::Bh);
        assert_eq!(e.bytes(), &[0x88, 0xFC]);

        // mov ah, r8b -> rejected!
        let mut e = Encoder::new();
        assert_eq!(
            e.mov_high_from_low(HighByteGpr::Ah, Gpr::R8),
            Err(EncodeError::InvalidHighByteWithRex)
        );
        // mov ah, sil -> rejected!
        assert_eq!(
            e.mov_high_from_low(HighByteGpr::Ah, Gpr::Rsi),
            Err(EncodeError::InvalidHighByteWithRex)
        );
        // mov ah, al -> 88 C4 (allowed, no REX)
        e.mov_high_from_low(HighByteGpr::Ah, Gpr::Rax).unwrap();
        assert_eq!(e.bytes(), &[0x88, 0xC4]);

        // setcc dil -> 40 0F 94 C7
        let mut e = Encoder::new();
        e.setcc(Cc::E, GprRm::Reg(Gpr::Rdi)).unwrap();
        assert_eq!(e.bytes(), &[0x40, 0x0F, 0x94, 0xC7]);
    }

    #[test]
    fn g1_modrm_sib_and_canonical_rbp_r13_swap() {
        // [rbp + rax*1] -> swapped to [rax + rbp*1] with ZERO disp bytes: 48 8B 04 28
        let mut e = Encoder::new();
        e.mov_rm(
            GprSize::B64,
            Gpr::Rax,
            Mem::base_index(Gpr::Rbp, Gpr::Rax, Scale::S1, 0),
        )
        .unwrap();
        assert_eq!(e.bytes(), &[0x48, 0x8B, 0x04, 0x28]);

        // [r13 + r8*1] -> swapped to [r8 + r13*1]: 4B 8B 04 28
        let mut e = Encoder::new();
        e.mov_rm(
            GprSize::B64,
            Gpr::Rax,
            Mem::base_index(Gpr::R13, Gpr::R8, Scale::S1, 0),
        )
        .unwrap();
        assert_eq!(e.bytes(), &[0x4B, 0x8B, 0x04, 0x28]);

        // [rbp + rax*2] -> NOT swapped (scale != S1): 48 8B 44 45 00
        let mut e = Encoder::new();
        e.mov_rm(
            GprSize::B64,
            Gpr::Rax,
            Mem::base_index(Gpr::Rbp, Gpr::Rax, Scale::S2, 0),
        )
        .unwrap();
        assert_eq!(e.bytes(), &[0x48, 0x8B, 0x44, 0x45, 0x00]);

        // [rbp + rax*1 + 4] -> NOT swapped (disp != 0): 48 8B 44 05 04
        let mut e = Encoder::new();
        e.mov_rm(
            GprSize::B64,
            Gpr::Rax,
            Mem::base_index(Gpr::Rbp, Gpr::Rax, Scale::S1, 4),
        )
        .unwrap();
        assert_eq!(e.bytes(), &[0x48, 0x8B, 0x44, 0x05, 0x04]);

        // [rbp + rbp*1] -> NOT swapped (index == Rbp): 48 8B 44 2D 00
        let mut e = Encoder::new();
        e.mov_rm(
            GprSize::B64,
            Gpr::Rax,
            Mem::base_index(Gpr::Rbp, Gpr::Rbp, Scale::S1, 0),
        )
        .unwrap();
        assert_eq!(e.bytes(), &[0x48, 0x8B, 0x44, 0x2D, 0x00]);

        // [rbp + rsp*1] -> strictly rejected!
        let mut e = Encoder::new();
        assert_eq!(
            e.mov_rm(
                GprSize::B64,
                Gpr::Rax,
                Mem::base_index(Gpr::Rbp, Gpr::Rsp, Scale::S1, 0),
            ),
            Err(EncodeError::InvalidSibIndexRsp)
        );

        // [rsp + 8] -> 48 8B 44 24 08
        let mut e = Encoder::new();
        e.mov_rm(GprSize::B64, Gpr::Rax, Mem::base(Gpr::Rsp, 8))
            .unwrap();
        assert_eq!(e.bytes(), &[0x48, 0x8B, 0x44, 0x24, 0x08]);

        // [r12] -> 49 8B 04 24
        let mut e = Encoder::new();
        e.mov_rm(GprSize::B64, Gpr::Rax, Mem::base(Gpr::R12, 0))
            .unwrap();
        assert_eq!(e.bytes(), &[0x49, 0x8B, 0x04, 0x24]);

        // [rbx + r12*4] -> R12 IS allowed as SIB index via REX.X=1: 4A 8B 04 A3
        let mut e = Encoder::new();
        e.mov_rm(
            GprSize::B64,
            Gpr::Rax,
            Mem::base_index(Gpr::Rbx, Gpr::R12, Scale::S4, 0),
        )
        .unwrap();
        assert_eq!(e.bytes(), &[0x4A, 0x8B, 0x04, 0xA3]);
    }

    #[test]
    fn g1_vex2_vex3_bmi2_and_vzeroupper() {
        // vaddps ymm0, ymm1, ymm2 -> 2-byte VEX2: C5 F4 58 C2
        let mut e = Encoder::new();
        e.vaddps(
            VecWidth::V256,
            VecReg::XMM0,
            VecReg::XMM1,
            VecRm::Reg(VecReg::XMM2),
        )
        .unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xF4, 0x58, 0xC2]);

        // vaddps ymm8, ymm1, ymm9 -> 3-byte VEX3: C4 41 74 58 C1
        let mut e = Encoder::new();
        e.vaddps(
            VecWidth::V256,
            VecReg::XMM8,
            VecReg::XMM1,
            VecRm::Reg(VecReg::XMM9),
        )
        .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0x41, 0x74, 0x58, 0xC1]);

        // vpshufb ymm0, ymm1, ymm2 -> C4 E2 75 00 C2
        let mut e = Encoder::new();
        e.vpshufb(
            VecWidth::V256,
            VecReg::XMM0,
            VecReg::XMM1,
            VecRm::Reg(VecReg::XMM2),
        )
        .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE2, 0x75, 0x00, 0xC2]);

        // vzeroupper -> C5 F8 77
        let mut e = Encoder::new();
        e.vzeroupper();
        assert_eq!(e.bytes(), &[0xC5, 0xF8, 0x77]);

        // BMI2 mulx rax, rbx, rcx -> C4 E2 E3 F6 C1
        let mut e = Encoder::new();
        e.mulx(GprSize::B64, Gpr::Rax, Gpr::Rbx, GprRm::Reg(Gpr::Rcx))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE2, 0xE3, 0xF6, 0xC1]);

        // BMI2 shlx r8, r9, r10 -> C4 42 A9 F7 C1
        let mut e = Encoder::new();
        e.shlx(GprSize::B64, Gpr::R8, GprRm::Reg(Gpr::R9), Gpr::R10)
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0x42, 0xA9, 0xF7, 0xC1]);

        // BMI2 pdep rax, rdx, rsi -> C4 E2 EB F5 C6
        let mut e = Encoder::new();
        e.pdep(GprSize::B64, Gpr::Rax, Gpr::Rdx, GprRm::Reg(Gpr::Rsi))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE2, 0xEB, 0xF5, 0xC6]);
    }

    #[test]
    fn g1_evex_avx512_and_compressed_disp8() {
        // vaddps zmm16 {k1}{z}, zmm17, zmm18 {rn-sae} -> 62 A1 74 91 58 C2
        let mut e = Encoder::new();
        let cfg = EvexConfig::new(VecWidth::V512)
            .with_mask(EvexMask::zero(KReg::K1))
            .with_rounding(EvexRounding::RnSae);
        e.evex_vaddps(cfg, VecReg::new(16), VecReg::new(17), VecRm::Reg(VecReg::new(18)))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xA1, 0x74, 0x91, 0x58, 0xC2]);

        // vpaddd zmm0 {k2}, zmm1, dword ptr [rax + 4]{1to16} -> 62 F1 75 5A FE 40 01
        let mut e = Encoder::new();
        let cfg = EvexConfig::new(VecWidth::V512)
            .with_mask(EvexMask::merge(KReg::K2))
            .with_broadcast();
        e.evex_vpaddd(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Mem(Mem::base(Gpr::Rax, 4)))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF1, 0x75, 0x5A, 0xFE, 0x40, 0x01]);

        // vmovdqu32 zmm0, [rax + 64] -> compressed disp8*64: 62 F1 7E 48 6F 40 01
        let mut e = Encoder::new();
        e.evex_vmovdqu32_rm(
            EvexConfig::new(VecWidth::V512),
            VecReg::XMM0,
            VecRm::Mem(Mem::base(Gpr::Rax, 64)),
        )
        .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF1, 0x7E, 0x48, 0x6F, 0x40, 0x01]);

        // vmovdqu32 zmm0, [rax + 68] -> uncompressed disp32: 62 F1 7E 48 6F 80 44 00 00 00
        let mut e = Encoder::new();
        e.evex_vmovdqu32_rm(
            EvexConfig::new(VecWidth::V512),
            VecReg::XMM0,
            VecRm::Mem(Mem::base(Gpr::Rax, 68)),
        )
        .unwrap();
        assert_eq!(
            e.bytes(),
            &[0x62, 0xF1, 0x7E, 0x48, 0x6F, 0x80, 0x44, 0x00, 0x00, 0x00]
        );

        // vpopcntb zmm2, zmm3 -> 62 F2 7D 48 54 D3
        let mut e = Encoder::new();
        e.evex_vpopcntb(
            EvexConfig::new(VecWidth::V512),
            VecReg::XMM2,
            VecRm::Reg(VecReg::XMM3),
        )
        .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF2, 0x7D, 0x48, 0x54, 0xD3]);

        // vpermi2d zmm16 {k3}{z}, zmm17, zmm18 -> 62 A2 75 C3 76 C2
        let mut e = Encoder::new();
        let cfg = EvexConfig::new(VecWidth::V512).with_mask(EvexMask::zero(KReg::K3));
        e.evex_vpermi2d(
            cfg,
            VecReg::new(16),
            VecReg::new(17),
            VecRm::Reg(VecReg::new(18)),
        )
        .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xA2, 0x75, 0xC3, 0x76, 0xC2]);

        // Reject {z} with k0!
        let mut e = Encoder::new();
        let bad = EvexConfig::new(VecWidth::V512).with_mask(EvexMask::zero(KReg::K0));
        assert_eq!(
            e.evex_vpaddd(bad, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2)),
            Err(EncodeError::EvexZeroingWithoutMask)
        );

        // Reject {z} on memory store!
        let bad_store = EvexConfig::new(VecWidth::V512).with_mask(EvexMask::zero(KReg::K1));
        assert_eq!(
            e.evex_vmovdqu32_mr(bad_store, Mem::base(Gpr::Rax, 0), VecReg::XMM0),
            Err(EncodeError::EvexZeroingOnStore)
        );
    }

    #[test]
    fn g1_opmask_and_canonical_nops() {
        // kandw k1, k2, k3 -> VEX.L1.0F.W0 41 /r -> C5 EC 41 CB
        let mut e = Encoder::new();
        e.kandw(KReg::K1, KReg::K2, KReg::K3);
        assert_eq!(e.bytes(), &[0xC5, 0xEC, 0x41, 0xCB]);

        // kmovq k1, rax -> VEX.L0.F2.0F.W1 92 /r -> C4 E1 FB 92 C8
        let mut e = Encoder::new();
        e.kmovq_kr(KReg::K1, Gpr::Rax);
        assert_eq!(e.bytes(), &[0xC4, 0xE1, 0xFB, 0x92, 0xC8]);

        // Canonical 6-byte NOP: 66 0F 1F 44 00 00
        let mut e = Encoder::new();
        e.nop_len(6);
        assert_eq!(e.bytes(), &[0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00]);

        // Multi-chunk 14-byte NOP (9 + 5)
        let mut e = Encoder::new();
        e.nop_len(14);
        assert_eq!(e.len(), 14);
    }

    #[test]
    fn wave3_cmpxchg16b_double_shift_int_and_extract_insert_encodings() {
        // lock cmpxchg16b [rdi] -> F0 48 0F C7 0F (reg = /1, rm = rdi = 7 -> ModRM = 0x0F)
        let mut e = Encoder::new();
        e.cmpxchg16b(Mem::base(Gpr::Rdi, 0), true).unwrap();
        assert_eq!(e.bytes(), &[0xF0, 0x48, 0x0F, 0xC7, 0x0F]);

        // lock cmpxchg16b [r8 + 16] -> F0 49 0F C7 48 10
        let mut e = Encoder::new();
        e.cmpxchg16b(Mem::base(Gpr::R8, 16), true).unwrap();
        assert_eq!(e.bytes(), &[0xF0, 0x49, 0x0F, 0xC7, 0x48, 0x10]);

        // shld rax, rdx, cl -> 48 0F A5 D0
        let mut e = Encoder::new();
        e.shld_cl(GprSize::B64, GprRm::Reg(Gpr::Rax), Gpr::Rdx)
            .unwrap();
        assert_eq!(e.bytes(), &[0x48, 0x0F, 0xA5, 0xD0]);

        // shrd rax, rdx, cl -> 48 0F AD D0
        let mut e = Encoder::new();
        e.shrd_cl(GprSize::B64, GprRm::Reg(Gpr::Rax), Gpr::Rdx)
            .unwrap();
        assert_eq!(e.bytes(), &[0x48, 0x0F, 0xAD, 0xD0]);

        // int 0x29 (Windows __fastfail) -> CD 29
        let mut e = Encoder::new();
        e.int_imm(0x29);
        assert_eq!(e.bytes(), &[0xCD, 0x29]);

        // vextractf128 xmm0, ymm1, 1 -> C4 E3 7D 19 C8 01
        let mut e = Encoder::new();
        e.vextractf128(VecRm::Reg(VecReg::XMM0), VecReg::XMM1, 1)
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE3, 0x7D, 0x19, 0xC8, 0x01]);

        // vinsertf128 ymm0, ymm1, xmm2, 1 -> C4 E3 75 18 C2 01
        let mut e = Encoder::new();
        e.vinsertf128(VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2), 1)
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE3, 0x75, 0x18, 0xC2, 0x01]);

        // vextracti32x4 xmm0, zmm1, 2 -> 62 F3 7D 48 39 C8 02
        let mut e = Encoder::new();
        e.evex_vextracti32x4(
            EvexConfig::new(VecWidth::V512),
            VecRm::Reg(VecReg::XMM0),
            VecReg::XMM1,
            2,
        )
        .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF3, 0x7D, 0x48, 0x39, 0xC8, 0x02]);

        // vinserti32x4 zmm0, zmm1, xmm2, 3 -> 62 F3 75 48 38 C2 03
        let mut e = Encoder::new();
        e.evex_vinserti32x4(
            EvexConfig::new(VecWidth::V512),
            VecReg::XMM0,
            VecReg::XMM1,
            VecRm::Reg(VecReg::XMM2),
            3,
        )
        .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF3, 0x75, 0x48, 0x38, 0xC2, 0x03]);
    }

    #[test]
    fn wave3_vex_saturating_shifts_muludq_and_minmax_encodings() {
        // vpaddsb ymm0, ymm1, ymm2 -> C5 F5 EC C2
        let mut e = Encoder::new();
        e.vpaddsb(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xF5, 0xEC, 0xC2]);

        // vpsubusw ymm0, ymm1, ymm2 -> C5 F5 D9 C2
        let mut e = Encoder::new();
        e.vpsubusw(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xF5, 0xD9, 0xC2]);

        // vpsllvd ymm0, ymm1, ymm2 -> C4 E2 75 47 C2
        let mut e = Encoder::new();
        e.vpsllvd(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE2, 0x75, 0x47, 0xC2]);

        // vpsrlvq ymm0, ymm1, ymm2 -> C4 E2 F5 45 C2
        let mut e = Encoder::new();
        e.vpsrlvq(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE2, 0xF5, 0x45, 0xC2]);

        // vpsravd ymm0, ymm1, ymm2 -> C4 E2 75 46 C2
        let mut e = Encoder::new();
        e.vpsravd(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE2, 0x75, 0x46, 0xC2]);

        // vpslld ymm0, ymm1, 4 -> C5 FD 72 F1 04
        let mut e = Encoder::new();
        e.vpslld_imm(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, 4)
            .unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xFD, 0x72, 0xF1, 0x04]);

        // vpslld ymm8, ymm9, 4 -> C4 C1 3D 72 F1 04
        let mut e = Encoder::new();
        e.vpslld_imm(VecWidth::V256, VecReg::XMM8, VecReg::XMM9, 4)
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xC1, 0x3D, 0x72, 0xF1, 0x04]);

        // vpsrlw ymm2, ymm3, 1 -> C5 ED 71 D3 01
        let mut e = Encoder::new();
        e.vpsrlw_imm(VecWidth::V256, VecReg::XMM2, VecReg::XMM3, 1)
            .unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xED, 0x71, 0xD3, 0x01]);

        // vpsrad ymm2, ymm3, 3 -> C5 ED 72 E3 03
        let mut e = Encoder::new();
        e.vpsrad_imm(VecWidth::V256, VecReg::XMM2, VecReg::XMM3, 3)
            .unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xED, 0x72, 0xE3, 0x03]);

        // pmuludq xmm0, xmm1 -> 66 0F F4 C1
        let mut e = Encoder::new();
        e.pmuludq(VecReg::XMM0, VecRm::Reg(VecReg::XMM1)).unwrap();
        assert_eq!(e.bytes(), &[0x66, 0x0F, 0xF4, 0xC1]);

        // vpmuludq ymm0, ymm1, ymm2 -> C5 F5 F4 C2
        let mut e = Encoder::new();
        e.vpmuludq(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xF5, 0xF4, 0xC2]);

        // vpminsd ymm0, ymm1, ymm2 -> C4 E2 75 39 C2
        let mut e = Encoder::new();
        e.vpminsd(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE2, 0x75, 0x39, 0xC2]);

        // vpmaxub ymm0, ymm1, ymm2 -> C5 F5 DE C2
        let mut e = Encoder::new();
        e.vpmaxub(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xF5, 0xDE, 0xC2]);
    }

    #[test]
    fn wave3_vex_shuffles_and_fma3_encodings() {
        // vpunpcklbw ymm0, ymm1, ymm2 -> C5 F5 60 C2
        let mut e = Encoder::new();
        e.vpunpcklbw(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xF5, 0x60, 0xC2]);

        // vpunpckhbw ymm0, ymm1, ymm2 -> C5 F5 68 C2
        let mut e = Encoder::new();
        e.vpunpckhbw(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xF5, 0x68, 0xC2]);

        // vpunpckhqdq ymm3, ymm4, ymm5 -> C5 DD 6D DD
        let mut e = Encoder::new();
        e.vpunpckhqdq(VecWidth::V256, VecReg::XMM3, VecReg::XMM4, VecRm::Reg(VecReg::XMM5))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xDD, 0x6D, 0xDD]);

        // vshufpd ymm0, ymm1, ymm2, 0x05 -> C5 F5 C6 C2 05
        let mut e = Encoder::new();
        e.vshufpd(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2), 0x05)
            .unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xF5, 0xC6, 0xC2, 0x05]);

        // vshufps ymm0, ymm1, ymm2, 0x4E -> C5 F4 C6 C2 4E
        let mut e = Encoder::new();
        e.vshufps(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2), 0x4E)
            .unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xF4, 0xC6, 0xC2, 0x4E]);

        // vpshuflw ymm0, ymm1, 0x1B -> C5 FF 70 C1 1B
        let mut e = Encoder::new();
        e.vpshuflw(VecWidth::V256, VecReg::XMM0, VecRm::Reg(VecReg::XMM1), 0x1B)
            .unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xFF, 0x70, 0xC1, 0x1B]);

        // vpshufhw ymm0, ymm1, 0x1B -> C5 FE 70 C1 1B
        let mut e = Encoder::new();
        e.vpshufhw(VecWidth::V256, VecReg::XMM0, VecRm::Reg(VecReg::XMM1), 0x1B)
            .unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xFE, 0x70, 0xC1, 0x1B]);

        // vmovddup ymm0, ymm1 -> C5 FF 12 C1
        let mut e = Encoder::new();
        e.vmovddup(VecWidth::V256, VecReg::XMM0, VecRm::Reg(VecReg::XMM1))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xFF, 0x12, 0xC1]);

        // vmovsldup ymm0, ymm1 -> C5 FE 12 C1
        let mut e = Encoder::new();
        e.vmovsldup(VecWidth::V256, VecReg::XMM0, VecRm::Reg(VecReg::XMM1))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xFE, 0x12, 0xC1]);

        // vmovshdup ymm0, ymm1 -> C5 FE 16 C1
        let mut e = Encoder::new();
        e.vmovshdup(VecWidth::V256, VecReg::XMM0, VecRm::Reg(VecReg::XMM1))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xFE, 0x16, 0xC1]);

        // vpblendw ymm0, ymm1, ymm2, 0xAA -> C4 E3 75 0E C2 AA
        let mut e = Encoder::new();
        e.vpblendw(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2), 0xAA)
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE3, 0x75, 0x0E, 0xC2, 0xAA]);

        // vfmadd213sd xmm0, xmm1, xmm2 -> C4 E2 F1 A9 C2
        let mut e = Encoder::new();
        e.vfmadd213sd(VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE2, 0xF1, 0xA9, 0xC2]);

        // vfmadd132ss xmm0, xmm1, xmm2 -> C4 E2 71 99 C2
        let mut e = Encoder::new();
        e.vfmadd132ss(VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE2, 0x71, 0x99, 0xC2]);

        // vfmadd231sd xmm8, xmm9, xmm10 -> C4 42 B1 B9 C2
        let mut e = Encoder::new();
        e.vfmadd231sd(VecReg::XMM8, VecReg::XMM9, VecRm::Reg(VecReg::XMM10))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0x42, 0xB1, 0xB9, 0xC2]);

        // vfmsub213pd ymm0, ymm1, ymm2 -> C4 E2 F5 AA C2
        let mut e = Encoder::new();
        e.vfmsub213pd(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE2, 0xF5, 0xAA, 0xC2]);

        // vfnmadd213sd xmm0, xmm1, xmm2 -> C4 E2 F1 AD C2
        let mut e = Encoder::new();
        e.vfnmadd213sd(VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE2, 0xF1, 0xAD, 0xC2]);

        // vfnmsub231ss xmm0, xmm1, xmm2 -> C4 E2 71 BF C2
        let mut e = Encoder::new();
        e.vfnmsub231ss(VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE2, 0x71, 0xBF, 0xC2]);
    }

    #[test]
    fn pmulhuw_sha256_and_evex_v512_encodings_match_sdm() {
        // pmulhuw xmm0, xmm1 -> 66 0F E4 C1
        let mut e = Encoder::new();
        e.pmulhuw(VecReg::XMM0, VecRm::Reg(VecReg::XMM1)).unwrap();
        assert_eq!(e.bytes(), &[0x66, 0x0F, 0xE4, 0xC1]);

        // pmulhw xmm0, xmm1 -> 66 0F E5 C1
        let mut e = Encoder::new();
        e.pmulhw(VecReg::XMM0, VecRm::Reg(VecReg::XMM1)).unwrap();
        assert_eq!(e.bytes(), &[0x66, 0x0F, 0xE5, 0xC1]);

        // vpmulhuw ymm0, ymm1, ymm2 -> C5 F5 E4 C2
        let mut e = Encoder::new();
        e.vpmulhuw(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xF5, 0xE4, 0xC2]);

        // vpmulhw ymm0, ymm1, ymm2 -> C5 F5 E5 C2
        let mut e = Encoder::new();
        e.vpmulhw(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xF5, 0xE5, 0xC2]);

        // sha256msg1 xmm0, xmm1 -> 0F 38 CC C1
        let mut e = Encoder::new();
        e.sha256msg1(VecReg::XMM0, VecRm::Reg(VecReg::XMM1)).unwrap();
        assert_eq!(e.bytes(), &[0x0F, 0x38, 0xCC, 0xC1]);

        // sha256msg2 xmm0, xmm1 -> 0F 38 CD C1
        let mut e = Encoder::new();
        e.sha256msg2(VecReg::XMM0, VecRm::Reg(VecReg::XMM1)).unwrap();
        assert_eq!(e.bytes(), &[0x0F, 0x38, 0xCD, 0xC1]);

        // sha256rnds2 xmm1, xmm2, <xmm0> -> 0F 38 CB CA
        let mut e = Encoder::new();
        e.sha256rnds2(VecReg::XMM1, VecRm::Reg(VecReg::XMM2)).unwrap();
        assert_eq!(e.bytes(), &[0x0F, 0x38, 0xCB, 0xCA]);

        let cfg = EvexConfig::new(VecWidth::V512);

        // vpxord zmm0, zmm1, zmm2 -> 62 F1 75 48 EF C2
        let mut e = Encoder::new();
        e.evex_vpxord(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF1, 0x75, 0x48, 0xEF, 0xC2]);

        // vpxorq zmm16, zmm17, zmm18 -> 62 A1 F5 40 EF C2
        let mut e = Encoder::new();
        e.evex_vpxorq(cfg, VecReg::new(16), VecReg::new(17), VecRm::Reg(VecReg::new(18)))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xA1, 0xF5, 0x40, 0xEF, 0xC2]);

        // vpandd zmm0, zmm1, zmm2 -> 62 F1 75 48 DB C2
        let mut e = Encoder::new();
        e.evex_vpandd(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF1, 0x75, 0x48, 0xDB, 0xC2]);

        // vpord zmm0, zmm1, zmm2 -> 62 F1 75 48 EB C2
        let mut e = Encoder::new();
        e.evex_vpord(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF1, 0x75, 0x48, 0xEB, 0xC2]);

        // vpandnd zmm0, zmm1, zmm2 -> 62 F1 75 48 DF C2
        let mut e = Encoder::new();
        e.evex_vpandnd(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF1, 0x75, 0x48, 0xDF, 0xC2]);

        // vpsubd zmm0, zmm1, zmm2 -> 62 F1 75 48 FA C2
        let mut e = Encoder::new();
        e.evex_vpsubd(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF1, 0x75, 0x48, 0xFA, 0xC2]);

        // vpsubq zmm0, zmm1, zmm2 -> 62 F1 F5 48 FB C2
        let mut e = Encoder::new();
        e.evex_vpsubq(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF1, 0xF5, 0x48, 0xFB, 0xC2]);

        // vpmulld / vpmullq / vpmuludq
        let mut e = Encoder::new();
        e.evex_vpmulld(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF2, 0x75, 0x48, 0x40, 0xC2]);
        let mut e = Encoder::new();
        e.evex_vpmullq(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF2, 0xF5, 0x48, 0x40, 0xC2]);
        let mut e = Encoder::new();
        e.evex_vpmuludq(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF1, 0xF5, 0x48, 0xF4, 0xC2]);

        // vpsllvd / vpsrlvq / vpsravq / vpsraq imm / vpsllq zmm16, zmm17, 5
        let mut e = Encoder::new();
        e.evex_vpsllvd(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF2, 0x75, 0x48, 0x47, 0xC2]);
        let mut e = Encoder::new();
        e.evex_vpsrlvq(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF2, 0xF5, 0x48, 0x45, 0xC2]);
        let mut e = Encoder::new();
        e.evex_vpsravq(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF2, 0xF5, 0x48, 0x46, 0xC2]);
        let mut e = Encoder::new();
        e.evex_vpsraq_imm(cfg, VecReg::XMM0, VecRm::Reg(VecReg::XMM1), 3)
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF1, 0xFD, 0x48, 0x72, 0xE1, 0x03]);
        let mut e = Encoder::new();
        e.evex_vpsllq_imm(cfg, VecReg::new(16), VecRm::Reg(VecReg::new(17)), 5)
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xB1, 0xFD, 0x40, 0x73, 0xF1, 0x05]);

        // vsubps / vmulpd / vdivps / vsqrtpd / vfmadd213ps / vfmadd213pd
        let mut e = Encoder::new();
        e.evex_vsubps(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF1, 0x74, 0x48, 0x5C, 0xC2]);
        let mut e = Encoder::new();
        e.evex_vmulpd(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF1, 0xF5, 0x48, 0x59, 0xC2]);
        let mut e = Encoder::new();
        e.evex_vdivps(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF1, 0x74, 0x48, 0x5E, 0xC2]);
        let mut e = Encoder::new();
        e.evex_vsqrtpd(cfg, VecReg::XMM0, VecRm::Reg(VecReg::XMM1))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF1, 0xFD, 0x48, 0x51, 0xC1]);
        let mut e = Encoder::new();
        e.evex_vfmadd213ps(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF2, 0x75, 0x48, 0xA8, 0xC2]);
        let mut e = Encoder::new();
        e.evex_vfmadd213pd(cfg, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF2, 0xF5, 0x48, 0xA8, 0xC2]);

        // broadcasts & ternlogq & compares
        let mut e = Encoder::new();
        e.evex_vpbroadcastq(cfg, VecReg::XMM0, VecRm::Reg(VecReg::XMM1))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF2, 0xFD, 0x48, 0x59, 0xC1]);
        let mut e = Encoder::new();
        e.evex_vpbroadcastq_gpr(cfg, VecReg::XMM0, Gpr::Rax).unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF2, 0xFD, 0x48, 0x7C, 0xC0]);
        let mut e = Encoder::new();
        e.evex_vpbroadcastb_gpr(cfg, VecReg::XMM0, Gpr::Rax).unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF2, 0x7D, 0x48, 0x7A, 0xC0]);
        let mut e = Encoder::new();
        e.evex_vpbroadcastw_gpr(cfg, VecReg::XMM0, Gpr::Rax).unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF2, 0x7D, 0x48, 0x7B, 0xC0]);
        let mut e = Encoder::new();
        e.evex_vpternlogq(
            cfg.with_mask(EvexMask::zero(KReg::K1)),
            VecReg::XMM0,
            VecReg::XMM0,
            VecRm::Reg(VecReg::XMM0),
            0xFF,
        )
        .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF3, 0xFD, 0xC9, 0x25, 0xC0, 0xFF]);
        let mut e = Encoder::new();
        e.evex_vpcmpd(cfg, KReg::K1, VecReg::XMM1, VecRm::Reg(VecReg::XMM2), 0)
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF3, 0x75, 0x48, 0x1F, 0xCA, 0x00]);
        let mut e = Encoder::new();
        e.evex_vpcmpuq(cfg, KReg::K1, VecReg::XMM1, VecRm::Reg(VecReg::XMM2), 1)
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF3, 0xF5, 0x48, 0x1E, 0xCA, 0x01]);
        let mut e = Encoder::new();
        e.evex_vcmpps(cfg, KReg::K1, VecReg::XMM1, VecRm::Reg(VecReg::XMM2), 0)
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF1, 0x74, 0x48, 0xC2, 0xCA, 0x00]);
        let mut e = Encoder::new();
        e.evex_vcmppd(cfg, KReg::K1, VecReg::XMM1, VecRm::Reg(VecReg::XMM2), 1)
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF1, 0xF5, 0x48, 0xC2, 0xCA, 0x01]);

        // SHA-1 (SHA-NI), PCLMULQDQ / VPCLMULQDQ (128/256/512), SSSE3/AVX2 pack & madd
        let mut e = Encoder::new();
        e.sha1nexte(VecReg::XMM0, VecRm::Mem(Mem::base(Gpr::Rdx, 0))).unwrap();
        assert_eq!(e.bytes(), &[0x0F, 0x38, 0xC8, 0x02]);
        let mut e = Encoder::new();
        e.sha1msg1(VecReg::XMM0, VecRm::Mem(Mem::base(Gpr::Rdx, 0))).unwrap();
        assert_eq!(e.bytes(), &[0x0F, 0x38, 0xC9, 0x02]);
        let mut e = Encoder::new();
        e.sha1msg2(VecReg::XMM0, VecRm::Mem(Mem::base(Gpr::Rdx, 0))).unwrap();
        assert_eq!(e.bytes(), &[0x0F, 0x38, 0xCA, 0x02]);
        let mut e = Encoder::new();
        e.sha1rnds4(VecReg::XMM0, VecRm::Mem(Mem::base(Gpr::Rdx, 0)), 2).unwrap();
        assert_eq!(e.bytes(), &[0x0F, 0x3A, 0xCC, 0x02, 0x02]);
        let mut e = Encoder::new();
        e.pclmulqdq(VecReg::XMM0, VecRm::Mem(Mem::base(Gpr::Rdx, 0)), 0x11).unwrap();
        assert_eq!(e.bytes(), &[0x66, 0x0F, 0x3A, 0x44, 0x02, 0x11]);
        let mut e = Encoder::new();
        e.vpclmulqdq(VecWidth::V256, VecReg::XMM0, VecReg::XMM0, VecRm::Mem(Mem::base(Gpr::R8, 0)), 0x10)
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xC3, 0x7D, 0x44, 0x00, 0x10]);
        let mut e = Encoder::new();
        e.vpclmulqdq(VecWidth::V512, VecReg::XMM0, VecReg::XMM0, VecRm::Mem(Mem::base(Gpr::R8, 0)), 0x01)
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xD3, 0x7D, 0x48, 0x44, 0x00, 0x01]);
        let mut e = Encoder::new();
        e.pmaddubsw(VecReg::XMM0, VecRm::Mem(Mem::base(Gpr::Rdx, 0))).unwrap();
        assert_eq!(e.bytes(), &[0x66, 0x0F, 0x38, 0x04, 0x02]);
        let mut e = Encoder::new();
        e.packuswb(VecReg::XMM0, VecRm::Mem(Mem::base(Gpr::Rdx, 0))).unwrap();
        assert_eq!(e.bytes(), &[0x66, 0x0F, 0x67, 0x02]);
        let mut e = Encoder::new();
        e.vpmaddwd(VecWidth::V256, VecReg::XMM0, VecReg::XMM0, VecRm::Mem(Mem::base(Gpr::R8, 0)))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xC1, 0x7D, 0xF5, 0x00]);
        let mut e = Encoder::new();
        e.vpackuswb(VecWidth::V256, VecReg::XMM0, VecReg::XMM0, VecRm::Mem(Mem::base(Gpr::R8, 0)))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xC1, 0x7D, 0x67, 0x00]);
    }

    #[test]
    fn hle_lock_prefix_cmpxchg_xadd_unary_bitops_fma4_and_vpmovm2_encodings() {
        // xacquire lock cmpxchg [rdi], rsi -> F2 F0 48 0F B1 37
        let mut e = Encoder::new();
        e.cmpxchg_prefixed(
            GprSize::B64,
            GprRm::Mem(Mem::base(Gpr::Rdi, 0)),
            Gpr::Rsi,
            true,
            Some(0xF2),
        )
        .unwrap();
        assert_eq!(e.bytes(), &[0xF2, 0xF0, 0x48, 0x0F, 0xB1, 0x37]);

        // xacquire lock cmpxchg [r8], r9 -> F2 F0 4D 0F B1 08
        let mut e = Encoder::new();
        e.cmpxchg_prefixed(
            GprSize::B64,
            GprRm::Mem(Mem::base(Gpr::R8, 0)),
            Gpr::R9,
            true,
            Some(0xF2),
        )
        .unwrap();
        assert_eq!(e.bytes(), &[0xF2, 0xF0, 0x4D, 0x0F, 0xB1, 0x08]);

        // xacquire lock cmpxchg byte ptr [rax], sil -> F2 F0 40 0F B0 30
        let mut e = Encoder::new();
        e.cmpxchg_prefixed(
            GprSize::B8,
            GprRm::Mem(Mem::base(Gpr::Rax, 0)),
            Gpr::Rsi,
            true,
            Some(0xF2),
        )
        .unwrap();
        assert_eq!(e.bytes(), &[0xF2, 0xF0, 0x40, 0x0F, 0xB0, 0x30]);

        // xacquire lock cmpxchg word ptr [rax], cx -> F2 F0 66 0F B1 08
        let mut e = Encoder::new();
        e.cmpxchg_prefixed(
            GprSize::B16,
            GprRm::Mem(Mem::base(Gpr::Rax, 0)),
            Gpr::Rcx,
            true,
            Some(0xF2),
        )
        .unwrap();
        assert_eq!(e.bytes(), &[0xF2, 0xF0, 0x66, 0x0F, 0xB1, 0x08]);

        // xrelease lock xadd [rdi], rsi -> F3 F0 48 0F C1 37
        let mut e = Encoder::new();
        e.xadd_prefixed(
            GprSize::B64,
            GprRm::Mem(Mem::base(Gpr::Rdi, 0)),
            Gpr::Rsi,
            true,
            Some(0xF3),
        )
        .unwrap();
        assert_eq!(e.bytes(), &[0xF3, 0xF0, 0x48, 0x0F, 0xC1, 0x37]);

        // xrelease lock xadd byte ptr [r8], r9b -> F3 F0 45 0F C0 08
        let mut e = Encoder::new();
        e.xadd_prefixed(
            GprSize::B8,
            GprRm::Mem(Mem::base(Gpr::R8, 0)),
            Gpr::R9,
            true,
            Some(0xF3),
        )
        .unwrap();
        assert_eq!(e.bytes(), &[0xF3, 0xF0, 0x45, 0x0F, 0xC0, 0x08]);

        // lock not qword ptr [rax] -> F0 48 F7 10
        let mut e = Encoder::new();
        e.not_prefixed(GprSize::B64, GprRm::Mem(Mem::base(Gpr::Rax, 0)), true, None)
            .unwrap();
        assert_eq!(e.bytes(), &[0xF0, 0x48, 0xF7, 0x10]);

        // lock not word ptr [r8] -> F0 66 41 F7 10
        let mut e = Encoder::new();
        e.not_prefixed(GprSize::B16, GprRm::Mem(Mem::base(Gpr::R8, 0)), true, None)
            .unwrap();
        assert_eq!(e.bytes(), &[0xF0, 0x66, 0x41, 0xF7, 0x10]);

        // lock not byte ptr [rax] -> F0 F6 10
        let mut e = Encoder::new();
        e.not_prefixed(GprSize::B8, GprRm::Mem(Mem::base(Gpr::Rax, 0)), true, None)
            .unwrap();
        assert_eq!(e.bytes(), &[0xF0, 0xF6, 0x10]);

        // lock neg dword ptr [rax] -> F0 F7 18
        let mut e = Encoder::new();
        e.neg_prefixed(GprSize::B32, GprRm::Mem(Mem::base(Gpr::Rax, 0)), true, None)
            .unwrap();
        assert_eq!(e.bytes(), &[0xF0, 0xF7, 0x18]);

        // lock inc byte ptr [rax] -> F0 FE 00
        let mut e = Encoder::new();
        e.inc_rm_prefixed(GprSize::B8, GprRm::Mem(Mem::base(Gpr::Rax, 0)), true, None)
            .unwrap();
        assert_eq!(e.bytes(), &[0xF0, 0xFE, 0x00]);

        // lock dec qword ptr [rax] -> F0 48 FF 08
        let mut e = Encoder::new();
        e.dec_rm_prefixed(GprSize::B64, GprRm::Mem(Mem::base(Gpr::Rax, 0)), true, None)
            .unwrap();
        assert_eq!(e.bytes(), &[0xF0, 0x48, 0xFF, 0x08]);

        // lock add qword ptr [rax], rcx -> F0 48 01 08
        let mut e = Encoder::new();
        e.alu_mr_prefixed(AluOp::Add, GprSize::B64, Mem::base(Gpr::Rax, 0), Gpr::Rcx, true, None)
            .unwrap();
        assert_eq!(e.bytes(), &[0xF0, 0x48, 0x01, 0x08]);

        // lock xor dword ptr [rax], 1 -> F0 83 30 01
        let mut e = Encoder::new();
        e.alu_ri_prefixed(AluOp::Xor, GprSize::B32, GprRm::Mem(Mem::base(Gpr::Rax, 0)), 1, true, None)
            .unwrap();
        assert_eq!(e.bytes(), &[0xF0, 0x83, 0x30, 0x01]);

        // lock bts/btr/btc qword ptr [rax], imm8
        let mut e = Encoder::new();
        e.bts_ri_prefixed(GprSize::B64, GprRm::Mem(Mem::base(Gpr::Rax, 0)), 3, true, None)
            .unwrap();
        assert_eq!(e.bytes(), &[0xF0, 0x48, 0x0F, 0xBA, 0x28, 0x03]);
        let mut e = Encoder::new();
        e.btr_ri_prefixed(GprSize::B64, GprRm::Mem(Mem::base(Gpr::Rax, 0)), 4, true, None)
            .unwrap();
        assert_eq!(e.bytes(), &[0xF0, 0x48, 0x0F, 0xBA, 0x30, 0x04]);
        let mut e = Encoder::new();
        e.btc_ri_prefixed(GprSize::B64, GprRm::Mem(Mem::base(Gpr::Rax, 0)), 5, true, None)
            .unwrap();
        assert_eq!(e.bytes(), &[0xF0, 0x48, 0x0F, 0xBA, 0x38, 0x05]);
        let mut e = Encoder::new();
        e.btc_rr_prefixed(GprSize::B64, GprRm::Mem(Mem::base(Gpr::Rax, 0)), Gpr::Rcx, true, None)
            .unwrap();
        assert_eq!(e.bytes(), &[0xF0, 0x48, 0x0F, 0xBB, 0x08]);

        // lock / HLE prefix on register operand must fail closed.
        let mut e = Encoder::new();
        assert_eq!(
            e.not_prefixed(GprSize::B64, GprRm::Reg(Gpr::Rax), true, None),
            Err(EncodeError::LockRequiresMemory)
        );
        assert_eq!(
            e.xchg_rm_prefixed(GprSize::B64, Gpr::Rax, GprRm::Reg(Gpr::Rcx), false, Some(0xF3)),
            Err(EncodeError::LockRequiresMemory)
        );

        // sqrtss xmm0, xmm1 -> F3 0F 51 C1; sqrtsd xmm8, xmm9 -> F2 45 0F 51 C1
        let mut e = Encoder::new();
        e.sqrtss(VecReg::XMM0, VecRm::Reg(VecReg::XMM1)).unwrap();
        assert_eq!(e.bytes(), &[0xF3, 0x0F, 0x51, 0xC1]);
        let mut e = Encoder::new();
        e.sqrtsd(VecReg::XMM8, VecRm::Reg(VecReg::XMM9)).unwrap();
        assert_eq!(e.bytes(), &[0xF2, 0x45, 0x0F, 0x51, 0xC1]);

        // vfmadd213ss xmm0, xmm1, xmm2 -> C4 E2 71 A9 C2
        let mut e = Encoder::new();
        e.vfmadd213ss(VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE2, 0x71, 0xA9, 0xC2]);
        // vfmadd213sd xmm0, xmm1, xmm2 -> C4 E2 F1 A9 C2
        let mut e = Encoder::new();
        e.vfmadd213sd(VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE2, 0xF1, 0xA9, 0xC2]);

        // FMA4: vfmaddss xmm0, xmm0, xmm1, xmm2 -> C4 E3 79 6A C1 20
        let mut e = Encoder::new();
        e.vex_fma4_reg(VecWidth::V128, 0x6A, VecReg::XMM0, VecReg::XMM0, VecReg::XMM1, VecReg::XMM2)
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE3, 0x79, 0x6A, 0xC1, 0x20]);
        // FMA4 high regs: vfmaddsd xmm8, xmm9, xmm10, xmm11 -> C4 43 31 6B C2 B0
        // (~R=0, ~X=1, ~B=0, map=3 -> 0x43; W=0, ~vvvv=0110, L=0, pp=1 -> 0x31; is4=0xB0)
        let mut e = Encoder::new();
        e.vex_fma4_reg(VecWidth::V128, 0x6B, VecReg::XMM8, VecReg::XMM9, VecReg::XMM10, VecReg::XMM11)
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0x43, 0x31, 0x6B, 0xC2, 0xB0]);

        // vpmovm2b zmm1, k7 -> 62 F2 7E 48 28 CF
        let cfg = EvexConfig::new(VecWidth::V512);
        let mut e = Encoder::new();
        e.evex_vpmovm2b(cfg, VecReg::new(1), KReg::K7).unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF2, 0x7E, 0x48, 0x28, 0xCF]);
        // vpmovm2w zmm25, k7 -> 62 62 FE 48 28 CF
        // zmm25: bit4=1 (~R'=0), bit3=1 (~R=0), low3=1 -> P0 = 0x62; W=1 -> P1 = 0xFE; L'L=10 -> P2 = 0x48
        let mut e = Encoder::new();
        e.evex_vpmovm2w(cfg, VecReg::new(25), KReg::K7).unwrap();
        assert_eq!(e.bytes(), &[0x62, 0x62, 0xFE, 0x48, 0x28, 0xCF]);
        // vpmovb2m k1, zmm2 -> 62 F2 7E 48 29 CA
        let mut e = Encoder::new();
        e.evex_vpmovb2m(cfg, KReg::K1, VecReg::new(2)).unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF2, 0x7E, 0x48, 0x29, 0xCA]);
        // vpmovw2m k1, zmm25 -> 62 92 FE 48 29 C9
        let mut e = Encoder::new();
        e.evex_vpmovw2m(cfg, KReg::K1, VecReg::new(25)).unwrap();
        assert_eq!(e.bytes(), &[0x62, 0x92, 0xFE, 0x48, 0x29, 0xC9]);
        // vmovdqu8 zmm1 {k7}, [rdi] -> 62 F1 7F 4F 6F 0F
        let mcfg = cfg.with_mask(EvexMask::merge(KReg::K7));
        let mut e = Encoder::new();
        e.evex_vmovdqu8_rm(mcfg, VecReg::new(1), VecRm::Mem(Mem::base(Gpr::Rdi, 0)))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF1, 0x7F, 0x4F, 0x6F, 0x0F]);
        // vmovdqu16 [rdi] {k7}, zmm2 -> 62 F1 FF 4F 7F 17
        let mut e = Encoder::new();
        e.evex_vmovdqu16_mr(mcfg, Mem::base(Gpr::Rdi, 0), VecReg::new(2))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF1, 0xFF, 0x4F, 0x7F, 0x17]);

        // vminps/vmaxps/cvtps2dq/vcvtps2dq/pmulhrsw/vpmulhrsw/cmpps
        let mut e = Encoder::new();
        e.vminps(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xF4, 0x5D, 0xC2]);
        let mut e = Encoder::new();
        e.vmaxps(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xF4, 0x5F, 0xC2]);
        let mut e = Encoder::new();
        e.cvtps2dq(VecReg::XMM0, VecRm::Reg(VecReg::XMM1)).unwrap();
        assert_eq!(e.bytes(), &[0x66, 0x0F, 0x5B, 0xC1]);
        let mut e = Encoder::new();
        e.vcvtps2dq(VecWidth::V256, VecReg::XMM0, VecRm::Reg(VecReg::XMM1))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xFD, 0x5B, 0xC1]);
        let mut e = Encoder::new();
        e.pmulhrsw(VecReg::XMM0, VecRm::Reg(VecReg::XMM1)).unwrap();
        assert_eq!(e.bytes(), &[0x66, 0x0F, 0x38, 0x0B, 0xC1]);
        let mut e = Encoder::new();
        e.vpmulhrsw(VecWidth::V256, VecReg::XMM0, VecReg::XMM1, VecRm::Reg(VecReg::XMM2))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE2, 0x75, 0x0B, 0xC2]);
        let mut e = Encoder::new();
        e.cmpps(VecReg::XMM0, VecRm::Reg(VecReg::XMM1), 4).unwrap();
        assert_eq!(e.bytes(), &[0x0F, 0xC2, 0xC1, 0x04]);
        // phminposuw xmm0, xmm1 -> 66 0F 38 41 C1
        let mut e = Encoder::new();
        e.phminposuw(VecReg::XMM0, VecRm::Reg(VecReg::XMM1)).unwrap();
        assert_eq!(e.bytes(), &[0x66, 0x0F, 0x38, 0x41, 0xC1]);
        // vpermi2b zmm1, zmm2, zmm3 -> 62 F2 6D 48 75 CB
        let mut e = Encoder::new();
        e.evex_vpermi2b(cfg, VecReg::new(1), VecReg::new(2), VecRm::Reg(VecReg::new(3)))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF2, 0x6D, 0x48, 0x75, 0xCB]);
        // vpermi2w zmm1, zmm2, zmm3 -> 62 F2 ED 48 75 CB
        let mut e = Encoder::new();
        e.evex_vpermi2w(cfg, VecReg::new(1), VecReg::new(2), VecRm::Reg(VecReg::new(3)))
            .unwrap();
        assert_eq!(e.bytes(), &[0x62, 0xF2, 0xED, 0x48, 0x75, 0xCB]);
    }
}
