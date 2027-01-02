//! Extended x86-64 machine-code encoders on [`Assembler`] for Milestone 3B inline assembly
//! (string ops, `cmpxchg8b`/`cmpxchg16b`, CET/FSGSBASE/RDPID, `movbe`, `adcx`/`adox`,
//! cache ops, AVX-512 opmask ALU, `ret imm16`, and segment-absolute `fs:[disp]`/`gs:[disp]`).
//!
//! Kept separate from `enc/encode.rs` to respect the repository's file-size cap.

use crate::enc::asm::Assembler;
use crate::enc::encode::{AluOp, EncodeError, RelocFixup, ShiftOp};
use crate::enc::regs::{
    Cc, Gpr, GprRm, GprSize, KReg, LabelId, Mem, Scale, Segment, SymRef, SymReloc, VecReg, VecRm,
    VecWidth,
};
use crate::vcode::{
    AsmBmi1UnOp, AsmBmiOp, AsmFsGsBaseOp, AsmKBinOp, AsmKUnOp, AsmKUnpckKind, AsmKWidth,
    AsmRepPrefix, AsmStringOp, AsmUnOp, AsmZeroExt2Op,
};

/// Resolved effective memory address supporting both standard [`Mem`] and segment-relative
/// absolute disp32 (`fs:[0x28]`, `gs:[0x30]`, encoded via SIB `0x25`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) enum ResolvedMem {
    Mem(Mem),
    /// 32-bit effective address (`0x67` address-size override prefix in long mode,
    /// e.g. `mov eax, fs:[ecx]`).
    Mem32(Mem),
    SegAbs { seg: Segment, disp: i32 },
}

/// Resolved GPR register-or-memory operand supporting [`ResolvedMem`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) enum ResolvedGprRm {
    Reg(Gpr),
    Mem(ResolvedMem),
}

/// Resolved vector register-or-memory operand supporting [`ResolvedMem`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) enum ResolvedVecRm {
    Reg(VecReg),
    Mem(ResolvedMem),
}

#[derive(Copy, Clone)]
struct ExtGprOp<'a> {
    hle_prefix: Option<u8>,
    lock: bool,
    p66: bool,
    mandatory: Option<u8>,
    rex_w: bool,
    force_rex_reg: bool,
    byte_rm: bool,
    opcodes: &'a [u8],
}

impl<'a> ExtGprOp<'a> {
    const fn new(p66: bool, rex_w: bool, opcodes: &'a [u8]) -> Self {
        Self {
            hle_prefix: None,
            lock: false,
            p66,
            mandatory: None,
            rex_w,
            force_rex_reg: false,
            byte_rm: false,
            opcodes,
        }
    }
}

#[derive(Copy, Clone)]
enum ExtDisp {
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

#[derive(Copy, Clone)]
struct PreparedExtMem {
    seg: Option<Segment>,
    addr32: bool,
    x_bit: bool,
    b_bit: bool,
    mod_bits: u8,
    rm_low3: u8,
    sib: Option<u8>,
    disp: ExtDisp,
}

fn prepare_ext_mem(mem: ResolvedMem, imm_bytes: u8) -> Result<PreparedExtMem, EncodeError> {
    if let ResolvedMem::Mem32(inner) = mem {
        let mut p = prepare_ext_mem(ResolvedMem::Mem(inner), imm_bytes)?;
        p.addr32 = true;
        return Ok(p);
    }
    match mem {
        ResolvedMem::Mem32(_) => unreachable!(),
        ResolvedMem::SegAbs { seg, disp } => Ok(PreparedExtMem {
            seg: Some(seg),
            addr32: false,
            x_bit: false,
            b_bit: false,
            mod_bits: 0,
            rm_low3: 4,
            sib: Some(0x25),
            disp: ExtDisp::Disp32(disp),
        }),
        ResolvedMem::Mem(Mem::Base { base, disp, seg }) => {
            let low = base.low3();
            let sib = if low == 4 { Some(0x24) } else { None };
            let (mod_bits, enc_disp) = encode_ext_disp(disp, low == 5);
            Ok(PreparedExtMem {
                seg,
                addr32: false,
                x_bit: false,
                b_bit: base.high_bit(),
                mod_bits,
                rm_low3: low,
                sib,
                disp: enc_disp,
            })
        }
        ResolvedMem::Mem(Mem::BaseIndex {
            base,
            index,
            scale,
            disp,
            seg,
        }) => {
            if index == Gpr::Rsp {
                return Err(EncodeError::InvalidSibIndexRsp);
            }
            let (base, index) = if disp == 0
                && scale == Scale::S1
                && matches!(base, Gpr::Rbp | Gpr::R13)
                && !matches!(index, Gpr::Rbp | Gpr::R13 | Gpr::Rsp)
            {
                (index, base)
            } else {
                (base, index)
            };
            let sib = (scale.bits() << 6) | (index.low3() << 3) | base.low3();
            let (mod_bits, enc_disp) = encode_ext_disp(disp, base.low3() == 5);
            Ok(PreparedExtMem {
                seg,
                addr32: false,
                x_bit: index.high_bit(),
                b_bit: base.high_bit(),
                mod_bits,
                rm_low3: 4,
                sib: Some(sib),
                disp: enc_disp,
            })
        }
        ResolvedMem::Mem(Mem::IndexDisp {
            index,
            scale,
            disp,
            seg,
        }) => {
            if index == Gpr::Rsp {
                return Err(EncodeError::InvalidSibIndexRsp);
            }
            let sib = (scale.bits() << 6) | (index.low3() << 3) | 5;
            Ok(PreparedExtMem {
                seg,
                addr32: false,
                x_bit: index.high_bit(),
                b_bit: false,
                mod_bits: 0,
                rm_low3: 4,
                sib: Some(sib),
                disp: ExtDisp::Disp32(disp),
            })
        }
        ResolvedMem::Mem(Mem::RipLabel { label, addend }) => Ok(PreparedExtMem {
            seg: None,
            addr32: false,
            x_bit: false,
            b_bit: false,
            mod_bits: 0,
            rm_low3: 5,
            sib: None,
            disp: ExtDisp::RipLabel {
                label,
                addend,
                imm_bytes,
            },
        }),
        ResolvedMem::Mem(Mem::RipSym { sym, reloc, addend }) => Ok(PreparedExtMem {
            seg: None,
            addr32: false,
            x_bit: false,
            b_bit: false,
            mod_bits: 0,
            rm_low3: 5,
            sib: None,
            disp: ExtDisp::RipSym {
                sym,
                reloc,
                addend,
                imm_bytes,
            },
        }),
    }
}

#[inline]
fn encode_ext_disp(disp: i32, base_is_rbp_or_r13: bool) -> (u8, ExtDisp) {
    if disp == 0 {
        if base_is_rbp_or_r13 {
            (0b01, ExtDisp::Disp8(0))
        } else {
            (0b00, ExtDisp::None)
        }
    } else if (-128..=127).contains(&disp) {
        (0b01, ExtDisp::Disp8(disp as i8 as u8))
    } else {
        (0b10, ExtDisp::Disp32(disp))
    }
}

#[inline]
const fn non_byte_ext(op: &'static str, size: GprSize) -> Result<(bool, bool), EncodeError> {
    match size {
        GprSize::B16 => Ok((true, false)),
        GprSize::B32 => Ok((false, false)),
        GprSize::B64 => Ok((false, true)),
        GprSize::B8 => Err(EncodeError::InvalidOperandSize { op, size }),
    }
}

#[inline]
const fn size_32_or_64(op: &'static str, size: GprSize) -> Result<bool, EncodeError> {
    match size {
        GprSize::B32 => Ok(false),
        GprSize::B64 => Ok(true),
        _ => Err(EncodeError::InvalidOperandSize { op, size }),
    }
}

#[inline]
const fn kwidth_pp_w(width: AsmKWidth) -> (u8, bool) {
    match width {
        AsmKWidth::W => (0, false),
        AsmKWidth::B => (1, false),
        AsmKWidth::D => (1, true),
        AsmKWidth::Q => (0, true),
    }
}

impl Assembler {
    #[inline]
    fn emit_ext_rex(&mut self, w: bool, r: bool, x: bool, b: bool, force: bool) {
        if w || r || x || b || force {
            let rex = 0x40
                | (u8::from(w) << 3)
                | (u8::from(r) << 2)
                | (u8::from(x) << 1)
                | u8::from(b);
            self.encoder_mut().emit_raw(&[rex]);
        }
    }

    fn emit_prepared_ext_mem(&mut self, reg_low3: u8, m: PreparedExtMem) {
        self.encoder_mut()
            .emit_raw(&[(m.mod_bits << 6) | ((reg_low3 & 7) << 3) | (m.rm_low3 & 7)]);
        if let Some(sib) = m.sib {
            self.encoder_mut().emit_raw(&[sib]);
        }
        match m.disp {
            ExtDisp::None => {}
            ExtDisp::Disp8(d) => self.encoder_mut().emit_raw(&[d]),
            ExtDisp::Disp32(d) => self.encoder_mut().emit_raw(&d.to_le_bytes()),
            ExtDisp::RipLabel {
                label,
                addend,
                imm_bytes,
            } => {
                let offset = self.offset();
                self.encoder_mut().emit_raw(&[0, 0, 0, 0]);
                self.push_rip_label_fixup(offset, label, addend, imm_bytes);
            }
            ExtDisp::RipSym {
                sym,
                reloc,
                addend,
                imm_bytes,
            } => {
                let offset = self.offset();
                self.encoder_mut().emit_raw(&[0, 0, 0, 0]);
                self.push_sym_reloc(RelocFixup {
                    offset,
                    sym,
                    reloc,
                    addend,
                    imm_bytes,
                });
            }
        }
    }

    fn emit_ext_gpr_rm(
        &mut self,
        op: ExtGprOp<'_>,
        reg_low3: u8,
        reg_high: bool,
        rm: ResolvedGprRm,
        imm_bytes: u8,
    ) -> Result<(), EncodeError> {
        match rm {
            ResolvedGprRm::Reg(r) => {
                if op.lock || op.hle_prefix.is_some() {
                    return Err(EncodeError::LockRequiresMemory);
                }
                if op.p66 {
                    self.encoder_mut().emit_raw(&[0x66]);
                }
                if let Some(p) = op.mandatory {
                    self.encoder_mut().emit_raw(&[p]);
                }
                let force_rex = op.force_rex_reg || (op.byte_rm && r.needs_rex_for_byte());
                self.emit_ext_rex(op.rex_w, reg_high, false, r.high_bit(), force_rex);
                self.encoder_mut().emit_raw(op.opcodes);
                self.encoder_mut()
                    .emit_raw(&[0xC0 | ((reg_low3 & 7) << 3) | r.low3()]);
                Ok(())
            }
            ResolvedGprRm::Mem(mem) => {
                let prepared = prepare_ext_mem(mem, imm_bytes)?;
                if let Some(hle) = op.hle_prefix {
                    self.encoder_mut().emit_raw(&[hle]);
                }
                if op.lock {
                    self.encoder_mut().emit_raw(&[0xF0]);
                }
                if let Some(seg) = prepared.seg {
                    self.encoder_mut().emit_raw(&[seg as u8]);
                }
                if prepared.addr32 {
                    self.encoder_mut().emit_raw(&[0x67]);
                }
                if op.p66 {
                    self.encoder_mut().emit_raw(&[0x66]);
                }
                if let Some(p) = op.mandatory {
                    self.encoder_mut().emit_raw(&[p]);
                }
                self.emit_ext_rex(
                    op.rex_w,
                    reg_high,
                    prepared.x_bit,
                    prepared.b_bit,
                    op.force_rex_reg,
                );
                self.encoder_mut().emit_raw(op.opcodes);
                self.emit_prepared_ext_mem(reg_low3, prepared);
                Ok(())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_ext_vex(
        &mut self,
        map: u8,
        pp: u8,
        w: bool,
        l: bool,
        r_bit: bool,
        x_bit: bool,
        b_bit: bool,
        vvvv: u8,
    ) {
        let vvvv_inv = (!vvvv) & 0x0F;
        if !x_bit && !b_bit && !w && map == 1 {
            let b1 = (u8::from(!r_bit) << 7) | (vvvv_inv << 3) | (u8::from(l) << 2) | (pp & 3);
            self.encoder_mut().emit_raw(&[0xC5, b1]);
        } else {
            let b1 = (u8::from(!r_bit) << 7)
                | (u8::from(!x_bit) << 6)
                | (u8::from(!b_bit) << 5)
                | (map & 0x1F);
            let b2 = (u8::from(w) << 7) | (vvvv_inv << 3) | (u8::from(l) << 2) | (pp & 3);
            self.encoder_mut().emit_raw(&[0xC4, b1, b2]);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_ext_vex_mem(
        &mut self,
        map: u8,
        pp: u8,
        w: bool,
        l: bool,
        opcode: u8,
        reg_low3: u8,
        reg_high: bool,
        vvvv: u8,
        mem: ResolvedMem,
        imm: Option<u8>,
    ) -> Result<(), EncodeError> {
        let prepared = prepare_ext_mem(mem, u8::from(imm.is_some()))?;
        if let Some(seg) = prepared.seg {
            self.encoder_mut().emit_raw(&[seg as u8]);
        }
        if prepared.addr32 {
            self.encoder_mut().emit_raw(&[0x67]);
        }
        self.emit_ext_vex(
            map,
            pp,
            w,
            l,
            reg_high,
            prepared.x_bit,
            prepared.b_bit,
            vvvv,
        );
        self.encoder_mut().emit_raw(&[opcode]);
        self.emit_prepared_ext_mem(reg_low3, prepared);
        if let Some(i) = imm {
            self.encoder_mut().emit_raw(&[i]);
        }
        Ok(())
    }

    // =========================================================================
    // Control Flow & Zero-Operand / System / String Encoders
    // =========================================================================

    /// `ret imm16` (`C2 iw`).
    pub(crate) fn ret_imm16(&mut self, imm16: u16) {
        let b = imm16.to_le_bytes();
        self.encoder_mut().emit_raw(&[0xC2, b[0], b[1]]);
    }

    /// `rep ret` / `repz ret` (`F3 C3`).
    pub(crate) fn rep_ret(&mut self) {
        self.encoder_mut().emit_raw(&[0xF3, 0xC3]);
    }

    /// Indirect jump through [`ResolvedMem`] (`FF /4`).
    pub(crate) fn jmp_rmem(&mut self, mem: ResolvedMem) -> Result<(), EncodeError> {
        match mem {
            ResolvedMem::Mem(m) => self.jmp_mem(m),
            seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_)) => {
                self.emit_ext_gpr_rm(ExtGprOp::new(false, false, &[0xFF]), 4, false, ResolvedGprRm::Mem(seg), 0)
            }
        }
    }

    /// Indirect call through [`ResolvedMem`] (`FF /2`).
    pub(crate) fn call_rmem(&mut self, mem: ResolvedMem) -> Result<(), EncodeError> {
        match mem {
            ResolvedMem::Mem(m) => self.call_mem(m),
            seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_)) => {
                self.emit_ext_gpr_rm(ExtGprOp::new(false, false, &[0xFF]), 2, false, ResolvedGprRm::Mem(seg), 0)
            }
        }
    }

    /// Zero-operand extended system, CET, sign-extension, and flag instructions.
    pub(crate) fn emit_zero_ext2(&mut self, op: AsmZeroExt2Op) {
        match op {
            AsmZeroExt2Op::Syscall => self.encoder_mut().emit_raw(&[0x0F, 0x05]),
            AsmZeroExt2Op::Sysenter => self.encoder_mut().emit_raw(&[0x0F, 0x34]),
            AsmZeroExt2Op::Endbr64 => self.encoder_mut().emit_raw(&[0xF3, 0x0F, 0x1E, 0xFA]),
            AsmZeroExt2Op::Endbr32 => self.encoder_mut().emit_raw(&[0xF3, 0x0F, 0x1E, 0xFB]),
            AsmZeroExt2Op::Cbw => self.cbw(),
            AsmZeroExt2Op::Cwde => self.cwde(),
            AsmZeroExt2Op::Cdqe => self.cdqe(),
            AsmZeroExt2Op::Cwd => self.encoder_mut().emit_raw(&[0x66, 0x99]),
            AsmZeroExt2Op::Cdq => self.cdq(),
            AsmZeroExt2Op::Cqo => self.cqo(),
            AsmZeroExt2Op::Pushfq => self.encoder_mut().emit_raw(&[0x9C]),
            AsmZeroExt2Op::Popfq => self.encoder_mut().emit_raw(&[0x9D]),
            AsmZeroExt2Op::Pushfw => self.encoder_mut().emit_raw(&[0x66, 0x9C]),
            AsmZeroExt2Op::Popfw => self.encoder_mut().emit_raw(&[0x66, 0x9D]),
            AsmZeroExt2Op::Sahf => self.encoder_mut().emit_raw(&[0x9E]),
            AsmZeroExt2Op::Lahf => self.encoder_mut().emit_raw(&[0x9F]),
            AsmZeroExt2Op::Stc => self.encoder_mut().emit_raw(&[0xF9]),
            AsmZeroExt2Op::Clc => self.encoder_mut().emit_raw(&[0xF8]),
            AsmZeroExt2Op::Cmc => self.encoder_mut().emit_raw(&[0xF5]),
        }
    }

    /// String ops (`movs*`/`stos*`/`lods*`/`cmps*`/`scas*`) with optional `rep`/`repe`/`repne`.
    pub(crate) fn emit_string_op(
        &mut self,
        rep: Option<AsmRepPrefix>,
        op: AsmStringOp,
        size: GprSize,
    ) {
        if let Some(r) = rep {
            self.encoder_mut().emit_raw(&[r as u8]);
        }
        let (op_b, op_w) = match op {
            AsmStringOp::Movs => (0xA4u8, 0xA5u8),
            AsmStringOp::Stos => (0xAAu8, 0xABu8),
            AsmStringOp::Lods => (0xACu8, 0xADu8),
            AsmStringOp::Cmps => (0xA6u8, 0xA7u8),
            AsmStringOp::Scas => (0xAEu8, 0xAFu8),
        };
        match size {
            GprSize::B8 => self.encoder_mut().emit_raw(&[op_b]),
            GprSize::B16 => self.encoder_mut().emit_raw(&[0x66, op_w]),
            GprSize::B32 => self.encoder_mut().emit_raw(&[op_w]),
            GprSize::B64 => self.encoder_mut().emit_raw(&[0x48, op_w]),
        }
    }

    /// `rdpid r64` (`F3 [REX.B] 0F C7 /7`).
    pub(crate) fn rdpid(&mut self, dst: Gpr) {
        self.encoder_mut().emit_raw(&[0xF3]);
        self.emit_ext_rex(false, false, false, dst.high_bit(), false);
        self.encoder_mut()
            .emit_raw(&[0x0F, 0xC7, 0xF8 | dst.low3()]);
    }

    /// `rdfsbase`/`rdgsbase`/`wrfsbase`/`wrgsbase r32/r64` (`F3 [REX.W+B] 0F AE /0..3`).
    pub(crate) fn fsgsbase(
        &mut self,
        op: AsmFsGsBaseOp,
        size: GprSize,
        reg: Gpr,
    ) -> Result<(), EncodeError> {
        let rex_w = size_32_or_64("fsgsbase", size)?;
        let ext = match op {
            AsmFsGsBaseOp::Rdfsbase => 0u8,
            AsmFsGsBaseOp::Rdgsbase => 1u8,
            AsmFsGsBaseOp::Wrfsbase => 2u8,
            AsmFsGsBaseOp::Wrgsbase => 3u8,
        };
        self.encoder_mut().emit_raw(&[0xF3]);
        self.emit_ext_rex(rex_w, false, false, reg.high_bit(), false);
        self.encoder_mut()
            .emit_raw(&[0x0F, 0xAE, 0xC0 | (ext << 3) | reg.low3()]);
        Ok(())
    }

    // =========================================================================
    // Atomics, MOVBE, Cache/Prefetch/XSAVE, ADX, Push/Pop Mem
    // =========================================================================

    /// `[hle] [lock] cmpxchg16b [mem]` (`REX.W 0F C7 /1`).
    pub(crate) fn cmpxchg16b_rmem(
        &mut self,
        mem: ResolvedMem,
        lock: bool,
        hle: Option<u8>,
    ) -> Result<(), EncodeError> {
        if hle.is_none()
            && let ResolvedMem::Mem(m) = mem
        {
            return self.cmpxchg16b(m, lock);
        }
        self.emit_ext_gpr_rm(
            ExtGprOp {
                hle_prefix: hle,
                lock,
                ..ExtGprOp::new(false, true, &[0x0F, 0xC7])
            },
            1,
            false,
            ResolvedGprRm::Mem(mem),
            0,
        )
    }

    /// `[hle] [lock] cmpxchg8b [mem]` (`0F C7 /1`, `REX.W = 0`).
    pub(crate) fn cmpxchg8b_rmem(
        &mut self,
        mem: ResolvedMem,
        lock: bool,
        hle: Option<u8>,
    ) -> Result<(), EncodeError> {
        self.emit_ext_gpr_rm(
            ExtGprOp {
                hle_prefix: hle,
                lock,
                ..ExtGprOp::new(false, false, &[0x0F, 0xC7])
            },
            1,
            false,
            ResolvedGprRm::Mem(mem),
            0,
        )
    }

    /// `movbe r, [mem]` (`0F 38 F0 /r`) or `movbe [mem], r` (`0F 38 F1 /r`).
    pub(crate) fn movbe_rmem(
        &mut self,
        size: GprSize,
        reg: Gpr,
        mem: ResolvedMem,
        is_store: bool,
    ) -> Result<(), EncodeError> {
        let (p66, rex_w) = non_byte_ext("movbe", size)?;
        let op3 = if is_store { 0xF1u8 } else { 0xF0u8 };
        self.emit_ext_gpr_rm(
            ExtGprOp::new(p66, rex_w, &[0x0F, 0x38, op3]),
            reg.low3(),
            reg.high_bit(),
            ResolvedGprRm::Mem(mem),
            0,
        )
    }

    /// `adcx` (`66 0F 38 F6 /r`) or `adox` (`F3 0F 38 F6 /r`).
    pub(crate) fn adx_rm(
        &mut self,
        is_adox: bool,
        size: GprSize,
        dst: Gpr,
        src: ResolvedGprRm,
    ) -> Result<(), EncodeError> {
        let rex_w = size_32_or_64(if is_adox { "adox" } else { "adcx" }, size)?;
        let (p66, mandatory) = if is_adox {
            (false, Some(0xF3))
        } else {
            (true, None)
        };
        self.emit_ext_gpr_rm(
            ExtGprOp {
                mandatory,
                ..ExtGprOp::new(p66, rex_w, &[0x0F, 0x38, 0xF6])
            },
            dst.low3(),
            dst.high_bit(),
            src,
            0,
        )
    }

    /// `prefetchnta`/`prefetcht0`/`prefetcht1`/`prefetcht2`/`prefetchw` with [`ResolvedMem`].
    pub(crate) fn prefetch_rmem(&mut self, rw_loc: u8, mem: ResolvedMem) -> Result<(), EncodeError> {
        match mem {
            ResolvedMem::Mem(m) => self.prefetch(rw_loc, m),
            seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_)) => {
                let write = (rw_loc & 1) != 0;
                if write {
                    self.emit_ext_gpr_rm(
                        ExtGprOp::new(false, false, &[0x0F, 0x0D]),
                        1,
                        false,
                        ResolvedGprRm::Mem(seg),
                        0,
                    )
                } else {
                    let ext = match (rw_loc >> 1) & 3 {
                        0 => 0,
                        1 => 3,
                        2 => 2,
                        _ => 1,
                    };
                    self.emit_ext_gpr_rm(
                        ExtGprOp::new(false, false, &[0x0F, 0x18]),
                        ext,
                        false,
                        ResolvedGprRm::Mem(seg),
                        0,
                    )
                }
            }
        }
    }

    /// `clflush` (`0F AE /7`), `clflushopt` (`66 0F AE /7`), `clwb` (`66 0F AE /6`).
    pub(crate) fn cache_line_rmem(
        &mut self,
        p66: bool,
        ext: u8,
        mem: ResolvedMem,
    ) -> Result<(), EncodeError> {
        self.emit_ext_gpr_rm(
            ExtGprOp::new(p66, false, &[0x0F, 0xAE]),
            ext,
            false,
            ResolvedGprRm::Mem(mem),
            0,
        )
    }

    /// `xsave`/`xsave64` (`/4`) or `xrstor`/`xrstor64` (`/5`).
    pub(crate) fn xsave_rmem(
        &mut self,
        is_rstor: bool,
        rex_w: bool,
        mem: ResolvedMem,
    ) -> Result<(), EncodeError> {
        self.emit_ext_gpr_rm(
            ExtGprOp::new(false, rex_w, &[0x0F, 0xAE]),
            if is_rstor { 5 } else { 4 },
            false,
            ResolvedGprRm::Mem(mem),
            0,
        )
    }

    /// `push qword ptr [mem]` (`FF /6`).
    pub(crate) fn push_rmem(&mut self, mem: ResolvedMem) -> Result<(), EncodeError> {
        self.emit_ext_gpr_rm(
            ExtGprOp::new(false, false, &[0xFF]),
            6,
            false,
            ResolvedGprRm::Mem(mem),
            0,
        )
    }

    /// `pop qword ptr [mem]` (`8F /0`).
    pub(crate) fn pop_rmem(&mut self, mem: ResolvedMem) -> Result<(), EncodeError> {
        self.emit_ext_gpr_rm(
            ExtGprOp::new(false, false, &[0x8F]),
            0,
            false,
            ResolvedGprRm::Mem(mem),
            0,
        )
    }

    // =========================================================================
    // AVX-512 Opmask ALU & Memory KMOV
    // =========================================================================

    /// `kmov{b,w,d,q} kN, [mem]` (`0x90`) or `[mem], kN` (`0x91`).
    pub(crate) fn kmov_rmem(
        &mut self,
        width: AsmKWidth,
        k: KReg,
        mem: ResolvedMem,
        is_store: bool,
    ) -> Result<(), EncodeError> {
        let (pp, w) = kwidth_pp_w(width);
        let op = if is_store { 0x91u8 } else { 0x90u8 };
        self.emit_ext_vex_mem(1, pp, w, false, op, k.enc(), false, 0, mem, None)
    }

    /// 3-operand opmask ALU (`kand*`/`kandn*`/`kor*`/`kxor*`/`kxnor*`/`kadd*`, `VEX.L1`).
    pub(crate) fn kbinop(
        &mut self,
        op: AsmKBinOp,
        width: AsmKWidth,
        dst: KReg,
        src1: KReg,
        src2: KReg,
    ) {
        let (pp, w) = kwidth_pp_w(width);
        let opcode = match op {
            AsmKBinOp::Kand => 0x41u8,
            AsmKBinOp::Kandn => 0x42u8,
            AsmKBinOp::Kor => 0x45u8,
            AsmKBinOp::Kxnor => 0x46u8,
            AsmKBinOp::Kxor => 0x47u8,
            AsmKBinOp::Kadd => 0x4Au8,
        };
        self.emit_ext_vex(1, pp, w, true, false, false, false, src1.enc());
        self.encoder_mut()
            .emit_raw(&[opcode, 0xC0 | (dst.enc() << 3) | src2.enc()]);
    }

    /// 2-operand opmask op (`knot*`=`0x44`, `kortest*`=`0x98`, `ktest*`=`0x99`, `VEX.L0`).
    pub(crate) fn kunop(&mut self, op: AsmKUnOp, width: AsmKWidth, dst: KReg, src: KReg) {
        let (pp, w) = kwidth_pp_w(width);
        let opcode = match op {
            AsmKUnOp::Knot => 0x44u8,
            AsmKUnOp::Kortest => 0x98u8,
            AsmKUnOp::Ktest => 0x99u8,
        };
        self.emit_ext_vex(1, pp, w, false, false, false, false, 0);
        self.encoder_mut()
            .emit_raw(&[opcode, 0xC0 | (dst.enc() << 3) | src.enc()]);
    }

    /// Opmask shift by imm8 (`kshiftl{b,w,d,q}` / `kshiftr{b,w,d,q}`, `VEX.L0.66.0F3A`).
    pub(crate) fn kshift(&mut self, left: bool, width: AsmKWidth, dst: KReg, src: KReg, imm: u8) {
        let (w, opcode) = match (left, width) {
            (false, AsmKWidth::B) => (false, 0x30u8),
            (false, AsmKWidth::W) => (true, 0x30u8),
            (false, AsmKWidth::D) => (false, 0x31u8),
            (false, AsmKWidth::Q) => (true, 0x31u8),
            (true, AsmKWidth::B) => (false, 0x32u8),
            (true, AsmKWidth::W) => (true, 0x32u8),
            (true, AsmKWidth::D) => (false, 0x33u8),
            (true, AsmKWidth::Q) => (true, 0x33u8),
        };
        self.emit_ext_vex(3, 1, w, false, false, false, false, 0);
        self.encoder_mut()
            .emit_raw(&[opcode, 0xC0 | (dst.enc() << 3) | src.enc(), imm]);
    }

    /// Opmask unpack (`kunpckbw`/`kunpckwd`/`kunpckdq`, `VEX.L1 4B`).
    pub(crate) fn kunpck(&mut self, kind: AsmKUnpckKind, dst: KReg, src1: KReg, src2: KReg) {
        let (pp, w) = match kind {
            AsmKUnpckKind::Bw => (1, false),
            AsmKUnpckKind::Wd => (0, false),
            AsmKUnpckKind::Dq => (0, true),
        };
        self.emit_ext_vex(1, pp, w, true, false, false, false, src1.enc());
        self.encoder_mut()
            .emit_raw(&[0x4B, 0xC0 | (dst.enc() << 3) | src2.enc()]);
    }

    // =========================================================================
    // Unified ResolvedMem / ResolvedGprRm Wrappers (Delegation + SegAbs)
    // =========================================================================

    pub(crate) fn mov_r_rmem(
        &mut self,
        size: GprSize,
        dst: Gpr,
        mem: ResolvedMem,
    ) -> Result<(), EncodeError> {
        match mem {
            ResolvedMem::Mem(m) => self.mov_rm(size, dst, m),
            seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_)) => {
                let (p66, rex_w, op, is_byte) = match size {
                    GprSize::B8 => (false, false, 0x8Au8, true),
                    GprSize::B16 => (true, false, 0x8Bu8, false),
                    GprSize::B32 => (false, false, 0x8Bu8, false),
                    GprSize::B64 => (false, true, 0x8Bu8, false),
                };
                self.emit_ext_gpr_rm(
                    ExtGprOp {
                        force_rex_reg: is_byte && dst.needs_rex_for_byte(),
                        ..ExtGprOp::new(p66, rex_w, &[op])
                    },
                    dst.low3(),
                    dst.high_bit(),
                    ResolvedGprRm::Mem(seg),
                    0,
                )
            }
        }
    }

    pub(crate) fn mov_rmem_r(
        &mut self,
        size: GprSize,
        mem: ResolvedMem,
        src: Gpr,
    ) -> Result<(), EncodeError> {
        match mem {
            ResolvedMem::Mem(m) => self.mov_mr(size, m, src),
            seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_)) => {
                let (p66, rex_w, op, is_byte) = match size {
                    GprSize::B8 => (false, false, 0x88u8, true),
                    GprSize::B16 => (true, false, 0x89u8, false),
                    GprSize::B32 => (false, false, 0x89u8, false),
                    GprSize::B64 => (false, true, 0x89u8, false),
                };
                self.emit_ext_gpr_rm(
                    ExtGprOp {
                        force_rex_reg: is_byte && src.needs_rex_for_byte(),
                        ..ExtGprOp::new(p66, rex_w, &[op])
                    },
                    src.low3(),
                    src.high_bit(),
                    ResolvedGprRm::Mem(seg),
                    0,
                )
            }
        }
    }

    pub(crate) fn mov_rmem_i(
        &mut self,
        size: GprSize,
        mem: ResolvedMem,
        imm: i32,
    ) -> Result<(), EncodeError> {
        match mem {
            ResolvedMem::Mem(m) => self.mov_mi(size, m, imm),
            seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_)) => {
                let (p66, rex_w, op, imm_bytes) = match size {
                    GprSize::B8 => (false, false, 0xC6u8, 1u8),
                    GprSize::B16 => (true, false, 0xC7u8, 2u8),
                    GprSize::B32 => (false, false, 0xC7u8, 4u8),
                    GprSize::B64 => (false, true, 0xC7u8, 4u8),
                };
                self.emit_ext_gpr_rm(
                    ExtGprOp::new(p66, rex_w, &[op]),
                    0,
                    false,
                    ResolvedGprRm::Mem(seg),
                    imm_bytes,
                )?;
                self.emit_imm_bytes(imm, imm_bytes);
                Ok(())
            }
        }
    }

    fn emit_imm_bytes(&mut self, imm: i32, bytes: u8) {
        match bytes {
            1 => self.encoder_mut().emit_raw(&[imm as u8]),
            2 => self.encoder_mut().emit_raw(&(imm as u16).to_le_bytes()),
            4 => self.encoder_mut().emit_raw(&(imm as u32).to_le_bytes()),
            _ => {}
        }
    }

    pub(crate) fn alu_r_rmem(
        &mut self,
        op: AluOp,
        size: GprSize,
        dst: Gpr,
        mem: ResolvedMem,
    ) -> Result<(), EncodeError> {
        match mem {
            ResolvedMem::Mem(m) => self.alu_rm(op, size, dst, m),
            seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_)) => {
                let base = op.ext() << 3;
                let (p66, rex_w, opc, is_byte) = match size {
                    GprSize::B8 => (false, false, base + 2, true),
                    GprSize::B16 => (true, false, base + 3, false),
                    GprSize::B32 => (false, false, base + 3, false),
                    GprSize::B64 => (false, true, base + 3, false),
                };
                self.emit_ext_gpr_rm(
                    ExtGprOp {
                        force_rex_reg: is_byte && dst.needs_rex_for_byte(),
                        ..ExtGprOp::new(p66, rex_w, &[opc])
                    },
                    dst.low3(),
                    dst.high_bit(),
                    ResolvedGprRm::Mem(seg),
                    0,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn alu_rmem_r_prefixed(
        &mut self,
        op: AluOp,
        size: GprSize,
        mem: ResolvedMem,
        src: Gpr,
        lock: bool,
        hle: Option<u8>,
    ) -> Result<(), EncodeError> {
        match mem {
            ResolvedMem::Mem(m) => self.alu_mr_prefixed(op, size, m, src, lock, hle),
            seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_)) => {
                let base = op.ext() << 3;
                let (p66, rex_w, opc, is_byte) = match size {
                    GprSize::B8 => (false, false, base, true),
                    GprSize::B16 => (true, false, base + 1, false),
                    GprSize::B32 => (false, false, base + 1, false),
                    GprSize::B64 => (false, true, base + 1, false),
                };
                self.emit_ext_gpr_rm(
                    ExtGprOp {
                        hle_prefix: hle,
                        lock,
                        force_rex_reg: is_byte && src.needs_rex_for_byte(),
                        ..ExtGprOp::new(p66, rex_w, &[opc])
                    },
                    src.low3(),
                    src.high_bit(),
                    ResolvedGprRm::Mem(seg),
                    0,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn alu_rmem_i_prefixed(
        &mut self,
        op: AluOp,
        size: GprSize,
        dst: ResolvedGprRm,
        imm: i32,
        lock: bool,
        hle: Option<u8>,
    ) -> Result<(), EncodeError> {
        match dst {
            ResolvedGprRm::Reg(r) => self.alu_ri_prefixed(op, size, GprRm::Reg(r), imm, lock, hle),
            ResolvedGprRm::Mem(ResolvedMem::Mem(m)) => {
                self.alu_ri_prefixed(op, size, GprRm::Mem(m), imm, lock, hle)
            }
            ResolvedGprRm::Mem(seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_))) => {
                let (p66, rex_w, opc, imm_bytes) = match size {
                    GprSize::B8 => (false, false, 0x80u8, 1u8),
                    GprSize::B16 => {
                        if (-128..=127).contains(&imm) {
                            (true, false, 0x83u8, 1u8)
                        } else {
                            (true, false, 0x81u8, 2u8)
                        }
                    }
                    GprSize::B32 => {
                        if (-128..=127).contains(&imm) {
                            (false, false, 0x83u8, 1u8)
                        } else {
                            (false, false, 0x81u8, 4u8)
                        }
                    }
                    GprSize::B64 => {
                        if (-128..=127).contains(&imm) {
                            (false, true, 0x83u8, 1u8)
                        } else {
                            (false, true, 0x81u8, 4u8)
                        }
                    }
                };
                self.emit_ext_gpr_rm(
                    ExtGprOp {
                        hle_prefix: hle,
                        lock,
                        ..ExtGprOp::new(p66, rex_w, &[opc])
                    },
                    op.ext(),
                    false,
                    ResolvedGprRm::Mem(seg),
                    imm_bytes,
                )?;
                self.emit_imm_bytes(imm, imm_bytes);
                Ok(())
            }
        }
    }

    pub(crate) fn test_rmem_r(
        &mut self,
        size: GprSize,
        dst: ResolvedGprRm,
        src: Gpr,
    ) -> Result<(), EncodeError> {
        match dst {
            ResolvedGprRm::Reg(r) => self.test_rr(size, r, src),
            ResolvedGprRm::Mem(ResolvedMem::Mem(m)) => self.test_rm(size, GprRm::Mem(m), src),
            ResolvedGprRm::Mem(seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_))) => {
                let (p66, rex_w, op, is_byte) = match size {
                    GprSize::B8 => (false, false, 0x84u8, true),
                    GprSize::B16 => (true, false, 0x85u8, false),
                    GprSize::B32 => (false, false, 0x85u8, false),
                    GprSize::B64 => (false, true, 0x85u8, false),
                };
                self.emit_ext_gpr_rm(
                    ExtGprOp {
                        force_rex_reg: is_byte && src.needs_rex_for_byte(),
                        ..ExtGprOp::new(p66, rex_w, &[op])
                    },
                    src.low3(),
                    src.high_bit(),
                    ResolvedGprRm::Mem(seg),
                    0,
                )
            }
        }
    }

    pub(crate) fn test_rmem_i(
        &mut self,
        size: GprSize,
        dst: ResolvedGprRm,
        imm: i32,
    ) -> Result<(), EncodeError> {
        match dst {
            ResolvedGprRm::Reg(r) => self.test_ri(size, GprRm::Reg(r), imm),
            ResolvedGprRm::Mem(ResolvedMem::Mem(m)) => self.test_ri(size, GprRm::Mem(m), imm),
            ResolvedGprRm::Mem(seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_))) => {
                let (p66, rex_w, op, imm_bytes) = match size {
                    GprSize::B8 => (false, false, 0xF6u8, 1u8),
                    GprSize::B16 => (true, false, 0xF7u8, 2u8),
                    GprSize::B32 => (false, false, 0xF7u8, 4u8),
                    GprSize::B64 => (false, true, 0xF7u8, 4u8),
                };
                self.emit_ext_gpr_rm(
                    ExtGprOp::new(p66, rex_w, &[op]),
                    0,
                    false,
                    ResolvedGprRm::Mem(seg),
                    imm_bytes,
                )?;
                self.emit_imm_bytes(imm, imm_bytes);
                Ok(())
            }
        }
    }

    pub(crate) fn unary_rmem_prefixed(
        &mut self,
        op: AsmUnOp,
        size: GprSize,
        mem: ResolvedMem,
        lock: bool,
        hle: Option<u8>,
    ) -> Result<(), EncodeError> {
        match op {
            AsmUnOp::Push => return self.push_rmem(mem),
            AsmUnOp::Pop => return self.pop_rmem(mem),
            AsmUnOp::Bswap => {
                return Err(EncodeError::InvalidOperandSize { op: "bswap", size });
            }
            _ => {}
        }
        if let ResolvedMem::Mem(m) = mem {
            let rm = GprRm::Mem(m);
            return match op {
                AsmUnOp::Inc => self.inc_rm_prefixed(size, rm, lock, hle),
                AsmUnOp::Dec => self.dec_rm_prefixed(size, rm, lock, hle),
                AsmUnOp::Neg => self.neg_prefixed(size, rm, lock, hle),
                AsmUnOp::Not => self.not_prefixed(size, rm, lock, hle),
                AsmUnOp::Div => self.div_r(size, rm),
                AsmUnOp::Idiv => self.idiv_r(size, rm),
                AsmUnOp::Mul => self.mul_r(size, rm),
                AsmUnOp::Imul => self.imul_r(size, rm),
                _ => unreachable!(),
            };
        }
        let (opc_b, opc_w, ext) = match op {
            AsmUnOp::Inc => (0xFEu8, 0xFFu8, 0u8),
            AsmUnOp::Dec => (0xFEu8, 0xFFu8, 1u8),
            AsmUnOp::Not => (0xF6u8, 0xF7u8, 2u8),
            AsmUnOp::Neg => (0xF6u8, 0xF7u8, 3u8),
            AsmUnOp::Mul => (0xF6u8, 0xF7u8, 4u8),
            AsmUnOp::Imul => (0xF6u8, 0xF7u8, 5u8),
            AsmUnOp::Div => (0xF6u8, 0xF7u8, 6u8),
            AsmUnOp::Idiv => (0xF6u8, 0xF7u8, 7u8),
            _ => unreachable!(),
        };
        let (p66, rex_w, opc) = match size {
            GprSize::B8 => (false, false, opc_b),
            GprSize::B16 => (true, false, opc_w),
            GprSize::B32 => (false, false, opc_w),
            GprSize::B64 => (false, true, opc_w),
        };
        self.emit_ext_gpr_rm(
            ExtGprOp {
                hle_prefix: hle,
                lock,
                ..ExtGprOp::new(p66, rex_w, &[opc])
            },
            ext,
            false,
            ResolvedGprRm::Mem(mem),
            0,
        )
    }

    pub(crate) fn shift_rmem_imm(
        &mut self,
        op: ShiftOp,
        size: GprSize,
        dst: ResolvedMem,
        count: u8,
    ) -> Result<(), EncodeError> {
        match dst {
            ResolvedMem::Mem(m) => self.shift_imm(op, size, GprRm::Mem(m), count),
            seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_)) => {
                let (p66, rex_w, opc, has_imm) = match (size, count == 1) {
                    (GprSize::B8, true) => (false, false, 0xD0u8, false),
                    (GprSize::B8, false) => (false, false, 0xC0u8, true),
                    (GprSize::B16, true) => (true, false, 0xD1u8, false),
                    (GprSize::B16, false) => (true, false, 0xC1u8, true),
                    (GprSize::B32, true) => (false, false, 0xD1u8, false),
                    (GprSize::B32, false) => (false, false, 0xC1u8, true),
                    (GprSize::B64, true) => (false, true, 0xD1u8, false),
                    (GprSize::B64, false) => (false, true, 0xC1u8, true),
                };
                self.emit_ext_gpr_rm(
                    ExtGprOp::new(p66, rex_w, &[opc]),
                    op.ext(),
                    false,
                    ResolvedGprRm::Mem(seg),
                    u8::from(has_imm),
                )?;
                if has_imm {
                    self.encoder_mut().emit_raw(&[count]);
                }
                Ok(())
            }
        }
    }

    pub(crate) fn shift_rmem_cl(
        &mut self,
        op: ShiftOp,
        size: GprSize,
        dst: ResolvedMem,
    ) -> Result<(), EncodeError> {
        match dst {
            ResolvedMem::Mem(m) => self.shift_cl(op, size, GprRm::Mem(m)),
            seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_)) => {
                let (p66, rex_w, opc) = match size {
                    GprSize::B8 => (false, false, 0xD2u8),
                    GprSize::B16 => (true, false, 0xD3u8),
                    GprSize::B32 => (false, false, 0xD3u8),
                    GprSize::B64 => (false, true, 0xD3u8),
                };
                self.emit_ext_gpr_rm(
                    ExtGprOp::new(p66, rex_w, &[opc]),
                    op.ext(),
                    false,
                    ResolvedGprRm::Mem(seg),
                    0,
                )
            }
        }
    }

    pub(crate) fn imul_r_rmem(
        &mut self,
        size: GprSize,
        dst: Gpr,
        mem: ResolvedMem,
    ) -> Result<(), EncodeError> {
        match mem {
            ResolvedMem::Mem(m) => self.imul_rr(size, dst, GprRm::Mem(m)),
            seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_)) => {
                let (p66, rex_w) = non_byte_ext("imul", size)?;
                self.emit_ext_gpr_rm(
                    ExtGprOp::new(p66, rex_w, &[0x0F, 0xAF]),
                    dst.low3(),
                    dst.high_bit(),
                    ResolvedGprRm::Mem(seg),
                    0,
                )
            }
        }
    }

    pub(crate) fn imul_r_rmem_i(
        &mut self,
        size: GprSize,
        dst: Gpr,
        mem: ResolvedMem,
        imm: i32,
    ) -> Result<(), EncodeError> {
        match mem {
            ResolvedMem::Mem(m) => self.imul_rri(size, dst, GprRm::Mem(m), imm),
            seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_)) => {
                let (p66, rex_w) = non_byte_ext("imul", size)?;
                let (opc, imm_bytes) = if (-128..=127).contains(&imm) {
                    (0x6Bu8, 1u8)
                } else if size == GprSize::B16 {
                    (0x69u8, 2u8)
                } else {
                    (0x69u8, 4u8)
                };
                self.emit_ext_gpr_rm(
                    ExtGprOp::new(p66, rex_w, &[opc]),
                    dst.low3(),
                    dst.high_bit(),
                    ResolvedGprRm::Mem(seg),
                    imm_bytes,
                )?;
                self.emit_imm_bytes(imm, imm_bytes);
                Ok(())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn xchg_r_rmem_prefixed(
        &mut self,
        size: GprSize,
        reg: Gpr,
        mem: ResolvedMem,
        lock: bool,
        hle: Option<u8>,
    ) -> Result<(), EncodeError> {
        match mem {
            ResolvedMem::Mem(m) => self.xchg_rm_prefixed(size, reg, GprRm::Mem(m), lock, hle),
            seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_)) => {
                let (p66, rex_w, opc, is_byte) = match size {
                    GprSize::B8 => (false, false, 0x86u8, true),
                    GprSize::B16 => (true, false, 0x87u8, false),
                    GprSize::B32 => (false, false, 0x87u8, false),
                    GprSize::B64 => (false, true, 0x87u8, false),
                };
                self.emit_ext_gpr_rm(
                    ExtGprOp {
                        hle_prefix: hle,
                        lock,
                        force_rex_reg: is_byte && reg.needs_rex_for_byte(),
                        ..ExtGprOp::new(p66, rex_w, &[opc])
                    },
                    reg.low3(),
                    reg.high_bit(),
                    ResolvedGprRm::Mem(seg),
                    0,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn xadd_rmem_r_prefixed(
        &mut self,
        size: GprSize,
        mem: ResolvedMem,
        src: Gpr,
        lock: bool,
        hle: Option<u8>,
    ) -> Result<(), EncodeError> {
        match mem {
            ResolvedMem::Mem(m) => self.xadd_prefixed(size, GprRm::Mem(m), src, lock, hle),
            seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_)) => {
                let (p66, rex_w, op2, is_byte) = match size {
                    GprSize::B8 => (false, false, 0xC0u8, true),
                    GprSize::B16 => (true, false, 0xC1u8, false),
                    GprSize::B32 => (false, false, 0xC1u8, false),
                    GprSize::B64 => (false, true, 0xC1u8, false),
                };
                self.emit_ext_gpr_rm(
                    ExtGprOp {
                        hle_prefix: hle,
                        lock,
                        force_rex_reg: is_byte && src.needs_rex_for_byte(),
                        ..ExtGprOp::new(p66, rex_w, &[0x0F, op2])
                    },
                    src.low3(),
                    src.high_bit(),
                    ResolvedGprRm::Mem(seg),
                    0,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cmpxchg_rmem_r_prefixed(
        &mut self,
        size: GprSize,
        mem: ResolvedMem,
        src: Gpr,
        lock: bool,
        hle: Option<u8>,
    ) -> Result<(), EncodeError> {
        match mem {
            ResolvedMem::Mem(m) => self.cmpxchg_prefixed(size, GprRm::Mem(m), src, lock, hle),
            seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_)) => {
                let (p66, rex_w, op2, is_byte) = match size {
                    GprSize::B8 => (false, false, 0xB0u8, true),
                    GprSize::B16 => (true, false, 0xB1u8, false),
                    GprSize::B32 => (false, false, 0xB1u8, false),
                    GprSize::B64 => (false, true, 0xB1u8, false),
                };
                self.emit_ext_gpr_rm(
                    ExtGprOp {
                        hle_prefix: hle,
                        lock,
                        force_rex_reg: is_byte && src.needs_rex_for_byte(),
                        ..ExtGprOp::new(p66, rex_w, &[0x0F, op2])
                    },
                    src.low3(),
                    src.high_bit(),
                    ResolvedGprRm::Mem(seg),
                    0,
                )
            }
        }
    }

    /// `bt`/`bts`/`btr`/`btc` reg form (`op2` in `0xA3/0xAB/0xB3/0xBB`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bit_test_rmem_r(
        &mut self,
        op2: u8,
        size: GprSize,
        base: ResolvedGprRm,
        bit: Gpr,
        lock: bool,
        hle: Option<u8>,
    ) -> Result<(), EncodeError> {
        match base {
            ResolvedGprRm::Reg(r) => match op2 {
                0xA3 => self.bt_rr(size, GprRm::Reg(r), bit),
                0xAB => self.bts_rr_prefixed(size, GprRm::Reg(r), bit, lock, hle),
                0xB3 => self.btr_rr_prefixed(size, GprRm::Reg(r), bit, lock, hle),
                _ => self.btc_rr_prefixed(size, GprRm::Reg(r), bit, lock, hle),
            },
            ResolvedGprRm::Mem(ResolvedMem::Mem(m)) => match op2 {
                0xA3 => self.bt_rr(size, GprRm::Mem(m), bit),
                0xAB => self.bts_rr_prefixed(size, GprRm::Mem(m), bit, lock, hle),
                0xB3 => self.btr_rr_prefixed(size, GprRm::Mem(m), bit, lock, hle),
                _ => self.btc_rr_prefixed(size, GprRm::Mem(m), bit, lock, hle),
            },
            ResolvedGprRm::Mem(seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_))) => {
                let (p66, rex_w) = non_byte_ext("bt", size)?;
                self.emit_ext_gpr_rm(
                    ExtGprOp {
                        hle_prefix: hle,
                        lock,
                        ..ExtGprOp::new(p66, rex_w, &[0x0F, op2])
                    },
                    bit.low3(),
                    bit.high_bit(),
                    ResolvedGprRm::Mem(seg),
                    0,
                )
            }
        }
    }

    /// `bt`/`bts`/`btr`/`btc` imm8 form (`0F BA /ext ib`, `ext` in `4..=7`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bit_test_rmem_i(
        &mut self,
        ext: u8,
        size: GprSize,
        base: ResolvedGprRm,
        imm: u8,
        lock: bool,
        hle: Option<u8>,
    ) -> Result<(), EncodeError> {
        match base {
            ResolvedGprRm::Reg(r) => match ext {
                4 => self.bt_ri(size, GprRm::Reg(r), imm),
                5 => self.bts_ri_prefixed(size, GprRm::Reg(r), imm, lock, hle),
                6 => self.btr_ri_prefixed(size, GprRm::Reg(r), imm, lock, hle),
                _ => self.btc_ri_prefixed(size, GprRm::Reg(r), imm, lock, hle),
            },
            ResolvedGprRm::Mem(ResolvedMem::Mem(m)) => match ext {
                4 => self.bt_ri(size, GprRm::Mem(m), imm),
                5 => self.bts_ri_prefixed(size, GprRm::Mem(m), imm, lock, hle),
                6 => self.btr_ri_prefixed(size, GprRm::Mem(m), imm, lock, hle),
                _ => self.btc_ri_prefixed(size, GprRm::Mem(m), imm, lock, hle),
            },
            ResolvedGprRm::Mem(seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_))) => {
                let (p66, rex_w) = non_byte_ext("bt", size)?;
                self.emit_ext_gpr_rm(
                    ExtGprOp {
                        hle_prefix: hle,
                        lock,
                        ..ExtGprOp::new(p66, rex_w, &[0x0F, 0xBA])
                    },
                    ext,
                    false,
                    ResolvedGprRm::Mem(seg),
                    1,
                )?;
                self.encoder_mut().emit_raw(&[imm]);
                Ok(())
            }
        }
    }

    pub(crate) fn double_shift_rmem(
        &mut self,
        left: bool,
        size: GprSize,
        dst: ResolvedGprRm,
        src: Gpr,
        imm: Option<u8>,
    ) -> Result<(), EncodeError> {
        match dst {
            ResolvedGprRm::Reg(r) => match (left, imm) {
                (true, Some(i)) => self.shld_imm(size, GprRm::Reg(r), src, i),
                (true, None) => self.shld_cl(size, GprRm::Reg(r), src),
                (false, Some(i)) => self.shrd_imm(size, GprRm::Reg(r), src, i),
                (false, None) => self.shrd_cl(size, GprRm::Reg(r), src),
            },
            ResolvedGprRm::Mem(ResolvedMem::Mem(m)) => match (left, imm) {
                (true, Some(i)) => self.shld_imm(size, GprRm::Mem(m), src, i),
                (true, None) => self.shld_cl(size, GprRm::Mem(m), src),
                (false, Some(i)) => self.shrd_imm(size, GprRm::Mem(m), src, i),
                (false, None) => self.shrd_cl(size, GprRm::Mem(m), src),
            },
            ResolvedGprRm::Mem(seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_))) => {
                let (p66, rex_w) = non_byte_ext(if left { "shld" } else { "shrd" }, size)?;
                let op2 = match (left, imm.is_some()) {
                    (true, true) => 0xA4u8,
                    (true, false) => 0xA5u8,
                    (false, true) => 0xACu8,
                    (false, false) => 0xADu8,
                };
                self.emit_ext_gpr_rm(
                    ExtGprOp::new(p66, rex_w, &[0x0F, op2]),
                    src.low3(),
                    src.high_bit(),
                    ResolvedGprRm::Mem(seg),
                    u8::from(imm.is_some()),
                )?;
                if let Some(i) = imm {
                    self.encoder_mut().emit_raw(&[i]);
                }
                Ok(())
            }
        }
    }

    pub(crate) fn mov_extend_rmem(
        &mut self,
        signed: bool,
        dst_size: GprSize,
        dst: Gpr,
        src_size: GprSize,
        src: ResolvedGprRm,
    ) -> Result<(), EncodeError> {
        match src {
            ResolvedGprRm::Reg(r) => {
                if signed {
                    self.movsx(dst_size, dst, src_size, GprRm::Reg(r))
                } else {
                    self.movzx(dst_size, dst, src_size, GprRm::Reg(r))
                }
            }
            ResolvedGprRm::Mem(ResolvedMem::Mem(m)) => {
                if signed {
                    self.movsx(dst_size, dst, src_size, GprRm::Mem(m))
                } else {
                    self.movzx(dst_size, dst, src_size, GprRm::Mem(m))
                }
            }
            ResolvedGprRm::Mem(seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_))) => {
                if dst_size <= src_size {
                    return Err(EncodeError::InvalidOperandSize {
                        op: if signed { "movsx" } else { "movzx" },
                        size: dst_size,
                    });
                }
                if signed && src_size == GprSize::B32 && dst_size == GprSize::B64 {
                    return self.emit_ext_gpr_rm(
                        ExtGprOp::new(false, true, &[0x63]),
                        dst.low3(),
                        dst.high_bit(),
                        ResolvedGprRm::Mem(seg),
                        0,
                    );
                }
                let op2 = match (signed, src_size) {
                    (false, GprSize::B8) => 0xB6u8,
                    (false, GprSize::B16) => 0xB7u8,
                    (true, GprSize::B8) => 0xBEu8,
                    (true, GprSize::B16) => 0xBFu8,
                    _ => {
                        return Err(EncodeError::InvalidOperandSize {
                            op: if signed { "movsx" } else { "movzx" },
                            size: src_size,
                        });
                    }
                };
                self.emit_ext_gpr_rm(
                    ExtGprOp::new(dst_size == GprSize::B16, dst_size == GprSize::B64, &[0x0F, op2]),
                    dst.low3(),
                    dst.high_bit(),
                    ResolvedGprRm::Mem(seg),
                    0,
                )
            }
        }
    }

    pub(crate) fn cmovcc_rmem(
        &mut self,
        cc: Cc,
        size: GprSize,
        dst: Gpr,
        src: ResolvedGprRm,
    ) -> Result<(), EncodeError> {
        match src {
            ResolvedGprRm::Reg(r) => self.cmovcc(cc, size, dst, GprRm::Reg(r)),
            ResolvedGprRm::Mem(ResolvedMem::Mem(m)) => self.cmovcc(cc, size, dst, GprRm::Mem(m)),
            ResolvedGprRm::Mem(seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_))) => {
                let (p66, rex_w) = non_byte_ext("cmovcc", size)?;
                self.emit_ext_gpr_rm(
                    ExtGprOp::new(p66, rex_w, &[0x0F, 0x40 + cc.code()]),
                    dst.low3(),
                    dst.high_bit(),
                    ResolvedGprRm::Mem(seg),
                    0,
                )
            }
        }
    }

    pub(crate) fn setcc_rmem(&mut self, cc: Cc, dst: ResolvedGprRm) -> Result<(), EncodeError> {
        match dst {
            ResolvedGprRm::Reg(r) => self.setcc(cc, GprRm::Reg(r)),
            ResolvedGprRm::Mem(ResolvedMem::Mem(m)) => self.setcc(cc, GprRm::Mem(m)),
            ResolvedGprRm::Mem(seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_))) => self.emit_ext_gpr_rm(
                ExtGprOp::new(false, false, &[0x0F, 0x90 + cc.code()]),
                0,
                false,
                ResolvedGprRm::Mem(seg),
                0,
            ),
        }
    }

    pub(crate) fn bit_scan_rmem(
        &mut self,
        mandatory: Option<u8>,
        op2: u8,
        size: GprSize,
        dst: Gpr,
        src: ResolvedMem,
    ) -> Result<(), EncodeError> {
        match src {
            ResolvedMem::Mem(m) => match (mandatory, op2) {
                (Some(0xF3), 0xB8) => self.popcnt(size, dst, GprRm::Mem(m)),
                (Some(0xF3), 0xBD) => self.lzcnt(size, dst, GprRm::Mem(m)),
                (Some(0xF3), 0xBC) => self.tzcnt(size, dst, GprRm::Mem(m)),
                (None, 0xBC) => self.bsf(size, dst, GprRm::Mem(m)),
                _ => self.bsr(size, dst, GprRm::Mem(m)),
            },
            seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_)) => {
                let (p66, rex_w) = non_byte_ext("bitscan", size)?;
                self.emit_ext_gpr_rm(
                    ExtGprOp {
                        mandatory,
                        ..ExtGprOp::new(p66, rex_w, &[0x0F, op2])
                    },
                    dst.low3(),
                    dst.high_bit(),
                    ResolvedGprRm::Mem(seg),
                    0,
                )
            }
        }
    }

    pub(crate) fn bmi_vex3_rmem(
        &mut self,
        op: AsmBmiOp,
        size: GprSize,
        reg: Gpr,
        vvvv: Gpr,
        rm: ResolvedGprRm,
    ) -> Result<(), EncodeError> {
        match rm {
            ResolvedGprRm::Reg(r) => self.bmi_vex3_direct(op, size, reg, vvvv, GprRm::Reg(r)),
            ResolvedGprRm::Mem(ResolvedMem::Mem(m)) => {
                self.bmi_vex3_direct(op, size, reg, vvvv, GprRm::Mem(m))
            }
            ResolvedGprRm::Mem(seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_))) => {
                let w = size_32_or_64("bmi", size)?;
                let (pp, opc) = match op {
                    AsmBmiOp::Mulx => (3, 0xF6u8),
                    AsmBmiOp::Shlx => (1, 0xF7u8),
                    AsmBmiOp::Shrx => (3, 0xF7u8),
                    AsmBmiOp::Sarx => (2, 0xF7u8),
                    AsmBmiOp::Andn => (0, 0xF2u8),
                    AsmBmiOp::Bzhi => (0, 0xF5u8),
                    AsmBmiOp::Pdep => (3, 0xF5u8),
                    AsmBmiOp::Pext => (2, 0xF5u8),
                    AsmBmiOp::Bextr => (0, 0xF7u8),
                };
                self.emit_ext_vex_mem(2, pp, w, false, opc, reg.low3(), reg.high_bit(), vvvv.enc(), seg, None)
            }
        }
    }

    fn bmi_vex3_direct(
        &mut self,
        op: AsmBmiOp,
        size: GprSize,
        reg: Gpr,
        vvvv: Gpr,
        rm: GprRm,
    ) -> Result<(), EncodeError> {
        match op {
            AsmBmiOp::Mulx => self.mulx(size, reg, vvvv, rm),
            AsmBmiOp::Shlx => self.shlx(size, reg, rm, vvvv),
            AsmBmiOp::Shrx => self.shrx(size, reg, rm, vvvv),
            AsmBmiOp::Sarx => self.sarx(size, reg, rm, vvvv),
            AsmBmiOp::Andn => self.andn(size, reg, vvvv, rm),
            AsmBmiOp::Bzhi => self.bzhi(size, reg, rm, vvvv),
            AsmBmiOp::Pdep => self.pdep(size, reg, vvvv, rm),
            AsmBmiOp::Pext => self.pext(size, reg, vvvv, rm),
            AsmBmiOp::Bextr => self.bextr(size, reg, rm, vvvv),
        }
    }

    pub(crate) fn rorx_rmem(
        &mut self,
        size: GprSize,
        dst: Gpr,
        src: ResolvedGprRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        match src {
            ResolvedGprRm::Reg(r) => self.rorx(size, dst, GprRm::Reg(r), imm),
            ResolvedGprRm::Mem(ResolvedMem::Mem(m)) => self.rorx(size, dst, GprRm::Mem(m), imm),
            ResolvedGprRm::Mem(seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_))) => {
                let w = size_32_or_64("rorx", size)?;
                self.emit_ext_vex_mem(3, 3, w, false, 0xF0, dst.low3(), dst.high_bit(), 0, seg, Some(imm))
            }
        }
    }

    pub(crate) fn bmi1_un_rmem(
        &mut self,
        op: AsmBmi1UnOp,
        size: GprSize,
        dst: Gpr,
        src: ResolvedGprRm,
    ) -> Result<(), EncodeError> {
        match src {
            ResolvedGprRm::Reg(r) => match op {
                AsmBmi1UnOp::Blsi => self.blsi(size, dst, GprRm::Reg(r)),
                AsmBmi1UnOp::Blsmsk => self.blsmsk(size, dst, GprRm::Reg(r)),
                AsmBmi1UnOp::Blsr => self.blsr(size, dst, GprRm::Reg(r)),
            },
            ResolvedGprRm::Mem(ResolvedMem::Mem(m)) => match op {
                AsmBmi1UnOp::Blsi => self.blsi(size, dst, GprRm::Mem(m)),
                AsmBmi1UnOp::Blsmsk => self.blsmsk(size, dst, GprRm::Mem(m)),
                AsmBmi1UnOp::Blsr => self.blsr(size, dst, GprRm::Mem(m)),
            },
            ResolvedGprRm::Mem(seg @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_))) => {
                let w = size_32_or_64("bmi1", size)?;
                let ext = match op {
                    AsmBmi1UnOp::Blsr => 1u8,
                    AsmBmi1UnOp::Blsmsk => 2u8,
                    AsmBmi1UnOp::Blsi => 3u8,
                };
                self.emit_ext_vex_mem(2, 0, w, false, 0xF3, ext, false, dst.enc(), seg, None)
            }
        }
    }

    /// `lea r, [mem32]` (`[67] [66|REX.W] 8D /r`).
    pub(crate) fn lea_rmem(
        &mut self,
        size: GprSize,
        dst: Gpr,
        mem: ResolvedMem,
    ) -> Result<(), EncodeError> {
        let (p66, rex_w) = non_byte_ext("lea", size)?;
        self.emit_ext_gpr_rm(
            ExtGprOp::new(p66, rex_w, &[0x8D]),
            dst.low3(),
            dst.high_bit(),
            ResolvedGprRm::Mem(mem),
            0,
        )
    }

    /// Vector load/store for `SegAbs` or `Mem32` (used by `emit/inline_asm_ext.rs`).
    pub(crate) fn sse_vec_ext_mem(
        &mut self,
        prefix: Option<u8>,
        opcodes: &[u8],
        reg: VecReg,
        mem: ResolvedMem,
    ) -> Result<(), EncodeError> {
        if reg.enc() >= 16 {
            return Err(EncodeError::VecRegRequiresEvex { reg });
        }
        let prepared = prepare_ext_mem(mem, 0)?;
        if let Some(seg) = prepared.seg {
            self.encoder_mut().emit_raw(&[seg as u8]);
        }
        if prepared.addr32 {
            self.encoder_mut().emit_raw(&[0x67]);
        }
        if let Some(p) = prefix {
            self.encoder_mut().emit_raw(&[p]);
        }
        self.emit_ext_rex(false, reg.bit3(), prepared.x_bit, prepared.b_bit, false);
        self.encoder_mut().emit_raw(opcodes);
        self.emit_prepared_ext_mem(reg.low3(), prepared);
        Ok(())
    }

    /// VEX vector load/store for `SegAbs` or `Mem32`.
    pub(crate) fn vex_vec_ext_mem(
        &mut self,
        width: VecWidth,
        pp: u8,
        opcode: u8,
        reg: VecReg,
        mem: ResolvedMem,
    ) -> Result<(), EncodeError> {
        if reg.enc() >= 16 {
            return Err(EncodeError::VecRegRequiresEvex { reg });
        }
        let l = match width {
            VecWidth::V128 => false,
            VecWidth::V256 => true,
            VecWidth::V512 => return Err(EncodeError::WidthRequiresEvex { width }),
        };
        self.emit_ext_vex_mem(
            1,
            pp,
            false,
            l,
            opcode,
            reg.low3(),
            reg.bit3(),
            0,
            mem,
            None,
        )
    }

    /// Converts a [`ResolvedVecRm`] into a standard [`VecRm`] when plain 64-bit [`ResolvedMem::Mem`].
    #[inline]
    pub(crate) fn as_std_vec_rm(rm: ResolvedVecRm) -> Option<VecRm> {
        match rm {
            ResolvedVecRm::Reg(v) => Some(VecRm::Reg(v)),
            ResolvedVecRm::Mem(ResolvedMem::Mem(m)) => Some(VecRm::Mem(m)),
            ResolvedVecRm::Mem(ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_)) => None,
        }
    }
}
