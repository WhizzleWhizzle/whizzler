//! VEX-128/VEX-256 encoders for GPR↔XMM transfers, lane extract/insert,
//! `vphminposuw`, and `vpmovzx*` widening loads.
//!
//! Emitting VEX-encoded 128-bit equivalents (`vmovd`, `vmovq`, `vpextr*`,
//! `vpinsr*`, `vphminposuw`, `vpshufd`) whenever AVX is enabled avoids Intel
//! AVX↔SSE transition penalties when live `ymm` registers hold dirty upper
//! 128-bit halves.

use crate::enc::encode::{EncodeError, Encoder, VexSpec, check_legacy_vec_reg, vex_l};
use crate::enc::regs::{Gpr, GprRm, GprSize, Mem, VecReg, VecRm, VecWidth};

fn vex_gpr_w(op: &'static str, size: GprSize) -> Result<bool, EncodeError> {
    match size {
        GprSize::B32 => Ok(false),
        GprSize::B64 => Ok(true),
        _ => Err(EncodeError::InvalidOperandSize { op, size }),
    }
}

impl Encoder {
    /// `vmovd xmm, r/m32` (`VEX.128.66.0F.W0 6E /r`).
    pub fn vmovd_to_xmm(&mut self, dst: VecReg, src: GprRm) -> Result<(), EncodeError> {
        check_legacy_vec_reg(dst)?;
        self.emit_vex_gpr_rm(
            VexSpec {
                map: 1,
                pp: 1,
                l: false,
                w: false,
                opcode: 0x6E,
            },
            dst.low3(),
            dst.bit3(),
            0,
            src,
        )
    }

    /// `vmovd r/m32, xmm` (`VEX.128.66.0F.W0 7E /r`).
    pub fn vmovd_from_xmm(&mut self, dst: GprRm, src: VecReg) -> Result<(), EncodeError> {
        check_legacy_vec_reg(src)?;
        self.emit_vex_gpr_rm(
            VexSpec {
                map: 1,
                pp: 1,
                l: false,
                w: false,
                opcode: 0x7E,
            },
            src.low3(),
            src.bit3(),
            0,
            dst,
        )
    }

    /// `vmovq xmm, r/m64` (`VEX.128.66.0F.W1 6E /r`).
    pub fn vmovq_to_xmm(&mut self, dst: VecReg, src: GprRm) -> Result<(), EncodeError> {
        check_legacy_vec_reg(dst)?;
        self.emit_vex_gpr_rm(
            VexSpec {
                map: 1,
                pp: 1,
                l: false,
                w: true,
                opcode: 0x6E,
            },
            dst.low3(),
            dst.bit3(),
            0,
            src,
        )
    }

    /// `vmovq r/m64, xmm` (`VEX.128.66.0F.W1 7E /r`).
    pub fn vmovq_from_xmm(&mut self, dst: GprRm, src: VecReg) -> Result<(), EncodeError> {
        check_legacy_vec_reg(src)?;
        self.emit_vex_gpr_rm(
            VexSpec {
                map: 1,
                pp: 1,
                l: false,
                w: true,
                opcode: 0x7E,
            },
            src.low3(),
            src.bit3(),
            0,
            dst,
        )
    }

    /// `vpextrb r/m8/32, xmm, imm8` (`VEX.128.66.0F3A.W0 14 /r ib`).
    pub fn vpextrb(&mut self, dst: GprRm, src: VecReg, imm: u8) -> Result<(), EncodeError> {
        check_legacy_vec_reg(src)?;
        self.emit_vex_gpr_rm_imm(
            VexSpec {
                map: 3,
                pp: 1,
                l: false,
                w: false,
                opcode: 0x14,
            },
            src.low3(),
            src.bit3(),
            0,
            dst,
            imm,
        )
    }

    /// `vpextrw r32, xmm, imm8` (`VEX.128.66.0F.W0 C5 /r ib`) or
    /// `vpextrw m16, xmm, imm8` (`VEX.128.66.0F3A.W0 15 /r ib`).
    pub fn vpextrw(&mut self, dst: GprRm, src: VecReg, imm: u8) -> Result<(), EncodeError> {
        check_legacy_vec_reg(src)?;
        match dst {
            GprRm::Reg(r) => {
                self.emit_vex_prefix(
                    VexSpec {
                        map: 1,
                        pp: 1,
                        l: false,
                        w: false,
                        opcode: 0xC5,
                    },
                    r.high_bit(),
                    false,
                    src.bit3(),
                    0,
                );
                self.push_u8(0xC5);
                self.emit_modrm_reg(r.low3(), src.low3());
                self.push_u8(imm);
                Ok(())
            }
            GprRm::Mem(mem) => self.emit_vex_gpr_rm_imm(
                VexSpec {
                    map: 3,
                    pp: 1,
                    l: false,
                    w: false,
                    opcode: 0x15,
                },
                src.low3(),
                src.bit3(),
                0,
                GprRm::Mem(mem),
                imm,
            ),
        }
    }

    /// `vpextrd r/m32, xmm, imm8` (`VEX.128.66.0F3A.W0 16 /r ib`).
    pub fn vpextrd(&mut self, dst: GprRm, src: VecReg, imm: u8) -> Result<(), EncodeError> {
        check_legacy_vec_reg(src)?;
        self.emit_vex_gpr_rm_imm(
            VexSpec {
                map: 3,
                pp: 1,
                l: false,
                w: false,
                opcode: 0x16,
            },
            src.low3(),
            src.bit3(),
            0,
            dst,
            imm,
        )
    }

    /// `vpextrq r/m64, xmm, imm8` (`VEX.128.66.0F3A.W1 16 /r ib`).
    pub fn vpextrq(&mut self, dst: GprRm, src: VecReg, imm: u8) -> Result<(), EncodeError> {
        check_legacy_vec_reg(src)?;
        self.emit_vex_gpr_rm_imm(
            VexSpec {
                map: 3,
                pp: 1,
                l: false,
                w: true,
                opcode: 0x16,
            },
            src.low3(),
            src.bit3(),
            0,
            dst,
            imm,
        )
    }

    /// `vpinsrb xmm1, xmm2, r/m8/32, imm8` (`VEX.128.66.0F3A.W0 20 /r ib`).
    pub fn vpinsrb(
        &mut self,
        dst: VecReg,
        src1: VecReg,
        src2: GprRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        check_legacy_vec_reg(dst)?;
        check_legacy_vec_reg(src1)?;
        self.emit_vex_gpr_rm_imm(
            VexSpec {
                map: 3,
                pp: 1,
                l: false,
                w: false,
                opcode: 0x20,
            },
            dst.low3(),
            dst.bit3(),
            src1.enc(),
            src2,
            imm,
        )
    }

    /// `vpinsrw xmm1, xmm2, r/m16/32, imm8` (`VEX.128.66.0F.W0 C4 /r ib`).
    pub fn vpinsrw(
        &mut self,
        dst: VecReg,
        src1: VecReg,
        src2: GprRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        check_legacy_vec_reg(dst)?;
        check_legacy_vec_reg(src1)?;
        self.emit_vex_gpr_rm_imm(
            VexSpec {
                map: 1,
                pp: 1,
                l: false,
                w: false,
                opcode: 0xC4,
            },
            dst.low3(),
            dst.bit3(),
            src1.enc(),
            src2,
            imm,
        )
    }

    /// `vpinsrd xmm1, xmm2, r/m32, imm8` (`VEX.128.66.0F3A.W0 22 /r ib`).
    pub fn vpinsrd(
        &mut self,
        dst: VecReg,
        src1: VecReg,
        src2: GprRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        check_legacy_vec_reg(dst)?;
        check_legacy_vec_reg(src1)?;
        self.emit_vex_gpr_rm_imm(
            VexSpec {
                map: 3,
                pp: 1,
                l: false,
                w: false,
                opcode: 0x22,
            },
            dst.low3(),
            dst.bit3(),
            src1.enc(),
            src2,
            imm,
        )
    }

    /// `vpinsrq xmm1, xmm2, r/m64, imm8` (`VEX.128.66.0F3A.W1 22 /r ib`).
    pub fn vpinsrq(
        &mut self,
        dst: VecReg,
        src1: VecReg,
        src2: GprRm,
        imm: u8,
    ) -> Result<(), EncodeError> {
        check_legacy_vec_reg(dst)?;
        check_legacy_vec_reg(src1)?;
        self.emit_vex_gpr_rm_imm(
            VexSpec {
                map: 3,
                pp: 1,
                l: false,
                w: true,
                opcode: 0x22,
            },
            dst.low3(),
            dst.bit3(),
            src1.enc(),
            src2,
            imm,
        )
    }

    /// `vphminposuw xmm1, xmm2/m128` (`VEX.128.66.0F38.WIG 41 /r`).
    pub fn vphminposuw(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_vex_vec_rm(
            VexSpec {
                map: 2,
                pp: 1,
                l: false,
                w: false,
                opcode: 0x41,
            },
            dst,
            VecReg::XMM0,
            src,
            None,
        )
    }

    /// SSE4.1 `pmovzxbd xmm, xmm/m32` (`66 0F 38 31 /r`).
    pub fn pmovzxbd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x38, 0x31], dst, src, None)
    }

    /// AVX/AVX2 `vpmovzxbd xmm/ymm, xmm/m32/m64` (`VEX.128/256.66.0F38.WIG 31 /r`).
    pub fn vpmovzxbd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        let l = vex_l(width)?;
        self.emit_vex_vec_rm(
            VexSpec {
                map: 2,
                pp: 1,
                l,
                w: false,
                opcode: 0x31,
            },
            dst,
            VecReg::XMM0,
            src,
            None,
        )
    }

    /// AVX/AVX2 `vpmovzxbw xmm/ymm, xmm/m64/m128` (`VEX.128/256.66.0F38.WIG 30 /r`).
    pub fn vpmovzxbw(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        let l = vex_l(width)?;
        self.emit_vex_vec_rm(
            VexSpec {
                map: 2,
                pp: 1,
                l,
                w: false,
                opcode: 0x30,
            },
            dst,
            VecReg::XMM0,
            src,
            None,
        )
    }

    /// AVX/AVX2 `vpmovzxwd xmm/ymm, xmm/m64/m128` (`VEX.128/256.66.0F38.WIG 33 /r`).
    pub fn vpmovzxwd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        let l = vex_l(width)?;
        self.emit_vex_vec_rm(
            VexSpec {
                map: 2,
                pp: 1,
                l,
                w: false,
                opcode: 0x33,
            },
            dst,
            VecReg::XMM0,
            src,
            None,
        )
    }

    // --- VEX scalar FP, moves, conversions, and packed-double bitwise ops ---

    /// `vmovss xmm, m32` (`VEX.LIG.F3.0F.WIG 10 /r`, `vvvv = 0`).
    pub fn vmovss_rm(&mut self, dst: VecReg, src: Mem) -> Result<(), EncodeError> {
        self.emit_vex_vec_rm(
            VexSpec { map: 1, pp: 2, l: false, w: false, opcode: 0x10 },
            dst,
            VecReg::XMM0,
            VecRm::Mem(src),
            None,
        )
    }

    /// `vmovss dst, src1, src2` (`VEX.LIG.F3.0F.WIG 10 /r`): copies lane 0 from `src2` and lanes 1..3 from `src1`.
    pub fn vmovss_rr(&mut self, dst: VecReg, src1: VecReg, src2: VecReg) -> Result<(), EncodeError> {
        self.emit_vex_vec_rm(
            VexSpec { map: 1, pp: 2, l: false, w: false, opcode: 0x10 },
            dst,
            src1,
            VecRm::Reg(src2),
            None,
        )
    }

    /// `vinsertps dst, src1, src2, imm8` (`VEX.128.66.0F3A.WIG 21 /r ib`).
    pub fn vinsertps(
        &mut self,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
        imm8: u8,
    ) -> Result<(), EncodeError> {
        self.emit_vex_vec_rm(
            VexSpec { map: 3, pp: 1, l: false, w: false, opcode: 0x21 },
            dst,
            src1,
            src2,
            Some(imm8),
        )
    }

    /// `vmovsd xmm, m64` (`VEX.LIG.F2.0F.WIG 10 /r`, `vvvv = 0`).
    pub fn vmovsd_rm(&mut self, dst: VecReg, src: Mem) -> Result<(), EncodeError> {
        self.emit_vex_vec_rm(
            VexSpec { map: 1, pp: 3, l: false, w: false, opcode: 0x10 },
            dst,
            VecReg::XMM0,
            VecRm::Mem(src),
            None,
        )
    }

    /// `vmovss m32, xmm` (`VEX.LIG.F3.0F.WIG 11 /r`, `vvvv = 0`).
    pub fn vmovss_mr(&mut self, dst: Mem, src: VecReg) -> Result<(), EncodeError> {
        self.emit_vex_vec_rm(
            VexSpec { map: 1, pp: 2, l: false, w: false, opcode: 0x11 },
            src,
            VecReg::XMM0,
            VecRm::Mem(dst),
            None,
        )
    }

    /// `vmovsd m64, xmm` (`VEX.LIG.F2.0F.WIG 11 /r`, `vvvv = 0`).
    pub fn vmovsd_mr(&mut self, dst: Mem, src: VecReg) -> Result<(), EncodeError> {
        self.emit_vex_vec_rm(
            VexSpec { map: 1, pp: 3, l: false, w: false, opcode: 0x11 },
            src,
            VecReg::XMM0,
            VecRm::Mem(dst),
            None,
        )
    }

    /// `vucomiss xmm1, xmm2/m32` (`VEX.LIG.0F.WIG 2E /r`).
    pub fn vucomiss(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_vex_vec_rm(
            VexSpec { map: 1, pp: 0, l: false, w: false, opcode: 0x2E },
            dst,
            VecReg::XMM0,
            src,
            None,
        )
    }

    /// `vucomisd xmm1, xmm2/m64` (`VEX.LIG.66.0F.WIG 2E /r`).
    pub fn vucomisd(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_vex_vec_rm(
            VexSpec { map: 1, pp: 1, l: false, w: false, opcode: 0x2E },
            dst,
            VecReg::XMM0,
            src,
            None,
        )
    }

    /// `vaddss xmm1, xmm2, xmm3/m32` (`VEX.LIG.F3.0F.WIG 58 /r`).
    pub fn vaddss(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_vex_vec_rm(VexSpec { map: 1, pp: 2, l: false, w: false, opcode: 0x58 }, dst, src1, src2, None)
    }

    /// `vaddsd xmm1, xmm2, xmm3/m64` (`VEX.LIG.F2.0F.WIG 58 /r`).
    pub fn vaddsd(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_vex_vec_rm(VexSpec { map: 1, pp: 3, l: false, w: false, opcode: 0x58 }, dst, src1, src2, None)
    }

    /// `vsubss xmm1, xmm2, xmm3/m32` (`VEX.LIG.F3.0F.WIG 5C /r`).
    pub fn vsubss(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_vex_vec_rm(VexSpec { map: 1, pp: 2, l: false, w: false, opcode: 0x5C }, dst, src1, src2, None)
    }

    /// `vsubsd xmm1, xmm2, xmm3/m64` (`VEX.LIG.F2.0F.WIG 5C /r`).
    pub fn vsubsd(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_vex_vec_rm(VexSpec { map: 1, pp: 3, l: false, w: false, opcode: 0x5C }, dst, src1, src2, None)
    }

    /// `vmulss xmm1, xmm2, xmm3/m32` (`VEX.LIG.F3.0F.WIG 59 /r`).
    pub fn vmulss(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_vex_vec_rm(VexSpec { map: 1, pp: 2, l: false, w: false, opcode: 0x59 }, dst, src1, src2, None)
    }

    /// `vmulsd xmm1, xmm2, xmm3/m64` (`VEX.LIG.F2.0F.WIG 59 /r`).
    pub fn vmulsd(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_vex_vec_rm(VexSpec { map: 1, pp: 3, l: false, w: false, opcode: 0x59 }, dst, src1, src2, None)
    }

    /// `vdivss xmm1, xmm2, xmm3/m32` (`VEX.LIG.F3.0F.WIG 5E /r`).
    pub fn vdivss(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_vex_vec_rm(VexSpec { map: 1, pp: 2, l: false, w: false, opcode: 0x5E }, dst, src1, src2, None)
    }

    /// `vdivsd xmm1, xmm2, xmm3/m64` (`VEX.LIG.F2.0F.WIG 5E /r`).
    pub fn vdivsd(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_vex_vec_rm(VexSpec { map: 1, pp: 3, l: false, w: false, opcode: 0x5E }, dst, src1, src2, None)
    }

    /// `vsqrtss xmm1, xmm2, xmm3/m32` (`VEX.LIG.F3.0F.WIG 51 /r`).
    pub fn vsqrtss(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_vex_vec_rm(VexSpec { map: 1, pp: 2, l: false, w: false, opcode: 0x51 }, dst, src1, src2, None)
    }

    /// `vsqrtsd xmm1, xmm2, xmm3/m64` (`VEX.LIG.F2.0F.WIG 51 /r`).
    pub fn vsqrtsd(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_vex_vec_rm(VexSpec { map: 1, pp: 3, l: false, w: false, opcode: 0x51 }, dst, src1, src2, None)
    }

    /// `vroundss xmm1, xmm2, xmm3/m32, imm8` (`VEX.LIG.66.0F3A.WIG 0A /r ib`).
    pub fn vroundss(&mut self, dst: VecReg, src1: VecReg, src2: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_vex_vec_rm(VexSpec { map: 3, pp: 1, l: false, w: false, opcode: 0x0A }, dst, src1, src2, Some(imm))
    }

    /// `vroundsd xmm1, xmm2, xmm3/m64, imm8` (`VEX.LIG.66.0F3A.WIG 0B /r ib`).
    pub fn vroundsd(&mut self, dst: VecReg, src1: VecReg, src2: VecRm, imm: u8) -> Result<(), EncodeError> {
        self.emit_vex_vec_rm(VexSpec { map: 3, pp: 1, l: false, w: false, opcode: 0x0B }, dst, src1, src2, Some(imm))
    }

    /// `vcvtss2sd xmm1, xmm2, xmm3/m32` (`VEX.LIG.F3.0F.WIG 5A /r`).
    pub fn vcvtss2sd(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_vex_vec_rm(VexSpec { map: 1, pp: 2, l: false, w: false, opcode: 0x5A }, dst, src1, src2, None)
    }

    /// `vcvtsd2ss xmm1, xmm2, xmm3/m64` (`VEX.LIG.F2.0F.WIG 5A /r`).
    pub fn vcvtsd2ss(&mut self, dst: VecReg, src1: VecReg, src2: VecRm) -> Result<(), EncodeError> {
        self.emit_vex_vec_rm(VexSpec { map: 1, pp: 3, l: false, w: false, opcode: 0x5A }, dst, src1, src2, None)
    }

    /// `vcvtsi2ss xmm1, xmm2, r/m32|64` (`VEX.LIG.F3.0F.W0|W1 2A /r`).
    pub fn vcvtsi2ss(
        &mut self,
        src_size: GprSize,
        dst: VecReg,
        src1: VecReg,
        src2: GprRm,
    ) -> Result<(), EncodeError> {
        check_legacy_vec_reg(dst)?;
        check_legacy_vec_reg(src1)?;
        let w = vex_gpr_w("vcvtsi2ss", src_size)?;
        self.emit_vex_gpr_rm(
            VexSpec { map: 1, pp: 2, l: false, w, opcode: 0x2A },
            dst.low3(),
            dst.bit3(),
            src1.enc(),
            src2,
        )
    }

    /// `vcvtsi2sd xmm1, xmm2, r/m32|64` (`VEX.LIG.F2.0F.W0|W1 2A /r`).
    pub fn vcvtsi2sd(
        &mut self,
        src_size: GprSize,
        dst: VecReg,
        src1: VecReg,
        src2: GprRm,
    ) -> Result<(), EncodeError> {
        check_legacy_vec_reg(dst)?;
        check_legacy_vec_reg(src1)?;
        let w = vex_gpr_w("vcvtsi2sd", src_size)?;
        self.emit_vex_gpr_rm(
            VexSpec { map: 1, pp: 3, l: false, w, opcode: 0x2A },
            dst.low3(),
            dst.bit3(),
            src1.enc(),
            src2,
        )
    }

    /// `vcvttss2si r32|64, xmm1/m32` (`VEX.LIG.F3.0F.W0|W1 2C /r`).
    pub fn vcvttss2si(
        &mut self,
        dst_size: GprSize,
        dst: Gpr,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        let w = vex_gpr_w("vcvttss2si", dst_size)?;
        self.emit_vex_vec_rm(
            VexSpec { map: 1, pp: 2, l: false, w, opcode: 0x2C },
            VecReg(dst.enc()),
            VecReg::XMM0,
            src,
            None,
        )
    }

    /// `vcvttsd2si r32|64, xmm1/m64` (`VEX.LIG.F2.0F.W0|W1 2C /r`).
    pub fn vcvttsd2si(
        &mut self,
        dst_size: GprSize,
        dst: Gpr,
        src: VecRm,
    ) -> Result<(), EncodeError> {
        let w = vex_gpr_w("vcvttsd2si", dst_size)?;
        self.emit_vex_vec_rm(
            VexSpec { map: 1, pp: 3, l: false, w, opcode: 0x2C },
            VecReg(dst.enc()),
            VecReg::XMM0,
            src,
            None,
        )
    }

    /// `vandpd xmm/ymm, xmm/ymm, xmm/ymm/m128/m256` (`VEX.{128,256}.66.0F.WIG 54 /r`).
    pub fn vandpd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        let l = vex_l(width)?;
        self.emit_vex_vec_rm(
            VexSpec { map: 1, pp: 1, l, w: false, opcode: 0x54 },
            dst,
            src1,
            src2,
            None,
        )
    }

    /// `vxorpd xmm/ymm, xmm/ymm, xmm/ymm/m128/m256` (`VEX.{128,256}.66.0F.WIG 57 /r`).
    pub fn vxorpd(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        let l = vex_l(width)?;
        self.emit_vex_vec_rm(
            VexSpec { map: 1, pp: 1, l, w: false, opcode: 0x57 },
            dst,
            src1,
            src2,
            None,
        )
    }

    // --- Auto-dispatch helpers (VEX when AVX enabled, legacy SSE otherwise) ---

    #[inline]
    pub fn movss_rm_vex(&mut self, dst: VecReg, src: Mem, avx: bool) -> Result<(), EncodeError> {
        if avx { self.vmovss_rm(dst, src) } else { self.movss_rm(dst, VecRm::Mem(src)) }
    }

    #[inline]
    pub fn movsd_rm_vex(&mut self, dst: VecReg, src: Mem, avx: bool) -> Result<(), EncodeError> {
        if avx { self.vmovsd_rm(dst, src) } else { self.movsd_rm(dst, VecRm::Mem(src)) }
    }

    #[inline]
    pub fn movss_mr_vex(&mut self, dst: Mem, src: VecReg, avx: bool) -> Result<(), EncodeError> {
        if avx { self.vmovss_mr(dst, src) } else { self.movss_mr(dst, src) }
    }

    #[inline]
    pub fn movsd_mr_vex(&mut self, dst: Mem, src: VecReg, avx: bool) -> Result<(), EncodeError> {
        if avx { self.vmovsd_mr(dst, src) } else { self.movsd_mr(dst, src) }
    }

    #[inline]
    pub fn movd_to_xmm_vex(
        &mut self,
        dst: VecReg,
        src: GprRm,
        avx: bool,
    ) -> Result<(), EncodeError> {
        if avx {
            self.vmovd_to_xmm(dst, src)
        } else {
            self.movd_to_xmm(dst, src)
        }
    }

    #[inline]
    pub fn movd_from_xmm_vex(
        &mut self,
        dst: GprRm,
        src: VecReg,
        avx: bool,
    ) -> Result<(), EncodeError> {
        if avx {
            self.vmovd_from_xmm(dst, src)
        } else {
            self.movd_from_xmm(dst, src)
        }
    }

    #[inline]
    pub fn movq_to_xmm_vex(
        &mut self,
        dst: VecReg,
        src: GprRm,
        avx: bool,
    ) -> Result<(), EncodeError> {
        if avx {
            self.vmovq_to_xmm(dst, src)
        } else {
            self.movq_to_xmm(dst, src)
        }
    }

    #[inline]
    pub fn movq_from_xmm_vex(
        &mut self,
        dst: GprRm,
        src: VecReg,
        avx: bool,
    ) -> Result<(), EncodeError> {
        if avx {
            self.vmovq_from_xmm(dst, src)
        } else {
            self.movq_from_xmm(dst, src)
        }
    }

    #[inline]
    pub fn pextrb_vex(
        &mut self,
        dst: GprRm,
        src: VecReg,
        imm: u8,
        avx: bool,
    ) -> Result<(), EncodeError> {
        if avx {
            self.vpextrb(dst, src, imm)
        } else {
            self.pextrb(dst, src, imm)
        }
    }

    #[inline]
    pub fn pextrw_vex(
        &mut self,
        dst: GprRm,
        src: VecReg,
        imm: u8,
        avx: bool,
    ) -> Result<(), EncodeError> {
        if avx {
            self.vpextrw(dst, src, imm)
        } else {
            self.pextrw(dst, src, imm)
        }
    }

    #[inline]
    pub fn pextrd_vex(
        &mut self,
        dst: GprRm,
        src: VecReg,
        imm: u8,
        avx: bool,
    ) -> Result<(), EncodeError> {
        if avx {
            self.vpextrd(dst, src, imm)
        } else {
            self.pextrd(dst, src, imm)
        }
    }

    #[inline]
    pub fn pextrq_vex(
        &mut self,
        dst: GprRm,
        src: VecReg,
        imm: u8,
        avx: bool,
    ) -> Result<(), EncodeError> {
        if avx {
            self.vpextrq(dst, src, imm)
        } else {
            self.pextrq(dst, src, imm)
        }
    }

    #[inline]
    pub fn pinsrb_vex(
        &mut self,
        dst: VecReg,
        src: GprRm,
        imm: u8,
        avx: bool,
    ) -> Result<(), EncodeError> {
        if avx {
            self.vpinsrb(dst, dst, src, imm)
        } else {
            self.pinsrb(dst, src, imm)
        }
    }

    #[inline]
    pub fn pinsrw_vex(
        &mut self,
        dst: VecReg,
        src: GprRm,
        imm: u8,
        avx: bool,
    ) -> Result<(), EncodeError> {
        if avx {
            self.vpinsrw(dst, dst, src, imm)
        } else {
            self.pinsrw(dst, src, imm)
        }
    }

    #[inline]
    pub fn pinsrd_vex(
        &mut self,
        dst: VecReg,
        src: GprRm,
        imm: u8,
        avx: bool,
    ) -> Result<(), EncodeError> {
        if avx {
            self.vpinsrd(dst, dst, src, imm)
        } else {
            self.pinsrd(dst, src, imm)
        }
    }

    #[inline]
    pub fn pinsrq_vex(
        &mut self,
        dst: VecReg,
        src: GprRm,
        imm: u8,
        avx: bool,
    ) -> Result<(), EncodeError> {
        if avx {
            self.vpinsrq(dst, dst, src, imm)
        } else {
            self.pinsrq(dst, src, imm)
        }
    }

    #[inline]
    pub fn pshufd_vex(
        &mut self,
        dst: VecReg,
        src: VecRm,
        imm: u8,
        avx: bool,
    ) -> Result<(), EncodeError> {
        if avx {
            self.vpshufd(VecWidth::V128, dst, src, imm)
        } else {
            self.pshufd(dst, src, imm)
        }
    }

    #[inline]
    pub fn phminposuw_vex(
        &mut self,
        dst: VecReg,
        src: VecRm,
        avx: bool,
    ) -> Result<(), EncodeError> {
        if avx {
            self.vphminposuw(dst, src)
        } else {
            self.phminposuw(dst, src)
        }
    }

    /// SSE4.1 `pmuldq xmm, xmm/m128` (`66 0F 38 28 /r`): signed 32x32->64 even-lane multiply.
    pub fn pmuldq(&mut self, dst: VecReg, src: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x38, 0x28], dst, src, None)
    }

    /// AVX/AVX2 `vpmuldq xmm/ymm, xmm/ymm, xmm/ymm/m` (`VEX.128/256.66.0F38.WIG 28 /r`).
    pub fn vpmuldq(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        src1: VecReg,
        src2: VecRm,
    ) -> Result<(), EncodeError> {
        let l = vex_l(width)?;
        self.emit_vex_vec_rm(
            VexSpec {
                map: 2,
                pp: 1,
                l,
                w: false,
                opcode: 0x28,
            },
            dst,
            src1,
            src2,
            None,
        )
    }

    /// AVX `vmaskmovps dst, mask, mem` (`VEX.128/256.66.0F38.W0 2C /r`).
    pub fn vmaskmovps_load(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        mask: VecReg,
        mem: Mem,
    ) -> Result<(), EncodeError> {
        let l = vex_l(width)?;
        self.emit_vex_vec_rm(
            VexSpec {
                map: 2,
                pp: 1,
                l,
                w: false,
                opcode: 0x2C,
            },
            dst,
            mask,
            VecRm::Mem(mem),
            None,
        )
    }

    /// AVX `vmaskmovpd dst, mask, mem` (`VEX.128/256.66.0F38.W0 2D /r`).
    pub fn vmaskmovpd_load(
        &mut self,
        width: VecWidth,
        dst: VecReg,
        mask: VecReg,
        mem: Mem,
    ) -> Result<(), EncodeError> {
        let l = vex_l(width)?;
        self.emit_vex_vec_rm(
            VexSpec {
                map: 2,
                pp: 1,
                l,
                w: false,
                opcode: 0x2D,
            },
            dst,
            mask,
            VecRm::Mem(mem),
            None,
        )
    }

    /// AVX `vmaskmovps mem, mask, src` (`VEX.128/256.66.0F38.W0 2E /r`).
    pub fn vmaskmovps_store(
        &mut self,
        width: VecWidth,
        mem: Mem,
        mask: VecReg,
        src: VecReg,
    ) -> Result<(), EncodeError> {
        let l = vex_l(width)?;
        self.emit_vex_vec_rm(
            VexSpec {
                map: 2,
                pp: 1,
                l,
                w: false,
                opcode: 0x2E,
            },
            src,
            mask,
            VecRm::Mem(mem),
            None,
        )
    }

    /// AVX `vmaskmovpd mem, mask, src` (`VEX.128/256.66.0F38.W0 2F /r`).
    pub fn vmaskmovpd_store(
        &mut self,
        width: VecWidth,
        mem: Mem,
        mask: VecReg,
        src: VecReg,
    ) -> Result<(), EncodeError> {
        let l = vex_l(width)?;
        self.emit_vex_vec_rm(
            VexSpec {
                map: 2,
                pp: 1,
                l,
                w: false,
                opcode: 0x2F,
            },
            src,
            mask,
            VecRm::Mem(mem),
            None,
        )
    }

    /// SSE4.1 `ptest xmm, xmm/m128` (`66 0F 38 17 /r`): sets `ZF = 1` iff `(a & b) == 0`.
    pub fn ptest(&mut self, a: VecReg, b: VecRm) -> Result<(), EncodeError> {
        self.emit_sse_vec_rm(Some(0x66), false, &[0x0F, 0x38, 0x17], a, b, None)
    }

    /// AVX `vptest xmm/ymm, xmm/ymm/m` (`VEX.128/256.66.0F38.WIG 17 /r`): sets `ZF = 1` iff `(a & b) == 0`.
    pub fn vptest(&mut self, width: VecWidth, a: VecReg, b: VecRm) -> Result<(), EncodeError> {
        let l = vex_l(width)?;
        self.emit_vex_vec_rm(
            VexSpec {
                map: 2,
                pp: 1,
                l,
                w: false,
                opcode: 0x17,
            },
            a,
            VecReg(0),
            b,
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::enc::encode::Encoder;
    use crate::enc::regs::{Gpr, GprRm, Mem, Scale, VecReg, VecRm, VecWidth};

    #[test]
    fn vex_movd_movq_encodings() {
        let mut e = Encoder::new();
        e.vmovd_to_xmm(VecReg(5), GprRm::Reg(Gpr::Rbx)).unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xF9, 0x6E, 0xEB]);

        let mut e = Encoder::new();
        e.vmovd_to_xmm(VecReg(2), GprRm::Reg(Gpr::R13)).unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xC1, 0x79, 0x6E, 0xD5]);

        let mut e = Encoder::new();
        e.vmovq_to_xmm(VecReg(5), GprRm::Reg(Gpr::R10)).unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xC1, 0xF9, 0x6E, 0xEA]);

        let mut e = Encoder::new();
        e.vmovd_from_xmm(GprRm::Reg(Gpr::R10), VecReg(3)).unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xC1, 0x79, 0x7E, 0xDA]);

        let mut e = Encoder::new();
        e.vmovq_from_xmm(GprRm::Reg(Gpr::Rax), VecReg(9)).unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0x61, 0xF9, 0x7E, 0xC8]);
    }

    #[test]
    fn vex_pextr_pinsr_and_pmovzx_encodings() {
        let mut e = Encoder::new();
        e.vpextrb(GprRm::Reg(Gpr::Rax), VecReg(2), 3).unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE3, 0x79, 0x14, 0xD0, 0x03]);

        let mut e = Encoder::new();
        e.vpextrw(GprRm::Reg(Gpr::Rcx), VecReg(4), 5).unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xF9, 0xC5, 0xCC, 0x05]);

        let mut e = Encoder::new();
        e.vpextrd(GprRm::Reg(Gpr::Rdx), VecReg(6), 2).unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE3, 0x79, 0x16, 0xF2, 0x02]);

        let mut e = Encoder::new();
        e.vpextrq(GprRm::Reg(Gpr::R8), VecReg(7), 1).unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xC3, 0xF9, 0x16, 0xF8, 0x01]);

        let mut e = Encoder::new();
        e.vpinsrd(VecReg(1), VecReg(1), GprRm::Reg(Gpr::Rax), 2)
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE3, 0x71, 0x22, 0xC8, 0x02]);

        let mut e = Encoder::new();
        e.vpmovzxbd(VecWidth::V256, VecReg(5), VecRm::Mem(Mem::base(Gpr::Rcx, 0)))
            .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE2, 0x7D, 0x31, 0x29]);

        let mut e = Encoder::new();
        e.vpmovzxbd(
            VecWidth::V128,
            VecReg(5),
            VecRm::Mem(Mem::BaseIndex {
                base: Gpr::Rcx,
                index: Gpr::R9,
                scale: Scale::S8,
                disp: 0,
                seg: None,
            }),
        )
        .unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xA2, 0x79, 0x31, 0x2C, 0xC9]);

        let mut e = Encoder::new();
        e.pmovzxbd(VecReg(5), VecRm::Mem(Mem::base(Gpr::Rcx, 0)))
            .unwrap();
        assert_eq!(e.bytes(), &[0x66, 0x0F, 0x38, 0x31, 0x29]);
    }

    #[test]
    fn vex_scalar_fp_encodings() {
        use crate::enc::regs::GprSize;

        let mut e = Encoder::new();
        e.vmovsd_rm(VecReg(0), Mem::base(Gpr::Rax, 0)).unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xFB, 0x10, 0x00]);

        let mut e = Encoder::new();
        e.vmovss_mr(Mem::base(Gpr::Rcx, 8), VecReg(3)).unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xFA, 0x11, 0x59, 0x08]);

        let mut e = Encoder::new();
        e.vucomiss(VecReg(1), VecRm::Reg(VecReg(2))).unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xF8, 0x2E, 0xCA]);

        let mut e = Encoder::new();
        e.vucomisd(VecReg(1), VecRm::Reg(VecReg(2))).unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xF9, 0x2E, 0xCA]);

        let mut e = Encoder::new();
        e.vaddsd(VecReg(0), VecReg(1), VecRm::Reg(VecReg(2))).unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xF3, 0x58, 0xC2]);

        let mut e = Encoder::new();
        e.vsubss(VecReg(3), VecReg(4), VecRm::Reg(VecReg(5))).unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xDA, 0x5C, 0xDD]);

        let mut e = Encoder::new();
        e.vroundsd(VecReg(0), VecReg(1), VecRm::Reg(VecReg(1)), 0x09).unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE3, 0x71, 0x0B, 0xC1, 0x09]);

        let mut e = Encoder::new();
        e.vcvtsi2ss(GprSize::B32, VecReg(0), VecReg(0), GprRm::Reg(Gpr::Rax)).unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xFA, 0x2A, 0xC0]);

        let mut e = Encoder::new();
        e.vcvtsi2sd(GprSize::B64, VecReg(0), VecReg(0), GprRm::Reg(Gpr::Rax)).unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE1, 0xFB, 0x2A, 0xC0]);

        let mut e = Encoder::new();
        e.vcvttsd2si(GprSize::B64, Gpr::R8, VecRm::Reg(VecReg(2))).unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0x61, 0xFB, 0x2C, 0xC2]);

        let mut e = Encoder::new();
        e.vxorpd(VecWidth::V128, VecReg(0), VecReg(1), VecRm::Reg(VecReg(2))).unwrap();
        assert_eq!(e.bytes(), &[0xC5, 0xF1, 0x57, 0xC2]);

        let mut e = Encoder::new();
        e.pmuldq(VecReg(0), VecRm::Reg(VecReg(1))).unwrap();
        assert_eq!(e.bytes(), &[0x66, 0x0F, 0x38, 0x28, 0xC1]);

        let mut e = Encoder::new();
        e.vpmuldq(VecWidth::V256, VecReg(0), VecReg(1), VecRm::Reg(VecReg(2))).unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE2, 0x75, 0x28, 0xC2]);

        let mut e = Encoder::new();
        e.vmaskmovps_load(VecWidth::V256, VecReg(1), VecReg(2), Mem::base(Gpr::Rax, 0)).unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE2, 0x6D, 0x2C, 0x08]);

        let mut e = Encoder::new();
        e.vmaskmovpd_load(VecWidth::V256, VecReg(1), VecReg(2), Mem::base(Gpr::Rax, 0)).unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE2, 0x6D, 0x2D, 0x08]);

        let mut e = Encoder::new();
        e.vmaskmovps_store(VecWidth::V256, Mem::base(Gpr::Rax, 0), VecReg(2), VecReg(1)).unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE2, 0x6D, 0x2E, 0x08]);

        let mut e = Encoder::new();
        e.vmaskmovpd_store(VecWidth::V128, Mem::base(Gpr::Rax, 0), VecReg(2), VecReg(1)).unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE2, 0x69, 0x2F, 0x08]);

        let mut e = Encoder::new();
        e.ptest(VecReg(0), VecRm::Reg(VecReg(1))).unwrap();
        assert_eq!(e.bytes(), &[0x66, 0x0F, 0x38, 0x17, 0xC1]);

        let mut e = Encoder::new();
        e.ptest(VecReg(8), VecRm::Reg(VecReg(9))).unwrap();
        assert_eq!(e.bytes(), &[0x66, 0x45, 0x0F, 0x38, 0x17, 0xC1]);

        let mut e = Encoder::new();
        e.vptest(VecWidth::V128, VecReg(0), VecRm::Reg(VecReg(1))).unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE2, 0x79, 0x17, 0xC1]);

        let mut e = Encoder::new();
        e.vptest(VecWidth::V256, VecReg(3), VecRm::Reg(VecReg(4))).unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0xE2, 0x7D, 0x17, 0xDC]);

        let mut e = Encoder::new();
        e.vptest(VecWidth::V256, VecReg(10), VecRm::Reg(VecReg(12))).unwrap();
        assert_eq!(e.bytes(), &[0xC4, 0x42, 0x7D, 0x17, 0xD4]);
    }
}
