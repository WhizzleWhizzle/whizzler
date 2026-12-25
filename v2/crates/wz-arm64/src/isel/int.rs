//! Integer, comparison, select and cast lowering (all widths `i1..=i128`).

use wz_ir::{BlockId, ICmpPred, Inst, Opcode, TypeId, ValueId};
use wz_regalloc::{Constraint, Operand, RegClass, VReg};

use super::{HelperId, Lower, int_bits, mask64};
use crate::CodegenError;
use crate::enc::{
    A64Inst, AddSubOp, CarryOp, CcmpRhs, Cond, CondCmpOp, CondSelOp, DataProc1Op, DataProc2Op,
    DataProc3Op, ElemSize, Extend, FpSize, Gpr, LogicImmOp, LogicOp, Shift, Size, VArr,
    VecAcrossOp, VecBinOp, VecUnOp,
};
use crate::regs::px;
use crate::vcode::{MKind, OpList};

/// Matched bottom-up bitfield / extract DAG pattern.
#[derive(Clone, Copy, Debug)]
pub(crate) enum BitfieldMatch {
    Ubfx {
        size: Size,
        src: ValueId,
        lsb: u8,
        width: u8,
        fused: [Option<ValueId>; 1],
    },
    Sbfx {
        size: Size,
        src: ValueId,
        lsb: u8,
        width: u8,
        fused: [Option<ValueId>; 1],
    },
    Bfi {
        size: Size,
        dst: ValueId,
        src: ValueId,
        lsb: u8,
        width: u8,
        fused: [Option<ValueId>; 3],
    },
    Bfxil {
        size: Size,
        dst: ValueId,
        src: ValueId,
        lsb: u8,
        width: u8,
        fused: [Option<ValueId>; 3],
    },
    Extr {
        size: Size,
        hi: ValueId,
        lo: ValueId,
        lsb: u8,
        fused: [Option<ValueId>; 2],
    },
}

impl BitfieldMatch {
    pub(crate) fn fused_vals(&self) -> Vec<ValueId> {
        match *self {
            Self::Ubfx { fused, .. } | Self::Sbfx { fused, .. } => {
                fused.into_iter().flatten().collect()
            }
            Self::Bfi { fused, .. } | Self::Bfxil { fused, .. } => {
                fused.into_iter().flatten().collect()
            }
            Self::Extr { fused, .. } => fused.into_iter().flatten().collect(),
        }
    }
}

/// Matched multi-condition `ccmp` fusion (`And`/`Or` of two single-use same-block scalar `ICmp`s).
#[derive(Clone, Copy, Debug)]
pub(crate) struct CcmpMatch {
    pub is_and: bool,
    pub c1: ValueId,
    pub c2: ValueId,
    pub p1: ICmpPred,
    pub a1: ValueId,
    pub b1: ValueId,
    pub p2: ICmpPred,
    pub a2: ValueId,
    pub b2: ValueId,
}

/// Matched `(hi + zext(icmp(ult, a + b, a)))` add-with-carry pattern -> `adds` + `cinc hs`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AddCarryCincMatch {
    pub hi: ValueId,
    pub sum: ValueId,
    pub sum_bits: u8,
    pub cmp_other: ValueId,
    pub fused_icmp: ValueId,
    pub fused_zext: ValueId,
}

/// Matched `Or`-chain of `3..=16` single-use same-block `ICmp::Eq(x, ConstInt(k))`
/// on the same scalar value `x` (`bits <= 64`, `max_k - min_k <= 63`), or
/// `SwitchBitTestPass`'s `select`-guarded bitmask test (`and(ult(x, span), ne(and(lshr(mask, select(in_rng, x, 0)), 1), 0))`).
#[derive(Clone, Debug)]
pub(crate) struct OrBitmaskMatch {
    pub x: ValueId,
    pub bits: u8,
    pub min_k: u64,
    pub span: u64,
    pub mask: u64,
    pub mask_reg: Option<ValueId>,
    pub exclusive_span: bool,
    pub fused: Vec<ValueId>,
}

/// Matched `(x & y) == 0 / != 0` -> `tst` (`ands zr, ...`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct TstMatch {
    pub x: ValueId,
    pub y: ValueId,
    pub bits: u8,
    pub pred: ICmpPred,
    pub fused_and: ValueId,
}

/// Matched shifted-register `ICmp` (`cmp rn, rm, shift #k`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ShiftedIcmpMatch {
    pub pred: ICmpPred,
    pub lhs: ValueId,
    pub rhs_src: ValueId,
    pub shift: Shift,
    pub amount: u8,
    pub bits: u8,
    pub fused_shift: ValueId,
}

pub(crate) fn sz(bits: u8) -> Size {
    if bits <= 32 { Size::W } else { Size::X }
}

/// `(imm12, lsl12)` encoding of an unsigned add/sub immediate.
pub(crate) fn addsub_imm(c: u64) -> Option<(u16, bool)> {
    if c < 4096 {
        Some((c as u16, false))
    } else if c & 0xfff == 0 && (c >> 12) < 4096 {
        Some(((c >> 12) as u16, true))
    } else {
        None
    }
}

fn sext_u(v: u128, bits: u8) -> i128 {
    if bits >= 128 {
        v as i128
    } else {
        let s = 128 - u32::from(bits);
        ((v << s) as i128) >> s
    }
}

impl Lower<'_> {
    fn bits_of(&self, v: ValueId) -> Result<u8, CodegenError> {
        let ty = self.ty(v);
        int_bits(ty).ok_or_else(|| CodegenError::unsupported(&format!("integer op on {ty}")))
    }

    /// `d = op(a, b)` with a register or 12-bit immediate right-hand side (folding
    /// negated `imm12` by flipping `Add <-> Sub` for non-flag-setting operations).
    fn addsub(&mut self, op: AddSubOp, size: Size, a: VReg, b: ValueId) -> Result<VReg, CodegenError> {
        let d = self.new_g();
        if let Some(c) = self.const_int(b)
            && c <= u128::from(u64::MAX)
        {
            let mask = if size == Size::W { 0xffff_ffff } else { u64::MAX };
            let cv = (c as u64) & mask;
            if let Some((imm, lsl12)) = addsub_imm(cv) {
                self.real(|o| A64Inst::AddSubImm {
                    op,
                    size,
                    rd: o.dg(d),
                    rn: o.ug(a),
                    imm12: imm,
                    lsl12,
                });
                return Ok(d);
            }
            let flip_op = match op {
                AddSubOp::Add => Some(AddSubOp::Sub),
                AddSubOp::Sub => Some(AddSubOp::Add),
                _ => None,
            };
            let neg_cv = cv.wrapping_neg() & mask;
            if let Some(fop) = flip_op
                && let Some((imm, lsl12)) = addsub_imm(neg_cv)
            {
                self.real(|o| A64Inst::AddSubImm {
                    op: fop,
                    size,
                    rd: o.dg(d),
                    rn: o.ug(a),
                    imm12: imm,
                    lsl12,
                });
                return Ok(d);
            }
        }
        let rb = self.reg(b)?;
        self.real(|o| A64Inst::add_reg(op, size, o.dg(d), o.ug(a), o.ug(rb)));
        Ok(d)
    }

    fn rrr(&mut self, build: impl FnOnce(Gpr, Gpr, Gpr) -> A64Inst, a: VReg, b: VReg) -> VReg {
        let d = self.new_g();
        self.real(|o| {
            let rd = o.dg(d);
            let ra = o.ug(a);
            let rb = o.ug(b);
            build(rd, ra, rb)
        });
        d
    }

    fn rr(&mut self, build: impl FnOnce(Gpr, Gpr) -> A64Inst, a: VReg) -> VReg {
        let d = self.new_g();
        self.real(|o| {
            let rd = o.dg(d);
            let ra = o.ug(a);
            build(rd, ra)
        });
        d
    }

    fn logic(&mut self, op: LogicOp, imm_op: LogicImmOp, size: Size, a: VReg, b: ValueId) -> Result<VReg, CodegenError> {
        if let Some(c) = self.const_int(b) {
            let c = c as u64 & if size == Size::W { 0xffff_ffff } else { u64::MAX };
            let d = self.new_g();
            let mut done = false;
            let mut o = crate::vcode::OpList::default();
            if let Some(inst) = A64Inst::logic_imm(imm_op, size, Gpr::new(0), Gpr::new(1), c) {
                o.dg(d);
                o.ug(a);
                self.emit(crate::vcode::MKind::Real(inst), o);
                done = true;
            }
            if done {
                return Ok(d);
            }
        }
        let rb = self.reg(b)?;
        Ok(self.rrr(|d, x, y| A64Inst::logic(op, size, d, x, y), a, rb))
    }

    pub(crate) fn lower_int_binop(&mut self, op: Opcode, a: ValueId, b: ValueId, res: ValueId) -> Result<(), CodegenError> {
        let ty = self.ty(a);
        if ty.is_vec() {
            return self.lower_vec_int_binop(op, a, b, res);
        }
        let bits = self.bits_of(a)?;
        if bits == 128 {
            return self.lower_i128_binop(op, a, b, res);
        }
        // Bottom-up DAG folding: `Or`-chain bitmask, `ccmp` fusion, bitfield/extract
        // (`ubfx`/`sbfx`/`bfi`/`extr`), `bic`/`orn`/`eon`, `madd`/`msub`, and shifted-register ALU.
        if let Some(inst) = self.def_inst(res) {
            let bb = self.cur_ir();
            if let Some(bm) = self.match_or_bitmask_inst(bb, inst) {
                let cond = self.emit_or_bitmask_flags(&bm)?;
                let d = self.cset(cond);
                self.set1(res, d);
                return Ok(());
            }
            if let Some(cc) = self.match_ccmp_inst(bb, inst) {
                let cond2 = self.emit_ccmp_flags(cc)?;
                let d = self.cset(cond2);
                self.set1(res, d);
                return Ok(());
            }
            if op == Opcode::Add
                && let Some(ac) = self.match_add_carry_cinc(bb, inst)
            {
                let d = self.emit_add_carry_cinc(ac, bits)?;
                let r = if self.is_low_bits_only(res) {
                    d
                } else {
                    self.zext_subword(d, bits)
                };
                self.set1(res, r);
                return Ok(());
            }
            if let Some(bf) = self.match_bitfield_op(bb, inst) {
                let r = self.emit_bitfield(bf)?;
                self.set1(res, r);
                return Ok(());
            }
            if let Some((lop, keep, inner, _not_v)) = self.match_not_logic(bb, op, a, b) {
                let rk = self.reg(keep)?;
                let ri = self.reg(inner)?;
                let r = self.rrr(|d, x, y| A64Inst::logic(lop, sz(bits), d, x, y), rk, ri);
                self.set1(res, r);
                return Ok(());
            }
            if let Some((is_sub, _mul_v, m1, m2, acc)) = self.match_madd_msub(bb, op, a, b) {
                let rm1 = self.reg(m1)?;
                let rm2 = self.reg(m2)?;
                let racc = self.reg(acc)?;
                let d = self.new_g();
                let dp3 = if is_sub { DataProc3Op::Msub } else { DataProc3Op::Madd };
                self.real(|o| A64Inst::DataProc3 {
                    op: dp3,
                    size: sz(bits),
                    rd: o.dg(d),
                    rn: o.ug(rm1),
                    rm: o.ug(rm2),
                    ra: o.ug(racc),
                });
                let r = if self.is_low_bits_only(res) {
                    d
                } else {
                    self.zext_subword(d, bits)
                };
                self.set1(res, r);
                return Ok(());
            }
            if let Some((_sh_v, lhs, rhs, shift, amount)) = self.match_shifted_alu(bb, op, a, b) {
                let lhs_is_zero = self.const_int(lhs) == Some(0);
                let rl = if lhs_is_zero {
                    None
                } else {
                    Some(self.reg(lhs)?)
                };
                let rr = self.reg(rhs)?;
                let d = self.new_g();
                let size = sz(bits);
                match op {
                    Opcode::Add | Opcode::Sub => {
                        let aop = if op == Opcode::Add { AddSubOp::Add } else { AddSubOp::Sub };
                        self.real(|o| {
                            let rd = o.dg(d);
                            let rn = match rl {
                                Some(r) => o.ug(r),
                                None => Gpr::ZR,
                            };
                            let rm = o.ug(rr);
                            A64Inst::AddSubShifted {
                                op: aop,
                                size,
                                rd,
                                rn,
                                rm,
                                shift,
                                amount,
                            }
                        });
                    }
                    Opcode::And | Opcode::Or | Opcode::Xor => {
                        let lop = match op {
                            Opcode::And => LogicOp::And,
                            Opcode::Or => LogicOp::Orr,
                            Opcode::Xor => LogicOp::Eor,
                            _ => unreachable!(),
                        };
                        self.real(|o| {
                            let rd = o.dg(d);
                            let rn = match rl {
                                Some(r) => o.ug(r),
                                None => Gpr::ZR,
                            };
                            let rm = o.ug(rr);
                            A64Inst::LogicalShifted {
                                op: lop,
                                size,
                                rd,
                                rn,
                                rm,
                                shift,
                                amount,
                            }
                        });
                    }
                    _ => unreachable!(),
                }
                self.set1(res, d);
                return Ok(());
            }
        }
        // Commutative ops: keep a constant on the right.
        let (a, b) = if matches!(op, Opcode::Add | Opcode::Mul | Opcode::And | Opcode::Or | Opcode::Xor)
            && self.const_int(a).is_some()
            && self.const_int(b).is_none()
        {
            (b, a)
        } else {
            (a, b)
        };
        let size = sz(bits);
        let ra = self.reg(a)?;
        let r = match op {
            Opcode::Add => {
                let t = self.addsub(AddSubOp::Add, size, ra, b)?;
                if self.is_low_bits_only(res) {
                    t
                } else {
                    self.zext_subword(t, bits)
                }
            }
            Opcode::Sub => {
                let t = self.addsub(AddSubOp::Sub, size, ra, b)?;
                if self.is_low_bits_only(res) {
                    t
                } else {
                    self.zext_subword(t, bits)
                }
            }
            Opcode::Mul => {
                let t = if matches!(bits, 32 | 64)
                    && let Some(c) = self.const_int(b)
                    && c > 1
                    && c <= u128::from(u64::MAX)
                {
                    let cv = c as u64;
                    let tz = cv.trailing_zeros() as u8;
                    let odd = cv >> tz;
                    let shift_add = match odd {
                        3 => Some(1u8),
                        5 => Some(2u8),
                        9 => Some(3u8),
                        _ => None,
                    };
                    if let Some(sa) = shift_add {
                        let t1 = self.new_g();
                        self.real(|o| A64Inst::AddSubShifted {
                            op: AddSubOp::Add,
                            size,
                            rd: o.dg(t1),
                            rn: o.ug(ra),
                            rm: o.ug(ra),
                            shift: Shift::Lsl,
                            amount: sa,
                        });
                        if tz > 0 {
                            let t2 = self.new_g();
                            self.real(|o| A64Inst::lsl_imm(size, o.dg(t2), o.ug(t1), tz));
                            t2
                        } else {
                            t1
                        }
                    } else {
                        let rb = self.reg(b)?;
                        self.rrr(|d, x, y| A64Inst::mul(size, d, x, y), ra, rb)
                    }
                } else {
                    let rb = self.reg(b)?;
                    self.rrr(|d, x, y| A64Inst::mul(size, d, x, y), ra, rb)
                };
                if self.is_low_bits_only(res) {
                    t
                } else {
                    self.zext_subword(t, bits)
                }
            }
            Opcode::And => self.logic(LogicOp::And, LogicImmOp::And, size, ra, b)?,
            Opcode::Or => self.logic(LogicOp::Orr, LogicImmOp::Orr, size, ra, b)?,
            Opcode::Xor => self.logic(LogicOp::Eor, LogicImmOp::Eor, size, ra, b)?,
            Opcode::UDiv | Opcode::URem => {
                if let Some(c) = self.const_int(b)
                    && matches!(bits, 32 | 64)
                    && let Some(r) = self.try_magic_udiv_rem(op == Opcode::URem, bits, ra, c as u64)
                {
                    r
                } else {
                    let rb = self.reg(b)?;
                    let q = self.rrr(
                        |d, x, y| A64Inst::DataProc2 {
                            op: DataProc2Op::Udiv,
                            size,
                            rd: d,
                            rn: x,
                            rm: y,
                        },
                        ra,
                        rb,
                    );
                    if op == Opcode::UDiv { q } else { self.msub(size, q, rb, ra) }
                }
            }
            Opcode::SDiv | Opcode::SRem => {
                if let Some(c) = self.const_int(b)
                    && matches!(bits, 32 | 64)
                    && let Some(r) = self.try_magic_sdiv_rem(op == Opcode::SRem, bits, ra, c as u64)
                {
                    r
                } else {
                    let rb = self.reg(b)?;
                    let (sa, sb, dsize) = if bits < 32 {
                        (self.sext_from(ra, bits), self.sext_from(rb, bits), Size::X)
                    } else {
                        (ra, rb, size)
                    };
                    let q = self.rrr(
                        |d, x, y| A64Inst::DataProc2 {
                            op: DataProc2Op::Sdiv,
                            size: dsize,
                            rd: d,
                            rn: x,
                            rm: y,
                        },
                        sa,
                        sb,
                    );
                    let r = if op == Opcode::SDiv { q } else { self.msub(dsize, q, sb, sa) };
                    self.zext_subword(r, bits)
                }
            }
            Opcode::Shl | Opcode::LShr | Opcode::AShr => {
                self.shift(op, bits, ra, b, self.is_low_bits_only(res))?
            }
            Opcode::Rotl | Opcode::Rotr => self.rotate(op == Opcode::Rotl, bits, ra, b)?,
            _ => return Err(CodegenError::unsupported(op.as_str())),
        };
        self.set1(res, r);
        Ok(())
    }

    /// Matches `And(x, Not(y)) -> bic`, `Or(x, Not(y)) -> orn`, `Xor(x, Not(y)) -> eon`
    /// when `Not(y)` is a single-use value in the same block.
    ///
    /// `bic` is exact for all integer widths `<= 64` (zero-extended high bits of `x` mask
    /// off the inverted high bits of `~y`); `orn`/`eon` are restricted to 32/64-bit widths.
    pub(crate) fn match_not_logic(
        &self,
        bb: BlockId,
        op: Opcode,
        a: ValueId,
        b: ValueId,
    ) -> Option<(LogicOp, ValueId, ValueId, ValueId)> {
        let bits = int_bits(self.ty(a))?;
        let lop = match op {
            Opcode::And if bits <= 64 => LogicOp::Bic,
            Opcode::Or if bits == 32 || bits == 64 => LogicOp::Orn,
            Opcode::Xor if bits == 32 || bits == 64 => LogicOp::Eon,
            _ => return None,
        };
        if self.ir_const_int(a).is_some() || self.ir_const_int(b).is_some() {
            return None;
        }
        let check = |keep: ValueId, cand: ValueId| -> Option<(LogicOp, ValueId, ValueId, ValueId)> {
            if self.use_count(cand) != 1 || !self.in_block(cand, bb) {
                return None;
            }
            let def = self.def_inst(cand)?;
            if def.op != Opcode::Not {
                return None;
            }
            let inner = ValueId::new(*self.f.inst_raw_operands(def).first()?);
            if self.is_fused(keep) || self.is_fused(inner) {
                return None;
            }
            Some((lop, keep, inner, cand))
        };
        check(a, b).or_else(|| check(b, a))
    }

    /// `a - q * b`.
    fn msub(&mut self, size: Size, q: VReg, b: VReg, a: VReg) -> VReg {
        let d = self.new_g();
        self.real(|o| A64Inst::DataProc3 {
            op: DataProc3Op::Msub,
            size,
            rd: o.dg(d),
            rn: o.ug(q),
            rm: o.ug(b),
            ra: o.ug(a),
        });
        d
    }

    /// Exact Granlund–Montgomery / Hacker's Delight magic-multiplier strength reduction
    /// for constant unsigned `div`/`rem` by non-power-of-two `d >= 3` (`i32` / `i64`).
    fn try_magic_udiv_rem(&mut self, want_rem: bool, bits: u8, ra: VReg, raw_d: u64) -> Option<VReg> {
        let size = if bits == 32 { Size::W } else { Size::X };
        let (q, d_val) = if bits == 32 {
            let d = raw_d as u32;
            if d < 3 || d.is_power_of_two() {
                return None;
            }
            let (m, s, add) = magic_u32(d);
            // `umull xD, wN, wM` reads only the low 32 bits of both operands and
            // produces the exact 64-bit unsigned product (no explicit zero-ext needed).
            let km = self.iconst(u64::from(m));
            let prod = self.rrr(|dst, x, y| A64Inst::mull(false, dst, x, y), ra, km);
            let q = if !add && s < 32 {
                // Fuse `lsr x, #32` + `lsr w, #s` into a single `lsr x, #(32 + s)`
                // (also leaves bits 63..32 canonically zeroed).
                let qv = self.new_g();
                self.real(|o| A64Inst::lsr_imm(Size::X, o.dg(qv), o.ug(prod), (32 + s) as u8));
                qv
            } else {
                let t = self.new_g();
                self.real(|o| A64Inst::lsr_imm(Size::X, o.dg(t), o.ug(prod), 32));
                if !add {
                    let qv = self.new_g();
                    self.real(|o| A64Inst::lsr_imm(Size::W, o.dg(qv), o.ug(t), s as u8));
                    qv
                } else {
                    let diff = self.rrr(
                        |dst, x, y| A64Inst::add_reg(AddSubOp::Sub, Size::W, dst, x, y),
                        ra,
                        t,
                    );
                    let sum = self.new_g();
                    self.real(|o| A64Inst::AddSubShifted {
                        op: AddSubOp::Add,
                        size: Size::W,
                        rd: o.dg(sum),
                        rn: o.ug(t),
                        rm: o.ug(diff),
                        shift: Shift::Lsr,
                        amount: 1,
                    });
                    if s <= 1 {
                        sum
                    } else {
                        let qv = self.new_g();
                        self.real(|o| A64Inst::lsr_imm(Size::W, o.dg(qv), o.ug(sum), (s - 1) as u8));
                        qv
                    }
                }
            };
            (q, u64::from(d))
        } else {
            let d = raw_d;
            if d < 3 || d.is_power_of_two() {
                return None;
            }
            let (m, s, add) = magic_u64(d);
            let km = self.iconst(m);
            let t = self.rrr(|dst, x, y| A64Inst::mulh(false, dst, x, y), ra, km);
            let q = if !add {
                if s == 0 {
                    t
                } else {
                    let qv = self.new_g();
                    self.real(|o| A64Inst::lsr_imm(Size::X, o.dg(qv), o.ug(t), s as u8));
                    qv
                }
            } else {
                let diff = self.rrr(
                    |dst, x, y| A64Inst::add_reg(AddSubOp::Sub, Size::X, dst, x, y),
                    ra,
                    t,
                );
                let sum = self.new_g();
                self.real(|o| A64Inst::AddSubShifted {
                    op: AddSubOp::Add,
                    size: Size::X,
                    rd: o.dg(sum),
                    rn: o.ug(t),
                    rm: o.ug(diff),
                    shift: Shift::Lsr,
                    amount: 1,
                });
                if s <= 1 {
                    sum
                } else {
                    let qv = self.new_g();
                    self.real(|o| A64Inst::lsr_imm(Size::X, o.dg(qv), o.ug(sum), (s - 1) as u8));
                    qv
                }
            };
            (q, d)
        };
        if want_rem {
            let kd = self.iconst(d_val);
            Some(self.msub(size, q, kd, ra))
        } else {
            Some(q)
        }
    }

    /// Exact strength reduction for constant signed `div`/`rem` (`i32` / `i64`):
    /// - Power-of-two `|d| = 2^k` (`1 <= k <= bits - 2`): branchless 2–3 instruction `asr`/`add`/`asr`
    ///   (avoiding 12-cycle hardware `sdiv`), plus 1-instruction `sub/add shifted` for `rem`.
    /// - Non-power-of-two `|d| >= 3`: Granlund–Montgomery / Hacker's Delight magic-multiplier.
    fn try_magic_sdiv_rem(&mut self, want_rem: bool, bits: u8, ra: VReg, raw_d: u64) -> Option<VReg> {
        let size = if bits == 32 { Size::W } else { Size::X };
        let (ad_pow2, is_neg_pow2) = if bits == 32 {
            let d = raw_d as i32;
            (u64::from(d.unsigned_abs()), d < 0)
        } else {
            let d = raw_d as i64;
            (d.unsigned_abs(), d < 0)
        };
        if ad_pow2 >= 2 && ad_pow2.is_power_of_two() && ad_pow2 < (1u64 << (bits - 1)) {
            let k = ad_pow2.trailing_zeros() as u8;
            let adj = if k == 1 {
                let t = self.new_g();
                self.real(|o| A64Inst::AddSubShifted {
                    op: AddSubOp::Add,
                    size,
                    rd: o.dg(t),
                    rn: o.ug(ra),
                    rm: o.ug(ra),
                    shift: Shift::Lsr,
                    amount: bits - 1,
                });
                t
            } else {
                let sign = self.new_g();
                self.real(|o| A64Inst::asr_imm(size, o.dg(sign), o.ug(ra), bits - 1));
                let t = self.new_g();
                self.real(|o| A64Inst::AddSubShifted {
                    op: AddSubOp::Add,
                    size,
                    rd: o.dg(t),
                    rn: o.ug(ra),
                    rm: o.ug(sign),
                    shift: Shift::Lsr,
                    amount: bits - k,
                });
                t
            };
            let q_pos = self.new_g();
            self.real(|o| A64Inst::asr_imm(size, o.dg(q_pos), o.ug(adj), k));
            let q = if is_neg_pow2 {
                let neg_q = self.new_g();
                self.real(|o| A64Inst::AddSubShifted {
                    op: AddSubOp::Sub,
                    size,
                    rd: o.dg(neg_q),
                    rn: Gpr::ZR,
                    rm: o.ug(q_pos),
                    shift: Shift::Lsl,
                    amount: 0,
                });
                neg_q
            } else {
                q_pos
            };
            if want_rem {
                let rem = self.new_g();
                let op = if is_neg_pow2 {
                    AddSubOp::Add
                } else {
                    AddSubOp::Sub
                };
                self.real(|o| A64Inst::AddSubShifted {
                    op,
                    size,
                    rd: o.dg(rem),
                    rn: o.ug(ra),
                    rm: o.ug(q),
                    shift: Shift::Lsl,
                    amount: k,
                });
                return Some(rem);
            }
            return Some(q);
        }
        let (mut t, s, adj, d_val) = if bits == 32 {
            let d = raw_d as i32;
            let ad = d.unsigned_abs();
            if ad < 3 || ad.is_power_of_two() {
                return None;
            }
            let (m, s, adj) = magic_i32(d);
            // `smull xD, wN, wM` sign-extends both 32-bit operands in hardware.
            let km = self.iconst(i64::from(m) as u64);
            let prod = self.rrr(|dst, x, y| A64Inst::mull(true, dst, x, y), ra, km);
            if adj == 0 && s < 32 {
                // Fuse `asr x, #32` + `asr w, #s` into a single `asr x, #(32 + s)`.
                let shifted = self.new_g();
                self.real(|o| A64Inst::asr_imm(Size::X, o.dg(shifted), o.ug(prod), (32 + s) as u8));
                (shifted, 0, 0, i64::from(d) as u64)
            } else {
                let hi = self.new_g();
                self.real(|o| A64Inst::asr_imm(Size::X, o.dg(hi), o.ug(prod), 32));
                (hi, s, adj, i64::from(d) as u64)
            }
        } else {
            let d = raw_d as i64;
            let ad = d.unsigned_abs();
            if ad < 3 || ad.is_power_of_two() {
                return None;
            }
            let (m, s, adj) = magic_i64(d);
            let km = self.iconst(m as u64);
            let hi = self.rrr(|dst, x, y| A64Inst::mulh(true, dst, x, y), ra, km);
            (hi, s, adj, d as u64)
        };

        if adj > 0 {
            t = self.rrr(|dst, x, y| A64Inst::add_reg(AddSubOp::Add, size, dst, x, y), t, ra);
        } else if adj < 0 {
            t = self.rrr(|dst, x, y| A64Inst::add_reg(AddSubOp::Sub, size, dst, x, y), t, ra);
        }
        if s > 0 {
            let shifted = self.new_g();
            self.real(|o| A64Inst::asr_imm(size, o.dg(shifted), o.ug(t), s as u8));
            t = shifted;
        }
        let q = self.new_g();
        self.real(|o| A64Inst::AddSubShifted {
            op: AddSubOp::Add,
            size,
            rd: o.dg(q),
            rn: o.ug(t),
            rm: o.ug(t),
            shift: Shift::Lsr,
            amount: bits - 1,
        });
        if want_rem {
            let kd = self.iconst(d_val);
            Some(self.msub(size, q, kd, ra))
        } else {
            Some(q)
        }
    }

    fn shift(
        &mut self,
        op: Opcode,
        bits: u8,
        ra: VReg,
        b: ValueId,
        skip_zext: bool,
    ) -> Result<VReg, CodegenError> {
        let size = sz(bits);
        let (src, size, fix) = match op {
            Opcode::AShr if bits < 32 => (self.sext_from(ra, bits), Size::X, true),
            Opcode::Shl => (ra, size, bits < 32 && !skip_zext),
            _ => (ra, size, false),
        };
        let d = if let Some(c) = self.const_int(b) {
            let k = (c as u64 & u64::from(bits.max(2) - 1).max(1)) as u8;
            let k = if bits == 1 { 0 } else { k };
            self.rr(
                |d, x| match op {
                    Opcode::Shl => A64Inst::lsl_imm(size, d, x, k),
                    Opcode::LShr => A64Inst::lsr_imm(size, d, x, k),
                    _ => A64Inst::asr_imm(size, d, x, k),
                },
                src,
            )
        } else {
            let b_amt = if bits == 32 || bits == 64 {
                self.strip_shift_mask(b, bits)
            } else {
                b
            };
            let rb = self.reg(b_amt)?;
            let sh = match op {
                Opcode::Shl => Shift::Lsl,
                Opcode::LShr => Shift::Lsr,
                _ => Shift::Asr,
            };
            self.rrr(|d, x, y| A64Inst::shift_reg(sh, size, d, x, y), src, rb)
        };
        Ok(if fix { self.zext_from(d, bits) } else { d })
    }

    /// Strips redundant shift-count masks (`& 63` / `& 0xff` for 64-bit, `& 31` / `& 63` for
    /// 32-bit) and widening/preserving casts since ARM64 `lslv`/`lsrv`/`asrv` natively mask
    /// the shift amount by `bits - 1`. Never strips masks narrower than `bits - 1`.
    fn strip_shift_mask(&self, mut v: ValueId, bits: u8) -> ValueId {
        let need_mask = u64::from(bits - 1);
        let need_bits = if bits == 64 { 6u8 } else { 5u8 };
        for _ in 0..4 {
            let Some(def) = self.def_inst(v) else {
                break;
            };
            let ops = self.f.inst_raw_operands(def);
            let next = match def.op {
                Opcode::And if ops.len() == 2 => {
                    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                    if let Some(c) = self.ir_const_int(b)
                        && (c as u64) & need_mask == need_mask
                    {
                        Some(a)
                    } else if let Some(c) = self.ir_const_int(a)
                        && (c as u64) & need_mask == need_mask
                    {
                        Some(b)
                    } else {
                        None
                    }
                }
                Opcode::ZExt if ops.len() == 1 => {
                    let inner = ValueId::new(ops[0]);
                    int_bits(self.ty(inner)).is_some().then_some(inner)
                }
                Opcode::Trunc if ops.len() == 1 => {
                    let inner = ValueId::new(ops[0]);
                    (int_bits(self.ty(v)).is_some_and(|tb| tb >= need_bits)
                        && int_bits(self.ty(inner)).is_some())
                    .then_some(inner)
                }
                _ => None,
            };
            match next {
                Some(cand) if !self.is_fused(cand) => v = cand,
                _ => break,
            }
        }
        v
    }

    fn rotate(&mut self, left: bool, bits: u8, ra: VReg, b: ValueId) -> Result<VReg, CodegenError> {
        if bits == 1 {
            return Ok(ra);
        }
        let size = sz(bits);
        let w = u64::from(bits);
        if bits == 32 || bits == 64 {
            if let Some(c) = self.const_int(b) {
                let k = (c as u64) % w;
                let r = if left { (w - k) % w } else { k };
                return Ok(self.rr(|d, x| A64Inst::ror_imm(size, d, x, r as u8), ra));
            }
            let rb = self.reg(b)?;
            let amt = if left { self.rr(|d, x| A64Inst::neg(size, d, x), rb) } else { rb };
            return Ok(self.rrr(|d, x, y| A64Inst::shift_reg(Shift::Ror, size, d, x, y), ra, amt));
        }
        // 8/16-bit rotates: (x << k) | (x >> (w - k)) on the canonical value.
        if let Some(c) = self.const_int(b) {
            let k = (c as u64) % w;
            let k = if left { k } else { (w - k) % w };
            if k == 0 {
                return Ok(ra);
            }
            let l = self.rr(|d, x| A64Inst::lsl_imm(Size::W, d, x, k as u8), ra);
            let r = self.rr(|d, x| A64Inst::lsr_imm(Size::W, d, x, (w - k) as u8), ra);
            let o = self.rrr(|d, x, y| A64Inst::logic(LogicOp::Orr, Size::W, d, x, y), l, r);
            return Ok(self.zext_from(o, bits));
        }
        let rb = self.reg(b)?;
        let n = if left { rb } else { self.rr(|d, x| A64Inst::neg(Size::W, d, x), rb) };
        let m = w - 1;
        let t = self.rr(|d, x| A64Inst::logic_imm(LogicImmOp::And, Size::W, d, x, m).unwrap(), n);
        let nt = self.rr(|d, x| A64Inst::neg(Size::W, d, x), t);
        let u = self.rr(|d, x| A64Inst::logic_imm(LogicImmOp::And, Size::W, d, x, m).unwrap(), nt);
        let l = self.rrr(|d, x, y| A64Inst::shift_reg(Shift::Lsl, Size::W, d, x, y), ra, t);
        let r = self.rrr(|d, x, y| A64Inst::shift_reg(Shift::Lsr, Size::W, d, x, y), ra, u);
        let o = self.rrr(|d, x, y| A64Inst::logic(LogicOp::Orr, Size::W, d, x, y), l, r);
        Ok(self.zext_from(o, bits))
    }

    pub(crate) fn lower_int_unop(&mut self, op: Opcode, a: ValueId, res: ValueId) -> Result<(), CodegenError> {
        let ty = self.ty(a);
        if ty.is_vec() {
            return self.lower_vec_int_unop(op, a, res);
        }
        let bits = self.bits_of(a)?;
        if bits == 128 {
            return self.lower_i128_unop(op, a, res);
        }
        // Fast 4-bit-per-lane `shrn` movemask + `ctz`:
        // `shrn vT.8b, vMask.8h, #4; fmov xD, dT; rbit xTmp, xD; clz xTmp, xTmp; lsr xIdx, xTmp, #2`.
        if op == Opcode::Ctz {
            let shrn_x = if let Some((_, vmask)) = self.match_shrn_movemask(self.cur_ir(), a) {
                Some(self.emit_shrn_movemask_x(vmask)?)
            } else if self.is_shrn_movemask_val(a) {
                Some(self.reg(a)?)
            } else {
                None
            };
            if let Some(x) = shrn_x {
                let rb = self.rr(|d, s| dp1(DataProc1Op::Rbit, Size::X, d, s), x);
                let cz = self.rr(|d, s| dp1(DataProc1Op::Clz, Size::X, d, s), rb);
                let idx = self.rr(|d, s| A64Inst::lsr_imm(Size::X, d, s, 2), cz);
                // `shrn` packs 16 lanes into 64 bits (`clz(0) >> 2 == 16`), which is exact for
                // `i16` but must produce `bits` (`32` / `64`) for wider integer widths on zero mask.
                let fixed = if bits != 16 {
                    let k_bits = self.iconst(u64::from(bits));
                    self.real(|o| A64Inst::cmp_imm(Size::X, o.ug(x), 0));
                    self.rrr(
                        |d, t, f| A64Inst::csel(CondSelOp::Csel, Size::X, d, t, f, Cond::Eq),
                        k_bits,
                        idx,
                    )
                } else {
                    idx
                };
                let out = self.zext_from(fixed, bits);
                self.set1(res, out);
                return Ok(());
            }
        }
        // Avoid GPR<->NEON round-trips when `Popcnt(I64)` consumes a value already in a
        // SIMD `D` register (optionally masked by a repeating byte constant such as
        // `0x8888_8888_8888_8888` from `shrn.8b` + `and` + `popcnt`).
        if op == Opcode::Popcnt
            && bits == 64
            && let Some((src, is_vec_extract, mask_byte)) = self.match_popcnt_neon_src(a)
        {
            let v = if is_vec_extract {
                self.regs(src)?[0]
            } else {
                self.reg(src)?
            };
            let masked = if let Some(b) = mask_byte {
                let mv = self.vconst([b; 16]);
                let t = self.new_f();
                self.real(|o| A64Inst::vec(VecBinOp::And, VArr::B8, o.dv(t), o.uv(v), o.uv(mv)));
                t
            } else {
                v
            };
            let out = self.popcnt_v64(masked);
            self.set1(res, out);
            return Ok(());
        }
        let size = sz(bits);
        let skip_zext = self.is_low_bits_only(res);
        let ra = self.reg(a)?;
        let r = match op {
            Opcode::Neg => {
                let t = self.rr(|d, x| A64Inst::neg(size, d, x), ra);
                if skip_zext { t } else { self.zext_subword(t, bits) }
            }
            Opcode::Not => {
                let t = self.rr(|d, x| A64Inst::mvn(size, d, x), ra);
                if skip_zext { t } else { self.zext_subword(t, bits) }
            }
            Opcode::Clz => {
                let t = self.rr(|d, x| dp1(DataProc1Op::Clz, size, d, x), ra);
                if bits < 32 {
                    self.rr(|d, x| A64Inst::add_imm(AddSubOp::Sub, Size::W, d, x, u16::from(32 - bits)), t)
                } else {
                    t
                }
            }
            Opcode::Ctz => {
                let src = if bits < 32 {
                    self.rr(|d, x| A64Inst::logic_imm(LogicImmOp::Orr, Size::W, d, x, 1u64 << bits).unwrap(), ra)
                } else {
                    ra
                };
                let rb = self.rr(|d, x| dp1(DataProc1Op::Rbit, size, d, x), src);
                self.rr(|d, x| dp1(DataProc1Op::Clz, size, d, x), rb)
            }
            Opcode::Popcnt => self.popcnt(&[ra]),
            Opcode::Bswap => match bits {
                64 => self.rr(|d, x| dp1(DataProc1Op::Rev, Size::X, d, x), ra),
                32 => self.rr(|d, x| dp1(DataProc1Op::Rev, Size::W, d, x), ra),
                16 => self.rr(|d, x| dp1(DataProc1Op::Rev16, Size::W, d, x), ra),
                _ => ra,
            },
            Opcode::BitRev => {
                let t = self.rr(|d, x| dp1(DataProc1Op::Rbit, size, d, x), ra);
                if bits < 32 {
                    self.rr(|d, x| A64Inst::lsr_imm(Size::W, d, x, 32 - bits), t)
                } else {
                    t
                }
            }
            _ => return Err(CodegenError::unsupported(op.as_str())),
        };
        self.set1(res, r);
        Ok(())
    }

    /// Matches a 64-bit `Popcnt` operand of the form `v64` or `And(v64, repeating_byte_mask)`
    /// where `v64` is already in a NEON/FP register (`Bitcast(F64 -> I64)` or lane-0
    /// `VecExtractLane` of `I64`). Returns `(src_val, is_vec_extract, optional_mask_byte)`.
    fn match_popcnt_neon_src(&self, mut a: ValueId) -> Option<(ValueId, bool, Option<u8>)> {
        let mut mask_byte = None;
        if let Some(def) = self.def_inst(a)
            && def.op == Opcode::And
        {
            let ops = self.f.inst_raw_operands(def);
            if ops.len() == 2 {
                let (x, y) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                let try_mask = |v: ValueId, k: ValueId| -> Option<(ValueId, u8)> {
                    let c = self.const_int(k)? as u64;
                    let b = (c & 0xff) as u8;
                    (b != 0 && b != 0xff && c == u64::from(b) * 0x0101_0101_0101_0101)
                        .then_some((v, b))
                };
                if let Some((v, b)) = try_mask(x, y).or_else(|| try_mask(y, x))
                    && !self.is_fused(v)
                {
                    a = v;
                    mask_byte = Some(b);
                }
            }
        }
        let def = self.def_inst(a)?;
        match def.op {
            Opcode::Bitcast => {
                let inner = ValueId::new(*self.f.inst_raw_operands(def).first()?);
                (self.ty(inner) == TypeId::F64 && !self.is_fused(inner))
                    .then_some((inner, false, mask_byte))
            }
            Opcode::VecExtractLane if def.aux == 0 => {
                let vec = ValueId::new(*self.f.inst_raw_operands(def).first()?);
                matches!(self.ty(vec).vec_info(), Some((_, wz_ir::LaneType::I64, _)))
                    .then_some(())?;
                (!self.is_fused(vec)).then_some((vec, true, mask_byte))
            }
            _ => None,
        }
    }

    /// Population count of the low 64 bits of a vector/FP register via NEON `cnt`/`addv`.
    fn popcnt_v64(&mut self, src: VReg) -> VReg {
        let c = self.new_f();
        self.real(|o| A64Inst::vec_un(VecUnOp::Cnt, VArr::B8, o.dv(c), o.uv(src)));
        let s = self.new_f();
        self.real(|o| A64Inst::VecAcross {
            op: VecAcrossOp::Addv,
            arr: VArr::B8,
            rd: o.dv(s),
            rn: o.uv(c),
        });
        let d = self.new_g();
        self.real(|o| A64Inst::VecUmov {
            elem: ElemSize::B,
            rd: o.dg(d),
            rn: o.uv(s),
            index: 0,
        });
        d
    }

    /// Population count of one or two 64-bit registers via NEON `cnt`/`addv`.
    fn popcnt(&mut self, regs: &[VReg]) -> VReg {
        let v = self.new_f();
        let lo = regs[0];
        self.real(|o| A64Inst::FmovFromGpr {
            size: FpSize::D,
            int_size: Size::X,
            rd: o.dv(v),
            rn: o.ug(lo),
        });
        if regs.len() != 2 {
            return self.popcnt_v64(v);
        }
        let hi = regs[1];
        let v2 = self.new_f();
        // Insert into lane 1 (tied: read-modify-write of the vector register).
        let mut o = crate::vcode::OpList::default();
        let rd = crate::enc::VReg::new(o.raw(wz_regalloc::Operand::Def(v2, wz_regalloc::Constraint::Tied(1))));
        let _src = o.uv(v);
        let rn = o.ug(hi);
        self.emit(
            crate::vcode::MKind::Real(A64Inst::VecInsGpr {
                elem: ElemSize::D,
                rd,
                index: 1,
                rn,
            }),
            o,
        );
        let c = self.new_f();
        self.real(|o| A64Inst::vec_un(VecUnOp::Cnt, VArr::B16, o.dv(c), o.uv(v2)));
        let s = self.new_f();
        self.real(|o| A64Inst::VecAcross {
            op: VecAcrossOp::Addv,
            arr: VArr::B16,
            rd: o.dv(s),
            rn: o.uv(c),
        });
        let d = self.new_g();
        self.real(|o| A64Inst::VecUmov {
            elem: ElemSize::B,
            rd: o.dg(d),
            rn: o.uv(s),
            index: 0,
        });
        d
    }

    // ---------------------------------------------------------------- compares

    /// Matches `Add(hi, ZExt(ICmp(Ult, sum, a)))` (or commuted `Add`, `Ugt`, `b`) where
    /// `sum = Add(a, b)` in the same block (`32`/`64`-bit), folding carry-out into
    /// `adds` + `cinc hi_out, hi, hs` (or `cmp sum, a; cinc hi_out, hi, lo` when separated).
    pub(crate) fn match_add_carry_cinc(&self, bb: BlockId, inst: &Inst) -> Option<AddCarryCincMatch> {
        if inst.op != Opcode::Add || !inst.result.is_valid() {
            return None;
        }
        let hi_bits = int_bits(self.ty(inst.result))?;
        if !(8..=64).contains(&hi_bits) {
            return None;
        }
        let ops = self.f.inst_raw_operands(inst);
        if ops.len() != 2 {
            return None;
        }
        let (x, y) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        let try_arm = |hi: ValueId, carry: ValueId| -> Option<AddCarryCincMatch> {
            if self.is_fused(hi) || !self.is_single_use_in_block(carry, bb) {
                return None;
            }
            let cdef = self.def_inst(carry)?;
            if cdef.op != Opcode::ZExt {
                return None;
            }
            let zops = self.f.inst_raw_operands(cdef);
            let icmp_v = ValueId::new(*zops.first()?);
            if !self.is_single_use_in_block(icmp_v, bb) {
                return None;
            }
            let fused_zext = carry;
            let idef = self.def_inst(icmp_v)?;
            if idef.op != Opcode::ICmp {
                return None;
            }
            let pred = ICmpPred::from_u16(idef.aux)?;
            let iops = self.f.inst_raw_operands(idef);
            if iops.len() != 2 {
                return None;
            }
            let (ia, ib) = (ValueId::new(iops[0]), ValueId::new(iops[1]));
            let (sum, cmp_other) = match pred {
                ICmpPred::Ult => (ia, ib),
                ICmpPred::Ugt => (ib, ia),
                _ => return None,
            };
            if self.is_fused(sum) || self.is_fused(cmp_other) || !self.in_block(sum, bb) {
                return None;
            }
            let sum_bits = int_bits(self.ty(sum))?;
            if !matches!(sum_bits, 32 | 64) {
                return None;
            }
            let sdef = self.def_inst(sum)?;
            if sdef.op != Opcode::Add {
                return None;
            }
            let sops = self.f.inst_raw_operands(sdef);
            if sops.len() != 2 {
                return None;
            }
            let (sa, sb) = (ValueId::new(sops[0]), ValueId::new(sops[1]));
            if cmp_other != sa && cmp_other != sb {
                return None;
            }
            Some(AddCarryCincMatch {
                hi,
                sum,
                sum_bits,
                cmp_other,
                fused_icmp: icmp_v,
                fused_zext,
            })
        };
        try_arm(x, y).or_else(|| try_arm(y, x))
    }

    /// If `sum`'s `Add` instruction was just emitted as the last `VInst`, upgrades it in
    /// place to `Adds` so `C` holds the exact unsigned carry-out (`Cond::Hs`).
    fn try_upgrade_last_add_to_adds(&mut self, sum: ValueId, sum_bits: u8) -> bool {
        let Some(&super::ValState::Reg1(rsum)) = self.vals.get(sum.index()) else {
            return false;
        };
        let def_id = self.f.values[sum.index()].def;
        let expected_sz = sz(sum_bits);
        let Some(last) = self.vc.insts.last_mut() else {
            return false;
        };
        if last.ir_inst != Some(def_id) || last.ops_len == 0 {
            return false;
        }
        if self.vc.ops.get(last.ops_start as usize) != Some(&Operand::Def(rsum, Constraint::AnyReg))
        {
            return false;
        }
        match &mut last.kind {
            MKind::Real(A64Inst::AddSubImm {
                op: op @ AddSubOp::Add,
                size,
                rd,
                ..
            }) if *size == expected_sz && !rd.is_sp() && !rd.is_zr() => {
                *op = AddSubOp::Adds;
                true
            }
            MKind::Real(A64Inst::AddSubShifted {
                op: op @ AddSubOp::Add,
                size,
                rd,
                ..
            }) if *size == expected_sz && !rd.is_sp() && !rd.is_zr() => {
                *op = AddSubOp::Adds;
                true
            }
            _ => false,
        }
    }

    fn emit_add_carry_cinc(&mut self, ac: AddCarryCincMatch, hi_bits: u8) -> Result<VReg, CodegenError> {
        let hi_size = sz(hi_bits);
        let hi_is_zero = self.const_int(ac.hi) == Some(0);
        let hi_ready = hi_is_zero
            || matches!(self.vals.get(ac.hi.index()), Some(super::ValState::Reg1(_)));
        if hi_ready && self.try_upgrade_last_add_to_adds(ac.sum, ac.sum_bits) {
            let d = self.new_g();
            if hi_is_zero {
                self.real(|o| A64Inst::cset(hi_size, o.dg(d), Cond::Hs));
            } else {
                let rhi = self.reg(ac.hi)?;
                self.real(|o| A64Inst::cinc(hi_size, o.dg(d), o.ug(rhi), Cond::Hs));
            }
            return Ok(d);
        }
        let rhi_opt = if hi_is_zero { None } else { Some(self.reg(ac.hi)?) };
        let rsum = self.reg(ac.sum)?;
        let rother = self.reg(ac.cmp_other)?;
        self.real(|o| A64Inst::cmp(sz(ac.sum_bits), o.ug(rsum), o.ug(rother)));
        let d = self.new_g();
        match rhi_opt {
            None => self.real(|o| A64Inst::cset(hi_size, o.dg(d), Cond::Lo)),
            Some(rhi) => self.real(|o| A64Inst::cinc(hi_size, o.dg(d), o.ug(rhi), Cond::Lo)),
        }
        Ok(d)
    }

    /// Matches single-use same-block `And(x, y)` compared `Eq|Ne` against `0` (`bits <= 64`)
    /// for `tst` (`ands zr, ...`).
    pub(crate) fn match_tst_icmp(
        &self,
        bb: BlockId,
        pred: ICmpPred,
        a: ValueId,
        b: ValueId,
    ) -> Option<TstMatch> {
        if !matches!(pred, ICmpPred::Eq | ICmpPred::Ne) || self.ty(a).is_vec() {
            return None;
        }
        let bits = int_bits(self.ty(a))?;
        if bits > 64 {
            return None;
        }
        let and_v = if self.ir_const_int(b) == Some(0) {
            a
        } else if self.ir_const_int(a) == Some(0) {
            b
        } else {
            return None;
        };
        if !self.is_single_use_in_block(and_v, bb) {
            return None;
        }
        let adef = self.def_inst(and_v)?;
        if adef.op != Opcode::And {
            return None;
        }
        let aops = self.f.inst_raw_operands(adef);
        if aops.len() != 2 {
            return None;
        }
        let (ax, ay) = (ValueId::new(aops[0]), ValueId::new(aops[1]));
        if self.is_fused(ax) || self.is_fused(ay) {
            return None;
        }
        let (x, y) = if self.ir_const_int(ax).is_some() && self.ir_const_int(ay).is_none() {
            (ay, ax)
        } else {
            (ax, ay)
        };
        Some(TstMatch {
            x,
            y,
            bits,
            pred,
            fused_and: and_v,
        })
    }

    pub(crate) fn emit_tst_flags(&mut self, tm: TstMatch) -> Result<Cond, CodegenError> {
        let size = sz(tm.bits);
        let rx = self.reg(tm.x)?;
        if let Some(c) = self.const_int(tm.y) {
            let mask = (c as u64) & mask64(tm.bits);
            if let Some(inst) = A64Inst::logic_imm(LogicImmOp::Ands, size, Gpr::ZR, Gpr::new(0), mask)
            {
                let mut o = OpList::default();
                o.ug(rx);
                self.emit(MKind::Real(inst), o);
                return Ok(pred_cond(tm.pred));
            }
        }
        let ry = self.reg(tm.y)?;
        self.real(|o| A64Inst::tst(size, o.ug(rx), o.ug(ry)));
        Ok(pred_cond(tm.pred))
    }

    fn match_shift_operand(&self, bb: BlockId, v: ValueId, bits: u8) -> Option<(ValueId, Shift, u8)> {
        if !self.is_single_use_in_block(v, bb) {
            return None;
        }
        let def = self.def_inst(v)?;
        let shift = match def.op {
            Opcode::Shl => Shift::Lsl,
            Opcode::LShr => Shift::Lsr,
            Opcode::AShr => Shift::Asr,
            _ => return None,
        };
        let ops = self.f.inst_raw_operands(def);
        if ops.len() != 2 {
            return None;
        }
        let src = ValueId::new(ops[0]);
        if self.is_fused(src) {
            return None;
        }
        let k_raw = self.ir_const_int(ValueId::new(ops[1]))?;
        if k_raw == 0 || k_raw >= u128::from(bits) {
            return None;
        }
        Some((src, shift, k_raw as u8))
    }

    /// Matches `ICmp(pred, lhs, Shl/LShr/AShr(y, k))` (or commuted LHS via `swap_pred`)
    /// for 32/64-bit scalar integers (`1 <= k < bits`).
    pub(crate) fn match_shifted_icmp(
        &self,
        bb: BlockId,
        pred: ICmpPred,
        a: ValueId,
        b: ValueId,
    ) -> Option<ShiftedIcmpMatch> {
        if self.ty(a).is_vec() {
            return None;
        }
        let bits = int_bits(self.ty(a))?;
        if bits != 32 && bits != 64 {
            return None;
        }
        if !self.is_fused(a)
            && let Some((src, shift, amount)) = self.match_shift_operand(bb, b, bits)
        {
            return Some(ShiftedIcmpMatch {
                pred,
                lhs: a,
                rhs_src: src,
                shift,
                amount,
                bits,
                fused_shift: b,
            });
        }
        if !self.is_fused(b)
            && let Some((src, shift, amount)) = self.match_shift_operand(bb, a, bits)
        {
            return Some(ShiftedIcmpMatch {
                pred: swap_pred(pred),
                lhs: b,
                rhs_src: src,
                shift,
                amount,
                bits,
                fused_shift: a,
            });
        }
        None
    }

    /// Emits flag-setting instructions for `a <pred> b`; returns the condition.
    pub(crate) fn icmp_flags(&mut self, pred: ICmpPred, a: ValueId, b: ValueId) -> Result<Cond, CodegenError> {
        let bb = self.cur_ir();
        // Fast 4-bit-per-lane `shrn` movemask zero check: `ICmp(Eq|Ne, movemask(v16i8_cmp), 0)`.
        if matches!(pred, ICmpPred::Eq | ICmpPred::Ne) {
            let shrn_src = if self.ir_const_int(b) == Some(0) {
                self.match_shrn_movemask(bb, a).map(|(_, v)| v)
            } else if self.ir_const_int(a) == Some(0) {
                self.match_shrn_movemask(bb, b).map(|(_, v)| v)
            } else {
                None
            };
            if let Some(vmask) = shrn_src {
                let x = self.emit_shrn_movemask_x(vmask)?;
                self.real(|o| A64Inst::cmp_imm(Size::X, o.ug(x), 0));
                return Ok(pred_cond(pred));
            }
            let shared_shrn = if self.ir_const_int(b) == Some(0) && self.is_shrn_movemask_val(a) {
                Some(a)
            } else if self.ir_const_int(a) == Some(0) && self.is_shrn_movemask_val(b) {
                Some(b)
            } else {
                None
            };
            if let Some(sv) = shared_shrn {
                let x = self.reg(sv)?;
                self.real(|o| A64Inst::cmp_imm(Size::X, o.ug(x), 0));
                return Ok(pred_cond(pred));
            }
        }
        if let Some(tst) = self.match_tst_icmp(bb, pred, a, b) {
            return self.emit_tst_flags(tst);
        }
        if let Some(sh) = self.match_shifted_icmp(bb, pred, a, b) {
            let size = sz(sh.bits);
            let lhs_is_zero = self.const_int(sh.lhs) == Some(0);
            let rlhs = if lhs_is_zero {
                None
            } else {
                Some(self.reg(sh.lhs)?)
            };
            let rsrc = self.reg(sh.rhs_src)?;
            self.real(|o| {
                let rn = match rlhs {
                    Some(rl) => o.ug(rl),
                    None => Gpr::ZR,
                };
                let rm = o.ug(rsrc);
                A64Inst::AddSubShifted {
                    op: AddSubOp::Subs,
                    size,
                    rd: Gpr::ZR,
                    rn,
                    rm,
                    shift: sh.shift,
                    amount: sh.amount,
                }
            });
            return Ok(pred_cond(sh.pred));
        }
        let bits = self.bits_of(a)?;
        if bits == 128 {
            return self.icmp128(pred, a, b);
        }
        let (pred, a, b) = if self.const_int(a).is_some() && self.const_int(b).is_none() {
            (swap_pred(pred), b, a)
        } else {
            (pred, a, b)
        };
        if matches!(pred, ICmpPred::Eq | ICmpPred::Ne)
            && matches!(bits, 32 | 64)
            && !self.is_fused(a)
            && self.const_int(b) == Some(0)
            && self.try_upgrade_last_addsub_to_flag_setting(bb, a, bits)
        {
            return Ok(pred_cond(pred));
        }
        let signed = matches!(pred, ICmpPred::Slt | ICmpPred::Sle | ICmpPred::Sgt | ICmpPred::Sge);
        let allow_cmn = signed || (matches!(pred, ICmpPred::Eq | ICmpPred::Ne) && matches!(bits, 32 | 64));
        let widen = signed && bits < 32;
        let size = if widen { Size::X } else { sz(bits) };
        let ra0 = self.reg(a)?;
        let ra = if widen { self.sext_from(ra0, bits) } else { ra0 };
        let rhs_const = self.const_int(b).map(|c| {
            let v = if allow_cmn { sext_u(c, bits) } else { c as i128 };
            if size == Size::W && !allow_cmn { v & 0xffff_ffff } else { v }
        });
        let mut done = false;
        if let Some(c) = rhs_const {
            if (0..4096).contains(&c) {
                self.real(|o| A64Inst::cmp_imm(size, o.ug(ra), c as u16));
                done = true;
            } else if (-4095..0).contains(&c) {
                self.real(|o| A64Inst::cmn_imm(size, o.ug(ra), (-c) as u16));
                done = true;
            }
        }
        if !done && !widen && matches!(bits, 32 | 64) && let Some(c) = rhs_const {
            let cu = c as u64;
            let tst_match = match pred {
                ICmpPred::Ugt | ICmpPred::Ule => cu
                    .checked_add(1)
                    .filter(|p| {
                        p.is_power_of_two() && (12..u32::from(bits)).contains(&p.trailing_zeros())
                    })
                    .map(|_| {
                        let hi_mask = if size == Size::W {
                            (!cu) & 0xffff_ffff
                        } else {
                            !cu
                        };
                        let cond = if pred == ICmpPred::Ugt {
                            Cond::Ne
                        } else {
                            Cond::Eq
                        };
                        (hi_mask, cond)
                    }),
                ICmpPred::Ult | ICmpPred::Uge => (cu.is_power_of_two()
                    && (12..u32::from(bits)).contains(&cu.trailing_zeros()))
                .then(|| {
                    let raw = !(cu - 1);
                    let hi_mask = if size == Size::W {
                        raw & 0xffff_ffff
                    } else {
                        raw
                    };
                    let cond = if pred == ICmpPred::Ult {
                        Cond::Eq
                    } else {
                        Cond::Ne
                    };
                    (hi_mask, cond)
                }),
                _ => None,
            };
            if let Some((hi_mask, cond)) = tst_match
                && let Some(inst) =
                    A64Inst::logic_imm(LogicImmOp::Ands, size, Gpr::ZR, Gpr::new(0), hi_mask)
            {
                let mut o = OpList::default();
                o.ug(ra);
                self.emit(MKind::Real(inst), o);
                return Ok(cond);
            }
        }
        if !done {
            let rb0 = self.reg(b)?;
            let rb = if widen { self.sext_from(rb0, bits) } else { rb0 };
            self.real(|o| A64Inst::cmp(size, o.ug(ra), o.ug(rb)));
        }
        Ok(pred_cond(pred))
    }

    fn icmp128(&mut self, pred: ICmpPred, a: ValueId, b: ValueId) -> Result<Cond, CodegenError> {
        match pred {
            ICmpPred::Eq | ICmpPred::Ne => {
                let (a, b) = if self.const_int(a).is_some() && self.const_int(b).is_none() {
                    (b, a)
                } else {
                    (a, b)
                };
                let (lo_imm, hi_imm, hi_const) = match self.const_int(b) {
                    Some(c) => {
                        let lo = c as u64;
                        let hi = (c >> 64) as u64;
                        (addsub_imm(lo), (hi <= 31).then_some(hi as u8), Some(hi))
                    }
                    None => (None, None, None),
                };
                let ra = self.regs(a)?;
                let (rb0_opt, rb1_opt) = if lo_imm.is_some() && hi_imm.is_some() {
                    (None, None)
                } else if lo_imm.is_some() && let Some(hi) = hi_const {
                    (None, Some(self.iconst(hi)))
                } else {
                    let rb = self.regs(b)?;
                    (
                        lo_imm.is_none().then_some(rb[0]),
                        hi_imm.is_none().then_some(rb[1]),
                    )
                };
                if let Some((imm12, lsl12)) = lo_imm {
                    self.real(|o| A64Inst::AddSubImm {
                        op: AddSubOp::Subs,
                        size: Size::X,
                        rd: Gpr::ZR,
                        rn: o.ug(ra[0]),
                        imm12,
                        lsl12,
                    });
                } else {
                    let rb0 = rb0_opt.expect("non-imm lo");
                    self.real(|o| A64Inst::cmp(Size::X, o.ug(ra[0]), o.ug(rb0)));
                }
                if let Some(hi5) = hi_imm {
                    self.real(|o| A64Inst::CondCompare {
                        op: CondCmpOp::Ccmp,
                        size: Size::X,
                        rn: o.ug(ra[1]),
                        rhs: CcmpRhs::Imm(hi5),
                        nzcv: 0,
                        cond: Cond::Eq,
                    });
                } else {
                    let rb1 = rb1_opt.expect("non-imm hi");
                    self.real(|o| A64Inst::CondCompare {
                        op: CondCmpOp::Ccmp,
                        size: Size::X,
                        rn: o.ug(ra[1]),
                        rhs: CcmpRhs::Reg(o.ug(rb1)),
                        nzcv: 0,
                        cond: Cond::Eq,
                    });
                }
                Ok(if pred == ICmpPred::Eq { Cond::Eq } else { Cond::Ne })
            }
            _ => {
                let ra = self.regs(a)?;
                let rb = self.regs(b)?;
                // a - b over 128 bits; for gt/le compare b - a.
                let (x, y, cond) = match pred {
                    ICmpPred::Slt => (&ra, &rb, Cond::Lt),
                    ICmpPred::Sge => (&ra, &rb, Cond::Ge),
                    ICmpPred::Ult => (&ra, &rb, Cond::Lo),
                    ICmpPred::Uge => (&ra, &rb, Cond::Hs),
                    ICmpPred::Sgt => (&rb, &ra, Cond::Lt),
                    ICmpPred::Sle => (&rb, &ra, Cond::Ge),
                    ICmpPred::Ugt => (&rb, &ra, Cond::Lo),
                    _ => (&rb, &ra, Cond::Hs),
                };
                let (x0, x1, y0, y1) = (x[0], x[1], y[0], y[1]);
                self.real(|o| A64Inst::cmp(Size::X, o.ug(x0), o.ug(y0)));
                self.real(|o| A64Inst::AddSubCarry {
                    op: CarryOp::Sbcs,
                    size: Size::X,
                    rd: Gpr::ZR,
                    rn: o.ug(x1),
                    rm: o.ug(y1),
                });
                Ok(cond)
            }
        }
    }

    /// Emits flags for a fused `ICmp` / `FCmp` / `ccmp` condition value and returns its `Cond`.
    pub(crate) fn emit_fused_cond_flags(&mut self, cond: ValueId) -> Result<Cond, CodegenError> {
        let def = self.def_inst(cond).expect("fused condition");
        if def.op == Opcode::ICmp {
            let dops = self.f.inst_raw_operands(def);
            let pred = ICmpPred::from_u16(def.aux).unwrap_or(ICmpPred::Eq);
            self.icmp_flags(pred, ValueId::new(dops[0]), ValueId::new(dops[1]))
        } else if def.op == Opcode::FCmp {
            let dops = self.f.inst_raw_operands(def);
            let pred = wz_ir::FCmpPred::from_u16(def.aux).unwrap_or(wz_ir::FCmpPred::Oeq);
            self.fcmp_flags_single(pred, ValueId::new(dops[0]), ValueId::new(dops[1]))
        } else {
            let bb = self.cur_ir();
            if let Some(bm) = self.match_or_bitmask_inst(bb, def) {
                self.emit_or_bitmask_flags(&bm)
            } else {
                let cc = self.match_ccmp_inst(bb, def).expect("fused ccmp");
                self.emit_ccmp_flags(cc)
            }
        }
    }

    /// Emits flags for a `Select` condition (fused compare or `tst rc, #1`).
    pub(crate) fn select_cond_flags(&mut self, c: ValueId) -> Result<Cond, CodegenError> {
        if self.is_fused(c) {
            return self.emit_fused_cond_flags(c);
        }
        let rc = self.reg(c)?;
        self.real(|o| A64Inst::logic_imm(LogicImmOp::Ands, Size::W, Gpr::ZR, o.ug(rc), 1).unwrap());
        Ok(Cond::Ne)
    }

    /// Matches single-use same-block `Add(Mul(m1, m2), acc)` / `Add(acc, Mul(m1, m2))`
    /// (`madd`) and `Sub(acc, Mul(m1, m2))` (`msub`) for scalar integers `<= 64` bits.
    pub(crate) fn match_madd_msub(
        &self,
        bb: BlockId,
        op: Opcode,
        a: ValueId,
        b: ValueId,
    ) -> Option<(bool, ValueId, ValueId, ValueId, ValueId)> {
        if !matches!(op, Opcode::Add | Opcode::Sub) {
            return None;
        }
        let ty = self.ty(a);
        if ty.is_vec() {
            return None;
        }
        let bits = int_bits(ty)?;
        if bits > 64 {
            return None;
        }
        let full_mask = mask64(bits);
        let is_cheap_const_mul = |v: ValueId| -> bool {
            let Some(c) = self.ir_const_int(v) else {
                return false;
            };
            let cv = (c as u64) & full_mask;
            cv == 0 || cv.is_power_of_two() || matches!(cv, 3 | 5 | 9)
        };
        let try_mul = |mul_v: ValueId, acc: ValueId| -> Option<(ValueId, ValueId, ValueId, ValueId)> {
            if self.uses.get(mul_v.index()).copied().unwrap_or(0) != 1
                || !self.in_block(mul_v, bb)
                || self.is_fused(acc)
            {
                return None;
            }
            // Don't force materializing a small constant `acc` that `add/sub #imm` would fold.
            if let Some(c) = self.ir_const_int(acc)
                && c <= u128::from(u64::MAX)
                && (addsub_imm(c as u64).is_some()
                    || (op == Opcode::Add && addsub_imm((c as u64).wrapping_neg()).is_some()))
            {
                return None;
            }
            let def = self.def_inst(mul_v)?;
            if def.op != Opcode::Mul {
                return None;
            }
            let mops = self.f.inst_raw_operands(def);
            if mops.len() < 2 {
                return None;
            }
            let (m1, m2) = (ValueId::new(mops[0]), ValueId::new(mops[1]));
            if self.is_fused(m1)
                || self.is_fused(m2)
                || is_cheap_const_mul(m1)
                || is_cheap_const_mul(m2)
            {
                return None;
            }
            Some((mul_v, m1, m2, acc))
        };
        match op {
            Opcode::Add => {
                if let Some((mv, m1, m2, acc)) = try_mul(a, b) {
                    return Some((false, mv, m1, m2, acc));
                }
                if let Some((mv, m1, m2, acc)) = try_mul(b, a) {
                    return Some((false, mv, m1, m2, acc));
                }
                None
            }
            Opcode::Sub => try_mul(b, a).map(|(mv, m1, m2, acc)| (true, mv, m1, m2, acc)),
            _ => None,
        }
    }

    /// Matches single-use same-block `Add`/`Sub`/`And`/`Or`/`Xor` with a constant-shift
    /// (`Shl`/`LShr`/`AShr`) operand for 32-bit and 64-bit scalar integers.
    pub(crate) fn match_shifted_alu(
        &self,
        bb: BlockId,
        op: Opcode,
        a: ValueId,
        b: ValueId,
    ) -> Option<(ValueId, ValueId, ValueId, Shift, u8)> {
        if !matches!(op, Opcode::Add | Opcode::Sub | Opcode::And | Opcode::Or | Opcode::Xor) {
            return None;
        }
        let ty = self.ty(a);
        if ty.is_vec() {
            return None;
        }
        let bits = int_bits(ty)?;
        if bits != 32 && bits != 64 {
            return None;
        }
        let try_shift = |sh_v: ValueId, other: ValueId| -> Option<(ValueId, ValueId, ValueId, Shift, u8)> {
            if self.is_fused(other) || self.ir_const_int(other).is_some_and(|c| c != 0) {
                return None;
            }
            if self.uses.get(sh_v.index()).copied().unwrap_or(0) != 1 || !self.in_block(sh_v, bb) {
                return None;
            }
            let def = self.def_inst(sh_v)?;
            if matches!(def.op, Opcode::LShr | Opcode::AShr)
                && self.match_bitfield_op(bb, def).is_some()
            {
                return None;
            }
            let (src, shift, amt) = self.match_shift_operand(bb, sh_v, bits)?;
            Some((sh_v, other, src, shift, amt))
        };
        if let Some(m) = try_shift(b, a) {
            return Some(m);
        }
        if op != Opcode::Sub
            && let Some(m) = try_shift(a, b)
        {
            return Some(m);
        }
        None
    }

    /// Matches `Select(c, op(y), x)` or `Select(c, x, op(y))` where `op(y)` is a single-use
    /// same-block `Add(y, 1)` (`csinc`), `Neg(y)` / `Sub(0, y)` (`csneg`), or
    /// `Not(y)` / `Xor(y, -1)` (`csinv`) on 32-bit or 64-bit scalar integers.
    /// Returns `(cs_op, invert_cond, fused_arm, rn, rm)` such that
    /// `cs_op rd, rn, rm, (if invert_cond { !cond } else { cond })` computes the select.
    pub(crate) fn match_cond_sel_op(
        &self,
        bb: BlockId,
        c: ValueId,
        t: ValueId,
        f: ValueId,
    ) -> Option<(CondSelOp, bool, ValueId, ValueId, ValueId)> {
        if self.ir_const_int(c).is_some() {
            return None;
        }
        let ty = self.ty(t);
        if ty.is_vec() {
            return None;
        }
        let bits = int_bits(ty)?;
        if bits != 32 && bits != 64 {
            return None;
        }
        let all_ones: u128 = if bits == 64 { u128::from(u64::MAX) } else { u128::from(u32::MAX) };
        let match_arm = |arm: ValueId, keep: ValueId| -> Option<(CondSelOp, ValueId)> {
            if self.uses.get(arm.index()).copied().unwrap_or(0) != 1
                || !self.in_block(arm, bb)
                || self.is_fused(keep)
            {
                return None;
            }
            let def = self.def_inst(arm)?;
            let ops = self.f.inst_raw_operands(def);
            let res = match def.op {
                Opcode::Add if ops.len() == 2 => {
                    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                    if self.ir_const_int(b) == Some(1) {
                        Some((CondSelOp::Csinc, a))
                    } else if self.ir_const_int(a) == Some(1) {
                        Some((CondSelOp::Csinc, b))
                    } else {
                        None
                    }
                }
                Opcode::Sub if ops.len() == 2 => {
                    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                    if self.ir_const_int(a) == Some(0) {
                        Some((CondSelOp::Csneg, b))
                    } else {
                        None
                    }
                }
                Opcode::Xor if ops.len() == 2 => {
                    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                    if self.ir_const_int(b) == Some(all_ones) {
                        Some((CondSelOp::Csinv, a))
                    } else if self.ir_const_int(a) == Some(all_ones) {
                        Some((CondSelOp::Csinv, b))
                    } else {
                        None
                    }
                }
                Opcode::Not if ops.len() == 1 => Some((CondSelOp::Csinv, ValueId::new(ops[0]))),
                Opcode::Neg if ops.len() == 1 => Some((CondSelOp::Csneg, ValueId::new(ops[0]))),
                _ => None,
            }?;
            if self.is_fused(res.1) {
                return None;
            }
            Some(res)
        };
        if let Some((cs_op, y)) = match_arm(f, t) {
            return Some((cs_op, false, f, t, y));
        }
        if let Some((cs_op, y)) = match_arm(t, f) {
            return Some((cs_op, true, t, f, y));
        }
        None
    }

    pub(crate) fn lower_select(&mut self, c: ValueId, t: ValueId, f: ValueId, res: ValueId) -> Result<(), CodegenError> {
        if self.ty(t).is_vec() {
            return self.lower_vec_scalar_select(c, t, f, res);
        }
        if let Some(k) = self.const_int(c) {
            return self.alias(res, if k & 1 != 0 { t } else { f });
        }
        if let Some(bits) = int_bits(self.ty(t))
            && bits <= 64
        {
            let size = sz(bits);
            let full_mask = mask64(bits);
            let tc = self.const_int(t).map(|v| (v as u64) & full_mask);
            let fc = self.const_int(f).map(|v| (v as u64) & full_mask);
            let all_ones_ok = bits == 32 || bits == 64;
            let t_all1 = all_ones_ok && tc == Some(full_mask);
            let f_all1 = all_ones_ok && fc == Some(full_mask);

            if tc == Some(1) && fc == Some(0) {
                let cond = self.select_cond_flags(c)?;
                let d = self.new_g();
                self.real(|o| A64Inst::cset(size, o.dg(d), cond));
                self.set1(res, d);
                return Ok(());
            }
            if tc == Some(0) && fc == Some(1) {
                let cond = self.select_cond_flags(c)?;
                let d = self.new_g();
                self.real(|o| A64Inst::cset(size, o.dg(d), cond.invert()));
                self.set1(res, d);
                return Ok(());
            }
            if t_all1 && fc == Some(0) {
                let cond = self.select_cond_flags(c)?;
                let d = self.new_g();
                self.real(|o| A64Inst::csetm(size, o.dg(d), cond));
                self.set1(res, d);
                return Ok(());
            }
            if tc == Some(0) && f_all1 {
                let cond = self.select_cond_flags(c)?;
                let d = self.new_g();
                self.real(|o| A64Inst::csetm(size, o.dg(d), cond.invert()));
                self.set1(res, d);
                return Ok(());
            }

            if let Some((cs_op, invert_cond, _fused_arm, rn_v, rm_v)) =
                self.match_cond_sel_op(self.cur_ir(), c, t, f)
            {
                let rn_is_zero = self.const_int(rn_v) == Some(0);
                let rn = if rn_is_zero {
                    None
                } else {
                    Some(self.reg(rn_v)?)
                };
                let rm = self.reg(rm_v)?;
                let cond = self.select_cond_flags(c)?;
                let eff_cond = if invert_cond { cond.invert() } else { cond };
                let d = self.new_g();
                self.real(|o| {
                    let rd = o.dg(d);
                    let r_n = match rn {
                        Some(r) => o.ug(r),
                        None => Gpr::ZR,
                    };
                    let r_m = o.ug(rm);
                    A64Inst::csel(cs_op, size, rd, r_n, r_m, eff_cond)
                });
                self.set1(res, d);
                return Ok(());
            }

            if tc == Some(0) {
                let rf = self.reg(f)?;
                let cond = self.select_cond_flags(c)?;
                let d = self.new_g();
                self.real(|o| A64Inst::csel(CondSelOp::Csel, size, o.dg(d), Gpr::ZR, o.ug(rf), cond));
                self.set1(res, d);
                return Ok(());
            }
            if fc == Some(0) {
                let rt = self.reg(t)?;
                let cond = self.select_cond_flags(c)?;
                let d = self.new_g();
                self.real(|o| A64Inst::csel(CondSelOp::Csel, size, o.dg(d), o.ug(rt), Gpr::ZR, cond));
                self.set1(res, d);
                return Ok(());
            }
            if tc == Some(1) {
                let rf = self.reg(f)?;
                let cond = self.select_cond_flags(c)?;
                let d = self.new_g();
                self.real(|o| {
                    A64Inst::csel(CondSelOp::Csinc, size, o.dg(d), o.ug(rf), Gpr::ZR, cond.invert())
                });
                self.set1(res, d);
                return Ok(());
            }
            if fc == Some(1) {
                let rt = self.reg(t)?;
                let cond = self.select_cond_flags(c)?;
                let d = self.new_g();
                self.real(|o| A64Inst::csel(CondSelOp::Csinc, size, o.dg(d), o.ug(rt), Gpr::ZR, cond));
                self.set1(res, d);
                return Ok(());
            }
            if t_all1 {
                let rf = self.reg(f)?;
                let cond = self.select_cond_flags(c)?;
                let d = self.new_g();
                self.real(|o| {
                    A64Inst::csel(CondSelOp::Csinv, size, o.dg(d), o.ug(rf), Gpr::ZR, cond.invert())
                });
                self.set1(res, d);
                return Ok(());
            }
            if f_all1 {
                let rt = self.reg(t)?;
                let cond = self.select_cond_flags(c)?;
                let d = self.new_g();
                self.real(|o| A64Inst::csel(CondSelOp::Csinv, size, o.dg(d), o.ug(rt), Gpr::ZR, cond));
                self.set1(res, d);
                return Ok(());
            }
        }
        // Materialize `t` and `f` BEFORE emitting flags so nothing can clobber NZCV.
        let rt = self.regs(t)?;
        let rf = self.regs(f)?;
        let cond = self.select_cond_flags(c)?;
        let mut out = Vec::with_capacity(rt.len());
        for (&x, &y) in rt.iter().zip(&rf) {
            if self.vc.classes[x.index()] == RegClass::Gpr64 {
                let d = self.rrr(|d, p, q| A64Inst::csel(crate::enc::CondSelOp::Csel, Size::X, d, p, q, cond), x, y);
                out.push(d);
            } else {
                let d = self.new_f();
                let size = match self.fp_size_of(t, out.len()) {
                    FpSize::H => FpSize::S,
                    s => s,
                };
                self.real(|o| A64Inst::FpCsel {
                    size,
                    rd: o.dv(d),
                    rn: o.uv(x),
                    rm: o.uv(y),
                    cond,
                });
                out.push(d);
            }
        }
        self.set(res, out);
        Ok(())
    }

    /// FP precision of part `idx` of `v`.
    pub(crate) fn fp_size_of(&self, v: ValueId, idx: usize) -> FpSize {
        match crate::abi::type_parts(self.ty(v)).ok().and_then(|p| p.get(idx).copied()) {
            Some(crate::abi::Part::Fp(s)) => s,
            _ => FpSize::D,
        }
    }

    // ------------------------------------------------------------- overflow

    pub(crate) fn lower_overflow(
        &mut self,
        op: Opcode,
        signed: bool,
        a: ValueId,
        b: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let bits = self.bits_of(a)?;
        if bits == 128 {
            return self.overflow128(op, signed, a, b, res);
        }
        let (a, b) = if op == Opcode::AddOverflow
            && self.const_int(a).is_some()
            && self.const_int(b).is_none()
        {
            (b, a)
        } else {
            (a, b)
        };
        let ra = self.reg(a)?;
        let (val, ovf) = if bits >= 32 {
            let size = sz(bits);
            match op {
                Opcode::AddOverflow | Opcode::SubOverflow => {
                    let aop = if op == Opcode::AddOverflow { AddSubOp::Adds } else { AddSubOp::Subs };
                    let mask = if size == Size::W { 0xffff_ffff } else { u64::MAX };
                    let d = if let Some(c) = self.const_int(b)
                        && c <= u128::from(u64::MAX)
                        && let Some((imm12, lsl12)) = addsub_imm((c as u64) & mask)
                    {
                        let d = self.new_g();
                        self.real(|o| A64Inst::AddSubImm {
                            op: aop,
                            size,
                            rd: o.dg(d),
                            rn: o.ug(ra),
                            imm12,
                            lsl12,
                        });
                        d
                    } else {
                        let rb = self.reg(b)?;
                        self.rrr(|d, x, y| A64Inst::add_reg(aop, size, d, x, y), ra, rb)
                    };
                    let cond = match (op, signed) {
                        (_, true) => Cond::Vs,
                        (Opcode::AddOverflow, false) => Cond::Hs,
                        _ => Cond::Lo,
                    };
                    (d, self.cset(cond))
                }
                _ if bits == 64 => {
                    let rb = self.reg(b)?;
                    let lo = self.rrr(|d, x, y| A64Inst::mul(Size::X, d, x, y), ra, rb);
                    let hi = self.rrr(|d, x, y| A64Inst::mulh(signed, d, x, y), ra, rb);
                    if signed {
                        self.real(|o| A64Inst::AddSubShifted {
                            op: AddSubOp::Subs,
                            size: Size::X,
                            rd: Gpr::ZR,
                            rn: o.ug(hi),
                            rm: o.ug(lo),
                            shift: Shift::Asr,
                            amount: 63,
                        });
                    } else {
                        self.real(|o| A64Inst::cmp_imm(Size::X, o.ug(hi), 0));
                    }
                    (lo, self.cset(Cond::Ne))
                }
                _ => {
                    let rb = self.reg(b)?;
                    let p = self.rrr(|d, x, y| A64Inst::mull(signed, d, x, y), ra, rb);
                    if signed {
                        self.real(|o| {
                            let r = o.ug(p);
                            A64Inst::AddSubExtended {
                                op: AddSubOp::Subs,
                                size: Size::X,
                                rd: Gpr::ZR,
                                rn: r,
                                rm: r,
                                extend: Extend::Sxtw,
                                amount: 0,
                            }
                        });
                    } else {
                        self.real(|o| {
                            A64Inst::logic_imm(LogicImmOp::Ands, Size::X, Gpr::ZR, o.ug(p), 0xffff_ffff_0000_0000).unwrap()
                        });
                    }
                    let c = self.cset(Cond::Ne);
                    (self.zext_from(p, 32), c)
                }
            }
        } else if signed {
            let rb = self.reg(b)?;
            let sa = self.sext_from(ra, bits);
            let sb = self.sext_from(rb, bits);
            let e = match op {
                Opcode::AddOverflow => self.rrr(|d, x, y| A64Inst::add_reg(AddSubOp::Add, Size::X, d, x, y), sa, sb),
                Opcode::SubOverflow => self.rrr(|d, x, y| A64Inst::add_reg(AddSubOp::Sub, Size::X, d, x, y), sa, sb),
                _ => self.rrr(|d, x, y| A64Inst::mul(Size::X, d, x, y), sa, sb),
            };
            let se = self.sext_from(e, bits);
            self.real(|o| A64Inst::cmp(Size::X, o.ug(e), o.ug(se)));
            let c = self.cset(Cond::Ne);
            (self.zext_from(e, bits), c)
        } else {
            match op {
                Opcode::SubOverflow => {
                    let imm = self
                        .const_int(b)
                        .filter(|&c| c <= u128::from(u64::MAX))
                        .and_then(|c| addsub_imm((c as u64) & mask64(bits)));
                    let (c, e) = if let Some((imm12, lsl12)) = imm {
                        self.real(|o| A64Inst::AddSubImm {
                            op: AddSubOp::Subs,
                            size: Size::W,
                            rd: Gpr::ZR,
                            rn: o.ug(ra),
                            imm12,
                            lsl12,
                        });
                        let c = self.cset(Cond::Lo);
                        let e = self.new_g();
                        self.real(|o| A64Inst::AddSubImm {
                            op: AddSubOp::Sub,
                            size: Size::W,
                            rd: o.dg(e),
                            rn: o.ug(ra),
                            imm12,
                            lsl12,
                        });
                        (c, e)
                    } else {
                        let rb = self.reg(b)?;
                        self.real(|o| A64Inst::cmp(Size::W, o.ug(ra), o.ug(rb)));
                        let c = self.cset(Cond::Lo);
                        let e = self.rrr(|d, x, y| A64Inst::add_reg(AddSubOp::Sub, Size::W, d, x, y), ra, rb);
                        (c, e)
                    };
                    (self.zext_from(e, bits), c)
                }
                _ => {
                    let imm = if op == Opcode::AddOverflow {
                        self.const_int(b)
                            .filter(|&c| c <= u128::from(u64::MAX))
                            .and_then(|c| addsub_imm((c as u64) & mask64(bits)))
                    } else {
                        None
                    };
                    let e = if let Some((imm12, lsl12)) = imm {
                        let e = self.new_g();
                        self.real(|o| A64Inst::AddSubImm {
                            op: AddSubOp::Add,
                            size: Size::W,
                            rd: o.dg(e),
                            rn: o.ug(ra),
                            imm12,
                            lsl12,
                        });
                        e
                    } else {
                        let rb = self.reg(b)?;
                        if op == Opcode::AddOverflow {
                            self.rrr(|d, x, y| A64Inst::add_reg(AddSubOp::Add, Size::W, d, x, y), ra, rb)
                        } else {
                            self.rrr(|d, x, y| A64Inst::mul(Size::W, d, x, y), ra, rb)
                        }
                    };
                    let hi_mask = !mask64(bits) & 0xffff_ffff;
                    self.real(|o| A64Inst::logic_imm(LogicImmOp::Ands, Size::W, Gpr::ZR, o.ug(e), hi_mask).unwrap());
                    let c = self.cset(Cond::Ne);
                    (self.zext_from(e, bits), c)
                }
            }
        };
        self.set(res, vec![val, ovf]);
        Ok(())
    }

    pub(crate) fn lower_carry(
        &mut self,
        op: Opcode,
        a: ValueId,
        b: ValueId,
        cin: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let bits = self.bits_of(a)?;
        let ra = self.regs(a)?;
        let rb = self.regs(b)?;
        let rc = self.reg(cin)?;
        let add = op == Opcode::AddCarry;
        if bits < 64 {
            let (x, y) = (ra[0], rb[0]);
            let t = if add {
                let s = self.rrr(|d, p, q| A64Inst::add_reg(AddSubOp::Add, Size::X, d, p, q), x, y);
                self.rrr(|d, p, q| A64Inst::add_reg(AddSubOp::Add, Size::X, d, p, q), s, rc)
            } else {
                let s = self.rrr(|d, p, q| A64Inst::add_reg(AddSubOp::Sub, Size::X, d, p, q), x, y);
                self.rrr(|d, p, q| A64Inst::add_reg(AddSubOp::Sub, Size::X, d, p, q), s, rc)
            };
            let out = if add {
                self.rr(|d, p| A64Inst::lsr_imm(Size::X, d, p, bits), t)
            } else {
                self.rr(|d, p| A64Inst::lsr_imm(Size::X, d, p, 63), t)
            };
            let v = self.zext_from(t, bits);
            self.set(res, vec![v, out]);
            return Ok(());
        }
        // Load the carry flag: C = cin for adc, C = !cin for sbc.
        if add {
            self.real(|o| A64Inst::cmp_imm(Size::W, o.ug(rc), 1));
        } else {
            self.real(|o| A64Inst::add_reg(AddSubOp::Subs, Size::W, Gpr::ZR, Gpr::ZR, o.ug(rc)));
        }
        let cop = if add { CarryOp::Adcs } else { CarryOp::Sbcs };
        let mut vals = Vec::new();
        for (&x, &y) in ra.iter().zip(&rb) {
            let d = self.rrr(
                |d, p, q| A64Inst::AddSubCarry {
                    op: cop,
                    size: Size::X,
                    rd: d,
                    rn: p,
                    rm: q,
                },
                x,
                y,
            );
            vals.push(d);
        }
        let c = self.cset(if add { Cond::Hs } else { Cond::Lo });
        vals.push(c);
        self.set(res, vals);
        Ok(())
    }

    // ----------------------------------------------------------------- casts

    pub(crate) fn lower_cast(&mut self, op: Opcode, a: ValueId, res: ValueId) -> Result<(), CodegenError> {
        let st = self.ty(a);
        let dt = self.ty(res);
        if st.is_vec() || dt.is_vec() {
            if op == Opcode::Bitcast {
                return self.lower_vec_bitcast(a, res, st, dt);
            }
            if matches!(op, Opcode::SExt | Opcode::ZExt) {
                return self.lower_vec_int_ext(op == Opcode::SExt, a, res);
            }
            return Err(CodegenError::unsupported(&format!("SIMD {}", op.as_str())));
        }
        if op == Opcode::Bitcast {
            return self.lower_bitcast(a, res, st, dt);
        }
        let sb = int_bits(st).ok_or_else(|| CodegenError::unsupported(&format!("{} from {st}", op.as_str())))?;
        let db = int_bits(dt).ok_or_else(|| CodegenError::unsupported(&format!("{} to {dt}", op.as_str())))?;
        let ra = self.regs(a)?;
        let lo = ra[0];
        let out = match op {
            Opcode::SExt => {
                let s = self.sext_from(lo, sb);
                if db == 128 {
                    let s = if sb == 128 { lo } else { s };
                    let hi = self.rr(|d, x| A64Inst::asr_imm(Size::X, d, x, 63), s);
                    vec![s, hi]
                } else {
                    vec![self.zext_from(s, db)]
                }
            }
            _ => {
                // Trunc / ZExt / PtrToInt / IntToPtr on canonical values.
                if db == 128 {
                    if sb == 128 {
                        ra
                    } else {
                        let z = self.iconst(0);
                        vec![lo, z]
                    }
                } else if db < sb {
                    if (self.is_low_bits_only(res) && matches!(db, 8 | 16))
                        || self.already_zero_extended_to(a, sb, db)
                    {
                        vec![lo]
                    } else {
                        vec![self.zext_from(lo, db)]
                    }
                } else {
                    vec![lo]
                }
            }
        };
        self.set(res, out);
        Ok(())
    }

    /// Returns `true` if integer value `v` (of width `sb`) is already provably
    /// zero-extended within `db` bits (`0 <= v < (1 << db)`), allowing `Trunc`
    /// to skip emitting a redundant `and w, w, #(2^db - 1)` mask.
    fn already_zero_extended_to(&self, v: ValueId, sb: u8, db: u8) -> bool {
        if db == 0 || db >= 64 {
            return false;
        }
        let dst_mask = (1u64 << db) - 1;
        let Some(def) = self.def_inst(v) else {
            return false;
        };
        let ops = self.f.inst_raw_operands(def);
        match def.op {
            Opcode::And if ops.len() >= 2 => {
                self.ir_const_int(ValueId::new(ops[1]))
                    .is_some_and(|c| (c as u64) <= dst_mask)
                    || self
                        .ir_const_int(ValueId::new(ops[0]))
                        .is_some_and(|c| (c as u64) <= dst_mask)
            }
            Opcode::LShr if ops.len() >= 2 => self
                .ir_const_int(ValueId::new(ops[1]))
                .is_some_and(|sh| sh < u128::from(sb) && (sb as u128 - sh) <= u128::from(db)),
            Opcode::ZExt if !ops.is_empty() => {
                int_bits(self.ty(ValueId::new(ops[0]))).is_some_and(|ib| ib <= db)
            }
            _ => false,
        }
    }

    fn lower_bitcast(&mut self, a: ValueId, res: ValueId, st: TypeId, dt: TypeId) -> Result<(), CodegenError> {
        let sp = crate::abi::type_parts(st)?;
        let dp = crate::abi::type_parts(dt)?;
        if sp == dp {
            return self.alias(res, a);
        }
        let ra = self.reg(a)?;
        let r = match (st, dt) {
            (TypeId::I16, TypeId::F16) => {
                let d = self.new_f();
                self.real(|o| A64Inst::FmovFromGpr {
                    size: FpSize::S,
                    int_size: Size::W,
                    rd: o.dv(d),
                    rn: o.ug(ra),
                });
                d
            }
            (TypeId::F16, TypeId::I16) => {
                let g = self.new_g();
                self.real(|o| A64Inst::FmovToGpr {
                    size: FpSize::S,
                    int_size: Size::W,
                    rd: o.dg(g),
                    rn: o.uv(ra),
                });
                self.zext_from(g, 16)
            }
            (TypeId::I32, TypeId::F32) | (TypeId::I64 | TypeId::PTR, TypeId::F64) => {
                let (size, isz) = if dt == TypeId::F32 { (FpSize::S, Size::W) } else { (FpSize::D, Size::X) };
                let d = self.new_f();
                self.real(|o| A64Inst::FmovFromGpr {
                    size,
                    int_size: isz,
                    rd: o.dv(d),
                    rn: o.ug(ra),
                });
                d
            }
            (TypeId::F32, TypeId::I32) | (TypeId::F64, TypeId::I64 | TypeId::PTR) => {
                let (size, isz) = if st == TypeId::F32 { (FpSize::S, Size::W) } else { (FpSize::D, Size::X) };
                let d = self.new_g();
                self.real(|o| A64Inst::FmovToGpr {
                    size,
                    int_size: isz,
                    rd: o.dg(d),
                    rn: o.uv(ra),
                });
                d
            }
            _ => return Err(CodegenError::unsupported(&format!("bitcast {st} -> {dt}"))),
        };
        self.set1(res, r);
        Ok(())
    }

    // ---------------------------------------------------------------- i128

    fn lower_i128_binop(&mut self, op: Opcode, a: ValueId, b: ValueId, res: ValueId) -> Result<(), CodegenError> {
        let out = match op {
            Opcode::SDiv | Opcode::UDiv | Opcode::SRem | Opcode::URem => {
                let h = match op {
                    Opcode::SDiv => HelperId::Divti3,
                    Opcode::UDiv => HelperId::Udivti3,
                    Opcode::SRem => HelperId::Modti3,
                    _ => HelperId::Umodti3,
                };
                let ra = self.regs(a)?;
                let rb = self.regs(b)?;
                let sym = self.mi.helper(h);
                let args = vec![(ra[0], px(0)), (ra[1], px(1)), (rb[0], px(2)), (rb[1], px(3))];
                self.call_helper(sym, args, &[px(0), px(1)])
            }
            Opcode::Shl | Opcode::LShr | Opcode::AShr => {
                let ra = self.regs(a)?;
                if let Some(raw_k) = self.ir_const_int(b) {
                    self.shift128_const(op, &ra, (raw_k as u64) & 127)
                } else {
                    let n = self.regs(b)?[0];
                    self.shift128(op, &ra, n)
                }
            }
            Opcode::Rotl | Opcode::Rotr => {
                let ra = self.regs(a)?;
                let n = self.regs(b)?[0];
                let m = self.rr(|d, x| A64Inst::neg(Size::X, d, x), n);
                let (first, second) = if op == Opcode::Rotl { (Opcode::Shl, Opcode::LShr) } else { (Opcode::LShr, Opcode::Shl) };
                let x = self.shift128(first, &ra, n);
                let y = self.shift128(second, &ra, m);
                let lo = self.rrr(|d, p, q| A64Inst::logic(LogicOp::Orr, Size::X, d, p, q), x[0], y[0]);
                let hi = self.rrr(|d, p, q| A64Inst::logic(LogicOp::Orr, Size::X, d, p, q), x[1], y[1]);
                vec![lo, hi]
            }
            _ => {
                match op {
                    Opcode::Add | Opcode::Sub => {
                        let is_add = op == Opcode::Add;
                        let (a, b) = if is_add
                            && self.i128_hi_is_zero(a)
                            && !self.i128_hi_is_zero(b)
                        {
                            (b, a)
                        } else {
                            (a, b)
                        };
                        let a_hi_zero = self.i128_hi_is_zero(a);
                        let b_hi_zero = self.i128_hi_is_zero(b);
                        let b0_imm = self.const_int(b).and_then(|c| addsub_imm(c as u64));
                        let (a0, a1_opt) = if a_hi_zero {
                            (self.reg(a)?, None)
                        } else {
                            let ra = self.regs(a)?;
                            (ra[0], Some(ra[1]))
                        };
                        // Resolve all `b` registers BEFORE emitting flag-setting `adds`/`subs`.
                        let (b0_opt, b1_opt) = match (b0_imm.is_some(), b_hi_zero) {
                            (true, true) => (None, None),
                            (false, true) => (Some(self.reg(b)?), None),
                            (true, false) => (None, Some(self.regs(b)?[1])),
                            (false, false) => {
                                let rb = self.regs(b)?;
                                (Some(rb[0]), Some(rb[1]))
                            }
                        };
                        let (o1, o2) = if is_add {
                            (AddSubOp::Adds, CarryOp::Adc)
                        } else {
                            (AddSubOp::Subs, CarryOp::Sbc)
                        };
                        let lo = if let Some((imm12, lsl12)) = b0_imm {
                            let d = self.new_g();
                            self.real(|o| A64Inst::AddSubImm {
                                op: o1,
                                size: Size::X,
                                rd: o.dg(d),
                                rn: o.ug(a0),
                                imm12,
                                lsl12,
                            });
                            d
                        } else {
                            let b0 = b0_opt.expect("non-imm b0");
                            self.rrr(|d, x, y| A64Inst::add_reg(o1, Size::X, d, x, y), a0, b0)
                        };
                        let hi = {
                            let d = self.new_g();
                            self.real(|o| {
                                let rd = o.dg(d);
                                let rn = match a1_opt {
                                    Some(r) => o.ug(r),
                                    None => Gpr::ZR,
                                };
                                let rm = match b1_opt {
                                    Some(r) => o.ug(r),
                                    None => Gpr::ZR,
                                };
                                A64Inst::AddSubCarry {
                                    op: o2,
                                    size: Size::X,
                                    rd,
                                    rn,
                                    rm,
                                }
                            });
                            d
                        };
                        vec![lo, hi]
                    }
                    Opcode::Mul => {
                        let ra = self.regs(a)?;
                        let rb = self.regs(b)?;
                        let (a0, a1, b0, b1) = (ra[0], ra[1], rb[0], rb[1]);
                        let a_hi_zero = self.i128_hi_is_zero(a);
                        let b_hi_zero = self.i128_hi_is_zero(b);
                        let lo = self.rrr(|d, x, y| A64Inst::mul(Size::X, d, x, y), a0, b0);
                        let mut hi = self.rrr(|d, x, y| A64Inst::mulh(false, d, x, y), a0, b0);
                        if !b_hi_zero {
                            hi = self.madd(a0, b1, hi);
                        }
                        if !a_hi_zero {
                            hi = self.madd(a1, b0, hi);
                        }
                        vec![lo, hi]
                    }
                    Opcode::And | Opcode::Or | Opcode::Xor => {
                        let ra = self.regs(a)?;
                        let rb = self.regs(b)?;
                        let (a0, a1, b0, b1) = (ra[0], ra[1], rb[0], rb[1]);
                        let lop = match op {
                            Opcode::And => LogicOp::And,
                            Opcode::Or => LogicOp::Orr,
                            _ => LogicOp::Eor,
                        };
                        let lo = self.rrr(|d, x, y| A64Inst::logic(lop, Size::X, d, x, y), a0, b0);
                        let hi = self.rrr(|d, x, y| A64Inst::logic(lop, Size::X, d, x, y), a1, b1);
                        vec![lo, hi]
                    }
                    _ => return Err(CodegenError::unsupported(&format!("i128 {}", op.as_str()))),
                }
            }
        };
        self.set(res, out);
        Ok(())
    }

    /// True when the upper 64 bits of an `i128` value are statically zero
    /// (e.g. `ZExt` from `<= 64`-bit integer, masked `And`, `LShr` by `>= 64`,
    /// `Select`, shallow acyclic `Phi`, or small constant).
    fn i128_hi_is_zero(&self, v: ValueId) -> bool {
        self.i128_hi_is_zero_depth(v, 0)
    }

    fn i128_const_hi_is_zero(&self, v: ValueId) -> bool {
        let Some(def) = self.def_inst(v) else {
            return false;
        };
        match def.op {
            Opcode::ConstZero => true,
            Opcode::ConstInt => {
                matches!(
                    self.f.aux_consts.get(def.ops_start as usize),
                    Some(wz_ir::ConstData::Int(val)) if (*val >> 64) == 0
                )
            }
            _ => false,
        }
    }

    fn i128_hi_is_zero_depth(&self, v: ValueId, depth: u8) -> bool {
        if depth > 4 {
            return false;
        }
        let Some(def) = self.def_inst(v) else {
            return false;
        };
        match def.op {
            Opcode::ConstZero => true,
            Opcode::ConstInt => {
                matches!(
                    self.f.aux_consts.get(def.ops_start as usize),
                    Some(wz_ir::ConstData::Int(val)) if (*val >> 64) == 0
                )
            }
            Opcode::ZExt => {
                let ops = self.f.inst_raw_operands(def);
                ops.first()
                    .and_then(|&raw| int_bits(self.ty(ValueId::new(raw))))
                    .is_some_and(|bits| bits <= 64)
            }
            Opcode::And => {
                let ops = self.f.inst_raw_operands(def);
                ops.len() == 2 && {
                    let a = ValueId::new(ops[0]);
                    let b = ValueId::new(ops[1]);
                    self.i128_const_hi_is_zero(a)
                        || self.i128_const_hi_is_zero(b)
                        || (depth < 4
                            && (self.i128_hi_is_zero_depth(a, depth + 1)
                                || self.i128_hi_is_zero_depth(b, depth + 1)))
                }
            }
            Opcode::LShr => {
                let ops = self.f.inst_raw_operands(def);
                ops.len() == 2
                    && self
                        .ir_const_int(ValueId::new(ops[1]))
                        .is_some_and(|sh| (64..128).contains(&sh))
            }
            Opcode::Select => {
                let ops = self.f.inst_raw_operands(def);
                ops.len() == 3
                    && depth < 4
                    && self.i128_hi_is_zero_depth(ValueId::new(ops[1]), depth + 1)
                    && self.i128_hi_is_zero_depth(ValueId::new(ops[2]), depth + 1)
            }
            Opcode::Phi if depth <= 1 => {
                let ops = self.f.inst_raw_operands(def);
                if ops.is_empty() || !ops.len().is_multiple_of(2) {
                    return false;
                }
                let mut i = 0;
                while i + 1 < ops.len() {
                    let inc = ValueId::new(ops[i + 1]);
                    if inc == v || !self.i128_hi_is_zero_depth(inc, depth + 1) {
                        return false;
                    }
                    i += 2;
                }
                true
            }
            _ => false,
        }
    }

    /// Constant-amount 128-bit shift (`0 <= k < 128`) using `extr`/immediate shifts.
    fn shift128_const(&mut self, op: Opcode, a: &[VReg], k: u64) -> Vec<VReg> {
        let (a0, a1) = (a[0], a[1]);
        let x = Size::X;
        if k == 0 {
            return vec![a0, a1];
        }
        match op {
            Opcode::Shl => {
                if k < 64 {
                    let hi = self.rrr(
                        |d, n, m| A64Inst::Extr {
                            size: x,
                            rd: d,
                            rn: n,
                            rm: m,
                            lsb: (64 - k) as u8,
                        },
                        a1,
                        a0,
                    );
                    let lo = self.rr(|d, p| A64Inst::lsl_imm(x, d, p, k as u8), a0);
                    vec![lo, hi]
                } else {
                    let lo = self.iconst(0);
                    let hi = if k == 64 {
                        a0
                    } else {
                        self.rr(|d, p| A64Inst::lsl_imm(x, d, p, (k - 64) as u8), a0)
                    };
                    vec![lo, hi]
                }
            }
            Opcode::LShr => {
                if k < 64 {
                    let lo = self.rrr(
                        |d, n, m| A64Inst::Extr {
                            size: x,
                            rd: d,
                            rn: n,
                            rm: m,
                            lsb: k as u8,
                        },
                        a1,
                        a0,
                    );
                    let hi = self.rr(|d, p| A64Inst::lsr_imm(x, d, p, k as u8), a1);
                    vec![lo, hi]
                } else {
                    let lo = if k == 64 {
                        a1
                    } else {
                        self.rr(|d, p| A64Inst::lsr_imm(x, d, p, (k - 64) as u8), a1)
                    };
                    let hi = self.iconst(0);
                    vec![lo, hi]
                }
            }
            _ => {
                // Arithmetic shift right (`AShr`).
                if k < 64 {
                    let lo = self.rrr(
                        |d, n, m| A64Inst::Extr {
                            size: x,
                            rd: d,
                            rn: n,
                            rm: m,
                            lsb: k as u8,
                        },
                        a1,
                        a0,
                    );
                    let hi = self.rr(|d, p| A64Inst::asr_imm(x, d, p, k as u8), a1);
                    vec![lo, hi]
                } else {
                    let lo = if k == 64 {
                        a1
                    } else {
                        self.rr(|d, p| A64Inst::asr_imm(x, d, p, (k - 64) as u8), a1)
                    };
                    let hi = self.rr(|d, p| A64Inst::asr_imm(x, d, p, 63), a1);
                    vec![lo, hi]
                }
            }
        }
    }

    /// `n * m + acc`.
    fn madd(&mut self, n: VReg, m: VReg, acc: VReg) -> VReg {
        let d = self.new_g();
        self.real(|o| A64Inst::DataProc3 {
            op: DataProc3Op::Madd,
            size: Size::X,
            rd: o.dg(d),
            rn: o.ug(n),
            rm: o.ug(m),
            ra: o.ug(acc),
        });
        d
    }

    /// 128-bit shift by the low 7 bits of `n` (larger amounts are poison).
    fn shift128(&mut self, op: Opcode, a: &[VReg], n: VReg) -> Vec<VReg> {
        let (a0, a1) = (a[0], a[1]);
        let inv = self.rr(|d, x| A64Inst::mvn(Size::X, d, x), n);
        let x = Size::X;
        match op {
            Opcode::Shl => {
                let hi = self.rrr(|d, p, q| A64Inst::shift_reg(Shift::Lsl, x, d, p, q), a1, n);
                let l1 = self.rr(|d, p| A64Inst::lsr_imm(x, d, p, 1), a0);
                let c = self.rrr(|d, p, q| A64Inst::shift_reg(Shift::Lsr, x, d, p, q), l1, inv);
                let hi2 = self.rrr(|d, p, q| A64Inst::logic(LogicOp::Orr, x, d, p, q), hi, c);
                let lo = self.rrr(|d, p, q| A64Inst::shift_reg(Shift::Lsl, x, d, p, q), a0, n);
                self.real(|o| A64Inst::logic_imm(LogicImmOp::Ands, x, Gpr::ZR, o.ug(n), 64).unwrap());
                let rhi = self.rrr(|d, p, q| A64Inst::csel(crate::enc::CondSelOp::Csel, x, d, p, q, Cond::Ne), lo, hi2);
                let rlo = self.rr(|d, p| A64Inst::csel(crate::enc::CondSelOp::Csel, x, d, Gpr::ZR, p, Cond::Ne), lo);
                vec![rlo, rhi]
            }
            _ => {
                let lo = self.rrr(|d, p, q| A64Inst::shift_reg(Shift::Lsr, x, d, p, q), a0, n);
                let h1 = self.rr(|d, p| A64Inst::lsl_imm(x, d, p, 1), a1);
                let c = self.rrr(|d, p, q| A64Inst::shift_reg(Shift::Lsl, x, d, p, q), h1, inv);
                let lo2 = self.rrr(|d, p, q| A64Inst::logic(LogicOp::Orr, x, d, p, q), lo, c);
                let arith = op == Opcode::AShr;
                let sh = if arith { Shift::Asr } else { Shift::Lsr };
                let hi = self.rrr(|d, p, q| A64Inst::shift_reg(sh, x, d, p, q), a1, n);
                let fill = if arith { Some(self.rr(|d, p| A64Inst::asr_imm(x, d, p, 63), a1)) } else { None };
                self.real(|o| A64Inst::logic_imm(LogicImmOp::Ands, x, Gpr::ZR, o.ug(n), 64).unwrap());
                let rlo = self.rrr(|d, p, q| A64Inst::csel(crate::enc::CondSelOp::Csel, x, d, p, q, Cond::Ne), hi, lo2);
                let rhi = match fill {
                    Some(f) => self.rrr(|d, p, q| A64Inst::csel(crate::enc::CondSelOp::Csel, x, d, p, q, Cond::Ne), f, hi),
                    None => self.rr(|d, p| A64Inst::csel(crate::enc::CondSelOp::Csel, x, d, Gpr::ZR, p, Cond::Ne), hi),
                };
                vec![rlo, rhi]
            }
        }
    }

    fn lower_i128_unop(&mut self, op: Opcode, a: ValueId, res: ValueId) -> Result<(), CodegenError> {
        let ra = self.regs(a)?;
        let (a0, a1) = (ra[0], ra[1]);
        let x = Size::X;
        let out = match op {
            Opcode::Neg => {
                let lo = self.rr(|d, p| A64Inst::negs(x, d, p), a0);
                let hi = self.rr(
                    |d, p| A64Inst::AddSubCarry {
                        op: CarryOp::Sbc,
                        size: x,
                        rd: d,
                        rn: Gpr::ZR,
                        rm: p,
                    },
                    a1,
                );
                vec![lo, hi]
            }
            Opcode::Not => {
                let lo = self.rr(|d, p| A64Inst::mvn(x, d, p), a0);
                let hi = self.rr(|d, p| A64Inst::mvn(x, d, p), a1);
                vec![lo, hi]
            }
            Opcode::Clz | Opcode::Ctz => {
                // clz: hi != 0 ? clz(hi) : 64 + clz(lo); ctz: lo != 0 ? ctz(lo) : 64 + ctz(hi).
                let (first, second) = if op == Opcode::Clz { (a1, a0) } else { (a0, a1) };
                let cnt = |l: &mut Self, r: VReg| {
                    if op == Opcode::Clz {
                        l.rr(|d, p| dp1(DataProc1Op::Clz, x, d, p), r)
                    } else {
                        let b = l.rr(|d, p| dp1(DataProc1Op::Rbit, x, d, p), r);
                        l.rr(|d, p| dp1(DataProc1Op::Clz, x, d, p), b)
                    }
                };
                let c1 = cnt(self, first);
                let c2 = cnt(self, second);
                let c2b = self.rr(|d, p| A64Inst::add_imm(AddSubOp::Add, x, d, p, 64), c2);
                self.real(|o| A64Inst::cmp_imm(x, o.ug(first), 0));
                let r = self.rrr(|d, p, q| A64Inst::csel(crate::enc::CondSelOp::Csel, x, d, p, q, Cond::Ne), c1, c2b);
                let z = self.iconst(0);
                vec![r, z]
            }
            Opcode::Popcnt => {
                let p = self.popcnt(&[a0, a1]);
                let z = self.iconst(0);
                vec![p, z]
            }
            Opcode::Bswap => {
                let lo = self.rr(|d, p| dp1(DataProc1Op::Rev, x, d, p), a1);
                let hi = self.rr(|d, p| dp1(DataProc1Op::Rev, x, d, p), a0);
                vec![lo, hi]
            }
            Opcode::BitRev => {
                let lo = self.rr(|d, p| dp1(DataProc1Op::Rbit, x, d, p), a1);
                let hi = self.rr(|d, p| dp1(DataProc1Op::Rbit, x, d, p), a0);
                vec![lo, hi]
            }
            _ => return Err(CodegenError::unsupported(&format!("i128 {}", op.as_str()))),
        };
        self.set(res, out);
        Ok(())
    }

    fn overflow128(&mut self, op: Opcode, signed: bool, a: ValueId, b: ValueId, res: ValueId) -> Result<(), CodegenError> {
        let ra = self.regs(a)?;
        let rb = self.regs(b)?;
        let (a0, a1, b0, b1) = (ra[0], ra[1], rb[0], rb[1]);
        let x = Size::X;
        let out = match op {
            Opcode::AddOverflow | Opcode::SubOverflow => {
                let add = op == Opcode::AddOverflow;
                let a_hi_zero = self.i128_hi_is_zero(a);
                let b_hi_zero = self.i128_hi_is_zero(b);
                let o1 = if add { AddSubOp::Adds } else { AddSubOp::Subs };
                let o2 = if add { CarryOp::Adcs } else { CarryOp::Sbcs };
                let lo = self.rrr(|d, p, q| A64Inst::add_reg(o1, x, d, p, q), a0, b0);
                let hi = {
                    let d = self.new_g();
                    self.real(|o| {
                        let rd = o.dg(d);
                        let rn = if a_hi_zero { Gpr::ZR } else { o.ug(a1) };
                        let rm = if b_hi_zero { Gpr::ZR } else { o.ug(b1) };
                        A64Inst::AddSubCarry {
                            op: o2,
                            size: x,
                            rd,
                            rn,
                            rm,
                        }
                    });
                    d
                };
                let cond = match (add, signed) {
                    (_, true) => Cond::Vs,
                    (true, false) => Cond::Hs,
                    (false, false) => Cond::Lo,
                };
                let c = self.cset(cond);
                vec![lo, hi, c]
            }
            _ if signed => {
                // __muloti4(a, b, &overflow) -> a * b
                let obj = self.new_frame_obj(4, 4);
                let p = self.frame_addr(obj, 0);
                let sym = self.mi.helper(HelperId::Muloti4);
                let args = vec![(a0, px(0)), (a1, px(1)), (b0, px(2)), (b1, px(3)), (p, px(4))];
                let r = self.call_helper(sym, args, &[px(0), px(1)]);
                let f = self.new_g();
                self.load_frame(f, obj, crate::enc::LdStOp::LdrW);
                self.real(|o| A64Inst::cmp_imm(Size::W, o.ug(f), 0));
                let c = self.cset(Cond::Ne);
                vec![r[0], r[1], c]
            }
            _ => {
                // Unsigned 128x128: overflow iff (a1 && b1) || hi(a1*b0) || hi(a0*b1)
                // || carry(umulh(a0,b0) + lo(a1*b0) + lo(a0*b1)).
                let lo = self.rrr(|d, p, q| A64Inst::mul(x, d, p, q), a0, b0);
                let h00 = self.rrr(|d, p, q| A64Inst::mulh(false, d, p, q), a0, b0);
                let c1 = self.rrr(|d, p, q| A64Inst::mul(x, d, p, q), a1, b0);
                let c1h = self.rrr(|d, p, q| A64Inst::mulh(false, d, p, q), a1, b0);
                let c2 = self.rrr(|d, p, q| A64Inst::mul(x, d, p, q), a0, b1);
                let c2h = self.rrr(|d, p, q| A64Inst::mulh(false, d, p, q), a0, b1);
                self.real(|o| A64Inst::cmp_imm(x, o.ug(a1), 0));
                let k1 = self.cset(Cond::Ne);
                self.real(|o| A64Inst::cmp_imm(x, o.ug(b1), 0));
                let k2 = self.cset(Cond::Ne);
                let both = self.rrr(|d, p, q| A64Inst::logic(LogicOp::And, Size::W, d, p, q), k1, k2);
                let hh = self.rrr(|d, p, q| A64Inst::logic(LogicOp::Orr, x, d, p, q), c1h, c2h);
                self.real(|o| A64Inst::cmp_imm(x, o.ug(hh), 0));
                let k3 = self.cset(Cond::Ne);
                let s1 = self.rrr(|d, p, q| A64Inst::add_reg(AddSubOp::Adds, x, d, p, q), h00, c1);
                let k4 = self.cset(Cond::Hs);
                let hi = self.rrr(|d, p, q| A64Inst::add_reg(AddSubOp::Adds, x, d, p, q), s1, c2);
                let k5 = self.cset(Cond::Hs);
                let o1 = self.rrr(|d, p, q| A64Inst::logic(LogicOp::Orr, Size::W, d, p, q), both, k3);
                let o2 = self.rrr(|d, p, q| A64Inst::logic(LogicOp::Orr, Size::W, d, p, q), k4, k5);
                let ov = self.rrr(|d, p, q| A64Inst::logic(LogicOp::Orr, Size::W, d, p, q), o1, o2);
                vec![lo, hi, ov]
            }
        };
        self.set(res, out);
        Ok(())
    }
    // --------------------------------------------------- bottom-up DAG folding

    fn is_single_use_in_block(&self, v: ValueId, bb: BlockId) -> bool {
        self.uses.get(v.index()).copied().unwrap_or(0) == 1 && self.in_block(v, bb)
    }

    /// Matches `(x >> lsb) & ((1 << width) - 1)` -> `ubfx`,
    /// `(x << s1) >>s s2` -> `sbfx`,
    /// `(dst & ~mask) | ((src << lsb) & mask)` -> `bfi`,
    /// `(hi << (W - k)) | (lo >> k)` -> `extr`.
    pub(crate) fn match_bitfield_op(&self, bb: BlockId, inst: &Inst) -> Option<BitfieldMatch> {
        let res = inst.result;
        if !res.is_valid() {
            return None;
        }
        let bits = int_bits(self.ty(res))?;
        if !matches!(bits, 8 | 16 | 32 | 64) {
            return None;
        }
        let size = sz(bits);
        let full_mask = mask64(bits);
        let ops = self.f.inst_raw_operands(inst);
        if ops.len() != 2 {
            return None;
        }
        let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));

        match inst.op {
            Opcode::And => {
                // (x >> lsb) & ((1 << width) - 1) -> ubfx (exact for 8/16/32/64-bit
                // canonical zero-extended values whenever `lsb + width <= bits`).
                for (lhs, rhs) in [(a, b), (b, a)] {
                    let Some(m) = self.ir_const_int(rhs) else {
                        continue;
                    };
                    let m = (m as u64) & full_mask;
                    if m == 0 || m == full_mask || (m & (m + 1)) != 0 {
                        continue;
                    }
                    let width = m.count_ones() as u8;
                    if !self.is_single_use_in_block(lhs, bb) {
                        continue;
                    }
                    let Some(ldef) = self.def_inst(lhs) else {
                        continue;
                    };
                    if ldef.op != Opcode::LShr {
                        continue;
                    }
                    let lops = self.f.inst_raw_operands(ldef);
                    let Some(lsb_raw) = self.ir_const_int(ValueId::new(lops[1])) else {
                        continue;
                    };
                    let Ok(lsb) = u8::try_from(lsb_raw) else {
                        continue;
                    };
                    if lsb > 0 && u16::from(lsb) + u16::from(width) <= u16::from(bits) {
                        return Some(BitfieldMatch::Ubfx {
                            size,
                            src: ValueId::new(lops[0]),
                            lsb,
                            width,
                            fused: [Some(lhs)],
                        });
                    }
                }
                None
            }
            Opcode::LShr | Opcode::AShr if bits == 32 || bits == 64 => {
                // (x << s1) >>u/s s2 -> ubfx / sbfx
                let s2 = self.ir_const_int(b)? as u64;
                if s2 == 0 || s2 >= u64::from(bits) || !self.is_single_use_in_block(a, bb) {
                    return None;
                }
                let adef = self.def_inst(a)?;
                if adef.op != Opcode::Shl {
                    return None;
                }
                let aops = self.f.inst_raw_operands(adef);
                let s1 = self.ir_const_int(ValueId::new(aops[1]))? as u64;
                if s1 == 0 || s1 > s2 {
                    return None;
                }
                let lsb = (s2 - s1) as u8;
                let width = (u64::from(bits) - s2) as u8;
                let src = ValueId::new(aops[0]);
                if inst.op == Opcode::AShr {
                    Some(BitfieldMatch::Sbfx {
                        size,
                        src,
                        lsb,
                        width,
                        fused: [Some(a)],
                    })
                } else {
                    Some(BitfieldMatch::Ubfx {
                        size,
                        src,
                        lsb,
                        width,
                        fused: [Some(a)],
                    })
                }
            }
            Opcode::Or | Opcode::Add if bits == 32 || bits == 64 => {
                // 1. `(hi << (W - k)) | (lo >> k)` or `(hi << (W - k)) + (lo >> k)` -> `extr`
                for (lhs, rhs) in [(a, b), (b, a)] {
                    if !self.is_single_use_in_block(lhs, bb)
                        || !self.is_single_use_in_block(rhs, bb)
                    {
                        continue;
                    }
                    let (Some(ldef), Some(rdef)) = (self.def_inst(lhs), self.def_inst(rhs)) else {
                        continue;
                    };
                    if ldef.op == Opcode::Shl && rdef.op == Opcode::LShr {
                        let lops = self.f.inst_raw_operands(ldef);
                        let rops = self.f.inst_raw_operands(rdef);
                        if let (Some(shl_c), Some(lsr_c)) = (
                            self.ir_const_int(ValueId::new(lops[1])),
                            self.ir_const_int(ValueId::new(rops[1])),
                        ) {
                            let k = lsr_c as u64;
                            let s = shl_c as u64;
                            let hi = ValueId::new(lops[0]);
                            let lo = ValueId::new(rops[0]);
                            if k > 0
                                && k < u64::from(bits)
                                && s.checked_add(k) == Some(u64::from(bits))
                                && !self.is_fused(hi)
                                && !self.is_fused(lo)
                            {
                                return Some(BitfieldMatch::Extr {
                                    size,
                                    hi,
                                    lo,
                                    lsb: k as u8,
                                    fused: [Some(lhs), Some(rhs)],
                                });
                            }
                        }
                    }
                }
                if inst.op == Opcode::Add {
                    return None;
                }
                // 2. `(dst & ~mask) | ((src << lsb) & mask)` -> `bfi`
                for (lhs, rhs) in [(a, b), (b, a)] {
                    if !self.is_single_use_in_block(lhs, bb)
                        || !self.is_single_use_in_block(rhs, bb)
                    {
                        continue;
                    }
                    let (Some(ldef), Some(rdef)) = (self.def_inst(lhs), self.def_inst(rhs)) else {
                        continue;
                    };
                    if ldef.op != Opcode::And {
                        continue;
                    }
                    let lops = self.f.inst_raw_operands(ldef);
                    let (la, lb) = (ValueId::new(lops[0]), ValueId::new(lops[1]));
                    let (dst, inv_mask) = if let Some(c) = self.ir_const_int(lb) {
                        (la, (c as u64) & full_mask)
                    } else if let Some(c) = self.ir_const_int(la) {
                        (lb, (c as u64) & full_mask)
                    } else {
                        continue;
                    };
                    let mask = (!inv_mask) & full_mask;
                    if mask == 0 || mask == full_mask {
                        continue;
                    }
                    let lsb = mask.trailing_zeros() as u8;
                    let shifted = mask >> lsb;
                    if (shifted & (shifted + 1)) != 0 {
                        continue;
                    }
                    let width = shifted.count_ones() as u8;
                    let low_mask = shifted;

                    // Form A: `And(Shl(src, lsb), mask)` (or `And(src, mask)` when `lsb == 0`)
                    if rdef.op == Opcode::And {
                        let rops = self.f.inst_raw_operands(rdef);
                        let (ra, rb) = (ValueId::new(rops[0]), ValueId::new(rops[1]));
                        let (inner, rm) = if let Some(c) = self.ir_const_int(rb) {
                            (ra, (c as u64) & full_mask)
                        } else if let Some(c) = self.ir_const_int(ra) {
                            (rb, (c as u64) & full_mask)
                        } else {
                            continue;
                        };
                        if rm != mask {
                            continue;
                        }
                        if lsb == 0 {
                            if self.is_single_use_in_block(inner, bb)
                                && let Some(sdef) = self.def_inst(inner)
                                && sdef.op == Opcode::LShr
                            {
                                let sops = self.f.inst_raw_operands(sdef);
                                if let Some(sh_raw) = self.ir_const_int(ValueId::new(sops[1]))
                                    && let Ok(sh_lsb) = u8::try_from(sh_raw)
                                    && sh_lsb > 0
                                    && u16::from(sh_lsb) + u16::from(width) <= u16::from(bits)
                                {
                                    return Some(BitfieldMatch::Bfxil {
                                        size,
                                        dst,
                                        src: ValueId::new(sops[0]),
                                        lsb: sh_lsb,
                                        width,
                                        fused: [Some(lhs), Some(rhs), Some(inner)],
                                    });
                                }
                            }
                            return Some(BitfieldMatch::Bfi {
                                size,
                                dst,
                                src: inner,
                                lsb,
                                width,
                                fused: [Some(lhs), Some(rhs), None],
                            });
                        }
                        if self.is_single_use_in_block(inner, bb)
                            && let Some(sdef) = self.def_inst(inner)
                            && sdef.op == Opcode::Shl
                        {
                            let sops = self.f.inst_raw_operands(sdef);
                            if self.ir_const_int(ValueId::new(sops[1])) == Some(u128::from(lsb)) {
                                return Some(BitfieldMatch::Bfi {
                                    size,
                                    dst,
                                    src: ValueId::new(sops[0]),
                                    lsb,
                                    width,
                                    fused: [Some(lhs), Some(rhs), Some(inner)],
                                });
                            }
                        }
                    }

                    // Form A2: top-aligned `(dst & ~low_mask) | (src >> sh_lsb)` -> `bfxil`
                    if lsb == 0 && rdef.op == Opcode::LShr {
                        let rops = self.f.inst_raw_operands(rdef);
                        if let Some(sh_raw) = self.ir_const_int(ValueId::new(rops[1]))
                            && let Ok(sh_lsb) = u8::try_from(sh_raw)
                            && sh_lsb > 0
                            && u16::from(sh_lsb) + u16::from(width) == u16::from(bits)
                        {
                            return Some(BitfieldMatch::Bfxil {
                                size,
                                dst,
                                src: ValueId::new(rops[0]),
                                lsb: sh_lsb,
                                width,
                                fused: [Some(lhs), Some(rhs), None],
                            });
                        }
                    }

                    // Form B: `Shl(And(src, low_mask), lsb)` or top-aligned `Shl(src, lsb)`
                    if rdef.op == Opcode::Shl && lsb > 0 {
                        let rops = self.f.inst_raw_operands(rdef);
                        if self.ir_const_int(ValueId::new(rops[1])) != Some(u128::from(lsb)) {
                            continue;
                        }
                        let inner = ValueId::new(rops[0]);
                        if self.is_single_use_in_block(inner, bb)
                            && let Some(idef) = self.def_inst(inner)
                            && idef.op == Opcode::And
                        {
                            let iops = self.f.inst_raw_operands(idef);
                            let (ia, ib) = (ValueId::new(iops[0]), ValueId::new(iops[1]));
                            let (src, im) = if let Some(c) = self.ir_const_int(ib) {
                                (ia, (c as u64) & full_mask)
                            } else if let Some(c) = self.ir_const_int(ia) {
                                (ib, (c as u64) & full_mask)
                            } else {
                                continue;
                            };
                            if im == low_mask {
                                return Some(BitfieldMatch::Bfi {
                                    size,
                                    dst,
                                    src,
                                    lsb,
                                    width,
                                    fused: [Some(lhs), Some(rhs), Some(inner)],
                                });
                            }
                        }
                        if u16::from(lsb) + u16::from(width) == u16::from(bits) {
                            return Some(BitfieldMatch::Bfi {
                                size,
                                dst,
                                src: inner,
                                lsb,
                                width,
                                fused: [Some(lhs), Some(rhs), None],
                            });
                        }
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn emit_bitfield(&mut self, bf: BitfieldMatch) -> Result<VReg, CodegenError> {
        match bf {
            BitfieldMatch::Ubfx {
                size,
                src,
                lsb,
                width,
                ..
            } => {
                let rs = self.reg(src)?;
                Ok(self.rr(|d, n| A64Inst::ubfx(size, d, n, lsb, width), rs))
            }
            BitfieldMatch::Sbfx {
                size,
                src,
                lsb,
                width,
                ..
            } => {
                let rs = self.reg(src)?;
                Ok(self.rr(|d, n| A64Inst::sbfx(size, d, n, lsb, width), rs))
            }
            BitfieldMatch::Bfi {
                size,
                dst,
                src,
                lsb,
                width,
                ..
            } => {
                let rdst = self.reg(dst)?;
                let rsrc = self.reg(src)?;
                let out = self.new_g();
                let mut o = OpList::default();
                let kdst = o.raw(Operand::Use(rdst, Constraint::AnyReg));
                let kout = o.raw(Operand::Def(out, Constraint::Tied(usize::from(kdst))));
                let rn = o.ug(rsrc);
                self.emit(
                    MKind::Real(A64Inst::bfi(size, Gpr::new(kout), rn, lsb, width)),
                    o,
                );
                Ok(out)
            }
            BitfieldMatch::Bfxil {
                size,
                dst,
                src,
                lsb,
                width,
                ..
            } => {
                let rdst = self.reg(dst)?;
                let rsrc = self.reg(src)?;
                let out = self.new_g();
                let mut o = OpList::default();
                let kdst = o.raw(Operand::Use(rdst, Constraint::AnyReg));
                let kout = o.raw(Operand::Def(out, Constraint::Tied(usize::from(kdst))));
                let rn = o.ug(rsrc);
                self.emit(
                    MKind::Real(A64Inst::bfxil(size, Gpr::new(kout), rn, lsb, width)),
                    o,
                );
                Ok(out)
            }
            BitfieldMatch::Extr {
                size,
                hi,
                lo,
                lsb,
                ..
            } => {
                let rhi = self.reg(hi)?;
                let rlo = self.reg(lo)?;
                Ok(self.rrr(
                    |d, n, m| A64Inst::Extr {
                        size,
                        rd: d,
                        rn: n,
                        rm: m,
                        lsb,
                    },
                    rhi,
                    rlo,
                ))
            }
        }
    }

    /// Matches a tree of `Opcode::Or` (`TypeId::I1`) whose leaves are `3..=16` single-use
    /// same-block `ICmp::Eq(x, ConstInt(k))` (or commuted) on the same scalar value `x`
    /// (`bits <= 64`), with at least 3 distinct keys and `max_k - min_k <= 63`, or
    /// `SwitchBitTestPass`'s `select`-guarded bitmask DAG rooted at `Opcode::And`.
    pub(crate) fn match_or_bitmask_inst(&self, bb: BlockId, inst: &Inst) -> Option<OrBitmaskMatch> {
        if inst.op == Opcode::And {
            return self.match_select_bitmask_inst(bb, inst);
        }
        if inst.op != Opcode::Or || !inst.result.is_valid() || self.ty(inst.result) != TypeId::I1 {
            return None;
        }
        let root_ops = self.f.inst_raw_operands(inst);
        if root_ops.len() != 2 {
            return None;
        }

        const MAX_LEAVES: usize = 16;
        let mut stack = vec![ValueId::new(root_ops[1]), ValueId::new(root_ops[0])];
        let mut fused: Vec<ValueId> = Vec::new();
        let mut keys: Vec<u64> = Vec::new();
        let mut target_x: Option<(ValueId, u8)> = None;

        while let Some(v) = stack.pop() {
            if !self.is_single_use_in_block(v, bb) || fused.contains(&v) {
                return None;
            }
            let def = self.def_inst(v)?;
            if def.op == Opcode::Or && self.ty(v) == TypeId::I1 {
                let ops = self.f.inst_raw_operands(def);
                if ops.len() != 2 {
                    return None;
                }
                fused.push(v);
                stack.push(ValueId::new(ops[1]));
                stack.push(ValueId::new(ops[0]));
            } else if def.op == Opcode::ICmp {
                if ICmpPred::from_u16(def.aux)? != ICmpPred::Eq {
                    return None;
                }
                let ops = self.f.inst_raw_operands(def);
                if ops.len() != 2 {
                    return None;
                }
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                let (x, raw_k) = match (self.ir_const_int(a), self.ir_const_int(b)) {
                    (None, Some(k)) => (a, k),
                    (Some(k), None) => (b, k),
                    _ => return None,
                };
                if self.ty(x).is_vec() {
                    return None;
                }
                let bits = int_bits(self.ty(x))?;
                if bits > 64 {
                    return None;
                }
                match target_x {
                    Some((tx, tb)) if tx == x && tb == bits => {}
                    None => target_x = Some((x, bits)),
                    _ => return None,
                }
                fused.push(v);
                keys.push((raw_k as u64) & mask64(bits));
                if keys.len() > MAX_LEAVES {
                    return None;
                }
            } else {
                return None;
            }
        }

        let (x, bits) = target_x?;
        keys.sort_unstable();
        keys.dedup();
        if keys.len() < 3 {
            return None;
        }
        let min_k = keys[0];
        let max_k = *keys.last()?;
        let span = max_k - min_k;
        if span > 63 {
            return None;
        }
        let mut mask = 0u64;
        for &k in &keys {
            mask |= 1u64 << (k - min_k);
        }
        Some(OrBitmaskMatch {
            x,
            bits,
            min_k,
            span,
            mask,
            mask_reg: None,
            exclusive_span: false,
            fused,
        })
    }

    /// Matches `SwitchBitTestPass`'s poison-free `select`-guarded bitmask DAG:
    /// ```text
    /// in_rng  = ult(x, span)            // (or commuted ugt(span, x)), uses == 2 in bb
    /// safe_sh = select(in_rng, x, 0)    // single-use in bb (allows transparent ZExt(x))
    /// shr     = lshr(bitmask, safe_sh)  // single-use in bb (const or reg bitmask)
    /// bit     = and(shr, 1)             // single-use in bb
    /// bit_set = ne(bit, 0)              // single-use in bb
    /// cond    = and(in_rng, bit_set)
    /// ```
    fn match_select_bitmask_inst(&self, bb: BlockId, inst: &Inst) -> Option<OrBitmaskMatch> {
        if inst.op != Opcode::And || !inst.result.is_valid() || self.ty(inst.result) != TypeId::I1 {
            return None;
        }
        let root_ops = self.f.inst_raw_operands(inst);
        if root_ops.len() != 2 {
            return None;
        }
        let try_match = |in_rng: ValueId, bit_set: ValueId| -> Option<OrBitmaskMatch> {
            if self.uses.get(in_rng.index()).copied().unwrap_or(0) != 2
                || !self.in_block(in_rng, bb)
                || !self.is_single_use_in_block(bit_set, bb)
                || in_rng == bit_set
            {
                return None;
            }
            // bit_set = ne(bit, 0)
            let bs_def = self.def_inst(bit_set)?;
            if bs_def.op != Opcode::ICmp || ICmpPred::from_u16(bs_def.aux)? != ICmpPred::Ne {
                return None;
            }
            let bs_ops = self.f.inst_raw_operands(bs_def);
            if bs_ops.len() != 2 {
                return None;
            }
            let (ba, bb_v) = (ValueId::new(bs_ops[0]), ValueId::new(bs_ops[1]));
            let bit = if self.ir_const_int(bb_v) == Some(0) {
                ba
            } else if self.ir_const_int(ba) == Some(0) {
                bb_v
            } else {
                return None;
            };
            if !self.is_single_use_in_block(bit, bb) {
                return None;
            }
            // bit = and(shr, 1)
            let bit_def = self.def_inst(bit)?;
            if bit_def.op != Opcode::And {
                return None;
            }
            let bit_ops = self.f.inst_raw_operands(bit_def);
            if bit_ops.len() != 2 {
                return None;
            }
            let (oa, ob) = (ValueId::new(bit_ops[0]), ValueId::new(bit_ops[1]));
            let shr = if self.ir_const_int(ob) == Some(1) {
                oa
            } else if self.ir_const_int(oa) == Some(1) {
                ob
            } else {
                return None;
            };
            if !self.is_single_use_in_block(shr, bb) {
                return None;
            }
            // shr = lshr(bitmask, safe_sh)
            let shr_def = self.def_inst(shr)?;
            if shr_def.op != Opcode::LShr {
                return None;
            }
            let shr_ops = self.f.inst_raw_operands(shr_def);
            if shr_ops.len() != 2 {
                return None;
            }
            let (mask_v, safe_sh) = (ValueId::new(shr_ops[0]), ValueId::new(shr_ops[1]));
            if !self.is_single_use_in_block(safe_sh, bb) || self.ty(mask_v).is_vec() {
                return None;
            }
            let mask_bits = int_bits(self.ty(mask_v))?;
            if mask_bits > 64 {
                return None;
            }
            // safe_sh = select(in_rng, x_sel, 0)
            let sel_def = self.def_inst(safe_sh)?;
            if sel_def.op != Opcode::Select {
                return None;
            }
            let sel_ops = self.f.inst_raw_operands(sel_def);
            if sel_ops.len() != 3
                || ValueId::new(sel_ops[0]) != in_rng
                || self.ir_const_int(ValueId::new(sel_ops[2])) != Some(0)
            {
                return None;
            }
            let x_sel = ValueId::new(sel_ops[1]);
            // in_rng = ult(x, span) (or commuted ugt(span, x))
            let rng_def = self.def_inst(in_rng)?;
            if rng_def.op != Opcode::ICmp {
                return None;
            }
            let rng_pred = ICmpPred::from_u16(rng_def.aux)?;
            let rng_ops = self.f.inst_raw_operands(rng_def);
            if rng_ops.len() != 2 {
                return None;
            }
            let (ra, rb) = (ValueId::new(rng_ops[0]), ValueId::new(rng_ops[1]));
            let (x, span_raw) = match rng_pred {
                ICmpPred::Ult => (ra, self.ir_const_int(rb)?),
                ICmpPred::Ugt => (rb, self.ir_const_int(ra)?),
                _ => return None,
            };
            if self.ty(x).is_vec() || self.is_fused(x) {
                return None;
            }
            let bits = int_bits(self.ty(x))?;
            if bits > 64 || span_raw == 0 || span_raw > u128::from(mask_bits.min(64)) {
                return None;
            }
            let mut fused = vec![in_rng, safe_sh, shr, bit, bit_set];
            if x_sel != x {
                if !self.is_single_use_in_block(x_sel, bb) {
                    return None;
                }
                let xsel_def = self.def_inst(x_sel)?;
                if xsel_def.op != Opcode::ZExt {
                    return None;
                }
                let zops = self.f.inst_raw_operands(xsel_def);
                if zops.len() != 1 || ValueId::new(zops[0]) != x {
                    return None;
                }
                fused.push(x_sel);
            }
            let (mask, mask_reg) = match self.ir_const_int(mask_v) {
                Some(c) => ((c as u64) & mask64(mask_bits), None),
                None => {
                    if self.is_fused(mask_v) {
                        return None;
                    }
                    (0, Some(mask_v))
                }
            };
            Some(OrBitmaskMatch {
                x,
                bits,
                min_k: 0,
                span: span_raw as u64,
                mask,
                mask_reg,
                exclusive_span: true,
                fused,
            })
        };
        let (a, b) = (ValueId::new(root_ops[0]), ValueId::new(root_ops[1]));
        try_match(a, b).or_else(|| try_match(b, a))
    }

    /// Returns `(min_k, span, mask)` for a non-contiguous constant [`OrBitmaskMatch`],
    /// shifting `mask << min_k` so `min_k == 0` whenever the shifted span stays within
    /// `0..=63` without overflowing `u64` (eliminating `sub diff, x, #min_k`).
    pub(crate) fn normalize_or_bitmask(bm: &OrBitmaskMatch) -> (u64, u64, u64) {
        if bm.mask_reg.is_none()
            && bm.min_k > 0
            && bm.min_k < 64
            && bm.span < 64
            && let Some(shifted_span) = bm.min_k.checked_add(bm.span)
            && shifted_span <= 63
            && (bm.mask >> (64 - bm.min_k)) == 0
        {
            (0, shifted_span, bm.mask << bm.min_k)
        } else {
            (bm.min_k, bm.span, bm.mask)
        }
    }

    /// Emits branchless range-checked 64-bit bitmask flags for [`OrBitmaskMatch`].
    ///
    /// - Contiguous constant range (`mask == full_span_mask`):
    ///   `diff = x - min_k; cmp diff, #span` -> `Cond::Lo` (`exclusive_span`) / `Cond::Ls`.
    /// - Sparse constant or register bitmask (shifted to `min_k = 0` when `min_k + span <= 63`):
    ///   `diff = x - eff_min_k; bit = lsrv(eff_mask, diff); tmp = bit & 1;`
    ///   `cmp diff, #eff_span; ccmp tmp, #0, #0b0100 (Z=1), lo/ls` -> `Cond::Ne`.
    ///   When `diff` is out of range, `ccmp` forces `Z=1` so `Cond::Ne` is false
    ///   even if `lsrv` wrapped `diff mod 64` onto a set bit.
    pub(crate) fn emit_or_bitmask_flags(&mut self, bm: &OrBitmaskMatch) -> Result<Cond, CodegenError> {
        let rx = self.reg(bm.x)?;
        let size = sz(bm.bits);
        let cmp_cond = if bm.exclusive_span { Cond::Lo } else { Cond::Ls };
        let is_full_span = bm.mask_reg.is_none() && {
            let full_span_mask = if bm.exclusive_span {
                u64::MAX >> (64 - bm.span)
            } else {
                u64::MAX >> (63 - bm.span)
            };
            bm.mask == full_span_mask
        };
        let (eff_min_k, eff_span, eff_mask) = if is_full_span {
            (bm.min_k, bm.span, bm.mask)
        } else {
            Self::normalize_or_bitmask(bm)
        };
        let diff = if eff_min_k == 0 {
            rx
        } else {
            let d = self.new_g();
            if let Some((imm12, lsl12)) = addsub_imm(eff_min_k) {
                self.real(|o| A64Inst::AddSubImm {
                    op: AddSubOp::Sub,
                    size,
                    rd: o.dg(d),
                    rn: o.ug(rx),
                    imm12,
                    lsl12,
                });
            } else {
                let k = self.iconst(eff_min_k);
                self.real(|o| A64Inst::add_reg(AddSubOp::Sub, size, o.dg(d), o.ug(rx), o.ug(k)));
            }
            d
        };

        if is_full_span {
            self.real(|o| A64Inst::cmp_imm(size, o.ug(diff), eff_span as u16));
            return Ok(cmp_cond);
        }

        // Materialize bit extraction BEFORE setting NZCV so nothing intervenes between `cmp` and `ccmp`.
        let rmask = match bm.mask_reg {
            Some(mv) => self.reg(mv)?,
            None => self.iconst(eff_mask),
        };
        let bit = self.rrr(
            |d, n, m| A64Inst::shift_reg(Shift::Lsr, Size::X, d, n, m),
            rmask,
            diff,
        );
        let tmp = self.rr(
            |d, n| A64Inst::logic_imm(LogicImmOp::And, Size::W, d, n, 1).expect("1 is a bitmask"),
            bit,
        );
        self.real(|o| A64Inst::cmp_imm(size, o.ug(diff), eff_span as u16));
        self.real(|o| A64Inst::CondCompare {
            op: CondCmpOp::Ccmp,
            size: Size::W,
            rn: o.ug(tmp),
            rhs: CcmpRhs::Imm(0),
            nzcv: 0b0100, // Z=1 => Cond::Ne is false whenever diff is out of range
            cond: cmp_cond,
        });
        Ok(Cond::Ne)
    }

    /// Matches `And(ICmp(a1, b1), ICmp(a2, b2))` or `Or(ICmp(a1, b1), ICmp(a2, b2))`
    /// on scalar `i1` where both comparisons are single-use, same-block, and `<= 64`-bit.
    pub(crate) fn match_ccmp_inst(&self, bb: BlockId, inst: &Inst) -> Option<CcmpMatch> {
        if !matches!(inst.op, Opcode::And | Opcode::Or) {
            return None;
        }
        if !inst.result.is_valid() || self.ty(inst.result) != TypeId::I1 {
            return None;
        }
        let ops = self.f.inst_raw_operands(inst);
        if ops.len() != 2 {
            return None;
        }
        let (c1, c2) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        if c1 == c2 || !self.is_single_use_in_block(c1, bb) || !self.is_single_use_in_block(c2, bb)
        {
            return None;
        }
        let (d1, d2) = (self.def_inst(c1)?, self.def_inst(c2)?);
        if d1.op != Opcode::ICmp || d2.op != Opcode::ICmp {
            return None;
        }
        if self.match_shrn_icmp_zero(bb, d1).is_some()
            || self.match_shrn_icmp_zero(bb, d2).is_some()
        {
            return None;
        }
        let o1 = self.f.inst_raw_operands(d1);
        let o2 = self.f.inst_raw_operands(d2);
        let (a1, b1) = (ValueId::new(o1[0]), ValueId::new(o1[1]));
        let (a2, b2) = (ValueId::new(o2[0]), ValueId::new(o2[1]));
        if self.is_shrn_movemask_val(a1)
            || self.is_shrn_movemask_val(b1)
            || self.is_shrn_movemask_val(a2)
            || self.is_shrn_movemask_val(b2)
        {
            return None;
        }
        let bits1 = int_bits(self.ty(a1))?;
        let bits2 = int_bits(self.ty(a2))?;
        if bits1 > 64 || bits2 > 64 {
            return None;
        }
        Some(CcmpMatch {
            is_and: inst.op == Opcode::And,
            c1,
            c2,
            p1: ICmpPred::from_u16(d1.aux)?,
            a1,
            b1,
            p2: ICmpPred::from_u16(d2.aux)?,
            a2,
            b2,
        })
    }

    /// Emits `cmp_1; ccmp_2 (#nzcv), cond` and returns the final condition `cond2`.
    pub(crate) fn emit_ccmp_flags(&mut self, cc: CcmpMatch) -> Result<Cond, CodegenError> {
        // Prepare `cmp_2` operands BEFORE emitting `cmp_1` so no materialization
        // or extension can come between `cmp_1` and `ccmp_2`.
        let bits2 = self.bits_of(cc.a2)?;
        let (p2, a2, b2) = if self.const_int(cc.a2).is_some() && self.const_int(cc.b2).is_none() {
            (swap_pred(cc.p2), cc.b2, cc.a2)
        } else {
            (cc.p2, cc.a2, cc.b2)
        };
        let signed2 = matches!(
            p2,
            ICmpPred::Slt | ICmpPred::Sle | ICmpPred::Sgt | ICmpPred::Sge
        );
        let widen2 = signed2 && bits2 < 32;
        let size2 = if widen2 { Size::X } else { sz(bits2) };
        let ra2_0 = self.reg(a2)?;
        let ra2 = if widen2 {
            self.sext_from(ra2_0, bits2)
        } else {
            ra2_0
        };
        let imm5_opt = self.const_int(b2).and_then(|c| {
            let v = if signed2 { sext_u(c, bits2) } else { c as i128 };
            let v = if size2 == Size::W && !signed2 {
                v & 0xffff_ffff
            } else {
                v
            };
            if (0..=31).contains(&v) {
                Some(v as u8)
            } else {
                None
            }
        });
        let rb2_opt = if imm5_opt.is_some() {
            None
        } else {
            let r0 = self.reg(b2)?;
            Some(if widen2 { self.sext_from(r0, bits2) } else { r0 })
        };

        // Now emit `cmp_1` immediately followed by `ccmp_2`.
        let cond1 = self.icmp_flags(cc.p1, cc.a1, cc.b1)?;
        let cond2 = pred_cond(p2);
        let (ccmp_cond, nzcv) = if cc.is_and {
            (cond1, nzcv_for(cond2, false))
        } else {
            (cond1.invert(), nzcv_for(cond2, true))
        };
        self.real(|o| {
            let rn = o.ug(ra2);
            let rhs = match (imm5_opt, rb2_opt) {
                (Some(imm5), _) => CcmpRhs::Imm(imm5),
                (None, Some(rb2)) => CcmpRhs::Reg(o.ug(rb2)),
                (None, None) => unreachable!(),
            };
            A64Inst::CondCompare {
                op: CondCmpOp::Ccmp,
                size: size2,
                rn,
                rhs,
                nzcv,
                cond: ccmp_cond,
            }
        });
        Ok(cond2)
    }
}

/// 4-bit NZCV immediate (`N=8, Z=4, C=2, V=1`) that forces `cond` to evaluate to `want_true`.
fn nzcv_for(cond: Cond, want_true: bool) -> u8 {
    let c = if want_true { cond } else { cond.invert() };
    match c {
        Cond::Eq => 0b0100, // Z=1
        Cond::Ne => 0b0000, // Z=0
        Cond::Hs => 0b0010, // C=1
        Cond::Lo => 0b0000, // C=0
        Cond::Mi => 0b1000, // N=1
        Cond::Pl => 0b0000, // N=0
        Cond::Vs => 0b0001, // V=1
        Cond::Vc => 0b0000, // V=0
        Cond::Hi => 0b0010, // C=1, Z=0
        Cond::Ls => 0b0100, // C=0 || Z=1
        Cond::Ge => 0b0000, // N==V
        Cond::Lt => 0b1000, // N!=V
        Cond::Gt => 0b0000, // Z=0, N==V
        Cond::Le => 0b0100, // Z=1 || N!=V
        Cond::Al | Cond::Nv => 0b0000,
    }
}

pub(crate) fn dp1(op: DataProc1Op, size: Size, rd: Gpr, rn: Gpr) -> A64Inst {
    A64Inst::DataProc1 { op, size, rd, rn }
}

fn swap_pred(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Slt => ICmpPred::Sgt,
        ICmpPred::Sle => ICmpPred::Sge,
        ICmpPred::Sgt => ICmpPred::Slt,
        ICmpPred::Sge => ICmpPred::Sle,
        ICmpPred::Ult => ICmpPred::Ugt,
        ICmpPred::Ule => ICmpPred::Uge,
        ICmpPred::Ugt => ICmpPred::Ult,
        ICmpPred::Uge => ICmpPred::Ule,
        other => other,
    }
}

pub(crate) fn pred_cond(p: ICmpPred) -> Cond {
    match p {
        ICmpPred::Eq => Cond::Eq,
        ICmpPred::Ne => Cond::Ne,
        ICmpPred::Slt => Cond::Lt,
        ICmpPred::Sle => Cond::Le,
        ICmpPred::Sgt => Cond::Gt,
        ICmpPred::Sge => Cond::Ge,
        ICmpPred::Ult => Cond::Lo,
        ICmpPred::Ule => Cond::Ls,
        ICmpPred::Ugt => Cond::Hi,
        ICmpPred::Uge => Cond::Hs,
    }
}

/// Hacker's Delight Fig. 10-2 (`magicu`) for 32-bit unsigned division by non-power-of-two `d >= 3`.
pub(crate) fn magic_u32(d: u32) -> (u32, u32, bool) {
    debug_assert!(d >= 3 && !d.is_power_of_two());
    let mut add = false;
    let two31 = 1u32 << 31;
    let nc = u32::MAX - (0u32.wrapping_sub(d) % d);
    let mut p: u32 = 31;
    let mut q1 = two31 / nc;
    let mut r1 = two31 - q1 * nc;
    let mut q2 = (two31 - 1) / d;
    let mut r2 = (two31 - 1) - q2 * d;
    loop {
        p += 1;
        if r1 >= nc - r1 {
            q1 = q1.wrapping_mul(2).wrapping_add(1);
            r1 = r1.wrapping_mul(2).wrapping_sub(nc);
        } else {
            q1 = q1.wrapping_mul(2);
            r1 = r1.wrapping_mul(2);
        }
        if r2 + 1 >= d - r2 {
            if q2 >= two31 - 1 {
                add = true;
            }
            q2 = q2.wrapping_mul(2).wrapping_add(1);
            r2 = r2.wrapping_mul(2).wrapping_add(1).wrapping_sub(d);
        } else {
            if q2 >= two31 {
                add = true;
            }
            q2 = q2.wrapping_mul(2);
            r2 = r2.wrapping_mul(2).wrapping_add(1);
        }
        let delta = d - 1 - r2;
        if !(p < 64 && (q1 < delta || (q1 == delta && r1 == 0))) {
            break;
        }
    }
    (q2.wrapping_add(1), p - 32, add)
}

/// Hacker's Delight Fig. 10-2 (`magicu`) for 64-bit unsigned division by non-power-of-two `d >= 3`.
pub(crate) fn magic_u64(d: u64) -> (u64, u32, bool) {
    debug_assert!(d >= 3 && !d.is_power_of_two());
    let mut add = false;
    let two63 = 1u64 << 63;
    let nc = u64::MAX - (0u64.wrapping_sub(d) % d);
    let mut p: u32 = 63;
    let mut q1 = two63 / nc;
    let mut r1 = two63 - q1 * nc;
    let mut q2 = (two63 - 1) / d;
    let mut r2 = (two63 - 1) - q2 * d;
    loop {
        p += 1;
        if r1 >= nc - r1 {
            q1 = q1.wrapping_mul(2).wrapping_add(1);
            r1 = r1.wrapping_mul(2).wrapping_sub(nc);
        } else {
            q1 = q1.wrapping_mul(2);
            r1 = r1.wrapping_mul(2);
        }
        if r2 + 1 >= d - r2 {
            if q2 >= two63 - 1 {
                add = true;
            }
            q2 = q2.wrapping_mul(2).wrapping_add(1);
            r2 = r2.wrapping_mul(2).wrapping_add(1).wrapping_sub(d);
        } else {
            if q2 >= two63 {
                add = true;
            }
            q2 = q2.wrapping_mul(2);
            r2 = r2.wrapping_mul(2).wrapping_add(1);
        }
        let delta = d - 1 - r2;
        if !(p < 128 && (q1 < delta || (q1 == delta && r1 == 0))) {
            break;
        }
    }
    (q2.wrapping_add(1), p - 64, add)
}

/// Hacker's Delight Fig. 10-1 (`magic`) for 32-bit signed division by non-power-of-two `|d| >= 3`.
pub(crate) fn magic_i32(d: i32) -> (i32, u32, i8) {
    let ad = d.unsigned_abs();
    debug_assert!(ad >= 3 && !ad.is_power_of_two());
    let two31 = 1u32 << 31;
    let t = two31 + ((d as u32) >> 31);
    let anc = t - 1 - (t % ad);
    let mut p: u32 = 31;
    let mut q1 = two31 / anc;
    let mut r1 = two31 - q1 * anc;
    let mut q2 = two31 / ad;
    let mut r2 = two31 - q2 * ad;
    loop {
        p += 1;
        q1 = q1.wrapping_mul(2);
        r1 = r1.wrapping_mul(2);
        if r1 >= anc {
            q1 = q1.wrapping_add(1);
            r1 = r1.wrapping_sub(anc);
        }
        q2 = q2.wrapping_mul(2);
        r2 = r2.wrapping_mul(2);
        if r2 >= ad {
            q2 = q2.wrapping_add(1);
            r2 = r2.wrapping_sub(ad);
        }
        let delta = ad - r2;
        if !(q1 < delta || (q1 == delta && r1 == 0)) {
            break;
        }
    }
    let mut m = q2.wrapping_add(1) as i32;
    if d < 0 {
        m = m.wrapping_neg();
    }
    let adj = if d > 0 && m < 0 {
        1
    } else if d < 0 && m > 0 {
        -1
    } else {
        0
    };
    (m, p - 32, adj)
}

/// Hacker's Delight Fig. 10-1 (`magic`) for 64-bit signed division by non-power-of-two `|d| >= 3`.
pub(crate) fn magic_i64(d: i64) -> (i64, u32, i8) {
    let ad = d.unsigned_abs();
    debug_assert!(ad >= 3 && !ad.is_power_of_two());
    let two63 = 1u64 << 63;
    let t = two63 + ((d as u64) >> 63);
    let anc = t - 1 - (t % ad);
    let mut p: u32 = 63;
    let mut q1 = two63 / anc;
    let mut r1 = two63 - q1 * anc;
    let mut q2 = two63 / ad;
    let mut r2 = two63 - q2 * ad;
    loop {
        p += 1;
        q1 = q1.wrapping_mul(2);
        r1 = r1.wrapping_mul(2);
        if r1 >= anc {
            q1 = q1.wrapping_add(1);
            r1 = r1.wrapping_sub(anc);
        }
        q2 = q2.wrapping_mul(2);
        r2 = r2.wrapping_mul(2);
        if r2 >= ad {
            q2 = q2.wrapping_add(1);
            r2 = r2.wrapping_sub(ad);
        }
        let delta = ad - r2;
        if !(q1 < delta || (q1 == delta && r1 == 0)) {
            break;
        }
    }
    let mut m = q2.wrapping_add(1) as i64;
    if d < 0 {
        m = m.wrapping_neg();
    }
    let adj = if d > 0 && m < 0 {
        1
    } else if d < 0 && m > 0 {
        -1
    } else {
        0
    };
    (m, p - 64, adj)
}

#[cfg(test)]
mod magic_div_tests {
    use super::{magic_i32, magic_i64, magic_u32, magic_u64};

    fn eval_u32(n: u32, d: u32) -> (u32, u32) {
        let (m, s, add) = magic_u32(d);
        let t = ((u64::from(n) * u64::from(m)) >> 32) as u32;
        let q = if !add {
            if s == 0 { t } else { t >> s }
        } else {
            let sum = t.wrapping_add(n.wrapping_sub(t) >> 1);
            if s <= 1 { sum } else { sum >> (s - 1) }
        };
        (q, n.wrapping_sub(q.wrapping_mul(d)))
    }

    fn eval_u64(n: u64, d: u64) -> (u64, u64) {
        let (m, s, add) = magic_u64(d);
        let t = ((u128::from(n) * u128::from(m)) >> 64) as u64;
        let q = if !add {
            if s == 0 { t } else { t >> s }
        } else {
            let sum = t.wrapping_add(n.wrapping_sub(t) >> 1);
            if s <= 1 { sum } else { sum >> (s - 1) }
        };
        (q, n.wrapping_sub(q.wrapping_mul(d)))
    }

    fn eval_i32(n: i32, d: i32) -> (i32, i32) {
        let (m, s, adj) = magic_i32(d);
        let mut t = ((i64::from(n) * i64::from(m)) >> 32) as i32;
        if adj > 0 {
            t = t.wrapping_add(n);
        } else if adj < 0 {
            t = t.wrapping_sub(n);
        }
        if s > 0 {
            t >>= s;
        }
        let q = t.wrapping_add(((t as u32) >> 31) as i32);
        (q, n.wrapping_sub(q.wrapping_mul(d)))
    }

    fn eval_i64(n: i64, d: i64) -> (i64, i64) {
        let (m, s, adj) = magic_i64(d);
        let mut t = ((i128::from(n) * i128::from(m)) >> 64) as i64;
        if adj > 0 {
            t = t.wrapping_add(n);
        } else if adj < 0 {
            t = t.wrapping_sub(n);
        }
        if s > 0 {
            t >>= s;
        }
        let q = t.wrapping_add(((t as u64) >> 63) as i64);
        (q, n.wrapping_sub(q.wrapping_mul(d)))
    }

    #[test]
    fn magic_u32_exact_edge_cases() {
        let divisors = [
            3u32, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 17, 19, 25, 100, 1000, 10000, 65535,
            1_000_000_007, u32::MAX - 1, u32::MAX,
        ];
        let dividends = [
            0u32, 1, 2, 3, 6, 7, 8, 9, 10, 11, 99, 100, 101, 9999, 10000, 10001, 0x7fff_fffe,
            0x7fff_ffff, 0x8000_0000, 0x8000_0001, u32::MAX - 2, u32::MAX - 1, u32::MAX,
        ];
        for &d in &divisors {
            for &n in &dividends {
                assert_eq!(eval_u32(n, d), (n / d, n % d), "u32 {n} / {d}");
            }
            // Test neighborhood around multiples of d
            for k in [1u32, 2, 7, 100, u32::MAX / d] {
                let base = k.saturating_mul(d);
                for delta in [-2i64, -1, 0, 1, 2] {
                    if let Ok(n) = u32::try_from(i64::from(base) + delta) {
                        assert_eq!(eval_u32(n, d), (n / d, n % d), "u32 {n} / {d}");
                    }
                }
            }
        }
    }

    #[test]
    fn magic_u64_exact_edge_cases() {
        let divisors = [
            3u64, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 17, 19, 25, 100, 1000, 10000,
            1_000_000_000, 1_000_000_007, (1u64 << 32) + 1, u64::MAX - 1, u64::MAX,
        ];
        let dividends = [
            0u64, 1, 2, 3, 6, 7, 8, 9, 10, 11, 99, 100, 101, 9999, 10000, 10001,
            (1u64 << 32) - 1, 1u64 << 32, (1u64 << 63) - 1, 1u64 << 63, (1u64 << 63) + 1,
            u64::MAX - 2, u64::MAX - 1, u64::MAX,
        ];
        for &d in &divisors {
            for &n in &dividends {
                assert_eq!(eval_u64(n, d), (n / d, n % d), "u64 {n} / {d}");
            }
        }
    }

    #[test]
    fn magic_i32_exact_edge_cases() {
        let divisors = [
            3i32, -3, 5, -5, 6, -6, 7, -7, 9, -9, 10, -10, 11, -11, 12, -12, 13, -13, 100, -100,
            10000, -10000, 1_000_000_007, -1_000_000_007, i32::MAX, i32::MIN + 1,
        ];
        let dividends = [
            i32::MIN, i32::MIN + 1, i32::MIN + 2, -10001, -10000, -9999, -101, -100, -99, -11,
            -10, -9, -8, -7, -6, -3, -2, -1, 0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 99, 100, 101, 9999,
            10000, 10001, i32::MAX - 2, i32::MAX - 1, i32::MAX,
        ];
        for &d in &divisors {
            for &n in &dividends {
                assert_eq!(eval_i32(n, d), (n / d, n % d), "i32 {n} / {d}");
            }
        }
    }

    #[test]
    fn magic_i64_exact_edge_cases() {
        let divisors = [
            3i64, -3, 5, -5, 6, -6, 7, -7, 9, -9, 10, -10, 11, -11, 12, -12, 13, -13, 100, -100,
            10000, -10000, 1_000_000_007, -1_000_000_007, i64::MAX, i64::MIN + 1,
        ];
        let dividends = [
            i64::MIN, i64::MIN + 1, i64::MIN + 2, -10001, -10000, -9999, -101, -100, -99, -11,
            -10, -9, -8, -7, -6, -3, -2, -1, 0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 99, 100, 101, 9999,
            10000, 10001, i64::MAX - 2, i64::MAX - 1, i64::MAX,
        ];
        for &d in &divisors {
            for &n in &dividends {
                assert_eq!(eval_i64(n, d), (n / d, n % d), "i64 {n} / {d}");
            }
        }
    }
}

#[cfg(test)]
mod bitfield_tests {
    use wz_ir::{FunctionBuilder, FunctionMeta, InstFlags, Module, Opcode, Signature, TypeId, ValueId, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    use crate::ModuleCtx;
    use crate::enc::{A64Inst, BitfieldOp, Size, SymRef};
    use crate::isel::{Lowered, ModuleInfo, lower_function_with_opt};
    use crate::vcode::MKind;

    fn lower_fn(
        name: &str,
        params: Vec<TypeId>,
        ret: TypeId,
        body: impl FnOnce(&mut FunctionBuilder<'_>, &[ValueId]),
    ) -> Lowered {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(params, vec![ret], CallingConv::Aapcs64);
        let fid = m.define_function(name, sig, Some(FunctionMeta::new(target.features)));
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let ps = f.params.clone();
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            body(&mut fb, &ps);
        }
        verify_module(&m).expect("test IR must verify");
        let func_syms: Vec<SymRef> = (0..m.func_index.len() as u32).map(SymRef).collect();
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: func_syms.len() as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(&m, &ctx);
        lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default).expect("lower")
    }

    fn has_bfxil(l: &Lowered, size: Size, lsb: u8, width: u8) -> bool {
        let immr = lsb;
        let imms = lsb + width - 1;
        l.vcode.insts.iter().any(|vi| {
            matches!(
                vi.kind,
                MKind::Real(A64Inst::Bitfield {
                    op: BitfieldOp::Bfm,
                    size: s,
                    immr: r,
                    imms: m,
                    ..
                }) if s == size && r == immr && m == imms
            )
        })
    }

    #[test]
    fn bfxil_matches_masked_commuted_and_top_aligned_and_rejects_overflow() {
        // Positive: `(dst & ~0xff) | ((src >> 8) & 0xff)` on i64.
        let l64 = lower_fn("bfxil_i64", vec![TypeId::I64, TypeId::I64], TypeId::I64, |fb, ps| {
            let low = fb.const_int(TypeId::I64, 0xff);
            let inv = fb.const_int(TypeId::I64, !0xffu64 as u128);
            let sh = fb.const_int(TypeId::I64, 8);
            let d = fb.binop(Opcode::And, InstFlags::NONE, ps[0], inv);
            let s = fb.binop(Opcode::LShr, InstFlags::NONE, ps[1], sh);
            let sm = fb.binop(Opcode::And, InstFlags::NONE, s, low);
            let out = fb.binop(Opcode::Or, InstFlags::NONE, d, sm);
            fb.ret(&[out]);
        });
        assert!(has_bfxil(&l64, Size::X, 8, 8), "expected bfxil xD, xN, #8, #8");

        // Positive: commuted `((src >> 8) & 0xff) | (dst & ~0xff)` on i32.
        let l32 = lower_fn("bfxil_i32_comm", vec![TypeId::I32, TypeId::I32], TypeId::I32, |fb, ps| {
            let low = fb.const_int(TypeId::I32, 0xff);
            let inv = fb.const_int(TypeId::I32, (!0xffu32) as u128);
            let sh = fb.const_int(TypeId::I32, 8);
            let d = fb.binop(Opcode::And, InstFlags::NONE, inv, ps[0]);
            let s = fb.binop(Opcode::LShr, InstFlags::NONE, ps[1], sh);
            let sm = fb.binop(Opcode::And, InstFlags::NONE, low, s);
            let out = fb.binop(Opcode::Or, InstFlags::NONE, sm, d);
            fb.ret(&[out]);
        });
        assert!(has_bfxil(&l32, Size::W, 8, 8), "expected bfxil wD, wN, #8, #8");

        // Positive: top-aligned `(dst & ~0xffff) | (src >> 48)` on i64.
        let l_top = lower_fn("bfxil_top", vec![TypeId::I64, TypeId::I64], TypeId::I64, |fb, ps| {
            let inv = fb.const_int(TypeId::I64, !0xffffu64 as u128);
            let sh = fb.const_int(TypeId::I64, 48);
            let d = fb.binop(Opcode::And, InstFlags::NONE, ps[0], inv);
            let s = fb.binop(Opcode::LShr, InstFlags::NONE, ps[1], sh);
            let out = fb.binop(Opcode::Or, InstFlags::NONE, d, s);
            fb.ret(&[out]);
        });
        assert!(has_bfxil(&l_top, Size::X, 48, 16), "expected bfxil xD, xN, #48, #16");

        // Negative: `lsb + width > bits` (`28 + 8 = 36 > 32`) must NOT emit bfxil.
        let l_oob = lower_fn("bfxil_oob", vec![TypeId::I32, TypeId::I32], TypeId::I32, |fb, ps| {
            let low = fb.const_int(TypeId::I32, 0xff);
            let inv = fb.const_int(TypeId::I32, (!0xffu32) as u128);
            let sh = fb.const_int(TypeId::I32, 28);
            let d = fb.binop(Opcode::And, InstFlags::NONE, ps[0], inv);
            let s = fb.binop(Opcode::LShr, InstFlags::NONE, ps[1], sh);
            let sm = fb.binop(Opcode::And, InstFlags::NONE, s, low);
            let out = fb.binop(Opcode::Or, InstFlags::NONE, d, sm);
            fb.ret(&[out]);
        });
        assert!(!has_bfxil(&l_oob, Size::W, 28, 8), "lsb + width > bits must not emit bfxil");
    }

    fn find_tst_imm(l: &Lowered, size: Size) -> Option<u64> {
        l.vcode.insts.iter().find_map(|vi| match vi.kind {
            MKind::Real(A64Inst::LogicalImm {
                op: crate::enc::LogicImmOp::Ands,
                size: s,
                rd: crate::enc::Gpr::ZR,
                imm,
                ..
            }) if s == size => Some(imm.value(s)),
            _ => None,
        })
    }

    fn find_cset_cond(l: &Lowered) -> Option<crate::enc::Cond> {
        l.vcode.insts.iter().find_map(|vi| match vi.kind {
            MKind::Real(A64Inst::CondSelect {
                op: crate::enc::CondSelOp::Csinc,
                size: Size::W,
                rn: crate::enc::Gpr::ZR,
                rm: crate::enc::Gpr::ZR,
                cond,
                ..
            }) => Some(cond.invert()),
            _ => None,
        })
    }

    #[test]
    fn unsigned_pow2_bound_icmp_lowers_to_single_tst_imm() {
        use wz_ir::ICmpPred;
        use crate::enc::Cond;

        let cases = [
            (ICmpPred::Ugt, 0x7ff_ffffu64, Cond::Ne),
            (ICmpPred::Ule, 0x7ff_ffffu64, Cond::Eq),
            (ICmpPred::Ult, 0x800_0000u64, Cond::Eq),
            (ICmpPred::Uge, 0x800_0000u64, Cond::Ne),
        ];

        for &(pred, bound, exp_cond) in &cases {
            let l32 = lower_fn("tst_bound_i32", vec![TypeId::I32], TypeId::I1, |fb, ps| {
                let c = fb.const_int(TypeId::I32, u128::from(bound));
                let cmp = fb.icmp(pred, ps[0], c);
                fb.ret(&[cmp]);
            });
            assert_eq!(
                find_tst_imm(&l32, Size::W),
                Some(0xf800_0000),
                "i32 {pred:?} {bound:#x} must emit ANDS wzr, wN, #0xf800_0000"
            );
            assert_eq!(find_cset_cond(&l32), Some(exp_cond), "i32 {pred:?} cond");

            let l64 = lower_fn("tst_bound_i64", vec![TypeId::I64], TypeId::I1, |fb, ps| {
                let c = fb.const_int(TypeId::I64, u128::from(bound));
                let cmp = fb.icmp(pred, ps[0], c);
                fb.ret(&[cmp]);
            });
            assert_eq!(
                find_tst_imm(&l64, Size::X),
                Some(0xffff_ffff_f800_0000),
                "i64 {pred:?} {bound:#x} must emit ANDS xzr, xN, #0xffff_ffff_f800_0000"
            );
            assert_eq!(find_cset_cond(&l64), Some(exp_cond), "i64 {pred:?} cond");

            // Semantic boundary verification on i32 and i64.
            for &x in &[
                0u32,
                1,
                0x7ff_fffe,
                0x7ff_ffff,
                0x800_0000,
                0x800_0001,
                0x7fff_ffff,
                0x8000_0000,
                u32::MAX,
            ] {
                let mask_hit = (x & 0xf800_0000) != 0;
                let got = if exp_cond == Cond::Ne { mask_hit } else { !mask_hit };
                let expected = match pred {
                    ICmpPred::Ugt => x > bound as u32,
                    ICmpPred::Ule => x <= bound as u32,
                    ICmpPred::Ult => x < bound as u32,
                    ICmpPred::Uge => x >= bound as u32,
                    _ => unreachable!(),
                };
                assert_eq!(got, expected, "i32 boundary mismatch for {pred:?} x={x:#x}");
            }
            for &x in &[
                0u64,
                0x7ff_fffe,
                0x7ff_ffff,
                0x800_0000,
                0x800_0001,
                0xffff_ffff,
                1u64 << 32,
                u64::MAX,
            ] {
                let mask_hit = (x & 0xffff_ffff_f800_0000) != 0;
                let got = if exp_cond == Cond::Ne { mask_hit } else { !mask_hit };
                let expected = match pred {
                    ICmpPred::Ugt => x > bound,
                    ICmpPred::Ule => x <= bound,
                    ICmpPred::Ult => x < bound,
                    ICmpPred::Uge => x >= bound,
                    _ => unreachable!(),
                };
                assert_eq!(got, expected, "i64 boundary mismatch for {pred:?} x={x:#x}");
            }
        }

        // Top-bit boundaries (`k == bits - 1`).
        let l32_msb = lower_fn("tst_msb_i32", vec![TypeId::I32], TypeId::I1, |fb, ps| {
            let c = fb.const_int(TypeId::I32, 0x8000_0000);
            let cmp = fb.icmp(ICmpPred::Uge, ps[0], c);
            fb.ret(&[cmp]);
        });
        assert_eq!(find_tst_imm(&l32_msb, Size::W), Some(0x8000_0000));
        assert_eq!(find_cset_cond(&l32_msb), Some(Cond::Ne));

        let l64_msb = lower_fn("tst_msb_i64", vec![TypeId::I64], TypeId::I1, |fb, ps| {
            let c = fb.const_int(TypeId::I64, 0x7fff_ffff_ffff_ffff);
            let cmp = fb.icmp(ICmpPred::Ugt, ps[0], c);
            fb.ret(&[cmp]);
        });
        assert_eq!(find_tst_imm(&l64_msb, Size::X), Some(0x8000_0000_0000_0000));
        assert_eq!(find_cset_cond(&l64_msb), Some(Cond::Ne));

        // Negative cases: k == bits (all-zero mask) and non-power-of-two bounds.
        let l32_max = lower_fn("tst_max_i32", vec![TypeId::I32], TypeId::I1, |fb, ps| {
            let c = fb.const_int(TypeId::I32, u128::from(u32::MAX));
            let cmp = fb.icmp(ICmpPred::Ugt, ps[0], c);
            fb.ret(&[cmp]);
        });
        assert_eq!(find_tst_imm(&l32_max, Size::W), None);

        let l64_max = lower_fn("tst_max_i64", vec![TypeId::I64], TypeId::I1, |fb, ps| {
            let c = fb.const_int(TypeId::I64, u128::from(u64::MAX));
            let cmp = fb.icmp(ICmpPred::Ule, ps[0], c);
            fb.ret(&[cmp]);
        });
        assert_eq!(find_tst_imm(&l64_max, Size::X), None);

        let l32_non = lower_fn("tst_non_pow2_i32", vec![TypeId::I32], TypeId::I1, |fb, ps| {
            let c = fb.const_int(TypeId::I32, 0x7ff_fffe);
            let cmp = fb.icmp(ICmpPred::Ugt, ps[0], c);
            fb.ret(&[cmp]);
        });
        assert_eq!(find_tst_imm(&l32_non, Size::W), None);

        let l32_non2 = lower_fn("tst_non_pow2b_i32", vec![TypeId::I32], TypeId::I1, |fb, ps| {
            let c = fb.const_int(TypeId::I32, 0x800_0001);
            let cmp = fb.icmp(ICmpPred::Ult, ps[0], c);
            fb.ret(&[cmp]);
        });
        assert_eq!(find_tst_imm(&l32_non2, Size::W), None);
    }

    fn count_madd(l: &Lowered) -> usize {
        l.vcode
            .insts
            .iter()
            .filter(|vi| {
                matches!(
                    vi.kind,
                    MKind::Real(A64Inst::DataProc3 {
                        op: crate::enc::DataProc3Op::Madd,
                        ra,
                        ..
                    }) if ra != crate::enc::Gpr::ZR
                )
            })
            .count()
    }

    #[test]
    fn i128_hi_is_zero_elides_madd_for_and_lshr_select_and_phi() {
        // 1. Both operands masked/shifted -> 0 `madd`s.
        let l_and_lshr = lower_fn(
            "mul128_and_lshr",
            vec![TypeId::I128, TypeId::I128],
            TypeId::I128,
            |fb, ps| {
                let mask = fb.const_int(TypeId::I128, 0xffff_ffff_ffff_ffff);
                let sh64 = fb.const_int(TypeId::I128, 64);
                let a = fb.binop(Opcode::And, InstFlags::NONE, ps[0], mask);
                let b = fb.binop(Opcode::LShr, InstFlags::NONE, ps[1], sh64);
                let prod = fb.binop(Opcode::Mul, InstFlags::NONE, a, b);
                fb.ret(&[prod]);
            },
        );
        assert_eq!(count_madd(&l_and_lshr), 0, "And(lo64) * LShr(>=64) must emit 0 madds");

        // 2. Select of two hi-zero values * LShr(<64) -> 1 `madd` (only wide rhs needs madd).
        let l_sel = lower_fn(
            "mul128_select",
            vec![TypeId::I1, TypeId::I128, TypeId::I128],
            TypeId::I128,
            |fb, ps| {
                let mask = fb.const_int(TypeId::I128, 0xffff);
                let sh63 = fb.const_int(TypeId::I128, 63);
                let a1 = fb.binop(Opcode::And, InstFlags::NONE, ps[1], mask);
                let sh80 = fb.const_int(TypeId::I128, 80);
                let a2 = fb.binop(Opcode::LShr, InstFlags::NONE, ps[2], sh80);
                let sel = fb.select(ps[0], a1, a2);
                let wide = fb.binop(Opcode::LShr, InstFlags::NONE, ps[2], sh63);
                let prod = fb.binop(Opcode::Mul, InstFlags::NONE, sel, wide);
                fb.ret(&[prod]);
            },
        );
        assert_eq!(count_madd(&l_sel), 1, "Select(hi0, hi0) * LShr(63) must emit 1 madd");

        // 3. Select with one wide arm -> 2 `madd`s.
        let l_sel_wide = lower_fn(
            "mul128_select_wide",
            vec![TypeId::I1, TypeId::I128, TypeId::I128],
            TypeId::I128,
            |fb, ps| {
                let zero = fb.const_int(TypeId::I128, 0);
                let sel = fb.select(ps[0], zero, ps[1]);
                let prod = fb.binop(Opcode::Mul, InstFlags::NONE, sel, ps[2]);
                fb.ret(&[prod]);
            },
        );
        assert_eq!(count_madd(&l_sel_wide), 2, "Select(0, wide) * wide must emit 2 madds");

        // 4. Shallow Phi of two hi-zero values -> 1 `madd`.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::I1, TypeId::I128, TypeId::I128],
            vec![TypeId::I128],
            CallingConv::Aapcs64,
        );
        let fid = m.define_function("mul128_phi", sig, Some(FunctionMeta::new(target.features)));
        {
            let f = m.defined_func_mut(fid).unwrap();
            let entry = f.create_block();
            let b1 = f.create_block();
            let b2 = f.create_block();
            let merge = f.create_block();
            let ps = f.params.clone();
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            fb.branch(ps[0], b1, b2);
            fb.switch_to_block(b1);
            let m64 = fb.const_int(TypeId::I128, 0xffff_ffff_ffff_ffff);
            let v1 = fb.binop(Opcode::And, InstFlags::NONE, ps[1], m64);
            fb.jump(merge);
            fb.switch_to_block(b2);
            let sh64 = fb.const_int(TypeId::I128, 64);
            let v2 = fb.binop(Opcode::LShr, InstFlags::NONE, ps[2], sh64);
            fb.jump(merge);
            fb.switch_to_block(merge);
            let (_, pval) = fb.phi(TypeId::I128, &[(b1, v1), (b2, v2)]);
            let prod = fb.binop(Opcode::Mul, InstFlags::NONE, pval, ps[2]);
            fb.ret(&[prod]);
        }
        verify_module(&m).expect("phi test IR must verify");
        let func_syms: Vec<SymRef> = vec![SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(&m, &ctx);
        let l_phi = lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default).expect("lower");
        assert_eq!(count_madd(&l_phi), 1, "Phi(hi0, hi0) * wide must emit 1 madd");
    }

    #[test]
    fn select_bitmask_dag_fuses_to_lsr_and_cmp_ccmp() {
        use crate::ModuleCtx;
        use crate::enc::{AddSubOp, Cond, CondCmpOp, DataProc2Op, LogicImmOp};
        use crate::isel::{ModuleInfo, lower_function_with_opt};
        use wz_ir::{FunctionMeta, ICmpPred, InstFlags, ModuleBuilder, TypeId};
        use wz_target::{CallingConv, OptLevel, TargetSpec};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "sel_bittest",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let t_bb = fb.create_block();
            let e_bb = fb.create_block();
            let (x, mask) = (fb.param(0), fb.param(1));
            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c64 = fb.const_int(TypeId::I64, 64);
            let in_rng = fb.icmp(ICmpPred::Ult, x, c64);
            let safe_sh = fb.select(in_rng, x, c0);
            let shr = fb.binop(Opcode::LShr, InstFlags::NONE, mask, safe_sh);
            let bit = fb.binop(Opcode::And, InstFlags::NONE, shr, c1);
            let bit_set = fb.icmp(ICmpPred::Ne, bit, c0);
            let cond = fb.binop(Opcode::And, InstFlags::NONE, in_rng, bit_set);
            fb.branch(cond, t_bb, e_bb);
            fb.switch_to_block(t_bb);
            fb.ret(&[c1]);
            fb.switch_to_block(e_bb);
            fb.ret(&[c0]);
            fb.finish();
        }
        let mut m = mb.finish();
        m.defined_func_mut(fid).unwrap().meta = FunctionMeta::new(target.features);
        let ctx = ModuleCtx {
            func_syms: &[crate::enc::SymRef(0)],
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: false,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(&m, &ctx);
        let lowered = lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default)
            .expect("lower select bitmask");
        let entry_blk = &lowered.vcode.blocks[0];
        let entry_insts = &lowered.vcode.insts[entry_blk.start as usize..entry_blk.end as usize];
        let real_ops: Vec<&A64Inst> = entry_insts
            .iter()
            .filter_map(|vi| match &vi.kind {
                MKind::Real(inst) => Some(inst),
                _ => None,
            })
            .collect();
        assert!(
            real_ops.iter().any(|i| matches!(i, A64Inst::DataProc2 { op: DataProc2Op::Lsrv, size: Size::X, .. })),
            "expected lsrv x: {real_ops:?}"
        );
        assert!(
            real_ops.iter().any(|i| matches!(i, A64Inst::LogicalImm { op: LogicImmOp::And, size: Size::W, .. })),
            "expected and w, #1: {real_ops:?}"
        );
        assert!(
            real_ops.iter().any(|i| matches!(i, A64Inst::AddSubImm { op: AddSubOp::Subs, imm12: 64, .. })),
            "expected cmp x, #64: {real_ops:?}"
        );
        assert!(
            real_ops.iter().any(|i| matches!(i, A64Inst::CondCompare { op: CondCmpOp::Ccmp, cond: Cond::Lo, nzcv: 0b0100, .. })),
            "expected ccmp lo, #4: {real_ops:?}"
        );
        assert!(
            !real_ops.iter().any(|i| matches!(i, A64Inst::CondSelect { .. })),
            "select must be fused away: {real_ops:?}"
        );
    }

    #[test]
    fn folds_imm12_in_addsub_and_overflow_and_small_icmp128_eq() {
        use crate::ModuleCtx;
        use crate::enc::{AddSubOp, CcmpRhs, Cond, CondCmpOp, LogicOp};
        use crate::isel::{ModuleInfo, lower_function_with_opt};
        use wz_ir::{FunctionMeta, ICmpPred, InstFlags, ModuleBuilder, TypeId};
        use wz_target::{CallingConv, OptLevel, TargetSpec};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "fold_imm_and_i128_eq",
            vec![TypeId::I64, TypeId::I128],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let (x, w) = (fb.param(0), fb.param(1));
            fb.switch_to_block(entry);
            // 1. Negative add imm12 -> `sub x, x, #1`
            let neg1 = fb.const_int(TypeId::I64, u64::MAX as u128);
            let dec = fb.binop(Opcode::Add, InstFlags::NONE, x, neg1);
            // 2. Overflow add with small constant 1 -> `adds x, x, #1`
            let c1 = fb.const_int(TypeId::I64, 1);
            let ov = fb.int_overflow(Opcode::AddOverflow, false, dec, c1);
            let sum = fb.extract_result(ov, 0);
            // 3. i128 eq small const (lo=42, hi=0) -> `cmp lo, #42; ccmp hi, #0, #0, eq`
            let k128 = fb.const_int(TypeId::I128, 42);
            let eq = fb.icmp(ICmpPred::Eq, w, k128);
            let eq64 = fb.cast(Opcode::ZExt, eq, TypeId::I64);
            let out = fb.add(sum, eq64);
            fb.ret(&[out]);
            fb.finish();
        }
        let mut m = mb.finish();
        m.defined_func_mut(fid).unwrap().meta = FunctionMeta::new(target.features);
        let ctx = ModuleCtx {
            func_syms: &[crate::enc::SymRef(0)],
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: false,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(&m, &ctx);
        let lowered = lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default)
            .expect("lower fold_imm_and_i128_eq");
        let real_ops: Vec<&A64Inst> = lowered
            .vcode
            .insts
            .iter()
            .filter_map(|vi| match &vi.kind {
                MKind::Real(inst) => Some(inst),
                _ => None,
            })
            .collect();
        assert!(
            real_ops.iter().any(|i| matches!(
                i,
                A64Inst::AddSubImm { op: AddSubOp::Sub, size: Size::X, imm12: 1, lsl12: false, .. }
            )),
            "expected add #-1 to fold to sub #1: {real_ops:?}"
        );
        assert!(
            real_ops.iter().any(|i| matches!(
                i,
                A64Inst::AddSubImm { op: AddSubOp::Adds, size: Size::X, imm12: 1, lsl12: false, .. }
            )),
            "expected AddOverflow #1 to fold to adds #1: {real_ops:?}"
        );
        assert!(
            real_ops.iter().any(|i| matches!(
                i,
                A64Inst::AddSubImm { op: AddSubOp::Subs, size: Size::X, rd, imm12: 42, lsl12: false, .. } if rd.is_zr()
            )),
            "expected i128 eq lo=42 to fold to cmp #42: {real_ops:?}"
        );
        assert!(
            real_ops.iter().any(|i| matches!(
                i,
                A64Inst::CondCompare { op: CondCmpOp::Ccmp, size: Size::X, rhs: CcmpRhs::Imm(0), nzcv: 0, cond: Cond::Eq, .. }
            )),
            "expected i128 eq hi=0 to fold to ccmp #0, #0, eq: {real_ops:?}"
        );
        assert!(
            !real_ops.iter().any(|i| matches!(i, A64Inst::LogicalShifted { op: LogicOp::Eor, .. })),
            "i128 eq must not emit eor+eor: {real_ops:?}"
        );
    }

    #[test]
    fn popcnt_of_masked_v64_stays_in_neon_without_fmov_roundtrip() {
        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = wz_ir::Module::new(target);
        let fid = m.define_function(
            "popcnt_shrn_mask",
            wz_ir::Signature::new(
                vec![TypeId::V128_I64],
                vec![TypeId::I64],
                wz_target::CallingConv::C,
            ),
            None,
        );
        {
            let f = m.defined_func_mut(fid).unwrap();
            let mut fb = wz_ir::FunctionBuilder::new(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let v = fb.param(0);
            let lane = fb.vec_extract_lane(v, 0);
            let mask = fb.const_int(TypeId::I64, 0x8888_8888_8888_8888);
            let masked = fb.binop(Opcode::And, wz_ir::InstFlags::NONE, lane, mask);
            let cnt = fb.unop(Opcode::Popcnt, wz_ir::InstFlags::NONE, masked);
            fb.ret(&[cnt]);
        }
        let func_syms: Vec<crate::enc::SymRef> =
            (0..m.func_index.len() as u32).map(crate::enc::SymRef).collect();
        let ctx = crate::ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: func_syms.len() as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled =
            crate::compile_module_with_opt(&m, &ctx, wz_target::OptLevel::Default).unwrap();
        let ws: Vec<u32> = compiled.functions[0]
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let fmov_x_d = |w: u32| (w & 0xFFFF_FC00) == 0x9E66_0000;
        let fmov_d_x = |w: u32| (w & 0xFFFF_FC00) == 0x9E67_0000;
        let and_8b = |w: u32| (w & 0xFFE0_FC00) == 0x0E20_1C00;
        let cnt_8b = |w: u32| (w & 0xFFFF_FC00) == 0x0E20_5800;
        let movi_88 = |w: u32| (w & 0xBFE0_FC00) == 0x0F00_E400;
        assert!(
            !ws.iter().any(|&w| fmov_x_d(w)) && !ws.iter().any(|&w| fmov_d_x(w)),
            "must not emit cross-domain fmov x,d / fmov d,x: {ws:#x?}"
        );
        assert!(ws.iter().any(|&w| movi_88(w)), "expected movi #0x88: {ws:#x?}");
        assert!(ws.iter().any(|&w| and_8b(w)), "expected and.8b: {ws:#x?}");
        assert!(ws.iter().any(|&w| cnt_8b(w)), "expected cnt.8b: {ws:#x?}");
    }
}

