//! Scalar `f32`/`f64` lowering (arith, compares, conversions).

use wz_ir::{BlockId, ConstData, FCmpPred, Inst, InstFlags, Opcode, TypeId, ValueId};

use super::{HelperId, Lower, int_bits};
use crate::CodegenError;
use crate::enc::{
    A64Inst, CondSelOp, Cond, FpBinOp, FpSize, FpTernOp, FpToIntOp, FpUnaryOp, LogicImmOp, LogicOp, Size,
};
use crate::regs::pv;

pub(crate) fn fp_size(ty: TypeId) -> Result<FpSize, CodegenError> {
    match ty {
        TypeId::F16 => Ok(FpSize::H),
        TypeId::F32 => Ok(FpSize::S),
        TypeId::F64 => Ok(FpSize::D),
        t if t.is_vec() => Err(CodegenError::unsupported(&format!("SIMD float type {t}"))),
        t => Err(CodegenError::unsupported(&format!("float type {t}"))),
    }
}

/// If `bits` is a normal finite IEEE-754 power-of-two `±2^k` whose exact reciprocal
/// `±2^-k` is also strictly normal (so `a / ±2^k == a * ±2^-k` bit-for-bit across all
/// inputs including subnormals, zeros, infinities, and NaNs), returns the bit pattern of
/// `±2^-k`.
pub(crate) fn exact_pow2_recip_bits(size: FpSize, bits: u64) -> Option<u64> {
    match size {
        FpSize::S => {
            let b = bits as u32;
            let exp = (b >> 23) & 0xff;
            let mant = b & 0x7f_ffff;
            if mant == 0 && (2..=253).contains(&exp) {
                Some(u64::from((b & 0x8000_0000) | ((254 - exp) << 23)))
            } else {
                None
            }
        }
        FpSize::D => {
            let exp = (bits >> 52) & 0x7ff;
            let mant = bits & 0x000f_ffff_ffff_ffff;
            if mant == 0 && (2..=2045).contains(&exp) {
                Some((bits & (1u64 << 63)) | ((2046 - exp) << 52))
            } else {
                None
            }
        }
        FpSize::H => None,
    }
}

/// Ordered and unordered `FCmpPred` -> single AArch64 `Cond` after `fcmp`.
/// `One` and `Ueq` require combining two conditions so they return `None`.
pub(crate) fn fcmp_single_cond(pred: FCmpPred) -> Option<Cond> {
    use Cond::*;
    use FCmpPred::*;
    Some(match pred {
        Oeq => Eq,
        Olt => Mi,
        Ole => Ls,
        Ogt => Gt,
        Oge => Ge,
        Ord => Vc,
        Une => Ne,
        Ult => Lt,
        Ule => Le,
        Ugt => Hi,
        Uge => Pl,
        Uno => Vs,
        One | Ueq => return None,
    })
}

/// Returns the predicate equivalent to `pred` with swapped operands (`a < b` <=> `b > a`).
#[inline]
pub(crate) fn swap_fcmp_pred(pred: FCmpPred) -> FCmpPred {
    use FCmpPred::*;
    match pred {
        Olt => Ogt,
        Ogt => Olt,
        Ole => Oge,
        Oge => Ole,
        Ult => Ugt,
        Ugt => Ult,
        Ule => Uge,
        Uge => Ule,
        other => other,
    }
}

/// For a normal power of two with a normal reciprocal the two exact
/// real operations have the same result before rounding, even when it
/// underflows or overflows. Keep subnormal constants out for FPCR.FZ.
fn exact_reciprocal(size: FpSize, bits: u64) -> Option<u64> {
    let (fraction, bias, sign) = match size {
        FpSize::D => (52, 1023, 1u64 << 63),
        FpSize::S => (23, 127, 1u64 << 31),
        FpSize::H => return None,
    };
    let exponent = (bits & !sign) >> fraction;
    if bits & ((1u64 << fraction) - 1) != 0 || !(1..2 * bias).contains(&exponent) {
        return None;
    }
    Some((bits & sign) | ((2 * bias - exponent) << fraction))
}

/// Returns `true` iff `(size, bits)` is IEEE-754 `+0.0` or `-0.0` (both compare equal in `fcmp #0.0`).
#[inline]
pub(crate) fn is_fp_zero(size: FpSize, bits: u64) -> bool {
    match size {
        FpSize::H => (bits & 0x7fff) == 0,
        FpSize::S => (bits & 0x7fff_ffff) == 0,
        FpSize::D => (bits & 0x7fff_ffff_ffff_ffff) == 0,
    }
}

/// Returns `true` iff `(size, bits)` is exact IEEE-754 `+2.0` (`2.0 * x == x + x` bit-for-bit).
#[inline]
pub(crate) fn is_fp_two(size: FpSize, bits: u64) -> bool {
    match size {
        FpSize::H => bits == 0x4000,
        FpSize::S => bits == 0x4000_0000,
        FpSize::D => bits == 0x4000_0000_0000_0000,
    }
}

impl Lower<'_> {
    /// Returns `(FpSize, raw_bits)` if IR value `v` is a scalar float constant (`ConstFloat`/`ConstZero`).
    pub(crate) fn ir_const_float_bits(&self, v: ValueId) -> Option<(FpSize, u64)> {
        let sz = fp_size(self.ty(v)).ok()?;
        let def = self.def_inst(v)?;
        match def.op {
            Opcode::ConstFloat => {
                if let Some(wz_ir::ConstData::Float(bits)) =
                    self.f.aux_consts.get(def.ops_start as usize)
                {
                    let mask = match sz {
                        FpSize::H => 0xffff,
                        FpSize::S => 0xffff_ffff,
                        FpSize::D => u64::MAX,
                    };
                    Some((sz, (*bits as u64) & mask))
                } else {
                    None
                }
            }
            Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison => Some((sz, 0)),
            _ => None,
        }
    }

    fn fcvt_scalar(&mut self, from: FpSize, to: FpSize, rn: wz_regalloc::VReg) -> wz_regalloc::VReg {
        let d = self.new_f();
        self.real(|o| A64Inst::FpCvt {
            from,
            to,
            rd: o.dv(d),
            rn: o.uv(rn),
        });
        d
    }

    pub(crate) fn fcmp_flags_single(
        &mut self,
        pred: FCmpPred,
        a: ValueId,
        b: ValueId,
    ) -> Result<Cond, CodegenError> {
        let orig_size = fp_size(self.ty(a))?;
        let b_zero = self
            .ir_const_float_bits(b)
            .is_some_and(|(s, bits)| is_fp_zero(s, bits));
        let a_zero = !b_zero
            && self
                .ir_const_float_bits(a)
                .is_some_and(|(s, bits)| is_fp_zero(s, bits));
        let (eff_pred, lhs_v, cmp_zero) = if b_zero {
            (pred, a, true)
        } else if a_zero {
            (swap_fcmp_pred(pred), b, true)
        } else {
            (pred, a, false)
        };
        let cond = fcmp_single_cond(eff_pred)
            .ok_or_else(|| CodegenError::new("wz-arm64: non-single-cond fcmp".into()))?;
        let mut ra = self.reg(lhs_v)?;
        let size = if orig_size == FpSize::H {
            ra = self.fcvt_scalar(FpSize::H, FpSize::S, ra);
            FpSize::S
        } else {
            orig_size
        };
        if cmp_zero {
            self.real(|o| A64Inst::FpCmp {
                size,
                signaling: false,
                rn: o.uv(ra),
                rm: None,
            });
            return Ok(cond);
        }
        let mut rb = self.reg(b)?;
        if orig_size == FpSize::H {
            rb = self.fcvt_scalar(FpSize::H, FpSize::S, rb);
        }
        self.real(|o| A64Inst::FpCmp {
            size,
            signaling: false,
            rn: o.uv(ra),
            rm: Some(o.uv(rb)),
        });
        Ok(cond)
    }
    fn const_float_bits(&self, v: ValueId) -> Option<u64> {
        let def = self.def_inst(v)?;
        match def.op {
            Opcode::ConstFloat => match self.f.aux_consts.get(def.ops_start as usize)? {
                ConstData::Float(bits) => Some(*bits as u64),
                _ => None,
            },
            Opcode::ConstZero => Some(0),
            _ => None,
        }
    }

    fn is_const_pos_one(&self, size: FpSize, v: ValueId) -> bool {
        let Some(bits) = self.const_float_bits(v) else {
            return false;
        };
        match size {
            FpSize::S => (bits as u32) == 1.0f32.to_bits(),
            FpSize::D => bits == 1.0f64.to_bits(),
            FpSize::H => false,
        }
    }

    /// Matches fast-math (`FM_ARCP`) scalar `FDiv(a, FSqrt(x))` where `FSqrt(x)` is
    /// single-use in the same block, enabling `frsqrte` + Newton-Raphson `frsqrts`.
    pub(crate) fn match_fast_fdiv_sqrt(
        &self,
        bb: BlockId,
        inst: &Inst,
    ) -> Option<(ValueId, ValueId, ValueId)> {
        if inst.op != Opcode::FDiv || !inst.flags.contains(InstFlags::FM_ARCP) {
            return None;
        }
        let ops = self.f.inst_raw_operands(inst);
        if ops.len() < 2 {
            return None;
        }
        let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        if !matches!(self.ty(a), TypeId::F32 | TypeId::F64) {
            return None;
        }
        if self.uses.get(b.index()).copied().unwrap_or(0) != 1 || !self.in_block(b, bb) {
            return None;
        }
        let bdef = self.def_inst(b)?;
        if bdef.op != Opcode::FSqrt {
            return None;
        }
        let x = ValueId::new(*self.f.inst_raw_operands(bdef).first()?);
        if self.is_fused(x) || self.is_fused(a) {
            return None;
        }
        Some((b, a, x))
    }

    fn fp_un(&mut self, op: FpUnaryOp, size: FpSize, rn: wz_regalloc::VReg) -> wz_regalloc::VReg {
        let d = self.new_f();
        self.real(|o| A64Inst::FpUnary {
            op,
            size,
            rd: o.dv(d),
            rn: o.uv(rn),
        });
        d
    }

    pub(super) fn fuse_scale_source(&mut self, bb: BlockId, inst: &Inst) {
        if let Some((sqrt_v, _, _)) = self.match_fast_fdiv_sqrt(bb, inst) {
            self.fused[sqrt_v.index()] = true;
        } else if let &[x, k] = self.f.inst_raw_operands(inst) {
            let (v, c) = (ValueId::new(x), ValueId::new(k));
            if self.scaled_integer(bb, v, c, inst.op).is_some() {
                self.fused[v.index()] = true;
            } else if inst.op == Opcode::FMul
                && self.scaled_integer(bb, c, v, inst.op).is_some()
            {
                self.fused[c.index()] = true;
            }
        }
    }

    // A positive binary scale commutes with rounding. For integer widths
    // up to 64, the converted nonzero values and their scaled results are
    // normal and finite in both f32 and f64, even with 64 fractional bits.
    fn scaled_integer(
        &self,
        bb: BlockId,
        v: ValueId,
        k: ValueId,
        op: Opcode,
    ) -> Option<(bool, ValueId, u8)> {
        if self.uses[v.index()] != 1 || !self.in_block(v, bb) {
            return None;
        }
        let cast = self.def_inst(v)?;
        if !matches!(cast.op, Opcode::SIToFP | Opcode::UIToFP) {
            return None;
        }
        let src = ValueId::new(*self.f.inst_raw_operands(cast).first()?);
        let width = int_bits(self.ty(src))?;
        if !matches!(width, 32 | 64) {
            return None;
        }
        let (size, bits) = self.ir_const_float_bits(k)?;
        let bits = if op == Opcode::FMul {
            exact_reciprocal(size, bits)?
        } else {
            bits
        };
        let (shift, bias) = match size {
            FpSize::D => (52, 1023),
            FpSize::S => (23, 127),
            FpSize::H => return None,
        };
        let frac = (bits >> shift).checked_sub(bias)?;
        (frac > 0 && frac <= u64::from(width) && bits == (bias + frac) << shift)
            .then_some((cast.op == Opcode::SIToFP, src, frac as u8))
    }

    fn fp_bin(
        &mut self,
        op: FpBinOp,
        size: FpSize,
        rn: wz_regalloc::VReg,
        rm: wz_regalloc::VReg,
    ) -> wz_regalloc::VReg {
        let d = self.new_f();
        self.real(|o| A64Inst::FpBinary {
            op,
            size,
            rd: o.dv(d),
            rn: o.uv(rn),
            rm: o.uv(rm),
        });
        d
    }

    pub(crate) fn lower_fbinop(&mut self, op: Opcode, a: ValueId, b: ValueId, res: ValueId) -> Result<(), CodegenError> {
        if self.ty(a).is_vec() {
            if op == Opcode::FAdd
                && self.ty(a) == TypeId::V128_F64
                && self.lower_pairwise_add(res)?
            {
                return Ok(());
            }
            return self.lower_vec_fbinop(op, a, b, res);
        }
        if op == Opcode::FAdd && self.is_fused(a) && self.lower_dot_pair(res)? {
            return Ok(());
        }
        // A rounded square is +0, positive, or already a quiet NaN.
        if op == Opcode::FAdd
            && self.ty(a) == TypeId::F64
            && self.ir_const_float_bits(a) == Some((FpSize::D, 0))
            && let Some(lane) = self.def_inst(b)
            && lane.op == Opcode::VecExtractLane
            && let &[vec] = self.f.inst_raw_operands(lane)
            && let Some(sq) = self.def_inst(ValueId::new(vec))
            && sq.op == Opcode::FMul
            && let &[x, y] = self.f.inst_raw_operands(sq)
            && x == y
        {
            let r = self.reg(b)?;
            self.set1(res, r);
            return Ok(());
        }
        if op == Opcode::FMul {
            for (v, k) in [(a, b), (b, a)] {
                if self.is_fused(v)
                    && let Some((signed, src, frac)) =
                        self.scaled_integer(self.cur_ir(), v, k, op)
                {
                    return self.emit_int_conversion(signed, src, res, frac);
                }
            }
        }
        let orig_size = fp_size(self.ty(a))?;
        // IEEE-754 bit-exact strength reduction: `2.0 * x == x + x` (all values & rounding modes).
        if op == Opcode::FMul {
            let a_two = self
                .ir_const_float_bits(a)
                .is_some_and(|(s, bits)| is_fp_two(s, bits));
            let b_two = !a_two
                && self
                    .ir_const_float_bits(b)
                    .is_some_and(|(s, bits)| is_fp_two(s, bits));
            if a_two || b_two {
                let x = if a_two { b } else { a };
                let mut rx = self.reg(x)?;
                let size = if orig_size == FpSize::H {
                    rx = self.fcvt_scalar(FpSize::H, FpSize::S, rx);
                    FpSize::S
                } else {
                    orig_size
                };
                let d = self.new_f();
                self.real(|o| A64Inst::FpBinary {
                    op: FpBinOp::Fadd,
                    size,
                    rd: o.dv(d),
                    rn: o.uv(rx),
                    rm: o.uv(rx),
                });
                let d = if orig_size == FpSize::H {
                    self.fcvt_scalar(FpSize::S, FpSize::H, d)
                } else {
                    d
                };
                self.set1(res, d);
                return Ok(());
            }
        }
        if op == Opcode::FDiv && matches!(orig_size, FpSize::S | FpSize::D) {
            if self.is_fused(a)
                && let Some((signed, src, frac)) = self.scaled_integer(self.cur_ir(), a, b, op)
            {
                return self.emit_int_conversion(signed, src, res, frac);
            }
            // 1. Exact IEEE-754 power-of-2 division `a / (±2^k) -> a * (±2^-k)` (strict-safe).
            if let Some((_, b_bits)) = self.ir_const_float_bits(b)
                && let Some(inv_bits) = exact_reciprocal(orig_size, b_bits)
            {
                let ra = self.reg(a)?;
                let inv = self.fconst(orig_size, inv_bits);
                let d = self.fp_bin(FpBinOp::Fmul, orig_size, ra, inv);
                self.set1(res, d);
                return Ok(());
            }
            // 2. Fast-math (`FM_ARCP`) reciprocal / reciprocal-sqrt refinement.
            if let Some(inst) = self.def_inst(res)
                && inst.flags.contains(InstFlags::FM_ARCP)
            {
                let steps = if orig_size == FpSize::S { 2 } else { 3 };
                if let Some((_, num, x)) = self.match_fast_fdiv_sqrt(self.cur_ir(), inst) {
                    let rx = self.reg(x)?;
                    let mut y = self.fp_un(FpUnaryOp::Frsqrte, orig_size, rx);
                    for _ in 0..steps {
                        let yy = self.fp_bin(FpBinOp::Fmul, orig_size, y, y);
                        let step = self.fp_bin(FpBinOp::Frsqrts, orig_size, rx, yy);
                        y = self.fp_bin(FpBinOp::Fmul, orig_size, y, step);
                    }
                    let d = if self.is_const_pos_one(orig_size, num) {
                        y
                    } else {
                        let ra = self.reg(num)?;
                        self.fp_bin(FpBinOp::Fmul, orig_size, ra, y)
                    };
                    self.set1(res, d);
                    return Ok(());
                }
                let rb = self.reg(b)?;
                let mut y = self.fp_un(FpUnaryOp::Frecpe, orig_size, rb);
                for _ in 0..steps {
                    let step = self.fp_bin(FpBinOp::Frecps, orig_size, rb, y);
                    y = self.fp_bin(FpBinOp::Fmul, orig_size, y, step);
                }
                let d = if self.is_const_pos_one(orig_size, a) {
                    y
                } else {
                    let ra = self.reg(a)?;
                    self.fp_bin(FpBinOp::Fmul, orig_size, ra, y)
                };
                self.set1(res, d);
                return Ok(());
            }
        }
        let mut ra = self.reg(a)?;
        let mut rb = self.reg(b)?;
        if orig_size == FpSize::H && op == Opcode::FCopySign {
            let ga = self.new_g();
            let gb = self.new_g();
            self.real(|o| A64Inst::FmovToGpr {
                size: FpSize::S,
                int_size: Size::W,
                rd: o.dg(ga),
                rn: o.uv(ra),
            });
            self.real(|o| A64Inst::FmovToGpr {
                size: FpSize::S,
                int_size: Size::W,
                rd: o.dg(gb),
                rn: o.uv(rb),
            });
            let ma = self.new_g();
            self.real(|o| A64Inst::logic_imm(LogicImmOp::And, Size::W, o.dg(ma), o.ug(ga), 0x7fff).unwrap());
            let mb = self.new_g();
            self.real(|o| A64Inst::logic_imm(LogicImmOp::And, Size::W, o.dg(mb), o.ug(gb), 0x8000).unwrap());
            let c = self.new_g();
            self.real(|o| A64Inst::logic(LogicOp::Orr, Size::W, o.dg(c), o.ug(ma), o.ug(mb)));
            let d = self.new_f();
            self.real(|o| A64Inst::FmovFromGpr {
                size: FpSize::S,
                int_size: Size::W,
                rd: o.dv(d),
                rn: o.ug(c),
            });
            self.set1(res, d);
            return Ok(());
        }
        let size = if orig_size == FpSize::H {
            ra = self.fcvt_scalar(FpSize::H, FpSize::S, ra);
            rb = self.fcvt_scalar(FpSize::H, FpSize::S, rb);
            FpSize::S
        } else {
            orig_size
        };
        let d = match op {
            Opcode::FRem => {
                let h = if size == FpSize::S { HelperId::Fmodf } else { HelperId::Fmod };
                let sym = self.mi.helper(h);
                self.call_helper(sym, vec![(ra, pv(0)), (rb, pv(1))], &[pv(0)])[0]
            }
            Opcode::FCopySign => {
                let isz = if size == FpSize::S { Size::W } else { Size::X };
                let sign: u64 = if size == FpSize::S { 0x8000_0000 } else { 1 << 63 };
                let ga = self.new_g();
                let gb = self.new_g();
                self.real(|o| A64Inst::FmovToGpr {
                    size,
                    int_size: isz,
                    rd: o.dg(ga),
                    rn: o.uv(ra),
                });
                self.real(|o| A64Inst::FmovToGpr {
                    size,
                    int_size: isz,
                    rd: o.dg(gb),
                    rn: o.uv(rb),
                });
                let ma = self.new_g();
                self.real(|o| A64Inst::logic_imm(LogicImmOp::And, isz, o.dg(ma), o.ug(ga), !sign & isz_mask(isz)).unwrap());
                let mb = self.new_g();
                self.real(|o| A64Inst::logic_imm(LogicImmOp::And, isz, o.dg(mb), o.ug(gb), sign).unwrap());
                let c = self.new_g();
                self.real(|o| A64Inst::logic(LogicOp::Orr, isz, o.dg(c), o.ug(ma), o.ug(mb)));
                let d = self.new_f();
                self.real(|o| A64Inst::FmovFromGpr {
                    size,
                    int_size: isz,
                    rd: o.dv(d),
                    rn: o.ug(c),
                });
                d
            }
            _ => {
                let fop = match op {
                    Opcode::FAdd => FpBinOp::Fadd,
                    Opcode::FSub => FpBinOp::Fsub,
                    Opcode::FMul => FpBinOp::Fmul,
                    Opcode::FDiv => FpBinOp::Fdiv,
                    Opcode::FMin => FpBinOp::Fminnm,
                    Opcode::FMax => FpBinOp::Fmaxnm,
                    _ => return Err(CodegenError::unsupported(op.as_str())),
                };
                let d = self.new_f();
                self.real(|o| A64Inst::FpBinary {
                    op: fop,
                    size,
                    rd: o.dv(d),
                    rn: o.uv(ra),
                    rm: o.uv(rb),
                });
                d
            }
        };
        let d = if orig_size == FpSize::H {
            self.fcvt_scalar(FpSize::S, FpSize::H, d)
        } else {
            d
        };
        self.set1(res, d);
        Ok(())
    }

    pub(crate) fn lower_funop(&mut self, op: Opcode, a: ValueId, res: ValueId) -> Result<(), CodegenError> {
        if self.ty(a).is_vec() {
            return self.lower_vec_funop(op, a, res);
        }
        let orig_size = fp_size(self.ty(a))?;
        let mut ra = self.reg(a)?;
        if orig_size == FpSize::H && matches!(op, Opcode::FNeg | Opcode::FAbs) {
            let g = self.new_g();
            self.real(|o| A64Inst::FmovToGpr {
                size: FpSize::S,
                int_size: Size::W,
                rd: o.dg(g),
                rn: o.uv(ra),
            });
            let m = self.new_g();
            if op == Opcode::FNeg {
                self.real(|o| A64Inst::logic_imm(LogicImmOp::Eor, Size::W, o.dg(m), o.ug(g), 0x8000).unwrap());
            } else {
                self.real(|o| A64Inst::logic_imm(LogicImmOp::And, Size::W, o.dg(m), o.ug(g), 0x7fff).unwrap());
            }
            let d = self.new_f();
            self.real(|o| A64Inst::FmovFromGpr {
                size: FpSize::S,
                int_size: Size::W,
                rd: o.dv(d),
                rn: o.ug(m),
            });
            self.set1(res, d);
            return Ok(());
        }
        let size = if orig_size == FpSize::H {
            ra = self.fcvt_scalar(FpSize::H, FpSize::S, ra);
            FpSize::S
        } else {
            orig_size
        };
        let uop = match op {
            Opcode::FNeg => FpUnaryOp::Fneg,
            Opcode::FAbs => FpUnaryOp::Fabs,
            Opcode::FSqrt => FpUnaryOp::Fsqrt,
            Opcode::FCeil => FpUnaryOp::Frintp,
            Opcode::FFloor => FpUnaryOp::Frintm,
            Opcode::FTrunc => FpUnaryOp::Frintz,
            Opcode::FRound => FpUnaryOp::Frinta,
            _ => return Err(CodegenError::unsupported(op.as_str())),
        };
        let d = self.new_f();
        self.real(|o| A64Inst::FpUnary {
            op: uop,
            size,
            rd: o.dv(d),
            rn: o.uv(ra),
        });
        let d = if orig_size == FpSize::H {
            self.fcvt_scalar(FpSize::S, FpSize::H, d)
        } else {
            d
        };
        self.set1(res, d);
        Ok(())
    }

    pub(crate) fn lower_fma(&mut self, a: ValueId, b: ValueId, c: ValueId, res: ValueId) -> Result<(), CodegenError> {
        if self.ty(a).is_vec() {
            return self.lower_vec_fma(a, b, c, res);
        }
        let orig_size = fp_size(self.ty(a))?;
        let (mut ra, mut rb, mut rc) = (self.reg(a)?, self.reg(b)?, self.reg(c)?);
        let size = if orig_size == FpSize::H {
            ra = self.fcvt_scalar(FpSize::H, FpSize::D, ra);
            rb = self.fcvt_scalar(FpSize::H, FpSize::D, rb);
            rc = self.fcvt_scalar(FpSize::H, FpSize::D, rc);
            FpSize::D
        } else {
            orig_size
        };
        let d = self.new_f();
        self.real(|o| A64Inst::FpTernary {
            op: FpTernOp::Fmadd,
            size,
            rd: o.dv(d),
            rn: o.uv(ra),
            rm: o.uv(rb),
            ra: o.uv(rc),
        });
        let d = if orig_size == FpSize::H {
            self.fcvt_scalar(FpSize::D, FpSize::H, d)
        } else {
            d
        };
        self.set1(res, d);
        Ok(())
    }

    pub(crate) fn lower_fcmp(&mut self, pred: FCmpPred, a: ValueId, b: ValueId, res: ValueId) -> Result<(), CodegenError> {
        if self.ty(a).is_vec() {
            return self.lower_vec_fcmp(pred, a, b, res);
        }
        let orig_size = fp_size(self.ty(a))?;
        let b_zero = self
            .ir_const_float_bits(b)
            .is_some_and(|(s, bits)| is_fp_zero(s, bits));
        let a_zero = !b_zero
            && self
                .ir_const_float_bits(a)
                .is_some_and(|(s, bits)| is_fp_zero(s, bits));
        let (eff_pred, lhs_v, cmp_zero) = if b_zero {
            (pred, a, true)
        } else if a_zero {
            (swap_fcmp_pred(pred), b, true)
        } else {
            (pred, a, false)
        };
        let mut ra = self.reg(lhs_v)?;
        let size = if orig_size == FpSize::H {
            ra = self.fcvt_scalar(FpSize::H, FpSize::S, ra);
            FpSize::S
        } else {
            orig_size
        };
        if cmp_zero {
            self.real(|o| A64Inst::FpCmp {
                size,
                signaling: false,
                rn: o.uv(ra),
                rm: None,
            });
        } else {
            let mut rb = self.reg(b)?;
            if orig_size == FpSize::H {
                rb = self.fcvt_scalar(FpSize::H, FpSize::S, rb);
            }
            self.real(|o| A64Inst::FpCmp {
                size,
                signaling: false,
                rn: o.uv(ra),
                rm: Some(o.uv(rb)),
            });
        }
        // CSET preserves the compare flags. Other consumers of the same
        // predicate may reuse them until an instruction overwrites NZCV.
        if !self.is_o0
            && let Some(cc) = fcmp_single_cond(eff_pred)
        {
            self.live_flags_state = Some((res, cc, self.vc.insts.len()));
        }
        // After fcmp: unordered => NZCV = 0011.
        let two = |l: &mut Self, c1: Cond, c2: Cond| {
            let x = l.cset(c1);
            let y = l.cset(c2);
            let d = l.new_g();
            l.real(|o| A64Inst::logic(LogicOp::Orr, Size::W, o.dg(d), o.ug(x), o.ug(y)));
            d
        };
        let d = match eff_pred {
            FCmpPred::Oeq => self.cset(Cond::Eq),
            FCmpPred::One => two(self, Cond::Mi, Cond::Gt),
            FCmpPred::Olt => self.cset(Cond::Mi),
            FCmpPred::Ole => self.cset(Cond::Ls),
            FCmpPred::Ogt => self.cset(Cond::Gt),
            FCmpPred::Oge => self.cset(Cond::Ge),
            FCmpPred::Ord => self.cset(Cond::Vc),
            FCmpPred::Ueq => two(self, Cond::Eq, Cond::Vs),
            FCmpPred::Une => self.cset(Cond::Ne),
            FCmpPred::Ult => self.cset(Cond::Lt),
            FCmpPred::Ule => self.cset(Cond::Le),
            FCmpPred::Ugt => self.cset(Cond::Hi),
            FCmpPred::Uge => self.cset(Cond::Pl),
            FCmpPred::Uno => self.cset(Cond::Vs),
        };
        self.set1(res, d);
        Ok(())
    }

    pub(crate) fn lower_fpconv(&mut self, a: ValueId, res: ValueId) -> Result<(), CodegenError> {
        let from = fp_size(self.ty(a))?;
        let to = fp_size(self.ty(res))?;
        if from == to {
            return self.alias(res, a);
        }
        let ra = self.reg(a)?;
        let d = self.new_f();
        self.real(|o| A64Inst::FpCvt {
            from,
            to,
            rd: o.dv(d),
            rn: o.uv(ra),
        });
        self.set1(res, d);
        Ok(())
    }

    pub(crate) fn lower_int_to_fp(&mut self, signed: bool, a: ValueId, res: ValueId) -> Result<(), CodegenError> {
        if self.ty(a).is_vec() || self.ty(res).is_vec() {
            return self.lower_vec_int_to_fp(signed, a, res);
        }
        self.emit_int_conversion(signed, a, res, 0)
    }

    fn emit_int_conversion(&mut self, signed: bool, a: ValueId, res: ValueId, fbits: u8) -> Result<(), CodegenError> {
        let orig_size = fp_size(self.ty(res))?;
        let sty = self.ty(a);
        let bits = int_bits(sty).ok_or_else(|| CodegenError::unsupported(&format!("int-to-float from {sty}")))?;
        let size = if orig_size == FpSize::H {
            if bits > 32 { FpSize::D } else { FpSize::S }
        } else {
            orig_size
        };
        if bits > 64 {
            let h = match (signed, size) {
                (true, FpSize::D) => HelperId::Floattidf,
                (false, FpSize::D) => HelperId::Floatuntidf,
                (true, _) => HelperId::Floattisf,
                (false, _) => HelperId::Floatuntisf,
            };
            let r = self.regs(a)?;
            let sym = self.mi.helper(h);
            let d = self.call_helper(sym, vec![(r[0], crate::regs::px(0)), (r[1], crate::regs::px(1))], &[pv(0)])[0];
            let d = if orig_size == FpSize::H {
                self.fcvt_scalar(size, FpSize::H, d)
            } else {
                d
            };
            self.set1(res, d);
            return Ok(());
        }
        let ra = self.reg(a)?;
        let (src, isz) = if signed && bits < 32 {
            (self.sext_from(ra, bits), Size::X)
        } else {
            (ra, if bits <= 32 { Size::W } else { Size::X })
        };
        let d = self.new_f();
        self.real(|o| A64Inst::IntToFp {
            signed,
            fbits,
            int_size: isz,
            size,
            rd: o.dv(d),
            rn: o.ug(src),
        });
        let d = if orig_size == FpSize::H {
            self.fcvt_scalar(size, FpSize::H, d)
        } else {
            d
        };
        self.set1(res, d);
        Ok(())
    }

    /// `fcvtz{s,u}` saturate and map NaN to 0 (Rust `as` semantics) for 32/64-bit
    /// results; narrower results are clamped explicitly.
    pub(crate) fn lower_fp_to_int(&mut self, signed: bool, _sat: bool, a: ValueId, res: ValueId) -> Result<(), CodegenError> {
        if self.ty(a).is_vec() || self.ty(res).is_vec() {
            return self.lower_vec_fp_to_int(signed, a, res);
        }
        let orig_size = fp_size(self.ty(a))?;
        let dty = self.ty(res);
        let bits = int_bits(dty).ok_or_else(|| CodegenError::unsupported(&format!("float-to-int to {dty}")))?;
        let mut ra = self.reg(a)?;
        let size = if orig_size == FpSize::H {
            ra = self.fcvt_scalar(FpSize::H, FpSize::S, ra);
            FpSize::S
        } else {
            orig_size
        };
        if bits > 64 {
            return self.fp_to_i128_reg(signed, size, ra, res);
        }
        let op = if signed { FpToIntOp::Fcvtzs } else { FpToIntOp::Fcvtzu };
        let isz = if bits == 64 { Size::X } else { Size::W };
        let c = self.new_g();
        self.real(|o| A64Inst::FpToInt {
            op,
            size,
            int_size: isz,
            rd: o.dg(c),
            rn: o.uv(ra),
        });
        let r = if bits >= 32 {
            c
        } else if signed {
            // clamp to [-(2^(b-1)), 2^(b-1)-1] in 32-bit signed space.
            let max = (1u64 << (bits - 1)) - 1;
            let kmax = self.iconst(max);
            let kmin = self.iconst((-(1i64 << (bits - 1))) as u32 as u64);
            self.real(|o| A64Inst::cmp(Size::W, o.ug(c), o.ug(kmax)));
            let t = self.new_g();
            self.real(|o| A64Inst::csel(CondSelOp::Csel, Size::W, o.dg(t), o.ug(c), o.ug(kmax), Cond::Lt));
            self.real(|o| A64Inst::cmp(Size::W, o.ug(t), o.ug(kmin)));
            let u = self.new_g();
            self.real(|o| A64Inst::csel(CondSelOp::Csel, Size::W, o.dg(u), o.ug(t), o.ug(kmin), Cond::Gt));
            self.zext_from(u, bits)
        } else {
            let max = (1u64 << bits) - 1;
            let kmax = self.iconst(max);
            self.real(|o| A64Inst::cmp(Size::W, o.ug(c), o.ug(kmax)));
            let t = self.new_g();
            self.real(|o| A64Inst::csel(CondSelOp::Csel, Size::W, o.dg(t), o.ug(c), o.ug(kmax), Cond::Lo));
            t
        };
        self.set1(res, r);
        Ok(())
    }
}

impl Lower<'_> {
    /// Float -> `i128`/`u128` with Rust `as` semantics (saturating, NaN -> 0) via
    /// the compiler-rt `__fix*ti` helpers plus explicit range/NaN fix-ups.
    fn fp_to_i128_reg(&mut self, signed: bool, size: FpSize, x: wz_regalloc::VReg, res: ValueId) -> Result<(), CodegenError> {
        let h = match (signed, size) {
            (true, FpSize::D) => HelperId::Fixdfti,
            (false, FpSize::D) => HelperId::Fixunsdfti,
            (true, _) => HelperId::Fixsfti,
            (false, _) => HelperId::Fixunssfti,
        };
        let sym = self.mi.helper(h);
        let r = self.call_helper(sym, vec![(x, pv(0))], &[crate::regs::px(0), crate::regs::px(1)]);
        let (mut lo, mut hi) = (r[0], r[1]);
        // 2^127 (signed) / 2^128 (unsigned) as the source float type.
        let exp = if signed { 127 } else { 128 };
        let top_bits = if size == FpSize::S { ((127 + exp) as u64) << 23 } else { ((1023 + exp) as u64) << 52 };
        let top = self.fconst(size, top_bits);
        let (max_lo, max_hi) = if signed { (u64::MAX, i64::MAX as u64) } else { (u64::MAX, u64::MAX) };
        self.fcmp_raw(size, x, top);
        lo = self.csel_k(max_lo, lo, Cond::Ge);
        hi = self.csel_k(max_hi, hi, Cond::Ge);
        let bottom = if signed { self.fconst(size, (1u64 << if size == FpSize::S { 31 } else { 63 }) | top_bits) } else { self.fconst(size, 0) };
        let (min_lo, min_hi) = if signed { (0, 1u64 << 63) } else { (0, 0) };
        self.fcmp_raw(size, x, bottom);
        lo = self.csel_k(min_lo, lo, Cond::Mi);
        hi = self.csel_k(min_hi, hi, Cond::Mi);
        self.fcmp_raw(size, x, x);
        lo = self.csel_k(0, lo, Cond::Vs);
        hi = self.csel_k(0, hi, Cond::Vs);
        self.set(res, vec![lo, hi]);
        Ok(())
    }

    fn fcmp_raw(&mut self, size: FpSize, a: wz_regalloc::VReg, b: wz_regalloc::VReg) {
        self.real(|o| A64Inst::FpCmp {
            size,
            signaling: false,
            rn: o.uv(a),
            rm: Some(o.uv(b)),
        });
    }

    /// `cond ? k : r` (flags must be live).
    fn csel_k(&mut self, k: u64, r: wz_regalloc::VReg, cond: Cond) -> wz_regalloc::VReg {
        let kr = self.iconst(k);
        let d = self.new_g();
        self.real(|o| A64Inst::csel(CondSelOp::Csel, Size::X, o.dg(d), o.ug(kr), o.ug(r), cond));
        d
    }
}

fn isz_mask(s: Size) -> u64 {
    if s == Size::W { 0xffff_ffff } else { u64::MAX }
}

#[cfg(test)]
mod tests {
    use wz_ir::{FunctionBuilder, FunctionMeta, Module, Opcode, Signature, TypeId, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    use crate::ModuleCtx;
    use crate::enc::{A64Inst, BitfieldOp, FpSize, Size, SymRef};
    use crate::isel::{Lowered, ModuleInfo, lower_function_with_opt};
    use crate::vcode::MKind;

    #[test]
    fn exact_divisors_require_a_normal_binary_scale_and_inverse() {
        use super::exact_reciprocal;
        assert_eq!(exact_reciprocal(FpSize::H, 0x4000), None);
        for sign in [0, 1u64 << 63] {
            for exp in 0..=2047 {
                let bits = sign | (exp << 52);
                let inverse = exact_reciprocal(FpSize::D, bits);
                assert_eq!(inverse.is_some(), (1..2046).contains(&exp));
                assert_eq!(exact_reciprocal(FpSize::D, bits | 1), None);
                if let Some(y) = inverse {
                    let d = f64::from_bits(bits);
                    let r = f64::from_bits(y);
                    assert_eq!(d * r, 1.0);
                    for x in [0., -0., f64::from_bits(1), f64::MIN_POSITIVE, -1.125, f64::MAX, f64::INFINITY] {
                        assert_eq!((x / d).to_bits(), (x * r).to_bits());
                    }
                }
            }
        }
        for sign in [0, 1u32 << 31] {
            for exp in 0..=255 {
                let bits = sign | (exp << 23);
                let inverse = exact_reciprocal(FpSize::S, u64::from(bits));
                assert_eq!(inverse.is_some(), (1..254).contains(&exp));
                assert_eq!(exact_reciprocal(FpSize::S, u64::from(bits | 1)), None);
                if let Some(y) = inverse {
                    let d = f32::from_bits(bits);
                    let r = f32::from_bits(y as u32);
                    assert_eq!(d * r, 1.0);
                    for x in [0., -0., f32::from_bits(1), f32::MIN_POSITIVE, -1.125, f32::MAX, f32::INFINITY] {
                        assert_eq!((x / d).to_bits(), (x * r).to_bits());
                    }
                }
            }
        }
    }

    fn lower_sitofp(src: TypeId, dst: TypeId) -> Lowered {
        lower_scaled_cast(Opcode::SIToFP, src, dst, None, false)
    }

    fn lower_scaled_cast(op: Opcode, src: TypeId, dst: TypeId, divisor: Option<f64>, reuse: bool) -> Lowered {
        use wz_ir::InstFlags;
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(vec![src], vec![dst], CallingConv::Aapcs64);
        let fid = m.define_function("sitofp_test", sig, Some(FunctionMeta::new(target.features)));
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let x = f.params[0];
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            let cast = fb.cast(op, x, dst);
            let out = if let Some(divisor) = divisor {
                let k = if dst == TypeId::F64 { fb.const_f64(divisor) } else { fb.const_f32(divisor as f32) };
                let div = fb.binop(Opcode::FDiv, InstFlags::NONE, cast, k);
                if reuse { fb.binop(Opcode::FAdd, InstFlags::NONE, div, cast) } else { div }
            } else {
                cast
            };
            fb.ret(&[out]);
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

    #[test]
    fn fixed_point_conversion_requires_exact_scale_and_single_use() {
        use Opcode::{SIToFP, UIToFP};
        for (op, src, dst, divisor, reuse, expected) in [
            (SIToFP, TypeId::I64, TypeId::F64, 8., false, 3),
            (UIToFP, TypeId::I64, TypeId::F32, 2f64.powi(64), false, 64),
            (SIToFP, TypeId::I32, TypeId::F32, 2f64.powi(32), false, 32),
            (UIToFP, TypeId::I32, TypeId::F64, 2f64.powi(33), false, 0),
            (SIToFP, TypeId::I64, TypeId::F64, 2f64.powi(65), false, 0),
            (SIToFP, TypeId::I16, TypeId::F32, 16., false, 0),
            (SIToFP, TypeId::I64, TypeId::F64, -8., false, 0),
            (SIToFP, TypeId::I64, TypeId::F64, 3., false, 0),
            (SIToFP, TypeId::I64, TypeId::F64, 0.5, false, 0),
            (SIToFP, TypeId::I64, TypeId::F64, 8., true, 0),
        ] {
            let code = lower_scaled_cast(op, src, dst, Some(divisor), reuse);
            let scales: Vec<_> = code.vcode.insts.iter().filter_map(|i| match i.kind {
                MKind::Real(A64Inst::IntToFp { signed, fbits, .. }) => Some((signed, fbits)),
                _ => None,
            }).collect();
            assert_eq!(scales, [(op == SIToFP, expected)], "{src} -> {dst} / {divisor}");
            if expected != 0 {
                assert!(!code.vcode.insts.iter().any(|i| matches!(i.kind, MKind::Real(A64Inst::FpBinary { .. }))));
            }
        }
    }

    fn has_sbfm(l: &Lowered) -> bool {
        l.vcode.insts.iter().any(|vi| {
            matches!(
                vi.kind,
                MKind::Real(A64Inst::Bitfield {
                    op: BitfieldOp::Sbfm,
                    ..
                })
            )
        })
    }

    #[test]
    fn sitofp_i32_uses_scvtf_w_without_sxtw_and_narrow_ints_sign_extend() {
        let l32_d = lower_sitofp(TypeId::I32, TypeId::F64);
        assert!(
            l32_d.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::IntToFp {
                    signed: true,
                    int_size: Size::W,
                    size: FpSize::D,
                    ..
                })
            )),
            "expected scvtf d, w for signed i32 -> f64"
        );
        assert!(!has_sbfm(&l32_d), "signed i32 -> f64 must not emit sxtw");

        let l32_s = lower_sitofp(TypeId::I32, TypeId::F32);
        assert!(
            l32_s.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::IntToFp {
                    signed: true,
                    int_size: Size::W,
                    size: FpSize::S,
                    ..
                })
            )),
            "expected scvtf s, w for signed i32 -> f32"
        );
        assert!(!has_sbfm(&l32_s), "signed i32 -> f32 must not emit sxtw");

        for narrow in [TypeId::I16, TypeId::I8] {
            let l = lower_sitofp(narrow, TypeId::F64);
            assert!(
                has_sbfm(&l),
                "signed {narrow} -> f64 must still sign-extend before scvtf"
            );
            assert!(
                l.vcode.insts.iter().any(|vi| matches!(
                    vi.kind,
                    MKind::Real(A64Inst::IntToFp {
                        signed: true,
                        int_size: Size::X,
                        size: FpSize::D,
                        ..
                    })
                )),
                "signed {narrow} -> f64 should convert from sign-extended X register"
            );
        }
    }

    #[test]
    fn vec_fp_to_int_sat_lowers_to_neon_fcvtzs_fcvtzu() {
        use crate::enc::{VArr, VecUnOp};

        for (op, src, dst, want_op, want_arr) in [
            (Opcode::FPToSISat, TypeId::V128_F32, TypeId::V128_I32, VecUnOp::Fcvtzs, VArr::S4),
            (Opcode::FPToUISat, TypeId::V128_F32, TypeId::V128_I32, VecUnOp::Fcvtzu, VArr::S4),
            (Opcode::FPToSISat, TypeId::V128_F64, TypeId::V128_I64, VecUnOp::Fcvtzs, VArr::D2),
            (Opcode::FPToUISat, TypeId::V128_F64, TypeId::V128_I64, VecUnOp::Fcvtzu, VArr::D2),
        ] {
            let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
            let mut m = Module::new(target);
            let sig = Signature::new(vec![src], vec![dst], CallingConv::Aapcs64);
            let fid = m.define_function("vec_fptoint", sig, Some(FunctionMeta::new(target.features)));
            {
                let f = m.defined_func_mut(fid).unwrap();
                let bb = f.create_block();
                let x = f.params[0];
                let mut fb = FunctionBuilder::new(f);
                fb.switch_to_block(bb);
                let out = fb.cast(op, x, dst);
                fb.ret(&[out]);
            }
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
            let lowered = lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default)
                .expect("vector FPToSISat/FPToUISat should lower");
            assert!(
                lowered.vcode.insts.iter().any(|vi| matches!(
                    vi.kind,
                    MKind::Real(A64Inst::VecUnary { op: got_op, arr: got_arr, .. })
                        if got_op == want_op && got_arr == want_arr
                )),
                "expected {want_op:?}.{want_arr:?} for {op:?} {src} -> {dst}"
            );
        }
    }

    #[test]
    fn fdiv_strict_vs_pow2_vs_fast_math_arcp_precision_safety() {
        use wz_ir::InstFlags;
        use crate::enc::{FpBinOp, FpUnaryOp};

        let lower_fn = |build: &dyn Fn(&mut FunctionBuilder<'_>, wz_ir::ValueId, wz_ir::ValueId)| -> Lowered {
            let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
            let mut m = Module::new(target);
            let sig = Signature::new(vec![TypeId::F32, TypeId::F32], vec![TypeId::F32], CallingConv::Aapcs64);
            let fid = m.define_function("fp_test", sig, Some(FunctionMeta::new(target.features)));
            {
                let f = m.defined_func_mut(fid).unwrap();
                let bb = f.create_block();
                let (a, b) = (f.params[0], f.params[1]);
                let mut fb = FunctionBuilder::new(f);
                fb.switch_to_block(bb);
                build(&mut fb, a, b);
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
        };

        // 1. Strict `fdiv` (`FM_NONE`) MUST emit exact IEEE-754 `fdiv`, never `frecpe`.
        let strict_div = lower_fn(&|fb, a, b| {
            let r = fb.binop(Opcode::FDiv, InstFlags::NONE, a, b);
            fb.ret(&[r]);
        });
        assert!(strict_div.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::Real(A64Inst::FpBinary { op: FpBinOp::Fdiv, .. })
        )));
        assert!(!strict_div.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::Real(A64Inst::FpUnary { op: FpUnaryOp::Frecpe, .. })
        )));

        // 2. Strict `fdiv(a, 4.0)` (exact power-of-2) lowers to exact `fmul(a, 0.25)`.
        let pow2_div = lower_fn(&|fb, a, _b| {
            let k4 = fb.const_f32(4.0);
            let r = fb.binop(Opcode::FDiv, InstFlags::NONE, a, k4);
            fb.ret(&[r]);
        });
        assert!(pow2_div.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::Real(A64Inst::FpBinary { op: FpBinOp::Fmul, .. })
        )));
        assert!(!pow2_div.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::Real(A64Inst::FpBinary { op: FpBinOp::Fdiv, .. })
        )));

        // 3. Fast-math `FM_ARCP` `fdiv(1.0, b)` emits `frecpe` + `frecps`.
        let fast_div = lower_fn(&|fb, _a, b| {
            let k1 = fb.const_f32(1.0);
            let r = fb.binop(Opcode::FDiv, InstFlags::FM_ARCP, k1, b);
            fb.ret(&[r]);
        });
        assert!(fast_div.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::Real(A64Inst::FpUnary { op: FpUnaryOp::Frecpe, .. })
        )));
        assert!(fast_div.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::Real(A64Inst::FpBinary { op: FpBinOp::Frecps, .. })
        )));

        // 4. Fast-math `FM_ARCP` `fdiv(1.0, fsqrt(a))` emits `frsqrte` + `frsqrts` and fuses `fsqrt`.
        let fast_rsqrt = lower_fn(&|fb, a, _b| {
            let k1 = fb.const_f32(1.0);
            let sq = fb.unop(Opcode::FSqrt, InstFlags::NONE, a);
            let r = fb.binop(Opcode::FDiv, InstFlags::FM_ARCP, k1, sq);
            fb.ret(&[r]);
        });
        assert!(fast_rsqrt.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::Real(A64Inst::FpUnary { op: FpUnaryOp::Frsqrte, .. })
        )));
        assert!(fast_rsqrt.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::Real(A64Inst::FpBinary { op: FpBinOp::Frsqrts, .. })
        )));
        assert!(!fast_rsqrt.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::Real(A64Inst::FpUnary { op: FpUnaryOp::Fsqrt, .. })
        )));
    }
}

