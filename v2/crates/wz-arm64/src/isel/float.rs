//! Scalar `f32`/`f64` lowering (arith, compares, conversions).

use wz_ir::{FCmpPred, Opcode, TypeId, ValueId};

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

impl Lower<'_> {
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
        let cond = fcmp_single_cond(pred)
            .ok_or_else(|| CodegenError::new("wz-arm64: non-single-cond fcmp".into()))?;
        let orig_size = fp_size(self.ty(a))?;
        let mut ra = self.reg(a)?;
        let mut rb = self.reg(b)?;
        let size = if orig_size == FpSize::H {
            ra = self.fcvt_scalar(FpSize::H, FpSize::S, ra);
            rb = self.fcvt_scalar(FpSize::H, FpSize::S, rb);
            FpSize::S
        } else {
            orig_size
        };
        self.real(|o| A64Inst::FpCmp {
            size,
            signaling: false,
            rn: o.uv(ra),
            rm: Some(o.uv(rb)),
        });
        Ok(cond)
    }
    pub(crate) fn lower_fbinop(&mut self, op: Opcode, a: ValueId, b: ValueId, res: ValueId) -> Result<(), CodegenError> {
        if self.ty(a).is_vec() {
            return self.lower_vec_fbinop(op, a, b, res);
        }
        let orig_size = fp_size(self.ty(a))?;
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
        let mut ra = self.reg(a)?;
        let mut rb = self.reg(b)?;
        let size = if orig_size == FpSize::H {
            ra = self.fcvt_scalar(FpSize::H, FpSize::S, ra);
            rb = self.fcvt_scalar(FpSize::H, FpSize::S, rb);
            FpSize::S
        } else {
            orig_size
        };
        self.real(|o| A64Inst::FpCmp {
            size,
            signaling: false,
            rn: o.uv(ra),
            rm: Some(o.uv(rb)),
        });
        // After fcmp: unordered => NZCV = 0011.
        let two = |l: &mut Self, c1: Cond, c2: Cond| {
            let x = l.cset(c1);
            let y = l.cset(c2);
            let d = l.new_g();
            l.real(|o| A64Inst::logic(LogicOp::Orr, Size::W, o.dg(d), o.ug(x), o.ug(y)));
            d
        };
        let d = match pred {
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

    fn lower_sitofp(src: TypeId, dst: TypeId) -> Lowered {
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
            let out = fb.cast(Opcode::SIToFP, x, dst);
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
}

