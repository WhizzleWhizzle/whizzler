//! Shorter forms of integer arithmetic and compares whose constants do not fit an immediate.
use wz_ir::ICmpPred;

use super::int::{addsub_imm, dp1, sz};
use super::*;
use crate::enc::DataProc1Op;

impl Lower<'_> {
    /// Lowers `Ctz` or `Clz` on a 4-bit-per-lane `shrn.8b; fmov x` `v16i8` movemask:
    /// - `Ctz`: `rbit x; clz x; lsr #2` (plus zero-mask `csel` fixup for `i32`/`i64`).
    /// - `Clz`: `clz x; lsr #2` (plus `+16`/`+48` for `i32`/`i64`; exact for ALL masks including 0!).
    pub(super) fn try_lower_shrn_ctz_clz(
        &mut self,
        op: Opcode,
        bits: u8,
        a: ValueId,
        res: ValueId,
    ) -> Result<bool, CodegenError> {
        let shrn_x = if let Some((_, vmask)) = self.match_shrn_movemask(self.cur_ir(), a) {
            Some(self.emit_shrn_movemask_x(vmask)?)
        } else if self.is_shrn_movemask_val(a) {
            Some(self.reg(a)?)
        } else {
            None
        };
        let Some(x) = shrn_x else {
            return Ok(false);
        };
        if op == Opcode::Clz {
            let cz = self.rr(|d, s| dp1(DataProc1Op::Clz, Size::X, d, s), x);
            let idx = self.rr(|d, s| A64Inst::lsr_imm(Size::X, d, s, 2), cz);
            let out = if bits > 16 {
                let bias = u16::from(bits - 16);
                self.rr(|d, s| A64Inst::add_imm(AddSubOp::Add, Size::X, d, s, bias), idx)
            } else {
                idx
            };
            self.set1(res, out);
            return Ok(true);
        }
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
        self.set1(res, fixed);
        Ok(true)
    }

    /// Returns `true` when subword `And(a, c)` cannot encode `c` directly as a 32-bit logical
    /// immediate, but `c | upper_ones` (`!mask64(bits) & u32::MAX`) IS encodable (e.g. `u8 & 0xdf`
    /// → `and wD, wN, #0xffffffdf`).
    pub(super) fn subword_and_ext_imm(bits: u8, c: u128) -> Option<u64> {
        if bits >= 32 || c > u128::from(mask64(bits)) {
            return None;
        }
        let c32 = c as u64 & 0xffff_ffff;
        if crate::enc::encode_bitmask(c32, Size::W).is_some() {
            return None;
        }
        let ext = c32 | (!mask64(bits) & 0xffff_ffff);
        crate::enc::encode_bitmask(ext, Size::W).map(|_| ext)
    }

    /// Whether a subword `And(_, c)` clears upper bits in hardware (so its input may stay
    /// `low_bits_only`). False when we want the zero-extended input for `subword_and_ext_imm`.
    pub(super) fn subword_and_clears_high(bits: u8, c: u128) -> bool {
        c <= u128::from(mask64(bits)) && Self::subword_and_ext_imm(bits, c).is_none()
    }

    /// Emits `and wD, wN, #(c | upper_ones)` for subword `And` when `a` is already zero-extended
    /// (or only low bits of `res` are observed).
    pub(super) fn try_subword_and_ext_imm(
        &mut self,
        bits: u8,
        a_val: ValueId,
        a: VReg,
        b: ValueId,
        res: ValueId,
    ) -> Option<VReg> {
        let c = self.const_int(b)?;
        let ext = Self::subword_and_ext_imm(bits, c)?;
        if self.is_low_bits_only(a_val) && !self.is_low_bits_only(res) {
            return None;
        }
        let inst = A64Inst::logic_imm(LogicImmOp::And, Size::W, Gpr::new(0), Gpr::new(1), ext)?;
        let d = self.new_g();
        let mut o = crate::vcode::OpList::default();
        o.dg(d);
        o.ug(a);
        self.emit(crate::vcode::MKind::Real(inst), o);
        Some(d)
    }

    /// Whether `a + b` equals `a | b` because `a` is masked clear of the constant `b`, and only
    /// the logical form can hold `b` as an immediate.
    pub(super) fn is_carry_free_logic_imm(&self, a: ValueId, b: ValueId, size: Size) -> bool {
        let Some(c) = self.const_int(b) else {
            return false;
        };
        let bits = if size == Size::W { u64::from(u32::MAX) } else { u64::MAX };
        let c = c as u64 & bits;
        if addsub_imm(c).is_some()
            || addsub_imm(c.wrapping_neg() & bits).is_some()
            || crate::enc::BitmaskImm::new(c, size).is_none()
        {
            return false;
        }
        let Some(masked) = self.def_inst(a) else {
            return false;
        };
        masked.op == Opcode::And
            && self
                .f
                .inst_raw_operands(masked)
                .iter()
                .filter_map(|&v| self.const_int(ValueId::new(v)))
                .any(|mask| mask as u64 & c == 0)
    }

    /// Compares `x - low <u count` as `x - (low + count) >=u -count` when `low` needs a register of
    /// its own and `low + count` is an immediate, as for a range of tags that ends at `0x8000`.
    pub(super) fn offset_range_flags(
        &mut self,
        bb: BlockId,
        pred: ICmpPred,
        offset: ValueId,
        count: ValueId,
        bits: u8,
    ) -> Result<Option<Cond>, CodegenError> {
        if self.is_o0
            || !matches!(pred, ICmpPred::Ult | ICmpPred::Uge)
            || !matches!(bits, 32 | 64)
            || !self.is_single_use_in_block(offset, bb)
        {
            return Ok(None);
        }
        let width_mask = if bits == 32 { u64::from(u32::MAX) } else { u64::MAX };
        let Some(count) = self.const_int(count).filter(|count| (1..4096).contains(count)) else {
            return Ok(None);
        };
        let Some(def) = self.def_inst(offset) else {
            return Ok(None);
        };
        let ops = self.f.inst_raw_operands(def);
        if ops.len() != 2 || !matches!(def.op, Opcode::Sub | Opcode::Add) {
            return Ok(None);
        }
        let (source, amount) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        let Some(amount) = self.ir_const_int(amount) else {
            return Ok(None);
        };
        let low = if def.op == Opcode::Sub { amount as u64 } else { (amount as u64).wrapping_neg() };
        let low = low & width_mask;
        let end = low.wrapping_add(count as u64) & width_mask;
        let Some((imm12, shift12)) = addsub_imm(end) else {
            return Ok(None);
        };
        if self.is_fused(source)
            || addsub_imm(low).is_some()
            || addsub_imm(low.wrapping_neg() & width_mask).is_some()
        {
            return Ok(None);
        }
        let size = sz(bits);
        let source = self.reg(source)?;
        let shifted = self.new_g();
        self.real(|o| A64Inst::AddSubImm {
            op: AddSubOp::Sub,
            size,
            rd: o.dg(shifted),
            rn: o.ug(source),
            imm12,
            lsl12: shift12,
        });
        self.real(|o| A64Inst::cmn_imm(size, o.ug(shifted), count as u16));
        Ok(Some(if pred == ICmpPred::Ult { Cond::Hs } else { Cond::Lo }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{FunctionBuilder, FunctionMeta, InstFlags, Signature};
    use wz_target::{CallingConv, TargetSpec};

    #[test]
    fn subword_and_ext_imm_encodes_ascii_case_mask_0xdf() {
        // `0xdf` cannot encode directly in 32-bit logical immediate, but `0xffffffdf` CAN!
        assert_eq!(crate::enc::encode_bitmask(0xdf, Size::W), None);
        assert_eq!(Lower::subword_and_ext_imm(8, 0xdf), Some(0xffff_ffdf));
        assert!(!Lower::subword_and_clears_high(8, 0xdf));
        // `0x0f` encodes directly so it stays direct and clears high bits.
        assert_eq!(Lower::subword_and_ext_imm(8, 0x0f), None);
        assert!(Lower::subword_and_clears_high(8, 0x0f));
        // `0xffdf` on i16 (two runs of ones in 32-bit) -> `0xffff_ffdf`.
        assert_eq!(Lower::subword_and_ext_imm(16, 0xffdf), Some(0xffff_ffdf));
    }

    #[test]
    fn shrn_movemask_clz_lowers_without_rbit_or_csel() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let is_shrn_8b_4 = |w: u32| (w & 0xFFFF_FC00) == 0x0F0C_8400;
        let is_clz_x = |w: u32| (w & 0xFFFF_FC00) == 0xDAC0_1000;
        let is_rbit_x = |w: u32| (w & 0xFFFF_FC00) == 0xDAC0_0000;
        let is_lsr_x_2 = |w: u32| (w & 0xFFFF_FC00) == 0xD342_FC00;
        let is_addp_16b = |w: u32| (w & 0xFFE0_FC00) == 0x4E20_BC00;
        let is_csel_x_eq = |w: u32| (w & 0xFFE0_FC00) == 0x9A80_0000;

        for (name, clz_ty) in [
            ("shrn_clz_i16", TypeId::I16),
            ("shrn_clz_i32", TypeId::I32),
            ("shrn_clz_i64", TypeId::I64),
        ] {
            let mut m = Module::new(target);
            let fid = m.define_function(
                name,
                Signature::new(
                    vec![TypeId::V128_I8, TypeId::V128_I8],
                    vec![clz_ty],
                    CallingConv::Aapcs64,
                ),
                Some(FunctionMeta::new(target.features)),
            );
            {
                let f = m.defined_func_mut(fid).unwrap();
                let [entry, hit, miss] = [f.create_block(), f.create_block(), f.create_block()];
                let (v0, v1) = (f.params[0], f.params[1]);
                let mut fb = FunctionBuilder::new(f);
                fb.switch_to_block(entry);
                let cmp = fb.icmp(ICmpPred::Eq, v0, v1);
                let mm = fb.vec_movemask(cmp, TypeId::I16);
                let zero = fb.const_int(TypeId::I16, 0);
                let nz = fb.icmp(ICmpPred::Ne, mm, zero);
                fb.branch(nz, hit, miss);

                fb.switch_to_block(hit);
                let arg = if clz_ty == TypeId::I16 {
                    mm
                } else {
                    fb.cast(Opcode::ZExt, mm, clz_ty)
                };
                let lz = fb.unop(Opcode::Clz, InstFlags::NONE, arg);
                fb.ret(&[lz]);

                fb.switch_to_block(miss);
                let sentinel = fb.const_int(clz_ty, 99);
                fb.ret(&[sentinel]);
            }
            let (_, ws) = super::super::tests::compile_and_lower(&m);
            assert!(ws.iter().any(|&w| is_shrn_8b_4(w)), "{name}: missing shrn.8b #4: {ws:#x?}");
            assert!(ws.iter().any(|&w| is_clz_x(w)), "{name}: missing clz x: {ws:#x?}");
            assert!(ws.iter().any(|&w| is_lsr_x_2(w)), "{name}: missing lsr x, #2: {ws:#x?}");
            assert!(!ws.iter().any(|&w| is_rbit_x(w)), "{name}: unexpected rbit x: {ws:#x?}");
            assert!(!ws.iter().any(|&w| is_addp_16b(w)), "{name}: unexpected addp.16b: {ws:#x?}");
            assert!(!ws.iter().any(|&w| is_csel_x_eq(w)), "{name}: unexpected csel fixup: {ws:#x?}");
        }
    }
}
