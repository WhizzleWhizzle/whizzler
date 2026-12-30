//! Shorter forms of integer arithmetic and compares whose constants do not fit an immediate.
use wz_ir::ICmpPred;

use super::int::{addsub_imm, sz};
use super::*;

impl Lower<'_> {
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
