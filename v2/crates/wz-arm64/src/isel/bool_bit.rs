//! Tests and compares single bits of a word without going through the condition flags.
//!
//! `flag != ((word >> 15) & 1 != 0)` needs one `eor flag, word, lsr #15` and a `tbz`/`tbnz` on
//! bit 0. The test of the bit on its own is a field extract instead of `tst` and `cset`, which
//! also lets dead code elimination drop it once the branch reads the word directly.
use super::*;

/// One bit of a register, possibly inverted.
struct WordBit {
    src: ValueId,
    bit: u8,
    inverted: bool,
}

impl Lower<'_> {
    /// Lowers a single-use scalar `ICmp` that tests one bit of its operand as a field extract.
    pub(crate) fn try_lower_bit_test_value(
        &mut self,
        inst: &Inst,
    ) -> Result<bool, CodegenError> {
        if self.is_o0 || self.use_count(inst.result) != 1 {
            return Ok(false);
        }
        let Some((src, bit, nonzero, _)) = self.match_branch_bit_test(self.cur_ir(), inst) else {
            return Ok(false);
        };
        if !self.is_in_register(src) {
            return Ok(false);
        }
        let size = self.word_size(src);
        let word = self.reg(src)?;
        let field = self.new_g();
        self.real(|o| A64Inst::ubfx(size, o.dg(field), o.ug(word), bit, 1));
        let result = if nonzero {
            field
        } else {
            let flipped = self.new_g();
            self.real(|o| {
                let (rd, rn) = (o.dg(flipped), o.ug(field));
                A64Inst::logic_imm(LogicImmOp::Eor, Size::W, rd, rn, 1).unwrap()
            });
            flipped
        };
        self.set1(inst.result, result);
        Ok(true)
    }

    /// An unsigned comparison at the midpoint of the range tests just the top bit.
    fn unsigned_sign_bit(&self, pred: wz_ir::ICmpPred, a: ValueId, b: ValueId) -> Option<WordBit> {
        use wz_ir::ICmpPred::{Uge, Ugt, Ule, Ult};

        let (src, bound, pred) = if let Some(c) = self.ir_const_int(b) {
            (a, c, pred)
        } else {
            (b, self.ir_const_int(a)?, int::swap_pred(pred))
        };
        let bits = self.ty(src).int_bits()?;
        if !(2..=64).contains(&bits) || !self.is_in_register(src) {
            return None;
        }
        let bit = bits - 1;
        let half = 1u128 << bit;
        let inverted = match pred {
            Ugt | Ule if bound == half - 1 => pred == Ule,
            Uge | Ult if bound == half => pred == Ult,
            _ => return None,
        };
        Some(WordBit { src, bit, inverted })
    }

    /// Lowers a branch on an unsigned midpoint comparison or a boolean compared to a bit.
    pub(crate) fn try_lower_bool_bit_branch(
        &mut self,
        def: &Inst,
        taken: MBlock,
        not_taken: MBlock,
    ) -> Result<bool, CodegenError> {
        use wz_ir::ICmpPred::{Uge, Ugt, Ule, Ult};

        if self.is_o0 {
            return Ok(false);
        }
        let &[a, b] = self.f.inst_raw_operands(def) else {
            return Ok(false);
        };
        let (a, b) = (ValueId::new(a), ValueId::new(b));
        let branch_if_different = match def.op {
            Opcode::Xor => true,
            Opcode::ICmp => match wz_ir::ICmpPred::from_u16(def.aux) {
                Some(wz_ir::ICmpPred::Ne) => true,
                Some(wz_ir::ICmpPred::Eq) => false,
                Some(pred @ (Uge | Ugt | Ule | Ult)) => {
                    let Some(word) = self.unsigned_sign_bit(pred, a, b) else {
                        return Ok(false);
                    };
                    let mut o = OpList::default();
                    o.ug(self.reg(word.src)?);
                    self.emit(
                        MKind::BrBit {
                            bit: word.bit,
                            nonzero: !word.inverted,
                            taken,
                            not_taken,
                        },
                        o,
                    );
                    return Ok(true);
                }
                _ => return Ok(false),
            },
            _ => return Ok(false),
        };
        if self.ty(a) != TypeId::I1 || self.ty(b) != TypeId::I1 {
            return Ok(false);
        }
        let Some((flag, word)) = [(a, b), (b, a)].into_iter().find_map(|(flag, tested)| {
            if !self.is_in_register(flag) {
                return None;
            }
            self.word_bit(tested).map(|word| (flag, word))
        }) else {
            return Ok(false);
        };
        let size = self.word_size(word.src);
        let (flag, src) = (self.reg(flag)?, self.reg(word.src)?);
        let different = self.new_g();
        self.real(|o| A64Inst::LogicalShifted {
            op: LogicOp::Eor,
            size,
            rd: o.dg(different),
            rn: o.ug(flag),
            rm: o.ug(src),
            shift: crate::enc::Shift::Lsr,
            amount: word.bit,
        });
        let mut o = OpList::default();
        o.ug(different);
        self.emit(
            MKind::BrBit {
                bit: 0,
                nonzero: branch_if_different != word.inverted,
                taken,
                not_taken,
            },
            o,
        );
        Ok(true)
    }

    /// Lowers a branch on `cond` as [`Self::try_lower_bool_bit_branch`] if nothing else reads it.
    pub(crate) fn try_lower_condition_bit_branch(
        &mut self,
        cond: ValueId,
        taken: MBlock,
        not_taken: MBlock,
    ) -> Result<bool, CodegenError> {
        if self.use_count(cond) != 1 || !self.in_block(cond, self.cur_ir()) {
            return Ok(false);
        }
        match self.def_inst(cond) {
            Some(def) => self.try_lower_bool_bit_branch(def, taken, not_taken),
            None => Ok(false),
        }
    }

    /// The word and bit that a single-use `i1` reads, with shifts and masks looked through.
    fn word_bit(&self, tested: ValueId) -> Option<WordBit> {
        if self.use_count(tested) != 1 || self.is_fused(tested) {
            return None;
        }
        let def = self.def_inst(tested)?;
        let (mut src, mut bit, nonzero) = match def.op {
            Opcode::ICmp => {
                let (src, bit, nonzero, _) = self.match_branch_bit_test(self.cur_ir(), def)?;
                (src, bit, nonzero)
            }
            Opcode::Trunc => (ValueId::new(self.f.inst_raw_operands(def)[0]), 0, true),
            _ => return None,
        };
        if self.ty(src) == TypeId::I1 || !self.is_in_register(src) {
            return None;
        }
        while let Some((inner, inner_bit)) = self.bit_before(src, bit) {
            (src, bit) = (inner, inner_bit);
        }
        Some(WordBit {
            src,
            bit,
            inverted: !nonzero,
        })
    }

    /// Where bit `bit` of a constant right shift or mask comes from.
    fn bit_before(&self, value: ValueId, bit: u8) -> Option<(ValueId, u8)> {
        let bits = int_bits(self.ty(value))?;
        let def = self.def_inst(value)?;
        let &[a, b] = self.f.inst_raw_operands(def) else {
            return None;
        };
        let inner = ValueId::new(a);
        let constant = self.ir_const_int(ValueId::new(b))?;
        let from = match def.op {
            Opcode::LShr | Opcode::AShr if constant < u128::from(bits - bit) => {
                bit + constant as u8
            }
            Opcode::And if constant >> bit & 1 == 1 => bit,
            _ => return None,
        };
        self.is_in_register(inner).then_some((inner, from))
    }

    /// Whether `value` is a scalar integer of at most 64 bits already held in one register.
    fn is_in_register(&self, value: ValueId) -> bool {
        let ty = self.ty(value);
        !ty.is_vec()
            && int_bits(ty).is_some_and(|bits| (1..=64).contains(&bits))
            && !self.is_fused(value)
            && self.ir_const_int(value).is_none()
            && matches!(self.vals.get(value.index()), Some(ValState::Reg1(_)))
    }

    fn word_size(&self, value: ValueId) -> Size {
        match int_bits(self.ty(value)) {
            Some(33..) => Size::X,
            _ => Size::W,
        }
    }
}

#[cfg(test)]
#[path = "bool_bit_tests.rs"]
mod tests;
