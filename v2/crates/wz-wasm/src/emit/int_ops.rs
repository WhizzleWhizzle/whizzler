//! Integer arithmetic (`i8`..`i128`), overflow/carry ops, bitwise & bit-manipulation
//! ops, shifts/rotates, and `ICmp` lowering for `wz-wasm`.

use wz_ir::{ICmpPred, Inst, InstFlags, Opcode, TypeId, ValueId};

use crate::WasmError;
use crate::encode::{ValType, WasmOp};

use super::{FuncEmitter, OverflowKind, ShiftKind};

impl<'a> FuncEmitter<'a> {
    pub(super) fn emit_int_binop(&mut self, inst: &Inst, ty: TypeId, depth: usize) -> Result<(), WasmError> {
        let ops = self.func.inst_raw_operands(inst);
        let a = ValueId::new(ops[0]);
        let b = ValueId::new(ops[1]);
        match ty {
            TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 => {
                self.emit_val(a, depth)?;
                self.emit_val(b, depth)?;
                let op = match inst.op {
                    Opcode::Add => WasmOp::I32Add,
                    Opcode::Sub => WasmOp::I32Sub,
                    Opcode::Mul => WasmOp::I32Mul,
                    _ => unreachable!(),
                };
                self.ops.push(op);
                self.mask_subword_i32(ty);
                Ok(())
            }
            TypeId::I64 => {
                self.emit_val(a, depth)?;
                self.emit_val(b, depth)?;
                let op = match inst.op {
                    Opcode::Add => WasmOp::I64Add,
                    Opcode::Sub => WasmOp::I64Sub,
                    Opcode::Mul => WasmOp::I64Mul,
                    _ => unreachable!(),
                };
                self.ops.push(op);
                Ok(())
            }
            TypeId::I128 => {
                let (alo, ahi) = self.emit_val_lo_hi(a)?;
                let (blo, bhi) = self.emit_val_lo_hi(b)?;
                match inst.op {
                    Opcode::Add => {
                        let rlo = self.alloc_local(ValType::I64);
                        self.ops.push(WasmOp::LocalGet(alo));
                        self.ops.push(WasmOp::LocalGet(blo));
                        self.ops.push(WasmOp::I64Add);
                        self.ops.push(WasmOp::LocalTee(rlo));
                        // Push hi: ahi + bhi + (rlo <u alo)
                        self.ops.push(WasmOp::LocalGet(ahi));
                        self.ops.push(WasmOp::LocalGet(bhi));
                        self.ops.push(WasmOp::I64Add);
                        self.ops.push(WasmOp::LocalGet(rlo));
                        self.ops.push(WasmOp::LocalGet(alo));
                        self.ops.push(WasmOp::I64LtU);
                        self.ops.push(WasmOp::I64ExtendI32U);
                        self.ops.push(WasmOp::I64Add);
                    }
                    Opcode::Sub => {
                        self.ops.push(WasmOp::LocalGet(alo));
                        self.ops.push(WasmOp::LocalGet(blo));
                        self.ops.push(WasmOp::I64Sub);
                        self.ops.push(WasmOp::LocalGet(ahi));
                        self.ops.push(WasmOp::LocalGet(bhi));
                        self.ops.push(WasmOp::I64Sub);
                        self.ops.push(WasmOp::LocalGet(alo));
                        self.ops.push(WasmOp::LocalGet(blo));
                        self.ops.push(WasmOp::I64LtU);
                        self.ops.push(WasmOp::I64ExtendI32U);
                        self.ops.push(WasmOp::I64Sub);
                    }
                    Opcode::Mul => {
                        self.emit_i128_mul(alo, ahi, blo, bhi);
                    }
                    _ => unreachable!(),
                }
                Ok(())
            }
            _ => Err(WasmError::Unsupported(format!(
                "int binop `{}` on `{ty}`",
                inst.op
            ))),
        }
    }

    pub(super) fn emit_i128_mul(&mut self, alo: u32, ahi: u32, blo: u32, bhi: u32) {
        let a0 = self.alloc_local(ValType::I64);
        let a1 = self.alloc_local(ValType::I64);
        let b0 = self.alloc_local(ValType::I64);
        let b1 = self.alloc_local(ValType::I64);
        let p00 = self.alloc_local(ValType::I64);
        let p01 = self.alloc_local(ValType::I64);
        let p10 = self.alloc_local(ValType::I64);
        let mid = self.alloc_local(ValType::I64);

        let mask32 = 0xFFFF_FFFFi64;
        // a0 = alo & 0xffffffff, a1 = alo >> 32
        self.ops.push(WasmOp::LocalGet(alo));
        self.ops.push(WasmOp::I64Const(mask32));
        self.ops.push(WasmOp::I64And);
        self.ops.push(WasmOp::LocalSet(a0));

        self.ops.push(WasmOp::LocalGet(alo));
        self.ops.push(WasmOp::I64Const(32));
        self.ops.push(WasmOp::I64ShrU);
        self.ops.push(WasmOp::LocalSet(a1));

        // b0 = blo & 0xffffffff, b1 = blo >> 32
        self.ops.push(WasmOp::LocalGet(blo));
        self.ops.push(WasmOp::I64Const(mask32));
        self.ops.push(WasmOp::I64And);
        self.ops.push(WasmOp::LocalSet(b0));

        self.ops.push(WasmOp::LocalGet(blo));
        self.ops.push(WasmOp::I64Const(32));
        self.ops.push(WasmOp::I64ShrU);
        self.ops.push(WasmOp::LocalSet(b1));

        // p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0
        self.ops.push(WasmOp::LocalGet(a0));
        self.ops.push(WasmOp::LocalGet(b0));
        self.ops.push(WasmOp::I64Mul);
        self.ops.push(WasmOp::LocalSet(p00));

        self.ops.push(WasmOp::LocalGet(a0));
        self.ops.push(WasmOp::LocalGet(b1));
        self.ops.push(WasmOp::I64Mul);
        self.ops.push(WasmOp::LocalSet(p01));

        self.ops.push(WasmOp::LocalGet(a1));
        self.ops.push(WasmOp::LocalGet(b0));
        self.ops.push(WasmOp::I64Mul);
        self.ops.push(WasmOp::LocalSet(p10));

        // mid = (p00 >> 32) + (p01 & mask32) + (p10 & mask32)
        self.ops.push(WasmOp::LocalGet(p00));
        self.ops.push(WasmOp::I64Const(32));
        self.ops.push(WasmOp::I64ShrU);
        self.ops.push(WasmOp::LocalGet(p01));
        self.ops.push(WasmOp::I64Const(mask32));
        self.ops.push(WasmOp::I64And);
        self.ops.push(WasmOp::I64Add);
        self.ops.push(WasmOp::LocalGet(p10));
        self.ops.push(WasmOp::I64Const(mask32));
        self.ops.push(WasmOp::I64And);
        self.ops.push(WasmOp::I64Add);
        self.ops.push(WasmOp::LocalSet(mid));

        // Result lo = alo * blo
        self.ops.push(WasmOp::LocalGet(alo));
        self.ops.push(WasmOp::LocalGet(blo));
        self.ops.push(WasmOp::I64Mul);

        // Result hi = a1*b1 + (p01 >> 32) + (p10 >> 32) + (mid >> 32) + alo*bhi + ahi*blo
        self.ops.push(WasmOp::LocalGet(a1));
        self.ops.push(WasmOp::LocalGet(b1));
        self.ops.push(WasmOp::I64Mul);
        self.ops.push(WasmOp::LocalGet(p01));
        self.ops.push(WasmOp::I64Const(32));
        self.ops.push(WasmOp::I64ShrU);
        self.ops.push(WasmOp::I64Add);
        self.ops.push(WasmOp::LocalGet(p10));
        self.ops.push(WasmOp::I64Const(32));
        self.ops.push(WasmOp::I64ShrU);
        self.ops.push(WasmOp::I64Add);
        self.ops.push(WasmOp::LocalGet(mid));
        self.ops.push(WasmOp::I64Const(32));
        self.ops.push(WasmOp::I64ShrU);
        self.ops.push(WasmOp::I64Add);
        self.ops.push(WasmOp::LocalGet(alo));
        self.ops.push(WasmOp::LocalGet(bhi));
        self.ops.push(WasmOp::I64Mul);
        self.ops.push(WasmOp::I64Add);
        self.ops.push(WasmOp::LocalGet(ahi));
        self.ops.push(WasmOp::LocalGet(blo));
        self.ops.push(WasmOp::I64Mul);
        self.ops.push(WasmOp::I64Add);
    }

    pub(super) fn emit_neg(&mut self, a: ValueId, ty: TypeId, depth: usize) -> Result<(), WasmError> {
        match ty {
            TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 => {
                self.ops.push(WasmOp::I32Const(0));
                self.emit_val(a, depth)?;
                self.ops.push(WasmOp::I32Sub);
                self.mask_subword_i32(ty);
                Ok(())
            }
            TypeId::I64 => {
                self.ops.push(WasmOp::I64Const(0));
                self.emit_val(a, depth)?;
                self.ops.push(WasmOp::I64Sub);
                Ok(())
            }
            TypeId::I128 => {
                let (alo, ahi) = self.emit_val_lo_hi(a)?;
                // lo = 0 - alo
                self.ops.push(WasmOp::I64Const(0));
                self.ops.push(WasmOp::LocalGet(alo));
                self.ops.push(WasmOp::I64Sub);
                // hi = 0 - ahi - (alo != 0)
                self.ops.push(WasmOp::I64Const(0));
                self.ops.push(WasmOp::LocalGet(ahi));
                self.ops.push(WasmOp::I64Sub);
                self.ops.push(WasmOp::LocalGet(alo));
                self.ops.push(WasmOp::I64Const(0));
                self.ops.push(WasmOp::I64Ne);
                self.ops.push(WasmOp::I64ExtendI32U);
                self.ops.push(WasmOp::I64Sub);
                Ok(())
            }
            _ => Err(WasmError::Unsupported(format!("Neg on `{ty}`"))),
        }
    }

    pub(super) fn emit_div_rem(
        &mut self,
        inst: &Inst,
        ty: TypeId,
        signed: bool,
        is_rem: bool,
        depth: usize,
    ) -> Result<(), WasmError> {
        let ops = self.func.inst_raw_operands(inst);
        let a = ValueId::new(ops[0]);
        let b = ValueId::new(ops[1]);
        match ty {
            TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 => {
                if signed {
                    self.emit_int_signed(a, ty, depth)?;
                    self.emit_int_signed(b, ty, depth)?;
                    self.ops
                        .push(if is_rem { WasmOp::I32RemS } else { WasmOp::I32DivS });
                } else {
                    self.emit_int_unsigned(a, ty, depth)?;
                    self.emit_int_unsigned(b, ty, depth)?;
                    self.ops
                        .push(if is_rem { WasmOp::I32RemU } else { WasmOp::I32DivU });
                }
                self.mask_subword_i32(ty);
                Ok(())
            }
            TypeId::I64 => {
                self.emit_val(a, depth)?;
                self.emit_val(b, depth)?;
                self.ops.push(match (signed, is_rem) {
                    (true, false) => WasmOp::I64DivS,
                    (false, false) => WasmOp::I64DivU,
                    (true, true) => WasmOp::I64RemS,
                    (false, true) => WasmOp::I64RemU,
                });
                Ok(())
            }
            TypeId::I128 => {
                let (alo, ahi) = self.emit_val_lo_hi(a)?;
                let (blo, bhi) = self.emit_val_lo_hi(b)?;
                self.emit_i128_div_rem(alo, ahi, blo, bhi, signed, is_rem);
                Ok(())
            }
            _ => Err(WasmError::Unsupported(format!("div/rem on `{ty}`"))),
        }
    }

    /// Exact 128-bit restoring binary long division (zero external runtime dependencies).
    pub(super) fn emit_i128_div_rem(
        &mut self,
        alo: u32,
        ahi: u32,
        blo: u32,
        bhi: u32,
        signed: bool,
        is_rem: bool,
    ) {
        // Trap if divisor == 0
        self.ops.push(WasmOp::LocalGet(blo));
        self.ops.push(WasmOp::LocalGet(bhi));
        self.ops.push(WasmOp::I64Or);
        self.ops.push(WasmOp::I64Eqz);
        self.ops.push(WasmOp::IfEmpty);
        self.ops.push(WasmOp::Unreachable);
        self.ops.push(WasmOp::End);

        let nlo = self.alloc_local(ValType::I64);
        let nhi = self.alloc_local(ValType::I64);
        let dlo = self.alloc_local(ValType::I64);
        let dhi = self.alloc_local(ValType::I64);
        let qlo = self.alloc_local(ValType::I64);
        let qhi = self.alloc_local(ValType::I64);
        let rlo = self.alloc_local(ValType::I64);
        let rhi = self.alloc_local(ValType::I64);
        let cnt = self.alloc_local(ValType::I32);
        let neg_res = self.alloc_local(ValType::I32);

        self.ops.push(WasmOp::LocalGet(alo));
        self.ops.push(WasmOp::LocalSet(nlo));
        self.ops.push(WasmOp::LocalGet(ahi));
        self.ops.push(WasmOp::LocalSet(nhi));
        self.ops.push(WasmOp::LocalGet(blo));
        self.ops.push(WasmOp::LocalSet(dlo));
        self.ops.push(WasmOp::LocalGet(bhi));
        self.ops.push(WasmOp::LocalSet(dhi));

        if signed {
            // Determine result sign: rem takes sign of dividend, quot takes XOR of signs.
            if is_rem {
                self.ops.push(WasmOp::LocalGet(ahi));
                self.ops.push(WasmOp::I64Const(0));
                self.ops.push(WasmOp::I64LtS);
                self.ops.push(WasmOp::LocalSet(neg_res));
            } else {
                self.ops.push(WasmOp::LocalGet(ahi));
                self.ops.push(WasmOp::LocalGet(bhi));
                self.ops.push(WasmOp::I64Xor);
                self.ops.push(WasmOp::I64Const(0));
                self.ops.push(WasmOp::I64LtS);
                self.ops.push(WasmOp::LocalSet(neg_res));
            }
            // If nhi < 0, negate (nlo, nhi)
            self.ops.push(WasmOp::LocalGet(nhi));
            self.ops.push(WasmOp::I64Const(0));
            self.ops.push(WasmOp::I64LtS);
            self.ops.push(WasmOp::IfEmpty);
            self.emit_neg_i128_in_place(nlo, nhi);
            self.ops.push(WasmOp::End);
            // If dhi < 0, negate (dlo, dhi)
            self.ops.push(WasmOp::LocalGet(dhi));
            self.ops.push(WasmOp::I64Const(0));
            self.ops.push(WasmOp::I64LtS);
            self.ops.push(WasmOp::IfEmpty);
            self.emit_neg_i128_in_place(dlo, dhi);
            self.ops.push(WasmOp::End);
        }

        // q = 0, r = 0, cnt = 128
        self.ops.push(WasmOp::I64Const(0));
        self.ops.push(WasmOp::LocalSet(qlo));
        self.ops.push(WasmOp::I64Const(0));
        self.ops.push(WasmOp::LocalSet(qhi));
        self.ops.push(WasmOp::I64Const(0));
        self.ops.push(WasmOp::LocalSet(rlo));
        self.ops.push(WasmOp::I64Const(0));
        self.ops.push(WasmOp::LocalSet(rhi));
        self.ops.push(WasmOp::I32Const(128));
        self.ops.push(WasmOp::LocalSet(cnt));

        // Loop 128 times:
        //   r = (r << 1) | (n >> 127)
        //   n = n << 1
        //   q = q << 1
        //   if r >=u d { r -= d; q |= 1 }
        self.ops.push(WasmOp::LoopEmpty);
        // rhi = (rhi << 1) | (rlo >>u 63)
        self.ops.push(WasmOp::LocalGet(rhi));
        self.ops.push(WasmOp::I64Const(1));
        self.ops.push(WasmOp::I64Shl);
        self.ops.push(WasmOp::LocalGet(rlo));
        self.ops.push(WasmOp::I64Const(63));
        self.ops.push(WasmOp::I64ShrU);
        self.ops.push(WasmOp::I64Or);
        self.ops.push(WasmOp::LocalSet(rhi));
        // rlo = (rlo << 1) | (nhi >>u 63)
        self.ops.push(WasmOp::LocalGet(rlo));
        self.ops.push(WasmOp::I64Const(1));
        self.ops.push(WasmOp::I64Shl);
        self.ops.push(WasmOp::LocalGet(nhi));
        self.ops.push(WasmOp::I64Const(63));
        self.ops.push(WasmOp::I64ShrU);
        self.ops.push(WasmOp::I64Or);
        self.ops.push(WasmOp::LocalSet(rlo));

        // n <<= 1
        self.ops.push(WasmOp::LocalGet(nhi));
        self.ops.push(WasmOp::I64Const(1));
        self.ops.push(WasmOp::I64Shl);
        self.ops.push(WasmOp::LocalGet(nlo));
        self.ops.push(WasmOp::I64Const(63));
        self.ops.push(WasmOp::I64ShrU);
        self.ops.push(WasmOp::I64Or);
        self.ops.push(WasmOp::LocalSet(nhi));
        self.ops.push(WasmOp::LocalGet(nlo));
        self.ops.push(WasmOp::I64Const(1));
        self.ops.push(WasmOp::I64Shl);
        self.ops.push(WasmOp::LocalSet(nlo));

        // q <<= 1
        self.ops.push(WasmOp::LocalGet(qhi));
        self.ops.push(WasmOp::I64Const(1));
        self.ops.push(WasmOp::I64Shl);
        self.ops.push(WasmOp::LocalGet(qlo));
        self.ops.push(WasmOp::I64Const(63));
        self.ops.push(WasmOp::I64ShrU);
        self.ops.push(WasmOp::I64Or);
        self.ops.push(WasmOp::LocalSet(qhi));
        self.ops.push(WasmOp::LocalGet(qlo));
        self.ops.push(WasmOp::I64Const(1));
        self.ops.push(WasmOp::I64Shl);
        self.ops.push(WasmOp::LocalSet(qlo));

        // if r >=u d: (rhi >u dhi) | ((rhi == dhi) & (rlo >=u dlo))
        self.ops.push(WasmOp::LocalGet(rhi));
        self.ops.push(WasmOp::LocalGet(dhi));
        self.ops.push(WasmOp::I64GtU);
        self.ops.push(WasmOp::LocalGet(rhi));
        self.ops.push(WasmOp::LocalGet(dhi));
        self.ops.push(WasmOp::I64Eq);
        self.ops.push(WasmOp::LocalGet(rlo));
        self.ops.push(WasmOp::LocalGet(dlo));
        self.ops.push(WasmOp::I64GeU);
        self.ops.push(WasmOp::I32And);
        self.ops.push(WasmOp::I32Or);
        self.ops.push(WasmOp::IfEmpty);
        // r -= d (borrow = rlo <u dlo)
        self.ops.push(WasmOp::LocalGet(rhi));
        self.ops.push(WasmOp::LocalGet(dhi));
        self.ops.push(WasmOp::I64Sub);
        self.ops.push(WasmOp::LocalGet(rlo));
        self.ops.push(WasmOp::LocalGet(dlo));
        self.ops.push(WasmOp::I64LtU);
        self.ops.push(WasmOp::I64ExtendI32U);
        self.ops.push(WasmOp::I64Sub);
        self.ops.push(WasmOp::LocalSet(rhi));
        self.ops.push(WasmOp::LocalGet(rlo));
        self.ops.push(WasmOp::LocalGet(dlo));
        self.ops.push(WasmOp::I64Sub);
        self.ops.push(WasmOp::LocalSet(rlo));
        // qlo |= 1
        self.ops.push(WasmOp::LocalGet(qlo));
        self.ops.push(WasmOp::I64Const(1));
        self.ops.push(WasmOp::I64Or);
        self.ops.push(WasmOp::LocalSet(qlo));
        self.ops.push(WasmOp::End);

        // cnt -= 1; br_if 0 (if cnt != 0)
        self.ops.push(WasmOp::LocalGet(cnt));
        self.ops.push(WasmOp::I32Const(1));
        self.ops.push(WasmOp::I32Sub);
        self.ops.push(WasmOp::LocalTee(cnt));
        self.ops.push(WasmOp::BrIf(0));
        self.ops.push(WasmOp::End);

        let (out_lo, out_hi) = if is_rem { (rlo, rhi) } else { (qlo, qhi) };
        if signed {
            self.ops.push(WasmOp::LocalGet(neg_res));
            self.ops.push(WasmOp::IfEmpty);
            self.emit_neg_i128_in_place(out_lo, out_hi);
            self.ops.push(WasmOp::End);
        }
        self.ops.push(WasmOp::LocalGet(out_lo));
        self.ops.push(WasmOp::LocalGet(out_hi));
    }

    pub(super) fn emit_neg_i128_in_place(&mut self, lo: u32, hi: u32) {
        self.ops.push(WasmOp::I64Const(0));
        self.ops.push(WasmOp::LocalGet(hi));
        self.ops.push(WasmOp::I64Sub);
        self.ops.push(WasmOp::LocalGet(lo));
        self.ops.push(WasmOp::I64Const(0));
        self.ops.push(WasmOp::I64Ne);
        self.ops.push(WasmOp::I64ExtendI32U);
        self.ops.push(WasmOp::I64Sub);
        self.ops.push(WasmOp::LocalSet(hi));

        self.ops.push(WasmOp::I64Const(0));
        self.ops.push(WasmOp::LocalGet(lo));
        self.ops.push(WasmOp::I64Sub);
        self.ops.push(WasmOp::LocalSet(lo));
    }

    pub(super) fn emit_overflow_op(
        &mut self,
        inst: &Inst,
        res_ty: TypeId,
        kind: OverflowKind,
    ) -> Result<(), WasmError> {
        let Some((val_ty, _)) = res_ty.pair_elements() else {
            return Err(WasmError::InvalidIr("overflow op expects pair result".into()));
        };
        let signed = inst.flags.contains(InstFlags::SIGNED);
        let ops = self.func.inst_raw_operands(inst);
        let a = ValueId::new(ops[0]);
        let b = ValueId::new(ops[1]);

        match val_ty {
            TypeId::I8 | TypeId::I16 | TypeId::I32 => {
                let bits = val_ty.int_bits().unwrap();
                let al = self.alloc_local(ValType::I64);
                let bl = self.alloc_local(ValType::I64);
                let wide = self.alloc_local(ValType::I64);
                if signed {
                    self.emit_int_signed(a, val_ty, 0)?;
                    self.ops.push(WasmOp::I64ExtendI32S);
                    self.ops.push(WasmOp::LocalSet(al));
                    self.emit_int_signed(b, val_ty, 0)?;
                    self.ops.push(WasmOp::I64ExtendI32S);
                    self.ops.push(WasmOp::LocalSet(bl));
                } else {
                    self.emit_int_unsigned(a, val_ty, 0)?;
                    self.ops.push(WasmOp::I64ExtendI32U);
                    self.ops.push(WasmOp::LocalSet(al));
                    self.emit_int_unsigned(b, val_ty, 0)?;
                    self.ops.push(WasmOp::I64ExtendI32U);
                    self.ops.push(WasmOp::LocalSet(bl));
                }
                self.ops.push(WasmOp::LocalGet(al));
                self.ops.push(WasmOp::LocalGet(bl));
                self.ops.push(match kind {
                    OverflowKind::Add => WasmOp::I64Add,
                    OverflowKind::Sub => WasmOp::I64Sub,
                    OverflowKind::Mul => WasmOp::I64Mul,
                });
                self.ops.push(WasmOp::LocalTee(wide));
                // Push wrapped result first:
                self.ops.push(WasmOp::I32WrapI64);
                self.mask_subword_i32(val_ty);
                // Push overflow flag:
                if signed {
                    let min = -(1i64 << (bits - 1));
                    let max = (1i64 << (bits - 1)) - 1;
                    self.ops.push(WasmOp::LocalGet(wide));
                    self.ops.push(WasmOp::I64Const(min));
                    self.ops.push(WasmOp::I64LtS);
                    self.ops.push(WasmOp::LocalGet(wide));
                    self.ops.push(WasmOp::I64Const(max));
                    self.ops.push(WasmOp::I64GtS);
                    self.ops.push(WasmOp::I32Or);
                } else {
                    let max = ((1u64 << bits) - 1) as i64;
                    self.ops.push(WasmOp::LocalGet(wide));
                    self.ops.push(WasmOp::I64Const(max));
                    self.ops.push(WasmOp::I64GtU);
                }
                Ok(())
            }
            TypeId::I64 => {
                let al = self.alloc_local(ValType::I64);
                let bl = self.alloc_local(ValType::I64);
                let rl = self.alloc_local(ValType::I64);
                self.emit_val(a, 0)?;
                self.ops.push(WasmOp::LocalSet(al));
                self.emit_val(b, 0)?;
                self.ops.push(WasmOp::LocalSet(bl));

                match kind {
                    OverflowKind::Add => {
                        self.ops.push(WasmOp::LocalGet(al));
                        self.ops.push(WasmOp::LocalGet(bl));
                        self.ops.push(WasmOp::I64Add);
                        self.ops.push(WasmOp::LocalTee(rl));
                        if signed {
                            // overflow = ((rl ^ al) & (rl ^ bl)) < 0
                            self.ops.push(WasmOp::LocalGet(rl));
                            self.ops.push(WasmOp::LocalGet(al));
                            self.ops.push(WasmOp::I64Xor);
                            self.ops.push(WasmOp::LocalGet(rl));
                            self.ops.push(WasmOp::LocalGet(bl));
                            self.ops.push(WasmOp::I64Xor);
                            self.ops.push(WasmOp::I64And);
                            self.ops.push(WasmOp::I64Const(0));
                            self.ops.push(WasmOp::I64LtS);
                        } else {
                            self.ops.push(WasmOp::LocalGet(rl));
                            self.ops.push(WasmOp::LocalGet(al));
                            self.ops.push(WasmOp::I64LtU);
                        }
                    }
                    OverflowKind::Sub => {
                        self.ops.push(WasmOp::LocalGet(al));
                        self.ops.push(WasmOp::LocalGet(bl));
                        self.ops.push(WasmOp::I64Sub);
                        self.ops.push(WasmOp::LocalTee(rl));
                        if signed {
                            // overflow = ((al ^ bl) & (al ^ rl)) < 0
                            self.ops.push(WasmOp::LocalGet(al));
                            self.ops.push(WasmOp::LocalGet(bl));
                            self.ops.push(WasmOp::I64Xor);
                            self.ops.push(WasmOp::LocalGet(al));
                            self.ops.push(WasmOp::LocalGet(rl));
                            self.ops.push(WasmOp::I64Xor);
                            self.ops.push(WasmOp::I64And);
                            self.ops.push(WasmOp::I64Const(0));
                            self.ops.push(WasmOp::I64LtS);
                        } else {
                            self.ops.push(WasmOp::LocalGet(al));
                            self.ops.push(WasmOp::LocalGet(bl));
                            self.ops.push(WasmOp::I64LtU);
                        }
                    }
                    OverflowKind::Mul => {
                        let ahi = self.alloc_local(ValType::I64);
                        let bhi = self.alloc_local(ValType::I64);
                        let p_lo = self.alloc_local(ValType::I64);
                        let p_hi = self.alloc_local(ValType::I64);
                        if signed {
                            self.ops.push(WasmOp::LocalGet(al));
                            self.ops.push(WasmOp::I64Const(63));
                            self.ops.push(WasmOp::I64ShrS);
                            self.ops.push(WasmOp::LocalSet(ahi));
                            self.ops.push(WasmOp::LocalGet(bl));
                            self.ops.push(WasmOp::I64Const(63));
                            self.ops.push(WasmOp::I64ShrS);
                            self.ops.push(WasmOp::LocalSet(bhi));
                        } else {
                            self.ops.push(WasmOp::I64Const(0));
                            self.ops.push(WasmOp::LocalSet(ahi));
                            self.ops.push(WasmOp::I64Const(0));
                            self.ops.push(WasmOp::LocalSet(bhi));
                        }
                        self.emit_i128_mul(al, ahi, bl, bhi);
                        self.ops.push(WasmOp::LocalSet(p_hi));
                        self.ops.push(WasmOp::LocalTee(p_lo));
                        if signed {
                            self.ops.push(WasmOp::LocalGet(p_hi));
                            self.ops.push(WasmOp::LocalGet(p_lo));
                            self.ops.push(WasmOp::I64Const(63));
                            self.ops.push(WasmOp::I64ShrS);
                            self.ops.push(WasmOp::I64Ne);
                        } else {
                            self.ops.push(WasmOp::LocalGet(p_hi));
                            self.ops.push(WasmOp::I64Const(0));
                            self.ops.push(WasmOp::I64Ne);
                        }
                    }
                }
                Ok(())
            }
            TypeId::I128 => {
                let (alo, ahi) = self.emit_val_lo_hi(a)?;
                let (blo, bhi) = self.emit_val_lo_hi(b)?;
                let mut arithmetic = *inst;
                arithmetic.op = match kind {
                    OverflowKind::Add => Opcode::Add,
                    OverflowKind::Sub => Opcode::Sub,
                    OverflowKind::Mul => Opcode::Mul,
                };
                self.emit_int_binop(&arithmetic, val_ty, 0)?;
                let lo = self.alloc_local(ValType::I64);
                let hi = self.alloc_local(ValType::I64);
                self.ops.extend([
                    WasmOp::LocalSet(hi),
                    WasmOp::LocalTee(lo),
                    WasmOp::LocalGet(hi),
                ]);
                if kind == OverflowKind::Mul {
                    self.emit_i128_mul_overflow(alo, ahi, blo, bhi, lo, hi, signed);
                } else if signed {
                    let other = if kind == OverflowKind::Add { hi } else { ahi };
                    self.ops.extend([
                        WasmOp::LocalGet(ahi), WasmOp::LocalGet(hi), WasmOp::I64Xor,
                        WasmOp::LocalGet(bhi), WasmOp::LocalGet(other), WasmOp::I64Xor,
                        WasmOp::I64And, WasmOp::I64Const(0), WasmOp::I64LtS,
                    ]);
                } else {
                    let ((lhs_lo, lhs_hi), (rhs_lo, rhs_hi)) = if kind == OverflowKind::Add {
                        ((lo, hi), (alo, ahi))
                    } else {
                        ((alo, ahi), (blo, bhi))
                    };
                    self.ops.extend([
                        WasmOp::LocalGet(lhs_hi), WasmOp::LocalGet(rhs_hi), WasmOp::I64LtU,
                        WasmOp::LocalGet(lhs_hi), WasmOp::LocalGet(rhs_hi), WasmOp::I64Eq,
                        WasmOp::LocalGet(lhs_lo), WasmOp::LocalGet(rhs_lo), WasmOp::I64LtU,
                        WasmOp::I32And, WasmOp::I32Or,
                    ]);
                }
                Ok(())
            }
            _ => Err(WasmError::Unsupported(format!(
                "overflow op on `{val_ty}`"
            ))),
        }
    }

    fn emit_i128_mul_overflow(
        &mut self,
        alo: u32,
        ahi: u32,
        blo: u32,
        bhi: u32,
        lo: u32,
        hi: u32,
        signed: bool,
    ) {
        let overflow = self.alloc_local(ValType::I32);
        self.ops.extend([
            WasmOp::I32Const(0), WasmOp::LocalSet(overflow),
            WasmOp::LocalGet(blo), WasmOp::LocalGet(bhi), WasmOp::I64Or,
            WasmOp::I64Eqz, WasmOp::I32Eqz, WasmOp::IfEmpty,
        ]);
        self.emit_i128_div_rem(lo, hi, blo, bhi, signed, false);
        self.ops.extend([
            WasmOp::LocalGet(ahi), WasmOp::I64Ne, WasmOp::LocalSet(overflow),
            WasmOp::LocalGet(alo), WasmOp::I64Ne, WasmOp::LocalGet(overflow), WasmOp::I32Or,
        ]);
        if signed {
            self.ops.extend([
                WasmOp::LocalGet(ahi), WasmOp::I64Const(i64::MIN), WasmOp::I64Eq,
                WasmOp::LocalGet(alo), WasmOp::I64Eqz, WasmOp::I32And,
                WasmOp::LocalGet(blo), WasmOp::LocalGet(bhi), WasmOp::I64And,
                WasmOp::I64Const(-1), WasmOp::I64Eq, WasmOp::I32And, WasmOp::I32Or,
            ]);
        }
        self.ops.extend([WasmOp::LocalSet(overflow), WasmOp::End, WasmOp::LocalGet(overflow)]);
    }

    pub(super) fn emit_carry_borrow(
        &mut self,
        inst: &Inst,
        res_ty: TypeId,
        is_add: bool,
    ) -> Result<(), WasmError> {
        let Some((val_ty, _)) = res_ty.pair_elements() else {
            return Err(WasmError::InvalidIr("carry/borrow expects pair".into()));
        };
        let ops = self.func.inst_raw_operands(inst);
        let a = ValueId::new(ops[0]);
        let b = ValueId::new(ops[1]);
        let cin = ValueId::new(ops[2]);

        match val_ty {
            TypeId::I32 => {
                let wide = self.alloc_local(ValType::I64);
                self.emit_val(a, 0)?;
                self.ops.push(WasmOp::I64ExtendI32U);
                self.emit_val(b, 0)?;
                self.ops.push(WasmOp::I64ExtendI32U);
                self.ops
                    .push(if is_add { WasmOp::I64Add } else { WasmOp::I64Sub });
                self.emit_int_unsigned(cin, TypeId::I1, 0)?;
                self.ops.push(WasmOp::I64ExtendI32U);
                self.ops
                    .push(if is_add { WasmOp::I64Add } else { WasmOp::I64Sub });
                self.ops.push(WasmOp::LocalTee(wide));
                self.ops.push(WasmOp::I32WrapI64);
                self.ops.push(WasmOp::LocalGet(wide));
                self.ops.push(WasmOp::I64Const(32));
                self.ops.push(WasmOp::I64ShrU);
                self.ops.push(WasmOp::I32WrapI64);
                self.ops.push(WasmOp::I32Const(1));
                self.ops.push(WasmOp::I32And);
                Ok(())
            }
            TypeId::I64 => {
                let al = self.alloc_local(ValType::I64);
                let bl = self.alloc_local(ValType::I64);
                let cl = self.alloc_local(ValType::I64);
                let s1 = self.alloc_local(ValType::I64);
                let s2 = self.alloc_local(ValType::I64);
                self.emit_val(a, 0)?;
                self.ops.push(WasmOp::LocalSet(al));
                self.emit_val(b, 0)?;
                self.ops.push(WasmOp::LocalSet(bl));
                self.emit_int_unsigned(cin, TypeId::I1, 0)?;
                self.ops.push(WasmOp::I64ExtendI32U);
                self.ops.push(WasmOp::LocalSet(cl));

                if is_add {
                    self.ops.push(WasmOp::LocalGet(al));
                    self.ops.push(WasmOp::LocalGet(bl));
                    self.ops.push(WasmOp::I64Add);
                    self.ops.push(WasmOp::LocalTee(s1));
                    self.ops.push(WasmOp::LocalGet(cl));
                    self.ops.push(WasmOp::I64Add);
                    self.ops.push(WasmOp::LocalTee(s2));
                    // carry = (s1 <u al) | (s2 <u s1)
                    self.ops.push(WasmOp::LocalGet(s1));
                    self.ops.push(WasmOp::LocalGet(al));
                    self.ops.push(WasmOp::I64LtU);
                    self.ops.push(WasmOp::LocalGet(s2));
                    self.ops.push(WasmOp::LocalGet(s1));
                    self.ops.push(WasmOp::I64LtU);
                    self.ops.push(WasmOp::I32Or);
                } else {
                    self.ops.push(WasmOp::LocalGet(al));
                    self.ops.push(WasmOp::LocalGet(bl));
                    self.ops.push(WasmOp::I64Sub);
                    self.ops.push(WasmOp::LocalTee(s1));
                    self.ops.push(WasmOp::LocalGet(cl));
                    self.ops.push(WasmOp::I64Sub);
                    self.ops.push(WasmOp::LocalTee(s2));
                    // borrow = (al <u bl) | (s1 <u cl)
                    self.ops.push(WasmOp::LocalGet(al));
                    self.ops.push(WasmOp::LocalGet(bl));
                    self.ops.push(WasmOp::I64LtU);
                    self.ops.push(WasmOp::LocalGet(s1));
                    self.ops.push(WasmOp::LocalGet(cl));
                    self.ops.push(WasmOp::I64LtU);
                    self.ops.push(WasmOp::I32Or);
                }
                Ok(())
            }
            _ => Err(WasmError::Unsupported(format!(
                "carry/borrow on `{val_ty}`"
            ))),
        }
    }

    pub(super) fn emit_bitwise_binop(
        &mut self,
        inst: &Inst,
        ty: TypeId,
        depth: usize,
    ) -> Result<(), WasmError> {
        let ops = self.func.inst_raw_operands(inst);
        let a = ValueId::new(ops[0]);
        let b = ValueId::new(ops[1]);
        match ty {
            TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 => {
                self.emit_val(a, depth)?;
                self.emit_val(b, depth)?;
                self.ops.push(match inst.op {
                    Opcode::And => WasmOp::I32And,
                    Opcode::Or => WasmOp::I32Or,
                    Opcode::Xor => WasmOp::I32Xor,
                    _ => unreachable!(),
                });
                self.mask_subword_i32(ty);
                Ok(())
            }
            TypeId::I64 => {
                self.emit_val(a, depth)?;
                self.emit_val(b, depth)?;
                self.ops.push(match inst.op {
                    Opcode::And => WasmOp::I64And,
                    Opcode::Or => WasmOp::I64Or,
                    Opcode::Xor => WasmOp::I64Xor,
                    _ => unreachable!(),
                });
                Ok(())
            }
            TypeId::I128 => {
                let (alo, ahi) = self.emit_val_lo_hi(a)?;
                let (blo, bhi) = self.emit_val_lo_hi(b)?;
                let op = match inst.op {
                    Opcode::And => WasmOp::I64And,
                    Opcode::Or => WasmOp::I64Or,
                    Opcode::Xor => WasmOp::I64Xor,
                    _ => unreachable!(),
                };
                self.ops.push(WasmOp::LocalGet(alo));
                self.ops.push(WasmOp::LocalGet(blo));
                self.ops.push(op.clone());
                self.ops.push(WasmOp::LocalGet(ahi));
                self.ops.push(WasmOp::LocalGet(bhi));
                self.ops.push(op);
                Ok(())
            }
            _ => Err(WasmError::Unsupported(format!(
                "bitwise `{}` on `{ty}`",
                inst.op
            ))),
        }
    }

    pub(super) fn emit_not(&mut self, a: ValueId, ty: TypeId, depth: usize) -> Result<(), WasmError> {
        match ty {
            TypeId::I1 => {
                self.emit_int_unsigned(a, TypeId::I1, depth)?;
                self.ops.push(WasmOp::I32Const(1));
                self.ops.push(WasmOp::I32Xor);
                Ok(())
            }
            TypeId::I8 => {
                self.emit_val(a, depth)?;
                self.ops.push(WasmOp::I32Const(0xFF));
                self.ops.push(WasmOp::I32Xor);
                self.ops.push(WasmOp::I32Const(0xFF));
                self.ops.push(WasmOp::I32And);
                Ok(())
            }
            TypeId::I16 => {
                self.emit_val(a, depth)?;
                self.ops.push(WasmOp::I32Const(0xFFFF));
                self.ops.push(WasmOp::I32Xor);
                self.ops.push(WasmOp::I32Const(0xFFFF));
                self.ops.push(WasmOp::I32And);
                Ok(())
            }
            TypeId::I32 => {
                self.emit_val(a, depth)?;
                self.ops.push(WasmOp::I32Const(-1));
                self.ops.push(WasmOp::I32Xor);
                Ok(())
            }
            TypeId::I64 => {
                self.emit_val(a, depth)?;
                self.ops.push(WasmOp::I64Const(-1));
                self.ops.push(WasmOp::I64Xor);
                Ok(())
            }
            TypeId::I128 => {
                let (alo, ahi) = self.emit_val_lo_hi(a)?;
                self.ops.push(WasmOp::LocalGet(alo));
                self.ops.push(WasmOp::I64Const(-1));
                self.ops.push(WasmOp::I64Xor);
                self.ops.push(WasmOp::LocalGet(ahi));
                self.ops.push(WasmOp::I64Const(-1));
                self.ops.push(WasmOp::I64Xor);
                Ok(())
            }
            _ => Err(WasmError::Unsupported(format!("Not on `{ty}`"))),
        }
    }

    pub(super) fn emit_shift(
        &mut self,
        inst: &Inst,
        ty: TypeId,
        kind: ShiftKind,
        depth: usize,
    ) -> Result<(), WasmError> {
        let ops = self.func.inst_raw_operands(inst);
        let a = ValueId::new(ops[0]);
        let b = ValueId::new(ops[1]);
        match ty {
            TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 => {
                match kind {
                    ShiftKind::Shl => self.emit_val(a, depth)?,
                    ShiftKind::LShr => self.emit_int_unsigned(a, ty, depth)?,
                    ShiftKind::AShr => self.emit_int_signed(a, ty, depth)?,
                }
                self.emit_val(b, depth)?;
                if let Some(w) = ty.int_bits()
                    && w < 32
                {
                    self.ops.push(WasmOp::I32Const((w - 1) as i32));
                    self.ops.push(WasmOp::I32And);
                }
                self.ops.push(match kind {
                    ShiftKind::Shl => WasmOp::I32Shl,
                    ShiftKind::LShr => WasmOp::I32ShrU,
                    ShiftKind::AShr => WasmOp::I32ShrS,
                });
                self.mask_subword_i32(ty);
                Ok(())
            }
            TypeId::I64 => {
                self.emit_val(a, depth)?;
                self.emit_val(b, depth)?;
                self.ops.push(match kind {
                    ShiftKind::Shl => WasmOp::I64Shl,
                    ShiftKind::LShr => WasmOp::I64ShrU,
                    ShiftKind::AShr => WasmOp::I64ShrS,
                });
                Ok(())
            }
            TypeId::I128 => {
                let (alo, ahi) = self.emit_val_lo_hi(a)?;
                let (blo, _) = self.emit_val_lo_hi(b)?;
                let s = self.alloc_local(ValType::I64);
                let out_lo = self.alloc_local(ValType::I64);
                let out_hi = self.alloc_local(ValType::I64);
                self.ops.push(WasmOp::LocalGet(blo));
                self.ops.push(WasmOp::I64Const(127));
                self.ops.push(WasmOp::I64And);
                self.ops.push(WasmOp::LocalSet(s));

                // if s == 0 -> unchanged
                self.ops.push(WasmOp::LocalGet(s));
                self.ops.push(WasmOp::I64Eqz);
                self.ops.push(WasmOp::IfEmpty);
                self.ops.push(WasmOp::LocalGet(alo));
                self.ops.push(WasmOp::LocalSet(out_lo));
                self.ops.push(WasmOp::LocalGet(ahi));
                self.ops.push(WasmOp::LocalSet(out_hi));
                self.ops.push(WasmOp::Else);
                // else if s < 64
                self.ops.push(WasmOp::LocalGet(s));
                self.ops.push(WasmOp::I64Const(64));
                self.ops.push(WasmOp::I64LtU);
                self.ops.push(WasmOp::IfEmpty);
                match kind {
                    ShiftKind::Shl => {
                        self.ops.push(WasmOp::LocalGet(alo));
                        self.ops.push(WasmOp::LocalGet(s));
                        self.ops.push(WasmOp::I64Shl);
                        self.ops.push(WasmOp::LocalSet(out_lo));

                        self.ops.push(WasmOp::LocalGet(ahi));
                        self.ops.push(WasmOp::LocalGet(s));
                        self.ops.push(WasmOp::I64Shl);
                        self.ops.push(WasmOp::LocalGet(alo));
                        self.ops.push(WasmOp::I64Const(64));
                        self.ops.push(WasmOp::LocalGet(s));
                        self.ops.push(WasmOp::I64Sub);
                        self.ops.push(WasmOp::I64ShrU);
                        self.ops.push(WasmOp::I64Or);
                        self.ops.push(WasmOp::LocalSet(out_hi));
                    }
                    ShiftKind::LShr | ShiftKind::AShr => {
                        self.ops.push(WasmOp::LocalGet(alo));
                        self.ops.push(WasmOp::LocalGet(s));
                        self.ops.push(WasmOp::I64ShrU);
                        self.ops.push(WasmOp::LocalGet(ahi));
                        self.ops.push(WasmOp::I64Const(64));
                        self.ops.push(WasmOp::LocalGet(s));
                        self.ops.push(WasmOp::I64Sub);
                        self.ops.push(WasmOp::I64Shl);
                        self.ops.push(WasmOp::I64Or);
                        self.ops.push(WasmOp::LocalSet(out_lo));

                        self.ops.push(WasmOp::LocalGet(ahi));
                        self.ops.push(WasmOp::LocalGet(s));
                        self.ops.push(if kind == ShiftKind::AShr {
                            WasmOp::I64ShrS
                        } else {
                            WasmOp::I64ShrU
                        });
                        self.ops.push(WasmOp::LocalSet(out_hi));
                    }
                }
                self.ops.push(WasmOp::Else);
                // s >= 64
                match kind {
                    ShiftKind::Shl => {
                        self.ops.push(WasmOp::I64Const(0));
                        self.ops.push(WasmOp::LocalSet(out_lo));
                        self.ops.push(WasmOp::LocalGet(alo));
                        self.ops.push(WasmOp::LocalGet(s));
                        self.ops.push(WasmOp::I64Const(64));
                        self.ops.push(WasmOp::I64Sub);
                        self.ops.push(WasmOp::I64Shl);
                        self.ops.push(WasmOp::LocalSet(out_hi));
                    }
                    ShiftKind::LShr => {
                        self.ops.push(WasmOp::LocalGet(ahi));
                        self.ops.push(WasmOp::LocalGet(s));
                        self.ops.push(WasmOp::I64Const(64));
                        self.ops.push(WasmOp::I64Sub);
                        self.ops.push(WasmOp::I64ShrU);
                        self.ops.push(WasmOp::LocalSet(out_lo));
                        self.ops.push(WasmOp::I64Const(0));
                        self.ops.push(WasmOp::LocalSet(out_hi));
                    }
                    ShiftKind::AShr => {
                        self.ops.push(WasmOp::LocalGet(ahi));
                        self.ops.push(WasmOp::LocalGet(s));
                        self.ops.push(WasmOp::I64Const(64));
                        self.ops.push(WasmOp::I64Sub);
                        self.ops.push(WasmOp::I64ShrS);
                        self.ops.push(WasmOp::LocalSet(out_lo));
                        self.ops.push(WasmOp::LocalGet(ahi));
                        self.ops.push(WasmOp::I64Const(63));
                        self.ops.push(WasmOp::I64ShrS);
                        self.ops.push(WasmOp::LocalSet(out_hi));
                    }
                }
                self.ops.push(WasmOp::End);
                self.ops.push(WasmOp::End);

                self.ops.push(WasmOp::LocalGet(out_lo));
                self.ops.push(WasmOp::LocalGet(out_hi));
                Ok(())
            }
            _ => Err(WasmError::Unsupported(format!("shift on `{ty}`"))),
        }
    }

    pub(super) fn emit_rotate(
        &mut self,
        inst: &Inst,
        ty: TypeId,
        is_left: bool,
        depth: usize,
    ) -> Result<(), WasmError> {
        let ops = self.func.inst_raw_operands(inst);
        let a = ValueId::new(ops[0]);
        let b = ValueId::new(ops[1]);
        match ty {
            TypeId::I32 => {
                self.emit_val(a, depth)?;
                self.emit_val(b, depth)?;
                self.ops
                    .push(if is_left { WasmOp::I32Rotl } else { WasmOp::I32Rotr });
                Ok(())
            }
            TypeId::I64 => {
                self.emit_val(a, depth)?;
                self.emit_val(b, depth)?;
                self.ops
                    .push(if is_left { WasmOp::I64Rotl } else { WasmOp::I64Rotr });
                Ok(())
            }
            TypeId::I8 | TypeId::I16 => {
                let w = i32::from(ty.int_bits().unwrap());
                let al = self.alloc_local(ValType::I32);
                let amt = self.alloc_local(ValType::I32);
                self.emit_int_unsigned(a, ty, depth)?;
                self.ops.push(WasmOp::LocalSet(al));
                self.emit_val(b, depth)?;
                self.ops.push(WasmOp::I32Const(w - 1));
                self.ops.push(WasmOp::I32And);
                self.ops.push(WasmOp::LocalSet(amt));

                self.ops.push(WasmOp::LocalGet(amt));
                self.ops.push(WasmOp::I32Eqz);
                self.ops.push(WasmOp::IfEmpty);
                self.ops.push(WasmOp::LocalGet(al));
                self.ops.push(WasmOp::LocalSet(al));
                self.ops.push(WasmOp::Else);
                self.ops.push(WasmOp::LocalGet(al));
                self.ops.push(WasmOp::LocalGet(amt));
                self.ops
                    .push(if is_left { WasmOp::I32Shl } else { WasmOp::I32ShrU });
                self.ops.push(WasmOp::LocalGet(al));
                self.ops.push(WasmOp::I32Const(w));
                self.ops.push(WasmOp::LocalGet(amt));
                self.ops.push(WasmOp::I32Sub);
                self.ops
                    .push(if is_left { WasmOp::I32ShrU } else { WasmOp::I32Shl });
                self.ops.push(WasmOp::I32Or);
                self.mask_subword_i32(ty);
                self.ops.push(WasmOp::LocalSet(al));
                self.ops.push(WasmOp::End);
                self.ops.push(WasmOp::LocalGet(al));
                Ok(())
            }
            TypeId::I1 => {
                self.emit_int_unsigned(a, TypeId::I1, depth)?;
                Ok(())
            }
            _ => Err(WasmError::Unsupported(format!("rotate on `{ty}`"))),
        }
    }

    pub(super) fn emit_clz(&mut self, a: ValueId, ty: TypeId, depth: usize) -> Result<(), WasmError> {
        match ty {
            TypeId::I32 => {
                self.emit_val(a, depth)?;
                self.ops.push(WasmOp::I32Clz);
                Ok(())
            }
            TypeId::I64 => {
                self.emit_val(a, depth)?;
                self.ops.push(WasmOp::I64Clz);
                Ok(())
            }
            TypeId::I1 | TypeId::I8 | TypeId::I16 => {
                let w = i32::from(ty.int_bits().unwrap());
                self.emit_int_unsigned(a, ty, depth)?;
                self.ops.push(WasmOp::I32Clz);
                self.ops.push(WasmOp::I32Const(32 - w));
                self.ops.push(WasmOp::I32Sub);
                Ok(())
            }
            TypeId::I128 => {
                let (alo, ahi) = self.emit_val_lo_hi(a)?;
                // if ahi == 0 { 64 + clz(alo) } else { clz(ahi) }
                self.ops.push(WasmOp::LocalGet(alo));
                self.ops.push(WasmOp::I64Clz);
                self.ops.push(WasmOp::I64Const(64));
                self.ops.push(WasmOp::I64Add);
                self.ops.push(WasmOp::LocalGet(ahi));
                self.ops.push(WasmOp::I64Clz);
                self.ops.push(WasmOp::LocalGet(ahi));
                self.ops.push(WasmOp::I64Eqz);
                self.ops.push(WasmOp::Select);
                self.ops.push(WasmOp::I64Const(0));
                Ok(())
            }
            _ => Err(WasmError::Unsupported(format!("Clz on `{ty}`"))),
        }
    }

    pub(super) fn emit_ctz(&mut self, a: ValueId, ty: TypeId, depth: usize) -> Result<(), WasmError> {
        match ty {
            TypeId::I32 => {
                self.emit_val(a, depth)?;
                self.ops.push(WasmOp::I32Ctz);
                Ok(())
            }
            TypeId::I64 => {
                self.emit_val(a, depth)?;
                self.ops.push(WasmOp::I64Ctz);
                Ok(())
            }
            TypeId::I1 | TypeId::I8 | TypeId::I16 => {
                let w = i32::from(ty.int_bits().unwrap());
                self.emit_int_unsigned(a, ty, depth)?;
                self.ops.push(WasmOp::I32Const(1 << w));
                self.ops.push(WasmOp::I32Or);
                self.ops.push(WasmOp::I32Ctz);
                Ok(())
            }
            TypeId::I128 => {
                let (alo, ahi) = self.emit_val_lo_hi(a)?;
                // if alo == 0 { 64 + ctz(ahi) } else { ctz(alo) }
                self.ops.push(WasmOp::LocalGet(ahi));
                self.ops.push(WasmOp::I64Ctz);
                self.ops.push(WasmOp::I64Const(64));
                self.ops.push(WasmOp::I64Add);
                self.ops.push(WasmOp::LocalGet(alo));
                self.ops.push(WasmOp::I64Ctz);
                self.ops.push(WasmOp::LocalGet(alo));
                self.ops.push(WasmOp::I64Eqz);
                self.ops.push(WasmOp::Select);
                self.ops.push(WasmOp::I64Const(0));
                Ok(())
            }
            _ => Err(WasmError::Unsupported(format!("Ctz on `{ty}`"))),
        }
    }

    pub(super) fn emit_popcnt(&mut self, a: ValueId, ty: TypeId, depth: usize) -> Result<(), WasmError> {
        match ty {
            TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 => {
                self.emit_int_unsigned(a, ty, depth)?;
                self.ops.push(WasmOp::I32Popcnt);
                Ok(())
            }
            TypeId::I64 => {
                self.emit_val(a, depth)?;
                self.ops.push(WasmOp::I64Popcnt);
                Ok(())
            }
            TypeId::I128 => {
                let (alo, ahi) = self.emit_val_lo_hi(a)?;
                self.ops.push(WasmOp::LocalGet(alo));
                self.ops.push(WasmOp::I64Popcnt);
                self.ops.push(WasmOp::LocalGet(ahi));
                self.ops.push(WasmOp::I64Popcnt);
                self.ops.push(WasmOp::I64Add);
                self.ops.push(WasmOp::I64Const(0));
                Ok(())
            }
            _ => Err(WasmError::Unsupported(format!("Popcnt on `{ty}`"))),
        }
    }

    pub(super) fn emit_bswap(&mut self, a: ValueId, ty: TypeId) -> Result<(), WasmError> {
        match ty {
            TypeId::I16 => {
                let x = self.alloc_local(ValType::I32);
                self.emit_int_unsigned(a, TypeId::I16, 0)?;
                self.ops.push(WasmOp::LocalSet(x));
                self.ops.push(WasmOp::LocalGet(x));
                self.ops.push(WasmOp::I32Const(8));
                self.ops.push(WasmOp::I32ShrU);
                self.ops.push(WasmOp::LocalGet(x));
                self.ops.push(WasmOp::I32Const(8));
                self.ops.push(WasmOp::I32Shl);
                self.ops.push(WasmOp::I32Or);
                self.ops.push(WasmOp::I32Const(0xFFFF));
                self.ops.push(WasmOp::I32And);
                Ok(())
            }
            TypeId::I32 => {
                let x = self.alloc_local(ValType::I32);
                self.emit_val(a, 0)?;
                self.ops.push(WasmOp::LocalSet(x));
                // ((x & 0xFF) << 24) | ((x & 0xFF00) << 8) | ((x >> 8) & 0xFF00) | (x >> 24)
                self.ops.push(WasmOp::LocalGet(x));
                self.ops.push(WasmOp::I32Const(24));
                self.ops.push(WasmOp::I32Shl);
                self.ops.push(WasmOp::LocalGet(x));
                self.ops.push(WasmOp::I32Const(0xFF00));
                self.ops.push(WasmOp::I32And);
                self.ops.push(WasmOp::I32Const(8));
                self.ops.push(WasmOp::I32Shl);
                self.ops.push(WasmOp::I32Or);
                self.ops.push(WasmOp::LocalGet(x));
                self.ops.push(WasmOp::I32Const(8));
                self.ops.push(WasmOp::I32ShrU);
                self.ops.push(WasmOp::I32Const(0xFF00));
                self.ops.push(WasmOp::I32And);
                self.ops.push(WasmOp::I32Or);
                self.ops.push(WasmOp::LocalGet(x));
                self.ops.push(WasmOp::I32Const(24));
                self.ops.push(WasmOp::I32ShrU);
                self.ops.push(WasmOp::I32Or);
                Ok(())
            }
            TypeId::I64 => {
                let x = self.alloc_local(ValType::I64);
                self.emit_val(a, 0)?;
                self.ops.push(WasmOp::LocalSet(x));
                self.emit_bswap64_local(x);
                Ok(())
            }
            TypeId::I128 => {
                let (alo, ahi) = self.emit_val_lo_hi(a)?;
                self.emit_bswap64_local(ahi);
                self.emit_bswap64_local(alo);
                Ok(())
            }
            _ => Err(WasmError::Unsupported(format!("Bswap on `{ty}`"))),
        }
    }

    pub(super) fn emit_bswap64_local(&mut self, x: u32) {
        let t = self.alloc_local(ValType::I64);
        // Step 1: swap adjacent bytes
        self.ops.push(WasmOp::LocalGet(x));
        self.ops.push(WasmOp::I64Const(0x00FF_00FF_00FF_00FFu64 as i64));
        self.ops.push(WasmOp::I64And);
        self.ops.push(WasmOp::I64Const(8));
        self.ops.push(WasmOp::I64Shl);
        self.ops.push(WasmOp::LocalGet(x));
        self.ops.push(WasmOp::I64Const(8));
        self.ops.push(WasmOp::I64ShrU);
        self.ops.push(WasmOp::I64Const(0x00FF_00FF_00FF_00FFu64 as i64));
        self.ops.push(WasmOp::I64And);
        self.ops.push(WasmOp::I64Or);
        self.ops.push(WasmOp::LocalSet(t));
        // Step 2: swap 16-bit halves
        self.ops.push(WasmOp::LocalGet(t));
        self.ops.push(WasmOp::I64Const(0x0000_FFFF_0000_FFFFu64 as i64));
        self.ops.push(WasmOp::I64And);
        self.ops.push(WasmOp::I64Const(16));
        self.ops.push(WasmOp::I64Shl);
        self.ops.push(WasmOp::LocalGet(t));
        self.ops.push(WasmOp::I64Const(16));
        self.ops.push(WasmOp::I64ShrU);
        self.ops.push(WasmOp::I64Const(0x0000_FFFF_0000_FFFFu64 as i64));
        self.ops.push(WasmOp::I64And);
        self.ops.push(WasmOp::I64Or);
        self.ops.push(WasmOp::LocalSet(t));
        // Step 3: rotate 32 bits
        self.ops.push(WasmOp::LocalGet(t));
        self.ops.push(WasmOp::I64Const(32));
        self.ops.push(WasmOp::I64Rotl);
    }

    pub(super) fn emit_bitrev(&mut self, a: ValueId, ty: TypeId) -> Result<(), WasmError> {
        match ty {
            TypeId::I1 => {
                self.emit_int_unsigned(a, TypeId::I1, 0)?;
                Ok(())
            }
            TypeId::I8 | TypeId::I16 | TypeId::I32 => {
                let w = i32::from(ty.int_bits().unwrap());
                let src = self.alloc_local(ValType::I32);
                let acc = self.alloc_local(ValType::I32);
                let cnt = self.alloc_local(ValType::I32);
                self.emit_int_unsigned(a, ty, 0)?;
                self.ops.push(WasmOp::LocalSet(src));
                self.ops.push(WasmOp::I32Const(0));
                self.ops.push(WasmOp::LocalSet(acc));
                self.ops.push(WasmOp::I32Const(w));
                self.ops.push(WasmOp::LocalSet(cnt));

                self.ops.push(WasmOp::LoopEmpty);
                self.ops.push(WasmOp::LocalGet(acc));
                self.ops.push(WasmOp::I32Const(1));
                self.ops.push(WasmOp::I32Shl);
                self.ops.push(WasmOp::LocalGet(src));
                self.ops.push(WasmOp::I32Const(1));
                self.ops.push(WasmOp::I32And);
                self.ops.push(WasmOp::I32Or);
                self.ops.push(WasmOp::LocalSet(acc));
                self.ops.push(WasmOp::LocalGet(src));
                self.ops.push(WasmOp::I32Const(1));
                self.ops.push(WasmOp::I32ShrU);
                self.ops.push(WasmOp::LocalSet(src));
                self.ops.push(WasmOp::LocalGet(cnt));
                self.ops.push(WasmOp::I32Const(1));
                self.ops.push(WasmOp::I32Sub);
                self.ops.push(WasmOp::LocalTee(cnt));
                self.ops.push(WasmOp::BrIf(0));
                self.ops.push(WasmOp::End);
                self.ops.push(WasmOp::LocalGet(acc));
                Ok(())
            }
            TypeId::I64 => {
                let src = self.alloc_local(ValType::I64);
                let acc = self.alloc_local(ValType::I64);
                let cnt = self.alloc_local(ValType::I32);
                self.emit_val(a, 0)?;
                self.ops.push(WasmOp::LocalSet(src));
                self.ops.push(WasmOp::I64Const(0));
                self.ops.push(WasmOp::LocalSet(acc));
                self.ops.push(WasmOp::I32Const(64));
                self.ops.push(WasmOp::LocalSet(cnt));

                self.ops.push(WasmOp::LoopEmpty);
                self.ops.push(WasmOp::LocalGet(acc));
                self.ops.push(WasmOp::I64Const(1));
                self.ops.push(WasmOp::I64Shl);
                self.ops.push(WasmOp::LocalGet(src));
                self.ops.push(WasmOp::I64Const(1));
                self.ops.push(WasmOp::I64And);
                self.ops.push(WasmOp::I64Or);
                self.ops.push(WasmOp::LocalSet(acc));
                self.ops.push(WasmOp::LocalGet(src));
                self.ops.push(WasmOp::I64Const(1));
                self.ops.push(WasmOp::I64ShrU);
                self.ops.push(WasmOp::LocalSet(src));
                self.ops.push(WasmOp::LocalGet(cnt));
                self.ops.push(WasmOp::I32Const(1));
                self.ops.push(WasmOp::I32Sub);
                self.ops.push(WasmOp::LocalTee(cnt));
                self.ops.push(WasmOp::BrIf(0));
                self.ops.push(WasmOp::End);
                self.ops.push(WasmOp::LocalGet(acc));
                Ok(())
            }
            _ => Err(WasmError::Unsupported(format!("BitRev on `{ty}`"))),
        }
    }

    pub(super) fn emit_icmp(
        &mut self,
        pred: ICmpPred,
        ty: TypeId,
        a: ValueId,
        b: ValueId,
        depth: usize,
    ) -> Result<(), WasmError> {
        let is_signed = matches!(
            pred,
            ICmpPred::Slt | ICmpPred::Sle | ICmpPred::Sgt | ICmpPred::Sge
        );
        match ty {
            TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::PTR => {
                if is_signed {
                    self.emit_int_signed(a, ty, depth)?;
                    self.emit_int_signed(b, ty, depth)?;
                } else {
                    self.emit_int_unsigned(a, ty, depth)?;
                    self.emit_int_unsigned(b, ty, depth)?;
                }
                self.ops.push(match pred {
                    ICmpPred::Eq => WasmOp::I32Eq,
                    ICmpPred::Ne => WasmOp::I32Ne,
                    ICmpPred::Slt => WasmOp::I32LtS,
                    ICmpPred::Sle => WasmOp::I32LeS,
                    ICmpPred::Sgt => WasmOp::I32GtS,
                    ICmpPred::Sge => WasmOp::I32GeS,
                    ICmpPred::Ult => WasmOp::I32LtU,
                    ICmpPred::Ule => WasmOp::I32LeU,
                    ICmpPred::Ugt => WasmOp::I32GtU,
                    ICmpPred::Uge => WasmOp::I32GeU,
                });
                Ok(())
            }
            TypeId::I64 => {
                self.emit_val(a, depth)?;
                self.emit_val(b, depth)?;
                self.ops.push(match pred {
                    ICmpPred::Eq => WasmOp::I64Eq,
                    ICmpPred::Ne => WasmOp::I64Ne,
                    ICmpPred::Slt => WasmOp::I64LtS,
                    ICmpPred::Sle => WasmOp::I64LeS,
                    ICmpPred::Sgt => WasmOp::I64GtS,
                    ICmpPred::Sge => WasmOp::I64GeS,
                    ICmpPred::Ult => WasmOp::I64LtU,
                    ICmpPred::Ule => WasmOp::I64LeU,
                    ICmpPred::Ugt => WasmOp::I64GtU,
                    ICmpPred::Uge => WasmOp::I64GeU,
                });
                Ok(())
            }
            TypeId::I128 => {
                let (alo, ahi) = self.emit_val_lo_hi(a)?;
                let (blo, bhi) = self.emit_val_lo_hi(b)?;
                match pred {
                    ICmpPred::Eq => {
                        self.ops.push(WasmOp::LocalGet(alo));
                        self.ops.push(WasmOp::LocalGet(blo));
                        self.ops.push(WasmOp::I64Eq);
                        self.ops.push(WasmOp::LocalGet(ahi));
                        self.ops.push(WasmOp::LocalGet(bhi));
                        self.ops.push(WasmOp::I64Eq);
                        self.ops.push(WasmOp::I32And);
                    }
                    ICmpPred::Ne => {
                        self.ops.push(WasmOp::LocalGet(alo));
                        self.ops.push(WasmOp::LocalGet(blo));
                        self.ops.push(WasmOp::I64Ne);
                        self.ops.push(WasmOp::LocalGet(ahi));
                        self.ops.push(WasmOp::LocalGet(bhi));
                        self.ops.push(WasmOp::I64Ne);
                        self.ops.push(WasmOp::I32Or);
                    }
                    _ => {
                        let (hi_strict, lo_cmp) = match pred {
                            ICmpPred::Slt => (WasmOp::I64LtS, WasmOp::I64LtU),
                            ICmpPred::Sle => (WasmOp::I64LtS, WasmOp::I64LeU),
                            ICmpPred::Sgt => (WasmOp::I64GtS, WasmOp::I64GtU),
                            ICmpPred::Sge => (WasmOp::I64GtS, WasmOp::I64GeU),
                            ICmpPred::Ult => (WasmOp::I64LtU, WasmOp::I64LtU),
                            ICmpPred::Ule => (WasmOp::I64LtU, WasmOp::I64LeU),
                            ICmpPred::Ugt => (WasmOp::I64GtU, WasmOp::I64GtU),
                            ICmpPred::Uge => (WasmOp::I64GtU, WasmOp::I64GeU),
                            ICmpPred::Eq | ICmpPred::Ne => unreachable!(),
                        };
                        self.ops.push(WasmOp::LocalGet(ahi));
                        self.ops.push(WasmOp::LocalGet(bhi));
                        self.ops.push(hi_strict);
                        self.ops.push(WasmOp::LocalGet(ahi));
                        self.ops.push(WasmOp::LocalGet(bhi));
                        self.ops.push(WasmOp::I64Eq);
                        self.ops.push(WasmOp::LocalGet(alo));
                        self.ops.push(WasmOp::LocalGet(blo));
                        self.ops.push(lo_cmp);
                        self.ops.push(WasmOp::I32And);
                        self.ops.push(WasmOp::I32Or);
                    }
                }
                Ok(())
            }
            _ => Err(WasmError::Unsupported(format!("ICmp on `{ty}`"))),
        }
    }

}
