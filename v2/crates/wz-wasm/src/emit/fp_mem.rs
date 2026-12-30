//! IEEE-754 floating-point ops (`fcmp`, `fmin`/`fmax`, `fround`), integer/float
//! conversions, linear-memory loads/stores, bulk memory (`memcpy`/`memmove`/`memset`),
//! and single-threaded Wasm atomic lowering for `wz-wasm`.

use wz_ir::{AtomicRmwOp, FCmpPred, Inst, Opcode, TypeId, ValueId};

use crate::WasmError;
use crate::encode::{MemArg, ValType, WasmOp};

use super::FuncEmitter;

impl<'a> FuncEmitter<'a> {
    pub(super) fn emit_fcmp(
        &mut self,
        pred: FCmpPred,
        ty: TypeId,
        a: ValueId,
        b: ValueId,
    ) -> Result<(), WasmError> {
        if ty == TypeId::F16 {
            return self.emit_f16_fcmp(pred, a, b);
        }
        if ty == TypeId::F128 {
            return self.emit_f128_fcmp(pred, a, b);
        }
        let vt = match ty {
            TypeId::F32 => ValType::F32,
            TypeId::F64 => ValType::F64,
            _ => return Err(WasmError::Unsupported(format!("FCmp on `{ty}`"))),
        };
        let is_f64 = vt == ValType::F64;
        let eq = if is_f64 { WasmOp::F64Eq } else { WasmOp::F32Eq };
        let ne = if is_f64 { WasmOp::F64Ne } else { WasmOp::F32Ne };
        let lt = if is_f64 { WasmOp::F64Lt } else { WasmOp::F32Lt };
        let le = if is_f64 { WasmOp::F64Le } else { WasmOp::F32Le };
        let gt = if is_f64 { WasmOp::F64Gt } else { WasmOp::F32Gt };
        let ge = if is_f64 { WasmOp::F64Ge } else { WasmOp::F32Ge };

        match pred {
            FCmpPred::Oeq | FCmpPred::Une | FCmpPred::Olt | FCmpPred::Ole | FCmpPred::Ogt | FCmpPred::Oge => {
                self.emit_val(a, 0)?;
                self.emit_val(b, 0)?;
                self.ops.push(match pred {
                    FCmpPred::Oeq => eq,
                    FCmpPred::Une => ne,
                    FCmpPred::Olt => lt,
                    FCmpPred::Ole => le,
                    FCmpPred::Ogt => gt,
                    FCmpPred::Oge => ge,
                    _ => unreachable!(),
                });
            }
            FCmpPred::Ult | FCmpPred::Ule | FCmpPred::Ugt | FCmpPred::Uge => {
                self.emit_val(a, 0)?;
                self.emit_val(b, 0)?;
                self.ops.push(match pred {
                    FCmpPred::Ult => ge,
                    FCmpPred::Ule => gt,
                    FCmpPred::Ugt => le,
                    FCmpPred::Uge => lt,
                    _ => unreachable!(),
                });
                self.ops.push(WasmOp::I32Eqz);
            }
            FCmpPred::One | FCmpPred::Ueq | FCmpPred::Ord | FCmpPred::Uno => {
                let al = self.alloc_local(vt);
                let bl = self.alloc_local(vt);
                self.emit_val(a, 0)?;
                self.ops.push(WasmOp::LocalSet(al));
                self.emit_val(b, 0)?;
                self.ops.push(WasmOp::LocalSet(bl));
                match pred {
                    FCmpPred::One => {
                        // (a < b) | (a > b)
                        self.ops.push(WasmOp::LocalGet(al));
                        self.ops.push(WasmOp::LocalGet(bl));
                        self.ops.push(lt);
                        self.ops.push(WasmOp::LocalGet(al));
                        self.ops.push(WasmOp::LocalGet(bl));
                        self.ops.push(gt);
                        self.ops.push(WasmOp::I32Or);
                    }
                    FCmpPred::Ueq => {
                        // !((a < b) | (a > b))
                        self.ops.push(WasmOp::LocalGet(al));
                        self.ops.push(WasmOp::LocalGet(bl));
                        self.ops.push(lt);
                        self.ops.push(WasmOp::LocalGet(al));
                        self.ops.push(WasmOp::LocalGet(bl));
                        self.ops.push(gt);
                        self.ops.push(WasmOp::I32Or);
                        self.ops.push(WasmOp::I32Eqz);
                    }
                    FCmpPred::Ord => {
                        self.ops.push(WasmOp::LocalGet(al));
                        self.ops.push(WasmOp::LocalGet(al));
                        self.ops.push(eq.clone());
                        self.ops.push(WasmOp::LocalGet(bl));
                        self.ops.push(WasmOp::LocalGet(bl));
                        self.ops.push(eq);
                        self.ops.push(WasmOp::I32And);
                    }
                    FCmpPred::Uno => {
                        self.ops.push(WasmOp::LocalGet(al));
                        self.ops.push(WasmOp::LocalGet(al));
                        self.ops.push(ne.clone());
                        self.ops.push(WasmOp::LocalGet(bl));
                        self.ops.push(WasmOp::LocalGet(bl));
                        self.ops.push(ne);
                        self.ops.push(WasmOp::I32Or);
                    }
                    _ => unreachable!(),
                }
            }
        }
        Ok(())
    }

    /// Emits `FCmp` on two `f32` locals (`al`, `bl`) — shared by `f16` promotion.
    pub(super) fn emit_f32_locals_fcmp(&mut self, pred: FCmpPred, al: u32, bl: u32) {
        match pred {
            FCmpPred::Oeq | FCmpPred::Une | FCmpPred::Olt | FCmpPred::Ole | FCmpPred::Ogt | FCmpPred::Oge => {
                self.ops.push(WasmOp::LocalGet(al));
                self.ops.push(WasmOp::LocalGet(bl));
                self.ops.push(match pred {
                    FCmpPred::Oeq => WasmOp::F32Eq,
                    FCmpPred::Une => WasmOp::F32Ne,
                    FCmpPred::Olt => WasmOp::F32Lt,
                    FCmpPred::Ole => WasmOp::F32Le,
                    FCmpPred::Ogt => WasmOp::F32Gt,
                    FCmpPred::Oge => WasmOp::F32Ge,
                    _ => unreachable!(),
                });
            }
            FCmpPred::Ult | FCmpPred::Ule | FCmpPred::Ugt | FCmpPred::Uge => {
                self.ops.push(WasmOp::LocalGet(al));
                self.ops.push(WasmOp::LocalGet(bl));
                self.ops.push(match pred {
                    FCmpPred::Ult => WasmOp::F32Ge,
                    FCmpPred::Ule => WasmOp::F32Gt,
                    FCmpPred::Ugt => WasmOp::F32Le,
                    FCmpPred::Uge => WasmOp::F32Lt,
                    _ => unreachable!(),
                });
                self.ops.push(WasmOp::I32Eqz);
            }
            FCmpPred::One => {
                self.ops.push(WasmOp::LocalGet(al));
                self.ops.push(WasmOp::LocalGet(bl));
                self.ops.push(WasmOp::F32Lt);
                self.ops.push(WasmOp::LocalGet(al));
                self.ops.push(WasmOp::LocalGet(bl));
                self.ops.push(WasmOp::F32Gt);
                self.ops.push(WasmOp::I32Or);
            }
            FCmpPred::Ueq => {
                self.ops.push(WasmOp::LocalGet(al));
                self.ops.push(WasmOp::LocalGet(bl));
                self.ops.push(WasmOp::F32Lt);
                self.ops.push(WasmOp::LocalGet(al));
                self.ops.push(WasmOp::LocalGet(bl));
                self.ops.push(WasmOp::F32Gt);
                self.ops.push(WasmOp::I32Or);
                self.ops.push(WasmOp::I32Eqz);
            }
            FCmpPred::Ord => {
                self.ops.push(WasmOp::LocalGet(al));
                self.ops.push(WasmOp::LocalGet(al));
                self.ops.push(WasmOp::F32Eq);
                self.ops.push(WasmOp::LocalGet(bl));
                self.ops.push(WasmOp::LocalGet(bl));
                self.ops.push(WasmOp::F32Eq);
                self.ops.push(WasmOp::I32And);
            }
            FCmpPred::Uno => {
                self.ops.push(WasmOp::LocalGet(al));
                self.ops.push(WasmOp::LocalGet(al));
                self.ops.push(WasmOp::F32Ne);
                self.ops.push(WasmOp::LocalGet(bl));
                self.ops.push(WasmOp::LocalGet(bl));
                self.ops.push(WasmOp::F32Ne);
                self.ops.push(WasmOp::I32Or);
            }
        }
    }

    /// Strict IEEE-754 `minNum` / `maxNum` (returns the non-NaN operand if one is NaN).
    pub(super) fn emit_fmin_fmax(
        &mut self,
        a: ValueId,
        b: ValueId,
        ty: TypeId,
        is_max: bool,
    ) -> Result<(), WasmError> {
        if ty == TypeId::F16 {
            return self.emit_f16_fmin_fmax(a, b, is_max);
        }
        if ty == TypeId::F128 {
            return self.emit_f128_binop(if is_max { Opcode::FMax } else { Opcode::FMin }, a, b);
        }
        let (vt, ne_op, mm_op) = match ty {
            TypeId::F32 => (
                ValType::F32,
                WasmOp::F32Ne,
                if is_max { WasmOp::F32Max } else { WasmOp::F32Min },
            ),
            TypeId::F64 => (
                ValType::F64,
                WasmOp::F64Ne,
                if is_max { WasmOp::F64Max } else { WasmOp::F64Min },
            ),
            _ => return Err(WasmError::Unsupported(format!("FMin/FMax on `{ty}`"))),
        };
        let al = self.alloc_local(vt);
        let bl = self.alloc_local(vt);
        self.emit_val(a, 0)?;
        self.ops.push(WasmOp::LocalSet(al));
        self.emit_val(b, 0)?;
        self.ops.push(WasmOp::LocalSet(bl));

        // select(a, select(b, wasm_min_max(a, b), a != a), b != b)
        self.ops.push(WasmOp::LocalGet(al));
        self.ops.push(WasmOp::LocalGet(bl));
        self.ops.push(WasmOp::LocalGet(al));
        self.ops.push(WasmOp::LocalGet(bl));
        self.ops.push(mm_op);
        self.ops.push(WasmOp::LocalGet(al));
        self.ops.push(WasmOp::LocalGet(al));
        self.ops.push(ne_op.clone());
        self.ops.push(WasmOp::Select);
        self.ops.push(WasmOp::LocalGet(bl));
        self.ops.push(WasmOp::LocalGet(bl));
        self.ops.push(ne_op);
        self.ops.push(WasmOp::Select);
        Ok(())
    }

    /// Exact IEEE-754 `round` (ties away from zero):
    /// `t = trunc(x); if abs(x - t) >= 0.5 { t + copysign(1.0, x) } else { t }`.
    pub(super) fn emit_fround(&mut self, a: ValueId, ty: TypeId) -> Result<(), WasmError> {
        if ty == TypeId::F16 {
            return self.emit_f16_fround(a);
        }
        if ty == TypeId::F128 {
            return self.emit_f128_unop(Opcode::FRound, a);
        }
        let vt = match ty {
            TypeId::F32 => ValType::F32,
            TypeId::F64 => ValType::F64,
            _ => return Err(WasmError::Unsupported(format!("FRound on `{ty}`"))),
        };
        let xl = self.alloc_local(vt);
        let tl = self.alloc_local(vt);
        self.emit_val(a, 0)?;
        self.ops.push(WasmOp::LocalTee(xl));
        if vt == ValType::F32 {
            self.ops.push(WasmOp::F32Trunc);
            self.ops.push(WasmOp::LocalSet(tl));
            // t + copysign(1.0, x)
            self.ops.push(WasmOp::LocalGet(tl));
            self.ops.push(WasmOp::F32Const(1.0f32.to_bits()));
            self.ops.push(WasmOp::LocalGet(xl));
            self.ops.push(WasmOp::F32Copysign);
            self.ops.push(WasmOp::F32Add);
            // else t
            self.ops.push(WasmOp::LocalGet(tl));
            // cond: abs(x - t) >= 0.5
            self.ops.push(WasmOp::LocalGet(xl));
            self.ops.push(WasmOp::LocalGet(tl));
            self.ops.push(WasmOp::F32Sub);
            self.ops.push(WasmOp::F32Abs);
            self.ops.push(WasmOp::F32Const(0.5f32.to_bits()));
            self.ops.push(WasmOp::F32Ge);
            self.ops.push(WasmOp::Select);
        } else {
            self.ops.push(WasmOp::F64Trunc);
            self.ops.push(WasmOp::LocalSet(tl));
            self.ops.push(WasmOp::LocalGet(tl));
            self.ops.push(WasmOp::F64Const(1.0f64.to_bits()));
            self.ops.push(WasmOp::LocalGet(xl));
            self.ops.push(WasmOp::F64Copysign);
            self.ops.push(WasmOp::F64Add);
            self.ops.push(WasmOp::LocalGet(tl));
            self.ops.push(WasmOp::LocalGet(xl));
            self.ops.push(WasmOp::LocalGet(tl));
            self.ops.push(WasmOp::F64Sub);
            self.ops.push(WasmOp::F64Abs);
            self.ops.push(WasmOp::F64Const(0.5f64.to_bits()));
            self.ops.push(WasmOp::F64Ge);
            self.ops.push(WasmOp::Select);
        }
        Ok(())
    }

    pub(super) fn emit_trunc(
        &mut self,
        src: ValueId,
        src_ty: TypeId,
        dst_ty: TypeId,
        depth: usize,
    ) -> Result<(), WasmError> {
        match (src_ty, dst_ty) {
            (TypeId::I128, TypeId::I64) => {
                let (lo, _) = self.emit_val_lo_hi(src)?;
                self.ops.push(WasmOp::LocalGet(lo));
            }
            (TypeId::I128, TypeId::I32 | TypeId::I16 | TypeId::I8 | TypeId::I1) => {
                let (lo, _) = self.emit_val_lo_hi(src)?;
                self.ops.push(WasmOp::LocalGet(lo));
                self.ops.push(WasmOp::I32WrapI64);
                self.mask_subword_i32(dst_ty);
            }
            (TypeId::I64, TypeId::I32 | TypeId::I16 | TypeId::I8 | TypeId::I1) => {
                self.emit_val(src, depth)?;
                self.ops.push(WasmOp::I32WrapI64);
                self.mask_subword_i32(dst_ty);
            }
            (
                TypeId::I32 | TypeId::I16 | TypeId::I8,
                TypeId::I16 | TypeId::I8 | TypeId::I1,
            ) => {
                self.emit_val(src, depth)?;
                self.mask_subword_i32(dst_ty);
            }
            _ => {
                return Err(WasmError::Unsupported(format!(
                    "Trunc `{src_ty}` -> `{dst_ty}`"
                )));
            }
        }
        Ok(())
    }

    pub(super) fn emit_zext(
        &mut self,
        src: ValueId,
        src_ty: TypeId,
        dst_ty: TypeId,
        depth: usize,
    ) -> Result<(), WasmError> {
        match (src_ty, dst_ty) {
            (TypeId::I1 | TypeId::I8 | TypeId::I16, TypeId::I8 | TypeId::I16 | TypeId::I32) => {
                self.emit_int_unsigned(src, src_ty, depth)?;
            }
            (TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32, TypeId::I64) => {
                self.emit_int_unsigned(src, src_ty, depth)?;
                self.ops.push(WasmOp::I64ExtendI32U);
            }
            (TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32, TypeId::I128) => {
                self.emit_int_unsigned(src, src_ty, depth)?;
                self.ops.push(WasmOp::I64ExtendI32U);
                self.ops.push(WasmOp::I64Const(0));
            }
            (TypeId::I64, TypeId::I128) => {
                self.emit_val(src, depth)?;
                self.ops.push(WasmOp::I64Const(0));
            }
            _ => {
                return Err(WasmError::Unsupported(format!(
                    "ZExt `{src_ty}` -> `{dst_ty}`"
                )));
            }
        }
        Ok(())
    }

    pub(super) fn emit_sext(
        &mut self,
        src: ValueId,
        src_ty: TypeId,
        dst_ty: TypeId,
        depth: usize,
    ) -> Result<(), WasmError> {
        match (src_ty, dst_ty) {
            (TypeId::I1 | TypeId::I8 | TypeId::I16, TypeId::I8 | TypeId::I16 | TypeId::I32) => {
                self.emit_int_signed(src, src_ty, depth)?;
                self.mask_subword_i32(dst_ty);
            }
            (TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32, TypeId::I64) => {
                self.emit_int_signed(src, src_ty, depth)?;
                self.ops.push(WasmOp::I64ExtendI32S);
            }
            (TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32, TypeId::I128) => {
                let lo = self.alloc_local(ValType::I64);
                self.emit_int_signed(src, src_ty, depth)?;
                self.ops.push(WasmOp::I64ExtendI32S);
                self.ops.push(WasmOp::LocalTee(lo));
                self.ops.push(WasmOp::LocalGet(lo));
                self.ops.push(WasmOp::I64Const(63));
                self.ops.push(WasmOp::I64ShrS);
            }
            (TypeId::I64, TypeId::I128) => {
                let lo = self.alloc_local(ValType::I64);
                self.emit_val(src, depth)?;
                self.ops.push(WasmOp::LocalTee(lo));
                self.ops.push(WasmOp::LocalGet(lo));
                self.ops.push(WasmOp::I64Const(63));
                self.ops.push(WasmOp::I64ShrS);
            }
            _ => {
                return Err(WasmError::Unsupported(format!(
                    "SExt `{src_ty}` -> `{dst_ty}`"
                )));
            }
        }
        Ok(())
    }

    fn emit_i128_to_fp(&mut self, src: ValueId, dst: TypeId, signed: bool) -> Result<(), WasmError> {
        use WasmOp::*;

        let (low, high) = self.emit_val_lo_hi(src)?;
        let lo = self.alloc_local(ValType::I64);
        let hi = self.alloc_local(ValType::I64);
        let scale = self.alloc_local(ValType::F64);
        self.ops.extend([
            LocalGet(low), LocalSet(lo),
            LocalGet(high), LocalSet(hi),
            F64Const(1.0f64.to_bits()), LocalSet(scale),
        ]);
        if signed {
            self.ops.extend([LocalGet(hi), I64Const(0), I64LtS, IfEmpty]);
            self.emit_neg_i128_in_place(lo, hi);
            self.ops.extend([F64Const((-1.0f64).to_bits()), LocalSet(scale), End]);
        }
        self.ops.extend([
            BlockEmpty, LoopEmpty,
            LocalGet(hi), I64Eqz, BrIf(1),
            LocalGet(lo), I64Const(1), I64ShrU,
            LocalGet(lo), I64Const(1), I64And, I64Or,
            LocalGet(hi), I64Const(63), I64Shl, I64Or, LocalSet(lo),
            LocalGet(hi), I64Const(1), I64ShrU, LocalSet(hi),
            LocalGet(scale), F64Const(2.0f64.to_bits()), F64Mul, LocalSet(scale),
            Br(0), End, End,
            LocalGet(lo),
        ]);
        if dst == TypeId::F32 {
            self.ops.extend([F32ConvertI64U, F64PromoteF32, LocalGet(scale), F64Mul, F32DemoteF64]);
        } else {
            self.ops.extend([F64ConvertI64U, LocalGet(scale), F64Mul]);
        }
        Ok(())
    }

    pub(super) fn emit_int_to_fp(
        &mut self,
        src: ValueId,
        src_ty: TypeId,
        dst_ty: TypeId,
        signed: bool,
        depth: usize,
    ) -> Result<(), WasmError> {
        if dst_ty == TypeId::F16 {
            return self.emit_int_to_f16(src, src_ty, signed, depth);
        }
        if dst_ty == TypeId::F128 {
            return self.emit_int_to_f128(src, src_ty, signed, depth);
        }
        match (src_ty, dst_ty) {
            (TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32, TypeId::F32) => {
                if signed {
                    self.emit_int_signed(src, src_ty, depth)?;
                    self.ops.push(WasmOp::F32ConvertI32S);
                } else {
                    self.emit_int_unsigned(src, src_ty, depth)?;
                    self.ops.push(WasmOp::F32ConvertI32U);
                }
            }
            (TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32, TypeId::F64) => {
                if signed {
                    self.emit_int_signed(src, src_ty, depth)?;
                    self.ops.push(WasmOp::F64ConvertI32S);
                } else {
                    self.emit_int_unsigned(src, src_ty, depth)?;
                    self.ops.push(WasmOp::F64ConvertI32U);
                }
            }
            (TypeId::I128, TypeId::F32 | TypeId::F64) => self.emit_i128_to_fp(src, dst_ty, signed)?,
            (TypeId::I64, TypeId::F32) => {
                self.emit_val(src, depth)?;
                self.ops.push(if signed {
                    WasmOp::F32ConvertI64S
                } else {
                    WasmOp::F32ConvertI64U
                });
            }
            (TypeId::I64, TypeId::F64) => {
                self.emit_val(src, depth)?;
                self.ops.push(if signed {
                    WasmOp::F64ConvertI64S
                } else {
                    WasmOp::F64ConvertI64U
                });
            }
            _ => {
                return Err(WasmError::Unsupported(format!(
                    "int->fp `{src_ty}` -> `{dst_ty}`"
                )));
            }
        }
        Ok(())
    }

    pub(super) fn emit_fp_to_int(
        &mut self,
        src: ValueId,
        src_ty: TypeId,
        dst_ty: TypeId,
        signed: bool,
        sat: bool,
        depth: usize,
    ) -> Result<(), WasmError> {
        if src_ty == TypeId::F16 {
            return self.emit_f16_to_int(src, dst_ty, signed, sat, depth);
        }
        if src_ty == TypeId::F128 {
            return self.emit_f128_to_int(src, dst_ty, signed, sat);
        }
        let use_hw_sat = sat && self.env.features.nontrapping_fptoint;
        let use_sw_sat = sat && !self.env.features.nontrapping_fptoint;
        match (src_ty, dst_ty) {
            (TypeId::F32, TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32) => {
                self.emit_val(src, depth)?;
                if use_sw_sat {
                    self.emit_sw_sat_fp_to_i32(false, signed);
                } else {
                    self.ops.push(match (use_hw_sat, signed) {
                        (true, true) => WasmOp::I32TruncSatF32S,
                        (true, false) => WasmOp::I32TruncSatF32U,
                        (false, true) => WasmOp::I32TruncF32S,
                        (false, false) => WasmOp::I32TruncF32U,
                    });
                }
                if sat && dst_ty != TypeId::I32 {
                    self.clamp_sat_subword_i32(dst_ty, signed);
                }
                self.mask_subword_i32(dst_ty);
            }
            (TypeId::F64, TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32) => {
                self.emit_val(src, depth)?;
                if use_sw_sat {
                    self.emit_sw_sat_fp_to_i32(true, signed);
                } else {
                    self.ops.push(match (use_hw_sat, signed) {
                        (true, true) => WasmOp::I32TruncSatF64S,
                        (true, false) => WasmOp::I32TruncSatF64U,
                        (false, true) => WasmOp::I32TruncF64S,
                        (false, false) => WasmOp::I32TruncF64U,
                    });
                }
                if sat && dst_ty != TypeId::I32 {
                    self.clamp_sat_subword_i32(dst_ty, signed);
                }
                self.mask_subword_i32(dst_ty);
            }
            (TypeId::F32, TypeId::I64) => {
                self.emit_val(src, depth)?;
                if use_sw_sat {
                    self.emit_sw_sat_fp_to_i64(false, signed);
                } else {
                    self.ops.push(match (use_hw_sat, signed) {
                        (true, true) => WasmOp::I64TruncSatF32S,
                        (true, false) => WasmOp::I64TruncSatF32U,
                        (false, true) => WasmOp::I64TruncF32S,
                        (false, false) => WasmOp::I64TruncF32U,
                    });
                }
            }
            (TypeId::F64, TypeId::I64) => {
                self.emit_val(src, depth)?;
                if use_sw_sat {
                    self.emit_sw_sat_fp_to_i64(true, signed);
                } else {
                    self.ops.push(match (use_hw_sat, signed) {
                        (true, true) => WasmOp::I64TruncSatF64S,
                        (true, false) => WasmOp::I64TruncSatF64U,
                        (false, true) => WasmOp::I64TruncF64S,
                        (false, false) => WasmOp::I64TruncF64U,
                    });
                }
            }
            _ => {
                return Err(WasmError::Unsupported(format!(
                    "fp->int `{src_ty}` -> `{dst_ty}`"
                )));
            }
        }
        Ok(())
    }

    /// Software saturating float -> `i32`/`u32` conversion for MVP targets without
    /// `nontrapping_fptoint`: never traps on NaN, ±Inf, or out-of-range floats, and
    /// produces bit-exact IEEE-754 / Wasm `trunc_sat` results.
    pub(super) fn emit_sw_sat_fp_to_i32(&mut self, is_f64: bool, signed: bool) {
        let x = self.alloc_local(if is_f64 { ValType::F64 } else { ValType::F32 });
        let res = self.alloc_local(ValType::I32);
        self.ops.push(WasmOp::LocalSet(x));
        if signed {
            // NaN -> 0
            self.ops.push(WasmOp::LocalGet(x));
            self.ops.push(WasmOp::LocalGet(x));
            self.ops.push(if is_f64 { WasmOp::F64Ne } else { WasmOp::F32Ne });
            self.ops.push(WasmOp::IfEmpty);
            self.ops.push(WasmOp::I32Const(0));
            self.ops.push(WasmOp::LocalSet(res));
            self.ops.push(WasmOp::Else);
            // x <= -2^31 -> i32::MIN
            self.ops.push(WasmOp::LocalGet(x));
            self.ops.push(if is_f64 {
                WasmOp::F64Const((-2147483648.0f64).to_bits())
            } else {
                WasmOp::F32Const((-2147483648.0f32).to_bits())
            });
            self.ops.push(if is_f64 { WasmOp::F64Le } else { WasmOp::F32Le });
            self.ops.push(WasmOp::IfEmpty);
            self.ops.push(WasmOp::I32Const(i32::MIN));
            self.ops.push(WasmOp::LocalSet(res));
            self.ops.push(WasmOp::Else);
            // x >= upper -> i32::MAX (f64: 2147483647.0 exact; f32: 2147483648.0 exact)
            self.ops.push(WasmOp::LocalGet(x));
            self.ops.push(if is_f64 {
                WasmOp::F64Const(2147483647.0f64.to_bits())
            } else {
                WasmOp::F32Const(2147483648.0f32.to_bits())
            });
            self.ops.push(if is_f64 { WasmOp::F64Ge } else { WasmOp::F32Ge });
            self.ops.push(WasmOp::IfEmpty);
            self.ops.push(WasmOp::I32Const(i32::MAX));
            self.ops.push(WasmOp::LocalSet(res));
            self.ops.push(WasmOp::Else);
            self.ops.push(WasmOp::LocalGet(x));
            self.ops.push(if is_f64 {
                WasmOp::I32TruncF64S
            } else {
                WasmOp::I32TruncF32S
            });
            self.ops.push(WasmOp::LocalSet(res));
            self.ops.push(WasmOp::End);
            self.ops.push(WasmOp::End);
            self.ops.push(WasmOp::End);
        } else {
            // !(x > 0.0) handles NaN, -Inf, negative values, and ±0.0 -> 0u32
            self.ops.push(WasmOp::LocalGet(x));
            self.ops.push(if is_f64 {
                WasmOp::F64Const(0.0f64.to_bits())
            } else {
                WasmOp::F32Const(0.0f32.to_bits())
            });
            self.ops.push(if is_f64 { WasmOp::F64Gt } else { WasmOp::F32Gt });
            self.ops.push(WasmOp::IfEmpty);
            // x >= upper -> u32::MAX (f64: 4294967295.0 exact; f32: 4294967296.0 exact)
            self.ops.push(WasmOp::LocalGet(x));
            self.ops.push(if is_f64 {
                WasmOp::F64Const(4294967295.0f64.to_bits())
            } else {
                WasmOp::F32Const(4294967296.0f32.to_bits())
            });
            self.ops.push(if is_f64 { WasmOp::F64Ge } else { WasmOp::F32Ge });
            self.ops.push(WasmOp::IfEmpty);
            self.ops.push(WasmOp::I32Const(-1));
            self.ops.push(WasmOp::LocalSet(res));
            self.ops.push(WasmOp::Else);
            self.ops.push(WasmOp::LocalGet(x));
            self.ops.push(if is_f64 {
                WasmOp::I32TruncF64U
            } else {
                WasmOp::I32TruncF32U
            });
            self.ops.push(WasmOp::LocalSet(res));
            self.ops.push(WasmOp::End);
            self.ops.push(WasmOp::Else);
            self.ops.push(WasmOp::I32Const(0));
            self.ops.push(WasmOp::LocalSet(res));
            self.ops.push(WasmOp::End);
        }
        self.ops.push(WasmOp::LocalGet(res));
    }

    /// Software saturating float -> `i64`/`u64` conversion for MVP targets without
    /// `nontrapping_fptoint`.
    pub(super) fn emit_sw_sat_fp_to_i64(&mut self, is_f64: bool, signed: bool) {
        let x = self.alloc_local(if is_f64 { ValType::F64 } else { ValType::F32 });
        let res = self.alloc_local(ValType::I64);
        self.ops.push(WasmOp::LocalSet(x));
        if signed {
            self.ops.push(WasmOp::LocalGet(x));
            self.ops.push(WasmOp::LocalGet(x));
            self.ops.push(if is_f64 { WasmOp::F64Ne } else { WasmOp::F32Ne });
            self.ops.push(WasmOp::IfEmpty);
            self.ops.push(WasmOp::I64Const(0));
            self.ops.push(WasmOp::LocalSet(res));
            self.ops.push(WasmOp::Else);
            // x <= -2^63 -> i64::MIN
            self.ops.push(WasmOp::LocalGet(x));
            self.ops.push(if is_f64 {
                WasmOp::F64Const((-9223372036854775808.0f64).to_bits())
            } else {
                WasmOp::F32Const((-9223372036854775808.0f32).to_bits())
            });
            self.ops.push(if is_f64 { WasmOp::F64Le } else { WasmOp::F32Le });
            self.ops.push(WasmOp::IfEmpty);
            self.ops.push(WasmOp::I64Const(i64::MIN));
            self.ops.push(WasmOp::LocalSet(res));
            self.ops.push(WasmOp::Else);
            // x >= +2^63 -> i64::MAX (strictly below 2^63 fits in i64 for both f32 and f64)
            self.ops.push(WasmOp::LocalGet(x));
            self.ops.push(if is_f64 {
                WasmOp::F64Const(9223372036854775808.0f64.to_bits())
            } else {
                WasmOp::F32Const(9223372036854775808.0f32.to_bits())
            });
            self.ops.push(if is_f64 { WasmOp::F64Ge } else { WasmOp::F32Ge });
            self.ops.push(WasmOp::IfEmpty);
            self.ops.push(WasmOp::I64Const(i64::MAX));
            self.ops.push(WasmOp::LocalSet(res));
            self.ops.push(WasmOp::Else);
            self.ops.push(WasmOp::LocalGet(x));
            self.ops.push(if is_f64 {
                WasmOp::I64TruncF64S
            } else {
                WasmOp::I64TruncF32S
            });
            self.ops.push(WasmOp::LocalSet(res));
            self.ops.push(WasmOp::End);
            self.ops.push(WasmOp::End);
            self.ops.push(WasmOp::End);
        } else {
            self.ops.push(WasmOp::LocalGet(x));
            self.ops.push(if is_f64 {
                WasmOp::F64Const(0.0f64.to_bits())
            } else {
                WasmOp::F32Const(0.0f32.to_bits())
            });
            self.ops.push(if is_f64 { WasmOp::F64Gt } else { WasmOp::F32Gt });
            self.ops.push(WasmOp::IfEmpty);
            // x >= 2^64 -> u64::MAX (strictly below 2^64 fits in u64 for both f32 and f64)
            self.ops.push(WasmOp::LocalGet(x));
            self.ops.push(if is_f64 {
                WasmOp::F64Const(18446744073709551616.0f64.to_bits())
            } else {
                WasmOp::F32Const(18446744073709551616.0f32.to_bits())
            });
            self.ops.push(if is_f64 { WasmOp::F64Ge } else { WasmOp::F32Ge });
            self.ops.push(WasmOp::IfEmpty);
            self.ops.push(WasmOp::I64Const(-1));
            self.ops.push(WasmOp::LocalSet(res));
            self.ops.push(WasmOp::Else);
            self.ops.push(WasmOp::LocalGet(x));
            self.ops.push(if is_f64 {
                WasmOp::I64TruncF64U
            } else {
                WasmOp::I64TruncF32U
            });
            self.ops.push(WasmOp::LocalSet(res));
            self.ops.push(WasmOp::End);
            self.ops.push(WasmOp::Else);
            self.ops.push(WasmOp::I64Const(0));
            self.ops.push(WasmOp::LocalSet(res));
            self.ops.push(WasmOp::End);
        }
        self.ops.push(WasmOp::LocalGet(res));
    }

    pub(super) fn clamp_sat_subword_i32(&mut self, dst_ty: TypeId, signed: bool) {
        let Some(bits) = dst_ty.int_bits() else {
            return;
        };
        let x = self.alloc_local(ValType::I32);
        self.ops.push(WasmOp::LocalSet(x));
        if signed {
            let min = -(1i32 << (bits - 1));
            let max = (1i32 << (bits - 1)) - 1;
            // x = if x < min { min } else if x > max { max } else { x }
            self.ops.push(WasmOp::I32Const(min));
            self.ops.push(WasmOp::I32Const(max));
            self.ops.push(WasmOp::LocalGet(x));
            self.ops.push(WasmOp::LocalGet(x));
            self.ops.push(WasmOp::I32Const(max));
            self.ops.push(WasmOp::I32GtS);
            self.ops.push(WasmOp::Select);
            self.ops.push(WasmOp::LocalGet(x));
            self.ops.push(WasmOp::I32Const(min));
            self.ops.push(WasmOp::I32LtS);
            self.ops.push(WasmOp::Select);
        } else {
            let max = ((1u32 << bits) - 1) as i32;
            self.ops.push(WasmOp::I32Const(max));
            self.ops.push(WasmOp::LocalGet(x));
            self.ops.push(WasmOp::LocalGet(x));
            self.ops.push(WasmOp::I32Const(max));
            self.ops.push(WasmOp::I32GtU);
            self.ops.push(WasmOp::Select);
        }
    }

    pub(super) fn memarg(align: u32, max_align_log2: u32, offset: u32) -> MemArg {
        let log2 = align.max(1).trailing_zeros().min(max_align_log2);
        MemArg {
            align_log2: log2,
            offset,
        }
    }

    pub(super) fn emit_load(
        &mut self,
        ptr: ValueId,
        ty: TypeId,
        align: u32,
        depth: usize,
    ) -> Result<(), WasmError> {
        match ty {
            TypeId::I1 | TypeId::I8 => {
                self.emit_val(ptr, depth)?;
                self.ops.push(WasmOp::I32Load8U(Self::memarg(align, 0, 0)));
                if ty == TypeId::I1 {
                    self.mask_subword_i32(TypeId::I1);
                }
            }
            TypeId::I16 | TypeId::F16 => {
                self.emit_val(ptr, depth)?;
                self.ops.push(WasmOp::I32Load16U(Self::memarg(align, 1, 0)));
            }
            TypeId::I32 | TypeId::PTR => {
                self.emit_val(ptr, depth)?;
                self.ops.push(WasmOp::I32Load(Self::memarg(align, 2, 0)));
            }
            TypeId::I64 => {
                self.emit_val(ptr, depth)?;
                self.ops.push(WasmOp::I64Load(Self::memarg(align, 3, 0)));
            }
            TypeId::F32 => {
                self.emit_val(ptr, depth)?;
                self.ops.push(WasmOp::F32Load(Self::memarg(align, 2, 0)));
            }
            TypeId::F64 => {
                self.emit_val(ptr, depth)?;
                self.ops.push(WasmOp::F64Load(Self::memarg(align, 3, 0)));
            }
            TypeId::I128 | TypeId::F128 => {
                let pl = self.alloc_local(ValType::I32);
                self.emit_val(ptr, depth)?;
                self.ops.push(WasmOp::LocalTee(pl));
                self.ops.push(WasmOp::I64Load(Self::memarg(align, 3, 0)));
                self.ops.push(WasmOp::LocalGet(pl));
                self.ops.push(WasmOp::I64Load(Self::memarg(align, 3, 8)));
            }
            other if other.is_vec() => {
                return self.emit_vec_load(ptr, other, align, depth);
            }
            _ => {
                return Err(WasmError::Unsupported(format!("Load of type `{ty}`")));
            }
        }
        Ok(())
    }

    pub(super) fn emit_store(
        &mut self,
        ptr: ValueId,
        val: ValueId,
        ty: TypeId,
        align: u32,
    ) -> Result<(), WasmError> {
        match ty {
            TypeId::I1 | TypeId::I8 => {
                self.emit_val(ptr, 0)?;
                self.emit_int_unsigned(val, ty, 0)?;
                self.ops.push(WasmOp::I32Store8(Self::memarg(align, 0, 0)));
            }
            TypeId::I16 | TypeId::F16 => {
                self.emit_val(ptr, 0)?;
                self.emit_val(val, 0)?;
                self.ops.push(WasmOp::I32Store16(Self::memarg(align, 1, 0)));
            }
            TypeId::I32 | TypeId::PTR => {
                self.emit_val(ptr, 0)?;
                self.emit_val(val, 0)?;
                self.ops.push(WasmOp::I32Store(Self::memarg(align, 2, 0)));
            }
            TypeId::I64 => {
                self.emit_val(ptr, 0)?;
                self.emit_val(val, 0)?;
                self.ops.push(WasmOp::I64Store(Self::memarg(align, 3, 0)));
            }
            TypeId::F32 => {
                self.emit_val(ptr, 0)?;
                self.emit_val(val, 0)?;
                self.ops.push(WasmOp::F32Store(Self::memarg(align, 2, 0)));
            }
            TypeId::F64 => {
                self.emit_val(ptr, 0)?;
                self.emit_val(val, 0)?;
                self.ops.push(WasmOp::F64Store(Self::memarg(align, 3, 0)));
            }
            TypeId::I128 | TypeId::F128 => {
                let pl = self.alloc_local(ValType::I32);
                let (vlo, vhi) = self.emit_val_lo_hi(val)?;
                self.emit_val(ptr, 0)?;
                self.ops.push(WasmOp::LocalTee(pl));
                self.ops.push(WasmOp::LocalGet(vlo));
                self.ops.push(WasmOp::I64Store(Self::memarg(align, 3, 0)));
                self.ops.push(WasmOp::LocalGet(pl));
                self.ops.push(WasmOp::LocalGet(vhi));
                self.ops.push(WasmOp::I64Store(Self::memarg(align, 3, 8)));
            }
            other if other.is_vec() => {
                return self.emit_vec_store(ptr, val, other, align);
            }
            _ => {
                return Err(WasmError::Unsupported(format!("Store of type `{ty}`")));
            }
        }
        Ok(())
    }

    pub(super) fn emit_len_i32(&mut self, len: ValueId) -> Result<(), WasmError> {
        let len_ty = self.func.values[len.index()].ty;
        self.emit_val(len, 0)?;
        if len_ty == TypeId::I64 {
            self.ops.push(WasmOp::I32WrapI64);
        }
        Ok(())
    }

    pub(super) fn emit_memcpy_or_move(
        &mut self,
        dst: ValueId,
        src: ValueId,
        len: ValueId,
        is_memmove: bool,
    ) -> Result<(), WasmError> {
        if self.env.features.bulk_memory {
            self.emit_val(dst, 0)?;
            self.emit_val(src, 0)?;
            self.emit_len_i32(len)?;
            self.ops.push(WasmOp::MemoryCopy);
            return Ok(());
        }
        // Loop fallback when `bulk_memory` is disabled.
        let dl = self.alloc_local(ValType::I32);
        let sl = self.alloc_local(ValType::I32);
        let nl = self.alloc_local(ValType::I32);
        let idx = self.alloc_local(ValType::I32);
        self.emit_val(dst, 0)?;
        self.ops.push(WasmOp::LocalSet(dl));
        self.emit_val(src, 0)?;
        self.ops.push(WasmOp::LocalSet(sl));
        self.emit_len_i32(len)?;
        self.ops.push(WasmOp::LocalSet(nl));

        if is_memmove {
            // If dst >u src, copy backwards; else copy forwards.
            self.ops.push(WasmOp::LocalGet(dl));
            self.ops.push(WasmOp::LocalGet(sl));
            self.ops.push(WasmOp::I32GtU);
            self.ops.push(WasmOp::IfEmpty);
            // Backward loop: idx = nl; while idx != 0 { idx -= 1; dst[idx] = src[idx]; }
            self.ops.push(WasmOp::LocalGet(nl));
            self.ops.push(WasmOp::LocalSet(idx));
            self.ops.push(WasmOp::BlockEmpty);
            self.ops.push(WasmOp::LoopEmpty);
            self.ops.push(WasmOp::LocalGet(idx));
            self.ops.push(WasmOp::I32Eqz);
            self.ops.push(WasmOp::BrIf(1));
            self.ops.push(WasmOp::LocalGet(idx));
            self.ops.push(WasmOp::I32Const(1));
            self.ops.push(WasmOp::I32Sub);
            self.ops.push(WasmOp::LocalSet(idx));
            self.ops.push(WasmOp::LocalGet(dl));
            self.ops.push(WasmOp::LocalGet(idx));
            self.ops.push(WasmOp::I32Add);
            self.ops.push(WasmOp::LocalGet(sl));
            self.ops.push(WasmOp::LocalGet(idx));
            self.ops.push(WasmOp::I32Add);
            self.ops.push(WasmOp::I32Load8U(MemArg {
                align_log2: 0,
                offset: 0,
            }));
            self.ops.push(WasmOp::I32Store8(MemArg {
                align_log2: 0,
                offset: 0,
            }));
            self.ops.push(WasmOp::Br(0));
            self.ops.push(WasmOp::End);
            self.ops.push(WasmOp::End);
            self.ops.push(WasmOp::Else);
        }

        // Forward loop: idx = 0; while idx <u nl { dst[idx] = src[idx]; idx += 1; }
        self.ops.push(WasmOp::I32Const(0));
        self.ops.push(WasmOp::LocalSet(idx));
        self.ops.push(WasmOp::BlockEmpty);
        self.ops.push(WasmOp::LoopEmpty);
        self.ops.push(WasmOp::LocalGet(idx));
        self.ops.push(WasmOp::LocalGet(nl));
        self.ops.push(WasmOp::I32GeU);
        self.ops.push(WasmOp::BrIf(1));
        self.ops.push(WasmOp::LocalGet(dl));
        self.ops.push(WasmOp::LocalGet(idx));
        self.ops.push(WasmOp::I32Add);
        self.ops.push(WasmOp::LocalGet(sl));
        self.ops.push(WasmOp::LocalGet(idx));
        self.ops.push(WasmOp::I32Add);
        self.ops.push(WasmOp::I32Load8U(MemArg {
            align_log2: 0,
            offset: 0,
        }));
        self.ops.push(WasmOp::I32Store8(MemArg {
            align_log2: 0,
            offset: 0,
        }));
        self.ops.push(WasmOp::LocalGet(idx));
        self.ops.push(WasmOp::I32Const(1));
        self.ops.push(WasmOp::I32Add);
        self.ops.push(WasmOp::LocalSet(idx));
        self.ops.push(WasmOp::Br(0));
        self.ops.push(WasmOp::End);
        self.ops.push(WasmOp::End);

        if is_memmove {
            self.ops.push(WasmOp::End);
        }
        Ok(())
    }

    pub(super) fn emit_memset(&mut self, dst: ValueId, byte: ValueId, len: ValueId) -> Result<(), WasmError> {
        if self.env.features.bulk_memory {
            self.emit_val(dst, 0)?;
            self.emit_int_unsigned(byte, TypeId::I8, 0)?;
            self.emit_len_i32(len)?;
            self.ops.push(WasmOp::MemoryFill);
            return Ok(());
        }
        let dl = self.alloc_local(ValType::I32);
        let bl = self.alloc_local(ValType::I32);
        let nl = self.alloc_local(ValType::I32);
        let idx = self.alloc_local(ValType::I32);
        self.emit_val(dst, 0)?;
        self.ops.push(WasmOp::LocalSet(dl));
        self.emit_int_unsigned(byte, TypeId::I8, 0)?;
        self.ops.push(WasmOp::LocalSet(bl));
        self.emit_len_i32(len)?;
        self.ops.push(WasmOp::LocalSet(nl));
        self.ops.push(WasmOp::I32Const(0));
        self.ops.push(WasmOp::LocalSet(idx));

        self.ops.push(WasmOp::BlockEmpty);
        self.ops.push(WasmOp::LoopEmpty);
        self.ops.push(WasmOp::LocalGet(idx));
        self.ops.push(WasmOp::LocalGet(nl));
        self.ops.push(WasmOp::I32GeU);
        self.ops.push(WasmOp::BrIf(1));
        self.ops.push(WasmOp::LocalGet(dl));
        self.ops.push(WasmOp::LocalGet(idx));
        self.ops.push(WasmOp::I32Add);
        self.ops.push(WasmOp::LocalGet(bl));
        self.ops.push(WasmOp::I32Store8(MemArg {
            align_log2: 0,
            offset: 0,
        }));
        self.ops.push(WasmOp::LocalGet(idx));
        self.ops.push(WasmOp::I32Const(1));
        self.ops.push(WasmOp::I32Add);
        self.ops.push(WasmOp::LocalSet(idx));
        self.ops.push(WasmOp::Br(0));
        self.ops.push(WasmOp::End);
        self.ops.push(WasmOp::End);
        Ok(())
    }

    pub(super) fn emit_atomic_rmw(&mut self, inst: &Inst, ty: TypeId) -> Result<(), WasmError> {
        let rmw = AtomicRmwOp::from_u16(inst.aux)
            .ok_or_else(|| WasmError::InvalidIr("invalid AtomicRmwOp".into()))?;
        let ops = self.func.inst_raw_operands(inst);
        let ptr = ValueId::new(ops[0]);
        let val = ValueId::new(ops[1]);
        let align = ops.get(2).copied().unwrap_or(1).max(1);

        let vt = match ty {
            TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::PTR => ValType::I32,
            TypeId::I64 => ValType::I64,
            _ => return Err(WasmError::Unsupported(format!("AtomicRmw on `{ty}`"))),
        };
        let pl = self.alloc_local(ValType::I32);
        let old = self.alloc_local(vt);
        let rhs = self.alloc_local(vt);
        let newv = self.alloc_local(vt);

        self.emit_val(ptr, 0)?;
        self.ops.push(WasmOp::LocalSet(pl));
        self.emit_val(val, 0)?;
        self.ops.push(WasmOp::LocalSet(rhs));

        // Load old value
        self.ops.push(WasmOp::LocalGet(pl));
        match ty {
            TypeId::I8 => self.ops.push(WasmOp::I32Load8U(Self::memarg(align, 0, 0))),
            TypeId::I16 => self.ops.push(WasmOp::I32Load16U(Self::memarg(align, 1, 0))),
            TypeId::I32 | TypeId::PTR => self.ops.push(WasmOp::I32Load(Self::memarg(align, 2, 0))),
            TypeId::I64 => self.ops.push(WasmOp::I64Load(Self::memarg(align, 3, 0))),
            _ => unreachable!(),
        }
        self.ops.push(WasmOp::LocalSet(old));

        // Compute new value (single-threaded Wasm semantics)
        match (vt, rmw) {
            (_, AtomicRmwOp::Xchg) => self.ops.push(WasmOp::LocalGet(rhs)),
            (ValType::I32, AtomicRmwOp::Add) => {
                self.ops.push(WasmOp::LocalGet(old));
                self.ops.push(WasmOp::LocalGet(rhs));
                self.ops.push(WasmOp::I32Add);
            }
            (ValType::I32, AtomicRmwOp::Sub) => {
                self.ops.push(WasmOp::LocalGet(old));
                self.ops.push(WasmOp::LocalGet(rhs));
                self.ops.push(WasmOp::I32Sub);
            }
            (ValType::I32, AtomicRmwOp::And) => {
                self.ops.push(WasmOp::LocalGet(old));
                self.ops.push(WasmOp::LocalGet(rhs));
                self.ops.push(WasmOp::I32And);
            }
            (ValType::I32, AtomicRmwOp::Nand) => {
                self.ops.push(WasmOp::LocalGet(old));
                self.ops.push(WasmOp::LocalGet(rhs));
                self.ops.push(WasmOp::I32And);
                self.ops.push(WasmOp::I32Const(-1));
                self.ops.push(WasmOp::I32Xor);
            }
            (ValType::I32, AtomicRmwOp::Or) => {
                self.ops.push(WasmOp::LocalGet(old));
                self.ops.push(WasmOp::LocalGet(rhs));
                self.ops.push(WasmOp::I32Or);
            }
            (ValType::I32, AtomicRmwOp::Xor) => {
                self.ops.push(WasmOp::LocalGet(old));
                self.ops.push(WasmOp::LocalGet(rhs));
                self.ops.push(WasmOp::I32Xor);
            }
            (ValType::I64, AtomicRmwOp::Add) => {
                self.ops.push(WasmOp::LocalGet(old));
                self.ops.push(WasmOp::LocalGet(rhs));
                self.ops.push(WasmOp::I64Add);
            }
            (ValType::I64, AtomicRmwOp::Sub) => {
                self.ops.push(WasmOp::LocalGet(old));
                self.ops.push(WasmOp::LocalGet(rhs));
                self.ops.push(WasmOp::I64Sub);
            }
            (ValType::I64, AtomicRmwOp::And) => {
                self.ops.push(WasmOp::LocalGet(old));
                self.ops.push(WasmOp::LocalGet(rhs));
                self.ops.push(WasmOp::I64And);
            }
            (ValType::I64, AtomicRmwOp::Nand) => {
                self.ops.push(WasmOp::LocalGet(old));
                self.ops.push(WasmOp::LocalGet(rhs));
                self.ops.push(WasmOp::I64And);
                self.ops.push(WasmOp::I64Const(-1));
                self.ops.push(WasmOp::I64Xor);
            }
            (ValType::I64, AtomicRmwOp::Or) => {
                self.ops.push(WasmOp::LocalGet(old));
                self.ops.push(WasmOp::LocalGet(rhs));
                self.ops.push(WasmOp::I64Or);
            }
            (ValType::I64, AtomicRmwOp::Xor) => {
                self.ops.push(WasmOp::LocalGet(old));
                self.ops.push(WasmOp::LocalGet(rhs));
                self.ops.push(WasmOp::I64Xor);
            }
            _ => {
                return Err(WasmError::Unsupported(format!(
                    "AtomicRmw {rmw:?} on `{ty}`"
                )));
            }
        }
        self.ops.push(WasmOp::LocalSet(newv));

        // Store new value
        self.ops.push(WasmOp::LocalGet(pl));
        self.ops.push(WasmOp::LocalGet(newv));
        match ty {
            TypeId::I8 => self.ops.push(WasmOp::I32Store8(Self::memarg(align, 0, 0))),
            TypeId::I16 => self.ops.push(WasmOp::I32Store16(Self::memarg(align, 1, 0))),
            TypeId::I32 | TypeId::PTR => self.ops.push(WasmOp::I32Store(Self::memarg(align, 2, 0))),
            TypeId::I64 => self.ops.push(WasmOp::I64Store(Self::memarg(align, 3, 0))),
            _ => unreachable!(),
        }

        // Return old value
        self.ops.push(WasmOp::LocalGet(old));
        Ok(())
    }

    pub(super) fn emit_atomic_cmpxchg(&mut self, inst: &Inst, res_ty: TypeId) -> Result<(), WasmError> {
        let Some((val_ty, _)) = res_ty.pair_elements() else {
            return Err(WasmError::InvalidIr("AtomicCmpXchg expects pair".into()));
        };
        let ops = self.func.inst_raw_operands(inst);
        let ptr = ValueId::new(ops[0]);
        let expected = ValueId::new(ops[1]);
        let desired = ValueId::new(ops[2]);
        let align = ops.get(3).copied().unwrap_or(1).max(1);

        let vt = match val_ty {
            TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::PTR => ValType::I32,
            TypeId::I64 => ValType::I64,
            _ => {
                return Err(WasmError::Unsupported(format!(
                    "AtomicCmpXchg on `{val_ty}`"
                )));
            }
        };
        let pl = self.alloc_local(ValType::I32);
        let old = self.alloc_local(vt);
        let eq = self.alloc_local(ValType::I32);

        self.emit_val(ptr, 0)?;
        self.ops.push(WasmOp::LocalTee(pl));
        match val_ty {
            TypeId::I8 => self.ops.push(WasmOp::I32Load8U(Self::memarg(align, 0, 0))),
            TypeId::I16 => self.ops.push(WasmOp::I32Load16U(Self::memarg(align, 1, 0))),
            TypeId::I32 | TypeId::PTR => self.ops.push(WasmOp::I32Load(Self::memarg(align, 2, 0))),
            TypeId::I64 => self.ops.push(WasmOp::I64Load(Self::memarg(align, 3, 0))),
            _ => unreachable!(),
        }
        self.ops.push(WasmOp::LocalTee(old));
        if vt == ValType::I32 {
            self.emit_int_unsigned(expected, val_ty, 0)?;
            self.ops.push(WasmOp::I32Eq);
        } else {
            self.emit_val(expected, 0)?;
            self.ops.push(WasmOp::I64Eq);
        }
        self.ops.push(WasmOp::LocalTee(eq));
        self.ops.push(WasmOp::IfEmpty);
        self.ops.push(WasmOp::LocalGet(pl));
        self.emit_val(desired, 0)?;
        match val_ty {
            TypeId::I8 => self.ops.push(WasmOp::I32Store8(Self::memarg(align, 0, 0))),
            TypeId::I16 => self.ops.push(WasmOp::I32Store16(Self::memarg(align, 1, 0))),
            TypeId::I32 | TypeId::PTR => self.ops.push(WasmOp::I32Store(Self::memarg(align, 2, 0))),
            TypeId::I64 => self.ops.push(WasmOp::I64Store(Self::memarg(align, 3, 0))),
            _ => unreachable!(),
        }
        self.ops.push(WasmOp::End);
        self.ops.push(WasmOp::LocalGet(old));
        self.ops.push(WasmOp::LocalGet(eq));
        Ok(())
    }
}
