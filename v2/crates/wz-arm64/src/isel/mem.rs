//! Memory access lowering: loads/stores, address folding, pointer offsets,
//! `memcpy`/`memmove`/`memset`, and LSE atomics.

use wz_ir::{AtomicOrder, AtomicRmwOp, Inst, Opcode, TypeId, ValueId, VecWidth};
use wz_regalloc::{Constraint, Operand, VReg};

use super::{HelperId, Lower, int_bits};
use crate::CodegenError;
use crate::abi::Part;
use crate::enc::{
    A64Inst, AddSubOp, AddrMode, AtomicOp, CcmpRhs, Cond, CondCmpOp, Extend, FpMemSize, FpSize,
    Gpr, LdStOp, MemSize, RegExtend, Shift, Size,
};
use crate::regs::px;
use crate::vcode::{MBase, MKind, MemOp, OpList, def_fixed, use_fixed};

/// Largest constant-length `memcpy`/`memset` expanded inline at `-O0`/`-O1`/`-Os`.
const INLINE_COPY_MAX: u64 = 64;
/// Largest constant-length `memcpy` expanded inline at `-O2`/`-O3` via NEON `ldp q`/`stp q` waves.
const INLINE_COPY_MAX_OPT: u64 = 256;
/// Largest constant-length `memset` expanded inline at `-O2`/`-O3`.
const INLINE_MEMSET_MAX_OPT: u64 = 128;
/// Largest non-cold zero `memset` expanded inline at `-O2`/`-O3` via `stp q, q` (<= 16 insns).
const INLINE_MEMSET_ZERO_MAX_OPT: u64 = 512;
/// Largest constant-length `memmove` expanded inline at `-O0`/`-O1`/`-Os`.
const INLINE_MOVE_MAX: u64 = 32;
/// Largest constant-length `memmove` expanded inline at `-O2`/`-O3` (overlap-safe Q-reg sequence).
const INLINE_MOVE_MAX_OPT: u64 = 64;

/// A folded address: base plus constant byte offset.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Addr {
    pub base: MBase,
    pub reg: Option<VReg>,
    pub off: i64,
}

/// Memory access kind for a scalar type.
fn scalar_memop(ty: TypeId, load: bool) -> Result<MemOp, CodegenError> {
    Ok(match ty {
        TypeId::I1 | TypeId::I8 => MemOp::Int(if load { LdStOp::Ldrb } else { LdStOp::Strb }),
        TypeId::I16 => MemOp::Int(if load { LdStOp::Ldrh } else { LdStOp::Strh }),
        TypeId::I32 => MemOp::Int(if load { LdStOp::LdrW } else { LdStOp::StrW }),
        TypeId::I64 | TypeId::PTR => MemOp::Int(if load { LdStOp::LdrX } else { LdStOp::StrX }),
        TypeId::F16 => MemOp::Fp(FpMemSize::H),
        TypeId::F32 => MemOp::Fp(FpMemSize::S),
        TypeId::F64 => MemOp::Fp(FpMemSize::D),
        t if t.is_vec() => match t.vec_info() {
            Some((VecWidth::V128, _, _)) => MemOp::Fp(FpMemSize::Q),
            _ => return Err(CodegenError::unsupported(&format!("SIMD load/store of {t}"))),
        },
        t => return Err(CodegenError::unsupported(&format!("load/store of {t}"))),
    })
}

pub(crate) fn mem_size(bits: u8) -> MemSize {
    match bits {
        0..=8 => MemSize::B,
        9..=16 => MemSize::H,
        17..=32 => MemSize::W,
        _ => MemSize::X,
    }
}

impl Lower<'_> {
    /// Folds `AddrOfSlot` / constant `PtrOffset` chains into an address.
    pub(crate) fn addr_of(&mut self, p: ValueId) -> Result<Addr, CodegenError> {
        let mut off: i64 = 0;
        let mut cur = p;
        for _ in 0..4 {
            let Some(def) = self.def_inst(cur) else { break };
            match def.op {
                Opcode::AddrOfSlot => {
                    let slot = self.f.inst_raw_operands(def)[0];
                    return Ok(Addr {
                        base: MBase::Frame(slot),
                        reg: None,
                        off,
                    });
                }
                Opcode::PtrOffset => {
                    let ops = self.f.inst_raw_operands(def);
                    let o = ValueId::new(ops[1]);
                    let Some(c) = self.const_offset(o) else { break };
                    let Some(n) = off.checked_add(c) else { break };
                    if n.unsigned_abs() > (1 << 24) {
                        break;
                    }
                    off = n;
                    cur = ValueId::new(ops[0]);
                }
                _ => break,
            }
        }
        if cur == p {
            off = 0;
        }
        let r = self.reg(cur)?;
        Ok(Addr {
            base: MBase::Reg,
            reg: Some(r),
            off,
        })
    }

    /// Returns the base register value that `addr_of(p)` will materialize via `self.reg`,
    /// or `None` when `addr_of(p)` folds all the way to `MBase::Frame(slot)`.
    pub(crate) fn addr_chain_reg_base(&self, p: ValueId) -> Option<ValueId> {
        let mut off: i64 = 0;
        let mut cur = p;
        for _ in 0..4 {
            let Some(def) = self.def_inst(cur) else { break };
            match def.op {
                Opcode::AddrOfSlot => return None,
                Opcode::PtrOffset => {
                    let ops = self.f.inst_raw_operands(def);
                    let o = ValueId::new(ops[1]);
                    let Some(c) = self.const_offset(o) else { break };
                    let Some(n) = off.checked_add(c) else { break };
                    if n.unsigned_abs() > (1 << 24) {
                        break;
                    }
                    off = n;
                    cur = ValueId::new(ops[0]);
                }
                _ => break,
            }
        }
        Some(cur)
    }

    /// Sign-extended constant value of a `PtrOffset` offset operand.
    pub(crate) fn const_offset(&self, o: ValueId) -> Option<i64> {
        let c = self.ir_const_int(o)?;
        let bits = int_bits(self.ty(o))?;
        Some(match bits {
            32 => c as u32 as i32 as i64,
            64 => c as u64 as i64,
            _ => return None,
        })
    }

    /// Emits one memory access of `data` at `addr + extra`.
    pub(crate) fn mem(&mut self, load: bool, op: MemOp, data: VReg, addr: &Addr, extra: i64) {
        self.mem_with_volatile(load, op, data, addr, extra, false);
    }

    pub(crate) fn mem_with_volatile(
        &mut self,
        load: bool,
        op: MemOp,
        data: VReg,
        addr: &Addr,
        extra: i64,
        volatile: bool,
    ) {
        let mut o = OpList::default();
        o.raw(if load {
            Operand::Def(data, Constraint::AnyReg)
        } else {
            Operand::Use(data, Constraint::AnyReg)
        });
        if let Some(r) = addr.reg {
            o.raw(Operand::Use(r, Constraint::AnyReg));
        }
        self.emit(
            MKind::Mem {
                load,
                op,
                base: addr.base,
                off: addr.off + extra,
                volatile,
                zero: false,
            },
            o,
        );
    }

    /// Emits an integer store of `wzr`/`xzr` at `addr + extra` without allocating a register.
    pub(crate) fn mem_zero(&mut self, op: LdStOp, addr: &Addr, extra: i64, volatile: bool) {
        let mut o = OpList::default();
        if let Some(r) = addr.reg {
            o.raw(Operand::Use(r, Constraint::AnyReg));
        }
        self.emit(
            MKind::Mem {
                load: false,
                op: MemOp::Int(op),
                base: addr.base,
                off: addr.off + extra,
                volatile,
                zero: true,
            },
            o,
        );
    }

    pub(crate) fn load_in_arg(&mut self, v: VReg, off: u32, size: u32, p: Part) {
        let op = match (p, size) {
            (Part::Vec, _) => MemOp::Fp(FpMemSize::Q),
            (Part::Fp(FpSize::H), _) => MemOp::Fp(FpMemSize::H),
            (Part::Fp(FpSize::S), _) => MemOp::Fp(FpMemSize::S),
            (Part::Fp(_), _) => MemOp::Fp(FpMemSize::D),
            (Part::Gpr, 1) => MemOp::Int(LdStOp::Ldrb),
            (Part::Gpr, 2) => MemOp::Int(LdStOp::Ldrh),
            (Part::Gpr, 4) => MemOp::Int(LdStOp::LdrW),
            (Part::Gpr, _) => MemOp::Int(LdStOp::LdrX),
        };
        let addr = Addr {
            base: MBase::InArg,
            reg: None,
            off: i64::from(off),
        };
        self.mem(true, op, v, &addr, 0);
    }

    /// Attempts to decompose an index operand `off_v` into `(idx_val, extend, shifted)`
    /// for AArch64 register-offset addressing (`[base, idx{, lsl #k}]`, `[base, w_idx, uxtw{#k}]`,
    /// or `[base, w_idx, sxtw{#k}]`).
    fn match_reg_index(
        &self,
        off_v: ValueId,
        access_bytes: u32,
        same_block: bool,
        ptr_bb: wz_ir::BlockId,
    ) -> Option<(ValueId, RegExtend, bool)> {
        let off_bits = int_bits(self.ty(off_v)).unwrap_or(64);
        if off_bits == 32 {
            if self.is_fused(off_v) {
                return None;
            }
            if !same_block && matches!(self.vals[off_v.index()], super::ValState::Unset) {
                return None;
            }
            return Some((off_v, RegExtend::Sxtw, false));
        }
        if off_bits != 64 {
            return None;
        }
        let can_use_inner = |inner: ValueId| -> bool {
            !self.is_fused(inner)
                && (same_block
                    || matches!(
                        self.vals[inner.index()],
                        super::ValState::Reg1(_) | super::ValState::Regs(_)
                    ))
        };
        let is_clean_zext_subword = |v: ValueId| -> bool {
            let ty = self.ty(v);
            if !matches!(ty, TypeId::I8 | TypeId::I16) || self.is_low_bits_only(v) {
                return false;
            }
            let Some(sdef) = self.def_inst(v) else {
                return false;
            };
            match sdef.op {
                Opcode::Load => true,
                Opcode::And => {
                    let sops = self.f.inst_raw_operands(sdef);
                    let max_mask: u128 = if ty == TypeId::I8 { 0xff } else { 0xffff };
                    sops.len() == 2
                        && (self
                            .ir_const_int(ValueId::new(sops[0]))
                            .is_some_and(|c| c <= max_mask)
                            || self
                                .ir_const_int(ValueId::new(sops[1]))
                                .is_some_and(|c| c <= max_mask))
                }
                _ => false,
            }
        };
        let match_and_u32 = |v: ValueId| -> Option<ValueId> {
            let def = self.def_inst(v)?;
            if def.op != Opcode::And {
                return None;
            }
            let ops = self.f.inst_raw_operands(def);
            if ops.len() != 2 {
                return None;
            }
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if self.ir_const_int(b) == Some(0xffff_ffff)
                && int_bits(self.ty(a)).is_some_and(|bits| matches!(bits, 32 | 64))
            {
                Some(a)
            } else if self.ir_const_int(a) == Some(0xffff_ffff)
                && int_bits(self.ty(b)).is_some_and(|bits| matches!(bits, 32 | 64))
            {
                Some(b)
            } else {
                None
            }
        };
        let log2 = access_bytes.trailing_zeros();
        if let Some(odef) = self.def_inst(off_v) {
            let in_ptr_bb = self.in_block(off_v, ptr_bb);
            let oops = self.f.inst_raw_operands(odef);
            // Helper: unwrap optional `ZExt`/`SExt` from 32-bit index, clean `ZExt(Load|And)`
            // from `i8`/`i16`, or `And(x, 0xffff_ffff)`.
            let unwrap_ext32 = |v: ValueId| -> (ValueId, RegExtend) {
                if let Some(edef) = self.def_inst(v) {
                    if matches!(edef.op, Opcode::ZExt | Opcode::SExt) {
                        let inner = ValueId::new(self.f.inst_raw_operands(edef)[0]);
                        if int_bits(self.ty(inner)) == Some(32) && can_use_inner(inner) {
                            let ext = if edef.op == Opcode::ZExt {
                                RegExtend::Uxtw
                            } else {
                                RegExtend::Sxtw
                            };
                            return (inner, ext);
                        }
                        if edef.op == Opcode::ZExt
                            && is_clean_zext_subword(inner)
                            && can_use_inner(inner)
                        {
                            return (inner, RegExtend::Lsl);
                        }
                    } else if let Some(inner) = match_and_u32(v)
                        && can_use_inner(inner)
                    {
                        return (inner, RegExtend::Uxtw);
                    }
                }
                (v, RegExtend::Lsl)
            };
            match odef.op {
                Opcode::Shl if log2 > 0 => {
                    let idx_v = ValueId::new(oops[0]);
                    let sh_v = ValueId::new(oops[1]);
                    if self.ir_const_int(sh_v) == Some(u128::from(log2)) {
                        let (inner, ext) = unwrap_ext32(idx_v);
                        if (in_ptr_bb && !self.is_fused(inner)
                            && (same_block
                                || !matches!(self.vals[inner.index()], super::ValState::Unset)))
                            || can_use_inner(inner)
                        {
                            return Some((inner, ext, true));
                        }
                    }
                }
                Opcode::Mul if log2 > 0 => {
                    let a = ValueId::new(oops[0]);
                    let b = ValueId::new(oops[1]);
                    let cand = if self.ir_const_int(b) == Some(u128::from(access_bytes)) {
                        Some(a)
                    } else if self.ir_const_int(a) == Some(u128::from(access_bytes)) {
                        Some(b)
                    } else {
                        None
                    };
                    if let Some(idx_v) = cand {
                        let (inner, ext) = unwrap_ext32(idx_v);
                        if (in_ptr_bb && !self.is_fused(inner)
                            && (same_block
                                || !matches!(self.vals[inner.index()], super::ValState::Unset)))
                            || can_use_inner(inner)
                        {
                            return Some((inner, ext, true));
                        }
                    }
                }
                Opcode::ZExt | Opcode::SExt => {
                    let inner = ValueId::new(oops[0]);
                    let inner_ok = (in_ptr_bb && !self.is_fused(inner)
                        && (same_block
                            || !matches!(self.vals[inner.index()], super::ValState::Unset)))
                        || can_use_inner(inner);
                    if int_bits(self.ty(inner)) == Some(32) && inner_ok {
                        let ext = if odef.op == Opcode::ZExt {
                            RegExtend::Uxtw
                        } else {
                            RegExtend::Sxtw
                        };
                        return Some((inner, ext, false));
                    }
                    if odef.op == Opcode::ZExt && is_clean_zext_subword(inner) && inner_ok {
                        return Some((inner, RegExtend::Lsl, false));
                    }
                }
                Opcode::And => {
                    if let Some(inner) = match_and_u32(off_v)
                        && ((in_ptr_bb && !self.is_fused(inner)
                            && (same_block
                                || !matches!(self.vals[inner.index()], super::ValState::Unset)))
                            || can_use_inner(inner))
                    {
                        return Some((inner, RegExtend::Uxtw, false));
                    }
                }
                _ => {}
            }
        }
        if self.is_fused(off_v) {
            return None;
        }
        if !same_block && matches!(self.vals[off_v.index()], super::ValState::Unset) {
            return None;
        }
        Some((off_v, RegExtend::Lsl, false))
    }

    /// Attempts to fold a non-constant `PtrOffset` or `Add` (and optional scaled `Shl`/`Mul`
    /// or 32-bit `ZExt`/`SExt` index) into AArch64 register-offset addressing
    /// (`[base, idx{, lsl #k}]` or `[base, w_idx, {u,s}xtw{#k}]`).
    /// Cross-block folding is allowed when `ptr` has only scalar `Load`/`Store` address uses so
    /// backend DCE can eliminate the address and shift/mul instructions.
    fn try_reg_offset_addr(
        &mut self,
        mut ptr: ValueId,
        access_bytes: u32,
    ) -> Result<Option<(VReg, VReg, RegExtend, bool)>, CodegenError> {
        let bb = self.cur_ir();
        // Unwrap transparent pointer casts in the same block.
        for _ in 0..2 {
            let Some(def) = self.def_inst(ptr) else {
                break;
            };
            if matches!(def.op, Opcode::Bitcast | Opcode::IntToPtr | Opcode::PtrToInt)
                && self.in_block(ptr, bb)
            {
                ptr = ValueId::new(self.f.inst_raw_operands(def)[0]);
            } else {
                break;
            }
        }
        let same_block = self.in_block(ptr, bb);
        if !same_block && !self.is_reg_off_mem_only(ptr) {
            return Ok(None);
        }
        if same_block
            && self.use_count(ptr) > 1
            && self.is_reg_off_no_same_block_fold(ptr)
        {
            return Ok(None);
        }
        let Some(def) = self.def_inst(ptr) else {
            return Ok(None);
        };
        if !matches!(def.op, Opcode::PtrOffset | Opcode::Add) {
            return Ok(None);
        }
        let ptr_bb = self.f.inst_links[self.f.values[ptr.index()].def as usize].block;
        let ops = self.f.inst_raw_operands(def);
        let a_v = ValueId::new(ops[0]);
        let b_v = ValueId::new(ops[1]);
        if def.op == Opcode::PtrOffset {
            if self.const_offset(b_v).is_some() {
                return Ok(None);
            }
            if self.is_fused(a_v) {
                return Ok(None);
            }
            if !same_block && matches!(self.vals[a_v.index()], super::ValState::Unset) {
                return Ok(None);
            }
            let Some((idx_v, extend, shifted)) =
                self.match_reg_index(b_v, access_bytes, same_block, ptr_bb)
            else {
                return Ok(None);
            };
            let rbase = self.reg(a_v)?;
            let ridx = self.reg(idx_v)?;
            return Ok(Some((rbase, ridx, extend, shifted)));
        }

        // `Opcode::Add` (64-bit pointer arithmetic): neither operand may be constant.
        if int_bits(self.ty(ptr)) != Some(64)
            || self.ir_const_int(a_v).is_some()
            || self.ir_const_int(b_v).is_some()
        {
            return Ok(None);
        }
        // Prefer whichever side is a scaled/extended index.
        let try_pair = |base_v: ValueId, off_v: ValueId| -> Option<(ValueId, ValueId, RegExtend, bool)> {
            if self.is_fused(base_v) {
                return None;
            }
            if !same_block && matches!(self.vals[base_v.index()], super::ValState::Unset) {
                return None;
            }
            let (idx_v, extend, shifted) =
                self.match_reg_index(off_v, access_bytes, same_block, ptr_bb)?;
            Some((base_v, idx_v, extend, shifted))
        };
        let chosen = match (try_pair(a_v, b_v), try_pair(b_v, a_v)) {
            (Some(p1), Some(p2)) => {
                let s1 = p1.3 || p1.2 != RegExtend::Lsl;
                let s2 = p2.3 || p2.2 != RegExtend::Lsl;
                if s2 && !s1 { Some(p2) } else { Some(p1) }
            }
            (Some(p1), None) => Some(p1),
            (None, Some(p2)) => Some(p2),
            (None, None) => None,
        };
        let Some((base_v, idx_v, extend, shifted)) = chosen else {
            return Ok(None);
        };
        let rbase = self.reg(base_v)?;
        let ridx = self.reg(idx_v)?;
        Ok(Some((rbase, ridx, extend, shifted)))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_reg_offset_mem(
        &mut self,
        load: bool,
        op: MemOp,
        data: VReg,
        base: VReg,
        idx: VReg,
        extend: RegExtend,
        shifted: bool,
    ) {
        match op {
            MemOp::Int(ldst_op) => {
                self.real(|o| {
                    let rt = if load { o.dg(data) } else { o.ug(data) };
                    let rn = o.ug(base);
                    let rm = o.ug(idx);
                    A64Inst::ldst(
                        ldst_op,
                        rt,
                        rn,
                        AddrMode::Reg {
                            rm,
                            extend,
                            shifted,
                        },
                    )
                });
            }
            MemOp::Fp(size) => {
                self.real(|o| {
                    let rt = if load { o.dv(data) } else { o.uv(data) };
                    let rn = o.ug(base);
                    let rm = o.ug(idx);
                    A64Inst::LoadStoreFp {
                        load,
                        size,
                        rt,
                        rn,
                        mode: AddrMode::Reg {
                            rm,
                            extend,
                            shifted,
                        },
                    }
                });
            }
        }
    }

    fn emit_reg_offset_store_zero(
        &mut self,
        op: LdStOp,
        base: VReg,
        idx: VReg,
        extend: RegExtend,
        shifted: bool,
    ) {
        self.real(|o| {
            let rn = o.ug(base);
            let rm = o.ug(idx);
            A64Inst::ldst(
                op,
                Gpr::ZR,
                rn,
                AddrMode::Reg {
                    rm,
                    extend,
                    shifted,
                },
            )
        });
    }

    pub(crate) fn lower_load(&mut self, ptr: ValueId, res: ValueId, volatile: bool) -> Result<(), CodegenError> {
        let ty = self.ty(res);
        if ty == TypeId::I128 {
            let addr = self.addr_of(ptr)?;
            let lo = self.new_g();
            let hi = self.new_g();
            self.mem_with_volatile(true, MemOp::Int(LdStOp::LdrX), lo, &addr, 0, volatile);
            self.mem_with_volatile(true, MemOp::Int(LdStOp::LdrX), hi, &addr, 8, volatile);
            self.set(res, vec![lo, hi]);
            return Ok(());
        }
        if let Some((width, _, _)) = ty.vec_info()
            && matches!(width, VecWidth::V256 | VecWidth::V512)
        {
            let addr = self.addr_of(ptr)?;
            let chunks = (width.bytes() / 16) as usize;
            let mut out = Vec::with_capacity(chunks);
            for c in 0..chunks {
                let d = self.new_f();
                self.mem_with_volatile(true, MemOp::Fp(FpMemSize::Q), d, &addr, (c as i64) * 16, volatile);
                out.push(d);
            }
            self.set(res, out);
            return Ok(());
        }
        let op = scalar_memop(ty, true)?;
        let d = match op {
            MemOp::Int(_) => self.new_g(),
            MemOp::Fp(_) => self.new_f(),
        };
        if !volatile
            && let Some((base, idx, extend, shifted)) = self.try_reg_offset_addr(ptr, op.bytes())?
        {
            self.emit_reg_offset_mem(true, op, d, base, idx, extend, shifted);
        } else {
            let addr = self.addr_of(ptr)?;
            self.mem_with_volatile(true, op, d, &addr, 0, volatile);
        }
        let d = if ty == TypeId::I1 { self.zext_from(d, 1) } else { d };
        self.set1(res, d);
        Ok(())
    }

    pub(crate) fn lower_store(&mut self, ptr: ValueId, val: ValueId, volatile: bool) -> Result<(), CodegenError> {
        let ty = self.ty(val);
        if ty == TypeId::I128 {
            if let Some(c) = self.const_int(val) {
                let addr = self.addr_of(ptr)?;
                let lo = c as u64;
                let hi = (c >> 64) as u64;
                if lo == 0 {
                    self.mem_zero(LdStOp::StrX, &addr, 0, volatile);
                } else {
                    let r = self.iconst(lo);
                    self.mem_with_volatile(false, MemOp::Int(LdStOp::StrX), r, &addr, 0, volatile);
                }
                if hi == 0 {
                    self.mem_zero(LdStOp::StrX, &addr, 8, volatile);
                } else {
                    let r = self.iconst(hi);
                    self.mem_with_volatile(false, MemOp::Int(LdStOp::StrX), r, &addr, 8, volatile);
                }
                return Ok(());
            }
            let regs = self.regs(val)?;
            let addr = self.addr_of(ptr)?;
            self.mem_with_volatile(false, MemOp::Int(LdStOp::StrX), regs[0], &addr, 0, volatile);
            self.mem_with_volatile(false, MemOp::Int(LdStOp::StrX), regs[1], &addr, 8, volatile);
            return Ok(());
        }
        if let Some((width, _, _)) = ty.vec_info()
            && matches!(width, VecWidth::V256 | VecWidth::V512)
        {
            let regs = self.regs(val)?;
            let addr = self.addr_of(ptr)?;
            let chunks = (width.bytes() / 16) as usize;
            for (c, &r) in regs.iter().take(chunks).enumerate() {
                self.mem_with_volatile(false, MemOp::Fp(FpMemSize::Q), r, &addr, (c as i64) * 16, volatile);
            }
            return Ok(());
        }
        let op = scalar_memop(ty, false)?;
        if let MemOp::Int(ldst_op) = op
            && self.const_int(val) == Some(0)
        {
            if !volatile
                && let Some((base, idx, extend, shifted)) = self.try_reg_offset_addr(ptr, op.bytes())?
            {
                self.emit_reg_offset_store_zero(ldst_op, base, idx, extend, shifted);
            } else {
                let addr = self.addr_of(ptr)?;
                self.mem_zero(ldst_op, &addr, 0, volatile);
            }
            return Ok(());
        }
        let regs = self.regs(val)?;
        if !volatile
            && let Some((base, idx, extend, shifted)) = self.try_reg_offset_addr(ptr, op.bytes())?
        {
            self.emit_reg_offset_mem(false, op, regs[0], base, idx, extend, shifted);
        } else {
            let addr = self.addr_of(ptr)?;
            self.mem_with_volatile(false, op, regs[0], &addr, 0, volatile);
        }
        Ok(())
    }

    /// Matches a single-use same-block `Shl(idx, ConstInt(k))` (`i64`, `1 <= k < 64`)
    /// used as the offset operand of `PtrOffset(base, off)`.
    pub(crate) fn match_ptr_offset_shift(
        &self,
        bb: wz_ir::BlockId,
        off: ValueId,
    ) -> Option<(ValueId, u8, ValueId)> {
        if int_bits(self.ty(off)) != Some(64) {
            return None;
        }
        if self.use_count(off) != 1 || !self.in_block(off, bb) {
            return None;
        }
        let def = self.def_inst(off)?;
        if def.op != Opcode::Shl {
            return None;
        }
        let ops = self.f.inst_raw_operands(def);
        if ops.len() != 2 {
            return None;
        }
        let idx = ValueId::new(ops[0]);
        if self.is_fused(idx) {
            return None;
        }
        let k_raw = self.ir_const_int(ValueId::new(ops[1]))?;
        if k_raw == 0 || k_raw >= 64 {
            return None;
        }
        Some((idx, k_raw as u8, off))
    }

    pub(crate) fn lower_ptr_offset(&mut self, base: ValueId, off: ValueId, res: ValueId) -> Result<(), CodegenError> {
        let rb = self.reg(base)?;
        let d = self.new_g();
        if let Some(c) = self.const_offset(off) {
            if c == 0 {
                return self.alias(res, base);
            }
            let (op, m) = if c < 0 { (AddSubOp::Sub, c.unsigned_abs()) } else { (AddSubOp::Add, c as u64) };
            if let Some((imm12, lsl12)) = super::int::addsub_imm(m) {
                self.real(|o| A64Inst::AddSubImm {
                    op,
                    size: Size::X,
                    rd: o.dg(d),
                    rn: o.ug(rb),
                    imm12,
                    lsl12,
                });
            } else {
                let k = self.iconst(c as u64);
                self.real(|o| A64Inst::add_reg(AddSubOp::Add, Size::X, o.dg(d), o.ug(rb), o.ug(k)));
            }
        } else if let Some((idx, k, _)) = self.match_ptr_offset_shift(self.cur_ir(), off) {
            let ridx = self.reg(idx)?;
            self.real(|o| A64Inst::AddSubShifted {
                op: AddSubOp::Add,
                size: Size::X,
                rd: o.dg(d),
                rn: o.ug(rb),
                rm: o.ug(ridx),
                shift: Shift::Lsl,
                amount: k,
            });
        } else {
            let ro = self.reg(off)?;
            let bits = int_bits(self.ty(off)).unwrap_or(64);
            if bits == 32 {
                self.real(|o| A64Inst::AddSubExtended {
                    op: AddSubOp::Add,
                    size: Size::X,
                    rd: o.dg(d),
                    rn: o.ug(rb),
                    rm: o.ug(ro),
                    extend: Extend::Sxtw,
                    amount: 0,
                });
            } else {
                self.real(|o| A64Inst::add_reg(AddSubOp::Add, Size::X, o.dg(d), o.ug(rb), o.ug(ro)));
            }
        }
        self.set1(res, d);
        Ok(())
    }

    /// Returns immutable initial bytes from a non-weak, non-TLS, reloc-free global
    /// `DataObject` reached by `AddrOfGlobal` plus optional constant `PtrOffset` chain.
    fn const_rodata_bytes(&self, src: ValueId, n: usize) -> Option<Vec<u8>> {
        let mut off: i64 = 0;
        let mut cur = src;
        for _ in 0..4 {
            let def = self.def_inst(cur)?;
            match def.op {
                Opcode::AddrOfGlobal => {
                    if def.flags.contains(wz_ir::InstFlags::GLOBAL_IS_FUNC) {
                        return None;
                    }
                    let idx = self.f.inst_raw_operands(def)[0] as usize;
                    let data = self.mi.m.data_objects.get(idx)?;
                    if self.mi.data_is_extern(idx)
                        || data.writable
                        || data.section != wz_ir::DataSection::Rodata
                        || !data.relocs.is_empty()
                        || matches!(
                            data.linkage,
                            wz_ir::Linkage::WeakAny
                                | wz_ir::Linkage::LinkOnceAny
                                | wz_ir::Linkage::Common
                                | wz_ir::Linkage::AvailableExternally
                        )
                    {
                        return None;
                    }
                    let start = usize::try_from(off).ok()?;
                    let end = start.checked_add(n)?;
                    if end > data.bytes.len() {
                        return None;
                    }
                    return Some(data.bytes[start..end].to_vec());
                }
                Opcode::PtrOffset => {
                    let ops = self.f.inst_raw_operands(def);
                    let c = self.const_offset(ValueId::new(ops[1]))?;
                    off = off.checked_add(c)?;
                    cur = ValueId::new(ops[0]);
                }
                _ => return None,
            }
        }
        None
    }

    pub(crate) fn lower_memcpy(
        &mut self,
        overlap: bool,
        dst: ValueId,
        src: ValueId,
        len: ValueId,
        volatile: bool,
    ) -> Result<(), CodegenError> {
        let opt_speed = matches!(
            self.opt_level,
            wz_target::OptLevel::Default | wz_target::OptLevel::Aggressive
        ) && matches!(
            self.f.meta.opt_level,
            wz_ir::OptLevel::Default | wz_ir::OptLevel::Aggressive
        );
        let limit = if overlap {
            if opt_speed { INLINE_MOVE_MAX_OPT } else { INLINE_MOVE_MAX }
        } else if opt_speed {
            INLINE_COPY_MAX_OPT
        } else {
            INLINE_COPY_MAX
        };
        if let Some(n) = self.const_int(len)
            && n <= u128::from(limit)
        {
            if n == 0 {
                return Ok(());
            }
            // Const-source small copies (`1..=8` B, e.g. `"true"` / `"false"`) materialize
            // immediate stores directly, avoiding rodata `adrp`/`add`/`ldr` and `bl _memcpy`.
            if !volatile
                && (1..=8).contains(&n)
                && let Some(bytes) = self.const_rodata_bytes(src, n as usize)
            {
                let daddr = self.addr_of(dst)?;
                let mut emit_chunk = |off: usize, width: usize| {
                    let (op, val) = match width {
                        1 => (LdStOp::Strb, u64::from(bytes[off])),
                        2 => (
                            LdStOp::Strh,
                            u64::from(u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap())),
                        ),
                        4 => (
                            LdStOp::StrW,
                            u64::from(u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())),
                        ),
                        8 => (
                            LdStOp::StrX,
                            u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()),
                        ),
                        _ => unreachable!(),
                    };
                    if val == 0 {
                        self.mem_zero(op, &daddr, off as i64, false);
                    } else {
                        let r = self.iconst(val);
                        self.mem_with_volatile(false, MemOp::Int(op), r, &daddr, off as i64, false);
                    }
                };
                let mut off = 0usize;
                for w in [8usize, 4, 2, 1] {
                    if bytes.len() - off >= w {
                        emit_chunk(off, w);
                        off += w;
                    }
                }
                return Ok(());
            }
            // Single-register power-of-two copies (`1, 2, 4, 8` bytes) are inherently
            // overlap-safe (load completes before store) and lower directly to scalar
            // load/store so AArch64 addressing modes (`[base, #imm]` and `[base, idx]`)
            // fold without extra address arithmetic.
            let scalar_pair = match n {
                1 => Some((LdStOp::Ldrb, LdStOp::Strb, 1u32)),
                2 => Some((LdStOp::Ldrh, LdStOp::Strh, 2u32)),
                4 => Some((LdStOp::LdrW, LdStOp::StrW, 4u32)),
                8 => Some((LdStOp::LdrX, LdStOp::StrX, 8u32)),
                _ => None,
            };
            if let Some((ld_op, st_op, bytes)) = scalar_pair {
                let tmp = self.new_g();
                if !volatile
                    && let Some((base, idx, extend, shifted)) = self.try_reg_offset_addr(src, bytes)?
                {
                    self.emit_reg_offset_mem(true, MemOp::Int(ld_op), tmp, base, idx, extend, shifted);
                } else {
                    let saddr = self.addr_of(src)?;
                    self.mem_with_volatile(true, MemOp::Int(ld_op), tmp, &saddr, 0, volatile);
                }
                if !volatile
                    && let Some((base, idx, extend, shifted)) = self.try_reg_offset_addr(dst, bytes)?
                {
                    self.emit_reg_offset_mem(false, MemOp::Int(st_op), tmp, base, idx, extend, shifted);
                } else {
                    let daddr = self.addr_of(dst)?;
                    self.mem_with_volatile(false, MemOp::Int(st_op), tmp, &daddr, 0, volatile);
                }
                return Ok(());
            }
            // Non-volatile 16-byte copy (including `memmove`) lowers to a single NEON Q
            // load strictly followed by a single Q store (2 instructions, overlap-safe).
            if !volatile && n == 16 {
                let saddr = self.addr_of(src)?;
                let daddr = self.addr_of(dst)?;
                let q = self.new_f();
                self.mem(true, MemOp::Fp(FpMemSize::Q), q, &saddr, 0);
                self.mem(false, MemOp::Fp(FpMemSize::Q), q, &daddr, 0);
                return Ok(());
            }
            // Small non-volatile copies (`3, 5..=7, 9..=15`) lower to two overlapping
            // load-before-store scalar ops (overlap-safe, avoids `x16`/`x17`, folds offsets).
            let overlap_pair = match n {
                3 => Some((LdStOp::Ldrh, LdStOp::Strh, 2i64)),
                5..=7 => Some((LdStOp::LdrW, LdStOp::StrW, 4i64)),
                9..=15 => Some((LdStOp::LdrX, LdStOp::StrX, 8i64)),
                _ => None,
            };
            if !volatile && let Some((ld_op, st_op, w)) = overlap_pair {
                let tail = n as i64 - w;
                let saddr = self.addr_of(src)?;
                let daddr = self.addr_of(dst)?;
                let t0 = self.new_g();
                let t1 = self.new_g();
                self.mem(true, MemOp::Int(ld_op), t0, &saddr, 0);
                self.mem(true, MemOp::Int(ld_op), t1, &saddr, tail);
                self.mem(false, MemOp::Int(st_op), t0, &daddr, 0);
                self.mem(false, MemOp::Int(st_op), t1, &daddr, tail);
                return Ok(());
            }
            // Non-volatile constant-length `memcpy` of 17..=limit bytes lowers to NEON Q
            // loads strictly followed by Q stores in waves of up to 4 Q registers
            // (paired into `ldp q`/`stp q` by `peephole_pair_ldst`), keeping FP pressure
            // bounded while avoiding external `memcpy` calls and caller-saved clobbers on
            // struct copies up to 256 bytes (e.g. 160-byte board states).
            if !overlap && !volatile && (17..=u128::from(limit)).contains(&n) {
                let bytes = n as i64;
                let mut saddr = self.addr_of(src)?;
                let mut daddr = self.addr_of(dst)?;
                // For copies >= 64 bytes targeting a stack slot, materialize the frame
                // pointer once into a register so all NEON Q loads/stores have small
                // `[reg, #0..240]` offsets and pair cleanly into `ldp q`/`stp q` even
                // inside large stack frames (> 1008 bytes).
                if bytes >= 64 && matches!(saddr.base, MBase::Frame(_)) {
                    let sreg = self.reg(src)?;
                    saddr = Addr {
                        base: MBase::Reg,
                        reg: Some(sreg),
                        off: 0,
                    };
                }
                if bytes >= 64 && matches!(daddr.base, MBase::Frame(_)) {
                    let dreg = self.reg(dst)?;
                    daddr = Addr {
                        base: MBase::Reg,
                        reg: Some(dreg),
                        off: 0,
                    };
                }
                let mut off = 0i64;
                while off < bytes {
                    let mut offsets = [0i64; 4];
                    let mut count = 0usize;
                    while count < 4 && bytes - off >= 16 {
                        offsets[count] = off;
                        count += 1;
                        off += 16;
                    }
                    if count < 4 && off < bytes {
                        offsets[count] = bytes - 16;
                        count += 1;
                        off = bytes;
                    }
                    let mut qs = [None; 4];
                    for (&o, slot) in offsets[..count].iter().zip(&mut qs[..count]) {
                        let q = self.new_f();
                        *slot = Some(q);
                        self.mem(true, MemOp::Fp(FpMemSize::Q), q, &saddr, o);
                    }
                    for (&o, &q_opt) in offsets[..count].iter().zip(&qs[..count]) {
                        if let Some(q) = q_opt {
                            self.mem(false, MemOp::Fp(FpMemSize::Q), q, &daddr, o);
                        }
                    }
                }
                return Ok(());
            }
            let d = self.reg(dst)?;
            let s = self.reg(src)?;
            let mut o = OpList::default();
            o.raw(Operand::Use(d, Constraint::AnyReg));
            o.raw(Operand::Use(s, Constraint::AnyReg));
            if overlap && n > 16 {
                let q_count = if n <= 32 { 2 } else { 4 };
                for _ in 0..q_count {
                    let q = self.new_f();
                    o.raw(Operand::EarlyClobber(q, Constraint::AnyReg));
                }
            } else if !overlap && n >= 32 {
                for _ in 0..2 {
                    let q = self.new_f();
                    o.raw(Operand::EarlyClobber(q, Constraint::AnyReg));
                }
            }
            self.emit(
                MKind::InlineCopy {
                    len: n as u32,
                    overlap,
                },
                o,
            );
            return Ok(());
        }
        let d = self.reg(dst)?;
        let s = self.reg(src)?;
        let l = self.reg(len)?;
        let sym = self.mi.helper(if overlap { HelperId::Memmove } else { HelperId::Memcpy });
        let is_cold = self.cfg.blocks[self.cur as usize].cold;
        let in_loop = self.cfg.blocks[self.cur as usize].loop_depth > 0;
        let aggressive = self.opt_level == wz_target::OptLevel::Aggressive
            && !self.f.meta.opt_level.optimize_for_size()
            && self.f.meta.opt_level.is_optimized();
        if !overlap && !volatile && opt_speed && !is_cold && self.const_int(len).is_none() {
            let args = self.dedup_fixed(vec![(d, px(0)), (s, px(1)), (l, px(2))]);
            let mut o = OpList::default();
            for (v, p) in args {
                o.raw(use_fixed(v, p));
            }
            o.clobbers = Some(self.call_clobber_set());
            self.emit(
                MKind::InlineCopyDyn {
                    sym,
                    inline_fast: in_loop
                        || (aggressive
                            && self.f.insts.len() <= 120
                            && self.dyn_memcpy_count == 1),
                },
                o,
            );
            return Ok(());
        }
        self.call_helper(sym, vec![(d, px(0)), (s, px(1)), (l, px(2))], &[]);
        Ok(())
    }

    pub(crate) fn lower_memset(&mut self, dst: ValueId, byte: ValueId, len: ValueId) -> Result<(), CodegenError> {
        let is_cold = self.cfg.blocks[self.cur as usize].cold;
        let opt_speed = matches!(
            self.opt_level,
            wz_target::OptLevel::Default | wz_target::OptLevel::Aggressive
        ) && matches!(
            self.f.meta.opt_level,
            wz_ir::OptLevel::Default | wz_ir::OptLevel::Aggressive
        );
        let const_byte = self.const_int(byte).map(|c| c as u8);
        let copy_max = if opt_speed {
            if !is_cold && const_byte == Some(0) {
                INLINE_MEMSET_ZERO_MAX_OPT
            } else {
                INLINE_MEMSET_MAX_OPT
            }
        } else {
            INLINE_COPY_MAX
        };
        if let Some(n) = self.const_int(len)
            && n <= u128::from(copy_max)
        {
            if n == 0 {
                return Ok(());
            }
            let d = self.reg(dst)?;
            let mut o = OpList::default();
            o.raw(Operand::Use(d, Constraint::AnyReg));
            let b = match const_byte {
                Some(c) => Some(c),
                None => {
                    let r = self.reg(byte)?;
                    o.raw(Operand::Use(r, Constraint::AnyReg));
                    None
                }
            };
            if b == Some(0) && n >= 32 {
                let q = self.new_f();
                o.raw(Operand::EarlyClobber(q, Constraint::AnyReg));
            }
            self.emit(MKind::InlineFill { len: n as u32, byte: b }, o);
            return Ok(());
        }
        let in_loop = self.cfg.blocks[self.cur as usize].loop_depth > 0;
        if opt_speed && !is_cold && in_loop {
            let d = self.reg(dst)?;
            let l = self.reg(len)?;
            let cur = self.new_g();
            let rem = self.new_g();
            let q = self.new_f();
            let mut o = OpList::default();
            o.raw(Operand::Use(d, Constraint::AnyReg));
            o.raw(Operand::Use(l, Constraint::AnyReg));
            o.raw(Operand::EarlyClobber(cur, Constraint::AnyReg));
            o.raw(Operand::EarlyClobber(rem, Constraint::AnyReg));
            o.raw(Operand::EarlyClobber(q, Constraint::AnyReg));
            let b = match self.const_int(byte) {
                Some(c) => Some(c as u8),
                None => {
                    let r = self.reg(byte)?;
                    o.raw(Operand::Use(r, Constraint::AnyReg));
                    None
                }
            };
            self.emit(MKind::InlineFillDyn { byte: b }, o);
            return Ok(());
        }
        let d = self.reg(dst)?;
        let b = self.reg(byte)?;
        let l = self.reg(len)?;
        let sym = self.mi.helper(HelperId::Memset);
        self.call_helper(sym, vec![(d, px(0)), (b, px(1)), (l, px(2))], &[]);
        Ok(())
    }

    /// Loads an `i32` from frame object `obj` into `dst`.
    pub(crate) fn load_frame(&mut self, dst: VReg, obj: u32, op: LdStOp) {
        let addr = Addr {
            base: MBase::Frame(obj),
            reg: None,
            off: 0,
        };
        self.mem(true, MemOp::Int(op), dst, &addr, 0);
    }

    // ---------------------------------------------------------------- atomics

    fn atomic_bits(&self, v: ValueId) -> Result<u8, CodegenError> {
        let ty = self.ty(v);
        match int_bits(ty) {
            Some(b) if b <= 64 => Ok(b),
            _ => Err(CodegenError::unsupported(&format!("atomic access of {ty}"))),
        }
    }

    pub(crate) fn lower_atomic_load(&mut self, inst: &Inst, ptr: ValueId, res: ValueId) -> Result<(), CodegenError> {
        let order = AtomicOrder::from_u8(inst.aux as u8).unwrap_or(AtomicOrder::SeqCst);
        if self.ty(res) == TypeId::I128 {
            let p = self.reg(ptr)?;
            let lo = self.new_g();
            let hi = self.new_g();
            let mut o = OpList::default();
            o.raw(Operand::EarlyClobber(lo, Constraint::AnyReg));
            o.raw(Operand::EarlyClobber(hi, Constraint::AnyReg));
            o.raw(Operand::Use(p, Constraint::AnyReg));
            if self.mi.m.target.os == wz_target::Os::MacOs {
                // Apple Silicon guarantees FEAT_LSE2 single-copy atomic 16-byte `ldp`.
                self.emit(MKind::AtomicLoad128Lse2 { order }, o);
            } else {
                let acquire = order != AtomicOrder::Relaxed;
                let release = order == AtomicOrder::SeqCst;
                self.emit(MKind::AtomicLoad128Llsc { acquire, release }, o);
            }
            self.set(res, vec![lo, hi]);
            return Ok(());
        }
        let bits = self.atomic_bits(res)?;
        let d = self.new_g();
        let size = mem_size(bits);
        if order == AtomicOrder::Relaxed {
            let op = match size {
                MemSize::B => LdStOp::Ldrb,
                MemSize::H => LdStOp::Ldrh,
                MemSize::W => LdStOp::LdrW,
                MemSize::X => LdStOp::LdrX,
            };
            let addr = self.addr_of(ptr)?;
            self.mem_with_volatile(true, MemOp::Int(op), d, &addr, 0, true);
        } else if order == AtomicOrder::Acquire && self.features.rcpc {
            let p = self.reg(ptr)?;
            self.real(|o| A64Inst::LoadAcquireRcpc {
                size,
                rt: o.dg(d),
                rn: o.ug(p),
            });
        } else {
            let p = self.reg(ptr)?;
            self.real(|o| A64Inst::LoadAcquire {
                size,
                rt: o.dg(d),
                rn: o.ug(p),
            });
        }
        let d = if bits == 1 { self.zext_from(d, 1) } else { d };
        self.set1(res, d);
        Ok(())
    }

    pub(crate) fn lower_atomic_store(&mut self, inst: &Inst, ptr: ValueId, val: ValueId) -> Result<(), CodegenError> {
        let order = AtomicOrder::from_u8(inst.aux as u8).unwrap_or(AtomicOrder::SeqCst);
        if self.ty(val) == TypeId::I128 {
            let p = self.reg(ptr)?;
            let vr = self.regs(val)?;
            let mut o = OpList::default();
            o.raw(Operand::Use(p, Constraint::AnyReg));
            o.raw(Operand::Use(vr[0], Constraint::AnyReg));
            o.raw(Operand::Use(vr[1], Constraint::AnyReg));
            let acquire = order == AtomicOrder::SeqCst;
            let release = order != AtomicOrder::Relaxed;
            self.emit(MKind::AtomicStore128Llsc { acquire, release }, o);
            return Ok(());
        }
        let bits = self.atomic_bits(val)?;
        let v = self.reg(val)?;
        let size = mem_size(bits);
        if order == AtomicOrder::Relaxed {
            let op = match size {
                MemSize::B => LdStOp::Strb,
                MemSize::H => LdStOp::Strh,
                MemSize::W => LdStOp::StrW,
                MemSize::X => LdStOp::StrX,
            };
            let addr = self.addr_of(ptr)?;
            self.mem_with_volatile(false, MemOp::Int(op), v, &addr, 0, true);
        } else {
            let p = self.reg(ptr)?;
            self.real(|o| A64Inst::StoreRelease {
                size,
                rt: o.ug(v),
                rn: o.ug(p),
            });
        }
        Ok(())
    }

    pub(crate) fn lower_atomic_rmw(
        &mut self,
        inst: &Inst,
        op: AtomicRmwOp,
        ptr: ValueId,
        val: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        if op == AtomicRmwOp::FAdd {
            return Err(CodegenError::unsupported("atomic rmw FAdd"));
        }
        let order = inst.flags.atomic_order().unwrap_or(AtomicOrder::SeqCst);
        let (acquire, release) = order_acq_rel(order);
        if self.ty(val) == TypeId::I128 {
            let p = self.reg(ptr)?;
            let vr = self.regs(val)?;
            let old_lo = self.new_g();
            let old_hi = self.new_g();
            let tmp_lo = self.new_g();
            let tmp_hi = self.new_g();
            let mut o = OpList::default();
            o.raw(Operand::EarlyClobber(old_lo, Constraint::AnyReg));
            o.raw(Operand::EarlyClobber(old_hi, Constraint::AnyReg));
            o.raw(Operand::EarlyClobber(tmp_lo, Constraint::AnyReg));
            o.raw(Operand::EarlyClobber(tmp_hi, Constraint::AnyReg));
            o.raw(Operand::Use(p, Constraint::AnyReg));
            o.raw(Operand::Use(vr[0], Constraint::AnyReg));
            o.raw(Operand::Use(vr[1], Constraint::AnyReg));
            self.emit(
                MKind::AtomicRmw128Llsc {
                    op,
                    acquire,
                    release,
                },
                o,
            );
            self.set(res, vec![old_lo, old_hi]);
            return Ok(());
        }
        let bits = self.atomic_bits(val)?;
        let size = mem_size(bits);
        let p = self.reg(ptr)?;
        let v = self.reg(val)?;
        let rsz = if bits == 64 { Size::X } else { Size::W };
        let old = self.new_g();
        if !self.features.lse || op == AtomicRmwOp::Nand {
            let mut o = OpList::default();
            o.raw(Operand::EarlyClobber(old, Constraint::AnyReg));
            o.raw(Operand::Use(p, Constraint::AnyReg));
            o.raw(Operand::Use(v, Constraint::AnyReg));
            self.emit(
                MKind::AtomicRmwLlsc {
                    op,
                    size,
                    acquire,
                    release,
                },
                o,
            );
            let old = if bits == 1 { self.zext_from(old, 1) } else { old };
            self.set1(res, old);
            return Ok(());
        }
        let (aop, operand) = match op {
            AtomicRmwOp::Xchg => (AtomicOp::Swp, v),
            AtomicRmwOp::Add => (AtomicOp::Add, v),
            AtomicRmwOp::Sub => {
                let n = self.new_g();
                self.real(|o| A64Inst::neg(rsz, o.dg(n), o.ug(v)));
                (AtomicOp::Add, n)
            }
            AtomicRmwOp::And => {
                let n = self.new_g();
                self.real(|o| A64Inst::mvn(rsz, o.dg(n), o.ug(v)));
                (AtomicOp::Clr, n)
            }
            AtomicRmwOp::Or => (AtomicOp::Set, v),
            AtomicRmwOp::Xor => (AtomicOp::Eor, v),
            AtomicRmwOp::Max => (AtomicOp::Smax, v),
            AtomicRmwOp::Min => (AtomicOp::Smin, v),
            AtomicRmwOp::UMax => (AtomicOp::Umax, v),
            AtomicRmwOp::UMin => (AtomicOp::Umin, v),
            other => return Err(CodegenError::unsupported(&format!("atomic rmw {other:?}"))),
        };
        self.real(|o| A64Inst::AtomicRmw {
            op: aop,
            size,
            acquire,
            release,
            rs: o.ug(operand),
            rt: o.dg(old),
            rn: o.ug(p),
        });
        let old = if bits == 1 { self.zext_from(old, 1) } else { old };
        self.set1(res, old);
        Ok(())
    }

    pub(crate) fn lower_cmpxchg(
        &mut self,
        inst: &Inst,
        ptr: ValueId,
        expected: ValueId,
        desired: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let succ = AtomicOrder::from_u8((inst.aux & 0xff) as u8).unwrap_or(AtomicOrder::SeqCst);
        let fail = AtomicOrder::from_u8((inst.aux >> 8) as u8).unwrap_or(AtomicOrder::Relaxed);
        let (s_acq, s_rel) = order_acq_rel(succ);
        let (f_acq, _) = order_acq_rel(fail);
        let acquire = s_acq || f_acq;
        let release = s_rel;

        if self.ty(expected) == TypeId::I128 {
            let p = self.reg(ptr)?;
            let exp = self.regs(expected)?;
            let des = self.regs(desired)?;
            let (exp_lo, exp_hi) = (exp[0], exp[1]);
            let (des_lo, des_hi) = (des[0], des[1]);
            let old_lo = self.new_g();
            let old_hi = self.new_g();
            if self.features.lse {
                // `casp` overwrites `(x0, x1)` in-place; copy `exp` into fresh vregs first
                // so `exp_lo`/`exp_hi` stay intact for the equality check.
                let e0 = self.new_g();
                let e1 = self.new_g();
                self.mov(e0, exp_lo);
                self.mov(e1, exp_hi);
                let uses = self.dedup_fixed(vec![
                    (e0, px(0)),
                    (e1, px(1)),
                    (des_lo, px(2)),
                    (des_hi, px(3)),
                    (p, px(4)),
                ]);
                let mut o = OpList::default();
                for (v, pr) in uses {
                    o.raw(use_fixed(v, pr));
                }
                o.raw(def_fixed(old_lo, px(0)));
                o.raw(def_fixed(old_hi, px(1)));
                self.emit(MKind::AtomicCas128Lse { acquire, release }, o);
            } else {
                let mut o = OpList::default();
                o.raw(Operand::EarlyClobber(old_lo, Constraint::AnyReg));
                o.raw(Operand::EarlyClobber(old_hi, Constraint::AnyReg));
                o.raw(Operand::Use(p, Constraint::AnyReg));
                o.raw(Operand::Use(exp_lo, Constraint::AnyReg));
                o.raw(Operand::Use(exp_hi, Constraint::AnyReg));
                o.raw(Operand::Use(des_lo, Constraint::AnyReg));
                o.raw(Operand::Use(des_hi, Constraint::AnyReg));
                self.emit(MKind::AtomicCas128Llsc { acquire, release }, o);
            }
            self.real(|o| A64Inst::cmp(Size::X, o.ug(old_lo), o.ug(exp_lo)));
            self.real(|o| A64Inst::CondCompare {
                op: CondCmpOp::Ccmp,
                size: Size::X,
                rn: o.ug(old_hi),
                rhs: CcmpRhs::Reg(o.ug(exp_hi)),
                nzcv: 0,
                cond: Cond::Eq,
            });
            let ok = self.cset(Cond::Eq);
            self.set(res, vec![old_lo, old_hi, ok]);
            return Ok(());
        }

        let bits = self.atomic_bits(expected)?;
        let size = mem_size(bits);
        let p = self.reg(ptr)?;
        let e = self.reg(expected)?;
        let n = self.reg(desired)?;
        let old = self.new_g();
        if self.features.lse {
            let mut o = OpList::default();
            let ke = o.raw(Operand::Use(e, Constraint::AnyReg));
            let kd = o.raw(Operand::Def(old, Constraint::Tied(usize::from(ke))));
            let rt = o.ug(n);
            let rn = o.ug(p);
            self.emit(
                MKind::Real(A64Inst::Cas {
                    size,
                    acquire,
                    release,
                    rs: crate::enc::Gpr::new(kd),
                    rt,
                    rn,
                }),
                o,
            );
        } else {
            let mut o = OpList::default();
            o.raw(Operand::EarlyClobber(old, Constraint::AnyReg));
            o.raw(Operand::Use(p, Constraint::AnyReg));
            o.raw(Operand::Use(e, Constraint::AnyReg));
            o.raw(Operand::Use(n, Constraint::AnyReg));
            self.emit(
                MKind::AtomicCasLlsc {
                    size,
                    acquire,
                    release,
                },
                o,
            );
        }
        let csz = if bits == 64 { Size::X } else { Size::W };
        self.real(|o| A64Inst::cmp(csz, o.ug(old), o.ug(e)));
        let ok = self.cset(Cond::Eq);
        let old = if bits == 1 { self.zext_from(old, 1) } else { old };
        self.set(res, vec![old, ok]);
        Ok(())
    }
}

fn order_acq_rel(order: AtomicOrder) -> (bool, bool) {
    match order {
        AtomicOrder::Relaxed => (false, false),
        AtomicOrder::Acquire => (true, false),
        AtomicOrder::Release => (false, true),
        AtomicOrder::AcqRel | AtomicOrder::SeqCst => (true, true),
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, ModuleBuilder, TypeId};
    use wz_target::{OptLevel, TargetSpec};

    use super::*;
    use crate::ModuleCtx;
    use crate::enc::SymRef;
    use crate::isel::{ModuleInfo, lower_function_with_opt};

    fn has_inline_copy_dyn(m: &wz_ir::Module, opt: OptLevel) -> bool {
        let func_syms: Vec<SymRef> = (0..m.func_index.len()).map(|i| SymRef(i as u32)).collect();
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: func_syms.len() as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: false,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(m, &ctx);
        let lowered = lower_function_with_opt(&mi, &m.functions[0], opt).expect("lower");
        lowered
            .vcode
            .insts
            .iter()
            .any(|vi| matches!(vi.kind, MKind::InlineCopyDyn { .. }))
    }

    #[test]
    fn inline_copy_dyn_skips_cold_blocks_and_keeps_hot_non_loop_copies() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();

        // 1. Large non-cold function keeps `InlineCopyDyn` (e.g. post-loop clean-string copies).
        let mut mb_large = ModuleBuilder::new(target);
        let f_large = mb_large.declare_function(
            "large_non_loop_copy",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb_large.build_function(f_large);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let (dst, src, mut acc) = (fb.param(0), fb.param(1), fb.param(2));
            let c1 = fb.const_int(TypeId::I64, 1);
            for _ in 0..150 {
                acc = fb.add(acc, c1);
            }
            fb.memcpy(dst, src, acc, 1, false);
            fb.ret(&[acc]);
            fb.finish();
        }
        let mut m_large = mb_large.finish();
        m_large.defined_func_mut(f_large).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;
        assert!(
            has_inline_copy_dyn(&m_large, OptLevel::Aggressive),
            "non-cold dynamic memcpy must keep InlineCopyDyn even in large functions"
        );

        // 2. Dynamic memcpy in a cold block emits `bl _memcpy`, not `InlineCopyDyn`.
        let mut mb_cold = ModuleBuilder::new(target);
        let f_cold = mb_cold.declare_function(
            "cold_block_copy",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb_cold.build_function(f_cold);
            let entry = fb.create_block();
            let cold = fb.create_block();
            let hot = fb.create_block();
            fb.set_block_cold(cold, true);
            fb.switch_to_block(entry);
            let (dst, src, n, cond) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
            fb.branch(cond, cold, hot);
            fb.switch_to_block(cold);
            fb.memcpy(dst, src, n, 1, false);
            fb.ret(&[n]);
            fb.switch_to_block(hot);
            fb.ret(&[n]);
            fb.finish();
        }
        let mut m_cold = mb_cold.finish();
        m_cold.defined_func_mut(f_cold).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;
        assert!(
            !has_inline_copy_dyn(&m_cold, OptLevel::Aggressive),
            "cold-block dynamic memcpy must emit bl memcpy"
        );
    }

    fn has_inline_fill_dyn(m: &wz_ir::Module, opt: OptLevel) -> bool {
        let func_syms: Vec<SymRef> = (0..m.func_index.len()).map(|i| SymRef(i as u32)).collect();
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: func_syms.len() as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: false,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(m, &ctx);
        let lowered = lower_function_with_opt(&mi, &m.functions[0], opt).expect("lower");
        lowered
            .vcode
            .insts
            .iter()
            .any(|vi| matches!(vi.kind, MKind::InlineFillDyn { .. }))
    }

    #[test]
    fn inline_fill_dyn_gates_on_cold_loop_and_size() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();

        // 1. Small non-loop function calls memset helper (InlineFillDyn restricted to loops).
        let mut mb_small = ModuleBuilder::new(target);
        let f_small = mb_small.declare_function(
            "small_fill",
            vec![TypeId::PTR, TypeId::I8, TypeId::I64],
            vec![],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb_small.build_function(f_small);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let (dst, val, len) = (fb.param(0), fb.param(1), fb.param(2));
            fb.memset(dst, val, len, 1, false);
            fb.ret(&[]);
            fb.finish();
        }
        let mut m_small = mb_small.finish();
        m_small.defined_func_mut(f_small).unwrap().meta.opt_level = wz_ir::OptLevel::Default;
        assert!(!has_inline_fill_dyn(&m_small, OptLevel::Default));

        // 2. Large non-loop function (> 100 insts, loop_depth == 0) calls memset helper.
        let mut mb_large = ModuleBuilder::new(target);
        let f_large = mb_large.declare_function(
            "large_fill",
            vec![TypeId::PTR, TypeId::I8, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb_large.build_function(f_large);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let (dst, val, mut acc) = (fb.param(0), fb.param(1), fb.param(2));
            let c1 = fb.const_int(TypeId::I64, 1);
            for _ in 0..110 {
                acc = fb.add(acc, c1);
            }
            fb.memset(dst, val, acc, 1, false);
            fb.ret(&[acc]);
            fb.finish();
        }
        let mut m_large = mb_large.finish();
        m_large.defined_func_mut(f_large).unwrap().meta.opt_level = wz_ir::OptLevel::Default;
        assert!(!has_inline_fill_dyn(&m_large, OptLevel::Default));

        // 3. Large function with memset inside a non-cold loop keeps InlineFillDyn.
        let mut mb_loop = ModuleBuilder::new(target);
        let f_loop = mb_loop.declare_function(
            "large_loop_fill",
            vec![TypeId::PTR, TypeId::I8, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb_loop.build_function(f_loop);
            let entry = fb.create_block();
            let loop_bb = fb.create_block();
            let exit_bb = fb.create_block();
            fb.switch_to_block(entry);
            let (dst, val, mut acc) = (fb.param(0), fb.param(1), fb.param(2));
            let c1 = fb.const_int(TypeId::I64, 1);
            for _ in 0..110 {
                acc = fb.add(acc, c1);
            }
            fb.jump(loop_bb);
            fb.switch_to_block(loop_bb);
            let (phi, cnt) = fb.phi(TypeId::I64, &[(entry, acc)]);
            fb.memset(dst, val, cnt, 1, false);
            let next = fb.sub(cnt, c1);
            fb.add_phi_incoming(phi, loop_bb, next);
            let z = fb.const_int(TypeId::I64, 0);
            let cond = fb.icmp(wz_ir::ICmpPred::Ne, next, z);
            fb.branch(cond, loop_bb, exit_bb);
            fb.switch_to_block(exit_bb);
            fb.ret(&[next]);
            fb.finish();
        }
        let mut m_loop = mb_loop.finish();
        m_loop.defined_func_mut(f_loop).unwrap().meta.opt_level = wz_ir::OptLevel::Default;
        assert!(has_inline_fill_dyn(&m_loop, OptLevel::Default));

        // 4. Cold block memset calls helper even in a small function.
        let mut mb_cold = ModuleBuilder::new(target);
        let f_cold = mb_cold.declare_function(
            "cold_fill",
            vec![TypeId::PTR, TypeId::I8, TypeId::I64, TypeId::I1],
            vec![],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb_cold.build_function(f_cold);
            let entry = fb.create_block();
            let cold = fb.create_block();
            let hot = fb.create_block();
            fb.set_block_cold(cold, true);
            fb.switch_to_block(entry);
            let (dst, val, n, cond) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
            fb.branch(cond, cold, hot);
            fb.switch_to_block(cold);
            fb.memset(dst, val, n, 1, false);
            fb.ret(&[]);
            fb.switch_to_block(hot);
            fb.ret(&[]);
            fb.finish();
        }
        let mut m_cold = mb_cold.finish();
        m_cold.defined_func_mut(f_cold).unwrap().meta.opt_level = wz_ir::OptLevel::Default;
        assert!(!has_inline_fill_dyn(&m_cold, OptLevel::Default));
    }

    #[test]
    fn match_reg_index_unwraps_and_u32_and_clean_zext_load_i8_only() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let lower_one = |m: &wz_ir::Module| -> crate::isel::Lowered {
            let func_syms: Vec<SymRef> = (0..m.func_index.len()).map(|i| SymRef(i as u32)).collect();
            let ctx = ModuleCtx {
                func_syms: &func_syms,
                data_syms: &[],
                extern_data: &[],
                first_free_sym: func_syms.len() as u32,
                pic: true,
                emit_debug: false,
                verify_regalloc: false,
                force_dwarf_unwind: false,
                patchable_min_prefix: 0,
                outline_size_opt: false,
            };
            let mi = ModuleInfo::new(m, &ctx);
            lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default).expect("lower")
        };

        // 1. `And(x, 0xffff_ffff)` unwraps to `RegExtend::Uxtw` with no `and` instruction.
        let mut mb_and = ModuleBuilder::new(target);
        let f_and = mb_and.declare_function(
            "idx_and_u32",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I32],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb_and.build_function(f_and);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let (base, x) = (fb.param(0), fb.param(1));
            let mask = fb.const_int(TypeId::I64, 0xffff_ffff);
            let masked = fb.binop(Opcode::And, wz_ir::InstFlags::NONE, x, mask);
            let ptr = fb.ptr_offset(base, masked);
            let v = fb.load(ptr, TypeId::I32, 4);
            fb.ret(&[v]);
            fb.finish();
        }
        let lowered_and = lower_one(&mb_and.finish());
        assert!(
            lowered_and.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::LoadStore {
                    op: LdStOp::LdrW,
                    mode: AddrMode::Reg {
                        extend: RegExtend::Uxtw,
                        shifted: false,
                        ..
                    },
                    ..
                })
            )),
            "expected And(x, 0xffff_ffff) to fold into ldr w, [base, w_x, uxtw]"
        );

        // 2. `ZExt(Load(I8) -> i64)` unwraps cleanly to `RegExtend::Lsl` (no `and #0xff`).
        let mut mb_ld = ModuleBuilder::new(target);
        let f_ld = mb_ld.declare_function(
            "idx_zext_load_i8",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I32],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb_ld.build_function(f_ld);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let (tbl, byte_ptr) = (fb.param(0), fb.param(1));
            let b = fb.load(byte_ptr, TypeId::I8, 1);
            let idx = fb.cast(Opcode::ZExt, b, TypeId::I64);
            let c2 = fb.const_int(TypeId::I64, 2);
            let off = fb.binop(Opcode::Shl, wz_ir::InstFlags::NONE, idx, c2);
            let ptr = fb.ptr_offset(tbl, off);
            let v = fb.load(ptr, TypeId::I32, 4);
            fb.ret(&[v]);
            fb.finish();
        }
        let lowered_ld = lower_one(&mb_ld.finish());
        assert!(
            lowered_ld.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::LoadStore {
                    op: LdStOp::LdrW,
                    mode: AddrMode::Reg {
                        extend: RegExtend::Lsl,
                        shifted: true,
                        ..
                    },
                    ..
                })
            )),
            "expected Shl(ZExt(Load(I8)), 2) to fold into ldr w, [base, x_b, lsl #2]"
        );
        assert!(
            !lowered_ld.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::LogicalImm {
                    op: crate::enc::LogicImmOp::And,
                    ..
                })
            )),
            "ZExt(Load(I8)) index must not emit a redundant and #0xff"
        );

        // 3. `ZExt(Add(i8, i8) -> i64)` must NOT skip zero-extension (keeps `and #0xff`).
        let mut mb_add = ModuleBuilder::new(target);
        let f_add = mb_add.declare_function(
            "idx_zext_add_i8",
            vec![TypeId::PTR, TypeId::I8, TypeId::I8],
            vec![TypeId::I32],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb_add.build_function(f_add);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let (tbl, a, b) = (fb.param(0), fb.param(1), fb.param(2));
            let sum = fb.binop(Opcode::Add, wz_ir::InstFlags::NONE, a, b);
            let idx = fb.cast(Opcode::ZExt, sum, TypeId::I64);
            let ptr = fb.ptr_offset(tbl, idx);
            let v = fb.load(ptr, TypeId::I32, 4);
            fb.ret(&[v]);
            fb.finish();
        }
        let lowered_add = lower_one(&mb_add.finish());
        assert!(
            lowered_add.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::LogicalImm {
                    op: crate::enc::LogicImmOp::And,
                    ..
                })
            )),
            "ZExt(Add(i8, i8)) must preserve zero-extension via and #0xff"
        );
    }

    #[test]
    fn inline_copy_dyn_sets_inline_fast_for_small_o3_non_loop() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "small_o3_copy",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.memcpy(fb.param(0), fb.param(1), fb.param(2), 1, false);
            fb.ret(&[]);
            fb.finish();
        }
        let mut m = mb.finish();
        m.defined_func_mut(fid).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;
        let func_syms = vec![SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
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
        let l_o3 = lower_function_with_opt(&mi, &m.functions[0], OptLevel::Aggressive).expect("o3");
        assert!(
            l_o3.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::InlineCopyDyn {
                    inline_fast: true,
                    ..
                }
            )),
            "small non-cold -O3 memcpy should inline_fast"
        );
        let l_o2 = lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default).expect("o2");
        assert!(
            l_o2.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::InlineCopyDyn {
                    inline_fast: false,
                    ..
                }
            )),
            "non-loop -O2 memcpy should keep compact helper call"
        );
    }

    #[test]
    fn inline_copy_dyn_limits_non_loop_inline_fast_and_preserves_loops() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let ctx_syms = vec![SymRef(0)];
        fn mk_ctx<'a>(func_syms: &'a [SymRef]) -> ModuleCtx<'a> {
            ModuleCtx {
                func_syms,
                data_syms: &[],
                extern_data: &[],
                first_free_sym: 1,
                pic: true,
                emit_debug: false,
                verify_regalloc: false,
                force_dwarf_unwind: false,
                patchable_min_prefix: 0,
                outline_size_opt: false,
            }
        }

        // 1. Two non-loop dynamic memcpys in a small -O3 function must use compact helper stub.
        let mut mb2 = ModuleBuilder::new(target);
        let f2 = mb2.declare_function(
            "two_non_loop_copies",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb2.build_function(f2);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let (dst, src, n) = (fb.param(0), fb.param(1), fb.param(2));
            fb.memcpy(dst, src, n, 1, false);
            fb.memcpy(dst, src, n, 1, false);
            fb.ret(&[]);
            fb.finish();
        }
        let mut m2 = mb2.finish();
        m2.defined_func_mut(f2).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;
        let ctx = mk_ctx(&ctx_syms);
        let mi2 = ModuleInfo::new(&m2, &ctx);
        let l2 = lower_function_with_opt(&mi2, &m2.functions[0], OptLevel::Aggressive).expect("l2");
        let flags2: Vec<bool> = l2
            .vcode
            .insts
            .iter()
            .filter_map(|vi| match vi.kind {
                MKind::InlineCopyDyn { inline_fast, .. } => Some(inline_fast),
                _ => None,
            })
            .collect();
        assert_eq!(flags2, vec![false, false]);

        // 2. Single non-loop dynamic memcpy in a medium (>120 insts) -O3 function must use stub.
        let mut mb_med = ModuleBuilder::new(target);
        let f_med = mb_med.declare_function(
            "med_non_loop_copy",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb_med.build_function(f_med);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let (dst, src, mut acc) = (fb.param(0), fb.param(1), fb.param(2));
            let c1 = fb.const_int(TypeId::I64, 1);
            for _ in 0..130 {
                acc = fb.add(acc, c1);
            }
            fb.memcpy(dst, src, acc, 1, false);
            fb.ret(&[acc]);
            fb.finish();
        }
        let mut m_med = mb_med.finish();
        m_med.defined_func_mut(f_med).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;
        let mi_med = ModuleInfo::new(&m_med, &ctx);
        let l_med =
            lower_function_with_opt(&mi_med, &m_med.functions[0], OptLevel::Aggressive).expect("med");
        assert!(
            l_med.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::InlineCopyDyn {
                    inline_fast: false,
                    ..
                }
            )),
            "non-loop dynamic memcpy in >120 inst function must use compact stub"
        );

        // 3. Dynamic memcpy inside a loop stays inline_fast even with 2 dynamic memcpys.
        let mut mb_loop = ModuleBuilder::new(target);
        let f_loop = mb_loop.declare_function(
            "loop_copy",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb_loop.build_function(f_loop);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let exit = fb.create_block();
            let (dst, src, n) = (fb.param(0), fb.param(1), fb.param(2));
            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            fb.memcpy(dst, src, n, 1, false);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (phi, i) = fb.phi(TypeId::I64, &[(entry, c0)]);
            fb.memcpy(dst, src, n, 1, false);
            let ni = fb.add(i, c1);
            let cont = fb.icmp(wz_ir::ICmpPred::Ult, ni, n);
            fb.branch(cont, hdr, exit);
            fb.add_phi_incoming(phi, hdr, ni);
            fb.switch_to_block(exit);
            fb.ret(&[]);
            fb.finish();
        }
        let mut m_loop = mb_loop.finish();
        m_loop.defined_func_mut(f_loop).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;
        let mi_loop = ModuleInfo::new(&m_loop, &ctx);
        let l_loop =
            lower_function_with_opt(&mi_loop, &m_loop.functions[0], OptLevel::Default).expect("lp");
        let loop_flags: Vec<bool> = l_loop
            .vcode
            .insts
            .iter()
            .filter_map(|vi| match vi.kind {
                MKind::InlineCopyDyn { inline_fast, .. } => Some(inline_fast),
                _ => None,
            })
            .collect();
        assert_eq!(loop_flags, vec![false, true]);
    }

    #[test]
    fn memcpy_96b_uses_neon_q_waves_and_memset_64b_zero_uses_q_pair() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "mem_q_waves",
            vec![TypeId::PTR, TypeId::PTR],
            vec![],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let (dst, src) = (fb.param(0), fb.param(1));
            let c96 = fb.const_int(TypeId::I64, 96);
            let c64 = fb.const_int(TypeId::I64, 64);
            let c0 = fb.const_int(TypeId::I8, 0);
            fb.memcpy(dst, src, c96, 1, false);
            fb.memset(dst, c0, c64, 1, false);
            fb.ret(&[]);
            fb.finish();
        }
        let mut m = mb.finish();
        m.defined_func_mut(fid).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;
        let ctx = ModuleCtx {
            func_syms: &[SymRef(0)],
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
        let compiled = crate::compile_module_with_opt(&m, &ctx, OptLevel::Aggressive)
            .expect("compile mem_q_waves");
        let ws: Vec<u32> = compiled.functions[0]
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let ldp_q = ws.iter().filter(|&&w| (w & 0xFFC0_0000) == 0xAD40_0000).count();
        let stp_q = ws.iter().filter(|&&w| (w & 0xFFC0_0000) == 0xAD00_0000).count();
        assert_eq!(ldp_q, 3, "96B memcpy should emit 3 ldp q pairs: {ws:#x?}");
        assert_eq!(stp_q, 5, "96B memcpy (3) + 64B zero memset (2) should emit 5 stp q pairs: {ws:#x?}");
        let movi_zero_2d = crate::enc::encode(&A64Inst::VecMovi {
            arr: crate::enc::VArr::D2,
            rd: crate::enc::VReg::new(0),
            imm8: 0,
            shift: 0,
            invert: false,
        });
        assert!(
            ws.iter().any(|&w| (w & 0xFFFF_FFE0) == movi_zero_2d),
            "64B zero memset should emit movi.2d v, #0: {ws:#x?}"
        );
    }

    #[test]
    fn multi_use_same_block_ptr_offset_keeps_base_materialized_for_ldp_q() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "ptr_multi_use_ldp",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::V128_I8],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let (base, idx) = (fb.param(0), fb.param(1));
            let c16 = fb.const_int(TypeId::I64, 16);
            let c32 = fb.const_int(TypeId::I64, 32);
            let c48 = fb.const_int(TypeId::I64, 48);
            let p0 = fb.ptr_offset(base, idx);
            let p1 = fb.ptr_offset(p0, c16);
            let p2 = fb.ptr_offset(p0, c32);
            let p3 = fb.ptr_offset(p0, c48);
            let v0 = fb.load(p0, TypeId::V128_I8, 1);
            let v1 = fb.load(p1, TypeId::V128_I8, 1);
            let v2 = fb.load(p2, TypeId::V128_I8, 1);
            let v3 = fb.load(p3, TypeId::V128_I8, 1);
            let s01 = fb.add(v0, v1);
            let s23 = fb.add(v2, v3);
            let s = fb.add(s01, s23);
            fb.ret(&[s]);
            fb.finish();
        }
        let m = mb.finish();
        let ctx = ModuleCtx {
            func_syms: &[SymRef(0)],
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
        let compiled = crate::compile_module_with_opt(&m, &ctx, OptLevel::Default)
            .expect("compile ptr_multi_use_ldp");
        let ws: Vec<u32> = compiled.functions[0]
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let ldp_q = ws.iter().filter(|&&w| (w & 0xFFC0_0000) == 0xAD40_0000).count();
        assert_eq!(ldp_q, 2, "expected 2 paired ldp q instructions from shared base: {ws:#x?}");
    }

    #[test]
    fn memcpy_16b_memmove_and_small_unaligned_overlap_copies() {
        let lower_ops = |len: u64, overlap: bool| -> Vec<MKind> {
            let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
            let mut m = wz_ir::Module::new(target);
            let fid = m.define_function(
                "copy_test",
                wz_ir::Signature::new(
                    vec![TypeId::PTR, TypeId::PTR],
                    vec![],
                    wz_ir::CallingConv::Aapcs64,
                ),
                Some(wz_ir::FunctionMeta::new(target.features)),
            );
            {
                let f = m.defined_func_mut(fid).unwrap();
                let b0 = f.create_block();
                let (dst, src) = (f.params[0], f.params[1]);
                let mut fb = wz_ir::FunctionBuilder::new(f);
                fb.switch_to_block(b0);
                let n = fb.const_int(TypeId::I64, u128::from(len));
                if overlap {
                    fb.memmove(dst, src, n, 1, false);
                } else {
                    fb.memcpy(dst, src, n, 1, false);
                }
                fb.ret(&[]);
            }
            let ctx = ModuleCtx {
                func_syms: &[SymRef(0)],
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
            let mi = crate::isel::ModuleInfo::new(&m, &ctx);
            let lowered =
                crate::isel::lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default)
                    .expect("lower copy_test");
            lowered.vcode.insts.iter().map(|vi| vi.kind.clone()).collect()
        };

        // 16-byte memmove -> 1 Q load strictly before 1 Q store (no InlineCopy).
        let mv16 = lower_ops(16, true);
        assert!(
            !mv16.iter().any(|k| matches!(k, MKind::InlineCopy { .. })),
            "16B memmove must use Q load/store: {mv16:?}"
        );
        let q_ld = mv16
            .iter()
            .position(|k| matches!(k, MKind::Mem { load: true, op: MemOp::Fp(FpMemSize::Q), off: 0, .. }))
            .unwrap();
        let q_st = mv16
            .iter()
            .position(|k| matches!(k, MKind::Mem { load: false, op: MemOp::Fp(FpMemSize::Q), off: 0, .. }))
            .unwrap();
        assert!(q_ld < q_st);

        // 15-byte memcpy -> 2 X loads (0, 7) strictly before 2 X stores (0, 7).
        let cp15 = lower_ops(15, false);
        assert!(
            !cp15.iter().any(|k| matches!(k, MKind::InlineCopy { .. })),
            "15B memcpy must use overlapping X loads/stores: {cp15:?}"
        );
        let mems15: Vec<(bool, LdStOp, i64)> = cp15
            .iter()
            .filter_map(|k| match *k {
                MKind::Mem { load, op: MemOp::Int(o), off, .. } => Some((load, o, off)),
                _ => None,
            })
            .collect();
        assert_eq!(
            mems15,
            vec![
                (true, LdStOp::LdrX, 0),
                (true, LdStOp::LdrX, 7),
                (false, LdStOp::StrX, 0),
                (false, LdStOp::StrX, 7),
            ]
        );

        // 7-byte memcpy -> 2 W loads (0, 3) strictly before 2 W stores (0, 3).
        let cp7 = lower_ops(7, false);
        let mems7: Vec<(bool, LdStOp, i64)> = cp7
            .iter()
            .filter_map(|k| match *k {
                MKind::Mem { load, op: MemOp::Int(o), off, .. } => Some((load, o, off)),
                _ => None,
            })
            .collect();
        assert_eq!(
            mems7,
            vec![
                (true, LdStOp::LdrW, 0),
                (true, LdStOp::LdrW, 3),
                (false, LdStOp::StrW, 0),
                (false, LdStOp::StrW, 3),
            ]
        );

        // Unaligned 32-byte memcpy -> 2 Q loads strictly before 2 Q stores.
        let cp32 = lower_ops(32, false);
        let mems32: Vec<(bool, i64)> = cp32
            .iter()
            .filter_map(|k| match *k {
                MKind::Mem { load, op: MemOp::Fp(FpMemSize::Q), off, .. } => Some((load, off)),
                _ => None,
            })
            .collect();
        assert_eq!(mems32, vec![(true, 0), (true, 16), (false, 0), (false, 16)]);
    }

    #[test]
    fn neon_ldp_stp_q_for_32b_memmove_and_32b_48b_zero_memset() {
        let compile_fn = |opt: OptLevel, build: &dyn Fn(&mut wz_ir::FunctionBuilder<'_>, wz_ir::ValueId, wz_ir::ValueId)| -> Vec<u32> {
            let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
            let mut m = wz_ir::Module::new(target);
            let fid = m.define_function(
                "mem_q_32",
                wz_ir::Signature::new(
                    vec![TypeId::PTR, TypeId::PTR],
                    vec![],
                    wz_ir::CallingConv::Aapcs64,
                ),
                Some(wz_ir::FunctionMeta::new(target.features)),
            );
            {
                let f = m.defined_func_mut(fid).unwrap();
                let b0 = f.create_block();
                let (dst, src) = (f.params[0], f.params[1]);
                let mut fb = wz_ir::FunctionBuilder::new(f);
                fb.switch_to_block(b0);
                build(&mut fb, dst, src);
                fb.ret(&[]);
            }
            let ctx = ModuleCtx {
                func_syms: &[SymRef(0)],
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
            let compiled = crate::compile_module_with_opt(&m, &ctx, opt).expect("compile mem_q_32");
            compiled.functions[0]
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect()
        };

        let movi_zero_2d = crate::enc::encode(&A64Inst::VecMovi {
            arr: crate::enc::VArr::D2,
            rd: crate::enc::VReg::new(0),
            imm8: 0,
            shift: 0,
            invert: false,
        });

        // 1. 32B `memmove` at `-Os` emits 1 `ldp q` strictly before 1 `stp q` (no call).
        let mv32_ws = compile_fn(OptLevel::Size, &|fb, dst, src| {
            let n = fb.const_int(TypeId::I64, 32);
            fb.memmove(dst, src, n, 1, false);
        });
        let ldp_pos = mv32_ws
            .iter()
            .position(|&w| (w & 0xFFC0_0000) == 0xAD40_0000)
            .expect("32B memmove must emit ldp q");
        let stp_pos = mv32_ws
            .iter()
            .position(|&w| (w & 0xFFC0_0000) == 0xAD00_0000)
            .expect("32B memmove must emit stp q");
        assert!(ldp_pos < stp_pos, "32B memmove must load before store: {mv32_ws:#x?}");

        // 2. 32B `memset(0)` emits `movi.2d v, #0; stp q, q, [dst, #0]`.
        let ms32_ws = compile_fn(OptLevel::Default, &|fb, dst, _src| {
            let z = fb.const_int(TypeId::I8, 0);
            let n = fb.const_int(TypeId::I64, 32);
            fb.memset(dst, z, n, 1, false);
        });
        assert!(
            ms32_ws.iter().any(|&w| (w & 0xFFFF_FFE0) == movi_zero_2d),
            "32B memset(0) must emit movi.2d v, #0: {ms32_ws:#x?}"
        );
        assert_eq!(
            ms32_ws.iter().filter(|&&w| (w & 0xFFC0_0000) == 0xAD00_0000).count(),
            1,
            "32B memset(0) must emit 1 stp q: {ms32_ws:#x?}"
        );

        // 3. 48B `memset(0)` emits `movi.2d v, #0; stp q, q, [dst, #0]; str q, [dst, #32]`.
        let ms48_ws = compile_fn(OptLevel::Default, &|fb, dst, _src| {
            let z = fb.const_int(TypeId::I8, 0);
            let n = fb.const_int(TypeId::I64, 48);
            fb.memset(dst, z, n, 1, false);
        });
        assert_eq!(
            ms48_ws.iter().filter(|&&w| (w & 0xFFC0_0000) == 0xAD00_0000).count(),
            1,
            "48B memset(0) must emit 1 stp q: {ms48_ws:#x?}"
        );
        assert_eq!(
            ms48_ws.iter().filter(|&&w| (w & 0xFFC0_0000) == 0x3D80_0000).count(),
            1,
            "48B memset(0) must emit 1 str q tail: {ms48_ws:#x?}"
        );
    }

    #[test]
    fn const_rodata_small_memcpy_and_extern_call_inline_true_false_and_byval_ldp_q() {
        use wz_ir::DataSection;

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = wz_ir::Module::new(target);
        let d_true = m.add_data_object("s_true", 1, DataSection::Rodata, b"true".to_vec());
        let d_false = m.add_data_object("s_false", 1, DataSection::Rodata, b"false".to_vec());
        let memcpy_ext = m.declare_extern_func(
            "memcpy",
            wz_ir::Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::PTR],
                wz_target::CallingConv::C,
            ),
        );
        let fid_true = m.define_function(
            "copy_true",
            wz_ir::Signature::new(vec![TypeId::PTR], vec![TypeId::PTR], wz_target::CallingConv::C),
            None,
        );
        {
            let f = m.defined_func_mut(fid_true).unwrap();
            let mut fb = wz_ir::FunctionBuilder::new(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let dst = fb.param(0);
            let src = fb.addr_of_data(d_true);
            let len = fb.const_int(TypeId::I64, 4);
            let r = fb.call(memcpy_ext, &[dst, src, len], TypeId::PTR, None, None).unwrap();
            fb.ret(&[r]);
        }
        let fid_false = m.define_function(
            "copy_false",
            wz_ir::Signature::new(vec![TypeId::PTR], vec![], wz_target::CallingConv::C),
            None,
        );
        {
            let f = m.defined_func_mut(fid_false).unwrap();
            let mut fb = wz_ir::FunctionBuilder::new(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let dst = fb.param(0);
            let src = fb.addr_of_data(d_false);
            let len = fb.const_int(TypeId::I64, 5);
            fb.memcpy(dst, src, len, 1, false);
            fb.ret(&[]);
        }
        for f in &mut m.functions {
            f.meta.opt_level = wz_ir::OptLevel::Default;
        }
        let func_syms: Vec<SymRef> = (0..m.func_index.len() as u32).map(SymRef).collect();
        let data_syms: Vec<SymRef> = (0..m.data_objects.len())
            .map(|i| SymRef((func_syms.len() + i) as u32))
            .collect();
        let ctx = crate::ModuleCtx {
            func_syms: &func_syms,
            data_syms: &data_syms,
            extern_data: &[false, false],
            first_free_sym: (func_syms.len() + data_syms.len()) as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled = crate::compile_module_with_opt(&m, &ctx, OptLevel::Default).unwrap();
        for (fid, want_strb) in [(fid_true, false), (fid_false, true)] {
            let cf = compiled.functions.iter().find(|c| c.func == fid).unwrap();
            assert!(
                !cf.relocs.iter().any(|r| r.kind == wz_obj::RelocKind::Arm64Call26),
                "const small memcpy must not call _memcpy: {:?}",
                cf.relocs
            );
            assert!(
                !cf.relocs.iter().any(|r| matches!(r.kind, wz_obj::RelocKind::Arm64Page21)),
                "immutable rodata copy must materialize immediate store without adrp: {:?}",
                cf.relocs
            );
            let ws: Vec<u32> = cf.bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
            assert!(
                ws.iter().any(|&w| (w & 0xFFC0_0000) == 0xB900_0000),
                "expected str w for 4/5B copy: {ws:#x?}"
            );
            assert_eq!(
                ws.iter().any(|&w| (w & 0xFFC0_0000) == 0x3900_0000),
                want_strb,
                "unexpected strb presence for copy: {ws:#x?}"
            );
        }
    }
}
