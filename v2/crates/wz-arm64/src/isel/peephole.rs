//! General-purpose ARM64 instruction-selection peepholes:
//! - `SExt(Load(I8|I16|I32))` -> sign-extending load (`ldrsb`/`ldrsh`/`ldrsw`),
//!   including register-offset scaled addressing (`ldrsw x0, [x26, x0, lsl #2]`).
//! - Recent `Sub(a, b)` / `Sub(a, #imm)` / `Add(a, #imm)` + `ICmp(a, b)` ->
//!   in-place upgrade to flag-setting `subs` / `adds`, eliding redundant `cmp`/`cmn`.

use wz_ir::{BlockId, InstFlags, Opcode, TypeId, ValueId};
use wz_regalloc::{Constraint, Operand, VReg};

use super::Lower;
use crate::enc::{A64Inst, AddSubOp, BitfieldOp, CarryOp, Cond, Gpr, LdStOp, LogicImmOp, Shift, Size};
use crate::vcode::MKind;
use crate::CodegenError;

/// Maps `(load_ty, sext_dst_ty)` to the exact AArch64 sign-extending load opcode.
#[inline]
pub(crate) fn sext_load_op(src_ty: TypeId, dst_ty: TypeId) -> Option<LdStOp> {
    match (src_ty, dst_ty) {
        (TypeId::I8, TypeId::I32) => Some(LdStOp::LdrsbW),
        (TypeId::I8, TypeId::I64) => Some(LdStOp::LdrsbX),
        (TypeId::I16, TypeId::I32) => Some(LdStOp::LdrshW),
        (TypeId::I16, TypeId::I64) => Some(LdStOp::LdrshX),
        (TypeId::I32, TypeId::I64) => Some(LdStOp::Ldrsw),
        _ => None,
    }
}

/// Returns `true` if `kind` may read PSTATE.NZCV flags.
/// Note: callers also require `mkind_preserves_nzcv(kind)`, which already filters out
/// calls, inline asm, `ccmp`, `adds`/`subs`, `ands`, and memory bulk pseudos.
#[inline]
pub(crate) fn mkind_reads_nzcv(kind: &MKind) -> bool {
    match kind {
        MKind::Real(inst) => matches!(
            inst,
            A64Inst::BCond { .. }
                | A64Inst::CondSelect { .. }
                | A64Inst::FpCsel { .. }
                | A64Inst::AddSubCarry {
                    op: CarryOp::Adc | CarryOp::Adcs | CarryOp::Sbc | CarryOp::Sbcs,
                    ..
                }
        ),
        MKind::BrFlags { .. } => true,
        _ => false,
    }
}

impl<'a> Lower<'a> {
    /// Marks non-volatile `Load(I8|I16|I32)` instructions whose consumers are a `SExt` to
    /// `I32`/`I64` (and for `I8`/`I16`, optionally signed `ICmp`s that only depend on the
    /// low/sign bits, such as `icmp.sge(x, 0)` -> `tbz #15`), so `lower_load` directly emits
    /// `ldrsb`/`ldrsh`/`ldrsw` and `lower_cast` becomes a zero-cost alias.
    pub(crate) fn compute_sext_loads(&mut self) {
        let f = self.f;
        for (b, _) in f.blocks.iter().enumerate() {
            if self.cfg.ir_to_m[b].is_none() {
                continue;
            }
            for iid in f.block_insts(BlockId::from_usize(b)) {
                let inst = &f.insts[iid.index()];
                if inst.op != Opcode::SExt || !inst.result.is_valid() {
                    continue;
                }
                if self.uses[inst.result.index()] == 0 || self.is_fused(inst.result) {
                    continue;
                }
                let ops = f.inst_raw_operands(inst);
                if ops.len() != 1 {
                    continue;
                }
                let src = ValueId::new(ops[0]);
                let use_cnt = self.uses[src.index()];
                if use_cnt == 0 || use_cnt > 4 || self.is_fused(src) {
                    continue;
                }
                let Some(def) = self.def_inst(src) else {
                    continue;
                };
                if def.op != Opcode::Load || def.flags.contains(InstFlags::VOLATILE) {
                    continue;
                }
                let src_ty = self.ty(src);
                let dst_ty = self.ty(inst.result);
                if sext_load_op(src_ty, dst_ty).is_none() {
                    continue;
                }
                if use_cnt > 1 {
                    // Only allow multi-use `I8`/`I16` loads when every use is either `SExt`
                    // to the same `dst_ty` or a signed `ICmp` (which preserves semantics
                    // identically under `ldrsb`/`ldrsh`, e.g. `tbz #15` or `sxth + cmp`).
                    if !matches!(src_ty, TypeId::I8 | TypeId::I16) {
                        continue;
                    }
                    let mut all_ok = true;
                    let mut seen = 0u32;
                    'scan: for (ub, _) in f.blocks.iter().enumerate() {
                        if self.cfg.ir_to_m[ub].is_none() {
                            continue;
                        }
                        for uiid in f.block_insts(BlockId::from_usize(ub)) {
                            let uinst = &f.insts[uiid.index()];
                            let mut hits = 0u32;
                            super::for_each_value_operand(f, uinst, |v| {
                                if v == src {
                                    hits += 1;
                                }
                            });
                            if hits == 0 {
                                continue;
                            }
                            seen += hits;
                            let ok = match uinst.op {
                                Opcode::SExt => {
                                    uinst.result.is_valid() && self.ty(uinst.result) == dst_ty
                                }
                                Opcode::ICmp => matches!(
                                    wz_ir::ICmpPred::from_u16(uinst.aux),
                                    Some(
                                        wz_ir::ICmpPred::Slt
                                            | wz_ir::ICmpPred::Sle
                                            | wz_ir::ICmpPred::Sgt
                                            | wz_ir::ICmpPred::Sge
                                    )
                                ),
                                _ => false,
                            };
                            if !ok {
                                all_ok = false;
                                break 'scan;
                            }
                            if seen >= use_cnt {
                                break 'scan;
                            }
                        }
                    }
                    if !all_ok {
                        continue;
                    }
                }
                self.sext_load_dst[src.index()] = Some(dst_ty);
            }
        }
    }

    /// Scans backwards within the current machine block (up to 6 flag-independent instructions)
    /// for `sub rd, ra, rb` (unshifted `AddSubShifted`) and upgrades it in place to `subs rd, ra, rb`.
    /// Sound for ALL signed and unsigned `ICmp` predicates because `cmp ra, rb` is architecturally
    /// `subs xzr, ra, rb`.
    pub(crate) fn try_upgrade_recent_sub_to_subs(&mut self, size: Size, ra: VReg, rb: VReg) -> bool {
        let block_start = self.vc.blocks[self.cur as usize].start as usize;
        let end = self.vc.insts.len();
        let min_idx = end.saturating_sub(6).max(block_start);
        for idx in (min_idx..end).rev() {
            let vi = &self.vc.insts[idx];
            if let MKind::Real(A64Inst::AddSubShifted {
                op: AddSubOp::Sub,
                size: s,
                rd,
                rn,
                rm,
                shift: Shift::Lsl,
                amount: 0,
            }) = vi.kind
                && s == size
                && !rd.is_sp()
                && !rd.is_zr()
                && rd.index() == 0
                && rn.index() == 1
                && rm.index() == 2
                && vi.ops_len == 3
            {
                let s0 = vi.ops_start as usize;
                if matches!(self.vc.ops[s0], Operand::Def(_, Constraint::AnyReg))
                    && self.vc.ops[s0 + 1] == Operand::Use(ra, Constraint::AnyReg)
                    && self.vc.ops[s0 + 2] == Operand::Use(rb, Constraint::AnyReg)
                {
                    if let MKind::Real(A64Inst::AddSubShifted { op, .. }) =
                        &mut self.vc.insts[idx].kind
                    {
                        *op = AddSubOp::Subs;
                    }
                    return true;
                }
            }
            if !super::mkind_preserves_nzcv(&vi.kind) || mkind_reads_nzcv(&vi.kind) {
                return false;
            }
            let s0 = vi.ops_start as usize;
            let s1 = s0 + vi.ops_len as usize;
            for op in &self.vc.ops[s0..s1] {
                if let Operand::Def(d, _) | Operand::EarlyClobber(d, _) = *op
                    && (d == ra || d == rb)
                {
                    return false;
                }
            }
        }
        false
    }

    /// Scans backwards within the current machine block for `sub rd, ra, #imm12` (or `add` for `cmn`)
    /// and upgrades it in place to `subs` (or `adds`), eliding a redundant `cmp`/`cmn` immediate.
    pub(crate) fn try_upgrade_recent_sub_imm_to_subs(
        &mut self,
        size: Size,
        ra: VReg,
        imm12: u16,
        is_add: bool,
    ) -> bool {
        let block_start = self.vc.blocks[self.cur as usize].start as usize;
        let end = self.vc.insts.len();
        let min_idx = end.saturating_sub(6).max(block_start);
        let match_op = if is_add { AddSubOp::Add } else { AddSubOp::Sub };
        let new_op = if is_add { AddSubOp::Adds } else { AddSubOp::Subs };
        for idx in (min_idx..end).rev() {
            let vi = &self.vc.insts[idx];
            if let MKind::Real(A64Inst::AddSubImm {
                op,
                size: s,
                rd,
                imm12: im,
                lsl12: false,
                ..
            }) = vi.kind
                && op == match_op
                && s == size
                && im == imm12
                && !rd.is_sp()
                && !rd.is_zr()
                && vi.ops_len == 2
            {
                let s0 = vi.ops_start as usize;
                if matches!(self.vc.ops[s0], Operand::Def(_, Constraint::AnyReg))
                    && self.vc.ops[s0 + 1] == Operand::Use(ra, Constraint::AnyReg)
                {
                    if let MKind::Real(A64Inst::AddSubImm { op, .. }) =
                        &mut self.vc.insts[idx].kind
                    {
                        *op = new_op;
                    }
                    return true;
                }
            }
            if !super::mkind_preserves_nzcv(&vi.kind) || mkind_reads_nzcv(&vi.kind) {
                return false;
            }
            let s0 = vi.ops_start as usize;
            let s1 = s0 + vi.ops_len as usize;
            for op in &self.vc.ops[s0..s1] {
                if let Operand::Def(d, _) | Operand::EarlyClobber(d, _) = *op
                    && d == ra
                {
                    return false;
                }
            }
        }
        false
    }

    /// If the immediately preceding `VInst` in the current machine block is a 64-bit
    /// `lsl ro, rn, #k` (`ubfm x, x, #(64-k), #(63-k)` with `1 <= k <= 63`) defining `ro`,
    /// pops it and returns `Some((rn, k))` so a single-use consumer (`PtrOffset`) can fold
    /// it into `add rd, base, rn, lsl #k` (e.g. `Mul(u, 24)` -> `add + add lsl #3`).
    pub(crate) fn try_take_last_lsl64(&mut self, off: ValueId, ro: VReg) -> Option<(VReg, u8)> {
        let meta = self.f.values.get(off.index())?;
        if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) || meta.def == u32::MAX {
            return None;
        }
        let block_start = self.vc.blocks[self.cur as usize].start as usize;
        if self.vc.insts.len() <= block_start {
            return None;
        }
        let last = self.vc.insts.last()?;
        if last.ir_inst != Some(meta.def) {
            return None;
        }
        let MKind::Real(A64Inst::Bitfield {
            op: BitfieldOp::Ubfm,
            size: Size::X,
            immr,
            imms,
            ..
        }) = last.kind
        else {
            return None;
        };
        if immr == 0 || immr >= 64 || imms + 1 != immr || last.ops_len != 2 {
            return None;
        }
        let s0 = last.ops_start as usize;
        if s0 + 2 != self.vc.ops.len() {
            return None;
        }
        if self.vc.ops[s0] != Operand::Def(ro, Constraint::AnyReg) {
            return None;
        }
        let Operand::Use(rn_vreg, Constraint::AnyReg) = self.vc.ops[s0 + 1] else {
            return None;
        };
        let k = 64 - immr;
        self.vc.insts.pop();
        self.vc.ops.truncate(s0);
        self.fused[off.index()] = true;
        self.vals[off.index()] = super::ValState::Unset;
        Some((rn_vreg, k))
    }

    /// If `v` is a `ConstVec` or `VecSplat(const)` whose 16-byte chunk(s) were hoisted into
    /// a dominating clobber-free loop preheader for `self.cur`, returns those hoisted `VReg`s.
    pub(crate) fn try_hoisted_vec_const_for_val(&self, v: ValueId) -> Option<Vec<VReg>> {
        let def = self.def_inst(v)?;
        match def.op {
            Opcode::ConstVec => {
                let wz_ir::ConstData::Vec { bytes, len } =
                    self.f.aux_consts.get(def.ops_start as usize)?
                else {
                    return None;
                };
                let nbytes = usize::from(*len);
                if !matches!(nbytes, 16 | 32 | 64) {
                    return None;
                }
                let mut out = Vec::with_capacity(nbytes / 16);
                for &chunk in bytes[..nbytes].as_chunks::<16>().0 {
                    out.push(self.lookup_hoisted_vconst(chunk)?);
                }
                Some(out)
            }
            Opcode::VecSplat => {
                let s_raw = *self.f.inst_raw_operands(def).first()?;
                let c = self.ir_const_int(ValueId::new(s_raw))?;
                let (_, lane, _, _, chunks) = super::simd::vec_neon_info(self.ty(v)).ok()?;
                let bytes = super::simd::vec_splat_const_bytes(lane, c as u64)?;
                let r = self.lookup_hoisted_vconst(bytes)?;
                Some(vec![r; chunks])
            }
            _ => None,
        }
    }

    /// Snapshots `val` as holding live NZCV flags with condition `cond` so downstream
    /// `ExtractResult(..., 1)`, `Branch`, `Select`, and `Not(i1)` can reuse the flags
    /// directly and let dead-instruction elimination drop redundant `cset`s.
    #[inline]
    pub(crate) fn record_live_flags(&mut self, val: ValueId, cond: Cond) {
        if !self.is_o0 {
            self.live_flags_state = Some((val, cond, self.vc.insts.len()));
        }
    }

    /// Forwards live NZCV flags from a multi-value producer (`AddOverflow`, `SubOverflow`,
    /// `MulOverflow`, `AtomicCmpXchg`, `AddCarry`, `SubBorrow`) to its lane-1 boolean
    /// `ExtractResult(pair, 1)` when all intervening machine instructions preserve NZCV.
    #[inline]
    pub(crate) fn propagate_pair_live_flags(&mut self, pair: ValueId, res: ValueId) {
        if self.is_o0 {
            return;
        }
        let Some((cval, cond, start_len)) = self.live_flags_state else {
            return;
        };
        if cval == pair
            && start_len <= self.vc.insts.len()
            && self.vc.insts[start_len..]
                .iter()
                .all(|vi| super::mkind_preserves_nzcv(&vi.kind))
        {
            self.live_flags_state = Some((res, cond, start_len));
        }
    }

    /// Lowers unsigned 32-bit or 64-bit `MulOverflow(x, 1 << k)` (`1 <= k < bits`) using
    /// `lsl lo, x, #k` + `tst x, #hi_mask` + `cset ne` instead of `mov` + `mul` + `umulh` + `cmp`.
    pub(crate) fn try_lower_pow2_umul_overflow(
        &mut self,
        bits: u8,
        a: ValueId,
        b: ValueId,
        res: ValueId,
    ) -> Result<Option<(VReg, VReg)>, CodegenError> {
        if bits != 64 && bits != 32 {
            return Ok(None);
        }
        let mask = if bits == 64 { u64::MAX } else { 0xffff_ffff };
        let pow2_k = |v: ValueId| -> Option<u8> {
            let c = (self.const_int(v)? as u64) & mask;
            if c >= 2 && c.is_power_of_two() {
                let k = c.trailing_zeros() as u8;
                (k < bits).then_some(k)
            } else {
                None
            }
        };
        let (x, k) = if let Some(k) = pow2_k(b) {
            (a, k)
        } else if let Some(k) = pow2_k(a) {
            (b, k)
        } else {
            return Ok(None);
        };
        let size = super::int::sz(bits);
        let rx = self.reg(x)?;
        let lo = self.rr(|d, s| A64Inst::lsl_imm(size, d, s, k), rx);
        let hi_mask = if bits == 64 {
            !((1u64 << (64 - k)) - 1)
        } else {
            u64::from(!((1u32 << (32 - k)) - 1))
        };
        self.real(|o| A64Inst::logic_imm(LogicImmOp::Ands, size, Gpr::ZR, o.ug(rx), hi_mask).unwrap());
        let ovf = self.cset(Cond::Ne);
        self.record_live_flags(res, Cond::Ne);
        Ok(Some((lo, ovf)))
    }

    /// Returns `true` if integer value `v` (of width `sb`) is already provably
    /// zero-extended within `db` bits (`0 <= v < (1 << db)`), allowing `Trunc`
    /// to skip emitting a redundant `and w, w, #(2^db - 1)` mask.
    pub(crate) fn already_zero_extended_to(&self, v: ValueId, sb: u8, db: u8) -> bool {
        self.already_zero_extended_rec(v, sb, db, 3)
    }

    fn already_zero_extended_rec(&self, v: ValueId, sb: u8, db: u8, depth: u8) -> bool {
        if db == 0 || db >= 64 || depth == 0 {
            return false;
        }
        let dst_mask = (1u64 << db) - 1;
        if let Some(c) = self.ir_const_int(v) {
            return c <= u128::from(dst_mask);
        }
        let Some(def) = self.def_inst(v) else {
            return false;
        };
        let ops = self.f.inst_raw_operands(def);
        match def.op {
            Opcode::ConstZero => true,
            Opcode::ICmp | Opcode::FCmp => true,
            Opcode::And if ops.len() >= 2 => {
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                self.already_zero_extended_rec(b, sb, db, depth - 1)
                    || self.already_zero_extended_rec(a, sb, db, depth - 1)
            }
            Opcode::Or | Opcode::Xor if ops.len() >= 2 => {
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                self.already_zero_extended_rec(a, sb, db, depth - 1)
                    && self.already_zero_extended_rec(b, sb, db, depth - 1)
            }
            Opcode::LShr if ops.len() >= 2 => self
                .ir_const_int(ValueId::new(ops[1]))
                .is_some_and(|sh| sh < u128::from(sb) && (sb as u128 - sh) <= u128::from(db)),
            Opcode::ZExt if !ops.is_empty() => {
                super::int_bits(self.ty(ValueId::new(ops[0]))).is_some_and(|ib| ib <= db)
            }
            Opcode::Select if ops.len() >= 3 => {
                let (t, f) = (ValueId::new(ops[1]), ValueId::new(ops[2]));
                self.already_zero_extended_rec(t, sb, db, depth - 1)
                    && self.already_zero_extended_rec(f, sb, db, depth - 1)
            }
            Opcode::Phi => {
                let mut saw = false;
                let mut all_ok = true;
                self.f.for_each_phi_incoming(def, |_, inc| {
                    if !all_ok || inc == v {
                        return;
                    }
                    saw = true;
                    if !self.already_zero_extended_rec(inc, sb, db, depth - 1) {
                        all_ok = false;
                    }
                });
                saw && all_ok
            }
            Opcode::ExtractResult if def.aux == 1 && !ops.is_empty() => {
                self.def_inst(ValueId::new(ops[0])).is_some_and(|p| {
                    matches!(
                        p.op,
                        Opcode::AddOverflow
                            | Opcode::SubOverflow
                            | Opcode::MulOverflow
                            | Opcode::AtomicCmpXchg
                            | Opcode::AddCarry
                            | Opcode::SubBorrow
                    )
                })
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, FunctionBuilder, ICmpPred, Module, Opcode, Signature, TypeId};
    use wz_target::{OptLevel, TargetSpec};

    use crate::enc::{A64Inst, AddSubOp, LdStOp, Shift, Size};
    use crate::isel::{ModuleInfo, lower_function_with_opt};
    use crate::vcode::MKind;
    use crate::{ModuleCtx, compile_module};

    fn arm64_target() -> TargetSpec {
        TargetSpec::parse("aarch64-apple-darwin").unwrap()
    }

    #[test]
    fn word_reversals_skip_only_unobserved_truncations() {
        use crate::enc::{DataProc1Op, LogicImmOp, LogicOp};
        use crate::isel::tests::compile_and_lower_with_opt;

        for (op, ty, rev, shared) in [
            (Opcode::Bswap, TypeId::I32, DataProc1Op::Rev, false),
            (Opcode::BitRev, TypeId::I32, DataProc1Op::Rbit, false),
            (Opcode::Bswap, TypeId::I32, DataProc1Op::Rev, true),
            (Opcode::Bswap, TypeId::I16, DataProc1Op::Rev16, false),
        ] {
            let mut m = Module::new(arm64_target());
            let sig = Signature::new(vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Aapcs64);
            let fid = m.define_function("reverse", sig, None);
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let ptr = f.params[0];
            let mut b = FunctionBuilder::new(f);
            b.switch_to_block(bb);
            let x = b.load(ptr, TypeId::I64, 8);
            let narrow = b.cast(Opcode::Trunc, x, ty);
            let reversed = b.unop(op, wz_ir::InstFlags::NONE, narrow);
            let mut result = b.cast(Opcode::ZExt, reversed, TypeId::I64);
            if shared {
                let original = b.cast(Opcode::ZExt, narrow, TypeId::I64);
                result = b.add(result, original);
            }
            b.ret(&[result]);

            let (l, _, _) = compile_and_lower_with_opt(&m, OptLevel::Aggressive);
            let mut saw_rev = false;
            let mut saw_mov = false;
            let mut saw_mask = false;
            for vi in &l.vcode.insts {
                match vi.kind {
                    MKind::Real(A64Inst::DataProc1 {
                        op, size: Size::W, ..
                    }) if op == rev => saw_rev = true,
                    MKind::Real(A64Inst::LogicalShifted {
                        op: LogicOp::Orr,
                        size: Size::W,
                        rn,
                        ..
                    }) if rn.is_zr() => saw_mov = true,
                    MKind::Real(A64Inst::LogicalImm {
                        op: LogicImmOp::And,
                        ..
                    }) => saw_mask = true,
                    _ => {}
                }
            }
            assert!(saw_rev);
            assert_eq!(
                saw_mov, shared,
                "a widened second use needs a clean upper half"
            );
            assert_eq!(
                saw_mask,
                ty == TypeId::I16,
                "REV16 also reverses bits 31:16"
            );
        }
    }

    #[test]
    fn fuses_sub_icmp_to_subs_sext_load_to_ldrsw_and_mul24_ptr_offset() {
        let target = arm64_target();
        let mut m = Module::new(target);
        // (base_i32: ptr, idx: i64, cap: i64, out_i32: ptr, vec_base: ptr) -> i64
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        let fid = m.define_function("arm64_peepholes", sig, None);
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let (base_i32, idx, cap, out_i32, vec_base) =
                (f.params[0], f.params[1], f.params[2], f.params[3], f.params[4]);
            let mut b = FunctionBuilder::new(f);
            b.switch_to_block(bb);

            // 1. Sub(idx, cap) + ICmp(Uge, idx, cap) -> Select (must fuse into `subs`, no `cmp`)
            let wrapped = b.sub(idx, cap);
            let ge = b.icmp(ICmpPred::Uge, idx, cap);
            let ring = b.select(ge, wrapped, idx);

            // 2. Trunc(ring: i64 -> i32) + Store(i32) (elides redundant `mov w, w`)
            let trunc = b.cast(Opcode::Trunc, ring, TypeId::I32);
            b.store(out_i32, trunc, 4);

            // 3. SExt(Load(i32, base + idx*4), i64) -> `ldrsw x, [base, idx, lsl #2]`
            let sh2 = b.const_int(TypeId::I64, 2);
            let off4 = b.binop(Opcode::Shl, wz_ir::InstFlags::NONE, ring, sh2);
            let elem_ptr = b.ptr_offset(base_i32, off4);
            let w = b.load(elem_ptr, TypeId::I32, 4);
            let sx = b.cast(Opcode::SExt, w, TypeId::I64);

            // 4. Mul(sx, 24) + PtrOffset(vec_base, mul24) -> `add x, vec_base, x3, lsl #3`
            let c24 = b.const_int(TypeId::I64, 24);
            let off24 = b.mul(sx, c24);
            let vp = b.ptr_offset(vec_base, off24);
            let v = b.load(vp, TypeId::I64, 8);
            b.ret(&[v]);
        }

        let func_syms = [crate::enc::SymRef(0)];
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
        let l = lower_function_with_opt(&mi, &m.functions[0], OptLevel::Aggressive).unwrap();

        let has_subs_reg = l.vcode.insts.iter().any(|vi| {
            matches!(
                vi.kind,
                MKind::Real(A64Inst::AddSubShifted {
                    op: AddSubOp::Subs,
                    size: Size::X,
                    rd,
                    ..
                }) if !rd.is_zr()
            )
        });
        let has_cmp_reg = l.vcode.insts.iter().any(|vi| {
            matches!(
                vi.kind,
                MKind::Real(A64Inst::AddSubShifted {
                    op: AddSubOp::Subs,
                    size: Size::X,
                    rd,
                    ..
                }) if rd.is_zr()
            )
        });
        let has_ldrsw = l.vcode.insts.iter().any(|vi| {
            matches!(
                vi.kind,
                MKind::Real(A64Inst::LoadStore {
                    op: LdStOp::Ldrsw,
                    ..
                })
            )
        });
        let has_add_lsl3 = l.vcode.insts.iter().any(|vi| {
            matches!(
                vi.kind,
                MKind::Real(A64Inst::AddSubShifted {
                    op: AddSubOp::Add,
                    size: Size::X,
                    shift: Shift::Lsl,
                    amount: 3,
                    ..
                })
            )
        });
        assert!(has_subs_reg, "expected Sub+ICmp to fuse into flag-setting Subs");
        assert!(!has_cmp_reg, "expected redundant cmp to be elided after Subs fusion");
        assert!(has_ldrsw, "expected SExt(Load(i32)) to fuse into ldrsw");
        assert!(has_add_lsl3, "expected Mul(x, 24)+PtrOffset to fuse into add ..., lsl #3");

        // Full compilation + regalloc verification must succeed cleanly.
        compile_module(&m, &ctx).expect("module must compile and verify regalloc");
    }

    #[test]
    fn wave1_overflow_cas_live_flags_pow2_mul_and_zero_ext_trunc() {
        use wz_ir::AtomicOrder;
        use crate::enc::{Cond, CondSelOp, LogicImmOp, LogicOp};
        use crate::isel::tests::compile_and_lower_with_opt;

        // 1. AddOverflow -> ExtractResult(1) -> Branch uses live flags (`adds` + `BrFlags(Hs)`).
        //    MulOverflow(x, 8) unsigned -> ExtractResult(1) -> Branch uses `lsl` + `tst` + `BrFlags(Ne)`
        //    with zero `mul`/`umulh`.
        //    AtomicCmpXchg -> ExtractResult(1) -> Not -> Branch uses `cas` + `cmp` + `BrFlags(Ne)`
        //    with zero `mvn`.
        let mut m = Module::new(arm64_target());
        let sig = Signature::new(
            vec![TypeId::I64, TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        let fid = m.define_function("wave1_flags", sig, None);
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb0 = f.create_block();
            let bb1 = f.create_block();
            let bb2 = f.create_block();
            let bb_ok = f.create_block();
            let bb_fail = f.create_block();
            let (x, y, ptr) = (f.params[0], f.params[1], f.params[2]);
            let mut b = FunctionBuilder::new(f);

            b.switch_to_block(bb0);
            let add_ov = b.int_overflow(Opcode::AddOverflow, false, x, y);
            let sum = b.extract_result(add_ov, 0);
            let ov1 = b.extract_result(add_ov, 1);
            b.branch(ov1, bb_fail, bb1);

            b.switch_to_block(bb1);
            let c8 = b.const_int(TypeId::I64, 8);
            let mul_ov = b.int_overflow(Opcode::MulOverflow, false, sum, c8);
            let prod = b.extract_result(mul_ov, 0);
            let ov2 = b.extract_result(mul_ov, 1);
            b.branch(ov2, bb_fail, bb2);

            b.switch_to_block(bb2);
            let cas = b.atomic_cmpxchg(ptr, x, prod, 8, AtomicOrder::AcqRel, AtomicOrder::Acquire, false);
            let ok = b.extract_result(cas, 1);
            let not_ok = b.unop(Opcode::Not, wz_ir::InstFlags::NONE, ok);
            b.branch(not_ok, bb_fail, bb_ok);

            b.switch_to_block(bb_ok);
            b.ret(&[prod]);

            b.switch_to_block(bb_fail);
            let z = b.const_int(TypeId::I64, 0);
            b.ret(&[z]);
        }

        let (l, _, _) = compile_and_lower_with_opt(&m, OptLevel::Aggressive);
        let mut br_flags = Vec::new();
        let mut saw_br_bit = false;
        let mut saw_mul = false;
        let mut saw_mvn = false;
        let mut saw_cset = false;
        for vi in &l.vcode.insts {
            match vi.kind {
                MKind::BrFlags { cond, .. } => br_flags.push(cond),
                MKind::BrBit { .. } => saw_br_bit = true,
                MKind::Real(A64Inst::DataProc3 { .. }) => saw_mul = true,
                MKind::Real(A64Inst::LogicalShifted {
                    op: LogicOp::Orn, ..
                }) => saw_mvn = true,
                MKind::Real(A64Inst::CondSelect {
                    op: CondSelOp::Csinc,
                    rn,
                    rm,
                    ..
                }) if rn.is_zr() && rm.is_zr() => saw_cset = true,
                _ => {}
            }
        }
        assert_eq!(br_flags, vec![Cond::Hs, Cond::Ne, Cond::Ne]);
        assert!(!saw_br_bit, "live flags should replace BrBit/tbnz on overflow/CAS");
        assert!(!saw_mul, "power-of-2 unsigned MulOverflow must use lsl+tst, not mul/umulh");
        assert!(!saw_mvn, "Not(i1) on live flags must invert cond directly, not emit mvn");
        assert!(!saw_cset, "dead cset feeding only BrFlags must be eliminated");

        // 2. Phi(ConstInt(0), ICmp) -> Trunc(i8 -> i1) must skip redundant `and w, #1`.
        let mut m2 = Module::new(arm64_target());
        let sig2 = Signature::new(
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I1],
            CallingConv::Aapcs64,
        );
        let fid2 = m2.define_function("wave1_zext_phi", sig2, None);
        {
            let f = m2.defined_func_mut(fid2).unwrap();
            let b0 = f.create_block();
            let b1 = f.create_block();
            let b2 = f.create_block();
            let bm = f.create_block();
            let (x, y) = (f.params[0], f.params[1]);
            let mut b = FunctionBuilder::new(f);
            b.switch_to_block(b0);
            let z64 = b.const_int(TypeId::I64, 0);
            let nz = b.icmp(ICmpPred::Ne, x, z64);
            b.branch(nz, b1, b2);

            b.switch_to_block(b1);
            let cmp = b.icmp(ICmpPred::Uge, y, z64);
            let cmp8 = b.cast(Opcode::ZExt, cmp, TypeId::I8);
            b.jump(bm);

            b.switch_to_block(b2);
            let zero8 = b.const_int(TypeId::I8, 0);
            b.jump(bm);

            b.switch_to_block(bm);
            let (_, phi) = b.phi(TypeId::I8, &[(b1, cmp8), (b2, zero8)]);
            let tr = b.cast(Opcode::Trunc, phi, TypeId::I1);
            b.ret(&[tr]);
        }
        let (l2, _, _) = compile_and_lower_with_opt(&m2, OptLevel::Aggressive);
        let saw_and1 = l2.vcode.insts.iter().any(|vi| {
            matches!(
                vi.kind,
                MKind::Real(A64Inst::LogicalImm {
                    op: LogicImmOp::And,
                    ..
                })
            )
        });
        assert!(!saw_and1, "Trunc(Phi(0, ZExt(ICmp)), i1) must skip redundant `and w, #1`");
    }
}
