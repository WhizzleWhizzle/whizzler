//! Branchless bit-flag `Select` lowerings on AArch64.
//!
//! When a scalar `ICmp`/`FCmp` condition `c` is already materialized in a GPR
//! (guaranteed strictly `0` or `1` in all 64 bits via `cset`), lowers:
//! - `Select(c, 1 << k, 0)` -> `lsl d, c, #k` (1 instruction, preserves NZCV)
//! - `Select(c, Add(x, 1 << k), x)` -> `add d, x, c, lsl #k` (1 instruction, fuses `Add`)
//! - `Select(c, Or(x, 1 << k), x)` -> `orr d, x, c, lsl #k` (1 instruction, fuses `Or`)
//!
//! This turns multi-use compare bit-flag patterns (such as DP traceback masks)
//! from `mov #k; tst; csel; add #m; and #0xff; tst; csel` into two single-cycle
//! flag-preserving instructions.

use rustc_hash::FxHashMap;
use wz_ir::{BlockId, ICmpPred, InstId, Opcode, ValueId};
use wz_regalloc::Operand;

use super::{Lower, int, int_bits, mask64};
use crate::CodegenError;
use crate::enc::{A64Inst, AddSubOp, Cond, CondSelOp, Gpr, LogicOp, Shift, Size};
use crate::vcode::{MKind, VCode};

#[derive(Copy, Clone, Debug)]
pub(super) enum SelectBitflag {
    /// `Select(c, 1 << shift, 0)` -> `lsl rd, rc, #shift` (`shift >= 1`).
    ShiftBit { size: Size, shift: u8 },
    /// `Select(c, k + 1, k)` -> `add rd, rc, #k` (`1 <= k <= 4095`, `k + 1 <= full_mask`).
    AddConst { size: Size, imm12: u16 },
    /// `Select(c, Add/Or(base, 1 << shift), base)` -> `add/orr rd, rbase, rc, lsl #shift`.
    AddOrBit {
        size: Size,
        is_add: bool,
        base: ValueId,
        shift: u8,
        fused_arm: Option<ValueId>,
    },
}

impl Lower<'_> {
    /// Returns `true` iff `c` is a non-fused scalar `ICmp`/`FCmp` materialized
    /// in a GPR as strictly `0` or `1` in all 64 bits.
    fn is_materialized_bool_01(&self, c: ValueId) -> bool {
        if self.is_fused(c) || self.ir_const_int(c).is_some() || self.ty(c).is_vec() {
            return false;
        }
        let Some(def) = self.def_inst(c) else {
            return false;
        };
        matches!(def.op, Opcode::ICmp | Opcode::FCmp)
    }

    /// Matches bit-flag `Select` idioms for materialized `0/1` conditions.
    pub(super) fn match_select_bitflag(
        &self,
        bb: Option<BlockId>,
        c: ValueId,
        t: ValueId,
        f: ValueId,
        res: ValueId,
    ) -> Option<SelectBitflag> {
        if !self.is_materialized_bool_01(c) {
            return None;
        }
        let ty = self.ty(t);
        if ty.is_vec() {
            return None;
        }
        let bits = int_bits(ty)?;
        if bits > 64 {
            return None;
        }
        let size = int::sz(bits);
        let full_mask = mask64(bits);

        // Pattern 1: `Select(c, 1 << k, 0)` with `1 <= k < bits`.
        let tc = self.ir_const_int(t).map(|v| (v as u64) & full_mask);
        let fc = self.ir_const_int(f).map(|v| (v as u64) & full_mask);
        if let (Some(tv), Some(0)) = (tc, fc)
            && tv.is_power_of_two()
            && tv > 1
        {
            let shift = tv.trailing_zeros() as u8;
            if shift < bits {
                return Some(SelectBitflag::ShiftBit { size, shift });
            }
        }
        // Pattern 1b: `Select(c, k + 1, k)` -> `add rd, rc, #k` (`1 <= k <= 4095`, fits in type).
        if let (Some(tv), Some(fv)) = (tc, fc)
            && (1..=4095).contains(&fv)
            && tv == fv + 1
            && tv <= full_mask
        {
            return Some(SelectBitflag::AddConst {
                size,
                imm12: fv as u16,
            });
        }

        // Pattern 2: `Select(c, Add/Or(x, 1 << k), x)` with `0 <= k < bits`.
        if self.is_fused(f) {
            return None;
        }
        let tdef = self.def_inst(t)?;
        let is_add = match tdef.op {
            Opcode::Add => true,
            Opcode::Or => false,
            _ => return None,
        };
        if is_add && bits != 32 && bits != 64 && !self.is_low_bits_only(res) {
            return None;
        }
        let tops = self.f.inst_raw_operands(tdef);
        if tops.len() != 2 {
            return None;
        }
        let (a, b) = (ValueId::new(tops[0]), ValueId::new(tops[1]));
        let kv = if a == f {
            self.ir_const_int(b)? as u64 & full_mask
        } else if b == f {
            self.ir_const_int(a)? as u64 & full_mask
        } else {
            return None;
        };
        if !kv.is_power_of_two() {
            return None;
        }
        let shift = kv.trailing_zeros() as u8;
        if shift >= bits {
            return None;
        }
        let fused_arm = bb.and_then(|cur_bb| {
            if self.uses.get(t.index()).copied().unwrap_or(0) == 1 && self.in_block(t, cur_bb) {
                Some(t)
            } else {
                None
            }
        });
        Some(SelectBitflag::AddOrBit {
            size,
            is_add,
            base: f,
            shift,
            fused_arm,
        })
    }

    /// Match memcmp_inline::emit_word_cmp_result. Both comparisons must already
    /// be fused into their sole same-block selects, and the sign must be private.
    fn match_word_cmp(
        &self,
        bb: BlockId,
        eq: ValueId,
        zero: ValueId,
        sign: ValueId,
    ) -> Option<(Size, Size, ValueId, ValueId)> {
        if !self.is_fused(eq) || self.ir_const_int(zero)? != 0 || !self.is_single_use_in_block(sign, bb) {
            return None;
        }
        let bits = self.ty(sign).int_bits()?;
        let select = self.def_inst(sign)?;
        if !matches!(bits, 32 | 64) || select.op != Opcode::Select {
            return None;
        }
        let &[lt, neg, pos] = self.f.inst_raw_operands(select) else {
            return None;
        };
        let lt = ValueId::new(lt);
        if !self.is_fused(lt)
            || self.ir_const_int(ValueId::new(neg))? != u128::from(mask64(bits))
            || self.ir_const_int(ValueId::new(pos))? != 1
        {
            return None;
        }
        let eq = self.def_inst(eq)?;
        let lt = self.def_inst(lt)?;
        if eq.op != Opcode::ICmp || eq.aux != ICmpPred::Eq as u16
            || lt.op != Opcode::ICmp || lt.aux != ICmpPred::Ult as u16
            || self.f.inst_raw_operands(eq) != self.f.inst_raw_operands(lt)
        {
            return None;
        }
        let &[a, b] = self.f.inst_raw_operands(lt) else {
            return None;
        };
        let (a, b) = (ValueId::new(a), ValueId::new(b));
        let width = self.ty(a).int_bits()?;
        if !matches!(width, 32 | 64) || self.ty(a) != self.ty(b) || self.is_fused(a) || self.is_fused(b) {
            return None;
        }
        Some((int::sz(width), int::sz(bits), a, b))
    }

    /// Fuse private sign selects and single-use bit-flag arms after low-bit analysis.
    pub(super) fn fuse_select_bitflags(&mut self) {
        let f = self.f;
        for b in 0..f.blocks.len() {
            if self.cfg.ir_to_m[b].is_none() {
                continue;
            }
            let bb = BlockId::from_usize(b);
            for iid in f.block_insts(bb) {
                let inst = &f.insts[iid.index()];
                if inst.op != Opcode::Select {
                    continue;
                }
                let res = inst.result;
                if !res.is_valid() || self.fused[res.index()] || self.uses[res.index()] == 0 {
                    continue;
                }
                let ops = f.inst_raw_operands(inst);
                if ops.len() < 3 {
                    continue;
                }
                let (c, t, fv) = (ValueId::new(ops[0]), ValueId::new(ops[1]), ValueId::new(ops[2]));
                if self.match_word_cmp(bb, c, t, fv).is_some() {
                    self.fused[fv.index()] = true;
                } else if let Some(SelectBitflag::AddOrBit {
                    fused_arm: Some(arm),
                    ..
                }) = self.match_select_bitflag(Some(bb), c, t, fv, res) {
                    self.fused[arm.index()] = true;
                }
            }
        }
    }

    /// Lower a fused three-way comparison or a materialized bit-flag select.
    pub(super) fn try_lower_select_bitflag(
        &mut self,
        c: ValueId,
        t: ValueId,
        f: ValueId,
        res: ValueId,
    ) -> Result<bool, CodegenError> {
        if self.is_fused(f)
            && let Some((word, size, a, b)) = self.match_word_cmp(self.cur_ir(), c, t, f)
        {
            // Use a real CMP: an equality-only flag producer need not set C correctly.
            let (a, b) = (self.reg(a)?, self.reg(b)?);
            self.real(|o| A64Inst::cmp(word, o.ug(a), o.ug(b)));
            let gt = self.cset(Cond::Hi);
            let d = self.rr(|d, x| A64Inst::csel(CondSelOp::Csinv, size, d, x, Gpr::ZR, Cond::Hs), gt);
            self.set1(res, d);
            return Ok(true);
        }
        let Some(plan) = self.match_select_bitflag(None, c, t, f, res) else {
            return Ok(false);
        };
        let rc = self.reg(c)?;
        match plan {
            SelectBitflag::ShiftBit { size, shift } => {
                let d = self.new_g();
                self.real(|o| A64Inst::lsl_imm(size, o.dg(d), o.ug(rc), shift));
                self.set1(res, d);
            }
            SelectBitflag::AddConst { size, imm12 } => {
                let d = self.new_g();
                self.real(|o| A64Inst::add_imm(AddSubOp::Add, size, o.dg(d), o.ug(rc), imm12));
                self.set1(res, d);
            }
            SelectBitflag::AddOrBit {
                size,
                is_add,
                base,
                shift,
                ..
            } => {
                let rx = self.reg(base)?;
                let d = self.new_g();
                if is_add {
                    self.real(|o| A64Inst::AddSubShifted {
                        op: AddSubOp::Add,
                        size,
                        rd: o.dg(d),
                        rn: o.ug(rx),
                        rm: o.ug(rc),
                        shift: Shift::Lsl,
                        amount: shift,
                    });
                } else {
                    self.real(|o| A64Inst::LogicalShifted {
                        op: LogicOp::Orr,
                        size,
                        rd: o.dg(d),
                        rn: o.ug(rx),
                        rm: o.ug(rc),
                        shift: Shift::Lsl,
                        amount: shift,
                    });
                }
                self.set1(res, d);
            }
        }
        Ok(true)
    }

    /// Clusters same-block pure `Select` instructions immediately after their defining
    /// scalar `ICmp` when all of their operands are already defined by that point.
    ///
    /// Keeping every `Select` consuming an `ICmp` adjacent to it lets all of them reuse
    /// live NZCV flags, makes `cset` dead when no non-flag user remains, and removes
    /// `cset -> tst -> csel` latency chains from loop-carried critical paths (e.g. DP max).
    pub(super) fn order_block_insts_for_selects(&self, bb: BlockId) -> Option<Vec<InstId>> {
        if self.is_o0 {
            return None;
        }
        let f = self.f;
        let mut sel_count = 0usize;
        let mut has_icmp = false;
        for iid in f.block_insts(bb) {
            let inst = &f.insts[iid.index()];
            match inst.op {
                Opcode::ICmp if inst.result.is_valid() && !self.is_fused(inst.result) => {
                    has_icmp = true;
                }
                Opcode::Select
                    if inst.result.is_valid()
                        && !self.is_fused(inst.result)
                        && !self.ty(inst.result).is_vec() =>
                {
                    sel_count += 1;
                }
                _ => {}
            }
        }
        if !has_icmp || sel_count < 2 {
            return None;
        }

        let mut orig: Vec<InstId> = Vec::new();
        let mut orig_idx: FxHashMap<ValueId, usize> = FxHashMap::default();
        let mut call_epoch: Vec<u32> = Vec::new();
        let mut cur_epoch = 0u32;
        for iid in f.block_insts(bb) {
            let inst = &f.insts[iid.index()];
            if inst.op == Opcode::Phi {
                continue;
            }
            if matches!(
                inst.op,
                Opcode::Call | Opcode::Invoke | Opcode::TailCall | Opcode::InlineAsm
            ) {
                cur_epoch += 1;
            }
            let idx = orig.len();
            if inst.result.is_valid() {
                orig_idx.insert(inst.result, idx);
            }
            call_epoch.push(cur_epoch);
            orig.push(iid);
        }
        if orig.len() < 3 {
            return None;
        }

        let mut eff_group = orig_idx.clone();
        let mut attached: Vec<Vec<InstId>> = vec![Vec::new(); orig.len()];
        let mut moved = vec![false; orig.len()];
        let mut any_moved = false;

        // Leave the final terminator instruction in place.
        let body_len = orig.len() - 1;
        for i in 0..body_len {
            let iid = orig[i];
            let inst = &f.insts[iid.index()];
            if inst.op != Opcode::Select
                || !inst.result.is_valid()
                || self.is_fused(inst.result)
                || self.ty(inst.result).is_vec()
            {
                continue;
            }
            let ops = f.inst_raw_operands(inst);
            if ops.len() < 3 {
                continue;
            }
            let (c, t, fv) = (ValueId::new(ops[0]), ValueId::new(ops[1]), ValueId::new(ops[2]));
            if self.is_fused(c) || self.is_fused(t) || self.is_fused(fv) {
                continue;
            }
            let Some(&c_idx) = orig_idx.get(&c) else {
                continue;
            };
            if c_idx >= i
                || call_epoch[i] != call_epoch[c_idx]
                || f.insts[orig[c_idx].index()].op != Opcode::ICmp
            {
                continue;
            }
            let op_ready = |v: ValueId| -> bool {
                match eff_group.get(&v) {
                    None => true,
                    Some(&g) => g <= c_idx,
                }
            };
            if !op_ready(t) || !op_ready(fv) {
                continue;
            }
            moved[i] = true;
            attached[c_idx].push(iid);
            eff_group.insert(inst.result, c_idx);
            if i != c_idx + 1 {
                any_moved = true;
            }
        }
        if !any_moved {
            return None;
        }

        let mut out = Vec::with_capacity(orig.len());
        for i in 0..orig.len() {
            if !moved[i] {
                out.push(orig[i]);
            }
            if !attached[i].is_empty() {
                out.extend_from_slice(&attached[i]);
            }
        }
        debug_assert_eq!(out.len(), orig.len());
        Some(out)
    }
}

/// Reorders `cmp; cset d_cset, cc; csel d_sel, rn, rm, cc2` into
/// `cmp; csel d_sel, rn, rm, cc2; cset d_cset, cc` when `d_cset` is neither read
/// nor written by the `csel`. Keeping `csel` immediately adjacent to `cmp` restores
/// `cmp + csel` macro-fusion on Apple Silicon while preserving exact NZCV semantics.
pub(super) fn reorder_cset_after_csel(vc: &mut VCode) {
    let is_flag_setter = |k: &MKind| -> bool {
        matches!(
            k,
            MKind::Real(
                A64Inst::AddSubImm {
                    op: AddSubOp::Adds | AddSubOp::Subs,
                    ..
                } | A64Inst::AddSubShifted {
                    op: AddSubOp::Adds | AddSubOp::Subs,
                    ..
                }
            )
        )
    };
    let is_cset = |k: &MKind| -> bool {
        matches!(
            k,
            MKind::Real(A64Inst::CondSelect {
                op: CondSelOp::Csinc | CondSelOp::Csinv,
                rn: Gpr::ZR,
                rm: Gpr::ZR,
                ..
            })
        )
    };
    for bi in 0..vc.blocks.len() {
        let start = vc.blocks[bi].start as usize;
        let end = vc.blocks[bi].end as usize;
        if end.saturating_sub(start) < 3 {
            continue;
        }
        let mut i = start;
        while i + 2 < end {
            if is_flag_setter(&vc.insts[i].kind)
                && is_cset(&vc.insts[i + 1].kind)
                && matches!(vc.insts[i + 2].kind, MKind::Real(A64Inst::CondSelect { .. }))
                && !is_cset(&vc.insts[i + 2].kind)
            {
                let cset_ops = vc.inst_ops(i + 1);
                let csel_ops = vc.inst_ops(i + 2);
                if cset_ops.len() == 1
                    && let Operand::Def(d, _) = cset_ops[0]
                {
                    let aliased = csel_ops.iter().any(|op| match *op {
                        Operand::Use(v, _) | Operand::Def(v, _) => v == d,
                        _ => false,
                    });
                    if !aliased {
                        vc.insts.swap(i + 1, i + 2);
                        i += 2;
                        continue;
                    }
                }
            }
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, ICmpPred, InstFlags, ModuleBuilder, Opcode, TypeId};
    use wz_target::TargetSpec;

    use crate::enc::{A64Inst, AddSubOp, Cond, CondSelOp, Gpr, LogicOp, Shift, Size};
    use crate::isel::{ModuleInfo, lower_function};
    use crate::vcode::MKind;
    use crate::{ModuleCtx, SymRef};

    fn lower_first(m: &wz_ir::Module) -> crate::isel::Lowered {
        let func_syms: Vec<SymRef> = (0..m.func_index.len() as u32).map(SymRef).collect();
        let data_syms: Vec<SymRef> =
            ((m.func_index.len() as u32)..((m.func_index.len() + m.data_objects.len()) as u32))
                .map(SymRef)
                .collect();
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &data_syms,
            extern_data: &[],
            first_free_sym: (m.func_index.len() + m.data_objects.len()) as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(m, &ctx);
        lower_function(&mi, &m.functions[0]).unwrap()
    }

    fn word_cmp(input: TypeId, result: TypeId, shared: bool) -> crate::isel::Lowered {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = mb.declare_function("word_cmp", vec![input, input], vec![result], CallingConv::Aapcs64);
        {
            let mut b = mb.build_function(fid);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let (x, y) = (b.param(0), b.param(1));
            let neg = b.const_int(result, u128::from(super::mask64(result.int_bits().unwrap())));
            let pos = b.const_int(result, 1);
            let lt = b.icmp(ICmpPred::Ult, x, y);
            let sign = b.select(lt, neg, pos);
            let zero = b.const_int(result, 0);
            let eq = b.icmp(ICmpPred::Eq, x, y);
            let cmp = b.select(eq, zero, sign);
            let out = if shared { b.add(cmp, sign) } else { cmp };
            b.ret(&[out]);
            b.finish();
        }
        lower_first(&mb.finish())
    }

    #[test]
    fn word_cmp_shares_flags_across_mixed_widths() {
        for (input, result, word, size) in [
            (TypeId::I32, TypeId::I32, Size::W, Size::W),
            (TypeId::I64, TypeId::I32, Size::X, Size::W),
            (TypeId::I32, TypeId::I64, Size::W, Size::X),
        ] {
            let lowered = word_cmp(input, result, false);
            let mut compares = Vec::new();
            let mut selects = Vec::new();
            for inst in &lowered.vcode.insts {
                match inst.kind {
                    MKind::Real(A64Inst::AddSubShifted { op: AddSubOp::Subs, size, .. }) => compares.push(size),
                    MKind::Real(A64Inst::CondSelect { op, size, rm, cond, .. }) => selects.push((op, size, rm, cond)),
                    _ => {}
                }
            }
            assert_eq!(compares, [word]);
            assert_eq!(selects, [
                (CondSelOp::Csinc, Size::W, Gpr::ZR, Cond::Ls),
                (CondSelOp::Csinv, size, Gpr::ZR, Cond::Hs),
            ]);
        }
    }

    #[test]
    fn word_cmp_keeps_shared_or_subword_sign() {
        for (result, shared) in [(TypeId::I32, true), (TypeId::I8, false), (TypeId::I16, false)] {
            let lowered = word_cmp(TypeId::I32, result, shared);
            assert!(lowered.vcode.insts.iter().any(|inst| matches!(
                inst.kind,
                MKind::Real(A64Inst::CondSelect { op: CondSelOp::Csel, .. })
            )));
        }
    }

    #[test]
    fn multi_use_icmp_select_bitflags_lower_to_lsl_and_shifted_add() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "tb_mask",
            vec![TypeId::I32, TypeId::I32, TypeId::I32, TypeId::PTR],
            vec![TypeId::I32],
            CallingConv::Aapcs64,
        );
        {
            let mut b = mb.build_function(fid);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let (del, diag, ins, out_ptr) = (b.param(0), b.param(1), b.param(2), b.param(3));

            let c1 = b.icmp(ICmpPred::Sgt, del, diag);
            let best1 = b.select(c1, del, diag);
            let c2 = b.icmp(ICmpPred::Sgt, ins, best1);
            let best2 = b.select(c2, ins, best1);

            let k4 = b.const_int(TypeId::I8, 4);
            let k0 = b.const_int(TypeId::I8, 0);
            let k1 = b.const_int(TypeId::I8, 1);
            let k2 = b.const_int(TypeId::I8, 2);
            let k8 = b.const_int(TypeId::I8, 8);
            let f1 = b.select(c1, k4, k0);
            let f1_plus_8 = b.binop(Opcode::Add, InstFlags::NUW.union(InstFlags::NSW), f1, k8);
            let f2 = b.select(c2, f1_plus_8, f1);
            let how = b.select(c2, k2, k1);
            let packed = b.binop(Opcode::Or, InstFlags::NONE, f2, how);
            b.store(out_ptr, packed, 1);
            b.ret(&[best2]);
            b.finish();
        }
        let m = mb.finish();
        let lowered = lower_first(&m);

        let mut saw_lsl2 = false;
        let mut saw_add_lsl3 = false;
        let mut saw_add_imm1 = false;
        let mut saw_tst = false;
        for inst in &lowered.vcode.insts {
            match inst.kind {
                MKind::Real(A64Inst::Bitfield { immr, imms, .. }) if immr == 30 && imms == 29 => {
                    saw_lsl2 = true;
                }
                MKind::Real(A64Inst::AddSubShifted {
                    op: AddSubOp::Add,
                    shift: Shift::Lsl,
                    amount: 3,
                    ..
                }) => saw_add_lsl3 = true,
                MKind::Real(A64Inst::AddSubImm {
                    op: AddSubOp::Add,
                    imm12: 1,
                    ..
                }) => saw_add_imm1 = true,
                MKind::Real(A64Inst::LogicalImm {
                    op: crate::enc::LogicImmOp::Ands,
                    ..
                }) => saw_tst = true,
                _ => {}
            }
        }
        assert!(saw_lsl2, "expected lsl w, w, #2 for Select(c1, 4, 0)");
        assert!(
            saw_add_lsl3,
            "expected add w, w, w, lsl #3 for Select(c2, f1+8, f1) feeding Or -> Store"
        );
        assert!(saw_add_imm1, "expected add w, w, #1 for Select(c2, 2, 1)");
        assert!(!saw_tst, "expected zero tst instructions on multi-use icmp");
    }

    #[test]
    fn select_or_bitflag_lowers_to_shifted_orr_even_without_low_bits_only() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "or_flag",
            vec![TypeId::I32, TypeId::I32, TypeId::I8],
            vec![TypeId::I8],
            CallingConv::Aapcs64,
        );
        {
            let mut b = mb.build_function(fid);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let (x, y, base) = (b.param(0), b.param(1), b.param(2));
            let c = b.icmp(ICmpPred::Slt, x, y);
            let keep_multi = b.select(c, x, y);
            let k16 = b.const_int(TypeId::I8, 16);
            let with_bit = b.binop(Opcode::Or, InstFlags::NONE, base, k16);
            let res = b.select(c, with_bit, base);
            let wide = b.cast(Opcode::ZExt, res, TypeId::I32);
            let sum = b.binop(Opcode::Add, InstFlags::NONE, wide, keep_multi);
            let ret = b.cast(Opcode::Trunc, sum, TypeId::I8);
            b.ret(&[ret]);
            b.finish();
        }
        let m = mb.finish();
        let lowered = lower_first(&m);

        let saw_orr_lsl4 = lowered.vcode.insts.iter().any(|inst| {
            matches!(
                inst.kind,
                MKind::Real(A64Inst::LogicalShifted {
                    op: LogicOp::Orr,
                    shift: Shift::Lsl,
                    amount: 4,
                    ..
                })
            )
        });
        assert!(
            saw_orr_lsl4,
            "expected orr w, w, w, lsl #4 for Select(c, base|16, base)"
        );
    }

    #[test]
    fn clusters_late_select_to_icmp_and_reorders_cset_after_csel() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "cluster_dp",
            vec![TypeId::I32, TypeId::I32, TypeId::I32, TypeId::PTR],
            vec![TypeId::I32],
            CallingConv::Aapcs64,
        );
        {
            let mut b = mb.build_function(fid);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let (del, h0, ins, out_ptr) = (b.param(0), b.param(1), b.param(2), b.param(3));
            let k0_32 = b.const_int(TypeId::I32, 0);
            let k0_8 = b.const_int(TypeId::I8, 0);
            let k1_8 = b.const_int(TypeId::I8, 1);
            let k2_8 = b.const_int(TypeId::I8, 2);
            let k3_8 = b.const_int(TypeId::I8, 3);

            // Emit all compares + score selects first, then traceback selects + final clamp late
            // (exact Gotoh DP schedule before clustering).
            let c1 = b.icmp(ICmpPred::Sgt, del, h0);
            let h1 = b.select(c1, del, h0);
            let c2 = b.icmp(ICmpPred::Sgt, ins, h1);
            let h2 = b.select(c2, ins, h1);
            let c3 = b.icmp(ICmpPred::Sle, h2, k0_32);

            let how0 = b.select(c1, k2_8, k1_8);
            let how1 = b.select(c2, k3_8, how0);
            let how2 = b.select(c3, k0_8, how1);
            b.store(out_ptr, how2, 1);
            let h_final = b.select(c3, k0_32, h2);
            b.ret(&[h_final]);
            b.finish();
        }
        let m = mb.finish();
        let lowered = lower_first(&m);

        // Zero `tst` instructions should remain: c2 and c3 share live NZCV flags across all
        // their selects, and c1's `cset` must sit AFTER `csel h1` (not between `cmp` and `csel`).
        let tst_count = lowered
            .vcode
            .insts
            .iter()
            .filter(|vi| {
                matches!(
                    vi.kind,
                    MKind::Real(A64Inst::LogicalImm {
                        op: crate::enc::LogicImmOp::Ands,
                        ..
                    })
                )
            })
            .count();
        assert_eq!(tst_count, 0, "clustered selects must eliminate all tst reloads");

        // Verify no `cmp` is followed immediately by `cset` then `csel`.
        for w in lowered.vcode.insts.windows(3) {
            let is_cmp = matches!(
                w[0].kind,
                MKind::Real(
                    A64Inst::AddSubImm { op: AddSubOp::Subs, .. }
                        | A64Inst::AddSubShifted { op: AddSubOp::Subs, .. }
                )
            );
            let is_cset = matches!(
                w[1].kind,
                MKind::Real(A64Inst::CondSelect {
                    op: CondSelOp::Csinc,
                    rn: Gpr::ZR,
                    rm: Gpr::ZR,
                    ..
                })
            );
            let is_csel = matches!(
                w[2].kind,
                MKind::Real(A64Inst::CondSelect {
                    op: CondSelOp::Csel,
                    ..
                })
            );
            assert!(
                !(is_cmp && is_cset && is_csel),
                "cset must be reordered after csel to preserve cmp+csel fusion"
            );
        }
    }
}
