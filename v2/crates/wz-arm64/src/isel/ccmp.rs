//! Multi-condition ARM64 `ccmp` chain matching and lowering.
//!
//! Lowers left-associative chains of 2..=4 scalar `ICmp` comparisons combined via
//! `Opcode::And` / `Opcode::Or` (including mixed chains like `(a && b) || c` and
//! `(a || b) && c`) into a single `cmp; ccmp; ...` flag sequence with zero
//! intermediate `cset` or branch instructions.

use wz_ir::{BlockId, ICmpPred, Inst, Opcode, TypeId, ValueId};

use super::int::{pred_cond, sext_u, swap_pred, sz};
use super::{CodegenError, Lower, int_bits};
use crate::enc::{A64Inst, CcmpRhs, Cond, CondCmpOp, CondSelOp, Size};
use wz_regalloc::VReg;

const MAX_CCMP_CHAIN_LEN: usize = 4;

#[derive(Clone, Copy)]
pub(crate) struct CcmpCmpStep {
    /// For step 0, unused. For steps `1..`, `true` = `And` with prefix, `false` = `Or`.
    pub(crate) is_and: bool,
    pub(crate) cmp_val: ValueId,
    pub(crate) pred: ICmpPred,
    pub(crate) a: ValueId,
    pub(crate) b: ValueId,
}

/// Matched multi-condition `ccmp` chain of `2..=4` same-block single-use scalar `ICmp`s.
pub(crate) struct CcmpMatch {
    pub(crate) len: usize,
    pub(crate) steps: [CcmpCmpStep; MAX_CCMP_CHAIN_LEN],
    /// Intermediate `And`/`Or` values inside the chain (excluding the root) to mark fused.
    pub(crate) inner_len: usize,
    pub(crate) inner_vals: [ValueId; MAX_CCMP_CHAIN_LEN - 2],
}

impl CcmpMatch {
    /// Marks every consumed `ICmp` and intermediate `And`/`Or` in `fused`.
    pub(crate) fn mark_fused(&self, fused: &mut [bool]) {
        for s in &self.steps[..self.len] {
            fused[s.cmp_val.index()] = true;
        }
        for &iv in &self.inner_vals[..self.inner_len] {
            fused[iv.index()] = true;
        }
    }

    #[inline]
    pub(crate) fn first_cmp_val(&self) -> ValueId {
        self.steps[0].cmp_val
    }
}

impl Lower<'_> {
    fn match_single_ccmp_leaf(
        &self,
        bb: BlockId,
        val: ValueId,
    ) -> Option<(ICmpPred, ValueId, ValueId)> {
        if !self.is_single_use_in_block(val, bb) {
            return None;
        }
        let d = self.def_inst(val)?;
        if d.op != Opcode::ICmp || self.match_shrn_icmp_zero(bb, d).is_some() {
            return None;
        }
        let o = self.f.inst_raw_operands(d);
        if o.len() < 2 {
            return None;
        }
        let (a, b) = (ValueId::new(o[0]), ValueId::new(o[1]));
        if self.is_shrn_movemask_val(a) || self.is_shrn_movemask_val(b) {
            return None;
        }
        let bits = int_bits(self.ty(a))?;
        if bits > 64 {
            return None;
        }
        Some((ICmpPred::from_u16(d.aux)?, a, b))
    }

    /// Matches a left- or right-associated chain of `2..=4` single-use same-block scalar
    /// `ICmp`s combined via `And`/`Or` on `TypeId::I1`.
    pub(crate) fn match_ccmp_inst(&self, bb: BlockId, inst: &Inst) -> Option<CcmpMatch> {
        if !matches!(inst.op, Opcode::And | Opcode::Or) {
            return None;
        }
        if !inst.result.is_valid() || self.ty(inst.result) != TypeId::I1 {
            return None;
        }
        let ops = self.f.inst_raw_operands(inst);
        if ops.len() != 2 {
            return None;
        }

        let dummy = CcmpCmpStep {
            is_and: false,
            cmp_val: ValueId::INVALID,
            pred: ICmpPred::Eq,
            a: ValueId::INVALID,
            b: ValueId::INVALID,
        };
        let mut rev_steps: [CcmpCmpStep; MAX_CCMP_CHAIN_LEN] = [dummy; MAX_CCMP_CHAIN_LEN];
        let mut rev_len = 0usize;
        let mut inner_vals: [ValueId; MAX_CCMP_CHAIN_LEN - 2] =
            [ValueId::INVALID; MAX_CCMP_CHAIN_LEN - 2];
        let mut inner_len = 0usize;

        let mut cur_op = inst.op;
        let mut cur_lhs = ValueId::new(ops[0]);
        let mut cur_rhs = ValueId::new(ops[1]);

        loop {
            if cur_lhs == cur_rhs || rev_len >= MAX_CCMP_CHAIN_LEN - 1 {
                return None;
            }
            let is_and = cur_op == Opcode::And;

            // Prefer peeling an `ICmp` off `cur_rhs` (and allow commutative swap when `cur_lhs`
            // is the `ICmp` leaf and `cur_rhs` is a nested `And`/`Or` chain).
            let (next_prefix, leaf_val, (pred, a, b)) =
                if let Some(leaf) = self.match_single_ccmp_leaf(bb, cur_rhs) {
                    (cur_lhs, cur_rhs, leaf)
                } else {
                    let leaf = self.match_single_ccmp_leaf(bb, cur_lhs)?;
                    (cur_rhs, cur_lhs, leaf)
                };

            rev_steps[rev_len] = CcmpCmpStep {
                is_and,
                cmp_val: leaf_val,
                pred,
                a,
                b,
            };
            rev_len += 1;

            // Base case: `next_prefix` is itself a single-use same-block `ICmp`.
            if let Some((p0, a0, b0)) = self.match_single_ccmp_leaf(bb, next_prefix) {
                let total = rev_len + 1;
                let mut steps = [dummy; MAX_CCMP_CHAIN_LEN];
                steps[0] = CcmpCmpStep {
                    is_and: false,
                    cmp_val: next_prefix,
                    pred: p0,
                    a: a0,
                    b: b0,
                };
                for i in 0..rev_len {
                    steps[1 + i] = rev_steps[rev_len - 1 - i];
                }
                // Guard against duplicate `cmp_val`s in the chain.
                for i in 0..total {
                    for j in (i + 1)..total {
                        if steps[i].cmp_val == steps[j].cmp_val {
                            return None;
                        }
                    }
                }
                return Some(CcmpMatch {
                    len: total,
                    steps,
                    inner_len,
                    inner_vals,
                });
            }

            // Recursive step: `next_prefix` is a single-use same-block `And`/`Or` on `I1`.
            if inner_len >= MAX_CCMP_CHAIN_LEN - 2
                || !self.is_single_use_in_block(next_prefix, bb)
            {
                return None;
            }
            let pd = self.def_inst(next_prefix)?;
            if !matches!(pd.op, Opcode::And | Opcode::Or) || self.ty(next_prefix) != TypeId::I1 {
                return None;
            }
            // Do not split a sub-expression that `match_or_bitmask_inst` handles better.
            if self.match_or_bitmask_inst(bb, pd).is_some() {
                return None;
            }
            let pops = self.f.inst_raw_operands(pd);
            if pops.len() != 2 {
                return None;
            }
            inner_vals[inner_len] = next_prefix;
            inner_len += 1;
            cur_op = pd.op;
            cur_lhs = ValueId::new(pops[0]);
            cur_rhs = ValueId::new(pops[1]);
        }
    }

    /// Emits `cmp_0; ccmp_1; ...; ccmp_{k-1}` and returns the final condition `Cond`.
    pub(crate) fn emit_ccmp_flags(&mut self, cc: CcmpMatch) -> Result<Cond, CodegenError> {
        // Prepare ALL `ccmp` operands BEFORE emitting `cmp_0` so no constant materialization
        // or sign/zero extension ever intervenes between `cmp` and the `ccmp` chain.
        let mut prepared = Vec::with_capacity(cc.len - 1);
        for step in &cc.steps[1..cc.len] {
            let bits = self.bits_of(step.a)?;
            let (p, a, b) = if self.const_int(step.a).is_some() && self.const_int(step.b).is_none()
            {
                (swap_pred(step.pred), step.b, step.a)
            } else {
                (step.pred, step.a, step.b)
            };
            let signed = matches!(
                p,
                ICmpPred::Slt | ICmpPred::Sle | ICmpPred::Sgt | ICmpPred::Sge
            );
            let widen_s = signed && bits < 32;
            let size = if widen_s { Size::X } else { sz(bits) };
            let ra0 = self.reg(a)?;
            let ra = if widen_s {
                self.sext_from(ra0, bits)
            } else {
                ra0
            };
            let imm5_opt = self.const_int(b).and_then(|c| {
                let v = if signed { sext_u(c, bits) } else { c as i128 };
                let v = if size == Size::W && !signed {
                    v & 0xffff_ffff
                } else {
                    v
                };
                if (0..=31).contains(&v) {
                    Some(v as u8)
                } else {
                    None
                }
            });
            let rb_opt = if imm5_opt.is_some() {
                None
            } else {
                let r0 = self.reg(b)?;
                Some(if widen_s { self.sext_from(r0, bits) } else { r0 })
            };
            prepared.push((step.is_and, pred_cond(p), size, ra, imm5_opt, rb_opt));
        }

        // Emit `cmp_0` immediately followed by the `ccmp` chain.
        let s0 = cc.steps[0];
        let mut cur_cond = self.icmp_flags(s0.pred, s0.a, s0.b)?;
        for (is_and, next_cond, size, ra, imm5_opt, rb_opt) in prepared {
            let (ccmp_cond, nzcv) = if is_and {
                (cur_cond, nzcv_for(next_cond, false))
            } else {
                (cur_cond.invert(), nzcv_for(next_cond, true))
            };
            self.real(|o| {
                let rn = o.ug(ra);
                let rhs = match (imm5_opt, rb_opt) {
                    (Some(imm5), _) => CcmpRhs::Imm(imm5),
                    (None, Some(rb)) => CcmpRhs::Reg(o.ug(rb)),
                    (None, None) => unreachable!(),
                };
                A64Inst::CondCompare {
                    op: CondCmpOp::Ccmp,
                    size,
                    rn,
                    rhs,
                    nzcv,
                    cond: ccmp_cond,
                }
            });
            cur_cond = next_cond;
        }
        Ok(cur_cond)
    }

    /// Matches `Add(acc, ZExt(cond))` (either order) where `cond` is a single-use same-block
    /// scalar `ICmp` or `CcmpMatch` (`And`/`Or` of 2..=4 scalar `ICmp`s), lowering directly
    /// to `cmp[; ccmp...]; cinc d, acc, cond` with zero intermediate `cset`.
    pub(crate) fn match_add_cond_cinc(&self, bb: BlockId, inst: &Inst) -> Option<AddCondCincMatch> {
        if inst.op != Opcode::Add || !inst.result.is_valid() {
            return None;
        }
        let bits = int_bits(self.ty(inst.result))?;
        if !(8..=64).contains(&bits) {
            return None;
        }
        let ops = self.f.inst_raw_operands(inst);
        if ops.len() != 2 {
            return None;
        }
        let (x, y) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        let try_arm = |acc: ValueId, carry: ValueId| -> Option<AddCondCincMatch> {
            if self.is_fused(acc) || !self.is_single_use_in_block(carry, bb) {
                return None;
            }
            let cdef = self.def_inst(carry)?;
            if cdef.op != Opcode::ZExt {
                return None;
            }
            let cond_v = ValueId::new(*self.f.inst_raw_operands(cdef).first()?);
            if self.ty(cond_v) != TypeId::I1 || !self.is_single_use_in_block(cond_v, bb) {
                return None;
            }
            let cond_def = self.def_inst(cond_v)?;
            if let Some(cc) = self.match_ccmp_inst(bb, cond_def) {
                return Some(AddCondCincMatch {
                    acc,
                    fused_zext: carry,
                    fused_cond: cond_v,
                    kind: AddCondCincKind::Ccmp(cc),
                });
            }
            if let Some((pred, a, b)) = self.match_single_ccmp_leaf(bb, cond_v) {
                return Some(AddCondCincMatch {
                    acc,
                    fused_zext: carry,
                    fused_cond: cond_v,
                    kind: AddCondCincKind::Icmp { pred, a, b },
                });
            }
            None
        };
        try_arm(x, y).or_else(|| try_arm(y, x))
    }

    pub(crate) fn mark_add_cond_cinc_fused(&mut self, bb: BlockId, m: &AddCondCincMatch) {
        self.fused[m.fused_zext.index()] = true;
        self.fused[m.fused_cond.index()] = true;
        match &m.kind {
            AddCondCincKind::Ccmp(cc) => {
                cc.mark_fused(&mut self.fused);
                if let Some(d1) = self.def_inst(cc.first_cmp_val()) {
                    self.fuse_icmp_operands(bb, d1, false);
                }
            }
            AddCondCincKind::Icmp { .. } => {
                if let Some(d1) = self.def_inst(m.fused_cond) {
                    self.fuse_icmp_operands(bb, d1, false);
                }
            }
        }
    }

    pub(crate) fn emit_add_cond_cinc(
        &mut self,
        m: AddCondCincMatch,
        bits: u8,
    ) -> Result<VReg, CodegenError> {
        // Materialize `acc` before flags so register setup cannot clobber NZCV.
        let racc = self.reg(m.acc)?;
        let cond = match m.kind {
            AddCondCincKind::Ccmp(cc) => self.emit_ccmp_flags(cc)?,
            AddCondCincKind::Icmp { pred, a, b } => self.icmp_flags(pred, a, b)?,
        };
        let d = self.new_g();
        let size = sz(bits);
        self.real(|o| A64Inst::csel(CondSelOp::Csinc, size, o.dg(d), o.ug(racc), o.ug(racc), cond.invert()));
        Ok(d)
    }
}

pub(crate) enum AddCondCincKind {
    Ccmp(CcmpMatch),
    Icmp { pred: ICmpPred, a: ValueId, b: ValueId },
}

pub(crate) struct AddCondCincMatch {
    pub(crate) acc: ValueId,
    pub(crate) fused_zext: ValueId,
    pub(crate) fused_cond: ValueId,
    pub(crate) kind: AddCondCincKind,
}

/// 4-bit NZCV immediate (`N=8, Z=4, C=2, V=1`) that forces `cond` to evaluate to `want_true`.
pub(super) fn nzcv_for(cond: Cond, want_true: bool) -> u8 {
    let c = if want_true { cond } else { cond.invert() };
    match c {
        Cond::Eq => 0b0100, // Z=1
        Cond::Ne => 0b0000, // Z=0
        Cond::Hs => 0b0010, // C=1
        Cond::Lo => 0b0000, // C=0
        Cond::Mi => 0b1000, // N=1
        Cond::Pl => 0b0000, // N=0
        Cond::Vs => 0b0001, // V=1
        Cond::Vc => 0b0000, // V=0
        Cond::Hi => 0b0010, // C=1, Z=0
        Cond::Ls => 0b0100, // C=0 || Z=1
        Cond::Ge => 0b0000, // N==V
        Cond::Lt => 0b1000, // N!=V
        Cond::Gt => 0b0000, // Z=0, N==V
        Cond::Le => 0b0100, // Z=1 || N!=V
        Cond::Al | Cond::Nv => 0b0000,
    }
}

#[cfg(test)]
mod tests {
    use crate::SymRef;
    use crate::enc::{A64Inst, CondSelOp, Gpr};
    use crate::isel::{ModuleCtx, ModuleInfo, lower_function};
    use crate::vcode::MKind;
    use wz_ir::{
        CallingConv, FunctionBuilder, FunctionMeta, ICmpPred, InstFlags, Module, Opcode, Signature,
        TypeId, verify_module,
    };
    use wz_target::TargetSpec;

    #[test]
    fn add_zext_ccmp_and_lowers_to_ccmp_and_csinc_without_cset() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::I64, TypeId::I32, TypeId::I32],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        let fid = m.define_function("count_step", sig, Some(FunctionMeta::new(target.features)));
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let (acc, a, b) = (f.params[0], f.params[1], f.params[2]);
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            let k500 = fb.const_int(TypeId::I32, 500);
            let k400 = fb.const_int(TypeId::I32, 400);
            let c1 = fb.icmp(ICmpPred::Sgt, a, k500);
            let c2 = fb.icmp(ICmpPred::Sge, b, k400);
            let both = fb.binop(Opcode::And, InstFlags::NONE, c1, c2);
            let z = fb.cast(Opcode::ZExt, both, TypeId::I64);
            let sum = fb.binop(Opcode::Add, InstFlags::NONE, acc, z);
            fb.ret(&[sum]);
        }
        verify_module(&m).unwrap();
        let func_syms = [SymRef(0)];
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
        let lowered = lower_function(&mi, &m.functions[0]).expect("lower_function");
        let has_ccmp = lowered
            .vcode
            .insts
            .iter()
            .any(|vi| matches!(vi.kind, MKind::Real(A64Inst::CondCompare { .. })));
        let has_cinc = lowered.vcode.insts.iter().any(|vi| {
            matches!(
                vi.kind,
                MKind::Real(A64Inst::CondSelect {
                    op: CondSelOp::Csinc,
                    rn,
                    rm,
                    ..
                }) if rn != Gpr::ZR && rm != Gpr::ZR
            )
        });
        let has_cset = lowered.vcode.insts.iter().any(|vi| {
            matches!(
                vi.kind,
                MKind::Real(A64Inst::CondSelect {
                    op: CondSelOp::Csinc,
                    rn: Gpr::ZR,
                    rm: Gpr::ZR,
                    ..
                })
            )
        });
        assert!(has_ccmp, "expected ccmp in lowered vcode");
        assert!(has_cinc, "expected csinc/cinc on acc in lowered vcode");
        assert!(!has_cset, "must not emit intermediate cset");
    }
}
